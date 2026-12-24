"""Round-2 protocol tests: theme-only prompts, live-priority resolution,
table-level fan-in trace, d_max cap rebuild and per-seed/pooled separation."""

import json
import os
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from src.lineagecache_ivm.backend import SimulatedBackend
from src.lineagecache_ivm.catalog import discover
from src.lineagecache_ivm.db import RuntimeDB
from src.lineagecache_ivm.embedding import Embedder
from src.lineagecache_ivm.engine import LineageCacheEngine
from src.lineagecache_ivm.experiments import (_finalize_experiment,
                                               _record_cell_metrics)
from src.lineagecache_ivm.models import (FORCED_DMAX2_REBUILD, FULL,
                                         QUERY_MVCC, TaskPlan)
from src.lineagecache_ivm.prompts import (full_prompt, parse_row_map,
                                          resolve_theme_label,
                                          serialize_row_line)
from src.lineagecache_ivm.workload import (SQL_TEMPLATE, build_a2_trace,
                                           build_trace, flag_rule_text)
from tests.helpers import register_rows


def _theme_task(spec, limit=2):
    return TaskPlan(
        task_id="t2", spec_id="s2", db_key=spec.key, query_text="audit",
        sql_template=SQL_TEMPLATE, partition=0, limit=limit,
        label_question=spec.label_question, unit_name=spec.unit_name,
        allowed_labels=tuple(spec.allowed_labels),
        positive_label=spec.positive_label,
        flag_rule=flag_rule_text(spec.positive_label), phase="test", part="t")


class TestRound2Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = discover(allow_fallback=True)
        cls.spec = cls.catalog.dbs[cls.catalog.keys()[0]]

    def test_theme_mode_prompt_has_no_positive_label_bias(self):
        rows = [{"rid": 1, "text": "alpha beta", "text2": "context",
                 "detail_text": "details", "score": 1.0, "priority": 4,
                 "status": "active"}]
        sysp, userp = full_prompt(_theme_task(self.spec), rows)
        self.assertIn("Themes: ", userp)
        self.assertIn('["<theme>",<1 or 0>]', userp)
        self.assertNotIn('label == "', userp)
        self.assertNotIn(str(self.spec.positive_label), userp)
        self.assertIn("priority_band=HIGH", userp)
        self.assertIn("|| info=context; details", userp)
        line = serialize_row_line(rows[0])
        self.assertNotIn("score=", line)
        self.assertNotIn("priority=", line)

    def test_theme_resolution_uses_live_priority(self):
        labels = tuple(self.spec.allowed_labels)
        theme = labels[0].rsplit("_", 1)[0]
        self.assertEqual(resolve_theme_label(theme, labels, 1),
                         f"{theme}_low")
        self.assertEqual(resolve_theme_label(theme, labels, 5),
                         f"{theme}_high")
        # full canonical labels pass through
        self.assertEqual(resolve_theme_label(labels[1], labels, 5), labels[1])
        self.assertEqual(resolve_theme_label("bogus", labels, 5), "")

    def test_parse_theme_output_and_bare_numeric_keys(self):
        labels = ("nonhuman_high", "nonhuman_low", "human_high", "human_low")
        parsed, summary, info = parse_row_map(
            '{"rows":{7:["nonhuman",1],8:["human",0]},"summary":"x"}',
            labels)
        self.assertTrue(info["json_ok"])
        self.assertEqual(parsed["7"]["label"], "nonhuman")
        self.assertEqual(parsed["8"]["label"], "human")
        self.assertEqual(summary, "x")

    def test_simulated_backend_parses_theme_prompt_priority_band(self):
        backend = SimulatedBackend(concurrency=1)
        rows = list(self.spec.dev_rows[:3])
        register_rows(backend, self.catalog)
        rows = sorted(rows, key=lambda r: int(r.rid))
        task = _theme_task(self.spec, limit=len(rows))
        serial = [{"rid": int(r.rid), "text": r.text, "text2": r.text2,
                   "detail_text": r.detail_text,
                   "score": float(r.meta.get("score", 0.0)),
                   "priority": int(r.meta.get("priority", 1)),
                   "status": str(r.meta.get("status", "active"))}
                  for r in rows]
        res = backend.probe(__import__(
            "src.lineagecache_ivm.models", fromlist=["ProbeRequest"]).ProbeRequest(
                prompt=full_prompt(task, serial)[1],
                system=full_prompt(task, serial)[0], kind="eval",
                max_tokens=128, temperature=0.0, salt="t"))
        parsed, _s, _i = parse_row_map(res.text, task.allowed_labels)
        for r in rows:
            pl = resolve_theme_label(parsed[str(r.rid)]["label"],
                                     task.allowed_labels,
                                     r.meta.get("priority", 1))
            self.assertEqual(pl, r.label)

    def test_labels_jointly_depend_on_semantic_and_priority(self):
        for key, spec in self.catalog.dbs.items():
            dist = {}
            for r in spec.active_rows:
                dist[r.label] = dist.get(r.label, 0) + 1
            self.assertEqual(len(dist), len(spec.allowed_labels))
            self.assertLessEqual(max(dist.values()) / len(spec.active_rows),
                                 0.45)
            sem_labels = {}
            for r in spec.active_rows:
                sem_labels.setdefault(r.semantic_class, set()).add(r.label)
            self.assertTrue(all(len(v) >= 2 for v in sem_labels.values()))

    def test_a2_trace_is_table_level_random_writes(self):
        cat = self.catalog
        trace = build_a2_trace(cat, cat.keys(), seed=42, M=10, n_tasks=4,
                               p_row=0.04, concurrency=2, part="test_a2",
                               name_offset=0, smoke=True)
        self.assertGreater(trace.executed_mutations_expected, 0)
        self.assertAlmostEqual(
            trace.table_meta["theoretical_clean_hit_rate"], 0.96 ** 10,
            places=12)
        # mutations target rows across the table pool, not one cohort only
        buckets = set(int(m.bucket) for m in trace.mutations_flat)
        self.assertGreaterEqual(len(trace.mutations_flat), 1)
        self.assertEqual(len(trace.warmup_tasks), trace.table_meta["n_cohorts"])

    def test_dmax_cap_forces_full_rebuild_at_depth2(self):
        cat = self.catalog
        key = cat.keys()[0]
        spec = cat.dbs[key]
        rows = sorted(spec.active_rows, key=lambda r: int(r.rid))[:12]
        bmap = {int(r.rid): 0 for r in rows}
        cd = [r for r in sorted(spec.dev_rows, key=lambda r: int(r.rid))
              if r.hidden.get("semantic") != rows[0].hidden.get("semantic")]
        donor = (cd or sorted(spec.donor_rows, key=lambda r: int(r.rid)))[0]
        for cfg in (FULL, FORCED_DMAX2_REBUILD):
            backend = SimulatedBackend(concurrency=1)
            register_rows(backend, cat)
            db = RuntimeDB(key, rows, bmap)
            eng = LineageCacheEngine(db, backend, Embedder(real=False), cfg,
                                     tau_sem=0.5, salt="dmax:" + cfg.name,
                                     seed=42)
            task = _theme_task(spec, limit=12)
            o0 = eng.handle_query(task)
            self.assertEqual(o0.full_recompute, 1)
            for cycle in range(3):
                rid = int(rows[cycle % 3].rid)
                old = db.col_epoch("items", rid, "priority")
                db.update_operational(rid, score=float(cycle),
                                      priority=4 if old % 2 == 0 else 1,
                                      status="active")
                o = eng.handle_query(task)
                if cfg.name == FORCED_DMAX2_REBUILD.name:
                    if cycle < 2:
                        self.assertEqual(o.delta_patch, 1)
                        self.assertEqual(o.full_recompute, 0)
                    else:
                        self.assertEqual(o.full_recompute, 1)
                else:
                    # Depth-invariant separable V_map keeps delta-patching.
                    self.assertEqual(o.delta_patch, 1)
                    self.assertEqual(o.full_recompute, 0)
            db.close()

    def test_sync_writes_target_query_cohort_and_cap_counter_ignores_cold(self):
        cat = self.catalog
        trace = build_trace(
            cat, cat.keys(), seed=42, n_tasks=24, w=0.35, M=8, c=4,
            n_specs=4, part="sync_test", name_offset=40, smoke=False,
            warmup_mode="all", sync_writes_to_query=True)
        # Every mutation wave targets a cohort queried in that same wave.
        for wv in trace.waves:
            wave_cohorts = {(t.db_key, int(t.partition)) for t in wv.tasks}
            for m in wv.mutations:
                self.assertIn((m.db_key, int(m.bucket)), wave_cohorts)
        # Cold query must not be counted as a d_max cap trigger.
        key = cat.keys()[0]
        spec = cat.dbs[key]
        rows = sorted(spec.active_rows, key=lambda r: int(r.rid))[:12]
        bmap = {int(r.rid): 0 for r in rows}
        backend = SimulatedBackend(concurrency=1)
        register_rows(backend, cat)
        db = RuntimeDB(key, rows, bmap)
        eng = LineageCacheEngine(db, backend, Embedder(real=False),
                                 FORCED_DMAX2_REBUILD,
                                 tau_sem=0.5, salt="capctr", seed=42)
        task = _theme_task(spec, limit=12)
        o0 = eng.handle_query(task)
        self.assertEqual(o0.full_recompute, 1)
        self.assertEqual(eng.stats["dmax_cap_rebuilds"], 0)
        for cycle in range(3):
            rid = int(rows[cycle % 3].rid)
            old_p = db.col_epoch("items", rid, "priority")
            db.update_operational(rid, score=float(cycle),
                                  priority=4 if old_p % 2 == 0 else 1,
                                  status="active")
            o = eng.handle_query(task)
            if cycle < 2:
                self.assertEqual(o.delta_patch, 1)
            else:
                self.assertEqual(o.full_recompute, 1)
        self.assertGreaterEqual(eng.stats["dmax_cap_rebuilds"], 1)
        db.close()

    def test_parse_seeds_rejects_duplicates_and_finalize_guards(self):
        from src.lineagecache_ivm.main import parse_seeds
        from src.lineagecache_ivm.experiments import (_count_jsonl_records,
                                                      _finalize_experiment)
        self.assertEqual(parse_seeds("3"), [42, 43, 44])
        with self.assertRaises(ValueError):
            parse_seeds("42,42")
        with self.assertRaises(ValueError):
            parse_seeds("")
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "raw_traces"))
            with open(os.path.join(td, "raw_traces", "x.jsonl"), "w") as f:
                f.write('{"a":1}\n\n{"a":2}\n')
            self.assertEqual(_count_jsonl_records(td, ["raw_traces/x.jsonl"]), 2)
        # duplicate seed rows are rejected rather than silently pooled
        with self.assertRaises(ValueError):
            _finalize_experiment(
                [{"seed": 42, "metrics": {"m": 1.0}},
                 {"seed": 42, "metrics": {"m": 2.0}}],
                "m", "base", {"src_tree_sha256": "x" * 64}, {}, {},
                tempfile.mkdtemp(), [], "dup")
        # inconsistent seed-key sets are rejected rather than silently dropped
        with self.assertRaises(ValueError):
            _finalize_experiment(
                [{"seed": 42, "metrics": {"m": 1.0}},
                 {"seed": 43, "metrics": {"m": 2.0, "extra": 1.0}}],
                "m", "base", {"src_tree_sha256": "x" * 64}, {}, {},
                tempfile.mkdtemp(), [], "keys")

    def test_finalize_keeps_pooled_out_of_seed_rows(self):
        seed_rows = [
            {"seed": 42, "metrics": {"m": 1.0, "x": 2.0, "ok": 1.0}},
            {"seed": 43, "metrics": {"m": 3.0, "x": 4.0, "ok": 1.0}},
        ]
        pooled = {"e1_primary_wilcoxon_p_value": 0.5,
                  "e1_primary_bca_ci_lo": 1.0,
                  "e1_primary_bca_ci_hi": 2.0}
        meta = {"src_tree_sha256": "x" * 64, "smoke": True,
                "data_mode": "simulated_cpu", "design_sample_size_met": False,
                "success_pass": False}
        with tempfile.TemporaryDirectory() as td:
            out = _finalize_experiment(
                seed_rows, "m", "base", meta, pooled,
                {"per_seed": {}}, td, [], "test")
        self.assertEqual(out["metric_name"], "m")
        self.assertAlmostEqual(out["metrics"]["m"], 2.0)
        self.assertAlmostEqual(out["metrics"]["m_sd"], 1.4142135623730951,
                               places=6)
        self.assertIn("pooled_e1_primary_wilcoxon_p_value", out["metrics"])
        self.assertEqual(out["seeds"][0]["metrics"]["m"], 1.0)
        self.assertEqual(out["seeds"][1]["metrics"]["m"], 3.0)
        for r in out["seeds"]:
            self.assertFalse(any(k.startswith("pooled_")
                                 for k in r["metrics"]))
            self.assertNotIn("m_sd", r["metrics"])
        self.assertNotIn("pooled_e1_primary_wilcoxon_p_value",
                         out["metrics"]["per_seed"]["42"])


if __name__ == "__main__":
    unittest.main()
