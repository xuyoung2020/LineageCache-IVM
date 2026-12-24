"""Round-5 protocol tests: corpus-independent FEVER DB1, cross-DB audit,
b=1 order-invariant micro-view prompts, symmetric A2 warmup, Law 1a strict JSON
schema validation, and non-zero Part B pair-wall accounting."""

import os
import sys
import unittest
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from src.lineagecache_ivm.backend import SimulatedBackend
from src.lineagecache_ivm.catalog import discover
from src.lineagecache_ivm.embedding import Embedder
from src.lineagecache_ivm.experiments import _pair_wall_by_method
from src.lineagecache_ivm.models import (MONOLITHIC_APC, UNCACHED_LOTUS,
                                         UNCACHED_PREFIXBATCH)
from src.lineagecache_ivm.negative_laws import (_parse_model_output,
                                                _strict_json_row_theme)
from src.lineagecache_ivm.preflight import _cross_db_audit
from src.lineagecache_ivm.prompts import microview_prompt
from src.lineagecache_ivm.runner import MethodRunner
from src.lineagecache_ivm.rubric_regex import predict_theme
from src.lineagecache_ivm.workload import (SQL_TEMPLATE, build_trace,
                                          flag_rule_text)
from src.lineagecache_ivm.models import TaskPlan
from tests.helpers import register_rows


class TestRound5Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = discover(allow_fallback=True)

    def test_cross_db_audit_zero_overlap_and_distinct_schema(self):
        audit = _cross_db_audit(self.catalog,
                                ["real_prose_fever", "real_prose_multitable"])
        self.assertEqual(audit["cross_db_text_sha256_overlap"], 0.0)
        self.assertEqual(audit["cross_db_shared_text_count"], 0)
        self.assertEqual(audit["cross_db_schema_table_overlap"], 0)
        self.assertTrue(audit["cross_db_corpus_independent"])
        bq = self.catalog.dbs["real_prose_fever"]
        mt = self.catalog.dbs["real_prose_multitable"]
        self.assertTrue(set(bq.real_tables).isdisjoint(set(mt.real_tables)))
        self.assertIn("fever", str(bq.stats.get("dataset_source", "")).lower())

    def test_fever_db1_contract_and_regex(self):
        ds = self.catalog.dbs["real_prose_fever"]
        self.assertEqual(len(ds.records), 2400)
        self.assertEqual(len(ds.real_tables), 5)
        self.assertEqual(tuple(ds.allowed_labels),
                         ("supports_high", "supports_low",
                          "refutes_high", "refutes_low"))
        dist = Counter(r.label for r in ds.records)
        self.assertEqual(len(dist), 4)
        self.assertTrue(all(v == 600 for v in dist.values()))
        # Rebuilds can have different SQLite headers and physical page layouts.
        # Verify the actual file metadata and both full logical inputs independently.
        import hashlib
        import json
        from pathlib import Path
        from tools.prepare_data import fingerprint
        manifest = json.loads((Path(REPO) / "tools/selection.json").read_text())
        for db, expected in ((ds, "expected_fever"),
                             (self.catalog.dbs["real_prose_multitable"], "expected_multinli")):
            db_path = Path(db.path)
            self.assertEqual(db.stats["dataset_sha256"], hashlib.sha256(db_path.read_bytes()).hexdigest())
            self.assertEqual(fingerprint(db_path), manifest[expected])
        preds = []
        for r in ds.active_rows[:40]:
            row = {"text": r.text, "text2": r.text2,
                   "detail_text": r.detail_text, "priority": 4,
                   "status": "active"}
            p = predict_theme("real_prose_fever", row)
            self.assertIn(p, ("supports", "refutes"))
            preds.append(p)
        self.assertGreater(len(set(preds)), 1)

    def test_microview_b1_prompt_order_invariant_no_ordinal(self):
        ds = self.catalog.dbs["real_prose_fever"]
        rows = ds.active_rows[:2]
        serial = [{"rid": int(r.rid), "text": r.text, "text2": r.text2,
                   "detail_text": r.detail_text,
                   "score": float(r.meta.get("score", 0.0)),
                   "priority": int(r.meta.get("priority", 1)),
                   "status": str(r.meta.get("status", "active"))}
                  for r in rows]
        task = TaskPlan(
            task_id="t", spec_id="s", db_key=ds.key, query_text="q",
            sql_template=SQL_TEMPLATE, partition=0, limit=2,
            label_question=ds.label_question, unit_name=ds.unit_name,
            allowed_labels=tuple(ds.allowed_labels),
            positive_label=ds.positive_label,
            flag_rule=flag_rule_text(ds.positive_label))
        sys1, u1 = microview_prompt(task, serial[:1], batch_idx=0, n_batches=2)
        sys2, u2 = microview_prompt(task, serial[:1], batch_idx=1, n_batches=7)
        self.assertEqual(u1, u2)
        self.assertNotIn("micro-batch", u1.lower())
        self.assertNotIn("Micro-batch", u1)
        # Reversing row order at b=1 yields the identical per-row prompt set.
        p_a = [microview_prompt(task, [r], batch_idx=i, n_batches=2)[1]
               for i, r in enumerate(serial)]
        p_b = [microview_prompt(task, [r], batch_idx=i, n_batches=2)[1]
               for i, r in enumerate(reversed(serial))]
        self.assertEqual(set(p_a), set(p_b))

    def test_a2_symmetric_warmup_all_baselines(self):
        cat = self.catalog
        keys = ["real_prose_fever"]
        trace = build_trace(cat, keys, seed=42, n_tasks=2, w=0.0, M=4, c=1,
                            n_specs=1, part="r5_warm_test", name_offset=0,
                            smoke=True, warmup_mode="all")
        self.assertGreater(len(trace.warmup_tasks), 0)
        be = SimulatedBackend(concurrency=1)
        register_rows(be, cat)
        emb = Embedder(real=False)
        for cfg in (UNCACHED_LOTUS, UNCACHED_PREFIXBATCH, MONOLITHIC_APC):
            runner = MethodRunner(
                trace.initial_rows_by_db, trace.bucket_maps, be, emb, cfg,
                tau_sem=0.5, salt=f"warm:{cfg.name}", seed=42, concurrency=1)
            res = runner.run_trace(trace)
            runner.close()
            self.assertEqual(int(res.warmup_tasks_count),
                             len(trace.warmup_tasks), cfg.name)
            self.assertGreater(int(res.prewarm_calls), 0, cfg.name)
            self.assertEqual(int(res.prewarm_cohort_count), 1, cfg.name)

    def test_strict_json_schema_validation(self):
        labels = ("entail_high", "entail_low",
                  "contradict_high", "contradict_low")
        lab, th, ok = _strict_json_row_theme(
            '{"rows":{"7":["entail",0]},"summary":"ok"}', 7, labels, 2)
        self.assertTrue(ok)
        self.assertEqual(lab, "entail_low")
        self.assertEqual(th, "entail")
        for bare in ("entail", "yes", "claim_a", "", "entail\n"):
            _l, _t, ok2 = _strict_json_row_theme(bare, 7, labels, 2)
            self.assertFalse(ok2, bare)
        _l, _t, ok3 = _strict_json_row_theme(
            '{"rows":{"7":["entail",2]}}', 7, labels, 2)
        self.assertFalse(ok3)
        _l, _t, ok4 = _strict_json_row_theme(
            '{"rows":{"8":["entail",0]}}', 7, labels, 2)
        self.assertFalse(ok4)
        from src.lineagecache_ivm.semantics import FEVER_LABELS
        task = TaskPlan(
            task_id="t", spec_id="s", db_key="real_prose_fever",
            query_text="q", sql_template=SQL_TEMPLATE, partition=0, limit=1,
            label_question="q", unit_name="u",
            allowed_labels=FEVER_LABELS, positive_label=FEVER_LABELS[0],
            flag_rule="")
        lab2, th2, strict2, norm2 = _parse_model_output(
            "supports", 1, task, 2)
        self.assertFalse(strict2)
        self.assertTrue(norm2)
        self.assertEqual(lab2, "supports_low")

    def test_pair_wall_by_method_nonzero_and_signature(self):
        class Sc:
            def __init__(self, sid, stratum):
                self.scenario_id = sid
                self.stratum = stratum
        scenarios = [Sc("a1", "A"), Sc("a2", "A"), Sc("b1", "INS")]
        pres = {
            "a1": {"stratum_wall_s": 0.5},
            "a2": {"stratum_wall_s": 0.75},
            "b1": {"stratum_wall_s": 1.25},
        }
        pair_results = {"m": pres}
        self.assertAlmostEqual(
            _pair_wall_by_method(pair_results, scenarios, "m"), 1.75)
        self.assertEqual(_pair_wall_by_method(pres, scenarios, "m"), 0.0)


if __name__ == "__main__":
    unittest.main()
