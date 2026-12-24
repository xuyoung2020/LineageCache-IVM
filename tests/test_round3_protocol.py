"""Round-3 protocol tests: exact-SQL keying, depth-invariant V_map,
honest adversarial regex baseline, semantic metrics, per-seed Part B cohorts."""

import os
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from src.lineagecache_ivm.backend import SimulatedBackend
from src.lineagecache_ivm.catalog import discover
from src.lineagecache_ivm.db import RuntimeDB
from src.lineagecache_ivm.embedding import Embedder
from src.lineagecache_ivm.engine import LineageCacheEngine
from src.lineagecache_ivm.eval_oracle import (semantic_accuracy_from_outcomes,
                                               semantic_macro_f1_from_outputs,
                                               semantic_theme)
from src.lineagecache_ivm.models import (FULL, FORCED_DMAX2_REBUILD,
                                         STATELESS, TABLE_FLUSH, TaskPlan)
from src.lineagecache_ivm.prompts import themes_from_allowed
from src.lineagecache_ivm.rubric_regex import predict_theme, predict_themes
from src.lineagecache_ivm.workload import (SQL_TEMPLATE, binary_balance,
                                           build_pair_scenarios, flag_rule_text,
                                           make_paraphrases, partition_rows)
from tests.helpers import register_rows


class _NoEmbedder:
    real = False
    name = "forbidden"

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        raise AssertionError("exact-SQL cache must not call the embedder")

    def encode_one(self, text):
        self.calls += 1
        raise AssertionError("exact-SQL cache must not call the embedder")


def _task(spec, partition, limit=2, task_id="t"):
    paras = make_paraphrases(f"the Test Cohort {partition}", spec.unit_name,
                             spec.predicate_phrase)
    return TaskPlan(
        task_id=task_id, spec_id=f"spec{partition}", db_key=spec.key,
        query_text=paras[0], sql_template=SQL_TEMPLATE, partition=partition,
        limit=limit, label_question=spec.label_question,
        unit_name=spec.unit_name, allowed_labels=tuple(spec.allowed_labels),
        positive_label=spec.positive_label,
        flag_rule=flag_rule_text(spec.positive_label), phase="test",
        part="test")


class TestRound3Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = discover(allow_fallback=True)

    def test_exact_sql_keying_never_uses_embedder_and_isolates_cohorts(self):
        cat = self.catalog
        key = cat.keys()[0]
        spec = cat.dbs[key]
        rows = sorted(spec.active_rows, key=lambda r: int(r.rid))
        # two disjoint cohorts mapped to buckets 0 and 1
        sel = rows[:8]
        bmap = {int(r.rid): (0 if i < 4 else 1) for i, r in enumerate(sel)}
        for cfg in (STATELESS, TABLE_FLUSH):
            backend = SimulatedBackend(concurrency=2)
            register_rows(backend, cat)
            emb = _NoEmbedder()
            db = RuntimeDB(key, sel, bmap)
            eng = LineageCacheEngine(db, backend, emb, cfg, tau_sem=0.9,
                                     salt="exact:" + cfg.name, seed=42)
            t0 = _task(spec, 0, 4, "t0")
            t1 = _task(spec, 1, 4, "t1")
            o0 = eng.handle_query(t0)
            o1 = eng.handle_query(t1)
            self.assertEqual(o0.calls_full, 1)
            self.assertEqual(o1.calls_full, 1)
            self.assertEqual(len(eng._entries), 2)
            keys = {e.exact_key for e in eng._entries}
            self.assertEqual(len(keys), 2)
            # Different cohort must not collide (zero cross-cohort hits).
            self.assertEqual(eng.stats["cross_cohort_false_hits"], 0)
            # Mutate table: stateless serves stale hit, table_flush recomputes.
            rid0 = int(sel[0].rid)
            db.update_operational(rid0, score=99.0, priority=5,
                                  status="critical")
            o2 = eng.handle_query(t0)
            if cfg.kind == "stateless":
                self.assertEqual(o2.clean_hit, 1)
                self.assertGreaterEqual(eng.stats["write_stale_hits"], 1)
                self.assertEqual(eng.stats["cross_cohort_false_hits"], 0)
            else:
                self.assertEqual(o2.clean_hit, 0)
                self.assertEqual(o2.calls_full, 1)
                self.assertEqual(eng.stats["write_stale_hits"], 0)
            self.assertEqual(emb.calls, 0)
            db.close()

    def test_depth_invariant_full_vs_forced_dmax2(self):
        cat = self.catalog
        key = cat.keys()[0]
        spec = cat.dbs[key]
        rows = sorted(spec.active_rows, key=lambda r: int(r.rid))[:8]
        bmap = {int(r.rid): 0 for r in rows}
        results = {}
        for cfg in (FULL, FORCED_DMAX2_REBUILD):
            backend = SimulatedBackend(concurrency=1)
            register_rows(backend, cat)
            db = RuntimeDB(key, rows, bmap)
            eng = LineageCacheEngine(db, backend, Embedder(real=False), cfg,
                                     tau_sem=0.5, salt="dv:" + cfg.name,
                                     seed=42)
            task = _task(spec, 0, len(rows), "dv")
            eng.handle_query(task)
            outs = []
            for c in range(3):
                rid = int(rows[c].rid)
                old = db.col_epoch("items", rid, "priority")
                db.update_operational(rid, score=float(c),
                                      priority=4 if old % 2 == 0 else 1,
                                      status="active")
                outs.append(eng.handle_query(task))
            results[cfg.name] = outs
            db.close()
        self.assertTrue(all(o.delta_patch == 1 for o in results[FULL.name]))
        self.assertEqual(results[FORCED_DMAX2_REBUILD.name][2].full_recompute, 1)

    def test_honest_regex_baseline_contract(self):
        rows = [
            {"rid": 1, "text": "Neural Machine Translation for German",
             "text2": "", "detail_text": "", "priority": 4, "status": "active"},
            {"rid": 2, "text": "A language-independent parser",
             "text2": "", "detail_text": "", "priority": 2, "status": "active"},
        ]
        # Round-4 upgraded DB1 matcher embeds a comprehensive world-language /
        # NLP-domain gazetteer (so a specific language name is recognized),
        # while generic English/general phrases remain general.
        self.assertEqual(predict_theme("aan_1", rows[0]), "lang_specific")
        self.assertEqual(predict_theme(
            "aan_1", {"text": "A Neural Machine Translation Method",
                      "text2": "", "detail_text": "", "priority": 4,
                      "status": "active"}), "general")
        self.assertEqual(predict_theme(
            "aan_1", {"text": "a language-specific method", "text2": "",
                      "detail_text": "", "priority": 4, "status": "active"}),
            "lang_specific")
        # DB2 contradiction cue
        self.assertEqual(predict_theme(
            "real_prose_multitable",
            {"text": "Context: It is raining. Claim: It is not raining.",
             "text2": "", "detail_text": "", "priority": 4,
             "status": "active"}), "contradict")
        out = predict_themes("real_prose_multitable", rows)
        self.assertEqual(len(out), 2)
        self.assertTrue(all(isinstance(x, str) and x for x in out))

    def test_semantic_subtask_metrics_and_balanced_partition(self):
        gold = [{"row_assessments": {
            "1": {"label": "entail_high", "flag": True},
            "2": {"label": "contradict_low", "flag": False}}}]
        pred = [{"row_assessments": {
            "1": {"label": "entail_high", "flag": True},
            "2": {"label": "entail_low", "flag": False}}}]
        self.assertEqual(semantic_theme("entail_high"), "entail")
        self.assertAlmostEqual(
            semantic_accuracy_from_outcomes(pred, gold), 0.5)
        self.assertGreater(
            semantic_macro_f1_from_outputs(pred, gold,
                                           ("entail", "contradict")), 0.0)
        for spec in self.catalog.dbs.values():
            bb = binary_balance(spec.active_rows)
            self.assertTrue(bb["balanced_45_55"])
            buckets, _ = partition_rows(spec.active_rows, 4)
            self.assertTrue(buckets)
            for rows_b in buckets.values():
                b2 = binary_balance(rows_b)
                self.assertTrue(b2["balanced_45_55"])

    def test_partb_distinct_per_seed_cohorts(self):
        cat = self.catalog
        sets = {}
        prompts = {}
        for seed in (42, 43, 44):
            scs = build_pair_scenarios(cat, cat.keys(), seed=seed,
                                       per_stratum=1, M=4, name_offset=3000)
            rids = set()
            pr = set()
            for sc in scs:
                for r in sc.base_rows:
                    rids.add((sc.db_key, int(r.rid)))
                pr.add(sc.prime_task.query_text)
                pr.add(sc.post_task.query_text)
            sets[seed] = rids
            prompts[seed] = pr
        self.assertFalse(sets[42] & sets[43])
        self.assertFalse(sets[42] & sets[44])
        self.assertFalse(sets[43] & sets[44])
        self.assertFalse(prompts[42] & prompts[43])
        self.assertFalse(prompts[42] & prompts[44])
        self.assertFalse(prompts[43] & prompts[44])


if __name__ == "__main__":
    unittest.main()
