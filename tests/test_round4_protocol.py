"""Round-4 protocol tests: PrefixBatch-IVM layout/engine, t00000 prompt
identity, context permutation control, gazetteer regex, DB1 substitute."""

import hashlib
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
from src.lineagecache_ivm.models import (DEFAULT_PREFIX_BATCH_B, FULL,
                                         M34_ABLATION, PB_B1, PB_B4, PB_B8,
                                         PREFIXBATCH, QUERY_MVCC, SEMMV_UNARY,
                                         STATELESS, TABLE_FLUSH,
                                         UNCACHED_LOTUS,
                                         UNCACHED_PREFIXBATCH)
from src.lineagecache_ivm.preflight import _t00000_prompt_identity_audit
from src.lineagecache_ivm.prompts import (build_full_prompt, full_prompt,
                                          microview_prompt, parse_row_map,
                                          shared_task_prefix,
                                          themes_from_allowed)
from src.lineagecache_ivm.rubric_regex import predict_theme
from src.lineagecache_ivm.workload import (SQL_TEMPLATE, build_trace,
                                           flag_rule_text, make_paraphrases)


class TestRound4Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = discover(allow_fallback=True)

    def test_db1_substitute_corpus_contract(self):
        cat = self.catalog
        self.assertIn("real_prose_fever", cat.dbs)
        self.assertIn("real_prose_multitable", cat.dbs)
        ds = cat.dbs["real_prose_fever"]
        self.assertTrue(ds.real)
        self.assertEqual(len(ds.records), 2400)
        self.assertEqual(len(ds.real_tables), 5)
        self.assertEqual(tuple(ds.allowed_labels),
                         ("supports_high", "supports_low",
                          "refutes_high", "refutes_low"))
        from src.lineagecache_ivm.workload import binary_balance
        for part in (ds.dev_rows, ds.active_rows):
            bb = binary_balance(part)
            self.assertTrue(bb["balanced_45_55"])
        # domain-hardened FEVER matcher returns valid themes
        row = ds.active_rows[0]
        r = {"text": row.text, "text2": row.text2,
             "detail_text": row.detail_text, "priority": 4,
             "status": "active"}
        self.assertIn(predict_theme("real_prose_fever", r),
                      ("supports", "refutes"))

    def test_gazetteer_regex_recognizes_world_languages(self):
        def pred(t):
            return predict_theme("aan_1", {"text": t, "text2": "",
                                           "detail_text": "", "priority": 4,
                                           "status": "active"})
        self.assertEqual(pred("Spelling And Grammar Correction For Danish"),
                         "lang_specific")
        self.assertEqual(pred("A Parser For Wolof Noun Phrases"),
                         "lang_specific")
        self.assertEqual(pred("Neural Machine Translation"),
                         "general")

    def test_t00000_prompt_sha_identity_and_permutation(self):
        audit = _t00000_prompt_identity_audit(self.catalog,
                                              list(self.catalog.keys()))
        self.assertTrue(audit["passed"])
        self.assertEqual(float(audit["prompt_sha_identity_fraction"]), 1.0)
        self.assertEqual(float(
            audit["context_perm_control_prompt_overlap_fraction"]), 0.0)
        self.assertTrue(audit["monolithic_intentional_layout_difference"])

    def test_microview_shared_prefix_is_batch_invariant(self):
        ds = self.catalog.dbs["real_prose_fever"]
        rows = ds.active_rows[:8]
        serial = [{"rid": int(r.rid), "text": r.text, "text2": r.text2,
                   "detail_text": r.detail_text,
                   "score": float(r.meta.get("score", 0.0)),
                   "priority": int(r.meta.get("priority", 1)),
                   "status": str(r.meta.get("status", "active"))}
                  for r in rows]
        task = type("T", (), {})()
        from src.lineagecache_ivm.models import TaskPlan
        task = TaskPlan(
            task_id="t", spec_id="s", db_key=ds.key, query_text="q",
            sql_template=SQL_TEMPLATE, partition=0, limit=8,
            label_question=ds.label_question, unit_name=ds.unit_name,
            allowed_labels=tuple(ds.allowed_labels),
            positive_label=ds.positive_label,
            flag_rule=flag_rule_text(ds.positive_label))
        p = shared_task_prefix(task)
        sys1, u1 = microview_prompt(task, serial[:4], batch_idx=0,
                                    n_batches=2)
        sys2, u2 = microview_prompt(task, serial[4:], batch_idx=1,
                                    n_batches=2)
        self.assertTrue(u1.startswith(p))
        self.assertTrue(u2.startswith(p))
        self.assertEqual(sys1, sys2)
        self.assertNotIn("[EPOCH", u1)
        self.assertNotIn("[session", u1)
        _, full_u = full_prompt(task, serial[:4])
        self.assertNotEqual(full_u, u1)

    def test_prefixbatch_microview_execution_and_patch(self):
        cat = self.catalog
        ds = cat.dbs["real_prose_fever"]
        rows = sorted(ds.active_rows, key=lambda r: int(r.rid))[:12]
        bmap = {int(r.rid): 0 for r in rows}
        be = SimulatedBackend(concurrency=2)
        from tests.helpers import register_rows
        register_rows(be, cat)
        emb = Embedder(real=False)
        db = RuntimeDB(ds.key, rows, bmap)
        eng = LineageCacheEngine(db, be, emb, PREFIXBATCH, tau_sem=0.5,
                                 salt="pb_test", seed=42)
        paras = make_paraphrases("the Test Cohort 0", ds.unit_name,
                                 ds.predicate_phrase)
        from src.lineagecache_ivm.models import TaskPlan
        task = TaskPlan(
            task_id="pb:0", spec_id="pb:0", db_key=ds.key,
            query_text=paras[0], sql_template=SQL_TEMPLATE, partition=0,
            limit=len(rows), label_question=ds.label_question,
            unit_name=ds.unit_name, allowed_labels=tuple(ds.allowed_labels),
            positive_label=ds.positive_label,
            flag_rule=flag_rule_text(ds.positive_label), phase="test",
            part="test")
        o1 = eng.handle_query(task)
        self.assertEqual(o1.full_recompute, 1)
        self.assertGreaterEqual(o1.calls_full, 3)  # 12 rows / b*=4
        self.assertEqual(o1.rows_total, len(rows))
        # Reload clean query: zero LLM calls
        o2 = eng.handle_query(task)
        self.assertEqual(o2.clean_hit, 1)
        self.assertEqual(o2.calls_full + o2.calls_patch, 0)
        # Single dirty row -> one micro-batch patch
        rid0 = int(rows[0].rid)
        db.update_operational(rid0, score=99.0, priority=5,
                              status="critical")
        o3 = eng.handle_query(task)
        self.assertEqual(o3.delta_patch, 1)
        self.assertEqual(o3.calls_patch, 1)
        db.close()

    def test_uncached_prefixbatch_is_accuracy_equalized(self):
        cat = self.catalog
        trace = build_trace(cat, cat.keys(), seed=42, n_tasks=4, w=0.2,
                            M=8, c=2, n_specs=2, part="test",
                            name_offset=0, smoke=True, warmup_mode="none")
        be = SimulatedBackend(concurrency=2)
        from tests.helpers import register_rows
        register_rows(be, cat)
        emb = Embedder(real=False)
        from src.lineagecache_ivm.runner import MethodRunner
        outs = {}
        for cfg in (PREFIXBATCH, UNCACHED_PREFIXBATCH):
            runner = MethodRunner(
                trace.initial_rows_by_db, trace.bucket_maps, be, emb, cfg,
                tau_sem=0.5, salt="eq:" + cfg.name, seed=42, concurrency=2)
            res = runner.run_trace(trace)
            runner.close()
            outs[cfg.name] = res
            self.assertIsInstance(res.outcomes[0].output, dict)
        # uncached prefixbatch issues no application-level clean hits
        self.assertEqual(outs[UNCACHED_PREFIXBATCH.name].cache_hits, 0)
        self.assertEqual(sum(o.calls_patch
                             for o in outs[UNCACHED_PREFIXBATCH.name].outcomes), 0)
        pb = outs[PREFIXBATCH.name]
        self.assertGreater(sum(o.clean_hit + o.delta_patch for o in pb.outcomes), 0)

    def test_default_batch_size_and_configs(self):
        self.assertEqual(DEFAULT_PREFIX_BATCH_B, 4)
        self.assertEqual(PREFIXBATCH.prefix_batch_size, 4)
        self.assertTrue(PREFIXBATCH.use_prefixbatch)
        self.assertFalse(M34_ABLATION.use_prefixbatch)
        self.assertTrue(PB_B1.use_prefixbatch and PB_B4.use_prefixbatch
                        and PB_B8.use_prefixbatch)
        self.assertEqual(SEMMV_UNARY.ordering_mode, "canonical")
        self.assertTrue(UNCACHED_PREFIXBATCH.use_prefixbatch)


if __name__ == "__main__":
    unittest.main()
