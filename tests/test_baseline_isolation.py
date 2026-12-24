"""Baseline-isolation, audit-rate, column-projection, V_map and w=0 tests."""

import os
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from src.lineagecache_ivm.backend import SimulatedBackend
from src.lineagecache_ivm.catalog import discover
from src.lineagecache_ivm.db import RuntimeDB
from src.lineagecache_ivm.embedding import Embedder
from src.lineagecache_ivm.engine import LineageCacheEngine
from src.lineagecache_ivm.models import (FULL, MONOLITHIC_APC, NO_COL_PROJECTION,
                                         NO_DELTA_PATCH, NO_STATE_EQ_CUTOFF,
                                         QUERY_MVCC, SEMMV_UNARY, TABLE_FLUSH,
                                         TFIDF, TaskPlan, Mutation,
                                         UNCACHED_LOTUS, VCACHE)
from src.lineagecache_ivm.preflight import split_dev_train_val
from src.lineagecache_ivm.runner import (MethodRunner, run_delta_episodes,
                                         run_pair_scenarios)
from src.lineagecache_ivm.workload import (SQL_TEMPLATE, build_trace,
                                           build_pair_scenarios,
                                           build_delta_episodes,
                                           flag_rule_text, make_paraphrases,
                                           state_bucket_rids,
                                           apply_mutation_to_state,
                                           _row_fields)
from src.lineagecache_ivm.tfidf import TfidfLogRegBM25
from tests.helpers import register_rows


def _mini_task(spec, limit=4, text=None):
    paras = make_paraphrases("the Test Harbor cohort", spec.unit_name,
                             spec.predicate_phrase)
    return TaskPlan(
        task_id="mini:1", spec_id="mini", db_key=spec.key,
        query_text=text or paras[0], sql_template=SQL_TEMPLATE,
        partition=0, limit=limit, label_question=spec.label_question,
        unit_name=spec.unit_name, allowed_labels=tuple(spec.allowed_labels),
        positive_label=spec.positive_label,
        flag_rule=flag_rule_text(spec.positive_label),
        phase="test", part="test")


class TestBaselineIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = discover(allow_fallback=True)
        cls.key = cls.catalog.keys()[0]
        cls.spec = cls.catalog.dbs[cls.key]

    def test_uncached_and_monolithic_strict_one_call_per_task(self):
        trace = build_trace(self.catalog, self.catalog.keys(), seed=42,
                            n_tasks=6, w=0.2, M=4, c=2, n_specs=2,
                            part="test", name_offset=0, smoke=True)
        for cfg in (UNCACHED_LOTUS, MONOLITHIC_APC):
            backend = SimulatedBackend(concurrency=2)
            register_rows(backend, self.catalog)
            runner = MethodRunner(trace.initial_rows_by_db, trace.bucket_maps,
                                  backend, Embedder(real=False), cfg,
                                  tau_sem=0.9, salt="test:" + cfg.name,
                                  seed=42, concurrency=2)
            res = runner.run_trace(trace)
            runner.close()
            self.assertEqual(len(res.outcomes), 6)
            self.assertEqual(res.timed_backend_requests, 6)
            self.assertEqual(res.cache_hits, 0)
            self.assertEqual(res.engine_entries, 0)
            for o in res.outcomes:
                self.assertEqual(o.calls_full, 1)
                self.assertEqual(o.calls_patch, 0)
                self.assertEqual(o.clean_hit, 0)
                self.assertEqual(o.delta_patch, 0)

    def test_query_level_mvcc_has_zero_vmap_and_zero_delta_patch(self):
        backend = SimulatedBackend(concurrency=2)
        register_rows(backend, self.catalog)
        rows = self.spec.active_rows[:4]
        bmap = {int(r.rid): 0 for r in rows}
        task = _mini_task(self.spec, limit=4)
        rid = int(rows[0].rid)
        db_f = RuntimeDB(self.key, rows, bmap)
        eng_f = LineageCacheEngine(db_f, backend, Embedder(real=False), FULL,
                                   tau_sem=0.5, salt="test:full", seed=42)
        eng_f.handle_query(task)
        db_f.update_operational(rid, score=50.0, priority=5, status="critical")
        pf = eng_f.handle_query(task)
        db_f.close()
        self.assertEqual(pf.delta_patch, 1)
        self.assertEqual(pf.calls_patch, 1)
        self.assertGreater(pf.vmap_hits, 0)
        db_q = RuntimeDB(self.key, rows, bmap)
        eng_q = LineageCacheEngine(db_q, backend, Embedder(real=False),
                                   QUERY_MVCC, tau_sem=0.5, salt="test:qmvcc",
                                   seed=42)
        eng_q.handle_query(task)
        db_q.update_operational(rid, score=50.0, priority=5, status="critical")
        pq = eng_q.handle_query(task)
        db_q.close()
        self.assertEqual(pq.delta_patch, 0)
        self.assertEqual(pq.calls_patch, 0)
        self.assertEqual(pq.calls_full, 1)
        self.assertEqual(pq.vmap_hits, 0)

    def test_table_flush_flushes_on_any_table_write(self):
        backend = SimulatedBackend(concurrency=2)
        register_rows(backend, self.catalog)
        rows = self.spec.active_rows[:4]
        bmap = {int(r.rid): 0 for r in rows}
        db = RuntimeDB(self.key, rows, bmap)
        eng = LineageCacheEngine(db, backend, Embedder(real=False),
                                 TABLE_FLUSH, tau_sem=0.5, salt="test:tfl",
                                 seed=42)
        task = _mini_task(self.spec, limit=4)
        o1 = eng.handle_query(task)
        self.assertEqual(o1.calls_full, 1)
        db.update_metadata(int(rows[0].rid), "view_count", 999)
        o2 = eng.handle_query(task)
        self.assertEqual(o2.clean_hit, 0)
        self.assertEqual(o2.calls_full, 1)
        db.close()

    def test_no_delta_patch_executes_zero_patch_calls(self):
        backend = SimulatedBackend(concurrency=2)
        register_rows(backend, self.catalog)
        rows = self.spec.active_rows[:4]
        bmap = {int(r.rid): 0 for r in rows}
        task = _mini_task(self.spec, limit=4)
        rid = int(rows[0].rid)
        mut = Mutation(kind="operational", db_key=self.key, table="items",
                       rid=rid, bucket=0,
                       fields={"score": 50.0, "priority": 5,
                               "status": "critical"})
        db_n = RuntimeDB(self.key, rows, bmap)
        eng_n = LineageCacheEngine(db_n, backend, Embedder(real=False),
                                   NO_DELTA_PATCH, tau_sem=0.5,
                                   salt="test:nodelta", seed=42)
        eng_n.handle_query(task)
        db_n.apply_mutation(mut)
        pn = eng_n.handle_query(task)
        db_n.close()
        self.assertEqual(pn.calls_patch, 0)
        self.assertEqual(pn.delta_patch, 0)
        self.assertEqual(pn.calls_full, 1)

    def test_no_col_projection_dirties_on_metadata_full_absorbs(self):
        backend = SimulatedBackend(concurrency=2)
        register_rows(backend, self.catalog)
        rows = self.spec.active_rows[:4]
        bmap = {int(r.rid): 0 for r in rows}
        task = _mini_task(self.spec, limit=4)
        rid = int(rows[0].rid)
        db_f = RuntimeDB(self.key, rows, bmap)
        eng_f = LineageCacheEngine(db_f, backend, Embedder(real=False), FULL,
                                   tau_sem=0.5, salt="test:colfull", seed=42)
        eng_f.handle_query(task)
        db_f.update_metadata(rid, "view_count", 12345)
        pf = eng_f.handle_query(task)
        db_f.close()
        self.assertEqual(pf.clean_hit, 1)
        self.assertEqual(pf.calls_full + pf.calls_patch, 0)
        db_n = RuntimeDB(self.key, rows, bmap)
        eng_n = LineageCacheEngine(db_n, backend, Embedder(real=False),
                                   NO_COL_PROJECTION, tau_sem=0.5,
                                   salt="test:coln", seed=42)
        eng_n.handle_query(task)
        db_n.update_metadata(rid, "view_count", 12345)
        pn = eng_n.handle_query(task)
        db_n.close()
        self.assertEqual(pn.clean_hit, 0)
        self.assertGreaterEqual(pn.calls_patch + pn.calls_full, 1)

    def test_vcache_real_audits_at_5_percent_rate(self):
        self.assertAlmostEqual(VCACHE.audit_rate, 0.05)
        backend = SimulatedBackend(concurrency=2)
        register_rows(backend, self.catalog)
        rows = self.spec.active_rows[:4]
        bmap = {int(r.rid): 0 for r in rows}
        db = RuntimeDB(self.key, rows, bmap)
        eng = LineageCacheEngine(db, backend, Embedder(real=False), VCACHE,
                                 tau_sem=0.5, salt="test:vcache", seed=42)
        task = _mini_task(self.spec, limit=4)
        eng.handle_query(task)
        before_full = int(backend.requests)
        for _ in range(25):
            eng.handle_query(task)
        audits = int(eng.stats["vcache_audits"])
        self.assertGreaterEqual(audits, 1)
        self.assertEqual(int(backend.requests) - before_full, audits)
        db.close()

    def test_w0_executes_zero_mutations(self):
        trace = build_trace(self.catalog, self.catalog.keys(), seed=42,
                            n_tasks=6, w=0.0, M=4, c=2, n_specs=2,
                            part="test", name_offset=0, smoke=True)
        self.assertEqual(trace.executed_mutations_expected, 0)
        self.assertEqual(len(trace.mutations_flat), 0)
        backend = SimulatedBackend(concurrency=2)
        register_rows(backend, self.catalog)
        runner = MethodRunner(trace.initial_rows_by_db, trace.bucket_maps,
                              backend, Embedder(real=False), FULL, tau_sem=0.9,
                              salt="test:w0", seed=42, concurrency=2)
        res = runner.run_trace(trace)
        runner.close()
        self.assertEqual(res.executed_mutations, 0)

    def test_tfidf_logreg_bm25_is_actually_wired(self):
        train, val = split_dev_train_val(self.spec.dev_rows, seed=41,
                                         val_frac=0.40, cap_per_class=40)
        tf = TfidfLogRegBM25(seed=41)
        from src.lineagecache_ivm.prompts import themes_from_allowed
        themes = tuple(themes_from_allowed(self.spec.allowed_labels))
        tf.fit_db(self.key, train, themes[0], themes)
        live = tf.models[self.key].bm25_live_check(train)
        self.assertTrue(live["bm25_wired"])
        self.assertGreater(live["bm25_feature_abs_mean"], 0.0)
        self.assertGreater(live["bm25_weight_abs_sum"], 0.0)
        self.assertGreater(live["bm25_logit_contribution_mean_abs"], 0.0)
        self.assertGreater(live["bm25_pos_terms"], 0)
        self.assertGreater(live["bm25_neg_terms"], 0)
        self.assertGreaterEqual(tf.accuracy(self.key, val), 0.0)

    def test_canonical_matches_volatility_on_unmutated_rows(self):
        rows = self.spec.active_rows[:6]
        bmap = {int(r.rid): 0 for r in rows}
        db = RuntimeDB(self.key, rows, bmap)
        eng = LineageCacheEngine(db, SimulatedBackend(concurrency=2),
                                 Embedder(real=False), FULL, tau_sem=0.5,
                                 salt="test:order", seed=42)
        task = _mini_task(self.spec, limit=6)
        plan = eng._plan_for(task)
        fetched = db.execute_query(plan, task.partition, task.limit)
        can = [int(r["rid"]) for r in eng._order_rows(task, fetched, "canonical")]
        vol = [int(r["rid"]) for r in eng._order_rows(task, fetched, "volatility")]
        self.assertEqual(can, vol)
        self.assertEqual(can, sorted(can))
        db.close()

    def test_wave_by_wave_gold_state_and_active_warmup(self):
        from src.lineagecache_ivm.eval_oracle import row_truth_accuracy
        trace = build_trace(self.catalog, self.catalog.keys(), seed=42,
                            n_tasks=16, w=0.25, M=4, c=4, n_specs=4,
                            part="test", name_offset=0, smoke=True)
        self.assertEqual(trace.warmup_timed_spec_overlap_count, 0)
        self.assertEqual(len(trace.warmup_tasks), 4)
        self.assertEqual({(t.db_key, t.partition) for t in trace.warmup_tasks},
                         {(t.db_key, t.partition) for t in trace.tasks})
        backend = SimulatedBackend(concurrency=4)
        register_rows(backend, self.catalog)
        runner = MethodRunner(trace.initial_rows_by_db, trace.bucket_maps,
                              backend, Embedder(real=False), UNCACHED_LOTUS,
                              tau_sem=0.5, salt="test:gold", seed=42,
                              concurrency=4)
        res = runner.run_trace(trace)
        runner.close()
        for o in res.outcomes:
            acc = row_truth_accuracy(o.output, trace.gold_outputs[o.task_id])
            self.assertEqual(acc, 1.0, f"wave-by-wave gold mismatch on {o.task_id}")

    def test_depth2_patch_chain_and_dmax_fallback(self):
        eps = [ep for ep in build_delta_episodes(
            self.catalog, self.catalog.keys(), seed=42, per_point=2, M=12,
            ks=(1,), name_offset=8000) if ep.depth == 2]
        self.assertTrue(eps)
        backend = SimulatedBackend(concurrency=2)
        register_rows(backend, self.catalog)
        res = run_delta_episodes(eps, backend, Embedder(real=False), FULL,
                                 tau_sem=0.5, salt="test:d2", seed=42,
                                 concurrency=2)
        ep = eps[0]
        rec = res[ep.episode_id]
        self.assertEqual(rec["advance"].delta_patch, 1)
        self.assertEqual(rec["post"].delta_patch, 1)
        depths = [v.chain_depth for v in rec["engine"]._vmap.values()]
        self.assertIn(2, depths)


if __name__ == "__main__":
    unittest.main()
