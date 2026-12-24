"""SIREAD row/column/predicate epochs, V_map reuse and phantom soundness."""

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
from src.lineagecache_ivm.models import (FULL, NO_PHANTOM_GUARD, SEMMV_UNARY,
                                         TaskPlan, UNCACHED_LOTUS)
from src.lineagecache_ivm.runner import run_pair_scenarios
from src.lineagecache_ivm.workload import (SQL_TEMPLATE, build_pair_scenarios,
                                           flag_rule_text, make_paraphrases)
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


class TestSireadAndVmap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = discover(allow_fallback=True)
        cls.key = cls.catalog.keys()[0]
        cls.spec = cls.catalog.dbs[cls.key]

    def test_per_column_row_and_predicate_epochs(self):
        rows = self.spec.active_rows[:4]
        bmap = {int(r.rid): 0 for r in rows}
        db = RuntimeDB(self.key, rows, bmap)
        rid = int(rows[0].rid)
        e_text = db.col_epoch("items", rid, "text")
        e_prio = db.col_epoch("items", rid, "priority")
        e_full = db.full_row_epoch("items", rid)
        pred0 = db.predicate_epoch("items", 0)
        db.update_metadata(rid, "view_count", 77)
        self.assertEqual(db.col_epoch("items", rid, "text"), e_text)
        self.assertGreater(db.full_row_epoch("items", rid), e_full)
        self.assertEqual(db.predicate_epoch("items", 0), pred0)
        db.update_operational(rid, score=12.0, priority=5, status="critical")
        self.assertGreater(db.col_epoch("items", rid, "priority"), e_prio)
        self.assertGreater(db.col_epoch("items", rid, "status"), 0)
        new_rid = max(int(r.rid) for r in rows) + 1
        db.insert_row({
            "rid": new_rid, "bucket": 0, "text": "inserted text",
            "text2": "ctx", "score": 1.0, "priority": 3, "status": "active",
            "updated_at": "2025-01-01 00:00:00", "view_count": 0,
            "detail_text": "inserted detail",
        })
        self.assertGreater(db.predicate_epoch("items", 0), pred0)
        self.assertTrue(db.row_exists(new_rid))
        pred1 = db.predicate_epoch("items", 0)
        db.delete_row(new_rid)
        self.assertGreater(db.predicate_epoch("items", 0), pred1)
        self.assertFalse(db.row_exists(new_rid))
        db.close()

    def test_vmap_clean_hit_and_metadata_absorption(self):
        backend = SimulatedBackend(concurrency=2)
        register_rows(backend, self.catalog)
        rows = self.spec.active_rows[:4]
        bmap = {int(r.rid): 0 for r in rows}
        db = RuntimeDB(self.key, rows, bmap)
        eng = LineageCacheEngine(db, backend, Embedder(real=False), FULL,
                                 tau_sem=0.5, salt="test:vmap", seed=42)
        task = _mini_task(self.spec, limit=4)
        o1 = eng.handle_query(task)
        self.assertEqual(o1.calls_full, 1)
        o2 = eng.handle_query(task)
        self.assertEqual(o2.clean_hit, 1)
        self.assertEqual(o2.calls_full + o2.calls_patch, 0)
        self.assertEqual(o2.vmap_hits, 4)
        db.update_metadata(int(rows[0].rid), "view_count", 999)
        o3 = eng.handle_query(task)
        self.assertEqual(o3.clean_hit, 1)
        self.assertEqual(o3.calls_full + o3.calls_patch, 0)
        self.assertEqual(o3.vmap_hits, 4)
        # Old text epoch snapshot must be advanced only for dirty rows; benign
        # text update triggers exactly one patch call, clean rows reuse V_map.
        db.update_text(int(rows[0].rid), rows[0].text,
                       text2=rows[0].text2,
                       detail_text=str(rows[0].detail_text) + " note")
        o4 = eng.handle_query(task)
        self.assertEqual(o4.delta_patch, 1)
        self.assertEqual(o4.calls_patch, 1)
        self.assertEqual(o4.calls_full, 0)
        self.assertEqual(o4.vmap_hits, 3)
        self.assertEqual(o4.dirty_rows, 1)
        db.close()

    def _run_stratum(self, stratum, cfg=FULL):
        scenarios = build_pair_scenarios(
            self.catalog, self.catalog.keys(), seed=42, per_stratum=1, M=4,
            name_offset=4000)
        scs = [sc for sc in scenarios if sc.stratum == stratum]
        self.assertTrue(scs)
        backend = SimulatedBackend(concurrency=2)
        register_rows(backend, self.catalog)
        emb = Embedder(real=False)
        out = run_pair_scenarios(scs, backend, emb, cfg, tau_sem=0.5,
                                 salt="test:ph:" + cfg.name, seed=42,
                                 concurrency=2)
        return scs, out

    def test_insert_phantom_full_vs_no_phantom_guard(self):
        scs, full = self._run_stratum("INS", FULL)
        sc = scs[0]
        sid = sc.scenario_id
        inserted_rid = str(int(sc.mutations[0].rid))
        self.assertIn(inserted_rid,
                      full[sid]["post"].output.get("row_assessments", {}))
        self.assertEqual(full[sid]["post"].delta_patch, 1)
        _, noph = self._run_stratum("INS", NO_PHANTOM_GUARD)
        self.assertEqual(noph[sid]["post"].clean_hit, 1)
        self.assertEqual(noph[sid]["post"].calls_full +
                         noph[sid]["post"].calls_patch, 0)
        self.assertNotIn(inserted_rid,
                         noph[sid]["post"].output.get("row_assessments", {}))
        _, sem = self._run_stratum("INS", SEMMV_UNARY)
        self.assertNotIn(inserted_rid,
                         sem[sid]["post"].output.get("row_assessments", {}))

    def test_semmv_pure_insert_stays_stale_but_refreshes_on_update(self):
        backend = SimulatedBackend(concurrency=2)
        register_rows(backend, self.catalog)
        rows = self.spec.active_rows[:4]
        bmap = {int(r.rid): 0 for r in rows}
        db = RuntimeDB(self.key, rows, bmap)
        eng = LineageCacheEngine(db, backend, Embedder(real=False),
                                 SEMMV_UNARY, tau_sem=0.5,
                                 salt="test:semmv-refresh", seed=42)
        task = _mini_task(self.spec, limit=5)
        o1 = eng.handle_query(task)
        self.assertEqual(o1.calls_full, 1)
        prior_keys = set(o1.output.get("row_assessments", {}).keys())
        self.assertEqual(len(prior_keys), 4)
        new_rid = max(int(r.rid) for r in rows) + 1
        db.insert_row({
            "rid": new_rid, "bucket": 0, "text": "inserted text",
            "text2": "ctx", "score": 1.0, "priority": 3,
            "status": "active", "updated_at": "2025-01-01 00:00:00",
            "view_count": 0, "detail_text": "inserted detail",
        })
        # Pure INSERT without SIREAD predicate guard: stale clean hit, the
        # inserted row is invisible and no LLM call is issued.
        o2 = eng.handle_query(task)
        self.assertEqual(o2.clean_hit, 1)
        self.assertEqual(o2.calls_full + o2.calls_patch, 0)
        self.assertNotIn(str(new_rid),
                         o2.output.get("row_assessments", {}))
        # An unrelated known-row update must force live-row reevaluation and
        # admit the previously invisible insert (no permanent row filtering).
        rid0 = int(rows[0].rid)
        db.update_operational(rid0, score=77.0, priority=5,
                              status="critical")
        o3 = eng.handle_query(task)
        self.assertEqual(o3.delta_patch, 1)
        self.assertEqual(o3.calls_patch, 1)
        self.assertIn(str(new_rid),
                      o3.output.get("row_assessments", {}))
        self.assertEqual(len(o3.output.get("row_assessments", {})), 5)
        db.close()

    def test_delete_stratum_full_removes_row(self):
        scs, full = self._run_stratum("DEL", FULL)
        sc = scs[0]
        sid = sc.scenario_id
        deleted_rid = str(int(sc.mutations[0].rid))
        self.assertNotIn(deleted_rid,
                         full[sid]["post"].output.get("row_assessments", {}))
        self.assertEqual(full[sid]["post"].clean_hit, 1)
        self.assertEqual(full[sid]["post"].rows_total, 3)


if __name__ == "__main__":
    unittest.main()
