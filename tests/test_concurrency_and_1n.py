"""Round-6 adversarial freshness, 1:N WAL, and concurrency tests."""

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from src.lineagecache_ivm.backend import SimulatedBackend
from src.lineagecache_ivm.db import RuntimeDB
from src.lineagecache_ivm.db1n import RuntimeDB1N
from src.lineagecache_ivm.engine import LineageCacheEngine
from src.lineagecache_ivm.models import (
    ABLATION_UNSAFE_POST_LINEAGE_CPU, FAIR_ROW_CACHE_B4_COL,
    FAIR_ROW_CACHE_B4_FULLROW, FAIR_ROW_CACHE_MONOLITHIC, PB_B1, PB_B4,
    PREFIXBATCH, R6_ABLATION_NO_PHANTOM_GUARD, R6_LCIVM_B1,
    UNCACHED_PREFIXBATCH, RowRecord, TaskPlan)
from src.lineagecache_ivm.sqlast import parse_select


LABELS = ("supports_high", "supports_low", "refutes_high", "refutes_low")
POS = "supports_high"
QUESTION = "Read the evidence and claim; classify supports or refutes."

QA_SQL = (
    "SELECT p.parent_id AS parent_id, c.child_id AS child_id, "
    "c.text AS text, c.text2 AS text2, c.detail_text AS detail_text, "
    "p.priority AS priority, p.status AS status, "
    "c.child_priority AS child_priority, c.child_status AS child_status "
    "FROM parents p JOIN children c ON c.parent_id = p.parent_id "
    "WHERE p.bucket = :bucket "
    "ORDER BY p.priority DESC, c.child_priority DESC, c.child_id ASC "
    "LIMIT :limit")

QB_SQL = (
    "SELECT c.text AS text, c.text2 AS text2, c.detail_text AS detail_text, "
    "p.status AS status, c.child_status AS child_status, "
    "c.child_priority AS child_priority, p.priority AS priority, "
    "c.child_id AS child_id, p.parent_id AS parent_id "
    "FROM parents p JOIN children c ON c.parent_id = p.parent_id "
    "WHERE p.bucket = :bucket "
    "ORDER BY p.priority DESC, c.child_id ASC LIMIT :limit")


def make_task(sql_template, *, task_id="T", partition=0, limit=30,
              db_key="db") -> TaskPlan:
    return TaskPlan(
        task_id=task_id, spec_id=task_id, db_key=db_key,
        query_text="Review the cohort claims",
        sql_template=sql_template, partition=partition, limit=limit,
        label_question=QUESTION, unit_name="claim",
        allowed_labels=LABELS, positive_label=POS,
        flag_rule="Flag critical or high-priority supported claims.",
        phase="test", part="test")


def make_records(n=8, priority=2, status="active"):
    return [
        RowRecord("db", i, f"Sentence {i} supports the claim.",
                  text2=f"page={i}", detail_text=f"id={i}",
                  meta={"priority": priority, "status": status,
                        "updated_at": f"2024-01-{i:02d} 08:00:00",
                        "view_count": i},
                  label="supports_low" if priority < 3 else "supports_high")
        for i in range(1, n + 1)
    ]


def register_records(backend, records):
    for r in records:
        backend.register_row(
            QUESTION, r.text, r.text2, r.detail_text,
            r.label, r.semantic_class or "supports")


def new_db1n(records, bucket=0):
    return RuntimeDB1N("db", records, {int(r.rid): int(bucket) for r in records})


def make_engine(db, backend, cfg, salt="t"):
    return LineageCacheEngine(db, backend, None, replace(cfg), 0.5, salt,
                              seed=42)


def fresh_output(db, backend, task, cfg=UNCACHED_PREFIXBATCH, salt="fresh"):
    eng = LineageCacheEngine(db, backend, None, replace(cfg), 0.5, salt,
                             seed=42)
    return eng.handle_query(task).output


def synth(out):
    s = out.get("synthesis", {})
    return (s.get("flagged_count"), tuple(s.get("top_flagged_ids", [])),
            tuple(sorted((s.get("category_counts") or {}).items())))


class GateBackend:
    """Wrap SimulatedBackend and hold selected task probes on a barrier."""

    def __init__(self, inner, gates):
        self.inner = inner
        self.gates = dict(gates)
        self.entered = {k: threading.Event() for k in self.gates}
        self.release = {k: threading.Event() for k in self.gates}
        self._seen = set()
        self._lock = threading.Lock()
        self.responses = {}

    def probe(self, req):
        tid = str(req.meta.get("task_id", ""))
        if tid in self.gates:
            with self._lock:
                first = tid not in self._seen
                if first:
                    self._seen.add(tid)
            if first:
                self.entered[tid].set()
                self.release[tid].wait(timeout=5.0)
        parsed = self.inner._parse_prompt(req.prompt)
        _obj, text = self.inner._assess(parsed)
        rec = json.loads(text).get("rows", {})
        with self._lock:
            self.responses.setdefault(tid, []).append(rec)
        return self.inner.probe(req)

    def probe_many(self, reqs):
        return [self.probe(r) for r in reqs]

    def __getattr__(self, name):
        return getattr(self.inner, name)


class TestReviewerCounterexamples(unittest.TestCase):
    def _fixture(self, method, priority=2, status="active"):
        rows = make_records(4, priority=priority, status=status)
        db = RuntimeDB("db", rows, {r.rid: 0 for r in rows})
        self.addCleanup(db.close)
        backend = SimulatedBackend()
        register_records(backend, rows)
        return db, backend

    def test_01_direct_update_flag_b1(self):
        db, be = self._fixture(PB_B1)
        eng = make_engine(db, be, PB_B1)
        task = make_task("SELECT i.rid AS rid, i.text AS text, i.text2 AS text2, i.score AS score, i.priority AS priority, i.status AS status, d.detail_text AS detail_text FROM items i JOIN details d ON d.rid = i.rid WHERE i.bucket = :bucket ORDER BY i.rid DESC LIMIT :limit", task_id="A", partition=0, limit=4)
        self.assertEqual(eng.handle_query(task).output["synthesis"]["flagged_count"], 0)
        db.update_operational(1, status="critical")
        self.assertEqual(eng.handle_query(task).output["synthesis"]["flagged_count"], 1)

    def test_02_cross_query_refresh_b4(self):
        from src.lineagecache_ivm.sqlast import default_query_template, alt_query_template
        db, be = self._fixture(PB_B4)
        eng = make_engine(db, be, PB_B4)
        qa = make_task(default_query_template(), task_id="A", limit=4)
        qb = make_task(alt_query_template(), task_id="B", limit=4)
        self.assertEqual(eng.handle_query(qa).output["synthesis"]["flagged_count"], 0)
        db.update_operational(1, status="critical")
        self.assertEqual(eng.handle_query(qb).output["synthesis"]["flagged_count"], 1)
        self.assertEqual(eng.handle_query(qa).output["synthesis"]["flagged_count"], 1)

    def test_03_delete_same_pk_reinsert(self):
        from src.lineagecache_ivm.sqlast import default_query_template
        db, be = self._fixture(PB_B4)
        eng = make_engine(db, be, PB_B4)
        task = make_task(default_query_template(), task_id="A", limit=4)
        self.assertEqual(eng.handle_query(task).output["synthesis"]["flagged_count"], 0)
        db.delete_row(1)
        db.insert_row(dict(rid=1, bucket=0, text="Sentence 1 supports the claim.",
                           priority=2, status="critical", score=0.0,
                           view_count=0, detail_text="id=1", text2="page=1"))
        self.assertEqual(eng.handle_query(task).output["synthesis"]["flagged_count"], 1)

    def test_04_state_eq_cutoff_recomputes_topk_on_priority_change(self):
        from src.lineagecache_ivm.sqlast import default_query_template
        db, be = self._fixture(PB_B4, priority=3, status="critical")
        eng = make_engine(db, be, PB_B4)
        task = make_task(default_query_template(), task_id="A", limit=4)
        top0 = eng.handle_query(task).output["synthesis"]["top_flagged_ids"]
        self.assertEqual(top0, ["1", "2", "3"])
        db.update_operational(4, priority=4)
        out = eng.handle_query(task)
        self.assertEqual(out.state_eq_cutoff, 1)
        self.assertEqual(out.output["synthesis"]["top_flagged_ids"],
                         ["4", "1", "2"])

    def test_05_state_eq_cutoff_cross_query_topk(self):
        from src.lineagecache_ivm.sqlast import default_query_template, alt_query_template
        db, be = self._fixture(PB_B4, priority=3, status="critical")
        eng = make_engine(db, be, PB_B4)
        qa = make_task(default_query_template(), task_id="A", limit=4)
        qb = make_task(alt_query_template(), task_id="B", limit=4)
        eng.handle_query(qa)
        db.update_operational(4, priority=4)
        eng.handle_query(qb)
        self.assertEqual(eng.handle_query(qa).output["synthesis"]["top_flagged_ids"],
                         ["4", "1", "2"])


class TestRuntimeDB1N(unittest.TestCase):
    def setUp(self):
        self.records = make_records(12)
        self.db = new_db1n(self.records)
        self.addCleanup(self.db.close)
        self.plan = parse_select(QA_SQL)

    def test_06_wal_file_backed_schema(self):
        self.assertEqual(self.db.wal_mode(), "wal")
        self.assertTrue(os.path.exists(self.db.path))
        snap = self.db.execute_snapshot_query(self.plan, 0, 30)
        self.assertEqual(len(snap.rows), 12)
        tabs = {r[0] for r in self.db.writer.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertIn("parents", tabs)
        self.assertIn("children", tabs)
        self.assertGreaterEqual(len({r["parent_id"] for r in snap.rows}), 3)
        self.assertEqual(len({r["rid"] for r in snap.rows}), 12)

    def test_07_child_insert_membership_and_predicate_epoch(self):
        s0 = self.db.execute_snapshot_query(self.plan, 0, 30)
        pid = s0.rows[0]["parent_id"]
        self.db.insert_child(101, pid, "Inserted evidence supports X.",
                             "page=new", "id=new", 3, "active", "2025")
        s1 = self.db.execute_snapshot_query(self.plan, 0, 30)
        self.assertEqual(len(s1.rows), len(s0.rows) + 1)
        self.assertGreater(s1.predicate_epoch("parents", 0),
                           s0.predicate_epoch("parents", 0))
        self.assertIn(101, {r["child_id"] for r in s1.rows})

    def test_08_child_delete_removes_joined_tuple(self):
        s0 = self.db.execute_snapshot_query(self.plan, 0, 30)
        cid = s0.rows[0]["child_id"]
        self.db.delete_child(cid)
        s1 = self.db.execute_snapshot_query(self.plan, 0, 30)
        self.assertEqual(len(s1.rows), len(s0.rows) - 1)
        self.assertNotIn(cid, {r["child_id"] for r in s1.rows})

    def test_09_fk_parent_key_migration_moves_tuple(self):
        s0 = self.db.execute_snapshot_query(self.plan, 0, 30)
        cid = s0.rows[0]["child_id"]
        old_pid = s0.rows[0]["parent_id"]
        new_pid = max(r["parent_id"] for r in s0.rows)
        if new_pid == old_pid:
            new_pid = min(r["parent_id"] for r in s0.rows)
        self.db.migrate_child(cid, new_pid)
        s1 = self.db.execute_snapshot_query(self.plan, 0, 30)
        moved = [r for r in s1.rows if r["child_id"] == cid]
        self.assertEqual(len(moved), 1)
        self.assertEqual(moved[0]["parent_id"], new_pid)
        self.assertNotEqual(old_pid, new_pid)

    def test_10_delete_reinsert_same_pk_new_generation(self):
        s0 = self.db.execute_snapshot_query(self.plan, 0, 30)
        row0 = s0.rows[0]
        cid, pid = row0["child_id"], row0["parent_id"]
        rid_s = str(row0["rid"])
        e0 = s0.col_epoch("children", rid_s, "text")
        self.db.delete_child(cid)
        self.db.insert_child(cid, pid, "Sentence 1 supports the claim.",
                             "page=1", "id=1", 2, "critical", "2025")
        s1 = self.db.execute_snapshot_query(self.plan, 0, 30)
        self.assertGreater(s1.col_epoch("children", rid_s, "text"), e0)
        self.assertEqual(s1.predicate_epoch("parents", 0) > 0, True)

    def test_11_child_text_update_only_child_column_epochs(self):
        s0 = self.db.execute_snapshot_query(self.plan, 0, 30)
        row0 = s0.rows[0]
        rid_s = str(row0["rid"])
        cid = row0["child_id"]
        e_parent = s0.col_epoch("parents", rid_s, "priority")
        e_text = s0.col_epoch("children", rid_s, "text")
        self.db.update_child_text(cid, "Changed text", "page=x", "id=x")
        s1 = self.db.execute_snapshot_query(self.plan, 0, 30)
        self.assertEqual(s1.col_epoch("parents", rid_s, "priority"), e_parent)
        self.assertGreater(s1.col_epoch("children", rid_s, "text"), e_text)

    def test_12_parent_metadata_unprojected_keeps_projected_epochs(self):
        s0 = self.db.execute_snapshot_query(self.plan, 0, 30)
        row0 = s0.rows[0]
        rid_s = str(row0["rid"])
        pid = row0["parent_id"]
        e_prio = s0.col_epoch("parents", rid_s, "priority")
        e_full0 = s0.full_epoch("parents", rid_s)
        self.db.update_parent(pid, view_count=12345, updated_at="2026")
        s1 = self.db.execute_snapshot_query(self.plan, 0, 30)
        self.assertEqual(s1.col_epoch("parents", rid_s, "priority"), e_prio)
        self.assertGreater(s1.full_epoch("parents", rid_s), e_full0)

    def test_13_parent_priority_update_dirty_both_parent_and_projected_epoch(self):
        s0 = self.db.execute_snapshot_query(self.plan, 0, 30)
        pid = s0.rows[0]["parent_id"]
        row0 = s0.rows[0]
        rid_s = str(row0["rid"])
        e_prio = s0.col_epoch("parents", rid_s, "priority")
        self.db.update_parent(pid, priority=4)
        s1 = self.db.execute_snapshot_query(self.plan, 0, 30)
        rows = {r["rid"]: r for r in s1.rows}
        self.assertEqual(rows[row0["rid"]]["priority"], 4)
        self.assertGreater(s1.col_epoch("parents", rid_s, "priority"), e_prio)


class TestLineage1NFreshness(unittest.TestCase):
    def setUp(self):
        self.records = make_records(8)
        self.db = new_db1n(self.records)
        self.addCleanup(self.db.close)
        self.backend = SimulatedBackend()
        register_records(self.backend, self.records)
        self.qa = make_task(QA_SQL, task_id="QA", limit=30)
        self.qb = make_task(QB_SQL, task_id="QB", limit=30)

    def _check_fresh(self, eng, task):
        got = eng.handle_query(task).output
        fresh = fresh_output(self.db, self.backend, task)
        self.assertEqual(synth(got), synth(fresh))
        self.assertEqual(set(got["row_assessments"].keys()),
                         set(fresh["row_assessments"].keys()))
        return got

    def test_14_child_insert_visible_after_cache(self):
        eng = make_engine(self.db, self.backend, PB_B4)
        self._check_fresh(eng, self.qa)
        pid = self.db.execute_snapshot_query(parse_select(QA_SQL), 0, 30).rows[0]["parent_id"]
        self.db.insert_child(201, pid, "Inserted text supports the claim.",
                             "page=new", "id=new", 4, "critical", "2025")
        reg = RowRecord("db", 201, "Inserted text supports the claim.",
                        "page=new", "id=new",
                        meta={"priority": 4, "status": "critical"},
                        label="supports_high")
        register_records(self.backend, [reg])
        out = self._check_fresh(eng, self.qa)
        snap1 = self.db.execute_snapshot_query(parse_select(QA_SQL), 0, 30)
        new_rid = next(r["rid"] for r in snap1.rows
                       if r["child_id"] == 201)
        self.assertIn(str(new_rid), out["row_assessments"])
        self.assertGreater(len(out["row_assessments"]), 8)

    def test_15_child_delete_removes_row_after_cache(self):
        eng = make_engine(self.db, self.backend, PB_B4)
        out0 = self._check_fresh(eng, self.qa)
        cid = self.db.execute_snapshot_query(parse_select(QA_SQL), 0, 30).rows[0]["child_id"]
        self.db.delete_child(cid)
        out1 = self._check_fresh(eng, self.qa)
        self.assertEqual(len(out1["row_assessments"]),
                         len(out0["row_assessments"]) - 1)
        self.assertFalse(any(k.endswith(str(cid)) for k in
                             out1["row_assessments"].keys()))

    def test_16_fk_migration_fresh_source_and_destination(self):
        eng = make_engine(self.db, self.backend, PB_B4)
        self._check_fresh(eng, self.qa)
        snap = self.db.execute_snapshot_query(parse_select(QA_SQL), 0, 30)
        cid = snap.rows[0]["child_id"]
        old_pid = snap.rows[0]["parent_id"]
        new_pid = [p for p in {r["parent_id"] for r in snap.rows}
                   if p != old_pid][0]
        self.db.migrate_child(cid, new_pid)
        out = self._check_fresh(eng, self.qa)
        snap1 = self.db.execute_snapshot_query(parse_select(QA_SQL), 0, 30)
        moved = next(r for r in snap1.rows if r["child_id"] == cid)
        self.assertIn(str(moved["rid"]), out["row_assessments"])
        self.assertEqual(len(out["row_assessments"]), 8)
        self._check_fresh(eng, self.qb)

    def test_17_delete_reinsert_same_pk_fresh(self):
        eng = make_engine(self.db, self.backend, PB_B4)
        self._check_fresh(eng, self.qa)
        snap = self.db.execute_snapshot_query(parse_select(QA_SQL), 0, 30)
        row0 = snap.rows[0]
        cid, pid = row0["child_id"], row0["parent_id"]
        self.db.delete_child(cid)
        self.db.insert_child(cid, pid, "Sentence NEW supports the claim.",
                             "page=new", "id=new", 2, "critical", "2025")
        rec = RowRecord("db", cid, "Sentence NEW supports the claim.",
                        "page=new", "id=new",
                        meta={"priority": 2, "status": "critical"},
                        label="supports_low")
        register_records(self.backend, [rec])
        out = self._check_fresh(eng, self.qa)
        self.assertEqual(len(out["row_assessments"]), 8)

    def test_18_cross_query_qA_qB_shared_vmap_aggregate_fresh(self):
        eng = make_engine(self.db, self.backend, PB_B4)
        self._check_fresh(eng, self.qa)
        snap = self.db.execute_snapshot_query(parse_select(QA_SQL), 0, 30)
        cid = snap.rows[0]["child_id"]
        self.db.update_child_operational(cid, child_status="critical")
        self._check_fresh(eng, self.qb)
        self._check_fresh(eng, self.qa)
        # Cross-template churn with two independent status flips.
        cid2 = snap.rows[1]["child_id"]
        self.db.update_child_operational(cid2, child_status="critical")
        self._check_fresh(eng, self.qb)
        self._check_fresh(eng, self.qa)

    def test_19_priority_parent_update_reorders_topk(self):
        recs = make_records(8, priority=3, status="critical")
        db = new_db1n(recs)
        self.addCleanup(db.close)
        be = SimulatedBackend()
        register_records(be, recs)
        eng = make_engine(db, be, PB_B4)
        task = make_task(QA_SQL, task_id="QA", limit=30)
        out0 = eng.handle_query(task).output
        top0 = out0["synthesis"]["top_flagged_ids"]
        self.assertEqual(len(top0), 3)
        snap = db.execute_snapshot_query(parse_select(QA_SQL), 0, 30)
        # Raise a parent with lower effective priority to 4.
        low = min(snap.rows, key=lambda r: (r["priority"], -int(r["rid"])))
        db.update_parent(low["parent_id"], priority=4)
        out1 = eng.handle_query(task).output
        fresh = fresh_output(db, be, task)
        self.assertEqual(synth(out1), synth(fresh))

    def test_20_child_priority_update_reorders_topk(self):
        recs = make_records(8, priority=3, status="critical")
        db = new_db1n(recs)
        self.addCleanup(db.close)
        be = SimulatedBackend()
        register_records(be, recs)
        eng = make_engine(db, be, PB_B4)
        task = make_task(QA_SQL, task_id="QA", limit=30)
        eng.handle_query(task)
        snap = db.execute_snapshot_query(parse_select(QA_SQL), 0, 30)
        low = min(snap.rows, key=lambda r: (r["priority"], -int(r["rid"])))
        db.update_child_operational(low["child_id"], child_priority=5,
                                    child_status="critical")
        out1 = eng.handle_query(task).output
        fresh = fresh_output(db, be, task)
        self.assertEqual(synth(out1), synth(fresh))

    def test_21_child_status_update_updates_flag(self):
        eng = make_engine(self.db, self.backend, PB_B4)
        out0 = eng.handle_query(self.qa).output
        self.assertEqual(out0["synthesis"]["flagged_count"], 0)
        snap = self.db.execute_snapshot_query(parse_select(QA_SQL), 0, 30)
        cid = snap.rows[0]["child_id"]
        self.db.update_child_operational(cid, child_status="critical")
        out1 = eng.handle_query(self.qa).output
        self.assertGreaterEqual(out1["synthesis"]["flagged_count"], 1)
        self.assertEqual(synth(out1), synth(
            fresh_output(self.db, self.backend, self.qa)))

    def test_22_no_phantom_guard_leaks_child_insert_phantom(self):
        eng = make_engine(self.db, self.backend, R6_ABLATION_NO_PHANTOM_GUARD)
        eng.handle_query(self.qa)
        snap = self.db.execute_snapshot_query(parse_select(QA_SQL), 0, 30)
        pid = snap.rows[0]["parent_id"]
        self.db.insert_child(202, pid, "Inserted text supports the claim.",
                             "page=new", "id=new", 4, "critical", "2025")
        rec = RowRecord("db", 202, "Inserted text supports the claim.",
                        "page=new", "id=new",
                        meta={"priority": 4, "status": "critical"},
                        label="supports_high")
        register_records(self.backend, [rec])
        out = eng.handle_query(self.qa)
        live = fresh_output(self.db, self.backend, self.qa)
        self.assertLess(len(out.output["row_assessments"]),
                        len(live["row_assessments"]))
        self.assertGreater(out.clean_hit, 0)

    def test_23_no_phantom_guard_leaks_fk_migration_phantom(self):
        recs = make_records(8, priority=2)
        # Two buckets so a moved child can enter a cached destination bucket
        # whose existing tuples/epochs are otherwise untouched.
        bmap = {int(r.rid): (0 if int(r.rid) <= 4 else 1) for r in recs}
        db = RuntimeDB1N("db", recs, bmap)
        self.addCleanup(db.close)
        be = SimulatedBackend()
        register_records(be, recs)
        snap0 = db.execute_snapshot_query(parse_select(QA_SQL), 0, 30)
        snap1 = db.execute_snapshot_query(parse_select(QA_SQL), 1, 30)
        dest_pid = snap1.rows[0]["parent_id"]
        move_row = snap0.rows[-1]
        cid = move_row["child_id"]
        src_pid = move_row["parent_id"]
        self.assertNotEqual(src_pid, dest_pid)
        eng = make_engine(db, be, R6_ABLATION_NO_PHANTOM_GUARD)
        task = make_task(QA_SQL, task_id="QA1", partition=1, limit=30)
        first = eng.handle_query(task)
        self.assertEqual(len(first.output["row_assessments"]), 4)
        db.migrate_child(cid, dest_pid)
        out = eng.handle_query(task)
        live = fresh_output(db, be, task, R6_ABLATION_NO_PHANTOM_GUARD)
        got_keys = set(out.output["row_assessments"].keys())
        live_keys = set(live["row_assessments"].keys())
        # Without SIREAD guards the migrated tuple is invisible (phantom leak).
        self.assertEqual(len(live_keys), 5)
        self.assertEqual(out.clean_hit, 1)
        self.assertEqual(len(got_keys), 4)
        self.assertTrue(got_keys.issubset(live_keys))

    def test_24_b1_zero_row_disagreement_on_fixed_snapshot(self):
        eng = make_engine(self.db, self.backend, R6_LCIVM_B1)
        out_cached = eng.handle_query(self.qa).output
        out_cached2 = eng.handle_query(self.qa).output
        fresh = fresh_output(self.db, self.backend, self.qa, R6_LCIVM_B1)
        diffs = 0
        total = 0
        for rid, g in fresh["row_assessments"].items():
            total += 1
            p = out_cached["row_assessments"].get(rid, {})
            if (str(p.get("label")) != str(g.get("label")) or
                    bool(p.get("flag")) != bool(g.get("flag"))):
                diffs += 1
        self.assertEqual(diffs, 0, f"{diffs}/{total}")
        self.assertEqual(out_cached["row_assessments"],
                         out_cached2["row_assessments"])

    def test_25_fair_row_cache_all_three_fresh_and_no_phantom(self):
        for cfg in (FAIR_ROW_CACHE_MONOLITHIC, FAIR_ROW_CACHE_B4_FULLROW,
                    FAIR_ROW_CACHE_B4_COL):
            with self.subTest(cfg=cfg.name):
                recs = make_records(8)
                db = new_db1n(recs)
                be = SimulatedBackend()
                register_records(be, recs)
                try:
                    eng = make_engine(db, be, cfg, salt=cfg.name)
                    out0 = eng.handle_query(self.qa).output
                    self.assertEqual(len(out0["row_assessments"]), 8)
                    snap = db.execute_snapshot_query(
                        parse_select(QA_SQL), 0, 30)
                    pid = snap.rows[0]["parent_id"]
                    db.insert_child(301, pid, "Inserted new evidence.",
                                    "p", "d", 4, "critical", "2025")
                    rec = RowRecord("db", 301, "Inserted new evidence.",
                                    "p", "d",
                                    meta={"priority": 4, "status": "critical"},
                                    label="supports_high")
                    register_records(be, [rec])
                    out1 = eng.handle_query(self.qa).output
                    fresh = fresh_output(db, be, self.qa)
                    self.assertEqual(set(out1["row_assessments"].keys()),
                                     set(fresh["row_assessments"].keys()))
                    self.assertEqual(synth(out1), synth(fresh))
                    self.assertEqual(eng.stats["vmap_late_finisher_suppressed"], 0)
                finally:
                    db.close()

    def test_26_fair_row_cache_per_query_scope(self):
        eng = make_engine(self.db, self.backend, FAIR_ROW_CACHE_B4_COL)
        out_a = eng.handle_query(self.qa).output
        self.assertGreater(len(eng._row_cache), 0)
        templates = {k[1] for k in eng._row_cache.keys()}
        self.assertEqual(templates, {QA_SQL})
        out_b = eng.handle_query(self.qb).output
        templates = {k[1] for k in eng._row_cache.keys()}
        self.assertEqual(templates, {QA_SQL, QB_SQL})
        self.assertEqual(len(out_a["row_assessments"]),
                         len(out_b["row_assessments"]))

    def test_27_state_eq_cutoff_with_prefixbatch_recomputes_aggregate(self):
        recs = make_records(8, priority=3, status="critical")
        db = new_db1n(recs)
        self.addCleanup(db.close)
        be = SimulatedBackend()
        register_records(be, recs)
        eng = make_engine(db, be, PB_B4)
        task = make_task(QA_SQL, task_id="QA", limit=30)
        eng.handle_query(task)
        snap = db.execute_snapshot_query(parse_select(QA_SQL), 0, 30)
        # Change priority within the same HIGH band so label/flag stay equal.
        row = snap.rows[0]
        db.update_child_operational(row["child_id"], child_priority=5)
        out = eng.handle_query(task)
        self.assertEqual(out.state_eq_cutoff, 1)
        self.assertEqual(synth(out.output), synth(
            fresh_output(db, be, task)))


class TestConcurrencyRaces(unittest.TestCase):
    def _scenario(self, cfg):
        records = make_records(6, priority=2, status="active")
        db = new_db1n(records)
        self.addCleanup(db.close)
        inner = SimulatedBackend()
        register_records(inner, records)
        gate = GateBackend(inner, {"Q1": True})
        eng = make_engine(db, gate, cfg, salt="conc")
        task = make_task(QA_SQL, task_id="prime", limit=30)
        eng.handle_query(task)
        snap = db.execute_snapshot_query(parse_select(QA_SQL), 0, 30)
        row0 = snap.rows[0]
        cid, pid = row0["child_id"], row0["parent_id"]
        # W0: row becomes flagged; then Q1 starts and blocks in LLM.
        db.update_child_operational(cid, child_status="critical")
        q1_task = make_task(QA_SQL, task_id="Q1", limit=30)
        q1_box = {}

        def run_q1():
            q1_box["out"] = eng.handle_query(q1_task)

        t1 = threading.Thread(target=run_q1)
        t1.start()
        self.assertTrue(gate.entered["Q1"].wait(timeout=3.0),
                        "Q1 never entered LLM probe")
        # W1 commits mid-inference: flip the text to a refuting evidence row
        # and reset status to active.
        new_text = "Sentence 1 refutes the claim."
        db.update_child_cols(cid, {
            "text": new_text, "text2": "page=1", "detail_text": "id=1",
            "child_status": "active"}, "update_child_text")
        register_records(inner, [RowRecord(
            "db", 9001, new_text, "page=1", "id=1",
            meta={"priority": 2, "status": "active"},
            label="refutes_low", semantic_class="refutes")])
        # Q2 reads post-W1 snapshot and finishes before Q1.
        q2_task = make_task(QA_SQL, task_id="Q2", limit=30)
        q2_out = eng.handle_query(q2_task)
        gate.release["Q1"].set()
        t1.join(timeout=5.0)
        self.assertFalse(t1.is_alive())
        q1_out = q1_box["out"]
        # Q3 reads after all interleavings.
        q3_task = make_task(QA_SQL, task_id="Q3", limit=30)
        q3_out = eng.handle_query(q3_task)
        fresh = fresh_output(db, inner, q3_task)
        return db, inner, eng, q1_out, q2_out, q3_out, fresh, cid

    def test_28_late_finisher_fixed_engine_zero_violations(self):
        db, inner, eng, q1, q2, q3, fresh, cid = self._scenario(PB_B4)
        self.assertEqual(q1.output["synthesis"]["flagged_count"], 1)
        self.assertEqual(q2.output["synthesis"]["flagged_count"], 0)
        self.assertEqual(synth(q3.output), synth(fresh))
        self.assertEqual(q3.output["synthesis"]["flagged_count"], 0)
        self.assertGreaterEqual(eng.stats["vmap_late_finisher_suppressed"], 1)
        # VMap must retain post-W1 epochs (newer than Q1's pre-W1 snapshot).
        snap = db.execute_snapshot_query(parse_select(QA_SQL), 0, 30)
        rid_s = next(r["rid"] for r in snap.rows if r["child_id"] == cid)
        vmap_epoch = max(e[2] for e in eng._vmap[
            eng._vmap_key(make_task(QA_SQL, task_id="QA", limit=30),
                          rid_s)].epochs)
        self.assertTrue(vmap_epoch >= max(
            e[2] for e in eng._row_snapshot(
                parse_select(QA_SQL), rid_s, snap)))

    def test_29_unsafe_post_lineage_control_reproduces_violations(self):
        db, inner, eng, q1, q2, q3, fresh, cid = self._scenario(
            ABLATION_UNSAFE_POST_LINEAGE_CPU)
        violations = int(synth(q3.output) != synth(fresh))
        self.assertGreater(violations, 0,
                           "unsafe post-inference control must reproduce a race")
        self.assertEqual(eng.stats["vmap_late_finisher_suppressed"], 0)

    def test_30_mid_inference_write_fixed_no_poison(self):
        records = make_records(6, priority=2, status="active")
        db = new_db1n(records)
        self.addCleanup(db.close)
        inner = SimulatedBackend()
        register_records(inner, records)
        for cfg, expect_violation in ((PB_B4, False),
                                      (ABLATION_UNSAFE_POST_LINEAGE_CPU, True)):
            with self.subTest(cfg=cfg.name):
                # Fresh DB per subtest.
                if cfg.name != PB_B4.name:
                    db2 = new_db1n(records)
                    self.addCleanup(db2.close)
                    be2 = SimulatedBackend()
                    register_records(be2, records)
                else:
                    db2, be2 = db, inner
                gate = GateBackend(be2, {"Q1": True})
                eng = make_engine(db2, gate, cfg, salt=cfg.name)
                task0 = make_task(QA_SQL, task_id="prime", limit=30)
                eng.handle_query(task0)
                snap = db2.execute_snapshot_query(
                    parse_select(QA_SQL), 0, 30)
                cid = snap.rows[0]["child_id"]
                db2.update_child_operational(cid, child_status="critical")
                q1_task = make_task(QA_SQL, task_id="Q1", limit=30)
                box = {}

                def run_q1():
                    box["out"] = eng.handle_query(q1_task)

                th = threading.Thread(target=run_q1)
                th.start()
                self.assertTrue(gate.entered["Q1"].wait(timeout=3.0))
                new_text = "Sentence 1 refutes the claim."
                db2.update_child_cols(cid, {
                    "text": new_text, "text2": "page=1",
                    "detail_text": "id=1", "child_status": "active"},
                    "update_child_text")
                register_records(be2, [RowRecord(
                    "db", 9001, new_text, "page=1", "id=1",
                    meta={"priority": 2, "status": "active"},
                    label="refutes_low", semantic_class="refutes")])
                gate.release["Q1"].set()
                th.join(timeout=5.0)
                q3_task = make_task(QA_SQL, task_id="Q3", limit=30)
                q3 = eng.handle_query(q3_task)
                fresh = fresh_output(db2, be2, q3_task)
                violation = int(synth(q3.output) != synth(fresh))
                self.assertEqual(bool(violation), expect_violation)

    def test_31_concurrent_reader_writer_snapshot_membership_consistency(self):
        records = make_records(8)
        db = new_db1n(records)
        self.addCleanup(db.close)
        inner = SimulatedBackend()
        register_records(inner, records)
        eng = make_engine(db, inner, PB_B4, salt="rw")
        snap = db.execute_snapshot_query(parse_select(QA_SQL), 0, 30)
        pids = sorted({r["parent_id"] for r in snap.rows})
        cids = [r["child_id"] for r in snap.rows]
        violations = []
        stop = threading.Event()

        def writer():
            i = 0
            while not stop.is_set():
                cid = cids[i % len(cids)]
                db.update_child_operational(
                    cid, child_status="critical" if i % 2 == 0 else "active")
                i += 1
                time.sleep(0.0005)

        wt = threading.Thread(target=writer)
        wt.start()
        try:
            for i in range(20):
                task = make_task(QA_SQL, task_id=f"rw{i}", limit=30)
                out = eng.handle_query(task)
                snap_now = db.execute_snapshot_query(
                    parse_select(QA_SQL), 0, 30)
                live_keys = {str(r["rid"]) for r in snap_now.rows}
                got_keys = set(out.output["row_assessments"].keys())
                # Membership must match one valid SQLite snapshot; because the
                # writer only updates status, membership is invariant here.
                if got_keys != live_keys:
                    violations.append((i, len(got_keys), len(live_keys)))
                ra = out.output["row_assessments"]
                syn = out.output["synthesis"]
                if int(syn["flagged_count"]) != sum(
                        1 for v in ra.values() if bool(v.get("flag"))):
                    violations.append((i, "aggregate_inconsistent"))
        finally:
            stop.set()
            wt.join(timeout=3.0)
        self.assertEqual(violations, [])

    def test_32_barrier_write_between_snapshot_and_probe_is_safe(self):
        # Write exactly between two queries on a shared engine; fixed snapshot
        # lineage must never let the older read poison later reads.
        records = make_records(5)
        db = new_db1n(records)
        self.addCleanup(db.close)
        be = SimulatedBackend()
        register_records(be, records)
        eng = make_engine(db, be, PREFIXBATCH)
        t = make_task(QA_SQL, task_id="a", limit=30)
        for i in range(5):
            snap = db.execute_snapshot_query(parse_select(QA_SQL), 0, 30)
            cid = snap.rows[i % len(snap.rows)]["child_id"]
            db.update_child_operational(cid, child_status="critical")
            out = eng.handle_query(make_task(QA_SQL, task_id=f"q{i}", limit=30))
            fresh = fresh_output(db, be, make_task(QA_SQL, task_id=f"f{i}", limit=30))
            self.assertEqual(synth(out.output), synth(fresh))

    def test_33_snapshot_epoch_guard_protects_equal_epoch_rows(self):
        records = make_records(6, priority=2, status="active")
        db = new_db1n(records)
        self.addCleanup(db.close)
        inner = SimulatedBackend()
        register_records(inner, records)
        gate = GateBackend(inner, {"Q1": True})
        eng = make_engine(db, gate, PB_B4, salt="conc2")
        task0 = make_task(QA_SQL, task_id="prime", limit=30)
        eng.handle_query(task0)
        snap = db.execute_snapshot_query(parse_select(QA_SQL), 0, 30)
        cid1 = snap.rows[0]["child_id"]
        cid2 = snap.rows[1]["child_id"]
        # W0 dirties two rows; Q1 blocks before W1 changes only cid2.
        db.update_child_operational(cid1, child_status="critical")
        db.update_child_operational(cid2, child_status="critical")
        q1_task = make_task(QA_SQL, task_id="Q1", limit=30)
        box = {}

        def run_q1():
            box["out"] = eng.handle_query(q1_task)

        th = threading.Thread(target=run_q1)
        th.start()
        self.assertTrue(gate.entered["Q1"].wait(timeout=3.0))
        db.update_child_operational(cid2, child_status="active")
        q2 = eng.handle_query(make_task(QA_SQL, task_id="Q2", limit=30))
        gate.release["Q1"].set()
        th.join(timeout=5.0)
        self.assertFalse(th.is_alive())
        q3 = eng.handle_query(make_task(QA_SQL, task_id="Q3", limit=30))
        fresh = fresh_output(db, inner, make_task(QA_SQL, task_id="F", limit=30))
        self.assertGreaterEqual(eng.stats["vmap_late_finisher_suppressed"], 2)
        self.assertEqual(synth(q3.output), synth(fresh))
        self.assertEqual(q3.output["row_assessments"],
                         q2.output["row_assessments"])


if __name__ == "__main__":
    unittest.main()
