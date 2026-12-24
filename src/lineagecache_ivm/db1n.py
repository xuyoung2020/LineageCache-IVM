"""File-backed SQLite WAL 1:N parent/child runtime with composite lineage.

Parents and children are real on-disk SQLite tables linked by a foreign-key
join.  Every write transaction commits through a dedicated writer connection
in WAL mode and atomically advances:

  * per-(table, row, column) epochs and full-row epochs,
  * SIREAD predicate-partition epochs on (parents, bucket) and
    (children, parent_id),
  * write counters for volatility ordering and table-flush invalidation.

Joined tuples are identified by a composite integer row key
``parent_id * STRIDE + child_id``.  Snapshot reads acquire the live joined
rows and all lineage epochs under one critical section, so inference can run
without holding any lock while concurrent WAL transactions commit.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .db import SnapshotView
from .sqlast import QueryPlan


PARENT_COLUMNS = ("parent_id", "bucket", "topic_tag", "priority", "status",
                  "updated_at", "view_count")
CHILD_COLUMNS = ("child_id", "parent_id", "text", "text2", "detail_text",
                 "child_priority", "child_status", "child_updated_at")


class RuntimeDB1N:
    STRIDE = 10_000_000

    def __init__(self, db_key: str, records: Sequence[Any],
                 buckets: Optional[Dict[int, int]] = None,
                 path: Optional[str] = None,
                 group_pattern: Sequence[int] = (3, 2, 4)) -> None:
        self.db_key = str(db_key)
        self._lock = threading.RLock()
        self._owns_file = path is None
        if path is None:
            fd, path = tempfile.mkstemp(
                prefix=f"lcivm1n_{self.db_key}_", suffix=".sqlite")
            os.close(fd)
        self.path = str(path)
        self._init_connections()
        self._create_schema()
        self.parent_col_epochs: Dict[int, Dict[str, int]] = {}
        self.child_col_epochs: Dict[int, Dict[str, int]] = {}
        self.parent_full_epoch: Dict[int, int] = {}
        self.child_full_epoch: Dict[int, int] = {}
        self.pred_epoch: Dict[Tuple[str, int], int] = {}
        self.table_writes: Dict[str, int] = {"parents": 0, "children": 0}
        self.parent_mut: Dict[int, int] = {}
        self.child_mut: Dict[int, int] = {}
        self.parent_meta: Dict[int, Dict[str, Any]] = {}
        self.child_meta: Dict[int, Dict[str, Any]] = {}
        self.global_epoch = 1
        self.executed_mutations = 0
        self.mutation_log: List[Dict[str, Any]] = []
        self._parent_of_child: Dict[int, int] = {}
        self._buckets: Dict[int, int] = dict(buckets or {})
        self._populate(records, group_pattern=group_pattern)

    # ------------------------------------------------------------------
    # SQLite / WAL plumbing
    # ------------------------------------------------------------------
    def _init_connections(self) -> None:
        self.writer = sqlite3.connect(
            self.path, check_same_thread=False, isolation_level=None)
        self.reader = sqlite3.connect(
            self.path, check_same_thread=False, isolation_level=None)
        self.writer.row_factory = sqlite3.Row
        self.reader.row_factory = sqlite3.Row
        for conn in (self.writer, self.reader):
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA foreign_keys=ON")
        mode = self.writer.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        self.journal_mode = str(mode).lower()
        self.writer.execute("PRAGMA synchronous=NORMAL")
        self.reader.execute("PRAGMA synchronous=NORMAL")

    def _create_schema(self) -> None:
        self.writer.execute(
            "CREATE TABLE IF NOT EXISTS parents ("
            "parent_id INTEGER PRIMARY KEY, bucket INTEGER NOT NULL, "
            "topic_tag TEXT, priority INTEGER, status TEXT, "
            "updated_at TEXT, view_count INTEGER)")
        self.writer.execute(
            "CREATE TABLE IF NOT EXISTS children ("
            "child_id INTEGER PRIMARY KEY, "
            "parent_id INTEGER NOT NULL REFERENCES parents(parent_id), "
            "text TEXT, text2 TEXT, detail_text TEXT, "
            "child_priority INTEGER, child_status TEXT, "
            "child_updated_at TEXT)")
        self.writer.execute(
            "CREATE INDEX IF NOT EXISTS idx_parents_bucket ON parents(bucket)")
        self.writer.execute(
            "CREATE INDEX IF NOT EXISTS idx_children_parent "
            "ON children(parent_id)")

    def _populate(self, records: Sequence[Any],
                  group_pattern: Sequence[int] = (3, 2, 4)) -> None:
        by_bucket: Dict[int, List[Any]] = {}
        for row in sorted(records, key=lambda r: int(r.rid)):
            rid = int(row.rid)
            bid = int(self._buckets.get(rid, 0))
            by_bucket.setdefault(bid, []).append(row)
        next_parent = 1
        self.writer.execute("BEGIN IMMEDIATE")
        for bid in sorted(by_bucket.keys()):
            recs = by_bucket[bid]
            sizes = self._group_sizes(len(recs), group_pattern)
            idx = 0
            for gsize in sizes:
                group = recs[idx:idx + gsize]
                idx += gsize
                pid = next_parent
                next_parent += 1
                first_meta = dict(getattr(group[0], "meta", {}) or {})
                p_priority = 2
                p_status = "active"
                p_updated = str(first_meta.get(
                    "updated_at", "2024-01-01 00:00:00"))
                p_view = int(first_meta.get("view_count", 0))
                p_topic = f"bucket{bid}_{pid}"
                self.writer.execute(
                    "INSERT INTO parents(parent_id,bucket,topic_tag,priority,"
                    "status,updated_at,view_count) VALUES (?,?,?,?,?,?,?)",
                    (pid, bid, p_topic, p_priority, p_status, p_updated,
                     p_view))
                self.parent_meta[pid] = {
                    "parent_id": pid, "bucket": int(bid),
                    "topic_tag": p_topic, "priority": p_priority,
                    "status": p_status, "updated_at": p_updated,
                    "view_count": p_view}
                self.parent_col_epochs[pid] = {
                    c: 1 for c in PARENT_COLUMNS}
                self.parent_full_epoch[pid] = 1
                self.parent_mut[pid] = 0
                self.pred_epoch.setdefault(("parents", int(bid)), 1)
                self.pred_epoch.setdefault(("children", pid), 1)
                for row in group:
                    cid = int(row.rid)
                    meta = dict(getattr(row, "meta", {}) or {})
                    c_prio = int(meta.get("priority", 2))
                    c_status = str(meta.get("status", "active"))
                    c_updated = str(meta.get(
                        "updated_at", "2024-01-01 00:00:00"))
                    self.writer.execute(
                        "INSERT INTO children(child_id,parent_id,text,text2,"
                        "detail_text,child_priority,child_status,"
                        "child_updated_at) VALUES (?,?,?,?,?,?,?,?)",
                        (cid, pid, str(getattr(row, "text", "")),
                         str(getattr(row, "text2", "")),
                         str(getattr(row, "detail_text", "")),
                         c_prio, c_status, c_updated))
                    self.child_meta[cid] = {
                        "child_id": cid, "parent_id": pid,
                        "text": str(getattr(row, "text", "")),
                        "text2": str(getattr(row, "text2", "")),
                        "detail_text": str(getattr(row, "detail_text", "")),
                        "child_priority": c_prio,
                        "child_status": c_status,
                        "child_updated_at": c_updated}
                    self.child_col_epochs[cid] = {
                        c: 1 for c in CHILD_COLUMNS}
                    self.child_full_epoch[cid] = 1
                    self.child_mut[cid] = 0
                    self._parent_of_child[cid] = pid
        self.writer.execute("COMMIT")

    @staticmethod
    def _group_sizes(n: int, pattern: Sequence[int]) -> List[int]:
        if n <= 0:
            return []
        if n <= 4:
            return [n]
        out: List[int] = []
        rem = n
        i = 0
        while rem > 0:
            if rem <= 4:
                out.append(rem)
                break
            take = int(pattern[i % len(pattern)]) if pattern else 3
            take = max(2, min(4, take))
            if rem - take == 1:
                take = min(4, max(2, rem - 2))
            out.append(take)
            rem -= take
            i += 1
        return out

    # ------------------------------------------------------------------
    # Epoch / write helpers
    # ------------------------------------------------------------------
    def _epoch(self) -> int:
        self.global_epoch += 1
        return self.global_epoch

    def _bump_bucket(self, parent_id: int, epoch: int) -> None:
        p = self.parent_meta.get(int(parent_id))
        if p is None:
            return
        b = int(p["bucket"])
        self.pred_epoch[("parents", b)] = epoch
        self.pred_epoch[("children", int(parent_id))] = epoch

    def _log(self, kind: str, **extra: Any) -> None:
        rec = {"kind": kind}
        rec.update(extra)
        self.mutation_log.append(rec)

    def _update_parent_cols(self, parent_id: int,
                            values: Dict[str, Any], kind: str) -> None:
        pid = int(parent_id)
        if pid not in self.parent_meta:
            raise KeyError(f"parent {pid} missing")
        changed = {k: v for k, v in values.items() if k in PARENT_COLUMNS and
                   k != "parent_id"}
        if not changed:
            return
        old_bucket = int(self.parent_meta[pid]["bucket"])
        self.writer.execute("BEGIN IMMEDIATE")
        try:
            sets = ", ".join(f"{k} = ?" for k in changed)
            params = [changed[k] for k in changed] + [pid]
            self.writer.execute(
                f"UPDATE parents SET {sets} WHERE parent_id = ?", params)
            gen = self._epoch()
            for col, val in changed.items():
                self.parent_col_epochs[pid][col] = gen
                self.parent_meta[pid][col] = val
            self.parent_full_epoch[pid] = gen
            if "bucket" in changed and int(changed["bucket"]) != old_bucket:
                self.pred_epoch[("parents", old_bucket)] = gen
                self.pred_epoch[("parents", int(changed["bucket"]))] = gen
            self.parent_mut[pid] = self.parent_mut.get(pid, 0) + 1
            self.table_writes["parents"] += 1
            self.executed_mutations += 1
            self.writer.execute("COMMIT")
        except Exception:
            self.writer.execute("ROLLBACK")
            raise
        self._log(kind, table="parents", parent_id=pid,
                  columns=sorted(changed.keys()))

    def update_parent(self, parent_id: int, **values: Any) -> None:
        with self._lock:
            self._update_parent_cols(parent_id, values, "update_parent")

    def update_child_cols(self, child_id: int, values: Dict[str, Any],
                          kind: str = "update_child") -> None:
        with self._lock:
            cid = int(child_id)
            if cid not in self.child_meta:
                raise KeyError(f"child {cid} missing")
            if "parent_id" in values and int(values["parent_id"]) != int(
                    self.child_meta[cid]["parent_id"]):
                new_pid = int(values["parent_id"])
                rest = {k: v for k, v in values.items() if k != "parent_id"}
                self._migrate_child_locked(cid, new_pid, kind)
                if rest:
                    self.update_child_cols(cid, rest, kind)
                return
            changed = {k: v for k, v in values.items() if k in CHILD_COLUMNS and
                       k not in ("child_id", "parent_id")}
            if not changed:
                return
            self.writer.execute("BEGIN IMMEDIATE")
            try:
                sets = ", ".join(f"{k} = ?" for k in changed)
                params = [changed[k] for k in changed] + [cid]
                self.writer.execute(
                    f"UPDATE children SET {sets} WHERE child_id = ?", params)
                gen = self._epoch()
                for col, val in changed.items():
                    self.child_col_epochs[cid][col] = gen
                    self.child_meta[cid][col] = val
                self.child_full_epoch[cid] = gen
                self.child_mut[cid] = self.child_mut.get(cid, 0) + 1
                self.table_writes["children"] += 1
                self.executed_mutations += 1
                self.writer.execute("COMMIT")
            except Exception:
                self.writer.execute("ROLLBACK")
                raise
            self._log(kind, table="children", child_id=cid,
                      columns=sorted(changed.keys()))

    def update_child(self, child_id: int, **values: Any) -> None:
        self.update_child_cols(child_id, values)

    def update_child_text(self, child_id: int, text: str,
                          text2: Optional[str] = None,
                          detail_text: Optional[str] = None) -> None:
        vals: Dict[str, Any] = {"text": str(text)}
        if text2 is not None:
            vals["text2"] = str(text2)
        if detail_text is not None:
            vals["detail_text"] = str(detail_text)
        self.update_child_cols(child_id, vals, "update_child_text")

    def update_child_operational(self, child_id: int,
                                 child_priority: Optional[int] = None,
                                 child_status: Optional[str] = None) -> None:
        vals: Dict[str, Any] = {}
        if child_priority is not None:
            vals["child_priority"] = int(child_priority)
        if child_status is not None:
            vals["child_status"] = str(child_status)
        if vals:
            self.update_child_cols(child_id, vals, "update_child_operational")

    def _migrate_child_locked(self, child_id: int, new_parent_id: int,
                              kind: str = "migrate_child") -> None:
        cid = int(child_id)
        npid = int(new_parent_id)
        if cid not in self.child_meta:
            raise KeyError(f"child {cid} missing")
        if npid not in self.parent_meta:
            raise KeyError(f"parent {npid} missing")
        opid = int(self.child_meta[cid]["parent_id"])
        if opid == npid:
            return
        self.writer.execute("BEGIN IMMEDIATE")
        try:
            self.writer.execute(
                "UPDATE children SET parent_id = ? WHERE child_id = ?",
                (npid, cid))
            gen = self._epoch()
            self.child_col_epochs[cid]["parent_id"] = gen
            self.child_meta[cid]["parent_id"] = npid
            self.child_full_epoch[cid] = gen
            self._parent_of_child[cid] = npid
            old_b = int(self.parent_meta[opid]["bucket"])
            new_b = int(self.parent_meta[npid]["bucket"])
            self.pred_epoch[("children", opid)] = gen
            self.pred_epoch[("children", npid)] = gen
            self.pred_epoch[("parents", old_b)] = gen
            self.pred_epoch[("parents", new_b)] = gen
            self.child_mut[cid] = self.child_mut.get(cid, 0) + 1
            self.table_writes["children"] += 1
            self.executed_mutations += 1
            self.writer.execute("COMMIT")
        except Exception:
            self.writer.execute("ROLLBACK")
            raise
        self._log(kind, table="children", child_id=cid,
                  old_parent_id=opid, new_parent_id=npid)

    def migrate_child(self, child_id: int, new_parent_id: int) -> None:
        with self._lock:
            self._migrate_child_locked(child_id, new_parent_id, "migrate_child")

    def insert_child(self, child_id: int, parent_id: int, text: str,
                     text2: str = "", detail_text: str = "",
                     child_priority: int = 2,
                     child_status: str = "active",
                     child_updated_at: str = "") -> int:
        with self._lock:
            cid = int(child_id)
            pid = int(parent_id)
            if pid not in self.parent_meta:
                raise KeyError(f"parent {pid} missing")
            self.writer.execute("BEGIN IMMEDIATE")
            try:
                self.writer.execute(
                    "INSERT INTO children(child_id,parent_id,text,text2,"
                    "detail_text,child_priority,child_status,child_updated_at)"
                    " VALUES (?,?,?,?,?,?,?,?)",
                    (cid, pid, str(text), str(text2), str(detail_text),
                     int(child_priority), str(child_status),
                     str(child_updated_at)))
                gen = self._epoch()
                self.child_meta[cid] = {
                    "child_id": cid, "parent_id": pid, "text": str(text),
                    "text2": str(text2), "detail_text": str(detail_text),
                    "child_priority": int(child_priority),
                    "child_status": str(child_status),
                    "child_updated_at": str(child_updated_at)}
                self.child_col_epochs[cid] = {
                    c: gen for c in CHILD_COLUMNS}
                self.child_full_epoch[cid] = gen
                self.child_mut[cid] = 0
                self._parent_of_child[cid] = pid
                self._bump_bucket(pid, gen)
                self.table_writes["children"] += 1
                self.executed_mutations += 1
                self.writer.execute("COMMIT")
            except Exception:
                self.writer.execute("ROLLBACK")
                raise
            self._log("insert_child", table="children", child_id=cid,
                      parent_id=pid)
            return cid

    def delete_child(self, child_id: int) -> None:
        with self._lock:
            cid = int(child_id)
            if cid not in self.child_meta:
                return
            pid = int(self.child_meta[cid]["parent_id"])
            self.writer.execute("BEGIN IMMEDIATE")
            try:
                self.writer.execute(
                    "DELETE FROM children WHERE child_id = ?", (cid,))
                gen = self._epoch()
                self.child_meta.pop(cid, None)
                self.child_col_epochs.pop(cid, None)
                self.child_full_epoch.pop(cid, None)
                self.child_mut.pop(cid, None)
                self._parent_of_child.pop(cid, None)
                self._bump_bucket(pid, gen)
                self.table_writes["children"] += 1
                self.executed_mutations += 1
                self.writer.execute("COMMIT")
            except Exception:
                self.writer.execute("ROLLBACK")
                raise
            self._log("delete_child", table="children", child_id=cid,
                      parent_id=pid)

    # ------------------------------------------------------------------
    # Snapshot reads
    # ------------------------------------------------------------------
    def _row_from_fetched(self, fetched: Any, plan: QueryPlan
                          ) -> Dict[str, Any]:
        d: Dict[str, Any] = {}
        for _table, _col, alias in plan.projections:
            d[alias] = fetched[alias]
        parent_id = int(d["parent_id"] if "parent_id" in d
                        else fetched["parent_id"])
        child_id = int(d["child_id"] if "child_id" in d
                       else fetched["child_id"])
        pid_meta = self.parent_meta[parent_id]
        cid_meta = self.child_meta[child_id]
        d["rid"] = int(parent_id * self.STRIDE + child_id)
        d["parent_id"] = parent_id
        d["child_id"] = child_id
        p_prio = int(pid_meta["priority"])
        c_prio = int(cid_meta["child_priority"])
        d["priority"] = max(p_prio, c_prio)
        st = (str(pid_meta["status"]), str(cid_meta["child_status"]))
        if "critical" in st:
            d["status"] = "critical"
        elif "review" in st:
            d["status"] = "review"
        else:
            d["status"] = "active"
        for k in ("topic_tag", "view_count", "child_priority",
                  "child_status", "child_id", "parent_id"):
            if k in d:
                continue
            if k in pid_meta:
                d[k] = pid_meta[k]
            elif k in cid_meta:
                d[k] = cid_meta[k]
        return d

    def execute_snapshot_query(self, plan: QueryPlan, bucket: int, limit: int
                               ) -> SnapshotView:
        params = {plan.predicate_param: int(bucket),
                  plan.limit_param: int(limit)}
        with self._lock:
            self.reader.execute("BEGIN")
            try:
                cur = self.reader.execute(plan.sql, params)
                fetched = cur.fetchall()
                rows = [self._row_from_fetched(r, plan) for r in fetched]
                tables = plan.tables_read()
                row_col: Dict[str, Dict[str, Dict[str, int]]] = {}
                row_full: Dict[str, Dict[str, int]] = {}
                mut_counts: Dict[str, int] = {}
                updated_at: Dict[str, str] = {}
                for d in rows:
                    rid_s = str(int(d["rid"]))
                    pid = int(d["parent_id"])
                    cid = int(d["child_id"])
                    re: Dict[str, Dict[str, int]] = {}
                    fe: Dict[str, int] = {}
                    for table in tables:
                        cols = plan.projected_columns.get(table, [])
                        if table == "parents":
                            re[table] = {
                                c: int(self.parent_col_epochs[pid].get(c, 0))
                                for c in cols}
                            fe[table] = int(self.parent_full_epoch[pid])
                        elif table == "children":
                            re[table] = {
                                c: int(self.child_col_epochs[cid].get(c, 0))
                                for c in cols}
                            fe[table] = int(self.child_full_epoch[cid])
                        else:
                            re[table] = {c: 0 for c in cols}
                            fe[table] = 0
                    row_col[rid_s] = re
                    row_full[rid_s] = fe
                    mut_counts[rid_s] = int(self.parent_mut.get(pid, 0)) + int(
                        self.child_mut.get(cid, 0))
                    updated_at[rid_s] = str(
                        self.child_meta[cid].get("child_updated_at", ""))
                return SnapshotView(
                    rows=rows, global_epoch=int(self.global_epoch),
                    table_versions=dict(self.table_writes),
                    row_col_epochs=row_col, row_full_epochs=row_full,
                    pred_epochs=dict(self.pred_epoch),
                    mut_counts=mut_counts, updated_at=updated_at,
                    snapshot_ts=time.time())
            finally:
                self.reader.execute("COMMIT")

    def execute_query(self, plan: QueryPlan, bucket: int, limit: int
                      ) -> List[Dict[str, Any]]:
        return self.execute_snapshot_query(plan, bucket, limit).rows

    def snapshot_rows(self, limit: int = 8) -> List[Dict[str, Any]]:
        with self._lock:
            cur = self.reader.execute(
                "SELECT p.parent_id, c.child_id, c.text, c.text2, "
                "c.detail_text, p.priority, p.status, c.child_priority, "
                "c.child_status FROM parents p JOIN children c "
                "ON c.parent_id = p.parent_id "
                "ORDER BY p.parent_id ASC, c.child_id ASC LIMIT ?",
                (int(limit),))
            out: List[Dict[str, Any]] = []
            for r in cur.fetchall():
                out.append({
                    "rid": int(int(r["parent_id"]) * self.STRIDE
                               + int(r["child_id"])),
                    "text": r["text"], "text2": r["text2"],
                    "detail_text": r["detail_text"],
                    "priority": max(int(r["priority"]),
                                    int(r["child_priority"])),
                    "status": ("critical" if "critical" in
                               (str(r["status"]), str(r["child_status"]))
                               else "active"),
                    "score": 0.0,
                })
            return out

    def table_versions(self) -> Dict[str, int]:
        with self._lock:
            return dict(self.table_writes)

    def row_exists(self, rid: int) -> bool:
        try:
            cid = int(rid)
            with self._lock:
                return cid in self.child_meta
        except Exception:
            return False

    def all_child_ids(self) -> List[int]:
        with self._lock:
            return sorted(self.child_meta.keys())

    def children_in_bucket(self, bucket: int) -> List[int]:
        with self._lock:
            out = []
            for cid, meta in self.child_meta.items():
                pid = int(meta["parent_id"])
                if int(self.parent_meta[pid]["bucket"]) == int(bucket):
                    out.append(int(cid))
            return sorted(out)

    def parents_in_bucket(self, bucket: int) -> List[int]:
        with self._lock:
            return sorted(
                pid for pid, meta in self.parent_meta.items()
                if int(meta["bucket"]) == int(bucket))

    def parent_of_child(self, child_id: int) -> int:
        with self._lock:
            return int(self.child_meta[int(child_id)]["parent_id"])

    def bucket_of_parent(self, parent_id: int) -> int:
        with self._lock:
            return int(self.parent_meta[int(parent_id)]["bucket"])

    def wal_mode(self) -> str:
        return str(self.journal_mode)

    def close(self) -> None:
        with self._lock:
            try:
                self.reader.close()
            except Exception:
                pass
            try:
                self.writer.close()
            except Exception:
                pass
            if self._owns_file:
                for suffix in ("", "-wal", "-shm"):
                    try:
                        os.remove(self.path + suffix)
                    except OSError:
                        pass
