"""Runtime SQLite tables and O(1) SIREAD epoch metadata.

The runtime schema stores only queryable real text plus structured operational
and unprojected metadata columns.  Hidden labels are never present here.
Every SQLite INSERT/UPDATE/DELETE goes through the SQL write wrapper, which
updates:

  * per-(table, rowid, column) monotonic epochs,
  * per-(table, rowid) full-row epochs,
  * per-(table, predicate_partition) SIREAD predicate epochs,
  * per-(table, rowid) empirical write counters for volatility ordering,
  * per-table write counters for coarse table-flush invalidation.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass, field as dc_field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import sqlast
from .models import RowRecord
from .sqlast import QueryPlan


@dataclass
class SnapshotView:
    """Atomic read snapshot: live rows plus lineage epochs captured together."""

    rows: List[Dict[str, Any]]
    global_epoch: int
    table_versions: Dict[str, int]
    row_col_epochs: Dict[str, Dict[str, Dict[str, int]]] = dc_field(
        default_factory=dict)
    row_full_epochs: Dict[str, Dict[str, int]] = dc_field(default_factory=dict)
    pred_epochs: Dict[Tuple[str, int], int] = dc_field(default_factory=dict)
    mut_counts: Dict[str, int] = dc_field(default_factory=dict)
    updated_at: Dict[str, str] = dc_field(default_factory=dict)
    snapshot_ts: float = 0.0

    def col_epoch(self, table: str, rid_s: str, column: str) -> int:
        return int(self.row_col_epochs.get(str(rid_s), {}).get(
            str(table), {}).get(str(column), 0))

    def full_epoch(self, table: str, rid_s: str) -> int:
        return int(self.row_full_epochs.get(str(rid_s), {}).get(
            str(table), 0))

    def predicate_epoch(self, table: str, partition: int) -> int:
        return int(self.pred_epochs.get((str(table), int(partition)), 0))

    def projected_epochs(self, rid_s: str,
                         projected_columns: Dict[str, List[str]]
                         ) -> Tuple[Tuple[str, str, int], ...]:
        out = []
        for table in sorted(projected_columns.keys()):
            for col in sorted(projected_columns[table]):
                if col == "rid":
                    continue
                out.append((table, col,
                            self.col_epoch(table, str(rid_s), col)))
        return tuple(out)

    def full_row_vector(self, rid_s: str,
                        tables: Sequence[str]) -> Tuple[Tuple[str, str, int], ...]:
        return tuple((str(t), "__full__", self.full_epoch(t, str(rid_s)))
                     for t in sorted(set(tables)))

    def mut_count(self, rid_s: str) -> int:
        return int(self.mut_counts.get(str(rid_s), 0))

    def updated_at_of(self, rid_s: str) -> str:
        return str(self.updated_at.get(str(rid_s), ""))


class RuntimeDB:
    def __init__(self, db_key: str, rows: Sequence[RowRecord],
                 buckets: Optional[Dict[int, int]] = None) -> None:
        self.db_key = db_key
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            "CREATE TABLE items ("
            "rid INTEGER PRIMARY KEY, bucket INTEGER NOT NULL, text TEXT, "
            "text2 TEXT, score REAL, priority INTEGER, status TEXT, "
            "updated_at TEXT, view_count INTEGER)")
        self.conn.execute(
            "CREATE TABLE details ("
            "rid INTEGER PRIMARY KEY REFERENCES items(rid), detail_text TEXT)")
        self.conn.execute("CREATE INDEX idx_items_bucket ON items(bucket)")
        self.items_meta: Dict[int, Dict[str, Any]] = {}
        self.detail_text: Dict[int, str] = {}
        self.col_epochs: Dict[str, Dict[int, Dict[str, int]]] = {
            "items": {}, "details": {}}
        self.full_epoch: Dict[str, Dict[int, int]] = {"items": {}, "details": {}}
        self.mut_count: Dict[int, int] = {}
        self.pred_epoch: Dict[Tuple[str, int], int] = {}
        self.table_writes: Dict[str, int] = {"items": 0, "details": 0}
        self.global_epoch = 1
        self.executed_mutations = 0
        self.mutation_log: List[Dict[str, Any]] = []
        bmap = buckets or {}
        for row in sorted(rows, key=lambda r: int(r.rid)):
            self._initial_insert(row, int(bmap.get(int(row.rid), 0)))

    # ------------------------------------------------------------------
    # Initial population (no mutation counting)
    # ------------------------------------------------------------------
    def _initial_insert(self, row: RowRecord, bucket: int) -> None:
        rid = int(row.rid)
        meta = row.meta or {}
        score = float(meta.get("score", 0.0))
        priority = int(meta.get("priority", 1))
        status = str(meta.get("status", "active"))
        updated_at = str(meta.get("updated_at", "2024-01-01 00:00:00"))
        view_count = int(meta.get("view_count", 0))
        self.conn.execute(
            "INSERT INTO items(rid,bucket,text,text2,score,priority,status,"
            "updated_at,view_count) VALUES (?,?,?,?,?,?,?,?,?)",
            (rid, bucket, row.text, row.text2, score, priority, status,
             updated_at, view_count))
        self.conn.execute(
            "INSERT INTO details(rid,detail_text) VALUES (?,?)",
            (rid, row.detail_text))
        self.col_epochs["items"][rid] = {
            "bucket": 1, "text": 1, "text2": 1, "score": 1, "priority": 1,
            "status": 1, "updated_at": 1, "view_count": 1}
        self.col_epochs["details"][rid] = {"detail_text": 1}
        self.full_epoch["items"][rid] = 1
        self.full_epoch["details"][rid] = 1
        self.mut_count[rid] = 0
        self.pred_epoch[("items", bucket)] = 1
        self.items_meta[rid] = {
            "bucket": bucket, "updated_at": updated_at, "priority": priority,
            "status": status, "score": score, "view_count": view_count,
            "text": row.text, "text2": row.text2}
        self.detail_text[rid] = str(row.detail_text or "")

    # ------------------------------------------------------------------
    # Low-level epoch / write helpers
    # ------------------------------------------------------------------
    def _epoch(self) -> int:
        self.global_epoch += 1
        return self.global_epoch

    def _sql_update_epoch(self, table: str, rid: int, column: str,
                          value: Any) -> None:
        sql, params = sqlast.build_update_sql(table, rid, column, value)
        self.conn.execute(sql, params)
        e = self._epoch()
        self.col_epochs[table][rid][column] = e
        self.full_epoch[table][rid] = e
        if table == "items":
            if column in self.items_meta[rid]:
                self.items_meta[rid][column] = value
            if column == "bucket":
                self.items_meta[rid]["_last_bucket"] = int(value)
        else:
            self.detail_text[rid] = str(value)

    def _finish_mutation(self, table: str, kind: str, rid: int,
                         bucket: Optional[int] = None) -> None:
        self.mut_count[rid] = self.mut_count.get(rid, 0) + 1
        self.table_writes[table] = self.table_writes.get(table, 0) + 1
        self.executed_mutations += 1
        entry: Dict[str, Any] = {"kind": kind, "table": table, "rid": rid}
        if bucket is not None:
            entry["bucket"] = int(bucket)
        self.mutation_log.append(entry)

    # ------------------------------------------------------------------
    # SQL write wrapper
    # ------------------------------------------------------------------
    def update_column(self, table: str, rid: int, column: str, value: Any
                      ) -> None:
        rid = int(rid)
        if rid not in self.full_epoch.get(table, {}):
            raise KeyError(f"row {rid} not in {table}")
        old_bucket = None
        if table == "items" and column == "bucket":
            old_bucket = int(self.items_meta[rid]["bucket"])
            new_bucket = int(value)
            if new_bucket != old_bucket:
                self.pred_epoch[("items", old_bucket)] = self._epoch()
                self.pred_epoch[("items", new_bucket)] = self._epoch()
                self.items_meta[rid]["bucket"] = new_bucket
        self._sql_update_epoch(table, rid, column, value)
        self._finish_mutation(table, "update_" + column, rid)

    def update_metadata(self, rid: int, column: str, value: Any) -> None:
        if column not in ("updated_at", "view_count"):
            raise ValueError("not an unprojected metadata column")
        self.update_column("items", int(rid), column, value)

    def update_text(self, rid: int, text: str, text2: Optional[str] = None,
                    detail_text: Optional[str] = None) -> None:
        rid = int(rid)
        if rid not in self.items_meta:
            return
        self._sql_update_epoch("items", rid, "text", text)
        if text2 is not None:
            self._sql_update_epoch("items", rid, "text2", text2)
        if detail_text is not None:
            self._sql_update_epoch("details", rid, "detail_text", detail_text)
            self.table_writes["details"] = self.table_writes.get("details", 0) + 1
        self._finish_mutation("items", "update_text", rid)

    def update_operational(self, rid: int, score: Optional[float] = None,
                           priority: Optional[int] = None,
                           status: Optional[str] = None) -> None:
        rid = int(rid)
        if rid not in self.items_meta:
            return
        if score is not None:
            self._sql_update_epoch("items", rid, "score", float(score))
        if priority is not None:
            self._sql_update_epoch("items", rid, "priority", int(priority))
        if status is not None:
            self._sql_update_epoch("items", rid, "status", str(status))
        self._finish_mutation("items", "update_operational", rid)

    def insert_row(self, values: Dict[str, Any]) -> int:
        rid = int(values["rid"])
        sql, params = sqlast.build_insert_item_sql(values)
        self.conn.execute(sql, params)
        self.conn.execute(*sqlast.build_insert_detail_sql(
            rid, str(values.get("detail_text", ""))))
        bucket = int(values.get("bucket", 0))
        # A new incarnation must not match a previous row with this rid.
        generation = self._epoch()
        self.col_epochs["items"][rid] = {
            k: generation for k in
            ("bucket", "text", "text2", "score", "priority", "status",
             "updated_at", "view_count")}
        self.col_epochs["details"][rid] = {"detail_text": generation}
        self.full_epoch["items"][rid] = generation
        self.full_epoch["details"][rid] = generation
        self.mut_count[rid] = 0
        self.pred_epoch[("items", bucket)] = self._epoch()
        self.items_meta[rid] = {
            "bucket": bucket, "updated_at": values.get("updated_at", ""),
            "priority": int(values.get("priority", 1)),
            "status": str(values.get("status", "active")),
            "score": float(values.get("score", 0.0)),
            "view_count": int(values.get("view_count", 0)),
            "text": str(values.get("text", "")),
            "text2": str(values.get("text2", ""))}
        self.detail_text[rid] = str(values.get("detail_text", ""))
        self.table_writes["items"] = self.table_writes.get("items", 0) + 1
        self.table_writes["details"] = self.table_writes.get("details", 0) + 1
        self.executed_mutations += 1
        self.mutation_log.append({"kind": "insert", "rid": rid,
                                  "bucket": bucket, "table": "items"})
        return rid

    def delete_row(self, rid: int) -> None:
        rid = int(rid)
        if rid not in self.items_meta:
            return
        bucket = int(self.items_meta[rid]["bucket"])
        self.conn.execute(*sqlast.build_delete_sql("details", rid))
        self.conn.execute(*sqlast.build_delete_sql("items", rid))
        self.col_epochs["items"].pop(rid, None)
        self.col_epochs["details"].pop(rid, None)
        self.full_epoch["items"].pop(rid, None)
        self.full_epoch["details"].pop(rid, None)
        self.mut_count.pop(rid, None)
        self.items_meta.pop(rid, None)
        self.detail_text.pop(rid, None)
        self.pred_epoch[("items", bucket)] = self._epoch()
        self.table_writes["items"] = self.table_writes.get("items", 0) + 1
        self.table_writes["details"] = self.table_writes.get("details", 0) + 1
        self.executed_mutations += 1
        self.mutation_log.append({"kind": "delete", "rid": rid,
                                  "bucket": bucket, "table": "items"})

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------
    def execute_snapshot_query(self, plan: QueryPlan, bucket: int, limit: int
                               ) -> SnapshotView:
        """Atomically capture query rows and all lineage epochs."""
        params = {plan.predicate_param: int(bucket),
                  plan.limit_param: int(limit)}
        with self._lock:
            cur = self.conn.execute(plan.sql, params)
            fetched = cur.fetchall()
            rows: List[Dict[str, Any]] = []
            for r in fetched:
                d: Dict[str, Any] = {}
                for _table, _col, alias in plan.projections:
                    d[alias] = r[alias]
                rows.append(d)
            tables = plan.tables_read()
            row_col: Dict[str, Dict[str, Dict[str, int]]] = {}
            row_full: Dict[str, Dict[str, int]] = {}
            mut_counts: Dict[str, int] = {}
            updated_at: Dict[str, str] = {}
            for r in rows:
                rid = int(r["rid"])
                rs = str(rid)
                re: Dict[str, Dict[str, int]] = {}
                fe: Dict[str, int] = {}
                for table in tables:
                    cols = plan.projected_columns.get(table, [])
                    re[table] = {
                        c: int(self.col_epochs.get(table, {}).get(
                            rid, {}).get(c, 0)) for c in cols}
                    fe[table] = int(self.full_epoch.get(table, {}).get(rid, 0))
                row_col[rs] = re
                row_full[rs] = fe
                mut_counts[rs] = int(self.mut_count.get(rid, 0))
                updated_at[rs] = str(self.items_meta.get(rid, {}).get(
                    "updated_at", ""))
            pred = {k: int(v) for k, v in self.pred_epoch.items()}
            return SnapshotView(
                rows=rows, global_epoch=int(self.global_epoch),
                table_versions=dict(self.table_writes),
                row_col_epochs=row_col, row_full_epochs=row_full,
                pred_epochs=pred, mut_counts=mut_counts,
                updated_at=updated_at, snapshot_ts=time.time())

    def execute_query(self, plan: QueryPlan, bucket: int, limit: int
                      ) -> List[Dict[str, Any]]:
        return self.execute_snapshot_query(plan, bucket, limit).rows

    # ------------------------------------------------------------------
    # Offline-mutation replay adapter
    # ------------------------------------------------------------------
    def apply_mutation(self, mut: Any) -> None:
        rid = int(mut.rid)
        fields = dict(mut.fields or {})
        if mut.kind == "metadata":
            for col in ("updated_at", "view_count"):
                if col in fields:
                    self.update_metadata(rid, col, fields[col])
        elif mut.kind == "operational":
            self.update_operational(
                rid, score=fields.get("score"),
                priority=fields.get("priority"),
                status=fields.get("status"))
            if "updated_at" in fields:
                self.update_column("items", rid, "updated_at",
                                   fields["updated_at"])
        elif mut.kind in ("text", "benign_text"):
            self.update_text(
                rid, str(fields.get("text", "")),
                text2=fields.get("text2"),
                detail_text=fields.get("detail_text"))
            if "updated_at" in fields:
                self.update_column("items", rid, "updated_at",
                                   fields["updated_at"])
        elif mut.kind == "insert":
            values = {
                "rid": rid, "bucket": int(mut.bucket),
                "text": fields.get("text", ""),
                "text2": fields.get("text2", ""),
                "score": float(fields.get("score", 0.0)),
                "priority": int(fields.get("priority", 1)),
                "status": str(fields.get("status", "active")),
                "updated_at": str(fields.get("updated_at", "")),
                "view_count": int(fields.get("view_count", 0)),
                "detail_text": fields.get("detail_text", ""),
            }
            self.insert_row(values)
        elif mut.kind == "delete":
            self.delete_row(rid)
        else:
            raise ValueError(f"unknown mutation kind {mut.kind}")

    def snapshot_rows(self, limit: int = 8) -> List[Dict[str, Any]]:
        """Deterministic live snapshot serialized for monolithic context."""
        with self._lock:
            cur = self.conn.execute(
                "SELECT i.rid AS rid, i.text AS text, i.text2 AS text2, "
                "d.detail_text AS detail_text, i.score AS score, "
                "i.priority AS priority, i.status AS status "
                "FROM items i JOIN details d ON d.rid = i.rid "
                "ORDER BY i.rid ASC LIMIT ?", (int(limit),))
            out: List[Dict[str, Any]] = []
            for r in cur.fetchall():
                out.append({
                    "rid": int(r["rid"]), "text": r["text"],
                    "text2": r["text2"], "detail_text": r["detail_text"],
                    "score": r["score"], "priority": r["priority"],
                    "status": r["status"],
                })
            return out

    def col_epoch(self, table: str, rid: int, column: str) -> int:
        return int(self.col_epochs.get(table, {}).get(int(rid), {}).get(column, 0))

    def full_row_epoch(self, table: str, rid: int) -> int:
        return int(self.full_epoch.get(table, {}).get(int(rid), 0))

    def predicate_epoch(self, table: str, bucket: int) -> int:
        return int(self.pred_epoch.get((table, int(bucket)), 0))

    def projected_epochs(self, rid: int,
                         projected_columns: Dict[str, List[str]]) -> Tuple[Tuple[str, str, int], ...]:
        """O(cols) snapshot of per-(table,row,projected column) epochs."""
        rid = int(rid)
        out = []
        for table in sorted(projected_columns.keys()):
            for col in sorted(projected_columns[table]):
                if col == "rid":
                    continue
                out.append((table, col,
                            int(self.col_epochs.get(table, {}).get(rid, {}).get(col, 0))))
        return tuple(out)

    def mut_count_of(self, rid: int) -> int:
        return int(self.mut_count.get(int(rid), 0))

    def updated_at_of(self, rid: int) -> str:
        return str(self.items_meta.get(int(rid), {}).get("updated_at", ""))

    def table_versions(self) -> Dict[str, int]:
        return dict(self.table_writes)

    def row_exists(self, rid: int) -> bool:
        return int(rid) in self.items_meta

    def close(self) -> None:
        self.conn.close()
