"""LineageCache-IVM engine, V_map/cohort views and fair baselines.

Components:
  1. Deterministic SQL/AST Column-Projected + SIREAD Predicate-Partition
     MVCC epochs driven by the SQLite write wrapper (zero LLM calls on write).
  2. Cross-query row-scoped materialized views V_map + deterministic V_agg
     (flags / counts / top ids recomputed in-process) with algebraic typed
     state-equivalence cutoff on benign text mutations.
  3. Single-model in-vLLM row-isolated residual JSON delta-patching
     (k_max=3, d_max=2, cohort-level patch-chain depth + cumulative dirty-row
     fraction cap) using a clean prompt identical to full assessment.
  4. Out-of-band volatility-ordered unpadded prefix layout on full misses.
  5. Fair baselines: uncached_lotus_apc, monolithic_vllm_apc (shared
     partition snapshot context prefix), table_flush_cache,
     stateless_sql_plan_cache, vcache_adaptive_semantic,
     query_level_col_mvcc, semmv_unary_mvcc, tfidf_logreg_bm25, ablations.
"""

from __future__ import annotations

import copy
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import sqlast
from .models import (MethodConfig, ProbeRequest, ProbeResult, TaskOutcome,
                     TaskPlan)
from .prompts import (SYSTEM_PROMPT, build_full_prompt, build_patch_prompt,
                      canonical_output, make_synthesis, parse_patch,
                      parse_row_map, probe_microviews_with_retry,
                      probe_rows_with_retry, resolve_theme_label,
                      themes_from_allowed)


def _flag(label: str, priority: Any, status: Any, positive: str) -> bool:
    try:
        prio = int(priority)
    except Exception:
        prio = 1
    return bool((str(label) == str(positive) and prio >= 3)
                or str(status) == "critical")


class _UniqueSaltBackend:
    """Proxy giving every backend request a unique monotonic cache_salt."""

    _instance_lock = threading.Lock()
    _instance_seq = 0

    def __init__(self, backend: Any, base_salt: str) -> None:
        self._backend = backend
        self._base = str(base_salt or "lcivm")
        with _UniqueSaltBackend._instance_lock:
            _UniqueSaltBackend._instance_seq += 1
            self._instance_id = _UniqueSaltBackend._instance_seq
        self._counter = 0
        self._lock = threading.Lock()

    def _next_salt(self) -> str:
        with self._lock:
            self._counter += 1
            return (f"{self._base}:np{self._instance_id}:"
                    f"{self._counter}")

    def probe(self, req: Any) -> Any:
        req.salt = self._next_salt()
        return self._backend.probe(req)

    def probe_many(self, reqs: Sequence[Any]) -> List[Any]:
        if len(reqs) <= 1:
            return [self.probe(r) for r in reqs]
        workers = min(8, len(reqs))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(self.probe, reqs))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._backend, name)


@dataclass
class CacheEntry:
    entry_id: int
    db_key: str
    sql_template: str
    partition: int
    limit: int
    query_text: str
    query_emb: Any
    output: Dict[str, Any]
    lineage: Dict[str, Any]
    patch_chain_depth: int
    created_seq: int
    tables_read: List[str]
    table_versions: Dict[str, int]
    op_sig: Tuple[Any, ...] = ()
    cum_dirty_rows: int = 0
    exact_key: Optional[Tuple[Any, ...]] = None


@dataclass
class VMapEntry:
    label: str
    flag: bool
    epochs: Tuple[Tuple[str, str, int], ...]
    chain_depth: int
    created_seq: int
    snapshot_epoch: int = 0


class LineageCacheEngine:
    def __init__(self, db: Any, backend: Any, embedder: Any,
                 config: MethodConfig, tau_sem: float, salt: str,
                 seed: int = 42, tfidf_model: Any = None) -> None:
        self.db = db
        self.backend = backend
        self._probe_backend = (_UniqueSaltBackend(backend, salt)
                               if bool(getattr(config, "disable_apc_salt", False))
                               else backend)
        self.embedder = embedder
        self.config = config
        self.tau_sem = float(tau_sem)
        self.salt = salt
        self.seed = seed
        self.tfidf_model = tfidf_model
        self._lock = threading.RLock()
        self._plans: Dict[str, sqlast.QueryPlan] = {}
        self._entries: List[CacheEntry] = []
        self._vmap: Dict[Tuple[Any, ...], VMapEntry] = {}
        self._row_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._seq = 0
        self._vcache_tau = float(tau_sem)
        self._vcache_lookups = 0
        self._vcache_audits = 0
        self.stats: Dict[str, int] = {
            "clean_hits": 0, "delta_patches": 0, "full_recomputes": 0,
            "patch_fallbacks": 0, "semantic_hits": 0, "semantic_misses": 0,
            "vcache_audits": 0, "stale_hit_invariant": 0,
            "calls_full": 0, "calls_patch": 0, "entries_stored": 0,
            "vmap_hits": 0, "vmap_lookups": 0, "state_eq_cutoffs": 0,
            "dirty_rows": 0, "rows_total": 0, "retries": 0,
            "dmax_cap_rebuilds": 0,
            "exact_sql_lookups": 0, "exact_sql_hits": 0,
            "exact_sql_misses": 0, "cross_cohort_false_hits": 0,
            "write_stale_hits": 0, "vcache_cross_cohort_hits": 0,
            "vcache_write_stale_hits": 0, "vcache_lookups": 0,
            "microbatch_calls": 0, "microbatch_requests": 0,
            "vmap_late_finisher_suppressed": 0,
            "rowcache_late_finisher_suppressed": 0,
            "fair_row_cache_hits": 0, "fair_row_cache_dirty_rows": 0,
            "fair_row_cache_rows_total": 0,
        }
        self.simulated = not bool(getattr(backend, "is_real", True))
        if config.kind in ("stateless", "table_flush"):
            # Exact normalized SQL AST + sorted bound-parameter key ONLY;
            # never allowed to use approximate semantic embeddings.
            if config.semantic_lookup:
                raise RuntimeError(
                    f"{config.name}: exact-SQL cache must not enable semantic_lookup")
            self.config.exact_sql_key = True
        if config.kind == "vcache":
            if not config.semantic_lookup or not config.vcache:
                raise RuntimeError("vcache baseline must use semantic lookup")
        if config.kind == "regex":
            self.config.exact_sql_key = False

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _plan_for(self, task: TaskPlan) -> sqlast.QueryPlan:
        plan = self._plans.get(task.sql_template)
        if plan is None:
            plan = sqlast.parse_select(task.sql_template)
            self._plans[task.sql_template] = plan
        return plan

    @staticmethod
    def _digest_rows(rows: Sequence[Dict[str, Any]]) -> str:
        h = hashlib.blake2b(digest_size=8)
        for item in sorted(
                (str(r.get("rid")), str(r.get("text", "")),
                 str(r.get("text2", "")), str(r.get("detail_text", "")),
                 str(r.get("score", "")), str(r.get("priority", "")),
                 str(r.get("status", ""))) for r in rows):
            for part in item:
                h.update(part.encode("utf-8", "replace"))
                h.update(b"\x1f")
            h.update(b"\x1e")
        return h.hexdigest()

    def _order_rows(self, task: TaskPlan, rows: List[Dict[str, Any]],
                    mode: str, snap: Any = None) -> List[Dict[str, Any]]:
        if mode == "canonical":
            return sorted(rows, key=lambda r: int(r["rid"]))
        if mode == "volatility":
            if snap is not None:
                return sorted(rows, key=lambda r: (
                    snap.mut_count(str(int(r["rid"]))), int(r["rid"])))
            return sorted(rows, key=lambda r: (
                self.db.mut_count_of(int(r["rid"])), int(r["rid"])))
        if mode == "updated_desc":
            base = sorted(rows, key=lambda r: int(r["rid"]))
            if snap is not None:
                return sorted(base, key=lambda r: str(
                    snap.updated_at_of(str(int(r["rid"])))), reverse=True)
            return sorted(base, key=lambda r: str(
                self.db.updated_at_of(int(r["rid"]))), reverse=True)
        return sorted(rows, key=lambda r: int(r["rid"]))

    def _full_order_mode(self) -> str:
        if self.config.ordering_mode:
            return self.config.ordering_mode
        return "volatility" if self.config.use_volatility_order else "canonical"

    def _row_serial(self, task: TaskPlan, rows: Sequence[Dict[str, Any]]
                    ) -> List[Dict[str, Any]]:
        return [{
            "rid": int(r["rid"]), "text": r.get("text", ""),
            "text2": r.get("text2", ""), "detail_text": r.get("detail_text", ""),
            "score": r.get("score", 0.0), "priority": r.get("priority", 1),
            "status": r.get("status", "active"),
        } for r in rows]

    def _epoch_tags(self, plan: sqlast.QueryPlan,
                    rows: Sequence[Dict[str, Any]],
                    snap: Any = None) -> Optional[Dict[str, str]]:
        if not self.config.in_prompt_epoch_tags:
            return None
        versions = (snap.table_versions if snap is not None
                    else self.db.table_versions())
        tag = ".".join(f"{t}:{int(versions.get(t, 0))}"
                       for t in sorted(versions.keys()))
        return {str(int(r["rid"])): tag for r in rows}

    def _probe(self, prompt: str, kind: str, max_tokens: int,
               task: Optional[TaskPlan] = None) -> Tuple[ProbeResult, float]:
        req = ProbeRequest(
            prompt=prompt, system=SYSTEM_PROMPT, kind=kind,
            max_tokens=int(max_tokens), temperature=0.0,
            salt=self.salt,
            meta={"method": self.config.name, "kind": kind,
                  "task_id": (task.task_id if task is not None else ""),
                  "db_key": (task.db_key if task is not None else "")})
        t0 = time.perf_counter()
        res = self._probe_backend.probe(req)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        gpu_ms = wall_ms if not self.simulated else float(res.latency_ms)
        with self._lock:
            if kind == "patch":
                self.stats["calls_patch"] += 1
            else:
                self.stats["calls_full"] += 1
        return res, gpu_ms

    def _incomplete(self, outcome, res, t0, gpu_ms):
        """Never return a partial aggregate or publish a failed read."""
        outcome.output = {}
        outcome.tags.update(status="incomplete", missing_ids=list(res["missing"]),
                            missing_rows=len(res["missing"]),
                            error=res["error"] or "incomplete row coverage")
        outcome.elapsed_ms = self._elapsed_ms(t0, gpu_ms)
        return outcome

    def _probe_rows_complete(self, task: TaskPlan,
                             rows_serial: Sequence[Dict[str, Any]],
                             kind: str, max_tokens: int,
                             prompt_options: Optional[Dict[str, Any]] = None,
                             parse_fn: Any = None
                             ) -> Tuple[Dict[str, Any], float]:
        t0 = time.perf_counter()
        meta = {"method": self.config.name, "kind": kind,
                "task_id": task.task_id, "db_key": task.db_key}
        if self.config.use_prefixbatch:
            b = max(1, int(self.config.prefix_batch_size))
            m_tok = int(max_tokens)
            if b <= 1:
                m_tok = min(m_tok, 192)
            elif b <= 4:
                m_tok = min(m_tok, 256)
            else:
                m_tok = min(m_tok, 384)
            out = probe_microviews_with_retry(
                self._probe_backend, task, rows_serial, batch_size=b, kind=kind,
                max_tokens=m_tok, salt=self.salt, meta=meta,
                parse_fn=parse_fn, allow_retry=True,
                prompt_options=prompt_options)
            n_probe = len(out.get("probes", []))
            with self._lock:
                self.stats["microbatch_calls"] += 1
                self.stats["microbatch_requests"] += n_probe
        else:
            out = probe_rows_with_retry(
                self._probe_backend, task, rows_serial, kind=kind,
                max_tokens=int(max_tokens), salt=self.salt, meta=meta,
                prompt_options=prompt_options, parse_fn=parse_fn,
                allow_retry=True)
            n_probe = 1
            with self._lock:
                self.stats["microbatch_calls"] += 1
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if self.simulated:
            gpu_ms = float(sum(max(0.0, float(p.latency_ms))
                               for p in out.get("probes", [])))
        else:
            gpu_ms = wall_ms
        with self._lock:
            if kind == "patch":
                self.stats["calls_patch"] += max(1, n_probe)
            else:
                self.stats["calls_full"] += max(1, n_probe)
            self.stats["retries"] += int(out.get("retries", 0))
        return out, gpu_ms

    def _row_snapshot(self, plan: sqlast.QueryPlan, rid: int,
                      view: Any = None) -> Tuple[Tuple[str, str, int], ...]:
        rid_s = str(int(rid))
        if self.config.use_col_projection:
            if view is not None:
                return view.projected_epochs(rid_s, plan.projected_columns)
            return self.db.projected_epochs(rid, plan.projected_columns)
        if view is not None:
            return view.full_row_vector(rid_s, plan.tables_read())
        return tuple(
            (t, "__full__", int(self.db.full_row_epoch(t, rid)))
            for t in plan.tables_read())

    def _op_sig(self, task: TaskPlan) -> Tuple[Any, ...]:
        return (task.db_key, self.config.prefix_batch_size if self.config.use_prefixbatch else 0,
                task.label_question, tuple(task.allowed_labels),
                task.positive_label)

    # ------------------------------------------------------------------
    # Lineage capture / diff for query-level MVCC entries
    # ------------------------------------------------------------------
    def _capture_lineage(self, task: TaskPlan, plan: sqlast.QueryPlan,
                         rows: Sequence[Dict[str, Any]],
                         view: Any = None) -> Dict[str, Any]:
        row_epochs: Dict[str, Dict[str, Dict[str, int]]] = {}
        full_epochs: Dict[str, Dict[str, int]] = {}
        tables = plan.tables_read()
        for r in rows:
            rid = int(r["rid"])
            rid_s = str(rid)
            re: Dict[str, Dict[str, int]] = {}
            fe: Dict[str, int] = {}
            for table in tables:
                cols = plan.projected_columns.get(table, [])
                if view is not None:
                    re[table] = {c: view.col_epoch(table, rid_s, c) for c in cols}
                    fe[table] = view.full_epoch(table, rid_s)
                else:
                    re[table] = {c: self.db.col_epoch(table, rid, c) for c in cols}
                    fe[table] = self.db.full_row_epoch(table, rid)
            row_epochs[rid_s] = re
            full_epochs[rid_s] = fe
        pred_table = plan.primary_table()
        if view is not None:
            pred_epoch = view.predicate_epoch(pred_table, task.partition)
        else:
            pred_epoch = self.db.predicate_epoch(pred_table, task.partition)
        return {
            "row_epochs": row_epochs,
            "full_epochs": full_epochs,
            "pred_table": pred_table,
            "pred_epoch": pred_epoch,
            "tables_read": tables,
        }

    def _diff_entry(self, entry: CacheEntry, task: TaskPlan,
                    plan: sqlast.QueryPlan,
                    rows: Sequence[Dict[str, Any]],
                    view: Any = None) -> Dict[str, Any]:
        current = {str(int(r["rid"])): r for r in rows}
        cached = set(entry.lineage["row_epochs"].keys())
        current_rids = set(current.keys())
        if self.config.use_phantom_guard:
            inserted = sorted(current_rids - cached, key=lambda x: int(x))
            deleted = sorted(cached - current_rids, key=lambda x: int(x))
        else:
            inserted = []
            deleted = sorted(cached - current_rids, key=lambda x: int(x))
        updated: List[str] = []
        tables = plan.tables_read()
        for rid_s in sorted(cached & current_rids, key=lambda x: int(x)):
            rid = int(rid_s)
            changed = False
            if self.config.use_col_projection:
                stored = entry.lineage["row_epochs"][rid_s]
                for table in tables:
                    for col in plan.projected_columns.get(table, []):
                        cur_e = (view.col_epoch(table, rid_s, col)
                                 if view is not None else
                                 self.db.col_epoch(table, rid, col))
                        if cur_e != int(
                                stored.get(table, {}).get(col, -1)):
                            changed = True
                            break
                    if changed:
                        break
            else:
                stored_full = entry.lineage["full_epochs"][rid_s]
                for table in tables:
                    cur_e = (view.full_epoch(table, rid_s)
                             if view is not None else
                             self.db.full_row_epoch(table, rid))
                    if cur_e != int(
                            stored_full.get(table, -1)):
                        changed = True
                        break
            if changed:
                updated.append(rid_s)
        pred_changed = False
        phantom_only = False
        if self.config.use_phantom_guard:
            if view is not None:
                cur_pred = view.predicate_epoch(entry.lineage["pred_table"],
                                                task.partition)
            else:
                cur_pred = self.db.predicate_epoch(entry.lineage["pred_table"],
                                                   task.partition)
            pred_changed = cur_pred != int(entry.lineage["pred_epoch"])
            if pred_changed and not (inserted or deleted or updated):
                phantom_only = True
        dirty_count = len(updated) + len(inserted) + len(deleted)
        if phantom_only:
            dirty_count = max(1, dirty_count)
        return {
            "updated": updated, "inserted": inserted, "deleted": deleted,
            "dirty_count": int(dirty_count), "pred_changed": bool(pred_changed),
            "phantom_only": bool(phantom_only),
            "current": current,
        }

    # ------------------------------------------------------------------
    # Entry / V_map management
    # ------------------------------------------------------------------
    def _exact_sql_key(self, task: TaskPlan) -> Tuple[Any, ...]:
        sql_norm = " ".join(str(task.sql_template).split()).lower()
        params = (("bucket", int(task.partition)), ("limit", int(task.limit)))
        return (task.db_key, sql_norm, tuple(sorted(params)))

    def _entry_is_stale(self, entry: CacheEntry, task: TaskPlan,
                        plan: sqlast.QueryPlan,
                        rows: Sequence[Dict[str, Any]],
                        view: Any = None) -> bool:
        if not entry.lineage:
            return False
        current = {str(int(r["rid"])): r for r in rows}
        cached = set(entry.lineage.get("row_epochs", {}).keys())
        if set(current.keys()) != cached:
            return True
        tables = plan.tables_read()
        for rid_s in cached:
            rid = int(rid_s)
            if self.config.use_col_projection:
                stored = entry.lineage["row_epochs"][rid_s]
                for table in tables:
                    for col in plan.projected_columns.get(table, []):
                        cur_e = (view.col_epoch(table, rid_s, col)
                                 if view is not None else
                                 self.db.col_epoch(table, rid, col))
                        if cur_e != int(
                                stored.get(table, {}).get(col, -1)):
                            return True
            else:
                stored_full = entry.lineage.get("full_epochs", {}).get(rid_s, {})
                for table in tables:
                    cur_e = (view.full_epoch(table, rid_s)
                             if view is not None else
                             self.db.full_row_epoch(table, rid))
                    if cur_e != int(
                            stored_full.get(table, -1)):
                        return True
        return False

    def _store_entry(self, task: TaskPlan, plan: sqlast.QueryPlan,
                     rows: Sequence[Dict[str, Any]], query_text: str,
                     query_emb: Any, output: Dict[str, Any],
                     depth: int, cum_dirty_rows: int = 0,
                     exact_key: Optional[Tuple[Any, ...]] = None,
                     view: Any = None
                     ) -> CacheEntry:
        with self._lock:
            self._seq += 1
            entry = CacheEntry(
                entry_id=self._seq, db_key=task.db_key,
                sql_template=task.sql_template, partition=int(task.partition),
                limit=int(task.limit), query_text=query_text,
                query_emb=query_emb, output=copy.deepcopy(output),
                lineage=self._capture_lineage(task, plan, rows, view=view),
                patch_chain_depth=int(depth), created_seq=self._seq,
                tables_read=plan.tables_read(),
                table_versions=(dict(view.table_versions) if view is not None
                                else self.db.table_versions()),
                op_sig=self._op_sig(task),
                cum_dirty_rows=int(cum_dirty_rows),
                exact_key=exact_key)
            self._entries.append(entry)
            self.stats["entries_stored"] += 1
            return entry

    def _cohort_entries(self, task: TaskPlan) -> List[CacheEntry]:
        sig = self._op_sig(task)
        with self._lock:
            return [e for e in self._entries
                    if e.db_key == task.db_key and
                    e.sql_template == task.sql_template and
                    int(e.partition) == int(task.partition) and
                    int(e.limit) == int(task.limit) and
                    e.op_sig == sig]

    def _ancestors(self, task: TaskPlan, emb: Any) -> List[Tuple[float, CacheEntry]]:
        entries = self._cohort_entries(task)
        if not entries:
            return []
        entries = sorted(entries, key=lambda e: e.created_seq, reverse=True)
        out: List[Tuple[float, CacheEntry]] = []
        for e in entries:
            sim = 1.0
            if emb is not None and e.query_emb is not None:
                try:
                    sim = float(np.dot(emb, e.query_emb))
                except Exception:
                    sim = 0.0
            out.append((sim, e))
        return out

    def _latest_cohort_entry(self, task: TaskPlan,
                             emb: Any = None) -> Optional[CacheEntry]:
        entries = self._cohort_entries(task)
        if not entries:
            return None
        return sorted(entries, key=lambda e: e.created_seq, reverse=True)[0]

    def _vmap_key(self, task: TaskPlan, rid: int) -> Tuple[Any, ...]:
        return (self._op_sig(task), int(rid))

    def _vmap_get(self, task: TaskPlan, rid: int) -> Optional[VMapEntry]:
        with self._lock:
            return self._vmap.get(self._vmap_key(task, rid))

    def _vmap_put(self, task: TaskPlan, rid: int, label: str, flag: bool,
                  epochs: Tuple[Tuple[str, str, int], ...],
                  chain_depth: int, snapshot_epoch: int = 0) -> None:
        key = self._vmap_key(task, rid)
        new_max = max((int(e[2]) for e in epochs), default=0)
        with self._lock:
            old = self._vmap.get(key)
            if old is not None and not self.config.unsafe_post_lineage:
                old_max = max((int(e[2]) for e in old.epochs), default=0)
                old_snap = int(getattr(old, "snapshot_epoch", 0) or 0)
                if old_max > new_max or old_snap > int(snapshot_epoch):
                    self.stats["vmap_late_finisher_suppressed"] += 1
                    return
            self._seq += 1
            self._vmap[key] = VMapEntry(
                label=str(label), flag=bool(flag), epochs=epochs,
                chain_depth=int(chain_depth), created_seq=self._seq,
                snapshot_epoch=int(snapshot_epoch))

    # ------------------------------------------------------------------
    # Main dispatch
    # ------------------------------------------------------------------
    def handle_query(self, task: TaskPlan) -> TaskOutcome:
        t0 = time.perf_counter()
        outcome = TaskOutcome(
            task_id=task.task_id, spec_id=task.spec_id, db_key=task.db_key,
            phase=task.phase, part=task.part, elapsed_ms=0.0)
        outcome.tags["status"] = "complete"
        plan = self._plan_for(task)
        view = self.db.execute_snapshot_query(
            plan, task.partition, task.limit)
        rows = view.rows
        outcome.tags["snapshot_epoch"] = int(view.global_epoch)
        outcome.tags["snapshot_rows_meta"] = [
            [int(r["rid"]), int(r.get("priority", 1)),
             str(r.get("status", "active"))] for r in rows]
        outcome.rows_total = len(rows)
        outcome.retrieved_rset_digest = self._digest_rows(rows)
        outcome.retrieved_rows_digest = outcome.retrieved_rset_digest
        outcome.query_text_digest = hashlib.blake2b(
            task.query_text.encode("utf-8", "replace"), digest_size=8).hexdigest()
        gpu_ms = 0.0

        if self.config.kind in ("uncached", "uncached_prefixbatch",
                                "monolithic", "regex"):
            if self.config.kind == "regex":
                out = self._regex_output(task, rows)
                outcome.output = out
                outcome.elapsed_ms = self._elapsed_ms(t0, gpu_ms)
                return outcome
            if self.config.kind == "monolithic":
                mode = "updated_desc"
            elif self.config.use_volatility_order:
                mode = "volatility"
            elif self.config.ordering_mode:
                mode = self.config.ordering_mode
            else:
                mode = "canonical"
            ordered = self._order_rows(task, rows, mode, view)
            ordered_serial = self._row_serial(task, ordered)
            popts: Dict[str, Any] = {}
            if self.config.kind == "monolithic":
                try:
                    shared = self.db.snapshot_rows(8)
                except Exception:
                    shared = []
                popts["shared_context_rows"] = shared
            out_res, ms = self._probe_rows_complete(
                task, ordered_serial, "full", 768, prompt_options=popts)
            outcome.tags.setdefault("batch_audit", []).extend(out_res["batch_audit"])
            gpu_ms += ms
            outcome.calls_full = (
                max(1, len(out_res.get("probes", [1])))
                if self.config.use_prefixbatch else 1)
            outcome.prompt_tokens = int(out_res["prompt_tokens"])
            outcome.completion_tokens = int(out_res["completion_tokens"])
            outcome.cached_tokens = int(out_res["cached_tokens"])
            outcome.tags["llm_retries"] = int(out_res["retries"])
            outcome.tags["missing_rows"] = int(len(out_res.get("missing", [])))
            outcome.tags["micro_batches"] = int(out_res.get("micro_batches", 1))
            if not out_res["ok"]:
                return self._incomplete(outcome, out_res, t0, gpu_ms)
            out = self._output_from_parsed(task, rows, out_res["parsed"],
                                           out_res["summary"])
            outcome.output = out
            outcome.full_recompute = 0 if self.config.kind != "uncached_prefixbatch" else 1
            outcome.elapsed_ms = self._elapsed_ms(t0, gpu_ms)
            return outcome

        if self.config.kind == "tfidf":
            out = self._tfidf_output(task, rows)
            outcome.output = out
            outcome.elapsed_ms = self._elapsed_ms(t0, gpu_ms)
            return outcome

        if self.config.kind in ("stateless", "table_flush"):
            # Exact normalized SQL AST + sorted bound-parameter key ONLY:
            # zero embedding lookup / zero embedder invocation.
            outcome, gpu_ms = self._handle_semantic_baseline(
                task, rows, None, outcome, t0, view)
            return outcome

        if self.config.kind == "vcache":
            emb = self.embedder.encode_one(task.query_text) \
                if self.embedder is not None else None
            outcome, gpu_ms = self._handle_semantic_baseline(
                task, rows, emb, outcome, t0, view)
            return outcome

        emb = self.embedder.encode_one(task.query_text) \
            if self.embedder is not None else None

        if self.config.fair_row_cache:
            return self._handle_fair_row_cache_query(
                task, plan, rows, emb, outcome, t0, view)

        if self.config.use_vmap:
            return self._handle_vmap_query(
                task, plan, rows, emb, outcome, t0, view)

        # Query-level Column+SIREAD MVCC path (baseline / ablation).
        chosen_clean: Optional[CacheEntry] = None
        ancestors = self._ancestors(task, emb)
        diffs: Dict[int, Dict[str, Any]] = {}
        for sim, e in ancestors:
            d = self._diff_entry(e, task, plan, rows, view)
            diffs[e.entry_id] = d
            if d["dirty_count"] == 0 and not d["phantom_only"]:
                chosen_clean = e
                break
        if chosen_clean is not None:
            with self._lock:
                self.stats["clean_hits"] += 1
            outcome.output = copy.deepcopy(chosen_clean.output)
            outcome.clean_hit = 1
            outcome.elapsed_ms = self._elapsed_ms(t0, gpu_ms)
            return outcome

        candidate_entry: Optional[CacheEntry] = None
        candidate_diff: Optional[Dict[str, Any]] = None
        best_rank: Optional[Tuple[int, int, float]] = None
        for sim, e in ancestors:
            d = diffs[e.entry_id]
            cap_ok = True
            if self.config.use_dmax_cap:
                cap_ok = (e.patch_chain_depth < self.config.d_max and
                          (e.cum_dirty_rows + d["dirty_count"]) <=
                          self.config.dirty_frac_cap * float(task.limit))
            if (not d["phantom_only"]) and 1 <= d["dirty_count"] <= self.config.k_max \
                    and cap_ok:
                rank = (-int(d["dirty_count"]), int(e.created_seq), float(sim))
                if best_rank is None or rank > best_rank:
                    best_rank = rank
                    candidate_entry = e
                    candidate_diff = d
        if candidate_entry is not None and self.config.use_delta_patch and \
                candidate_diff is not None:
            patched = self._try_delta_patch(task, rows, candidate_entry,
                                            candidate_diff, emb, view, outcome=outcome)
            gpu_ms += patched["gpu_ms"]
            outcome.prompt_tokens += int(patched.get("prompt_tokens", 0) or 0)
            outcome.completion_tokens += int(patched.get("completion_tokens", 0) or 0)
            outcome.cached_tokens += int(patched.get("cached_tokens", 0) or 0)
            outcome.dirty_rows = int(candidate_diff["dirty_count"])
            outcome.vmap_hits = max(0, len(rows) - outcome.dirty_rows)
            outcome.tags["llm_retries"] = outcome.tags.get("llm_retries", 0) + int(
                patched.get("retries", 0))
            if patched.get("ok"):
                outcome.output = patched["output"]
                outcome.delta_patch = 1
                outcome.calls_patch = 1
                outcome.state_eq_cutoff = int(patched.get("state_eq", 0))
                outcome.elapsed_ms = self._elapsed_ms(t0, gpu_ms)
                with self._lock:
                    self.stats["delta_patches"] += 1
                    if outcome.state_eq_cutoff:
                        self.stats["state_eq_cutoffs"] += 1
                return outcome
            outcome.patch_fallback = 1
            outcome.calls_patch = 1
            with self._lock:
                self.stats["patch_fallbacks"] += 1

        # Full recomputation.
        mode = self._full_order_mode()
        ordered = self._order_rows(task, rows, mode, view)
        ordered_serial = self._row_serial(task, ordered)
        popts: Dict[str, Any] = {
            "epoch_tags": self._epoch_tags(plan, ordered, view),
            "slot_padding": self.config.fixed_slot_padding,
        }
        out_res, ms = self._probe_rows_complete(
            task, ordered_serial, "full", 768, prompt_options=popts)
        outcome.tags.setdefault("batch_audit", []).extend(out_res["batch_audit"])
        gpu_ms += ms
        outcome.calls_full = (
            max(1, len(out_res.get("probes", [1])))
            if self.config.use_prefixbatch else 1)
        outcome.tags["micro_batches"] = int(out_res.get("micro_batches", 1))
        outcome.prompt_tokens += int(out_res["prompt_tokens"])
        outcome.completion_tokens += int(out_res["completion_tokens"])
        outcome.cached_tokens += int(out_res["cached_tokens"])
        outcome.tags["llm_retries"] = outcome.tags.get("llm_retries", 0) + int(
            out_res["retries"])
        outcome.tags["missing_rows"] = int(len(out_res.get("missing", [])))
        if not out_res["ok"]:
            return self._incomplete(outcome, out_res, t0, gpu_ms)
        out = self._output_from_parsed(task, rows, out_res["parsed"],
                                       out_res["summary"])
        outcome.output = out
        outcome.full_recompute = 1
        outcome.elapsed_ms = self._elapsed_ms(t0, gpu_ms)
        with self._lock:
            self.stats["full_recomputes"] += 1
        self._store_entry(task, plan, rows, task.query_text, emb, out,
                          depth=0, cum_dirty_rows=0, view=view)
        return outcome

    # ------------------------------------------------------------------
    # Cross-query row-scoped V_map path (LineageCache-IVM + SemMV)
    # ------------------------------------------------------------------
    def _handle_vmap_query(self, task: TaskPlan, plan: sqlast.QueryPlan,
                           rows: Sequence[Dict[str, Any]], emb: Any,
                           outcome: TaskOutcome, t0: float,
                           view: Any = None) -> TaskOutcome:
        gpu_ms = 0.0
        latest = self._latest_cohort_entry(task, emb)
        prior_rids: Optional[set] = None
        visible = list(rows)
        if (not self.config.use_phantom_guard) and latest is not None:
            prior_rids = set(latest.lineage["row_epochs"].keys())
            live_by_rid = {str(int(r["rid"])): r for r in rows}
            known_dirty_or_missing = False
            for rid_s in sorted(prior_rids):
                r_live = live_by_rid.get(rid_s)
                if r_live is None:
                    known_dirty_or_missing = True
                    break
                eps_now = self._row_snapshot(plan, int(rid_s), view)
                old = self._vmap_get(task, int(rid_s))
                if old is None or old.epochs != eps_now:
                    known_dirty_or_missing = True
                    break
            if not known_dirty_or_missing:
                visible = [r for r in rows
                           if str(int(r["rid"])) in prior_rids]
        current_by_rid = {str(int(r["rid"])): r for r in visible}
        visible_serial = self._row_serial(task, visible)

        clean_labels: Dict[str, str] = {}
        clean_flags: Dict[str, bool] = {}
        dirty: List[Tuple[str, Dict[str, Any], Optional[VMapEntry],
                          Tuple[Tuple[str, str, int], ...]]] = []
        with self._lock:
            self.stats["rows_total"] += len(visible)
            self.stats["vmap_lookups"] += len(visible)
        for r in visible:
            rid_s = str(int(r["rid"]))
            eps_now = self._row_snapshot(plan, int(rid_s), view)
            old = self._vmap_get(task, int(rid_s))
            if old is not None and old.epochs == eps_now:
                clean_labels[rid_s] = old.label
                clean_flags[rid_s] = _flag(old.label, r.get("priority", 1),
                                           r.get("status", "active"),
                                           task.positive_label)
            else:
                dirty.append((rid_s, r, old, eps_now))
        with self._lock:
            self.stats["vmap_hits"] += len(clean_labels)
            self.stats["dirty_rows"] += len(dirty)
        outcome.vmap_hits = len(clean_labels)
        outcome.dirty_rows = len(dirty)
        latest_depth = int(latest.patch_chain_depth) if latest is not None else 0
        latest_cum = int(latest.cum_dirty_rows) if latest is not None else 0

        if not dirty:
            # Labels may have been refreshed by another query; always derive
            # this query's deterministic aggregate from the current snapshot.
            assessments = {
                rid_s: {"label": clean_labels[rid_s],
                        "flag": clean_flags[rid_s]}
                for rid_s in clean_labels}
            syn = make_synthesis(assessments, visible_serial,
                                 task.allowed_labels, "")
            out = canonical_output(assessments, syn)
            with self._lock:
                self.stats["clean_hits"] += 1
            outcome.clean_hit = 1
            outcome.output = out
            outcome.elapsed_ms = self._elapsed_ms(t0, gpu_ms)
            # Preserve cohort patch-chain state across clean-hit refresh.
            self._store_entry(task, plan, visible, task.query_text, emb, out,
                              depth=latest_depth, cum_dirty_rows=latest_cum,
                              view=view)
            return outcome

        # Unified Algorithm 1 line 18 dispatch: in PrefixBatch mode evaluate
        # ONLY the uncovered dirty/inserted rows U even when |U| > k_max.
        if self.config.use_prefixbatch:
            patch_shape_ok = len(dirty) >= 1
        else:
            patch_shape_ok = 1 <= len(dirty) <= int(self.config.k_max)
        cap_exceeded = False
        if (self.config.use_dmax_cap and latest is not None and
                patch_shape_ok):
            cap_exceeded = (latest_depth >= int(self.config.d_max) or
                            (latest_cum + len(dirty)) >
                            float(self.config.dirty_frac_cap) * float(task.limit))
        eligible_patch = (
            self.config.use_delta_patch and latest is not None and
            patch_shape_ok and not cap_exceeded)
        if cap_exceeded and self.config.use_delta_patch:
            with self._lock:
                self.stats["dmax_cap_rebuilds"] += 1
        if eligible_patch:
            dirty_rows = sorted([r for _rs, r, _old, _snap in dirty],
                                key=lambda x: int(x["rid"]))
            dirty_rows = self._order_rows(
                task, dirty_rows, self._full_order_mode(), view)
            dirty_serial = self._row_serial(task, dirty_rows)
            out_res, ms = self._probe_rows_complete(
                task, dirty_serial, "patch", 256, parse_fn=parse_patch)
            outcome.tags.setdefault("batch_audit", []).extend(out_res["batch_audit"])
            gpu_ms += ms
            outcome.prompt_tokens += int(out_res["prompt_tokens"])
            outcome.completion_tokens += int(out_res["completion_tokens"])
            outcome.cached_tokens += int(out_res["cached_tokens"])
            outcome.tags["llm_retries"] = outcome.tags.get("llm_retries", 0) + int(
                out_res["retries"])
            parsed = out_res["parsed"]
            summary = out_res["summary"]
            required = {rs for rs, _r, _old, _snap in dirty}
            if out_res["ok"] and required.issubset(parsed.keys()):
                if self.config.unsafe_post_lineage:
                    view_store = self.db.execute_snapshot_query(
                        plan, task.partition, task.limit)
                else:
                    view_store = view
                outcome.calls_patch += (
                    max(1, len(out_res.get("probes", [1])))
                    if self.config.use_prefixbatch else 1)
                outcome.tags["micro_batches"] = int(out_res.get("micro_batches", 1))
                state_eq = True
                vmap_snap_epoch = int(getattr(
                    view_store, "global_epoch", 0) or 0)
                for rid_s, r, old, eps_now in dirty:
                    new_label = str(parsed[rid_s]["label"])
                    new_flag = _flag(new_label, r.get("priority", 1),
                                     r.get("status", "active"),
                                     task.positive_label)
                    new_depth = (old.chain_depth + 1) if old is not None else 0
                    if old is None or (old.label, old.flag) != (new_label, new_flag):
                        state_eq = False
                    eps_store = (self._row_snapshot(plan, int(rid_s), view_store)
                                 if self.config.unsafe_post_lineage else eps_now)
                    self._vmap_put(task, int(rid_s), new_label, new_flag,
                                   eps_store,
                                   new_depth,
                                   snapshot_epoch=vmap_snap_epoch)
                    clean_labels[rid_s] = new_label
                    clean_flags[rid_s] = new_flag
                for rid_s, _r in current_by_rid.items():
                    if rid_s not in clean_labels:
                        state_eq = False
                new_cum = latest_cum + len(dirty)
                new_entry_depth = latest_depth + 1
                if state_eq and self.config.use_state_eq_cutoff:
                    # Unchanged labels/flags do not imply stable priority
                    # ordering or membership; rebuild the deterministic
                    # relational aggregate over the current snapshot.
                    assessments = {rs: {"label": clean_labels[rs],
                                        "flag": clean_flags[rs]}
                                   for rs in clean_labels}
                    syn = make_synthesis(assessments, visible_serial,
                                         task.allowed_labels, "")
                    out = canonical_output(assessments, syn)
                    outcome.delta_patch = 1
                    outcome.state_eq_cutoff = 1
                    outcome.output = out
                    outcome.elapsed_ms = self._elapsed_ms(t0, gpu_ms)
                    with self._lock:
                        self.stats["delta_patches"] += 1
                        self.stats["state_eq_cutoffs"] += 1
                    self._store_entry(
                        task, plan, visible, task.query_text, emb, out,
                        depth=new_entry_depth, cum_dirty_rows=new_cum,
                        view=view_store)
                    return outcome
                if state_eq and not self.config.use_state_eq_cutoff:
                    # Ablation: without algebraic state-equivalence pruning the
                    # downstream cohort synthesis is recomputed in full.
                    pass
                else:
                    assessments = {rs: {"label": clean_labels[rs],
                                        "flag": clean_flags[rs]}
                                   for rs in clean_labels}
                    prior_summary = ""
                    if latest is not None:
                        prior_summary = latest.output.get("synthesis", {}).get(
                            "brief_summary", "")
                    syn = make_synthesis(assessments, visible_serial,
                                         task.allowed_labels,
                                         summary or prior_summary)
                    out = canonical_output(assessments, syn)
                    outcome.delta_patch = 1
                    outcome.output = out
                    outcome.elapsed_ms = self._elapsed_ms(t0, gpu_ms)
                    with self._lock:
                        self.stats["delta_patches"] += 1
                    self._store_entry(task, plan, visible, task.query_text, emb,
                                      out, depth=new_entry_depth,
                                      cum_dirty_rows=new_cum, view=view_store)
                    return outcome
            else:
                outcome.calls_patch += (
                    max(1, len(out_res.get("probes", [1])))
                    if self.config.use_prefixbatch else 1)
                outcome.patch_fallback = 1
                outcome.tags["patch_error"] = (
                    f"ok={out_res['ok']} missing="
                    f"{sorted(required - set(parsed.keys()))[:5]} "
                    f"err={str(out_res.get('error', ''))[:80]!r}")
                with self._lock:
                    self.stats["patch_fallbacks"] += 1

        # Full rebuild path (k > k_max, chain/dirty cap, or patch failure).
        mode = self._full_order_mode()
        ordered = self._order_rows(task, visible, mode, view)
        ordered_serial = self._row_serial(task, ordered)
        popts: Dict[str, Any] = {
            "epoch_tags": self._epoch_tags(plan, ordered, view),
            "slot_padding": self.config.fixed_slot_padding,
        }
        out_res, ms = self._probe_rows_complete(
            task, ordered_serial, "full", 768, prompt_options=popts)
        outcome.tags.setdefault("batch_audit", []).extend(out_res["batch_audit"])
        gpu_ms += ms
        view_store = (self.db.execute_snapshot_query(
            plan, task.partition, task.limit)
            if self.config.unsafe_post_lineage else view)
        outcome.calls_full += (
            max(1, len(out_res.get("probes", [1])))
            if self.config.use_prefixbatch else 1)
        outcome.tags["micro_batches"] = int(out_res.get("micro_batches", 1))
        outcome.prompt_tokens += int(out_res["prompt_tokens"])
        outcome.completion_tokens += int(out_res["completion_tokens"])
        outcome.cached_tokens += int(out_res["cached_tokens"])
        outcome.tags["llm_retries"] = outcome.tags.get("llm_retries", 0) + int(
            out_res["retries"])
        outcome.tags["missing_rows"] = int(len(out_res.get("missing", [])))
        if not out_res["ok"]:
            return self._incomplete(outcome, out_res, t0, gpu_ms)
        out = self._output_from_parsed(task, rows, out_res["parsed"],
                                       out_res["summary"])
        outcome.output = out
        outcome.full_recompute = 1
        outcome.elapsed_ms = self._elapsed_ms(t0, gpu_ms)
        with self._lock:
            self.stats["full_recomputes"] += 1
        self._refresh_vmap_after_full(task, plan, visible, out, view_store)
        self._store_entry(task, plan, visible, task.query_text, emb, out,
                          depth=0, cum_dirty_rows=0, view=view_store)
        return outcome

    def _refresh_vmap_after_full(self, task: TaskPlan, plan: sqlast.QueryPlan,
                                 visible: Sequence[Dict[str, Any]],
                                 out: Dict[str, Any],
                                 view: Any = None) -> None:
        assessments = out.get("row_assessments", {}) or {}
        for r in visible:
            rid_s = str(int(r["rid"]))
            a = assessments.get(rid_s)
            if not isinstance(a, dict):
                continue
            label = str(a.get("label", ""))
            if not label:
                continue
            flag = _flag(label, r.get("priority", 1), r.get("status", "active"),
                         task.positive_label)
            eps_now = self._row_snapshot(plan, int(rid_s), view)
            snap_epoch = int(getattr(view, "global_epoch", 0) or 0)
            self._vmap_put(task, int(rid_s), label, flag, eps_now, 0,
                           snapshot_epoch=snap_epoch)

    # ------------------------------------------------------------------
    # Insertion-safe per-query row-cache baselines (Round 6 fair baselines)
    # ------------------------------------------------------------------
    def _fair_cache_key(self, task: TaskPlan, rid_s: str) -> Tuple[Any, ...]:
        return (task.db_key, task.sql_template, int(task.partition),
                self._op_sig(task), str(rid_s))

    def _handle_fair_row_cache_query(
            self, task: TaskPlan, plan: sqlast.QueryPlan,
            rows: Sequence[Dict[str, Any]], emb: Any,
            outcome: TaskOutcome, t0: float, view: Any = None) -> TaskOutcome:
        gpu_ms = 0.0
        rows_serial = self._row_serial(task, rows)
        clean_labels: Dict[str, str] = {}
        clean_flags: Dict[str, bool] = {}
        dirty: List[Tuple[str, Dict[str, Any], Dict[str, Any],
                          Tuple[Tuple[str, str, int], ...]]] = []
        with self._lock:
            self.stats["rows_total"] += len(rows)
            self.stats["fair_row_cache_rows_total"] += len(rows)
        for r in rows:
            rid_s = str(int(r["rid"]))
            eps_now = self._row_snapshot(plan, int(rid_s), view)
            key = self._fair_cache_key(task, rid_s)
            with self._lock:
                cached = self._row_cache.get(key)
                if cached is not None:
                    cached = dict(cached)
            if cached is not None and cached.get("epochs") == eps_now:
                clean_labels[rid_s] = str(cached["label"])
                clean_flags[rid_s] = _flag(
                    cached["label"], r.get("priority", 1),
                    r.get("status", "active"), task.positive_label)
            else:
                dirty.append((rid_s, r, cached or {}, eps_now))
        outcome.dirty_rows = len(dirty)
        outcome.vmap_hits = len(rows) - len(dirty)
        with self._lock:
            self.stats["fair_row_cache_hits"] += len(clean_labels)
            self.stats["fair_row_cache_dirty_rows"] += len(dirty)

        if dirty:
            dirty_rows = [r for _rid_s, r, _old, _eps in dirty]
            dirty_rows = self._order_rows(
                task, dirty_rows, self._full_order_mode(), view)
            dirty_serial = self._row_serial(task, dirty_rows)
            max_tok = 768 if not self.config.use_prefixbatch else 256
            out_res, ms = self._probe_rows_complete(
                task, dirty_serial, "full", max_tok, parse_fn=parse_row_map)
            outcome.tags.setdefault("batch_audit", []).extend(out_res["batch_audit"])
            gpu_ms += ms
            outcome.prompt_tokens += int(out_res["prompt_tokens"])
            outcome.completion_tokens += int(out_res["completion_tokens"])
            outcome.cached_tokens += int(out_res["cached_tokens"])
            outcome.tags["llm_retries"] = outcome.tags.get("llm_retries", 0) + int(
                out_res["retries"])
            parsed = out_res["parsed"]
            required = {rid_s for rid_s, _r, _old, _eps in dirty}
            if (not out_res["ok"]) or (not required.issubset(parsed.keys())):
                outcome.calls_full += len(out_res["probes"])
                outcome.tags["fair_row_cache_fallback"] = 1
                # Deterministic fallback: recompute all rows with same layout.
                ordered = self._order_rows(
                    task, list(rows), self._full_order_mode(), view)
                all_serial = self._row_serial(task, ordered)
                out_res, ms2 = self._probe_rows_complete(
                    task, all_serial, "full",
                    768 if not self.config.use_prefixbatch else 256,
                    parse_fn=parse_row_map)
                outcome.tags.setdefault("batch_audit", []).extend(out_res["batch_audit"])
                gpu_ms += ms2
                outcome.prompt_tokens += int(out_res["prompt_tokens"])
                outcome.completion_tokens += int(out_res["completion_tokens"])
                outcome.cached_tokens += int(out_res["cached_tokens"])
                outcome.tags["llm_retries"] = outcome.tags.get(
                    "llm_retries", 0) + int(out_res["retries"])
                parsed = out_res["parsed"]
                dirty = [(str(int(r["rid"])), r, {}, 
                          self._row_snapshot(plan, int(r["rid"]), view))
                         for r in rows]
            outcome.calls_full += len(out_res["probes"])
            outcome.tags["micro_batches"] = int(out_res.get("micro_batches", 1))
            if not out_res["ok"]:
                return self._incomplete(outcome, out_res, t0, gpu_ms)
            for rid_s, r, old, eps_now in dirty:
                label = str(parsed[rid_s]["label"])
                flag = _flag(label, r.get("priority", 1),
                             r.get("status", "active"),
                             task.positive_label)
                key = self._fair_cache_key(task, rid_s)
                new_max = max((int(e[2]) for e in eps_now), default=0)
                new_snap = int(getattr(view, "global_epoch", 0) or 0)
                with self._lock:
                    cur = self._row_cache.get(key)
                    suppress = False
                    if cur is not None:
                        old_max = max(
                            (int(e[2]) for e in cur.get("epochs", ())),
                            default=0)
                        old_snap = int(cur.get("snapshot_epoch", 0) or 0)
                        if old_max > new_max or old_snap > new_snap:
                            suppress = True
                            self.stats[
                                "rowcache_late_finisher_suppressed"] += 1
                    if not suppress:
                        self._row_cache[key] = {
                            "label": label, "flag": bool(flag),
                            "epochs": eps_now,
                            "snapshot_epoch": new_snap}
                clean_labels[rid_s] = label
                clean_flags[rid_s] = flag
            outcome.tags.setdefault("fair_row_cache_fallback", 0)
        assessments = {
            rid_s: {"label": clean_labels[rid_s],
                    "flag": bool(clean_flags[rid_s])}
            for rid_s in clean_labels}
        syn = make_synthesis(assessments, rows_serial,
                             task.allowed_labels, "")
        out = canonical_output(assessments, syn)
        outcome.output = out
        if not dirty:
            outcome.clean_hit = 1
            with self._lock:
                self.stats["clean_hits"] += 1
        else:
            outcome.delta_patch = 1
            with self._lock:
                self.stats["delta_patches"] += 1
        outcome.elapsed_ms = self._elapsed_ms(t0, gpu_ms)
        return outcome

    def _elapsed_ms(self, t0: float, gpu_ms: float) -> float:
        wall = (time.perf_counter() - t0) * 1000.0
        if self.simulated:
            return float(wall + gpu_ms)
        return float(wall)

    def _output_from_parsed(self, task: TaskPlan,
                            rows: Sequence[Dict[str, Any]],
                            parsed: Dict[str, Dict[str, Any]],
                            summary: str = ""
                            ) -> Dict[str, Any]:
        rows_serial = self._row_serial(task, rows)
        by_rid = {str(r["rid"]): r for r in rows_serial}
        valid: Dict[str, Dict[str, Any]] = {}
        for rid, a in parsed.items():
            row = by_rid.get(str(rid))
            if row is None:
                continue
            label = resolve_theme_label(a.get("label", ""),
                                        task.allowed_labels,
                                        row.get("priority", 1))
            if not label:
                continue
            flag = _flag(label, row.get("priority", 1),
                         row.get("status", "active"),
                         task.positive_label)
            valid[str(rid)] = {"label": label, "flag": bool(flag)}
        syn = make_synthesis(valid, rows_serial, task.allowed_labels, summary)
        return canonical_output(valid, syn)

    def _output_from_full(self, task: TaskPlan,
                          rows: Sequence[Dict[str, Any]],
                          res: ProbeResult,
                          ordered: Sequence[Dict[str, Any]]
                          ) -> Tuple[Dict[str, Any], int, int, int]:
        parsed, summary, _info = parse_row_map(res.text, task.allowed_labels)
        out = self._output_from_parsed(task, rows, parsed, summary)
        return (out, int(res.prompt_tokens), int(res.completion_tokens),
                int(res.cached_tokens))

    def _try_delta_patch(self, task: TaskPlan,
                         rows: Sequence[Dict[str, Any]],
                         entry: CacheEntry, diff: Dict[str, Any],
                         emb: Any, view: Any = None, outcome=None) -> Dict[str, Any]:
        """Query-level delta patch (used only when use_vmap=False)."""
        current_by_rid = diff["current"]
        old_assess = entry.output.get("row_assessments", {}) or {}
        changed_rids = sorted(diff["updated"] + diff["inserted"],
                              key=lambda x: int(x))
        missing_rids = sorted(
            (r for r in current_by_rid.keys()
             if r not in old_assess and r not in changed_rids),
            key=lambda x: int(x))
        assess_rids = sorted(set(changed_rids) | set(missing_rids),
                             key=lambda x: int(x))
        changed_rows_all = [current_by_rid[r] for r in assess_rids
                            if r in current_by_rid]
        changed_serial = self._row_serial(task, changed_rows_all)
        out_res, ms = self._probe_rows_complete(
            task, changed_serial, "patch", 256, parse_fn=parse_patch)
        if outcome is not None:
            outcome.tags.setdefault("batch_audit", []).extend(out_res["batch_audit"])
        parsed = out_res["parsed"]
        summary = out_res["summary"]
        required = {str(r) for r in assess_rids}
        if not out_res["ok"] or not required.issubset(set(parsed.keys())):
            return {"ok": False, "gpu_ms": ms,
                    "prompt_tokens": int(out_res["prompt_tokens"]),
                    "completion_tokens": int(out_res["completion_tokens"]),
                    "cached_tokens": int(out_res["cached_tokens"]),
                    "retries": int(out_res["retries"]),
                    "error": "patch_parse_or_schema_error"}
        new_assess: Dict[str, Dict[str, Any]] = {}
        current_rids = [str(int(r["rid"])) for r in rows]
        for rid_s in current_rids:
            if rid_s in required:
                new_assess[rid_s] = parsed[rid_s]
            elif rid_s in old_assess:
                new_assess[rid_s] = copy.deepcopy(old_assess[rid_s])
            else:
                return {"ok": False, "gpu_ms": ms,
                        "prompt_tokens": int(out_res["prompt_tokens"]),
                        "completion_tokens": int(out_res["completion_tokens"]),
                        "cached_tokens": int(out_res["cached_tokens"]),
                        "retries": int(out_res["retries"]),
                        "error": "uncovered_current_row"}
        rows_serial = self._row_serial(task, rows)
        by_rid = {str(r["rid"]): r for r in rows_serial}
        state_eq = True
        for rid_s in list(new_assess.keys()):
            row = by_rid.get(str(rid_s))
            if row is not None:
                lab = str(new_assess[rid_s]["label"])
                flag = bool(_flag(lab, row.get("priority", 1),
                                  row.get("status", "active"),
                                  task.positive_label))
                if rid_s in old_assess:
                    old_lab = str(old_assess[rid_s].get("label", ""))
                    old_flag = bool(old_assess[rid_s].get("flag", False))
                    if (old_lab, old_flag) != (lab, flag):
                        state_eq = False
                else:
                    state_eq = False
                new_assess[rid_s] = {"label": lab, "flag": flag}
        syn = make_synthesis(new_assess, rows_serial, task.allowed_labels,
                             summary or entry.output.get("synthesis", {}).get(
                                 "brief_summary", ""))
        out = canonical_output(new_assess, syn)
        plan = self._plan_for(task)
        new_depth = entry.patch_chain_depth + 1
        new_cum = entry.cum_dirty_rows + len(assess_rids)
        self._store_entry(task, plan, rows, task.query_text, emb, out,
                          depth=new_depth, cum_dirty_rows=new_cum, view=view)
        return {"ok": True, "gpu_ms": ms, "output": out,
                "state_eq": int(state_eq),
                "prompt_tokens": int(out_res["prompt_tokens"]),
                "completion_tokens": int(out_res["completion_tokens"]),
                "cached_tokens": int(out_res["cached_tokens"]),
                "retries": int(out_res["retries"])}

    # ------------------------------------------------------------------
    # Exact-SQL plan caches vs approximate semantic vCache
    # ------------------------------------------------------------------
    def _exact_sql_lookup(self, task: TaskPlan, plan: sqlast.QueryPlan
                          ) -> Optional[CacheEntry]:
        key = self._exact_sql_key(task)
        with self._lock:
            self.stats["exact_sql_lookups"] += 1
            if self.config.kind == "table_flush":
                cur_versions = self.db.table_versions()
                self._entries = [
                    e for e in self._entries
                    if not (e.db_key == task.db_key and any(
                        cur_versions.get(t, 0) != v
                        for t, v in e.table_versions.items()))]
            matches = [e for e in self._entries
                       if e.db_key == task.db_key and e.exact_key == key]
            if not matches:
                self.stats["exact_sql_misses"] += 1
                return None
            entry = sorted(matches, key=lambda e: e.created_seq,
                           reverse=True)[0]
            self.stats["exact_sql_hits"] += 1
            return entry

    def _semantic_lookup(self, emb: Any, db_key: str, task: TaskPlan
                         ) -> Tuple[Optional[CacheEntry], float, int]:
        if emb is None:
            return None, -1.0, self.tau_sem
        tau = self._vcache_tau if self.config.vcache else self.tau_sem
        best: Optional[CacheEntry] = None
        best_sim = -1.0
        with self._lock:
            self.stats["vcache_lookups"] += 1
            for e in self._entries:
                if e.query_emb is None:
                    continue
                if e.db_key != task.db_key:
                    continue
                if e.sql_template != task.sql_template:
                    continue
                sim = float(np.dot(emb, e.query_emb))
                if sim < tau:
                    continue
                if sim > best_sim or (abs(sim - best_sim) < 1e-12 and
                                      best is not None and
                                      e.created_seq > best.created_seq):
                    best = e
                    best_sim = sim
        return best, best_sim, tau

    def _handle_semantic_baseline(self, task: TaskPlan,
                                  rows: Sequence[Dict[str, Any]],
                                  emb: Any, outcome: TaskOutcome,
                                  t0: float,
                                  view: Any = None) -> Tuple[TaskOutcome, float]:
        plan = self._plan_for(task)
        gpu_ms = 0.0
        exact = bool(self.config.exact_sql_key)
        if exact:
            entry = self._exact_sql_lookup(task, plan)
            sim = 1.0
            tau = 1.0
        else:
            entry, sim, tau = self._semantic_lookup(emb, task.db_key, task)
        if entry is not None:
            cross = (int(entry.partition) != int(task.partition) or
                     int(entry.limit) != int(task.limit))
            stale = self._entry_is_stale(entry, task, plan, rows, view)
            with self._lock:
                if cross:
                    self.stats["cross_cohort_false_hits"] += 1
                    if self.config.vcache:
                        self.stats["vcache_cross_cohort_hits"] += 1
                if stale:
                    self.stats["write_stale_hits"] += 1
                    if self.config.vcache:
                        self.stats["vcache_write_stale_hits"] += 1
                if self.config.kind == "table_flush" and stale:
                    raise RuntimeError(
                        "table_flush_cache returned a stale hit; exact-key "
                        "table invalidation invariant violated")
            if self.config.vcache:
                do_audit = False
                with self._lock:
                    self._vcache_lookups += 1
                    if self._vcache_lookups % 20 == 0:
                        do_audit = True
                if not do_audit:
                    with self._lock:
                        self.stats["semantic_hits"] += 1
                        floor = max(0.85, self.tau_sem - 0.01)
                        self._vcache_tau = max(floor, self._vcache_tau - 0.0005)
                    outcome.output = copy.deepcopy(entry.output)
                    outcome.clean_hit = 1
                    outcome.elapsed_ms = self._elapsed_ms(t0, gpu_ms)
                    return outcome, gpu_ms
                ordered = self._order_rows(task, rows, "canonical", view)
                out_res, ms = self._probe_rows_complete(
                    task, self._row_serial(task, ordered), "full", 768)
                outcome.tags.setdefault("batch_audit", []).extend(out_res["batch_audit"])
                gpu_ms += ms
                if not out_res["ok"]:
                    return self._incomplete(outcome, out_res, t0, gpu_ms), gpu_ms
                out = self._output_from_parsed(task, rows, out_res["parsed"],
                                               out_res["summary"])
                with self._lock:
                    self.stats["vcache_audits"] += 1
                    self.stats["full_recomputes"] += 1
                    drifted = (out.get("row_assessments") !=
                               (entry.output.get("row_assessments", {}) or {}))
                    entry.output = copy.deepcopy(out)
                    entry.query_emb = emb
                    entry.created_seq = self._seq + 1
                    self._seq += 1
                    entry.lineage = self._capture_lineage(
                        task, plan, rows, view=view)
                    entry.table_versions = (
                        dict(view.table_versions) if view is not None
                        else self.db.table_versions())
                    if drifted:
                        self._vcache_tau = min(0.995, self._vcache_tau + 0.002)
                outcome.calls_full = 1
                outcome.prompt_tokens = int(out_res["prompt_tokens"])
                outcome.completion_tokens = int(out_res["completion_tokens"])
                outcome.cached_tokens = int(out_res["cached_tokens"])
                outcome.tags["llm_retries"] = int(out_res["retries"])
                outcome.output = out
                outcome.full_recompute = 1
                outcome.elapsed_ms = self._elapsed_ms(t0, gpu_ms)
                return outcome, gpu_ms
            with self._lock:
                self.stats["semantic_hits"] += 1
            outcome.output = copy.deepcopy(entry.output)
            outcome.clean_hit = 1
            outcome.elapsed_ms = self._elapsed_ms(t0, gpu_ms)
            return outcome, gpu_ms
        with self._lock:
            self.stats["semantic_misses"] += 1
        ordered = self._order_rows(task, rows, "canonical", view)
        out_res, ms = self._probe_rows_complete(
            task, self._row_serial(task, ordered), "full", 768)
        outcome.tags.setdefault("batch_audit", []).extend(out_res["batch_audit"])
        gpu_ms += ms
        if not out_res["ok"]:
            return self._incomplete(outcome, out_res, t0, gpu_ms), gpu_ms
        out = self._output_from_parsed(task, rows, out_res["parsed"],
                                       out_res["summary"])
        self._store_entry(
            task, plan, rows, task.query_text, emb, out, depth=0,
            cum_dirty_rows=0,
            exact_key=(self._exact_sql_key(task) if exact else None),
            view=view)
        outcome.calls_full = 1
        outcome.prompt_tokens = int(out_res["prompt_tokens"])
        outcome.completion_tokens = int(out_res["completion_tokens"])
        outcome.cached_tokens = int(out_res["cached_tokens"])
        outcome.tags["llm_retries"] = int(out_res["retries"])
        outcome.output = out
        outcome.full_recompute = 1
        outcome.elapsed_ms = self._elapsed_ms(t0, gpu_ms)
        return outcome, gpu_ms

    def _regex_output(self, task: TaskPlan,
                      rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        from .rubric_regex import predict_theme
        rows_serial = self._row_serial(task, rows)
        assessments: Dict[str, Dict[str, Any]] = {}
        for r in rows_serial:
            theme = predict_theme(task.db_key, r)
            label = resolve_theme_label(theme, task.allowed_labels,
                                        r["priority"])
            if not label:
                themes = themes_from_allowed(task.allowed_labels)
                label = resolve_theme_label(themes[-1] if themes else "",
                                            task.allowed_labels,
                                            r["priority"])
            if not label:
                label = task.allowed_labels[-1]
            assessments[str(r["rid"])] = {
                "label": label,
                "flag": _flag(label, r["priority"], r["status"],
                              task.positive_label)}
        syn = make_synthesis(assessments, rows_serial, task.allowed_labels, "")
        return canonical_output(assessments, syn)

    def _tfidf_output(self, task: TaskPlan,
                      rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        rows_serial = self._row_serial(task, rows)
        themes = themes_from_allowed(task.allowed_labels)
        fallback_theme = themes[-1] if themes else ""
        if self.tfidf_model is None:
            preds = [fallback_theme] * len(rows_serial)
        else:
            try:
                preds = list(self.tfidf_model.predict_many(task.db_key,
                                                           rows_serial))
            except Exception:
                preds = [fallback_theme] * len(rows_serial)
        assessments: Dict[str, Dict[str, Any]] = {}
        for r, pred in zip(rows_serial, preds):
            lab = resolve_theme_label(pred, task.allowed_labels,
                                      r["priority"])
            if not lab:
                lab = resolve_theme_label(fallback_theme, task.allowed_labels,
                                          r["priority"])
            if not lab:
                lab = task.allowed_labels[-1]
            assessments[str(r["rid"])] = {
                "label": lab,
                "flag": _flag(lab, r["priority"], r["status"],
                              task.positive_label)}
        syn = make_synthesis(assessments, rows_serial, task.allowed_labels, "")
        return canonical_output(assessments, syn)
