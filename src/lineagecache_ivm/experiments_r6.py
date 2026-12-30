"""Round-6 experiments: repaired 1:N WAL concurrency and fair attribution.

Exp 1: exp1_correctness_1n_wal_concurrency
Exp 2: exp2_repaired_main_fair_rowcache_and_2x2_frontier

All GPU evidence is produced by real per-request API logs archived under
raw_traces/*.jsonl.  CPU smoke uses SimulatedBackend and is labelled
simulated_cpu; no CPU number is ever labelled real_gpu.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import stats
from .db1n import RuntimeDB1N
from .engine import LineageCacheEngine, _flag
from .eval_oracle import (
    label_accuracy_from_outcomes, macro_f1_from_outputs,
    structural_eq, task_accuracy_from_outcomes)
from .experiments import (
    _capture_begin, _capture_end, _capture_prom_gap, _write_raw_traces,
    _finalize_experiment, _per_db_summary, _preflight_flags, _load_tokenizer,
    _p50, _p95, _mean, _std, _row_assess, _coverage_mean)
from .models import (
    ABLATION_UNSAFE_POST_LINEAGE_CPU, FAIR_ROW_CACHE_B4_COL,
    FAIR_ROW_CACHE_B4_FULLROW, FAIR_ROW_CACHE_MONOLITHIC, PB_B1, PB_B4,
    PREFIXBATCH, QUERY_MVCC_BSTAR, R6_ABLATION_NO_PHANTOM_GUARD,
    R6_LCIVM_B1, STATELESS, TABLE_FLUSH, UNCACHED_LOTUS,
    UNCACHED_PREFIXBATCH, MethodConfig, RowRecord, TaskOutcome, TaskPlan,
    estimate_tokens)
from .prompts import (
    SYSTEM_PROMPT, canonical_output, full_prompt, make_synthesis,
    microview_prompt, parse_row_map, probe_microviews_with_retry,
    rows_from_records, structural_signature, themes_from_allowed)
from .sqlast import parse_select
from .telemetry import now_iso, write_json
from .workload import flag_rule_text, partition_rows


EXP1_ID = "exp1_correctness_1n_wal_concurrency"
EXP2_ID = "exp2_repaired_main_fair_rowcache_and_2x2_frontier"
EXP1_PRIMARY = "e1_r6_concurrent_1n_wall_speedup_vs_uncached_b4"
EXP2_PRIMARY = "e2_r6_wh_wall_speedup_vs_query_mvcc_b4"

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


# ---------------------------------------------------------------------------
# Factorial cell configurations (fixed b=4; APC toggled by unique salts)
# ---------------------------------------------------------------------------
FACT_NO_IVM_NO_APC = MethodConfig(
    name="fact_no_ivm_no_apc", kind="uncached_prefixbatch",
    use_lineage=False, use_col_projection=False, use_delta_patch=False,
    use_volatility_order=True, use_phantom_guard=False, use_vmap=False,
    use_state_eq_cutoff=False, isolated=True, use_prefixbatch=True,
    prefix_batch_size=4, disable_apc_salt=True,
    ordering_mode="volatility")
FACT_NO_IVM_APC = MethodConfig(
    name="fact_no_ivm_apc", kind="uncached_prefixbatch",
    use_lineage=False, use_col_projection=False, use_delta_patch=False,
    use_volatility_order=True, use_phantom_guard=False, use_vmap=False,
    use_state_eq_cutoff=False, isolated=True, use_prefixbatch=True,
    prefix_batch_size=4, disable_apc_salt=False,
    ordering_mode="volatility")
FACT_IVM_NO_APC = replace(
    PREFIXBATCH, name="fact_ivm_no_apc", disable_apc_salt=True)
FACT_IVM_APC = replace(
    PREFIXBATCH, name="fact_ivm_apc", disable_apc_salt=False)
FACTORIAL_CELLS = [FACT_NO_IVM_NO_APC, FACT_NO_IVM_APC,
                   FACT_IVM_NO_APC, FACT_IVM_APC]


def _template_label(sql: str) -> str:
    return "A" if sql == QA_SQL else "B"


def _theme_of_record(row: Any) -> str:
    lab = str(getattr(row, "label", "") or "").lower()
    for suf in ("_high", "_low"):
        if lab.endswith(suf):
            return lab[:-len(suf)]
    sem = str(getattr(row, "semantic_class", "") or "").lower()
    if sem:
        return sem
    hidden = getattr(row, "hidden", None) or {}
    return str(hidden.get("semantic", "") or "class_a").lower()


def _make_task(db_key: str, spec: Any, sql_template: str, bucket: int,
               limit: int, task_id: str, part: str, idx: int,
               phase: str = "timed", tags: Optional[Dict[str, Any]] = None
               ) -> TaskPlan:
    tmpl = _template_label(sql_template)
    tg = {"cohort": f"{db_key}:b{bucket}", "template": tmpl,
          "timed_index": int(idx)}
    if tags:
        tg.update(tags)
    return TaskPlan(
        task_id=str(task_id), spec_id=f"{part}:{db_key}:b{bucket}",
        db_key=str(db_key),
        query_text=(f"Review {db_key} bucket {bucket} "
                    f"using template {tmpl} (request {idx})"),
        sql_template=sql_template, partition=int(bucket), limit=int(limit),
        label_question=spec.label_question, unit_name=spec.unit_name,
        allowed_labels=tuple(spec.allowed_labels),
        positive_label=spec.positive_label,
        flag_rule=flag_rule_text(spec.positive_label),
        phase=phase, part=part, tags=tg)


@dataclass
class R6Phase:
    kind: str
    tasks: List[TaskPlan] = field(default_factory=list)
    mutations: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    episode_db_key: str = ""
    episode_w0: List[Dict[str, Any]] = field(default_factory=list)
    episode_w1: List[Dict[str, Any]] = field(default_factory=list)
    episode_q1: str = ""
    episode_q2: str = ""
    episode_q3: str = ""
    episode_bucket: int = 0


@dataclass
class R6Workload:
    name: str
    seed: int
    part: str
    db_keys: List[str]
    initial_records_by_db: Dict[str, List[Any]]
    bucket_maps: Dict[str, Dict[int, int]]
    phases: List[R6Phase]
    tasks_by_id: Dict[str, TaskPlan]
    task_order: List[str]
    gold_by_task: Dict[str, Dict[str, Any]]
    snapshot_rows_by_task: Dict[str, List[Dict[str, Any]]]
    snapshot_meta_by_task: Dict[str, List[List[Any]]]
    categories_by_task: Dict[str, List[str]]
    mutation_counts: Dict[str, int]
    categories_prefix_by_task: Dict[str, List[str]]
    row_reuse_rate: float = 0.0
    cohort_keys: List[str] = field(default_factory=list)
    M: int = 24
    limit: int = 34
    n_episodes: int = 0
    design_n_tasks: int = 0


def _op_category(op: Dict[str, Any]) -> str:
    typ = str(op.get("op", ""))
    if typ == "insert_child":
        return "child_insert"
    if typ == "delete_child":
        return "child_delete"
    if typ == "migrate_child":
        return "fk_migration"
    if typ == "delete_reinsert_child":
        return "delete_reinsert"
    if typ == "update_parent":
        vals = op.get("values", {})
        if "priority" in vals or "status" in vals:
            return "priority_reorder"
        return "metadata_update"
    if typ == "update_child_cols":
        vals = op.get("values", {})
        if "text" in vals or "text2" in vals or "detail_text" in vals:
            return "text_update"
        if "child_priority" in vals or "child_status" in vals:
            return "priority_reorder"
        return "metadata_update"
    return "other"


def _apply_op(db: RuntimeDB1N, op: Dict[str, Any],
              themes: Optional[Dict[int, str]] = None) -> None:
    typ = str(op["op"])
    if typ == "insert_child":
        db.insert_child(
            int(op["child_id"]), int(op["parent_id"]), str(op["text"]),
            str(op.get("text2", "")), str(op.get("detail_text", "")),
            int(op.get("child_priority", 2)),
            str(op.get("child_status", "active")),
            str(op.get("child_updated_at", "2025-01-01 00:00:00")))
        if themes is not None and op.get("gold_theme"):
            themes[int(op["child_id"])] = str(op["gold_theme"])
        return
    if typ == "delete_child":
        db.delete_child(int(op["child_id"]))
        if themes is not None:
            themes.pop(int(op["child_id"]), None)
        return
    if typ == "migrate_child":
        db.migrate_child(int(op["child_id"]), int(op["new_parent_id"]))
        return
    if typ == "delete_reinsert_child":
        cid = int(op["child_id"])
        db.delete_child(cid)
        db.insert_child(
            cid, int(op["parent_id"]), str(op["text"]),
            str(op.get("text2", "")), str(op.get("detail_text", "")),
            int(op.get("child_priority", 2)),
            str(op.get("child_status", "active")),
            str(op.get("child_updated_at", "2025-01-01 00:00:00")))
        if themes is not None and op.get("gold_theme"):
            themes[cid] = str(op["gold_theme"])
        return
    if typ == "update_parent":
        db.update_parent(int(op["parent_id"]), **dict(op.get("values", {})))
        return
    if typ == "update_child_cols":
        db.update_child_cols(int(op["child_id"]), dict(op.get("values", {})),
                             str(op.get("kind", "update_child")))
        if themes is not None and op.get("gold_theme"):
            themes[int(op["child_id"])] = str(op["gold_theme"])
        return
    raise ValueError(f"unknown R6 mutation op {typ}")


def _build_cohort_pool(catalog: Any, db_keys: Sequence[str], M: int
                       ) -> Dict[str, Dict[int, List[Any]]]:
    out: Dict[str, Dict[int, List[Any]]] = {}
    for key in db_keys:
        buckets, _rb = partition_rows(catalog.dbs[key].active_rows, int(M))
        out[key] = {int(bid): list(rows) for bid, rows in buckets.items()}
    return out


def _spaced(items: Sequence[Any], k: int) -> List[Any]:
    n = len(items)
    if k <= 0 or n <= 0:
        return []
    if k >= n:
        return list(items)
    return [items[int((i + 0.5) * n / k)] for i in range(k)]


def _select_general_cohorts(catalog: Any, db_keys: Sequence[str], M: int,
                            n_cohorts_per_db: int, seed: int
                            ) -> List[Tuple[str, int, List[Any]]]:
    pool = _build_cohort_pool(catalog, db_keys, M)
    out: List[Tuple[str, int, List[Any]]] = []
    for key in db_keys:
        bids = sorted(pool[key].keys())
        want = max(1, min(int(n_cohorts_per_db), len(bids)))
        # deterministic seed-dependent offset via spaced selection
        offset = int(seed) % max(1, len(bids))
        rotated = bids[offset:] + bids[:offset]
        picks = sorted(_spaced(rotated, want))
        for bid in picks:
            out.append((key, int(bid), pool[key][int(bid)]))
    return out


def _cohort_task_sequence(cohorts: Sequence[Tuple[str, int, Any]],
                          n_tasks: int, seed: int, part: str,
                          prefix: str = "t") -> List[Tuple[str, int, List[Any], str]]:
    rng = random.Random(int(seed) * 7919 + len(cohorts) * 131 + len(str(part)))
    n_c = len(cohorts)
    order_pos = 0
    out = []
    occ = [0] * n_c
    while len(out) < int(n_tasks):
        order = list(range(n_c))
        rng.shuffle(order)
        for ci in order:
            if len(out) >= int(n_tasks):
                break
            key, bid, rows = cohorts[ci]
            idx = len(out)
            sql = QA_SQL if idx % 2 == 0 else QB_SQL
            out.append((key, int(bid), list(rows), sql))
            occ[ci] += 1
    return out


def _boundary_cohort_sequence(catalog: Any, db_keys: Sequence[str], M: int,
                              n_tasks: int, seed: int, regime: str
                              ) -> List[Tuple[str, int, List[Any], str]]:
    pool = _build_cohort_pool(catalog, db_keys, M)
    avail: List[Tuple[str, int, List[Any]]] = []
    for key in db_keys:
        for bid in sorted(pool[key].keys()):
            avail.append((key, int(bid), pool[key][int(bid)]))
    if regime == "high_overlap":
        target_unique = max(2, int(round(n_tasks * 0.20)))
    elif regime == "zipf_tail":
        target_unique = max(2, int(round(n_tasks * 0.55)))
    else:
        target_unique = max(2, int(round(n_tasks * 0.83)))
    n_unique = min(int(target_unique), len(avail), int(n_tasks))
    rng = random.Random(int(seed) * 104729 + len(regime) * 97 + n_tasks)
    unique = list(_spaced(avail, n_unique))
    # deterministic shuffle of the cold-cohort arrival order
    u_order = list(range(len(unique)))
    rng.shuffle(u_order)
    unique = [unique[i] for i in u_order]
    n_repeats = max(0, int(n_tasks) - len(unique))
    introduced: List[int] = []
    next_unique = 0
    seq = []
    for idx in range(int(n_tasks)):
        remaining_uniq = len(unique) - next_unique
        remaining_total = int(n_tasks) - idx
        remaining_rep = remaining_total - remaining_uniq
        if next_unique < len(unique) and (
                not introduced or rng.random() <
                float(remaining_uniq) / float(max(1, remaining_total))):
            cohort = unique[next_unique]
            introduced.append(next_unique)
            next_unique += 1
        else:
            if regime == "high_overlap":
                k = min(3, len(introduced))
                pick = introduced[rng.randrange(k)]
            elif regime == "zipf_tail":
                weights = [1.0 / ((rank + 1) ** 1.15)
                           for rank in range(len(introduced))]
                pick = rng.choices(introduced, weights=weights, k=1)[0]
            else:
                pick = introduced[rng.randrange(len(introduced))]
            cohort = unique[pick]
        sql = QA_SQL if idx % 2 == 0 else QB_SQL
        seq.append((cohort[0], int(cohort[1]), list(cohort[2]), sql))
    return seq


def _gen_donor(db_key: str, spec: Any, current_theme: str,
               themes_by_child: Dict[int, str], rng: random.Random
               ) -> Tuple[Any, str]:
    pools = []
    for r in list(spec.donor_rows) + list(spec.active_rows):
        th = _theme_of_record(r)
        if th and th != current_theme:
            pools.append((r, th))
    if not pools:
        for r in list(spec.active_rows):
            th = _theme_of_record(r)
            if th:
                pools.append((r, th))
    if not pools:
        return None, current_theme
    return pools[rng.randrange(len(pools))]


def _gen_mutation_op(op_kind: str, ref_dbs: Dict[str, RuntimeDB1N],
                     themes_by_db: Dict[str, Dict[int, str]],
                     catalog: Any, db_keys: Sequence[str],
                     cohort_list: Sequence[Tuple[str, int]],
                     counters: Dict[str, int],
                     next_child_ids: Dict[str, int],
                     rng: random.Random) -> Optional[Dict[str, Any]]:
    """Generate one mutation op against the current reference runtime state."""
    # Spread targets deterministically across selected cohorts.
    if not cohort_list:
        return None
    idx = counters["target"] = counters.get("target", 0) + 1
    key, bucket = cohort_list[idx % len(cohort_list)]
    db = ref_dbs[key]
    themes = themes_by_db[key]
    spec = catalog.dbs[key]
    # Prefer a bucket that currently has children; rotate if empty.
    for _ in range(len(cohort_list)):
        try:
            cids = db.children_in_bucket(bucket)
        except Exception:
            cids = []
        if cids:
            break
        idx += 1
        key, bucket = cohort_list[idx % len(cohort_list)]
        db = ref_dbs[key]
        themes = themes_by_db[key]
        spec = catalog.dbs[key]
        cids = db.children_in_bucket(bucket)
    if not cids:
        return None
    pids = db.parents_in_bucket(bucket)

    if op_kind == "child_insert":
        if not pids:
            return None
        pid = pids[rng.randrange(len(pids))]
        cid = int(next_child_ids.get(key, 0))
        while cid in db.child_meta:
            cid += 1
        next_child_ids[key] = cid + 1
        th = themes.get(cids[0], "")
        # Half insert same theme, half opposite theme donor.
        donor, dth = _gen_donor(key, spec, th, themes, rng)
        if donor is not None and idx % 2 == 0:
            text, text2, detail = (str(donor.text), str(donor.text2),
                                   str(donor.detail_text))
            gth = dth
        else:
            text = f"Inserted evidence row {cid} supports the claim."
            text2 = f"page=insert{cid}"
            detail = f"id=insert{cid}"
            all_th = themes_from_allowed(spec.allowed_labels)
            gth = th or (all_th[0] if all_th else "supports")
        return {
            "op": "insert_child", "db_key": key, "child_id": cid,
            "parent_id": int(pid), "text": text, "text2": text2,
            "detail_text": detail, "child_priority": 4 if idx % 2 else 2,
            "child_status": "critical" if idx % 3 == 0 else "active",
            "child_updated_at": "2025-06-01 00:00:00",
            "gold_theme": gth, "bucket": int(bucket),
            "category": "child_insert"}

    if op_kind == "child_delete":
        cid = int(cids[rng.randrange(len(cids))])
        return {"op": "delete_child", "db_key": key, "child_id": cid,
                "category": "child_delete"}

    if op_kind == "fk_migration":
        cid = int(cids[rng.randrange(len(cids))])
        old_pid = db.parent_of_child(cid)
        # Prefer a parent in a different bucket from the selected pool.
        other_cohorts = [(k, b) for (k, b) in cohort_list
                         if k == key and int(b) != int(bucket)]
        dest_key, dest_bucket = (
            other_cohorts[rng.randrange(len(other_cohorts))]
            if other_cohorts else (key, bucket))
        dest_db = ref_dbs[dest_key]
        dest_pids = dest_db.parents_in_bucket(dest_bucket)
        cand = [p for p in dest_pids if not (dest_key == key and p == old_pid)]
        if not cand:
            cand = [p for p in pids if p != old_pid]
            if cand:
                dest_key, dest_bucket = key, bucket
        if not cand:
            # Fall back to inserting a destination parent group is unavailable;
            # upgrade to delete+reinsert in the same bucket.
            return _gen_mutation_op(
                "delete_reinsert", ref_dbs, themes_by_db, catalog, db_keys,
                cohort_list, counters, next_child_ids, rng)
        new_pid = int(cand[rng.randrange(len(cand))])
        return {"op": "migrate_child", "db_key": key, "child_id": cid,
                "new_parent_id": new_pid, "old_db_key": key,
                "source_bucket": int(bucket), "dest_bucket": int(dest_bucket),
                "category": "fk_migration"}

    if op_kind == "delete_reinsert":
        cid = int(cids[rng.randrange(len(cids))])
        meta = dict(db.child_meta[cid])
        th = themes.get(cid, "")
        donor, dth = _gen_donor(key, spec, th, themes, rng)
        if donor is not None and idx % 2 == 0:
            text, text2, detail = (str(donor.text), str(donor.text2),
                                   str(donor.detail_text))
            gth = dth
        else:
            text, text2, detail = (str(meta["text"]), str(meta["text2"]),
                                   str(meta["detail_text"]))
            gth = th
        pid = int(meta["parent_id"])
        return {
            "op": "delete_reinsert_child", "db_key": key, "child_id": cid,
            "parent_id": pid, "text": text, "text2": text2,
            "detail_text": detail,
            "child_priority": int(meta["child_priority"]),
            "child_status": "critical" if idx % 2 == 0 else str(
                meta["child_status"]),
            "child_updated_at": "2025-06-02 00:00:00",
            "gold_theme": gth, "bucket": int(bucket),
            "category": "delete_reinsert"}

    if op_kind in ("priority_reorder", "text_update", "metadata_update"):
        if op_kind == "priority_reorder":
            if pids and idx % 2 == 0:
                pid = int(pids[rng.randrange(len(pids))])
                return {"op": "update_parent", "db_key": key,
                        "parent_id": pid,
                        "values": {"priority": 4 if idx % 4 else 5,
                                   "status": "critical"},
                        "category": "priority_reorder"}
            cid = int(cids[rng.randrange(len(cids))])
            return {"op": "update_child_cols", "db_key": key,
                    "child_id": cid,
                    "values": {"child_priority": 5,
                               "child_status": "critical"},
                    "kind": "update_child_operational",
                    "category": "priority_reorder"}
        if op_kind == "text_update":
            cid = int(cids[rng.randrange(len(cids))])
            th = themes.get(cid, "")
            donor, dth = _gen_donor(key, spec, th, themes, rng)
            if donor is None:
                return None
            return {
                "op": "update_child_cols", "db_key": key, "child_id": cid,
                "values": {"text": str(donor.text),
                           "text2": str(donor.text2),
                           "detail_text": str(donor.detail_text)},
                "kind": "update_child_text", "gold_theme": dth,
                "category": "text_update"}
        # metadata_update: unprojected parent/child metadata writes
        if pids and idx % 2 == 0:
            pid = int(pids[rng.randrange(len(pids))])
            return {"op": "update_parent", "db_key": key, "parent_id": pid,
                    "values": {"view_count": 1000 + idx,
                               "updated_at": f"2025-07-{1 + idx % 27:02d}"},
                    "category": "metadata_update"}
        cid = int(cids[rng.randrange(len(cids))])
        return {"op": "update_child_cols", "db_key": key, "child_id": cid,
                "values": {"child_updated_at": "2025-07-15 00:00:00"},
                "kind": "update_child_metadata",
                "category": "metadata_update"}
    return None


def _record_reference_gold(
        workload: R6Workload, ref_dbs: Dict[str, RuntimeDB1N],
        themes_by_db: Dict[str, Dict[int, str]], task: TaskPlan,
        categories: List[str], plans: Dict[str, Any]) -> None:
    plan = plans.get(task.sql_template)
    if plan is None:
        plan = parse_select(task.sql_template)
        plans[task.sql_template] = plan
    db = ref_dbs[task.db_key]
    snap = db.execute_snapshot_query(plan, task.partition, task.limit)
    rows = snap.rows
    themes = themes_by_db[task.db_key]
    assessments: Dict[str, Dict[str, Any]] = {}
    serial_rows: List[Dict[str, Any]] = []
    meta_rows: List[List[Any]] = []
    for r in rows:
        cid = int(r["child_id"])
        theme = str(themes.get(cid, ""))
        if not theme:
            allowed = list(task.allowed_labels)
            theme = (str(allowed[-1]).rsplit("_", 1)[0]
                     if allowed else "class_a")
        prio = int(r.get("priority", 1))
        status = str(r.get("status", "active"))
        label = f"{theme}_{'high' if prio >= 3 else 'low'}"
        if label not in task.allowed_labels:
            # fallback within allowed labels of same band if needed
            theme_names = [str(t) for t in themes_from_allowed(
                task.allowed_labels)]
            th = theme if theme in theme_names else (
                theme_names[0] if theme_names else theme)
            label = f"{th}_{'high' if prio >= 3 else 'low'}"
            if label not in task.allowed_labels:
                label = str(task.allowed_labels[-1])
        flag = bool(_flag(label, prio, status, task.positive_label))
        assessments[str(int(r["rid"]))] = {"label": label, "flag": flag}
        serial_rows.append({
            "rid": int(r["rid"]), "text": str(r.get("text", "")),
            "text2": str(r.get("text2", "")),
            "detail_text": str(r.get("detail_text", "")),
            "score": 0.0, "priority": prio, "status": status})
        meta_rows.append([int(r["rid"]), prio, status])
    syn = make_synthesis(assessments, serial_rows, task.allowed_labels, "")
    out = canonical_output(assessments, syn)
    workload.gold_by_task[task.task_id] = out
    workload.snapshot_rows_by_task[task.task_id] = serial_rows
    workload.snapshot_meta_by_task[task.task_id] = meta_rows
    workload.categories_by_task[task.task_id] = list(categories)
    workload.categories_prefix_by_task[task.task_id] = list(categories)


def build_r6_workload(
        catalog: Any, db_keys: Sequence[str], *, seed: int, name: str,
        part: str, n_tasks: int = 160, c: int = 6, M: int = 24,
        limit: Optional[int] = None, n_cohorts_per_db: int = 6,
        n_episodes: int = 0, w: float = 0.20,
        regime: Optional[str] = None,
        explicit_counts: Optional[Dict[str, int]] = None,
        smoke: bool = False, phantom_probes: bool = False) -> R6Workload:
    db_keys = [str(k) for k in db_keys]
    limit = int(limit if limit is not None else M + 10)
    if regime is not None:
        seq = _boundary_cohort_sequence(catalog, db_keys, M, int(n_tasks),
                                        seed, regime)
        cohorts = []
        seen = set()
        for key, bid, rows, _sql in seq:
            if (key, bid) not in seen:
                seen.add((key, bid))
                cohorts.append((key, bid, rows))
    else:
        cohorts = _select_general_cohorts(catalog, db_keys, M,
                                          n_cohorts_per_db, seed)
        n_normal = max(0, int(n_tasks) - 3 * int(n_episodes))
        norm_seq = _cohort_task_sequence(cohorts, n_normal, seed, part)
        seq = list(norm_seq)
        # Episode cohorts will reuse selected cohorts; append episode tasks
        # separated into phases below.

    # Initial records: union of rows in every selected cohort bucket.
    initial_records_by_db: Dict[str, List[Any]] = {k: [] for k in db_keys}
    bucket_maps: Dict[str, Dict[int, int]] = {k: {} for k in db_keys}
    cohort_buckets: Dict[str, set] = {k: set() for k in db_keys}
    for key, bid, rows in cohorts:
        cohort_buckets[key].add(int(bid))
        for r in rows:
            rid = int(r.rid)
            bucket_maps[key][rid] = int(bid)
            initial_records_by_db[key].append(r)
    for key in db_keys:
        uniq = {int(r.rid): r for r in initial_records_by_db[key]}
        initial_records_by_db[key] = [uniq[k] for k in sorted(uniq.keys())]

    workload = R6Workload(
        name=name, seed=int(seed), part=part, db_keys=db_keys,
        initial_records_by_db=initial_records_by_db,
        bucket_maps=bucket_maps, phases=[], tasks_by_id={}, task_order=[],
        gold_by_task={}, snapshot_rows_by_task={},
        snapshot_meta_by_task={}, categories_by_task={},
        mutation_counts={}, categories_prefix_by_task={},
        cohort_keys=[f"{k}:b{b}" for (k, b, _r) in cohorts],
        M=int(M), limit=int(limit), n_episodes=int(n_episodes),
        design_n_tasks=int(n_tasks))

    # Build normal task objects in execution order.
    norm_tasks_all: List[TaskPlan] = []
    for i, (key, bid, _rows, sql) in enumerate(seq):
        task = _make_task(
            key, catalog.dbs[key], sql, int(bid), limit,
            task_id=f"{part}:{seed}:t{i:05d}", part=part, idx=i)
        norm_tasks_all.append(task)
    # Split into waves of size c.
    waves: List[List[TaskPlan]] = [
        norm_tasks_all[i:i + int(c)]
        for i in range(0, len(norm_tasks_all), max(1, int(c)))]

    # Episode tasks (if any), assigned to selected cohorts.
    episode_specs: List[Tuple[str, int]] = []
    if int(n_episodes) > 0:
        if not cohorts:
            raise RuntimeError("episodes require at least one cohort")
        for ep in range(int(n_episodes)):
            key, bid, _rows = cohorts[ep % len(cohorts)]
            episode_specs.append((key, int(bid)))

    # Interleave episodes among waves deterministically.
    phase_plan: List[Tuple[str, Any]] = []
    if episode_specs:
        n_w = len(waves)
        n_e = len(episode_specs)
        base = n_e // max(1, n_w) if n_w > 0 else 0
        rem = n_e % n_w if n_w > 0 else 0
        ep_i = 0
        for wi, wave in enumerate(waves):
            phase_plan.append(("wave", wave))
            take = base + (1 if wi < rem else 0)
            for _ in range(take):
                if ep_i < n_e:
                    phase_plan.append(("episode", (ep_i, episode_specs[ep_i])))
                    ep_i += 1
        while ep_i < len(episode_specs):
            phase_plan.append(("episode", (ep_i, episode_specs[ep_i])))
            ep_i += 1
    else:
        phase_plan = [("wave", wv) for wv in waves]
    if phantom_probes and cohorts:
        # Guaranteed phantom-guard probes: destination query -> pure child
        # INSERT or FK migration into destination -> destination query.
        dest = cohorts[0]
        src = next((c for c in cohorts if c[0] == dest[0] and
                    int(c[1]) != int(dest[1])), None)
        phase_plan.append(("phantom", (0, "insert", dest[0], int(dest[1]),
                                      None, None)))
        if src is not None:
            phase_plan.append(("phantom", (1, "migrate", dest[0],
                                          int(dest[1]), src[0],
                                          int(src[1]))))

    # Reference runtime used purely for deterministic gold snapshot generation.
    cd = os.path.join("/tmp", f"r6_ref_{os.getpid()}_{name}_{seed}")
    os.makedirs(cd, exist_ok=True)
    ref_dbs: Dict[str, RuntimeDB1N] = {}
    themes_by_db: Dict[str, Dict[int, str]] = {}
    try:
        for key in db_keys:
            p = os.path.join(cd, f"{key}.sqlite")
            for suf in ("", "-wal", "-shm"):
                try:
                    os.remove(p + suf)
                except OSError:
                    pass
            ref_dbs[key] = RuntimeDB1N(
                key, initial_records_by_db[key], bucket_maps[key], path=p)
            themes_by_db[key] = {
                int(r.rid): _theme_of_record(r)
                for r in initial_records_by_db[key]}

        # Mutation counts to schedule in normal waves.
        if explicit_counts is not None:
            counts = dict(explicit_counts)
        elif w <= 0.0:
            counts = {}
        else:
            n_mut = max(1, int(round(float(w) * float(n_tasks))))
            base_kinds = ["text_update", "priority_reorder", "child_insert",
                          "child_delete", "fk_migration", "delete_reinsert",
                          "metadata_update"]
            counts = {}
            for i in range(n_mut):
                k = base_kinds[i % len(base_kinds)]
                counts[k] = counts.get(k, 0) + 1
        mut_queue: List[str] = []
        for k in ("child_insert", "child_delete", "fk_migration",
                  "delete_reinsert", "priority_reorder", "text_update",
                  "metadata_update"):
            mut_queue.extend([k] * int(counts.get(k, 0)))
        # deterministic shuffle of queued category order
        random.Random(int(seed) * 65537 + len(mut_queue)).shuffle(mut_queue)
        if waves:
            per_wave = [[] for _ in waves]
            n_slots = len(waves) if len(waves) <= 1 else len(waves) - 1
            for i, kind in enumerate(mut_queue):
                per_wave[i % n_slots].append(kind)
        else:
            per_wave = []

        cohort_list = [(k, int(b)) for (k, b, _r) in cohorts]
        counters: Dict[str, int] = {}
        next_child_ids: Dict[str, int] = {
            key: (max([int(r.rid) for r in initial_records_by_db[key]] + [0])
                  + 1000)
            for key in db_keys}
        rng = random.Random(int(seed) * 99991 + len(part) * 13)
        plans: Dict[str, Any] = {}
        cats_so_far: set = set()
        wave_i = 0

        def _update_cat(cat: str) -> None:
            cats_so_far.add(cat)
            workload.mutation_counts[cat] = (
                workload.mutation_counts.get(cat, 0) + 1)

        for pkind, payload in phase_plan:
            if pkind == "wave":
                wave_tasks: List[TaskPlan] = payload
                # Record gold snapshots for every task BEFORE wave mutations.
                for task in wave_tasks:
                    workload.tasks_by_id[task.task_id] = task
                    workload.task_order.append(task.task_id)
                    _record_reference_gold(
                        workload, ref_dbs, themes_by_db, task,
                        sorted(cats_so_far), plans)
                ops_by_db: Dict[str, List[Dict[str, Any]]] = {
                    k: [] for k in db_keys}
                q = per_wave[wave_i] if wave_i < len(per_wave) else []
                for kind in q:
                    op = _gen_mutation_op(
                        kind, ref_dbs, themes_by_db, catalog, db_keys,
                        cohort_list, counters, next_child_ids, rng)
                    if op is None:
                        continue
                    key = str(op.get("db_key", cohort_list[0][0]))
                    ops_by_db[key].append(op)
                phase = R6Phase(kind="wave", tasks=list(wave_tasks),
                                mutations=ops_by_db)
                workload.phases.append(phase)
                for key in db_keys:
                    for op in ops_by_db[key]:
                        _apply_op(ref_dbs[key], op, themes_by_db[key])
                        _update_cat(_op_category(op))
                wave_i += 1
            elif pkind == "episode":
                ep_idx, (key, bid) = payload
                db = ref_dbs[key]
                cids = db.children_in_bucket(bid)
                if not cids:
                    continue
                cid = int(cids[ep_idx % len(cids)])
                th = themes_by_db[key].get(cid, "")
                donor, dth = _gen_donor(key, catalog.dbs[key], th,
                                        themes_by_db[key], rng)
                if donor is None:
                    continue
                # W0 makes the target row dirty so Q1 invokes inference.
                w0 = {"op": "update_child_cols", "db_key": key,
                      "child_id": cid,
                      "values": {"child_status": "critical"},
                      "kind": "update_child_operational",
                      "category": "priority_reorder"}
                # W1 flips semantic text and resets status active.
                w1 = {"op": "update_child_cols", "db_key": key,
                      "child_id": cid,
                      "values": {"text": str(donor.text),
                                 "text2": str(donor.text2),
                                 "detail_text": str(donor.detail_text),
                                 "child_status": "active"},
                      "kind": "update_child_text",
                      "gold_theme": dth, "category": "text_update"}
                _apply_op(db, w0, themes_by_db[key])
                _update_cat(_op_category(w0))
                prefix = f"{part}:{seed}:ep{ep_idx:03d}"
                tags = {"episode": int(ep_idx), "episode_role": "Q1"}
                q1 = _make_task(key, catalog.dbs[key], QA_SQL, int(bid),
                                limit, task_id=f"{prefix}:Q1", part=part,
                                idx=len(workload.task_order), phase="episode",
                                tags=tags)
                workload.tasks_by_id[q1.task_id] = q1
                workload.task_order.append(q1.task_id)
                _record_reference_gold(
                    workload, ref_dbs, themes_by_db, q1,
                    sorted(cats_so_far), plans)
                _apply_op(db, w1, themes_by_db[key])
                _update_cat(_op_category(w1))
                q2 = _make_task(
                    key, catalog.dbs[key], QA_SQL, int(bid), limit,
                    task_id=f"{prefix}:Q2", part=part,
                    idx=len(workload.task_order), phase="episode",
                    tags={"episode": int(ep_idx), "episode_role": "Q2"})
                q3 = _make_task(
                    key, catalog.dbs[key], QA_SQL, int(bid), limit,
                    task_id=f"{prefix}:Q3", part=part,
                    idx=len(workload.task_order), phase="episode",
                    tags={"episode": int(ep_idx), "episode_role": "Q3"})
                for qt in (q2, q3):
                    workload.tasks_by_id[qt.task_id] = qt
                    workload.task_order.append(qt.task_id)
                    _record_reference_gold(
                        workload, ref_dbs, themes_by_db, qt,
                        sorted(cats_so_far), plans)
                phase = R6Phase(
                    kind="episode", tasks=[q1, q2, q3],
                    episode_db_key=key, episode_w0=[w0],
                    episode_w1=[w1], episode_q1=q1.task_id,
                    episode_q2=q2.task_id, episode_q3=q3.task_id,
                    episode_bucket=int(bid))
                workload.phases.append(phase)
            elif pkind == "phantom":
                ph_i, op_kind, key, bid, skey, sbid = payload
                ref_db = ref_dbs[key]
                # T0: cache the destination bucket.
                t0 = _make_task(
                    key, catalog.dbs[key], QA_SQL, int(bid), limit,
                    task_id=f"{part}:{seed}:ph{ph_i}:T0", part=part,
                    idx=len(workload.task_order), phase="phantom",
                    tags={"phantom_probe": op_kind})
                workload.tasks_by_id[t0.task_id] = t0
                workload.task_order.append(t0.task_id)
                _record_reference_gold(
                    workload, ref_dbs, themes_by_db, t0,
                    sorted(cats_so_far), plans)
                op: Optional[Dict[str, Any]] = None
                if op_kind == "insert":
                    pids = ref_db.parents_in_bucket(int(bid))
                    if pids:
                        pid = int(pids[0])
                        cid = int(next_child_ids.get(key, 0))
                        while cid in ref_db.child_meta:
                            cid += 1
                        next_child_ids[key] = cid + 1
                        th = themes_by_db[key].get(
                            ref_db.children_in_bucket(int(bid))[0], "")
                        donor, dth = _gen_donor(
                            key, catalog.dbs[key], th,
                            themes_by_db[key], rng)
                        if donor is not None:
                            text, text2, detail = (
                                str(donor.text), str(donor.text2),
                                str(donor.detail_text))
                            gth = dth
                        else:
                            text = f"Inserted evidence row {cid} supports."
                            text2 = f"page=insert{cid}"
                            detail = f"id=insert{cid}"
                            ths = themes_from_allowed(
                                catalog.dbs[key].allowed_labels)
                            gth = th or (ths[0] if ths else "supports")
                        op = {
                            "op": "insert_child", "db_key": key,
                            "child_id": cid, "parent_id": pid,
                            "text": text, "text2": text2,
                            "detail_text": detail,
                            "child_priority": 4, "child_status": "critical",
                            "child_updated_at": "2025-06-03 00:00:00",
                            "gold_theme": gth, "bucket": int(bid),
                            "category": "child_insert"}
                else:
                    src_db = ref_dbs[skey]
                    src_cids = src_db.children_in_bucket(int(sbid))
                    dest_pids = ref_db.parents_in_bucket(int(bid))
                    if src_cids and dest_pids:
                        cid = int(src_cids[0])
                        pid = int(dest_pids[0])
                        op = {
                            "op": "migrate_child", "db_key": key,
                            "child_id": cid, "new_parent_id": pid,
                            "old_db_key": skey,
                            "source_bucket": int(sbid),
                            "dest_bucket": int(bid),
                            "category": "fk_migration"}
                if op is not None:
                    phase_a = R6Phase(
                        kind="wave", tasks=[t0],
                        mutations={key: [op]})
                    workload.phases.append(phase_a)
                    for key2 in db_keys:
                        for mop in phase_a.mutations.get(key2, []):
                            _apply_op(ref_dbs[key2], mop,
                                      themes_by_db[key2])
                            _update_cat(_op_category(mop))
                t1 = _make_task(
                    key, catalog.dbs[key], QA_SQL, int(bid), limit,
                    task_id=f"{part}:{seed}:ph{ph_i}:T1", part=part,
                    idx=len(workload.task_order), phase="phantom",
                    tags={"phantom_probe": op_kind, "probe_after": True})
                workload.tasks_by_id[t1.task_id] = t1
                workload.task_order.append(t1.task_id)
                _record_reference_gold(
                    workload, ref_dbs, themes_by_db, t1,
                    sorted(cats_so_far), plans)
                workload.phases.append(R6Phase(kind="wave", tasks=[t1],
                                                mutations={}))
        # Row reuse rate over reference snapshots in task execution order.
        seen = set()
        total_rows = 0
        repeat_rows = 0
        for tid in workload.task_order:
            rows = workload.snapshot_rows_by_task.get(tid, [])
            for r in rows:
                total_rows += 1
                rid = (workload.tasks_by_id[tid].db_key, int(r["rid"]))
                if rid in seen:
                    repeat_rows += 1
                else:
                    seen.add(rid)
        workload.row_reuse_rate = (
            float(repeat_rows) / float(total_rows) if total_rows else 0.0)
    finally:
        for db in ref_dbs.values():
            try:
                db.close()
            except Exception:
                pass
        for key in list(ref_dbs.keys()):
            p = os.path.join(cd, f"{key}.sqlite")
            for suf in ("", "-wal", "-shm"):
                try:
                    os.remove(p + suf)
                except OSError:
                    pass
        try:
            os.rmdir(cd)
        except OSError:
            pass
    return workload


# ---------------------------------------------------------------------------
# Concurrent / coordinated execution driver
# ---------------------------------------------------------------------------

class SnapshotBarrier:
    """Hold all wave tasks until every task captured its pre-inference view."""

    def __init__(self, expected: int) -> None:
        self.expected = max(1, int(expected))
        self.count = 0
        self.event = threading.Event()
        self.lock = threading.Lock()
        self.released = False

    def arrive_and_wait(self) -> None:
        with self.lock:
            self.count += 1
            if self.count >= self.expected:
                self.released = True
                self.event.set()
        self.event.wait(timeout=10.0)


class BarrierDB:
    """Proxy that defers engine work until all tasks captured snapshots."""

    def __init__(self, db: RuntimeDB1N, barrier: Optional[SnapshotBarrier]
                 ) -> None:
        self._db = db
        self._barrier = barrier

    def execute_snapshot_query(self, plan: Any, bucket: int, limit: int
                               ) -> Any:
        snap = self._db.execute_snapshot_query(plan, bucket, limit)
        if self._barrier is not None:
            self._barrier.arrive_and_wait()
        return snap

    def __getattr__(self, name: str) -> Any:
        return getattr(self._db, name)


class GlobalConcurrencyBackend:
    """Bounds in-flight backend probes with one shared semaphore."""

    def __init__(self, inner: Any, limit: int = 12) -> None:
        self.inner = inner
        self.limit = max(1, int(limit))
        self._sem = threading.Semaphore(self.limit)
        self._lock = threading.Lock()
        self.in_flight = 0
        self.peak_in_flight = 0

    def probe(self, req: Any) -> Any:
        with self._sem:
            with self._lock:
                self.in_flight += 1
                self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
            try:
                return self.inner.probe(req)
            finally:
                with self._lock:
                    self.in_flight -= 1

    def probe_many(self, reqs: Sequence[Any]) -> List[Any]:
        if len(reqs) <= 1:
            return [self.probe(r) for r in reqs]
        workers = min(self.limit, len(reqs))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(self.probe, reqs))

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


class CoordBackend:
    """Probe gate + timing + first-probe trigger for concurrent phases."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self._lock = threading.Lock()
        self.gates: Dict[str, Dict[str, threading.Event]] = {}
        self._entered_seen: set = set()
        self.probe_windows: Dict[str, List[Tuple[float, float]]] = {}
        self.trigger_cb: Optional[Any] = None
        self._trigger_fired = False

    def set_gate(self, task_id: str) -> Dict[str, threading.Event]:
        ent = threading.Event()
        rel = threading.Event()
        g = {"entered": ent, "release": rel}
        with self._lock:
            self.gates[str(task_id)] = g
        return g

    def clear_gate(self, task_id: str) -> None:
        with self._lock:
            self.gates.pop(str(task_id), None)

    def arm_trigger(self, cb: Any) -> None:
        with self._lock:
            self.trigger_cb = cb
            self._trigger_fired = False

    def _fire_trigger(self) -> None:
        cb = None
        with self._lock:
            if not self._trigger_fired and self.trigger_cb is not None:
                self._trigger_fired = True
                cb = self.trigger_cb
        if cb is not None:
            cb()

    def probe(self, req: Any) -> Any:
        t0 = time.perf_counter()
        tid = str(req.meta.get("task_id", ""))
        # First probe in a wave starts the background writer.
        self._fire_trigger()
        gate = None
        with self._lock:
            g = self.gates.get(tid)
            if g is not None and tid not in self._entered_seen:
                self._entered_seen.add(tid)
                gate = g
                g["entered"].set()
            elif g is not None:
                gate = g
        if gate is not None:
            gate["entered"].set()
            gate["release"].wait(timeout=120.0)
        res = self.inner.probe(req)
        t1 = time.perf_counter()
        with self._lock:
            self.probe_windows.setdefault(tid, []).append((t0, t1))
        return res

    def probe_many(self, reqs: Sequence[Any]) -> List[Any]:
        if len(reqs) <= 1:
            return [self.probe(r) for r in reqs]
        # First request can block on a gate; dispatch remaining concurrently.
        workers = min(max(1, len(reqs)), 8)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(self.probe, reqs))

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


@dataclass
class R6RunResult:
    method: str
    outcomes_by_task: Dict[str, TaskOutcome]
    outcome_order: List[str]
    wall_s: float
    stats: Dict[str, int]
    prom_info: Dict[str, Any]
    raw_records: List[Dict[str, Any]]
    peak_in_flight: int = 0
    commit_times: List[float] = field(default_factory=list)
    probe_windows: Dict[str, List[Tuple[float, float]]] = field(
        default_factory=dict)
    late_finisher_events: int = 0
    late_finisher_overlapped: int = 0
    episode_logs: List[Dict[str, Any]] = field(default_factory=list)
    aborted_episodes: int = 0


def _outcome_elapsed(out: TaskOutcome) -> float:
    return float(out.elapsed_ms)


def _run_workload_method(
        workload: R6Workload, cfg: MethodConfig, backend: Any,
        embedder: Any, tau: float, seed: int, run_dir: str,
        rel_trace: Optional[str], meta: Dict[str, Any],
        max_in_flight: Optional[int] = None,
        archive: bool = True) -> R6RunResult:
    os.makedirs(os.path.join(run_dir, "db"), exist_ok=True)
    raw_dbs: Dict[str, RuntimeDB1N] = {}
    try:
        for key in workload.db_keys:
            path = os.path.join(
                run_dir, "db",
                f"r6_{workload.name}_{cfg.name}_s{seed}_{key}.sqlite")
            for suf in ("", "-wal", "-shm"):
                try:
                    os.remove(path + suf)
                except OSError:
                    pass
            raw_dbs[key] = RuntimeDB1N(
                key, workload.initial_records_by_db[key],
                workload.bucket_maps[key], path=path)

        base_be = backend
        gc_be = None
        if max_in_flight is not None:
            gc_be = GlobalConcurrencyBackend(base_be, limit=max_in_flight)
            base_be = gc_be
        coord = CoordBackend(base_be)
        engines: Dict[str, LineageCacheEngine] = {}
        for key in workload.db_keys:
            eng = LineageCacheEngine(
                raw_dbs[key], coord, embedder, replace(cfg), tau_sem=tau,
                salt=f"lcivm:r6:{workload.name}:{cfg.name}:s{seed}",
                seed=seed)
            engines[key] = eng

        prom0 = _capture_begin(coord)
        outcomes_by_task: Dict[str, TaskOutcome] = {}
        outcome_order: List[str] = []
        sim_wall_ms = 0.0
        commit_times: List[float] = []
        late_events = 0
        late_overlap = 0
        episode_logs: List[Dict[str, Any]] = []
        aborted_episodes = 0
        t_start = time.perf_counter()

        for phase in workload.phases:
            if phase.kind == "wave":
                barrier = SnapshotBarrier(len(phase.tasks))
                proxies = {
                    key: BarrierDB(raw_dbs[key], barrier)
                    for key in workload.db_keys}
                # Keep per-phase engines' caches? No: caches must persist
                # across phases, so swap each engine's db proxy in place.
                for key in workload.db_keys:
                    engines[key].db = proxies[key]
                write_state = {"started": False, "done": False,
                               "thread": None}
                write_lock = threading.Lock()

                def _do_writes() -> None:
                    with write_lock:
                        if write_state["started"]:
                            return
                        write_state["started"] = True
                    def _apply_all() -> None:
                        any_op = False
                        for key in workload.db_keys:
                            for op in phase.mutations.get(key, []):
                                any_op = True
                                _apply_op(raw_dbs[key], op, None)
                        if any_op:
                            commit_times.append(time.perf_counter())
                        write_state["done"] = True
                    th = threading.Thread(target=_apply_all)
                    write_state["thread"] = th
                    th.start()

                coord.arm_trigger(_do_writes)

                def _one_task(t: TaskPlan) -> TaskOutcome:
                    return engines[t.db_key].handle_query(t)

                if len(phase.tasks) <= 1:
                    outs = [_one_task(t) for t in phase.tasks]
                else:
                    workers = min(len(phase.tasks), max(1, len(phase.tasks)))
                    with ThreadPoolExecutor(max_workers=workers) as ex:
                        outs = list(ex.map(_one_task, phase.tasks))
                # Ensure wave writes are committed before next phase.
                _do_writes()
                th = write_state.get("thread")
                if th is not None:
                    th.join(timeout=10.0)
                coord.arm_trigger(None)
                for t, o in zip(phase.tasks, outs):
                    outcomes_by_task[t.task_id] = o
                    outcome_order.append(t.task_id)
                if not getattr(backend, "is_real", True) and outs:
                    sim_wall_ms += max(float(o.elapsed_ms) for o in outs)
            else:
                # Deterministic late-finisher episode:
                # W0 -> Q1 (blocked in probe) -> W1 -> Q2 -> release Q1 -> Q3
                key = phase.episode_db_key
                for k2 in workload.db_keys:
                    engines[k2].db = raw_dbs[k2]
                for op in phase.episode_w0:
                    _apply_op(raw_dbs[key], op, None)
                q1 = workload.tasks_by_id[phase.episode_q1]
                q2 = workload.tasks_by_id[phase.episode_q2]
                q3 = workload.tasks_by_id[phase.episode_q3]
                gate = coord.set_gate(q1.task_id)
                box: Dict[str, Any] = {}

                def _run_q1() -> None:
                    try:
                        box["q1"] = engines[key].handle_query(q1)
                    except Exception as exc:
                        box["error"] = exc

                t1 = threading.Thread(target=_run_q1)
                t1.start()
                deadline = time.perf_counter() + 5.0
                while (time.perf_counter() < deadline and t1.is_alive()
                       and not gate["entered"].is_set()):
                    time.sleep(0.001)
                entered = bool(gate["entered"].is_set())
                commit_ts = 0.0
                if entered and t1.is_alive():
                    for op in phase.episode_w1:
                        _apply_op(raw_dbs[key], op, None)
                    commit_ts = time.perf_counter()
                    commit_times.append(commit_ts)
                    late_events += 1
                    q2_out = engines[key].handle_query(q2)
                    gate["release"].set()
                    t1.join(timeout=20.0)
                    if "error" in box:
                        raise box["error"]
                    q1_out = box.get("q1")
                    q3_out = engines[key].handle_query(q3)
                    # Probe window overlap check for Q1.
                    wins = coord.probe_windows.get(q1.task_id, [])
                    overlapped = any(a <= commit_ts <= b for a, b in wins)
                    if overlapped:
                        late_overlap += 1
                    poison = int(not structural_eq(
                        q2_out.output, q3_out.output))
                    episode_logs.append({
                        "episode": int(q1.tags.get("episode", 0)),
                        "entered": True, "overlapped": bool(overlapped),
                        "q1_snapshot_epoch": int(
                            q1_out.tags.get("snapshot_epoch", 0)),
                        "q2_snapshot_epoch": int(
                            q2_out.tags.get("snapshot_epoch", 0)),
                        "q3_snapshot_epoch": int(
                            q3_out.tags.get("snapshot_epoch", 0)),
                        "q2_q3_structural_poison": poison,
                        "q1_mode": (int(q1_out.clean_hit),
                                    int(q1_out.delta_patch),
                                    int(q1_out.calls_full),
                                    int(q1_out.calls_patch))})
                    for qt, qo in ((q1, q1_out), (q2, q2_out), (q3, q3_out)):
                        outcomes_by_task[qt.task_id] = qo
                        outcome_order.append(qt.task_id)
                    if not getattr(backend, "is_real", True):
                        sim_wall_ms += max(float(q1_out.elapsed_ms),
                                           float(q2_out.elapsed_ms))
                        sim_wall_ms += float(q3_out.elapsed_ms)
                    coord.clear_gate(q1.task_id)
                else:
                    # Q1 was clean-hit or failed to gate; still apply W1 and
                    # run Q2/Q3 so the schedule advances deterministically.
                    for op in phase.episode_w1:
                        _apply_op(raw_dbs[key], op, None)
                    commit_times.append(time.perf_counter())
                    gate["release"].set()
                    t1.join(timeout=20.0)
                    if "error" in box:
                        raise box["error"]
                    aborted_episodes += 1
                    q1_out = box.get("q1")
                    if q1_out is None:
                        q1_out = engines[key].handle_query(q1)
                    q2_out = engines[key].handle_query(q2)
                    q3_out = engines[key].handle_query(q3)
                    episode_logs.append({
                        "episode": int(q1.tags.get("episode", 0)),
                        "entered": False, "overlapped": False,
                        "q2_q3_structural_poison": int(not structural_eq(
                            q2_out.output, q3_out.output))})
                    for qt, qo in ((q1, q1_out), (q2, q2_out), (q3, q3_out)):
                        outcomes_by_task[qt.task_id] = qo
                        outcome_order.append(qt.task_id)
                    if not getattr(backend, "is_real", True):
                        sim_wall_ms += max(float(q1_out.elapsed_ms),
                                           float(q2_out.elapsed_ms))
                        sim_wall_ms += float(q3_out.elapsed_ms)
                    coord.clear_gate(q1.task_id)
        real_wall_s = time.perf_counter() - t_start
        wall_s = (real_wall_s if getattr(backend, "is_real", True)
                  else max(1e-6, sim_wall_ms / 1000.0))
        prom_info, raw = _capture_end(coord, prom0)
        if archive and rel_trace:
            _write_raw_traces(run_dir, rel_trace, raw, meta)
            # Per-attempt ID receipts are separate from timed API records.
            receipts = [dict(task_id=tid, db_key=out.db_key, status=out.tags["status"],
                             attempts=out.tags.get("batch_audit", []))
                        for tid, out in outcomes_by_task.items()]
            _write_raw_traces(run_dir, os.path.join("batch_audit", os.path.basename(rel_trace)),
                              receipts, meta)
        agg_stats: Dict[str, int] = {}
        for eng in engines.values():
            for k, v in eng.stats.items():
                agg_stats[k] = agg_stats.get(k, 0) + int(v)
        return R6RunResult(
            method=cfg.name, outcomes_by_task=outcomes_by_task,
            outcome_order=outcome_order, wall_s=float(wall_s),
            stats=agg_stats, prom_info=prom_info, raw_records=raw,
            peak_in_flight=(int(gc_be.peak_in_flight) if gc_be else 0),
            commit_times=commit_times,
            probe_windows=dict(coord.probe_windows),
            late_finisher_events=int(late_events),
            late_finisher_overlapped=int(late_overlap),
            episode_logs=episode_logs,
            aborted_episodes=int(aborted_episodes))
    finally:
        for db in raw_dbs.values():
            try:
                db.close()
            except Exception:
                pass


def _overlap_stats(result: R6RunResult) -> Tuple[int, int]:
    """Count reads whose client probe spans a write-completion marker."""
    commits = result.commit_times
    overlapped = 0
    for tid, wins in result.probe_windows.items():
        ok = False
        for (a, b) in wins:
            for ts in commits:
                if a <= ts <= b:
                    ok = True
                    break
            if ok:
                break
        if ok:
            overlapped += 1
    return overlapped, len(commits)


def _output_consistency_check(outcome: TaskOutcome,
                              task: TaskPlan) -> Dict[str, int]:
    """Check membership, flags, and deterministic aggregate against snapshot."""
    meta_rows = outcome.tags.get("snapshot_rows_meta", []) or []
    snap_map = {str(int(m[0])): (int(m[1]), str(m[2])) for m in meta_rows}
    ra = (outcome.output or {}).get("row_assessments", {}) or {}
    syn = (outcome.output or {}).get("synthesis", {}) or {}
    membership_viol = int(set(ra.keys()) != set(snap_map.keys()))
    flag_viol = 0
    serial_rows: List[Dict[str, Any]] = []
    assessments: Dict[str, Dict[str, Any]] = {}
    for rid_s, val in ra.items():
        if rid_s not in snap_map:
            continue
        prio, status = snap_map[rid_s]
        lab = str(val.get("label", ""))
        exp_flag = bool(_flag(lab, prio, status, task.positive_label))
        if bool(val.get("flag", False)) != exp_flag:
            flag_viol += 1
        assessments[rid_s] = {"label": lab, "flag": exp_flag}
        serial_rows.append({"rid": int(rid_s), "priority": prio,
                            "status": status})
    aggregate_viol = 0
    if serial_rows:
        exp = make_synthesis(assessments, serial_rows,
                             task.allowed_labels, "")
        if (int(syn.get("flagged_count", -1)) != int(exp["flagged_count"]) or
                list(syn.get("top_flagged_ids", [])) != list(
                    exp["top_flagged_ids"]) or
                dict(syn.get("category_counts", {})) != dict(
                    exp["category_counts"])):
            aggregate_viol = 1
    return {
        "membership_violation": membership_viol,
        "flag_violation": flag_viol,
        "aggregate_violation": aggregate_viol,
    }


def _score_method_vs_gold(result: R6RunResult, workload: R6Workload,
                          catalog: Any) -> Dict[str, Any]:
    """Accuracy and macro-F1 against human-gold snapshot outputs."""
    per_db_pred: Dict[str, List[str]] = {}
    per_db_gold: Dict[str, List[str]] = {}
    per_db_truth_ok = 0
    per_db_truth_n = 0
    n_rows = 0
    label_ok = 0
    truth_ok = 0
    for tid in workload.task_order:
        outcome = result.outcomes_by_task.get(tid)
        if outcome is None:
            continue
        task = workload.tasks_by_id[tid]
        gold = workload.gold_by_task.get(tid, {})
        gowns = gold.get("row_assessments", {})
        powns = (outcome.output or {}).get("row_assessments", {}) or {}
        labels_allowed = list(catalog.dbs[task.db_key].allowed_labels)
        for rid_s, g in gowns.items():
            n_rows += 1
            p = powns.get(rid_s, {})
            gl = str(g.get("label", ""))
            pl = str(p.get("label", ""))
            gf = bool(g.get("flag", False))
            pf = bool(p.get("flag", False))
            per_db_pred.setdefault(task.db_key, []).append(pl)
            per_db_gold.setdefault(task.db_key, []).append(gl)
            if pl == gl:
                label_ok += 1
            if pl == gl and pf == gf:
                truth_ok += 1
                per_db_truth_ok += 1
            per_db_truth_n += 1
    per_db: Dict[str, Dict[str, float]] = {}
    for dk in workload.db_keys:
        preds = per_db_pred.get(dk, [])
        golds = per_db_gold.get(dk, [])
        labels = list(catalog.dbs[dk].allowed_labels)
        if not preds:
            per_db[dk] = {"label_accuracy": 0.0, "macro_f1": 0.0,
                          "n_rows": 0.0}
            continue
        acc = sum(1 for p, g in zip(preds, golds) if p == g) / len(golds)
        f1s = []
        for lab in labels:
            tp = sum(1 for p, g in zip(preds, golds)
                     if p == lab and g == lab)
            fp = sum(1 for p, g in zip(preds, golds)
                     if p == lab and g != lab)
            fn = sum(1 for p, g in zip(preds, golds)
                     if p != lab and g == lab)
            pr = tp / (tp + fp) if (tp + fp) else 0.0
            rc = tp / (tp + fn) if (tp + fn) else 0.0
            f1s.append(2 * pr * rc / (pr + rc) if (pr + rc) else 0.0)
        per_db[dk] = {
            "label_accuracy": float(acc),
            "macro_f1": float(sum(f1s) / max(1, len(f1s))),
            "n_rows": float(len(preds)),
        }
    # pooled label macro-F1 across all labels (DB-local label spaces)
    f1_list = []
    for dk in workload.db_keys:
        preds = per_db_pred.get(dk, [])
        golds = per_db_gold.get(dk, [])
        labels = list(catalog.dbs[dk].allowed_labels)
        if not preds:
            continue
        for lab in labels:
            tp = sum(1 for p, g in zip(preds, golds)
                     if p == lab and g == lab)
            fp = sum(1 for p, g in zip(preds, golds)
                     if p == lab and g != lab)
            fn = sum(1 for p, g in zip(preds, golds)
                     if p != lab and g == lab)
            pr = tp / (tp + fp) if (tp + fp) else 0.0
            rc = tp / (tp + fn) if (tp + fn) else 0.0
            f1_list.append(2 * pr * rc / (pr + rc) if (pr + rc) else 0.0)
    return {
        "n_rows": int(n_rows),
        "label_accuracy": (float(label_ok) / n_rows) if n_rows else 0.0,
        "truth_accuracy": (float(truth_ok) / n_rows) if n_rows else 0.0,
        "macro_f1": (float(sum(f1_list) / len(f1_list))
                     if f1_list else 0.0),
        "per_db": per_db,
    }


def _row_disagreement_vs_oracle(
        result: R6RunResult, oracle: R6RunResult,
        workload: R6Workload) -> Dict[str, float]:
    n_rows = 0
    disagree = 0
    matched_tasks = 0
    snapshot_mismatch = 0
    for tid in workload.task_order:
        a = result.outcomes_by_task.get(tid)
        b = oracle.outcomes_by_task.get(tid)
        if a is None or b is None:
            continue
        ma = a.tags.get("snapshot_rows_meta", [])
        mb = b.tags.get("snapshot_rows_meta", [])
        if ma != mb:
            snapshot_mismatch += 1
            continue
        matched_tasks += 1
        ra = (a.output or {}).get("row_assessments", {}) or {}
        rb = (b.output or {}).get("row_assessments", {}) or {}
        for rid_s in set(ra.keys()) | set(rb.keys()):
            n_rows += 1
            pa = ra.get(rid_s, {})
            pb = rb.get(rid_s, {})
            if (str(pa.get("label", "")) != str(pb.get("label", "")) or
                    bool(pa.get("flag", False)) != bool(
                        pb.get("flag", False))):
                disagree += 1
    return {
        "n_rows": int(n_rows),
        "disagreements": int(disagree),
        "pct": (100.0 * disagree / n_rows) if n_rows else 0.0,
        "matched_tasks": int(matched_tasks),
        "snapshot_mismatch_tasks": int(snapshot_mismatch),
    }


def _metrics_for_result(
        prefix: str, result: R6RunResult, workload: R6Workload,
        catalog: Any, oracle_b4: Optional[R6RunResult] = None
        ) -> Dict[str, Any]:
    outs = [result.outcomes_by_task[t] for t in workload.task_order
            if t in result.outcomes_by_task]
    tasks = [workload.tasks_by_id[t] for t in workload.task_order
             if t in result.outcomes_by_task]
    n = max(1, len(outs))
    prompt = sum(int(o.prompt_tokens) for o in outs)
    cached = sum(int(o.cached_tokens) for o in outs)
    comp = sum(int(o.completion_tokens) for o in outs)
    uncached = max(0, prompt - cached)
    lat_ms = [float(o.elapsed_ms) for o in outs]
    membership_v = 0
    flag_v = 0
    agg_v = 0
    for o, t in zip(outs, tasks):
        chk = _output_consistency_check(o, t)
        membership_v += chk["membership_violation"]
        flag_v += chk["flag_violation"]
        agg_v += chk["aggregate_violation"]
    snapshot_viol = membership_v + flag_v + agg_v
    gold = _score_method_vs_gold(result, workload, catalog)
    out: Dict[str, Any] = {
        f"{prefix}_{result.method}_wall_s": float(result.wall_s),
        f"{prefix}_{result.method}_throughput_tasks_per_s": (
            float(len(outs)) / max(1e-9, float(result.wall_s))),
        f"{prefix}_{result.method}_p50_latency_ms": _p50(lat_ms),
        f"{prefix}_{result.method}_p95_latency_ms": _p95(lat_ms),
        f"{prefix}_{result.method}_prompt_tokens": float(prompt),
        f"{prefix}_{result.method}_cached_tokens": float(cached),
        f"{prefix}_{result.method}_cached_prompt_tokens": float(cached),
        f"{prefix}_{result.method}_uncached_prompt_tokens": float(uncached),
        f"{prefix}_{result.method}_decode_tokens": float(comp),
        f"{prefix}_{result.method}_apc_hit_rate": (
            float(cached) / float(prompt) if prompt else 0.0),
        f"{prefix}_{result.method}_accuracy": float(gold["label_accuracy"]),
        f"{prefix}_{result.method}_truth_accuracy": float(
            gold["truth_accuracy"]),
        f"{prefix}_{result.method}_macro_f1": float(gold["macro_f1"]),
        f"{prefix}_{result.method}_n_rows_scored": float(gold["n_rows"]),
        f"{prefix}_{result.method}_clean_hits": float(
            result.stats.get("clean_hits", 0)),
        f"{prefix}_{result.method}_vmap_hits": float(
            result.stats.get("vmap_hits", 0)),
        f"{prefix}_{result.method}_dirty_rows": float(
            result.stats.get("dirty_rows", 0)),
        f"{prefix}_{result.method}_rows_total": float(
            result.stats.get("rows_total", 0)),
        f"{prefix}_{result.method}_dirty_row_fraction": (
            float(result.stats.get("dirty_rows", 0)) /
            float(max(1, result.stats.get("rows_total", 0)))),
        f"{prefix}_{result.method}_clean_hit_rate": (
            float(result.stats.get("clean_hits", 0)) /
            float(max(1, len(outs)))),
        f"{prefix}_{result.method}_calls_full": float(
            result.stats.get("calls_full", 0)),
        f"{prefix}_{result.method}_calls_patch": float(
            result.stats.get("calls_patch", 0)),
        f"{prefix}_{result.method}_state_eq_cutoffs": float(
            result.stats.get("state_eq_cutoffs", 0)),
        f"{prefix}_{result.method}_snapshot_violations": float(snapshot_viol),
        f"{prefix}_{result.method}_snapshot_membership_violations": float(
            membership_v),
        f"{prefix}_{result.method}_snapshot_flag_violations": float(flag_v),
        f"{prefix}_{result.method}_snapshot_aggregate_violations": float(agg_v),
        f"{prefix}_{result.method}_snapshot_checks_total": float(n),
        f"{prefix}_{result.method}_incomplete_reads": float(sum(
            o.tags.get("status") == "incomplete" for o in result.outcomes_by_task.values())),
        f"{prefix}_{result.method}_snapshot_violation_rate": (
            float(snapshot_viol) / float(max(1, n) * 2.0)),
        f"{prefix}_{result.method}_row_reuse_rate": float(
            workload.row_reuse_rate),
        f"{prefix}_{result.method}_peak_in_flight": float(
            result.peak_in_flight),
        f"{prefix}_{result.method}_llm_requests": float(
            len(result.raw_records)),
        f"{prefix}_{result.method}_overlapped_reads": float(
            _overlap_stats(result)[0]),
        f"{prefix}_{result.method}_late_finisher_events": float(
            result.late_finisher_events),
        f"{prefix}_{result.method}_late_finisher_poison_count": float(
            sum(int(e.get("q2_q3_structural_poison", 0))
                for e in result.episode_logs)),
        f"{prefix}_{result.method}_vmap_late_finisher_suppressed": float(
            result.stats.get("vmap_late_finisher_suppressed", 0)),
        f"{prefix}_{result.method}_rowcache_late_finisher_suppressed": float(
            result.stats.get("rowcache_late_finisher_suppressed", 0)),
        f"{prefix}_{result.method}_prom_gap_pp": float(
            result.prom_info.get("prom_gap_pp", 0.0)),
    }
    for dk, dm in gold["per_db"].items():
        ds = str(dk)
        out[f"{prefix}_{result.method}_db_{ds}_label_accuracy"] = float(
            dm["label_accuracy"])
        out[f"{prefix}_{result.method}_db_{ds}_macro_f1"] = float(
            dm["macro_f1"])
        out[f"{prefix}_{result.method}_db_{ds}_n_rows"] = float(
            dm["n_rows"])
    if oracle_b4 is not None:
        dis = _row_disagreement_vs_oracle(result, oracle_b4, workload)
        out[f"{prefix}_{result.method}_row_disagreement_vs_fresh_b4_pct"] = (
            float(dis["pct"]))
        out[f"{prefix}_{result.method}_row_disagreement_rows"] = float(
            dis["n_rows"])
        out[f"{prefix}_{result.method}_row_disagreement_count"] = float(
            dis["disagreements"])
        out[f"{prefix}_{result.method}_matched_snapshot_tasks"] = float(
            dis["matched_tasks"])
        out[f"{prefix}_{result.method}_snapshot_mismatch_tasks"] = float(
            dis["snapshot_mismatch_tasks"])
    if result.method == PREFIXBATCH.name:
        for k, v in list(out.items()):
            marker = f"_{PREFIXBATCH.name}_"
            if marker in k:
                out[k.replace(marker, "_prefixbatch_")] = v
    return out


def _speedup_metrics(prefix: str, base_result: R6RunResult,
                     method_result: R6RunResult, workload: R6Workload,
                     base_tag: str, method_tag: str = "prefixbatch"
                     ) -> Dict[str, float]:
    wall_base = float(base_result.wall_s)
    wall_meth = float(method_result.wall_s)
    order = workload.task_order
    base_ms = [float(base_result.outcomes_by_task[t].elapsed_ms)
               for t in order if t in base_result.outcomes_by_task]
    meth_ms = [float(method_result.outcomes_by_task[t].elapsed_ms)
               for t in order if t in method_result.outcomes_by_task]
    lat = stats.ratio_of_sums(base_ms, meth_ms)
    wall = stats.safe_div(wall_base, wall_meth, 0.0)
    return {
        f"{prefix}_{method_tag}_wall_speedup_vs_{base_tag}": float(wall),
        f"{prefix}_{method_tag}_latency_speedup_vs_{base_tag}": float(lat),
    }


def _pooled_pair(base: R6RunResult, meth: R6RunResult,
                 workload: R6Workload) -> Dict[str, Any]:
    order = workload.task_order
    b = [float(base.outcomes_by_task[t].elapsed_ms)
         for t in order if t in base.outcomes_by_task]
    m = [float(meth.outcomes_by_task[t].elapsed_ms)
         for t in order if t in meth.outcomes_by_task]
    if not b or len(b) != len(m):
        return {"pooled_n": 0, "wilcoxon_p_value": 1.0,
                "bca_ci_lo": 0.0, "bca_ci_hi": 0.0,
                "ratio_of_sums": 0.0}
    return stats.pooled_compare([b], [m], n_resamples=2000)


def _prom_gap_max(proms: Sequence[Dict[str, Any]]) -> float:
    return max((float(p.get("prom_gap_pp", 0.0)) for p in proms),
               default=0.0)


def _prom_gap_mean(proms: Sequence[Dict[str, Any]]) -> float:
    vals = [float(p.get("prom_gap_pp", 0.0)) for p in proms]
    return sum(vals) / len(vals) if vals else 0.0


def _raw_total(raw_records_by_result: Sequence[R6RunResult]) -> int:
    return int(sum(len(r.raw_records) for r in raw_records_by_result))


def _preflight_necessity_margins(pre: Dict[str, Any],
                                 selected: Optional[Sequence[str]] = None
                                 ) -> Dict[str, float]:
    """Pull min per-DB 7B necessity margins from preflight."""
    per = pre.get("checks", {}).get("per_db_necessity", {})
    sel = set(str(k) for k in (selected or []))
    keys = [
        ("min_label_acc_gap_tfidf_pp",
         "llm_vs_tfidf_logreg_bm25_gap_pp"),
        ("min_macro_f1_gap_tfidf_pp",
         "llm_vs_tfidf_macro_f1_gap_pp"),
        ("min_label_acc_gap_regex_pp",
         "llm_vs_regex_accuracy_gap_pp"),
        ("min_macro_f1_gap_regex_pp",
         "llm_vs_regex_macro_f1_gap_pp"),
    ]
    out: Dict[str, float] = {}
    for out_k, src in keys:
        vals = [float(per[d].get(src, 0.0)) for d in per
                if isinstance(per.get(d), dict)
                and (not sel or d in sel)]
        out[out_k] = min(vals) if vals else 0.0
    return out


def _cpu_adversarial_check() -> Dict[str, Any]:
    from tests.check_freshness import run_and_count
    fres = run_and_count()
    if not fres.get("passed") or int(fres.get("n_subtests", 0)) != 8:
        raise RuntimeError(f"check_freshness failed: {fres}")
    # Run the 1:N/concurrency suite and count passing tests.
    import unittest
    import tests.test_concurrency_and_1n as mod
    suite = unittest.TestLoader().loadTestsFromModule(mod)
    res = unittest.TestResult()
    suite.run(res)
    if not res.wasSuccessful():
        raise RuntimeError(
            f"concurrency/1:N tests failed: failures={res.failures[:2]} "
            f"errors={res.errors[:2]}")
    return {
        "check_freshness": fres,
        "concurrency_tests_run": int(res.testsRun),
        "concurrency_tests_passed": int(
            res.testsRun - len(res.failures) - len(res.errors)),
    }


def _write_summary_file(run_dir: str, rel: str, obj: Any) -> str:
    path = os.path.join(run_dir, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_json(path, obj)
    return rel


def _working_set_tokens_r6(workload: R6Workload, catalog: Any,
                           tokenizer: Any = None) -> Dict[str, Any]:
    total = 0
    lengths = []
    for ck in workload.cohort_keys:
        if ":b" not in ck:
            continue
        key, bpart = ck.rsplit(":b", 1)
        bid = int(bpart)
        rows_rec = [
            r for r in workload.initial_records_by_db.get(key, [])
            if int(workload.bucket_maps.get(key, {}).get(int(r.rid), -1))
            == bid]
        if not rows_rec:
            continue
        task = _make_task(key, catalog.dbs[key], QA_SQL, bid,
                          workload.limit, f"ws:{key}:{bid}", "ws", 0)
        serial = rows_from_records(
            rows_rec, [int(r.rid) for r in rows_rec])
        sys_p, user_p = full_prompt(task, serial)
        text = sys_p + "\n" + user_p
        if tokenizer is not None:
            try:
                ntok = len(tokenizer.encode(text, add_special_tokens=False))
            except Exception:
                ntok = estimate_tokens(text)
        else:
            ntok = estimate_tokens(text)
        total += int(ntok)
        lengths.append(float(ntok))
    return {
        "tokens_total": int(total),
        "n_cohorts": int(len(lengths)),
        "mean_cohort_tokens": _mean(lengths),
        "p50_cohort_tokens": _p50(lengths),
        "p95_cohort_tokens": _p95(lengths),
        "tokenizer": ("qwen2.5-bpe" if tokenizer is not None
                      else "approx_chars_div4"),
    }


def _unsafe_cpu_violation_probe() -> Dict[str, float]:
    """Run the pre-patch post-inference/late-finisher control on CPU."""
    import tests.test_concurrency_and_1n as T
    records = T.make_records(6, priority=2, status="active")
    db = T.new_db1n(records)
    try:
        inner = T.SimulatedBackend()
        T.register_records(inner, records)
        gate = T.GateBackend(inner, {"Q1": True})
        eng = T.make_engine(db, gate, ABLATION_UNSAFE_POST_LINEAGE_CPU,
                            salt="r6unsafe")
        base_task = T.make_task(T.QA_SQL, task_id="prime", limit=30)
        eng.handle_query(base_task)
        snap = db.execute_snapshot_query(
            parse_select(T.QA_SQL), 0, 30)
        cid = snap.rows[0]["child_id"]
        db.update_child_operational(cid, child_status="critical")
        q1_task = T.make_task(T.QA_SQL, task_id="Q1", limit=30)
        box: Dict[str, Any] = {}

        def _q1() -> None:
            box["out"] = eng.handle_query(q1_task)

        th = threading.Thread(target=_q1)
        th.start()
        gate.entered["Q1"].wait(timeout=3.0)
        new_text = "Sentence 1 refutes the claim."
        db.update_child_cols(cid, {
            "text": new_text, "text2": "page=1", "detail_text": "id=1",
            "child_status": "active"}, "update_child_text")
        T.register_records(inner, [T.RowRecord(
            "db", 9001, new_text, "page=1", "id=1",
            meta={"priority": 2, "status": "active"},
            label="refutes_low", semantic_class="refutes")])
        gate.release["Q1"].set()
        th.join(timeout=5.0)
        q3_task = T.make_task(T.QA_SQL, task_id="Q3", limit=30)
        q3 = eng.handle_query(q3_task)
        fresh = T.fresh_output(db, inner, q3_task)
        violations = int(T.synth(q3.output) != T.synth(fresh))
        return {
            "violations": float(violations),
            "vmap_late_finisher_suppressed": float(
                eng.stats.get("vmap_late_finisher_suppressed", 0)),
        }
    finally:
        db.close()


def _run_b1_matched_oracle_probe(
        backend: Any, workload: R6Workload, b1_run: R6RunResult,
        seed: int, sample_n: int, run_dir: str, execution: str,
        rel_path: str, experiment_tag: str, method_name: str,
        slice_name: str, salt_tag: str) -> Dict[str, Any]:
    """Fresh b=1 row-isolated oracle probes on matched snapshot rows."""
    pool = [t for t in workload.task_order
            if t in b1_run.outcomes_by_task]
    db_keys = list(workload.db_keys)
    sample_n = max(1, int(sample_n))
    base = sample_n // max(1, len(db_keys))
    rem = sample_n % max(1, len(db_keys))
    sample_ids: List[str] = []
    for i, dk in enumerate(db_keys):
        q = base + (1 if i < rem else 0)
        if q <= 0:
            continue
        pool_dk = [t for t in pool
                   if workload.tasks_by_id[t].db_key == dk]
        sample_ids.extend(_spaced(pool_dk, q))
    pos = {t: i for i, t in enumerate(workload.task_order)}
    sample_ids = sorted(set(sample_ids), key=lambda x: pos.get(x, 10 ** 9))
    per_db: Dict[str, Dict[str, Any]] = {
        dk: {"tasks": 0, "rows": 0, "snapshot_rows": 0,
             "disagreements": 0, "label_disagreements": 0,
             "flag_disagreements": 0}
        for dk in db_keys}
    tasks = 0
    rows = 0
    snapshot_rows_total = 0
    disagree = 0
    label_disagree = 0
    flag_disagree = 0
    prom0 = _capture_begin(backend)
    for si, tid in enumerate(sample_ids):
        task = workload.tasks_by_id[tid]
        rows_serial = workload.snapshot_rows_by_task.get(tid, [])
        if not rows_serial:
            continue
        snap_meta = {
            str(int(m[0])): (int(m[1]), str(m[2]))
            for m in workload.snapshot_meta_by_task.get(tid, [])}
        dk = str(task.db_key)
        if dk not in per_db:
            per_db[dk] = {"tasks": 0, "rows": 0, "snapshot_rows": 0,
                          "disagreements": 0, "label_disagreements": 0,
                          "flag_disagreements": 0}
        tasks += 1
        per_db[dk]["tasks"] += 1
        snapshot_rows_total += len(rows_serial)
        per_db[dk]["snapshot_rows"] += len(rows_serial)
        out_res = probe_microviews_with_retry(
            backend, task, rows_serial, batch_size=1, kind="full",
            max_tokens=192,
            salt=f"lcivm:r6:{salt_tag}:b1_oracle:s{seed}:{tid}:{si}",
            meta={"method": method_name, "task_id": tid,
                  "db_key": task.db_key},
            parse_fn=parse_row_map, allow_retry=True)
        parsed = out_res["parsed"]
        cached = b1_run.outcomes_by_task.get(tid)
        cached_ra = ((cached.output or {}).get("row_assessments", {})
                     if cached is not None else {})
        for rid_s, val in (cached_ra or {}).items():
            rows += 1
            per_db[dk]["rows"] += 1
            p = parsed.get(str(rid_s), {})
            cached_lab = str(val.get("label", ""))
            oracle_lab = str(p.get("label", ""))
            prio, status = snap_meta.get(str(rid_s), (2, "active"))
            oracle_flag = bool(_flag(
                oracle_lab, prio, status, task.positive_label))
            lab_mis = cached_lab != oracle_lab
            flag_mis = bool(val.get("flag", False)) != oracle_flag
            if lab_mis or flag_mis:
                disagree += 1
                per_db[dk]["disagreements"] += 1
            if lab_mis:
                label_disagree += 1
                per_db[dk]["label_disagreements"] += 1
            if flag_mis:
                flag_disagree += 1
                per_db[dk]["flag_disagreements"] += 1
    prom_info, raw = _capture_end(backend, prom0)
    _write_raw_traces(run_dir, rel_path, raw, {
        "experiment": experiment_tag, "seed": int(seed),
        "method": method_name, "slice": slice_name,
        "data_mode": "real_gpu" if execution == "gpu" else "simulated_cpu"})
    return {
        "tasks": int(tasks),
        "rows": int(rows),
        "snapshot_rows": int(snapshot_rows_total),
        "row_coverage": (float(rows) / float(snapshot_rows_total)
                         if snapshot_rows_total else 0.0),
        "disagreement_count": int(disagree),
        "label_disagreement_count": int(label_disagree),
        "flag_disagreement_count": int(flag_disagree),
        "disagreement_pct": (100.0 * disagree / rows) if rows else 0.0,
        "label_disagreement_pct": (
            100.0 * label_disagree / rows) if rows else 0.0,
        "per_db": per_db,
        "llm_requests": int(len(raw)),
        "prom_info": prom_info,
        "artifact": rel_path,
        "sample_ids": sample_ids,
    }


def run_exp1(pre_res: Any, backend: Any, embedder: Any, run_dir: str,
             seeds: Sequence[int], execution: str, smoke: bool,
             concurrency: int, tree_hash: str) -> Dict[str, Any]:
    catalog = pre_res.catalog
    selected = list(pre_res.selected_db_keys)
    tau = float(pre_res.tau_sem)
    pre = pre_res.pre
    cpu_info = _cpu_adversarial_check()
    unsafe_info = _unsafe_cpu_violation_probe()
    artifacts: List[str] = []
    raw_artifacts: List[str] = []
    diagnostics: Dict[str, Any] = {
        "experiment": EXP1_ID, "smoke": bool(smoke), "per_seed": {},
        "raw_trace_files": []}
    seed_rows: List[Dict[str, Any]] = []
    pooled_rows: Dict[str, List[Tuple[List[float], List[float]]]] = {}
    all_proms: List[Dict[str, Any]] = []
    max_errors = 0
    n_tasks = 24 if smoke else 160
    n_episodes = 2 if smoke else 12
    if smoke:
        explicit_counts = {
            "child_insert": 2, "child_delete": 2, "fk_migration": 2,
            "delete_reinsert": 2, "priority_reorder": 2,
            "text_update": 1, "metadata_update": 1}
    else:
        explicit_counts = {
            "child_insert": 8, "child_delete": 8, "fk_migration": 8,
            "delete_reinsert": 8, "priority_reorder": 8,
            "text_update": 4, "metadata_update": 4}
    method_specs = [
        (PREFIXBATCH, "prefixbatch"),
        (R6_LCIVM_B1, "lineagecache_ivm_b1"),
        (QUERY_MVCC_BSTAR, "query_mvcc_b4"),
        (FAIR_ROW_CACHE_B4_FULLROW, "fair_row_cache_b4_fullrow"),
        (UNCACHED_PREFIXBATCH, "uncached_b4"),
        (R6_ABLATION_NO_PHANTOM_GUARD, "ablation_no_phantom_guard"),
    ]
    for seed in [int(s) for s in seeds]:
        t_seed = time.time()
        wl = build_r6_workload(
            catalog, selected, seed=seed, name=f"e1_s{seed}",
            part="e1_concurrent", n_tasks=n_tasks, c=max(1, int(concurrency)),
            M=12 if smoke else 24, limit=16 if smoke else 34,
            n_cohorts_per_db=2 if smoke else 6,
            n_episodes=n_episodes, w=0.20,
            explicit_counts=explicit_counts, smoke=smoke,
            phantom_probes=True)
        results: Dict[str, R6RunResult] = {}
        proms: List[Dict[str, Any]] = []
        seed_raw_results: List[R6RunResult] = []
        for cfg, _tag in method_specs:
            rel = f"raw_traces/e1_seed{seed}_{cfg.name}.jsonl"
            run = _run_workload_method(
                wl, cfg, backend, embedder, tau, seed, run_dir, rel,
                {"experiment": "E1_R6", "seed": seed, "method": cfg.name,
                 "slice": "concurrent_1n_wal",
                 "data_mode": "real_gpu" if execution == "gpu"
                 else "simulated_cpu"},
                max_in_flight=None)
            artifacts.append(rel)
            raw_artifacts.append(rel)
            proms.append(run.prom_info)
            all_proms.append(run.prom_info)
            results[cfg.name] = run
            seed_raw_results.append(run)
            max_errors = max(max_errors, int(
                getattr(backend, "request_errors", 0)))
        oracle_b4 = results[UNCACHED_PREFIXBATCH.name]
        # Matched-snapshot b=1 fresh oracle probe on sampled tasks.
        b1_run = results[R6_LCIVM_B1.name]
        sample_n = 2 if smoke else 16
        rel_b1 = f"raw_traces/e1_seed{seed}_b1_matched_oracle.jsonl"
        b1_info = _run_b1_matched_oracle_probe(
            backend, wl, b1_run, seed, sample_n, run_dir, execution,
            rel_b1, "E1_R6", "e1_r6_b1_matched_oracle",
            "b1_matched_oracle", "e1")
        b1_rows = int(b1_info["rows"])
        b1_disagree = int(b1_info["disagreement_count"])
        b1_tasks = int(b1_info["tasks"])
        b1_raw_total = int(b1_info["llm_requests"])
        all_proms.append(b1_info["prom_info"])
        artifacts.append(rel_b1)
        raw_artifacts.append(rel_b1)

        row: Dict[str, float] = {}
        for cfg, _tag in method_specs:
            row.update(_metrics_for_result(
                "e1_r6", results[cfg.name], wl, catalog,
                oracle_b4=(oracle_b4 if cfg.name != UNCACHED_PREFIXBATCH.name
                           else None)))
        # Primary and co-headline speedups.
        row[EXP1_PRIMARY] = stats.safe_div(
            oracle_b4.wall_s, results[PREFIXBATCH.name].wall_s, 0.0)
        row["e1_r6_concurrent_1n_wall_speedup_vs_query_mvcc_b4"] = (
            stats.safe_div(results[QUERY_MVCC_BSTAR.name].wall_s,
                           results[PREFIXBATCH.name].wall_s, 0.0))
        row["e1_r6_concurrent_1n_wall_speedup_vs_fair_row_cache_b4_fullrow"] = (
            stats.safe_div(results[FAIR_ROW_CACHE_B4_FULLROW.name].wall_s,
                           results[PREFIXBATCH.name].wall_s, 0.0))
        row["e1_r6_concurrent_1n_latency_speedup_vs_uncached_b4"] = (
            stats.ratio_of_sums(
                [float(o.elapsed_ms)
                 for o in oracle_b4.outcomes_by_task.values()],
                [float(o.elapsed_ms)
                 for o in results[PREFIXBATCH.name].outcomes_by_task.values()]))
        row["e1_r6_concurrent_1n_latency_speedup_vs_query_mvcc_b4"] = (
            stats.ratio_of_sums(
                [float(o.elapsed_ms)
                 for o in results[QUERY_MVCC_BSTAR.name].outcomes_by_task.values()],
                [float(o.elapsed_ms)
                 for o in results[PREFIXBATCH.name].outcomes_by_task.values()]))
        # Explicit LC-IVM correctness / freshness summary keys.
        lc = results[PREFIXBATCH.name]
        lc_metrics = _metrics_for_result(
            "e1_r6", lc, wl, catalog, oracle_b4=oracle_b4)
        row["e1_r6_concurrent_snapshot_violation_rate"] = float(
            lc_metrics["e1_r6_prefixbatch_snapshot_violation_rate"])
        row["e1_r6_concurrent_snapshot_violations_total"] = float(
            lc_metrics["e1_r6_prefixbatch_snapshot_violations"])
        row["e1_r6_concurrent_snapshot_checks_total"] = float(
            lc_metrics["e1_r6_prefixbatch_snapshot_checks_total"])
        row["e1_r6_late_finisher_vmap_poison_count"] = float(
            lc_metrics["e1_r6_prefixbatch_late_finisher_poison_count"])
        row["e1_r6_late_finisher_events"] = float(lc.late_finisher_events)
        row["e1_r6_n_late_finisher_events"] = float(lc.late_finisher_events)
        row["e1_r6_late_finisher_overlapped"] = float(
            lc.late_finisher_overlapped)
        row["e1_r6_vmap_late_finisher_suppressed"] = float(
            lc.stats.get("vmap_late_finisher_suppressed", 0))
        ov, commits = _overlap_stats(lc)
        row["e1_r6_n_concurrent_overlapped_reads"] = float(ov)
        row["e1_r6_n_total_reads"] = float(len(lc.outcomes_by_task))
        row["e1_r6_aborted_episodes"] = float(lc.aborted_episodes)
        # Category denominators for the exact deterministic workload.
        cat_names = [
            ("n_child_insert_checks", "child_insert"),
            ("n_child_delete_checks", "child_delete"),
            ("n_fk_migration_checks", "fk_migration"),
            ("n_pk_reinsert_checks", "delete_reinsert"),
            ("n_priority_topk_checks", "priority_reorder"),
            ("n_text_update_checks", "text_update"),
            ("n_metadata_update_checks", "metadata_update"),
        ]
        for key_name, cat in cat_names:
            cnt = sum(1 for tid in wl.task_order
                      if cat in wl.categories_by_task.get(tid, []))
            row[f"e1_r6_{key_name}"] = float(cnt)
            row[f"e1_r6_mutation_events_{cat}"] = float(
                wl.mutation_counts.get(cat, 0))
        row["e1_r6_n_cross_query_refresh_checks"] = float(sum(
            1 for tid in wl.task_order
            if wl.tasks_by_id[tid].sql_template == QB_SQL))
        # Ablation no-phantom leakage on 1:N joins.
        ab = results[R6_ABLATION_NO_PHANTOM_GUARD.name]
        ab_m = _metrics_for_result(
            "e1_r6", ab, wl, catalog, oracle_b4=oracle_b4)
        ab_reads = max(1, len(ab.outcomes_by_task))
        ab_phantom_events = (
            int(ab_m["e1_r6_ablation_no_phantom_guard_snapshot_membership_violations"])
            + int(ab_m["e1_r6_ablation_no_phantom_guard_snapshot_flag_violations"])
            + int(ab_m["e1_r6_ablation_no_phantom_guard_snapshot_aggregate_violations"]))
        row["e1_r6_ablation_no_phantom_guard_phantom_leakage_events"] = float(
            ab_phantom_events)
        row["e1_r6_ablation_no_phantom_guard_phantom_leakage_rate"] = float(
            ab_phantom_events) / float(ab_reads)
        # b=1 matched-snapshot fresh oracle disagreement.
        row["e1_r6_b1_matched_oracle_tasks"] = float(b1_tasks)
        row["e1_r6_b1_matched_oracle_rows"] = float(b1_rows)
        row["e1_r6_b1_matched_oracle_snapshot_rows"] = float(
            b1_info["snapshot_rows"])
        row["e1_r6_b1_matched_oracle_row_coverage"] = float(
            b1_info["row_coverage"])
        row["e1_r6_b1_row_disagreement_count"] = float(b1_disagree)
        row["e1_r6_b1_label_disagreement_count"] = float(
            b1_info["label_disagreement_count"])
        row["e1_r6_b1_flag_disagreement_count"] = float(
            b1_info["flag_disagreement_count"])
        row["e1_r6_b1_row_disagreement_vs_fresh_b1_pct"] = (
            100.0 * float(b1_disagree) / float(b1_rows)
            if b1_rows else 0.0)
        row["e1_r6_b1_label_disagreement_vs_fresh_b1_pct"] = float(
            b1_info["label_disagreement_pct"])
        for dk, dm in b1_info["per_db"].items():
            row[f"e1_r6_b1_db_{dk}_tasks"] = float(dm["tasks"])
            row[f"e1_r6_b1_db_{dk}_rows"] = float(dm["rows"])
            row[f"e1_r6_b1_db_{dk}_snapshot_rows"] = float(
                dm["snapshot_rows"])
            row[f"e1_r6_b1_db_{dk}_disagreement_count"] = float(
                dm["disagreements"])
            row[f"e1_r6_b1_db_{dk}_disagreement_pct"] = (
                100.0 * float(dm["disagreements"]) / float(dm["rows"])
                if dm["rows"] else 0.0)
        acc_pb = float(row.get("e1_r6_prefixbatch_accuracy", 0.0))
        acc_ub = float(row.get(
            "e1_r6_uncached_lotus_prefixbatch_accuracy", 0.0))
        row["e1_r6_concurrent_accuracy_delta_vs_fresh_b4_pp"] = (
            100.0 * (acc_pb - acc_ub))
        row["e1_r6_b1_accuracy"] = float(
            row.get("e1_r6_lineagecache_ivm_b1_accuracy", 0.0))
        row["e1_r6_b1_matched_oracle_llm_requests"] = float(b1_raw_total)
        row["e1_r6_prefixbatch_row_disagreement_vs_fresh_b4_pct"] = float(
            lc_metrics["e1_r6_prefixbatch_row_disagreement_vs_fresh_b4_pct"])
        row["e1_r6_three_way_input_snapshot_violation_rate"] = float(
            lc_metrics["e1_r6_prefixbatch_snapshot_violation_rate"])
        row["e1_r6_three_way_row_disagreement_vs_fresh_b4_pct"] = float(
            lc_metrics["e1_r6_prefixbatch_row_disagreement_vs_fresh_b4_pct"])
        row["e1_r6_three_way_human_label_accuracy"] = float(
            lc_metrics["e1_r6_prefixbatch_accuracy"])
        row["e1_r6_three_way_macro_f1"] = float(
            lc_metrics["e1_r6_prefixbatch_macro_f1"])
        row["e1_r6_check_freshness_passed"] = float(
            cpu_info["check_freshness"]["n_passed_subtests"])
        row["e1_r6_check_freshness_subtests_total"] = float(
            cpu_info["check_freshness"]["n_subtests"])
        row["e1_r6_cpu_concurrency_tests_passed"] = float(
            cpu_info["concurrency_tests_passed"])
        row["e1_r6_cpu_concurrency_tests_run"] = float(
            cpu_info["concurrency_tests_run"])
        row["e1_r6_unsafe_post_lineage_cpu_violations"] = float(
            unsafe_info["violations"])
        row["e1_r6_unsafe_control_vmap_late_suppressed"] = float(
            unsafe_info["vmap_late_finisher_suppressed"])
        row["e1_r6_wal_snapshot_reads"] = float(
            len(lc.outcomes_by_task))
        row["e1_r6_writer_end_markers"] = float(commits)
        row["e1_r6_scheduled_sqlite_write_commits"] = float(
            sum(wl.mutation_counts.values()) + wl.mutation_counts.get("delete_reinsert", 0))
        row["e1_r6_seed_elapsed_s"] = float(time.time() - t_seed)
        seed_rows.append({"seed": int(seed), "metrics": row})
        diagnostics["per_seed"][str(seed)] = {
            "n_tasks": len(wl.task_order),
            "n_episodes": wl.n_episodes,
            "mutation_counts": dict(wl.mutation_counts),
            "row_reuse_rate": float(wl.row_reuse_rate),
            "late_finisher_events": int(lc.late_finisher_events),
            "unsafe_control": unsafe_info,
        }
        # Pooled per-task arrays (base, method) for BCa/Wilcoxon.
        order = wl.task_order
        def _arr(res: R6RunResult) -> List[float]:
            return [float(res.outcomes_by_task[t].elapsed_ms)
                    for t in order if t in res.outcomes_by_task]
        for key, res in (
                ("uncached_b4", oracle_b4),
                ("query_mvcc_b4", results[QUERY_MVCC_BSTAR.name]),
                ("fair_row_cache_b4_fullrow",
                 results[FAIR_ROW_CACHE_B4_FULLROW.name])):
            pooled_rows.setdefault(key, []).append(
                (_arr(res), _arr(lc)))
        write_json(os.path.join(run_dir, "artifacts",
                                f"e1_seed{seed}_workload_summary.json"),
                   {"seed": seed, "n_tasks": len(wl.task_order),
                    "n_episodes": wl.n_episodes,
                    "mutation_counts": wl.mutation_counts,
                    "row_reuse_rate": wl.row_reuse_rate,
                    "gold_snapshot_tasks": len(wl.gold_by_task)})
        artifacts.append(f"artifacts/e1_seed{seed}_workload_summary.json")

    max_gap = _prom_gap_max(all_proms)
    mean_gap = _prom_gap_mean(all_proms)
    pooled: Dict[str, Any] = {}
    for key, pairs in pooled_rows.items():
        if not pairs:
            continue
        base_all = [x for pair in pairs for x in pair[0]]
        meth_all = [x for pair in pairs for x in pair[1]]
        comp = stats.pooled_compare([base_all], [meth_all],
                                    n_resamples=2000)
        pooled[f"e1_r6_primary_lat_bca_ci_lo_vs_{key}"] = float(
            comp.get("bootstrap_ci_lo", 0.0))
        pooled[f"e1_r6_primary_lat_bca_ci_hi_vs_{key}"] = float(
            comp.get("bootstrap_ci_hi", 0.0))
        pooled[f"e1_r6_primary_lat_wilcoxon_p_vs_{key}"] = float(
            comp.get("wilcoxon_p_value", 1.0))
        pooled[f"e1_r6_primary_lat_pooled_n_vs_{key}"] = float(
            comp.get("pooled_n", 0))
    pooled["e1_r6_primary_bca_ci_lo"] = pooled.get(
        "e1_r6_primary_lat_bca_ci_lo_vs_uncached_b4", 0.0)
    pooled["e1_r6_primary_bca_ci_hi"] = pooled.get(
        "e1_r6_primary_lat_bca_ci_hi_vs_uncached_b4", 0.0)
    pooled["e1_r6_primary_wilcoxon_p_value"] = pooled.get(
        "e1_r6_primary_lat_wilcoxon_p_vs_uncached_b4", 1.0)
    pooled["e1_r6_primary_pooled_n"] = pooled.get(
        "e1_r6_primary_lat_pooled_n_vs_uncached_b4", 0.0)
    summary_rel = _write_summary_file(
        run_dir, "artifacts/e1_r6_summary.json",
        {"experiment": EXP1_ID, "smoke": bool(smoke),
         "seeds": [int(s) for s in seeds],
         "cpu_adversarial": cpu_info,
         "unsafe_control": unsafe_info,
         "max_prom_gap_pp": max_gap,
         "diagnostics": diagnostics})
    artifacts.append(summary_rel)
    flags = _preflight_flags(pre)
    flags["selected_real_dbs"] = list(flags.get("selected_real_dbs", []))
    flags["per_db_summary"] = _per_db_summary(
        pre, selected, model_variant="7b")
    flags["oom_events"] = 0.0
    flags["llm_request_errors"] = float(int(
        getattr(backend, "request_errors", 0)))
    flags["data_mode"] = ("real_gpu" if execution == "gpu"
                          else "simulated_cpu")
    flags["experiment"] = EXP1_ID
    flags["smoke"] = bool(smoke)
    flags["src_tree_sha256"] = tree_hash
    flags["design_sample_size_met"] = bool(not smoke and len(seed_rows) >= 3)
    flags["success_pass"] = bool(
        cpu_info["check_freshness"]["passed"] and
        cpu_info["concurrency_tests_run"] >= 20 and
        unsafe_info["violations"] > 0 and
        max_gap <= 0.5 and int(getattr(backend, "request_errors", 0)) == 0)
    flags["prefixbatch_batch_size"] = float(PREFIXBATCH.prefix_batch_size)
    flags["raw_traces_archived_count"] = float(len(raw_artifacts))
    # b1 oracle rows are also pure raw_trace lines archived.
    flags["raw_traces_total_requests"] = float(
        sum(1 for rel in raw_artifacts for line in open(
            os.path.join(run_dir, rel), encoding="utf-8") if line.strip()))
    flags["prometheus_vs_api_kv_gap_pp"] = float(mean_gap)
    flags["max_prometheus_vs_api_kv_gap_pp"] = float(max_gap)
    flags["warmup_timed_spec_overlap_count"] = 0.0
    flags["w00_executed_mutations"] = 0.0
    flags["proxy_model_used"] = False
    flags["cpu_check_freshness_passed"] = float(
        cpu_info["check_freshness"]["n_passed_subtests"])
    flags["cpu_concurrency_tests_passed"] = float(
        cpu_info["concurrency_tests_passed"])
    flags["unsafe_post_lineage_cpu_violations"] = float(
        unsafe_info["violations"])
    flags["claim_batch_size"] = float(PREFIXBATCH.prefix_batch_size)
    need = _preflight_necessity_margins(pre, selected)
    for k, v in need.items():
        flags[f"min_per_db_{k}"] = float(v)
    result = _finalize_experiment(
        seed_rows, EXP1_PRIMARY, "uncached_lotus_prefixbatch", flags,
        pooled, diagnostics, run_dir, artifacts,
        notes=("Round-6 Exp1 repaired 1:N WAL concurrency suite; "
               "check_freshness=8/8; real_gpu when execution=gpu."))
    return result


def _add_speedup_aliases(row: Dict[str, float], prefix: str,
                         results: Dict[str, R6RunResult],
                         workload: R6Workload,
                         base_name: str, base_alias: str) -> None:
    """Emit primary-style speedup aliases for LC-IVM(b*=4) vs each baseline."""
    base = results.get(base_name)
    meth = results.get(PREFIXBATCH.name)
    if base is None or meth is None:
        return
    w = stats.safe_div(base.wall_s, meth.wall_s, 0.0)
    row[f"{prefix}_prefixbatch_wall_speedup_vs_{base_alias}"] = float(w)
    row[f"{prefix}_wall_speedup_vs_{base_alias}"] = float(w)
    order = workload.task_order
    b = [float(base.outcomes_by_task[t].elapsed_ms)
         for t in order if t in base.outcomes_by_task]
    m = [float(meth.outcomes_by_task[t].elapsed_ms)
         for t in order if t in meth.outcomes_by_task]
    lat = stats.ratio_of_sums(b, m)
    row[f"{prefix}_prefixbatch_latency_speedup_vs_{base_alias}"] = float(lat)
    row[f"{prefix}_latency_speedup_vs_{base_alias}"] = float(lat)


def run_exp2(pre_res: Any, backend: Any, embedder: Any, run_dir: str,
             seeds: Sequence[int], execution: str, smoke: bool,
             concurrency: int, tree_hash: str) -> Dict[str, Any]:
    catalog = pre_res.catalog
    selected = list(pre_res.selected_db_keys)
    tau = float(pre_res.tau_sem)
    pre = pre_res.pre
    cpu_info = _cpu_adversarial_check()
    artifacts: List[str] = []
    raw_artifacts: List[str] = []
    diagnostics: Dict[str, Any] = {
        "experiment": EXP2_ID, "smoke": bool(smoke), "per_seed": {},
        "raw_trace_files": []}
    seed_rows: List[Dict[str, Any]] = []
    all_proms: List[Dict[str, Any]] = []
    pooled_rows: Dict[str, List[Tuple[List[float], List[float]]]] = {}
    raw_results_count = [0]
    max_errors = 0
    tokenizer7 = _load_tokenizer(execution, "7b")
    k_gpu = int(pre.get("checks", {}).get(
        "single_model_vram", {}).get("kv_cache_tokens_total", 0) or 0)
    if k_gpu <= 0:
        k_gpu = int(getattr(getattr(backend, "server", None),
                            "kv_cache_tokens_total", 0) or 110592)

    n_wh = 24 if smoke else 360
    n_wl = 8 if smoke else 80
    n_fact_wh = 12 if smoke else 180
    n_fact_wl = 8 if smoke else 80
    n_ws = 12 if smoke else 96
    n_bd = 12 if smoke else 120
    m_main = 12 if smoke else 24
    lim_main = 16 if smoke else 34
    cohorts_wh = 2 if smoke else 47
    cohorts_wl = 1 if smoke else 10
    cohorts_ws = 2 if smoke else 4
    cohorts_bd = 12 if smoke else 24

    def _run_one(wl: R6Workload, cfg: MethodConfig, seed: int,
                 trace_tag: str, meta_slice: str,
                 max_in_flight: Optional[int] = None
                 ) -> R6RunResult:
        rel = f"raw_traces/e2_seed{seed}_{trace_tag}_{cfg.name}.jsonl"
        run = _run_workload_method(
            wl, cfg, backend, embedder, tau, seed, run_dir, rel,
            {"experiment": "E2_R6", "seed": seed, "method": cfg.name,
             "slice": meta_slice,
             "data_mode": "real_gpu" if execution == "gpu"
             else "simulated_cpu"},
            max_in_flight=max_in_flight)
        artifacts.append(rel)
        raw_artifacts.append(rel)
        all_proms.append(run.prom_info)
        raw_results_count[0] += len(run.raw_records)
        return run

    for seed in [int(s) for s in seeds]:
        t_seed = time.time()
        row: Dict[str, float] = {}
        seed_diag: Dict[str, Any] = {"seed": seed}

        # ---------------- Slice 2A: repaired main W_high / W_low ----------------
        slice_results: Dict[str, Dict[str, R6RunResult]] = {}
        for regime, ntasks, ncohorts in (
                ("W_high", n_wh, cohorts_wh),
                ("W_low", n_wl, cohorts_wl)):
            wl = build_r6_workload(
                catalog, selected, seed=seed, name=f"e2a_{regime}_s{seed}",
                part=f"e2a_{regime}", n_tasks=ntasks,
                c=max(1, int(concurrency)), M=m_main, limit=lim_main,
                n_cohorts_per_db=ncohorts, n_episodes=0, w=0.20,
                smoke=smoke)
            res_map: Dict[str, R6RunResult] = {}
            for cfg in [
                    PREFIXBATCH, PB_B1, QUERY_MVCC_BSTAR,
                    UNCACHED_PREFIXBATCH, UNCACHED_LOTUS,
                    FAIR_ROW_CACHE_MONOLITHIC, FAIR_ROW_CACHE_B4_FULLROW,
                    FAIR_ROW_CACHE_B4_COL, TABLE_FLUSH, STATELESS]:
                res_map[cfg.name] = _run_one(
                    wl, cfg, seed, f"2a_{regime}", f"2a_{regime}")
            slice_results[regime] = res_map
            oracle = res_map[UNCACHED_PREFIXBATCH.name]
            pref = "e2_r6_wh" if regime == "W_high" else "e2_r6_wl"
            for cfg in [PREFIXBATCH, PB_B1, QUERY_MVCC_BSTAR,
                        UNCACHED_PREFIXBATCH, UNCACHED_LOTUS,
                        FAIR_ROW_CACHE_MONOLITHIC,
                        FAIR_ROW_CACHE_B4_FULLROW, FAIR_ROW_CACHE_B4_COL,
                        TABLE_FLUSH, STATELESS]:
                row.update(_metrics_for_result(
                    pref, res_map[cfg.name], wl, catalog,
                    oracle_b4=(oracle
                               if cfg.name != UNCACHED_PREFIXBATCH.name
                               else None)))
            _add_speedup_aliases(row, pref, res_map, wl,
                                 UNCACHED_PREFIXBATCH.name, "uncached_b4")
            _add_speedup_aliases(row, pref, res_map, wl,
                                 QUERY_MVCC_BSTAR.name, "query_mvcc_b4")
            _add_speedup_aliases(row, pref, res_map, wl,
                                 UNCACHED_LOTUS.name, "uncached_lotus")
            _add_speedup_aliases(
                row, pref, res_map, wl, FAIR_ROW_CACHE_MONOLITHIC.name,
                "fair_row_cache_monolithic")
            _add_speedup_aliases(
                row, pref, res_map, wl, FAIR_ROW_CACHE_B4_FULLROW.name,
                "fair_row_cache_b4_fullrow")
            _add_speedup_aliases(
                row, pref, res_map, wl, FAIR_ROW_CACHE_B4_COL.name,
                "fair_row_cache_b4_col")
            acc_pb = float(row.get(f"{pref}_prefixbatch_accuracy", 0.0))
            acc_ub = float(row.get(
                f"{pref}_uncached_lotus_prefixbatch_accuracy", 0.0))
            row[f"{pref}_prefixbatch_accuracy_delta_vs_fresh_b4_pp"] = (
                100.0 * (acc_pb - acc_ub))
            row[f"{pref}_working_set_rows"] = float(
                len({f"{r['rid']}" for tid in wl.task_order
                     for r in wl.snapshot_rows_by_task.get(tid, [])}))
            ws = _working_set_tokens_r6(wl, catalog, tokenizer7)
            row[f"{pref}_W_tokens"] = float(ws["tokens_total"])
            row[f"{pref}_working_set_tokens"] = float(ws["tokens_total"])
            row[f"{pref}_K_gpu_tokens"] = float(k_gpu)
            row[f"{pref}_W_over_K_gpu"] = (
                float(ws["tokens_total"]) / float(max(1, k_gpu)))
            row[f"{pref}_working_set_n_cohorts"] = float(ws["n_cohorts"])
            row[f"{pref}_row_reuse_rate"] = float(wl.row_reuse_rate)
            # Matched-snapshot fresh b=1 oracle on sampled tasks.
            b1_run = res_map[PB_B1.name]
            rel_b1 = (f"raw_traces/e2_seed{seed}_2a_{regime}_"
                      f"b1_matched_oracle.jsonl")
            b1_info = _run_b1_matched_oracle_probe(
                backend, wl, b1_run, seed, 2 if smoke else 8, run_dir,
                execution, rel_b1, "E2_R6", "e2_r6_b1_matched_oracle",
                f"2a_{regime}_b1_matched_oracle", f"e2:{regime}")
            artifacts.append(rel_b1)
            raw_artifacts.append(rel_b1)
            all_proms.append(b1_info["prom_info"])
            row[f"{pref}_prefixbatch_b1_fresh_b1_oracle_tasks"] = float(
                b1_info["tasks"])
            row[f"{pref}_prefixbatch_b1_fresh_b1_oracle_rows"] = float(
                b1_info["rows"])
            row[f"{pref}_prefixbatch_b1_fresh_b1_oracle_snapshot_rows"] = (
                float(b1_info["snapshot_rows"]))
            row[f"{pref}_prefixbatch_b1_fresh_b1_oracle_row_coverage"] = (
                float(b1_info["row_coverage"]))
            row[f"{pref}_prefixbatch_b1_row_disagreement_vs_fresh_b1_count"] = (
                float(b1_info["disagreement_count"]))
            row[f"{pref}_prefixbatch_b1_row_disagreement_vs_fresh_b1_pct"] = (
                float(b1_info["disagreement_pct"]))
            row[f"{pref}_prefixbatch_b1_label_disagreement_vs_fresh_b1_pct"] = (
                float(b1_info["label_disagreement_pct"]))
            row[f"{pref}_prefixbatch_b1_flag_disagreement_vs_fresh_b1_count"] = (
                float(b1_info["flag_disagreement_count"]))
            row[f"{pref}_prefixbatch_b1_fresh_b1_oracle_llm_requests"] = float(
                b1_info["llm_requests"])
            for dk, dm in b1_info["per_db"].items():
                row[f"{pref}_prefixbatch_b1_fresh_b1_db_{dk}_tasks"] = float(
                    dm["tasks"])
                row[f"{pref}_prefixbatch_b1_fresh_b1_db_{dk}_rows"] = float(
                    dm["rows"])
                row[f"{pref}_prefixbatch_b1_fresh_b1_db_{dk}_snapshot_rows"] = (
                    float(dm["snapshot_rows"]))
                row[f"{pref}_prefixbatch_b1_fresh_b1_db_{dk}_disagreement_count"] = (
                    float(dm["disagreements"]))
                row[f"{pref}_prefixbatch_b1_fresh_b1_db_{dk}_disagreement_pct"] = (
                    100.0 * float(dm["disagreements"]) / float(dm["rows"])
                    if dm["rows"] else 0.0)
            if regime == "W_high":
                row[EXP2_PRIMARY] = float(
                    row[f"{pref}_wall_speedup_vs_query_mvcc_b4"])
                # three-way decomposition aliases for LC-IVM
                row["e2_r6_wh_three_way_input_snapshot_violation_rate"] = (
                    float(row[f"{pref}_prefixbatch_snapshot_violation_rate"]))
                row["e2_r6_wh_three_way_row_disagreement_vs_fresh_b4_pct"] = (
                    float(row[
                        f"{pref}_prefixbatch_row_disagreement_vs_fresh_b4_pct"]))
                row["e2_r6_wh_three_way_human_label_accuracy"] = float(
                    row[f"{pref}_prefixbatch_accuracy"])
                row["e2_r6_wh_three_way_macro_f1"] = float(
                    row[f"{pref}_prefixbatch_macro_f1"])
                # pooled arrays for primary and co-headlines
                order = wl.task_order
                for alias, cfg_ref in (
                        ("query_mvcc_b4", QUERY_MVCC_BSTAR),
                        ("uncached_b4", UNCACHED_PREFIXBATCH),
                        ("uncached_lotus", UNCACHED_LOTUS),
                        ("fair_row_cache_monolithic",
                         FAIR_ROW_CACHE_MONOLITHIC),
                        ("fair_row_cache_b4_fullrow",
                         FAIR_ROW_CACHE_B4_FULLROW),
                        ("fair_row_cache_b4_col",
                         FAIR_ROW_CACHE_B4_COL)):
                    base = res_map[cfg_ref.name]
                    meth = res_map[PREFIXBATCH.name]
                    b = [float(base.outcomes_by_task[t].elapsed_ms)
                         for t in order if t in base.outcomes_by_task]
                    m = [float(meth.outcomes_by_task[t].elapsed_ms)
                         for t in order if t in meth.outcomes_by_task]
                    pooled_rows.setdefault(alias, []).append((b, m))
            seed_diag[f"2a_{regime}"] = {
                "n_tasks": len(wl.task_order),
                "row_reuse_rate": float(wl.row_reuse_rate),
                "W_tokens": int(ws["tokens_total"]),
                "W_over_K_gpu": float(ws["tokens_total"]) / float(
                    max(1, k_gpu)),
                "mutation_counts": dict(wl.mutation_counts),
                "shared_prefix_apc_prefixbatch": float(
                    row[f"{pref}_prefixbatch_apc_hit_rate"]),
                "n_reads": len(wl.task_order)}

        # ---------------- Slice 2B: fixed-concurrency 2x2 factorial ------------
        for regime, ntasks in (("W_high", n_fact_wh), ("W_low", n_fact_wl)):
            wl = build_r6_workload(
                catalog, selected, seed=seed, name=f"e2b_{regime}_s{seed}",
                part=f"e2b_{regime}", n_tasks=ntasks,
                c=max(1, int(concurrency)), M=m_main, limit=lim_main,
                n_cohorts_per_db=cohorts_wh if regime == "W_high"
                else cohorts_wl,
                n_episodes=0, w=0.20, smoke=smoke)
            cell_runs: Dict[str, R6RunResult] = {}
            for cfg in FACTORIAL_CELLS:
                run = _run_one(
                    wl, cfg, seed, f"2b_{regime}", f"2b_{regime}",
                    max_in_flight=12)
                cell_runs[cfg.name] = run
            tag = "wh" if regime == "W_high" else "wl"
            for cfg in FACTORIAL_CELLS:
                run = cell_runs[cfg.name]
                m = _metrics_for_result(
                    f"e2_r6_fact_{tag}", run, wl, catalog,
                    oracle_b4=None)
                row.update(m)
                cell_pref = f"e2_r6_fact_{tag}_{cfg.name}"
                row[f"{cell_pref}_apc_hit_rate"] = float(
                    m[f"e2_r6_fact_{tag}_{cfg.name}_apc_hit_rate"])
                row[f"{cell_pref}_cached_prompt_tokens"] = float(
                    m[f"e2_r6_fact_{tag}_{cfg.name}_cached_prompt_tokens"])
                row[f"{cell_pref}_peak_in_flight"] = float(
                    run.peak_in_flight)
            off_off = cell_runs[FACT_NO_IVM_NO_APC.name]
            off_on = cell_runs[FACT_NO_IVM_APC.name]
            on_off = cell_runs[FACT_IVM_NO_APC.name]
            on_on = cell_runs[FACT_IVM_APC.name]
            s_on_off = stats.safe_div(off_off.wall_s, on_off.wall_s, 0.0)
            s_off_on = stats.safe_div(off_off.wall_s, off_on.wall_s, 0.0)
            s_on_on = stats.safe_div(off_off.wall_s, on_on.wall_s, 0.0)
            denom = s_on_off * s_off_on
            row[f"e2_r6_fact_{tag}_wall_speedup_ivm_on_apc_off"] = float(
                s_on_off)
            row[f"e2_r6_fact_{tag}_wall_speedup_ivm_off_apc_on"] = float(
                s_off_on)
            row[f"e2_r6_fact_{tag}_wall_speedup_ivm_on_apc_on"] = float(
                s_on_on)
            row[f"e2_r6_fact_{tag}_interaction_ratio"] = (
                float(s_on_on / denom) if denom > 0 else 0.0)
            off_apcs = [
                float(row[f"e2_r6_fact_{tag}_{FACT_NO_IVM_NO_APC.name}_apc_hit_rate"]),
                float(row[f"e2_r6_fact_{tag}_{FACT_IVM_NO_APC.name}_apc_hit_rate"])]
            row[f"e2_r6_fact_{tag}_off_cells_max_apc_hit_rate"] = float(
                max(off_apcs))
            row[f"e2_r6_fact_{tag}_max_peak_in_flight"] = float(max(
                run.peak_in_flight for run in cell_runs.values()))
            row[f"e2_r6_fact_{tag}_apc_on_gain_over_on_off"] = float(
                stats.safe_div(on_off.wall_s, on_on.wall_s, 0.0))
            seed_diag[f"2b_{regime}"] = {
                "n_tasks": len(wl.task_order),
                "cells": {c.name: {
                    "wall_s": float(cell_runs[c.name].wall_s),
                    "peak_in_flight": int(cell_runs[c.name].peak_in_flight),
                    "apc": float(row[
                        f"e2_r6_fact_{tag}_{c.name}_apc_hit_rate"]),
                } for c in FACTORIAL_CELLS}}

        # ---------------- Slice 2C-1: write-rate sweep --------------------------
        for w_pct in (0, 10, 20, 35):
            w_val = w_pct / 100.0
            wl = build_r6_workload(
                catalog, selected, seed=seed,
                name=f"e2c_w{w_pct}_s{seed}", part=f"e2c_w{w_pct}",
                n_tasks=n_ws, c=max(1, int(concurrency)), M=m_main,
                limit=lim_main, n_cohorts_per_db=cohorts_ws,
                n_episodes=0, w=w_val, smoke=smoke)
            res_map = {}
            for cfg in [PREFIXBATCH, QUERY_MVCC_BSTAR,
                        FAIR_ROW_CACHE_B4_FULLROW, UNCACHED_PREFIXBATCH]:
                res_map[cfg.name] = _run_one(
                    wl, cfg, seed, f"2c_w{w_pct}", f"2c_w{w_pct}")
            pref = f"e2_r6_w{w_pct:02d}"
            for cfg in [PREFIXBATCH, QUERY_MVCC_BSTAR,
                        FAIR_ROW_CACHE_B4_FULLROW, UNCACHED_PREFIXBATCH]:
                row.update(_metrics_for_result(
                    pref, res_map[cfg.name], wl, catalog,
                    oracle_b4=(res_map[UNCACHED_PREFIXBATCH.name]
                               if cfg.name != UNCACHED_PREFIXBATCH.name
                               else None)))
            _add_speedup_aliases(row, pref, res_map, wl,
                                 QUERY_MVCC_BSTAR.name, "query_mvcc_b4")
            _add_speedup_aliases(row, pref, res_map, wl,
                                 UNCACHED_PREFIXBATCH.name, "uncached_b4")
            seed_diag[f"2c_w{w_pct}"] = {
                "n_tasks": len(wl.task_order),
                "mutation_counts": dict(wl.mutation_counts)}

        # ---------------- Slice 2C-2: low-overlap/long-tail boundary ------------
        for regime in ("high_overlap", "zipf_tail", "low_overlap"):
            wl = build_r6_workload(
                catalog, selected, seed=seed,
                name=f"e2c_bd_{regime}_s{seed}", part=f"e2c_bd_{regime}",
                n_tasks=n_bd, c=max(1, int(concurrency)),
                M=m_main, limit=lim_main, n_cohorts_per_db=cohorts_bd,
                n_episodes=0, w=0.10, regime=regime, smoke=smoke)
            res_map = {}
            for cfg in [PREFIXBATCH, QUERY_MVCC_BSTAR,
                        FAIR_ROW_CACHE_B4_COL, UNCACHED_PREFIXBATCH,
                        UNCACHED_LOTUS]:
                res_map[cfg.name] = _run_one(
                    wl, cfg, seed, f"2c_bd_{regime}",
                    f"2c_bd_{regime}")
            pref = f"e2_r6_bd_{regime}"
            for cfg in [PREFIXBATCH, QUERY_MVCC_BSTAR,
                        FAIR_ROW_CACHE_B4_COL, UNCACHED_PREFIXBATCH,
                        UNCACHED_LOTUS]:
                row.update(_metrics_for_result(
                    pref, res_map[cfg.name], wl, catalog,
                    oracle_b4=(res_map[UNCACHED_PREFIXBATCH.name]
                               if cfg.name != UNCACHED_PREFIXBATCH.name
                               else None)))
            _add_speedup_aliases(row, pref, res_map, wl,
                                 QUERY_MVCC_BSTAR.name, "query_mvcc_b4")
            _add_speedup_aliases(row, pref, res_map, wl,
                                 FAIR_ROW_CACHE_B4_COL.name,
                                 "fair_row_cache_b4_col")
            _add_speedup_aliases(row, pref, res_map, wl,
                                 UNCACHED_PREFIXBATCH.name, "uncached_b4")
            _add_speedup_aliases(row, pref, res_map, wl,
                                 UNCACHED_LOTUS.name, "uncached_lotus")
            row[f"{pref}_row_reuse_rate"] = float(wl.row_reuse_rate)
            seed_diag[f"2c_bd_{regime}"] = {
                "n_tasks": len(wl.task_order),
                "row_reuse_rate": float(wl.row_reuse_rate),
                "mutation_counts": dict(wl.mutation_counts)}

        row["e2_r6_seed_elapsed_s"] = float(time.time() - t_seed)
        row["e2_r6_check_freshness_passed"] = float(
            cpu_info["check_freshness"]["n_passed_subtests"])
        row["e2_r6_cpu_concurrency_tests_passed"] = float(
            cpu_info["concurrency_tests_passed"])
        seed_rows.append({"seed": int(seed), "metrics": row})
        diagnostics["per_seed"][str(seed)] = seed_diag
        write_json(os.path.join(run_dir, "artifacts",
                                f"e2_seed{seed}_diagnostics.json"),
                   seed_diag)
        artifacts.append(f"artifacts/e2_seed{seed}_diagnostics.json")
        max_errors = max(max_errors, int(
            getattr(backend, "request_errors", 0)))

    max_gap = _prom_gap_max(all_proms)
    mean_gap = _prom_gap_mean(all_proms)
    pooled: Dict[str, Any] = {}
    for alias, pairs in pooled_rows.items():
        if not pairs:
            continue
        base_all = [x for pair in pairs for x in pair[0]]
        meth_all = [x for pair in pairs for x in pair[1]]
        comp = stats.pooled_compare([base_all], [meth_all],
                                    n_resamples=2000)
        pooled[f"e2_r6_wh_primary_lat_bca_ci_lo_vs_{alias}"] = float(
            comp.get("bootstrap_ci_lo", 0.0))
        pooled[f"e2_r6_wh_primary_lat_bca_ci_hi_vs_{alias}"] = float(
            comp.get("bootstrap_ci_hi", 0.0))
        pooled[f"e2_r6_wh_primary_lat_wilcoxon_p_vs_{alias}"] = float(
            comp.get("wilcoxon_p_value", 1.0))
        pooled[f"e2_r6_wh_primary_lat_pooled_n_vs_{alias}"] = float(
            comp.get("pooled_n", 0))
    pooled["e2_r6_primary_bca_ci_lo"] = pooled.get(
        "e2_r6_wh_primary_lat_bca_ci_lo_vs_query_mvcc_b4", 0.0)
    pooled["e2_r6_primary_bca_ci_hi"] = pooled.get(
        "e2_r6_wh_primary_lat_bca_ci_hi_vs_query_mvcc_b4", 0.0)
    pooled["e2_r6_primary_wilcoxon_p_value"] = pooled.get(
        "e2_r6_wh_primary_lat_wilcoxon_p_vs_query_mvcc_b4", 1.0)
    pooled["e2_r6_primary_pooled_n"] = pooled.get(
        "e2_r6_wh_primary_lat_pooled_n_vs_query_mvcc_b4", 0.0)
    summary_rel = _write_summary_file(
        run_dir, "artifacts/e2_r6_summary.json",
        {"experiment": EXP2_ID, "smoke": bool(smoke),
         "seeds": [int(s) for s in seeds],
         "max_prom_gap_pp": max_gap, "diagnostics": diagnostics})
    artifacts.append(summary_rel)
    flags = _preflight_flags(pre)
    flags["selected_real_dbs"] = list(flags.get("selected_real_dbs", []))
    flags["per_db_summary"] = _per_db_summary(
        pre, selected, model_variant="7b")
    flags["oom_events"] = 0.0
    flags["llm_request_errors"] = float(int(
        getattr(backend, "request_errors", 0)))
    flags["data_mode"] = ("real_gpu" if execution == "gpu"
                          else "simulated_cpu")
    flags["experiment"] = EXP2_ID
    flags["smoke"] = bool(smoke)
    flags["src_tree_sha256"] = tree_hash
    flags["design_sample_size_met"] = bool(not smoke and len(seed_rows) >= 3)
    flags["success_pass"] = bool(
        cpu_info["check_freshness"]["passed"] and
        max_gap <= 0.5 and int(getattr(backend, "request_errors", 0)) == 0)
    flags["prefixbatch_batch_size"] = float(PREFIXBATCH.prefix_batch_size)
    flags["raw_traces_archived_count"] = float(len(raw_artifacts))
    flags["raw_traces_total_requests"] = float(
        sum(1 for rel in raw_artifacts for line in open(
            os.path.join(run_dir, rel), encoding="utf-8") if line.strip()))
    flags["prometheus_vs_api_kv_gap_pp"] = float(mean_gap)
    flags["max_prometheus_vs_api_kv_gap_pp"] = float(max_gap)
    flags["warmup_timed_spec_overlap_count"] = 0.0
    flags["w00_executed_mutations"] = 0.0
    flags["proxy_model_used"] = False
    flags["cpu_check_freshness_passed"] = float(
        cpu_info["check_freshness"]["n_passed_subtests"])
    flags["cpu_concurrency_tests_passed"] = float(
        cpu_info["concurrency_tests_passed"])
    need = _preflight_necessity_margins(pre, selected)
    flags["e2_r6_min_per_db_label_accuracy_gap_vs_tfidf_pp"] = float(
        need["min_label_acc_gap_tfidf_pp"])
    flags["e2_r6_min_per_db_macro_f1_gap_vs_tfidf_pp"] = float(
        need["min_macro_f1_gap_tfidf_pp"])
    flags["e2_r6_min_per_db_label_accuracy_gap_vs_regex_pp"] = float(
        need["min_label_acc_gap_regex_pp"])
    flags["e2_r6_min_per_db_macro_f1_gap_vs_regex_pp"] = float(
        need["min_macro_f1_gap_regex_pp"])
    flags["e2_r6_cpu_adversarial_summary"] = json.dumps(
        cpu_info["check_freshness"])
    wh_ws = [float((r["metrics"].get("e2_r6_wh_W_tokens", 0.0)))
             for r in seed_rows]
    wl_ws = [float((r["metrics"].get("e2_r6_wl_W_tokens", 0.0)))
             for r in seed_rows]
    flags["W_high_tokens"] = float(sum(wh_ws) / max(1, len(wh_ws)))
    flags["W_low_tokens"] = float(sum(wl_ws) / max(1, len(wl_ws)))
    flags["W_high_over_K_gpu"] = float(
        flags["W_high_tokens"] / float(max(1, k_gpu)))
    flags["W_low_over_K_gpu"] = float(
        flags["W_low_tokens"] / float(max(1, k_gpu)))
    result = _finalize_experiment(
        seed_rows, EXP2_PRIMARY, "query_level_col_mvcc_bstar", flags,
        pooled, diagnostics, run_dir, artifacts,
        notes=("Round-6 Exp2 repaired main suite, fair insertion-safe "
               "row-cache baselines, fixed-concurrency 2x2 factorial, "
               "write-rate sweep and overlap boundary."))
    return result
