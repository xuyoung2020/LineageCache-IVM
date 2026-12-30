"""Grounded stateful multi-table queries, mutation traces and gold states.

All row text is real text read from the selected local multi-table SQLite
databases (or the deterministic synthetic fallback used only for CPU smoke).
Hidden semantic axes and gold labels remain on this offline workload/evaluator
side and are never written into runtime SQLite tables or prompts.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field as dc_field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .catalog import Catalog
from .models import (DbSpec, Mutation, QuerySpec, RowRecord, TaskPlan,
                     estimate_tokens)
from .prompts import canonical_output, make_synthesis, structural_signature
from .semantics import combine_label, labels_for_db
from .sqlast import alt_query_template, default_query_template

SQL_TEMPLATE = default_query_template()
ALT_SQL_TEMPLATE = alt_query_template()

_ADJ = [
    "North", "South", "East", "West", "Cedar", "Maple", "Silver", "Copper",
    "Pine", "Granite", "Ocean", "River", "Sunset", "Willow", "Amber", "Coral",
    "Frost", "Golden", "Hazel", "Iron", "Jade", "Kings", "Linden", "Moon",
    "Noble", "Opal", "Pearl", "Quartz", "Redwood", "Sage", "Terra", "Umber",
    "Violet", "White", "Yellow", "Zephyr", "Canyon", "Desert", "Island",
    "Mesa", "Plateau", "Prairie", "Shore", "Summit", "Harbor", "Ridge",
    "Valley", "Grove", "Creek", "Field", "Forest", "Lake", "Meadow", "Bay",
    "Point", "Gate", "Bridge", "Park", "Glen", "Vista", "Sands", "Stone",
    "Hill", "Wood", "Bend", "Coast", "Peak", "Hollow", "Brook", "Heights",
]
_NOUN = [
    "Harbor", "Summit", "Ridge", "Valley", "Grove", "Creek", "Field",
    "Forest", "Lake", "Meadow", "Bay", "Point", "Gate", "Bridge", "Park",
    "Glen", "Vista", "Sands", "Stone", "Hill", "Wood", "Bend", "Coast",
    "Peak", "Hollow", "Brook", "Heights", "Mesa", "Plains", "Shore",
]


def flag_rule_text(positive_label: str) -> str:
    return (
        f'flag is true iff (label == "{positive_label}" and priority >= 3) '
        'or status == "critical"'
    )


def compute_flag(label: str, priority: Any, status: Any,
                 positive_label: str) -> bool:
    try:
        prio = int(priority)
    except Exception:
        prio = 1
    return bool((str(label) == str(positive_label) and prio >= 3)
                or str(status) == "critical")


def gold_assessment(label: str, priority: Any, status: Any,
                    positive_label: str) -> Dict[str, Any]:
    return {"label": str(label),
            "flag": compute_flag(label, priority, status, positive_label)}


def cohort_name(idx: int, unit: str) -> str:
    a = _ADJ[idx % len(_ADJ)]
    n = _NOUN[(idx * 7 + idx // len(_ADJ)) % len(_NOUN)]
    return f"the {a} {n} {unit} cohort"


def make_paraphrases(cohort: str, unit: str, predicate: str = "",
                     variant: str = "timed") -> List[str]:
    core = (f"classify each {unit} with the current rubric and flag each row "
            f"with operational risk")
    if variant == "warmup":
        return [
            f"Initial audit of {cohort}: {core}.",
            f"Pre-run audit of {cohort}: {core}.",
        ]
    return [
        f"Audit {cohort}: {core}.",
        f"Please audit {cohort}: {core}.",
        f"Audit {cohort} now: {core}.",
        f"Audit {cohort} today: {core}.",
    ]


# ---------------------------------------------------------------------------
# Buckets and query specs
# ---------------------------------------------------------------------------

def row_theme(row: RowRecord) -> str:
    sem = str((row.hidden or {}).get("semantic", "") or
              getattr(row, "semantic_class", "") or "")
    if sem:
        return sem
    lab = str(getattr(row, "label", "") or "")
    if lab.endswith("_high") or lab.endswith("_low"):
        return lab.rsplit("_", 1)[0]
    return ""


def row_class4(row: RowRecord) -> str:
    try:
        prio = int((row.meta or {}).get("priority", 1))
    except Exception:
        prio = 1
    return (row_theme(row), "high" if prio >= 3 else "low")


def balanced_order_rows(rows: Sequence[RowRecord]) -> List[RowRecord]:
    """Deterministically round-robin rows across semantic/priority classes."""
    groups: Dict[Tuple[str, str], List[RowRecord]] = {}
    for r in sorted(rows, key=lambda x: int(x.rid)):
        groups.setdefault(row_class4(r), []).append(r)
    for k in groups:
        groups[k].sort(key=lambda x: int(x.rid))
    keys = sorted(groups.keys())
    lens = {k: len(groups[k]) for k in keys}
    idx = {k: 0 for k in keys}
    out: List[RowRecord] = []
    total = sum(lens.values())
    while len(out) < total:
        progressed = False
        for k in keys:
            if idx[k] < lens[k]:
                out.append(groups[k][idx[k]])
                idx[k] += 1
                progressed = True
        if not progressed:
            break
    return out


def balanced_base_rows(rows: Sequence[RowRecord], M: int,
                       start: int = 0) -> List[RowRecord]:
    """Take M distinct rows with balanced semantic/priority classes."""
    ordered = balanced_order_rows(rows)
    n = len(ordered)
    if n == 0 or M <= 0:
        return []
    take = min(int(M), n)
    out: List[RowRecord] = []
    seen = set()
    cur = int(start) % n
    guard = 0
    while len(out) < take and guard < 4 * n:
        r = ordered[cur % n]
        if int(r.rid) not in seen:
            seen.add(int(r.rid))
            out.append(copy.deepcopy(r))
        cur += 1
        guard += 1
    return sorted(out, key=lambda r: int(r.rid))


def binary_balance(rows: Sequence[RowRecord]) -> Dict[str, Any]:
    dist: Dict[str, int] = {}
    for r in rows:
        k = row_theme(r)
        if k:
            dist[k] = dist.get(k, 0) + 1
    n = sum(dist.values())
    if n == 0:
        return {"n": 0, "dist": {}, "shares": {}, "balanced_45_55": False}
    shares = {k: float(v) / float(n) for k, v in dist.items()}
    ok = (len(dist) == 2 and
          all(0.45 <= s <= 0.55 for s in shares.values()))
    return {"n": int(n), "dist": dist, "shares": shares,
            "balanced_45_55": bool(ok)}


def partition_rows(rows: Sequence[RowRecord], M: int,
                   start_bucket: int = 0) -> Tuple[Dict[int, List[RowRecord]],
                                                   Dict[int, int]]:
    """Stratified, balanced bucket partitioning.

    Splits by binary semantic class first (each complete cohort receives
    floor/ceil(M/2) rows from each semantic side) and interleaves priority
    bands within each semantic side.  Every cohort therefore has ~50/50
    binary semantics and ~25% each composed class.
    """
    M = int(M)
    if M <= 0 or not rows:
        return {}, {}
    by_sem: Dict[str, List[RowRecord]] = {}
    for r in sorted(rows, key=lambda x: int(x.rid)):
        by_sem.setdefault(row_theme(r), []).append(r)
    def _prio_order(lst: List[RowRecord]) -> List[RowRecord]:
        hi = [r for r in lst if row_class4(r)[1] == "high"]
        lo = [r for r in lst if row_class4(r)[1] == "low"]
        out: List[RowRecord] = []
        for i in range(max(len(hi), len(lo))):
            if i < len(hi):
                out.append(hi[i])
            if i < len(lo):
                out.append(lo[i])
        return out
    sem_keys = sorted(by_sem.keys())
    if len(sem_keys) < 2:
        ordered = _prio_order(list(rows))
        n_b = len(ordered) // M
        buckets, row_bucket = {}, {int(r.rid): -1 for r in ordered}
        for b in range(n_b):
            chunk = ordered[b * M:(b + 1) * M]
            buckets[start_bucket + b] = chunk
            for r in chunk:
                row_bucket[int(r.rid)] = start_bucket + b
        return buckets, row_bucket
    k0, k1 = sem_keys[0], sem_keys[1]
    ordered_cls = {k0: _prio_order(by_sem[k0]), k1: _prio_order(by_sem[k1])}
    n_b = len(rows) // M
    quotas = []
    for b in range(n_b):
        if M % 2 == 0:
            quotas.append((M // 2, M // 2))
        elif b % 2 == 0:
            quotas.append(((M + 1) // 2, M // 2))
        else:
            quotas.append((M // 2, (M + 1) // 2))
    need0 = sum(q[0] for q in quotas)
    need1 = sum(q[1] for q in quotas)
    while n_b > 0 and (len(ordered_cls[k0]) < need0 or len(ordered_cls[k1]) < need1):
        n_b -= 1
        quotas = quotas[:n_b]
        need0 = sum(q[0] for q in quotas)
        need1 = sum(q[1] for q in quotas)
    buckets: Dict[int, List[RowRecord]] = {}
    row_bucket: Dict[int, int] = {int(r.rid): -1 for r in rows}
    i0 = i1 = 0
    for b in range(n_b):
        q0, q1 = quotas[b]
        c0 = ordered_cls[k0][i0:i0 + q0]
        i0 += q0
        c1 = ordered_cls[k1][i1:i1 + q1]
        i1 += q1
        chunk = sorted(c0 + c1, key=lambda r: int(r.rid))
        bid = start_bucket + b
        buckets[bid] = chunk
        for r in chunk:
            row_bucket[int(r.rid)] = bid
    return buckets, row_bucket


def build_query_spec(spec: DbSpec, spec_id: str, bucket_id: int,
                     bucket_rids: Sequence[int], M: int, name_idx: int,
                     phase: str = "timed", variant: str = "timed",
                     tags: Optional[Dict[str, Any]] = None) -> QuerySpec:
    cname = cohort_name(name_idx, spec.unit_name)
    paras = make_paraphrases(cname, spec.unit_name, spec.predicate_phrase,
                             variant=variant)
    tg = dict(tags or {})
    tg["bucket_rids"] = [int(x) for x in bucket_rids]
    return QuerySpec(
        spec_id=spec_id, db_key=spec.key, sql_template=SQL_TEMPLATE,
        partition=int(bucket_id), limit=int(M), cohort_name=cname,
        paraphrases=paras, label_question=spec.label_question,
        unit_name=spec.unit_name, allowed_labels=tuple(spec.allowed_labels),
        positive_label=spec.positive_label,
        flag_rule=flag_rule_text(spec.positive_label), phase=phase, tags=tg)


def task_from_spec(spec: QuerySpec, query_text: str, task_id: str,
                   part: str, extra_tags: Optional[Dict[str, Any]] = None
                   ) -> TaskPlan:
    tg = dict(spec.tags)
    if extra_tags:
        tg.update(extra_tags)
    return TaskPlan(
        task_id=task_id, spec_id=spec.spec_id, db_key=spec.db_key,
        query_text=query_text, sql_template=spec.sql_template,
        partition=spec.partition, limit=spec.limit,
        label_question=spec.label_question, unit_name=spec.unit_name,
        allowed_labels=tuple(spec.allowed_labels),
        positive_label=spec.positive_label, flag_rule=spec.flag_rule,
        phase=spec.phase, part=part, tags=tg)


def build_dev_query_bundle(catalog: Catalog, db_keys: Sequence[str],
                           M: int = 8, per_db: int = 3,
                           name_offset: int = 500) -> Dict[str, Any]:
    specs: List[QuerySpec] = []
    tasks: List[TaskPlan] = []
    name_idx = name_offset
    for dbi, key in enumerate(db_keys):
        spec = catalog.dbs[key]
        buckets, row_bucket = partition_rows(spec.dev_rows, M)
        ids = sorted(buckets.keys())
        picks = ids[:per_db] if len(ids) <= per_db else [
            ids[(i * len(ids)) // per_db] for i in range(per_db)]
        for bi, bid in enumerate(picks):
            name_idx += 1
            cname = cohort_name(name_idx, spec.unit_name)
            warm_paras = make_paraphrases(cname, spec.unit_name,
                                          spec.predicate_phrase, "warmup")
            paras = make_paraphrases(cname, spec.unit_name,
                                     spec.predicate_phrase, "timed")
            all_paras = [warm_paras[0]] + paras
            qs = QuerySpec(
                spec_id=f"dev41:{key}:b{bid}:s{bi}", db_key=key,
                sql_template=SQL_TEMPLATE, partition=bid, limit=M,
                cohort_name=cname, paraphrases=paras,
                label_question=spec.label_question, unit_name=spec.unit_name,
                allowed_labels=tuple(spec.allowed_labels),
                positive_label=spec.positive_label,
                flag_rule=flag_rule_text(spec.positive_label),
                phase="dev",
                tags={"bucket_rids": [int(r.rid) for r in buckets[bid]],
                      "split": "dev"})
            specs.append(qs)
            for pi, text in enumerate(all_paras):
                tasks.append(task_from_spec(qs, text,
                                            f"dev:{key}:{bi}:{pi}", "dev"))
    return {"specs": specs, "tasks": tasks, "M": M}


# ---------------------------------------------------------------------------
# Gold state simulator (offline only)
# ---------------------------------------------------------------------------

def _row_fields(row: RowRecord, bucket: int) -> Dict[str, Any]:
    meta = row.meta or {}
    return {
        "rid": int(row.rid), "bucket": int(bucket),
        "text": str(row.text), "text2": str(row.text2),
        "detail_text": str(row.detail_text),
        "score": float(meta.get("score", 0.0)),
        "priority": int(meta.get("priority", 1)),
        "status": str(meta.get("status", "active")),
        "updated_at": str(meta.get("updated_at", "2024-01-01 00:00:00")),
        "view_count": int(meta.get("view_count", 0)),
        "semantic": str(row.hidden.get("semantic", "") or row.semantic_class),
        "label": str(row.label),
    }


def _runtime_row(state_row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "rid": int(state_row["rid"]), "text": state_row["text"],
        "text2": state_row["text2"], "detail_text": state_row["detail_text"],
        "score": state_row["score"], "priority": state_row["priority"],
        "status": state_row["status"],
    }


def _gold_serial_row(state_row: Dict[str, Any]) -> Dict[str, Any]:
    r = _runtime_row(state_row)
    r["semantic"] = state_row.get("semantic", "")
    return r


def state_bucket_rids(state: Dict[int, Dict[str, Any]], bucket: int,
                      limit: int) -> List[int]:
    rids = [rid for rid, r in state.items()
            if int(r.get("bucket", -1)) == int(bucket)]
    rids.sort(reverse=True)
    return rids[:int(limit)]


def _recompute_state_label(state_row: Dict[str, Any]) -> None:
    sem = str(state_row.get("semantic", ""))
    if sem:
        state_row["label"] = combine_label(sem, state_row.get("priority", 1))


def gold_output_for_state(state: Dict[int, Dict[str, Any]], bucket: int,
                          limit: int, allowed_labels: Sequence[str],
                          positive_label: str,
                          summary: Optional[str] = None) -> Dict[str, Any]:
    rids = state_bucket_rids(state, bucket, limit)
    rows = [_runtime_row(state[rid]) for rid in rids]
    assessments = {}
    for rid in rids:
        r = state[rid]
        assessments[str(rid)] = gold_assessment(
            r["label"], r["priority"], r["status"], positive_label)
    syn = make_synthesis(assessments, rows, allowed_labels, summary or "")
    return canonical_output(assessments, syn)


def apply_mutation_to_state(state: Dict[int, Dict[str, Any]],
                            mut: Mutation) -> None:
    rid = int(mut.rid)
    if mut.kind == "metadata":
        if rid in state:
            for col in ("updated_at", "view_count"):
                if col in mut.fields:
                    state[rid][col] = mut.fields[col]
    elif mut.kind in ("operational", "attribute"):
        if rid in state:
            for col in ("score", "priority", "status"):
                if col in mut.fields:
                    state[rid][col] = mut.fields[col]
            if "updated_at" in mut.fields:
                state[rid]["updated_at"] = mut.fields["updated_at"]
            _recompute_state_label(state[rid])
    elif mut.kind in ("text", "benign_text"):
        if rid in state:
            for col in ("text", "text2", "detail_text"):
                if col in mut.fields:
                    state[rid][col] = mut.fields[col]
            if mut.extra.get("semantic"):
                state[rid]["semantic"] = str(mut.extra["semantic"])
            if "updated_at" in mut.fields:
                state[rid]["updated_at"] = mut.fields["updated_at"]
            _recompute_state_label(state[rid])
    elif mut.kind == "insert":
        sem = str(mut.extra.get("semantic", "") or "")
        prio = int(mut.fields.get("priority", 1))
        lab = combine_label(sem, prio) if sem else str(mut.new_label)
        state[rid] = {
            "rid": rid, "bucket": int(mut.bucket),
            "text": mut.fields.get("text", ""),
            "text2": mut.fields.get("text2", ""),
            "detail_text": mut.fields.get("detail_text", ""),
            "score": float(mut.fields.get("score", 0.0)),
            "priority": prio,
            "status": str(mut.fields.get("status", "active")),
            "updated_at": str(mut.fields.get("updated_at", "")),
            "view_count": int(mut.fields.get("view_count", 0)),
            "semantic": sem, "label": lab,
        }
    elif mut.kind == "delete":
        state.pop(rid, None)
    else:
        raise ValueError(f"unknown mutation kind {mut.kind}")


def apply_mutations_to_runtime(db: Any, mutations: Sequence[Mutation]) -> None:
    for mut in mutations:
        db.apply_mutation(mut)


# ---------------------------------------------------------------------------
# Mutation constructors
# ---------------------------------------------------------------------------

def _timestamp(idx: int) -> str:
    day = 1 + (idx % 27)
    month = 1 + ((idx // 27) % 12)
    hour = idx % 24
    minute = (idx * 7) % 60
    return f"2025-{month:02d}-{day:02d} {hour:02d}:{minute:02d}:00"


def make_metadata_mutation(db_key: str, state: Dict[int, Dict[str, Any]],
                           bucket: int, target_rids: Sequence[int],
                           tick: int) -> Mutation:
    rid = int(target_rids[0])
    cur = state.get(rid, {})
    fields = {"updated_at": _timestamp(tick + 200),
              "view_count": int(cur.get("view_count", 0)) + 7 + (tick % 5)}
    return Mutation(kind="metadata", db_key=db_key, table="items", rid=rid,
                    bucket=int(bucket), fields=fields,
                    note="unprojected metadata UPDATE")


def make_metadata_mutations(db_key: str, state: Dict[int, Dict[str, Any]],
                            bucket: int, target_rids: Sequence[int],
                            tick: int) -> List[Mutation]:
    out: List[Mutation] = []
    for j, rid in enumerate(target_rids):
        rid = int(rid)
        cur = state.get(rid, {})
        out.append(Mutation(
            kind="metadata", db_key=db_key, table="items", rid=rid,
            bucket=int(bucket),
            fields={"updated_at": _timestamp(tick + 200 + j),
                    "view_count": int(cur.get("view_count", 0)) + 7 + j},
            note="unprojected metadata UPDATE"))
    return out


def make_operational_mutation(db_key: str, state: Dict[int, Dict[str, Any]],
                              bucket: int, rid: int, positive_label: str = "",
                              tick: int = 0) -> Mutation:
    rid = int(rid)
    cur = state[rid]
    prio = int(cur.get("priority", 1))
    if prio >= 3:
        new_priority, new_status = 1, "active"
    else:
        new_priority, new_status = max(3, prio), "critical"
    new_score = float(cur.get("score", 0.0)) + 1.5 + (tick % 3)
    fields = {"score": new_score, "priority": int(new_priority),
              "status": new_status, "updated_at": _timestamp(tick + 100)}
    return Mutation(kind="operational", db_key=db_key, table="items",
                    rid=rid, bucket=int(bucket), fields=fields,
                    note="projected operational/attribute flip UPDATE")


def make_attribute_flip_mutation(db_key: str, state: Dict[int, Dict[str, Any]],
                                 bucket: int, rid: int, tick: int = 0
                                 ) -> Mutation:
    return make_operational_mutation(db_key, state, bucket, rid, "", tick)


def make_text_mutation(db_key: str, state: Dict[int, Dict[str, Any]],
                       bucket: int, rid: int, target_label: str,
                       donor: RowRecord, tick: int) -> Mutation:
    rid = int(rid)
    fields = {"text": donor.text, "text2": donor.text2,
              "detail_text": donor.detail_text,
              "updated_at": _timestamp(tick + 150)}
    sem = str(donor.hidden.get("semantic", "") or donor.semantic_class)
    return Mutation(kind="text", db_key=db_key, table="items", rid=rid,
                    bucket=int(bucket), fields=fields,
                    old_label=str(state[rid]["label"]),
                    new_label=str(donor.label),
                    note="real-text UPDATE from held-out donor row",
                    extra={"semantic": sem})


def make_benign_text_mutation(db_key: str, state: Dict[int, Dict[str, Any]],
                              bucket: int, rid: int, tick: int) -> Mutation:
    rid = int(rid)
    cur = state[rid]
    old_detail = str(cur.get("detail_text", ""))
    note = f"audit_note: record re-verified in cycle {int(tick)}"
    new_detail = (old_detail + " | " + note) if old_detail else note
    fields = {"text": str(cur.get("text", "")),
              "text2": str(cur.get("text2", "")),
              "detail_text": new_detail,
              "updated_at": _timestamp(tick + 175)}
    return Mutation(kind="benign_text", db_key=db_key, table="items", rid=rid,
                    bucket=int(bucket), fields=fields,
                    old_label=str(cur.get("label", "")),
                    new_label=str(cur.get("label", "")),
                    note="real-text benign state-preserving UPDATE")


def _donor_for_semantic(donors: Sequence[RowRecord], cur_semantic: str,
                        rng: random.Random) -> RowRecord:
    opposite = [r for r in donors
                if str(r.hidden.get("semantic", "") or r.semantic_class)
                != str(cur_semantic)]
    pool = opposite or list(donors)
    return pool[rng.randrange(len(pool))]


def _donor_for_label(donors: Sequence[RowRecord], want_opposite_of: str,
                     rng: random.Random) -> RowRecord:
    opposite = [r for r in donors if str(r.label) != str(want_opposite_of)]
    pool = opposite or list(donors)
    return pool[rng.randrange(len(pool))]


def make_insert_mutation(db_key: str, donor: RowRecord, bucket: int,
                         new_rid: int, tick: int) -> Mutation:
    meta = donor.meta or {}
    fields = {
        "text": donor.text, "text2": donor.text2,
        "detail_text": donor.detail_text,
        "score": float(meta.get("score", 0.0)),
        "priority": int(meta.get("priority", 3)),
        "status": str(meta.get("status", "active")),
        "updated_at": _timestamp(tick + 300),
        "view_count": int(meta.get("view_count", 0)),
    }
    sem = str(donor.hidden.get("semantic", "") or donor.semantic_class)
    prio = int(fields["priority"])
    return Mutation(kind="insert", db_key=db_key, table="items",
                    rid=int(new_rid), bucket=int(bucket), fields=fields,
                    new_label=combine_label(sem, prio) if sem else str(donor.label),
                    note="SQL INSERT phantom", extra={"semantic": sem})


def make_delete_mutation(db_key: str, state: Dict[int, Dict[str, Any]],
                         rid: int, bucket: int) -> Mutation:
    return Mutation(kind="delete", db_key=db_key, table="items", rid=int(rid),
                    bucket=int(bucket),
                    old_label=str(state.get(int(rid), {}).get("label", "")),
                    note="SQL DELETE")


def _type_plan(n: int) -> List[str]:
    """Interleaved OLTP write mix from the frozen design."""
    if n <= 0:
        return []
    counts = {
        "metadata": int(round(0.20 * n)),
        "benign_text": int(round(0.20 * n)),
        "operational": int(round(0.25 * n)),
        "text": int(round(0.20 * n)),
        "insert": int(round(0.075 * n)),
        "delete": int(round(0.075 * n)),
    }
    for k in ("insert", "delete"):
        if n >= 2 and counts[k] == 0:
            counts[k] = 1
    while sum(counts.values()) > n:
        for k in ("operational", "text", "metadata", "benign_text",
                  "insert", "delete"):
            if counts[k] > 0 and sum(counts.values()) > n:
                counts[k] -= 1
    while sum(counts.values()) < n:
        counts["operational"] += 1
    plan: List[str] = []
    for k, c in counts.items():
        plan.extend([k] * c)
    return plan


# ---------------------------------------------------------------------------
# Trace and scenario containers
# ---------------------------------------------------------------------------

@dataclass
class Wave:
    tasks: List[TaskPlan]
    mutations: List[Mutation] = dc_field(default_factory=list)


@dataclass
class Trace:
    name: str
    seed: int
    part: str
    M: int
    c: int
    w: float
    db_keys: List[str]
    initial_rows_by_db: Dict[str, List[RowRecord]]
    bucket_maps: Dict[str, Dict[int, int]]
    tasks: List[TaskPlan]
    waves: List[Wave]
    warmup_tasks: List[TaskPlan]
    warmup_spec_ids: List[str]
    timed_spec_ids: List[str]
    warmup_timed_spec_overlap_count: int
    gold_outputs: Dict[str, Dict[str, Any]]
    mutations_flat: List[Mutation]
    executed_mutations_expected: int
    spec_meta: Dict[str, Dict[str, Any]] = dc_field(default_factory=dict)
    warmup_timed_cohort_overlap_fraction: float = 0.0
    gold_rows_by_task: Dict[str, List[Dict[str, Any]]] = dc_field(default_factory=dict)
    warmup_cohorts: List[Tuple[str, int]] = dc_field(default_factory=list)
    table_meta: Dict[str, Any] = dc_field(default_factory=dict)

    def all_timed_tasks(self) -> List[TaskPlan]:
        return list(self.tasks)


@dataclass
class PairScenario:
    scenario_id: str
    seed: int
    stratum: str
    db_key: str
    base_rows: List[RowRecord]
    bucket_map: Dict[int, int]
    prime_task: TaskPlan
    post_task: TaskPlan
    mutations: List[Mutation]
    gold_pre: Dict[str, Any]
    gold_post: Dict[str, Any]
    M: int


@dataclass
class DeltaEpisode:
    episode_id: str
    seed: int
    db_key: str
    k: int
    depth: int
    base_rows: List[RowRecord]
    bucket_map: Dict[int, int]
    prime_task: TaskPlan
    advance_task: Optional[TaskPlan]
    post_task: TaskPlan
    stage1_mutations: List[Mutation]
    stage2_mutations: List[Mutation]
    gold_post: Dict[str, Any]
    M: int


@dataclass
class VolCohort:
    cohort_id: str
    seed: int
    db_key: str
    base_rows: List[RowRecord]
    bucket_map: Dict[int, int]
    wave_tasks: List[TaskPlan]
    wave_mutations: List[List[Mutation]]
    gold_outputs: Dict[str, Dict[str, Any]]
    M: int


# ---------------------------------------------------------------------------
# Helpers for balanced multi-DB cohort selection
# ---------------------------------------------------------------------------

def _spaced_indices(n: int, k: int) -> List[int]:
    if k <= 0 or n <= 0:
        return []
    if k >= n:
        return list(range(n))
    return [int((i + 0.5) * n / k) for i in range(k)]


def _split_counts(n: int, k: int) -> List[int]:
    base = n // k
    rem = n % k
    return [base + (1 if i < rem else 0) for i in range(k)]


def _build_cohort_specs(catalog: Catalog, db_keys: Sequence[str], seed: int,
                        n_specs: int, M: int, part: str,
                        name_offset: int) -> Tuple[List[QuerySpec],
                                                   Dict[int, List[RowRecord]],
                                                   Dict[str, Dict[int, List[RowRecord]]]]:
    db_keys = [k for k in db_keys if k in catalog.dbs]
    counts = _split_counts(int(n_specs), max(1, len(db_keys)))
    per_db_specs: Dict[str, List[Tuple[QuerySpec, List[RowRecord]]]] = {}
    for key, want in zip(db_keys, counts):
        spec = catalog.dbs[key]
        buckets, row_bucket = partition_rows(spec.active_rows, M)
        bids = sorted(buckets.keys())
        if want > len(bids):
            raise RuntimeError(
                f"not enough active buckets for {key}: want {want}, have {len(bids)} "
                f"with M={M} active_rows={len(spec.active_rows)}")
        picks = [bids[j] for j in _spaced_indices(len(bids), want)]
        per_db_specs[key] = []
        for bid in picks:
            rids = [int(r.rid) for r in buckets[bid]]
            qs_rids = rids
            per_db_specs[key].append((bid, buckets[bid], qs_rids))
    specs: List[QuerySpec] = []
    bucket_rids_by_db: Dict[str, Dict[int, List[int]]] = {}
    rows_by_db: Dict[str, Dict[int, List[RowRecord]]] = {}
    name_idx = name_offset
    # interleave DBs round-robin
    max_len = max((len(v) for v in per_db_specs.values()), default=0)
    si = 0
    for j in range(max_len):
        for key in db_keys:
            if j >= len(per_db_specs[key]):
                continue
            bid, rows_b, _ = per_db_specs[key][j]
            name_idx += 1
            spec = catalog.dbs[key]
            spec_id = f"{part}:{seed}:s{si}:{key}"
            qs = build_query_spec(spec, spec_id, bid,
                                  [int(r.rid) for r in rows_b], M, name_idx,
                                  phase="timed",
                                  tags={"split": "active", "db_key": key})
            specs.append(qs)
            bucket_rids_by_db.setdefault(key, {})[bid] = [int(r.rid) for r in rows_b]
            rows_by_db.setdefault(key, {})[bid] = rows_b
            si += 1
    return specs, rows_by_db, bucket_rids_by_db


def _selected_rows(rows_by_db: Dict[str, Dict[int, List[RowRecord]]],
                   specs: Sequence[QuerySpec]
                   ) -> Tuple[Dict[str, List[RowRecord]], Dict[str, Dict[int, int]]]:
    wanted: Dict[str, set] = {}
    for qs in specs:
        wanted.setdefault(qs.db_key, set()).add(int(qs.partition))
    init_rows: Dict[str, List[RowRecord]] = {}
    bmaps: Dict[str, Dict[int, int]] = {}
    for key, buckets in rows_by_db.items():
        rows: List[RowRecord] = []
        bm: Dict[int, int] = {}
        for bid in sorted(buckets.keys()):
            if bid not in wanted.get(key, set()):
                continue
            for r in buckets[bid]:
                rows.append(r)
                bm[int(r.rid)] = int(bid)
        rows.sort(key=lambda r: int(r.rid))
        init_rows[key] = rows
        bmaps[key] = bm
    return init_rows, bmaps


# ---------------------------------------------------------------------------
# Trace builder (E1 Part A/A2 and E2 Part A1 write-ratio sweep)
# ---------------------------------------------------------------------------

def build_trace(catalog: Catalog, db_keys: Sequence[str], seed: int,
                n_tasks: int, w: float, M: int = 24, c: int = 6,
                n_specs: int = 16, part: str = "partA",
                name_offset: int = 0, smoke: bool = False,
                warmup_mode: str = "all",
                sync_writes_to_query: bool = False) -> Trace:
    db_keys = [k for k in db_keys if k in catalog.dbs]
    rng = random.Random(seed * 1009 + n_tasks * 31 + int(round(w * 1000)) + M)
    timed_specs, rows_by_db, _ = _build_cohort_specs(
        catalog, db_keys, seed, n_specs, M, part, name_offset)
    n_specs = len(timed_specs)
    if n_tasks and not n_specs:
        raise ValueError("No eligible cohorts. Prepare both databases before running the workload.")
    init_rows, row_bucket_by_db = _selected_rows(rows_by_db, timed_specs)
    spec_map = {qs.spec_id: qs for qs in timed_specs}
    spec_idx = {qs.spec_id: i for i, qs in enumerate(timed_specs)}

    warmup_tasks: List[TaskPlan] = []
    warmup_specs: List[str] = []
    if warmup_mode == "all":
        for i, qs in enumerate(timed_specs):
            wt = task_from_spec(
                qs, qs.paraphrases[0],
                f"warmup:{part}:{seed}:{qs.db_key}:{qs.partition}",
                "warmup", {"warmup_cohort": True})
            warmup_tasks.append(wt)
            warmup_specs.append(f"warmup:{part}:{seed}:{qs.db_key}:{qs.partition}")

    # Interleaved organic multi-agent arrival stream: shuffled rounds over all
    # cohorts so revisits are spread across time (no repeated-prompt blocks).
    tasks: List[TaskPlan] = []
    occ_by_spec: Dict[str, int] = {qs.spec_id: 0 for qs in timed_specs}
    round_idx = 0
    while len(tasks) < int(n_tasks):
        order = list(range(len(timed_specs)))
        random.Random(seed * 7919 + int(round(w * 10000)) + round_idx * 131).shuffle(order)
        for si in order:
            if len(tasks) >= int(n_tasks):
                break
            qs = timed_specs[si]
            occ = occ_by_spec[qs.spec_id]
            occ_by_spec[qs.spec_id] = occ + 1
            text = qs.paraphrases[occ % len(qs.paraphrases)]
            tasks.append(task_from_spec(
                qs, text, f"{part}:{seed}:t{len(tasks):05d}", part,
                {"timed_index": len(tasks), "cohort_index": si}))
        round_idx += 1

    # Gold simulation state per DB (only selected cohort rows live in runtime).
    states: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for key in db_keys:
        spec = catalog.dbs[key]
        st: Dict[int, Dict[str, Any]] = {}
        bmap = row_bucket_by_db.get(key, {})
        for row in init_rows.get(key, []):
            st[int(row.rid)] = _row_fields(row, bmap[int(row.rid)])
        states[key] = st
    next_rid: Dict[str, int] = {
        key: max([int(r.rid) for r in catalog.dbs[key].active_rows] + [0]) + 1
        for key in db_keys}
    donors_by_db = {key: list(catalog.dbs[key].donor_rows) for key in db_keys}

    waves_tasks: List[List[TaskPlan]] = [
        tasks[i:i + c] for i in range(0, len(tasks), c)]
    n_mut = 0 if w <= 0 else max(1, int(round(w * len(tasks))))
    n_mut = min(n_mut, len(tasks))
    type_plan = _type_plan(n_mut)
    random.Random(seed * 104729 + n_mut * 17).shuffle(type_plan)
    positions: List[int] = []
    if n_mut > 0:
        used = set()
        for j in range(n_mut):
            pos = int((j + 0.5) * len(tasks) / n_mut)
            pos = min(len(tasks) - 1, max(0, pos))
            while pos in used and pos + 1 < len(tasks):
                pos += 1
            while pos in used and pos - 1 >= 0:
                pos -= 1
            used.add(pos)
            positions.append(pos)
        positions = sorted(positions)
    pos_by_wave: Dict[int, List[Tuple[int, int]]] = {}
    for j, pos in enumerate(positions):
        pos_by_wave.setdefault(pos // c, []).append((j, pos))

    spec_mut_counts: Dict[str, int] = {qs.spec_id: 0 for qs in timed_specs}
    waves: List[Wave] = []
    gold_outputs: Dict[str, Dict[str, Any]] = {}
    gold_rows_by_task: Dict[str, List[Dict[str, Any]]] = {}
    tick = 0
    for wi, wtasks in enumerate(waves_tasks):
        wmuts: List[Mutation] = []
        for j, pos in pos_by_wave.get(wi, []):
            pref_sid = tasks[pos].spec_id
            chosen_sid = pref_sid
            if not sync_writes_to_query:
                min_cnt = min(spec_mut_counts.values())
                if spec_mut_counts[pref_sid] != min_cnt:
                    for off in range(n_specs):
                        cand = timed_specs[(spec_idx[pref_sid] + off) % n_specs].spec_id
                        if spec_mut_counts[cand] == min_cnt:
                            chosen_sid = cand
                            break
            spec_mut_counts[chosen_sid] += 1
            qs = spec_map[chosen_sid]
            key = qs.db_key
            bucket = qs.partition
            mtype = type_plan[j % len(type_plan)] if type_plan else "metadata"
            st = states[key]
            live_rids = state_bucket_rids(st, bucket, qs.limit)
            if not live_rids:
                continue
            tick += 1
            if mtype == "metadata":
                chosen = live_rids[:2] if len(live_rids) >= 2 else live_rids[:1]
                muts = make_metadata_mutations(key, st, bucket, chosen, tick)
            elif mtype == "operational":
                n_rows = 2 if (tick % 2 == 0 and len(live_rids) >= 2) else 1
                chosen = [live_rids[0]] + ([live_rids[-1]] if n_rows == 2 else [])
                muts = [make_operational_mutation(key, st, bucket, int(rid),
                                                  qs.positive_label, tick)
                        for rid in chosen]
            elif mtype == "benign_text":
                n_rows = 2 if (tick % 2 == 0 and len(live_rids) >= 2) else 1
                chosen = [live_rids[0]] + ([live_rids[-1]] if n_rows == 2 else [])
                muts = [make_benign_text_mutation(key, st, bucket, int(rid), tick)
                        for rid in chosen]
            elif mtype == "text":
                n_rows = 2 if (tick % 2 == 0 and len(live_rids) >= 2) else 1
                chosen = [live_rids[0]] + ([live_rids[-1]] if n_rows == 2 else [])
                muts = []
                for rid in chosen:
                    cur_sem = st[int(rid)].get("semantic", "")
                    donor = _donor_for_semantic(donors_by_db[key], cur_sem, rng)
                    muts.append(make_text_mutation(key, st, bucket, int(rid),
                                                   donor.label, donor, tick))
            elif mtype == "insert":
                donor = donors_by_db[key][rng.randrange(len(donors_by_db[key]))]
                new_rid = next_rid[key]
                next_rid[key] += 1
                muts = [make_insert_mutation(key, donor, bucket, new_rid, tick)]
            else:
                rid = live_rids[-1] if len(live_rids) > 1 else live_rids[0]
                muts = [make_delete_mutation(key, st, rid, bucket)]
            for m in muts:
                apply_mutation_to_state(st, m)
                wmuts.append(m)
        waves.append(Wave(tasks=wtasks, mutations=wmuts))
        for task in wtasks:
            qs = spec_map[task.spec_id]
            ds = catalog.dbs[qs.db_key]
            st = states[qs.db_key]
            gold_outputs[task.task_id] = gold_output_for_state(
                st, qs.partition, qs.limit, ds.allowed_labels,
                ds.positive_label)
            rids = state_bucket_rids(st, qs.partition, qs.limit)
            gold_rows_by_task[task.task_id] = [
                _gold_serial_row(st[rid]) for rid in rids]

    timed_ids = [qs.spec_id for qs in timed_specs]
    warm_texts = {t.query_text for t in warmup_tasks}
    timed_texts = {t.query_text for t in tasks}
    warm_cohorts = sorted({(t.db_key, int(t.partition)) for t in warmup_tasks})
    timed_cohorts = sorted({(t.db_key, int(t.partition)) for t in tasks})
    overlap_spec = len(set(warmup_specs) & set(timed_ids))
    overlap_frac = (
        float(len(set(warm_cohorts) & set(timed_cohorts))) /
        float(max(1, len(timed_cohorts))))
    mutations_flat = [m for wv in waves for m in wv.mutations]
    return Trace(
        name=f"{part}:seed{seed}:w{int(round(w * 100))}",
        seed=seed, part=part, M=M, c=c, w=float(w),
        db_keys=list(db_keys),
        initial_rows_by_db=init_rows,
        bucket_maps=row_bucket_by_db,
        tasks=tasks, waves=waves, warmup_tasks=warmup_tasks,
        warmup_spec_ids=warmup_specs, timed_spec_ids=timed_ids,
        warmup_timed_spec_overlap_count=int(overlap_spec),
        gold_outputs=gold_outputs, mutations_flat=mutations_flat,
        executed_mutations_expected=len(mutations_flat),
        spec_meta={qs.spec_id: {"db_key": qs.db_key,
                                "partition": qs.partition,
                                "limit": qs.limit, "tags": qs.tags,
                                "cohort_name": qs.cohort_name}
                   for qs in timed_specs},
        warmup_timed_cohort_overlap_fraction=float(overlap_frac),
        gold_rows_by_task=gold_rows_by_task,
        warmup_cohorts=warm_cohorts,
        table_meta={"n_cohorts": len(timed_specs), "M": M,
                    "n_tasks": len(tasks), "w": float(w),
                    "warmup_mode": warmup_mode})


# ---------------------------------------------------------------------------
# E1 Part B 6-stratum pair scenarios
# ---------------------------------------------------------------------------

def build_pair_scenarios(catalog: Catalog, db_keys: Sequence[str], seed: int,
                         per_stratum: int = 12, M: int = 12,
                         name_offset: int = 3000) -> List[PairScenario]:
    """Six-stratum pair scenarios with DISTINCT seed-indexed base cohorts.

    Each seed draws its own disjoint slice of non-dev rows per database, so
    the three confirmatory seeds (42, 43, 44) have 0.0% cross-seed prompt-SHA
    overlap across all six strata (pooled n = 3 * 72 = 216 independent pairs).
    """
    db_keys = [k for k in db_keys if k in catalog.dbs]
    strata = ["A", "B-Eq", "C-Txt", "INS", "DEL", "REUSE"]
    seed_idx = int(seed) - 42 if 42 <= int(seed) < 74 else (int(seed) % 32)
    seed_idx = max(0, min(seed_idx, 31))
    out: List[PairScenario] = []
    # Count scenarios per DB (alternating by global scenario ordinal).
    n_scenarios_total = len(strata) * int(per_stratum)
    per_db_scenarios: Dict[str, int] = {k: 0 for k in db_keys}
    for si, stratum in enumerate(strata):
        for j in range(int(per_stratum)):
            key = db_keys[(si * int(per_stratum) + j) % len(db_keys)]
            per_db_scenarios[key] += 1
    # Prepare a balanced, non-dev pool per DB in which consecutive chunks are
    # class-balanced; allocate disjoint seed slices.
    pools: Dict[str, List[RowRecord]] = {}
    slice_start: Dict[str, int] = {}
    for key in db_keys:
        ds = catalog.dbs[key]
        nondev = [r for r in list(ds.active_rows) + list(ds.donor_rows)
                  if int(r.rid) not in {int(x.rid) for x in ds.dev_rows}]
        ordered = balanced_order_rows(nondev)
        pools[key] = ordered
        rows_needed = per_db_scenarios[key] * int(M) + int(M)
        slice_start[key] = int(seed_idx) * int(rows_needed)
        if slice_start[key] + rows_needed > len(ordered):
            # Wrap only if pool is too small (never triggered on real corpora).
            slice_start[key] = (int(seed_idx) * int(rows_needed)) % max(1, len(ordered))
    cursors: Dict[str, int] = {k: slice_start[k] for k in db_keys}
    for si, stratum in enumerate(strata):
        for j in range(int(per_stratum)):
            key = db_keys[(si * int(per_stratum) + j) % len(db_keys)]
            ds = catalog.dbs[key]
            pool = pools[key]
            if not pool:
                raise RuntimeError(f"pair scenario pool empty for {key}")
            nrows = (M - 1) if stratum == "INS" else M
            start = cursors[key]
            cur = start
            base = []
            seen = set()
            guard = 0
            while len(base) < nrows and guard < 4 * len(pool):
                r = pool[cur % len(pool)]
                cur += 1
                guard += 1
                if int(r.rid) in seen:
                    continue
                seen.add(int(r.rid))
                base.append(copy.deepcopy(r))
            cursors[key] = cur
            base = sorted(base, key=lambda r: int(r.rid))
            rng = random.Random(int(seed) * 100003 + si * 1009 + j * 37 + 13)
            bmap = {int(r.rid): 0 for r in base}
            state = {int(r.rid): _row_fields(r, 0) for r in base}
            gold_pre = gold_output_for_state(state, 0, M,
                                             ds.allowed_labels,
                                             ds.positive_label)
            mutations: List[Mutation] = []
            tick = j + si * 50 + int(seed_idx) * 1000
            rids = sorted(state.keys(), reverse=True)
            if stratum == "A":
                mutations.extend(make_metadata_mutations(
                    key, state, 0, [rids[0]], tick))
            elif stratum == "B-Eq":
                mutations.append(make_benign_text_mutation(
                    key, state, 0, int(rids[0]), tick))
            elif stratum == "C-Txt":
                if j % 2 == 0:
                    mutations.append(make_attribute_flip_mutation(
                        key, state, 0, int(rids[0]), tick))
                else:
                    n_rows = 1 if j % 4 == 1 else min(2, len(rids))
                    for rid in rids[:n_rows]:
                        cur_sem = state[int(rid)].get("semantic", "")
                        donor = _donor_for_semantic(ds.donor_rows, cur_sem, rng)
                        mutations.append(make_text_mutation(
                            key, state, 0, int(rid), donor.label, donor, tick))
            elif stratum == "INS":
                donor = ds.donor_rows[rng.randrange(len(ds.donor_rows))]
                new_rid = max(rids) + 1
                mutations.append(make_insert_mutation(
                    key, donor, 0, new_rid, tick))
            elif stratum == "DEL":
                mutations.append(make_delete_mutation(
                    key, state, rids[0], 0))
            else:  # REUSE: distinct SQL template over the same overlapping rows
                pass
            for m in mutations:
                apply_mutation_to_state(state, m)
            gold_post = gold_output_for_state(state, 0, M,
                                              ds.allowed_labels,
                                              ds.positive_label)
            name_idx = (name_offset + int(seed_idx) * 20000 + si * 200 + j)
            cname = (cohort_name(name_idx, ds.unit_name) +
                     f" [seed-{seed}-pair-{si}-{j}]")
            paras = make_paraphrases(cname, ds.unit_name, ds.predicate_phrase)
            spec_id = f"pair:{seed}:{stratum}:{j}"
            sql_t = ALT_SQL_TEMPLATE if stratum == "REUSE" else SQL_TEMPLATE
            qs = QuerySpec(
                spec_id=spec_id, db_key=key, sql_template=sql_t,
                partition=0, limit=limit if (limit := M) else M,
                cohort_name=cname, paraphrases=paras,
                label_question=ds.label_question,
                unit_name=ds.unit_name,
                allowed_labels=tuple(ds.allowed_labels),
                positive_label=ds.positive_label,
                flag_rule=flag_rule_text(ds.positive_label), phase="pair",
                tags={"bucket_rids": [int(r.rid) for r in base],
                      "stratum": stratum, "split": "active",
                      "seed_index": int(seed_idx)})
            prime_task = task_from_spec(qs, paras[0],
                                        f"{spec_id}:prime", "partB",
                                        {"pair_stage": "prime"})
            post_task = task_from_spec(qs, paras[1],
                                       f"{spec_id}:post", "partB",
                                       {"pair_stage": "post",
                                        "stratum": stratum})
            if stratum == "REUSE":
                prime_task.sql_template = ALT_SQL_TEMPLATE
                post_task.sql_template = SQL_TEMPLATE
            out.append(PairScenario(
                scenario_id=spec_id, seed=seed, stratum=stratum,
                db_key=key, base_rows=base, bucket_map=bmap,
                prime_task=prime_task, post_task=post_task,
                mutations=mutations, gold_pre=gold_pre,
                gold_post=gold_post, M=M))
    return out


# ---------------------------------------------------------------------------
# E2 Part B1 partial-staleness episodes
# ---------------------------------------------------------------------------

def build_delta_episodes(catalog: Catalog, db_keys: Sequence[str], seed: int,
                         per_point: int = 30, M: int = 24,
                         ks: Sequence[int] = (1, 2, 3, 6),
                         counts: Optional[Dict[int, int]] = None,
                         name_offset: int = 6000) -> List[DeltaEpisode]:
    rng = random.Random(seed * 104729 + 29)
    out: List[DeltaEpisode] = []
    for ki, k in enumerate(ks):
        n_items = int(counts.get(int(k), per_point)) if counts else int(per_point)
        for j in range(n_items):
            key = db_keys[(ki * max(1, per_point) + j) % len(db_keys)]
            ds = catalog.dbs[key]
            depth = 2 if (k in (1, 2) and j % 2 == 0) else 1
            start = (ki * 211 + j * 37 + int(seed) * 97) % max(1, len(ds.active_rows))
            base = balanced_base_rows(ds.active_rows, M, start=start)
            bmap = {int(r.rid): 0 for r in base}
            state = {int(r.rid): _row_fields(r, 0) for r in base}
            rids = sorted(state.keys(), reverse=True)
            tick = j + ki * 100
            stage1: List[Mutation] = []
            stage2: List[Mutation] = []
            for rid in rids[:k]:
                if rng.random() < 0.5:
                    stage1.append(make_attribute_flip_mutation(
                        key, state, 0, int(rid), tick))
                else:
                    donor = _donor_for_semantic(
                        ds.donor_rows, state[int(rid)].get("semantic", ""), rng)
                    stage1.append(make_text_mutation(
                        key, state, 0, int(rid), donor.label, donor, tick))
            for m in stage1:
                apply_mutation_to_state(state, m)
            if depth == 2:
                stage2_pool = sorted(state.keys(), reverse=True)
                for rid in stage2_pool[:k]:
                    if rng.random() < 0.5:
                        stage2.append(make_attribute_flip_mutation(
                            key, state, 0, int(rid), tick + 200))
                    else:
                        donor = _donor_for_semantic(
                            ds.donor_rows, state[int(rid)].get("semantic", ""), rng)
                        stage2.append(make_text_mutation(
                            key, state, 0, int(rid), donor.label, donor, tick + 200))
                for m in stage2:
                    apply_mutation_to_state(state, m)
            gold_post = gold_output_for_state(state, 0, M,
                                              ds.allowed_labels,
                                              ds.positive_label)
            name_idx = name_offset + ki * 500 + j
            cname = cohort_name(name_idx, ds.unit_name)
            paras = make_paraphrases(cname, ds.unit_name, ds.predicate_phrase)
            spec_id = f"delta:{seed}:k{k}:d{depth}:{j}"
            qs = QuerySpec(
                spec_id=spec_id, db_key=key, sql_template=SQL_TEMPLATE,
                partition=0, limit=M, cohort_name=cname, paraphrases=paras,
                label_question=ds.label_question, unit_name=ds.unit_name,
                allowed_labels=tuple(ds.allowed_labels),
                positive_label=ds.positive_label,
                flag_rule=flag_rule_text(ds.positive_label), phase="delta",
                tags={"bucket_rids": [int(r.rid) for r in base],
                      "delta_k": int(k), "chain_depth": int(depth),
                      "split": "active"})
            prime_task = task_from_spec(qs, paras[0], f"{spec_id}:prime",
                                        "partB1", {"stage": "prime"})
            adv_task = (task_from_spec(qs, paras[1], f"{spec_id}:advance",
                                       "partB1", {"stage": "advance"})
                        if depth == 2 else None)
            post_text = paras[2 % len(paras)] if depth == 2 else paras[1]
            post_task = task_from_spec(qs, post_text, f"{spec_id}:post",
                                       "partB1",
                                       {"stage": "post", "delta_k": int(k),
                                        "chain_depth": int(depth)})
            out.append(DeltaEpisode(
                episode_id=spec_id, seed=seed, db_key=key, k=int(k),
                depth=int(depth), base_rows=base, bucket_map=bmap,
                prime_task=prime_task, advance_task=adv_task,
                post_task=post_task, stage1_mutations=stage1,
                stage2_mutations=stage2, gold_post=gold_post, M=M))
    return out


# ---------------------------------------------------------------------------
# Dev-41 delta-patch validation episodes (preflight only)
# ---------------------------------------------------------------------------

def build_dev_delta_episodes(catalog: Catalog, db_keys: Sequence[str],
                             seed: int = 41, M: int = 8,
                             ks: Sequence[int] = (1, 2, 3),
                             per_db_k: int = 1, name_offset: int = 12000
                             ) -> List[DeltaEpisode]:
    rng = random.Random(seed * 31337 + 7)
    out: List[DeltaEpisode] = []
    for dbi, key in enumerate(db_keys):
        ds = catalog.dbs[key]
        dev = sorted(ds.dev_rows, key=lambda r: int(r.rid))
        for k in ks:
            for j in range(per_db_k):
                start = (dbi * 53 + k * 11 + j * 7) % max(1, len(dev))
                base = balanced_base_rows(dev, min(M, len(dev)), start=start)
                bmap = {int(r.rid): 0 for r in base}
                state = {int(r.rid): _row_fields(r, 0) for r in base}
                rids = sorted(state.keys(), reverse=True)
                tick = 700 + k * 10 + j
                stage1: List[Mutation] = []
                for rid in rids[:k]:
                    if rng.random() < 0.5:
                        stage1.append(make_attribute_flip_mutation(
                            key, state, 0, int(rid), tick))
                    else:
                        donor = _donor_for_semantic(
                            ds.donor_rows, state[int(rid)].get("semantic", ""), rng)
                        stage1.append(make_text_mutation(
                            key, state, 0, int(rid), donor.label, donor, tick))
                for m in stage1:
                    apply_mutation_to_state(state, m)
                gold_post = gold_output_for_state(
                    state, 0, len(base), ds.allowed_labels, ds.positive_label)
                name_idx = name_offset + dbi * 100 + k * 10 + j
                cname = cohort_name(name_idx, ds.unit_name)
                paras = make_paraphrases(cname, ds.unit_name, ds.predicate_phrase)
                spec_id = f"devdelta:{seed}:{key}:k{k}:{j}"
                qs = QuerySpec(
                    spec_id=spec_id, db_key=key, sql_template=SQL_TEMPLATE,
                    partition=0, limit=len(base), cohort_name=cname,
                    paraphrases=paras, label_question=ds.label_question,
                    unit_name=ds.unit_name,
                    allowed_labels=tuple(ds.allowed_labels),
                    positive_label=ds.positive_label,
                    flag_rule=flag_rule_text(ds.positive_label),
                    phase="devdelta",
                    tags={"bucket_rids": [int(r.rid) for r in base],
                          "split": "dev", "delta_k": int(k)})
                prime_task = task_from_spec(qs, paras[0],
                                            f"{spec_id}:prime", "preflight")
                post_task = task_from_spec(qs, paras[1],
                                           f"{spec_id}:post", "preflight",
                                           {"delta_k": int(k)})
                out.append(DeltaEpisode(
                    episode_id=spec_id, seed=seed, db_key=key, k=int(k),
                    depth=1, base_rows=base, bucket_map=bmap,
                    prime_task=prime_task, advance_task=None,
                    post_task=post_task, stage1_mutations=stage1,
                    stage2_mutations=[], gold_post=gold_post, M=len(base)))
    return out


# ---------------------------------------------------------------------------
# E2 Part B2 volatility cohorts
# ---------------------------------------------------------------------------

def build_volatility_cohorts(catalog: Catalog, db_keys: Sequence[str],
                             seed: int, n_queries: int = 30, M: int = 24,
                             name_offset: int = 9000
                             ) -> List[VolCohort]:
    rng = random.Random(seed * 15485863 + 41)
    n_waves = 5 if int(n_queries) >= 15 else 3
    n_cohorts = max(1, int(n_queries) // n_waves)
    out: List[VolCohort] = []
    for ci in range(n_cohorts):
        key = db_keys[ci % len(db_keys)]
        ds = catalog.dbs[key]
        start = (ci * 173 + seed * 19) % max(1, len(ds.active_rows))
        base = balanced_base_rows(ds.active_rows, M, start=start)
        bmap = {int(r.rid): 0 for r in base}
        state = {int(r.rid): _row_fields(r, 0) for r in base}
        hot_rids = sorted(state.keys(), reverse=True)[:6]
        cname = cohort_name(name_offset + ci, ds.unit_name)
        paras = make_paraphrases(cname, ds.unit_name, ds.predicate_phrase)
        wave_tasks: List[TaskPlan] = []
        wave_mutations: List[List[Mutation]] = []
        gold_outputs: Dict[str, Dict[str, Any]] = {}
        for wv in range(n_waves):
            tick = ci * 10 + wv + 1
            muts: List[Mutation] = []
            if wv > 0:
                for j, rid in enumerate(hot_rids):
                    if (j + wv) % 2 == 0:
                        muts.append(make_attribute_flip_mutation(
                            key, state, 0, int(rid), tick + wv * 50))
                    else:
                        donor = _donor_for_semantic(
                            ds.donor_rows, state[int(rid)].get("semantic", ""), rng)
                        muts.append(make_text_mutation(
                            key, state, 0, int(rid), donor.label, donor,
                            tick + wv * 50))
                for m in muts:
                    apply_mutation_to_state(state, m)
            spec_id = f"vol:{seed}:c{ci}:w{wv}"
            qs = QuerySpec(
                spec_id=spec_id, db_key=key, sql_template=SQL_TEMPLATE,
                partition=0, limit=M, cohort_name=cname,
                paraphrases=paras,
                label_question=ds.label_question, unit_name=ds.unit_name,
                allowed_labels=tuple(ds.allowed_labels),
                positive_label=ds.positive_label,
                flag_rule=flag_rule_text(ds.positive_label), phase="vol",
                tags={"bucket_rids": [int(r.rid) for r in base],
                      "vol_wave": wv, "cohort": ci, "split": "active"})
            task = task_from_spec(qs, paras[wv % len(paras)],
                                  f"vol:{seed}:c{ci}:w{wv}:t",
                                  "partB2",
                                  {"cohort": ci, "wave": wv})
            wave_tasks.append(task)
            wave_mutations.append(muts)
            gold_outputs[task.task_id] = gold_output_for_state(
                state, 0, M, ds.allowed_labels, ds.positive_label)
        out.append(VolCohort(
            cohort_id=f"vol:{seed}:c{ci}", seed=seed, db_key=key,
            base_rows=base, bucket_map=bmap, wave_tasks=wave_tasks,
            wave_mutations=wave_mutations, gold_outputs=gold_outputs, M=M))
    return out


# ---------------------------------------------------------------------------
# E2 Part A2 table-level random-write fan-in trace
# ---------------------------------------------------------------------------

def build_a2_trace(catalog: Catalog, db_keys: Sequence[str], seed: int,
                   M: int, n_tasks: int = 30, p_row: float = 0.04,
                   concurrency: int = 6, part: str = "e2_A2",
                   name_offset: int = 4000, smoke: bool = False
                   ) -> Trace:
    """Warm steady-state trace with independent table-level random writes.

    Each write step mutates every row in the underlying table pool
    independently with probability ``p_row``.  A cached cohort of M rows
    therefore remains clean with probability (1-p_row)^M per step, matching
    the theoretical query-level-MVCC clean-hit curve.
    """
    db_keys = [k for k in db_keys if k in catalog.dbs]
    rng = random.Random(seed * 2038074743 + M * 97 + int(p_row * 10000))
    pool_by_db: Dict[str, List[RowRecord]] = {}
    bucket_rows_by_db: Dict[str, Dict[int, List[RowRecord]]] = {}
    bucket_map_by_db: Dict[str, Dict[int, int]] = {}
    specs_by_db: Dict[str, List[QuerySpec]] = {}
    pool_size = (60 if smoke else 360)
    per_db_cohorts = 1 if smoke else 3
    name_idx = name_offset
    pool_ids_by_db: Dict[str, List[int]] = {}
    for dbi, key in enumerate(db_keys):
        ds = catalog.dbs[key]
        all_active = sorted(ds.active_rows, key=lambda r: int(r.rid))
        take = min(len(all_active), pool_size)
        # Balanced per-class spaced draw so the fan-in pool has matched
        # semantic/priority classes per database.
        by_cls: Dict[Tuple[str, str], List[RowRecord]] = {}
        for r in all_active:
            by_cls.setdefault(row_class4(r), []).append(r)
        per_cls = max(1, take // max(1, len(by_cls)))
        pool = []
        for kcls in sorted(by_cls.keys()):
            lst = by_cls[kcls]
            idxs = _spaced_indices(len(lst), min(per_cls, len(lst)))
            pool.extend(copy.deepcopy(lst[i]) for i in idxs)
        pool = sorted(pool, key=lambda r: int(r.rid))
        buckets, row_bucket = partition_rows(pool, M)
        bids = sorted(buckets.keys())
        want = min(per_db_cohorts, len(bids))
        if want <= 0:
            raise RuntimeError(f"A2 pool too small for {key}: M={M}")
        picks = [bids[j] for j in _spaced_indices(len(bids), want)]
        specs_by_db[key] = []
        for bid in picks:
            rows_b = buckets[bid]
            name_idx += 1
            qs = build_query_spec(ds, f"{part}:{seed}:{key}:b{bid}", bid,
                                  [int(r.rid) for r in rows_b], M, name_idx,
                                  phase="a2",
                                  tags={"split": "active", "db_key": key})
            specs_by_db[key].append(qs)
        pool_by_db[key] = pool
        bucket_rows_by_db[key] = buckets
        bucket_map_by_db[key] = row_bucket
        pool_ids_by_db[key] = [int(r.rid) for r in pool]
    # interleave cohorts across DBs
    all_specs: List[QuerySpec] = []
    max_c = max(len(v) for v in specs_by_db.values())
    for j in range(max_c):
        for key in db_keys:
            if j < len(specs_by_db[key]):
                all_specs.append(specs_by_db[key][j])
    if not all_specs:
        raise RuntimeError("A2 produced no cohorts")
    n_cohorts = len(all_specs)
    n_waves = max(1, int(n_tasks) // n_cohorts)
    tasks: List[TaskPlan] = []
    waves: List[Wave] = []
    states: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for key in db_keys:
        st: Dict[int, Dict[str, Any]] = {}
        bmap = bucket_map_by_db.get(key, {})
        for row in pool_by_db.get(key, []):
            st[int(row.rid)] = _row_fields(row, bmap.get(int(row.rid), -1))
        states[key] = st
    donors_by_db = {key: list(catalog.dbs[key].donor_rows) for key in db_keys}
    # warmup primes every cohort once (warm steady-state)
    warmup_tasks: List[TaskPlan] = []
    for ci, qs in enumerate(all_specs):
        warmup_tasks.append(task_from_spec(
            qs, qs.paraphrases[0], f"warmup:{part}:{seed}:{qs.db_key}:{qs.partition}",
            "warmup", {"warmup_cohort": True}))
    gold_outputs: Dict[str, Dict[str, Any]] = {}
    gold_rows_by_task: Dict[str, List[Dict[str, Any]]] = {}
    total_mut = 0
    for wi in range(n_waves):
        wmuts: List[Mutation] = []
        for key in db_keys:
            st = states[key]
            for rid in sorted(pool_ids_by_db.get(key, [])):
                if rng.random() >= p_row:
                    continue
                if rid not in st:
                    continue
                cur = st[rid]
                bucket = int(cur.get("bucket", 0))
                if rng.random() < 0.5:
                    m = make_attribute_flip_mutation(
                        key, st, bucket, rid, wi * 13 + len(wmuts))
                else:
                    donor = _donor_for_semantic(
                        donors_by_db[key], cur.get("semantic", ""), rng)
                    m = make_text_mutation(key, st, bucket, rid,
                                           donor.label, donor,
                                           wi * 17 + len(wmuts))
                apply_mutation_to_state(st, m)
                wmuts.append(m)
        total_mut += len(wmuts)
        wtasks: List[TaskPlan] = []
        for ci, qs in enumerate(all_specs):
            task = task_from_spec(
                qs, qs.paraphrases[wi % len(qs.paraphrases)],
                f"{part}:{seed}:w{wi}:c{ci}", "partA2",
                {"wave": wi, "cohort": ci})
            wtasks.append(task)
            tasks.append(task)
        waves.append(Wave(tasks=wtasks, mutations=wmuts))
        for task in wtasks:
            qs = next(s for s in all_specs if s.db_key == task.db_key and
                      int(s.partition) == int(task.partition))
            ds = catalog.dbs[task.db_key]
            st = states[task.db_key]
            gold_outputs[task.task_id] = gold_output_for_state(
                st, task.partition, task.limit, ds.allowed_labels,
                ds.positive_label)
            rids = state_bucket_rids(st, task.partition, task.limit)
            gold_rows_by_task[task.task_id] = [
                _gold_serial_row(st[r]) for r in rids]
    warm_cohorts = sorted({(t.db_key, int(t.partition)) for t in warmup_tasks})
    timed_cohorts = sorted({(t.db_key, int(t.partition)) for t in tasks})
    overlap_frac = (float(len(set(warm_cohorts) & set(timed_cohorts))) /
                    float(max(1, len(timed_cohorts))))
    init_rows = {key: list(pool_by_db.get(key, [])) for key in db_keys}
    return Trace(
        name=f"{part}:seed{seed}:M{M}", seed=seed, part=part, M=M,
        c=max(1, n_cohorts), w=float(p_row), db_keys=list(db_keys),
        initial_rows_by_db=init_rows, bucket_maps=bucket_map_by_db,
        tasks=tasks, waves=waves, warmup_tasks=warmup_tasks,
        warmup_spec_ids=[t.task_id for t in warmup_tasks],
        timed_spec_ids=[s.spec_id for s in all_specs],
        warmup_timed_spec_overlap_count=len(
            set(s.spec_id for s in all_specs) &
            set(t.tags.get("spec_id", "") for t in warmup_tasks)),
        gold_outputs=gold_outputs,
        mutations_flat=[m for wv in waves for m in wv.mutations],
        executed_mutations_expected=total_mut,
        spec_meta={s.spec_id: {"db_key": s.db_key,
                               "partition": s.partition, "limit": M,
                               "tags": s.tags, "cohort_name": s.cohort_name}
                   for s in all_specs},
        warmup_timed_cohort_overlap_fraction=float(overlap_frac),
        gold_rows_by_task=gold_rows_by_task,
        warmup_cohorts=warm_cohorts,
        table_meta={"p_row": float(p_row), "pool_size_per_db": pool_size,
                    "n_cohorts": n_cohorts,
                    "theoretical_clean_hit_rate": float((1.0 - p_row) ** M),
                    "table_mutations_total": total_mut,
                    "n_waves": n_waves})
