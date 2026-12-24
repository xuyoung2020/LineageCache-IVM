"""E2 Part C1: real-GPU S1 streaming prefix-collapse & S2 override-debt curves."""

from __future__ import annotations

import copy
import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .models import ProbeRequest, RowRecord, TaskPlan, estimate_tokens
from .prompts import (SYSTEM_PROMPT, canonical_output, full_prompt,
                      make_synthesis, parse_row_map, probe_rows_with_retry,
                      resolve_theme_label)
from .semantics import combine_label
from .workload import (SQL_TEMPLATE, cohort_name, flag_rule_text,
                       make_paraphrases, make_text_mutation,
                       make_attribute_flip_mutation, apply_mutation_to_state,
                       _row_fields, _runtime_row, _donor_for_semantic)


def _prom_take(backend: Any, prom0: Optional[Tuple[float, float]]
               ) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    prom1 = backend.prom_prefix_cache()
    raw = backend.take_raw_log()
    h0, q0 = prom0 if prom0 is not None else (0.0, 0.0)
    h1, q1 = prom1
    api_p = sum(int(r.get("prompt_tokens", 0)) for r in raw)
    api_c = sum(int(r.get("cached_tokens", 0)) for r in raw)
    api_ratio = (float(api_c) / api_p) if api_p > 0 else 0.0
    prom_ratio = ((h1 - h0) / (q1 - q0)) if (q1 - q0) > 0 else 0.0
    gap_pp = abs(api_ratio - prom_ratio) * 100.0
    return {"api_ratio": api_ratio, "prom_ratio": prom_ratio,
            "gap_pp": gap_pp, "api_prompt_tokens": api_p,
            "api_cached_tokens": api_c}, raw


def _write_raw(run_dir: str, rel: str, records: Sequence[Dict[str, Any]],
               meta: Dict[str, Any]) -> None:
    path = os.path.join(run_dir, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            rec = dict(r)
            rec.update(meta)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _pad_note(base: str, target_chars: int, filler: str) -> str:
    s = base
    while len(s) < target_chars:
        s += filler
    return s[:max(len(base), target_chars)]


def _make_task_from_rows(ds: Any, rows_serial: Sequence[Dict[str, Any]],
                         spec_id: str, task_id: str, query_text: str,
                         part: str) -> TaskPlan:
    return TaskPlan(
        task_id=task_id, spec_id=spec_id, db_key=ds.key,
        query_text=query_text, sql_template=SQL_TEMPLATE,
        partition=0, limit=len(rows_serial),
        label_question=ds.label_question, unit_name=ds.unit_name,
        allowed_labels=tuple(ds.allowed_labels),
        positive_label=ds.positive_label,
        flag_rule=flag_rule_text(ds.positive_label), phase="s1",
        part=part)


def _build_s1_cohorts(catalog: Any, selected_keys: Sequence[str], seed: int,
                      M: int, n_cohorts: int) -> List[Dict[str, Any]]:
    cohorts: List[Dict[str, Any]] = []
    for ci in range(n_cohorts):
        key = selected_keys[ci % len(selected_keys)]
        ds = catalog.dbs[key]
        active = sorted(ds.active_rows, key=lambda r: int(r.rid))
        start = (seed * 31 + ci * 113) % max(1, len(active) - M)
        base = [copy.deepcopy(active[(start + j) % len(active)])
                for j in range(M)]
        # ensure distinct rids
        uniq = []
        seen = set()
        cur = start
        while len(uniq) < M and len(seen) < len(active):
            r = active[cur % len(active)]
            cur += 1
            if int(r.rid) in seen:
                continue
            seen.add(int(r.rid))
            uniq.append(copy.deepcopy(r))
        base = sorted(uniq, key=lambda r: int(r.rid))
        state = {int(r.rid): _row_fields(r, 0) for r in base}
        name_idx = 11000 + ci + seed * 3
        cname = cohort_name(name_idx, ds.unit_name)
        paras = make_paraphrases(cname, ds.unit_name, ds.predicate_phrase)
        cohorts.append({
            "ci": ci, "db_key": key, "ds": ds, "state": state,
            "paras": paras, "query_text": paras[0],
            "rids": sorted(state.keys()),
        })
    return cohorts


def _s1_prompt(catalog: Any, cohort: Dict[str, Any]) -> Tuple[str, str]:
    ds = cohort["ds"]
    st = cohort["state"]
    rids = sorted(st.keys())
    rows_serial = [_runtime_row(st[r]) for r in rids]
    task = _make_task_from_rows(ds, rows_serial, f"s1:{ds.key}",
                                f"s1:{ds.key}:{cohort['ci']}",
                                cohort["query_text"], "E2_S1")
    return full_prompt(task, rows_serial)


def run_s1_s2(catalog: Any, selected_keys: Sequence[str], backend: Any,
              seed: int, smoke: bool, concurrency: int, run_dir: str,
              tokenizer: Any = None) -> Dict[str, Any]:
    metrics: Dict[str, float] = {}
    artifacts: List[str] = []
    diag: Dict[str, Any] = {"s1": {}, "s2": {}, "prom_gaps": []}
    all_gap = 0.0
    rng_base = random.Random(seed * 65537 + 17)

    # ---------------- S1: true streaming prefix collapse ---------------------
    n_q_s1 = 8 if smoke else 36
    M_s1 = 6 if smoke else 24
    n_coh_s1 = 2 if smoke else 4
    s1_cohorts = _build_s1_cohorts(catalog, selected_keys, seed, M_s1,
                                   n_coh_s1)
    donors_by_key = {k: list(catalog.dbs[k].donor_rows) for k in selected_keys}
    for u in (0, 10, 30, 50):
        # fresh cohort states per u so schedules are independent
        cohorts = _build_s1_cohorts(catalog, selected_keys, seed + u * 7,
                                    M_s1, n_coh_s1)
        salt = f"lcivm:e2:s1:u{u}:seed{seed}"
        backend.take_raw_log()
        prom0 = backend.prom_prefix_cache()
        rng = random.Random(seed * 7919 + u * 131)
        ttfts: List[float] = []
        totals: List[float] = []
        cached_list: List[int] = []
        prompt_list: List[int] = []
        muts_exec = 0
        event_order = [i % n_coh_s1 for i in range(n_q_s1)]
        rng.shuffle(event_order)
        # ensure interleaved cohorts, avoid long runs
        for i in range(n_q_s1):
            ci = event_order[i]
            coh = cohorts[ci]
            ds = coh["ds"]
            st = coh["state"]
            do_write = (u > 0) and (rng.random() < (u / 100.0))
            if do_write:
                rids = sorted(st.keys())
                front_n = max(1, len(rids) // 2)
                rid = rids[rng.randrange(front_n)]
                tick = u * 100 + i
                if rng.random() < 0.5:
                    mut = make_attribute_flip_mutation(
                        ds.key, st, 0, rid, tick)
                else:
                    donor = _donor_for_semantic(
                        donors_by_key[ds.key], st[rid].get("semantic", ""), rng)
                    mut = make_text_mutation(ds.key, st, 0, rid,
                                             donor.label, donor, tick)
                apply_mutation_to_state(st, mut)
                muts_exec += 1
            system, user = _s1_prompt(catalog, coh)
            req = ProbeRequest(
                prompt=user, system=system, kind="full", max_tokens=256,
                temperature=0.0, salt=salt,
                meta={"method": "s1_monolithic", "task_id": f"s1:{seed}:u{u}:q{i}",
                      "db_key": ds.key, "cohort_id": ci,
                      "update_intensity_pct": u})
            res = backend.probe_stream(req)
            ttft = float(res.ttft_ms) if res.ttft_ms > 0 else float(res.latency_ms)
            ttfts.append(ttft)
            totals.append(float(res.total_ms or res.latency_ms))
            cached_list.append(int(res.cached_tokens))
            prompt_list.append(int(res.prompt_tokens))
        prom_info, raw = _prom_take(backend, prom0)
        rel = f"raw_traces/e2_seed{seed}_S1_u{u}.jsonl"
        _write_raw(run_dir, rel, raw,
                   {"experiment": "E2", "part": "C1_S1", "seed": seed,
                    "update_intensity_pct": u, "method": "s1_monolithic"})
        artifacts.append(rel)
        streamed_frac = (
            float(sum(1 for r in raw if r.get("streamed") is True)) /
            float(len(raw))) if raw else 0.0
        all_gap = max(all_gap, float(prom_info["gap_pp"]))
        api_p = sum(prompt_list)
        api_c = sum(cached_list)
        api_ratio = (float(api_c) / float(api_p)) if api_p > 0 else 0.0
        ttft_arr = np.asarray(ttfts, dtype=np.float64) if ttfts else np.zeros(1)
        total_wall_s = float(sum(totals)) / 1000.0
        qps = (float(n_q_s1) / total_wall_s) if total_wall_s > 0 else 0.0
        p50 = float(np.percentile(ttft_arr, 50))
        p95 = float(np.percentile(ttft_arr, 95))
        mean_ttft = float(np.mean(ttft_arr))
        d = diag["s1"][f"u{u}"] = {
            "n_queries": n_q_s1, "M": M_s1, "n_cohorts": n_coh_s1,
            "api_cached_ratio": api_ratio,
            "prom_cached_ratio": prom_info["prom_ratio"],
            "prom_gap_pp": prom_info["gap_pp"],
            "executed_mutations": int(muts_exec),
            "n_requests": len(raw),
            "ttft_p50_ms": p50, "ttft_p95_ms": p95,
            "ttft_mean_ms": mean_ttft,
            "ttft_min_ms": float(np.min(ttft_arr)),
            "ttft_max_ms": float(np.max(ttft_arr)),
            "throughput_qps": qps,
            "streamed_verified_fraction": streamed_frac,
        }
        metrics[f"s1_streamed_verified_fraction_u{u}"] = float(streamed_frac)
        metrics[f"s1_apc_cached_ratio_u{u}"] = float(api_ratio)
        metrics[f"s1_prom_cached_ratio_u{u}"] = float(prom_info["prom_ratio"])
        metrics[f"s1_ttft_p50_ms_u{u}"] = p50
        metrics[f"s1_ttft_p95_ms_u{u}"] = p95
        metrics[f"s1_ttft_mean_ms_u{u}"] = mean_ttft
        metrics[f"s1_throughput_qps_u{u}"] = qps
        metrics[f"s1_executed_mutations_u{u}"] = float(muts_exec)
        metrics[f"s1_n_queries_u{u}"] = float(n_q_s1)
    metrics["s1_prefix_hit_drop_u0_to_u50_pp"] = 100.0 * (
        metrics.get("s1_apc_cached_ratio_u0", 0.0) -
        metrics.get("s1_apc_cached_ratio_u50", 0.0))
    metrics["s1_prefix_hit_drop_u0_to_u30_pp"] = 100.0 * (
        metrics.get("s1_apc_cached_ratio_u0", 0.0) -
        metrics.get("s1_apc_cached_ratio_u30", 0.0))
    metrics["s1_prefix_hit_drop_u0_to_u10_pp"] = 100.0 * (
        metrics.get("s1_apc_cached_ratio_u0", 0.0) -
        metrics.get("s1_apc_cached_ratio_u10", 0.0))
    metrics["s1_ttft_ratio_u50_over_u0"] = (
        metrics.get("s1_ttft_p50_ms_u50", 0.0) /
        max(1e-9, metrics.get("s1_ttft_p50_ms_u0", 0.0)))
    metrics["s1_ttft_mean_ratio_u50_over_u0"] = (
        metrics.get("s1_ttft_mean_ms_u50", 0.0) /
        max(1e-9, metrics.get("s1_ttft_mean_ms_u0", 0.0)))
    metrics["s1_streamed_verified_fraction"] = min(
        float(metrics.get(f"s1_streamed_verified_fraction_u{u}", 0.0))
        for u in (0, 10, 30, 50))
    metrics["s1_streamed_verified_count"] = float(sum(
        1 for u in (0, 10, 30, 50)
        if float(metrics.get(f"s1_streamed_verified_fraction_u{u}", 0.0)) >= 0.999))

    # ---------------- S2: destructive override debt vs controls -------------
    n_cohorts_s2 = 4 if smoke else 36
    M_s2 = 4 if smoke else 8
    arms = ("destructive", "additive", "clean_rebuild", "tail_insert")
    debts = (0, 20, 40)
    s2_acc_arrays: Dict[str, Dict[str, List[float]]] = {}
    s2_target_tokens: Dict[int, Dict[int, int]] = {}

    def _ptok(text: str) -> int:
        if tokenizer is not None:
            try:
                return len(tokenizer.encode(str(text), add_special_tokens=False))
            except Exception:
                pass
        return int(estimate_tokens(str(text)))

    for debt in debts:
        for arm in arms:
            if debt == 0 and arm != "destructive":
                # identical clean prompts at d=0; mirror destructive metrics
                prev = diag["s2"].get("destructive_d0", {})
                acc = float(prev.get("accuracy", 0.0))
                metrics[f"s2_{arm}_accuracy_d{debt}"] = acc
                metrics[f"s2_{arm}_prompt_tokens_d{debt}"] = float(
                    prev.get("prompt_tokens_mean", 0.0))
                diag["s2"][f"{arm}_d{debt}"] = {
                    "accuracy": acc, "n_rows": int(prev.get("n_rows", 0)),
                    "prompt_tokens_mean": float(prev.get("prompt_tokens_mean", 0.0)),
                    "prom_gap_pp": float(prev.get("prom_gap_pp", 0.0)),
                    "mirrored_from_destructive_d0": True,
                }
                s2_acc_arrays.setdefault(f"{arm}_d{debt}",
                                         list(s2_acc_arrays.get("destructive_d0", [])))
                continue
            salt = f"lcivm:e2:s2:{arm}:d{debt}:seed{seed}"
            backend.take_raw_log()
            prom0 = backend.prom_prefix_cache()
            correct = 0
            total = 0
            prompt_tokens_sum = 0
            reqs: List[ProbeRequest] = []
            meta_rows: List[Tuple[List[Dict[str, Any]], Dict[str, Any],
                                  Any, float]] = []
            cohort_meta: List[Tuple[int, str]] = []
            for qi in range(n_cohorts_s2):
                key = selected_keys[qi % len(selected_keys)]
                ds = catalog.dbs[key]
                active = sorted(ds.active_rows, key=lambda r: int(r.rid))
                start = (seed * 31 + qi * 17) % max(1, len(active) - M_s2)
                base_rows = [copy.deepcopy(active[(start + t) % len(active)])
                             for t in range(M_s2)]
                # ensure unique rid
                seen = set()
                uniq = []
                cur = start
                while len(uniq) < M_s2 and len(seen) < len(active):
                    r = active[cur % len(active)]
                    cur += 1
                    if int(r.rid) in seen:
                        continue
                    seen.add(int(r.rid))
                    uniq.append(copy.deepcopy(r))
                base_rows = sorted(uniq, key=lambda r: int(r.rid))
                state = {int(r.rid): _row_fields(r, 0) for r in base_rows}
                rids = sorted(state.keys(), reverse=True)
                k_aff = 0 if debt <= 0 else max(1, int(round(debt * len(rids) / 100.0)))
                rows_serial: List[Dict[str, Any]] = []
                gold_labels: Dict[str, Any] = {}
                donors = sorted(ds.donor_rows, key=lambda r: int(r.rid))
                rng_qi = random.Random(seed * 99991 + qi * 313 + debt * 17 +
                                       (0 if arm == "destructive" else 5))
                if arm == "tail_insert" and k_aff > 0:
                    # base rows unchanged; add k_aff donor rows at the tail
                    for rid in sorted(state.keys()):
                        rows_serial.append(_runtime_row(state[rid]))
                        gold_labels[str(rid)] = (state[rid]["label"],
                                                 state[rid]["priority"],
                                                 state[rid]["status"])
                    for j in range(k_aff):
                        r0 = state[sorted(state.keys())[0]]
                        donor = _donor_for_semantic(
                            donors, r0.get("semantic", ""), rng_qi)
                        sem = str(donor.hidden.get("semantic", "") or
                                  donor.semantic_class)
                        prio = int(r0.get("priority", 1))
                        lab = combine_label(sem, prio)
                        new_rid = max(state.keys()) + 1 + j
                        new_row = {
                            "rid": new_rid, "text": donor.text,
                            "text2": donor.text2, "detail_text": donor.detail_text,
                            "score": float(r0.get("score", 0.0)),
                            "priority": prio, "status": str(r0.get("status", "active")),
                        }
                        rows_serial.append(new_row)
                        gold_labels[str(new_rid)] = (lab, prio, new_row["status"])
                else:
                    for idx, rid in enumerate(sorted(state.keys())):
                        row = _runtime_row(state[rid])
                        new_lab = str(state[rid]["label"])
                        if idx < k_aff and debt > 0:
                            cur_sem = state[rid].get("semantic", "")
                            donor = _donor_for_semantic(donors, cur_sem, rng_qi)
                            new_sem = str(donor.hidden.get("semantic", "") or
                                          donor.semantic_class)
                            prio = int(state[rid].get("priority", 1))
                            old_lab = str(state[rid]["label"])
                            new_lab = combine_label(new_sem, prio)
                            if arm == "destructive":
                                base_note = (
                                    " | UPDATE: the earlier entry is stale and "
                                    "superseded by a newer edit; the original "
                                    "classification no longer applies. ")
                                target = len(base_note) + 96
                                note = _pad_note(base_note, target,
                                                 "archived update note. ")
                                row["detail_text"] = str(row["detail_text"]) + note
                            elif arm == "additive":
                                base_note = (
                                    " | NOTE: additional supporting observation "
                                    f"recorded; classification remains {old_lab}. ")
                                target = len(
                                    " | UPDATE: the earlier entry is stale and "
                                    "superseded by a newer edit; the original "
                                    "classification no longer applies. ") + 96
                                note = _pad_note(base_note, target,
                                                 "context verified consistent. ")
                                row["detail_text"] = str(row["detail_text"]) + note
                                # additive keeps original classification
                                new_lab = old_lab
                            elif arm == "clean_rebuild":
                                row["text"] = donor.text
                                row["text2"] = donor.text2
                                row["detail_text"] = donor.detail_text
                            else:
                                row["detail_text"] = str(row["detail_text"]) + (
                                    " | NOTE: routine review comment. ")
                        rows_serial.append(row)
                        gold_labels[str(rid)] = (new_lab, row["priority"],
                                                 row["status"])
                cname = cohort_name(
                    12000 + qi + debt * 11 +
                    (0 if arm == "destructive" else 37 +
                     arms.index(arm) * 13), ds.unit_name)
                paras = make_paraphrases(cname, ds.unit_name, ds.predicate_phrase)
                task = _make_task_from_rows(
                    ds, rows_serial, f"s2:{seed}:{arm}:d{debt}:q{qi}",
                    f"s2:{seed}:{arm}:d{debt}:q{qi}", paras[0], "E2_S2")
                system, user = full_prompt(task, rows_serial)
                cur_tok = _ptok(system) + _ptok(user)
                if debt == 0 or arm == "destructive":
                    s2_target_tokens.setdefault(debt, {})[qi] = int(cur_tok)
                else:
                    target = int(s2_target_tokens.get(debt, {}).get(qi, cur_tok))
                    # Length-match every control arm to destructive within <=2%
                    # by appending neutral filler to a row's detail_text.
                    tries = 0
                    while cur_tok < max(1, int(0.992 * target)) and tries < 8:
                        deficit = target - cur_tok
                        filler_unit = " context verified consistent"
                        n_units = max(1, int(deficit / 3.0) + 1)
                        if rows_serial:
                            last = rows_serial[-1]
                            last["detail_text"] = (
                                str(last.get("detail_text", "")) +
                                (" |" + filler_unit * min(n_units, 400)))
                        system, user = full_prompt(task, rows_serial)
                        new_tok = _ptok(system) + _ptok(user)
                        if new_tok <= cur_tok and tries > 0:
                            break
                        cur_tok = new_tok
                        tries += 1
                reqs.append(ProbeRequest(
                    prompt=user, system=system, kind="full", max_tokens=512,
                    temperature=0.0, salt=salt,
                    meta={"method": f"s2_{arm}_d{debt}",
                          "task_id": task.task_id, "db_key": key,
                          "override_debt_pct": debt, "arm": arm}))
                meta_rows.append((rows_serial, gold_labels, task, 0.0))
                cohort_meta.append((qi, f"s2:{seed}:{arm}:d{debt}:q{qi}"))
            # run probes concurrently to keep GPU run time bounded
            outs = backend.probe_many(reqs) if backend is not None else []
            per_cohort_acc: List[float] = []
            for (rows_serial, gold_labels, task, _x), res, (qi, _mid) in zip(meta_rows, outs, cohort_meta):
                prompt_tokens_sum += int(res.prompt_tokens)
                parsed, _summary, _info = parse_row_map(res.text,
                                                        task.allowed_labels)
                # single deterministic retry on missing rows
                missing = [rid_s for rid_s in gold_labels
                           if rid_s not in parsed]
                if missing:
                    missing_rows = [r for r in rows_serial
                                    if str(r["rid"]) in set(missing)]
                    mtask = _make_task_from_rows(
                        catalog.dbs[task.db_key], missing_rows,
                        task.spec_id + ":retry",
                        task.task_id + ":retry", task.query_text, "E2_S2")
                    msys, muser = full_prompt(mtask, missing_rows)
                    res2 = backend.probe(ProbeRequest(
                        prompt=muser, system=msys, kind="full", max_tokens=512,
                        temperature=0.0, salt=salt,
                        meta={"method": f"s2_{arm}_d{debt}",
                              "task_id": task.task_id + ":retry",
                              "db_key": task.db_key, "retry": 1}))
                    prompt_tokens_sum += int(res2.prompt_tokens)
                    p2, _s2, _i2 = parse_row_map(res2.text,
                                                 task.allowed_labels)
                    for k2, v2 in p2.items():
                        if k2 in set(missing) and k2 not in parsed:
                            parsed[k2] = v2
                coh_correct = 0
                coh_total = 0
                for rid_s, (glab, prio, status) in gold_labels.items():
                    total += 1
                    coh_total += 1
                    p = parsed.get(rid_s, {})
                    plab = resolve_theme_label(p.get("label", ""),
                                               task.allowed_labels, prio)
                    pflag = bool((str(plab) == str(task.positive_label) and
                                  int(prio) >= 3) or
                                 str(status) == "critical")
                    gflag = bool((str(glab) == str(task.positive_label) and
                                  int(prio) >= 3) or str(status) == "critical")
                    if plab and plab == str(glab) and pflag == gflag:
                        correct += 1
                        coh_correct += 1
                per_cohort_acc.append(coh_correct / float(max(1, coh_total)))
            prom_info, raw = _prom_take(backend, prom0)
            rel = f"raw_traces/e2_seed{seed}_S2_{arm}_d{debt}.jsonl"
            _write_raw(run_dir, rel, raw,
                       {"experiment": "E2", "part": "C1_S2", "seed": seed,
                        "arm": arm, "override_debt_pct": debt,
                        "method": f"s2_{arm}_d{debt}"})
            artifacts.append(rel)
            all_gap = max(all_gap, float(prom_info["gap_pp"]))
            acc = float(correct) / float(max(1, total))
            metrics[f"s2_{arm}_accuracy_d{debt}"] = acc
            metrics[f"s2_{arm}_prompt_tokens_d{debt}"] = float(
                prompt_tokens_sum) / max(1, len(reqs))
            diag["s2"][f"{arm}_d{debt}"] = {
                "accuracy": acc, "n_rows": total, "n_probes": len(reqs),
                "prompt_tokens_mean": float(prompt_tokens_sum) / max(1, len(reqs)),
                "prom_gap_pp": prom_info["gap_pp"],
            }
            s2_acc_arrays[f"{arm}_d{debt}"] = per_cohort_acc
    # scalar comparisons
    for debt in (20, 40):
        metrics[f"s2_override_debt_penalty_pp_d{debt}"] = 100.0 * (
            metrics.get(f"s2_additive_accuracy_d{debt}", 0.0) -
            metrics.get(f"s2_destructive_accuracy_d{debt}", 0.0))
        metrics[f"s2_clean_rebuild_minus_destructive_pp_d{debt}"] = 100.0 * (
            metrics.get(f"s2_clean_rebuild_accuracy_d{debt}", 0.0) -
            metrics.get(f"s2_destructive_accuracy_d{debt}", 0.0))
        metrics[f"s2_tail_insert_minus_destructive_pp_d{debt}"] = 100.0 * (
            metrics.get(f"s2_tail_insert_accuracy_d{debt}", 0.0) -
            metrics.get(f"s2_destructive_accuracy_d{debt}", 0.0))
        metrics[f"s2_token_length_match_ratio_d{debt}"] = (
            metrics.get(f"s2_additive_prompt_tokens_d{debt}", 0.0) /
            max(1e-9, metrics.get(f"s2_destructive_prompt_tokens_d{debt}", 0.0)))
        metrics[f"s2_clean_token_match_ratio_d{debt}"] = (
            metrics.get(f"s2_clean_rebuild_prompt_tokens_d{debt}", 0.0) /
            max(1e-9, metrics.get(f"s2_destructive_prompt_tokens_d{debt}", 0.0)))
        metrics[f"s2_tail_token_match_ratio_d{debt}"] = (
            metrics.get(f"s2_tail_insert_prompt_tokens_d{debt}", 0.0) /
            max(1e-9, metrics.get(f"s2_destructive_prompt_tokens_d{debt}", 0.0)))
        metrics[f"s2_min_control_token_match_ratio_d{debt}"] = min(
            metrics.get(f"s2_token_length_match_ratio_d{debt}", 0.0),
            metrics.get(f"s2_clean_token_match_ratio_d{debt}", 0.0),
            metrics.get(f"s2_tail_token_match_ratio_d{debt}", 0.0))
    d0 = metrics.get("s2_destructive_accuracy_d0", 0.0)
    for debt in (20, 40):
        metrics[f"s2_destructive_accuracy_drop_from_d0_pp_d{debt}"] = 100.0 * (
            d0 - metrics.get(f"s2_destructive_accuracy_d{debt}", 0.0))
    metrics["s2_monotonic_drop_d0_gt_d20_gt_d40"] = float(
        d0 > metrics.get("s2_destructive_accuracy_d20", 0.0) >
        metrics.get("s2_destructive_accuracy_d40", 0.0))
    metrics["s1s2_prometheus_vs_api_gap_pp"] = float(all_gap)
    diag["prom_gaps"] = [all_gap]
    diag["s2_acc_arrays"] = s2_acc_arrays
    return {"metrics": metrics, "artifacts": artifacts, "diag": diag}
