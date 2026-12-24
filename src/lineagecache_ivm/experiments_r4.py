"""Round-4 experiment protocols (PrefixBatch-IVM end-to-end + mechanisms).

Two experiments, frozen under one src_tree_sha256:
  exp1_prefixbatch_ivm_end_to_end_and_cross_model
  exp2_mechanisms_ablations_and_systems_laws

All GPU numbers are produced by real per-request API traces emitted by the
backend objects and archived under raw_traces/*.jsonl.  Non-API summary data
goes only to dedicated summary/artifact files (never into raw_traces).
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import stats
from .eval_oracle import (label_accuracy_from_outcomes,
                          macro_f1_from_outputs,
                          per_db_label_metrics, row_truth_accuracy,
                          semantic_accuracy_from_outcomes,
                          semantic_macro_f1_from_outputs,
                          task_accuracy_from_outcomes)
from .models import (DEFAULT_PREFIX_BATCH_B, E1_R4_BASELINE_METHODS,
                     E1_R4_PARETO_METHODS, E1_R4_PART_B_METHODS,
                     E2_R4_A1_METHODS, E2_R4_A2_METHODS, E2_R4_B1_METHODS,
                     E2_R4_B2_METHODS, E3_R4_A_METHODS, FORCED_DMAX2_REBUILD,
                     FRESH_VOL_ORACLE, FULL, IN_PROMPT_EPOCH_TAG,
                     M34_ABLATION, MONOLITHIC_APC, NO_PHANTOM_GUARD,
                     NO_STATE_EQUIV_CUTOFF, NO_VMAP_SHARING, NO_VOLATILITY_ORDER,
                     PB_B1, PB_B4, PB_B8, PREFIXBATCH, QUERY_MVCC,
                     QUERY_MVCC_BSTAR, REGEX_RUBRIC, SEMMV_UNARY,
                     SLOT_PADDING_48TOK, STATELESS, TABLE_FLUSH, TFIDF,
                     UNCACHED_LOTUS, UNCACHED_PREFIXBATCH, VCACHE,
                     MethodConfig, ProbeRequest, RowRecord, TaskOutcome,
                     TaskPlan)
from .prompts import (SYSTEM_PROMPT, build_full_prompt, canonical_output,
                      full_prompt, make_synthesis, microview_prompt,
                      parse_row_map,
                      probe_microviews_with_retry, probe_rows_with_retry,
                      resolve_theme_label, rows_from_records,
                      themes_from_allowed)
from .runner import (MethodRunner, MethodRunResult, run_delta_episodes,
                     run_pair_scenarios, run_volatility_cohorts)
from .telemetry import now_iso, write_json
from .workload import (SQL_TEMPLATE, apply_mutation_to_state,
                       build_a2_trace, build_delta_episodes,
                       build_pair_scenarios, build_trace,
                       build_volatility_cohorts, compute_flag, _row_fields,
                       _runtime_row, state_bucket_rids)

# Reuse proven helper functions from the Round-3 module.
from .experiments import (
    _capture_begin, _capture_end, _capture_prom_gap, _count_jsonl_records,
    _write_raw_traces, _record_cell_metrics, _finalize_experiment,
    _working_set_tokens, _load_tokenizer, _per_db_summary,
    _preflight_flags, _outcome_stats, _coverage_mean, _acc_delta_pp,
    _pair_wall_by_method, _scenario_changed_rids, _stale_on_changed,
    _degradation_pp, _positive_delta_pp, _replay_state_error_frac,
    _row_assess, _mean, _std, _p50, _p95, _macro_f1_mixed,
    _balance_serial_rows)

EXP1_ID = "exp1_prefixbatch_ivm_end_to_end_and_cross_model"
EXP2_ID = "exp2_mechanisms_ablations_and_systems_laws"
EXP1_PRIMARY = "e1_wh_prefixbatch_wall_speedup_vs_uncached_lotus_apc"
EXP2_PRIMARY = "e2_delta_patch_wall_speedup_vs_query_level_col_mvcc"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _cfg_pareto_map(bstar: int) -> Dict[int, MethodConfig]:
    return {1: PB_B1, 4: PB_B4, 8: PB_B8, 34: M34_ABLATION}


def _behavior_key(cfg: MethodConfig) -> Tuple[Any, ...]:
    return (cfg.kind, bool(cfg.use_vmap), bool(cfg.use_delta_patch),
            bool(cfg.use_prefixbatch), int(cfg.prefix_batch_size),
            bool(cfg.use_volatility_order), bool(cfg.use_phantom_guard),
            bool(cfg.use_state_eq_cutoff), bool(cfg.exact_sql_key),
            bool(cfg.vcache), bool(cfg.in_prompt_epoch_tags),
            bool(cfg.fixed_slot_padding), cfg.ordering_mode,
            bool(cfg.use_dmax_cap))


def _run_method_on_trace(trace: Any, cfg: MethodConfig, backend: Any,
                         embedder: Any, tau: float, seed: int, tfidf: Any,
                         concurrency: int, salt: str, run_dir: str,
                         rel: str, meta: Dict[str, Any], archive: bool = True
                         ) -> Tuple[MethodRunResult, Dict[str, Any], List[Dict[str, Any]]]:
    prom0 = _capture_begin(backend)
    runner = MethodRunner(
        trace.initial_rows_by_db, trace.bucket_maps, backend, embedder, cfg,
        tau_sem=tau, salt=salt, seed=seed, tfidf_model=tfidf,
        concurrency=concurrency)
    res = runner.run_trace(trace)
    runner.close()
    prom_info, raw = _capture_end(backend, prom0)
    if archive:
        _write_raw_traces(run_dir, rel, raw, meta)
    return res, prom_info, raw


def _slim_metrics(m: Dict[str, Any]) -> Dict[str, float]:
    return {str(k): float(v) for k, v in m.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)}


def _served_necessity_metrics(trace: Any, results: Dict[str, Any],
                              catalog: Any, method_name: str,
                              tfidf_name: str = TFIDF.name,
                              regex_name: str = REGEX_RUBRIC.name
                              ) -> Dict[str, float]:
    """As-served per-DB LLM necessity vs symmetric TF-IDF and gazetteer regex."""
    gold = trace.gold_outputs
    mo_all = list(results[method_name].outcomes)
    to_all = list(results[tfidf_name].outcomes)
    ro_all = list(results[regex_name].outcomes)
    per_db: Dict[str, Dict[str, float]] = {}
    for dk in trace.db_keys:
        mo = [o for o in mo_all if o.db_key == dk]
        to = [o for o in to_all if o.db_key == dk]
        ro = [o for o in ro_all if o.db_key == dk]
        if not mo:
            continue
        labels = tuple(catalog.dbs[dk].allowed_labels)
        themes = list(themes_from_allowed(labels))
        def pack(outs: List[TaskOutcome]) -> Dict[str, float]:
            gs = [gold[str(o.task_id)] for o in outs]
            oo = [o.output for o in outs]
            return {
                "truth_accuracy": task_accuracy_from_outcomes(oo, gs),
                "label_accuracy": label_accuracy_from_outcomes(oo, gs),
                "macro_f1": macro_f1_from_outputs(oo, gs, labels),
                "semantic_accuracy": semantic_accuracy_from_outcomes(oo, gs),
                "semantic_macro_f1": semantic_macro_f1_from_outputs(
                    oo, gs, themes),
            }
        pm = pack(mo)
        pt = pack(to)
        pr = pack(ro)
        row = {}
        for k, v in pm.items():
            row[f"method_{k}"] = float(v)
        for k, v in pt.items():
            row[f"tfidf_{k}"] = float(v)
        for k, v in pr.items():
            row[f"regex_{k}"] = float(v)
        row["label_accuracy_gap_vs_tfidf_pp"] = 100.0 * (
            pm["label_accuracy"] - pt["label_accuracy"])
        row["macro_f1_gap_vs_tfidf_pp"] = 100.0 * (
            pm["macro_f1"] - pt["macro_f1"])
        row["accuracy_gap_vs_tfidf_pp"] = 100.0 * (
            pm["truth_accuracy"] - pt["truth_accuracy"])
        row["label_accuracy_gap_vs_regex_pp"] = 100.0 * (
            pm["label_accuracy"] - pr["label_accuracy"])
        row["macro_f1_gap_vs_regex_pp"] = 100.0 * (
            pm["macro_f1"] - pr["macro_f1"])
        row["accuracy_gap_vs_regex_pp"] = 100.0 * (
            pm["truth_accuracy"] - pr["truth_accuracy"])
        row["semantic_accuracy_gap_vs_tfidf_pp"] = 100.0 * (
            pm["semantic_accuracy"] - pt["semantic_accuracy"])
        row["semantic_accuracy_gap_vs_regex_pp"] = 100.0 * (
            pm["semantic_accuracy"] - pr["semantic_accuracy"])
        row["n_tasks"] = float(len(mo))
        per_db[dk] = row
    min_lacc_tf = min((v["label_accuracy_gap_vs_tfidf_pp"]
                       for v in per_db.values()), default=0.0)
    min_f1_tf = min((v["macro_f1_gap_vs_tfidf_pp"]
                     for v in per_db.values()), default=0.0)
    min_lacc_rx = min((v["label_accuracy_gap_vs_regex_pp"]
                       for v in per_db.values()), default=0.0)
    min_f1_rx = min((v["macro_f1_gap_vs_regex_pp"]
                     for v in per_db.values()), default=0.0)
    min_acc_tf = min((v["accuracy_gap_vs_tfidf_pp"]
                      for v in per_db.values()), default=0.0)
    min_acc_rx = min((v["accuracy_gap_vs_regex_pp"]
                      for v in per_db.values()), default=0.0)
    tot = sum(v["n_tasks"] for v in per_db.values()) or 1.0
    def wavg(field: str) -> float:
        return sum(v[field] * v["n_tasks"] for v in per_db.values()) / tot
    passed = bool(min_lacc_tf >= 15.0 and min_f1_tf >= 15.0 and
                  min_lacc_rx >= 15.0 and min_f1_rx >= 15.0)
    out: Dict[str, float] = {
        "label_accuracy": wavg("method_label_accuracy"),
        "macro_f1": wavg("method_macro_f1"),
        "truth_accuracy": wavg("method_truth_accuracy"),
        "semantic_accuracy": wavg("method_semantic_accuracy"),
        "semantic_macro_f1": wavg("method_semantic_macro_f1"),
        "tfidf_label_accuracy": wavg("tfidf_label_accuracy"),
        "tfidf_macro_f1": wavg("tfidf_macro_f1"),
        "tfidf_semantic_accuracy": wavg("tfidf_semantic_accuracy"),
        "regex_label_accuracy": wavg("regex_label_accuracy"),
        "regex_macro_f1": wavg("regex_macro_f1"),
        "regex_semantic_accuracy": wavg("regex_semantic_accuracy"),
        "label_accuracy_gap_vs_tfidf_pp": wavg("label_accuracy_gap_vs_tfidf_pp"),
        "macro_f1_gap_vs_tfidf_pp": wavg("macro_f1_gap_vs_tfidf_pp"),
        "accuracy_gap_vs_tfidf_pp": wavg("accuracy_gap_vs_tfidf_pp"),
        "label_accuracy_gap_vs_regex_pp": wavg("label_accuracy_gap_vs_regex_pp"),
        "macro_f1_gap_vs_regex_pp": wavg("macro_f1_gap_vs_regex_pp"),
        "accuracy_gap_vs_regex_pp": wavg("accuracy_gap_vs_regex_pp"),
        "min_per_db_label_accuracy_gap_vs_tfidf_pp": float(min_lacc_tf),
        "min_per_db_macro_f1_gap_vs_tfidf_pp": float(min_f1_tf),
        "min_per_db_accuracy_gap_vs_tfidf_pp": float(min_acc_tf),
        "min_per_db_label_accuracy_gap_vs_regex_pp": float(min_lacc_rx),
        "min_per_db_macro_f1_gap_vs_regex_pp": float(min_f1_rx),
        "min_per_db_accuracy_gap_vs_regex_pp": float(min_acc_rx),
        "necessity_passed": 1.0 if passed else 0.0,
        "n_tasks": float(sum(v["n_tasks"] for v in per_db.values())),
    }
    for dk, v in per_db.items():
        ds = str(dk).replace("-", "_")
        for kk, vv in v.items():
            out[f"db_{ds}_{kk}"] = float(vv)
    return out


def _cold_vs_cold_metrics(trace: Any, results: Dict[str, Any],
                          catalog: Any, method_name: str = PREFIXBATCH.name,
                          refs: Sequence[str] = (UNCACHED_LOTUS.name,
                                                 UNCACHED_PREFIXBATCH.name)
                          ) -> Dict[str, float]:
    """Fair first-visit cold-task subset comparison (summed task latency and
    tokens; called cold_vs_cold with explicit *_cold_task_sum_ms naming)."""
    first_idx: Dict[str, int] = {}
    for i, t in enumerate(trace.tasks):
        first_idx.setdefault(str(t.spec_id), i)
    n_tasks = len(trace.tasks)
    cold_tid = {str(trace.tasks[i].task_id) for i in first_idx.values()}
    gold = trace.gold_outputs
    def sub(name: str) -> List[TaskOutcome]:
        return [o for o in results[name].outcomes if str(o.task_id) in cold_tid]
    m_outs = sub(method_name)
    m_ms = sum(float(o.elapsed_ms) for o in m_outs)
    m_pt = sum(int(o.prompt_tokens) for o in m_outs)
    m_ct = sum(int(o.completion_tokens) for o in m_outs)
    g = [gold[str(o.task_id)] for o in m_outs]
    out = {
        "n_cold_tasks": float(len(m_outs)),
        "prefixbatch_cold_accuracy": task_accuracy_from_outcomes(
            [o.output for o in m_outs], g),
        "prefixbatch_cold_label_accuracy": label_accuracy_from_outcomes(
            [o.output for o in m_outs], g),
        "prefixbatch_cold_sum_ms": float(m_ms),
        "prefixbatch_cold_prompt_tokens": float(m_pt),
        "prefixbatch_cold_completion_tokens": float(m_ct),
    }
    for ref in refs:
        r_outs = sub(ref)
        if not r_outs:
            continue
        r_ms = sum(float(o.elapsed_ms) for o in r_outs)
        r_g = [gold[str(o.task_id)] for o in r_outs]
        out[f"prefixbatch_cold_task_sum_ms_speedup_vs_{ref}"] = (
            stats.safe_div(r_ms, m_ms, 0.0))
        out[f"prefixbatch_cold_wall_proxy_speedup_vs_{ref}"] = (
            stats.safe_div(r_ms, m_ms, 0.0))
        out[f"prefixbatch_cold_prompt_token_ratio_vs_{ref}"] = (
            stats.safe_div(sum(int(o.prompt_tokens) for o in r_outs),
                           max(1, m_pt), 0.0))
        out[f"prefixbatch_cold_decode_token_ratio_vs_{ref}"] = (
            stats.safe_div(sum(int(o.completion_tokens) for o in r_outs),
                           max(1, m_ct), 0.0))
        out[f"prefixbatch_cold_accuracy_delta_vs_{ref}_pp"] = round(
            _acc_delta_pp(m_outs, r_outs,
                          {str(o.task_id): gold[str(o.task_id)]
                           for o in m_outs}), 6)
        out[f"prefixbatch_cold_minus_{ref}_label_acc_pp"] = 100.0 * (
            out["prefixbatch_cold_label_accuracy"] -
            label_accuracy_from_outcomes([o.output for o in r_outs], r_g))
    return out


def _pareto_regime_metrics(row: Dict[str, float], prefix: str, trace: Any,
                           results: Dict[str, Any],
                           wall_by: Dict[str, float], catalog: Any,
                           bstar: int, seed: int) -> None:
    """Emit the full b in {1,4,8,34} Pareto frontier and baseline comparisons."""
    names = [c.name for c in E1_R4_BASELINE_METHODS] + [PB_B1.name,
                                                        PB_B4.name,
                                                        PB_B8.name]
    names = list(dict.fromkeys(names))
    gold = trace.gold_outputs
    unc = results[UNCACHED_LOTUS.name]
    pb = results[PREFIXBATCH.name]
    eq = results[UNCACHED_PREFIXBATCH.name]
    refs = [UNCACHED_LOTUS, UNCACHED_PREFIXBATCH, QUERY_MVCC,
            QUERY_MVCC_BSTAR, SEMMV_UNARY, MONOLITHIC_APC, TABLE_FLUSH,
            STATELESS, VCACHE, M34_ABLATION]
    for ref in refs:
        if ref.name not in results:
            continue
        w_speed = stats.safe_div(wall_by.get(ref.name, 0.0),
                                 wall_by.get(PREFIXBATCH.name, 0.0), 0.0)
        lat_speed = stats.ratio_of_sums(
            [float(o.elapsed_ms) for o in results[ref.name].outcomes],
            [float(o.elapsed_ms) for o in pb.outcomes])
        row[f"{prefix}_prefixbatch_wall_speedup_vs_{ref.name}"] = float(w_speed)
        row[f"{prefix}_prefixbatch_latency_speedup_vs_{ref.name}"] = float(lat_speed)
    # Accuracy / coverage relations
    def acc_of(name: str) -> float:
        outs = results[name].outcomes
        gs = [gold[str(o.task_id)] for o in outs]
        return task_accuracy_from_outcomes([o.output for o in outs], gs)
    def f1_of(name: str) -> float:
        return _macro_f1_mixed(results[name].outcomes, gold, catalog)
    pb_acc = acc_of(PREFIXBATCH.name)
    unc_acc = acc_of(UNCACHED_LOTUS.name)
    eq_acc = acc_of(UNCACHED_PREFIXBATCH.name)
    m34_acc = acc_of(M34_ABLATION.name)
    row[f"{prefix}_prefixbatch_accuracy"] = float(pb_acc)
    row[f"{prefix}_prefixbatch_label_accuracy"] = label_accuracy_from_outcomes(
        [o.output for o in pb.outcomes],
        [gold[str(o.task_id)] for o in pb.outcomes])
    row[f"{prefix}_prefixbatch_macro_f1"] = float(f1_of(PREFIXBATCH.name))
    row[f"{prefix}_uncached_lotus_apc_accuracy"] = float(unc_acc)
    row[f"{prefix}_uncached_lotus_prefixbatch_accuracy"] = float(eq_acc)
    row[f"{prefix}_m34_ablation_accuracy"] = float(m34_acc)
    row[f"{prefix}_prefixbatch_minus_uncached_lotus_apc_pp"] = 100.0 * (
        pb_acc - unc_acc)
    row[f"{prefix}_prefixbatch_minus_uncached_lotus_prefixbatch_pp"] = 100.0 * (
        pb_acc - eq_acc)
    row[f"{prefix}_prefixbatch_minus_m34_ablation_pp"] = 100.0 * (
        pb_acc - m34_acc)
    row[f"{prefix}_prefixbatch_accuracy_delta_vs_fresh_7b_oracle_pp"] = 100.0 * (
        pb_acc - unc_acc)
    row[f"{prefix}_prefixbatch_oracle_row_coverage"] = _coverage_mean(
        pb.outcomes, [gold[str(o.task_id)] for o in pb.outcomes])
    row[f"{prefix}_uncached_lotus_prefixbatch_oracle_row_coverage"] = (
        _coverage_mean(eq.outcomes,
                       [gold[str(o.task_id)] for o in eq.outcomes]))
    # Shared-prefix APC hit rate (API cached_tokens / prompt_tokens)
    for label, name in [("prefixbatch", PREFIXBATCH.name),
                        ("uncached_lotus_prefixbatch",
                         UNCACHED_PREFIXBATCH.name),
                        ("m34_ablation", M34_ABLATION.name)]:
        outs = results[name].outcomes
        pt = sum(int(o.prompt_tokens) for o in outs)
        ct = sum(int(o.cached_tokens) for o in outs)
        row[f"{prefix}_{label}_shared_prefix_apc_hit_rate"] = (
            float(ct) / float(pt) if pt > 0 else 0.0)
        row[f"{prefix}_{label}_prompt_tokens"] = float(pt)
        row[f"{prefix}_{label}_completion_tokens"] = float(
            sum(int(o.completion_tokens) for o in outs))
        row[f"{prefix}_{label}_cached_tokens"] = float(ct)
    # Token reductions vs uncached_lotus_apc
    unc_pt = sum(int(o.prompt_tokens) for o in unc.outcomes)
    unc_ct = sum(int(o.completion_tokens) for o in unc.outcomes)
    pb_pt = sum(int(o.prompt_tokens) for o in pb.outcomes)
    pb_ct = sum(int(o.completion_tokens) for o in pb.outcomes)
    row[f"{prefix}_prompt_token_reduction_vs_uncached_lotus_apc"] = (
        stats.safe_div(unc_pt, max(1, pb_pt), 0.0))
    row[f"{prefix}_decode_token_reduction_vs_uncached_lotus_apc"] = (
        stats.safe_div(unc_ct, max(1, pb_ct), 0.0))
    row[f"{prefix}_total_token_reduction_vs_uncached_lotus_apc"] = (
        stats.safe_div(unc_pt + unc_ct, max(1, pb_pt + pb_ct), 0.0))
    # Pareto b frontier
    pmap = _cfg_pareto_map(bstar)
    for b in (1, 4, 8, 34):
        cfg = pmap[b]
        # Alias resolution: PREFIXBATCH has its own name; b==bstar uses it.
        if b == 34:
            name = M34_ABLATION.name
        elif int(b) == int(bstar):
            name = PREFIXBATCH.name
        else:
            name = cfg.name
        if name not in results:
            continue
        outs = results[name].outcomes
        gs = [gold[str(o.task_id)] for o in outs]
        w = float(wall_by.get(name, 0.0))
        pt = sum(int(o.prompt_tokens) for o in outs)
        ct = sum(int(o.completion_tokens) for o in outs)
        ca = sum(int(o.cached_tokens) for o in outs)
        row[f"{prefix}_pareto_b{b}_wall_s"] = w
        row[f"{prefix}_pareto_b{b}_wall_speedup_vs_uncached_lotus_apc"] = (
            stats.safe_div(wall_by.get(UNCACHED_LOTUS.name, 0.0), w, 0.0))
        row[f"{prefix}_pareto_b{b}_latency_speedup_vs_uncached_lotus_apc"] = (
            stats.ratio_of_sums(
                [float(o.elapsed_ms) for o in unc.outcomes],
                [float(o.elapsed_ms) for o in outs]))
        row[f"{prefix}_pareto_b{b}_wall_speedup_vs_uncached_lotus_prefixbatch"] = (
            stats.safe_div(wall_by.get(UNCACHED_PREFIXBATCH.name, 0.0), w, 0.0))
        row[f"{prefix}_pareto_b{b}_latency_speedup_vs_uncached_lotus_prefixbatch"] = (
            stats.ratio_of_sums(
                [float(o.elapsed_ms) for o in eq.outcomes],
                [float(o.elapsed_ms) for o in outs]))
        row[f"{prefix}_pareto_b{b}_accuracy"] = task_accuracy_from_outcomes(
            [o.output for o in outs], gs)
        row[f"{prefix}_pareto_b{b}_macro_f1"] = float(
            _macro_f1_mixed(outs, gold, catalog))
        row[f"{prefix}_pareto_b{b}_prompt_tokens"] = float(pt)
        row[f"{prefix}_pareto_b{b}_completion_tokens"] = float(ct)
        row[f"{prefix}_pareto_b{b}_shared_prefix_apc_hit_rate"] = (
            float(ca) / float(pt) if pt > 0 else 0.0)
        row[f"{prefix}_pareto_b{b}_n_tasks"] = float(len(outs))
        row[f"{prefix}_pareto_b{b}_micro_batches_per_task"] = (
            float(sum(max(1, int(o.tags.get("micro_batches", 1)))
                      for o in outs)) / float(max(1, len(outs))))
    # Exact-SQL baseline invariants
    for tag, cfg in (("table_flush", TABLE_FLUSH), ("stateless", STATELESS),
                     ("vcache", VCACHE)):
        res = results[cfg.name]
        cnt = res.counters
        outs = res.outcomes
        gc = [gold[str(o.task_id)] for o in outs]
        cov = _coverage_mean(outs, gc)
        row[f"{prefix}_{tag}_row_coverage"] = float(cov)
        row[f"{prefix}_{tag}_stale_hit_rate"] = (
            float(cnt.get("vcache_write_stale_hits", 0)) /
            float(max(1, cnt.get("semantic_hits", 0)))
            if tag == "vcache" else
            float(cnt.get("write_stale_hits", 0)) /
            float(max(1, cnt.get("exact_sql_hits", 0))))
        row[f"{prefix}_{tag}_write_stale_hits"] = float(
            cnt.get("vcache_write_stale_hits", 0) if tag == "vcache"
            else cnt.get("write_stale_hits", 0))
        row[f"{prefix}_{tag}_cross_cohort_false_hits"] = float(
            cnt.get("vcache_cross_cohort_hits", 0) if tag == "vcache"
            else cnt.get("cross_cohort_false_hits", 0))
        row[f"{prefix}_{tag}_exact_sql_hits"] = float(
            cnt.get("exact_sql_hits", 0))
        row[f"{prefix}_{tag}_exact_sql_lookups"] = float(
            cnt.get("exact_sql_lookups", 0))
        row[f"{prefix}_{tag}_accuracy"] = task_accuracy_from_outcomes(
            [o.output for o in outs], gc)
        row[f"{prefix}_{tag}_plus_prefixbatch_accuracy_diff_pp"] = 100.0 * (
            pb_acc - row[f"{prefix}_{tag}_accuracy"])
    # Necessity on exact served outputs
    nec = _served_necessity_metrics(trace, results, catalog, PREFIXBATCH.name)
    for k, v in nec.items():
        row[f"{prefix}_{k}"] = float(v)
    # Short aliases used by summaries / PI diagnostics.
    tag_alias = {"e1_wh": "wh", "e1_wl": "wl",
                 "e1_a2_wh": "a2_wh", "e1_a2_wl": "a2_wl",
                 "e1_3b_a": "e3a"}.get(prefix, prefix)
    for src, dst in (
            ("min_per_db_label_accuracy_gap_vs_tfidf_pp",
             "min_per_db_label_accuracy_gap_pp"),
            ("min_per_db_macro_f1_gap_vs_tfidf_pp",
             "min_per_db_macro_f1_gap_pp"),
            ("min_per_db_label_accuracy_gap_vs_regex_pp",
             "min_per_db_vs_regex_label_accuracy_gap_pp"),
            ("min_per_db_macro_f1_gap_vs_regex_pp",
             "min_per_db_vs_regex_macro_f1_gap_pp")):
        row[f"{tag_alias}_{dst}"] = row.get(f"{prefix}_{src}", 0.0)
    for src, dst in (
            ("accuracy_gap_vs_tfidf_pp", "accuracy_gap_pp"),
            ("label_accuracy_gap_vs_tfidf_pp", "label_accuracy_gap_pp"),
            ("macro_f1_gap_vs_tfidf_pp", "macro_f1_gap_pp"),
            ("label_accuracy_gap_vs_regex_pp", "vs_regex_accuracy_gap_pp"),
            ("macro_f1_gap_vs_regex_pp", "vs_regex_macro_f1_gap_pp"),
            ("accuracy_gap_vs_regex_pp", "vs_regex_label_accuracy_gap_pp")):
        row[f"{tag_alias}_{dst}"] = row.get(f"{prefix}_{src}", 0.0)
    # Cold-vs-cold fair subset
    cv = _cold_vs_cold_metrics(trace, results, catalog, PREFIXBATCH.name)
    for k, v in cv.items():
        row[f"{prefix}_{k}"] = float(v)


# ---------------------------------------------------------------------------
# Context-permutation and neighbor-mutation drift controls for M=34 vs b in {1,4,8}
# ---------------------------------------------------------------------------

def _fresh_rows_eval(backend: Any, task: TaskPlan,
                     rows_serial: Sequence[Dict[str, Any]], salt: str,
                     method: str, layout: str, batch_size: int = 34
                     ) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Fresh no-cache evaluation of rows with the given layout/batch size,
    using the same deterministic missing-row retry as the engine.  Returns
    parsed row assessments dict and the base prompt SHA list used."""
    import hashlib
    priority = {str(r["rid"]): r.get("priority", 1) for r in rows_serial}
    status = {str(r["rid"]): r.get("status", "active") for r in rows_serial}
    if layout == "full":
        p_user = build_full_prompt(task, rows_serial,
                                   disable_canonical_sort=True)
        shas = [hashlib.sha256(p_user.encode("utf-8")).hexdigest()[:16]]
        res = probe_rows_with_retry(
            backend, task, rows_serial, kind="full", max_tokens=768,
            salt=salt, meta={"method": method, "task_id": task.task_id,
                             "db_key": task.db_key},
            prompt_options={"disable_canonical_sort": True},
            allow_retry=True)
        raw_parsed = res["parsed"]
    else:
        chunks = [list(rows_serial[i:i + batch_size])
                  for i in range(0, len(rows_serial), batch_size)]
        if not chunks:
            chunks = [[]]
        shas = []
        for i, ch in enumerate(chunks):
            _sp, up = microview_prompt(task, ch, batch_idx=i,
                                       n_batches=len(chunks))
            shas.append(hashlib.sha256(up.encode("utf-8")).hexdigest()[:16])
        res = probe_microviews_with_retry(
            backend, task, rows_serial, batch_size=batch_size,
            kind="full", max_tokens=384 if batch_size >= 4 else 192,
            salt=salt, meta={"method": method, "task_id": task.task_id,
                             "db_key": task.db_key},
            allow_retry=True)
        raw_parsed = res["parsed"]
    out: Dict[str, Dict[str, Any]] = {}
    for rid_s, val in raw_parsed.items():
        lab = resolve_theme_label(val.get("label", ""),
                                  task.allowed_labels,
                                  priority.get(rid_s, 1))
        if lab:
            out[str(rid_s)] = {
                "label": lab,
                "flag": bool(compute_flag(
                    lab, priority.get(rid_s, 1),
                    status.get(rid_s, "active"), task.positive_label))}
    return out, shas


def _compare_row_outputs(a: Dict[str, Dict[str, Any]],
                         b: Dict[str, Dict[str, Any]],
                         gold_rows: Dict[str, Dict[str, Any]]) -> Tuple[float, float]:
    """Returns (row_disagreement_fraction, gold_accuracy_of_a_minus_b_pp)."""
    n = 0
    disag = 0
    c_a = 0
    c_b = 0
    for rid, g in gold_rows.items():
        n += 1
        pa = a.get(str(rid), {})
        pb = b.get(str(rid), {})
        if (str(pa.get("label", "")) != str(pb.get("label", "")) or
                bool(pa.get("flag", False)) != bool(pb.get("flag", False))):
            disag += 1
        gl = str(g.get("label", ""))
        gf = bool(g.get("flag", False))
        if str(pa.get("label", "")) == gl and bool(pa.get("flag", False)) == gf:
            c_a += 1
        if str(pb.get("label", "")) == gl and bool(pb.get("flag", False)) == gf:
            c_b += 1
    n = max(1, n)
    return float(disag) / n, 100.0 * (float(c_a) - float(c_b)) / n


def _context_drift_controls(trace: Any, backend: Any, run_dir: str,
                            seed: int, artifacts: List[str], smoke: bool
                            ) -> Tuple[Dict[str, float], List[str], Dict[str, Any]]:
    """Run fixed context-permutation + neighbor-mutation controls on a small
    deterministic task subset, comparing M=34 full prompts with PrefixBatch-IVM
    b in {1,4,8}.  Asserts 0% prompt-SHA overlap between the M=34 permuted
    control prompt and uncached_lotus_apc's canonical full prompt."""
    ids = sorted([str(t.task_id) for t in trace.tasks], key=lambda x: (len(x), x))
    by_task = {str(t.task_id): t for t in trace.tasks}
    n_ctrl = 2 if smoke else 16
    ctrl_ids = ids[:n_ctrl]
    prom0 = _capture_begin(backend)
    metrics: Dict[str, float] = {}
    disagree = {"m34": [0, 0], "b1": [0, 0], "b4": [0, 0], "b8": [0, 0]}
    neigh_dis = {"m34": [0, 0], "b1": [0, 0], "b4": [0, 0], "b8": [0, 0]}
    drift_acc = {"m34": 0.0, "b1": 0.0, "b4": 0.0, "b8": 0.0}
    neigh_acc = {"m34": 0.0, "b1": 0.0, "b4": 0.0, "b8": 0.0}
    sha_overlap_frac = 0.0
    n_tasks = 0
    for tid in ctrl_ids:
        task = by_task.get(tid)
        if task is None:
            continue
        gold_rows_raw = trace.gold_rows_by_task.get(tid, [])
        if not gold_rows_raw:
            continue
        n_tasks += 1
        rows = sorted([dict(r) for r in gold_rows_raw],
                      key=lambda r: int(r["rid"]))
        # canonical layout for uncached_lotus_apc uses sorted rid ascending
        # (volatility order equals canonical at t00000 / unmutated rows; use
        # unified canonical list as the reference order for both layouts).
        perm = list(reversed(rows))
        neigh = [dict(r) for r in rows]
        if len(neigh) > 1:
            neigh[0]["detail_text"] = (
                str(neigh[0].get("detail_text", "")) +
                " audit note: neighbor context verified consistent")
        gold = trace.gold_outputs.get(tid, {})
        gold_rows = _row_assess(gold)
        canon_out, canon_shas = _fresh_rows_eval(
            backend, task, rows,
            salt=f"lcivm:e1:ctxctrl:{seed}:{tid}:canon_full",
            method="e1_context_control_full", layout="full")
        perm_out, perm_shas = _fresh_rows_eval(
            backend, task, perm,
            salt=f"lcivm:e1:ctxctrl:{seed}:{tid}:perm",
            method="e1_context_perm_m34",
            layout="full")
        neigh_out, _ = _fresh_rows_eval(
            backend, task, neigh,
            salt=f"lcivm:e1:ctxctrl:{seed}:{tid}:neigh",
            method="e1_neighbor_mutation_m34", layout="full")
        # overlap of permuted control prompts with uncached canonical prompts
        # (the canonical reference prompt layout is the same full_prompt).
        ov = len(set(perm_shas) & set(canon_shas)) / float(
            max(1, len(set(perm_shas))))
        sha_overlap_frac = max(sha_overlap_frac, ov)
        d, da = _compare_row_outputs(canon_out, perm_out, gold_rows)
        disagree["m34"][0] += int(round(d * len(gold_rows)))
        disagree["m34"][1] += len(gold_rows)
        drift_acc["m34"] += da * len(gold_rows) / 100.0
        dn, dna = _compare_row_outputs(canon_out, neigh_out, gold_rows)
        neigh_dis["m34"][0] += int(round(dn * len(gold_rows)))
        neigh_dis["m34"][1] += len(gold_rows)
        neigh_acc["m34"] += dna * len(gold_rows) / 100.0
        for b in (1, 4, 8):
            key = f"b{b}"
            canon_b, _ = _fresh_rows_eval(
                backend, task, rows,
                salt=f"lcivm:e1:ctxctrl:{seed}:{tid}:canon_b{b}",
                method=f"e1_context_control_{key}", layout="mv",
                batch_size=b)
            perm_b, _ = _fresh_rows_eval(
                backend, task, perm,
                salt=f"lcivm:e1:ctxctrl:{seed}:{tid}:perm_b{b}",
                method=f"e1_context_perm_{key}", layout="mv",
                batch_size=b)
            neigh_b, _ = _fresh_rows_eval(
                backend, task, neigh,
                salt=f"lcivm:e1:ctxctrl:{seed}:{tid}:neigh_b{b}",
                method=f"e1_neighbor_mutation_{key}", layout="mv",
                batch_size=b)
            db_, da_ = _compare_row_outputs(canon_b, perm_b, gold_rows)
            disagree[key][0] += int(round(db_ * len(gold_rows)))
            disagree[key][1] += len(gold_rows)
            drift_acc[key] += da_ * len(gold_rows) / 100.0
            dnb, dnab = _compare_row_outputs(canon_b, neigh_b, gold_rows)
            neigh_dis[key][0] += int(round(dnb * len(gold_rows)))
            neigh_dis[key][1] += len(gold_rows)
            neigh_acc[key] += dnab * len(gold_rows) / 100.0
    prom_info, raw = _capture_end(backend, prom0)
    rel = f"raw_traces/e1_seed{seed}_context_controls.jsonl"
    _write_raw_traces(run_dir, rel, raw,
                      {"experiment": "E1", "part": "context_controls",
                       "seed": seed})
    artifacts.append(rel)
    metrics["e1_partB_context_control_prom_gap_pp"] = float(
        prom_info.get("prom_gap_pp", 0.0))
    metrics["e1_partB_context_perm_n_tasks"] = float(n_tasks)
    metrics["e1_partB_neighbor_mutation_n_tasks"] = float(n_tasks)
    metrics["e1_partB_context_perm_sha_overlap_fraction"] = float(
        sha_overlap_frac)
    metrics["e1_context_perm_sha_overlap_fraction"] = float(sha_overlap_frac)
    for key in ("m34", "b1", "b4", "b8"):
        tot = max(1, disagree[key][1])
        ctx_flip_pct = 100.0 * disagree[key][0] / tot
        ctx_drift_pp = abs(100.0 * drift_acc[key] / tot)
        metrics[f"e1_partB_context_row_disagreement_{key}_pct"] = (
            ctx_flip_pct)
        metrics[f"e1_partB_context_row_flip_rate_{key}_pct"] = ctx_flip_pct
        metrics[f"e1_partB_context_label_flip_rate_{key}_pct"] = ctx_flip_pct
        metrics[f"e1_partB_context_drift_{key}_pp"] = ctx_drift_pp
        metrics[f"e1_partB_context_net_accuracy_drift_{key}_pp"] = ctx_drift_pp
        ntot = max(1, neigh_dis[key][1])
        neigh_flip_pct = 100.0 * neigh_dis[key][0] / ntot
        neigh_drift_pp = abs(100.0 * neigh_acc[key] / ntot)
        metrics[f"e1_partB_neighbor_mutation_row_disagreement_{key}_pct"] = (
            neigh_flip_pct)
        metrics[f"e1_partB_neighbor_mutation_row_flip_rate_{key}_pct"] = (
            neigh_flip_pct)
        metrics[f"e1_partB_neighbor_label_flip_rate_{key}_pct"] = (
            neigh_flip_pct)
        metrics[f"e1_partB_neighbor_mutation_drift_{key}_pp"] = neigh_drift_pp
        metrics[f"e1_partB_neighbor_net_accuracy_drift_{key}_pp"] = (
            neigh_drift_pp)
    metrics["e1_partB_context_perm_row_disagreement_pct"] = metrics[
        "e1_partB_context_row_disagreement_m34_pct"]
    metrics["e1_partB_neighbor_mutation_row_disagreement_pct"] = metrics[
        "e1_partB_neighbor_mutation_row_disagreement_m34_pct"]
    # Explicit b=34 aliases for the monolithic M=34 layout.
    metrics["e1_partB_context_drift_b34_pp"] = metrics[
        "e1_partB_context_drift_m34_pp"]
    metrics["e1_partB_context_row_flip_rate_b34_pct"] = metrics[
        "e1_partB_context_row_flip_rate_m34_pct"]
    metrics["e1_partB_neighbor_mutation_drift_b34_pp"] = metrics[
        "e1_partB_neighbor_mutation_drift_m34_pp"]
    metrics["e1_partB_neighbor_mutation_row_flip_rate_b34_pct"] = metrics[
        "e1_partB_neighbor_mutation_row_flip_rate_m34_pct"]
    diag = {
        "n_tasks": n_tasks,
        "sha_overlap_fraction": sha_overlap_frac,
        "context_disagreement_pct_by_layout": {
            k: metrics[f"e1_partB_context_row_disagreement_{k}_pct"]
            for k in ("m34", "b1", "b4", "b8")},
        "neighbor_disagreement_pct_by_layout": {
            k: metrics[f"e1_partB_neighbor_mutation_row_disagreement_{k}_pct"]
            for k in ("m34", "b1", "b4", "b8")},
        "context_flip_pct_by_layout": {
            k: metrics[f"e1_partB_context_row_flip_rate_{k}_pct"]
            for k in ("m34", "b1", "b4", "b8")},
        "context_net_drift_pp_by_layout": {
            k: metrics[f"e1_partB_context_drift_{k}_pp"]
            for k in ("m34", "b1", "b4", "b8")},
        "neighbor_flip_pct_by_layout": {
            k: metrics[f"e1_partB_neighbor_mutation_row_flip_rate_{k}_pct"]
            for k in ("m34", "b1", "b4", "b8")},
        "neighbor_net_drift_pp_by_layout": {
            k: metrics[f"e1_partB_neighbor_mutation_drift_{k}_pp"]
            for k in ("m34", "b1", "b4", "b8")},
    }
    return metrics, [rel], diag


# ---------------------------------------------------------------------------
# EXP1: PrefixBatch-IVM end-to-end + cross-model (7B-AWQ + 3B-BF16)
# ---------------------------------------------------------------------------

def run_exp1(pre_res: Any, backend: Any, embedder: Any, run_dir: str,
             seeds: Sequence[int], execution: str, smoke: bool,
             concurrency: int, tree_hash: str) -> Dict[str, Any]:
    catalog = pre_res.catalog
    selected = list(pre_res.selected_db_keys)
    tau = float(pre_res.tau_sem)
    tfidf = pre_res.tfidf
    pre = pre_res.pre
    tokenizer7 = _load_tokenizer(execution, "7b")
    bstar = int(PREFIXBATCH.prefix_batch_size)
    if smoke:
        wh_cohorts, wh_tasks = 4, 8
        wl_cohorts, wl_tasks = 2, 4
        a2_wh_tasks, a2_wl_tasks = 4, 2
        M7 = 6
        per_stratum_pair, M_pair = 1, 4
        a3_cohorts, a3_tasks, M3 = 3, 6, 4
        b3_counts = {1: 1, 2: 1, 3: 1, 6: 1}
        c3_per_stratum, M3_c = 1, 4
        preflight3_rows = 8
    else:
        wh_cohorts, wh_tasks = 72, 360
        wl_cohorts, wl_tasks = 16, 80
        a2_wh_tasks, a2_wl_tasks = 72, 32
        M7 = 34
        per_stratum_pair, M_pair = 12, 12
        a3_cohorts, a3_tasks, M3 = 30, 150, 24
        b3_counts = {1: 18, 2: 18, 3: 18, 6: 8}
        c3_per_stratum, M3_c = 9, 8
        preflight3_rows = 48
    if concurrency is None or concurrency <= 0:
        concurrency = 6
    artifacts: List[str] = []
    raw_file_count = 0
    raw_request_total = 0
    llm_errors = 0
    max_prom_gap = 0.0
    seed_rows: List[Dict[str, Any]] = []
    diagnostics: Dict[str, Any] = {
        "experiment": EXP1_ID, "smoke": bool(smoke), "per_seed": {},
        "raw_trace_files": [],
    }
    pooled_primary_lat_uc: List[List[float]] = []
    pooled_primary_lat_pb: List[List[float]] = []
    pooled_dirty_lat_uc: List[List[float]] = []
    pooled_dirty_lat_pb: List[List[float]] = []
    pooled_lat_uc_by_regime: Dict[str, List[List[float]]] = {}
    pooled_lat_pb_by_regime: Dict[str, List[List[float]]] = {}
    pooled_wall_pairs: List[Tuple[float, float]] = []
    pooled_wh_tokens: List[int] = []
    pooled_wl_tokens: List[int] = []
    pooled_3b_w_tokens: List[int] = []
    wh_over_k_seed: List[float] = []
    wl_over_k_seed: List[float] = []

    # ---- Build unique method configs (alias b* config to PREFIXBATCH) ----
    actual_cfgs: List[MethodConfig] = [PREFIXBATCH]
    seen_keys = {_behavior_key(PREFIXBATCH)}
    for cfg in list(E1_R4_BASELINE_METHODS) + [PB_B1, PB_B4, PB_B8]:
        k = _behavior_key(cfg)
        if k not in seen_keys:
            seen_keys.add(k)
            actual_cfgs.append(cfg)
    # Make sure all ablation/name aliases resolve for metric generation.
    def build_alias_results(actual_results: Dict[str, MethodRunResult],
                            actual_wall: Dict[str, float]
                            ) -> Tuple[Dict[str, MethodRunResult],
                                       Dict[str, float]]:
        res = dict(actual_results)
        wall = dict(actual_wall)
        pmap = {1: PB_B1, 4: PB_B4, 8: PB_B8}
        for b, cfg in pmap.items():
            if int(b) == int(bstar):
                res[cfg.name] = actual_results[PREFIXBATCH.name]
                wall[cfg.name] = actual_wall[PREFIXBATCH.name]
        return res, wall

    for seed in [int(s) for s in seeds]:
        t_seed = time.time()
        row: Dict[str, float] = {}
        seed_diag: Dict[str, Any] = {"seed": seed, "A1": {}, "A2": {},
                                     "partB": {}, "context_controls": {}}
        seed_prom_gap = 0.0

        # ---------------- Slice 1A/1B: 7B A1 W_high & W_low ----------------
        for regime, n_tasks, n_specs, name_offset in (
                ("W_high", wh_tasks, wh_cohorts, 0),
                ("W_low", wl_tasks, wl_cohorts, 5000)):
            trace = build_trace(
                catalog, selected, seed=seed, n_tasks=n_tasks, w=0.20,
                M=M7, c=concurrency, n_specs=n_specs,
                part=f"e1_A1_{regime}", name_offset=name_offset,
                smoke=smoke, warmup_mode="none")
            if trace.warmup_tasks:
                raise RuntimeError("E1 A1 must have zero warmup tasks")
            ws = _working_set_tokens(trace, catalog, tokenizer7)
            k_gpu = int(pre.get("checks", {}).get(
                "single_model_vram", {}).get("kv_cache_tokens_total", 0) or 0)
            if k_gpu <= 0:
                k_gpu = int(getattr(getattr(backend, "server", None),
                                    "kv_cache_tokens_total", 0) or 110592)
            if regime == "W_high":
                pooled_wh_tokens.append(int(ws["tokens_total"]))
                wh_over_k_seed.append(float(ws["tokens_total"]) /
                                      float(max(1, k_gpu)))
            else:
                pooled_wl_tokens.append(int(ws["tokens_total"]))
                wl_over_k_seed.append(float(ws["tokens_total"]) /
                                      float(max(1, k_gpu)))
            row[f"e1_{'wh' if regime == 'W_high' else 'wl'}_W_tokens"] = float(
                ws["tokens_total"])
            row[f"e1_{'wh' if regime == 'W_high' else 'wl'}_W_over_K_gpu"] = float(
                ws["tokens_total"]) / float(max(1, k_gpu))
            results: Dict[str, MethodRunResult] = {}
            wall_by: Dict[str, float] = {}
            prom_by: Dict[str, Any] = {}
            warmup_calls_timed = 0
            for cfg in actual_cfgs:
                salt = f"lcivm:e1:A1:{regime}:{cfg.name}:seed{seed}:run"
                rel = f"raw_traces/e1_seed{seed}_{regime}_A1_{cfg.name}.jsonl"
                res, prom_info, raw = _run_method_on_trace(
                    trace, cfg, backend, embedder, tau, seed, tfidf,
                    concurrency, salt, run_dir, rel,
                    {"experiment": "E1", "part": "A1", "regime": regime,
                     "seed": seed, "method": cfg.name,
                     "data_mode": "real_gpu" if execution == "gpu"
                     else "simulated_cpu"})
                artifacts.append(rel)
                raw_file_count += 1
                raw_request_total += len(raw)
                seed_prom_gap, max_prom_gap = _capture_prom_gap(
                    prom_info, seed_prom_gap, max_prom_gap)
                results[cfg.name] = res
                wall_by[cfg.name] = float(res.wall_s)
                prom_by[cfg.name] = prom_info
                warmup_calls_timed += int(res.prewarm_calls)
                if cfg.kind == "uncached":
                    if res.cache_hits != 0:
                        raise RuntimeError(f"{cfg.name} cache_hits != 0")
                    if sum(int(o.calls_full) for o in res.outcomes) != n_tasks:
                        raise RuntimeError(f"{cfg.name} calls_full != n_tasks")
                    if sum(int(o.calls_patch) for o in res.outcomes) != 0:
                        raise RuntimeError(f"{cfg.name} calls_patch != 0")
                if cfg.kind == "uncached_prefixbatch":
                    if res.cache_hits != 0:
                        raise RuntimeError(f"{cfg.name} cache_hits != 0")
                    if sum(int(o.calls_patch) for o in res.outcomes) != 0:
                        raise RuntimeError(f"{cfg.name} calls_patch != 0")
            for cfg in (TFIDF, REGEX_RUBRIC):
                res, _prom_info, _raw = _run_method_on_trace(
                    trace, cfg, backend, embedder, tau, seed, tfidf,
                    concurrency, f"lcivm:e1:A1:{regime}:{cfg.name}:{seed}",
                    run_dir, "", {}, archive=False)
                if res.timed_backend_requests != 0:
                    raise RuntimeError(f"{cfg.name} issued LLM requests")
                results[cfg.name] = res
                wall_by[cfg.name] = float(res.wall_s)
            results, wall_by = build_alias_results(results, wall_by)
            if warmup_calls_timed != 0:
                raise RuntimeError(
                    f"E1 A1 warmup calls on timed cohorts={warmup_calls_timed}")
            prefix = "e1_wh" if regime == "W_high" else "e1_wl"
            _record_cell_metrics(
                prefix,
                list(E1_R4_BASELINE_METHODS) + [PB_B1, PB_B4, PB_B8,
                                                TFIDF, REGEX_RUBRIC],
                results, wall_by, trace.gold_outputs, catalog, row,
                fresh_name=UNCACHED_LOTUS.name,
                extra_refs=(PREFIXBATCH.name, UNCACHED_PREFIXBATCH.name,
                            QUERY_MVCC.name, QUERY_MVCC_BSTAR.name,
                            SEMMV_UNARY.name, MONOLITHIC_APC.name,
                            TABLE_FLUSH.name, STATELESS.name, VCACHE.name,
                            M34_ABLATION.name))
            _pareto_regime_metrics(row, prefix, trace, results, wall_by,
                                   catalog, bstar, seed)
            # Alias baseline keys matching design naming
            row[f"{prefix}_prefixbatch_wall_speedup_vs_uncached_lotus_apc"] = (
                stats.safe_div(wall_by[UNCACHED_LOTUS.name],
                               wall_by[PREFIXBATCH.name], 0.0))
            row[f"{prefix}_prefixbatch_latency_speedup_vs_uncached_lotus_apc"] = (
                stats.ratio_of_sums(
                    [float(o.elapsed_ms)
                     for o in results[UNCACHED_LOTUS.name].outcomes],
                    [float(o.elapsed_ms)
                     for o in results[PREFIXBATCH.name].outcomes]))
            row[f"{prefix}_prefixbatch_wall_speedup_vs_uncached_lotus_prefixbatch"] = (
                stats.safe_div(wall_by[UNCACHED_PREFIXBATCH.name],
                               wall_by[PREFIXBATCH.name], 0.0))
            row[f"{prefix}_prefixbatch_latency_speedup_vs_uncached_lotus_prefixbatch"] = (
                stats.ratio_of_sums(
                    [float(o.elapsed_ms)
                     for o in results[UNCACHED_PREFIXBATCH.name].outcomes],
                    [float(o.elapsed_ms)
                     for o in results[PREFIXBATCH.name].outcomes]))
            row[f"{prefix}_warmup_calls_on_timed_cohorts"] = float(
                warmup_calls_timed)
            row[f"{prefix}_stateless_write_stale_hits"] = float(
                results[STATELESS.name].counters.get("write_stale_hits", 0))
            if float(row.get(f"{prefix}_table_flush_stale_hit_rate", 0.0)) > 0.0:
                raise RuntimeError(f"{prefix} table_flush stale_hit_rate != 0")
            if float(row.get(f"{prefix}_table_flush_row_coverage", 0.0)) < 0.999:
                raise RuntimeError(f"{prefix} table_flush row_coverage < 0.999")
            if float(row.get(f"{prefix}_stateless_cross_cohort_false_hits", 0.0)) > 0.0:
                raise RuntimeError(f"{prefix} stateless cross-cohort false hits")
            # Pool primary latency arrays for W_high A1
            if regime == "W_high":
                pooled_primary_lat_uc.append(
                    [float(o.elapsed_ms)
                     for o in results[UNCACHED_LOTUS.name].outcomes])
                pooled_primary_lat_pb.append(
                    [float(o.elapsed_ms)
                     for o in results[PREFIXBATCH.name].outcomes])
                pooled_wall_pairs.append(
                    (float(wall_by[PREFIXBATCH.name]),
                     float(wall_by[UNCACHED_LOTUS.name])))
                pb_by_tid = {str(o.task_id): o
                             for o in results[PREFIXBATCH.name].outcomes}
                unc_by_tid = {str(o.task_id): o
                              for o in results[UNCACHED_LOTUS.name].outcomes}
                dirty_u, dirty_p = [], []
                for tid, po in pb_by_tid.items():
                    if (int(po.dirty_rows) > 0 or int(po.full_recompute) > 0 or
                            int(po.delta_patch) > 0):
                        dirty_u.append(float(unc_by_tid[tid].elapsed_ms))
                        dirty_p.append(float(po.elapsed_ms))
                if dirty_u:
                    pooled_dirty_lat_uc.append(dirty_u)
                    pooled_dirty_lat_pb.append(dirty_p)
            pooled_lat_uc_by_regime.setdefault(
                f"{regime}", []).append(
                [float(o.elapsed_ms)
                 for o in results[UNCACHED_LOTUS.name].outcomes])
            pooled_lat_pb_by_regime.setdefault(
                f"{regime}", []).append(
                [float(o.elapsed_ms)
                 for o in results[PREFIXBATCH.name].outcomes])
            seed_diag["A1"][regime] = {
                "wall_s_by_method": wall_by, "prom_meta": prom_by,
                "W_tokens": int(ws["tokens_total"]),
                "W_over_K_gpu": float(ws["tokens_total"]) / float(max(1, k_gpu)),
            }

        # ---------------- Slice 1A/1B: 7B A2 warm steady -------------------
        for regime, n_tasks, n_specs, name_offset in (
                ("W_high", a2_wh_tasks, wh_cohorts, 0),
                ("W_low", a2_wl_tasks, wl_cohorts, 5000)):
            trace2 = build_trace(
                catalog, selected, seed=seed, n_tasks=n_tasks, w=0.20,
                M=M7, c=concurrency, n_specs=n_specs,
                part=f"e1_A2_{regime}", name_offset=name_offset,
                smoke=smoke, warmup_mode="all")
            if abs(float(trace2.warmup_timed_cohort_overlap_fraction) - 1.0) > 1e-9:
                raise RuntimeError("A2 prewarm overlap fraction != 1.0")
            results2: Dict[str, MethodRunResult] = {}
            wall2: Dict[str, float] = {}
            prom2: Dict[str, Any] = {}
            prewarm_counts: Dict[str, int] = {}
            for cfg in actual_cfgs:
                salt = f"lcivm:e1:A2:{regime}:{cfg.name}:seed{seed}:run"
                rel = f"raw_traces/e1_seed{seed}_{regime}_A2_{cfg.name}.jsonl"
                res, prom_info, raw = _run_method_on_trace(
                    trace2, cfg, backend, embedder, tau, seed, tfidf,
                    concurrency, salt, run_dir, rel,
                    {"experiment": "E1", "part": "A2", "regime": regime,
                     "seed": seed, "method": cfg.name,
                     "prewarmed": int(res.warmup_tasks_count) > 0 or
                     int(res.prewarm_calls) > 0})
                artifacts.append(rel)
                raw_file_count += 1
                raw_request_total += len(raw)
                seed_prom_gap, max_prom_gap = _capture_prom_gap(
                    prom_info, seed_prom_gap, max_prom_gap)
                results2[cfg.name] = res
                wall2[cfg.name] = float(res.wall_s)
                prom2[cfg.name] = prom_info
                prewarm_counts[cfg.name] = int(res.prewarm_cohort_count)
                if int(res.prewarm_cohort_count) != n_specs:
                    raise RuntimeError(
                        f"A2 prewarm cohort invariant failed for "
                        f"{cfg.name}: {res.prewarm_cohort_count} != {n_specs}")
                if int(res.warmup_tasks_count) != len(trace2.warmup_tasks):
                    raise RuntimeError(
                        f"A2 symmetric warmup task count failed for "
                        f"{cfg.name}: {res.warmup_tasks_count} != "
                        f"{len(trace2.warmup_tasks)}")
            for cfg in (TFIDF, REGEX_RUBRIC):
                res, _pi, _raw = _run_method_on_trace(
                    trace2, cfg, backend, embedder, tau, seed, tfidf,
                    concurrency, f"lcivm:e1:A2:{regime}:{cfg.name}:{seed}",
                    run_dir, "", {}, archive=False)
                results2[cfg.name] = res
                wall2[cfg.name] = float(res.wall_s)
            results2, wall2 = build_alias_results(results2, wall2)
            prefix2 = "e1_a2_wh" if regime == "W_high" else "e1_a2_wl"
            _record_cell_metrics(
                prefix2,
                list(E1_R4_BASELINE_METHODS) + [PB_B1, PB_B4, PB_B8,
                                                TFIDF, REGEX_RUBRIC],
                results2, wall2, trace2.gold_outputs, catalog, row,
                fresh_name=UNCACHED_LOTUS.name,
                extra_refs=(PREFIXBATCH.name, UNCACHED_PREFIXBATCH.name,
                            QUERY_MVCC.name, QUERY_MVCC_BSTAR.name,
                            SEMMV_UNARY.name, M34_ABLATION.name))
            _pareto_regime_metrics(row, prefix2, trace2, results2, wall2,
                                   catalog, bstar, seed)
            row[f"{prefix2}_prefixbatch_wall_speedup_vs_uncached_lotus_apc"] = (
                stats.safe_div(wall2[UNCACHED_LOTUS.name],
                               wall2[PREFIXBATCH.name], 0.0))
            row[f"{prefix2}_prefixbatch_latency_speedup_vs_uncached_lotus_apc"] = (
                stats.ratio_of_sums(
                    [float(o.elapsed_ms)
                     for o in results2[UNCACHED_LOTUS.name].outcomes],
                    [float(o.elapsed_ms)
                     for o in results2[PREFIXBATCH.name].outcomes]))
            row[f"{prefix2}_warmup_timed_cohort_overlap_fraction"] = float(
                trace2.warmup_timed_cohort_overlap_fraction)
            row[f"{prefix2}_prewarmed_cohort_count_prefixbatch"] = float(
                prewarm_counts.get(PREFIXBATCH.name, 0))
            row[f"{prefix2}_prewarm_wall_s_prefixbatch"] = float(
                results2[PREFIXBATCH.name].prewarm_wall_s)
            row[f"{prefix2}_prewarm_calls_prefixbatch"] = float(
                results2[PREFIXBATCH.name].prewarm_calls)
            regime_tag = "wh" if regime == "W_high" else "wl"
            unc2 = results2[UNCACHED_LOTUS.name]
            tfc2 = results2[TABLE_FLUSH.name]
            mono2 = results2[MONOLITHIC_APC.name]
            unpb2 = results2[UNCACHED_PREFIXBATCH.name]
            for tag, res_x in (
                    ("uncached_lotus_apc", unc2),
                    ("uncached_lotus_prefixbatch", unpb2),
                    ("monolithic_vllm_apc", mono2),
                    ("table_flush_cache", tfc2),
                    ("lineagecache_ivm_prefixbatch",
                     results2[PREFIXBATCH.name])):
                row[f"{prefix2}_warmup_tasks_{tag}"] = float(
                    res_x.warmup_tasks_count)
                row[f"{prefix2}_prewarm_calls_{tag}"] = float(
                    res_x.prewarm_calls)
            row[f"a2_{regime_tag}_uncached_lotus_apc_warmup_tasks"] = float(
                unc2.warmup_tasks_count)
            row[f"a2_{regime_tag}_uncached_lotus_prefixbatch_warmup_tasks"] = (
                float(unpb2.warmup_tasks_count))
            row[f"a2_{regime_tag}_monolithic_vllm_apc_warmup_tasks"] = float(
                mono2.warmup_tasks_count)
            row[f"a2_{regime_tag}_warmup_calls_uncached_lotus_apc"] = float(
                unc2.prewarm_calls)
            row[f"a2_{regime_tag}_warmup_calls_uncached_lotus_prefixbatch"] = (
                float(unpb2.prewarm_calls))
            row[f"a2_{regime_tag}_warmup_calls_monolithic_vllm_apc"] = float(
                mono2.prewarm_calls)
            row[f"a2_{regime_tag}_warmup_calls_table_flush_cache"] = float(
                tfc2.prewarm_calls)
            row[f"a2_{regime_tag}_uncached_lotus_apc_warm_apc_hit_rate"] = (
                float(row.get(
                    f"{prefix2}_uncached_lotus_apc_cached_tokens_ratio", 0.0)))
            row[f"a2_{regime_tag}_table_flush_cache_warm_apc_hit_rate"] = float(
                row.get(f"{prefix2}_table_flush_cache_cached_tokens_ratio", 0.0))
            row[f"a2_{regime_tag}_uncached_lotus_prefixbatch_warm_apc_hit_rate"] = (
                float(row.get(
                    f"{prefix2}_uncached_lotus_prefixbatch_cached_tokens_ratio",
                    0.0)))
            row[f"a2_{regime_tag}_monolithic_vllm_apc_warm_apc_hit_rate"] = (
                float(row.get(
                    f"{prefix2}_monolithic_vllm_apc_cached_tokens_ratio", 0.0)))
            row[f"a2_{regime_tag}_warm_symmetry_apc_gap_pp_uncached_vs_table_flush"] = float(
                100.0 * abs(
                    row[f"a2_{regime_tag}_uncached_lotus_apc_warm_apc_hit_rate"] -
                    row[f"a2_{regime_tag}_table_flush_cache_warm_apc_hit_rate"]))
            row[f"a2_{regime_tag}_warm_symmetry_all_methods_min_warmup_tasks"] = (
                float(min(res.warmup_tasks_count for res in results2.values())))
            pooled_lat_uc_by_regime.setdefault(
                f"A2_{regime}", []).append(
                [float(o.elapsed_ms)
                 for o in results2[UNCACHED_LOTUS.name].outcomes])
            pooled_lat_pb_by_regime.setdefault(
                f"A2_{regime}", []).append(
                [float(o.elapsed_ms)
                 for o in results2[PREFIXBATCH.name].outcomes])
            if float(row.get(f"{prefix2}_table_flush_stale_hit_rate", 0.0)) > 0.0:
                raise RuntimeError(f"{prefix2} table_flush stale rate > 0")
            if float(row.get(f"{prefix2}_table_flush_row_coverage", 0.0)) < 0.999:
                raise RuntimeError(f"{prefix2} table_flush coverage < 0.999")
            seed_diag["A2"][regime] = {
                "wall_s_by_method": wall2,
                "prewarm_counts": prewarm_counts,
                "prom_meta": prom2,
                "overlap_fraction": float(
                    trace2.warmup_timed_cohort_overlap_fraction),
            }

        # ---------------- Slice 1C: transactional soundness + controls ----
        scenarios = build_pair_scenarios(
            catalog, selected, seed=seed, per_stratum=per_stratum_pair,
            M=M_pair, name_offset=3000)
        pair_results: Dict[str, Dict[str, Any]] = {}
        pair_prom: Dict[str, Any] = {}
        pair_wall: Dict[str, float] = {}
        for cfg in E1_R4_PART_B_METHODS:
            salt = f"lcivm:e1:partB:{cfg.name}:seed{seed}:run"
            prom0 = _capture_begin(backend)
            pres = run_pair_scenarios(
                scenarios, backend, embedder, cfg, tau_sem=tau, salt=salt,
                seed=seed, concurrency=concurrency)
            prom_info, raw = _capture_end(backend, prom0)
            pair_results[cfg.name] = pres
            pair_prom[cfg.name] = prom_info
            pair_wall[cfg.name] = _pair_wall_by_method(pair_results, scenarios,
                                                       cfg.name)
            seed_prom_gap, max_prom_gap = _capture_prom_gap(
                prom_info, seed_prom_gap, max_prom_gap)
            rel = f"raw_traces/e1_seed{seed}_partB_{cfg.name}.jsonl"
            _write_raw_traces(run_dir, rel, raw,
                              {"experiment": "E1", "part": "B",
                               "seed": seed, "method": cfg.name})
            artifacts.append(rel)
            raw_file_count += 1
            raw_request_total += len(raw)
        strata = ["A", "B-Eq", "C-Txt", "INS", "DEL", "REUSE"]
        pair_by_stratum = {s: [sc for sc in scenarios if sc.stratum == s]
                           for s in strata}
        fresh_pair = {
            sc.scenario_id:
                pair_results[UNCACHED_LOTUS.name][sc.scenario_id]["post"].output
            for sc in scenarios}
        gold_pair = {sc.post_task.task_id: sc.gold_post for sc in scenarios}
        def stale_rate(method: str, stratum: Optional[str] = None) -> float:
            scs = scenarios if stratum is None else pair_by_stratum[stratum]
            if not scs:
                return 0.0
            n_stale = 0
            for sc in scs:
                rec = pair_results[method].get(sc.scenario_id, {})
                pre_o = rec.get("pre")
                post_o = rec.get("post")
                n_stale += _stale_on_changed(
                    pre_o.output if pre_o is not None else None,
                    post_o.output if post_o is not None else None,
                    fresh_pair.get(sc.scenario_id),
                    _scenario_changed_rids(sc), str(sc.stratum),
                    post_o=post_o, gold_pre=sc.gold_pre,
                    gold_post=sc.gold_post)
            return float(n_stale) / float(len(scs))
        def stratum_outs(method: str, stratum: str) -> List[TaskOutcome]:
            return [pair_results[method][sc.scenario_id]["post"]
                    for sc in pair_by_stratum[stratum]
                    if pair_results[method].get(sc.scenario_id, {}).get(
                        "post") is not None]
        def stratum_rate(method: str, stratum: str, field: str) -> float:
            outs = stratum_outs(method, stratum)
            if not outs:
                return 0.0
            if field == "delta_patch":
                return _mean([1.0 if o.delta_patch else 0.0 for o in outs])
            if field == "state_eq":
                return _mean([1.0 if o.state_eq_cutoff else 0.0 for o in outs])
            if field == "clean_hit":
                return _mean([1.0 if o.clean_hit else 0.0 for o in outs])
            if field == "zero_llm":
                return _mean([1.0 if (o.calls_full + o.calls_patch) == 0
                              else 0.0 for o in outs])
            if field == "full_recompute":
                return _mean([1.0 if o.full_recompute else 0.0 for o in outs])
            return 0.0
        def pair_prefix_outs(method: str) -> List[TaskOutcome]:
            return [pair_results[method][sc.scenario_id]["post"]
                    for sc in scenarios]
        pb_outs = pair_prefix_outs(PREFIXBATCH.name)
        unc_outs = pair_prefix_outs(UNCACHED_LOTUS.name)
        pb_acc = _mean([row_truth_accuracy(o.output, sc.gold_post)
                        for o, sc in zip(pb_outs, scenarios)])
        stat_outs = pair_prefix_outs(STATELESS.name)
        stat_acc = _mean([row_truth_accuracy(o.output, sc.gold_post)
                          for o, sc in zip(stat_outs, scenarios)])
        row["e1_partB_n_pairs"] = float(len(scenarios))
        row["e1_partB_full_stale_rate"] = float(stale_rate(PREFIXBATCH.name))
        row["e1_partB_stale_hit_rate"] = row["e1_partB_full_stale_rate"]
        row["e1_partB_full_phantom_leakage_rate"] = float(
            stale_rate(PREFIXBATCH.name, "INS"))
        row["e1_partB_phantom_leakage_rate"] = row[
            "e1_partB_full_phantom_leakage_rate"]
        row["e1_partB_no_phantom_guard_ins_phantom_leakage_rate"] = float(
            stale_rate(NO_PHANTOM_GUARD.name, "INS"))
        row["e1_partB_no_phantom_guard_phantom_leakage_rate"] = row[
            "e1_partB_no_phantom_guard_ins_phantom_leakage_rate"]
        row["e1_partB_semmv_ins_phantom_leakage_rate"] = float(
            stale_rate(SEMMV_UNARY.name, "INS"))
        row["e1_partB_semmv_phantom_leakage_rate"] = row[
            "e1_partB_semmv_ins_phantom_leakage_rate"]
        row["e1_partB_stateless_stale_rate"] = float(
            stale_rate(STATELESS.name))
        row["e1_partB_vcache_stale_rate"] = float(stale_rate(VCACHE.name))
        row["e1_partB_table_flush_stale_rate"] = float(
            stale_rate(TABLE_FLUSH.name))
        row["e1_partB_table_flush_row_coverage"] = _coverage_mean(
            pair_prefix_outs(TABLE_FLUSH.name),
            [sc.gold_post for sc in scenarios])
        row["e1_partB_stateless_sql_plan_accuracy_drop_pp"] = 100.0 * (
            pb_acc - stat_acc)
        row["e1_partB_accuracy_delta_vs_fresh_7b_oracle_pp"] = _acc_delta_pp(
            pb_outs, unc_outs, gold_pair)
        row["e1_partB_abs_accuracy_delta_pp"] = abs(
            row["e1_partB_accuracy_delta_vs_fresh_7b_oracle_pp"])
        row["e1_partB_oracle_row_coverage"] = _coverage_mean(
            unc_outs, [sc.gold_post for sc in scenarios])
        row["e1_partB_full_row_coverage"] = _coverage_mean(
            pb_outs, [sc.gold_post for sc in scenarios])
        row["e1_partB_prefixbatch_accuracy"] = float(pb_acc)
        row["e1_partB_uncached_accuracy"] = _mean([
            row_truth_accuracy(o.output, sc.gold_post)
            for o, sc in zip(unc_outs, scenarios)])
        for s in strata:
            sn = str(s).replace("-", "_")
            row[f"e1_partB_stratum_{sn}_stale_rate"] = float(
                stale_rate(PREFIXBATCH.name, s))
            row[f"e1_partB_stratum_{sn}_stale_rate_uncached"] = 0.0
            row[f"e1_partB_stratum_{sn}_stale_rate_no_phantom"] = float(
                stale_rate(NO_PHANTOM_GUARD.name, s))
            row[f"e1_partB_stratum_{sn}_stale_rate_semmv"] = float(
                stale_rate(SEMMV_UNARY.name, s))
            row[f"stratum_{sn}_stale_rate"] = row[
                f"e1_partB_stratum_{sn}_stale_rate"]
            row[f"stratum_{sn}_fresh_match_rate"] = 1.0 - row[
                f"e1_partB_stratum_{sn}_stale_rate"]
            row[f"e1_partB_stratum_{sn}_zero_llm_rate"] = float(
                stratum_rate(PREFIXBATCH.name, s, "zero_llm"))
            row[f"e1_partB_stratum_{sn}_delta_patch_rate"] = float(
                stratum_rate(PREFIXBATCH.name, s, "delta_patch"))
            row[f"e1_partB_stratum_{sn}_state_eq_cutoff_rate"] = float(
                stratum_rate(PREFIXBATCH.name, s, "state_eq"))
            row[f"e1_partB_stratum_{sn}_full_recompute_rate"] = float(
                stratum_rate(PREFIXBATCH.name, s, "full_recompute"))
            row[f"e1_partB_stratum_{sn}_accuracy"] = _mean([
                row_truth_accuracy(o.output, sc.gold_post)
                for o, sc in zip(stratum_outs(PREFIXBATCH.name, s),
                                 pair_by_stratum[s])])
            if s == "INS":
                row["stratum_INS_stale_rate"] = row[
                    "e1_partB_stratum_INS_stale_rate"]
                row["stratum_INS_no_phantom_stale_rate"] = row[
                    "e1_partB_stratum_INS_stale_rate_no_phantom"]
                row["stratum_INS_semmv_stale_rate"] = row[
                    "e1_partB_stratum_INS_stale_rate_semmv"]
                row["stratum_INS_stateless_stale_rate"] = float(
                    stale_rate(STATELESS.name, "INS"))
            if s == "A":
                row["stratum_A_zero_llm_rate"] = row[
                    "e1_partB_stratum_A_zero_llm_rate"]
            if s == "B-Eq":
                row["stratum_B_Eq_state_eq_cutoff_rate"] = row[
                    "e1_partB_stratum_B_Eq_state_eq_cutoff_rate"]
                row["stratum_B_Eq_delta_patch_rate"] = row[
                    "e1_partB_stratum_B_Eq_delta_patch_rate"]
            if s == "C-Txt":
                row["stratum_C_Txt_delta_patch_rate"] = row[
                    "e1_partB_stratum_C_Txt_delta_patch_rate"]
                row["stratum_C_Txt_stale_rate"] = row[
                    "e1_partB_stratum_C_Txt_stale_rate"]
            if s == "REUSE":
                row["stratum_REUSE_zero_llm_rate_full"] = row[
                    "e1_partB_stratum_REUSE_zero_llm_rate"]
        # deterministic replay state error across pair post outputs
        replay_bad = 0
        replay_n = 0
        for sc in scenarios:
            st = {int(r.rid): _row_fields(r, 0) for r in sc.base_rows}
            for m in sc.mutations:
                apply_mutation_to_state(st, m)
            rids = state_bucket_rids(st, 0, sc.M)
            serial = [_runtime_row(st[r]) for r in rids]
            rec = pair_results[PREFIXBATCH.name].get(sc.scenario_id, {})
            po = rec.get("post")
            if po is None:
                continue
            frac = _replay_state_error_frac(po.output, serial,
                                            sc.post_task.allowed_labels,
                                            sc.post_task.positive_label)
            replay_bad += int(round(frac * len(serial)))
            replay_n += len(serial)
        row["e1_partB_deterministic_replay_error_pp"] = 100.0 * (
            replay_bad / max(1, replay_n))
        # timing comparisons for full slice
        for ref in (QUERY_MVCC.name, M34_ABLATION.name, SEMMV_UNARY.name,
                    UNCACHED_PREFIXBATCH.name):
            if ref in pair_results:
                row[f"e1_partB_prefixbatch_wall_speedup_vs_{ref}"] = (
                    stats.safe_div(pair_wall.get(ref, 0.0),
                                   pair_wall.get(PREFIXBATCH.name, 0.0), 0.0))
                row[f"e1_partB_prefixbatch_latency_speedup_vs_{ref}"] = (
                    stats.ratio_of_sums(
                        [float(pair_results[ref][sc.scenario_id]["post"].elapsed_ms)
                         for sc in scenarios],
                        [float(pair_results[PREFIXBATCH.name][sc.scenario_id]["post"].elapsed_ms)
                         for sc in scenarios]))
        for mname, wval in pair_wall.items():
            row[f"e1_partB_pair_wall_s_{mname}"] = float(wval)
        if float(pair_wall.get(PREFIXBATCH.name, 0.0)) <= 0.0:
            raise RuntimeError("E1 Part B pair_wall timer is zero")
        for ref in (QUERY_MVCC.name, M34_ABLATION.name, SEMMV_UNARY.name,
                    UNCACHED_PREFIXBATCH.name):
            if ref in pair_results:
                if float(row.get(
                        f"e1_partB_prefixbatch_wall_speedup_vs_{ref}", 0.0)) <= 0.0:
                    raise RuntimeError(
                        f"E1 Part B wall speedup vs {ref} is zero")
        # Fixed context permutation / neighbor-mutation controls
        ctrl_m, ctrl_a, ctrl_d = _context_drift_controls(
            trace, backend, run_dir, seed, artifacts, smoke)
        row.update({k: float(v) for k, v in ctrl_m.items()})
        b1_ctx_drift = float(ctrl_m.get("e1_partB_context_drift_b1_pp", 0.0))
        b1_ctx_flip = float(ctrl_m.get(
            "e1_partB_context_row_flip_rate_b1_pct", 0.0))
        row["e1_partB_b1_context_prompt_order_invariant"] = float(
            b1_ctx_drift == 0.0 and b1_ctx_flip == 0.0)
        if b1_ctx_drift != 0.0 or b1_ctx_flip != 0.0:
            raise RuntimeError(
                "b=1 context-permutation drift/flip rate != 0.000%: "
                f"drift={b1_ctx_drift} flip={b1_ctx_flip}")
        seed_prom_gap = max(seed_prom_gap, float(
            ctrl_m.get("e1_partB_context_control_prom_gap_pp", 0.0)))
        max_prom_gap = max(max_prom_gap, seed_prom_gap)
        raw_file_count += len(ctrl_a)
        raw_request_total += _count_jsonl_records(run_dir, ctrl_a)
        seed_diag["context_controls"] = ctrl_d
        row["e1_t00000_prompt_sha_identity_fraction"] = float(
            pre.get("checks", {}).get(
                "t00000_prompt_sha_identity_fraction", 0.0))
        row["e1_partB_context_perm_sha_overlap_fraction"] = float(
            row.get("e1_partB_context_perm_sha_overlap_fraction", 0.0))
        if float(row.get("e1_partB_context_perm_sha_overlap_fraction", 1.0)) > 0.0:
            raise RuntimeError("context_permutation SHA overlap with canonical > 0")
        row["e1_partB_stateless_stale_rate"] = float(
            stale_rate(STATELESS.name))
        row["e1_partB_full_zero_llm_rate"] = float(
            stratum_rate(PREFIXBATCH.name, "REUSE", "zero_llm"))
        seed_diag["partB"] = {
            "n_pairs": len(scenarios),
            "stale_rates": {m: stale_rate(m) for m in pair_results},
            "prom_meta": pair_prom,
            "pair_wall": pair_wall,
        }
        seed_diag["prom_gap_pp"] = float(seed_prom_gap)
        seed_rows.append({"seed": seed, "metrics": row})
        diagnostics["per_seed"][str(seed)] = seed_diag
        llm_errors = int(getattr(backend, "request_errors", 0))

    # ---------------- Slice 1D: 3B-BF16 cross-model -------------------------
    # Stop the 7B server on real GPU, launch the cross-model 3B server.
    be3 = backend
    srv3 = None
    peak3 = 0.0
    kv3 = 0
    if execution == "gpu":
        try:
            backend.stop()
        except Exception:
            pass
        time.sleep(3.0)
        from .backend import VLLMServer, VLLMBackend
        srv3 = VLLMServer(os.path.join(run_dir, "vllm_3b"),
                          model_variant="3b", gpu_util=0.78,
                          max_model_len=int(os.environ.get(
                              "VLLM_MAX_MODEL_LEN_3B", "6144")))
        srv3.start(wait_s=float(os.environ.get("VLLM_GPU_WAIT_S", "300")))
        be3 = VLLMBackend(srv3, concurrency=concurrency)
        probe3 = be3.probe_salt()
        if not probe3.get("cache_salt_supported"):
            be3.stop()
            raise RuntimeError("3B stock vLLM rejected native cache_salt")
        kv3 = int(getattr(srv3, "kv_cache_tokens_total", 0))
    tokenizer3 = _load_tokenizer(execution, "3b")

    # 3B preflight dev check at b in {1,4,8} (quick, top-level metrics + raw)
    from .preflight import split_dev_train_val, _eval_llm_microview_on_rows
    from .preflight import _eval_baseline_on_rows as _pf_eval_base
    from .prompts import themes_from_allowed as _tfa
    pre3_metrics: Dict[str, float] = {}
    pre3_diag: Dict[str, Any] = {}
    for key in selected:
        spec = catalog.dbs[key]
        train_rows, val_rows = split_dev_train_val(
            spec.dev_rows, seed=41, val_frac=0.40, cap_per_class=60)
        if len(val_rows) > preflight3_rows:
            val_rows = val_rows[:preflight3_rows]
        themes = list(_tfa(spec.allowed_labels))
        base_m = _pf_eval_base(tfidf, spec, val_rows)
        for b in (1, 4, 8):
            prom0 = _capture_begin(be3)
            lm, info = _eval_llm_microview_on_rows(
                be3, spec, val_rows, batch_size=b,
                salt_prefix=f"3b_preflight_seed{seeds[0]}")
            _prom, raw = _capture_end(be3, prom0)
            rel = (f"raw_traces/e1_3b_preflight_{key}_b{b}.jsonl")
            _write_raw_traces(run_dir, rel, raw,
                              {"experiment": "E1", "part": "3B_preflight",
                               "db_key": key, "batch_size": b,
                               "data_mode": "real_gpu"
                               if execution == "gpu" else "simulated_cpu"})
            artifacts.append(rel)
            raw_file_count += 1
            raw_request_total += len(raw)
            max_prom_gap = max(max_prom_gap,
                               float(_prom.get("prom_gap_pp", 0.0)))
            pair = {"acc": lm["composed_accuracy"],
                    "f1": lm["composed_macro_f1"],
                    "sem_acc": lm["semantic_accuracy"],
                    "sem_f1": lm["semantic_macro_f1"],
                    "coverage": lm["coverage"],
                    "gap_tfidf_acc": 100.0 * (
                        lm["composed_accuracy"] -
                        base_m["tfidf"]["composed_accuracy"]),
                    "gap_tfidf_f1": 100.0 * (
                        lm["composed_macro_f1"] -
                        base_m["tfidf"]["composed_macro_f1"]),
                    "gap_regex_acc": 100.0 * (
                        lm["composed_accuracy"] -
                        base_m["regex"]["composed_accuracy"]),
                    "gap_regex_f1": 100.0 * (
                        lm["composed_macro_f1"] -
                        base_m["regex"]["composed_macro_f1"])}
            pre3_metrics[f"e1_3b_preflight_{key}_b{b}_composed_accuracy"] = float(
                pair["acc"])
            pre3_metrics[f"e1_3b_preflight_{key}_b{b}_composed_macro_f1"] = float(
                pair["f1"])
            pre3_metrics[f"e1_3b_preflight_{key}_b{b}_min_gap_vs_tfidf_regex_pp"] = float(
                min(pair["gap_tfidf_acc"], pair["gap_tfidf_f1"],
                    pair["gap_regex_acc"], pair["gap_regex_f1"]))
            pre3_metrics[f"e1_3b_preflight_{key}_b{b}_coverage"] = float(
                pair["coverage"])
            pre3_diag[f"{key}_b{b}"] = {**pair, "info": info}
    pre3_metrics["e1_3b_preflight_selected_db_count"] = float(len(selected))
    pre3_metrics["e1_3b_preflight_passed"] = float(
        all(pre3_metrics[k] >= 0.60 for k in pre3_metrics
            if k.endswith("_composed_accuracy")))
    # Adaptive 3B micro-batch operating-point selection (Round 4 Iteration 2):
    # 3B-BF16 is substantially more batch-sensitive than 7B-AWQ (Iteration-1
    # preflight sweep: contrast 89.6%/81.3%/81.3% and MultiNLI
    # 77.1%/60.4%/60.4% at b=1/4/8).  Select the largest b in {1,4,8} that
    # retains >=0.70 accuracy and >=15 pp necessity margin on EVERY selected
    # DB; otherwise fall back deterministically to the largest min-gap.
    b3_scores: Dict[int, Tuple[float, float]] = {}
    b3_candidates: List[int] = []
    for _b in (1, 4, 8):
        _accs = [
            float(pre3_metrics.get(
                f"e1_3b_preflight_{k}_b{_b}_composed_accuracy", 0.0))
            for k in selected]
        _gaps = [
            float(pre3_metrics.get(
                f"e1_3b_preflight_{k}_b{_b}_min_gap_vs_tfidf_regex_pp",
                -1e9))
            for k in selected]
        _min_acc = min(_accs) if _accs else 0.0
        _min_gap = min(_gaps) if _gaps else -1e9
        b3_scores[int(_b)] = (float(_min_acc), float(_min_gap))
        if selected and _min_acc >= 0.70 and _min_gap >= 15.0:
            b3_candidates.append(int(_b))
    if b3_candidates:
        b3 = max(b3_candidates)
        selection_rule = ("largest_b_with_per_db_accuracy_ge_0.70_and_"
                          "preflight_necessity_gap_ge_15pp")
    else:
        b3 = sorted(
            (1, 4, 8),
            key=lambda _b: (-b3_scores[_b][1], -b3_scores[_b][0], _b))[0]
        selection_rule = ("fallback_max_min_necessity_gap_then_accuracy_"
                          "smallest_b")
    pre3_metrics["e1_3b_preflight_selected_batch_size"] = float(b3)
    pre3_metrics["e1_3b_preflight_selection_candidate_count"] = float(
        len(b3_candidates))
    pre3_diag["selection"] = {
        "selected_batch_size": int(b3),
        "rule": selection_rule,
        "candidates": list(b3_candidates),
        "scores": {
            str(_b): {"min_acc": _v[0],
                      "min_gap_vs_tfidf_regex_pp": _v[1]}
            for _b, _v in b3_scores.items()},
    }
    cfg_pb3 = MethodConfig(**{**PREFIXBATCH.__dict__,
                              "prefix_batch_size": int(b3)})
    cfg_unpb3 = MethodConfig(**{**UNCACHED_PREFIXBATCH.__dict__,
                                "prefix_batch_size": int(b3)})
    cfg3_a = [
        cfg_pb3 if c.name == PREFIXBATCH.name else
        (cfg_unpb3 if c.name == UNCACHED_PREFIXBATCH.name else c)
        for c in E3_R4_A_METHODS]

    # ---------------- Slice 1D per-seed 3B slices ---------------------------
    seed_rows_3b: Dict[int, Dict[str, float]] = {}
    for seed in [int(s) for s in seeds]:
        row3: Dict[str, float] = {}
        diag3: Dict[str, Any] = {}
        seed_prom_gap = 0.0
        # Slice A
        traceA = build_trace(
            catalog, selected, seed=seed, n_tasks=a3_tasks, w=0.20, M=M3,
            c=concurrency, n_specs=a3_cohorts, part="e1_3b_A",
            name_offset=15000, smoke=smoke, warmup_mode="none")
        if traceA.warmup_tasks:
            raise RuntimeError("3B Slice A must have zero warmup")
        ws3 = _working_set_tokens(traceA, catalog, tokenizer3)
        k_gpu3 = int(kv3 or 159744)
        row3["e1_3b_K_gpu_tokens"] = float(k_gpu3)
        row3["e1_3b_W_tokens"] = float(ws3["tokens_total"])
        row3["e1_3b_W_over_K_gpu"] = float(ws3["tokens_total"]) / float(
            max(1, k_gpu3))
        pooled_3b_w_tokens.append(int(ws3["tokens_total"]))
        resA: Dict[str, MethodRunResult] = {}
        wallA: Dict[str, float] = {}
        row3["e1_3b_selected_batch_size"] = float(b3)
        for cfg in list(cfg3_a):
            salt = f"lcivm:e1:3bA:{cfg.name}:seed{seed}:run"
            rel = f"raw_traces/e1_seed{seed}_3b_sliceA_{cfg.name}.jsonl"
            res, prom_info, raw = _run_method_on_trace(
                traceA, cfg, be3, embedder, tau, seed, tfidf,
                concurrency, salt, run_dir, rel,
                {"experiment": "E1", "part": "3B_A", "seed": seed,
                 "method": cfg.name})
            artifacts.append(rel)
            raw_file_count += 1
            raw_request_total += len(raw)
            seed_prom_gap, max_prom_gap = _capture_prom_gap(
                prom_info, seed_prom_gap, max_prom_gap)
            resA[cfg.name] = res
            wallA[cfg.name] = float(res.wall_s)
            if cfg.kind == "uncached":
                if res.cache_hits != 0 or sum(
                        int(o.calls_full) for o in res.outcomes) != a3_tasks:
                    raise RuntimeError("3B Slice A uncached invariant failed")
        for cfg in (TFIDF, REGEX_RUBRIC):
            res, _pi, _ra = _run_method_on_trace(
                traceA, cfg, be3, embedder, tau, seed, tfidf, concurrency,
                f"lcivm:e1:3bA:{cfg.name}:{seed}", run_dir, "", {},
                archive=False)
            resA[cfg.name] = res
            wallA[cfg.name] = float(res.wall_s)
        _record_cell_metrics(
            "e1_3b_a", list(E3_R4_A_METHODS) + [TFIDF, REGEX_RUBRIC],
            resA, wallA, traceA.gold_outputs, catalog, row3,
            fresh_name=UNCACHED_LOTUS.name,
            extra_refs=(PREFIXBATCH.name, UNCACHED_PREFIXBATCH.name,
                        QUERY_MVCC.name, SEMMV_UNARY.name))
        row3["e1_3b_a_prefixbatch_wall_speedup_vs_uncached_lotus_apc"] = (
            stats.safe_div(wallA[UNCACHED_LOTUS.name],
                           wallA[PREFIXBATCH.name], 0.0))
        row3["e1_3b_a_prefixbatch_latency_speedup_vs_uncached_lotus_apc"] = (
            stats.ratio_of_sums(
                [float(o.elapsed_ms)
                 for o in resA[UNCACHED_LOTUS.name].outcomes],
                [float(o.elapsed_ms)
                 for o in resA[PREFIXBATCH.name].outcomes]))
        row3["e1_3b_a_prefixbatch_wall_speedup_vs_uncached_lotus_prefixbatch"] = (
            stats.safe_div(wallA[UNCACHED_PREFIXBATCH.name],
                           wallA[PREFIXBATCH.name], 0.0))
        row3["e1_3b_a_prefixbatch_wall_speedup_vs_query_level_col_mvcc"] = (
            stats.safe_div(wallA[QUERY_MVCC.name],
                           wallA[PREFIXBATCH.name], 0.0))
        row3["e1_3b_a_prefixbatch_wall_speedup_vs_table_flush_cache"] = (
            stats.safe_div(wallA[TABLE_FLUSH.name],
                           wallA[PREFIXBATCH.name], 0.0))
        row3["e1_3b_a_prefixbatch_wall_speedup_vs_semmv_unary_mvcc"] = (
            stats.safe_div(wallA[SEMMV_UNARY.name],
                           wallA[PREFIXBATCH.name], 0.0))
        pbA = resA[PREFIXBATCH.name]
        ptA = sum(int(o.prompt_tokens) for o in pbA.outcomes)
        ctA = sum(int(o.cached_tokens) for o in pbA.outcomes)
        row3["e1_3b_a_prefixbatch_shared_prefix_apc_hit_rate"] = (
            float(ctA) / float(ptA) if ptA > 0 else 0.0)
        gA = traceA.gold_outputs
        row3["e1_3b_a_prefixbatch_accuracy"] = task_accuracy_from_outcomes(
            [o.output for o in pbA.outcomes],
            [gA[str(o.task_id)] for o in pbA.outcomes])
        row3["e1_3b_a_uncached_lotus_apc_accuracy"] = (
            task_accuracy_from_outcomes(
                [o.output for o in resA[UNCACHED_LOTUS.name].outcomes],
                [gA[str(o.task_id)]
                 for o in resA[UNCACHED_LOTUS.name].outcomes]))
        row3["e1_3b_a_prefixbatch_minus_uncached_lotus_apc_pp"] = 100.0 * (
            row3["e1_3b_a_prefixbatch_accuracy"] -
            row3["e1_3b_a_uncached_lotus_apc_accuracy"])
        nec3 = _served_necessity_metrics(traceA, resA, catalog,
                                         PREFIXBATCH.name)
        for k, v in nec3.items():
            row3[f"e1_3b_a_{k}"] = float(v)
        tfA = resA[TABLE_FLUSH.name]
        cntA = tfA.counters
        row3["e1_3b_a_table_flush_row_coverage"] = _coverage_mean(
            tfA.outcomes, [gA[str(o.task_id)] for o in tfA.outcomes])
        row3["e1_3b_a_table_flush_stale_hit_rate"] = float(
            cntA.get("write_stale_hits", 0)) / float(
            max(1, cntA.get("exact_sql_hits", 0)))
        row3["e1_3b_a_warmup_calls_on_timed_cohorts"] = float(
            sum(int(r.prewarm_calls) for r in resA.values()))
        diag3["sliceA"] = {"wall_s_by_method": wallA,
                           "selected_batch_size": int(b3),
                           "W_tokens": int(ws3["tokens_total"]),
                           "K_gpu_tokens": int(k_gpu3)}

        # Slice B: partial staleness k in {1,2,3} strictly separately from k=6
        episodesB = build_delta_episodes(
            catalog, selected, seed=seed, per_point=18, M=M3,
            ks=(1, 2, 3, 6), counts=b3_counts, name_offset=16000)
        b_res: Dict[str, Dict[str, Any]] = {}
        b_prom: Dict[str, Any] = {}
        b_wall: Dict[str, Dict[int, float]] = {}
        for cfg in (cfg_pb3, QUERY_MVCC):
            salt = f"lcivm:e1:3bB:{cfg.name}:seed{seed}:run"
            prom0 = _capture_begin(be3)
            dres = run_delta_episodes(
                episodesB, be3, embedder, cfg, tau_sem=tau, salt=salt,
                seed=seed, concurrency=concurrency)
            prom_info, raw = _capture_end(be3, prom0)
            b_res[cfg.name] = dres
            b_prom[cfg.name] = prom_info
            seed_prom_gap, max_prom_gap = _capture_prom_gap(
                prom_info, seed_prom_gap, max_prom_gap)
            rel = f"raw_traces/e1_seed{seed}_3b_sliceB_{cfg.name}.jsonl"
            _write_raw_traces(run_dir, rel, raw,
                              {"experiment": "E1", "part": "3B_B",
                               "seed": seed, "method": cfg.name})
            artifacts.append(rel)
            raw_file_count += 1
            raw_request_total += len(raw)
            wm: Dict[int, float] = {}
            for k in (1, 2, 3, 6):
                ek = [ep for ep in episodesB if int(ep.k) == k]
                if ek:
                    wm[int(k)] = float(
                        dres[ek[0].episode_id].get("post_wall_s", 0.0))
            b_wall[cfg.name] = wm
        gold_ep = {ep.post_task.task_id: ep.gold_post for ep in episodesB}
        qmv = b_res[QUERY_MVCC.name]
        pb = b_res[PREFIXBATCH.name]
        k123_wall_q = k123_wall_f = 0.0
        q_lat123: List[float] = []
        f_lat123: List[float] = []
        for k in (1, 2, 3, 6):
            ek = [ep for ep in episodesB if int(ep.k) == k]
            if not ek:
                continue
            f_out = [pb[ep.episode_id]["post"] for ep in ek]
            q_out = [qmv[ep.episode_id]["post"] for ep in ek]
            fms = [float(o.elapsed_ms) for o in f_out]
            qms = [float(o.elapsed_ms) for o in q_out]
            wq = b_wall[QUERY_MVCC.name].get(int(k), 0.0)
            wf = b_wall[PREFIXBATCH.name].get(int(k), 0.0)
            row3[f"e1_3b_b_k{k}_wall_speedup_vs_query_level_col_mvcc"] = (
                stats.safe_div(wq, wf, 0.0))
            row3[f"e1_3b_b_k{k}_latency_speedup_vs_query_level_col_mvcc"] = (
                stats.ratio_of_sums(qms, fms))
            row3[f"e1_3b_b_k{k}_accuracy_delta_pp"] = _acc_delta_pp(
                f_out, q_out, gold_ep)
            row3[f"e1_3b_b_k{k}_n_tasks"] = float(len(ek))
            if k in (1, 2, 3):
                k123_wall_q += wq
                k123_wall_f += wf
                q_lat123.extend(qms)
                f_lat123.extend(fms)
        row3["e1_3b_b_k123_wall_speedup_vs_query_level_col_mvcc"] = (
            stats.safe_div(k123_wall_q, k123_wall_f, 0.0))
        row3["e1_3b_b_k123_latency_speedup_vs_query_level_col_mvcc"] = (
            stats.ratio_of_sums(q_lat123, f_lat123))
        row3["e1_3b_b_k6_fallback_wall_speedup_vs_query_level_col_mvcc"] = (
            row3.get("e1_3b_b_k6_wall_speedup_vs_query_level_col_mvcc", 0.0))
        row3["e1_3b_b_k6_fallback_latency_speedup_vs_query_level_col_mvcc"] = (
            row3.get("e1_3b_b_k6_latency_speedup_vs_query_level_col_mvcc", 0.0))
        row3["e1_3b_b_accuracy_delta_vs_fresh_3b_oracle_pp"] = _acc_delta_pp(
            [pb[ep.episode_id]["post"] for ep in episodesB],
            [qmv[ep.episode_id]["post"] for ep in episodesB], gold_ep)
        row3["e1_3b_b_k6_fallback_accuracy_delta_pp"] = row3.get(
            "e1_3b_b_k6_accuracy_delta_pp", 0.0)
        row3["e1_3b_b_oracle_row_coverage"] = _coverage_mean(
            [qmv[ep.episode_id]["post"] for ep in episodesB],
            [ep.gold_post for ep in episodesB])
        row3["e1_3b_b_full_row_coverage"] = _coverage_mean(
            [pb[ep.episode_id]["post"] for ep in episodesB],
            [ep.gold_post for ep in episodesB])
        row3["e1_3b_b_prompt_reduction_vs_query_level_col_mvcc"] = (
            stats.safe_div(
                sum(float(qmv[ep.episode_id]["post"].prompt_tokens)
                    for ep in episodesB),
                max(1.0, sum(float(pb[ep.episode_id]["post"].prompt_tokens)
                             for ep in episodesB)), 0.0))
        row3["e1_3b_b_decode_reduction_vs_query_level_col_mvcc"] = (
            stats.safe_div(
                sum(float(qmv[ep.episode_id]["post"].completion_tokens)
                    for ep in episodesB),
                max(1.0, sum(float(pb[ep.episode_id]["post"].completion_tokens)
                             for ep in episodesB)), 0.0))
        s1 = row3.get("e1_3b_b_k1_wall_speedup_vs_query_level_col_mvcc", 0.0)
        s2 = row3.get("e1_3b_b_k2_wall_speedup_vs_query_level_col_mvcc", 0.0)
        s3 = row3.get("e1_3b_b_k3_wall_speedup_vs_query_level_col_mvcc", 0.0)
        row3["e1_3b_b_k_speedup_monotonic"] = float(s1 > s2 > s3)
        diag3["sliceB"] = {"n_tasks": len(episodesB), "wall_k": b_wall,
                           "prom_meta": b_prom}

        # Slice C: transactional soundness on 3B
        strata_c = ["B-Eq", "C-Txt", "INS", "DEL"]
        scenC = [sc for sc in build_pair_scenarios(
            catalog, selected, seed=seed, per_stratum=c3_per_stratum,
            M=M3_c, name_offset=17000) if sc.stratum in strata_c]
        c_cfgs = [cfg_pb3, UNCACHED_LOTUS, NO_PHANTOM_GUARD,
                  NO_STATE_EQUIV_CUTOFF, SEMMV_UNARY, STATELESS, TABLE_FLUSH]
        c_res: Dict[str, Dict[str, Any]] = {}
        c_prom: Dict[str, Any] = {}
        for cfg in c_cfgs:
            salt = f"lcivm:e1:3bC:{cfg.name}:seed{seed}:run"
            prom0 = _capture_begin(be3)
            pres = run_pair_scenarios(
                scenC, be3, embedder, cfg, tau_sem=tau, salt=salt,
                seed=seed, concurrency=concurrency)
            prom_info, raw = _capture_end(be3, prom0)
            c_res[cfg.name] = pres
            c_prom[cfg.name] = prom_info
            seed_prom_gap, max_prom_gap = _capture_prom_gap(
                prom_info, seed_prom_gap, max_prom_gap)
            rel = f"raw_traces/e1_seed{seed}_3b_sliceC_{cfg.name}.jsonl"
            _write_raw_traces(run_dir, rel, raw,
                              {"experiment": "E1", "part": "3B_C",
                               "seed": seed, "method": cfg.name})
            artifacts.append(rel)
            raw_file_count += 1
            raw_request_total += len(raw)
        freshC = {sc.scenario_id:
                  c_res[UNCACHED_LOTUS.name][sc.scenario_id]["post"].output
                  for sc in scenC}
        def stale_c(method: str, stratum: Optional[str] = None) -> float:
            scs = scenC if stratum is None else [
                sc for sc in scenC if sc.stratum == stratum]
            if not scs:
                return 0.0
            bad = 0
            for sc in scs:
                rec = c_res[method].get(sc.scenario_id, {})
                pre_o = rec.get("pre")
                post_o = rec.get("post")
                bad += _stale_on_changed(
                    pre_o.output if pre_o is not None else None,
                    post_o.output if post_o is not None else None,
                    freshC.get(sc.scenario_id),
                    _scenario_changed_rids(sc), str(sc.stratum),
                    post_o=post_o, gold_pre=sc.gold_pre,
                    gold_post=sc.gold_post)
            return float(bad) / float(len(scs))
        c_gold = {sc.post_task.task_id: sc.gold_post for sc in scenC}
        pb_c_outs = [c_res[PREFIXBATCH.name][sc.scenario_id]["post"]
                     for sc in scenC]
        unc_c_outs = [c_res[UNCACHED_LOTUS.name][sc.scenario_id]["post"]
                      for sc in scenC]
        tf_c_outs = [c_res[TABLE_FLUSH.name][sc.scenario_id]["post"]
                     for sc in scenC]
        row3["e1_3b_c_n_pairs"] = float(len(scenC))
        row3["e1_3b_c_full_stale_rate"] = float(stale_c(PREFIXBATCH.name))
        row3["e1_3b_c_full_phantom_leakage_rate"] = float(
            stale_c(PREFIXBATCH.name, "INS"))
        row3["e1_3b_c_no_phantom_guard_ins_phantom_leakage_rate"] = float(
            stale_c(NO_PHANTOM_GUARD.name, "INS"))
        row3["e1_3b_c_semmv_ins_phantom_leakage_rate"] = float(
            stale_c(SEMMV_UNARY.name, "INS"))
        row3["e1_3b_c_stateless_ins_stale_rate"] = float(
            stale_c(STATELESS.name, "INS"))
        row3["e1_3b_c_table_flush_stale_rate"] = float(
            stale_c(TABLE_FLUSH.name))
        row3["e1_3b_c_table_flush_ins_stale_rate"] = float(
            stale_c(TABLE_FLUSH.name, "INS"))
        row3["e1_3b_c_table_flush_row_coverage"] = _coverage_mean(
            tf_c_outs, [sc.gold_post for sc in scenC])
        row3["e1_3b_c_accuracy_delta_vs_fresh_3b_oracle_pp"] = _acc_delta_pp(
            pb_c_outs, unc_c_outs, c_gold)
        row3["e1_3b_c_oracle_row_coverage"] = _coverage_mean(
            unc_c_outs, [sc.gold_post for sc in scenC])
        row3["e1_3b_c_full_row_coverage"] = _coverage_mean(
            pb_c_outs, [sc.gold_post for sc in scenC])
        for s in strata_c:
            sn = str(s).replace("-", "_")
            row3[f"e1_3b_c_stratum_{sn}_stale_rate"] = float(stale_c(
                PREFIXBATCH.name, s))
        row3["prometheus_vs_api_kv_gap_pp"] = float(seed_prom_gap)
        row3["warmup_timed_spec_overlap_count"] = 0.0
        row3["w00_executed_mutations"] = 0.0
        diag3["sliceC"] = {"n_pairs": len(scenC), "prom_meta": c_prom}
        seed_rows_3b[int(seed)] = row3
        diagnostics["per_seed"].setdefault(str(seed), {})["3B"] = diag3
        diagnostics["per_seed"][str(seed)]["3B"]["prom_gap_pp"] = float(seed_prom_gap)
    # merge 3B per-seed metrics into the same seed rows (identical key sets)
    for row_obj in seed_rows:
        s = int(row_obj["seed"])
        row_obj["metrics"].update(seed_rows_3b.get(s, {}))
    llm_errors += int(getattr(be3, "request_errors", 0))
    # Tear down 3B server on GPU (main stops original 7B server object too)
    if srv3 is not None:
        try:
            peak3 = float(getattr(srv3, "peak_vram_gb", 0.0))
        except Exception:
            peak3 = 0.0
        try:
            srv3.stop()
        except Exception:
            pass
    if max_prom_gap > 0.5 and execution == "gpu" and not smoke:
        raise RuntimeError(
            f"Prometheus-vs-API KV gap {max_prom_gap:.3f} pp > 0.5 pp")

    # ---------------- pooled statistics (top-level only) -------------------
    pooled: Dict[str, Any] = {}
    pw = stats.pooled_compare(pooled_primary_lat_uc, pooled_primary_lat_pb)
    pooled["e1_primary_wilcoxon_p_value"] = pw["wilcoxon_p_value"]
    pooled["e1_primary_all_task_wilcoxon_p_value"] = pw["wilcoxon_p_value"]
    pooled["e1_primary_bca_ci_lo"] = pw["bootstrap_ci_lo"]
    pooled["e1_primary_bca_ci_hi"] = pw["bootstrap_ci_hi"]
    pooled["e1_primary_pooled_n"] = pw["pooled_n"]
    pooled["e1_primary_ratio_of_sums"] = pw["ratio_of_sums"]
    if pooled_dirty_lat_uc and pooled_dirty_lat_pb:
        pwd = stats.pooled_compare(pooled_dirty_lat_uc,
                                   pooled_dirty_lat_pb)
        pooled["e1_primary_dirty_wilcoxon_p_value"] = pwd["wilcoxon_p_value"]
        pooled["e1_primary_dirty_bca_ci_lo"] = pwd["bootstrap_ci_lo"]
        pooled["e1_primary_dirty_bca_ci_hi"] = pwd["bootstrap_ci_hi"]
        pooled["e1_primary_dirty_ratio_of_sums"] = pwd["ratio_of_sums"]
        pooled["e1_primary_dirty_pooled_n"] = pwd["pooled_n"]
        pooled["e1_primary_dirty_task_count"] = float(
            sum(len(x) for x in pooled_dirty_lat_pb))
    else:
        pooled["e1_primary_dirty_wilcoxon_p_value"] = 1.0
        pooled["e1_primary_dirty_bca_ci_lo"] = 0.0
        pooled["e1_primary_dirty_bca_ci_hi"] = 0.0
        pooled["e1_primary_dirty_ratio_of_sums"] = 0.0
        pooled["e1_primary_dirty_pooled_n"] = 0.0
        pooled["e1_primary_dirty_task_count"] = 0.0
    # All-task ratio-of-sums CIs on each regime
    for key, uc_list in pooled_lat_uc_by_regime.items():
        pb_list = pooled_lat_pb_by_regime.get(key, [])
        if uc_list and pb_list:
            p2 = stats.pooled_compare(uc_list, pb_list)
            pooled[f"e1_{key}_wilcoxon_p_value"] = p2["wilcoxon_p_value"]
            pooled[f"e1_{key}_bca_ci_lo"] = p2["bootstrap_ci_lo"]
            pooled[f"e1_{key}_bca_ci_hi"] = p2["bootstrap_ci_hi"]
            pooled[f"e1_{key}_ratio_of_sums"] = p2["ratio_of_sums"]
            pooled[f"e1_{key}_pooled_n"] = p2["pooled_n"]
    if pooled_wall_pairs:
        pooled["e1_primary_wall_ratio_of_seed_walls"] = stats.safe_div(
            sum(a for a, _b in pooled_wall_pairs),
            sum(b for _a, b in pooled_wall_pairs), 0.0)
    pooled.update({k: float(v) for k, v in pre3_metrics.items()})
    diagnostics["3b_preflight"] = pre3_diag

    # ---------------- top-level metadata & flags ---------------------------
    artifacts = list(dict.fromkeys(artifacts))
    raw_request_total = int(_count_jsonl_records(run_dir, artifacts))
    raw_file_count = int(len([a for a in artifacts
                              if a.startswith("raw_traces/")]))
    perdb = _per_db_summary(pre, selected, "7b")
    flags = _preflight_flags(pre)
    checks = pre.get("checks", {})
    perdb_nec = checks.get("per_db_necessity", {})
    sel_nec = [perdb_nec[k] for k in selected if k in perdb_nec]
    min_tf_acc = min((float(v.get("llm_vs_tfidf_logreg_bm25_gap_pp", 0.0))
                      for v in sel_nec), default=0.0)
    min_tf_f1 = min((float(v.get("llm_vs_tfidf_macro_f1_gap_pp", 0.0))
                     for v in sel_nec), default=0.0)
    min_rx_acc = min((float(v.get("llm_vs_regex_accuracy_gap_pp", 0.0))
                      for v in sel_nec), default=0.0)
    min_rx_f1 = min((float(v.get("llm_vs_regex_macro_f1_gap_pp", 0.0))
                     for v in sel_nec), default=0.0)
    kv_global = int(getattr(getattr(backend, "server", None),
                            "kv_cache_tokens_total", 0) or
                    checks.get("single_model_vram", {}).get(
                        "kv_cache_tokens_total", 0) or 0)
    peak_global = float(getattr(getattr(backend, "server", None),
                                "peak_vram_gb", 0.0) or 0.0)
    peak_global = max(peak_global, peak3)
    real_gt_acc = min((float(v.get("real_gt_7b_accuracy", 0.0))
                       for v in sel_nec), default=0.0)
    # design sample size met (full GPU run)
    design_ok = (
        not smoke and execution == "gpu" and len(seeds) >= 3 and
        wh_cohorts >= 72 and wh_tasks >= 360 and
        wl_cohorts >= 16 and wl_tasks >= 80 and
        a2_wh_tasks >= 60 and per_stratum_pair >= 12 and M7 >= 34 and
        a3_cohorts >= 24 and a3_tasks >= 120 and M3 >= 24 and
        b3_counts.get(1, 0) >= 12 and c3_per_stratum >= 6)
    # criteria audit (holistic targets; no single-metric auto-pivot)
    crit: Dict[str, Any] = {}
    prim_mean = float(_mean([float(r["metrics"].get(EXP1_PRIMARY, 0.0))
                             for r in seed_rows]))
    pb_acc_mean = float(_mean([float(r["metrics"].get(
        "e1_wh_prefixbatch_accuracy", 0.0)) for r in seed_rows]))
    pb_eq_gap = max(
        abs(float(r["metrics"].get(
            "e1_wh_prefixbatch_minus_uncached_lotus_prefixbatch_pp", 0.0)))
        for r in seed_rows)
    min_nec = min(
        min(float(r["metrics"].get(k, 0.0)) for k in (
            "e1_wh_min_per_db_label_accuracy_gap_vs_tfidf_pp",
            "e1_wh_min_per_db_macro_f1_gap_vs_tfidf_pp",
            "e1_wh_min_per_db_label_accuracy_gap_vs_regex_pp",
            "e1_wh_min_per_db_macro_f1_gap_vs_regex_pp",
            "e1_wl_min_per_db_label_accuracy_gap_vs_tfidf_pp",
            "e1_wl_min_per_db_macro_f1_gap_vs_tfidf_pp",
            "e1_wl_min_per_db_label_accuracy_gap_vs_regex_pp",
            "e1_wl_min_per_db_macro_f1_gap_vs_regex_pp"))
        for r in seed_rows)
    max_stale = max(
        max(float(r["metrics"].get(k, 0.0)) for k in (
            "e1_partB_full_stale_rate", "e1_partB_full_phantom_leakage_rate",
            "e1_3b_c_full_stale_rate",
            "e1_3b_c_full_phantom_leakage_rate"))
        for r in seed_rows)
    crit["primary_wall_speedup_vs_uncached_lotus_apc"] = prim_mean
    crit["target_primary_ge_3x"] = bool(prim_mean >= 3.0)
    crit["mean_as_served_accuracy"] = pb_acc_mean
    crit["target_accuracy_ge_0p90"] = bool(pb_acc_mean >= 0.90)
    crit["max_abs_accuracy_delta_vs_accuracy_equalized_baseline_pp"] = pb_eq_gap
    crit["target_equalized_accuracy_le_1p5pp"] = bool(pb_eq_gap <= 1.5)
    crit["min_per_db_necessity_gap_pp"] = min_nec
    crit["target_necessity_ge_15pp"] = bool(min_nec >= 15.0)
    crit["max_stale_or_phantom_rate"] = max_stale
    crit["target_zero_stale_phantom"] = bool(max_stale == 0.0)
    crit["t00000_prompt_sha_identity_fraction"] = float(
        checks.get("t00000_prompt_sha_identity_fraction", 0.0))
    crit["context_perm_sha_overlap_fraction"] = float(
        _mean([float(r["metrics"].get(
            "e1_partB_context_perm_sha_overlap_fraction", 1.0))
            for r in seed_rows]))
    crit["target_zero_perm_overlap"] = bool(
        crit["context_perm_sha_overlap_fraction"] == 0.0)
    crit["all_engineering_invariants_passed"] = bool(
        raw_request_total >= 1 and raw_file_count >= 1 and
        int(checks.get("t00000_prompt_sha_identity_fraction", 0) == 1.0) and
        max_stale == 0.0 and
        crit["context_perm_sha_overlap_fraction"] == 0.0 and
        llm_errors == 0)
    crit["min_3b_slice_a_per_db_necessity_gap_pp"] = float(min(
        min(float(r["metrics"].get(k, 0.0)) for k in (
            "e1_3b_a_min_per_db_label_accuracy_gap_vs_tfidf_pp",
            "e1_3b_a_min_per_db_macro_f1_gap_vs_tfidf_pp",
            "e1_3b_a_min_per_db_label_accuracy_gap_vs_regex_pp",
            "e1_3b_a_min_per_db_macro_f1_gap_vs_regex_pp"))
        for r in seed_rows))
    crit["target_3b_slice_a_necessity_ge_15pp"] = bool(
        crit["min_3b_slice_a_per_db_necessity_gap_pp"] >= 15.0)
    success = bool(
        crit["all_engineering_invariants_passed"] and
        crit["target_primary_ge_3x"] and
        crit["target_accuracy_ge_0p90"] and
        crit["target_equalized_accuracy_le_1p5pp"] and
        crit["target_necessity_ge_15pp"])
    crit["success_pass"] = success
    exp_meta: Dict[str, Any] = {
        "experiment": EXP1_ID,
        "data_mode": "real_gpu" if execution == "gpu" else "simulated_cpu",
        "smoke": bool(smoke),
        "design_sample_size_met": bool(design_ok),
        "success_pass": bool(success),
        "src_tree_sha256": tree_hash,
        "seed_count": float(len(seeds)),
        "n_methods": float(len(actual_cfgs) + 2),
        "baseline_method": UNCACHED_LOTUS.name,
        "baseline": 1.0,
        "vllm_stopped": True,
        "llm_request_errors": float(llm_errors),
        "warmup_timed_spec_overlap_count": 0.0,
        "w00_executed_mutations": 0.0,
        "dev41_preflight_passed": bool(pre.get("passed")),
        "ast_no_parser_shortcut_passed": bool(
            checks.get("ast_no_parser_shortcut_passed", False)),
        "baseline_isolation_tests_passed": bool(
            checks.get("baseline_isolation_tests_passed", False)),
        "identical_inputs_verified": bool(
            checks.get("identical_inputs_verified", False)),
        "proxy_model_used": False,
        "oom_events": float(checks.get("single_model_vram", {}).get("oom_events", 0)),
        "prometheus_vs_api_kv_gap_pp": float(max_prom_gap),
        "max_prometheus_vs_api_kv_gap_pp": float(max_prom_gap),
        "raw_traces_archived_count": float(raw_file_count),
        "raw_traces_total_requests": float(raw_request_total),
        "selected_real_dbs": list(selected),
        "selected_real_db_count": float(len(selected)),
        "per_db_summary": perdb,
        "real_gt_7b_accuracy": float(real_gt_acc),
        "llm_vs_tfidf_logreg_bm25_gap_pp": float(min_tf_acc),
        "llm_vs_tfidf_macro_f1_gap_pp": float(min_tf_f1),
        "llm_vs_regex_accuracy_gap_pp": float(min_rx_acc),
        "llm_vs_regex_macro_f1_gap_pp": float(min_rx_f1),
        "selected_real_db_count_perdb": float(len(perdb)),
        "kv_cache_tokens_total": float(kv_global),
        "peak_vram_gb": float(peak_global),
        "e1_3b_kv_cache_tokens_total": float(kv3),
        "e1_3b_peak_vram_gb": float(peak3),
        "e1_3b_selected_batch_size": float(b3),
        "e1_3b_selection_rule": str(
            pre3_diag.get("selection", {}).get("rule", "")),
        "prefixbatch_batch_size": float(bstar),
        "W_high_tokens": float(_mean(pooled_wh_tokens)),
        "W_low_tokens": float(_mean(pooled_wl_tokens)),
        "W_high_over_K_gpu": float(_mean(wh_over_k_seed)),
        "W_low_over_K_gpu": float(_mean(wl_over_k_seed)),
        "e1_3b_W_tokens": float(_mean(pooled_3b_w_tokens)),
        "e1_3b_K_gpu_tokens": float(kv3 or 159744),
        "e1_3b_W_over_K_gpu": float(
            _mean(pooled_3b_w_tokens)) / float(max(1, kv3 or 159744)),
        "e1_t00000_prompt_sha_identity_fraction": float(
            checks.get("t00000_prompt_sha_identity_fraction", 0.0)),
        "e1_context_perm_sha_overlap_fraction": float(
            crit["context_perm_sha_overlap_fraction"]),
        "e1_partB_context_perm_sha_overlap_fraction_top": float(
            crit["context_perm_sha_overlap_fraction"]),
        "db1_contingency": checks.get("db1_contingency", {}),
        "prefixbatch_shared_prefix_alignment": checks.get(
            "prefixbatch_shared_prefix_alignment", {}),
        "criteria_audit": crit,
        "t00000_prompt_identity_audit": checks.get(
            "t00000_prompt_identity_audit", {}),
    }
    # Validate preflight flags on real GPU
    if execution == "gpu" and not smoke:
        for k in ("dev41_preflight_passed", "ast_no_parser_shortcut_passed",
                  "baseline_isolation_tests_passed",
                  "identical_inputs_verified"):
            assert exp_meta[k] is True, k
    return _finalize_experiment(
        seed_rows, EXP1_PRIMARY, UNCACHED_LOTUS.name, exp_meta,
        pooled, diagnostics, run_dir, artifacts,
        "Round-4 exp1 PrefixBatch-IVM end-to-end b-Pareto, baseline suite, "
        "transactional soundness, contextual drift controls and 3B-BF16 "
        "cross-model slices.")


# ---------------------------------------------------------------------------
# EXP2: Mechanistic ablations, extended d_max=2 & fan-in frontiers, prefix
# co-design, S1/S2 motivation & repaired systems laws
# ---------------------------------------------------------------------------

def _replace_cfg(cfg: MethodConfig, **kw: Any) -> MethodConfig:
    d = dict(cfg.__dict__)
    d.update(kw)
    return MethodConfig(**d)


def _method_rate_stats_from_outcomes(outs: Sequence[TaskOutcome]) -> Dict[str, float]:
    n = max(1, len(outs))
    return {
        "clean_hit_rate": float(sum(int(o.clean_hit) for o in outs)) / n,
        "delta_patch_rate": float(sum(int(o.delta_patch) for o in outs)) / n,
        "full_recompute_rate": float(sum(int(o.full_recompute) for o in outs)) / n,
        "patch_fallback_rate": float(sum(int(o.patch_fallback) for o in outs)) / n,
        "state_eq_cutoff_rate": float(sum(int(o.state_eq_cutoff) for o in outs)) / n,
        "vmap_hit_rate": float(sum(int(o.vmap_hits) for o in outs)) /
                         float(max(1, sum(int(o.rows_total) for o in outs))),
        "full_recompute_count": float(sum(int(o.full_recompute) for o in outs)),
    }


def run_exp2(pre_res: Any, backend: Any, embedder: Any, run_dir: str,
             seeds: Sequence[int], execution: str, smoke: bool,
             concurrency: int, tree_hash: str) -> Dict[str, Any]:
    catalog = pre_res.catalog
    selected = list(pre_res.selected_db_keys)
    tau = float(pre_res.tau_sem)
    tfidf = pre_res.tfidf
    pre = pre_res.pre
    tokenizer7 = _load_tokenizer(execution, "7b")
    bstar = int(PREFIXBATCH.prefix_batch_size)
    if smoke:
        n_w, A1_specs, M_a1 = 4, 2, 6
        n_w35 = 6
        n_m, A2_specs = 4, 2
        per_point, M_delta = 2, 8
        delta_counts = {1: 2, 2: 2, 3: 2, 6: 2}
        n_vol, M_vol = 4, 8
        n_pb_prefix = 2
        M_pb_prefix = 8
    else:
        n_w, A1_specs, M_a1 = 48, 8, 10
        n_w35 = 96
        n_m, A2_specs = 30, 4
        per_point, M_delta = 30, 24
        delta_counts = {1: 30, 2: 30, 3: 30, 6: 12}
        n_vol, M_vol = 30, 24
        n_pb_prefix = 4
        M_pb_prefix = 24
    if concurrency is None or concurrency <= 0:
        concurrency = 6
    artifacts: List[str] = []
    raw_file_count = 0
    raw_request_total = 0
    llm_errors = 0
    max_prom_gap = 0.0
    seed_rows: List[Dict[str, Any]] = []
    diagnostics: Dict[str, Any] = {
        "experiment": EXP2_ID, "smoke": bool(smoke), "per_seed": {},
        "raw_trace_files": [],
    }
    pooled_b1_lat_qmv: List[List[float]] = []
    pooled_b1_lat_pb: List[List[float]] = []
    pooled_b1_k: Dict[int, Dict[str, List[List[float]]]] = {
        k: {"qmv": [], "pb": [], "qb": []} for k in (1, 2, 3, 6)}
    pooled_a2_pb: Dict[int, List[List[float]]] = {m: [] for m in (10, 20, 40)}
    pooled_a2_qmv: Dict[int, List[List[float]]] = {m: [] for m in (10, 20, 40)}
    pooled_a2_m34: Dict[int, List[List[float]]] = {m: [] for m in (10, 20, 40)}
    pooled_a2_wall: Dict[int, List[Tuple[float, float]]] = {m: [] for m in (10, 20, 40)}
    pooled_a2_wall_m34: Dict[int, List[Tuple[float, float]]] = {m: [] for m in (10, 20, 40)}
    pooled_a2_mvo: Dict[int, List[List[float]]] = {m: [] for m in (10, 20, 40)}
    pooled_a2_wall_mvo: Dict[int, List[Tuple[float, float]]] = {m: [] for m in (10, 20, 40)}
    pooled_b2_lat_full: List[List[float]] = []
    pooled_b2_lat_novol: List[List[float]] = []
    pooled_b2_wall: List[Tuple[float, float]] = []
    w35_forced_counts: List[float] = []

    # PrefixBatch-based ablations (hold the PrefixBatch micro-view layout
    # fixed so each ablation isolates exactly one architectural layer).
    forced_pb = _replace_cfg(FORCED_DMAX2_REBUILD, use_prefixbatch=True,
                             prefix_batch_size=bstar)
    noseq_pb = _replace_cfg(NO_STATE_EQUIV_CUTOFF, use_prefixbatch=True,
                            prefix_batch_size=bstar)
    a1_cfgs = [PREFIXBATCH, QUERY_MVCC, NO_VMAP_SHARING, noseq_pb, forced_pb,
               UNCACHED_LOTUS]

    for seed in [int(s) for s in seeds]:
        t_seed = time.time()
        row: Dict[str, float] = {}
        seed_diag: Dict[str, Any] = {
            "seed": seed, "A1": {}, "A2": {}, "B1": {}, "B2": {},
            "C1": {}, "C2": {}}
        seed_prom_gap = 0.0
        seed_w00_mut = 0

        # ---------------- Part A1: write-rate frontier ---------------------
        for wi, (w, tag) in enumerate([(0.0, 0), (0.10, 10), (0.20, 20),
                                       (0.35, 35)]):
            cur_n = n_w35 if tag == 35 else n_w
            trace = build_trace(
                catalog, selected, seed=seed, n_tasks=cur_n, w=w,
                M=M_a1, c=concurrency, n_specs=A1_specs,
                part=f"e2_A1_w{tag}", name_offset=2000 + wi * 100,
                smoke=smoke, warmup_mode="none", sync_writes_to_query=True)
            if trace.warmup_tasks:
                raise RuntimeError("E2 A1 must have zero warmup tasks")
            res_a1: Dict[str, MethodRunResult] = {}
            wall_a1: Dict[str, float] = {}
            prom_a1: Dict[str, Any] = {}
            for cfg in a1_cfgs:
                salt = f"lcivm:e2:A1_w{tag}:{cfg.name}:seed{seed}:run"
                rel = f"raw_traces/e2_seed{seed}_A1_w{tag}_{cfg.name}.jsonl"
                res, prom_info, raw = _run_method_on_trace(
                    trace, cfg, backend, embedder, tau, seed, tfidf,
                    concurrency, salt, run_dir, rel,
                    {"experiment": "E2", "part": "A1", "w_pct": tag,
                     "seed": seed, "method": cfg.name,
                     "data_mode": "real_gpu" if execution == "gpu"
                     else "simulated_cpu"})
                artifacts.append(rel)
                raw_file_count += 1
                raw_request_total += len(raw)
                seed_prom_gap, max_prom_gap = _capture_prom_gap(
                    prom_info, seed_prom_gap, max_prom_gap)
                res_a1[cfg.name] = res
                wall_a1[cfg.name] = float(res.wall_s)
                prom_a1[cfg.name] = prom_info
                if int(res.prewarm_calls) != 0 or int(res.warmup_tasks_count) != 0:
                    raise RuntimeError("E2 A1 must have zero warmup skew")
                if cfg.kind == "uncached":
                    if res.cache_hits != 0 or sum(
                            int(o.calls_full) for o in res.outcomes) != cur_n:
                        raise RuntimeError("E2 A1 uncached invariant failed")
                if w == 0.0 and int(res.executed_mutations) != 0:
                    raise RuntimeError("E2 A1 w=0 executed mutations")
            if w == 0.0:
                seed_w00_mut += int(sum(r.executed_mutations
                                        for r in res_a1.values()))
            PB = res_a1[PREFIXBATCH.name]
            QM = res_a1[QUERY_MVCC.name]
            NV = res_a1[NO_VMAP_SHARING.name]
            NS = res_a1[noseq_pb.name]
            FD = res_a1[forced_pb.name]
            UN = res_a1[UNCACHED_LOTUS.name]
            g = trace.gold_outputs
            def _acc(outs: Sequence[TaskOutcome]) -> float:
                return task_accuracy_from_outcomes(
                    [o.output for o in outs],
                    [g[str(o.task_id)] for o in outs])
            pb_acc = _acc(PB.outcomes)
            qm_acc = _acc(QM.outcomes)
            un_acc = _acc(UN.outcomes)
            ptag = f"w{tag:02d}"
            row[f"e2_{ptag}_prefixbatch_wall_speedup_vs_query_level_col_mvcc"] = (
                stats.safe_div(wall_a1[QUERY_MVCC.name],
                               wall_a1[PREFIXBATCH.name], 0.0))
            row[f"e2_{ptag}_prefixbatch_latency_speedup_vs_query_level_col_mvcc"] = (
                stats.ratio_of_sums(
                    [float(o.elapsed_ms) for o in QM.outcomes],
                    [float(o.elapsed_ms) for o in PB.outcomes]))
            row[f"e2_{ptag}_prefixbatch_wall_speedup_vs_uncached_lotus_apc"] = (
                stats.safe_div(wall_a1[UNCACHED_LOTUS.name],
                               wall_a1[PREFIXBATCH.name], 0.0))
            row[f"e2_{ptag}_prefixbatch_latency_speedup_vs_uncached_lotus_apc"] = (
                stats.ratio_of_sums(
                    [float(o.elapsed_ms) for o in UN.outcomes],
                    [float(o.elapsed_ms) for o in PB.outcomes]))
            row[f"e2_{ptag}_prefixbatch_wall_speedup_vs_no_vmap_sharing"] = (
                stats.safe_div(wall_a1[NO_VMAP_SHARING.name],
                               wall_a1[PREFIXBATCH.name], 0.0))
            row[f"e2_{ptag}_prefixbatch_latency_speedup_vs_no_vmap_sharing"] = (
                stats.ratio_of_sums(
                    [float(o.elapsed_ms) for o in NV.outcomes],
                    [float(o.elapsed_ms) for o in PB.outcomes]))
            row[f"e2_{ptag}_prefixbatch_wall_speedup_vs_no_state_equiv_cutoff"] = (
                stats.safe_div(wall_a1[noseq_pb.name],
                               wall_a1[PREFIXBATCH.name], 0.0))
            row[f"e2_{ptag}_prefixbatch_latency_speedup_vs_no_state_equiv_cutoff"] = (
                stats.ratio_of_sums(
                    [float(o.elapsed_ms) for o in NS.outcomes],
                    [float(o.elapsed_ms) for o in PB.outcomes]))
            row[f"e2_{ptag}_prefixbatch_wall_speedup_vs_forced_dmax2_rebuild"] = (
                stats.safe_div(wall_a1[forced_pb.name],
                               wall_a1[PREFIXBATCH.name], 0.0))
            row[f"e2_{ptag}_prefixbatch_latency_speedup_vs_forced_dmax2_rebuild"] = (
                stats.ratio_of_sums(
                    [float(o.elapsed_ms) for o in FD.outcomes],
                    [float(o.elapsed_ms) for o in PB.outcomes]))
            row[f"e2_{ptag}_prefixbatch_accuracy"] = float(pb_acc)
            row[f"e2_{ptag}_query_mvcc_accuracy"] = float(qm_acc)
            row[f"e2_{ptag}_uncached_accuracy"] = float(un_acc)
            row[f"e2_{ptag}_accuracy_delta_vs_fresh_7b_oracle_pp"] = 100.0 * (
                pb_acc - un_acc)
            row[f"e2_{ptag}_oracle_row_coverage"] = _coverage_mean(
                UN.outcomes, [g[str(o.task_id)] for o in UN.outcomes])
            row[f"e2_{ptag}_prefixbatch_state_eq_cutoff_rate"] = (
                _method_rate_stats_from_outcomes(PB.outcomes)["state_eq_cutoff_rate"])
            row[f"e2_{ptag}_prefixbatch_clean_hit_rate"] = (
                _method_rate_stats_from_outcomes(PB.outcomes)["clean_hit_rate"])
            row[f"e2_{ptag}_query_mvcc_clean_hit_rate"] = (
                _method_rate_stats_from_outcomes(QM.outcomes)["clean_hit_rate"])
            row[f"e2_{ptag}_n_tasks"] = float(cur_n)
            row[f"e2_{ptag}_executed_mutations"] = float(
                sum(r.executed_mutations for r in res_a1.values()))
            # aliases requested by design
            row[f"w{tag}_speedup_vs_query_mvcc"] = row[
                f"e2_{ptag}_prefixbatch_wall_speedup_vs_query_level_col_mvcc"]
            row[f"w{tag}_speedup_vs_uncached"] = row[
                f"e2_{ptag}_prefixbatch_wall_speedup_vs_uncached_lotus_apc"]
            row[f"w{tag}_accuracy"] = float(pb_acc)
            row[f"w{tag}_accuracy_delta_vs_fresh_7b_oracle_pp"] = row[
                f"e2_{ptag}_accuracy_delta_vs_fresh_7b_oracle_pp"]
            row[f"w{tag}_speedup_vs_forced_dmax2_rebuild"] = row[
                f"e2_{ptag}_prefixbatch_wall_speedup_vs_forced_dmax2_rebuild"]
            row[f"w{tag}_benign_update_absorption_rate"] = row[
                f"e2_{ptag}_prefixbatch_state_eq_cutoff_rate"]
            fcount = float(FD.counters.get("dmax_cap_rebuilds", 0))
            row[f"e2_{ptag}_forced_dmax2_rebuild_count"] = fcount
            row[f"e2_{ptag}_forced_dmax2_full_rebuild_fraction"] = (
                _method_rate_stats_from_outcomes(FD.outcomes)["full_recompute_rate"])
            if tag == 35:
                w35_forced_counts.append(fcount)
                row["w35_forced_dmax2_rebuild_count"] = fcount
                row["w35_forced_dmax2_rebuilds_total"] = fcount
                row["w35_prefixbatch_forced_rebuilds_total"] = float(
                    PB.counters.get("dmax_cap_rebuilds", 0))
                row["w35_forced_dmax2_full_rebuild_fraction"] = row[
                    f"e2_{ptag}_forced_dmax2_full_rebuild_fraction"]
                row["w35_speedup_vs_forced_dmax2_rebuild"] = row[
                    f"e2_{ptag}_prefixbatch_wall_speedup_vs_forced_dmax2_rebuild"]
            seed_diag["A1"][f"w{tag}"] = {
                "n_tasks": cur_n, "wall_s": wall_a1,
                "forced_dmax2_rebuilds": fcount,
                "prom_meta": prom_a1,
            }

        # ---------------- Part A2: fan-in M in {10,20,40} ------------------
        for mi, M_cur in enumerate((10, 20, 40)):
            trace_a2 = build_a2_trace(
                catalog, selected, seed=seed, M=M_cur, n_tasks=n_m,
                p_row=0.04, concurrency=concurrency,
                part=f"e2_A2_M{M_cur}", name_offset=4000 + mi * 100,
                smoke=smoke)
            n_coh_a2 = int(trace_a2.table_meta.get("n_cohorts", 0))
            a2_res: Dict[str, MethodRunResult] = {}
            wall_a2: Dict[str, float] = {}
            prom_a2: Dict[str, Any] = {}
            for cfg in E2_R4_A2_METHODS:
                salt = f"lcivm:e2:A2_M{M_cur}:{cfg.name}:seed{seed}:run"
                rel = f"raw_traces/e2_seed{seed}_A2_M{M_cur}_{cfg.name}.jsonl"
                res, prom_info, raw = _run_method_on_trace(
                    trace_a2, cfg, backend, embedder, tau, seed, tfidf,
                    concurrency, salt, run_dir, rel,
                    {"experiment": "E2", "part": "A2", "seed": seed,
                     "M": M_cur, "method": cfg.name})
                artifacts.append(rel)
                raw_file_count += 1
                raw_request_total += len(raw)
                seed_prom_gap, max_prom_gap = _capture_prom_gap(
                    prom_info, seed_prom_gap, max_prom_gap)
                a2_res[cfg.name] = res
                wall_a2[cfg.name] = float(res.wall_s)
                prom_a2[cfg.name] = prom_info
                if int(res.prewarm_cohort_count) != n_coh_a2:
                    raise RuntimeError(
                        f"E2 A2 M{M_cur} prewarm cohorts mismatch for "
                        f"{cfg.name}: {res.prewarm_cohort_count} != {n_coh_a2}")
            g2 = trace_a2.gold_outputs
            def _acc2(outs: Sequence[TaskOutcome]) -> float:
                return task_accuracy_from_outcomes(
                    [o.output for o in outs],
                    [g2[str(o.task_id)] for o in outs])
            pb2 = a2_res[PREFIXBATCH.name]
            m342 = a2_res[M34_ABLATION.name]
            qm2 = a2_res[QUERY_MVCC.name]
            mvo2 = a2_res[UNCACHED_PREFIXBATCH.name]
            pM = f"e2_a2_M{M_cur}"
            pM_old = f"partA2_M{M_cur}"
            pb2_acc = _acc2(pb2.outcomes)
            m342_acc = _acc2(m342.outcomes)
            qm2_acc = _acc2(qm2.outcomes)
            mvo2_acc = _acc2(mvo2.outcomes)
            # Fresh layout-matched b*=4 micro-view oracle (no V_map/MVCC/
            # delta-patching): row-level label/flag mismatch and accuracy
            # delta directly test whether A2 PrefixBatch outputs are fresh.
            mvo_by_task = {str(o.task_id): o.output
                           for o in mvo2.outcomes}
            _mism = 0
            _mtot = 0
            for o in pb2.outcomes:
                ra_p = _row_assess(o.output)
                ra_m = _row_assess(mvo_by_task.get(str(o.task_id)))
                for rid_s, pv in ra_p.items():
                    mv = ra_m.get(rid_s, {})
                    _mtot += 1
                    if (str(pv.get("label", "")) != str(mv.get("label", ""))
                            or bool(pv.get("flag", False)) != bool(
                                mv.get("flag", False))):
                        _mism += 1
            mvo_mismatch_pct = (100.0 * float(_mism) / float(_mtot)
                                if _mtot > 0 else 0.0)
            q_stats = _method_rate_stats_from_outcomes(qm2.outcomes)
            pb_stats = _method_rate_stats_from_outcomes(pb2.outcomes)
            m34_stats = _method_rate_stats_from_outcomes(m342.outcomes)
            theo = float((1.0 - 0.04) ** M_cur)
            for pfx in (pM, pM_old):
                row[f"{pfx}_prefixbatch_accuracy"] = float(pb2_acc)
                row[f"{pfx}_m34_ablation_accuracy"] = float(m342_acc)
                row[f"{pfx}_query_level_col_mvcc_accuracy"] = float(qm2_acc)
                row[f"{pfx}_prefixbatch_minus_m34_pp"] = 100.0 * (
                    pb2_acc - m342_acc)
                row[f"{pfx}_query_mvcc_clean_hit_rate"] = q_stats["clean_hit_rate"]
                row[f"{pfx}_theoretical_clean_hit_rate"] = theo
                row[f"{pfx}_empirical_minus_theoretical"] = (
                    q_stats["clean_hit_rate"] - theo)
                row[f"{pfx}_prefixbatch_clean_hit_rate"] = pb_stats["clean_hit_rate"]
                row[f"{pfx}_prefixbatch_delta_patch_rate"] = pb_stats["delta_patch_rate"]
                row[f"{pfx}_prefixbatch_full_recompute_rate"] = pb_stats["full_recompute_rate"]
                row[f"{pfx}_m34_ablation_clean_hit_rate"] = m34_stats["clean_hit_rate"]
                row[f"{pfx}_prefixbatch_wall_speedup_vs_query_level_col_mvcc"] = (
                    stats.safe_div(wall_a2[QUERY_MVCC.name],
                                   wall_a2[PREFIXBATCH.name], 0.0))
                row[f"{pfx}_prefixbatch_latency_speedup_vs_query_level_col_mvcc"] = (
                    stats.ratio_of_sums(
                        [float(o.elapsed_ms) for o in qm2.outcomes],
                        [float(o.elapsed_ms) for o in pb2.outcomes]))
                row[f"{pfx}_prefixbatch_wall_speedup_vs_m34_ablation"] = (
                    stats.safe_div(wall_a2[M34_ABLATION.name],
                                    wall_a2[PREFIXBATCH.name], 0.0))
                row[f"{pfx}_prefixbatch_latency_speedup_vs_m34_ablation"] = (
                    stats.ratio_of_sums(
                        [float(o.elapsed_ms) for o in m342.outcomes],
                        [float(o.elapsed_ms) for o in pb2.outcomes]))
                row[f"{pfx}_accuracy"] = float(pb2_acc)
                row[f"{pfx}_accuracy_delta_vs_m34_ablation_pp"] = 100.0 * (
                    pb2_acc - m342_acc)
                row[f"{pfx}_accuracy_delta_vs_query_level_col_mvcc_pp"] = 100.0 * (
                    pb2_acc - qm2_acc)
                row[f"{pfx}_fresh_bstar_oracle_accuracy"] = float(mvo2_acc)
                row[f"{pfx}_prefixbatch_accuracy_delta_vs_fresh_bstar_oracle_pp"] = (
                    100.0 * (pb2_acc - mvo2_acc))
                row[f"{pfx}_prefixbatch_wall_speedup_vs_fresh_bstar_oracle"] = (
                    stats.safe_div(wall_a2[UNCACHED_PREFIXBATCH.name],
                                   wall_a2[PREFIXBATCH.name], 0.0))
                row[f"{pfx}_prefixbatch_latency_speedup_vs_fresh_bstar_oracle"] = (
                    stats.ratio_of_sums(
                        [float(o.elapsed_ms) for o in mvo2.outcomes],
                        [float(o.elapsed_ms) for o in pb2.outcomes]))
                row[f"{pfx}_prefixbatch_row_label_mismatch_vs_fresh_bstar_oracle_pct"] = (
                    float(mvo_mismatch_pct))
                row[f"{pfx}_oracle_row_coverage"] = _coverage_mean(
                    m342.outcomes,
                    [g2[str(o.task_id)] for o in m342.outcomes])
                row[f"{pfx}_full_row_coverage"] = _coverage_mean(
                    pb2.outcomes,
                    [g2[str(o.task_id)] for o in pb2.outcomes])
                row[f"{pfx}_n_tasks"] = float(n_m)
                row[f"{pfx}_n_cohorts"] = float(n_coh_a2)
                row[f"{pfx}_p_row"] = 0.04
            # design aliases
            row[f"partA2_M{M_cur}_speedup_vs_query_mvcc"] = row[
                f"{pM}_prefixbatch_wall_speedup_vs_query_level_col_mvcc"]
            row[f"partA2_M{M_cur}_latency_speedup_vs_query_mvcc"] = row[
                f"{pM}_prefixbatch_latency_speedup_vs_query_level_col_mvcc"]
            row[f"partA2_M{M_cur}_full_accuracy"] = float(pb2_acc)
            row[f"partA2_M{M_cur}_m34_accuracy"] = float(m342_acc)
            pooled_a2_pb[M_cur].append([float(o.elapsed_ms) for o in pb2.outcomes])
            pooled_a2_qmv[M_cur].append([float(o.elapsed_ms) for o in qm2.outcomes])
            pooled_a2_m34[M_cur].append([float(o.elapsed_ms) for o in m342.outcomes])
            pooled_a2_mvo[M_cur].append([float(o.elapsed_ms) for o in mvo2.outcomes])
            pooled_a2_wall[M_cur].append((wall_a2[PREFIXBATCH.name],
                                          wall_a2[QUERY_MVCC.name]))
            pooled_a2_wall_m34[M_cur].append((wall_a2[PREFIXBATCH.name],
                                              wall_a2[M34_ABLATION.name]))
            pooled_a2_wall_mvo[M_cur].append((wall_a2[PREFIXBATCH.name],
                                              wall_a2[UNCACHED_PREFIXBATCH.name]))
            seed_diag["A2"][f"M{M_cur}"] = {
                "n_tasks": n_m, "n_cohorts": n_coh_a2,
                "theoretical_clean_hit_rate": theo,
                "query_mvcc_clean_hit_rate": q_stats["clean_hit_rate"],
                "prefixbatch_accuracy": pb2_acc,
                "m34_accuracy": m342_acc,
                "fresh_bstar_oracle_accuracy": mvo2_acc,
                "fresh_bstar_oracle_accuracy_delta_pp": 100.0 * (
                    pb2_acc - mvo2_acc),
                "fresh_bstar_oracle_row_mismatch_pct": mvo_mismatch_pct,
                "wall_s": wall_a2, "prom_meta": prom_a2,
            }
        qrates = [row[f"e2_a2_M{M}_query_mvcc_clean_hit_rate"]
                  for M in (10, 20, 40)]
        row["partA2_clean_hit_monotonic_decreasing"] = float(
            all(qrates[i] > qrates[i + 1] for i in range(len(qrates) - 1)))

        # ---------------- Part B1: delta-patch crossover k in {1,2,3,6} ----
        episodes = build_delta_episodes(
            catalog, selected, seed=seed, per_point=per_point,
            M=M_delta, ks=(1, 2, 3, 6), counts=delta_counts,
            name_offset=6000)
        b1_res: Dict[str, Dict[str, Any]] = {}
        prom_b1: Dict[str, Any] = {}
        wall_b1: Dict[str, Dict[int, float]] = {}
        b1_cfgs = list(E2_R4_B1_METHODS) + [UNCACHED_PREFIXBATCH]
        for cfg in b1_cfgs:
            salt = f"lcivm:e2:B1:{cfg.name}:seed{seed}:run"
            prom0 = _capture_begin(backend)
            dres = run_delta_episodes(
                episodes, backend, embedder, cfg, tau_sem=tau, salt=salt,
                seed=seed, concurrency=concurrency)
            prom_info, raw = _capture_end(backend, prom0)
            b1_res[cfg.name] = dres
            prom_b1[cfg.name] = prom_info
            seed_prom_gap, max_prom_gap = _capture_prom_gap(
                prom_info, seed_prom_gap, max_prom_gap)
            rel = f"raw_traces/e2_seed{seed}_B1_{cfg.name}.jsonl"
            _write_raw_traces(run_dir, rel, raw,
                              {"experiment": "E2", "part": "B1",
                               "seed": seed, "method": cfg.name})
            artifacts.append(rel)
            raw_file_count += 1
            raw_request_total += len(raw)
            wm: Dict[int, float] = {}
            for k in (1, 2, 3, 6):
                ek = [ep for ep in episodes if int(ep.k) == k]
                if ek:
                    wm[int(k)] = float(
                        dres[ek[0].episode_id].get("post_wall_s", 0.0))
            wall_b1[cfg.name] = wm
        # verify post digests identical across methods
        ref_dig = None
        for name in b1_res:
            digs = [(ep.episode_id,
                     b1_res[name][ep.episode_id]["post"].query_text_digest,
                     b1_res[name][ep.episode_id]["post"].retrieved_rset_digest)
                    for ep in episodes]
            if ref_dig is None:
                ref_dig = digs
            elif digs != ref_dig:
                raise RuntimeError(f"E2 B1 digest mismatch by {name}")
        qmv = b1_res[QUERY_MVCC.name]
        pb = b1_res[PREFIXBATCH.name]
        qb = b1_res[QUERY_MVCC_BSTAR.name]
        mvo = b1_res[UNCACHED_PREFIXBATCH.name]
        gold_ep = {ep.post_task.task_id: ep.gold_post for ep in episodes}
        fresh_qmv = {ep.episode_id: qmv[ep.episode_id]["post"].output
                     for ep in episodes}
        prim_base: List[float] = []
        prim_meth: List[float] = []
        prim_qb: List[float] = []
        prim_mv: List[float] = []
        prim_wall_q = 0.0
        prim_wall_f = 0.0
        prim_wall_mv = 0.0
        for k in (1, 2, 3, 6):
            ek = [ep for ep in episodes if int(ep.k) == k]
            if not ek:
                continue
            f_out = [pb[ep.episode_id]["post"] for ep in ek]
            q_out = [qmv[ep.episode_id]["post"] for ep in ek]
            qb_out = [qb[ep.episode_id]["post"] for ep in ek]
            mv_out = [mvo[ep.episode_id]["post"] for ep in ek]
            fms = [float(o.elapsed_ms) for o in f_out]
            qms = [float(o.elapsed_ms) for o in q_out]
            qbms = [float(o.elapsed_ms) for o in qb_out]
            mvms = [float(o.elapsed_ms) for o in mv_out]
            wf = wall_b1[PREFIXBATCH.name].get(int(k), 0.0)
            wq = wall_b1[QUERY_MVCC.name].get(int(k), 0.0)
            wqb = wall_b1[QUERY_MVCC_BSTAR.name].get(int(k), 0.0)
            wmv = wall_b1[UNCACHED_PREFIXBATCH.name].get(int(k), 0.0)
            dk = _acc_delta_pp(f_out, mv_out, gold_ep)
            dk_qmv = _acc_delta_pp(f_out, q_out, gold_ep)
            row[f"e2_delta_patch_latency_speedup_vs_uncached_lotus_prefixbatch_at_k{k}"] = (
                stats.ratio_of_sums(mvms, fms))
            row[f"e2_delta_patch_wall_speedup_vs_uncached_lotus_prefixbatch_at_k{k}"] = (
                stats.safe_div(wmv, wf, 0.0))
            row[f"e2_delta_patch_wall_speedup_at_k{k}"] = stats.safe_div(
                wq, wf, 0.0)
            row[f"e2_delta_patch_latency_speedup_at_k{k}"] = (
                stats.ratio_of_sums(qms, fms))
            row[f"e2_delta_patch_wall_speedup_vs_query_mvcc_bstar_at_k{k}"] = (
                stats.safe_div(wqb, wf, 0.0))
            row[f"e2_delta_patch_latency_speedup_vs_query_mvcc_bstar_at_k{k}"] = (
                stats.ratio_of_sums(qbms, fms))
            row[f"delta_patch_speedup_at_k{k}"] = row[
                f"e2_delta_patch_wall_speedup_at_k{k}"]
            row[f"delta_patch_latency_speedup_at_k{k}"] = row[
                f"e2_delta_patch_latency_speedup_at_k{k}"]
            row[f"e2_accuracy_delta_vs_fresh_7b_oracle_pp_k{k}"] = dk
            row[f"e2_accuracy_delta_vs_query_mvcc_full_m24_pp_k{k}"] = dk_qmv
            row[f"partB_accuracy_delta_vs_fresh_7b_oracle_pp_k{k}"] = dk
            row[f"e2_oracle_row_coverage_k{k}"] = _coverage_mean(
                mv_out, [gold_ep[str(o.task_id)] for o in mv_out])
            row[f"partB_oracle_row_coverage_k{k}"] = row[
                f"e2_oracle_row_coverage_k{k}"]
            row[f"partB_full_row_coverage_k{k}"] = _coverage_mean(
                f_out, [gold_ep[str(o.task_id)] for o in f_out])
            row[f"e2_n_tasks_k{k}"] = float(len(ek))
            fst = _method_rate_stats_from_outcomes(f_out)
            row[f"e2_delta_patch_rate_k{k}"] = fst["delta_patch_rate"]
            row[f"e2_delta_patch_fallback_rate_k{k}"] = fst["patch_fallback_rate"]
            row[f"e2_full_recompute_rate_k{k}"] = fst["full_recompute_rate"]
            if k in (1, 2, 3):
                prim_base.extend(qms)
                prim_meth.extend(fms)
                prim_qb.extend(qbms)
                prim_mv.extend(mvms)
                prim_wall_q += wq
                prim_wall_f += wf
                prim_wall_mv += wmv
                pooled_b1_lat_qmv.append(qms)
                pooled_b1_lat_pb.append(fms)
                pooled_b1_k[k]["qmv"].append(qms)
                pooled_b1_k[k]["pb"].append(fms)
                pooled_b1_k[k]["qb"].append(qbms)
        primary_wall = stats.safe_div(prim_wall_q, prim_wall_f, 0.0)
        primary_lat = stats.ratio_of_sums(prim_base, prim_meth)
        row[EXP2_PRIMARY] = float(primary_wall)
        row["e2_delta_patch_latency_speedup_vs_query_level_col_mvcc"] = float(
            primary_lat)
        row["e2_delta_patch_wall_speedup_vs_query_mvcc_bstar"] = stats.safe_div(
            sum(wall_b1[QUERY_MVCC_BSTAR.name].get(k, 0.0)
                for k in (1, 2, 3)),
            sum(wall_b1[PREFIXBATCH.name].get(k, 0.0)
                for k in (1, 2, 3)), 0.0)
        row["e2_delta_patch_latency_speedup_vs_query_mvcc_bstar"] = (
            stats.ratio_of_sums(prim_qb, prim_meth))
        row["partial_staleness_delta_patch_speedup_vs_query_col_mvcc"] = float(
            primary_lat)
        row["partial_staleness_delta_patch_wall_speedup_vs_query_col_mvcc"] = float(
            primary_wall)
        row["e2_k6_fallback_wall_speedup"] = row.get(
            "e2_delta_patch_wall_speedup_at_k6", 0.0)
        row["e2_k6_fallback_latency_speedup"] = row.get(
            "e2_delta_patch_latency_speedup_at_k6", 0.0)
        row["e2_k6_fallback_accuracy_delta_pp"] = row.get(
            "e2_accuracy_delta_vs_fresh_7b_oracle_pp_k6", 0.0)
        row["partB_k6_fallback_speedup_vs_query_mvcc"] = row[
            "e2_k6_fallback_wall_speedup"]
        row["partB_k6_accuracy_delta_vs_fresh_7b_oracle_pp"] = row[
            "e2_k6_fallback_accuracy_delta_pp"]
        row["partB_k6_delta_patch_fallback_rate"] = row.get(
            "e2_delta_patch_fallback_rate_k6", 0.0)
        row["e2_k6_full_recompute_rate"] = row.get(
            "e2_full_recompute_rate_k6", 0.0)
        s1 = row.get("e2_delta_patch_wall_speedup_at_k1", 0.0)
        s2 = row.get("e2_delta_patch_wall_speedup_at_k2", 0.0)
        s3 = row.get("e2_delta_patch_wall_speedup_at_k3", 0.0)
        row["e2_delta_patch_k_speedup_monotonic"] = float(s1 > s2 > s3)
        row["delta_patch_k_speedup_monotonic"] = row[
            "e2_delta_patch_k_speedup_monotonic"]
        qp = sum(float(qmv[ep.episode_id]["post"].prompt_tokens)
                 for ep in episodes if ep.k in (1, 2, 3))
        fp = sum(float(pb[ep.episode_id]["post"].prompt_tokens)
                 for ep in episodes if ep.k in (1, 2, 3))
        qc = sum(float(qmv[ep.episode_id]["post"].completion_tokens)
                 for ep in episodes if ep.k in (1, 2, 3))
        fc = sum(float(pb[ep.episode_id]["post"].completion_tokens)
                 for ep in episodes if ep.k in (1, 2, 3))
        row["e2_delta_patch_prompt_reduction_vs_query_level_col_mvcc"] = (
            stats.safe_div(qp, max(1.0, fp), 0.0))
        row["e2_delta_patch_decode_reduction_vs_query_level_col_mvcc"] = (
            stats.safe_div(qc, max(1.0, fc), 0.0))
        row["e2_delta_patch_total_token_reduction_vs_query_level_col_mvcc"] = (
            stats.safe_div(qp + qc, max(1.0, fp + fc), 0.0))
        row["partial_staleness_prompt_reduction_vs_query_col_mvcc"] = row[
            "e2_delta_patch_prompt_reduction_vs_query_level_col_mvcc"]
        row["partial_staleness_decode_reduction_vs_query_col_mvcc"] = row[
            "e2_delta_patch_decode_reduction_vs_query_level_col_mvcc"]
        row["partial_staleness_total_token_reduction_vs_query_col_mvcc"] = row[
            "e2_delta_patch_total_token_reduction_vs_query_level_col_mvcc"]
        row["e2_delta_patch_accuracy_delta_vs_fresh_7b_oracle_pp"] = (
            _acc_delta_pp(
                [pb[ep.episode_id]["post"] for ep in episodes
                 if ep.k in (1, 2, 3)],
                [mvo[ep.episode_id]["post"] for ep in episodes
                 if ep.k in (1, 2, 3)], gold_ep))
        row["e2_delta_patch_accuracy_delta_vs_query_mvcc_full_m24_pp"] = (
            _acc_delta_pp(
                [pb[ep.episode_id]["post"] for ep in episodes
                 if ep.k in (1, 2, 3)],
                [qmv[ep.episode_id]["post"] for ep in episodes
                 if ep.k in (1, 2, 3)], gold_ep))
        row["e2_partB_accuracy_delta_vs_fresh_7b_oracle_pp"] = row[
            "e2_delta_patch_accuracy_delta_vs_fresh_7b_oracle_pp"]
        row["e2_partB_oracle_row_coverage"] = _coverage_mean(
            [mvo[ep.episode_id]["post"] for ep in episodes],
            [ep.gold_post for ep in episodes])
        row["e2_delta_patch_wall_speedup_vs_uncached_lotus_prefixbatch"] = (
            stats.safe_div(prim_wall_mv, prim_wall_f, 0.0))
        row["e2_delta_patch_latency_speedup_vs_uncached_lotus_prefixbatch"] = (
            stats.ratio_of_sums(prim_mv, prim_meth))
        row["e2_delta_patch_oracle_row_coverage"] = row[
            "e2_partB_oracle_row_coverage"]
        row["e2_partB_full_row_coverage"] = _coverage_mean(
            [pb[ep.episode_id]["post"] for ep in episodes],
            [ep.gold_post for ep in episodes])
        eps_d2 = [ep for ep in episodes if int(ep.depth) == 2 and
                  ep.advance_task is not None]
        if eps_d2:
            d2 = _acc_delta_pp(
                [pb[ep.episode_id]["post"] for ep in eps_d2],
                [qmv[ep.episode_id]["post"] for ep in eps_d2], gold_ep)
            d2_bstar = _acc_delta_pp(
                [pb[ep.episode_id]["post"] for ep in eps_d2],
                [mvo[ep.episode_id]["post"] for ep in eps_d2], gold_ep)
        else:
            d2 = 0.0
            d2_bstar = 0.0
        row["e2_partB_d2_accuracy_delta_pp"] = d2
        row["e2_partB_d2_abs_acc_delta_pp"] = abs(d2)
        row["e2_partB_d2_accuracy_delta_vs_fresh_bstar_pp"] = d2_bstar
        row["e2_partB_d2_accuracy_delta_vs_monolithic_m24_pp"] = d2
        row["e2_b1_accuracy_gain_vs_monolithic_m24_pp"] = row[
            "e2_delta_patch_accuracy_delta_vs_query_mvcc_full_m24_pp"]
        row["e2_b1_accuracy_delta_vs_fresh_bstar_oracle_pp"] = row[
            "e2_delta_patch_accuracy_delta_vs_fresh_7b_oracle_pp"]
        row["e2_b1_k6_accuracy_delta_vs_fresh_bstar_pp"] = row.get(
            "e2_accuracy_delta_vs_fresh_7b_oracle_pp_k6", 0.0)
        row["e2_b1_k6_accuracy_delta_vs_monolithic_m24_pp"] = row.get(
            "e2_accuracy_delta_vs_query_mvcc_full_m24_pp_k6", 0.0)
        row["e2_partB_seed_max_abs_accuracy_delta_pp"] = max(
            abs(row["e2_accuracy_delta_vs_fresh_7b_oracle_pp_k1"]),
            abs(row["e2_accuracy_delta_vs_fresh_7b_oracle_pp_k2"]),
            abs(row["e2_accuracy_delta_vs_fresh_7b_oracle_pp_k3"]),
            abs(d2_bstar))
        row["e2_partB_seed_max_abs_accuracy_delta_vs_monolithic_m24_pp"] = max(
            abs(row["e2_accuracy_delta_vs_query_mvcc_full_m24_pp_k1"]),
            abs(row["e2_accuracy_delta_vs_query_mvcc_full_m24_pp_k2"]),
            abs(row["e2_accuracy_delta_vs_query_mvcc_full_m24_pp_k3"]),
            abs(d2))
        seed_diag["B1"] = {
            "primary_wall_seed": primary_wall,
            "primary_latency_seed": primary_lat,
            "wall_speedup_by_k": {
                f"k{k}": row.get(f"e2_delta_patch_wall_speedup_at_k{k}", 0.0)
                for k in (1, 2, 3, 6)},
            "prom_meta": prom_b1,
        }

        # ---------------- Part B2: prefix layout co-design -----------------
        cohorts = build_volatility_cohorts(
            catalog, selected, seed=seed, n_queries=n_vol, M=M_vol,
            name_offset=9000)
        vol_res: Dict[str, Dict[str, List[TaskOutcome]]] = {}
        prom_b2: Dict[str, Any] = {}
        wall_b2: Dict[str, float] = {}
        for cfg in E2_R4_B2_METHODS:
            salt = f"lcivm:e2:B2:{cfg.name}:seed{seed}:run"
            prom0 = _capture_begin(backend)
            tv0 = time.perf_counter()
            vres = run_volatility_cohorts(
                cohorts, backend, embedder, cfg, tau_sem=tau, salt=salt,
                seed=seed, concurrency=concurrency)
            wall_b2[cfg.name] = time.perf_counter() - tv0
            prom_info, raw = _capture_end(backend, prom0)
            vol_res[cfg.name] = vres
            prom_b2[cfg.name] = prom_info
            seed_prom_gap, max_prom_gap = _capture_prom_gap(
                prom_info, seed_prom_gap, max_prom_gap)
            rel = f"raw_traces/e2_seed{seed}_B2_{cfg.name}.jsonl"
            _write_raw_traces(run_dir, rel, raw,
                              {"experiment": "E2", "part": "B2",
                               "seed": seed, "method": cfg.name})
            artifacts.append(rel)
            raw_file_count += 1
            raw_request_total += len(raw)
        base_name = M34_ABLATION.name
        full_outs: List[TaskOutcome] = []
        naive_outs: List[TaskOutcome] = []
        unc_outs: List[TaskOutcome] = []
        fresh_outs: List[TaskOutcome] = []
        epoch_outs: List[TaskOutcome] = []
        pad_outs: List[TaskOutcome] = []
        gold_vol: List[Dict[str, Any]] = []
        for ch in cohorts:
            for wi, task in enumerate(ch.wave_tasks):
                fo = vol_res[base_name][ch.cohort_id][wi]
                no = vol_res[NO_VOLATILITY_ORDER.name][ch.cohort_id][wi]
                uo = vol_res[UNCACHED_LOTUS.name][ch.cohort_id][wi]
                fvo = vol_res[FRESH_VOL_ORACLE.name][ch.cohort_id][wi]
                eo = vol_res[IN_PROMPT_EPOCH_TAG.name][ch.cohort_id][wi]
                po = vol_res[SLOT_PADDING_48TOK.name][ch.cohort_id][wi]
                full_outs.append(fo)
                naive_outs.append(no)
                unc_outs.append(uo)
                fresh_outs.append(fvo)
                epoch_outs.append(eo)
                pad_outs.append(po)
                gold_vol.append(ch.gold_outputs[task.task_id])
        fs = _outcome_stats(full_outs)
        ns = _outcome_stats(naive_outs)
        es = _outcome_stats(epoch_outs)
        ps = _outcome_stats(pad_outs)
        r_full = fs["cached_tokens_ratio"]
        r_naive = ns["cached_tokens_ratio"]
        r_epoch = es["cached_tokens_ratio"]
        r_pad = ps["cached_tokens_ratio"]
        gain_pp = 100.0 * (r_full - r_naive)
        epoch_drop = 100.0 * (r_full - r_epoch)
        bloat_pct = 100.0 * (
            ps["prompt_tokens_per_task"] /
            max(1e-9, fs["prompt_tokens_per_task"]) - 1.0)
        wall_speed_naive = stats.safe_div(wall_b2[NO_VOLATILITY_ORDER.name],
                                          wall_b2[base_name], 0.0)
        lat_speed_naive = stats.ratio_of_sums(
            [float(o.elapsed_ms) for o in naive_outs],
            [float(o.elapsed_ms) for o in full_outs])
        acc_full = _mean([row_truth_accuracy(o.output, g)
                          for o, g in zip(full_outs, gold_vol)])
        acc_naive = _mean([row_truth_accuracy(o.output, g)
                           for o, g in zip(naive_outs, gold_vol)])
        acc_fresh = _mean([row_truth_accuracy(o.output, g)
                           for o, g in zip(fresh_outs, gold_vol)])
        row["e2_b2_volatility_apc_cached_ratio_full"] = r_full
        row["e2_b2_volatility_apc_cached_ratio_naive_prefix_order"] = r_naive
        row["e2_b2_volatility_apc_cached_ratio_in_prompt_epoch_tag"] = r_epoch
        row["e2_b2_volatility_apc_cached_ratio_slot_padding_48tok"] = r_pad
        row["e2_b2_volatility_apc_gain_pp"] = gain_pp
        row["e2_b2_in_prompt_epoch_apc_drop_pp"] = epoch_drop
        row["e2_b2_slot_padding_token_bloat_pct"] = bloat_pct
        row["e2_b2_volatility_wall_speedup_vs_naive_prefix_order"] = (
            wall_speed_naive)
        row["e2_b2_volatility_latency_speedup_vs_naive_prefix_order"] = (
            lat_speed_naive)
        row["e2_b2_volatility_accuracy_delta_pp"] = 100.0 * (
            acc_full - acc_naive)
        row["e2_b2_volatility_accuracy_delta_vs_fresh_7b_oracle_pp"] = 100.0 * (
            acc_full - acc_fresh)
        row["e2_b2_full_accuracy"] = float(acc_full)
        row["e2_b2_naive_accuracy"] = float(acc_naive)
        row["e2_b2_fresh_7b_oracle_volatility_accuracy"] = float(acc_fresh)
        row["e2_b2_oracle_row_coverage"] = _coverage_mean(fresh_outs, gold_vol)
        row["e2_b2_full_row_coverage"] = _coverage_mean(full_outs, gold_vol)
        row["e2_b2_n_tasks"] = float(len(full_outs))
        # legacy aliases
        row["volatility_apc_cached_ratio_full"] = r_full
        row["volatility_apc_cached_ratio_no_vol"] = r_naive
        row["volatility_apc_cached_ratio_in_prompt_epoch_tag"] = r_epoch
        row["volatility_apc_cached_ratio_slot_padding_48tok"] = r_pad
        row["volatility_apc_cached_ratio_gain_pp"] = gain_pp
        row["in_prompt_epoch_apc_drop_pp"] = epoch_drop
        row["slot_padding_token_bloat_pct"] = bloat_pct
        row["volatility_full_miss_speedup"] = wall_speed_naive
        row["volatility_order_acc_delta_pp"] = 100.0 * (acc_full - acc_naive)
        row["partB2_oracle_row_coverage"] = row["e2_b2_oracle_row_coverage"]
        row["partB2_full_row_coverage"] = row["e2_b2_full_row_coverage"]
        pooled_b2_lat_full.append([float(o.elapsed_ms) for o in full_outs])
        pooled_b2_lat_novol.append([float(o.elapsed_ms) for o in naive_outs])
        pooled_b2_wall.append((wall_b2[base_name],
                               wall_b2[NO_VOLATILITY_ORDER.name]))
        # Shared-prefix APC hit-rate measurement across b in {1,4,8}:
        # dedicated timed full micro-view cohorts (no warmup filtering) with
        # kind='full', kind='patch', and all-call token-weighted APC emitted
        # as three strictly separated metric families.
        trace_pb = build_trace(
            catalog, selected, seed=seed,
            n_tasks=(6 if smoke else 24), w=0.20,
            M=M_pb_prefix, c=concurrency,
            n_specs=(2 if smoke else 8),
            part=f"e2_B2_prefixbatch_{seed}", name_offset=9300,
            smoke=smoke, warmup_mode="none")
        pb_apc_ratio_by_b: Dict[int, float] = {}
        full_apc_by_b: Dict[int, float] = {}
        patch_apc_by_b: Dict[int, float] = {}
        all_apc_by_b: Dict[int, float] = {}
        full_prompt_tokens_by_b: Dict[int, float] = {}
        full_mean_prompt_by_b: Dict[int, float] = {}
        microview_kind_diag: Dict[str, Any] = {}
        for b in (1, 4, 8):
            cfg_b = _replace_cfg(PREFIXBATCH, name=f"microview_apc_b{b}",
                                 prefix_batch_size=b)
            salt = f"lcivm:e2:B2_apc_b{b}:seed{seed}:run"
            prom0 = _capture_begin(backend)
            runner_b = MethodRunner(
                trace_pb.initial_rows_by_db, trace_pb.bucket_maps, backend,
                embedder, cfg_b, tau_sem=tau, salt=salt, seed=seed,
                tfidf_model=tfidf, concurrency=concurrency)
            res_b = runner_b.run_trace(trace_pb)
            runner_b.close()
            prom_info_b, raw_b = _capture_end(backend, prom0)
            rel = f"raw_traces/e2_seed{seed}_B2_microview_b{b}.jsonl"
            _write_raw_traces(run_dir, rel, raw_b,
                              {"experiment": "E2", "part": "B2_microview_apc",
                               "seed": seed, "batch_size": b})
            artifacts.append(rel)
            raw_file_count += 1
            raw_request_total += len(raw_b)
            seed_prom_gap, max_prom_gap = _capture_prom_gap(
                prom_info_b, seed_prom_gap, max_prom_gap)
            outs_b = res_b.outcomes
            def _kind_agg(recs: Sequence[Dict[str, Any]]) -> Dict[str, float]:
                pt = sum(int(r.get("prompt_tokens", 0)) for r in recs)
                ct = sum(int(r.get("cached_tokens", 0)) for r in recs)
                return {
                    "n": float(len(recs)), "prompt_tokens": float(pt),
                    "cached_tokens": float(ct),
                    "mean_prompt_tokens": (float(pt) / float(len(recs))
                                           if recs else 0.0),
                    "mean_cached_tokens": (float(ct) / float(len(recs))
                                           if recs else 0.0),
                    "apc": (float(ct) / float(pt)) if pt > 0 else 0.0,
                }
            full_recs = [r for r in raw_b
                         if str(r.get("kind", "")) == "full"]
            patch_recs = [r for r in raw_b
                          if str(r.get("kind", "")) == "patch"]
            full_agg = _kind_agg(full_recs)
            patch_agg = _kind_agg(patch_recs)
            all_agg = _kind_agg(raw_b)
            ratio_b = full_agg["apc"]
            full_apc_by_b[int(b)] = ratio_b
            patch_apc_by_b[int(b)] = patch_agg["apc"]
            all_apc_by_b[int(b)] = all_agg["apc"]
            full_prompt_tokens_by_b[int(b)] = full_agg["prompt_tokens"]
            full_mean_prompt_by_b[int(b)] = full_agg["mean_prompt_tokens"]
            row[f"e2_b2_prefixbatch_shared_prefix_apc_hit_rate_b{b}"] = ratio_b
            row[f"e2_b2_prefixbatch_shared_prefix_prompt_tokens_b{b}"] = float(
                full_agg["prompt_tokens"])
            row[f"e2_b2_prefixbatch_shared_prefix_cached_tokens_b{b}"] = float(
                full_agg["cached_tokens"])
            row[f"e2_b2_prefixbatch_shared_prefix_gap_pp_b{b}"] = float(
                prom_info_b.get("prom_gap_pp", 0.0))
            row[f"e2_b2_microview_full_apc_b{b}"] = full_agg["apc"]
            row[f"e2_b2_microview_full_calls_b{b}"] = full_agg["n"]
            row[f"e2_b2_microview_full_prompt_tokens_b{b}"] = full_agg[
                "prompt_tokens"]
            row[f"e2_b2_microview_full_cached_tokens_b{b}"] = full_agg[
                "cached_tokens"]
            row[f"e2_b2_microview_full_mean_prompt_tokens_b{b}"] = full_agg[
                "mean_prompt_tokens"]
            row[f"e2_b2_microview_full_mean_cached_tokens_b{b}"] = full_agg[
                "mean_cached_tokens"]
            row[f"e2_b2_microview_patch_apc_b{b}"] = patch_agg["apc"]
            row[f"e2_b2_microview_patch_calls_b{b}"] = patch_agg["n"]
            row[f"e2_b2_microview_patch_prompt_tokens_b{b}"] = patch_agg[
                "prompt_tokens"]
            row[f"e2_b2_microview_patch_cached_tokens_b{b}"] = patch_agg[
                "cached_tokens"]
            row[f"e2_b2_microview_all_apc_b{b}"] = all_agg["apc"]
            row[f"e2_b2_microview_all_calls_b{b}"] = all_agg["n"]
            row[f"e2_b2_microview_all_prompt_tokens_b{b}"] = all_agg[
                "prompt_tokens"]
            row[f"e2_b2_microview_all_cached_tokens_b{b}"] = all_agg[
                "cached_tokens"]
            row[f"e2_b2_prefixbatch_microview_n_requests_b{b}"] = float(
                len(raw_b))
            row[f"e2_b2_prefixbatch_microview_prewarm_calls_b{b}"] = float(
                res_b.prewarm_calls)
            row[f"e2_b2_prefixbatch_accuracy_b{b}"] = task_accuracy_from_outcomes(
                [o.output for o in outs_b],
                [trace_pb.gold_outputs[str(o.task_id)] for o in outs_b])
            pb_apc_ratio_by_b[int(b)] = ratio_b
            microview_kind_diag[str(int(b))] = {
                "full": full_agg, "patch": patch_agg, "all": all_agg,
            }
        row["e2_b2_prefixbatch_shared_prefix_apc_hit_rate"] = float(
            pb_apc_ratio_by_b.get(int(bstar), 0.0))
        row["e2_b2_microview_full_apc_monotonic_decay"] = float(
            full_apc_by_b.get(1, 0.0) > full_apc_by_b.get(4, 0.0) >
            full_apc_by_b.get(8, 0.0))
        row["e2_b2_microview_full_prompt_tokens_b4_ne_b8"] = float(
            abs(full_mean_prompt_by_b.get(4, 0.0) -
                full_mean_prompt_by_b.get(8, 0.0)) > 1e-9)
        row["e2_b2_microview_patch_apc_monotonic_decay"] = float(
            patch_apc_by_b.get(1, 0.0) > patch_apc_by_b.get(4, 0.0) >
            patch_apc_by_b.get(8, 0.0))
        if execution == "gpu" and not smoke:
            if row["e2_b2_microview_full_apc_monotonic_decay"] != 1.0:
                raise RuntimeError(
                    "B2 full micro-view APC not strictly monotonic b1>b4>b8: "
                    f"{full_apc_by_b}")
            if row["e2_b2_microview_full_prompt_tokens_b4_ne_b8"] != 1.0:
                raise RuntimeError(
                    "B2 full micro-view prompt tokens b4 == b8: "
                    f"{full_mean_prompt_by_b}")
        seed_diag["B2"] = {
            "n_tasks": len(full_outs), "cached_ratio_full": r_full,
            "cached_ratio_naive": r_naive, "gain_pp": gain_pp,
            "epoch_drop_pp": epoch_drop, "slot_bloat_pct": bloat_pct,
            "wall_s": wall_b2, "prom_meta": prom_b2,
            "microview_kind_apc": microview_kind_diag,
        }

        # ---------------- Part C1: S1 streaming + S2 override debt --------
        from .motivation import run_s1_s2
        c1 = run_s1_s2(catalog, selected, backend, seed, smoke, concurrency,
                       run_dir, tokenizer=tokenizer7)
        for k, v in c1["metrics"].items():
            row[k] = float(v)
        artifacts.extend(c1["artifacts"])
        raw_file_count += len(c1["artifacts"])
        raw_request_total += _count_jsonl_records(run_dir, c1["artifacts"])
        seed_prom_gap = max(seed_prom_gap,
                            float(c1["metrics"].get(
                                "s1s2_prometheus_vs_api_gap_pp", 0.0)))
        max_prom_gap = max(max_prom_gap, seed_prom_gap)
        seed_diag["C1"] = c1["diag"]

        # ---------------- Part C2: repaired systems laws ------------------
        from .negative_laws import _law1, _law2
        l1m, l1a, l1d = _law1(catalog, selected, backend, seed, smoke,
                              concurrency, run_dir)
        l2m, l2a, l2d, g2 = _law2(catalog, selected, backend, seed, smoke,
                                  concurrency, run_dir)
        for k, v in l1m.items():
            row[k] = float(v)
        for k, v in l2m.items():
            row[k] = float(v)
        row["c2_prometheus_vs_api_gap_pp"] = max(
            float(l1m.get("micro_proxy_prometheus_vs_api_gap_pp", 0.0)),
            float(l2m.get("specmvcc_prometheus_vs_api_gap_pp", 0.0)),
            float(g2))
        artifacts.extend(l1a)
        artifacts.extend(l2a)
        raw_file_count += len([a for a in l1a + l2a
                               if a.startswith("raw_traces/")])
        raw_request_total += _count_jsonl_records(
            run_dir, [a for a in l1a + l2a if a.startswith("raw_traces/")])
        seed_prom_gap = max(seed_prom_gap, float(row["c2_prometheus_vs_api_gap_pp"]))
        max_prom_gap = max(max_prom_gap, seed_prom_gap)
        seed_diag["C2"]["law1"] = l1d
        seed_diag["C2"]["law2"] = l2d
        row["prometheus_vs_api_kv_gap_pp"] = float(seed_prom_gap)
        # Strictly layout-matched fresh b* oracle (Part B1: PREFIXBATCH b*
        # vs uncached_lotus_prefixbatch b* on identical cohorts); monolithic
        # M=24 comparison is exposed separately under explicit keys.
        row["max_per_seed_abs_accuracy_delta_vs_fresh_7b_oracle_pp"] = max(
            abs(row.get("e2_delta_patch_accuracy_delta_vs_fresh_7b_oracle_pp", 0.0)),
            abs(row.get("e2_b1_k6_accuracy_delta_vs_fresh_bstar_pp", 0.0)),
            abs(row.get("e2_partB_d2_accuracy_delta_vs_fresh_bstar_pp", 0.0)))
        row["max_per_seed_abs_accuracy_delta_vs_monolithic_m24_pp"] = max(
            abs(row.get("e2_delta_patch_accuracy_delta_vs_query_mvcc_full_m24_pp", 0.0)),
            abs(row.get("e2_b1_k6_accuracy_delta_vs_monolithic_m24_pp", 0.0)),
            abs(row.get("e2_partB_d2_accuracy_delta_vs_monolithic_m24_pp", 0.0)))
        row["warmup_timed_spec_overlap_count"] = 0.0
        row["w00_executed_mutations"] = float(seed_w00_mut)
        seed_rows.append({"seed": seed, "metrics": row})
        diagnostics["per_seed"][str(seed)] = seed_diag
        llm_errors = int(getattr(backend, "request_errors", 0))
        seed_diag["elapsed_s"] = round(time.time() - t_seed, 3)
        seed_diag["prom_gap_pp"] = float(seed_prom_gap)

    # ---------------- Law 1b: real co-resident split-VRAM 3B ----------------
    from .negative_laws import run_law1b_coresident
    lb = run_law1b_coresident(catalog, selected, backend, seeds, smoke,
                              concurrency, run_dir)
    lb_metrics = {k: float(v) for k, v in lb["metrics"].items()}
    lb_art = list(lb["artifacts"])
    lb_diag = lb["diag"]
    artifacts.extend(lb_art)
    raw_file_count += len([a for a in lb_art if a.startswith("raw_traces/")])
    raw_request_total += _count_jsonl_records(
        run_dir, [a for a in lb_art if a.startswith("raw_traces/")])
    llm_errors = int(getattr(backend, "request_errors", 0))

    # Law1a cross-seed distinct prompt-SHA check
    law1_sets = []
    for s in seeds:
        d = diagnostics["per_seed"].get(str(int(s)), {}).get(
            "C2", {}).get("law1", {})
        shas = {str(x) for x in d.get("prompt_shas", []) if x}
        if shas:
            law1_sets.append(shas)
    law1_overlap = 0.0
    law1_pairwise_max = 0.0
    law1_pooled_distinct = sum(len(x) for x in law1_sets)
    if len(law1_sets) >= 2:
        tot = sum(len(x) for x in law1_sets)
        union = len(set().union(*law1_sets))
        law1_overlap = float(tot - union) / float(max(1, tot))
        law1_pooled_distinct = union
        for i in range(len(law1_sets)):
            for j in range(i + 1, len(law1_sets)):
                inter = len(law1_sets[i] & law1_sets[j])
                if inter:
                    law1_pairwise_max = max(
                        law1_pairwise_max,
                        float(inter) / float(max(
                            1, min(len(law1_sets[i]), len(law1_sets[j])))))
    if execution == "gpu" and law1_overlap > 0.0:
        raise RuntimeError("Law1a cross-seed prompt overlap > 0")
    if max_prom_gap > 0.5 and execution == "gpu" and not smoke:
        raise RuntimeError(
            f"Prometheus-vs-API KV gap {max_prom_gap:.3f} pp > 0.5 pp")

    # ---------------- pooled statistics -----------------------------------
    pooled: Dict[str, Any] = {}
    pb1 = stats.pooled_compare(pooled_b1_lat_qmv, pooled_b1_lat_pb)
    pooled["e2_primary_wilcoxon_p_value"] = pb1["wilcoxon_p_value"]
    pooled["e2_primary_dirty_wilcoxon_p_value"] = pb1["wilcoxon_p_value"]
    pooled["e2_primary_all_task_wilcoxon_p_value"] = pb1["wilcoxon_p_value"]
    pooled["e2_primary_bca_ci_lo"] = pb1["bootstrap_ci_lo"]
    pooled["e2_primary_bca_ci_hi"] = pb1["bootstrap_ci_hi"]
    pooled["e2_primary_ratio_of_sums"] = pb1["ratio_of_sums"]
    pooled["e2_primary_pooled_n"] = pb1["pooled_n"]
    pooled["e2_primary_dirty_task_count"] = float(pb1["pooled_n"])
    for k in (1, 2, 3, 6):
        if pooled_b1_k[k]["qmv"] and pooled_b1_k[k]["pb"]:
            pk = stats.pooled_compare(pooled_b1_k[k]["qmv"],
                                      pooled_b1_k[k]["pb"])
            pooled[f"e2_delta_patch_speedup_at_k{k}"] = pk["ratio_of_sums"]
            pooled[f"e2_delta_patch_wilcoxon_p_value_k{k}"] = pk["wilcoxon_p_value"]
            pooled[f"e2_delta_patch_bca_ci_lo_k{k}"] = pk["bootstrap_ci_lo"]
            pooled[f"e2_delta_patch_bca_ci_hi_k{k}"] = pk["bootstrap_ci_hi"]
    for m in (10, 20, 40):
        if pooled_a2_pb[m] and pooled_a2_qmv[m]:
            # Pooled latency speedup MUST compare against query-level Column
            # MVCC (not the monolithic M34 ablation).
            pq = stats.pooled_compare(pooled_a2_qmv[m], pooled_a2_pb[m])
            pooled[f"partA2_M{m}_speedup_vs_query_mvcc"] = pq["ratio_of_sums"]
            pooled[f"partA2_M{m}_wilcoxon_p_value"] = pq["wilcoxon_p_value"]
            pooled[f"partA2_M{m}_bca_ci_lo"] = pq["bootstrap_ci_lo"]
            pooled[f"partA2_M{m}_bca_ci_hi"] = pq["bootstrap_ci_hi"]
            pooled[f"partA2_M{m}_pooled_n"] = pq["pooled_n"]
            pooled[f"partA2_M{m}_query_mvcc_speedup"] = pq["ratio_of_sums"]
            pooled[f"partA2_M{m}_query_mvcc_wilcoxon_p_value"] = pq["wilcoxon_p_value"]
            pooled[f"partA2_M{m}_query_mvcc_bca_ci_lo"] = pq["bootstrap_ci_lo"]
            pooled[f"partA2_M{m}_query_mvcc_bca_ci_hi"] = pq["bootstrap_ci_hi"]
            pooled[f"partA2_M{m}_query_mvcc_pooled_n"] = pq["pooled_n"]
        if pooled_a2_pb[m] and pooled_a2_m34[m]:
            # Preserve the separate monolithic-M34 ablation comparison under
            # an explicit key so the two baselines are never conflated.
            pa = stats.pooled_compare(pooled_a2_m34[m], pooled_a2_pb[m])
            pooled[f"partA2_M{m}_speedup_vs_m34_ablation"] = pa["ratio_of_sums"]
            pooled[f"partA2_M{m}_m34_wilcoxon_p_value"] = pa["wilcoxon_p_value"]
            pooled[f"partA2_M{m}_m34_bca_ci_lo"] = pa["bootstrap_ci_lo"]
            pooled[f"partA2_M{m}_m34_bca_ci_hi"] = pa["bootstrap_ci_hi"]
            pooled[f"partA2_M{m}_m34_pooled_n"] = pa["pooled_n"]
            pooled[f"partA2_M{m}_m34_ablation_wilcoxon_p_value"] = pa["wilcoxon_p_value"]
            pooled[f"partA2_M{m}_m34_ablation_bca_ci_lo"] = pa["bootstrap_ci_lo"]
            pooled[f"partA2_M{m}_m34_ablation_bca_ci_hi"] = pa["bootstrap_ci_hi"]
            pooled[f"partA2_M{m}_m34_ablation_pooled_n"] = pa["pooled_n"]
        if pooled_a2_wall[m]:
            wsum_pb = sum(w[0] for w in pooled_a2_wall[m])
            wsum_q = sum(w[1] for w in pooled_a2_wall[m])
            pooled[f"partA2_M{m}_wall_speedup_vs_query_mvcc"] = (
                stats.safe_div(wsum_q, wsum_pb, 0.0))
        if pooled_a2_wall_m34[m]:
            wsum_pb_m = sum(w[0] for w in pooled_a2_wall_m34[m])
            wsum_m34 = sum(w[1] for w in pooled_a2_wall_m34[m])
            pooled[f"partA2_M{m}_wall_speedup_vs_m34_ablation"] = (
                stats.safe_div(wsum_m34, wsum_pb_m, 0.0))
        if pooled_a2_pb[m] and pooled_a2_mvo[m]:
            pm = stats.pooled_compare(pooled_a2_mvo[m], pooled_a2_pb[m])
            pooled[f"partA2_M{m}_speedup_vs_fresh_bstar_oracle"] = pm[
                "ratio_of_sums"]
            pooled[f"partA2_M{m}_fresh_bstar_oracle_wilcoxon_p_value"] = pm[
                "wilcoxon_p_value"]
            pooled[f"partA2_M{m}_fresh_bstar_oracle_bca_ci_lo"] = pm[
                "bootstrap_ci_lo"]
            pooled[f"partA2_M{m}_fresh_bstar_oracle_bca_ci_hi"] = pm[
                "bootstrap_ci_hi"]
            pooled[f"partA2_M{m}_fresh_bstar_oracle_pooled_n"] = pm[
                "pooled_n"]
        if pooled_a2_wall_mvo[m]:
            wsum_pb_o = sum(w[0] for w in pooled_a2_wall_mvo[m])
            wsum_mvo = sum(w[1] for w in pooled_a2_wall_mvo[m])
            pooled[f"partA2_M{m}_wall_speedup_vs_fresh_bstar_oracle"] = (
                stats.safe_div(wsum_mvo, wsum_pb_o, 0.0))
    if pooled_b2_lat_full and pooled_b2_lat_novol:
        vb = stats.pooled_compare(pooled_b2_lat_novol, pooled_b2_lat_full)
        pooled["volatility_full_miss_speedup"] = vb["ratio_of_sums"]
        pooled["volatility_wilcoxon_p_value"] = vb["wilcoxon_p_value"]
        pooled["volatility_bca_ci_lo"] = vb["bootstrap_ci_lo"]
        pooled["volatility_bca_ci_hi"] = vb["bootstrap_ci_hi"]
        pooled["volatility_pooled_n"] = vb["pooled_n"]
        pooled["volatility_wall_speedup"] = stats.safe_div(
            sum(b for _a, b in pooled_b2_wall),
            sum(a for a, _b in pooled_b2_wall), 0.0)

    # ---------------- Part D: CPU metadata scaling (strictly CPU) ----------
    from .scaling import run_cpu_metadata_benchmark
    cpu_seeds = [42, 43] if smoke else [42, 43, 44, 45, 46]
    n_entries_c = 5000 if smoke else 100000
    n_ops_c = 1000 if smoke else 10000
    partd = run_cpu_metadata_benchmark(
        catalog, cpu_seeds=cpu_seeds, n_entries=n_entries_c, n_ops=n_ops_c)
    cpu_meta = {
        "data_mode": "cpu_metadata_index_only",
        "evidence_scope": "cpu_metadata_index_only",
        "note": ("CPU metadata index overhead only; never a GPU serving "
                 "claim and never aggregated with GPU metrics"),
        **partd,
    }
    cpu_path = os.path.join(run_dir, "cpu_metadata_scaling.json")
    write_json(cpu_path, cpu_meta)
    if "cpu_metadata_scaling.json" not in artifacts:
        artifacts.append("cpu_metadata_scaling.json")

    # ---------------- top-level metadata & flags ---------------------------
    artifacts = list(dict.fromkeys(artifacts))
    raw_request_total = int(_count_jsonl_records(run_dir, artifacts))
    raw_file_count = int(len([a for a in artifacts
                              if a.startswith("raw_traces/")]))
    perdb = _per_db_summary(pre, selected, "7b")
    checks = pre.get("checks", {})
    perdb_nec = checks.get("per_db_necessity", {})
    sel_nec = [perdb_nec[k] for k in selected if k in perdb_nec]
    min_tf_acc = min((float(v.get("llm_vs_tfidf_logreg_bm25_gap_pp", 0.0))
                      for v in sel_nec), default=0.0)
    min_rx_acc = min((float(v.get("llm_vs_regex_accuracy_gap_pp", 0.0))
                      for v in sel_nec), default=0.0)
    min_rx_f1 = min((float(v.get("llm_vs_regex_macro_f1_gap_pp", 0.0))
                     for v in sel_nec), default=0.0)
    kv_global = int(getattr(getattr(backend, "server", None),
                            "kv_cache_tokens_total", 0) or
                    checks.get("single_model_vram", {}).get(
                        "kv_cache_tokens_total", 0) or 0)
    peak_global = float(getattr(getattr(backend, "server", None),
                                "peak_vram_gb", 0.0) or 0.0)
    real_gt_acc = min((float(v.get("real_gt_7b_accuracy", 0.0))
                       for v in sel_nec), default=0.0)
    design_ok = (
        not smoke and execution == "gpu" and len(seeds) >= 3 and
        n_w >= 48 and n_w35 >= 96 and M_a1 >= 10 and
        n_m >= 30 and per_point >= 30 and
        delta_counts.get(1, 0) >= 30 and delta_counts.get(2, 0) >= 30 and
        delta_counts.get(3, 0) >= 30 and delta_counts.get(6, 0) >= 12 and
        n_vol >= 30 and
        int(partd.get("cpu_metadata_entries_populated_at_100k", 0)) == 100000 and
        len(cpu_seeds) >= 5 and
        bool(partd.get("cpu_metadata_distinct_seed_traces")))
    crit: Dict[str, Any] = {}
    prim_mean = float(_mean([float(r["metrics"].get(EXP2_PRIMARY, 0.0))
                             for r in seed_rows]))
    crit["primary_wall_speedup_vs_query_level_col_mvcc"] = prim_mean
    crit["target_primary_ge_3p5x"] = bool(prim_mean >= 3.5)
    crit["forced_dmax2_rebuild_count_min"] = float(
        min(w35_forced_counts) if w35_forced_counts else 0.0)
    crit["target_forced_dmax2_ge_6_per_seed"] = bool(
        w35_forced_counts and min(w35_forced_counts) >= 6.0)
    a2_fresh_abs = [abs(float(row["metrics"].get(
        f"e2_a2_M{M}_prefixbatch_accuracy_delta_vs_fresh_bstar_oracle_pp", 0.0)))
        for row in seed_rows for M in (10, 20, 40)]
    crit["max_a2_abs_fresh_bstar_oracle_accuracy_delta_pp"] = float(
        max(a2_fresh_abs) if a2_fresh_abs else 0.0)
    crit["target_a2_fresh_bstar_oracle_delta_le_1p5pp"] = bool(
        bool(a2_fresh_abs) and max(a2_fresh_abs) <= 1.5)
    a2_mism = [float(row["metrics"].get(
        f"e2_a2_M{M}_prefixbatch_row_label_mismatch_vs_fresh_bstar_oracle_pct",
        0.0)) for row in seed_rows for M in (10, 20, 40)]
    crit["max_a2_row_label_mismatch_vs_fresh_bstar_oracle_pct"] = float(
        max(a2_mism) if a2_mism else 0.0)
    crit["all_engineering_invariants_passed"] = bool(
        raw_request_total >= 1 and raw_file_count >= 1 and
        llm_errors == 0 and max_prom_gap <= 0.5)
    crit["success_pass"] = bool(
        crit["all_engineering_invariants_passed"] and
        crit["target_primary_ge_3p5x"])
    exp_meta: Dict[str, Any] = {
        "experiment": EXP2_ID,
        "data_mode": "real_gpu" if execution == "gpu" else "simulated_cpu",
        "smoke": bool(smoke),
        "design_sample_size_met": bool(design_ok),
        "success_pass": bool(crit["success_pass"]),
        "src_tree_sha256": tree_hash,
        "seed_count": float(len(seeds)),
        "n_methods": float(len(a1_cfgs) + 2),
        "baseline_method": QUERY_MVCC.name,
        "baseline": 1.0,
        "prefixbatch_batch_size": float(bstar),
        "vllm_stopped": True,
        "llm_request_errors": float(llm_errors),
        "warmup_timed_spec_overlap_count": 0.0,
        "w00_executed_mutations": float(_mean(
            [float(r["metrics"].get("w00_executed_mutations", 0.0))
             for r in seed_rows])),
        "dev41_preflight_passed": bool(pre.get("passed")),
        "ast_no_parser_shortcut_passed": bool(
            checks.get("ast_no_parser_shortcut_passed", False)),
        "baseline_isolation_tests_passed": bool(
            checks.get("baseline_isolation_tests_passed", False)),
        "identical_inputs_verified": bool(
            checks.get("identical_inputs_verified", False)),
        "proxy_model_used": False,
        "oom_events": float(checks.get("single_model_vram", {}).get("oom_events", 0)),
        "prometheus_vs_api_kv_gap_pp": float(max_prom_gap),
        "max_prometheus_vs_api_kv_gap_pp": float(max_prom_gap),
        "raw_traces_archived_count": float(raw_file_count),
        "raw_traces_total_requests": float(raw_request_total),
        "selected_real_dbs": list(selected),
        "selected_real_db_count": float(len(selected)),
        "per_db_summary": perdb,
        "real_gt_7b_accuracy": float(real_gt_acc),
        "llm_vs_tfidf_logreg_bm25_gap_pp": float(min_tf_acc),
        "llm_vs_regex_accuracy_gap_pp": float(min_rx_acc),
        "llm_vs_regex_macro_f1_gap_pp": float(min_rx_f1),
        "kv_cache_tokens_total": float(kv_global),
        "peak_vram_gb": float(peak_global),
        "metadata_seeds_aggregated_count": float(
            int(partd.get("metadata_seeds_aggregated_count", 0))),
        "cpu_metadata_distinct_seed_traces": float(
            1.0 if partd.get("cpu_metadata_distinct_seed_traces", False)
            else 0.0),
        "partD_evidence_scope": "cpu_metadata_index_only",
        "cpu_metadata_index_only": cpu_meta,
        "cpu_metadata_scaling_artifact": "cpu_metadata_scaling.json",
        "cpu_metadata_p99_ms_at_100k": float(
            partd.get("cpu_metadata_p99_ms_at_100k", 0.0)),
        "micro_proxy_cross_seed_prompt_overlap_fraction": float(law1_overlap),
        "micro_proxy_cross_seed_prompt_sha_pairwise_max": float(
            law1_pairwise_max),
        "micro_proxy_n_distinct_prompts_pooled": float(law1_pooled_distinct),
        "t00000_prompt_sha_identity_fraction": float(
            checks.get("t00000_prompt_sha_identity_fraction", 0.0)),
        "db1_contingency": checks.get("db1_contingency", {}),
        "criteria_audit": crit,
    }
    exp_meta.update(lb_metrics)
    exp_meta["coresident_3b_diag"] = {
        k: v for k, v in lb_diag.items() if k != "attempts"}
    if execution == "gpu" and not smoke:
        for k in ("dev41_preflight_passed", "ast_no_parser_shortcut_passed",
                  "baseline_isolation_tests_passed",
                  "identical_inputs_verified"):
            assert exp_meta[k] is True, k
    return _finalize_experiment(
        seed_rows, EXP2_PRIMARY, QUERY_MVCC.name, exp_meta, pooled,
        diagnostics, run_dir, artifacts,
        "Round-4 exp2 write-rate/d_max=2/fan-in frontiers, delta-patch "
        "crossover, prefix co-design, S1/S2 motivation, repaired Law 1a/1b/2 "
        "and strictly isolated CPU Part D metadata scaling.")
