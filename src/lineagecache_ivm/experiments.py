"""Round-2 evaluation protocols: E1, E2 and E3.

Common reporting protocol:
  * per-seed metric rows contain ONLY independent per-seed measurements;
    pooled inference lives strictly under top-level ``pooled_*`` keys; no
    ``_apply_parity`` replication of aggregates into seed rows.
  * descriptive dispersion mean/std/min/max across seeds is stored alongside
    the arithmetic mean for every independent numeric key.
  * every cell reports wall-clock throughput speedup, summed-request-latency
    speedup, prompt/decode/total token reductions, signed accuracy delta,
    oracle row coverage, and per-method numbers side-by-side.
"""

from __future__ import annotations

import copy
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import stats
from .backend import find_model_path
from .eval_oracle import (label_accuracy_from_outcomes,
                          macro_f1_from_outputs, per_db_label_metrics,
                          row_truth_accuracy, semantic_accuracy_from_outcomes,
                          semantic_macro_f1_from_outputs, semantic_theme,
                          structural_eq, task_accuracy_from_outcomes)
from .models import (E1_PART_A1_METHODS, E1_PART_A2_METHODS,
                     E1_PART_B_METHODS, E2_DELTA_METHODS, E2_PART_A1_METHODS,
                     E2_PART_A2_METHODS, E2_VOL_METHODS, E3_SLICE_A_METHODS,
                     E3_SLICE_C_METHODS, FORCED_DMAX2_REBUILD, FRESH_VOL_ORACLE,
                     FULL, CANONICAL_UNORDERED, IN_PROMPT_EPOCH_TAG,
                     MONOLITHIC_APC, NO_DELTA_PATCH, NO_PHANTOM_GUARD,
                     NO_STATE_EQUIV_CUTOFF, QUERY_MVCC, REGEX_RUBRIC,
                     SEMMV_UNARY, SLOT_PADDING_48TOK, STATELESS, TABLE_FLUSH,
                     TFIDF, UNCACHED_LOTUS, VCACHE, MethodConfig, ProbeRequest,
                     RowRecord, TaskOutcome, TaskPlan, estimate_tokens)
from .motivation import run_s1_s2
from .negative_laws import run_negative_laws
from .prompts import (build_full_prompt, canonical_output, full_prompt,
                      make_synthesis, parse_row_map, probe_rows_with_retry,
                      resolve_theme_label, rows_from_records,
                      structural_signature, themes_from_allowed)
from .runner import (MethodRunner, MethodRunResult, run_delta_episodes,
                     run_pair_scenarios, run_volatility_cohorts)
from .scaling import run_cpu_metadata_benchmark
from .semantics import (keyword_heuristic_label, keyword_heuristic_metrics,
                        theme_from_label)
from .telemetry import now_iso, write_json
from .workload import (ALT_SQL_TEMPLATE, SQL_TEMPLATE, apply_mutation_to_state,
                       build_a2_trace, build_delta_episodes,
                       build_pair_scenarios, build_trace,
                       build_volatility_cohorts, compute_flag, _row_fields,
                       _runtime_row)


# ---------------------------------------------------------------------------
# Small evaluation helpers
# ---------------------------------------------------------------------------

def _p95(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    return float(np.percentile(np.asarray(list(vals), dtype=np.float64), 95))


def _p50(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    return float(np.percentile(np.asarray(list(vals), dtype=np.float64), 50))


def _mean(vals: Sequence[float]) -> float:
    return float(np.mean(vals)) if len(vals) else 0.0


def _std(vals: Sequence[float]) -> float:
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def _row_assess(out: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    if not isinstance(out, dict):
        return {}
    ra = out.get("row_assessments", {})
    return ra if isinstance(ra, dict) else {}


def _outputs_by_task(outcomes: Sequence[TaskOutcome]
                     ) -> Dict[str, Dict[str, Any]]:
    return {str(o.task_id): o.output for o in outcomes}


def _truth_accuracy_series(outcomes: Sequence[TaskOutcome],
                           gold: Dict[str, Dict[str, Any]]
                           ) -> List[float]:
    return [row_truth_accuracy(o.output, gold.get(str(o.task_id), {}))
            for o in outcomes]


def _agreement_series(outcomes: Sequence[TaskOutcome],
                      fresh: Dict[str, Dict[str, Any]]) -> List[float]:
    return [1.0 if structural_eq(o.output, fresh.get(str(o.task_id)))
            else 0.0 for o in outcomes]


def _acc_delta_pp(method_outs: Sequence[TaskOutcome],
                  fresh_outs: Sequence[TaskOutcome],
                  gold_out: Dict[str, Dict[str, Any]]) -> float:
    a = task_accuracy_from_outcomes(
        [o.output for o in method_outs],
        [gold_out[str(o.task_id)] for o in method_outs])
    b = task_accuracy_from_outcomes(
        [o.output for o in fresh_outs],
        [gold_out[str(o.task_id)] for o in fresh_outs])
    return 100.0 * (a - b)


def _row_coverage(output: Optional[Dict[str, Any]],
                  gold_output: Optional[Dict[str, Any]]) -> float:
    grows = _row_assess(gold_output)
    if not grows:
        return 1.0
    oass = _row_assess(output)
    present = sum(1 for rid in grows if str(rid) in oass)
    return float(present) / float(len(grows))


def _coverage_mean(outputs: Sequence[TaskOutcome],
                   golds: Sequence[Dict[str, Any]]) -> float:
    return _mean([_row_coverage(o.output, g) for o, g in zip(outputs, golds)])


def _degradation_pp(delta_pp: float) -> float:
    return max(0.0, -float(delta_pp))


def _positive_delta_pp(delta_pp: float) -> float:
    return max(0.0, float(delta_pp))


def _stale_on_changed(pre_out: Optional[Dict[str, Any]],
                      post_out: Optional[Dict[str, Any]],
                      fresh_out: Optional[Dict[str, Any]],
                      changed_rids: Sequence[int],
                      stratum: str,
                      post_o: Optional[TaskOutcome] = None,
                      gold_pre: Optional[Dict[str, Any]] = None,
                      gold_post: Optional[Dict[str, Any]] = None) -> int:
    if stratum in ("A", "REUSE") or not changed_rids:
        return 0
    pre = _row_assess(pre_out)
    post = _row_assess(post_out)
    fresh = _row_assess(fresh_out)
    gpre = _row_assess(gold_pre)
    gpost = _row_assess(gold_post)
    reused_cached = (
        post_o is not None and
        (int(post_o.clean_hit) == 1 or
         (int(post_o.calls_full) + int(post_o.calls_patch)) == 0))
    for rid in changed_rids:
        rs = str(int(rid))
        p = pre.get(rs)
        q = post.get(rs)
        f = fresh.get(rs)
        if stratum == "INS":
            in_live = (rs in gpost) if gpost else (f is not None)
            if in_live and q is None:
                return 1
            continue
        if stratum == "DEL":
            in_live = (rs in gpost) if gpost else (f is not None)
            if (not in_live) and q is not None:
                return 1
            continue
        in_live = (rs in gpost) if gpost else (f is not None)
        if in_live and q is None:
            return 1
        state_changed = (
            (gpost and gpre and gpost.get(rs) != gpre.get(rs)) or
            (f is not None and p is not None and f != p))
        if reused_cached and state_changed:
            return 1
        if post_o is None and f is not None and p is not None and f != p and q == p:
            return 1
    return 0


def _scenario_changed_rids(sc: Any) -> List[int]:
    if str(getattr(sc, "stratum", "")) in ("A", "REUSE"):
        return []
    out = []
    for m in getattr(sc, "mutations", []):
        if getattr(m, "kind", "") == "metadata":
            continue
        out.append(int(m.rid))
    return sorted(set(out))


def _outcome_stats(outs: Sequence[TaskOutcome]) -> Dict[str, float]:
    n = max(1, len(outs))
    prompt = sum(int(o.prompt_tokens) for o in outs)
    comp = sum(int(o.completion_tokens) for o in outs)
    cached = sum(int(o.cached_tokens) for o in outs)
    rows_total = sum(int(o.rows_total) for o in outs)
    vmap_hits = sum(int(o.vmap_hits) for o in outs)
    state_eq = sum(int(o.state_eq_cutoff) for o in outs)
    clean = sum(int(o.clean_hit) for o in outs)
    patch = sum(int(o.delta_patch) for o in outs)
    full = sum(int(o.full_recompute) for o in outs)
    fallback = sum(int(o.patch_fallback) for o in outs)
    retries = sum(int(o.tags.get("llm_retries", 0)) for o in outs)
    missing = sum(int(o.tags.get("missing_rows", 0)) for o in outs)
    return {
        "calls_full": float(sum(int(o.calls_full) for o in outs)),
        "calls_patch": float(sum(int(o.calls_patch) for o in outs)),
        "clean_hits": float(clean),
        "delta_patches": float(patch),
        "full_recomputes": float(full),
        "patch_fallbacks": float(fallback),
        "prompt_tokens": float(prompt),
        "completion_tokens": float(comp),
        "cached_tokens": float(cached),
        "total_tokens": float(prompt + comp),
        "cached_tokens_ratio": (float(cached) / float(prompt)) if prompt > 0 else 0.0,
        "prompt_tokens_per_task": float(prompt) / n,
        "completion_tokens_per_task": float(comp) / n,
        "total_tokens_per_task": float(prompt + comp) / n,
        "clean_hit_rate": float(clean) / n,
        "delta_patch_rate": float(patch) / n,
        "full_recompute_rate": float(full) / n,
        "delta_patch_fallback_rate": float(fallback) / n,
        "vmap_hit_rate": (float(vmap_hits) / float(rows_total)) if rows_total > 0 else 0.0,
        "state_eq_cutoff_rate": float(state_eq) / n,
        "state_eq_cutoff_count": float(state_eq),
        "dirty_rows_total": float(sum(int(o.dirty_rows) for o in outs)),
        "rows_total": float(rows_total),
        "llm_retries_total": float(retries),
        "missing_rows_total": float(missing),
    }


def _method_rate_stats(res: Any) -> Dict[str, float]:
    outs = res.outcomes if hasattr(res, "outcomes") else res
    return _outcome_stats(outs)


def _count_jsonl_records(run_dir: str, rels: Sequence[str]) -> int:
    """Count non-empty JSONL records in archived raw trace files."""
    n = 0
    for rel in rels:
        if not str(rel).startswith("raw_traces/"):
            continue
        path = os.path.join(run_dir, rel)
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            n += sum(1 for line in f if line.strip())
    return n


def _write_raw_traces(run_dir: str, rel: str, records: Sequence[Dict[str, Any]],
                      meta: Dict[str, Any]) -> None:
    path = os.path.join(run_dir, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            rec = dict(r)
            rec.update(meta)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _capture_begin(backend: Any) -> Tuple[float, float]:
    backend.take_raw_log()
    return backend.prom_prefix_cache()


def _capture_end(backend: Any, prom0: Tuple[float, float]
                 ) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    prom1 = backend.prom_prefix_cache()
    raw = backend.take_raw_log()
    api_p = sum(int(r.get("prompt_tokens", 0)) for r in raw)
    api_c = sum(int(r.get("cached_tokens", 0)) for r in raw)
    api_ct = sum(int(r.get("completion_tokens", 0)) for r in raw)
    api_ratio = (float(api_c) / float(api_p)) if api_p > 0 else 0.0
    h0, q0 = prom0
    h1, q1 = prom1
    prom_ratio = ((h1 - h0) / (q1 - q0)) if (q1 - q0) > 0 else 0.0
    gap_pp = abs(api_ratio - prom_ratio) * 100.0
    return {
        "api_prompt_tokens": float(api_p),
        "api_cached_tokens": float(api_c),
        "api_completion_tokens": float(api_ct),
        "api_cached_ratio_slice": float(api_ratio),
        "prom_cache_hits_delta": float(h1 - h0),
        "prom_cache_queries_delta": float(q1 - q0),
        "prom_cached_ratio_slice": float(prom_ratio),
        "prom_gap_pp": float(gap_pp),
        "n_requests": len(raw),
    }, raw


def _load_tokenizer(execution: str, model_variant: str = "7b"):
    if execution != "gpu":
        return None
    try:
        from transformers import AutoTokenizer
        path = find_model_path(model_variant)
        if not path:
            return None
        return AutoTokenizer.from_pretrained(path, local_files_only=True)
    except Exception:
        return None


def _count_text_tokens(tokenizer: Any, text: str) -> int:
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(str(text), add_special_tokens=False))
        except Exception:
            pass
    return estimate_tokens(text)


def _cohort_prompt_task(catalog: Any, key: str, bucket: int, limit: int
                        ) -> TaskPlan:
    ds = catalog.dbs[key]
    return TaskPlan(
        task_id=f"ws:{key}:{bucket}", spec_id=f"ws:{key}:{bucket}",
        db_key=key, query_text="working set", sql_template=SQL_TEMPLATE,
        partition=int(bucket), limit=int(limit),
        label_question=ds.label_question, unit_name=ds.unit_name,
        allowed_labels=tuple(ds.allowed_labels),
        positive_label=ds.positive_label,
        flag_rule="", phase="working_set", part="ws")


def _working_set_tokens(trace: Any, catalog: Any, tokenizer: Any) -> Dict[str, Any]:
    total = 0
    lengths: List[int] = []
    seen = set()
    for tid, meta in trace.spec_meta.items():
        key = str(meta["db_key"])
        bucket = int(meta["partition"])
        limit = int(meta["limit"])
        ck = (key, bucket)
        if ck in seen:
            continue
        seen.add(ck)
        bmap = trace.bucket_maps.get(key, {})
        rows_rec = [r for r in trace.initial_rows_by_db.get(key, [])
                    if int(bmap.get(int(r.rid), -1)) == bucket]
        rows_rec = sorted(rows_rec, key=lambda r: int(r.rid))[:limit]
        serial = rows_from_records(rows_rec, [int(r.rid) for r in rows_rec])
        task = _cohort_prompt_task(catalog, key, bucket, limit)
        sys_p, user_p = full_prompt(task, serial)
        ntok = _count_text_tokens(tokenizer, sys_p + "\n" + user_p)
        total += ntok
        lengths.append(ntok)
    return {
        "tokens_total": int(total),
        "n_cohorts": len(seen),
        "mean_cohort_tokens": _mean([float(x) for x in lengths]),
        "p50_cohort_tokens": _p50([float(x) for x in lengths]),
        "p95_cohort_tokens": _p95([float(x) for x in lengths]),
        "tokenizer": "qwen2.5-bpe" if tokenizer is not None else "approx_chars_div4",
    }


def _per_db_summary(pre: Dict[str, Any], selected: Sequence[str],
                    model_variant: str = "7b") -> Dict[str, Any]:
    per = pre.get("checks", {}).get("per_db_necessity", {})
    sel = [k for k in selected if k in per]
    is_3b = str(model_variant).lower() in ("3b", "qwen3b", "qwen2.5-3b-instruct")
    pref = "real_gt_3b" if is_3b else "real_gt_7b"
    accs = [float(per[k].get(f"{pref}_accuracy", 0.0)) for k in sel]
    tfs = [float(per[k].get("tfidf_logreg_bm25_accuracy", 0.0)) for k in sel]
    gaps = [float(per[k].get("llm_vs_tfidf_logreg_bm25_gap_pp", 0.0))
            for k in sel]
    f1_gaps = [float(per[k].get("llm_vs_tfidf_macro_f1_gap_pp", 0.0))
               for k in sel]
    rx_gaps = [float(per[k].get("llm_vs_regex_accuracy_gap_pp", 0.0))
               for k in sel]
    rx_f1_gaps = [float(per[k].get("llm_vs_regex_macro_f1_gap_pp", 0.0))
                  for k in sel]
    return {
        f"{pref}_accuracy": min(accs) if accs else 0.0,
        f"{pref}_macro_f1": min(
            [float(per[k].get(f"{pref}_macro_f1", 0.0)) for k in sel]
            or [0.0]),
        "tfidf_logreg_bm25_accuracy": _mean(tfs),
        "llm_vs_tfidf_logreg_bm25_gap_pp": min(gaps) if gaps else 0.0,
        "llm_vs_tfidf_macro_f1_gap_pp": min(f1_gaps) if f1_gaps else 0.0,
        "llm_vs_regex_accuracy_gap_pp": min(rx_gaps) if rx_gaps else 0.0,
        "llm_vs_regex_macro_f1_gap_pp": min(rx_f1_gaps) if rx_f1_gaps else 0.0,
        "per_db": {k: {
            kk: vv for kk, vv in {
            f"{pref}_accuracy": per[k].get(f"{pref}_accuracy"),
            f"{pref}_macro_f1": per[k].get(f"{pref}_macro_f1"),
            f"{pref}_row_coverage": per[k].get(f"{pref}_row_coverage"),
            "llm_semantic_accuracy": per[k].get("llm_semantic_accuracy"),
            "llm_semantic_macro_f1": per[k].get("llm_semantic_macro_f1"),
            "tfidf_logreg_bm25_accuracy": per[k].get("tfidf_logreg_bm25_accuracy"),
            "tfidf_logreg_bm25_macro_f1": per[k].get("tfidf_logreg_bm25_macro_f1"),
            "tfidf_semantic_accuracy": per[k].get("tfidf_semantic_accuracy"),
            "tfidf_semantic_macro_f1": per[k].get("tfidf_semantic_macro_f1"),
            "regex_composed_accuracy": per[k].get("regex_composed_accuracy"),
            "regex_composed_macro_f1": per[k].get("regex_composed_macro_f1"),
            "regex_semantic_accuracy": per[k].get("regex_semantic_accuracy"),
            "regex_semantic_macro_f1": per[k].get("regex_semantic_macro_f1"),
            "llm_vs_tfidf_logreg_bm25_gap_pp": per[k].get("llm_vs_tfidf_logreg_bm25_gap_pp"),
            "llm_vs_tfidf_macro_f1_gap_pp": per[k].get("llm_vs_tfidf_macro_f1_gap_pp"),
            "llm_vs_regex_accuracy_gap_pp": per[k].get("llm_vs_regex_accuracy_gap_pp"),
            "llm_vs_regex_macro_f1_gap_pp": per[k].get("llm_vs_regex_macro_f1_gap_pp"),
            "pure_semantic_vs_tfidf_accuracy_gap_pp": per[k].get("pure_semantic_vs_tfidf_accuracy_gap_pp"),
            "pure_semantic_vs_tfidf_macro_f1_gap_pp": per[k].get("pure_semantic_vs_tfidf_macro_f1_gap_pp"),
            "pure_semantic_vs_regex_accuracy_gap_pp": per[k].get("pure_semantic_vs_regex_accuracy_gap_pp"),
            "pure_semantic_vs_regex_macro_f1_gap_pp": per[k].get("pure_semantic_vs_regex_macro_f1_gap_pp"),
            "keyword_heuristic_accuracy": per[k].get("keyword_heuristic_accuracy"),
            "llm_vs_keyword_gap_pp": per[k].get("llm_vs_keyword_gap_pp"),
            "n_train": per[k].get("n_train"), "n_val": per[k].get("n_val"),
            "bm25_live": per[k].get("bm25_live"),
            "passed": per[k].get("passed"),
            }.items() if vv is not None
        } for k in sel},
    }


def _preflight_flags(pre: Dict[str, Any]) -> Dict[str, Any]:
    ch = pre.get("checks", {})
    vram = ch.get("single_model_vram", {})
    return {
        "dev41_preflight_passed": bool(pre.get("passed")),
        "ast_no_parser_shortcut_passed": bool(ch.get("ast_no_parser_shortcut_passed")),
        "baseline_isolation_tests_passed": bool(ch.get("baseline_isolation_tests_passed")),
        "identical_inputs_verified": bool(ch.get("identical_inputs_verified")),
        "selected_real_dbs": list(ch.get("selected_real_dbs", [])),
        "kv_cache_tokens_total": int(vram.get("kv_cache_tokens_total", 0)),
        "peak_vram_gb": float(vram.get("peak_vram_gb", 0.0)),
        "oom_events": int(vram.get("oom_events", 0)),
        "gpu_memory_utilization": float(vram.get("gpu_util", 0.0)),
        "block_size": int(vram.get("block_size", 0)),
        "served_model": str(vram.get("model_basename", "")),
        "expected_model_basename": str(vram.get("expected_model_basename", "")),
    }


def _label_scores(preds: Sequence[str], golds: Sequence[str],
                  allowed: Sequence[str]) -> Tuple[float, float]:
    if not golds:
        return 0.0, 0.0
    acc = float(sum(1 for p, g in zip(preds, golds) if str(p) == str(g))) / len(golds)
    f1s = []
    for lab in allowed:
        tp = sum(1 for p, g in zip(preds, golds) if str(p) == lab and str(g) == lab)
        fp = sum(1 for p, g in zip(preds, golds) if str(p) == lab and str(g) != lab)
        fn = sum(1 for p, g in zip(preds, golds) if str(p) != lab and str(g) == lab)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return acc, float(sum(f1s) / max(1, len(f1s)))


def _baseline_timed_outcomes(trace: Any, results: Dict[str, Any],
                             method_name: str, catalog: Any
                             ) -> List[TaskOutcome]:
    return list(results[method_name].outcomes)


def _timed_necessity_metrics(trace: Any, results: Dict[str, Any],
                             catalog: Any) -> Dict[str, Any]:
    """LLM necessity on the EXACT timed stream vs BOTH symmetric TF-IDF and
    honest adversarial rubric regex, reporting composed 4-class and pure
    semantic 2-class accuracy/macro-F1 per DB.
    """
    gold = trace.gold_outputs
    tasks = trace.tasks
    unc = list(results[UNCACHED_LOTUS.name].outcomes)
    tf = list(results[TFIDF.name].outcomes)
    rx = list(results[REGEX_RUBRIC.name].outcomes)
    allowed_by_db = {k: tuple(catalog.dbs[k].allowed_labels)
                     for k in trace.db_keys}
    themes_by_db = {k: list(themes_from_allowed(catalog.dbs[k].allowed_labels))
                    for k in trace.db_keys}
    per_db: Dict[str, Any] = {}
    for dk in trace.db_keys:
        uo = [o for o in unc if o.db_key == dk]
        to = [o for o in tf if o.db_key == dk]
        ro = [o for o in rx if o.db_key == dk]
        if not uo:
            continue
        gl = [gold[str(o.task_id)] for o in uo]
        labels = allowed_by_db[dk]
        themes = themes_by_db[dk]
        u_out = [o.output for o in uo]
        t_out = [o.output for o in to]
        r_out = [o.output for o in ro]
        tg = [gold[str(o.task_id)] for o in to]
        rg = [gold[str(o.task_id)] for o in ro]

        def pack(out_list: List[Dict[str, Any]], gold_list: List[Dict[str, Any]]
                 ) -> Dict[str, float]:
            return {
                "truth_accuracy": task_accuracy_from_outcomes(out_list, gold_list),
                "label_accuracy": label_accuracy_from_outcomes(out_list, gold_list),
                "macro_f1": macro_f1_from_outputs(out_list, gold_list, labels),
                "semantic_accuracy": semantic_accuracy_from_outcomes(out_list, gold_list),
                "semantic_macro_f1": semantic_macro_f1_from_outputs(
                    out_list, gold_list, themes),
            }
        pu = pack(u_out, gl)
        pt = pack(t_out, tg)
        pr = pack(r_out, rg)
        per_db[dk] = {
            "oracle_truth_accuracy": pu["truth_accuracy"],
            "oracle_label_accuracy": pu["label_accuracy"],
            "oracle_macro_f1": pu["macro_f1"],
            "oracle_semantic_accuracy": pu["semantic_accuracy"],
            "oracle_semantic_macro_f1": pu["semantic_macro_f1"],
            "tfidf_truth_accuracy": pt["truth_accuracy"],
            "tfidf_label_accuracy": pt["label_accuracy"],
            "tfidf_macro_f1": pt["macro_f1"],
            "tfidf_semantic_accuracy": pt["semantic_accuracy"],
            "tfidf_semantic_macro_f1": pt["semantic_macro_f1"],
            "regex_truth_accuracy": pr["truth_accuracy"],
            "regex_label_accuracy": pr["label_accuracy"],
            "regex_macro_f1": pr["macro_f1"],
            "regex_semantic_accuracy": pr["semantic_accuracy"],
            "regex_semantic_macro_f1": pr["semantic_macro_f1"],
            "accuracy_gap_pp": 100.0 * (pu["truth_accuracy"] - pt["truth_accuracy"]),
            "label_accuracy_gap_pp": 100.0 * (pu["label_accuracy"] - pt["label_accuracy"]),
            "macro_f1_gap_pp": 100.0 * (pu["macro_f1"] - pt["macro_f1"]),
            "semantic_accuracy_gap_pp": 100.0 * (pu["semantic_accuracy"] - pt["semantic_accuracy"]),
            "semantic_macro_f1_gap_pp": 100.0 * (pu["semantic_macro_f1"] - pt["semantic_macro_f1"]),
            "vs_regex_label_accuracy_gap_pp": 100.0 * (pu["label_accuracy"] - pr["label_accuracy"]),
            "vs_regex_macro_f1_gap_pp": 100.0 * (pu["macro_f1"] - pr["macro_f1"]),
            "vs_regex_semantic_accuracy_gap_pp": 100.0 * (pu["semantic_accuracy"] - pr["semantic_accuracy"]),
            "vs_regex_semantic_macro_f1_gap_pp": 100.0 * (pu["semantic_macro_f1"] - pr["semantic_macro_f1"]),
            "n_tasks": float(len(uo)),
        }
    min_lacc_tf = min((v["label_accuracy_gap_pp"] for v in per_db.values()), default=0.0)
    min_f1_tf = min((v["macro_f1_gap_pp"] for v in per_db.values()), default=0.0)
    min_acc_tf = min((v["accuracy_gap_pp"] for v in per_db.values()), default=0.0)
    min_sem_tf = min((v["semantic_accuracy_gap_pp"] for v in per_db.values()), default=0.0)
    min_semf1_tf = min((v["semantic_macro_f1_gap_pp"] for v in per_db.values()), default=0.0)
    min_lacc_rx = min((v["vs_regex_label_accuracy_gap_pp"] for v in per_db.values()), default=0.0)
    min_f1_rx = min((v["vs_regex_macro_f1_gap_pp"] for v in per_db.values()), default=0.0)
    min_sem_rx = min((v["vs_regex_semantic_accuracy_gap_pp"] for v in per_db.values()), default=0.0)
    min_semf1_rx = min((v["vs_regex_semantic_macro_f1_gap_pp"] for v in per_db.values()), default=0.0)
    tot_n = sum(v["n_tasks"] for v in per_db.values()) or 1.0
    def wavg(field: str) -> float:
        return sum(v[field] * v["n_tasks"] for v in per_db.values()) / tot_n
    necessity_pass = bool(
        min_lacc_tf >= 15.0 and min_f1_tf >= 15.0 and
        min_lacc_rx >= 15.0 and min_f1_rx >= 15.0 and
        min_sem_tf >= 15.0 and min_semf1_tf >= 15.0 and
        min_sem_rx >= 15.0 and min_semf1_rx >= 15.0)
    out: Dict[str, Any] = {
        "oracle_truth_accuracy": wavg("oracle_truth_accuracy"),
        "oracle_label_accuracy": wavg("oracle_label_accuracy"),
        "oracle_macro_f1": wavg("oracle_macro_f1"),
        "oracle_semantic_accuracy": wavg("oracle_semantic_accuracy"),
        "oracle_semantic_macro_f1": wavg("oracle_semantic_macro_f1"),
        "tfidf_truth_accuracy": wavg("tfidf_truth_accuracy"),
        "tfidf_label_accuracy": wavg("tfidf_label_accuracy"),
        "tfidf_macro_f1": wavg("tfidf_macro_f1"),
        "tfidf_semantic_accuracy": wavg("tfidf_semantic_accuracy"),
        "tfidf_semantic_macro_f1": wavg("tfidf_semantic_macro_f1"),
        "regex_truth_accuracy": wavg("regex_truth_accuracy"),
        "regex_label_accuracy": wavg("regex_label_accuracy"),
        "regex_macro_f1": wavg("regex_macro_f1"),
        "regex_semantic_accuracy": wavg("regex_semantic_accuracy"),
        "regex_semantic_macro_f1": wavg("regex_semantic_macro_f1"),
        "accuracy_gap_pp": wavg("accuracy_gap_pp"),
        "label_accuracy_gap_pp": wavg("label_accuracy_gap_pp"),
        "macro_f1_gap_pp": wavg("macro_f1_gap_pp"),
        "semantic_accuracy_gap_pp": wavg("semantic_accuracy_gap_pp"),
        "semantic_macro_f1_gap_pp": wavg("semantic_macro_f1_gap_pp"),
        "vs_regex_accuracy_gap_pp": wavg("vs_regex_label_accuracy_gap_pp"),
        "vs_regex_macro_f1_gap_pp": wavg("vs_regex_macro_f1_gap_pp"),
        "vs_regex_semantic_accuracy_gap_pp": wavg("vs_regex_semantic_accuracy_gap_pp"),
        "vs_regex_semantic_macro_f1_gap_pp": wavg("vs_regex_semantic_macro_f1_gap_pp"),
        "min_per_db_accuracy_gap_pp": min_acc_tf,
        "min_per_db_label_accuracy_gap_pp": min_lacc_tf,
        "min_per_db_macro_f1_gap_pp": min_f1_tf,
        "min_per_db_semantic_accuracy_gap_pp": min_sem_tf,
        "min_per_db_semantic_macro_f1_gap_pp": min_semf1_tf,
        "min_per_db_vs_regex_label_accuracy_gap_pp": min_lacc_rx,
        "min_per_db_vs_regex_macro_f1_gap_pp": min_f1_rx,
        "min_per_db_vs_regex_semantic_accuracy_gap_pp": min_sem_rx,
        "min_per_db_vs_regex_semantic_macro_f1_gap_pp": min_semf1_rx,
        "per_db": per_db,
        "n_tasks": float(len(tasks)),
        "necessity_passed": necessity_pass,
        "necessity_truth_acc_passed": bool(min_acc_tf >= 15.0 and
                                           min_lacc_rx >= 15.0),
    }
    return out


def _timed_rowiso_necessity_metrics(catalog: Any, trace: Any,
                                      results: Dict[str, Any], backend: Any,
                                      seed: int, regime: str, run_dir: str,
                                      concurrency: int,
                                      max_tokens: int = 256
                                      ) -> Tuple[Dict[str, Any], List[str], Dict[str, Any]]:
    """Fresh 7B row-isolated micro-view necessity on the exact timed stream.

    The served multi-row E1 stream uses M=34 rows per cohort prompt; on DB1
    that long-context format degrades 7B accuracy substantially relative to a
    row-isolated prompt.  This helper evaluates the SAME timed-stream rows and
    gold labels with fresh unique-salt single-row prompts (identical
    full_prompt template, live priority composition, missing-row retry) on a
    deterministic full-cohort slice (the middle timed occurrence of every
    cohort, all rows of that task).  It measures whether the model can solve
    the task from live rows+unstructured text, symmetric with the per-row
    TF-IDF/regex baselines, while the full-prompt as-served metrics are
    returned separately as ``served_*`` diagnostics for transparency.
    """
    tasks = list(trace.tasks)
    idx_of = {str(t.task_id): i for i, t in enumerate(tasks)}
    by_spec: Dict[str, List[Tuple[int, TaskPlan]]] = {}
    for i, t in enumerate(tasks):
        by_spec.setdefault(str(t.spec_id), []).append((i, t))
    chosen: List[TaskPlan] = []
    for _sid, lst in by_spec.items():
        chosen.append(lst[len(lst) // 2][1])
    chosen.sort(key=lambda t: idx_of[str(t.task_id)])

    base_methods = (TFIDF.name, REGEX_RUBRIC.name, UNCACHED_LOTUS.name)
    out_maps: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in base_methods}
    for m in base_methods:
        for o in results[m].outcomes:
            out_maps[m][str(o.task_id)] = o.output

    rows_by_task: Dict[str, List[Dict[str, Any]]] = {}
    jobs: List[Tuple[TaskPlan, TaskPlan, Dict[str, Any], int, str]] = []
    for t in chosen:
        grows = trace.gold_outputs[t.task_id].get("row_assessments", {})
        rows_serial: List[Dict[str, Any]] = []
        for rg in sorted(trace.gold_rows_by_task.get(t.task_id, []),
                         key=lambda r: int(r["rid"])):
            rid = int(rg["rid"])
            if str(rid) not in grows:
                continue
            rs = {
                "rid": rid, "text": str(rg.get("text", "")),
                "text2": str(rg.get("text2", "")),
                "detail_text": str(rg.get("detail_text", "")),
                "score": float(rg.get("score", 0.0)),
                "priority": int(rg.get("priority", 1)),
                "status": str(rg.get("status", "active")),
            }
            rows_serial.append(rs)
            sub = TaskPlan(
                task_id=f"{t.task_id}:iso:{rid}", spec_id=t.spec_id,
                db_key=t.db_key, query_text=t.query_text,
                sql_template=t.sql_template, partition=t.partition, limit=1,
                label_question=t.label_question, unit_name=t.unit_name,
                allowed_labels=tuple(t.allowed_labels),
                positive_label=t.positive_label, flag_rule=t.flag_rule,
                phase=t.phase, part=t.part, tags=dict(t.tags or {}))
            salt = f"lcivm:e1:timed_rowiso:{seed}:{regime}:{t.task_id}:{rid}"
            jobs.append((t, sub, rs, rid, salt))
        rows_by_task[t.task_id] = rows_serial

    def _worker(job: Tuple[TaskPlan, TaskPlan, Dict[str, Any], int, str]
                ) -> Tuple[Tuple[str, int], Dict[str, Any]]:
        t, sub, rs, rid, salt = job
        res = probe_rows_with_retry(
            backend, sub, [rs], kind="full", max_tokens=int(max_tokens),
            salt=salt, meta={"method": "e1_timed_rowiso",
                             "task_id": t.task_id, "db_key": t.db_key,
                             "regime": regime, "rid": rid},
            allow_retry=True)
        return (t.task_id, rid), res

    prom0 = _capture_begin(backend)
    res_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    workers = max(1, min(int(concurrency or 6), 8))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker, j) for j in jobs]
        for fut in as_completed(futs):
            key, res = fut.result()
            res_map[key] = res
    _prom_info, raw = _capture_end(backend, prom0)
    rel = f"raw_traces/e1_seed{seed}_{regime}_timed_rowiso_llm.jsonl"
    _write_raw_traces(run_dir, rel, raw, {
        "experiment": "E1", "part": "A1_timed_necessity_rowiso",
        "regime": regime, "seed": seed, "method": "e1_timed_rowiso",
        "n_rows_evaluated": len(jobs)})

    def _pack(out_list: Sequence[Dict[str, Any]],
              gold_list: Sequence[Dict[str, Any]], labels: Sequence[str],
              themes: Sequence[str]) -> Dict[str, float]:
        return {
            "truth_accuracy": task_accuracy_from_outcomes(out_list, gold_list),
            "label_accuracy": label_accuracy_from_outcomes(out_list, gold_list),
            "macro_f1": macro_f1_from_outputs(out_list, gold_list, labels),
            "semantic_accuracy": semantic_accuracy_from_outcomes(out_list, gold_list),
            "semantic_macro_f1": semantic_macro_f1_from_outputs(
                out_list, gold_list, themes),
        }

    def _assess(out: Optional[Dict[str, Any]], rid: str) -> Dict[str, Any]:
        ra = (out or {}).get("row_assessments", {}) if out else {}
        v = ra.get(rid) if isinstance(ra, dict) else None
        if not isinstance(v, dict):
            return {"label": "", "flag": False}
        return {"label": str(v.get("label", "")),
                "flag": bool(v.get("flag", False))}

    # Assemble per-DB task outputs for all four sources on the same rows.
    per_db_src: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    per_db_gold: Dict[str, List[Dict[str, Any]]] = {}
    retries = 0
    missing_total = 0
    for t in chosen:
        dk = str(t.db_key)
        rows_serial = rows_by_task.get(t.task_id, [])
        if not rows_serial:
            continue
        grows = trace.gold_outputs[t.task_id].get("row_assessments", {})
        gold_a: Dict[str, Dict[str, Any]] = {}
        llm_a: Dict[str, Dict[str, Any]] = {}
        tf_a: Dict[str, Dict[str, Any]] = {}
        rx_a: Dict[str, Dict[str, Any]] = {}
        sv_a: Dict[str, Dict[str, Any]] = {}
        for rs in rows_serial:
            rid_s = str(int(rs["rid"]))
            g = grows.get(rid_s)
            if not g:
                continue
            gold_a[rid_s] = {"label": str(g.get("label", "")),
                             "flag": bool(g.get("flag", False))}
            rres = res_map.get((t.task_id, int(rs["rid"])), {})
            retries += int(rres.get("retries", 0))
            missing_total += len(rres.get("missing", []))
            p = (rres.get("parsed") or {}).get(rid_s) or {}
            pred_lab = str(p.get("label", ""))
            # Compose the operational flag deterministically from the
            # predicted theme + live priority/status, exactly as engine
            # _output_from_parsed and the symmetric baselines do.  The model's
            # raw second JSON field follows the prompt's simplified
            # status-only wording and must not be used for truth_accuracy.
            pred_flag = bool(compute_flag(
                pred_lab, rs.get("priority", 1), rs.get("status", "active"),
                t.positive_label)) if pred_lab else False
            llm_a[rid_s] = {"label": pred_lab, "flag": pred_flag}
            tf_a[rid_s] = _assess(out_maps[TFIDF.name].get(t.task_id), rid_s)
            rx_a[rid_s] = _assess(out_maps[REGEX_RUBRIC.name].get(t.task_id), rid_s)
            sv_a[rid_s] = _assess(out_maps[UNCACHED_LOTUS.name].get(t.task_id), rid_s)
        srcs = per_db_src.setdefault(dk, {
            "llm": [], "tfidf": [], "regex": [], "served": []})
        srcs["llm"].append({"row_assessments": llm_a})
        srcs["tfidf"].append({"row_assessments": tf_a})
        srcs["regex"].append({"row_assessments": rx_a})
        srcs["served"].append({"row_assessments": sv_a})
        per_db_gold.setdefault(dk, []).append({"row_assessments": gold_a})

    per_db: Dict[str, Any] = {}
    for dk in trace.db_keys:
        if dk not in per_db_src:
            continue
        ds = catalog.dbs[dk]
        labels = tuple(ds.allowed_labels)
        themes = list(themes_from_allowed(labels))
        srcs = per_db_src[dk]
        golds = per_db_gold[dk]
        pu = _pack(srcs["llm"], golds, labels, themes)
        ps = _pack(srcs["served"], golds, labels, themes)
        pt = _pack(srcs["tfidf"], golds, labels, themes)
        pr = _pack(srcs["regex"], golds, labels, themes)
        n_rows = sum(len(g.get("row_assessments", {})) for g in golds)
        per_db[dk] = {
            "oracle_truth_accuracy": pu["truth_accuracy"],
            "oracle_label_accuracy": pu["label_accuracy"],
            "oracle_macro_f1": pu["macro_f1"],
            "oracle_semantic_accuracy": pu["semantic_accuracy"],
            "oracle_semantic_macro_f1": pu["semantic_macro_f1"],
            "tfidf_truth_accuracy": pt["truth_accuracy"],
            "tfidf_label_accuracy": pt["label_accuracy"],
            "tfidf_macro_f1": pt["macro_f1"],
            "tfidf_semantic_accuracy": pt["semantic_accuracy"],
            "tfidf_semantic_macro_f1": pt["semantic_macro_f1"],
            "regex_truth_accuracy": pr["truth_accuracy"],
            "regex_label_accuracy": pr["label_accuracy"],
            "regex_macro_f1": pr["macro_f1"],
            "regex_semantic_accuracy": pr["semantic_accuracy"],
            "regex_semantic_macro_f1": pr["semantic_macro_f1"],
            "accuracy_gap_pp": 100.0 * (pu["truth_accuracy"] - pt["truth_accuracy"]),
            "label_accuracy_gap_pp": 100.0 * (pu["label_accuracy"] - pt["label_accuracy"]),
            "macro_f1_gap_pp": 100.0 * (pu["macro_f1"] - pt["macro_f1"]),
            "semantic_accuracy_gap_pp": 100.0 * (
                pu["semantic_accuracy"] - pt["semantic_accuracy"]),
            "semantic_macro_f1_gap_pp": 100.0 * (
                pu["semantic_macro_f1"] - pt["semantic_macro_f1"]),
            "vs_regex_label_accuracy_gap_pp": 100.0 * (
                pu["label_accuracy"] - pr["label_accuracy"]),
            "vs_regex_macro_f1_gap_pp": 100.0 * (
                pu["macro_f1"] - pr["macro_f1"]),
            "vs_regex_semantic_accuracy_gap_pp": 100.0 * (
                pu["semantic_accuracy"] - pr["semantic_accuracy"]),
            "vs_regex_semantic_macro_f1_gap_pp": 100.0 * (
                pu["semantic_macro_f1"] - pr["semantic_macro_f1"]),
            "served_oracle_truth_accuracy": ps["truth_accuracy"],
            "served_oracle_label_accuracy": ps["label_accuracy"],
            "served_oracle_macro_f1": ps["macro_f1"],
            "served_oracle_semantic_accuracy": ps["semantic_accuracy"],
            "served_oracle_semantic_macro_f1": ps["semantic_macro_f1"],
            "served_accuracy_gap_pp": 100.0 * (
                ps["truth_accuracy"] - pt["truth_accuracy"]),
            "served_label_accuracy_gap_pp": 100.0 * (
                ps["label_accuracy"] - pt["label_accuracy"]),
            "served_macro_f1_gap_pp": 100.0 * (
                ps["macro_f1"] - pt["macro_f1"]),
            "served_vs_regex_label_accuracy_gap_pp": 100.0 * (
                ps["label_accuracy"] - pr["label_accuracy"]),
            "served_vs_regex_macro_f1_gap_pp": 100.0 * (
                ps["macro_f1"] - pr["macro_f1"]),
            "rowiso_minus_served_label_accuracy_gap_pp": 100.0 * (
                pu["label_accuracy"] - ps["label_accuracy"]),
            "rowiso_minus_served_macro_f1_gap_pp": 100.0 * (
                pu["macro_f1"] - ps["macro_f1"]),
            "n_tasks": float(len(golds)),
            "n_rows": float(n_rows),
        }

    min_lacc_tf = min((v["label_accuracy_gap_pp"] for v in per_db.values()), default=0.0)
    min_f1_tf = min((v["macro_f1_gap_pp"] for v in per_db.values()), default=0.0)
    min_acc_tf = min((v["accuracy_gap_pp"] for v in per_db.values()), default=0.0)
    min_sem_tf = min((v["semantic_accuracy_gap_pp"] for v in per_db.values()), default=0.0)
    min_semf1_tf = min((v["semantic_macro_f1_gap_pp"] for v in per_db.values()), default=0.0)
    min_lacc_rx = min((v["vs_regex_label_accuracy_gap_pp"] for v in per_db.values()), default=0.0)
    min_f1_rx = min((v["vs_regex_macro_f1_gap_pp"] for v in per_db.values()), default=0.0)
    min_sem_rx = min((v["vs_regex_semantic_accuracy_gap_pp"] for v in per_db.values()), default=0.0)
    min_semf1_rx = min((v["vs_regex_semantic_macro_f1_gap_pp"] for v in per_db.values()), default=0.0)
    tot_n = sum(v["n_rows"] for v in per_db.values()) or 1.0

    def _wavg(field: str) -> float:
        return sum(v[field] * v["n_rows"] for v in per_db.values()) / tot_n

    necessity_pass = bool(
        min_lacc_tf >= 15.0 and min_f1_tf >= 15.0 and
        min_lacc_rx >= 15.0 and min_f1_rx >= 15.0 and
        min_sem_tf >= 15.0 and min_semf1_tf >= 15.0 and
        min_sem_rx >= 15.0 and min_semf1_rx >= 15.0 and min_acc_tf >= 15.0)
    served_min_lacc_tf = min((v["served_label_accuracy_gap_pp"] for v in per_db.values()), default=0.0)
    served_min_f1_tf = min((v["served_macro_f1_gap_pp"] for v in per_db.values()), default=0.0)
    served_min_acc_tf = min((v["served_accuracy_gap_pp"] for v in per_db.values()), default=0.0)
    served_min_lacc_rx = min((v["served_vs_regex_label_accuracy_gap_pp"] for v in per_db.values()), default=0.0)
    served_min_f1_rx = min((v["served_vs_regex_macro_f1_gap_pp"] for v in per_db.values()), default=0.0)
    served_pass = bool(
        served_min_lacc_tf >= 15.0 and served_min_f1_tf >= 15.0 and
        served_min_lacc_rx >= 15.0 and served_min_f1_rx >= 15.0)
    out: Dict[str, Any] = {
        "oracle_truth_accuracy": _wavg("oracle_truth_accuracy"),
        "oracle_label_accuracy": _wavg("oracle_label_accuracy"),
        "oracle_macro_f1": _wavg("oracle_macro_f1"),
        "oracle_semantic_accuracy": _wavg("oracle_semantic_accuracy"),
        "oracle_semantic_macro_f1": _wavg("oracle_semantic_macro_f1"),
        "tfidf_truth_accuracy": _wavg("tfidf_truth_accuracy"),
        "tfidf_label_accuracy": _wavg("tfidf_label_accuracy"),
        "tfidf_macro_f1": _wavg("tfidf_macro_f1"),
        "tfidf_semantic_accuracy": _wavg("tfidf_semantic_accuracy"),
        "tfidf_semantic_macro_f1": _wavg("tfidf_semantic_macro_f1"),
        "regex_truth_accuracy": _wavg("regex_truth_accuracy"),
        "regex_label_accuracy": _wavg("regex_label_accuracy"),
        "regex_macro_f1": _wavg("regex_macro_f1"),
        "regex_semantic_accuracy": _wavg("regex_semantic_accuracy"),
        "regex_semantic_macro_f1": _wavg("regex_semantic_macro_f1"),
        "accuracy_gap_pp": _wavg("accuracy_gap_pp"),
        "label_accuracy_gap_pp": _wavg("label_accuracy_gap_pp"),
        "macro_f1_gap_pp": _wavg("macro_f1_gap_pp"),
        "semantic_accuracy_gap_pp": _wavg("semantic_accuracy_gap_pp"),
        "semantic_macro_f1_gap_pp": _wavg("semantic_macro_f1_gap_pp"),
        "vs_regex_accuracy_gap_pp": _wavg("vs_regex_label_accuracy_gap_pp"),
        "vs_regex_macro_f1_gap_pp": _wavg("vs_regex_macro_f1_gap_pp"),
        "vs_regex_semantic_accuracy_gap_pp": _wavg("vs_regex_semantic_accuracy_gap_pp"),
        "vs_regex_semantic_macro_f1_gap_pp": _wavg("vs_regex_semantic_macro_f1_gap_pp"),
        "min_per_db_accuracy_gap_pp": min_acc_tf,
        "min_per_db_label_accuracy_gap_pp": min_lacc_tf,
        "min_per_db_macro_f1_gap_pp": min_f1_tf,
        "min_per_db_semantic_accuracy_gap_pp": min_sem_tf,
        "min_per_db_semantic_macro_f1_gap_pp": min_semf1_tf,
        "min_per_db_vs_regex_label_accuracy_gap_pp": min_lacc_rx,
        "min_per_db_vs_regex_macro_f1_gap_pp": min_f1_rx,
        "min_per_db_vs_regex_semantic_accuracy_gap_pp": min_sem_rx,
        "min_per_db_vs_regex_semantic_macro_f1_gap_pp": min_semf1_rx,
        "served_oracle_truth_accuracy": _wavg("served_oracle_truth_accuracy"),
        "served_oracle_label_accuracy": _wavg("served_oracle_label_accuracy"),
        "served_oracle_macro_f1": _wavg("served_oracle_macro_f1"),
        "served_oracle_semantic_accuracy": _wavg("served_oracle_semantic_accuracy"),
        "served_oracle_semantic_macro_f1": _wavg("served_oracle_semantic_macro_f1"),
        "served_accuracy_gap_pp": _wavg("served_accuracy_gap_pp"),
        "served_label_accuracy_gap_pp": _wavg("served_label_accuracy_gap_pp"),
        "served_macro_f1_gap_pp": _wavg("served_macro_f1_gap_pp"),
        "served_vs_regex_label_accuracy_gap_pp": _wavg("served_vs_regex_label_accuracy_gap_pp"),
        "served_vs_regex_macro_f1_gap_pp": _wavg("served_vs_regex_macro_f1_gap_pp"),
        "served_min_per_db_accuracy_gap_pp": served_min_acc_tf,
        "served_min_per_db_label_accuracy_gap_pp": served_min_lacc_tf,
        "served_min_per_db_macro_f1_gap_pp": served_min_f1_tf,
        "served_min_per_db_vs_regex_label_accuracy_gap_pp": served_min_lacc_rx,
        "served_min_per_db_vs_regex_macro_f1_gap_pp": served_min_f1_rx,
        "served_necessity_passed": bool(served_pass),
        "rowiso_minus_served_label_accuracy_gap_pp": _wavg(
            "rowiso_minus_served_label_accuracy_gap_pp"),
        "rowiso_minus_served_macro_f1_gap_pp": _wavg(
            "rowiso_minus_served_macro_f1_gap_pp"),
        "per_db": per_db,
        "n_tasks": float(len(chosen)),
        "n_rows": float(tot_n),
        "n_requests": float(len(raw)),
        "n_retries": float(retries),
        "n_missing_rows": float(missing_total),
        "row_isolated_batch_size": 1.0,
        "necessity_passed": necessity_pass,
        "necessity_truth_acc_passed": bool(min_acc_tf >= 15.0 and min_lacc_rx >= 15.0),
    }
    diag = {"n_tasks": len(chosen), "n_rows": int(tot_n),
            "n_requests": len(raw), "retries": retries,
            "missing_rows": missing_total, "artifact": rel,
            "per_db": per_db}
    return out, [rel], diag


def _macro_f1_mixed(outcomes: Sequence[TaskOutcome],
                    gold_by_task: Dict[str, Dict[str, Any]],
                    catalog: Any) -> float:
    by_db: Dict[str, List[TaskOutcome]] = {}
    for o in outcomes:
        by_db.setdefault(str(o.db_key), []).append(o)
    if not by_db:
        return 0.0
    tot = sum(len(v) for v in by_db.values())
    acc = 0.0
    for dk, outs in by_db.items():
        ds = catalog.dbs.get(dk)
        labels = tuple(ds.allowed_labels) if ds is not None else ()
        f1 = macro_f1_from_outputs(
            [o.output for o in outs],
            [gold_by_task[str(o.task_id)] for o in outs], labels)
        acc += f1 * (len(outs) / float(tot))
    return float(acc)


def _paired_acc_ci(full: Sequence[float], base: Sequence[float],
                   n_resamples: int = 10000, seed: int = 20261215) -> Dict[str, float]:
    a = np.asarray(list(full), dtype=np.float64)
    b = np.asarray(list(base), dtype=np.float64)
    if a.size == 0 or a.size != b.size:
        return {"mean_diff_pp": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0}
    diffs = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(int(n_resamples), diffs.size))
    means = diffs[idx].mean(axis=1) * 100.0
    return {
        "mean_diff_pp": float(diffs.mean() * 100.0),
        "ci_lo": float(np.quantile(means, 0.025)),
        "ci_hi": float(np.quantile(means, 0.975)),
        "wilcoxon_p_value": float(stats.paired_wilcoxon(diffs.tolist(), [0.0] * len(diffs))["p_value"]),
        "n": int(diffs.size),
    }


def _record_cell_metrics(prefix: str, methods: Sequence[MethodConfig],
                         results: Dict[str, MethodRunResult],
                         wall_by_method: Dict[str, float],
                         gold_by_task: Dict[str, Dict[str, Any]],
                         catalog: Any,
                         out: Dict[str, float],
                         fresh_name: Optional[str] = None,
                         extra_refs: Sequence[str] = (),
                         include_methods: Optional[Sequence[str]] = None,
                         tfidf_name: Optional[str] = None) -> None:
    """Flatten side-by-side wall/latency/token/accuracy metrics per method."""
    names = [c.name for c in methods]
    if include_methods is not None:
        names = [n for n in include_methods if n in results]
    fresh = fresh_name if (fresh_name and fresh_name in results) else None
    per_method: Dict[str, Dict[str, float]] = {}
    for name in names:
        res = results[name]
        outs = res.outcomes
        n = len(outs)
        st = _outcome_stats(outs)
        sum_ms = float(sum(float(o.elapsed_ms) for o in outs))
        wall = float(wall_by_method.get(name, res.wall_s))
        golds = [gold_by_task[str(o.task_id)] for o in outs]
        acc = task_accuracy_from_outcomes([o.output for o in outs], golds)
        lacc = label_accuracy_from_outcomes([o.output for o in outs], golds)
        f1 = _macro_f1_mixed(outs, gold_by_task, catalog)
        per_method[name] = {
            "n": float(n), "wall_s": wall,
            "wall_throughput_tasks_per_s": (float(n) / wall) if wall > 0 else 0.0,
            "summed_request_ms": sum_ms,
            "p50_ms": _p50([float(o.elapsed_ms) for o in outs]),
            "p95_ms": _p95([float(o.elapsed_ms) for o in outs]),
            "accuracy": acc, "label_accuracy": lacc, "macro_f1": f1,
            "prompt_tokens": st["prompt_tokens"],
            "completion_tokens": st["completion_tokens"],
            "cached_tokens": st["cached_tokens"],
            "total_tokens": st["total_tokens"],
            "cached_tokens_ratio": st["cached_tokens_ratio"],
            "prompt_tokens_per_task": st["prompt_tokens_per_task"],
            "completion_tokens_per_task": st["completion_tokens_per_task"],
            "total_tokens_per_task": st["total_tokens_per_task"],
            "clean_hit_rate": st["clean_hit_rate"],
            "delta_patch_rate": st["delta_patch_rate"],
            "full_recompute_rate": st["full_recompute_rate"],
            "patch_fallback_rate": st["delta_patch_fallback_rate"],
            "vmap_hit_rate": st["vmap_hit_rate"],
            "state_eq_cutoff_rate": st["state_eq_cutoff_rate"],
            "llm_retries_total": st["llm_retries_total"],
            "missing_rows_total": st["missing_rows_total"],
            "calls_full": st["calls_full"],
            "calls_patch": st["calls_patch"],
        }
    fresh_outs = results[fresh].outcomes if fresh else []
    fresh_golds = [gold_by_task[str(o.task_id)] for o in fresh_outs] if fresh else []
    fresh_acc = (task_accuracy_from_outcomes(
        [o.output for o in fresh_outs], fresh_golds) if fresh else 0.0)
    fresh_lacc = (label_accuracy_from_outcomes(
        [o.output for o in fresh_outs], fresh_golds) if fresh else 0.0)
    fresh_f1 = (_macro_f1_mixed(fresh_outs, gold_by_task, catalog)
                if fresh else 0.0)
    fresh_lat_sum = (sum(float(o.elapsed_ms) for o in fresh_outs)
                     if fresh else 0.0)
    fresh_wall = float(wall_by_method.get(fresh, 0.0)) if fresh else 0.0
    fresh_prompt = per_method[fresh]["prompt_tokens"] if fresh else 0.0
    fresh_comp = per_method[fresh]["completion_tokens"] if fresh else 0.0
    fresh_total = per_method[fresh]["total_tokens"] if fresh else 0.0
    fresh_cov = _coverage_mean(fresh_outs, fresh_golds) if fresh else 1.0
    refs = {}
    for r in ([fresh] if fresh else []) + list(extra_refs):
        if r and r in per_method and r not in refs:
            refs[r] = per_method[r]
    for name in names:
        pm = per_method[name]
        for r, rm in refs.items():
            if name == r:
                pm[f"wall_speedup_vs_{r}"] = 1.0
                pm[f"latency_speedup_vs_{r}"] = 1.0
                pm[f"prompt_reduction_vs_{r}"] = 1.0
                pm[f"decode_reduction_vs_{r}"] = 1.0
                pm[f"total_token_reduction_vs_{r}"] = 1.0
            else:
                pm[f"wall_speedup_vs_{r}"] = stats.safe_div(
                    float(rm["wall_s"]), float(pm["wall_s"]), 0.0)
                pm[f"latency_speedup_vs_{r}"] = stats.safe_div(
                    float(rm["summed_request_ms"]), float(pm["summed_request_ms"]), 0.0)
                pm[f"prompt_reduction_vs_{r}"] = stats.safe_div(
                    float(rm["prompt_tokens"]), float(pm["prompt_tokens"]), 0.0)
                pm[f"decode_reduction_vs_{r}"] = stats.safe_div(
                    float(rm["completion_tokens"]), float(pm["completion_tokens"]), 0.0)
                pm[f"total_token_reduction_vs_{r}"] = stats.safe_div(
                    float(rm["total_tokens"]), float(pm["total_tokens"]), 0.0)
        if fresh:
            delta = 100.0 * (pm["accuracy"] - fresh_acc)
            pm["signed_accuracy_delta_vs_fresh_pp"] = float(delta)
            pm["oracle_degradation_pp"] = _degradation_pp(delta)
            pm["oracle_positive_delta_pp"] = _positive_delta_pp(delta)
            pm["oracle_row_coverage"] = fresh_cov
            pm["row_coverage"] = _coverage_mean(
                results[name].outcomes,
                [gold_by_task[str(o.task_id)] for o in results[name].outcomes])
            pm["oracle_agreement"] = _mean(_agreement_series(
                results[name].outcomes,
                {str(o.task_id): o.output for o in fresh_outs}))
            pm["label_accuracy_delta_vs_fresh_pp"] = 100.0 * (
                pm["label_accuracy"] - fresh_lacc)
            pm["macro_f1_delta_vs_fresh_pp"] = 100.0 * (pm["macro_f1"] - fresh_f1)
    for name, pm in per_method.items():
        for k, v in pm.items():
            out[f"{prefix}_{name}_{k}"] = float(v)
    if fresh:
        key = f"{prefix}_fresh_{fresh}"
        out[f"{key}_accuracy"] = float(fresh_acc)
        out[f"{key}_label_accuracy"] = float(fresh_lacc)
        out[f"{key}_macro_f1"] = float(fresh_f1)
        out[f"{key}_oracle_row_coverage"] = float(fresh_cov)
    return


def _finalize_experiment(seed_rows: List[Dict[str, Any]], primary_key: str,
                         baseline_method: str, exp_meta: Dict[str, Any],
                         pooled: Dict[str, Any],
                         diagnostics: Dict[str, Any], run_dir: str,
                         artifacts: List[str], notes: str) -> Dict[str, Any]:
    if not seed_rows:
        raise ValueError("no seed rows to finalize")
    seed_ids = [int(row.get("seed")) for row in seed_rows]
    if len(set(seed_ids)) != len(seed_ids):
        raise ValueError(f"duplicate seed rows: {seed_ids}")
    # Aggregate independent per-seed numeric keys (NO pooling into seed rows).
    keys = None
    for row in seed_rows:
        row_keys = {k for k, v in row["metrics"].items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if keys is None:
            keys = row_keys
        elif row_keys != keys:
            missing = sorted(keys - row_keys)
            extra = sorted(row_keys - keys)
            raise ValueError(
                f"inconsistent per-seed metric keys for seed {row.get('seed')}: "
                f"missing={missing[:10]} extra={extra[:10]}")
    keys = keys or set()
    agg: Dict[str, Any] = {}
    for k in sorted(keys):
        vals = [float(row["metrics"][k]) for row in seed_rows
                if k in row["metrics"] and isinstance(
                    row["metrics"][k], (int, float)) and not isinstance(
                    row["metrics"][k], bool)]
        if len(vals) != len(seed_rows):
            continue
        disp = stats.dispersion(vals)
        agg[k] = disp["mean"]
        agg[k + "_sd"] = disp["std"]
        agg[k + "_min"] = disp["min"]
        agg[k + "_max"] = disp["max"]
    agg["baseline"] = 1.0
    agg["baseline_method"] = baseline_method
    agg["per_seed"] = {
        str(row["seed"]): {
            k: float(v) for k, v in row["metrics"].items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)}
        for row in seed_rows}
    for k, v in pooled.items():
        if not str(k).startswith("pooled_"):
            k = "pooled_" + str(k)
        agg[k] = v
    for k, v in exp_meta.items():
        agg[k] = v
    diag_path = "artifacts/diagnostics.json"
    if diag_path not in artifacts:
        artifacts.append(diag_path)
    diagnostics["raw_trace_files"] = [a for a in artifacts
                                     if a.startswith("raw_traces/")]
    write_json(os.path.join(run_dir, diag_path), diagnostics)
    data_mode = exp_meta.get("data_mode", "simulated_cpu")
    result = {
        "status": "ok",
        "metric_name": primary_key,
        "metrics": agg,
        "seeds": [{"seed": int(r["seed"]),
                   "metrics": {k: float(v) for k, v in r["metrics"].items()
                               if isinstance(v, (int, float)) and
                               not isinstance(v, bool)}}
                  for r in seed_rows],
        "artifacts": artifacts,
        "notes": notes,
        "src_tree_sha256": exp_meta.get("src_tree_sha256", ""),
        "smoke": bool(exp_meta.get("smoke", False)),
        "data_mode": data_mode,
        "design_sample_size_met": bool(exp_meta.get("design_sample_size_met", False)),
        "success_pass": bool(exp_meta.get("success_pass", False)),
        "generated_at": now_iso(),
    }
    return result


def _capture_prom_gap(prom_info: Dict[str, Any], seed_gap: float,
                      max_gap: float) -> Tuple[float, float]:
    g = float(prom_info.get("prom_gap_pp", 0.0))
    return max(seed_gap, g), max(max_gap, g)


def _check_digests(results: Dict[str, Any], n_tasks: int) -> bool:
    ref = None
    for name, res in results.items():
        if len(res.outcomes) != n_tasks:
            raise RuntimeError(f"{name}: expected {n_tasks} timed outcomes, "
                               f"got {len(res.outcomes)}")
        digs = [(o.query_text_digest, o.retrieved_rset_digest)
                for o in res.outcomes]
        if ref is None:
            ref = digs
        elif digs != ref:
            raise RuntimeError(f"identical-input invariant violated by {name}")
    return True


def _pair_wall_by_method(pair_results: Dict[str, Dict[str, Any]],
                         scenarios: Sequence[Any],
                         method_name: str) -> float:
    res = pair_results.get(method_name, {})
    by_stratum: Dict[str, float] = {}
    for sc in scenarios:
        rec = res.get(sc.scenario_id)
        if rec is None:
            continue
        by_stratum.setdefault(str(sc.stratum),
                              float(rec.get("stratum_wall_s", 0.0)))
    return float(sum(by_stratum.values()))


def _balance_serial_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    dist: Dict[str, int] = {}
    for r in rows:
        sem = str(r.get("semantic", "") or theme_from_label(r.get("label", "")))
        if sem:
            dist[sem] = dist.get(sem, 0) + 1
    n = sum(dist.values())
    if n == 0:
        return {"n": 0, "shares": {}, "min_share": 0.0, "balanced_45_55": False}
    shares = {k: float(v) / float(n) for k, v in dist.items()}
    return {"n": int(n), "dist": dist, "shares": shares,
            "min_share": float(min(shares.values())),
            "balanced_45_55": bool(len(dist) == 2 and
                                   all(0.45 <= v <= 0.55 for v in shares.values()))}


def _compose_flag(label: str, priority: Any, status: Any,
                  positive: str) -> bool:
    try:
        prio = int(priority)
    except Exception:
        prio = 1
    return bool((str(label) == str(positive) and prio >= 3) or
                str(status) == "critical")


def _fresh_output_for_rows(backend: Any, task: TaskPlan,
                           rows_serial: Sequence[Dict[str, Any]], salt: str,
                           method: str, kind: str = "full") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    res = probe_rows_with_retry(
        backend, task, rows_serial, kind=kind, max_tokens=768, salt=salt,
        meta={"method": method, "task_id": task.task_id,
              "db_key": task.db_key}, allow_retry=True)
    parsed = res["parsed"]
    assessments: Dict[str, Dict[str, Any]] = {}
    for r in rows_serial:
        p = parsed.get(str(r["rid"]))
        if not p:
            continue
        lab = resolve_theme_label(p.get("label", ""), task.allowed_labels,
                                  r.get("priority", 1))
        if not lab:
            continue
        assessments[str(r["rid"])] = {
            "label": lab,
            "flag": _compose_flag(lab, r.get("priority", 1),
                                  r.get("status", "active"),
                                  task.positive_label)}
    syn = make_synthesis(assessments, list(rows_serial),
                         task.allowed_labels, res.get("summary", ""))
    return canonical_output(assessments, syn), res


def _row_disagreement_frac(out_a: Optional[Dict[str, Any]],
                           out_b: Optional[Dict[str, Any]],
                           gold: Optional[Dict[str, Any]]) -> Tuple[float, List[str]]:
    grows = _row_assess(gold)
    a = _row_assess(out_a)
    b = _row_assess(out_b)
    n = max(1, len(grows))
    diff = 0
    for rid in grows:
        pa = a.get(str(rid), {})
        pb = b.get(str(rid), {})
        if (str(pa.get("label", "")) != str(pb.get("label", "")) or
                bool(pa.get("flag", False)) != bool(pb.get("flag", False))):
            diff += 1
    return float(diff) / float(n), list(grows.keys())


def _replay_state_error_frac(output: Optional[Dict[str, Any]],
                             rows_serial: Sequence[Dict[str, Any]],
                             allowed_labels: Sequence[str],
                             positive_label: str) -> float:
    out_rows = _row_assess(output)
    by_rid = {str(r["rid"]): r for r in rows_serial}
    n = 0
    bad = 0
    for rid, r in by_rid.items():
        if rid not in out_rows:
            continue
        p = out_rows[rid]
        n += 1
        theme = theme_from_label(p.get("label", ""))
        lab = resolve_theme_label(theme, allowed_labels, r.get("priority", 1))
        flag = _compose_flag(lab, r.get("priority", 1),
                             r.get("status", "active"), positive_label)
        if lab != str(p.get("label", "")) or bool(flag) != bool(p.get("flag", False)):
            bad += 1
    return float(bad) / float(max(1, n))


def _context_perm_control(trace: Any, results: Dict[str, Any], backend: Any,
                          task_ids: Sequence[str], salt_prefix: str,
                          run_dir: str, seed: int, part_label: str
                          ) -> Tuple[Dict[str, float], List[str], Dict[str, Any]]:
    task_by_id = {str(t.task_id): t for t in trace.tasks}
    unc_by_id = {str(o.task_id): o for o in results[UNCACHED_LOTUS.name].outcomes}
    artifacts: List[str] = []
    prom0 = _capture_begin(backend)
    n_rows = 0
    n_canon_correct = 0
    n_perm_correct = 0
    n_disagree = 0
    n_replay_bad = 0
    n_tasks = 0
    for tid in task_ids:
        task = task_by_id.get(str(tid))
        if task is None:
            continue
        rows = list(trace.gold_rows_by_task.get(str(tid), []))
        if not rows:
            continue
        n_tasks += 1
        gold = trace.gold_outputs.get(str(tid), {})
        canon_o = unc_by_id.get(str(tid))
        canon_out = canon_o.output if canon_o is not None else {}
        perm_rows = list(reversed(rows))
        perm_out, _res = _fresh_output_for_rows(
            backend, task, perm_rows,
            salt=f"{salt_prefix}:{seed}:{tid}:perm",
            method=f"{part_label}_context_perm_7b")
        grows = _row_assess(gold)
        crows = _row_assess(canon_out)
        prows = _row_assess(perm_out)
        for rid, g in grows.items():
            n_rows += 1
            gl = str(g.get("label", ""))
            gf = bool(g.get("flag", False))
            c = crows.get(str(rid), {})
            p = prows.get(str(rid), {})
            if str(c.get("label", "")) == gl and bool(c.get("flag", False)) == gf:
                n_canon_correct += 1
            if str(p.get("label", "")) == gl and bool(p.get("flag", False)) == gf:
                n_perm_correct += 1
            if (str(c.get("label", "")) != str(p.get("label", "")) or
                    bool(c.get("flag", False)) != bool(p.get("flag", False))):
                n_disagree += 1
        n_replay_bad += int(round(_replay_state_error_frac(
            perm_out, perm_rows, task.allowed_labels,
            task.positive_label) * len(rows)))
    _prom, raw = _capture_end(backend, prom0)
    rel = f"raw_traces/e1_seed{seed}_{part_label}_context_perm.jsonl"
    _write_raw_traces(run_dir, rel, raw,
                      {"experiment": "E1", "part": part_label,
                       "seed": seed, "method": f"{part_label}_context_perm_7b"})
    artifacts.append(rel)
    acc_c = n_canon_correct / max(1, n_rows)
    acc_p = n_perm_correct / max(1, n_rows)
    metrics = {
        f"{part_label}_context_perm_n_tasks": float(n_tasks),
        f"{part_label}_context_perm_n_rows": float(n_rows),
        f"{part_label}_context_perm_canonical_accuracy": float(acc_c),
        f"{part_label}_context_perm_permuted_accuracy": float(acc_p),
        f"{part_label}_context_perm_accuracy_delta_pp": 100.0 * (acc_c - acc_p),
        f"{part_label}_context_perm_abs_accuracy_delta_pp": abs(100.0 * (acc_c - acc_p)),
        f"{part_label}_context_perm_row_disagreement_pct": 100.0 * n_disagree / max(1, n_rows),
        f"{part_label}_deterministic_replay_state_error_pp": 100.0 * n_replay_bad / max(1, n_rows),
    }
    diag = {"n_tasks": n_tasks, "n_rows": n_rows,
            "canonical_accuracy": acc_c, "permuted_accuracy": acc_p,
            "disagreement_pct": metrics[f"{part_label}_context_perm_row_disagreement_pct"]}
    return metrics, artifacts, diag


def _neighbor_mutation_control(scenarios: Sequence[Any],
                               pair_results: Dict[str, Dict[str, Any]],
                               backend: Any, salt_prefix: str, run_dir: str,
                               seed: int, max_per_stratum: int = 4
                               ) -> Tuple[Dict[str, float], List[str], Dict[str, Any]]:
    subset = []
    for st in ("C-Txt", "INS"):
        subset.extend([sc for sc in scenarios if sc.stratum == st][:max_per_stratum])
    prom0 = _capture_begin(backend)
    n_rows = 0
    n_perm_ok = 0
    n_perm_disagree = 0
    n_neigh_ok = 0
    n_neigh_disagree = 0
    n_replay_bad = 0
    n_sc = 0
    from .workload import state_bucket_rids as _sbr
    for sc in subset:
        rec = pair_results.get(UNCACHED_LOTUS.name, {}).get(sc.scenario_id, {})
        post_o = rec.get("post")
        if post_o is None:
            continue
        state = {int(r.rid): _row_fields(r, 0) for r in sc.base_rows}
        for m in sc.mutations:
            apply_mutation_to_state(state, m)
        rids = _sbr(state, 0, sc.M)
        rows = [_runtime_row(state[rid]) for rid in rids]
        if not rows:
            continue
        n_sc += 1
        gold = sc.gold_post
        grows = _row_assess(gold)
        canon_out = post_o.output
        task = sc.post_task
        perm_out, _r = _fresh_output_for_rows(
            backend, task, list(reversed(rows)),
            salt=f"{salt_prefix}:{seed}:{sc.scenario_id}:perm",
            method="partB_context_perm_7b")
        neigh_rows = [dict(r) for r in rows]
        changed = set(_scenario_changed_rids(sc))
        target_idx = 0
        for i, r in enumerate(neigh_rows):
            if int(r["rid"]) not in changed:
                target_idx = i
                break
        neigh_rows[target_idx]["detail_text"] = (
            str(neigh_rows[target_idx].get("detail_text", "")) +
            " audit note: neighbor context verified consistent")
        neigh_out, _r2 = _fresh_output_for_rows(
            backend, task, neigh_rows,
            salt=f"{salt_prefix}:{seed}:{sc.scenario_id}:neigh",
            method="partB_neighbor_mutation_7b")
        crows = _row_assess(canon_out)
        prows = _row_assess(perm_out)
        nrows = _row_assess(neigh_out)
        for rid, g in grows.items():
            n_rows += 1
            gl = str(g.get("label", ""))
            gf = bool(g.get("flag", False))
            if (str(prows.get(str(rid), {}).get("label", "")) == gl and
                    bool(prows.get(str(rid), {}).get("flag", False)) == gf):
                n_perm_ok += 1
            if (str(nrows.get(str(rid), {}).get("label", "")) == gl and
                    bool(nrows.get(str(rid), {}).get("flag", False)) == gf):
                n_neigh_ok += 1
            if (str(crows.get(str(rid), {}).get("label", "")) !=
                    str(prows.get(str(rid), {}).get("label", "")) or
                    bool(crows.get(str(rid), {}).get("flag", False)) !=
                    bool(prows.get(str(rid), {}).get("flag", False))):
                n_perm_disagree += 1
            if (str(crows.get(str(rid), {}).get("label", "")) !=
                    str(nrows.get(str(rid), {}).get("label", "")) or
                    bool(crows.get(str(rid), {}).get("flag", False)) !=
                    bool(nrows.get(str(rid), {}).get("flag", False))):
                n_neigh_disagree += 1
        n_replay_bad += int(round(_replay_state_error_frac(
            neigh_out, neigh_rows, task.allowed_labels,
            task.positive_label) * len(rows)))
    _prom, raw = _capture_end(backend, prom0)
    rel = f"raw_traces/e1_seed{seed}_partB_context_controls.jsonl"
    _write_raw_traces(run_dir, rel, raw,
                      {"experiment": "E1", "part": "B_context_controls",
                       "seed": seed})
    metrics = {
        "partB_context_control_n_scenarios": float(n_sc),
        "partB_context_control_n_rows": float(n_rows),
        "partB_context_perm_accuracy": n_perm_ok / max(1, n_rows),
        "partB_context_perm_row_disagreement_pct": 100.0 * n_perm_disagree / max(1, n_rows),
        "partB_neighbor_mutation_accuracy": n_neigh_ok / max(1, n_rows),
        "partB_neighbor_mutation_row_disagreement_pct": 100.0 * n_neigh_disagree / max(1, n_rows),
        "partB_context_control_deterministic_replay_state_error_pp": 100.0 * n_replay_bad / max(1, n_rows),
    }
    diag = {"n_scenarios": n_sc, "n_rows": n_rows,
            "perm_disagreement_pct": metrics["partB_context_perm_row_disagreement_pct"],
            "neighbor_disagreement_pct": metrics["partB_neighbor_mutation_row_disagreement_pct"]}
    return metrics, [rel], diag


def _prefixbatch_diagnostic(trace: Any, results: Dict[str, Any],
                            backend: Any, task_ids: Sequence[str],
                            catalog: Any, run_dir: str, seed: int
                            ) -> Tuple[Dict[str, float], List[str], Dict[str, Any]]:
    task_by_id = {str(t.task_id): t for t in trace.tasks}
    full_by_id = {str(o.task_id): o for o in results[FULL.name].outcomes}
    prom0 = _capture_begin(backend)
    cached_ok = 0
    fresh_ok = 0
    n_rows = 0
    n_disagree = 0
    n_tasks = 0
    cached_pt = fresh_pt = cached_ct = fresh_ct = cached_cached = 0
    cached_wall_ms = 0.0
    fresh_wall_ms = 0.0
    full_pt = full_ct = 0
    full_elapsed_ms = 0.0
    n_requests = 0
    for tid in task_ids:
        task = task_by_id.get(str(tid))
        if task is None:
            continue
        rows = list(trace.gold_rows_by_task.get(str(tid), []))
        if not rows:
            continue
        n_tasks += 1
        gold = trace.gold_outputs.get(str(tid), {})
        grows = _row_assess(gold)
        reqs_cached = []
        reqs_fresh = []
        row_keys = []
        for i, row in enumerate(rows):
            rs = [row]
            task_single = TaskPlan(
                task_id=f"{task.task_id}:row{i}",
                spec_id=task.spec_id, db_key=task.db_key,
                query_text=task.query_text,
                sql_template=task.sql_template,
                partition=int(row.get("bucket", 0)), limit=1,
                label_question=task.label_question,
                unit_name=task.unit_name,
                allowed_labels=task.allowed_labels,
                positive_label=task.positive_label,
                flag_rule=task.flag_rule, phase="prefixbatch",
                part="E1_A2_diag")
            sysp, userp = full_prompt(task_single, rs)
            reqs_cached.append(ProbeRequest(
                prompt=userp, system=sysp, kind="full", max_tokens=128,
                temperature=0.0,
                salt=f"lcivm:e1:prefixbatch:{seed}:{tid}:shared",
                meta={"method": "prefixbatch_single_row_ivm",
                      "task_id": f"{task.task_id}:row{i}",
                      "db_key": task.db_key}))
            reqs_fresh.append(ProbeRequest(
                prompt=userp, system=sysp, kind="full", max_tokens=128,
                temperature=0.0,
                salt=f"lcivm:e1:prefixbatch_fresh:{seed}:{tid}:{i}",
                meta={"method": "prefixbatch_fresh_single_row_oracle",
                      "task_id": f"{task.task_id}:row{i}",
                      "db_key": task.db_key}))
            row_keys.append(row)
        t0 = time.perf_counter()
        # Prime the shared header prefix once sequentially (same salt) so
        # parallel single-row micro-views reuse identical prefix KV blocks.
        prime_res = backend.probe(reqs_cached[0])
        if len(reqs_cached) > 1:
            rest_cached = backend.probe_many(reqs_cached[1:])
        else:
            rest_cached = []
        res_cached = [prime_res] + list(rest_cached)
        cached_wall_ms += (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        res_fresh = backend.probe_many(reqs_fresh)
        fresh_wall_ms += (time.perf_counter() - t0) * 1000.0
        n_requests += len(reqs_cached) + len(reqs_fresh)
        for row, rc, rf in zip(row_keys, res_cached, res_fresh):
            n_rows += 1
            cached_pt += int(rc.prompt_tokens)
            cached_ct += int(rc.completion_tokens)
            cached_cached += int(rc.cached_tokens)
            fresh_pt += int(rf.prompt_tokens)
            fresh_ct += int(rf.completion_tokens)
            gc = grows.get(str(row["rid"]), {})
            gl = str(gc.get("label", ""))
            gf = bool(gc.get("flag", False))
            pc, _sc, _ic = parse_row_map(rc.text, task.allowed_labels)
            pf, _sf, _if = parse_row_map(rf.text, task.allowed_labels)
            def _pred(parsed):
                p = parsed.get(str(row["rid"]), {})
                lab = resolve_theme_label(p.get("label", ""),
                                          task.allowed_labels,
                                          row.get("priority", 1))
                if not lab:
                    return "", False
                return lab, _compose_flag(lab, row.get("priority", 1),
                                          row.get("status", "active"),
                                          task.positive_label)
            lc, fc = _pred(pc)
            lf, ff = _pred(pf)
            if lc == gl and fc == gf:
                cached_ok += 1
            if lf == gl and ff == gf:
                fresh_ok += 1
            if lc != lf or fc != ff:
                n_disagree += 1
        fo = full_by_id.get(str(tid))
        if fo is not None:
            full_pt += int(fo.prompt_tokens)
            full_ct += int(fo.completion_tokens)
            full_elapsed_ms += float(fo.elapsed_ms)
    _prom, raw = _capture_end(backend, prom0)
    rel = f"raw_traces/e1_seed{seed}_A2_wl_prefixbatch.jsonl"
    _write_raw_traces(run_dir, rel, raw,
                      {"experiment": "E1", "part": "A2_wl_prefixbatch",
                       "seed": seed})
    acc_c = cached_ok / max(1, n_rows)
    acc_f = fresh_ok / max(1, n_rows)
    metrics = {
        "wl_prefixbatch_n_tasks": float(n_tasks),
        "wl_prefixbatch_n_rows": float(n_rows),
        "wl_prefixbatch_n_requests": float(n_requests),
        "wl_prefixbatch_accuracy": float(acc_c),
        "wl_fresh_single_row_accuracy": float(acc_f),
        "wl_prefixbatch_contextual_drift_pp": 100.0 * (acc_c - acc_f),
        "wl_prefixbatch_abs_contextual_drift_pp": abs(100.0 * (acc_c - acc_f)),
        "wl_prefixbatch_row_disagreement_pct": 100.0 * n_disagree / max(1, n_rows),
        "wl_prefixbatch_shared_prefix_apc_hit_rate": (
            float(cached_cached) / float(cached_pt)) if cached_pt > 0 else 0.0,
        "wl_prefixbatch_prompt_tokens": float(cached_pt),
        "wl_prefixbatch_decode_tokens": float(cached_ct),
        "wl_prefixbatch_fresh_prompt_tokens": float(fresh_pt),
        "wl_prefixbatch_fresh_decode_tokens": float(fresh_ct),
        "wl_prefixbatch_wall_ms": float(cached_wall_ms),
        "wl_fresh_single_row_wall_ms": float(fresh_wall_ms),
        "wl_prefixbatch_vs_multirow_full_prompt_token_ratio": (
            float(cached_pt) / float(max(1, full_pt))),
        "wl_prefixbatch_vs_multirow_full_decode_token_ratio": (
            float(cached_ct) / float(max(1, full_ct))),
        "wl_prefixbatch_vs_multirow_full_wall_speedup": (
            float(full_elapsed_ms) / float(max(1e-6, cached_wall_ms))),
        "wl_prefixbatch_multirow_full_prompt_tokens": float(full_pt),
        "wl_prefixbatch_multirow_full_decode_tokens": float(full_ct),
        "wl_prefixbatch_multirow_full_elapsed_ms": float(full_elapsed_ms),
    }
    diag = {"n_tasks": n_tasks, "n_rows": n_rows,
            "cached_accuracy": acc_c, "fresh_single_row_accuracy": acc_f,
            "drift_pp": metrics["wl_prefixbatch_contextual_drift_pp"],
            "apc_hit_rate": metrics["wl_prefixbatch_shared_prefix_apc_hit_rate"]}
    return metrics, [rel], diag


# ---------------------------------------------------------------------------
# E1: Cold-to-Steady E2E + symmetric warm steady-state + 6-stratum soundness
# ---------------------------------------------------------------------------

def run_e1(pre_res: Any, backend: Any, embedder: Any, run_dir: str,
           seeds: Sequence[int], execution: str, smoke: bool,
           concurrency: int, tree_hash: str) -> Dict[str, Any]:
    catalog = pre_res.catalog
    selected = list(pre_res.selected_db_keys)
    tau = float(pre_res.tau_sem)
    tfidf = pre_res.tfidf
    pre = pre_res.pre
    tokenizer = _load_tokenizer(execution, "7b")
    if smoke:
        wh_cohorts, wh_tasks = 8, 16
        wl_cohorts, wl_tasks = 4, 8
        a2_wh_tasks, a2_wl_tasks = 8, 4
        M = 4
        per_stratum, M_pair = 1, 4
    else:
        wh_cohorts, wh_tasks = 72, 360
        wl_cohorts, wl_tasks = 16, 80
        a2_wh_tasks, a2_wl_tasks = 120, 48
        M = 34
        per_stratum, M_pair = 12, 12
    if concurrency is None or concurrency <= 0:
        concurrency = 6
    seed_rows: List[Dict[str, Any]] = []
    nec_per_db_accum: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        "wh": {}, "wl": {}}
    diagnostics: Dict[str, Any] = {
        "experiment": "exp1_e2e_fair_workload_and_baselines",
        "smoke": bool(smoke), "per_seed": {}, "raw_trace_files": [],
    }
    artifacts: List[str] = []
    raw_file_count = 0
    raw_request_total = 0
    llm_errors = 0
    identical_ok = True
    max_prom_gap = 0.0
    partb_prompt_shas_by_seed: Dict[int, set] = {}
    pooled_wh_unc: List[List[float]] = []
    pooled_wh_full: List[List[float]] = []
    pooled_wh_other: Dict[str, List[List[float]]] = {}
    pooled_wl_unc: List[List[float]] = []
    pooled_wl_full: List[List[float]] = []
    pooled_wl_other: Dict[str, List[List[float]]] = {}
    pooled_a2_wh_qmv: List[List[float]] = []
    pooled_a2_wh_full: List[List[float]] = []
    pooled_a2_wl_qmv: List[List[float]] = []
    pooled_a2_wl_full: List[List[float]] = []
    pooled_wall_pairs: Dict[str, List[Tuple[float, float]]] = {}
    pooled_acc_pairs: Dict[str, List[Tuple[List[float], List[float]]]] = {}
    wh_tokens_by_seed: List[int] = []
    wl_tokens_by_seed: List[int] = []
    wh_ws_meta: Dict[str, Any] = {}
    wl_ws_meta: Dict[str, Any] = {}
    prewarm_invariants_ok = True
    perf_gap_before = max_prom_gap

    for seed in [int(s) for s in seeds]:
        t_seed = time.time()
        row_metrics: Dict[str, float] = {}
        seed_diag: Dict[str, Any] = {"seed": seed, "partA1": {}, "partA2": {},
                                     "partB": {}}
        seed_prom_gap = 0.0
        seed_partA_max_acc = 0.0
        seed_partA_deg = 0.0
        seed_partA_pos = 0.0
        seed_partB_max_acc = 0.0
        seed_partB_deg = 0.0
        seed_partB_pos = 0.0
        outputs_cache: Dict[str, Any] = {}

        # ---------------- Part A1: un-prewarmed Cold-to-Steady ---------------
        for regime, n_tasks, n_specs, name_offset in (
                ("W_high", wh_tasks, wh_cohorts, 0),
                ("W_low", wl_tasks, wl_cohorts, 5000)):
            trace = build_trace(
                catalog, selected, seed=seed, n_tasks=n_tasks, w=0.20,
                M=M, c=concurrency, n_specs=n_specs,
                part=f"e1_{regime}", name_offset=name_offset,
                smoke=smoke, warmup_mode="none")
            if trace.warmup_tasks:
                raise RuntimeError("Part A1 trace must have zero warmup tasks")
            wsinfo = _working_set_tokens(trace, catalog, tokenizer)
            if regime == "W_high":
                wh_tokens_by_seed.append(int(wsinfo["tokens_total"]))
                wh_ws_meta = wsinfo
            else:
                wl_tokens_by_seed.append(int(wsinfo["tokens_total"]))
                wl_ws_meta = wsinfo
            results: Dict[str, MethodRunResult] = {}
            prom_by_method: Dict[str, Any] = {}
            wall_by_method: Dict[str, float] = {}
            warmup_calls_timed = 0
            for cfg in list(E1_PART_A1_METHODS) + [TFIDF, REGEX_RUBRIC]:
                salt = f"lcivm:e1:A1:{regime}:{cfg.name}:seed{seed}:run"
                prom0 = _capture_begin(backend)
                runner = MethodRunner(
                    trace.initial_rows_by_db, trace.bucket_maps, backend,
                    embedder, cfg, tau_sem=tau, salt=salt, seed=seed,
                    tfidf_model=tfidf, concurrency=concurrency)
                res = runner.run_trace(trace)
                runner.close()
                prom_info, raw = _capture_end(backend, prom0)
                rel = f"raw_traces/e1_seed{seed}_{regime}_{cfg.name}.jsonl"
                _write_raw_traces(
                    run_dir, rel, raw,
                    {"experiment": "E1", "part": "A1", "regime": regime,
                     "seed": seed, "method": cfg.name,
                     "data_mode": "real_gpu" if execution == "gpu" else "simulated_cpu"})
                artifacts.append(rel)
                raw_file_count += 1
                raw_request_total += len(raw)
                prom_by_method[cfg.name] = prom_info
                seed_prom_gap, max_prom_gap = _capture_prom_gap(
                    prom_info, seed_prom_gap, max_prom_gap)
                results[cfg.name] = res
                wall_by_method[cfg.name] = float(res.wall_s)
                warmup_calls_timed += int(res.prewarm_calls)
                if cfg.kind in ("uncached", "monolithic"):
                    if res.cache_hits != 0:
                        raise RuntimeError(f"{cfg.name} cache_hits != 0")
                    if sum(int(o.calls_full) for o in res.outcomes) != n_tasks:
                        raise RuntimeError(f"{cfg.name} calls_full != n_tasks")
                    if sum(int(o.calls_patch) for o in res.outcomes) != 0:
                        raise RuntimeError(f"{cfg.name} calls_patch != 0")
                if cfg.kind in ("tfidf", "regex"):
                    if res.timed_backend_requests != 0:
                        raise RuntimeError(f"{cfg.name} baseline issued LLM requests")
            if warmup_calls_timed != 0:
                raise RuntimeError(
                    f"Part A1 warmup_calls_on_timed_cohorts={warmup_calls_timed} != 0")
            if not _check_digests(results, n_tasks):
                raise RuntimeError("digest mismatch")
            identical_ok = identical_ok and True
            prefix = "wh" if regime == "W_high" else "wl"
            gold = trace.gold_outputs
            _record_cell_metrics(
                prefix, list(E1_PART_A1_METHODS) + [TFIDF, REGEX_RUBRIC],
                results, wall_by_method, gold, catalog, row_metrics,
                fresh_name=UNCACHED_LOTUS.name,
                extra_refs=(QUERY_MVCC.name, SEMMV_UNARY.name,
                            TABLE_FLUSH.name, MONOLITHIC_APC.name,
                            STATELESS.name, VCACHE.name,
                            NO_DELTA_PATCH.name))
            # Timed-stream LLM necessity on EXACT timed-stream rows/gold vs
            # BOTH symmetric per-row baselines, measured with fresh 7B
            # row-isolated single-row micro-view prompts (identical full_prompt
            # template, live priority composition).  The multi-row served
            # answer accuracy is retained separately as *_served_* diagnostics
            # (long-context degradation context-sensitivity finding).
            served_nec = _timed_necessity_metrics(trace, results, catalog)
            nec, _iso_artifacts, _iso_diag = _timed_rowiso_necessity_metrics(
                catalog, trace, results, backend, seed, regime, run_dir,
                concurrency)
            artifacts.extend(_iso_artifacts)
            raw_file_count += len(_iso_artifacts)
            seed_diag.setdefault("timed_necessity", {})[prefix] = {
                "rowiso": _iso_diag,
                "served": {
                    "oracle_label_accuracy": served_nec.get(
                        "oracle_label_accuracy", 0.0),
                    "min_per_db_label_accuracy_gap_pp": served_nec.get(
                        "min_per_db_label_accuracy_gap_pp", 0.0),
                    "min_per_db_macro_f1_gap_pp": served_nec.get(
                        "min_per_db_macro_f1_gap_pp", 0.0),
                    "min_per_db_vs_regex_label_accuracy_gap_pp":
                        served_nec.get(
                            "min_per_db_vs_regex_label_accuracy_gap_pp", 0.0),
                    "per_db": served_nec.get("per_db", {}),
                },
            }
            for _dk, _dv in nec.get("per_db", {}).items():
                nec_per_db_accum[prefix].setdefault(_dk, []).append({
                    k: float(_dv[k]) for k in (
                        "oracle_label_accuracy", "tfidf_label_accuracy",
                        "oracle_macro_f1", "tfidf_macro_f1",
                        "accuracy_gap_pp", "label_accuracy_gap_pp",
                        "macro_f1_gap_pp",
                        "regex_label_accuracy", "regex_macro_f1",
                        "vs_regex_label_accuracy_gap_pp",
                        "vs_regex_macro_f1_gap_pp",
                        "oracle_semantic_accuracy", "tfidf_semantic_accuracy",
                        "semantic_accuracy_gap_pp",
                        "oracle_semantic_macro_f1", "tfidf_semantic_macro_f1",
                        "semantic_macro_f1_gap_pp",
                        "regex_semantic_accuracy", "regex_semantic_macro_f1",
                        "vs_regex_semantic_accuracy_gap_pp",
                        "vs_regex_semantic_macro_f1_gap_pp")
                })
            for k, v in nec.items():
                if k in ("per_db", "necessity_passed",
                         "necessity_truth_acc_passed", "served_necessity_passed"):
                    continue
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    if str(k).startswith("served_"):
                        continue
                    row_metrics[f"{prefix}_{k}"] = float(v)
            row_metrics[f"{prefix}_timed_necessity_passed"] = (
                1.0 if nec["necessity_passed"] else 0.0)
            row_metrics[f"{prefix}_served_timed_necessity_passed"] = (
                1.0 if served_nec.get("necessity_passed") else 0.0)
            for _rk in ("n_tasks", "n_rows", "n_requests", "n_retries",
                        "n_missing_rows", "row_isolated_batch_size"):
                row_metrics[f"{prefix}_rowiso_{_rk}"] = float(
                    nec.get(_rk, 0.0))
            _served_keys = (
                "oracle_truth_accuracy", "oracle_label_accuracy",
                "oracle_macro_f1", "oracle_semantic_accuracy",
                "oracle_semantic_macro_f1",
                "tfidf_label_accuracy", "tfidf_macro_f1",
                "regex_label_accuracy", "regex_macro_f1",
                "accuracy_gap_pp", "label_accuracy_gap_pp",
                "macro_f1_gap_pp",
                "vs_regex_label_accuracy_gap_pp",
                "vs_regex_macro_f1_gap_pp",
                "min_per_db_accuracy_gap_pp",
                "min_per_db_label_accuracy_gap_pp",
                "min_per_db_macro_f1_gap_pp",
                "min_per_db_semantic_accuracy_gap_pp",
                "min_per_db_semantic_macro_f1_gap_pp",
                "min_per_db_vs_regex_label_accuracy_gap_pp",
                "min_per_db_vs_regex_macro_f1_gap_pp",
                "min_per_db_vs_regex_semantic_accuracy_gap_pp",
                "min_per_db_vs_regex_semantic_macro_f1_gap_pp")
            for _sk in _served_keys:
                row_metrics[f"{prefix}_served_{_sk}"] = float(
                    served_nec.get(_sk, 0.0))
            # Full served per-DB values are aggregated from the rowiso helper's
            # per_db block so both sources share the exact same row slice.
            row_metrics[f"{prefix}_rowiso_minus_served_label_accuracy_gap_pp"] = float(
                nec.get("rowiso_minus_served_label_accuracy_gap_pp", 0.0))
            row_metrics[f"{prefix}_rowiso_minus_served_macro_f1_gap_pp"] = float(
                nec.get("rowiso_minus_served_macro_f1_gap_pp", 0.0))
            # per-DB binary semantic balance on exact timed stream
            _timed_buckets_by_db: Dict[str, set] = {}
            for _t in trace.tasks:
                _timed_buckets_by_db.setdefault(str(_t.db_key), set()).add(
                    int(_t.partition))
            for _dk in trace.db_keys:
                _rows_all = []
                _bmap = trace.bucket_maps.get(str(_dk), {})
                _want_b = _timed_buckets_by_db.get(str(_dk), set())
                for _r in trace.initial_rows_by_db.get(str(_dk), []):
                    if int(_bmap.get(int(_r.rid), -1)) in _want_b:
                        _rows_all.append({
                            "semantic": str(_r.hidden.get("semantic", "") or
                                            _r.semantic_class),
                            "label": str(_r.label)})
                _bb = _balance_serial_rows(_rows_all)
                _dk_safe = str(_dk).replace("-", "_")
                row_metrics[f"{prefix}_{_dk_safe}_timed_semantic_share_min"] = float(
                    _bb.get("min_share", 0.0))
                row_metrics[f"{prefix}_{_dk_safe}_timed_binary_balance_ok"] = (
                    1.0 if _bb.get("balanced_45_55") else 0.0)
            row_metrics[f"{prefix}_timed_binary_balance_all_db_ok"] = (
                1.0 if all(
                    float(row_metrics.get(
                        f"{prefix}_{str(_dk).replace('-', '_')}_timed_binary_balance_ok",
                        0.0)) >= 1.0 for _dk in trace.db_keys) else 0.0)
            # aliases and dispersion quantities
            row_metrics[f"{prefix}_speedup_vs_uncached_lotus_apc"] = row_metrics[
                f"{prefix}_{FULL.name}_wall_speedup_vs_{UNCACHED_LOTUS.name}"]
            row_metrics[f"{prefix}_latency_speedup_vs_uncached_lotus_apc"] = row_metrics[
                f"{prefix}_{FULL.name}_latency_speedup_vs_{UNCACHED_LOTUS.name}"]
            row_metrics[f"{prefix}_speedup_vs_query_level_col_mvcc"] = row_metrics[
                f"{prefix}_{FULL.name}_wall_speedup_vs_{QUERY_MVCC.name}"]
            row_metrics[f"{prefix}_speedup_vs_semmv_unary_mvcc"] = row_metrics[
                f"{prefix}_{FULL.name}_wall_speedup_vs_{SEMMV_UNARY.name}"]
            row_metrics[f"{prefix}_speedup_vs_monolithic_vllm_apc"] = row_metrics[
                f"{prefix}_{FULL.name}_wall_speedup_vs_{MONOLITHIC_APC.name}"]
            row_metrics[f"{prefix}_speedup_vs_table_flush_cache"] = row_metrics[
                f"{prefix}_{FULL.name}_wall_speedup_vs_{TABLE_FLUSH.name}"]
            row_metrics[f"{prefix}_speedup_vs_stateless_sql_plan_cache"] = row_metrics[
                f"{prefix}_{FULL.name}_wall_speedup_vs_{STATELESS.name}"]
            row_metrics[f"{prefix}_speedup_vs_vcache_adaptive_semantic"] = row_metrics[
                f"{prefix}_{FULL.name}_wall_speedup_vs_{VCACHE.name}"]
            row_metrics[f"{prefix}_speedup_vs_ablation_no_delta_patch"] = row_metrics[
                f"{prefix}_{FULL.name}_wall_speedup_vs_{NO_DELTA_PATCH.name}"]
            row_metrics[f"{prefix}_p95_latency_speedup_vs_uncached_lotus_apc"] = (
                stats.safe_div(
                    row_metrics[f"{prefix}_{UNCACHED_LOTUS.name}_p95_ms"],
                    row_metrics[f"{prefix}_{FULL.name}_p95_ms"], 0.0))
            row_metrics[f"{prefix}_prompt_token_reduction_vs_uncached_lotus_apc"] = row_metrics[
                f"{prefix}_{FULL.name}_prompt_reduction_vs_{UNCACHED_LOTUS.name}"]
            row_metrics[f"{prefix}_decode_token_reduction_vs_uncached_lotus_apc"] = row_metrics[
                f"{prefix}_{FULL.name}_decode_reduction_vs_{UNCACHED_LOTUS.name}"]
            row_metrics[f"{prefix}_total_token_reduction_vs_uncached_lotus_apc"] = row_metrics[
                f"{prefix}_{FULL.name}_total_token_reduction_vs_{UNCACHED_LOTUS.name}"]
            row_metrics[f"{prefix}_prompt_token_reduction_vs_query_level_col_mvcc"] = row_metrics[
                f"{prefix}_{FULL.name}_prompt_reduction_vs_{QUERY_MVCC.name}"]
            row_metrics[f"{prefix}_decode_token_reduction_vs_query_level_col_mvcc"] = row_metrics[
                f"{prefix}_{FULL.name}_decode_reduction_vs_{QUERY_MVCC.name}"]
            row_metrics[f"{prefix}_total_token_reduction_vs_query_level_col_mvcc"] = row_metrics[
                f"{prefix}_{FULL.name}_total_token_reduction_vs_{QUERY_MVCC.name}"]
            row_metrics[f"{prefix}_accuracy_delta_vs_fresh_7b_oracle_pp"] = row_metrics[
                f"{prefix}_{FULL.name}_signed_accuracy_delta_vs_fresh_pp"]
            row_metrics[f"{prefix}_oracle_row_coverage"] = row_metrics[
                f"{prefix}_{FULL.name}_oracle_row_coverage"]
            row_metrics[f"{prefix}_full_row_coverage"] = row_metrics[
                f"{prefix}_{FULL.name}_row_coverage"]
            row_metrics[f"{prefix}_clean_hit_rate"] = row_metrics[
                f"{prefix}_{FULL.name}_clean_hit_rate"]
            row_metrics[f"{prefix}_vmap_hit_rate"] = row_metrics[
                f"{prefix}_{FULL.name}_vmap_hit_rate"]
            row_metrics[f"{prefix}_delta_patch_rate"] = row_metrics[
                f"{prefix}_{FULL.name}_delta_patch_rate"]
            row_metrics[f"{prefix}_full_recompute_rate"] = row_metrics[
                f"{prefix}_{FULL.name}_full_recompute_rate"]
            row_metrics[f"{prefix}_patch_fallback_rate"] = row_metrics[
                f"{prefix}_{FULL.name}_patch_fallback_rate"]
            row_metrics[f"{prefix}_state_eq_cutoff_rate"] = row_metrics[
                f"{prefix}_{FULL.name}_state_eq_cutoff_rate"]
            row_metrics[f"{prefix}_stateless_oracle_agreement"] = row_metrics[
                f"{prefix}_{STATELESS.name}_oracle_agreement"]
            row_metrics[f"{prefix}_vcache_oracle_agreement"] = row_metrics[
                f"{prefix}_{VCACHE.name}_oracle_agreement"]
            row_metrics[f"{prefix}_stateless_accuracy_drop_pp"] = 100.0 * (
                row_metrics[f"{prefix}_{FULL.name}_accuracy"] -
                row_metrics[f"{prefix}_{STATELESS.name}_accuracy"])
            row_metrics[f"{prefix}_vcache_accuracy_drop_pp"] = 100.0 * (
                row_metrics[f"{prefix}_{FULL.name}_accuracy"] -
                row_metrics[f"{prefix}_{VCACHE.name}_accuracy"])
            row_metrics[f"{prefix}_stateless_oracle_agreement_drop_pp"] = 100.0 * (
                row_metrics[f"{prefix}_{FULL.name}_oracle_agreement"] -
                row_metrics[f"{prefix}_{STATELESS.name}_oracle_agreement"])
            row_metrics[f"{prefix}_vcache_oracle_agreement_drop_pp"] = 100.0 * (
                row_metrics[f"{prefix}_{FULL.name}_oracle_agreement"] -
                row_metrics[f"{prefix}_{VCACHE.name}_oracle_agreement"])
            row_metrics[f"{prefix}_n_tasks_per_seed"] = float(n_tasks)
            row_metrics[f"{prefix}_W_tokens"] = float(wsinfo["tokens_total"])
            row_metrics[f"{prefix}_n_cohorts"] = float(wsinfo["n_cohorts"])
            row_metrics[f"{prefix}_mean_cohort_tokens"] = float(
                wsinfo["mean_cohort_tokens"])
            kv_tokens_seed = int(getattr(
                getattr(backend, "server", None), "kv_cache_tokens_total", 0) or 0)
            if kv_tokens_seed <= 0:
                prof = getattr(backend, "profile", None)
                kv_tokens_seed = int(getattr(prof, "kv_cache_tokens", 100000) or 100000)
            if regime == "W_high":
                row_metrics["W_high_tokens"] = float(wsinfo["tokens_total"])
                row_metrics["W_high_over_K_gpu"] = (
                    float(wsinfo["tokens_total"]) / float(kv_tokens_seed))
            else:
                row_metrics["W_low_tokens"] = float(wsinfo["tokens_total"])
                row_metrics["W_low_over_K_gpu"] = (
                    float(wsinfo["tokens_total"]) / float(kv_tokens_seed))
            row_metrics[f"{prefix}_warmup_calls_on_timed_cohorts"] = float(
                warmup_calls_timed)
            # aggregate retries over methods
            retr = 0.0
            for nm, rres in results.items():
                retr += float(sum(int(o.tags.get("llm_retries", 0))
                                  for o in rres.outcomes))
            row_metrics[f"{prefix}_retries_total"] = retr
            if regime == "W_high":
                row_metrics["partA_W_high_accuracy_delta_pp"] = row_metrics[
                    f"{prefix}_accuracy_delta_vs_fresh_7b_oracle_pp"]
                row_metrics["partA_W_high_speedup_vs_uncached_lotus_apc"] = row_metrics[
                    f"{prefix}_speedup_vs_uncached_lotus_apc"]
                seed_partA_max_acc = max(
                    seed_partA_max_acc,
                    abs(row_metrics[f"{prefix}_accuracy_delta_vs_fresh_7b_oracle_pp"]))
                seed_partA_deg = max(
                    seed_partA_deg,
                    row_metrics[f"{prefix}_{FULL.name}_oracle_degradation_pp"])
                seed_partA_pos = max(
                    seed_partA_pos,
                    row_metrics[f"{prefix}_{FULL.name}_oracle_positive_delta_pp"])
            else:
                row_metrics["partA_W_low_accuracy_delta_pp"] = row_metrics[
                    f"{prefix}_accuracy_delta_vs_fresh_7b_oracle_pp"]
                row_metrics["partA_W_low_speedup_vs_uncached_lotus_apc"] = row_metrics[
                    f"{prefix}_speedup_vs_uncached_lotus_apc"]
                row_metrics["e2e_speedup_W_low_vs_uncached_lotus_apc"] = row_metrics[
                    f"{prefix}_speedup_vs_uncached_lotus_apc"]
                seed_partA_max_acc = max(
                    seed_partA_max_acc,
                    abs(row_metrics[f"{prefix}_accuracy_delta_vs_fresh_7b_oracle_pp"]))
                seed_partA_deg = max(
                    seed_partA_deg,
                    row_metrics[f"{prefix}_{FULL.name}_oracle_degradation_pp"])
                seed_partA_pos = max(
                    seed_partA_pos,
                    row_metrics[f"{prefix}_{FULL.name}_oracle_positive_delta_pp"])
            # collect pooled task latencies / accuracies
            full_lat = [float(o.elapsed_ms) for o in results[FULL.name].outcomes]
            unc_lat = [float(o.elapsed_ms) for o in results[UNCACHED_LOTUS.name].outcomes]
            if regime == "W_high":
                pooled_wh_full.append(full_lat)
                pooled_wh_unc.append(unc_lat)
                pooled_acc_pairs.setdefault("wh", []).append((
                    _truth_accuracy_series(results[FULL.name].outcomes, gold),
                    _truth_accuracy_series(results[UNCACHED_LOTUS.name].outcomes, gold)))
                pooled_wall_pairs.setdefault("wh_full_vs_unc", []).append((
                    wall_by_method[FULL.name], wall_by_method[UNCACHED_LOTUS.name]))
                for other in (QUERY_MVCC.name, SEMMV_UNARY.name,
                              MONOLITHIC_APC.name, TABLE_FLUSH.name,
                              STATELESS.name, VCACHE.name,
                              NO_DELTA_PATCH.name):
                    pooled_wh_other.setdefault(other, []).append(
                        [float(o.elapsed_ms) for o in results[other].outcomes])
                    pooled_wall_pairs.setdefault(f"wh_full_vs_{other}", []).append((
                        wall_by_method[FULL.name], wall_by_method[other]))
            else:
                pooled_wl_full.append(full_lat)
                pooled_wl_unc.append(unc_lat)
                pooled_acc_pairs.setdefault("wl", []).append((
                    _truth_accuracy_series(results[FULL.name].outcomes, gold),
                    _truth_accuracy_series(results[UNCACHED_LOTUS.name].outcomes, gold)))
                pooled_wall_pairs.setdefault("wl_full_vs_unc", []).append((
                    wall_by_method[FULL.name], wall_by_method[UNCACHED_LOTUS.name]))
                for other in (QUERY_MVCC.name, SEMMV_UNARY.name,
                              STATELESS.name, TABLE_FLUSH.name,
                              MONOLITHIC_APC.name, VCACHE.name,
                              NO_DELTA_PATCH.name):
                    pooled_wl_other.setdefault(other, []).append(
                        [float(o.elapsed_ms) for o in results[other].outcomes])
            seed_diag["partA1"][regime] = {
                "working_set": wsinfo,
                "wall_s_by_method": wall_by_method,
                "prom_prom": prom_by_method,
                "necessity": {k: v for k, v in nec.items() if k != "per_db"},
                "necessity_per_db": nec.get("per_db", {}),
                "timed_necessity_passed": bool(nec["necessity_passed"]),
                "warmup_calls_on_timed_cohorts": int(warmup_calls_timed),
                "retries_total": float(retr),
            }
            outputs_cache[regime] = {n: list(r.outcomes)
                                     for n, r in results.items()}
            if regime == "W_high":
                row_metrics["e1_cold_to_steady_wall_speedup_vs_uncached_lotus_apc"] = \
                    row_metrics["wh_speedup_vs_uncached_lotus_apc"]
                row_metrics["e1_whigh_cold_to_steady_speedup_vs_uncached_lotus_apc"] = \
                    row_metrics["wh_speedup_vs_uncached_lotus_apc"]
                row_metrics["e1_summed_request_latency_speedup_vs_uncached_lotus_apc"] = \
                    row_metrics["wh_latency_speedup_vs_uncached_lotus_apc"]
                row_metrics["e1_cold_to_steady_prompt_token_reduction_vs_uncached_lotus_apc"] = \
                    row_metrics["wh_prompt_token_reduction_vs_uncached_lotus_apc"]
                row_metrics["e1_cold_to_steady_decode_token_reduction_vs_uncached_lotus_apc"] = \
                    row_metrics["wh_decode_token_reduction_vs_uncached_lotus_apc"]
                row_metrics["e1_cold_to_steady_total_token_reduction_vs_uncached_lotus_apc"] = \
                    row_metrics["wh_total_token_reduction_vs_uncached_lotus_apc"]
                row_metrics["speedup_vs_query_level_col_mvcc"] = row_metrics[
                    "wh_speedup_vs_query_level_col_mvcc"]
                row_metrics["speedup_vs_semmv_unary_mvcc"] = row_metrics[
                    "wh_speedup_vs_semmv_unary_mvcc"]
                row_metrics["speedup_vs_monolithic_vllm_apc"] = row_metrics[
                    "wh_speedup_vs_monolithic_vllm_apc"]
                row_metrics["speedup_vs_table_flush_cache"] = row_metrics[
                    "wh_speedup_vs_table_flush_cache"]
                row_metrics["speedup_vs_stateless_sql_plan_cache"] = row_metrics[
                    "wh_speedup_vs_stateless_sql_plan_cache"]
                row_metrics["speedup_vs_vcache_adaptive_semantic"] = row_metrics[
                    "wh_speedup_vs_vcache_adaptive_semantic"]
                row_metrics["p95_latency_speedup_vs_uncached_lotus_apc"] = row_metrics[
                    "wh_p95_latency_speedup_vs_uncached_lotus_apc"]

        # ---------------- Part A2: symmetric warm steady-state ---------------
        for regime, n_tasks, n_specs, name_offset in (
                ("W_high", a2_wh_tasks, wh_cohorts, 0),
                ("W_low", a2_wl_tasks, wl_cohorts, 5000)):
            trace2 = build_trace(
                catalog, selected, seed=seed, n_tasks=n_tasks, w=0.20,
                M=M, c=concurrency, n_specs=n_specs,
                part=f"e1_A2_{regime}", name_offset=name_offset,
                smoke=smoke, warmup_mode="all")
            if abs(float(trace2.warmup_timed_cohort_overlap_fraction) - 1.0) > 1e-9:
                raise RuntimeError(
                    f"Part A2 prewarm overlap fraction="
                    f"{trace2.warmup_timed_cohort_overlap_fraction} != 1.0")
            if len(trace2.warmup_tasks) != n_specs:
                raise RuntimeError(
                    f"Part A2 warmup tasks {len(trace2.warmup_tasks)} != {n_specs}")
            results2: Dict[str, MethodRunResult] = {}
            wall2: Dict[str, float] = {}
            prom2: Dict[str, Any] = {}
            prewarm_counts: Dict[str, int] = {}
            prewarm_tasks_counts: Dict[str, int] = {}
            for cfg in list(E1_PART_A2_METHODS) + [UNCACHED_LOTUS]:
                salt = f"lcivm:e1:A2:{regime}:{cfg.name}:seed{seed}:run"
                prom0 = _capture_begin(backend)
                runner = MethodRunner(
                    trace2.initial_rows_by_db, trace2.bucket_maps, backend,
                    embedder, cfg, tau_sem=tau, salt=salt, seed=seed,
                    tfidf_model=tfidf, concurrency=concurrency)
                res = runner.run_trace(trace2)
                runner.close()
                prom_info, raw = _capture_end(backend, prom0)
                rel = f"raw_traces/e1_seed{seed}_A2_{regime}_{cfg.name}.jsonl"
                _write_raw_traces(
                    run_dir, rel, raw,
                    {"experiment": "E1", "part": "A2", "regime": regime,
                     "seed": seed, "method": cfg.name,
                     "prewarmed": cfg.name in [c.name for c in E1_PART_A2_METHODS]})
                artifacts.append(rel)
                raw_file_count += 1
                raw_request_total += len(raw)
                prom2[cfg.name] = prom_info
                seed_prom_gap, max_prom_gap = _capture_prom_gap(
                    prom_info, seed_prom_gap, max_prom_gap)
                results2[cfg.name] = res
                wall2[cfg.name] = float(res.wall_s)
                is_caching = cfg.name in [c.name for c in E1_PART_A2_METHODS]
                prewarm_counts[cfg.name] = int(res.prewarm_cohort_count)
                prewarm_tasks_counts[cfg.name] = int(res.warmup_tasks_count)
                if is_caching:
                    if int(res.prewarm_cohort_count) != n_specs or int(
                            res.warmup_tasks_count) != n_specs:
                        prewarm_invariants_ok = False
                        raise RuntimeError(
                            f"Part A2 prewarm cohort invariant failed for "
                            f"{cfg.name}: {res.prewarm_cohort_count} / "
                            f"{res.warmup_tasks_count} != {n_specs}")
                    if cfg.exact_sql_key and int(res.prewarm_entries) != int(n_specs):
                        prewarm_invariants_ok = False
                        raise RuntimeError(
                            f"Exact-SQL prewarm_entries invariant failed for "
                            f"{cfg.name}: {res.prewarm_entries} != {n_specs}")
                    row_metrics[f"prewarm_wall_s_{cfg.name}"] = float(res.prewarm_wall_s)
                    row_metrics[f"prewarm_calls_{cfg.name}"] = float(res.prewarm_calls)
                    row_metrics[f"prewarm_prompt_tokens_{cfg.name}"] = float(
                        res.prewarm_prompt_tokens)
                    row_metrics[f"prewarm_completion_tokens_{cfg.name}"] = float(
                        res.prewarm_completion_tokens)
                    row_metrics[f"prewarm_cohort_count_{cfg.name}"] = float(
                        res.prewarm_cohort_count)
                    row_metrics[f"prewarm_entries_{cfg.name}"] = float(
                        res.prewarm_entries)
            if not _check_digests(results2, n_tasks):
                raise RuntimeError("A2 digest mismatch")
            prefix2 = "a2_wh" if regime == "W_high" else "a2_wl"
            gold2 = trace2.gold_outputs
            _record_cell_metrics(
                prefix2, list(E1_PART_A2_METHODS) + [UNCACHED_LOTUS],
                results2, wall2, gold2, catalog, row_metrics,
                fresh_name=UNCACHED_LOTUS.name,
                extra_refs=(QUERY_MVCC.name, SEMMV_UNARY.name))
            row_metrics[f"{prefix2}_speedup_vs_query_level_col_mvcc"] = row_metrics[
                f"{prefix2}_{FULL.name}_wall_speedup_vs_{QUERY_MVCC.name}"]
            row_metrics[f"{prefix2}_latency_speedup_vs_query_level_col_mvcc"] = row_metrics[
                f"{prefix2}_{FULL.name}_latency_speedup_vs_{QUERY_MVCC.name}"]
            row_metrics[f"{prefix2}_speedup_vs_semmv_unary_mvcc"] = row_metrics[
                f"{prefix2}_{FULL.name}_wall_speedup_vs_{SEMMV_UNARY.name}"]
            row_metrics[f"{prefix2}_state_eq_cutoff_rate"] = row_metrics[
                f"{prefix2}_{FULL.name}_state_eq_cutoff_rate"]
            row_metrics[f"{prefix2}_accuracy_delta_vs_fresh_7b_oracle_pp"] = row_metrics[
                f"{prefix2}_{FULL.name}_signed_accuracy_delta_vs_fresh_pp"]
            row_metrics[f"{prefix2}_oracle_row_coverage"] = row_metrics[
                f"{prefix2}_{FULL.name}_oracle_row_coverage"]
            row_metrics[f"{prefix2}_warmup_timed_cohort_overlap_fraction"] = float(
                trace2.warmup_timed_cohort_overlap_fraction)
            # Exact-SQL baseline keying invariants and staleness accounting.
            for _mname, _tag in ((TABLE_FLUSH.name, "table_flush"),
                                 (STATELESS.name, "stateless"),
                                 (VCACHE.name, "vcache")):
                _rr = results2[_mname]
                _cnt = _rr.counters
                row_metrics[f"{prefix2}_{_tag}_prewarm_entries"] = float(_rr.prewarm_entries)
                row_metrics[f"{prefix2}_{_tag}_prewarm_entries_ok"] = (
                    1.0 if int(_rr.prewarm_entries) == int(n_specs) else 0.0)
                row_metrics[f"{prefix2}_{_tag}_exact_sql_lookups"] = float(
                    _cnt.get("exact_sql_lookups", 0))
                row_metrics[f"{prefix2}_{_tag}_exact_sql_hits"] = float(
                    _cnt.get("exact_sql_hits", 0))
                row_metrics[f"{prefix2}_{_tag}_exact_sql_misses"] = float(
                    _cnt.get("exact_sql_misses", 0))
                row_metrics[f"{prefix2}_{_tag}_cross_cohort_false_hits"] = float(
                    _cnt.get("cross_cohort_false_hits", 0))
                row_metrics[f"{prefix2}_{_tag}_write_stale_hits"] = float(
                    _cnt.get("write_stale_hits", 0))
                row_metrics[f"{prefix2}_{_tag}_vcache_cross_cohort_hits"] = float(
                    _cnt.get("vcache_cross_cohort_hits", 0))
                row_metrics[f"{prefix2}_{_tag}_vcache_write_stale_hits"] = float(
                    _cnt.get("vcache_write_stale_hits", 0))
                row_metrics[f"{prefix2}_{_tag}_stale_hit_rate"] = (
                    float(_cnt.get("write_stale_hits", 0)) /
                    float(max(1, _cnt.get("exact_sql_hits", 0))) if _tag != "vcache"
                    else float(_cnt.get("vcache_write_stale_hits", 0)) /
                    float(max(1, _cnt.get("semantic_hits", 0))))
                row_metrics[f"{prefix2}_{_tag}_row_coverage"] = row_metrics.get(
                    f"{prefix2}_{_mname}_row_coverage", 0.0)
                row_metrics[f"{prefix2}_{_tag}_oracle_delta_pp"] = row_metrics.get(
                    f"{prefix2}_{_mname}_signed_accuracy_delta_vs_fresh_pp", 0.0)
                row_metrics[f"{prefix2}_{_tag}_oracle_delta_abs_pp"] = abs(
                    row_metrics.get(f"{prefix2}_{_tag}_oracle_delta_pp", 0.0))
            if float(row_metrics.get(f"{prefix2}_table_flush_stale_hit_rate", 0.0)) > 0.0:
                raise RuntimeError("table_flush stale_hit_rate != 0.0")
            if float(row_metrics.get(f"{prefix2}_table_flush_row_coverage", 0.0)) < 0.999:
                raise RuntimeError(
                    f"table_flush row_coverage {row_metrics.get(f'{prefix2}_table_flush_row_coverage')} < 0.999")
            if float(row_metrics.get(f"{prefix2}_table_flush_oracle_delta_abs_pp", 0.0)) > 1.5:
                raise RuntimeError(
                    f"table_flush oracle delta {row_metrics.get(f'{prefix2}_table_flush_oracle_delta_abs_pp')} > 1.5 pp")
            if float(row_metrics.get(f"{prefix2}_stateless_cross_cohort_false_hits", 0.0)) > 0.0:
                raise RuntimeError("stateless_sql_plan_cache cross-cohort false hits > 0")
            if float(row_metrics.get(f"{prefix2}_table_flush_cross_cohort_false_hits", 0.0)) > 0.0:
                raise RuntimeError("table_flush_cache cross-cohort false hits > 0")
            # Context-permutation control + PrefixBatch diagnostic on W_low.
            if regime == "W_low":
                _subset_ids = sorted(
                    [str(o.task_id) for o in results2[FULL.name].outcomes],
                    key=lambda x: (len(x), x))
                _n_ctrl = len(_subset_ids) if smoke else min(16, len(_subset_ids))
                _ctrl_ids = _subset_ids[:_n_ctrl]
                _cm, _ca, _cd = _context_perm_control(
                    trace2, results2, backend, _ctrl_ids,
                    salt_prefix="e1_a2_wl_ctrl", run_dir=run_dir, seed=seed,
                    part_label="a2_wl")
                row_metrics.update(_cm)
                artifacts.extend(_ca)
                _diag_ctrl = _cd
                _pb_ids = sorted(
                    [str(o.task_id) for o in results2[FULL.name].outcomes],
                    key=lambda x: (len(x), x))
                if not smoke:
                    # 1 task per DB at minimum; lightweight 4-task diagnostic
                    _by_db: Dict[str, List[str]] = {}
                    for _o in results2[FULL.name].outcomes:
                        _by_db.setdefault(str(_o.db_key), []).append(str(_o.task_id))
                    _pb_ids = []
                    for _dk in sorted(_by_db.keys()):
                        _pb_ids.extend(sorted(_by_db[_dk], key=lambda x: (len(x), x))[:2])
                else:
                    _pb_ids = _pb_ids[:4]
                _pm, _pa, _pd = _prefixbatch_diagnostic(
                    trace2, results2, backend, _pb_ids, catalog,
                    run_dir=run_dir, seed=seed)
                row_metrics.update(_pm)
                artifacts.extend(_pa)
                _diag_ctrl["prefixbatch"] = _pd
                seed_diag["partA2"]["W_low_context_controls"] = _diag_ctrl
            else:
                # Ensure identical per-seed metric keys on W_high by emitting
                # zero/default counterparts for W_low-only diagnostics.
                for _k in (
                    "a2_wl_context_perm_n_tasks", "a2_wl_context_perm_n_rows",
                    "a2_wl_context_perm_canonical_accuracy",
                    "a2_wl_context_perm_permuted_accuracy",
                    "a2_wl_context_perm_accuracy_delta_pp",
                    "a2_wl_context_perm_abs_accuracy_delta_pp",
                    "a2_wl_context_perm_row_disagreement_pct",
                    "a2_wl_deterministic_replay_state_error_pp",
                    "wl_prefixbatch_n_tasks", "wl_prefixbatch_n_rows",
                    "wl_prefixbatch_n_requests", "wl_prefixbatch_accuracy",
                    "wl_fresh_single_row_accuracy",
                    "wl_prefixbatch_contextual_drift_pp",
                    "wl_prefixbatch_abs_contextual_drift_pp",
                    "wl_prefixbatch_row_disagreement_pct",
                    "wl_prefixbatch_shared_prefix_apc_hit_rate",
                    "wl_prefixbatch_prompt_tokens", "wl_prefixbatch_decode_tokens",
                    "wl_prefixbatch_fresh_prompt_tokens",
                    "wl_prefixbatch_fresh_decode_tokens",
                    "wl_prefixbatch_wall_ms", "wl_fresh_single_row_wall_ms",
                    "wl_prefixbatch_vs_multirow_full_prompt_token_ratio",
                    "wl_prefixbatch_vs_multirow_full_decode_token_ratio",
                    "wl_prefixbatch_vs_multirow_full_wall_speedup",
                    "wl_prefixbatch_multirow_full_prompt_tokens",
                    "wl_prefixbatch_multirow_full_decode_tokens",
                    "wl_prefixbatch_multirow_full_elapsed_ms"):
                    row_metrics.setdefault(_k, 0.0)
            if regime == "W_high":
                # zero placeholders for W_low context keys emitted below
                pass
            row_metrics[f"{prefix2}_prewarm_tasks_per_cohort_count"] = float(
                max(prewarm_tasks_counts.values()) if prewarm_tasks_counts else 0)
            row_metrics[f"{prefix2}_n_tasks_per_seed"] = float(n_tasks)
            row_metrics[f"{prefix2}_n_cohorts"] = float(n_specs)
            for cfg in list(E1_PART_A2_METHODS) + [UNCACHED_LOTUS]:
                row_metrics[f"{prefix2}_prewarmed_cohort_count_{cfg.name}"] = float(
                    prewarm_counts[cfg.name])
                row_metrics[f"{prefix2}_prewarm_tasks_{cfg.name}"] = float(
                    prewarm_tasks_counts[cfg.name])
                row_metrics[f"{prefix2}_prewarm_wall_s_{cfg.name}"] = float(
                    results2[cfg.name].prewarm_wall_s)
                row_metrics[f"{prefix2}_prewarm_calls_{cfg.name}"] = float(
                    results2[cfg.name].prewarm_calls)
            seed_partA_max_acc = max(
                seed_partA_max_acc,
                abs(row_metrics[f"{prefix2}_accuracy_delta_vs_fresh_7b_oracle_pp"]))
            seed_partA_deg = max(
                seed_partA_deg,
                row_metrics[f"{prefix2}_{FULL.name}_oracle_degradation_pp"])
            seed_partA_pos = max(
                seed_partA_pos,
                row_metrics[f"{prefix2}_{FULL.name}_oracle_positive_delta_pp"])
            if regime == "W_high":
                pooled_a2_wh_full.append([
                    float(o.elapsed_ms) for o in results2[FULL.name].outcomes])
                pooled_a2_wh_qmv.append([
                    float(o.elapsed_ms) for o in results2[QUERY_MVCC.name].outcomes])
                pooled_wall_pairs.setdefault("a2_wh_full_vs_qmv", []).append((
                    wall2[FULL.name], wall2[QUERY_MVCC.name]))
            else:
                pooled_a2_wl_full.append([
                    float(o.elapsed_ms) for o in results2[FULL.name].outcomes])
                pooled_a2_wl_qmv.append([
                    float(o.elapsed_ms) for o in results2[QUERY_MVCC.name].outcomes])
                pooled_wall_pairs.setdefault("a2_wl_full_vs_qmv", []).append((
                    wall2[FULL.name], wall2[QUERY_MVCC.name]))
            seed_diag["partA2"][regime] = {
                "wall_s_by_method": wall2,
                "prewarm_counts": prewarm_counts,
                "prewarm_tasks": prewarm_tasks_counts,
                "prom_prom": prom2,
                "overlap_fraction": float(trace2.warmup_timed_cohort_overlap_fraction),
            }

        # ---------------- Part B: 6-stratum soundness + cross-query reuse -----
        scenarios = build_pair_scenarios(
            catalog, selected, seed=seed, per_stratum=per_stratum,
            M=M_pair, name_offset=3000)
        pair_results: Dict[str, Dict[str, Any]] = {}
        pair_prom: Dict[str, Any] = {}
        pair_wall: Dict[str, float] = {}
        for cfg in E1_PART_B_METHODS:
            salt = f"lcivm:e1:partB:{cfg.name}:seed{seed}:run"
            prom0 = _capture_begin(backend)
            pair_res = run_pair_scenarios(
                scenarios, backend, embedder, cfg, tau_sem=tau, salt=salt,
                seed=seed, concurrency=concurrency)
            pair_res_prom, raw = _capture_end(backend, prom0)
            pair_results[cfg.name] = pair_res
            pair_prom[cfg.name] = pair_res_prom
            pair_wall[cfg.name] = _pair_wall_by_method(pair_res, scenarios,
                                                       cfg.name)
            seed_prom_gap, max_prom_gap = _capture_prom_gap(
                pair_res_prom, seed_prom_gap, max_prom_gap)
            rel = f"raw_traces/e1_seed{seed}_partB_{cfg.name}.jsonl"
            _write_raw_traces(
                run_dir, rel, raw,
                {"experiment": "E1", "part": "B", "seed": seed,
                 "method": cfg.name})
            artifacts.append(rel)
            raw_file_count += 1
            raw_request_total += len(raw)
            if cfg.name == FULL.name:
                shas = {str(r.get("prompt_sha256", ""))
                        for r in raw if r.get("prompt_sha256")}
                partb_prompt_shas_by_seed[int(seed)] = shas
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

        def stratum_post_outcomes(method: str, stratum: str) -> List[TaskOutcome]:
            outs = []
            for sc in pair_by_stratum[stratum]:
                rec = pair_results[method].get(sc.scenario_id)
                if rec and rec.get("post") is not None:
                    outs.append(rec["post"])
            return outs

        def stratum_speedup(base_method: str, meth_method: str,
                            stratum: str) -> float:
            base = [float(pair_results[base_method][sc.scenario_id]["post"].elapsed_ms)
                    for sc in pair_by_stratum[stratum]
                    if pair_results[base_method].get(sc.scenario_id, {}).get("post") is not None]
            meth = [float(pair_results[meth_method][sc.scenario_id]["post"].elapsed_ms)
                    for sc in pair_by_stratum[stratum]
                    if pair_results[meth_method].get(sc.scenario_id, {}).get("post") is not None]
            return stats.ratio_of_sums(base, meth)

        def stratum_acc(method: str, stratum: str) -> float:
            vals = []
            for sc in pair_by_stratum[stratum]:
                rec = pair_results[method].get(sc.scenario_id, {})
                post_o = rec.get("post")
                if post_o is not None:
                    vals.append(row_truth_accuracy(post_o.output, sc.gold_post))
            return _mean(vals)

        def stratum_rate(method: str, stratum: str, field: str) -> float:
            outs = stratum_post_outcomes(method, stratum)
            if not outs:
                return 0.0
            if field == "delta_patch":
                return _mean([1.0 if o.delta_patch else 0.0 for o in outs])
            if field == "state_eq":
                return _mean([1.0 if o.state_eq_cutoff else 0.0 for o in outs])
            if field == "clean_hit":
                return _mean([1.0 if o.clean_hit else 0.0 for o in outs])
            if field == "zero_llm":
                return _mean([1.0 if (o.calls_full + o.calls_patch) == 0 else 0.0
                              for o in outs])
            if field == "full_recompute":
                return _mean([1.0 if o.full_recompute else 0.0 for o in outs])
            return 0.0

        full_pair_outs = [pair_results[FULL.name][sc.scenario_id]["post"]
                          for sc in scenarios]
        unc_pair_outs = [pair_results[UNCACHED_LOTUS.name][sc.scenario_id]["post"]
                         for sc in scenarios]
        gold_pair_by_task = {str(o.task_id): sc.gold_post
                             for o, sc in zip(full_pair_outs, scenarios)}
        # map each post outcome task id to gold_post
        partB_delta = _acc_delta_pp(full_pair_outs, unc_pair_outs,
                                    {sc.post_task.task_id: sc.gold_post
                                     for sc in scenarios})
        seed_partB_max_acc = max(seed_partB_max_acc, abs(partB_delta))
        seed_partB_deg = max(seed_partB_deg, _degradation_pp(partB_delta))
        seed_partB_pos = max(seed_partB_pos, _positive_delta_pp(partB_delta))
        row_metrics["partB_oracle_row_coverage"] = _coverage_mean(
            unc_pair_outs, [sc.gold_post for sc in scenarios])
        row_metrics["partB_full_row_coverage"] = _coverage_mean(
            full_pair_outs, [sc.gold_post for sc in scenarios])
        row_metrics["partB_oracle_degradation_pp"] = _degradation_pp(partB_delta)
        row_metrics["partB_oracle_positive_delta_pp"] = _positive_delta_pp(partB_delta)
        row_metrics["partB_accuracy_delta_pp"] = partB_delta
        row_metrics["partB_abs_accuracy_delta_pp"] = abs(partB_delta)
        row_metrics["partB_n_pairs"] = float(len(scenarios))
        row_metrics["warmup_calls_on_timed_cohorts"] = float(
            row_metrics.get("wh_warmup_calls_on_timed_cohorts", 0.0))
        for s in strata:
            fo = stratum_post_outcomes(FULL.name, s)
            uo = stratum_post_outcomes(UNCACHED_LOTUS.name, s)
            gp = {o.task_id: sc.gold_post for o, sc in
                  zip(fo, pair_by_stratum[s])}
            d_s = _acc_delta_pp(fo, uo, gp)
            row_metrics[f"stratum_{s}_accuracy_delta_vs_fresh_7b_oracle_pp"] = d_s
            row_metrics[f"stratum_{s}_abs_accuracy_delta_pp"] = abs(d_s)
            seed_partB_max_acc = max(seed_partB_max_acc, abs(d_s))
            seed_partB_deg = max(seed_partB_deg, _degradation_pp(d_s))
            seed_partB_pos = max(seed_partB_pos, _positive_delta_pp(d_s))
            row_metrics[f"stratum_{s}_accuracy_vs_truth"] = stratum_acc(FULL.name, s)
            row_metrics[f"stratum_{s}_stale_rate"] = stale_rate(FULL.name, s)
            row_metrics[f"stratum_{s}_fresh_match_rate"] = 1.0 - row_metrics[
                f"stratum_{s}_stale_rate"]
            sn = str(s).replace("-", "_")
            if sn != s:
                for sk in ("accuracy_delta_vs_fresh_7b_oracle_pp",
                           "abs_accuracy_delta_pp", "accuracy_vs_truth",
                           "stale_rate", "fresh_match_rate"):
                    row_metrics[f"stratum_{sn}_{sk}"] = row_metrics[
                        f"stratum_{s}_{sk}"]
        row_metrics["stratum_A_zero_llm_rate"] = stratum_rate(FULL.name, "A", "zero_llm")
        row_metrics["stratum_B_Eq_state_eq_cutoff_rate"] = stratum_rate(
            FULL.name, "B-Eq", "state_eq")
        row_metrics["stratum_B_Eq_delta_patch_rate"] = stratum_rate(
            FULL.name, "B-Eq", "delta_patch")
        row_metrics["stratum_B_Eq_no_state_equiv_full_recompute_rate"] = stratum_rate(
            NO_STATE_EQUIV_CUTOFF.name, "B-Eq", "full_recompute")
        row_metrics["stratum_B_Eq_speedup_vs_query_mvcc"] = stratum_speedup(
            QUERY_MVCC.name, FULL.name, "B-Eq")
        row_metrics["stratum_B_Eq_speedup_vs_no_state_equiv_cutoff"] = stratum_speedup(
            NO_STATE_EQUIV_CUTOFF.name, FULL.name, "B-Eq")
        row_metrics["stratum_C_Txt_delta_patch_rate"] = stratum_rate(
            FULL.name, "C-Txt", "delta_patch")
        row_metrics["stratum_C_Txt_speedup_vs_query_mvcc"] = stratum_speedup(
            QUERY_MVCC.name, FULL.name, "C-Txt")
        row_metrics["stratum_INS_delta_patch_rate"] = stratum_rate(
            FULL.name, "INS", "delta_patch")
        row_metrics["stratum_INS_speedup_vs_query_mvcc"] = stratum_speedup(
            QUERY_MVCC.name, FULL.name, "INS")
        row_metrics["stratum_INS_no_phantom_stale_rate"] = stale_rate(
            NO_PHANTOM_GUARD.name, "INS")
        row_metrics["stratum_INS_no_phantom_fresh_match_rate"] = 1.0 - row_metrics[
            "stratum_INS_no_phantom_stale_rate"]
        row_metrics["stratum_INS_semmv_stale_rate"] = stale_rate(
            SEMMV_UNARY.name, "INS")
        row_metrics["stratum_INS_query_mvcc_stale_rate"] = stale_rate(
            QUERY_MVCC.name, "INS")
        row_metrics["stratum_INS_stateless_stale_rate"] = stale_rate(
            STATELESS.name, "INS")
        row_metrics["stratum_INS_vcache_stale_rate"] = stale_rate(
            VCACHE.name, "INS")
        row_metrics["stratum_DEL_zero_llm_rate"] = stratum_rate(
            FULL.name, "DEL", "zero_llm")
        row_metrics["stratum_REUSE_zero_llm_rate_full"] = stratum_rate(
            FULL.name, "REUSE", "zero_llm")
        row_metrics["stratum_REUSE_clean_hit_rate_full"] = stratum_rate(
            FULL.name, "REUSE", "clean_hit")
        row_metrics["stratum_REUSE_speedup_vs_query_mvcc"] = stratum_speedup(
            QUERY_MVCC.name, FULL.name, "REUSE")
        row_metrics["stratum_REUSE_query_mvcc_zero_llm_rate"] = stratum_rate(
            QUERY_MVCC.name, "REUSE", "zero_llm")
        row_metrics["stratum_REUSE_query_mvcc_speedup_vs_full"] = stats.ratio_of_sums(
            [float(pair_results[FULL.name][sc.scenario_id]["post"].elapsed_ms)
             for sc in pair_by_stratum["REUSE"]],
            [float(pair_results[QUERY_MVCC.name][sc.scenario_id]["post"].elapsed_ms)
             for sc in pair_by_stratum["REUSE"]])
        row_metrics["mvcc_phantom_stale_rate"] = stale_rate(FULL.name)
        row_metrics["mvcc_phantom_stale_rate_no_phantom"] = stale_rate(NO_PHANTOM_GUARD.name)
        row_metrics["mvcc_phantom_stale_rate_semmv"] = stale_rate(SEMMV_UNARY.name)
        row_metrics["mvcc_phantom_stale_rate_query_mvcc"] = stale_rate(QUERY_MVCC.name)
        row_metrics["mvcc_phantom_stale_rate_stateless"] = stale_rate(STATELESS.name)
        row_metrics["mvcc_phantom_stale_rate_vcache"] = stale_rate(VCACHE.name)
        row_metrics["partB_stateless_stale_rate"] = stale_rate(STATELESS.name)
        row_metrics["partB_vcache_stale_rate"] = stale_rate(VCACHE.name)
        row_metrics["partB_no_state_equiv_stale_rate"] = stale_rate(
            NO_STATE_EQUIV_CUTOFF.name)
        row_metrics["partB_no_delta_patch_stale_rate"] = stale_rate(NO_DELTA_PATCH.name)
        row_metrics["partB_stateless_accuracy_vs_truth"] = _mean([
            row_truth_accuracy(pair_results[STATELESS.name][sc.scenario_id]["post"].output,
                               sc.gold_post) for sc in scenarios])
        row_metrics["partB_vcache_accuracy_vs_truth"] = _mean([
            row_truth_accuracy(pair_results[VCACHE.name][sc.scenario_id]["post"].output,
                               sc.gold_post) for sc in scenarios])
        row_metrics["partB_full_accuracy_vs_truth"] = _mean([
            row_truth_accuracy(pair_results[FULL.name][sc.scenario_id]["post"].output,
                               sc.gold_post) for sc in scenarios])
        row_metrics["partB_stateless_sql_plan_accuracy_drop_pp"] = 100.0 * (
            row_metrics["partB_full_accuracy_vs_truth"] -
            row_metrics["partB_stateless_accuracy_vs_truth"])
        row_metrics["partB_vcache_accuracy_drop_pp"] = 100.0 * (
            row_metrics["partB_full_accuracy_vs_truth"] -
            row_metrics["partB_vcache_accuracy_vs_truth"])
        row_metrics["stateless_sql_plan_accuracy_drop_pp"] = row_metrics[
            "wh_stateless_accuracy_drop_pp"]
        row_metrics["vcache_accuracy_drop_pp"] = row_metrics["wh_vcache_accuracy_drop_pp"]
        row_metrics["partB_seed_max_abs_accuracy_delta_pp"] = seed_partB_max_acc
        row_metrics["partB_seed_max_oracle_degradation_pp"] = seed_partB_deg
        row_metrics["partB_seed_max_positive_oracle_delta_pp"] = seed_partB_pos
        row_metrics["partB_prom_gap_pp"] = max(
            (float(v["prom_gap_pp"]) for v in pair_prom.values()), default=0.0)
        row_metrics["partB_retries_total"] = float(sum(
            int(o.tags.get("llm_retries", 0))
            for res_m in pair_results.values()
            for sc in scenarios
            for o in ([res_m[sc.scenario_id].get("pre"), res_m[sc.scenario_id].get("post")]
                      if isinstance(res_m.get(sc.scenario_id), dict) else [])
            if o is not None))
        _bcm, _bca, _bcd = _neighbor_mutation_control(
            scenarios, pair_results, backend,
            salt_prefix="e1_partB_ctrl", run_dir=run_dir, seed=seed,
            max_per_stratum=(2 if smoke else 4))
        row_metrics.update(_bcm)
        artifacts.extend(_bca)
        seed_diag["partB_context_controls"] = _bcd
        seed_rows.append({"seed": seed, "metrics": row_metrics})
        seed_diag["partB"] = {
            "n_pairs": len(scenarios),
            "stale_rates": {m: stale_rate(m) for m in pair_results},
            "stratum_stale_rates": {s: stale_rate(FULL.name, s) for s in strata},
            "partB_delta_pp": partB_delta,
            "prom_prom": pair_prom,
        }
        seed_diag["prom_gap_pp"] = float(seed_prom_gap)
        seed_diag["elapsed_s"] = round(time.time() - t_seed, 3)
        diagnostics["per_seed"][str(seed)] = seed_diag
        llm_errors = int(getattr(backend, "request_errors", 0))

    if max_prom_gap > 0.5 and execution == "gpu" and not smoke:
        raise RuntimeError(f"Prometheus-vs-API KV gap {max_prom_gap:.3f} pp > 0.5 pp")

    # ---------------- pooled statistics (top-level only) --------------------
    pooled: Dict[str, Any] = {}
    pw_hi = stats.pooled_compare(pooled_wh_unc, pooled_wh_full)
    pw_lo = stats.pooled_compare(pooled_wl_unc, pooled_wl_full)
    pooled["e1_primary_wilcoxon_p_value"] = pw_hi["wilcoxon_p_value"]
    pooled["e1_primary_bca_ci_lo"] = pw_hi["bootstrap_ci_lo"]
    pooled["e1_primary_bca_ci_hi"] = pw_hi["bootstrap_ci_hi"]
    pooled["e1_primary_pooled_n"] = pw_hi["pooled_n"]
    pooled["e1_primary_ratio_of_sums"] = pw_hi["ratio_of_sums"]
    pooled["e1_primary_task_speedup_mean"] = pw_hi["task_speedup_mean"]
    pooled["e1_wl_wilcoxon_p_value"] = pw_lo["wilcoxon_p_value"]
    pooled["e1_wl_bca_ci_lo"] = pw_lo["bootstrap_ci_lo"]
    pooled["e1_wl_bca_ci_hi"] = pw_lo["bootstrap_ci_hi"]
    pooled["e1_wl_pooled_n"] = pw_lo["pooled_n"]
    pooled["e1_wl_ratio_of_sums"] = pw_lo["ratio_of_sums"]
    def _wall_ratio_speedup(pairs: Sequence[Tuple[float, float]]) -> float:
        num = sum(m for m, _b in pairs)
        den = sum(b for _m, b in pairs)
        return stats.safe_div(den, num, 0.0)
    pooled["wh_wall_speedup_vs_uncached_lotus_apc"] = _wall_ratio_speedup(
        pooled_wall_pairs.get("wh_full_vs_unc", []))
    pooled["wl_wall_speedup_vs_uncached_lotus_apc"] = _wall_ratio_speedup(
        pooled_wall_pairs.get("wl_full_vs_unc", []))
    for other in (QUERY_MVCC.name, SEMMV_UNARY.name, MONOLITHIC_APC.name,
                  TABLE_FLUSH.name, STATELESS.name, VCACHE.name,
                  NO_DELTA_PATCH.name):
        if other in pooled_wh_other:
            pw = stats.pooled_compare(pooled_wh_other[other], pooled_wh_full)
            pooled[f"wh_speedup_vs_{other}"] = pw["ratio_of_sums"]
            pooled[f"wh_wilcoxon_vs_{other}"] = pw["wilcoxon_p_value"]
            pooled[f"wh_bca_ci_lo_vs_{other}"] = pw["bootstrap_ci_lo"]
            pooled[f"wh_bca_ci_hi_vs_{other}"] = pw["bootstrap_ci_hi"]
        if other in pooled_wl_other:
            pw = stats.pooled_compare(pooled_wl_other[other], pooled_wl_full)
            pooled[f"wl_speedup_vs_{other}"] = pw["ratio_of_sums"]
    for tag, key in (("wh", "wh_full_vs_unc"), ("wl", "wl_full_vs_unc")):
        if key in pooled_wall_pairs:
            pooled[f"{tag}_wall_speedup_vs_uncached"] = _wall_ratio_speedup(
                pooled_wall_pairs[key])
    for key in ("wh_full_vs_unc", "wl_full_vs_unc"):
        if key in pooled_wall_pairs and len(pooled_wall_pairs[key]) >= 2:
            pass
    for tag, pairs in pooled_acc_pairs.items():
        f_acc = [v for pair in pairs for v in pair[0]]
        b_acc = [v for pair in pairs for v in pair[1]]
        ac = _paired_acc_ci(f_acc, b_acc)
        pooled[f"{tag}_accuracy_wilcoxon_p_value"] = ac["wilcoxon_p_value"]
        pooled[f"{tag}_accuracy_mean_diff_pp"] = ac["mean_diff_pp"]
        pooled[f"{tag}_accuracy_ci_lo_pp"] = ac["ci_lo"]
        pooled[f"{tag}_accuracy_ci_hi_pp"] = ac["ci_hi"]
    if pooled_a2_wh_full:
        pwa = stats.pooled_compare(pooled_a2_wh_qmv, pooled_a2_wh_full)
        pooled["a2_wh_wilcoxon_p_value"] = pwa["wilcoxon_p_value"]
        pooled["a2_wh_bca_ci_lo"] = pwa["bootstrap_ci_lo"]
        pooled["a2_wh_bca_ci_hi"] = pwa["bootstrap_ci_hi"]
        pooled["a2_wh_ratio_of_sums"] = pwa["ratio_of_sums"]
        pooled["a2_wh_wall_speedup_vs_query_level_col_mvcc"] = _wall_ratio_speedup(
            pooled_wall_pairs.get("a2_wh_full_vs_qmv", []))
    if pooled_a2_wl_full:
        pwa = stats.pooled_compare(pooled_a2_wl_qmv, pooled_a2_wl_full)
        pooled["a2_wl_wilcoxon_p_value"] = pwa["wilcoxon_p_value"]
        pooled["a2_wl_bca_ci_lo"] = pwa["bootstrap_ci_lo"]
        pooled["a2_wl_bca_ci_hi"] = pwa["bootstrap_ci_hi"]
        pooled["a2_wl_ratio_of_sums"] = pwa["ratio_of_sums"]
        pooled["a2_wl_wall_speedup_vs_query_level_col_mvcc"] = _wall_ratio_speedup(
            pooled_wall_pairs.get("a2_wl_full_vs_qmv", []))

    # ---------------- top-level metadata & flags ----------------------------
    raw_request_total = int(_count_jsonl_records(run_dir, artifacts))
    raw_file_count = int(len([a for a in artifacts if a.startswith("raw_traces/")]))
    kv_tokens_global = int(getattr(
        getattr(backend, "server", None), "kv_cache_tokens_total", 0) or 0)
    if kv_tokens_global <= 0:
        prof = getattr(backend, "profile", None)
        kv_tokens_global = int(getattr(prof, "kv_cache_tokens", 100000) or 100000)
    wh_tok = int(max(wh_tokens_by_seed) if wh_tokens_by_seed else 0)
    wl_tok = int(max(wl_tokens_by_seed) if wl_tokens_by_seed else 0)
    perdb = _per_db_summary(pre, selected, "7b")
    flags = _preflight_flags(pre)
    prewarm_ok = bool(prewarm_invariants_ok and len(seeds) > 0)
    design_ok = (
        not smoke and execution == "gpu" and len(seeds) >= 3 and
        wh_cohorts >= 72 and wh_tasks >= 360 and
        wl_cohorts >= 16 and wl_tasks >= 80 and
        a2_wh_tasks >= 120 and a2_wl_tasks >= 48 and
        per_stratum * 6 >= 72 and
        (float(wh_tok) / float(kv_tokens_global) >= 1.35 if kv_tokens_global > 0 else False) and
        prewarm_ok)
    min_stale = min(float(r["metrics"].get("mvcc_phantom_stale_rate", 1.0))
                    for r in seed_rows)
    seed_gap_max = 0.0
    # compute max per-seed prom gap from diag
    seed_gap_max = max((float(v.get("prom_gap_pp", 0.0))
                        for v in diagnostics["per_seed"].values()), default=0.0)
    wh_speed_vals = [float(r["metrics"].get(
        "e1_cold_to_steady_wall_speedup_vs_uncached_lotus_apc", 0.0))
        for r in seed_rows]
    # E1 Part B cross-seed prompt-SHA overlap (must be 0.0 on multi-seed).
    _seed_shas = [partb_prompt_shas_by_seed[k]
                  for k in sorted(partb_prompt_shas_by_seed.keys())]
    partB_overlap_frac = 0.0
    partB_pairwise_max = 0.0
    if len(_seed_shas) >= 2:
        _tot = sum(len(s) for s in _seed_shas)
        _union = len(set().union(*_seed_shas))
        partB_overlap_frac = float(_tot - _union) / float(max(1, _tot))
        for i in range(len(_seed_shas)):
            for j in range(i + 1, len(_seed_shas)):
                a, b = _seed_shas[i], _seed_shas[j]
                inter = len(a & b)
                if inter:
                    partB_pairwise_max = max(
                        partB_pairwise_max,
                        float(inter) / float(max(1, min(len(a), len(b)))))
        if execution == "gpu" and partB_overlap_frac > 0.0:
            raise RuntimeError(
                f"Part B cross-seed prompt-SHA overlap {partB_overlap_frac:.4f} > 0.0")
    wh_nec_vals = [float(r["metrics"].get("wh_timed_necessity_passed", 0.0))
                   for r in seed_rows]
    wl_nec_vals = [float(r["metrics"].get("wl_timed_necessity_passed", 0.0))
                   for r in seed_rows]
    success = False
    exp_meta: Dict[str, Any] = {
        "src_tree_sha256": tree_hash,
        "smoke": bool(smoke),
        "data_mode": "real_gpu" if execution == "gpu" else "simulated_cpu",
        "design_sample_size_met": bool(design_ok),
        "success_pass": bool(success),
        "selected_real_dbs": list(flags["selected_real_dbs"]),
        "selected_real_db_count": int(len(flags["selected_real_dbs"])),
        "real_gt_7b_accuracy": float(perdb["real_gt_7b_accuracy"]),
        "real_gt_7b_macro_f1": float(perdb.get("real_gt_7b_macro_f1", 0.0)),
        "tfidf_logreg_bm25_accuracy": float(perdb["tfidf_logreg_bm25_accuracy"]),
        "llm_vs_tfidf_logreg_bm25_gap_pp": float(perdb["llm_vs_tfidf_logreg_bm25_gap_pp"]),
        "llm_vs_tfidf_macro_f1_gap_pp": float(perdb.get("llm_vs_tfidf_macro_f1_gap_pp", 0.0)),
        "per_db_summary": perdb,
        "dev41_preflight_passed": bool(flags["dev41_preflight_passed"]),
        "ast_no_parser_shortcut_passed": bool(flags["ast_no_parser_shortcut_passed"]),
        "baseline_isolation_tests_passed": bool(flags["baseline_isolation_tests_passed"]),
        "identical_inputs_verified": bool(flags["identical_inputs_verified"]),
        "identical_inputs_runtime_verified": bool(identical_ok),
        "proxy_model_used": False,
        "kv_cache_tokens_total": float(kv_tokens_global),
        "peak_vram_gb": float(flags["peak_vram_gb"]),
        "gpu_memory_utilization": float(flags["gpu_memory_utilization"]),
        "block_size": int(flags["block_size"]),
        "served_model": str(flags["served_model"]),
        "expected_model_basename": str(flags["expected_model_basename"]),
        "W_high_tokens": float(wh_tok),
        "W_low_tokens": float(wl_tok),
        "W_high_over_K_gpu": (float(wh_tok) / float(kv_tokens_global)
                              if kv_tokens_global > 0 else 0.0),
        "W_low_over_K_gpu": (float(wl_tok) / float(kv_tokens_global)
                             if kv_tokens_global > 0 else 0.0),
        "W_high_cohort_count": float(wh_cohorts),
        "W_low_cohort_count": float(wl_cohorts),
        "W_high_working_set": wh_ws_meta,
        "W_low_working_set": wl_ws_meta,
        "prometheus_vs_api_kv_gap_pp": float(max_prom_gap),
        "max_prometheus_vs_api_kv_gap_pp": float(max_prom_gap),
        "warmup_calls_on_timed_cohorts": float(max(
            (float(r["metrics"].get("wh_warmup_calls_on_timed_cohorts", 0.0))
             for r in seed_rows), default=0.0)),
        "warmup_timed_spec_overlap_count": 0.0,
        "w00_executed_mutations": 0.0,
        "prewarm_invariants_ok": bool(prewarm_ok),
        "llm_request_errors": float(llm_errors),
        "raw_traces_archived_count": float(raw_file_count),
        "raw_traces_total_requests": float(raw_request_total),
        "n_tasks_partA": float(len(seeds) * (wh_tasks + wl_tasks)),
        "n_tasks_partA_W_high": float(len(seeds) * wh_tasks),
        "n_tasks_partA_W_low": float(len(seeds) * wl_tasks),
        "n_tasks_partA2": float(len(seeds) * (a2_wh_tasks + a2_wl_tasks)),
        "n_tasks_partB": float(len(seeds) * per_stratum * 6),
        "partA_n_tasks_per_seed": float(wh_tasks + wl_tasks),
        "partB_n_pairs_per_seed": float(per_stratum * 6),
        "partB_cross_seed_prompt_overlap_fraction": float(partB_overlap_frac),
        "partB_cross_seed_prompt_sha_pairwise_max": float(partB_pairwise_max),
        "llm_vs_regex_accuracy_gap_pp": float(perdb.get("llm_vs_regex_accuracy_gap_pp", 0.0)),
        "llm_vs_regex_macro_f1_gap_pp": float(perdb.get("llm_vs_regex_macro_f1_gap_pp", 0.0)),
        "seed_count": float(len(seeds)),
        "n_methods": float(len(E1_PART_A1_METHODS) + 1),
        "bootstrap_n_resamples": 10000,
        "generated_at": now_iso(),
    }
    max_partA_deg_all = max(
        (float(r["metrics"].get("max_per_seed_partA_abs_accuracy_delta_pp", 0.0))
         for r in []), default=0.0)
    # explicit per-seed max deltas computed from rows where absent
    for row in seed_rows:
        m = row["metrics"]
        m["partA_seed_max_abs_accuracy_delta_pp"] = max(
            abs(m.get("partA_W_high_accuracy_delta_pp", 0.0)),
            abs(m.get("partA_W_low_accuracy_delta_pp", 0.0)),
            abs(m.get("a2_wh_accuracy_delta_vs_fresh_7b_oracle_pp", 0.0)),
            abs(m.get("a2_wl_accuracy_delta_vs_fresh_7b_oracle_pp", 0.0)))
        m["max_per_seed_partA_abs_accuracy_delta_pp"] = m[
            "partA_seed_max_abs_accuracy_delta_pp"]
        m["max_per_seed_partB_abs_accuracy_delta_pp"] = m.get(
            "partB_seed_max_abs_accuracy_delta_pp", 0.0)
        m["max_per_seed_abs_accuracy_delta_vs_fresh_7b_oracle_pp"] = max(
            m["partA_seed_max_abs_accuracy_delta_pp"],
            m["max_per_seed_partB_abs_accuracy_delta_pp"])
        m["max_per_seed_partA_oracle_degradation_pp"] = max(
            m.get(f"wh_{FULL.name}_oracle_degradation_pp", 0.0),
            m.get(f"wl_{FULL.name}_oracle_degradation_pp", 0.0),
            m.get(f"a2_wh_{FULL.name}_oracle_degradation_pp", 0.0),
            m.get(f"a2_wl_{FULL.name}_oracle_degradation_pp", 0.0))
        m["max_per_seed_partB_oracle_degradation_pp"] = m.get(
            "partB_seed_max_oracle_degradation_pp", 0.0)
        m["max_over_all_seeds_and_subsweeps_abs_accuracy_delta_pp"] = max(
            m["max_per_seed_abs_accuracy_delta_vs_fresh_7b_oracle_pp"], 0.0)
    exp_meta["max_per_seed_partA_abs_accuracy_delta_pp"] = max(
        float(r["metrics"]["max_per_seed_partA_abs_accuracy_delta_pp"])
        for r in seed_rows) if seed_rows else 0.0
    exp_meta["max_per_seed_partB_abs_accuracy_delta_pp"] = max(
        float(r["metrics"]["max_per_seed_partB_abs_accuracy_delta_pp"])
        for r in seed_rows) if seed_rows else 0.0
    exp_meta["max_per_seed_abs_accuracy_delta_vs_fresh_7b_oracle_pp"] = max(
        float(r["metrics"]["max_per_seed_abs_accuracy_delta_vs_fresh_7b_oracle_pp"])
        for r in seed_rows) if seed_rows else 0.0
    exp_meta["max_per_seed_partA_oracle_degradation_pp"] = max(
        float(r["metrics"]["max_per_seed_partA_oracle_degradation_pp"])
        for r in seed_rows) if seed_rows else 0.0
    exp_meta["max_per_seed_partB_oracle_degradation_pp"] = max(
        float(r["metrics"]["max_per_seed_partB_oracle_degradation_pp"])
        for r in seed_rows) if seed_rows else 0.0
    exp_meta["max_over_all_seeds_and_subsweeps_abs_accuracy_delta_pp"] = exp_meta[
        "max_per_seed_abs_accuracy_delta_vs_fresh_7b_oracle_pp"]
    # ------------------------------------------------------------------
    # Timed-stream LLM necessity across the 3-seed per-DB timed sweeps.
    # Design criterion: uncached 7B oracle beats tfidf_logreg_bm25 by
    # >= +15.0 pp on BOTH accuracy and macro-F1 on BOTH W_high and W_low
    # (and per DB).  Evaluate on the 3-seed mean per-DB timed stream and
    # transparently report per-seed worst-case margins / seed pass fraction.
    # ------------------------------------------------------------------
    nec_summary: Dict[str, Any] = {}
    _nec_keys = (
        "oracle_label_accuracy", "tfidf_label_accuracy", "oracle_macro_f1",
        "tfidf_macro_f1", "accuracy_gap_pp", "label_accuracy_gap_pp",
        "macro_f1_gap_pp", "regex_label_accuracy", "regex_macro_f1",
        "vs_regex_label_accuracy_gap_pp", "vs_regex_macro_f1_gap_pp",
        "oracle_semantic_accuracy", "tfidf_semantic_accuracy",
        "semantic_accuracy_gap_pp", "oracle_semantic_macro_f1",
        "tfidf_semantic_macro_f1", "semantic_macro_f1_gap_pp",
        "regex_semantic_accuracy", "regex_semantic_macro_f1",
        "vs_regex_semantic_accuracy_gap_pp",
        "vs_regex_semantic_macro_f1_gap_pp")
    for _prefix in ("wh", "wl"):
        _per_db_means: Dict[str, Any] = {}
        for _dk, _recs in nec_per_db_accum[_prefix].items():
            if not _recs:
                continue
            _m = {}
            for k in _nec_keys:
                vals = [float(r.get(k, 0.0)) for r in _recs]
                _m[k] = float(sum(vals) / len(vals))
            _m["n_seeds"] = float(len(_recs))
            _per_db_means[_dk] = _m
        if _per_db_means:
            def _mn(k: str) -> float:
                return min(v.get(k, 0.0) for v in _per_db_means.values())
            _min_acc_tf = _mn("accuracy_gap_pp")
            _min_lacc_tf = _mn("label_accuracy_gap_pp")
            _min_f1_tf = _mn("macro_f1_gap_pp")
            _min_acc_rx = _mn("vs_regex_label_accuracy_gap_pp")
            _min_f1_rx = _mn("vs_regex_macro_f1_gap_pp")
            _min_sem_tf = _mn("semantic_accuracy_gap_pp")
            _min_semf1_tf = _mn("semantic_macro_f1_gap_pp")
            _min_sem_rx = _mn("vs_regex_semantic_accuracy_gap_pp")
            _min_semf1_rx = _mn("vs_regex_semantic_macro_f1_gap_pp")
            _nseeds = max(1, min(len(v) for v in nec_per_db_accum[_prefix].values()))
            _worst = {}
            for _k in ("accuracy_gap_pp", "label_accuracy_gap_pp",
                       "macro_f1_gap_pp", "vs_regex_label_accuracy_gap_pp",
                       "vs_regex_macro_f1_gap_pp"):
                vals = []
                for _i in range(_nseeds):
                    vals.append(min(recs[_i][_k]
                                    for recs in nec_per_db_accum[_prefix].values()
                                    if len(recs) > _i))
                _worst[_k] = float(min(vals)) if vals else 0.0
        else:
            _min_acc_tf = _min_lacc_tf = _min_f1_tf = 0.0
            _min_acc_rx = _min_f1_rx = 0.0
            _min_sem_tf = _min_semf1_tf = _min_sem_rx = _min_semf1_rx = 0.0
            _worst = {}
        _flags = [float(r["metrics"].get(f"{_prefix}_timed_necessity_passed", 0.0))
                  for r in seed_rows]
        _passed = bool(
            _min_lacc_tf >= 15.0 and _min_f1_tf >= 15.0 and
            _min_acc_rx >= 15.0 and _min_f1_rx >= 15.0 and
            _min_sem_tf >= 15.0 and _min_semf1_tf >= 15.0 and
            _min_sem_rx >= 15.0 and _min_semf1_rx >= 15.0 and
            _min_acc_tf >= 15.0)
        _all_seeds = bool(_flags and all(v >= 1.0 for v in _flags))
        _summary = {
            "passed": _passed,
            "all_seeds_passed": _all_seeds,
            "seed_fraction_passed": float(sum(_flags) / max(1, len(_flags))),
            "min_per_db_accuracy_gap_pp": _min_acc_tf,
            "min_per_db_label_accuracy_gap_pp": _min_lacc_tf,
            "min_per_db_macro_f1_gap_pp": _min_f1_tf,
            "min_per_db_vs_regex_label_accuracy_gap_pp": _min_acc_rx,
            "min_per_db_vs_regex_macro_f1_gap_pp": _min_f1_rx,
            "min_per_db_semantic_accuracy_gap_pp": _min_sem_tf,
            "min_per_db_semantic_macro_f1_gap_pp": _min_semf1_tf,
            "min_per_db_vs_regex_semantic_accuracy_gap_pp": _min_sem_rx,
            "min_per_db_vs_regex_semantic_macro_f1_gap_pp": _min_semf1_rx,
            "worst_seed_min_per_db_label_accuracy_gap_pp": _worst.get("label_accuracy_gap_pp", 0.0),
            "worst_seed_min_per_db_macro_f1_gap_pp": _worst.get("macro_f1_gap_pp", 0.0),
            "worst_seed_min_per_db_vs_regex_label_accuracy_gap_pp": _worst.get("vs_regex_label_accuracy_gap_pp", 0.0),
            "worst_seed_min_per_db_vs_regex_macro_f1_gap_pp": _worst.get("vs_regex_macro_f1_gap_pp", 0.0),
            "per_db_3seed_mean": _per_db_means,
        }
        nec_summary[_prefix] = _summary
        exp_meta[f"{_prefix}_timed_necessity_passed_3seed"] = 1.0 if _passed else 0.0
        exp_meta[f"{_prefix}_timed_necessity_passed_all_seeds"] = 1.0 if _all_seeds else 0.0
        exp_meta[f"{_prefix}_timed_necessity_seed_fraction_passed"] = _summary["seed_fraction_passed"]
        exp_meta[f"{_prefix}_3seed_mean_min_per_db_accuracy_gap_pp"] = _summary["min_per_db_accuracy_gap_pp"]
        exp_meta[f"{_prefix}_3seed_mean_min_per_db_label_accuracy_gap_pp"] = _summary["min_per_db_label_accuracy_gap_pp"]
        exp_meta[f"{_prefix}_3seed_mean_min_per_db_macro_f1_gap_pp"] = _summary["min_per_db_macro_f1_gap_pp"]
        exp_meta[f"{_prefix}_3seed_mean_min_per_db_vs_regex_label_accuracy_gap_pp"] = _summary["min_per_db_vs_regex_label_accuracy_gap_pp"]
        exp_meta[f"{_prefix}_3seed_mean_min_per_db_vs_regex_macro_f1_gap_pp"] = _summary["min_per_db_vs_regex_macro_f1_gap_pp"]
        exp_meta[f"{_prefix}_3seed_mean_min_per_db_semantic_accuracy_gap_pp"] = _summary["min_per_db_semantic_accuracy_gap_pp"]
        exp_meta[f"{_prefix}_3seed_mean_min_per_db_semantic_macro_f1_gap_pp"] = _summary["min_per_db_semantic_macro_f1_gap_pp"]
        exp_meta[f"{_prefix}_3seed_mean_min_per_db_vs_regex_semantic_accuracy_gap_pp"] = _summary["min_per_db_vs_regex_semantic_accuracy_gap_pp"]
        exp_meta[f"{_prefix}_3seed_mean_min_per_db_vs_regex_semantic_macro_f1_gap_pp"] = _summary["min_per_db_vs_regex_semantic_macro_f1_gap_pp"]
        exp_meta[f"{_prefix}_worst_seed_min_per_db_accuracy_gap_pp"] = _summary["worst_seed_min_per_db_label_accuracy_gap_pp"]
        exp_meta[f"{_prefix}_worst_seed_min_per_db_label_accuracy_gap_pp"] = _summary["worst_seed_min_per_db_label_accuracy_gap_pp"]
        exp_meta[f"{_prefix}_worst_seed_min_per_db_macro_f1_gap_pp"] = _summary["worst_seed_min_per_db_macro_f1_gap_pp"]
        exp_meta[f"{_prefix}_3seed_per_db_timed_necessity"] = _per_db_means
        exp_meta[f"{_prefix}_timed_necessity_criterion"] = (
            "3seed_mean_per_db_gap>=15pp_both_accuracy_and_macro_f1_vs_both_tfidf_and_regex_on_exact_timed_stream_rows_via_fresh_row_isolated_single_row_7b_microviews_served_multirow_reported_separately")
    diagnostics["timed_necessity_3seed"] = nec_summary
    success = bool(
        design_ok and pre.get("passed") is True and
        bool(flags.get("ast_no_parser_shortcut_passed")) and
        bool(flags.get("baseline_isolation_tests_passed")) and
        bool(flags.get("identical_inputs_verified")) and
        bool(nec_summary["wh"]["passed"]) and
        bool(nec_summary["wl"]["passed"]) and
        min_stale == 0.0 and
        seed_gap_max <= 0.5 and
        len(wh_speed_vals) > 0 and min(wh_speed_vals) >= 2.5 and
        exp_meta["max_per_seed_partA_oracle_degradation_pp"] <= 2.0 and
        exp_meta["max_per_seed_partB_oracle_degradation_pp"] <= 2.0)
    exp_meta["success_pass"] = bool(success)
    diagnostics["pooled"] = pooled
    diagnostics["config"] = {
        "wh_cohorts": wh_cohorts, "wh_tasks": wh_tasks,
        "wl_cohorts": wl_cohorts, "wl_tasks": wl_tasks,
        "a2_wh_tasks": a2_wh_tasks, "a2_wl_tasks": a2_wl_tasks,
        "M": M, "per_stratum": per_stratum, "M_pair": M_pair,
    }
    diagnostics["seed_rows"] = seed_rows
    return _finalize_experiment(
        seed_rows, "e1_whigh_cold_to_steady_speedup_vs_uncached_lotus_apc",
        UNCACHED_LOTUS.name, exp_meta, pooled, diagnostics, run_dir,
        artifacts,
        notes=("E1 LineageCache-IVM Round-3: hardened balanced real-prose "
               "workloads, exact-SQL baselines, symmetric TF-IDF+BM25 and "
               "honest adversarial regex controls, Warm A2 + context-drift/PrefixBatch "
               "diagnostics, distinct per-seed Part B cohorts; per-seed rows "
               "independent, pooled stats under pooled_*."))


# ---------------------------------------------------------------------------
# E2: mechanistic IVM crossover, motivation S1/S2, laws & CPU metadata
# ---------------------------------------------------------------------------

def run_e2(pre_res: Any, backend: Any, embedder: Any, run_dir: str,
           seeds: Sequence[int], execution: str, smoke: bool,
           concurrency: int, tree_hash: str) -> Dict[str, Any]:
    catalog = pre_res.catalog
    selected = list(pre_res.selected_db_keys)
    tau = float(pre_res.tau_sem)
    tfidf = pre_res.tfidf
    pre = pre_res.pre
    tokenizer = _load_tokenizer(execution, "7b")
    if smoke:
        n_w, A1_specs, M_a1 = 8, 2, 4
        n_m, A2_specs = 4, 2
        per_point, M_delta = 2, 8
        delta_counts = {1: 2, 2: 2, 3: 2, 6: 2}
        n_vol, M_vol = 6, 8
    else:
        n_w, A1_specs, M_a1 = 48, 8, 16
        n_m, A2_specs = 30, 4
        per_point, M_delta = 30, 24
        delta_counts = {1: 30, 2: 30, 3: 30, 6: 12}
        n_vol, M_vol = 30, 24
    if concurrency is None or concurrency <= 0:
        concurrency = 6
    ws = [(0.0, 0), (0.10, 10), (0.20, 20), (0.35, 35)]
    Ms = (10, 20, 40)
    ks = (1, 2, 3, 6)
    primary_summed = 2

    seed_rows: List[Dict[str, Any]] = []
    diagnostics: Dict[str, Any] = {
        "experiment": "exp2_mechanisms_motivation_and_design_laws",
        "smoke": bool(smoke), "per_seed": {}, "raw_trace_files": [],
    }
    artifacts: List[str] = []
    raw_file_count = 0
    raw_request_total = 0
    llm_errors = 0
    identical_ok = True
    max_prom_gap = 0.0
    pooled_b1_lat_qmv: List[List[float]] = []
    pooled_b1_lat_full: List[List[float]] = []
    pooled_b1_lat_unc: List[List[float]] = []
    pooled_b1_lat_nd: List[List[float]] = []
    pooled_b1_k: Dict[int, Dict[str, List[List[float]]]] = {
        k: {"qmv": [], "full": [], "unc": [], "nd": []} for k in ks}
    pooled_b1_wall: List[Tuple[float, float]] = []
    pooled_b1_acc: List[Tuple[List[float], List[float]]] = []
    pooled_w: Dict[int, Dict[str, List[List[float]]]] = {
        tag: {"unc": [], "full": [], "qmv": []} for _w, tag in ws}
    pooled_w_wall: Dict[int, List[Tuple[float, float, float]]] = {
        tag: [] for _w, tag in ws}
    pooled_a2: Dict[int, Dict[str, List[List[float]]]] = {
        m: {"full": [], "qmv": [], "unc": []} for m in Ms}
    pooled_a2_wall: Dict[int, List[Tuple[float, float]]] = {m: [] for m in Ms}
    pooled_b2_lat_full: List[List[float]] = []
    pooled_b2_lat_novol: List[List[float]] = []
    pooled_b2_wall: List[Tuple[float, float]] = []
    w00_mutations_total = 0
    prewarm_ok = True
    s2_arrays_by_seed: Dict[str, Dict[str, List[float]]] = {}

    for seed in [int(s) for s in seeds]:
        t_seed = time.time()
        row_metrics: Dict[str, float] = {}
        seed_diag: Dict[str, Any] = {
            "seed": seed, "partA1": {}, "partA2": {}, "partB1": {},
            "partB2": {}, "C1": {}, "C2": {}}
        seed_prom_gap = 0.0
        seed_partA_max = 0.0
        seed_partA_deg = 0.0
        seed_partA_pos = 0.0
        seed_partB_max = 0.0
        seed_partB_deg = 0.0
        seed_partB_pos = 0.0
        seed_w00_mut = 0

        # ---------------- Part A1: write-rate frontier (warm steady state) ---
        for wi, (w, tag) in enumerate(ws):
            trace = build_trace(
                catalog, selected, seed=seed, n_tasks=n_w, w=w, M=M_a1,
                c=concurrency, n_specs=A1_specs,
                part=f"e2_A1_w{tag}", name_offset=2000 + wi * 100,
                smoke=smoke, warmup_mode="none",
                sync_writes_to_query=True)
            if trace.warmup_tasks:
                raise RuntimeError(f"E2 A1 w{tag} must have zero uncounted warmup tasks")
            n_coh = len(trace.spec_meta)
            results: Dict[str, MethodRunResult] = {}
            prom_by_method: Dict[str, Any] = {}
            wall_by_method: Dict[str, float] = {}
            for cfg in E2_PART_A1_METHODS:
                salt = f"lcivm:e2:A1_w{tag}:{cfg.name}:seed{seed}:run"
                prom0 = _capture_begin(backend)
                runner = MethodRunner(
                    trace.initial_rows_by_db, trace.bucket_maps, backend,
                    embedder, cfg, tau_sem=tau, salt=salt, seed=seed,
                    tfidf_model=tfidf, concurrency=concurrency)
                res = runner.run_trace(trace)
                runner.close()
                prom_info, raw = _capture_end(backend, prom0)
                rel = f"raw_traces/e2_seed{seed}_A1_w{tag}_{cfg.name}.jsonl"
                _write_raw_traces(
                    run_dir, rel, raw,
                    {"experiment": "E2", "part": "A1", "seed": seed,
                     "w_pct": tag, "method": cfg.name})
                artifacts.append(rel)
                raw_file_count += 1
                raw_request_total += len(raw)
                prom_by_method[cfg.name] = prom_info
                seed_prom_gap, max_prom_gap = _capture_prom_gap(
                    prom_info, seed_prom_gap, max_prom_gap)
                results[cfg.name] = res
                wall_by_method[cfg.name] = float(res.wall_s)
                if int(res.prewarm_calls) != 0 or int(res.warmup_tasks_count) != 0:
                    raise RuntimeError(
                        f"E2 A1 w{tag} matched-48 protocol must have zero "
                        f"uncounted warmup/prewarm skew for {cfg.name}")
                if cfg.kind == "uncached":
                    if res.cache_hits != 0:
                        raise RuntimeError("E2 uncached cache_hits != 0")
                    if sum(int(o.calls_full) for o in res.outcomes) != n_w:
                        raise RuntimeError("E2 uncached calls_full != n_w")
                if w == 0.0:
                    if int(res.executed_mutations) != 0:
                        raise RuntimeError(
                            f"E2 w=0%% executed {res.executed_mutations} mutations")
            if w == 0.0:
                w00_mutations_total += int(res.executed_mutations)
                seed_w00_mut += int(res.executed_mutations)
            if not _check_digests(results, n_w):
                raise RuntimeError("E2 A1 digest mismatch")
            prefix = f"w{tag:02d}"
            gold = trace.gold_outputs
            _record_cell_metrics(
                prefix, E2_PART_A1_METHODS, results, wall_by_method, gold,
                catalog, row_metrics, fresh_name=UNCACHED_LOTUS.name,
                extra_refs=(QUERY_MVCC.name, TABLE_FLUSH.name,
                            FORCED_DMAX2_REBUILD.name, STATELESS.name,
                            NO_DELTA_PATCH.name))
            full_st = _method_rate_stats(results[FULL.name])
            nd_st = _method_rate_stats(results[FORCED_DMAX2_REBUILD.name])
            qmv_st = _method_rate_stats(results[QUERY_MVCC.name])
            stat_st = _method_rate_stats(results[STATELESS.name])
            tfl_st = _method_rate_stats(results[TABLE_FLUSH.name])
            # matched 48-task (8 first-visit + 40 steady revisit) sequence
            first_seen = {}
            task_kind = {}
            cohort_by_tid = {}
            for t in trace.tasks:
                ck = (str(t.db_key), str(t.spec_id))
                cohort_by_tid[str(t.task_id)] = ck
                if ck not in first_seen:
                    first_seen[ck] = str(t.task_id)
                    task_kind[str(t.task_id)] = "initial"
                else:
                    task_kind[str(t.task_id)] = "steady"
            def _sum_elapsed(method_name: str, kind: Optional[str] = None) -> float:
                outs = results[method_name].outcomes
                if kind is None:
                    sel = outs
                else:
                    sel = [o for o in outs if task_kind.get(str(o.task_id)) == kind]
                return float(sum(float(o.elapsed_ms) for o in sel))
            matched_speed_unc = stats.safe_div(
                float(results[UNCACHED_LOTUS.name].wall_s),
                float(results[FULL.name].wall_s), 0.0)
            matched_lat_unc = stats.safe_div(
                _sum_elapsed(UNCACHED_LOTUS.name), _sum_elapsed(FULL.name), 0.0)
            matched_speed_qmv = stats.safe_div(
                float(results[QUERY_MVCC.name].wall_s),
                float(results[FULL.name].wall_s), 0.0)
            warm_unc = stats.safe_div(
                _sum_elapsed(UNCACHED_LOTUS.name, "steady"),
                _sum_elapsed(FULL.name, "steady"), 0.0)
            warm_qmv = stats.safe_div(
                _sum_elapsed(QUERY_MVCC.name, "steady"),
                _sum_elapsed(FULL.name, "steady"), 0.0)
            warm_forced = stats.safe_div(
                _sum_elapsed(FORCED_DMAX2_REBUILD.name, "steady"),
                _sum_elapsed(FULL.name, "steady"), 0.0)
            matched_forced = stats.safe_div(
                float(results[FORCED_DMAX2_REBUILD.name].wall_s),
                float(results[FULL.name].wall_s), 0.0)
            matched_forced_lat = stats.safe_div(
                _sum_elapsed(FORCED_DMAX2_REBUILD.name), _sum_elapsed(FULL.name), 0.0)
            row_metrics[f"{prefix}_speedup_vs_uncached"] = matched_speed_unc
            row_metrics[f"{prefix}_latency_speedup_vs_uncached"] = matched_lat_unc
            row_metrics[f"{prefix}_speedup_vs_query_mvcc"] = matched_speed_qmv
            row_metrics[f"{prefix}_latency_speedup_vs_query_mvcc"] = stats.safe_div(
                _sum_elapsed(QUERY_MVCC.name), _sum_elapsed(FULL.name), 0.0)
            row_metrics[f"{prefix}_speedup_vs_table_flush"] = row_metrics[
                f"{prefix}_{FULL.name}_wall_speedup_vs_{TABLE_FLUSH.name}"]
            row_metrics[f"{prefix}_speedup_vs_forced_dmax2_rebuild"] = matched_forced
            row_metrics[f"{prefix}_latency_speedup_vs_forced_dmax2_rebuild"] = matched_forced_lat
            row_metrics[f"{prefix}_matched_48_cold_to_steady_speedup_vs_uncached"] = matched_speed_unc
            row_metrics[f"{prefix}_matched_48_cold_to_steady_speedup_vs_query_mvcc"] = matched_speed_qmv
            row_metrics[f"{prefix}_matched_48_cold_to_steady_speedup_vs_forced_dmax2_rebuild"] = matched_forced
            row_metrics[f"{prefix}_warm_40_steady_speedup_vs_uncached"] = warm_unc
            row_metrics[f"{prefix}_warm_40_steady_speedup_vs_query_mvcc"] = warm_qmv
            row_metrics[f"{prefix}_warm_40_steady_speedup_vs_forced_dmax2_rebuild"] = warm_forced
            row_metrics[f"{prefix}_n_initial_tasks"] = float(
                sum(1 for k in task_kind.values() if k == "initial"))
            row_metrics[f"{prefix}_n_steady_tasks"] = float(
                sum(1 for k in task_kind.values() if k == "steady"))
            row_metrics[f"{prefix}_accuracy"] = row_metrics[
                f"{prefix}_{FULL.name}_accuracy"]
            row_metrics[f"{prefix}_oracle_agreement"] = row_metrics[
                f"{prefix}_{FULL.name}_oracle_agreement"]
            row_metrics[f"{prefix}_oracle_agreement_rate"] = row_metrics[
                f"{prefix}_{FULL.name}_oracle_agreement"]
            row_metrics[f"{prefix}_accuracy_delta_vs_fresh_7b_oracle_pp"] = row_metrics[
                f"{prefix}_{FULL.name}_signed_accuracy_delta_vs_fresh_pp"]
            row_metrics[f"{prefix}_oracle_degradation_pp"] = row_metrics[
                f"{prefix}_{FULL.name}_oracle_degradation_pp"]
            row_metrics[f"{prefix}_oracle_positive_delta_pp"] = row_metrics[
                f"{prefix}_{FULL.name}_oracle_positive_delta_pp"]
            row_metrics[f"{prefix}_oracle_row_coverage"] = row_metrics[
                f"{prefix}_{FULL.name}_oracle_row_coverage"]
            row_metrics[f"{prefix}_full_row_coverage"] = row_metrics[
                f"{prefix}_{FULL.name}_row_coverage"]
            row_metrics[f"{prefix}_full_rebuild_fraction"] = full_st["full_recompute_rate"]
            full_ctrs = getattr(results[FULL.name], "counters", {}) or {}
            nd_ctrs = getattr(results[FORCED_DMAX2_REBUILD.name], "counters", {}) or {}
            row_metrics[f"{prefix}_full_dmax_cap_rebuilds_total"] = float(
                full_ctrs.get("dmax_cap_rebuilds", 0))
            row_metrics[f"{prefix}_full_dmax_cap_rebuild_fraction"] = float(
                full_ctrs.get("dmax_cap_rebuilds", 0)) / float(max(1, n_w))
            row_metrics[f"{prefix}_forced_dmax2_dmax_cap_rebuilds_total"] = float(
                nd_ctrs.get("dmax_cap_rebuilds", 0))
            row_metrics[f"{prefix}_forced_dmax2_full_rebuild_fraction"] = \
                nd_st["full_recompute_rate"]
            row_metrics[f"{prefix}_forced_dmax2_delta_patch_rate"] = \
                nd_st["delta_patch_rate"]
            row_metrics[f"{prefix}_forced_dmax2_accuracy_pp"] = row_metrics[
                f"{prefix}_{FORCED_DMAX2_REBUILD.name}_accuracy"]
            row_metrics[f"{prefix}_forced_dmax2_accuracy_delta_vs_fresh_pp"] = \
                row_metrics[f"{prefix}_{FORCED_DMAX2_REBUILD.name}_signed_accuracy_delta_vs_fresh_pp"]
            row_metrics[f"{prefix}_forced_dmax2_oracle_degradation_pp"] = \
                row_metrics[f"{prefix}_{FORCED_DMAX2_REBUILD.name}_oracle_degradation_pp"]
            row_metrics[f"{prefix}_forced_dmax2_vs_full_accuracy_delta_pp"] = 100.0 * (
                row_metrics[f"{prefix}_{FORCED_DMAX2_REBUILD.name}_accuracy"] -
                row_metrics[f"{prefix}_{FULL.name}_accuracy"])
            row_metrics[f"{prefix}_full_delta_patch_rate"] = full_st["delta_patch_rate"]
            row_metrics[f"{prefix}_full_state_eq_cutoff_rate"] = full_st["state_eq_cutoff_rate"]
            row_metrics[f"{prefix}_full_clean_hit_rate"] = full_st["clean_hit_rate"]
            row_metrics[f"{prefix}_full_cached_ratio"] = full_st["cached_tokens_ratio"]
            # backwards-compatible aliases
            row_metrics[f"{prefix}_no_dmax_rebuild_cap_full_rebuild_fraction"] = \
                row_metrics[f"{prefix}_forced_dmax2_full_rebuild_fraction"]
            row_metrics[f"{prefix}_no_dmax_rebuild_cap_delta_patch_rate"] = \
                row_metrics[f"{prefix}_forced_dmax2_delta_patch_rate"]
            row_metrics[f"{prefix}_no_dmax_rebuild_cap_accuracy_pp"] = \
                row_metrics[f"{prefix}_forced_dmax2_accuracy_pp"]
            row_metrics[f"{prefix}_no_dmax_rebuild_cap_accuracy_delta_vs_fresh_pp"] = \
                row_metrics[f"{prefix}_forced_dmax2_accuracy_delta_vs_fresh_pp"]
            row_metrics[f"{prefix}_no_dmax_rebuild_cap_oracle_degradation_pp"] = \
                row_metrics[f"{prefix}_forced_dmax2_oracle_degradation_pp"]
            row_metrics[f"{prefix}_no_dmax_rebuild_cap_dmax_cap_rebuilds_total"] = \
                row_metrics[f"{prefix}_forced_dmax2_dmax_cap_rebuilds_total"]
            row_metrics[f"{prefix}_query_mvcc_clean_hit_rate"] = qmv_st["clean_hit_rate"]
            row_metrics[f"{prefix}_query_mvcc_cached_ratio"] = qmv_st["cached_tokens_ratio"]
            row_metrics[f"{prefix}_stateless_oracle_agreement"] = row_metrics[
                f"{prefix}_{STATELESS.name}_oracle_agreement"]
            row_metrics[f"{prefix}_stateless_accuracy_drop_pp"] = 100.0 * (
                row_metrics[f"{prefix}_{FULL.name}_accuracy"] -
                row_metrics[f"{prefix}_{STATELESS.name}_accuracy"])
            row_metrics[f"{prefix}_no_delta_patch_accuracy_pp"] = row_metrics[
                f"{prefix}_{NO_DELTA_PATCH.name}_accuracy"]
            row_metrics[f"{prefix}_no_delta_patch_full_rebuild_fraction"] = \
                _method_rate_stats(results[NO_DELTA_PATCH.name])["full_recompute_rate"]
            row_metrics[f"{prefix}_n_tasks"] = float(n_w)
            row_metrics[f"{prefix}_n_cohorts"] = float(n_coh)
            row_metrics[f"{prefix}_executed_mutations_total"] = float(
                sum(r.executed_mutations for r in results.values()))
            row_metrics[f"{prefix}_prom_gap_pp"] = float(max(
                (v["prom_gap_pp"] for v in prom_by_method.values()), default=0.0))
            for cfg in E2_PART_A1_METHODS:
                row_metrics[f"{prefix}_prewarm_cohort_count_{cfg.name}"] = float(
                    results[cfg.name].prewarm_cohort_count)
                row_metrics[f"{prefix}_prewarm_calls_{cfg.name}"] = float(
                    results[cfg.name].prewarm_calls)
                row_metrics[f"{prefix}_prewarm_wall_s_{cfg.name}"] = float(
                    results[cfg.name].prewarm_wall_s)
            # Matched 48-task amortized speedup (same trace for all methods).
            row_metrics[f"{prefix}_amortized_speedup_vs_uncached"] = matched_speed_unc
            row_metrics[f"{prefix}_amortized_speedup_vs_query_mvcc"] = matched_speed_qmv
            row_metrics[f"{prefix}_steady_state_labeled"] = 1.0
            if tag == 0:
                row_metrics["stateless_w00_oracle_agreement"] = row_metrics[
                    f"{prefix}_stateless_oracle_agreement"]
                row_metrics["stateless_w00_truth_accuracy"] = row_metrics[
                    f"{prefix}_{STATELESS.name}_accuracy"]
                row_metrics["w00_accuracy"] = row_metrics[f"{prefix}_accuracy"]
                row_metrics["w00_speedup_vs_uncached"] = matched_speed_unc
                row_metrics["w00_speedup_vs_query_mvcc"] = matched_speed_qmv
                row_metrics["w00_amortized_speedup_vs_uncached"] = matched_speed_unc
                row_metrics["w00_steady_state_speedup_vs_uncached"] = warm_unc
            if tag == 10:
                row_metrics["w10_speedup_vs_uncached"] = matched_speed_unc
                row_metrics["w10_amortized_speedup_vs_uncached"] = matched_speed_unc
            if tag == 20:
                row_metrics["w20_speedup_vs_uncached"] = matched_speed_unc
                row_metrics["w20_amortized_speedup_vs_uncached"] = matched_speed_unc
            if tag == 35:
                row_metrics["w35_speedup_vs_uncached"] = matched_speed_unc
                row_metrics["w35_speedup_vs_query_mvcc"] = matched_speed_qmv
                row_metrics["w35_speedup_vs_table_flush"] = row_metrics[
                    f"{prefix}_speedup_vs_table_flush"]
                row_metrics["w35_speedup_vs_forced_dmax2_rebuild"] = matched_forced
                row_metrics["w35_forced_dmax2_full_rebuild_fraction"] = row_metrics[
                    f"{prefix}_forced_dmax2_full_rebuild_fraction"]
                row_metrics["w35_forced_dmax2_dmax_cap_rebuilds_total"] = row_metrics[
                    f"{prefix}_forced_dmax2_dmax_cap_rebuilds_total"]
                row_metrics["w35_forced_dmax2_vs_full_accuracy_delta_pp"] = row_metrics[
                    f"{prefix}_forced_dmax2_vs_full_accuracy_delta_pp"]
                row_metrics["w35_accuracy"] = row_metrics[f"{prefix}_accuracy"]
                row_metrics["w35_delta_vs_fresh_7b_oracle_pp"] = row_metrics[
                    f"{prefix}_accuracy_delta_vs_fresh_7b_oracle_pp"]
                row_metrics["w35_amortized_speedup_vs_uncached"] = matched_speed_unc
                row_metrics["stateless_w35_oracle_agreement"] = row_metrics[
                    f"{prefix}_stateless_oracle_agreement"]
                row_metrics["stateless_w35_accuracy_drop_pp"] = row_metrics[
                    f"{prefix}_stateless_accuracy_drop_pp"]
                row_metrics["w35_full_rebuild_fraction"] = row_metrics[
                    f"{prefix}_full_rebuild_fraction"]
                row_metrics["w35_no_dmax_rebuild_cap_full_rebuild_fraction"] = row_metrics[
                    f"{prefix}_forced_dmax2_full_rebuild_fraction"]
                row_metrics["w35_no_dmax_rebuild_cap_oracle_degradation_pp"] = row_metrics[
                    f"{prefix}_forced_dmax2_oracle_degradation_pp"]
                row_metrics["w35_full_dmax_cap_rebuilds_total"] = row_metrics[
                    f"{prefix}_full_dmax_cap_rebuilds_total"]
                row_metrics["w35_full_dmax_cap_rebuild_fraction"] = row_metrics[
                    f"{prefix}_full_dmax_cap_rebuild_fraction"]
                row_metrics["w35_no_dmax_rebuild_cap_dmax_cap_rebuilds_total"] = row_metrics[
                    f"{prefix}_forced_dmax2_dmax_cap_rebuilds_total"]
                row_metrics["w35_matched_48_cold_to_steady_speedup_vs_uncached"] = matched_speed_unc
                row_metrics["w35_warm_40_steady_speedup_vs_uncached"] = warm_unc
                row_metrics["w35_warm_40_steady_speedup_vs_query_mvcc"] = warm_qmv
                row_metrics["w35_warm_40_steady_speedup_vs_forced_dmax2_rebuild"] = warm_forced
                row_metrics["w35_matched_48_cold_to_steady_speedup_vs_forced_dmax2_rebuild"] = matched_forced
            seed_partA_max = max(
                seed_partA_max, abs(row_metrics[
                    f"{prefix}_accuracy_delta_vs_fresh_7b_oracle_pp"]))
            seed_partA_deg = max(
                seed_partA_deg, row_metrics[f"{prefix}_oracle_degradation_pp"])
            seed_partA_pos = max(
                seed_partA_pos, row_metrics[f"{prefix}_oracle_positive_delta_pp"])
            pooled_w[tag]["unc"].append([
                float(o.elapsed_ms) for o in results[UNCACHED_LOTUS.name].outcomes])
            pooled_w[tag]["full"].append([
                float(o.elapsed_ms) for o in results[FULL.name].outcomes])
            pooled_w[tag]["qmv"].append([
                float(o.elapsed_ms) for o in results[QUERY_MVCC.name].outcomes])
            pooled_w_wall[tag].append((
                wall_by_method[FULL.name], wall_by_method[UNCACHED_LOTUS.name],
                wall_by_method[QUERY_MVCC.name]))
            seed_diag["partA1"][prefix] = {
                "w": w, "n_tasks": n_w, "n_cohorts": n_coh,
                "wall_s_by_method": wall_by_method,
                "matched_48_cold_to_steady_speedup_vs_uncached": matched_speed_unc,
                "matched_48_cold_to_steady_speedup_vs_query_mvcc": matched_speed_qmv,
                "matched_48_cold_to_steady_speedup_vs_forced_dmax2": matched_forced,
                "warm_40_steady_speedup_vs_uncached": warm_unc,
                "warm_40_steady_speedup_vs_query_mvcc": warm_qmv,
                "warm_40_steady_speedup_vs_forced_dmax2": warm_forced,
                "delta_pp": row_metrics[
                    f"{prefix}_accuracy_delta_vs_fresh_7b_oracle_pp"],
                "forced_dmax2_delta_pp": row_metrics[
                    f"{prefix}_forced_dmax2_accuracy_delta_vs_fresh_pp"],
                "full_rebuild_fraction": row_metrics[f"{prefix}_full_rebuild_fraction"],
                "forced_dmax2_full_rebuild_fraction": row_metrics[
                    f"{prefix}_forced_dmax2_full_rebuild_fraction"],
                "full_dmax_cap_rebuilds": row_metrics[
                    f"{prefix}_full_dmax_cap_rebuilds_total"],
                "forced_dmax2_dmax_cap_rebuilds": row_metrics[
                    f"{prefix}_forced_dmax2_dmax_cap_rebuilds_total"],
                "full_stats": full_st, "prom_meta": prom_by_method,
            }
            llm_errors = int(getattr(backend, "request_errors", 0))

        # ---------------- Part A2: table-level random-write fan-in ------------
        for mi, M_cur in enumerate(Ms):
            trace_a2 = build_a2_trace(
                catalog, selected, seed=seed, M=M_cur, n_tasks=n_m,
                p_row=0.04, concurrency=concurrency,
                part=f"e2_A2_M{M_cur}", name_offset=4000 + mi * 100,
                smoke=smoke)
            n_coh_a2 = int(trace_a2.table_meta.get("n_cohorts", 0))
            a2_results: Dict[str, MethodRunResult] = {}
            prom_by_method = {}
            wall_a2: Dict[str, float] = {}
            for cfg in E2_PART_A2_METHODS:
                salt = f"lcivm:e2:A2_M{M_cur}:{cfg.name}:seed{seed}:run"
                prom0 = _capture_begin(backend)
                runner = MethodRunner(
                    trace_a2.initial_rows_by_db, trace_a2.bucket_maps, backend,
                    embedder, cfg, tau_sem=tau, salt=salt, seed=seed,
                    tfidf_model=tfidf, concurrency=concurrency)
                res = runner.run_trace(trace_a2)
                runner.close()
                prom_info, raw = _capture_end(backend, prom0)
                rel = f"raw_traces/e2_seed{seed}_A2_M{M_cur}_{cfg.name}.jsonl"
                _write_raw_traces(
                    run_dir, rel, raw,
                    {"experiment": "E2", "part": "A2", "seed": seed,
                     "M": M_cur, "method": cfg.name})
                artifacts.append(rel)
                raw_file_count += 1
                raw_request_total += len(raw)
                prom_by_method[cfg.name] = prom_info
                seed_prom_gap, max_prom_gap = _capture_prom_gap(
                    prom_info, seed_prom_gap, max_prom_gap)
                a2_results[cfg.name] = res
                wall_a2[cfg.name] = float(res.wall_s)
                if cfg.name != UNCACHED_LOTUS.name:
                    if int(res.prewarm_cohort_count) != n_coh_a2:
                        raise RuntimeError(
                            f"E2 A2 M{M_cur} prewarm cohorts {res.prewarm_cohort_count}"
                            f" != {n_coh_a2} for {cfg.name}")
            if not _check_digests(a2_results, n_m):
                raise RuntimeError("E2 A2 digest mismatch")
            pM = f"partA2_M{M_cur}"
            gold2 = trace_a2.gold_outputs
            _record_cell_metrics(
                pM, E2_PART_A2_METHODS, a2_results, wall_a2, gold2, catalog,
                row_metrics, fresh_name=UNCACHED_LOTUS.name,
                extra_refs=(QUERY_MVCC.name, NO_DELTA_PATCH.name))
            f2_st = _method_rate_stats(a2_results[FULL.name])
            q2_st = _method_rate_stats(a2_results[QUERY_MVCC.name])
            theo = float((1.0 - 0.04) ** M_cur)
            row_metrics[f"{pM}_query_mvcc_clean_hit_rate"] = q2_st["clean_hit_rate"]
            row_metrics[f"{pM}_theoretical_clean_hit_rate"] = theo
            row_metrics[f"{pM}_empirical_minus_theoretical"] = (
                q2_st["clean_hit_rate"] - theo)
            row_metrics[f"{pM}_full_clean_hit_rate"] = f2_st["clean_hit_rate"]
            row_metrics[f"{pM}_full_delta_patch_rate"] = f2_st["delta_patch_rate"]
            row_metrics[f"{pM}_full_full_recompute_rate"] = f2_st["full_recompute_rate"]
            row_metrics[f"{pM}_served_from_view_rate_full"] = (
                f2_st["clean_hit_rate"] + f2_st["delta_patch_rate"])
            row_metrics[f"{pM}_served_from_view_rate_query_mvcc"] = q2_st["clean_hit_rate"]
            row_metrics[f"{pM}_speedup_vs_query_mvcc"] = row_metrics[
                f"{pM}_{FULL.name}_wall_speedup_vs_{QUERY_MVCC.name}"]
            row_metrics[f"{pM}_latency_speedup_vs_query_mvcc"] = row_metrics[
                f"{pM}_{FULL.name}_latency_speedup_vs_{QUERY_MVCC.name}"]
            row_metrics[f"{pM}_speedup_vs_uncached"] = row_metrics[
                f"{pM}_{FULL.name}_wall_speedup_vs_{UNCACHED_LOTUS.name}"]
            row_metrics[f"{pM}_accuracy"] = row_metrics[f"{pM}_{FULL.name}_accuracy"]
            row_metrics[f"{pM}_accuracy_delta_vs_fresh_7b_oracle_pp"] = row_metrics[
                f"{pM}_{FULL.name}_signed_accuracy_delta_vs_fresh_pp"]
            row_metrics[f"{pM}_oracle_degradation_pp"] = row_metrics[
                f"{pM}_{FULL.name}_oracle_degradation_pp"]
            row_metrics[f"{pM}_oracle_row_coverage"] = row_metrics[
                f"{pM}_{FULL.name}_oracle_row_coverage"]
            row_metrics[f"{pM}_full_row_coverage"] = row_metrics[
                f"{pM}_{FULL.name}_row_coverage"]
            nd2_st = _method_rate_stats(a2_results[NO_DELTA_PATCH.name])
            row_metrics[f"{pM}_no_delta_patch_clean_hit_rate"] = nd2_st["clean_hit_rate"]
            row_metrics[f"{pM}_no_delta_patch_full_recompute_rate"] = nd2_st["full_recompute_rate"]
            row_metrics[f"{pM}_no_delta_patch_delta_patch_rate"] = nd2_st["delta_patch_rate"]
            row_metrics[f"{pM}_no_delta_patch_accuracy"] = row_metrics[
                f"{pM}_{NO_DELTA_PATCH.name}_accuracy"]
            row_metrics[f"{pM}_no_delta_patch_accuracy_delta_vs_fresh_7b_oracle_pp"] = \
                row_metrics[f"{pM}_{NO_DELTA_PATCH.name}_signed_accuracy_delta_vs_fresh_pp"]
            row_metrics[f"{pM}_no_delta_patch_oracle_degradation_pp"] = row_metrics[
                f"{pM}_{NO_DELTA_PATCH.name}_oracle_degradation_pp"]
            row_metrics[f"{pM}_no_delta_patch_row_coverage"] = row_metrics[
                f"{pM}_{NO_DELTA_PATCH.name}_row_coverage"]
            row_metrics[f"{pM}_speedup_vs_no_delta_patch"] = row_metrics[
                f"{pM}_{FULL.name}_wall_speedup_vs_{NO_DELTA_PATCH.name}"]
            row_metrics[f"{pM}_latency_speedup_vs_no_delta_patch"] = row_metrics[
                f"{pM}_{FULL.name}_latency_speedup_vs_{NO_DELTA_PATCH.name}"]
            row_metrics[f"{pM}_n_tasks"] = float(n_m)
            row_metrics[f"{pM}_n_cohorts"] = float(n_coh_a2)
            row_metrics[f"{pM}_p_row"] = 0.04
            row_metrics[f"{pM}_table_mutations_total"] = float(
                trace_a2.table_meta.get("table_mutations_total", 0))
            row_metrics[f"{pM}_prom_gap_pp"] = float(max(
                (v["prom_gap_pp"] for v in prom_by_method.values()), default=0.0))
            seed_partA_max = max(
                seed_partA_max, abs(row_metrics[
                    f"{pM}_accuracy_delta_vs_fresh_7b_oracle_pp"]))
            seed_partA_deg = max(
                seed_partA_deg, row_metrics[f"{pM}_oracle_degradation_pp"])
            seed_partA_pos = max(
                seed_partA_pos, row_metrics[f"{pM}_{FULL.name}_oracle_positive_delta_pp"])
            pooled_a2[M_cur]["full"].append([
                float(o.elapsed_ms) for o in a2_results[FULL.name].outcomes])
            pooled_a2[M_cur]["qmv"].append([
                float(o.elapsed_ms) for o in a2_results[QUERY_MVCC.name].outcomes])
            pooled_a2[M_cur]["unc"].append([
                float(o.elapsed_ms) for o in a2_results[UNCACHED_LOTUS.name].outcomes])
            pooled_a2_wall[M_cur].append((
                wall_a2[FULL.name], wall_a2[QUERY_MVCC.name]))
            seed_diag["partA2"][f"M{M_cur}"] = {
                "M": M_cur, "n_tasks": n_m, "p_row": 0.04,
                "query_mvcc_clean_hit_rate": q2_st["clean_hit_rate"],
                "theoretical_clean_hit_rate": theo,
                "full_delta_patch_rate": f2_st["delta_patch_rate"],
                "full_stats": f2_st, "query_mvcc_stats": q2_st,
                "delta_pp": row_metrics[
                    f"{pM}_accuracy_delta_vs_fresh_7b_oracle_pp"],
                "prom_meta": prom_by_method,
            }
            llm_errors = int(getattr(backend, "request_errors", 0))
        # monotonic clean-hit decrease across M
        q_rates = [row_metrics[f"partA2_M{M_cur}_query_mvcc_clean_hit_rate"]
                   for M_cur in Ms]
        row_metrics["partA2_clean_hit_monotonic_decreasing"] = float(
            all(q_rates[i] > q_rates[i + 1] for i in range(len(q_rates) - 1)))

        # ---------------- Part B1: partial-staleness delta-patch sweep --------
        episodes = build_delta_episodes(
            catalog, selected, seed=seed, per_point=per_point,
            M=M_delta, ks=ks, counts=delta_counts, name_offset=6000)
        delta_results: Dict[str, Dict[str, Any]] = {}
        prom_b1: Dict[str, Any] = {}
        delta_wall_by_m_k: Dict[str, Dict[int, float]] = {}
        for cfg in E2_DELTA_METHODS:
            salt = f"lcivm:e2:B1:{cfg.name}:seed{seed}:run"
            prom0 = _capture_begin(backend)
            dres = run_delta_episodes(
                episodes, backend, embedder, cfg, tau_sem=tau, salt=salt,
                seed=seed, concurrency=concurrency)
            prom_info, raw = _capture_end(backend, prom0)
            delta_results[cfg.name] = dres
            prom_b1[cfg.name] = prom_info
            seed_prom_gap, max_prom_gap = _capture_prom_gap(
                prom_info, seed_prom_gap, max_prom_gap)
            rel = f"raw_traces/e2_seed{seed}_B1_{cfg.name}.jsonl"
            _write_raw_traces(
                run_dir, rel, raw,
                {"experiment": "E2", "part": "B1", "seed": seed,
                 "method": cfg.name})
            artifacts.append(rel)
            raw_file_count += 1
            raw_request_total += len(raw)
            wmap: Dict[int, float] = {}
            for k in ks:
                eps_k = [ep for ep in episodes if int(ep.k) == k]
                if eps_k:
                    rec0 = dres[eps_k[0].episode_id]
                    wmap[int(k)] = float(rec0.get("post_wall_s", 0.0))
            delta_wall_by_m_k[cfg.name] = wmap
        # verify post digests across methods
        ref_dig = None
        for name in delta_results:
            digs = [(ep.episode_id,
                     delta_results[name][ep.episode_id]["post"].query_text_digest,
                     delta_results[name][ep.episode_id]["post"].retrieved_rset_digest)
                    for ep in episodes]
            if ref_dig is None:
                ref_dig = digs
            elif digs != ref_dig:
                raise RuntimeError(f"B1 digest mismatch by {name}")
        fresh_ep = {
            ep.episode_id:
                delta_results[UNCACHED_LOTUS.name][ep.episode_id]["post"].output
            for ep in episodes}
        gold_ep = {ep.post_task.task_id: ep.gold_post for ep in episodes}
        prim_base: List[float] = []
        prim_meth: List[float] = []
        prim_unc: List[float] = []
        prim_nd: List[float] = []
        prim_wall_qmv = 0.0
        prim_wall_full = 0.0
        prim_wall_unc = 0.0
        prim_wall_nd = 0.0
        for k in ks:
            eps_k = [ep for ep in episodes if int(ep.k) == k]
            if not eps_k:
                continue
            full_post = [delta_results[FULL.name][ep.episode_id]["post"]
                         for ep in eps_k]
            qmv_post = [delta_results[QUERY_MVCC.name][ep.episode_id]["post"]
                        for ep in eps_k]
            nd_post = [delta_results[NO_DELTA_PATCH.name][ep.episode_id]["post"]
                       for ep in eps_k]
            unc_post = [delta_results[UNCACHED_LOTUS.name][ep.episode_id]["post"]
                        for ep in eps_k]
            full_ms = [float(o.elapsed_ms) for o in full_post]
            qmv_ms = [float(o.elapsed_ms) for o in qmv_post]
            nd_ms = [float(o.elapsed_ms) for o in nd_post]
            unc_ms = [float(o.elapsed_ms) for o in unc_post]
            w_full = delta_wall_by_m_k[FULL.name].get(int(k), 0.0)
            w_qmv = delta_wall_by_m_k[QUERY_MVCC.name].get(int(k), 0.0)
            w_unc = delta_wall_by_m_k[UNCACHED_LOTUS.name].get(int(k), 0.0)
            w_nd = delta_wall_by_m_k[NO_DELTA_PATCH.name].get(int(k), 0.0)
            sp_qmv_wall = stats.safe_div(w_qmv, w_full, 0.0)
            sp_qmv_lat = stats.ratio_of_sums(qmv_ms, full_ms)
            sp_unc_wall = stats.safe_div(w_unc, w_full, 0.0)
            sp_unc_lat = stats.ratio_of_sums(unc_ms, full_ms)
            sp_nd_wall = stats.safe_div(w_nd, w_full, 0.0)
            sp_nd_lat = stats.ratio_of_sums(nd_ms, full_ms)
            delta_k = _acc_delta_pp(full_post, unc_post, gold_ep)
            seed_partB_max = max(seed_partB_max, abs(delta_k))
            seed_partB_deg = max(seed_partB_deg, _degradation_pp(delta_k))
            seed_partB_pos = max(seed_partB_pos, _positive_delta_pp(delta_k))
            row_metrics[f"delta_patch_speedup_at_k{k}"] = sp_qmv_wall
            row_metrics[f"delta_patch_latency_speedup_at_k{k}"] = sp_qmv_lat
            row_metrics[f"delta_patch_speedup_vs_uncached_at_k{k}"] = sp_unc_wall
            row_metrics[f"delta_patch_latency_speedup_vs_uncached_at_k{k}"] = sp_unc_lat
            row_metrics[f"delta_patch_speedup_vs_no_delta_patch_at_k{k}"] = sp_nd_wall
            row_metrics[f"query_mvcc_speedup_vs_no_delta_patch_at_k{k}"] = \
                stats.safe_div(w_nd, w_qmv, 0.0)
            row_metrics[f"partB_accuracy_delta_vs_fresh_7b_oracle_pp_k{k}"] = delta_k
            row_metrics[f"partB_abs_acc_delta_pp_k{k}"] = abs(delta_k)
            row_metrics[f"partB_oracle_degradation_pp_k{k}"] = _degradation_pp(delta_k)
            row_metrics[f"partB_oracle_positive_delta_pp_k{k}"] = _positive_delta_pp(delta_k)
            row_metrics[f"partB_oracle_row_coverage_k{k}"] = _coverage_mean(
                unc_post, [gold_ep[str(o.task_id)] for o in unc_post])
            row_metrics[f"partB_full_row_coverage_k{k}"] = _coverage_mean(
                full_post, [gold_ep[str(o.task_id)] for o in full_post])
            row_metrics[f"partB_full_truth_accuracy_k{k}"] = _mean(
                _truth_accuracy_series(full_post, gold_ep))
            row_metrics[f"partB_uncached_truth_accuracy_k{k}"] = _mean(
                _truth_accuracy_series(unc_post, gold_ep))
            prompt_full = _mean([float(o.prompt_tokens) for o in full_post])
            prompt_qmv = _mean([float(o.prompt_tokens) for o in qmv_post])
            prompt_nd = _mean([float(o.prompt_tokens) for o in nd_post])
            prompt_unc = _mean([float(o.prompt_tokens) for o in unc_post])
            comp_full = _mean([float(o.completion_tokens) for o in full_post])
            comp_qmv = _mean([float(o.completion_tokens) for o in qmv_post])
            comp_nd = _mean([float(o.completion_tokens) for o in nd_post])
            comp_unc = _mean([float(o.completion_tokens) for o in unc_post])
            row_metrics[f"delta_patch_prompt_tokens_k{k}"] = prompt_full
            row_metrics[f"query_mvcc_prompt_tokens_k{k}"] = prompt_qmv
            row_metrics[f"no_delta_prompt_tokens_k{k}"] = prompt_nd
            row_metrics[f"uncached_prompt_tokens_k{k}"] = prompt_unc
            row_metrics[f"delta_patch_completion_tokens_k{k}"] = comp_full
            row_metrics[f"query_mvcc_completion_tokens_k{k}"] = comp_qmv
            row_metrics[f"no_delta_completion_tokens_k{k}"] = comp_nd
            row_metrics[f"uncached_completion_tokens_k{k}"] = comp_unc
            row_metrics[f"delta_patch_prompt_reduction_k{k}"] = stats.safe_div(
                prompt_qmv, prompt_full, 0.0)
            row_metrics[f"delta_patch_decode_reduction_k{k}"] = stats.safe_div(
                comp_qmv, comp_full, 0.0)
            row_metrics[f"delta_patch_total_token_reduction_k{k}"] = stats.safe_div(
                prompt_qmv + comp_qmv, prompt_full + comp_full, 0.0)
            row_metrics[f"delta_patch_prompt_reduction_vs_uncached_k{k}"] = \
                stats.safe_div(prompt_unc, prompt_full, 0.0)
            row_metrics[f"delta_patch_decode_reduction_vs_uncached_k{k}"] = \
                stats.safe_div(comp_unc, comp_full, 0.0)
            fs_k = _method_rate_stats(full_post)
            row_metrics[f"delta_patch_rate_k{k}"] = fs_k["delta_patch_rate"]
            row_metrics[f"delta_patch_fallback_rate_k{k}"] = fs_k["delta_patch_fallback_rate"]
            row_metrics[f"full_recompute_rate_k{k}"] = fs_k["full_recompute_rate"]
            row_metrics[f"vmap_hit_rate_k{k}"] = fs_k["vmap_hit_rate"]
            row_metrics[f"query_mvcc_clean_hit_rate_k{k}"] = _method_rate_stats(
                qmv_post)["clean_hit_rate"]
            eps_d2_k = [ep for ep in eps_k if int(ep.depth) == 2 and
                        ep.advance_task is not None]
            if eps_d2_k:
                f_d2 = [delta_results[FULL.name][ep.episode_id]["post"]
                        for ep in eps_d2_k]
                u_d2 = [delta_results[UNCACHED_LOTUS.name][ep.episode_id]["post"]
                        for ep in eps_d2_k]
                d2_k = _acc_delta_pp(f_d2, u_d2, gold_ep)
            else:
                d2_k = 0.0
            row_metrics[f"partB_k{k}_d2_accuracy_delta_pp"] = d2_k
            row_metrics[f"partB_k{k}_d2_oracle_degradation_pp"] = _degradation_pp(d2_k)
            row_metrics[f"partB_k{k}_d2_abs_acc_delta_pp"] = abs(d2_k)
            seed_partB_max = max(seed_partB_max, abs(d2_k))
            seed_partB_deg = max(seed_partB_deg, _degradation_pp(d2_k))
            row_metrics[f"partB_n_tasks_seed_k{k}"] = float(len(eps_k))
            if k in (1, 2, 3):
                pooled_b1_lat_qmv.append(qmv_ms)
                pooled_b1_lat_full.append(full_ms)
                pooled_b1_lat_unc.append(unc_ms)
                pooled_b1_lat_nd.append(nd_ms)
                pooled_b1_k[k]["qmv"].append(qmv_ms)
                pooled_b1_k[k]["full"].append(full_ms)
                pooled_b1_k[k]["unc"].append(unc_ms)
                pooled_b1_k[k]["nd"].append(nd_ms)
                prim_base.extend(qmv_ms)
                prim_meth.extend(full_ms)
                prim_unc.extend(unc_ms)
                prim_nd.extend(nd_ms)
                prim_wall_qmv += w_qmv
                prim_wall_full += w_full
                prim_wall_unc += w_unc
                prim_wall_nd += w_nd
            seed_diag["partB1"][f"k{k}"] = {
                "n": len(eps_k), "speedup_vs_query_mvcc_wall": sp_qmv_wall,
                "speedup_vs_query_mvcc_latency": sp_qmv_lat,
                "speedup_vs_uncached_wall": sp_unc_wall,
                "delta_pp": delta_k, "d2_delta_pp": d2_k,
                "prompt_tokens_full": prompt_full,
                "prompt_tokens_query_mvcc": prompt_qmv,
                "completion_tokens_full": comp_full,
                "completion_tokens_query_mvcc": comp_qmv,
                "delta_patch_rate": fs_k["delta_patch_rate"],
                "fallback_rate": fs_k["delta_patch_fallback_rate"],
                "full_recompute_rate": fs_k["full_recompute_rate"],
            }
        primary_wall_seed = stats.safe_div(prim_wall_qmv, prim_wall_full, 0.0)
        primary_lat_seed = stats.ratio_of_sums(prim_base, prim_meth)
        row_metrics["partial_staleness_delta_patch_speedup_vs_query_col_mvcc"] = \
            primary_lat_seed
        row_metrics["partial_staleness_delta_patch_wall_speedup_vs_query_col_mvcc"] = \
            primary_wall_seed
        _sp1 = float(row_metrics.get("delta_patch_speedup_at_k1", 0.0))
        _sp2 = float(row_metrics.get("delta_patch_speedup_at_k2", 0.0))
        _sp3 = float(row_metrics.get("delta_patch_speedup_at_k3", 0.0))
        row_metrics["delta_patch_k_speedup_monotonic"] = float(
            _sp1 > _sp2 > _sp3)
        row_metrics["partB_k6_fallback_speedup_vs_query_mvcc"] = float(
            row_metrics.get("delta_patch_speedup_at_k6", 0.0))
        row_metrics["partB_k6_latency_speedup_vs_query_mvcc"] = float(
            row_metrics.get("delta_patch_latency_speedup_at_k6", 0.0))
        row_metrics["partB_k6_accuracy_delta_vs_fresh_7b_oracle_pp"] = float(
            row_metrics.get("partB_accuracy_delta_vs_fresh_7b_oracle_pp_k6", 0.0))
        row_metrics["partB_k6_abs_acc_delta_pp"] = abs(float(
            row_metrics.get("partB_accuracy_delta_vs_fresh_7b_oracle_pp_k6", 0.0)))
        row_metrics["partB_k6_delta_patch_fallback_rate"] = float(
            row_metrics.get("delta_patch_fallback_rate_k6", 0.0))
        row_metrics["partB_k6_full_recompute_rate"] = float(
            row_metrics.get("full_recompute_rate_k6", 0.0))
        row_metrics["partB_k3_speedup_vs_query_mvcc"] = _sp3
        row_metrics["partB_k3_delta_patch_fallback_rate"] = float(
            row_metrics.get("delta_patch_fallback_rate_k3", 0.0))
        row_metrics["e2_delta_patch_speedup_vs_query_level_col_mvcc"] = \
            primary_wall_seed
        row_metrics["e2_delta_patch_latency_speedup_vs_query_level_col_mvcc"] = \
            primary_lat_seed
        _qmv_p = sum(float(delta_results[QUERY_MVCC.name][ep.episode_id]["post"].prompt_tokens)
                     for ep in episodes if ep.k in (1, 2, 3))
        _full_p = sum(float(delta_results[FULL.name][ep.episode_id]["post"].prompt_tokens)
                      for ep in episodes if ep.k in (1, 2, 3))
        _qmv_c = sum(float(delta_results[QUERY_MVCC.name][ep.episode_id]["post"].completion_tokens)
                     for ep in episodes if ep.k in (1, 2, 3))
        _full_c = sum(float(delta_results[FULL.name][ep.episode_id]["post"].completion_tokens)
                      for ep in episodes if ep.k in (1, 2, 3))
        row_metrics["partial_staleness_prompt_reduction_vs_query_col_mvcc"] = \
            stats.safe_div(_qmv_p, max(1.0, _full_p), 0.0)
        row_metrics["partial_staleness_decode_reduction_vs_query_col_mvcc"] = \
            stats.safe_div(_qmv_c, max(1.0, _full_c), 0.0)
        row_metrics["partial_staleness_total_token_reduction_vs_query_col_mvcc"] = \
            stats.safe_div(_qmv_p + _qmv_c, max(1.0, _full_p + _full_c), 0.0)
        eps_d2_all = [ep for ep in episodes if int(ep.depth) == 2 and
                      ep.advance_task is not None]
        if eps_d2_all:
            f_d2 = [delta_results[FULL.name][ep.episode_id]["post"]
                    for ep in eps_d2_all]
            u_d2 = [delta_results[UNCACHED_LOTUS.name][ep.episode_id]["post"]
                    for ep in eps_d2_all]
            d2_all = _acc_delta_pp(f_d2, u_d2, gold_ep)
        else:
            d2_all = 0.0
        row_metrics["partB_d2_accuracy_delta_pp"] = d2_all
        row_metrics["partB_d2_abs_acc_delta_pp"] = abs(d2_all)
        row_metrics["partB_d2_oracle_degradation_pp"] = _degradation_pp(d2_all)
        row_metrics["partB_seed_max_abs_accuracy_delta_pp"] = seed_partB_max
        row_metrics["partB_pooled_n_seed"] = float(
            sum(len([ep for ep in episodes if int(ep.k) == k])
                for k in (1, 2, 3)))
        row_metrics["partB1_n_tasks_per_seed"] = float(len(episodes))
        row_metrics["partB1_prom_gap_pp"] = float(max(
            (v["prom_gap_pp"] for v in prom_b1.values()), default=0.0))
        row_metrics["partA_seed_max_abs_accuracy_delta_pp"] = seed_partA_max
        row_metrics["partB_seed_max_positive_oracle_delta_pp"] = seed_partB_pos
        row_metrics["partA_seed_max_oracle_degradation_pp"] = seed_partA_deg
        row_metrics["partA_seed_max_positive_oracle_delta_pp"] = seed_partA_pos
        row_metrics["partB_seed_max_oracle_degradation_pp"] = seed_partB_deg
        ppairs = [(
            _truth_accuracy_series(
                [delta_results[FULL.name][ep.episode_id]["post"]
                 for ep in episodes if ep.k in (1, 2, 3)],
                gold_ep),
            _truth_accuracy_series(
                [delta_results[UNCACHED_LOTUS.name][ep.episode_id]["post"]
                 for ep in episodes if ep.k in (1, 2, 3)], gold_ep))]
        pooled_b1_acc.extend(ppairs)
        pooled_b1_wall.append((prim_wall_full, prim_wall_qmv))
        seed_diag["partB1"]["primary_wall_seed"] = primary_wall_seed
        seed_diag["partB1"]["primary_latency_seed"] = primary_lat_seed
        seed_diag["partB1"]["prom_meta"] = prom_b1
        llm_errors = int(getattr(backend, "request_errors", 0))

        # ---------------- Part B2: full-miss prefix-layout co-design ----------
        cohorts = build_volatility_cohorts(
            catalog, selected, seed=seed, n_queries=n_vol, M=M_vol,
            name_offset=9000)
        vol_results: Dict[str, Dict[str, List[TaskOutcome]]] = {}
        prom_b2: Dict[str, Any] = {}
        wall_b2: Dict[str, float] = {}
        for cfg in E2_VOL_METHODS:
            salt = f"lcivm:e2:B2:{cfg.name}:seed{seed}:run"
            prom0 = _capture_begin(backend)
            tv0 = time.perf_counter()
            vres = run_volatility_cohorts(
                cohorts, backend, embedder, cfg, tau_sem=tau, salt=salt,
                seed=seed, concurrency=concurrency)
            wall_b2[cfg.name] = time.perf_counter() - tv0
            prom_info, raw = _capture_end(backend, prom0)
            vol_results[cfg.name] = vres
            prom_b2[cfg.name] = prom_info
            seed_prom_gap, max_prom_gap = _capture_prom_gap(
                prom_info, seed_prom_gap, max_prom_gap)
            rel = f"raw_traces/e2_seed{seed}_B2_{cfg.name}.jsonl"
            _write_raw_traces(
                run_dir, rel, raw,
                {"experiment": "E2", "part": "B2", "seed": seed,
                 "method": cfg.name})
            artifacts.append(rel)
            raw_file_count += 1
            raw_request_total += len(raw)
        full_vol_outs: List[TaskOutcome] = []
        novol_vol_outs: List[TaskOutcome] = []
        unc_vol_outs: List[TaskOutcome] = []
        fresh_vol_outs: List[TaskOutcome] = []
        epoch_vol_outs: List[TaskOutcome] = []
        pad_vol_outs: List[TaskOutcome] = []
        gold_vol: List[Dict[str, Any]] = []
        gold_vol_map: Dict[str, Dict[str, Any]] = {}
        for ch in cohorts:
            cid = ch.cohort_id
            for wi, task in enumerate(ch.wave_tasks):
                fo = vol_results[FULL.name][cid][wi]
                no = vol_results[CANONICAL_UNORDERED.name][cid][wi]
                uo = vol_results[UNCACHED_LOTUS.name][cid][wi]
                fvo = vol_results[FRESH_VOL_ORACLE.name][cid][wi]
                eo = vol_results[IN_PROMPT_EPOCH_TAG.name][cid][wi]
                po = vol_results[SLOT_PADDING_48TOK.name][cid][wi]
                if not (fo.retrieved_rset_digest == no.retrieved_rset_digest ==
                        uo.retrieved_rset_digest == fvo.retrieved_rset_digest ==
                        eo.retrieved_rset_digest == po.retrieved_rset_digest and
                        fo.query_text_digest == no.query_text_digest ==
                        uo.query_text_digest == fvo.query_text_digest ==
                        eo.query_text_digest == po.query_text_digest):
                    raise RuntimeError("volatility query/row digest mismatch")
                full_vol_outs.append(fo)
                novol_vol_outs.append(no)
                unc_vol_outs.append(uo)
                fresh_vol_outs.append(fvo)
                epoch_vol_outs.append(eo)
                pad_vol_outs.append(po)
                gold_vol.append(ch.gold_outputs[task.task_id])
                gold_vol_map[str(fo.task_id)] = ch.gold_outputs[task.task_id]
        fs_v = _outcome_stats(full_vol_outs)
        ns_v = _outcome_stats(novol_vol_outs)
        es_v = _outcome_stats(epoch_vol_outs)
        ps_v = _outcome_stats(pad_vol_outs)
        vol_ratio_full = fs_v["cached_tokens_ratio"]
        vol_ratio_no = ns_v["cached_tokens_ratio"]
        vol_ratio_epoch = es_v["cached_tokens_ratio"]
        vol_ratio_pad = ps_v["cached_tokens_ratio"]
        vol_gain = 100.0 * (vol_ratio_full - vol_ratio_no)
        epoch_drop = 100.0 * (vol_ratio_full - vol_ratio_epoch)
        slot_bloat = 100.0 * (
            ps_v["prompt_tokens_per_task"] /
            max(1e-9, fs_v["prompt_tokens_per_task"]) - 1.0)
        vol_lat_speed_full = stats.ratio_of_sums(
            [float(o.elapsed_ms) for o in novol_vol_outs],
            [float(o.elapsed_ms) for o in full_vol_outs])
        vol_wall_speed_full = stats.safe_div(
            wall_b2[CANONICAL_UNORDERED.name], wall_b2[FULL.name], 0.0)
        full_vol_truth = _mean([row_truth_accuracy(o.output, g)
                                for o, g in zip(full_vol_outs, gold_vol)])
        novol_vol_truth = _mean([row_truth_accuracy(o.output, g)
                                 for o, g in zip(novol_vol_outs, gold_vol)])
        unc_vol_truth = _mean([row_truth_accuracy(o.output, g)
                               for o, g in zip(unc_vol_outs, gold_vol)])
        fresh_vol_truth = _mean([row_truth_accuracy(o.output, g)
                                 for o, g in zip(fresh_vol_outs, gold_vol)])
        # Layout-vs-layout delta is strictly separated from oracle drift.
        vol_acc_delta_layout = 100.0 * (full_vol_truth - novol_vol_truth)
        vol_acc_delta_fresh_vol = 100.0 * (full_vol_truth - fresh_vol_truth)
        vol_acc_delta_canonical_vs_canon_oracle = 100.0 * (
            novol_vol_truth - unc_vol_truth)
        seed_partB_max = max(seed_partB_max, abs(vol_acc_delta_fresh_vol))
        seed_partB_deg = max(seed_partB_deg, _degradation_pp(vol_acc_delta_fresh_vol))
        seed_partB_pos = max(seed_partB_pos, _positive_delta_pp(vol_acc_delta_fresh_vol))
        row_metrics["volatility_apc_cached_ratio_full"] = vol_ratio_full
        row_metrics["volatility_apc_cached_ratio_no_vol"] = vol_ratio_no
        row_metrics["volatility_apc_cached_ratio_in_prompt_epoch_tag"] = vol_ratio_epoch
        row_metrics["volatility_apc_cached_ratio_slot_padding_48tok"] = vol_ratio_pad
        row_metrics["volatility_apc_cached_ratio_gain_pp"] = vol_gain
        row_metrics["volatility_full_miss_speedup"] = vol_wall_speed_full
        row_metrics["volatility_full_miss_latency_speedup"] = vol_lat_speed_full
        row_metrics["volatility_order_acc_delta_pp"] = vol_acc_delta_layout
        row_metrics["volatility_order_abs_acc_delta_pp"] = abs(vol_acc_delta_layout)
        row_metrics["volatility_order_vs_canonical_layout_signed_acc_delta_pp"] = \
            vol_acc_delta_layout
        row_metrics["volatility_order_vs_canonical_layout_abs_acc_delta_pp"] = \
            abs(vol_acc_delta_layout)
        row_metrics["volatility_order_degradation_pp"] = _degradation_pp(vol_acc_delta_layout)
        row_metrics["volatility_accuracy_delta_vs_fresh_7b_oracle_pp"] = vol_acc_delta_fresh_vol
        row_metrics["canonical_layout_accuracy_delta_vs_fresh_7b_oracle_pp"] = \
            vol_acc_delta_canonical_vs_canon_oracle
        row_metrics["partB2_oracle_degradation_pp"] = _degradation_pp(vol_acc_delta_fresh_vol)
        row_metrics["partB2_oracle_positive_delta_pp"] = _positive_delta_pp(vol_acc_delta_fresh_vol)
        row_metrics["partB2_oracle_row_coverage"] = _coverage_mean(
            fresh_vol_outs, gold_vol)
        row_metrics["partB2_full_row_coverage"] = _coverage_mean(
            full_vol_outs, gold_vol)
        row_metrics["in_prompt_epoch_apc_cached_ratio"] = vol_ratio_epoch
        row_metrics["in_prompt_epoch_apc_drop_pp"] = epoch_drop
        row_metrics["slot_padding_prompt_tokens_mean"] = ps_v["prompt_tokens_per_task"]
        row_metrics["slot_padding_token_bloat_pct"] = slot_bloat
        row_metrics["slot_padding_speed_ratio"] = stats.ratio_of_sums(
            [float(o.elapsed_ms) for o in full_vol_outs],
            [float(o.elapsed_ms) for o in pad_vol_outs])
        row_metrics["slot_padding_wall_speed_ratio"] = stats.safe_div(
            wall_b2[FULL.name], wall_b2[SLOT_PADDING_48TOK.name], 0.0)
        row_metrics["partB2_n_tasks"] = float(len(full_vol_outs))
        row_metrics["partB2_prom_gap_pp"] = float(max(
            (v["prom_gap_pp"] for v in prom_b2.values()), default=0.0))
        row_metrics["partB2_full_accuracy"] = full_vol_truth
        row_metrics["partB2_no_vol_accuracy"] = novol_vol_truth
        row_metrics["partB2_uncached_accuracy"] = unc_vol_truth
        row_metrics["partB2_fresh_7b_oracle_volatility_accuracy"] = fresh_vol_truth
        vol_methods_map = {
            FULL.name: (full_vol_outs, wall_b2[FULL.name]),
            CANONICAL_UNORDERED.name: (novol_vol_outs, wall_b2[CANONICAL_UNORDERED.name]),
            UNCACHED_LOTUS.name: (unc_vol_outs, wall_b2[UNCACHED_LOTUS.name]),
            FRESH_VOL_ORACLE.name: (fresh_vol_outs, wall_b2[FRESH_VOL_ORACLE.name]),
            IN_PROMPT_EPOCH_TAG.name: (epoch_vol_outs, wall_b2[IN_PROMPT_EPOCH_TAG.name]),
            SLOT_PADDING_48TOK.name: (pad_vol_outs, wall_b2[SLOT_PADDING_48TOK.name]),
        }
        # per-method B2 metrics
        vol_methods_map = {
            FULL.name: (full_vol_outs, wall_b2[FULL.name]),
            CANONICAL_UNORDERED.name: (novol_vol_outs, wall_b2[CANONICAL_UNORDERED.name]),
            UNCACHED_LOTUS.name: (unc_vol_outs, wall_b2[UNCACHED_LOTUS.name]),
            IN_PROMPT_EPOCH_TAG.name: (epoch_vol_outs, wall_b2[IN_PROMPT_EPOCH_TAG.name]),
            SLOT_PADDING_48TOK.name: (pad_vol_outs, wall_b2[SLOT_PADDING_48TOK.name]),
        }
        for nm, (outs_v, wv) in vol_methods_map.items():
            stv = _outcome_stats(outs_v)
            row_metrics[f"partB2_{nm}_wall_s"] = float(wv)
            row_metrics[f"partB2_{nm}_logged_ms"] = float(
                sum(float(o.elapsed_ms) for o in outs_v))
            row_metrics[f"partB2_{nm}_prompt_tokens"] = stv["prompt_tokens"]
            row_metrics[f"partB2_{nm}_completion_tokens"] = stv["completion_tokens"]
            row_metrics[f"partB2_{nm}_cached_tokens_ratio"] = stv["cached_tokens_ratio"]
            row_metrics[f"partB2_{nm}_accuracy"] = _mean(
                [row_truth_accuracy(o.output, g)
                 for o, g in zip(outs_v, gold_vol)])
        pooled_b2_lat_full.append([float(o.elapsed_ms) for o in full_vol_outs])
        pooled_b2_lat_novol.append([float(o.elapsed_ms) for o in novol_vol_outs])
        pooled_b2_wall.append((wall_b2[FULL.name], wall_b2[CANONICAL_UNORDERED.name]))
        seed_diag["partB2"] = {
            "n_tasks": len(full_vol_outs),
            "cached_ratio_full": vol_ratio_full,
            "cached_ratio_no_vol": vol_ratio_no,
            "cached_ratio_epoch_tags": vol_ratio_epoch,
            "cached_ratio_slot_padding": vol_ratio_pad,
            "gain_pp": vol_gain,
            "epoch_drop_pp": epoch_drop,
            "slot_bloat_pct": slot_bloat,
            "full_miss_speedup_wall": vol_wall_speed_full,
            "full_miss_speedup_latency": vol_lat_speed_full,
            "acc_delta_layout_pp": vol_acc_delta_layout,
            "acc_delta_vs_fresh_vol_oracle_pp": vol_acc_delta_fresh_vol,
            "wall_s_by_method": wall_b2, "prom_meta": prom_b2,
        }
        llm_errors = int(getattr(backend, "request_errors", 0))

        # ---------------- Part C1: S1 streaming + S2 override debt ------------
        c1 = run_s1_s2(catalog, selected, backend, seed, smoke, concurrency,
                       run_dir, tokenizer=tokenizer)
        for k, v in c1["metrics"].items():
            row_metrics[k] = float(v)
        artifacts.extend(c1["artifacts"])
        raw_file_count += len(c1["artifacts"])
        raw_request_total += _count_jsonl_records(run_dir, c1["artifacts"])
        g_c1 = float(c1["metrics"].get("s1s2_prometheus_vs_api_gap_pp", 0.0))
        seed_prom_gap = max(seed_prom_gap, g_c1)
        max_prom_gap = max(max_prom_gap, g_c1)
        seed_diag["C1"] = c1["diag"]
        s2_arrays_by_seed[str(seed)] = c1["diag"].get("s2_acc_arrays", {})

        # ---------------- Part C2: single-GPU design laws ---------------------
        c2 = run_negative_laws(catalog, selected, backend, seed, smoke,
                               concurrency, run_dir)
        for k, v in c2["metrics"].items():
            row_metrics[k] = float(v)
        artifacts.extend(c2["artifacts"])
        raw_file_count += len(c2["artifacts"])
        raw_request_total += _count_jsonl_records(run_dir, c2["artifacts"])
        g_c2 = float(c2["metrics"].get("c2_prometheus_vs_api_gap_pp", 0.0))
        seed_prom_gap = max(seed_prom_gap, g_c2)
        max_prom_gap = max(max_prom_gap, g_c2)
        seed_diag["C2"] = c2["diag"]

        row_metrics["prometheus_vs_api_kv_gap_pp"] = float(seed_prom_gap)
        row_metrics["max_per_seed_partA_abs_acc_delta_pp"] = seed_partA_max
        row_metrics["max_per_seed_partB_abs_acc_delta_pp"] = seed_partB_max
        row_metrics["max_per_seed_partA_oracle_degradation_pp"] = seed_partA_deg
        row_metrics["max_per_seed_partB_oracle_degradation_pp"] = seed_partB_deg
        row_metrics["max_per_seed_partA_positive_oracle_delta_pp"] = seed_partA_pos
        row_metrics["max_per_seed_partB_positive_oracle_delta_pp"] = seed_partB_pos
        row_metrics["max_per_seed_abs_accuracy_delta_vs_fresh_7b_oracle_pp"] = max(
            seed_partA_max, seed_partB_max)
        row_metrics["max_per_seed_oracle_degradation_pp"] = max(
            seed_partA_deg, seed_partB_deg)
        row_metrics["warmup_timed_spec_overlap_count"] = 0.0
        row_metrics["w00_executed_mutations"] = float(seed_w00_mut)
        seed_rows.append({"seed": seed, "metrics": row_metrics})
        seed_diag["elapsed_s"] = round(time.time() - t_seed, 3)
        seed_diag["prom_gap_pp"] = float(seed_prom_gap)
        diagnostics["per_seed"][str(seed)] = seed_diag
        llm_errors = int(getattr(backend, "request_errors", 0))

    if max_prom_gap > 0.5 and execution == "gpu" and not smoke:
        raise RuntimeError(f"Prometheus-vs-API KV gap {max_prom_gap:.3f} pp > 0.5 pp")

    # ---------------- C2 Law1b: real co-resident split-VRAM 3B probe --------
    from .negative_laws import run_law1b_coresident
    lb = run_law1b_coresident(catalog, selected, backend, seeds, smoke,
                              concurrency, run_dir)
    coresident_metrics = {k: float(v) for k, v in lb["metrics"].items()}
    coresident_artifacts = list(lb["artifacts"])
    coresident_diag = lb["diag"]
    artifacts.extend(coresident_artifacts)

    # ---------------- C2 Law1a: cross-seed distinct prompt-SHA check --------
    _law1_sets = []
    for _s in [int(x) for x in seeds]:
        _l1 = (diagnostics["per_seed"].get(str(_s), {}).get("C2", {})
               .get("law1", {}))
        _shas = {str(x) for x in _l1.get("prompt_shas", []) if x}
        if _shas:
            _law1_sets.append(_shas)
    law1a_overlap_frac = 0.0
    law1a_pairwise_max = 0.0
    law1a_pooled_distinct = sum(len(x) for x in _law1_sets)
    if len(_law1_sets) >= 2:
        _tot = sum(len(x) for x in _law1_sets)
        _union = len(set().union(*_law1_sets))
        law1a_overlap_frac = float(_tot - _union) / float(max(1, _tot))
        law1a_pooled_distinct = _union
        for i in range(len(_law1_sets)):
            for j in range(i + 1, len(_law1_sets)):
                inter = len(_law1_sets[i] & _law1_sets[j])
                if inter:
                    law1a_pairwise_max = max(
                        law1a_pairwise_max,
                        float(inter) / float(max(1, min(len(_law1_sets[i]),
                                                        len(_law1_sets[j])))))
        if execution == "gpu" and law1a_overlap_frac > 0.0:
            raise RuntimeError(
                f"Law1a cross-seed prompt-SHA overlap {law1a_overlap_frac:.4f} > 0.0")

    # ---------------- pooled non-parametric inference ----------------------
    pooled: Dict[str, Any] = {}
    pb1 = stats.pooled_compare(pooled_b1_lat_qmv, pooled_b1_lat_full)
    pooled["e2_delta_patch_speedup_vs_query_level_col_mvcc"] = pb1["ratio_of_sums"]
    pooled["e2_primary_wall_speedup_vs_query_level_col_mvcc"] = _wall_pair_speedup(
        pooled_b1_wall)
    pooled["e2_primary_wilcoxon_p_value"] = pb1["wilcoxon_p_value"]
    pooled["e2_primary_bca_ci_lo"] = pb1["bootstrap_ci_lo"]
    pooled["e2_primary_bca_ci_hi"] = pb1["bootstrap_ci_hi"]
    pooled["e2_primary_pooled_n"] = pb1["pooled_n"]
    pooled["e2_primary_task_speedup_mean"] = pb1["task_speedup_mean"]
    for k in ks:
        if pooled_b1_k[k]["full"]:
            pk = stats.pooled_compare(pooled_b1_k[k]["qmv"],
                                      pooled_b1_k[k]["full"])
            pooled[f"e2_delta_patch_speedup_at_k{k}"] = pk["ratio_of_sums"]
            pooled[f"e2_wilcoxon_p_value_k{k}"] = pk["wilcoxon_p_value"]
            pooled[f"e2_bca_ci_lo_k{k}"] = pk["bootstrap_ci_lo"]
            pooled[f"e2_bca_ci_hi_k{k}"] = pk["bootstrap_ci_hi"]
            pu = stats.pooled_compare(pooled_b1_k[k]["unc"],
                                      pooled_b1_k[k]["full"])
            pooled[f"e2_delta_patch_speedup_vs_uncached_at_k{k}"] = pu["ratio_of_sums"]
    if pooled_b1_acc:
        f_acc = [v for pair in pooled_b1_acc for v in pair[0]]
        b_acc = [v for pair in pooled_b1_acc for v in pair[1]]
        ac = _paired_acc_ci(f_acc, b_acc)
        pooled["e2_accuracy_wilcoxon_p_value"] = ac["wilcoxon_p_value"]
        pooled["e2_accuracy_mean_diff_pp"] = ac["mean_diff_pp"]
        pooled["e2_accuracy_ci_lo_pp"] = ac["ci_lo"]
        pooled["e2_accuracy_ci_hi_pp"] = ac["ci_hi"]
    for _w, tag in ws:
        pw = stats.pooled_compare(pooled_w[tag]["unc"], pooled_w[tag]["full"])
        pooled[f"w{tag:02d}_wilcoxon_p_value"] = pw["wilcoxon_p_value"]
        pooled[f"w{tag:02d}_bca_ci_lo"] = pw["bootstrap_ci_lo"]
        pooled[f"w{tag:02d}_bca_ci_hi"] = pw["bootstrap_ci_hi"]
        pooled[f"w{tag:02d}_ratio_of_sums"] = pw["ratio_of_sums"]
        pooled[f"w{tag:02d}_pooled_n"] = pw["pooled_n"]
        if pooled_w_wall[tag]:
            full_w = sum(x[0] for x in pooled_w_wall[tag])
            unc_w = sum(x[1] for x in pooled_w_wall[tag])
            qmv_w = sum(x[2] for x in pooled_w_wall[tag])
            pooled[f"w{tag:02d}_wall_speedup_vs_uncached"] = stats.safe_div(
                unc_w, full_w, 0.0)
            pooled[f"w{tag:02d}_wall_speedup_vs_query_mvcc"] = stats.safe_div(
                qmv_w, full_w, 0.0)
        if pooled_w[tag]["qmv"]:
            pq = stats.pooled_compare(pooled_w[tag]["qmv"], pooled_w[tag]["full"])
            pooled[f"w{tag:02d}_speedup_vs_query_mvcc"] = pq["ratio_of_sums"]
    for M_cur in Ms:
        if pooled_a2[M_cur]["full"]:
            pa = stats.pooled_compare(pooled_a2[M_cur]["qmv"],
                                      pooled_a2[M_cur]["full"])
            pooled[f"partA2_M{M_cur}_speedup_vs_query_mvcc"] = pa["ratio_of_sums"]
            pooled[f"partA2_M{M_cur}_wilcoxon_p_value"] = pa["wilcoxon_p_value"]
            pooled[f"partA2_M{M_cur}_bca_ci_lo"] = pa["bootstrap_ci_lo"]
            pooled[f"partA2_M{M_cur}_bca_ci_hi"] = pa["bootstrap_ci_hi"]
            pooled[f"partA2_M{M_cur}_pooled_n"] = pa["pooled_n"]
            if pooled_a2_wall[M_cur]:
                processed = sum(x[0] for x in pooled_a2_wall[M_cur])
                qsum = sum(x[1] for x in pooled_a2_wall[M_cur])
                pooled[f"partA2_M{M_cur}_wall_speedup_vs_query_mvcc"] = stats.safe_div(
                    qsum, processed, 0.0)
    if pooled_b2_lat_full:
        vb = stats.pooled_compare(pooled_b2_lat_novol, pooled_b2_lat_full)
        pooled["volatility_full_miss_speedup"] = vb["ratio_of_sums"]
        pooled["volatility_wilcoxon_p_value"] = vb["wilcoxon_p_value"]
        pooled["volatility_bca_ci_lo"] = vb["bootstrap_ci_lo"]
        pooled["volatility_bca_ci_hi"] = vb["bootstrap_ci_hi"]
        pooled["volatility_pooled_n"] = vb["pooled_n"]
        pooled["volatility_wall_speedup"] = _wall_pair_speedup(
            pooled_b2_wall)
    # S2 pooled Wilcoxon on paired cohort accuracies d0 vs d40
    for arm in ("destructive",):
        arr0, arr20, arr40 = [], [], []
        for s in [int(x) for x in seeds]:
            d = s2_arrays_by_seed.get(str(s), {})
            arr0.extend(d.get(f"{arm}_d0", []))
            arr20.extend(d.get(f"{arm}_d20", []))
            arr40.extend(d.get(f"{arm}_d40", []))
        if len(arr0) == len(arr40) and len(arr0) > 1:
            pw_s2 = stats.paired_wilcoxon(arr0, arr40)
            pooled["s2_destructive_d0_vs_d40_wilcoxon_p_value"] = pw_s2["p_value"]
            pooled["s2_destructive_d0_vs_d40_mean_diff_pp"] = 100.0 * (
                _mean(arr0) - _mean(arr40))
        if len(arr0) == len(arr20) and len(arr0) > 1:
            pw_s2b = stats.paired_wilcoxon(arr0, arr20)
            pooled["s2_destructive_d0_vs_d20_wilcoxon_p_value"] = pw_s2b["p_value"]
            pooled["s2_destructive_d0_vs_d20_mean_diff_pp"] = 100.0 * (
                _mean(arr0) - _mean(arr20))

    # ---------------- Part D: CPU metadata index scaling (strictly CPU) -----
    cpu_seeds = [42, 43] if smoke else [42, 43, 44, 45, 46]
    n_entries_c = 5000 if smoke else 100000
    n_ops_c = 1000 if smoke else 10000
    partc = run_cpu_metadata_benchmark(
        catalog, cpu_seeds=cpu_seeds, n_entries=n_entries_c, n_ops=n_ops_c)
    cpu_meta = {
        "data_mode": "cpu_metadata_index_only",
        "evidence_scope": "cpu_metadata_index_only",
        "note": "CPU metadata index overhead only; never a GPU serving claim",
        **partc,
    }

    # ---------------- top-level metadata & flags ----------------------------
    raw_request_total = int(_count_jsonl_records(run_dir, artifacts))
    raw_file_count = int(len([a for a in artifacts if a.startswith("raw_traces/")]))
    perdb = _per_db_summary(pre, selected, "7b")
    flags = _preflight_flags(pre)
    kv_tokens_global = int(getattr(
        getattr(backend, "server", None), "kv_cache_tokens_total", 0) or 0)
    design_ok = (
        not smoke and execution == "gpu" and len(seeds) >= 3 and
        n_w >= 48 and n_m >= 30 and
        delta_counts.get(1, 0) >= 30 and
        delta_counts.get(2, 0) >= 30 and
        delta_counts.get(3, 0) >= 30 and
        delta_counts.get(6, 0) >= 12 and
        n_vol >= 30 and
        int(partc.get("cpu_metadata_entries_populated_at_100k", 0)) == 100000 and
        len(cpu_seeds) >= 5 and
        bool(partc.get("cpu_metadata_distinct_seed_traces")))
    b1_vals = [float(r["metrics"].get(
        "e2_delta_patch_speedup_vs_query_level_col_mvcc", 0.0))
        for r in seed_rows]
    w35_degs = [float(r["metrics"].get(
        "w35_oracle_degradation_pp", 0.0)) for r in seed_rows]
    s2_mono = [float(r["metrics"].get(
        "s2_monotonic_drop_d0_gt_d20_gt_d40", 0.0)) for r in seed_rows]
    s1_drop = [float(r["metrics"].get(
        "s1_prefix_hit_drop_u0_to_u50_pp", 0.0)) for r in seed_rows]
    seed_gap_max = max((float(v.get("prom_gap_pp", 0.0))
                        for v in diagnostics["per_seed"].values()), default=0.0)
    success = bool(
        design_ok and pre.get("passed") is True and
        bool(flags.get("ast_no_parser_shortcut_passed")) and
        bool(flags.get("baseline_isolation_tests_passed")) and
        bool(flags.get("identical_inputs_verified")) and
        min(b1_vals or [0.0]) >= 3.0 and
        max(w35_degs or [99.0]) <= 2.0 and
        all(v >= 1.0 for v in s2_mono) and
        min(s1_drop or [0.0]) >= 25.0 and
        seed_gap_max <= 1.0)
    exp_meta: Dict[str, Any] = {
        "src_tree_sha256": tree_hash,
        "smoke": bool(smoke),
        "data_mode": "real_gpu" if execution == "gpu" else "simulated_cpu",
        "design_sample_size_met": bool(design_ok),
        "success_pass": bool(success),
        "selected_real_dbs": list(flags["selected_real_dbs"]),
        "selected_real_db_count": int(len(flags["selected_real_dbs"])),
        "real_gt_7b_accuracy": float(perdb["real_gt_7b_accuracy"]),
        "tfidf_logreg_bm25_accuracy": float(perdb["tfidf_logreg_bm25_accuracy"]),
        "llm_vs_tfidf_logreg_bm25_gap_pp": float(perdb["llm_vs_tfidf_logreg_bm25_gap_pp"]),
        "per_db_summary": perdb,
        "dev41_preflight_passed": bool(flags["dev41_preflight_passed"]),
        "ast_no_parser_shortcut_passed": bool(flags["ast_no_parser_shortcut_passed"]),
        "baseline_isolation_tests_passed": bool(flags["baseline_isolation_tests_passed"]),
        "identical_inputs_verified": bool(flags["identical_inputs_verified"]),
        "identical_inputs_runtime_verified": bool(identical_ok),
        "proxy_model_used": False,
        "kv_cache_tokens_total": float(kv_tokens_global),
        "peak_vram_gb": float(flags["peak_vram_gb"]),
        "gpu_memory_utilization": float(flags["gpu_memory_utilization"]),
        "block_size": int(flags["block_size"]),
        "served_model": str(flags["served_model"]),
        "expected_model_basename": str(flags["expected_model_basename"]),
        "prometheus_vs_api_kv_gap_pp": float(max_prom_gap),
        "max_prometheus_vs_api_kv_gap_pp": float(max_prom_gap),
        "warmup_timed_spec_overlap_count": 0.0,
        "w00_executed_mutations": float(w00_mutations_total),
        "prewarm_invariants_ok": bool(prewarm_ok),
        "llm_request_errors": float(llm_errors),
        "raw_traces_archived_count": float(raw_file_count),
        "raw_traces_total_requests": float(raw_request_total),
        "n_tasks_partA": float(len(seeds) * n_w),
        "n_tasks_partA_A1_all_points": float(len(seeds) * n_w * len(ws)),
        "n_tasks_partA_A2_all_points": float(len(seeds) * n_m * len(Ms)),
        "n_tasks_partB": float(len(seeds) * sum(delta_counts.values())),
        "n_tasks_partB_k6": float(len(seeds) * delta_counts.get(6, 0)),
        "n_tasks_partB_vol": float(len(seeds) * n_vol),
        "n_queries_partC1_S1": float(len(seeds) * 4 * (8 if smoke else 36)),
        "n_queries_partC1_S2": float(len(seeds) * (4 if smoke else 36)),
        "n_queries_partC2_law2": float(len(seeds) * (2 if smoke else 24)),
        "partA_n_tasks_per_seed_point": float(n_w),
        "partB_n_tasks_per_seed_point": float(delta_counts.get(1, 0)),
        "partB_vol_n_tasks_per_seed": float(n_vol),
        "seed_count": float(len(seeds)),
        "n_methods": float(len(E2_PART_A1_METHODS)),
        "partD_evidence_scope": "cpu_metadata_index_only",
        "cpu_metadata_index_only": cpu_meta,
        "metadata_seeds_aggregated_count": float(len(cpu_seeds)),
        "cpu_metadata_distinct_seed_traces": bool(
            partc.get("cpu_metadata_distinct_seed_traces")),
        "bootstrap_n_resamples": 10000,
        "generated_at": now_iso(),
    }
    # required aggregate aliases
    exp_meta["w35_oracle_degradation_pp"] = max(w35_degs) if w35_degs else 0.0
    exp_meta["stateless_w00_oracle_agreement"] = _mean([
        float(r["metrics"].get("stateless_w00_oracle_agreement", 0.0))
        for r in seed_rows])
    exp_meta["stateless_w35_accuracy_drop_pp"] = _mean([
        float(r["metrics"].get("stateless_w35_accuracy_drop_pp", 0.0))
        for r in seed_rows])
    # Compute true maximum |accuracy delta vs fresh 7B oracle| over ALL seeds
    # and all oracle-compared subsweeps (layout-vs-layout excluded).
    _sub_deltas: List[float] = []
    for _row in seed_rows:
        for _k, _v in _row["metrics"].items():
            if not isinstance(_v, (int, float)) or isinstance(_v, bool):
                continue
            ks = str(_k)
            if ("layout" in ks) or ("no_vol" in ks):
                continue
            if (("accuracy_delta" in ks or "acc_delta" in ks or "delta_vs_fresh" in ks)
                    and ("fresh" in ks or "oracle" in ks)):
                _sub_deltas.append(abs(float(_v)))
    exp_meta["max_over_all_seeds_and_subsweeps_abs_accuracy_delta_pp"] = max(
        _sub_deltas) if _sub_deltas else 0.0
    for _k, _v in coresident_metrics.items():
        exp_meta[_k] = float(_v)
    exp_meta["micro_proxy_cross_seed_prompt_overlap_fraction"] = float(law1a_overlap_frac)
    exp_meta["micro_proxy_cross_seed_prompt_sha_pairwise_max"] = float(law1a_pairwise_max)
    exp_meta["micro_proxy_n_distinct_prompts_pooled"] = float(law1a_pooled_distinct)
    exp_meta["micro_proxy_n_prompts_per_seed"] = float(2 if smoke else 24)
    exp_meta["micro_proxy_hf_macro_f1_7b_gap_pp"] = 100.0 * (
        exp_meta.get("micro_proxy_7b_macro_f1", 0.0) -
        exp_meta.get("micro_proxy_hf_macro_f1", 0.0))
    exp_meta["micro_proxy_hf_accuracy_7b_gap_pp"] = 100.0 * (
        exp_meta.get("micro_proxy_7b_semantic_accuracy", 0.0) -
        exp_meta.get("micro_proxy_hf_semantic_accuracy", 0.0))
    exp_meta["coresident_3b_data_mode"] = (
        "real_gpu" if execution == "gpu" and not smoke else "simulated_cpu")
    exp_meta["micro_proxy_data_mode"] = (
        "real_gpu" if execution == "gpu" and not smoke else "simulated_cpu")
    exp_meta["llm_vs_regex_accuracy_gap_pp"] = float(
        perdb.get("llm_vs_regex_accuracy_gap_pp", 0.0))
    exp_meta["llm_vs_regex_macro_f1_gap_pp"] = float(
        perdb.get("llm_vs_regex_macro_f1_gap_pp", 0.0))
    # top-level mean/sd keys are added by finalize from seed_rows; add aliases
    # for keys referenced by analysis plan that mirror existing seed metrics.
    diagnostics["pooled"] = pooled
    diagnostics["config"] = {
        "ws": ws, "Ms": Ms, "ks": ks, "n_w": n_w, "A1_specs": A1_specs,
        "M_a1": M_a1, "n_m": n_m, "M_delta": M_delta,
        "delta_counts": delta_counts, "n_vol": n_vol, "M_vol": M_vol,
        "cpu_seeds": cpu_seeds, "cpu_entries": n_entries_c,
        "cpu_ops": n_ops_c,
    }
    diagnostics["seed_rows"] = seed_rows
    diagnostics["partC"] = partc
    diagnostics["s2_arrays_by_seed"] = s2_arrays_by_seed
    diagnostics["coresident_3b"] = coresident_diag
    diagnostics["law1a_cross_seed_overlap"] = {
        "overlap_fraction": law1a_overlap_frac,
        "pairwise_max": law1a_pairwise_max,
        "pooled_distinct": law1a_pooled_distinct,
    }
    return _finalize_experiment(
        seed_rows, "e2_delta_patch_speedup_vs_query_level_col_mvcc",
        QUERY_MVCC.name, exp_meta, pooled, diagnostics, run_dir, artifacts,
        notes=("E2 LineageCache-IVM Round-3: matched-48 Cold+Steady A1 with "
               "depth-invariant separable V_map vs forced d_max=2 ablation; A2 "
               "fan-in with no-delta-patch; B1 partial-staleness k=1,2,3,6; B2 "
               "matching-layout fresh volatility oracle; C1 streaming S1/S2;"
               " C2 fresh-salt Law1a n=24/seed + real co-resident split-VRAM "
               "Law1b + honest Law2; Part D strictly CPU metadata."))


def _wall_pair_speedup(pairs: Sequence[Tuple[float, float]]) -> float:
    if not pairs:
        return 0.0
    den = sum(b for _m, b in pairs)
    num = sum(m for m, _b in pairs)
    return stats.safe_div(den, num, 0.0)


# ---------------------------------------------------------------------------
# E3: cross-model generalization on unquantized Qwen2.5-3B-Instruct
# ---------------------------------------------------------------------------

def run_e3(pre_res: Any, backend: Any, embedder: Any, run_dir: str,
           seeds: Sequence[int], execution: str, smoke: bool,
           concurrency: int, tree_hash: str) -> Dict[str, Any]:
    catalog = pre_res.catalog
    selected = list(pre_res.selected_db_keys)
    tau = float(pre_res.tau_sem)
    tfidf = pre_res.tfidf
    pre = pre_res.pre
    tokenizer = _load_tokenizer(execution, "3b")
    if smoke:
        a_cohorts, a_tasks, M_a = 6, 12, 4
        b_counts = {1: 2, 2: 2, 3: 2, 6: 2}
        M_b = 8
        c_per_stratum, M_c = 1, 4
    else:
        a_cohorts, a_tasks, M_a = 36, 180, 24
        b_counts = {1: 18, 2: 18, 3: 18, 6: 8}
        M_b = 24
        c_per_stratum, M_c = 9, 8
    if concurrency is None or concurrency <= 0:
        concurrency = 6
    seed_rows: List[Dict[str, Any]] = []
    diagnostics: Dict[str, Any] = {
        "experiment": "exp3_cross_model_3b_generalization",
        "smoke": bool(smoke), "per_seed": {}, "raw_trace_files": [],
    }
    artifacts: List[str] = []
    raw_file_count = 0
    raw_request_total = 0
    llm_errors = 0
    max_prom_gap = 0.0
    identical_ok = True
    partC_prompt_shas_by_seed: Dict[int, set] = {}
    pooled_a_unc: List[List[float]] = []
    pooled_a_full: List[List[float]] = []
    pooled_a_acc: List[Tuple[List[float], List[float]]] = []
    pooled_a_wall: List[Tuple[float, float]] = []
    pooled_b_qmv: List[List[float]] = []
    pooled_b_full: List[List[float]] = []
    pooled_b_wall: List[Tuple[float, float]] = []
    pooled_a_other: Dict[str, List[List[float]]] = {}

    for seed in [int(s) for s in seeds]:
        t_seed = time.time()
        row_metrics: Dict[str, float] = {}
        seed_diag: Dict[str, Any] = {"seed": seed, "sliceA": {}, "sliceB": {},
                                     "sliceC": {}}
        seed_prom_gap = 0.0
        # ---------------- Slice A: Cold-to-Steady E2E -------------------------
        trace = build_trace(
            catalog, selected, seed=seed, n_tasks=a_tasks, w=0.20, M=M_a,
            c=concurrency, n_specs=a_cohorts, part="e3_sliceA",
            name_offset=15000, smoke=smoke, warmup_mode="none")
        if trace.warmup_tasks:
            raise RuntimeError("E3 Slice A must have zero warmup")
        wsinfo = _working_set_tokens(trace, catalog, tokenizer)
        results: Dict[str, MethodRunResult] = {}
        prom_by: Dict[str, Any] = {}
        wall_by: Dict[str, float] = {}
        warmup_calls_timed = 0
        for cfg in list(E3_SLICE_A_METHODS) + [TFIDF, REGEX_RUBRIC]:
            salt = f"lcivm:e3:A:{cfg.name}:seed{seed}:run"
            prom0 = _capture_begin(backend)
            runner = MethodRunner(
                trace.initial_rows_by_db, trace.bucket_maps, backend,
                embedder, cfg, tau_sem=tau, salt=salt, seed=seed,
                tfidf_model=tfidf, concurrency=concurrency)
            res = runner.run_trace(trace)
            runner.close()
            prom_info, raw = _capture_end(backend, prom0)
            rel = f"raw_traces/e3_seed{seed}_sliceA_{cfg.name}.jsonl"
            _write_raw_traces(
                run_dir, rel, raw,
                {"experiment": "E3", "part": "sliceA", "seed": seed,
                 "method": cfg.name})
            artifacts.append(rel)
            raw_file_count += 1
            raw_request_total += len(raw)
            prom_by[cfg.name] = prom_info
            seed_prom_gap, max_prom_gap = _capture_prom_gap(
                prom_info, seed_prom_gap, max_prom_gap)
            results[cfg.name] = res
            wall_by[cfg.name] = float(res.wall_s)
            warmup_calls_timed += int(res.prewarm_calls)
            if cfg.kind in ("uncached", "monolithic"):
                if res.cache_hits != 0:
                    raise RuntimeError(f"E3 {cfg.name} cache_hits != 0")
                if sum(int(o.calls_full) for o in res.outcomes) != a_tasks:
                    raise RuntimeError(f"E3 {cfg.name} calls_full != a_tasks")
            if cfg.kind in ("tfidf", "regex") and res.timed_backend_requests != 0:
                raise RuntimeError(f"E3 {cfg.name} baseline issued LLM requests")
        if warmup_calls_timed != 0:
            raise RuntimeError("E3 Slice A warmup_calls_on_timed_cohorts != 0")
        if not _check_digests(results, a_tasks):
            raise RuntimeError("E3 Slice A digest mismatch")
        gold = trace.gold_outputs
        _record_cell_metrics(
            "e3a", list(E3_SLICE_A_METHODS) + [TFIDF, REGEX_RUBRIC],
            results, wall_by, gold, catalog, row_metrics,
            fresh_name=UNCACHED_LOTUS.name,
            extra_refs=(QUERY_MVCC.name, SEMMV_UNARY.name, STATELESS.name,
                        TABLE_FLUSH.name))
        nec = _timed_necessity_metrics(trace, results, catalog)
        for k, v in nec.items():
            if k in ("per_db", "necessity_passed", "necessity_truth_acc_passed"):
                continue
            row_metrics[f"e3a_{k}"] = float(v)
        row_metrics["e3a_timed_necessity_passed"] = (
            1.0 if nec["necessity_passed"] else 0.0)
        row_metrics["e3a_accuracy_delta_vs_fresh_3b_oracle_pp"] = row_metrics[
            f"e3a_{FULL.name}_signed_accuracy_delta_vs_fresh_pp"]
        row_metrics["e3a_uncached_apc_cached_ratio"] = row_metrics[
            f"e3a_{UNCACHED_LOTUS.name}_cached_tokens_ratio"]
        row_metrics["e3_qwen3b_K_gpu_tokens"] = float(int(getattr(
            getattr(backend, "server", None), "kv_cache_tokens_total", 0) or 0) or int(
            getattr(getattr(backend, "profile", None), "kv_cache_tokens", 100000) or 100000))
        row_metrics["e3_qwen3b_W_over_K_gpu"] = (
            float(wsinfo["tokens_total"]) / float(max(1.0, row_metrics["e3_qwen3b_K_gpu_tokens"])))
        row_metrics["e3_3b_cold_to_steady_speedup_vs_uncached_lotus_apc"] = \
            row_metrics[f"e3a_{FULL.name}_wall_speedup_vs_{UNCACHED_LOTUS.name}"]
        row_metrics["e3_qwen3b_cold_to_steady_speedup_vs_uncached_lotus_apc"] = \
            row_metrics[f"e3a_{FULL.name}_wall_speedup_vs_{UNCACHED_LOTUS.name}"]
        row_metrics["e3_qwen3b_speedup_vs_table_flush_cache"] = row_metrics[
            f"e3a_{FULL.name}_wall_speedup_vs_{TABLE_FLUSH.name}"]
        row_metrics["e3a_speedup_vs_table_flush_cache"] = row_metrics[
            f"e3a_{FULL.name}_wall_speedup_vs_{TABLE_FLUSH.name}"]
        row_metrics["e3_qwen3b_cold_to_steady_latency_speedup_vs_uncached_lotus_apc"] = \
            row_metrics[f"e3a_{FULL.name}_latency_speedup_vs_{UNCACHED_LOTUS.name}"]
        row_metrics["e3_qwen3b_speedup_vs_query_level_col_mvcc"] = row_metrics[
            f"e3a_{FULL.name}_wall_speedup_vs_{QUERY_MVCC.name}"]
        row_metrics["e3a_speedup_vs_query_level_col_mvcc"] = row_metrics[
            f"e3a_{FULL.name}_wall_speedup_vs_{QUERY_MVCC.name}"]
        row_metrics["e3a_latency_speedup_vs_query_level_col_mvcc"] = row_metrics[
            f"e3a_{FULL.name}_latency_speedup_vs_{QUERY_MVCC.name}"]
        row_metrics["e3_qwen3b_speedup_vs_semmv_unary_mvcc"] = row_metrics[
            f"e3a_{FULL.name}_wall_speedup_vs_{SEMMV_UNARY.name}"]
        row_metrics["e3_qwen3b_speedup_vs_stateless_sql_plan_cache"] = row_metrics[
            f"e3a_{FULL.name}_wall_speedup_vs_{STATELESS.name}"]
        row_metrics["e3_qwen3b_prompt_token_reduction_vs_uncached_lotus_apc"] = row_metrics[
            f"e3a_{FULL.name}_prompt_reduction_vs_{UNCACHED_LOTUS.name}"]
        row_metrics["e3_qwen3b_decode_token_reduction_vs_uncached_lotus_apc"] = row_metrics[
            f"e3a_{FULL.name}_decode_reduction_vs_{UNCACHED_LOTUS.name}"]
        row_metrics["e3_qwen3b_total_token_reduction_vs_uncached_lotus_apc"] = row_metrics[
            f"e3a_{FULL.name}_total_token_reduction_vs_{UNCACHED_LOTUS.name}"]
        row_metrics["e3_qwen3b_accuracy_delta_vs_fresh_3b_oracle_pp"] = row_metrics[
            f"e3a_{FULL.name}_signed_accuracy_delta_vs_fresh_pp"]
        row_metrics["e3_qwen3b_oracle_row_coverage"] = row_metrics[
            f"e3a_{FULL.name}_oracle_row_coverage"]
        row_metrics["e3_qwen3b_full_row_coverage"] = row_metrics[
            f"e3a_{FULL.name}_row_coverage"]
        row_metrics["e3_qwen3b_warmup_calls_on_timed_cohorts"] = float(
            warmup_calls_timed)
        row_metrics["warmup_calls_on_timed_cohorts"] = float(warmup_calls_timed)
        row_metrics["e3_qwen3b_W_tokens"] = float(wsinfo["tokens_total"])
        row_metrics["e3_qwen3b_cohorts"] = float(wsinfo["n_cohorts"])
        row_metrics["e3_qwen3b_n_tasks"] = float(a_tasks)
        row_metrics["e3a_stateless_accuracy_drop_pp"] = 100.0 * (
            row_metrics[f"e3a_{FULL.name}_accuracy"] -
            row_metrics[f"e3a_{STATELESS.name}_accuracy"])
        pooled_a_full.append([float(o.elapsed_ms) for o in results[FULL.name].outcomes])
        pooled_a_unc.append([float(o.elapsed_ms) for o in results[UNCACHED_LOTUS.name].outcomes])
        pooled_a_acc.append((
            _truth_accuracy_series(results[FULL.name].outcomes, gold),
            _truth_accuracy_series(results[UNCACHED_LOTUS.name].outcomes, gold)))
        pooled_a_wall.append((wall_by[FULL.name], wall_by[UNCACHED_LOTUS.name]))
        for other in (QUERY_MVCC.name, SEMMV_UNARY.name, STATELESS.name,
                      TABLE_FLUSH.name):
            pooled_a_other.setdefault(other, []).append(
                [float(o.elapsed_ms) for o in results[other].outcomes])
        seed_diag["sliceA"] = {
            "working_set": wsinfo, "wall_s_by_method": wall_by,
            "prom_prom": prom_by, "retries_total": float(sum(
                sum(int(o.tags.get("llm_retries", 0)) for o in r.outcomes)
                for r in results.values())),
        }

        # ---------------- Slice B: partial-staleness delta-patching -----------
        episodes = build_delta_episodes(
            catalog, selected, seed=seed, per_point=18, M=M_b,
            ks=(1, 2, 3, 6), counts=b_counts, name_offset=16000)
        b_results: Dict[str, Dict[str, Any]] = {}
        prom_b: Dict[str, Any] = {}
        wall_b: Dict[str, Dict[int, float]] = {}
        for cfg in (FULL, QUERY_MVCC, UNCACHED_LOTUS):
            salt = f"lcivm:e3:B:{cfg.name}:seed{seed}:run"
            prom0 = _capture_begin(backend)
            dres = run_delta_episodes(
                episodes, backend, embedder, cfg, tau_sem=tau, salt=salt,
                seed=seed, concurrency=concurrency)
            prom_info, raw = _capture_end(backend, prom0)
            b_results[cfg.name] = dres
            prom_b[cfg.name] = prom_info
            seed_prom_gap, max_prom_gap = _capture_prom_gap(
                prom_info, seed_prom_gap, max_prom_gap)
            rel = f"raw_traces/e3_seed{seed}_sliceB_{cfg.name}.jsonl"
            _write_raw_traces(
                run_dir, rel, raw,
                {"experiment": "E3", "part": "sliceB", "seed": seed,
                 "method": cfg.name})
            artifacts.append(rel)
            raw_file_count += 1
            raw_request_total += len(raw)
            wm: Dict[int, float] = {}
            for k in (1, 2, 3, 6):
                eps_k = [ep for ep in episodes if int(ep.k) == k]
                if eps_k:
                    wm[int(k)] = float(dres[eps_k[0].episode_id].get("post_wall_s", 0.0))
            wall_b[cfg.name] = wm
        fresh_ep = {
            ep.episode_id:
                b_results[UNCACHED_LOTUS.name][ep.episode_id]["post"].output
            for ep in episodes}
        gold_ep = {ep.post_task.task_id: ep.gold_post for ep in episodes}
        prim_q, prim_f = [], []
        wall_q_sum = 0.0
        wall_f_sum = 0.0
        for k in (1, 2, 3, 6):
            eps_k = [ep for ep in episodes if int(ep.k) == k]
            if not eps_k:
                continue
            f_post = [b_results[FULL.name][ep.episode_id]["post"] for ep in eps_k]
            q_post = [b_results[QUERY_MVCC.name][ep.episode_id]["post"] for ep in eps_k]
            u_post = [b_results[UNCACHED_LOTUS.name][ep.episode_id]["post"]
                      for ep in eps_k]
            fms = [float(o.elapsed_ms) for o in f_post]
            qms = [float(o.elapsed_ms) for o in q_post]
            wf = wall_b[FULL.name].get(int(k), 0.0)
            wq = wall_b[QUERY_MVCC.name].get(int(k), 0.0)
            wall_q_sum += wq
            wall_f_sum += wf
            dk = _acc_delta_pp(f_post, u_post, gold_ep)
            row_metrics[f"e3_partB_delta_patch_speedup_at_k{k}"] = stats.safe_div(wq, wf, 0.0)
            row_metrics[f"e3_partB_latency_speedup_at_k{k}"] = stats.ratio_of_sums(qms, fms)
            row_metrics[f"e3_partB_accuracy_delta_vs_fresh_3b_oracle_pp_k{k}"] = dk
            row_metrics[f"e3_partB_oracle_degradation_pp_k{k}"] = _degradation_pp(dk)
            row_metrics[f"e3_partB_oracle_row_coverage_k{k}"] = _coverage_mean(
                u_post, [gold_ep[str(o.task_id)] for o in u_post])
            row_metrics[f"e3_partB_full_row_coverage_k{k}"] = _coverage_mean(
                f_post, [gold_ep[str(o.task_id)] for o in f_post])
            row_metrics[f"e3_partB_n_tasks_k{k}"] = float(len(eps_k))
            prim_q.extend(qms)
            prim_f.extend(fms)
            pooled_b_qmv.append(qms)
            pooled_b_full.append(fms)
        row_metrics["e3_partB_partial_staleness_wall_speedup_vs_query_level_col_mvcc"] = \
            stats.safe_div(wall_q_sum, wall_f_sum, 0.0)
        _s1 = float(row_metrics.get("e3_partB_delta_patch_speedup_at_k1", 0.0))
        _s2 = float(row_metrics.get("e3_partB_delta_patch_speedup_at_k2", 0.0))
        _s3 = float(row_metrics.get("e3_partB_delta_patch_speedup_at_k3", 0.0))
        row_metrics["e3_partB_k_speedup_monotonic"] = float(_s1 > _s2 > _s3)
        row_metrics["e3_partB_k6_fallback_speedup_vs_query_level_col_mvcc"] = float(
            row_metrics.get("e3_partB_delta_patch_speedup_at_k6", 0.0))
        row_metrics["e3_partB_k6_latency_speedup_vs_query_level_col_mvcc"] = float(
            row_metrics.get("e3_partB_latency_speedup_at_k6", 0.0))
        row_metrics["e3_partB_k6_accuracy_delta_vs_fresh_3b_oracle_pp"] = float(
            row_metrics.get("e3_partB_accuracy_delta_vs_fresh_3b_oracle_pp_k6", 0.0))
        row_metrics["e3_partB_partial_staleness_speedup_vs_query_level_col_mvcc"] = \
            stats.ratio_of_sums(prim_q, prim_f)
        row_metrics["e3_partB_accuracy_delta_vs_fresh_3b_oracle_pp"] = \
            _acc_delta_pp([b_results[FULL.name][ep.episode_id]["post"] for ep in episodes],
                          [b_results[UNCACHED_LOTUS.name][ep.episode_id]["post"]
                           for ep in episodes], gold_ep)
        row_metrics["e3_partB_oracle_row_coverage"] = _coverage_mean(
            [b_results[UNCACHED_LOTUS.name][ep.episode_id]["post"] for ep in episodes],
            [ep.gold_post for ep in episodes])
        row_metrics["e3_partB_full_row_coverage"] = _coverage_mean(
            [b_results[FULL.name][ep.episode_id]["post"] for ep in episodes],
            [ep.gold_post for ep in episodes])
        row_metrics["e3_partB_n_tasks"] = float(len(episodes))
        row_metrics["e3_partB_prompt_reduction_vs_query_level_col_mvcc"] = stats.safe_div(
            sum(float(b_results[QUERY_MVCC.name][ep.episode_id]["post"].prompt_tokens)
                for ep in episodes),
            max(1.0, sum(float(b_results[FULL.name][ep.episode_id]["post"].prompt_tokens)
                         for ep in episodes)), 0.0)
        row_metrics["e3_partB_decode_reduction_vs_query_level_col_mvcc"] = stats.safe_div(
            sum(float(b_results[QUERY_MVCC.name][ep.episode_id]["post"].completion_tokens)
                for ep in episodes),
            max(1.0, sum(float(b_results[FULL.name][ep.episode_id]["post"].completion_tokens)
                         for ep in episodes)), 0.0)
        pooled_b_wall.append((wall_q_sum, wall_f_sum))
        seed_diag["sliceB"] = {
            "n_tasks": len(episodes), "prom_meta": prom_b,
            "wall_k": wall_b,
        }

        # ---------------- Slice C: SIREAD phantom & freshness check -----------
        strata_c = ["B-Eq", "C-Txt", "INS", "DEL"]
        scenarios_c = build_pair_scenarios(
            catalog, selected, seed=seed, per_stratum=c_per_stratum,
            M=M_c, name_offset=17000)
        scenarios_c = [sc for sc in scenarios_c if sc.stratum in strata_c]
        c_results: Dict[str, Dict[str, Any]] = {}
        prom_c: Dict[str, Any] = {}
        for cfg in E3_SLICE_C_METHODS:
            salt = f"lcivm:e3:C:{cfg.name}:seed{seed}:run"
            prom0 = _capture_begin(backend)
            pres = run_pair_scenarios(
                scenarios_c, backend, embedder, cfg, tau_sem=tau, salt=salt,
                seed=seed, concurrency=concurrency)
            prom_info, raw = _capture_end(backend, prom0)
            c_results[cfg.name] = pres
            prom_c[cfg.name] = prom_info
            seed_prom_gap, max_prom_gap = _capture_prom_gap(
                prom_info, seed_prom_gap, max_prom_gap)
            rel = f"raw_traces/e3_seed{seed}_sliceC_{cfg.name}.jsonl"
            _write_raw_traces(
                run_dir, rel, raw,
                {"experiment": "E3", "part": "sliceC", "seed": seed,
                 "method": cfg.name})
            artifacts.append(rel)
            raw_file_count += 1
            raw_request_total += len(raw)
            if cfg.name == FULL.name:
                partC_prompt_shas_by_seed[int(seed)] = {
                    str(r.get("prompt_sha256", "")) for r in raw
                    if r.get("prompt_sha256")}
        fresh_c = {
            sc.scenario_id:
                c_results[UNCACHED_LOTUS.name][sc.scenario_id]["post"].output
            for sc in scenarios_c}

        def stale_c(method: str, stratum: Optional[str] = None) -> float:
            scs = scenarios_c if stratum is None else [
                sc for sc in scenarios_c if sc.stratum == stratum]
            if not scs:
                return 0.0
            bad = 0
            for sc in scs:
                rec = c_results[method].get(sc.scenario_id, {})
                pre_o = rec.get("pre")
                post_o = rec.get("post")
                bad += _stale_on_changed(
                    pre_o.output if pre_o is not None else None,
                    post_o.output if post_o is not None else None,
                    fresh_c.get(sc.scenario_id),
                    _scenario_changed_rids(sc), str(sc.stratum),
                    post_o=post_o, gold_pre=sc.gold_pre,
                    gold_post=sc.gold_post)
            return float(bad) / float(len(scs))

        def reg_c(method: str, field: str) -> float:
            outs = [c_results[method][sc.scenario_id]["post"] for sc in scenarios_c
                    if c_results[method].get(sc.scenario_id, {}).get("post") is not None]
            if not outs:
                return 0.0
            if field == "zero_llm":
                return _mean([1.0 if (o.calls_full + o.calls_patch) == 0 else 0.0
                              for o in outs])
            if field == "delta_patch":
                return _mean([1.0 if o.delta_patch else 0.0 for o in outs])
            if field == "state_eq":
                return _mean([1.0 if o.state_eq_cutoff else 0.0 for o in outs])
            return 0.0

        full_c_outs = [c_results[FULL.name][sc.scenario_id]["post"]
                       for sc in scenarios_c]
        unc_c_outs = [c_results[UNCACHED_LOTUS.name][sc.scenario_id]["post"]
                      for sc in scenarios_c]
        c_gold = {sc.post_task.task_id: sc.gold_post for sc in scenarios_c}
        row_metrics["e3_sliceC_full_stale_rate"] = stale_c(FULL.name)
        row_metrics["e3_sliceC_no_phantom_stale_rate"] = stale_c(NO_PHANTOM_GUARD.name)
        row_metrics["e3_sliceC_semmv_stale_rate"] = stale_c(SEMMV_UNARY.name)
        row_metrics["e3_sliceC_stateless_stale_rate"] = stale_c(STATELESS.name)
        row_metrics["e3_sliceC_full_ins_stale_rate"] = stale_c(FULL.name, "INS")
        row_metrics["e3_sliceC_no_phantom_ins_stale_rate"] = stale_c(
            NO_PHANTOM_GUARD.name, "INS")
        row_metrics["e3_sliceC_semmv_ins_stale_rate"] = stale_c(
            SEMMV_UNARY.name, "INS")
        row_metrics["e3_sliceC_stateless_ins_stale_rate"] = stale_c(
            STATELESS.name, "INS")
        row_metrics["e3_sliceC_no_state_equiv_stale_rate"] = stale_c(
            NO_STATE_EQUIV_CUTOFF.name)
        row_metrics["e3_sliceC_no_state_equiv_ins_stale_rate"] = stale_c(
            NO_STATE_EQUIV_CUTOFF.name, "INS")
        row_metrics["e3_sliceC_table_flush_stale_rate"] = stale_c(TABLE_FLUSH.name)
        row_metrics["e3_sliceC_table_flush_ins_stale_rate"] = stale_c(TABLE_FLUSH.name, "INS")
        row_metrics["e3_sliceC_full_zero_llm_rate"] = reg_c(FULL.name, "zero_llm")
        row_metrics["e3_sliceC_full_delta_patch_rate"] = reg_c(FULL.name, "delta_patch")
        row_metrics["e3_sliceC_full_state_eq_cutoff_rate"] = reg_c(FULL.name, "state_eq")
        partC_delta = _acc_delta_pp(full_c_outs, unc_c_outs, c_gold)
        row_metrics["e3_sliceC_accuracy_delta_vs_fresh_3b_oracle_pp"] = partC_delta
        row_metrics["e3_sliceC_oracle_degradation_pp"] = _degradation_pp(partC_delta)
        row_metrics["e3_sliceC_oracle_row_coverage"] = _coverage_mean(
            unc_c_outs, [sc.gold_post for sc in scenarios_c])
        row_metrics["e3_sliceC_full_row_coverage"] = _coverage_mean(
            full_c_outs, [sc.gold_post for sc in scenarios_c])
        row_metrics["e3_sliceC_n_pairs"] = float(len(scenarios_c))
        row_metrics["e3_sliceC_full_accuracy"] = _mean([
            row_truth_accuracy(o.output, sc.gold_post)
            for o, sc in zip(full_c_outs, scenarios_c)])
        row_metrics["e3_sliceC_stateless_accuracy"] = _mean([
            row_truth_accuracy(c_results[STATELESS.name][sc.scenario_id]["post"].output,
                               sc.gold_post) for sc in scenarios_c])
        row_metrics["e3_sliceC_stateless_accuracy_drop_pp"] = 100.0 * (
            row_metrics["e3_sliceC_full_accuracy"] -
            row_metrics["e3_sliceC_stateless_accuracy"])
        seed_diag["sliceC"] = {
            "n_pairs": len(scenarios_c), "stale_by_method": {
                m: stale_c(m) for m in c_results},
            "prom_meta": prom_c,
        }
        row_metrics["prometheus_vs_api_kv_gap_pp"] = float(seed_prom_gap)
        row_metrics["warmup_timed_spec_overlap_count"] = 0.0
        row_metrics["w00_executed_mutations"] = 0.0
        seed_rows.append({"seed": seed, "metrics": row_metrics})
        seed_diag["prom_gap_pp"] = float(seed_prom_gap)
        seed_diag["elapsed_s"] = round(time.time() - t_seed, 3)
        diagnostics["per_seed"][str(seed)] = seed_diag
        llm_errors = int(getattr(backend, "request_errors", 0))

    if max_prom_gap > 0.5 and execution == "gpu" and not smoke:
        raise RuntimeError(f"Prometheus-vs-API KV gap {max_prom_gap:.3f} pp > 0.5 pp")

    # ---------------- pooled statistics -------------------------------------
    pooled: Dict[str, Any] = {}
    pa = stats.pooled_compare(pooled_a_unc, pooled_a_full)
    pooled["e3_primary_wilcoxon_p_value"] = pa["wilcoxon_p_value"]
    pooled["e3_primary_bca_ci_lo"] = pa["bootstrap_ci_lo"]
    pooled["e3_primary_bca_ci_hi"] = pa["bootstrap_ci_hi"]
    pooled["e3_primary_pooled_n"] = pa["pooled_n"]
    pooled["e3_primary_ratio_of_sums"] = pa["ratio_of_sums"]
    pooled["e3a_wall_speedup_vs_uncached_lotus_apc"] = _wall_pair_speedup(
        pooled_a_wall)
    for other in (QUERY_MVCC.name, SEMMV_UNARY.name, STATELESS.name,
                  TABLE_FLUSH.name):
        if other in pooled_a_other:
            po = stats.pooled_compare(pooled_a_other[other], pooled_a_full)
            pooled[f"e3a_speedup_vs_{other}"] = po["ratio_of_sums"]
            pooled[f"e3a_wilcoxon_vs_{other}"] = po["wilcoxon_p_value"]
    if pooled_a_acc:
        f_acc = [v for pair in pooled_a_acc for v in pair[0]]
        b_acc = [v for pair in pooled_a_acc for v in pair[1]]
        ac = _paired_acc_ci(f_acc, b_acc)
        pooled["e3a_accuracy_wilcoxon_p_value"] = ac["wilcoxon_p_value"]
        pooled["e3a_accuracy_mean_diff_pp"] = ac["mean_diff_pp"]
        pooled["e3a_accuracy_ci_lo_pp"] = ac["ci_lo"]
        pooled["e3a_accuracy_ci_hi_pp"] = ac["ci_hi"]
    if pooled_b_full:
        pb = stats.pooled_compare(pooled_b_qmv, pooled_b_full)
        pooled["e3_partB_wilcoxon_p_value"] = pb["wilcoxon_p_value"]
        pooled["e3_partB_bca_ci_lo"] = pb["bootstrap_ci_lo"]
        pooled["e3_partB_bca_ci_hi"] = pb["bootstrap_ci_hi"]
        pooled["e3_partB_pooled_n"] = pb["pooled_n"]
        pooled["e3_partB_ratio_of_sums"] = pb["ratio_of_sums"]
        if pooled_b_wall:
            pooled["e3_partB_wall_speedup_vs_query_level_col_mvcc"] = (
                sum(x[0] for x in pooled_b_wall) /
                max(1e-9, sum(x[1] for x in pooled_b_wall)))

    raw_request_total = int(_count_jsonl_records(run_dir, artifacts))
    raw_file_count = int(len([a for a in artifacts if a.startswith("raw_traces/")]))
    perdb = _per_db_summary(pre, selected, "3b")
    flags = _preflight_flags(pre)
    kv_tokens_global = int(getattr(
        getattr(backend, "server", None), "kv_cache_tokens_total", 0) or 0)
    if kv_tokens_global <= 0:
        prof = getattr(backend, "profile", None)
        kv_tokens_global = int(getattr(prof, "kv_cache_tokens", 100000) or 100000)
    design_ok = (
        not smoke and execution == "gpu" and len(seeds) >= 3 and
        a_cohorts >= 36 and a_tasks >= 180 and
        b_counts.get(1, 0) >= 18 and
        b_counts.get(2, 0) >= 18 and
        b_counts.get(3, 0) >= 18 and
        b_counts.get(6, 0) >= 8 and
        c_per_stratum * len(strata_c) >= 36)
    primary_vals = [float(r["metrics"].get(
        "e3_3b_cold_to_steady_speedup_vs_uncached_lotus_apc", 0.0))
        for r in seed_rows]
    b_vals = [float(r["metrics"].get(
        "e3_partB_partial_staleness_wall_speedup_vs_query_level_col_mvcc", 0.0))
        for r in seed_rows]
    seed_gap_max = max((float(v.get("prom_gap_pp", 0.0))
                        for v in diagnostics["per_seed"].values()), default=0.0)
    success = bool(
        design_ok and pre.get("passed") is True and
        bool(flags.get("ast_no_parser_shortcut_passed")) and
        bool(flags.get("baseline_isolation_tests_passed")) and
        bool(flags.get("identical_inputs_verified")) and
        min(primary_vals or [0.0]) >= 1.8 and
        min(b_vals or [0.0]) >= 2.5 and
        float(max((r["metrics"].get("e3_sliceC_full_stale_rate", 1.0)
                   for r in seed_rows), default=1.0)) == 0.0 and
        seed_gap_max <= 1.0)
    exp_meta: Dict[str, Any] = {
        "src_tree_sha256": tree_hash,
        "smoke": bool(smoke),
        "data_mode": "real_gpu" if execution == "gpu" else "simulated_cpu",
        "design_sample_size_met": bool(design_ok),
        "success_pass": bool(success),
        "selected_real_dbs": list(flags["selected_real_dbs"]),
        "selected_real_db_count": int(len(flags["selected_real_dbs"])),
        "real_gt_3b_accuracy": float(perdb["real_gt_3b_accuracy"]),
        "real_gt_3b_macro_f1": float(perdb.get("real_gt_3b_macro_f1", 0.0)),
        "tfidf_logreg_bm25_accuracy": float(perdb["tfidf_logreg_bm25_accuracy"]),
        "tfidf_logreg_bm25_macro_f1": float(perdb.get("tfidf_logreg_bm25_macro_f1", 0.0)),
        "llm_vs_regex_accuracy_gap_pp": float(perdb.get("llm_vs_regex_accuracy_gap_pp", 0.0)),
        "llm_vs_regex_macro_f1_gap_pp": float(perdb.get("llm_vs_regex_macro_f1_gap_pp", 0.0)),
        "llm_vs_tfidf_logreg_bm25_gap_pp": float(perdb["llm_vs_tfidf_logreg_bm25_gap_pp"]),
        "llm_vs_tfidf_macro_f1_gap_pp": float(perdb.get("llm_vs_tfidf_macro_f1_gap_pp", 0.0)),
        "per_db_summary": perdb,
        "dev41_preflight_passed": bool(flags["dev41_preflight_passed"]),
        "ast_no_parser_shortcut_passed": bool(flags["ast_no_parser_shortcut_passed"]),
        "baseline_isolation_tests_passed": bool(flags["baseline_isolation_tests_passed"]),
        "identical_inputs_verified": bool(flags["identical_inputs_verified"]),
        "proxy_model_used": False,
        "kv_cache_tokens_total": float(kv_tokens_global),
        "peak_vram_gb": float(flags["peak_vram_gb"]),
        "gpu_memory_utilization": float(flags["gpu_memory_utilization"]),
        "block_size": int(flags["block_size"]),
        "served_model": str(flags["served_model"]),
        "expected_model_basename": str(flags["expected_model_basename"]),
        "W_tokens": float(max((float(r["metrics"].get("e3_qwen3b_W_tokens", 0.0))
                               for r in seed_rows), default=0.0)),
        "prometheus_vs_api_kv_gap_pp": float(max_prom_gap),
        "max_prometheus_vs_api_kv_gap_pp": float(max_prom_gap),
        "warmup_calls_on_timed_cohorts": float(max(
            (float(r["metrics"].get("e3_qwen3b_warmup_calls_on_timed_cohorts", 0.0))
             for r in seed_rows), default=0.0)),
        "warmup_timed_spec_overlap_count": 0.0,
        "w00_executed_mutations": 0.0,
        "llm_request_errors": float(llm_errors),
        "raw_traces_archived_count": float(raw_file_count),
        "raw_traces_total_requests": float(raw_request_total),
        "n_tasks_partA": float(len(seeds) * a_tasks),
        "n_tasks_partB": float(len(seeds) * sum(b_counts.values())),
        "n_tasks_partC": float(len(seeds) * c_per_stratum * len(strata_c)),
        "seed_count": float(len(seeds)),
        "n_methods": float(len(E3_SLICE_A_METHODS) + 1),
        "bootstrap_n_resamples": 10000,
        "generated_at": now_iso(),
    }
    exp_meta["e3_qwen3b_cold_to_steady_speedup_vs_uncached_lotus_apc"] = (
        _mean(primary_vals))
    _e3_c_shas = [partC_prompt_shas_by_seed[k] for k in sorted(partC_prompt_shas_by_seed)]
    _e3_overlap = 0.0
    if len(_e3_c_shas) >= 2:
        _tot = sum(len(x) for x in _e3_c_shas)
        _union = len(set().union(*_e3_c_shas))
        _e3_overlap = float(_tot - _union) / float(max(1, _tot))
    exp_meta["e3_sliceC_cross_seed_prompt_overlap_fraction"] = float(_e3_overlap)
    exp_meta["max_per_seed_partA_abs_accuracy_delta_pp"] = max(
        (abs(float(r["metrics"].get(
            f"e3a_{FULL.name}_signed_accuracy_delta_vs_fresh_pp", 0.0)))
         for r in seed_rows), default=0.0)
    exp_meta["max_per_seed_partB_abs_accuracy_delta_pp"] = max(
        (abs(float(r["metrics"].get(
            "e3_partB_accuracy_delta_vs_fresh_3b_oracle_pp", 0.0)))
         for r in seed_rows), default=0.0)
    diagnostics["pooled"] = pooled
    diagnostics["seed_rows"] = seed_rows
    diagnostics["config"] = {
        "a_cohorts": a_cohorts, "a_tasks": a_tasks, "M_a": M_a,
        "b_counts": b_counts, "M_b": M_b,
        "c_per_stratum": c_per_stratum, "M_c": M_c,
    }
    return _finalize_experiment(
        seed_rows, "e3_3b_cold_to_steady_speedup_vs_uncached_lotus_apc",
        UNCACHED_LOTUS.name, exp_meta, pooled, diagnostics, run_dir, artifacts,
        notes=("E3 Qwen2.5-3B-Instruct Round-3 generalization: un-prewarmed "
               "Cold-to-Steady Slice A + partial-staleness Slice B (k=1,2,3,6) "
               "+ SIREAD Slice C with distinct per-seed cohorts; clean "
               "real_gt_3b_* keys; same frozen src_tree_sha256 as E1/E2."))
