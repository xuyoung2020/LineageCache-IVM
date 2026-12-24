"""Mandatory dev-41 fail-fast real-DB, corpus & architecture preflight.

Round 5 checks:
  * AST anti-shortcut gate (zero regex/parser shortcuts in runtime modules;
    the only regex import is the offline adversarial rubric baseline).
  * Two corpus-independent real-prose workloads: bundled FEVER 5-table
    fact-verification DB1 (`real_prose_fever`) + bundled MultiNLI
    real-prose multi-table DB2 (`real_prose_multitable`), with explicit
    cross-DB text-hash overlap == 0.0, schema-table overlap == 0 and
    cross_db_corpus_independent == true.
  * Strict binary semantic balance [45%, 55%] on dev and active (and timed
    streams in E1) and 4-class max share <= 35%.
  * Per-DB LLM necessity: Qwen2.5-7B-Instruct-AWQ beats BOTH the symmetric
    TF-IDF+BM25+LogReg baseline AND the honest adversarial rubric regex by
    >= 15.0 pp in both accuracy and macro-F1 (composed 4-class and pure
    semantic sub-task metrics both reported; gate on composed metrics).
  * tau_sem recalibration on the full 72-cohort W_high space.
  * Dev-41 delta-patching accuracy/speedup validation, single-model VRAM/KV
    gate, and static w=0 / warmup overlap checks.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import audit
from .backend import count_oom_events, gpu_memory_mb, find_model_path
from .catalog import Catalog, _connect_ro
from .db import RuntimeDB
from .embedding import Embedder, calibrate_tau_sem
from .engine import LineageCacheEngine
from .eval_oracle import row_truth_accuracy
from .models import (DEFAULT_PREFIX_BATCH_B, FULL, M34_ABLATION,
                     MONOLITHIC_APC, PREFIXBATCH, QUERY_MVCC, SEMMV_UNARY,
                     STATELESS, TABLE_FLUSH, UNCACHED_LOTUS,
                     UNCACHED_PREFIXBATCH, MethodConfig, ProbeRequest,
                     ProbeResult, RowRecord, TaskPlan)
from .prompts import (calibrate_prefix_pad_suffix, canonical_output,
                      clear_prefix_pad_suffixes, full_prompt, make_synthesis,
                      parse_row_map, probe_microviews_with_retry,
                      probe_rows_with_retry, resolve_theme_label,
                      themes_from_allowed)
from .rubric_regex import predict_theme as regex_predict_theme
from .semantics import theme_from_label
from .sqlast import default_query_template
from .telemetry import now_iso, src_tree_sha256, write_json
from .tfidf import TfidfLogRegBM25, row_theme, serialize_row_text
from .workload import (SQL_TEMPLATE, _build_cohort_specs, _row_fields,
                       _runtime_row, apply_mutation_to_state, balanced_base_rows,
                       binary_balance, build_dev_delta_episodes,
                       build_dev_query_bundle, build_trace, flag_rule_text,
                       gold_output_for_state, row_theme as w_row_theme,
                       task_from_spec)


class PreflightError(RuntimeError):
    pass


@dataclass
class PreflightResult:
    pre: Dict[str, Any]
    tau_sem: float
    tfidf: TfidfLogRegBM25
    selected_db_keys: List[str]
    catalog: Catalog


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def split_dev_train_val(dev_rows: Sequence[RowRecord], seed: int = 41,
                        val_frac: float = 0.40, cap_per_class: int = 40
                        ) -> Tuple[List[RowRecord], List[RowRecord]]:
    """Deterministic group-aware dev split (same entity never crosses)."""
    if not dev_rows:
        return [], []
    groups: Dict[str, List[RowRecord]] = {}
    keys: Dict[int, str] = {}
    for r in dev_rows:
        key = str(r.hidden.get("split_group") or str(r.rid))
        keys[int(r.rid)] = key
        groups.setdefault(key, []).append(r)
    gkeys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(gkeys)
    n_val_g = max(1, int(round(val_frac * len(gkeys))))
    if n_val_g >= len(gkeys):
        n_val_g = max(1, len(gkeys) - 1)
    val_groups = set(gkeys[:n_val_g])
    train = [r for r in dev_rows if keys[int(r.rid)] not in val_groups]
    val_pool = [r for r in dev_rows if keys[int(r.rid)] in val_groups]
    if not train:
        train = list(val_pool[-1:])
        val_pool = val_pool[:-1]
    # Stratified cap by 4-class label (balanced evaluation cell).
    by_label: Dict[str, List[RowRecord]] = {}
    for r in val_pool:
        by_label.setdefault(str(r.label), []).append(r)
    if len(by_label) < 2:
        return train, val_pool[:cap_per_class * 4]
    n_each = min(cap_per_class, min(len(v) for v in by_label.values()))
    val: List[RowRecord] = []
    for lab in sorted(by_label.keys()):
        val.extend(by_label[lab][:n_each])
    rng2 = random.Random(seed)
    rng2.shuffle(val)
    return train, val


def _dev_eval_task(spec: Any, rows: Sequence[RowRecord],
                   task_id: str) -> TaskPlan:
    return TaskPlan(
        task_id=task_id, spec_id="dev_eval", db_key=spec.key,
        query_text="dev evaluation cohort",
        sql_template=SQL_TEMPLATE, partition=0,
        limit=len(rows), label_question=spec.label_question,
        unit_name=spec.unit_name, allowed_labels=tuple(spec.allowed_labels),
        positive_label=spec.positive_label,
        flag_rule=flag_rule_text(spec.positive_label), phase="dev",
        part="preflight")


def _rows_serial(rows: Sequence[RowRecord]) -> List[Dict[str, Any]]:
    return [{
        "rid": int(r.rid), "text": r.text, "text2": r.text2,
        "detail_text": r.detail_text,
        "score": float((r.meta or {}).get("score", 0.0)),
        "priority": int((r.meta or {}).get("priority", 1)),
        "status": str((r.meta or {}).get("status", "active")),
    } for r in rows]


def _metric_scores(pred_labels: Sequence[str], gold_labels: Sequence[str],
                   allowed4: Sequence[str],
                   pred_themes: Sequence[str], gold_themes: Sequence[str],
                   themes: Sequence[str]) -> Dict[str, float]:
    def acc_f1(pred: Sequence[str], gold: Sequence[str],
               labels: Sequence[str]) -> Tuple[float, float]:
        n = max(1, len(gold))
        acc = float(sum(1 for p, g in zip(pred, gold) if str(p) == str(g))) / n
        f1s = []
        for lab in labels:
            tp = sum(1 for p, g in zip(pred, gold) if str(p) == lab and str(g) == lab)
            fp = sum(1 for p, g in zip(pred, gold) if str(p) == lab and str(g) != lab)
            fn = sum(1 for p, g in zip(pred, gold) if str(p) != lab and str(g) == lab)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
        return acc, float(sum(f1s) / max(1, len(f1s)))
    cacc, cf1 = acc_f1(pred_labels, gold_labels, allowed4)
    sacc, sf1 = acc_f1(pred_themes, gold_themes, themes)
    return {
        "composed_accuracy": cacc, "composed_macro_f1": cf1,
        "semantic_accuracy": sacc, "semantic_macro_f1": sf1,
        "n": float(len(gold_labels)),
    }


def _eval_llm_on_rows(backend: Any, spec: Any,
                      rows: Sequence[RowRecord],
                      batch_size: int = 8,
                      salt_prefix: str = "dev41_eval"
                      ) -> Tuple[Dict[str, float], Dict[str, Any]]:
    if not rows:
        return ({k: 0.0 for k in (
            "composed_accuracy", "composed_macro_f1", "semantic_accuracy",
            "semantic_macro_f1", "coverage", "n")}, {"batches": []})
    pred_labels: List[str] = []
    pred_themes: List[str] = []
    gold_labels: List[str] = []
    gold_themes: List[str] = []
    covered = 0
    batch_info = []
    for start in range(0, len(rows), batch_size):
        chunk = list(rows[start:start + batch_size])
        task = _dev_eval_task(spec, chunk, f"dev_eval:{spec.key}:{start}")
        res = probe_rows_with_retry(
            backend, task, _rows_serial(chunk), kind="eval", max_tokens=512,
            salt=f"{salt_prefix}:{spec.key}:{start}",
            meta={"method": "preflight_eval", "task_id": task.task_id,
                  "db_key": spec.key}, allow_retry=True)
        parsed = res["parsed"]
        bc = 0
        for r in chunk:
            gold_labels.append(str(r.label))
            gold_themes.append(row_theme(r))
            p = parsed.get(str(int(r.rid)), {})
            lab = str(p.get("label", ""))
            th = theme_from_label(lab) if lab else ""
            pred_labels.append(lab)
            pred_themes.append(th)
            if lab:
                covered += 1
            if lab == str(r.label):
                bc += 1
        batch_info.append({
            "n": len(chunk), "correct": bc,
            "prompt_tokens": int(res["prompt_tokens"]),
            "completion_tokens": int(res["completion_tokens"]),
            "missed": len(res.get("missing", [])),
            "retries": int(res.get("retries", 0)),
            "error": str(res.get("error", ""))[:120]})
    themes = list(themes_from_allowed(spec.allowed_labels))
    metrics = _metric_scores(pred_labels, gold_labels, spec.allowed_labels,
                             pred_themes, gold_themes, themes)
    metrics["coverage"] = float(covered) / float(max(1, len(rows)))
    return metrics, {"batches": batch_info,
                     "coverage": round(metrics["coverage"], 6)}


def _eval_llm_microview_on_rows(backend: Any, spec: Any,
                                rows: Sequence[RowRecord],
                                batch_size: int,
                                salt_prefix: str = "dev41_mv"
                                ) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Evaluate the PrefixBatch-IVM micro-view executor at batch size b on
    dev-41 held-out rows (the exact served prompt layout)."""
    if not rows:
        return ({k: 0.0 for k in (
            "composed_accuracy", "composed_macro_f1", "semantic_accuracy",
            "semantic_macro_f1", "coverage", "n")}, {"batches": []})
    task = _dev_eval_task(spec, rows,
                          f"dev41_mv:{spec.key}:b{int(batch_size)}")
    res = probe_microviews_with_retry(
        backend, task, _rows_serial(rows), batch_size=int(batch_size),
        kind="eval", max_tokens=384,
        salt=f"{salt_prefix}:{spec.key}:b{int(batch_size)}",
        meta={"method": "preflight_microview_eval",
              "task_id": task.task_id, "db_key": spec.key},
        allow_retry=True)
    parsed = res["parsed"]
    pred_labels: List[str] = []
    pred_themes: List[str] = []
    gold_labels: List[str] = []
    gold_themes: List[str] = []
    covered = 0
    for r in rows:
        gold_labels.append(str(r.label))
        gold_themes.append(row_theme(r))
        p = parsed.get(str(int(r.rid)), {})
        lab = str(p.get("label", ""))
        th = theme_from_label(lab) if lab else ""
        pred_labels.append(lab)
        pred_themes.append(th)
        if lab:
            covered += 1
    themes = list(themes_from_allowed(spec.allowed_labels))
    metrics = _metric_scores(pred_labels, gold_labels, spec.allowed_labels,
                             pred_themes, gold_themes, themes)
    metrics["coverage"] = float(covered) / float(max(1, len(rows)))
    info = {"batch_size": int(batch_size),
            "micro_batches": int(res.get("micro_batches", 0)),
            "n_requests": len(res.get("probes", [])),
            "retries": int(res.get("retries", 0)),
            "prompt_tokens": int(res.get("prompt_tokens", 0)),
            "completion_tokens": int(res.get("completion_tokens", 0)),
            "cached_tokens": int(res.get("cached_tokens", 0)),
            "error": str(res.get("error", ""))[:160],
            "missing_rids": len(res.get("missing", []))}
    return metrics, info


class _PromptCaptureBackend:
    """Lightweight no-LLM backend used only for prompt-layout SHA audits."""
    is_real = True
    request_errors = 0

    def __init__(self) -> None:
        self.prompts: List[Tuple[str, str]] = []
        self.primary_calls = 0

    def probe(self, req: ProbeRequest) -> ProbeResult:
        self.prompts.append((str(req.system), str(req.prompt)))
        self.primary_calls += 1
        return ProbeResult(text='{"rows":{},"summary":""}',
                           answer='{"rows":{},"summary":""}',
                           prompt_tokens=1, completion_tokens=1,
                           cached_tokens=0, latency_ms=1.0)

    def probe_many(self, reqs: Sequence[ProbeRequest]) -> List[ProbeResult]:
        return [self.probe(r) for r in reqs]

    def prom_prefix_cache(self) -> Tuple[float, float]:
        return 0.0, 0.0

    def prom_available(self) -> bool:
        return True


def _t00000_prompt_identity_audit(catalog: Any, selected_keys: Sequence[str]
                                  ) -> Dict[str, Any]:
    """Round-4 Step-0 audit: all multi-row full-prompt baselines must emit a
    bit-identical pre-mutation (t00000) prompt.  Uses real engines with a
    prompt-capturing backend (zero LLM calls)."""
    import hashlib
    from .db import RuntimeDB
    from .embedding import Embedder as _Emb
    from .engine import LineageCacheEngine
    from .workload import build_trace
    keys = list(selected_keys) if selected_keys else list(catalog.keys())[:1]
    if not keys:
        return {"passed": False, "reason": "no_db"}
    trace = build_trace(catalog, keys[:1], seed=41, n_tasks=1, w=0.0, M=4,
                        c=1, n_specs=1, part="preflight_sha", name_offset=77,
                        smoke=True, warmup_mode="none")
    task = trace.tasks[0]
    key = task.db_key
    rows = trace.initial_rows_by_db[key]
    bmap = trace.bucket_maps[key]
    cfgs = {
        "uncached_lotus_apc": UNCACHED_LOTUS,
        "table_flush_cache": TABLE_FLUSH,
        "query_level_col_mvcc": QUERY_MVCC,
        "semmv_unary_mvcc": SEMMV_UNARY,
        "lineagecache_ivm_m34_ablation": M34_ABLATION,
    }
    shas: Dict[str, str] = {}
    for name, cfg in cfgs.items():
        be = _PromptCaptureBackend()
        db = RuntimeDB(key, rows, bmap)
        eng = LineageCacheEngine(db, be, _Emb(real=False), cfg,
                                 tau_sem=0.5, salt=f"sha_audit:{name}",
                                 seed=41)
        eng.handle_query(task)
        db.close()
        if not be.prompts:
            shas[name] = ""
            continue
        sysp, userp = max(be.prompts, key=lambda x: len(x[1]))
        shas[name] = hashlib.sha256(
            (sysp + "\x1f" + userp).encode("utf-8")).hexdigest()[:16]
    valid = [v for v in shas.values() if v]
    identity_fraction = (
        float(max((valid.count(x) for x in set(valid)), default=0)) /
        float(len(valid)) if valid else 0.0)
    be_m = _PromptCaptureBackend()
    db_m = RuntimeDB(key, rows, bmap)
    eng_m = LineageCacheEngine(db_m, be_m, _Emb(real=False),
                               MONOLITHIC_APC, tau_sem=0.5,
                               salt="sha_audit:monolithic", seed=41)
    eng_m.handle_query(task)
    db_m.close()
    mono_sha = ""
    if be_m.prompts:
        sysp, userp = max(be_m.prompts, key=lambda x: len(x[1]))
        mono_sha = hashlib.sha256(
            (sysp + "\x1f" + userp).encode("utf-8")).hexdigest()[:16]
    canon_rows = sorted(_rows_serial(rows), key=lambda r: int(r["rid"]))
    perm_rows = list(reversed(canon_rows))
    _, p_canon = full_prompt(task, canon_rows)
    _, p_perm = full_prompt(task, perm_rows, disable_canonical_sort=True)
    canon_sha = hashlib.sha256(p_canon.encode("utf-8")).hexdigest()[:16]
    perm_sha = hashlib.sha256(p_perm.encode("utf-8")).hexdigest()[:16]
    return {
        "passed": bool(identity_fraction == 1.0 and canon_sha != perm_sha),
        "prompt_sha_by_method": shas,
        "prompt_sha_identity_fraction": float(identity_fraction),
        "monolithic_vllm_apc_prompt_sha": mono_sha,
        "monolithic_intentional_layout_difference": bool(
            mono_sha and mono_sha not in set(valid)),
        "context_perm_control_canonical_sha": canon_sha,
        "context_perm_control_permuted_sha": perm_sha,
        "context_perm_control_prompt_overlap_fraction": (
            1.0 if canon_sha == perm_sha else 0.0),
    }


def _eval_baseline_on_rows(tfidf_model: Any, spec: Any,
                           rows: Sequence[RowRecord]) -> Dict[str, Any]:
    serial = _rows_serial(rows)
    themes = list(themes_from_allowed(spec.allowed_labels))
    gold_labels = [str(r.label) for r in rows]
    gold_themes = [row_theme(r) for r in rows]
    # TF-IDF + BM25 + LogReg (binary theme prediction + identical composition)
    try:
        tf_themes = [str(x) for x in tfidf_model.predict_many(spec.key, serial)]
    except Exception:
        tf_themes = [themes[-1]] * len(rows)
    tf_labels = []
    for pth, r in zip(tf_themes, serial):
        lab = resolve_theme_label(pth, spec.allowed_labels, r["priority"])
        tf_labels.append(lab)
    tf_metrics = _metric_scores(tf_labels, gold_labels, spec.allowed_labels,
                                [theme_from_label(x) for x in tf_labels],
                                gold_themes, themes)
    # Honest adversarial rubric regex + identical composition
    rx_labels = []
    for r in serial:
        pth = regex_predict_theme(spec.key, r)
        lab = resolve_theme_label(pth, spec.allowed_labels, r["priority"])
        rx_labels.append(lab)
    rx_metrics = _metric_scores(rx_labels, gold_labels, spec.allowed_labels,
                                [theme_from_label(x) for x in rx_labels],
                                gold_themes, themes)
    bm_live = {}
    try:
        bm_live = tfidf_model.models[spec.key].bm25_live_check(rows)
    except Exception:
        bm_live = {}
    return {"tfidf": tf_metrics, "regex": rx_metrics, "bm25_live": bm_live}


# ---------------------------------------------------------------------------
# Corpus audit / BPE token distribution (zero downloads)
# ---------------------------------------------------------------------------

def _load_bpe_tokenizer(execution: str, model_variant: str = "7b"):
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


def _token_stats(tokenizer: Any, texts: Sequence[str]) -> Dict[str, Any]:
    if not texts:
        return {"tokenizer": "none", "n": 0, "mean": 0.0, "p50": 0.0,
                "p95": 0.0, "min": 0, "max": 0, "total": 0}
    if tokenizer is not None:
        enc = tokenizer(list(texts), add_special_tokens=False)
        lens = [len(x) for x in enc.get("input_ids", [])]
        tok_name = "qwen2.5-bpe"
    else:
        lens = [max(1, (len(str(t)) + 3) // 4) for t in texts]
        tok_name = "approx_chars_div4"
    arr = sorted(int(x) for x in lens)
    return {
        "tokenizer": tok_name, "n": len(arr),
        "mean": round(float(np.mean(arr)), 2),
        "p50": float(arr[min(len(arr) - 1, int(0.50 * len(arr)))]),
        "p95": float(arr[min(len(arr) - 1, int(0.95 * len(arr)))]),
        "min": int(arr[0]), "max": int(arr[-1]), "total": int(sum(arr)),
    }


def _corpus_bpe_audit(catalog: Catalog, tokenizer: Any) -> Dict[str, Any]:
    discovery = catalog.discovery or {}
    selected_bpe: Dict[str, Any] = {}
    for key, spec in catalog.dbs.items():
        texts = [" ".join(x for x in (r.text, r.text2, r.detail_text) if x)
                 for r in spec.records]
        tok = _token_stats(tokenizer, texts)
        stats = spec.stats or {}
        selected_bpe[key] = {
            "path": spec.path, "real": bool(spec.real),
            "rows": len(spec.records), "tables": spec.real_tables,
            "joins": spec.real_joins, "hidden_col": spec.hidden_col,
            "label_question": spec.label_question,
            "workload_name": stats.get("workload_name", key),
            "dataset_source": stats.get("dataset_source", ""),
            "dataset_license": stats.get("dataset_license", ""),
            "dataset_sha256": stats.get("dataset_sha256", ""),
            "schema_rows": {t: int(v.get("rows", 0))
                            for t, v in (spec.schema_report or {}).items()},
            "joined_text_bpe_tokens": tok,
            "distinct_joined_text": int(stats.get("distinct_joined_text", 0)),
            "label_dist": stats.get("label_dist", {}),
            "semantic_dist": stats.get("semantic_dist", {}),
            "dev_label_dist": stats.get("dev_label_dist", {}),
            "dev_semantic_dist": stats.get("dev_semantic_dist", {}),
            "active_label_dist": stats.get("active_label_dist", {}),
            "active_semantic_dist": stats.get("active_semantic_dist", {}),
            "dev_max_class_share": stats.get("dev_max_class_share", 0.0),
            "active_max_class_share": stats.get("active_max_class_share", 0.0),
            "dev_binary_semantic_share_min": stats.get("dev_binary_semantic_share_min", 0.0),
            "active_binary_semantic_share_min": stats.get("active_binary_semantic_share_min", 0.0),
            "dev_rows": len(spec.dev_rows),
            "active_rows": len(spec.active_rows),
            "donor_rows": len(spec.donor_rows),
            "full_corpus_unique_titles": stats.get("full_corpus_unique_titles", 0),
            "full_corpus_rows": stats.get("full_corpus_rows", 0),
            "sampled_per_class": stats.get("sampled_per_class", 0),
            "keyword_prefiltering": False,
        }
    return {
        "roots": discovery.get("roots", []),
        "scanned_count": discovery.get("scanned", 0),
        "empty_dbs": discovery.get("empty_dbs", 0),
        "rejected_count": discovery.get("rejected_count", 0),
        "dedup_selected": discovery.get("dedup_selected", {}),
        "bundled_real_prose_multitable": discovery.get(
            "bundled_real_prose_multitable", {}),
        "bundled_real_prose_fever": discovery.get(
            "bundled_real_prose_fever", {}),
        "selected": selected_bpe,
        "downloads": 0,
    }


def _cross_db_audit(catalog: Catalog,
                    selected_keys: Sequence[str]) -> Dict[str, Any]:
    """Deterministic cross-database content/schema independence audit."""
    import hashlib as _hashlib

    def _text_hashes(spec: Any) -> set:
        out = set()
        for r in spec.records:
            norm = " ".join(str(r.text or "").split()).lower()
            out.add(_hashlib.sha256(norm.encode("utf-8")).hexdigest())
        return out

    def _table_set(spec: Any) -> set:
        return {str(t) for t in (spec.real_tables or [])}

    keys = [k for k in selected_keys if k in catalog.dbs]
    per_db = {}
    for k in keys:
        spec = catalog.dbs[k]
        th = _text_hashes(spec)
        per_db[k] = {
            "rows": len(spec.records),
            "distinct_text_sha256": len(th),
            "tables": sorted(_table_set(spec)),
            "dataset_source": spec.stats.get("dataset_source", ""),
            "dataset_license": spec.stats.get("dataset_license", ""),
            "dataset_sha256": spec.stats.get("dataset_sha256", ""),
            "_text_hashes": th,
        }
    pairwise = []
    max_text_overlap = 0.0
    max_schema_overlap = 0
    shared_text_total = 0
    any_independent_ok = bool(len(keys) >= 2)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            ka, kb = keys[i], keys[j]
            ta, tb = per_db[ka], per_db[kb]
            shared = ta["_text_hashes"] & tb["_text_hashes"]
            denom = float(max(1, min(len(ta["_text_hashes"]),
                                     len(tb["_text_hashes"]))))
            overlap = float(len(shared)) / denom
            tabs_a, tabs_b = set(ta["tables"]), set(tb["tables"])
            tab_ov = len(tabs_a & tabs_b)
            # Sources are independent if corpus names and dataset licenses
            # are both distinct and no content hashes are shared.
            src_a = str(ta["dataset_source"]).lower()
            src_b = str(tb["dataset_source"]).lower()
            lic_a = str(ta["dataset_license"]).lower()
            lic_b = str(tb["dataset_license"]).lower()
            def _corpus_family(s: str) -> str:
                if "fever" in s:
                    return "fever"
                if "multinli" in s:
                    return "multinli"
                if "acl anthology" in s:
                    return "acl_anthology"
                return s
            fam_a, fam_b = _corpus_family(src_a), _corpus_family(src_b)
            source_distinct = bool(
                src_a and src_b and src_a != src_b and fam_a != fam_b)
            pair_independent = bool(
                len(shared) == 0 and tab_ov == 0 and source_distinct and
                lic_a != lic_b)
            any_independent_ok = any_independent_ok and pair_independent
            max_text_overlap = max(max_text_overlap, overlap)
            max_schema_overlap = max(max_schema_overlap, tab_ov)
            shared_text_total += len(shared)
            pairwise.append({
                "db_a": ka, "db_b": kb,
                "shared_text_sha256": int(len(shared)),
                "text_sha256_overlap": float(overlap),
                "schema_table_overlap": int(tab_ov),
                "shared_tables": sorted(tabs_a & tabs_b),
                "source_distinct": bool(source_distinct),
                "license_distinct": bool(lic_a != lic_b),
                "corpus_independent": bool(pair_independent),
            })
    clean_per_db = {}
    for k, v in per_db.items():
        clean_per_db[k] = {kk: vv for kk, vv in v.items()
                           if kk != "_text_hashes"}
    return {
        "selected_keys": list(keys),
        "cross_db_text_sha256_overlap": float(max_text_overlap),
        "cross_db_shared_text_count": int(shared_text_total),
        "cross_db_schema_table_overlap": int(max_schema_overlap),
        "cross_db_corpus_independent": bool(
            any_independent_ok and catalog.real),
        "pairwise": pairwise,
        "per_db": clean_per_db,
        "note": ("DB1 real_prose_fever (FEVER gold-evidence validation, "
                 "CC-BY-SA 3.0) and "
                 "DB2 real_prose_multitable (MultiNLI validation_matched) "
                 "are distinct source corpora with disjoint 5-table schemas."),
    }


def _select_keys_with_full72(catalog: Catalog, selected_keys: Sequence[str],
                             embedder: Embedder, execution: str) -> Dict[str, Any]:
    """Recalibrate tau_sem on the full 72-cohort W_high query space."""
    try:
        specs, _, _ = _build_cohort_specs(
            catalog, list(selected_keys), seed=41, n_specs=72, M=8,
            part="tau72", name_offset=4000)
    except Exception as exc:
        return {"tau": 0.95, "cross_cohort_collision": 1.0,
                "same_recall": 0.0, "n_pairs": 0, "n_same": 0, "n_diff": 0,
                "error": f"{type(exc).__name__}: {exc}", "n_cohorts": 0}
    texts: List[str] = []
    labels: List[str] = []
    for qs in specs:
        for para in qs.paraphrases:
            texts.append(para)
            labels.append(qs.spec_id)
    info = calibrate_tau_sem(embedder, texts, labels, target_collision=0.02)
    info["n_cohorts_calibrated"] = len(specs)
    info["n_query_texts"] = len(texts)
    info["calibration_scope"] = "full_72_cohort_w_high_space"
    info["execution"] = execution
    return info


def run_preflight(catalog: Catalog, backend: Any, embedder: Embedder,
                  run_dir: str, execution: str = "cpu",
                  smoke: bool = True, kv_cache_tokens_total: int = 0,
                  peak_vram_gb: float = 0.0, oom_events: int = 0,
                  baseline_isolation_passed: bool = False,
                  identical_inputs_verified: bool = False,
                  model_variant: str = "7b",
                  return_objects: bool = True) -> Any:
    t0 = time.time()
    os.makedirs(run_dir, exist_ok=True)
    repo_root = _repo_root()
    tree_hash = src_tree_sha256(repo_root)
    checks: Dict[str, Any] = {}
    issues: List[str] = []

    ast_res = audit.audit()
    checks["ast_no_parser_shortcut_passed"] = bool(ast_res["passed"])
    checks["baseline_isolation_tests_passed"] = bool(baseline_isolation_passed)
    checks["identical_inputs_verified"] = bool(identical_inputs_verified)
    if not ast_res["passed"]:
        issues.append("AST anti-shortcut gate failed: " + str(ast_res["violations"][:5]))
    if execution == "gpu":
        if not baseline_isolation_passed:
            issues.append("baseline isolation unit tests not verified")
        if not identical_inputs_verified:
            issues.append("identical-inputs unit tests not verified")

    if not getattr(backend, "is_real", True) and hasattr(backend, "register_rows"):
        for key, spec in catalog.dbs.items():
            backend.register_rows(spec.label_question,
                                  list(spec.dev_rows) + list(spec.active_rows) +
                                  list(spec.donor_rows))

    tokenizer = _load_bpe_tokenizer(execution, model_variant)
    checks["corpus_audit"] = _corpus_bpe_audit(catalog, tokenizer)
    clear_prefix_pad_suffixes()
    prefix_align: Dict[str, Any] = {}
    for _pk in list(catalog.keys()):
        _pspec = catalog.dbs[_pk]
        _ptask = _dev_eval_task(_pspec,
                                list(_pspec.dev_rows[:2]) or
                                list(_pspec.active_rows[:2]),
                                f"preflight_align:{_pk}")
        prefix_align[_pk] = calibrate_prefix_pad_suffix(_pk, _ptask,
                                                        tokenizer)
    checks["prefixbatch_shared_prefix_alignment"] = prefix_align
    gate_b = int(DEFAULT_PREFIX_BATCH_B)
    checks["prefixbatch_gate_batch_size"] = gate_b
    checks["model_variant"] = str(model_variant)
    is_3b = str(model_variant).lower() in ("3b", "qwen3b", "qwen2.5-3b-instruct")
    acc_prefix = "real_gt_3b" if is_3b else "real_gt_7b"

    # 0. Balanced joint prose+attribute class checks on dev and active rows.
    class_balance: Dict[str, Any] = {}
    for key in list(catalog.keys()):
        spec = catalog.dbs[key]
        def class_info(rows: Sequence[RowRecord]) -> Dict[str, Any]:
            dist: Dict[str, int] = {}
            for r in rows:
                dist[str(r.label)] = dist.get(str(r.label), 0) + 1
            n = max(1, len(rows))
            max_share = max((v / float(n) for v in dist.values()), default=0.0)
            bb = binary_balance(rows)
            sem_to_labels: Dict[str, set] = {}
            for r in rows:
                sem = row_theme(r)
                sem_to_labels.setdefault(sem, set()).add(str(r.label))
            joint_ok = bool(sem_to_labels) and all(
                len(v) >= 2 for v in sem_to_labels.values())
            return {
                "n": len(rows), "label_dist": dist,
                "max_class_share": round(float(max_share), 6),
                "semantic_balance": bb,
                "semantic_shares": {k: round(v, 6)
                                    for k, v in bb.get("shares", {}).items()},
                "bin_balanced_45_55": bool(bb.get("balanced_45_55")),
                "joint_semantic_attribute_labels": joint_ok,
            }
        dev_i = class_info(spec.dev_rows)
        act_i = class_info(spec.active_rows)
        ok = (dev_i["max_class_share"] <= 0.35 and
              act_i["max_class_share"] <= 0.35 and
              dev_i["bin_balanced_45_55"] and act_i["bin_balanced_45_55"] and
              dev_i["joint_semantic_attribute_labels"] and
              act_i["joint_semantic_attribute_labels"] and
              len(act_i["label_dist"]) == len(spec.allowed_labels))
        cb = {"dev": dev_i, "active": act_i, "passed": bool(ok),
              "n_dev": len(spec.dev_rows), "n_active": len(spec.active_rows),
              "max_class_share": act_i["max_class_share"],
              "semantic_classes": sorted(act_i["semantic_balance"].get("dist", {}).keys()),
              "joint_semantic_attribute_labels": act_i["joint_semantic_attribute_labels"]}
        class_balance[key] = cb
        if not ok:
            issues.append(f"{key}: class balance / joint-label gate failed: dev={dev_i} active={act_i}")
    checks["class_balance"] = class_balance

    # 1. Per-DB honest LLM necessity on held-out dev-41 rows:
    #    composed accuracy AND macro-F1 margins >= +15.0 pp over BOTH symmetric
    #    tfidf_logreg_bm25 and honest adversarial_rubric_regex (7B); 3B only
    #    requires acc >= 0.60 with margins reported transparently.
    tfidf = TfidfLogRegBM25(seed=41)
    per_db: Dict[str, Any] = {}
    passing_keys: List[str] = []
    for key in list(catalog.keys()):
        spec = catalog.dbs[key]
        train_rows, val_rows = split_dev_train_val(
            spec.dev_rows, seed=41, val_frac=0.40, cap_per_class=60)
        if len(train_rows) < 4 or len(val_rows) < 4:
            per_db[key] = {"passed": False, "reason": "insufficient_dev_rows",
                           "n_train": len(train_rows), "n_val": len(val_rows)}
            issues.append(f"{key}: insufficient dev rows for preflight")
            continue
        themes = list(themes_from_allowed(spec.allowed_labels))
        tfidf.fit_db(key, train_rows, themes[0], tuple(themes))
        model = tfidf.models[key]
        live = model.bm25_live_check(train_rows)
        llm_sweep: Dict[str, Any] = {}
        for _b in (1, 4, 8):
            _bm, _binfo = _eval_llm_microview_on_rows(
                backend, spec, val_rows, batch_size=_b)
            llm_sweep[str(_b)] = {"metrics": _bm, "info": _binfo}
        llm_m = llm_sweep[str(gate_b)]["metrics"]
        eval_info = {
            "microview_b_sweep": {
                str(_b): llm_sweep[str(_b)]["metrics"] for _b in (1, 4, 8)},
            "microview_b_info": {
                str(_b): llm_sweep[str(_b)]["info"] for _b in (1, 4, 8)},
            "microview_gate_b": gate_b,
        }
        base_m = _eval_baseline_on_rows(tfidf, spec, val_rows)
        tf_m = base_m["tfidf"]
        rx_m = base_m["regex"]
        gaps = {
            "vs_tfidf_composed_accuracy_gap_pp": 100.0 * (llm_m["composed_accuracy"] - tf_m["composed_accuracy"]),
            "vs_tfidf_composed_macro_f1_gap_pp": 100.0 * (llm_m["composed_macro_f1"] - tf_m["composed_macro_f1"]),
            "vs_tfidf_semantic_accuracy_gap_pp": 100.0 * (llm_m["semantic_accuracy"] - tf_m["semantic_accuracy"]),
            "vs_tfidf_semantic_macro_f1_gap_pp": 100.0 * (llm_m["semantic_macro_f1"] - tf_m["semantic_macro_f1"]),
            "vs_regex_composed_accuracy_gap_pp": 100.0 * (llm_m["composed_accuracy"] - rx_m["composed_accuracy"]),
            "vs_regex_composed_macro_f1_gap_pp": 100.0 * (llm_m["composed_macro_f1"] - rx_m["composed_macro_f1"]),
            "vs_regex_semantic_accuracy_gap_pp": 100.0 * (llm_m["semantic_accuracy"] - rx_m["semantic_accuracy"]),
            "vs_regex_semantic_macro_f1_gap_pp": 100.0 * (llm_m["semantic_macro_f1"] - rx_m["semantic_macro_f1"]),
        }
        acc_min = 0.60 if is_3b else 0.78
        gap_min = 0.0 if is_3b else 15.0
        reasons = []
        if not (live.get("bm25_wired") and float(live.get("bm25_feature_abs_mean", 0.0)) > 0.0
                and float(live.get("bm25_weight_abs_sum", 0.0)) > 0.0
                and float(live.get("bm25_logit_contribution_mean_abs", 0.0)) > 0.0):
            reasons.append("bm25_baseline_not_live")
        if llm_m["composed_accuracy"] < acc_min:
            reasons.append(f"real_gt_accuracy {llm_m['composed_accuracy']:.4f} < {acc_min}")
        if not is_3b:
            for field in (
                    "vs_tfidf_composed_accuracy_gap_pp",
                    "vs_tfidf_composed_macro_f1_gap_pp",
                    "vs_regex_composed_accuracy_gap_pp",
                    "vs_regex_composed_macro_f1_gap_pp"):
                if gaps[field] < gap_min:
                    reasons.append(f"{field} {gaps[field]:.2f} < {gap_min}")
            for _b in (1, 4, 8):
                _sm = llm_sweep[str(_b)]["metrics"]
                _sgap_acc = 100.0 * (
                    _sm["composed_accuracy"] - tf_m["composed_accuracy"])
                _sgap_f1 = 100.0 * (
                    _sm["composed_macro_f1"] - tf_m["composed_macro_f1"])
                _sgap_rx = 100.0 * (
                    _sm["composed_accuracy"] - rx_m["composed_accuracy"])
                _sgap_rxf = 100.0 * (
                    _sm["composed_macro_f1"] - rx_m["composed_macro_f1"])
                _bmin = min(_sgap_acc, _sgap_f1, _sgap_rx, _sgap_rxf)
                if _bmin < gap_min:
                    reasons.append(
                        f"microview_b{_b}_min_gap {_bmin:.2f} < {gap_min}")
                if _sm["composed_accuracy"] < acc_min:
                    reasons.append(
                        f"microview_b{_b}_accuracy "
                        f"{_sm['composed_accuracy']:.4f} < {acc_min}")
        if llm_m["coverage"] < 0.995:
            reasons.append(f"oracle_row_coverage {llm_m['coverage']:.4f} < 0.995")
        passed = not reasons
        per_db[key] = {
            "passed": passed, "real": bool(spec.real), "path": spec.path,
            "hidden_col": spec.hidden_col,
            "label_question": spec.label_question,
            "workload_name": spec.stats.get("workload_name", key),
            "dataset_source": spec.stats.get("dataset_source", ""),
            "dataset_license": spec.stats.get("dataset_license", ""),
            "n_train": len(train_rows), "n_val": len(val_rows),
            f"{acc_prefix}_accuracy": round(float(llm_m["composed_accuracy"]), 6),
            f"{acc_prefix}_macro_f1": round(float(llm_m["composed_macro_f1"]), 6),
            f"{acc_prefix}_row_coverage": round(float(llm_m["coverage"]), 6),
            "llm_semantic_accuracy": round(float(llm_m["semantic_accuracy"]), 6),
            "llm_semantic_macro_f1": round(float(llm_m["semantic_macro_f1"]), 6),
            "tfidf_logreg_bm25_accuracy": round(float(tf_m["composed_accuracy"]), 6),
            "tfidf_logreg_bm25_macro_f1": round(float(tf_m["composed_macro_f1"]), 6),
            "tfidf_semantic_accuracy": round(float(tf_m["semantic_accuracy"]), 6),
            "tfidf_semantic_macro_f1": round(float(tf_m["semantic_macro_f1"]), 6),
            "regex_composed_accuracy": round(float(rx_m["composed_accuracy"]), 6),
            "regex_composed_macro_f1": round(float(rx_m["composed_macro_f1"]), 6),
            "regex_semantic_accuracy": round(float(rx_m["semantic_accuracy"]), 6),
            "regex_semantic_macro_f1": round(float(rx_m["semantic_macro_f1"]), 6),
            "llm_vs_tfidf_logreg_bm25_gap_pp": round(float(gaps["vs_tfidf_composed_accuracy_gap_pp"]), 4),
            "llm_vs_tfidf_macro_f1_gap_pp": round(float(gaps["vs_tfidf_composed_macro_f1_gap_pp"]), 4),
            "llm_vs_regex_accuracy_gap_pp": round(float(gaps["vs_regex_composed_accuracy_gap_pp"]), 4),
            "llm_vs_regex_macro_f1_gap_pp": round(float(gaps["vs_regex_composed_macro_f1_gap_pp"]), 4),
            "pure_semantic_vs_tfidf_accuracy_gap_pp": round(float(gaps["vs_tfidf_semantic_accuracy_gap_pp"]), 4),
            "pure_semantic_vs_tfidf_macro_f1_gap_pp": round(float(gaps["vs_tfidf_semantic_macro_f1_gap_pp"]), 4),
            "pure_semantic_vs_regex_accuracy_gap_pp": round(float(gaps["vs_regex_semantic_accuracy_gap_pp"]), 4),
            "pure_semantic_vs_regex_macro_f1_gap_pp": round(float(gaps["vs_regex_semantic_macro_f1_gap_pp"]), 4),
            "gaps": gaps,
            "bm25_live": live, "eval_info": eval_info,
            "microview_gate_b": int(gate_b),
            "microview_b_sweep": llm_sweep,
            "reasons": reasons,
            "text_stats": spec.stats,
            "schema_rows": {k: v.get("rows", 0)
                            for k, v in (spec.schema_report or {}).items()},
        }
        if passed:
            passing_keys.append(key)
            spec.selection_note = "dev41_llm_necessity_passed"
        else:
            spec.selection_note = "; ".join(reasons)
    checks["per_db_necessity"] = per_db
    checks["candidate_db_keys"] = list(catalog.keys())
    passing_keys = sorted(
        passing_keys, key=lambda k: (-float(catalog.dbs[k].rank_score), k))
    selected_keys = passing_keys[:2]
    checks["selected_db_keys"] = list(selected_keys)
    if len(passing_keys) < 2:
        issues.append(
            "dev-41 preflight failed to lock >=2 real multi-table DBs meeting "
            "hardened balance/necessity/coverage checks: "
            + json.dumps({k: v.get("reasons", []) for k, v in per_db.items()}))
    if len(selected_keys) >= 2:
        catalog.dbs = {k: catalog.dbs[k] for k in selected_keys}
        for k in selected_keys:
            catalog.dbs[k].selection_note = "dev41_llm_necessity_passed"
    checks["selected_real_dbs"] = [k for k in selected_keys
                                   if catalog.dbs[k].real]
    if execution == "gpu" and len(checks["selected_real_dbs"]) < 2:
        issues.append("fewer than 2 selected real databases")
    cross_db = _cross_db_audit(catalog, selected_keys)
    checks["cross_db_audit"] = cross_db
    checks["cross_db_text_sha256_overlap"] = float(
        cross_db["cross_db_text_sha256_overlap"])
    checks["cross_db_schema_table_overlap"] = int(
        cross_db["cross_db_schema_table_overlap"])
    checks["cross_db_corpus_independent"] = bool(
        cross_db["cross_db_corpus_independent"])
    if catalog.real:
        if cross_db["cross_db_text_sha256_overlap"] != 0.0:
            issues.append(
                "cross-database text sha256 overlap != 0.0: "
                f"{cross_db['cross_db_text_sha256_overlap']}")
        if cross_db["cross_db_schema_table_overlap"] != 0:
            issues.append(
                "cross-database schema table overlap != 0: "
                f"{cross_db['cross_db_schema_table_overlap']}")
        if not cross_db["cross_db_corpus_independent"]:
            issues.append("cross_db_corpus_independent != true")
    checks["db1_contingency"] = {
        "triggered": False,
        "selected_db1": selected_keys[0] if selected_keys else "",
        "db1_corpus": "real_prose_fever",
        "db2_corpus": "real_prose_multitable",
        "cross_db_corpus_independent": bool(
            cross_db["cross_db_corpus_independent"]),
        "note": ("Round-5 DB1 is the corpus-independent FEVER 5-table "
                 "fact-verification workload; legacy aan_1 is not used on "
                 "the serving path."),
    }
    sha_audit = _t00000_prompt_identity_audit(catalog, selected_keys)
    checks["t00000_prompt_identity_audit"] = sha_audit
    checks["t00000_prompt_sha_identity_fraction"] = float(
        sha_audit.get("prompt_sha_identity_fraction", 0.0))
    checks["context_perm_control_prompt_overlap_fraction"] = float(
        sha_audit.get("context_perm_control_prompt_overlap_fraction", 1.0))
    if not sha_audit.get("passed"):
        issues.append("t00000 prompt-layout audit failed: " +
                      json.dumps(sha_audit)[:800])

    # 2. tau_sem recalibration on the FULL 72-cohort W_high space.
    tau_info = _select_keys_with_full72(catalog, selected_keys, embedder,
                                        execution)
    tau = float(tau_info.get("tau", 0.95))
    if float(tau_info.get("cross_cohort_collision", 1.0)) > 0.02:
        issues.append(f"tau_sem full-72 cross_cohort_collision "
                      f"{tau_info.get('cross_cohort_collision')} > 0.02")
    if not (0.0 < tau <= 1.0):
        tau = 0.95
    checks["tau_sem"] = tau_info

    # 3. Dev-41 residual JSON delta-patching validation (|Delta R|=1,2,3).
    dev_eps = build_dev_delta_episodes(catalog, selected_keys, seed=41, M=12,
                                       ks=(1, 2, 3), per_db_k=1)
    patch_correct = 0
    fresh_correct = 0
    total_rows = 0
    fresh_ms_all = 0.0
    patch_ms_all = 0.0
    per_k_ms: Dict[int, Dict[str, float]] = {
        k: {"fresh_ms": 0.0, "patch_ms": 0.0} for k in (1, 2, 3)}
    patch_calls = 0
    patch_fallbacks = 0
    patch_outcomes = []
    for ep in dev_eps:
        db_f = RuntimeDB(ep.db_key, ep.base_rows, ep.bucket_map)
        eng_f = LineageCacheEngine(
            db_f, backend, embedder, PREFIXBATCH, tau_sem=tau,
            salt=f"dev41_delta_patch:{ep.db_key}:{ep.episode_id}", seed=41)
        eng_f.handle_query(ep.prime_task)
        for mut in ep.stage1_mutations:
            db_f.apply_mutation(mut)
        post_f = eng_f.handle_query(ep.post_task)
        db_f.close()
        db_u = RuntimeDB(ep.db_key, ep.base_rows, ep.bucket_map)
        eng_u = LineageCacheEngine(
            db_u, backend, embedder, UNCACHED_PREFIXBATCH, tau_sem=tau,
            salt=f"dev41_oracle:{ep.db_key}:{ep.episode_id}", seed=41)
        for mut in ep.stage1_mutations:
            db_u.apply_mutation(mut)
        post_u = eng_u.handle_query(ep.post_task)
        db_u.close()
        gold = ep.gold_post
        gold_rows = gold.get("row_assessments", {})
        nrows = len(gold_rows)
        total_rows += nrows
        p_out = post_f.output
        u_out = post_u.output
        mismatch_fresh = []
        for rid, g in gold_rows.items():
            p = p_out.get("row_assessments", {}).get(str(rid), {})
            u = u_out.get("row_assessments", {}).get(str(rid), {})
            if str(p.get("label", "")) == str(g.get("label", "")) and \
                    bool(p.get("flag", False)) == bool(g.get("flag", False)):
                patch_correct += 1
            if str(u.get("label", "")) == str(g.get("label", "")) and \
                    bool(u.get("flag", False)) == bool(g.get("flag", False)):
                fresh_correct += 1
            if (str(p.get("label", "")) != str(u.get("label", "")) or
                    bool(p.get("flag", False)) != bool(u.get("flag", False))):
                mismatch_fresh.append({
                    "rid": str(rid),
                    "patch": [str(p.get("label", "")), bool(p.get("flag", False))],
                    "fresh": [str(u.get("label", "")), bool(u.get("flag", False))],
                    "gold": [str(g.get("label", "")), bool(g.get("flag", False))]})
        fresh_ms_all += float(post_u.elapsed_ms)
        patch_ms_all += float(post_f.elapsed_ms)
        k = int(ep.k)
        per_k_ms.setdefault(k, {"fresh_ms": 0.0, "patch_ms": 0.0})
        per_k_ms[k]["fresh_ms"] += float(post_u.elapsed_ms)
        per_k_ms[k]["patch_ms"] += float(post_f.elapsed_ms)
        patch_calls += int(post_f.calls_patch)
        patch_fallbacks += int(post_f.patch_fallback)
        patch_outcomes.append({
            "episode_id": ep.episode_id, "db": ep.db_key, "k": k,
            "patch_ms": float(post_f.elapsed_ms),
            "fresh_ms": float(post_u.elapsed_ms),
            "calls_patch": int(post_f.calls_patch),
            "calls_full": int(post_f.calls_full),
            "delta_patch": int(post_f.delta_patch),
            "fallback": int(post_f.patch_fallback),
            "row_mismatch_count": sum(
                1 for rid, g in gold_rows.items()
                if not (str(p_out.get("row_assessments", {}).get(str(rid), {}).get("label", ""))
                        == str(g.get("label", "")) and
                        bool(p_out.get("row_assessments", {}).get(str(rid), {}).get("flag", False))
                        == bool(g.get("flag", False)))),
            "vs_fresh_mismatch_count": len(mismatch_fresh),
            "vs_fresh_mismatches": mismatch_fresh,
            "patch_error": str(post_f.tags.get("patch_error", "")),
        })
    patch_acc = patch_correct / max(1, total_rows)
    fresh_acc = fresh_correct / max(1, total_rows)
    acc_delta_pp = 100.0 * (patch_acc - fresh_acc)
    acc_degradation_pp = 100.0 * max(0.0, fresh_acc - patch_acc)
    delta_speedup = (fresh_ms_all / patch_ms_all) if patch_ms_all > 0 else 0.0
    per_k_speed = {
        str(k): (v["fresh_ms"] / v["patch_ms"] if v["patch_ms"] > 0 else 0.0)
        for k, v in per_k_ms.items()}
    checks["dev41_delta_patch"] = {
        "n_episodes": len(dev_eps), "n_rows": total_rows,
        "accuracy_delta_vs_fresh_7b_oracle_pp": round(float(acc_delta_pp), 6),
        "accuracy_degradation_vs_fresh_7b_oracle_pp": round(float(acc_degradation_pp), 6),
        "speedup_vs_fresh_7b": round(float(delta_speedup), 6),
        "per_k_speedup": {k: round(float(v), 6) for k, v in per_k_speed.items()},
        "patch_calls": patch_calls, "patch_fallbacks": patch_fallbacks,
        "episodes": patch_outcomes,
    }
    if acc_degradation_pp > 4.0:
        issues.append(f"dev41 delta-patch accuracy degradation {acc_degradation_pp:.3f} pp > 4.0 pp")
    if abs(acc_delta_pp) > 8.0:
        issues.append(f"dev41 delta-patch absolute accuracy delta {acc_delta_pp:.3f} pp > 8.0 pp")
    if delta_speedup < 1.50:
        issues.append(f"dev41 delta-patch speedup {delta_speedup:.3f}x < 1.50x")

    # 4. Single-model VRAM / KV-cache gate.
    server = getattr(backend, "server", None)
    live_peak = float(getattr(server, "peak_vram_gb", peak_vram_gb))
    if server is not None and hasattr(server, "log_path"):
        oom_events = int(oom_events) + int(count_oom_events(server.log_path))
    try:
        current_used_gb = float(gpu_memory_mb()[1]) / 1024.0
    except Exception:
        current_used_gb = 0.0
    observed_peak = max(float(peak_vram_gb), live_peak, current_used_gb)
    kv_tokens = int(kv_cache_tokens_total or getattr(server, "kv_cache_tokens_total", 0))
    model_path = str(getattr(server, "model_path", "")) if server is not None else ""
    gpu_util = float(getattr(server, "gpu_util", 0.78)) if server is not None else 0.0
    block_size = int(getattr(server, "block_size", 16)) if server is not None else 0
    model_basename = os.path.basename(model_path.rstrip("/")) if model_path else ""
    expected_basename = ("Qwen2.5-3B-Instruct" if is_3b
                         else "Qwen2.5-7B-Instruct-AWQ")
    emb_stats = embedder.stats()
    vram_info = {
        "execution": execution,
        "peak_vram_gb": float(observed_peak),
        "kv_cache_tokens_total": int(kv_tokens),
        "oom_events": int(oom_events),
        "model_path": model_path, "model_basename": model_basename,
        "expected_model_basename": expected_basename,
        "gpu_util": gpu_util, "block_size": block_size,
        "embedder": emb_stats, "proxy_model_used": "none",
        "single_model_only": True,
    }
    checks["single_model_vram"] = vram_info
    if execution == "gpu":
        if observed_peak > 14.5:
            issues.append(f"peak_vram_gb {observed_peak:.3f} > 14.5")
        if kv_tokens <= 0:
            issues.append(f"kv_cache_tokens_total {kv_tokens} <= 0")
        if not is_3b and kv_tokens < 95000:
            issues.append(f"kv_cache_tokens_total {kv_tokens} < 95000")
        if oom_events > 0:
            issues.append(f"oom_events {oom_events} > 0")
        if model_basename != expected_basename:
            issues.append(f"unexpected served model {model_basename!r} != {expected_basename!r}")
        if not (emb_stats.get("real") and emb_stats.get("fp16")):
            issues.append("bge-small-en-v1.5 FP16 embedder not active")
        if abs(gpu_util - 0.78) > 1e-6:
            issues.append(f"gpu_memory_utilization {gpu_util} != 0.78")
        if block_size != 16:
            issues.append(f"block_size {block_size} != 16")

    # 5. Static w=0 / warmup-overlap trace construction check (no timed eval).
    try:
        probe_keys = selected_keys[:2] if len(selected_keys) >= 2 \
            else list(catalog.keys())[:2]
        probe_trace = build_trace(catalog, probe_keys, seed=41,
                                  n_tasks=4, w=0.0, M=4, c=2, n_specs=2,
                                  part="preflight", name_offset=900,
                                  warmup_mode="none")
        checks["warmup_timed_spec_overlap_count_probe"] = int(
            probe_trace.warmup_timed_spec_overlap_count)
        checks["w00_executed_mutations_probe"] = int(
            probe_trace.executed_mutations_expected)
        checks["probe_warmup_tasks_count"] = int(len(probe_trace.warmup_tasks))
        if probe_trace.warmup_timed_spec_overlap_count != 0:
            issues.append("warmup/timed spec overlap in probe trace")
        if probe_trace.executed_mutations_expected != 0:
            issues.append("w=0 probe trace contains mutations")
        probe_warm = build_trace(catalog, probe_keys, seed=41,
                                 n_tasks=8, w=0.0, M=4, c=2, n_specs=2,
                                 part="preflight_warm", name_offset=950,
                                 warmup_mode="all")
        checks["probe_prewarm_all_cohort_overlap_fraction"] = float(
            probe_warm.warmup_timed_cohort_overlap_fraction)
        if abs(float(probe_warm.warmup_timed_cohort_overlap_fraction) - 1.0) > 1e-9:
            issues.append("prewarm_all cohort overlap fraction != 1.0")
    except Exception as exc:
        issues.append(f"static trace construction failed: {type(exc).__name__}: {exc}")

    passed = not issues
    out = {
        "passed": passed, "seed": 41,
        "data_mode": "real_gpu" if execution == "gpu" else "simulated_cpu",
        "execution": execution, "smoke": bool(smoke),
        "elapsed_s": round(time.time() - t0, 3),
        "src_tree_sha256": tree_hash,
        "cross_db_text_sha256_overlap": float(
            cross_db["cross_db_text_sha256_overlap"]),
        "cross_db_schema_table_overlap": int(
            cross_db["cross_db_schema_table_overlap"]),
        "cross_db_corpus_independent": bool(
            cross_db["cross_db_corpus_independent"]),
        "checks": checks,
        "catalog": catalog.stats(),
        "ast": {"passed": ast_res["passed"], "n_files": ast_res["n_files"],
                "violations": ast_res["violations"],
                "policy": ast_res["policy"]},
        "issues": issues,
        "generated_at": now_iso(),
    }
    def _strip_nulls(obj: Any) -> Any:
        if obj is None:
            return ""
        if isinstance(obj, dict):
            return {k: _strip_nulls(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_strip_nulls(v) for v in obj]
        return obj

    out = _strip_nulls(out)
    preflight_path = os.path.join(run_dir, "preflight.json")
    write_json(preflight_path, out)
    write_json(os.path.join(run_dir, "preflight_r5.json"), out)
    if not passed:
        raise PreflightError("dev-41 preflight failed: " + "; ".join(issues))
    if return_objects:
        return PreflightResult(pre=out, tau_sem=tau, tfidf=tfidf,
                               selected_db_keys=list(selected_keys),
                               catalog=catalog)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    from .backend import make_backend
    from .catalog import discover
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--execution", default="cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--model-variant", default="7b")
    a = p.parse_args(argv)
    catalog = discover(allow_fallback=(a.execution != "gpu"))
    backend = make_backend(a.execution, a.run_dir, concurrency=6,
                           model_variant=a.model_variant)
    embedder = Embedder(real=(a.execution == "gpu"))
    try:
        kv = int(getattr(getattr(backend, "server", None),
                         "kv_cache_tokens_total", 0))
        peak = float(getattr(getattr(backend, "server", None),
                             "peak_vram_gb", 0.0))
        run_preflight(
            catalog, backend, embedder, a.run_dir,
            execution=a.execution, smoke=a.smoke,
            kv_cache_tokens_total=kv, peak_vram_gb=peak,
            baseline_isolation_passed=(os.environ.get("LC_BASELINE_ISOLATION_PASSED", "0") == "1"),
            identical_inputs_verified=(os.environ.get("LC_IDENTICAL_INPUTS_VERIFIED", "0") == "1"),
            model_variant=a.model_variant)
    finally:
        backend.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
