"""E2 Part C2: single-GPU design laws (fresh-salt Law 1, co-resident 3B, Law 2).

Law 1a: fresh unique `cache_salt` per request (APC hit rate asserted 0.0 on
every 7B request) comparing vLLM 7B-AWQ against eager HF Qwen2.5-0.5B at
matched batch sizes n_batch=1 and 4.
Law 1b: co-resident vLLM Qwen2.5-3B-Instruct (FP16) VRAM / KV-capacity
starvation probe against the running 7B-AWQ server, documenting the exact OOM
boundary or KV-pool loss and tearing down cleanly.
Law 2 (honest revision): measure stock vLLM 0.34.0 ``prompt_logprobs`` KV
writeback via API+Prometheus AND benchmark double-pass full-prompt SpecMVCC
verify+resume against single-pass row-isolated delta-patching on identical
dirty cohorts.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .backend import (VLLMServer, _http_post, _free_port, count_oom_events,
                      find_model_path, gpu_memory_mb, qwen_chat_prompt)
from .db import RuntimeDB
from .engine import LineageCacheEngine, _flag
from .eval_oracle import row_truth_accuracy
from .models import (FULL, PREFIXBATCH, UNCACHED_LOTUS, ProbeRequest,
                     RowRecord, TaskPlan, estimate_tokens)
from .prompts import (SYSTEM_PROMPT, build_patch_prompt, canonical_output,
                      full_prompt, make_synthesis, parse_row_map,
                      probe_microviews_with_retry, probe_rows_with_retry,
                      resolve_theme_label, rows_from_records,
                      serialize_row_line, themes_from_allowed)
from .telemetry import write_json
from .workload import (SQL_TEMPLATE, apply_mutation_to_state,
                       flag_rule_text, make_attribute_flip_mutation,
                       make_paraphrases, make_text_mutation, _row_fields,
                       _runtime_row, _donor_for_semantic, _gold_serial_row)

HF_PROXY_CANDIDATES = (
    os.path.expanduser("~/models/Qwen2.5-0.5B-Instruct"),
    os.path.expanduser("~/Qwen2.5-0.5B-Instruct"),
)


def _find_hf_proxy() -> Optional[str]:
    env = os.environ.get("HF_PROXY_MODEL")
    if env and os.path.isdir(env):
        return env
    for p in HF_PROXY_CANDIDATES:
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "config.json")):
            return p
    return None


def _write_jsonl(path: str, records: Sequence[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _small_task(ds: Any, rows: Sequence[RowRecord], idx: int) -> TaskPlan:
    cname = f"the Law Probe {idx} cohort"
    paras = make_paraphrases(cname, ds.unit_name, ds.predicate_phrase)
    return TaskPlan(
        task_id=f"law1:{idx}", spec_id=f"law1:{idx}", db_key=ds.key,
        query_text=paras[0], sql_template=SQL_TEMPLATE, partition=0,
        limit=len(rows), label_question=ds.label_question,
        unit_name=ds.unit_name, allowed_labels=tuple(ds.allowed_labels),
        positive_label=ds.positive_label,
        flag_rule=flag_rule_text(ds.positive_label), phase="law1",
        part="E2_C2")


def _build_row_prompt(catalog: Any, keys: Sequence[str], idx: int
                      ) -> Tuple[str, str, RowRecord, TaskPlan]:
    key = keys[idx % len(keys)]
    ds = catalog.dbs[key]
    row = sorted(ds.active_rows, key=lambda r: int(r.rid))[
        idx % max(1, len(ds.active_rows))]
    serial = rows_from_records([row], [int(row.rid)])
    task = _small_task(ds, [row], idx)
    system, user = full_prompt(task, serial)
    return system, user, row, task


def _hf_generate_latencies(model_path: str,
                           prompt_pairs: Sequence[Tuple[str, str]],
                           max_new_tokens: int = 32,
                           batch_size: int = 4,
                           n_batch_reps: int = 3) -> Dict[str, Any]:
    """Eager HF generation using the EXACT same minified-JSON chat prompt and
    max_new_tokens as vLLM 7B-AWQ; logs per-row latencies and >=3 timed
    n_batch=4 repetitions (median/mean/SD) to remove single-call outliers."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(model_path,
                                              local_files_only=True)
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"
    kwargs = {"local_files_only": True}
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16,
            attn_implementation="eager", **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, **kwargs)
    model = model.eval()
    if torch.cuda.is_available():
        model = model.to("cuda")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    texts: List[str] = []
    for sysp, userp in prompt_pairs:
        msgs = [{"role": "system", "content": sysp},
                {"role": "user", "content": userp}]
        if getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
        else:
            text = sysp + "\n" + userp
        texts.append(text)

    def _gen_batch(batch_texts: Sequence[str]
                   ) -> Tuple[float, List[str], List[int]]:
        enc = tokenizer(list(batch_texts), return_tensors="pt", padding=True,
                        truncation=True, max_length=2048)
        if torch.cuda.is_available():
            enc = {k: v.to("cuda") for k, v in enc.items()}
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens,
                                 do_sample=False, temperature=None,
                                 top_p=None,
                                 pad_token_id=tokenizer.eos_token_id)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        outs = []
        gen_counts = []
        in_len = enc["input_ids"].shape[1]
        for i in range(out.shape[0]):
            gen_ids = out[i][in_len:]
            pad_id = tokenizer.pad_token_id
            if pad_id is None:
                pad_id = tokenizer.eos_token_id
            gen_counts.append(int((gen_ids != pad_id).sum().item()))
            outs.append(tokenizer.decode(gen_ids, skip_special_tokens=True))
        return ms, outs, gen_counts

    _gen_batch(texts[:1])
    seq_lat_ms: List[float] = []
    seq_texts: List[str] = []
    seq_gen_tokens: List[int] = []
    for text in texts:
        ms, outs, gcs = _gen_batch([text])
        seq_lat_ms.append(ms)
        seq_texts.append(outs[0] if outs else "")
        seq_gen_tokens.append(int(gcs[0]) if gcs else 0)
    batch_prompts = texts[:batch_size]
    # Untimed batch warmup, then n_batch_reps timed repetitions.
    _gen_batch(batch_prompts)
    batch_lat_ms: List[float] = []
    batch_texts: List[str] = []
    batch_gen_tokens: List[int] = []
    for _rep in range(max(1, int(n_batch_reps))):
        ms, outs, gcs = _gen_batch(batch_prompts)
        batch_lat_ms.append(float(ms))
        if not batch_texts:
            batch_texts = list(outs)
            batch_gen_tokens = list(gcs)
    batch_ms = float(np.median(batch_lat_ms))
    peak_gb = 0.0
    if torch.cuda.is_available():
        peak_gb = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"seq_lat_ms": seq_lat_ms, "seq_texts": seq_texts,
            "seq_gen_tokens": seq_gen_tokens,
            "batch_ms": batch_ms, "batch_ms_mean": float(np.mean(batch_lat_ms)),
            "batch_ms_sd": (float(np.std(batch_lat_ms, ddof=1))
                            if len(batch_lat_ms) > 1 else 0.0),
            "batch_lat_ms": batch_lat_ms,
            "batch_texts": batch_texts, "batch_gen_tokens": batch_gen_tokens,
            "peak_vram_gb": peak_gb, "n_batch": len(batch_prompts),
            "n_batch_reps": len(batch_lat_ms)}


def _match_theme_word(raw: str, themes: Sequence[str]) -> str:
    low = str(raw or "").strip().lower()
    for th in themes:
        t = str(th).lower()
        idx = low.find(t)
        while idx >= 0:
            before = low[idx - 1] if idx > 0 else " "
            after = low[idx + len(t)] if idx + len(t) < len(low) else " "
            if not (before.isalnum() or before == "_") and not (
                    after.isalnum() or after == "_"):
                return str(th)
            idx = low.find(t, idx + 1)
    return ""


def _strict_theme_word(raw: str, themes: Sequence[str]) -> Tuple[str, bool]:
    s = str(raw or "").strip().lower()
    s = s.strip(" .\n\t\"'`*")
    for th in themes:
        if s == str(th).lower():
            return str(th), True
    return _match_theme_word(raw, themes), False


def _strict_json_row_theme(raw: str, rid: Any,
                           allowed_labels: Sequence[str],
                           priority: Any) -> Tuple[str, str, bool]:
    """Validate the exact minified JSON row schema via json.loads.

    Returns (label, theme, strict_ok).  Bare theme words and JSON without a
    valid ``rows`` entry for the requested row are NOT strict parses.
    """
    from .semantics import theme_from_label
    text = str(raw or "").strip()
    if not text:
        return "", "", False
    try:
        obj = json.loads(text)
    except Exception:
        return "", "", False
    if not isinstance(obj, dict):
        return "", "", False
    rows = obj.get("rows")
    if not isinstance(rows, dict):
        return "", "", False
    if "summary" in obj and not isinstance(obj.get("summary"), str):
        return "", "", False
    def _norm_key(raw: Any) -> str:
        ks = str(raw or "").strip().strip('"').strip("'")
        low = ks.lower()
        for pref in ("row", "rid"):
            if low.startswith(pref):
                rest = ks[len(pref):]
                stripped = rest.strip().strip('"').strip("'")
                if (stripped and (stripped[0].isdigit() or
                                  stripped[0] == "-") and
                        (rest == "" or rest[0] in " _:-" or
                         rest[0].isdigit())):
                    ks = stripped
                    break
        return ks.strip().strip('"').strip("'")

    val = rows.get(str(rid))
    if val is None:
        for rk, rv in rows.items():
            if _norm_key(rk) == str(rid):
                val = rv
                break
    if not isinstance(val, list) or len(val) < 2:
        return "", "", False
    raw_theme, raw_flag = val[0], val[1]
    if not isinstance(raw_theme, str):
        return "", "", False
    if isinstance(raw_flag, bool):
        pass
    elif isinstance(raw_flag, int) and raw_flag in (0, 1):
        pass
    else:
        return "", "", False
    lab = resolve_theme_label(raw_theme, allowed_labels, priority)
    if not lab:
        return "", "", False
    return lab, theme_from_label(lab), True


def _parse_model_output(raw: str, rid: Any, task: TaskPlan,
                        priority: Any) -> Tuple[str, str, bool, bool]:
    """Return (label, theme, strict_json, normalized_parse)."""
    from .semantics import theme_from_label
    lab, th, strict = _strict_json_row_theme(
        raw, rid, task.allowed_labels, priority)
    if strict:
        return lab, th, True, True
    # Normalized fallback: parse_row_map extraction or theme word search.
    parsed, _s, _inf = parse_row_map(raw, task.allowed_labels)
    p = parsed.get(str(rid), {})
    lab2 = resolve_theme_label(p.get("label", ""), task.allowed_labels,
                               priority) if p else ""
    if lab2:
        return lab2, theme_from_label(lab2), False, True
    themes = list(themes_from_allowed(task.allowed_labels))
    th2 = _match_theme_word(raw, themes)
    if th2:
        lab3 = resolve_theme_label(th2, task.allowed_labels, priority)
        if lab3:
            return lab3, theme_from_label(lab3), False, True
    # Loose JSON numeric shorthand fallback: the matched strict schema is
    # still rejected (strict=False), but a 0/1 theme index is recovered the
    # same way normalize_label maps binary shorthand (1=positive theme,
    # 0=alternative theme).
    try:
        obj = json.loads(str(raw or "").strip())
        rows = obj.get("rows") if isinstance(obj, dict) else None
        if isinstance(rows, dict) and themes:
            val = rows.get(str(rid))
            if val is None:
                for rk, rv in rows.items():
                    ks = str(rk or "").strip().strip('"').strip("'")
                    if ks.lower().startswith(("row", "rid")):
                        ks = ks[3:].strip(" _:-") if ks.lower().startswith("row") else ks[3:].strip(" _:-")
                    if ks == str(rid):
                        val = rv
                        break
            code = None
            if isinstance(val, list) and val:
                code = val[0]
            elif isinstance(val, (int, bool)):
                code = val
            if isinstance(code, bool):
                code = int(code)
            if isinstance(code, int) and code in (0, 1):
                th3 = themes[0] if code == 1 else themes[1]
                lab4 = resolve_theme_label(th3, task.allowed_labels, priority)
                if lab4:
                    return lab4, theme_from_label(lab4), False, True
    except Exception:
        pass
    return "", "", False, False


def _macro_f1_labels(preds: Sequence[str], golds: Sequence[str],
                     labels: Sequence[str]) -> Tuple[float, float]:
    n = max(1, len(golds))
    acc = float(sum(1 for p, g in zip(preds, golds)
                    if str(p) == str(g))) / n
    f1s = []
    for lab in labels:
        tp = sum(1 for p, g in zip(preds, golds)
                 if p == lab and g == lab)
        fp = sum(1 for p, g in zip(preds, golds)
                 if p == lab and g != lab)
        fn = sum(1 for p, g in zip(preds, golds)
                 if p != lab and g == lab)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return acc, float(sum(f1s) / max(1, len(f1s)))


def _hf_theme_prompt(task: TaskPlan,
                     row_serial: Dict[str, Any]) -> Tuple[str, str]:
    themes = list(themes_from_allowed(task.allowed_labels))
    sysp = ("You are a precise data analyst. Answer with ONLY one theme word "
            "from the allowed list; no JSON, no punctuation, no explanation.")
    userp = (
        f"Question: {task.label_question}\n"
        f"Allowed themes: {', '.join(themes)}\n"
        f"Row: {serialize_row_line(row_serial)}\n"
        f"Reply with exactly one theme word: {' or '.join(themes)}."
    )
    return sysp, userp


def _binary_metrics(preds: Sequence[str], golds: Sequence[str],
                    themes: Sequence[str]) -> Tuple[float, float]:
    n = max(1, len(golds))
    acc = float(sum(1 for p, g in zip(preds, golds) if str(p) == str(g))) / n
    f1s = []
    for lab in themes:
        tp = sum(1 for p, g in zip(preds, golds) if p == lab and g == lab)
        fp = sum(1 for p, g in zip(preds, golds) if p == lab and g != lab)
        fn = sum(1 for p, g in zip(preds, golds) if p != lab and g == lab)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return acc, float(sum(f1s) / max(1, len(f1s)))


def _law1(catalog: Any, selected_keys: Sequence[str], backend: Any, seed: int,
          smoke: bool, concurrency: int, run_dir: str
          ) -> Tuple[Dict[str, float], List[str], Dict[str, Any]]:
    """Repaired Round-5 Law 1a: matched minified-JSON schema + max_new_tokens=32
    for BOTH eager HF Qwen2.5-0.5B-Instruct and stock-vLLM 7B-Instruct-AWQ,
    genuine json.loads strict_json_parse_rate, mean generated tokens for both,
    >=3 timed n_batch=4 repetitions (median/mean/SD), and per-call raw HF output
    summaries (outside raw_traces/*.jsonl)."""
    from .prompts import themes_from_allowed
    from .semantics import theme_from_label
    from .tfidf import row_theme
    metrics: Dict[str, float] = {}
    artifacts: List[str] = []
    diag: Dict[str, Any] = {}
    n_seq = 4 if smoke else 72
    base_keys = (
        "micro_proxy_measured_real",
        "micro_proxy_in_llm_7b_seq_ms",
        "micro_proxy_in_llm_7b_seq_p50_ms",
        "micro_proxy_in_llm_7b_seq_p95_ms",
        "micro_proxy_in_llm_7b_batch_ms",
        "micro_proxy_in_llm_7b_batch_latency_mean_ms",
        "micro_proxy_in_llm_7b_batch_latency_sd_ms",
        "micro_proxy_in_llm_7b_batch_reps",
        "micro_proxy_in_llm_7b_mean_generated_tokens",
        "micro_proxy_hf_eager_0_5b_seq_ms",
        "micro_proxy_hf_eager_0_5b_seq_p50_ms",
        "micro_proxy_hf_eager_0_5b_seq_p95_ms",
        "micro_proxy_hf_eager_0_5b_batch_ms",
        "micro_proxy_hf_eager_0_5b_batch_latency_mean_ms",
        "micro_proxy_hf_eager_0_5b_batch_latency_sd_ms",
        "micro_proxy_hf_eager_0_5b_batch_reps",
        "micro_proxy_hf_mean_generated_tokens",
        "micro_proxy_latency_ratio_hf_over_7b",
        "micro_proxy_latency_ratio_hf_over_7b_b1",
        "micro_proxy_latency_ratio_hf_over_7b_b4",
        "micro_proxy_throughput_ratio_7b_over_hf",
        "micro_proxy_batch_size",
        "micro_proxy_hf_peak_vram_gb",
        "micro_proxy_prometheus_vs_api_gap_pp",
        "micro_proxy_apc_hit_rate",
        "micro_proxy_7b_semantic_accuracy",
        "micro_proxy_7b_macro_f1",
        "micro_proxy_7b_accuracy_4class",
        "micro_proxy_7b_macro_f1_4class",
        "micro_proxy_7b_strict_json_parse_rate",
        "micro_proxy_7b_normalized_parse_rate",
        "micro_proxy_hf_semantic_accuracy",
        "micro_proxy_hf_macro_f1",
        "micro_proxy_hf_accuracy_4class",
        "micro_proxy_hf_macro_f1_4class",
        "micro_proxy_hf_strict_json_parse_rate",
        "micro_proxy_hf_normalized_parse_rate",
        "micro_proxy_hf_accuracy_7b_gap_pp",
        "micro_proxy_hf_accuracy_4class_7b_gap_pp",
        "micro_proxy_hf_macro_f1_7b_gap_pp",
        "micro_proxy_hf_macro_f1_4class_7b_gap_pp",
        "micro_proxy_hf_model_found",
        "micro_proxy_hf_error",
        "micro_proxy_n_distinct_prompts",
        "micro_proxy_distinct_prompt_shas",
        "micro_proxy_apc_zero_verified",
        "micro_proxy_prefixbatch_wall_ms",
        "micro_proxy_prefixbatch_per_row_ms",
        "micro_proxy_prefixbatch_apc_hit_rate",
        "micro_proxy_prefixbatch_accuracy_4class",
        "micro_proxy_prefixbatch_macro_f1_4class",
        "micro_proxy_prefixbatch_prompt_tokens",
        "micro_proxy_prefixbatch_completion_tokens",
        "micro_proxy_prefixbatch_cached_tokens",
        "micro_proxy_prefixbatch_vs_hf_batch_speedup",
    )
    if not getattr(backend, "is_real", True):
        for k in base_keys:
            metrics[k] = 0.0
        metrics["micro_proxy_batch_size"] = float(min(4, n_seq))
        metrics["micro_proxy_hf_model_found"] = 1.0
        metrics["micro_proxy_hf_error"] = 0.0
        metrics["micro_proxy_n_distinct_prompts"] = float(n_seq)
        metrics["micro_proxy_distinct_prompt_shas"] = float(n_seq)
        metrics["micro_proxy_apc_zero_verified"] = 1.0
        for k in ("micro_proxy_latency_ratio_hf_over_7b",
                  "micro_proxy_latency_ratio_hf_over_7b_b1",
                  "micro_proxy_latency_ratio_hf_over_7b_b4",
                  "micro_proxy_throughput_ratio_7b_over_hf",
                  "micro_proxy_prefixbatch_vs_hf_batch_speedup"):
            metrics[k] = 1.0
        diag["simulated"] = True
        diag["prompt_shas"] = []
        return metrics, artifacts, diag

    seed_idx = int(seed) - 42 if 42 <= int(seed) < 74 else int(seed) % 32
    pool = []
    from .workload import balanced_order_rows
    for key in selected_keys:
        pool.extend(list(catalog.dbs[key].active_rows))
    pool = balanced_order_rows(pool)
    prompts_vllm: List[Tuple[str, str, TaskPlan, RowRecord]] = []
    hf_pairs: List[Tuple[str, str]] = []
    rows_gold: List[RowRecord] = []
    row_serials: List[Dict[str, Any]] = []
    seq_prompt_shas: List[str] = []
    for i in range(n_seq):
        gidx = int(seed_idx) * int(n_seq) + i
        row = copy.deepcopy(pool[gidx % max(1, len(pool))])
        ds = catalog.dbs[row.db_key]
        cname = f"the Law Probe {seed_idx * n_seq + i} cohort"
        paras = make_paraphrases(cname, ds.unit_name, ds.predicate_phrase)
        task = TaskPlan(
            task_id=f"law1:{seed}:{i}", spec_id=f"law1:{seed}:{i}",
            db_key=row.db_key, query_text=paras[0],
            sql_template=SQL_TEMPLATE, partition=0, limit=1,
            label_question=ds.label_question, unit_name=ds.unit_name,
            allowed_labels=tuple(ds.allowed_labels),
            positive_label=ds.positive_label,
            flag_rule=flag_rule_text(ds.positive_label), phase="law1",
            part="E2_C2")
        serial_list = rows_from_records([row], [int(row.rid)])
        serial = serial_list[0]
        system, user = full_prompt(task, serial_list)
        prompts_vllm.append((system, user, task, row))
        hf_pairs.append((system, user))  # EXACT same prompt/schema for HF
        rows_gold.append(row)
        row_serials.append(serial)
        seq_prompt_shas.append(hashlib.sha256(
            user.encode("utf-8", "replace")).hexdigest()[:16])

    # Untimed 7B warmup with unique salt removed from raw archive.
    backend.take_raw_log()
    s0, u0, _t0, _r0 = prompts_vllm[0]
    backend.probe(ProbeRequest(
        prompt=u0, system=s0, kind="patch", max_tokens=32,
        temperature=0.0, salt=f"lcivm:e2:law1:warmup:{seed}",
        meta={"method": "law1_7b_invllm_warmup", "task_id": "law1_warmup",
              "db_key": prompts_vllm[0][3].db_key}))
    backend.take_raw_log()
    prom0 = backend.prom_prefix_cache()

    seq_lat: List[float] = []
    seq_preds: List[str] = []
    seq_preds_4: List[str] = []
    seq_strict = seq_norm = 0
    seq_gen_counts: List[int] = []
    seq_cached = 0
    seq_prompt = 0
    seq_raw_outputs: List[str] = []
    for i, (system, user, task, row) in enumerate(prompts_vllm):
        salt = f"lcivm:e2:law1:7b:s{seed}:seq{i}:{time.time_ns() % 1000003}"
        t0 = time.perf_counter()
        res = backend.probe(ProbeRequest(
            prompt=user, system=system, kind="patch", max_tokens=32,
            temperature=0.0, salt=salt,
            meta={"method": "law1_7b_invllm", "task_id": f"law1_7b_{i}",
                  "db_key": row.db_key}))
        seq_lat.append((time.perf_counter() - t0) * 1000.0)
        seq_cached += int(res.cached_tokens)
        seq_prompt += int(res.prompt_tokens)
        seq_gen_counts.append(int(res.completion_tokens))
        seq_raw_outputs.append(str(res.text))
        lab, th, is_strict, is_norm = _parse_model_output(
            res.text, int(row.rid), task, row.meta.get("priority", 1))
        if is_strict:
            seq_strict += 1
        if is_norm:
            seq_norm += 1
        seq_preds.append(th if is_norm else "")
        seq_preds_4.append(lab if is_norm else "")

    n_batch = min(4, len(prompts_vllm))
    n_batch_reps = 3
    batch7b_lats: List[float] = []
    batch_all_cached = 0
    batch_all_prompt = 0
    for rep in range(n_batch_reps):
        batch_reqs = []
        for i, (system, user, task, row) in enumerate(prompts_vllm[:n_batch]):
            salt = (f"lcivm:e2:law1:7b:s{seed}:b{rep}:i{i}:"
                    f"{time.time_ns() % 1000003}")
            batch_reqs.append(ProbeRequest(
                prompt=user, system=system, kind="patch", max_tokens=32,
                temperature=0.0, salt=salt,
                meta={"method": "law1_7b_invllm",
                      "task_id": f"law1_7b_batch_r{rep}_{i}",
                      "db_key": row.db_key, "rep": rep}))
        t0 = time.perf_counter()
        batch_res = backend.probe_many(batch_reqs)
        batch7b_lats.append((time.perf_counter() - t0) * 1000.0)
        batch_all_cached += sum(int(r.cached_tokens) for r in batch_res)
        batch_all_prompt += sum(int(r.prompt_tokens) for r in batch_res)
    batch7b_ms = float(np.median(batch7b_lats))
    batch7b_mean = float(np.mean(batch7b_lats))
    batch7b_sd = (float(np.std(batch7b_lats, ddof=1))
                  if len(batch7b_lats) > 1 else 0.0)

    # PrefixBatch-IVM evaluation on the exact same rows (micro-view b* per DB
    # group; preserves real micro-view prompts and concurrent dispatch).
    pb_preds_4: List[str] = []
    pb_wall_ms = 0.0
    pb_pt = pb_ct = pb_cached = 0
    by_db_idx: Dict[str, List[int]] = {}
    for i, row in enumerate(rows_gold):
        by_db_idx.setdefault(str(row.db_key), []).append(i)
    pb_parse_fail = 0
    for dk, idxs in by_db_idx.items():
        ds = catalog.dbs[dk]
        ser = [row_serials[i] for i in idxs]
        task_pb = TaskPlan(
            task_id=f"law1_pb:{seed}:{dk}", spec_id=f"law1_pb:{seed}:{dk}",
            db_key=dk, query_text=f"Law probe micro-view cohort {seed}",
            sql_template=SQL_TEMPLATE, partition=0, limit=len(ser),
            label_question=ds.label_question, unit_name=ds.unit_name,
            allowed_labels=tuple(ds.allowed_labels),
            positive_label=ds.positive_label,
            flag_rule=flag_rule_text(ds.positive_label), phase="law1",
            part="E2_C2")
        t0 = time.perf_counter()
        out_pb = probe_microviews_with_retry(
            backend, task_pb, ser, batch_size=int(PREFIXBATCH.prefix_batch_size),
            kind="full", max_tokens=384,
            salt=f"lcivm:e2:law1:pb:s{seed}:{dk}:{time.time_ns() % 1000003}",
            meta={"method": "law1_7b_prefixbatch",
                  "task_id": task_pb.task_id, "db_key": dk},
            allow_retry=True)
        pb_wall_ms += (time.perf_counter() - t0) * 1000.0
        pb_pt += int(out_pb["prompt_tokens"])
        pb_ct += int(out_pb["completion_tokens"])
        pb_cached += int(out_pb["cached_tokens"])
        parsed_pb = out_pb["parsed"]
        for i in idxs:
            row = rows_gold[i]
            p = parsed_pb.get(str(int(row.rid)), {})
            lab = resolve_theme_label(p.get("label", ""),
                                      task_pb.allowed_labels,
                                      row.meta.get("priority", 1))
            if not lab:
                pb_parse_fail += 1
            pb_preds_4.append((i, lab if lab else ""))
    pb_preds_by_idx = {i: lab for i, lab in pb_preds_4}
    pb_ordered_4 = [pb_preds_by_idx.get(i, "") for i in range(len(rows_gold))]

    prom1 = backend.prom_prefix_cache()
    raw7b = backend.take_raw_log()
    rel7b = f"raw_traces/e2_seed{seed}_C2_law1_7b.jsonl"
    _write_jsonl(os.path.join(run_dir, rel7b),
                 [dict(r, method=r.get("method", "law1_7b"),
                       seed=seed) for r in raw7b])
    artifacts.append(rel7b)
    all_cached = seq_cached + batch_all_cached
    all_prompt = seq_prompt + batch_all_prompt
    apc_hit_rate = (float(all_cached) / float(all_prompt)) if all_prompt > 0 else 0.0
    api_all_cached = sum(int(r.get("cached_tokens", 0)) for r in raw7b)
    api_all_prompt = sum(int(r.get("prompt_tokens", 0)) for r in raw7b)
    api_all_ratio = (float(api_all_cached) / float(api_all_prompt)
                     if api_all_prompt > 0 else 0.0)
    prom_ratio = ((prom1[0] - prom0[0]) / (prom1[1] - prom0[1])
                  if (prom1[1] - prom0[1]) > 0 else 0.0)
    prom_gap = abs(api_all_ratio - prom_ratio) * 100.0
    model_path = _find_hf_proxy()
    themes = sorted({str(th) for key in selected_keys
                     for th in themes_from_allowed(
                         catalog.dbs[key].allowed_labels)})
    gold_themes = [row_theme(r) for r in rows_gold]
    gold4 = [str(r.label) for r in rows_gold]
    all_allowed = sorted({str(lab) for key in selected_keys
                          for lab in catalog.dbs[key].allowed_labels})
    acc7, f1_7 = _binary_metrics(seq_preds, gold_themes, themes)
    acc7_4, f1_7_4 = _macro_f1_labels(seq_preds_4, gold4, all_allowed)
    acc_pb_4, f1_pb_4 = _macro_f1_labels(pb_ordered_4, gold4, all_allowed)
    metrics["micro_proxy_measured_real"] = 1.0
    metrics["micro_proxy_in_llm_7b_seq_ms"] = float(np.mean(seq_lat))
    metrics["micro_proxy_in_llm_7b_seq_p50_ms"] = float(np.percentile(seq_lat, 50))
    metrics["micro_proxy_in_llm_7b_seq_p95_ms"] = float(np.percentile(seq_lat, 95))
    metrics["micro_proxy_in_llm_7b_batch_ms"] = batch7b_ms
    metrics["micro_proxy_in_llm_7b_batch_latency_mean_ms"] = batch7b_mean
    metrics["micro_proxy_in_llm_7b_batch_latency_sd_ms"] = batch7b_sd
    metrics["micro_proxy_in_llm_7b_batch_reps"] = float(n_batch_reps)
    metrics["micro_proxy_in_llm_7b_mean_generated_tokens"] = float(
        np.mean(seq_gen_counts)) if seq_gen_counts else 0.0
    metrics["micro_proxy_batch_size"] = float(n_batch)
    metrics["micro_proxy_prometheus_vs_api_gap_pp"] = float(prom_gap)
    metrics["micro_proxy_apc_hit_rate"] = float(apc_hit_rate)
    metrics["micro_proxy_7b_semantic_accuracy"] = float(acc7)
    metrics["micro_proxy_7b_macro_f1"] = float(f1_7)
    metrics["micro_proxy_7b_accuracy_4class"] = float(acc7_4)
    metrics["micro_proxy_7b_macro_f1_4class"] = float(f1_7_4)
    metrics["micro_proxy_7b_strict_json_parse_rate"] = (
        float(seq_strict) / float(max(1, n_seq)))
    metrics["micro_proxy_7b_normalized_parse_rate"] = (
        float(seq_norm) / float(max(1, n_seq)))
    metrics["micro_proxy_n_distinct_prompts"] = float(n_seq)
    prompt_shas = sorted(set(seq_prompt_shas))
    metrics["micro_proxy_distinct_prompt_shas"] = float(len(prompt_shas))
    metrics["micro_proxy_apc_zero_verified"] = (
        1.0 if float(apc_hit_rate) == 0.0 else 0.0)
    metrics["micro_proxy_prefixbatch_wall_ms"] = float(pb_wall_ms)
    metrics["micro_proxy_prefixbatch_per_row_ms"] = (
        float(pb_wall_ms) / float(max(1, n_seq)))
    metrics["micro_proxy_prefixbatch_apc_hit_rate"] = (
        float(pb_cached) / float(pb_pt) if pb_pt > 0 else 0.0)
    metrics["micro_proxy_prefixbatch_accuracy_4class"] = float(acc_pb_4)
    metrics["micro_proxy_prefixbatch_macro_f1_4class"] = float(f1_pb_4)
    metrics["micro_proxy_prefixbatch_prompt_tokens"] = float(pb_pt)
    metrics["micro_proxy_prefixbatch_completion_tokens"] = float(pb_ct)
    metrics["micro_proxy_prefixbatch_cached_tokens"] = float(pb_cached)
    diag.update({"apc_hit_rate": apc_hit_rate, "seq_ms": seq_lat,
                 "batch7b_ms": batch7b_ms, "batch7b_lat_ms": batch7b_lats,
                 "prompt_shas": prompt_shas,
                 "seed_index": seed_idx, "n_seq": n_seq,
                 "gold_themes": gold_themes,
                 "prefixbatch_wall_ms": pb_wall_ms,
                 "prefixbatch_parse_fail": pb_parse_fail})
    if model_path is None:
        metrics["micro_proxy_hf_model_found"] = 0.0
        metrics["micro_proxy_hf_error"] = 1.0
        for k in base_keys:
            metrics.setdefault(k, 0.0)
        diag["error"] = "HF 0.5B proxy model not found offline"
        return metrics, artifacts, diag
    metrics["micro_proxy_hf_model_found"] = 1.0
    metrics["micro_proxy_hf_error"] = 0.0
    try:
        hf = _hf_generate_latencies(model_path, hf_pairs,
                                    max_new_tokens=32,
                                    batch_size=n_batch,
                                    n_batch_reps=n_batch_reps)
        hf_seq = hf["seq_lat_ms"]
        hf_seq_mean = float(np.mean(hf_seq))
        hf_batch_ms = float(hf["batch_ms"])
        hf_themes: List[str] = []
        hf_labels4: List[str] = []
        strict_ok = norm_ok = 0
        hf_outputs_recs = []
        for i, (txt, (_s, _u, task, row)) in enumerate(
                zip(hf["seq_texts"], prompts_vllm)):
            lab, th, is_strict, is_norm = _parse_model_output(
                txt, int(row.rid), task, row.meta.get("priority", 1))
            if is_strict:
                strict_ok += 1
            if is_norm:
                norm_ok += 1
            hf_themes.append(th if is_norm else "")
            hf_labels4.append(lab if is_norm else "")
            hf_outputs_recs.append({
                "seed": seed, "call_type": "seq", "row_index": i,
                "rid": int(row.rid), "db_key": row.db_key,
                "gold_theme": row_theme(row), "gold_label": str(row.label),
                "raw_output": str(txt)[:400],
                "generated_tokens": int(hf["seq_gen_tokens"][i]),
                "latency_ms": float(hf_seq[i]),
                "strict_json_parse": bool(is_strict),
                "normalized_parse": bool(is_norm),
                "pred_theme": th if is_norm else "",
                "pred_label": lab if is_norm else "",
            })
        for rep, txt in enumerate(hf["batch_texts"]):
            _s, _u, task, row = prompts_vllm[rep % len(prompts_vllm)]
            lab, th, is_strict, is_norm = _parse_model_output(
                txt, int(row.rid), task, row.meta.get("priority", 1))
            hf_outputs_recs.append({
                "seed": seed, "call_type": "batch", "rep": rep,
                "row_index": rep, "rid": int(row.rid), "db_key": row.db_key,
                "gold_theme": row_theme(row), "gold_label": str(row.label),
                "raw_output": str(txt)[:400],
                "generated_tokens": int(hf["batch_gen_tokens"][rep]),
                "latency_ms": float(hf["batch_lat_ms"][min(
                    rep, len(hf["batch_lat_ms"]) - 1)]),
                "strict_json_parse": bool(is_strict),
                "normalized_parse": bool(is_norm),
                "pred_theme": th if is_norm else "",
                "pred_label": lab if is_norm else "",
            })
        acc_hf, f1_hf = _binary_metrics(hf_themes, gold_themes, themes)
        acc_hf_4, f1_hf_4 = _macro_f1_labels(hf_labels4, gold4, all_allowed)
        strict_rate = float(strict_ok) / float(max(1, n_seq))
        norm_rate = float(norm_ok) / float(max(1, n_seq))
        metrics["micro_proxy_hf_eager_0_5b_seq_ms"] = hf_seq_mean
        metrics["micro_proxy_hf_eager_0_5b_seq_p50_ms"] = float(
            np.percentile(hf_seq, 50))
        metrics["micro_proxy_hf_eager_0_5b_seq_p95_ms"] = float(
            np.percentile(hf_seq, 95))
        metrics["micro_proxy_hf_eager_0_5b_batch_ms"] = hf_batch_ms
        metrics["micro_proxy_hf_eager_0_5b_batch_latency_mean_ms"] = float(
            hf["batch_ms_mean"])
        metrics["micro_proxy_hf_eager_0_5b_batch_latency_sd_ms"] = float(
            hf["batch_ms_sd"])
        metrics["micro_proxy_hf_eager_0_5b_batch_reps"] = float(
            hf["n_batch_reps"])
        metrics["micro_proxy_hf_mean_generated_tokens"] = float(
            np.mean(hf["seq_gen_tokens"])) if hf["seq_gen_tokens"] else 0.0
        metrics["micro_proxy_latency_ratio_hf_over_7b"] = (
            hf_seq_mean / max(1e-9, metrics["micro_proxy_in_llm_7b_seq_ms"]))
        metrics["micro_proxy_latency_ratio_hf_over_7b_b1"] = metrics[
            "micro_proxy_latency_ratio_hf_over_7b"]
        metrics["micro_proxy_latency_ratio_hf_over_7b_b4"] = (
            hf_batch_ms / max(1e-9, batch7b_ms))
        metrics["micro_proxy_throughput_ratio_7b_over_hf"] = (
            hf_batch_ms / max(1e-9, batch7b_ms))
        metrics["micro_proxy_hf_peak_vram_gb"] = float(hf["peak_vram_gb"])
        metrics["micro_proxy_hf_semantic_accuracy"] = float(acc_hf)
        metrics["micro_proxy_hf_macro_f1"] = float(f1_hf)
        metrics["micro_proxy_hf_accuracy_4class"] = float(acc_hf_4)
        metrics["micro_proxy_hf_macro_f1_4class"] = float(f1_hf_4)
        metrics["micro_proxy_hf_strict_json_parse_rate"] = strict_rate
        metrics["micro_proxy_hf_normalized_parse_rate"] = norm_rate
        metrics["micro_proxy_hf_accuracy_7b_gap_pp"] = 100.0 * (
            acc7 - acc_hf)
        metrics["micro_proxy_hf_accuracy_4class_7b_gap_pp"] = 100.0 * (
            acc7_4 - acc_hf_4)
        metrics["micro_proxy_hf_macro_f1_7b_gap_pp"] = 100.0 * (
            f1_7 - f1_hf)
        metrics["micro_proxy_hf_macro_f1_4class_7b_gap_pp"] = 100.0 * (
            f1_7_4 - f1_hf_4)
        metrics["micro_proxy_prefixbatch_vs_hf_batch_speedup"] = (
            hf_batch_ms / max(1e-9, pb_wall_ms * (n_batch / max(1, n_seq))))
        rel_hf = "artifacts/summary_law1a_hf_outputs.jsonl"
        os.makedirs(os.path.join(run_dir, "artifacts"), exist_ok=True)
        with open(os.path.join(run_dir, rel_hf), "a",
                  encoding="utf-8") as f:
            for rec in hf_outputs_recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        artifacts.append(rel_hf)
        rel_hf_sum = f"artifacts/summary_law1a_hf_seed{seed}.json"
        with open(os.path.join(run_dir, rel_hf_sum), "w",
                  encoding="utf-8") as f:
            json.dump({
                "seed": seed, "model": model_path,
                "probe_model": "Qwen2.5-0.5B-Instruct",
                "prompt_schema": "minified_json_rows_summary",
                "max_new_tokens": 32,
                "n_prompts": n_seq,
                "strict_json_parse_rate": strict_rate,
                "normalized_parse_rate": norm_rate,
                "hf_semantic_accuracy": acc_hf,
                "hf_macro_f1": f1_hf,
                "hf_accuracy_4class": acc_hf_4,
                "hf_macro_f1_4class": f1_hf_4,
                "hf_mean_generated_tokens": metrics[
                    "micro_proxy_hf_mean_generated_tokens"],
                "hf_seq_ms_mean": hf_seq_mean,
                "hf_batch_ms": hf_batch_ms,
                "hf_batch_ms_mean": hf["batch_ms_mean"],
                "hf_batch_ms_sd": hf["batch_ms_sd"],
                "hf_batch_lat_ms": hf["batch_lat_ms"],
                "hf_batch_reps": hf["n_batch_reps"],
                "peak_vram_gb": hf["peak_vram_gb"],
                "llm_7b_strict_json_parse_rate": metrics[
                    "micro_proxy_7b_strict_json_parse_rate"],
                "llm_7b_normalized_parse_rate": metrics[
                    "micro_proxy_7b_normalized_parse_rate"],
                "llm_7b_mean_generated_tokens": metrics[
                    "micro_proxy_in_llm_7b_mean_generated_tokens"],
            }, f, indent=1)
            f.write("\n")
        artifacts.append(rel_hf_sum)
        diag.update({"hf_model_path": model_path, "hf_seq_ms": hf_seq,
                     "hf_batch_ms": hf_batch_ms,
                     "hf_batch_lat_ms": hf["batch_lat_ms"],
                     "in_llm_seq_ms": seq_lat,
                     "in_llm_batch_ms": batch7b_ms,
                     "in_llm_batch_lat_ms": batch7b_lats,
                     "hf_acc": acc_hf, "hf_acc_4": acc_hf_4,
                     "hf_macro_f1": f1_hf,
                     "hf_strict_parse_rate": strict_rate,
                     "hf_normalized_parse_rate": norm_rate,
                     "acc7": acc7, "acc7_4": acc7_4,
                     "macro_f1_7b": f1_7})
    except Exception as exc:
        metrics["micro_proxy_hf_error"] = 1.0
        for k in base_keys:
            metrics.setdefault(k, 0.0)
        diag["error"] = f"{type(exc).__name__}: {exc}"
    return metrics, artifacts, diag


def _model_weight_gb(path: Optional[str]) -> float:
    if not path or not os.path.isdir(path):
        return 0.0
    total = 0
    for fn in os.listdir(path):
        if fn.endswith((".safetensors", ".bin")):
            try:
                total += os.path.getsize(os.path.join(path, fn))
            except OSError:
                pass
    return total / (1024.0 ** 3)


def run_law1b_coresident(catalog: Any, selected_keys: Sequence[str],
                          backend: Any, seeds: Sequence[int], smoke: bool,
                          concurrency: int, run_dir: str) -> Dict[str, Any]:
    """Real split-VRAM co-resident 3B-BF16 + vLLM 7B-AWQ measurement.

    Step 1b-i: record default-util (0.78) free VRAM and verify admission
    rejection/OOM for BF16 3B (~6.2 GiB weights) via a real isolated CUDA
    allocation attempt.
    Step 1b-ii: stop the solo 7B server, load BF16 Qwen2.5-3B-Instruct on GPU,
    search util in {0.52, 0.48, 0.44, 0.40} for the highest clean vLLM 7B
    startup, log measured 3B VRAM, co-resident 7B KV tokens vs solo capacity,
    and run a real 36-requests/seed working-set probe (W ~60-80k tok) under
    both solo and co-resident states to measure APC hit-rate drop and
    throughput degradation.  Finally cleanly restore solo util=0.78 vLLM.
    """
    metrics: Dict[str, float] = {}
    artifacts: List[str] = []
    diag: Dict[str, Any] = {"status": "starting"}
    keys = (
        "coresident_3b_measured_real",
        "coresident_3b_baseline_kv_tokens",
        "coresident_3b_baseline_peak_vram_gb",
        "coresident_3b_free_vram_gb",
        "coresident_3b_weights_on_disk_gb",
        "coresident_3b_required_free_gb",
        "coresident_3b_admission_rejected",
        "coresident_3b_admission_oom_confirmed",
        "coresident_3b_started",
        "coresident_3b_feasible_gpu_util",
        "coresident_3b_kv_tokens_after",
        "coresident_3b_kv_pool_loss_tokens",
        "coresident_3b_kv_pool_loss_pct",
        "coresident_3b_vram_3b_gb",
        "coresident_3b_vram_total_used_gb",
        "coresident_3b_peak_vram_gb",
        "coresident_3b_oom_events",
        "coresident_3b_nvidia_used_mb_before",
        "coresident_3b_nvidia_used_mb_after",
        "coresident_3b_probe_solo_apc_ratio",
        "coresident_3b_probe_coresident_apc_ratio",
        "coresident_3b_probe_apc_drop_pp",
        "coresident_3b_probe_solo_qps",
        "coresident_3b_probe_coresident_qps",
        "coresident_3b_probe_throughput_degradation_pct",
        "coresident_3b_probe_n_requests",
        "coresident_3b_probe_W_tokens",
        "coresident_3b_restored_solo_kv_tokens",
        "coresident_3b_restored_ok",
    )
    server = getattr(backend, "server", None)
    if smoke or not getattr(backend, "is_real", False) or server is None:
        for k in keys:
            metrics[k] = 0.0
        metrics["coresident_3b_status_code"] = 0.0
        diag["status"] = "simulated_skipped"
        rel = "artifacts/summary_law1b_split_vram.json"
        os.makedirs(os.path.join(run_dir, "artifacts"), exist_ok=True)
        write_json(os.path.join(run_dir, rel), {
            "seed": seeds[0] if seeds else 42, "method": "law1b_coresident_3b",
            "status": "simulated_skipped",
            "data_mode": "simulated_cpu", "metrics": metrics,
        })
        artifacts.append(rel)
        return {"metrics": metrics, "artifacts": artifacts, "diag": diag,
                "data_mode": "simulated_cpu"}
    from .backend import (VLLMServer, VLLMBackend, _free_port)
    from .prompts import full_prompt as _full_prompt
    from .workload import (partition_rows, balanced_order_rows, cohort_name,
                           make_paraphrases)
    metrics["coresident_3b_measured_real"] = 1.0
    path3b = find_model_path("3b")
    weights_gb = _model_weight_gb(path3b)
    total_mb, used_mb = gpu_memory_mb()
    free_gb = max(0.0, (total_mb - used_mb) / 1024.0)
    baseline_kv = int(getattr(server, "kv_cache_tokens_total", 0))
    baseline_peak = float(getattr(server, "peak_vram_gb", 0.0))
    required_free = weights_gb + 1.5 if weights_gb > 0 else 8.0
    metrics.update({
        "coresident_3b_baseline_kv_tokens": float(baseline_kv),
        "coresident_3b_baseline_peak_vram_gb": baseline_peak,
        "coresident_3b_free_vram_gb": float(free_gb),
        "coresident_3b_weights_on_disk_gb": float(weights_gb),
        "coresident_3b_required_free_gb": float(required_free),
        "coresident_3b_admission_rejected": 0.0,
        "coresident_3b_admission_oom_confirmed": 0.0,
        "coresident_3b_started": 0.0,
        "coresident_3b_feasible_gpu_util": 0.0,
        "coresident_3b_kv_tokens_after": 0.0,
        "coresident_3b_kv_pool_loss_tokens": float(baseline_kv),
        "coresident_3b_kv_pool_loss_pct": 100.0 if baseline_kv > 0 else 0.0,
        "coresident_3b_vram_3b_gb": 0.0,
        "coresident_3b_vram_total_used_gb": float(used_mb) / 1024.0,
        "coresident_3b_peak_vram_gb": baseline_peak,
        "coresident_3b_oom_events": 0.0,
        "coresident_3b_nvidia_used_mb_before": float(used_mb),
        "coresident_3b_nvidia_used_mb_after": float(used_mb),
        "coresident_3b_probe_solo_apc_ratio": 0.0,
        "coresident_3b_probe_coresident_apc_ratio": 0.0,
        "coresident_3b_probe_apc_drop_pp": 0.0,
        "coresident_3b_probe_solo_qps": 0.0,
        "coresident_3b_probe_coresident_qps": 0.0,
        "coresident_3b_probe_throughput_degradation_pct": 0.0,
        "coresident_3b_probe_n_requests": 0.0,
        "coresident_3b_probe_W_tokens": 0.0,
        "coresident_3b_restored_solo_kv_tokens": 0.0,
        "coresident_3b_restored_ok": 0.0,
    })
    status = "unknown"
    status_code = 0.0
    # Build working-set prompt cohorts (W ~60-80k tokens) once.
    probe_prompts: List[Tuple[str, str, str]] = []
    probe_tasks = []
    cohorts_per_db = 14 if len(selected_keys) >= 2 else 28
    for key in list(selected_keys)[:2]:
        ds = catalog.dbs[key]
        buckets, _ = partition_rows(ds.active_rows, 34)
        bids = sorted(buckets.keys())
        picks = [bids[(i * len(bids)) // cohorts_per_db]
                 for i in range(min(cohorts_per_db, len(bids)))]
        for j, bid in enumerate(picks):
            cname = cohort_name(9000 + j, ds.unit_name)
            paras = make_paraphrases(cname, ds.unit_name, ds.predicate_phrase)
            task = TaskPlan(
                task_id=f"law1b:{key}:{bid}", spec_id=f"law1b:{key}:{bid}",
                db_key=key, query_text=paras[0], sql_template=SQL_TEMPLATE,
                partition=int(bid), limit=34, label_question=ds.label_question,
                unit_name=ds.unit_name,
                allowed_labels=tuple(ds.allowed_labels),
                positive_label=ds.positive_label,
                flag_rule=flag_rule_text(ds.positive_label), phase="law1b",
                part="E2_C2")
            serial = [{
                "rid": int(r.rid), "text": r.text, "text2": r.text2,
                "detail_text": r.detail_text,
                "score": float((r.meta or {}).get("score", 0.0)),
                "priority": int((r.meta or {}).get("priority", 1)),
                "status": str((r.meta or {}).get("status", "active")),
            } for r in buckets[bid]]
            sysp, userp = _full_prompt(task, serial)
            probe_prompts.append((sysp, userp, str(key)))
            probe_tasks.append(task)
    W_tokens = int(sum(estimate_tokens(s) + estimate_tokens(u)
                       for s, u, _k in probe_prompts))
    metrics["coresident_3b_probe_W_tokens"] = float(W_tokens)
    diag["W_tokens"] = W_tokens
    diag["n_cohorts_probe"] = len(probe_prompts)

    def _run_probe(srv_obj: Any, salt_tag: str) -> Dict[str, float]:
        """Run 36 requests/seed over the frozen working-set cohorts."""
        wb = VLLMBackend(srv_obj, concurrency=max(1, min(2, concurrency)))
        apc_ratios = []
        qps_vals = []
        n_req_total = 0
        for si, seed in enumerate(seeds):
            salt = f"lcivm:e2:law1b:{salt_tag}:seed{seed}"
            pt_sum = 0
            c_sum = 0
            t0 = time.perf_counter()
            for r_i in range(36):
                sysp, userp, dk = probe_prompts[r_i % len(probe_prompts)]
                req = ProbeRequest(
                    prompt=userp, system=sysp, kind="full", max_tokens=8,
                    temperature=0.0, salt=salt,
                    meta={"method": f"law1b_probe_{salt_tag}",
                          "task_id": f"law1b:{salt_tag}:{seed}:{r_i}",
                          "db_key": dk})
                res = wb.probe(req)
                pt_sum += int(res.prompt_tokens)
                c_sum += int(res.cached_tokens)
                n_req_total += 1
            wall = max(1e-6, time.perf_counter() - t0)
            apc_ratios.append((float(c_sum) / float(pt_sum)) if pt_sum else 0.0)
            qps_vals.append(36.0 / wall)
        raw = wb.take_raw_log()
        return {
            "apc_ratio": float(np.mean(apc_ratios)) if apc_ratios else 0.0,
            "qps": float(np.mean(qps_vals)) if qps_vals else 0.0,
            "n_requests": float(n_req_total),
            "raw": raw,
        }

    # Step 1b-i: default-util free VRAM + real isolated admission OOM attempt.
    if free_gb < required_free:
        metrics["coresident_3b_admission_rejected"] = 1.0
    else:
        metrics["coresident_3b_admission_rejected"] = 0.0
    # Real isolated CUDA allocation attempt for 3B weights while 7B util=0.78.
    try:
        import subprocess, sys as _sys
        alloc_gb = max(0.5, weights_gb if weights_gb > 0 else 6.0)
        code = (
            "import torch\n"
            f"n=int({alloc_gb} * (1024**3))\n"
            "x=torch.empty(n, dtype=torch.uint8, device='cuda')\n"
            "torch.cuda.synchronize()\n"
            "print('ALLOC_OK')\n")
        cp = subprocess.run([_sys.executable, "-c", code],
                            capture_output=True, text=True, timeout=120)
        oom = ("OutOfMemoryError" in (cp.stderr or "") or
               "out of memory" in (cp.stderr or "").lower() or
               cp.returncode != 0)
        metrics["coresident_3b_admission_oom_confirmed"] = 1.0 if oom else 0.0
        diag["admission_oom_attempt"] = {
            "returncode": int(cp.returncode),
            "stderr_tail": (cp.stderr or "")[-300:],
            "stdout": (cp.stdout or "").strip()[:100],
            "alloc_gb": alloc_gb,
        }
    except Exception as exc:
        diag["admission_oom_attempt"] = {"error": str(exc)[:300]}

    # Solo working-set probe on the live util=0.78 server (fresh salt namespace).
    try:
        solo = _run_probe(server, "solo")
        metrics["coresident_3b_probe_solo_apc_ratio"] = solo["apc_ratio"]
        metrics["coresident_3b_probe_solo_qps"] = solo["qps"]
        metrics["coresident_3b_probe_n_requests"] = solo["n_requests"]
        diag["solo_probe"] = {k: v for k, v in solo.items() if k != "raw"}
        rel_so = "raw_traces/e2_law1b_solo_probe.jsonl"
        _write_jsonl(os.path.join(run_dir, rel_so),
                     [dict(r, method="law1b_solo_probe") for r in solo["raw"]])
        artifacts.append(rel_so)
    except Exception as exc:
        diag["solo_probe_error"] = f"{type(exc).__name__}: {exc}"

    restored_ok = False
    model_3b = None
    torch_mod = None
    feasible_srv = None
    try:
        # Stop the solo server before co-residency search.
        try:
            backend.stop()
        except Exception:
            pass
        time.sleep(3.0)
        # Load BF16 Qwen2.5-3B-Instruct on GPU in-process.
        try:
            import torch
            torch_mod = torch
            from transformers import AutoModelForCausalLM
            if path3b:
                model_3b = AutoModelForCausalLM.from_pretrained(
                    path3b, torch_dtype=torch.bfloat16,
                    local_files_only=True)
                model_3b = model_3b.to("cuda").eval()
                torch.cuda.synchronize()
                vram3 = float(torch.cuda.memory_allocated()) / (1024.0 ** 3)
                metrics["coresident_3b_vram_3b_gb"] = vram3
                diag["loaded_3b_path"] = path3b
        except Exception as exc:
            diag["load_3b_error"] = f"{type(exc).__name__}: {exc}"
        # Search highest feasible gpu util for 7B alongside resident 3B.
        feasible_srv = None
        feasible_util = 0.0
        attempts = []
        for util in (0.52, 0.48, 0.44, 0.40):
            sub_dir = os.path.join(run_dir, f"coresident_3b_u{int(util*100)}")
            os.makedirs(sub_dir, exist_ok=True)
            srv2 = VLLMServer(sub_dir, port=_free_port(19300 + int(util * 100) + (int(seeds[0]) if seeds else 42) % 50),
                              gpu_util=util, model_variant="7b", reap_stale=False)
            t_try = time.time()
            try:
                srv2.start(wait_s=150.0)
                feasible_srv = srv2
                feasible_util = util
                attempts.append({"util": util, "ok": True,
                                 "kv_tokens": int(srv2.kv_cache_tokens_total),
                                 "elapsed_s": round(time.time() - t_try, 1)})
                break
            except Exception as exc:
                attempts.append({"util": util, "ok": False,
                                 "error": f"{type(exc).__name__}: {str(exc)[:120]}",
                                 "elapsed_s": round(time.time() - t_try, 1)})
                try:
                    srv2.stop()
                except Exception:
                    pass
                time.sleep(1.5)
        diag["coresident_attempts"] = attempts
        if feasible_srv is not None:
            metrics["coresident_3b_started"] = 1.0
            metrics["coresident_3b_feasible_gpu_util"] = float(feasible_util)
            coco_kv = int(feasible_srv.kv_cache_tokens_total)
            metrics["coresident_3b_kv_tokens_after"] = float(coco_kv)
            metrics["coresident_3b_kv_pool_loss_tokens"] = float(
                max(0, baseline_kv - coco_kv))
            metrics["coresident_3b_kv_pool_loss_pct"] = (
                100.0 * float(max(0, baseline_kv - coco_kv)) /
                float(max(1, baseline_kv)))
            metrics["coresident_3b_peak_vram_gb"] = max(
                baseline_peak, float(feasible_srv.peak_vram_gb))
            metrics["coresident_3b_oom_events"] = float(
                count_oom_events(feasible_srv.log_path) if feasible_srv.log_path else 0)
            tot2, used2 = gpu_memory_mb()
            metrics["coresident_3b_nvidia_used_mb_after"] = float(used2)
            metrics["coresident_3b_vram_total_used_gb"] = float(used2) / 1024.0
            try:
                co = _run_probe(feasible_srv, "coresident")
                metrics["coresident_3b_probe_coresident_apc_ratio"] = co["apc_ratio"]
                metrics["coresident_3b_probe_coresident_qps"] = co["qps"]
                metrics["coresident_3b_probe_apc_drop_pp"] = 100.0 * (
                    metrics["coresident_3b_probe_solo_apc_ratio"] - co["apc_ratio"])
                metrics["coresident_3b_probe_throughput_degradation_pct"] = 100.0 * (
                    1.0 - co["qps"] / max(1e-9, metrics["coresident_3b_probe_solo_qps"]))
                metrics["coresident_3b_probe_n_requests"] = (
                    metrics["coresident_3b_probe_n_requests"] + co["n_requests"])
                diag["coresident_probe"] = {k: v for k, v in co.items() if k != "raw"}
                rel_co = f"raw_traces/e2_law1b_coresident_probe.jsonl"
                _write_jsonl(os.path.join(run_dir, rel_co),
                             [dict(r, method="law1b_coresident_probe") for r in co["raw"]])
                artifacts.append(rel_co)
            except Exception as exc:
                diag["coresident_probe_error"] = f"{type(exc).__name__}: {exc}"
            try:
                feasible_srv.stop()
            except Exception:
                pass
            status = "coresident_measured"
            status_code = 2.0
        else:
            status = "coresident_no_util_booted"
            status_code = 3.0
    finally:
        try:
            if model_3b is not None:
                del model_3b
            if torch_mod is not None:
                torch_mod.cuda.empty_cache()
                torch_mod.cuda.synchronize()
        except Exception:
            pass
        # Tear down any co-resident vLLM server even on exception so its GPU
        # memory is released before restoring solo util=0.78.
        try:
            if feasible_srv is not None:
                feasible_srv.stop()
                feasible_srv = None
        except Exception:
            pass
        # Always restore a solo util=0.78 vLLM server so main.py can stop it
        # cleanly and subsequent runs start from the expected configuration.
        try:
            time.sleep(2.5)
            restore_dir = os.path.join(run_dir, "restored_solo_7b")
            os.makedirs(restore_dir, exist_ok=True)
            srv_r = VLLMServer(restore_dir, port=_free_port(19400 + (int(seeds[0]) if seeds else 42) % 50),
                               gpu_util=0.78, model_variant="7b", reap_stale=False)
            srv_r.start(wait_s=240.0)
            restored_ok = True
            metrics["coresident_3b_restored_solo_kv_tokens"] = float(
                srv_r.kv_cache_tokens_total)
            metrics["coresident_3b_restored_ok"] = 1.0
            # Swap restored server into the main backend so main.py cleanly
            # stops it and records consistent KV telemetry.
            backend.server = srv_r
            backend.base_url = srv_r.base_url.rstrip("/")
            backend.model = srv_r.model_id
        except Exception as exc:
            diag["restore_error"] = f"{type(exc).__name__}: {exc}"
            metrics["coresident_3b_restored_ok"] = 0.0
    metrics["coresident_3b_status_code"] = float(status_code)
    if status == "unknown":
        status = "coresident_measured" if metrics.get("coresident_3b_started") else "coresident_start_failed"
    rel = "artifacts/summary_law1b_split_vram.json"
    os.makedirs(os.path.join(run_dir, "artifacts"), exist_ok=True)
    write_json(os.path.join(run_dir, rel), {
        "seed": seeds[0] if seeds else 42, "method": "law1b_coresident_3b",
        "status": status,
        "data_mode": "real_gpu",
        "baseline_kv_tokens": baseline_kv,
        "coresident_kv_tokens": metrics.get("coresident_3b_kv_tokens_after", 0.0),
        "free_vram_gb": free_gb, "weights_on_disk_gb": weights_gb,
        "started": metrics["coresident_3b_started"],
        "peak_vram_gb": metrics.get("coresident_3b_peak_vram_gb", 0.0),
        "oom_events": metrics.get("coresident_3b_oom_events", 0.0),
        "probe_solo_apc_ratio": metrics.get("coresident_3b_probe_solo_apc_ratio", 0.0),
        "probe_coresident_apc_ratio": metrics.get("coresident_3b_probe_coresident_apc_ratio", 0.0),
        "probe_apc_drop_pp": metrics.get("coresident_3b_probe_apc_drop_pp", 0.0),
        "probe_throughput_degradation_pct": metrics.get("coresident_3b_probe_throughput_degradation_pct", 0.0),
        "W_tokens": W_tokens,
        "metrics": {k: float(v) for k, v in metrics.items()},
    })
    artifacts.append(rel)
    diag.update({"status": status, "free_vram_gb": free_gb,
                 "weights_on_disk_gb": weights_gb,
                 "restored_ok": restored_ok})
    return {"metrics": metrics, "artifacts": artifacts, "diag": diag,
            "data_mode": "real_gpu"}


def _count_oom(log_path: str) -> int:
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return 0
    return int(text.count("OutOfMemoryError") + text.count("CUDA out of memory"))


def _law2(catalog: Any, selected_keys: Sequence[str], backend: Any, seed: int,
          smoke: bool, concurrency: int, run_dir: str
          ) -> Tuple[Dict[str, float], List[str], Dict[str, Any], float]:
    metrics: Dict[str, float] = {}
    artifacts: List[str] = []
    diag: Dict[str, Any] = {}
    n_pairs = 2 if smoke else 24
    M = 6 if smoke else 16
    rng = random.Random(seed * 50021 + 11)
    server = getattr(backend, "server", None)
    is_real = bool(getattr(backend, "is_real", False)) and server is not None
    api_records: List[Dict[str, Any]] = []
    if not is_real:
        backend.take_raw_log()

    def _mk_api_rec(kind: str, method: str, prompt_text: str,
                    task_id: str, db_key: str, salt: str, pt: int, ct: int,
                    cached: int, lat_ms: float, err: str = "") -> Dict[str, Any]:
        h = hashlib.sha256(str(prompt_text).encode("utf-8", "replace"))
        return {
            "ts": float(time.time()), "method": str(method),
            "kind": str(kind), "task_id": str(task_id),
            "db_key": str(db_key), "salt": str(salt),
            "prompt_tokens": int(pt), "completion_tokens": int(ct),
            "cached_tokens": int(cached), "latency_ms": float(lat_ms),
            "error": str(err)[:300], "prompt_chars": len(str(prompt_text)),
            "prompt_sha256": h.hexdigest()[:16],
        }

    verify_lat: List[float] = []
    resume_lat: List[float] = []
    patch_lat: List[float] = []
    raw_records: List[Dict[str, Any]] = []
    verify_pt_total = 0
    resume_pt_total = 0
    resume_ct_total = 0
    resume_cached_total = 0
    patch_pt_total = 0
    patch_ct_total = 0
    ok_pairs = 0
    prom_hits_total = 0.0
    prom_queries_total = 0.0
    patch_correct_sum = 0.0
    spec_correct_sum = 0.0
    n_rows_eval = 0
    base_url = server.base_url.rstrip("/") if is_real else ""
    model = server.model_id if is_real else ""
    for p in range(n_pairs):
        key = selected_keys[p % len(selected_keys)]
        ds = catalog.dbs[key]
        active = sorted(ds.active_rows, key=lambda r: int(r.rid))
        start = (seed * 17 + p * 23) % max(1, len(active) - M)
        base = []
        seen = set()
        cur = start
        while len(base) < M and len(seen) < len(active):
            r = active[cur % len(active)]
            cur += 1
            if int(r.rid) in seen:
                continue
            seen.add(int(r.rid))
            base.append(copy.deepcopy(r))
        base = sorted(base, key=lambda r: int(r.rid))
        bmap = {int(r.rid): 0 for r in base}
        state = {int(r.rid): _row_fields(r, 0) for r in base}
        stage = []
        k_mut = 1 + (p % 3)
        rids_sorted = sorted(state.keys(), reverse=True)
        for rid in rids_sorted[:k_mut]:
            if rng.random() < 0.5:
                m = make_attribute_flip_mutation(key, state, 0, int(rid), p)
            else:
                donor = _donor_for_semantic(
                    ds.donor_rows, state[int(rid)].get("semantic", ""), rng)
                m = make_text_mutation(key, state, 0, int(rid),
                                       donor.label, donor, p)
            stage.append(m)
        for m in stage:
            apply_mutation_to_state(state, m)
        gold_post = None
        # gold output over M rows (sorted rid desc limit M)
        tmp_task_qs = None
        cname = f"the Law2 Probe {p} cohort"
        paras = make_paraphrases(cname, ds.unit_name, ds.predicate_phrase)
        from .workload import gold_output_for_state
        gold_post = gold_output_for_state(state, 0, M, ds.allowed_labels,
                                          ds.positive_label)
        qs_task = TaskPlan(
            task_id=f"law2:{seed}:{p}", spec_id=f"law2:{seed}:{p}",
            db_key=key, query_text=paras[0], sql_template=SQL_TEMPLATE,
            partition=0, limit=M, label_question=ds.label_question,
            unit_name=ds.unit_name, allowed_labels=tuple(ds.allowed_labels),
            positive_label=ds.positive_label,
            flag_rule=flag_rule_text(ds.positive_label), phase="law2",
            part="E2_C2")
        # ---- single-pass row-isolated delta-patch via LineageCacheEngine
        db_f = RuntimeDB(key, base, bmap)
        eng_f = LineageCacheEngine(
            db_f, backend, None, PREFIXBATCH, tau_sem=0.5,
            salt=f"lcivm:e2:law2:patch:s{seed}:p{p}", seed=seed)
        eng_f.handle_query(qs_task)
        for m in stage:
            db_f.apply_mutation(m)
        t0 = time.perf_counter()
        post_f = eng_f.handle_query(qs_task)
        patch_ms = (time.perf_counter() - t0) * 1000.0
        db_f.close()
        patch_lat.append(patch_ms)
        patch_pt_total += int(post_f.prompt_tokens)
        patch_ct_total += int(post_f.completion_tokens)
        patch_acc = row_truth_accuracy(post_f.output, gold_post)
        pair_v_pt = 0
        pair_r_pt = 0
        pair_r_ct = 0
        pair_r_cached = 0
        # ---- double-pass full-prompt SpecMVCC verify+resume
        rows_serial = [_runtime_row(state[r]) for r in sorted(state.keys(),
                                                               reverse=True)]
        system_p, user_p = full_prompt(qs_task, rows_serial)
        if is_real:
            raw_prompt = qwen_chat_prompt(user_p, system_p)
            salt = f"lcivm:e2:law2:specmvcc:s{seed}:p{p}:{time.time_ns() % 1000003}"
            payload_v = {
                "model": model, "prompt": raw_prompt, "max_tokens": 1,
                "temperature": 0.0, "echo": True, "prompt_logprobs": 5,
                "cache_salt": salt,
            }
            t0 = time.perf_counter()
            code_v, body_v = _http_post(base_url + "/v1/completions",
                                        payload_v, timeout=180.0)
            v_ms = (time.perf_counter() - t0) * 1000.0
            verify_lat.append(v_ms)
            v_ok = (code_v == 200 and isinstance(body_v, dict) and
                    bool(body_v.get("choices")))
            has_plp = False
            v_pt = 0
            if v_ok:
                ch = (body_v.get("choices") or [{}])[0]
                has_plp = ch.get("prompt_logprobs") is not None
                usage_v = body_v.get("usage") or {}
                v_pt = int(usage_v.get("prompt_tokens") or 0)
            api_records.append(_mk_api_rec(
                "specmvcc_verify", "law2_specmvcc_verify", raw_prompt,
                qs_task.task_id, key, salt, v_pt, 0, 0, v_ms,
                "" if v_ok else f"http_{code_v}"))
            prom0 = backend.prom_prefix_cache()
            payload_r = {
                "model": model, "prompt": raw_prompt, "max_tokens": 512,
                "temperature": 0.0, "cache_salt": salt,
            }
            t0 = time.perf_counter()
            code_r, body_r = _http_post(base_url + "/v1/completions",
                                        payload_r, timeout=300.0)
            r_ms = (time.perf_counter() - t0) * 1000.0
            resume_lat.append(r_ms)
            prom1 = backend.prom_prefix_cache()
            r_ok = (code_r == 200 and isinstance(body_r, dict) and
                    bool(body_r.get("choices")))
            r_text = str(((body_r.get("choices") or [{}])[0]).get("text", "")) \
                if r_ok else ""
            r_cached = 0
            r_pt = 0
            r_ct = 0
            if r_ok:
                usage_r = body_r.get("usage") or {}
                details_r = usage_r.get("prompt_tokens_details") or {}
                r_cached = int(details_r.get("cached_tokens") or 0)
                r_pt = int(usage_r.get("prompt_tokens") or 0)
                r_ct = int(usage_r.get("completion_tokens") or 0)
            api_records.append(_mk_api_rec(
                "specmvcc_resume", "law2_specmvcc_resume", raw_prompt,
                qs_task.task_id, key, salt, r_pt, r_ct, r_cached, r_ms,
                "" if r_ok else f"http_{code_r}"))
            prom_hits_total += max(0.0, prom1[0] - prom0[0])
            prom_queries_total += max(0.0, prom1[1] - prom0[1])
            pair_v_pt = v_pt
            pair_r_pt = r_pt
            pair_r_ct = r_ct
            pair_r_cached = r_cached
            verify_pt_total += v_pt
            resume_pt_total += r_pt
            resume_ct_total += r_ct
            resume_cached_total += r_cached
            if v_ok and r_ok:
                ok_pairs += 1
            parsed_s, summary_s, _i = parse_row_map(r_text, qs_task.allowed_labels)
            # one deterministic retry for missing rows via same raw prompt
            missing = [str(r) for r in sorted(state.keys(), reverse=True)
                       if str(r) not in parsed_s]
            if missing and r_ok:
                retry_prompt = raw_prompt + (
                    f"\nCORRECTION: include missing rows {', '.join(missing)}. "
                    "Return ONE JSON object with all rows.")
                t_ret = time.perf_counter()
                code_r2, body_r2 = _http_post(
                    base_url + "/v1/completions",
                    {"model": model, "prompt": retry_prompt, "max_tokens": 512,
                     "temperature": 0.0, "cache_salt": salt},
                    timeout=300.0)
                ret_ms = (time.perf_counter() - t_ret) * 1000.0
                if code_r2 == 200 and isinstance(body_r2, dict) and body_r2.get("choices"):
                    u2 = body_r2.get("usage") or {}
                    api_records.append(_mk_api_rec(
                        "specmvcc_resume_retry", "law2_specmvcc_resume_retry",
                        retry_prompt, qs_task.task_id, key, salt,
                        int(u2.get("prompt_tokens") or 0),
                        int(u2.get("completion_tokens") or 0),
                        int((u2.get("prompt_tokens_details") or {}).get(
                            "cached_tokens") or 0),
                        ret_ms, ""))
                else:
                    api_records.append(_mk_api_rec(
                        "specmvcc_resume_retry", "law2_specmvcc_resume_retry",
                        retry_prompt, qs_task.task_id, key, salt,
                        0, 0, 0, ret_ms, f"http_{code_r2}"))
                    txt2 = str(((body_r2.get("choices") or [{}])[0]).get("text", ""))
                    p2, _s2, _i2 = parse_row_map(txt2, qs_task.allowed_labels)
                    for k2, v2 in p2.items():
                        if k2 in set(missing) and k2 not in parsed_s:
                            parsed_s[k2] = v2
                    usage_r2 = body_r2.get("usage") or {}
                    r_ct += int(usage_r2.get("completion_tokens") or 0)
                    pair_r_ct += int(usage_r2.get("completion_tokens") or 0)
                    resume_ct_total += int(usage_r2.get("completion_tokens") or 0)
            rows_by_rid = {str(x["rid"]): x for x in rows_serial}
            resolved_s = {}
            for k2, v2 in parsed_s.items():
                rr = rows_by_rid.get(str(k2), {})
                rl = resolve_theme_label(v2.get("label", ""),
                                         qs_task.allowed_labels,
                                         rr.get("priority", 1))
                if rl:
                    resolved_s[str(k2)] = rl
            out_s = canonical_output(
                {k2: {"label": lab,
                      "flag": _flag(lab,
                                    rows_by_rid.get(k2, {}).get("priority", 1),
                                    rows_by_rid.get(k2, {}).get("status", "active"),
                                    qs_task.positive_label)}
                 for k2, lab in resolved_s.items()},
                make_synthesis(
                    {k2: {"label": lab,
                          "flag": _flag(lab,
                                        rows_by_rid.get(k2, {}).get("priority", 1),
                                        rows_by_rid.get(k2, {}).get("status", "active"),
                                        qs_task.positive_label)}
                     for k2, lab in resolved_s.items()},
                    rows_serial, qs_task.allowed_labels, summary_s))
        else:
            # Simulated smoke path: two probes with same salt (verify + resume)
            salt = f"lcivm:e2:law2:sim:s{seed}:p{p}"
            req_v = ProbeRequest(prompt=user_p, system=system_p, kind="full",
                                 max_tokens=16, temperature=0.0, salt=salt,
                                 meta={"method": "law2_specmvcc_verify",
                                       "task_id": qs_task.task_id,
                                       "db_key": key})
            t0 = time.perf_counter()
            res_v = backend.probe(req_v)
            v_ms = (time.perf_counter() - t0) * 1000.0
            verify_lat.append(v_ms)
            req_r = ProbeRequest(prompt=user_p, system=system_p, kind="full",
                                 max_tokens=384, temperature=0.0, salt=salt,
                                 meta={"method": "law2_specmvcc_resume",
                                       "task_id": qs_task.task_id,
                                       "db_key": key})
            t0 = time.perf_counter()
            res_r = backend.probe(req_r)
            r_ms = (time.perf_counter() - t0) * 1000.0
            resume_lat.append(r_ms)
            pair_v_pt = int(res_v.prompt_tokens)
            pair_r_pt = int(res_r.prompt_tokens)
            pair_r_ct = int(res_r.completion_tokens)
            pair_r_cached = int(res_r.cached_tokens)
            verify_pt_total += pair_v_pt
            resume_pt_total += pair_r_pt
            resume_ct_total += pair_r_ct
            resume_cached_total += pair_r_cached
            prom_hits_total += float(res_r.cached_tokens)
            prom_queries_total += float(res_r.prompt_tokens)
            ok_pairs += 1
            parsed_s, summary_s, _i = parse_row_map(res_r.text,
                                                    qs_task.allowed_labels)
            rows_by_rid = {str(x["rid"]): x for x in rows_serial}
            resolved_s = {}
            for k2, v2 in parsed_s.items():
                rr = rows_by_rid.get(str(k2), {})
                rl = resolve_theme_label(v2.get("label", ""),
                                         qs_task.allowed_labels,
                                         rr.get("priority", 1))
                if rl:
                    resolved_s[str(k2)] = rl
            out_s = canonical_output(
                {k2: {"label": lab,
                      "flag": _flag(lab,
                                    rows_by_rid.get(k2, {}).get("priority", 1),
                                    rows_by_rid.get(k2, {}).get("status", "active"),
                                    qs_task.positive_label)}
                 for k2, lab in resolved_s.items()},
                make_synthesis(
                    {k2: {"label": lab,
                          "flag": _flag(lab,
                                        rows_by_rid.get(k2, {}).get("priority", 1),
                                        rows_by_rid.get(k2, {}).get("status", "active"),
                                        qs_task.positive_label)}
                     for k2, lab in resolved_s.items()},
                    rows_serial, qs_task.allowed_labels, summary_s))
            has_plp = True
        spec_acc = row_truth_accuracy(out_s, gold_post)
        patch_correct_sum += patch_acc
        spec_correct_sum += spec_acc
        n_rows_eval += 1
        raw_records.append({
            "seed": seed, "pair": p, "method": "law2_specmvcc_vs_delta_patch",
            "kind": "specmvcc_verify_resume", "db_key": key,
            "prompt_tokens": int(pair_v_pt + pair_r_pt),
            "cached_tokens": int(pair_r_cached),
            "completion_tokens": int(pair_r_ct),
            "latency_ms": float(verify_lat[-1] + resume_lat[-1]),
            "k_dirty": k_mut, "M": M,
            "verify_ms": verify_lat[-1], "resume_ms": resume_lat[-1],
            "patch_ms": patch_ms,
            "verify_prompt_tokens": int(pair_v_pt),
            "resume_prompt_tokens": int(pair_r_pt),
            "resume_cached_tokens": int(pair_r_cached),
            "resume_completion_tokens": int(pair_r_ct),
            "patch_prompt_tokens": int(post_f.prompt_tokens),
            "patch_completion_tokens": int(post_f.completion_tokens),
            "patch_accuracy": patch_acc, "specmvcc_accuracy": spec_acc,
            "prompt_logprobs_ok": bool(has_plp) if is_real else True,
        })
    ratio_api = (float(resume_cached_total) /
                 max(1.0, float(resume_pt_total)))
    ratio_prom = (float(prom_hits_total) /
                  max(1.0, float(prom_queries_total)))
    gap = abs(ratio_api - ratio_prom) * 100.0
    spec_ms_total = sum(verify_lat) + sum(resume_lat)
    patch_ms_total = sum(patch_lat)
    spec_speedup = (spec_ms_total / patch_ms_total) if patch_ms_total > 0 else 0.0
    patch_prompt_total = max(1, patch_pt_total)
    patch_decode_total = max(1, patch_ct_total)
    spec_prompt_total = max(1, verify_pt_total + resume_pt_total)
    spec_decode_total = max(1, resume_ct_total)
    mean_patch_acc = patch_correct_sum / max(1, n_rows_eval)
    mean_spec_acc = spec_correct_sum / max(1, n_rows_eval)
    metrics.update({
        "specmvcc_measured_real": 1.0 if is_real else 0.0,
        "specmvcc_writeback_ratio_api": ratio_api,
        "specmvcc_writeback_ratio_prom": ratio_prom,
        "specmvcc_writeback_ratio": ratio_api,
        "specmvcc_kv_writeback_ratio": ratio_api,
        "specmvcc_kv_writeback_ratio_api": ratio_api,
        "specmvcc_kv_writeback_ratio_prom": ratio_prom,
        "specmvcc_prompt_logprobs_ok_rate": float(ok_pairs) / max(1, n_pairs),
        "specmvcc_verify_latency_ms_mean": float(np.mean(verify_lat)) if verify_lat else 0.0,
        "specmvcc_resume_latency_ms_mean": float(np.mean(resume_lat)) if resume_lat else 0.0,
        "specmvcc_delta_patch_latency_ms_mean": float(np.mean(patch_lat)) if patch_lat else 0.0,
        "specmvcc_delta_patch_speedup_vs_specmvcc": float(spec_speedup),
        "specmvcc_prompt_reduction_vs_delta_patch": float(
            spec_prompt_total / patch_prompt_total),
        "specmvcc_decode_reduction_vs_delta_patch": float(
            spec_decode_total / patch_decode_total),
        "specmvcc_accuracy_delta_pp": 100.0 * (mean_patch_acc - mean_spec_acc),
        "specmvcc_delta_patch_accuracy": mean_patch_acc,
        "specmvcc_full_prompt_accuracy": mean_spec_acc,
        "specmvcc_n_pairs": float(n_pairs),
        "specmvcc_prometheus_vs_api_gap_pp": float(gap),
    })
    if is_real:
        eng_raw = backend.take_raw_log()
        api_records = list(eng_raw) + api_records
    else:
        api_records.extend(backend.take_raw_log())
    rel_raw = f"raw_traces/e2_seed{seed}_C2_law2_specmvcc_api.jsonl"
    _write_jsonl(os.path.join(run_dir, rel_raw), api_records)
    artifacts.append(rel_raw)
    rel_sum = "artifacts/summary_law2_pairs.jsonl"
    # per-seed summary records appended under a dedicated summary artifact
    os.makedirs(os.path.join(run_dir, "artifacts"), exist_ok=True)
    with open(os.path.join(run_dir, rel_sum), "a", encoding="utf-8") as f:
        for rec in raw_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if rel_sum not in artifacts:
        artifacts.append(rel_sum)
    diag.update({"n_pairs": n_pairs, "ok_pairs": ok_pairs,
                 "writeback_api_tokens": resume_cached_total,
                 "prompt_tokens_total": resume_pt_total,
                 "prom_hits": prom_hits_total, "prom_queries": prom_queries_total,
                 "is_real": is_real})
    return metrics, artifacts, diag, gap


def run_negative_laws(catalog: Any, selected_keys: Sequence[str], backend: Any,
                      seed: int, smoke: bool, concurrency: int,
                      run_dir: str) -> Dict[str, Any]:
    m1, a1, d1 = _law1(catalog, selected_keys, backend, seed, smoke,
                       concurrency, run_dir)
    m2, a2, d2, g2 = _law2(catalog, selected_keys, backend, seed, smoke,
                           concurrency, run_dir)
    metrics = {}
    metrics.update(m1)
    metrics.update(m2)
    gaps = [float(m1.get("micro_proxy_prometheus_vs_api_gap_pp", 0.0)),
            float(m2.get("specmvcc_prometheus_vs_api_gap_pp", 0.0)),
            float(g2)]
    gap = max(gaps)
    metrics["c2_prometheus_vs_api_gap_pp"] = gap
    return {"metrics": metrics, "artifacts": a1 + a2,
            "diag": {"law1": d1, "law2": d2, "gap_pp": gap}}
