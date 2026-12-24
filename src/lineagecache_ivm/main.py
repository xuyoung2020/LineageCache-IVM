"""CLI entry point for LineageCache-IVM Round-2 E1/E2/E3 experiments."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
import traceback
from typing import Any, Dict, List, Optional

from .backend import make_backend
from .catalog import discover
from .embedding import Embedder
from .experiments_r4 import (run_exp1 as run_exp1_r4,
                             run_exp2 as run_exp2_r4)
from .experiments_r6 import (run_exp1 as run_exp1_r6,
                             run_exp2 as run_exp2_r6)
from .preflight import PreflightError, _repo_root, run_preflight
from .telemetry import now_iso, src_tree_sha256, write_json

R6_E1_ID = "exp1_correctness_1n_wal_concurrency"
R6_E2_ID = "exp2_repaired_main_fair_rowcache_and_2x2_frontier"
OLD_E1_ID = "exp1_prefixbatch_ivm_end_to_end_and_cross_model"
OLD_E2_ID = "exp2_mechanisms_ablations_and_systems_laws"


def parse_seeds(raw: str) -> List[int]:
    s = str(raw).strip()
    if s == "1":
        return [42]
    if s == "3":
        return [42, 43, 44]
    if s == "5":
        return [42, 43, 44, 45, 46]
    vals = [int(x.strip()) for x in s.split(",") if x.strip()]
    if not vals:
        raise ValueError("seed list must be non-empty")
    if len(set(vals)) != len(vals):
        raise ValueError(f"duplicate seeds not allowed: {vals}")
    if any(v <= 0 for v in vals):
        raise ValueError(f"seeds must be positive integers: {vals}")
    return vals


def _canonical_experiment(name: str) -> str:
    low = str(name).strip().lower()
    if low in (OLD_E1_ID,):
        return OLD_E1_ID
    if low in (OLD_E2_ID,):
        return OLD_E2_ID
    if low in ("exp1", "e1", R6_E1_ID) or low.startswith("exp1_correctness"):
        return R6_E1_ID
    if low in ("exp2", "e2", R6_E2_ID) or low.startswith("exp2_repaired"):
        return R6_E2_ID
    if low == OLD_E1_ID or low.startswith("exp1_prefixbatch"):
        return OLD_E1_ID
    if low == OLD_E2_ID or low.startswith("exp2_mechanisms"):
        return OLD_E2_ID
    raise ValueError(f"unknown experiment {name}")


def _update_global_metric(result: Dict[str, Any], key: str, value: Any) -> None:
    # Top-level global metadata only; never replicate pooled/global values
    # into per-seed rows (Round-2 metric separation protocol).
    result["metrics"][key] = value


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--seeds", default="1")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--execution", default="cpu")
    p.add_argument("--target", default="cpu")
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)

    try:
        exp = _canonical_experiment(a.experiment)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    try:
        seeds = parse_seeds(a.seeds)
    except Exception as exc:
        print(f"ERROR: invalid seeds {a.seeds!r}: {exc}", file=sys.stderr)
        return 2
    smoke = bool(a.smoke or (seeds == [42] and a.execution != "gpu"))
    execution = "gpu" if a.execution == "gpu" else "cpu"
    model_variant = "7b"
    run_dir = os.path.abspath(a.run_dir)
    os.makedirs(run_dir, exist_ok=True)
    backend = None

    def _on_signal(signum: int, _frame: Any) -> None:
        if backend is not None:
            try:
                backend.stop()
            except Exception:
                pass
        raise SystemExit(128 + int(signum))

    prev_term = signal.signal(signal.SIGTERM, _on_signal)
    prev_int = signal.signal(signal.SIGINT, _on_signal)
    result: Optional[Dict[str, Any]] = None
    try:
        catalog = discover(allow_fallback=(execution != "gpu"))
        embedder = Embedder(real=(execution == "gpu"))
        backend = make_backend(execution, run_dir,
                               concurrency=max(1, int(a.concurrency)),
                               model_variant=model_variant)
        server = getattr(backend, "server", None)
        kv_tokens = int(getattr(server, "kv_cache_tokens_total", 0)) \
            if server is not None else 0
        peak_vram = float(getattr(server, "peak_vram_gb", 0.0)) \
            if server is not None else 0.0
        baseline_ok = os.environ.get("LC_BASELINE_ISOLATION_PASSED", "0") == "1"
        identical_ok = os.environ.get("LC_IDENTICAL_INPUTS_VERIFIED", "0") == "1"
        pre_res = run_preflight(
            catalog, backend, embedder, run_dir, execution=execution,
            smoke=smoke, kv_cache_tokens_total=kv_tokens,
            peak_vram_gb=peak_vram, oom_events=0,
            baseline_isolation_passed=baseline_ok,
            identical_inputs_verified=identical_ok,
            model_variant=model_variant)
        tree_hash = src_tree_sha256(_repo_root())
        if tree_hash != pre_res.pre.get("src_tree_sha256"):
            raise RuntimeError("source tree changed between preflight and run")
        tx = time.time()
        if exp == R6_E1_ID:
            result = run_exp1_r6(pre_res, backend, embedder, run_dir, seeds,
                                 execution, smoke, max(1, int(a.concurrency)),
                                 tree_hash)
        elif exp == R6_E2_ID:
            result = run_exp2_r6(pre_res, backend, embedder, run_dir, seeds,
                                 execution, smoke, max(1, int(a.concurrency)),
                                 tree_hash)
        elif exp == OLD_E1_ID:
            result = run_exp1_r4(pre_res, backend, embedder, run_dir, seeds,
                                 execution, smoke, max(1, int(a.concurrency)),
                                 tree_hash)
        else:
            result = run_exp2_r4(pre_res, backend, embedder, run_dir, seeds,
                                 execution, smoke, max(1, int(a.concurrency)),
                                 tree_hash)
        result.setdefault("notes", "")
        result["notes"] += f" experiment_elapsed_s={round(time.time()-tx,1)}"
        server = getattr(backend, "server", None)
        if server is not None:
            new_peak = max(float(result["metrics"].get("peak_vram_gb", 0.0)),
                           float(getattr(server, "peak_vram_gb", 0.0)))
            result["metrics"]["peak_vram_gb"] = new_peak
            new_kv = int(getattr(server, "kv_cache_tokens_total", 0))
            if new_kv > 0:
                result["metrics"]["kv_cache_tokens_total"] = float(new_kv)
        errs = int(getattr(backend, "request_errors", 0))
        _update_global_metric(result, "llm_request_errors", float(errs))
    except PreflightError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if backend is not None:
            try:
                backend.stop()
            except Exception:
                pass
        return 3
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        if backend is not None:
            try:
                backend.stop()
            except Exception:
                pass
        return 4
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)

    stopped = False
    try:
        stopped = bool(backend.stop()) if backend is not None else True
    except Exception as exc:
        print(f"ERROR: stopping vLLM failed: {exc}", file=sys.stderr)
        stopped = False
    assert result is not None
    result["vllm_stopped"] = stopped
    result["metrics"]["vllm_stopped"] = stopped
    if not stopped:
        print("ERROR: vLLM server did not stop cleanly", file=sys.stderr)
    out_path = os.path.join(run_dir, "metrics.json")
    write_json(out_path, result)
    print(f"[main] wrote {out_path} primary="
          f"{result['metrics'].get(result['metric_name'])} "
          f"success_pass={result['metrics'].get('success_pass')} "
          f"vllm_stopped={stopped}", file=sys.stderr)
    if not stopped:
        return 5
    errs = int(result["metrics"].get("llm_request_errors", 0))
    if errs > 0:
        print(f"ERROR: {errs} LLM request errors", file=sys.stderr)
        return 6
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
