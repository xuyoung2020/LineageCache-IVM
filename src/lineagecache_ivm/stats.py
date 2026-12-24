"""Dependency-free pooled statistics and strict seed-mean parity.

All headline p-values and CIs are computed over exact pooled paired task
vectors across seeds.  Per-seed p-values are never averaged.  The strict
parity check asserts that every numeric key in the aggregate metrics dict
equals the arithmetic mean of the corresponding per-seed values to 1e-6.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


def mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if len(values) else 0.0


def std(values: Sequence[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(list(values), dtype=np.float64), 95))


def ratio_of_sums(base: Sequence[float], method: Sequence[float]) -> float:
    sb = float(np.sum(np.asarray(list(base), dtype=np.float64)))
    sm = float(np.sum(np.asarray(list(method), dtype=np.float64)))
    return safe_div(sb, sm, 0.0)


def safe_div(a: float, b: float, default: float = 0.0) -> float:
    try:
        if b == 0 or not math.isfinite(float(b)):
            return default
        v = float(a) / float(b)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def paired_wilcoxon(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    """Two-sided paired Wilcoxon signed-rank (tie-corrected normal approx)."""
    if len(x) != len(y):
        raise ValueError("paired samples differ in length")
    diffs = [float(a) - float(b) for a, b in zip(x, y)]
    diffs = [d for d in diffs if abs(d) > 1e-12]
    n = len(diffs)
    if n == 0:
        return {"n": 0, "stat": 0.0, "p_value": 1.0, "median_diff": 0.0,
                "method": "normal_approx_tie_corrected_pooled"}
    order = sorted(range(n), key=lambda i: abs(diffs[i]))
    ranks = [0.0] * n
    tie_groups: List[int] = []
    i = 0
    while i < n:
        j = i
        while (j + 1 < n and
               abs(abs(diffs[order[j + 1]]) - abs(diffs[order[i]])) < 1e-12):
            j += 1
        avg = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        tie_groups.append(j - i + 1)
        i = j + 1
    w_plus = sum(r for r, d in zip(ranks, diffs) if d > 0)
    w_minus = sum(r for r, d in zip(ranks, diffs) if d < 0)
    stat = min(w_plus, w_minus)
    mu = n * (n + 1) / 4.0
    tie_term = sum(t ** 3 - t for t in tie_groups)
    var = (n * (n + 1) * (2 * n + 1) - tie_term) / 24.0
    if var <= 0:
        p = 1.0
    else:
        z = (w_plus - mu) / math.sqrt(var)
        z = abs(z) - 0.5 / math.sqrt(var)
        p = 2.0 * _norm_sf(max(0.0, z))
    p = min(1.0, max(1e-300, p))
    return {
        "n": n, "stat": float(stat), "w_plus": float(w_plus),
        "p_value": float(p), "median_diff": float(np.median(diffs)),
        "method": "normal_approx_tie_corrected_pooled",
    }


def paired_bootstrap_ratio_ci(base: Sequence[float], method: Sequence[float],
                              n_resamples: int = 10000, seed: int = 20261210,
                              alpha: float = 0.05) -> Dict[str, Any]:
    """Pooled paired task bootstrap CI for ``sum(base)/sum(method)``."""
    b = np.asarray(list(base), dtype=np.float64)
    m = np.asarray(list(method), dtype=np.float64)
    if b.size == 0 or b.size != m.size:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0,
                "ratio_of_sums": 0.0, "n_resamples": int(n_resamples)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, b.size, size=(int(n_resamples), b.size))
    ratios = b[idx].sum(axis=1) / np.maximum(1e-9, m[idx].sum(axis=1))
    return {
        "mean": float(ratios.mean()),
        "ci_lo": float(np.quantile(ratios, alpha / 2.0)),
        "ci_hi": float(np.quantile(ratios, 1.0 - alpha / 2.0)),
        "n": int(b.size),
        "ratio_of_sums": float(b.sum() / max(1e-9, m.sum())),
        "n_resamples": int(n_resamples),
        "method": "pooled_paired_task_bootstrap",
    }


def pooled_compare(tasks_base: Sequence[Sequence[float]],
                   tasks_method: Sequence[Sequence[float]],
                   n_resamples: int = 10000) -> Dict[str, Any]:
    base: List[float] = []
    meth: List[float] = []
    for b, m in zip(tasks_base, tasks_method):
        if len(b) != len(m):
            raise ValueError("per-seed paired vectors differ")
        base.extend(float(v) for v in b)
        meth.extend(float(v) for v in m)
    wil = paired_wilcoxon(base, meth)
    boot = paired_bca_ratio_ci(base, meth, n_resamples=n_resamples)
    speedups = [b / max(1e-9, m) for b, m in zip(base, meth)]
    return {
        "pooled_n": len(base),
        "wilcoxon_p_value": wil["p_value"],
        "wilcoxon_stat": wil["stat"],
        "wilcoxon_median_diff": wil["median_diff"],
        "bootstrap_ci_lo": boot["ci_lo"],
        "bootstrap_ci_hi": boot["ci_hi"],
        "bootstrap_percentile_ci_lo": boot.get("percentile_ci_lo", boot["ci_lo"]),
        "bootstrap_percentile_ci_hi": boot.get("percentile_ci_hi", boot["ci_hi"]),
        "bootstrap_mean": boot["mean"],
        "ratio_of_sums": boot["ratio_of_sums"],
        "task_speedup_mean": float(np.mean(speedups)) if speedups else 0.0,
        "task_speedup_std": std(speedups),
        "n_resamples": int(n_resamples),
        "ci_method": "paired_task_bca_bootstrap",
    }


def assert_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite float at {path}: {obj!r}")
    elif isinstance(obj, (int, str, bool)) or obj is None:
        return
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_finite(v, f"{path}[{i}]")
    elif isinstance(obj, np.ndarray):
        if not np.all(np.isfinite(obj)):
            raise ValueError(f"non-finite ndarray at {path}")
    elif isinstance(obj, (np.floating, np.integer)):
        assert_finite(float(obj), path)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def assert_seed_parity(metrics: Dict[str, Any],
                       seed_rows: Sequence[Dict[str, Any]]) -> None:
    """Strict parity for EVERY numeric key in metrics (no exceptions)."""
    if not seed_rows:
        raise AssertionError("no seed rows")
    numeric_metric_keys = {k for k, v in metrics.items() if _is_num(v)}
    seed_key_sets = []
    for row in seed_rows:
        sm = row.get("metrics", {})
        seed_key_sets.append({k for k, v in sm.items() if _is_num(v)})
        for k in numeric_metric_keys:
            if k not in sm:
                raise AssertionError(
                    f"aggregate numeric key {k} missing from seed "
                    f"{row.get('seed')}")
    for k in sorted(numeric_metric_keys):
        vals = [float(r["metrics"][k]) for r in seed_rows]
        if abs(float(np.mean(vals)) - float(metrics[k])) > 1e-6:
            raise AssertionError(
                f"seed-mean parity failed for {k}: aggregate={metrics[k]!r} "
                f"mean={float(np.mean(vals))!r}")
    # Any extra per-seed numeric key must also be represented in aggregate.
    common_seed_keys = set.intersection(*seed_key_sets) if seed_key_sets else set()
    extra = common_seed_keys - numeric_metric_keys
    if extra:
        raise AssertionError(f"per-seed numeric keys missing from aggregate: {sorted(extra)}")


def dispersion(values: Sequence[float]) -> Dict[str, float]:
    vals = [float(v) for v in values]
    if not vals:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
    }


def paired_bca_ratio_ci(base: Sequence[float], method: Sequence[float],
                        n_resamples: int = 10000, seed: int = 20261215,
                        alpha: float = 0.05, chunk: int = 1000
                        ) -> Dict[str, Any]:
    """Pooled paired-task BCa 95% CI for sum(base)/sum(method)."""
    b = np.asarray(list(base), dtype=np.float64)
    m = np.asarray(list(method), dtype=np.float64)
    if b.size == 0 or b.size != m.size:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0,
                "ratio_of_sums": 0.0, "n_resamples": int(n_resamples),
                "method": "pooled_paired_task_bca_bootstrap"}
    n = int(b.size)
    sb = float(b.sum())
    sm = float(m.sum())
    theta = sb / max(1e-12, sm)
    rng = np.random.default_rng(seed)
    ratios = np.empty(int(n_resamples), dtype=np.float64)
    pos = 0
    while pos < int(n_resamples):
        k = min(int(chunk), int(n_resamples) - pos)
        idx = rng.integers(0, n, size=(k, n))
        ratios[pos:pos + k] = (b[idx].sum(axis=1) /
                               np.maximum(1e-12, m[idx].sum(axis=1)))
        pos += k
    nd = NormalDist()
    frac = float(np.mean(ratios < theta))
    frac = min(max(frac, 1.0 / (2.0 * max(1, n_resamples))),
               1.0 - 1.0 / (2.0 * max(1, n_resamples)))
    z0 = nd.inv_cdf(frac)
    # Jackknife acceleration for the ratio-of-sums statistic.
    if n > 1:
        jk = (sb - b) / np.maximum(1e-12, sm - m)
        jmean = float(jk.mean())
        num = float(np.sum((jmean - jk) ** 3))
        den = 6.0 * (float(np.sum((jmean - jk) ** 2)) ** 1.5)
        accel = num / den if den > 0 else 0.0
    else:
        accel = 0.0
    za = nd.inv_cdf(alpha / 2.0)
    zb = nd.inv_cdf(1.0 - alpha / 2.0)
    def _adjust(z: float) -> float:
        denom = 1.0 - accel * (z0 + z)
        if abs(denom) < 1e-9:
            return alpha / 2.0
        val = z0 + (z0 + z) / denom
        return nd.cdf(val)
    q_lo = min(max(_adjust(za), 0.0), 1.0)
    q_hi = min(max(_adjust(zb), 0.0), 1.0)
    if q_hi <= q_lo:
        q_lo, q_hi = alpha / 2.0, 1.0 - alpha / 2.0
    return {
        "mean": float(ratios.mean()),
        "ci_lo": float(np.quantile(ratios, q_lo)),
        "ci_hi": float(np.quantile(ratios, q_hi)),
        "percentile_ci_lo": float(np.quantile(ratios, alpha / 2.0)),
        "percentile_ci_hi": float(np.quantile(ratios, 1.0 - alpha / 2.0)),
        "n": n,
        "ratio_of_sums": float(theta),
        "n_resamples": int(n_resamples),
        "z0": float(z0),
        "acceleration": float(accel),
        "method": "pooled_paired_task_bca_bootstrap",
    }
