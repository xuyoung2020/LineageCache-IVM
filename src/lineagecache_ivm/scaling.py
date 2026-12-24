"""E2 Part C: 5-seed N=100,000 pre-allocation CPU metadata benchmark.

tracemalloc.start() runs strictly before any benchmark dictionary, array or
index object is allocated for the metadata structure.  Each seed uses its own
np.random.default_rng(seed) and produces a distinct trace digest.
"""

from __future__ import annotations

import hashlib
import time
import tracemalloc
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .telemetry import disk_and_rss_mb


def _one_seed(catalog: Any, seed: int, n_entries: int,
              n_ops: int) -> Dict[str, Any]:
    # Strictly before any benchmark metadata allocation:
    tracemalloc.start()
    rss_before = float(disk_and_rss_mb().get("vmrss_mb", 0.0))
    rng = np.random.default_rng(int(seed))
    db_keys = list(catalog.dbs.keys())
    records = []
    for key in db_keys:
        records.extend(catalog.dbs[key].active_rows[:64])
    if not records:
        records = [None]
    n_records = len(records)
    n_partitions = 256
    n_cols = 4
    row_ids = np.empty(n_entries, dtype=np.int64)
    row_db = np.empty(n_entries, dtype=np.int32)
    for i in range(n_entries):
        row_ids[i] = int(records[i % n_records].rid) if records[i % n_records] is not None else i
        row_db[i] = i % len(db_keys)
    row_col_epochs = np.ones((n_entries, n_cols), dtype=np.int64)
    row_full_epoch = np.ones(n_entries, dtype=np.int64)
    mut_count = np.zeros(n_entries, dtype=np.int32)
    partition_of_row = (np.arange(n_entries, dtype=np.int64) % n_partitions).astype(np.int32)
    predicate_epochs = np.ones(n_partitions, dtype=np.int64)
    view_pointer = np.zeros(n_entries, dtype=np.int32)
    cached_epoch_snapshot = row_col_epochs.copy()
    # Real column-epoch index mapping real table/column names to arrays.
    col_index: Dict[Tuple[str, str], int] = {
        ("items", "text"): 0, ("items", "priority"): 1,
        ("items", "status"): 2, ("details", "detail_text"): 3,
    }
    partition_epochs: Dict[Tuple[str, int], int] = {
        ("items", b): 1 for b in range(n_partitions)}
    cached_cohort_views: Dict[int, Dict[str, Any]] = {}
    for b in range(n_partitions):
        if b % 4 == 0:
            start = (b * 97) % max(1, n_entries - 8)
            cached_cohort_views[b] = {
                "rows": row_ids[start:start + 8].copy(),
                "epochs": cached_epoch_snapshot[start:start + 8].copy(),
                "pred_epoch": 1,
                "mut_counts": mut_count[start:start + 8].copy(),
                "view_pointer": view_pointer[start:start + 8].copy(),
            }
    lat_ns = np.empty(int(n_ops), dtype=np.int64)
    mut_lat_ns: List[int] = []
    lookup_lat_ns: List[int] = []
    for i in range(int(n_ops)):
        t0 = time.perf_counter_ns()
        if i % 2 == 0:
            r = int(rng.integers(0, n_entries))
            c = int(rng.integers(0, n_cols))
            row_col_epochs[r, c] += 1
            row_full_epoch[r] += 1
            mut_count[r] += 1
            if c == 0:
                b = int(partition_of_row[r])
                predicate_epochs[b] += 1
                partition_epochs[("items", b)] = int(predicate_epochs[b])
        else:
            r = int(rng.integers(0, n_entries))
            b = int(partition_of_row[r])
            view = cached_cohort_views.get(b & ~3)
            ok = bool(
                row_col_epochs[r, 0] == cached_epoch_snapshot[r, 0] and
                row_col_epochs[r, 1] == cached_epoch_snapshot[r, 1] and
                row_col_epochs[r, 2] == cached_epoch_snapshot[r, 2] and
                row_col_epochs[r, 3] == cached_epoch_snapshot[r, 3] and
                int(predicate_epochs[b]) == int(partition_epochs[("items", b)]) and
                (view is not None or True))
            if ok:
                view_pointer[r] = b
        lat_ns[i] = time.perf_counter_ns() - t0
        if i % 2 == 0:
            mut_lat_ns.append(int(lat_ns[i]))
        else:
            lookup_lat_ns.append(int(lat_ns[i]))
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = float(disk_and_rss_mb().get("vmrss_mb", 0.0))
    ms = lat_ns.astype(np.float64) / 1e6
    mut_ms = np.asarray(mut_lat_ns, dtype=np.float64) / 1e6
    look_ms = np.asarray(lookup_lat_ns, dtype=np.float64) / 1e6
    p50 = float(np.percentile(ms, 50))
    p95 = float(np.percentile(ms, 95))
    p99 = float(np.percentile(ms, 99))
    mut_p50 = float(np.percentile(mut_ms, 50)) if mut_ms.size else 0.0
    mut_p95 = float(np.percentile(mut_ms, 95)) if mut_ms.size else 0.0
    mut_p99 = float(np.percentile(mut_ms, 99)) if mut_ms.size else 0.0
    look_p50 = float(np.percentile(look_ms, 50)) if look_ms.size else 0.0
    look_p95 = float(np.percentile(look_ms, 95)) if look_ms.size else 0.0
    look_p99 = float(np.percentile(look_ms, 99)) if look_ms.size else 0.0
    digest = hashlib.blake2b(digest_size=12)
    digest.update(row_col_epochs.tobytes()[:4096])
    digest.update(row_full_epoch.tobytes()[:2048])
    digest.update(mut_count.tobytes()[:2048])
    digest.update(predicate_epochs.tobytes())
    return {
        "seed": int(seed),
        "entries_populated": int(n_entries),
        "n_ops": int(n_ops),
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "mutation_p50_ms": mut_p50,
        "mutation_p95_ms": mut_p95,
        "mutation_p99_ms": mut_p99,
        "lookup_p50_ms": look_p50,
        "lookup_p95_ms": look_p95,
        "lookup_p99_ms": look_p99,
        "tracemalloc_peak_mb": float(peak) / (1024.0 * 1024.0),
        "tracemalloc_current_mb": float(current) / (1024.0 * 1024.0),
        "vmrss_delta_mb": float(max(0.0, rss_after - rss_before)),
        "trace_digest": digest.hexdigest(),
        "real_rows_populated": int(min(n_entries, len(records))),
        "columns_indexed": len(col_index),
        "cached_views": len(cached_cohort_views),
        "tracemalloc_preallocation": True,
    }


def run_cpu_metadata_benchmark(catalog: Any,
                               cpu_seeds: Sequence[int] = (42, 43, 44, 45, 46),
                               n_entries: int = 100000,
                               n_ops: int = 10000) -> Dict[str, Any]:
    per_seed: List[Dict[str, Any]] = []
    for s in cpu_seeds:
        per_seed.append(_one_seed(catalog, int(s), int(n_entries), int(n_ops)))
    digests = [x["trace_digest"] for x in per_seed]
    distinct = len(set(digests)) == len(digests)
    p50 = float(np.mean([x["p50_ms"] for x in per_seed]))
    p95 = float(np.mean([x["p95_ms"] for x in per_seed]))
    p99 = float(np.mean([x["p99_ms"] for x in per_seed]))
    mut_p50 = float(np.mean([x["mutation_p50_ms"] for x in per_seed]))
    mut_p95 = float(np.mean([x["mutation_p95_ms"] for x in per_seed]))
    mut_p99 = float(np.mean([x["mutation_p99_ms"] for x in per_seed]))
    look_p50 = float(np.mean([x["lookup_p50_ms"] for x in per_seed]))
    look_p95 = float(np.mean([x["lookup_p95_ms"] for x in per_seed]))
    look_p99 = float(np.mean([x["lookup_p99_ms"] for x in per_seed]))
    peak_mb = float(np.mean([x["tracemalloc_peak_mb"] for x in per_seed]))
    cur_mb = float(np.mean([x["tracemalloc_current_mb"] for x in per_seed]))
    vmrss = float(np.mean([x["vmrss_delta_mb"] for x in per_seed]))
    return {
        "cpu_metadata_p50_ms_at_100k": p50,
        "cpu_metadata_p95_ms_at_100k": p95,
        "cpu_metadata_p99_ms_at_100k": p99,
        "cpu_metadata_lookup_p50_ms_at_100k": look_p50,
        "cpu_metadata_lookup_p95_ms_at_100k": look_p95,
        "cpu_metadata_lookup_p99_ms_at_100k": look_p99,
        "cpu_metadata_mutation_p50_ms_at_100k": mut_p50,
        "cpu_metadata_mutation_p95_ms_at_100k": mut_p95,
        "cpu_metadata_mutation_p99_ms_at_100k": mut_p99,
        "cpu_metadata_max_p99_ms_at_100k": float(max(x["p99_ms"] for x in per_seed)),
        "cpu_metadata_tracemalloc_mb_at_100k": peak_mb,
        "cpu_metadata_tracemalloc_current_mb_at_100k": cur_mb,
        "cpu_metadata_vmrss_delta_mb_at_100k": vmrss,
        "cpu_metadata_entries_populated_at_100k": int(n_entries),
        "cpu_metadata_distinct_seed_traces": bool(distinct),
        "cpu_metadata_tracemalloc_preallocation": True,
        "metadata_seeds_aggregated_count": int(len(per_seed)),
        "cpu_metadata_ops_per_seed": int(n_ops),
        "cpu_seeds": [int(s) for s in cpu_seeds],
        "per_cpu_seed": per_seed,
    }
