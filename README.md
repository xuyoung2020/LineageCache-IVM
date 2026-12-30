# LineageCache-IVM

**Supplemental material for “LineageCache-IVM: Incremental Maintenance of Semantic Query Results over Changing Relational Data”.**

Start with `python3 verify.py` to audit the measurements without a GPU. See the [reproduction guide](REPRODUCE.md) to reconstruct both inputs and run the experiments.

## Versions and scope

The supplement separates three GPU builds. The original experiments use R6, and the motivation and diagnostics use R5. The four original archives remain byte-for-byte unchanged. **Table 5** reports a separate GPU replay with stricter response validation on the same RTX 5070 Ti, model and seeds. It covers all six Experiment 1 methods and seven methods under high pressure in Experiment 2A. The current implementation checks batch ownership and withholds incomplete answers. The public release includes an independent freshness suite that runs entirely on synthetic data.

- [GPU replay, coverage and interpretation](REVISION.md)
- [GPU replay archive](evidence/recheck.zip), [per-seed metrics](evidence/recheck_by_seed.csv), and [offline audit](checks/check_recheck.py)

- [Schedule reconstruction](tools/check_schedules.py) and [checked counts](evidence/schedule_counts.json)
- [Response-ownership tests](tests/test_batch_ownership.py) and [simulated schedule replay](tools/test_schedules.py)
- [Published R6 package before the correction](https://github.com/xuyoung2020/LineageCache-IVM/tree/1fe485b122597bb3619662ecec98510183b0c39f)

## Verify the reported results offline

Download the repository as a ZIP, extract it, and open a shell in the directory containing this README. Leave the four archives under `evidence/` compressed. Use Python 3.10 or later with ordinary assertions enabled. The verification command needs only the Python standard library, no GPU, model weights, corpus downloads, or network access. Allow about 200 MB of temporary space.

```bash
python3 verify.py
```

The check validates the archive digests, 638 original request traces, 273 numerical entries from Tables 2–4 and 6, R5 results in Tables 7–8 and the five plotted figures. It checks the reported latency intervals against stored statistics. It also verifies 45 new request traces and 39 sets of ID receipts, reconstructs Table 5 and checks coverage and common-row accuracy bounds. Bootstrap resampling and model inference are separate from this audit. The final line begins with `PASS:`.

| Workload | Baseline | Original R6 | GPU replay |
| --- | --- | ---: | ---: |
| Concurrent joins | Uncached-PB | 2.956× | 2.966× |
| Concurrent joins | Query-MVCC | 2.247× | 2.256× |
| Concurrent joins | Template-Full | 1.197× | 1.196× |
| High pressure | Template-Col | 1.547× | 1.554× |
| High pressure | Template-Full | 1.555× | 1.558× |
| High pressure | Query-MVCC | 1.858× | 1.859× |
| High pressure | Uncached-PB | 2.974× | 2.983× |
| High pressure | Mono-APC | 4.211× | 4.235× |

Each entry averages three ratios of baseline wall time to LC-IVM wall time at four rows per request. Throughput counts scheduled reads. Template-Col matches the batch size, projected epochs and six workers. For Template-Col and LC-IVM the estimated peaks are 17 in R6 and 17–18 in the replay. Mono-APC is our single-prompt control. That comparison changes both layout and concurrency. We implement the controls in a common harness. The measurements do not benchmark the released LOTUS or SemMV engines.

Both builds reduce calls from 3,257 to 2,013 and within-seed repeated prompt digests from 1,204 to 131. Under high pressure, LC-IVM at four rows per request scores 92.83% on all row visits in both builds. The R6 difference from Mono-APC is 3.38 percentage points. The revised parser also rejects incomplete responses. See [coverage](REVISION.md#coverage-and-accuracy) before comparing accuracy.

## Find the evidence

| Archive | Main use | Recorded requests |
| --- | --- | ---: |
| [r6_e1.zip](evidence/r6_e1.zip) | Concurrent joins, Fig. 2b, Tables 2 and 4 | 9,415 |
| [r6_e2.zip](evidence/r6_e2.zip) | Controlled comparisons, Figs. 3–5, Tables 3, 4 and 6 | 84,871 |
| [r5_e1.zip](evidence/r5_e1.zip) | Startup, grouping, edits, additional model, Tables 7–8 | 92,637 |
| [r5_e2.zip](evidence/r5_e2.zip) | Fig. 1, update and cohort sensitivity, mechanism studies | 18,481 |
| [recheck.zip](evidence/recheck.zip) | Revised GPU replay, Table 5 and Section 6.4 | 38,519 |

The [original archive index](evidence/index.json) lists source identifiers, main-server settings, original metric file digests, record counts, and available fields. Each original archive contains a numeric projection of the experiment's aggregate and per-seed metrics in `metrics.json`, plus request metadata in `raw_traces/*.jsonl`. The trace directory name follows the original format. The public export omits salts, converts error strings to presence flags, and expresses completion times in seconds relative to the first record in each file. Request latencies are in milliseconds. The request records contain no prompt or completion text. Some R5 probes have no seed field. No missing seeds were imputed.

[Reported values](evidence/reported.txt) contains manuscript table excerpts and the numerical targets used in the checks. Source method names map to paper names as follows.

| Log identifier | Paper name |
| --- | --- |
| `lineagecache_ivm_prefixbatch` | LC-IVM, batch size 4 in the main comparisons |
| `uncached_lotus_apc` | Mono-APC |
| `uncached_lotus_prefixbatch` | Uncached-PB |
| `query_level_col_mvcc_bstar` | Query-MVCC |
| `fair_row_cache_b4_col` | Template-Col |
| `fair_row_cache_b4_fullrow` | Template-Full |
| `fair_row_cache_monolithic` | Template-Mono |

To render the five vector figures from the verified data, install ReportLab in a separate environment and run the drawing script. It writes PDFs under `figures/`.

```bash
python3 -m pip install reportlab==4.4.10
python3 figures/draw.py
```

## Reconstruct the inputs and run the system

See [REPRODUCE.md](REPRODUCE.md) for input sources, data preparation, software, model directories, commands and validation limits. The public package uses row-selection metadata and reconstruction scripts in place of original text and model weights.

- [Cache and publication protocol](src/lineagecache_ivm/engine.py)
- [One-to-many SQLite runtime](src/lineagecache_ivm/db1n.py)
- [Query plans and R6 workload drivers](src/lineagecache_ivm/experiments_r6.py)
- [Prompt construction](src/lineagecache_ivm/prompts.py) and [inference backend](src/lineagecache_ivm/backend.py)
- [Statistical routines](src/lineagecache_ivm/stats.py)

The released tree derives from the R6 source snapshot, with portability changes documented in the reproduction guide. The exact R5 source snapshot is unavailable in this package. Its measured traces, numeric metrics, verification routines and legacy driver entry points are included. The [replay driver](tools/high.py) uses the same workload generator, inference engine, measurement functions and sampled oracle as the complete R6 driver.
