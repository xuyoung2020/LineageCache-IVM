# LineageCache-IVM

**Supplemental material for “LineageCache-IVM: Incremental Maintenance of Semantic Query Results over Changing Relational Data”.**

This repository provides the implementation, input reconstruction tools, numerical results, request records, and figure scripts for the paper. The main system experiments use the R6 implementation. The motivation and additional diagnostics use measurements from an earlier build, R5.

## Verify the reported results offline

Download the repository as a ZIP, extract it, and open a shell in the directory containing this README. Leave the four archives under `evidence/` compressed. Use Python 3.10 or later with ordinary assertions enabled. The verification command needs only the Python standard library, no GPU, model weights, corpus downloads, or network access. Allow about 200 MB of temporary space.

```bash
python3 verify.py
```

The script checks file integrity, reads all 638 trace files, verifies 273 numeric entries in Tables 2–5, checks the R5 rows in Tables 6–7, and compares the numerical figure series to the archived results. It checks the reported latency intervals and tests against stored statistics. It does not recompute the bootstrap from individual latency pairs or run new inference. A successful run ends with `PASS: archived results, reference table values and plotted series agree.`

| Workload | Comparison against LC-IVM at four rows per request | Wall-time speedup |
| --- | --- | ---: |
| R6 concurrent joins | Uncached-PB | 2.956× |
| R6 concurrent joins | Query-MVCC | 2.247× |
| R6 high pressure | Template-Col | 1.547× |
| R6 high pressure | Query-MVCC | 1.858× |
| R6 high pressure | Uncached-PB | 2.974× |
| R6 high pressure | Mono-APC | 4.211× |

Each speedup averages three within-seed wall-time ratios. The Template-Col comparison matches batch size, projected epochs, and peak request concurrency. Mono-APC is our single-prompt control. Its comparison includes prompt layout and concurrency changes. The Template controls implement selected aspects of semantic view maintenance. The measurements do not benchmark the official LOTUS or SemMV engines.

On the high-pressure workload the call count falls from 3,257 to 2,013. Repeats of a prompt digest within one seed and method fall from 1,204 to 131. The pooled accuracy difference against Mono-APC is 3.38 percentage points. The check reconstructs that difference by weighting corpus accuracies by reference row visits within each seed, then averaging the three differences.

## Find the evidence

| Archive | Main use | Recorded requests |
| --- | --- | ---: |
| [r6_e1.zip](evidence/r6_e1.zip) | Concurrent joins, Fig. 2b, Tables 2 and 4 | 9,415 |
| [r6_e2.zip](evidence/r6_e2.zip) | Controlled comparisons, Figs. 3–5, Tables 3–5 | 84,871 |
| [r5_e1.zip](evidence/r5_e1.zip) | Startup, grouping, edits, additional model, Tables 6–7 | 92,637 |
| [r5_e2.zip](evidence/r5_e2.zip) | Fig. 1, update and cohort sensitivity, mechanism studies | 18,481 |

[Archive index](evidence/index.json) lists source identifiers, main-server settings, original metric file digests, record counts, and available fields. Each archive contains a numeric projection of the experiment's aggregate and per-seed metrics in `metrics.json`, plus request metadata in `raw_traces/*.jsonl`. The trace directory name follows the original format. The public export omits salts, converts error strings to presence flags, and expresses completion times in seconds relative to the first record in each file. Request latencies are in milliseconds. The request records contain no prompt or completion text. Some R5 probes have no seed field. No missing seeds were imputed.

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

The released tree derives from the R6 source snapshot, with portability changes documented in the reproduction guide. The exact R5 source snapshot is unavailable in this package. Its measured traces, numeric metrics, verification routines and legacy driver entry points are included. The offline audit reproduces the reported comparisons from the recorded runs. An independent GPU replication remains a separate procedure.
