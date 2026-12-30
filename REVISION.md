# Response validation and measurement notes

## Measured and revised implementations

The four files matching `evidence/r[56]_e[12].zip` retain the original bytes. Their GPU results predate this change. The earlier public release is pinned in the README. Both releases derive from the R6 measurement code with the portability changes in REPRODUCE.md. The R5 source is unavailable.

The original parser merged first-pass row maps before checking batch membership. A controlled response with one extra ID overwrote a valid label from a different request and persisted on a subsequent cache hit. Final ID coverage alone cannot detect this. The archived responses lack per-batch ID sets, so their incidence cannot be recovered. An incomplete read and a wrong-batch assignment are separate failure modes.

The revised code validates each request independently. It rejects unrequested IDs and ambiguous labels, including duplicate JSON keys and collisions after ID normalization. Retries may supply only the missing rows in their own request. Before publication, the engine checks full coverage. A failed patch can trigger a fresh full pass on the captured rows. A terminal failure yields `tags["status"] == "incomplete"` and an empty output, with no partial aggregate or row entry published. An invalid response list length raises an exception. Each cache belongs to one model and inference policy. The operator key also separates database and batch size.

R6 workload runs now save per-attempt ID receipts and completion status under `batch_audit/`, separate from the measured request logs. The matched single-row oracle uses a separate driver. The regression suite uses SQLite and scripted or simulated responses. It cannot establish the throughput or quality of a new GPU run.

## Revised GPU measurements

[Table 5](evidence/reported.txt) compares R6 (`4dad483a`) with the revised GPU build (`3c3770db`). Seeds 42, 43 and 44 were rerun on the same RTX 5070 Ti with Qwen2.5-7B-Instruct-AWQ, 110,592 KV tokens, APC and six workers. The two builds were run separately. Their timing differences do not isolate parser overhead. In the public package we replaced the omitted third-party gate with an independently implemented suite and integrated the high-pressure driver into the launcher. These changes affect the source hash. The replay archive identifies the build that actually ran.

- Experiment 1 repeats all six methods and the fresh single-row probe. LC-IVM at four rows per request passed 492 snapshot checks and suppressed 184 late row writes across 36 races. The throughput gain over Uncached-PB was 2.966×.
- The high-pressure 2A run retains LC-IVM at both batch sizes, Query-MVCC, Uncached-PB, Mono-APC, Template-Full, Template-Col and the fresh single-row probe. The retained methods follow the original order. The replay excludes the other three 2A controls, the low-pressure workload, 2B and 2C.
- The two runs measured 9,416 and 29,103 requests, including 1,737 independent single-row probes. Each server also logged 456 successful calls outside measurement. The measurement windows exclude the startup attempts. Neither completed run reported a request error.

## Coverage and accuracy

On the high-pressure workload all five protected four-row configurations returned all 1,080 reads. In single-row mode, the replay withheld 22 reads (527 of 25,923 row visits), scoring 92.82% on all visits and 94.75% on returned rows. Mono-APC withheld 11 reads (264 visits) and scored 88.55% and 89.47%, respectively. Missing labels count as errors in the all-visit measure. Both methods withheld only MultiNLI rows.

The revised single-row probe scored 1,164 of 1,164 rows in Experiment 1 and 524 of 571 under high pressure. All 1,688 scored labels and flags matched fresh inference. Two withheld reads in seed 44 account for the 47 missing rows. The earlier R6 count of 2,310 scored decisions also includes the low-pressure workload.

LC-IVM at four rows per request leads Mono-APC by 4.27 percentage points on all visits. To restrict the comparison to common rows, let L and B be the correct counts, N the number of visits and m the number withheld by Mono-APC. LC-IVM could have had at most m correct answers on those withheld visits. Thus its advantage on the remaining visits is at least (L − B − m)/(N − m). The bounds average 3.29 percentage points across seeds. This is a counting bound. It does not quantify sampling uncertainty.

## Inspect the replay

The [archive](evidence/recheck.zip) contains the numeric metrics and relative-time request records for each workload plus method-level ID receipts. Within one read, a consistent alias replaces each identifier across batches and retries. Aliases do not link rows across reads. We omit original row IDs, corpus text, model responses, salts and server logs. The [per-seed CSV](evidence/recheck_by_seed.csv) contains all 39 measured method/seed combinations. The [task sizes](evidence/recheck_sizes.json) are independently reconstructible using the schedule generator.

Run `python3 verify.py` to check the archived digests, per-task request counts, ID set relations, retry ownership, peak concurrency, speedups, coverage and shared-row lower bound. Among 36,782 measured requests with receipts, the checker finds 620 extra and 28 duplicate or ambiguous numeric ID occurrences. It verifies that no such ID entered an accepted set. Summary fields are excluded. Receipt checks cannot recover omitted model text or reconstruct missing R6 responses. Ground-truth accuracy uses the archived scores and row counts.

## Schedule accounting for original R6

- In Experiment 1, each seed has 164 reads and 74 logical edits. Eight same-key replacements each commit a delete and an insert separately. CPU reconstruction counted 82 SQLite write commits after setup. The legacy metric `e1_r6_writer_commits` counts 22 write-group end markers and 12 race-update end markers. The revised driver calls this `e1_r6_writer_end_markers` and separately reports scheduled write commits. A probe spanning a marker may include a deliberate wait. The timestamps span both databases.
- A repeat now uses the pair (database, row ID). This is a visit statistic, not a validity or incarnation check. The original numeric-ID statistic remains in the archives. Cached decisions were held in per-database engines. The high-pressure distinct count is 2,270.33 on average, with 73.73% repeated visits. Figure 5b uses 79.96%, 44.88% and 16.62% from the three overlap schedules.
- The server logs counted 95,600 successful inference POSTs. The two servers each recorded 657 before measurement, leaving 94,286 measured requests. The included counts preserve the endpoint totals. Only the measured request traces are distributed. Section 8 pools requests over three seeds within each workload and compares the four-row configurations.
- The offline script checks supplied counts against the measured archives and figure data. To independently reconstruct all 36 schedules from prepared databases, run `python3 -m tools.check_schedules`. To replay 3,624 reads and 72 scheduled races on a simulated backend, run `python3 -m tools.test_schedules`. The bundled CPU summary describes one replay. Request totals can vary with interleaving.
