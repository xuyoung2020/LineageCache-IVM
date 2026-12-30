"""Replay R6 reader schedules on CPU. This is a functional test, never a GPU benchmark."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.lineagecache_ivm import catalog, experiments_r6 as r6
from src.lineagecache_ivm.backend import SimulatedBackend
from src.lineagecache_ivm.embedding import Embedder

DBS = ["real_prose_fever", "real_prose_multitable"]
EDITS = dict(child_insert=8, child_delete=8, fk_migration=8, delete_reinsert=8,
             priority_reorder=8, text_update=4, metadata_update=4)


def run():
    if not __debug__:
        raise RuntimeError("Run without -O")
    with TemporaryDirectory() as td:
        cat = catalog.discover(allow_fallback=False, roots=[td])
        sim = SimulatedBackend(concurrency=6)
        for spec in cat.dbs.values():
            sim.register_rows(spec.label_question, list(spec.dev_rows)
                              + list(spec.active_rows) + list(spec.donor_rows))
        embedder = Embedder(real=False, device="cpu")
        for part, tasks, cohorts, expected, models in (
            ("e1_concurrent", 160, 6, 164, [r6.PREFIXBATCH, r6.R6_LCIVM_B1]),
            ("e2a_W_high", 360, 47, 360, [r6.PREFIXBATCH, r6.PB_B1]),
            ("e2a_W_low", 80, 10, 80, [r6.PREFIXBATCH, r6.PB_B1]),
        ):
            race = part == "e1_concurrent"
            for seed in (42, 43, 44):
                wl = r6.build_r6_workload(cat, DBS, seed=seed, name=part+str(seed),
                      part=part, c=6, M=24, limit=34, n_tasks=tasks, n_cohorts_per_db=cohorts,
                      n_episodes=12 if race else 0, w=0.2,
                      explicit_counts=EDITS if race else None, phantom_probes=race)
                for cfg in models:
                    fn = f"{part}_{cfg.name}_{seed}.jsonl"
                    rr = r6._run_workload_method(wl, cfg, sim, embedder, 0.5, seed, td,
                                                "raw_traces/"+fn, {"seed":seed})
                    counts = Counter()
                    for tid, out in rr.outcomes_by_task.items():
                        assert out.tags["status"] == "complete", out.tags
                        assert not any(r6._output_consistency_check(out,wl.tasks_by_id[tid]).values())
                        assert set(out.output["row_assessments"]) == {
                            str(x["rid"]) for x in wl.snapshot_rows_by_task[tid]}
                        for item in out.tags.get("batch_audit",[]):
                            assert set(item["accepted"]) <= set(item["requested"])
                            counts["requests"] += 1
                            counts["extra"] += len(item["extra"])
                            counts["missing"] += len(item["missing"])
                            counts["duplicate"] += len(item["duplicate"])
                    archive = (Path(td)/"batch_audit"/fn).read_text().splitlines()
                    assert len(archive) == len(rr.outcomes_by_task) == expected
                    assert sum(len(json.loads(r)["attempts"]) for r in archive) == counts["requests"]
                    assert counts["requests"] == len(rr.raw_records)
                    assert not any(e["q2_q3_structural_poison"] for e in rr.episode_logs)
                    if race:
                        assert rr.late_finisher_events == 12 and rr.aborted_episodes == 0
                    print(json.dumps(dict(data_mode="simulated_cpu", workload=part, seed=seed,
                          b=cfg.prefix_batch_size, reads=expected, races=rr.late_finisher_events,
                          status="pass", **counts)), flush=True)


if __name__ == "__main__":
    run()
