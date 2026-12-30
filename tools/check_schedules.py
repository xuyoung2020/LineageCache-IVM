"""Regenerate the schedule counts from prepared databases in a temporary directory."""
import zipfile
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import shutil
import tempfile
import uuid

from src.lineagecache_ivm import catalog, experiments_r6 as r6

DATA = Path(__file__).resolve().parents[1] / "evidence"
SEEDS = (42, 43, 44)
DBS = ["real_prose_fever", "real_prose_multitable"]
E1_OPS = dict(child_insert=8, child_delete=8, fk_migration=8, delete_reinsert=8,
              priority_reorder=8, text_update=4, metadata_update=4)


def workloads():
    # Use the production trace parameters for each workload.
    yield "e1_concurrent", "e1_r6_prefixbatch", dict(
        n_tasks=160, n_cohorts_per_db=6, n_episodes=12,
        explicit_counts=E1_OPS, phantom_probes=True)
    for pressure, alias, cohorts in (("W_high", "wh", 47), ("W_low", "wl", 10)):
        yield "e2a_" + pressure, "e2_r6_" + alias, dict(
            n_tasks=360 if alias == "wh" else 80, n_cohorts_per_db=cohorts)
        yield "e2b_" + pressure, "e2_r6_fact_" + alias + "_fact_ivm_apc", dict(
            n_tasks=180 if alias == "wh" else 80, n_cohorts_per_db=cohorts)
    for pct in (0, 10, 20, 35):
        yield f"e2c_w{pct}", f"e2_r6_w{pct:02d}_prefixbatch", dict(
            n_tasks=96, n_cohorts_per_db=4, w=pct / 100)
    for regime in ("high_overlap", "zipf_tail", "low_overlap"):
        yield "e2c_bd_" + regime, "e2_r6_bd_" + regime, dict(
            n_tasks=120, n_cohorts_per_db=24, w=0.10, regime=regime)


class Counted(r6.RuntimeDB1N):
    totals = Counter()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)  # exclude schema and initial data loading
        self.writer.set_trace_callback(self.trace)

    def trace(self, sql):
        if sql in ("COMMIT", "ROLLBACK", "BEGIN IMMEDIATE"):
            self.totals[sql] += 1


def count(cat, part, key, options, seed, metrics):
    totals = Counted.totals
    totals.clear()
    # 'name' only names the temporary DB directory. The 'part' argument controls the trace.
    workload = r6.build_r6_workload(cat, DBS, seed=seed, name="audit_" + uuid.uuid4().hex,
                                    part=part, c=6, M=24, limit=34, **options)
    waves = sum(p.kind == "wave" and any(p.mutations.values()) for p in workload.phases)
    episodes = sum(p.kind == "episode" for p in workload.phases)
    logical = sum(workload.mutation_counts.values())
    replacements = workload.mutation_counts.get("delete_reinsert", 0)
    assert totals["BEGIN IMMEDIATE"] == totals["COMMIT"] == logical + replacements
    assert totals["ROLLBACK"] == 0
    if part == "e1_concurrent":
        assert metrics["e1_r6_writer_commits"] == waves + episodes
    rows = [(workload.tasks_by_id[tid].db_key, int(r["rid"]))
            for tid in workload.task_order for r in workload.snapshot_rows_by_task[tid]]
    visits = len(rows)
    unique = len({rid for db, rid in rows})
    db_unique = len(set(rows))
    old = Fraction(visits - unique, visits)
    correct = Fraction(visits - db_unique, visits)
    archived = metrics[key + "_row_reuse_rate"]
    assert float(old) == archived, (part, seed, old, archived)
    assert float(correct) == workload.row_reuse_rate
    return dict(seed=seed, reads=len(workload.task_order), scheduled_edits=logical,
                edit_counts=workload.mutation_counts, same_key_replacements=replacements,
                sqlite_write_commits=totals["COMMIT"], sqlite_rollbacks=totals["ROLLBACK"],
                wave_end_markers=waves, episode_W1_markers=episodes,
                writer_end_markers=waves + episodes, visits=visits,
                old_distinct_numeric_ids=unique, distinct_db_and_id=db_unique,
                collisions_across_databases=db_unique-unique,
                old_repeat_rate=archived, old_repeat_rate_exact=str(old),
                db_repeat_rate=float(correct), db_repeat_rate_exact=str(correct))


def means(records):
    result = {}
    for name in ("old_distinct_numeric_ids", "distinct_db_and_id",
                 "old_repeat_rate", "db_repeat_rate"):
        field = name if name.startswith(("distinct", "old_distinct")) else name + "_exact"
        mean = sum(Fraction(r[field]) for r in records) / len(records)
        result[name] = float(mean)
        result[name+"_exact"] = str(mean)
    return result




def run():
    if not __debug__:
        raise RuntimeError("Run without -O")
    reference = json.loads((DATA/"schedule_counts.json").read_text())
    archived = {}
    for exp in [1, 2]:
        with zipfile.ZipFile(DATA/f"r6_e{exp}.zip") as z:
            doc = json.loads(z.read("metrics.json"))
        assert doc["src_tree_sha256"] == reference["source_sha256"]
        archived[exp] = {int(row["seed"]): row["metrics"] for row in doc["seeds"]}
    result = {"workloads": {}}
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for attr in ("BUNDLED_DB2", "BUNDLED_FEVER"):
            source_db = Path(getattr(catalog, attr))
            copy = directory / source_db.name
            shutil.copyfile(source_db, copy)
            setattr(catalog, attr, str(copy))
        empty = directory / "empty"
        empty.mkdir()
        cat = catalog.discover(allow_fallback=False, roots=[str(empty)])
        r6.RuntimeDB1N = Counted
        for part, key, options in workloads():
            exp = 1 if part.startswith("e1") else 2
            records = [count(cat, part, key, options, seed, archived[exp][seed])
                       for seed in SEEDS]
            result["workloads"][part] = dict(archive_metric=key+"_row_reuse_rate",
                                              means=means(records), seeds=records)
    assert result["workloads"] == reference["workloads"]
    print("PASS: all 36 schedule reconstructions match the included counts.")


if __name__ == "__main__":
    run()
