"""Check schedule accounting, corrected row-repeat ratios and measured calls."""
from pathlib import Path
from fractions import Fraction
from statistics import mean
import json
import sys

root = Path(__file__).resolve().parents[1]
runs = Path(sys.argv[1]) / "rounds/006/iterations/002/runs"
doc = json.loads((root/"evidence/schedule_counts.json").read_text())
folders = {i:next(runs.glob(f"exp{i}_*")) for i in (1, 2)}
metrics = {i:json.loads((p/"metrics.json").read_text()) for i,p in folders.items()}
assert all(d["src_tree_sha256"] == doc["source_sha256"] for d in metrics.values())
w = doc["workloads"]
assert len(w) == 12
for label,work in w.items():
    exp = 1 if label=="e1_concurrent" else 2
    rates = []
    for row,seed in zip(work["seeds"], metrics[exp]["seeds"],strict=True):
        assert row["seed"] == seed["seed"]
        n = row["visits"]
        old = Fraction(n-row["old_distinct_numeric_ids"], n)
        new = Fraction(n-row["distinct_db_and_id"], n)
        assert float(old) == seed["metrics"][work["archive_metric"]]
        assert float(new) == row["db_repeat_rate"]
        assert row["sqlite_write_commits"] == row["scheduled_edits"] + row["same_key_replacements"]
        if exp == 1:
            assert (row["reads"],row["scheduled_edits"],row["sqlite_write_commits"])==(164,74,82)
            assert row["wave_end_markers"]+row["episode_W1_markers"]==34
            assert seed["metrics"]["e1_r6_writer_commits"] == 34
        rates.append(new)
    assert float(mean(rates))==work["means"]["db_repeat_rate"]
    assert mean(r["distinct_db_and_id"] for r in work["seeds"])==work["means"]["distinct_db_and_id"]
for name in ("e1_concurrent","e2a_W_high","e2c_bd_high_overlap","e2c_bd_zipf_tail","e2c_bd_low_overlap"):
    values=w[name]["means"]
    print(name, "database-scoped distinct IDs and repeated visits",
          round(values["distinct_db_and_id"],2), format(values["db_repeat_rate"],".2%"))
assert round(w["e2a_W_high"]["means"]["distinct_db_and_id"])==2270
assert [format(w[n]["means"]["db_repeat_rate"],".2%") for n in
        ("e1_concurrent","e2a_W_high","e2c_bd_high_overlap","e2c_bd_zipf_tail","e2c_bd_low_overlap")
        ] == ["92.27%","73.73%","79.96%","44.88%","16.62%"]
methods={"LC-IVM":"lineagecache_ivm_prefixbatch","Template-Col":"fair_row_cache_b4_col",
         "Template-Full":"fair_row_cache_b4_fullrow","Uncached-PB":"uncached_lotus_prefixbatch",
         "Template-Mono":"fair_row_cache_monolithic"}
savings={"batched templates":[],"uncached":[]}
for exp,folder in folders.items():
    rec=doc["request_audit"][f"exp{exp}"]
    files=list((folder/"raw_traces").glob("*.jsonl"))
    assert sum(len(f.read_bytes().splitlines()) for f in files)==rec["post_200_measured"]
    assert rec["post_200_total"]-rec["post_200_before_first_metrics"]==rec["post_200_measured"]
    for part,calls in rec["calls"].items():
        prefix="" if exp==1 else part+"_"
        for label,entry in calls.items():
            numbers=[len((folder/"raw_traces"/f"e{exp}_seed{seed}_{prefix}{methods[label]}.jsonl"
                      ).read_bytes().splitlines()) for seed in (42,43,44)]
            assert numbers==entry["per_seed"] and sum(numbers)==entry["total"]
            delta=100*(1-calls["LC-IVM"]["total"]/sum(numbers))
            if label in ("Template-Col","Template-Full"):
                savings["batched templates"].append(delta)
            elif label=="Uncached-PB":
                savings["uncached"].append(delta)
for label,expected in [("batched templates",[24.9,38.6]),("uncached",[69.1,83.1])]:
    interval=[round(f(savings[label]),1) for f in (min,max)]
    assert interval==expected
    print(label, "range of percentage savings", interval)
cpu=[json.loads(line) for line in (root/"evidence/cpu_replay.jsonl").read_text().splitlines()]
assert len(cpu)==18 and all(x["status"]=="pass" and x["data_mode"]=="simulated_cpu" for x in cpu)
assert len({(x["workload"],x["b"],x["seed"]) for x in cpu})==18
assert sum(x["reads"] for x in cpu)==3624 and sum(x["races"] for x in cpu)==72
print("CPU replay summary verified. See tools/test_schedules.py for regeneration.")
