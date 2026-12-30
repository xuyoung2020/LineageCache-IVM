"""Run in the prepared corrected release. Store cohort sizes only, no source text."""
from tools.check_schedules import workloads, DBS
from src.lineagecache_ivm import catalog, experiments_r6 as r
import json, sys, tempfile
from pathlib import Path
ref=json.loads(Path(sys.argv[1]).read_text())['workloads']
out={}
with tempfile.TemporaryDirectory() as empty:
    cat=catalog.discover(allow_fallback=False,roots=[empty])
    for part,key,opts in workloads():
        if part not in ('e1_concurrent','e2a_W_high'): continue
        for logged in ref[part]['seeds']:
            seed=logged['seed']
            wl=r.build_r6_workload(cat,DBS,seed=seed,name=f"audit_{seed}_{part}",
                     part=part,c=6,M=24,limit=34,**opts)
            sizes={t:len(wl.snapshot_rows_by_task[t]) for t in wl.task_order}
            assert len(sizes)==logged['reads'] and sum(sizes.values())==logged['visits']
            assert not (set(sizes)&set(out))
            out.update(sizes)
assert len(out)==1572
Path(sys.argv[2]).write_text(json.dumps(out,indent=1,sort_keys=True)+'\n')
print("Matched scheduled read/visit counts",len(out),sum(out.values()))
