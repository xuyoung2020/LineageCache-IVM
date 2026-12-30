"""Recompute Table 5 and the response, coverage and accuracy checks offline."""
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile
import csv
import json
import re

DATA=Path(__file__).resolve().parents[1]/"evidence"
SIZES=json.loads((DATA/"recheck_sizes.json").read_text())
LC="lineagecache_ivm_prefixbatch"
MONO="uncached_lotus_apc"
UB="uncached_lotus_prefixbatch"
COL="fair_row_cache_b4_col"
FULL="fair_row_cache_b4_fullrow"
QUERY="query_level_col_mvcc_bstar"
TABLE=[(1,UB),(1,QUERY),(1,FULL),(2,COL),(2,FULL),(2,QUERY),(2,UB),(2,MONO)]
MODES={1:[LC,"lineagecache_ivm_b1",QUERY,FULL,UB,"ablation_no_phantom_guard"],
       2:[LC,"prefixbatch_b1",QUERY,UB,MONO,FULL,COL]}

def records(archive,path):
    return [json.loads(x) for x in archive.read(path).splitlines()]

def peak(rows):
    points=[]
    for t in rows:
        points.extend(((t["ts"]-t["latency_ms"]/1000,1),(t["ts"],-1)))
    n=mx=0
    for _,delta in sorted(points):
        n+=delta
        mx=max(n,mx)
    return mx

def check_tasks(tasks,rows,seed,method):
    requests=Counter((x["task_id"],x["db_key"]) for x in rows)
    c=Counter()
    assert len({t["task_id"] for t in tasks})==len(tasks)
    for task in tasks:
        tid=task["task_id"]
        assert task["method"]==method and task["seed"]==seed and task["data_mode"]=="real_gpu"
        assert task["status"] in ("complete","incomplete")
        assert requests[tid,task["db_key"]]==len(task["attempts"])
        c["visits"]+=SIZES[tid]
        if task["status"]=="incomplete":
            c["incomplete"]+=1
            c["withheld"]+=SIZES[tid]
        first={}
        for a in task["attempts"]:
            req,obs,acc,extra,dup,miss=(set(a[k]) for k in
                ("requested","observed","accepted","extra","duplicate","missing"))
            assert not a["backend_error"]
            assert extra==obs-req and miss==req-acc
            assert acc<=req and acc<=obs and not (acc&dup)
            b=a["batch"]
            if a["retry"]:
                assert a["retry"]==1 and first.pop(b)==req
            else:
                if b==0:
                    first.clear()
                assert b not in first
                first[b]=miss
            c["receipts"]+=1
            c["extra"]+=sum(k.isdigit() for k in extra)
            c["ambiguous"]+=sum(k.isdigit() for k in dup)
    assert c["receipts"]==len(rows)
    return c

def check_document(ratios):
    doc=(DATA/"reported.txt").read_text()
    tab=doc.split(r"\label{tab:recheck}")[1].split(r"\bottomrule")[0]
    table_rows=[l for l in tab.splitlines() if r"\gain{" in l]
    assert len(table_rows)==len(TABLE)
    for line,(e,m) in zip(table_rows,TABLE):
        vals=[float(x) for x in re.findall(r"[0-9]+\.[0-9]+",line)]
        old,new=ratios[e,m]
        target=[mean(old),mean(new),stdev(new)]
        assert len(vals)==3 and all(abs(x-y)<0.000501 for x,y in zip(vals,target)),(m,vals,target)
        print(f"  {e} {m:32} {mean(old):.3f}x -> {mean(new):.3f}x / SD {stdev(new):.3f}")

def main():
    if not __debug__:
        raise SystemExit("Use ordinary Python with assertions enabled.")
    totals=Counter()
    ratios={key:([],[]) for key in TABLE}
    probes=Counter()
    lower=[]
    summary=[]
    with ZipFile(DATA/"recheck.zip") as z:
        assert len(z.namelist())==86
        for exp,part,prefix in [(1,"e1","e1_r6_"),(2,"high","e2_r6_wh_")]:
            fresh=json.loads(z.read(part+"/metrics.json"))
            assert fresh["src_tree_sha256"]=="3c3770db95eac6b0a0196272171577249482cab7eb6bef4108e8b65e2e598858"
            assert fresh["preflight_passed"] and fresh["vllm_stopped"] and fresh["data_mode"]=="real_gpu"
            assert fresh["metrics"]["llm_request_errors"]==0 and fresh["metrics"]["kv_cache_tokens_total"]==110592
            count=0
            with ZipFile(DATA/f"r6_e{exp}.zip") as old:
                base=json.loads(old.read("metrics.json"))
                for i,seed in enumerate((42,43,44)):
                    assert base["seeds"][i]["seed"]==fresh["seeds"][i]["seed"]==seed
                    v,m=[doc["seeds"][i]["metrics"] for doc in (base,fresh)]
                    stem=f"e{exp}_seed{seed}_"+("2a_W_high_" if exp==2 else "")
                    lc=prefix+LC+"_"
                    for method in MODES[exp]:
                        key=prefix+method+"_"
                        name=stem+method+".jsonl"
                        rows=records(z,part+"/raw_traces/"+name)
                        assert all(r["seed"]==seed and r["method"]==method and not r["error"]
                                   and r["data_mode"]=="real_gpu" for r in rows)
                        assert len(rows)==m[key+"llm_requests"]
                        count+=len(rows)
                        tasks=records(z,part+"/batch_audit/"+name)
                        assert len(tasks)==m[key+"snapshot_checks_total"]==(164 if exp==1 else 360)
                        c=check_tasks(tasks,rows,seed,method)
                        totals.update(c)
                        assert c["visits"]==m[key+"n_rows_scored"]
                        assert c["incomplete"]==m[key+"incomplete_reads"]
                        repeats=len(rows)-len({r["prompt_sha256"] for r in rows})
                        if method in (LC,COL,FULL,QUERY,UB):
                            def pairs(rs):
                                return Counter((r["task_id"],r["db_key"],r["prompt_sha256"]) for r in rs)
                            assert pairs(rows)==pairs(records(old,"raw_traces/"+name))
                            assert c["incomplete"]==m[key+"snapshot_violations"]==0
                        if method==LC:
                            assert c["extra"]==c["ambiguous"]==0
                            if exp==1:
                                assert m[key+"late_finisher_events"]==12 and m[key+"late_finisher_poison_count"]==0
                                assert m[key+"vmap_late_finisher_suppressed"]==(57,65,62)[i]
                            else:
                                assert m[key+"accuracy"]==v[key+"accuracy"]
                        if exp==2 and method in (LC,COL):
                            assert peak(rows) in (17,18)
                            totals[method+"_calls"]+=len(rows)
                            totals[method+"_repeats"]+=repeats
                        if (exp,method) in ratios:
                            for a,values in zip((v,m),ratios[exp,method]):
                                values.append(a[key+"wall_s"]/a[lc+"wall_s"])
                        n=c["visits"]
                        lost=c["withheld"]
                        correct=round(n*m[key+"accuracy"])
                        assert abs(correct/n-m[key+"accuracy"])<1e-9
                        if exp==2 and method in (MONO,"prefixbatch_b1"):
                            assert m[key+"snapshot_membership_violations"]==c["incomplete"]
                            totals[method+"_lost"]+=lost
                            totals[method+"_incomplete"]+=c["incomplete"]
                            if method==MONO:
                                lower.append(100*(round(n*m[lc+"accuracy"])-correct-lost)/(n-lost))
                        summary.append([part,seed,method,round(m[key+"wall_s"],6),len(rows),repeats,peak(rows),
                            len(tasks),c["incomplete"],n,lost,correct,round(100*correct/n,6),
                            round(100*correct/(n-lost),6) if method!="ablation_no_phantom_guard" else "",
                            c["extra"],c["ambiguous"]])
                    b=prefix+("b1_" if exp==1 else "prefixbatch_b1_")
                    k=b+("matched_oracle_" if exp==1 else "fresh_b1_oracle_")
                    probe=records(z,part+"/raw_traces/"+stem+"b1_matched_oracle.jsonl")
                    assert len(probe)==m[k+"llm_requests"] and all(not r["error"] for r in probe)
                    sample={r["task_id"] for r in probe}
                    assert len(sample)==m[k+"tasks"] and sum(SIZES[t] for t in sample)==m[k+"snapshot_rows"]
                    audit=records(z,part+"/batch_audit/"+stem+MODES[exp][1]+".jsonl")
                    scored=sum(SIZES[t["task_id"]] for t in audit
                        if t["task_id"] in sample and t["status"]=="complete")
                    assert m[k+"rows"]==scored and m[b+"row_disagreement_vs_fresh_b1_pct"]==0
                    probes[exp,"scored"]+=scored
                    probes[exp,"total"]+=m[k+"snapshot_rows"]
                    count+=len(probe)
            assert count==fresh["metrics"]["raw_traces_total_requests"]==(9416 if exp==1 else 29103)
            assert fresh["successful_posts"]-count==456
    check_document(ratios)
    assert [totals[m+s] for m in (COL,LC) for s in ("_calls","_repeats")]==[3257,1204,2013,131]
    assert [totals[k] for k in ("receipts","extra","ambiguous")]==[36782,620,28]
    assert [totals[m+s] for m in ("prefixbatch_b1",MONO) for s in ("_incomplete","_lost")]==[22,527,11,264]
    assert [probes[e,k] for e in (1,2) for k in ("scored","total")]==[1164,1164,524,571]
    assert round(mean(lower),2)==3.29
    with (DATA/"recheck_by_seed.csv").open(encoding="utf-8",newline="") as f:
        assert list(csv.reader(f))[1:]==[list(map(str,row)) for row in summary]
    print("38,519 measured GPU requests, 36,782 audited. Rejected all extra or ambiguous IDs.")
    print("No disagreements among 1,688 of 1,735 sampled decisions. Shared-row lower bound %.3f pp."%mean(lower))
    print("Verified the 39 method/seed records and all 24 numerical entries of the replay table.")

if __name__=="__main__":
    main()
