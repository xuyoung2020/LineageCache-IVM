"""R6 E2A W_high only. Keeps the release engine, preflight, scheduling, metric
code, oracle, and relative ordering of retained methods. No full-E2 pass flag."""
from pathlib import Path
import statistics, sys, time
from src.lineagecache_ivm import experiments_r6 as r, main as driver

METHODS = (r.PREFIXBATCH, r.PB_B1, r.QUERY_MVCC_BSTAR, r.UNCACHED_PREFIXBATCH,
           r.UNCACHED_LOTUS, r.FAIR_ROW_CACHE_B4_FULLROW, r.FAIR_ROW_CACHE_B4_COL)

def high(pre_res,backend,embedder,run_dir,seeds,execution,smoke,concurrency,tree_hash):
    real=execution=="gpu"
    assert concurrency==6 and real==bool(backend.is_real)
    assert (real and not smoke and list(seeds)==[42,43,44]) or (not real and smoke and list(seeds)==[42])
    catalog=pre_res.catalog
    selected=list(pre_res.selected_db_keys)
    tau=float(pre_res.tau_sem)
    checks=r._cpu_adversarial_check()
    r.write_json(str(Path(run_dir)/"artifacts"/"cpu_checks.json"),checks)
    tok=r._load_tokenizer(execution,"7b")
    k=int(pre_res.pre.get("checks",{}).get("single_model_vram",{}).get("kv_cache_tokens_total",0) or
          getattr(getattr(backend,"server",None),"kv_cache_tokens_total",0) or 0)
    if real and not k: raise RuntimeError("No measured KV capacity")
    prefix="e2_r6_wh"
    mode="real_gpu" if real else "simulated_cpu"
    out=Path(run_dir)
    seeds_out=[]
    for seed in seeds:
        wl=r.build_r6_workload(catalog,selected,seed=seed,name=f"e2a_W_high_s{seed}",
                part="e2a_W_high", n_tasks=24 if smoke else 360,c=concurrency,M=12 if smoke else 24,
                limit=16 if smoke else 34,n_cohorts_per_db=2 if smoke else 47,n_episodes=0,w=0.20,smoke=smoke)
        visits=[(wl.tasks_by_id[t].db_key,int(item["rid"])) for t in wl.task_order
                for item in wl.snapshot_rows_by_task[t]]
        geom=(len(visits),len(set(visits)))
        print(time.ctime(),seed,mode,k,geom,flush=True)
        if real: assert geom=={42:(8632,2267),43:(8647,2273),44:(8644,2271)}[seed],geom
        res={}
        for cfg in METHODS:
            name=cfg.name
            rel=f"raw_traces/e2_seed{seed}_2a_W_high_{name}.jsonl"
            run=r._run_workload_method(wl,cfg,backend,embedder,tau,seed,run_dir,rel,
                 {"experiment":"E2_R6","seed":seed,"method":name,"slice":"2a_W_high",
                  "data_mode":mode},max_in_flight=None)
            res[name]=run
            m=r._metrics_for_result(prefix,run,wl,catalog)
            r.write_json(str(out/"artifacts"/f"s{seed}_{name}.json"),m)
            print(time.ctime(),seed,name,round(run.wall_s,3),len(run.raw_records),
                  round(m[f"{prefix}_{name}_accuracy"],6),m[f"{prefix}_{name}_incomplete_reads"],flush=True)
        oracle=res[r.UNCACHED_PREFIXBATCH.name]
        row={}
        for name,run in res.items():
            row.update(r._metrics_for_result(prefix,run,wl,catalog,
                oracle_b4=oracle if run is not oracle else None))
        for cfg,alias in ((r.UNCACHED_PREFIXBATCH,"uncached_b4"),(r.QUERY_MVCC_BSTAR,"query_mvcc_b4"),
                          (r.UNCACHED_LOTUS,"uncached_lotus"),(r.FAIR_ROW_CACHE_B4_FULLROW,"fair_row_cache_b4_fullrow"),
                          (r.FAIR_ROW_CACHE_B4_COL,"fair_row_cache_b4_col")):
            r._add_speedup_aliases(row,prefix,res,wl,cfg.name,alias)
        ws=r._working_set_tokens_r6(wl,catalog,tok)
        row.update(e2_r6_wh_working_set_rows=geom[1],e2_r6_wh_total_visits=geom[0],
            e2_r6_wh_W_tokens=ws["tokens_total"],e2_r6_wh_K_gpu_tokens=k,
            e2_r6_wh_W_over_K_gpu=ws["tokens_total"]/max(1,k),e2_r6_wh_working_set_n_cohorts=ws["n_cohorts"],
            e2_r6_wh_row_reuse_rate=wl.row_reuse_rate,
            e2_r6_wh_prefixbatch_accuracy_delta_vs_fresh_b4_pp=100*(row[prefix+"_prefixbatch_accuracy"]-
            row[prefix+"_uncached_lotus_prefixbatch_accuracy"]))
        rel=f"raw_traces/e2_seed{seed}_2a_W_high_b1_matched_oracle.jsonl"
        b=r._run_b1_matched_oracle_probe(backend,wl,res[r.PB_B1.name],seed,2 if smoke else 8,run_dir,
               execution,rel,"E2_R6","e2_r6_b1_matched_oracle","2a_W_high_b1_matched_oracle","e2:W_high")
        r.write_json(str(out/"artifacts"/f"s{seed}_b1_oracle.json"),b)
        for key in ("tasks","rows","snapshot_rows","row_coverage","llm_requests"):
            row[f"{prefix}_prefixbatch_b1_fresh_b1_oracle_{key}"]=b[key]
        for key in ("disagreement_count","disagreement_pct","label_disagreement_pct","flag_disagreement_count"):
            row[f"{prefix}_prefixbatch_b1_{'row_' if key.startswith('disagreement') else ''}{key.rsplit('_',1)[0]}_vs_fresh_b1_{key.rsplit('_',1)[1]}"]=b[key]
        seeds_out.append({"seed":seed,"metrics":row})
        r.write_json(str(out/"artifacts"/f"s{seed}_summary.json"),seeds_out[-1])
        print(time.ctime(),seed,"complete",row[r.EXP2_PRIMARY],flush=True)
    metrics={key:statistics.mean(s["metrics"][key] for s in seeds_out)
             for key in set.intersection(*(set(s["metrics"]) for s in seeds_out))}
    metrics["raw_traces_total_requests"]=sum(1 for path in (out/"raw_traces").glob("*.jsonl")
                                           for line in path.open() if line.strip())
    return dict(metric_name=r.EXP2_PRIMARY,metrics=metrics,seeds=seeds_out,data_mode=mode,
                src_tree_sha256=tree_hash,notes="Partial R6 E2A W_high, seven methods and matched b1 probe only.")

if __name__ == "__main__":
    # run_local.py has already run the audit, validated data and selected
    # device, seed set, output directory and number of workers.
    driver.run_exp2_r6 = high
    raise SystemExit(driver.main(sys.argv[1:]))
