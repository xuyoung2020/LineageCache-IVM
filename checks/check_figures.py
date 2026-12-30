"""Rebuild the source series from the original local experiment folders."""
from pathlib import Path
import json, sys
base=Path(__file__).resolve().parents[1]
src=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else base/'unpacked'
def read(r,e):
 p=next((src/f'rounds/00{r}/iterations/002/runs').glob(f'exp{e}_*/metrics.json'))
 m=json.loads(p.read_text())
 print(p.parent.name,m['src_tree_sha256'])
 return m['metrics']
a,b,c=read(5,2),read(6,1),read(6,2)
data={}
def series(m,prefix,grid,factor):
 return [[m[prefix+str(x)+tag]*factor for x in grid] for tag in ('','_sd')]
for p,l,scale in [('s1_apc_cached_ratio_u','apc',100),('s1_ttft_p50_ms_u','median',1),('s1_ttft_mean_ms_u','mean',1)]:
 data[l]=series(a,p,[0,10,30,50],scale)
for k in ['destructive','additive','clean_rebuild']:
 data[k]=series(a,'s2_'+k+'_accuracy_d',[0,20,40],100)
def pair(m,k,s=1):
 return [m[k]*s,m[k+'_sd']*s]
data['publication']=[pair(b,'e1_r6_lineagecache_ivm_prefixbatch_'+k) for k in
                     ['vmap_late_finisher_suppressed','late_finisher_poison_count']]
names=['lineagecache_ivm_prefixbatch','prefixbatch_b1','fair_row_cache_b4_col','fair_row_cache_b4_fullrow','query_level_col_mvcc_bstar','uncached_lotus_prefixbatch','stateless_sql_plan_cache','fair_row_cache_monolithic','table_flush_cache','uncached_lotus_apc']
data['main']=[[pair(c,'e2_r6_wh_'+k+'_throughput_tasks_per_s'),pair(c,'e2_r6_wh_'+k+'_accuracy',100)] for k in names]
data['fact']=[[[1,0]]+[pair(c,'e2_r6_fact_'+r+'_wall_speedup_'+v) for v in ['ivm_off_apc_on','ivm_on_apc_off','ivm_on_apc_on']] for r in ['wh','wl']]
import statistics
seeds=json.loads(next((src/'rounds/006/iterations/002/runs').glob('exp2_*/metrics.json')).read_text())['seeds']
for t in ('00','10','20','35'):
 prefix='e2_r6_w'+t+'_'
 ratios=[v["metrics"][prefix+'fair_row_cache_b4_fullrow_wall_s']/v['metrics'][prefix+'prefixbatch_wall_s'] for v in seeds]
 k=prefix+'prefixbatch_wall_speedup_vs_fair_row_cache_b4_fullrow'
 c[k]=statistics.mean(ratios)
 c[k+'_sd']=statistics.stdev(ratios)
data['sweep']=[[pair(c,'e2_r6_w'+w+'_prefixbatch_wall_speedup_vs_'+k) for w in ['00','10','20','35']] for k in ['uncached_b4','query_mvcc_b4','fair_row_cache_b4_fullrow']]
data['overlap']=[[pair(c,'e2_r6_bd_'+r+'_prefixbatch_wall_speedup_vs_'+k) for r in ['high_overlap','zipf_tail','low_overlap']] for k in ['uncached_lotus','uncached_b4','query_mvcc_b4','fair_row_cache_b4_col']]
# Count extra occurrences only within one method and seed.
logs=src/'rounds/006/iterations/002/runs'
counts=[]
for seed in (42,43,44):
 row=[]
 for method in ('fair_row_cache_b4_col','lineagecache_ivm_prefixbatch'):
  f,=(logs.glob(f'exp2_*/raw_traces/e2_seed{seed}_2a_W_high_{method}.jsonl'))
  entries=[json.loads(s) for s in f.read_text().splitlines()]
  assert all(r['seed']==seed and r['method']==method and not r['error'] for r in entries)
  hashes=[r['prompt_sha256'] for r in entries]
  assert all(len(h)==16 for h in hashes)
  row.append([len(hashes),len(hashes)-len(set(hashes))])
 counts.append(row)
data['repeat_calls']=counts
assert [sum(z[i][j] for z in counts) for i in (0,1) for j in (0,1)]==[3257,1204,2013,131]
corpora=[]
for db in ('fever','multitable'):
 prefix='e2_r6_wh_'
 suffix='_db_real_prose_'+db+'_label_accuracy'
 results=[pair(c,prefix+method+suffix,100) for method in ('uncached_lotus_apc','lineagecache_ivm_prefixbatch')]
 deltas=[(seed['metrics'][prefix+'lineagecache_ivm_prefixbatch'+suffix] - seed['metrics'][prefix+'uncached_lotus_apc'+suffix])*100 for seed in seeds]
 corpora.append(results+[[statistics.mean(deltas),statistics.stdev(deltas)]])
data['corpora']=corpora
print('High pressure: [total, extra calls] in Template-Col and LC-IVM',counts)
print('Per corpus [Mono-APC, LC-IVM, paired change] in percentage units',corpora)


schedule = json.loads((base/'evidence/schedule_counts.json').read_text())
data['repeat_fraction'] = [schedule['workloads']['e2c_bd_'+r]['means']['db_repeat_rate']
                           for r in ('high_overlap','zipf_tail','low_overlap')]
assert data==json.loads((base/'figures/data.json').read_text())
print('All figure series agree with R5/R6 and the database-scoped schedule counts.')

# Reconstruct pooled accuracy from corpus-level reference visits in each run.
# Only reads published R6 metrics. No model or workload is executed.
lc,mono,pb = 'lineagecache_ivm_prefixbatch','uncached_lotus_apc','uncached_lotus_prefixbatch'
visits,paired,split,wall = [],[],[],[]
for seed in seeds:
    metrics = seed['metrics']
    scores = {}
    for m in (lc,mono,pb):
        stem = 'e2_r6_wh_'+m+'_'
        dbs = [stem+'db_real_prose_'+db+'_' for db in ('fever','multitable')]
        ns = [int(metrics[d+'n_rows']) for d in dbs]
        if m == lc:
            visits.append(ns)
        assert visits[-1] == ns
        scores[m] = sum(metrics[d+'label_accuracy']*n for d,n in zip(dbs,ns))/sum(ns)
        assert abs(scores[m]-metrics[stem+'accuracy']) < 1e-12
    paired.append(100*(scores[lc]-scores[mono]))
    split.append(100*(scores[lc]-scores[pb]))
    wall.append(metrics['e2_r6_wh_fair_row_cache_b4_col_wall_s']/metrics['e2_r6_wh_'+lc+'_wall_s'])
doc = (base/'evidence/reported.txt').read_text()
means = [statistics.mean(r) for r in zip(*visits)]
assert means == [4321,4320] and '4,321 FEVER and 4,320 MultiNLI' in doc
assert round(statistics.mean(paired),2) == 3.38
assert round(statistics.mean(split),3) == .085 and round(statistics.stdev(split),3) == .122
assert [round(r,3) for r in wall] == [1.561,1.578,1.503]
assert all((r'\tw{%.3f}' % r) in doc for r in wall)
print('W_high FEVER, MultiNLI reference visits by seed', visits)
print('LC-IVM vs. Mono-APC, pooled accuracy gain (pp)', statistics.mean(paired))
print('LC-IVM vs. Uncached-PB, pooled accuracy change (pp)',statistics.mean(split),statistics.stdev(split))
print('Template-Col wall time divided by LC-IVM wall time',wall)
