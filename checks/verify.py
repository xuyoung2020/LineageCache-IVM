"""Read the local R5/R6 records, check typeset tables, reconstruct peak concurrency.
Use the top-level verify.py entry point.
"""
from pathlib import Path
import json, re, statistics, sys
base=Path(__file__).resolve().parents[1]
src=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else base/'unpacked'
def met(r,e):
 p=next((src/f'rounds/00{r}/iterations/002/runs').glob(f'exp{e}_*/metrics.json'))
 d=json.loads(p.read_text())
 return d['metrics'],[s['metrics'] for s in d['seeds']],d['src_tree_sha256']
a,sa,ha=met(6,1)
b,sb,hb=met(6,2)
assert ha==hb=='4dad483a8cefb75c2d23db7febee12eb0cd56bcf01172652a78f8cbd44e2cfa4'
print("R6",ha)
print("R5",met(5,2)[2])
doc=(base/'evidence/reported.txt').read_text()
names1=['lineagecache_ivm_prefixbatch','lineagecache_ivm_b1','fair_row_cache_b4_fullrow','query_level_col_mvcc_bstar','uncached_lotus_prefixbatch','ablation_no_phantom_guard']
names2=['lineagecache_ivm_prefixbatch','prefixbatch_b1','fair_row_cache_b4_col','fair_row_cache_b4_fullrow','query_level_col_mvcc_bstar','uncached_lotus_prefixbatch','stateless_sql_plan_cache','fair_row_cache_monolithic','table_flush_cache','uncached_lotus_apc']
n=0
def check(x,y):
 global n
 n+=1
 if abs(float(x)-y)>.50001*10**(-len(x.partition('.')[2])):raise AssertionError(('mismatch',i,m,x,y))
for i,(names,t,ss,p,table) in enumerate([(names1,a,sa,'e1_r6_','exp1'),(names2,b,sb,'e2_r6_wh_','whigh')],1):
 rows=[line for line in doc.split(r'\label{tab:'+table+'}')[1].split(r'\bottomrule')[0].splitlines() if line.startswith(r'\sr{')]
 assert len(rows)==len(names)
 for m,row in zip(names,rows):
  k=p+m+'_'
  vals=re.findall('[0-9]+(?:[.][0-9]+)?',row.partition('&')[2].replace(',',''))
  def pair(v,f=1):
   check(vals.pop(0),t[k+v]*f)
   check(vals.pop(0),t[k+v+'_sd']*f)
  pair('wall_s')
  if i==2:pair('throughput_tasks_per_s')
  r=[v[p+'uncached_lotus_prefixbatch_wall_s']/v[k+'wall_s'] if i==1 else v[k+'wall_s']/v[p+'lineagecache_ivm_prefixbatch_wall_s'] for v in ss]
  check(vals.pop(0),statistics.mean(r))
  if statistics.stdev(r):check(vals.pop(0),statistics.stdev(r))
  for key in ['p50_latency_ms','p95_latency_ms','llm_requests']:check(vals.pop(0),t[k+key])
  if i==2:
   for key in ['prompt_tokens','decode_tokens']:check(vals.pop(0),t[k+key]/1000)
  check(vals.pop(0),t[k+'apc_hit_rate']*100)
  pair('accuracy',100)
  if i==1 and len(vals)>1:pair('row_disagreement_vs_fresh_b4_pct')
  elif vals: check(vals.pop(0),0.)
  assert not vals
for i,reg in enumerate(('wh','wl')):
 rows=[line for line in doc.split(r'\label{tab:factorial}')[1].split(r'\bottomrule')[0].splitlines() if line.startswith(('Off','On'))][4*i:4*i+4]
 for m,row in zip(('no_ivm_no_apc','no_ivm_apc','ivm_no_apc','ivm_apc'),rows):
  k='e2_r6_fact_'+reg+'_fact_'+m+'_'
  vals=re.findall('[0-9]+(?:[.][0-9]+)?',row)
  for key in ('wall_s','wall_s_sd'):check(vals.pop(0),b[k+key])
  r=[v['e2_r6_fact_'+reg+'_fact_no_ivm_no_apc_wall_s']/v[k+'wall_s'] for v in sb]
  check(vals.pop(0),statistics.mean(r))
  if statistics.stdev(r):check(vals.pop(0),statistics.stdev(r))
  check(vals.pop(0),b[k+'apc_hit_rate']*100)
assert n==246

rows=[line for line in doc.split(r'\label{tab:lat}')[1].split(r'\bottomrule')[0].splitlines() if 'times10' in line]
assert len(rows)==9
for i,row in enumerate(rows):
 m=['uncached_b4','query_mvcc_b4','fair_row_cache_b4_fullrow','uncached_b4','query_mvcc_b4','fair_row_cache_b4_fullrow','fair_row_cache_b4_col','fair_row_cache_monolithic','uncached_lotus'][i]
 tab,p=(a,'pooled_e1_r6_primary_lat_') if i<3 else (b,'pooled_e2_r6_wh_primary_lat_')
 lo,hi,z,e=re.findall(r'\d+\.\d+|(?<=\{)-\d+',row)
 for key,x in (('bca_ci_lo',lo),('bca_ci_hi',hi),('wilcoxon_p',z)):
  val=tab[p+key+'_vs_'+m]
  check(x,val if key!='wilcoxon_p' else val/10**int(e))
print('Numeric fields checked, including latency intervals and tests',n)
assert n==273
for d,p in [(a,"e1_r6_lineagecache_ivm_prefixbatch_"),(b,"e2_r6_wh_lineagecache_ivm_prefixbatch_")]:
 print(p,'archived numeric-ID repeat rate (unscoped) and exact hits (%)', round(100*d[p+"row_reuse_rate"],2),round(100*(1-d[p+"dirty_row_fraction"]),2))
print("Peak in-flight estimates by seed, from logged response times and durations")
from collections import defaultdict
def trace_check():
 res=defaultdict(list)
 total=nfiles=errors=0
 for f in sorted((src/'rounds/006/iterations/002/runs').glob('exp*/raw_traces/*.jsonl')):
  nfiles+=1
  a=[]
  for line in f.open():
   d=json.loads(line)
   total+=1
   if d['error']:errors+=1
   a.extend([(d['ts']-d['latency_ms']/1000,1),(d['ts'],-1)])
  if not a:continue
  mx=v=0
  for _,i in sorted(a):
   v+=i;mx=max(mx,v)
  res[(d["slice"], d["method"])].append((d["seed"],mx))
 print('Files / calls / errors',nfiles,total,errors)
 assert (nfiles,total,errors)==(204,94286,0)
 for (s,m),v in sorted(res.items()):
  if s in ('concurrent_1n_wal','2a_W_high','2a_W_low') or 'fact' in m:print(s,m,[val for _,val in sorted(v)])
trace_check()

