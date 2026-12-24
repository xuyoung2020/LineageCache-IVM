"""Render and audit the two R5 tables from archived seed aggregates."""
import json
import sys
from pathlib import Path

base = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else base / 'unpacked'
root = src / 'rounds/005/iterations/002/runs'
def fetch(exp):
    f, = root.glob(f'exp{exp}_*/metrics.json')
    obj = json.loads(f.read_text())
    assert obj['src_tree_sha256'] == '0038d2f13024d4f993e074a7bac5efae5dd2375c1f7166978eab008a8a775d93'
    return obj['metrics']
m = fetch(1)
q = fetch(2)

def pm(key, digits, name='pmv'):
    return '\\%s{%.*f}{%.*f}' % (name,digits,m[key],digits,m[key+'_sd'])

def warm():
    rows = []
    for c in ('wh','wl'):
        for mode in ('','a2_'):
            p = 'e1_'+mode+c+'_'
            group = r'$\wh$' if c=='wh' else r'$\wl$'
            n = int(m[p+'n_tasks'])
            u = int(m[p+'warmup_tasks_lineagecache_ivm_prefixbatch']) if mode else 0
            if mode:
                assert m[p+'warmup_timed_cohort_overlap_fraction']==1
                assert u==m[p+'warmup_tasks_uncached_lotus_prefixbatch']==m[p+'warmup_tasks_uncached_lotus_apc']
            v = [pm(p+'lineagecache_ivm_prefixbatch_wall_speedup_vs_'+s,2,'gain')
                 for s in ('query_level_col_mvcc_bstar','uncached_lotus_prefixbatch','uncached_lotus_apc')]
            rows.append(' & '.join([group,f'{u} / {n}']+v)+r'\\')
    return rows

def batches():
    rows = []
    for size in (1,4,8,34):
        p = 'e1_wh_pareto_b%d_'%size
        k = 'm34' if size==34 else 'b%d'%size
        row = [str(size),pm(p+'wall_s',2),f"{100*m[p+'accuracy']:.2f}",f"{100*m[p+'shared_prefix_apc_hit_rate']:.2f}",
               pm('e1_partB_context_row_disagreement_'+k+'_pct',2),pm('e1_partB_neighbor_mutation_row_disagreement_'+k+'_pct',2)]
        rows.append(' & '.join(row)+r'\\')
    return rows

if __name__=='__main__':
    s=(base/'evidence/reported.txt').read_text()
    for row in warm()+batches():
        assert row in s, row
    for k in (1,2,3,6):
        v=q['e2_delta_patch_wall_speedup_vs_query_mvcc_bstar_at_k%d'%k]
        assert (r'\tw{%.3f}' % v) in s
    for x in (10,20,40):
        v=q['e2_a2_M%d_prefixbatch_wall_speedup_vs_fresh_bstar_oracle'%x]
        assert (r'\tw{%.2f}' % v) in s
    print('R5 startup, batch and context tables and two sensitivity sweeps agree with the archive.')


    from collections import Counter
    f, = root.glob('exp1_*/metrics.json')
    runs = json.loads(f.read_text())['seeds']
    assert len(runs) == 3
    n = pairs = after = 0
    for seed, run in zip([42, 43, 44], runs):
        metrics = run['metrics']
        raw = f.parent/'raw_traces'
        # Pair within tasks by prompt digest. JSONL stores inputs, the seed metrics
        # store output comparisons, so we validate the two quantities separately.
        traces = [json.loads(line) for line in (raw/f'e1_seed{seed}_context_controls.jsonl').open()]
        def fingerprints(method):
            return Counter((r['task_id'], r['prompt_sha256']) for r in traces
                           if r['seed'] == seed and r['method'] == method and not r['error'])
        canonical = fingerprints('e1_context_control_b1')
        assert canonical == fingerprints('e1_context_perm_b1')
        assert len({tid for tid,h in canonical}) == 16
        assert sum((canonical-fingerprints('e1_neighbor_mutation_b1')).values()) == 16
        assert metrics['e1_partB_context_drift_b1_pp'] == 0
        assert metrics['e1_partB_context_row_disagreement_b1_pct'] == 0
        assert metrics['e1_partB_neighbor_mutation_row_disagreement_b1_pct'] == 0
        assert metrics['e1_partB_neighbor_mutation_row_disagreement_b4_pct'] == 0
        n += sum(canonical.values())

        path = raw / f'e1_seed{seed}_partB_lineagecache_ivm_prefixbatch.jsonl'
        calls = [json.loads(line) for line in path.open()]
        assert all(r['seed']==seed and not r['error'] for r in calls)
        ids = set(r['task_id'] for r in calls)
        counts = Counter((tid.split(':')[2],tid.split(':')[-1]) for tid in ids)
        for scenario in ['A','DEL','REUSE','B-Eq','C-Txt','INS']:
            assert counts[scenario,'prime'] == 12
            expected = 0 if scenario in ('A','DEL','REUSE') else 12
            assert counts[scenario,'post'] == expected
            pairs += 12
            after += 12-expected
        for key, expected in {
            'partB_n_pairs':72, 'partB_full_row_coverage':1, 'partB_full_stale_rate':0,
            'partB_vcache_stale_rate':0.5, 'partB_stateless_stale_rate':0.5,
            'partB_stratum_B_Eq_state_eq_cutoff_rate':1,
            'partB_stratum_INS_stale_rate':0, 'partB_stratum_INS_stale_rate_no_phantom':1,
            'partB_stratum_INS_stale_rate_semmv':1, '3b_a_n_tasks':150,
            '3b_c_n_pairs':36, '3b_c_full_phantom_leakage_rate':0,
            '3b_c_semmv_ins_phantom_leakage_rate':1}.items():
            assert metrics['e1_'+key] == expected, key
    assert (n,pairs,after)==(1631,216,108)
    for key in ('partB_prefixbatch_wall_speedup_vs_query_level_col_mvcc',
                'partB_prefixbatch_wall_speedup_vs_semmv_unary_mvcc',
                '3b_a_lineagecache_ivm_prefixbatch_wall_speedup_vs_semmv_unary_mvcc'):
        assert pm('e1_'+key,3,'gain') in s
    print(f'R5: {n} matched single-row requests under reversal, zero recorded flips or accuracy drift.')
    print(f'R5: {pairs} paired reads, {after} second reads with no model call, 36 insertion cases.')
    print('LC-IVM insertion misses 0/36. Unguarded local unary and ablation controls 36/36 each.')


    for p in ('wh','wl','a2_wh','a2_wl'):
        val = m['e1_'+p+'_lineagecache_ivm_prefixbatch_wall_speedup_vs_semmv_unary_mvcc']
        assert (r'\tw{%.3f}' % val) in s
    for k in (1,2,3,6):
        assert q[f'e2_n_tasks_k{k}'] == (30 if k<6 else 12)
        assert q[f'e2_full_recompute_rate_k{k}'] == float(k==6)
    for comp in ('query_mvcc_bstar','uncached_lotus_prefixbatch'):
        key = 'e2_delta_patch_wall_speedup_vs_'+comp
        assert (r'\gain{%.3f}{%.3f}'%(q[key],q[key+'_sd'])) in s
    key = 'e2_b1_accuracy_delta_vs_fresh_bstar_oracle_pp'
    assert (r'%.3f\pm%.3f'%(q[key],q[key+'_sd'])) in s
    print('R5 cold and warm unary comparisons, 90 small updates and 12 full rebuilds per seed verified.')

