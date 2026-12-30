"""Verify the archived measurements without network access or model inference."""
from pathlib import Path, PurePosixPath
import json, zipfile, tempfile, sys, subprocess, shutil, hashlib, statistics

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence"

def unpack(folder, meta):
    target = folder / f"rounds/{meta['study']:03d}/iterations/002/runs" / meta["experiment"]
    target.mkdir(parents=True)
    count, errors, files, missing_seed = 0, 0, 0, 0
    with zipfile.ZipFile(DATA / meta['archive']) as z:
        for item in z.infolist():
            parts = PurePosixPath(item.filename).parts
            if item.filename == 'metrics.json':
                dest = target / 'metrics.json'
            elif len(parts)==2 and parts[0]=='raw_traces' and parts[1].endswith('.jsonl') and '\\' not in parts[1]:
                files += 1
                dest = target / 'raw_traces' / parts[1]
            else:
                raise ValueError(item.filename)
            dest.parent.mkdir(exist_ok=True)
            with z.open(item) as src, dest.open('xb') as out:
                shutil.copyfileobj(src, out)
            if dest.suffix == '.jsonl':
                with dest.open(encoding='utf8') as stream:
                    for line in stream:
                        row = json.loads(line)
                        assert 'salt' not in row
                        if 'seed' in row:
                            assert row['seed'] in (42,43,44)
                        else:
                            missing_seed += 1
                        count += 1
                        errors += bool(row["error"])
    assert missing_seed == {'r5_e1.zip':132, 'r5_e2.zip':739}.get(meta['archive'],0)
    assert (count,errors,files)==(meta['requests'],meta['error_records'],meta['files'])
    measured = json.loads((target/'metrics.json').read_text())
    assert measured['data_mode']=='real_gpu' and not measured['smoke']
    assert measured['src_tree_sha256']==meta['source_version']
    assert [x["seed"] for x in measured["seeds"]]==[42,43,44]
    print(f"{meta['archive']}  {files} traces  {count:,} requests  {errors} error records")
    return measured

def report(r6):
    print("\nR6 wall-time speedups, baseline seconds / LC-IVM seconds")
    for e, tag, controls in [
            (1,'e1_r6_',('uncached_lotus_prefixbatch','query_level_col_mvcc_bstar')),
            (2,'e2_r6_wh_',('fair_row_cache_b4_col','query_level_col_mvcc_bstar',
                             'uncached_lotus_prefixbatch','uncached_lotus_apc'))]:
        for method in controls:
            rows = [s["metrics"] for s in r6[e]['seeds']]
            ratios = [r[tag+method+'_wall_s']/r[tag+'lineagecache_ivm_prefixbatch_wall_s'] for r in rows]
            print(f"Exp {e}  {method:32s} {statistics.mean(ratios):.3f}x   SD {statistics.stdev(ratios):.3f}")

def main():
    if not __debug__:
        sys.exit("Assertions are necessary. Run without python -O or PYTHONOPTIMIZE.")
    listing = ROOT / 'evidence' / 'SHA256SUMS'
    for line in listing.read_text().splitlines():
        expected, rel = line.split('  ',1)
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==expected, rel
    index = json.loads((DATA/'index.json').read_text())
    assert [x['archive'] for x in index]==['r5_e1.zip','r5_e2.zip','r6_e1.zip','r6_e2.zip']
    assert sum(x['requests'] for x in index)==205404
    with tempfile.TemporaryDirectory(prefix='lcivm-check-') as td:
        dest = Path(td)
        measured = [unpack(dest,x) for x in index]
        report({1:measured[2],2:measured[3]})
        for name in ('verify','check_figures','diagnostics','check_counts','check_recheck'):
            print('\nChecking',name,flush=True)
            subprocess.run([sys.executable,'-I','-B',str(ROOT / 'checks' / (name+'.py')),str(dest)],check=True)
    print("\nPASS: original results, GPU replay, ID checks, tables and figures agree.")

if __name__=='__main__':
    main()
