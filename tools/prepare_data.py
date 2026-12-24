"""Reconstruct both databases from reader-provided validation records."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
if __package__:
    from . import build_real_prose_fever as fever
else:
    import build_real_prose_fever as fever

HERE = Path(__file__).resolve().parent
TARGET = HERE.parent/'src'/'lineagecache_ivm'/'data'
FEVER_HASH = '5da0ccc0ccf77f974611de13f8aac6f78c6bba6293912835099eb6029baa85d9'

def digest(value):
    raw = json.dumps(value, ensure_ascii=False, separators=(',',':')).encode('utf8')
    return hashlib.sha256(raw).hexdigest()

def fingerprint(path):
    con = sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)
    names = con.execute("select name from sqlite_master where type='table' order by name").fetchall()
    data = {s:list(con.execute('select * from "'+s.replace('"','""')+'" order by 1')) for s, in names}
    con.close()
    return digest(data)

def records(p):
    if p.suffix=='.parquet':
        import pyarrow.parquet as pq
        yield from pq.read_table(p,columns=['pairID','premise','hypothesis','label']).to_pylist()
    else:
        with (gzip.open if p.suffix=='.gz' else open)(p,'rt',encoding='utf8') as fd:
            for line in fd:
                if line.strip():
                    yield json.loads(line)

def populate_multi(path, manifest, source):
    pairs = {}
    for row in source:
        key=str(row.get('pairID', row.get('pair_id','')))
        if not key or key in pairs:
            raise ValueError("Supply exactly the MultiNLI validation_matched split with unique pairID values.")
        pairs[key] = row
    labels={0:'entail',2:'contradict','entailment':'entail','contradiction':'contradict'}
    con = sqlite3.connect(path)
    con.execute('PRAGMA foreign_keys=ON')
    for sql in manifest['schema']:
        con.execute(sql)
    for table in ['sources','entities']:
        con.executemany('insert into '+table+' values (?,?,?)',manifest[table])
    classes={}
    for cid,sid,eid,pid,want in manifest['selection']:
        if pid not in pairs:
            raise ValueError(f"Missing pairID {pid}. Check the MultiNLI split and release.")
        r=pairs[pid]
        x,y=r.get('premise',r.get('sentence1')),r.get('hypothesis',r.get('sentence2'))
        for fn in (lambda s:s,lambda s:s.strip(),lambda s:' '.join(s.split())):
            a,b=fn(x),fn(y)
            if digest([a,b])==want:
                break
        else:
            raise ValueError(f"Text does not match the archived pairID {pid}.")
        label=labels[r.get('label',r.get('gold_label'))]
        classes[cid]=label
        con.execute('insert into documents values (?,?,?,?)',(cid,sid,eid,a))
        con.execute('insert into claims values (?,?,?,?,?)',(cid,cid,pid,b,label))
    for tid,cid,prio,state,score in manifest['triage']:
        con.execute('insert into triage_items values (?,?,?,?,?,?)',(tid,cid,prio,state,classes[cid],score))
    con.commit()
    con.close()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--multinli',required=True,type=Path,help='validation_matched JSONL or Parquet')
    parser.add_argument('--fever',required=True,type=Path,help='valid.jsonl or valid.jsonl.gz')
    args=parser.parse_args()
    manifest=json.loads((HERE/'selection.json').read_text())
    names=['real_prose_multitable.sqlite','real_prose_fever.sqlite']
    for name in names:
        if (TARGET/name).exists():
            raise FileExistsError(f'{name} already exists. Use a fresh checkout.')
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        db2,db1=[root/n for n in names]
        populate_multi(db2, manifest, records(args.multinli))
        if fingerprint(db2)!=manifest['expected_multinli']:
            raise ValueError('MultiNLI logical rows differ from the experiment inputs.')
        gz=root/'fever_valid.jsonl.gz'
        raw=(gzip.open if args.fever.suffix=='.gz' else open)
        with raw(args.fever,'rb') as fd:
            blob=fd.read()
        if hashlib.sha256(blob).hexdigest()!=FEVER_HASH:
            raise ValueError('Expected the original copenlu/fever_gold_evidence valid.jsonl.')
        gz.write_bytes(gzip.compress(blob,mtime=0))
        fever.SRC,fever.DB2,fever.DST=map(str,(gz,db2,db1))
        fever.main()
        if fingerprint(db1)!=manifest['expected_fever']:
            raise ValueError('FEVER logical rows differ from the experiment inputs.')
        TARGET.mkdir(parents=True,exist_ok=True)
        for name in names:
            with (root/name).open('rb') as src, (TARGET/name).open('xb') as dest:
                shutil.copyfileobj(src,dest)
    print('PASS: both reconstructed SQLite databases match the archived logical row fingerprints.')

if __name__=='__main__':
    main()
