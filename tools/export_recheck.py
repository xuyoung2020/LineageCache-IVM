"""Project measured output into the portable, text-free GPU evidence format.

Usage: python3 tools/export_recheck.py path/to/e1 path/to/high new.zip
Original request information and database-local IDs remain in the run directories.
"""
from pathlib import Path
import sys
import json
import zipfile

def typesafe(metrics):
    return {k:v for k,v in metrics.items() if isinstance(v,(float,int))}

def sanitize_task(t):
    # Use a fresh dictionary for every task. Keep equality across batches and
    # retries, including unexpected keys, but discard original identifiers.
    keys = {}
    def alias(k):
        if k == "summary":
            return "summary"
        if k not in keys:
            token=str(len(keys)+1)
            keys[k] = token if k.isascii() and k.isdigit() else "field"+token
        return keys[k]
    out={k:t[k] for k in ("task_id","db_key","status","seed","method","data_mode")}
    out["attempts"]=[]
    for a in t["attempts"]:
        b={k:a[k] for k in ("batch","retry","kind","backend_error")}
        for name in ("requested","observed","accepted","missing","extra","duplicate"):
            b[name]=[alias(k) for k in a[name]]
        out["attempts"].append(b)
    return out

def projected(path):
    first=None
    for line in path.read_bytes().splitlines():
        rec=json.loads(line)
        if path.parent.name=="batch_audit":
            yield sanitize_task(rec)
        else:
            r={k:rec[k] for k in ("seed","method","db_key","kind","task_id","data_mode",
                "latency_ms","prompt_sha256","prompt_chars","prompt_tokens","cached_tokens","completion_tokens")}
            if first is None:
                first=rec["ts"]
            r["ts"]=rec["ts"]-first
            r["error"]=bool(rec["error"])
            yield r

def compact(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n"

def export(e1,high,dest):
    with zipfile.ZipFile(dest,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name,folder in (("e1",e1),("high",high)):
            run=json.loads((folder/"metrics.json").read_bytes())
            pre=json.loads((folder/"preflight.json").read_bytes())
            if not (run["data_mode"]=="real_gpu" and pre["passed"] and run["vllm_stopped"]
                    and not run["metrics"]["llm_request_errors"]):
                raise ValueError("Requires completed GPU measurements")
            meta={k:run[k] for k in ("metric_name","src_tree_sha256","data_mode","vllm_stopped")}
            meta["metrics"]=typesafe(run["metrics"])
            meta["seeds"]=[{"seed":s["seed"],"metrics":typesafe(s["metrics"])} for s in run["seeds"]]
            meta["preflight_passed"]=pre["passed"]
            meta["successful_posts"]=sum('POST /v1/chat/completions HTTP/1.1" 200' in line
                for line in (folder/"vllm.log").read_text(errors="replace").splitlines())
            z.writestr(name+"/metrics.json",compact(meta))
            for area in ("raw_traces","batch_audit"):
                for f in sorted((folder/area).glob("*.jsonl")):
                    z.writestr(name+"/"+area+"/"+f.name,"".join(map(compact,projected(f))))

if __name__=="__main__":
    export(*map(Path,sys.argv[1:]))
