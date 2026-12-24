"""Provenance hash, finite-number JSON writing, VRAM/RSS telemetry."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Iterable, Optional

from .stats import assert_finite


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def src_tree_sha256(repo_dir: str) -> str:
    """One immutable hash over the package, tests, entry point and verifier."""
    h = hashlib.sha256()
    paths = []
    for sub in ("src/lineagecache_ivm", "tests"):
        src = os.path.join(repo_dir, sub)
        if not os.path.isdir(src):
            continue
        for root, dirs, files in os.walk(src):
            dirs[:] = sorted(d for d in dirs
                             if d not in ("__pycache__", ".mypy_cache"))
            for f in sorted(files):
                if f.startswith(".") or f.endswith(".pyc"):
                    continue
                paths.append(os.path.join(root, f))
    for rel in ("run.sh", "selfcheck.py"):
        p = os.path.join(repo_dir, rel)
        if os.path.exists(p):
            paths.append(p)
    for p in sorted(paths):
        rel = os.path.relpath(p, repo_dir)
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        with open(p, "rb") as f:
            h.update(f.read())
        h.update(b"\0")
    return h.hexdigest()


def _jsonable(obj: Any) -> Any:
    if is_dataclass(obj):
        return {k: _jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return obj


def write_json(path: str, obj: Any) -> None:
    obj = _jsonable(obj)
    assert_finite(obj)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=False, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def gpu_name() -> str:
    from .backend import nvidia_smi_path
    smi = nvidia_smi_path()
    if not smi:
        return "cpu"
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name", "--format=csv,noheader"],
            text=True, timeout=5.0).strip()
        return out.splitlines()[0] if out else "cpu"
    except Exception:
        return "cpu"


def disk_and_rss_mb() -> Dict[str, float]:
    out = {"rss_mb": 0.0, "vmrss_mb": 0.0}
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    out["vmrss_mb"] = float(line.split()[1]) / 1024.0
                    out["rss_mb"] = out["vmrss_mb"]
    except OSError:
        try:
            import resource
            out["rss_mb"] = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)
        except Exception:
            pass
    return out


class VramSampler:
    def __init__(self, interval_s: float = 0.4) -> None:
        self.interval_s = interval_s
        self.peak_mb = 0.0
        self.base_mb = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        from .backend import gpu_memory_mb
        self.base_mb = gpu_memory_mb()[1]
        self.peak_mb = self.base_mb
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        from .backend import gpu_memory_mb
        while not self._stop.is_set():
            self.peak_mb = max(self.peak_mb, gpu_memory_mb()[1])
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    @property
    def peak_gb(self) -> float:
        return self.peak_mb / 1024.0
