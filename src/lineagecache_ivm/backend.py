"""Stock vLLM Qwen2.5-7B-Instruct-AWQ backend + deterministic CPU stand-in.

Real path: one prompt string per HTTP request, stock vLLM 0.34.0 with native
``cache_salt`` isolation, prefix caching, and real ``cached_tokens``
accounting.  The only auxiliary model is FP16 bge-small-en-v1.5 (embedding.py);
no HF micro-proxy model is loaded.  CPU path: deterministic answer registry +
cost model + prefix LRU used only for smoke tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .models import ProbeRequest, ProbeResult, estimate_tokens

MODEL_CANDIDATES = (
    os.path.expanduser("~/models/Qwen2.5-7B-Instruct-AWQ"),
    os.path.expanduser("~/Qwen2.5-7B-Instruct-AWQ"),
    "./models/Qwen2.5-7B-Instruct-AWQ",
)
MODEL_CANDIDATES_3B = (
    os.path.expanduser("~/models/Qwen2.5-3B-Instruct"),
    os.path.expanduser("~/Qwen2.5-3B-Instruct"),
    "./models/Qwen2.5-3B-Instruct",
)


@dataclass
class Profile:
    prefill_ms_per_token: float = 0.32
    cached_prefill_ms_per_token: float = 0.035
    decode_ms_per_token: float = 14.0
    call_overhead_ms: float = 1.8
    kv_cache_tokens: int = 100_000

    def latency_ms(self, prompt_tokens: int, cached_tokens: int,
                   completion_tokens: int = 1) -> float:
        uncached = max(0, int(prompt_tokens) - int(cached_tokens))
        prefill = (uncached * self.prefill_ms_per_token
                   + int(cached_tokens) * self.cached_prefill_ms_per_token)
        decode = max(1, int(completion_tokens)) * self.decode_ms_per_token
        return self.call_overhead_ms + prefill + decode


PROFILE_7B = Profile()


# ---------------------------------------------------------------------------
# Host helpers
# ---------------------------------------------------------------------------

def nvidia_smi_path() -> Optional[str]:
    for p in ("nvidia-smi", "/usr/bin/nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"):
        if shutil.which(p) or os.path.exists(p):
            return shutil.which(p) or p
    return None


def gpu_memory_mb() -> Tuple[float, float]:
    smi = nvidia_smi_path()
    if not smi:
        return 0.0, 0.0
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=memory.total,memory.used",
             "--format=csv,noheader,nounits"], text=True, timeout=5.0)
        total, used = [float(x.strip()) for x in out.strip().splitlines()[0].split(",")[:2]]
        return total, used
    except Exception:
        return 0.0, 0.0


def find_model_path(variant: str = "7b") -> Optional[str]:
    v = str(variant or "7b").lower()
    if v in ("3b", "qwen3b", "qwen2.5-3b-instruct"):
        env = os.environ.get("VLLM_MODEL_3B")
        cands = MODEL_CANDIDATES_3B
    else:
        env = os.environ.get("VLLM_MODEL_7B")
        cands = MODEL_CANDIDATES
    if env and os.path.isdir(env):
        return env
    for p in cands:
        if os.path.isdir(p) and (
                os.path.exists(os.path.join(p, "config.json")) or
                any(f.endswith((".safetensors", ".bin", ".gguf"))
                    for f in os.listdir(p))):
            return p
    return None


def find_vllm_binary(python_bin: Optional[str] = None) -> Optional[str]:
    env = os.environ.get("VLLM_BIN")
    if env and os.path.exists(env):
        return env
    if python_bin:
        cand = os.path.join(os.path.dirname(python_bin), "vllm")
        if os.path.exists(cand):
            return cand
    return shutil.which("vllm")


def _free_port(start: int) -> int:
    for p in range(start, start + 200):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("no free port")


def _http_json(url: str, timeout: float = 5.0) -> Optional[Dict[str, Any]]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            if r.status != 200:
                return None
            return json.load(r)
    except Exception:
        return None


def _http_post(url: str, payload: Dict[str, Any],
               timeout: float = 300.0) -> Tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return int(r.status), json.load(r)
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", "replace")[:2000]
        except Exception:
            body = ""
        return int(e.code), {"error": body}
    except Exception as e:
        return 0, {"error": f"{type(e).__name__}: {e}"}


def parse_prometheus(text: str) -> Dict[str, float]:
    """Parse Prometheus text exposition without regular expressions."""
    out: Dict[str, float] = {}
    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        brace = line.find("{")
        space = line.find(" ")
        if space < 0:
            continue
        if brace >= 0:
            name = line[:brace]
            tail = line[brace:]
            close = tail.rfind("}")
            if close < 0:
                continue
            rest = tail[close + 1:].strip()
        else:
            name = line[:space]
            rest = line[space + 1:].strip()
        if not name:
            continue
        if "_bucket" == name[-7:] if len(name) >= 7 else False:
            continue
        if name.endswith("_created"):
            continue
        tok = rest.split(" ")[0].strip()
        try:
            val = float(tok)
        except ValueError:
            continue
        out[name] = out.get(name, 0.0) + val
    return out


def pick_prom_metric(metrics: Dict[str, float], *names: str) -> Optional[float]:
    for n in names:
        if n in metrics:
            return float(metrics[n])
    return None


def qwen_chat_prompt(user: str, system: str = "") -> str:
    sys = system or "You are a precise relational-database assistant."
    return (f"<|im_start|>system\n{sys}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def parse_kv_cache_tokens(log_path: str) -> int:
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return 0
    lower = text.lower()
    vals: List[int] = []
    markers = ("gpu kv cache size:", "kv_cache_tokens_total", "kv cache size:")
    for marker in markers:
        start = 0
        while True:
            idx = lower.find(marker, start)
            if idx < 0:
                break
            tail = text[idx + len(marker):idx + len(marker) + 64]
            digits = ""
            for ch in tail:
                if ch.isdigit() or ch == ",":
                    digits += ch
                elif digits:
                    break
                elif ch in " \t=:":
                    continue
                else:
                    break
            if digits:
                try:
                    vals.append(int(digits.replace(",", "")))
                except ValueError:
                    pass
            start = idx + len(marker)
    # Also handle "<n> GPU KV cache tokens" style lines.
    for line in text.splitlines():
        low = line.lower()
        if "gpu kv cache tokens" in low:
            buf = ""
            for ch in low:
                if ch.isdigit() or ch == ",":
                    buf += ch
                elif buf:
                    break
            if buf:
                try:
                    vals.append(int(buf.replace(",", "")))
                except ValueError:
                    pass
    return max(vals) if vals else 0


def count_oom_events(log_path: str) -> int:
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return 0
    n = 0
    for pat in ("OutOfMemoryError", "CUDA out of memory"):
        n += text.count(pat)
    return n


# ---------------------------------------------------------------------------
# Deterministic CPU stand-in backend (smoke only)
# ---------------------------------------------------------------------------

class _PrefixLRU:
    """Per-salt longest-common-prefix KV cache model."""

    def __init__(self, capacity_tokens: int = 100_000) -> None:
        self.capacity = max(2048, int(capacity_tokens))
        self.used: Dict[str, int] = {}
        self.items: Dict[str, "OrderedDict[str, int]"] = {}

    def touch(self, prompt: str, tokens: int, salt: str) -> int:
        cache = self.items.setdefault(salt, OrderedDict())
        cached = 0
        for old in cache.keys():
            n = 0
            limit = min(len(old), len(prompt))
            while n < limit and old[n] == prompt[n]:
                n += 1
            if n > 0:
                c = min(tokens, estimate_tokens(old[:n]))
                if c > cached:
                    cached = c
        key = prompt
        if key in cache:
            cache.move_to_end(key)
            return cached
        need = max(1, tokens - cached)
        while self.used.get(salt, 0) + need > self.capacity and cache:
            _, old_tok = cache.popitem(last=False)
            self.used[salt] = self.used.get(salt, 0) - old_tok
        cache[key] = tokens
        self.used[salt] = self.used.get(salt, 0) + tokens
        if len(cache) > 256:
            # Bound simulation memory while keeping recent prompts.
            while len(cache) > 192:
                _, old_tok = cache.popitem(last=False)
                self.used[salt] = self.used.get(salt, 0) - old_tok
        return cached


class SimulatedBackend:
    """Answer registry + deterministic cost model.  Never used for GPU claims."""

    name = "simulated-qwen2.5-7b-awq-cpu"
    is_real = False

    def __init__(self, concurrency: int = 6,
                 profile: Optional[Profile] = None) -> None:
        self.concurrency = max(1, int(concurrency))
        self.profile = profile or PROFILE_7B
        self.requests = 0
        self.request_errors = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0
        self.salt_supported = True
        self.last_error = ""
        self._lock = threading.Lock()
        self._sem = threading.BoundedSemaphore(max(16, self.concurrency))
        self._registry: Dict[Tuple[str, str], str] = {}
        self._registry_loose: Dict[Tuple[str, str, str], Optional[str]] = {}
        self._registry_semantic: Dict[Tuple[str, str], str] = {}
        self._registry_loose_semantic: Dict[Tuple[str, str, str], str] = {}
        self._registry_text: Dict[Tuple[str, str], Tuple[str, str]] = {}
        self._registry_info: Dict[Tuple[str, str, str], Tuple[str, str]] = {}
        self._cache = _PrefixLRU(self.profile.kv_cache_tokens)
        self._cache_lock = threading.Lock()
        self.sleep_scale = float(os.environ.get("LC10_SIM_SLEEP_SCALE", "0.0"))
        self.raw_log: List[Dict[str, Any]] = []
        self.raw_lock = threading.Lock()
        self.prom_hits = 0.0
        self.prom_queries = 0.0
        self.prom_available = True

    @staticmethod
    def text_key(text: str, text2: str, detail_text: str) -> str:
        return "\x1f".join((str(text), str(text2), str(detail_text)))

    @staticmethod
    def _info_str(text2: str, detail_text: str) -> str:
        def clean(v: Any) -> str:
            s = str(v if v is not None else "")
            return s.replace("\n", " ").replace("\r", " ").replace("||", "|").strip()
        ctx = clean(text2)
        det = clean(detail_text)
        return (ctx + "; " + det).strip("; ")
    def register_row(self, question: str, text: str, text2: str,
                     detail_text: str, label: str, semantic: str = "") -> None:
        key = (str(question), self.text_key(text, text2, detail_text))
        self._registry[key] = str(label)
        self._registry_info[(str(question), str(text),
                             self._info_str(text2, detail_text))] = (
            str(label), str(semantic))
        if semantic:
            self._registry_semantic[key] = str(semantic)
        loose = (str(question), str(text), str(text2))
        lab = str(label)
        if loose in self._registry_loose and self._registry_loose[loose] != lab:
            self._registry_loose[loose] = None
        else:
            self._registry_loose.setdefault(loose, lab)
        if semantic:
            self._registry_loose_semantic.setdefault(loose, str(semantic))
        tk = (str(question), str(text))
        if tk not in self._registry_text:
            self._registry_text[tk] = (str(label), str(semantic))

    def register_rows(self, question: str, rows: Sequence[Any]) -> None:
        for r in rows:
            self.register_row(question, getattr(r, "text", ""),
                              getattr(r, "text2", ""),
                              getattr(r, "detail_text", ""),
                              getattr(r, "label", ""),
                              getattr(r, "semantic_class", ""))

    def _parse_prompt(self, prompt: str) -> Dict[str, Any]:
        lines = str(prompt).splitlines()
        question = ""
        positive = ""
        allowed: List[str] = []
        rows: List[Dict[str, Any]] = []
        for line in lines:
            if line.startswith("Semantic label question: "):
                question = line[len("Semantic label question: "):].strip()
            elif line.startswith("Question: "):
                question = line[len("Question: "):].strip()
            elif line.startswith("Allowed labels: "):
                allowed = [x.strip() for x in
                           line[len("Allowed labels: "):].split(",") if x.strip()]
            elif line.startswith("Themes: "):
                themes = [x.strip() for x in
                          line[len("Themes: "):].split(",") if x.strip()]
                if themes:
                    built = []
                    for th in themes:
                        built.extend([f"{th}_high", f"{th}_low"])
                    allowed = built
            elif line.startswith("Positive label for flag rule: "):
                positive = line[len("Positive label for flag rule: "):].strip()
            elif 'flag = true iff (label == "' in line and not positive:
                tail = line.split('flag = true iff (label == "', 1)[1]
                positive = tail.split('"', 1)[0].strip()
            elif line.startswith("ROW "):
                parts = line.split(" || ")
                if not parts:
                    continue
                head = parts[0]
                rid = head.split("ROW ", 1)[1].strip() if "ROW " in head else ""
                row: Dict[str, Any] = {"rid": rid}
                for piece in parts[1:]:
                    if "=" in piece:
                        k, v = piece.split("=", 1)
                        row[k.strip()] = v.strip()
                if "priority" not in row and "priority_band" in row:
                    row["priority"] = ("4" if str(
                        row.get("priority_band", "")).strip().upper() == "HIGH"
                        else "2")
                rows.append(row)
        return {"question": question, "allowed": allowed,
                "positive": positive, "rows": rows}

    def _assess(self, parsed: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
        question = parsed["question"]
        allowed = parsed["allowed"] or ["yes", "no"]
        positive = parsed["positive"] or allowed[0]
        other = next((a for a in allowed if a != positive), allowed[0])
        out_rows: Dict[str, List[Any]] = {}
        for r in parsed["rows"]:
            key = (question, self.text_key(r.get("text", ""),
                                           r.get("context", ""),
                                           r.get("details", "")))
            rid_text = str(r.get("rid", "0"))
            fallback_pos = True
            if rid_text and rid_text.lstrip("-").isdigit():
                fallback_pos = int(rid_text.lstrip("-")) % 2 == 0
            try:
                priority = int(float(r.get("priority", "1")))
            except Exception:
                priority = 1
            status = str(r.get("status", "active")).strip().lower()
            loose_key = (question, str(r.get("text", "")),
                         str(r.get("context", "")))
            label = self._registry.get(key)
            sem = self._registry_semantic.get(key, "")
            if label is None and "info" in r:
                inf = self._registry_info.get(
                    (question, str(r.get("text", "")), str(r.get("info", ""))))
                if inf is not None:
                    label, sem = inf[0], (sem or inf[1])
            if label is None:
                loose = self._registry_loose.get(loose_key)
                if loose is not None:
                    label = loose
                sem = sem or self._registry_loose_semantic.get(loose_key, "")
            if label is None:
                tk = (question, str(r.get("text", "")))
                if tk in self._registry_text:
                    label, sem2 = self._registry_text[tk]
                    sem = sem or sem2
            if sem:
                cand = sem + ("_high" if priority >= 3 else "_low")
                if cand in allowed:
                    label = cand
            if label is None:
                label = positive if fallback_pos else other
            if label not in allowed:
                label = positive if str(label) == str(positive) else other
            flag = (label == positive and priority >= 3) or status == "critical"
            out_rows[str(r["rid"])] = [label, 1 if flag else 0]
        obj = {
            "rows": out_rows,
            "summary": f"Assessed {len(out_rows)} rows; flagged "
                       f"{sum(1 for v in out_rows.values() if v[1] == 1)}.",
        }
        text = json.dumps(obj, separators=(",", ":"))
        return obj, text

    def probe(self, req: ProbeRequest) -> ProbeResult:
        with self._sem:
            system = req.system or ""
            parsed = self._parse_prompt(req.prompt)
            obj, text = self._assess(parsed)
            if req.meta.get("expect_patch") or "Changed or inserted rows:" in req.prompt:
                # Keep only changed-row assessments as the patch response.
                pass
            pt = estimate_tokens(system) + estimate_tokens(req.prompt)
            salt = req.salt or "default"
            with self._cache_lock:
                cached = self._cache.touch(req.prompt, pt, salt)
            ct = max(8, estimate_tokens(text))
            lat = self.profile.latency_ms(pt, cached, ct)
            if self.sleep_scale > 0:
                time.sleep(max(0.0, lat * self.sleep_scale) / 1000.0)
            with self._lock:
                self.requests += 1
                self.prompt_tokens += pt
                self.completion_tokens += ct
                self.cached_tokens += cached
                self.prom_hits += float(cached)
                self.prom_queries += float(pt)
            self._append_raw(req, pt, ct, cached, lat, "")
            return ProbeResult(text=text, answer=text, prompt_tokens=pt,
                               completion_tokens=ct, cached_tokens=cached,
                               latency_ms=lat, raw_answer=text)

    def probe_stream(self, req: ProbeRequest) -> ProbeResult:
        """Simulated streaming call: splits cost-model latency into TTFT/decode."""
        res = self.probe(req)
        pt = int(res.prompt_tokens)
        cached = int(res.cached_tokens)
        uncached = max(0, pt - cached)
        prefill = (uncached * self.profile.prefill_ms_per_token
                   + cached * self.profile.cached_prefill_ms_per_token
                   + self.profile.call_overhead_ms)
        ttft = max(0.05, min(float(res.latency_ms), float(prefill)))
        res.ttft_ms = float(ttft)
        res.total_ms = float(res.latency_ms)
        res.streamed = True
        with self.raw_lock:
            if self.raw_log:
                self.raw_log[-1]["streamed"] = True
                self.raw_log[-1]["ttft_ms"] = float(ttft)
        return res

    def probe_many(self, reqs: Sequence[ProbeRequest]) -> List[ProbeResult]:
        if len(reqs) <= 1:
            return [self.probe(r) for r in reqs]
        workers = min(self.concurrency, len(reqs))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(self.probe, reqs))

    def _append_raw(self, req: ProbeRequest, pt: int, ct: int,
                    cached: int, lat: float, error: str,
                    extra: Optional[Dict[str, Any]] = None) -> None:
        h = hashlib.sha256()
        h.update(str(req.prompt).encode("utf-8", "replace"))
        rec = {
            "ts": time.time(), "method": str(req.meta.get("method", "")),
            "kind": str(req.kind), "task_id": str(req.meta.get("task_id", "")),
            "db_key": str(req.meta.get("db_key", "")),
            "salt": str(req.salt), "prompt_tokens": int(pt),
            "completion_tokens": int(ct), "cached_tokens": int(cached),
            "latency_ms": float(lat), "error": str(error)[:300],
            "prompt_chars": len(str(req.prompt)),
            "prompt_sha256": h.hexdigest()[:16],
        }
        if extra:
            rec.update(extra)
        with self.raw_lock:
            self.raw_log.append(rec)

    def raw_log_len(self) -> int:
        with self.raw_lock:
            return len(self.raw_log)

    def take_raw_log(self) -> List[Dict[str, Any]]:
        with self.raw_lock:
            out = list(self.raw_log)
            self.raw_log = []
        return out

    def prom_prefix_cache(self) -> Tuple[float, float]:
        with self._lock:
            return float(self.prom_hits), float(self.prom_queries)

    def prom_available(self) -> bool:
        return True

    def probe_salt(self) -> Dict[str, Any]:
        return {"cache_salt_supported": True, "model": self.name,
                "simulated": True}

    def stats(self) -> Dict[str, Any]:
        return {"name": self.name, "requests": self.requests,
                "request_errors": self.request_errors,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cached_tokens": self.cached_tokens,
                "cache_salt_supported": True, "simulated": True}

    def reset_stats(self) -> None:
        with self._lock:
            self.requests = self.request_errors = 0
            self.prompt_tokens = self.completion_tokens = self.cached_tokens = 0

    def stop(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Real vLLM server / backend
# ---------------------------------------------------------------------------

class VLLMServer:
    def __init__(self, run_dir: str, python_bin: Optional[str] = None,
                 port: Optional[int] = None,
                 gpu_util: Optional[float] = None,
                 max_model_len: Optional[int] = None,
                 model_variant: str = "7b",
                 reap_stale: bool = False) -> None:
        self.run_dir = run_dir
        self.python_bin = python_bin or sys.executable
        self.port = port
        self.proc: Optional[subprocess.Popen] = None
        self.base_url = ""
        self.model_id = ""
        self.model_path = ""
        self.model_variant = str(model_variant)
        self.reap_stale = bool(reap_stale)
        self.log_path = os.path.join(run_dir, "vllm.log")
        self.peak_used_mb = 0.0
        self.kv_cache_tokens_total = 0
        self._sampler: Optional[threading.Thread] = None
        self._stop_sampler = threading.Event()
        self.external = False
        self.gpu_util = float(gpu_util if gpu_util is not None
                              else os.environ.get("VLLM_GPU_UTIL", "0.78"))
        default_len = "6144" if str(model_variant).lower() in (
            "3b", "qwen3b", "qwen2.5-3b-instruct") else "8192"
        self.max_model_len = int(max_model_len if max_model_len is not None
                                 else os.environ.get("VLLM_MAX_MODEL_LEN", default_len))
        self.block_size = int(os.environ.get("VLLM_BLOCK_SIZE", "16"))

    def prom_metrics(self, timeout: float = 5.0) -> Dict[str, float]:
        if not self.base_url:
            return {}
        try:
            with urllib.request.urlopen(
                    self.base_url.rstrip("/") + "/metrics",
                    timeout=timeout) as resp:
                return parse_prometheus(resp.read().decode("utf-8", "replace"))
        except Exception:
            return {}

    def prom_prefix_counts(self) -> Tuple[float, float]:
        m = self.prom_metrics()
        hits = pick_prom_metric(m, "vllm:prefix_cache_hits_total",
                                "vllm:prefix_cache_hits")
        queries = pick_prom_metric(m, "vllm:prefix_cache_queries_total",
                                   "vllm:prefix_cache_queries")
        if hits is None or queries is None:
            return 0.0, 0.0
        return float(hits), float(queries)

    def _sample_loop(self) -> None:
        while not self._stop_sampler.is_set():
            _, used = gpu_memory_mb()
            self.peak_used_mb = max(self.peak_used_mb, used)
            self._stop_sampler.wait(0.4)

    def start(self, wait_s: float = 300.0) -> str:
        env_url = os.environ.get("VLLM_BASE_URL")
        if env_url:
            data = _http_json(env_url.rstrip("/") + "/v1/models", timeout=5.0)
            if not data or not data.get("data"):
                raise RuntimeError(f"VLLM_BASE_URL={env_url} is not healthy")
            self.base_url = env_url.rstrip("/")
            self.model_id = str(data["data"][0].get("id", "qwen"))
            self.external = True
            self.peak_used_mb = gpu_memory_mb()[1]
            return self.base_url
        model = find_model_path(self.model_variant)
        if model is None:
            raise RuntimeError(
                f"local model for variant {self.model_variant!r} not found; "
                "downloads are forbidden")
        vllm_bin = find_vllm_binary(self.python_bin)
        if vllm_bin is None:
            raise RuntimeError("vllm binary not found in the active environment")
        total_mb, used_before = gpu_memory_mb()
        if total_mb <= 0:
            raise RuntimeError("nvidia-smi unavailable; refusing to start a GPU server")
        reaped = []  # This release never reaps existing servers.
        total_mb, used_after = gpu_memory_mb()
        os.makedirs(self.run_dir, exist_ok=True)
        with open(os.path.join(self.run_dir, "gpu_cleanup.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"reaped_pids": reaped,
                       "gpu_used_mb_before": used_before,
                       "gpu_used_mb_after": used_after,
                       "gpu_total_mb": total_mb,
                       "stale_reaped": bool(reaped)}, f, indent=1)
            f.write("\n")
        print(f"[backend] GPU memory used before={used_before:.0f}MB "
              f"after_reap={used_after:.0f}MB total={total_mb:.0f}MB",
              file=sys.stderr)
        self.model_path = model
        self.port = self.port or _free_port(18000 + (os.getpid() % 1000))
        cmd = [
            vllm_bin, "serve", model,
            "--host", "127.0.0.1", "--port", str(self.port),
            "--served-model-name", "qwen",
            "--enable-prefix-caching",
            "--enable-prompt-tokens-details",
            "--block-size", str(self.block_size),
            "--gpu-memory-utilization", str(self.gpu_util),
            "--max-model-len", str(self.max_model_len),
            "--max-num-seqs", str(int(os.environ.get("VLLM_MAX_NUM_SEQS", "32"))),
            "--disable-log-requests",
        ]
        os.makedirs(self.run_dir, exist_ok=True)
        logf = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                     start_new_session=True, env=dict(os.environ))
        self._sampler = threading.Thread(target=self._sample_loop, daemon=True)
        self._sampler.start()
        base = f"http://127.0.0.1:{self.port}"
        t0 = time.time()
        while time.time() - t0 < wait_s:
            if self.proc.poll() is not None:
                raise RuntimeError("vLLM exited during startup\n" + self._log_tail())
            data = _http_json(base + "/v1/models", timeout=2.0)
            if data and data.get("data"):
                self.base_url = base
                self.model_id = str(data["data"][0].get("id", "qwen"))
                self.kv_cache_tokens_total = parse_kv_cache_tokens(self.log_path)
                if self.kv_cache_tokens_total <= 0:
                    for _ in range(20):
                        time.sleep(0.25)
                        self.kv_cache_tokens_total = parse_kv_cache_tokens(self.log_path)
                        if self.kv_cache_tokens_total > 0:
                            break
                return base
            time.sleep(1.0)
        self.stop()
        raise RuntimeError("vLLM did not become healthy within %.0fs" % wait_s)

    def _log_tail(self, n: int = 80) -> str:
        try:
            with open(self.log_path, "r", encoding="utf-8", errors="replace") as f:
                return "".join(f.readlines()[-n:])
        except OSError:
            return "<no vllm log>"

    def stop(self) -> bool:
        self._stop_sampler.set()
        if self._sampler is not None:
            self._sampler.join(timeout=2.0)
        if self.proc is None or self.external:
            return True
        if self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    self.proc.terminate()
                except Exception:
                    pass
            try:
                self.proc.wait(timeout=30.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=10.0)
                except Exception:
                    pass
        return self.proc.poll() is not None

    @property
    def peak_vram_gb(self) -> float:
        return self.peak_used_mb / 1024.0

    @property
    def model_basename(self) -> str:
        return os.path.basename(self.model_path.rstrip("/")) if self.model_path else ""


class VLLMBackend:
    name = "qwen2.5-7b-instruct-awq"
    is_real = True

    def __init__(self, server: VLLMServer, concurrency: int = 6,
                 timeout: float = 420.0) -> None:
        self.server = server
        self.base_url = server.base_url.rstrip("/")
        self.model = server.model_id
        self.timeout = timeout
        self.concurrency = max(1, int(concurrency))
        self.requests = 0
        self.request_errors = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0
        self.salt_supported = True
        self._lock = threading.Lock()
        self._sem = threading.BoundedSemaphore(max(16, self.concurrency))
        self.last_error = ""
        self.raw_log: List[Dict[str, Any]] = []
        self.raw_lock = threading.Lock()

    def probe_salt(self) -> Dict[str, Any]:
        req = ProbeRequest(prompt="Return the compact JSON object {\"ok\":true}.",
                           kind="full", max_tokens=16, temperature=0.0,
                           salt="lc10_salt_probe")
        res = self.probe(req)
        return {"cache_salt_supported": bool(self.salt_supported and res.ok),
                "base_url": self.base_url, "model": self.model,
                "probe_error": res.error[:300]}

    def probe_stream(self, req: ProbeRequest) -> ProbeResult:
        """Real streaming SSE request recording genuine TTFT vs decode latency."""
        system = req.system or (
            "You are a precise relational-database analyst. Follow the label "
            "question and flag rule exactly, and return only the requested "
            "compact JSON object.")
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": req.prompt},
            ],
            "max_tokens": int(max(8, req.max_tokens)),
            "temperature": float(req.temperature),
            "top_p": 1.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if req.salt:
            payload["cache_salt"] = req.salt
        data = json.dumps(payload).encode("utf-8")
        http_req = urllib.request.Request(
            self.base_url + "/v1/chat/completions", data=data,
            headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        first_token_t = 0.0
        chunks: List[str] = []
        pt = ct = cached = 0
        error = ""
        streamed = False
        try:
            with self._sem:
                try:
                    with urllib.request.urlopen(http_req, timeout=self.timeout) as resp:
                        for raw_line in resp:
                            line = raw_line.decode("utf-8", "replace").strip()
                            if not line or not line.startswith("data:"):
                                continue
                            payload_s = line[len("data:"):].strip()
                            if payload_s == "[DONE]":
                                break
                            try:
                                obj = json.loads(payload_s)
                            except Exception:
                                continue
                            usage = obj.get("usage")
                            if isinstance(usage, dict) and usage:
                                try:
                                    pt = int(usage.get("prompt_tokens") or pt)
                                    ct = int(usage.get("completion_tokens") or ct)
                                    det = usage.get("prompt_tokens_details") or {}
                                    cached = int(det.get("cached_tokens") or cached)
                                except Exception:
                                    pass
                            choices = obj.get("choices") or []
                            if choices:
                                delta = choices[0].get("delta") or {}
                                content = delta.get("content")
                                if content is None:
                                    content = choices[0].get("text")
                                if content:
                                    if first_token_t <= 0.0:
                                        first_token_t = time.perf_counter()
                                    chunks.append(str(content))
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
        finally:
            t_end = time.perf_counter()
        ttft_ms = ((first_token_t - t0) * 1000.0) if first_token_t > 0 else 0.0
        total_ms = (t_end - t0) * 1000.0
        text = "".join(chunks)
        if text:
            streamed = True
            if ct <= 0:
                ct = max(1, estimate_tokens(text))
        if error:
            with self._lock:
                self.requests += 1
                self.request_errors += 1
                self.last_error = error
            self._append_raw(req, 0, 0, 0, total_ms, error,
                             extra={"ttft_ms": ttft_ms, "streamed": streamed})
            return ProbeResult(error=error, latency_ms=total_ms,
                               ttft_ms=ttft_ms, total_ms=total_ms,
                               streamed=False)
        with self._lock:
            self.requests += 1
            self.prompt_tokens += pt
            self.completion_tokens += ct
            self.cached_tokens += cached
        self._append_raw(req, pt, ct, cached, total_ms, "",
                         extra={"ttft_ms": ttft_ms, "streamed": streamed})
        return ProbeResult(answer=text, text=text, latency_ms=total_ms,
                           prompt_tokens=pt, completion_tokens=ct,
                           cached_tokens=cached, raw_answer=text,
                           ttft_ms=ttft_ms, total_ms=total_ms,
                           streamed=streamed)

    def probe(self, req: ProbeRequest) -> ProbeResult:
        system = req.system or (
            "You are a precise relational-database analyst. Follow the label "
            "question and flag rule exactly, and return only the requested "
            "compact JSON object.")
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": req.prompt},
            ],
            "max_tokens": int(max(8, req.max_tokens)),
            "temperature": float(req.temperature),
            "top_p": 1.0,
        }
        if req.salt:
            payload["cache_salt"] = req.salt
        with self._sem:
            t0 = time.perf_counter()
            code, body = _http_post(self.base_url + "/v1/chat/completions",
                                    payload, timeout=self.timeout)
            if code in (400, 404, 422):
                fallback = {
                    "model": self.model,
                    "prompt": qwen_chat_prompt(req.prompt, system),
                    "max_tokens": int(max(8, req.max_tokens)),
                    "temperature": float(req.temperature),
                    "top_p": 1.0,
                }
                if req.salt:
                    fallback["cache_salt"] = req.salt
                code, body = _http_post(self.base_url + "/v1/completions",
                                        fallback, timeout=self.timeout)
            dt_ms = (time.perf_counter() - t0) * 1000.0
        if code == 400 and req.salt:
            self.salt_supported = False
        if code != 200 or not isinstance(body, dict) or not body.get("choices"):
            err = str(body.get("error", body))[:500] if isinstance(body, dict) else str(body)[:500]
            with self._lock:
                self.requests += 1
                self.request_errors += 1
                self.last_error = err
            self._append_raw(req, 0, 0, 0, dt_ms, err)
            return ProbeResult(error=err, latency_ms=dt_ms)
        choice = (body.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        text = str(msg.get("content", choice.get("text", "")))
        usage = body.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        cached = int(details.get("cached_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 1)
        with self._lock:
            self.requests += 1
            self.prompt_tokens += pt
            self.completion_tokens += ct
            self.cached_tokens += cached
        self._append_raw(req, pt, ct, cached, dt_ms, "")
        return ProbeResult(answer=text, text=text, latency_ms=dt_ms,
                           prompt_tokens=pt, completion_tokens=ct,
                           cached_tokens=cached, raw_answer=text)

    def _append_raw(self, req: ProbeRequest, pt: int, ct: int,
                    cached: int, lat: float, error: str,
                    extra: Optional[Dict[str, Any]] = None) -> None:
        h = hashlib.sha256()
        h.update(str(req.prompt).encode("utf-8", "replace"))
        rec = {
            "ts": time.time(), "method": str(req.meta.get("method", "")),
            "kind": str(req.kind), "task_id": str(req.meta.get("task_id", "")),
            "db_key": str(req.meta.get("db_key", "")),
            "salt": str(req.salt), "prompt_tokens": int(pt),
            "completion_tokens": int(ct), "cached_tokens": int(cached),
            "latency_ms": float(lat), "error": str(error)[:300],
            "prompt_chars": len(str(req.prompt)),
            "prompt_sha256": h.hexdigest()[:16],
        }
        if extra:
            rec.update(extra)
        with self.raw_lock:
            self.raw_log.append(rec)

    def take_raw_log(self) -> List[Dict[str, Any]]:
        with self.raw_lock:
            out = list(self.raw_log)
            self.raw_log = []
        return out

    def raw_log_len(self) -> int:
        with self.raw_lock:
            return len(self.raw_log)

    def prom_prefix_cache(self) -> Tuple[float, float]:
        try:
            return self.server.prom_prefix_counts()
        except Exception:
            return 0.0, 0.0

    def prom_available(self) -> bool:
        m = self.server.prom_metrics() if getattr(self, "server", None) else {}
        return any(k.startswith("vllm:prefix_cache") for k in m.keys())

    def probe_many(self, reqs: Sequence[ProbeRequest]) -> List[ProbeResult]:
        if len(reqs) <= 1:
            return [self.probe(r) for r in reqs]
        workers = min(self.concurrency, len(reqs))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(self.probe, reqs))

    def stats(self) -> Dict[str, Any]:
        return {"name": self.name, "requests": self.requests,
                "request_errors": self.request_errors,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cached_tokens": self.cached_tokens,
                "cache_salt_supported": bool(self.salt_supported),
                "simulated": False}

    def reset_stats(self) -> None:
        with self._lock:
            self.requests = self.request_errors = 0
            self.prompt_tokens = self.completion_tokens = self.cached_tokens = 0

    def stop(self) -> bool:
        return self.server.stop()


def make_backend(execution: str, run_dir: str, concurrency: int = 6,
                 model_variant: str = "7b") -> Any:
    if execution != "gpu":
        return SimulatedBackend(concurrency=concurrency)
    server = VLLMServer(run_dir, model_variant=model_variant)
    server.start(wait_s=float(os.environ.get("VLLM_GPU_WAIT_S", "300")))
    backend = VLLMBackend(server, concurrency=concurrency)
    probe = backend.probe_salt()
    if not probe.get("cache_salt_supported"):
        backend.stop()
        raise RuntimeError("stock vLLM rejected native cache_salt; refusing to run")
    return backend
