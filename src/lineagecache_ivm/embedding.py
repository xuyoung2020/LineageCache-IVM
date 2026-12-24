"""FP16 bge-small-en-v1.5 query embeddings and tau_sem calibration.

The real path loads the local FP16 checkpoint (the only auxiliary model; no
HF micro-proxy is ever loaded).  The CPU smoke path uses a deterministic
hashing embedder and is labelled simulated.
"""

from __future__ import annotations

import os
import threading
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .tfidf import words_of

BGE_CANDIDATES = (
    os.path.expanduser("~/models/bge-small-en-v1.5"),
    os.path.expanduser("~/bge-small-en-v1.5"),
)


class Embedder:
    def __init__(self, real: bool = False, device: str = "cuda") -> None:
        self.real = bool(real)
        self.device = device
        self.dim = 384
        self.model = None
        self.tokenizer = None
        self._lock = threading.RLock()
        self.encode_calls = 0
        self.encode_items = 0
        self.load_error = ""
        self.path = ""
        self.fp16 = False
        if self.real:
            self._load()

    def _load(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        path = os.environ.get("BGE_MODEL_PATH", "")
        if not path:
            for p in BGE_CANDIDATES:
                if os.path.isdir(p) and os.path.exists(os.path.join(p, "config.json")):
                    path = p
                    break
        if not path:
            raise RuntimeError("bge-small-en-v1.5 not found; downloads are forbidden")
        self.path = path
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True)
        self.model.eval()
        dev = self.device
        if dev.startswith("cuda") and not torch.cuda.is_available():
            dev = "cpu"
        self.device = dev
        self.model.to(dev)
        if dev.startswith("cuda"):
            self.model.half()
            self.fp16 = True
        self.dim = int(self.model.config.hidden_size)

    def _hash_embed(self, text: str) -> np.ndarray:
        v = np.zeros(512, dtype=np.float32)
        toks = words_of(text)
        for i, tok in enumerate(toks):
            h = 1469598103934665603
            for b in ("w:" + tok).encode("utf-8"):
                h ^= b
                h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
            v[h % 512] += 1.0
            if i + 1 < len(toks):
                h2 = 1469598103934665603
                for b in ("b:" + tok + "_" + toks[i + 1]).encode("utf-8"):
                    h2 ^= b
                    h2 = (h2 * 1099511628211) & 0xFFFFFFFFFFFFFFFF
                v[h2 % 512] += 0.35
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        with self._lock:
            self.encode_calls += 1
            self.encode_items += len(texts)
            if not self.real:
                if not texts:
                    return np.zeros((0, 512), dtype=np.float32)
                return np.stack([self._hash_embed(t) for t in texts])
            import torch
            with torch.no_grad():
                enc = self.tokenizer(list(texts), padding=True, truncation=True,
                                     max_length=256, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                out = self.model(**enc).last_hidden_state[:, 0, :]
                out = torch.nn.functional.normalize(out.float(), p=2, dim=1)
                return out.cpu().numpy().astype(np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    @property
    def name(self) -> str:
        return "bge-small-en-v1.5-fp16" if self.real else "hash-embed-fallback"

    def stats(self) -> Dict[str, object]:
        return {"name": self.name, "real": self.real, "dim": int(self.dim),
                "fp16": bool(self.fp16), "encode_calls": int(self.encode_calls),
                "encode_items": int(self.encode_items),
                "load_error": self.load_error, "path": self.path,
                "device": self.device,
                "estimated_vram_gb": 0.15 if self.real else 0.0}


def _normalize(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat
    return mat / np.maximum(1e-9, np.linalg.norm(mat, axis=1, keepdims=True))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def calibrate_tau_sem(embedder: Embedder, query_texts: Sequence[str],
                      spec_labels: Sequence[str],
                      target_collision: float = 0.02) -> Dict[str, object]:
    """Pick tau_sem separating within-spec paraphrases from cross-spec pairs."""
    n = len(query_texts)
    if n < 2:
        return {"tau": 0.95, "cross_cohort_collision": 1.0, "same_recall": 0.0,
                "n_pairs": 0, "n_same": 0, "n_diff": 0,
                "same_min": 0.0, "cross_max": 0.0,
                "separability_margin": 0.0, "calibration_seed": 41}
    emb = _normalize(embedder.encode(list(query_texts)))
    sim = emb @ emb.T
    same: List[float] = []
    diff: List[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            if str(spec_labels[i]) == str(spec_labels[j]):
                same.append(float(sim[i, j]))
            else:
                diff.append(float(sim[i, j]))
    same_a = np.asarray(same or [0.0], dtype=np.float64)
    diff_a = np.asarray(diff or [0.0], dtype=np.float64)
    same_min = float(same_a.min())
    cross_max = float(diff_a.max())
    margin = same_min - cross_max
    if same and diff and margin > 1e-6:
        tau = round((same_min + cross_max) / 2.0, 4)
        tau = max(0.50, min(0.999, tau))
    else:
        best_score = -1e9
        tau = 0.95
        for k in range(50):
            cand = round(0.75 + 0.005 * k, 4)
            if k == 49:
                cand = 0.999
            coll = float((diff_a >= cand).mean())
            rec = float((same_a >= cand).mean())
            score = rec - 3.0 * coll
            if coll <= target_collision and score > best_score:
                best_score = score
                tau = cand
    collision = float((diff_a >= tau).mean())
    recall = float((same_a >= tau).mean())
    return {
        "tau": float(tau),
        "cross_cohort_collision": round(collision, 4),
        "same_recall": round(recall, 4),
        "same_min": round(same_min, 4),
        "cross_max": round(cross_max, 4),
        "separability_margin": round(margin, 4),
        "same_mean": round(float(same_a.mean()), 4),
        "diff_mean": round(float(diff_a.mean()), 4),
        "n_pairs": int(len(same) + len(diff)),
        "n_same": int(len(same)),
        "n_diff": int(len(diff)),
        "calibration_seed": 41,
        "target_collision": float(target_collision),
    }
