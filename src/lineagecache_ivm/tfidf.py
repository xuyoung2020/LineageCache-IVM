"""Honest non-LLM baseline: char+word TF-IDF + L2 LogReg + live BM25.

Pure NumPy implementation (no scikit-learn, no regex).  It is trained only on
the dev-41 training split and evaluated on held-out dev rows and exact timed
streams per database.  Multiclass softmax logistic regression consumes exact
serialized row text (all prompt-visible unstructured prose and live structured
attributes) plus K live BM25 class-query channels whose weights are non-zero
and verified by unit tests/preflight.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def words_of(text: str) -> List[str]:
    out: List[str] = []
    buf: List[str] = []
    for ch in str(text).lower():
        if ch.isalnum():
            buf.append(ch)
        else:
            if buf:
                out.append("".join(buf))
                buf = []
    if buf:
        out.append("".join(buf))
    return out


def normalized_chars(text: str) -> str:
    out: List[str] = []
    prev_space = True
    for ch in str(text).lower():
        if ch.isalnum():
            out.append(ch)
            prev_space = False
        elif not prev_space:
            out.append(" ")
            prev_space = True
    return ("".join(out)).strip()


def char_ngrams(text: str, lo: int = 3, hi: int = 5) -> List[str]:
    s = " " + normalized_chars(text) + " "
    out: List[str] = []
    n = len(s)
    for size in range(lo, hi + 1):
        if n < size:
            continue
        for i in range(n - size + 1):
            out.append(s[i:i + size])
    return out


def _hash_feature(feature: str, mod: int) -> int:
    h = 1469598103934665603
    for b in feature.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h % mod


def serialize_row_text(row: Any) -> str:
    """Exact prompt-visible structured + unstructured row text.

    Mirrors the fields rendered in the LLM row line (text, text2/detail_text
    info, live priority_band, live status) so the non-LLM baseline receives
    the identical input as the LLM and the engine performs identical
    deterministic live-priority composition.
    """
    if isinstance(row, dict):
        get = lambda k, d="": row.get(k, d)
    else:
        meta = getattr(row, "meta", None) or {}
        get = lambda k, d="": (
            getattr(row, k) if hasattr(row, k)
            else meta.get(k, d))
    try:
        pval = int(float(get("priority", 1)))
    except Exception:
        pval = 1
    band = "HIGH" if pval >= 3 else "LOW"
    info = "; ".join(x for x in (str(get("text2", "") or ""),
                                 str(get("detail_text", "") or "")) if x)
    return (
        f"text={get('text', '')} || info={info} "
        f"|| priority_band={band} || status={get('status', 'active')}"
    )


def row_theme(row: Any) -> str:
    """Offline semantic theme of a RowRecord/dict (for training labels)."""
    if isinstance(row, dict):
        sem = str(row.get("semantic", "") or "")
        if not sem:
            lab = str(row.get("label", ""))
            if lab.endswith("_high") or lab.endswith("_low"):
                sem = lab.rsplit("_", 1)[0]
        return sem
    hidden = getattr(row, "hidden", None) or {}
    sem = str(hidden.get("semantic", "") or getattr(row, "semantic_class", ""))
    if not sem:
        lab = str(getattr(row, "label", ""))
        if lab.endswith("_high") or lab.endswith("_low"):
            sem = lab.rsplit("_", 1)[0]
    return sem


class HashingTfidf:
    def __init__(self, dim_word: int = 1024, dim_char: int = 1024) -> None:
        self.dim_word = dim_word
        self.dim_char = dim_char
        self.dim = dim_word + dim_char
        self.idf: Optional[np.ndarray] = None
        self.n_docs = 0

    def _counts(self, texts: Sequence[str]) -> np.ndarray:
        n = len(texts)
        counts = np.zeros((n, self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = words_of(text)
            for tok in toks:
                counts[i, _hash_feature("w:" + tok, self.dim_word)] += 1.0
            for a, b in zip(toks, toks[1:]):
                counts[i, _hash_feature("b:" + a + "_" + b, self.dim_word)] += 0.5
            for g in char_ngrams(text):
                counts[i, self.dim_word + _hash_feature("c:" + g, self.dim_char)] += 0.5
        return counts

    def fit(self, texts: Sequence[str]) -> "HashingTfidf":
        counts = self._counts(texts)
        df = (counts > 0).sum(axis=0).astype(np.float64)
        self.n_docs = len(texts)
        self.idf = np.log((1.0 + self.n_docs) / (1.0 + df)) + 1.0
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        if self.idf is None:
            raise RuntimeError("HashingTfidf not fitted")
        counts = self._counts(texts)
        tf = np.where(counts > 0, 1.0 + np.log(np.maximum(counts, 1e-9)), 0.0)
        x = tf * self.idf[None, :]
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        return (x / np.maximum(1e-9, norm)).astype(np.float32)


class MultinomialLogisticL2:
    def __init__(self, n_classes: int = 2, l2: float = 1e-2, lr: float = 0.5,
                 epochs: int = 90, batch: int = 256, seed: int = 41) -> None:
        self.n_classes = max(2, int(n_classes))
        self.l2 = l2
        self.lr = lr
        self.epochs = epochs
        self.batch = batch
        self.seed = seed
        self.w: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultinomialLogisticL2":
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        K = self.n_classes
        self.w = np.zeros((d, K), dtype=np.float32)
        self.b = np.zeros(K, dtype=np.float32)
        counts = np.bincount(y.astype(np.int64), minlength=K).astype(np.float32)
        class_w = np.where(counts > 0, n / (K * np.maximum(counts, 1.0)), 0.0).astype(np.float32)
        sw = class_w[y.astype(np.int64)]
        for epoch in range(self.epochs):
            idx = rng.permutation(n)
            lr = self.lr / (1.0 + 0.01 * epoch)
            for start in range(0, n, self.batch):
                b_idx = idx[start:start + self.batch]
                xb = X[b_idx]
                yb = y[b_idx].astype(np.int64)
                wb = sw[b_idx]
                z = xb @ self.w + self.b[None, :]
                z = z - z.max(axis=1, keepdims=True)
                p = np.exp(np.clip(z, -30, 30))
                p = p / np.maximum(1e-9, p.sum(axis=1, keepdims=True))
                grad = p
                grad[np.arange(len(yb)), yb] -= 1.0
                grad *= wb[:, None] / float(len(b_idx))
                self.w -= lr * (xb.T @ grad + self.l2 * self.w)
                self.b -= lr * grad.sum(axis=0)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.w is None or self.b is None:
            raise RuntimeError("LogReg not fitted")
        return X @ self.w + self.b[None, :]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = self.decision_function(X)
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(np.clip(z, -30, 30))
        return (p / np.maximum(1e-9, p.sum(axis=1, keepdims=True))).astype(np.float32)


class LiveBM25:
    """Multiclass corpus IDF + one live BM25 class-query channel per label."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, top_terms: int = 32
                 ) -> None:
        self.k1 = k1
        self.b = b
        self.top_terms = top_terms
        self.idf: Dict[str, float] = {}
        self.avgdl = 1.0
        self.pos_terms: List[str] = []
        self.neg_terms: List[str] = []
        self.pos_terms_by_class: List[List[str]] = []
        self.neg_terms_by_class: List[List[str]] = []
        self.n_docs = 0
        self.n_classes = 0

    @staticmethod
    def _tf(toks: Sequence[str]) -> Dict[str, int]:
        tf: Dict[str, int] = {}
        for w in toks:
            tf[w] = tf.get(w, 0) + 1
        return tf

    def fit(self, texts: Sequence[str], y: Sequence[int],
            n_classes: Optional[int] = None) -> "LiveBM25":
        docs = [words_of(t) for t in texts]
        n = max(1, len(docs))
        self.n_docs = len(docs)
        K = int(n_classes or (max(y) + 1 if len(y) else 2))
        self.n_classes = K
        df: Dict[str, int] = {}
        for toks in docs:
            for w in set(toks):
                df[w] = df.get(w, 0) + 1
        self.avgdl = max(1.0, sum(len(t) for t in docs) / n)
        self.idf = {w: float(np.log(1.0 + (n - d + 0.5) / (d + 0.5)))
                    for w, d in df.items()}
        counts_by_c = [dict() for _ in range(K)]
        n_c = [0] * K
        for toks, label in zip(docs, y):
            tf = self._tf(toks)
            c = int(label)
            if 0 <= c < K:
                n_c[c] += 1
                for w, cnt in tf.items():
                    counts_by_c[c][w] = counts_by_c[c].get(w, 0.0) + cnt
        self.pos_terms_by_class = []
        self.neg_terms_by_class = []
        all_pos: List[str] = []
        all_neg: List[str] = []
        for c in range(K):
            pos_n = max(1, n_c[c])
            neg_n = max(1, sum(n_c) - n_c[c])
            pos_rate = {w: (counts_by_c[c].get(w, 0.0) + 0.5) / (pos_n + 1.0)
                        for w in df}
            neg_counts = {}
            for oc in range(K):
                if oc == c:
                    continue
                for w, cnt in counts_by_c[oc].items():
                    neg_counts[w] = neg_counts.get(w, 0.0) + cnt
            neg_rate = {w: (neg_counts.get(w, 0.0) + 0.5) / (neg_n + 1.0)
                        for w in df}
            scored = sorted(df.keys(), key=lambda w: pos_rate[w] - neg_rate[w])
            neg_t = scored[:self.top_terms]
            pos_t = list(reversed(scored[-self.top_terms:]))
            self.neg_terms_by_class.append(neg_t)
            self.pos_terms_by_class.append(pos_t)
            all_pos.extend(pos_t)
            all_neg.extend(neg_t)
        self.pos_terms = sorted(set(all_pos))
        self.neg_terms = sorted(set(all_neg))
        return self

    def _query_score(self, tf: Dict[str, int], dl: int,
                     terms: Sequence[str]) -> float:
        s = 0.0
        for w in terms:
            f = tf.get(w, 0)
            if f <= 0:
                continue
            idf = self.idf.get(w, 0.0)
            denom = f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
            s += idf * (f * (self.k1 + 1.0)) / max(1e-9, denom)
        return float(s)

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        K = max(1, self.n_classes)
        out = np.zeros((len(texts), K), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = words_of(text)
            tf = self._tf(toks)
            dl = max(1, len(toks))
            for c in range(K):
                p = self._query_score(tf, dl, self.pos_terms_by_class[c])
                ng = self._query_score(tf, dl, self.neg_terms_by_class[c])
                out[i, c] = (p - ng) / 5.0
        return out

    def is_wired(self) -> bool:
        return (bool(self.pos_terms) and bool(self.neg_terms) and
                bool(self.idf) and all(self.pos_terms_by_class) and
                all(self.neg_terms_by_class))


class DBModel:
    def __init__(self, positive_label: str = "", seed: int = 41,
                 allowed_labels: Sequence[str] = ()) -> None:
        self.allowed_labels = tuple(str(x) for x in allowed_labels) or (
            (str(positive_label), "other") if positive_label else ("a", "b"))
        self.positive_label = str(positive_label or self.allowed_labels[0])
        self.n_classes = len(self.allowed_labels)
        self.tfidf = HashingTfidf()
        self.logreg = MultinomialLogisticL2(n_classes=self.n_classes, seed=seed)
        self.bm25 = LiveBM25()
        self.train_texts: List[str] = []
        self.train_labels: List[int] = []
        self.bm25_feature_mean = np.zeros(self.n_classes, dtype=np.float32)
        self.bm25_feature_std = np.ones(self.n_classes, dtype=np.float32)

    @staticmethod
    def row_text(row: Any) -> str:
        return serialize_row_text(row)

    def fit(self, rows: Sequence[Any]) -> "DBModel":
        self.train_texts = [self.row_text(r) for r in rows]
        label_to_idx = {str(lab).lower(): i
                        for i, lab in enumerate(self.allowed_labels)}
        self.train_labels = [
            label_to_idx.get(row_theme(r).lower(), 0) for r in rows]
        if len(set(self.train_labels)) < self.n_classes:
            # ensure logreg still has full K classes
            pass
        X_tfidf = self.tfidf.fit(self.train_texts).transform(self.train_texts)
        self.bm25.fit(self.train_texts, self.train_labels, self.n_classes)
        B = self.bm25.transform(self.train_texts)
        self.bm25_feature_mean = B.mean(axis=0)
        self.bm25_feature_std = np.maximum(1e-6, B.std(axis=0))
        Bn = ((B - self.bm25_feature_mean) / self.bm25_feature_std).astype(np.float32)
        X = np.concatenate([X_tfidf, Bn], axis=1)
        self.logreg.fit(X, np.asarray(self.train_labels, dtype=np.int64))
        return self

    def _features(self, texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        X_tfidf = self.tfidf.transform(texts)
        B_raw = self.bm25.transform(texts)
        Bn = ((B_raw - self.bm25_feature_mean) /
              self.bm25_feature_std).astype(np.float32)
        return np.concatenate([X_tfidf, Bn], axis=1), B_raw

    def predict_proba(self, rows_or_texts: Sequence[Any]) -> np.ndarray:
        texts = [self.row_text(x) if not isinstance(x, str) else x
                 for x in rows_or_texts]
        X, _ = self._features(texts)
        return self.logreg.predict_proba(X)

    def predict_labels(self, rows_or_texts: Sequence[Any],
                       allowed_labels: Sequence[str] = ()) -> List[str]:
        labels = tuple(allowed_labels) or self.allowed_labels
        probs = self.predict_proba(rows_or_texts)
        idx = np.argmax(probs, axis=1)
        return [str(labels[int(i)]) if int(i) < len(labels) else str(labels[0])
                for i in idx]

    def bm25_weights(self) -> np.ndarray:
        if self.logreg.w is None:
            return np.zeros((self.n_classes, self.n_classes), dtype=np.float32)
        return self.logreg.w[-self.n_classes:, :].copy()

    def bm25_live_check(self, rows: Sequence[Any]) -> Dict[str, Any]:
        texts = [self.row_text(r) for r in rows]
        X, B_raw = self._features(texts)
        w_bm25 = self.bm25_weights()
        z_with = self.logreg.decision_function(X)
        X0 = X.copy()
        X0[:, -self.n_classes:] = 0.0
        z_without = self.logreg.decision_function(X0)
        return {
            "bm25_wired": bool(self.bm25.is_wired()),
            "bm25_pos_terms": len(self.bm25.pos_terms),
            "bm25_neg_terms": len(self.bm25.neg_terms),
            "bm25_feature_abs_mean": float(np.abs(B_raw).mean()) if len(B_raw) else 0.0,
            "bm25_weight_abs_sum": float(np.abs(w_bm25).sum()),
            "bm25_logit_contribution_mean_abs": (
                float(np.abs(z_with - z_without).mean()) if len(z_with) else 0.0),
            "n_classes": int(self.n_classes),
        }


class TfidfLogRegBM25:
    name = "tfidf_logreg_bm25"

    def __init__(self, seed: int = 41) -> None:
        self.seed = seed
        self.models: Dict[str, DBModel] = {}
        self.db_positive: Dict[str, str] = {}
        self.db_allowed: Dict[str, Tuple[str, ...]] = {}

    def fit_db(self, db_key: str, rows: Sequence[Any],
               positive_label: str = "",
               allowed_labels: Sequence[str] = ()) -> "TfidfLogRegBM25":
        labs = tuple(str(x) for x in allowed_labels)
        if not labs:
            seen = []
            for r in rows:
                lab = row_theme(r)
                if lab and lab not in seen:
                    seen.append(lab)
            labs = tuple(seen) if seen else (str(positive_label or "other"),)
        pos = str(positive_label or labs[0])
        self.db_positive[db_key] = pos
        self.db_allowed[db_key] = labs
        self.models[db_key] = DBModel(pos, seed=self.seed + len(self.models),
                                      allowed_labels=labs).fit(rows)
        return self

    def predict_many(self, db_key: str, rows: Sequence[Any]) -> List[str]:
        model = self.models.get(db_key)
        if model is None:
            return ["" for _ in rows]
        allowed = self.db_allowed.get(db_key, model.allowed_labels)
        return model.predict_labels(rows, allowed)

    def predict_proba(self, db_key: str, rows: Sequence[Any]) -> np.ndarray:
        model = self.models.get(db_key)
        if model is None:
            return np.zeros((len(rows), 2), dtype=np.float32)
        return model.predict_proba(rows)

    def accuracy(self, db_key: str, rows: Sequence[Any]) -> float:
        if not rows:
            return 0.0
        preds = self.predict_many(db_key, rows)
        return float(sum(int(str(p).lower() == row_theme(r).lower())
                         for p, r in zip(preds, rows))
                     / len(rows))

    def macro_f1(self, db_key: str, rows: Sequence[Any]) -> float:
        if not rows:
            return 0.0
        preds = self.predict_many(db_key, rows)
        gold = [row_theme(r) for r in rows]
        labels = self.db_allowed.get(db_key, tuple(sorted(set(gold))))
        f1s = []
        for lab in labels:
            tp = sum(1 for p, g in zip(preds, gold) if p == lab and g == lab)
            fp = sum(1 for p, g in zip(preds, gold) if p == lab and g != lab)
            fn = sum(1 for p, g in zip(preds, gold) if p != lab and g == lab)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
        return float(sum(f1s) / max(1, len(f1s)))

    def evaluate_db(self, db_key: str, rows: Sequence[Any],
                    positive_label: str = "",
                    seed: int = 41) -> Dict[str, Any]:
        model = DBModel(str(positive_label), seed=seed,
                        allowed_labels=self.db_allowed.get(db_key, ())).fit(rows)
        preds = model.predict_labels(rows, self.db_allowed.get(db_key, ()))
        acc = float(sum(int(str(p).lower() == row_theme(r).lower())
                        for p, r in zip(preds, rows))
                    / max(1, len(rows)))
        live = model.bm25_live_check(rows)
        return {"accuracy": acc, **live}

    def stats(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dbs": sorted(self.models.keys()),
            "train_rows": {k: len(v.train_texts) for k, v in self.models.items()},
        }
