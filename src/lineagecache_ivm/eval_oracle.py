"""Offline scoring, oracle agreement and staleness verdicts.

Hidden gold labels only live on this offline evaluation side.  Accuracy is
row-level over each task's current row assessments (both semantic label and
operational flag must match gold); oracle agreement is exact structural
output match against the fresh 7B oracle; staleness is a state-reuse verdict
against a cache-free recomputation, never merely an accuracy error.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .prompts import structural_signature


def row_truth_accuracy(output: Dict[str, Any],
                       gold_output: Dict[str, Any]) -> float:
    gold_rows = gold_output.get("row_assessments", {}) if gold_output else {}
    pred_rows = output.get("row_assessments", {}) if output else {}
    if not gold_rows:
        return 0.0
    correct = 0
    n = 0
    for rid, g in gold_rows.items():
        n += 1
        p = pred_rows.get(str(rid))
        if not isinstance(p, dict):
            continue
        if (str(p.get("label", "")) == str(g.get("label", "")) and
                bool(p.get("flag", False)) == bool(g.get("flag", False))):
            correct += 1
    return float(correct) / float(max(1, n))


def task_accuracy_from_outcomes(outcome_outputs: Sequence[Dict[str, Any]],
                                gold_outputs: Sequence[Dict[str, Any]]) -> float:
    if not outcome_outputs:
        return 0.0
    vals = []
    for out, gold in zip(outcome_outputs, gold_outputs):
        gold_rows = gold.get("row_assessments", {}) if gold else {}
        pred_rows = out.get("row_assessments", {}) if out else {}
        if not gold_rows:
            vals.append(0.0)
            continue
        correct = 0
        for rid, g in gold_rows.items():
            p = pred_rows.get(str(rid))
            if isinstance(p, dict) and \
                    str(p.get("label", "")) == str(g.get("label", "")) and \
                    bool(p.get("flag", False)) == bool(g.get("flag", False)):
                correct += 1
        vals.append(correct / len(gold_rows))
    return float(sum(vals) / len(vals))


def oracle_agreement(output: Dict[str, Any],
                     oracle_output: Dict[str, Any]) -> float:
    if not isinstance(output, dict) or not isinstance(oracle_output, dict):
        return 0.0
    return 1.0 if structural_signature(output) == structural_signature(
        oracle_output) else 0.0


def structural_eq(a: Optional[Dict[str, Any]],
                  b: Optional[Dict[str, Any]]) -> bool:
    if a is None or b is None:
        return False
    return structural_signature(a) == structural_signature(b)


def stale_reuse_verdict(pre: Optional[Dict[str, Any]],
                        post: Optional[Dict[str, Any]],
                        fresh: Optional[Dict[str, Any]]) -> int:
    """Return 1 iff post is a stale cache reuse of pre vs fresh recompute.

    (pre=5, post=5, fresh=6) -> 1 (stale reuse)
    (pre=5, post=6, fresh=7) -> 0 (recomputed, even if inaccurate)
    (pre=5, post=5, fresh=5) -> 0 (mutation does not change the answer)
    """
    if pre is None or post is None or fresh is None:
        return 0
    sp = structural_signature(pre)
    sq = structural_signature(post)
    sf = structural_signature(fresh)
    return int(sq == sp and sf != sp)


def delta_pp(a: float, b: float) -> float:
    return 100.0 * (float(a) - float(b))


def accuracy_delta_from_outputs(outputs: Sequence[Dict[str, Any]],
                                oracle_outputs: Sequence[Dict[str, Any]],
                                gold_outputs: Sequence[Dict[str, Any]]
                                ) -> float:
    """Row-level truth accuracy of a method minus that of the fresh oracle."""
    if not outputs:
        return 0.0
    method_acc = task_accuracy_from_outcomes(outputs, gold_outputs)
    oracle_acc = task_accuracy_from_outcomes(oracle_outputs, gold_outputs)
    return delta_pp(method_acc, oracle_acc)


def subsequence_max_abs(values: Sequence[float]) -> float:
    return float(max((abs(float(v)) for v in values), default=0.0))


def label_accuracy_from_outcomes(outcome_outputs: Sequence[Dict[str, Any]],
                                 gold_outputs: Sequence[Dict[str, Any]]) -> float:
    n = 0
    correct = 0
    for out, gold in zip(outcome_outputs, gold_outputs):
        grows = gold.get("row_assessments", {}) if gold else {}
        prows = out.get("row_assessments", {}) if out else {}
        for rid, g in grows.items():
            n += 1
            p = prows.get(str(rid))
            if isinstance(p, dict) and str(p.get("label", "")) == str(g.get("label", "")):
                correct += 1
    return float(correct) / float(max(1, n))


def macro_f1_from_outputs(outcome_outputs: Sequence[Dict[str, Any]],
                          gold_outputs: Sequence[Dict[str, Any]],
                          allowed_labels: Sequence[str]) -> float:
    labels = [str(x) for x in allowed_labels]
    gold_flat: list = []
    pred_flat: list = []
    for out, gold in zip(outcome_outputs, gold_outputs):
        grows = gold.get("row_assessments", {}) if gold else {}
        prows = out.get("row_assessments", {}) if out else {}
        for rid, g in grows.items():
            gold_flat.append(str(g.get("label", "")))
            p = prows.get(str(rid))
            pred_flat.append(str(p.get("label", "")) if isinstance(p, dict) else "")
    if not gold_flat:
        return 0.0
    f1s = []
    for lab in labels:
        tp = sum(1 for p, g in zip(pred_flat, gold_flat)
                 if p == lab and g == lab)
        fp = sum(1 for p, g in zip(pred_flat, gold_flat)
                 if p == lab and g != lab)
        fn = sum(1 for p, g in zip(pred_flat, gold_flat)
                 if p != lab and g == lab)
        prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)
    return float(sum(f1s) / max(1, len(f1s)))


def per_db_label_metrics(outcomes: Sequence[Any],
                         gold_outputs: Sequence[Dict[str, Any]],
                         allowed_by_db: Dict[str, Sequence[str]]
                         ) -> Dict[str, Dict[str, float]]:
    by_db: Dict[str, list] = {}
    for o, g in zip(outcomes, gold_outputs):
        by_db.setdefault(str(o.db_key), []).append((o, g))
    out: Dict[str, Dict[str, float]] = {}
    for db, pairs in by_db.items():
        outs = [p[0] for p in pairs]
        gs = [p[1] for p in pairs]
        out[db] = {
            "truth_accuracy": task_accuracy_from_outcomes(
                [o.output for o in outs], gs),
            "label_accuracy": label_accuracy_from_outcomes(
                [o.output for o in outs], gs),
            "macro_f1": macro_f1_from_outputs(
                [o.output for o in outs], gs,
                allowed_by_db.get(db, ())),
            "n_tasks": float(len(outs)),
        }
    return out


# ---------------------------------------------------------------------------
# Round-3 pure semantic subtask metrics (theme-only, 2-class) alongside the
# 4-class composed label/flag metrics.
# ---------------------------------------------------------------------------

def semantic_theme(label: Any) -> str:
    s = str(label or "").strip().lower()
    for suf in ("_high", "_low"):
        if s.endswith(suf):
            return s[:-len(suf)]
    return s


def semantic_accuracy_from_outcomes(outcome_outputs: Sequence[Dict[str, Any]],
                                    gold_outputs: Sequence[Dict[str, Any]]) -> float:
    n = 0
    correct = 0
    for out, gold in zip(outcome_outputs, gold_outputs):
        grows = gold.get("row_assessments", {}) if gold else {}
        prows = out.get("row_assessments", {}) if out else {}
        for rid, g in grows.items():
            n += 1
            p = prows.get(str(rid))
            if isinstance(p, dict) and \
                    semantic_theme(p.get("label", "")) == \
                    semantic_theme(g.get("label", "")) and \
                    str(p.get("label", "")):
                correct += 1
    return float(correct) / float(max(1, n))


def semantic_macro_f1_from_outputs(outcome_outputs: Sequence[Dict[str, Any]],
                                   gold_outputs: Sequence[Dict[str, Any]],
                                   themes: Sequence[str]) -> float:
    labels = [str(x).lower() for x in themes]
    gold_flat: list = []
    pred_flat: list = []
    for out, gold in zip(outcome_outputs, gold_outputs):
        grows = gold.get("row_assessments", {}) if gold else {}
        prows = out.get("row_assessments", {}) if out else {}
        for rid, g in grows.items():
            gold_flat.append(semantic_theme(g.get("label", "")))
            p = prows.get(str(rid))
            pred_flat.append(semantic_theme(p.get("label", ""))
                             if isinstance(p, dict) else "")
    if not gold_flat:
        return 0.0
    f1s = []
    for lab in labels:
        tp = sum(1 for p, g in zip(pred_flat, gold_flat)
                 if p == lab and g == lab)
        fp = sum(1 for p, g in zip(pred_flat, gold_flat)
                 if p == lab and g != lab)
        fn = sum(1 for p, g in zip(pred_flat, gold_flat)
                 if p != lab and g == lab)
        prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)
    return float(sum(f1s) / max(1, len(f1s)))
