"""Evaluation metrics. Pure numpy, no scikit-learn needed."""

from __future__ import annotations

import numpy as np


def binary_report(y_true, y_score, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score, np.float64)
    p = (s >= threshold).astype(int)
    tp = int(((p == 1) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    div = lambda a, b: float(a / b) if b else float("nan")
    sens, spec, ppv = div(tp, tp + fn), div(tn, tn + fp), div(tp, tp + fp)
    return {
        "n": int(len(y)), "positives": int(y.sum()), "threshold": threshold,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": div(tp + tn, len(y)),
        "sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": div(tn, tn + fn),
        "f1": div(2 * ppv * sens, ppv + sens) if not np.isnan(ppv + sens) else float("nan"),
        "auc": roc_auc(y, s),
    }


def roc_auc(y_true, y_score) -> float:
    """Mann-Whitney U formulation, ties counted as half."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score, np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):  # average ranks for ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def threshold_for_sensitivity(y_true, y_score, target: float = 0.95) -> float:
    """Highest threshold that still reaches the target sensitivity (screening operating point)."""
    y = np.asarray(y_true).astype(int)
    pos = np.sort(np.asarray(y_score, np.float64)[y == 1])
    if len(pos) == 0:
        return 0.5
    k = int(np.floor((1 - target) * len(pos)))
    return float(pos[min(k, len(pos) - 1)])


def confusion(y_true, y_pred, labels) -> np.ndarray:
    idx = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), int)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            m[idx[t], idx[p]] += 1
    return m


def multiclass_report(y_true, y_pred, labels) -> dict:
    m = confusion(y_true, y_pred, labels)
    per = {}
    for i, l in enumerate(labels):
        tp, fn, fp = m[i, i], m[i].sum() - m[i, i], m[:, i].sum() - m[i, i]
        rec = tp / (tp + fn) if tp + fn else float("nan")
        prec = tp / (tp + fp) if tp + fp else float("nan")
        per[l] = {"support": int(m[i].sum()), "recall": float(rec), "precision": float(prec)}
    n = m.sum()
    return {"n": int(n), "accuracy": float(np.trace(m) / n) if n else float("nan"),
            "macro_recall": float(np.nanmean([v["recall"] for v in per.values()])) if per else float("nan"),
            "quadratic_kappa": weighted_kappa(m), "per_class": per,
            "labels": list(labels), "confusion": m.tolist()}


def weighted_kappa(m: np.ndarray) -> float:
    """Quadratic-weighted Cohen's kappa; suits ordered labels like wound stages."""
    m = np.asarray(m, np.float64)
    n = m.sum()
    k = len(m)
    if n == 0 or k < 2:
        return float("nan")
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    expected = np.outer(m.sum(1), m.sum(0)) / n
    denom = (w * expected).sum()
    return float(1 - (w * m).sum() / denom) if denom else float("nan")


def iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a, b = mask_a > 0, mask_b > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a, b = mask_a > 0, mask_b > 0
    total = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / total) if total else 1.0


def bootstrap_ci(fn, *arrays, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of fn(*arrays) resampled over rows."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = fn(*[a[idx] for a in arrays])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
