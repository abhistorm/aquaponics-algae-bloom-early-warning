"""Evaluation metrics implemented from scratch (no sklearn)."""
from __future__ import annotations

import numpy as np


def roc_auc(y, score) -> float:
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    s_sorted = score[order]
    i = 0
    r_sorted = ranks[order]
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            r_sorted[i:j + 1] = r_sorted[i:j + 1].mean()
        i = j + 1
    ranks[order] = r_sorted
    return float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def average_precision(y, score) -> float:
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    precision = tp / np.arange(1, len(y) + 1)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    return float(np.sum(precision[y_sorted == 1]) / n_pos)


def precision_recall(y, pred) -> tuple[float, float]:
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall


def best_f1_threshold(y, score) -> tuple[float, float]:
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.quantile(score, np.linspace(0.5, 0.995, 120)):
        p, r = precision_recall(y, (score >= thr).astype(int))
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
        if f1 > best_f1:
            best_thr, best_f1 = float(thr), float(f1)
    return best_thr, best_f1


def roc_curve(y, score, n_points: int = 200):
    y, score = np.asarray(y), np.asarray(score, float)
    thresholds = np.quantile(score, np.linspace(0, 1, n_points))
    tpr, fpr = [], []
    P, N = (y == 1).sum(), (y == 0).sum()
    for thr in thresholds:
        pred = score >= thr
        tpr.append(np.sum(pred & (y == 1)) / max(P, 1))
        fpr.append(np.sum(pred & (y == 0)) / max(N, 1))
    return np.asarray(fpr), np.asarray(tpr)


def pr_curve(y, score, n_points: int = 200):
    y, score = np.asarray(y), np.asarray(score, float)
    thresholds = np.quantile(score, np.linspace(0, 1, n_points))
    prec, rec = [], []
    for thr in thresholds:
        p, r = precision_recall(y, (score >= thr).astype(int))
        prec.append(p)
        rec.append(r)
    return np.asarray(rec), np.asarray(prec)


def warning_lead_times(onsets: list[int], alert_times: np.ndarray,
                       max_lookback_h: int = 120) -> dict:
    """For each bloom onset, lead time of the earliest alert in the
    ``max_lookback_h`` hours before onset (alerts at/after onset ignored)."""
    leads, detected = [], 0
    for onset in onsets:
        before = alert_times[(alert_times < onset)
                             & (alert_times >= onset - max_lookback_h)]
        if len(before):
            detected += 1
            leads.append(int(onset - before.min()))
    return {
        "n_onsets": len(onsets),
        "n_detected": detected,
        "detection_rate": detected / len(onsets) if onsets else float("nan"),
        "median_lead_h": float(np.median(leads)) if leads else float("nan"),
        "mean_lead_h": float(np.mean(leads)) if leads else float("nan"),
        "leads_h": leads,
    }
