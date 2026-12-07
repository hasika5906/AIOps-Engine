"""TSB-AD style VUS-PR (Volume Under Surface Precision-Recall) and Point-Adjusted F1 (literature comparison only)."""

from __future__ import annotations

import numpy as np

from aiops.eval.range_f1 import extract_ranges


def _sloped_labels(y_true: np.ndarray, buffer_len: int) -> np.ndarray:
    """Create sloped existence buffer around anomaly intervals as in Paparrizos et al. (TSB-AD VUS)."""
    n = len(y_true)
    if buffer_len <= 0:
        return y_true.astype(float)
    sloped = y_true.astype(float).copy()
    half = max(1, buffer_len // 2)
    for start, end in extract_ranges(y_true):
        for offset in range(1, half + 1):
            weight = 1.0 - (offset / (half + 1.0))
            if start - offset >= 0:
                sloped[start - offset] = max(sloped[start - offset], weight)
            if end + offset < n:
                sloped[end + offset] = max(sloped[end + offset], weight)
    return sloped


def _range_pr_auc_for_buffer(y_true: np.ndarray, scores: np.ndarray, buffer_len: int) -> float:
    """Compute range-aware Precision-Recall AUC at a given buffer window length."""
    true_ranges = extract_ranges(y_true)
    if not true_ranges:
        return 0.0

    sloped_gt = _sloped_labels(y_true, buffer_len=buffer_len)
    total_gt = float(sloped_gt.sum())
    if total_gt <= 0:
        return 0.0

    # Sweep candidate thresholds across score distribution
    thresholds = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 50)))
    thresholds = np.sort(thresholds)[::-1]  # High threshold -> low recall, high precision

    precisions: list[float] = [1.0]
    recalls: list[float] = [0.0]

    for th in thresholds:
        preds = (scores >= th).astype(float)
        tp_soft = float(np.minimum(preds, sloped_gt).sum())
        pred_pos = float(preds.sum())
        prec = (tp_soft / pred_pos) if pred_pos > 0 else 1.0

        # Existence-enhanced range recall with sloped buffer
        pred_ranges = extract_ranges(preds.astype(int))
        if not pred_ranges:
            rec = 0.0
        else:
            range_hits = 0.0
            for s, e in true_ranges:
                s_buf = max(0, s - buffer_len // 2)
                e_buf = min(len(y_true) - 1, e + buffer_len // 2)
                if any(max(s_buf, ps) <= min(e_buf, pe) for ps, pe in pred_ranges):
                    range_hits += 1.0
            existence_rec = range_hits / len(true_ranges)
            point_rec = tp_soft / total_gt
            rec = 0.5 * (existence_rec + point_rec)

        precisions.append(prec)
        recalls.append(rec)

    precisions.append(float(y_true.mean()))
    recalls.append(1.0)

    # Sort by recall ascending and integrate PR curve
    order = np.argsort(recalls)
    r_arr = np.asarray(recalls)[order]
    p_arr = np.asarray(precisions)[order]
    return float(np.trapezoid(p_arr, r_arr))


def compute_vus_pr(
    y_true: np.ndarray | list[int],
    scores: np.ndarray | list[float],
    max_buffer: int = 10,
    steps: int = 5,
) -> float:
    """Compute Volume Under Surface Precision-Recall (VUS-PR) across buffer lengths 0..max_buffer."""
    gt = np.asarray(y_true, dtype=int)
    sc = np.asarray(scores, dtype=float)
    if len(gt) == 0 or gt.sum() == 0:
        return 0.0
    if len(np.unique(sc)) <= 1:
        return float(gt.mean())

    buffers = np.linspace(0, max_buffer, steps, dtype=int)
    aucs = [_range_pr_auc_for_buffer(gt, sc, int(b)) for b in buffers]
    return round(float(np.mean(aucs)), 4)


def point_adjusted_f1(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
) -> float:
    """Point-adjusted F1 (for literature comparison ONLY — inflates scores when any point in a segment is hit)."""
    gt = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int).copy()
    for start, end in extract_ranges(gt):
        if pred[start : end + 1].any():
            pred[start : end + 1] = 1
    tp = int(((pred == 1) & (gt == 1)).sum())
    fp = int(((pred == 1) & (gt == 0)).sum())
    fn = int(((pred == 0) & (gt == 1)).sum())
    denom = 2 * tp + fp + fn
    return round((2.0 * tp / denom) if denom > 0 else 0.0, 4)
