"""Range-based Precision, Recall, and F1 (Tatbul et al., NeurIPS 2018)."""

from __future__ import annotations

from typing import Literal

import numpy as np


def extract_ranges(binary_seq: np.ndarray | list[int]) -> list[tuple[int, int]]:
    """Extract inclusive contiguous (start, end) ranges where sequence == 1."""
    arr = np.asarray(binary_seq, dtype=int)
    ranges: list[tuple[int, int]] = []
    in_range = False
    start = 0
    for i, val in enumerate(arr):
        if val == 1 and not in_range:
            in_range = True
            start = i
        elif val == 0 and in_range:
            in_range = False
            ranges.append((start, i - 1))
    if in_range:
        ranges.append((start, len(arr) - 1))
    return ranges


def _positional_bias_weights(length: int, bias: Literal["flat", "front", "back", "middle"]) -> np.ndarray:
    if bias == "flat":
        return np.ones(length, dtype=float)
    if bias == "front":
        return np.arange(length, 0, -1, dtype=float)
    if bias == "back":
        return np.arange(1, length + 1, dtype=float)
    # middle
    mid = (length - 1) / 2.0
    return np.array([length - abs(i - mid) for i in range(length)], dtype=float)


def _overlap_reward(
    target_range: tuple[int, int],
    other_ranges: list[tuple[int, int]],
    bias: Literal["flat", "front", "back", "middle"] = "flat",
) -> float:
    t_start, t_end = target_range
    t_len = t_end - t_start + 1
    weights = _positional_bias_weights(t_len, bias)
    max_w = float(weights.sum())

    covered_w = 0.0
    hit_count = 0
    covered_mask = np.zeros(t_len, dtype=bool)
    for o_start, o_end in other_ranges:
        ov_s = max(t_start, o_start)
        ov_e = min(t_end, o_end)
        if ov_s <= ov_e:
            hit_count += 1
            covered_mask[(ov_s - t_start) : (ov_e - t_start + 1)] = True

    if hit_count == 0 or max_w <= 0:
        return 0.0
    covered_w = float(weights[covered_mask].sum())
    gamma = 1.0 / hit_count  # Cardinality factor penalizing fragmented detections
    return gamma * (covered_w / max_w)


def range_precision_recall_f1(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    alpha: float = 0.0,
    bias: Literal["flat", "front", "back", "middle"] = "flat",
) -> tuple[float, float, float]:
    """Compute Tatbul et al. (2018) Range-Precision, Range-Recall, and Range-F1."""
    true_ranges = extract_ranges(y_true)
    pred_ranges = extract_ranges(y_pred)

    if not true_ranges and not pred_ranges:
        return 1.0, 1.0, 1.0
    if not true_ranges or not pred_ranges:
        return 0.0, 0.0, 0.0

    # Range-Recall
    recall_scores: list[float] = []
    for tr in true_ranges:
        exists = 1.0 if any(max(tr[0], pr[0]) <= min(tr[1], pr[1]) for pr in pred_ranges) else 0.0
        overlap = _overlap_reward(tr, pred_ranges, bias=bias)
        recall_scores.append(alpha * exists + (1.0 - alpha) * overlap)
    r_recall = float(np.mean(recall_scores))

    # Range-Precision (alpha=0 per Tatbul et al. precision definition)
    prec_scores = [_overlap_reward(pr, true_ranges, bias=bias) for pr in pred_ranges]
    r_prec = float(np.mean(prec_scores))

    denom = r_prec + r_recall
    r_f1 = (2.0 * r_prec * r_recall / denom) if denom > 0 else 0.0
    return round(r_prec, 4), round(r_recall, 4), round(r_f1, 4)
