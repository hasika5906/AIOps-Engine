"""Unit tests for Range-F1 (hand-built cases), VUS-PR, and Point-Adjusted F1."""

import numpy as np

from aiops.eval.range_f1 import extract_ranges, range_precision_recall_f1
from aiops.eval.vus_pr import compute_vus_pr, point_adjusted_f1


def test_extract_ranges():
    seq = [0, 1, 1, 0, 0, 1, 0, 1, 1, 1]
    assert extract_ranges(seq) == [(1, 2), (5, 5), (7, 9)]


def test_range_f1_hand_built_cases():
    # Exact match -> P=1, R=1, F1=1
    gt = [0, 1, 1, 1, 0, 0, 1, 1, 0]
    p, r, f1 = range_precision_recall_f1(gt, gt)
    assert (p, r, f1) == (1.0, 1.0, 1.0)

    # Fragmented prediction inside a single true range gets penalized by cardinality factor (1/2)
    gt_single = [0, 1, 1, 1, 1, 0]
    pred_frag = [0, 1, 0, 0, 1, 0]
    p_frag, r_frag, f1_frag = range_precision_recall_f1(gt_single, pred_frag, alpha=0.0)
    assert p_frag == 1.0
    assert abs(r_frag - 0.25) < 1e-4  # gamma=1/2 * overlap=2/4 = 0.25
    assert abs(f1_frag - 0.4) < 1e-4

    # Alpha existence reward raises recall while keeping precision grounded
    _, r_alpha, _ = range_precision_recall_f1(gt_single, pred_frag, alpha=0.5)
    assert r_alpha > r_frag

    # Complete miss -> 0
    pred_miss = [1, 0, 0, 0, 0, 1]
    assert range_precision_recall_f1(gt_single, pred_miss) == (0.0, 0.0, 0.0)


def test_vus_pr_and_point_adjusted_f1():
    gt = np.array([0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0])
    good_scores = np.array([0.1, 0.2, 0.9, 0.95, 0.85, 0.2, 0.1, 0.15, 0.88, 0.92, 0.1, 0.05])
    bad_scores = np.array([0.9, 0.8, 0.1, 0.05, 0.1, 0.85, 0.9, 0.7, 0.1, 0.05, 0.8, 0.9])

    vus_good = compute_vus_pr(gt, good_scores, max_buffer=4, steps=3)
    vus_bad = compute_vus_pr(gt, bad_scores, max_buffer=4, steps=3)
    assert vus_good > 0.85
    assert vus_good > vus_bad

    # Single hit in each segment inflates PA-F1 to 1.0
    single_hit_pred = np.array([0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0])
    assert point_adjusted_f1(gt, single_hit_pred) == 1.0
