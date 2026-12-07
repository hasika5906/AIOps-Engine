"""Long-stream temporal drift measurement: train first 50%, evaluate last 50%."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from aiops.data.schemas import LogWindow
from aiops.data.windowing import split_temporal_drift
from aiops.detector.base import BaseDetector


class DriftReport(BaseModel):
    """Quantified distribution shift between first-half validation and second-half timeline."""

    dataset: str
    detector_name: str
    first_half_mean: float
    first_half_std: float
    second_half_mean: float
    second_half_std: float
    mean_shift: float
    wasserstein_distance: float
    ks_statistic: float
    psi: float
    first_half_alarm_rate: float
    second_half_alarm_rate: float


def _wasserstein_1d(u: np.ndarray, v: np.ndarray) -> float:
    if len(u) == 0 or len(v) == 0:
        return 0.0
    u_sorted = np.sort(u)
    v_sorted = np.sort(v)
    all_vals = np.sort(np.concatenate([u_sorted, v_sorted]))
    u_cdf = np.searchsorted(u_sorted, all_vals, side="right") / len(u_sorted)
    v_cdf = np.searchsorted(v_sorted, all_vals, side="right") / len(v_sorted)
    deltas = np.diff(all_vals)
    if len(deltas) == 0:
        return 0.0
    return float(np.sum(np.abs(u_cdf[:-1] - v_cdf[:-1]) * deltas))


def _ks_stat_1d(u: np.ndarray, v: np.ndarray) -> float:
    if len(u) == 0 or len(v) == 0:
        return 0.0
    all_vals = np.sort(np.concatenate([u, v]))
    u_cdf = np.searchsorted(np.sort(u), all_vals, side="right") / len(u)
    v_cdf = np.searchsorted(np.sort(v), all_vals, side="right") / len(v)
    return float(np.max(np.abs(u_cdf - v_cdf)))


def _population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    if len(expected) == 0 or len(actual) == 0:
        return 0.0
    quantiles = np.quantile(expected, np.linspace(0.0, 1.0, bins + 1))
    quantiles[0] = -np.inf
    quantiles[-1] = np.inf
    # Deduplicate edges if constant distribution
    edges = np.unique(quantiles)
    if len(edges) < 3:
        return 0.0
    exp_cnt, _ = np.histogram(expected, bins=edges)
    act_cnt, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_cnt / max(1, len(expected)), 1e-6, 1.0)
    act_pct = np.clip(act_cnt / max(1, len(actual)), 1e-6, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def evaluate_temporal_drift(
    detector: BaseDetector,
    windows: list[LogWindow],
    dataset_name: str,
) -> DriftReport:
    """Train on first 50% of timeline, evaluate score distribution drift on last 50%."""
    train_w, val_w, second_half = split_temporal_drift(windows, split_frac=0.5)
    detector.fit(train_w, val_w)

    scores_val = detector.score(val_w)
    scores_second = detector.score(second_half)
    th = detector.threshold_

    return DriftReport(
        dataset=dataset_name,
        detector_name=detector.name,
        first_half_mean=float(np.mean(scores_val)),
        first_half_std=float(np.std(scores_val)),
        second_half_mean=float(np.mean(scores_second)),
        second_half_std=float(np.std(scores_second)),
        mean_shift=float(np.mean(scores_second) - np.mean(scores_val)),
        wasserstein_distance=_wasserstein_1d(scores_val, scores_second),
        ks_statistic=_ks_stat_1d(scores_val, scores_second),
        psi=_population_stability_index(scores_val, scores_second),
        first_half_alarm_rate=float(np.mean(scores_val >= th)) if len(scores_val) else 0.0,
        second_half_alarm_rate=float(np.mean(scores_second >= th)) if len(scores_second) else 0.0,
    )
