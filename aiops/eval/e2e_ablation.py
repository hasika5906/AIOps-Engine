"""End-to-end ablation: pass Stage 1 detector false positives through the Stage 2 agent."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from aiops.agent.graph import AIOpsAgentGraph
from aiops.data.schemas import LogWindow


class E2EFalsePositiveReport(BaseModel):
    dataset: str
    detector_name: str
    num_test_windows: int
    num_false_positives: int
    fp_confident_wrong_count: int
    fp_confident_wrong_rate: float
    fp_rejected_as_no_match_or_low_conf: int


def run_e2e_false_positive_ablation(
    dataset_name: str,
    detector_name: str,
    test_windows: list[LogWindow],
    preds: np.ndarray,
    agent: AIOpsAgentGraph,
) -> E2EFalsePositiveReport:
    """Measure how often a detector false positive yields a confident-but-wrong grounded diagnosis."""
    fp_windows = [
        w for w, p in zip(test_windows, preds) if w.label == 0 and int(p) == 1
    ]

    confident_wrong = 0
    rejected = 0
    for w in fp_windows:
        rec = agent.diagnose(w)
        diag = rec.diagnosis
        if diag is not None and diag.status == "grounded" and diag.confidence >= 0.60:
            confident_wrong += 1
        else:
            rejected += 1

    n_fp = len(fp_windows)
    return E2EFalsePositiveReport(
        dataset=dataset_name,
        detector_name=detector_name,
        num_test_windows=len(test_windows),
        num_false_positives=n_fp,
        fp_confident_wrong_count=confident_wrong,
        fp_confident_wrong_rate=round(confident_wrong / n_fp, 4) if n_fp > 0 else 0.0,
        fp_rejected_as_no_match_or_low_conf=rejected,
    )
