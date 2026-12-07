"""Stage 2.1 Locator: deterministic numerical diagnostics, z-scores, rare templates, gaps, and PELT change points."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np
import ruptures as rpt
from pydantic import BaseModel, Field

from aiops.agent.schemas import LocatorReport, SuspiciousRange
from aiops.data.schemas import LogWindow


_ERROR_CODE_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9]*(?:Exception|Error|Timeout|Failed|Fault|Hang|Panic|Interrupt|Mismatch|Abort)|"
    r"KERNEL_PANIC|KERNDTLB|KERNMC|LINKCRC|APPREAD|markCorrupt|invalidSet|NoValidHost|PortBindingFailed|"
    r"VolumeAttachTimeout|MigrationError|Unexpected EOF|Checksum error|machine check interrupt|"
    r"Torus link fatal CRC error|Connection reset by peer|double-bit ECC|Lease expired)\b"
)

_SEVERITY_TOKEN_RE = re.compile(r"\b(FATAL|ERROR|WARN|PANIC|FAIL|CORRUPT|TIMEOUT|EXCEPTION)\b", re.I)


def extract_error_codes(text: str) -> list[str]:
    """Extract canonical error codes and failure signatures from raw log lines."""
    found = _ERROR_CODE_RE.findall(text)
    seen: set[str] = set()
    ordered: list[str] = []
    for item in found:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


class NormalBaselineStats(BaseModel):
    """Per-template frequency and inter-arrival gap statistics estimated on normal training windows."""

    num_windows: int = 0
    template_freq_mean: dict[str, float] = Field(default_factory=dict)
    template_freq_std: dict[str, float] = Field(default_factory=dict)
    seen_templates: set[str] = Field(default_factory=set)
    gap_mean: float = 0.5
    gap_std: float = 0.5

    @classmethod
    def from_windows(cls, windows: list[LogWindow]) -> "NormalBaselineStats":
        normal = [w for w in windows if w.label == 0] or windows
        if not normal:
            return cls()

        all_templates: set[str] = set()
        per_win_freqs: list[dict[str, float]] = []
        gaps: list[float] = []

        for w in normal:
            n = max(1, len(w.templates))
            counts = Counter(w.templates)
            freqs = {t: c / n for t, c in counts.items()}
            per_win_freqs.append(freqs)
            all_templates.update(counts.keys())

            if len(w.timestamps) > 1:
                diffs = np.diff(np.asarray(w.timestamps, dtype=float))
                gaps.extend([float(d) for d in diffs if d >= 0])

        freq_mean: dict[str, float] = {}
        freq_std: dict[str, float] = {}
        for t in all_templates:
            vals = np.array([fw.get(t, 0.0) for fw in per_win_freqs], dtype=float)
            freq_mean[t] = float(vals.mean())
            freq_std[t] = float(max(vals.std(), 0.02))

        gap_arr = np.asarray(gaps, dtype=float) if gaps else np.array([0.5], dtype=float)
        return cls(
            num_windows=len(normal),
            template_freq_mean=freq_mean,
            template_freq_std=freq_std,
            seen_templates=all_templates,
            gap_mean=float(gap_arr.mean()),
            gap_std=float(max(gap_arr.std(), 0.25)),
        )


def detect_change_points_pelt(signal: np.ndarray, penalty: float = 2.0) -> list[int]:
    """Run PELT change-point detection via ruptures on event-rate / anomaly signal."""
    if len(signal) < 6:
        return []
    arr = signal.reshape(-1, 1).astype(float)
    # Use L2 cost model for deterministic, fast PELT on short 1D signals
    algo = rpt.Pelt(model="l2", min_size=2, jump=1).fit(arr)
    try:
        bkps = algo.predict(pen=penalty)
    except Exception:
        return []
    # ruptures includes final index len(signal); exclude terminal endpoint
    return [int(b) for b in bkps[:-1] if 0 < b < len(signal)]


def run_locator(
    window: LogWindow,
    baseline: NormalBaselineStats | None = None,
) -> LocatorReport:
    """Deterministic numerical diagnostics narrowing a flagged window to suspicious line ID ranges."""
    n = len(window.line_ids)
    if n == 0:
        return LocatorReport(window_id=window.window_id, dataset=window.dataset)

    stats = baseline or NormalBaselineStats()
    counts = Counter(window.templates)
    win_freqs = {t: c / n for t, c in counts.items()}

    # 1. Per-template frequency z-scores & rare-template flags
    tmpl_z: dict[str, float] = {}
    rare_templates: list[str] = []
    for tmpl, freq in win_freqs.items():
        if stats.num_windows > 0:
            mean = stats.template_freq_mean.get(tmpl, 0.0)
            std = stats.template_freq_std.get(tmpl, 0.03)
            z = (freq - mean) / max(std, 0.03)
            is_rare = (tmpl not in stats.seen_templates) or (mean < 0.005)
        else:
            # Self-contained fallback when no external baseline is provided
            z = (1.0 - freq) * 2.0 if _SEVERITY_TOKEN_RE.search(tmpl) else 0.0
            is_rare = bool(_SEVERITY_TOKEN_RE.search(tmpl)) or freq <= (2.0 / max(1, n))
        tmpl_z[tmpl] = float(max(0.0, z))
        if is_rare and tmpl not in rare_templates:
            rare_templates.append(tmpl)

    # 2. Inter-arrival gap z-scores
    gap_zs = np.zeros(n, dtype=float)
    if len(window.timestamps) == n and n > 1:
        ts = np.asarray(window.timestamps, dtype=float)
        diffs = np.maximum(0.0, np.diff(ts))
        if stats.num_windows > 0:
            g_mean, g_std = stats.gap_mean, stats.gap_std
        else:
            g_mean = float(np.median(diffs))
            g_std = float(max(np.std(diffs), 0.25))
        z_vals = np.maximum(0.0, (diffs - g_mean) / max(g_std, 0.25))
        gap_zs[1:] = z_vals

    # 3. Change-point detection (PELT via ruptures) on per-event suspicious signal
    per_line_raw_score = np.zeros(n, dtype=float)
    line_error_codes: list[list[str]] = []
    for idx in range(n):
        raw = window.raw_lines[idx] if idx < len(window.raw_lines) else ""
        tmpl = window.templates[idx] if idx < len(window.templates) else ""
        codes = extract_error_codes(raw)
        line_error_codes.append(codes)
        sev_bonus = 2.0 if _SEVERITY_TOKEN_RE.search(raw) else 0.0
        rare_bonus = 2.5 if tmpl in rare_templates else 0.0
        code_bonus = 2.5 * min(2, len(codes))
        z_bonus = min(5.0, tmpl_z.get(tmpl, 0.0))
        g_bonus = min(4.0, float(gap_zs[idx]) * 0.4)
        per_line_raw_score[idx] = sev_bonus + rare_bonus + code_bonus + z_bonus + g_bonus

    change_points = detect_change_points_pelt(per_line_raw_score, penalty=3.0)
    cp_set = set(change_points)

    # 4. Identify suspicious line indices & group adjacent indices into SuspiciousRanges
    # Keep lines with strong anomaly indicators (error codes, severity, rare template, or high z/gap)
    suspicious_indices = [
        i
        for i in range(n)
        if (
            line_error_codes[i]
            or _SEVERITY_TOKEN_RE.search(window.raw_lines[i])
            or (window.templates[i] in rare_templates and stats.num_windows > 0)
            or gap_zs[i] >= 3.0
            or tmpl_z.get(window.templates[i], 0.0) >= 2.5
        )
    ]

    # Fallback: take top-scoring index if window was flagged but no heuristic threshold fired
    if not suspicious_indices:
        best_i = int(np.argmax(per_line_raw_score))
        suspicious_indices = [best_i]

    groups: list[list[int]] = []
    for idx in suspicious_indices:
        if not groups or idx - groups[-1][-1] > 2:
            groups.append([idx])
        else:
            groups[-1].append(idx)

    ranges: list[SuspiciousRange] = []
    all_codes: list[str] = []
    for g_idx, idxs in enumerate(groups, start=1):
        lids = [window.line_ids[i] for i in idxs]
        tmpls = list(dict.fromkeys(window.templates[i] for i in idxs))
        codes = list(dict.fromkeys(c for i in idxs for c in line_error_codes[i]))
        for c in codes:
            if c not in all_codes:
                all_codes.append(c)

        max_z = max(tmpl_z.get(window.templates[i], 0.0) for i in idxs)
        has_rare = any(window.templates[i] in rare_templates for i in idxs)
        max_gap = float(max(gap_zs[i] for i in idxs))
        near_cp = any(abs(i - cp) <= 2 for i in idxs for cp in cp_set)
        score = float(
            max(per_line_raw_score[i] for i in idxs)
            + (1.5 if near_cp else 0.0)
            + 0.3 * math.log1p(len(idxs))
        )
        rationale = (
            f"lines {lids[0]}-{lids[-1]}: max_template_z={max_z:.2f}, "
            f"rare_template={has_rare}, max_gap_z={max_gap:.2f}, "
            f"near_pelt_changepoint={near_cp}, error_codes={codes or ['none']}"
        )
        ranges.append(
            SuspiciousRange(
                range_id=f"SR-{g_idx:02d}",
                start_line_id=lids[0],
                end_line_id=lids[-1],
                line_ids=lids,
                templates=tmpls,
                error_codes=codes,
                max_z_score=round(max_z, 3),
                has_rare_template=has_rare,
                max_gap_z=round(max_gap, 3),
                near_change_point=near_cp,
                combined_score=round(score, 3),
                rationale=rationale,
            )
        )

    ranges.sort(key=lambda r: r.combined_score, reverse=True)

    # Build concise query from top suspicious error codes, templates, and raw keywords
    query_parts: list[str] = [window.dataset]
    if all_codes:
        query_parts.extend(all_codes[:6])
    for sr in ranges[:2]:
        query_parts.extend(sr.templates[:2])
        # Also include salient raw line snippet from highest-scoring range
        first_idx = window.line_ids.index(sr.line_ids[0])
        query_parts.append(window.raw_lines[first_idx])
    summary_query = " ".join(query_parts)

    return LocatorReport(
        window_id=window.window_id,
        dataset=window.dataset,
        suspicious_ranges=ranges,
        change_point_indices=change_points,
        rare_templates=rare_templates,
        top_error_codes=all_codes,
        max_inter_arrival_gap_z=round(float(gap_zs.max()), 3),
        summary_query=summary_query,
    )
