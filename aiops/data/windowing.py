"""Window construction (block-ID grouping for HDFS, sliding windows for BGL/OpenStack) and timeline splits."""

from __future__ import annotations

from collections import defaultdict

from aiops.data.schemas import DatasetName, LogEvent, LogWindow


def build_windows(
    events: list[LogEvent],
    dataset: DatasetName,
    window_size: int = 100,
    stride: int = 20,
) -> list[LogWindow]:
    """Build LogWindow objects according to dataset rules.

    - HDFS_v1: group by block_id; window is anomalous if any event in the block is labeled 1.
    - BGL / OpenStack: sliding window of `window_size` events with `stride`; anomalous if any line is 1.
    """
    if dataset == "HDFS_v1":
        by_block: dict[str, list[LogEvent]] = defaultdict(list)
        for ev in events:
            key = ev.block_id or f"unknown_{ev.line_id}"
            by_block[key].append(ev)

        windows: list[LogWindow] = []
        # Preserve chronological order by first event line_id
        ordered_blocks = sorted(by_block.items(), key=lambda kv: kv[1][0].line_id)
        for block_id, grp in ordered_blocks:
            grp_sorted = sorted(grp, key=lambda e: e.line_id)
            anom_lines = [e.line_id for e in grp_sorted if e.label == 1]
            windows.append(
                LogWindow(
                    window_id=f"hdfs_{block_id}",
                    dataset=dataset,
                    start_line_id=grp_sorted[0].line_id,
                    end_line_id=grp_sorted[-1].line_id,
                    line_ids=[e.line_id for e in grp_sorted],
                    timestamps=[e.timestamp for e in grp_sorted],
                    event_ids=[e.event_id for e in grp_sorted],
                    templates=[e.template for e in grp_sorted],
                    raw_lines=[e.raw_line for e in grp_sorted],
                    bpe_sequences=[e.bpe_ids for e in grp_sorted if e.bpe_ids],
                    label=1 if anom_lines else 0,
                    anomalous_line_ids=anom_lines,
                    metadata={"block_id": block_id},
                )
            )
        return windows

    # Sliding window for BGL and OpenStack
    ordered = sorted(events, key=lambda e: e.line_id)
    windows = []
    n = len(ordered)
    if n == 0:
        return windows

    win_idx = 0
    for start in range(0, max(1, n - window_size + 1), stride):
        chunk = ordered[start : start + window_size]
        if not chunk:
            continue
        anom_lines = [e.line_id for e in chunk if e.label == 1]
        windows.append(
            LogWindow(
                window_id=f"{dataset.lower()}_w{win_idx:05d}",
                dataset=dataset,
                start_line_id=chunk[0].line_id,
                end_line_id=chunk[-1].line_id,
                line_ids=[e.line_id for e in chunk],
                timestamps=[e.timestamp for e in chunk],
                event_ids=[e.event_id for e in chunk],
                templates=[e.template for e in chunk],
                raw_lines=[e.raw_line for e in chunk],
                bpe_sequences=[e.bpe_ids for e in chunk if e.bpe_ids],
                label=1 if anom_lines else 0,
                anomalous_line_ids=anom_lines,
                metadata={"window_index": win_idx, "stride": stride},
            )
        )
        win_idx += 1
        if start + window_size >= n:
            break
    return windows


def split_windows_chronological(
    windows: list[LogWindow],
    train_frac: float = 0.5,
    val_frac: float = 0.2,
) -> tuple[list[LogWindow], list[LogWindow], list[LogWindow]]:
    """Split windows chronologically into train, val, and test splits (no shuffling leakage)."""
    n = len(windows)
    train_end = max(1, int(n * train_frac))
    val_end = max(train_end + 1, int(n * (train_frac + val_frac)))
    return windows[:train_end], windows[train_end:val_end], windows[val_end:]


def split_temporal_drift(
    windows: list[LogWindow], split_frac: float = 0.5
) -> tuple[list[LogWindow], list[LogWindow], list[LogWindow]]:
    """Split timeline into first 50% (train + small val) and last 50% (drifted evaluation)."""
    n = len(windows)
    mid = max(2, int(n * split_frac))
    first_half = windows[:mid]
    second_half = windows[mid:]
    val_cut = max(1, int(len(first_half) * 0.8))
    return first_half[:val_cut], first_half[val_cut:], second_half
