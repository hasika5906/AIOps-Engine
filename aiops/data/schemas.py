"""Core data schemas for log events, parsed templates, and sequence windows."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


DatasetName = Literal["HDFS_v1", "BGL", "OpenStack"]


class LogEvent(BaseModel):
    """Single raw or parsed log event preserving raw line ID for grounded citations."""

    line_id: int
    timestamp: float
    raw_line: str
    dataset: DatasetName
    block_id: str | None = None
    component: str = ""
    level: str = "INFO"
    label: int = 0  # 0 = normal, 1 = anomalous
    event_id: int = 0
    template: str = ""
    bpe_ids: list[int] = Field(default_factory=list)


class LogWindow(BaseModel):
    """Window of log events (block-grouped for HDFS, sliding window for BGL/OpenStack)."""

    window_id: str
    dataset: DatasetName
    start_line_id: int
    end_line_id: int
    line_ids: list[int]
    timestamps: list[float]
    event_ids: list[int]
    templates: list[str]
    raw_lines: list[str]
    bpe_sequences: list[list[int]] = Field(default_factory=list)
    label: int = 0  # 1 if window contains anomaly
    anomalous_line_ids: list[int] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParsedLogDataset(BaseModel):
    """Container for parsed log events, template vocabulary, and constructed windows."""

    dataset: DatasetName
    events: list[LogEvent]
    windows: list[LogWindow]
    template_map: dict[int, str]
    vocab_size: int
