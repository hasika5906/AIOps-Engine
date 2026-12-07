"""Drain3 log template parsing and Parquet caching."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import pandas as pd
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

from aiops.data.schemas import DatasetName, LogEvent


DEFAULT_MASKING_RULES: list[tuple[str, str]] = [
    (r"blk_-?\d+", "<BLK>"),
    (r"(\d{1,3}\.){3}\d{1,3}(:\d+)?", "<IP>"),
    (r"0x[0-9a-fA-F]+", "<HEX>"),
    (r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", "<UUID>"),
    (r"/[\w./-]+", "<PATH>"),
    (r"(?<=[^A-Za-z0-9])[-+]?\d+(\.\d+)?", "<NUM>"),
]


class DrainParser:
    """Wrapper around Drain3 TemplateMiner mapping log lines to 1-indexed integer event IDs."""

    def __init__(self, depth: int = 4, sim_th: float = 0.4, max_children: int = 100) -> None:
        cfg = TemplateMinerConfig()
        cfg.drain_depth = depth
        cfg.drain_sim_th = sim_th
        cfg.drain_max_children = max_children
        cfg.masking_instructions = [
            MaskingInstruction(pattern, mask_with) for pattern, mask_with in DEFAULT_MASKING_RULES
        ]
        self.miner = TemplateMiner(config=cfg)
        self.cluster_to_event_id: dict[int, int] = {}
        self.template_map: dict[int, str] = {0: "<PAD>"}

    @staticmethod
    def _strip_log_header(raw_line: str, dataset: DatasetName) -> str:
        """Extract message body from standard Loghub formats before Drain clustering."""
        line = raw_line.strip()
        if dataset == "HDFS_v1":
            # Format: 081109 203615 148 INFO dfs.DataNode$PacketResponder: ...
            m = re.match(r"^\d{6}\s+\d{6}\s+\d+\s+\w+\s+[^:]+:\s*(.+)$", line)
            return m.group(1) if m else line
        if dataset == "BGL":
            # Format: - 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 ... RAS KERNEL INFO ...
            m = re.match(
                r"^\S+\s+\d+\s+\d{4}\.\d{2}\.\d{2}\s+\S+\s+\S+\s+\S+\s+\S+\s+\S+\s+(.+)$",
                line,
            )
            return m.group(1) if m else line
        if dataset == "OpenStack":
            # Format: nova-compute.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 2931 INFO ...
            m = re.match(
                r"^\S+\s+\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+\s+\d+\s+\w+\s+\S+\s+(?:\[[^\]]*\]\s*)?(.+)$",
                line,
            )
            return m.group(1) if m else line
        return line

    def parse_line(self, raw_line: str, dataset: DatasetName) -> tuple[int, str]:
        """Parse a single line, returning (event_id >= 1, template_string)."""
        body = self._strip_log_header(raw_line, dataset)
        result = self.miner.add_log_message(body)
        cluster_id = int(result["cluster_id"])
        if cluster_id not in self.cluster_to_event_id:
            event_id = len(self.cluster_to_event_id) + 1
            self.cluster_to_event_id[cluster_id] = event_id
        else:
            event_id = self.cluster_to_event_id[cluster_id]
        template = str(result["template_mined"])
        self.template_map[event_id] = template
        return event_id, template

    def parse_events(self, events: Iterable[LogEvent]) -> list[LogEvent]:
        """Parse a sequence of LogEvent objects in-place/copy with Drain3 templates."""
        parsed: list[LogEvent] = []
        for ev in events:
            event_id, template = self.parse_line(ev.raw_line, ev.dataset)
            parsed.append(ev.model_copy(update={"event_id": event_id, "template": template}))
        return parsed

    @property
    def vocab_size(self) -> int:
        # 0 reserved for PAD, max event_id + 1 for UNK if needed
        return len(self.template_map) + 1


def save_parsed_parquet(
    events: list[LogEvent],
    template_map: dict[int, str],
    out_dir: str | Path,
    dataset: DatasetName,
) -> Path:
    """Persist parsed log events to Parquet plus template vocabulary JSON."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    parquet_path = out_path / f"{dataset}_parsed.parquet"
    vocab_path = out_path / f"{dataset}_templates.json"

    df = pd.DataFrame([ev.model_dump() for ev in events])
    df.to_parquet(parquet_path, index=False)
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in template_map.items()}, f, indent=2)
    return parquet_path


def load_parsed_parquet(
    cache_dir: str | Path, dataset: DatasetName
) -> tuple[list[LogEvent], dict[int, str]]:
    """Load parsed log events and template map from Parquet cache."""
    base = Path(cache_dir)
    parquet_path = base / f"{dataset}_parsed.parquet"
    vocab_path = base / f"{dataset}_templates.json"

    df = pd.read_parquet(parquet_path)
    events = [LogEvent.model_validate(row) for row in df.to_dict(orient="records")]
    with open(vocab_path, "r", encoding="utf-8") as f:
        raw_map = json.load(f)
    template_map = {int(k): v for k, v in raw_map.items()}
    return events, template_map
