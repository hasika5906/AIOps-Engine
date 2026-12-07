"""Simulated log stream replayer from disk (no Kafka or live cluster)."""

from __future__ import annotations

import time
from typing import Iterator

from aiops.data.schemas import LogWindow


class LogStreamReplayer:
    """Replays pre-windowed logs from disk/memory as a simulated real-time alert stream."""

    def __init__(self, windows: list[LogWindow], delay_seconds: float = 0.0) -> None:
        self.windows = windows
        self.delay_seconds = delay_seconds

    def stream(self) -> Iterator[LogWindow]:
        for window in self.windows:
            if self.delay_seconds > 0:
                time.sleep(self.delay_seconds)
            yield window
