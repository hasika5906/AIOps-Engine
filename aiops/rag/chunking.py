"""Section-level markdown chunker for runbooks preserving runbook_id and heading metadata."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from aiops.synth.runbooks import Runbook


class RunbookChunk(BaseModel):
    """Single section chunk from a runbook with citation ID and metadata."""

    passage_id: str
    runbook_id: str
    dataset: str
    title: str
    heading: str
    error_codes: list[str] = Field(default_factory=list)
    text: str


def chunk_runbooks(runbooks: list[Runbook]) -> list[RunbookChunk]:
    """Chunk each runbook by markdown `## Heading` sections, keeping runbook ID & heading metadata."""
    chunks: list[RunbookChunk] = []
    heading_re = re.compile(r"^##\s+(.+)$", re.MULTILINE)

    for rb in runbooks:
        md = rb.markdown.strip()
        if not md:
            continue
        matches = list(heading_re.finditer(md))
        if not matches:
            chunks.append(
                RunbookChunk(
                    passage_id=f"{rb.runbook_id}::full",
                    runbook_id=rb.runbook_id,
                    dataset=rb.dataset,
                    title=rb.title,
                    heading="Full Document",
                    error_codes=rb.error_codes,
                    text=md,
                )
            )
            continue

        # Build a compact header context prefix so each section retains error_codes & title
        for idx, m in enumerate(matches):
            heading = m.group(1).strip()
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(md)
            body = md[start:end].strip()
            if not body:
                continue
            slug = re.sub(r"[^a-z0-9]+", "_", heading.lower()).strip("_")
            passage_id = f"{rb.runbook_id}::{slug}"
            enriched_text = (
                f"[{rb.runbook_id}] {rb.title} | Section: {heading} | "
                f"ErrorCodes: {', '.join(rb.error_codes)}\n{body}"
            )
            chunks.append(
                RunbookChunk(
                    passage_id=passage_id,
                    runbook_id=rb.runbook_id,
                    dataset=rb.dataset,
                    title=rb.title,
                    heading=heading,
                    error_codes=rb.error_codes,
                    text=enriched_text,
                )
            )
    return chunks
