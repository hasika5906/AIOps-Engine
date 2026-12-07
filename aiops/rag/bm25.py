"""BM25 sparse retriever with log-aware tokenization."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from aiops.rag.chunking import RunbookChunk


def log_tokenize(text: str) -> list[str]:
    """Tokenize log & runbook text preserving identifiers, camelCase splits, and error codes."""
    raw_tokens = re.findall(r"[A-Za-z0-9_.*:-]+", text)
    tokens: list[str] = []
    for tok in raw_tokens:
        low = tok.lower()
        tokens.append(low)
        # Also split snake_case / dot.case / colon-separated subtokens
        if any(sep in tok for sep in ("_", ".", ":", "-")):
            for sub in re.split(r"[_.:-]+", low):
                if len(sub) >= 2:
                    tokens.append(sub)
        # Split CamelCase error codes (e.g. CorruptChecksumException -> corrupt, checksum, exception)
        camel_parts = re.findall(r"[A-Z][a-z]+|[a-z]+|[A-Z]+(?=[A-Z]|$)", tok)
        if len(camel_parts) > 1:
            tokens.extend(p.lower() for p in camel_parts if len(p) >= 2)
    return tokens


class BM25Retriever:
    """BM25Okapi retriever over RunbookChunk passages."""

    def __init__(self, chunks: list[RunbookChunk]) -> None:
        self.chunks = chunks
        self._tokenized = [log_tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized) if chunks else None

    def retrieve(self, query: str, top_k: int = 20) -> list[tuple[RunbookChunk, float]]:
        if not self.chunks or self._bm25 is None:
            return []
        q_toks = log_tokenize(query)
        scores = self._bm25.get_scores(q_toks)
        ranked_idx = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in ranked_idx]
