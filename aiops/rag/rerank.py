"""Cross-encoder reranker (SentenceTransformers CrossEncoder with fast lexical cross-attention fallback)."""

from __future__ import annotations

from typing import Literal

from aiops.rag.bm25 import log_tokenize
from aiops.rag.chunking import RunbookChunk


class CrossEncoderReranker:
    """Reranks top-20 RRF candidates down to top-5 passages."""

    def __init__(
        self,
        backend: Literal["lexical", "cross_encoder"] = "lexical",
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.backend = backend
        self.model_name = model_name
        self._model = None

    def _lexical_cross_score(self, query: str, chunk: RunbookChunk, rrf_prior: float) -> float:
        q_tokens = set(log_tokenize(query))
        c_tokens = set(log_tokenize(chunk.text))
        if not q_tokens or not c_tokens:
            return rrf_prior

        # Exact error-code match gets strong cross-signal boost
        error_hits = sum(
            1 for ec in chunk.error_codes if ec.lower() in query.lower()
        )
        # Prefer Remediation Checklist & Root Cause / Symptoms sections over generic Verification
        section_bonus = 0.0
        h_low = chunk.heading.lower()
        if "remediation" in h_low or "root cause" in h_low:
            section_bonus = 0.15
        elif "symptoms" in h_low:
            section_bonus = 0.10

        overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
        return float(0.45 * overlap + 0.35 * min(1.0, error_hits / 2.0) + section_bonus + 2.0 * rrf_prior)

    def rerank(
        self,
        query: str,
        candidates: list[tuple[RunbookChunk, float]],
        top_k: int = 5,
    ) -> list[tuple[RunbookChunk, float]]:
        if not candidates:
            return []

        if self.backend == "cross_encoder":
            if self._model is None:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name)
            pairs = [(query, c.text) for c, _ in candidates]
            scores = self._model.predict(pairs)
            scored = [(c, float(s)) for (c, _), s in zip(candidates, scores)]
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:top_k]

        scored = [
            (chunk, self._lexical_cross_score(query, chunk, prior))
            for chunk, prior in candidates
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
