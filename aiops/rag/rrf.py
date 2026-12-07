"""Reciprocal Rank Fusion (k = 60) combining sparse and dense retrieval rankings."""

from __future__ import annotations

from collections import defaultdict

from aiops.rag.chunking import RunbookChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[RunbookChunk, float]]],
    k: int = 60,
    top_n: int = 20,
) -> list[tuple[RunbookChunk, float]]:
    """Fuse multiple ranked candidate lists using RRF score sum(1 / (k + rank))."""
    rrf_scores: dict[str, float] = defaultdict(float)
    chunks_by_id: dict[str, RunbookChunk] = {}

    for r_list in ranked_lists:
        for rank_0, (chunk, _raw_score) in enumerate(r_list):
            rank_1 = rank_0 + 1
            rrf_scores[chunk.passage_id] += 1.0 / (k + rank_1)
            chunks_by_id[chunk.passage_id] = chunk

    sorted_ids = sorted(rrf_scores.keys(), key=lambda pid: rrf_scores[pid], reverse=True)[:top_n]
    return [(chunks_by_id[pid], float(rrf_scores[pid])) for pid in sorted_ids]
