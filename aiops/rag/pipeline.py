"""Unified Hybrid Runbook RAG pipeline supporting BM25, dense, hybrid (RRF), and hybrid+rerank modes."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from aiops.rag.bm25 import BM25Retriever
from aiops.rag.chunking import RunbookChunk, chunk_runbooks
from aiops.rag.dense import DenseRetriever
from aiops.rag.rerank import CrossEncoderReranker
from aiops.rag.rrf import reciprocal_rank_fusion
from aiops.synth.runbooks import Runbook


RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


class HybridRunbookRAG:
    """End-to-end hybrid retrieval pipeline over chunked runbooks."""

    def __init__(
        self,
        runbooks: list[Runbook],
        backend: Literal["memory", "chroma"] = "memory",
        dense_backend: Literal["hash_tfidf", "sentence_transformers"] = "hash_tfidf",
        reranker_backend: Literal["lexical", "cross_encoder"] = "lexical",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        rrf_k: int = 60,
        persist_dir: str | Path | None = None,
    ) -> None:
        self.runbooks = runbooks
        self.chunks: list[RunbookChunk] = chunk_runbooks(runbooks)
        self.rrf_k = rrf_k
        self.bm25 = BM25Retriever(self.chunks)
        self.dense = DenseRetriever(
            self.chunks,
            backend=backend,
            dense_backend=dense_backend,
            embedding_model=embedding_model,
            persist_dir=persist_dir,
        )
        self.reranker = CrossEncoderReranker(
            backend=reranker_backend,
            model_name=reranker_model,
        )

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k_retrieve: int = 20,
        top_k_final: int = 5,
        dataset_filter: str | None = None,
    ) -> list[tuple[RunbookChunk, float]]:
        """Retrieve passages using the specified retrieval ablation mode."""
        pool_k = top_k_retrieve * 2 if dataset_filter else top_k_retrieve

        if mode == "bm25":
            results = self.bm25.retrieve(query, top_k=pool_k)
        elif mode == "dense":
            results = self.dense.retrieve(query, top_k=pool_k)
        elif mode == "hybrid":
            bm25_res = self.bm25.retrieve(query, top_k=pool_k)
            dense_res = self.dense.retrieve(query, top_k=pool_k)
            results = reciprocal_rank_fusion([bm25_res, dense_res], k=self.rrf_k, top_n=pool_k)
        else:  # hybrid_rerank
            bm25_res = self.bm25.retrieve(query, top_k=pool_k)
            dense_res = self.dense.retrieve(query, top_k=pool_k)
            fused = reciprocal_rank_fusion([bm25_res, dense_res], k=self.rrf_k, top_n=pool_k)
            if dataset_filter:
                filtered_fused = [x for x in fused if x[0].dataset == dataset_filter]
                fused = filtered_fused[:top_k_retrieve] if filtered_fused else fused[:top_k_retrieve]
            return self.reranker.rerank(query, fused, top_k=top_k_final)

        if dataset_filter:
            filtered = [x for x in results if x[0].dataset == dataset_filter]
            if filtered:
                results = filtered
        return results[:top_k_final]
