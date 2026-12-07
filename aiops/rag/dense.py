"""Dense vector retriever supporting ChromaDB + SentenceTransformers or fast TF-IDF dense vectors."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from aiops.rag.chunking import RunbookChunk


class DenseRetriever:
    """Dense embedding retriever with ChromaDB/SentenceTransformers or local TF-IDF+SVD fallback."""

    def __init__(
        self,
        chunks: list[RunbookChunk],
        backend: Literal["memory", "chroma"] = "memory",
        dense_backend: Literal["hash_tfidf", "sentence_transformers"] = "hash_tfidf",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        persist_dir: str | Path | None = None,
        collection_name: str = "aiops_runbooks",
    ) -> None:
        self.chunks = chunks
        self.backend = backend
        self.dense_backend = dense_backend
        self.embedding_model = embedding_model
        self._chunk_by_id = {c.passage_id: c for c in chunks}

        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._st_model = None
        self._embeddings: np.ndarray | None = None
        self._chroma_collection = None

        if chunks:
            self._build_index(persist_dir=persist_dir, collection_name=collection_name)

    def _encode_texts(self, texts: list[str], fit: bool = False) -> np.ndarray:
        if self.dense_backend == "sentence_transformers":
            if self._st_model is None:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(self.embedding_model)
            vecs = self._st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(vecs, dtype=np.float32)

        # Fast offline dense representation: char+word TF-IDF projected via SVD & L2-normalized
        if fit or self._vectorizer is None:
            self._vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=4096,
                sublinear_tf=True,
                token_pattern=r"(?u)\b[A-Za-z0-9_.*:-]{2,}\b",
            )
            tfidf = self._vectorizer.fit_transform(texts)
            n_comp = min(128, max(2, min(tfidf.shape) - 1))
            self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
            dense = self._svd.fit_transform(tfidf)
        else:
            tfidf = self._vectorizer.transform(texts)
            dense = self._svd.transform(tfidf) if self._svd is not None else tfidf.toarray()
        return normalize(np.asarray(dense, dtype=np.float32), norm="l2")

    def _build_index(self, persist_dir: str | Path | None, collection_name: str) -> None:
        texts = [c.text for c in self.chunks]
        embs = self._encode_texts(texts, fit=True)
        self._embeddings = embs

        if self.backend == "chroma":
            import chromadb

            if persist_dir is not None:
                Path(persist_dir).mkdir(parents=True, exist_ok=True)
                client = chromadb.PersistentClient(path=str(persist_dir))
            else:
                client = chromadb.Client()
            # Replace collection cleanly if rebuilding
            try:
                client.delete_collection(name=collection_name)
            except Exception:
                pass
            col = client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            # Batch upsert for Chroma limits
            batch_sz = 200
            for start in range(0, len(self.chunks), batch_sz):
                batch_chunks = self.chunks[start : start + batch_sz]
                col.add(
                    ids=[c.passage_id for c in batch_chunks],
                    embeddings=embs[start : start + batch_sz].tolist(),
                    documents=[c.text for c in batch_chunks],
                    metadatas=[
                        {
                            "runbook_id": c.runbook_id,
                            "dataset": c.dataset,
                            "heading": c.heading,
                        }
                        for c in batch_chunks
                    ],
                )
            self._chroma_collection = col

    def retrieve(self, query: str, top_k: int = 20) -> list[tuple[RunbookChunk, float]]:
        if not self.chunks:
            return []
        q_emb = self._encode_texts([query], fit=False)[0]

        if self.backend == "chroma" and self._chroma_collection is not None:
            res = self._chroma_collection.query(
                query_embeddings=[q_emb.tolist()],
                n_results=min(top_k, len(self.chunks)),
            )
            ids = res.get("ids", [[]])[0]
            dists = res.get("distances", [[]])[0]
            out: list[tuple[RunbookChunk, float]] = []
            for pid, dist in zip(ids, dists):
                chunk = self._chunk_by_id.get(pid)
                if chunk is not None:
                    # Convert cosine distance -> similarity
                    out.append((chunk, float(1.0 - dist)))
            return out

        assert self._embeddings is not None
        sims = self._embeddings @ q_emb
        ranked_idx = np.argsort(-sims)[:top_k]
        return [(self.chunks[int(i)], float(sims[int(i)])) for i in ranked_idx]
