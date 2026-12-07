"""Configuration loading, seeding, and experiment utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch if available."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


class DataConfig(BaseModel):
    dataset: Literal["HDFS_v1", "BGL", "OpenStack"] = "HDFS_v1"
    data_dir: str = "data_cache"
    source: Literal["auto", "loghub", "synthetic"] = "auto"
    subsample_blocks: int = 2000
    max_lines: int = 50000
    window_size: int = 100
    stride: int = 20
    tokenizer_mode: Literal["drain", "bpe"] = "drain"
    bpe_vocab_size: int = 512
    max_seq_len: int = 128
    train_frac: float = 0.5
    val_frac: float = 0.2


class DetectorConfig(BaseModel):
    model_type: Literal["isolation_forest", "lstm", "plain_vae", "xlstm_vae"] = "xlstm_vae"
    embed_dim: int = 64
    hidden_dim: int = 64
    latent_dim: int = 16
    num_layers: int = 2
    num_heads: int = 4
    beta_kl: float = 0.1
    epochs: int = 10
    batch_size: int = 64
    lr: float = 1e-3
    top_k: int = 5
    use_official_xlstm: bool = False


class RAGConfig(BaseModel):
    backend: Literal["memory", "chroma"] = "memory"
    dense_backend: Literal["hash_tfidf", "sentence_transformers"] = "hash_tfidf"
    reranker_backend: Literal["lexical", "cross_encoder"] = "lexical"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rrf_k: int = 60
    top_k_retrieve: int = 20
    top_k_rerank: int = 5


class AgentConfig(BaseModel):
    llm_provider: Literal["mock", "anthropic", "openai", "local"] = "mock"
    llm_model: str = "mock-aiops-v1"
    judge_provider: Literal["mock", "anthropic", "openai", "local"] = "mock"
    judge_model: str = "mock-judge-v1"
    max_retries: int = 2
    evaluator_enabled: bool = True
    cache_dir: str = "artifacts/llm_cache"
    trace_dir: str = "artifacts/traces"


class ExperimentConfig(BaseModel):
    name: str = "default"
    seed: int = 42
    output_dir: str = "results"
    data: DataConfig = Field(default_factory=DataConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    return ExperimentConfig.model_validate(raw)
