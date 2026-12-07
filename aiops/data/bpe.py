"""Byte-Level BPE tokenizer for the parser-free ablation path."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer


class ByteLevelBPETokenizer:
    """Parser-free Byte-Level BPE tokenizer mapping raw log lines to bounded token sequences."""

    def __init__(self, vocab_size: int = 512, max_tokens_per_line: int = 24) -> None:
        self.vocab_size = vocab_size
        self.max_tokens_per_line = max_tokens_per_line
        self._tokenizer = Tokenizer(BPE(unk_token="<UNK>"))
        self._tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        self._trained = False

    def fit(self, lines: Iterable[str]) -> "ByteLevelBPETokenizer":
        """Train Byte-Level BPE merges on raw log lines."""
        trainer = BpeTrainer(
            vocab_size=self.vocab_size,
            min_frequency=2,
            special_tokens=["<PAD>", "<UNK>", "<SEP>"],
        )
        self._tokenizer.train_from_iterator(lines, trainer=trainer)
        self._trained = True
        return self

    def encode_line(self, line: str) -> list[int]:
        """Encode a single raw log line into BPE token IDs (1-indexed shifted from PAD=0)."""
        if not self._trained:
            raise RuntimeError("ByteLevelBPETokenizer must be fitted before calling encode_line.")
        ids = self._tokenizer.encode(line).ids[: self.max_tokens_per_line]
        # Ensure 0 stays reserved for PAD
        return [i if i > 0 else 1 for i in ids]

    def encode_window(self, lines: list[str], max_seq_len: int = 128) -> list[int]:
        """Concatenate line BPE tokens separated by <SEP> (id=2) up to max_seq_len."""
        sep_id = self._tokenizer.token_to_id("<SEP>") or 2
        seq: list[int] = []
        for idx, line in enumerate(lines):
            if idx > 0 and len(seq) < max_seq_len:
                seq.append(sep_id)
            toks = self.encode_line(line)
            remaining = max_seq_len - len(seq)
            if remaining <= 0:
                break
            seq.extend(toks[:remaining])
        return seq

    @property
    def actual_vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(path))

    @classmethod
    def load(cls, path: str | Path, max_tokens_per_line: int = 24) -> "ByteLevelBPETokenizer":
        tok = Tokenizer.from_file(str(path))
        obj = cls(vocab_size=tok.get_vocab_size(), max_tokens_per_line=max_tokens_per_line)
        obj._tokenizer = tok
        obj._trained = True
        return obj
