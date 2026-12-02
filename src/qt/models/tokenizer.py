"""Byte-level BPE tokenizer shared by the SVM and the LLM (doc 08 §3, D-071).

Trained once per model version on text released up to the training cutoff, and saved as
``tokenizer.json`` in that version's folder (``registry.model_dir``). Byte-level means any input
string encodes (no unknown token) and decodes back exactly.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from datetime import datetime
from pathlib import Path

import psycopg
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from qt.common.config import TokenizerCfg

FILE = "tokenizer.json"


def article_texts(conn: psycopg.Connection, cutoff: datetime) -> Iterator[str]:
    """Title + body of every article released at or before ``cutoff`` (the PIT guard), in a
    fixed order so the same cutoff always trains the same tokenizer."""
    cur = conn.execute("SELECT title, body FROM articles WHERE released_at <= %s "
                       "ORDER BY article_id", (cutoff,))  # fmt: skip
    for title, body in cur:
        text = "\n".join(t for t in (title, body) if t)
        if text:
            yield text


def train(texts: Iterable[str], cfg: TokenizerCfg) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=cfg.vocab, min_frequency=cfg.min_frequency, special_tokens=cfg.special,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    )  # fmt: skip
    tok.train_from_iterator(texts, trainer)
    return tok


def save(tok: Tokenizer, version_dir: Path) -> Path:
    version_dir.mkdir(parents=True, exist_ok=True)
    path = version_dir / FILE
    tok.save(str(path))
    return path


def load(version_dir: Path) -> Tokenizer:
    return Tokenizer.from_file(str(version_dir / FILE))
