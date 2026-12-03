"""Build uint16 memmap token shards for Phase 8b LLM pretraining (doc 08 §7, D-072).

Combines pre-cutoff DB articles (EDGAR 8-Ks + news archive with ``released_at <= cutoff``) and
FineWeb-Edu (``HuggingFaceFW/fineweb-edu``, ODC-By, streamed from HF Hub), encodes with the
project's 32k byte-level BPE tokenizer, and writes atomic ``uint16`` memmap shards plus a
``manifest.json`` describing shard paths and per-source token counts.

    python scripts/build_pretrain_corpus.py
    python scripts/build_pretrain_corpus.py --no-fineweb --out data/pretrain_corpus_local
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterable, Iterator
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from qt.common import config
from qt.db.conn import connect
from qt.models import tokenizer as qt_tok
from qt.models.train import memmap

MANIFEST_FILE = "manifest.json"


def enforce_cutoff(cutoff: datetime, holdout_start: date, holdout_unlock: bool) -> datetime:
    """Enforce the sealed holdout boundary (D-063): refuse cutoffs after ``holdout.start``."""
    cut_utc = cutoff.astimezone(UTC) if cutoff.tzinfo else cutoff.replace(tzinfo=UTC)
    limit = datetime(holdout_start.year, holdout_start.month, holdout_start.day, tzinfo=UTC)
    if not holdout_unlock and cut_utc > limit:
        raise ValueError(
            f"pretrain cutoff {cut_utc.isoformat()} exceeds sealed holdout.start "
            f"{limit.isoformat()} (holdout.unlock=false)"
        )
    return cut_utc


def _db_article_texts(settings: config.Settings, cutoff: datetime) -> Iterator[str]:
    """Stream pre-cutoff article texts from Postgres without materializing all bodies in RAM."""
    with connect(settings) as conn:
        yield from qt_tok.article_texts(conn, cutoff)


def _fineweb_texts(dataset: str, subset: str) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset(dataset, name=subset, split="train", streaming=True)
    for row in ds:
        txt = row.get("text")
        if txt:
            yield str(txt)


def build_shards(
    sources: list[tuple[str, Iterable[str], int]],
    tok: Tokenizer,
    out_dir: Path,
    *,
    shard_tokens: int,
    val_frac: float,
    eos_token: str = "<eos>",
    cutoff_iso: str = "",
) -> dict:
    """Tokenize ``sources`` into atomic ``uint16`` train/val shards and write ``manifest.json``.

    Each element of ``sources`` is ``(source_name, text_iter, max_tokens)``. Every document is
    terminated with ``eos_token``. If >= 2 shards are produced, shard 0 is reserved as ``val_000``
    and the rest become ``train_###``; if only 1 shard's worth of tokens is produced, the tail
    ``val_frac`` is split into ``val_000`` and the prefix into ``train_000``.
    """
    if tok.get_vocab_size() > np.iinfo(np.uint16).max + 1:
        raise ValueError(f"vocab size {tok.get_vocab_size()} exceeds uint16 capacity (65536)")
    eos_id = tok.token_to_id(eos_token)
    if eos_id is None:
        raise ValueError(f"tokenizer is missing special token {eos_token!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    buf = np.empty(shard_tokens, dtype=np.uint16)
    pos = 0
    raw_shards: list[tuple[Path, int]] = []
    source_counts: dict[str, int] = {}

    def flush(n: int) -> None:
        nonlocal pos
        if n <= 0:
            return
        idx = len(raw_shards)
        p = out_dir / f"shard_{idx:03d}.u16.npy"
        memmap.export_u16(buf[:n], p)
        raw_shards.append((p, n))
        print(f"flushed {p.name} ({n:,} tokens)", flush=True)
        pos = 0

    for name, texts, limit in sources:
        taken = 0
        for doc in texts:
            if taken >= limit:
                break
            ids = tok.encode(doc).ids
            if not ids:
                continue
            ids.append(eos_id)
            rem = limit - taken
            if len(ids) > rem:
                ids = ids[:rem]
            arr = np.asarray(ids, dtype=np.uint16)
            offset = 0
            while offset < len(arr):
                space = shard_tokens - pos
                take = min(space, len(arr) - offset)
                buf[pos : pos + take] = arr[offset : offset + take]
                pos += take
                offset += take
                if pos == shard_tokens:
                    flush(pos)
            taken += len(arr)
        source_counts[name] = taken

    flush(pos)
    if not raw_shards:
        raise ValueError("no tokens written from any source")

    train_paths: list[str] = []
    val_paths: list[str] = []
    train_tokens = 0
    val_tokens = 0

    if len(raw_shards) == 1:
        raw_path, n_total = raw_shards[0]
        only = np.load(raw_path)  # regular load closes handle immediately (Windows-safe)
        n_val = max(1, int(round(n_total * val_frac)))
        if n_val >= n_total:
            raise ValueError(f"corpus too small ({n_total} tokens) to split train/val")
        n_train = n_total - n_val
        t_path = out_dir / "train_000.u16.npy"
        v_path = out_dir / "val_000.u16.npy"
        memmap.export_u16(only[:n_train], t_path)
        memmap.export_u16(only[n_train:], v_path)
        raw_path.unlink(missing_ok=True)
        train_paths.append(t_path.name)
        val_paths.append(v_path.name)
        train_tokens, val_tokens = n_train, n_val
    else:
        # Reserve the last shard for validation so early shards are train_000..train_N.
        val_src, val_tokens = raw_shards[-1]
        val_dst = out_dir / "val_000.u16.npy"
        val_src.replace(val_dst)
        val_paths.append(val_dst.name)
        for i, (src, n_tok) in enumerate(raw_shards[:-1]):
            dst = out_dir / f"train_{i:03d}.u16.npy"
            train_tokens += n_tok
            src.replace(dst)
            train_paths.append(dst.name)

    tok_path = qt_tok.save(tok, out_dir)
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()[:16]
    manifest = {
        "cutoff": cutoff_iso,
        "vocab_size": tok.get_vocab_size(),
        "eos_id": eos_id,
        "tokenizer_sha": tok_sha,
        "train_shards": train_paths,
        "val_shards": val_paths,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "total_tokens": train_tokens + val_tokens,
        "sources": source_counts,
    }
    (out_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=None, help="output directory for u16 shards")
    ap.add_argument("--tokenizer", type=Path, default=None, help="dir with existing tokenizer.json")
    ap.add_argument("--cutoff", type=str, default=None, help="ISO UTC cutoff (default holdout)")
    ap.add_argument("--no-fineweb", action="store_true", help="skip FineWeb-Edu download")
    ap.add_argument("--no-db", action="store_true", help="skip DB articles (EDGAR + news)")
    args = ap.parse_args(argv)

    settings = config.load()
    llm_cfg = settings.config.models.llm
    pre_cfg = llm_cfg.pretrain
    tok_cfg = settings.config.models.tokenizer
    holdout = settings.config.validation.holdout

    out_dir = args.out or Path(pre_cfg.corpus_dir)
    raw_cut = (
        datetime.fromisoformat(args.cutoff)
        if args.cutoff
        else datetime(holdout.start.year, holdout.start.month, holdout.start.day, tzinfo=UTC)
    )
    cutoff = enforce_cutoff(raw_cut, holdout.start, holdout.unlock)

    if args.tokenizer is not None:
        tok = qt_tok.load(args.tokenizer)
    elif (out_dir / qt_tok.FILE).exists():
        tok = qt_tok.load(out_dir)
    else:
        print(
            f"training 32k BPE tokenizer on pre-cutoff articles (<= {cutoff.date()})...",
            flush=True,
        )
        with connect(settings) as conn:
            tok = qt_tok.train(qt_tok.article_texts(conn, cutoff), tok_cfg)
        print(f"tokenizer trained (vocab={tok.get_vocab_size()})", flush=True)

    sources: list[tuple[str, Iterable[str], int]] = []
    if not args.no_db:
        sources.append(
            ("db_articles", _db_article_texts(settings, cutoff), int(pre_cfg.edgar_tokens))
        )
    if not args.no_fineweb:
        sources.append(
            (
                "fineweb_edu",
                _fineweb_texts(pre_cfg.fineweb_dataset, pre_cfg.fineweb_config),
                int(pre_cfg.fineweb_tokens),
            )
        )

    manifest = build_shards(
        sources,
        tok,
        out_dir,
        shard_tokens=pre_cfg.shard_tokens,
        val_frac=pre_cfg.val_frac,
        cutoff_iso=cutoff.isoformat(),
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
