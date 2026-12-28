"""Tests for Phase 8 step 4: pretrain corpus builder, uint16 memmap shards, and LM pretrain loop."""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pytest
import torch

from qt.common import config
from qt.common.config import LlmPretrainCfg, ResourcesCfg, TokenizerCfg
from qt.models import tokenizer as qt_tok
from qt.models.llm.train import PretrainResult, cosine_lr, pretrain_lm
from qt.models.llm.trunk import TrunkSpec
from qt.models.train import memmap
from qt.models.train.resources import ResourceError

# Make scripts/ importable for testing build_pretrain_corpus pure functions.
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_pretrain_corpus as bpc  # noqa: E402


def _tiny_tokenizer() -> qt_tok.Tokenizer:
    cfg = TokenizerCfg(
        vocab=300,
        min_frequency=1,
        special=["<pad>", "<bos>", "<eos>", "<num>", "<mask>", "<sep>"],
    )
    texts = [
        "earnings beat guidance strong revenue growth market rally",
        "federal reserve interest rate decision inflation outlook",
        "quarterly filing merger acquisition balance sheet cash flow",
    ] * 10
    return qt_tok.train(texts, cfg)


def _tiny_pretrain_cfg(corpus_dir: Path, ckpt_dir: Path) -> LlmPretrainCfg:
    return LlmPretrainCfg(
        corpus_dir=str(corpus_dir),
        ckpt_dir=str(ckpt_dir),
        fineweb_dataset="HuggingFaceFW/fineweb-edu",
        fineweb_config="sample-10BT",
        fineweb_tokens=1000,
        edgar_tokens=1000,
        shard_tokens=512,
        val_frac=0.2,
        micro_batch=2,
        grad_accum=2,
        lr=3e-3,
        min_lr=3e-4,
        warmup_steps=2,
        weight_decay=0.01,
        grad_clip=1.0,
        eval_every=2,
        eval_batches=2,
        ckpt_every=2,
        seed=7,
    )


def _res_cfg() -> ResourcesCfg:
    return ResourcesCfg(
        ram_cap_gb=4.0,
        train_blackout_et=["18:00", "19:45"],
        num_workers=0,
        pin_memory_mb=64,
    )


def _make_tiny_corpus(tmp_path: Path, *, shard_tokens: int = 400) -> tuple[Path, int]:
    tok = _tiny_tokenizer()
    docs = [
        "earnings beat guidance strong revenue growth market rally " * 8,
        "federal reserve interest rate decision inflation outlook " * 8,
        "quarterly filing merger acquisition balance sheet cash flow " * 8,
    ] * 6
    out = tmp_path / "corpus"
    manifest = bpc.build_shards(
        [("db_articles", docs, 1200)],
        tok,
        out,
        shard_tokens=shard_tokens,
        val_frac=0.2,
        cutoff_iso="2025-12-01T00:00:00+00:00",
    )
    assert manifest["total_tokens"] > 0
    return out, tok.get_vocab_size()


def test_memmap_u16_roundtrip(tmp_path: Path) -> None:
    arr = np.arange(100, dtype=np.uint16)
    p = memmap.export_u16(arr, tmp_path / "test.u16.npy")
    mm = memmap.open_u16_ro(p)
    assert mm.dtype == np.uint16
    assert np.array_equal(mm, arr)


def test_enforce_cutoff_blocks_post_holdout() -> None:
    holdout = date(2025, 12, 1)
    ok = bpc.enforce_cutoff(datetime(2025, 12, 1, tzinfo=UTC), holdout, holdout_unlock=False)
    assert ok == datetime(2025, 12, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="holdout"):
        bpc.enforce_cutoff(datetime(2025, 12, 2, tzinfo=UTC), holdout, holdout_unlock=False)
    unlocked = bpc.enforce_cutoff(datetime(2025, 12, 2, tzinfo=UTC), holdout, holdout_unlock=True)
    assert unlocked == datetime(2025, 12, 2, tzinfo=UTC)


@pytest.mark.parametrize("shard_tokens,expect_multi", [(5000, False), (300, True)])
def test_build_shards_single_and_multi(
    tmp_path: Path, shard_tokens: int, expect_multi: bool
) -> None:
    tok = _tiny_tokenizer()
    docs = ["earnings beat guidance strong revenue growth market rally " * 6] * 12
    out = tmp_path / f"corpus_{shard_tokens}"
    manifest = bpc.build_shards(
        [("db_articles", docs, 900), ("fineweb_edu", docs, 300)],
        tok,
        out,
        shard_tokens=shard_tokens,
        val_frac=0.2,
        cutoff_iso="2025-12-01T00:00:00+00:00",
    )
    assert (out / "manifest.json").exists()
    assert (out / "tokenizer.json").exists()
    assert manifest["sources"]["db_articles"] <= 900
    assert manifest["sources"]["fineweb_edu"] <= 300
    assert manifest["train_tokens"] + manifest["val_tokens"] == manifest["total_tokens"]
    if expect_multi:
        assert len(manifest["train_shards"]) >= 2
    else:
        assert len(manifest["train_shards"]) == 1
    assert len(manifest["val_shards"]) == 1
    # Verify <eos> tokens were inserted.
    eos_id = manifest["eos_id"]
    shard0 = memmap.open_u16_ro(out / manifest["train_shards"][0])
    assert int((shard0 == eos_id).sum()) >= 1


def test_cosine_lr_warmup_and_decay() -> None:
    assert cosine_lr(0, 10, lr=1e-3, min_lr=1e-4, warmup_steps=2) == pytest.approx(5e-4)
    assert cosine_lr(1, 10, lr=1e-3, min_lr=1e-4, warmup_steps=2) == pytest.approx(1e-3)
    assert cosine_lr(10, 10, lr=1e-3, min_lr=1e-4, warmup_steps=2) == pytest.approx(1e-4)


def test_pretrain_cpu_and_resume(tmp_path: Path) -> None:
    corpus_dir, vocab = _make_tiny_corpus(tmp_path, shard_tokens=400)
    ckpt_dir = tmp_path / "ckpt"
    spec = TrunkSpec(vocab_size=vocab, layers=2, heads=4, d=32, checkpointing=True)
    pre_cfg = _tiny_pretrain_cfg(corpus_dir, ckpt_dir)

    # First run: 3 steps on CPU
    r1: PretrainResult = pretrain_lm(
        spec,
        pre_cfg,
        _res_cfg(),
        corpus_dir=corpus_dir,
        ckpt_dir=ckpt_dir,
        ctx=16,
        total_steps=3,
        gpu=None,
        resume=True,
        check_resources=False,
    )
    assert r1.status == "completed"
    assert r1.step == 3
    assert r1.tokens_seen == 3 * pre_cfg.micro_batch * pre_cfg.grad_accum * 16
    assert r1.ckpt_path.exists()
    assert r1.history_path.exists()

    # Resume to step 6
    r2 = pretrain_lm(
        spec,
        pre_cfg,
        _res_cfg(),
        corpus_dir=corpus_dir,
        ckpt_dir=ckpt_dir,
        ctx=16,
        total_steps=6,
        gpu=None,
        resume=True,
        check_resources=False,
    )
    assert r2.status == "completed"
    assert r2.step == 6
    assert r2.tokens_seen == 6 * pre_cfg.micro_batch * pre_cfg.grad_accum * 16
    lines = [json.loads(ln) for ln in r2.history_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) >= 3
    assert lines[-1]["step"] == 6
    assert np.isfinite(r2.best_val_loss)


def test_pretrain_ram_guard_and_blackout_pause(tmp_path: Path) -> None:
    corpus_dir, vocab = _make_tiny_corpus(tmp_path, shard_tokens=400)
    ckpt_dir = tmp_path / "ckpt"
    spec = TrunkSpec(vocab_size=vocab, layers=2, heads=4, d=32)
    pre_cfg = _tiny_pretrain_cfg(corpus_dir, ckpt_dir)

    # 1. Low RAM refused before starting
    safe_time = datetime(2026, 12, 2, 15, 0, tzinfo=UTC)  # 10:00 ET (not blackout)
    with pytest.raises(ResourceError, match="RAM"):
        pretrain_lm(
            spec,
            pre_cfg,
            _res_cfg(),
            corpus_dir=corpus_dir,
            ckpt_dir=ckpt_dir,
            ctx=16,
            total_steps=4,
            gpu=None,
            check_resources=True,
            now_fn=lambda: safe_time,
            free_ram=1 * 1024**3,
        )

    # 2. Enters blackout window mid-run (step 0 safe, step 1 at 18:30 ET = 23:30 UTC)
    times = iter(
        [
            safe_time,  # check_start
            safe_time,  # step 0 blackout check
            datetime(2026, 12, 2, 23, 30, tzinfo=UTC),  # step 1 blackout check (18:30 ET)
        ]
    )
    res = pretrain_lm(
        spec,
        pre_cfg,
        _res_cfg(),
        corpus_dir=corpus_dir,
        ckpt_dir=ckpt_dir,
        ctx=16,
        total_steps=4,
        gpu=None,
        check_resources=True,
        now_fn=lambda: next(times, datetime(2026, 12, 2, 23, 30, tzinfo=UTC)),
        free_ram=16 * 1024**3,
    )
    assert res.status == "paused_blackout"
    assert res.step == 1
    assert res.ckpt_path.exists()


@pytest.mark.gpu
def test_pretrain_tiny_on_cuda(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    corpus_dir, vocab = _make_tiny_corpus(tmp_path, shard_tokens=400)
    ckpt_dir = tmp_path / "ckpt_cuda"
    spec = TrunkSpec(vocab_size=vocab, layers=2, heads=4, d=32, checkpointing=True)
    pre_cfg = _tiny_pretrain_cfg(corpus_dir, ckpt_dir)
    res = pretrain_lm(
        spec,
        pre_cfg,
        _res_cfg(),
        corpus_dir=corpus_dir,
        ckpt_dir=ckpt_dir,
        ctx=16,
        total_steps=3,
        gpu=0,
        resume=False,
        check_resources=False,
    )
    assert res.status == "completed"
    assert np.isfinite(res.best_val_loss)


def test_real_config_loads_pretrain_block() -> None:
    settings = config.load()
    pre = settings.config.models.llm.pretrain
    assert pre.fineweb_dataset == "HuggingFaceFW/fineweb-edu"
    assert pre.shard_tokens == 50_000_000
