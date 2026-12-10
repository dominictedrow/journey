"""Unit & dual-GPU tests for Stage B2 2-expert article-level MoE LLM."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from qt.common import config
from qt.models.llm.passes import (
    EXPERT_CRYPTO,
    EXPERT_STOCK,
    DigestLlmSpec,
    MoENewsLLM,
    route_article_domain,
)
from qt.models.llm.train import TextOnlySample, finetune_digest_expert


def _tiny_cfg():
    settings = config.load()
    llm_cfg = settings.config.models.llm.model_copy(
        update={"layers": 2, "heads": 2, "d": 32, "sentiment_bins": 5}
    )
    return settings, llm_cfg


def test_route_article_domain() -> None:
    crypto = frozenset({"BTC", "BTC/USD", "ETH", "ETH/USD"})
    assert route_article_domain("edgar_8k", ["AAPL"], crypto) == EXPERT_STOCK
    assert route_article_domain("reuters", ["MSFT", "BTC"], crypto) == EXPERT_STOCK
    assert route_article_domain("crypto_archive", ["BTC/USD"], crypto) == EXPERT_CRYPTO
    assert route_article_domain("cointelegraph", ["ETH"], crypto) == EXPERT_CRYPTO
    assert route_article_domain("decrypt", [], crypto) == EXPERT_CRYPTO
    assert route_article_domain("reuters", ["BTC", "ETH/USD"], crypto) == EXPERT_CRYPTO


def test_moe_news_llm_mixed_batch_parity_and_roundtrip(tmp_path: Path) -> None:
    _, llm_cfg = _tiny_cfg()
    spec = DigestLlmSpec.from_cfg(llm_cfg, vocab_size=64, n_assets=6, n_keywords=10)
    devices = (
        ["cuda:0", "cuda:1"] if torch.cuda.is_available() and torch.cuda.device_count() >= 2
        else ["cpu", "cpu"]
    )
    torch.manual_seed(11)
    moe = MoENewsLLM(spec, devices=devices).eval()

    ids = torch.randint(1, 60, (6, 12), dtype=torch.long, device=moe.home)
    mask = torch.ones((6, 12), dtype=torch.bool, device=moe.home)
    routes = torch.tensor([0, 1, 0, 1, 1, 0], dtype=torch.long, device=moe.home)

    with torch.no_grad():
        out = moe.language_pass(ids, text_mask=mask, route_ids=routes)
        s0 = moe.stock_expert.language_pass(
            ids[[0, 2, 5]].to(moe.stock_device), text_mask=mask[[0, 2, 5]].to(moe.stock_device)
        )
        s1 = moe.crypto_expert.language_pass(
            ids[[1, 3, 4]].to(moe.crypto_device), text_mask=mask[[1, 3, 4]].to(moe.crypto_device)
        )

    assert out.sentiment.device == moe.home
    torch.testing.assert_close(
        out.sentiment[[0, 2, 5]].cpu(), s0.sentiment.cpu(), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        out.sentiment[[1, 3, 4]].cpu(), s1.sentiment.cpu(), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(out.event[[0, 2, 5]].cpu(), s0.event.cpu(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out.event[[1, 3, 4]].cpu(), s1.event.cpu(), atol=1e-5, rtol=1e-5)

    # Save & reload roundtrip
    moe.save_experts(tmp_path)
    assert (tmp_path / "stock_expert.pt").exists()
    assert (tmp_path / "crypto_expert.pt").exists()
    reloaded = MoENewsLLM.load_experts(tmp_path, spec, devices=devices).eval()
    with torch.no_grad():
        out2 = reloaded.language_pass(ids, text_mask=mask, route_ids=routes)
    torch.testing.assert_close(out2.sentiment.cpu(), out.sentiment.cpu(), atol=1e-6, rtol=1e-6)


def test_finetune_digest_expert_smoke(tmp_path: Path) -> None:
    settings, llm_cfg = _tiny_cfg()
    spec = DigestLlmSpec.from_cfg(llm_cfg, vocab_size=64, n_assets=5, n_keywords=8)
    ft_cfg = llm_cfg.finetune.model_copy(
        update={"epochs": 2, "micro_batch": 4, "grad_accum": 1}
    )
    rng = np.random.default_rng(42)
    base = datetime(2024, 1, 2, 12, 0, tzinfo=UTC)

    def _make_samples(n: int, offset: int) -> list[TextOnlySample]:
        out: list[TextOnlySample] = []
        for i in range(n):
            t = base + timedelta(days=offset + i)
            out.append(
                TextOnlySample(
                    article_id=offset + i + 1,
                    released_at=t,
                    known_at=t + timedelta(days=1),
                    text_ids=rng.integers(1, 60, size=10).tolist(),
                    tickers_target=rng.integers(0, 2, size=5).astype(np.float32),
                    keywords_target=rng.integers(0, 2, size=8).astype(np.float32),
                    sentiment_target=int(rng.integers(0, 5)),
                    event_target=int(rng.integers(0, len(llm_cfg.events))),
                )
            )
        return out

    res = finetune_digest_expert(
        spec,
        ft_cfg,
        settings.config.models.resources,
        _make_samples(12, 0),
        _make_samples(4, 20),
        ckpt_dir=tmp_path / "ckpt",
        expert_name="crypto",
        gpu=None,
        check_resources=False,
        resume=False,
    )
    assert res.status == "completed"
    assert res.best_ckpt_path.exists()
    assert np.isfinite(res.best_val_loss)
    assert 0.0 <= res.val_metrics["sentiment_acc"] <= 1.0
