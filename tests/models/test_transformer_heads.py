"""Unit tests for separate equity/crypto readout heads on VoteTransformer."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from qt.common.config import VoteTransformerCfg
from qt.models.votes.transformer import MARKET_TO_ID, VoteTransformer


def _tiny_cfg() -> VoteTransformerCfg:
    return VoteTransformerCfg(
        window_days=8,
        layers=2,
        heads=4,
        d=32,
        activation="gelu",
        conv_kernel=3,
        attn_residuals=False,
        min_news_months=0,
        micro_batch=8,
    )


def _make_batch(
    market_flags: list[int],
    *,
    n_num_features: int = 4,
    window_days: int = 8,
    l_max: int = 5,
    vocab_size: int = 32,
    n_events: int = 6,
    n_sentiment_bins: int = 5,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    b = len(market_flags)
    return {
        "x": torch.randn((b, n_num_features, 2, window_days), generator=g),
        "keyword_ids": torch.randint(1, vocab_size, (b, l_max), generator=g),
        "event_ids": torch.randint(0, n_events, (b, l_max), generator=g),
        "sentiment_ids": torch.randint(0, n_sentiment_bins, (b, l_max), generator=g),
        "ticker_flags": torch.randint(0, 2, (b, l_max), generator=g).float(),
        "word_mask": torch.ones((b, l_max), dtype=torch.bool),
        "market_flag": torch.tensor(market_flags, dtype=torch.long),
    }


def _make_model(
    *,
    separate_market_heads: bool | None = None,
    cfg: VoteTransformerCfg | SimpleNamespace | None = None,
    seed: int = 42,
) -> VoteTransformer:
    torch.manual_seed(seed)
    model_cfg = _tiny_cfg() if cfg is None else cfg
    model = VoteTransformer(
        n_num_features=4,
        vocab_size=32,
        n_events=6,
        n_sentiment_bins=5,
        cfg=model_cfg,  # type: ignore[arg-type]
        dropout=0.0,
        separate_market_heads=separate_market_heads,
    )
    model.eval()
    return model


def test_separate_heads_shape_and_strict_routing() -> None:
    model = _make_model(separate_market_heads=True)
    assert model.separate_market_heads is True
    assert model.head is None
    assert model.equity_head is not None
    assert model.crypto_head is not None

    eq_id = MARKET_TO_ID["equity"]
    cr_id = MARKET_TO_ID["crypto"]
    flags = [eq_id, cr_id, eq_id, cr_id, cr_id]
    batch = _make_batch(flags, seed=1)

    with torch.no_grad():
        logits_base = model(**batch)
    assert logits_base.shape == (len(flags), 3)

    # Perturbing crypto_head must change only crypto samples and leave equity samples identical.
    with torch.no_grad():
        model.crypto_head.weight.add_(5.0)
        model.crypto_head.bias.add_(2.5)
        logits_after_cr = model(**batch)

    eq_idx = [i for i, f in enumerate(flags) if f == eq_id]
    cr_idx = [i for i, f in enumerate(flags) if f == cr_id]
    assert torch.equal(logits_base[eq_idx], logits_after_cr[eq_idx])
    assert not torch.allclose(logits_base[cr_idx], logits_after_cr[cr_idx])

    # Perturbing equity_head must change only equity samples and leave crypto samples identical.
    with torch.no_grad():
        model.equity_head.weight.add_(-3.0)
        model.equity_head.bias.add_(-1.5)
        logits_after_eq = model(**batch)

    assert torch.equal(logits_after_cr[cr_idx], logits_after_eq[cr_idx])
    assert not torch.allclose(logits_after_cr[eq_idx], logits_after_eq[eq_idx])


def test_gradient_isolation_equity_only_batch() -> None:
    model = _make_model(separate_market_heads=True, seed=7)
    model.train()
    assert model.equity_head is not None
    assert model.crypto_head is not None

    batch = _make_batch([MARKET_TO_ID["equity"]] * 4, seed=2)
    logits = model(**batch)
    loss = logits.pow(2).sum()
    loss.backward()

    assert model.equity_head.weight.grad is not None
    assert model.equity_head.bias.grad is not None
    assert float(model.equity_head.weight.grad.abs().sum()) > 0.0
    assert float(model.equity_head.bias.grad.abs().sum()) > 0.0

    assert model.crypto_head.weight.grad is not None
    assert model.crypto_head.bias.grad is not None
    assert torch.all(model.crypto_head.weight.grad == 0.0)
    assert torch.all(model.crypto_head.bias.grad == 0.0)


def test_gradient_isolation_crypto_only_batch() -> None:
    model = _make_model(separate_market_heads=True, seed=8)
    model.train()
    assert model.equity_head is not None
    assert model.crypto_head is not None

    batch = _make_batch([MARKET_TO_ID["crypto"]] * 4, seed=3)
    logits = model(**batch)
    loss = logits.pow(2).sum()
    loss.backward()

    assert model.crypto_head.weight.grad is not None
    assert model.crypto_head.bias.grad is not None
    assert float(model.crypto_head.weight.grad.abs().sum()) > 0.0
    assert float(model.crypto_head.bias.grad.abs().sum()) > 0.0

    assert model.equity_head.weight.grad is not None
    assert model.equity_head.bias.grad is not None
    assert torch.all(model.equity_head.weight.grad == 0.0)
    assert torch.all(model.equity_head.bias.grad == 0.0)


def test_backward_compatibility_shared_head() -> None:
    base_data = _tiny_cfg().model_dump()
    base_data.pop("separate_market_heads", None)
    cfg_without_attr = SimpleNamespace(**base_data)

    model_no_attr = _make_model(cfg=cfg_without_attr, separate_market_heads=None, seed=99)
    model_explicit_false = _make_model(separate_market_heads=False, seed=99)

    assert model_no_attr.separate_market_heads is False
    assert model_no_attr.head is not None
    assert model_no_attr.equity_head is None
    assert model_no_attr.crypto_head is None

    assert model_explicit_false.separate_market_heads is False
    assert model_explicit_false.head is not None
    assert model_explicit_false.equity_head is None
    assert model_explicit_false.crypto_head is None

    batch = _make_batch([MARKET_TO_ID["equity"], MARKET_TO_ID["crypto"]], seed=4)
    with torch.no_grad():
        out_no_attr = model_no_attr(**batch)
        out_explicit = model_explicit_false(**batch)

    assert out_no_attr.shape == (2, 3)
    assert torch.equal(out_no_attr, out_explicit)


def test_cfg_flag_and_kwarg_override() -> None:
    base_data = _tiny_cfg().model_dump()
    cfg_true = SimpleNamespace(**{**base_data, "separate_market_heads": True})
    cfg_false = SimpleNamespace(**{**base_data, "separate_market_heads": False})

    m_from_cfg_true = _make_model(cfg=cfg_true, separate_market_heads=None)
    assert m_from_cfg_true.separate_market_heads is True
    assert m_from_cfg_true.head is None
    assert m_from_cfg_true.equity_head is not None
    assert m_from_cfg_true.crypto_head is not None

    m_override_false = _make_model(cfg=cfg_true, separate_market_heads=False)
    assert m_override_false.separate_market_heads is False
    assert m_override_false.head is not None
    assert m_override_false.equity_head is None
    assert m_override_false.crypto_head is None

    m_override_true = _make_model(cfg=cfg_false, separate_market_heads=True)
    assert m_override_true.separate_market_heads is True
    assert m_override_true.head is None
    assert m_override_true.equity_head is not None
    assert m_override_true.crypto_head is not None
