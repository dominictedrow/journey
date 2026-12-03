"""Tests for Phase 8 step 3: 8b LLM trunk, numeric embedder, heads, and two-pass model.

Covers doc 08 §6.1–§6.3, §11, and build plan step 3:
- Full-config param count (~67M) & tied embeddings.
- Tiny-config shapes for pretrain, language pass, and price pass.
- Masking: changing numeric values does not change language-pass outputs.
- Hybrid and full layouts produce identical head shapes (including ragged mention batches).
- Delta clipping to ±delta_clip and NaN-safe numeric encoding + Huber loss.
- Config switches: ``attn_residuals``, ``relu``/``gelu``/``swiglu``, gradient checkpointing.
- Tiny-config training step on CPU and on CUDA (``@pytest.mark.gpu``).
"""

from __future__ import annotations

import pytest
import torch

from qt.common import config
from qt.models.llm import (
    DecoderTrunk,
    HeadsSpec,
    LanguageTargets,
    NewsLLM,
    NewsLlmSpec,
    NumericSpec,
    TrunkSpec,
    delta_loss,
    language_loss,
    lm_loss,
)


def _tiny_spec(
    *,
    context: str = "hybrid",
    attn_residuals: bool = False,
    activation: str = "relu",
    checkpointing: bool = False,
) -> NewsLlmSpec:
    d = 32
    trunk = TrunkSpec(
        vocab_size=128,
        layers=2,
        heads=4,
        d=d,
        activation=activation,  # type: ignore[arg-type]
        attn_residuals=attn_residuals,
        dropout=0.0,
        checkpointing=checkpointing,
    )
    numeric = NumericSpec(
        n_assets=5,
        n_asset_features=4,
        n_market_features=3,
        d=d,
        context=context,  # type: ignore[arg-type]
    )
    heads = HeadsSpec(
        d=d,
        n_assets=5,
        n_asset_features=4,
        n_keywords=10,
        sentiment_bins=21,
        n_events=11,
        delta_clip=1.0,
        huber_delta=0.1,
    )
    return NewsLlmSpec(trunk=trunk, numeric=numeric, heads=heads)


def _sample_inputs(
    spec: NewsLlmSpec, batch: int = 2, seq: int = 8, device: torch.device | str = "cpu"
):
    gen = torch.Generator(device="cpu").manual_seed(42)
    text_ids = torch.randint(0, spec.trunk.vocab_size, (batch, seq), generator=gen).to(device)
    text_mask = torch.ones((batch, seq), dtype=torch.bool, device=device)
    text_mask[1, -2:] = False  # exercise padding mask on sample 1

    asset_values = torch.randn(
        (batch, spec.numeric.n_assets, spec.numeric.n_asset_features), generator=gen
    ).to(device)
    market_values = torch.randn((batch, spec.numeric.n_market_features), generator=gen).to(device)

    mentioned = torch.zeros((batch, spec.numeric.n_assets), dtype=torch.bool, device=device)
    mentioned[0, 1] = True
    mentioned[0, 3] = True
    # sample 1 mentions 0 assets -> tests ragged hybrid lengths
    return text_ids, text_mask, asset_values, market_values, mentioned


def test_full_config_trunk_size_and_tied_embeddings() -> None:
    """24L x 8H x 512d with 32k tied vocab should be ~92M params (doc 08 §6.1, D-082)."""
    settings = config.load()
    llm_cfg = settings.config.models.llm
    tok_cfg = settings.config.models.tokenizer
    spec = TrunkSpec.from_cfg(llm_cfg, tok_cfg.vocab)
    trunk = DecoderTrunk(spec)
    n_params = sum(p.numel() for p in trunk.parameters())
    assert 85_000_000 <= n_params <= 100_000_000
    # Tied embeddings: no separate lm_head parameter exists, logits match F.linear with tok_emb.
    assert not hasattr(trunk, "lm_head")
    # FFN biases start at zero (Kaiming init helper).
    assert torch.all(trunk.blocks[0].ffn.w1.bias == 0)
    assert torch.all(trunk.blocks[0].ffn.w2.bias == 0)


@pytest.mark.parametrize("context", ["full", "hybrid"])
def test_shapes_for_both_passes_and_layouts(context: str) -> None:
    spec = _tiny_spec(context=context)
    model = NewsLLM(spec).eval()
    text_ids, text_mask, asset_vals, market_vals, mentioned = _sample_inputs(spec)

    logits = model.pretrain_forward(text_ids, valid_mask=text_mask)
    assert logits.shape == (2, 8, spec.trunk.vocab_size)

    lang_out, delta_out = model(
        text_ids, asset_vals, market_vals, mentioned_mask=mentioned, text_mask=text_mask
    )
    assert lang_out.tickers.shape == (2, 5)
    assert lang_out.keywords.shape == (2, 10)
    assert lang_out.sentiment.shape == (2, 21)
    assert lang_out.event.shape == (2, 11)
    assert lang_out.pooled.shape == (2, 32)
    assert delta_out.asset_delta.shape == (2, 5, 4)
    assert delta_out.market_delta.shape == (2, 3)


def test_hybrid_and_full_produce_identical_head_shapes() -> None:
    spec = _tiny_spec(context="full")
    model = NewsLLM(spec).eval()
    text_ids, text_mask, asset_vals, market_vals, mentioned = _sample_inputs(spec)

    lang_f, delta_f = model(
        text_ids,
        asset_vals,
        market_vals,
        mentioned_mask=mentioned,
        text_mask=text_mask,
        context="full",
    )
    lang_h, delta_h = model(
        text_ids,
        asset_vals,
        market_vals,
        mentioned_mask=mentioned,
        text_mask=text_mask,
        context="hybrid",
    )
    assert lang_f.tickers.shape == lang_h.tickers.shape
    assert lang_f.keywords.shape == lang_h.keywords.shape
    assert lang_f.sentiment.shape == lang_h.sentiment.shape
    assert lang_f.event.shape == lang_h.event.shape
    assert delta_f.asset_delta.shape == delta_h.asset_delta.shape
    assert delta_f.market_delta.shape == delta_h.market_delta.shape


@pytest.mark.parametrize("context", ["full", "hybrid"])
def test_language_pass_invariant_to_numeric_values(context: str) -> None:
    """Doc 08 §11: changing the numbers must not change the language-pass output."""
    spec = _tiny_spec(context=context)
    model = NewsLLM(spec).eval()
    text_ids, text_mask, asset_vals, market_vals, mentioned = _sample_inputs(spec)

    lang_a, delta_a = model(
        text_ids, asset_vals, market_vals, mentioned_mask=mentioned, text_mask=text_mask
    )
    asset_vals_b = asset_vals * 100.0 + 50.0
    market_vals_b = market_vals * -25.0 - 10.0
    lang_b, delta_b = model(
        text_ids, asset_vals_b, market_vals_b, mentioned_mask=mentioned, text_mask=text_mask
    )

    assert torch.equal(lang_a.tickers, lang_b.tickers)
    assert torch.equal(lang_a.keywords, lang_b.keywords)
    assert torch.equal(lang_a.sentiment, lang_b.sentiment)
    assert torch.equal(lang_a.event, lang_b.event)
    assert torch.equal(lang_a.pooled, lang_b.pooled)
    # Price pass MUST respond to changed numbers.
    assert not torch.allclose(delta_a.asset_delta, delta_b.asset_delta)


def test_delta_clipped_and_nan_safe() -> None:
    spec = _tiny_spec(context="hybrid")
    model = NewsLLM(spec).eval()
    # Inflate delta head weights so raw outputs exceed ±1 before clipping.
    with torch.no_grad():
        model.delta_head.per_token.weight.fill_(10.0)
        model.delta_head.summary_to_asset.weight.fill_(10.0)

    text_ids, text_mask, asset_vals, market_vals, mentioned = _sample_inputs(spec)
    asset_vals[0, 0, 0] = float("nan")
    market_vals[1, 1] = float("nan")

    _, delta_out = model(
        text_ids, asset_vals, market_vals, mentioned_mask=mentioned, text_mask=text_mask
    )
    assert torch.isfinite(delta_out.asset_delta).all()
    assert torch.isfinite(delta_out.market_delta).all()
    assert delta_out.asset_delta.abs().max().item() <= spec.heads.delta_clip
    assert delta_out.market_delta.abs().max().item() <= spec.heads.delta_clip

    # NaN targets are ignored cleanly in Huber loss.
    a_tgt = torch.zeros_like(delta_out.asset_delta)
    a_tgt[0, 0, 0] = float("nan")
    m_tgt = torch.zeros_like(delta_out.market_delta)
    m_tgt[1, 1] = float("nan")
    loss = delta_loss(delta_out, a_tgt, m_tgt, huber_delta=spec.heads.huber_delta)
    assert torch.isfinite(loss)


@pytest.mark.parametrize("activation", ["relu", "gelu", "swiglu"])
@pytest.mark.parametrize("attn_residuals", [False, True])
def test_activation_and_attn_residuals_switches(activation: str, attn_residuals: bool) -> None:
    spec = _tiny_spec(activation=activation, attn_residuals=attn_residuals, checkpointing=True)
    model = NewsLLM(spec).train()
    text_ids, text_mask, asset_vals, market_vals, mentioned = _sample_inputs(spec)

    lang_out, delta_out = model(
        text_ids, asset_vals, market_vals, mentioned_mask=mentioned, text_mask=text_mask
    )
    loss = lang_out.pooled.pow(2).mean() + delta_out.asset_delta.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def _run_train_steps(device: torch.device, use_autocast: bool) -> None:
    torch.manual_seed(0)
    spec = _tiny_spec(context="hybrid", checkpointing=True)
    model = NewsLLM(spec).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, fused=(device.type == "cuda"))

    text_ids, text_mask, asset_vals, market_vals, mentioned = _sample_inputs(spec, device=device)
    lm_tgt = torch.roll(text_ids, shifts=-1, dims=1)
    lm_tgt[:, -1] = -100
    lang_tgt = LanguageTargets(
        tickers=mentioned.float(),
        keywords=torch.zeros((2, 10), device=device),
        sentiment=torch.tensor([10, 5], dtype=torch.long, device=device),
        event=torch.tensor([0, 10], dtype=torch.long, device=device),
    )
    a_tgt = torch.zeros((2, 5, 4), device=device)
    m_tgt = torch.zeros((2, 3), device=device)

    losses: list[float] = []
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        if use_autocast:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model.pretrain_forward(text_ids, valid_mask=text_mask)
                lang_out, delta_out = model(
                    text_ids, asset_vals, market_vals, mentioned_mask=mentioned, text_mask=text_mask
                )
                l_lm = lm_loss(logits, lm_tgt)
                l_lang, _ = language_loss(lang_out, lang_tgt)
                l_delta = delta_loss(delta_out, a_tgt, m_tgt, huber_delta=spec.heads.huber_delta)
                total = l_lm + l_lang + l_delta
        else:
            logits = model.pretrain_forward(text_ids, valid_mask=text_mask)
            lang_out, delta_out = model(
                text_ids, asset_vals, market_vals, mentioned_mask=mentioned, text_mask=text_mask
            )
            l_lm = lm_loss(logits, lm_tgt)
            l_lang, _ = language_loss(lang_out, lang_tgt)
            l_delta = delta_loss(delta_out, a_tgt, m_tgt, huber_delta=spec.heads.huber_delta)
            total = l_lm + l_lang + l_delta

        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(total.item()))

    assert all(torch.isfinite(torch.tensor(v)) for v in losses)
    assert losses[-1] < losses[0]


def test_tiny_llm_trains_on_cpu() -> None:
    _run_train_steps(torch.device("cpu"), use_autocast=False)


@pytest.mark.gpu
def test_tiny_llm_trains_on_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    _run_train_steps(torch.device("cuda:0"), use_autocast=True)
