"""Wave 5 PyTorch kernels & VRAM hygiene unit tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from qt.common.config import MetaModelCfg, VoteTransformerCfg
from qt.models.delta_mlp.model import _masked_huber, delta_mlp_loss
from qt.models.llm.heads import HeadsSpec
from qt.models.llm.infer import _release_cuda_resources
from qt.models.llm.numeric import NumericSpec
from qt.models.llm.passes import (
    DigestExpert,
    DigestLlmSpec,
    MoENewsLLM,
    NewsLLM,
    NewsLlmSpec,
)
from qt.models.llm.trunk import DecoderTrunk, TrunkSpec
from qt.models.meta.data import MetaScaler
from qt.models.meta.model import (
    MetaLearner,
    cross_sectional_rank_loss,
    masked_huber_loss,
)
from qt.models.train.comm import default_staging_pool
from qt.models.train.streaming import StreamingScaler
from qt.models.votes.cnn1 import cnn1_vote_loss, masked_aux_huber_loss
from qt.models.votes.transformer import VoteTransformer


# ---------------------------------------------------------------- 1. Sync-free loss parity
def _ref_cnn1_vote_loss(
    logits: torch.Tensor,
    y_cls: torch.Tensor,
    *,
    class_weights: torch.Tensor | None = None,
    directional_loss_weight: float = 0.0,
    focal_gamma: float = 0.0,
) -> torch.Tensor:
    if focal_gamma > 0.0:
        ce_raw = F.cross_entropy(logits, y_cls, reduction="none")
        pt = torch.exp(-ce_raw).clamp(min=1e-7, max=1.0)
        per_sample = ((1.0 - pt) ** float(focal_gamma)) * ce_raw
        if class_weights is not None:
            per_sample = per_sample * class_weights[y_cls]
        ce = per_sample.mean()
    else:
        ce = F.cross_entropy(logits, y_cls, weight=class_weights)
    if directional_loss_weight <= 0.0:
        return ce
    non_flat = y_cls != 1
    if not torch.any(non_flat):
        return ce
    dir_logit = logits[non_flat, 2] - logits[non_flat, 0]
    dir_target = (y_cls[non_flat] == 2).to(dtype=dir_logit.dtype)
    return ce + float(directional_loss_weight) * F.binary_cross_entropy_with_logits(
        dir_logit, dir_target
    )


@pytest.mark.parametrize(
    "y_vals",
    [
        [1, 1, 1, 1],  # all-flat (empty non_flat mask)
        [0, 2, 1, 2, 0, 1],  # mixed
        [0, 0, 2, 2],  # all non-flat
    ],
)
@pytest.mark.parametrize("focal_gamma", [0.0, 1.5])
def test_cnn1_vote_loss_sync_free_parity(y_vals: list[int], focal_gamma: float) -> None:
    torch.manual_seed(7)
    base_logits = torch.randn(len(y_vals), 3)
    y_cls = torch.tensor(y_vals, dtype=torch.long)
    cw = torch.tensor([1.2, 0.8, 1.1], dtype=torch.float32)

    l1 = base_logits.clone().requires_grad_(True)
    l2 = base_logits.clone().requires_grad_(True)

    got = cnn1_vote_loss(
        l1, y_cls, class_weights=cw, directional_loss_weight=0.35, focal_gamma=focal_gamma
    )
    ref = _ref_cnn1_vote_loss(
        l2, y_cls, class_weights=cw, directional_loss_weight=0.35, focal_gamma=focal_gamma
    )
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)

    got.backward()
    ref.backward()
    assert l1.grad is not None and l2.grad is not None
    assert torch.isfinite(l1.grad).all()
    torch.testing.assert_close(l1.grad, l2.grad, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "targets",
    [
        [float("nan"), float("nan"), float("inf")],  # all invalid
        [0.05, float("nan"), -0.12, float("-inf"), 0.3],  # partial
        [0.1, -0.2, 0.3],  # all finite
    ],
)
def test_masked_aux_huber_loss_sync_free_parity(targets: list[float]) -> None:
    torch.manual_seed(11)
    base_pred = torch.randn(len(targets))
    y_cont = torch.tensor(targets, dtype=torch.float32)

    p1 = base_pred.clone().requires_grad_(True)
    p2 = base_pred.clone().requires_grad_(True)

    got = masked_aux_huber_loss(p1, y_cont, beta=0.5)
    mask = torch.isfinite(y_cont)
    ref = (
        F.smooth_l1_loss(p2[mask], y_cont[mask], beta=0.5)
        if torch.any(mask)
        else p2.sum() * 0.0
    )
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)

    got.backward()
    ref.backward()
    assert p1.grad is not None and p2.grad is not None
    assert torch.isfinite(p1.grad).all()
    torch.testing.assert_close(p1.grad, p2.grad, atol=1e-6, rtol=1e-6)


def test_delta_mlp_loss_sync_free_parity() -> None:
    torch.manual_seed(13)
    pa_base = torch.randn(3, 4, 5)
    pm_base = torch.randn(3, 6)

    # Case 1: all NaN targets -> exact 0 with finite zero grads
    ta_nan = torch.full_like(pa_base, float("nan"))
    tm_nan = torch.full_like(pm_base, float("nan"))
    pa1 = pa_base.clone().requires_grad_(True)
    pm1 = pm_base.clone().requires_grad_(True)
    loss_nan = delta_mlp_loss(pa1, pm1, ta_nan, tm_nan, huber_delta=0.1)
    assert float(loss_nan.item()) == 0.0
    loss_nan.backward()
    assert pa1.grad is not None and torch.all(pa1.grad == 0.0)
    assert pm1.grad is not None and torch.all(pm1.grad == 0.0)

    # Case 2: mixed finite + NaN + inf targets -> exact match to indexed F.huber_loss
    ta = torch.randn_like(pa_base)
    ta[0, :, 1] = float("nan")
    ta[2, 2, 2] = float("inf")
    tm = torch.randn_like(pm_base)
    tm[1, :3] = float("nan")

    pa2 = pa_base.clone().requires_grad_(True)
    pm2 = pm_base.clone().requires_grad_(True)
    pa_ref = pa_base.clone().requires_grad_(True)
    pm_ref = pm_base.clone().requires_grad_(True)

    got = delta_mlp_loss(pa2, pm2, ta, tm, huber_delta=0.25)
    va = torch.isfinite(ta)
    vm = torch.isfinite(tm)
    ref = F.huber_loss(pa_ref[va], ta[va], delta=0.25) + F.huber_loss(
        pm_ref[vm], tm[vm], delta=0.25
    )
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)
    got.backward()
    ref.backward()
    assert pa2.grad is not None and pa_ref.grad is not None
    assert pm2.grad is not None and pm_ref.grad is not None
    torch.testing.assert_close(pa2.grad, pa_ref.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pm2.grad, pm_ref.grad, atol=1e-6, rtol=1e-6)
    assert torch.isfinite(_masked_huber(pa_base, ta_nan, 0.1))


@pytest.mark.parametrize("kind", ["listnet", "corr"])
def test_meta_losses_sync_free_parity(kind: str) -> None:
    torch.manual_seed(17)
    # Batch with: day 0 = 4 valid, day 1 = 1 valid (<2, invalid for rank), day 2 = 0 valid
    pred_base = torch.randn(3, 5)
    target = torch.randn(3, 5)
    target[0, 4] = float("nan")
    target[2, :] = float("nan")
    mask = torch.tensor(
        [
            [True, True, True, True, False],
            [True, False, False, False, False],
            [False, False, False, False, False],
        ],
        dtype=torch.bool,
    )

    p1 = pred_base.clone().requires_grad_(True)
    got_huber = masked_huber_loss(p1, target, mask, delta=0.5)
    m_all = mask & torch.isfinite(target)
    p_ref = pred_base.clone().requires_grad_(True)
    ref_huber = F.huber_loss(p_ref[m_all], target[m_all], delta=0.5)
    torch.testing.assert_close(got_huber, ref_huber, atol=1e-6, rtol=1e-6)
    got_huber.backward()
    ref_huber.backward()
    assert p1.grad is not None and p_ref.grad is not None
    torch.testing.assert_close(p1.grad, p_ref.grad, atol=1e-6, rtol=1e-6)

    # Ranking loss on mixed valid/invalid days
    pr1 = pred_base.clone().requires_grad_(True)
    got_rank = cross_sectional_rank_loss(pr1, target, mask, kind=kind, temperature=0.8)
    # Reference: only day 0 (first 4 entries) is valid
    pr_ref = pred_base.clone().requires_grad_(True)
    p0 = pr_ref[0, :4]
    y0 = target[0, :4]
    if kind == "listnet":
        q = torch.softmax(y0 / 0.8, dim=-1)
        lp = torch.log_softmax(p0 / 0.8, dim=-1)
        ref_rank = -(q * lp).sum()
    else:
        dp = p0 - p0.mean()
        dy = y0 - y0.mean()
        denom = torch.sqrt((dp * dp).sum() + 1e-8) * torch.sqrt((dy * dy).sum() + 1e-8)
        corr = ((dp * dy).sum() / denom).clamp(-1.0, 1.0)
        ref_rank = 1.0 - corr
    torch.testing.assert_close(got_rank, ref_rank, atol=1e-6, rtol=1e-6)
    got_rank.backward()
    ref_rank.backward()
    assert pr1.grad is not None and pr_ref.grad is not None
    assert torch.isfinite(pr1.grad).all()
    torch.testing.assert_close(pr1.grad, pr_ref.grad, atol=1e-6, rtol=1e-6)

    # All-invalid days -> exact 0 and finite zero grad
    p_empty = pred_base.clone().requires_grad_(True)
    empty_mask = torch.zeros_like(mask)
    loss_empty = cross_sectional_rank_loss(p_empty, target, empty_mask, kind=kind)
    assert float(loss_empty.item()) == 0.0
    loss_empty.backward()
    assert p_empty.grad is not None and torch.all(p_empty.grad == 0.0)


# -------------------------------------------------------- 2. DecoderTrunk RoPE + FlashAttention
def test_decoder_trunk_rope_cache_and_right_padded_equivalence() -> None:
    torch.manual_seed(21)
    trunk_spec = TrunkSpec(vocab_size=64, layers=2, heads=4, d=32, dropout=0.0)
    trunk = DecoderTrunk(trunk_spec).eval()

    # Right-padded batch: seq 0 has 7 tokens, seq 1 has 4 tokens, seq 2 has 10 tokens
    ids = torch.randint(1, 64, (3, 10))
    ids[0, 7:] = 0
    ids[1, 4:] = 0
    valid_mask = torch.zeros((3, 10), dtype=torch.bool)
    valid_mask[0, :7] = True
    valid_mask[1, :4] = True
    valid_mask[2, :10] = True

    emb = trunk.embed_tokens(ids)
    with torch.inference_mode():
        h_fast = trunk.forward_embeds(emb, valid_mask=None)
        h_masked = trunk.forward_embeds(emb, valid_mask=valid_mask)

    # Every real token position must match identically because causal attention never
    # attends to future (trailing pad) positions.
    torch.testing.assert_close(h_fast[valid_mask], h_masked[valid_mask], atol=1e-5, rtol=1e-5)

    # RoPE cache grew to 10 and is reused for shorter sequences without reallocating.
    assert trunk._rope_max_len == 10
    cached_cos_id = id(trunk._rope_cos_cache)
    with torch.inference_mode():
        _ = trunk.forward_embeds(emb[:, :6, :], valid_mask=None)
    assert id(trunk._rope_cos_cache) == cached_cos_id

    # Cache populated inside inference_mode must still work cleanly in training autograd!
    trunk.train()
    emb_tr = trunk.embed_tokens(ids[:, :8])
    out_tr = trunk.forward_embeds(emb_tr, valid_mask=None)
    out_tr.sum().backward()
    assert trunk.tok_emb.weight.grad is not None
    assert torch.isfinite(trunk.tok_emb.weight.grad).all()

    # Verify DigestExpert & NewsLLM language_pass outputs are invariant to trailing pad values.
    heads_spec = HeadsSpec(d=32, n_assets=4, n_asset_features=2, n_keywords=5)
    expert = DigestExpert(DigestLlmSpec(trunk=trunk_spec, heads=heads_spec)).eval()
    ids_alt = ids.clone()
    ids_alt[0, 7:] = 63
    ids_alt[1, 4:] = 42
    with torch.inference_mode():
        out_a = expert.language_pass(ids, text_mask=valid_mask)
        out_b = expert.language_pass(ids_alt, text_mask=valid_mask)
    torch.testing.assert_close(out_a.tickers, out_b.tickers, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_a.sentiment, out_b.sentiment, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_a.pooled, out_b.pooled, atol=1e-5, rtol=1e-5)

    num_spec = NumericSpec(n_assets=4, n_asset_features=2, n_market_features=2, d=32)
    news_llm = NewsLLM(NewsLlmSpec(trunk=trunk_spec, numeric=num_spec, heads=heads_spec)).eval()
    with torch.inference_mode():
        na = news_llm.language_pass(ids, text_mask=valid_mask)
        nb = news_llm.language_pass(ids_alt, text_mask=valid_mask)
    torch.testing.assert_close(na.tickers, nb.tickers, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(na.pooled, nb.pooled, atol=1e-5, rtol=1e-5)


# -------------------------------------------------------- 3. Scaler device caches & staging cleanup
def test_streaming_and_meta_scaler_device_cache() -> None:
    mean = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    std = np.array([0.5, 1.0, 2.0], dtype=np.float32)
    dev = torch.device("cpu")

    s_scaler = StreamingScaler(mean=mean, std=std)
    x = torch.tensor([[2.0, 4.0, 7.0], [float("nan"), 2.0, 3.0]], dtype=torch.float32)
    z1 = s_scaler.transform_tensor(x)
    assert dev in s_scaler._dev_cache
    first_pair = s_scaler._dev_cache[dev]
    z2 = s_scaler.transform_tensor(x)
    assert s_scaler._dev_cache[dev] is first_pair
    torch.testing.assert_close(z1, z2)
    s_scaler.clear_device_cache()
    assert len(s_scaler._dev_cache) == 0

    m_scaler = MetaScaler(mean=mean, std=std)
    xm = x.unsqueeze(0)  # (1, 2, 3)
    mask = torch.tensor([[True, False]])
    zm1 = m_scaler.transform_tensor(xm, mask)
    assert dev in m_scaler._dev_cache
    m_pair = m_scaler._dev_cache[dev]
    zm2 = m_scaler.transform_tensor(xm, mask)
    assert m_scaler._dev_cache[dev] is m_pair
    torch.testing.assert_close(zm1, zm2)
    assert torch.all(zm1[0, 1] == 0.0)
    m_scaler.clear_device_cache()
    assert len(m_scaler._dev_cache) == 0


def test_moe_cpu_route_ids_and_staging_pool_cleanup() -> None:
    torch.manual_seed(31)
    spec = DigestLlmSpec(
        trunk=TrunkSpec(vocab_size=32, layers=1, heads=2, d=16, dropout=0.0),
        heads=HeadsSpec(d=16, n_assets=3, n_asset_features=1, n_keywords=4),
    )
    moe = MoENewsLLM(spec, devices=("cpu", "cpu")).eval()
    ids = torch.randint(1, 32, (4, 6))
    mask = torch.ones((4, 6), dtype=torch.bool)
    route_cpu = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    with torch.inference_mode():
        out = moe.language_pass(ids, text_mask=mask, route_ids=route_cpu)
    assert out.tickers.shape == (4, 3)
    assert torch.isfinite(out.tickers).all()

    pool = default_staging_pool()
    buf = pool.acquire((4, 4), torch.float32)
    pool.release(buf)
    assert pool.cached_bytes > 0
    _release_cuda_resources()
    assert pool.cached_bytes == 0


# ---------------------------------------------------------------- 4. Unpadded SDPA parity
def test_vote_transformer_unpadded_sdpa_parity() -> None:
    torch.manual_seed(41)
    cfg = VoteTransformerCfg(
        d=32,
        layers=2,
        heads=4,
        activation="gelu",
        conv_kernel=3,
        window_days=16,
        min_news_months=1,
        micro_batch=4,
    )
    model = VoteTransformer(
        n_num_features=5,
        vocab_size=16,
        n_events=4,
        n_sentiment_bins=5,
        cfg=cfg,
        dropout=0.0,
    ).eval()

    b = 3
    x = torch.randn(b, 5, 2, 16)
    empty_kw = torch.zeros((b, 0), dtype=torch.long)
    empty_ev = torch.zeros((b, 0), dtype=torch.long)
    empty_se = torch.zeros((b, 0), dtype=torch.long)
    empty_tf = torch.zeros((b, 0), dtype=torch.float32)
    empty_wm = torch.zeros((b, 0), dtype=torch.bool)
    mkt = torch.tensor([0, 1, 0], dtype=torch.long)

    with torch.inference_mode():
        out_fast = model(x, empty_kw, empty_ev, empty_se, empty_tf, empty_wm, mkt)

        # Compare against explicit all-True mask through the same encoder blocks
        num_tok = model._encode_numeric(x)
        cls_tok = model.cls_token.expand(b, 1, -1).to(dtype=num_tok.dtype)
        mkt_tok = (model.market_emb(mkt) + model.type_emb.weight[2]).unsqueeze(1).to(
            dtype=num_tok.dtype
        )
        seq = torch.cat([cls_tok, num_tok, mkt_tok], dim=1)
        all_true_mask = torch.ones((b, 1, 1, seq.shape[1]), dtype=torch.bool)
        h = seq
        for blk in model.blocks:
            h = blk(h, all_true_mask)
        out_masked = model.head(model.ln_f(h[:, 0]))

    torch.testing.assert_close(out_fast, out_masked, atol=1e-5, rtol=1e-5)


def test_meta_learner_unpadded_b1_sdpa_parity() -> None:
    torch.manual_seed(43)
    cfg = MetaModelCfg(d=32, layers=2, heads=4, activation="relu", huber_delta=0.5, micro_batch=4)
    model = MetaLearner(in_dim=8, cfg=cfg, n_asset_classes=4, dropout=0.0).eval()

    x = torch.randn(1, 7, 8)
    cls = torch.randint(0, 4, (1, 7))
    mask = torch.ones((1, 7), dtype=torch.bool)

    with torch.inference_mode():
        out_fast = model(x, cls, mask)

        # Reference using explicit _build_attn_mask
        token_mask_f = mask.unsqueeze(-1).to(dtype=x.dtype)
        h = model.in_norm(model.in_proj(x) + model.class_emb(cls)) * token_mask_f
        explicit_mask = model._build_attn_mask(mask)
        for blk in model.blocks:
            h = blk(h, explicit_mask, token_mask_f)
        out_ref = model.head(model.head_norm(h)).squeeze(-1) * mask.to(dtype=x.dtype)

    torch.testing.assert_close(out_fast, out_ref, atol=1e-5, rtol=1e-5)
