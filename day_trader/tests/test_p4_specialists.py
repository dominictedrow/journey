"""Tests for Phase 4 Specialists: #6 FredFormer, #8 Sundial/TimeFlow, #9 CGCMA, #10 MacroHFT."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest
import torch

from dt.common.config import load_settings
from dt.models.cgcma import Cgcma, deduplicate_events
from dt.models.fredformer import FredFormer, SpectralWhitening
from dt.models.macro_regime import EpisodicCrashMemory, MacroRegimeHft
from dt.models.sundial_flow import SundialFlow, compute_barrier_metrics


def test_fredformer_spectral_whitening_and_shapes() -> None:
    settings = load_settings()
    cfg = settings.models.fredformer
    model = FredFormer(cfg)
    model.eval()

    torch.manual_seed(7)
    # Construct 1/f-dominated signal (huge low-freq sine + small high-freq oscillation)
    t = torch.linspace(0.0, 2.0 * torch.pi, cfg.seq_len).view(1, cfg.seq_len, 1)
    low_freq = 100.0 * torch.sin(t)
    high_freq = 0.05 * torch.sin(24.0 * t)
    x = (low_freq + high_freq).expand(2, cfg.seq_len, cfg.in_channels) + 0.01 * torch.randn(
        2, cfg.seq_len, cfg.in_channels
    )

    out = model(x)
    assert out.forecast.shape == (2, cfg.horizon)
    assert out.latent.shape == (2, cfg.latent_dim)
    assert out.whitened_spectrum.shape == (2, cfg.seq_len // 2 + 1, cfg.in_channels, 2)
    assert torch.isfinite(out.forecast).all()
    assert torch.isfinite(out.latent).all()

    # Verify whitening balances low-freq vs high-freq per-bin RMS (eliminating 1/f dominance)
    whitening = SpectralWhitening(cfg.seq_len // 2 + 1, cfg.in_channels)
    spec_c = torch.fft.rfft(x, dim=1, norm="ortho")
    spec_ri = torch.stack((spec_c.real, spec_c.imag), dim=-1)
    raw_energy = spec_ri.square().sum(dim=-1).mean(dim=2)  # (B, F_bins)
    white_ri = whitening(spec_ri)
    white_energy = white_ri.square().sum(dim=-1).mean(dim=2)
    # Raw spectrum has enormous low/high ratio; whitened ratio is ~1.0
    raw_ratio = float((raw_energy[0, 1] / raw_energy[0, 24].clamp_min(1e-8)).detach().item())
    white_ratio = float((white_energy[0, 1] / white_energy[0, 24].clamp_min(1e-8)).detach().item())
    assert raw_ratio > 100.0
    assert 0.5 < white_ratio < 2.0

    # Standardized SpecialistOutput contract
    ts = datetime(2026, 3, 10, 15, 0, tzinfo=UTC)
    sp_out = model.predict_output(x[0], decision_ts_utc=ts)
    assert sp_out.specialist_name == "fredformer"
    assert sp_out.latent.shape == (cfg.latent_dim,)
    assert "forecast_15m" in sp_out.scalars
    assert "spectral_high_freq_ratio" in sp_out.scalars


def test_sundial_flow_matching_loss_and_100_path_barrier_probs() -> None:
    settings = load_settings()
    cfg = settings.models.sundial_flow
    torch.manual_seed(11)
    model = SundialFlow(cfg)

    x = torch.randn(4, cfg.seq_len, cfg.in_channels)
    y_true = torch.randn(4, cfg.horizon) * 4.0

    # Verify OT Flow-Matching objective computes finite gradients & reduces loss
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_initial = float(model.loss_flow_matching(x, y_true).item())
    for _ in range(12):
        opt.zero_grad()
        loss = model.loss_flow_matching(x, y_true)
        loss.backward()
        opt.step()
    loss_after = float(model.loss_flow_matching(x, y_true).item())
    assert np.isfinite(loss_initial)
    assert np.isfinite(loss_after)
    assert loss_after < loss_initial

    # Inference: 100 paths integrated in 8 Euler steps
    model.eval()
    gen = torch.Generator().manual_seed(123)
    fwd = model(x[:2], generator=gen)
    assert fwd.paths.shape == (2, cfg.num_paths, cfg.horizon)
    assert fwd.latent.shape == (2, cfg.latent_dim)
    assert fwd.metrics.p_hit_target_first.shape == (2, len(cfg.bracket_grid_ticks))
    assert ((fwd.metrics.p_hit_target_first >= 0.0) & (fwd.metrics.p_hit_target_first <= 1.0)).all()
    assert (fwd.metrics.p10 <= fwd.metrics.p50).all()
    assert (fwd.metrics.p50 <= fwd.metrics.p90).all()
    assert (fwd.metrics.cvar_95 <= 0.0).all()

    # Exact first-passage probability check on deterministic synthetic paths
    # Path 0: hits +8 at step 1 (before -4); Path 1: hits -6 at step 0 (before +6);
    # Path 2: hits neither (+1 forever); Path 3: hits -4 at step 2 then +10 at step 4 -> stop first
    synth_paths = torch.zeros(1, 4, 6)
    synth_paths[0, 0, :] = torch.tensor([2.0, 8.0, 8.0, 8.0, 8.0, 8.0])
    synth_paths[0, 1, :] = torch.tensor([-6.0, 10.0, 10.0, 10.0, 10.0, 10.0])
    synth_paths[0, 2, :] = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    synth_paths[0, 3, :] = torch.tensor([-1.0, -2.0, -4.0, 2.0, 10.0, 10.0])
    m = compute_barrier_metrics(synth_paths, bracket_grid_ticks=[(4, 6)])
    assert pytest.approx(float(m.p_hit_target_first[0, 0].item()), abs=1e-6) == 0.25
    assert pytest.approx(float(m.p_hit_stop_first[0, 0].item()), abs=1e-6) == 0.50

    ts = datetime(2026, 3, 10, 15, 0, tzinfo=UTC)
    sp_out = model.predict_output(
        x[0], decision_ts_utc=ts, generator=torch.Generator().manual_seed(5)
    )
    assert sp_out.specialist_name == "sundial_flow"
    assert sp_out.latent.shape == (cfg.latent_dim,)
    assert "cvar_95" in sp_out.scalars
    assert "p_hit_tgt_4_6" in sp_out.scalars


def test_cgcma_lag_decay_future_masking_dedup_and_null_sink() -> None:
    settings = load_settings()
    cfg = settings.models.cgcma
    torch.manual_seed(17)
    model = Cgcma(cfg)
    model.eval()

    bars = torch.randn(2, cfg.bar_seq_len, cfg.bar_feat_dim)
    news_embs = torch.randn(2, cfg.max_events, cfg.news_emb_dim)

    # 1. Quiet minute (all valid_mask == False): null sink absorbs 100% -> news_trust_gate == 0.0
    dt_zero = torch.full((2, cfg.max_events), 30.0)
    mask_none = torch.zeros((2, cfg.max_events), dtype=torch.bool)
    out_none = model(bars, news_embs, dt_zero, mask_none)
    assert out_none.drift_forecast.shape == (2, cfg.horizon)
    assert out_none.latent.shape == (2, cfg.latent_dim)
    assert torch.allclose(out_none.news_trust_gate, torch.zeros(2), atol=1e-6)
    assert torch.allclose(out_none.attn_weights[:, :, -1], torch.ones(2, cfg.n_heads), atol=1e-6)

    # 2. Strictly future events (dt_sec < 0) MUST be masked out identically to no-news
    dt_future = torch.full((2, cfg.max_events), -5.0)
    mask_all = torch.ones((2, cfg.max_events), dtype=torch.bool)
    out_future = model(bars, news_embs, dt_future, mask_all)
    assert torch.allclose(out_future.news_trust_gate, torch.zeros(2), atol=1e-6)
    assert torch.allclose(out_future.drift_forecast, out_none.drift_forecast, atol=1e-6)
    assert torch.allclose(out_future.latent, out_none.latent, atol=1e-6)

    # 3. Fresh valid news produces news_trust_gate > 0, and decays smoothly with larger lag dt_sec
    mask_one = torch.zeros((2, cfg.max_events), dtype=torch.bool)
    mask_one[:, 0] = True
    dt_fresh = torch.full((2, cfg.max_events), 5.0)
    dt_stale = torch.full((2, cfg.max_events), 7200.0)
    out_fresh = model(bars, news_embs, dt_fresh, mask_one)
    out_stale = model(bars, news_embs, dt_stale, mask_one)
    assert (out_fresh.news_trust_gate > 0.0).all()
    assert (out_fresh.news_trust_gate > out_stale.news_trust_gate).all()

    # 4. Cosine deduplication (>0.92): newer syndicated duplicate masked out, older original kept
    base_vec = torch.randn(1, 1, cfg.news_emb_dim)
    dup_embs = torch.cat(
        [
            base_vec,
            base_vec + 1e-4 * torch.randn_like(base_vec),
            torch.randn(1, 1, cfg.news_emb_dim),
        ],
        dim=1,
    )
    # Event 0 is older (dt=600s), event 1 is newer duplicate (dt=10s), event 2 is novel (dt=20s)
    dup_dt = torch.tensor([[600.0, 10.0, 20.0]])
    dup_valid = torch.tensor([[True, True, True]])
    eff = deduplicate_events(dup_embs, dup_dt, dup_valid, cosine_thresh=cfg.dedup_cosine_thresh)
    assert bool(eff[0, 0].item()) is True
    assert bool(eff[0, 1].item()) is False  # syndicated duplicate dropped
    assert bool(eff[0, 2].item()) is True

    ts = datetime(2026, 3, 10, 15, 0, tzinfo=UTC)
    sp_out = model.predict_output(
        bars[0], news_embs[0], dt_fresh[0], mask_one[0], decision_ts_utc=ts
    )
    assert sp_out.specialist_name == "cgcma"
    assert sp_out.latent.shape == (cfg.latent_dim,)
    assert 0.0 <= sp_out.scalars["news_trust_gate"] <= 1.0


def test_macro_regime_film_6_regimes_crash_memory_and_freeze() -> None:
    settings = load_settings()
    cfg = settings.models.macro_regime
    torch.manual_seed(23)
    model = MacroRegimeHft(cfg)

    states = torch.randn(16, cfg.state_dim)
    actions = torch.randint(0, 3, (16,))
    targets = torch.randn(16)
    regime_labels = torch.randint(0, cfg.num_regimes, (16,))

    # Offline training step reduces loss
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    m0 = model.offline_train_step(states, actions, targets, regime_labels, opt)
    for _ in range(15):
        m_last = model.offline_train_step(states, actions, targets, regime_labels, opt)
    assert m_last["total_loss"] < m0["total_loss"]

    # Populate 10k-capacity episodic crash memory & verify exact cosine recall
    model.eval()
    with torch.no_grad():
        fwd_before = model(states[:2])
        assert fwd_before.regime_weights.shape == (2, cfg.num_regimes)
        assert torch.allclose(fwd_before.regime_weights.sum(dim=-1), torch.ones(2), atol=1e-5)
        assert torch.allclose(fwd_before.crash_memory_similarity, torch.zeros(2), atol=1e-6)

        # Store state[0]'s key as a historical flash-crash episode
        crash_q = torch.tensor([[-5.0, 2.0, -8.0]])
        model.crash_memory.add(
            fwd_before.memory_key[:1],
            crash_q,
            tail_severity=torch.tensor([1.0]),
        )
        # Also test ring-buffer wrapping capacity behavior on a small memory instance
        small_mem = EpisodicCrashMemory(capacity=8, key_dim=cfg.memory_key_dim, top_k=4)
        small_mem.add(torch.randn(12, cfg.memory_key_dim), torch.randn(12, 3))
        assert small_mem.size == 8

        fwd_after = model(states[:2])
        assert float(fwd_after.crash_memory_similarity[0].item()) > 0.999
        assert 0.0 <= float(fwd_after.crash_memory_similarity[1].item()) <= 1.0
        assert torch.allclose(fwd_after.memory_q_values[0], crash_q[0], atol=1e-4)

    # Freeze for upstream inference & verify training raises RuntimeError
    model.freeze_for_upstream()
    assert model.is_frozen is True
    assert all(not p.requires_grad for p in model.parameters())
    with pytest.raises(RuntimeError, match="frozen"):
        model.offline_train_step(states, actions, targets, regime_labels, opt)

    ts = datetime(2026, 3, 10, 15, 0, tzinfo=UTC)
    sp_out = model.predict_output(states[0], decision_ts_utc=ts)
    assert sp_out.specialist_name == "macro_regime"
    assert sp_out.latent.shape == (cfg.latent_dim,)
    assert sp_out.scalars["crash_memory_similarity"] > 0.99
