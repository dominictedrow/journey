"""Parallel Dual-GPU (cuda:0 + cuda:1) Purged Walk-Forward OOF Trainer for all 7 Specialists.

Worker assignment across GPUs:
- GPU 0 (``cuda:0`` — RTX 5070 12 GB): ``tlob``, ``deltalag``, ``sundial_flow``
- GPU 1 (``cuda:1`` — RTX 5060 8 GB): ``mbo_fusion``, ``cgcma``, ``macro_regime``, ``fredformer``

Enforces:
- ``PurgedWalkForwardSplitter(n_splits=5, purge_minutes=30, embargo_minutes=60)`` across the
  development window (``<= 2026-09-30``), plus an internal purged validation split inside each
  fold's training prefix for early stopping.
- Strictly ``is_oof=True`` specialist slots on development test folds (never in-sample!), and
  frozen full-dev (``<= 2026-09-30``) specialist predictions onto the untouched OOS holdout
  (``2026-10-01..2026-12-24``).
- AMP ``bfloat16`` on CUDA where numerically stable, and strict ``float32`` for spectral FFT
  (``fredformer``), ODE flow-matching (``sundial_flow``), and L2 k-NN memory (``macro_regime``).
"""

from __future__ import annotations

import copy
import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

from dt.common.config import DtSettings, Exp030BackfillCfg, Exp032BackfillCfg, load_settings
from dt.common.paths import dt_path
from dt.common.schemas import SPECIALIST_ORDER, SpecialistOutput
from dt.models.cgcma.model import Cgcma
from dt.models.deltalag.model import DeltaLagModel
from dt.models.fredformer.model import FredFormer
from dt.models.graphormer.graph_builder import DEFAULT_SPECIALIST_SLOT_DIM
from dt.models.macro_regime.model import MacroRegimeHft
from dt.models.mbo_fusion.model import MBOFusionModel
from dt.models.oof import PurgedWalkForwardSplitter, WalkForwardFold, save_oof_parquet
from dt.models.sundial_flow.model import SundialFlow
from dt.models.tlob.model import TLOBModel
from dt.training.dataset import IntradayDatasetCache

GPU0_SPECIALISTS: tuple[str, ...] = ("tlob", "deltalag", "sundial_flow")
GPU1_SPECIALISTS: tuple[str, ...] = ("mbo_fusion", "cgcma", "macro_regime", "fredformer")


@dataclass(frozen=True)
class SpecialistTrainHyperparams:
    """Training budget & optimization parameters for purged walk-forward specialist fits."""

    epochs_per_fold: int = 8
    full_dev_epochs: int = 10
    batch_size: int = 512
    deltalag_2026_batch_size: int = 32
    lr: float = 8e-4
    weight_decay: float = 1e-4
    patience: int = 3
    max_train_samples_per_epoch: int = 96000
    deltalag_max_train_samples_per_epoch: int = 48000
    oof_warmup_sessions: int = 500
    sundial_eval_paths: int = 64
    seed: int = 42


def _stratified_time_subsample(
    indices: np.ndarray,
    target_n: int,
    rng: np.random.Generator,
    *,
    n_strata: int = 16,
) -> np.ndarray:
    """Draw ``target_n`` indices stratified evenly across chronological time blocks."""
    if len(indices) <= target_n:
        return rng.permutation(indices)
    ordered = np.sort(indices)
    k_bins = max(1, min(n_strata, target_n, len(ordered)))
    chunks = np.array_split(ordered, k_bins)
    base_quota = target_n // k_bins
    rem = target_n - base_quota * k_bins
    picked: list[np.ndarray] = []
    for b_i, ch in enumerate(chunks):
        want = min(len(ch), base_quota + (1 if b_i < rem else 0))
        if want > 0:
            picked.append(rng.choice(ch, size=want, replace=False))
    merged = np.concatenate(picked) if picked else ordered[:target_n]
    return rng.permutation(merged)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _split_inner_train_val_purged(
    train_indices: np.ndarray,
    t0_epoch_s: np.ndarray,
    t1_epoch_s: np.ndarray,
    *,
    val_frac: float = 0.12,
    purge_minutes: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Carve a chronological purged inner validation tail strictly inside ``train_indices``."""
    n = len(train_indices)
    if n < 64:
        split = max(1, int(0.85 * n))
        return train_indices[:split], train_indices[split:]

    val_count = max(32, int(round(val_frac * n)))
    val_idx = train_indices[n - val_count :]
    val_start_s = float(t0_epoch_s[int(val_idx[0])])
    purge_cutoff = val_start_s - float(purge_minutes * 60)

    cand_tr = train_indices[: n - val_count]
    keep = (t1_epoch_s[cand_tr] < val_start_s) & (t1_epoch_s[cand_tr] <= purge_cutoff)
    inner_tr = cand_tr[keep]
    if len(inner_tr) < 16:
        inner_tr = cand_tr
    return inner_tr, val_idx


def _pack_slots_batch(
    scalar_mat: np.ndarray,
    latent_mat: np.ndarray,
    slot_dim: int = DEFAULT_SPECIALIST_SLOT_DIM,
) -> np.ndarray:
    n = scalar_mat.shape[0]
    out = np.zeros((n, slot_dim), dtype=np.float32)
    cat = np.concatenate([scalar_mat.astype(np.float32), latent_mat.astype(np.float32)], axis=1)
    cat = np.nan_to_num(cat, nan=0.0, posinf=0.0, neginf=0.0)
    use_w = min(slot_dim, cat.shape[1])
    out[:, :use_w] = cat[:, :use_w]
    return out


def _instantiate_specialist(name: str, settings: DtSettings, device: torch.device) -> nn.Module:
    mcfg = settings.models
    if name == "mbo_fusion":
        return MBOFusionModel(mcfg.mbo_fusion).to(device)
    if name == "tlob":
        return TLOBModel(mcfg.tlob).to(device)
    if name == "deltalag":
        return DeltaLagModel(mcfg.deltalag).to(device)
    if name == "fredformer":
        return FredFormer(mcfg.fredformer).to(device)
    if name == "sundial_flow":
        return SundialFlow(mcfg.sundial_flow).to(device)
    if name == "cgcma":
        return Cgcma(mcfg.cgcma).to(device)
    if name == "macro_regime":
        return MacroRegimeHft(mcfg.macro_regime).to(device)
    raise ValueError(f"Unknown specialist: {name}")


def _use_bf16_amp(name: str, device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_bf16_supported():
        return False
    # Force strict float32 on FFT/Nystrom pinv, ODE flow-matching, and L2 cosine k-NN crash memory
    return name in ("mbo_fusion", "tlob", "deltalag", "cgcma")


def _compute_macro_regime_fit_stats(
    cache: IntradayDatasetCache,
    train_indices: np.ndarray,
) -> tuple[float, float, float]:
    """Fit causal regime classification thresholds strictly on ``train_indices``."""
    states = cache.macro_states[train_indices]
    rv_60 = states[:, 5]
    slope_ratio = np.abs(states[:, 1]) / np.maximum(states[:, 4], 1e-6)
    q33 = float(np.quantile(rv_60, 0.333))
    q67 = float(np.quantile(rv_60, 0.667))
    med_trend = float(np.median(slope_ratio))
    return q33, q67, med_trend


def _assign_regime_labels(
    states: np.ndarray,
    stats_tuple: tuple[float, float, float],
) -> np.ndarray:
    q33, q67, med_trend = stats_tuple
    rv_60 = states[:, 5]
    slope_ratio = np.abs(states[:, 1]) / np.maximum(states[:, 4], 1e-6)
    vol_bucket = np.where(rv_60 <= q33, 0, np.where(rv_60 <= q67, 1, 2))
    is_mr = (slope_ratio < med_trend).astype(np.int64)
    return (vol_bucket * 2 + is_mr).astype(np.int64)  # 0..5


def _specialist_batch_loss(
    name: str,
    model: nn.Module,
    cache: IntradayDatasetCache,
    batch_idx: np.ndarray,
    device: torch.device,
    *,
    class_weights: torch.Tensor | None = None,
    regime_stats: tuple[float, float, float] | None = None,
    use_amp: bool = False,
) -> torch.Tensor:
    uniq_w = torch.as_tensor(
        cache.uniqueness_weights[batch_idx], dtype=torch.float32, device=device
    )
    uniq_w = uniq_w / uniq_w.mean().clamp_min(1e-6)

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
        if name == "mbo_fusion":
            assert isinstance(model, MBOFusionModel)
            ev_t_np, ev_c_np, slow_np = cache.get_mbo_batch(batch_idx)
            ev_t = torch.as_tensor(ev_t_np, dtype=torch.long, device=device)
            ev_c = torch.as_tensor(ev_c_np, dtype=torch.float32, device=device)
            slow = torch.as_tensor(slow_np, dtype=torch.float32, device=device)
            y_cls = torch.as_tensor(cache.tbl_labels[batch_idx], dtype=torch.long, device=device)
            y_swp = torch.as_tensor(
                cache.sweep_labels[batch_idx], dtype=torch.float32, device=device
            )
            out = model(ev_t, ev_c, slow)
            ce = F.cross_entropy(
                out["dir_logits"].float(), y_cls, weight=class_weights, reduction="none"
            )
            bce = F.binary_cross_entropy_with_logits(
                out["sweep_logit"].float(), y_swp, reduction="none"
            )
            return ((ce + 0.35 * bce) * uniq_w).mean()

        if name == "tlob":
            assert isinstance(model, TLOBModel)
            lob_np = cache.get_tlob_batch(batch_idx, seq_len=model.cfg.seq_len)
            lob_t = torch.as_tensor(lob_np, dtype=torch.float32, device=device)
            y_tlob = torch.as_tensor(cache.tlob_labels[batch_idx], dtype=torch.long, device=device)
            out = model(lob_t)
            ce = F.cross_entropy(
                out["spread_clear_logits"].float(), y_tlob, weight=class_weights, reduction="none"
            )
            return (ce * uniq_w).mean()

        if name == "deltalag":
            assert isinstance(model, DeltaLagModel)
            panel_np, w_np, pr_np, mk_np = cache.get_deltalag_batch(
                batch_idx, lookback_bars=model.cfg.lookback_bars
            )
            panel_t = torch.as_tensor(panel_np, dtype=torch.float32, device=device)
            w_t = torch.as_tensor(w_np, dtype=torch.float32, device=device)
            pr_t = torch.as_tensor(pr_np, dtype=torch.float32, device=device)
            mk_t = torch.as_tensor(mk_np, dtype=torch.bool, device=device)
            out = model(panel_t, cap_weights=w_t, pm_priors=pr_t, stock_mask=mk_t)
            # Predict scaled 15m cumulative SPY log return (in 1e3 millireturns)
            y_rip = torch.as_tensor(
                cache.fwd_1m_rets_15[batch_idx].sum(axis=1) * 1000.0,
                dtype=torch.float32,
                device=device,
            )
            l_rip = F.smooth_l1_loss(out["index_ripple"].float(), y_rip, reduction="none")
            return (l_rip * uniq_w).mean()

        if name == "fredformer":
            assert isinstance(model, FredFormer)
            x_np = cache.slice_window_batch(
                cache.master_feats, batch_idx, model.cfg.seq_len, model.cfg.in_channels
            )
            x_t = torch.as_tensor(x_np, dtype=torch.float32, device=device)
            y_seq = torch.as_tensor(
                cache.fwd_1m_rets_15[batch_idx, : model.cfg.horizon],
                dtype=torch.float32,
                device=device,
            )
            out_f = model(x_t)
            # Scale Huber residuals by 1000 so gradient SNR is crisp while preserving raw units
            step_l = F.smooth_l1_loss(
                out_f.forecast * 1000.0, y_seq * 1000.0, reduction="none"
            ).mean(dim=-1)
            cum_l = F.smooth_l1_loss(
                out_f.forecast.sum(dim=-1) * 1000.0,
                y_seq.sum(dim=-1) * 1000.0,
                reduction="none",
            )
            return ((step_l + 0.5 * cum_l) * uniq_w).mean()

        if name == "sundial_flow":
            assert isinstance(model, SundialFlow)
            x_np = cache.slice_window_batch(
                cache.master_feats, batch_idx, model.cfg.seq_len, model.cfg.in_channels
            )
            x_t = torch.as_tensor(x_np, dtype=torch.float32, device=device)
            y_ticks = torch.as_tensor(
                cache.fwd_cum_ticks_15[batch_idx, : model.cfg.horizon],
                dtype=torch.float32,
                device=device,
            )
            return model.loss_flow_matching(x_t, y_ticks)

        if name == "cgcma":
            assert isinstance(model, Cgcma)
            bars_np, embs_np, lags_np, vmask_np = cache.get_cgcma_batch(
                batch_idx,
                bar_seq_len=model.cfg.bar_seq_len,
                bar_feat_dim=model.cfg.bar_feat_dim,
            )
            bars_t = torch.as_tensor(bars_np, dtype=torch.float32, device=device)
            embs_t = torch.as_tensor(embs_np, dtype=torch.float32, device=device)
            lags_t = torch.as_tensor(lags_np, dtype=torch.float32, device=device)
            vmask_t = torch.as_tensor(vmask_np, dtype=torch.bool, device=device)
            y_drift = torch.as_tensor(
                cache.fwd_1m_rets_15[batch_idx, : model.cfg.horizon] * 1000.0,
                dtype=torch.float32,
                device=device,
            )
            out_c = model(bars_t, embs_t, lags_t, vmask_t)
            step_l = F.smooth_l1_loss(out_c.drift_forecast.float(), y_drift, reduction="none").mean(
                dim=-1
            )
            has_news = vmask_t.any(dim=-1).float()
            event_boost = 1.0 + 0.75 * has_news
            return (step_l * uniq_w * event_boost).mean()

        if name == "macro_regime":
            assert isinstance(model, MacroRegimeHft)
            st_np = cache.macro_states[batch_idx]
            reg_np = _assign_regime_labels(st_np, regime_stats or (0.0005, 0.001, 0.1))
            st_t = torch.as_tensor(st_np, dtype=torch.float32, device=device)
            reg_t = torch.as_tensor(reg_np, dtype=torch.long, device=device)
            # Counterfactual 15m directional Q-values [short, flat, long] in bps net of ~0.8 bps
            r15_bps = torch.as_tensor(
                cache.tbl_realized_ret[batch_idx] * 1e4,
                dtype=torch.float32,
                device=device,
            )
            cost_bps = 0.80
            q_targets = torch.stack(
                [-r15_bps - cost_bps, torch.zeros_like(r15_bps), r15_bps - cost_bps], dim=-1
            )
            out_m = model(st_t)
            q_loss = F.smooth_l1_loss(out_m.q_values, q_targets, reduction="none").mean(dim=-1)
            b_ar = torch.arange(len(batch_idx), device=device)
            spec_q = out_m.subagent_q_values[b_ar, reg_t, :]
            spec_loss = F.smooth_l1_loss(spec_q, q_targets, reduction="none").mean(dim=-1)
            r_logits = model.regime_gate(model.router_trunk(st_t))
            r_loss = F.cross_entropy(r_logits, reg_t, reduction="none")
            return ((q_loss + spec_loss + 0.25 * r_loss) * uniq_w).mean()

    raise ValueError(f"Unsupported specialist {name}")


@torch.no_grad()
def _populate_macro_crash_memory_from_train(
    model: MacroRegimeHft,
    cache: IntradayDatasetCache,
    train_indices: np.ndarray,
    device: torch.device,
) -> None:
    """Populate 10k episodic crash memory STRICTLY from worst 5% left-tail training bars."""
    was_training = model.training
    model.eval()
    try:
        rets = cache.tbl_realized_ret[train_indices]
        cutoff = float(np.quantile(rets, 0.05))
        crash_idx = train_indices[rets <= cutoff]
        if len(crash_idx) == 0:
            crash_idx = train_indices[: min(64, len(train_indices))]
        if len(crash_idx) > model.cfg.memory_capacity:
            # Keep most severe left-tail training episodes up to capacity
            order = np.argsort(cache.tbl_realized_ret[crash_idx])[: model.cfg.memory_capacity]
            crash_idx = crash_idx[order]

        chunk = 2048
        for st in range(0, len(crash_idx), chunk):
            sub = crash_idx[st : st + chunk]
            st_t = torch.as_tensor(cache.macro_states[sub], dtype=torch.float32, device=device)
            keys = F.normalize(model.key_encoder(st_t), p=2, dim=-1, eps=1e-8)
            r_bps = torch.as_tensor(
                cache.tbl_realized_ret[sub] * 1e4, dtype=torch.float32, device=device
            )
            q_emp = torch.stack([-r_bps - 0.8, torch.zeros_like(r_bps), r_bps - 0.8], dim=-1)
            sev = (-r_bps).clamp_min(0.0)
            model.crash_memory.add(keys, q_emp, tail_severity=sev)
    finally:
        if was_training and not model.is_frozen:
            model.train()


@torch.no_grad()
def predict_specialist_batched(
    name: str,
    model: nn.Module,
    cache: IntradayDatasetCache,
    eval_indices: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 1024,
    sundial_num_paths: int = 64,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched GPU inference matching ``predict_output`` exact ``scalar_vec`` & ``latent``.

    Returns ``(scalar_vecs (M, Ds), latents (M, Dl), primary_dir_score (M,))``.
    """
    model.eval()
    n = len(eval_indices)
    if n == 0:
        return (
            np.zeros((0, 1), dtype=np.float32),
            np.zeros((0, 1), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
        )

    eff_bs = batch_size
    if name == "deltalag":
        eff_bs = min(batch_size, 32)
    elif name == "sundial_flow":
        eff_bs = min(batch_size, 512)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    scalars_chunks: list[np.ndarray] = []
    latents_chunks: list[np.ndarray] = []
    scores_chunks: list[np.ndarray] = []

    for st in range(0, n, eff_bs):
        b_idx = eval_indices[st : st + eff_bs]
        if name == "mbo_fusion":
            assert isinstance(model, MBOFusionModel)
            ev_t_np, ev_c_np, slow_np = cache.get_mbo_batch(b_idx)
            out = model(
                torch.as_tensor(ev_t_np, dtype=torch.long, device=device),
                torch.as_tensor(ev_c_np, dtype=torch.float32, device=device),
                torch.as_tensor(slow_np, dtype=torch.float32, device=device),
            )
            probs = out["dir_probs"].detach().cpu().numpy().astype(np.float32)
            swp = out["sweep_prob"].detach().cpu().numpy().astype(np.float32)
            lat = out["latent"].detach().cpu().numpy().astype(np.float32)
            net_d = probs[:, 2] - probs[:, 0]
            sc = np.column_stack([probs[:, 0], probs[:, 1], probs[:, 2], net_d, swp]).astype(
                np.float32
            )
            scalars_chunks.append(sc)
            latents_chunks.append(lat)
            scores_chunks.append(net_d)

        elif name == "tlob":
            assert isinstance(model, TLOBModel)
            lob_np = cache.get_tlob_batch(b_idx, seq_len=model.cfg.seq_len)
            out = model(torch.as_tensor(lob_np, dtype=torch.float32, device=device))
            probs = out["spread_clear_probs"].detach().cpu().numpy().astype(np.float32)
            clr = out["clear_prob"].detach().cpu().numpy().astype(np.float32)
            lat = out["latent"].detach().cpu().numpy().astype(np.float32)
            net_c = probs[:, 2] - probs[:, 0]
            sc = np.column_stack([probs[:, 0], probs[:, 1], probs[:, 2], clr, net_c]).astype(
                np.float32
            )
            scalars_chunks.append(sc)
            latents_chunks.append(lat)
            scores_chunks.append(net_c)

        elif name == "deltalag":
            assert isinstance(model, DeltaLagModel)
            p_np, w_np, pr_np, mk_np = cache.get_deltalag_batch(
                b_idx, lookback_bars=model.cfg.lookback_bars
            )
            out = model(
                torch.as_tensor(p_np, dtype=torch.float32, device=device),
                cap_weights=torch.as_tensor(w_np, dtype=torch.float32, device=device),
                pm_priors=torch.as_tensor(pr_np, dtype=torch.float32, device=device),
                stock_mask=torch.as_tensor(mk_np, dtype=torch.bool, device=device),
            )
            rip = out["index_ripple"].detach().cpu().numpy().astype(np.float32)
            spr = out["leader_lagger_spread"].detach().cpu().numpy().astype(np.float32)
            st_sc = out["stock_scores"].detach().cpu().numpy().astype(np.float32)
            disp = np.std(st_sc, axis=-1).astype(np.float32)
            lat = out["latent"].detach().cpu().numpy().astype(np.float32)
            sc = np.column_stack([rip, spr, disp]).astype(np.float32)
            scalars_chunks.append(sc)
            latents_chunks.append(lat)
            scores_chunks.append(rip)

        elif name == "fredformer":
            assert isinstance(model, FredFormer)
            x_np = cache.slice_window_batch(
                cache.master_feats, b_idx, model.cfg.seq_len, model.cfg.in_channels
            )
            out_f = model(torch.as_tensor(x_np, dtype=torch.float32, device=device))
            fc = out_f.forecast.detach().cpu().numpy().astype(np.float32)
            lat = out_f.latent.detach().cpu().numpy().astype(np.float32)
            spec_e = out_f.whitened_spectrum.square().sum(dim=(-1, -2))
            mid = spec_e.shape[1] // 2
            hf_r = (
                (spec_e[:, mid:].sum(dim=-1) / spec_e.sum(dim=-1).clamp_min(1e-8))
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            fc_cum = fc.sum(axis=-1)
            fc_slp = (fc[:, -1] - fc[:, 0]) / float(max(1, fc.shape[1] - 1))
            sc = np.column_stack([fc, fc_cum, fc_slp, hf_r]).astype(np.float32)
            scalars_chunks.append(sc)
            latents_chunks.append(lat)
            scores_chunks.append(fc_cum)

        elif name == "sundial_flow":
            assert isinstance(model, SundialFlow)
            x_np = cache.slice_window_batch(
                cache.master_feats, b_idx, model.cfg.seq_len, model.cfg.in_channels
            )
            out_s = model(
                torch.as_tensor(x_np, dtype=torch.float32, device=device),
                num_paths=sundial_num_paths,
                euler_steps=model.cfg.euler_steps,
                generator=gen,
            )
            m = out_s.metrics
            p_tgt = m.p_hit_target_first.detach().cpu().numpy().astype(np.float32)
            p_stp = m.p_hit_stop_first.detach().cpu().numpy().astype(np.float32)
            p10 = m.p10.detach().cpu().numpy().astype(np.float32)
            p50 = m.p50.detach().cpu().numpy().astype(np.float32)
            p90 = m.p90.detach().cpu().numpy().astype(np.float32)
            cvar = m.cvar_95.detach().cpu().numpy().astype(np.float32)
            lat = out_s.latent.detach().cpu().numpy().astype(np.float32)
            sc = np.column_stack([p_tgt, p_stp, p10, p50, p90, cvar]).astype(np.float32)
            scalars_chunks.append(sc)
            latents_chunks.append(lat)
            scores_chunks.append(p50)

        elif name == "cgcma":
            assert isinstance(model, Cgcma)
            bars_np, embs_np, lags_np, vmask_np = cache.get_cgcma_batch(
                b_idx, bar_seq_len=model.cfg.bar_seq_len, bar_feat_dim=model.cfg.bar_feat_dim
            )
            out_c = model(
                torch.as_tensor(bars_np, dtype=torch.float32, device=device),
                torch.as_tensor(embs_np, dtype=torch.float32, device=device),
                torch.as_tensor(lags_np, dtype=torch.float32, device=device),
                torch.as_tensor(vmask_np, dtype=torch.bool, device=device),
            )
            dr = out_c.drift_forecast.detach().cpu().numpy().astype(np.float32)
            tr = out_c.news_trust_gate.detach().cpu().numpy().astype(np.float32)
            act = out_c.effective_event_mask.sum(dim=-1).detach().cpu().numpy().astype(np.float32)
            lat = out_c.latent.detach().cpu().numpy().astype(np.float32)
            dr_cum = dr.sum(axis=-1)
            sc = np.column_stack([dr, tr, act]).astype(np.float32)
            scalars_chunks.append(sc)
            latents_chunks.append(lat)
            scores_chunks.append(dr_cum)

        elif name == "macro_regime":
            assert isinstance(model, MacroRegimeHft)
            out_m = model(
                torch.as_tensor(cache.macro_states[b_idx], dtype=torch.float32, device=device)
            )
            qv = out_m.q_values.detach().cpu().numpy().astype(np.float32)
            rw = out_m.regime_weights.detach().cpu().numpy().astype(np.float32)
            sim = out_m.crash_memory_similarity.detach().cpu().numpy().astype(np.float32)
            lat = out_m.latent.detach().cpu().numpy().astype(np.float32)
            sc = np.column_stack([qv, rw, sim]).astype(np.float32)
            scalars_chunks.append(sc)
            latents_chunks.append(lat)
            scores_chunks.append(qv[:, 2] - qv[:, 0])

    return (
        np.concatenate(scalars_chunks, axis=0),
        np.concatenate(latents_chunks, axis=0),
        np.concatenate(scores_chunks, axis=0),
    )


def _compute_class_weights(
    labels: np.ndarray, n_classes: int, device: torch.device
) -> torch.Tensor:
    counts = np.bincount(np.clip(labels, 0, n_classes - 1), minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    inv = np.sum(counts) / (float(n_classes) * counts)
    inv = np.clip(inv / np.mean(inv), 0.35, 3.0)
    return torch.as_tensor(inv, dtype=torch.float32, device=device)


def _fit_specialist_on_indices(
    name: str,
    settings: DtSettings,
    cache: IntradayDatasetCache,
    train_indices: np.ndarray,
    device: torch.device,
    hparams: SpecialistTrainHyperparams,
    *,
    epochs: int,
    seed: int,
) -> tuple[nn.Module, float]:
    """Fit one specialist on ``train_indices`` with purged inner-val early stopping."""
    _set_seed(seed)
    model = _instantiate_specialist(name, settings, device)
    inner_tr, inner_val = _split_inner_train_val_purged(
        train_indices,
        cache.t0_epoch_s,
        cache.t1_epoch_s,
        val_frac=0.12,
        purge_minutes=settings.models.oof.purge_minutes,
    )

    cls_weights: torch.Tensor | None = None
    if name == "mbo_fusion":
        cls_weights = _compute_class_weights(cache.tbl_labels[inner_tr], 3, device)
    elif name == "tlob":
        cls_weights = _compute_class_weights(cache.tlob_labels[inner_tr], 3, device)

    regime_stats = (
        _compute_macro_regime_fit_stats(cache, inner_tr) if name == "macro_regime" else None
    )

    use_amp = _use_bf16_amp(name, device)
    has_sp500 = bool(np.any(train_indices >= cache.idx_sp500_start))
    eff_bs = hparams.batch_size
    if name == "deltalag" and has_sp500:
        eff_bs = hparams.deltalag_2026_batch_size

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=hparams.lr, weight_decay=hparams.weight_decay
    )
    ep_cap = (
        min(hparams.max_train_samples_per_epoch, hparams.deltalag_max_train_samples_per_epoch)
        if name == "deltalag"
        else hparams.max_train_samples_per_epoch
    )
    max_per_ep = min(len(inner_tr), ep_cap)
    steps_per_ep = max(1, math.ceil(max_per_ep / float(eff_bs)))
    total_steps = max(1, epochs * steps_per_ep)
    warmup_steps = max(1, int(0.10 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    rng = np.random.default_rng(seed)
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0

    for _ep in range(epochs):
        model.train()
        if name == "deltalag" and bool(np.any(inner_tr >= cache.idx_sp500_start)):
            pre_tr = inner_tr[inner_tr < cache.idx_sp500_start]
            sp_tr = inner_tr[inner_tr >= cache.idx_sp500_start]
            if len(pre_tr) == 0:
                # Full 7-year 500-stock regime (EXP-032): stratify evenly across all years
                chosen_sp = _stratified_time_subsample(sp_tr, max_per_ep, rng)
                batches_ep = [
                    chosen_sp[st : st + hparams.deltalag_2026_batch_size]
                    for st in range(0, len(chosen_sp), hparams.deltalag_2026_batch_size)
                ]
            else:
                # Mixed pre-SPX (N=21) and SPX (N=500) regime (EXP-030): keep batches pure
                pre_sel = _stratified_time_subsample(pre_tr, max_per_ep // 2, rng)
                sp_sel = _stratified_time_subsample(sp_tr, max_per_ep - len(pre_sel), rng)
                batches_ep = [
                    pre_sel[st : st + hparams.batch_size]
                    for st in range(0, len(pre_sel), hparams.batch_size)
                ] + [
                    sp_sel[st : st + hparams.deltalag_2026_batch_size]
                    for st in range(0, len(sp_sel), hparams.deltalag_2026_batch_size)
                ]
                rng.shuffle(batches_ep)
        else:
            chosen = _stratified_time_subsample(inner_tr, max_per_ep, rng)
            batches_ep = [chosen[st : st + eff_bs] for st in range(0, len(chosen), eff_bs)]

        for b_idx in batches_ep:
            if len(b_idx) == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = _specialist_batch_loss(
                name,
                model,
                cache,
                b_idx,
                device,
                class_weights=cls_weights,
                regime_stats=regime_stats,
                use_amp=use_amp,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        # Inner purged validation check
        model.eval()
        val_cap = 8192 if name == "deltalag" else 16384
        val_sample = (
            inner_val
            if len(inner_val) <= val_cap
            else inner_val[np.linspace(0, len(inner_val) - 1, val_cap, dtype=np.int64)]
        )
        val_losses: list[float] = []
        val_bs = (
            hparams.deltalag_2026_batch_size
            if name == "deltalag"
            else min(1024, max(eff_bs, 256))
        )
        with torch.no_grad():
            for st in range(0, len(val_sample), val_bs):
                vb = val_sample[st : st + val_bs]
                vl = _specialist_batch_loss(
                    name,
                    model,
                    cache,
                    vb,
                    device,
                    class_weights=cls_weights,
                    regime_stats=regime_stats,
                    use_amp=use_amp,
                )
                val_losses.append(float(vl.detach().cpu().item()))
        mean_val = float(np.mean(val_losses)) if val_losses else float("inf")
        if mean_val < best_val_loss - 1e-6:
            best_val_loss = mean_val
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= hparams.patience:
                break

    model.load_state_dict(best_state)
    if name == "macro_regime":
        assert isinstance(model, MacroRegimeHft)
        _populate_macro_crash_memory_from_train(model, cache, train_indices, device)
    model.eval()
    return model, best_val_loss


def _train_worker_process(
    device_str: str,
    specialist_names: Sequence[str],
    cache_dir_str: str,
    out_dir_str: str,
    folds_serializable: list[dict[str, Any]],
    dev_indices_path: str,
    oos_indices_path: str,
    hparams_dict: dict[str, Any],
) -> None:
    """Isolated GPU worker training its assigned specialists across all 5 OOF folds + full dev."""
    settings = load_settings()
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cache = IntradayDatasetCache(Path(cache_dir_str), preload_ram=True)
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    hparams = SpecialistTrainHyperparams(**hparams_dict)

    dev_all_idx = np.load(Path(dev_indices_path))
    oos_all_idx = np.load(Path(oos_indices_path))
    ts_all = cache.timestamps_utc()

    for sp_offset, name in enumerate(specialist_names):
        if (
            (out_dir / f"{name}_metrics.json").exists()
            and (out_dir / f"{name}_full_dev.pt").exists()
            and (out_dir / f"{name}_oof_packed.npy").exists()
            and (out_dir / f"{name}_oos_packed.npy").exists()
        ):
            print(f"[{device_str}] Resuming: specialist '{name}' already complete.", flush=True)
            continue

        sp_t0 = time.monotonic()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[{device_str}] Starting specialist '{name}' ({len(folds_serializable)} OOF folds)...",
            flush=True,
        )

        oof_indices_list: list[np.ndarray] = []
        oof_fold_ids_list: list[np.ndarray] = []
        oof_scalars_list: list[np.ndarray] = []
        oof_latents_list: list[np.ndarray] = []
        oof_scores_list: list[np.ndarray] = []
        fold_val_losses: list[float] = []

        for f_dict in folds_serializable:
            fid = int(f_dict["fold_id"])
            tr_idx = np.load(Path(f_dict["train_path"]))
            te_idx = np.load(Path(f_dict["test_path"]))

            f_t0 = time.monotonic()
            model_f, best_vl = _fit_specialist_on_indices(
                name,
                settings,
                cache,
                tr_idx,
                device,
                hparams,
                epochs=hparams.epochs_per_fold,
                seed=hparams.seed + 100 * sp_offset + fid,
            )
            fold_val_losses.append(best_vl)
            torch.save(model_f.state_dict(), out_dir / f"{name}_fold{fid}.pt")

            sc_mat, lat_mat, dir_sc = predict_specialist_batched(
                name,
                model_f,
                cache,
                te_idx,
                device,
                sundial_num_paths=hparams.sundial_eval_paths,
                seed=hparams.seed + fid,
            )
            oof_indices_list.append(te_idx)
            oof_fold_ids_list.append(np.full(len(te_idx), fid, dtype=np.int16))
            oof_scalars_list.append(sc_mat)
            oof_latents_list.append(lat_mat)
            oof_scores_list.append(dir_sc)
            print(
                f"[{device_str}] {name} fold={fid} train={len(tr_idx):,} oof={len(te_idx):,} "
                f"val_loss={best_vl:.4f} dt={time.monotonic() - f_t0:.1f}s",
                flush=True,
            )
            del model_f
            if device.type == "cuda":
                torch.cuda.empty_cache()

        oof_idx_cat = np.concatenate(oof_indices_list, axis=0)
        oof_fid_cat = np.concatenate(oof_fold_ids_list, axis=0)
        oof_sc_cat = np.concatenate(oof_scalars_list, axis=0)
        oof_lat_cat = np.concatenate(oof_latents_list, axis=0)
        oof_score_cat = np.concatenate(oof_scores_list, axis=0)

        # Compute OOF Rank IC, IC t-stat, and directional accuracy against 15m forward return
        fwd_15_oof = cache.fwd_1m_rets_15[oof_idx_cat].sum(axis=1)
        if len(oof_score_cat) > 10 and float(np.std(oof_score_cat)) > 1e-12:
            ic_res = spearmanr(oof_score_cat, fwd_15_oof)
            rank_ic = float(ic_res.statistic) if math.isfinite(float(ic_res.statistic)) else 0.0
        else:
            rank_ic = 0.0
        n_oof = len(oof_score_cat)
        ic_tstat = (
            rank_ic * math.sqrt(max(n_oof - 2, 1) / max(1.0 - rank_ic * rank_ic, 1e-8))
            if n_oof > 2
            else 0.0
        )
        non_zero = np.abs(fwd_15_oof) > 1e-8
        if np.any(non_zero):
            dir_acc = float(
                np.mean(np.sign(oof_score_cat[non_zero]) == np.sign(fwd_15_oof[non_zero]))
            )
        else:
            dir_acc = 0.5

        # Full-dev fit (<= 2026-09-30) strictly for frozen OOS inference & production checkpoint
        if device.type == "cuda":
            torch.cuda.empty_cache()
        full_t0 = time.monotonic()
        full_model, full_vl = _fit_specialist_on_indices(
            name,
            settings,
            cache,
            dev_all_idx,
            device,
            hparams,
            epochs=hparams.full_dev_epochs,
            seed=hparams.seed + 500 + sp_offset,
        )
        torch.save(full_model.state_dict(), out_dir / f"{name}_full_dev.pt")

        if len(oos_all_idx) > 0:
            oos_sc, oos_lat, oos_score = predict_specialist_batched(
                name,
                full_model,
                cache,
                oos_all_idx,
                device,
                sundial_num_paths=hparams.sundial_eval_paths,
                seed=hparams.seed + 999,
            )
            fwd_15_oos = cache.fwd_1m_rets_15[oos_all_idx].sum(axis=1)
            if len(oos_score) > 10 and float(np.std(oos_score)) > 1e-12:
                oos_ic_r = spearmanr(oos_score, fwd_15_oos)
                oos_rank_ic = (
                    float(oos_ic_r.statistic) if math.isfinite(float(oos_ic_r.statistic)) else 0.0
                )
            else:
                oos_rank_ic = 0.0
        else:
            oos_sc = np.zeros((0, oof_sc_cat.shape[1]), dtype=np.float32)
            oos_lat = np.zeros((0, oof_lat_cat.shape[1]), dtype=np.float32)
            oos_rank_ic = 0.0

        del full_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Save compact packed slot shards + SpecialistOutput Parquet for auditability
        oof_packed = _pack_slots_batch(oof_sc_cat, oof_lat_cat)
        oos_packed = (
            _pack_slots_batch(oos_sc, oos_lat)
            if len(oos_all_idx) > 0
            else np.zeros((0, DEFAULT_SPECIALIST_SLOT_DIM), dtype=np.float32)
        )
        np.save(out_dir / f"{name}_oof_indices.npy", oof_idx_cat)
        np.save(out_dir / f"{name}_oof_fold_ids.npy", oof_fid_cat)
        np.save(out_dir / f"{name}_oof_packed.npy", oof_packed)
        np.save(out_dir / f"{name}_oos_packed.npy", oos_packed)

        # Save sampled/compact OOF Parquet artifact via dt.models.oof.save_oof_parquet
        # (cap Parquet export to 50k stratified OOF rows if huge so serialization is instantaneous,
        #  while full 100% OOF arrays live in {name}_oof_packed.npy)
        pq_step = max(1, len(oof_idx_cat) // 50000)
        pq_outputs = [
            SpecialistOutput(
                specialist_name=name,
                decision_ts_utc=ts_all[int(oof_idx_cat[k])],
                scalars={"primary_score": float(oof_score_cat[k])},
                scalar_vec=oof_sc_cat[k],
                latent=oof_lat_cat[k],
                is_oof=True,
            )
            for k in range(0, len(oof_idx_cat), pq_step)
        ]
        pq_fids = [int(oof_fid_cat[k]) for k in range(0, len(oof_idx_cat), pq_step)]
        save_oof_parquet(pq_outputs, pq_fids, out_dir / f"{name}_oof.parquet")

        elapsed_total = time.monotonic() - sp_t0
        metrics = {
            "specialist_name": name,
            "device": device_str,
            "oof_samples": int(n_oof),
            "oof_mean_val_loss": float(np.mean(fold_val_losses)),
            "full_dev_val_loss": float(full_vl),
            "oof_directional_acc": round(dir_acc, 4),
            "oof_rank_ic": round(rank_ic, 5),
            "oof_ic_tstat": round(ic_tstat, 3),
            "oos_rank_ic": round(oos_rank_ic, 5),
            "full_dev_fit_s": round(time.monotonic() - full_t0, 2),
            "wall_time_s": round(elapsed_total, 2),
        }
        (out_dir / f"{name}_metrics.json").write_text(
            json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(
            f"[{device_str}] DONE {name}: oof_loss={metrics['oof_mean_val_loss']:.4f} "
            f"oof_IC={rank_ic:+.4f} (t={ic_tstat:+.2f}) acc={dir_acc:.3%} "
            f"oos_IC={oos_rank_ic:+.4f} time={elapsed_total:.1f}s",
            flush=True,
        )


def train_all_specialists_dual_gpu(
    cache: IntradayDatasetCache,
    output_dir: Path | None = None,
    *,
    settings: DtSettings | None = None,
    experiment: Literal["exp030", "exp032"] = "exp032",
    hparams: SpecialistTrainHyperparams | None = None,
    use_multiprocessing: bool = True,
) -> dict[str, Any]:
    """Train all 7 specialists across ``cuda:0`` & ``cuda:1`` and assemble strict OOF slot cache."""
    cfg = settings or load_settings()
    hp = hparams or SpecialistTrainHyperparams()
    bcfg: Exp030BackfillCfg | Exp032BackfillCfg = (
        cfg.data.exp032_backfill if experiment == "exp032" else cfg.data.exp030_backfill
    )
    default_sp_dir = (
        dt_path(bcfg.model_bundle_dir) / "specialists"
        if isinstance(bcfg, Exp032BackfillCfg)
        else dt_path("models/exp030/specialists")
    )
    out_dir = Path(output_dir) if output_dir is not None else default_sp_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_tmp = out_dir / "_fold_indices"
    splits_tmp.mkdir(parents=True, exist_ok=True)

    splits = cache.chronological_splits(
        dev_end_date=bcfg.dev_end_date,
        val_start_date=bcfg.val_start_date,
        oos_start_date=bcfg.oos_start_date,
        purge_minutes=cfg.models.oof.purge_minutes,
        embargo_minutes=cfg.models.oof.embargo_minutes,
    )
    dev_all_idx = np.flatnonzero(splits.dev_mask).astype(np.int64)
    oos_all_idx = np.flatnonzero(splits.oos_mask).astype(np.int64)

    ts_all = cache.timestamps_utc()
    t1_all = cache.label_end_utc()
    dev_t0 = [ts_all[int(i)] for i in dev_all_idx]
    dev_t1 = [t1_all[int(i)] for i in dev_all_idx]

    # Count distinct dev sessions so small synthetic test datasets fall back gracefully
    n_dev_sessions = int(len(np.unique(cache.session_ids[dev_all_idx])))
    eff_min_sessions = (
        hp.oof_warmup_sessions
        if n_dev_sessions >= hp.oof_warmup_sessions + cfg.models.oof.n_splits + 2
        else cfg.models.oof.min_train_sessions
    )
    splitter = PurgedWalkForwardSplitter(
        n_splits=cfg.models.oof.n_splits,
        purge_minutes=cfg.models.oof.purge_minutes,
        embargo_minutes=cfg.models.oof.embargo_minutes,
        min_train_sessions=eff_min_sessions,
        mode="walk_forward",
    )
    rel_folds: list[WalkForwardFold] = splitter.split(dev_t0, dev_t1)

    folds_ser: list[dict[str, Any]] = []
    for rf in rel_folds:
        abs_tr = dev_all_idx[rf.train_indices]
        abs_te = dev_all_idx[rf.test_indices]
        tr_p = splits_tmp / f"fold_{rf.fold_id}_train.npy"
        te_p = splits_tmp / f"fold_{rf.fold_id}_test.npy"
        np.save(tr_p, abs_tr)
        np.save(te_p, abs_te)
        folds_ser.append(
            {
                "fold_id": rf.fold_id,
                "train_path": str(tr_p),
                "test_path": str(te_p),
                "train_count": int(len(abs_tr)),
                "test_count": int(len(abs_te)),
                "purged_count": int(rf.purged_count),
            }
        )

    dev_p = splits_tmp / "dev_all.npy"
    oos_p = splits_tmp / "oos_all.npy"
    np.save(dev_p, dev_all_idx)
    np.save(oos_p, oos_all_idx)

    hp_dict = {
        "epochs_per_fold": hp.epochs_per_fold,
        "full_dev_epochs": hp.full_dev_epochs,
        "batch_size": hp.batch_size,
        "deltalag_2026_batch_size": hp.deltalag_2026_batch_size,
        "lr": hp.lr,
        "weight_decay": hp.weight_decay,
        "patience": hp.patience,
        "max_train_samples_per_epoch": hp.max_train_samples_per_epoch,
        "deltalag_max_train_samples_per_epoch": hp.deltalag_max_train_samples_per_epoch,
        "oof_warmup_sessions": hp.oof_warmup_sessions,
        "sundial_eval_paths": hp.sundial_eval_paths,
        "seed": hp.seed,
    }

    t0_wall = time.monotonic()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

    if use_multiprocessing and n_gpus >= 2:
        ctx = mp.get_context("spawn")
        p0 = ctx.Process(
            target=_train_worker_process,
            args=(
                "cuda:0",
                list(GPU0_SPECIALISTS),
                str(cache.cache_dir),
                str(out_dir),
                folds_ser,
                str(dev_p),
                str(oos_p),
                hp_dict,
            ),
        )
        p1 = ctx.Process(
            target=_train_worker_process,
            args=(
                "cuda:1",
                list(GPU1_SPECIALISTS),
                str(cache.cache_dir),
                str(out_dir),
                folds_ser,
                str(dev_p),
                str(oos_p),
                hp_dict,
            ),
        )
        p0.start()
        p1.start()
        p0.join()
        p1.join()
        if p0.exitcode != 0 or p1.exitcode != 0:
            raise RuntimeError(
                f"Dual-GPU specialist worker failed: exitcodes=({p0.exitcode}, {p1.exitcode})"
            )
    else:
        dev0 = "cuda:0" if n_gpus >= 1 else "cpu"
        dev1 = "cuda:1" if n_gpus >= 2 else dev0
        _train_worker_process(
            dev0,
            list(GPU0_SPECIALISTS),
            str(cache.cache_dir),
            str(out_dir),
            folds_ser,
            str(dev_p),
            str(oos_p),
            hp_dict,
        )
        _train_worker_process(
            dev1,
            list(GPU1_SPECIALISTS),
            str(cache.cache_dir),
            str(out_dir),
            folds_ser,
            str(dev_p),
            str(oos_p),
            hp_dict,
        )

    # Merge all 7 specialists into unified (T_all, 7, 128) packed slot tensor + strict OOF mask
    packed_all = np.zeros(
        (cache.n_bars, len(SPECIALIST_ORDER), DEFAULT_SPECIALIST_SLOT_DIM), dtype=np.float32
    )
    slot_status = np.zeros(cache.n_bars, dtype=np.int8)  # 0=unpredicted_warmup, 1=strict_oof, 2=oos
    fold_ids_all = np.full(cache.n_bars, -1, dtype=np.int16)

    per_specialist_metrics: dict[str, Any] = {}
    ref_oof_idx: np.ndarray | None = None

    for sp_slot_i, name in enumerate(SPECIALIST_ORDER):
        oof_idx = np.load(out_dir / f"{name}_oof_indices.npy")
        oof_fid = np.load(out_dir / f"{name}_oof_fold_ids.npy")
        oof_pk = np.load(out_dir / f"{name}_oof_packed.npy")
        oos_pk = np.load(out_dir / f"{name}_oos_packed.npy")

        if ref_oof_idx is None:
            ref_oof_idx = oof_idx
            slot_status[oof_idx] = 1
            fold_ids_all[oof_idx] = oof_fid
            if len(oos_all_idx) > 0:
                slot_status[oos_all_idx] = 2
        else:
            if not np.array_equal(ref_oof_idx, oof_idx):
                raise RuntimeError(f"Mismatched OOF index alignment for specialist {name}")

        packed_all[oof_idx, sp_slot_i, :] = oof_pk
        if len(oos_all_idx) > 0:
            packed_all[oos_all_idx, sp_slot_i, :] = oos_pk

        m_data = json.loads((out_dir / f"{name}_metrics.json").read_text(encoding="utf-8"))
        per_specialist_metrics[name] = m_data

    np.save(out_dir / "packed_slots_all.npy", packed_all)
    np.save(out_dir / "slot_status.npy", slot_status)
    np.save(out_dir / "fold_ids_all.npy", fold_ids_all)

    summary = {
        "n_gpus_detected": n_gpus,
        "dual_gpu_parallel": bool(use_multiprocessing and n_gpus >= 2),
        "n_oof_bars": int(np.sum(slot_status == 1)),
        "n_oos_bars": int(np.sum(slot_status == 2)),
        "folds": folds_ser,
        "specialists": per_specialist_metrics,
        "wall_time_s": round(time.monotonic() - t0_wall, 2),
    }
    (out_dir / "specialist_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary
