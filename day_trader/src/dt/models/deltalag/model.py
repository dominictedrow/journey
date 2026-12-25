"""Specialist #3: DeltaLag — 500-stock cross-sectional lead-lag attention & S&P Catch-Up Ripple."""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dt.common.config import DeltaLagCfg, load_settings
from dt.common.device import default_dtype, select_device
from dt.common.schemas import SpecialistOutput


class DeltaLagModel(nn.Module):
    """Cross-sectional lead-lag attention over ``(B, N, T=24, F=10)`` constituent bars.

    For every constituent ``i``, scores all candidate ``(leader j, lag l in 1..max_lag)``
    pairs via learned attention + lagged empirical correlation, hard-prunes to
    ``Top-K`` active edges per stock via ``torch.topk`` masking, and outputs:
      - ``stock_scores`` ``(B, N)``: predicted next-bar relative outperformance
      - ``index_ripple`` ``(B,)``: cap-weighted S&P Index Catch-Up Ripple
      - ``leader_lagger_spread`` ``(B,)``: Top-10 mega-cap vs Rest spread
      - ``sparse_leader_graph`` ``(B, N, K_eff, 3)``: ``(leader_id, lag_bars, weight)``
      - ``latent`` ``(B, 32)``: compact pooled cross-sectional ripple embedding
    """

    def __init__(self, cfg: DeltaLagCfg | None = None, *, prior_dim: int = 3) -> None:
        super().__init__()
        self.cfg = cfg or load_settings().models.deltalag
        d = self.cfg.d_model

        self.feat_proj = nn.Linear(self.cfg.stock_feat_dim, d)
        self.temporal_conv = nn.Conv1d(d, d, kernel_size=3, padding=0)
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.lag_emb = nn.Embedding(self.cfg.max_lag, d)

        # Learnable blend weight for empirical lagged return correlation
        self.corr_scale = nn.Parameter(torch.tensor(0.5))

        self.prior_proj = nn.Linear(prior_dim, d)
        self.stock_head = nn.Sequential(
            nn.LayerNorm(d * 3),
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, 1),
        )
        self.pool_latent = nn.Sequential(
            nn.Linear(d * 2 + 2, self.cfg.latent_dim),
            nn.LayerNorm(self.cfg.latent_dim),
            nn.GELU(),
        )

    def _lagged_empirical_corr(self, ret_seq: torch.Tensor, max_lag: int) -> torch.Tensor:
        """Compute exact causal pairwise lagged return correlation ``(B, N, N, L)``.

        ``ret_seq`` has shape ``(B, N, T)`` where channel 0 is quote-midpoint close return.
        For lag ``l in 1..L``, correlates follower ``i`` over ``[l : T]`` with leader ``j``
        over ``[0 : T - l]``.
        """
        bsz, n_stocks, t_len = ret_seq.shape
        device = ret_seq.device
        dtype = ret_seq.dtype
        corrs = torch.zeros((bsz, n_stocks, n_stocks, max_lag), device=device, dtype=dtype)

        for lag in range(1, max_lag + 1):
            if t_len - lag < 2:
                continue
            f_seg = ret_seq[:, :, lag:]         # (B, N, W)
            l_seg = ret_seq[:, :, : t_len - lag]  # (B, N, W)
            f_c = f_seg - f_seg.mean(dim=-1, keepdim=True)
            l_c = l_seg - l_seg.mean(dim=-1, keepdim=True)
            f_n = f_c / (torch.norm(f_c, dim=-1, keepdim=True) + 1e-6)
            l_n = l_c / (torch.norm(l_c, dim=-1, keepdim=True) + 1e-6)
            # (B, N_follower, N_leader)
            corrs[:, :, :, lag - 1] = torch.bmm(f_n, l_n.transpose(1, 2))
        return corrs

    def forward(
        self,
        stock_panel: torch.Tensor,
        *,
        cap_weights: torch.Tensor | None = None,
        pm_priors: torch.Tensor | None = None,
        stock_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # stock_panel: (B, N, T, F)
        bsz, n_stocks, t_len, _ = stock_panel.shape
        device = stock_panel.device
        dtype = stock_panel.dtype
        d = self.cfg.d_model
        max_lag = min(self.cfg.max_lag, max(t_len - 1, 1))

        if stock_mask is None:
            valid_mask = torch.ones((bsz, n_stocks), dtype=torch.bool, device=device)
        else:
            valid_mask = stock_mask.to(device=device, dtype=torch.bool)

        if cap_weights is None:
            w = valid_mask.to(dtype)
            w = w / (w.sum(dim=-1, keepdim=True) + 1e-8)
        else:
            w = torch.clamp(cap_weights.to(device=device, dtype=dtype), min=0.0)
            w = w * valid_mask.to(dtype)
            w = w / (w.sum(dim=-1, keepdim=True) + 1e-8)

        if pm_priors is None:
            priors = torch.zeros((bsz, n_stocks, 3), device=device, dtype=dtype)
        else:
            priors = pm_priors.to(device=device, dtype=dtype)

        # Causal temporal encoding per stock (left-padded conv1d so bar t only sees <= t)
        x = self.feat_proj(stock_panel)  # (B, N, T, d)
        x_bn = x.reshape(bsz * n_stocks, t_len, d).transpose(1, 2)  # (B*N, d, T)
        x_pad = F.pad(x_bn, (2, 0), mode="replicate")
        h_seq = F.gelu(self.temporal_conv(x_pad)).transpose(1, 2).reshape(bsz, n_stocks, t_len, d)

        # Follower query at latest bar T - 1
        h_curr = h_seq[:, :, -1, :]  # (B, N, d)
        q = self.q_proj(h_curr)      # (B, N, d)

        # Leader keys & values at lags 1..max_lag (strictly prior bars T - 1 - l)
        lag_indices = [t_len - 1 - lag for lag in range(1, max_lag + 1)]
        h_lags = torch.stack([h_seq[:, :, idx, :] for idx in lag_indices], dim=2)  # (B, N, L, d)
        lag_ids = torch.arange(max_lag, device=device)
        lag_e = self.lag_emb(lag_ids).view(1, 1, max_lag, d)

        k_lags = self.k_proj(h_lags + lag_e)  # (B, N, L, d)
        v_lags = self.v_proj(h_lags + lag_e)  # (B, N, L, d)

        # Pairwise attention scores: (B, N_follower, N_leader, L)
        attn_scores = torch.einsum("bid,bjld->bijl", q, k_lags) / math.sqrt(float(d))
        emp_corr = self._lagged_empirical_corr(stock_panel[:, :, :, 0], max_lag)
        scores = attn_scores + self.corr_scale * emp_corr

        # Mask out self-loops (j == i) and invalid/halted leaders
        eye_mask = torch.eye(n_stocks, dtype=torch.bool, device=device)
        eye_mask = eye_mask.view(1, n_stocks, n_stocks, 1)
        invalid_leader = (~valid_mask).view(bsz, 1, n_stocks, 1)
        scores = scores.masked_fill(eye_mask | invalid_leader, -1e9)

        # Hard Top-K pruning over all N * L candidate (leader, lag) edges per follower stock
        total_cands = n_stocks * max_lag
        k_eff = min(self.cfg.top_k_leaders, max(total_cands - max_lag, 1))
        flat_scores = scores.reshape(bsz, n_stocks, total_cands)  # (B, N, N*L)
        top_vals, top_flat_idx = torch.topk(flat_scores, k=k_eff, dim=-1)  # (B, N, K)

        # Masked softmax strictly over the Top-K surviving edges
        top_weights = F.softmax(top_vals, dim=-1)  # (B, N, K)
        # Zero weights if all top values were masked
        all_masked = (top_vals <= -1e8).all(dim=-1, keepdim=True)
        top_weights = torch.where(all_masked, torch.zeros_like(top_weights), top_weights)

        # Gather value vectors for the Top-K (leader, lag) edges
        v_flat = v_lags.reshape(bsz, total_cands, d)  # (B, N*L, d)
        gather_idx = top_flat_idx.reshape(bsz, n_stocks * k_eff, 1).expand(-1, -1, d)
        v_top = torch.gather(v_flat, dim=1, index=gather_idx).reshape(bsz, n_stocks, k_eff, d)
        lag_ctx = torch.sum(top_weights.unsqueeze(-1) * v_top, dim=2)  # (B, N, d)

        # Decode sparse leader graph (B, N, K, 3): (leader_id, lag_bars [1..L], attn_weight)
        leader_ids = (top_flat_idx // max_lag).to(dtype)
        lag_bars = ((top_flat_idx % max_lag) + 1).to(dtype)
        sparse_graph = torch.stack([leader_ids, lag_bars, top_weights], dim=-1)

        # Fuse self state + sparse leader context + portfolio_manager priors
        prior_e = self.prior_proj(priors)
        fused_stock = torch.cat([h_curr, lag_ctx, prior_e], dim=-1)
        stock_scores = self.stock_head(fused_stock).squeeze(-1)  # (B, N)
        stock_scores = stock_scores * valid_mask.to(dtype)

        # Cap-weighted S&P Index Catch-Up Ripple
        index_ripple = torch.sum(w * stock_scores, dim=-1)  # (B,)

        # Top-10 mega-cap vs Rest leader-lagger spread
        top_n = min(10, max(n_stocks // 2, 1))
        _, mega_idx = torch.topk(w, k=top_n, dim=-1)
        mega_mask = torch.zeros_like(valid_mask)
        mega_mask.scatter_(1, mega_idx, True)
        mega_mask = mega_mask & valid_mask
        rest_mask = (~mega_mask) & valid_mask

        mega_score = (stock_scores * mega_mask.to(dtype)).sum(dim=-1) / (
            mega_mask.to(dtype).sum(dim=-1) + 1e-8
        )
        rest_score = (stock_scores * rest_mask.to(dtype)).sum(dim=-1) / (
            rest_mask.to(dtype).sum(dim=-1) + 1e-8
        )
        leader_lagger_spread = mega_score - rest_score

        # Pooled cross-sectional latent (B, 32)
        h_pool = torch.sum(w.unsqueeze(-1) * h_curr, dim=1)
        ctx_pool = torch.sum(w.unsqueeze(-1) * lag_ctx, dim=1)
        scalars_cat = torch.stack([index_ripple, leader_lagger_spread], dim=-1)
        latent = self.pool_latent(torch.cat([h_pool, ctx_pool, scalars_cat], dim=-1))

        return {
            "stock_scores": stock_scores,
            "index_ripple": index_ripple,
            "leader_lagger_spread": leader_lagger_spread,
            "sparse_leader_graph": sparse_graph,
            "latent": latent,
        }

    @torch.no_grad()
    def predict_output(
        self,
        stock_panel: np.ndarray,
        decision_ts_utc: datetime,
        *,
        cap_weights: np.ndarray | None = None,
        pm_priors: np.ndarray | None = None,
        stock_mask: np.ndarray | None = None,
        is_oof: bool = False,
        device: torch.device | None = None,
    ) -> SpecialistOutput:
        """Run inference on a single ``(N, T, F)`` panel and return ``SpecialistOutput``."""
        dev = device or next(self.parameters()).device
        if dev is None:
            dev = select_device()
        dtype = default_dtype(dev)

        was_training = self.training
        self.eval()
        try:
            sp_t = torch.as_tensor(stock_panel, dtype=dtype, device=dev)
            if sp_t.ndim == 3:
                sp_t = sp_t.unsqueeze(0)
            cw_t = (
                torch.as_tensor(cap_weights, dtype=dtype, device=dev).unsqueeze(0)
                if cap_weights is not None
                else None
            )
            pr_t = (
                torch.as_tensor(pm_priors, dtype=dtype, device=dev).unsqueeze(0)
                if pm_priors is not None
                else None
            )
            mk_t = (
                torch.as_tensor(stock_mask, dtype=torch.bool, device=dev).unsqueeze(0)
                if stock_mask is not None
                else None
            )
            out = self.forward(sp_t, cap_weights=cw_t, pm_priors=pr_t, stock_mask=mk_t)
        finally:
            if was_training:
                self.train()

        ripple = float(out["index_ripple"][0].detach().cpu().item())
        spread = float(out["leader_lagger_spread"][0].detach().cpu().item())
        scores_np = out["stock_scores"][0].detach().cpu().numpy()
        dispersion = float(np.std(scores_np))
        latent = out["latent"][0].detach().cpu().numpy().astype(np.float32)

        scalars = {
            "index_ripple": ripple,
            "leader_lagger_spread": spread,
            "score_dispersion": dispersion,
        }
        scalar_vec = np.array([ripple, spread, dispersion], dtype=np.float32)
        return SpecialistOutput(
            specialist_name="deltalag",
            decision_ts_utc=decision_ts_utc,
            scalars=scalars,
            scalar_vec=scalar_vec,
            latent=latent,
            is_oof=is_oof,
        )
