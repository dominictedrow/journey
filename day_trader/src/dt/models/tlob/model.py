"""Specialist #2: TLOB — Bilinear Normalization (BiN) + Dual-Attention over (B, 128, 40) LOB."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dt.common.config import TlobCfg, load_settings
from dt.common.device import default_dtype, select_device
from dt.common.schemas import BookSnapshotContract, SpecialistOutput


class BilinearNormalization(nn.Module):
    """Bilinear Normalization (BiN) across both temporal (T) and feature (F) axes.

    Centers local price drift across the window ``T`` while preserving cross-level volume
    ratios across the ``F`` book columns strictly inside each ``(B, T, F)`` slice.
    """

    def __init__(self, seq_len: int, feat_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.gamma_t = nn.Parameter(torch.ones(1, 1, feat_dim))
        self.beta_t = nn.Parameter(torch.zeros(1, 1, feat_dim))
        self.gamma_f = nn.Parameter(torch.ones(1, seq_len, 1))
        self.beta_f = nn.Parameter(torch.zeros(1, seq_len, 1))
        self.y_t = nn.Parameter(torch.tensor(0.5))
        self.y_f = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        # Mode 1: temporal normalization per feature
        mu_t = x.mean(dim=1, keepdim=True)
        std_t = torch.sqrt(x.var(dim=1, unbiased=False, keepdim=True) + self.eps)
        z_t = (x - mu_t) / std_t
        z_t = self.gamma_t * z_t + self.beta_t

        # Mode 2: feature normalization per timestamp
        mu_f = x.mean(dim=2, keepdim=True)
        std_f = torch.sqrt(x.var(dim=2, unbiased=False, keepdim=True) + self.eps)
        z_f = (x - mu_f) / std_f
        t_len = x.shape[1]
        if t_len == self.gamma_f.shape[1]:
            z_f = self.gamma_f * z_f + self.beta_f
        else:
            z_f = self.gamma_f[:, :t_len, :] * z_f + self.beta_f[:, :t_len, :]

        w = torch.sigmoid(torch.stack([self.y_t, self.y_f]))
        w = w / (w.sum() + self.eps)
        return w[0] * z_t + w[1] * z_f


class _DualAttentionLayer(nn.Module):
    """Alternating Spatial (cross-level/feature) and Causal Temporal Attention."""

    def __init__(
        self,
        d_model: int,
        n_levels: int,
        n_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.n_levels = n_levels
        self.d_level = max(d_model // n_levels, 4)
        self.spatial_in = nn.Linear(d_model, n_levels * self.d_level)
        self.spatial_norm = nn.LayerNorm(self.d_level)
        sp_heads = min(n_heads, self.d_level)
        if self.d_level % sp_heads != 0:
            sp_heads = 1
        self.spatial_attn = nn.MultiheadAttention(
            embed_dim=self.d_level,
            num_heads=sp_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.spatial_out = nn.Linear(n_levels * self.d_level, d_model)

        self.temp_norm = nn.LayerNorm(d_model)
        self.temp_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        # 1) Spatial attention across LOB levels independently at each time step (zero lookahead)
        sp = self.spatial_in(x).view(bsz * seq_len, self.n_levels, self.d_level)
        sp_n = self.spatial_norm(sp)
        sp_out, _ = self.spatial_attn(sp_n, sp_n, sp_n, need_weights=False)
        sp_flat = (sp + sp_out).reshape(bsz, seq_len, self.n_levels * self.d_level)
        x = x + self.spatial_out(sp_flat)

        # 2) Causal temporal attention across snapshots 0..T-1
        h_t = self.temp_norm(x)
        t_out, _ = self.temp_attn(h_t, h_t, h_t, attn_mask=causal_mask, need_weights=False)
        x = x + t_out

        # 3) Feed-forward refinement
        x = x + self.ffn(self.ffn_norm(x))
        return x


class TLOBModel(nn.Module):
    """Specialist #2: TLOB over ``(B, 128, 40)`` 10-level order-book history.

    Supervised on spread-clearing moves: ``[P(Down_Clear), P(Trapped_In_Spread), P(Up_Clear)]``.
    Emits ``64``-dim latent ``h_tlob``.
    """

    def __init__(self, cfg: TlobCfg | None = None) -> None:
        super().__init__()
        self.cfg = cfg or load_settings().models.tlob
        n_levels = max(self.cfg.feat_dim // 4, 2)

        self.bin = BilinearNormalization(self.cfg.seq_len, self.cfg.feat_dim)
        self.in_proj = nn.Linear(self.cfg.feat_dim, self.cfg.d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.cfg.seq_len, self.cfg.d_model) * 0.02)

        self.layers = nn.ModuleList(
            [
                _DualAttentionLayer(
                    d_model=self.cfg.d_model,
                    n_levels=n_levels,
                    n_heads=self.cfg.n_heads,
                    dropout=self.cfg.dropout,
                )
                for _ in range(self.cfg.n_layers)
            ]
        )

        self.latent_proj = nn.Sequential(
            nn.LayerNorm(self.cfg.d_model),
            nn.Linear(self.cfg.d_model, self.cfg.latent_dim),
            nn.GELU(),
        )
        self.cls_head = nn.Linear(self.cfg.latent_dim, 3)

    def forward(self, lob_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        # lob_seq: (B, T, F)
        _, seq_len, _ = lob_seq.shape
        device = lob_seq.device

        x = self.bin(lob_seq)
        x = self.in_proj(x)
        x = x + self.pos_emb[:, :seq_len, :]

        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=device, dtype=torch.bool),
            diagonal=1,
        )
        for layer in self.layers:
            x = layer(x, causal_mask)

        latent = self.latent_proj(x[:, -1, :])
        logits = self.cls_head(latent)
        probs = F.softmax(logits, dim=-1)
        clear_prob = 1.0 - probs[:, 1]

        return {
            "spread_clear_logits": logits,
            "spread_clear_probs": probs,
            "clear_prob": clear_prob,
            "latent": latent,
        }

    @torch.no_grad()
    def predict_output(
        self,
        book: BookSnapshotContract,
        *,
        is_oof: bool = False,
        device: torch.device | None = None,
    ) -> SpecialistOutput:
        """Run inference on ``book.lob_seq`` and emit standardized ``SpecialistOutput``."""
        dev = device or next(self.parameters()).device
        if dev is None:
            dev = select_device()
        dtype = default_dtype(dev)

        was_training = self.training
        self.eval()
        try:
            lob_t = torch.as_tensor(book.lob_seq, dtype=dtype, device=dev).unsqueeze(0)
            out = self.forward(lob_t)
        finally:
            if was_training:
                self.train()

        probs = out["spread_clear_probs"][0].detach().cpu().numpy().astype(np.float32)
        clear_p = float(out["clear_prob"][0].detach().cpu().item())
        latent = out["latent"][0].detach().cpu().numpy().astype(np.float32)
        net_clear = float(probs[2] - probs[0])

        scalars = {
            "p_down_clear": float(probs[0]),
            "p_trapped": float(probs[1]),
            "p_up_clear": float(probs[2]),
            "clear_prob": clear_p,
            "net_clear": net_clear,
        }
        scalar_vec = np.array(
            [probs[0], probs[1], probs[2], clear_p, net_clear], dtype=np.float32
        )
        return SpecialistOutput(
            specialist_name="tlob",
            decision_ts_utc=book.as_of_utc,
            scalars=scalars,
            scalar_vec=scalar_vec,
            latent=latent,
            is_oof=is_oof,
        )
