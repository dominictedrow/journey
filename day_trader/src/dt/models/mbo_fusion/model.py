"""Specialist #1: MBOFusion — Compact causal Transformer fusing MBO events + slow context."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dt.common.config import MboFusionCfg, load_settings
from dt.common.device import default_dtype, select_device
from dt.common.schemas import BookSnapshotContract, SpecialistOutput


class _CausalTransformerBlock(nn.Module):
    """Lightweight pre-norm causal Transformer block keeping total params ~14k-25k."""

    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class MBOFusionModel(nn.Module):
    """Compact (~20k param) causal Transformer fusing 128 atomic book events + 12 slow stats.

    Inputs:
        - ``event_types``: ``(B, L)`` int64 in ``0..event_vocab_size-1``
        - ``event_cont``: ``(B, L, 5)`` float32
        - ``slow_stats``: ``(B, 12)`` float32
    Outputs:
        - ``dir_logits`` / ``dir_probs``: ``(B, 3)`` for ``[Down, Flat, Up]``
        - ``sweep_logit`` / ``sweep_prob``: ``(B,)`` sweep-spike detector score
        - ``latent``: ``(B, 32)`` fused microstructure state ``h_mbo``
    """

    def __init__(self, cfg: MboFusionCfg | None = None) -> None:
        super().__init__()
        self.cfg = cfg or load_settings().models.mbo_fusion
        d = self.cfg.d_model
        half_d = max(d // 2, 4)

        self.event_emb = nn.Embedding(self.cfg.event_vocab_size, half_d)
        self.cont_proj = nn.Linear(self.cfg.event_cont_dim, d - half_d)
        self.in_norm = nn.LayerNorm(d)

        # FiLM conditioning from physical-clock slow_stats (scale + shift)
        self.slow_film = nn.Linear(self.cfg.slow_dim, 2 * d)
        self.slow_norm = nn.LayerNorm(self.cfg.slow_dim)

        ff_dim = max(d * 2, 32)
        self.blocks = nn.ModuleList(
            [
                _CausalTransformerBlock(d, self.cfg.n_heads, ff_dim, self.cfg.dropout)
                for _ in range(self.cfg.n_layers)
            ]
        )

        self.fuse_proj = nn.Sequential(
            nn.Linear(d + self.cfg.slow_dim, self.cfg.latent_dim),
            nn.LayerNorm(self.cfg.latent_dim),
            nn.GELU(),
        )
        self.dir_head = nn.Linear(self.cfg.latent_dim, 3)
        self.sweep_head = nn.Linear(self.cfg.latent_dim, 1)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        event_types: torch.Tensor,
        event_cont: torch.Tensor,
        slow_stats: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        _, seq_len = event_types.shape
        device = event_types.device

        ev_e = self.event_emb(event_types.clamp(0, self.cfg.event_vocab_size - 1))
        ct_e = self.cont_proj(event_cont)
        tokens = self.in_norm(torch.cat([ev_e, ct_e], dim=-1))

        # FiLM injection of slow physical-clock stats across all event tokens
        slow_n = self.slow_norm(slow_stats)
        gamma_beta = self.slow_film(slow_n)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        tokens = tokens * (1.0 + 0.1 * torch.tanh(gamma).unsqueeze(1)) + beta.unsqueeze(1)

        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=device, dtype=torch.bool),
            diagonal=1,
        )
        h = tokens
        for blk in self.blocks:
            h = blk(h, causal_mask)

        # Terminal causal token fused with physical-clock slow stats
        h_last = h[:, -1, :]
        latent = self.fuse_proj(torch.cat([h_last, slow_n], dim=-1))
        dir_logits = self.dir_head(latent)
        dir_probs = F.softmax(dir_logits, dim=-1)
        sweep_logit = self.sweep_head(latent).squeeze(-1)
        sweep_prob = torch.sigmoid(sweep_logit)

        return {
            "dir_logits": dir_logits,
            "dir_probs": dir_probs,
            "sweep_logit": sweep_logit,
            "sweep_prob": sweep_prob,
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
        """Run inference on a single ``BookSnapshotContract`` and return ``SpecialistOutput``."""
        dev = device or next(self.parameters()).device
        if dev is None:
            dev = select_device()
        dtype = default_dtype(dev)

        was_training = self.training
        self.eval()
        try:
            ev_t = torch.as_tensor(book.event_types, dtype=torch.long, device=dev).unsqueeze(0)
            ev_c = torch.as_tensor(book.event_cont, dtype=dtype, device=dev).unsqueeze(0)
            slow = torch.as_tensor(book.slow_stats, dtype=dtype, device=dev).unsqueeze(0)
            out = self.forward(ev_t, ev_c, slow)
        finally:
            if was_training:
                self.train()

        probs = out["dir_probs"][0].detach().cpu().numpy().astype(np.float32)
        sweep = float(out["sweep_prob"][0].detach().cpu().item())
        latent = out["latent"][0].detach().cpu().numpy().astype(np.float32)
        net_dir = float(probs[2] - probs[0])

        scalars = {
            "p_down": float(probs[0]),
            "p_flat": float(probs[1]),
            "p_up": float(probs[2]),
            "net_dir": net_dir,
            "sweep_prob": sweep,
        }
        scalar_vec = np.array(
            [probs[0], probs[1], probs[2], net_dir, sweep], dtype=np.float32
        )
        return SpecialistOutput(
            specialist_name="mbo_fusion",
            decision_ts_utc=book.as_of_utc,
            scalars=scalars,
            scalar_vec=scalar_vec,
            latent=latent,
            is_oof=is_oof,
        )
