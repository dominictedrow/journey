"""#9 CGCMA: Causal Lag-Gated Cross-Modal Attention with Cosine Dedup & Null-Event Sink."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dt.common.config import CgcmaCfg
from dt.common.schemas import SpecialistOutput


@dataclass(frozen=True)
class CgcmaForward:
    """Outputs of a CGCMA forward pass."""

    drift_forecast: torch.Tensor  # (B, H) event-adjusted 15m drift
    news_trust_gate: torch.Tensor  # (B,) in [0, 1]; exactly 0.0 when no valid causal news
    latent: torch.Tensor  # (B, latent_dim) fused representation
    effective_event_mask: torch.Tensor  # (B, M) bool mask after PIT + dedup filtering
    attn_weights: torch.Tensor  # (B, n_heads, M + 1) attention weights incl. null sink


def deduplicate_events(
    news_embs: torch.Tensor,
    dt_sec: torch.Tensor,
    valid_mask: torch.Tensor,
    cosine_thresh: float = 0.92,
) -> torch.Tensor:
    """Filter future lags (``dt_sec < 0``) and syndicated duplicate headlines (cosine > thresh).

    Older events (larger ``dt_sec``) take precedence over newer duplicates so syndicated wire
    re-broadcasts cannot reset the freshness lag clock.

    Args:
        news_embs: ``(B, M, D_emb)`` embeddings.
        dt_sec: ``(B, M)`` elapsed seconds since receipt/scoring (``< 0`` is strictly future).
        valid_mask: ``(B, M)`` boolean validity mask.
        cosine_thresh: Cosine similarity threshold above which newer duplicates are masked.

    Returns:
        Boolean mask ``(B, M)`` where ``True`` marks valid, causal, non-duplicate events.
    """
    causal_valid = valid_mask.bool() & (dt_sec >= 0.0)
    bsz, num_events, _ = news_embs.shape
    if num_events <= 1:
        return causal_valid

    normed = F.normalize(news_embs, p=2, dim=-1, eps=1e-8)
    # Pairwise cosine similarity: (B, M, M)
    sim = torch.bmm(normed, normed.transpose(1, 2))

    # Event i is strictly "earlier" than event j if dt_sec[i] > dt_sec[j],
    # or dt_sec[i] == dt_sec[j] and i < j.
    dt_i = dt_sec.unsqueeze(2)  # (B, M, 1)
    dt_j = dt_sec.unsqueeze(1)  # (B, 1, M)
    idx = torch.arange(num_events, device=news_embs.device)
    earlier_tie = idx.unsqueeze(1) < idx.unsqueeze(0)  # (M, M)
    i_precedes_j = (dt_i > dt_j) | ((dt_i == dt_j) & earlier_tie.unsqueeze(0))

    # Event j is a duplicate if any valid causal earlier event i has cosine similarity > thresh
    dup_pair = (
        i_precedes_j
        & causal_valid.unsqueeze(2)
        & (sim > cosine_thresh)
    )
    is_duplicate_j = dup_pair.any(dim=1)  # (B, M)
    return causal_valid & (~is_duplicate_j)


class LagGatedCrossModalAttention(nn.Module):
    """Cross-modal attention with monotone lag decay and a zero-value learnable null-event sink."""

    def __init__(
        self,
        d_model: int,
        news_emb_dim: int,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(news_emb_dim, d_model)
        self.v_proj = nn.Linear(news_emb_dim, d_model)
        # Zero bias on out_proj guarantees ctx == 0 -> delta == 0 identically
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Learnable Null-Event Sink key & logit bias; its value vector is strictly pinned to zero!
        self.null_key = nn.Parameter(torch.randn(1, n_heads, 1, self.head_dim) * 0.02)
        self.null_logit_bias = nn.Parameter(torch.zeros(1, n_heads, 1))

        # Monotone lag-decay parameters: gamma(dt) = softplus(log_rate)*log1p(dt/60)
        # + softplus(lin_rate)*(dt/3600) + softplus(mlp(log1p(dt/60)))
        self.log_decay_raw = nn.Parameter(torch.full((1, n_heads, 1), 0.25))
        self.lin_decay_raw = nn.Parameter(torch.full((1, n_heads, 1), -1.0))
        self.lag_mlp = nn.Sequential(
            nn.Linear(1, n_heads * 2),
            nn.SiLU(),
            nn.Linear(n_heads * 2, n_heads),
        )

    def lag_decay(self, dt_sec: torch.Tensor) -> torch.Tensor:
        """Compute non-negative lag-decay penalty ``gamma(dt)`` of shape ``(B, n_heads, M)``."""
        dt_pos = dt_sec.clamp_min(0.0)
        log_min = torch.log1p(dt_pos / 60.0)  # (B, M)
        hrs = dt_pos / 3600.0  # (B, M)

        log_rate = F.softplus(self.log_decay_raw)  # (1, H, 1)
        lin_rate = F.softplus(self.lin_decay_raw)  # (1, H, 1)
        mlp_term = F.softplus(self.lag_mlp(log_min.unsqueeze(-1))).transpose(1, 2)  # (B, H, M)
        return log_rate * log_min.unsqueeze(1) + lin_rate * hrs.unsqueeze(1) + 0.1 * mlp_term

    def forward(
        self,
        query_state: torch.Tensor,
        news_embs: torch.Tensor,
        dt_sec: torch.Tensor,
        effective_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Attend from numeric query ``(B, d_model)`` to news ``(B, M, news_emb_dim)`` + null sink.

        Returns:
            ``(delta_state (B, d_model), news_trust_gate (B,), attn_weights (B, H, M+1))``.
        """
        bsz, num_events, _ = news_embs.shape
        q = self.q_proj(query_state).reshape(bsz, self.n_heads, 1, self.head_dim)
        k_news = self.k_proj(news_embs).reshape(
            bsz, num_events, self.n_heads, self.head_dim
        ).transpose(1, 2)
        v_news = self.v_proj(news_embs).reshape(
            bsz, num_events, self.n_heads, self.head_dim
        ).transpose(1, 2)

        # News attention logits with continuous lag-decay penalty -gamma(dt)
        logits_news = torch.matmul(q, k_news.transpose(-1, -2)).squeeze(2) * self.scale  # (B, H, M)
        logits_news = logits_news - self.lag_decay(dt_sec)

        # Strictly mask invalid, future (dt_sec < 0), and deduplicated events to -inf
        mask_expanded = effective_mask.unsqueeze(1)  # (B, 1, M)
        logits_news = logits_news.masked_fill(~mask_expanded, float("-inf"))

        # Append learnable Null-Event Sink logit (always unmasked)
        k_null = self.null_key.expand(bsz, -1, -1, -1)
        logits_null = (
            torch.matmul(q, k_null.transpose(-1, -2)).squeeze(2) * self.scale
            + self.null_logit_bias
        )  # (B, H, 1)

        all_logits = torch.cat((logits_news, logits_null), dim=-1)  # (B, H, M + 1)
        attn_weights = F.softmax(all_logits, dim=-1)

        # Value vector of the Null-Event Sink is STRICTLY PINNED TO ZERO!
        v_null = torch.zeros(
            (bsz, self.n_heads, 1, self.head_dim),
            device=news_embs.device,
            dtype=news_embs.dtype,
        )
        v_all = torch.cat((v_news, v_null), dim=2)  # (B, H, M + 1, D)
        ctx = torch.matmul(attn_weights.unsqueeze(2), v_all).squeeze(2)  # (B, H, D)
        ctx = ctx.reshape(bsz, self.d_model)

        delta_state = self.out_proj(ctx)
        # news_trust_gate = 1 - P(null_sink) in [0, 1]; exactly 0.0 when all news masked
        null_weight = attn_weights[:, :, -1].mean(dim=1)
        news_trust_gate = (1.0 - null_weight).clamp(0.0, 1.0)
        return delta_state, news_trust_gate, attn_weights


class Cgcma(nn.Module):
    """#9 CGCMA specialist fusing causal numeric bars with asynchronous news/8-K/Fed embeddings."""

    def __init__(self, cfg: CgcmaCfg | None = None) -> None:
        super().__init__()
        self.cfg = cfg or CgcmaCfg(
            bar_seq_len=32,
            bar_feat_dim=24,
            news_emb_dim=64,
            max_events=8,
            dedup_cosine_thresh=0.92,
            horizon=15,
            d_model=32,
            n_heads=4,
            latent_dim=32,
        )
        self.bar_embed = nn.Linear(self.cfg.bar_feat_dim, self.cfg.d_model)
        self.bar_pos = nn.Parameter(
            torch.randn(1, self.cfg.bar_seq_len, self.cfg.d_model) * 0.02
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.cfg.d_model,
            nhead=self.cfg.n_heads,
            dim_feedforward=self.cfg.d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.bar_encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.bar_norm = nn.LayerNorm(self.cfg.d_model)

        self.cross_attn = LagGatedCrossModalAttention(
            d_model=self.cfg.d_model,
            news_emb_dim=self.cfg.news_emb_dim,
            n_heads=self.cfg.n_heads,
        )
        self.fused_norm = nn.LayerNorm(self.cfg.d_model)
        self.latent_proj = nn.Linear(self.cfg.d_model, self.cfg.latent_dim)
        self.base_drift_head = nn.Sequential(
            nn.Linear(self.cfg.d_model, self.cfg.d_model),
            nn.GELU(),
            nn.Linear(self.cfg.d_model, self.cfg.horizon),
        )
        self.news_drift_head = nn.Linear(self.cfg.d_model, self.cfg.horizon, bias=False)

    def forward(
        self,
        numeric_bars: torch.Tensor,
        news_embs: torch.Tensor,
        dt_sec: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> CgcmaForward:
        """Fuse causal numeric bars ``(B, L, F)`` with async news ``(B, M, D_emb)``."""
        if numeric_bars.ndim != 3:
            raise ValueError(
                f"Expected numeric_bars (B, L, F), got shape {tuple(numeric_bars.shape)}"
            )
        _, seq_len, feat_dim = numeric_bars.shape
        if seq_len != self.cfg.bar_seq_len or feat_dim != self.cfg.bar_feat_dim:
            raise ValueError(
                f"Expected numeric_bars (B, {self.cfg.bar_seq_len}, {self.cfg.bar_feat_dim}), "
                f"got {tuple(numeric_bars.shape)}"
            )
        if news_embs.shape[-1] != self.cfg.news_emb_dim:
            raise ValueError(
                f"Expected news_emb_dim={self.cfg.news_emb_dim}, got {news_embs.shape[-1]}"
            )

        # Strict causal bar encoding
        x = self.bar_embed(numeric_bars) + self.bar_pos
        causal_mask = torch.triu(
            torch.full(
                (seq_len, seq_len),
                float("-inf"),
                device=numeric_bars.device,
                dtype=numeric_bars.dtype,
            ),
            diagonal=1,
        )
        h_bars = self.bar_norm(self.bar_encoder(x, mask=causal_mask))
        q_t = h_bars[:, -1, :]  # (B, d_model)

        # Strict PIT (dt_sec >= 0) + cosine novelty deduplication
        eff_mask = deduplicate_events(
            news_embs=news_embs,
            dt_sec=dt_sec,
            valid_mask=valid_mask,
            cosine_thresh=self.cfg.dedup_cosine_thresh,
        )
        delta_state, news_trust_gate, attn_weights = self.cross_attn(
            query_state=q_t,
            news_embs=news_embs,
            dt_sec=dt_sec,
            effective_mask=eff_mask,
        )

        # When no valid news is present, delta_state == 0 and news_trust_gate == 0
        h_fused = self.fused_norm(q_t + delta_state)
        latent = self.latent_proj(h_fused)
        drift_forecast = self.base_drift_head(q_t) + self.news_drift_head(delta_state)

        return CgcmaForward(
            drift_forecast=drift_forecast,
            news_trust_gate=news_trust_gate,
            latent=latent,
            effective_event_mask=eff_mask,
            attn_weights=attn_weights,
        )

    @torch.no_grad()
    def predict_output(
        self,
        numeric_bars: torch.Tensor,
        news_embs: torch.Tensor,
        dt_sec: torch.Tensor,
        valid_mask: torch.Tensor,
        decision_ts_utc: datetime,
        is_oof: bool = True,
    ) -> SpecialistOutput:
        """Emit standardized ``SpecialistOutput`` for a single decision snapshot."""
        was_training = self.training
        self.eval()
        try:
            bars = numeric_bars.unsqueeze(0) if numeric_bars.ndim == 2 else numeric_bars
            embs = news_embs.unsqueeze(0) if news_embs.ndim == 2 else news_embs
            lags = dt_sec.unsqueeze(0) if dt_sec.ndim == 1 else dt_sec
            mask = valid_mask.unsqueeze(0) if valid_mask.ndim == 1 else valid_mask
            if bars.shape[0] != 1:
                raise ValueError("predict_output expects batch size 1")
            out = self.forward(bars, embs, lags, mask)
            drift = out.drift_forecast[0].detach().cpu().numpy().astype(np.float32)
            trust = float(out.news_trust_gate[0].detach().cpu().item())
            lat = out.latent[0].detach().cpu().numpy().astype(np.float32)
            active_events = float(out.effective_event_mask[0].sum().detach().cpu().item())

            scalars = {
                "drift_1m": float(drift[0]),
                "drift_5m": float(drift[min(4, len(drift) - 1)]),
                "drift_15m": float(drift[-1]),
                "drift_cum_15m": float(drift.sum()),
                "news_trust_gate": trust,
                "active_events": active_events,
            }
            scalar_vec = np.concatenate(
                [drift, np.asarray([trust, active_events], dtype=np.float32)]
            ).astype(np.float32)
            return SpecialistOutput(
                specialist_name="cgcma",
                decision_ts_utc=decision_ts_utc,
                scalars=scalars,
                scalar_vec=scalar_vec,
                latent=lat,
                is_oof=is_oof,
            )
        finally:
            if was_training:
                self.train()
