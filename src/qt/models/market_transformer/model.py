"""Phase 10b Market Transformer architecture, losses, and limit-price decoder (doc 10 §4.3, D-084).

Architecture:
- Projects ``lookback_bars`` historical bar tokens (``Linear(bar_dim, d)`` + learnable positional
  encoding), a context token (``Linear(ctx_dim, d)``), and an order ``side`` embedding
  (``Embedding(2, d)``) into a sequence of width ``d = 512``.
- ``layers`` (default 6) pre-LayerNorm bidirectional transformer encoder blocks:
  - Multi-head self-attention (``heads = 16``, ``d_head = 32``) via
    ``F.scaled_dot_product_attention`` (PyTorch default init on attention projections).
  - Pre-LayerNorm -> ``4d`` ReLU FFN with Kaiming-normal (``nonlinearity='relu'``) init on FFN
    linear layers.
- Final ``LayerNorm(d)`` on the context token representation feeding:
  - Quantile price head: ``Linear(d, len(quantiles))`` predicting ``q10..q90`` next-session
    favorable-extreme ``% move``.
  - Auxiliary ``buy/sell`` head: ``Linear(d, 2)`` returning ``side_logits``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qt.common.config import MarketTransformerCfg
from qt.models.market_transformer.data import normalize_side


class _EncoderBlock(nn.Module):
    """Pre-LayerNorm transformer encoder block with SDPA attention and Kaiming-normal ReLU FFN."""

    def __init__(
        self,
        d: int,
        heads: int,
        dropout: float = 0.1,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"d ({d}) must be divisible by heads ({heads})")
        self.d = d
        self.heads = heads
        self.d_head = d // heads
        self.dropout = float(dropout)
        self.activation = activation

        self.norm1 = nn.LayerNorm(d)
        # Attention projections keep PyTorch default init (D-084 / doc 10 §4.3).
        self.qkv = nn.Linear(d, 3 * d)
        self.out_proj = nn.Linear(d, d)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.ffn_drop = nn.Dropout(dropout)

        # Kaiming-normal init on ReLU FFN linear layers (D-084 / doc 10 §4.3).
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_normal_(self.fc2.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: Tensor) -> Tensor:
        bsz, seq_len, _ = x.shape

        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, d_head)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_drop = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=attn_drop, is_causal=False)
        attn = attn.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.d)
        x = x + self.resid_drop(self.out_proj(attn))

        h2 = self.norm2(x)
        h2 = self.fc1(h2)
        h2 = F.relu(h2) if self.activation == "relu" else F.gelu(h2)
        h2 = self.ffn_drop(h2)
        x = x + self.resid_drop(self.fc2(h2))
        return x


class MarketTransformer(nn.Module):
    """6L x 16H x 512d Transformer predicting favorable-extreme ``% move`` quantiles + side."""

    def __init__(
        self,
        bar_dim: int,
        ctx_dim: int,
        cfg: MarketTransformerCfg,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.bar_dim = int(bar_dim)
        self.ctx_dim = int(ctx_dim)
        self.cfg = cfg
        self.d = int(cfg.d)
        self.heads = int(cfg.heads)
        self.layers = int(cfg.layers)
        self.quantiles: tuple[float, ...] = tuple(float(q) for q in cfg.quantiles)
        self.lookback_bars = int(cfg.lookback_bars)

        self.bar_proj = nn.Linear(self.bar_dim, self.d)
        self.ctx_proj = nn.Linear(self.ctx_dim, self.d)
        self.side_emb = nn.Embedding(2, self.d)
        self.pos_emb = nn.Parameter(torch.empty(1, self.lookback_bars, self.d))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        self.in_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                _EncoderBlock(
                    d=self.d,
                    heads=self.heads,
                    dropout=dropout,
                    activation=cfg.activation,
                )
                for _ in range(self.layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.d)
        self.quantile_head = nn.Linear(self.d, len(self.quantiles))
        self.side_head = nn.Linear(self.d, 2)

    def _positional_encoding(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Tensor:
        if seq_len <= self.pos_emb.shape[1]:
            return self.pos_emb[:, :seq_len, :].to(device=device, dtype=dtype)
        # Sinusoidal fallback if caller provides more bars than cfg.lookback_bars.
        pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, self.d, 2, device=device, dtype=torch.float32)
            * (-np.log(10000.0) / self.d)
        )
        pe = torch.zeros(1, seq_len, self.d, device=device, dtype=torch.float32)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div[: self.d // 2])
        return pe.to(dtype=dtype)

    def forward(
        self,
        bars: Tensor,
        context: Tensor,
        side: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Forward pass.

        Parameters
        ----------
        bars : Tensor
            Shape ``(B, L, bar_dim)``.
        context : Tensor
            Shape ``(B, ctx_dim)``.
        side : Tensor
            Shape ``(B,)`` integer tensor (0 = buy, 1 = sell).

        Returns
        -------
        tuple[Tensor, Tensor]
            ``(pred_quantiles, side_logits)`` with shapes ``(B, len(quantiles))`` and ``(B, 2)``.
        """
        if bars.ndim != 3:
            raise ValueError(f"bars must be 3D (B, L, F_bar), got shape {tuple(bars.shape)}")
        if context.ndim != 2:
            raise ValueError(f"context must be 2D (B, F_ctx), got shape {tuple(context.shape)}")
        if side.ndim != 1:
            raise ValueError(f"side must be 1D (B,), got shape {tuple(side.shape)}")

        seq_len = bars.shape[1]
        bar_tok = self.bar_proj(bars) + self._positional_encoding(seq_len, bars.device, bars.dtype)
        ctx_tok = self.ctx_proj(context).unsqueeze(1)
        side_tok = self.side_emb(side.long()).unsqueeze(1)

        x = torch.cat([ctx_tok, side_tok, bar_tok], dim=1)  # (B, L + 2, d)
        x = self.in_drop(x)
        for blk in self.blocks:
            x = blk(x)
        pooled = self.final_norm(x[:, 0])  # context token representation
        pred_quantiles = self.quantile_head(pooled)
        side_logits = self.side_head(pooled)
        return pred_quantiles, side_logits


def pinball_loss(
    pred_q: Tensor,
    target: Tensor,
    quantiles: Sequence[float] | Tensor,
) -> Tensor:
    """Standard quantile (pinball) loss averaged over batch and quantiles.

    For error ``e = target - pred_q`` and quantile ``tau in (0, 1)``:
    ``L_tau(e) = max(tau * e, (tau - 1) * e)``.
    """
    if pred_q.ndim != 2:
        raise ValueError(f"pred_q must be 2D (B, Q), got shape {tuple(pred_q.shape)}")
    t = target.reshape(-1, 1).to(device=pred_q.device, dtype=pred_q.dtype)
    q = (
        quantiles.to(device=pred_q.device, dtype=pred_q.dtype)
        if isinstance(quantiles, Tensor)
        else torch.tensor(list(quantiles), device=pred_q.device, dtype=pred_q.dtype)
    ).reshape(1, -1)
    if q.shape[1] != pred_q.shape[1]:
        raise ValueError(
            f"quantiles length ({q.shape[1]}) must match pred_q.shape[1] ({pred_q.shape[1]})"
        )
    err = t - pred_q
    return torch.maximum(q * err, (q - 1.0) * err).mean()


def monotonicity_penalty(pred_q: Tensor) -> Tensor:
    """Non-crossing penalty penalizing ``relu(pred_q[..., :-1] - pred_q[..., 1:])``."""
    if pred_q.shape[-1] <= 1:
        return pred_q.new_zeros(())
    return F.relu(pred_q[..., :-1] - pred_q[..., 1:]).mean()


def market_transformer_loss(
    pred_q: Tensor,
    side_logits: Tensor,
    target: Tensor,
    side: Tensor,
    quantiles: Sequence[float] | Tensor,
    *,
    aux_side_weight: float = 0.1,
    non_crossing_weight: float = 1.0,
) -> tuple[Tensor, dict[str, float]]:
    """Combined pinball + monotonicity non-crossing + auxiliary buy/sell CE loss."""
    pb = pinball_loss(pred_q, target, quantiles)
    mono = monotonicity_penalty(pred_q)
    ce = F.cross_entropy(side_logits, side.long())
    total = pb + float(non_crossing_weight) * mono + float(aux_side_weight) * ce
    parts = {
        "total": float(total.detach().item()),
        "pinball": float(pb.detach().item()),
        "monotonicity": float(mono.detach().item()),
        "aux_side_ce": float(ce.detach().item()),
    }
    return total, parts


def predict_limit_price(
    last_price: float,
    side: str | int,
    pred_quantiles: Sequence[float] | Tensor | np.ndarray,
    quantiles: Sequence[float],
    target_quantile: float = 0.7,
    *,
    min_price_mult: float = 0.5,
    max_price_mult: float = 1.5,
) -> float:
    """Decode predicted ``% move`` quantiles into a strictly positive, sane limit price.

    Directional fill-probability semantics (consistent with ``y_pct_move``):
    - **Buy** (``side = 0`` / ``'buy'``): target is ``Y = (next_low - ref) / ref`` (typically
      ``<= 0``). A buy limit at ``ref * (1 + m)`` fills iff ``next_low <= limit``, i.e. ``Y <= m``.
      So ``P(fill) = CDF_Y(m) = target_quantile`` -> we select the ``target_quantile``-th quantile
      (e.g. ``q70``). Higher ``target_quantile`` -> higher bid -> higher fill probability.
    - **Sell** (``side = 1`` / ``'sell'``): target is ``Y = (next_high - ref) / ref`` (typically
      ``>= 0``). A sell limit at ``ref * (1 + m)`` fills iff ``next_high >= limit``, i.e.
      ``Y >= m``. So ``P(fill) = 1 - CDF_Y(m) = target_quantile``, i.e.
      ``CDF_Y(m) = 1 - target_quantile`` -> we select the ``(1 - target_quantile)``-th quantile
      (e.g. ``q30`` for ``target_quantile = 0.7``). Higher ``target_quantile`` -> lower ask ->
      higher fill probability.

    Predicted quantiles are sorted ascending prior to interpolation to guarantee monotonicity, and
    the final price is clamped to ``[max(1e-6, min_price_mult * last_price), max_price_mult *
    last_price]`` so extreme outlier predictions can never produce non-positive or absurd prices.
    """
    lp = float(last_price)
    if not np.isfinite(lp) or lp <= 0.0:
        raise ValueError(f"last_price must be positive and finite, got {last_price!r}")
    tq = float(target_quantile)
    if not (0.0 < tq < 1.0):
        raise ValueError(f"target_quantile must be in (0, 1), got {target_quantile!r}")

    side_int = normalize_side(side)
    if isinstance(pred_quantiles, Tensor):
        vals = pred_quantiles.detach().cpu().numpy().astype(np.float64).reshape(-1)
    else:
        vals = np.asarray(pred_quantiles, dtype=np.float64).reshape(-1)
    qs = np.asarray(quantiles, dtype=np.float64).reshape(-1)
    if len(vals) == 0 or len(vals) != len(qs):
        raise ValueError(
            f"pred_quantiles length ({len(vals)}) must be non-empty and match quantiles ({len(qs)})"
        )
    if not np.all(np.isfinite(vals)):
        raise ValueError("pred_quantiles contains non-finite values")

    # Sort both ascending for guaranteed monotonicity even if raw head crossed.
    q_sorted = np.sort(qs)
    pred_sorted = np.sort(vals)

    effective_q = tq if side_int == 0 else (1.0 - tq)
    move = float(np.interp(effective_q, q_sorted, pred_sorted))
    raw_price = lp * (1.0 + move)

    lo = max(1e-6, float(min_price_mult) * lp)
    hi = max(lo, float(max_price_mult) * lp)
    return float(np.clip(raw_price, lo, hi))
