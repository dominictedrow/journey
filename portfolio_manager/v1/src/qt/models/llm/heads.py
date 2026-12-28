"""Task heads and losses for the 8b LLM (doc 08 §6.3, D-071, D-072).

Language pass heads (from pooled text hidden states):
- ``tickers``: multi-label over tracked assets (BCE)
- ``keywords``: multi-label over the closed n-gram vocab (BCE)
- ``sentiment``: ``sentiment_bins`` (21) classes over -1..1 (CE)
- ``event``: ``n_events`` (11) classes (CE)

Price pass head (from numeric-token hidden states):
- ``DeltaHead``: predicts per-(asset, feature) and per-market-feature Δ, clipped to ``±delta_clip``
  (Huber loss with ``huber_delta``). Works identically for ``full`` and ``hybrid`` numeric layouts.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from qt.models.llm.numeric import NumericBatch


@dataclass(frozen=True)
class HeadsSpec:
    d: int
    n_assets: int
    n_asset_features: int
    n_keywords: int
    sentiment_bins: int = 21
    n_events: int = 11
    delta_clip: float = 1.0
    huber_delta: float = 0.1


@dataclass(frozen=True)
class LanguageOutputs:
    tickers: Tensor    # (B, n_assets) logits
    keywords: Tensor   # (B, n_keywords) logits
    sentiment: Tensor  # (B, sentiment_bins) logits
    event: Tensor      # (B, n_events) logits
    pooled: Tensor     # (B, d) prefix representation fed to the price pass


@dataclass(frozen=True)
class LanguageTargets:
    tickers: Tensor    # (B, n_assets) float in {0, 1}
    keywords: Tensor   # (B, n_keywords) float in {0, 1}
    sentiment: Tensor  # (B,) long in [0, sentiment_bins)
    event: Tensor      # (B,) long in [0, n_events)


@dataclass(frozen=True)
class DeltaOutputs:
    asset_delta: Tensor   # (B, A, F_a) clipped to [-delta_clip, +delta_clip]
    market_delta: Tensor  # (B, F_m) clipped to [-delta_clip, +delta_clip]


class LanguageHeads(nn.Module):
    def __init__(self, spec: HeadsSpec) -> None:
        super().__init__()
        self.spec = spec
        self.pool_norm = nn.LayerNorm(spec.d)
        self.pool_proj = nn.Linear(spec.d, spec.d)
        self.tickers = nn.Linear(spec.d, spec.n_assets)
        self.keywords = nn.Linear(spec.d, spec.n_keywords)
        self.sentiment = nn.Linear(spec.d, spec.sentiment_bins)
        self.event = nn.Linear(spec.d, spec.n_events)

    def forward(self, text_hidden: Tensor, text_mask: Tensor | None = None) -> LanguageOutputs:
        """Pool ``text_hidden`` ``(B, T, d)`` over valid tokens and run the 4 language heads."""
        if text_mask is None:
            mean_h = text_hidden.mean(dim=1)
        else:
            w = text_mask.to(dtype=text_hidden.dtype).unsqueeze(-1)
            denom = w.sum(dim=1).clamp_min(1.0)
            mean_h = (text_hidden * w).sum(dim=1) / denom
        pooled = self.pool_proj(self.pool_norm(mean_h))
        return LanguageOutputs(
            tickers=self.tickers(pooled),
            keywords=self.keywords(pooled),
            sentiment=self.sentiment(pooled),
            event=self.event(pooled),
            pooled=pooled,
        )


class DeltaHead(nn.Module):
    """Maps numeric-token hidden states to ``(asset_delta, market_delta)`` in both full & hybrid."""

    def __init__(self, spec: HeadsSpec) -> None:
        super().__init__()
        self.spec = spec
        self.per_token = nn.Linear(spec.d, 1)
        self.summary_to_asset = nn.Linear(spec.d, spec.n_asset_features)

    def forward(self, num_hidden: Tensor, batch: NumericBatch) -> DeltaOutputs:
        b = num_hidden.shape[0]
        a, fa, fm = batch.n_assets, batch.n_asset_features, batch.n_market_features
        clip = self.spec.delta_clip

        if batch.context == "full":
            a_raw = self.per_token(num_hidden[:, : a * fa]).view(b, a, fa)
            m_raw = self.per_token(num_hidden[:, a * fa : a * fa + fm]).squeeze(-1)
            return DeltaOutputs(
                asset_delta=a_raw.clamp(-clip, clip),
                market_delta=m_raw.clamp(-clip, clip),
            )

        assert batch.asset_slot_starts is not None and batch.market_starts is not None
        dev = num_hidden.device
        asset_out = num_hidden.new_zeros((b, a, fa))

        unment_b, unment_a = (~batch.mentioned_mask).nonzero(as_tuple=True)
        if unment_b.numel() > 0:
            unment_pos = batch.asset_slot_starts[unment_b, unment_a]
            asset_out[unment_b, unment_a] = self.summary_to_asset(
                num_hidden[unment_b, unment_pos]
            ).to(asset_out.dtype)

        ment_b, ment_a = batch.mentioned_mask.nonzero(as_tuple=True)
        if ment_b.numel() > 0:
            f_offsets = torch.arange(fa, device=dev).unsqueeze(0)
            pos_m = batch.asset_slot_starts[ment_b, ment_a].unsqueeze(1) + f_offsets
            asset_out[ment_b, ment_a] = (
                self.per_token(num_hidden[ment_b.unsqueeze(1), pos_m])
                .squeeze(-1)
                .to(asset_out.dtype)
            )

        b_idx = torch.arange(b, device=dev).unsqueeze(1)
        m_offsets = torch.arange(fm, device=dev).unsqueeze(0)
        market_out = self.per_token(
            num_hidden[b_idx, batch.market_starts.unsqueeze(1) + m_offsets]
        ).squeeze(-1)

        return DeltaOutputs(
            asset_delta=asset_out.clamp(-clip, clip),
            market_delta=market_out.clamp(-clip, clip),
        )


def lm_loss(logits: Tensor, targets: Tensor, *, ignore_index: int = -100) -> Tensor:
    """Next-token cross-entropy loss for pretraining."""
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=ignore_index
    )


def language_loss(
    out: LanguageOutputs, targets: LanguageTargets
) -> tuple[Tensor, dict[str, Tensor]]:
    """Combined language-pass loss (doc 08 §6.3): BCE (tickers, keywords) + CE (sent, event)."""
    parts = {
        "tickers": F.binary_cross_entropy_with_logits(
            out.tickers.float(), targets.tickers.float()
        ),
        "keywords": F.binary_cross_entropy_with_logits(
            out.keywords.float(), targets.keywords.float()
        ),
        "sentiment": F.cross_entropy(out.sentiment.float(), targets.sentiment),
        "event": F.cross_entropy(out.event.float(), targets.event),
    }
    total = parts["tickers"] + parts["keywords"] + parts["sentiment"] + parts["event"]
    return total, parts


def _masked_huber(pred: Tensor, target: Tensor, huber_delta: float, mask: Tensor | None) -> Tensor:
    valid = ~torch.isnan(target)
    if mask is not None:
        valid = valid & mask
    if not valid.any():
        return pred.float().sum() * 0.0
    return F.huber_loss(pred.float()[valid], target.float()[valid], delta=huber_delta)


def delta_loss(
    out: DeltaOutputs,
    asset_targets: Tensor,
    market_targets: Tensor,
    *,
    huber_delta: float,
    asset_mask: Tensor | None = None,
    market_mask: Tensor | None = None,
) -> Tensor:
    """Huber loss over valid (non-NaN) asset and market Δ targets."""
    loss_a = _masked_huber(out.asset_delta, asset_targets, huber_delta, asset_mask)
    loss_m = _masked_huber(out.market_delta, market_targets, huber_delta, market_mask)
    return loss_a + loss_m
