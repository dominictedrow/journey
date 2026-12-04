"""Numeric token embeddings for the LLM price pass (doc 08 §6.2, D-071, D-073).

Supports both layouts behind a single config key (``llm.context: full | hybrid``):
- ``full``: one token per ``(asset, feature)`` across every tracked asset, plus one token per
  market feature.
- ``hybrid``: one token per feature for mentioned asset(s), one summary token per unmentioned
  asset (learned projection of its full feature vector), plus one token per market feature.

Both layouts return a ``NumericBatch`` carrying exact token-to-(asset, feature) placement metadata
so ``DeltaHead`` produces identical ``(B, A, F_a)`` and ``(B, F_m)`` output shapes in either mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

ContextMode = Literal["full", "hybrid"]


@dataclass(frozen=True)
class NumericSpec:
    n_assets: int
    n_asset_features: int
    n_market_features: int
    d: int
    context: ContextMode = "hybrid"


@dataclass(frozen=True)
class NumericBatch:
    """Embedded numeric tokens plus index metadata for ``DeltaHead``."""

    tokens: Tensor            # (B, N_max, d)
    valid_mask: Tensor        # (B, N_max) bool — False for padding slots in ragged hybrid batches
    context: ContextMode
    n_assets: int
    n_asset_features: int
    n_market_features: int
    mentioned_mask: Tensor    # (B, A) bool
    # Per-sample position maps into N_max:
    # - In full mode: asset tokens are [0 : A*F_a], market tokens are [A*F_a : A*F_a + F_m].
    # - In hybrid mode: asset_slot_starts[b, a] is the starting index in N_max for asset a
    #   (length F_a if mentioned_mask[b, a] else length 1), and market_starts[b] is the start of
    #   the F_m market tokens.
    asset_slot_starts: Tensor | None = None  # (B, A) long in hybrid mode
    market_starts: Tensor | None = None      # (B,) long in hybrid mode


class NumericEmbedder(nn.Module):
    """Maps standardized numeric panels ``(asset_values, market_values)`` to ``d``-dim tokens."""

    def __init__(self, spec: NumericSpec) -> None:
        super().__init__()
        self.spec = spec
        d = spec.d
        self.asset_emb = nn.Embedding(spec.n_assets, d)
        self.asset_feat_emb = nn.Embedding(spec.n_asset_features, d)
        self.market_feat_emb = nn.Embedding(spec.n_market_features, d)
        self.market_entity_emb = nn.Parameter(torch.zeros(d))
        self.val_proj = nn.Linear(1, d)
        self.nan_emb = nn.Parameter(torch.zeros(d))
        self.token_proj = nn.Linear(3 * d, d)
        # Hybrid summary token: projects an unmentioned asset's full feature vector + nan mask -> d.
        self.summary_proj = nn.Linear(2 * spec.n_asset_features, d)

    def _encode_scalar_values(self, values: Tensor) -> Tensor:
        """Encode scalar values ``(...,)`` into ``(..., d)`` with explicit NaN indicator."""
        is_nan = torch.isnan(values)
        clean = torch.where(is_nan, torch.zeros_like(values), values)
        v_emb = self.val_proj(clean.unsqueeze(-1))
        return torch.where(is_nan.unsqueeze(-1), self.nan_emb, v_emb)

    def _embed_market(self, market_values: Tensor) -> Tensor:
        """Encode ``(B, F_m)`` market values into ``(B, F_m, d)``."""
        b, fm = market_values.shape
        v_emb = self._encode_scalar_values(market_values)
        f_idx = torch.arange(fm, device=market_values.device)
        f_emb = self.market_feat_emb(f_idx).unsqueeze(0).expand(b, fm, -1)
        e_emb = self.market_entity_emb.view(1, 1, -1).expand(b, fm, -1)
        return self.token_proj(torch.cat((v_emb, f_emb, e_emb), dim=-1))

    def _embed_asset_full(self, asset_values: Tensor) -> Tensor:
        """Encode ``(B, A, F_a)`` into ``(B, A, F_a, d)`` per-feature tokens."""
        b, a, fa = asset_values.shape
        dev = asset_values.device
        v_emb = self._encode_scalar_values(asset_values)
        a_emb = self.asset_emb(torch.arange(a, device=dev)).view(1, a, 1, -1).expand(b, a, fa, -1)
        f_idx = torch.arange(fa, device=dev)
        f_emb = self.asset_feat_emb(f_idx).view(1, 1, fa, -1).expand(b, a, fa, -1)
        return self.token_proj(torch.cat((v_emb, f_emb, a_emb), dim=-1))

    def _embed_asset_mentioned(
        self, asset_values: Tensor, ment_b: Tensor, ment_a: Tensor
    ) -> Tensor:
        """Encode only mentioned ``(b, a)`` pairs into ``(N_ment, F_a, d)`` per-feature tokens."""
        n_ment = ment_b.shape[0]
        fa = asset_values.shape[2]
        dev = asset_values.device
        vals = asset_values[ment_b, ment_a]  # (N_ment, F_a)
        v_emb = self._encode_scalar_values(vals)  # (N_ment, F_a, d)
        a_emb = self.asset_emb(ment_a).unsqueeze(1).expand(n_ment, fa, -1)
        f_idx = torch.arange(fa, device=dev)
        f_emb = self.asset_feat_emb(f_idx).unsqueeze(0).expand(n_ment, fa, -1)
        return self.token_proj(torch.cat((v_emb, f_emb, a_emb), dim=-1))

    def _embed_asset_summary(self, asset_values: Tensor) -> Tensor:
        """Encode ``(B, A, F_a)`` into ``(B, A, d)`` summary tokens (one per asset)."""
        b, a, _ = asset_values.shape
        is_nan = torch.isnan(asset_values)
        clean = torch.where(is_nan, torch.zeros_like(asset_values), asset_values)
        feat_in = torch.cat((clean, (~is_nan).to(dtype=clean.dtype)), dim=-1)
        a_idx = torch.arange(a, device=asset_values.device)
        a_emb = self.asset_emb(a_idx).unsqueeze(0).expand(b, a, -1)
        return self.summary_proj(feat_in) + a_emb

    def forward(
        self,
        asset_values: Tensor,
        market_values: Tensor,
        mentioned_mask: Tensor | None = None,
        *,
        context: ContextMode | None = None,
    ) -> NumericBatch:
        b, a, fa = asset_values.shape
        fm = market_values.shape[1]
        if a != self.spec.n_assets or fa != self.spec.n_asset_features:
            exp_a, exp_f = self.spec.n_assets, self.spec.n_asset_features
            raise ValueError(f"asset_values shape {(b, a, fa)} != expected (*, {exp_a}, {exp_f})")
        if fm != self.spec.n_market_features:
            raise ValueError(
                f"market_values shape {(b, fm)} != expected (*, {self.spec.n_market_features})"
            )

        mode = self.spec.context if context is None else context
        dev = asset_values.device

        if mode == "full":
            a_tok = self._embed_asset_full(asset_values).reshape(b, a * fa, self.spec.d)
            m_tok = self._embed_market(market_values)
            tokens = torch.cat((a_tok, m_tok), dim=1)
            valid = torch.ones(b, tokens.shape[1], dtype=torch.bool, device=dev)
            ment = (
                torch.ones(b, a, dtype=torch.bool, device=dev)
                if mentioned_mask is None
                else mentioned_mask.to(device=dev, dtype=torch.bool)
            )
            return NumericBatch(
                tokens=tokens,
                valid_mask=valid,
                context="full",
                n_assets=a,
                n_asset_features=fa,
                n_market_features=fm,
                mentioned_mask=ment,
            )

        # Hybrid mode: mentioned assets get F_a tokens; unmentioned assets get 1 summary token.
        if mentioned_mask is None:
            ment = torch.zeros(b, a, dtype=torch.bool, device=dev)
        else:
            ment = mentioned_mask.to(device=dev, dtype=torch.bool)

        m_tok = self._embed_market(market_values)
        summary_tok = self._embed_asset_summary(asset_values)  # (B, A, d)

        per_asset_len = torch.where(ment, fa, 1)  # (B, A)
        slot_starts = per_asset_len.cumsum(dim=1) - per_asset_len  # (B, A)
        market_starts = per_asset_len.sum(dim=1)  # (B,)
        lengths = market_starts + fm
        max_len = int(lengths.max().item())

        tokens = asset_values.new_zeros((b, max_len, self.spec.d), dtype=m_tok.dtype)
        valid = torch.arange(max_len, device=dev).unsqueeze(0) < lengths.unsqueeze(1)

        unment_b, unment_a = (~ment).nonzero(as_tuple=True)
        if unment_b.numel() > 0:
            tokens[unment_b, slot_starts[unment_b, unment_a]] = summary_tok[
                unment_b, unment_a
            ].to(tokens.dtype)

        ment_b, ment_a = ment.nonzero(as_tuple=True)
        if ment_b.numel() > 0:
            ment_tok = self._embed_asset_mentioned(asset_values, ment_b, ment_a).to(tokens.dtype)
            f_offsets = torch.arange(fa, device=dev).unsqueeze(0)
            pos_m = slot_starts[ment_b, ment_a].unsqueeze(1) + f_offsets
            tokens[ment_b.unsqueeze(1), pos_m] = ment_tok

        b_idx = torch.arange(b, device=dev).unsqueeze(1)
        m_offsets = torch.arange(fm, device=dev).unsqueeze(0)
        tokens[b_idx, market_starts.unsqueeze(1) + m_offsets] = m_tok

        return NumericBatch(
            tokens=tokens,
            valid_mask=valid,
            context="hybrid",
            n_assets=a,
            n_asset_features=fa,
            n_market_features=fm,
            mentioned_mask=ment,
            asset_slot_starts=slot_starts,
            market_starts=market_starts,
        )
