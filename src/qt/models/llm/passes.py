"""Two-pass NewsLLM combining the shared trunk, numeric embedder, and task heads (doc 08 §6.2).

- ``pretrain_forward``: text-only next-token LM forward.
- ``language_pass``: text-only pass (numbers masked / absent) → 4 language heads + pooled prefix.
- ``price_pass``: ``[pooled_prefix, text_tokens, numeric_tokens]`` → Δ head.
- ``forward``: runs ``numeric`` → ``language_pass`` → ``price_pass``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from qt.common.config import LlmCfg
from qt.models.llm.heads import DeltaHead, DeltaOutputs, HeadsSpec, LanguageHeads, LanguageOutputs
from qt.models.llm.numeric import ContextMode, NumericBatch, NumericEmbedder, NumericSpec
from qt.models.llm.trunk import DecoderTrunk, TrunkSpec


@dataclass(frozen=True)
class NewsLlmSpec:
    trunk: TrunkSpec
    numeric: NumericSpec
    heads: HeadsSpec

    @classmethod
    def from_cfg(
        cls,
        cfg: LlmCfg,
        *,
        vocab_size: int,
        n_assets: int,
        n_asset_features: int,
        n_market_features: int,
        n_keywords: int,
        dropout: float = 0.0,
        checkpointing: bool = False,
    ) -> NewsLlmSpec:
        trunk = TrunkSpec.from_cfg(cfg, vocab_size, dropout=dropout, checkpointing=checkpointing)
        numeric = NumericSpec(
            n_assets=n_assets,
            n_asset_features=n_asset_features,
            n_market_features=n_market_features,
            d=cfg.d,
            context=cfg.context,
        )
        heads = HeadsSpec(
            d=cfg.d,
            n_assets=n_assets,
            n_asset_features=n_asset_features,
            n_keywords=n_keywords,
            sentiment_bins=cfg.sentiment_bins,
            n_events=len(cfg.events),
            delta_clip=cfg.delta_clip,
            huber_delta=cfg.huber_delta,
        )
        return cls(trunk=trunk, numeric=numeric, heads=heads)


class NewsLLM(nn.Module):
    def __init__(self, spec: NewsLlmSpec) -> None:
        super().__init__()
        self.spec = spec
        self.trunk = DecoderTrunk(spec.trunk)
        self.numeric = NumericEmbedder(spec.numeric)
        self.lang_heads = LanguageHeads(spec.heads)
        self.delta_head = DeltaHead(spec.heads)

    def pretrain_forward(
        self,
        token_ids: Tensor,
        *,
        valid_mask: Tensor | None = None,
        checkpointing: bool | None = None,
    ) -> Tensor:
        return self.trunk.forward_lm(
            token_ids, valid_mask=valid_mask, checkpointing=checkpointing
        )

    def language_pass(
        self,
        text_ids: Tensor,
        *,
        text_mask: Tensor | None = None,
        checkpointing: bool | None = None,
    ) -> LanguageOutputs:
        """Language pass (doc 08 §6.2): numeric tokens are absent/masked so numbers cannot leak."""
        text_emb = self.trunk.embed_tokens(text_ids)
        h = self.trunk.forward_embeds(
            text_emb, valid_mask=text_mask, checkpointing=checkpointing
        )
        return self.lang_heads(h, text_mask=text_mask)

    def price_pass(
        self,
        text_ids: Tensor,
        numeric_batch: NumericBatch,
        lang_out: LanguageOutputs,
        *,
        text_mask: Tensor | None = None,
        checkpointing: bool | None = None,
    ) -> DeltaOutputs:
        """Price pass (doc 08 §6.2): ``[pooled_prefix, text_tokens, numeric_tokens]`` → Δ head."""
        b, t_txt = text_ids.shape
        prefix = lang_out.pooled.unsqueeze(1)  # (B, 1, d)
        text_emb = self.trunk.embed_tokens(text_ids)
        seq = torch.cat((prefix, text_emb, numeric_batch.tokens), dim=1)

        needs_mask = (text_mask is not None) or (not bool(numeric_batch.valid_mask.all().item()))
        if needs_mask:
            dev = text_ids.device
            p_mask = torch.ones((b, 1), dtype=torch.bool, device=dev)
            t_mask = (
                torch.ones((b, t_txt), dtype=torch.bool, device=dev)
                if text_mask is None
                else text_mask.to(device=dev, dtype=torch.bool)
            )
            valid_mask: Tensor | None = torch.cat((p_mask, t_mask, numeric_batch.valid_mask), dim=1)
        else:
            valid_mask = None

        h = self.trunk.forward_embeds(
            seq, valid_mask=valid_mask, checkpointing=checkpointing
        )
        num_hidden = h[:, 1 + t_txt :]
        return self.delta_head(num_hidden, numeric_batch)

    def forward(
        self,
        text_ids: Tensor,
        asset_values: Tensor,
        market_values: Tensor,
        *,
        mentioned_mask: Tensor | None = None,
        text_mask: Tensor | None = None,
        context: ContextMode | None = None,
        checkpointing: bool | None = None,
    ) -> tuple[LanguageOutputs, DeltaOutputs]:
        num_batch = self.numeric(
            asset_values, market_values, mentioned_mask=mentioned_mask, context=context
        )
        lang_out = self.language_pass(
            text_ids, text_mask=text_mask, checkpointing=checkpointing
        )
        delta_out = self.price_pass(
            text_ids, num_batch, lang_out, text_mask=text_mask, checkpointing=checkpointing
        )
        return lang_out, delta_out
