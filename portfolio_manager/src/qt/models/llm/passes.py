"""Two-pass NewsLLM combining the shared trunk, numeric embedder, and task heads (doc 08 §6.2).

- ``pretrain_forward``: text-only next-token LM forward.
- ``language_pass``: text-only pass (numbers masked / absent) → 4 language heads + pooled prefix.
- ``price_pass``: ``[pooled_prefix, text_tokens, numeric_tokens]`` → Δ head.
- ``forward``: runs ``numeric`` → ``language_pass`` → ``price_pass``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from qt.common.config import LlmCfg
from qt.models.llm.heads import DeltaHead, DeltaOutputs, HeadsSpec, LanguageHeads, LanguageOutputs
from qt.models.llm.numeric import ContextMode, NumericBatch, NumericEmbedder, NumericSpec
from qt.models.llm.trunk import DecoderTrunk, TrunkSpec
from qt.models.train.comm import PinnedStagingPool, transfer_tensor

CRYPTO_SOURCES: frozenset[str] = frozenset({"crypto_archive", "cointelegraph", "decrypt"})
EXPERT_STOCK = 0
EXPERT_CRYPTO = 1


def route_article_domain(
    source: str,
    tickers: Sequence[str] | None,
    crypto_tickers: frozenset[str] | set[str] = frozenset(),
) -> int:
    """Deterministic domain router: ``1`` (Crypto expert) vs ``0`` (Stock/EDGAR/Macro expert)."""
    src = str(source or "").strip().lower()
    if src in CRYPTO_SOURCES or "crypto" in src or "coindesk" in src:
        return EXPERT_CRYPTO
    if tickers and crypto_tickers:
        norm = [str(t).strip().upper() for t in tickers if t]
        if norm and all(
            (t in crypto_tickers or t.removesuffix("/USD") in crypto_tickers) for t in norm
        ):
            return EXPERT_CRYPTO
    return EXPERT_STOCK


@dataclass(frozen=True)
class DigestLlmSpec:
    """1-pass text-only LLM spec (no NumericEmbedder or DeltaHead; Stage B2)."""

    trunk: TrunkSpec
    heads: HeadsSpec

    @classmethod
    def from_cfg(
        cls,
        cfg: LlmCfg,
        *,
        vocab_size: int,
        n_assets: int,
        n_keywords: int,
        dropout: float = 0.0,
        checkpointing: bool = False,
    ) -> DigestLlmSpec:
        trunk = TrunkSpec.from_cfg(cfg, vocab_size, dropout=dropout, checkpointing=checkpointing)
        heads = HeadsSpec(
            d=cfg.d,
            n_assets=n_assets,
            n_asset_features=1,
            n_keywords=n_keywords,
            sentiment_bins=cfg.sentiment_bins,
            n_events=len(cfg.events),
            delta_clip=cfg.delta_clip,
            huber_delta=cfg.huber_delta,
        )
        return cls(trunk=trunk, heads=heads)


class DigestExpert(nn.Module):
    """Fast 1-pass text-only digest expert: ``DecoderTrunk`` + ``LanguageHeads``."""

    def __init__(self, spec: DigestLlmSpec) -> None:
        super().__init__()
        self.spec = spec
        self.trunk = DecoderTrunk(spec.trunk)
        self.lang_heads = LanguageHeads(spec.heads)

    def language_pass(
        self,
        text_ids: Tensor,
        *,
        text_mask: Tensor | None = None,
        checkpointing: bool | None = None,
    ) -> LanguageOutputs:
        text_emb = self.trunk.embed_tokens(text_ids)
        # Right-padded text sequences: causal attention prevents real tokens from attending
        # to trailing pad tokens, and LanguageHeads masks padded positions via text_mask.
        # Passing valid_mask=None enables FlashAttention (is_causal=True) with zero CUDA sync.
        h = self.trunk.forward_embeds(
            text_emb, valid_mask=None, checkpointing=checkpointing
        )
        return self.lang_heads(h, text_mask=text_mask)

    def forward(
        self,
        text_ids: Tensor,
        *,
        text_mask: Tensor | None = None,
        checkpointing: bool | None = None,
    ) -> LanguageOutputs:
        return self.language_pass(text_ids, text_mask=text_mask, checkpointing=checkpointing)


class MoENewsLLM(nn.Module):
    """2-Expert Article-Level MoE under the single ``llm`` slot (Stage B2).

    - Expert 0 (Stock / EDGAR / Macro): placed on ``devices[0]`` (e.g. ``cuda:0``, RTX 5070).
    - Expert 1 (Crypto): placed on ``devices[1]`` (e.g. ``cuda:1``, RTX 5060).
    Deterministic routing via ``route_ids`` performs at most 1 pinned host-RAM hop per batch.
    """

    def __init__(
        self,
        spec: DigestLlmSpec,
        devices: Sequence[str] = ("cpu", "cpu"),
        *,
        staging_pool: PinnedStagingPool | None = None,
    ) -> None:
        super().__init__()
        self.spec = spec
        dev_list = list(devices) if devices else ["cpu"]
        self.stock_device = torch.device(dev_list[0])
        self.crypto_device = torch.device(dev_list[1] if len(dev_list) > 1 else dev_list[0])
        self.home = self.stock_device
        self.staging_pool = staging_pool
        self.stock_expert = DigestExpert(spec).to(self.stock_device)
        self.crypto_expert = DigestExpert(spec).to(self.crypto_device)

    @property
    def experts(self) -> tuple[DigestExpert, DigestExpert]:
        return (self.stock_expert, self.crypto_expert)

    def language_pass(
        self,
        text_ids: Tensor,
        *,
        text_mask: Tensor | None = None,
        route_ids: Tensor | None = None,
        checkpointing: bool | None = None,
    ) -> LanguageOutputs:
        """Route each article in the batch to Expert 0 (stock) or Expert 1 (crypto)."""
        b = text_ids.shape[0]
        if route_ids is None:
            ids_0 = transfer_tensor(text_ids, self.stock_device, pool=self.staging_pool)
            m_0 = (
                transfer_tensor(text_mask, self.stock_device, pool=self.staging_pool)
                if text_mask is not None
                else None
            )
            return self.stock_expert.language_pass(
                ids_0, text_mask=m_0, checkpointing=checkpointing
            )

        route_cpu = (
            route_ids.detach() if route_ids.device.type == "cpu" else route_ids.detach().to("cpu")
        )
        if bool((route_cpu == EXPERT_STOCK).all().item()):
            ids_0 = transfer_tensor(text_ids, self.stock_device, pool=self.staging_pool)
            m_0 = (
                transfer_tensor(text_mask, self.stock_device, pool=self.staging_pool)
                if text_mask is not None
                else None
            )
            return self.stock_expert.language_pass(
                ids_0, text_mask=m_0, checkpointing=checkpointing
            )
        if bool((route_cpu == EXPERT_CRYPTO).all().item()):
            ids_1 = transfer_tensor(text_ids, self.crypto_device, pool=self.staging_pool)
            m_1 = (
                transfer_tensor(text_mask, self.crypto_device, pool=self.staging_pool)
                if text_mask is not None
                else None
            )
            out_1 = self.crypto_expert.language_pass(
                ids_1, text_mask=m_1, checkpointing=checkpointing
            )
            return LanguageOutputs(
                tickers=transfer_tensor(out_1.tickers, self.home, pool=self.staging_pool),
                keywords=transfer_tensor(out_1.keywords, self.home, pool=self.staging_pool),
                sentiment=transfer_tensor(out_1.sentiment, self.home, pool=self.staging_pool),
                event=transfer_tensor(out_1.event, self.home, pool=self.staging_pool),
                pooled=transfer_tensor(out_1.pooled, self.home, pool=self.staging_pool),
            )

        # Mixed batch: split by domain, execute on each expert's device, merge on self.home.
        tickers_out: Tensor | None = None
        keywords_out: Tensor | None = None
        sentiment_out: Tensor | None = None
        event_out: Tensor | None = None
        pooled_out: Tensor | None = None

        for domain_id, expert, dev in (
            (EXPERT_STOCK, self.stock_expert, self.stock_device),
            (EXPERT_CRYPTO, self.crypto_expert, self.crypto_device),
        ):
            idx = (route_cpu == domain_id).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            idx_src = idx.to(text_ids.device)
            ids_d = transfer_tensor(text_ids.index_select(0, idx_src), dev, pool=self.staging_pool)
            m_d = (
                transfer_tensor(
                    text_mask.index_select(0, idx.to(text_mask.device)),
                    dev,
                    pool=self.staging_pool,
                )
                if text_mask is not None
                else None
            )
            sub = expert.language_pass(ids_d, text_mask=m_d, checkpointing=checkpointing)
            t_h = transfer_tensor(sub.tickers, self.home, pool=self.staging_pool)
            k_h = transfer_tensor(sub.keywords, self.home, pool=self.staging_pool)
            s_h = transfer_tensor(sub.sentiment, self.home, pool=self.staging_pool)
            e_h = transfer_tensor(sub.event, self.home, pool=self.staging_pool)
            p_h = transfer_tensor(sub.pooled, self.home, pool=self.staging_pool)

            if tickers_out is None:
                tickers_out = torch.zeros((b, t_h.shape[1]), dtype=t_h.dtype, device=self.home)
                keywords_out = torch.zeros((b, k_h.shape[1]), dtype=k_h.dtype, device=self.home)
                sentiment_out = torch.zeros((b, s_h.shape[1]), dtype=s_h.dtype, device=self.home)
                event_out = torch.zeros((b, e_h.shape[1]), dtype=e_h.dtype, device=self.home)
                pooled_out = torch.zeros((b, p_h.shape[1]), dtype=p_h.dtype, device=self.home)
            idx_h = idx.to(self.home)
            tickers_out = tickers_out.index_copy(0, idx_h, t_h)
            keywords_out = keywords_out.index_copy(0, idx_h, k_h)
            sentiment_out = sentiment_out.index_copy(0, idx_h, s_h)
            event_out = event_out.index_copy(0, idx_h, e_h)
            pooled_out = pooled_out.index_copy(0, idx_h, p_h)

        assert (
            tickers_out is not None
            and keywords_out is not None
            and sentiment_out is not None
            and event_out is not None
            and pooled_out is not None
        )
        return LanguageOutputs(
            tickers=tickers_out,
            keywords=keywords_out,
            sentiment=sentiment_out,
            event=event_out,
            pooled=pooled_out,
        )

    def save_experts(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        sd0 = {k: v.detach().cpu().clone() for k, v in self.stock_expert.state_dict().items()}
        sd1 = {k: v.detach().cpu().clone() for k, v in self.crypto_expert.state_dict().items()}
        torch.save(sd0, out_dir / "stock_expert.pt")
        torch.save(sd1, out_dir / "crypto_expert.pt")

    @classmethod
    def load_experts(
        cls,
        out_dir: Path,
        spec: DigestLlmSpec,
        devices: Sequence[str] = ("cpu", "cpu"),
        *,
        staging_pool: PinnedStagingPool | None = None,
    ) -> MoENewsLLM:
        moe = cls(spec, devices=devices, staging_pool=staging_pool)
        sd0 = torch.load(out_dir / "stock_expert.pt", map_location="cpu", weights_only=True)
        sd1 = torch.load(out_dir / "crypto_expert.pt", map_location="cpu", weights_only=True)
        moe.stock_expert.load_state_dict(sd0)
        moe.crypto_expert.load_state_dict(sd1)
        moe.stock_expert.to(moe.stock_device)
        moe.crypto_expert.to(moe.crypto_device)
        return moe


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
        # Right-padded text sequences: causal attention prevents real tokens from attending
        # to trailing pad tokens, and LanguageHeads masks padded positions via text_mask.
        # Passing valid_mask=None enables FlashAttention (is_causal=True) with zero CUDA sync.
        h = self.trunk.forward_embeds(
            text_emb, valid_mask=None, checkpointing=checkpointing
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
