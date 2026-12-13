"""Phase 9b news-aware Transformer vote model (doc 09 §4.1, D-083).

Takes a variable-length token sequence per ``(day, market)``:
``[<cls>, numeric_series_tokens..., digest_word_tokens..., market_flag_token]``
- Numeric tokens: 64-day ``(raw, adjusted)`` series for every market feature plus the
  cross-sectional mean of every asset feature, projected via a shared 1D conv + adaptive pool,
  enriched with learnable feature-ID and type embeddings.
- Word tokens: **ALL** closed-vocab keyword tokens emitted by that day's ``article_digest`` rows
  (no artificial top-K truncation), enriched with event-type, quantized sentiment, mentioned-ticker,
  and type embeddings.
- Transformer encoder: ``cfg.layers`` pre-LayerNorm blocks with SDPA multi-head self-attention
  respecting padding masks, 4d GELU/ReLU FFN (Kaiming normal init, zero bias), PyTorch default
  attention init, and optional Attention Residuals (``cfg.attn_residuals``, EXP-012).
- Readout: ``<cls>`` -> ``LayerNorm`` -> ``Linear(d, 3)`` (3-class market_cash logits).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from qt.common.config import VoteTransformerCfg
from qt.models.votes.data import VotePanel

MARKET_TO_ID = {"equity": 0, "crypto": 1}


@dataclass(frozen=True)
class DigestWordTokens:
    """All ``article_digest`` word tokens emitted on a single day (no top-K truncation)."""

    keyword_ids: np.ndarray  # (L_t,) int64, 0 = pad, 1..vocab_size-1 = keyword IDs
    event_ids: np.ndarray  # (L_t,) int64
    sentiment_ids: np.ndarray  # (L_t,) int64
    ticker_flags: np.ndarray  # (L_t,) float32 in {0.0, 1.0}

    def __post_init__(self) -> None:
        kw = np.asarray(self.keyword_ids, dtype=np.int64)
        ev = np.asarray(self.event_ids, dtype=np.int64)
        se = np.asarray(self.sentiment_ids, dtype=np.int64)
        tf = np.asarray(self.ticker_flags, dtype=np.float32)
        if not (kw.ndim == ev.ndim == se.ndim == tf.ndim == 1):
            raise ValueError("DigestWordTokens fields must all be 1D arrays")
        if not (len(kw) == len(ev) == len(se) == len(tf)):
            raise ValueError(
                "DigestWordTokens fields must share the same length: "
                f"got ({len(kw)}, {len(ev)}, {len(se)}, {len(tf)})"
            )
        object.__setattr__(self, "keyword_ids", kw)
        object.__setattr__(self, "event_ids", ev)
        object.__setattr__(self, "sentiment_ids", se)
        object.__setattr__(self, "ticker_flags", tf)

    def __len__(self) -> int:
        return int(len(self.keyword_ids))

    @classmethod
    def empty(cls) -> DigestWordTokens:
        return cls(
            keyword_ids=np.zeros(0, dtype=np.int64),
            event_ids=np.zeros(0, dtype=np.int64),
            sentiment_ids=np.zeros(0, dtype=np.int64),
            ticker_flags=np.zeros(0, dtype=np.float32),
        )


_EMPTY_DIGEST = DigestWordTokens.empty()


def _nanmean_assets(arr: np.ndarray) -> np.ndarray:
    """Cross-sectional mean over assets: ``(W, A, Fa)`` -> ``(Fa, W)``, NaN where all-NaN."""
    valid = np.isfinite(arr)
    cnt = valid.sum(axis=1)  # (W, Fa)
    total = np.where(valid, arr, 0.0).sum(axis=1)  # (W, Fa)
    out = np.full(cnt.shape, np.nan, dtype=np.float32)
    has = cnt > 0
    out[has] = (total[has] / cnt[has]).astype(np.float32)
    return out.T  # (Fa, W)


def precompute_daily_asset_means(
    panel: VotePanel,
    *,
    chunk_days: int = 256,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Precompute daily ``(T, Fa)`` cross-sectional means once to avoid per-batch full-panel I/O.

    Computes separate equity-only and crypto-only means when ``panel`` distinguishes asset classes
    (sharing the arrays when both masks are identical). Strictly per-day (zero lookahead).
    """
    n_t = panel.n_days
    n_fa = panel.n_asset_features
    if panel.n_assets == 0 or n_fa == 0:
        empty = np.empty((n_t, n_fa), dtype=np.float32)
        return {"equity": (empty, empty), "crypto": (empty, empty)}

    eq_mask = panel.market_asset_mask("equity")
    cr_mask = panel.market_asset_mask("crypto")

    def _compute(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw_m = np.full((n_t, n_fa), np.nan, dtype=np.float32)
        adj_m = np.full((n_t, n_fa), np.nan, dtype=np.float32)
        for s0 in range(0, n_t, chunk_days):
            s1 = min(n_t, s0 + chunk_days)
            r_blk = np.asarray(panel.raw_asset[s0:s1], dtype=np.float32)[:, mask, :]
            a_blk = np.asarray(panel.adj_asset[s0:s1], dtype=np.float32)[:, mask, :]
            raw_m[s0:s1] = _nanmean_assets(r_blk).T
            adj_m[s0:s1] = _nanmean_assets(a_blk).T
        return raw_m, adj_m

    eq_pair = _compute(eq_mask)
    if np.array_equal(eq_mask, cr_mask):
        return {"equity": eq_pair, "crypto": eq_pair}
    return {"equity": eq_pair, "crypto": _compute(cr_mask)}


class TransformerVoteDataset:
    """Streaming dataset for ``VoteTransformer`` conforming to ``StreamingDataset``.

    Slices compact numeric series ``(N_num, 2, W)`` on the fly from the memmapped ``VotePanel``
    (all market features plus cross-sectional means of all asset features, keeping NaNs intact for
    ``StreamingScaler``) and pads each micro-batch's variable-length ``DigestWordTokens`` to the
    batch maximum ``L_max`` without any top-K truncation.
    """

    def __init__(
        self,
        panel: VotePanel,
        day_digests: Sequence[DigestWordTokens] | dict[int, DigestWordTokens],
        day_indices: Sequence[int] | np.ndarray,
        markets: Sequence[str],
        window_days: int = 64,
        *,
        precomputed_asset_means: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
        equity_day_digests: Sequence[DigestWordTokens] | dict[int, DigestWordTokens] | None = None,
        max_digest_tokens: int | None = None,
        digest_len_bucket: int = 1,
    ) -> None:
        if window_days < 1:
            raise ValueError(f"window_days must be >= 1, got {window_days}")
        n_num = panel.n_market_features + panel.n_asset_features
        if n_num < 1:
            raise ValueError("VotePanel must have at least one market or asset feature")
        day_arr = np.asarray(day_indices, dtype=np.int64)
        if day_arr.ndim != 1:
            raise ValueError("day_indices must be 1D")
        if len(day_arr) > 0 and (int(day_arr.min()) < 0 or int(day_arr.max()) >= panel.n_days):
            raise ValueError(
                f"day_indices must be in [0, {panel.n_days}), "
                f"got range [{int(day_arr.min())}, {int(day_arr.max())}]"
            )
        if len(day_arr) != len(markets):
            raise ValueError(
                f"day_indices ({len(day_arr)}) and markets ({len(markets)}) length mismatch"
            )
        mkt_ids = np.empty(len(markets), dtype=np.int64)
        for i, m in enumerate(markets):
            if m not in MARKET_TO_ID:
                raise ValueError(f"unknown market {m!r}; expected one of {tuple(MARKET_TO_ID)}")
            mkt_ids[i] = MARKET_TO_ID[m]

        self.panel = panel
        self.day_digests = day_digests
        self.equity_day_digests = equity_day_digests
        self.max_digest_tokens = (
            int(max_digest_tokens) if max_digest_tokens is not None else None
        )
        self.digest_len_bucket = max(1, int(digest_len_bucket))
        self.day_indices = day_arr
        self.market_ids = mkt_ids
        self.window_days = int(window_days)
        self._eq_sessions = panel.equity_session_indices()
        if panel.n_asset_features > 0:
            self._asset_means: dict[str, tuple[np.ndarray, np.ndarray]] | None = (
                precomputed_asset_means
                if precomputed_asset_means is not None
                else precompute_daily_asset_means(panel)
            )
        else:
            self._asset_means = None

    @property
    def n_num_features(self) -> int:
        return self.panel.n_market_features + self.panel.n_asset_features

    def __len__(self) -> int:
        return int(len(self.day_indices))

    def _digest_for_day(self, day_idx: int, market_id: int = 0) -> DigestWordTokens:
        src = (
            self.equity_day_digests
            if (market_id == 0 and self.equity_day_digests is not None)
            else self.day_digests
        )
        if isinstance(src, dict):
            return src.get(day_idx, _EMPTY_DIGEST)
        if 0 <= day_idx < len(src):
            return src[day_idx]
        return _EMPTY_DIGEST

    def _numeric_for_day(self, day_idx: int, market_id: int = 0) -> np.ndarray:
        """Build ``(N_num, 2, W)`` float32 ``(raw, adjusted)`` series from compact cache."""
        w = self.window_days
        p = self.panel
        mkt = "crypto" if market_id == 1 else "equity"
        use_eq = mkt == "equity" and len(self._eq_sessions) < p.n_days

        def _sl(arr: np.ndarray) -> np.ndarray:
            if use_eq:
                return p.slice_window_sessions(arr, day_idx, w, self._eq_sessions)
            return p.slice_window(arr, day_idx, w)

        parts: list[np.ndarray] = []
        if p.n_market_features > 0:
            raw_m = _sl(p.raw_market).T  # (Fm, W)
            adj_m = _sl(p.adj_market).T  # (Fm, W)
            parts.append(np.stack((raw_m, adj_m), axis=1))  # (Fm, 2, W)
        if p.n_asset_features > 0 and self._asset_means is not None:
            raw_mean, adj_mean = self._asset_means[mkt]
            raw_a = _sl(raw_mean).T  # (Fa, W)
            adj_a = _sl(adj_mean).T  # (Fa, W)
            parts.append(np.stack((raw_a, adj_a), axis=1))  # (Fa, 2, W)
        return np.concatenate(parts, axis=0).astype(np.float32, copy=False)

    def get_batch(self, indices: np.ndarray) -> dict[str, torch.Tensor]:
        idx = np.asarray(indices, dtype=np.int64)
        b = len(idx)
        w = self.window_days
        n_num = self.n_num_features

        x_arr = np.empty((b, n_num, 2, w), dtype=np.float32)
        digests: list[DigestWordTokens] = []
        for i, row_idx in enumerate(idx):
            di = int(self.day_indices[row_idx])
            mi = int(self.market_ids[row_idx])
            x_arr[i] = self._numeric_for_day(di, mi)
            digests.append(self._digest_for_day(di, mi))

        cap = self.max_digest_tokens
        lengths = [min(len(d), cap) if cap is not None else len(d) for d in digests]
        raw_l_max = max(lengths, default=0)
        if raw_l_max > 0 and self.digest_len_bucket > 1:
            bucket = self.digest_len_bucket
            l_max = ((raw_l_max + bucket - 1) // bucket) * bucket
            if cap is not None:
                l_max = min(l_max, cap)
        else:
            l_max = raw_l_max

        keyword_ids = np.zeros((b, l_max), dtype=np.int64)
        event_ids = np.zeros((b, l_max), dtype=np.int64)
        sentiment_ids = np.zeros((b, l_max), dtype=np.int64)
        ticker_flags = np.zeros((b, l_max), dtype=np.float32)
        word_mask = np.zeros((b, l_max), dtype=bool)

        for i, (d, n) in enumerate(zip(digests, lengths, strict=True)):
            if n > 0:
                keyword_ids[i, :n] = d.keyword_ids[:n]
                event_ids[i, :n] = d.event_ids[:n]
                sentiment_ids[i, :n] = d.sentiment_ids[:n]
                ticker_flags[i, :n] = d.ticker_flags[:n]
                word_mask[i, :n] = True

        market_flag = self.market_ids[idx].copy()
        return {
            "x": torch.from_numpy(x_arr),
            "keyword_ids": torch.from_numpy(keyword_ids),
            "event_ids": torch.from_numpy(event_ids),
            "sentiment_ids": torch.from_numpy(sentiment_ids),
            "ticker_flags": torch.from_numpy(ticker_flags),
            "word_mask": torch.from_numpy(word_mask),
            "market_flag": torch.from_numpy(market_flag),
        }


def _kaiming_linear(n_in: int, n_out: int) -> nn.Linear:
    lin = nn.Linear(n_in, n_out)
    nn.init.kaiming_normal_(lin.weight, mode="fan_in", nonlinearity="relu")
    nn.init.zeros_(lin.bias)
    return lin


class _FFN(nn.Module):
    def __init__(self, d: int, activation: str, dropout: float) -> None:
        super().__init__()
        self.activation = activation
        self.w1 = _kaiming_linear(d, 4 * d)
        self.w2 = _kaiming_linear(4 * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        act = F.gelu if self.activation == "gelu" else F.relu
        return self.drop(self.w2(self.drop(act(self.w1(x)))))


class _AttnResidualGate(nn.Module):
    """Block Attention Residual gate (EXP-012): softmax attention over prior layer states."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.query = nn.Parameter(torch.zeros(d))

    def forward(self, states: list[Tensor]) -> Tensor:
        stacked = torch.stack(states, dim=0)  # (N, B, S, d)
        keys = self.norm(stacked)
        logits = torch.einsum("nbsd,d->nbs", keys, self.query)
        weights = torch.softmax(logits, dim=0).unsqueeze(-1)
        return (weights * stacked).sum(dim=0)


class _EncoderBlock(nn.Module):
    def __init__(self, d: int, heads: int, activation: str, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = d // heads
        self.dropout = dropout
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        # Keep PyTorch default init on QKV and output attention projections.
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.resid_drop = nn.Dropout(dropout)
        self.ffn = _FFN(d, activation, dropout)

    def attn_sublayer(self, x: Tensor, attn_mask: Tensor) -> Tensor:
        b, s, d = x.shape
        q, k, v = (
            self.qkv(self.ln1(x))
            .view(b, s, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        drop_p = self.dropout if self.training else 0.0
        a = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=drop_p,
            is_causal=False,
        )
        out = self.proj(a.transpose(1, 2).reshape(b, s, d))
        return self.resid_drop(out)

    def ffn_sublayer(self, x: Tensor) -> Tensor:
        return self.ffn(self.ln2(x))

    def forward(self, x: Tensor, attn_mask: Tensor) -> Tensor:
        x = x + self.attn_sublayer(x, attn_mask)
        x = x + self.ffn_sublayer(x)
        return x


class VoteTransformer(nn.Module):
    """News-aware market-level Transformer vote model (Phase 9b, doc 09 §4.1)."""

    def __init__(
        self,
        n_num_features: int,
        vocab_size: int,
        n_events: int,
        n_sentiment_bins: int,
        cfg: VoteTransformerCfg,
        dropout: float = 0.1,
        separate_market_heads: bool | None = None,
    ) -> None:
        super().__init__()
        if n_num_features < 1:
            raise ValueError(f"n_num_features must be >= 1, got {n_num_features}")
        if vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
        if n_events < 1:
            raise ValueError(f"n_events must be >= 1, got {n_events}")
        if n_sentiment_bins < 1:
            raise ValueError(f"n_sentiment_bins must be >= 1, got {n_sentiment_bins}")

        self.n_num_features = n_num_features
        self.vocab_size = vocab_size
        self.n_events = n_events
        self.n_sentiment_bins = n_sentiment_bins
        self.cfg = cfg
        d = cfg.d

        # Numeric series branch: Conv1d(2 -> d) + activation + AdaptiveAvgPool1d(1)
        self.num_conv = nn.Conv1d(
            2,
            d,
            kernel_size=cfg.conv_kernel,
            padding=cfg.conv_kernel // 2,
        )
        self.num_pool = nn.AdaptiveAvgPool1d(1)
        self.feat_id_emb = nn.Embedding(n_num_features, d)

        # Word token branch (no top-K cap; handles variable length including 0)
        self.keyword_emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.event_emb = nn.Embedding(n_events, d)
        self.sentiment_emb = nn.Embedding(n_sentiment_bins, d)
        self.ticker_proj = nn.Linear(1, d)

        # Shared token-type embedding: 0 = numeric, 1 = keyword, 2 = market
        self.type_emb = nn.Embedding(3, d)
        self.cls_token = nn.Parameter(torch.empty(1, 1, d))
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)
        self.market_emb = nn.Embedding(2, d)
        self.emb_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            _EncoderBlock(d, cfg.heads, cfg.activation, dropout) for _ in range(cfg.layers)
        )
        if cfg.attn_residuals:
            self.attn_res_gates: nn.ModuleList | None = nn.ModuleList(
                _AttnResidualGate(d) for _ in range(2 * cfg.layers)
            )
        else:
            self.attn_res_gates = None

        self.ln_f = nn.LayerNorm(d)
        if separate_market_heads is None:
            self.separate_market_heads = bool(getattr(cfg, "separate_market_heads", False))
        else:
            self.separate_market_heads = bool(separate_market_heads)

        if self.separate_market_heads:
            self.head: nn.Linear | None = None
            self.equity_head: nn.Linear | None = nn.Linear(d, 3)
            self.crypto_head: nn.Linear | None = nn.Linear(d, 3)
        else:
            self.head = nn.Linear(d, 3)
            self.equity_head = None
            self.crypto_head = None

    def _encode_numeric(self, x: Tensor) -> Tensor:
        # x: (B, N_num, 2, W) -> (B, N_num, d)
        b, n_num, c, w = x.shape
        h = self.num_conv(x.reshape(b * n_num, c, w))
        h = F.gelu(h) if self.cfg.activation == "gelu" else F.relu(h)
        h = self.num_pool(h).squeeze(-1).view(b, n_num, self.cfg.d)
        feat_ids = torch.arange(n_num, device=x.device)
        return h + self.feat_id_emb(feat_ids).unsqueeze(0) + self.type_emb.weight[0]

    def _encode_words(
        self,
        keyword_ids: Tensor,
        event_ids: Tensor,
        sentiment_ids: Tensor,
        ticker_flags: Tensor,
        word_mask: Tensor,
    ) -> Tensor:
        # (B, L_max) -> (B, L_max, d)
        h = (
            self.keyword_emb(keyword_ids)
            + self.event_emb(event_ids)
            + self.sentiment_emb(sentiment_ids)
            + self.ticker_proj(ticker_flags.unsqueeze(-1).to(dtype=self.ticker_proj.weight.dtype))
            + self.type_emb.weight[1]
        )
        return h * word_mask.unsqueeze(-1).to(dtype=h.dtype)

    def forward(
        self,
        x: Tensor,
        keyword_ids: Tensor,
        event_ids: Tensor,
        sentiment_ids: Tensor,
        ticker_flags: Tensor,
        word_mask: Tensor,
        market_flag: Tensor,
    ) -> Tensor:
        b = x.shape[0]
        device = x.device

        num_tok = self._encode_numeric(x)
        cls_tok = self.cls_token.expand(b, 1, -1).to(dtype=num_tok.dtype)
        mkt_tok = (self.market_emb(market_flag) + self.type_emb.weight[2]).unsqueeze(1)
        mkt_tok = mkt_tok.to(dtype=num_tok.dtype)

        l_max = keyword_ids.shape[1]
        if l_max > 0:
            word_tok = self._encode_words(
                keyword_ids, event_ids, sentiment_ids, ticker_flags, word_mask
            ).to(dtype=num_tok.dtype)
            seq = torch.cat([cls_tok, num_tok, word_tok, mkt_tok], dim=1)
        else:
            seq = torch.cat([cls_tok, num_tok, mkt_tok], dim=1)

        seq = self.emb_drop(seq)

        # Build (B, 1, 1, S) boolean attention mask: True = valid key, False = pad.
        ones_cls = torch.ones((b, 1), dtype=torch.bool, device=device)
        ones_num = torch.ones((b, num_tok.shape[1]), dtype=torch.bool, device=device)
        ones_mkt = torch.ones((b, 1), dtype=torch.bool, device=device)
        if l_max > 0:
            valid_keys = torch.cat([ones_cls, ones_num, word_mask.bool(), ones_mkt], dim=1)
        else:
            valid_keys = torch.cat([ones_cls, ones_num, ones_mkt], dim=1)
        attn_mask = valid_keys.view(b, 1, 1, -1)

        if self.attn_res_gates is None:
            h = seq
            for blk in self.blocks:
                h = blk(h, attn_mask)
        else:
            states: list[Tensor] = [seq]
            for i, blk in enumerate(self.blocks):
                h_in = self.attn_res_gates[2 * i](states)
                delta_a = blk.attn_sublayer(h_in, attn_mask)
                states.append(delta_a)

                h_ff = self.attn_res_gates[2 * i + 1](states)
                delta_f = blk.ffn_sublayer(h_ff)
                states.append(delta_f)
            h = torch.stack(states, dim=0).sum(dim=0)

        cls_out = self.ln_f(h[:, 0])
        if self.separate_market_heads:
            assert self.equity_head is not None and self.crypto_head is not None
            eq_logits = self.equity_head(cls_out)
            cr_logits = self.crypto_head(cls_out)
            is_crypto = (market_flag == MARKET_TO_ID["crypto"]).unsqueeze(-1)
            return torch.where(is_crypto, cr_logits, eq_logits)
        assert self.head is not None
        return self.head(cls_out)
