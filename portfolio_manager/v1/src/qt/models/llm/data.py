"""Fine-tuning dataset, weak labels, Δ targets, and PIT walk-forward split (doc 08 §6.3, D-072).

Implements the approved D-072 target definitions:
- **Δ target (b):** ``(feature[t+1] - feature[t]) / train_fold_std``, clipped to ``±delta_clip``.
  Known only after the next session's close (same PIT rule as SVM labels).
- **Sentiment (c):** mentioned asset's next-session excess return ``/ sigma``, clipped to ``±1``,
  binned into ``sentiment_bins`` (21) classes.
- **Event (c):** 8-K item code via ``llm.event_8k_items`` for ``edgar_8k``, or first matching
  case-insensitive keyword rule in ``llm.event_keywords`` for RSS, else ``other``.
- **Tickers & keywords:** multi-hot over tracked assets and the closed n-gram vocab (``Vocab``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import Tensor

from qt.common.config import LlmCfg
from qt.models.llm.heads import LanguageTargets
from qt.models.svm.vocab import Vocab


def sentiment_bin(excess_ret: float, sigma: float, n_bins: int = 21) -> int:
    """Map ``excess_ret / sigma`` clipped to ``[-1, +1]`` into ``0 .. n_bins - 1``."""
    if not (np.isfinite(excess_ret) and np.isfinite(sigma) and sigma > 0):
        return n_bins // 2
    z = float(np.clip(excess_ret / sigma, -1.0, 1.0))
    idx = int(round((z + 1.0) * 0.5 * (n_bins - 1)))
    return max(0, min(n_bins - 1, idx))


def event_class(
    source: str,
    text: str,
    items: Sequence[str] | None,
    cfg: LlmCfg,
) -> int:
    """Weak event label per D-072(c): 8-K item code map for ``edgar_8k``, keywords for RSS."""
    ev_to_idx = {ev: i for i, ev in enumerate(cfg.events)}
    other_idx = ev_to_idx["other"]

    if source == "edgar_8k" and items:
        for code in items:
            mapped = cfg.event_8k_items.get(str(code).strip())
            if mapped is not None:
                return ev_to_idx[mapped]
        return other_idx

    low = text.lower()
    for ev_name, keywords in cfg.event_keywords.items():
        if any(kw.lower() in low for kw in keywords):
            return ev_to_idx[ev_name]
    return other_idx


def fit_feature_std(train_panels: np.ndarray) -> np.ndarray:
    """Compute per-feature std strictly on the training fold (axis 0..k-2, keeping last dim).

    Returns an array of shape ``(n_features,)`` where zero or non-finite std becomes ``NaN``
    so constant features are cleanly masked out of the Huber Δ loss.
    """
    flat = train_panels.reshape(-1, train_panels.shape[-1]).astype(np.float64)
    with np.errstate(invalid="ignore"):
        std = np.nanstd(flat, axis=0)
    std = np.where(np.isfinite(std) & (std > 1e-12), std, np.nan)
    return std.astype(np.float32)


def compute_delta_targets(
    panel_t: np.ndarray,
    panel_next: np.ndarray,
    train_std: np.ndarray,
    *,
    clip: float = 1.0,
) -> np.ndarray:
    """Standardized next-session feature delta clipped to ``±clip`` (D-072(b)), preserving NaNs."""
    diff = panel_next.astype(np.float32) - panel_t.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = diff / train_std.astype(np.float32)
    return np.clip(z, -clip, clip).astype(np.float32)


def walk_forward_split_articles(
    released_at: Sequence[datetime],
    *,
    val_frac: float,
    embargo_days: int,
) -> tuple[list[int], list[int]]:
    """Chronological train/val split with an embargo gap (hard rule: no random splits).

    Orders indices by ``released_at``, holds the newest ``val_frac`` as validation, and drops
    any training article within ``embargo_days`` before the earliest validation timestamp.
    """
    n = len(released_at)
    if n < 2:
        raise ValueError(f"need at least 2 articles to split, got {n}")
    order = sorted(range(n), key=lambda i: released_at[i])
    n_val = max(1, int(round(n * val_frac)))
    val_idx = order[-n_val:]
    val_start = released_at[val_idx[0]]
    cutoff = val_start - timedelta(days=embargo_days)
    train_idx = [i for i in order[:-n_val] if released_at[i] <= cutoff]
    if not train_idx:
        raise ValueError("embargo removed all training articles; increase span or reduce embargo")
    return train_idx, val_idx


def keyword_multihot(texts: Sequence[str], vocab: Vocab) -> np.ndarray:
    """Binary ``(N, len(vocab.terms))`` indicator of closed-vocab n-grams present in each text."""
    mat = vocab.transform(list(texts))
    return (mat.toarray() > 0).astype(np.float32)


def encode_article_text(
    tok: Tokenizer,
    text: str,
    *,
    max_tokens: int,
    bos_token: str = "<bos>",
    sep_token: str = "<sep>",
) -> list[int]:
    """Encode ``<bos> article_tokens <sep>`` truncated to ``max_tokens``."""
    bos_id = tok.token_to_id(bos_token)
    sep_id = tok.token_to_id(sep_token)
    ids = tok.encode(text).ids
    n_special = int(bos_id is not None) + int(sep_id is not None)
    body_budget = max(1, max_tokens - n_special)
    out: list[int] = []
    if bos_id is not None:
        out.append(bos_id)
    out.extend(ids[:body_budget])
    if sep_id is not None:
        out.append(sep_id)
    return out


@dataclass(frozen=True)
class FineTuneSample:
    article_id: int
    released_at: datetime
    known_at: datetime
    text_ids: list[int]
    mentioned_mask: np.ndarray     # (A,) bool
    asset_values: np.ndarray       # (A, F_a) float32
    market_values: np.ndarray      # (F_m,) float32
    tickers_target: np.ndarray     # (A,) float32 in {0, 1}
    keywords_target: np.ndarray    # (K,) float32 in {0, 1}
    sentiment_target: int          # [0, sentiment_bins)
    event_target: int              # [0, n_events)
    asset_delta_target: np.ndarray   # (A, F_a) float32
    market_delta_target: np.ndarray  # (F_m,) float32


def filter_closed(samples: Sequence[FineTuneSample], asof: datetime) -> list[FineTuneSample]:
    """PIT guard: keep only samples whose next-session label closed on or before ``asof``."""
    return [s for s in samples if s.known_at <= asof]


@dataclass(frozen=True)
class FineTuneBatch:
    text_ids: Tensor
    text_mask: Tensor
    mentioned_mask: Tensor
    asset_values: Tensor
    market_values: Tensor
    lang_targets: LanguageTargets
    asset_delta_target: Tensor
    market_delta_target: Tensor

    def to(self, device: torch.device) -> FineTuneBatch:
        return FineTuneBatch(
            text_ids=self.text_ids.to(device),
            text_mask=self.text_mask.to(device),
            mentioned_mask=self.mentioned_mask.to(device),
            asset_values=self.asset_values.to(device),
            market_values=self.market_values.to(device),
            lang_targets=LanguageTargets(
                tickers=self.lang_targets.tickers.to(device),
                keywords=self.lang_targets.keywords.to(device),
                sentiment=self.lang_targets.sentiment.to(device),
                event=self.lang_targets.event.to(device),
            ),
            asset_delta_target=self.asset_delta_target.to(device),
            market_delta_target=self.market_delta_target.to(device),
        )


def collate_finetune(samples: Sequence[FineTuneSample], *, pad_id: int = 0) -> FineTuneBatch:
    """Pad variable-length text sequences and stack numeric panels + targets into a batch."""
    b = len(samples)
    max_t = max(len(s.text_ids) for s in samples)
    text_ids = torch.full((b, max_t), pad_id, dtype=torch.long)
    text_mask = torch.zeros((b, max_t), dtype=torch.bool)
    for i, s in enumerate(samples):
        n = len(s.text_ids)
        text_ids[i, :n] = torch.tensor(s.text_ids, dtype=torch.long)
        text_mask[i, :n] = True

    return FineTuneBatch(
        text_ids=text_ids,
        text_mask=text_mask,
        mentioned_mask=torch.from_numpy(np.stack([s.mentioned_mask for s in samples])).bool(),
        asset_values=torch.from_numpy(np.stack([s.asset_values for s in samples])).float(),
        market_values=torch.from_numpy(np.stack([s.market_values for s in samples])).float(),
        lang_targets=LanguageTargets(
            tickers=torch.from_numpy(np.stack([s.tickers_target for s in samples])).float(),
            keywords=torch.from_numpy(np.stack([s.keywords_target for s in samples])).float(),
            sentiment=torch.tensor([s.sentiment_target for s in samples], dtype=torch.long),
            event=torch.tensor([s.event_target for s in samples], dtype=torch.long),
        ),
        asset_delta_target=torch.from_numpy(
            np.stack([s.asset_delta_target for s in samples])
        ).float(),
        market_delta_target=torch.from_numpy(
            np.stack([s.market_delta_target for s in samples])
        ).float(),
    )
