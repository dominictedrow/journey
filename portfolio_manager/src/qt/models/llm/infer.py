"""LLM inference, injection defenses, Δ application, news_shock, and DB writers (doc 08 §6.4/6.6).

Turns a day's SVM-selected articles + raw feature panel into:
1. ``article_digest`` rows (insert-only; closed-vocab keywords, config event type, sentiment -1..1).
2. ``risk_events`` rows whenever a single article drives > ``risk_article_share`` (25%) of |Δ|.
3. News-adjusted feature rows under ``feature_version + news_feature_version_offset``, plus
   ``news_shock`` (‖Δ‖₂), ``news_catalyst`` (top 5% in last 5 days), and ``news_available`` (0/1).
"""

from __future__ import annotations

import gc
import html
import json
import logging
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg
import torch
from tokenizers import Tokenizer

from qt.collect.edgar_8k import SOURCE as EDGAR_8K
from qt.common.calendar import ET
from qt.common.config import LlmCfg, Settings
from qt.features.matrix import features_asof
from qt.models import registry
from qt.models.llm.data import encode_article_text
from qt.models.llm.heads import DeltaOutputs, LanguageOutputs
from qt.models.llm.numeric import ContextMode
from qt.models.llm.passes import (
    DigestLlmSpec,
    MoENewsLLM,
    NewsLLM,
    NewsLlmSpec,
    route_article_domain,
)
from qt.models.svm.vocab import Vocab
from qt.models.train.comm import default_staging_pool
from qt.models.train.device import available_devices, detect

log = logging.getLogger(__name__)
RISK_EVENT_TYPE = "news_delta_dominance"
NEWS_SHOCK_FEATURE = "news_shock"
NEWS_CATALYST_FEATURE = "news_catalyst"
NEWS_AVAILABLE_FEATURE = "news_available"
INPUT_STD_EPS = 1e-6
INPUT_Z_CLIP = 10.0
DELTA_MAX_ROBUST_SIGMA = 5.0
_MIN_CS_CLAMP_OBS = 5
_MIN_CS_ZERO_IQR_OBS = 20
_NORM_IQR_TO_SIGMA = 1.3489795003921634

# Static, structural, calendar, illiquidity-scale, beta, and fundamental features that a 1-day
# news delta model must NEVER mutate.
IMMUTABLE_DELTA_FEATURE_PREFIXES: tuple[str, ...] = (
    "history_days",
    "hist_ok_",
    "amihud_",
    "ou_halflife_",
    "hurst_vr_",
    "earn_",
    "earnings_",
    "fcf_",
    "ebitda_",
    "eps_",
    "revenue_",
    "roic",
    "gm_stability",
    "net_debt_",
    "mcap",
    "market_cap",
    "quality_",
    "value_",
    "comp_quality",
    "comp_value",
    "comp_growth",
    "comp_low_vol",
    "beta_",
    "dsr_",
    "cpi_days_next",
    "fomc_days_next",
    "quad_",
)


def is_mutable_delta_feature(feature_name: str) -> bool:
    """Return True only for dynamic price/return/momentum/volatility/z-score features."""
    base = str(feature_name).split("@", 1)[0].strip()
    if not base:
        return False
    return not base.startswith(IMMUTABLE_DELTA_FEATURE_PREFIXES)


def mutable_delta_feature_mask(feature_names: Sequence[str]) -> np.ndarray:
    """Boolean ``(F,)`` mask: True where a 1-day news delta is permitted to mutate."""
    return np.array([is_mutable_delta_feature(n) for n in feature_names], dtype=bool)


def standardize_panel(
    values: np.ndarray,
    mean: np.ndarray | None,
    std: np.ndarray | None,
    *,
    eps: float = INPUT_STD_EPS,
    clip: float = INPUT_Z_CLIP,
) -> np.ndarray:
    """Standardize raw numeric panel ``(values - mean) / std`` clipped to ``±clip``.

    Preserves ``NaN`` entries so ``NumericEmbedder`` uses its learned ``nan_emb``.
    Features with non-finite or ``<= eps`` std are centered using ``std = 1.0`` and clipped.
    If ``mean`` or ``std`` is ``None`` (legacy artifact), returns ``values`` as float32.
    """
    arr = np.asarray(values, dtype=np.float32)
    if mean is None or std is None:
        return arr
    m = np.where(np.isfinite(mean), mean, 0.0).astype(np.float64)
    s = np.where(np.isfinite(std) & (std > eps), std, 1.0).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (arr.astype(np.float64) - m) / s
    z = np.where(np.isfinite(arr), np.clip(z, -clip, clip), np.nan)
    return z.astype(np.float32)

# ---------------------------------------------------------------- §6.6 injection defenses
_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript|template)\b[^>]*>.*?</\1>", re.I | re.S)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
# Hidden elements: display:none, visibility:hidden, opacity:0, font-size:0, hidden attr, aria-hidden
_HIDDEN_TAG_RE = re.compile(
    r"<([a-z][a-z0-9]*)\b[^>]*(?:"
    r"display\s*:\s*none|"
    r"visibility\s*:\s*hidden|"
    r"opacity\s*:\s*0(?:\.0+)?(?:\s*[;\"'])|"
    r"font-size\s*:\s*0(?:px|em|rem|pt|%)?|"
    r"aria-hidden\s*=\s*['\"]?true['\"]?|"
    r"\bhidden\b"
    r")[^>]*>.*?</\1>",
    re.I | re.S,
)
_TAG_RE = re.compile(r"<[^>]+>")
# Zero-width spaces, bidi overrides, soft hyphens, BOM, invisible format chars.
_INVISIBLE_RE = re.compile(r"[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_WS_RE = re.compile(r"\s+")


def sanitize_article_text(text: str) -> str:
    """Strip HTML, script/style blocks, hidden elements, and invisible Unicode chars (§6.6)."""
    if not text:
        return ""
    s = _SCRIPT_STYLE_RE.sub(" ", text)
    s = _COMMENT_RE.sub(" ", s)
    # Repeat hidden-element stripping once to handle shallow nesting.
    for _ in range(2):
        prev = s
        s = _HIDDEN_TAG_RE.sub(" ", s)
        if s == prev:
            break
    s = _TAG_RE.sub(" ", s)
    s = html.unescape(s)
    s = _INVISIBLE_RE.sub("", s)
    return _WS_RE.sub(" ", s).strip()


CRYPTO_ARCHIVE = "crypto_archive"


def allowed_sources(settings: Settings) -> set[str]:
    """Whitelisted news sources: configured RSS feeds, ``edgar_8k``, and ``crypto_archive``."""
    return set(settings.config.collect.news.feeds) | {EDGAR_8K, CRYPTO_ARCHIVE}


def filter_sources(
    articles: pd.DataFrame,
    *,
    whitelist: set[str],
    max_per_source: int,
) -> pd.DataFrame:
    """Enforce source whitelist and per-source daily cap while preserving input rank order."""
    if articles.empty:
        return articles.copy()
    counts: Counter[str] = Counter()
    keep_idx: list[int] = []
    for idx, src in zip(articles.index, articles["source"], strict=True):
        if src not in whitelist:
            continue
        if counts[src] >= max_per_source:
            continue
        counts[src] += 1
        keep_idx.append(idx)
    return articles.loc[keep_idx].reset_index(drop=True)


# ---------------------------------------------------------------- digest decoding
@dataclass(frozen=True)
class ArticleDigest:
    article_id: int
    tickers: list[str]
    keywords: list[str]
    sentiment: float
    event_type: str


def decode_sentiment(logits: np.ndarray, n_bins: int) -> float:
    """Expected sentiment in ``[-1, +1]`` from ``sentiment_bins`` logits."""
    z = logits.astype(np.float64)
    z = z - z.max()
    probs = np.exp(z)
    probs /= probs.sum()
    centers = np.linspace(-1.0, 1.0, n_bins, dtype=np.float64)
    return float(np.clip(np.dot(probs, centers), -1.0, 1.0))


def decode_keywords(
    logits: np.ndarray,
    vocab_terms: Sequence[str],
    *,
    threshold: float,
    max_keywords: int,
) -> list[str]:
    """Decode closed-vocab keywords only — never emits a string outside ``vocab_terms``."""
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -60.0, 60.0)))
    picked = np.flatnonzero(probs >= threshold)
    if picked.size == 0:
        return []
    order = picked[np.argsort(-probs[picked], kind="stable")][:max_keywords]
    return [str(vocab_terms[int(i)]) for i in order]


def decode_tickers(
    logits: np.ndarray,
    asset_tickers: Sequence[str],
    *,
    threshold: float,
) -> list[str]:
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -60.0, 60.0)))
    picked = np.flatnonzero(probs >= threshold)
    order = picked[np.argsort(-probs[picked], kind="stable")]
    return [str(asset_tickers[int(i)]) for i in order]


def decode_digest(
    article_id: int,
    lang_out: LanguageOutputs,
    *,
    asset_tickers: Sequence[str],
    vocab_terms: Sequence[str],
    cfg: LlmCfg,
    batch_index: int = 0,
) -> ArticleDigest:
    """Decode one item (at ``batch_index``) from ``LanguageOutputs`` into an ``ArticleDigest``."""
    t_logits = lang_out.tickers[batch_index].detach().float().cpu().numpy()
    k_logits = lang_out.keywords[batch_index].detach().float().cpu().numpy()
    s_logits = lang_out.sentiment[batch_index].detach().float().cpu().numpy()
    e_logits = lang_out.event[batch_index].detach().float().cpu().numpy()

    return ArticleDigest(
        article_id=int(article_id),
        tickers=decode_tickers(t_logits, asset_tickers, threshold=cfg.infer.ticker_threshold),
        keywords=decode_keywords(
            k_logits,
            vocab_terms,
            threshold=cfg.infer.keyword_threshold,
            max_keywords=cfg.infer.max_keywords,
        ),
        sentiment=decode_sentiment(s_logits, cfg.sentiment_bins),
        event_type=str(cfg.events[int(np.argmax(e_logits))]),
    )


# ---------------------------------------------------------------- §6.4 Δ, shock, catalyst, risk
@dataclass(frozen=True)
class DominanceRiskEvent:
    article_id: int
    share: float
    article_l1: float
    total_l1: float
    n_articles: int


@dataclass(frozen=True)
class DayDeltaResult:
    asset_delta: np.ndarray       # (A, F_a) gated + clipped
    market_delta: np.ndarray      # (F_m,) clipped
    news_shock: np.ndarray        # (A,) ‖Δ‖₂ before gating (0 when no news)
    catalyst_today: np.ndarray    # (A,) bool: top catalyst_top_frac by news_shock today
    news_available: bool
    risk_events: list[DominanceRiskEvent]


def detect_risk_events(
    article_ids: Sequence[int],
    per_article_asset_deltas: np.ndarray,
    per_article_market_deltas: np.ndarray,
    *,
    risk_article_share: float,
) -> list[DominanceRiskEvent]:
    """Flag any article driving > ``risk_article_share`` (25%) of the day's total |Δ| (§6.6)."""
    n = len(article_ids)
    if n == 0:
        return []
    a_l1 = np.abs(np.nan_to_num(per_article_asset_deltas, nan=0.0)).reshape(n, -1).sum(axis=1)
    m_l1 = np.abs(np.nan_to_num(per_article_market_deltas, nan=0.0)).reshape(n, -1).sum(axis=1)
    art_l1 = a_l1 + m_l1
    total_l1 = float(art_l1.sum())
    if total_l1 <= 0.0:
        return []

    events: list[DominanceRiskEvent] = []
    for aid, l1 in zip(article_ids, art_l1, strict=True):
        share = float(l1 / total_l1)
        if share > risk_article_share:
            events.append(
                DominanceRiskEvent(
                    article_id=int(aid),
                    share=share,
                    article_l1=float(l1),
                    total_l1=total_l1,
                    n_articles=n,
                )
            )
    return events


def _top_k_mask(scores: np.ndarray, frac: float) -> np.ndarray:
    """Boolean mask selecting the top ``frac`` of assets with strictly positive ``scores``."""
    n = scores.shape[0]
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask
    pos = np.flatnonzero(scores > 0.0)
    if pos.size == 0:
        return mask
    k = max(1, int(np.floor(n * frac + 1e-9)))
    k = min(k, pos.size)
    # Stable descending sort on positive indices so ties break deterministically by index.
    order = pos[np.argsort(-scores[pos], kind="stable")][:k]
    mask[order] = True
    return mask


def aggregate_day_deltas(
    article_ids: Sequence[int],
    per_article_asset_deltas: np.ndarray,
    per_article_market_deltas: np.ndarray,
    *,
    delta_clip: float,
    delta_top_frac: float,
    catalyst_top_frac: float,
    risk_article_share: float,
) -> DayDeltaResult:
    """Aggregate per-article Δs with clip ±delta_clip, top-20% gating, news_shock, and risk check.

    ``per_article_asset_deltas`` has shape ``(N_art, A, F_a)``; ``per_article_market_deltas``
    has shape ``(N_art, F_m)``. When ``N_art == 0``, returns all zeros and ``news_available=False``.
    """
    n_art, n_assets, n_af = per_article_asset_deltas.shape
    n_mf = per_article_market_deltas.shape[1]

    if n_art == 0:
        return DayDeltaResult(
            asset_delta=np.zeros((n_assets, n_af), dtype=np.float32),
            market_delta=np.zeros((n_mf,), dtype=np.float32),
            news_shock=np.zeros((n_assets,), dtype=np.float32),
            catalyst_today=np.zeros((n_assets,), dtype=bool),
            news_available=False,
            risk_events=[],
        )

    clipped_a = np.clip(
        np.nan_to_num(per_article_asset_deltas, nan=0.0), -delta_clip, delta_clip
    ).astype(np.float32)
    clipped_m = np.clip(
        np.nan_to_num(per_article_market_deltas, nan=0.0), -delta_clip, delta_clip
    ).astype(np.float32)

    risk_events = detect_risk_events(
        article_ids, clipped_a, clipped_m, risk_article_share=risk_article_share
    )

    agg_a = np.clip(clipped_a.sum(axis=0), -delta_clip, delta_clip).astype(np.float32)
    agg_m = np.clip(clipped_m.sum(axis=0), -delta_clip, delta_clip).astype(np.float32)

    # news_shock = ‖Δ‖₂ of the asset's clipped Δ vector (§6.4).
    shock = np.linalg.norm(agg_a, axis=-1).astype(np.float32)

    # Δ is applied only to the day's top delta_top_frac (20%) by news_shock; else Δ = 0.
    top_mask = _top_k_mask(shock, delta_top_frac)
    gated_a = np.where(top_mask[:, None], agg_a, np.float32(0.0))

    # Fresh catalyst candidate today: top catalyst_top_frac (5%) by news_shock.
    cat_mask = _top_k_mask(shock, catalyst_top_frac)

    return DayDeltaResult(
        asset_delta=gated_a,
        market_delta=agg_m,
        news_shock=shock,
        catalyst_today=cat_mask,
        news_available=True,
        risk_events=risk_events,
    )


def apply_delta_to_panel(
    raw_panel: np.ndarray,
    delta: np.ndarray,
    *,
    feature_std: np.ndarray | None = None,
    feature_names: Sequence[str] | None = None,
    max_robust_sigma: float | None = DELTA_MAX_ROBUST_SIGMA,
) -> np.ndarray:
    """Apply standardized Δ to raw feature values: ``raw + delta * std``, preserving NaNs.

    When ``feature_names`` is provided, static/structural/fundamental/illiquidity features are
    zeroed out before application. On 2D ``(A, F)`` asset panels, when ``max_robust_sigma`` is set,
    each feature's raw mutation is clamped to ``±max_robust_sigma`` times that day's
    cross-sectional robust std (``IQR / 1.349``) so heavy-tailed global training stds cannot
    explode individual features.
    """
    if feature_std is None:
        scaled = delta.astype(np.float64, copy=True)
    else:
        std = np.where(np.isfinite(feature_std), feature_std, 0.0).astype(np.float64)
        scaled = delta.astype(np.float64) * std

    if feature_names is not None:
        mut_mask = mutable_delta_feature_mask(feature_names)
        if mut_mask.shape != (scaled.shape[-1],):
            raise ValueError(
                f"feature_names length {len(feature_names)} != panel width {scaled.shape[-1]}"
            )
        scaled[..., ~mut_mask] = 0.0

    if max_robust_sigma is not None and raw_panel.ndim == 2 and scaled.ndim == 2:
        sigma_mult = float(max_robust_sigma)
        raw_f64 = raw_panel.astype(np.float64, copy=False)
        for j in range(raw_f64.shape[1]):
            if not np.any(scaled[:, j]):
                continue
            col = raw_f64[:, j]
            fin = col[np.isfinite(col)]
            if fin.size < _MIN_CS_CLAMP_OBS:
                continue
            q25, q75 = np.percentile(fin, [25.0, 75.0])
            robust_std = float(q75 - q25) / _NORM_IQR_TO_SIGMA
            if robust_std > 1e-12:
                cap = sigma_mult * robust_std
                scaled[:, j] = np.clip(scaled[:, j], -cap, cap)
            elif fin.size >= _MIN_CS_ZERO_IQR_OBS:
                cs_std = float(np.std(fin))
                cap = sigma_mult * cs_std if cs_std > 1e-12 else 0.0
                scaled[:, j] = np.clip(scaled[:, j], -cap, cap)

    return (raw_panel.astype(np.float64) + scaled).astype(np.float64)


def fresh_catalyst_flag(
    catalyst_history: Sequence[np.ndarray],
    catalyst_today: np.ndarray,
    *,
    catalyst_days: int,
) -> np.ndarray:
    """True if an asset had a top-5% shock today or in the prior ``catalyst_days - 1`` days."""
    window = list(catalyst_history[-(catalyst_days - 1) :]) if catalyst_days > 1 else []
    window.append(np.asarray(catalyst_today, dtype=bool))
    out = np.zeros_like(catalyst_today, dtype=bool)
    for m in window:
        out |= np.asarray(m, dtype=bool)
    return out


# ---------------------------------------------------------------- DB writers
def write_article_digests(
    conn: psycopg.Connection,
    model: str,
    version: int,
    digests: Sequence[ArticleDigest],
    *,
    closed_vocab: set[str],
    allowed_events: set[str],
) -> int:
    """Insert-only write into ``article_digest``, validating closed vocab and event list."""
    if not digests:
        return 0
    rows = []
    for d in digests:
        if d.event_type not in allowed_events:
            raise ValueError(f"unknown event_type {d.event_type!r}")
        bad_kw = [k for k in d.keywords if k not in closed_vocab]
        if bad_kw:
            raise ValueError(f"keywords outside closed vocab: {bad_kw[:5]}")
        sent = float(np.clip(d.sentiment, -1.0, 1.0))
        rows.append((d.article_id, model, version, list(d.tickers), list(d.keywords), sent,
                     d.event_type))  # fmt: skip
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO article_digest (article_id, model, version, tickers, keywords, "
            "sentiment, event_type) VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            rows,
        )
    return len(rows)


def write_risk_events(
    conn: psycopg.Connection,
    run_id: str,
    events: Sequence[DominanceRiskEvent],
) -> int:
    """Record single-article Δ dominance events into ``risk_events``."""
    if not events:
        return 0
    rows = [
        (
            RISK_EVENT_TYPE,
            json.dumps(
                {
                    "article_id": e.article_id,
                    "share": round(e.share, 6),
                    "article_l1": round(e.article_l1, 6),
                    "total_l1": round(e.total_l1, 6),
                    "n_articles": e.n_articles,
                }
            ),
            run_id,
        )
        for e in events
    ]
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO risk_events (type, details, run_id) VALUES (%s, %s::jsonb, %s)",
            rows,
        )
    return len(rows)


def _recent_catalyst_assets(
    conn: psycopg.Connection,
    asof: datetime,
    catalyst_days: int,
    news_version: int,
) -> set[int]:
    """Asset ids with ``news_catalyst = 1`` in ``(asof - catalyst_days, asof)`` (strictly PIT)."""
    if catalyst_days <= 1:
        return set()
    rows = conn.execute(
        "SELECT DISTINCT asset_id FROM features "
        "WHERE feature_name = %s AND feature_version = %s "
        "AND asof >= %s AND asof < %s AND value >= 0.5 AND asset_id IS NOT NULL",
        (NEWS_CATALYST_FEATURE, news_version, asof - timedelta(days=catalyst_days - 1), asof),
    ).fetchall()
    return {int(r[0]) for r in rows}


def write_adjusted_features(
    conn: psycopg.Connection,
    asof: datetime,
    run_id: str,
    *,
    asset_ids: Sequence[int],
    asset_feature_keys: Sequence[tuple[str, int]],
    market_feature_keys: Sequence[tuple[str, int]],
    adjusted_assets: np.ndarray,
    adjusted_market: np.ndarray,
    news_shock: np.ndarray,
    catalyst_flags: np.ndarray,
    news_available: bool,
    version_offset: int,
) -> int:
    """Write news-adjusted feature values + shock/catalyst/available into ``features``."""
    rows: list[tuple[Any, ...]] = []
    avail_val = 1.0 if news_available else 0.0
    meta_ver = 1 + version_offset

    # Market-level adjusted features + news_available flag.
    for j, (fname, fver) in enumerate(market_feature_keys):
        val = float(adjusted_market[j])
        if np.isfinite(val):
            rows.append((asof, None, fname, fver + version_offset, val, run_id))
    rows.append((asof, None, NEWS_AVAILABLE_FEATURE, meta_ver, avail_val, run_id))

    # Per-asset adjusted features + news_shock + news_catalyst + news_available.
    for i, aid in enumerate(asset_ids):
        aid_i = int(aid)
        for j, (fname, fver) in enumerate(asset_feature_keys):
            val = float(adjusted_assets[i, j])
            if np.isfinite(val):
                rows.append((asof, aid_i, fname, fver + version_offset, val, run_id))
        rows.append((asof, aid_i, NEWS_SHOCK_FEATURE, meta_ver, float(news_shock[i]), run_id))
        cat_val = 1.0 if catalyst_flags[i] else 0.0
        rows.append((asof, aid_i, NEWS_CATALYST_FEATURE, meta_ver, cat_val, run_id))
        rows.append((asof, aid_i, NEWS_AVAILABLE_FEATURE, meta_ver, avail_val, run_id))

    if not rows:
        return 0
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO features (asof, asset_id, feature_name, feature_version, value, run_id) "
            "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            rows,
        )
    return len(rows)


# ---------------------------------------------------------------- model loading + live score_day
@dataclass(frozen=True)
class LoadedLlm:
    model: NewsLLM | MoENewsLLM
    tokenizer: Tokenizer
    vocab: Vocab
    cfg: LlmCfg
    asset_ids: list[int]
    asset_tickers: list[str]
    asset_feature_keys: list[tuple[str, int]]
    market_feature_keys: list[tuple[str, int]]
    asset_std: np.ndarray
    market_std: np.ndarray
    device: torch.device
    asset_mean: np.ndarray | None = None
    market_mean: np.ndarray | None = None
    active_context: ContextMode | None = None
    is_moe: bool = False
    crypto_tickers: frozenset[str] = frozenset()


def load_registered_llm(
    name: str,
    version: int,
    *,
    gpu: int | None = None,
    devices: Sequence[int] | None = None,
    root: Path | None = None,
) -> LoadedLlm:
    """Load a registered LLM artifact bundle (legacy 2-pass or Stage B2 2-expert MoE)."""
    d = registry.model_dir(name, version, root)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    schema = json.loads((d / "schema.json").read_text(encoding="utf-8"))
    meta_cfg = meta.get("config", {})
    cfg = LlmCfg.model_validate(meta_cfg["llm"])
    raw_ctx = meta_cfg.get("active_context")
    active_context: ContextMode = raw_ctx if raw_ctx in ("full", "hybrid") else cfg.context
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    voc = Vocab.load(d)

    asset_ids = [int(x) for x in schema["asset_ids"]]
    asset_tickers = [str(x) for x in schema["asset_tickers"]]
    asset_feature_keys = [(str(k[0]), int(k[1])) for k in schema.get("asset_feature_keys", [])]
    market_feature_keys = [(str(k[0]), int(k[1])) for k in schema.get("market_feature_keys", [])]
    raw_crypto = schema.get("crypto_tickers") or [t for t in asset_tickers if "/USD" in t]
    crypto_set = frozenset(
        tok_s.upper()
        for t in raw_crypto
        for tok_s in (str(t), str(t).removesuffix("/USD"))
    )

    is_moe = (
        meta_cfg.get("architecture") == "moe_2expert"
        or ((d / "stock_expert.pt").exists() and (d / "crypto_expert.pt").exists())
    )
    if is_moe:
        digest_spec = DigestLlmSpec.from_cfg(
            cfg,
            vocab_size=tok.get_vocab_size(),
            n_assets=len(asset_ids),
            n_keywords=len(voc.terms),
            dropout=0.0,
            checkpointing=False,
        )
        if devices is not None:
            dev_strs = available_devices(devices)
        elif gpu is not None:
            dev_strs = [detect(gpu, "off").device]
        else:
            dev_strs = available_devices([0, 1])
        moe_devs = [dev_strs[0], dev_strs[1] if len(dev_strs) > 1 else dev_strs[0]]
        moe_model = MoENewsLLM.load_experts(d, digest_spec, devices=moe_devs).eval()
        return LoadedLlm(
            model=moe_model,
            tokenizer=tok,
            vocab=voc,
            cfg=cfg,
            asset_ids=asset_ids,
            asset_tickers=asset_tickers,
            asset_feature_keys=asset_feature_keys,
            market_feature_keys=market_feature_keys,
            asset_std=np.ones((len(asset_feature_keys),), dtype=np.float32),
            market_std=np.ones((len(market_feature_keys),), dtype=np.float32),
            device=moe_model.home,
            asset_mean=None,
            market_mean=None,
            active_context=active_context,
            is_moe=True,
            crypto_tickers=crypto_set,
        )

    stds = np.load(d / "feature_std.npz")
    asset_std = stds["asset_std"].astype(np.float32)
    market_std = stds["market_std"].astype(np.float32)
    asset_mean = (
        stds["asset_mean"].astype(np.float32) if "asset_mean" in stds.files else None
    )
    market_mean = (
        stds["market_mean"].astype(np.float32) if "market_mean" in stds.files else None
    )

    spec_cfg = cfg.model_copy(update={"context": active_context})
    spec = NewsLlmSpec.from_cfg(
        spec_cfg,
        vocab_size=tok.get_vocab_size(),
        n_assets=len(asset_ids),
        n_asset_features=len(asset_feature_keys),
        n_market_features=len(market_feature_keys),
        n_keywords=len(voc.terms),
        dropout=0.0,
        checkpointing=False,
    )
    model = NewsLLM(spec)
    state = torch.load(d / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    plan = detect(gpu, "off")
    device = torch.device(plan.device)
    model.to(device).eval()

    return LoadedLlm(
        model=model,
        tokenizer=tok,
        vocab=voc,
        cfg=cfg,
        asset_ids=asset_ids,
        asset_tickers=asset_tickers,
        asset_feature_keys=asset_feature_keys,
        market_feature_keys=market_feature_keys,
        asset_std=asset_std,
        market_std=market_std,
        device=device,
        asset_mean=asset_mean,
        market_mean=market_mean,
        active_context=active_context,
        is_moe=False,
        crypto_tickers=crypto_set,
    )


def _panel_from_matrix(
    conn: psycopg.Connection,
    asof: datetime,
    loaded: LoadedLlm,
    lookback_days: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fetch PIT raw feature panel at ``asof`` matching the model's pinned asset/feature order."""
    all_keys = list(dict.fromkeys(loaded.asset_feature_keys + loaded.market_feature_keys))
    mat = features_asof(conn, asof, all_keys, lookback=timedelta(days=lookback_days))

    n_a = len(loaded.asset_ids)
    n_af = len(loaded.asset_feature_keys)
    n_mf = len(loaded.market_feature_keys)
    asset_vals = np.full((n_a, n_af), np.nan, dtype=np.float32)
    market_vals = np.full((n_mf,), np.nan, dtype=np.float32)

    all_names = [k[0] for k in all_keys]
    multi = {n for n in all_names if all_names.count(n) > 1}
    col_of = lambda n, v: f"{n}@v{v}" if n in multi else n  # noqa: E731

    for j, (fname, fver) in enumerate(loaded.market_feature_keys):
        c = col_of(fname, fver)
        if c in mat.market.index:
            market_vals[j] = float(mat.market.loc[c])

    if not mat.assets.empty:
        aid_pos = {aid: i for i, aid in enumerate(loaded.asset_ids)}
        for j, (fname, fver) in enumerate(loaded.asset_feature_keys):
            c = col_of(fname, fver)
            if c not in mat.assets.columns:
                continue
            col_s = mat.assets[c]
            for aid, val in col_s.items():
                pos = aid_pos.get(int(aid))
                if pos is not None:
                    asset_vals[pos, j] = float(val)

    return asset_vals, market_vals


def _mentioned_mask(
    article_tickers: Sequence[str], asset_tickers: Sequence[str]
) -> np.ndarray:
    tset = set(article_tickers or ())
    out = np.zeros(len(asset_tickers), dtype=bool)
    for i, t in enumerate(asset_tickers):
        if t in tset or t.removesuffix("/USD") in tset:
            out[i] = True
    return out


def _load_selected_articles(
    conn: psycopg.Connection, article_ids: Iterable[int], max_chars: int
) -> pd.DataFrame:
    ids = [int(a) for a in article_ids]
    if not ids:
        return pd.DataFrame(columns=["article_id", "source", "tickers", "text"])
    rows = conn.execute(
        "SELECT article_id, source, tickers, concat_ws(E'\\n', title, left(body, %s)) "
        "FROM articles WHERE article_id = ANY(%s)",
        (max_chars, ids),
    ).fetchall()
    df = pd.DataFrame(rows, columns=["article_id", "source", "tickers", "text"])
    if df.empty:
        return df
    rank = {aid: i for i, aid in enumerate(ids)}
    df["_rank"] = df["article_id"].map(rank)
    return df.sort_values("_rank").drop(columns=["_rank"]).reset_index(drop=True)


def _lang_out_to_cpu(lang_out: LanguageOutputs) -> LanguageOutputs:
    """Move the 4 decoded head tensors to CPU float32 once per micro-batch."""
    return LanguageOutputs(
        tickers=lang_out.tickers.detach().float().cpu(),
        keywords=lang_out.keywords.detach().float().cpu(),
        sentiment=lang_out.sentiment.detach().float().cpu(),
        event=lang_out.event.detach().float().cpu(),
        pooled=lang_out.pooled,
    )


def _release_cuda_resources() -> None:
    """Release pinned staging buffers and empty CUDA caches across all devices."""
    gc.collect()
    default_staging_pool().clear()
    if torch.cuda.is_available():
        for d in range(torch.cuda.device_count()):
            with torch.cuda.device(d):
                torch.cuda.empty_cache()


@torch.inference_mode()
def score_day(
    conn: psycopg.Connection,
    settings: Settings,
    name: str,
    version: int,
    run_id: str,
    asof: datetime,
    article_ids: Iterable[int],
    *,
    root: Path | None = None,
    micro_batch: int | None = None,
) -> DayDeltaResult:
    """Run the active LLM slot on ``article_ids`` at ``asof`` and persist all §8 outputs."""
    slot_cfg = settings.config.models.for_slot("llm")
    loaded = load_registered_llm(name, version, gpu=slot_cfg.gpu, root=root)
    use_cuda = loaded.device.type == "cuda"
    try:
        cfg = loaded.cfg
        ctx_mode: ContextMode = loaded.active_context or cfg.context
        mb = max(
            1,
            int(
                micro_batch
                or getattr(cfg.infer, "micro_batch", None)
                or cfg.finetune.micro_batch
                or 4
            ),
        )

        if not loaded.is_moe:
            raw_assets, raw_market = _panel_from_matrix(
                conn, asof, loaded, lookback_days=cfg.infer.lookback_days
            )
        else:
            raw_assets = np.empty((0, 0), dtype=np.float32)
            raw_market = np.empty((0,), dtype=np.float32)

        arts = _load_selected_articles(conn, article_ids, cfg.infer.max_chars)
        arts = filter_sources(
            arts,
            whitelist=allowed_sources(settings),
            max_per_source=cfg.infer.max_articles_per_source,
        )

        n_a = len(loaded.asset_ids)
        n_af = len(loaded.asset_feature_keys)
        n_mf = len(loaded.market_feature_keys)

        if loaded.is_moe:
            # Stage B2 text-only 2-expert MoE: writes article_digest; delta_mlp handles Δ/features.
            assert isinstance(loaded.model, MoENewsLLM)
            digests_moe: list[ArticleDigest] = []
            if not arts.empty:
                pad_id = loaded.tokenizer.token_to_id("<pad>") or 0
                encoded_moe: list[tuple[int, list[int], int]] = []
                for row in arts.itertuples(index=False):
                    clean = sanitize_article_text(str(row.text or ""))
                    ids_l = encode_article_text(
                        loaded.tokenizer, clean, max_tokens=cfg.finetune.max_text_tokens
                    )
                    dom = route_article_domain(
                        str(row.source or ""), row.tickers, loaded.crypto_tickers
                    )
                    encoded_moe.append((int(row.article_id), ids_l, dom))
                for start in range(0, len(encoded_moe), mb):
                    chunk = encoded_moe[start : start + mb]
                    b = len(chunk)
                    max_t = max(len(ids_l) for _, ids_l, _ in chunk)
                    ids_np = np.full((b, max_t), pad_id, dtype=np.int64)
                    mask_np = np.zeros((b, max_t), dtype=bool)
                    route_np = np.empty((b,), dtype=np.int64)
                    for i, (_, ids_l, dom) in enumerate(chunk):
                        n_tok = len(ids_l)
                        ids_np[i, :n_tok] = ids_l
                        mask_np[i, :n_tok] = True
                        route_np[i] = dom
                    ids_t = torch.from_numpy(ids_np).to(device=loaded.device)
                    text_mask = torch.from_numpy(mask_np).to(device=loaded.device)
                    route_t = torch.from_numpy(route_np)
                    if use_cuda:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lang_out = loaded.model.language_pass(
                                ids_t, text_mask=text_mask, route_ids=route_t
                            )
                    else:
                        lang_out = loaded.model.language_pass(
                            ids_t, text_mask=text_mask, route_ids=route_t
                        )
                    lang_out_cpu = _lang_out_to_cpu(lang_out)
                    for i, (aid_i, _, _) in enumerate(chunk):
                        digests_moe.append(
                            decode_digest(
                                aid_i,
                                lang_out_cpu,
                                asset_tickers=loaded.asset_tickers,
                                vocab_terms=loaded.vocab.terms,
                                cfg=cfg,
                                batch_index=i,
                            )
                        )
            write_article_digests(
                conn,
                name,
                version,
                digests_moe,
                closed_vocab=set(loaded.vocab.terms),
                allowed_events=set(cfg.events),
            )
            return DayDeltaResult(
                asset_delta=np.zeros((n_a, n_af), dtype=np.float32),
                market_delta=np.zeros((n_mf,), dtype=np.float32),
                news_shock=np.zeros((n_a,), dtype=np.float32),
                catalyst_today=np.zeros((n_a,), dtype=bool),
                news_available=bool(digests_moe),
                risk_events=[],
            )

        assert isinstance(loaded.model, NewsLLM)
        digests: list[ArticleDigest] = []
        a_deltas: list[np.ndarray] = []
        m_deltas: list[np.ndarray] = []
        used_ids: list[int] = []

        if not arts.empty:
            in_assets = standardize_panel(raw_assets, loaded.asset_mean, loaded.asset_std)
            in_market = standardize_panel(raw_market, loaded.market_mean, loaded.market_std)
            a_base = torch.as_tensor(
                in_assets, dtype=torch.float32, device=loaded.device
            ).unsqueeze(0)
            m_base = torch.as_tensor(
                in_market, dtype=torch.float32, device=loaded.device
            ).unsqueeze(0)
            pad_id = loaded.tokenizer.token_to_id("<pad>") or 0

            encoded_rows: list[tuple[int, list[int], np.ndarray]] = []
            for row in arts.itertuples(index=False):
                clean = sanitize_article_text(str(row.text or ""))
                ids_list = encode_article_text(
                    loaded.tokenizer, clean, max_tokens=cfg.finetune.max_text_tokens
                )
                ment_arr = _mentioned_mask(row.tickers, loaded.asset_tickers)
                encoded_rows.append((int(row.article_id), ids_list, ment_arr))

            for start in range(0, len(encoded_rows), mb):
                chunk = encoded_rows[start : start + mb]
                b = len(chunk)
                max_t = max(len(ids_l) for _, ids_l, _ in chunk)
                ids_np = np.full((b, max_t), pad_id, dtype=np.int64)
                mask_np = np.zeros((b, max_t), dtype=bool)
                for i, (_, ids_l, _) in enumerate(chunk):
                    n_tok = len(ids_l)
                    ids_np[i, :n_tok] = ids_l
                    mask_np[i, :n_tok] = True
                ids_t = torch.from_numpy(ids_np).to(device=loaded.device)
                text_mask = torch.from_numpy(mask_np).to(device=loaded.device)
                ment_t = torch.from_numpy(np.stack([m for _, _, m in chunk])).to(
                    device=loaded.device, dtype=torch.bool
                )
                a_t = a_base.expand(b, -1, -1)
                m_t = m_base.expand(b, -1)

                lang_out: LanguageOutputs
                delta_out: DeltaOutputs
                if use_cuda:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lang_out, delta_out = loaded.model(
                            ids_t,
                            a_t,
                            m_t,
                            mentioned_mask=ment_t,
                            text_mask=text_mask,
                            context=ctx_mode,
                        )
                else:
                    lang_out, delta_out = loaded.model(
                        ids_t,
                        a_t,
                        m_t,
                        mentioned_mask=ment_t,
                        text_mask=text_mask,
                        context=ctx_mode,
                    )

                lang_out_cpu = _lang_out_to_cpu(lang_out)
                a_delta_cpu = delta_out.asset_delta.detach().float().cpu().numpy()
                m_delta_cpu = delta_out.market_delta.detach().float().cpu().numpy()
                for i, (aid_i, _, _) in enumerate(chunk):
                    digests.append(
                        decode_digest(
                            aid_i,
                            lang_out_cpu,
                            asset_tickers=loaded.asset_tickers,
                            vocab_terms=loaded.vocab.terms,
                            cfg=cfg,
                            batch_index=i,
                        )
                    )
                    a_deltas.append(a_delta_cpu[i])
                    m_deltas.append(m_delta_cpu[i])
                    used_ids.append(aid_i)

        per_a = (
            np.stack(a_deltas, axis=0)
            if a_deltas
            else np.zeros((0, n_a, n_af), dtype=np.float32)
        )
        per_m = (
            np.stack(m_deltas, axis=0)
            if m_deltas
            else np.zeros((0, n_mf), dtype=np.float32)
        )

        asset_fnames = [k[0] for k in loaded.asset_feature_keys]
        market_fnames = [k[0] for k in loaded.market_feature_keys]
        if per_a.size:
            per_a[:, :, ~mutable_delta_feature_mask(asset_fnames)] = 0.0
        if per_m.size:
            per_m[:, ~mutable_delta_feature_mask(market_fnames)] = 0.0

        result = aggregate_day_deltas(
            used_ids,
            per_a,
            per_m,
            delta_clip=cfg.delta_clip,
            delta_top_frac=cfg.delta_top_frac,
            catalyst_top_frac=cfg.catalyst_top_frac,
            risk_article_share=cfg.risk_article_share,
        )

        write_article_digests(
            conn,
            name,
            version,
            digests,
            closed_vocab=set(loaded.vocab.terms),
            allowed_events=set(cfg.events),
        )
        write_risk_events(conn, run_id, result.risk_events)

        offset = cfg.infer.news_feature_version_offset
        prev_cat_ids = _recent_catalyst_assets(conn, asof, cfg.catalyst_days, 1 + offset)
        prev_cat_mask = np.array([aid in prev_cat_ids for aid in loaded.asset_ids], dtype=bool)
        catalyst_flags = prev_cat_mask | result.catalyst_today

        adj_assets = apply_delta_to_panel(
            raw_assets,
            result.asset_delta,
            feature_std=loaded.asset_std,
            feature_names=asset_fnames,
        )
        adj_market = apply_delta_to_panel(
            raw_market,
            result.market_delta,
            feature_std=loaded.market_std,
            feature_names=market_fnames,
        )

        write_adjusted_features(
            conn,
            asof,
            run_id,
            asset_ids=loaded.asset_ids,
            asset_feature_keys=loaded.asset_feature_keys,
            market_feature_keys=loaded.market_feature_keys,
            adjusted_assets=adj_assets,
            adjusted_market=adj_market,
            news_shock=result.news_shock,
            catalyst_flags=catalyst_flags,
            news_available=result.news_available,
            version_offset=offset,
        )
        return result
    finally:
        del loaded
        _release_cuda_resources()


def pending_digest_article_ids(
    conn: psycopg.Connection,
    settings: Settings,
    model: str,
    version: int,
    *,
    sources: Sequence[str] = (EDGAR_8K, CRYPTO_ARCHIVE),
    limit: int | None = None,
) -> list[int]:
    """Return pre-holdout ``article_id`` rows missing from ``article_digest``."""
    src_list = [str(s) for s in sources if s]
    if not src_list:
        return []
    holdout_start = settings.config.validation.holdout.start
    cutoff_et = datetime(holdout_start.year, holdout_start.month, holdout_start.day, tzinfo=ET)
    sql = (
        "SELECT a.article_id "
        "FROM articles a "
        "WHERE a.source = ANY(%s) "
        "AND a.released_at < %s "
        "AND NOT EXISTS ("
        "    SELECT 1 FROM article_digest d "
        "    WHERE d.article_id = a.article_id AND d.model = %s AND d.version = %s"
        ") "
        "ORDER BY a.article_id ASC"
    )
    params: list[Any] = [src_list, cutoff_et, model, int(version)]
    if limit is not None and limit > 0:
        sql += " LIMIT %s"
        params.append(int(limit))
    rows = conn.execute(sql, tuple(params)).fetchall()
    return [int(r[0]) for r in rows]


@torch.inference_mode()
def backfill_language_digests(
    conn: psycopg.Connection,
    settings: Settings,
    name: str,
    version: int,
    *,
    article_ids: Sequence[int] | None = None,
    sources: Sequence[str] = (EDGAR_8K, CRYPTO_ARCHIVE),
    gpu: int | None = None,
    micro_batch: int = 48,
    flush_every: int = 512,
    limit: int | None = None,
    root: Path | None = None,
) -> int:
    """Run language-pass-only backfill into ``article_digest`` for pre-holdout articles.

    Loads the registered LLM once, skips ``price_pass`` and ``write_adjusted_features`` (zero
    ``features`` table bloat), enforces ``released_at < holdout.start`` (ET), and writes
    idempotently via ``ON CONFLICT DO NOTHING``.
    """
    holdout_start = settings.config.validation.holdout.start
    cutoff_et = datetime(holdout_start.year, holdout_start.month, holdout_start.day, tzinfo=ET)

    if article_ids is None:
        pending = pending_digest_article_ids(
            conn, settings, name, version, sources=sources, limit=limit
        )
    else:
        raw_ids = [int(a) for a in article_ids]
        if not raw_ids:
            return 0
        # Enforce strict pre-holdout PIT guard and skip already-scored IDs even on explicit lists.
        rows = conn.execute(
            "SELECT a.article_id "
            "FROM articles a "
            "WHERE a.article_id = ANY(%s) "
            "AND a.released_at < %s "
            "AND NOT EXISTS ("
            "    SELECT 1 FROM article_digest d "
            "    WHERE d.article_id = a.article_id AND d.model = %s AND d.version = %s"
            ") "
            "ORDER BY a.article_id ASC",
            (raw_ids, cutoff_et, name, int(version)),
        ).fetchall()
        pending = [int(r[0]) for r in rows]
        if limit is not None and limit > 0:
            pending = pending[: int(limit)]

    if not pending:
        log.info("backfill_digests_nothing_pending model=%s version=%d", name, version)
        return 0

    loaded = load_registered_llm(name, version, gpu=gpu, root=root)
    use_cuda = loaded.device.type == "cuda"
    mb = max(1, int(micro_batch))
    chunk_sz = max(mb, int(flush_every))
    total_written = 0
    closed_vocab = set(loaded.vocab.terms)
    allowed_events = set(loaded.cfg.events)
    pad_id = loaded.tokenizer.token_to_id("<pad>") or 0
    max_tokens = int(loaded.cfg.finetune.max_text_tokens)
    max_chars = int(loaded.cfg.infer.max_chars)

    try:
        log.info(
            "backfill_digests_start model=%s version=%d n_pending=%d device=%s micro_batch=%d",
            name,
            version,
            len(pending),
            loaded.device,
            mb,
        )
        for offset in range(0, len(pending), chunk_sz):
            id_chunk = pending[offset : offset + chunk_sz]
            arts = _load_selected_articles(conn, id_chunk, max_chars)
            if arts.empty:
                continue

            encoded: list[tuple[int, list[int], int]] = []
            for row in arts.itertuples(index=False):
                clean = sanitize_article_text(str(row.text or ""))
                ids_list = encode_article_text(loaded.tokenizer, clean, max_tokens=max_tokens)
                dom = route_article_domain(
                    str(row.source or ""), row.tickers, loaded.crypto_tickers
                )
                encoded.append((int(row.article_id), ids_list, dom))

            # Length-sort within the chunk to minimize padding overhead per micro-batch.
            encoded.sort(key=lambda triple: len(triple[1]))

            digests: list[ArticleDigest] = []
            for start in range(0, len(encoded), mb):
                batch = encoded[start : start + mb]
                b = len(batch)
                max_t = max(len(ids_l) for _, ids_l, _ in batch)
                ids_np = np.full((b, max_t), pad_id, dtype=np.int64)
                mask_np = np.zeros((b, max_t), dtype=bool)
                route_np = np.empty((b,), dtype=np.int64)
                for i, (_, ids_l, dom) in enumerate(batch):
                    n_tok = len(ids_l)
                    ids_np[i, :n_tok] = ids_l
                    mask_np[i, :n_tok] = True
                    route_np[i] = dom
                ids_t = torch.from_numpy(ids_np).to(device=loaded.device)
                text_mask = torch.from_numpy(mask_np).to(device=loaded.device)
                route_t = torch.from_numpy(route_np)

                if use_cuda:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        if loaded.is_moe:
                            assert isinstance(loaded.model, MoENewsLLM)
                            lang_out = loaded.model.language_pass(
                                ids_t, text_mask=text_mask, route_ids=route_t
                            )
                        else:
                            lang_out = loaded.model.language_pass(ids_t, text_mask=text_mask)
                else:
                    if loaded.is_moe:
                        assert isinstance(loaded.model, MoENewsLLM)
                        lang_out = loaded.model.language_pass(
                            ids_t, text_mask=text_mask, route_ids=route_t
                        )
                    else:
                        lang_out = loaded.model.language_pass(ids_t, text_mask=text_mask)

                lang_out_cpu = _lang_out_to_cpu(lang_out)
                for i, (aid_i, _, _) in enumerate(batch):
                    digests.append(
                        decode_digest(
                            aid_i,
                            lang_out_cpu,
                            asset_tickers=loaded.asset_tickers,
                            vocab_terms=loaded.vocab.terms,
                            cfg=loaded.cfg,
                            batch_index=i,
                        )
                    )

            written = write_article_digests(
                conn,
                name,
                version,
                digests,
                closed_vocab=closed_vocab,
                allowed_events=allowed_events,
            )
            conn.commit()
            total_written += written

            done = min(offset + len(id_chunk), len(pending))
            if done == len(pending) or (done // 2000) > (offset // 2000):
                log.info(
                    "backfill_digests_progress model=%s version=%d device=%s done=%d/%d written=%d",
                    name,
                    version,
                    loaded.device,
                    done,
                    len(pending),
                    total_written,
                )
        return total_written
    finally:
        del loaded
        _release_cuda_resources()
