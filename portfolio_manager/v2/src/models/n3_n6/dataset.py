"""Dataset, PIT extraction, macro fusion, relevance-sorted packing, and label builders for N3-N6.

Rules enforced:
- Every join uses ``known_time <= run_time`` (never ``event_time`` alone).
- Macro series use ``first_published_only=True`` (never later revisions).
- Articles are sorted in descending N1 relevance order and truncated to fit the context window.
- Missing articles, missing N1/N2 scores, NaN macro values, and skipped markets never crash.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import yaml

from contracts.asof import asof_join_series, filter_pit
from contracts.validators import _to_utc_ts, validate_scores
from src.paths import CONFIGS_DIR

PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
MACRO_TOKEN_ID = 3
ART_TOKEN_ID = 4
EMPTY_TOKEN_ID = 5
FIRST_HASH_ID = 6

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:['/_.-][a-z0-9]+)*|[^\w\s]", re.IGNORECASE)

DEFAULT_MACRO_GROUPS: dict[str, tuple[str, ...]] = {
    "fomc": ("fomc_tone",),
    "cpi": ("us_cpi_yoy",),
    "sentiment_positioning": (
        "aaii_bull_bear",
        "fear_greed_index",
        "cftc_sp500_net_pos",
        "cftc_btc_net_pos",
        "consumer_sentiment_umich",
    ),
}

N3_N5_RAW_INPUT_KEYS: tuple[str, ...] = ("equity_articles", "fomc", "cpi", "sentiment_positioning")
N4_N6_RAW_INPUT_KEYS: tuple[str, ...] = ("crypto_articles", "fomc", "cpi", "sentiment_positioning")
N3_N6_SCORE_KEYS: tuple[str, ...] = ("N1", "N2")

CRYPTO_ETF_TRUST_TICKERS: frozenset[str] = frozenset(
    {"IBIT", "FBTC", "BITO", "ETHA", "GBTC", "ETHE", "ARKB", "BITB", "HODL", "BTCW"}
)
BARE_COIN_TICKERS: frozenset[str] = frozenset(
    {
        "BTC",
        "ETH",
        "SOL",
        "XRP",
        "DOGE",
        "ADA",
        "AVAX",
        "LINK",
        "DOT",
        "MATIC",
        "POL",
        "UNI",
        "AAVE",
        "ATOM",
        "LTC",
        "BCH",
        "NEAR",
        "APT",
        "ARB",
        "OP",
    }
)
_CRYPTO_HEADLINE_RE: re.Pattern[str] = re.compile(
    r"\b(?:bitcoin|ethereum|solana|crypto|cryptocurrency|cryptocurrencies|"
    r"stablecoin|blockchain|coinbase|microstrategy|altcoin|altcoins|defi)\b",
    flags=re.IGNORECASE,
)


def resolve_decider_threshold(config: Mapping[str, Any] | None, market: str) -> float:
    """Resolve market-specific N2 switch threshold (`decider_threshold_{market}`) with fallback."""
    if market not in ("equities", "crypto"):
        raise ValueError(f"Unsupported market '{market}'. Expected 'equities' or 'crypto'.")
    cfg = config or {}
    mkt_key = f"decider_threshold_{market}"
    if mkt_key in cfg and cfg[mkt_key] is not None:
        return float(cfg[mkt_key])
    return float(cfg.get("decider_threshold", 0.50))


def load_assets_universe(assets_yaml_path: str | None = None) -> dict[str, Any]:
    """Load frozen asset definitions from configs/assets.yaml."""
    path = CONFIGS_DIR / "assets.yaml" if assets_yaml_path is None else assets_yaml_path
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_model_assets(model_id: str, config: dict[str, Any] | None = None) -> list[str]:
    """Resolve ordered output asset IDs for N3, N4, N5, or N6."""
    universe = load_assets_universe()
    assets_cfg = (config or {}).get("assets", {})
    if model_id == "N3":
        return [str(assets_cfg.get("equity_benchmark") or universe["benchmarks"]["sp500"])]
    if model_id == "N4":
        return [str(assets_cfg.get("crypto_benchmark") or universe["crypto_core"][0])]
    if model_id == "N5":
        override = assets_cfg.get("sector_etfs")
        if override:
            return [str(x) for x in override]
        return [str(v) for v in universe["sector_etfs"].values()]
    if model_id == "N6":
        override = assets_cfg.get("approved_coins")
        if override:
            return [str(x) for x in override]
        return [str(x) for x in universe["crypto_core"]] + [str(x) for x in universe["crypto_alts_candidates"]]
    raise ValueError(f"Unsupported model_id '{model_id}' for N3-N6 universe resolution.")


def get_macro_groups(config: dict[str, Any] | None = None) -> dict[str, tuple[str, ...]]:
    """Return ordered macro group -> series field names mapping."""
    cfg_groups = ((config or {}).get("inputs") or {}).get("macro_groups")
    if not cfg_groups:
        return dict(DEFAULT_MACRO_GROUPS)
    return {
        "fomc": tuple(str(x) for x in cfg_groups.get("fomc", DEFAULT_MACRO_GROUPS["fomc"])),
        "cpi": tuple(str(x) for x in cfg_groups.get("cpi", DEFAULT_MACRO_GROUPS["cpi"])),
        "sentiment_positioning": tuple(
            str(x) for x in cfg_groups.get("sentiment_positioning", DEFAULT_MACRO_GROUPS["sentiment_positioning"])
        ),
    }


def get_flat_macro_fields(config: dict[str, Any] | None = None) -> tuple[str, ...]:
    groups = get_macro_groups(config)
    fields: list[str] = []
    for k in ("fomc", "cpi", "sentiment_positioning"):
        fields.extend(groups[k])
    return tuple(fields)


def _clean_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and np.isnan(val):
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    return str(val).strip()


def _clean_symbols(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        return [s for s in (_clean_text(v) for v in val) if s]
    if hasattr(val, "tolist") and not isinstance(val, (str, bytes)):
        seq = val.tolist()
        if isinstance(seq, list):
            return [s for s in (_clean_text(v) for v in seq) if s]
    txt = _clean_text(val)
    if not txt:
        return []
    return [tok.strip() for tok in txt.split(",") if tok.strip()]


def _format_utc_date(val: Any) -> str:
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
        ts = pd.Timestamp(val)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        return ts.strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return ""


def hash_token(token: str, vocab_size: int) -> int:
    """Deterministically hash a lowercased token into ``[FIRST_HASH_ID, vocab_size - 1]``."""
    if vocab_size <= FIRST_HASH_ID:
        raise ValueError(f"vocab_size must be > {FIRST_HASH_ID}, got {vocab_size}.")
    digest = hashlib.blake2b(token.lower().encode("utf-8"), digest_size=8).digest()
    return FIRST_HASH_ID + (int.from_bytes(digest, "little") % (vocab_size - FIRST_HASH_ID))


def encode_text_tokens(text: str, *, vocab_size: int = 1024, tokenizer: Any = None) -> list[int]:
    """Convert text to token IDs using an optional HF tokenizer or deterministic blake2b hashing."""
    if tokenizer is not None:
        ids = tokenizer.encode(text or "", add_special_tokens=False)
        return [int(i) for i in ids]
    toks = _TOKEN_RE.findall(text or "")
    return [hash_token(t, vocab_size) for t in toks]


def extract_macro_state(
    raw_inputs: dict[str, Any] | None,
    run_time: pd.Timestamp | str,
    config: dict[str, Any] | None = None,
    *,
    reject_future_rows: bool = False,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Extract ordered macro vector, 0/1 missing flags, and concise causal macro text prefix.

    Accepts each raw macro group (``fomc``, ``cpi``, ``sentiment_positioning``) as:
    - a ``SERIES_SCHEMA`` DataFrame (joined strictly PIT via ``asof_join_series`` with
      ``first_published_only=True``),
    - a mapping ``{field: float}``,
    - a scalar float (only when the group has 1 field), or
    - ``None`` / empty DataFrame (marks fields missing=1 without crashing).
    """
    rt = _to_utc_ts(run_time)
    groups = get_macro_groups(config)
    flat_fields = get_flat_macro_fields(config)
    vals = np.zeros((len(flat_fields),), dtype=np.float32)
    missing = np.ones((len(flat_fields),), dtype=np.float32)
    raw = raw_inputs or {}

    text_parts: list[str] = []
    offset = 0
    for grp_name in ("fomc", "cpi", "sentiment_positioning"):
        grp_fields = groups[grp_name]
        grp_data = raw.get(grp_name)
        resolved: dict[str, float] = {}

        if isinstance(grp_data, pd.DataFrame) and not grp_data.empty:
            if "field" in grp_data.columns and "value" in grp_data.columns:
                if "known_time" in grp_data.columns and "event_time" in grp_data.columns and "asset_id" in grp_data.columns:
                    # Group-specific asset_id match (typically "MACRO" or any matching row)
                    queries = pd.DataFrame(
                        {
                            "asset_id": ["MACRO"] * len(grp_fields),
                            "field": list(grp_fields),
                            "run_time": [rt] * len(grp_fields),
                        }
                    )
                    sub = grp_data.copy()
                    # Allow unit-test DataFrames that store macro fields under a different asset_id
                    if not (sub["asset_id"] == "MACRO").any():
                        sub = sub.copy()
                        sub["asset_id"] = "MACRO"
                    joined = asof_join_series(
                        queries,
                        sub,
                        reject_future_rows=reject_future_rows,
                        first_published_only=True,
                    )
                    for row in joined.itertuples(index=False):
                        if row.value is not None and pd.notna(row.value):
                            fv = float(row.value)
                            if np.isfinite(fv):
                                resolved[str(row.field)] = fv
                else:
                    sub = grp_data.copy()
                    if "known_time" in sub.columns:
                        sub = filter_pit(sub, rt, time_col="known_time", reject_future=reject_future_rows)
                    for fld in grp_fields:
                        m = sub.loc[sub["field"] == fld, "value"].dropna()
                        if not m.empty:
                            fv = float(m.iloc[-1])
                            if np.isfinite(fv):
                                resolved[fld] = fv
        elif isinstance(grp_data, dict):
            for fld in grp_fields:
                v = grp_data.get(fld)
                if v is not None:
                    try:
                        fv = float(v)
                        if np.isfinite(fv):
                            resolved[fld] = fv
                    except (TypeError, ValueError):
                        pass
        elif isinstance(grp_data, (int, float, np.number)) and len(grp_fields) == 1:
            fv = float(grp_data)
            if np.isfinite(fv):
                resolved[grp_fields[0]] = fv

        for j, fld in enumerate(grp_fields):
            if fld in resolved:
                vals[offset + j] = np.float32(resolved[fld])
                missing[offset + j] = 0.0
                text_parts.append(f"{fld}={resolved[fld]:.3g}")
            else:
                vals[offset + j] = 0.0
                missing[offset + j] = 1.0
                text_parts.append(f"{fld}=NA")
        offset += len(grp_fields)

    prefix = f"MACRO {rt.strftime('%Y-%m-%d')} " + " ".join(text_parts)
    return vals, missing, prefix


def lookup_n1_scores(
    n1_scores_df: pd.DataFrame | None,
    run_time: pd.Timestamp | str,
) -> dict[str, tuple[float, int]]:
    """Build strictly causal ``article_id -> (relevance [0,1], missing_flag)`` lookup."""
    rt = _to_utc_ts(run_time)
    lookup: dict[str, tuple[float, int]] = {}
    if n1_scores_df is None or len(n1_scores_df) == 0:
        return lookup

    sc = n1_scores_df.copy()
    if "model_id" in sc.columns:
        sc = sc.loc[sc["model_id"].astype(str) == "N1"]
    if "output_name" in sc.columns:
        sc = sc.loc[sc["output_name"].astype(str) == "relevance"]
    if sc.empty:
        return lookup
    if "run_time" in sc.columns:
        sc = filter_pit(sc, rt, time_col="run_time", reject_future=False)
    if "trained_through" in sc.columns and not sc.empty:
        tt = pd.to_datetime(sc["trained_through"], utc=True)
        sc = sc.loc[tt <= rt].copy()
    if sc.empty or "asset_id" not in sc.columns:
        return lookup

    if "run_time" in sc.columns:
        sc = sc.sort_values("run_time", ascending=True)
    for row in sc.itertuples(index=False):
        aid = str(getattr(row, "asset_id"))
        raw_val = getattr(row, "value", np.nan)
        raw_mf = getattr(row, "missing_flag", 0)
        try:
            mf_int = 1 if (pd.notna(raw_mf) and int(raw_mf) != 0) else 0
        except (TypeError, ValueError):
            mf_int = 1
        try:
            fval = float(raw_val)
        except (TypeError, ValueError):
            fval = float("nan")
        if not np.isfinite(fval):
            lookup[aid] = (0.0, 1)
        else:
            lookup[aid] = (float(np.clip(fval, 0.0, 1.0)), mf_int)
    return lookup


def lookup_n2_switch(
    n2_scores_df: pd.DataFrame | None,
    run_time: pd.Timestamp | str,
    *,
    market: str,
    threshold: float = 0.50,
) -> tuple[float, int, int]:
    """Extract N2 decider switch state: ``(prob, n2_missing_flag, market_skipped_flag)``.

    - ``market`` is ``"equities"`` (reads ``trade_equities_prob``) or ``"crypto"``
      (reads ``trade_crypto_prob``).
    - ``market_skipped_flag=1`` when N2 is present with ``missing_flag=0`` and ``prob < threshold``.
    - ``n2_missing_flag=1`` when N2 is absent, invalid/non-finite, or marked ``missing_flag=1``.
    """
    if market not in ("equities", "crypto"):
        raise ValueError(f"Unsupported market '{market}'. Expected 'equities' or 'crypto'.")
    target_out = "trade_equities_prob" if market == "equities" else "trade_crypto_prob"
    rt = _to_utc_ts(run_time)

    if n2_scores_df is None or len(n2_scores_df) == 0:
        return 0.0, 1, 0

    sc = n2_scores_df.copy()
    if "model_id" in sc.columns:
        sc = sc.loc[sc["model_id"].astype(str) == "N2"]
    if "output_name" in sc.columns:
        sc = sc.loc[sc["output_name"].astype(str) == target_out]
    if sc.empty:
        return 0.0, 1, 0
    if "run_time" in sc.columns:
        sc = filter_pit(sc, rt, time_col="run_time", reject_future=False)
    if "trained_through" in sc.columns and not sc.empty:
        tt = pd.to_datetime(sc["trained_through"], utc=True)
        sc = sc.loc[tt <= rt].copy()
    if sc.empty:
        return 0.0, 1, 0

    if "run_time" in sc.columns:
        sc = sc.sort_values("run_time", ascending=True)
    row = sc.iloc[-1]
    raw_mf = row.get("missing_flag", 0)
    try:
        mf_int = 1 if (pd.notna(raw_mf) and int(raw_mf) != 0) else 0
    except (TypeError, ValueError):
        mf_int = 1
    try:
        prob = float(row.get("value", np.nan))
    except (TypeError, ValueError):
        prob = float("nan")
    if not np.isfinite(prob) or mf_int == 1:
        return 0.0, 1, 0

    prob = float(np.clip(prob, 0.0, 1.0))
    skipped = 1 if prob < float(threshold) else 0
    return prob, 0, skipped


def sort_articles_by_n1_relevance(
    articles_df: pd.DataFrame | None,
    n1_scores_df: pd.DataFrame | None,
    run_time: pd.Timestamp | str,
    *,
    include_date: bool = True,
    include_symbols: bool = True,
    max_articles: int = 48,
    reject_future_articles: bool = True,
) -> list[dict[str, Any]]:
    """Return PIT-filtered articles sorted descending by N1 relevance score.

    Articles with valid N1 scores precede missing-N1 articles; ties break deterministically
    by ``known_time DESC`` then ``article_id ASC``.
    """
    if articles_df is None or len(articles_df) == 0:
        return []
    rt = _to_utc_ts(run_time)
    work = articles_df.copy()
    if "known_time" in work.columns:
        work = filter_pit(work, rt, time_col="known_time", reject_future=reject_future_articles)
        if work.empty:
            return []

    n1_lookup = lookup_n1_scores(n1_scores_df, rt)
    records: list[dict[str, Any]] = []
    for idx in range(len(work)):
        row = work.iloc[idx]
        aid = _clean_text(row.get("article_id")) or f"__missing_id_{idx}"
        hl = _clean_text(row.get("headline"))
        bd = _clean_text(row.get("body"))
        is_empty = (not hl) and (not bd)

        parts: list[str] = []
        if include_date:
            ds = _format_utc_date(row.get("published_time"))
            if ds:
                parts.append(ds)
        if include_symbols:
            syms = _clean_symbols(row.get("symbols"))
            if syms:
                parts.append(" ".join(syms[:6]))
        if hl:
            parts.append(hl)
        if bd:
            parts.append(bd)
        text = " | ".join(parts)

        row_mf = 0
        if "missing_flag" in work.columns:
            try:
                rv = row.get("missing_flag")
                row_mf = 1 if (pd.notna(rv) and int(rv) != 0) else 0
            except (TypeError, ValueError):
                row_mf = 1

        if aid in n1_lookup:
            rel_val, n1_mf = n1_lookup[aid]
        else:
            rel_val, n1_mf = 0.0, 1

        eff_missing = 1 if (is_empty or row_mf == 1 or n1_mf == 1) else 0
        known_ns = 0
        if "known_time" in work.columns:
            try:
                known_ns = int(_to_utc_ts(row.get("known_time")).value)
            except (TypeError, ValueError):
                known_ns = 0

        records.append(
            {
                "article_id": aid,
                "text": text,
                "rel_weight": float(rel_val) if eff_missing == 0 else 0.0,
                "n1_missing": int(n1_mf),
                "content_missing": int(is_empty or row_mf == 1),
                "has_valid_n1": 0 if (n1_mf == 1) else 1,
                "known_ns": known_ns,
            }
        )

    # Valid N1 scored articles first, highest relevance first, newest known_time tie-break
    records.sort(key=lambda r: (-r["has_valid_n1"], -r["rel_weight"], -r["known_ns"], r["article_id"]))
    if max_articles > 0:
        records = records[: int(max_articles)]
    return records


def pack_sample_for_llm(
    *,
    articles_df: pd.DataFrame | None,
    n1_scores_df: pd.DataFrame | None,
    n2_scores_df: pd.DataFrame | None,
    raw_macro_inputs: dict[str, Any] | None,
    run_time: pd.Timestamp | str,
    market: str,
    config: dict[str, Any],
    tokenizer: Any = None,
    reject_future_articles: bool = True,
    reject_future_macro: bool = False,
) -> dict[str, Any]:
    """Sort articles by N1 relevance, pack with macro prefix into fixed context window, emit token weights."""
    rt = _to_utc_ts(run_time)
    inp = config.get("inputs", {})
    arch = config.get("architecture", {})
    max_ctx = max(8, int(inp.get("max_context_tokens", arch.get("max_seq_len", 96))))
    max_macro_toks = max(2, min(int(inp.get("max_macro_tokens", 20)), max_ctx // 2))
    min_art_toks = max(2, int(inp.get("min_article_tokens", 8)))
    max_articles = max(1, int(inp.get("max_articles", 12)))
    vocab_size = int(arch.get("vocab_size", 1024))
    threshold = resolve_decider_threshold(config, market)

    macro_vec, macro_missing, macro_text = extract_macro_state(
        raw_macro_inputs,
        rt,
        config,
        reject_future_rows=reject_future_macro,
    )
    n2_prob, n2_missing, market_skipped = lookup_n2_switch(
        n2_scores_df,
        rt,
        market=market,
        threshold=threshold,
    )
    sorted_records = sort_articles_by_n1_relevance(
        articles_df,
        n1_scores_df,
        rt,
        include_date=bool(inp.get("include_date", True)),
        include_symbols=bool(inp.get("include_symbols", True)),
        max_articles=max_articles,
        reject_future_articles=reject_future_articles,
    )

    input_ids = np.full((max_ctx,), PAD_TOKEN_ID, dtype=np.int64)
    attn_mask = np.zeros((max_ctx,), dtype=bool)
    article_token_mask = np.zeros((max_ctx,), dtype=bool)
    token_weights = np.zeros((max_ctx,), dtype=np.float32)
    token_n1_missing = np.zeros((max_ctx,), dtype=np.float32)

    # Prefix: [BOS] [MACRO] <macro tokens...>
    cursor = 0
    if tokenizer is None:
        input_ids[cursor] = BOS_TOKEN_ID
        attn_mask[cursor] = True
        cursor += 1
        input_ids[cursor] = MACRO_TOKEN_ID
        attn_mask[cursor] = True
        cursor += 1

    macro_toks = encode_text_tokens(macro_text, vocab_size=vocab_size, tokenizer=tokenizer)
    macro_room = max(0, max_macro_toks - cursor)
    if macro_room > 0 and macro_toks:
        take = macro_toks[:macro_room]
        input_ids[cursor : cursor + len(take)] = np.asarray(take, dtype=np.int64)
        attn_mask[cursor : cursor + len(take)] = True
        cursor += len(take)

    # Reserve 1 trailing token for [EOS] in tiny_cpu mode
    content_end = max_ctx - (1 if tokenizer is None else 0)
    kept_ids: list[str] = []
    kept_count = 0
    dropped_count = 0

    for rec in sorted_records:
        remaining = content_end - cursor
        if remaining < min_art_toks:
            dropped_count += 1
            continue
        if rec["content_missing"] == 1:
            # Skip completely blank articles when counting valid article tokens
            dropped_count += 1
            continue
        art_toks = encode_text_tokens(rec["text"], vocab_size=vocab_size, tokenizer=tokenizer)
        if not art_toks:
            dropped_count += 1
            continue

        start_pos = cursor
        if tokenizer is None:
            input_ids[cursor] = ART_TOKEN_ID
            attn_mask[cursor] = True
            cursor += 1
            remaining -= 1
        take_n = min(len(art_toks), remaining)
        if take_n <= 0:
            cursor = start_pos
            dropped_count += 1
            continue

        input_ids[cursor : cursor + take_n] = np.asarray(art_toks[:take_n], dtype=np.int64)
        attn_mask[cursor : cursor + take_n] = True
        cursor += take_n

        # Mark all tokens of this article (including its [ART] marker) with N1 relevance weight
        article_token_mask[start_pos:cursor] = True
        token_weights[start_pos:cursor] = float(rec["rel_weight"])
        token_n1_missing[start_pos:cursor] = float(rec["n1_missing"])
        kept_ids.append(rec["article_id"])
        kept_count += 1

    if kept_count == 0 and tokenizer is None and cursor < content_end:
        input_ids[cursor] = EMPTY_TOKEN_ID
        attn_mask[cursor] = True
        cursor += 1

    if tokenizer is None and cursor < max_ctx:
        input_ids[cursor] = EOS_TOKEN_ID
        attn_mask[cursor] = True

    all_articles_missing = kept_count == 0
    return {
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "article_token_mask": article_token_mask,
        "token_weights": token_weights,
        "token_n1_missing": token_n1_missing,
        "macro_vec": macro_vec,
        "macro_missing": macro_missing,
        "n2_prob": float(n2_prob),
        "n2_missing": float(n2_missing),
        "market_skipped": float(market_skipped),
        "kept_article_ids": kept_ids,
        "n_articles_kept": int(kept_count),
        "n_articles_dropped": int(dropped_count),
        "all_articles_missing": bool(all_articles_missing),
    }


def collate_packed_samples(samples: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Stack a list of packed sample dicts into contiguous numpy batch arrays."""
    if not samples:
        raise ValueError("Cannot collate an empty list of N3-N6 samples.")
    return {
        "input_ids": np.stack([s["input_ids"] for s in samples], axis=0).astype(np.int64),
        "attention_mask": np.stack([s["attention_mask"] for s in samples], axis=0).astype(bool),
        "article_token_mask": np.stack([s["article_token_mask"] for s in samples], axis=0).astype(bool),
        "token_weights": np.stack([s["token_weights"] for s in samples], axis=0).astype(np.float32),
        "token_n1_missing": np.stack([s["token_n1_missing"] for s in samples], axis=0).astype(np.float32),
        "macro_vec": np.stack([s["macro_vec"] for s in samples], axis=0).astype(np.float32),
        "macro_missing": np.stack([s["macro_missing"] for s in samples], axis=0).astype(np.float32),
        "n2_prob": np.asarray([s["n2_prob"] for s in samples], dtype=np.float32),
        "n2_missing": np.asarray([s["n2_missing"] for s in samples], dtype=np.float32),
        "market_skipped": np.asarray([s["market_skipped"] for s in samples], dtype=np.float32),
        "all_articles_missing": np.asarray([1.0 if s["all_articles_missing"] else 0.0 for s in samples], dtype=np.float32),
    }


def filter_market_articles(
    articles_df: pd.DataFrame | None,
    *,
    market: str,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Partition articles into equity vs crypto streams while retaining macro/Fed articles in both."""
    if market not in ("equities", "crypto"):
        raise ValueError(f"Unsupported market '{market}'. Expected 'equities' or 'crypto'.")
    if articles_df is None or len(articles_df) == 0:
        return pd.DataFrame() if articles_df is None else articles_df.iloc[0:0].copy()

    universe = load_assets_universe()
    crypto_pair_set = {str(x).upper() for x in universe["crypto_core"]} | {
        str(x).upper() for x in universe["crypto_alts_candidates"]
    }
    dat_set = {str(x).upper() for x in universe["dat_stocks"]}
    bare_coins = BARE_COIN_TICKERS | {c.split("/")[0].upper() for c in crypto_pair_set}
    crypto_sym_set = crypto_pair_set | dat_set | CRYPTO_ETF_TRUST_TICKERS | bare_coins
    macro_sources = {
        str(s).lower()
        for s in (((config or {}).get("inputs") or {}).get("macro_article_sources") or ("fed", "fed_fomc", "gdelt"))
    } | {"fed", "fed_fomc"}

    n_rows = len(articles_df)
    raw_sources = articles_df["source"].tolist() if "source" in articles_df.columns else [""] * n_rows
    raw_symbols = articles_df["symbols"].tolist() if "symbols" in articles_df.columns else [None] * n_rows
    raw_headlines = articles_df["headline"].tolist() if "headline" in articles_df.columns else [""] * n_rows

    keep_mask: list[bool] = []
    is_eq_market = market == "equities"
    for raw_src, raw_sym, raw_hl in zip(raw_sources, raw_symbols, raw_headlines):
        src = _clean_text(raw_src).lower()
        syms = {s.upper() for s in _clean_symbols(raw_sym)}
        is_macro = (src in macro_sources) or (len(syms) == 0)
        if is_macro:
            keep_mask.append(True)
            continue

        has_usd_pair = bool(syms & crypto_pair_set) or any(s.endswith("/USD") for s in syms)
        if is_eq_market:
            pure_crypto_only = bool(syms) and all(
                (s in crypto_pair_set) or s.endswith("/USD") or (s in bare_coins) for s in syms
            )
            has_equity = bool(syms) and not pure_crypto_only
            keep_mask.append(has_equity or bool(syms & dat_set) or (not has_usd_pair and not pure_crypto_only))
        else:
            hl = _clean_text(raw_hl)
            has_crypto = (
                has_usd_pair
                or bool(syms & crypto_sym_set)
                or bool(hl and _CRYPTO_HEADLINE_RE.search(hl))
            )
            keep_mask.append(has_crypto)

    return articles_df.loc[keep_mask].reset_index(drop=True)


def extract_n3_n6_inputs(
    *,
    model_id: str,
    articles_df: pd.DataFrame,
    series_df: pd.DataFrame,
    upstream_scores_df: pd.DataFrame | None,
    run_time: pd.Timestamp | str,
    config: dict[str, Any] | None = None,
) -> tuple[dict[str, pd.DataFrame | None], dict[str, pd.DataFrame]]:
    """Slice strictly PIT ``(score_inputs, raw_inputs)`` matching WIRING_TABLE for N3-N6."""
    rt = _to_utc_ts(run_time)
    inp = (config or {}).get("inputs", {})
    lookback_days = float(inp.get("lookback_days", 2.0))
    market = "equities" if model_id in ("N3", "N5") else "crypto"
    art_key = "equity_articles" if market == "equities" else "crypto_articles"
    groups = get_macro_groups(config)

    pit_arts = filter_pit(articles_df, rt, time_col="known_time", reject_future=False)
    if not pit_arts.empty:
        pit_arts = pit_arts.loc[pit_arts["known_time"] >= rt - pd.Timedelta(days=lookback_days)].copy()
    market_arts = filter_market_articles(pit_arts, market=market, config=config)

    raw_inputs: dict[str, pd.DataFrame] = {art_key: market_arts}
    if series_df is not None and not series_df.empty:
        pit_series = filter_pit(series_df, rt, time_col="known_time", reject_future=False)
        for grp_name in ("fomc", "cpi", "sentiment_positioning"):
            flds = groups[grp_name]
            sub = pit_series.loc[pit_series["field"].isin(flds)].copy()
            raw_inputs[grp_name] = sub
    else:
        empty_s = pd.DataFrame(columns=["asset_id", "event_time", "known_time", "field", "value", "source"])
        for grp_name in ("fomc", "cpi", "sentiment_positioning"):
            raw_inputs[grp_name] = empty_s.copy()

    n1_sc: pd.DataFrame | None = None
    n2_sc: pd.DataFrame | None = None
    if upstream_scores_df is not None and not upstream_scores_df.empty:
        pit_sc = filter_pit(upstream_scores_df, rt, time_col="run_time", reject_future=False)
        n1_sc = pit_sc.loc[pit_sc["model_id"].astype(str) == "N1"].copy()
        n2_sc = pit_sc.loc[pit_sc["model_id"].astype(str) == "N2"].copy()

    return {"N1": n1_sc, "N2": n2_sc}, raw_inputs


def _build_close_matrix(series_df: pd.DataFrame, assets: list[str]) -> pd.DataFrame:
    """Pivot daily ``close_1d`` prices indexed by UTC ``event_time`` (no forward leakage)."""
    sub = series_df.loc[(series_df["field"] == "close_1d") & (series_df["asset_id"].isin(assets))].copy()
    if sub.empty:
        return pd.DataFrame(columns=assets)
    sub["event_time"] = pd.to_datetime(sub["event_time"], utc=True)
    sub = sub.sort_values(["event_time", "known_time"])
    piv = sub.pivot_table(index="event_time", columns="asset_id", values="value", aggfunc="last")
    return piv.sort_index()


def build_n3_n6_targets_from_series(
    model_id: str,
    series_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    max_label_end_time: pd.Timestamp | str | None = None,
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, pd.DatetimeIndex, list[str]]:
    """Build strictly future labels per docs/PLAN.md directly from daily closes in ``series_df``.

    Returns ``(run_times, targets, target_mask, label_end_times, asset_ids)``.
    Every ``label_end_time`` is strictly greater than its ``run_time``.
    """
    cfg = config or {}
    lbl_cfg = cfg.get("labels", {})
    min_vol = float(lbl_cfg.get("min_vol_floor", 0.0005))
    universe = load_assets_universe()
    assets = resolve_model_assets(model_id, cfg)
    end_cap = _to_utc_ts(max_label_end_time) if max_label_end_time is not None else None

    if model_id == "N3":
        spy = assets[0]
        h_days = int(lbl_cfg.get("n3_horizon_trading_days", 10))
        piv = _build_close_matrix(series_df, [spy])
        if spy not in piv.columns or len(piv) <= h_days:
            raise ValueError(f"Insufficient '{spy}' close_1d bars for N3 10-day return/vol labels.")
        px = piv[spy].dropna()
        idx = px.index
        arr = px.to_numpy(dtype=np.float64)
        daily_rets = np.diff(arr) / np.maximum(arr[:-1], 1e-12)

        rts, ys, ms, ends = [], [], [], []
        for i in range(len(idx) - h_days):
            end_ts = idx[i + h_days]
            if end_cap is not None and end_ts > end_cap:
                break
            ret_h = (arr[i + h_days] / max(arr[i], 1e-12)) - 1.0
            win_rets = daily_rets[i : i + h_days]
            vol_h = max(float(np.std(win_rets, ddof=1) * np.sqrt(h_days)), min_vol)
            rts.append(idx[i])
            ys.append([float(ret_h / vol_h)])
            ms.append([1.0])
            ends.append(end_ts)
        return (
            pd.DatetimeIndex(rts, tz="UTC"),
            np.asarray(ys, dtype=np.float32),
            np.asarray(ms, dtype=np.float32),
            pd.DatetimeIndex(ends, tz="UTC"),
            assets,
        )

    if model_id == "N4":
        btc = assets[0]
        h_cal = int(lbl_cfg.get("n4_horizon_calendar_days", 14))
        alts = [c for c in universe["crypto_alts_candidates"] if c != btc]
        core_non_btc = [c for c in universe["crypto_core"] if c != btc]
        piv = _build_close_matrix(series_df, [btc] + alts + core_non_btc)
        if btc not in piv.columns or len(piv) < 2:
            raise ValueError(f"Insufficient '{btc}' close_1d bars for N4 14-calendar-day alt-BTC labels.")
        idx = piv.index
        avail_alts = [c for c in alts if c in piv.columns]
        basket_cols = avail_alts if avail_alts else [c for c in core_non_btc if c in piv.columns]
        if not basket_cols:
            raise ValueError("No alt coin close_1d bars available for N4 basket label.")

        rts, ys, ms, ends = [], [], [], []
        for i, rt in enumerate(idx):
            target_end = rt + pd.Timedelta(days=h_cal)
            pos = int(idx.searchsorted(target_end, side="left"))
            if pos >= len(idx):
                break
            end_ts = idx[pos]
            if end_cap is not None and end_ts > end_cap:
                break
            btc_0 = piv[btc].iloc[i]
            btc_1 = piv[btc].iloc[pos]
            if pd.isna(btc_0) or pd.isna(btc_1) or btc_0 <= 0:
                continue
            btc_ret = (float(btc_1) / float(btc_0)) - 1.0
            alt_rets = []
            for ac in basket_cols:
                a0, a1 = piv[ac].iloc[i], piv[ac].iloc[pos]
                if pd.notna(a0) and pd.notna(a1) and a0 > 0:
                    alt_rets.append((float(a1) / float(a0)) - 1.0)
            if not alt_rets:
                continue
            rts.append(rt)
            ys.append([float(np.mean(alt_rets) - btc_ret)])
            ms.append([1.0])
            ends.append(end_ts)
        return (
            pd.DatetimeIndex(rts, tz="UTC"),
            np.asarray(ys, dtype=np.float32),
            np.asarray(ms, dtype=np.float32),
            pd.DatetimeIndex(ends, tz="UTC"),
            assets,
        )

    if model_id == "N5":
        h_days = int(lbl_cfg.get("n5_horizon_trading_days", 5))
        piv = _build_close_matrix(series_df, assets)
        if len(piv) <= h_days:
            raise ValueError("Insufficient sector ETF close_1d bars for N5 5-day return labels.")
        idx = piv.index
        rts, ys, ms, ends = [], [], [], []
        for i in range(len(idx) - h_days):
            end_ts = idx[i + h_days]
            if end_cap is not None and end_ts > end_cap:
                break
            row_y = np.zeros((len(assets),), dtype=np.float32)
            row_m = np.zeros((len(assets),), dtype=np.float32)
            for j, sym in enumerate(assets):
                if sym in piv.columns:
                    p0, p1 = piv[sym].iloc[i], piv[sym].iloc[i + h_days]
                    if pd.notna(p0) and pd.notna(p1) and p0 > 0:
                        row_y[j] = float((float(p1) / float(p0)) - 1.0)
                        row_m[j] = 1.0
            if row_m.sum() > 0:
                rts.append(idx[i])
                ys.append(row_y)
                ms.append(row_m)
                ends.append(end_ts)
        return (
            pd.DatetimeIndex(rts, tz="UTC"),
            np.asarray(ys, dtype=np.float32),
            np.asarray(ms, dtype=np.float32),
            pd.DatetimeIndex(ends, tz="UTC"),
            assets,
        )

    if model_id == "N6":
        h_cal = int(lbl_cfg.get("n6_horizon_calendar_days", 7))
        piv = _build_close_matrix(series_df, assets)
        if len(piv) < 2:
            raise ValueError("Insufficient coin close_1d bars for N6 7-calendar-day return labels.")
        idx = piv.index
        rts, ys, ms, ends = [], [], [], []
        for i, rt in enumerate(idx):
            target_end = rt + pd.Timedelta(days=h_cal)
            pos = int(idx.searchsorted(target_end, side="left"))
            if pos >= len(idx):
                break
            end_ts = idx[pos]
            if end_cap is not None and end_ts > end_cap:
                break
            row_y = np.zeros((len(assets),), dtype=np.float32)
            row_m = np.zeros((len(assets),), dtype=np.float32)
            for j, sym in enumerate(assets):
                if sym in piv.columns:
                    p0, p1 = piv[sym].iloc[i], piv[sym].iloc[pos]
                    if pd.notna(p0) and pd.notna(p1) and p0 > 0:
                        row_y[j] = float((float(p1) / float(p0)) - 1.0)
                        row_m[j] = 1.0
            if row_m.sum() > 0:
                rts.append(rt)
                ys.append(row_y)
                ms.append(row_m)
                ends.append(end_ts)
        return (
            pd.DatetimeIndex(rts, tz="UTC"),
            np.asarray(ys, dtype=np.float32),
            np.asarray(ms, dtype=np.float32),
            pd.DatetimeIndex(ends, tz="UTC"),
            assets,
        )

    raise ValueError(f"Unsupported model_id '{model_id}'.")


def build_n3_n6_dataset_from_tables(
    *,
    model_id: str,
    articles_df: pd.DataFrame,
    series_df: pd.DataFrame,
    upstream_scores_df: pd.DataFrame | None,
    config: dict[str, Any],
    tokenizer: Any = None,
    max_samples: int | None = None,
    max_label_end_time: pd.Timestamp | str | None = None,
    enforce_oof_gap: bool = True,
    allow_live_upstream: bool = False,
) -> dict[str, Any]:
    """Build strictly causal dataset dict for N3, N4, N5, or N6 from contract tables."""
    if upstream_scores_df is not None and not upstream_scores_df.empty and enforce_oof_gap:
        sub_up = upstream_scores_df.loc[upstream_scores_df["model_id"].isin(N3_N6_SCORE_KEYS)]
        if not sub_up.empty:
            validate_scores(sub_up, enforce_oof_gap=True, allow_live=allow_live_upstream)

    run_times, targets, target_mask, end_times, assets = build_n3_n6_targets_from_series(
        model_id,
        series_df,
        config,
        max_label_end_time=max_label_end_time,
    )
    if len(run_times) == 0:
        raise ValueError(f"No valid labeled timestamps produced for {model_id}.")

    if max_samples is not None and len(run_times) > int(max_samples):
        # Take evenly spaced or earliest samples; pick earliest chronological window for causality
        take_idx = np.arange(len(run_times) - int(max_samples), len(run_times))
        run_times = run_times[take_idx]
        targets = targets[take_idx]
        target_mask = target_mask[take_idx]
        end_times = end_times[take_idx]

    market = "equities" if model_id in ("N3", "N5") else "crypto"
    art_key = "equity_articles" if market == "equities" else "crypto_articles"

    samples: list[dict[str, Any]] = []
    for rt in run_times:
        sc_in, raw_in = extract_n3_n6_inputs(
            model_id=model_id,
            articles_df=articles_df,
            series_df=series_df,
            upstream_scores_df=upstream_scores_df,
            run_time=rt,
            config=config,
        )
        packed = pack_sample_for_llm(
            articles_df=raw_in[art_key],
            n1_scores_df=sc_in["N1"],
            n2_scores_df=sc_in["N2"],
            raw_macro_inputs={
                "fomc": raw_in["fomc"],
                "cpi": raw_in["cpi"],
                "sentiment_positioning": raw_in["sentiment_positioning"],
            },
            run_time=rt,
            market=market,
            config=config,
            tokenizer=tokenizer,
            reject_future_articles=True,
            reject_future_macro=False,
        )
        samples.append(packed)

    return {
        "model_id": model_id,
        "assets": assets,
        "run_times": list(run_times),
        "label_end_times": list(end_times),
        "samples": samples,
        "targets": targets,
        "target_mask": target_mask,
        "trained_through": pd.Timestamp(end_times.max()).tz_convert("UTC"),
    }
