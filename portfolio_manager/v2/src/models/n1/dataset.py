"""Dataset, deterministic hashed tokenization, and PIT extraction helpers for Model N1."""

from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np
import pandas as pd

from contracts.asof import filter_pit, slice_articles_pit
from contracts.validators import ContractViolationError, _to_utc_ts

N1_RAW_INPUT_KEYS: tuple[str, ...] = ("articles_since_last_run",)

PAD_TOKEN_ID = 0
CLS_TOKEN_ID = 1
SEP_TOKEN_ID = 2
EMPTY_TOKEN_ID = 3
FIRST_HASH_ID = 4

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:['/_.-][a-z0-9]+)*|[^\w\s]", re.IGNORECASE)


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
        return [s.strip() for s in (_clean_text(v) for v in val) if s]
    if hasattr(val, "tolist") and not isinstance(val, (str, bytes)):
        seq = val.tolist()
        if isinstance(seq, list):
            return [s.strip() for s in (_clean_text(v) for v in seq) if s]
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
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return ts.strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return ""


def normalize_article_text(
    headline: Any,
    body: Any,
    *,
    published_time: Any = None,
    symbols: Any = None,
    include_date: bool = True,
    include_symbols: bool = True,
) -> tuple[str, bool]:
    """Build text seen by N1 using strictly the article content, optional symbols, and UTC date.

    Returns ``(formatted_text, is_empty_content)`` where ``is_empty_content`` is True when
    both headline and body are blank/missing.
    """
    hl = _clean_text(headline)
    bd = _clean_text(body)
    is_empty = (not hl) and (not bd)

    parts: list[str] = []
    if include_date:
        date_str = _format_utc_date(published_time)
        if date_str:
            parts.append(date_str)
    if include_symbols:
        sym_list = _clean_symbols(symbols)
        if sym_list:
            parts.append(" ".join(sym_list[:8]))
    if hl:
        parts.append(hl)
    if bd:
        parts.append(bd)
    return " | ".join(parts), is_empty


def hash_token(token: str, vocab_size: int) -> int:
    """Deterministically hash a lowercased token into ``[FIRST_HASH_ID, vocab_size - 1]``."""
    if vocab_size <= FIRST_HASH_ID:
        raise ValueError(f"vocab_size must be > {FIRST_HASH_ID}, got {vocab_size}.")
    digest = hashlib.blake2b(token.lower().encode("utf-8"), digest_size=8).digest()
    bucket_count = vocab_size - FIRST_HASH_ID
    return FIRST_HASH_ID + (int.from_bytes(digest, "little") % bucket_count)


def tokenize_hashed_texts(
    texts: list[str],
    *,
    vocab_size: int = 1024,
    max_seq_len: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize texts into deterministic hashed token IDs and boolean attention masks.

    Index 0 is always ``CLS_TOKEN_ID`` and valid (`True`) so encoder attention never sees
    an all-masked sequence (avoiding NaN softmax outputs on empty articles).
    """
    if max_seq_len < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}.")
    n = len(texts)
    token_ids = np.full((n, max_seq_len), PAD_TOKEN_ID, dtype=np.int64)
    attn_mask = np.zeros((n, max_seq_len), dtype=bool)
    if n == 0:
        return token_ids, attn_mask

    max_content = max_seq_len - 2  # reserve [CLS] and [SEP]
    for i, raw in enumerate(texts):
        token_ids[i, 0] = CLS_TOKEN_ID
        attn_mask[i, 0] = True
        tokens = _TOKEN_RE.findall(raw or "")
        if not tokens:
            token_ids[i, 1] = EMPTY_TOKEN_ID
            attn_mask[i, 1] = True
            continue
        clipped = tokens[:max_content]
        for j, tok in enumerate(clipped, start=1):
            token_ids[i, j] = hash_token(tok, vocab_size)
            attn_mask[i, j] = True
        sep_pos = 1 + len(clipped)
        if sep_pos < max_seq_len:
            token_ids[i, sep_pos] = SEP_TOKEN_ID
            attn_mask[i, sep_pos] = True
    return token_ids, attn_mask


def articles_df_to_records(
    articles_df: pd.DataFrame | None,
    *,
    run_time: pd.Timestamp | str | None = None,
    include_date: bool = True,
    include_symbols: bool = True,
    reject_future: bool = True,
) -> tuple[list[str], list[str], np.ndarray]:
    """Extract ``(article_ids, texts, missing_flags)`` safely while checking PIT causality.

    Deliberately tolerates null/NaN headlines, bodies, and symbols (emitting ``missing_flag=1``
    when both headline and body are missing or the input sets ``missing_flag=1``) so missing
    content never crashes inference.
    """
    if articles_df is None or len(articles_df) == 0:
        return [], [], np.zeros((0,), dtype=np.int8)

    work = articles_df.copy()
    if run_time is not None and "known_time" in work.columns:
        rt = _to_utc_ts(run_time)
        work = filter_pit(work, rt, time_col="known_time", reject_future=reject_future)
        if work.empty:
            return [], [], np.zeros((0,), dtype=np.int8)

    if "article_id" not in work.columns:
        raise ContractViolationError("[articles] Missing required column 'article_id'.")

    article_ids: list[str] = []
    texts: list[str] = []
    missing_flags: list[int] = []

    has_hl = "headline" in work.columns
    has_bd = "body" in work.columns
    has_pub = "published_time" in work.columns
    has_sym = "symbols" in work.columns
    has_mf = "missing_flag" in work.columns

    for idx in range(len(work)):
        row = work.iloc[idx]
        aid = _clean_text(row["article_id"]) or f"__missing_id_{idx}"
        hl = row["headline"] if has_hl else None
        bd = row["body"] if has_bd else None
        pub = row["published_time"] if has_pub else None
        sym = row["symbols"] if has_sym else None
        txt, is_empty = normalize_article_text(
            hl,
            bd,
            published_time=pub,
            symbols=sym,
            include_date=include_date,
            include_symbols=include_symbols,
        )
        raw_mf = 0
        if has_mf:
            mf_val = row["missing_flag"]
            try:
                if pd.notna(mf_val) and int(mf_val) != 0:
                    raw_mf = 1
            except (TypeError, ValueError):
                raw_mf = 1
        article_ids.append(aid)
        texts.append(txt)
        missing_flags.append(1 if (is_empty or raw_mf == 1) else 0)

    return article_ids, texts, np.asarray(missing_flags, dtype=np.int8)


def extract_n1_raw_inputs(
    articles_df: pd.DataFrame,
    run_time: pd.Timestamp | str,
    config: dict[str, Any] | None = None,
    *,
    last_run_time: pd.Timestamp | str | None = None,
) -> dict[str, pd.DataFrame]:
    """Slice strictly causal articles known at or before ``run_time`` for Model N1."""
    rt = _to_utc_ts(run_time)
    inp = (config or {}).get("inputs", {})
    lookback_days = inp.get("lookback_days", 2)
    lookback = pd.Timedelta(days=float(lookback_days)) if lookback_days is not None else None
    sliced = slice_articles_pit(articles_df, rt, lookback=lookback, reject_future_rows=False)
    if last_run_time is not None and not sliced.empty:
        lrt = _to_utc_ts(last_run_time)
        sliced = sliced.loc[sliced["known_time"] > lrt].reset_index(drop=True)
    return {"articles_since_last_run": sliced}


def synthesize_fake_relevance_labels(articles_df: pd.DataFrame) -> np.ndarray:
    """Create deterministic synthetic relevance scores in [0, 1] for fake-data smoke tests only.

    Uses only article text/headline (zero price or future information).
    """
    high_terms = ("federal reserve", "cpi", "bitcoin", "etf", "rate", "liquidity", "nvidia")
    med_terms = ("oil", "copper", "solana", "unemployment", "sentiment", "revenue")
    scores = np.zeros((len(articles_df),), dtype=np.float32)
    for i in range(len(articles_df)):
        row = articles_df.iloc[i]
        txt = f"{_clean_text(row.get('headline', ''))} {_clean_text(row.get('body', ''))}".lower()
        if not txt.strip():
            scores[i] = 0.05
            continue
        score = 0.15
        for t in high_terms:
            if t in txt:
                score += 0.25
        for t in med_terms:
            if t in txt:
                score += 0.12
        # Add deterministic variation across distinct headlines/ids so memorization is non-trivial
        aid = _clean_text(row.get("article_id", str(i)))
        jitter = (hash_token(aid, 1004) - FIRST_HASH_ID) / 1000.0
        scores[i] = float(np.clip(score * 0.7 + 0.3 * jitter, 0.02, 0.98))
    return scores


def build_n1_dataset_from_tables(
    articles_df: pd.DataFrame,
    labels_df: pd.DataFrame | None,
    config: dict[str, Any],
    *,
    max_samples: int | None = None,
    max_label_end_time: pd.Timestamp | str | None = None,
    allow_synthetic_labels: bool = False,
) -> dict[str, Any]:
    """Build an N1 training dataset dict from ``articles`` and ``labels`` contract tables."""
    inp = config.get("inputs", {})
    include_date = bool(inp.get("include_date", True))
    include_symbols = bool(inp.get("include_symbols", True))
    label_name = str(config.get("label_name", "article_relevance"))

    work_articles = articles_df.copy()
    if not work_articles.empty and "known_time" in work_articles.columns:
        work_articles = work_articles.sort_values("known_time", ascending=True).reset_index(drop=True)

    rel_labels = pd.DataFrame()
    if labels_df is not None and not labels_df.empty and "label_name" in labels_df.columns:
        rel_labels = labels_df.loc[labels_df["label_name"] == label_name].copy()
        if max_label_end_time is not None and not rel_labels.empty:
            cutoff = _to_utc_ts(max_label_end_time)
            rel_labels = rel_labels.loc[rel_labels["label_end_time"] <= cutoff].copy()

    if not rel_labels.empty:
        # Strict PIT check: article must have been known at or before the label's run_time
        merged = rel_labels.merge(
            work_articles,
            left_on="asset_id",
            right_on="article_id",
            how="inner",
        )
        if "known_time" in merged.columns and "run_time" in merged.columns:
            merged = merged.loc[merged["known_time"] <= merged["run_time"]].copy()
        merged = merged.dropna(subset=["value"]).sort_values("known_time", ascending=True).reset_index(drop=True)
        if max_samples is not None:
            merged = merged.iloc[: int(max_samples)].reset_index(drop=True)
        article_ids, texts, missing_flags = articles_df_to_records(
            merged,
            include_date=include_date,
            include_symbols=include_symbols,
            reject_future=False,
        )
        targets = np.clip(merged["value"].to_numpy(dtype=np.float32), 0.0, 1.0)
        trained_through = (
            pd.Timestamp(merged["label_end_time"].max()).tz_convert("UTC")
            if (not merged.empty and "label_end_time" in merged.columns)
            else None
        )
    elif allow_synthetic_labels:
        subset = work_articles.iloc[: int(max_samples)].reset_index(drop=True) if max_samples is not None else work_articles
        article_ids, texts, missing_flags = articles_df_to_records(
            subset,
            include_date=include_date,
            include_symbols=include_symbols,
            reject_future=False,
        )
        targets = synthesize_fake_relevance_labels(subset)
        trained_through = (
            pd.Timestamp(subset["known_time"].max()).tz_convert("UTC")
            if (not subset.empty and "known_time" in subset.columns)
            else None
        )
    else:
        raise ValueError(
            f"No '{label_name}' rows found in labels table for N1 training. "
            "Pass allow_synthetic_labels=True only for fake-data smoke tests."
        )

    return {
        "article_ids": article_ids,
        "texts": texts,
        "missing_flags": missing_flags,
        "targets": targets,
        "trained_through": trained_through,
    }
