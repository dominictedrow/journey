"""Dataset, N1-score alignment, label builders, and PIT extraction for Model N2."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from contracts.asof import filter_pit, slice_articles_pit
from contracts.validators import _to_utc_ts, validate_scores
from src.models.n1.dataset import articles_df_to_records, tokenize_hashed_texts

N2_RAW_INPUT_KEYS: tuple[str, ...] = ("filtered_articles",)
N2_SCORE_KEYS: tuple[str, ...] = ("N1",)


def build_decider_labels(
    sp500_scaled_5d: float | np.ndarray,
    btc_scaled_7d: float | np.ndarray,
    *,
    cutoff: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Build binary N2 targets per docs/PLAN.md.

    - Equities: 1 if ``|S&P scaled 5-trading-day move| > cutoff`` (either direction).
    - Crypto:   1 if ``BTC scaled 7-calendar-day move > cutoff`` (upside only; long-only crypto).
    """
    eq = (np.abs(np.asarray(sp500_scaled_5d, dtype=np.float64)) > cutoff).astype(np.float32)
    cr = (np.asarray(btc_scaled_7d, dtype=np.float64) > cutoff).astype(np.float32)
    return eq, cr


def decide_market_regime(
    trade_equities_prob: float,
    trade_crypto_prob: float,
    *,
    threshold: float = 0.50,
) -> str:
    """Map N2's two probabilities to ``both``, ``equities``, ``crypto``, or ``none``."""
    eq_on = float(trade_equities_prob) >= threshold
    cr_on = float(trade_crypto_prob) >= threshold
    if eq_on and cr_on:
        return "both"
    if eq_on:
        return "equities"
    if cr_on:
        return "crypto"
    return "none"


def align_articles_and_n1_scores(
    articles_df: pd.DataFrame | None,
    n1_scores_df: pd.DataFrame | None,
    run_time: pd.Timestamp | str,
    *,
    include_date: bool = True,
    include_symbols: bool = True,
    max_articles: int = 64,
    lookback_days: float = 2.0,
    reject_future_articles: bool = True,
) -> dict[str, Any]:
    """Align chronologically ordered articles with N1's relevance scores strictly PIT.

    Never crashes on empty articles, missing N1 scores, ``missing_flag=1`` rows, or NaN/Inf
    values. Returns a dict containing ordered texts, clamped relevance weights, 0/1 missing
    N1 flags, causal ages in days, and window-level ``all_missing`` indicator.
    """
    rt = _to_utc_ts(run_time)
    empty_res: dict[str, Any] = {
        "article_ids": [],
        "texts": [],
        "rel_weights": np.zeros((0,), dtype=np.float32),
        "n1_missing_flags": np.zeros((0,), dtype=np.float32),
        "time_deltas": np.zeros((0,), dtype=np.float32),
        "window_missing": True,
        "all_n1_missing": True,
    }
    if articles_df is None or len(articles_df) == 0:
        return empty_res

    work = articles_df.copy()
    if "known_time" in work.columns:
        work = filter_pit(work, rt, time_col="known_time", reject_future=reject_future_articles)
        if work.empty:
            return empty_res

    # Strict chronological ordering for causal cross-article Transformer
    sort_cols = [c for c in ("known_time", "published_time", "article_id") if c in work.columns]
    if sort_cols:
        work = work.sort_values(sort_cols, ascending=True).reset_index(drop=True)
    else:
        work = work.reset_index(drop=True)

    # Retain the most recent `max_articles` while keeping chronological order
    if max_articles > 0 and len(work) > max_articles:
        work = work.iloc[-max_articles:].reset_index(drop=True)

    article_ids, texts, content_missing = articles_df_to_records(
        work,
        run_time=rt,
        include_date=include_date,
        include_symbols=include_symbols,
        reject_future=reject_future_articles,
    )
    if len(article_ids) == 0:
        return empty_res

    # Build lookup of latest causal N1 relevance score per article_id
    n1_lookup: dict[str, tuple[float, int]] = {}
    if n1_scores_df is not None and len(n1_scores_df) > 0:
        sc = n1_scores_df.copy()
        if "model_id" in sc.columns:
            sc = sc.loc[sc["model_id"].astype(str) == "N1"]
        if "output_name" in sc.columns:
            sc = sc.loc[sc["output_name"].astype(str) == "relevance"]
        if "run_time" in sc.columns and not sc.empty:
            sc = filter_pit(sc, rt, time_col="run_time", reject_future=False)
        if "trained_through" in sc.columns and not sc.empty:
            tt_ser = pd.to_datetime(sc["trained_through"], utc=True)
            sc = sc.loc[tt_ser <= rt].copy()
        if not sc.empty and "asset_id" in sc.columns:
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
                    n1_lookup[aid] = (0.0, 1)
                else:
                    n1_lookup[aid] = (float(np.clip(fval, 0.0, 1.0)), mf_int)

    n = len(article_ids)
    rel_weights = np.zeros((n,), dtype=np.float32)
    n1_missing_flags = np.ones((n,), dtype=np.float32)
    time_deltas = np.zeros((n,), dtype=np.float32)
    norm_days = max(float(lookback_days), 1.0)

    has_known = "known_time" in work.columns
    for i, aid in enumerate(article_ids):
        if aid in n1_lookup:
            val, mf = n1_lookup[aid]
            if mf == 0 and int(content_missing[i]) == 0:
                rel_weights[i] = val
                n1_missing_flags[i] = 0.0
            else:
                rel_weights[i] = val
                n1_missing_flags[i] = 1.0
        else:
            rel_weights[i] = 0.0
            n1_missing_flags[i] = 1.0

        if has_known:
            kt = work.iloc[i]["known_time"]
            try:
                kt_ts = _to_utc_ts(kt)
                age_days = max(0.0, (rt - kt_ts).total_seconds() / 86400.0)
                time_deltas[i] = float(np.clip(age_days / norm_days, 0.0, 1.0))
            except (TypeError, ValueError):
                time_deltas[i] = 0.0

    all_n1_missing = bool((n1_missing_flags > 0.5).all())
    all_content_missing = bool((content_missing == 1).all())
    return {
        "article_ids": article_ids,
        "texts": texts,
        "rel_weights": rel_weights,
        "n1_missing_flags": n1_missing_flags,
        "time_deltas": time_deltas,
        "window_missing": bool(all_n1_missing or all_content_missing),
        "all_n1_missing": all_n1_missing,
    }


def collate_n2_windows(
    windows: list[dict[str, Any]],
    *,
    max_articles: int,
    max_seq_len: int,
    vocab_size: int,
    tokenizer: Any = None,
) -> dict[str, np.ndarray]:
    """Pack a batch of aligned N2 windows into padded arrays for hierarchical encoding."""
    bsz = len(windows)
    m_cap = max(1, int(max_articles))
    seq_len = max(2, int(max_seq_len))

    token_ids = np.zeros((bsz, m_cap, seq_len), dtype=np.int64)
    # Default position 0 valid so unused article slots don't trigger NaN in article encoder.
    attn_mask = np.zeros((bsz, m_cap, seq_len), dtype=bool)
    attn_mask[:, :, 0] = True
    article_mask = np.zeros((bsz, m_cap), dtype=bool)
    rel_weights = np.zeros((bsz, m_cap), dtype=np.float32)
    n1_missing = np.ones((bsz, m_cap), dtype=np.float32)
    time_deltas = np.zeros((bsz, m_cap), dtype=np.float32)

    all_texts: list[str] = []
    locations: list[tuple[int, int]] = []
    for b, win in enumerate(windows):
        texts = list(win.get("texts", []))[:m_cap]
        k = len(texts)
        if k == 0:
            continue
        rw = np.asarray(win.get("rel_weights", np.zeros((k,))), dtype=np.float32)[:k]
        mf = np.asarray(win.get("n1_missing_flags", np.ones((k,))), dtype=np.float32)[:k]
        td = np.asarray(win.get("time_deltas", np.zeros((k,))), dtype=np.float32)[:k]

        article_mask[b, :k] = True
        rel_weights[b, :k] = np.clip(np.nan_to_num(rw, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        n1_missing[b, :k] = np.clip(np.nan_to_num(mf, nan=1.0, posinf=1.0, neginf=1.0), 0.0, 1.0)
        time_deltas[b, :k] = np.clip(np.nan_to_num(td, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        for j, txt in enumerate(texts):
            all_texts.append(txt)
            locations.append((b, j))

    if all_texts:
        if tokenizer is not None:
            enc = tokenizer(
                all_texts,
                padding="max_length",
                truncation=True,
                max_length=seq_len,
                return_tensors="np",
            )
            ids_flat = np.asarray(enc["input_ids"], dtype=np.int64)
            mask_flat = np.asarray(enc["attention_mask"], dtype=bool)
        else:
            ids_flat, mask_flat = tokenize_hashed_texts(
                all_texts,
                vocab_size=vocab_size,
                max_seq_len=seq_len,
            )
        for idx, (b, j) in enumerate(locations):
            token_ids[b, j] = ids_flat[idx]
            attn_mask[b, j] = mask_flat[idx]

    return {
        "input_ids": token_ids,
        "attention_mask": attn_mask,
        "article_mask": article_mask,
        "rel_weights": rel_weights,
        "n1_missing": n1_missing,
        "time_deltas": time_deltas,
    }


def extract_n2_inputs(
    articles_df: pd.DataFrame,
    n1_scores_df: pd.DataFrame | None,
    run_time: pd.Timestamp | str,
    config: dict[str, Any] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Slice strictly causal ``(score_inputs, raw_inputs)`` for Model N2 at ``run_time``."""
    rt = _to_utc_ts(run_time)
    inp = (config or {}).get("inputs", {})
    lookback_days = float(inp.get("lookback_days", 2.0))
    filtered = slice_articles_pit(
        articles_df,
        rt,
        lookback=pd.Timedelta(days=lookback_days),
        reject_future_rows=False,
    )
    if n1_scores_df is not None and not n1_scores_df.empty:
        sc = n1_scores_df.loc[
            (n1_scores_df["model_id"].astype(str) == "N1")
            & (n1_scores_df["output_name"].astype(str) == "relevance")
        ].copy()
        sc = filter_pit(sc, rt, time_col="run_time", reject_future=False)
    else:
        sc = None
    return {"N1": sc}, {"filtered_articles": filtered}


def build_n2_dataset_from_tables(
    articles_df: pd.DataFrame,
    n1_scores_df: pd.DataFrame | None,
    labels_df: pd.DataFrame,
    config: dict[str, Any],
    *,
    max_samples: int | None = None,
    max_label_end_time: pd.Timestamp | str | None = None,
    enforce_oof_gap: bool = True,
    allow_live_n1: bool = False,
) -> dict[str, Any]:
    """Build an N2 training dataset from ``articles``, OOF ``N1`` scores, and ``labels`` tables."""
    if n1_scores_df is not None and not n1_scores_df.empty and enforce_oof_gap:
        n1_only = n1_scores_df.loc[n1_scores_df["model_id"].astype(str) == "N1"]
        if not n1_only.empty:
            validate_scores(n1_only, enforce_oof_gap=True, allow_live=allow_live_n1)

    eq_asset = str(config.get("equities_asset_id", "SPY"))
    cr_asset = str(config.get("crypto_asset_id", "BTC/USD"))
    eq_label_name = str(config.get("equities_label_name", "scaled_5d_return"))
    cr_label_name = str(config.get("crypto_label_name", "scaled_7d_return"))
    cutoff = float(config.get("decider_cutoff_vol_units", 0.25))

    inp = config.get("inputs", {})
    include_date = bool(inp.get("include_date", True))
    include_symbols = bool(inp.get("include_symbols", True))
    max_articles = int(inp.get("max_articles", 64))
    lookback_days = float(inp.get("lookback_days", 2.0))

    eq_df = labels_df.loc[
        (labels_df["asset_id"] == eq_asset) & (labels_df["label_name"] == eq_label_name)
    ].copy()
    cr_df = labels_df.loc[
        (labels_df["asset_id"] == cr_asset) & (labels_df["label_name"] == cr_label_name)
    ].copy()
    if max_label_end_time is not None:
        end_cap = _to_utc_ts(max_label_end_time)
        eq_df = eq_df.loc[eq_df["label_end_time"] <= end_cap].copy()
        cr_df = cr_df.loc[cr_df["label_end_time"] <= end_cap].copy()

    eq_df = eq_df.rename(columns={"value": "eq_val", "label_end_time": "eq_end"})[["run_time", "eq_val", "eq_end"]]
    cr_df = cr_df.rename(columns={"value": "cr_val", "label_end_time": "cr_end"})[["run_time", "cr_val", "cr_end"]]
    joined = eq_df.merge(cr_df, on="run_time", how="inner").dropna(subset=["eq_val", "cr_val"])
    joined = joined.sort_values("run_time", ascending=True).reset_index(drop=True)
    if max_samples is not None:
        joined = joined.iloc[: int(max_samples)].reset_index(drop=True)

    if joined.empty:
        raise ValueError(
            f"No overlapping ({eq_asset}:{eq_label_name}, {cr_asset}:{cr_label_name}) rows found for N2."
        )

    eq_targets, cr_targets = build_decider_labels(
        joined["eq_val"].to_numpy(),
        joined["cr_val"].to_numpy(),
        cutoff=cutoff,
    )
    targets = np.stack([eq_targets, cr_targets], axis=-1).astype(np.float32)

    windows: list[dict[str, Any]] = []
    run_times: list[pd.Timestamp] = []
    for row in joined.itertuples(index=False):
        rt = _to_utc_ts(row.run_time)
        sc_in, raw_in = extract_n2_inputs(articles_df, n1_scores_df, rt, config)
        win = align_articles_and_n1_scores(
            raw_in["filtered_articles"],
            sc_in["N1"],
            rt,
            include_date=include_date,
            include_symbols=include_symbols,
            max_articles=max_articles,
            lookback_days=lookback_days,
            reject_future_articles=False,
        )
        windows.append(win)
        run_times.append(rt)

    max_end = max(
        pd.Timestamp(joined["eq_end"].max()).tz_convert("UTC"),
        pd.Timestamp(joined["cr_end"].max()).tz_convert("UTC"),
    )
    return {
        "windows": windows,
        "targets": targets,
        "run_times": run_times,
        "trained_through": max_end,
    }
