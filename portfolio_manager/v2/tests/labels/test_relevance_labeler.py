"""Unit and output-contract tests for Wave 2 Task C7 price-blind relevance labeler."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from contracts.schemas import LABELS_COLUMNS, read_parquet
from contracts.validators import validate_labels
from src.labels.relevance_labeler import (
    build_audit_sample,
    label_articles_df,
    score_article,
    stratified_sample_articles,
    to_labels_schema_df,
)

V2_ROOT = Path(__file__).resolve().parents[2]


def test_price_blind_api_signature_and_source() -> None:
    sig = inspect.signature(score_article)
    assert tuple(sig.parameters.keys()) == (
        "headline",
        "body",
        "symbols",
        "source",
        "published_time",
    )
    src_text = (V2_ROOT / "src" / "labels" / "relevance_labeler.py").read_text(encoding="utf-8")
    forbidden_refs = ("d1_", "d2_", "d3_", "d4_", "d5_", "price_labels", "barrier_labels", "fill_labels")
    for tok in forbidden_refs:
        assert tok not in src_text, f"Forbidden price/market reference '{tok}' found in relevance_labeler.py"


def test_score_bounds_and_edge_cases() -> None:
    cases = [
        ("", None, [], "alpaca_news", None),
        ("   ", "", None, "gdelt", "2026-06-01T12:00:00Z"),
        ("Apple Reports Q1 2026 Financial Results", "Revenue rose 10% to $95 billion.", ["AAPL"], "alpaca_news", "2026-04-30T20:00:00Z"),
        ("Federal Reserve issues FOMC statement", "The Committee decided to raise the target range by 25 basis points.", ["MACRO", "SPY", "USD"], "fed_fomc", "2023-05-03T18:00:00Z"),
        ("3 Stocks to Retire Rich Before 2030", "Clickbait listicle.", ["AAPL"], "alpaca_news", "2026-04-30T14:00:00Z"),
    ]
    for hl, bd, syms, src, pt in cases:
        res = score_article(hl, bd, syms, src, pt)
        assert 0.0 <= res.score <= 1.0
        assert np.isfinite(res.score)
        assert res.tier in {"high", "medium", "low", "noise"}
        assert isinstance(res.rationale_tags, tuple)


def test_semantic_ordering_and_false_positive_guards() -> None:
    fomc = score_article(
        "Federal Reserve issues FOMC statement (2024-09-18 18:00 UTC)",
        "The Committee decided to lower the target range for the federal funds rate by 50 basis points to control inflation.",
        ["MACRO", "SPY", "USD"],
        "fed_fomc",
        "2024-09-18T18:00:00Z",
    )
    sp500_earn = score_article(
        "Chevron Reports First-Quarter 2026 Financial Results",
        "Chevron reported quarterly earnings of $4.2 billion and updated full-year capital guidance.",
        ["CVX"],
        "alpaca_news",
        "2026-04-30T12:00:00Z",
    )
    crypto_etf = score_article(
        "Morgan Stanley Launches First Major Wall Street Spot Bitcoin ETF",
        "Morgan Stanley launched its spot Bitcoin ETF after SEC approval.",
        ["MS"],
        "alpaca_news",
        "2026-04-30T13:00:00Z",
    )
    analyst = score_article(
        "Susquehanna Raises AMD Price Target to $375 Ahead of Q1 Earnings",
        "Susquehanna lifted its price target on Advanced Micro Devices.",
        ["AMD"],
        "alpaca_news",
        "2026-04-30T11:00:00Z",
    )
    schedule_notice = score_article(
        "PAR Technology Corporation Announces Release Date and Conference Call Information for 2026 First Quarter Financial Results",
        "PAR Technology will host a conference call on May 7.",
        ["PAR"],
        "alpaca_news",
        "2026-04-30T10:00:00Z",
    )
    clickbait = score_article(
        "3 Stocks to Buy Now to Retire Rich",
        "Motley Fool style listicle.",
        ["AAPL"],
        "alpaca_news",
        "2026-04-30T09:00:00Z",
    )
    pigeon = score_article(
        "Meet the English Pouter Pigeon : One of the tallest fancy pigeon breeds",
        None,
        ["MACRO"],
        "gdelt",
        "2026-10-06T12:00:00Z",
    )

    assert fomc.tier == "high" and fomc.score >= 0.90
    assert sp500_earn.tier == "high" and sp500_earn.score >= 0.75
    assert crypto_etf.tier == "high" and crypto_etf.score >= 0.75
    assert analyst.tier == "medium" and 0.40 <= analyst.score < 0.75
    assert schedule_notice.tier == "low" and schedule_notice.score < 0.40
    assert clickbait.tier == "noise" and clickbait.score < 0.20
    assert pigeon.tier == "noise" and pigeon.score < 0.20
    assert fomc.score > sp500_earn.score > analyst.score > schedule_notice.score > clickbait.score

    # False-positive guards
    sol_spa = score_article("SOL S.p.A. Dividend Ex-Date", "Italian industrial gas company dividend.", ["SOL"], "alpaca_news")
    assert "asset_crypto" not in sol_spa.rationale_tags
    assert sol_spa.tier in {"low", "noise"}

    spac_board = score_article(
        "Roman DBDR Acquisition Corp. II Appoints Randolph C. Read to Board of Directors",
        "Board appointment notice.",
        ["DRDB"],
        "alpaca_news",
    )
    assert "ma_transaction" not in spac_board.rationale_tags
    assert spac_board.tier == "low"

    crim_sanctions = score_article(
        "Leak of ambassador note could lead to criminal sanctions",
        None,
        ["MACRO"],
        "gdelt",
    )
    assert "geopol_supply_tariff_shock" not in crim_sanctions.rationale_tags
    assert crim_sanctions.tier == "noise"


def test_stratified_sample_and_labels_schema_on_synthetic() -> None:
    rows = []
    base_ts = pd.Timestamp("2026-01-01T00:00:00Z")
    for i in range(5):
        rows.append(
            {
                "article_id": f"fomc:{i}",
                "published_time": base_ts + pd.Timedelta(days=i),
                "known_time": base_ts + pd.Timedelta(days=i),
                "symbols": ["MACRO", "SPY", "USD"],
                "headline": f"Federal Reserve issues FOMC statement #{i}",
                "body": "The Committee decided to raise the target range.",
                "source": "fed_fomc",
            }
        )
    for i in range(40):
        rows.append(
            {
                "article_id": f"gdelt:{i}",
                "published_time": base_ts + pd.Timedelta(hours=i),
                "known_time": base_ts + pd.Timedelta(hours=i),
                "symbols": ["MACRO"],
                "headline": f"CPI inflation report #{i}" if i % 2 == 0 else f"Local town festival #{i}",
                "body": None,
                "source": "gdelt",
            }
        )
    for i in range(100):
        rows.append(
            {
                "article_id": f"alpaca:{i}",
                "published_time": base_ts + pd.Timedelta(minutes=i),
                "known_time": base_ts + pd.Timedelta(minutes=i),
                "symbols": ["NVDA"] if i % 3 == 0 else ["BTC/USD"] if i % 5 == 0 else ["ACME"],
                "headline": f"Company Reports Q1 2026 Financial Results #{i}",
                "body": "Reported revenue of $1.5 billion.",
                "source": "alpaca_news",
            }
        )
    df = pd.DataFrame(rows)
    sampled = stratified_sample_articles(df, total_n=60, seed=42)
    assert len(sampled) == 60
    assert sampled["article_id"].nunique() == 60
    assert (sampled["source"] == "fed_fomc").sum() == 5

    labeled = label_articles_df(sampled)
    labels_df = to_labels_schema_df(labeled)
    assert tuple(labels_df.columns) == LABELS_COLUMNS
    validate_labels(labels_df)

    audit = build_audit_sample(labeled, sample_n=20, seed=42)
    assert len(audit) == 20
    assert set(audit["article_id"]).issubset(set(labeled["article_id"]))


def test_real_output_parquets_meet_c7_contract() -> None:
    labels_path = V2_ROOT / "data" / "labels" / "relevance_labels.parquet"
    audit_path = V2_ROOT / "data" / "labels" / "relevance_audit_sample_500.parquet"
    if not labels_path.exists() or not audit_path.exists():
        pytest.skip("Real C7 label parquet outputs not present on disk.")

    labels_df = read_parquet(labels_path, table_name="labels")
    validate_labels(labels_df)
    assert len(labels_df) == 5000
    assert int(labels_df.isna().sum().sum()) == 0
    assert not labels_df["asset_id"].duplicated().any()
    assert (labels_df["label_name"] == "article_relevance").all()
    assert ((labels_df["value"] >= 0.0) & (labels_df["value"] <= 1.0)).all()
    assert (labels_df["label_end_time"] == labels_df["run_time"] + pd.Timedelta(seconds=1)).all()
    # All 91 FOMC statements must be included
    fomc_ids = labels_df["asset_id"].str.startswith("fed_fomc:")
    assert int(fomc_ids.sum()) == 91

    audit_df = pd.read_parquet(audit_path)
    assert len(audit_df) == 500
    assert not audit_df["article_id"].duplicated().any()
    required_audit_cols = {
        "article_id",
        "headline",
        "body_snippet",
        "symbols",
        "source",
        "published_time",
        "known_time",
        "rater1_score",
        "rater1_tier",
    }
    assert required_audit_cols.issubset(set(audit_df.columns))
    assert set(audit_df["article_id"]).issubset(set(labels_df["asset_id"]))
    assert set(audit_df["source"].unique()) == {"alpaca_news", "fed_fomc", "gdelt"}
    assert ((audit_df["rater1_score"] >= 0.0) & (audit_df["rater1_score"] <= 1.0)).all()
