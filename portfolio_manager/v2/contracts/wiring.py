"""Frozen Wiring Table for all 21 models in Portfolio Manager v2.

Matches docs/PLAN.md "Wiring table" verbatim. An input not listed here is a contract violation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    name: str
    group: str
    stage: int
    upstream_scores: tuple[str, ...]
    raw_inputs: tuple[str, ...]
    output_names: tuple[str, ...]
    purge_gap_trading_days: int = 10


TRACKER_SET_RAW: tuple[str, ...] = (
    "volume",
    "earnings",
    "interest_rate_movement",
    "global_liquidity",
)

FULL_MACRO_SET_RAW: tuple[str, ...] = (
    "dollar_value",
    "interest_rate_movement",
    "real_estate",
    "etf_positioning",
    "crypto_performance",
    "earnings",
    "dat_prices",
    "move_index",
    "sentiment_positioning",
    "sofr",
    "inflation",
    "global_liquidity",
    "fomc",
    "cpi",
    "unemployment",
    "foreign_cb_sentiment_and_rates",
)


WIRING_TABLE: dict[str, ModelSpec] = {
    # News branch
    "N1": ModelSpec(
        model_id="N1",
        name="News filter",
        group="news",
        stage=1,
        upstream_scores=(),
        raw_inputs=("articles_since_last_run",),
        output_names=("relevance",),
    ),
    "N2": ModelSpec(
        model_id="N2",
        name="Market decider",
        group="news",
        stage=2,
        upstream_scores=("N1",),
        raw_inputs=("filtered_articles",),
        output_names=("trade_equities_prob", "trade_crypto_prob"),
    ),
    "N3": ModelSpec(
        model_id="N3",
        name="Equity risk LLM",
        group="news",
        stage=2,
        upstream_scores=("N1", "N2"),
        raw_inputs=("equity_articles", "fomc", "cpi", "sentiment_positioning"),
        output_names=("equity_risk_on",),
    ),
    "N4": ModelSpec(
        model_id="N4",
        name="Crypto risk LLM",
        group="news",
        stage=2,
        upstream_scores=("N1", "N2"),
        raw_inputs=("crypto_articles", "fomc", "cpi", "sentiment_positioning"),
        output_names=("crypto_risk_on",),
    ),
    "N5": ModelSpec(
        model_id="N5",
        name="Sector increase LLM",
        group="news",
        stage=2,
        upstream_scores=("N1", "N2"),
        raw_inputs=("equity_articles", "fomc", "cpi", "sentiment_positioning"),
        output_names=("sector_projected_return",),
    ),
    "N6": ModelSpec(
        model_id="N6",
        name="Coin increase LLM",
        group="news",
        stage=2,
        upstream_scores=("N1", "N2"),
        raw_inputs=("crypto_articles", "fomc", "cpi", "sentiment_positioning"),
        output_names=("coin_projected_return",),
    ),
    # Price 1: market trackers
    "P1": ModelSpec(
        model_id="P1",
        name="S&P tracker",
        group="price1",
        stage=1,
        upstream_scores=(),
        raw_inputs=("spy_candles", "commodity_changes", "crypto_changes", *TRACKER_SET_RAW),
        output_names=("sp500_score",),
    ),
    "P2": ModelSpec(
        model_id="P2",
        name="International tracker",
        group="price1",
        stage=2,
        upstream_scores=("P1",),
        raw_inputs=(
            "intl_etf_candles",
            "sp500_change",
            "commodity_changes",
            "crypto_changes",
            *TRACKER_SET_RAW,
        ),
        output_names=("intl_etf_score",),
    ),
    "P3": ModelSpec(
        model_id="P3",
        name="Crypto tracker",
        group="price1",
        stage=2,
        upstream_scores=("P1", "P2"),
        raw_inputs=(
            "crypto_core_candles",
            "sp500_change",
            "intl_changes",
            "commodity_changes",
            *TRACKER_SET_RAW,
        ),
        output_names=("crypto_market_score",),
    ),
    "P4": ModelSpec(
        model_id="P4",
        name="Commodity tracker",
        group="price1",
        stage=2,
        upstream_scores=("P1", "P3"),
        raw_inputs=(
            "commodity_candles",
            "sp500_change",
            "crypto_changes",
            "intl_changes",
            *TRACKER_SET_RAW,
        ),
        output_names=("commodity_score", "commodity_market_score"),
    ),
    "P5": ModelSpec(
        model_id="P5",
        name="Fat cap tracker",
        group="price1",
        stage=2,
        upstream_scores=("P1", "P2", "P4"),
        raw_inputs=(
            "fat_cap_candles",
            "sp500_change",
            "intl_changes",
            "commodity_changes",
            *TRACKER_SET_RAW,
        ),
        output_names=("fat_cap_score",),
    ),
    # Macro branch
    "X1": ModelSpec(
        model_id="X1",
        name="Crypto risk score",
        group="macro",
        stage=1,
        upstream_scores=(),
        raw_inputs=(
            "dollar_value",
            "move_index",
            "crypto_performance",
            "etf_positioning",
            "commodity_changes",
            "inflation",
            "unemployment",
            "global_liquidity",
            "foreign_cb_sentiment_and_rates",
        ),
        output_names=("crypto_macro_risk",),
        purge_gap_trading_days=20,
    ),
    "X2": ModelSpec(
        model_id="X2",
        name="Consumer well-being",
        group="macro",
        stage=1,
        upstream_scores=(),
        raw_inputs=(
            "dollar_value",
            "sofr",
            "inflation",
            "global_liquidity",
            "real_estate",
            "unemployment",
            "interest_rate_movement",
            "sentiment_positioning",
        ),
        output_names=("consumer_wellbeing",),
    ),
    "X3": ModelSpec(
        model_id="X3",
        name="Global health score",
        group="macro",
        stage=3,
        upstream_scores=("P2",),
        raw_inputs=FULL_MACRO_SET_RAW,
        output_names=("global_health_1", "global_health_2", "global_health_3", "global_health_4"),
    ),
    "X4": ModelSpec(
        model_id="X4",
        name="GDP projection",
        group="macro",
        stage=3,
        upstream_scores=("X3",),
        raw_inputs=FULL_MACRO_SET_RAW,
        output_names=("gdp_projection",),
    ),
    # Final: pick and size
    "F1": ModelSpec(
        model_id="F1",
        name="Asset decision",
        group="final",
        stage=4,
        upstream_scores=(
            "N1", "N2", "N3", "N4", "N5", "N6",
            "P1", "P2", "P3", "P4", "P5",
            "X1", "X2", "X3", "X4",
        ),
        raw_inputs=("asset_features", "sp500_change", "portfolio_status"),
        output_names=("rank_score",),
    ),
    "F2": ModelSpec(
        model_id="F2",
        name="Investment amount",
        group="final",
        stage=4,
        upstream_scores=(
            "N1", "N2", "N3", "N4", "N5", "N6",
            "P1", "P2", "P3", "P4", "P5",
            "X1", "X2", "X3", "X4",
            "F1",
        ),
        raw_inputs=("sp500_change", "cash", "open_positions"),
        output_names=("target_dollars",),
    ),
    # Price 2: price each order
    "O1": ModelSpec(
        model_id="O1",
        name="Chart history",
        group="price2",
        stage=5,
        upstream_scores=("F1", "N3", "N4", "P1", "P2", "P3", "P4", "P5", "X1", "X2", "X3"),
        raw_inputs=("asset_candles",),
        output_names=("prob_bullish", "prob_bearish", "prob_neutral"),
    ),
    "O2": ModelSpec(
        model_id="O2",
        name="Order book tracker",
        group="price2",
        stage=5,
        upstream_scores=("F1", "O1", "N3", "N4", "P1", "P2", "P3", "P4", "P5", "X1"),
        raw_inputs=("recent_order_book",),
        output_names=("fill_prob_best", "optimal_limit_price"),
    ),
    "O3": ModelSpec(
        model_id="O3",
        name="Trajectory generator",
        group="price2",
        stage=5,
        upstream_scores=("F1", "O1", "N3", "N4", "P1", "P2", "P3", "P4", "P5", "X1"),
        raw_inputs=("asset_candles", "recent_order_book"),
        output_names=("path_p10", "path_p50", "path_p90", "path_vol"),
    ),
    "O4": ModelSpec(
        model_id="O4",
        name="Combined verdict",
        group="price2",
        stage=6,
        upstream_scores=("O1", "O2", "O3"),
        raw_inputs=(),
        output_names=("entry_price", "take_profit_price", "stop_loss_price"),
    ),
}

EXECUTION_ORDER: tuple[str, ...] = (
    "N1", "N2", "N3", "N4", "N5", "N6",
    "P1", "P2", "P3", "P4", "P5",
    "X1", "X2", "X3", "X4",
    "F1", "F2",
    "O1", "O2", "O3", "O4",
)


def validate_wiring_inputs(
    model_id: str,
    score_models: Iterable[str],
    raw_input_keys: Iterable[str],
    *,
    strict_required: bool = False,
) -> None:
    """Validate that a model receives ONLY inputs permitted by the frozen Wiring Table."""
    if model_id not in WIRING_TABLE:
        raise ValueError(f"Unknown model_id '{model_id}'. Valid IDs: {sorted(WIRING_TABLE)}")
    spec = WIRING_TABLE[model_id]
    allowed_scores = set(spec.upstream_scores)
    allowed_raw = set(spec.raw_inputs)

    got_scores = set(score_models)
    got_raw = set(raw_input_keys)

    extra_scores = got_scores - allowed_scores
    extra_raw = got_raw - allowed_raw
    if extra_scores:
        raise ValueError(
            f"Wiring violation for {model_id}: unexpected upstream score(s) {sorted(extra_scores)}. "
            f"Allowed: {sorted(allowed_scores)}"
        )
    if extra_raw:
        raise ValueError(
            f"Wiring violation for {model_id}: unexpected raw input(s) {sorted(extra_raw)}. "
            f"Allowed: {sorted(allowed_raw)}"
        )
    if strict_required:
        missing_scores = allowed_scores - got_scores
        missing_raw = allowed_raw - got_raw
        if missing_scores or missing_raw:
            raise ValueError(
                f"Missing required wiring inputs for {model_id}: "
                f"scores={sorted(missing_scores)}, raw={sorted(missing_raw)}"
            )
