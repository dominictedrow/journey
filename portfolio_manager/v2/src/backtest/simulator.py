"""Deterministic trade and portfolio simulator for Portfolio Manager v2 (Wave 1, S1).

Implements every trading rule from docs/PLAN.md ("Goals and trading rules") and configs/rules.yaml:
- Equities: long or short ($2,000 minimum equity, Alpaca easy-to-borrow check, 3% NAV short cap).
- Crypto: long-only (bearish/short crypto skipped); alt coins unlocked only when X1 allows.
- Repeat held assets skipped; ranker vs O1 chart disagreements skipped; disabled markets skipped.
- Bid-ask half-spread + slippage + commission + overnight short-borrow cost model.
- Overnight gap fills at the gapped open price (both adverse SL gaps and favorable TP gaps).
- Conservative intrabar ordering: when both TP and SL lie inside the same bar (and open did not gap
  beyond either), assume SL hit first.
- All three exits: Take Profit, Stop Loss, and Day-14 calendar exit using XNYS calendar rollback
  (stocks close on the last XNYS trading day BEFORE day 14 if day 14 falls on a weekend or holiday;
  crypto closes on exact calendar day 14). Leftover bracket exit orders are cancelled BEFORE closing.
- Overlapping concurrent positions with exact mark-to-market equity curve and risk-adjusted metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
import yaml

from contracts.calendar import get_xnys
from src.backtest.costs import (
    AssetClass,
    CostModel,
    CostModelConfig,
    count_borrow_days,
    ensure_utc_timestamp,
)
from src.paths import CONFIGS_DIR

Direction = Literal["long", "short"]
OptionalDirection = Literal["long", "short", "neutral"] | None
ExitReason = Literal["take_profit", "stop_loss", "day14_exit", "end_of_data"]
ShortCapMode = Literal["reject", "clip"]

REQUIRED_BAR_COLUMNS: tuple[str, ...] = ("asset_id", "timestamp", "open", "high", "low", "close")


@dataclass(frozen=True)
class TradingRules:
    """Trading rule parameters loaded from configs/rules.yaml."""

    min_calendar_days: int = 2
    max_calendar_days: int = 14
    cancel_leftover_exits_before_day14_close: bool = True
    equities_allow_long: bool = True
    equities_allow_short: bool = True
    crypto_allow_long: bool = True
    crypto_allow_short: bool = False
    min_account_equity_usd: float = 2000.0
    require_alpaca_easy_to_borrow: bool = True
    max_single_short_nav_frac: float = 0.03
    skip_if_already_held: bool = True
    skip_on_ranker_chart_disagreement: bool = True
    take_profit_daily_vol_mult: float = 2.8
    stop_loss_daily_vol_mult: float = 1.4

    def __post_init__(self) -> None:
        if self.max_calendar_days < 1:
            raise ValueError(f"max_calendar_days must be >= 1, got {self.max_calendar_days}")
        if self.min_account_equity_usd < 0.0:
            raise ValueError(f"min_account_equity_usd must be >= 0, got {self.min_account_equity_usd}")
        if not (0.0 < self.max_single_short_nav_frac <= 1.0):
            raise ValueError(
                f"max_single_short_nav_frac must be in (0, 1], got {self.max_single_short_nav_frac}"
            )
        if self.take_profit_daily_vol_mult <= 0.0 or self.stop_loss_daily_vol_mult <= 0.0:
            raise ValueError("take_profit_daily_vol_mult and stop_loss_daily_vol_mult must be > 0")

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> TradingRules:
        cfg_path = Path(path) if path is not None else CONFIGS_DIR / "rules.yaml"
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        holding = raw.get("holding", {})
        direction = raw.get("direction", {})
        shorts = raw.get("shorts", {})
        filters = raw.get("filters", {})
        levels = raw.get("starting_exit_levels", {})
        return cls(
            min_calendar_days=int(holding.get("min_calendar_days", 2)),
            max_calendar_days=int(holding.get("max_calendar_days", 14)),
            cancel_leftover_exits_before_day14_close=bool(
                holding.get("cancel_leftover_exits_before_day14_close", True)
            ),
            equities_allow_long=bool(direction.get("equities_allow_long", True)),
            equities_allow_short=bool(direction.get("equities_allow_short", True)),
            crypto_allow_long=bool(direction.get("crypto_allow_long", True)),
            crypto_allow_short=bool(direction.get("crypto_allow_short", False)),
            min_account_equity_usd=float(shorts.get("min_account_equity_usd", 2000.0)),
            require_alpaca_easy_to_borrow=bool(shorts.get("require_alpaca_easy_to_borrow", True)),
            max_single_short_nav_frac=float(shorts.get("max_single_short_nav_frac", 0.03)),
            skip_if_already_held=bool(filters.get("skip_if_already_held", True)),
            skip_on_ranker_chart_disagreement=bool(filters.get("skip_on_ranker_chart_disagreement", True)),
            take_profit_daily_vol_mult=float(levels.get("take_profit_daily_vol_mult", 2.8)),
            stop_loss_daily_vol_mult=float(levels.get("stop_loss_daily_vol_mult", 1.4)),
        )


@dataclass(frozen=True)
class SimulatorConfig:
    """Configuration for PortfolioSimulator."""

    initial_equity: float = 100_000.0
    rules: TradingRules = field(default_factory=TradingRules.from_yaml)
    cost_config: CostModelConfig = field(default_factory=CostModelConfig)
    allow_fractional_shares: bool = False
    short_cap_mode: ShortCapMode = "reject"
    short_margin_requirement: float = 1.0
    close_open_at_end: bool = True
    alt_coins_unlocked_default: bool = True
    check_cash_on_entry: bool = True
    annualization_days: float = 252.0
    risk_free_rate_annual: float = 0.0

    def __post_init__(self) -> None:
        if self.initial_equity <= 0.0:
            raise ValueError(f"initial_equity must be > 0, got {self.initial_equity}")
        if self.short_margin_requirement < 1.0:
            raise ValueError(
                f"short_margin_requirement must be >= 1.0, got {self.short_margin_requirement}"
            )
        if self.short_cap_mode not in ("reject", "clip"):
            raise ValueError(f"Unsupported short_cap_mode: {self.short_cap_mode!r}")
        if self.annualization_days <= 0.0:
            raise ValueError(f"annualization_days must be > 0, got {self.annualization_days}")


@dataclass(frozen=True)
class TradeOrder:
    """Proposed bracket trade order evaluated by PortfolioSimulator."""

    order_id: str
    asset_id: str
    asset_class: AssetClass
    direction: Direction
    entry_time: pd.Timestamp | str
    take_profit: float
    stop_loss: float
    quantity: float | None = None
    notional_usd: float | None = None
    entry_price: float | None = None
    check_entry_bar: bool = False
    is_easy_to_borrow: bool = True
    is_alt_coin: bool = False
    alt_coins_unlocked: bool | None = None
    market_enabled: bool = True
    ranker_direction: OptionalDirection = None
    chart_direction: OptionalDirection = None
    half_spread_bps: float | None = None
    slippage_bps: float | None = None
    borrow_apr: float | None = None
    max_calendar_days: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "entry_time", ensure_utc_timestamp(self.entry_time))


@dataclass(frozen=True)
class OpenPosition:
    """Active position tracked inside the simulator."""

    order_id: str
    asset_id: str
    asset_class: AssetClass
    direction: Direction
    entry_time: pd.Timestamp
    entry_ref_price: float
    entry_fill_price: float
    quantity: float
    take_profit: float
    stop_loss: float
    day14_exit_time: pd.Timestamp
    day14_exit_ny_date: date | None
    entry_spread_cost: float
    entry_slippage_cost: float
    entry_commission_cost: float
    entry_is_explicit_price: bool
    check_entry_bar: bool
    half_spread_bps: float | None = None
    slippage_bps: float | None = None
    borrow_apr: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def entry_ref_notional(self) -> float:
        return self.quantity * self.entry_ref_price


@dataclass(frozen=True)
class ClosedTrade:
    """Immutable ledger record for one completed round-trip trade."""

    order_id: str
    asset_id: str
    asset_class: AssetClass
    direction: Direction
    quantity: float
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    day14_exit_time: pd.Timestamp
    entry_ref_price: float
    entry_fill_price: float
    exit_ref_price: float
    exit_fill_price: float
    take_profit: float
    stop_loss: float
    exit_reason: ExitReason
    exit_detail: str
    is_gap_fill: bool
    cancelled_leftover_exits: int
    hold_calendar_days: float
    borrow_days: int
    gross_pnl: float
    spread_cost: float
    slippage_cost: float
    commission_cost: float
    borrow_cost: float
    total_cost: float
    net_pnl: float
    return_on_notional: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RejectedOrder:
    """Audit record for an order rejected/skipped by trading rules or constraints."""

    order_id: str
    asset_id: str
    asset_class: AssetClass
    direction: Direction
    entry_time: pd.Timestamp
    reason: str
    detail: str


@dataclass(frozen=True)
class BacktestMetrics:
    """Portfolio performance and risk-adjusted summary metrics."""

    initial_equity: float
    final_equity: float
    total_return: float
    total_net_pnl: float
    total_gross_pnl: float
    total_costs: float
    total_spread_cost: float
    total_slippage_cost: float
    total_commission_cost: float
    total_borrow_cost: float
    n_trades: int
    n_rejected: int
    n_wins: int
    n_losses: int
    n_breakeven: int
    win_rate: float
    avg_trade_pnl: float
    avg_win_pnl: float
    avg_loss_pnl: float
    profit_factor: float
    avg_hold_calendar_days: float
    total_traded_notional: float
    turnover: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_usd: float
    n_take_profit: int
    n_stop_loss: int
    n_day14_exit: int
    n_end_of_data: int
    n_gap_fills: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "initial_equity": self.initial_equity,
            "final_equity": self.final_equity,
            "total_return": self.total_return,
            "total_net_pnl": self.total_net_pnl,
            "total_gross_pnl": self.total_gross_pnl,
            "total_costs": self.total_costs,
            "total_spread_cost": self.total_spread_cost,
            "total_slippage_cost": self.total_slippage_cost,
            "total_commission_cost": self.total_commission_cost,
            "total_borrow_cost": self.total_borrow_cost,
            "n_trades": self.n_trades,
            "n_rejected": self.n_rejected,
            "n_wins": self.n_wins,
            "n_losses": self.n_losses,
            "n_breakeven": self.n_breakeven,
            "win_rate": self.win_rate,
            "avg_trade_pnl": self.avg_trade_pnl,
            "avg_win_pnl": self.avg_win_pnl,
            "avg_loss_pnl": self.avg_loss_pnl,
            "profit_factor": self.profit_factor,
            "avg_hold_calendar_days": self.avg_hold_calendar_days,
            "total_traded_notional": self.total_traded_notional,
            "turnover": self.turnover,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "max_drawdown": self.max_drawdown,
            "max_drawdown_usd": self.max_drawdown_usd,
            "n_take_profit": self.n_take_profit,
            "n_stop_loss": self.n_stop_loss,
            "n_day14_exit": self.n_day14_exit,
            "n_end_of_data": self.n_end_of_data,
            "n_gap_fills": self.n_gap_fills,
        }


@dataclass(frozen=True)
class SimulationResult:
    """Complete output of PortfolioSimulator.run()."""

    trades: list[ClosedTrade]
    open_positions: list[OpenPosition]
    rejected_orders: list[RejectedOrder]
    equity_curve: pd.DataFrame
    events: list[dict[str, Any]]
    metrics: BacktestMetrics

    def trades_df(self) -> pd.DataFrame:
        if not self.trades:
            return pd.DataFrame(
                columns=[
                    "order_id",
                    "asset_id",
                    "asset_class",
                    "direction",
                    "quantity",
                    "entry_time",
                    "exit_time",
                    "day14_exit_time",
                    "entry_ref_price",
                    "entry_fill_price",
                    "exit_ref_price",
                    "exit_fill_price",
                    "take_profit",
                    "stop_loss",
                    "exit_reason",
                    "exit_detail",
                    "is_gap_fill",
                    "cancelled_leftover_exits",
                    "hold_calendar_days",
                    "borrow_days",
                    "gross_pnl",
                    "spread_cost",
                    "slippage_cost",
                    "commission_cost",
                    "borrow_cost",
                    "total_cost",
                    "net_pnl",
                    "return_on_notional",
                ]
            )
        rows = [
            {
                "order_id": t.order_id,
                "asset_id": t.asset_id,
                "asset_class": t.asset_class,
                "direction": t.direction,
                "quantity": t.quantity,
                "entry_time": t.entry_time,
                "exit_time": t.exit_time,
                "day14_exit_time": t.day14_exit_time,
                "entry_ref_price": t.entry_ref_price,
                "entry_fill_price": t.entry_fill_price,
                "exit_ref_price": t.exit_ref_price,
                "exit_fill_price": t.exit_fill_price,
                "take_profit": t.take_profit,
                "stop_loss": t.stop_loss,
                "exit_reason": t.exit_reason,
                "exit_detail": t.exit_detail,
                "is_gap_fill": t.is_gap_fill,
                "cancelled_leftover_exits": t.cancelled_leftover_exits,
                "hold_calendar_days": t.hold_calendar_days,
                "borrow_days": t.borrow_days,
                "gross_pnl": t.gross_pnl,
                "spread_cost": t.spread_cost,
                "slippage_cost": t.slippage_cost,
                "commission_cost": t.commission_cost,
                "borrow_cost": t.borrow_cost,
                "total_cost": t.total_cost,
                "net_pnl": t.net_pnl,
                "return_on_notional": t.return_on_notional,
            }
            for t in self.trades
        ]
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class _BarRow:
    asset_id: str
    timestamp: pd.Timestamp
    ny_date: date
    open: float
    high: float
    low: float
    close: float
    next_ny_date: date | None
    is_intraday: bool


def compute_starting_exit_levels(
    entry_price: float,
    daily_vol_frac: float,
    direction: Direction,
    rules: TradingRules | None = None,
) -> tuple[float, float]:
    """Compute fallback (take_profit, stop_loss) using configs/rules.yaml multiples (2.8x / 1.4x)."""
    if entry_price <= 0.0:
        raise ValueError(f"entry_price must be > 0, got {entry_price}")
    if daily_vol_frac <= 0.0:
        raise ValueError(f"daily_vol_frac must be > 0, got {daily_vol_frac}")
    r = rules if rules is not None else TradingRules.from_yaml()
    tp_dist = entry_price * r.take_profit_daily_vol_mult * daily_vol_frac
    sl_dist = entry_price * r.stop_loss_daily_vol_mult * daily_vol_frac
    if direction == "long":
        tp = entry_price + tp_dist
        sl = entry_price - sl_dist
        if sl <= 0.0:
            raise ValueError(f"Computed long stop_loss is non-positive ({sl}) for vol={daily_vol_frac}")
        return tp, sl
    if direction == "short":
        tp = entry_price - tp_dist
        sl = entry_price + sl_dist
        if tp <= 0.0:
            raise ValueError(f"Computed short take_profit is non-positive ({tp}) for vol={daily_vol_frac}")
        return tp, sl
    raise ValueError(f"Unsupported direction: {direction!r}")


def compute_day14_exit_time(
    entry_time: pd.Timestamp | str,
    asset_class: AssetClass,
    max_calendar_days: int = 14,
) -> tuple[pd.Timestamp, date | None]:
    """Compute the Day-N calendar exit timestamp (UTC) and XNYS session date (equities only).

    - Crypto: exact calendar ``entry_time + max_calendar_days`` in UTC (no weekend/holiday rollback).
    - Equities: target NY date ``entry_ny_day + max_calendar_days``. If that date falls on a weekend
      or XNYS holiday, rolls back to the last XNYS trading session strictly BEFORE it using
      ``contracts.calendar.get_xnys()``, returning that session's close in UTC (early-close aware).
    """
    if max_calendar_days < 1:
        raise ValueError(f"max_calendar_days must be >= 1, got {max_calendar_days}")
    entry_utc = ensure_utc_timestamp(entry_time)
    if asset_class == "crypto":
        return entry_utc + pd.Timedelta(days=max_calendar_days), None
    if asset_class != "equity":
        raise ValueError(f"Unsupported asset_class: {asset_class!r}")

    cal = get_xnys()
    entry_ny_day = entry_utc.tz_convert("America/New_York").normalize().tz_localize(None)
    target_day = entry_ny_day + pd.Timedelta(days=max_calendar_days)
    if target_day < cal.first_session or target_day > cal.last_session:
        raise ValueError(
            f"Target exit date {target_day.date()} is outside XNYS calendar range "
            f"[{cal.first_session.date()}, {cal.last_session.date()}]"
        )
    exit_session = target_day if cal.is_session(target_day) else cal.date_to_session(target_day, direction="previous")
    if exit_session < entry_ny_day:
        raise ValueError(
            f"Day-{max_calendar_days} rollback ({exit_session.date()}) precedes entry date ({entry_ny_day.date()})"
        )
    close_utc = pd.Timestamp(cal.session_close(exit_session).tz_convert("UTC"))
    return close_utc, exit_session.date()


def bars_from_series_df(
    series_df: pd.DataFrame,
    *,
    field_suffix: str = "1d",
    assets: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Convert a contract ``series`` Parquet DataFrame into a tidy OHLC bar DataFrame.

    Note: ``event_time`` represents the realized bar timestamp for market replay after entry;
    trade entry decisions themselves must only use information with ``known_time <= run_time``.
    """
    needed = {"asset_id", "event_time", "field", "value"}
    missing = needed - set(series_df.columns)
    if missing:
        raise ValueError(f"series_df missing required columns: {sorted(missing)}")

    open_f = f"open_{field_suffix}"
    high_f = f"high_{field_suffix}"
    low_f = f"low_{field_suffix}"
    close_f = f"close_{field_suffix}"
    vol_f = f"volume_{field_suffix}"
    fields = [open_f, high_f, low_f, close_f, vol_f]

    sub = series_df.loc[series_df["field"].isin(fields), ["asset_id", "event_time", "field", "value"]].copy()
    if assets is not None:
        asset_set = set(assets)
        sub = sub.loc[sub["asset_id"].isin(asset_set)]
    if sub.empty:
        return pd.DataFrame(columns=[*REQUIRED_BAR_COLUMNS, "volume", "asset_class"])

    sub["event_time"] = pd.to_datetime(sub["event_time"], utc=True).astype("datetime64[ns, UTC]")
    pivoted = sub.pivot_table(
        index=["asset_id", "event_time"],
        columns="field",
        values="value",
        aggfunc="last",
    ).reset_index()
    pivoted.columns.name = None

    rename_map = {
        "event_time": "timestamp",
        open_f: "open",
        high_f: "high",
        low_f: "low",
        close_f: "close",
    }
    if vol_f in pivoted.columns:
        rename_map[vol_f] = "volume"
    pivoted = pivoted.rename(columns=rename_map)

    for col in ("open", "high", "low", "close"):
        if col not in pivoted.columns:
            raise ValueError(f"series_df missing required OHLC field '{col}_{field_suffix}'")

    pivoted = pivoted.dropna(subset=["open", "high", "low", "close"]).copy()
    if "volume" not in pivoted.columns:
        pivoted["volume"] = np.nan
    pivoted["asset_class"] = np.where(pivoted["asset_id"].str.contains("/", regex=False), "crypto", "equity")
    pivoted = pivoted.sort_values(["timestamp", "asset_id"], kind="mergesort").reset_index(drop=True)
    return pivoted.loc[:, ["asset_id", "timestamp", "open", "high", "low", "close", "volume", "asset_class"]]


def _validate_and_index_bars(
    bars_df: pd.DataFrame,
) -> tuple[dict[tuple[str, pd.Timestamp], _BarRow], dict[str, list[pd.Timestamp]], list[pd.Timestamp]]:
    missing = [c for c in REQUIRED_BAR_COLUMNS if c not in bars_df.columns]
    if missing:
        raise ValueError(f"bars_df missing required columns: {missing}")
    if bars_df.empty:
        return {}, {}, []

    df = bars_df.loc[:, list(REQUIRED_BAR_COLUMNS)].copy()
    df["asset_id"] = df["asset_id"].astype(str)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)

    if df.duplicated(subset=["asset_id", "timestamp"]).any():
        dup = df.loc[df.duplicated(subset=["asset_id", "timestamp"], keep=False), ["asset_id", "timestamp"]].iloc[0]
        raise ValueError(f"Duplicate bar for asset_id={dup['asset_id']} at timestamp={dup['timestamp']}")

    vals = df.loc[:, ["open", "high", "low", "close"]].to_numpy()
    if not np.all(np.isfinite(vals)):
        raise ValueError("bars_df contains non-finite OHLC values")
    if np.any(vals <= 0.0):
        raise ValueError("bars_df contains non-positive OHLC values")
    if np.any(df["high"].to_numpy() < df["low"].to_numpy() - 1e-12):
        raise ValueError("bars_df contains bar with high < low")
    max_oc = np.maximum(df["open"].to_numpy(), df["close"].to_numpy())
    min_oc = np.minimum(df["open"].to_numpy(), df["close"].to_numpy())
    if np.any(df["high"].to_numpy() < max_oc - 1e-9):
        raise ValueError("bars_df contains bar with high < max(open, close)")
    if np.any(df["low"].to_numpy() > min_oc + 1e-9):
        raise ValueError("bars_df contains bar with low > min(open, close)")

    df = df.sort_values(["asset_id", "timestamp"], kind="mergesort").reset_index(drop=True)

    bar_map: dict[tuple[str, pd.Timestamp], _BarRow] = {}
    asset_timestamps: dict[str, list[pd.Timestamp]] = {}
    all_ts_set: set[pd.Timestamp] = set()

    for asset_id, grp in df.groupby("asset_id", sort=True):
        ts_list = [pd.Timestamp(t) for t in grp["timestamp"].tolist()]
        ny_dates = [t.tz_convert("America/New_York").date() for t in ts_list]
        if len(ts_list) >= 2:
            diffs_hours = [(ts_list[i] - ts_list[i - 1]).total_seconds() / 3600.0 for i in range(1, len(ts_list))]
            is_intraday = float(np.median(diffs_hours)) < 20.0
        else:
            is_intraday = False
        opens = grp["open"].to_numpy()
        highs = grp["high"].to_numpy()
        lows = grp["low"].to_numpy()
        closes = grp["close"].to_numpy()
        n = len(ts_list)
        asset_key = str(asset_id)
        asset_timestamps[asset_key] = ts_list
        all_ts_set.update(ts_list)
        for i in range(n):
            next_ny = ny_dates[i + 1] if i + 1 < n else None
            bar_map[(asset_key, ts_list[i])] = _BarRow(
                asset_id=asset_key,
                timestamp=ts_list[i],
                ny_date=ny_dates[i],
                open=float(opens[i]),
                high=float(highs[i]),
                low=float(lows[i]),
                close=float(closes[i]),
                next_ny_date=next_ny,
                is_intraday=is_intraday,
            )

    return bar_map, asset_timestamps, sorted(all_ts_set)


def _compute_metrics(
    *,
    initial_equity: float,
    final_equity: float,
    trades: list[ClosedTrade],
    rejected_orders: list[RejectedOrder],
    equity_curve: pd.DataFrame,
    annualization_days: float,
    risk_free_rate_annual: float,
) -> BacktestMetrics:
    total_net_pnl = sum(t.net_pnl for t in trades)
    total_gross_pnl = sum(t.gross_pnl for t in trades)
    total_spread = sum(t.spread_cost for t in trades)
    total_slippage = sum(t.slippage_cost for t in trades)
    total_commission = sum(t.commission_cost for t in trades)
    total_borrow = sum(t.borrow_cost for t in trades)
    total_costs = sum(t.total_cost for t in trades)
    n_trades = len(trades)
    n_rejected = len(rejected_orders)

    wins = [t.net_pnl for t in trades if t.net_pnl > 0.0]
    losses = [t.net_pnl for t in trades if t.net_pnl < 0.0]
    n_wins = len(wins)
    n_losses = len(losses)
    n_breakeven = n_trades - n_wins - n_losses

    win_rate = (n_wins / n_trades) if n_trades > 0 else 0.0
    avg_trade_pnl = (total_net_pnl / n_trades) if n_trades > 0 else 0.0
    avg_win_pnl = (sum(wins) / n_wins) if n_wins > 0 else 0.0
    avg_loss_pnl = (sum(losses) / n_losses) if n_losses > 0 else 0.0
    sum_wins = sum(wins)
    sum_losses_abs = abs(sum(losses))
    if sum_losses_abs > 0.0:
        profit_factor = sum_wins / sum_losses_abs
    elif sum_wins > 0.0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    avg_hold_days = (sum(t.hold_calendar_days for t in trades) / n_trades) if n_trades > 0 else 0.0
    total_traded_notional = sum(t.quantity * (t.entry_ref_price + t.exit_ref_price) for t in trades)

    if not equity_curve.empty:
        eq_series = equity_curve["equity"].astype(float)
        avg_equity = float(eq_series.mean())
        running_peak = eq_series.cummax()
        dd_usd = running_peak - eq_series
        dd_frac = np.where(running_peak > 0.0, dd_usd / running_peak, 0.0)
        max_drawdown = float(np.max(dd_frac))
        max_drawdown_usd = float(dd_usd.max())

        # Daily end-of-day equity returns for Sharpe & Sortino
        daily_eq = equity_curve.set_index("timestamp")["equity"].astype(float).resample("1D").last().dropna()
        rets = daily_eq.pct_change().dropna().to_numpy(dtype=float)
        if rets.size >= 2 and np.all(np.isfinite(rets)):
            rf_daily = risk_free_rate_annual / annualization_days
            excess = rets - rf_daily
            mean_ex = float(np.mean(excess))
            std_ex = float(np.std(excess, ddof=1))
            sharpe = (mean_ex / std_ex) * math.sqrt(annualization_days) if std_ex > 1e-15 else 0.0
            downside = np.minimum(excess, 0.0)
            downside_dev = float(np.sqrt(np.mean(downside * downside)))
            if downside_dev > 1e-15:
                sortino = (mean_ex / downside_dev) * math.sqrt(annualization_days)
            elif mean_ex > 0.0:
                sortino = float("inf")
            else:
                sortino = 0.0
        else:
            sharpe = 0.0
            sortino = 0.0
    else:
        avg_equity = initial_equity
        max_drawdown = 0.0
        max_drawdown_usd = 0.0
        sharpe = 0.0
        sortino = 0.0

    turnover = (total_traded_notional / avg_equity) if avg_equity > 0.0 else 0.0

    return BacktestMetrics(
        initial_equity=initial_equity,
        final_equity=final_equity,
        total_return=(final_equity / initial_equity - 1.0) if initial_equity > 0.0 else 0.0,
        total_net_pnl=total_net_pnl,
        total_gross_pnl=total_gross_pnl,
        total_costs=total_costs,
        total_spread_cost=total_spread,
        total_slippage_cost=total_slippage,
        total_commission_cost=total_commission,
        total_borrow_cost=total_borrow,
        n_trades=n_trades,
        n_rejected=n_rejected,
        n_wins=n_wins,
        n_losses=n_losses,
        n_breakeven=n_breakeven,
        win_rate=win_rate,
        avg_trade_pnl=avg_trade_pnl,
        avg_win_pnl=avg_win_pnl,
        avg_loss_pnl=avg_loss_pnl,
        profit_factor=profit_factor,
        avg_hold_calendar_days=avg_hold_days,
        total_traded_notional=total_traded_notional,
        turnover=turnover,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_drawdown,
        max_drawdown_usd=max_drawdown_usd,
        n_take_profit=sum(1 for t in trades if t.exit_reason == "take_profit"),
        n_stop_loss=sum(1 for t in trades if t.exit_reason == "stop_loss"),
        n_day14_exit=sum(1 for t in trades if t.exit_reason == "day14_exit"),
        n_end_of_data=sum(1 for t in trades if t.exit_reason == "end_of_data"),
        n_gap_fills=sum(1 for t in trades if t.is_gap_fill),
    )


class PortfolioSimulator:
    """Deterministic multi-asset trade and portfolio simulator."""

    def __init__(self, config: SimulatorConfig | None = None) -> None:
        self.config = config if config is not None else SimulatorConfig()
        self.cost_model = CostModel(self.config.cost_config)

    def _reject(
        self,
        order: TradeOrder,
        reason: str,
        detail: str,
        rejected_orders: list[RejectedOrder],
        events: list[dict[str, Any]],
        at_time: pd.Timestamp,
    ) -> None:
        rejected_orders.append(
            RejectedOrder(
                order_id=order.order_id,
                asset_id=order.asset_id,
                asset_class=order.asset_class,
                direction=order.direction,
                entry_time=at_time,
                reason=reason,
                detail=detail,
            )
        )
        events.append(
            {
                "timestamp": at_time,
                "event": "ORDER_REJECTED",
                "order_id": order.order_id,
                "asset_id": order.asset_id,
                "reason": reason,
                "detail": detail,
            }
        )

    def _equity_state(
        self,
        cash: float,
        open_positions: dict[str, OpenPosition],
        last_close: dict[str, float],
        as_of: pd.Timestamp,
        open_overrides: dict[str, float] | None = None,
    ) -> tuple[float, float, float, float, float]:
        """Return (equity, long_mv, short_mv, accrued_borrow, free_cash)."""
        long_mv = 0.0
        short_mv = 0.0
        accrued_borrow = 0.0
        for asset_id, pos in open_positions.items():
            if open_overrides is not None and asset_id in open_overrides:
                mark = open_overrides[asset_id]
            else:
                mark = last_close.get(asset_id, pos.entry_ref_price)
            mv = pos.quantity * mark
            if pos.direction == "long":
                long_mv += mv
            else:
                short_mv += mv
                accrued_borrow += self.cost_model.borrow_cost(
                    entry_ref_notional=pos.entry_ref_notional,
                    entry_time=pos.entry_time,
                    exit_time=as_of,
                    asset_class=pos.asset_class,
                    borrow_apr_override=pos.borrow_apr,
                )
        equity = cash + long_mv - short_mv - accrued_borrow
        free_cash = cash - self.config.short_margin_requirement * short_mv - accrued_borrow
        return equity, long_mv, short_mv, accrued_borrow, free_cash

    def _close_position(
        self,
        pos: OpenPosition,
        *,
        exit_time: pd.Timestamp,
        exit_ref_price: float,
        exit_reason: ExitReason,
        exit_detail: str,
        is_gap_fill: bool,
        events: list[dict[str, Any]],
        trades: list[ClosedTrade],
    ) -> float:
        """Cancel leftover exit orders first, execute exit leg, and return cash delta."""
        if exit_reason in ("day14_exit", "end_of_data"):
            cancelled_orders = [f"{pos.order_id}:tp", f"{pos.order_id}:sl"]
        elif exit_reason == "take_profit":
            cancelled_orders = [f"{pos.order_id}:sl"]
        else:
            cancelled_orders = [f"{pos.order_id}:tp"]

        events.append(
            {
                "timestamp": exit_time,
                "event": "CANCEL_LEFTOVER_EXITS",
                "order_id": pos.order_id,
                "asset_id": pos.asset_id,
                "cancelled_orders": cancelled_orders,
                "before_exit_reason": exit_reason,
            }
        )

        exit_side = "sell" if pos.direction == "long" else "buy"
        exit_fill = self.cost_model.execute_leg(
            side=exit_side,
            ref_price=exit_ref_price,
            quantity=pos.quantity,
            asset_class=pos.asset_class,
            half_spread_bps_override=pos.half_spread_bps,
            slippage_bps_override=pos.slippage_bps,
        )

        borrow_days = 0
        borrow_cost = 0.0
        if pos.direction == "short":
            borrow_days = count_borrow_days(pos.entry_time, exit_time, asset_class=pos.asset_class)
            borrow_cost = self.cost_model.borrow_cost(
                entry_ref_notional=pos.entry_ref_notional,
                entry_time=pos.entry_time,
                exit_time=exit_time,
                asset_class=pos.asset_class,
                borrow_apr_override=pos.borrow_apr,
            )

        if pos.direction == "long":
            gross_pnl = pos.quantity * (exit_ref_price - pos.entry_ref_price)
            cash_delta = exit_fill.fill_notional - exit_fill.commission_cost
        else:
            gross_pnl = pos.quantity * (pos.entry_ref_price - exit_ref_price)
            cash_delta = -(exit_fill.fill_notional + exit_fill.commission_cost + borrow_cost)

        spread_cost = pos.entry_spread_cost + exit_fill.spread_cost
        slippage_cost = pos.entry_slippage_cost + exit_fill.slippage_cost
        commission_cost = pos.entry_commission_cost + exit_fill.commission_cost
        total_cost = spread_cost + slippage_cost + commission_cost + borrow_cost
        net_pnl = gross_pnl - total_cost
        hold_calendar_days = max(0.0, (exit_time - pos.entry_time).total_seconds() / 86_400.0)
        ret_on_notional = (net_pnl / pos.entry_ref_notional) if pos.entry_ref_notional > 0.0 else 0.0

        trades.append(
            ClosedTrade(
                order_id=pos.order_id,
                asset_id=pos.asset_id,
                asset_class=pos.asset_class,
                direction=pos.direction,
                quantity=pos.quantity,
                entry_time=pos.entry_time,
                exit_time=exit_time,
                day14_exit_time=pos.day14_exit_time,
                entry_ref_price=pos.entry_ref_price,
                entry_fill_price=pos.entry_fill_price,
                exit_ref_price=exit_ref_price,
                exit_fill_price=exit_fill.fill_price,
                take_profit=pos.take_profit,
                stop_loss=pos.stop_loss,
                exit_reason=exit_reason,
                exit_detail=exit_detail,
                is_gap_fill=is_gap_fill,
                cancelled_leftover_exits=len(cancelled_orders),
                hold_calendar_days=hold_calendar_days,
                borrow_days=borrow_days,
                gross_pnl=gross_pnl,
                spread_cost=spread_cost,
                slippage_cost=slippage_cost,
                commission_cost=commission_cost,
                borrow_cost=borrow_cost,
                total_cost=total_cost,
                net_pnl=net_pnl,
                return_on_notional=ret_on_notional,
                metadata=dict(pos.metadata),
            )
        )
        events.append(
            {
                "timestamp": exit_time,
                "event": "POSITION_CLOSED",
                "order_id": pos.order_id,
                "asset_id": pos.asset_id,
                "exit_reason": exit_reason,
                "exit_detail": exit_detail,
                "exit_ref_price": exit_ref_price,
                "exit_fill_price": exit_fill.fill_price,
                "is_gap_fill": is_gap_fill,
                "net_pnl": net_pnl,
            }
        )
        return cash_delta

    def _check_open_gap_exit(
        self,
        pos: OpenPosition,
        bar: _BarRow,
    ) -> tuple[float, ExitReason, str, bool] | None:
        """Check missed day-14 session or overnight open gap through SL/TP."""
        # If the scheduled Day-14 session/time was already missed (e.g., data gap/halt), exit at next open.
        if pos.asset_class == "equity" and pos.day14_exit_ny_date is not None:
            if bar.ny_date > pos.day14_exit_ny_date:
                return bar.open, "day14_exit", "day14_missed_session_next_open", True
        elif pos.asset_class == "crypto":
            if bar.timestamp.date() > pos.day14_exit_time.date():
                return bar.open, "day14_exit", "day14_missed_bar_next_open", True

        if pos.direction == "long":
            if bar.open <= pos.stop_loss:
                return bar.open, "stop_loss", "gap_down_through_sl", True
            if bar.open >= pos.take_profit:
                return bar.open, "take_profit", "gap_up_through_tp", True
        else:
            if bar.open >= pos.stop_loss:
                return bar.open, "stop_loss", "gap_up_through_sl", True
            if bar.open <= pos.take_profit:
                return bar.open, "take_profit", "gap_down_through_tp", True
        return None

    def _check_intrabar_or_day14_exit(
        self,
        pos: OpenPosition,
        bar: _BarRow,
    ) -> tuple[float, ExitReason, str, bool] | None:
        """Check intrabar TP/SL (conservative SL-first) and then Day-14 calendar exit."""
        if pos.direction == "long":
            hit_sl = bar.low <= pos.stop_loss
            hit_tp = bar.high >= pos.take_profit
        else:
            hit_sl = bar.high >= pos.stop_loss
            hit_tp = bar.low <= pos.take_profit

        if hit_sl and hit_tp:
            return pos.stop_loss, "stop_loss", "ambiguous_bar_sl_first", False
        if hit_sl:
            return pos.stop_loss, "stop_loss", "intrabar_sl", False
        if hit_tp:
            return pos.take_profit, "take_profit", "intrabar_tp", False

        # Day-14 calendar exit check
        if pos.asset_class == "equity" and pos.day14_exit_ny_date is not None:
            reached_session_close = bar.timestamp >= pos.day14_exit_time
            reached_daily_session = (not bar.is_intraday) and (bar.ny_date == pos.day14_exit_ny_date)
            last_intraday_of_session = (
                bar.ny_date == pos.day14_exit_ny_date
                and (bar.next_ny_date is not None and bar.next_ny_date > pos.day14_exit_ny_date)
            )
            past_session = bar.ny_date > pos.day14_exit_ny_date
            if reached_session_close or reached_daily_session or last_intraday_of_session or past_session:
                return bar.close, "day14_exit", "day14_xnys_close", False
        else:
            if bar.timestamp >= pos.day14_exit_time:
                return bar.close, "day14_exit", "day14_calendar_close", False

        return None

    def _schedule_orders(
        self,
        orders: Sequence[TradeOrder],
        asset_timestamps: dict[str, list[pd.Timestamp]],
        rejected_orders: list[RejectedOrder],
        events: list[dict[str, Any]],
    ) -> tuple[dict[pd.Timestamp, list[TradeOrder]], list[pd.Timestamp]]:
        scheduled: dict[pd.Timestamp, list[TradeOrder]] = {}
        extra_timestamps: list[pd.Timestamp] = []

        indexed = sorted(enumerate(orders), key=lambda pair: (ensure_utc_timestamp(pair[1].entry_time), pair[0]))
        for _, order in indexed:
            entry_ts = ensure_utc_timestamp(order.entry_time)
            if order.entry_price is not None:
                scheduled.setdefault(entry_ts, []).append(order)
                extra_timestamps.append(entry_ts)
                continue

            ts_list = asset_timestamps.get(order.asset_id, [])
            fill_ts: pd.Timestamp | None = None
            for candidate in ts_list:
                if candidate >= entry_ts:
                    fill_ts = candidate
                    break
            if fill_ts is None:
                self._reject(
                    order,
                    "no_entry_bar",
                    f"No bar found for {order.asset_id} at or after {entry_ts}",
                    rejected_orders,
                    events,
                    entry_ts,
                )
                continue
            scheduled.setdefault(fill_ts, []).append(order)

        return scheduled, extra_timestamps

    def run(
        self,
        orders: Sequence[TradeOrder],
        bars_df: pd.DataFrame,
    ) -> SimulationResult:
        """Simulate a sequence of orders against OHLC bars deterministically."""
        rules = self.config.rules
        bar_map, asset_timestamps, bar_timeline = _validate_and_index_bars(bars_df)

        trades: list[ClosedTrade] = []
        rejected_orders: list[RejectedOrder] = []
        events: list[dict[str, Any]] = []
        open_positions: dict[str, OpenPosition] = {}
        last_close: dict[str, float] = {}
        last_bar_ts: dict[str, pd.Timestamp] = {}

        scheduled, extra_timestamps = self._schedule_orders(
            orders, asset_timestamps, rejected_orders, events
        )
        timeline = sorted(set(bar_timeline).union(extra_timestamps))

        cash = float(self.config.initial_equity)
        equity_rows: list[dict[str, Any]] = []

        for ts in timeline:
            # Build open-price overrides strictly from bars occurring at timestamp ts.
            open_overrides: dict[str, float] = {}
            for asset_id in open_positions:
                b = bar_map.get((asset_id, ts))
                if b is not None:
                    open_overrides[asset_id] = b.open

            # Step 1: Process open-gap exits (and missed Day-14 sessions) BEFORE new entries at ts.
            for asset_id in sorted(open_positions.keys()):
                pos = open_positions[asset_id]
                bar = bar_map.get((asset_id, ts))
                if bar is None:
                    continue
                if pos.entry_time >= ts:
                    continue
                gap_exit = self._check_open_gap_exit(pos, bar)
                if gap_exit is not None:
                    exit_ref, exit_reason, exit_detail, is_gap = gap_exit
                    cash += self._close_position(
                        pos,
                        exit_time=ts,
                        exit_ref_price=exit_ref,
                        exit_reason=exit_reason,
                        exit_detail=exit_detail,
                        is_gap_fill=is_gap,
                        events=events,
                        trades=trades,
                    )
                    del open_positions[asset_id]
                    open_overrides.pop(asset_id, None)

            # Step 2: Evaluate pending entries scheduled at timestamp ts.
            entered_at_ts: set[str] = set()
            for order in scheduled.get(ts, []):
                # 2a. Market enabled (N2 decider switch)
                if not order.market_enabled:
                    self._reject(order, "market_disabled", "Market turned off by decider", rejected_orders, events, ts)
                    continue

                # 2b. Direction permissions (crypto long-only; equities long/short)
                if order.direction not in ("long", "short"):
                    self._reject(order, "invalid_direction", f"Unsupported direction {order.direction!r}", rejected_orders, events, ts)
                    continue
                if order.asset_class == "crypto":
                    if order.direction == "long" and not rules.crypto_allow_long:
                        self._reject(order, "crypto_long_forbidden", "Crypto longs disabled by rules", rejected_orders, events, ts)
                        continue
                    if order.direction == "short" and not rules.crypto_allow_short:
                        self._reject(order, "crypto_short_forbidden", "Crypto is long-only; bearish coin skipped", rejected_orders, events, ts)
                        continue
                    alt_unlocked = (
                        self.config.alt_coins_unlocked_default
                        if order.alt_coins_unlocked is None
                        else order.alt_coins_unlocked
                    )
                    if order.is_alt_coin and not alt_unlocked:
                        self._reject(order, "alt_coin_locked", "Alt coins locked: X1 crypto risk score not bullish enough", rejected_orders, events, ts)
                        continue
                elif order.asset_class == "equity":
                    if order.direction == "long" and not rules.equities_allow_long:
                        self._reject(order, "equity_long_forbidden", "Equity longs disabled by rules", rejected_orders, events, ts)
                        continue
                    if order.direction == "short" and not rules.equities_allow_short:
                        self._reject(order, "equity_short_forbidden", "Equity shorts disabled by rules", rejected_orders, events, ts)
                        continue
                else:
                    self._reject(order, "invalid_asset_class", f"Unsupported asset_class {order.asset_class!r}", rejected_orders, events, ts)
                    continue

                # 2c. Ranker (F1) vs chart analyzer (O1) direction disagreement
                if rules.skip_on_ranker_chart_disagreement:
                    disagree = False
                    if order.ranker_direction is not None and order.chart_direction is not None:
                        if order.ranker_direction != order.chart_direction:
                            disagree = True
                    if order.ranker_direction is not None and order.ranker_direction != order.direction:
                        disagree = True
                    if order.chart_direction is not None and order.chart_direction != order.direction:
                        disagree = True
                    if disagree:
                        self._reject(
                            order,
                            "ranker_chart_disagreement",
                            f"direction={order.direction}, ranker={order.ranker_direction}, chart={order.chart_direction}",
                            rejected_orders,
                            events,
                            ts,
                        )
                        continue

                # 2d. Skip repeat held asset
                if rules.skip_if_already_held and order.asset_id in open_positions:
                    self._reject(
                        order,
                        "already_held",
                        f"Asset {order.asset_id} is already held in open position {open_positions[order.asset_id].order_id}",
                        rejected_orders,
                        events,
                        ts,
                    )
                    continue

                # 2e. Resolve entry reference price
                bar = bar_map.get((order.asset_id, ts))
                entry_is_explicit = order.entry_price is not None
                if entry_is_explicit:
                    entry_ref = float(order.entry_price)  # type: ignore[arg-type]
                elif bar is not None:
                    entry_ref = bar.open
                else:
                    self._reject(order, "no_entry_bar", f"Missing bar for {order.asset_id} at {ts}", rejected_orders, events, ts)
                    continue

                if not math.isfinite(entry_ref) or entry_ref <= 0.0:
                    self._reject(order, "invalid_entry_price", f"entry_ref={entry_ref}", rejected_orders, events, ts)
                    continue

                # 2f. Require valid planned TP & SL bracket geometry
                if (
                    order.take_profit is None
                    or order.stop_loss is None
                    or not math.isfinite(order.take_profit)
                    or not math.isfinite(order.stop_loss)
                    or order.take_profit <= 0.0
                    or order.stop_loss <= 0.0
                ):
                    self._reject(
                        order,
                        "missing_exit_levels",
                        f"take_profit={order.take_profit}, stop_loss={order.stop_loss}",
                        rejected_orders,
                        events,
                        ts,
                    )
                    continue
                if order.direction == "long" and not (order.stop_loss < entry_ref < order.take_profit):
                    self._reject(
                        order,
                        "invalid_exit_levels",
                        f"Long requires SL < entry < TP, got SL={order.stop_loss}, entry={entry_ref}, TP={order.take_profit}",
                        rejected_orders,
                        events,
                        ts,
                    )
                    continue
                if order.direction == "short" and not (order.take_profit < entry_ref < order.stop_loss):
                    self._reject(
                        order,
                        "invalid_exit_levels",
                        f"Short requires TP < entry < SL, got TP={order.take_profit}, entry={entry_ref}, SL={order.stop_loss}",
                        rejected_orders,
                        events,
                        ts,
                    )
                    continue

                # 2g. Resolve size (exactly one of quantity or notional_usd)
                has_qty = order.quantity is not None
                has_notional = order.notional_usd is not None
                if has_qty == has_notional:
                    self._reject(
                        order,
                        "invalid_size",
                        "Specify exactly one of quantity or notional_usd",
                        rejected_orders,
                        events,
                        ts,
                    )
                    continue
                if has_qty:
                    qty = float(order.quantity)  # type: ignore[arg-type]
                else:
                    notional = float(order.notional_usd)  # type: ignore[arg-type]
                    if not math.isfinite(notional) or notional <= 0.0:
                        self._reject(order, "invalid_size", f"notional_usd={notional}", rejected_orders, events, ts)
                        continue
                    raw_qty = notional / entry_ref
                    if order.asset_class == "equity" and not self.config.allow_fractional_shares:
                        qty = float(math.floor(raw_qty))
                    else:
                        qty = raw_qty
                if not math.isfinite(qty) or qty <= 0.0:
                    self._reject(order, "zero_quantity", f"Computed quantity={qty} <= 0", rejected_orders, events, ts)
                    continue

                # 2h. Compute equity and short-selling gates
                eq_now, _, _, _, free_cash_now = self._equity_state(
                    cash, open_positions, last_close, ts, open_overrides=open_overrides
                )
                order_notional = qty * entry_ref

                if order.direction == "short":
                    if eq_now + 1e-9 < rules.min_account_equity_usd:
                        self._reject(
                            order,
                            "insufficient_equity_for_short",
                            f"Equity ${eq_now:.2f} < minimum ${rules.min_account_equity_usd:.2f}",
                            rejected_orders,
                            events,
                            ts,
                        )
                        continue
                    if rules.require_alpaca_easy_to_borrow and not order.is_easy_to_borrow:
                        self._reject(
                            order,
                            "not_easy_to_borrow",
                            f"{order.asset_id} is not marked easy-to-borrow",
                            rejected_orders,
                            events,
                            ts,
                        )
                        continue
                    max_short_usd = rules.max_single_short_nav_frac * max(eq_now, 0.0)
                    if order_notional > max_short_usd + 1e-9:
                        if self.config.short_cap_mode == "reject":
                            self._reject(
                                order,
                                "short_cap_exceeded",
                                f"Short notional ${order_notional:.2f} > cap ${max_short_usd:.2f} "
                                f"({rules.max_single_short_nav_frac * 100:.2f}% of NAV ${eq_now:.2f})",
                                rejected_orders,
                                events,
                                ts,
                            )
                            continue
                        raw_capped = max_short_usd / entry_ref
                        if order.asset_class == "equity" and not self.config.allow_fractional_shares:
                            qty = float(math.floor(raw_capped))
                        else:
                            qty = raw_capped
                        if qty <= 0.0:
                            self._reject(order, "zero_quantity", "Clipped short quantity <= 0", rejected_orders, events, ts)
                            continue
                        order_notional = qty * entry_ref

                # 2i. Execute entry leg and verify available cash / margin
                entry_side = "buy" if order.direction == "long" else "sell"
                entry_fill = self.cost_model.execute_leg(
                    side=entry_side,
                    ref_price=entry_ref,
                    quantity=qty,
                    asset_class=order.asset_class,
                    half_spread_bps_override=order.half_spread_bps,
                    slippage_bps_override=order.slippage_bps,
                )

                if self.config.check_cash_on_entry:
                    if order.direction == "long":
                        required_cash = entry_fill.fill_notional + entry_fill.commission_cost
                    else:
                        extra_margin = max(0.0, self.config.short_margin_requirement - 1.0) * order_notional
                        entry_cost_drag = (order_notional - entry_fill.fill_notional) + entry_fill.commission_cost
                        required_cash = extra_margin + entry_cost_drag
                    if free_cash_now + 1e-9 < required_cash:
                        self._reject(
                            order,
                            "insufficient_cash",
                            f"Required ${required_cash:.2f} > available cash ${free_cash_now:.2f}",
                            rejected_orders,
                            events,
                            ts,
                        )
                        continue

                # 2j. Compute Day-14 calendar exit deadline (XNYS rollback for equities, exact for crypto)
                max_days = rules.max_calendar_days if order.max_calendar_days is None else order.max_calendar_days
                day14_ts, day14_ny_date = compute_day14_exit_time(
                    ts, order.asset_class, max_calendar_days=max_days
                )

                if order.direction == "long":
                    cash -= entry_fill.fill_notional + entry_fill.commission_cost
                else:
                    cash += entry_fill.fill_notional - entry_fill.commission_cost

                pos = OpenPosition(
                    order_id=order.order_id,
                    asset_id=order.asset_id,
                    asset_class=order.asset_class,
                    direction=order.direction,
                    entry_time=ts,
                    entry_ref_price=entry_ref,
                    entry_fill_price=entry_fill.fill_price,
                    quantity=qty,
                    take_profit=float(order.take_profit),
                    stop_loss=float(order.stop_loss),
                    day14_exit_time=day14_ts,
                    day14_exit_ny_date=day14_ny_date,
                    entry_spread_cost=entry_fill.spread_cost,
                    entry_slippage_cost=entry_fill.slippage_cost,
                    entry_commission_cost=entry_fill.commission_cost,
                    entry_is_explicit_price=entry_is_explicit,
                    check_entry_bar=order.check_entry_bar,
                    half_spread_bps=order.half_spread_bps,
                    slippage_bps=order.slippage_bps,
                    borrow_apr=order.borrow_apr,
                    metadata=dict(order.metadata),
                )
                open_positions[order.asset_id] = pos
                entered_at_ts.add(order.asset_id)
                if order.asset_id not in last_close:
                    last_close[order.asset_id] = entry_ref
                    last_bar_ts[order.asset_id] = ts

                events.append(
                    {
                        "timestamp": ts,
                        "event": "POSITION_OPENED",
                        "order_id": order.order_id,
                        "asset_id": order.asset_id,
                        "direction": order.direction,
                        "quantity": qty,
                        "entry_ref_price": entry_ref,
                        "entry_fill_price": entry_fill.fill_price,
                        "take_profit": pos.take_profit,
                        "stop_loss": pos.stop_loss,
                        "day14_exit_time": day14_ts,
                    }
                )

            # Step 3: Process intrabar TP/SL (conservative SL-first) and Day-14 close exits at ts.
            for asset_id in sorted(open_positions.keys()):
                pos = open_positions[asset_id]
                bar = bar_map.get((asset_id, ts))
                if bar is None:
                    continue
                if asset_id in entered_at_ts and pos.entry_is_explicit_price and not pos.check_entry_bar:
                    continue
                exit_hit = self._check_intrabar_or_day14_exit(pos, bar)
                if exit_hit is not None:
                    exit_ref, exit_reason, exit_detail, is_gap = exit_hit
                    cash += self._close_position(
                        pos,
                        exit_time=ts,
                        exit_ref_price=exit_ref,
                        exit_reason=exit_reason,
                        exit_detail=exit_detail,
                        is_gap_fill=is_gap,
                        events=events,
                        trades=trades,
                    )
                    del open_positions[asset_id]

            # Step 4: Update last known close marks strictly from bars at ts.
            for asset_id in asset_timestamps:
                bar = bar_map.get((asset_id, ts))
                if bar is not None:
                    last_close[asset_id] = bar.close
                    last_bar_ts[asset_id] = ts

            # Step 5: Record mark-to-market equity point.
            eq_end, long_mv, short_mv, accrued_borrow, _ = self._equity_state(
                cash, open_positions, last_close, ts
            )
            equity_rows.append(
                {
                    "timestamp": ts,
                    "cash": cash,
                    "long_market_value": long_mv,
                    "short_market_value": short_mv,
                    "accrued_borrow": accrued_borrow,
                    "equity": eq_end,
                    "n_open_positions": len(open_positions),
                }
            )

        # Optional close of any positions still open after the last available bar.
        if self.config.close_open_at_end and open_positions:
            for asset_id in sorted(open_positions.keys()):
                pos = open_positions[asset_id]
                mark_price = last_close.get(asset_id, pos.entry_ref_price)
                exit_ts = last_bar_ts.get(asset_id, pos.entry_time)
                cash += self._close_position(
                    pos,
                    exit_time=exit_ts,
                    exit_ref_price=mark_price,
                    exit_reason="end_of_data",
                    exit_detail="closed_at_simulation_end",
                    is_gap_fill=False,
                    events=events,
                    trades=trades,
                )
            open_positions.clear()
            if equity_rows:
                final_ts = equity_rows[-1]["timestamp"]
                eq_end, long_mv, short_mv, accrued_borrow, _ = self._equity_state(
                    cash, open_positions, last_close, final_ts
                )
                equity_rows[-1]["cash"] = cash
                equity_rows[-1]["long_market_value"] = long_mv
                equity_rows[-1]["short_market_value"] = short_mv
                equity_rows[-1]["accrued_borrow"] = accrued_borrow
                equity_rows[-1]["equity"] = eq_end
                equity_rows[-1]["n_open_positions"] = 0

        if equity_rows:
            equity_curve = pd.DataFrame(equity_rows)
            equity_curve["timestamp"] = pd.to_datetime(equity_curve["timestamp"], utc=True).astype("datetime64[ns, UTC]")
            peak = equity_curve["equity"].cummax()
            equity_curve["drawdown"] = np.where(peak > 0.0, (peak - equity_curve["equity"]) / peak, 0.0)
            final_equity = float(equity_curve["equity"].iloc[-1])
        else:
            equity_curve = pd.DataFrame(
                columns=[
                    "timestamp",
                    "cash",
                    "long_market_value",
                    "short_market_value",
                    "accrued_borrow",
                    "equity",
                    "n_open_positions",
                    "drawdown",
                ]
            )
            final_equity = float(self.config.initial_equity)

        metrics = _compute_metrics(
            initial_equity=float(self.config.initial_equity),
            final_equity=final_equity,
            trades=trades,
            rejected_orders=rejected_orders,
            equity_curve=equity_curve,
            annualization_days=self.config.annualization_days,
            risk_free_rate_annual=self.config.risk_free_rate_annual,
        )

        return SimulationResult(
            trades=trades,
            open_positions=list(open_positions.values()),
            rejected_orders=rejected_orders,
            equity_curve=equity_curve,
            events=events,
            metrics=metrics,
        )
