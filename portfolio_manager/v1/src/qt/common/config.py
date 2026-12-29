"""Config loader (D-014).

Base YAML per component (``configs/<stem>.yaml`` -> top-level key ``<stem>``), deep-merged with a
thin profile overlay (``configs/profiles/<profile>.yaml``), validated with pydantic
(``extra="forbid"``). Secrets come only from the environment / ``.env``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import dotenv_values, load_dotenv
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    SecretStr,
    field_validator,
    model_validator,
)

from qt.common.paths import (
    CONFIG_DIR,
    LOCAL_ENV_FILE,
    ROOT_ENV_FILE,
    visible_files,
)

PROFILES = ("dev", "paper", "backtest", "live")
DEFAULT_PROFILE = "dev"

# Paper trading only (CLAUDE.md hard rule). Not configurable on purpose.
ALPACA_PAPER_BASE_URL = "https://paper-api.alpaca.markets"


class ConfigError(ValueError):
    """Raised for any invalid configuration, so startup fails loudly."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------------------------------------------------------------- db.yaml
class PoolCfg(_Strict):
    min_size: int = Field(ge=0)
    max_size: int = Field(ge=1)
    max_idle_s: int = Field(ge=1)


class HypertableCfg(_Strict):
    chunk_days: int = Field(ge=1)
    compress_after_days: int = Field(ge=1)


class DbCfg(_Strict):
    host: str
    port: int
    backup_port: int
    name: str
    connect_timeout_s: int = Field(ge=1)
    pool: PoolCfg
    hypertables: dict[str, HypertableCfg]


# ---------------------------------------------------------------- app.yaml
class LoggingCfg(_Strict):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"]
    dir: str
    retention_days: int = Field(ge=1)


class AlertPriorityCfg(_Strict):
    info: int = Field(ge=1, le=5)
    warn: int = Field(ge=1, le=5)
    critical: int = Field(ge=1, le=5)


class AlertMuteCfg(_Strict):
    """An expected library ERROR line that is logged but not pushed (D-046)."""

    logger: str = Field(min_length=1)
    contains: str = Field(min_length=1)


class AlertsCfg(_Strict):
    enabled: bool
    provider: Literal["ntfy"]
    server: str
    coalesce_window_s: int = Field(ge=0)
    timeout_s: float = Field(gt=0)
    priority: AlertPriorityCfg
    os_fallback: bool
    backup_ok_push: bool = False
    qt_only_loggers: bool = True
    mute: tuple[AlertMuteCfg, ...] = ()


class ReportsCfg(_Strict):
    daily_dir: str


class WindowsServiceCfg(_Strict):
    task_name: str = Field(min_length=1)
    logon_delay_min: int = Field(ge=0)
    restart_interval_min: int = Field(ge=1)
    restart_count: int = Field(ge=1, le=999)


class ServiceCfg(_Strict):
    windows: WindowsServiceCfg


class AppCfg(_Strict):
    logging: LoggingCfg
    alerts: AlertsCfg
    reports: ReportsCfg
    service: ServiceCfg


# ---------------------------------------------------------------- backup.yaml
class BackupCfg(_Strict):
    evening_time_et: str
    dump_dir: str
    keep_dumps: int = Field(ge=1)

    @field_validator("evening_time_et")
    @classmethod
    def _hhmm(cls, v: str) -> str:
        if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", v):
            raise ValueError("evening_time_et must be HH:MM (24h)")
        return v


# ---------------------------------------------------------------- calendar.yaml
class CalendarCfg(_Strict):
    exchange: str
    tz: str
    start: str
    decision_offset_min: int = Field(ge=0)


# ---------------------------------------------------------------- collect.yaml
_HHMM = re.compile(r"([01]\d|2[0-3]):[0-5]\d(:[0-5]\d)?")


def _check_hhmm(v: str) -> str:
    if not _HHMM.fullmatch(v):
        raise ValueError(f"{v!r} must be HH:MM or HH:MM:SS (24h)")
    return v


class MonthDayCfg(_Strict):
    month: int = Field(ge=1, le=12)
    day: int = Field(ge=1, le=31)


class PitCfg(_Strict):
    yfinance_xnys_offset_min: int = Field(ge=0)
    futures_release_et: str
    fred_release_time_et: dict[str, str]
    # series whose ALFRED vintage date is earlier than FRED actually posts them (D-029)
    fred_release_lag_sessions: dict[str, int] = {}
    edgar_fallback_days: int = Field(ge=0)
    fomc_schedule_known: MonthDayCfg
    cpi_schedule_known: MonthDayCfg
    fomc_unscheduled_et: str
    congress_backfill_et: str
    earnings_backfill_lead_days: int = Field(ge=0)
    sosovalue_history_et: str

    @field_validator("futures_release_et", "congress_backfill_et", "sosovalue_history_et",
                     "fomc_unscheduled_et")
    @classmethod
    def _time(cls, v: str) -> str:
        return _check_hhmm(v)

    @field_validator("fred_release_time_et")
    @classmethod
    def _times(cls, v: dict[str, str]) -> dict[str, str]:
        if "default" not in v:
            raise ValueError("fred_release_time_et needs a 'default' entry")
        for t in v.values():
            _check_hhmm(t)
        return v


class HttpCfg(_Strict):
    timeout_s: float = Field(gt=0)
    retries: int = Field(ge=0)
    backoff_base_s: float = Field(ge=0)
    backoff_max_s: float = Field(ge=0)
    jitter_s: float = Field(ge=0)
    user_agent: str
    per_host_rps: dict[str, float]

    @field_validator("per_host_rps")
    @classmethod
    def _rps(cls, v: dict[str, float]) -> dict[str, float]:
        if "default" not in v:
            raise ValueError("per_host_rps needs a 'default' entry")
        if any(r <= 0 for r in v.values()):
            raise ValueError("per_host_rps values must be > 0")
        return v


class FreshnessRule(_Strict):
    critical: bool
    max_hours: float = Field(gt=0)
    # True for collectors that run once per XNYS session (stock_daily): max_hours then counts
    # from the first session decision time after the last ok run, so weekends and holidays
    # don't read as stale. False: max_hours since the last ok run.
    session_paced: bool = False


class FreshnessCfg(_Strict):
    default: FreshnessRule
    collectors: dict[str, FreshnessRule]

    def rule(self, collector: str) -> FreshnessRule:
        return self.collectors.get(collector, self.default)


class SimhashCfg(_Strict):
    bits: Literal[64]
    shingle: int = Field(ge=1)
    max_hamming: int = Field(ge=0, le=64)
    window_days: int = Field(ge=1)


class NewsCfg(_Strict):
    min_words: int = Field(ge=0)
    simhash: SimhashCfg
    archive_dir: str
    max_new_per_feed: int = Field(ge=1)
    feed_fail_alert_after: int = Field(ge=1)
    feeds: dict[str, str]


class KindRule(_Strict):
    pattern: str
    kind: str

    @field_validator("pattern")
    @classmethod
    def _regex(cls, v: str) -> str:
        re.compile(v)
        return v


class FedCfg(_Strict):
    feeds: dict[str, str]
    kind_rules: list[KindRule]
    feed_default_kind: dict[str, str]
    speaker_roles: dict[str, str]
    default_role: str
    feed_fail_alert_after: int = Field(ge=1)


class WeeklyCfg(_Strict):
    day: Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
    time_et: str

    @field_validator("time_et")
    @classmethod
    def _time(cls, v: str) -> str:
        return _check_hhmm(v)


class UniverseCfg(_Strict):
    index: str
    candidates: int = Field(ge=1)
    membership_start: str
    extra_etfs: list[str]


class AlpacaCfg(_Strict):
    data_url: str
    stock_feed: Literal["sip", "iex"]
    quote_feed: Literal["sip", "iex"]
    recent_guard_min: int = Field(ge=15)
    page_limit: int = Field(ge=1, le=10000)
    adjustments: dict[str, str] = Field(min_length=1)
    multi_symbols: int = Field(ge=1, le=1000)
    prices_start: str
    crypto_loc: str
    crypto_start: str


class CryptoCfg(_Strict):
    quote: str
    stablecoin_exclude: list[str]


class MembershipCfg(_Strict):
    fja_url: str
    wikipedia_url: str
    wikipedia_table_id: str
    wikipedia_min_rows: int = Field(ge=1)
    gap_sessions: int = Field(ge=1)
    rename_lookback_days: int = Field(ge=1)
    crosscheck_report: str


class PredecessorCikCfg(_Strict):
    cik: str
    until: date  # only the predecessor's facts for periods ending before this date
    note: str


class Edgar8kCfg(_Strict):
    start: date                      # backfill filings accepted on/after this date
    archive_url: str                 # {cik} {acc} (no dashes) {doc}
    index_url: str                   # {cik} {acc} {accd} (dashed): the filing index page
    exhibit_pattern: str             # regex on the index document Type: EX-99.x
    max_exhibits: NonNegativeInt
    max_filings_per_run: PositiveInt


class EdgarCfg(_Strict):
    tickers_url: str
    max_rps: float = Field(gt=0, le=10)
    facts_url: str
    submissions_url: str
    submissions_file_url: str
    cache_dir: str
    concepts: list[str] = Field(min_length=1)
    predecessor_ciks: dict[str, list[PredecessorCikCfg]] = {}  # security_key -> old filers
    eight_k: Edgar8kCfg

    @field_validator("concepts")
    @classmethod
    def _concepts(cls, v: list[str]) -> list[str]:
        for c in v:
            if c.count(":") != 1:
                raise ValueError(f"concept {c!r} must be taxonomy:Concept")
        return v


class YfTicker(_Strict):
    rule: Literal["xnys", "futures_fx"]
    asset_class: Literal["etf", "index", "future", "fx"]


class YfinanceCfg(_Strict):
    start: str
    tickers: dict[str, YfTicker] = Field(min_length=1)
    refetch_days: int = Field(ge=1)
    sleep_s: float = Field(ge=0)
    cache_dir: str


class CorpActionsCfg(_Strict):
    start: str
    lookahead_days: int = Field(ge=0)
    refetch_days: int = Field(ge=1)
    symbols_per_request: int = Field(ge=1, le=500)
    page_limit: int = Field(ge=1, le=1000)


class StatusRule(_Strict):
    status: str
    type: str | None = None
    pattern: str

    @field_validator("pattern")
    @classmethod
    def _regex(cls, v: str) -> str:
        re.compile(v)
        return v


class CongressCfg(_Strict):
    base_url: str
    first_congress: int = Field(ge=93)
    committees: list[str] = Field(min_length=1)
    page_limit: int = Field(ge=1, le=250)
    backfill_budget: int = Field(ge=1)
    status_rules: list[StatusRule]
    event_statuses: list[str]
    tags: dict[str, str]

    @field_validator("tags")
    @classmethod
    def _regexes(cls, v: dict[str, str]) -> dict[str, str]:
        for p in v.values():
            re.compile(p)
        return v


class EarningsCfg(_Strict):
    url: str
    user_agent: str
    lookahead_days: int = Field(ge=1)
    backfill_start: str
    backfill_budget: int = Field(ge=1)


class CoingeckoCfg(_Strict):
    base_url: str
    history_days: int = Field(ge=1)
    refetch_days: int = Field(ge=1)
    ids: dict[str, str] = Field(min_length=1)


class SosovalueCfg(_Strict):
    base_url: str
    country_code: str
    symbols: list[str] = Field(min_length=1)
    history_limit: int = Field(ge=1, le=300)
    daily_limit: int = Field(ge=1, le=300)


class DefillamaCfg(_Strict):
    stablecoins_url: str


class OkxCfg(_Strict):
    base_url: str
    inst: dict[str, str]
    default_interval_h: float = Field(gt=0)
    page_limit: int = Field(ge=1, le=100)


class HyperliquidCfg(_Strict):
    url: str
    interval_h: float = Field(gt=0)


class DeribitInst(_Strict):
    name: str
    oi_unit: Literal["usd", "base"]


class DeribitCfg(_Strict):
    url: str
    inst: dict[str, DeribitInst]


class KrakenCfg(_Strict):
    url: str
    inst: dict[str, str]


class DerivsCfg(_Strict):
    symbols: list[str] = Field(min_length=1)
    funding_start: str
    okx: OkxCfg
    hyperliquid: HyperliquidCfg
    deribit: DeribitCfg
    kraken: KrakenCfg


class FomcCalendarCfg(_Strict):
    current_url: str
    historical_url: str  # with a {year} placeholder
    start_year: int = Field(ge=1936)


class CpiCalendarCfg(_Strict):
    release_id: int = Field(ge=1)
    start: str


class CalendarsCfg(_Strict):
    fomc: FomcCalendarCfg
    cpi: CpiCalendarCfg


class PolymarketCollectCfg(_Strict):
    gamma_url: str
    clob_url: str
    fidelity_min: int = Field(ge=1)
    page_limit: int = Field(ge=1, le=500)
    max_pages_open: int = Field(ge=1)
    max_pages_closed: int = Field(ge=1)
    min_volume_usd: float = Field(ge=0)
    history_start: str
    buckets: dict[str, list[str]]

    @field_validator("buckets")
    @classmethod
    def _compile_buckets(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        if not v:
            raise ValueError("polymarket.buckets must be non-empty")
        for b, pats in v.items():
            if not pats:
                raise ValueError(f"polymarket.buckets[{b!r}] must have at least one regex")
            for p in pats:
                re.compile(p)
        return v


class FredCfg(_Strict):
    base_url: str
    series: list[str] = Field(min_length=1)
    realtime_origin: str
    max_vintages_per_request: int = Field(ge=1)
    page_limit: int = Field(ge=1)
    archive_series: list[str] = []


class ScheduleCfg(_Strict):
    news_every_min: int = Field(ge=1)
    crypto_utc: str
    congress_et: str
    earnings_et: str
    replan_et: str
    weekly: WeeklyCfg
    summary_et: str
    heartbeat_min: int = Field(ge=1)
    heartbeat_gap_min: int = Field(ge=1)
    freshness_check_min: int = Field(ge=1)
    misfire_grace_s: int = Field(ge=1)
    replan_misfire_grace_s: int = Field(default=21600, ge=60)
    run_dir: str

    @field_validator("crypto_utc", "congress_et", "earnings_et", "replan_et", "summary_et")
    @classmethod
    def _time(cls, v: str) -> str:
        return _check_hhmm(v)


class SuccessorCfg(_Strict):
    symbol: str
    start: date
    end: date


class IdentityOverrideCfg(_Strict):
    security_key: str
    listed_until: date | None = None
    exclude_sources: list[str] = []
    successor: SuccessorCfg | None = None
    note: str


class IdentityCheckCfg(_Strict):
    sources: list[str]
    min_median_dollar_volume: float = Field(gt=0)
    min_bars: int = Field(ge=1)


class CryptoL2CollectCfg(_Strict):
    enabled: bool = True
    every_min: int = Field(ge=1)
    depth_levels: int = Field(ge=1, le=50)
    symbols: list[str] = Field(min_length=1)


class DayTraderRthCfg(_Strict):
    enabled: bool = True
    check_every_min: int = Field(default=1, ge=1, le=30)
    warmup_start_et: str = "09:25"
    shutdown_after_close_min: int = Field(default=2, ge=0, le=30)
    stop_timeout_s: int = Field(default=15, ge=1, le=120)
    device: str = "cpu"
    checkpoint_dir: str = "models/exp032"

    @field_validator("warmup_start_et")
    @classmethod
    def _time(cls, v: str) -> str:
        return _check_hhmm(v)


class CollectCfg(_Strict):
    pit: PitCfg
    http: HttpCfg
    freshness: FreshnessCfg
    news: NewsCfg
    fed: FedCfg
    universe: UniverseCfg
    alpaca: AlpacaCfg
    crypto: CryptoCfg
    membership: MembershipCfg
    edgar: EdgarCfg
    yfinance: YfinanceCfg
    corp_actions: CorpActionsCfg
    congress: CongressCfg
    earnings: EarningsCfg
    coingecko: CoingeckoCfg
    defillama: DefillamaCfg
    sosovalue: SosovalueCfg
    derivs: DerivsCfg
    fred: FredCfg
    calendars: CalendarsCfg
    polymarket: PolymarketCollectCfg
    crypto_l2: CryptoL2CollectCfg
    day_trader_rth: DayTraderRthCfg = Field(default_factory=DayTraderRthCfg)
    schedule: ScheduleCfg
    identity_overrides: list[IdentityOverrideCfg] = []
    identity_check: IdentityCheckCfg

    def override(self, security_key: str | None) -> IdentityOverrideCfg | None:
        for o in self.identity_overrides:
            if o.security_key == security_key:
                return o
        return None


# ---------------------------------------------------------------- aliases.yaml
class ManualAlias(_Strict):
    ticker: str
    alias: str
    kind: Literal["manual", "short", "ticker"] = "manual"
    case_sensitive: bool = False
    needs_cue: bool = False
    valid_from: str | None = None
    valid_to: str | None = None


class AliasesCfg(_Strict):
    finance_cues: list[str]
    strip_suffixes: list[str]
    strip_parentheticals: bool = True
    min_short_len: int = Field(default=3, ge=1)
    manual: list[ManualAlias]


# ---------------------------------------------------------------- features.yaml (Phase 3)
class FeatureBarsCfg(_Strict):
    source_priority: list[str] = Field(min_length=1)
    yfinance_classes: list[str]
    drop_zero_volume_classes: list[str] = []


class ManualActionCfg(_Strict):
    security_key: str
    kind: str
    ex_date: date
    rate: float | None = None
    old_rate: float | None = None
    new_rate: float | None = None
    special: bool = False
    source: str


class AdjustCfg(_Strict):
    splits: bool = True
    dividends: bool = True
    special_dividends: bool = True
    ignore_kinds: list[str] = []
    max_dividend_frac: float = Field(default=0.9, gt=0, lt=1)
    split_check_tol: float = Field(default=0.693, gt=0)
    split_bar_window_days: int = Field(default=10, ge=1)
    manual: list[ManualActionCfg] = []


class _Windows(_Strict):
    window: int = Field(ge=2)


class MomentumCfg(_Strict):
    long: int = Field(ge=2)
    skip: int = Field(ge=1)


class SmaCfg(_Strict):
    fast: int = Field(ge=2)
    slow: int = Field(ge=2)


class MacdCfg(_Strict):
    fast: int = Field(ge=2)
    slow: int = Field(ge=2)
    signal: int = Field(ge=2)
    trunc_spans: int = Field(ge=1)


class BollingerCfg(_Windows):
    k: float = Field(gt=0)


class AmihudCfg(_Windows):
    scale: float = Field(gt=0)


class CorrCfg(_Windows):
    series: dict[str, str] = Field(min_length=1)


class OuCfg(_Windows):
    halflife_cap: float = Field(gt=0)


class HurstCfg(_Windows):
    q: int = Field(ge=2)


class EarningsFeatCfg(_Strict):
    max_sessions_ahead: int = Field(ge=1)


class PriceCfg(_Strict):
    annualization: dict[str, int]
    bench: dict[str, str]
    min_pair_frac: float = Field(gt=0, le=1)
    returns: list[int] = Field(min_length=1)
    momentum: MomentumCfg
    rvol: list[int]
    gk_vol: list[int]
    downside_dev: list[int]
    max_dd: list[int]
    sma: SmaCfg
    rsi: int = Field(ge=2)
    macd: MacdCfg
    bollinger: BollingerCfg
    atr: int = Field(ge=1)
    volume_z: int = Field(ge=2)
    amihud: AmihudCfg
    beta: list[int]
    corr: CorrCfg
    mr_z: int = Field(ge=2)
    ou: OuCfg
    hurst: HurstCfg
    earnings: EarningsFeatCfg

    def ann(self, asset_class: str) -> int:
        return self.annualization.get(asset_class, self.annualization["default"])

    def bench_for(self, asset_class: str) -> str:
        return self.bench.get(asset_class, self.bench["default"])


class TaxCfg(_Strict):
    default_rate: float = Field(ge=0, lt=1)
    max_rate: float = Field(gt=0, lt=1)


FUND_INPUTS = (
    "revenue", "cost_of_revenue", "gross_profit", "operating_income", "costs_and_expenses",
    "net_income", "net_income_v2",
    "eps_diluted", "da", "income_tax", "pretax_income", "cfo", "capex", "equity", "cash", "debt",
    "shares", "shares_wavg",
)  # fmt: skip


class FundamentalsCfg(_Strict):
    concepts: dict[str, list[str]]
    units: dict[str, str]
    quarter_days: tuple[int, int]
    annual_days: tuple[int, int]
    step_tol_days: int = Field(ge=1)
    max_age_days: int = Field(ge=1)
    gm_quarters: int = Field(ge=3)
    tax: TaxCfg
    eps_yoy_min_base: float = Field(gt=0)
    split_guard_years: float = Field(ge=0)
    debt_absent_as_zero: bool = False
    no_ebitda_sectors: list[str] = []

    @model_validator(mode="after")
    def _all_inputs(self) -> FundamentalsCfg:
        missing = set(FUND_INPUTS) - set(self.concepts)
        if missing:
            raise ValueError(f"fundamentals.concepts lacks {sorted(missing)}")
        return self

    def unit(self, item: str) -> str:
        return self.units.get(item, self.units["default"])


class CrossSectionCfg(_Strict):
    index_code: str
    min_sector_size: int = Field(ge=2)
    rank_groups: list[str]
    min_components: int = Field(ge=1)
    composites: dict[str, list[str]]


class InflMonthsCfg(_Strict):
    short: int = Field(ge=1)
    long: int = Field(ge=2)


class SahmCfg(_Strict):
    avg_months: int = Field(ge=1)
    lookback_months: int = Field(ge=1)


class ClaimsCfg(_Strict):
    avg_weeks: int = Field(ge=1)
    yoy_days: int = Field(ge=1)


class GoldResidCfg(_Strict):
    fit_window: int = Field(ge=10)
    horizon: int = Field(ge=1)


class GliTermCfg(_Strict):
    series: str
    factor: float
    fx: str | None = None
    fx_op: Literal["mul", "div"] | None = None


class GliCfg(_Strict):
    window_days: int = Field(ge=1)
    terms: list[GliTermCfg] = Field(min_length=1)


class UnitChangeCfg(_Strict):
    series: str
    before_vintage: date
    multiply: float


class MacroFixesCfg(_Strict):
    unit_changes: list[UnitChangeCfg] = []
    late_listed_lag_days: dict[str, int] = {}


class EventsCfg(_Strict):
    fomc_statement_et: str
    cpi_release_et: str
    earnings_heavy_share: float = Field(gt=0, le=1)
    earnings_visible_days: int = Field(ge=0)

    @field_validator("fomc_statement_et", "cpi_release_et")
    @classmethod
    def _time(cls, v: str) -> str:
        return _check_hhmm(v)


class CryptoStructCfg(_Strict):
    symbols: list[str] = Field(min_length=1)
    dominance_chg_days: int = Field(ge=1)
    stable_chg_days: int = Field(ge=1)
    funding_days: int = Field(ge=1)
    funding_venues: list[str] = Field(min_length=1)
    funding_min_coverage: float = Field(gt=0, le=1)
    oi_venues: list[str] = Field(min_length=1)
    oi_max_age_h: float = Field(gt=0)
    max_age_days: int = Field(ge=1)
    match_tolerance_days: int = Field(ge=0)
    etf_days: int = Field(ge=1)
    etf_window_days: int = Field(ge=1)
    etf_subject: str  # SoSoValue subject with a {symbol} placeholder
    valid_from: dict[str, date] = {}  # input name -> observations dated before it are ignored


class MarketCfg(_Strict):
    z_window: int = Field(ge=10)
    chg_window: int = Field(ge=1)
    ret_window: int = Field(ge=1)
    corr_window: int = Field(ge=5)
    ratio_window: int = Field(ge=1)
    infl_months: InflMonthsCfg
    sahm: SahmCfg
    nfci_chg_days: int = Field(ge=1)
    claims: ClaimsCfg
    gold_resid: GoldResidCfg
    gli: GliCfg
    macro_fixes: MacroFixesCfg = MacroFixesCfg()
    tickers: dict[str, str]
    ratios: list[tuple[str, str]]
    events: EventsCfg
    crypto: CryptoStructCfg


class QuadrantCfg(_Strict):
    sahm_flat_tol: float = Field(ge=0)
    sahm_avg_months: int = Field(ge=1)
    gdp_avg_quarters: int = Field(ge=1)
    inflation_series: str


class StressCfg(_Strict):
    z_window: int = Field(ge=10)


class HmmCfg(_Strict):
    states: int = Field(ge=2)
    covariance: Literal["full", "diag", "spherical", "tied"]
    n_seeds: int = Field(ge=1)
    n_iter: int = Field(ge=1)
    tol: float = Field(gt=0)
    min_covar: float = Field(gt=0)
    min_weeks: int = Field(ge=10)
    ret_window: int = Field(ge=2)
    vol_window: int = Field(ge=2)
    credit_chg_window: int = Field(ge=1)
    annualization: int = Field(ge=1)
    log_vol: bool = False
    first_obs: date
    sample_et: str
    refit_weekday: int = Field(ge=0, le=6)
    refit_et: str
    stability_weeks: int = Field(ge=1)
    stability_threshold: float = Field(gt=0, le=1)
    model_dir: str

    @field_validator("refit_et", "sample_et")
    @classmethod
    def _time(cls, v: str) -> str:
        return _check_hhmm(v)


class RegimeCfg(_Strict):
    version: int = Field(ge=1)
    quadrant: QuadrantCfg
    stress: StressCfg
    hmm: HmmCfg


class NormalizeCfg(_Strict):
    z_window: int = Field(ge=10)
    winsor: float = Field(gt=0)
    min_frac: float = Field(gt=0, le=1)
    market_groups: list[str]
    asset_classes: list[str]
    asset_groups: list[str]
    mask_windows: list[int] = Field(min_length=1)
    staleness_groups: list[str]


class BreadthCfg(_Strict):
    sma: int = Field(ge=2)
    hl: int = Field(ge=2)


class BuildCfg(_Strict):
    run_et: str
    asset_classes: list[str] = Field(min_length=1)
    max_bar_age_days: int = Field(ge=1)
    nonsession_market_groups: list[str]
    breadth: BreadthCfg
    write_batch_rows: int = Field(ge=1000)
    compress: bool
    gate_feeds: list[str] = []
    job_timeout_min: int = Field(ge=1)

    @field_validator("run_et")
    @classmethod
    def _time(cls, v: str) -> str:
        return _check_hhmm(v)

GICS_SECTORS = (
    "Communication Services", "Consumer Discretionary", "Consumer Staples", "Energy",
    "Financials", "Health Care", "Industrials", "Information Technology", "Materials",
    "Real Estate", "Utilities",
)  # fmt: skip


class SurvivorshipCfg(_Strict):
    cache_dir: str
    wiki_cache_dir: str
    cik_lookup_url: str
    cik_lookup_max_age_days: int = Field(ge=1)
    submissions_url: str
    submissions_file_url: str
    wiki_api_url: str
    wiki_index_url: str
    wiki_page: str
    wiki_revisions_since: date
    wiki_min_rows: int = Field(ge=1)
    wiki_lookback_days: list[int] = Field(min_length=1)
    wiki_changes_revid: int
    wiki_changes_window_days: int = Field(ge=0)
    name_suffixes: list[str]
    fuzzy_threshold: float = Field(gt=0, le=100)
    fuzzy_candidates: int = Field(ge=1)
    periodic_forms: list[str] = Field(min_length=1)
    span_start_tol_days: int = Field(ge=0)
    span_end_tol_days: int = Field(ge=0)
    target_mapped_share: float = Field(gt=0, le=1)
    sector_aliases: dict[str, str] = {}
    bar_gaps: list[str] = []
    bar_date_tol_sessions: int = Field(ge=0)
    stooq_url: str

    @field_validator("sector_aliases")
    @classmethod
    def _aliases(cls, v: dict[str, str]) -> dict[str, str]:
        bad = sorted(set(v.values()) - set(GICS_SECTORS))
        if bad:
            raise ValueError(f"sector_aliases map to unknown sectors {bad}")
        return v


class SicRange(_Strict):
    from_: int = Field(alias="from", ge=0, le=9999)
    to: int = Field(ge=0, le=9999)
    sector: str

    @model_validator(mode="after")
    def _check(self) -> SicRange:
        if self.to < self.from_:
            raise ValueError(f"SIC range {self.from_}-{self.to} is reversed")
        if self.sector not in GICS_SECTORS:
            raise ValueError(f"unknown GICS sector {self.sector!r}")
        return self


class SicToGicsCfg(_Strict):
    ranges: list[SicRange] = Field(min_length=1)

    def sector(self, sic: int | str | None) -> str | None:
        """The narrowest range holding ``sic`` (None if no range does)."""
        try:
            code = int(str(sic).strip())
        except (TypeError, ValueError):
            return None
        hits = [r for r in self.ranges if r.from_ <= code <= r.to]
        return min(hits, key=lambda r: r.to - r.from_).sector if hits else None


class CikOverride(_Strict):
    security_key: str
    ticker: str
    cik: str = Field(pattern=r"^\d{10}$")
    match: Literal["exact", "fuzzy", "manual"]
    name: str | None = None          # the member's name (Wikipedia)
    matched_name: str | None = None  # the cik-lookup-data name it matched
    score: float | None = None
    note: str | None = None


class CikOverridesCfg(_Strict):
    entries: list[CikOverride] = []


class SectorOverride(_Strict):
    security_key: str
    ticker: str
    sector: str
    source: Literal["wikipedia_gics_hist", "sic_map"]  # assets.sector_source
    name: str | None = None
    sic: str | None = None
    revid: int | None = None
    manual: bool = False  # set by hand after review: the script never changes or drops it
    note: str | None = None

    @field_validator("sector")
    @classmethod
    def _sector(cls, v: str) -> str:
        if v not in GICS_SECTORS:
            raise ValueError(f"unknown GICS sector {v!r}")
        return v


class SectorOverridesCfg(_Strict):
    entries: list[SectorOverride] = []


class FeaturesCfg(_Strict):
    bars: FeatureBarsCfg
    adjust: AdjustCfg
    price: PriceCfg
    fundamentals: FundamentalsCfg
    cross_section: CrossSectionCfg
    market: MarketCfg
    regime: RegimeCfg
    normalize: NormalizeCfg
    build: BuildCfg
    survivorship: SurvivorshipCfg


# ---------------------------------------------------------------- labels + validation (Phase 4)
AssetClass = Literal["equity", "etf", "crypto"]


class LabelsCfg(_Strict):
    horizon: dict[AssetClass, PositiveInt]
    benchmark: dict[Literal["equity", "etf"], str]
    crypto_majors: list[str]
    crypto_alt_benchmark: str
    # Market-level vote labels (D-068/D-069): label_name market_cash, each symbol vs cash.
    market_labels: dict[Literal["equity", "crypto"], str]
    sigma_span: PositiveInt
    sigma_min_periods: PositiveInt
    barrier_mult: dict[AssetClass, PositiveFloat]
    version: PositiveInt
    daily_et: str
    daily_lookback_days: PositiveInt


class WalkForwardCfg(_Strict):
    first_train_end: date
    test_block_months: PositiveInt


class CpcvCfg(_Strict):
    n_blocks: PositiveInt
    k_test: PositiveInt


class HoldoutCfg(_Strict):
    start: date
    unlock: bool = False


class KeepBarCfg(_Strict):
    min_mean_ic: float
    min_nw_t: float


class SignalBacktestCfg(_Strict):
    top_fraction: PositiveFloat
    periods_per_year: dict[AssetClass, PositiveInt]


class ValidationCfg(_Strict):
    walk_forward: WalkForwardCfg
    embargo_rows: NonNegativeInt
    cpcv: CpcvCfg
    holdout: HoldoutCfg
    nw_lag: dict[AssetClass, NonNegativeInt]
    keep_bar: KeepBarCfg
    costs_bps_per_side: dict[AssetClass, NonNegativeFloat]
    cost_stress: list[PositiveFloat]
    calibration_bins: PositiveInt
    backtest: SignalBacktestCfg
    leak_ic_ceiling: PositiveFloat


# ---------------------------------------------------------------- rules.yaml (Phase 5)
Frac = NonNegativeFloat  # a fraction of NAV (or of a budget); validated <= 1 where it matters
TierName = Literal["anchors", "supports", "leaders", "standards", "satellites", "asymmetric",
                   "crypto_core", "crypto_risk"]  # fmt: skip
ACTIVE_TIERS = ("leaders", "standards", "satellites", "asymmetric", "crypto_risk")
CORE_TIERS = ("anchors", "supports", "crypto_core")


class AllocationCfg(_Strict):
    cash: Frac
    equity: Frac
    crypto: Frac

    @model_validator(mode="after")
    def _sums_to_one(self) -> AllocationCfg:
        if abs(self.cash + self.equity + self.crypto - 1.0) > 1e-9:
            raise ValueError("allocation must sum to 1")
        return self


class NormalModeCfg(_Strict):
    cash_target: Frac


class OpportunityModeCfg(_Strict):
    cash_floor: Frac
    min_candidates: PositiveInt
    min_c: Frac
    s_top_fraction: Frac
    max_stress_score: float
    max_hmm_stress: Frac


class RiskOffModeCfg(_Strict):
    cash_target: Frac
    enter_hmm_stress: Frac
    enter_stress_score: float
    exit_hmm_stress: Frac
    exit_days: PositiveInt
    active_equity_scale: Frac
    crypto_risk_scale: Frac
    crypto_core_scale: Frac = 1.0


class ModesCfg(_Strict):
    normal: NormalModeCfg
    opportunity: OpportunityModeCfg
    risk_off: RiskOffModeCfg


class OpportunityPaybackCfg(_Strict):
    restore_days: PositiveInt
    strength_high_days: PositiveInt
    strength_gain_pct: NonNegativeFloat


class TierCfg(_Strict):
    sleeve: Literal["equity", "crypto", "any"]
    budget: Frac
    slots: PositiveInt
    protected: bool

    @property
    def slot_weight(self) -> float:
        return self.budget / self.slots


class AnchorEligCfg(_Strict):
    min_market_cap_usd: PositiveFloat
    max_vol_252d: PositiveFloat
    beta_range: tuple[float, float]
    fcf_positive_quarters: PositiveInt
    min_fcf_margin: float
    max_net_debt_ebitda: float
    min_quality_rank: Frac
    replace_after_fail_weeks: PositiveInt


class LeaderEligCfg(_Strict):
    min_c: Frac
    s_top_fraction: Frac
    min_momentum_rank: Frac
    min_quality_rank: Frac


class StandardEligCfg(_Strict):
    min_c: Frac
    s_top_fraction: Frac


class SatelliteEligCfg(_Strict):
    min_c: Frac
    s_top_fraction: Frac
    min_value_rank: Frac


class CryptoRiskEligCfg(_Strict):
    min_c: Frac
    min_adv_30d_usd: PositiveFloat


class AsymmetricEligCfg(_Strict):
    min_c: Frac
    s_top_fraction: Frac
    min_reward_risk: PositiveFloat
    min_move_vs_median: PositiveFloat
    catalyst_days: PositiveInt
    min_news_shock_pct: Frac


class EligibilityCfg(_Strict):
    min_history_days: dict[Literal["equity", "crypto"], PositiveInt]
    anchors: AnchorEligCfg
    leaders: LeaderEligCfg
    standards: StandardEligCfg
    satellites: SatelliteEligCfg
    crypto_risk: CryptoRiskEligCfg
    asymmetric: AsymmetricEligCfg


class SupportsCfg(_Strict):
    bond: dict[Literal["default", "goldilocks", "deflation", "hmm_stress"], str]
    commodity: dict[Literal["default", "reflation"], str]
    broad: str
    commodity_buy_max_p_sma200: PositiveFloat
    commodity_buy_max_mr_z: float
    hmm_stress_threshold: Frac
    regime_read_every_weeks: PositiveInt
    act_lag_weeks: NonNegativeInt
    cadence_anchor: date

    @field_validator("cadence_anchor")
    @classmethod
    def _monday(cls, v: date) -> date:
        if v.weekday() != 0:
            raise ValueError("supports.cadence_anchor must be a Monday")
        return v


class SizingCfg(_Strict):
    max_slot_multiple: PositiveFloat


class VolTargetCfg(_Strict):
    window_days: PositiveInt
    max_vol: PositiveFloat
    target_vol: PositiveFloat
    min_k: Frac


class ConstraintsCfg(_Strict):
    max_single_stock: Frac
    max_single_altcoin: Frac
    max_sector_of_equity_sleeve: Frac
    redundancy_max_corr: Frac
    redundancy_window_days: PositiveInt
    protected_exempt_redundancy: bool
    protected_exempt_liquidity: bool
    max_adv_fraction: dict[Literal["equity", "etf", "crypto"], Frac]
    adv_window_days: dict[Literal["equity", "etf", "crypto"], PositiveInt]
    earnings_blackout_sessions: NonNegativeInt
    min_trade: Frac
    switching_hurdle: Frac
    hysteresis_exit_c: Frac
    hysteresis_exit_runs: PositiveInt


class TierExitCfg(_Strict):
    """One tier's exit row; ``None`` means that rule doesn't apply to the tier."""

    stop_atr: PositiveFloat | None = None
    trail_atr: PositiveFloat | None = None
    trail_after_gain_atr: NonNegativeFloat | None = None
    trail_from_peak_pct: Frac | None = None
    partial_at_atr: PositiveFloat | None = None
    partial_fraction: Frac | None = None
    time_limit_sessions: PositiveInt | None = None
    time_limit_days: PositiveInt | None = None
    min_hold_sessions: NonNegativeInt | None = None
    signal_exit_c: Frac
    signal_exit_runs: PositiveInt


class BandsCfg(_Strict):
    core_rel: Frac
    core_abs: Frac
    sleeve_drift: dict[Literal["equity", "crypto"], Frac]


class BreakersCfg(_Strict):
    daily_loss: Frac
    dd_scale: Frac
    dd_scale_factor: Frac
    dd_stops_only: Frac
    stale_feed_sessions: PositiveInt
    disagree_max_std: Frac
    disagree_scale: Frac
    max_order: Frac
    max_limit_dev: Frac


class RulesBacktestCfg(_Strict):
    start: date
    end: date
    fill: Literal["vwap", "open"]
    fill_fallback: Literal["vwap", "open"]
    sensitivity_fills: list[Literal["vwap", "open"]]
    fractional: bool
    delist_haircut: Frac  # fraction of the last close lost when a held name loses its price


class BaselineCfg(_Strict):
    min_train_rows: PositiveInt  # isotonic fit needs at least this many rows per fold and class


class InputsCfg(_Strict):
    feature_versions: dict[str, PositiveInt]
    default_version: PositiveInt
    adv_window_days: dict[AssetClass, PositiveInt]
    returns_rows: PositiveInt
    warmup_days: PositiveInt
    fill_lookahead_days: PositiveInt
    fcf_quarters: PositiveInt
    max_price_staleness_sessions: PositiveInt  # px is forward-filled at most this many sessions


class RulesCfg(_Strict):
    nav: PositiveFloat
    epoch_start: date | None = None
    inputs: InputsCfg
    block_same_session_round_trip: bool
    allocation: AllocationCfg
    modes: ModesCfg
    opportunity: OpportunityPaybackCfg
    tiers: dict[TierName, TierCfg]
    crypto_core_weights: dict[str, Frac]
    crypto_core_below_sma200_scale: Frac = 1.0
    eligibility: EligibilityCfg
    supports: SupportsCfg
    sizing: SizingCfg
    vol_target: VolTargetCfg
    constraints: ConstraintsCfg
    exits: dict[Literal["leaders", "standards", "satellites", "asymmetric", "crypto_risk"],
                TierExitCfg]  # fmt: skip
    bands: BandsCfg
    order_cap: PositiveInt
    breakers: BreakersCfg
    backtest: RulesBacktestCfg
    baseline: BaselineCfg

    @model_validator(mode="after")
    def _consistent(self) -> RulesCfg:
        missing = set(TierName.__args__) - set(self.tiers)
        if missing:
            raise ValueError(f"rules.tiers is missing {sorted(missing)}")
        core = self.tiers["crypto_core"]
        if abs(sum(self.crypto_core_weights.values()) - core.budget) > 1e-9:
            raise ValueError("crypto_core_weights must sum to tiers.crypto_core.budget")
        if len(self.crypto_core_weights) != core.slots:
            raise ValueError("crypto_core_weights needs one weight per crypto_core slot")
        # the asymmetric slot is funded from cash (to opportunity.cash_floor), not from the budgets
        budgets = sum(t.budget for n, t in self.tiers.items() if n != "asymmetric")
        if budgets + self.modes.normal.cash_target > 1.0 + 1e-9:
            raise ValueError("rules.tiers budgets (ex asymmetric) + cash target exceed 1")
        return self


# ---------------------------------------------------------------- execution (Phase 6)
class ExecScheduleCfg(_Strict):
    preopen: str
    place: str
    sweep: str
    rules: str
    fills_every_min: PositiveInt
    crypto_every_min: PositiveInt

    @field_validator("preopen", "place", "sweep", "rules")
    @classmethod
    def _hhmm(cls, v: str) -> str:
        return _check_hhmm(v)


class ExecReportCfg(_Strict):
    slippage_alert_bps: PositiveFloat
    min_fills: PositiveInt
    worst_n: PositiveInt
    dir: str
    weekly: WeeklyCfg


class PreopenVixCfg(_Strict):
    url: str
    max_age_min: PositiveInt


class ExecutionCfg(_Strict):
    schedule_et: ExecScheduleCfg
    crypto_watchdog_min: PositiveInt
    entry_max_open_min: PositiveInt
    held_add_target_quantile: float = Field(default=0.85, gt=0, lt=1)
    preopen_vix: PreopenVixCfg
    entry_limit_atr: PositiveFloat
    marketable_pct: PositiveFloat
    crypto_stop_limit_atr: PositiveFloat
    crypto_entry_cancel_hours: PositiveInt
    qty_decimals: PositiveInt
    fractional_equities: bool = False
    min_notional_usd: PositiveFloat
    max_order_nav_frac: float = Field(gt=0, lt=1)
    max_limit_dev_from_last: float = Field(gt=0, lt=1)
    qty_tolerance: PositiveFloat
    unknown_position_stop_atr: PositiveFloat
    late_after_min: PositiveInt
    max_quote_age_sec: PositiveFloat
    cancel_wait_tries: PositiveInt
    cancel_wait_pause_sec: PositiveFloat
    first_fill_lookback_days: PositiveInt
    fill_overlap_min: PositiveInt
    report: ExecReportCfg


# ---------------------------------------------------------------- models (Phase 7)
SLOT_NAMES = (
    "svm",
    "llm",
    "delta_mlp",
    "mlp",
    "cnn1",
    "cnn2",
    "transformer",
    "polymarket",
    "meta",
    "market_transformer",
)


class AugmentCfg(_Strict):
    bootstrap: bool
    mixup: bool
    mean_block: PositiveInt
    mixup_alpha: PositiveFloat


class ModelDefaults(_Strict):
    lr: PositiveFloat
    weight_decay: NonNegativeFloat
    grad_clip: PositiveFloat
    dropout: float = Field(ge=0, lt=1)
    max_epochs: PositiveInt
    patience: PositiveInt
    min_delta: NonNegativeFloat  # a val-loss drop smaller than this isn't an improvement
    val_frac: float = Field(gt=0, lt=0.5)  # tail of a fold's training rows for early stopping
    cal_frac: float = Field(ge=0, lt=0.5)  # tail after that for calibration (0 = none)
    batch_size: PositiveInt
    accum_steps: PositiveInt
    seeds: PositiveInt
    calibration: Literal["temperature", "isotonic", "none"]
    augmentation: AugmentCfg
    gpu: Literal[0, 1] | None
    split: Literal["none", "pp", "ep"]
    split_ratio: list[PositiveInt] = Field(min_length=2, max_length=2)
    compile: Literal["auto", "off"]
    checkpointing: bool
    fused_ce: bool


class ModelSettings(ModelDefaults):
    """A slot's resolved settings: defaults merged with its overrides."""

    kind: Literal["relevance", "llm", "delta", "vote", "meta", "price"]


class ResourcesCfg(_Strict):
    ram_cap_gb: PositiveFloat
    train_blackout_et: list[str] = Field(min_length=2, max_length=2)
    num_workers: NonNegativeInt
    pin_memory_mb: PositiveInt
    devices: list[NonNegativeInt] = Field(default_factory=lambda: [0], min_length=1)

    @field_validator("train_blackout_et")
    @classmethod
    def _hhmm(cls, v: list[str]) -> list[str]:
        return [_check_hhmm(t) for t in v]

    @field_validator("devices")
    @classmethod
    def _unique_devices(cls, v: list[int]) -> list[int]:
        if len(set(v)) != len(v):
            raise ValueError(f"resources.devices must be unique, got {v}")
        return v


class ModelsNewsCfg(_Strict):
    quota_per_day: PositiveInt
    window_hours: PositiveInt


class TokenizerCfg(_Strict):
    vocab: PositiveInt
    min_frequency: PositiveInt
    special: list[str] = Field(min_length=1)


class NgramCfg(_Strict):
    n: list[PositiveInt] = Field(min_length=2, max_length=2)
    top_k: PositiveInt
    rebuild: Literal["weekly"]
    hash_bits: int = Field(ge=10, le=26)


class SvmCfg(_Strict):
    hidden: PositiveInt
    layers: PositiveInt
    label_sigma: PositiveFloat
    keep_p: float = Field(gt=0, lt=1)
    keep_top: NonNegativeInt
    min_labeled: PositiveInt
    max_chars: PositiveInt
    ngram: NgramCfg


class LlmPretrainCfg(_Strict):
    corpus_dir: str
    ckpt_dir: str
    fineweb_dataset: str
    fineweb_config: str
    fineweb_tokens: PositiveFloat
    edgar_tokens: PositiveFloat
    shard_tokens: PositiveInt
    val_frac: float = Field(gt=0, lt=0.5)
    micro_batch: PositiveInt
    grad_accum: PositiveInt
    lr: PositiveFloat
    min_lr: NonNegativeFloat
    warmup_steps: NonNegativeInt
    weight_decay: NonNegativeFloat
    grad_clip: PositiveFloat
    eval_every: PositiveInt
    eval_batches: PositiveInt
    ckpt_every: PositiveInt
    seed: NonNegativeInt


class LlmFinetuneCfg(_Strict):
    ckpt_dir: str
    max_text_tokens: PositiveInt
    epochs: PositiveInt
    micro_batch: PositiveInt
    grad_accum: PositiveInt
    lr: PositiveFloat
    min_lr: NonNegativeFloat
    warmup_frac: float = Field(ge=0, lt=0.5)
    weight_decay: NonNegativeFloat
    grad_clip: PositiveFloat
    val_frac: float = Field(gt=0, lt=0.5)
    embargo_days: NonNegativeInt
    lang_loss_weight: PositiveFloat
    delta_loss_weight: PositiveFloat
    seed: NonNegativeInt


class LlmInferCfg(_Strict):
    max_articles_per_source: PositiveInt
    ticker_threshold: float = Field(gt=0, lt=1)
    keyword_threshold: float = Field(gt=0, lt=1)
    max_keywords: PositiveInt
    news_feature_version_offset: PositiveInt
    kv_block_size: PositiveInt
    max_chars: PositiveInt
    lookback_days: PositiveInt


class LlmCfg(_Strict):
    layers: PositiveInt
    heads: PositiveInt
    d: PositiveInt
    activation: Literal["relu", "gelu", "swiglu"]
    attn_residuals: bool
    context: Literal["full", "hybrid"]
    max_finetune_hours: PositiveFloat
    pretrain_ctx: PositiveInt
    pretrain_tokens: PositiveFloat
    sentiment_bins: PositiveInt
    huber_delta: PositiveFloat
    delta_clip: PositiveFloat
    delta_top_frac: float = Field(gt=0, le=1)
    catalyst_top_frac: float = Field(gt=0, le=1)
    catalyst_days: PositiveInt
    risk_article_share: float = Field(gt=0, le=1)
    events: list[str] = Field(min_length=2)
    pretrain: LlmPretrainCfg
    finetune: LlmFinetuneCfg
    infer: LlmInferCfg
    event_8k_items: dict[str, str]
    event_keywords: dict[str, list[str]]

    @model_validator(mode="after")
    def _known_events(self) -> LlmCfg:
        if self.d % self.heads:
            raise ValueError("llm.d must be divisible by llm.heads")
        if "other" not in self.events:
            raise ValueError("llm.events must include 'other'")
        bad = (set(self.event_8k_items.values()) | set(self.event_keywords)) - set(self.events)
        if bad:
            raise ValueError(f"llm event maps name unknown events: {sorted(bad)}")
        return self


class VoteMlpCfg(_Strict):
    window_days: int = Field(ge=1)
    hidden: int = Field(ge=1)
    layers: int = Field(ge=1)
    activation: Literal["tanh", "relu", "gelu"] = "tanh"
    init: Literal["xavier_normal", "kaiming_normal"] = "xavier_normal"
    skip_connections: bool = False
    input_mode: Literal["cross_section", "full"] = "cross_section"
    separate_market_heads: bool = True
    micro_batch: int = Field(ge=1)


class VoteCnn1Cfg(_Strict):
    window_days: int = Field(ge=1)
    channels: list[int] = Field(min_length=1)
    kernel: int = Field(ge=1)
    pool: int = Field(ge=1)
    activation: Literal["gelu", "relu", "tanh", "silu", "mish"] = "gelu"
    init: Literal["xavier_normal", "kaiming_normal"] = "xavier_normal"
    spp_levels: list[int] = Field(min_length=1)
    use_spp: bool = True
    row_order: Literal["family", "correlation"] = "family"
    row_mode: Literal["cross_section", "full"] = "cross_section"
    conv_dim: Literal[1, 2] = 2
    temporal_1d: bool = False
    drop_constant_families: list[str] = Field(default_factory=list)
    scaler_mode: Literal["pixel", "per_row"] = "pixel"
    warmup_frac: float = Field(default=0.0, ge=0.0, le=0.5)
    class_weight_mode: Literal["none", "balanced", "sqrt_balanced"] = "none"
    focal_gamma: float = Field(default=0.0, ge=0.0)
    directional_loss_weight: float = Field(default=0.0, ge=0.0)
    aux_ret_loss_weight: float = Field(default=0.0, ge=0.0)
    separate_market_models: bool = False
    micro_batch: int = Field(ge=1)


class VoteTransformerCfg(_Strict):
    window_days: int = Field(ge=1)
    layers: int = Field(ge=1)
    heads: int = Field(ge=1)
    d: int = Field(ge=1)
    activation: Literal["gelu", "relu"] = "gelu"
    conv_kernel: int = Field(ge=1)
    attn_residuals: bool = False
    separate_market_heads: bool = False
    aux_ret_loss_weight: float = Field(default=0.0, ge=0.0)
    max_digest_tokens: int = Field(default=512, ge=1)
    digest_len_bucket: int = Field(default=64, ge=1)
    vocab_min_df: int = Field(default=5, ge=1)
    vocab_max_size: int = Field(default=2000, ge=1)
    min_news_months: int = Field(ge=0)
    micro_batch: int = Field(ge=1)

    @model_validator(mode="after")
    def _divisible(self) -> VoteTransformerCfg:
        if self.d % self.heads != 0:
            raise ValueError(f"votes.transformer.d ({self.d}) must divide by heads ({self.heads})")
        return self


class VoteCnn2Cfg(_Strict):
    window_days: int = Field(ge=1)
    channels: list[int] = Field(min_length=1)
    kernel: int = Field(ge=1)
    pool: int = Field(ge=1)
    activation: Literal["gelu", "relu", "tanh", "silu", "mish"] = "gelu"
    init: Literal["xavier_normal", "kaiming_normal"] = "xavier_normal"
    spp_levels: list[int] = Field(min_length=1)
    use_spp: bool = True
    vocab_top_k: int = Field(ge=1)
    min_df: int = Field(default=1, ge=1)
    include_crypto_rows: bool = True
    separate_market_models: bool = False
    use_article_text_keywords: bool = False
    temporal_1d: bool = False
    feature_mode: Literal["keywords", "structured_events"] = "keywords"
    weight_lookback_days: int = Field(default=21, ge=1)
    weight_power: float = Field(default=0.75, gt=0.0, le=2.0)
    weight_clip_min: float = Field(default=0.1, gt=0.0)
    weight_clip_max: float = Field(default=15.0, gt=0.0)
    intensity_z_window: int = Field(default=20, ge=2)
    include_market_context: bool = False
    scaler_mode: Literal["pixel", "per_channel_log1p", "per_row"] = "pixel"
    warmup_frac: float = Field(default=0.0, ge=0.0, le=0.5)
    class_weight_mode: Literal["none", "balanced", "sqrt_balanced"] = "none"
    focal_gamma: float = Field(default=0.0, ge=0.0)
    directional_loss_weight: float = Field(default=0.0, ge=0.0)
    aux_ret_loss_weight: float = Field(default=0.0, ge=0.0)
    min_news_months: int = Field(ge=0)
    micro_batch: int = Field(ge=1)


class VotePolymarketCfg(_Strict):
    window_days: int = Field(ge=1)
    hidden: int = Field(ge=1)
    layers: int = Field(ge=1)
    activation: Literal["tanh", "relu", "gelu"] = "tanh"
    init: Literal["xavier_normal", "kaiming_normal"] = "xavier_normal"
    skip_connections: bool = False
    input_mode: Literal["cross_section", "full"] = "cross_section"
    separate_market_heads: bool = True
    poly_branch_dim: int = Field(default=64, ge=1)
    min_months: int = Field(ge=0)
    micro_batch: int = Field(ge=1)


class VotesCfg(_Strict):
    panel_dir: str
    mlp: VoteMlpCfg
    cnn1: VoteCnn1Cfg
    transformer: VoteTransformerCfg
    cnn2: VoteCnn2Cfg
    polymarket: VotePolymarketCfg


class MetaModelCfg(_Strict):
    layers: int = Field(ge=1)
    heads: int = Field(ge=1)
    d: int = Field(ge=1)
    activation: Literal["relu", "gelu"] = "relu"
    huber_delta: float = Field(gt=0)
    rank_loss_weight: float = Field(default=0.0, ge=0.0)
    rank_loss_type: Literal["listnet", "corr"] = "listnet"
    rank_temperature: float = Field(default=1.0, gt=0.0)
    warmup_frac: float = Field(default=0.1, ge=0.0, lt=0.5)
    include_regime: bool = True
    include_portfolio_weight: bool = True
    align_to_oof_votes: bool = True
    compact_include_xs: bool = False
    compact_include_adj_delta: bool = False
    drop_vote_slots: list[str] = Field(default_factory=list)
    isotonic_eps: float = Field(default=0.02, ge=0.0, lt=0.5)
    calibration_method: Literal["platt", "isotonic"] = "isotonic"
    calibration_per_market: bool = False
    calibration_platt_l2: float = Field(default=0.01, ge=0.0)
    calibration_final_source: Literal["oof", "cal"] = "cal"
    screened_only_equities: bool = True
    crypto_bypass_screen: bool = True
    micro_batch: int = Field(ge=1)

    @model_validator(mode="after")
    def _divisible(self) -> MetaModelCfg:
        if self.d % self.heads != 0:
            raise ValueError(f"meta.d ({self.d}) must divide by heads ({self.heads})")
        return self


class MarketTransformerCfg(_Strict):
    layers: int = Field(ge=1)
    heads: int = Field(ge=1)
    d: int = Field(ge=1)
    activation: Literal["relu", "gelu"] = "relu"
    quantiles: list[float] = Field(min_length=1)
    target_quantile: float = Field(gt=0, lt=1)
    target_mode: Literal["favorable", "signed"] = "favorable"
    aux_side_weight: float = Field(ge=0)
    warmup_frac: float = Field(default=0.1, ge=0.0, lt=0.5)
    min_paper_fills: int = Field(ge=0)
    fill_rate_tol: float = Field(gt=0, le=1)
    lookback_bars: int = Field(ge=1)
    target_clip: float = Field(default=0.25, gt=0, le=1.0)
    micro_batch: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate(self) -> MarketTransformerCfg:
        if self.d % self.heads != 0:
            raise ValueError(
                f"market_transformer.d ({self.d}) must divide by heads ({self.heads})"
            )
        if any(not (0.0 < q < 1.0) for q in self.quantiles):
            raise ValueError("market_transformer.quantiles must all be in (0, 1)")
        if sorted(self.quantiles) != list(self.quantiles):
            raise ValueError("market_transformer.quantiles must be sorted ascending")
        if self.target_quantile not in self.quantiles:
            raise ValueError("market_transformer.target_quantile must be in quantiles")
        return self


class DeltaMlpCfg(_Strict):
    """Standalone Stage B3 price-modification MLP (decoupled from LLM weights)."""

    hidden: PositiveInt = 256
    layers: PositiveInt = 3
    digest_dim: PositiveInt = 64
    keyword_hash_dim: PositiveInt = 128
    activation: Literal["gelu", "silu", "relu"] = "silu"
    delta_clip: PositiveFloat = 1.0
    huber_delta: PositiveFloat = 0.1
    delta_top_frac: float = Field(default=0.2, gt=0, le=1)
    catalyst_top_frac: float = Field(default=0.05, gt=0, le=1)
    catalyst_days: PositiveInt = 5
    risk_article_share: float = Field(default=0.25, gt=0, le=1)
    news_feature_version_offset: PositiveInt = 1000
    lookback_days: PositiveInt = 5
    micro_batch: PositiveInt = 32
    val_frac: float = Field(default=0.15, gt=0, lt=0.5)
    embargo_days: NonNegativeInt = 5
    seed: NonNegativeInt = 42


class ModelsCfg(_Strict):
    defaults: ModelDefaults
    slots: dict[str, dict[str, Any]]  # raw overrides; validated eagerly below
    resources: ResourcesCfg
    news: ModelsNewsCfg
    tokenizer: TokenizerCfg
    svm: SvmCfg
    llm: LlmCfg
    delta_mlp: DeltaMlpCfg = DeltaMlpCfg()
    votes: VotesCfg
    meta: MetaModelCfg
    market_transformer: MarketTransformerCfg

    def for_slot(self, name: str) -> ModelSettings:
        if name not in self.slots:
            raise ConfigError(f"unknown model slot {name!r}")
        return ModelSettings.model_validate({**self.defaults.model_dump(), **self.slots[name]})

    @model_validator(mode="after")
    def _slots(self) -> ModelsCfg:
        if set(self.slots) != set(SLOT_NAMES):
            raise ValueError(f"models.slots must be exactly {SLOT_NAMES}")
        for n in self.slots:
            self.for_slot(n)  # unknown override keys / bad values fail here
        return self


# ---------------------------------------------------------------- go_live.yaml
class GoLiveTargetsCfg(_Strict):
    hands_off_annual_return: float = Field(gt=0)
    aggressive_two_month_return: float = Field(gt=0)


class GoLiveGateCfg(_Strict):
    min_paper_days: int = Field(ge=1)
    min_trading_days: int = Field(ge=1)
    max_dd_ratio: float = Field(gt=0)
    default_backtest_worst_dd: float = Field(gt=0, le=1)
    max_ic_se: float = Field(ge=0)
    min_cum_return: float
    min_mean_weekly_return: float
    trailing_weeks: int = Field(ge=1)
    min_positive_week_frac: float = Field(ge=0, le=1)
    benchmark_symbol: str = Field(min_length=1)
    down_market_alpha_strong_bps: float = Field(ge=0)
    report_dir: str = Field(min_length=1)


class GoLiveKillSwitchCfg(_Strict):
    default_cancel_open: bool = True
    default_flatten: bool = False


class GoLiveCfg(_Strict):
    enabled: bool = False
    broker: str = Field(min_length=1)
    initial_capital_usd: PositiveFloat
    max_capital_usd: PositiveFloat
    ramp_schedule: list[dict[str, Any]] = []
    targets: GoLiveTargetsCfg
    gate: GoLiveGateCfg
    kill_switch: GoLiveKillSwitchCfg

    @model_validator(mode="after")
    def _cap_bounds(self) -> GoLiveCfg:
        if self.max_capital_usd < self.initial_capital_usd:
            raise ValueError("go_live.max_capital_usd must be >= initial_capital_usd")
        return self


class DashboardCfg(_Strict):
    host: str = "127.0.0.1"
    port: int = Field(default=8420, ge=1, le=65535)
    ws_poll_ms: int = Field(default=500, ge=50, le=10000)
    status_push_ms: int = Field(default=5000, ge=500, le=60000)
    command_poll_s: int = Field(default=10, ge=1, le=300)
    benchmark_ticker: str = Field(default="SPY", min_length=1)
    log_tail_lines: int = Field(default=400, ge=10, le=5000)
    max_3d_points: int = Field(default=600, ge=50, le=5000)
    default_mode: Literal["portfolio", "day_trading"] = "portfolio"
    cors_origins: list[str] = Field(default_factory=list)


    # ---------------------------------------------------------------- root
class Config(_Strict):
    db: DbCfg
    app: AppCfg
    backup: BackupCfg
    calendar: CalendarCfg
    collect: CollectCfg
    aliases: AliasesCfg
    features: FeaturesCfg
    sic_to_gics: SicToGicsCfg
    cik_overrides: CikOverridesCfg
    sector_overrides: SectorOverridesCfg
    labels: LabelsCfg
    validation: ValidationCfg
    rules: RulesCfg
    execution: ExecutionCfg
    models: ModelsCfg
    go_live: GoLiveCfg
    dashboard: DashboardCfg = Field(default_factory=DashboardCfg)


# ---------------------------------------------------------------- secrets
class Secrets(_Strict):
    postgres_user: str = "qt"
    postgres_password: SecretStr | None = None
    database_url: SecretStr | None = None
    backup_database_url: SecretStr | None = None
    ntfy_topic: SecretStr | None = None
    alpaca_api_key_id: SecretStr | None = None
    alpaca_api_secret_key: SecretStr | None = None
    fred_api_key: SecretStr | None = None
    congress_api_key: SecretStr | None = None
    coingecko_demo_api_key: SecretStr | None = None
    sosovalue_api_key: SecretStr | None = None
    finnhub_api_key: SecretStr | None = None
    sec_edgar_user_agent: SecretStr | None = None  # contains Dom's contact email: keep secret
    live_broker_api_key: SecretStr | None = None
    live_broker_api_secret: SecretStr | None = None
    live_broker_base_url: SecretStr | None = None

    def has(self, name: str) -> bool:
        """True if the secret field ``name`` is set to a non-empty value."""
        v = getattr(self, name)
        if v is None:
            return False
        return bool(v.get_secret_value() if isinstance(v, SecretStr) else v)

    @field_validator("alpaca_api_key_id")
    @classmethod
    def _paper_key(cls, v: SecretStr | None) -> SecretStr | None:
        if v is not None and v.get_secret_value() and not v.get_secret_value().startswith("PK"):
            raise ValueError("ALPACA_API_KEY_ID must be a PAPER key (starts with 'PK')")
        return v


def _secrets_from_env() -> Secrets:
    def get(name: str) -> str | None:
        val = os.environ.get(name)
        return val if val else None

    raw = {
        "postgres_user": get("POSTGRES_USER") or "qt",
        "postgres_password": get("POSTGRES_PASSWORD"),
        "database_url": get("DATABASE_URL"),
        "backup_database_url": get("BACKUP_DATABASE_URL"),
        "ntfy_topic": get("NTFY_TOPIC"),
        "alpaca_api_key_id": get("ALPACA_API_KEY_ID"),
        "alpaca_api_secret_key": get("ALPACA_API_SECRET_KEY"),
        "fred_api_key": get("FRED_API_KEY"),
        "congress_api_key": get("CONGRESS_API_KEY"),
        "coingecko_demo_api_key": get("COINGECKO_DEMO_API_KEY"),
        "sosovalue_api_key": get("SOSOVALUE_API_KEY"),
        "finnhub_api_key": get("FINNHUB_API_KEY"),
        "sec_edgar_user_agent": get("SEC_EDGAR_USER_AGENT"),
        "live_broker_api_key": get("LIVE_BROKER_API_KEY"),
        "live_broker_api_secret": get("LIVE_BROKER_API_SECRET"),
        "live_broker_base_url": get("LIVE_BROKER_BASE_URL"),
    }
    try:
        return Secrets(**raw)
    except Exception as e:  # pydantic ValidationError -> ConfigError, without echoing values
        raise ConfigError(f"invalid secrets in environment: {_errors(e)}") from None


# ---------------------------------------------------------------- loader
@dataclass(frozen=True)
class Settings:
    profile: str
    config: Config
    secrets: Secrets
    config_hash: str


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overlay`` onto ``base``. Overlay keys must already exist in base."""
    out = dict(base)
    for k, v in overlay.items():
        if k not in base:
            raise ConfigError(f"profile key '{k}' does not exist in the base config")
        if isinstance(v, dict) and isinstance(base[k], dict):
            out[k] = deep_merge(base[k], v)
        else:
            out[k] = v
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path.name} must contain a mapping")
    return data


def config_hash(resolved: dict[str, Any]) -> str:
    canonical = json.dumps(resolved, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _errors(e: Exception) -> str:
    errs = getattr(e, "errors", None)
    if callable(errs):
        return "; ".join(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in errs())
    return str(e)


def _load_layered_env(root_env: Path, local_env: Path) -> None:
    """Load shared monorepo ``.env`` overlaid by per-pipeline ``.env`` (keeping ``os.environ``)."""
    merged: dict[str, str | None] = {}
    if root_env.exists():
        merged.update(dotenv_values(root_env))
    if local_env.exists() and local_env.resolve() != root_env.resolve():
        merged.update(dotenv_values(local_env))
    for k, v in merged.items():
        if v is not None and k not in os.environ:
            os.environ[k] = v


def load(
    profile: str | None = None,
    config_dir: Path | None = None,
    env_file: Path | None = None,
) -> Settings:
    config_dir = config_dir or CONFIG_DIR
    if env_file is not None:
        if env_file.exists():
            load_dotenv(env_file, override=False)
    else:
        _load_layered_env(ROOT_ENV_FILE, LOCAL_ENV_FILE)

    profile = profile or os.environ.get("QT_PROFILE") or DEFAULT_PROFILE
    if profile not in PROFILES:
        raise ConfigError(f"unknown profile '{profile}', expected one of {PROFILES}")

    base: dict[str, Any] = {p.stem: _read_yaml(p) for p in visible_files(config_dir, "*.yaml")}
    overlay_path = config_dir / "profiles" / f"{profile}.yaml"
    overlay = _read_yaml(overlay_path) if overlay_path.exists() else {}
    resolved = deep_merge(base, overlay)

    # Env port overrides keep docker-compose and the app pointing at the same ports.
    db = resolved.get("db", {})
    for env_name, key in (("QT_DB_PORT", "port"), ("QT_DB_BACKUP_PORT", "backup_port")):
        if os.environ.get(env_name) and isinstance(db, dict):
            db[key] = int(os.environ[env_name])

    try:
        cfg = Config.model_validate(resolved)
    except Exception as e:
        raise ConfigError(f"invalid config (profile={profile}): {_errors(e)}") from None

    return Settings(
        profile=profile,
        config=cfg,
        secrets=_secrets_from_env(),
        config_hash=config_hash({"profile": profile, **cfg.model_dump()}),
    )
