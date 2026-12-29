"""Strict YAML configuration & paper-only secret loader for day_trader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import dotenv_values, load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

from dt.common.paths import (
    CONFIG_DIR,
    LOCAL_ENV_FILE,
    ROOT_ENV_FILE,
    visible_files,
)

ALPACA_PAPER_BASE_URL = "https://paper-api.alpaca.markets"
EXECUTION_MODE_LOCKED = "PAPER_SIM_ONLY"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------------------------------------------------------------- data.yaml
class DbConfig(_Strict):
    host: str
    port: int
    backup_port: int
    name: str
    schema_name: str = Field(alias="schema")
    pm_schema: str
    connect_timeout_s: int = Field(ge=1)

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class CalendarConfig(_Strict):
    exchange: str
    tz: str
    rth_open_et: str
    first_decision_et: str
    rth_close_et: str
    early_close_et: str
    flat_by_et: str
    early_flat_by_et: str
    moc_cutoff_et: str


class TierBDatabentoConfig(_Strict):
    dataset: str
    root_symbols: list[str]
    mbo_ring_len: int = Field(ge=16)
    mbp_levels: int = Field(ge=1, le=20)
    raw_dir: str
    roll_volume_crossover_sessions: int = Field(ge=1)


class TierCAlpacaConfig(_Strict):
    data_url: str
    ws_iex_url: str
    hist_feed: Literal["sip", "iex"]
    live_feed: Literal["iex"]
    recent_guard_min: int = Field(ge=15)
    start_date: str
    etfs: list[str]
    constituent_count: int = Field(ge=1)
    page_limit: int = Field(ge=1, le=10000)


class TierCYahooConfig(_Strict):
    symbols: list[str]
    interval: str
    poll_timeout_s: float = Field(gt=0)
    basis_ratio_spy_to_es: float = Field(gt=0)


class TierCFreeConfig(_Strict):
    alpaca: TierCAlpacaConfig
    yahoo: TierCYahooConfig


class Exp030BackfillCfg(_Strict):
    core_start_date: str = "2022-01-03"
    core_end_date: str = "2026-12-24"
    sp500_start_date: str = "2026-01-02"
    sp500_end_date: str = "2026-12-24"
    dev_end_date: str = "2026-09-30"
    val_start_date: str = "2026-04-01"
    oos_start_date: str = "2026-10-01"
    core_etfs: list[str] = Field(
        default_factory=lambda: [
            "SPY",
            "SH",
            "IVV",
            "VOO",
            "RSP",
            "TLT",
            "IEF",
            "HYG",
            "FXY",
            "VIXY",
        ]
    )
    sector_etfs: list[str] = Field(
        default_factory=lambda: [
            "XLK",
            "XLF",
            "XLV",
            "XLY",
            "XLC",
            "XLI",
            "XLP",
            "XLE",
            "XLU",
            "XLRE",
            "XLB",
        ]
    )
    db_insert_etfs: list[str] = Field(
        default_factory=lambda: ["SPY", "SH", "TLT", "IEF", "HYG", "FXY", "RSP"]
    )
    alpaca_adjustment: Literal["raw", "split", "dividend", "all"] = "all"
    max_rps: float = Field(default=1.28, gt=0.0, le=3.0)
    multi_symbol_batch_size: int = Field(default=25, ge=1, le=100)
    yahoo_range: str = "7d"
    core_parquet_dir: str = "data/equity_1m_core"
    yahoo_parquet_dir: str = "data/yahoo_1m"
    sp500_parquet_dir: str = "data/sp500_1m_2026"
    processed_dir: str = "data/processed_exp030"


class Exp032BackfillCfg(_Strict):
    core_start_date: str = "2020-01-02"
    core_end_date: str = "2026-12-24"
    sp500_start_date: str = "2020-01-02"
    sp500_end_date: str = "2026-12-24"
    dev_end_date: str = "2026-09-30"
    val_start_date: str = "2026-04-01"
    oos_start_date: str = "2026-10-01"
    core_etfs: list[str] = Field(
        default_factory=lambda: [
            "SPY",
            "SH",
            "IVV",
            "VOO",
            "RSP",
            "TLT",
            "IEF",
            "HYG",
            "FXY",
            "VIXY",
        ]
    )
    sector_etfs: list[str] = Field(
        default_factory=lambda: [
            "XLK",
            "XLF",
            "XLV",
            "XLY",
            "XLC",
            "XLI",
            "XLP",
            "XLE",
            "XLU",
            "XLRE",
            "XLB",
        ]
    )
    db_insert_etfs: list[str] = Field(
        default_factory=lambda: ["SPY", "SH", "TLT", "IEF", "HYG", "FXY", "RSP"]
    )
    alpaca_adjustment: Literal["raw", "split", "dividend", "all"] = "all"
    max_rps: float = Field(default=2.50, gt=0.0, le=3.0)
    multi_symbol_batch_size: int = Field(default=25, ge=1, le=100)
    yahoo_range: str = "7d"
    core_parquet_dir: str = "data/equity_1m_core_7y"
    legacy_core_parquet_dir: str = "data/equity_1m_core"
    yahoo_parquet_dir: str = "data/yahoo_1m"
    sp500_parquet_root: str = "data/sp500_1m_by_year"
    legacy_sp500_2026_dir: str = "data/sp500_1m_2026"
    v2_membership_parquet: str = (
        "../portfolio_manager/v2/data/clean/d12_sp500_membership/membership_intervals.parquet"
    )
    v2_articles_parquet: str = "../portfolio_manager/v2/data/clean/articles.parquet"
    processed_dir: str = "data/processed_exp032"
    model_bundle_dir: str = "models/exp032"


class LiveSessionCfg(_Strict):
    warmup_start_et: str = "09:25"
    shutdown_delay_min: int = Field(default=1, ge=0, le=30)
    history_bars_warmup: int = Field(default=160, ge=32, le=2000)
    l1_symbols: list[str] = Field(
        default_factory=lambda: [
            "SPY",
            "SH",
            "IVV",
            "VOO",
            "RSP",
            "TLT",
            "IEF",
            "HYG",
            "FXY",
            "VIXY",
        ]
    )
    bar_poll_etfs: list[str] = Field(
        default_factory=lambda: [
            "SPY",
            "SH",
            "IVV",
            "VOO",
            "RSP",
            "TLT",
            "IEF",
            "HYG",
            "FXY",
            "VIXY",
            "XLK",
            "XLF",
            "XLV",
            "XLY",
            "XLC",
            "XLI",
            "XLP",
            "XLE",
            "XLU",
            "XLRE",
            "XLB",
        ]
    )
    tick_flush_batch_size: int = Field(default=200, ge=1, le=10000)
    tick_flush_every_s: float = Field(default=5.0, gt=0.1, le=60.0)
    l1_ring_max_events: int = Field(default=4096, ge=256, le=65536)
    bar_poll_offset_s: float = Field(default=2.0, ge=0.0, le=30.0)
    ws_reconnect_backoff_s: float = Field(default=3.0, gt=0.1, le=60.0)
    inference_device: str = "cpu"
    default_checkpoint_dir: str = "models/exp032"
    forbidden_account_prefixes: list[str] = Field(default_factory=lambda: ["PA3BKC", "PA3BRJ"])


class DataFileCfg(_Strict):
    db: DbConfig
    calendar: CalendarConfig
    tier_b_databento: TierBDatabentoConfig
    tier_c_free: TierCFreeConfig
    exp030_backfill: Exp030BackfillCfg = Field(default_factory=Exp030BackfillCfg)
    exp032_backfill: Exp032BackfillCfg = Field(default_factory=Exp032BackfillCfg)
    live_session: LiveSessionCfg = Field(default_factory=LiveSessionCfg)


# ---------------------------------------------------------------- features.yaml
class BookAdapterCfg(_Strict):
    event_ring_len: int = Field(ge=16)
    lob_seq_len: int = Field(ge=16)
    lob_levels: int = Field(ge=1)
    wall_levels_per_side: int = Field(ge=1)
    vcrb_bin_ticks: int = Field(ge=1)
    vcrb_decay_halflife_min: float = Field(gt=0)
    tick_size_es: float = Field(gt=0)
    slow_stat_dim: int = Field(ge=1)


class StationarityCfg(_Strict):
    tffd_d_grid: list[float]
    tffd_adf_pval: float = Field(gt=0, lt=1)
    tffd_weight_thresh: float = Field(gt=0)
    tffd_max_lags: int = Field(ge=4)
    diurnal_sessions: int = Field(ge=2)
    diurnal_slots: int = Field(ge=10)
    diurnal_bipower_clip_sigma: float = Field(gt=0)
    modwt_wavelet: str
    modwt_levels: int = Field(ge=1, le=8)


class GeometryEntropyCfg(_Strict):
    fdispen_window: int = Field(ge=5)
    fdispen_classes: int = Field(ge=2)
    fdispen_emb_dim: int = Field(ge=1)
    rsig_window: int = Field(ge=3)
    rsig_channels: int = Field(ge=2)
    hy_window: int = Field(ge=3)
    bures_window: int = Field(ge=5)
    bures_sectors: int = Field(ge=2)
    bures_ridge: float = Field(gt=0)


class SpComplexCfg(_Strict):
    basis_ema_halflife_min: float = Field(gt=0)
    vix1d_freeze_hour_et: int = Field(ge=0, le=23)
    vix1d_stale_identical_bars: int = Field(ge=2)
    fcix_window_min: int = Field(ge=2)
    letf_leverage_pairs: list[tuple[float, float]]
    macro_release_times_et: list[str]
    fredformer_channels: int = Field(ge=4)
    fredformer_seq_len: int = Field(ge=16)
    candle_feature_dim: int = Field(ge=8)


class LabelsCfg(_Strict):
    horizon_min: int = Field(ge=1)
    pt_vol_mult: float = Field(gt=0)
    sl_vol_mult: float = Field(gt=0)
    min_barrier_ticks: int = Field(ge=1)
    stoikov_levels: int = Field(ge=1)
    vol_ewma_span_min: int = Field(ge=2)


class FeaturesFileCfg(_Strict):
    book_adapter: BookAdapterCfg
    stationarity: StationarityCfg
    geometry_entropy: GeometryEntropyCfg
    sp_complex: SpComplexCfg
    labels: LabelsCfg


# ---------------------------------------------------------------- models.yaml
class OofCfg(_Strict):
    n_splits: int = Field(ge=2)
    purge_minutes: int = Field(ge=1)
    embargo_minutes: int = Field(ge=1)
    min_train_sessions: int = Field(ge=1)


class MboFusionCfg(_Strict):
    event_vocab_size: int = Field(ge=2)
    event_cont_dim: int = Field(ge=1)
    slow_dim: int = Field(ge=1)
    d_model: int = Field(ge=8)
    n_heads: int = Field(ge=1)
    n_layers: int = Field(ge=1)
    latent_dim: int = Field(ge=4)
    dropout: float = Field(ge=0, lt=1)


class TlobCfg(_Strict):
    seq_len: int = Field(ge=8)
    feat_dim: int = Field(ge=4)
    d_model: int = Field(ge=8)
    n_heads: int = Field(ge=1)
    n_layers: int = Field(ge=1)
    latent_dim: int = Field(ge=4)
    dropout: float = Field(ge=0, lt=1)


class DeltaLagCfg(_Strict):
    max_stocks: int = Field(ge=2)
    lookback_bars: int = Field(ge=4)
    stock_feat_dim: int = Field(ge=2)
    max_lag: int = Field(ge=1)
    top_k_leaders: int = Field(ge=1)
    d_model: int = Field(ge=8)
    latent_dim: int = Field(ge=4)
    dropout: float = Field(ge=0, lt=1)


class FredFormerCfg(_Strict):
    seq_len: int = Field(ge=8)
    in_channels: int = Field(ge=2)
    horizon: int = Field(ge=1)
    d_model: int = Field(ge=8)
    n_heads: int = Field(ge=1)
    n_layers: int = Field(ge=1)
    nystrom_landmarks: int = Field(ge=2)
    latent_dim: int = Field(ge=4)
    dropout: float = Field(ge=0, lt=1)


class SundialFlowCfg(_Strict):
    seq_len: int = Field(ge=8)
    patch_len: int = Field(ge=1)
    in_channels: int = Field(ge=1)
    horizon: int = Field(ge=1)
    d_model: int = Field(ge=8)
    n_heads: int = Field(ge=1)
    n_layers: int = Field(ge=1)
    num_paths: int = Field(ge=4)
    euler_steps: int = Field(ge=1)
    bracket_grid_ticks: list[tuple[int, int]]
    latent_dim: int = Field(ge=4)


class CgcmaCfg(_Strict):
    bar_seq_len: int = Field(ge=4)
    bar_feat_dim: int = Field(ge=2)
    news_emb_dim: int = Field(ge=4)
    max_events: int = Field(ge=1)
    dedup_cosine_thresh: float = Field(gt=0, le=1)
    horizon: int = Field(ge=1)
    d_model: int = Field(ge=8)
    n_heads: int = Field(ge=1)
    latent_dim: int = Field(ge=4)


class MacroRegimeCfg(_Strict):
    num_regimes: int = Field(ge=2)
    state_dim: int = Field(ge=2)
    hidden_dim: int = Field(ge=8)
    memory_capacity: int = Field(ge=16)
    memory_key_dim: int = Field(ge=4)
    top_k_neighbors: int = Field(ge=1)
    latent_dim: int = Field(ge=4)


class GraphormerCfg(_Strict):
    past_candles: int = Field(ge=4)
    wall_nodes_per_side: int = Field(ge=1)
    specialist_nodes: int = Field(ge=1)
    candle_feat_dim: int = Field(ge=4)
    wall_feat_dim: int = Field(ge=2)
    portfolio_feat_dim: int = Field(ge=7)
    d_model: int = Field(ge=16)
    n_heads: int = Field(ge=1)
    n_layers: int = Field(ge=1)
    max_spatial_dist: int = Field(ge=2)
    skip_strides: list[int]
    num_modes: int = Field(ge=6, le=6)
    max_contracts: int = Field(ge=1)
    max_limit_offset_ticks: int = Field(ge=0)
    num_brackets: int = Field(ge=1)
    dropout: float = Field(ge=0, lt=1)


class ModelsFileCfg(_Strict):
    oof: OofCfg
    mbo_fusion: MboFusionCfg
    tlob: TlobCfg
    deltalag: DeltaLagCfg
    fredformer: FredFormerCfg
    sundial_flow: SundialFlowCfg
    cgcma: CgcmaCfg
    macro_regime: MacroRegimeCfg
    graphormer: GraphormerCfg


# ---------------------------------------------------------------- rl_train.yaml
class ContractSpecCfg(_Strict):
    unit_shares: float = Field(default=1.0, gt=0)
    point_value_usd: float = Field(gt=0)
    tick_size: float = Field(gt=0)
    tick_value_usd: float = Field(gt=0)
    exchange_fee_per_side_usd: float = Field(ge=0)
    initial_margin_usd: float = Field(gt=0)


class SimCfg(_Strict):
    default_symbol: Literal["SPY", "MES", "ES"]
    initial_cash_usd: float = Field(gt=0)
    wire_latency_bars: int = Field(ge=0)
    queue_ahead_fraction: float = Field(ge=0, le=1)
    adverse_selection_ticks: float = Field(ge=0)
    marketable_slippage_ticks: float = Field(ge=0)


class IqlCfg(_Strict):
    expectile_tau: float = Field(gt=0, lt=1)
    beta_advantage: float = Field(gt=0)
    discount_gamma: float = Field(gt=0, le=1)
    lr: float = Field(gt=0)
    batch_size: int = Field(ge=1)
    epochs: int = Field(ge=1)


class IqnCvarPpoCfg(_Strict):
    num_quantiles: int = Field(ge=4)
    cvar_alpha: float = Field(gt=0, lt=1)
    lambda_cvar: float = Field(ge=0)
    evt_threshold_quantile: float = Field(gt=0, lt=0.5)
    evt_min_exceedances: int = Field(ge=4)
    clip_eps: float = Field(gt=0, lt=1)
    gae_lambda: float = Field(gt=0, le=1)
    discount_gamma: float = Field(gt=0, le=1)
    entropy_coef: float = Field(ge=0)
    value_coef: float = Field(gt=0)
    lr: float = Field(gt=0)
    ppo_epochs: int = Field(ge=1)
    max_grad_norm: float = Field(gt=0)


class RlTrainFileCfg(_Strict):
    contracts: dict[str, ContractSpecCfg]
    sim: SimCfg
    iql: IqlCfg
    iqn_cvar_ppo: IqnCvarPpoCfg


# ---------------------------------------------------------------- risk_exec.yaml
class PaperLockCfg(_Strict):
    execution_mode: Literal["PAPER_SIM_ONLY"]
    alpaca_paper_url: str
    required_key_prefix: Literal["PK"]
    required_account_prefix: Literal["PA"]
    default_contract: Literal["SPY", "MES", "ES"]
    mirror_spy_shadow: bool
    route_alpaca_paper_orders: bool = False
    inverse_etf_symbol: str = "SH"

    @model_validator(mode="after")
    def _hard_paper_check(self) -> PaperLockCfg:
        if self.alpaca_paper_url != ALPACA_PAPER_BASE_URL:
            raise ValueError(f"alpaca_paper_url must equal {ALPACA_PAPER_BASE_URL}")
        if self.execution_mode != EXECUTION_MODE_LOCKED:
            raise ValueError("Live trading is unreachable in code; must be PAPER_SIM_ONLY")
        return self


class FreshnessGateCfg(_Strict):
    max_quote_age_s: float = Field(gt=0)
    max_bar_age_s: float = Field(gt=0)
    scod_mahalanobis_max: float = Field(gt=0)


class CbfQpCfg(_Strict):
    max_contracts: int = Field(ge=1)
    max_daily_loss_usd: float = Field(gt=0)
    soft_drawdown_start_frac: float = Field(gt=0, lt=1)
    cbf_gamma: float = Field(gt=0, le=1)
    no_trade_band_min_edge_usd: float = Field(ge=0)
    no_trade_band_min_edge_bps: float | None = Field(default=None, ge=0)
    ellipsoid_pos_weight: float = Field(gt=0)
    ellipsoid_churn_weight: float = Field(gt=0)
    flat_by_et: str
    early_flat_by_et: str


class ValidationCfg(_Strict):
    cpcv_groups: int = Field(ge=3)
    cpcv_test_groups: int = Field(ge=1)
    purge_minutes: int = Field(ge=1)
    embargo_minutes: int = Field(ge=1)
    dsr_confidence: float = Field(gt=0, lt=1)
    ras_delta: float = Field(gt=0, lt=1)


class RiskExecFileCfg(_Strict):
    paper_lock: PaperLockCfg
    freshness: FreshnessGateCfg
    cbf_qp: CbfQpCfg
    validation: ValidationCfg


class DtSecrets(_Strict):
    postgres_user: str = "qt"
    postgres_password: SecretStr | None = None
    database_url: SecretStr | None = None
    alpaca_api_key_id: SecretStr | None = None
    alpaca_api_secret_key: SecretStr | None = None
    databento_api_key: SecretStr | None = None

    @field_validator("alpaca_api_key_id")
    @classmethod
    def _paper_key_only(cls, v: SecretStr | None) -> SecretStr | None:
        if v is not None and v.get_secret_value() and not v.get_secret_value().startswith("PK"):
            raise ValueError("ALPACA_API_KEY_ID must be a PAPER key starting with 'PK'")
        return v


class DtSettings(_Strict):
    data: DataFileCfg
    features: FeaturesFileCfg
    models: ModelsFileCfg
    rl_train: RlTrainFileCfg
    risk_exec: RiskExecFileCfg
    secrets: DtSecrets


def _load_layered_env(
    root_env: Path,
    local_env: Path,
    *,
    override_local: bool = False,
) -> None:
    merged: dict[str, str | None] = {}
    if root_env.exists():
        merged.update(dotenv_values(root_env))
    local_vals: dict[str, str | None] = {}
    if local_env.exists() and local_env.resolve() != root_env.resolve():
        local_vals = dict(dotenv_values(local_env))
        merged.update(local_vals)
    for k, v in merged.items():
        if v is None:
            continue
        if override_local and k in local_vals and local_vals[k] is not None:
            os.environ[k] = str(local_vals[k])
        elif k not in os.environ:
            os.environ[k] = v


def load_settings(
    config_dir: Path | None = None,
    env_file: Path | None = None,
    *,
    prefer_local_env: bool = False,
) -> DtSettings:
    """Load all day_trader YAML configs and paper-validated secrets."""
    cdir = config_dir or CONFIG_DIR
    if env_file is not None:
        if env_file.exists():
            load_dotenv(env_file, override=prefer_local_env)
    else:
        _load_layered_env(
            ROOT_ENV_FILE,
            LOCAL_ENV_FILE,
            override_local=prefer_local_env,
        )

    raw: dict[str, Any] = {}
    for p in visible_files(cdir, "*.yaml"):
        loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        raw[p.stem] = loaded

    if "data" in raw and isinstance(raw["data"].get("db"), dict):
        if os.environ.get("QT_DB_PORT"):
            raw["data"]["db"]["port"] = int(os.environ["QT_DB_PORT"])
        if os.environ.get("QT_DB_BACKUP_PORT"):
            raw["data"]["db"]["backup_port"] = int(os.environ["QT_DB_BACKUP_PORT"])

    def _env(k: str) -> str | None:
        val = os.environ.get(k)
        return val if val else None

    secrets = DtSecrets(
        postgres_user=_env("POSTGRES_USER") or "qt",
        postgres_password=_env("POSTGRES_PASSWORD"),
        database_url=_env("DATABASE_URL"),
        alpaca_api_key_id=_env("ALPACA_API_KEY_ID"),
        alpaca_api_secret_key=_env("ALPACA_API_SECRET_KEY"),
        databento_api_key=_env("DATABENTO_API_KEY"),
    )
    return DtSettings(**raw, secrets=secrets)
