"""Portfolio Manager v2 end-to-end 21-model live/paper pipeline runner (Wave 1, Task S2).

Executes all 21 models in strict ``contracts.wiring.EXECUTION_ORDER``, passing ONLY the exact
upstream score DataFrames and raw inputs permitted by ``WIRING_TABLE[model_id]``, strictly sliced
point-in-time (``known_time <= run_time``).

Safety guarantees:
  - CPU-locked while ``reports/data_gate.json`` is unsigned (``enforce_cpu_when_locked``).
  - Never trains on real data. ``--fake-data`` uses tiny CPU models / smoke-fits strictly on
    ``tests/fake_data/``.
  - Never touches ``.env``, API keys, or live broker endpoints.
  - Emits structured ``OrderIntent`` objects validated for valid level geometry
    (``0 < SL < entry < TP`` for longs; ``0 < TP < entry < SL`` for shorts), XNYS holiday-aware
    day-14 exit times, long-only crypto, repeat-held skip, ranker-vs-O1 disagreement skip,
    ``$2,000`` minimum short equity, easy-to-borrow check, ``3%`` short cap, and X1 alt-coin
    unlock.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml

from contracts.asof import filter_pit, slice_articles_pit, slice_order_book_pit
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps, write_parquet
from contracts.validators import (
    _to_utc_ts,
    validate_articles,
    validate_order_book,
    validate_scores,
    validate_series,
)
from contracts.wiring import EXECUTION_ORDER, WIRING_TABLE, validate_wiring_inputs
from src.backtest.simulator import compute_day14_exit_time
from src.baselines.benchmarks import (
    AlwaysBothDeciderBaseline,
    EqualSizeBaseline,
    FixedVolExitBaseline,
    KeywordFilterBaseline,
    LexiconSentimentBaseline,
    MomentumRankerBaseline,
    compute_causal_asset_vols,
)
from src.baselines.catboost_trackers import (
    CatBoostTrackerBaseline,
    extract_tracker_raw_inputs_from_series,
)
from src.lock import enforce_cpu_when_locked
from src.models.f1.dataset import (
    _is_crypto_symbol,
    _resolve_crypto_sets,
    extract_f1_inputs_at_time,
    is_alt_coins_unlocked,
    load_f1_config,
)
from src.models.f1.model import F1AssetDecisionModel, select_picks
from src.models.f1.train import train_smoke as train_f1_smoke
from src.models.f2.env import (
    _parse_cash_and_nav,
    _parse_f1_candidates,
    _parse_open_positions,
    extract_f2_inputs_at_time,
    load_f2_config,
)
from src.models.f2.model import F2InvestmentAmountModel
from src.models.f2.train import train_smoke as train_f2_smoke
from src.models.n1.dataset import extract_n1_raw_inputs
from src.models.n1.model import N1NewsFilterModel, load_n1_config
from src.models.n2.dataset import extract_n2_inputs
from src.models.n2.model import N2MarketDeciderModel, load_n2_config
from src.models.n3_n6.dataset import extract_n3_n6_inputs
from src.models.n3_n6.model import build_shared_n3_n6_models, load_n3_n6_config, load_shared_n3_n6
from src.models.o1.dataset import O1_UPSTREAM_MODELS, build_o1_batch_from_tables
from src.models.o1.model import O1Model, load_o1_config
from src.models.o2.dataset import O2_UPSTREAM_MODELS, build_o2_batch_from_tables
from src.models.o2.model import O2Model, load_o2_config
from src.models.o3.dataset import extract_o3_inputs_at_time
from src.models.o3.garch import GARCHJumpBaseline
from src.models.o3.model import O3DiffusionModel, load_o3_config
from src.models.o4.dataset import extract_o4_inputs_at_time
from src.models.o4.model import O4Model, load_o4_config
from src.models.p1.dataset import extract_p1_raw_inputs_from_series
from src.models.p1.model import P1TimeXerModel, load_p1_config
from src.models.p2.dataset import extract_p2_features_at_time
from src.models.p2.model import P2Model, load_p2_config
from src.models.p3.dataset import extract_p3_features_at_time
from src.models.p3.model import P3Model, load_p3_config
from src.models.p4.dataset import extract_p4_features_at_time
from src.models.p4.model import P4Model, load_p4_config
from src.models.p5.dataset import extract_p5_features_at_time
from src.models.p5.model import P5Model, load_p5_config
from src.models.x1.dataset import (
    X1_FEATURE_NAMES,
    extract_x1_raw_inputs_from_series,
    raw_inputs_to_x1_features,
)
from src.models.x1.model import X1CryptoRiskModel, load_x1_config
from src.models.x1.train import train_smoke as train_x1_smoke
from src.models.x2.dataset import extract_x2_inputs_from_tables
from src.models.x2.model import X2ConsumerWellbeingModel
from src.models.x2.train import train_smoke as train_x2_smoke
from src.models.x3.dataset import extract_x3_inputs_from_tables
from src.models.x3.model import X3GlobalHealthModel
from src.models.x3.train import train_smoke as train_x3_smoke
from src.models.x4.dataset import X4_ECONOMIES, extract_x4_inputs_from_tables
from src.models.x4.model import X4GDPProjectionModel, load_x4_config
from src.models.x4.train import train_smoke as train_x4_smoke
from src.paths import CONFIGS_DIR, FAKE_DATA_DIR, MODELS_DIR, REPORTS_DIR
from tests.fake_data.loader import load_fake_tables

AssetClass = Literal["equity", "crypto"]
OrderSide = Literal["long", "short"]


def validate_order_geometry(
    side: OrderSide,
    entry_price: float,
    take_profit_price: float,
    stop_loss_price: float,
) -> bool:
    """Return True iff prices are finite, strictly positive, and strictly ordered for ``side``.

    - long:  0 < stop_loss_price < entry_price < take_profit_price
    - short: 0 < take_profit_price < entry_price < stop_loss_price
    """
    vals = (entry_price, take_profit_price, stop_loss_price)
    if not all(math.isfinite(float(v)) and float(v) > 0.0 for v in vals):
        return False
    ep, tp, sl = float(entry_price), float(take_profit_price), float(stop_loss_price)
    if side == "long":
        return sl < ep < tp
    if side == "short":
        return tp < ep < sl
    return False


@dataclass(frozen=True)
class OrderIntent:
    """Validated, broker-ready order intent produced by the 21-model pipeline."""

    symbol: str
    asset_class: AssetClass
    side: OrderSide
    target_dollars: float
    entry_price: float
    take_profit_price: float
    stop_loss_price: float
    day14_exit_time: str
    cancel_leftover_exits_first: bool = True
    rank_score: float = 0.0
    o1_direction: str = "neutral"
    max_short_nav_frac: float | None = None
    easy_to_borrow_checked: bool = False
    model_fold_id: str = "live"

    def __post_init__(self) -> None:
        if not self.symbol or not isinstance(self.symbol, str):
            raise ValueError(f"OrderIntent.symbol must be a non-empty string, got {self.symbol!r}.")
        if self.asset_class not in ("equity", "crypto"):
            raise ValueError(f"Unsupported asset_class: {self.asset_class!r}.")
        if self.side not in ("long", "short"):
            raise ValueError(f"Unsupported side: {self.side!r}.")
        if self.asset_class == "crypto" and self.side == "short":
            raise ValueError("Crypto is strictly long-only; short OrderIntent is forbidden.")
        if not (math.isfinite(self.target_dollars) and self.target_dollars > 0.0):
            raise ValueError(f"OrderIntent.target_dollars must be finite and > 0, got {self.target_dollars}.")
        if not validate_order_geometry(
            self.side,
            self.entry_price,
            self.take_profit_price,
            self.stop_loss_price,
        ):
            raise ValueError(
                f"Invalid order geometry for {self.symbol} ({self.side}): "
                f"entry={self.entry_price}, tp={self.take_profit_price}, sl={self.stop_loss_price}."
            )
        _to_utc_ts(self.day14_exit_time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineRunResult:
    """Complete result of one 21-model pipeline run."""

    run_time: pd.Timestamp
    fold_id: str
    trained_through: pd.Timestamp
    execution_order: tuple[str, ...]
    wiring_verified: dict[str, dict[str, list[str]]]
    scores_df: pd.DataFrame
    n2_raw_probs: dict[str, float]
    force_market_switches: dict[str, bool] | None
    effective_market_switches: dict[str, bool]
    alts_unlocked: bool
    order_intents: list[OrderIntent]
    skipped_picks: list[dict[str, Any]]
    account_equity_usd: float
    cash_usd: float
    kept_open_positions: list[str]
    output_paths: dict[str, str] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        models_emitted = sorted(self.scores_df["model_id"].astype(str).unique().tolist())
        missing_counts = {
            mid: int((grp["missing_flag"] == 1).sum())
            for mid, grp in self.scores_df.groupby("model_id")
        }
        return {
            "run_time": self.run_time.isoformat(),
            "fold_id": self.fold_id,
            "trained_through": self.trained_through.isoformat(),
            "execution_order": list(self.execution_order),
            "models_emitted": models_emitted,
            "n_models_emitted": len(models_emitted),
            "n_scores_rows": int(len(self.scores_df)),
            "missing_flag_counts": missing_counts,
            "wiring_verified": self.wiring_verified,
            "n2_raw_probs": self.n2_raw_probs,
            "force_market_switches": self.force_market_switches,
            "effective_market_switches": self.effective_market_switches,
            "alts_unlocked": bool(self.alts_unlocked),
            "account_equity_usd": float(self.account_equity_usd),
            "cash_usd": float(self.cash_usd),
            "kept_open_positions": list(self.kept_open_positions),
            "n_order_intents": len(self.order_intents),
            "order_intents": [oi.to_dict() for oi in self.order_intents],
            "n_skipped_picks": len(self.skipped_picks),
            "skipped_picks": self.skipped_picks,
            "output_paths": self.output_paths,
        }


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _concat_scores(frames: Sequence[pd.DataFrame | None]) -> pd.DataFrame:
    non_empty = [f for f in frames if f is not None and len(f) > 0]
    if not non_empty:
        empty = pd.DataFrame(columns=list(SCORES_COLUMNS))
        empty["value"] = empty["value"].astype("float64")
        empty["missing_flag"] = empty["missing_flag"].astype("int8")
        return coerce_utc_timestamps(empty, ("run_time", "trained_through"))
    out = pd.concat(non_empty, ignore_index=True)[list(SCORES_COLUMNS)]
    out["value"] = out["value"].astype("float64")
    out["missing_flag"] = out["missing_flag"].astype("int8")
    return coerce_utc_timestamps(out, ("run_time", "trained_through"))


def _resolve_trained_through(
    model: Any,
    fallback: pd.Timestamp,
    override: pd.Timestamp | None,
) -> pd.Timestamp:
    if override is not None:
        return override
    mtt = getattr(model, "trained_through", None)
    if mtt is not None:
        return _to_utc_ts(mtt)
    return fallback


def _extract_n2_probs(n2_df: pd.DataFrame, *, default_if_missing: float = 1.0) -> tuple[float, float]:
    eq_prob = default_if_missing
    cr_prob = default_if_missing
    if n2_df is not None and not n2_df.empty:
        for row in n2_df.itertuples(index=False):
            out_name = str(getattr(row, "output_name", ""))
            mf = int(getattr(row, "missing_flag", 0))
            val = float(getattr(row, "value", np.nan))
            if mf == 0 and math.isfinite(val):
                clamped = float(np.clip(val, 0.0, 1.0))
                if out_name == "trade_equities_prob":
                    eq_prob = clamped
                elif out_name == "trade_crypto_prob":
                    cr_prob = clamped
    return eq_prob, cr_prob


def _apply_market_switch_overrides(
    n2_df: pd.DataFrame,
    *,
    run_time: pd.Timestamp,
    fold_id: str,
    trained_through: pd.Timestamp,
    force_market_switches: Mapping[str, bool] | None,
    decider_threshold: float,
    crypto_decider_threshold: float | None = None,
) -> tuple[pd.DataFrame, dict[str, float], dict[str, bool]]:
    raw_eq, raw_cr = _extract_n2_probs(n2_df)
    raw_probs = {"equities": raw_eq, "crypto": raw_cr}

    cr_thresh = float(decider_threshold if crypto_decider_threshold is None else crypto_decider_threshold)
    eq_on = raw_eq >= decider_threshold
    cr_on = raw_cr >= cr_thresh
    eff_df = n2_df.copy()

    if force_market_switches is not None:
        valid_keys = {"equities", "crypto"}
        unknown = set(force_market_switches.keys()) - valid_keys
        if unknown:
            raise ValueError(
                f"Unknown force_market_switches key(s): {sorted(unknown)}. Expected subset of {sorted(valid_keys)}."
            )
        if "equities" in force_market_switches:
            eq_on = bool(force_market_switches["equities"])
        if "crypto" in force_market_switches:
            cr_on = bool(force_market_switches["crypto"])

        # Rebuild N2 effective output rows cleanly while preserving SCORES_SCHEMA.
        rows = [
            {
                "run_time": run_time,
                "model_id": "N2",
                "output_name": "trade_equities_prob",
                "asset_id": "EQUITIES",
                "value": np.float64(1.0 if eq_on else 0.0) if "equities" in force_market_switches else np.float64(raw_eq),
                "missing_flag": np.int8(0),
                "fold_id": str(fold_id),
                "trained_through": trained_through,
            },
            {
                "run_time": run_time,
                "model_id": "N2",
                "output_name": "trade_crypto_prob",
                "asset_id": "CRYPTO",
                "value": np.float64(1.0 if cr_on else 0.0) if "crypto" in force_market_switches else np.float64(raw_cr),
                "missing_flag": np.int8(0),
                "fold_id": str(fold_id),
                "trained_through": trained_through,
            },
        ]
        # Preserve original N2 asset_id labels if present.
        if not n2_df.empty:
            eq_rows = n2_df.loc[n2_df["output_name"] == "trade_equities_prob"]
            cr_rows = n2_df.loc[n2_df["output_name"] == "trade_crypto_prob"]
            if not eq_rows.empty:
                rows[0]["asset_id"] = str(eq_rows["asset_id"].iloc[-1])
            if not cr_rows.empty:
                rows[1]["asset_id"] = str(cr_rows["asset_id"].iloc[-1])

        eff_df = pd.DataFrame(rows)[list(SCORES_COLUMNS)]
        eff_df["value"] = eff_df["value"].astype("float64")
        eff_df["missing_flag"] = eff_df["missing_flag"].astype("int8")
        eff_df = coerce_utc_timestamps(eff_df, ("run_time", "trained_through"))

    effective_switches = {"equities": bool(eq_on), "crypto": bool(cr_on)}
    return eff_df, raw_probs, effective_switches


def _o1_directions_from_scores(o1_df: pd.DataFrame) -> dict[str, str]:
    """Map validated O1 probability rows to ``asset_id -> 'bullish' | 'bearish' | 'neutral'``."""
    out: dict[str, str] = {}
    if o1_df is None or o1_df.empty:
        return out
    for aid, grp in o1_df.groupby("asset_id"):
        if (grp["missing_flag"] != 0).any():
            continue
        probs: dict[str, float] = {}
        for row in grp.itertuples(index=False):
            val = float(row.value)
            if math.isfinite(val):
                probs[str(row.output_name)] = val
        if not {"prob_bullish", "prob_bearish", "prob_neutral"}.issubset(probs):
            continue
        p_bull = probs["prob_bullish"]
        p_bear = probs["prob_bearish"]
        p_neut = probs["prob_neutral"]
        if p_bull > p_bear and p_bull >= p_neut:
            out[str(aid)] = "bullish"
        elif p_bear > p_bull and p_bear >= p_neut:
            out[str(aid)] = "bearish"
        else:
            out[str(aid)] = "neutral"
    return out


def _extract_f2_allocations(f2_df: pd.DataFrame) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    if f2_df is None or f2_df.empty:
        return out
    sub = f2_df.loc[f2_df["output_name"] == "target_dollars"]
    for row in sub.itertuples(index=False):
        aid = str(row.asset_id)
        if aid.upper() == "CASH":
            continue
        val = float(row.value) if pd.notna(row.value) else float("nan")
        mf = int(row.missing_flag) if pd.notna(row.missing_flag) else 1
        out[aid] = (val, mf)
    return out


def _extract_o4_levels(o4_df: pd.DataFrame) -> dict[str, tuple[dict[str, float], int]]:
    out: dict[str, tuple[dict[str, float], int]] = {}
    if o4_df is None or o4_df.empty:
        return out
    for aid, grp in o4_df.groupby("asset_id"):
        mf = 1 if (grp["missing_flag"] != 0).any() else 0
        levels: dict[str, float] = {}
        for row in grp.itertuples(index=False):
            levels[str(row.output_name)] = float(row.value)
        out[str(aid)] = (levels, mf)
    return out


def _normalize_open_positions(
    open_positions: Sequence[Mapping[str, Any]] | None,
    held_assets: Collection[str] | None,
) -> tuple[list[dict[str, Any]], set[str]]:
    pos_list = [dict(p) for p in open_positions] if open_positions else []
    held: set[str] = {str(a) for a in held_assets} if held_assets is not None else set()
    for pos in pos_list:
        for k in ("asset_id", "symbol"):
            if pos.get(k):
                held.add(str(pos[k]))
    return pos_list, held


def _infer_candidate_assets(
    series_pit: pd.DataFrame,
    assets_cfg: dict[str, Any],
) -> list[str]:
    """Return deterministic tradable equity + crypto assets present in ``series_pit``."""
    if series_pit.empty or "field" not in series_pit.columns:
        return []
    daily_assets = set(
        series_pit.loc[series_pit["field"] == "close_1d", "asset_id"].astype(str).unique().tolist()
    )
    non_tradable = set(assets_cfg.get("commodities", {}).values()) | set(
        assets_cfg.get("gdp_economies", [])
    )
    # Exclude pure benchmark/ETF indices? Keep SPY/ETFs/stocks/crypto that appear in close_1d and aren't commodities/economies.
    core_set, alt_set = _resolve_crypto_sets(assets_cfg)
    known_crypto = core_set | alt_set
    ordered: list[str] = []
    for aid in sorted(daily_assets):
        if aid in non_tradable:
            continue
        if _is_crypto_symbol(aid, core_set, alt_set) and aid not in known_crypto:
            continue
        ordered.append(aid)
    return ordered


def _align_raw_keys_for_wiring(
    model_id: str,
    raw_inputs: dict[str, Any],
) -> dict[str, Any]:
    """Verify no unexpected raw input keys exist; leave required key check strict."""
    allowed = set(WIRING_TABLE[model_id].raw_inputs)
    got = set(raw_inputs.keys())
    extra = got - allowed
    if extra:
        raise ValueError(f"Wiring violation for {model_id}: unexpected raw keys {sorted(extra)}")
    return raw_inputs


def build_tiny_pipeline_models(
    *,
    fake_data_dir: Path | str | None = None,
    device: str = "cpu",
    n_smoke_samples: int = 32,
    f2_steps: int = 24,
    max_trained_through: pd.Timestamp | str | None = None,
) -> dict[str, Any]:
    """Build all 21 models in tiny CPU mode using ``tests/fake_data/`` ONLY (zero GPU, zero real data)."""
    enforce_cpu_when_locked(device)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    fdir = Path(fake_data_dir) if fake_data_dir is not None else FAKE_DATA_DIR

    # Ensure fake data exists deterministically before smoke-fitting fitted-required models.
    load_fake_tables(fdir)

    models: dict[str, Any] = {}
    # News branch (tiny CPU)
    models["N1"] = N1NewsFilterModel(load_n1_config(tiny=True))
    models["N2"] = N2MarketDeciderModel(load_n2_config(tiny=True))
    n3_n6 = build_shared_n3_n6_models(load_n3_n6_config(tiny=True))
    for mid in ("N3", "N4", "N5", "N6"):
        models[mid] = n3_n6[mid]

    # Price 1 trackers (tiny CPU)
    models["P1"] = P1TimeXerModel(load_p1_config(tiny=True), tiny=True)
    models["P2"] = P2Model(load_p2_config(tiny=True), tiny=True)
    models["P3"] = P3Model(load_p3_config(tiny=True), tiny=True)
    models["P4"] = P4Model(load_p4_config(tiny=True), tiny=True)
    models["P5"] = P5Model(load_p5_config(tiny=True), tiny=True)

    # Macro models (require fitted state -> fast CPU-only smoke-fits on fake_data ONLY)
    x1_model, _ = train_x1_smoke(fake_data_dir=fdir, out_dir=None, n_samples=n_smoke_samples, use_tiny=True)
    x2_model, _ = train_x2_smoke(fake_data_dir=fdir, out_dir=None, n_samples=n_smoke_samples, use_tiny=True)
    x3_model, _ = train_x3_smoke(fake_data_dir=fdir, out_dir=None, n_samples=n_smoke_samples, use_tiny=True)
    x4_model, _ = train_x4_smoke(fake_data_dir=fdir, out_dir=None, n_samples=n_smoke_samples, use_tiny=True)
    models["X1"] = x1_model
    models["X2"] = x2_model
    models["X3"] = x3_model
    models["X4"] = x4_model

    # Final models (require fitted booster / RL agent -> fast CPU-only smoke-fits on fake_data ONLY)
    f1_model, _ = train_f1_smoke(
        fake_data_dir=fdir,
        out_dir=None,
        n_run_times=min(n_smoke_samples, 16),
        use_tiny=True,
    )
    f2_model, _ = train_f2_smoke(
        fake_data_dir=fdir,
        out_dir=None,
        n_steps=f2_steps,
        use_tiny=True,
    )
    models["F1"] = f1_model
    models["F2"] = f2_model

    # Price 2 models (tiny CPU)
    models["O1"] = O1Model(load_o1_config(tiny=True), tiny=True)
    models["O2"] = O2Model(load_o2_config(tiny=True), tiny=True)
    models["O3"] = O3DiffusionModel(load_o3_config(tiny=True), tiny=True)
    models["O4"] = O4Model(load_o4_config(tiny=True))

    # Fake-data-only helper: train_x4_smoke reads fake gdp_first_pub rows whose synthetic
    # known_time extends slightly past the last equity bar close (2025-07-06 vs 2025-06-30).
    # Clamp ONLY tiny smoke-fit metadata when explicitly requested; PortfolioPipelineRunner.run()
    # itself strictly enforces trained_through <= run_time without any clamping.
    if max_trained_through is not None:
        cap_ts = _to_utc_ts(max_trained_through)
        for m in models.values():
            mtt = getattr(m, "trained_through", None)
            if mtt is not None and _to_utc_ts(mtt) > cap_ts:
                m.trained_through = cap_ts

    missing = set(EXECUTION_ORDER) - set(models.keys())
    if missing:
        raise RuntimeError(f"Failed to instantiate all 21 models; missing: {sorted(missing)}")
    return models


def load_pipeline_models_from_dir(checkpoint_dir: Path | str, *, device: str = "cpu") -> dict[str, Any]:
    """Load all 21 trained model checkpoints from ``checkpoint_dir``."""
    safe_device = enforce_cpu_when_locked(device)
    root = Path(checkpoint_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {root}")

    models: dict[str, Any] = {}
    models["N1"] = N1NewsFilterModel.load(root / "N1")
    models["N2"] = N2MarketDeciderModel.load(root / "N2")
    n3_n6 = load_shared_n3_n6(root / "n3_n6")
    for mid in ("N3", "N4", "N5", "N6"):
        models[mid] = n3_n6[mid]

    models["P1"] = P1TimeXerModel.load(root / "P1")
    models["P2"] = P2Model.load(root / "P2")
    models["P3"] = P3Model.load(root / "P3")
    models["P4"] = P4Model.load(root / "P4")
    models["P5"] = P5Model.load(root / "P5")

    models["X1"] = X1CryptoRiskModel.load(root / "X1", device=safe_device)
    models["X2"] = X2ConsumerWellbeingModel.load(root / "X2", device=safe_device)
    models["X3"] = X3GlobalHealthModel.load(root / "X3", device=safe_device)
    models["X4"] = X4GDPProjectionModel.load(root / "X4", device=safe_device)

    models["F1"] = F1AssetDecisionModel.load(root / "F1")
    models["F2"] = F2InvestmentAmountModel.load(root / "F2", device=safe_device)

    models["O1"] = O1Model.load(root / "O1")
    models["O2"] = O2Model.load(root / "O2")
    models["O3"] = O3DiffusionModel.load(root / "O3")
    models["O4"] = O4Model.load(root / "O4")

    if safe_device != "cpu":
        import torch

        torch_dev = torch.device(safe_device)
        models["N1"].net.to(torch_dev).eval()
        models["N2"].net.to(torch_dev).eval()
        models["P1"].net.to(torch_dev).eval()
        models["O3"].denoiser.to(torch_dev).eval()
        models["O4"].net.to(torch_dev).eval()
    return models


# ---------------------------------------------------------------------------
# Wave 3 Keep / Baseline Live Adapters (`load_kept_or_baseline_models`)
# ---------------------------------------------------------------------------


def collect_wave3_keep_decisions(reports_dir: Path | None = None) -> dict[str, str]:
    """Scan Wave 3 stage report JSON files for KEEP / FALLBACK_TO_BASELINE verdicts."""
    rdir = Path(reports_dir) if reports_dir is not None else REPORTS_DIR
    decisions: dict[str, str] = {}
    if not rdir.is_dir():
        return decisions
    for fp in sorted(rdir.glob("W3_*.json")):
        try:
            payload = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        models_sec = payload.get("models", {})
        if isinstance(models_sec, Mapping):
            for mid, info in models_sec.items():
                if (
                    str(mid) in WIRING_TABLE
                    and isinstance(info, Mapping)
                    and str(info.get("decision", "")) in ("KEEP", "FALLBACK_TO_BASELINE")
                ):
                    decisions[str(mid)] = str(info["decision"])
        mid_top = str(payload.get("model_id", ""))
        dec_top = str(payload.get("decision", ""))
        if mid_top in WIRING_TABLE and dec_top in ("KEEP", "FALLBACK_TO_BASELINE"):
            decisions[mid_top] = dec_top
    return decisions


def _infer_checkpoint_trained_through(
    models_dir: Path,
    baselines_dir: Path | None = None,
) -> pd.Timestamp | None:
    """Read latest saved `trained_through` timestamp across checkpoint metadata.json files."""
    candidates: list[pd.Timestamp] = []
    search_roots = [models_dir]
    if baselines_dir is not None and baselines_dir.is_dir():
        search_roots.append(baselines_dir)
    for root in search_roots:
        if not root.is_dir():
            continue
        for meta_fp in sorted(root.glob("*/metadata.json")):
            try:
                meta = json.loads(meta_fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            tt_val = meta.get("trained_through")
            if tt_val:
                try:
                    candidates.append(_to_utc_ts(tt_val))
                except Exception:
                    pass
            adapters = meta.get("adapters")
            if isinstance(adapters, Mapping):
                for a_info in adapters.values():
                    if isinstance(a_info, Mapping) and a_info.get("trained_through"):
                        try:
                            candidates.append(_to_utc_ts(a_info["trained_through"]))
                        except Exception:
                            pass
    return max(candidates) if candidates else None


class _LiveTrackerBaselineAdapter:
    """Wraps saved `CatBoostTrackerBaseline` (`P1..P5`) for `PortfolioPipelineRunner` & direct `.predict`."""

    is_catboost_tracker_baseline = True

    def __init__(
        self,
        cb_model: CatBoostTrackerBaseline,
        *,
        fallback_trained_through: pd.Timestamp | None = None,
    ) -> None:
        self._cb = cb_model
        self.model_id = cb_model.model_id
        self.config = cb_model.config
        self.trained_through: pd.Timestamp | None = (
            cb_model.trained_through_ if cb_model.trained_through_ is not None else fallback_trained_through
        )

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        _ = kwargs
        tt = trained_through if trained_through is not None else self.trained_through
        return self._cb.predict(
            run_time=run_time,
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            fold_id=fold_id,
            trained_through=tt,
        )


class _LiveX1CatBoostBaselineAdapter:
    """Live wrapper around saved `models/wave3_baselines/X1/{model.cbm, metadata.json}`."""

    model_id = "X1"

    def __init__(
        self,
        ckpt_dir: Path | None,
        *,
        fallback_trained_through: pd.Timestamp | None = None,
    ) -> None:
        self.config = load_x1_config()
        self.feature_columns: list[str] = list(X1_FEATURE_NAMES)
        self.trained_through: pd.Timestamp | None = fallback_trained_through
        self._reg: Any = None
        if ckpt_dir is not None and (ckpt_dir / "metadata.json").is_file():
            meta = json.loads((ckpt_dir / "metadata.json").read_text(encoding="utf-8"))
            if meta.get("feature_columns"):
                self.feature_columns = [str(c) for c in meta["feature_columns"]]
            if meta.get("trained_through"):
                self.trained_through = _to_utc_ts(meta["trained_through"])
            cbm_path = ckpt_dir / "model.cbm"
            if cbm_path.is_file():
                from catboost import CatBoostRegressor

                reg = CatBoostRegressor()
                reg.load_model(str(cbm_path), format="cbm")
                self._reg = reg

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        score_inputs: dict[str, Any] | None = None,
        raw_inputs: dict[str, Any] | None = None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        rt = _to_utc_ts(run_time)
        is_live = str(fold_id).lower() == "live"
        tt_raw = trained_through if trained_through is not None else self.trained_through
        tt = _to_utc_ts(tt_raw) if tt_raw is not None else rt
        x_vec, _, all_miss = raw_inputs_to_x1_features(
            raw_inputs,
            rt,
            self.config,
            strict_required=True,
        )
        if all_miss or self._reg is None:
            pred_val = 0.0
        else:
            row_map = dict(zip(X1_FEATURE_NAMES, x_vec.astype(np.float64).tolist()))
            x_df = pd.DataFrame([{col: row_map.get(col, np.nan) for col in self.feature_columns}], dtype=np.float64)
            raw_pred = float(np.asarray(self._reg.predict(x_df), dtype=np.float64).reshape(-1)[0])
            pred_val = raw_pred if math.isfinite(raw_pred) else 0.0
        df = pd.DataFrame(
            [
                {
                    "run_time": rt,
                    "model_id": "X1",
                    "output_name": "crypto_macro_risk",
                    "asset_id": str(self.config.get("asset_id", "BTC/USD")),
                    "value": np.float64(pred_val),
                    "missing_flag": np.int8(1 if all_miss else 0),
                    "fold_id": str(fold_id),
                    "trained_through": tt,
                }
            ]
        )[list(SCORES_COLUMNS)]
        df["value"] = df["value"].astype("float64")
        df["missing_flag"] = df["missing_flag"].astype("int8")
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        validate_scores(df, enforce_oof_gap=(not is_live), allow_live=is_live)
        return df


class _LiveX4BaselineAdapter:
    """Live wrapper around `models/wave3_baselines/X4/metadata.json` or causal trailing-4Q first-published GDP mean."""

    model_id = "X4"

    def __init__(
        self,
        ckpt_dir: Path | None = None,
        *,
        fallback_trained_through: pd.Timestamp | None = None,
    ) -> None:
        self.config = load_x4_config()
        self.economies: tuple[str, ...] = tuple(self.config.get("economies", X4_ECONOMIES))
        self.trained_through: pd.Timestamp | None = fallback_trained_through
        self._ridge_meta: dict[str, Any] | None = None
        if ckpt_dir is not None and (ckpt_dir / "metadata.json").is_file():
            meta = json.loads((ckpt_dir / "metadata.json").read_text(encoding="utf-8"))
            self._ridge_meta = meta
            if meta.get("economies"):
                self.economies = tuple(str(e) for e in meta["economies"])
            if meta.get("trained_through"):
                self.trained_through = _to_utc_ts(meta["trained_through"])

    @staticmethod
    def _first_pub_vals(
        df: pd.DataFrame | None,
        rt: pd.Timestamp,
        *,
        asset_id: str,
        field_name: str,
        max_len: int = 5,
    ) -> np.ndarray:
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            return np.empty(0, dtype=np.float64)
        pit = filter_pit(df, rt, time_col="known_time", reject_future=False)
        sub = pit.loc[(pit["asset_id"] == asset_id) & (pit["field"] == field_name)]
        if sub.empty:
            return np.empty(0, dtype=np.float64)
        dedup = (
            sub.sort_values(["event_time", "known_time", "source", "value"])
            .drop_duplicates(subset=["event_time"], keep="first")
            .sort_values("event_time")
        )
        vals = pd.to_numeric(dedup["value"], errors="coerce").to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        return vals[-max_len:] if (max_len > 0 and vals.size > max_len) else vals

    @staticmethod
    def _latest_price_vals(df: pd.DataFrame | None, rt: pd.Timestamp, asset_id: str) -> np.ndarray:
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            return np.empty(0, dtype=np.float64)
        pit = filter_pit(df, rt, time_col="known_time", reject_future=False)
        sub = pit.loc[(pit["asset_id"] == asset_id) & (pit["field"] == "close_1d")]
        if sub.empty:
            return np.empty(0, dtype=np.float64)
        dedup = (
            sub.sort_values(["event_time", "known_time", "source", "value"])
            .drop_duplicates(subset=["event_time"], keep="last")
            .sort_values("event_time")
        )
        vals = pd.to_numeric(dedup["value"], errors="coerce").to_numpy(dtype=np.float64)
        return vals[np.isfinite(vals)]

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        score_inputs: dict[str, Any] | None = None,
        raw_inputs: dict[str, Any] | None = None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        rt = _to_utc_ts(run_time)
        s_in = score_inputs or {}
        r_in = raw_inputs or {}
        validate_wiring_inputs("X4", s_in.keys(), r_in.keys(), strict_required=True)
        is_live = str(fold_id).lower() == "live"
        tt_raw = trained_through if trained_through is not None else self.trained_through
        tt = _to_utc_ts(tt_raw) if tt_raw is not None else rt
        out_name = str(self.config.get("output_name", "gdp_projection"))
        fcb_df = r_in.get("foreign_cb_sentiment_and_rates")

        rows: list[dict[str, Any]] = []
        if self._ridge_meta is not None and "weights" in self._ridge_meta:
            meta = self._ridge_meta
            mu = np.asarray(meta["mu"], dtype=np.float64)
            sd = np.where(np.asarray(meta["sd"], dtype=np.float64) > 1e-8, np.asarray(meta["sd"], dtype=np.float64), 1.0)
            w = np.asarray(meta["weights"], dtype=np.float64)
            econ_means = np.asarray(meta["econ_means"], dtype=np.float64)
            econ_has_obs = [bool(x) for x in meta.get("econ_has_obs", [True] * len(self.economies))]
            global_mean = float(meta.get("global_mean", 0.0))
            ar_blend = float(meta.get("ar_blend", 0.5))

            global_map: list[tuple[str, pd.DataFrame | None]] = [
                ("dxy", r_in.get("dollar_value")),
                ("us_10y_yield", r_in.get("interest_rate_movement")),
                ("us_2y_yield", r_in.get("interest_rate_movement")),
                ("fed_funds_rate", r_in.get("interest_rate_movement")),
                ("move_index", r_in.get("move_index")),
                ("sofr", r_in.get("sofr")),
                ("crypto_etf_net_flow", r_in.get("etf_positioning")),
                ("global_liquidity", r_in.get("global_liquidity")),
                ("us_cpi_yoy", r_in.get("inflation")),
                ("us_unemployment", r_in.get("unemployment")),
                ("us_real_estate", r_in.get("real_estate")),
                ("fear_greed_index", r_in.get("sentiment_positioning")),
                ("cftc_sp500_net_pos", r_in.get("sentiment_positioning")),
                ("cftc_btc_net_pos", r_in.get("sentiment_positioning")),
                ("consumer_sentiment_umich", r_in.get("sentiment_positioning")),
                ("fomc_tone", r_in.get("fomc")),
                ("foreign_cb_rate", fcb_df),
                ("foreign_cb_sentiment", fcb_df),
                ("us_gdp_qoq", r_in.get("cpi") if isinstance(r_in.get("cpi"), pd.DataFrame) and not r_in["cpi"].empty else fcb_df),
            ]
            g_vec: list[float] = []
            any_global_valid = False
            for fld, src_df in global_map:
                vals = self._first_pub_vals(src_df, rt, asset_id="MACRO", field_name=fld, max_len=5)
                if vals.size >= 1:
                    any_global_valid = True
                    g_vec.extend([float(vals[-1]), float(vals[-1] - vals[-2]) if vals.size >= 2 else 0.0, 0.0])
                else:
                    g_vec.extend([0.0, 0.0, 1.0])
            for sym, src_key in (
                ("BTC/USD", "crypto_performance"),
                ("ETH/USD", "crypto_performance"),
                ("SOL/USD", "crypto_performance"),
                ("MSTR", "dat_prices"),
                ("COIN", "dat_prices"),
                ("MARA", "dat_prices"),
                ("RIOT", "dat_prices"),
                ("CLSK", "dat_prices"),
            ):
                px = self._latest_price_vals(r_in.get(src_key), rt, sym)
                if px.size > 20 and px[-1] > 0.0 and px[-21] > 0.0:
                    any_global_valid = True
                    g_vec.extend([float(math.log(px[-1] / px[-21])), 0.0])
                else:
                    g_vec.extend([0.0, 1.0])

            n_e = len(self.economies)
            for e_i, econ in enumerate(self.economies):
                pol = self._first_pub_vals(fcb_df, rt, asset_id=econ, field_name="policy_rate", max_len=4)
                gdp_lags = self._first_pub_vals(fcb_df, rt, asset_id=econ, field_name="gdp_first_pub", max_len=4)
                any_valid = any_global_valid or (pol.size > 0) or (gdp_lags.size > 0)
                e_vec: list[float] = []
                if pol.size >= 1:
                    e_vec.extend([float(pol[-1]), float(pol[-1] - pol[-2]) if pol.size >= 2 else 0.0, 0.0])
                else:
                    e_vec.extend([0.0, 0.0, 1.0])
                if gdp_lags.size >= 1:
                    l1 = float(gdp_lags[-1])
                    l2 = float(gdp_lags[-2]) if gdp_lags.size >= 2 else l1
                    e_vec.extend([l1, l2, float(np.mean(gdp_lags)), float(l1 - l2) if gdp_lags.size >= 2 else 0.0, 0.0])
                else:
                    e_vec.extend([0.0, 0.0, 0.0, 0.0, 1.0])
                one_hot = [1.0 if j == e_i else 0.0 for j in range(n_e)]
                x_full = np.asarray([*g_vec, *e_vec, *one_hot], dtype=np.float64)
                if x_full.size == w.size:
                    z = np.clip((x_full - mu) / sd, -10.0, 10.0)
                    val = float(econ_means[e_i] + ar_blend * float(np.dot(z, w)))
                else:
                    val = float(np.mean(gdp_lags)) if gdp_lags.size > 0 else float(econ_means[e_i])
                if not math.isfinite(val):
                    val = global_mean
                miss = 1 if (not any_valid or not econ_has_obs[e_i]) else 0
                rows.append(
                    {
                        "run_time": rt,
                        "model_id": "X4",
                        "output_name": out_name,
                        "asset_id": econ,
                        "value": np.float64(val),
                        "missing_flag": np.int8(miss),
                        "fold_id": str(fold_id),
                        "trained_through": tt,
                    }
                )
        else:
            # Causal trailing-4Q first-published GDP mean fallback
            for econ in self.economies:
                gdp_lags = self._first_pub_vals(fcb_df, rt, asset_id=econ, field_name="gdp_first_pub", max_len=4)
                if gdp_lags.size >= 1:
                    val = float(np.mean(gdp_lags))
                    miss = 0
                else:
                    val = 0.0
                    miss = 1
                rows.append(
                    {
                        "run_time": rt,
                        "model_id": "X4",
                        "output_name": out_name,
                        "asset_id": econ,
                        "value": np.float64(val),
                        "missing_flag": np.int8(miss),
                        "fold_id": str(fold_id),
                        "trained_through": tt,
                    }
                )

        df = pd.DataFrame(rows)[list(SCORES_COLUMNS)]
        df["value"] = df["value"].astype("float64")
        df["missing_flag"] = df["missing_flag"].astype("int8")
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        validate_scores(df, enforce_oof_gap=(not is_live), allow_live=is_live)
        return df


class _LiveNewsBaselineAdapter:
    """Live wrapper around `KeywordFilterBaseline` (`N1`), `AlwaysBothDeciderBaseline` (`N2`), or `LexiconSentimentBaseline` (`N3..N6`)."""

    def __init__(
        self,
        model_id: str,
        *,
        trained_through: pd.Timestamp | None = None,
    ) -> None:
        self.model_id = model_id
        self.trained_through = trained_through
        if model_id == "N1":
            self._base: Any = KeywordFilterBaseline()
            self.config = {**load_n1_config(tiny=True), **self._base.config}
        elif model_id == "N2":
            self._base = AlwaysBothDeciderBaseline()
            self.config = {**load_n2_config(tiny=True), **self._base.config}
        elif model_id in ("N3", "N4", "N5", "N6"):
            self._base = LexiconSentimentBaseline(model_id=model_id)
            self.config = {**load_n3_n6_config(tiny=True), **self._base.config}
        else:
            raise ValueError(f"Unsupported news baseline model_id: {model_id}")

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        score_inputs: dict[str, Any] | None = None,
        raw_inputs: dict[str, Any] | None = None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        rt = _to_utc_ts(run_time)
        tt_raw = trained_through if trained_through is not None else self.trained_through
        tt = _to_utc_ts(tt_raw) if tt_raw is not None else rt
        return self._base.predict(
            run_time=rt,
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            fold_id=fold_id,
            trained_through=tt,
        )


class _LiveF1MomentumBaselineAdapter:
    """Live wrapper around `MomentumRankerBaseline` (`F1`)."""

    model_id = "F1"

    def __init__(self, *, trained_through: pd.Timestamp | None = None) -> None:
        self._base = MomentumRankerBaseline()
        self.config = load_f1_config()
        self.trained_through = trained_through
        self.x1_unlock_threshold: float | None = None

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        score_inputs: dict[str, Any] | None = None,
        raw_inputs: dict[str, Any] | None = None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        rt = _to_utc_ts(run_time)
        tt_raw = trained_through if trained_through is not None else self.trained_through
        tt = _to_utc_ts(tt_raw) if tt_raw is not None else rt
        return self._base.predict(
            run_time=rt,
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            fold_id=fold_id,
            trained_through=tt,
        )


class _LiveEqualSizeBaselineAdapter:
    """Live `EqualSizeBaseline` wrapper for `F2` emitting `CASH` + asset `target_dollars`."""

    model_id = "F2"

    def __init__(self, *, trained_through: pd.Timestamp | None = None) -> None:
        self._base = EqualSizeBaseline()
        self.config = load_f2_config()
        self.trained_through = trained_through
        self._assets_cfg = _load_yaml(CONFIGS_DIR / "assets.yaml")

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        score_inputs: dict[str, Any] | None = None,
        raw_inputs: dict[str, Any] | None = None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
        x1_threshold: float | None = None,
        alts_unlocked_override: bool | None = None,
        easy_to_borrow_assets: Collection[str] | None = None,
        easy_to_borrow: Mapping[str, bool] | None = None,
    ) -> pd.DataFrame:
        s_in = score_inputs or {}
        r_in = raw_inputs or {}
        validate_wiring_inputs("F2", s_in.keys(), r_in.keys(), strict_required=True)
        rt = _to_utc_ts(run_time)
        is_live = str(fold_id).lower() == "live"
        tt_raw = trained_through if trained_through is not None else self.trained_through
        tt = _to_utc_ts(tt_raw) if tt_raw is not None else rt

        sz_cfg = self.config.get("sizing", {})
        eq_thresh = float(sz_cfg.get("decider_prob_threshold", self._base.decider_threshold))
        cr_thresh_raw = sz_cfg.get("crypto_decider_threshold", eq_thresh)
        cr_thresh = float(cr_thresh_raw) if cr_thresh_raw is not None else eq_thresh

        n2_df = s_in.get("N2")
        if isinstance(n2_df, pd.DataFrame) and not n2_df.empty:
            eq_prob, cr_prob = _extract_n2_probs(n2_df)
            eq_on = eq_prob >= eq_thresh
            cr_on = cr_prob >= cr_thresh
        else:
            eq_on, cr_on = True, True

        # X1 alt-coin unlock check
        if alts_unlocked_override is not None:
            alts_unlocked = bool(alts_unlocked_override)
        else:
            x1_df = s_in.get("X1")
            x1_val: float | None = None
            x1_mf = 1
            if isinstance(x1_df, pd.DataFrame) and not x1_df.empty:
                x1_rows = x1_df.loc[x1_df["output_name"] == "crypto_macro_risk"]
                if not x1_rows.empty:
                    x1_val = float(x1_rows["value"].iloc[-1])
                    x1_mf = int(x1_rows["missing_flag"].iloc[-1])
            alts_unlocked = bool(
                x1_mf == 0
                and x1_val is not None
                and x1_threshold is not None
                and math.isfinite(x1_val)
                and math.isfinite(float(x1_threshold))
                and x1_val >= float(x1_threshold)
            )

        long_mv, short_mv, accrued_borrow, held_set, _, _ = _parse_open_positions(r_in.get("open_positions"))
        cash, nav, free_cash, _ = _parse_cash_and_nav(
            r_in.get("cash"),
            long_mv,
            short_mv,
            accrued_borrow,
            short_margin_requirement=float(sz_cfg.get("short_margin_requirement", 1.0)),
            default_initial_equity=float(sz_cfg.get("default_initial_equity", 100_000.0)),
        )

        default_dvol = float(sz_cfg.get("default_daily_vol", 0.02))
        all_cands = _parse_f1_candidates(s_in.get("F1"), default_daily_vol=default_dvol, assets_cfg=self._assets_cfg)

        etb_map: dict[str, bool] | None = None
        if easy_to_borrow is not None:
            etb_map = {str(k): bool(v) for k, v in easy_to_borrow.items()}
        elif easy_to_borrow_assets is not None:
            etb_set = {str(a) for a in easy_to_borrow_assets}
            etb_map = {str(c["asset_id"]): (str(c["asset_id"]) in etb_set) for c in all_cands}

        valid_rank_map: dict[str, float] = {}
        for c in all_cands:
            aid = str(c["asset_id"])
            if int(c["f1_missing"]) != 0:
                continue
            if bool(c["is_alt_coin"]) and not alts_unlocked:
                continue
            valid_rank_map[aid] = float(c["f1_score"])

        asset_vols = (
            compute_causal_asset_vols(
                r_in.get("recent_candles"),
                rt,
                list(valid_rank_map.keys()),
                window=self._base.vol_window,
                vol_floor=self._base.vol_floor,
                vol_cap=self._base.vol_cap,
            )
            if self._base.weighting_mode == "inverse_vol"
            else None
        )
        sizes = self._base.compute_equal_sizes(
            valid_rank_map,
            nav_usd=nav,
            available_cash_usd=free_cash,
            open_positions=sorted(held_set),
            easy_to_borrow=etb_map,
            equities_enabled=eq_on,
            crypto_enabled=cr_on,
            asset_vols=asset_vols,
        )

        out_name = str(self.config.get("output_name", "target_dollars"))
        rows: list[dict[str, Any]] = []
        tot_long = 0.0
        tot_short = 0.0
        for c in all_cands:
            aid = str(c["asset_id"])
            is_cr = bool(c["is_crypto"])
            f1_m = int(c["f1_missing"])
            mkt_off = (is_cr and not cr_on) or ((not is_cr) and not eq_on)
            mf = 1 if (f1_m != 0 or mkt_off) else 0
            usd = 0.0 if mf == 1 else float(sizes.get(aid, 0.0))
            if usd > 0.0:
                tot_long += usd
            elif usd < 0.0:
                tot_short += -usd
            rows.append(
                {
                    "run_time": rt,
                    "model_id": "F2",
                    "output_name": out_name,
                    "asset_id": aid,
                    "value": np.float64(usd),
                    "missing_flag": np.int8(mf),
                    "fold_id": str(fold_id),
                    "trained_through": tt,
                }
            )

        projected_cash = max(0.0, float(cash) - tot_long + tot_short)
        rows.append(
            {
                "run_time": rt,
                "model_id": "F2",
                "output_name": out_name,
                "asset_id": "CASH",
                "value": np.float64(projected_cash),
                "missing_flag": np.int8(0),
                "fold_id": str(fold_id),
                "trained_through": tt,
            }
        )
        df = pd.DataFrame(rows)[list(SCORES_COLUMNS)]
        df["value"] = df["value"].astype("float64")
        df["missing_flag"] = df["missing_flag"].astype("int8")
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        validate_scores(df, enforce_oof_gap=(not is_live), allow_live=is_live)
        return df


def _extract_causal_candle_touch_proxies(
    candles_df: pd.DataFrame | None,
    run_time: pd.Timestamp,
    asset_ids: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal `(ref_prices, half_spread_bps, has_candle_flag)` from `known_time <= run_time` candles."""
    n = len(asset_ids)
    ref_px = np.ones((n,), dtype=np.float64)
    half_spr_bps = np.full((n,), 10.0, dtype=np.float64)
    has_candle = np.zeros((n,), dtype=bool)
    if candles_df is None or not isinstance(candles_df, pd.DataFrame) or candles_df.empty:
        return ref_px, half_spr_bps, has_candle

    pit = filter_pit(candles_df, run_time, time_col="known_time", reject_future=False)
    if pit.empty:
        return ref_px, half_spr_bps, has_candle

    rel_fields = ("close_1d", "high_1d", "low_1d", "close_30m", "close_2h")
    sub = pit.loc[pit["asset_id"].isin(list(asset_ids)) & pit["field"].isin(rel_fields)]
    if sub.empty:
        return ref_px, half_spr_bps, has_candle

    dedup = (
        sub.sort_values(["asset_id", "field", "event_time", "known_time", "source", "value"])
        .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="last")
    )
    by_aid = {str(aid): grp for aid, grp in dedup.groupby("asset_id", sort=False)}

    for idx, aid in enumerate(asset_ids):
        grp = by_aid.get(str(aid))
        if grp is None or grp.empty:
            continue
        c1d = grp.loc[grp["field"] == "close_1d"].sort_values("event_time")
        closes = pd.to_numeric(c1d["value"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        closes = closes[np.isfinite(closes) & (closes > 0.0)]
        if closes.size == 0:
            c_intra = grp.loc[grp["field"].isin(("close_30m", "close_2h"))].sort_values("event_time")
            closes = pd.to_numeric(c_intra["value"], errors="coerce").dropna().to_numpy(dtype=np.float64)
            closes = closes[np.isfinite(closes) & (closes > 0.0)]
        if closes.size == 0:
            continue

        last_px = float(closes[-1])
        h1d = grp.loc[grp["field"] == "high_1d"].sort_values("event_time")
        l1d = grp.loc[grp["field"] == "low_1d"].sort_values("event_time")
        hl_bps = float("nan")
        if not h1d.empty and not l1d.empty and not c1d.empty:
            piv = (
                grp.loc[grp["field"].isin(("close_1d", "high_1d", "low_1d"))]
                .pivot(index="event_time", columns="field", values="value")
                .dropna()
                .tail(20)
            )
            if {"close_1d", "high_1d", "low_1d"}.issubset(piv.columns) and not piv.empty:
                c_v = piv["close_1d"].to_numpy(dtype=np.float64)
                h_v = piv["high_1d"].to_numpy(dtype=np.float64)
                l_v = piv["low_1d"].to_numpy(dtype=np.float64)
                ok = np.isfinite(c_v) & np.isfinite(h_v) & np.isfinite(l_v) & (c_v > 0.0) & (h_v >= l_v)
                if np.any(ok):
                    hl_bps = float(np.median(((h_v[ok] - l_v[ok]) / c_v[ok]) * 1e4))
        if not math.isfinite(hl_bps) or hl_bps <= 0.0:
            if closes.size >= 2:
                rets_bps = np.abs(np.diff(np.log(closes[-21:]))) * 1e4
                hl_bps = float(np.median(rets_bps) * 1.4) if rets_bps.size > 0 else 80.0
            else:
                hl_bps = 80.0
        hl_bps = float(np.clip(hl_bps, 10.0, 1200.0))
        est_hspr = float(np.clip(0.05 * hl_bps, 1.5, 35.0))

        ref_px[idx] = last_px
        half_spr_bps[idx] = est_hspr
        has_candle[idx] = True

    return ref_px, half_spr_bps, has_candle


class TopOfBookTouchBaseline:
    """Live `O2` baseline (`o2_top_of_book_touch_baseline`) with causal candle-derived touch survival fallback.

    When pre-sealed or live order-book snapshots are empty for an asset, synthesizes causal top-of-book
    reference prices and touch survival probabilities (`fill_prob_best in [0, 1]`, `missing_flag = 0`)
    from trailing PIT candles (`close_1d` / `high_1d` / `low_1d`, `known_time <= run_time`) so `O4`
    receives valid price anchors and touch probabilities instead of skipping with `o4_missing`.
    """

    model_id = "O2"
    is_top_of_book_touch_baseline = True

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        trained_through: pd.Timestamp | None = None,
    ) -> None:
        self.config = dict(config) if config is not None else load_o2_config(tiny=True)
        self.trained_through = trained_through
        self._assets_cfg = _load_yaml(CONFIGS_DIR / "assets.yaml")

    def _infer_side_signs(
        self,
        score_inputs: Mapping[str, Any] | None,
        asset_ids: Sequence[str],
        run_time: pd.Timestamp,
    ) -> np.ndarray:
        core_c, alt_c = _resolve_crypto_sets(self._assets_cfg)
        signs = np.ones((len(asset_ids),), dtype=np.float64)
        f1_df = (score_inputs or {}).get("F1")
        rank_map: dict[str, float] = {}
        if isinstance(f1_df, pd.DataFrame) and not f1_df.empty:
            sub = f1_df.loc[(f1_df["model_id"] == "F1") & (f1_df["output_name"] == "rank_score")]
            sub = sub.loc[pd.to_datetime(sub["run_time"], utc=True) <= run_time].sort_values("run_time")
            for row in sub.itertuples(index=False):
                if int(row.missing_flag) == 0 and math.isfinite(float(row.value)):
                    rank_map[str(row.asset_id)] = float(row.value)
        for i, aid in enumerate(asset_ids):
            if _is_crypto_symbol(str(aid), core_c, alt_c):
                signs[i] = 1.0
            elif rank_map.get(str(aid), 0.0) < 0.0:
                signs[i] = -1.0
        return signs

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        score_inputs: dict[str, Any] | None = None,
        raw_inputs: dict[str, Any] | None = None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
        asset_ids: Sequence[str] | None = None,
        sides: Sequence[str] | np.ndarray | None = None,
        device: str = "cpu",
    ) -> pd.DataFrame:
        _ = device
        from src.models.o2.dataset import normalize_o2_order_book_input

        rt = _to_utc_ts(run_time)
        s_in = score_inputs or {}
        r_in = raw_inputs or {}
        is_live = str(fold_id).lower() == "live"
        tt_raw = trained_through if trained_through is not None else self.trained_through
        tt = _to_utc_ts(tt_raw) if tt_raw is not None else rt

        candles_df: pd.DataFrame | None = None
        if "recent_order_book" in r_in:
            validate_wiring_inputs("O2", s_in.keys(), r_in.keys(), strict_required=False)
            ob_payload = r_in.get("recent_order_book")
        elif set(r_in.keys()) and set(r_in.keys()).issubset({"order_book_snapshot", "recent_candles"}):
            # Support direct baseline test calls supplying descriptive order_book_snapshot + recent_candles keys
            validate_wiring_inputs("O2", s_in.keys(), ("recent_order_book",), strict_required=False)
            ob_payload = r_in.get("order_book_snapshot")
            if isinstance(r_in.get("recent_candles"), pd.DataFrame):
                candles_df = r_in["recent_candles"]
        else:
            validate_wiring_inputs("O2", s_in.keys(), r_in.keys(), strict_required=True)
            ob_payload = r_in.get("recent_order_book")

        resolved_aids: list[str]
        if asset_ids is not None:
            resolved_aids = [str(a) for a in asset_ids]
        elif isinstance(ob_payload, Mapping) and ob_payload.get("asset_ids"):
            resolved_aids = [str(a) for a in ob_payload["asset_ids"]]
        elif isinstance(s_in.get("F1"), pd.DataFrame) and not s_in["F1"].empty:
            resolved_aids = sorted(
                a for a in s_in["F1"]["asset_id"].astype(str).unique().tolist() if a.upper() != "CASH"
            )
        elif isinstance(candles_df, pd.DataFrame) and not candles_df.empty and "asset_id" in candles_df.columns:
            if "field" in candles_df.columns:
                c_sub = candles_df.loc[
                    candles_df["field"].isin(("close_1d", "high_1d", "low_1d", "close_30m", "close_2h"))
                ]
                src_df = c_sub if not c_sub.empty else candles_df
            else:
                src_df = candles_df
            resolved_aids = sorted(src_df["asset_id"].astype(str).unique().tolist())
        else:
            resolved_aids = ["SPY"]

        # Extract optional pre-attached candle proxies from recent_order_book dict (keeps raw keys strictly == ("recent_order_book",))
        pre_c_px: np.ndarray | None = None
        pre_c_hspr: np.ndarray | None = None
        pre_c_ok: np.ndarray | None = None
        if isinstance(ob_payload, Mapping):
            if isinstance(ob_payload.get("candle_fallback_df"), pd.DataFrame):
                candles_df = ob_payload["candle_fallback_df"]
            if ob_payload.get("candle_ref_prices") is not None:
                pre_c_px = np.asarray(ob_payload["candle_ref_prices"], dtype=np.float64).reshape(-1)
                pre_c_hspr = np.asarray(ob_payload.get("candle_half_spread_bps", np.full_like(pre_c_px, 10.0)), dtype=np.float64).reshape(-1)
                pre_c_ok = np.asarray(ob_payload.get("candle_valid_mask", np.ones_like(pre_c_px, dtype=bool)), dtype=bool).reshape(-1)

        ob_norm = normalize_o2_order_book_input(
            ob_payload if not (isinstance(ob_payload, Mapping) and "l1_features" not in ob_payload and "l2_features" not in ob_payload) else None,
            config=self.config,
            asset_ids=resolved_aids,
            run_times=[rt] * len(resolved_aids),
            sides=sides,
        )

        if pre_c_px is not None and pre_c_hspr is not None and pre_c_ok is not None and pre_c_px.size == len(resolved_aids):
            c_px, c_hspr, c_ok = pre_c_px, pre_c_hspr, pre_c_ok
        else:
            c_px, c_hspr, c_ok = _extract_causal_candle_touch_proxies(candles_df, rt, resolved_aids)

        if sides is not None:
            side_signs = np.asarray(ob_norm["sides"], dtype=np.float64)
        else:
            side_signs = self._infer_side_signs(s_in, resolved_aids, rt)

        min_px = float(self.config.get("order_book", {}).get("min_limit_price", 1e-6))
        fb_mid = float(self.config.get("order_book", {}).get("fallback_mid_price", 1.0))

        rows: list[dict[str, Any]] = []
        for i, aid in enumerate(resolved_aids):
            ob_miss = float(ob_norm["ob_missing_flag"][i]) > 0.5
            side_s = 1.0 if float(side_signs[i]) >= 0.0 else -1.0
            if not ob_miss:
                ref_p = max(float(ob_norm["mid_prices"][i]), min_px)
                hspr = max(float(ob_norm["half_spread_bps"][i]), 1.0)
                offset_bps = min(0.5 * hspr, 8.0)
                fp_best = float(np.clip(0.85 * math.exp(-0.004 * max(hspr - 5.0, 0.0)), 0.50, 0.95))
                opt_px = max(ref_p * (1.0 - side_s * offset_bps * 1e-4), min_px)
                mflag = 0
            elif bool(c_ok[i]) and math.isfinite(float(c_px[i])) and float(c_px[i]) > 0.0:
                ref_p = float(c_px[i])
                hspr = float(c_hspr[i])
                hl_proxy_bps = max(hspr / 0.05, 10.0)
                offset_bps = min(0.5 * hspr, 10.0)
                ratio = offset_bps / max(0.25 * hl_proxy_bps, 2.0)
                fp_best = float(np.clip(0.88 * math.exp(-0.65 * ratio), 0.55, 0.92))
                opt_px = max(ref_p * (1.0 - side_s * offset_bps * 1e-4), min_px)
                mflag = 0
            else:
                fp_best = 0.50
                opt_px = max(fb_mid, min_px)
                mflag = 1

            for out_name, val in (("fill_prob_best", fp_best), ("optimal_limit_price", opt_px)):
                rows.append(
                    {
                        "run_time": rt,
                        "model_id": "O2",
                        "output_name": out_name,
                        "asset_id": str(aid),
                        "value": np.float64(val),
                        "missing_flag": np.int8(mflag),
                        "fold_id": str(fold_id),
                        "trained_through": tt,
                    }
                )

        df = pd.DataFrame(rows, columns=list(SCORES_COLUMNS))
        df["value"] = df["value"].astype("float64")
        df["missing_flag"] = df["missing_flag"].astype("int8")
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        validate_scores(df, enforce_oof_gap=(not is_live), allow_live=is_live)
        return df


class _LiveO3GARCHBaselineAdapter:
    """Live `GARCHJumpBaseline` wrapper conforming to `WIRING_TABLE['O3']` (`path_p10, path_p50, path_p90, path_vol`)."""

    model_id = "O3"

    def __init__(self, *, trained_through: pd.Timestamp | None = None) -> None:
        self.config = load_o3_config(tiny=False)
        self._garch = GARCHJumpBaseline(config=self.config)
        self.trained_through = trained_through

    def sample_paths(
        self,
        *,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        run_time: pd.Timestamp | str | None = None,
        n_paths: int | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        _ = (run_time, kwargs)
        s_in = score_inputs or {}
        r_in = raw_inputs or {}
        validate_wiring_inputs("O3", s_in.keys(), r_in.keys(), strict_required=True)
        m_paths = int(n_paths if n_paths is not None else self.config["diffusion"].get("default_n_paths", 100))
        eff_seed = int(seed if seed is not None else 42)
        paths, _ = self._garch.sample_from_raw_inputs(r_in, n_paths=m_paths, seed=eff_seed)
        return paths

    def predict_paths_and_scores(
        self,
        *,
        run_time: pd.Timestamp | str,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
        n_paths: int | None = None,
        ddim_steps: int | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ) -> tuple[np.ndarray, pd.DataFrame]:
        _ = (ddim_steps, kwargs)
        rt = _to_utc_ts(run_time)
        tt_raw = trained_through if trained_through is not None else self.trained_through
        tt = _to_utc_ts(tt_raw) if tt_raw is not None else rt
        paths = self.sample_paths(
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            run_time=rt,
            n_paths=n_paths,
            seed=seed,
        )
        ac = (raw_inputs or {}).get("asset_candles") or {}
        raw_aid = ac.get("asset_id", "UNKNOWN")
        aid = str(raw_aid[0]) if isinstance(raw_aid, (list, tuple)) else str(raw_aid)
        p0 = float(np.asarray(ac.get("anchor_price", [1.0])).reshape(-1)[0])
        if not math.isfinite(p0) or p0 <= 0.0:
            p0 = 1.0
        cm_flag = int(float(np.asarray(ac.get("candles_missing_flag", [0.0])).reshape(-1)[0]) >= 0.5)
        df = self._garch.scores_from_paths(
            paths,
            anchor_price=p0,
            asset_id=aid,
            run_time=rt,
            trained_through=tt,
            fold_id=str(fold_id),
            missing_flag=cm_flag,
        )
        return paths, df

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        _, df = self.predict_paths_and_scores(
            run_time=run_time,
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            fold_id=fold_id,
            trained_through=trained_through,
        )
        return df


class _LiveO1ClassPriorBaselineAdapter:
    """Live `o1_causal_barrier_class_prior` wrapper matching `O1Model.predict` signature."""

    model_id = "O1"

    def __init__(
        self,
        *,
        reports_dir: Path | None = None,
        trained_through: pd.Timestamp | None = None,
    ) -> None:
        self.config = load_o1_config()
        self.trained_through = trained_through
        priors = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
        rep_root = Path(reports_dir) if reports_dir is not None else REPORTS_DIR
        o1_rep_fp = rep_root / "W3_stage5_O1.json"
        if o1_rep_fp.is_file():
            try:
                payload = json.loads(o1_rep_fp.read_text(encoding="utf-8"))
                folds = payload.get("models", {}).get("O1", {}).get("folds", [])
                if folds and isinstance(folds[-1].get("class_priors"), list) and len(folds[-1]["class_priors"]) == 3:
                    arr = np.asarray(folds[-1]["class_priors"], dtype=np.float64)
                    if np.all(np.isfinite(arr)) and float(arr.sum()) > 0.0:
                        arr = np.clip(arr, 1e-3, 1.0)
                        priors = arr / float(arr.sum())
            except Exception:
                pass
        self._priors = priors

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        score_inputs: dict[str, Any] | None = None,
        raw_inputs: dict[str, Any] | None = None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
        asset_ids: Sequence[str] | None = None,
        device: str = "cpu",
        **kwargs: Any,
    ) -> pd.DataFrame:
        _ = (device, kwargs)
        rt = _to_utc_ts(run_time)
        s_in = score_inputs or {}
        r_in = raw_inputs or {}
        is_live = str(fold_id).lower() == "live"
        tt_raw = trained_through if trained_through is not None else self.trained_through
        tt = _to_utc_ts(tt_raw) if tt_raw is not None else rt
        validate_wiring_inputs("O1", s_in.keys(), r_in.keys(), strict_required=True)

        resolved_aids: list[str]
        if asset_ids is not None and len(asset_ids) > 0:
            resolved_aids = [str(a) for a in asset_ids]
        elif isinstance(s_in.get("F1"), pd.DataFrame) and not s_in["F1"].empty:
            resolved_aids = sorted(s_in["F1"]["asset_id"].astype(str).unique().tolist())
        else:
            resolved_aids = ["SPY"]

        rows: list[dict[str, Any]] = []
        for aid in resolved_aids:
            for cls_idx, out_nm in enumerate(("prob_bullish", "prob_bearish", "prob_neutral")):
                rows.append(
                    {
                        "run_time": rt,
                        "model_id": "O1",
                        "output_name": out_nm,
                        "asset_id": aid,
                        "value": float(self._priors[cls_idx]),
                        "missing_flag": np.int8(0),
                        "fold_id": str(fold_id),
                        "trained_through": tt,
                    }
                )
        df = pd.DataFrame(rows, columns=list(SCORES_COLUMNS))
        df["value"] = df["value"].astype("float64")
        df["missing_flag"] = df["missing_flag"].astype("int8")
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        validate_scores(df, enforce_oof_gap=(not is_live), allow_live=is_live)
        return df


class _LiveO4FixedVolBaselineAdapter:
    """Live `FixedVolExitBaseline` wrapper matching `O4Model.predict` single-asset signature."""

    model_id = "O4"

    def __init__(self, *, trained_through: pd.Timestamp | None = None) -> None:
        self._base = FixedVolExitBaseline()
        self.config = load_o4_config()
        self.trained_through = trained_through

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        score_inputs: dict[str, Any] | None = None,
        raw_inputs: dict[str, Any] | None = None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
        asset_id: str = "UNKNOWN",
        direction: str | float | int | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        _ = (direction, kwargs)
        rt = _to_utc_ts(run_time)
        tt_raw = trained_through if trained_through is not None else self.trained_through
        tt = _to_utc_ts(tt_raw) if tt_raw is not None else rt
        return self._base.predict(
            run_time=rt,
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            assets=[str(asset_id)],
            fold_id=fold_id,
            trained_through=tt,
        )


def load_kept_or_baseline_models(
    models_dir: Path,
    *,
    baselines_dir: Path | None = None,
    reports_dir: Path | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Load all 21 models in `EXECUTION_ORDER`, substituting live baselines for `FALLBACK_TO_BASELINE` verdicts."""
    safe_device = enforce_cpu_when_locked(device)
    mroot = Path(models_dir)
    if not mroot.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {mroot}")

    if baselines_dir is not None:
        broot = Path(baselines_dir)
    elif (mroot.parent / "wave3_baselines").is_dir():
        broot = mroot.parent / "wave3_baselines"
    else:
        broot = MODELS_DIR / "wave3_baselines"

    decisions = collect_wave3_keep_decisions(reports_dir)
    inferred_tt = _infer_checkpoint_trained_through(mroot, broot)

    def _is_keep(mid: str) -> bool:
        return decisions.get(mid, "KEEP") != "FALLBACK_TO_BASELINE"

    models: dict[str, Any] = {}

    # News N1, N2
    models["N1"] = (
        N1NewsFilterModel.load(mroot / "N1")
        if _is_keep("N1")
        else _LiveNewsBaselineAdapter("N1", trained_through=inferred_tt)
    )
    models["N2"] = (
        N2MarketDeciderModel.load(mroot / "N2")
        if _is_keep("N2")
        else _LiveNewsBaselineAdapter("N2", trained_through=inferred_tt)
    )

    # Shared N3..N6 LoRA LLMs vs LexiconSentimentBaseline
    kept_n36 = [mid for mid in ("N3", "N4", "N5", "N6") if _is_keep(mid)]
    shared_n36: dict[str, Any] = {}
    if kept_n36:
        n36_dir = mroot / "n3_n6"
        n36_meta_fp = n36_dir / "metadata.json"
        n36_mode = (
            json.loads(n36_meta_fp.read_text(encoding="utf-8")).get("mode")
            if n36_meta_fp.is_file()
            else "tiny_cpu"
        )
        # When running strictly CPU-locked (`safe_device == "cpu"`) against a 4-bit NF4 GPU checkpoint,
        # bitsandbytes NF4 cannot materialize on CPU; fall back cleanly to LexiconSentimentBaseline on CPU
        # unless tiny_cpu or CUDA is unlocked and requested.
        if safe_device == "cpu" and n36_mode == "hf_4bit":
            shared_n36 = {}
        else:
            shared_n36 = load_shared_n3_n6(n36_dir)
    for mid in ("N3", "N4", "N5", "N6"):
        if _is_keep(mid) and mid in shared_n36:
            models[mid] = shared_n36[mid]
        else:
            models[mid] = _LiveNewsBaselineAdapter(mid, trained_through=inferred_tt)

    # Price 1 trackers P1..P5
    neural_tracker_loaders = {
        "P1": P1TimeXerModel.load,
        "P2": P2Model.load,
        "P3": P3Model.load,
        "P4": P4Model.load,
        "P5": P5Model.load,
    }
    for mid in ("P1", "P2", "P3", "P4", "P5"):
        if _is_keep(mid):
            models[mid] = neural_tracker_loaders[mid](mroot / mid)
        else:
            cb_dir = broot / mid
            if not (cb_dir / "metadata.json").is_file():
                raise FileNotFoundError(
                    f"Baseline checkpoint missing for {mid}: expected {cb_dir / 'metadata.json'}"
                )
            cb_loaded = CatBoostTrackerBaseline.load(cb_dir)
            models[mid] = _LiveTrackerBaselineAdapter(cb_loaded, fallback_trained_through=inferred_tt)

    # Macro X1..X4 (X2 and X3 are unsupervised latent factor models -> always loaded from models_dir)
    models["X1"] = (
        X1CryptoRiskModel.load(mroot / "X1", device=safe_device)
        if _is_keep("X1")
        else _LiveX1CatBoostBaselineAdapter(broot / "X1", fallback_trained_through=inferred_tt)
    )
    models["X2"] = X2ConsumerWellbeingModel.load(mroot / "X2", device=safe_device)
    models["X3"] = X3GlobalHealthModel.load(mroot / "X3", device=safe_device)
    models["X4"] = (
        X4GDPProjectionModel.load(mroot / "X4", device=safe_device)
        if _is_keep("X4")
        else _LiveX4BaselineAdapter(broot / "X4", fallback_trained_through=inferred_tt)
    )

    # Final pick & size F1, F2
    models["F1"] = (
        F1AssetDecisionModel.load(mroot / "F1")
        if _is_keep("F1")
        else _LiveF1MomentumBaselineAdapter(trained_through=inferred_tt)
    )
    models["F2"] = (
        F2InvestmentAmountModel.load(mroot / "F2", device=safe_device)
        if _is_keep("F2")
        else _LiveEqualSizeBaselineAdapter(trained_through=inferred_tt)
    )

    # Price 2 O1..O4
    models["O1"] = (
        O1Model.load(mroot / "O1")
        if _is_keep("O1")
        else _LiveO1ClassPriorBaselineAdapter(reports_dir=reports_dir, trained_through=inferred_tt)
    )
    models["O2"] = (
        O2Model.load(mroot / "O2")
        if _is_keep("O2")
        else TopOfBookTouchBaseline(trained_through=inferred_tt)
    )
    models["O3"] = (
        O3DiffusionModel.load(mroot / "O3")
        if _is_keep("O3")
        else _LiveO3GARCHBaselineAdapter(trained_through=inferred_tt)
    )
    models["O4"] = (
        O4Model.load(mroot / "O4")
        if _is_keep("O4")
        else _LiveO4FixedVolBaselineAdapter(trained_through=inferred_tt)
    )

    if safe_device != "cpu":
        import torch

        torch_dev = torch.device(safe_device)
        if hasattr(models["N1"], "net"):
            models["N1"].net.to(torch_dev).eval()
        if hasattr(models["N2"], "net"):
            models["N2"].net.to(torch_dev).eval()
        if hasattr(models["P1"], "net"):
            models["P1"].net.to(torch_dev).eval()
        if hasattr(models["O3"], "denoiser"):
            models["O3"].denoiser.to(torch_dev).eval()
        if hasattr(models["O4"], "net"):
            models["O4"].net.to(torch_dev).eval()

    missing = set(EXECUTION_ORDER) - set(models.keys())
    if missing:
        raise RuntimeError(f"load_kept_or_baseline_models missing model(s): {sorted(missing)}")
    return models


class PortfolioPipelineRunner:
    """Orchestrates all 21 models in strict ``EXECUTION_ORDER`` and emits validated OrderIntents."""

    def __init__(
        self,
        models: Mapping[str, Any] | None = None,
        *,
        rules_path: Path | str | None = None,
        assets_path: Path | str | None = None,
        checkpoint_dir: Path | str | None = None,
        fake_data_dir: Path | str | None = None,
        use_fake_data: bool = True,
        device: str = "cpu",
    ) -> None:
        self.device = enforce_cpu_when_locked(device)
        self.rules_cfg = _load_yaml(Path(rules_path) if rules_path is not None else CONFIGS_DIR / "rules.yaml")
        self.assets_cfg = _load_yaml(Path(assets_path) if assets_path is not None else CONFIGS_DIR / "assets.yaml")
        self.f1_cfg = load_f1_config()

        if models is not None:
            missing = set(EXECUTION_ORDER) - set(models.keys())
            if missing:
                raise ValueError(f"Missing required model(s) in runner: {sorted(missing)}")
            self.models: dict[str, Any] = {mid: models[mid] for mid in EXECUTION_ORDER}
        elif checkpoint_dir is not None:
            self.models = load_pipeline_models_from_dir(checkpoint_dir, device=self.device)
        elif use_fake_data:
            self.models = build_tiny_pipeline_models(fake_data_dir=fake_data_dir, device=self.device)
        else:
            raise ValueError("Must supply either `models`, `checkpoint_dir`, or `use_fake_data=True`.")

    def _record_and_validate_wiring(
        self,
        wiring_verified: dict[str, dict[str, list[str]]],
        model_id: str,
        score_inputs: dict[str, Any],
        raw_inputs: dict[str, Any],
    ) -> None:
        _align_raw_keys_for_wiring(model_id, raw_inputs)
        validate_wiring_inputs(
            model_id,
            score_inputs.keys(),
            raw_inputs.keys(),
            strict_required=True,
        )
        wiring_verified[model_id] = {
            "scores": sorted(str(k) for k in score_inputs.keys()),
            "raw": sorted(str(k) for k in raw_inputs.keys()),
        }

    def run(
        self,
        *,
        series_df: pd.DataFrame,
        articles_df: pd.DataFrame,
        order_book_df: pd.DataFrame,
        run_time: pd.Timestamp | str,
        fold_id: str = "live",
        trained_through: pd.Timestamp | str | None = None,
        last_run_time: pd.Timestamp | str | None = None,
        force_market_switches: Mapping[str, bool] | None = None,
        account_equity_usd: float = 100_000.0,
        cash_usd: float | None = None,
        open_positions: Sequence[Mapping[str, Any]] | None = None,
        held_assets: Collection[str] | None = None,
        easy_to_borrow_assets: Collection[str] | None = None,
        require_etb_list_for_shorts: bool = False,
        membership_df: pd.DataFrame | None = None,
        sp500_members: Collection[str] | None = None,
        alt_history_years: Mapping[str, float] | None = None,
        x1_history: Sequence[float] | np.ndarray | pd.Series | None = None,
        alts_unlocked_override: bool | None = None,
        top_k: int | None = None,
        bottom_k: int | None = None,
        bearish_crypto_threshold: float = 0.0,
        candidate_assets: Sequence[str] | None = None,
        o3_n_paths: int = 32,
        o3_ddim_steps: int = 6,
        o3_seed: int = 42,
        enforce_oof_gap: bool = True,
        out_dir: Path | str | None = None,
    ) -> PipelineRunResult:
        """Execute all 21 models in strict ``EXECUTION_ORDER`` and return validated outputs."""
        rt = _to_utc_ts(run_time)
        is_live = str(fold_id).lower() == "live"
        tt_override = _to_utc_ts(trained_through) if trained_through is not None else None
        default_tt = tt_override if tt_override is not None else rt
        cadence_days = int(self.rules_cfg.get("schedule", {}).get("cadence_days", 2))
        prev_rt = _to_utc_ts(last_run_time) if last_run_time is not None else (rt - pd.Timedelta(days=cadence_days))
        resolved_cash = float(account_equity_usd if cash_usd is None else cash_usd)
        pos_list, held_set = _normalize_open_positions(open_positions, held_assets)

        # Strict point-in-time slicing across all raw tables before any model runs.
        series_pit = filter_pit(series_df, rt, time_col="known_time", reject_future=False)
        validate_series(series_pit, run_time=rt)
        articles_pit = slice_articles_pit(articles_df, rt, reject_future_rows=False)
        validate_articles(articles_pit, run_time=rt)
        order_book_pit = slice_order_book_pit(order_book_df, rt, reject_future_rows=False)
        validate_order_book(order_book_pit, run_time=rt)

        # Resolved asset universe for F1 / O1..O4.
        assets_list = (
            [str(a) for a in candidate_assets]
            if candidate_assets is not None
            else _infer_candidate_assets(series_pit, self.assets_cfg)
        )
        core_crypto, alt_crypto = _resolve_crypto_sets(self.assets_cfg)
        decider_threshold = float(self.models["N2"].config.get("decision_threshold", 0.50))
        raw_cr_decider = self.models["F2"].config.get("sizing", {}).get(
            "crypto_decider_threshold",
            decider_threshold,
        )
        crypto_decider_threshold = float(raw_cr_decider) if raw_cr_decider is not None else decider_threshold

        score_store: dict[str, pd.DataFrame] = {}
        wiring_verified: dict[str, dict[str, list[str]]] = {}
        n2_raw_probs: dict[str, float] = {"equities": 1.0, "crypto": 1.0}
        effective_switches: dict[str, bool] = {"equities": True, "crypto": True}
        f1_x1_history_arr = np.asarray(x1_history, dtype=np.float64) if x1_history is not None else None
        direction_map: dict[tuple[pd.Timestamp, str], str] = {}

        def _predict_o4_for_assets(
            asset_ids_seq: Sequence[str],
            dir_lookup: Mapping[str, str],
        ) -> pd.DataFrame:
            o4_model: O4Model = self.models["O4"]
            o4_tt = _resolve_trained_through(o4_model, default_tt, tt_override)
            o4_upstream = _concat_scores([score_store["O1"], score_store["O2"], score_store["O3"]])
            frames: list[pd.DataFrame] = []
            for aid in asset_ids_seq:
                sc_in, raw_in = extract_o4_inputs_at_time(
                    run_time=rt,
                    asset_id=str(aid),
                    scores=o4_upstream,
                    enforce_oof_gap=enforce_oof_gap and not is_live,
                    allow_live=is_live,
                )
                self._record_and_validate_wiring(wiring_verified, "O4", sc_in, raw_in)
                df_one = o4_model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=o4_tt,
                    asset_id=str(aid),
                    direction=dir_lookup.get(str(aid), "long"),
                )
                frames.append(df_one)
            return _concat_scores(frames)

        # Execute ALL 21 models strictly in frozen contracts.wiring.EXECUTION_ORDER.
        for model_id in EXECUTION_ORDER:
            model = self.models[model_id]
            m_tt = _resolve_trained_through(model, default_tt, tt_override)

            if model_id == "N1":
                sc_in: dict[str, Any] = {}
                raw_in = extract_n1_raw_inputs(articles_pit, rt, model.config, last_run_time=prev_rt)
                self._record_and_validate_wiring(wiring_verified, "N1", sc_in, raw_in)
                df_out = model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=m_tt,
                )
                if df_out.empty:
                    df_out = pd.DataFrame(
                        [
                            {
                                "run_time": rt,
                                "model_id": "N1",
                                "output_name": "relevance",
                                "asset_id": "NO_ARTICLES",
                                "value": 0.0,
                                "missing_flag": np.int8(1),
                                "fold_id": str(fold_id),
                                "trained_through": m_tt,
                            }
                        ]
                    )
                score_store["N1"] = df_out

            elif model_id == "N2":
                sc_in, raw_in = extract_n2_inputs(articles_pit, score_store["N1"], rt, model.config)
                self._record_and_validate_wiring(wiring_verified, "N2", sc_in, raw_in)
                raw_n2_df = model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=m_tt,
                )
                eff_n2_df, n2_raw_probs, effective_switches = _apply_market_switch_overrides(
                    raw_n2_df,
                    run_time=rt,
                    fold_id=fold_id,
                    trained_through=m_tt,
                    force_market_switches=force_market_switches,
                    decider_threshold=decider_threshold,
                    crypto_decider_threshold=crypto_decider_threshold,
                )
                validate_scores(eff_n2_df, enforce_oof_gap=enforce_oof_gap, allow_live=is_live)
                score_store["N2"] = eff_n2_df

            elif model_id in ("N3", "N4", "N5", "N6"):
                up_df = _concat_scores([score_store["N1"], score_store["N2"]])
                sc_in, raw_in = extract_n3_n6_inputs(
                    model_id=model_id,
                    articles_df=articles_pit,
                    series_df=series_pit,
                    upstream_scores_df=up_df,
                    run_time=rt,
                    config=model.config,
                )
                self._record_and_validate_wiring(wiring_verified, model_id, sc_in, raw_in)
                df_out = model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=m_tt,
                )
                score_store[model_id] = df_out

            elif model_id in ("P1", "P2", "P3", "P4", "P5") and (
                getattr(model, "is_catboost_tracker_baseline", False)
                or isinstance(model, CatBoostTrackerBaseline)
            ):
                sc_in = {u: score_store[u] for u in WIRING_TABLE[model_id].upstream_scores}
                raw_in = extract_tracker_raw_inputs_from_series(model_id, series_pit, rt, model.config)
                self._record_and_validate_wiring(wiring_verified, model_id, sc_in, raw_in)
                score_store[model_id] = model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=m_tt,
                )

            elif model_id == "P1":
                sc_in = {}
                raw_in = extract_p1_raw_inputs_from_series(series_pit, rt, model.config)
                self._record_and_validate_wiring(wiring_verified, "P1", sc_in, raw_in)
                score_store["P1"] = model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=m_tt,
                )

            elif model_id == "P2":
                sc_in, raw_in = extract_p2_features_at_time(
                    run_time=rt,
                    series=series_pit,
                    p1_scores=score_store["P1"],
                    config=model.config,
                    enforce_oof_gap=enforce_oof_gap and not is_live,
                    allow_live=is_live,
                )
                self._record_and_validate_wiring(wiring_verified, "P2", sc_in, raw_in)
                score_store["P2"] = model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=m_tt,
                    device=self.device,
                )

            elif model_id == "P3":
                sc_in, raw_in = extract_p3_features_at_time(
                    run_time=rt,
                    series=series_pit,
                    p1_scores=score_store["P1"],
                    p2_scores=score_store["P2"],
                    config=model.config,
                    enforce_oof_gap=enforce_oof_gap and not is_live,
                    allow_live=is_live,
                )
                self._record_and_validate_wiring(wiring_verified, "P3", sc_in, raw_in)
                score_store["P3"] = model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=m_tt,
                    device=self.device,
                )

            elif model_id == "P4":
                sc_in, raw_in = extract_p4_features_at_time(
                    run_time=rt,
                    series=series_pit,
                    upstream_scores={"P1": score_store["P1"], "P3": score_store["P3"]},
                    config=model.config,
                    enforce_oof_gap=enforce_oof_gap and not is_live,
                    allow_live=is_live,
                )
                self._record_and_validate_wiring(wiring_verified, "P4", sc_in, raw_in)
                score_store["P4"] = model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=m_tt,
                    device=self.device,
                )

            elif model_id == "P5":
                sc_in, raw_in = extract_p5_features_at_time(
                    run_time=rt,
                    series=series_pit,
                    upstream_scores={
                        "P1": score_store["P1"],
                        "P2": score_store["P2"],
                        "P4": score_store["P4"],
                    },
                    config=model.config,
                    enforce_oof_gap=enforce_oof_gap and not is_live,
                    allow_live=is_live,
                )
                self._record_and_validate_wiring(wiring_verified, "P5", sc_in, raw_in)
                score_store["P5"] = model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=m_tt,
                    device=self.device,
                )

            elif model_id == "X1":
                sc_in = {}
                raw_in = extract_x1_raw_inputs_from_series(series_pit, rt, model.config)
                self._record_and_validate_wiring(wiring_verified, "X1", sc_in, raw_in)
                score_store["X1"] = model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=m_tt,
                )

            elif model_id == "X2":
                sc_in, raw_in = extract_x2_inputs_from_tables(series_pit, rt, model.config)
                self._record_and_validate_wiring(wiring_verified, "X2", sc_in, raw_in)
                score_store["X2"] = model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=m_tt,
                )

            elif model_id == "X3":
                sc_in, raw_in = extract_x3_inputs_from_tables(
                    series_pit,
                    score_store["P2"],
                    rt,
                    model.config,
                )
                self._record_and_validate_wiring(wiring_verified, "X3", sc_in, raw_in)
                score_store["X3"] = model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=m_tt,
                )

            elif model_id == "X4":
                sc_in, raw_in = extract_x4_inputs_from_tables(
                    series_pit,
                    score_store["X3"],
                    rt,
                    model.config,
                )
                self._record_and_validate_wiring(wiring_verified, "X4", sc_in, raw_in)
                score_store["X4"] = model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=m_tt,
                )

            elif model_id == "F1":
                f1_up_ids = WIRING_TABLE["F1"].upstream_scores
                f1_up_df = _concat_scores([score_store[m] for m in f1_up_ids])
                if f1_x1_history_arr is None:
                    x1_rows = score_store["X1"].loc[
                        (score_store["X1"]["output_name"] == "crypto_macro_risk")
                        & (score_store["X1"]["missing_flag"] == 0)
                    ]
                    hist_for_f1 = x1_rows["value"].to_numpy(dtype=np.float64) if not x1_rows.empty else np.array([], dtype=np.float64)
                else:
                    hist_for_f1 = f1_x1_history_arr

                pf_status = {
                    "equity": float(account_equity_usd),
                    "cash": resolved_cash,
                    "n_open_positions": len(pos_list),
                    "held_assets": sorted(held_set),
                }
                sc_in, raw_in, _ = extract_f1_inputs_at_time(
                    series_pit,
                    f1_up_df,
                    rt,
                    assets=assets_list if assets_list else None,
                    membership_df=membership_df,
                    portfolio_status=pf_status,
                    config=model.config,
                    assets_cfg=self.assets_cfg,
                    rules_cfg=self.rules_cfg,
                    allow_missing_membership=(membership_df is None),
                    enforce_oof_gap=enforce_oof_gap and not is_live,
                    allow_live=is_live,
                    x1_history=hist_for_f1 if getattr(model, "x1_unlock_threshold", None) is None else None,
                    x1_threshold=getattr(model, "x1_unlock_threshold", None),
                    gate_alts=True,
                    alt_history_years=alt_history_years,
                )
                self._record_and_validate_wiring(wiring_verified, "F1", sc_in, raw_in)
                score_store["F1"] = model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=m_tt,
                )

            elif model_id == "F2":
                f2_up_ids = WIRING_TABLE["F2"].upstream_scores
                f2_up_df = _concat_scores([score_store[m] for m in f2_up_ids])
                cash_payload = {
                    "cash": resolved_cash,
                    "nav": float(account_equity_usd),
                    "free_cash": resolved_cash,
                }
                sc_in, raw_in, aux_info = extract_f2_inputs_at_time(
                    series_pit,
                    f2_up_df,
                    rt,
                    cash=cash_payload,
                    open_positions=pos_list,
                    config=model.config,
                    enforce_oof_gap=enforce_oof_gap and not is_live,
                    allow_live=is_live,
                )
                self._record_and_validate_wiring(wiring_verified, "F2", sc_in, raw_in)
                f2_out = model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=m_tt,
                    x1_threshold=aux_info.get("x1_threshold"),
                    alts_unlocked_override=alts_unlocked_override,
                    easy_to_borrow_assets=easy_to_borrow_assets,
                )
                # Ensure overflow picks beyond F2's max_picks also reflect disabled-market state
                # consistently (F2 emits missing_flag=1 for slotted market-off rows, but overflow
                # rows only propagate f1_missing).
                if not f2_out.empty and (not effective_switches["equities"] or not effective_switches["crypto"]):
                    f2_out = f2_out.copy()
                    for idx, row in f2_out.iterrows():
                        aid = str(row["asset_id"])
                        if aid.upper() == "CASH":
                            continue
                        is_cr = _is_crypto_symbol(aid, core_crypto, alt_crypto)
                        if (is_cr and not effective_switches["crypto"]) or (
                            not is_cr and not effective_switches["equities"]
                        ):
                            f2_out.at[idx, "value"] = np.float64(0.0)
                            f2_out.at[idx, "missing_flag"] = np.int8(1)
                score_store["F2"] = f2_out

            elif model_id == "O1":
                o1_assets = sorted(score_store["F1"]["asset_id"].astype(str).unique().tolist()) or list(assets_list)
                o1_up_df = _concat_scores([score_store[m] for m in O1_UPSTREAM_MODELS])
                pairs = [(rt, aid) for aid in o1_assets]
                batch = build_o1_batch_from_tables(
                    pairs=pairs,
                    series=series_pit,
                    scores=o1_up_df,
                    labels=None,
                    config=model.config,
                    enforce_oof_gap=enforce_oof_gap and not is_live,
                    allow_live=is_live,
                )
                sc_in = {mid: batch["score_inputs"].get(mid) for mid in O1_UPSTREAM_MODELS}
                raw_in = batch["raw_inputs"]
                self._record_and_validate_wiring(wiring_verified, "O1", sc_in, raw_in)
                score_store["O1"] = model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=m_tt,
                    asset_ids=o1_assets,
                    device=self.device,
                )

            elif model_id == "O2":
                o2_assets = sorted(score_store["F1"]["asset_id"].astype(str).unique().tolist()) or list(assets_list)
                o2_up_df = _concat_scores([score_store[m] for m in O2_UPSTREAM_MODELS])
                pairs = [(rt, aid) for aid in o2_assets]
                batch = build_o2_batch_from_tables(
                    pairs=pairs,
                    order_book=order_book_pit,
                    scores=o2_up_df,
                    config=model.config,
                    enforce_oof_gap=enforce_oof_gap and not is_live,
                    allow_live=is_live,
                )
                sc_in = {mid: batch["score_inputs"].get(mid) for mid in O2_UPSTREAM_MODELS}
                raw_in = batch["raw_inputs"]
                if getattr(model, "is_top_of_book_touch_baseline", False) and isinstance(
                    raw_in.get("recent_order_book"), dict
                ):
                    c_px, c_hspr, c_ok = _extract_causal_candle_touch_proxies(series_pit, rt, o2_assets)
                    ob_with_candles = dict(raw_in["recent_order_book"])
                    ob_with_candles["candle_ref_prices"] = c_px
                    ob_with_candles["candle_half_spread_bps"] = c_hspr
                    ob_with_candles["candle_valid_mask"] = c_ok
                    raw_in = {"recent_order_book": ob_with_candles}
                self._record_and_validate_wiring(wiring_verified, "O2", sc_in, raw_in)
                score_store["O2"] = model.predict(
                    run_time=rt,
                    score_inputs=sc_in,
                    raw_inputs=raw_in,
                    fold_id=fold_id,
                    trained_through=m_tt,
                    asset_ids=o2_assets,
                    device=self.device,
                )

            elif model_id == "O3":
                o3_assets = sorted(score_store["F1"]["asset_id"].astype(str).unique().tolist()) or list(assets_list)
                o3_up_df = _concat_scores([score_store[m] for m in WIRING_TABLE["O3"].upstream_scores])
                o3_frames: list[pd.DataFrame] = []
                for aid in o3_assets:
                    sc_in, raw_in = extract_o3_inputs_at_time(
                        run_time=rt,
                        asset_id=aid,
                        series=series_pit,
                        order_book=order_book_pit,
                        scores=o3_up_df,
                        config=model.config,
                        enforce_oof_gap=enforce_oof_gap and not is_live,
                        allow_live=is_live,
                    )
                    self._record_and_validate_wiring(wiring_verified, "O3", sc_in, raw_in)
                    _, df_one = model.predict_paths_and_scores(
                        run_time=rt,
                        score_inputs=sc_in,
                        raw_inputs=raw_in,
                        fold_id=fold_id,
                        trained_through=m_tt,
                        n_paths=o3_n_paths,
                        ddim_steps=o3_ddim_steps,
                        seed=o3_seed,
                    )
                    o3_frames.append(df_one)
                score_store["O3"] = _concat_scores(o3_frames)

            elif model_id == "O4":
                f1_df = score_store["F1"]
                o4_assets = sorted(f1_df["asset_id"].astype(str).unique().tolist()) or list(assets_list)
                init_dirs: dict[str, str] = {}
                for row in f1_df.loc[f1_df["output_name"] == "rank_score"].itertuples(index=False):
                    aid = str(row.asset_id)
                    if _is_crypto_symbol(aid, core_crypto, alt_crypto):
                        init_dirs[aid] = "long"
                    else:
                        init_dirs[aid] = "long" if float(row.value) >= 0.0 else "short"
                direction_map = {(rt, aid): init_dirs.get(aid, "long") for aid in o4_assets}
                score_store["O4"] = _predict_o4_for_assets(o4_assets, init_dirs)

        # ---- Trading rules & OrderIntent assembly after F1 + F2 + O1..O4 ----
        x1_rows = score_store["X1"].loc[score_store["X1"]["output_name"] == "crypto_macro_risk"]
        x1_val = float(x1_rows["value"].iloc[-1]) if not x1_rows.empty else None
        x1_mf = int(x1_rows["missing_flag"].iloc[-1]) if not x1_rows.empty else 1
        top_pct = float(self.rules_cfg.get("alt_coins", {}).get("unlock_crypto_risk_top_percentile", 0.40))
        if alts_unlocked_override is not None:
            alts_unlocked = bool(alts_unlocked_override)
        else:
            f1_x1_thresh = getattr(self.models["F1"], "x1_unlock_threshold", None)
            alts_unlocked = is_alt_coins_unlocked(
                x1_val,
                x1_missing_flag=x1_mf,
                x1_history=f1_x1_history_arr if f1_x1_thresh is None else None,
                x1_threshold=f1_x1_thresh,
                top_percentile=top_pct,
            )

        sel_cfg = self.f1_cfg.get("selection", {})
        resolved_top_k = int(sel_cfg.get("top_k_longs", 5) if top_k is None else top_k)
        resolved_bottom_k = int(sel_cfg.get("bottom_k_shorts", 5) if bottom_k is None else bottom_k)

        req_etb_rule = bool(self.rules_cfg.get("shorts", {}).get("require_alpaca_easy_to_borrow", True))
        if easy_to_borrow_assets is not None:
            etb_arg: Collection[str] | None = {str(a) for a in easy_to_borrow_assets}
        elif req_etb_rule and require_etb_list_for_shorts:
            etb_arg = ()
        else:
            etb_arg = None

        if isinstance(self.models.get("O1"), _LiveO1ClassPriorBaselineAdapter):
            # Constant unconditional class-prior baseline has no per-asset chart view; do not
            # blindly veto all longs/shorts on chart_disagreement while still feeding O1 priors to O4.
            chart_directions: dict[str, str] = {}
        else:
            chart_directions = _o1_directions_from_scores(score_store["O1"])

        picks = select_picks(
            score_store["F1"],
            top_k=resolved_top_k,
            bottom_k=resolved_bottom_k,
            trade_equities=effective_switches["equities"],
            trade_crypto=effective_switches["crypto"],
            held_assets=held_set,
            account_equity_usd=float(account_equity_usd),
            easy_to_borrow_assets=etb_arg,
            check_easy_to_borrow=req_etb_rule,
            sp500_members=sp500_members,
            alts_unlocked=alts_unlocked,
            alt_history_years=alt_history_years,
            chart_directions=chart_directions,
            bearish_crypto_threshold=float(bearish_crypto_threshold),
            rules_config=self.rules_cfg,
            assets_config=self.assets_cfg,
        )

        skipped_picks: list[dict[str, Any]] = picks.skipped.to_dict(orient="records") if not picks.skipped.empty else []

        # Re-run O4 ONLY for any picked asset whose chosen side differs from initial direction_map
        picked_rows: list[dict[str, Any]] = []
        if not picks.longs.empty:
            picked_rows.extend(picks.longs.to_dict(orient="records"))
        if not picks.shorts.empty:
            picked_rows.extend(picks.shorts.to_dict(orient="records"))

        flipped_dirs: dict[str, str] = {}
        for pr in picked_rows:
            aid = str(pr["asset_id"])
            side = str(pr["side"])
            if direction_map.get((rt, aid)) != side:
                flipped_dirs[aid] = side
        if flipped_dirs:
            rescore_df = _predict_o4_for_assets(sorted(flipped_dirs.keys()), flipped_dirs)
            o4_keep = score_store["O4"].loc[~score_store["O4"]["asset_id"].isin(flipped_dirs.keys())]
            score_store["O4"] = _concat_scores([o4_keep, rescore_df])

        f2_allocs = _extract_f2_allocations(score_store["F2"])
        o4_levels = _extract_o4_levels(score_store["O4"])

        max_short_frac = float(self.rules_cfg.get("shorts", {}).get("max_single_short_nav_frac", 0.03))
        min_eq_usd = float(self.rules_cfg.get("shorts", {}).get("min_account_equity_usd", 2000.0))
        max_cal_days = int(self.rules_cfg.get("holding", {}).get("max_calendar_days", 14))
        cancel_leftover = bool(self.rules_cfg.get("holding", {}).get("cancel_leftover_exits_before_day14_close", True))
        min_dollar_trade = float(self.models["F2"].config.get("sizing", {}).get("min_dollar_trade", 1.0))

        remaining_cash = max(0.0, float(resolved_cash))
        order_intents: list[OrderIntent] = []

        # If BOTH markets are switched off, emit 0 new trade orders (keeping open positions untouched).
        if not (effective_switches["equities"] or effective_switches["crypto"]):
            picked_rows = []

        for pr in picked_rows:
            aid = str(pr["asset_id"])
            asset_class: AssetClass = "crypto" if str(pr["asset_class"]) == "crypto" else "equity"
            side: OrderSide = "short" if str(pr["side"]) == "short" else "long"
            rank_score = float(pr["value"])

            # Defense-in-depth market/side checks
            if asset_class == "crypto" and (not effective_switches["crypto"] or side == "short"):
                skipped_picks.append({"asset_id": aid, "side_candidate": side, "value": rank_score, "reason": "crypto_rule_block"})
                continue
            if asset_class == "equity" and not effective_switches["equities"]:
                skipped_picks.append({"asset_id": aid, "side_candidate": side, "value": rank_score, "reason": "equity_market_off"})
                continue
            if side == "short" and float(account_equity_usd) < min_eq_usd:
                skipped_picks.append({"asset_id": aid, "side_candidate": side, "value": rank_score, "reason": "equity_below_2000"})
                continue

            f2_entry = f2_allocs.get(aid)
            if f2_entry is None:
                skipped_picks.append({"asset_id": aid, "side_candidate": side, "value": rank_score, "reason": "f2_missing"})
                continue
            f2_usd, f2_mf = f2_entry
            if f2_mf != 0 or not math.isfinite(f2_usd):
                skipped_picks.append({"asset_id": aid, "side_candidate": side, "value": rank_score, "reason": "f2_missing"})
                continue
            if f2_usd == 0.0:
                skipped_picks.append({"asset_id": aid, "side_candidate": side, "value": rank_score, "reason": "f2_zero_allocation"})
                continue
            if side == "long" and f2_usd < 0.0:
                skipped_picks.append({"asset_id": aid, "side_candidate": side, "value": rank_score, "reason": "f2_direction_mismatch"})
                continue
            if side == "short" and f2_usd > 0.0:
                skipped_picks.append({"asset_id": aid, "side_candidate": side, "value": rank_score, "reason": "f2_direction_mismatch"})
                continue

            target_dollars = abs(float(f2_usd))
            if side == "short":
                cap_usd = max(0.0, float(account_equity_usd) * max_short_frac)
                target_dollars = min(target_dollars, cap_usd)
                if target_dollars > remaining_cash:
                    target_dollars = remaining_cash
            else:
                target_dollars = min(target_dollars, remaining_cash)

            if target_dollars < min_dollar_trade:
                skipped_picks.append({"asset_id": aid, "side_candidate": side, "value": rank_score, "reason": "below_min_trade_usd"})
                continue

            o4_entry = o4_levels.get(aid)
            if o4_entry is None:
                skipped_picks.append({"asset_id": aid, "side_candidate": side, "value": rank_score, "reason": "o4_missing"})
                continue
            levels, o4_mf = o4_entry
            if o4_mf != 0 or not {"entry_price", "take_profit_price", "stop_loss_price"}.issubset(levels):
                skipped_picks.append({"asset_id": aid, "side_candidate": side, "value": rank_score, "reason": "o4_missing"})
                continue
            ep = float(levels["entry_price"])
            tp = float(levels["take_profit_price"])
            sl = float(levels["stop_loss_price"])
            if not validate_order_geometry(side, ep, tp, sl):
                skipped_picks.append({"asset_id": aid, "side_candidate": side, "value": rank_score, "reason": "invalid_order_geometry"})
                continue

            day14_utc, _ = compute_day14_exit_time(rt, asset_class, max_calendar_days=max_cal_days)
            etb_checked = side == "short" and etb_arg is not None and aid in set(etb_arg)
            order_intents.append(
                OrderIntent(
                    symbol=aid,
                    asset_class=asset_class,
                    side=side,
                    target_dollars=float(target_dollars),
                    entry_price=ep,
                    take_profit_price=tp,
                    stop_loss_price=sl,
                    day14_exit_time=day14_utc.isoformat(),
                    cancel_leftover_exits_first=cancel_leftover,
                    rank_score=rank_score,
                    o1_direction=chart_directions.get(aid, "neutral"),
                    max_short_nav_frac=max_short_frac if side == "short" else None,
                    easy_to_borrow_checked=etb_checked,
                    model_fold_id=str(fold_id),
                )
            )
            remaining_cash = max(0.0, remaining_cash - target_dollars)

        # Combine and validate full 21-model SCORES_SCHEMA table
        combined_scores = _concat_scores([score_store[m] for m in EXECUTION_ORDER])
        validate_scores(combined_scores, enforce_oof_gap=enforce_oof_gap, allow_live=is_live)
        emitted_set = set(combined_scores["model_id"].astype(str).unique().tolist())
        missing_models = set(EXECUTION_ORDER) - emitted_set
        if missing_models:
            raise RuntimeError(f"Pipeline did not emit scores for all 21 models; missing: {sorted(missing_models)}")

        output_paths: dict[str, str] = {}
        result = PipelineRunResult(
            run_time=rt,
            fold_id=str(fold_id),
            trained_through=default_tt,
            execution_order=EXECUTION_ORDER,
            wiring_verified=wiring_verified,
            scores_df=combined_scores,
            n2_raw_probs=n2_raw_probs,
            force_market_switches=dict(force_market_switches) if force_market_switches is not None else None,
            effective_market_switches=effective_switches,
            alts_unlocked=bool(alts_unlocked),
            order_intents=order_intents,
            skipped_picks=skipped_picks,
            account_equity_usd=float(account_equity_usd),
            cash_usd=resolved_cash,
            kept_open_positions=sorted(held_set),
            output_paths=output_paths,
        )

        if out_dir is not None:
            target = Path(out_dir)
            target.mkdir(parents=True, exist_ok=True)
            scores_path = write_parquet(combined_scores, target / "scores.parquet", "scores")
            summary_path = target / "run_summary.json"
            result.output_paths["scores_parquet"] = str(scores_path)
            result.output_paths["summary_json"] = str(summary_path)
            summary_path.write_text(json.dumps(result.to_summary_dict(), indent=2), encoding="utf-8")

        return result


def _parse_switch(val: str) -> bool | None:
    low = str(val).strip().lower()
    if low == "auto":
        return None
    if low in ("on", "true", "1", "yes"):
        return True
    if low in ("off", "false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid switch value '{val}'; expected auto|on|off.")


def _default_fake_run_time(tables: Mapping[str, pd.DataFrame]) -> pd.Timestamp:
    ob = tables["order_book"]
    s = tables["series"]
    spy_kt = s.loc[(s["asset_id"] == "SPY") & (s["field"] == "close_1d"), "known_time"]
    if not spy_kt.empty:
        return _to_utc_ts(spy_kt.max())
    if not ob.empty:
        return _to_utc_ts(ob["time"].max())
    return _to_utc_ts(s["known_time"].max())


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run all 21 Portfolio Manager v2 models in order.")
    parser.add_argument("--fake-data", action="store_true", help="Run tiny CPU models on tests/fake_data/.")
    parser.add_argument("--fake-data-dir", type=Path, default=FAKE_DATA_DIR, help="Path to fake_data Parquet dir.")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Directory with saved 21-model checkpoints.")
    parser.add_argument("--run-time", type=str, default=None, help="UTC ISO-8601 run_time timestamp.")
    parser.add_argument("--fold-id", type=str, default="live", help="Fold ID written to scores (default: live).")
    parser.add_argument("--force-equities", type=_parse_switch, default=None, help="auto|on|off override for equities.")
    parser.add_argument("--force-crypto", type=_parse_switch, default=None, help="auto|on|off override for crypto.")
    parser.add_argument("--account-equity", type=float, default=100_000.0, help="Account equity in USD.")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device (locked to cpu before gate sign-off).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPORTS_DIR / "live_runs" / "fake_smoke",
        help="Directory for scores.parquet and run_summary.json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    enforce_cpu_when_locked(args.device)
    if not args.fake_data and args.checkpoint_dir is None:
        parser.error("Supply either --fake-data (tiny CPU smoke mode) or --checkpoint-dir.")

    if args.fake_data:
        tables = load_fake_tables(args.fake_data_dir)
        run_time = _to_utc_ts(args.run_time) if args.run_time else _default_fake_run_time(tables)
        series_df = tables["series"]
        articles_df = tables["articles"]
        order_book_df = tables["order_book"]
        # Synthetic permissive ETB list for offline fake-data demo (live mode passes Alpaca ETB list).
        assets_cfg = _load_yaml(CONFIGS_DIR / "assets.yaml")
        core_c, alt_c = _resolve_crypto_sets(assets_cfg)
        all_cands = _infer_candidate_assets(filter_pit(series_df, run_time, time_col="known_time"), assets_cfg)
        etb_assets: list[str] | None = [a for a in all_cands if not _is_crypto_symbol(a, core_c, alt_c)]
    else:
        raise NotImplementedError(
            "Real-data table loading is deferred until Wave 2/5 after reports/data_gate.json is signed."
        )

    switches: dict[str, bool] = {}
    if args.force_equities is not None:
        switches["equities"] = bool(args.force_equities)
    if args.force_crypto is not None:
        switches["crypto"] = bool(args.force_crypto)

    if args.fake_data:
        tiny_models = build_tiny_pipeline_models(
            fake_data_dir=args.fake_data_dir,
            device=args.device,
            max_trained_through=run_time,
        )
        runner = PortfolioPipelineRunner(
            models=tiny_models,
            device=args.device,
        )
    else:
        runner = PortfolioPipelineRunner(
            checkpoint_dir=args.checkpoint_dir,
            fake_data_dir=args.fake_data_dir,
            use_fake_data=False,
            device=args.device,
        )
    res = runner.run(
        series_df=series_df,
        articles_df=articles_df,
        order_book_df=order_book_df,
        run_time=run_time,
        fold_id=args.fold_id,
        force_market_switches=switches if switches else None,
        account_equity_usd=args.account_equity,
        easy_to_borrow_assets=etb_assets,
        out_dir=args.out_dir,
    )

    summary = res.to_summary_dict()
    print(
        f"[S2] run_time={summary['run_time']} models={summary['n_models_emitted']}/21 "
        f"rows={summary['n_scores_rows']} switches={summary['effective_market_switches']} "
        f"alts_unlocked={summary['alts_unlocked']} orders={summary['n_order_intents']} "
        f"skipped={summary['n_skipped_picks']}"
    )
    for oi in res.order_intents:
        print(
            f"  ORDER {oi.side.upper():5s} {oi.symbol:10s} ${oi.target_dollars:10.2f} "
            f"entry={oi.entry_price:.4f} tp={oi.take_profit_price:.4f} sl={oi.stop_loss_price:.4f} "
            f"day14={oi.day14_exit_time}"
        )
    if res.output_paths:
        print(f"  scores:  {res.output_paths['scores_parquet']}")
        print(f"  summary: {res.output_paths['summary_json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
