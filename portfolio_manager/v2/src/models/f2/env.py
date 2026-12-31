"""RL environment, PIT observation encoder, and constraint projection for Model F2 (Investment amount).

Wraps src/backtest/{simulator,costs}.py rules directly so F2 experiences exact:
- Bid-ask half-spread + slippage + commission + overnight short-borrow costs.
- Overnight gap fills (at gapped open price, both adverse SL and favorable TP gaps).
- Conservative intrabar ordering (SL assumed first if both SL and TP hit in one bar).
- Overlapping concurrent positions with exact mark-to-market equity curve.
- Day-14 calendar exit (XNYS rollback for equities, exact calendar day 14 for crypto),
  cancelling leftover TP/SL exit orders BEFORE closing.
- Starting exit levels: 2.8x daily vol TP / 1.4x daily vol SL (until O4 is trained).
- Trading rules: 3% single-short NAV cap, $2,000 minimum equity for shorts, easy-to-borrow
  check, long-only crypto (bearish crypto skipped), alt coin unlock via X1, repeat-held skip,
  N2 market-decider switch.

Zero future data enters observations: every series/score lookup joins strictly on known_time <= run_time.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from contracts.asof import asof_join_scores, filter_pit
from contracts.validators import _to_utc_ts
from contracts.wiring import WIRING_TABLE
from src.backtest.costs import (
    AssetClass,
    CostModel,
    CostModelConfig,
    count_borrow_days,
    ensure_utc_timestamp,
)
from src.backtest.simulator import (
    ClosedTrade,
    Direction,
    ExitReason,
    OpenPosition,
    RejectedOrder,
    SimulatorConfig,
    TradeOrder,
    TradingRules,
    bars_from_series_df,
    compute_day14_exit_time,
    compute_starting_exit_levels,
)
from src.paths import CONFIGS_DIR

DEFAULT_F2_CONFIG_PATH = CONFIGS_DIR / "models" / "f2.yaml"
DEFAULT_ASSETS_CONFIG_PATH = CONFIGS_DIR / "assets.yaml"
DEFAULT_RULES_CONFIG_PATH = CONFIGS_DIR / "rules.yaml"

F2_UPSTREAM_MODELS: tuple[str, ...] = WIRING_TABLE["F2"].upstream_scores
F2_RAW_INPUT_KEYS: tuple[str, ...] = WIRING_TABLE["F2"].raw_inputs

F2_UPSTREAM_OUTPUT_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (mid, out_name)
    for mid in F2_UPSTREAM_MODELS
    for out_name in WIRING_TABLE[mid].output_names
)

F2_SCORE_VALUE_NAMES: tuple[str, ...] = tuple(
    f"score_{mid}_{out_name}" for mid, out_name in F2_UPSTREAM_OUTPUT_PAIRS
)
F2_SCORE_MISS_NAMES: tuple[str, ...] = tuple(
    f"miss_{mid}_{out_name}" for mid, out_name in F2_UPSTREAM_OUTPUT_PAIRS
)
F2_SP500_FEATURE_NAMES: tuple[str, ...] = (
    "sp500_ret_1d",
    "sp500_ret_5d",
    "sp500_ret_20d",
    "sp500_change_missing",
)
F2_PORTFOLIO_FEATURE_NAMES: tuple[str, ...] = (
    "cash_frac",
    "long_exposure_frac",
    "short_exposure_frac",
    "gross_exposure_frac",
    "open_count_norm",
    "equity_above_short_min",
    "log_nav_norm",
    "portfolio_missing",
)
F2_GLOBAL_FEATURE_NAMES: tuple[str, ...] = (
    *F2_SCORE_VALUE_NAMES,
    *F2_SCORE_MISS_NAMES,
    *F2_SP500_FEATURE_NAMES,
    *F2_PORTFOLIO_FEATURE_NAMES,
)
F2_PICK_FEATURE_NAMES: tuple[str, ...] = (
    "active_flag",
    "f1_rank_score",
    "f1_missing_flag",
    "is_crypto",
    "is_short_candidate",
    "is_held_flag",
    "market_enabled_flag",
    "asset_aux_score",
    "asset_aux_missing",
    "asset_daily_vol",
    "is_easy_to_borrow",
    "cand_rank_norm",
)

GLOBAL_DIM = len(F2_GLOBAL_FEATURE_NAMES)
PICK_FEAT_DIM = len(F2_PICK_FEATURE_NAMES)


def compute_obs_dim(max_picks: int) -> int:
    """Return flattened observation vector dimension for ``max_picks`` candidate slots."""
    if max_picks < 1:
        raise ValueError(f"max_picks must be >= 1, got {max_picks}")
    return GLOBAL_DIM + int(max_picks) * PICK_FEAT_DIM


def load_f2_config(
    path: Path | str | None = None,
    *,
    tiny: bool = False,
    algorithm: str | None = None,
) -> dict[str, Any]:
    """Load F2 YAML config; when tiny=True, apply tiny CPU smoke overrides."""
    cfg_path = Path(path) if path is not None else DEFAULT_F2_CONFIG_PATH
    cfg = copy.deepcopy(yaml.safe_load(cfg_path.read_text(encoding="utf-8")))
    if tiny and "tiny" in cfg:
        tiny_cfg = cfg["tiny"]
        if "max_picks" in tiny_cfg:
            cfg["max_picks"] = int(tiny_cfg["max_picks"])
        for algo in ("sac", "ppo"):
            if algo in tiny_cfg:
                cfg[algo] = {**cfg.get(algo, {}), **tiny_cfg[algo]}
    if algorithm is not None:
        algo_norm = str(algorithm).strip().lower()
        if algo_norm not in ("sac", "ppo"):
            raise ValueError(f"Unsupported F2 algorithm '{algorithm}'; expected 'sac' or 'ppo'.")
        cfg["algorithm"] = algo_norm
    return cfg


def load_assets_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load frozen configs/assets.yaml."""
    cfg_path = Path(path) if path is not None else DEFAULT_ASSETS_CONFIG_PATH
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def load_rules_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load frozen configs/rules.yaml."""
    cfg_path = Path(path) if path is not None else DEFAULT_RULES_CONFIG_PATH
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def _resolve_crypto_sets(assets_cfg: dict[str, Any] | None = None) -> tuple[set[str], set[str]]:
    acfg = assets_cfg if assets_cfg is not None else load_assets_config()
    core = {str(x) for x in acfg.get("crypto_core", [])}
    alts = {str(x) for x in acfg.get("crypto_alts_candidates", [])}
    return core, alts


def _is_crypto_symbol(asset_id: str, crypto_core: set[str], crypto_alts: set[str]) -> bool:
    return asset_id in crypto_core or asset_id in crypto_alts or asset_id.endswith("/USD")


def _safe_float(val: Any, default: float = 0.0) -> tuple[float, int]:
    """Convert scalar to finite float; return (val, 0) if valid else (default, 1)."""
    if val is None:
        return default, 1
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default, 1
    if not math.isfinite(f):
        return default, 1
    return f, 0


def _clip_val(val: float, limit: float) -> float:
    return float(max(-limit, min(limit, val)))


def _extract_scalar_score(
    payload: Any,
    output_name: str,
    *,
    fill_value: float = 0.0,
) -> tuple[float, int]:
    """Extract (value, missing_flag) for one (model_id, output_name) from flexible score payloads."""
    if payload is None:
        return fill_value, 1
    if isinstance(payload, pd.DataFrame):
        if payload.empty:
            return fill_value, 1
        sub = payload
        if "output_name" in sub.columns:
            sub = sub.loc[sub["output_name"] == output_name]
        if sub.empty:
            return fill_value, 1
        if "run_time" in sub.columns:
            sub = sub.sort_values("run_time")
        vals = pd.to_numeric(sub["value"], errors="coerce").to_numpy(dtype=np.float64)
        if "missing_flag" in sub.columns:
            mflags = pd.to_numeric(sub["missing_flag"], errors="coerce").fillna(1).to_numpy(dtype=np.int64)
        else:
            mflags = np.zeros(len(vals), dtype=np.int64)
        valid_mask = (mflags == 0) & np.isfinite(vals)
        if not np.any(valid_mask):
            return fill_value, 1
        return float(np.mean(vals[valid_mask])), 0
    if isinstance(payload, Mapping):
        if output_name in payload:
            raw = payload[output_name]
            if isinstance(raw, tuple) and len(raw) == 2:
                v, mf = _safe_float(raw[0], fill_value)
                return (fill_value, 1) if (mf == 1 or int(raw[1]) != 0) else (v, 0)
            return _safe_float(raw, fill_value)
        if "value" in payload:
            v, mf = _safe_float(payload["value"], fill_value)
            pf = int(payload.get("missing_flag", 0))
            return (fill_value, 1) if (mf == 1 or pf != 0) else (v, 0)
        return fill_value, 1
    if isinstance(payload, tuple) and len(payload) == 2:
        v, mf = _safe_float(payload[0], fill_value)
        return (fill_value, 1) if (mf == 1 or int(payload[1]) != 0) else (v, 0)
    return _safe_float(payload, fill_value)


def _extract_asset_aux_score(
    score_inputs: Mapping[str, Any] | None,
    asset_id: str,
    is_crypto: bool,
    *,
    fill_value: float = 0.0,
) -> tuple[float, int]:
    """Lookup per-asset upstream signal from N6 (crypto), or P5/N5 (equity) when keyed by asset_id."""
    if not score_inputs:
        return fill_value, 1
    candidates = (("N6", "coin_projected_return"),) if is_crypto else (
        ("P5", "fat_cap_score"),
        ("N5", "sector_projected_return"),
    )
    for mid, out_name in candidates:
        payload = score_inputs.get(mid)
        if isinstance(payload, pd.DataFrame) and not payload.empty and "asset_id" in payload.columns:
            sub = payload.loc[payload["asset_id"] == asset_id]
            if "output_name" in sub.columns:
                sub = sub.loc[sub["output_name"] == out_name]
            if not sub.empty:
                v, mf = _extract_scalar_score(sub, out_name, fill_value=fill_value)
                if mf == 0:
                    return v, 0
    return fill_value, 1


def _parse_sp500_change(raw_sp: Any, *, fill_value: float = 0.0) -> tuple[float, float, float, int]:
    """Parse raw_inputs['sp500_change'] into (ret_1d, ret_5d, ret_20d, missing_flag)."""
    if raw_sp is None:
        return fill_value, fill_value, fill_value, 1
    if isinstance(raw_sp, Mapping):
        r1, m1 = _safe_float(raw_sp.get("ret_1d", raw_sp.get("sp500_ret_1d")), fill_value)
        r5, m5 = _safe_float(raw_sp.get("ret_5d", raw_sp.get("sp500_ret_5d")), fill_value)
        r20, m20 = _safe_float(raw_sp.get("ret_20d", raw_sp.get("sp500_ret_20d")), fill_value)
        if m1 and m5 and m20:
            return fill_value, fill_value, fill_value, 1
        return r1, r5, r20, 0
    if isinstance(raw_sp, pd.DataFrame):
        if raw_sp.empty:
            return fill_value, fill_value, fill_value, 1
        row = raw_sp.iloc[-1].to_dict()
        return _parse_sp500_change(row, fill_value=fill_value)
    if isinstance(raw_sp, (pd.Series, np.ndarray, list, tuple)):
        arr = np.asarray(raw_sp, dtype=np.float64).ravel()
        if arr.size == 0 or not np.any(np.isfinite(arr)):
            return fill_value, fill_value, fill_value, 1
        r1, m1 = _safe_float(arr[0], fill_value)
        r5, m5 = _safe_float(arr[1] if arr.size > 1 else arr[0], fill_value)
        r20, m20 = _safe_float(arr[2] if arr.size > 2 else (arr[1] if arr.size > 1 else arr[0]), fill_value)
        return r1, r5, r20, int(m1 and m5 and m20)
    r1, m1 = _safe_float(raw_sp, fill_value)
    if m1:
        return fill_value, fill_value, fill_value, 1
    return r1, r1, r1, 0


def _parse_open_positions(
    raw_open: Any,
) -> tuple[float, float, float, set[str], int, int]:
    """Parse raw_inputs['open_positions'] -> (long_mv, short_mv, accrued_borrow, held_ids, count, missing_flag)."""
    if raw_open is None:
        return 0.0, 0.0, 0.0, set(), 0, 1

    records: list[Mapping[str, Any]] = []
    if isinstance(raw_open, pd.DataFrame):
        if raw_open.empty:
            return 0.0, 0.0, 0.0, set(), 0, 0
        records = [dict(r) for r in raw_open.to_dict(orient="records")]
    elif isinstance(raw_open, Mapping):
        if "positions" in raw_open and isinstance(raw_open["positions"], (list, tuple)):
            records = [r for r in raw_open["positions"] if isinstance(r, Mapping)]
        else:
            for k, v in raw_open.items():
                if isinstance(v, Mapping):
                    rec = dict(v)
                    rec.setdefault("asset_id", str(k))
                    records.append(rec)
                else:
                    mv, mf = _safe_float(v, 0.0)
                    if mf == 0:
                        records.append({"asset_id": str(k), "signed_market_value": mv})
    elif isinstance(raw_open, (list, tuple)):
        if not raw_open:
            return 0.0, 0.0, 0.0, set(), 0, 0
        for item in raw_open:
            if isinstance(item, Mapping):
                records.append(item)
            elif hasattr(item, "asset_id") and hasattr(item, "quantity"):
                # Direct OpenPosition dataclass support from src.backtest.simulator
                price = float(getattr(item, "entry_ref_price", 0.0))
                mv = float(getattr(item, "quantity", 0.0)) * price
                direction = str(getattr(item, "direction", "long")).lower()
                records.append(
                    {
                        "asset_id": str(getattr(item, "asset_id")),
                        "market_value": mv,
                        "direction": direction,
                    }
                )
    else:
        return 0.0, 0.0, 0.0, set(), 0, 1

    long_mv = 0.0
    short_mv = 0.0
    accrued_borrow = 0.0
    held: set[str] = set()
    for rec in records:
        aid = str(rec.get("asset_id", "")).strip()
        if aid:
            held.add(aid)
        bor, bm = _safe_float(rec.get("accrued_borrow", 0.0), 0.0)
        if bm == 0 and bor > 0.0:
            accrued_borrow += bor

        if "signed_market_value" in rec:
            smv, sm = _safe_float(rec["signed_market_value"], 0.0)
            if sm == 0:
                if smv >= 0.0:
                    long_mv += smv
                else:
                    short_mv += -smv
            continue

        direction = str(rec.get("direction", rec.get("side", "long"))).strip().lower()
        if "market_value" in rec:
            mv, mm = _safe_float(rec["market_value"], 0.0)
            if mm == 0:
                if mv < 0.0 or direction == "short":
                    short_mv += abs(mv)
                else:
                    long_mv += abs(mv)
            continue

        qty, qm = _safe_float(rec.get("quantity", rec.get("qty", 0.0)), 0.0)
        px, pm = _safe_float(
            rec.get("mark_price", rec.get("price", rec.get("entry_ref_price", 0.0))),
            0.0,
        )
        if qm == 0 and pm == 0:
            mv = qty * px
            if mv < 0.0 or direction == "short":
                short_mv += abs(mv)
            else:
                long_mv += abs(mv)

    return long_mv, short_mv, accrued_borrow, held, len(held), 0


def _parse_cash_and_nav(
    raw_cash: Any,
    existing_long_mv: float,
    existing_short_mv: float,
    accrued_borrow: float,
    *,
    short_margin_requirement: float,
    default_initial_equity: float,
) -> tuple[float, float, float, int]:
    """Parse raw_inputs['cash'] -> (cash, nav, free_cash, missing_flag)."""
    missing_flag = 0
    explicit_nav: float | None = None
    if raw_cash is None:
        cash = float(default_initial_equity)
        missing_flag = 1
    elif isinstance(raw_cash, Mapping):
        cash, missing_flag = _safe_float(raw_cash.get("cash", raw_cash.get("available_cash")), default_initial_equity)
        if "nav" in raw_cash or "equity" in raw_cash:
            nv, nm = _safe_float(raw_cash.get("nav", raw_cash.get("equity")), 0.0)
            if nm == 0 and nv >= 0.0:
                explicit_nav = nv
    elif isinstance(raw_cash, pd.DataFrame):
        if raw_cash.empty:
            cash, missing_flag = float(default_initial_equity), 1
        else:
            row = raw_cash.iloc[-1].to_dict()
            return _parse_cash_and_nav(
                row,
                existing_long_mv,
                existing_short_mv,
                accrued_borrow,
                short_margin_requirement=short_margin_requirement,
                default_initial_equity=default_initial_equity,
            )
    elif isinstance(raw_cash, (np.ndarray, list, tuple, pd.Series)):
        arr = np.asarray(raw_cash, dtype=np.float64).ravel()
        cash, missing_flag = _safe_float(arr[0] if arr.size > 0 else None, default_initial_equity)
    else:
        cash, missing_flag = _safe_float(raw_cash, default_initial_equity)

    cash = max(0.0, cash)
    nav = (
        explicit_nav
        if explicit_nav is not None
        else (cash + existing_long_mv - existing_short_mv - accrued_borrow)
    )
    nav = max(0.0, nav)
    free_cash = max(0.0, cash - short_margin_requirement * existing_short_mv - accrued_borrow)
    return cash, nav, free_cash, missing_flag


def _parse_f1_candidates(
    f1_payload: Any,
    *,
    default_daily_vol: float,
    assets_cfg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Extract ordered candidate asset dicts from score_inputs['F1']."""
    core_set, alt_set = _resolve_crypto_sets(assets_cfg)
    candidates: list[dict[str, Any]] = []

    if f1_payload is None:
        return candidates

    if isinstance(f1_payload, pd.DataFrame):
        if f1_payload.empty:
            return candidates
        sub = f1_payload.copy()
        if "model_id" in sub.columns:
            sub = sub.loc[sub["model_id"] == "F1"]
        if "output_name" in sub.columns:
            sub = sub.loc[sub["output_name"] == "rank_score"]
        if sub.empty:
            return candidates
        if "run_time" in sub.columns:
            sub = sub.sort_values("run_time").drop_duplicates(subset=["asset_id"], keep="last")
        for r in sub.to_dict(orient="records"):
            aid = str(r["asset_id"])
            if aid.upper() == "CASH":
                continue
            raw_mflag = int(r["missing_flag"]) if pd.notna(r.get("missing_flag")) else 0
            val, val_m = _safe_float(r.get("value"), 0.0)
            mflag = 1 if (raw_mflag != 0 or val_m != 0) else 0
            is_crypto = _is_crypto_symbol(aid, core_set, alt_set)
            is_alt = is_crypto and (aid not in core_set)
            dvol, dvm = _safe_float(r.get("daily_vol"), default_daily_vol)
            if dvm or dvol <= 0.0:
                dvol = default_daily_vol
            etb = bool(r["easy_to_borrow"]) if r.get("easy_to_borrow") is not None and pd.notna(r.get("easy_to_borrow")) else True
            hist_yrs = r.get("alt_history_years")
            candidates.append(
                {
                    "asset_id": aid,
                    "f1_score": val if mflag == 0 else 0.0,
                    "f1_missing": mflag,
                    "is_crypto": is_crypto,
                    "is_alt_coin": is_alt,
                    "asset_class": "crypto" if is_crypto else "equity",
                    "daily_vol": dvol,
                    "is_easy_to_borrow": etb,
                    "alt_history_years": float(hist_yrs) if hist_yrs is not None and pd.notna(hist_yrs) else None,
                    "entry_price": float(r["entry_price"]) if r.get("entry_price") is not None and pd.notna(r.get("entry_price")) else None,
                }
            )
    elif isinstance(f1_payload, Mapping):
        if "value" in f1_payload and "asset_id" in f1_payload:
            aid = str(f1_payload["asset_id"])
            val, vm = _safe_float(f1_payload["value"], 0.0)
            mf = 1 if (vm or int(f1_payload.get("missing_flag", 0)) != 0) else 0
            is_crypto = _is_crypto_symbol(aid, core_set, alt_set)
            candidates.append(
                {
                    "asset_id": aid,
                    "f1_score": val if mf == 0 else 0.0,
                    "f1_missing": mf,
                    "is_crypto": is_crypto,
                    "is_alt_coin": is_crypto and (aid not in core_set),
                    "asset_class": "crypto" if is_crypto else "equity",
                    "daily_vol": default_daily_vol,
                    "is_easy_to_borrow": True,
                    "alt_history_years": None,
                    "entry_price": None,
                }
            )
        else:
            for k, v in f1_payload.items():
                aid = str(k)
                if aid.upper() == "CASH" or aid == "rank_score":
                    continue
                if isinstance(v, tuple) and len(v) == 2:
                    val, vm = _safe_float(v[0], 0.0)
                    mf = 1 if (vm or int(v[1]) != 0) else 0
                elif isinstance(v, Mapping):
                    val, vm = _safe_float(v.get("value"), 0.0)
                    mf = 1 if (vm or int(v.get("missing_flag", 0)) != 0) else 0
                else:
                    val, vm = _safe_float(v, 0.0)
                    mf = vm
                is_crypto = _is_crypto_symbol(aid, core_set, alt_set)
                candidates.append(
                    {
                        "asset_id": aid,
                        "f1_score": val if mf == 0 else 0.0,
                        "f1_missing": mf,
                        "is_crypto": is_crypto,
                        "is_alt_coin": is_crypto and (aid not in core_set),
                        "asset_class": "crypto" if is_crypto else "equity",
                        "daily_vol": default_daily_vol,
                        "is_easy_to_borrow": True,
                        "alt_history_years": None,
                        "entry_price": None,
                    }
                )

    # Sort deterministically: valid scores first by |score| descending, then asset_id ascending
    candidates.sort(key=lambda c: (c["f1_missing"], -abs(c["f1_score"]), c["asset_id"]))
    return candidates


@dataclass(frozen=True)
class SlotMeta:
    """Metadata describing one candidate-pick slot aligned with actor action indices."""

    slot_idx: int
    asset_id: str | None
    asset_class: AssetClass | None
    is_crypto: bool
    is_alt_coin: bool
    is_easy_to_borrow: bool
    f1_score: float
    f1_missing: int
    is_held: bool
    market_enabled: bool
    alts_unlocked: bool
    is_bearish_crypto: bool
    active: bool
    daily_vol: float
    entry_price: float | None = None
    skip_reason: str | None = None


@dataclass(frozen=True)
class PortfolioMeta:
    """Current portfolio cash/margin snapshot used for exact allocation projection."""

    cash: float
    nav: float
    free_cash: float
    existing_long_mv: float
    existing_short_mv: float
    accrued_borrow: float
    short_margin_requirement: float
    n_open_positions: int
    held_assets: frozenset[str]
    trade_equities: bool
    trade_crypto: bool
    alts_unlocked: bool
    portfolio_missing: int


def encode_f2_observation(
    score_inputs: Mapping[str, Any] | None,
    raw_inputs: Mapping[str, Any] | None,
    *,
    max_picks: int,
    config: dict[str, Any] | None = None,
    rules_cfg: dict[str, Any] | None = None,
    assets_cfg: dict[str, Any] | None = None,
    daily_vols: Mapping[str, float] | None = None,
    easy_to_borrow_assets: Collection[str] | None = None,
    x1_threshold: float | None = None,
    alts_unlocked_override: bool | None = None,
) -> tuple[np.ndarray, list[SlotMeta], PortfolioMeta, list[dict[str, Any]]]:
    """Encode exact F2 wiring inputs into a finite float32 observation vector and constraint metadata.

    Returns ``(obs, slot_metas, portfolio_meta, overflow_picks)`` where ``overflow_picks``
    contains any candidate picks beyond ``max_picks`` (assigned 0.0 dollars).
    """
    cfg = config if config is not None else load_f2_config()
    rcfg = rules_cfg if rules_cfg is not None else load_rules_config()
    acfg = assets_cfg if assets_cfg is not None else load_assets_config()

    s_in = score_inputs or {}
    r_in = raw_inputs or {}
    sz_cfg = cfg.get("sizing", {})
    ft_cfg = cfg.get("features", {})

    fill_val = float(ft_cfg.get("missing_fill_value", 0.0))
    clip_abs = float(ft_cfg.get("score_clip_abs", 10.0))
    nav_log_scale = float(ft_cfg.get("nav_log_scale", 6.0))
    default_dvol = float(sz_cfg.get("default_daily_vol", 0.02))
    default_equity = float(sz_cfg.get("default_initial_equity", 100_000.0))
    short_margin_req = float(sz_cfg.get("short_margin_requirement", 1.0))
    max_open_pos = max(1, int(sz_cfg.get("max_open_positions", 20)))
    bearish_cr_thresh = float(sz_cfg.get("bearish_crypto_threshold", 0.0))
    decider_thresh = float(sz_cfg.get("decider_prob_threshold", 0.5))
    raw_cr_decider_thresh = sz_cfg.get(
        "crypto_decider_threshold",
        rcfg.get("decider", {}).get("crypto_prob_threshold", decider_thresh),
    )
    crypto_decider_thresh = (
        float(raw_cr_decider_thresh) if raw_cr_decider_thresh is not None else decider_thresh
    )

    min_eq_usd = float(rcfg.get("shorts", {}).get("min_account_equity_usd", sz_cfg.get("min_account_equity_usd", 2000.0)))
    min_alt_years = float(rcfg.get("filters", {}).get("min_alt_coin_history_years", 3.0))
    dir_cfg = rcfg.get("direction", {})
    eq_allowed_rule = bool(dir_cfg.get("equities_allow_long", True)) or bool(dir_cfg.get("equities_allow_short", True))
    cr_allowed_rule = bool(dir_cfg.get("crypto_allow_long", True))

    # 1. Upstream score features (21 scalar pairs across all 16 models N1..X4, F1)
    score_vals: list[float] = []
    score_miss: list[float] = []
    score_lookup: dict[tuple[str, str], tuple[float, int]] = {}
    for mid, out_name in F2_UPSTREAM_OUTPUT_PAIRS:
        val, mf = _extract_scalar_score(s_in.get(mid), out_name, fill_value=fill_val)
        score_lookup[(mid, out_name)] = (val, mf)
        score_vals.append(_clip_val(val, clip_abs) if mf == 0 else fill_val)
        score_miss.append(float(mf))

    # Market decider (N2): disable market ONLY if N2 is present (missing_flag=0) and prob < threshold.
    eq_prob, eq_prob_m = score_lookup[("N2", "trade_equities_prob")]
    cr_prob, cr_prob_m = score_lookup[("N2", "trade_crypto_prob")]
    trade_equities = eq_allowed_rule and (eq_prob_m == 1 or eq_prob >= decider_thresh)
    trade_crypto = cr_allowed_rule and (cr_prob_m == 1 or cr_prob >= crypto_decider_thresh)

    # X1 alt coin unlock
    x1_val, x1_m = score_lookup[("X1", "crypto_macro_risk")]
    if alts_unlocked_override is not None:
        alts_unlocked = bool(alts_unlocked_override)
    elif x1_m == 0 and x1_threshold is not None and math.isfinite(float(x1_threshold)):
        alts_unlocked = x1_val >= float(x1_threshold)
    else:
        alts_unlocked = False

    # 2. Raw input: sp500_change
    sp1, sp5, sp20, sp_m = _parse_sp500_change(r_in.get("sp500_change"), fill_value=fill_val)
    sp_feats = [
        _clip_val(sp1, clip_abs) if sp_m == 0 else fill_val,
        _clip_val(sp5, clip_abs) if sp_m == 0 else fill_val,
        _clip_val(sp20, clip_abs) if sp_m == 0 else fill_val,
        float(sp_m),
    ]

    # 3. Raw inputs: open_positions and cash
    long_mv, short_mv, accrued_borrow, held_set, n_open, open_m = _parse_open_positions(r_in.get("open_positions"))
    cash, nav, free_cash, cash_m = _parse_cash_and_nav(
        r_in.get("cash"),
        long_mv,
        short_mv,
        accrued_borrow,
        short_margin_requirement=short_margin_req,
        default_initial_equity=default_equity,
    )
    denom = max(nav, 1.0)
    pf_missing = 1 if (cash_m or open_m) else 0
    pf_feats = [
        _clip_val(cash / denom, clip_abs),
        _clip_val(long_mv / denom, clip_abs),
        _clip_val(short_mv / denom, clip_abs),
        _clip_val((long_mv + short_mv) / denom, clip_abs),
        _clip_val(n_open / float(max_open_pos), clip_abs),
        1.0 if nav >= min_eq_usd else 0.0,
        _clip_val(math.log10(max(nav, 1.0)) / max(nav_log_scale, 1.0), clip_abs),
        float(pf_missing),
    ]

    # 4. Candidate slots from F1
    all_cands = _parse_f1_candidates(s_in.get("F1"), default_daily_vol=default_dvol, assets_cfg=acfg)
    selected = all_cands[:max_picks]
    overflow = all_cands[max_picks:]
    etb_set = {str(a) for a in easy_to_borrow_assets} if easy_to_borrow_assets is not None else None
    skip_held = bool(rcfg.get("filters", {}).get("skip_if_already_held", True))

    slot_metas: list[SlotMeta] = []
    pick_feats: list[float] = []
    for idx in range(max_picks):
        if idx >= len(selected):
            slot_metas.append(
                SlotMeta(
                    slot_idx=idx,
                    asset_id=None,
                    asset_class=None,
                    is_crypto=False,
                    is_alt_coin=False,
                    is_easy_to_borrow=False,
                    f1_score=0.0,
                    f1_missing=1,
                    is_held=False,
                    market_enabled=False,
                    alts_unlocked=alts_unlocked,
                    is_bearish_crypto=False,
                    active=False,
                    daily_vol=default_dvol,
                    entry_price=None,
                    skip_reason="padding",
                )
            )
            pick_feats.extend([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, default_dvol, 0.0, 0.0])
            continue

        c = selected[idx]
        aid = str(c["asset_id"])
        is_crypto = bool(c["is_crypto"])
        is_alt = bool(c["is_alt_coin"])
        f1_score = float(c["f1_score"])
        f1_missing = int(c["f1_missing"])
        is_held = aid in held_set
        market_enabled = trade_crypto if is_crypto else trade_equities
        is_bearish_crypto = is_crypto and f1_missing == 0 and f1_score <= bearish_cr_thresh
        etb = bool(c["is_easy_to_borrow"]) and (etb_set is None or aid in etb_set)
        dvol = float(daily_vols.get(aid, c["daily_vol"])) if daily_vols is not None else float(c["daily_vol"])
        if not math.isfinite(dvol) or dvol <= 0.0:
            dvol = default_dvol

        alt_hist_ok = c["alt_history_years"] is None or float(c["alt_history_years"]) >= min_alt_years

        skip_reason: str | None = None
        if f1_missing != 0:
            skip_reason = "f1_missing"
        elif not market_enabled:
            skip_reason = "crypto_market_off" if is_crypto else "equity_market_off"
        elif skip_held and is_held:
            skip_reason = "already_held"
        elif is_alt and not alts_unlocked:
            skip_reason = "alts_locked_x1"
        elif is_alt and not alt_hist_ok:
            skip_reason = "alt_history_lt_3y"
        elif is_bearish_crypto:
            skip_reason = "bearish_crypto_skip"

        active = skip_reason is None
        aux_val, aux_miss = _extract_asset_aux_score(s_in, aid, is_crypto, fill_value=fill_val)
        is_short_cand = 1.0 if ((not is_crypto) and f1_missing == 0 and f1_score < 0.0) else 0.0
        rank_norm = float(idx) / float(max(max_picks - 1, 1))

        slot_metas.append(
            SlotMeta(
                slot_idx=idx,
                asset_id=aid,
                asset_class="crypto" if is_crypto else "equity",
                is_crypto=is_crypto,
                is_alt_coin=is_alt,
                is_easy_to_borrow=etb,
                f1_score=f1_score,
                f1_missing=f1_missing,
                is_held=is_held,
                market_enabled=market_enabled,
                alts_unlocked=alts_unlocked,
                is_bearish_crypto=is_bearish_crypto,
                active=active,
                daily_vol=dvol,
                entry_price=c.get("entry_price"),
                skip_reason=skip_reason,
            )
        )
        pick_feats.extend(
            [
                1.0 if active else 0.0,
                _clip_val(f1_score, clip_abs) if f1_missing == 0 else fill_val,
                float(f1_missing),
                1.0 if is_crypto else 0.0,
                is_short_cand,
                1.0 if is_held else 0.0,
                1.0 if market_enabled else 0.0,
                _clip_val(aux_val, clip_abs) if aux_miss == 0 else fill_val,
                float(aux_miss),
                _clip_val(dvol, 1.0),
                1.0 if etb else 0.0,
                rank_norm,
            ]
        )

    obs = np.asarray([*score_vals, *score_miss, *sp_feats, *pf_feats, *pick_feats], dtype=np.float32)
    obs = np.where(np.isfinite(obs), obs, np.float32(fill_val))

    pf_meta = PortfolioMeta(
        cash=cash,
        nav=nav,
        free_cash=free_cash,
        existing_long_mv=long_mv,
        existing_short_mv=short_mv,
        accrued_borrow=accrued_borrow,
        short_margin_requirement=short_margin_req,
        n_open_positions=n_open,
        held_assets=frozenset(held_set),
        trade_equities=trade_equities,
        trade_crypto=trade_crypto,
        alts_unlocked=alts_unlocked,
        portfolio_missing=pf_missing,
    )
    return obs, slot_metas, pf_meta, overflow


def project_allocations(
    raw_action: Sequence[float] | np.ndarray,
    slot_metas: Sequence[SlotMeta],
    portfolio_meta: PortfolioMeta,
    *,
    config: dict[str, Any] | None = None,
    rules_cfg: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Project raw bounded actions in [-1, 1] onto rule-compliant signed target dollars + cash summary.

    Rules enforced strictly:
      - Inactive / held / missing / market-disabled slots receive 0.0.
      - Crypto is long-only: negative actions and bearish crypto receive 0.0 (never shorted).
      - Equities can go long (+action * max_single_long_nav_frac * nav) or short
        (action * max_single_short_nav_frac * nav), subject to:
          * nav >= min_account_equity_usd ($2,000)
          * easy_to_borrow == True
          * |short_dollars| <= max_single_short_nav_frac * nav (3%)
      - Cash & margin budget consistency:
          new_long_dollars + (short_margin_requirement - 1) * new_short_dollars <= usable_free_cash
          projected_cash = cash - new_long_dollars + new_short_dollars
          Identity: projected_cash + (existing_long_mv + new_long_dollars)
                    - (existing_short_mv + new_short_dollars) - accrued_borrow == nav.
    """
    cfg = config if config is not None else load_f2_config()
    rcfg = rules_cfg if rules_cfg is not None else load_rules_config()
    sz_cfg = cfg.get("sizing", {})
    dir_cfg = rcfg.get("direction", {})
    sh_cfg = rcfg.get("shorts", {})

    eq_allow_long = bool(dir_cfg.get("equities_allow_long", True))
    eq_allow_short = bool(dir_cfg.get("equities_allow_short", True))
    cr_allow_long = bool(dir_cfg.get("crypto_allow_long", True))
    cr_allow_short = bool(dir_cfg.get("crypto_allow_short", False))

    min_eq_usd = float(sh_cfg.get("min_account_equity_usd", sz_cfg.get("min_account_equity_usd", 2000.0)))
    req_etb = bool(sh_cfg.get("require_alpaca_easy_to_borrow", True))
    max_short_frac = float(sh_cfg.get("max_single_short_nav_frac", sz_cfg.get("max_single_short_nav_frac", 0.03)))
    max_long_frac = float(sz_cfg.get("max_single_long_nav_frac", 0.20))
    cash_buf_frac = float(sz_cfg.get("cash_buffer_frac", 0.0))
    min_dollar_trade = float(sz_cfg.get("min_dollar_trade", 1.0))

    act = np.asarray(raw_action, dtype=np.float64).ravel()
    n_slots = len(slot_metas)
    if act.size != n_slots:
        raise ValueError(f"Action length {act.size} does not match slot count {n_slots}.")
    act = np.where(np.isfinite(act), np.clip(act, -1.0, 1.0), 0.0)

    nav = max(0.0, float(portfolio_meta.nav))
    max_long_usd = max_long_frac * nav
    # Tiny safety factor prevents floating-point drift past 3.000000% NAV
    max_short_usd = max_short_frac * nav * (1.0 - 1e-12)
    shorts_equity_ok = nav + 1e-9 >= min_eq_usd

    dollars = np.zeros(n_slots, dtype=np.float64)
    for i, meta in enumerate(slot_metas):
        if not meta.active or meta.asset_id is None:
            continue
        a = float(act[i])
        if a == 0.0:
            continue
        if meta.is_crypto:
            if a < 0.0 and not cr_allow_short:
                dollars[i] = 0.0
            elif a > 0.0 and cr_allow_long and not meta.is_bearish_crypto:
                dollars[i] = a * max_long_usd
        else:
            if a > 0.0 and eq_allow_long:
                dollars[i] = a * max_long_usd
            elif a < 0.0 and eq_allow_short and shorts_equity_ok:
                if req_etb and not meta.is_easy_to_borrow:
                    dollars[i] = 0.0
                else:
                    dollars[i] = max(a * max_short_usd, -max_short_usd)

    # Zero out sub-dollar dust
    dollars = np.where(np.abs(dollars) < min_dollar_trade, 0.0, dollars)

    # Enforce available free-cash & short excess margin budget
    usable_free_cash = max(0.0, float(portfolio_meta.free_cash) - cash_buf_frac * nav)
    extra_margin_rate = max(0.0, float(portfolio_meta.short_margin_requirement) - 1.0)

    long_mask = dollars > 0.0
    short_mask = dollars < 0.0
    total_long = float(np.sum(dollars[long_mask]))
    total_short = float(np.sum(-dollars[short_mask]))

    if extra_margin_rate > 0.0 and extra_margin_rate * total_short > usable_free_cash:
        req = extra_margin_rate * total_short
        scale_s = usable_free_cash / req if req > 0.0 else 0.0
        dollars[short_mask] *= scale_s
        total_short = float(np.sum(-dollars[short_mask]))

    rem_cash_for_longs = max(0.0, usable_free_cash - extra_margin_rate * total_short)
    if total_long > rem_cash_for_longs:
        scale_l = rem_cash_for_longs / total_long if total_long > 0.0 else 0.0
        dollars[long_mask] *= scale_l
        total_long = float(np.sum(dollars[long_mask]))

    # Re-apply dust guard only after scaling? Keep exact budget compliance; ensure no NaN/Inf.
    dollars = np.where(np.isfinite(dollars), dollars, 0.0)
    total_long = float(np.sum(dollars[dollars > 0.0]))
    total_short = float(np.sum(-dollars[dollars < 0.0]))
    projected_cash = float(portfolio_meta.cash) - total_long + total_short
    projected_free_cash = float(portfolio_meta.free_cash) - total_long - extra_margin_rate * total_short

    summary = {
        "nav": nav,
        "cash_before": float(portfolio_meta.cash),
        "free_cash_before": float(portfolio_meta.free_cash),
        "new_long_dollars": total_long,
        "new_short_dollars": total_short,
        "net_new_dollars": total_long - total_short,
        "gross_new_dollars": total_long + total_short,
        "projected_cash": max(0.0, projected_cash),
        "projected_free_cash": max(0.0, projected_free_cash),
    }
    return dollars, summary


def _compute_sp500_change_pit(
    series_pit: pd.DataFrame,
    *,
    benchmark_asset: str = "SPY",
) -> dict[str, float] | None:
    """Compute strictly causal 1d, 5d, 20d returns for benchmark from already PIT-filtered series."""
    if series_pit.empty:
        return None
    sub = series_pit.loc[
        (series_pit["asset_id"] == benchmark_asset) & (series_pit["field"] == "close_1d")
    ].copy()
    if sub.empty:
        return None
    sub = sub.sort_values(["event_time", "known_time"]).drop_duplicates(subset=["event_time"], keep="last")
    closes = pd.to_numeric(sub["value"], errors="coerce").dropna().to_numpy(dtype=np.float64)
    if closes.size < 2 or closes[-1] <= 0.0:
        return None

    def _lag_ret(k: int) -> float:
        if closes.size > k and closes[-1 - k] > 0.0:
            return float(closes[-1] / closes[-1 - k] - 1.0)
        return float(closes[-1] / closes[0] - 1.0)

    return {"ret_1d": _lag_ret(1), "ret_5d": _lag_ret(5), "ret_20d": _lag_ret(20)}


def _compute_daily_vols_pit(
    series_pit: pd.DataFrame,
    *,
    window: int = 20,
    default_vol: float = 0.02,
) -> dict[str, float]:
    """Compute strictly causal realized daily return volatility per asset from PIT-filtered series."""
    if series_pit.empty:
        return {}
    sub = series_pit.loc[series_pit["field"] == "close_1d", ["asset_id", "event_time", "known_time", "value"]].copy()
    if sub.empty:
        return {}
    sub = sub.sort_values(["asset_id", "event_time", "known_time"]).drop_duplicates(
        subset=["asset_id", "event_time"], keep="last"
    )
    vols: dict[str, float] = {}
    for aid, grp in sub.groupby("asset_id", sort=False):
        px = pd.to_numeric(grp["value"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if px.size >= 3 and np.all(px > 0.0):
            rets = np.diff(px) / px[:-1]
            tail = rets[-window:] if rets.size >= window else rets
            v = float(np.std(tail, ddof=1)) if tail.size >= 2 else default_vol
            vols[str(aid)] = max(v, 0.002) if math.isfinite(v) and v > 0.0 else default_vol
        else:
            vols[str(aid)] = default_vol
    return vols


def extract_f2_inputs_at_time(
    series_df: pd.DataFrame | None,
    scores_df: pd.DataFrame | None,
    run_time: pd.Timestamp | str,
    *,
    cash: float | Mapping[str, Any] | None = None,
    open_positions: Any = None,
    config: dict[str, Any] | None = None,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any], dict[str, Any]]:
    """Extract strictly PIT wiring inputs for Model F2 at ``run_time``.

    Returns ``(score_inputs, raw_inputs, aux_info)`` where:
      - ``score_inputs`` has EXACTLY the 16 keys in ``WIRING_TABLE["F2"].upstream_scores``.
      - ``raw_inputs`` has EXACTLY ``("sp500_change", "cash", "open_positions")``.
      - ``aux_info`` carries causal daily volatilities and causal X1 threshold history.
    """
    cfg = config if config is not None else load_f2_config()
    ft_cfg = cfg.get("features", {})
    sz_cfg = cfg.get("sizing", {})
    rt = _to_utc_ts(run_time)

    # Strict PIT scores join for all 16 upstream models
    joined_scores = pd.DataFrame()
    if scores_df is not None and not scores_df.empty:
        q_rt = pd.DataFrame({"run_time": pd.Series([rt], dtype="datetime64[ns, UTC]")})
        joined_scores = asof_join_scores(
            q_rt,
            scores_df,
            model_ids=list(F2_UPSTREAM_MODELS),
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
        )

    score_inputs: dict[str, pd.DataFrame] = {}
    for mid in F2_UPSTREAM_MODELS:
        if joined_scores.empty:
            score_inputs[mid] = pd.DataFrame()
        else:
            score_inputs[mid] = joined_scores.loc[joined_scores["model_id"] == mid].reset_index(drop=True)

    # Strict PIT series slice (known_time <= run_time)
    series_pit = pd.DataFrame()
    if series_df is not None and not series_df.empty:
        series_pit = filter_pit(series_df, rt, time_col="known_time", reject_future=False)

    bench = str(ft_cfg.get("benchmark_asset", "SPY"))
    vol_win = int(ft_cfg.get("vol_window", 20))
    default_vol = float(sz_cfg.get("default_daily_vol", 0.02))
    sp500_change = _compute_sp500_change_pit(series_pit, benchmark_asset=bench)
    daily_vols = _compute_daily_vols_pit(series_pit, window=vol_win, default_vol=default_vol)

    # Causal X1 history threshold (top 40% per rules.yaml)
    x1_threshold: float | None = None
    top_pct = float(sz_cfg.get("alt_unlock_top_percentile", 0.40))
    if scores_df is not None and not scores_df.empty:
        x1_hist = scores_df.loc[
            (scores_df["model_id"] == "X1")
            & (scores_df["output_name"] == "crypto_macro_risk")
            & (scores_df["missing_flag"] == 0)
            & (scores_df["run_time"] <= rt),
            "value",
        ].to_numpy(dtype=np.float64)
        finite_x1 = x1_hist[np.isfinite(x1_hist)]
        if finite_x1.size > 0:
            x1_threshold = float(np.quantile(finite_x1, 1.0 - top_pct))

    raw_inputs: dict[str, Any] = {
        "sp500_change": sp500_change,
        "cash": cash,
        "open_positions": open_positions,
    }
    aux_info: dict[str, Any] = {
        "daily_vols": daily_vols,
        "x1_threshold": x1_threshold,
    }
    return score_inputs, raw_inputs, aux_info


class DifferentialSharpeTracker:
    """Online Differential Sharpe Ratio tracker (Moody & Saffell, 2001)."""

    def __init__(self, eta: float = 0.10, eps: float = 1e-6, clip_abs: float = 10.0) -> None:
        self.eta = float(eta)
        self.eps = float(eps)
        self.clip_abs = float(clip_abs)
        self.a = 0.0
        self.b = 0.0
        self.steps = 0

    def reset(self) -> None:
        self.a = 0.0
        self.b = 0.0
        self.steps = 0

    def update(self, ret: float) -> float:
        r = float(ret) if math.isfinite(ret) else 0.0
        self.steps += 1
        delta_a = r - self.a
        delta_b = r * r - self.b
        var = self.b - self.a * self.a
        if self.steps < 3 or var <= self.eps:
            dsr = r / math.sqrt(max(var, self.eps))
        else:
            denom = math.pow(var, 1.5)
            dsr = (self.b * delta_a - 0.5 * self.a * delta_b) / max(denom, self.eps)
        self.a += self.eta * delta_a
        self.b += self.eta * delta_b
        return float(max(-self.clip_abs, min(self.clip_abs, dsr)))


@dataclass(frozen=True)
class F2StepSnapshot:
    """One decision point in an F2 RL episode (inputs frozen strictly at ``run_time``)."""

    run_time: pd.Timestamp
    entry_time: pd.Timestamp
    score_inputs: dict[str, Any]
    sp500_change: Any
    daily_vols: dict[str, float] = field(default_factory=dict)
    x1_threshold: float | None = None
    alts_unlocked_override: bool | None = None
    easy_to_borrow_assets: frozenset[str] | None = None
    explicit_entry_prices: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _EnvBar:
    asset_id: str
    timestamp: pd.Timestamp
    ny_date: date
    open: float
    high: float
    low: float
    close: float
    next_ny_date: date | None
    is_intraday: bool


def _index_env_bars(
    bars_df: pd.DataFrame,
) -> tuple[dict[tuple[str, pd.Timestamp], _EnvBar], dict[str, list[pd.Timestamp]], list[pd.Timestamp]]:
    req = ("asset_id", "timestamp", "open", "high", "low", "close")
    missing = [c for c in req if c not in bars_df.columns]
    if missing:
        raise ValueError(f"bars_df missing required columns: {missing}")
    if bars_df.empty:
        return {}, {}, []
    df = bars_df.loc[:, list(req)].copy()
    df["asset_id"] = df["asset_id"].astype(str)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    df = df.sort_values(["asset_id", "timestamp"], kind="mergesort").reset_index(drop=True)

    bar_map: dict[tuple[str, pd.Timestamp], _EnvBar] = {}
    asset_ts: dict[str, list[pd.Timestamp]] = {}
    all_ts: set[pd.Timestamp] = set()
    for asset_id, grp in df.groupby("asset_id", sort=True):
        ts_list = [pd.Timestamp(t) for t in grp["timestamp"].tolist()]
        ny_dates = [t.tz_convert("America/New_York").date() for t in ts_list]
        if len(ts_list) >= 2:
            diffs_h = [(ts_list[i] - ts_list[i - 1]).total_seconds() / 3600.0 for i in range(1, len(ts_list))]
            is_intraday = float(np.median(diffs_h)) < 20.0
        else:
            is_intraday = False
        opens = grp["open"].to_numpy()
        highs = grp["high"].to_numpy()
        lows = grp["low"].to_numpy()
        closes = grp["close"].to_numpy()
        aid = str(asset_id)
        asset_ts[aid] = ts_list
        all_ts.update(ts_list)
        n = len(ts_list)
        for i in range(n):
            bar_map[(aid, ts_list[i])] = _EnvBar(
                asset_id=aid,
                timestamp=ts_list[i],
                ny_date=ny_dates[i],
                open=float(opens[i]),
                high=float(highs[i]),
                low=float(lows[i]),
                close=float(closes[i]),
                next_ny_date=ny_dates[i + 1] if i + 1 < n else None,
                is_intraday=is_intraday,
            )
    return bar_map, asset_ts, sorted(all_ts)


@dataclass
class F2EnvConfig:
    """Environment configuration wrapping SimulatorConfig and reward weights."""

    max_picks: int = 10
    initial_equity: float = 100_000.0
    allow_fractional_shares: bool = False
    short_margin_requirement: float = 1.0
    close_open_at_end: bool = True
    reward_return_weight: float = 1.0
    reward_dsr_weight: float = 0.25
    reward_drawdown_penalty: float = 0.50
    reward_turnover_penalty: float = 0.05
    dsr_eta: float = 0.10
    dsr_eps: float = 1e-6
    dsr_clip: float = 10.0
    reward_scale: float = 100.0
    cost_config: CostModelConfig = field(default_factory=CostModelConfig)
    rules: TradingRules = field(default_factory=TradingRules.from_yaml)

    @classmethod
    def from_configs(
        cls,
        f2_cfg: dict[str, Any] | None = None,
        rules_cfg: dict[str, Any] | None = None,
    ) -> "F2EnvConfig":
        cfg = f2_cfg if f2_cfg is not None else load_f2_config()
        sz = cfg.get("sizing", {})
        rw = cfg.get("reward", {})
        if rules_cfg is not None:
            holding = rules_cfg.get("holding", {})
            direction = rules_cfg.get("direction", {})
            shorts = rules_cfg.get("shorts", {})
            filters = rules_cfg.get("filters", {})
            levels = rules_cfg.get("starting_exit_levels", {})
            rules = TradingRules(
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
        else:
            rules = TradingRules.from_yaml()
        return cls(
            max_picks=int(cfg.get("max_picks", 10)),
            initial_equity=float(sz.get("default_initial_equity", 100_000.0)),
            allow_fractional_shares=bool(sz.get("allow_fractional_shares", False)),
            short_margin_requirement=float(sz.get("short_margin_requirement", 1.0)),
            close_open_at_end=bool(sz.get("close_open_at_end", True)),
            reward_return_weight=float(rw.get("return_weight", 1.0)),
            reward_dsr_weight=float(rw.get("dsr_weight", 0.25)),
            reward_drawdown_penalty=float(rw.get("drawdown_penalty", 0.50)),
            reward_turnover_penalty=float(rw.get("turnover_penalty", 0.05)),
            dsr_eta=float(rw.get("dsr_eta", 0.10)),
            dsr_eps=float(rw.get("dsr_eps", 1e-6)),
            dsr_clip=float(rw.get("dsr_clip", 10.0)),
            reward_scale=float(rw.get("reward_scale", 100.0)),
            rules=rules,
        )

    def to_simulator_config(self) -> SimulatorConfig:
        """Build an equivalent src.backtest.simulator.SimulatorConfig for replay audits."""
        return SimulatorConfig(
            initial_equity=self.initial_equity,
            rules=self.rules,
            cost_config=self.cost_config,
            allow_fractional_shares=self.allow_fractional_shares,
            short_cap_mode="clip",
            short_margin_requirement=self.short_margin_requirement,
            close_open_at_end=self.close_open_at_end,
            check_cash_on_entry=True,
        )


class F2PortfolioEnv:
    """Chronological multi-asset portfolio sizing environment matching PortfolioSimulator exactly.

    Implements standard ``reset(seed=...) -> (obs, info)`` and
    ``step(action) -> (next_obs, reward, terminated, truncated, info)``.
    Records ``self.submitted_orders`` so any episode can be replayed through
    ``PortfolioSimulator.run(env.submitted_orders, bars_df)`` to verify cent-level equivalence.
    """

    def __init__(
        self,
        snapshots: Sequence[F2StepSnapshot],
        bars_df: pd.DataFrame,
        *,
        env_config: F2EnvConfig | None = None,
        f2_config: dict[str, Any] | None = None,
        rules_cfg: dict[str, Any] | None = None,
        assets_cfg: dict[str, Any] | None = None,
    ) -> None:
        if not snapshots:
            raise ValueError("F2PortfolioEnv requires at least one F2StepSnapshot.")
        self.f2_config = f2_config if f2_config is not None else load_f2_config()
        self.rules_cfg = rules_cfg if rules_cfg is not None else load_rules_config()
        self.assets_cfg = assets_cfg if assets_cfg is not None else load_assets_config()
        self.env_config = env_config if env_config is not None else F2EnvConfig.from_configs(
            self.f2_config, self.rules_cfg
        )
        self.cost_model = CostModel(self.env_config.cost_config)
        self.rules = self.env_config.rules
        self.max_picks = int(self.env_config.max_picks)
        self.obs_dim = compute_obs_dim(self.max_picks)
        self.act_dim = self.max_picks

        self.snapshots = sorted(snapshots, key=lambda s: ensure_utc_timestamp(s.entry_time))
        self.bars_df = bars_df
        self._bar_map, self._asset_timestamps, self._bar_timeline = _index_env_bars(bars_df)

        self._dsr = DifferentialSharpeTracker(
            eta=self.env_config.dsr_eta,
            eps=self.env_config.dsr_eps,
            clip_abs=self.env_config.dsr_clip,
        )

        # Mutable episode state
        self.step_idx: int = 0
        self.cash: float = float(self.env_config.initial_equity)
        self.equity: float = float(self.env_config.initial_equity)
        self.peak_equity: float = float(self.env_config.initial_equity)
        self.drawdown: float = 0.0
        self.open_positions: dict[str, OpenPosition] = {}
        self.last_close: dict[str, float] = {}
        self.last_bar_ts: dict[str, pd.Timestamp] = {}
        self.trades: list[ClosedTrade] = []
        self.rejected_orders: list[RejectedOrder] = []
        self.submitted_orders: list[TradeOrder] = []
        self.events: list[dict[str, Any]] = []
        self.equity_rows: list[dict[str, Any]] = []
        self._bar_cursor: int = 0
        self._order_seq: int = 0
        self._cur_slot_metas: list[SlotMeta] = []
        self._cur_pf_meta: PortfolioMeta | None = None
        self._done: bool = False

    def _equity_state(
        self,
        as_of: pd.Timestamp,
        open_overrides: dict[str, float] | None = None,
    ) -> tuple[float, float, float, float, float]:
        long_mv = 0.0
        short_mv = 0.0
        accrued_borrow = 0.0
        for aid, pos in self.open_positions.items():
            if open_overrides is not None and aid in open_overrides:
                mark = open_overrides[aid]
            else:
                mark = self.last_close.get(aid, pos.entry_ref_price)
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
        eq = self.cash + long_mv - short_mv - accrued_borrow
        free_cash = self.cash - self.env_config.short_margin_requirement * short_mv - accrued_borrow
        return eq, long_mv, short_mv, accrued_borrow, free_cash

    def _close_position(
        self,
        pos: OpenPosition,
        *,
        exit_time: pd.Timestamp,
        exit_ref_price: float,
        exit_reason: ExitReason,
        exit_detail: str,
        is_gap_fill: bool,
    ) -> float:
        # Always cancel leftover bracket orders first (matching PortfolioSimulator)
        if exit_reason in ("day14_exit", "end_of_data"):
            cancelled = [f"{pos.order_id}:tp", f"{pos.order_id}:sl"]
        elif exit_reason == "take_profit":
            cancelled = [f"{pos.order_id}:sl"]
        else:
            cancelled = [f"{pos.order_id}:tp"]
        self.events.append(
            {
                "timestamp": exit_time,
                "event": "CANCEL_LEFTOVER_EXITS",
                "order_id": pos.order_id,
                "asset_id": pos.asset_id,
                "cancelled_orders": cancelled,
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
        hold_days = max(0.0, (exit_time - pos.entry_time).total_seconds() / 86_400.0)
        ret_not = (net_pnl / pos.entry_ref_notional) if pos.entry_ref_notional > 0.0 else 0.0

        self.trades.append(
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
                cancelled_leftover_exits=len(cancelled),
                hold_calendar_days=hold_days,
                borrow_days=borrow_days,
                gross_pnl=gross_pnl,
                spread_cost=spread_cost,
                slippage_cost=slippage_cost,
                commission_cost=commission_cost,
                borrow_cost=borrow_cost,
                total_cost=total_cost,
                net_pnl=net_pnl,
                return_on_notional=ret_not,
                metadata=dict(pos.metadata),
            )
        )
        return cash_delta

    def _process_gap_exits(self, ts: pd.Timestamp) -> float:
        traded_notional = 0.0
        for aid in sorted(list(self.open_positions.keys())):
            pos = self.open_positions[aid]
            bar = self._bar_map.get((aid, ts))
            if bar is None or pos.entry_time >= ts:
                continue
            hit: tuple[float, ExitReason, str, bool] | None = None
            if pos.asset_class == "equity" and pos.day14_exit_ny_date is not None and bar.ny_date > pos.day14_exit_ny_date:
                hit = (bar.open, "day14_exit", "day14_missed_session_next_open", True)
            elif pos.asset_class == "crypto" and bar.timestamp.date() > pos.day14_exit_time.date():
                hit = (bar.open, "day14_exit", "day14_missed_bar_next_open", True)
            elif pos.direction == "long":
                if bar.open <= pos.stop_loss:
                    hit = (bar.open, "stop_loss", "gap_down_through_sl", True)
                elif bar.open >= pos.take_profit:
                    hit = (bar.open, "take_profit", "gap_up_through_tp", True)
            else:
                if bar.open >= pos.stop_loss:
                    hit = (bar.open, "stop_loss", "gap_up_through_sl", True)
                elif bar.open <= pos.take_profit:
                    hit = (bar.open, "take_profit", "gap_down_through_tp", True)
            if hit is not None:
                exit_ref, exit_reason, exit_detail, is_gap = hit
                traded_notional += pos.quantity * exit_ref
                self.cash += self._close_position(
                    pos,
                    exit_time=ts,
                    exit_ref_price=exit_ref,
                    exit_reason=exit_reason,
                    exit_detail=exit_detail,
                    is_gap_fill=is_gap,
                )
                del self.open_positions[aid]
        return traded_notional

    def _process_intrabar_or_day14_exits(self, ts: pd.Timestamp, skip_explicit: set[str] | None = None) -> float:
        traded_notional = 0.0
        for aid in sorted(list(self.open_positions.keys())):
            if skip_explicit is not None and aid in skip_explicit:
                continue
            pos = self.open_positions[aid]
            bar = self._bar_map.get((aid, ts))
            if bar is None:
                continue
            if pos.direction == "long":
                hit_sl = bar.low <= pos.stop_loss
                hit_tp = bar.high >= pos.take_profit
            else:
                hit_sl = bar.high >= pos.stop_loss
                hit_tp = bar.low <= pos.take_profit

            hit: tuple[float, ExitReason, str, bool] | None = None
            if hit_sl and hit_tp:
                hit = (pos.stop_loss, "stop_loss", "ambiguous_bar_sl_first", False)
            elif hit_sl:
                hit = (pos.stop_loss, "stop_loss", "intrabar_sl", False)
            elif hit_tp:
                hit = (pos.take_profit, "take_profit", "intrabar_tp", False)
            elif pos.asset_class == "equity" and pos.day14_exit_ny_date is not None:
                reached = (
                    bar.timestamp >= pos.day14_exit_time
                    or ((not bar.is_intraday) and (bar.ny_date == pos.day14_exit_ny_date))
                    or (
                        bar.ny_date == pos.day14_exit_ny_date
                        and bar.next_ny_date is not None
                        and bar.next_ny_date > pos.day14_exit_ny_date
                    )
                    or (bar.ny_date > pos.day14_exit_ny_date)
                )
                if reached:
                    hit = (bar.close, "day14_exit", "day14_xnys_close", False)
            elif bar.timestamp >= pos.day14_exit_time:
                hit = (bar.close, "day14_exit", "day14_calendar_close", False)

            if hit is not None:
                exit_ref, exit_reason, exit_detail, is_gap = hit
                traded_notional += pos.quantity * exit_ref
                self.cash += self._close_position(
                    pos,
                    exit_time=ts,
                    exit_ref_price=exit_ref,
                    exit_reason=exit_reason,
                    exit_detail=exit_detail,
                    is_gap_fill=is_gap,
                )
                del self.open_positions[aid]
        return traded_notional

    def _update_marks_and_record(self, ts: pd.Timestamp) -> None:
        for aid in self._asset_timestamps:
            bar = self._bar_map.get((aid, ts))
            if bar is not None:
                self.last_close[aid] = bar.close
                self.last_bar_ts[aid] = ts
        eq, long_mv, short_mv, bor, _ = self._equity_state(ts)
        self.equity = eq
        self.peak_equity = max(self.peak_equity, eq)
        self.drawdown = ((self.peak_equity - eq) / self.peak_equity) if self.peak_equity > 0.0 else 0.0
        self.equity_rows.append(
            {
                "timestamp": ts,
                "cash": self.cash,
                "long_market_value": long_mv,
                "short_market_value": short_mv,
                "accrued_borrow": bor,
                "equity": eq,
                "n_open_positions": len(self.open_positions),
                "drawdown": self.drawdown,
            }
        )

    def _advance_bars_until(self, end_ts_exclusive: pd.Timestamp | None) -> float:
        traded = 0.0
        n_bars = len(self._bar_timeline)
        while self._bar_cursor < n_bars:
            ts = self._bar_timeline[self._bar_cursor]
            if end_ts_exclusive is not None and ts >= end_ts_exclusive:
                break
            traded += self._process_gap_exits(ts)
            traded += self._process_intrabar_or_day14_exits(ts)
            self._update_marks_and_record(ts)
            self._bar_cursor += 1
        return traded

    def _build_obs_at_current(self) -> np.ndarray:
        snap = self.snapshots[self.step_idx]
        ts = ensure_utc_timestamp(snap.entry_time)
        open_overrides: dict[str, float] = {}
        for aid in self.open_positions:
            bar = self._bar_map.get((aid, ts))
            if bar is not None:
                open_overrides[aid] = bar.open
        eq, _, _, bor, _ = self._equity_state(ts, open_overrides=open_overrides)
        pos_list = [
            {
                "asset_id": aid,
                "direction": pos.direction,
                "market_value": pos.quantity * open_overrides.get(aid, self.last_close.get(aid, pos.entry_ref_price)),
                "accrued_borrow": (
                    self.cost_model.borrow_cost(
                        entry_ref_notional=pos.entry_ref_notional,
                        entry_time=pos.entry_time,
                        exit_time=ts,
                        asset_class=pos.asset_class,
                        borrow_apr_override=pos.borrow_apr,
                    )
                    if pos.direction == "short"
                    else 0.0
                ),
            }
            for aid, pos in self.open_positions.items()
        ]
        raw_inputs = {
            "sp500_change": snap.sp500_change,
            "cash": {"cash": self.cash, "nav": eq},
            "open_positions": pos_list,
        }
        obs, slot_metas, pf_meta, _ = encode_f2_observation(
            snap.score_inputs,
            raw_inputs,
            max_picks=self.max_picks,
            config=self.f2_config,
            rules_cfg=self.rules_cfg,
            assets_cfg=self.assets_cfg,
            daily_vols=snap.daily_vols,
            easy_to_borrow_assets=snap.easy_to_borrow_assets,
            x1_threshold=snap.x1_threshold,
            alts_unlocked_override=snap.alts_unlocked_override,
        )
        self._cur_slot_metas = slot_metas
        self._cur_pf_meta = pf_meta
        return obs

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        _ = seed
        self.step_idx = 0
        self.cash = float(self.env_config.initial_equity)
        self.equity = float(self.env_config.initial_equity)
        self.peak_equity = float(self.env_config.initial_equity)
        self.drawdown = 0.0
        self.open_positions = {}
        self.last_close = {}
        self.last_bar_ts = {}
        self.trades = []
        self.rejected_orders = []
        self.submitted_orders = []
        self.events = []
        self.equity_rows = []
        self._bar_cursor = 0
        self._order_seq = 0
        self._done = False
        self._dsr.reset()

        first_ts = ensure_utc_timestamp(self.snapshots[0].entry_time)
        # Advance pre-episode bars cleanly (updating marks only, zero positions open)
        self._advance_bars_until(first_ts)
        # Process any gap exits at first_ts (none yet) and prepare observation
        if self._bar_cursor < len(self._bar_timeline) and self._bar_timeline[self._bar_cursor] == first_ts:
            self._process_gap_exits(first_ts)
        obs = self._build_obs_at_current()
        info = {
            "run_time": self.snapshots[0].run_time,
            "entry_time": first_ts,
            "equity": self.equity,
            "cash": self.cash,
            "n_open_positions": len(self.open_positions),
        }
        return obs, info

    def _open_order_at_ts(
        self,
        meta: SlotMeta,
        target_dollars: float,
        ts: pd.Timestamp,
        explicit_entry_price: float | None,
    ) -> float:
        """Open one projected position at ``ts`` matching PortfolioSimulator gates verbatim."""
        if meta.asset_id is None or meta.asset_class is None or target_dollars == 0.0:
            return 0.0
        aid = meta.asset_id
        direction: Direction = "long" if target_dollars > 0.0 else "short"
        notional = abs(target_dollars)

        self._order_seq += 1
        oid = f"f2_{self.step_idx:04d}_{self._order_seq:03d}"

        bar = self._bar_map.get((aid, ts))
        entry_is_explicit = explicit_entry_price is not None
        if entry_is_explicit:
            entry_ref = float(explicit_entry_price)
        elif bar is not None:
            entry_ref = bar.open
        else:
            self.rejected_orders.append(
                RejectedOrder(oid, aid, meta.asset_class, direction, ts, "no_entry_bar", f"No bar at {ts}")
            )
            return 0.0
        if not math.isfinite(entry_ref) or entry_ref <= 0.0:
            return 0.0

        # Starting exit levels: 2.8x TP / 1.4x SL daily vol (until O4 is trained)
        try:
            tp, sl = compute_starting_exit_levels(entry_ref, meta.daily_vol, direction, rules=self.rules)
        except ValueError:
            self.rejected_orders.append(
                RejectedOrder(oid, aid, meta.asset_class, direction, ts, "invalid_exit_levels", f"vol={meta.daily_vol}")
            )
            return 0.0

        # Mirror exact TradeOrder so submitted_orders replays identically in PortfolioSimulator
        order_notional = notional
        if direction == "short":
            open_ov = {a: self._bar_map[(a, ts)].open for a in self.open_positions if (a, ts) in self._bar_map}
            eq_now, _, _, _, free_cash_now = self._equity_state(ts, open_overrides=open_ov)
            if eq_now + 1e-9 < self.rules.min_account_equity_usd:
                self.rejected_orders.append(
                    RejectedOrder(oid, aid, meta.asset_class, direction, ts, "insufficient_equity_for_short", f"eq={eq_now:.2f}")
                )
                return 0.0
            if self.rules.require_alpaca_easy_to_borrow and not meta.is_easy_to_borrow:
                self.rejected_orders.append(
                    RejectedOrder(oid, aid, meta.asset_class, direction, ts, "not_easy_to_borrow", aid)
                )
                return 0.0
            max_short_usd = self.rules.max_single_short_nav_frac * max(eq_now, 0.0)
            order_notional = min(order_notional, max_short_usd)
        else:
            open_ov = {a: self._bar_map[(a, ts)].open for a in self.open_positions if (a, ts) in self._bar_map}
            _, _, _, _, free_cash_now = self._equity_state(ts, open_overrides=open_ov)

        if self.rules.skip_if_already_held and aid in self.open_positions:
            self.rejected_orders.append(
                RejectedOrder(oid, aid, meta.asset_class, direction, ts, "already_held", aid)
            )
            return 0.0

        raw_qty = order_notional / entry_ref
        if meta.asset_class == "equity" and not self.env_config.allow_fractional_shares:
            qty = float(math.floor(raw_qty))
        else:
            qty = raw_qty
        if not math.isfinite(qty) or qty <= 0.0:
            self.rejected_orders.append(
                RejectedOrder(oid, aid, meta.asset_class, direction, ts, "zero_quantity", f"qty={qty}")
            )
            return 0.0

        entry_side = "buy" if direction == "long" else "sell"
        fill = self.cost_model.execute_leg(
            side=entry_side,
            ref_price=entry_ref,
            quantity=qty,
            asset_class=meta.asset_class,
        )
        if direction == "long":
            req_cash = fill.fill_notional + fill.commission_cost
        else:
            extra_margin = max(0.0, self.env_config.short_margin_requirement - 1.0) * (qty * entry_ref)
            drag = (qty * entry_ref - fill.fill_notional) + fill.commission_cost
            req_cash = extra_margin + drag
        if free_cash_now + 1e-9 < req_cash:
            self.rejected_orders.append(
                RejectedOrder(oid, aid, meta.asset_class, direction, ts, "insufficient_cash", f"req={req_cash:.2f}")
            )
            return 0.0

        day14_ts, day14_ny = compute_day14_exit_time(ts, meta.asset_class, max_calendar_days=self.rules.max_calendar_days)
        if direction == "long":
            self.cash -= fill.fill_notional + fill.commission_cost
        else:
            self.cash += fill.fill_notional - fill.commission_cost

        pos = OpenPosition(
            order_id=oid,
            asset_id=aid,
            asset_class=meta.asset_class,
            direction=direction,
            entry_time=ts,
            entry_ref_price=entry_ref,
            entry_fill_price=fill.fill_price,
            quantity=qty,
            take_profit=tp,
            stop_loss=sl,
            day14_exit_time=day14_ts,
            day14_exit_ny_date=day14_ny,
            entry_spread_cost=fill.spread_cost,
            entry_slippage_cost=fill.slippage_cost,
            entry_commission_cost=fill.commission_cost,
            entry_is_explicit_price=entry_is_explicit,
            check_entry_bar=False,
        )
        self.open_positions[aid] = pos
        if aid not in self.last_close:
            self.last_close[aid] = entry_ref
            self.last_bar_ts[aid] = ts

        self.submitted_orders.append(
            TradeOrder(
                order_id=oid,
                asset_id=aid,
                asset_class=meta.asset_class,
                direction=direction,
                entry_time=ts,
                take_profit=tp,
                stop_loss=sl,
                notional_usd=order_notional,
                entry_price=explicit_entry_price,
                is_easy_to_borrow=meta.is_easy_to_borrow,
                is_alt_coin=meta.is_alt_coin,
                alt_coins_unlocked=meta.alts_unlocked,
                market_enabled=meta.market_enabled,
            )
        )
        return qty * entry_ref

    def step(
        self,
        action: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._done or self._cur_pf_meta is None:
            raise RuntimeError("F2PortfolioEnv.step() called after episode finished; call reset() first.")

        snap = self.snapshots[self.step_idx]
        ts = ensure_utc_timestamp(snap.entry_time)
        eq_before = self.equity
        dd_before = self.drawdown

        dollars, alloc_summary = project_allocations(
            action,
            self._cur_slot_metas,
            self._cur_pf_meta,
            config=self.f2_config,
            rules_cfg=self.rules_cfg,
        )

        traded_notional = 0.0
        skip_explicit: set[str] = set()
        for meta, target_usd in zip(self._cur_slot_metas, dollars.tolist()):
            if target_usd == 0.0 or meta.asset_id is None:
                continue
            exp_px = snap.explicit_entry_prices.get(meta.asset_id, meta.entry_price)
            opened = self._open_order_at_ts(meta, target_usd, ts, exp_px)
            traded_notional += opened
            if opened > 0.0 and exp_px is not None:
                skip_explicit.add(meta.asset_id)

        # Finish intrabar/day14 exits and mark update at current entry bar ts
        has_bar_at_ts = (
            self._bar_cursor < len(self._bar_timeline) and self._bar_timeline[self._bar_cursor] == ts
        )
        if has_bar_at_ts:
            traded_notional += self._process_intrabar_or_day14_exits(ts, skip_explicit=skip_explicit)
            self._update_marks_and_record(ts)
            self._bar_cursor += 1
        elif snap.explicit_entry_prices:
            self._update_marks_and_record(ts)

        is_last = (self.step_idx + 1) >= len(self.snapshots)
        if is_last:
            traded_notional += self._advance_bars_until(None)
            if self.env_config.close_open_at_end and self.open_positions:
                for aid in sorted(list(self.open_positions.keys())):
                    pos = self.open_positions[aid]
                    mark = self.last_close.get(aid, pos.entry_ref_price)
                    exit_ts = self.last_bar_ts.get(aid, pos.entry_time)
                    traded_notional += pos.quantity * mark
                    self.cash += self._close_position(
                        pos,
                        exit_time=exit_ts,
                        exit_ref_price=mark,
                        exit_reason="end_of_data",
                        exit_detail="closed_at_simulation_end",
                        is_gap_fill=False,
                    )
                self.open_positions.clear()
                if self.equity_rows:
                    final_ts = self.equity_rows[-1]["timestamp"]
                    eq_end, long_mv, short_mv, bor, _ = self._equity_state(final_ts)
                    self.equity = eq_end
                    self.peak_equity = max(self.peak_equity, eq_end)
                    self.drawdown = (
                        (self.peak_equity - eq_end) / self.peak_equity if self.peak_equity > 0.0 else 0.0
                    )
                    self.equity_rows[-1].update(
                        {
                            "cash": self.cash,
                            "long_market_value": long_mv,
                            "short_market_value": short_mv,
                            "accrued_borrow": bor,
                            "equity": eq_end,
                            "n_open_positions": 0,
                            "drawdown": self.drawdown,
                        }
                    )
            terminated = True
            self._done = True
            next_obs = np.zeros(self.obs_dim, dtype=np.float32)
        else:
            next_ts = ensure_utc_timestamp(self.snapshots[self.step_idx + 1].entry_time)
            traded_notional += self._advance_bars_until(next_ts)
            if self._bar_cursor < len(self._bar_timeline) and self._bar_timeline[self._bar_cursor] == next_ts:
                traded_notional += self._process_gap_exits(next_ts)
            self.step_idx += 1
            terminated = False
            next_obs = self._build_obs_at_current()

        eq_after = self.equity
        dd_after = self.drawdown
        step_ret = (eq_after - eq_before) / max(eq_before, 1.0)
        dd_delta = max(0.0, dd_after - dd_before)
        turnover_frac = traded_notional / max(eq_before, 1.0)
        dsr = self._dsr.update(step_ret)
        ec = self.env_config
        reward = ec.reward_scale * (
            ec.reward_return_weight * step_ret
            + ec.reward_dsr_weight * dsr
            - ec.reward_drawdown_penalty * dd_delta
            - ec.reward_turnover_penalty * turnover_frac
        )
        if not math.isfinite(reward):
            reward = 0.0

        info = {
            "run_time": snap.run_time,
            "entry_time": ts,
            "equity_before": eq_before,
            "equity_after": eq_after,
            "step_return": step_ret,
            "dsr": dsr,
            "drawdown": dd_after,
            "turnover_frac": turnover_frac,
            "traded_notional": traded_notional,
            "alloc_summary": alloc_summary,
            "n_open_positions": len(self.open_positions),
            "n_trades": len(self.trades),
            "n_rejected": len(self.rejected_orders),
        }
        return next_obs, float(reward), terminated, False, info


def build_episodes_from_tables(
    series_df: pd.DataFrame,
    scores_df: pd.DataFrame | None,
    *,
    run_times: Sequence[pd.Timestamp | str] | None = None,
    candidate_assets: Sequence[str] | None = None,
    config: dict[str, Any] | None = None,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
    max_steps: int = 32,
    seed: int = 42,
    synthesize_f1_if_single_asset: bool = False,
) -> tuple[list[F2StepSnapshot], pd.DataFrame]:
    """Construct chronological ``(snapshots, bars_df)`` from contract Parquet tables.

    Strictly joins features and upstream scores at ``known_time <= run_time``, and sets
    ``entry_time`` to the next available bar timestamp strictly AFTER ``run_time`` so
    daily-bar simulations never trade at the same bar close they observed.
    """
    cfg = config if config is not None else load_f2_config()
    acfg = load_assets_config()
    core_set, alt_set = _resolve_crypto_sets(acfg)

    bars_df = bars_from_series_df(series_df, field_suffix="1d", assets=candidate_assets)
    if bars_df.empty:
        raise ValueError("series_df produced empty daily OHLC bars.")

    all_bar_ts = sorted(pd.DatetimeIndex(bars_df["timestamp"].unique()).tz_convert("UTC"))
    if run_times is None:
        if len(all_bar_ts) < 25:
            raise ValueError("Not enough bar dates to build F2 episodes.")
        # Keep at least 1 forward bar for execution after last decision timestamp
        chosen_rts = list(all_bar_ts[20:-1:2])
    else:
        chosen_rts = [_to_utc_ts(t) for t in run_times]
    chosen_rts = chosen_rts[:max_steps]

    available_assets = sorted(bars_df["asset_id"].astype(str).unique())
    if candidate_assets is not None:
        cand_list = [a for a in candidate_assets if a in available_assets]
    else:
        # Prefer equities + core crypto excluding commodities
        comm_set = {str(v) for v in acfg.get("commodities", {}).values()}
        cand_list = [a for a in available_assets if a not in comm_set]
    cand_list = cand_list[: max(int(cfg.get("max_picks", 10)), 1)]

    rng = np.random.default_rng(seed)
    snapshots: list[F2StepSnapshot] = []
    for rt in chosen_rts:
        next_bars = [t for t in all_bar_ts if t > rt]
        if not next_bars:
            continue
        entry_ts = next_bars[0]
        score_in, raw_in, aux_info = extract_f2_inputs_at_time(
            series_df,
            scores_df,
            rt,
            cash=None,
            open_positions=None,
            config=cfg,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
        )

        # In tests/fake_data, scores.parquet stores only one SPY row per model (F1 included).
        # For fake-data smoke tests ONLY, optionally expand F1 across candidate assets using causal signals.
        f1_df = score_in.get("F1")
        if synthesize_f1_if_single_asset and (f1_df is None or len(f1_df) <= 1):
            tt_val = f1_df["trained_through"].iloc[0] if (f1_df is not None and not f1_df.empty) else (rt - pd.Timedelta(days=20))
            rows = []
            for aid in cand_list:
                is_cr = _is_crypto_symbol(aid, core_set, alt_set)
                score_val = float(rng.normal(0.05 if is_cr else 0.0, 0.8))
                rows.append(
                    {
                        "run_time": rt,
                        "model_id": "F1",
                        "output_name": "rank_score",
                        "asset_id": aid,
                        "value": score_val,
                        "missing_flag": np.int8(0),
                        "fold_id": "wf_fake_1",
                        "trained_through": tt_val,
                    }
                )
            score_in["F1"] = pd.DataFrame(rows)

        snapshots.append(
            F2StepSnapshot(
                run_time=rt,
                entry_time=entry_ts,
                score_inputs=score_in,
                sp500_change=raw_in["sp500_change"],
                daily_vols=aux_info["daily_vols"],
                x1_threshold=aux_info["x1_threshold"],
                alts_unlocked_override=True if synthesize_f1_if_single_asset else None,
            )
        )

    if not snapshots:
        raise ValueError("No valid F2StepSnapshots could be built (ensure future execution bars exist).")
    return snapshots, bars_df
