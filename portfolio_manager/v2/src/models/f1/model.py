"""Model F1: Asset decision — LightGBM ranker (lambdarank / rank_xendcg) + select_picks trading rules.

License note:
  - LightGBM is MIT License (Copyright Microsoft Corporation).
  - Pure CPU deterministic inference and native text booster serialization (zero pickle).
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from contracts.model_base import BaseV2Model
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps
from contracts.validators import _to_utc_ts, validate_scores
from src.lock import enforce_cpu_when_locked
from src.models.f1.dataset import (
    F1_FEATURE_NAMES,
    _is_crypto_symbol,
    _resolve_crypto_sets,
    assemble_feature_matrix,
    compute_ranking_metrics,
    is_alt_coins_unlocked,
    load_assets_config,
    load_f1_config,
    load_rules_config,
    returns_to_relevance_grades,
)


def calibrate_rank_scores(
    asset_ids: Sequence[str],
    raw_scores: np.ndarray,
    missing_flags: np.ndarray | Sequence[int] | None = None,
    *,
    assets_cfg: Mapping[str, Any] | None = None,
    calibration_cfg: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Calibrate shift-invariant LambdaRank scores per cross-section while preserving exact ranks.

    Modes:
      - ``none``: return finite raw scores unchanged.
      - ``global_zscore``: center and scale all valid assets together.
      - ``per_asset_class_zscore``: center and scale equities and crypto independently so neither
        asset class's score distribution crowds out the other when both markets are enabled.
    """
    scores = np.asarray(raw_scores, dtype=np.float64).copy()
    n = scores.shape[0]
    if n == 0:
        return scores
    cfg = dict(calibration_cfg or {})
    mode = str(cfg.get("mode", "none")).strip().lower()
    if mode in ("", "none", "off", "false"):
        return np.where(np.isfinite(scores), scores, 0.0)

    robust = bool(cfg.get("robust", True))
    clip_abs = float(cfg.get("clip_abs", 5.0))
    eps = max(float(cfg.get("eps", 1e-6)), 1e-12)

    if missing_flags is None:
        valid = np.isfinite(scores)
    else:
        mf = np.asarray(missing_flags, dtype=np.int8)
        valid = (mf == 0) & np.isfinite(scores)

    def _standardize_group(idx: np.ndarray) -> None:
        if idx.size < 2:
            return
        vals = scores[idx]
        if robust:
            center = float(np.median(vals))
            mad = float(np.median(np.abs(vals - center)))
            scale = 1.4826 * mad
            if not np.isfinite(scale) or scale <= eps:
                scale = float(np.std(vals))
        else:
            center = float(np.mean(vals))
            scale = float(np.std(vals))
        if not np.isfinite(scale) or scale <= eps:
            z = np.zeros_like(vals)
        else:
            z = (vals - center) / scale
        if np.isfinite(clip_abs) and clip_abs > 0.0:
            z = np.clip(z, -clip_abs, clip_abs)
        scores[idx] = z

    if mode == "global_zscore":
        _standardize_group(np.flatnonzero(valid))
    elif mode == "per_asset_class_zscore":
        acfg = dict(assets_cfg) if assets_cfg is not None else load_assets_config()
        core_set, alt_set = _resolve_crypto_sets(acfg)
        is_cr = np.array([_is_crypto_symbol(str(a), core_set, alt_set) for a in asset_ids], dtype=bool)
        _standardize_group(np.flatnonzero(valid & (~is_cr)))
        _standardize_group(np.flatnonzero(valid & is_cr))
    else:
        raise ValueError(f"Unsupported F1 calibration mode: {mode!r}")

    return np.where(np.isfinite(scores), scores, 0.0)


@dataclass
class PicksResult:
    """Structured output of ``select_picks`` enforcing all trading rules."""

    longs: pd.DataFrame
    shorts: pd.DataFrame
    skipped: pd.DataFrame
    alts_unlocked: bool
    trade_equities: bool
    trade_crypto: bool
    shorts_allowed: bool


def _resolve_ranker_params(cfg: dict[str, Any], *, n_levels: int) -> dict[str, Any]:
    rcfg = dict(cfg.get("ranker", {}))
    lcfg = cfg.get("labels", {})
    objective = str(rcfg.get("objective", "lambdarank"))

    # Always run LightGBM on CPU deterministically (PLAN.md Stage 4: Processor = F1)
    device_type = str(rcfg.get("device_type", rcfg.get("device", "cpu"))).lower()
    if device_type != "cpu":
        enforce_cpu_when_locked(device_type)

    params: dict[str, Any] = {
        "objective": objective,
        "boosting_type": str(rcfg.get("boosting_type", "gbdt")),
        "n_estimators": int(rcfg.get("n_estimators", 300)),
        "learning_rate": float(rcfg.get("learning_rate", 0.03)),
        "num_leaves": int(rcfg.get("num_leaves", 31)),
        "max_depth": int(rcfg.get("max_depth", 6)),
        "min_child_samples": int(rcfg.get("min_child_samples", 20)),
        "subsample": float(rcfg.get("subsample", 0.8)),
        "subsample_freq": int(rcfg.get("subsample_freq", 1)),
        "colsample_bytree": float(rcfg.get("colsample_bytree", 0.8)),
        "reg_alpha": float(rcfg.get("reg_alpha", 0.1)),
        "reg_lambda": float(rcfg.get("reg_lambda", 1.0)),
        "n_jobs": int(rcfg.get("n_jobs", 1)),
        "random_state": int(rcfg.get("random_state", 42)),
        "device_type": device_type,
        "deterministic": bool(rcfg.get("deterministic", True)),
        "force_col_wise": bool(rcfg.get("force_col_wise", True)),
        "verbosity": int(rcfg.get("verbosity", -1)),
    }
    if objective == "lambdarank":
        params["lambdarank_truncation_level"] = int(rcfg.get("lambdarank_truncation_level", 20))
        label_gain = lcfg.get("label_gain")
        if label_gain is not None and len(label_gain) >= n_levels:
            params["label_gain"] = [float(g) for g in label_gain[:n_levels]]
        else:
            params["label_gain"] = [float((1 << i) - 1) for i in range(n_levels)]
    return params


class F1AssetDecisionModel(BaseV2Model):
    """Model F1 (Asset decision): LightGBM cross-sectional ranker over equities and crypto."""

    model_id = "F1"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config if config is not None else load_f1_config())
        self.booster: lgb.Booster | None = None
        self.ranker_params: dict[str, Any] = {}
        self.feature_names: list[str] = list(F1_FEATURE_NAMES)
        self.trained_through: pd.Timestamp | None = None
        self.x1_unlock_threshold: float | None = None
        self._assets_cfg: dict[str, Any] = load_assets_config()

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        resolved_device = enforce_cpu_when_locked(device)
        if resolved_device != "cpu":
            raise ValueError(f"F1 LightGBM ranker is CPU-only per PLAN.md Stage 4; got device='{device}'.")

        x = np.asarray(dataset["X"], dtype=np.float64)
        y_cont = np.asarray(dataset["y"], dtype=np.float64)
        groups = np.asarray(dataset["groups"], dtype=np.int32)

        if x.ndim != 2 or y_cont.ndim != 1 or x.shape[0] != y_cont.shape[0]:
            raise ValueError("Invalid F1 dataset shapes; expected X:(N,F), y:(N,), groups:(G,).")
        if groups.ndim != 1 or int(np.sum(groups)) != x.shape[0]:
            raise ValueError("Invalid F1 groups array; sum(groups) must equal len(y).")
        if len(groups) < 1 or x.shape[0] < 2:
            raise ValueError("F1 requires at least 1 cross-sectional group with >= 2 assets.")

        lcfg = self.config.get("labels", {})
        n_levels = int(lcfg.get("n_relevance_levels", 5))
        if "y_rel" in dataset and dataset["y_rel"] is not None:
            y_rel = np.asarray(dataset["y_rel"], dtype=np.int32)
        else:
            y_rel = returns_to_relevance_grades(y_cont, groups, n_levels=n_levels)

        self.feature_names = list(dataset.get("feature_names", F1_FEATURE_NAMES))
        if x.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Feature count mismatch: X has {x.shape[1]} columns, expected {len(self.feature_names)}."
            )

        if dataset.get("trained_through") is not None:
            self.trained_through = _to_utc_ts(dataset["trained_through"])
        if dataset.get("x1_unlock_threshold") is not None:
            self.x1_unlock_threshold = float(dataset["x1_unlock_threshold"])

        params = _resolve_ranker_params(self.config, n_levels=n_levels)
        params["device_type"] = "cpu"
        if smoke:
            params["n_jobs"] = 1
        self.ranker_params = params

        init_pred = np.zeros(x.shape[0], dtype=np.float64)
        init_metrics = compute_ranking_metrics(y_cont, init_pred, groups, y_rel=y_rel, n_levels=n_levels, k=5)

        ranker = lgb.LGBMRanker(**params)
        ranker.fit(
            x,
            y_rel,
            group=groups,
            feature_name=self.feature_names,
        )
        self.booster = ranker.booster_

        preds = self.predict_array(x)
        final_metrics = compute_ranking_metrics(y_cont, preds, groups, y_rel=y_rel, n_levels=n_levels, k=5)

        return {
            "init_ndcg_at_5": float(init_metrics["ndcg_at_5"]),
            "train_ndcg_at_5": float(final_metrics["ndcg_at_5"]),
            "init_spearman": float(init_metrics["spearman"]),
            "train_spearman": float(final_metrics["spearman"]),
            "n_samples": float(x.shape[0]),
            "n_groups": float(len(groups)),
            "n_trees": float(self.booster.num_trees()),
            "n_nodes": float(self.count_parameters()),
        }

    def predict_array(self, x: np.ndarray) -> np.ndarray:
        """Predict raw finite float64 rank scores for feature matrix ``x`` of shape (N, F)."""
        if self.booster is None:
            raise RuntimeError("F1 model must be fitted or loaded before predict().")
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim != 2:
            raise ValueError(f"Expected 2D feature array, got shape {x_arr.shape}.")
        if x_arr.shape[0] == 0:
            return np.empty((0,), dtype=np.float64)
        if x_arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected {len(self.feature_names)} features, got {x_arr.shape[1]}."
            )
        x_clean = np.where(np.isfinite(x_arr), x_arr, np.nan)
        preds = np.asarray(self.booster.predict(x_clean), dtype=np.float64)
        return np.where(np.isfinite(preds), preds, 0.0)

    def predict(
        self,
        *,
        run_time: pd.Timestamp,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Strictly validate wiring inputs and return SCORES_SCHEMA rows with output_name='rank_score'."""
        rt = _to_utc_ts(run_time)
        self.validate_inputs(score_inputs, raw_inputs, strict_required=True)

        meta_df, x_mat, all_missing = assemble_feature_matrix(
            rt,
            score_inputs,
            raw_inputs,
            assets_cfg=self._assets_cfg,
        )
        is_live = str(fold_id).lower() == "live"
        tt_raw = trained_through if trained_through is not None else self.trained_through
        tt = _to_utc_ts(tt_raw) if tt_raw is not None else rt

        if meta_df.empty:
            empty = pd.DataFrame(columns=list(SCORES_COLUMNS))
            empty["value"] = empty["value"].astype("float64")
            empty["missing_flag"] = empty["missing_flag"].astype("int8")
            return coerce_utc_timestamps(empty, ("run_time", "trained_through"))

        raw_preds = self.predict_array(x_mat)
        preds = calibrate_rank_scores(
            meta_df["asset_id"].tolist(),
            raw_preds,
            all_missing,
            assets_cfg=self._assets_cfg,
            calibration_cfg=self.config.get("calibration"),
        )
        out_name = str(self.config.get("output_name", "rank_score"))
        rows = [
            {
                "run_time": rt,
                "model_id": self.model_id,
                "output_name": out_name,
                "asset_id": str(aid),
                "value": np.float64(val if np.isfinite(val) else 0.0),
                "missing_flag": np.int8(1 if int(mf) != 0 else 0),
                "fold_id": str(fold_id),
                "trained_through": tt,
            }
            for aid, val, mf in zip(meta_df["asset_id"].tolist(), preds.tolist(), all_missing.tolist())
        ]
        df = pd.DataFrame(rows)[list(SCORES_COLUMNS)]
        df["value"] = df["value"].astype("float64")
        df["missing_flag"] = df["missing_flag"].astype("int8")
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        validate_scores(df, enforce_oof_gap=True, allow_live=is_live)
        return df

    def feature_importances(self, *, importance_type: str = "gain") -> pd.Series:
        """Return LightGBM feature importances indexed by ``feature_names``."""
        if self.booster is None:
            raise RuntimeError("F1 model is not fitted.")
        vals = self.booster.feature_importance(importance_type=importance_type)
        return pd.Series(vals, index=self.feature_names, dtype=np.float64).sort_values(ascending=False)

    def count_parameters(self) -> int:
        """Return total number of decision nodes (internal splits + leaves) across all trees."""
        if self.booster is None:
            return 0
        dump = self.booster.dump_model()
        total = 0

        def _walk(node: dict[str, Any]) -> int:
            if "leaf_index" in node:
                return 1
            return 1 + _walk(node["left_child"]) + _walk(node["right_child"])

        for tree in dump.get("tree_info", []):
            root = tree.get("tree_structure")
            if isinstance(root, dict):
                total += _walk(root)
        return int(total)

    def save(self, path: Path | str) -> Path:
        """Persist LightGBM booster in native text format + JSON metadata (zero pickle)."""
        if self.booster is None:
            raise RuntimeError("Cannot save an unfitted F1 model.")
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        model_file = out_dir / "ranker.txt"
        self.booster.save_model(str(model_file))

        meta: dict[str, Any] = {
            "model_id": self.model_id,
            "config": self.config,
            "ranker_params": self.ranker_params,
            "feature_names": self.feature_names,
            "trained_through": self.trained_through.isoformat() if self.trained_through is not None else None,
            "x1_unlock_threshold": self.x1_unlock_threshold,
            "model_file": model_file.name,
            "n_trees": int(self.booster.num_trees()),
            "n_nodes": int(self.count_parameters()),
        }
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, path: Path | str) -> "F1AssetDecisionModel":
        """Reload F1 model identically from disk."""
        in_dir = Path(path)
        meta = json.loads((in_dir / "metadata.json").read_text(encoding="utf-8"))
        cfg = dict(meta["config"])
        if "calibration" not in cfg:
            default_cal = load_f1_config().get("calibration")
            if default_cal is not None:
                cfg["calibration"] = dict(default_cal)
        obj = cls(config=cfg)
        obj.ranker_params = dict(meta.get("ranker_params", {}))
        obj.feature_names = list(meta.get("feature_names", F1_FEATURE_NAMES))
        tt = meta.get("trained_through")
        obj.trained_through = _to_utc_ts(tt) if tt else None
        x1_th = meta.get("x1_unlock_threshold")
        obj.x1_unlock_threshold = float(x1_th) if x1_th is not None else None
        model_file = in_dir / str(meta.get("model_file", "ranker.txt"))
        obj.booster = lgb.Booster(model_file=str(model_file))
        return obj


def _normalize_chart_direction(val: Any) -> int:
    """Normalize chart analyzer direction to +1 (bullish), -1 (bearish), or 0 (neutral)."""
    if val is None:
        return 0
    if isinstance(val, (int, float, np.integer, np.floating)):
        f = float(val)
        if not np.isfinite(f) or f == 0.0:
            return 0
        return 1 if f > 0.0 else -1
    text = str(val).strip().lower()
    if text in ("bull", "bullish", "long", "buy", "up", "+1", "1"):
        return 1
    if text in ("bear", "bearish", "short", "sell", "down", "-1"):
        return -1
    return 0


def select_picks(
    scores_df: pd.DataFrame,
    *,
    top_k: int = 5,
    bottom_k: int = 5,
    held_assets: Collection[str] | None = None,
    account_equity_usd: float | None = None,
    easy_to_borrow_assets: Collection[str] | None = None,
    check_easy_to_borrow: bool = True,
    trade_equities: bool = True,
    trade_crypto: bool = True,
    x1_score: float | None = None,
    x1_missing_flag: int = 0,
    x1_history: Sequence[float] | np.ndarray | pd.Series | None = None,
    x1_threshold: float | None = None,
    alts_unlocked: bool | None = None,
    alt_history_years: Mapping[str, float] | None = None,
    chart_directions: Mapping[str, str | int] | None = None,
    bearish_crypto_threshold: float = 0.0,
    min_long_score: float | None = 0.0,
    max_short_score: float | None = 0.0,
    sp500_members: Collection[str] | None = None,
    crypto_core: Collection[str] | None = None,
    crypto_alts: Collection[str] | None = None,
    rules_config: dict[str, Any] | None = None,
    assets_config: dict[str, Any] | None = None,
) -> PicksResult:
    """Apply exact Portfolio Manager v2 trading rules to a single F1 cross-section.

    Rules enforced:
      - Market decider (N2): skip equities if ``trade_equities=False``, skip crypto if ``trade_crypto=False``.
      - Alt coins: unlocked ONLY when X1 crypto risk score is in its top 40% (per configs/rules.yaml),
        or when ``alts_unlocked=True`` is passed explicitly; also enforces ``min_alt_coin_history_years``.
      - PIT S&P 500 membership: if ``sp500_members`` is provided, skip non-member equities.
      - Repeat picks: skip any asset present in ``held_assets``.
      - Direction: equities can be bought or shorted; crypto is long-only (bearish crypto skipped, never shorted).
      - Shorts: require ``account_equity_usd >= min_account_equity_usd`` ($2,000) when supplied,
        and ``easy_to_borrow`` membership when ``easy_to_borrow_assets`` (or column) is supplied;
        attaches ``max_nav_frac = max_single_short_nav_frac`` (0.03).
      - Ranker vs chart disagreement: skip longs with bearish chart direction and shorts with bullish chart direction.
      - Missing/non-finite scores are skipped and logged in ``skipped``.
    """
    rcfg = rules_config if rules_config is not None else load_rules_config()
    acfg = assets_config if assets_config is not None else load_assets_config()
    default_core, default_alts = _resolve_crypto_sets(acfg)
    core_set = {str(a) for a in crypto_core} if crypto_core is not None else default_core
    alt_set = {str(a) for a in crypto_alts} if crypto_alts is not None else default_alts

    dir_cfg = rcfg.get("direction", {})
    eq_allow_long = bool(dir_cfg.get("equities_allow_long", True)) and bool(trade_equities)
    eq_allow_short = bool(dir_cfg.get("equities_allow_short", True)) and bool(trade_equities)
    cr_allow_long = bool(dir_cfg.get("crypto_allow_long", True)) and bool(trade_crypto)
    cr_allow_short = bool(dir_cfg.get("crypto_allow_short", False))

    shorts_cfg = rcfg.get("shorts", {})
    min_eq_usd = float(shorts_cfg.get("min_account_equity_usd", 2000.0))
    req_etb = bool(shorts_cfg.get("require_alpaca_easy_to_borrow", True)) and bool(check_easy_to_borrow)
    max_short_frac = float(shorts_cfg.get("max_single_short_nav_frac", 0.03))

    flt_cfg = rcfg.get("filters", {})
    skip_held = bool(flt_cfg.get("skip_if_already_held", True))
    skip_disagree = bool(flt_cfg.get("skip_on_ranker_chart_disagreement", True))
    min_alt_years = float(flt_cfg.get("min_alt_coin_history_years", 3.0))

    top_pct = float(rcfg.get("alt_coins", {}).get("unlock_crypto_risk_top_percentile", 0.40))
    if alts_unlocked is None:
        resolved_alts_unlocked = is_alt_coins_unlocked(
            x1_score,
            x1_missing_flag=x1_missing_flag,
            x1_history=x1_history,
            x1_threshold=x1_threshold,
            top_percentile=top_pct,
        )
    else:
        resolved_alts_unlocked = bool(alts_unlocked)

    shorts_allowed = eq_allow_short and (
        account_equity_usd is None or float(account_equity_usd) >= min_eq_usd
    )

    empty_picks = pd.DataFrame(
        columns=["asset_id", "asset_class", "value", "rank", "side", "max_nav_frac"]
    )
    empty_skip = pd.DataFrame(columns=["asset_id", "side_candidate", "value", "reason"])

    if scores_df.empty:
        return PicksResult(
            longs=empty_picks.copy(),
            shorts=empty_picks.copy(),
            skipped=empty_skip.copy(),
            alts_unlocked=resolved_alts_unlocked,
            trade_equities=bool(trade_equities),
            trade_crypto=bool(trade_crypto),
            shorts_allowed=shorts_allowed,
        )

    df = scores_df.copy()
    if "model_id" in df.columns:
        df = df.loc[df["model_id"] == "F1"].copy()
    if "output_name" in df.columns:
        df = df.loc[df["output_name"] == "rank_score"].copy()
    if "run_time" in df.columns and df["run_time"].nunique() > 1:
        raise ValueError(
            "select_picks expects a single run_time cross-section; got multiple run_times."
        )

    held_set = {str(a) for a in held_assets} if held_assets is not None else set()
    etb_set = {str(a) for a in easy_to_borrow_assets} if easy_to_borrow_assets is not None else None
    pit_set = {str(a) for a in sp500_members} if sp500_members is not None else None

    eligible_rows: list[dict[str, Any]] = []
    skipped_rows: list[dict[str, Any]] = []

    for r in df.itertuples(index=False):
        aid = str(r.asset_id)
        val = float(r.value) if pd.notna(r.value) else float("nan")
        mflag = int(r.missing_flag) if hasattr(r, "missing_flag") and pd.notna(r.missing_flag) else 0
        is_crypto = _is_crypto_symbol(aid, core_set, alt_set)
        is_alt = is_crypto and (aid not in core_set)
        cls_name = "crypto" if is_crypto else "equity"

        if mflag != 0 or not np.isfinite(val):
            skipped_rows.append(
                {"asset_id": aid, "side_candidate": "any", "value": val, "reason": "missing_score"}
            )
            continue
        if skip_held and aid in held_set:
            skipped_rows.append(
                {"asset_id": aid, "side_candidate": "any", "value": val, "reason": "already_held"}
            )
            continue
        if is_crypto:
            if not trade_crypto:
                skipped_rows.append(
                    {"asset_id": aid, "side_candidate": "long", "value": val, "reason": "crypto_market_off"}
                )
                continue
            if is_alt and not resolved_alts_unlocked:
                skipped_rows.append(
                    {"asset_id": aid, "side_candidate": "long", "value": val, "reason": "alts_locked_x1"}
                )
                continue
            if (
                is_alt
                and alt_history_years is not None
                and float(alt_history_years.get(aid, 0.0)) < min_alt_years
            ):
                skipped_rows.append(
                    {"asset_id": aid, "side_candidate": "long", "value": val, "reason": "alt_history_lt_3y"}
                )
                continue
        else:
            if not trade_equities:
                skipped_rows.append(
                    {"asset_id": aid, "side_candidate": "any", "value": val, "reason": "equity_market_off"}
                )
                continue
            if pit_set is not None and aid not in pit_set:
                skipped_rows.append(
                    {"asset_id": aid, "side_candidate": "any", "value": val, "reason": "not_pit_sp500"}
                )
                continue

        row_etb = bool(getattr(r, "easy_to_borrow")) if hasattr(r, "easy_to_borrow") and pd.notna(getattr(r, "easy_to_borrow")) else None
        eligible_rows.append(
            {
                "asset_id": aid,
                "asset_class": cls_name,
                "is_crypto": is_crypto,
                "value": val,
                "row_etb": row_etb,
            }
        )

    # Select top longs (equities + bullish crypto only; skip bearish crypto)
    long_candidates = sorted(eligible_rows, key=lambda x: (-x["value"], x["asset_id"]))
    chosen_longs: list[dict[str, Any]] = []
    chosen_long_ids: set[str] = set()

    for row in long_candidates:
        if len(chosen_longs) >= max(int(top_k), 0):
            break
        aid = row["asset_id"]
        val = row["value"]
        if row["is_crypto"]:
            if not cr_allow_long:
                continue
            if val <= float(bearish_crypto_threshold):
                skipped_rows.append(
                    {"asset_id": aid, "side_candidate": "long", "value": val, "reason": "bearish_crypto_skip"}
                )
                continue
        else:
            if not eq_allow_long:
                continue
            if min_long_score is not None and val <= float(min_long_score):
                skipped_rows.append(
                    {"asset_id": aid, "side_candidate": "long", "value": val, "reason": "non_positive_long_score"}
                )
                continue
        if skip_disagree and chart_directions is not None and aid in chart_directions:
            if _normalize_chart_direction(chart_directions[aid]) < 0:
                skipped_rows.append(
                    {"asset_id": aid, "side_candidate": "long", "value": val, "reason": "chart_disagreement"}
                )
                continue
        chosen_longs.append(
            {
                "asset_id": aid,
                "asset_class": row["asset_class"],
                "value": val,
                "rank": len(chosen_longs) + 1,
                "side": "long",
                "max_nav_frac": np.nan,
            }
        )
        chosen_long_ids.add(aid)

    # Select bottom shorts (equities only; crypto never shorted)
    short_candidates = sorted(eligible_rows, key=lambda x: (x["value"], x["asset_id"]))
    chosen_shorts: list[dict[str, Any]] = []

    if int(bottom_k) > 0:
        for row in short_candidates:
            if len(chosen_shorts) >= int(bottom_k):
                break
            aid = row["asset_id"]
            val = row["value"]
            if aid in chosen_long_ids:
                continue
            if row["is_crypto"] and not cr_allow_short:
                skipped_rows.append(
                    {"asset_id": aid, "side_candidate": "short", "value": val, "reason": "crypto_long_only"}
                )
                continue
            if not row["is_crypto"]:
                if not eq_allow_short:
                    continue
                if max_short_score is not None and val >= float(max_short_score):
                    skipped_rows.append(
                        {"asset_id": aid, "side_candidate": "short", "value": val, "reason": "non_negative_short_score"}
                    )
                    continue
                if account_equity_usd is not None and float(account_equity_usd) < min_eq_usd:
                    skipped_rows.append(
                        {"asset_id": aid, "side_candidate": "short", "value": val, "reason": "equity_below_2000"}
                    )
                    continue
                if req_etb:
                    if etb_set is not None and aid not in etb_set:
                        skipped_rows.append(
                            {"asset_id": aid, "side_candidate": "short", "value": val, "reason": "not_easy_to_borrow"}
                        )
                        continue
                    if row["row_etb"] is False:
                        skipped_rows.append(
                            {"asset_id": aid, "side_candidate": "short", "value": val, "reason": "not_easy_to_borrow"}
                        )
                        continue
            if skip_disagree and chart_directions is not None and aid in chart_directions:
                if _normalize_chart_direction(chart_directions[aid]) > 0:
                    skipped_rows.append(
                        {"asset_id": aid, "side_candidate": "short", "value": val, "reason": "chart_disagreement"}
                    )
                    continue
            chosen_shorts.append(
                {
                    "asset_id": aid,
                    "asset_class": row["asset_class"],
                    "value": val,
                    "rank": len(chosen_shorts) + 1,
                    "side": "short",
                    "max_nav_frac": max_short_frac,
                }
            )

    longs_df = pd.DataFrame(chosen_longs) if chosen_longs else empty_picks.copy()
    shorts_df = pd.DataFrame(chosen_shorts) if chosen_shorts else empty_picks.copy()
    skipped_df = pd.DataFrame(skipped_rows) if skipped_rows else empty_skip.copy()

    return PicksResult(
        longs=longs_df,
        shorts=shorts_df,
        skipped=skipped_df,
        alts_unlocked=resolved_alts_unlocked,
        trade_equities=bool(trade_equities),
        trade_crypto=bool(trade_crypto),
        shorts_allowed=shorts_allowed,
    )
