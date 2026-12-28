"""Shared evaluation metrics, leak alarm checks, model-keep scorecard, and OOF score I/O."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from contracts.folds import ExpandingWalkForwardSplitter
from contracts.schemas import SCORES_COLUMNS, read_parquet, write_parquet
from contracts.validators import ContractViolationError, _to_utc_ts, validate_scores
from src.paths import CONFIGS_DIR

SCORE_KEY_COLUMNS: tuple[str, ...] = (
    "run_time",
    "model_id",
    "output_name",
    "asset_id",
    "fold_id",
)

DEFAULT_METRIC_DIRECTIONS: dict[str, str] = {
    "spearman_ic": "higher",
    "mean_run_ic": "higher",
    "icir": "higher",
    "direction_accuracy": "higher",
    "direction_accuracy_5d": "higher",
    "r2": "higher",
    "ndcg_at_k": "higher",
    "mean_ndcg_at_k": "higher",
    "mse": "lower",
    "rmse": "lower",
    "mae": "lower",
    "brier_score": "lower",
    "log_loss": "lower",
}


def load_scoring_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load scoring defaults from baselines.yaml overlaid with rules.yaml leak alarm threshold."""
    cfg_path = Path(config_path) if config_path is not None else CONFIGS_DIR / "models" / "baselines.yaml"
    cfg: dict[str, Any] = {}
    if cfg_path.is_file():
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        cfg = dict(loaded.get("scoring", {}))
    rules_path = CONFIGS_DIR / "rules.yaml"
    if rules_path.is_file():
        rules = yaml.safe_load(rules_path.read_text(encoding="utf-8")) or {}
        alarm = rules.get("validation", {}).get("direction_accuracy_leak_alarm")
        if alarm is not None:
            cfg["direction_accuracy_leak_alarm"] = float(alarm)
    cfg.setdefault("direction_accuracy_leak_alarm", 0.60)
    cfg.setdefault("ndcg_k", 10)
    cfg.setdefault("min_years_for_decision", 1)
    cfg.setdefault("strict_majority", True)
    cfg.setdefault("metric_directions", dict(DEFAULT_METRIC_DIRECTIONS))
    return cfg


def _clean_pair(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_pred={yp.shape}.")
    mask = np.isfinite(yt) & np.isfinite(yp)
    return yt[mask], yp[mask]


def spearman_rank_ic(y_true: Any, y_pred: Any) -> float:
    """Compute Spearman rank correlation (IC) safely; returns NaN if <2 pairs or constant input."""
    yt, yp = _clean_pair(y_true, y_pred)
    if yt.size < 2:
        return float("nan")
    if np.all(yt == yt[0]) or np.all(yp == yp[0]):
        return float("nan")
    res = spearmanr(yt, yp)
    stat = float(res.statistic)
    return stat if np.isfinite(stat) else float("nan")


def grouped_spearman_ic(
    df: pd.DataFrame,
    *,
    group_col: str = "run_time",
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
) -> tuple[pd.Series, dict[str, float]]:
    """Compute cross-sectional Spearman Rank IC per run_time and summary statistics."""
    if df.empty:
        return (
            pd.Series(dtype=np.float64, name="spearman_ic"),
            {
                "mean_run_ic": float("nan"),
                "std_run_ic": float("nan"),
                "icir": float("nan"),
                "n_runs": 0.0,
                "pct_positive_ic": float("nan"),
            },
        )
    ic_vals: dict[Any, float] = {}
    for key, grp in df.groupby(group_col, sort=True):
        val = spearman_rank_ic(grp[y_true_col].to_numpy(), grp[y_pred_col].to_numpy())
        if np.isfinite(val):
            ic_vals[key] = val
    ser = pd.Series(ic_vals, dtype=np.float64, name="spearman_ic")
    if ser.empty:
        return (
            ser,
            {
                "mean_run_ic": float("nan"),
                "std_run_ic": float("nan"),
                "icir": float("nan"),
                "n_runs": 0.0,
                "pct_positive_ic": float("nan"),
            },
        )
    mean_ic = float(ser.mean())
    std_ic = float(ser.std(ddof=1)) if len(ser) >= 2 else float("nan")
    icir = float(mean_ic / std_ic) if np.isfinite(std_ic) and std_ic > 0.0 else float("nan")
    return (
        ser,
        {
            "mean_run_ic": mean_ic,
            "std_run_ic": std_ic,
            "icir": icir,
            "n_runs": float(len(ser)),
            "pct_positive_ic": float((ser > 0.0).mean()),
        },
    )


def check_direction_accuracy_leak_alarm(
    direction_acc: float | None,
    *,
    threshold: float = 0.60,
    horizon_days: int | None = 5,
) -> bool:
    """Return True if 5-day (or unspecified horizon) directional accuracy strictly exceeds threshold."""
    if direction_acc is None or not np.isfinite(direction_acc):
        return False
    if horizon_days is not None and horizon_days not in (5, 7):
        # 5 trading days for stocks equals 7 calendar days for crypto per PLAN.md
        return False
    return bool(float(direction_acc) > float(threshold))


def directional_accuracy(
    y_true: Any,
    y_pred: Any,
    *,
    zero_policy: str = "exclude",
) -> float:
    """Compute sign-match accuracy between realized and predicted values.

    zero_policy:
      - "exclude": drop rows where y_true == 0 or y_pred == 0.
      - "nonneg": compare (y_true >= 0) == (y_pred >= 0).
    """
    yt, yp = _clean_pair(y_true, y_pred)
    if yt.size == 0:
        return float("nan")
    if zero_policy == "exclude":
        nz = (yt != 0.0) & (yp != 0.0)
        if not nz.any():
            return float("nan")
        return float(np.mean(np.sign(yt[nz]) == np.sign(yp[nz])))
    if zero_policy == "nonneg":
        return float(np.mean((yt >= 0.0) == (yp >= 0.0)))
    raise ValueError(f"Unknown zero_policy '{zero_policy}'. Use 'exclude' or 'nonneg'.")


def directional_accuracy_with_alarm(
    y_true: Any,
    y_pred: Any,
    *,
    horizon_days: int | None = 5,
    leak_alarm_threshold: float = 0.60,
    zero_policy: str = "exclude",
) -> dict[str, Any]:
    """Compute directional accuracy together with the automatic >60% 5-day leak alarm flag."""
    yt, yp = _clean_pair(y_true, y_pred)
    acc = directional_accuracy(yt, yp, zero_policy=zero_policy)
    n_valid = int(((yt != 0.0) & (yp != 0.0)).sum()) if zero_policy == "exclude" else int(yt.size)
    alarm = check_direction_accuracy_leak_alarm(
        acc,
        threshold=leak_alarm_threshold,
        horizon_days=horizon_days,
    )
    return {
        "direction_accuracy": acc,
        "n_valid": n_valid,
        "horizon_days": horizon_days,
        "leak_alarm_threshold": float(leak_alarm_threshold),
        "leak_alarm": alarm,
    }


def regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Compute MSE, RMSE, MAE, and R2 safely on finite pairs."""
    yt, yp = _clean_pair(y_true, y_pred)
    if yt.size == 0:
        return {
            "mse": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
            "r2": float("nan"),
        }
    err = yp - yt
    mse = float(np.mean(err * err))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if yt.size >= 2 and ss_tot > 0.0 else float("nan")
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}


def classification_metrics(
    y_true: Any,
    y_prob: Any,
    *,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compute Brier score and binary log-loss for probability forecasts in [0, 1]."""
    yt, yp = _clean_pair(y_true, y_prob)
    if yt.size == 0:
        return {"brier_score": float("nan"), "log_loss": float("nan")}
    # Binary targets clipped cleanly to {0, 1} check
    if np.any((yt < 0.0) | (yt > 1.0)):
        raise ValueError("classification_metrics expects y_true in [0, 1].")
    p_clip = np.clip(yp, eps, 1.0 - eps)
    brier = float(np.mean((yp - yt) ** 2))
    ll = float(-np.mean(yt * np.log(p_clip) + (1.0 - yt) * np.log(1.0 - p_clip)))
    return {"brier_score": brier, "log_loss": ll}


def ndcg_at_k(
    y_true: Any,
    y_score: Any,
    k: int = 10,
    *,
    relevance_mode: str = "shift",
) -> float:
    """Compute NDCG@k for ranking evaluation.

    relevance_mode:
      - "shift": shift continuous targets to non-negative via (y - min(y)) when min(y) < 0.
      - "raw_nonneg": clip negatives to 0.
      - "exp": use 2**y - 1 for integer/bounded relevance levels.
    """
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    yt, ys = _clean_pair(y_true, y_score)
    if yt.size == 0:
        return float("nan")
    if relevance_mode == "shift":
        rel = yt - np.min(yt) if np.min(yt) < 0.0 else yt.copy()
    elif relevance_mode == "raw_nonneg":
        rel = np.maximum(yt, 0.0)
    elif relevance_mode == "exp":
        rel = np.power(2.0, np.clip(yt, 0.0, 20.0)) - 1.0
    else:
        raise ValueError(f"Unknown relevance_mode '{relevance_mode}'.")

    top_k = min(int(k), yt.size)
    discounts = 1.0 / np.log2(np.arange(2, top_k + 2, dtype=np.float64))

    pred_order = np.argsort(-ys, kind="mergesort")[:top_k]
    ideal_order = np.argsort(-rel, kind="mergesort")[:top_k]
    dcg = float(np.sum(rel[pred_order] * discounts))
    idcg = float(np.sum(rel[ideal_order] * discounts))
    if idcg <= 0.0:
        return float("nan")
    return float(dcg / idcg)


def grouped_ndcg_at_k(
    df: pd.DataFrame,
    *,
    group_col: str = "run_time",
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    k: int = 10,
    relevance_mode: str = "shift",
) -> tuple[pd.Series, float]:
    """Compute cross-sectional NDCG@k per run_time and return (series, mean_ndcg_at_k)."""
    if df.empty:
        return pd.Series(dtype=np.float64, name=f"ndcg_at_{k}"), float("nan")
    vals: dict[Any, float] = {}
    for key, grp in df.groupby(group_col, sort=True):
        score = ndcg_at_k(grp[y_true_col].to_numpy(), grp[y_pred_col].to_numpy(), k=k, relevance_mode=relevance_mode)
        if np.isfinite(score):
            vals[key] = score
    ser = pd.Series(vals, dtype=np.float64, name=f"ndcg_at_{k}")
    mean_val = float(ser.mean()) if not ser.empty else float("nan")
    return ser, mean_val


def compute_metrics_bundle(
    df: pd.DataFrame,
    *,
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    task: str = "regression",
    k: int = 10,
    horizon_days: int | None = 5,
    group_col: str = "run_time",
    leak_alarm_threshold: float = 0.60,
    prob_col: str | None = None,
    relevance_mode: str = "shift",
) -> dict[str, float | bool | int]:
    """Compute the full standard metrics bundle for a DataFrame slice."""
    if df.empty:
        out: dict[str, float | bool | int] = {
            "n_samples": 0,
            "spearman_ic": float("nan"),
            "mean_run_ic": float("nan"),
            "icir": float("nan"),
            "direction_accuracy": float("nan"),
            "leak_alarm": False,
            "mse": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
            "r2": float("nan"),
            "ndcg_at_k": float("nan"),
            "mean_ndcg_at_k": float("nan"),
        }
        if task == "classification" or prob_col is not None:
            out["brier_score"] = float("nan")
            out["log_loss"] = float("nan")
        return out

    yt = df[y_true_col].to_numpy(dtype=np.float64)
    yp = df[y_pred_col].to_numpy(dtype=np.float64)
    valid_mask = np.isfinite(yt) & np.isfinite(yp)
    out = {"n_samples": int(valid_mask.sum())}
    out["spearman_ic"] = spearman_rank_ic(yt, yp)

    if group_col in df.columns:
        _, ic_summary = grouped_spearman_ic(df, group_col=group_col, y_true_col=y_true_col, y_pred_col=y_pred_col)
        out["mean_run_ic"] = ic_summary["mean_run_ic"]
        out["icir"] = ic_summary["icir"]
    else:
        out["mean_run_ic"] = out["spearman_ic"]
        out["icir"] = float("nan")

    if task == "classification":
        out["direction_accuracy"] = float("nan")
        out["leak_alarm"] = False
        cls_m = classification_metrics(yt, yp)
        out.update(cls_m)
    else:
        dir_info = directional_accuracy_with_alarm(
            yt,
            yp,
            horizon_days=horizon_days,
            leak_alarm_threshold=leak_alarm_threshold,
        )
        out["direction_accuracy"] = dir_info["direction_accuracy"]
        out["leak_alarm"] = dir_info["leak_alarm"]
        if prob_col is not None and prob_col in df.columns:
            pvals = df[prob_col].to_numpy(dtype=np.float64)
            # Only compute if targets are binary in [0, 1]
            yt_c, yp_c = _clean_pair(yt, pvals)
            if yt_c.size > 0 and np.all((yt_c >= 0.0) & (yt_c <= 1.0)):
                out.update(classification_metrics(yt_c, yp_c))
            else:
                out["brier_score"] = float("nan")
                out["log_loss"] = float("nan")

    out.update(regression_metrics(yt, yp))
    out["ndcg_at_k"] = ndcg_at_k(yt, yp, k=k, relevance_mode=relevance_mode)
    if group_col in df.columns:
        _, mean_ndcg = grouped_ndcg_at_k(
            df,
            group_col=group_col,
            y_true_col=y_true_col,
            y_pred_col=y_pred_col,
            k=k,
            relevance_mode=relevance_mode,
        )
        out["mean_ndcg_at_k"] = mean_ndcg
    else:
        out["mean_ndcg_at_k"] = out["ndcg_at_k"]
    return out


def compute_yearly_metrics(
    df: pd.DataFrame,
    *,
    time_col: str = "run_time",
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    task: str = "regression",
    k: int = 10,
    horizon_days: int | None = 5,
    group_col: str = "run_time",
    leak_alarm_threshold: float = 0.60,
    prob_col: str | None = None,
    relevance_mode: str = "shift",
) -> dict[int, dict[str, float | bool | int]]:
    """Compute metrics broken down by UTC calendar year (never only overall!)."""
    if df.empty:
        return {}
    if time_col not in df.columns:
        raise ValueError(f"Missing time_col '{time_col}'.")
    work = df.copy()
    ts = pd.to_datetime(work[time_col], utc=True)
    work["_year"] = ts.dt.year.astype(int)
    by_year: dict[int, dict[str, float | bool | int]] = {}
    for yr, grp in work.groupby("_year", sort=True):
        by_year[int(yr)] = compute_metrics_bundle(
            grp.drop(columns=["_year"]),
            y_true_col=y_true_col,
            y_pred_col=y_pred_col,
            task=task,
            k=k,
            horizon_days=horizon_days,
            group_col=group_col,
            leak_alarm_threshold=leak_alarm_threshold,
            prob_col=prob_col,
            relevance_mode=relevance_mode,
        )
    return by_year


def yearly_metrics_table(metrics_by_year: Mapping[int, Mapping[str, Any]]) -> pd.DataFrame:
    """Convert a {year: metrics_dict} mapping to a tidy DataFrame sorted by year."""
    if not metrics_by_year:
        return pd.DataFrame(columns=["year"])
    rows = [{"year": int(yr), **dict(vals)} for yr, vals in sorted(metrics_by_year.items())]
    return pd.DataFrame(rows).sort_values("year").reset_index(drop=True)


def evaluate_keep_decision(
    model_metrics_by_year: Mapping[int, Mapping[str, Any]],
    baseline_metrics_by_year: Mapping[int, Mapping[str, Any]],
    *,
    primary_metric: str = "rmse",
    higher_is_better: bool | None = None,
    strict_majority: bool = True,
    min_years: int = 1,
    leak_alarm_threshold: float = 0.60,
    direction_metric: str = "direction_accuracy",
    horizon_days: int | None = 5,
    overall_model_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare candidate model against baseline year-by-year per PLAN.md 'When to keep a model'.

    Returns:
      {
        "decision": "KEEP" | "FALLBACK_TO_BASELINE",
        "beats_baseline_majority": bool,
        "leak_alarm": bool,
        "leak_alarm_years": list[int],
        "leak_alarm_details": list[str],
        "primary_metric": str,
        "higher_is_better": bool,
        "years_compared": int,
        "years_model_won": int,
        "years_baseline_won": int,
        "years_tied": int,
        "per_year": list[dict],
        "reason": str,
      }
    """
    cfg = load_scoring_config()
    metric_dirs = {**DEFAULT_METRIC_DIRECTIONS, **cfg.get("metric_directions", {})}
    if higher_is_better is None:
        if primary_metric not in metric_dirs:
            raise ValueError(
                f"Unknown direction for primary_metric '{primary_metric}'. Pass higher_is_better explicitly."
            )
        higher_is_better = metric_dirs[primary_metric] == "higher"

    # Leak alarm check across ALL candidate model years + optional overall metrics
    leak_alarm_years: list[int] = []
    leak_alarm_details: list[str] = []
    for yr in sorted(model_metrics_by_year):
        m = model_metrics_by_year[yr]
        flagged = bool(m.get("leak_alarm", False))
        dir_val = m.get("direction_accuracy_5d")
        if dir_val is not None and check_direction_accuracy_leak_alarm(
            float(dir_val), threshold=leak_alarm_threshold, horizon_days=5
        ):
            flagged = True
            leak_alarm_details.append(
                f"year {yr}: direction_accuracy_5d={float(dir_val):.4f} > {leak_alarm_threshold:.2f}"
            )
        elif direction_metric in m and m.get(direction_metric) is not None:
            dv = float(m[direction_metric])
            if check_direction_accuracy_leak_alarm(
                dv, threshold=leak_alarm_threshold, horizon_days=horizon_days
            ):
                flagged = True
                leak_alarm_details.append(
                    f"year {yr}: {direction_metric}={dv:.4f} > {leak_alarm_threshold:.2f} "
                    f"(horizon_days={horizon_days})"
                )
        elif flagged:
            leak_alarm_details.append(f"year {yr}: leak_alarm flag already set")
        if flagged:
            leak_alarm_years.append(int(yr))

    if overall_model_metrics is not None:
        ov_flagged = bool(overall_model_metrics.get("leak_alarm", False))
        ov_5d = overall_model_metrics.get("direction_accuracy_5d")
        if ov_5d is not None and check_direction_accuracy_leak_alarm(
            float(ov_5d), threshold=leak_alarm_threshold, horizon_days=5
        ):
            ov_flagged = True
            leak_alarm_details.append(
                f"overall: direction_accuracy_5d={float(ov_5d):.4f} > {leak_alarm_threshold:.2f}"
            )
        elif direction_metric in overall_model_metrics and overall_model_metrics.get(direction_metric) is not None:
            dv = float(overall_model_metrics[direction_metric])
            if check_direction_accuracy_leak_alarm(
                dv, threshold=leak_alarm_threshold, horizon_days=horizon_days
            ):
                ov_flagged = True
                leak_alarm_details.append(
                    f"overall: {direction_metric}={dv:.4f} > {leak_alarm_threshold:.2f} "
                    f"(horizon_days={horizon_days})"
                )
        elif ov_flagged:
            leak_alarm_details.append("overall: leak_alarm flag already set")
        if ov_flagged and -1 not in leak_alarm_years:
            pass  # tracked via leak_alarm boolean and leak_alarm_details

    leak_alarm = len(leak_alarm_details) > 0

    common_years = sorted(set(model_metrics_by_year) & set(baseline_metrics_by_year))
    per_year: list[dict[str, Any]] = []
    wins = 0
    losses = 0
    ties = 0
    tol = 1e-12

    for yr in common_years:
        mv_raw = model_metrics_by_year[yr].get(primary_metric)
        bv_raw = baseline_metrics_by_year[yr].get(primary_metric)
        if mv_raw is None or bv_raw is None:
            continue
        mv = float(mv_raw)
        bv = float(bv_raw)
        if not (np.isfinite(mv) and np.isfinite(bv)):
            continue
        diff = mv - bv
        if abs(diff) <= tol:
            winner = "tie"
            ties += 1
        elif (diff > 0.0 and higher_is_better) or (diff < 0.0 and not higher_is_better):
            winner = "model"
            wins += 1
        else:
            winner = "baseline"
            losses += 1
        per_year.append(
            {
                "year": int(yr),
                "model_value": mv,
                "baseline_value": bv,
                "delta": diff,
                "winner": winner,
                "year_leak_alarm": int(yr) in leak_alarm_years,
            }
        )

    years_compared = wins + losses + ties
    if years_compared < min_years:
        beats_majority = False
        decision = "FALLBACK_TO_BASELINE"
        reason = (
            f"Insufficient overlapping years ({years_compared} < min_years={min_years}) "
            f"for metric '{primary_metric}'."
        )
    else:
        if strict_majority:
            beats_majority = wins > (years_compared / 2.0)
        else:
            beats_majority = wins >= (years_compared / 2.0)

        if leak_alarm:
            decision = "FALLBACK_TO_BASELINE"
            reason = (
                f"LEAK_ALARM triggered ({'; '.join(leak_alarm_details)}). "
                "Blocking KEEP until leak audit completes."
            )
        elif beats_majority:
            decision = "KEEP"
            reason = (
                f"Model beat baseline on '{primary_metric}' in {wins}/{years_compared} years "
                f"(ties={ties}, losses={losses})."
            )
        else:
            decision = "FALLBACK_TO_BASELINE"
            reason = (
                f"Model beat baseline on '{primary_metric}' in only {wins}/{years_compared} years "
                f"(ties={ties}, losses={losses}); falling back to baseline."
            )

    return {
        "decision": decision,
        "beats_baseline_majority": bool(beats_majority),
        "leak_alarm": bool(leak_alarm),
        "leak_alarm_years": leak_alarm_years,
        "leak_alarm_details": leak_alarm_details,
        "primary_metric": primary_metric,
        "higher_is_better": bool(higher_is_better),
        "years_compared": int(years_compared),
        "years_model_won": int(wins),
        "years_baseline_won": int(losses),
        "years_tied": int(ties),
        "per_year": per_year,
        "reason": reason,
    }


def validate_oof_scores(
    df: pd.DataFrame,
    *,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
    require_unique_keys: bool = True,
    sealed_start: pd.Timestamp | str | None = None,
    check_sealed: bool = False,
) -> pd.DataFrame:
    """Validate OOF scores against SCORES_SCHEMA, XNYS purge gaps, duplicate keys, and sealed lock."""
    validate_scores(df, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
    if df.empty:
        return df.copy()
    if require_unique_keys:
        dup_mask = df.duplicated(subset=list(SCORE_KEY_COLUMNS), keep=False)
        if dup_mask.any():
            sample = df.loc[dup_mask, list(SCORE_KEY_COLUMNS)].head(5)
            raise ContractViolationError(
                f"[scores] Duplicate score keys detected for {list(SCORE_KEY_COLUMNS)}:\n{sample}"
            )
    if check_sealed or sealed_start is not None:
        splitter = ExpandingWalkForwardSplitter(sealed_start=sealed_start)
        splitter.check_sealed_access(df["run_time"], allow_sealed=False)
    return df.copy()


def save_scores(
    df: pd.DataFrame,
    path: Path | str,
    *,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
    require_unique_keys: bool = True,
) -> Path:
    """Validate scores (including OOF XNYS purge gap) and write Parquet using frozen SCORES_SCHEMA."""
    validated = validate_oof_scores(
        df,
        enforce_oof_gap=enforce_oof_gap,
        allow_live=allow_live,
        require_unique_keys=require_unique_keys,
    )
    return write_parquet(validated, Path(path), "scores")


def load_scores(
    path: Path | str,
    *,
    model_ids: Iterable[str] | None = None,
    output_names: Iterable[str] | None = None,
    start_time: pd.Timestamp | str | None = None,
    end_time: pd.Timestamp | str | None = None,
    enforce_oof_gap: bool = False,
    allow_live: bool = True,
) -> pd.DataFrame:
    """Load score Parquet file (or directory/glob) with optional filtering and deterministic sort."""
    df = read_parquet(Path(path), "scores")
    if df.empty:
        return pd.DataFrame(columns=list(SCORES_COLUMNS))
    if model_ids is not None:
        df = df.loc[df["model_id"].isin(list(model_ids))].copy()
    if output_names is not None:
        df = df.loc[df["output_name"].isin(list(output_names))].copy()
    if start_time is not None:
        st = _to_utc_ts(start_time)
        df = df.loc[df["run_time"] >= st].copy()
    if end_time is not None:
        et = _to_utc_ts(end_time)
        df = df.loc[df["run_time"] <= et].copy()
    if enforce_oof_gap:
        validate_scores(df, enforce_oof_gap=True, allow_live=allow_live)
    df = df.sort_values(list(SCORE_KEY_COLUMNS), kind="mergesort").reset_index(drop=True)
    return df


def aggregate_scores(
    paths: Sequence[Path | str],
    out_path: Path | str | None = None,
    *,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
    dedupe: bool = False,
) -> pd.DataFrame:
    """Load, concatenate, validate, and optionally persist multiple model score Parquet files."""
    frames: list[pd.DataFrame] = []
    for p in paths:
        part = load_scores(p, enforce_oof_gap=False, allow_live=True)
        if not part.empty:
            frames.append(part)
    if not frames:
        combined = pd.DataFrame(
            {
                "run_time": pd.Series(dtype="datetime64[ns, UTC]"),
                "model_id": pd.Series(dtype="object"),
                "output_name": pd.Series(dtype="object"),
                "asset_id": pd.Series(dtype="object"),
                "value": pd.Series(dtype="float64"),
                "missing_flag": pd.Series(dtype="int8"),
                "fold_id": pd.Series(dtype="object"),
                "trained_through": pd.Series(dtype="datetime64[ns, UTC]"),
            }
        )
    else:
        combined = pd.concat(frames, ignore_index=True)
        combined = combined.sort_values(
            [*SCORE_KEY_COLUMNS, "trained_through"], kind="mergesort"
        ).reset_index(drop=True)
        if dedupe:
            combined = combined.drop_duplicates(subset=list(SCORE_KEY_COLUMNS), keep="last").reset_index(
                drop=True
            )
    validated = validate_oof_scores(
        combined,
        enforce_oof_gap=enforce_oof_gap,
        allow_live=allow_live,
        require_unique_keys=True,
    )
    if out_path is not None:
        save_scores(
            validated,
            out_path,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
            require_unique_keys=True,
        )
    return validated


def score_tracker_predictions(
    scores_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    *,
    model_id: str,
    output_name: str,
    label_name: str,
    horizon_days: int | None = 5,
    include_missing_flagged: bool = False,
    k: int = 10,
    leak_alarm_threshold: float = 0.60,
    average_label_assets: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Join model predictions against realized labels and return yearly + overall scorecards."""
    sc = scores_df.loc[
        (scores_df["model_id"] == model_id) & (scores_df["output_name"] == output_name)
    ].copy()
    if not include_missing_flagged:
        sc = sc.loc[sc["missing_flag"] == 0].copy()

    lbl = labels_df.loc[labels_df["label_name"] == label_name].copy()
    if average_label_assets is not None:
        sub_lbl = lbl.loc[lbl["asset_id"].isin(list(average_label_assets))].dropna(subset=["value"])
        if sub_lbl.empty:
            merged = pd.DataFrame(columns=["run_time", "asset_id", "y_true", "y_pred"])
        else:
            agg_lbl = (
                sub_lbl.groupby("run_time", as_index=False)["value"]
                .mean()
                .rename(columns={"value": "y_true"})
            )
            merged = sc.rename(columns={"value": "y_pred"}).merge(agg_lbl, on="run_time", how="inner")
    else:
        lbl_r = lbl.rename(columns={"value": "y_true"})[["run_time", "asset_id", "y_true"]]
        merged = sc.rename(columns={"value": "y_pred"}).merge(
            lbl_r, on=["run_time", "asset_id"], how="inner"
        )

    merged = merged.dropna(subset=["y_true", "y_pred"]).sort_values("run_time").reset_index(drop=True)
    by_year = compute_yearly_metrics(
        merged,
        time_col="run_time",
        y_true_col="y_true",
        y_pred_col="y_pred",
        task="regression",
        k=k,
        horizon_days=horizon_days,
        leak_alarm_threshold=leak_alarm_threshold,
    )
    overall = compute_metrics_bundle(
        merged,
        y_true_col="y_true",
        y_pred_col="y_pred",
        task="regression",
        k=k,
        horizon_days=horizon_days,
        leak_alarm_threshold=leak_alarm_threshold,
    )
    return {
        "model_id": model_id,
        "output_name": output_name,
        "label_name": label_name,
        "n_joined": int(len(merged)),
        "overall": overall,
        "by_year": by_year,
        "yearly_table": yearly_metrics_table(by_year),
        "joined_df": merged,
    }
