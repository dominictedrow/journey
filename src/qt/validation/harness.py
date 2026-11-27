"""Walk-forward harness and run report (component doc §5.1, §6, §8).

A model is any object with ``fit(train: DataFrame) -> None`` and ``predict(test: DataFrame) ->
ndarray`` of shape (n, 3): probabilities for (-1, 0, +1). The score used for IC and the backtest is
P(up) - P(down).

The panel is one row per (asset, decision date) with at least the columns ``decision``, ``known``,
``asset``, ``asset_class``, ``label`` and ``excess_ret``. Each class is scored on its own, then
pooled (default 6).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from qt.common.config import ValidationCfg
from qt.validation import metrics
from qt.validation.holdout import check_scoring
from qt.validation.splits import Fold, build_oof, walk_forward

REQUIRED = ("decision", "known", "asset", "asset_class", "label", "excess_ret")


class Model(Protocol):
    def fit(self, train: pd.DataFrame) -> None: ...
    def predict(self, test: pd.DataFrame) -> np.ndarray: ...


@dataclass
class RunResult:
    oof: np.ndarray  # (n_rows, 3), NaN where never tested
    folds: pd.DataFrame  # one row per fold
    daily_ic: pd.DataFrame  # date, asset_class, ic, n_assets
    summary: dict[str, dict[str, float]]  # per class + "pooled"
    calibration: pd.DataFrame
    extras: dict[str, object] = field(default_factory=dict)


def score_of(proba: np.ndarray) -> np.ndarray:
    return proba[:, 2] - proba[:, 0]


def _scored(
    panel: pd.DataFrame, proba: np.ndarray, cfg: ValidationCfg, lag: int
) -> dict[str, float]:
    y = panel["label"].to_numpy().astype(int)
    ic = metrics.daily_rank_ic(panel["decision"], score_of(proba), panel["excess_ret"])
    s = metrics.ic_summary(ic["ic"], lag, cfg.keep_bar)
    cal = metrics.calibration_table(y, proba[:, 2], cfg.calibration_bins)
    return {
        "n": float(len(panel)),
        "log_loss": metrics.log_loss(y, proba),
        "brier": metrics.brier(y, proba),
        "ece": metrics.ece(cal),
        "mean_ic": s.mean_ic,
        "nw_t": s.nw_t,
        "ic_days": float(s.n_days),
        "keep": float(s.keep),
    }


def run_walk_forward(panel: pd.DataFrame, model_factory, cfg: ValidationCfg) -> RunResult:
    """Train a fresh model per fold, predict its test block, and score the out-of-fold set."""
    missing = [c for c in REQUIRED if c not in panel.columns]
    if missing:
        raise ValueError(f"panel is missing columns {missing}")
    panel = panel.reset_index(drop=True)
    folds: list[Fold] = list(walk_forward(panel["decision"], panel["known"], cfg))
    if not folds:
        raise ValueError("no walk-forward folds for this panel and config")
    preds, rows = [], []
    for f in folds:
        model: Model = model_factory()
        model.fit(panel.iloc[f.train_idx])
        p = np.asarray(model.predict(panel.iloc[f.test_idx]), dtype=float)
        preds.append(p)
        test = panel.iloc[f.test_idx]
        rows.append(
            {
                "fold": f.id,
                "test_start": str(f.test_blocks[0][0]),
                "test_end": str(f.test_blocks[0][1]),
                "n_train": len(f.train_idx),
                "n_test": len(f.test_idx),
                **_scored(test, p, cfg, max(cfg.nw_lag.values())),
            }
        )
    oof = build_oof(folds, preds, len(panel), panel["decision"], cfg)
    tested = ~np.isnan(oof).any(axis=1)
    check_scoring(panel.loc[tested, "decision"], cfg.holdout)
    scored = panel[tested]
    proba = oof[tested]
    summary: dict[str, dict[str, float]] = {}
    ics = []
    for cls, g in scored.groupby("asset_class", sort=True):
        m = (scored["asset_class"] == cls).to_numpy()
        summary[str(cls)] = _scored(g, proba[m], cfg, cfg.nw_lag[str(cls)])
        ic = metrics.daily_rank_ic(g["decision"], score_of(proba[m]), g["excess_ret"])
        ics.append(ic.assign(asset_class=cls))
    summary["pooled"] = _scored(scored, proba, cfg, max(cfg.nw_lag.values()))
    y = scored["label"].to_numpy().astype(int)
    cal = metrics.calibration_table(y, proba[:, 2], cfg.calibration_bins)
    daily = pd.concat(ics, ignore_index=True) if ics else pd.DataFrame()
    return RunResult(oof, pd.DataFrame(rows), daily, summary, cal)


def leak_flags(feature_ic: dict[str, float], cfg: ValidationCfg) -> list[str]:
    """Features whose out-of-sample IC is too good to be skill: treat as leakage (§10)."""
    return sorted(
        k for k, v in feature_ic.items() if np.isfinite(v) and abs(v) > cfg.leak_ic_ceiling
    )


# ---------------------------------------------------------------- report (Q7)
def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append(
            "| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |"
        )
    return "\n".join(out)


def write_report(
    result: RunResult,
    run_dir: Path,
    run_id: str,
    cfg: ValidationCfg,
    config_hash: str,
    backtests: pd.DataFrame | None = None,
) -> Path:
    """``reports/validation/<run_id>/``: summary.md, folds.csv, daily_ic.csv."""
    run_dir.mkdir(parents=True, exist_ok=True)
    result.folds.to_csv(run_dir / "folds.csv", index=False)
    result.daily_ic.to_csv(run_dir / "daily_ic.csv", index=False)
    summ = pd.DataFrame(result.summary).T.reset_index(names="class")
    lines = [
        f"# Validation run {run_id}",
        "",
        f"- Config hash: `{config_hash}`",
        f"- Scheme: walk-forward, first train end {cfg.walk_forward.first_train_end}, "
        f"{cfg.walk_forward.test_block_months}-month test blocks, {len(result.folds)} folds",
        f"- Sealed holdout from {cfg.holdout.start} (unlock={cfg.holdout.unlock})",
        f"- Keep bar: mean IC > {cfg.keep_bar.min_mean_ic}, Newey-West t > {cfg.keep_bar.min_nw_t}",
        "",
        "## Overall (out-of-fold)",
        _md_table(summ),
        "",
        "## Per fold",
        _md_table(result.folds),
        "",
        "## Calibration of P(up)",
        _md_table(result.calibration),
    ]
    if backtests is not None:
        lines += ["", "## Signal backtest (after costs)", _md_table(backtests)]
    verdict = {k: ("KEEP" if v["keep"] else "drop") for k, v in result.summary.items()}
    lines += ["", "## Verdict", ", ".join(f"{k}: **{v}**" for k, v in verdict.items()), ""]
    p = run_dir / "summary.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p
