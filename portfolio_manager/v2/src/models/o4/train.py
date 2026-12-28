"""Training entry points for Model O4 (Combined verdict — multi-head MLP).

Real-data training strictly calls ``src.lock.require_data_gate()`` as its very first line.
Fake-data smoke training runs strictly on CPU via ``train_smoke()`` or ``--smoke``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd

from contracts.folds import ExpandingWalkForwardSplitter
from contracts.schemas import read_parquet
from src.lock import enforce_cpu_when_locked, require_data_gate
from src.models.o4.dataset import (
    DEFAULT_O4_CONFIG_PATH,
    O4_UPSTREAM_MODELS,
    build_o4_dataset_from_real_tables,
    build_o4_smoke_dataset_from_fake_data,
    load_o4_config,
)
from src.models.o4.model import O4Model
from src.paths import DATA_LABELS_DIR, FAKE_DATA_DIR, MODELS_DIR, REPORTS_DIR


def train_real(
    *,
    config_path: Path | str = DEFAULT_O4_CONFIG_PATH,
    scores_path: Path | str = REPORTS_DIR / "scores.parquet",
    labels_path: Path | str = DATA_LABELS_DIR / "labels.parquet",
    out_dir: Path | str = MODELS_DIR / "o4",
    gate_path: Path | None = None,
    device: str = "cpu",
    min_train_years: int | None = None,
    asset_ids: list[str] | None = None,
) -> dict[str, float]:
    """Train Model O4 on real OOF O1/O2/O3 scores behind the hard data gate lock."""
    require_data_gate(gate_path=gate_path)

    cfg = load_o4_config(config_path, tiny=False)
    scores_df = read_parquet(scores_path, "scores")
    labels_df = read_parquet(labels_path, "labels")

    up_scores = scores_df.loc[scores_df["model_id"].isin(O4_UPSTREAM_MODELS)].copy()
    if up_scores.empty:
        raise ValueError(f"No upstream {O4_UPSTREAM_MODELS} scores found in {scores_path}.")

    run_times_all = pd.DatetimeIndex(sorted(up_scores["run_time"].unique()))
    splitter = ExpandingWalkForwardSplitter(
        purge_gap_trading_days=int(cfg.get("purge_gap_trading_days", 10)),
        model_id="O4",
    )
    min_yrs = int(
        min_train_years
        if min_train_years is not None
        else cfg.get("training", {}).get("min_train_years", 3)
    )
    folds = splitter.split_yearly(run_times_all, min_train_years=min_yrs, allow_sealed=False)
    if not folds:
        raise ValueError("Not enough usable non-sealed history to construct walk-forward folds for O4.")

    latest_fold = folds[-1]
    train_rts = [pd.Timestamp(rt).tz_convert("UTC") for rt in run_times_all if rt <= latest_fold.train_end]
    resolved_assets = (
        list(asset_ids)
        if asset_ids is not None
        else sorted(up_scores["asset_id"].astype(str).unique())
    )
    dataset = build_o4_dataset_from_real_tables(
        scores=up_scores,
        labels=labels_df,
        asset_ids=resolved_assets,
        run_times=train_rts,
        config=cfg,
        max_label_end_time=latest_fold.train_end,
        enforce_oof_gap=True,
    )
    dataset["trained_through"] = latest_fold.train_end

    model = O4Model(config=cfg)
    metrics = model.fit(dataset, gate_path=gate_path, device=device)
    model.save(out_dir)
    return metrics


def train_smoke(
    *,
    config_path: Path | str = DEFAULT_O4_CONFIG_PATH,
    fake_data_dir: Path | str = FAKE_DATA_DIR,
    out_dir: Path | str | None = None,
    n_samples: int = 32,
    use_tiny: bool = True,
) -> tuple[O4Model, dict[str, float]]:
    """Run a CPU-only smoke fit strictly on tests/fake_data/scores.parquet (O1/O2/O3 only)."""
    enforce_cpu_when_locked("cpu")
    fake_dir = Path(fake_data_dir)
    cfg = load_o4_config(config_path, tiny=use_tiny)
    scores_df = read_parquet(fake_dir / "scores.parquet", "scores")

    dataset = build_o4_smoke_dataset_from_fake_data(
        scores=scores_df,
        config=cfg,
        n_samples=n_samples,
        seed=int(cfg.get("smoke_training", {}).get("seed", 42)),
    )
    model = O4Model(config=cfg)
    metrics = model.fit_smoke(dataset)
    if out_dir is not None:
        model.save(out_dir)
    return model, metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Model O4 (Combined verdict multi-head MLP).")
    parser.add_argument("--config", type=Path, default=DEFAULT_O4_CONFIG_PATH, help="Path to o4.yaml.")
    parser.add_argument("--smoke", action="store_true", help="Run CPU-only smoke test on fake data.")
    parser.add_argument("--fake-data-dir", type=Path, default=FAKE_DATA_DIR, help="Fake data directory.")
    parser.add_argument("--scores-path", type=Path, default=REPORTS_DIR / "scores.parquet")
    parser.add_argument("--labels-path", type=Path, default=DATA_LABELS_DIR / "labels.parquet")
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR / "o4")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--n-samples", type=int, default=32)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    args = build_arg_parser().parse_args(argv)
    if args.smoke:
        _, metrics = train_smoke(
            config_path=args.config,
            fake_data_dir=args.fake_data_dir,
            out_dir=args.out_dir,
            n_samples=args.n_samples,
            use_tiny=True,
        )
        print(f"O4 smoke fit complete: {metrics}")
        return metrics

    require_data_gate()
    metrics = train_real(
        config_path=args.config,
        scores_path=args.scores_path,
        labels_path=args.labels_path,
        out_dir=args.out_dir,
        device=args.device,
    )
    print(f"O4 real training complete: {metrics}")
    return metrics


if __name__ == "__main__":
    main()
