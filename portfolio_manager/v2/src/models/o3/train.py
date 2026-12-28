"""Training entry points for Model O3 (CoFinDiff conditional diffusion).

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
from src.models.o3.dataset import (
    DEFAULT_O3_CONFIG_PATH,
    build_o3_dataset_from_real_tables,
    build_o3_smoke_dataset_from_fake_data,
    load_o3_config,
)
from src.models.o3.model import O3DiffusionModel
from src.paths import DATA_CLEAN_DIR, FAKE_DATA_DIR, MODELS_DIR


def train_real(
    *,
    config_path: Path | str = DEFAULT_O3_CONFIG_PATH,
    series_path: Path | str = DATA_CLEAN_DIR / "series.parquet",
    order_book_path: Path | str = DATA_CLEAN_DIR / "order_book.parquet",
    scores_path: Path | str = DATA_CLEAN_DIR / "scores.parquet",
    out_dir: Path | str = MODELS_DIR / "o3",
    gate_path: Path | None = None,
    device: str = "cpu",
    min_train_years: int | None = None,
    asset_ids: list[str] | None = None,
) -> dict[str, float]:
    """Train Model O3 on real data behind the hard data gate lock."""
    require_data_gate(gate_path=gate_path)

    cfg = load_o3_config(config_path, tiny=False)
    series_df = read_parquet(series_path, "series")
    ob_df = read_parquet(order_book_path, "order_book")
    scores_df = read_parquet(scores_path, "scores")

    run_times_all = pd.DatetimeIndex(sorted(scores_df["run_time"].unique()))
    splitter = ExpandingWalkForwardSplitter(
        purge_gap_trading_days=int(cfg.get("purge_gap_trading_days", 10)),
        model_id="O3",
    )
    min_yrs = int(min_train_years if min_train_years is not None else cfg.get("training", {}).get("min_train_years", 3))
    folds = splitter.split_yearly(run_times_all, min_train_years=min_yrs, allow_sealed=False)
    if not folds:
        raise ValueError("Not enough usable non-sealed history to construct expanding walk-forward folds for O3.")

    latest_fold = folds[-1]
    train_rts = [pd.Timestamp(rt).tz_convert("UTC") for rt in run_times_all if rt <= latest_fold.train_end]
    resolved_assets = (
        list(asset_ids)
        if asset_ids is not None
        else sorted(set(series_df["asset_id"].astype(str)) - {"MACRO"})
    )
    dataset = build_o3_dataset_from_real_tables(
        series=series_df,
        order_book=ob_df,
        scores=scores_df,
        asset_ids=resolved_assets,
        run_times=train_rts,
        config=cfg,
        max_label_end_time=latest_fold.train_end,
    )
    dataset["trained_through"] = latest_fold.train_end

    model = O3DiffusionModel(config=cfg)
    metrics = model.fit(dataset, gate_path=gate_path, device=device)
    model.save(out_dir)
    return metrics


def train_smoke(
    *,
    config_path: Path | str = DEFAULT_O3_CONFIG_PATH,
    fake_data_dir: Path | str = FAKE_DATA_DIR,
    out_dir: Path | str | None = None,
    n_samples: int = 32,
    use_tiny: bool = True,
) -> tuple[O3DiffusionModel, dict[str, float]]:
    """Run a CPU-only smoke fit strictly on tests/fake_data/ without touching real data or GPUs."""
    enforce_cpu_when_locked("cpu")
    fake_dir = Path(fake_data_dir)
    cfg = load_o3_config(config_path, tiny=use_tiny)
    series_df = read_parquet(fake_dir / "series.parquet", "series")
    ob_df = read_parquet(fake_dir / "order_book.parquet", "order_book")
    scores_df = read_parquet(fake_dir / "scores.parquet", "scores")

    dataset = build_o3_smoke_dataset_from_fake_data(
        series=series_df,
        order_book=ob_df,
        scores=scores_df,
        config=cfg,
        n_samples=n_samples,
        seed=int(cfg.get("smoke_training", {}).get("seed", 42)),
    )
    model = O3DiffusionModel(config=cfg)
    metrics = model.fit_smoke(dataset)
    if out_dir is not None:
        model.save(out_dir)
    return model, metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Model O3 (CoFinDiff conditional diffusion).")
    parser.add_argument("--config", type=Path, default=DEFAULT_O3_CONFIG_PATH, help="Path to o3.yaml.")
    parser.add_argument("--smoke", action="store_true", help="Run CPU-only smoke test on fake data.")
    parser.add_argument("--fake-data-dir", type=Path, default=FAKE_DATA_DIR, help="Fake data directory.")
    parser.add_argument("--series-path", type=Path, default=DATA_CLEAN_DIR / "series.parquet")
    parser.add_argument("--order-book-path", type=Path, default=DATA_CLEAN_DIR / "order_book.parquet")
    parser.add_argument("--scores-path", type=Path, default=DATA_CLEAN_DIR / "scores.parquet")
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR / "o3")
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
        print(f"O3 smoke fit complete: {metrics}")
        return metrics

    require_data_gate()
    metrics = train_real(
        config_path=args.config,
        series_path=args.series_path,
        order_book_path=args.order_book_path,
        scores_path=args.scores_path,
        out_dir=args.out_dir,
        device=args.device,
    )
    print(f"O3 real training complete: {metrics}")
    return metrics


if __name__ == "__main__":
    main()
