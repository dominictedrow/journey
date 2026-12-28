"""Training entry points for Model X3 (Global health score — MAE).

Real-data training strictly calls ``src.lock.require_data_gate()`` as its very first line.
Smoke training runs strictly on CPU on tests/fake_data/.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from contracts.folds import ExpandingWalkForwardSplitter
from contracts.schemas import read_parquet
from src.lock import enforce_cpu_when_locked, require_data_gate
from src.models.x3.dataset import build_x3_dataset_from_tables
from src.models.x3.model import DEFAULT_X3_CONFIG_PATH, X3GlobalHealthModel, load_x3_config
from src.paths import DATA_CLEAN_DIR, DATA_LABELS_DIR, FAKE_DATA_DIR, MODELS_DIR


def train_real(
    *,
    config_path: Path | str = DEFAULT_X3_CONFIG_PATH,
    series_path: Path | str = DATA_CLEAN_DIR / "series.parquet",
    scores_path: Path | str = DATA_LABELS_DIR / "scores.parquet",
    out_dir: Path | str = MODELS_DIR / "x3",
    gate_path: Path | None = None,
    device: str = "cpu",
    min_train_years: int = 3,
) -> dict[str, float]:
    """Train Model X3 on real data behind the hard data gate lock."""
    require_data_gate(gate_path=gate_path)

    cfg = load_x3_config(config_path, tiny=False)
    series_df = read_parquet(series_path, "series")
    scores_df = read_parquet(scores_path, "scores") if Path(scores_path).is_file() else None

    macro_times = series_df.loc[series_df["asset_id"] == "MACRO", "known_time"]
    if macro_times.empty:
        raise ValueError("Real MACRO series rows missing for X3 training.")

    splitter = ExpandingWalkForwardSplitter(
        purge_gap_trading_days=int(cfg.get("purge_gap_trading_days", 10)),
        model_id="X3",
    )
    folds = splitter.split_yearly(macro_times, min_train_years=min_train_years, allow_sealed=False)
    if not folds:
        raise ValueError("Not enough usable non-sealed history to construct X3 walk-forward folds.")

    latest_fold = folds[-1]
    dataset = build_x3_dataset_from_tables(
        series_df,
        scores_df,
        cfg,
        max_run_time=latest_fold.train_end,
        enforce_p2_oof_gap=True,
    )
    dataset["trained_through"] = latest_fold.train_end

    model = X3GlobalHealthModel(config=cfg)
    metrics = model.fit(dataset, gate_path=gate_path, device=device)
    model.save(out_dir)
    return metrics


def train_smoke(
    *,
    config_path: Path | str = DEFAULT_X3_CONFIG_PATH,
    fake_data_dir: Path | str = FAKE_DATA_DIR,
    out_dir: Path | str | None = None,
    n_samples: int = 32,
    use_tiny: bool = True,
) -> tuple[X3GlobalHealthModel, dict[str, float]]:
    """Run a CPU-only smoke fit strictly on tests/fake_data/ without touching real data or GPUs."""
    enforce_cpu_when_locked("cpu")
    fake_dir = Path(fake_data_dir)
    cfg = load_x3_config(config_path, tiny=use_tiny)
    series_df = read_parquet(fake_dir / "series.parquet", "series")
    scores_df = read_parquet(fake_dir / "scores.parquet", "scores")
    dataset = build_x3_dataset_from_tables(
        series_df,
        scores_df,
        cfg,
        max_samples=n_samples,
        enforce_p2_oof_gap=True,
    )

    model = X3GlobalHealthModel(config=cfg)
    metrics = model.fit_smoke(dataset)
    if out_dir is not None:
        model.save(out_dir)
    return model, metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Model X3 (Global health score — MAE).")
    parser.add_argument("--config", type=Path, default=DEFAULT_X3_CONFIG_PATH)
    parser.add_argument("--smoke", action="store_true", help="Run CPU-only smoke test on fake data.")
    parser.add_argument("--fake-data-dir", type=Path, default=FAKE_DATA_DIR)
    parser.add_argument("--series-path", type=Path, default=DATA_CLEAN_DIR / "series.parquet")
    parser.add_argument("--scores-path", type=Path, default=DATA_LABELS_DIR / "scores.parquet")
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR / "x3")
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
        print(f"X3 smoke fit complete: {metrics}")
        return metrics

    require_data_gate()
    metrics = train_real(
        config_path=args.config,
        series_path=args.series_path,
        scores_path=args.scores_path,
        out_dir=args.out_dir,
        device=args.device,
    )
    print(f"X3 real training complete: {metrics}")
    return metrics


if __name__ == "__main__":
    main()
