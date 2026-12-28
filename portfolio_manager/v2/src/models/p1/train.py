"""Training entry points for Model P1 (TimeXer).

Real-data training strictly calls ``src.lock.require_data_gate()`` as its very first line.
Fake-data smoke training runs strictly on CPU via ``train_smoke()`` or ``--smoke``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from contracts.folds import ExpandingWalkForwardSplitter
from contracts.schemas import read_parquet
from src.lock import enforce_cpu_when_locked, require_data_gate
from src.models.p1.dataset import build_p1_dataset_from_tables
from src.models.p1.model import DEFAULT_P1_CONFIG_PATH, P1TimeXerModel, load_p1_config
from src.paths import DATA_CLEAN_DIR, DATA_LABELS_DIR, FAKE_DATA_DIR, MODELS_DIR


def train_real(
    *,
    config_path: Path | str = DEFAULT_P1_CONFIG_PATH,
    series_path: Path | str = DATA_CLEAN_DIR / "series.parquet",
    labels_path: Path | str = DATA_LABELS_DIR / "labels.parquet",
    out_dir: Path | str = MODELS_DIR / "p1",
    gate_path: Path | None = None,
    device: str = "cpu",
    min_train_years: int = 3,
) -> dict[str, float]:
    """Train Model P1 on real data behind the hard data gate lock."""
    require_data_gate(gate_path=gate_path)

    cfg = load_p1_config(config_path, tiny=False)
    series_df = read_parquet(series_path, "series")
    labels_df = read_parquet(labels_path, "labels")

    asset_id = str(cfg.get("asset_id", "SPY"))
    label_name = str(cfg.get("label_name", "scaled_5d_return"))
    spy_labels = labels_df.loc[
        (labels_df["asset_id"] == asset_id) & (labels_df["label_name"] == label_name)
    ]
    splitter = ExpandingWalkForwardSplitter(
        purge_gap_trading_days=int(cfg.get("purge_gap_trading_days", 10)),
        model_id="P1",
    )
    folds = splitter.split_yearly(spy_labels["run_time"], min_train_years=min_train_years, allow_sealed=False)
    if not folds:
        raise ValueError("Not enough usable non-sealed history to construct expanding walk-forward folds.")

    latest_fold = folds[-1]
    train_labels = spy_labels.loc[spy_labels["label_end_time"] <= latest_fold.train_end].copy()
    dataset = build_p1_dataset_from_tables(
        series_df,
        train_labels,
        cfg,
        max_label_end_time=latest_fold.train_end,
    )
    dataset["trained_through"] = latest_fold.train_end

    model = P1TimeXerModel(config=cfg)
    metrics = model.fit(dataset, gate_path=gate_path, device=device)
    model.save(out_dir)
    return metrics


def train_smoke(
    *,
    config_path: Path | str = DEFAULT_P1_CONFIG_PATH,
    fake_data_dir: Path | str = FAKE_DATA_DIR,
    out_dir: Path | str | None = None,
    n_samples: int = 32,
    use_tiny: bool = True,
) -> tuple[P1TimeXerModel, dict[str, float]]:
    """Run a CPU-only smoke fit strictly on tests/fake_data/ without touching real data or GPUs."""
    enforce_cpu_when_locked("cpu")
    fake_dir = Path(fake_data_dir)
    cfg = load_p1_config(config_path, tiny=use_tiny)
    series_df = read_parquet(fake_dir / "series.parquet", "series")
    labels_df = read_parquet(fake_dir / "labels.parquet", "labels")

    dataset = build_p1_dataset_from_tables(series_df, labels_df, cfg, max_samples=n_samples)
    model = P1TimeXerModel(config=cfg)
    metrics = model.fit_smoke(dataset)
    if out_dir is not None:
        model.save(out_dir)
    return model, metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Model P1 (S&P tracker — TimeXer).")
    parser.add_argument("--config", type=Path, default=DEFAULT_P1_CONFIG_PATH, help="Path to p1.yaml.")
    parser.add_argument("--smoke", action="store_true", help="Run CPU-only smoke test on fake data.")
    parser.add_argument("--fake-data-dir", type=Path, default=FAKE_DATA_DIR, help="Fake data directory.")
    parser.add_argument("--series-path", type=Path, default=DATA_CLEAN_DIR / "series.parquet")
    parser.add_argument("--labels-path", type=Path, default=DATA_LABELS_DIR / "labels.parquet")
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR / "p1")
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
        print(f"P1 smoke fit complete: {metrics}")
        return metrics

    require_data_gate()
    metrics = train_real(
        config_path=args.config,
        series_path=args.series_path,
        labels_path=args.labels_path,
        out_dir=args.out_dir,
        device=args.device,
    )
    print(f"P1 real training complete: {metrics}")
    return metrics


if __name__ == "__main__":
    main()
