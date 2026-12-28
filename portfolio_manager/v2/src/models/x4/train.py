"""Training entry points for Model X4 (GDP projection — MIDAS regression).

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
from src.models.x4.dataset import X4_ECONOMIES, build_gdp_target_labels, build_x4_dataset_from_tables
from src.models.x4.model import DEFAULT_X4_CONFIG_PATH, X4GDPProjectionModel, load_x4_config
from src.paths import DATA_CLEAN_DIR, DATA_LABELS_DIR, FAKE_DATA_DIR, MODELS_DIR


def train_real(
    *,
    config_path: Path | str = DEFAULT_X4_CONFIG_PATH,
    series_path: Path | str = DATA_CLEAN_DIR / "series.parquet",
    scores_path: Path | str = DATA_LABELS_DIR / "scores.parquet",
    labels_path: Path | str = DATA_LABELS_DIR / "labels.parquet",
    out_dir: Path | str = MODELS_DIR / "x4",
    gate_path: Path | None = None,
    device: str = "cpu",
    min_train_years: int = 3,
) -> dict[str, float]:
    """Train Model X4 on real data behind the hard data gate lock."""
    require_data_gate(gate_path=gate_path)

    cfg = load_x4_config(config_path, tiny=False)
    series_df = read_parquet(series_path, "series")
    scores_df = read_parquet(scores_path, "scores") if Path(scores_path).is_file() else None
    labels_df = read_parquet(labels_path, "labels")

    economies = tuple(cfg.get("economies", X4_ECONOMIES))
    label_name = str(cfg.get("label_name", "gdp_first_pub"))
    gdp_labels = labels_df.loc[
        labels_df["asset_id"].isin(economies) & (labels_df["label_name"] == label_name)
    ]
    if gdp_labels.empty:
        raise ValueError(f"Real GDP labels missing for label_name='{label_name}'.")

    splitter = ExpandingWalkForwardSplitter(
        purge_gap_trading_days=int(cfg.get("purge_gap_trading_days", 10)),
        model_id="X4",
    )
    folds = splitter.split_yearly(gdp_labels["run_time"], min_train_years=min_train_years, allow_sealed=False)
    if not folds:
        raise ValueError("Not enough usable non-sealed history to construct X4 walk-forward folds.")

    latest_fold = folds[-1]
    train_labels = gdp_labels.loc[gdp_labels["label_end_time"] <= latest_fold.train_end].copy()
    dataset = build_x4_dataset_from_tables(
        series_df,
        scores_df,
        train_labels,
        cfg,
        max_label_end_time=latest_fold.train_end,
        allow_synthetic_gdp_labels=False,
        enforce_x3_oof_gap=True,
    )
    dataset["trained_through"] = latest_fold.train_end

    model = X4GDPProjectionModel(config=cfg)
    metrics = model.fit(dataset, gate_path=gate_path, device=device)
    model.save(out_dir)
    return metrics


def train_smoke(
    *,
    config_path: Path | str = DEFAULT_X4_CONFIG_PATH,
    fake_data_dir: Path | str = FAKE_DATA_DIR,
    out_dir: Path | str | None = None,
    n_samples: int = 32,
    use_tiny: bool = True,
) -> tuple[X4GDPProjectionModel, dict[str, float]]:
    """Run a CPU-only smoke fit strictly on tests/fake_data/ without touching real data or GPUs."""
    enforce_cpu_when_locked("cpu")
    fake_dir = Path(fake_data_dir)
    cfg = load_x4_config(config_path, tiny=use_tiny)
    series_df = read_parquet(fake_dir / "series.parquet", "series")
    scores_df = read_parquet(fake_dir / "scores.parquet", "scores")
    labels_df = read_parquet(fake_dir / "labels.parquet", "labels")

    label_name = str(cfg.get("label_name", "gdp_first_pub"))
    economies = tuple(cfg.get("economies", X4_ECONOMIES))
    if labels_df.loc[labels_df["label_name"] == label_name].empty:
        synth_labels = build_gdp_target_labels(series_df, economies=economies, gdp_field=label_name)
        dataset = build_x4_dataset_from_tables(
            series_df,
            scores_df,
            synth_labels,
            cfg,
            max_samples=n_samples,
            allow_synthetic_gdp_labels=False,
            enforce_x3_oof_gap=True,
        )
    else:
        dataset = build_x4_dataset_from_tables(
            series_df,
            scores_df,
            labels_df,
            cfg,
            max_samples=n_samples,
            allow_synthetic_gdp_labels=True,
            enforce_x3_oof_gap=True,
        )

    model = X4GDPProjectionModel(config=cfg)
    metrics = model.fit_smoke(dataset)
    if out_dir is not None:
        model.save(out_dir)
    return model, metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Model X4 (GDP projection — MIDAS).")
    parser.add_argument("--config", type=Path, default=DEFAULT_X4_CONFIG_PATH)
    parser.add_argument("--smoke", action="store_true", help="Run CPU-only smoke test on fake data.")
    parser.add_argument("--fake-data-dir", type=Path, default=FAKE_DATA_DIR)
    parser.add_argument("--series-path", type=Path, default=DATA_CLEAN_DIR / "series.parquet")
    parser.add_argument("--scores-path", type=Path, default=DATA_LABELS_DIR / "scores.parquet")
    parser.add_argument("--labels-path", type=Path, default=DATA_LABELS_DIR / "labels.parquet")
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR / "x4")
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
        print(f"X4 smoke fit complete: {metrics}")
        return metrics

    require_data_gate()
    metrics = train_real(
        config_path=args.config,
        series_path=args.series_path,
        scores_path=args.scores_path,
        labels_path=args.labels_path,
        out_dir=args.out_dir,
        device=args.device,
    )
    print(f"X4 real training complete: {metrics}")
    return metrics


if __name__ == "__main__":
    main()
