"""Training entry points for Model X1 (Crypto risk score — TabPFN / context_attn).

Real-data training strictly calls ``src.lock.require_data_gate()`` as its very first line
and enforces X1's 20-trading-day XNYS purge gap in ExpandingWalkForwardSplitter.
Smoke training runs strictly on CPU on tests/fake_data/ with zero HuggingFace downloads.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from contracts.folds import ExpandingWalkForwardSplitter
from contracts.schemas import read_parquet
from src.lock import enforce_cpu_when_locked, require_data_gate
from src.models.x1.dataset import build_btc_20d_scaled_labels, build_x1_dataset_from_tables
from src.models.x1.model import DEFAULT_X1_CONFIG_PATH, X1CryptoRiskModel, load_x1_config
from src.paths import DATA_CLEAN_DIR, DATA_LABELS_DIR, FAKE_DATA_DIR, MODELS_DIR


def train_real(
    *,
    config_path: Path | str = DEFAULT_X1_CONFIG_PATH,
    series_path: Path | str = DATA_CLEAN_DIR / "series.parquet",
    labels_path: Path | str = DATA_LABELS_DIR / "labels.parquet",
    out_dir: Path | str = MODELS_DIR / "x1",
    gate_path: Path | None = None,
    device: str = "cpu",
    min_train_years: int = 3,
) -> dict[str, float]:
    """Train Model X1 on real data behind the hard data gate lock with 20-session purge gap."""
    require_data_gate(gate_path=gate_path)

    cfg = load_x1_config(config_path, tiny=False)
    series_df = read_parquet(series_path, "series")
    labels_df = read_parquet(labels_path, "labels")

    asset_id = str(cfg.get("asset_id", "BTC/USD"))
    label_name = str(cfg.get("label_name", "scaled_20d_return"))
    x1_labels = labels_df.loc[
        (labels_df["asset_id"] == asset_id) & (labels_df["label_name"] == label_name)
    ]
    if x1_labels.empty:
        raise ValueError(f"Real labels missing for asset_id='{asset_id}', label_name='{label_name}'.")

    splitter = ExpandingWalkForwardSplitter(
        purge_gap_trading_days=int(cfg.get("purge_gap_trading_days", 20)),
        model_id="X1",
    )
    folds = splitter.split_yearly(x1_labels["run_time"], min_train_years=min_train_years, allow_sealed=False)
    if not folds:
        raise ValueError("Not enough usable non-sealed history to construct X1 20-day purged walk-forward folds.")

    latest_fold = folds[-1]
    train_labels = x1_labels.loc[x1_labels["label_end_time"] <= latest_fold.train_end].copy()
    dataset = build_x1_dataset_from_tables(
        series_df,
        train_labels,
        cfg,
        max_label_end_time=latest_fold.train_end,
        allow_synthetic_btc_labels=False,
    )
    dataset["trained_through"] = latest_fold.train_end

    model = X1CryptoRiskModel(config=cfg)
    metrics = model.fit(dataset, gate_path=gate_path, device=device)
    model.save(out_dir)
    return metrics


def train_smoke(
    *,
    config_path: Path | str = DEFAULT_X1_CONFIG_PATH,
    fake_data_dir: Path | str = FAKE_DATA_DIR,
    out_dir: Path | str | None = None,
    n_samples: int = 32,
    use_tiny: bool = True,
) -> tuple[X1CryptoRiskModel, dict[str, float]]:
    """Run a CPU-only smoke fit on tests/fake_data/ using the offline context_attn backend."""
    enforce_cpu_when_locked("cpu")
    fake_dir = Path(fake_data_dir)
    cfg = load_x1_config(config_path, tiny=use_tiny)
    cfg["backend"] = "context_attn"
    series_df = read_parquet(fake_dir / "series.parquet", "series")
    labels_df = read_parquet(fake_dir / "labels.parquet", "labels")

    # Build causal BTC 20d scaled labels from fake series when labels.parquet omits them
    if labels_df.loc[labels_df["label_name"] == str(cfg.get("label_name", "scaled_20d_return"))].empty:
        synth_labels = build_btc_20d_scaled_labels(
            series_df,
            asset_id=str(cfg.get("asset_id", "BTC/USD")),
            label_name=str(cfg.get("label_name", "scaled_20d_return")),
            horizon_sessions=int(cfg.get("purge_gap_trading_days", 20)),
        )
        dataset = build_x1_dataset_from_tables(
            series_df,
            synth_labels,
            cfg,
            max_samples=n_samples,
            allow_synthetic_btc_labels=False,
        )
    else:
        dataset = build_x1_dataset_from_tables(
            series_df,
            labels_df,
            cfg,
            max_samples=n_samples,
            allow_synthetic_btc_labels=True,
        )

    model = X1CryptoRiskModel(config=cfg)
    metrics = model.fit_smoke(dataset)
    if out_dir is not None:
        model.save(out_dir)
    return model, metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Model X1 (Crypto risk score — TabPFN).")
    parser.add_argument("--config", type=Path, default=DEFAULT_X1_CONFIG_PATH)
    parser.add_argument("--smoke", action="store_true", help="Run CPU-only smoke test on fake data.")
    parser.add_argument("--fake-data-dir", type=Path, default=FAKE_DATA_DIR)
    parser.add_argument("--series-path", type=Path, default=DATA_CLEAN_DIR / "series.parquet")
    parser.add_argument("--labels-path", type=Path, default=DATA_LABELS_DIR / "labels.parquet")
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR / "x1")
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
        print(f"X1 smoke fit complete: {metrics}")
        return metrics

    require_data_gate()
    metrics = train_real(
        config_path=args.config,
        series_path=args.series_path,
        labels_path=args.labels_path,
        out_dir=args.out_dir,
        device=args.device,
    )
    print(f"X1 real training complete: {metrics}")
    return metrics


if __name__ == "__main__":
    main()
