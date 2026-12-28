"""Training entry points for Model F1 (Asset decision — LightGBM ranker).

Real-data training strictly calls ``src.lock.require_data_gate()`` as its very first line
and enforces F1's 10-trading-day XNYS purge gap in ExpandingWalkForwardSplitter.
Smoke training runs strictly on CPU on tests/fake_data/.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from contracts.folds import ExpandingWalkForwardSplitter
from contracts.schemas import read_parquet
from src.lock import enforce_cpu_when_locked, require_data_gate
from src.models.f1.dataset import (
    DEFAULT_F1_CONFIG_PATH,
    build_f1_dataset_from_tables,
    load_f1_config,
)
from src.models.f1.model import F1AssetDecisionModel
from src.paths import DATA_CLEAN_DIR, DATA_LABELS_DIR, FAKE_DATA_DIR, MODELS_DIR

DEFAULT_MEMBERSHIP_PATH = DATA_CLEAN_DIR / "d12_sp500_membership" / "membership_intervals.parquet"
DEFAULT_SCORES_PATH = DATA_CLEAN_DIR / "scores.parquet"


def train_real(
    *,
    config_path: Path | str = DEFAULT_F1_CONFIG_PATH,
    series_path: Path | str = DATA_CLEAN_DIR / "series.parquet",
    scores_path: Path | str = DEFAULT_SCORES_PATH,
    labels_path: Path | str = DATA_LABELS_DIR / "labels.parquet",
    membership_path: Path | str = DEFAULT_MEMBERSHIP_PATH,
    out_dir: Path | str = MODELS_DIR / "f1",
    gate_path: Path | None = None,
    device: str = "cpu",
    min_train_years: int = 3,
) -> dict[str, float]:
    """Train Model F1 on real data behind the hard data gate lock with 10-session purge gap."""
    require_data_gate(gate_path=gate_path)

    cfg = load_f1_config(config_path, tiny=False)
    series_df = read_parquet(series_path, "series")
    scores_df = read_parquet(scores_path, "scores")
    labels_df = read_parquet(labels_path, "labels")
    mem_p = Path(membership_path)
    membership_df = read_parquet(mem_p) if mem_p.is_file() else None

    splitter = ExpandingWalkForwardSplitter(
        purge_gap_trading_days=int(cfg.get("purge_gap_trading_days", 10)),
        model_id="F1",
    )
    folds = splitter.split_yearly(labels_df["run_time"], min_train_years=min_train_years, allow_sealed=False)
    if not folds:
        raise ValueError("Not enough usable non-sealed history to construct F1 10-day purged walk-forward folds.")

    latest_fold = folds[-1]
    train_labels = labels_df.loc[labels_df["label_end_time"] <= latest_fold.train_end].copy()
    dataset = build_f1_dataset_from_tables(
        series_df,
        scores_df,
        train_labels,
        membership_df=membership_df,
        config=cfg,
        max_label_end_time=latest_fold.train_end,
        allow_missing_membership=False,
        enforce_oof_gap=True,
        allow_live=False,
    )
    dataset["trained_through"] = latest_fold.train_end

    model = F1AssetDecisionModel(config=cfg)
    metrics = model.fit(dataset, gate_path=gate_path, device=device)
    model.save(out_dir)
    return metrics


def train_smoke(
    *,
    config_path: Path | str = DEFAULT_F1_CONFIG_PATH,
    fake_data_dir: Path | str = FAKE_DATA_DIR,
    out_dir: Path | str | None = None,
    n_run_times: int = 32,
    use_tiny: bool = True,
) -> tuple[F1AssetDecisionModel, dict[str, float]]:
    """Run a CPU-only smoke fit on tests/fake_data/."""
    enforce_cpu_when_locked("cpu")
    fake_dir = Path(fake_data_dir)
    cfg = load_f1_config(config_path, tiny=use_tiny)
    series_df = read_parquet(fake_dir / "series.parquet", "series")
    scores_df = read_parquet(fake_dir / "scores.parquet", "scores")
    labels_df = read_parquet(fake_dir / "labels.parquet", "labels")

    dataset = build_f1_dataset_from_tables(
        series_df,
        scores_df,
        labels_df,
        membership_df=None,
        config=cfg,
        max_run_times=n_run_times,
        allow_missing_membership=True,
        enforce_oof_gap=True,
        allow_live=False,
    )
    model = F1AssetDecisionModel(config=cfg)
    metrics = model.fit_smoke(dataset)
    if out_dir is not None:
        model.save(out_dir)
    return model, metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Model F1 (Asset decision — LightGBM ranker).")
    parser.add_argument("--config", type=Path, default=DEFAULT_F1_CONFIG_PATH)
    parser.add_argument("--smoke", action="store_true", help="Run CPU-only smoke test on fake data.")
    parser.add_argument("--fake-data-dir", type=Path, default=FAKE_DATA_DIR)
    parser.add_argument("--series-path", type=Path, default=DATA_CLEAN_DIR / "series.parquet")
    parser.add_argument("--scores-path", type=Path, default=DEFAULT_SCORES_PATH)
    parser.add_argument("--labels-path", type=Path, default=DATA_LABELS_DIR / "labels.parquet")
    parser.add_argument("--membership-path", type=Path, default=DEFAULT_MEMBERSHIP_PATH)
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR / "f1")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--n-run-times", type=int, default=32)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    args = build_arg_parser().parse_args(argv)
    if args.smoke:
        _, metrics = train_smoke(
            config_path=args.config,
            fake_data_dir=args.fake_data_dir,
            out_dir=args.out_dir,
            n_run_times=args.n_run_times,
            use_tiny=True,
        )
        print(f"F1 smoke fit complete: {metrics}")
        return metrics

    require_data_gate()
    metrics = train_real(
        config_path=args.config,
        series_path=args.series_path,
        scores_path=args.scores_path,
        labels_path=args.labels_path,
        membership_path=args.membership_path,
        out_dir=args.out_dir,
        device=args.device,
    )
    print(f"F1 real training complete: {metrics}")
    return metrics


if __name__ == "__main__":
    main()
