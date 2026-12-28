"""Training entry points for Model N2 (Market decider — hierarchical Transformer).

Real-data training strictly calls ``src.lock.require_data_gate()`` as its very first line.
Fake-data smoke training runs strictly on CPU via ``train_smoke()`` or ``--smoke``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from contracts.calendar import subtract_xnys_sessions
from contracts.folds import ExpandingWalkForwardSplitter
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps, read_parquet
from src.lock import enforce_cpu_when_locked, require_data_gate
from src.models.n1.dataset import synthesize_fake_relevance_labels
from src.models.n2.dataset import build_n2_dataset_from_tables
from src.models.n2.model import DEFAULT_N2_CONFIG_PATH, N2MarketDeciderModel, load_n2_config
from src.paths import DATA_CLEAN_DIR, DATA_FEATURES_DIR, DATA_LABELS_DIR, FAKE_DATA_DIR, MODELS_DIR


def _build_fake_article_n1_scores(articles_df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic fake per-article N1 OOF scores for smoke testing only."""
    vals = synthesize_fake_relevance_labels(articles_df)
    run_times = pd.to_datetime(articles_df["known_time"], utc=True)
    tt_list = [subtract_xnys_sessions(pd.Timestamp(rt).tz_convert("UTC"), 11) for rt in run_times]
    df = pd.DataFrame(
        {
            "run_time": run_times,
            "model_id": ["N1"] * len(articles_df),
            "output_name": ["relevance"] * len(articles_df),
            "asset_id": articles_df["article_id"].astype(str).tolist(),
            "value": vals.astype(np.float64),
            "missing_flag": np.zeros((len(articles_df),), dtype=np.int8),
            "fold_id": ["wf_fake_smoke"] * len(articles_df),
            "trained_through": tt_list,
        }
    )[list(SCORES_COLUMNS)]
    return coerce_utc_timestamps(df, ("run_time", "trained_through"))


def train_real(
    *,
    config_path: Path | str = DEFAULT_N2_CONFIG_PATH,
    articles_path: Path | str = DATA_CLEAN_DIR / "articles.parquet",
    n1_scores_path: Path | str = DATA_FEATURES_DIR / "scores_n1_oof.parquet",
    labels_path: Path | str = DATA_LABELS_DIR / "labels.parquet",
    out_dir: Path | str = MODELS_DIR / "n2",
    gate_path: Path | None = None,
    device: str = "cpu",
    min_train_years: int = 3,
) -> dict[str, float]:
    """Train Model N2 on real data behind the hard data gate lock."""
    require_data_gate(gate_path=gate_path)

    cfg = load_n2_config(config_path, tiny=False)
    articles_df = read_parquet(articles_path, "articles")
    n1_scores_df = read_parquet(n1_scores_path, "scores")
    labels_df = read_parquet(labels_path, "labels")

    eq_asset = str(cfg.get("equities_asset_id", "SPY"))
    eq_label_name = str(cfg.get("equities_label_name", "scaled_5d_return"))
    eq_labels = labels_df.loc[
        (labels_df["asset_id"] == eq_asset) & (labels_df["label_name"] == eq_label_name)
    ]
    splitter = ExpandingWalkForwardSplitter(
        purge_gap_trading_days=int(cfg.get("purge_gap_trading_days", 10)),
        model_id="N2",
    )
    folds = splitter.split_yearly(eq_labels["run_time"], min_train_years=min_train_years, allow_sealed=False)
    if not folds:
        raise ValueError("Not enough usable non-sealed history to construct expanding walk-forward folds for N2.")

    latest_fold = folds[-1]
    dataset = build_n2_dataset_from_tables(
        articles_df,
        n1_scores_df,
        labels_df,
        cfg,
        max_label_end_time=latest_fold.train_end,
        enforce_oof_gap=True,
        allow_live_n1=False,
    )
    dataset["trained_through"] = latest_fold.train_end

    model = N2MarketDeciderModel(config=cfg)
    metrics = model.fit(dataset, gate_path=gate_path, device=device)
    model.save(out_dir)
    return metrics


def train_smoke(
    *,
    config_path: Path | str = DEFAULT_N2_CONFIG_PATH,
    fake_data_dir: Path | str = FAKE_DATA_DIR,
    out_dir: Path | str | None = None,
    n_samples: int = 32,
    use_tiny: bool = True,
) -> tuple[N2MarketDeciderModel, dict[str, float]]:
    """Run a CPU-only smoke fit strictly on tests/fake_data/ with zero internet downloads."""
    enforce_cpu_when_locked("cpu")
    fake_dir = Path(fake_data_dir)
    cfg = load_n2_config(config_path, tiny=use_tiny)
    articles_df = read_parquet(fake_dir / "articles.parquet", "articles")
    labels_df = read_parquet(fake_dir / "labels.parquet", "labels")
    n1_scores_df = _build_fake_article_n1_scores(articles_df)

    dataset = build_n2_dataset_from_tables(
        articles_df,
        n1_scores_df,
        labels_df,
        cfg,
        max_samples=n_samples,
        enforce_oof_gap=True,
        allow_live_n1=False,
    )
    model = N2MarketDeciderModel(config=cfg)
    metrics = model.fit_smoke(dataset)
    if out_dir is not None:
        model.save(out_dir)
    return model, metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Model N2 (Market decider — hierarchical Transformer).")
    parser.add_argument("--config", type=Path, default=DEFAULT_N2_CONFIG_PATH)
    parser.add_argument("--smoke", action="store_true", help="Run CPU-only smoke test on fake data.")
    parser.add_argument("--fake-data-dir", type=Path, default=FAKE_DATA_DIR)
    parser.add_argument("--articles-path", type=Path, default=DATA_CLEAN_DIR / "articles.parquet")
    parser.add_argument("--n1-scores-path", type=Path, default=DATA_FEATURES_DIR / "scores_n1_oof.parquet")
    parser.add_argument("--labels-path", type=Path, default=DATA_LABELS_DIR / "labels.parquet")
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR / "n2")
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
        print(f"N2 smoke fit complete: {metrics}")
        return metrics

    require_data_gate()
    metrics = train_real(
        config_path=args.config,
        articles_path=args.articles_path,
        n1_scores_path=args.n1_scores_path,
        labels_path=args.labels_path,
        out_dir=args.out_dir,
        device=args.device,
    )
    print(f"N2 real training complete: {metrics}")
    return metrics


if __name__ == "__main__":
    main()
