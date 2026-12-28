"""Training entry points for Model N1 (News filter — text encoder).

Real-data training strictly calls ``src.lock.require_data_gate()`` as its very first line.
Fake-data smoke training runs strictly on CPU via ``train_smoke()`` or ``--smoke``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from contracts.folds import ExpandingWalkForwardSplitter
from contracts.schemas import read_parquet
from src.lock import enforce_cpu_when_locked, require_data_gate
from src.models.n1.dataset import build_n1_dataset_from_tables
from src.models.n1.model import DEFAULT_N1_CONFIG_PATH, N1NewsFilterModel, load_n1_config
from src.paths import DATA_CLEAN_DIR, DATA_LABELS_DIR, FAKE_DATA_DIR, MODELS_DIR


def train_real(
    *,
    config_path: Path | str = DEFAULT_N1_CONFIG_PATH,
    articles_path: Path | str = DATA_CLEAN_DIR / "articles.parquet",
    labels_path: Path | str = DATA_LABELS_DIR / "labels.parquet",
    out_dir: Path | str = MODELS_DIR / "n1",
    gate_path: Path | None = None,
    device: str = "cpu",
    min_train_years: int = 3,
) -> dict[str, float]:
    """Train Model N1 on real data behind the hard data gate lock."""
    require_data_gate(gate_path=gate_path)

    cfg = load_n1_config(config_path, tiny=False)
    articles_df = read_parquet(articles_path, "articles")
    labels_df = read_parquet(labels_path, "labels")

    label_name = str(cfg.get("label_name", "article_relevance"))
    rel_labels = labels_df.loc[labels_df["label_name"] == label_name]
    splitter = ExpandingWalkForwardSplitter(
        purge_gap_trading_days=int(cfg.get("purge_gap_trading_days", 10)),
        model_id="N1",
    )
    folds = splitter.split_yearly(rel_labels["run_time"], min_train_years=min_train_years, allow_sealed=False)
    if not folds:
        raise ValueError("Not enough usable non-sealed history to construct expanding walk-forward folds for N1.")

    latest_fold = folds[-1]
    train_labels = rel_labels.loc[rel_labels["label_end_time"] <= latest_fold.train_end].copy()
    dataset = build_n1_dataset_from_tables(
        articles_df,
        train_labels,
        cfg,
        max_label_end_time=latest_fold.train_end,
        allow_synthetic_labels=False,
    )
    dataset["trained_through"] = latest_fold.train_end

    model = N1NewsFilterModel(config=cfg)
    metrics = model.fit(dataset, gate_path=gate_path, device=device)
    model.save(out_dir)
    return metrics


def train_smoke(
    *,
    config_path: Path | str = DEFAULT_N1_CONFIG_PATH,
    fake_data_dir: Path | str = FAKE_DATA_DIR,
    out_dir: Path | str | None = None,
    n_samples: int = 32,
    use_tiny: bool = True,
) -> tuple[N1NewsFilterModel, dict[str, float]]:
    """Run a CPU-only smoke fit strictly on tests/fake_data/ with zero internet downloads."""
    enforce_cpu_when_locked("cpu")
    fake_dir = Path(fake_data_dir)
    cfg = load_n1_config(config_path, tiny=use_tiny)
    articles_df = read_parquet(fake_dir / "articles.parquet", "articles")
    labels_path = fake_dir / "labels.parquet"
    labels_df = read_parquet(labels_path, "labels") if labels_path.is_file() else None

    dataset = build_n1_dataset_from_tables(
        articles_df,
        labels_df,
        cfg,
        max_samples=n_samples,
        allow_synthetic_labels=True,
    )
    model = N1NewsFilterModel(config=cfg)
    metrics = model.fit_smoke(dataset)
    if out_dir is not None:
        model.save(out_dir)
    return model, metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Model N1 (News filter — text encoder).")
    parser.add_argument("--config", type=Path, default=DEFAULT_N1_CONFIG_PATH)
    parser.add_argument("--smoke", action="store_true", help="Run CPU-only smoke test on fake data.")
    parser.add_argument("--fake-data-dir", type=Path, default=FAKE_DATA_DIR)
    parser.add_argument("--articles-path", type=Path, default=DATA_CLEAN_DIR / "articles.parquet")
    parser.add_argument("--labels-path", type=Path, default=DATA_LABELS_DIR / "labels.parquet")
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR / "n1")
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
        print(f"N1 smoke fit complete: {metrics}")
        return metrics

    require_data_gate()
    metrics = train_real(
        config_path=args.config,
        articles_path=args.articles_path,
        labels_path=args.labels_path,
        out_dir=args.out_dir,
        device=args.device,
    )
    print(f"N1 real training complete: {metrics}")
    return metrics


if __name__ == "__main__":
    main()
