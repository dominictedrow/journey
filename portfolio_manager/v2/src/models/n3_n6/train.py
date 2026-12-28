"""Training entry points for Models N3, N4, N5, and N6 (shared LLM + 4 LoRA adapters).

Real-data training strictly calls ``src.lock.require_data_gate()`` as its very first line.
Smoke runs on ``tests/fake_data/`` use ``train_smoke()`` or ``--smoke`` strictly on CPU.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from contracts.folds import ExpandingWalkForwardSplitter
from contracts.schemas import read_parquet
from contracts.validators import validate_scores
from src.lock import enforce_cpu_when_locked, require_data_gate
from src.models.n3_n6.backbone import ADAPTER_NAMES
from src.models.n3_n6.dataset import N3_N6_SCORE_KEYS, build_n3_n6_dataset_from_tables
from src.models.n3_n6.model import (
    DEFAULT_N3_N6_CONFIG_PATH,
    _BaseNewsLoRAModel,
    build_shared_n3_n6_models,
    load_n3_n6_config,
    save_shared_n3_n6,
)
from src.paths import DATA_CLEAN_DIR, FAKE_DATA_DIR, MODELS_DIR


def train_real(
    *,
    config_path: Path | str = DEFAULT_N3_N6_CONFIG_PATH,
    articles_path: Path | str = DATA_CLEAN_DIR / "articles.parquet",
    series_path: Path | str = DATA_CLEAN_DIR / "series.parquet",
    upstream_scores_path: Path | str = DATA_CLEAN_DIR / "scores.parquet",
    out_dir: Path | str = MODELS_DIR / "n3_n6",
    gate_path: Path | None = None,
    device: str = "cuda",
    device_map: str = "auto",
    min_train_years: int = 3,
) -> dict[str, dict[str, float]]:
    """Train shared 4-bit LLM base + 4 LoRA adapters (N3-N6) behind the hard data gate lock."""
    require_data_gate(gate_path=gate_path)

    cfg = load_n3_n6_config(config_path, tiny=False)
    articles_df = read_parquet(articles_path, "articles")
    series_df = read_parquet(series_path, "series")
    scores_df = read_parquet(upstream_scores_path, "scores")

    upstream_sub = scores_df.loc[scores_df["model_id"].isin(N3_N6_SCORE_KEYS)].copy()
    validate_scores(upstream_sub, enforce_oof_gap=True, allow_live=False)

    spy_dates = series_df.loc[
        (series_df["asset_id"] == cfg.get("assets", {}).get("equity_benchmark", "SPY"))
        & (series_df["field"] == "close_1d"),
        "event_time",
    ]
    splitter = ExpandingWalkForwardSplitter(
        purge_gap_trading_days=int(cfg.get("purge_gap_trading_days", 10)),
        model_id="N3",
    )
    folds = splitter.split_yearly(spy_dates, min_train_years=min_train_years, allow_sealed=False)
    if not folds:
        raise ValueError("Not enough usable non-sealed history to construct walk-forward folds for N3-N6.")

    latest_fold = folds[-1]
    models = build_shared_n3_n6_models(cfg, gate_path=gate_path, device_map=device_map)
    all_metrics: dict[str, dict[str, float]] = {}

    for mid in ADAPTER_NAMES:
        m = models[mid]
        dataset = build_n3_n6_dataset_from_tables(
            model_id=mid,
            articles_df=articles_df,
            series_df=series_df,
            upstream_scores_df=upstream_sub,
            config=cfg,
            tokenizer=m.get_tokenizer(),
            max_label_end_time=latest_fold.train_end,
            enforce_oof_gap=True,
            allow_live_upstream=False,
        )
        dataset["trained_through"] = latest_fold.train_end
        all_metrics[mid] = m.fit(dataset, gate_path=gate_path, device=device)

    save_shared_n3_n6(models, out_dir)
    return all_metrics


def train_smoke(
    *,
    config_path: Path | str = DEFAULT_N3_N6_CONFIG_PATH,
    fake_data_dir: Path | str = FAKE_DATA_DIR,
    out_dir: Path | str | None = None,
    n_samples: int = 32,
    use_tiny: bool = True,
    model_ids: Sequence[str] = ADAPTER_NAMES,
) -> tuple[dict[str, _BaseNewsLoRAModel], dict[str, dict[str, float]]]:
    """Run CPU-only smoke fit on tests/fake_data/ with zero internet downloads and zero GPU usage."""
    enforce_cpu_when_locked("cpu")
    fake_dir = Path(fake_data_dir)
    cfg = load_n3_n6_config(config_path, tiny=use_tiny)

    articles_df = read_parquet(fake_dir / "articles.parquet", "articles")
    series_df = read_parquet(fake_dir / "series.parquet", "series")
    scores_path = fake_dir / "scores.parquet"
    upstream_df = read_parquet(scores_path, "scores") if scores_path.is_file() else None

    models = build_shared_n3_n6_models(cfg)
    all_metrics: dict[str, dict[str, float]] = {}

    for mid in model_ids:
        m = models[mid]
        dataset = build_n3_n6_dataset_from_tables(
            model_id=mid,
            articles_df=articles_df,
            series_df=series_df,
            upstream_scores_df=upstream_df,
            config=cfg,
            tokenizer=m.get_tokenizer(),
            max_samples=n_samples,
            enforce_oof_gap=True,
            allow_live_upstream=False,
        )
        all_metrics[mid] = m.fit_smoke(dataset)

    if out_dir is not None:
        save_shared_n3_n6(models, out_dir)
    return models, all_metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Models N3-N6 (shared LLM + 4 LoRA adapters).")
    parser.add_argument("--config", type=Path, default=DEFAULT_N3_N6_CONFIG_PATH)
    parser.add_argument("--smoke", action="store_true", help="Run CPU-only smoke test on fake data.")
    parser.add_argument("--fake-data-dir", type=Path, default=FAKE_DATA_DIR)
    parser.add_argument("--articles-path", type=Path, default=DATA_CLEAN_DIR / "articles.parquet")
    parser.add_argument("--series-path", type=Path, default=DATA_CLEAN_DIR / "series.parquet")
    parser.add_argument("--upstream-scores-path", type=Path, default=DATA_CLEAN_DIR / "scores.parquet")
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR / "n3_n6")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--device-map", type=str, default="auto")
    parser.add_argument("--n-samples", type=int, default=32)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, dict[str, float]]:
    args = build_arg_parser().parse_args(argv)
    if args.smoke:
        _, metrics = train_smoke(
            config_path=args.config,
            fake_data_dir=args.fake_data_dir,
            out_dir=args.out_dir,
            n_samples=args.n_samples,
            use_tiny=True,
        )
        print(f"N3-N6 smoke fit complete: {metrics}")
        return metrics

    require_data_gate()
    metrics = train_real(
        config_path=args.config,
        articles_path=args.articles_path,
        series_path=args.series_path,
        upstream_scores_path=args.upstream_scores_path,
        out_dir=args.out_dir,
        device=args.device,
        device_map=args.device_map,
    )
    print(f"N3-N6 real training complete: {metrics}")
    return metrics


if __name__ == "__main__":
    main()
