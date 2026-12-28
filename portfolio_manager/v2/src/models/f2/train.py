"""Training entry points for Model F2 (Investment amount — SAC with PPO backup).

Real-data training strictly calls ``src.lock.require_data_gate()`` as its very first line
and enforces F2's 10-trading-day XNYS purge gap in ExpandingWalkForwardSplitter.
Smoke training runs strictly on CPU on tests/fake_data/.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from contracts.folds import ExpandingWalkForwardSplitter
from contracts.schemas import read_parquet
from src.lock import enforce_cpu_when_locked, require_data_gate
from src.models.f2.env import (
    DEFAULT_F2_CONFIG_PATH,
    F2EnvConfig,
    F2PortfolioEnv,
    build_episodes_from_tables,
    load_f2_config,
)
from src.models.f2.model import F2InvestmentAmountModel
from src.paths import DATA_CLEAN_DIR, DATA_LABELS_DIR, FAKE_DATA_DIR, MODELS_DIR

DEFAULT_SCORES_PATH = DATA_CLEAN_DIR / "scores.parquet"


def train_real(
    *,
    config_path: Path | str = DEFAULT_F2_CONFIG_PATH,
    series_path: Path | str = DATA_CLEAN_DIR / "series.parquet",
    scores_path: Path | str = DEFAULT_SCORES_PATH,
    labels_path: Path | str = DATA_LABELS_DIR / "labels.parquet",
    out_dir: Path | str = MODELS_DIR / "f2",
    gate_path: Path | None = None,
    device: str = "cpu",
    algorithm: str | None = None,
    min_train_years: int = 3,
) -> dict[str, float]:
    """Train Model F2 on real data behind the hard data gate lock with 10-session purge gap."""
    require_data_gate(gate_path=gate_path)

    cfg = load_f2_config(config_path, tiny=False, algorithm=algorithm)
    series_df = read_parquet(series_path, "series")
    scores_df = read_parquet(scores_path, "scores")
    labels_df = read_parquet(labels_path, "labels")

    splitter = ExpandingWalkForwardSplitter(
        purge_gap_trading_days=int(cfg.get("purge_gap_trading_days", 10)),
        model_id="F2",
    )
    folds = splitter.split_yearly(labels_df["run_time"], min_train_years=min_train_years, allow_sealed=False)
    if not folds:
        raise ValueError("Not enough usable non-sealed history to construct F2 10-day purged walk-forward folds.")

    latest_fold = folds[-1]
    train_rts = sorted(
        labels_df.loc[labels_df["label_end_time"] <= latest_fold.train_end, "run_time"].unique()
    )
    snapshots, bars_df = build_episodes_from_tables(
        series_df,
        scores_df,
        run_times=train_rts,
        config=cfg,
        enforce_oof_gap=True,
        allow_live=False,
        max_steps=len(train_rts),
        synthesize_f1_if_single_asset=False,
    )
    env_cfg = F2EnvConfig.from_configs(cfg)
    env = F2PortfolioEnv(snapshots, bars_df, env_config=env_cfg, f2_config=cfg)

    model = F2InvestmentAmountModel(config=cfg)
    metrics = model.fit(
        {"env": env, "trained_through": latest_fold.train_end},
        gate_path=gate_path,
        device=device,
    )
    model.save(out_dir)
    return metrics


def train_smoke(
    *,
    config_path: Path | str = DEFAULT_F2_CONFIG_PATH,
    fake_data_dir: Path | str = FAKE_DATA_DIR,
    out_dir: Path | str | None = None,
    algorithm: str | None = None,
    n_steps: int = 24,
    use_tiny: bool = True,
) -> tuple[F2InvestmentAmountModel, dict[str, float]]:
    """Run a CPU-only smoke fit on tests/fake_data/."""
    enforce_cpu_when_locked("cpu")
    fake_dir = Path(fake_data_dir)
    cfg = load_f2_config(config_path, tiny=use_tiny, algorithm=algorithm)
    series_df = read_parquet(fake_dir / "series.parquet", "series")
    scores_df = read_parquet(fake_dir / "scores.parquet", "scores")

    snapshots, bars_df = build_episodes_from_tables(
        series_df,
        scores_df,
        config=cfg,
        enforce_oof_gap=True,
        allow_live=False,
        max_steps=n_steps,
        seed=int(cfg.get(cfg["algorithm"], {}).get("seed", 42)),
        synthesize_f1_if_single_asset=True,
    )
    env_cfg = F2EnvConfig.from_configs(cfg)
    env = F2PortfolioEnv(snapshots, bars_df, env_config=env_cfg, f2_config=cfg)

    model = F2InvestmentAmountModel(config=cfg)
    metrics = model.fit_smoke({"env": env, "trained_through": snapshots[-1].run_time})
    if out_dir is not None:
        model.save(out_dir)
    return model, metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Model F2 (Investment amount — SAC / PPO).")
    parser.add_argument("--config", type=Path, default=DEFAULT_F2_CONFIG_PATH)
    parser.add_argument("--algorithm", type=str, choices=["sac", "ppo"], default=None)
    parser.add_argument("--smoke", action="store_true", help="Run CPU-only smoke test on fake data.")
    parser.add_argument("--fake-data-dir", type=Path, default=FAKE_DATA_DIR)
    parser.add_argument("--series-path", type=Path, default=DATA_CLEAN_DIR / "series.parquet")
    parser.add_argument("--scores-path", type=Path, default=DEFAULT_SCORES_PATH)
    parser.add_argument("--labels-path", type=Path, default=DATA_LABELS_DIR / "labels.parquet")
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR / "f2")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--n-steps", type=int, default=24)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, float]:
    args = build_arg_parser().parse_args(argv)
    if args.smoke:
        _, metrics = train_smoke(
            config_path=args.config,
            fake_data_dir=args.fake_data_dir,
            out_dir=args.out_dir,
            algorithm=args.algorithm,
            n_steps=args.n_steps,
            use_tiny=True,
        )
        print(f"F2 smoke fit complete: {metrics}")
        return metrics

    require_data_gate()
    metrics = train_real(
        config_path=args.config,
        series_path=args.series_path,
        scores_path=args.scores_path,
        labels_path=args.labels_path,
        out_dir=args.out_dir,
        device=args.device,
        algorithm=args.algorithm,
    )
    print(f"F2 real training complete: {metrics}")
    return metrics


if __name__ == "__main__":
    main()
