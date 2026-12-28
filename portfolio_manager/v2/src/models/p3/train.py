"""Training and CPU smoke-test entrypoints for Model P3 (Crypto tracker).

Real-data training (`train_p3`) calls `src.lock.require_data_gate()` as its very first line.
Fake-data CPU smoke runs use `train_smoke` / `--smoke` and never touch GPUs or real data.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from contracts.folds import ExpandingWalkForwardSplitter
from contracts.schemas import read_parquet
from src.lock import enforce_cpu_when_locked, require_data_gate
from src.models.p3.dataset import (
    _slice_dataset_indices,
    build_p3_batch_from_tables,
    load_p3_config,
    make_synthetic_p3_dataset,
)
from src.models.p3.model import P3Model
from src.paths import DATA_CLEAN_DIR, DATA_LABELS_DIR, MODELS_DIR


def train_p3(
    *,
    series_path: Path | str | None = None,
    labels_path: Path | str | None = None,
    p1_oof_scores_path: Path | str | None = None,
    p2_oof_scores_path: Path | str | None = None,
    config_path: Path | str | None = None,
    out_dir: Path | str | None = None,
    device: str = "cpu",
    gate_path: Path | None = None,
) -> dict[str, Any]:
    """Train Model P3 on real Parquet tables using expanding walk-forward folds."""
    require_data_gate(gate_path=gate_path)

    cfg = load_p3_config(config_path, tiny=False)
    s_path = Path(series_path) if series_path is not None else (DATA_CLEAN_DIR / "series.parquet")
    l_path = Path(labels_path) if labels_path is not None else (DATA_LABELS_DIR / "labels.parquet")
    p1_path = (
        Path(p1_oof_scores_path)
        if p1_oof_scores_path is not None
        else (MODELS_DIR / "p1" / "oof_scores.parquet")
    )
    p2_path = (
        Path(p2_oof_scores_path)
        if p2_oof_scores_path is not None
        else (MODELS_DIR / "p2" / "oof_scores.parquet")
    )
    save_root = Path(out_dir) if out_dir is not None else (MODELS_DIR / "p3")

    series_df = read_parquet(s_path, "series")
    labels_df = read_parquet(l_path, "labels")
    score_frames = [
        read_parquet(p, "scores") for p in (p1_path, p2_path) if p.is_file()
    ]
    scores_df = pd.concat(score_frames, ignore_index=True) if score_frames else pd.DataFrame()

    label_name = str(cfg["label_name"])
    crypto_assets = set(cfg["assets"]["crypto_core"]) | {str(cfg.get("asset_id", "BTC/USD"))}
    run_times = sorted(
        labels_df.loc[
            (labels_df["label_name"] == label_name) & (labels_df["asset_id"].isin(crypto_assets)),
            "run_time",
        ].unique()
    )
    if not run_times:
        raise ValueError(f"No P3 labels found for label_name='{label_name}'.")

    splitter = ExpandingWalkForwardSplitter(model_id="P3")
    folds = splitter.split_yearly(pd.Series(run_times))
    if not folds:
        raise ValueError("Insufficient history to form expanding walk-forward folds for P3.")

    full_batch = build_p3_batch_from_tables(
        run_times=run_times,
        series=series_df,
        scores=scores_df,
        labels=labels_df,
        config=cfg,
        enforce_oof_gap=True,
        allow_live=False,
    )
    rt_arr = pd.DatetimeIndex(full_batch["run_times"])

    fold_results: list[dict[str, Any]] = []
    for fold in folds:
        tr_idx = np.where((rt_arr >= fold.train_start) & (rt_arr <= fold.train_end))[0]
        va_idx = np.where((rt_arr >= fold.val_start) & (rt_arr <= fold.val_end))[0]
        if len(tr_idx) == 0 or len(va_idx) == 0:
            continue
        tr_batch = _slice_dataset_indices(full_batch, tr_idx)
        model = P3Model(config=cfg, trained_through=fold.train_end)
        metrics = model.fit(tr_batch, gate_path=gate_path, device=device)
        fold_dir = save_root / fold.fold_id
        model.save(fold_dir)
        fold_results.append({"fold_id": fold.fold_id, "metrics": metrics, "checkpoint": str(fold_dir)})

    return {"model_id": "P3", "folds": fold_results}


def train_smoke(
    *,
    n_samples: int = 32,
    tiny: bool = True,
    out_dir: Path | str | None = None,
    use_fake_tables: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run a CPU-only smoke fit on synthetic data or tests/fake_data/ tables."""
    device = enforce_cpu_when_locked("cpu")
    cfg = load_p3_config(tiny=tiny)

    if use_fake_tables:
        from tests.fake_data.loader import load_fake_tables

        tables = load_fake_tables()
        crypto_assets = set(cfg["assets"]["crypto_core"])
        rt_candidates = sorted(
            tables["labels"].loc[
                (tables["labels"]["label_name"] == cfg["label_name"])
                & (tables["labels"]["asset_id"].isin(crypto_assets)),
                "run_time",
            ].unique()
        )
        run_times = rt_candidates[: min(n_samples, len(rt_candidates))]
        batch = build_p3_batch_from_tables(
            run_times=run_times,
            series=tables["series"],
            scores=tables["scores"],
            labels=tables["labels"],
            config=cfg,
            enforce_oof_gap=True,
            allow_live=False,
        )
    else:
        batch = make_synthetic_p3_dataset(n_samples=n_samples, seed=seed, config=cfg)

    model = P3Model(config=cfg, tiny=tiny)
    metrics = model.fit_smoke(batch)
    ckpt = None
    if out_dir is not None:
        ckpt = str(model.save(out_dir))
    return {"model_id": "P3", "device": device, "metrics": metrics, "checkpoint": ckpt}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Model P3 (Crypto tracker — Mamba-style SSM).")
    parser.add_argument("--smoke", action="store_true", help="Run CPU-only smoke fit on fake data.")
    parser.add_argument("--use-fake-tables", action="store_true", help="Read tests/fake_data Parquet tables.")
    parser.add_argument("--config", type=str, default=None, help="Path to p3.yaml config.")
    parser.add_argument("--out-dir", type=str, default=None, help="Checkpoint output directory.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device (real training only).")
    args = parser.parse_args(argv)

    if args.smoke:
        result = train_smoke(out_dir=args.out_dir, use_fake_tables=args.use_fake_tables)
        print(f"P3 smoke complete: {result}")
        return

    require_data_gate()
    result = train_p3(config_path=args.config, out_dir=args.out_dir, device=args.device)
    print(f"P3 training complete: {result}")


if __name__ == "__main__":
    main()
