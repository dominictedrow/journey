"""Training and CPU smoke-test entrypoints for Model P5 (Fat cap tracker).

Real-data training (`train_p5`) calls `src.lock.require_data_gate()` as its very first line.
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
from src.models.p5.dataset import (
    build_p5_batch_from_tables,
    load_p5_config,
    make_synthetic_p5_dataset,
    slice_p5_dataset,
)
from src.models.p5.model import P5Model
from src.paths import DATA_CLEAN_DIR, DATA_LABELS_DIR, MODELS_DIR


def _load_optional_scores(paths: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for p in paths:
        if p.is_file():
            frames.append(read_parquet(p, "scores"))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def train_p5(
    *,
    series_path: Path | str | None = None,
    labels_path: Path | str | None = None,
    p1_oof_scores_path: Path | str | None = None,
    p2_oof_scores_path: Path | str | None = None,
    p4_oof_scores_path: Path | str | None = None,
    config_path: Path | str | None = None,
    out_dir: Path | str | None = None,
    device: str = "cpu",
    gate_path: Path | None = None,
) -> dict[str, Any]:
    """Train Model P5 on real Parquet tables using expanding walk-forward folds."""
    require_data_gate(gate_path=gate_path)

    cfg = load_p5_config(config_path, tiny=False)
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
    p4_path = (
        Path(p4_oof_scores_path)
        if p4_oof_scores_path is not None
        else (MODELS_DIR / "p4" / "oof_scores.parquet")
    )
    save_root = Path(out_dir) if out_dir is not None else (MODELS_DIR / "p5")

    series_df = read_parquet(s_path, "series")
    labels_df = read_parquet(l_path, "labels")
    scores_df = _load_optional_scores([p1_path, p2_path, p4_path])

    label_name = str(cfg["label_name"])
    fat_caps = set(cfg["assets"]["fat_caps"])
    run_times = sorted(
        labels_df.loc[
            (labels_df["label_name"] == label_name) & (labels_df["asset_id"].isin(fat_caps)),
            "run_time",
        ].unique()
    )
    if not run_times:
        raise ValueError(f"No P5 Fat Cap labels found for label_name='{label_name}'.")

    splitter = ExpandingWalkForwardSplitter(model_id="P5")
    folds = splitter.split_yearly(pd.Series(run_times))
    if not folds:
        raise ValueError("Insufficient history to form expanding walk-forward folds for P5.")

    full_batch = build_p5_batch_from_tables(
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
        tr_batch = slice_p5_dataset(full_batch, tr_idx)
        model = P5Model(config=cfg, trained_through=fold.train_end)
        metrics = model.fit(tr_batch, gate_path=gate_path, device=device)
        fold_dir = save_root / fold.fold_id
        model.save(fold_dir)
        fold_results.append(
            {
                "fold_id": fold.fold_id,
                "metrics": metrics,
                "checkpoint": str(fold_dir),
            }
        )

    return {"model_id": "P5", "folds": fold_results}


def _derive_fake_smoke_targets(batch: dict[str, Any]) -> np.ndarray:
    """Create deterministic smoke targets from extracted features when fake_data lacks Fat Cap labels."""
    daily = np.asarray(batch["raw_inputs"]["fat_cap_candles"]["daily"], dtype=np.float32)
    intra = np.asarray(batch["raw_inputs"]["fat_cap_candles"]["intraday_30m"], dtype=np.float32)
    p1 = np.where(
        batch["score_inputs"]["P1"]["missing_flag"] > 0.5,
        0.0,
        batch["score_inputs"]["P1"]["value"],
    )
    p2_sum = np.where(
        batch["score_inputs"]["P2"]["summary_missing_flag"] > 0.5,
        0.0,
        batch["score_inputs"]["P2"]["summary_value"],
    )
    p4_mkt = np.where(
        batch["score_inputs"]["P4"]["missing_flag"][:, -1:] > 0.5,
        0.0,
        batch["score_inputs"]["P4"]["value"][:, -1:],
    )
    sp = np.asarray(batch["raw_inputs"]["sp500_change"][:, :1], dtype=np.float32)
    stock_sig = daily[..., -5:, 0].mean(axis=-1) * 20.0 + intra[..., -5:, 0].mean(axis=-1) * 20.0
    peer_mean = stock_sig.mean(axis=-1, keepdims=True)
    betas = np.asarray([1.3, 0.9, 1.1, 1.0, 0.8, 0.6, 1.2, 0.5, 1.15, 1.25], dtype=np.float32).reshape(
        1, -1
    )
    return (
        (stock_sig - 0.3 * peer_mean) + betas * (0.3 * p1 + 0.2 * p2_sum - 0.2 * p4_mkt + 2.0 * sp)
    ).astype(np.float32)


def train_smoke(
    *,
    n_samples: int = 32,
    tiny: bool = True,
    out_dir: Path | str | None = None,
    use_fake_tables: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run a CPU-only smoke fit on synthetic tensors or tests/fake_data/ Parquet tables."""
    device = enforce_cpu_when_locked("cpu")
    cfg = load_p5_config(tiny=tiny)
    used_synthetic_targets_fallback = False

    if use_fake_tables:
        from tests.fake_data.loader import load_fake_tables

        tables = load_fake_tables()
        fat_caps = set(cfg["assets"]["fat_caps"])
        rt_fc = sorted(
            tables["labels"].loc[
                (tables["labels"]["label_name"] == cfg["label_name"])
                & (tables["labels"]["asset_id"].isin(fat_caps)),
                "run_time",
            ].unique()
        )
        if rt_fc:
            run_times = rt_fc[-min(n_samples, len(rt_fc)) :]
        else:
            rt_all = sorted(tables["scores"]["run_time"].unique())
            run_times = rt_all[-min(n_samples, len(rt_all)) :]
        batch = build_p5_batch_from_tables(
            run_times=run_times,
            series=tables["series"],
            scores=tables["scores"],
            labels=tables["labels"],
            config=cfg,
            enforce_oof_gap=True,
            allow_live=False,
        )
        if "targets" not in batch or not np.isfinite(batch["targets"]).any():
            batch["targets"] = _derive_fake_smoke_targets(batch)
            used_synthetic_targets_fallback = True
    else:
        batch = make_synthetic_p5_dataset(n_samples=n_samples, seed=seed, config=cfg)

    model = P5Model(config=cfg, tiny=tiny)
    metrics = model.fit_smoke(batch)
    ckpt = None
    if out_dir is not None:
        ckpt = str(model.save(out_dir))
    return {
        "model_id": "P5",
        "device": device,
        "metrics": metrics,
        "used_synthetic_targets_fallback": used_synthetic_targets_fallback,
        "checkpoint": ckpt,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Model P5 (Fat cap tracker).")
    parser.add_argument("--smoke", action="store_true", help="Run CPU-only smoke fit on fake data.")
    parser.add_argument("--use-fake-tables", action="store_true", help="Read tests/fake_data Parquet tables.")
    parser.add_argument("--config", type=str, default=None, help="Path to p5.yaml config.")
    parser.add_argument("--out-dir", type=str, default=None, help="Checkpoint output directory.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device (real training only).")
    args = parser.parse_args(argv)

    if args.smoke:
        result = train_smoke(out_dir=args.out_dir, use_fake_tables=args.use_fake_tables)
        print(f"P5 smoke complete: {result}")
        return

    result = train_p5(config_path=args.config, out_dir=args.out_dir, device=args.device)
    print(f"P5 training complete: {result}")


if __name__ == "__main__":
    main()
