"""Training and CPU smoke-test entrypoints for Model P4 (Commodity tracker).

Real-data training (`train_p4`) calls `src.lock.require_data_gate()` as its very first line.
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
from src.models.p4.dataset import (
    build_p4_batch_from_tables,
    load_p4_config,
    make_synthetic_p4_dataset,
    slice_p4_dataset,
)
from src.models.p4.model import P4Model
from src.paths import DATA_CLEAN_DIR, DATA_LABELS_DIR, MODELS_DIR


def _load_optional_scores(paths: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for p in paths:
        if p.is_file():
            frames.append(read_parquet(p, "scores"))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def train_p4(
    *,
    series_path: Path | str | None = None,
    labels_path: Path | str | None = None,
    p1_oof_scores_path: Path | str | None = None,
    p3_oof_scores_path: Path | str | None = None,
    config_path: Path | str | None = None,
    out_dir: Path | str | None = None,
    device: str = "cpu",
    gate_path: Path | None = None,
) -> dict[str, Any]:
    """Train Model P4 on real Parquet tables using expanding walk-forward folds."""
    require_data_gate(gate_path=gate_path)

    cfg = load_p4_config(config_path, tiny=False)
    s_path = Path(series_path) if series_path is not None else (DATA_CLEAN_DIR / "series.parquet")
    l_path = Path(labels_path) if labels_path is not None else (DATA_LABELS_DIR / "labels.parquet")
    p1_path = (
        Path(p1_oof_scores_path)
        if p1_oof_scores_path is not None
        else (MODELS_DIR / "p1" / "oof_scores.parquet")
    )
    p3_path = (
        Path(p3_oof_scores_path)
        if p3_oof_scores_path is not None
        else (MODELS_DIR / "p3" / "oof_scores.parquet")
    )
    save_root = Path(out_dir) if out_dir is not None else (MODELS_DIR / "p4")

    series_df = read_parquet(s_path, "series")
    labels_df = read_parquet(l_path, "labels")
    scores_df = _load_optional_scores([p1_path, p3_path])

    label_name = str(cfg["label_name"])
    commodities = set(cfg["assets"]["commodities"])
    run_times = sorted(
        labels_df.loc[
            (labels_df["label_name"] == label_name) & (labels_df["asset_id"].isin(commodities)),
            "run_time",
        ].unique()
    )
    if not run_times:
        raise ValueError(f"No P4 commodity labels found for label_name='{label_name}'.")

    splitter = ExpandingWalkForwardSplitter(model_id="P4")
    folds = splitter.split_yearly(pd.Series(run_times))
    if not folds:
        raise ValueError("Insufficient history to form expanding walk-forward folds for P4.")

    full_batch = build_p4_batch_from_tables(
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
        tr_batch = slice_p4_dataset(full_batch, tr_idx)
        model = P4Model(config=cfg, trained_through=fold.train_end)
        metrics = model.fit(tr_batch, gate_path=gate_path, device=device)
        fold_dir = save_root / fold.fold_id
        model.save(fold_dir)
        fold_results.append(
            {
                "fold_id": fold.fold_id,
                "metrics": metrics,
                "expert_usage": model.expert_usage_stats(),
                "checkpoint": str(fold_dir),
            }
        )

    return {"model_id": "P4", "folds": fold_results}


def _derive_fake_smoke_targets(batch: dict[str, Any]) -> np.ndarray:
    """Create deterministic smoke targets from extracted features when fake_data lacks commodity labels."""
    daily = np.asarray(batch["raw_inputs"]["commodity_candles"]["daily"], dtype=np.float32)
    intra = np.asarray(batch["raw_inputs"]["commodity_candles"]["intraday_30m"], dtype=np.float32)
    p1 = np.where(
        batch["score_inputs"]["P1"]["missing_flag"] > 0.5,
        0.0,
        batch["score_inputs"]["P1"]["value"],
    )
    p3 = np.where(
        batch["score_inputs"]["P3"]["missing_flag"] > 0.5,
        0.0,
        batch["score_inputs"]["P3"]["value"],
    )
    sp = np.asarray(batch["raw_inputs"]["sp500_change"][:, :1], dtype=np.float32)
    comm_sig = daily[..., -5:, 0].mean(axis=-1) * 20.0 + intra[..., -5:, 0].mean(axis=-1) * 20.0
    id_w = np.asarray([0.8, 0.7, -0.6, 0.5, 0.3, -0.5], dtype=np.float32).reshape(1, -1)
    return (comm_sig + id_w * (0.3 * p1 + 0.3 * p3 + 2.0 * sp)).astype(np.float32)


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
    cfg = load_p4_config(tiny=tiny)
    used_synthetic_targets_fallback = False

    if use_fake_tables:
        from tests.fake_data.loader import load_fake_tables

        tables = load_fake_tables()
        commodities = set(cfg["assets"]["commodities"])
        rt_comm = sorted(
            tables["labels"].loc[
                (tables["labels"]["label_name"] == cfg["label_name"])
                & (tables["labels"]["asset_id"].isin(commodities)),
                "run_time",
            ].unique()
        )
        if rt_comm:
            run_times = rt_comm[-min(n_samples, len(rt_comm)) :]
        else:
            rt_all = sorted(tables["scores"]["run_time"].unique())
            run_times = rt_all[-min(n_samples, len(rt_all)) :]
        batch = build_p4_batch_from_tables(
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
        batch = make_synthetic_p4_dataset(n_samples=n_samples, seed=seed, config=cfg)

    model = P4Model(config=cfg, tiny=tiny)
    metrics = model.fit_smoke(batch)
    ckpt = None
    if out_dir is not None:
        ckpt = str(model.save(out_dir))
    return {
        "model_id": "P4",
        "device": device,
        "metrics": metrics,
        "expert_usage": model.expert_usage_stats(),
        "used_synthetic_targets_fallback": used_synthetic_targets_fallback,
        "checkpoint": ckpt,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Model P4 (Commodity tracker).")
    parser.add_argument("--smoke", action="store_true", help="Run CPU-only smoke fit on fake data.")
    parser.add_argument("--use-fake-tables", action="store_true", help="Read tests/fake_data Parquet tables.")
    parser.add_argument("--config", type=str, default=None, help="Path to p4.yaml config.")
    parser.add_argument("--out-dir", type=str, default=None, help="Checkpoint output directory.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device (real training only).")
    args = parser.parse_args(argv)

    if args.smoke:
        result = train_smoke(out_dir=args.out_dir, use_fake_tables=args.use_fake_tables)
        print(f"P4 smoke complete: {result}")
        return

    result = train_p4(config_path=args.config, out_dir=args.out_dir, device=args.device)
    print(f"P4 training complete: {result}")


if __name__ == "__main__":
    main()
