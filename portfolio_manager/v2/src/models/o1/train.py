"""Training and CPU smoke-test entrypoints for Model O1 (Chart history — Kronos-small).

Real-data training (`train_o1`) calls `src.lock.require_data_gate()` as its very first line.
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
from src.models.o1.dataset import (
    build_o1_batch_from_tables,
    load_o1_config,
    make_synthetic_o1_dataset,
    slice_o1_batch,
)
from src.models.o1.model import O1Model
from src.paths import DATA_CLEAN_DIR, DATA_LABELS_DIR, MODELS_DIR


def train_o1(
    *,
    series_path: Path | str | None = None,
    labels_path: Path | str | None = None,
    scores_path: Path | str | None = None,
    config_path: Path | str | None = None,
    out_dir: Path | str | None = None,
    device: str = "cpu",
    gate_path: Path | None = None,
) -> dict[str, Any]:
    """Train Model O1 on real Parquet tables using expanding walk-forward folds."""
    require_data_gate(gate_path=gate_path)

    cfg = load_o1_config(config_path, tiny=False)
    s_path = Path(series_path) if series_path is not None else (DATA_CLEAN_DIR / "series.parquet")
    l_path = Path(labels_path) if labels_path is not None else (DATA_LABELS_DIR / "labels.parquet")
    sc_path = Path(scores_path) if scores_path is not None else (MODELS_DIR / "oof_scores.parquet")
    save_root = Path(out_dir) if out_dir is not None else (MODELS_DIR / "o1")

    series_df = read_parquet(s_path, "series")
    labels_df = read_parquet(l_path, "labels")
    scores_df = read_parquet(sc_path, "scores") if sc_path.is_file() else pd.DataFrame()

    label_name = str(cfg["label_name"])
    lbl_sub = labels_df.loc[labels_df["label_name"] == label_name, ["run_time", "asset_id"]].drop_duplicates()
    if lbl_sub.empty:
        raise ValueError(f"No O1 labels found for label_name='{label_name}'.")
    pairs = [(row.run_time, str(row.asset_id)) for row in lbl_sub.sort_values(["run_time", "asset_id"]).itertuples(index=False)]

    splitter = ExpandingWalkForwardSplitter(model_id="O1")
    folds = splitter.split_yearly(lbl_sub["run_time"])
    if not folds:
        raise ValueError("Insufficient history to form expanding walk-forward folds for O1.")

    full_batch = build_o1_batch_from_tables(
        pairs=pairs,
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
        tr_batch = slice_o1_batch(full_batch, tr_idx)
        va_batch = slice_o1_batch(full_batch, va_idx)
        model = O1Model(config=cfg, trained_through=fold.train_end)
        metrics = model.fit(tr_batch, gate_path=gate_path, device=device)
        temp = model.calibrate_temperature(va_batch, device=device)
        metrics["temperature"] = temp
        fold_dir = save_root / fold.fold_id
        model.save(fold_dir)
        fold_results.append({"fold_id": fold.fold_id, "metrics": metrics, "checkpoint": str(fold_dir)})

    return {"model_id": "O1", "folds": fold_results}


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
    cfg = load_o1_config(tiny=tiny)

    if use_fake_tables:
        from tests.fake_data.loader import load_fake_tables

        tables = load_fake_tables()
        lbl_sub = tables["labels"].loc[
            tables["labels"]["label_name"] == cfg["label_name"], ["run_time", "asset_id"]
        ].drop_duplicates().sort_values(["run_time", "asset_id"])
        selected = lbl_sub.iloc[-min(n_samples, len(lbl_sub)) :]
        pairs = [(row.run_time, str(row.asset_id)) for row in selected.itertuples(index=False)]
        batch = build_o1_batch_from_tables(
            pairs=pairs,
            series=tables["series"],
            scores=tables["scores"],
            labels=tables["labels"],
            config=cfg,
            enforce_oof_gap=True,
            allow_live=False,
        )
    else:
        batch = make_synthetic_o1_dataset(n_samples=n_samples, seed=seed, config=cfg)

    model = O1Model(config=cfg, tiny=tiny)
    metrics = model.fit_smoke(batch)
    ckpt = None
    if out_dir is not None:
        ckpt = str(model.save(out_dir))
    return {"model_id": "O1", "device": device, "metrics": metrics, "checkpoint": ckpt}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Model O1 (Chart history — Kronos-small).")
    parser.add_argument("--smoke", action="store_true", help="Run CPU-only smoke fit on fake data.")
    parser.add_argument("--use-fake-tables", action="store_true", help="Read tests/fake_data Parquet tables.")
    parser.add_argument("--config", type=str, default=None, help="Path to o1.yaml config.")
    parser.add_argument("--out-dir", type=str, default=None, help="Checkpoint output directory.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device (real training only).")
    args = parser.parse_args(argv)

    if args.smoke:
        result = train_smoke(out_dir=args.out_dir, use_fake_tables=args.use_fake_tables)
        print(f"O1 smoke complete: {result}")
        return

    require_data_gate()
    result = train_o1(config_path=args.config, out_dir=args.out_dir, device=args.device)
    print(f"O1 training complete: {result}")


if __name__ == "__main__":
    main()
