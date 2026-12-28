"""Training and CPU smoke-test entrypoints for Model O2 (Order book tracker).

Real-data training (`train_o2`) calls `src.lock.require_data_gate()` as its very first line.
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
from src.models.o2.dataset import (
    build_o2_batch_from_tables,
    load_o2_config,
    make_synthetic_o2_dataset,
)
from src.models.o2.model import O2Model
from src.paths import DATA_CLEAN_DIR, DATA_LABELS_DIR, MODELS_DIR


def _slice_o2_batch(batch: dict[str, Any], indices: np.ndarray) -> dict[str, Any]:
    idx = np.asarray(indices, dtype=np.int64)
    ob = batch["raw_inputs"]["recent_order_book"]
    sliced_scores: dict[str, Any] = {}
    for mid, val in batch["score_inputs"].items():
        if isinstance(val, dict) and "value" in val:
            sliced_scores[mid] = {
                "value": np.asarray(val["value"])[idx],
                "missing_flag": np.asarray(val["missing_flag"])[idx],
            }
        else:
            sliced_scores[mid] = val
    out: dict[str, Any] = {
        "score_inputs": sliced_scores,
        "raw_inputs": {
            "recent_order_book": {
                "l2_features": np.asarray(ob["l2_features"])[idx],
                "l1_features": np.asarray(ob["l1_features"])[idx],
                "is_full_depth": np.asarray(ob["is_full_depth"])[idx],
                "ob_missing_flag": np.asarray(ob["ob_missing_flag"])[idx],
                "mid_prices": np.asarray(ob["mid_prices"])[idx],
                "half_spread_bps": np.asarray(ob["half_spread_bps"])[idx],
                "sides": np.asarray(ob["sides"])[idx],
                "asset_ids": [ob["asset_ids"][int(i)] for i in idx],
            }
        },
        "run_times": [batch["run_times"][int(i)] for i in idx],
        "asset_ids": [batch["asset_ids"][int(i)] for i in idx],
    }
    if "targets" in batch:
        t = batch["targets"]
        out["targets"] = {k: np.asarray(v)[idx] for k, v in t.items()}
    return out


def _align_fill_targets_from_labels(
    labels_df: pd.DataFrame,
    pairs: list[tuple[pd.Timestamp, str]],
    config: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Parse C6 fill-survival label rows named ``order_fill_b<m>_filled`` / ``order_fill_b<m>_bucket``.

    If per-offset columns are not yet present, marks unobserved cells with ``label_mask = 0.0``.
    """
    n = len(pairs)
    n_off = len(config["survival"]["offset_grid_bps"])
    n_bkt = len(config["survival"]["time_bucket_edges_sec"])
    event_bucket = np.full((n, n_off), n_bkt - 1, dtype=np.int64)
    event_filled = np.zeros((n, n_off), dtype=np.float32)
    label_mask = np.zeros((n, n_off), dtype=np.float32)

    if labels_df is None or labels_df.empty:
        return {
            "event_bucket": event_bucket,
            "event_filled": event_filled,
            "label_mask": label_mask,
        }

    for i, (rt, aid) in enumerate(pairs):
        sub = labels_df.loc[(labels_df["asset_id"] == aid) & (labels_df["run_time"] == rt)]
        if sub.empty:
            continue
        for m in range(n_off):
            f_row = sub.loc[sub["label_name"] == f"order_fill_m{m}_filled"]
            b_row = sub.loc[sub["label_name"] == f"order_fill_m{m}_bucket"]
            if not f_row.empty and np.isfinite(float(f_row["value"].iloc[-1])):
                filled = float(f_row["value"].iloc[-1]) > 0.5
                event_filled[i, m] = 1.0 if filled else 0.0
                if not b_row.empty and np.isfinite(float(b_row["value"].iloc[-1])):
                    event_bucket[i, m] = int(np.clip(round(float(b_row["value"].iloc[-1])), 0, n_bkt - 1))
                label_mask[i, m] = 1.0
    return {
        "event_bucket": event_bucket,
        "event_filled": event_filled,
        "label_mask": label_mask,
    }


def train_o2(
    *,
    order_book_path: Path | str | None = None,
    labels_path: Path | str | None = None,
    scores_path: Path | str | None = None,
    config_path: Path | str | None = None,
    out_dir: Path | str | None = None,
    device: str = "cpu",
    gate_path: Path | None = None,
) -> dict[str, Any]:
    """Train Model O2 on real Parquet tables using expanding walk-forward folds."""
    require_data_gate(gate_path=gate_path)

    cfg = load_o2_config(config_path, tiny=False)
    ob_path = (
        Path(order_book_path) if order_book_path is not None else (DATA_CLEAN_DIR / "order_book.parquet")
    )
    l_path = Path(labels_path) if labels_path is not None else (DATA_LABELS_DIR / "labels.parquet")
    sc_path = Path(scores_path) if scores_path is not None else (MODELS_DIR / "oof_scores.parquet")
    save_root = Path(out_dir) if out_dir is not None else (MODELS_DIR / "o2")

    ob_df = read_parquet(ob_path, "order_book")
    labels_df = read_parquet(l_path, "labels")
    scores_df = read_parquet(sc_path, "scores") if sc_path.is_file() else pd.DataFrame()

    lbl_sub = labels_df.loc[
        labels_df["label_name"].astype(str).str.startswith("order_fill_"), ["run_time", "asset_id"]
    ].drop_duplicates()
    if lbl_sub.empty:
        raise ValueError("No O2 fill-survival labels found (expected prefix 'order_fill_').")
    pairs = [
        (row.run_time, str(row.asset_id))
        for row in lbl_sub.sort_values(["run_time", "asset_id"]).itertuples(index=False)
    ]

    splitter = ExpandingWalkForwardSplitter(model_id="O2")
    folds = splitter.split_yearly(lbl_sub["run_time"])
    if not folds:
        raise ValueError("Insufficient history to form expanding walk-forward folds for O2.")

    full_batch = build_o2_batch_from_tables(
        pairs=pairs,
        order_book=ob_df,
        scores=scores_df,
        config=cfg,
        enforce_oof_gap=True,
        allow_live=False,
    )
    full_batch["targets"] = _align_fill_targets_from_labels(labels_df, pairs, cfg)
    rt_arr = pd.DatetimeIndex(full_batch["run_times"])

    fold_results: list[dict[str, Any]] = []
    for fold in folds:
        tr_idx = np.where((rt_arr >= fold.train_start) & (rt_arr <= fold.train_end))[0]
        va_idx = np.where((rt_arr >= fold.val_start) & (rt_arr <= fold.val_end))[0]
        if len(tr_idx) == 0 or len(va_idx) == 0:
            continue
        tr_batch = _slice_o2_batch(full_batch, tr_idx)
        model = O2Model(config=cfg, trained_through=fold.train_end)
        metrics = model.fit(tr_batch, gate_path=gate_path, device=device)
        fold_dir = save_root / fold.fold_id
        model.save(fold_dir)
        fold_results.append({"fold_id": fold.fold_id, "metrics": metrics, "checkpoint": str(fold_dir)})

    return {"model_id": "O2", "folds": fold_results}


def train_smoke(
    *,
    n_samples: int = 32,
    tiny: bool = True,
    out_dir: Path | str | None = None,
    seed: int = 42,
    mix_modes: bool = True,
) -> dict[str, Any]:
    """Run a CPU-only smoke fit on synthetic dual-mode fill-survival data."""
    device = enforce_cpu_when_locked("cpu")
    cfg = load_o2_config(tiny=tiny)
    batch = make_synthetic_o2_dataset(n_samples=n_samples, seed=seed, config=cfg, mix_modes=mix_modes)
    model = O2Model(config=cfg, tiny=tiny)
    metrics = model.fit_smoke(batch)
    ckpt = None
    if out_dir is not None:
        ckpt = str(model.save(out_dir))
    return {"model_id": "O2", "device": device, "metrics": metrics, "checkpoint": ckpt}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Model O2 (Order book tracker — survival model).")
    parser.add_argument("--smoke", action="store_true", help="Run CPU-only smoke fit on fake data.")
    parser.add_argument("--config", type=str, default=None, help="Path to o2.yaml config.")
    parser.add_argument("--out-dir", type=str, default=None, help="Checkpoint output directory.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device (real training only).")
    args = parser.parse_args(argv)

    if args.smoke:
        result = train_smoke(out_dir=args.out_dir)
        print(f"O2 smoke complete: {result}")
        return

    require_data_gate()
    result = train_o2(config_path=args.config, out_dir=args.out_dir, device=args.device)
    print(f"O2 training complete: {result}")


if __name__ == "__main__":
    main()
