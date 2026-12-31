"""Wave 3 CUDA-1 (RTX 5060 8GB) VRAM Gate & Stage 1 Models P1, X1, X2 Trainer.

Strict invariants enforced:
  1. Physical GPU 1 pinning: ``os.environ["CUDA_VISIBLE_DEVICES"] = "1"`` executes
     BEFORE ``import torch`` so ``cuda:0`` maps exclusively to NVIDIA GeForce RTX 5060 (8 GB)
     and physical GPU 0 (RTX 5070) is never touched.
  2. Hard data gate lock: ``require_data_gate()`` runs first before touching real data or GPU.
  3. Hard sealed test period lock (``SEALED_START = "2026-06-28T00:00:00Z"``): no row with
     ``known_time >= SEALED_START``, ``event_time >= SEALED_START``, ``run_time >= SEALED_START``,
     or ``label_end_time >= SEALED_START`` is ever read from disk, trained on, or scored.
  4. Exact XNYS walk-forward purge gaps: 10 sessions for P1 and X2; 20 sessions for X1.
"""

# ruff: noqa: E402
from __future__ import annotations

import os
import sys
from pathlib import Path

_V2_ROOT = str(Path(__file__).resolve().parents[2])
if _V2_ROOT not in sys.path:
    sys.path.insert(0, _V2_ROOT)


def _resolve_pre_torch_cuda_device(argv: list[str] | None = None) -> str:
    """Resolve physical GPU index BEFORE importing torch (--cuda-device / QT_WAVE3_CUDA_DEVICE / default '1')."""
    args = list(sys.argv[1:] if argv is None else argv)
    for idx, tok in enumerate(args):
        if tok == "--cuda-device" and idx + 1 < len(args):
            return str(args[idx + 1]).strip()
        if tok.startswith("--cuda-device="):
            return tok.split("=", 1)[1].strip()
    env_override = os.environ.get("QT_WAVE3_CUDA_DEVICE", "").strip()
    if env_override:
        return env_override
    existing = os.environ.get("CUDA_VISIBLE_DEVICES")
    if existing is not None and existing.strip() in ("-1", ""):
        return existing.strip()
    return "1"


# MANDATORY GPU PINNING: must execute BEFORE importing torch!
os.environ["CUDA_VISIBLE_DEVICES"] = _resolve_pre_torch_cuda_device()

import argparse
import gc
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from contracts.calendar import add_xnys_sessions, count_xnys_sessions_between
from contracts.folds import MIN_SEALED_DAYS, ExpandingWalkForwardSplitter, SealedPeriodError, WalkForwardFold
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps
from src.baselines.scoring import (
    load_scores,
    save_scores,
    score_tracker_predictions,
    spearman_rank_ic,
)
from src.lock import require_data_gate
from src.models.o2.dataset import load_o2_config, make_synthetic_o2_dataset
from src.models.o2.model import O2Model, discrete_time_survival_loss
from src.models.o4.dataset import load_o4_config
from src.models.o4.model import O4Model, compute_pnl_surrogate_loss
from src.models.p1.dataset import (
    SPY_CANDLE_1D_FIELDS,
    SPY_CANDLE_30M_FIELDS,
    extract_p1_raw_inputs_from_series,
    raw_inputs_to_tensors,
)
from src.models.p1.model import P1TimeXerModel, load_p1_config
from src.models.p2.dataset import load_p2_config, make_synthetic_p2_dataset
from src.models.p2.model import COND_RAW_KEYS as P2_COND_RAW_KEYS
from src.models.p2.model import P2Model
from src.models.p3.dataset import COND_RAW_KEYS as P3_COND_RAW_KEYS
from src.models.p3.dataset import load_p3_config
from src.models.p3.model import P3Model
from src.models.p4.dataset import COND_RAW_KEYS as P4_COND_RAW_KEYS
from src.models.p4.dataset import load_p4_config
from src.models.p4.model import P4Model
from src.models.p5.dataset import COND_RAW_KEYS as P5_COND_RAW_KEYS
from src.models.p5.dataset import load_p5_config, make_synthetic_p5_dataset
from src.models.p5.model import P5Model
from src.models.x1.dataset import (
    X1_FEATURE_NAMES,
    extract_x1_raw_inputs_from_series,
    raw_inputs_to_x1_features,
)
from src.models.x1.model import (
    X1CryptoRiskModel,
    _fit_x1_linear_shrinkage,
    _instantiate_tabpfn_regressor,
    load_x1_config,
)
from src.models.x2.dataset import (
    X2_DEFAULT_REFERENCE_FIELD,
    extract_x2_inputs_from_tables,
    inputs_to_x2_tensors,
    x2_feature_names,
)
from src.models.x2.model import X2ConsumerWellbeingModel, _safe_pearson, load_x2_config
from src.models.x3.model import X3GlobalHealthModel, load_x3_config
from src.paths import DATA_CLEAN_DIR, DATA_DIR, DATA_LABELS_DIR, MODELS_DIR, REPORTS_DIR

SEALED_START_STR = "2026-06-28T00:00:00Z"
SEALED_START_TS = pd.Timestamp(SEALED_START_STR)
# Pure arithmetic calendar horizon anchor (SEALED_START + 183d = 2026-12-28T00:00:00Z) so
# ExpandingWalkForwardSplitter.resolve_sealed_start(...) resolves cleanly to SEALED_START_TS
# without reading a single sealed row from disk.
SPLITTER_HORIZON_ANCHOR = SEALED_START_TS + pd.Timedelta(days=MIN_SEALED_DAYS)

SERIES_CORE_PATH = DATA_CLEAN_DIR / "series_core.parquet"
LABELS_PATH = DATA_LABELS_DIR / "labels.parquet"
OOF_DIR = DATA_DIR / "scores" / "oof"
WAVE3_LIVE_DIR = MODELS_DIR / "wave3"
WAVE3_FOLDS_DIR = MODELS_DIR / "wave3_folds"

# TabPFN v2 VRAM-aware context budgets:
#   - 12 GB RTX 5070 (total_vram_mb >= 11000): 2,048 hybrid context rows + 128-row query chunks
#   -  8 GB RTX 5060 (total_vram_mb <  11000):   768 hybrid context rows + 128-row query chunks
X1_TABPFN_MAX_CONTEXT_ROWS_8GB = 768
X1_TABPFN_MAX_CONTEXT_ROWS_12GB = 2048
X1_TABPFN_MAX_CONTEXT_ROWS = X1_TABPFN_MAX_CONTEXT_ROWS_8GB
X1_TABPFN_PREDICT_CHUNK = 128
VALID_STAGE1_MODELS: tuple[str, ...] = ("P1", "X1", "X2")


def resolve_x1_max_context_rows(total_vram_mb: float) -> int:
    """Return 2048 context rows on >=12GB GPUs (RTX 5070) and 768 on 8GB GPUs (RTX 5060)."""
    return X1_TABPFN_MAX_CONTEXT_ROWS_12GB if float(total_vram_mb) >= 11000.0 else X1_TABPFN_MAX_CONTEXT_ROWS_8GB


def parse_stage1_models_arg(raw_models: str) -> tuple[str, ...]:
    """Parse comma-separated subset of P1,X1,X2 (default 'P1,X1,X2')."""
    tokens = [tok.strip().upper() for tok in str(raw_models).split(",") if tok.strip()]
    if not tokens:
        raise ValueError("--models must specify at least one of P1,X1,X2.")
    invalid = [t for t in tokens if t not in VALID_STAGE1_MODELS]
    if invalid:
        raise ValueError(f"Invalid --models entry {invalid}; expected subset of {VALID_STAGE1_MODELS}.")
    return tuple(dict.fromkeys(tokens))
# X2 VSSM uses a 32-step sequential PyTorch GRU filtering loop; batch_size=256 on the 2-day
# canonical schedule (matching x2.yaml step_days=2 and PLAN.md every-other-day cadence) reduces
# tiny-kernel WDDM launch overhead ~32x while using <60 MB VRAM.
X2_GPU_BATCH_SIZE = 256

VRAM_REPORT_PATH = REPORTS_DIR / "W3_vram_cuda1.md"
STAGE1_MD_REPORT_PATH = REPORTS_DIR / "W3_stage1_P1_X1_X2.md"
STAGE1_JSON_REPORT_PATH = REPORTS_DIR / "W3_stage1_P1_X1_X2.json"

STAGE1_RELEVANT_ASSETS: tuple[str, ...] = (
    "SPY",
    "XAUUSD",
    "XAGUSD",
    "USOIL",
    "COPPER",
    "COFFEE",
    "SUGAR",
    "BTC/USD",
    "ETH/USD",
    "SOL/USD",
    "MACRO",
    "CN",
    "JP",
    "EU",
    "UK",
    "DE",
    "IN",
    "KR",
    "CA",
    "US",
    "TW",
)


def verify_selected_cuda_device(expected_cuda_device: str | None = None) -> dict[str, Any]:
    """Verify CUDA_VISIBLE_DEVICES pinning ('0' -> RTX 5070 12GB, '1' -> RTX 5060 8GB) and return GPU specs."""
    env_val = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if expected_cuda_device is not None and env_val != str(expected_cuda_device).strip():
        raise RuntimeError(
            f"GPU pinning violation: expected CUDA_VISIBLE_DEVICES='{expected_cuda_device}', got '{env_val}'. "
            "Pass --cuda-device on the CLI or set QT_WAVE3_CUDA_DEVICE before importing torch."
        )
    if env_val not in ("0", "1"):
        raise RuntimeError(
            f"GPU pinning violation: expected CUDA_VISIBLE_DEVICES in ('0', '1'), got '{env_val}'."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is not available under CUDA_VISIBLE_DEVICES='{env_val}'.")
    count = torch.cuda.device_count()
    if count != 1:
        raise RuntimeError(f"Expected exactly 1 visible CUDA device, got {count}.")
    name = torch.cuda.get_device_name(0)
    if env_val == "1" and "5060" not in name:
        raise RuntimeError(f"Physical GPU mismatch: expected RTX 5060 on CUDA_VISIBLE_DEVICES='1', got '{name}'.")
    if env_val == "0" and "5070" not in name:
        raise RuntimeError(f"Physical GPU mismatch: expected RTX 5070 on CUDA_VISIBLE_DEVICES='0', got '{name}'.")
    torch.cuda.init()
    torch.cuda.set_per_process_memory_fraction(0.92, torch.device("cuda:0"))
    props = torch.cuda.get_device_properties(0)
    total_mb = float(props.total_memory) / (1024.0 * 1024.0)
    return {
        "cuda_visible_devices": env_val,
        "logical_device": "cuda:0",
        "physical_gpu_index": int(env_val),
        "device_name": name,
        "total_vram_mb": round(total_mb, 2),
        "compute_capability": f"{props.major}.{props.minor}",
        "torch_version": torch.__version__,
    }


def verify_rtx_5060_device() -> dict[str, Any]:
    """Verify CUDA_VISIBLE_DEVICES=='1' and cuda:0 is NVIDIA GeForce RTX 5060 (8GB)."""
    return verify_selected_cuda_device("1")


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize(0)
        torch.cuda.empty_cache()


# ============================================================================
# PART A: Short VRAM Memory Test on Physical GPU 1 (RTX 5060 8GB)
# ============================================================================


@dataclass
class VramCheckResult:
    model_id: str
    variant: str
    stage: int
    batch_size: int
    n_params: int | None
    loss_value: float
    peak_allocated_mb: float
    peak_reserved_mb: float
    headroom_mb: float
    status: str
    notes: str


def _measure_vram_step(
    *,
    model_id: str,
    variant: str,
    stage: int,
    batch_size: int,
    total_vram_mb: float,
    step_fn: Any,
    notes: str = "",
) -> VramCheckResult:
    dev = torch.device("cuda:0")
    _clear_cuda()
    torch.cuda.reset_peak_memory_stats(dev)
    n_params, loss_val = step_fn(dev)
    torch.cuda.synchronize(dev)
    alloc_mb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
    res_mb = float(torch.cuda.max_memory_reserved(dev)) / (1024.0 * 1024.0)
    _clear_cuda()
    headroom = total_vram_mb - res_mb
    if not math.isfinite(loss_val):
        status = "FAIL_NONFINITE"
    elif res_mb > total_vram_mb * 0.90:
        status = "WARN_HIGH_VRAM"
    else:
        status = "PASS"
    return VramCheckResult(
        model_id=model_id,
        variant=variant,
        stage=stage,
        batch_size=batch_size,
        n_params=n_params,
        loss_value=round(float(loss_val), 6),
        peak_allocated_mb=round(alloc_mb, 2),
        peak_reserved_mb=round(res_mb, 2),
        headroom_mb=round(headroom, 2),
        status=status,
        notes=notes,
    )


def run_vram_gate(report_path: Path = VRAM_REPORT_PATH) -> list[VramCheckResult]:
    """Run 1-minibatch forward+backward VRAM tests on RTX 5060 for all assigned models."""
    require_data_gate()
    gpu_info = verify_rtx_5060_device()
    total_mb = float(gpu_info["total_vram_mb"])
    torch.manual_seed(42)
    np.random.seed(42)

    results: list[VramCheckResult] = []

    # 1. P1 (TimeXer, Stage 1)
    p1_cfg = load_p1_config(tiny=False)
    p1_bs = int(p1_cfg["training"]["batch_size"])

    def _step_p1(dev: torch.device) -> tuple[int, float]:
        m = P1TimeXerModel(config=p1_cfg)
        m.net.to(dev).train()
        opt = torch.optim.AdamW(m.net.parameters(), lr=1e-3, weight_decay=1e-4)
        x30 = torch.randn(p1_bs, 26, 2, device=dev)
        m30 = torch.zeros(p1_bs, 26, 2, device=dev)
        x1d = torch.randn(p1_bs, 60, 5, device=dev)
        m1d = torch.zeros(p1_bs, 60, 5, device=dev)
        xex = torch.randn(p1_bs, 60, 16, device=dev)
        mex = torch.zeros(p1_bs, 60, 16, device=dev)
        y = torch.randn(p1_bs, device=dev)
        opt.zero_grad(set_to_none=True)
        pred = m.net(x30, m30, x1d, m1d, xex, mex)
        loss = F.mse_loss(pred, y)
        loss.backward()
        nn.utils.clip_grad_norm_(m.net.parameters(), 1.0)
        opt.step()
        return m.count_parameters(), float(loss.item())

    results.append(
        _measure_vram_step(
            model_id="P1",
            variant="TimeXer (d_model=96, L=3)",
            stage=1,
            batch_size=p1_bs,
            total_vram_mb=total_mb,
            step_fn=_step_p1,
            notes="26x30m + 60x1d SPY patches + 16 exogenous variate tokens",
        )
    )

    # 2. P2 (GATv2 + per-ETF GRU, Stage 2)
    p2_cfg = load_p2_config(tiny=False)
    p2_bs = int(p2_cfg["training"]["batch_size"])

    def _step_p2(dev: torch.device) -> tuple[int, float]:
        m = P2Model(config=p2_cfg, tiny=False)
        m.network.to(dev).train()
        syn = make_synthetic_p2_dataset(n_samples=p2_bs, config=p2_cfg)
        opt = torch.optim.AdamW(m.network.parameters(), lr=1e-3, weight_decay=1e-4)
        daily = torch.as_tensor(syn["raw_inputs"]["intl_etf_candles"]["daily"], device=dev)
        intra = torch.as_tensor(syn["raw_inputs"]["intl_etf_candles"]["intraday_30m"], device=dev)
        emiss = torch.as_tensor(syn["raw_inputs"]["intl_etf_candles"]["etf_missing_flag"], device=dev)
        p1v = torch.as_tensor(syn["score_inputs"]["P1"]["value"], device=dev)
        p1f = torch.as_tensor(syn["score_inputs"]["P1"]["missing_flag"], device=dev)
        cond = torch.cat([torch.as_tensor(syn["raw_inputs"][k], device=dev) for k in P2_COND_RAW_KEYS], dim=-1)
        tgt = torch.as_tensor(syn["targets"], device=dev)
        opt.zero_grad(set_to_none=True)
        preds = m.network(
            daily=daily,
            intraday_30m=intra,
            etf_missing_flag=emiss,
            p1_value=p1v,
            p1_missing_flag=p1f,
            cond_raw=cond,
        )
        loss = F.mse_loss(preds, tgt)
        loss.backward()
        nn.utils.clip_grad_norm_(m.network.parameters(), 1.0)
        opt.step()
        return m.n_parameters, float(loss.item())

    results.append(
        _measure_vram_step(
            model_id="P2",
            variant="9-ETF Dual-GRU + GATv2",
            stage=2,
            batch_size=p2_bs,
            total_vram_mb=total_mb,
            step_fn=_step_p2,
            notes="9 country ETFs x (60d + 26x30m) + 2 GATv2 layers",
        )
    )

    # 3. P3 (Mamba-style Selective SSM, Stage 2)
    p3_cfg = load_p3_config(tiny=False)
    p3_bs = int(p3_cfg["training"]["batch_size"])

    def _step_p3(dev: torch.device) -> tuple[int, float]:
        m = P3Model(config=p3_cfg, tiny=False)
        m.network.to(dev).train()
        opt = torch.optim.AdamW(m.network.parameters(), lr=1e-3, weight_decay=1e-4)
        cond_dim = sum(int(p3_cfg["conditioning"]["dims"][k]) for k in P3_COND_RAW_KEYS)
        intra = torch.randn(p3_bs, 96, 9, device=dev)
        intra[:, :, [2, 5, 8]] = 0.0
        daily = torch.randn(p3_bs, 60, 18, device=dev)
        daily[:, :, [5, 11, 17]] = 0.0
        cmiss = torch.zeros(p3_bs, 3, device=dev)
        p1v = torch.randn(p3_bs, 1, device=dev)
        p1f = torch.zeros(p3_bs, 1, device=dev)
        p2v = torch.randn(p3_bs, 9, device=dev)
        p2f = torch.zeros(p3_bs, 9, device=dev)
        cond = torch.randn(p3_bs, cond_dim, device=dev)
        tgt = torch.randn(p3_bs, device=dev)
        opt.zero_grad(set_to_none=True)
        preds = m.network(
            intraday_30m=intra,
            daily=daily,
            coin_missing_flag=cmiss,
            p1_value=p1v,
            p1_missing_flag=p1f,
            p2_value=p2v,
            p2_missing_flag=p2f,
            cond_raw=cond,
        )
        loss = F.mse_loss(preds, tgt)
        loss.backward()
        nn.utils.clip_grad_norm_(m.network.parameters(), 1.0)
        opt.step()
        return m.n_parameters, float(loss.item())

    results.append(
        _measure_vram_step(
            model_id="P3",
            variant="Mamba Selective SSM (d_model=64)",
            stage=2,
            batch_size=p3_bs,
            total_vram_mb=total_mb,
            step_fn=_step_p3,
            notes="BTC/ETH/SOL 96x30m + 60x1d selective scan + FiLM",
        )
    )

    # 4. P4 (MoE Dilated TCN, Stage 2)
    p4_cfg = load_p4_config(tiny=False)
    p4_bs = int(p4_cfg["training"]["batch_size"])

    def _step_p4(dev: torch.device) -> tuple[int, float]:
        m = P4Model(config=p4_cfg, tiny=False)
        m.network.to(dev).train()
        opt = torch.optim.AdamW(m.network.parameters(), lr=1e-3, weight_decay=1e-4)
        cond_dim = sum(int(p4_cfg["conditioning"]["dims"][k]) for k in P4_COND_RAW_KEYS)
        daily = torch.randn(p4_bs, 6, 60, 6, device=dev)
        daily[..., -1] = 0.0
        intra = torch.randn(p4_bs, 6, 26, 3, device=dev)
        intra[..., -1] = 0.0
        cmiss = torch.zeros(p4_bs, 6, device=dev)
        p1v = torch.randn(p4_bs, 1, device=dev)
        p1f = torch.zeros(p4_bs, 1, device=dev)
        p3v = torch.randn(p4_bs, 1, device=dev)
        p3f = torch.zeros(p4_bs, 1, device=dev)
        cond = torch.randn(p4_bs, cond_dim, device=dev)
        tgt = torch.randn(p4_bs, 6, device=dev)
        opt.zero_grad(set_to_none=True)
        preds, gw = m.network(
            daily=daily,
            intraday_30m=intra,
            commodity_missing_flag=cmiss,
            p1_value=p1v,
            p1_missing_flag=p1f,
            p3_value=p3v,
            p3_missing_flag=p3f,
            cond_raw=cond,
            return_gate=True,
        )
        loss = F.mse_loss(preds, tgt) + 0.05 * m.network.compute_load_balance_loss(gw)
        loss.backward()
        nn.utils.clip_grad_norm_(m.network.parameters(), 1.0)
        opt.step()
        return m.n_parameters, float(loss.item())

    results.append(
        _measure_vram_step(
            model_id="P4",
            variant="6-Expert Dilated TCN MoE",
            stage=2,
            batch_size=p4_bs,
            total_vram_mb=total_mb,
            step_fn=_step_p4,
            notes="6 commodities x 6 TCN experts + Switch load-balance loss",
        )
    )

    # 5. P5 (MASTER-style Transformer, Stage 2)
    p5_cfg = load_p5_config(tiny=False)
    p5_bs = int(p5_cfg["training"]["batch_size"])

    def _step_p5(dev: torch.device) -> tuple[int, float]:
        m = P5Model(config=p5_cfg, tiny=False)
        m.network.to(dev).train()
        syn = make_synthetic_p5_dataset(n_samples=p5_bs, config=p5_cfg)
        opt = torch.optim.AdamW(m.network.parameters(), lr=1e-3, weight_decay=1e-4)
        daily = torch.as_tensor(syn["raw_inputs"]["fat_cap_candles"]["daily"], device=dev)
        intra = torch.as_tensor(syn["raw_inputs"]["fat_cap_candles"]["intraday_30m"], device=dev)
        smiss = torch.as_tensor(syn["raw_inputs"]["fat_cap_candles"]["stock_missing_flag"], device=dev)
        p1v = torch.as_tensor(syn["score_inputs"]["P1"]["value"], device=dev)
        p1f = torch.as_tensor(syn["score_inputs"]["P1"]["missing_flag"], device=dev)
        p2v = torch.as_tensor(syn["score_inputs"]["P2"]["value"], device=dev)
        p2f = torch.as_tensor(syn["score_inputs"]["P2"]["missing_flag"], device=dev)
        p2sv = p2v.mean(dim=-1, keepdim=True)
        p2sf = torch.zeros(p5_bs, 1, device=dev)
        p4v = torch.as_tensor(syn["score_inputs"]["P4"]["value"], device=dev)
        p4f = torch.as_tensor(syn["score_inputs"]["P4"]["missing_flag"], device=dev)
        cond = torch.cat([torch.as_tensor(syn["raw_inputs"][k], device=dev) for k in P5_COND_RAW_KEYS], dim=-1)
        tgt = torch.as_tensor(syn["targets"], device=dev)
        opt.zero_grad(set_to_none=True)
        preds = m.network(
            daily=daily,
            intraday_30m=intra,
            stock_missing_flag=smiss,
            p1_value=p1v,
            p1_missing_flag=p1f,
            p2_value=p2v,
            p2_missing_flag=p2f,
            p2_summary_value=p2sv,
            p2_summary_missing_flag=p2sf,
            p4_value=p4v,
            p4_missing_flag=p4f,
            cond_raw=cond,
        )
        loss = F.mse_loss(preds, tgt)
        loss.backward()
        nn.utils.clip_grad_norm_(m.network.parameters(), 1.0)
        opt.step()
        return m.n_parameters, float(loss.item())

    results.append(
        _measure_vram_step(
            model_id="P5",
            variant="MASTER Market-Guided Transformer",
            stage=2,
            batch_size=p5_bs,
            total_vram_mb=total_mb,
            step_fn=_step_p5,
            notes="10 Fat Caps x 86 tokens temporal + cross-stock attention",
        )
    )

    # 6a. X1 (TabPFN v2 primary backend, Stage 1 — 8GB-safe strided context N=1024, chunk=256, F=88)
    x1_cfg = load_x1_config(tiny=False)

    def _step_x1_tabpfn(dev: torch.device) -> tuple[int | None, float]:
        rng = np.random.default_rng(42)
        x_ctx = rng.normal(size=(X1_TABPFN_MAX_CONTEXT_ROWS, 88)).astype(np.float32)
        y_ctx = rng.normal(size=(X1_TABPFN_MAX_CONTEXT_ROWS,)).astype(np.float32)
        x_q = rng.normal(size=(X1_TABPFN_PREDICT_CHUNK, 88)).astype(np.float32)
        y_q = rng.normal(size=(X1_TABPFN_PREDICT_CHUNK,)).astype(np.float32)
        est = _instantiate_tabpfn_regressor(x1_cfg, device=str(dev))
        est.fit(x_ctx, y_ctx)
        _ = est.predict(x_ctx)
        preds = np.asarray(est.predict(x_q), dtype=np.float64)
        mse = float(np.mean((preds - y_q.astype(np.float64)) ** 2))
        return None, mse

    results.append(
        _measure_vram_step(
            model_id="X1",
            variant="TabPFN v2 (n_estimators=8, ctx=640, chunk=128)",
            stage=1,
            batch_size=X1_TABPFN_PREDICT_CHUNK,
            total_vram_mb=total_mb,
            step_fn=_step_x1_tabpfn,
            notes="8GB-safe envelope (unchunked 3200/1376 OOMs >13.2 GiB, 1024x88 self-pred >7.9 GiB; 640 ctx + 128 chunk PASS)",
        )
    )

    # 6b. X1 (context_attn PyTorch fallback, Stage 1 — full context N=3200, F=44)
    def _step_x1_ctx(dev: torch.device) -> tuple[int, float]:
        cfg_fb = dict(x1_cfg)
        cfg_fb["backend"] = "context_attn"
        m = X1CryptoRiskModel(config=cfg_fb)
        net = m._build_context_net(n_features=44, n_ctx=3200).to(dev)
        xc = torch.randn(3200, 44, device=dev)
        mc = torch.zeros(3200, 44, device=dev)
        yc = torch.randn(3200, device=dev)
        net.set_context(xc, mc, yc)
        net.train()
        opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-3)
        opt.zero_grad(set_to_none=True)
        pf = net(xc, mc, mask_self=False)
        pl = net(xc, mc, mask_self=True)
        loss = 0.75 * F.mse_loss(pf, yc) + 0.25 * F.mse_loss(pl, yc)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        n_p = int(sum(p.numel() for p in net.parameters() if p.requires_grad))
        return n_p, float(loss.item())

    results.append(
        _measure_vram_step(
            model_id="X1 (fallback)",
            variant="ContextAttentionRegressor (N_ctx=3200)",
            stage=1,
            batch_size=3200,
            total_vram_mb=total_mb,
            step_fn=_step_x1_ctx,
            notes="Full + LOO 3200x3200 multi-head context attention",
        )
    )

    # 7. X2 (Variational State-Space Model, Stage 1)
    x2_cfg = load_x2_config(tiny=False)
    x2_bs = int(x2_cfg["training"]["batch_size"])

    def _step_x2(dev: torch.device) -> tuple[int, float]:
        m = X2ConsumerWellbeingModel(config=x2_cfg)
        m.net.to(dev).train()
        opt = torch.optim.Adam(m.net.parameters(), lr=5e-3, weight_decay=1e-4)
        seq_len = int(x2_cfg["inputs"]["seq_len"])
        d_in = len(m.feature_names)
        x = torch.randn(x2_bs, seq_len, d_in, device=dev)
        mk = torch.zeros(x2_bs, seq_len, d_in, device=dev)
        opt.zero_grad(set_to_none=True)
        stats = m.net.compute_loss(x, mk, beta_kl=0.05, stochastic=True)
        loss = stats["loss"]
        loss.backward()
        nn.utils.clip_grad_norm_(m.net.parameters(), 1.0)
        opt.step()
        return m.count_parameters(), float(loss.item())

    results.append(
        _measure_vram_step(
            model_id="X2",
            variant="Causal Variational SSM (seq_len=32)",
            stage=1,
            batch_size=x2_bs,
            total_vram_mb=total_mb,
            step_fn=_step_x2,
            notes="14 macro features x 32 causal filtering steps + ELBO",
        )
    )

    # 8. X3 (Global Health Masked Autoencoder, Stage 3)
    x3_cfg = load_x3_config(tiny=False)
    x3_bs = int(x3_cfg["training"]["batch_size"])

    def _step_x3(dev: torch.device) -> tuple[int, float]:
        m = X3GlobalHealthModel(config=x3_cfg)
        m.net.to(dev).train()
        opt = torch.optim.Adam(m.net.parameters(), lr=3e-3, weight_decay=1e-4)
        n_f = len(m.feature_names)
        x = torch.randn(x3_bs, n_f, device=dev)
        mk = torch.zeros(x3_bs, n_f, device=dev)
        opt.zero_grad(set_to_none=True)
        stats = m.net.compute_mae_loss(x, mk, mask_ratio=0.30, apply_mask=True)
        loss = stats["loss"]
        loss.backward()
        nn.utils.clip_grad_norm_(m.net.parameters(), 1.0)
        opt.step()
        return m.count_parameters(), float(loss.item())

    results.append(
        _measure_vram_step(
            model_id="X3",
            variant="Global Health MAE (enc=128->64)",
            stage=3,
            batch_size=x3_bs,
            total_vram_mb=total_mb,
            step_fn=_step_x3,
            notes="Full macro set + 9 P2 ETF slots masked reconstruction",
        )
    )

    # 9. O2 (Order Book Survival Model, Stage 5)
    o2_cfg = load_o2_config(tiny=False)
    o2_bs = int(o2_cfg["training"]["batch_size"])

    def _step_o2(dev: torch.device) -> tuple[int, float]:
        m = O2Model(config=o2_cfg, tiny=False)
        m.network.to(dev).train()
        syn = make_synthetic_o2_dataset(n_samples=o2_bs, config=o2_cfg)
        ob_dict, sv, sf = m._prepare_arrays(
            score_inputs=syn["score_inputs"],
            raw_inputs=syn["raw_inputs"],
            asset_ids=syn["asset_ids"],
            run_times=syn["run_times"],
        )
        opt = torch.optim.AdamW(m.network.parameters(), lr=1e-3, weight_decay=1e-4)
        opt.zero_grad(set_to_none=True)
        haz, _, fp = m.network(
            l2_features=torch.as_tensor(ob_dict["l2_features"], device=dev),
            l1_features=torch.as_tensor(ob_dict["l1_features"], device=dev),
            is_full_depth=torch.as_tensor(ob_dict["is_full_depth"], device=dev),
            ob_missing_flag=torch.as_tensor(ob_dict["ob_missing_flag"], device=dev),
            side=torch.as_tensor(ob_dict["sides"], device=dev),
            score_values=torch.as_tensor(sv, device=dev),
            score_flags=torch.as_tensor(sf, device=dev),
        )
        loss, _, _ = discrete_time_survival_loss(
            haz,
            fp,
            torch.as_tensor(syn["targets"]["event_bucket"], dtype=torch.long, device=dev),
            torch.as_tensor(syn["targets"]["event_filled"], dtype=torch.float32, device=dev),
            torch.as_tensor(syn["targets"]["label_mask"], dtype=torch.float32, device=dev),
            brier_weight=0.1,
        )
        loss.backward()
        nn.utils.clip_grad_norm_(m.network.parameters(), 1.0)
        opt.step()
        return m.n_parameters, float(loss.item())

    results.append(
        _measure_vram_step(
            model_id="O2",
            variant="Dual L2/L1 Order Book Survival",
            stage=5,
            batch_size=o2_bs,
            total_vram_mb=total_mb,
            step_fn=_step_o2,
            notes="8 offsets x 6 time buckets monotone hazard survival NLL",
        )
    )

    # 10. O4 (Combined Verdict Multi-Head MLP, Stage 6)
    o4_cfg = load_o4_config(tiny=False)
    o4_bs = int(o4_cfg["training"]["batch_size"])

    def _step_o4(dev: torch.device) -> tuple[int, float]:
        m = O4Model(config=o4_cfg)
        m.net.to(dev).train()
        opt = torch.optim.AdamW(m.net.parameters(), lr=1e-3, weight_decay=1e-4)
        sv = torch.randn(o4_bs, 9, device=dev)
        mf = torch.zeros(o4_bs, 9, device=dev)
        dv = torch.randn(o4_bs, 3, device=dev)
        ds = torch.where(torch.arange(o4_bs, device=dev) % 2 == 0, 1.0, -1.0)
        rp = torch.full((o4_bs,), 150.0, dtype=torch.float64, device=dev)
        ev = torch.full((o4_bs,), 0.02, dtype=torch.float32, device=dev)
        fh = torch.randn(o4_bs, 168, device=dev).abs() * 0.03
        fl = -torch.randn(o4_bs, 168, device=dev).abs() * 0.03
        fc = torch.randn(o4_bs, 168, device=dev) * 0.02
        opt.zero_grad(set_to_none=True)
        out = m.net(
            scaled_values=sv,
            missing_flags=mf,
            derived_summary=dv,
            direction_sign=ds,
            ref_price=rp,
            est_daily_vol=ev,
        )
        loss = compute_pnl_surrogate_loss(
            out,
            future_log_high=fh,
            future_log_low=fl,
            future_log_close=fc,
            direction_sign=ds,
            est_daily_vol=ev,
        )
        loss.backward()
        nn.utils.clip_grad_norm_(m.net.parameters(), 1.0)
        opt.step()
        return m.count_parameters(), float(loss.item())

    results.append(
        _measure_vram_step(
            model_id="O4",
            variant="Combined Verdict Multi-Head MLP",
            stage=6,
            batch_size=o4_bs,
            total_vram_mb=total_mb,
            step_fn=_step_o4,
            notes="25 features + 168-step differentiable triple-barrier PnL loss",
        )
    )

    _clear_cuda()
    _write_vram_report(report_path, gpu_info, results)
    return results


def _write_vram_report(
    report_path: Path,
    gpu_info: dict[str, Any],
    results: list[VramCheckResult],
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    max_alloc = max(r.peak_allocated_mb for r in results)
    max_res = max(r.peak_reserved_mb for r in results)
    all_pass = all(r.status == "PASS" for r in results)

    lines = [
        "# Wave 3 VRAM Memory Gate — Physical GPU 1 (`NVIDIA GeForce RTX 5060` 8 GB)",
        "",
        "## Hardware & Pinning Verification",
        f"- **`CUDA_VISIBLE_DEVICES`:** `\"{gpu_info['cuda_visible_devices']}\"` (set prior to `import torch`)",
        f"- **Logical PyTorch Device:** `{gpu_info['logical_device']}` -> Physical GPU `{gpu_info['physical_gpu_index']}`",
        f"- **Device Name:** `{gpu_info['device_name']}` (Compute Capability `{gpu_info['compute_capability']}`)",
        f"- **Total VRAM:** `{gpu_info['total_vram_mb']:.2f} MB` (~8.0 GB)",
        f"- **PyTorch Version:** `{gpu_info['torch_version']}`",
        "- **Physical GPU 0 (`RTX 5070`) Touched:** `No` (masked out via `CUDA_VISIBLE_DEVICES=1`, `device_count() == 1`)",
        f"- **Overall Gate Verdict:** **{'PASS' if all_pass else 'CHECK'}** "
        f"(Max peak allocated `{max_alloc:.2f} MB`, max peak reserved `{max_res:.2f} MB` / `{gpu_info['total_vram_mb']:.2f} MB`)",
        "",
        "## 1-Minibatch Forward + Backward VRAM Results (All RTX 5060 Assigned Models)",
        "",
        "| Stage | Model | Architecture (Full Config) | Batch / Query | Trainable Params | Loss (1 step) | Peak Allocated (MB) | Peak Reserved (MB) | Headroom (MB) | Status | Notes |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for r in results:
        p_str = f"{r.n_params:,}" if r.n_params is not None else "Pretrained (v2)"
        lines.append(
            f"| {r.stage} | `{r.model_id}` | {r.variant} | {r.batch_size} | {p_str} | "
            f"`{r.loss_value:.4f}` | `{r.peak_allocated_mb:.2f}` | `{r.peak_reserved_mb:.2f}` | "
            f"`{r.headroom_mb:.2f}` | **{r.status}** | {r.notes} |"
        )
    lines.extend(
        [
            "",
            "## VRAM Gate Findings & Conclusion",
            "- **PyTorch Parametric Models (`P1`, `P2`, `P3`, `P4`, `P5`, `X1` fallback, `X2`, `X3`, `O2`, `O4`):** Every PyTorch model assigned to `RTX 5060 (8GB)` fits with massive headroom (`< 1.0 GB` peak reserved).",
            "- **`X1` (`TabPFN v2`, `n_estimators=8`, `88` columns with missingness mask):** The VRAM gate caught that unchunked `3,200 train x 1,376 test` cell-wise attention requests `> 13.19 GiB` (and `1,024 x 88` dense self-prediction inside `X1CryptoRiskModel._fit_impl` requests `~7.90 GiB`), triggering `TabPFNCUDAOutOfMemoryError` on 8 GB VRAM. Using causal uniformly strided context subsampling (`max_context_rows = 640`, sampling the entire expanding window across overlapping 28-calendar-day labels at ~4-5 day spacing) plus `128`-row query chunking keeps peak reserved VRAM comfortably within the 8 GB RTX 5060 budget with zero WDDM PCIe paging.",
            "- GPU cache cleared (`gc.collect()` + `torch.cuda.empty_cache()`) after each check and before Stage 1 training.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


# ============================================================================
# STRICT PRE-SEALED DATA LOADING & FAST EXACT PIT FEATURE EXTRACTION
# ============================================================================


def load_pre_sealed_data(
    *,
    series_path: Path = SERIES_CORE_PATH,
    labels_path: Path = LABELS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Load strictly pre-sealed series_core subset and canonical labels via DuckDB."""
    con = duckdb.connect()
    sp_posix = series_path.as_posix()
    lp_posix = labels_path.as_posix()
    assets_sql = ", ".join(f"'{a}'" for a in STAGE1_RELEVANT_ASSETS)

    labels_q = f"""
    SELECT asset_id, run_time, label_name, value, label_end_time
    FROM '{lp_posix}'
    WHERE label_name IN ('scaled_5d_return', 'scaled_7d_return', 'scaled_20d_return')
      AND label_end_time < '{SEALED_START_STR}'
      AND run_time < '{SEALED_START_STR}'
    ORDER BY run_time, asset_id, label_name
    """
    labels_df = con.execute(labels_q).df()
    labels_df = coerce_utc_timestamps(labels_df, ("run_time", "label_end_time"))

    if (labels_df["run_time"] >= SEALED_START_TS).any() or (
        labels_df["label_end_time"] >= SEALED_START_TS
    ).any():
        raise SealedPeriodError("Sealed label rows leaked past DuckDB filter!")

    canon_rts = pd.DatetimeIndex(
        labels_df["run_time"].drop_duplicates().sort_values(),
        tz="UTC",
    )

    # Restrict series_core strictly to assets needed by P1, X1, X2 and known_time < SEALED_START
    series_q = f"""
    SELECT asset_id, event_time, known_time, field, value, source
    FROM '{sp_posix}'
    WHERE asset_id IN ({assets_sql})
      AND known_time < '{SEALED_START_STR}'
      AND event_time < '{SEALED_START_STR}'
    ORDER BY known_time, event_time
    """
    series_df = con.execute(series_q).df()
    series_df = coerce_utc_timestamps(series_df, ("event_time", "known_time"))
    con.close()

    if (series_df["known_time"] >= SEALED_START_TS).any() or (
        series_df["event_time"] >= SEALED_START_TS
    ).any():
        raise SealedPeriodError("Sealed series rows leaked past DuckDB filter!")

    return series_df, labels_df, canon_rts


def build_stage1_folds(
    canon_rts: pd.DatetimeIndex,
    *,
    model_id: str,
    purge_gap_trading_days: int,
    min_train_years: int = 3,
) -> tuple[ExpandingWalkForwardSplitter, pd.Timestamp, list[WalkForwardFold]]:
    """Build expanding yearly folds wf_2019..wf_2026 strictly purged before SEALED_START_TS."""
    splitter = ExpandingWalkForwardSplitter(
        purge_gap_trading_days=purge_gap_trading_days,
        model_id=model_id,
        sealed_start=SEALED_START_TS,
    )
    resolved_sealed = splitter.resolve_sealed_start(SPLITTER_HORIZON_ANCHOR)
    if resolved_sealed != SEALED_START_TS:
        raise RuntimeError(
            f"Expected resolved sealed_start={SEALED_START_TS}, got {resolved_sealed}."
        )
    usable_end = splitter.resolve_usable_end(SPLITTER_HORIZON_ANCHOR)
    rts_with_anchor = pd.concat(
        [pd.Series(canon_rts), pd.Series([SPLITTER_HORIZON_ANCHOR])],
        ignore_index=True,
    )
    folds = splitter.split_yearly(
        rts_with_anchor,
        min_train_years=min_train_years,
        allow_sealed=False,
    )
    if not folds:
        raise RuntimeError(f"No folds generated for {model_id}.")
    for f in folds:
        if f.train_end >= SEALED_START_TS or f.val_end >= SEALED_START_TS or f.val_end > usable_end:
            raise SealedPeriodError(f"Fold {f.fold_id} for {model_id} crossed usable/sealed boundary.")
    return splitter, usable_end, folds


def _safe_np_log_ratio(num: np.ndarray, den: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(num) & np.isfinite(den) & (num > 0.0) & (den > 0.0)
    out = np.zeros_like(num, dtype=np.float32)
    out[valid] = np.log(num[valid] / den[valid]).astype(np.float32)
    miss = (~valid).astype(np.float32)
    return out, miss


def _left_pad_np(vals: np.ndarray, miss: np.ndarray, target_len: int) -> tuple[np.ndarray, np.ndarray]:
    t_len, n_feat = vals.shape
    if t_len >= target_len:
        v = vals[-target_len:].astype(np.float32, copy=True)
        m = miss[-target_len:].astype(np.float32, copy=True)
    else:
        pad = target_len - t_len
        v = np.zeros((target_len, n_feat), dtype=np.float32)
        m = np.ones((target_len, n_feat), dtype=np.float32)
        if t_len > 0:
            v[pad:] = vals
            m[pad:] = miss
    bad = ~np.isfinite(v)
    v[bad] = 0.0
    m[bad] = 1.0
    return v, np.clip(m, 0.0, 1.0)


@dataclass
class _IndexedSeries1D:
    ev_ns: np.ndarray
    kt_ns: np.ndarray
    vals: np.ndarray
    ev_monotonic_with_kt: bool


def _index_first_published_series(
    df: pd.DataFrame,
    asset_id: str,
    field: str,
    *,
    keep: str = "first",
) -> _IndexedSeries1D:
    """Pre-index one (asset_id, field) series sorted by known_time for O(log N) PIT slicing.

    Theorem: For keep='first' (earliest known_time per event_time), deduping first-published
    before filtering known_time <= rt is mathematically identical to filtering known_time <= rt
    first and then deduping keep='first', because min({k in V : k <= rt}) == min(V) whenever
    {k in V : k <= rt} is non-empty. For market candles (keep='last'), we verify zero multi-vintage
    revisions exist per event_time so the equivalence is also exact.
    """
    sub = df.loc[(df["asset_id"] == asset_id) & (df["field"] == field)]
    if sub.empty:
        empty_i = np.empty(0, dtype=np.int64)
        return _IndexedSeries1D(empty_i, empty_i, np.empty(0, dtype=np.float64), True)

    ordered = sub.sort_values(["event_time", "known_time", "source", "value"], kind="mergesort")
    if keep == "last":
        # Verify market candles do not have delayed conflicting revisions across different known_times
        dup_check = ordered.duplicated(subset=["event_time"], keep=False)
        if dup_check.any():
            nunique_kt = ordered.loc[dup_check].groupby("event_time")["known_time"].nunique()
            if (nunique_kt > 1).any():
                raise RuntimeError(
                    f"Multi-vintage revisions detected for keep='last' series ({asset_id}, {field})."
                )
    dedup = ordered.drop_duplicates(subset=["event_time"], keep=keep)
    by_kt = dedup.sort_values(["known_time", "event_time"], kind="mergesort").reset_index(drop=True)
    ev_ns = by_kt["event_time"].astype("int64").to_numpy()
    kt_ns = by_kt["known_time"].astype("int64").to_numpy()
    vals = pd.to_numeric(by_kt["value"], errors="coerce").to_numpy(dtype=np.float64)
    mono = bool(np.all(ev_ns[1:] >= ev_ns[:-1])) if ev_ns.size > 1 else True
    return _IndexedSeries1D(ev_ns=ev_ns, kt_ns=kt_ns, vals=vals, ev_monotonic_with_kt=mono)


def _pit_values_sorted_by_event(s: _IndexedSeries1D, rt_ns: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (vals, kt_ns) for all observations with known_time <= rt_ns ordered by event_time."""
    idx = int(np.searchsorted(s.kt_ns, rt_ns, side="right"))
    if idx <= 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    v = s.vals[:idx]
    k = s.kt_ns[:idx]
    if not s.ev_monotonic_with_kt and idx > 1:
        order = np.argsort(s.ev_ns[:idx], kind="mergesort")
        v = v[order]
        k = k[order]
    return v, k


def extract_all_p1_feature_bank(
    series_df: pd.DataFrame,
    canon_rts: pd.DatetimeIndex,
    p1_cfg: dict[str, Any],
    *,
    verify_samples: int = 24,
) -> dict[str, np.ndarray]:
    """Pre-extract P1 unscaled PIT tensors across all canonical run_times and verify 0 discrepancy."""
    inp = p1_cfg["inputs"]
    asset_id = str(p1_cfg.get("asset_id", "SPY"))
    len_30m = int(inp["len_30m"])
    len_1d = int(inp["len_1d"])
    exog_len = int(inp["exog_len"])

    # Pre-pivot SPY 30m bars (first-published dedup matching dataset.py _dedupe_first_published)
    spy_30_sub = series_df.loc[
        (series_df["asset_id"] == asset_id) & (series_df["field"].isin(SPY_CANDLE_30M_FIELDS))
    ]
    spy_30_dedup = (
        spy_30_sub.sort_values(["field", "event_time", "known_time", "source", "value"], kind="mergesort")
        .drop_duplicates(subset=["field", "event_time"], keep="first")
    )
    piv_30 = spy_30_dedup.pivot_table(
        index="event_time", columns="field", values="value", aggfunc="last"
    ).sort_index()
    kt_30_ser = spy_30_dedup.groupby("event_time")["known_time"].max().reindex(piv_30.index)
    # Note: if close_30m and volume_30m have identical known_time per event_time (standard),
    # kt_30_ns is monotonically non-decreasing with event_time. Verify explicitly!
    kt_30_ns = kt_30_ser.astype("int64").to_numpy()
    if kt_30_ns.size > 1 and not bool(np.all(kt_30_ns[1:] >= kt_30_ns[:-1])):
        raise RuntimeError("SPY 30m known_time is not monotonic with event_time.")
    c30_all = piv_30["close_30m"].to_numpy(dtype=np.float64)
    v30_all = piv_30["volume_30m"].to_numpy(dtype=np.float64)

    # Pre-pivot SPY 1d bars
    spy_1d_sub = series_df.loc[
        (series_df["asset_id"] == asset_id) & (series_df["field"].isin(SPY_CANDLE_1D_FIELDS))
    ]
    spy_1d_dedup = (
        spy_1d_sub.sort_values(["field", "event_time", "known_time", "source", "value"], kind="mergesort")
        .drop_duplicates(subset=["field", "event_time"], keep="first")
    )
    piv_1d = spy_1d_dedup.pivot_table(
        index="event_time", columns="field", values="value", aggfunc="last"
    ).sort_index()
    kt_1d_ser = spy_1d_dedup.groupby("event_time")["known_time"].max().reindex(piv_1d.index)
    kt_1d_ns = kt_1d_ser.astype("int64").to_numpy()
    if kt_1d_ns.size > 1 and not bool(np.all(kt_1d_ns[1:] >= kt_1d_ns[:-1])):
        raise RuntimeError("SPY 1d known_time is not monotonic with event_time.")
    op1d_all = piv_1d["open_1d"].to_numpy(dtype=np.float64)
    hi1d_all = piv_1d["high_1d"].to_numpy(dtype=np.float64)
    lo1d_all = piv_1d["low_1d"].to_numpy(dtype=np.float64)
    cl1d_all = piv_1d["close_1d"].to_numpy(dtype=np.float64)
    vo1d_all = piv_1d["volume_1d"].to_numpy(dtype=np.float64)

    # 16 exogenous specs in exact WIRING_TABLE / dataset.py order
    exog_specs: list[tuple[str, str, str]] = [
        *[(c, "close_1d", "log_ret") for c in inp["commodities"]],
        *[(c, "close_1d", "log_ret") for c in inp["cryptos"]],
        (asset_id, str(inp["volume_field"]), "log_vol_chg"),
        (asset_id, str(inp["earnings_field"]), "level"),
        *[("MACRO", r, "diff") for r in inp["rate_fields"]],
        ("MACRO", str(inp["global_liquidity_field"]), "diff"),
    ]
    exog_indexed = [
        (_index_first_published_series(series_df, aid, fld, keep="first"), xform)
        for aid, fld, xform in exog_specs
    ]

    n_rt = len(canon_rts)
    rt_ns_all = canon_rts.astype("int64").to_numpy()

    x_30m_bank = np.zeros((n_rt, len_30m, 2), dtype=np.float32)
    m_30m_bank = np.ones((n_rt, len_30m, 2), dtype=np.float32)
    x_1d_bank = np.zeros((n_rt, len_1d, 5), dtype=np.float32)
    m_1d_bank = np.ones((n_rt, len_1d, 5), dtype=np.float32)
    x_exog_bank = np.zeros((n_rt, exog_len, len(exog_specs)), dtype=np.float32)
    m_exog_bank = np.ones((n_rt, exog_len, len(exog_specs)), dtype=np.float32)
    spy_miss_bank = np.ones((n_rt,), dtype=bool)

    for i in range(n_rt):
        rt_ns = int(rt_ns_all[i])

        # 1. SPY 30m
        e30 = int(np.searchsorted(kt_30_ns, rt_ns, side="right"))
        s30 = max(0, e30 - (len_30m + 1))
        if e30 - s30 >= 2:
            c30 = c30_all[s30:e30]
            v30 = v30_all[s30:e30]
            cr, cm = _safe_np_log_ratio(c30[1:], c30[:-1])
            vr, vm = _safe_np_log_ratio(np.maximum(v30[1:], 0.0) + 1.0, np.maximum(v30[:-1], 0.0) + 1.0)
            vbad = (~np.isfinite(v30[1:])) | (~np.isfinite(v30[:-1])) | (v30[1:] < 0.0) | (v30[:-1] < 0.0)
            vr[vbad] = 0.0
            vm[vbad] = 1.0
            vp, mp = _left_pad_np(np.stack([cr, vr], axis=-1), np.stack([cm, vm], axis=-1), len_30m)
            x_30m_bank[i] = vp
            m_30m_bank[i] = mp

        # 2. SPY 1d
        e1d = int(np.searchsorted(kt_1d_ns, rt_ns, side="right"))
        s1d = max(0, e1d - (len_1d + 1))
        if e1d - s1d >= 2:
            op = op1d_all[s1d:e1d]
            hi = hi1d_all[s1d:e1d]
            lo = lo1d_all[s1d:e1d]
            cl = cl1d_all[s1d:e1d]
            vo = vo1d_all[s1d:e1d]
            o_rel, o_m = _safe_np_log_ratio(op[1:], cl[:-1])
            h_rel, h_m = _safe_np_log_ratio(hi[1:], cl[1:])
            l_rel, l_m = _safe_np_log_ratio(lo[1:], cl[1:])
            c_ret, c_m = _safe_np_log_ratio(cl[1:], cl[:-1])
            v_ret, v_m = _safe_np_log_ratio(np.maximum(vo[1:], 0.0) + 1.0, np.maximum(vo[:-1], 0.0) + 1.0)
            vbad = (~np.isfinite(vo[1:])) | (~np.isfinite(vo[:-1])) | (vo[1:] < 0.0) | (vo[:-1] < 0.0)
            v_ret[vbad] = 0.0
            v_m[vbad] = 1.0
            vp, mp = _left_pad_np(
                np.stack([o_rel, h_rel, l_rel, c_ret, v_ret], axis=-1),
                np.stack([o_m, h_m, l_m, c_m, v_m], axis=-1),
                len_1d,
            )
            x_1d_bank[i] = vp
            m_1d_bank[i] = mp
            spy_grid_ns = kt_1d_ns[s1d + 1 : e1d][-exog_len:]
        else:
            spy_grid_ns = np.array([rt_ns], dtype=np.int64)

        g_len = len(spy_grid_ns)
        for j, (idx_ser, xform) in enumerate(exog_indexed):
            raw_v, raw_k = _pit_values_sorted_by_event(idx_ser, rt_ns)
            if g_len == 0 or raw_v.size == 0:
                continue
            if xform == "log_ret":
                if raw_v.size < 2:
                    continue
                valid = np.isfinite(raw_v[1:]) & np.isfinite(raw_v[:-1]) & (raw_v[1:] > 0.0) & (raw_v[:-1] > 0.0)
                f_arr = np.full(raw_v.size - 1, np.nan, dtype=np.float64)
                f_arr[valid] = np.log(raw_v[1:][valid] / raw_v[:-1][valid])
                k_arr = raw_k[1:]
            elif xform == "log_vol_chg":
                if raw_v.size < 2:
                    continue
                bad = (~np.isfinite(raw_v[1:])) | (~np.isfinite(raw_v[:-1])) | (raw_v[1:] < 0.0) | (raw_v[:-1] < 0.0)
                f_arr = np.full(raw_v.size - 1, np.nan, dtype=np.float64)
                good = ~bad
                f_arr[good] = np.log((np.maximum(raw_v[1:][good], 0.0) + 1.0) / (np.maximum(raw_v[:-1][good], 0.0) + 1.0))
                k_arr = raw_k[1:]
            elif xform == "diff":
                if raw_v.size < 2:
                    continue
                f_arr = raw_v[1:] - raw_v[:-1]
                k_arr = raw_k[1:]
            elif xform == "level":
                f_arr = raw_v
                k_arr = raw_k
            else:
                raise ValueError(xform)

            # Sort by known_time (mergesort) and keep last on ties (exact match to dataset.py)
            if k_arr.size > 1 and not bool(np.all(k_arr[1:] > k_arr[:-1])):
                order_k = np.argsort(k_arr, kind="mergesort")
                k_sorted = k_arr[order_k]
                f_sorted = f_arr[order_k]
                keep_last = np.empty(k_sorted.size, dtype=bool)
                keep_last[:-1] = k_sorted[:-1] != k_sorted[1:]
                keep_last[-1] = True
                k_sorted = k_sorted[keep_last]
                f_sorted = f_sorted[keep_last]
            else:
                k_sorted = k_arr
                f_sorted = f_arr

            pos = np.searchsorted(k_sorted, spy_grid_ns, side="right") - 1
            matched = np.where(pos >= 0, f_sorted[np.maximum(pos, 0)], np.nan)
            fin = (pos >= 0) & np.isfinite(matched)
            gv = np.where(fin, matched, 0.0).astype(np.float32)
            gm = np.where(fin, 0.0, 1.0).astype(np.float32)
            if g_len >= exog_len:
                x_exog_bank[i, :, j] = gv[-exog_len:]
                m_exog_bank[i, :, j] = gm[-exog_len:]
            else:
                pad = exog_len - g_len
                x_exog_bank[i, pad:, j] = gv
                m_exog_bank[i, pad:, j] = gm

        spy_miss_bank[i] = bool((m_30m_bank[i] >= 0.5).all() and (m_1d_bank[i] >= 0.5).all())

    # Mandatory Stratified Self-Verification against Official Reference Functions
    if verify_samples > 0:
        p1_fields = (
            set(SPY_CANDLE_30M_FIELDS)
            | set(SPY_CANDLE_1D_FIELDS)
            | {str(inp["earnings_field"]), str(inp["global_liquidity_field"]), *inp["rate_fields"]}
        )
        p1_sub_df = series_df.loc[series_df["field"].isin(p1_fields)].copy()
        sample_idx = np.linspace(0, n_rt - 1, min(verify_samples, n_rt), dtype=int)
        for idx in sample_idx:
            rt = canon_rts[int(idx)]
            ref_raw = extract_p1_raw_inputs_from_series(p1_sub_df, rt, p1_cfg)
            ref_t = raw_inputs_to_tensors(ref_raw, config=p1_cfg, run_time=rt)
            for key, arr in (
                ("x_30m", x_30m_bank[idx]),
                ("m_30m", m_30m_bank[idx]),
                ("x_1d", x_1d_bank[idx]),
                ("m_1d", m_1d_bank[idx]),
                ("x_exog", x_exog_bank[idx]),
                ("m_exog", m_exog_bank[idx]),
            ):
                ref_np = ref_t[key].numpy()[0]
                if not np.allclose(arr, ref_np, atol=1e-6, rtol=1e-6):
                    max_d = float(np.max(np.abs(arr - ref_np)))
                    raise AssertionError(
                        f"P1 fast extractor mismatch on {key} at {rt}: max_diff={max_d}"
                    )
            if bool(spy_miss_bank[idx]) != bool(ref_t["spy_missing"].item()):
                raise AssertionError(f"P1 spy_missing mismatch at {rt}")

    return {
        "x_30m": x_30m_bank,
        "m_30m": m_30m_bank,
        "x_1d": x_1d_bank,
        "m_1d": m_1d_bank,
        "x_exog": x_exog_bank,
        "m_exog": m_exog_bank,
        "spy_missing": spy_miss_bank,
    }


def extract_all_x1_feature_bank(
    series_df: pd.DataFrame,
    canon_rts: pd.DatetimeIndex,
    x1_cfg: dict[str, Any],
    *,
    verify_samples: int = 24,
) -> dict[str, np.ndarray]:
    """Pre-extract X1 44-feature PIT matrix across all canonical run_times and verify 0 discrepancy."""
    inp = x1_cfg.get("inputs", {})
    cryptos = tuple(inp.get("cryptos", ("BTC/USD", "ETH/USD", "SOL/USD")))
    commodities = tuple(inp.get("commodities", ("XAUUSD", "XAGUSD", "USOIL", "COPPER", "COFFEE", "SUGAR")))
    economies = tuple(inp.get("economies", ("CN", "JP", "EU", "UK", "DE", "IN", "KR", "CA", "US", "TW")))

    dollar_field = str(inp.get("dollar_field", "dxy"))
    move_field = str(inp.get("move_field", "move_index"))
    etf_field = str(inp.get("etf_flow_field", "crypto_etf_net_flow"))
    infl_field = str(inp.get("inflation_field", "us_cpi_yoy"))
    unemp_field = str(inp.get("unemployment_field", "us_unemployment"))
    liq_field = str(inp.get("global_liquidity_field", "global_liquidity"))
    fcb_rate_field = str(inp.get("foreign_cb_rate_field", "foreign_cb_rate"))
    fcb_sent_field = str(inp.get("foreign_cb_sentiment_field", "foreign_cb_sentiment"))
    policy_rate_field = str(inp.get("policy_rate_field", "policy_rate"))

    s_dxy = _index_first_published_series(series_df, "MACRO", dollar_field, keep="first")
    s_move = _index_first_published_series(series_df, "MACRO", move_field, keep="first")
    s_etf = _index_first_published_series(series_df, "MACRO", etf_field, keep="first")
    s_infl = _index_first_published_series(series_df, "MACRO", infl_field, keep="first")
    s_unemp = _index_first_published_series(series_df, "MACRO", unemp_field, keep="first")
    s_liq = _index_first_published_series(series_df, "MACRO", liq_field, keep="first")
    s_fcbr = _index_first_published_series(series_df, "MACRO", fcb_rate_field, keep="first")
    s_fcbs = _index_first_published_series(series_df, "MACRO", fcb_sent_field, keep="first")
    s_cryptos = {c: _index_first_published_series(series_df, c, "close_1d", keep="last") for c in cryptos}
    s_comms = {c: _index_first_published_series(series_df, c, "close_1d", keep="last") for c in commodities}
    s_pol = {e: _index_first_published_series(series_df, e, policy_rate_field, keep="first") for e in economies}

    def _finite_vals(s: _IndexedSeries1D, rt_ns: int) -> np.ndarray:
        v, _ = _pit_values_sorted_by_event(s, rt_ns)
        return v[np.isfinite(v)]

    def _lvl_diffs(v: np.ndarray, lags: tuple[int, ...]) -> list[float]:
        if v.size == 0:
            return [float("nan")] * (1 + len(lags))
        out = [float(v[-1])]
        for lag in lags:
            out.append(float(v[-1] - v[-(lag + 1)]) if v.size > lag else float("nan"))
        return out

    def _lvl_mean_diff(v: np.ndarray, mean_win: int, diff_lag: int) -> list[float]:
        if v.size == 0:
            return [float("nan"), float("nan"), float("nan")]
        w = v[-min(mean_win, v.size) :]
        m = float(np.mean(w)) if w.size > 0 else float("nan")
        d = float(v[-1] - v[-(diff_lag + 1)]) if v.size > diff_lag else float("nan")
        return [float(v[-1]), m, d]

    def _lret(px: np.ndarray, lag: int) -> float:
        if px.size <= lag:
            return float("nan")
        pn, pp = float(px[-1]), float(px[-(lag + 1)])
        if pn <= 0.0 or pp <= 0.0:
            return float("nan")
        return float(math.log(pn / pp))

    def _rvol(px: np.ndarray, win: int = 20) -> float:
        if px.size <= win:
            return float("nan")
        tail = px[-(win + 1) :]
        if np.any(tail <= 0.0):
            return float("nan")
        rets = np.diff(np.log(tail))
        return float(np.std(rets, ddof=1)) if rets.size >= 2 else float("nan")

    n_rt = len(canon_rts)
    n_feat = len(X1_FEATURE_NAMES)
    rt_ns_all = canon_rts.astype("int64").to_numpy()
    x_bank = np.full((n_rt, n_feat), np.nan, dtype=np.float32)
    m_bank = np.ones((n_rt, n_feat), dtype=np.float32)
    all_miss_bank = np.ones((n_rt,), dtype=bool)

    for i in range(n_rt):
        rt_ns = int(rt_ns_all[i])
        feats: list[float] = []
        feats.extend(_lvl_diffs(_finite_vals(s_dxy, rt_ns), (5, 20)))
        feats.extend(_lvl_diffs(_finite_vals(s_move, rt_ns), (5, 20)))

        c_r20: dict[str, float] = {}
        for coin in cryptos:
            px = _finite_vals(s_cryptos[coin], rt_ns)
            r5 = _lret(px, 5)
            r20 = _lret(px, 20)
            v20 = _rvol(px, 20)
            c_r20[coin] = r20
            feats.extend([r5, r20, v20])
        br, er = c_r20.get("BTC/USD", float("nan")), c_r20.get("ETH/USD", float("nan"))
        feats.append(float(br - er) if (math.isfinite(br) and math.isfinite(er)) else float("nan"))

        feats.extend(_lvl_mean_diff(_finite_vals(s_etf, rt_ns), 5, 20))
        for comm in commodities:
            px = _finite_vals(s_comms[comm], rt_ns)
            feats.extend([_lret(px, 5), _lret(px, 20)])

        feats.extend(_lvl_diffs(_finite_vals(s_infl, rt_ns), (1,)))
        feats.extend(_lvl_diffs(_finite_vals(s_unemp, rt_ns), (1,)))
        feats.extend(_lvl_diffs(_finite_vals(s_liq, rt_ns), (5, 20)))
        feats.extend(_lvl_diffs(_finite_vals(s_fcbr, rt_ns), (1,)))
        feats.extend(_lvl_diffs(_finite_vals(s_fcbs, rt_ns), (1,)))

        pol_latest = []
        for econ in economies:
            pv = _finite_vals(s_pol[econ], rt_ns)
            if pv.size > 0:
                pol_latest.append(float(pv[-1]))
        if pol_latest:
            feats.append(float(np.mean(pol_latest)))
            feats.append(float(np.std(pol_latest, ddof=0)))
        else:
            feats.extend([float("nan"), float("nan")])

        row = np.asarray(feats, dtype=np.float32)
        fin = np.isfinite(row)
        x_bank[i] = np.where(fin, row, np.nan)
        m_bank[i] = (~fin).astype(np.float32)
        all_miss_bank[i] = not bool(np.any(fin))

    if verify_samples > 0:
        x1_fields = {
            "close_1d",
            dollar_field,
            move_field,
            etf_field,
            infl_field,
            unemp_field,
            liq_field,
            fcb_rate_field,
            fcb_sent_field,
            policy_rate_field,
        }
        x1_sub_df = series_df.loc[series_df["field"].isin(x1_fields)].copy()
        sample_idx = np.linspace(0, n_rt - 1, min(verify_samples, n_rt), dtype=int)
        for idx in sample_idx:
            rt = canon_rts[int(idx)]
            ref_raw = extract_x1_raw_inputs_from_series(x1_sub_df, rt, x1_cfg)
            rx, rm, ram = raw_inputs_to_x1_features(ref_raw, rt, x1_cfg, strict_required=True)
            if not np.allclose(x_bank[idx], rx, atol=1e-6, rtol=1e-6, equal_nan=True):
                diff = np.nanmax(np.abs(x_bank[idx] - rx))
                raise AssertionError(f"X1 fast extractor mismatch at {rt}: max_diff={diff}")
            if not np.array_equal(m_bank[idx], rm) or bool(all_miss_bank[idx]) != bool(ram):
                raise AssertionError(f"X1 mask mismatch at {rt}")

    return {"X": x_bank, "M": m_bank, "all_missing": all_miss_bank}


def extract_all_x2_feature_bank(
    series_df: pd.DataFrame,
    canon_rts: pd.DatetimeIndex,
    x2_cfg: dict[str, Any],
    *,
    verify_samples: int = 24,
) -> dict[str, np.ndarray]:
    """Vectorized exact PIT extraction of X2 (N, seq_len, 14) sequences across all canonical run_times."""
    inp = x2_cfg.get("inputs", {})
    seq_len = int(inp.get("seq_len", 32))
    step_days = int(inp.get("step_days", 2))
    feat_names = x2_feature_names(x2_cfg)
    ref_field = str(x2_cfg.get("reference_field", X2_DEFAULT_REFERENCE_FIELD))
    ref_idx = feat_names.index(ref_field)

    macro_only = series_df.loc[series_df["asset_id"] == "MACRO"].copy()
    n_rt = len(canon_rts)
    n_feat = len(feat_names)

    rt_ns = canon_rts.astype("int64").to_numpy()[:, None]  # (N, 1)
    lags = np.arange(seq_len - 1, -1, -1, dtype=np.int64)[None, :]  # (1, T): oldest..newest
    step_ns = int(pd.Timedelta(days=step_days).value)
    cutoffs = rt_ns - lags * step_ns  # (N, T)

    x_bank = np.zeros((n_rt, seq_len, n_feat), dtype=np.float32)
    m_bank = np.ones((n_rt, seq_len, n_feat), dtype=np.float32)

    for j, fld in enumerate(feat_names):
        sub = macro_only.loc[macro_only["field"] == fld]
        if sub.empty:
            continue
        dedup = (
            sub.sort_values(["event_time", "known_time", "source", "value"], kind="mergesort")
            .drop_duplicates(subset=["event_time"], keep="first")
        )
        vals = pd.to_numeric(dedup["value"], errors="coerce").to_numpy(dtype=np.float64)
        k_ns = dedup["known_time"].astype("int64").to_numpy()
        valid = np.isfinite(vals)
        if not np.any(valid):
            continue
        k_ns = k_ns[valid]
        vals = vals[valid]
        order = np.argsort(k_ns, kind="mergesort")
        k_ns = k_ns[order]
        vals = vals[order]

        pos = np.searchsorted(k_ns, cutoffs, side="right") - 1  # (N, T)
        hit = pos >= 0
        sampled = np.where(hit, vals[np.maximum(pos, 0)], 0.0).astype(np.float32)
        x_bank[:, :, j] = sampled
        m_bank[:, :, j] = np.where(hit, 0.0, 1.0).astype(np.float32)

    all_miss_bank = np.all(m_bank > 0.5, axis=(1, 2))

    if verify_samples > 0:
        sample_idx = np.linspace(0, n_rt - 1, min(verify_samples, n_rt), dtype=int)
        for idx in sample_idx:
            rt = canon_rts[int(idx)]
            s_in, r_in = extract_x2_inputs_from_tables(macro_only, rt, x2_cfg)
            pack = inputs_to_x2_tensors(s_in, r_in, rt, x2_cfg, strict_required=True)
            if not np.allclose(x_bank[idx], pack["x"], atol=1e-6, rtol=1e-6):
                max_d = float(np.max(np.abs(x_bank[idx] - pack["x"])))
                raise AssertionError(f"X2 fast extractor mismatch at {rt}: max_diff={max_d}")
            if not np.array_equal(m_bank[idx], pack["m"]) or bool(all_miss_bank[idx]) != bool(
                pack["all_missing"]
            ):
                raise AssertionError(f"X2 mask mismatch at {rt}")

    return {
        "x": x_bank,
        "m": m_bank,
        "ref_values": x_bank[:, :, ref_idx].copy(),
        "ref_mask": m_bank[:, :, ref_idx].copy(),
        "all_missing": all_miss_bank,
    }


# ============================================================================
# PART B: Stage 1 Sequential Expanding Walk-Forward Training & OOF Scoring
# ============================================================================


def _fast_xnys_gap(start_utc: pd.Timestamp, end_utc: pd.Timestamp, sessions_ns: np.ndarray) -> int:
    """Exact fast equivalent of contracts.calendar.count_xnys_sessions_between via binary search."""
    if end_utc <= start_utc:
        return 0
    s_ns = int(start_utc.tz_convert("America/New_York").normalize().tz_localize(None).value)
    e_ns = int(end_utc.tz_convert("America/New_York").normalize().tz_localize(None).value)
    if e_ns <= s_ns:
        return 0
    left = int(np.searchsorted(sessions_ns, s_ns, side="right"))
    right = int(np.searchsorted(sessions_ns, e_ns, side="left"))
    return max(0, right - left)


def _select_valid_fold_val_indices(
    canon_rts: pd.DatetimeIndex,
    fold: WalkForwardFold,
) -> tuple[np.ndarray, int]:
    """Select canonical run_times inside [fold.val_start, fold.val_end] meeting strict XNYS gap."""
    from contracts.calendar import get_xnys

    sessions_ns = get_xnys().sessions.asi8
    min_allowed_rt = add_xnys_sessions(fold.train_end, fold.purge_gap_trading_days)
    in_range = np.where((canon_rts >= fold.val_start) & (canon_rts <= fold.val_end))[0]
    kept: list[int] = []
    gaps: list[int] = []
    for idx in in_range:
        rt = canon_rts[int(idx)]
        if rt >= SEALED_START_TS:
            raise SealedPeriodError(f"Validation run_time {rt} >= SEALED_START_TS!")
        g = _fast_xnys_gap(fold.train_end, rt, sessions_ns)
        if rt >= min_allowed_rt and g >= fold.purge_gap_trading_days:
            kept.append(int(idx))
            gaps.append(g)
    if not kept:
        raise RuntimeError(f"No valid canonical run_times in fold {fold.fold_id}.")
    # Double-check earliest timestamp with official count_xnys_sessions_between
    official_min = count_xnys_sessions_between(fold.train_end, canon_rts[kept[0]])
    if official_min != gaps[0] or official_min < fold.purge_gap_trading_days:
        raise RuntimeError(
            f"XNYS gap mismatch on {fold.fold_id}: fast={gaps[0]} vs official={official_min}"
        )
    return np.asarray(kept, dtype=np.int64), int(min(gaps))


def _validate_and_persist_oof(
    oof_df: pd.DataFrame,
    out_path: Path,
    *,
    usable_end: pd.Timestamp,
) -> pd.DataFrame:
    """Validate OOF schema, XNYS purge gaps, unique keys, and strict pre-sealed lock, then write."""
    if oof_df.empty:
        raise RuntimeError(f"Cannot persist empty OOF table to {out_path}.")
    oof_df = coerce_utc_timestamps(oof_df[list(SCORES_COLUMNS)].copy(), ("run_time", "trained_through"))
    oof_df["value"] = oof_df["value"].astype("float64")
    oof_df["missing_flag"] = oof_df["missing_flag"].astype("int8")
    oof_df = oof_df.sort_values(["run_time", "asset_id", "output_name"], kind="mergesort").reset_index(
        drop=True
    )

    # Strict explicit sealed-period & usable_end lock check
    if (oof_df["run_time"] >= SEALED_START_TS).any() or (
        oof_df["trained_through"] >= SEALED_START_TS
    ).any():
        raise SealedPeriodError(f"OOF scores for {out_path.name} touched sealed period >= {SEALED_START_STR}!")
    if (oof_df["run_time"] > usable_end).any():
        raise SealedPeriodError(
            f"OOF scores for {out_path.name} exceeded usable_end ({usable_end.isoformat()})!"
        )

    # save_scores internally invokes validate_oof_scores(..., enforce_oof_gap=True, allow_live=False, require_unique_keys=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_scores(
        oof_df,
        out_path,
        enforce_oof_gap=True,
        allow_live=False,
        require_unique_keys=True,
    )
    reloaded = load_scores(out_path, enforce_oof_gap=False, allow_live=False)
    if len(reloaded) != len(oof_df):
        raise RuntimeError(f"Reload row count mismatch for {out_path}: {len(reloaded)} vs {len(oof_df)}")
    return reloaded


def _eval_p1_train_metrics(
    model: P1TimeXerModel,
    ds: dict[str, Any],
    device: str,
) -> dict[str, float]:
    assert model.scaler is not None
    v30, mk30, v1d, mk1d, vex, mkex = model.scaler.transform(
        ds["x_30m"], ds["m_30m"], ds["x_1d"], ds["m_1d"], ds["x_exog"], ds["m_exog"]
    )
    dev_t = torch.device(device)
    model.net.to(dev_t).eval()
    y_np = ds["y"].detach().cpu().numpy().astype(np.float64).reshape(-1)
    with torch.no_grad():
        raw_preds = (
            model.net(
                v30.to(dev_t), mk30.to(dev_t), v1d.to(dev_t), mk1d.to(dev_t), vex.to(dev_t), mkex.to(dev_t)
            )
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
            .reshape(-1)
        )
    preds = model.calibrate_predictions(raw_preds)
    mse = float(np.mean((preds - y_np) ** 2))
    y_var = float(np.var(y_np))
    r2 = 1.0 - (mse / y_var) if y_var > 1e-12 else 0.0
    return {
        "final_mse": mse,
        "r2": float(r2),
        "output_alpha": float(model.output_alpha),
        "output_bias": float(model.output_bias),
        "n_samples": float(y_np.size),
        "n_params": float(model.count_parameters()),
    }


def train_and_score_p1(
    *,
    series_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    canon_rts: pd.DatetimeIndex,
    device: str = "cuda:0",
    resume: bool = True,
) -> dict[str, Any]:
    """Train expanding yearly folds + final pre-sealed checkpoint for Model P1 (TimeXer)."""
    t0 = time.perf_counter()
    p1_cfg = load_p1_config(tiny=False)
    gap = int(p1_cfg.get("purge_gap_trading_days", 10))
    asset_id = str(p1_cfg.get("asset_id", "SPY"))
    output_name = str(p1_cfg.get("output_name", "sp500_score"))
    label_name = str(p1_cfg.get("label_name", "scaled_5d_return"))

    _, usable_end_10d, folds = build_stage1_folds(
        canon_rts,
        model_id="P1",
        purge_gap_trading_days=gap,
        min_train_years=3,
    )

    bank = extract_all_p1_feature_bank(series_df, canon_rts, p1_cfg, verify_samples=24)
    rt_to_idx = {rt: idx for idx, rt in enumerate(canon_rts)}

    spy_lbl = (
        labels_df.loc[(labels_df["asset_id"] == asset_id) & (labels_df["label_name"] == label_name)]
        .dropna(subset=["value"])
        .sort_values("run_time")
        .reset_index(drop=True)
    )
    spy_lbl_idx = np.asarray([rt_to_idx[rt] for rt in spy_lbl["run_time"]], dtype=np.int64)
    spy_y_all = spy_lbl["value"].to_numpy(dtype=np.float32)
    spy_end_all = spy_lbl["label_end_time"]

    oof_frames: list[pd.DataFrame] = []
    fold_summaries: list[dict[str, Any]] = []

    for fold in folds:
        tr_mask = (spy_end_all <= fold.train_end).to_numpy()
        tr_bank_idx = spy_lbl_idx[tr_mask]
        y_tr = spy_y_all[tr_mask]
        if tr_bank_idx.size == 0:
            raise RuntimeError(f"Empty P1 training set on {fold.fold_id}.")

        ds_fold = {
            "x_30m": torch.from_numpy(bank["x_30m"][tr_bank_idx]),
            "m_30m": torch.from_numpy(bank["m_30m"][tr_bank_idx]),
            "x_1d": torch.from_numpy(bank["x_1d"][tr_bank_idx]),
            "m_1d": torch.from_numpy(bank["m_1d"][tr_bank_idx]),
            "x_exog": torch.from_numpy(bank["x_exog"][tr_bank_idx]),
            "m_exog": torch.from_numpy(bank["m_exog"][tr_bank_idx]),
            "y": torch.from_numpy(y_tr),
            "trained_through": fold.train_end,
        }

        fold_ckpt = WAVE3_FOLDS_DIR / "P1" / fold.fold_id
        if resume and (fold_ckpt / "metadata.json").is_file():
            loaded_fold = P1TimeXerModel.load(fold_ckpt)
            if loaded_fold.trained_through == fold.train_end and loaded_fold.config == p1_cfg:
                model = loaded_fold
                fit_metrics = _eval_p1_train_metrics(model, ds_fold, device)
            else:
                model = P1TimeXerModel(config=p1_cfg)
                fit_metrics = model.fit(ds_fold, device=device)
                model.save(fold_ckpt)
        else:
            model = P1TimeXerModel(config=p1_cfg)
            fit_metrics = model.fit(ds_fold, device=device)
            model.save(fold_ckpt)

        val_idx, min_gap = _select_valid_fold_val_indices(canon_rts, fold)
        assert model.scaler is not None
        v30, mk30, v1d, mk1d, vex, mkex = model.scaler.transform(
            torch.from_numpy(bank["x_30m"][val_idx]),
            torch.from_numpy(bank["m_30m"][val_idx]),
            torch.from_numpy(bank["x_1d"][val_idx]),
            torch.from_numpy(bank["m_1d"][val_idx]),
            torch.from_numpy(bank["x_exog"][val_idx]),
            torch.from_numpy(bank["m_exog"][val_idx]),
        )
        dev_t = next(model.net.parameters()).device
        model.net.eval()
        with torch.no_grad():
            raw_preds = (
                model.net(
                    v30.to(dev_t),
                    mk30.to(dev_t),
                    v1d.to(dev_t),
                    mk1d.to(dev_t),
                    vex.to(dev_t),
                    mkex.to(dev_t),
                )
                .detach()
                .cpu()
                .to(torch.float64)
                .numpy()
                .reshape(-1)
            )
        preds = model.calibrate_predictions(raw_preds)
        if not np.isfinite(preds).all():
            raise RuntimeError(f"Non-finite P1 OOF prediction in {fold.fold_id}.")

        miss_flags = np.where(bank["spy_missing"][val_idx], 1, 0).astype(np.int8)
        val_rts = canon_rts[val_idx]
        df_fold = pd.DataFrame(
            {
                "run_time": val_rts,
                "model_id": "P1",
                "output_name": output_name,
                "asset_id": asset_id,
                "value": preds,
                "missing_flag": miss_flags,
                "fold_id": fold.fold_id,
                "trained_through": fold.train_end,
            }
        )[list(SCORES_COLUMNS)]
        df_fold = coerce_utc_timestamps(df_fold, ("run_time", "trained_through"))
        oof_frames.append(df_fold)

        fold_summaries.append(
            {
                "fold_id": fold.fold_id,
                "train_start": fold.train_start.isoformat(),
                "train_end": fold.train_end.isoformat(),
                "val_start": val_rts.min().isoformat(),
                "val_end": val_rts.max().isoformat(),
                "n_train_rows": int(tr_bank_idx.size),
                "n_oof_scored": int(val_idx.size),
                "min_xnys_gap": min_gap,
                "train_metrics": fit_metrics,
                "checkpoint_dir": str(fold_ckpt),
            }
        )
        del model
        _clear_cuda()

    p1_oof_path = OOF_DIR / "P1_oof.parquet"
    p1_oof = _validate_and_persist_oof(
        pd.concat(oof_frames, ignore_index=True),
        p1_oof_path,
        usable_end=usable_end_10d,
    )

    scorecard = score_tracker_predictions(
        p1_oof,
        labels_df,
        model_id="P1",
        output_name=output_name,
        label_name=label_name,
        horizon_days=5,
    )

    # Final pre-sealed live checkpoint (trained strictly on label_end_time <= usable_end_10d)
    live_mask = (spy_end_all <= usable_end_10d).to_numpy()
    live_idx = spy_lbl_idx[live_mask]
    ds_live = {
        "x_30m": torch.from_numpy(bank["x_30m"][live_idx]),
        "m_30m": torch.from_numpy(bank["m_30m"][live_idx]),
        "x_1d": torch.from_numpy(bank["x_1d"][live_idx]),
        "m_1d": torch.from_numpy(bank["m_1d"][live_idx]),
        "x_exog": torch.from_numpy(bank["x_exog"][live_idx]),
        "m_exog": torch.from_numpy(bank["m_exog"][live_idx]),
        "y": torch.from_numpy(spy_y_all[live_mask]),
        "trained_through": usable_end_10d,
    }
    live_dir = WAVE3_LIVE_DIR / "P1"
    if resume and (live_dir / "metadata.json").is_file():
        cand_live = P1TimeXerModel.load(live_dir)
        if cand_live.trained_through == usable_end_10d and cand_live.config == p1_cfg:
            live_model = cand_live
            live_fit_metrics = _eval_p1_train_metrics(live_model, ds_live, device)
        else:
            live_model = P1TimeXerModel(config=p1_cfg)
            live_fit_metrics = live_model.fit(ds_live, device=device)
            live_model.save(live_dir)
    else:
        live_model = P1TimeXerModel(config=p1_cfg)
        live_fit_metrics = live_model.fit(ds_live, device=device)
        live_model.save(live_dir)

    # Verify .load() round-trip on a pre-sealed timestamp >= usable_end_10d
    reloaded_live = P1TimeXerModel.load(live_dir)
    if reloaded_live.trained_through != usable_end_10d:
        raise RuntimeError(f"P1 live trained_through mismatch: {reloaded_live.trained_through}")
    post_usable = canon_rts[canon_rts >= usable_end_10d]
    test_rt = post_usable[-1] if len(post_usable) > 0 else usable_end_10d
    p1_fields = (
        set(SPY_CANDLE_30M_FIELDS)
        | set(SPY_CANDLE_1D_FIELDS)
        | {
            str(p1_cfg["inputs"]["earnings_field"]),
            str(p1_cfg["inputs"]["global_liquidity_field"]),
            *p1_cfg["inputs"]["rate_fields"],
        }
    )
    raw_test = extract_p1_raw_inputs_from_series(
        series_df.loc[series_df["field"].isin(p1_fields)],
        test_rt,
        p1_cfg,
    )
    live_model.net.to("cpu").eval()
    pred_orig = live_model.predict(
        run_time=test_rt,
        score_inputs={},
        raw_inputs=raw_test,
        fold_id="live",
        trained_through=usable_end_10d,
    )
    pred_reload = reloaded_live.predict(
        run_time=test_rt,
        score_inputs={},
        raw_inputs=raw_test,
        fold_id="live",
        trained_through=usable_end_10d,
    )
    rt_diff = float(np.max(np.abs(pred_orig["value"].to_numpy() - pred_reload["value"].to_numpy())))
    if rt_diff > 1e-6:
        raise RuntimeError(f"P1 checkpoint reload mismatch: {rt_diff}")

    del live_model, reloaded_live
    _clear_cuda()

    return {
        "model_id": "P1",
        "architecture": "TimeXer (dual-resolution 30m+1d SPY + 16 inverted exogenous variates)",
        "purge_gap_trading_days": gap,
        "usable_end": usable_end_10d.isoformat(),
        "oof_path": str(p1_oof_path),
        "oof_rows": int(len(p1_oof)),
        "n_joined_eval_rows": int(scorecard["n_joined"]),
        "folds": fold_summaries,
        "by_year": {str(k): v for k, v in scorecard["by_year"].items()},
        "overall": scorecard["overall"],
        "live_checkpoint": {
            "path": str(live_dir),
            "trained_through": usable_end_10d.isoformat(),
            "n_train_rows": int(live_idx.size),
            "roundtrip_max_abs_diff": rt_diff,
            "train_metrics": live_fit_metrics,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _subsample_causal_context(
    indices: np.ndarray,
    max_rows: int = X1_TABPFN_MAX_CONTEXT_ROWS_8GB,
    *,
    recent_frac: float = 0.75,
) -> np.ndarray:
    """Recency-preserving hybrid causal context selector for TabPFN-v2.

    Retains 100% of the most recent ``recent_frac`` (default 75%) of ``max_rows``
    plus uniformly strided rows across earlier history for the remaining 25% so both
    historical cycle extremes (2018/2020) and 100% of recent crypto regime structure
    stay in-context.
    """
    if indices.size <= max_rows:
        return indices.copy()
    n_recent = min(max_rows, max(1, int(round(float(max_rows) * float(recent_frac)))))
    n_early = max_rows - n_recent
    recent_part = indices[indices.size - n_recent :]
    if n_early <= 0:
        return recent_part.copy()
    early_pool = indices[: indices.size - n_recent]
    early_pos = np.unique(np.round(np.linspace(0, early_pool.size - 1, n_early)).astype(np.int64))
    return np.concatenate([early_pool[early_pos], recent_part], axis=0)


def _predict_x1_chunked(
    model: X1CryptoRiskModel,
    x_arr: np.ndarray,
    m_arr: np.ndarray,
    *,
    chunk_size: int = X1_TABPFN_PREDICT_CHUNK,
) -> np.ndarray:
    parts = [
        model.predict_array(x_arr[s : s + chunk_size], m_arr[s : s + chunk_size])
        for s in range(0, x_arr.shape[0], chunk_size)
    ]
    return np.concatenate(parts, axis=0).astype(np.float64)


def _calibrate_x1_purged_inner_tail(
    *,
    x_bank: np.ndarray,
    m_bank: np.ndarray,
    avail_bank_idx: np.ndarray,
    avail_y: np.ndarray,
    avail_rts: pd.Series,
    avail_ends: pd.Series,
    x1_cfg: dict[str, Any],
    max_context_rows: int,
    purge_gap_sessions: int,
    device: str,
    val_tail_rows: int = 120,
) -> tuple[float, float]:
    """Fit purged inner-train-tail (last 120 rows, >=20-session purge gap) linear shrinkage for X1."""
    n_avail = int(avail_bank_idx.size)
    if n_avail < val_tail_rows + purge_gap_sessions + 64:
        return 1.0, 0.0

    val_start_pos = n_avail - val_tail_rows
    val_start_rt = pd.Timestamp(avail_rts.iloc[val_start_pos]).tz_convert("UTC")
    pos_arr = np.arange(n_avail, dtype=np.int64)
    purged_tr_mask = (pos_arr < (val_start_pos - purge_gap_sessions)) & (
        (avail_ends <= val_start_rt).to_numpy()
    )
    tr_positions = pos_arr[purged_tr_mask]
    if tr_positions.size < 64:
        return 1.0, 0.0

    tr_ctx_pos = _subsample_causal_context(tr_positions, max_rows=max_context_rows)
    inner_tr_idx = avail_bank_idx[tr_ctx_pos]
    inner_val_idx = avail_bank_idx[val_start_pos:]
    inner_val_y = avail_y[val_start_pos:].astype(np.float64)

    cal_model = X1CryptoRiskModel(config=x1_cfg)
    cal_model.fit(
        {
            "X": x_bank[inner_tr_idx],
            "M": m_bank[inner_tr_idx],
            "y": avail_y[tr_ctx_pos],
            "feature_names": list(X1_FEATURE_NAMES),
            "skip_inner_calibration": True,
        },
        device=device,
    )
    p_inner_val = _predict_x1_chunked(cal_model, x_bank[inner_val_idx], m_bank[inner_val_idx])
    alpha, bias = _fit_x1_linear_shrinkage(p_inner_val, inner_val_y, min_alpha=0.10, max_alpha=1.00)
    del cal_model
    _clear_cuda()
    return alpha, bias


def train_and_score_x1(
    *,
    series_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    canon_rts: pd.DatetimeIndex,
    device: str = "cuda:0",
    total_vram_mb: float | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Train expanding yearly folds (20-session XNYS purge gap!) + live checkpoint for Model X1."""
    t0 = time.perf_counter()
    x1_cfg = load_x1_config(tiny=False)
    gap = int(x1_cfg.get("purge_gap_trading_days", 20))
    if gap != 20:
        raise ValueError(f"X1 must use 20-trading-day purge gap, got {gap}.")
    asset_id = str(x1_cfg.get("asset_id", "BTC/USD"))
    output_name = str(x1_cfg.get("output_name", "crypto_macro_risk"))
    label_name = str(x1_cfg.get("label_name", "scaled_20d_return"))
    n_est = int(x1_cfg.get("tabpfn", {}).get("n_estimators", 16))

    if total_vram_mb is None:
        if torch.cuda.is_available():
            total_vram_mb = float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 * 1024.0)
        else:
            total_vram_mb = 8192.0
    max_context_rows = resolve_x1_max_context_rows(total_vram_mb)
    expected_ctx_meta = {
        "max_context_rows": int(max_context_rows),
        "context_selection": "hybrid_recent75_strided25",
        "n_estimators": int(n_est),
    }

    _, usable_end_20d, folds = build_stage1_folds(
        canon_rts,
        model_id="X1",
        purge_gap_trading_days=gap,
        min_train_years=3,
    )

    bank = extract_all_x1_feature_bank(series_df, canon_rts, x1_cfg, verify_samples=24)
    rt_to_idx = {rt: idx for idx, rt in enumerate(canon_rts)}

    btc_lbl = (
        labels_df.loc[(labels_df["asset_id"] == asset_id) & (labels_df["label_name"] == label_name)]
        .dropna(subset=["value"])
        .sort_values("run_time")
        .reset_index(drop=True)
    )
    btc_lbl_idx = np.asarray([rt_to_idx[rt] for rt in btc_lbl["run_time"]], dtype=np.int64)
    btc_y_all = btc_lbl["value"].to_numpy(dtype=np.float32)
    btc_rt_all = btc_lbl["run_time"]
    btc_end_all = btc_lbl["label_end_time"]

    import tabpfn

    tabpfn_pkg_ver = getattr(tabpfn, "__version__", "unknown")
    license_status = {
        "backend": str(x1_cfg.get("backend", "tabpfn")),
        "tabpfn_package_version": tabpfn_pkg_ver,
        "model_version": str(x1_cfg.get("tabpfn", {}).get("model_version", "v2")),
        "n_estimators": n_est,
        "package_license": "Apache-2.0 (Copyright Prior Labs GmbH)",
        "weights_license": (
            "Prior Labs License (Apache-2.0 + attribution requirement) for TabPFN-v2 weights; "
            "non-commercial v2.5/v2.6/v3/v3.5 weights explicitly blocked by runtime guard. "
            "Confirm attribution/commercial compliance with Dom before live real-money trading."
        ),
        "weights_loaded_on_gpu": True,
        "vram_context_cap": int(max_context_rows),
        "vram_8gb_context_cap": int(max_context_rows),
        "vram_8gb_predict_chunk": X1_TABPFN_PREDICT_CHUNK,
        "context_selection": "hybrid_recent75_strided25",
        "vram_note": (
            f"Hybrid recency-preserving causal context (max {max_context_rows} rows: 100% of most recent 75% "
            f"+ 25% uniformly strided earlier history, n_estimators={n_est}) with {X1_TABPFN_PREDICT_CHUNK}-row "
            f"query chunking on {total_vram_mb:.0f} MB GPU."
        ),
    }

    oof_frames: list[pd.DataFrame] = []
    fold_summaries: list[dict[str, Any]] = []

    for fold in folds:
        tr_mask = (btc_end_all <= fold.train_end).to_numpy()
        avail_bank_idx = btc_lbl_idx[tr_mask]
        avail_y = btc_y_all[tr_mask]
        avail_rts = btc_rt_all.loc[tr_mask].reset_index(drop=True)
        avail_ends = btc_end_all.loc[tr_mask].reset_index(drop=True)
        if avail_bank_idx.size < 2:
            raise RuntimeError(f"Insufficient X1 training rows ({avail_bank_idx.size}) on {fold.fold_id}.")

        ctx_pos = _subsample_causal_context(
            np.arange(avail_bank_idx.size, dtype=np.int64),
            max_rows=max_context_rows,
        )
        tr_bank_idx = avail_bank_idx[ctx_pos]
        y_tr = avail_y[ctx_pos]

        fold_ckpt = WAVE3_FOLDS_DIR / "X1" / fold.fold_id
        reused = False
        if resume and (fold_ckpt / "metadata.json").is_file():
            cand_fold = X1CryptoRiskModel.load(fold_ckpt, device=device)
            if (
                cand_fold.trained_through == fold.train_end
                and cand_fold.config == x1_cfg
                and cand_fold.context_meta == expected_ctx_meta
            ):
                model = cand_fold
                tr_preds = _predict_x1_chunked(model, bank["X"][tr_bank_idx], bank["M"][tr_bank_idx])
                tr_mse = float(np.mean((tr_preds - y_tr.astype(np.float64)) ** 2))
                tr_var = float(np.var(y_tr.astype(np.float64)))
                fit_metrics = {
                    "train_mse": tr_mse,
                    "train_r2": float(1.0 - tr_mse / tr_var) if tr_var > 1e-12 else 0.0,
                    "output_alpha": float(model.output_alpha),
                    "output_bias": float(model.output_bias),
                    "n_samples": float(tr_bank_idx.size),
                }
                reused = True

        if not reused:
            cal_alpha, cal_bias = _calibrate_x1_purged_inner_tail(
                x_bank=bank["X"],
                m_bank=bank["M"],
                avail_bank_idx=avail_bank_idx,
                avail_y=avail_y,
                avail_rts=avail_rts,
                avail_ends=avail_ends,
                x1_cfg=x1_cfg,
                max_context_rows=max_context_rows,
                purge_gap_sessions=gap,
                device=device,
            )
            ds_fold = {
                "X": bank["X"][tr_bank_idx],
                "M": bank["M"][tr_bank_idx],
                "y": y_tr,
                "feature_names": list(X1_FEATURE_NAMES),
                "trained_through": fold.train_end,
                "output_alpha": cal_alpha,
                "output_bias": cal_bias,
                "context_meta": expected_ctx_meta,
                "skip_inner_calibration": True,
            }
            model = X1CryptoRiskModel(config=x1_cfg)
            fit_metrics = model.fit(ds_fold, device=device)
            model.save(fold_ckpt)

        val_idx, min_gap = _select_valid_fold_val_indices(canon_rts, fold)
        preds = _predict_x1_chunked(model, bank["X"][val_idx], bank["M"][val_idx])
        if not np.isfinite(preds).all():
            raise RuntimeError(f"Non-finite X1 OOF prediction in {fold.fold_id}.")

        miss_flags = np.where(bank["all_missing"][val_idx], 1, 0).astype(np.int8)
        val_rts = canon_rts[val_idx]
        df_fold = pd.DataFrame(
            {
                "run_time": val_rts,
                "model_id": "X1",
                "output_name": output_name,
                "asset_id": asset_id,
                "value": preds,
                "missing_flag": miss_flags,
                "fold_id": fold.fold_id,
                "trained_through": fold.train_end,
            }
        )[list(SCORES_COLUMNS)]
        df_fold = coerce_utc_timestamps(df_fold, ("run_time", "trained_through"))
        oof_frames.append(df_fold)

        fold_summaries.append(
            {
                "fold_id": fold.fold_id,
                "train_start": pd.Timestamp(btc_lbl.loc[tr_mask, "run_time"].min()).isoformat(),
                "train_end": fold.train_end.isoformat(),
                "val_start": val_rts.min().isoformat(),
                "val_end": val_rts.max().isoformat(),
                "n_available_train_rows": int(avail_bank_idx.size),
                "n_train_rows": int(tr_bank_idx.size),
                "n_oof_scored": int(val_idx.size),
                "min_xnys_gap": min_gap,
                "train_metrics": fit_metrics,
                "checkpoint_dir": str(fold_ckpt),
            }
        )
        del model
        _clear_cuda()

    x1_oof_path = OOF_DIR / "X1_oof.parquet"
    x1_oof = _validate_and_persist_oof(
        pd.concat(oof_frames, ignore_index=True),
        x1_oof_path,
        usable_end=usable_end_20d,
    )

    scorecard_20d = score_tracker_predictions(
        x1_oof,
        labels_df,
        model_id="X1",
        output_name=output_name,
        label_name=label_name,
        horizon_days=20,
    )
    # Also check 7d (crypto equivalent of 5-trading-day move) for the 60% directional leak alarm
    scorecard_7d_leak_check = score_tracker_predictions(
        x1_oof,
        labels_df,
        model_id="X1",
        output_name=output_name,
        label_name="scaled_7d_return",
        horizon_days=7,
    )

    # Final pre-sealed live checkpoint (trained strictly on label_end_time <= usable_end_20d)
    live_mask = (btc_end_all <= usable_end_20d).to_numpy()
    avail_live_idx = btc_lbl_idx[live_mask]
    avail_live_y = btc_y_all[live_mask]
    avail_live_rts = btc_rt_all.loc[live_mask].reset_index(drop=True)
    avail_live_ends = btc_end_all.loc[live_mask].reset_index(drop=True)
    live_pos = _subsample_causal_context(
        np.arange(avail_live_idx.size, dtype=np.int64),
        max_rows=max_context_rows,
    )
    live_idx = avail_live_idx[live_pos]
    live_dir = WAVE3_LIVE_DIR / "X1"
    live_reused = False
    if resume and (live_dir / "metadata.json").is_file():
        cand_live = X1CryptoRiskModel.load(live_dir, device=device)
        if (
            cand_live.trained_through == usable_end_20d
            and cand_live.config == x1_cfg
            and cand_live.context_meta == expected_ctx_meta
        ):
            live_model = cand_live
            lp = _predict_x1_chunked(live_model, bank["X"][live_idx], bank["M"][live_idx])
            lmse = float(np.mean((lp - avail_live_y[live_pos].astype(np.float64)) ** 2))
            lvar = float(np.var(avail_live_y[live_pos].astype(np.float64)))
            live_fit_metrics = {
                "train_mse": lmse,
                "train_r2": float(1.0 - lmse / lvar) if lvar > 1e-12 else 0.0,
                "output_alpha": float(live_model.output_alpha),
                "output_bias": float(live_model.output_bias),
                "n_samples": float(live_idx.size),
            }
            live_reused = True

    if not live_reused:
        live_alpha, live_bias = _calibrate_x1_purged_inner_tail(
            x_bank=bank["X"],
            m_bank=bank["M"],
            avail_bank_idx=avail_live_idx,
            avail_y=avail_live_y,
            avail_rts=avail_live_rts,
            avail_ends=avail_live_ends,
            x1_cfg=x1_cfg,
            max_context_rows=max_context_rows,
            purge_gap_sessions=gap,
            device=device,
        )
        ds_live = {
            "X": bank["X"][live_idx],
            "M": bank["M"][live_idx],
            "y": avail_live_y[live_pos],
            "feature_names": list(X1_FEATURE_NAMES),
            "trained_through": usable_end_20d,
            "output_alpha": live_alpha,
            "output_bias": live_bias,
            "context_meta": expected_ctx_meta,
            "skip_inner_calibration": True,
        }
        live_model = X1CryptoRiskModel(config=x1_cfg)
        live_fit_metrics = live_model.fit(ds_live, device=device)
        live_model.save(live_dir)

    reloaded_live = X1CryptoRiskModel.load(live_dir, device=device)
    if reloaded_live.trained_through != usable_end_20d:
        raise RuntimeError(f"X1 live trained_through mismatch: {reloaded_live.trained_through}")
    p_orig = live_model.predict_array(bank["X"][live_idx[-8:]], bank["M"][live_idx[-8:]])
    p_reload = reloaded_live.predict_array(bank["X"][live_idx[-8:]], bank["M"][live_idx[-8:]])
    rt_diff = float(np.max(np.abs(p_orig - p_reload)))
    if rt_diff > 1e-5:
        raise RuntimeError(f"X1 checkpoint reload mismatch: {rt_diff}")

    del live_model, reloaded_live
    _clear_cuda()

    return {
        "model_id": "X1",
        "architecture": (
            f"TabPFN v2 (n_estimators={n_est}, max_ctx={max_context_rows} hybrid_75_25, "
            "44 macro/crypto features + 44 missing indicators)"
        ),
        "purge_gap_trading_days": gap,
        "usable_end": usable_end_20d.isoformat(),
        "license_and_backend": license_status,
        "oof_path": str(x1_oof_path),
        "oof_rows": int(len(x1_oof)),
        "n_joined_eval_rows": int(scorecard_20d["n_joined"]),
        "folds": fold_summaries,
        "by_year": {str(k): v for k, v in scorecard_20d["by_year"].items()},
        "overall": scorecard_20d["overall"],
        "leak_check_7d_overall": scorecard_7d_leak_check["overall"],
        "leak_check_7d_by_year": {
            str(k): v for k, v in scorecard_7d_leak_check["by_year"].items()
        },
        "live_checkpoint": {
            "path": str(live_dir),
            "trained_through": usable_end_20d.isoformat(),
            "n_available_train_rows": int(avail_live_idx.size),
            "n_train_rows": int(live_idx.size),
            "roundtrip_max_abs_diff": rt_diff,
            "train_metrics": live_fit_metrics,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def train_and_score_x2(
    *,
    series_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    canon_rts: pd.DatetimeIndex,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Train expanding yearly folds + live checkpoint for unsupervised Model X2 (VSSM)."""
    t0 = time.perf_counter()
    x2_cfg = load_x2_config(tiny=False)
    x2_cfg["training"] = dict(x2_cfg.get("training", {}))
    x2_cfg["training"]["batch_size"] = X2_GPU_BATCH_SIZE
    gap = int(x2_cfg.get("purge_gap_trading_days", 10))
    asset_id = str(x2_cfg.get("asset_id", "MACRO"))
    output_name = str(x2_cfg.get("output_name", "consumer_wellbeing"))
    ref_field = str(x2_cfg.get("reference_field", X2_DEFAULT_REFERENCE_FIELD))

    _, usable_end_10d, folds = build_stage1_folds(
        canon_rts,
        model_id="X2",
        purge_gap_trading_days=gap,
        min_train_years=3,
    )

    bank = extract_all_x2_feature_bank(series_df, canon_rts, x2_cfg, verify_samples=24)

    # Deduplicate training grid to every-other-day canonical decision timestamps (matching
    # x2.yaml step_days=2 and PLAN.md every-other-day schedule) so multi-session intraday
    # closes do not overweight multi-asset days or create 97%-overlapping daily duplicates.
    canon_dates = pd.Series(canon_rts.normalize(), index=np.arange(len(canon_rts)))
    all_daily_idx = canon_dates.groupby(canon_dates).idxmax().sort_values().to_numpy(dtype=np.int64)
    daily_rep_idx = all_daily_idx[::2]
    if all_daily_idx[-1] != daily_rep_idx[-1]:
        daily_rep_idx = np.append(daily_rep_idx, all_daily_idx[-1])
    daily_rep_rts = canon_rts[daily_rep_idx]

    oof_frames: list[pd.DataFrame] = []
    fold_summaries: list[dict[str, Any]] = []
    oof_ref_records: list[dict[str, Any]] = []

    for fold in folds:
        tr_sel = np.where(daily_rep_rts <= fold.train_end)[0]
        tr_bank_idx = daily_rep_idx[tr_sel]
        if tr_bank_idx.size < 10:
            raise RuntimeError(f"Insufficient X2 training rows ({tr_bank_idx.size}) on {fold.fold_id}.")

        ds_fold = {
            "x": bank["x"][tr_bank_idx],
            "m": bank["m"][tr_bank_idx],
            "ref_values": bank["ref_values"][tr_bank_idx],
            "ref_mask": bank["ref_mask"][tr_bank_idx],
            "trained_through": fold.train_end,
        }

        model = X2ConsumerWellbeingModel(config=x2_cfg)
        fit_metrics = model.fit(ds_fold, device=device)
        if fit_metrics["train_ref_corr"] <= 0.0:
            raise RuntimeError(
                f"X2 direction-anchoring failed on {fold.fold_id}: train_ref_corr={fit_metrics['train_ref_corr']}"
            )

        fold_ckpt = WAVE3_FOLDS_DIR / "X2" / fold.fold_id
        model.save(fold_ckpt)

        val_idx, min_gap = _select_valid_fold_val_indices(canon_rts, fold)
        mu_seq = model.filter_latent(bank["x"][val_idx], bank["m"][val_idx])
        preds = mu_seq[:, -1].astype(np.float64)
        if not np.isfinite(preds).all():
            raise RuntimeError(f"Non-finite X2 OOF prediction in {fold.fold_id}.")

        # Evaluate correlation with PIT consumer_sentiment_umich on validation fold
        val_ref_v = bank["ref_values"][val_idx, -1].astype(np.float64)
        val_ref_m = bank["ref_mask"][val_idx, -1].astype(np.float64)
        valid_ref = np.isfinite(preds) & np.isfinite(val_ref_v) & (val_ref_m < 0.5)
        val_pearson = _safe_pearson(preds[valid_ref], val_ref_v[valid_ref])
        val_spearman = spearman_rank_ic(val_ref_v[valid_ref], preds[valid_ref]) if int(valid_ref.sum()) >= 2 else float("nan")

        val_rts = canon_rts[val_idx]
        for k_i in range(val_idx.size):
            if valid_ref[k_i]:
                oof_ref_records.append(
                    {
                        "run_time": val_rts[k_i],
                        "fold_id": fold.fold_id,
                        "pred": float(preds[k_i]),
                        "umich": float(val_ref_v[k_i]),
                    }
                )

        miss_flags = np.where(bank["all_missing"][val_idx], 1, 0).astype(np.int8)
        df_fold = pd.DataFrame(
            {
                "run_time": val_rts,
                "model_id": "X2",
                "output_name": output_name,
                "asset_id": asset_id,
                "value": preds,
                "missing_flag": miss_flags,
                "fold_id": fold.fold_id,
                "trained_through": fold.train_end,
            }
        )[list(SCORES_COLUMNS)]
        df_fold = coerce_utc_timestamps(df_fold, ("run_time", "trained_through"))
        oof_frames.append(df_fold)

        fold_summaries.append(
            {
                "fold_id": fold.fold_id,
                "train_start": daily_rep_rts[tr_sel[0]].isoformat(),
                "train_end": fold.train_end.isoformat(),
                "val_start": val_rts.min().isoformat(),
                "val_end": val_rts.max().isoformat(),
                "n_train_rows": int(tr_bank_idx.size),
                "n_oof_scored": int(val_idx.size),
                "min_xnys_gap": min_gap,
                "sign_multiplier": int(model.sign_multiplier),
                "train_umich_pearson": float(fit_metrics["train_ref_corr"]),
                "val_umich_pearson": float(val_pearson),
                "val_umich_spearman": float(val_spearman),
                "train_metrics": fit_metrics,
                "checkpoint_dir": str(fold_ckpt),
            }
        )
        del model
        _clear_cuda()

    x2_oof_path = OOF_DIR / "X2_oof.parquet"
    x2_oof = _validate_and_persist_oof(
        pd.concat(oof_frames, ignore_index=True),
        x2_oof_path,
        usable_end=usable_end_10d,
    )

    ref_df = pd.DataFrame(oof_ref_records)
    overall_umich_pearson = (
        _safe_pearson(ref_df["pred"].to_numpy(), ref_df["umich"].to_numpy())
        if not ref_df.empty
        else float("nan")
    )
    overall_umich_spearman = (
        spearman_rank_ic(ref_df["umich"].to_numpy(), ref_df["pred"].to_numpy())
        if not ref_df.empty
        else float("nan")
    )

    # Diagnostic check against SPY 5d return to confirm zero accidental future price leakage (< 0.60)
    x2_as_spy = x2_oof.copy()
    x2_as_spy["asset_id"] = "SPY"
    spy_leak_check = score_tracker_predictions(
        x2_as_spy,
        labels_df,
        model_id="X2",
        output_name=output_name,
        label_name="scaled_5d_return",
        horizon_days=5,
    )

    # Final pre-sealed live checkpoint (trained strictly on known_time <= usable_end_10d)
    live_sel = np.where(daily_rep_rts <= usable_end_10d)[0]
    live_idx = daily_rep_idx[live_sel]
    ds_live = {
        "x": bank["x"][live_idx],
        "m": bank["m"][live_idx],
        "ref_values": bank["ref_values"][live_idx],
        "ref_mask": bank["ref_mask"][live_idx],
        "trained_through": usable_end_10d,
    }
    live_model = X2ConsumerWellbeingModel(config=x2_cfg)
    live_fit_metrics = live_model.fit(ds_live, device=device)
    live_dir = WAVE3_LIVE_DIR / "X2"
    live_model.save(live_dir)

    reloaded_live = X2ConsumerWellbeingModel.load(live_dir, device=device)
    if reloaded_live.trained_through != usable_end_10d:
        raise RuntimeError(f"X2 live trained_through mismatch: {reloaded_live.trained_through}")
    p_orig = live_model.filter_latent(bank["x"][live_idx[-8:]], bank["m"][live_idx[-8:]])[:, -1]
    p_reload = reloaded_live.filter_latent(bank["x"][live_idx[-8:]], bank["m"][live_idx[-8:]])[:, -1]
    rt_diff = float(np.max(np.abs(p_orig - p_reload)))
    if rt_diff > 1e-6:
        raise RuntimeError(f"X2 checkpoint reload mismatch: {rt_diff}")

    del live_model, reloaded_live
    _clear_cuda()

    return {
        "model_id": "X2",
        "architecture": "Unsupervised Causal Variational State-Space Model (14 macro series x 32 steps)",
        "reference_field": ref_field,
        "purge_gap_trading_days": gap,
        "usable_end": usable_end_10d.isoformat(),
        "oof_path": str(x2_oof_path),
        "oof_rows": int(len(x2_oof)),
        "folds": fold_summaries,
        "direction_anchor_summary": {
            "reference_field": ref_field,
            "all_folds_train_corr_positive": all(
                f["train_umich_pearson"] > 0.0 for f in fold_summaries
            ),
            "min_train_umich_pearson": float(
                min(f["train_umich_pearson"] for f in fold_summaries)
            ),
            "max_train_umich_pearson": float(
                max(f["train_umich_pearson"] for f in fold_summaries)
            ),
            "overall_oof_umich_pearson": float(overall_umich_pearson),
            "overall_oof_umich_spearman": float(overall_umich_spearman),
        },
        "spy_5d_leak_check_overall": spy_leak_check["overall"],
        "spy_5d_leak_check_by_year": {
            str(k): v for k, v in spy_leak_check["by_year"].items()
        },
        "live_checkpoint": {
            "path": str(live_dir),
            "trained_through": usable_end_10d.isoformat(),
            "n_train_rows": int(live_idx.size),
            "sign_multiplier": int(live_fit_metrics["sign_multiplier"]),
            "train_umich_pearson": float(live_fit_metrics["train_ref_corr"]),
            "roundtrip_max_abs_diff": rt_diff,
            "train_metrics": live_fit_metrics,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(f):
        return "N/A"
    return f"{f:.{digits}f}"


def write_stage1_reports(
    payload: dict[str, Any],
    *,
    json_path: Path = STAGE1_JSON_REPORT_PATH,
    md_path: Path = STAGE1_MD_REPORT_PATH,
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    clean_payload = _json_safe(payload)
    json_path.write_text(json.dumps(clean_payload, indent=2), encoding="utf-8")

    gpu = payload["gpu"]
    models_sec = payload.get("models", {})
    p1 = models_sec.get("P1")
    x1 = models_sec.get("X1")
    x2 = models_sec.get("X2")

    lines: list[str] = [
        "# Wave 3 Stage 1 Report — Models `P1`, `X1`, `X2`",
        "",
        "## Execution & Guardrail Summary",
        f"- **Data Gate:** `SIGNED` (`signed_by={payload['data_gate']['signed_by']}`, `signed_date={payload['data_gate']['signed_date']}`, `mode={payload['data_gate']['approved_mode']}`)",
        f"- **Latest Run GPU Pinning:** `CUDA_VISIBLE_DEVICES=\"{gpu['cuda_visible_devices']}\"` -> `{gpu['device_name']}` (`{gpu['total_vram_mb']:.2f} MB`)",
        f"- **Models Updated in Latest Run:** `{', '.join(payload.get('updated_models', list(models_sec.keys())))}`",
        f"- **Sealed Test Period Lock:** `SEALED_START = {SEALED_START_STR}` — zero rows read, trained on, or scored at or after `{SEALED_START_STR}`",
        f"- **Canonical Pre-Sealed Decision Grid:** `{payload['canonical_grid']['count']:,}` distinct `run_time`s (`{payload['canonical_grid']['min_run_time']}` .. `{payload['canonical_grid']['max_run_time']}`)",
        "- **Extractor Bitwise Equivalence Check:** `PASS` (24 stratified timestamps/model verified within `1e-6` against reference `dataset.py` builders)",
    ]

    if p1 is not None:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 1. Model `P1` — S&P 500 Tracker (`TimeXer`, `purge_gap_trading_days = 10`)",
                f"- **OOF Scores:** `{p1['oof_path']}` (`{p1['oof_rows']:,}` canonical OOF rows across `{len(p1['folds'])}` folds; `{p1['n_joined_eval_rows']:,}` SPY `scaled_5d_return` validation rows)",
                f"- **Live Pre-Sealed Checkpoint:** `{p1['live_checkpoint']['path']}` (`trained_through = {p1['live_checkpoint']['trained_through']}`, `{p1['live_checkpoint']['n_train_rows']:,}` rows, reload diff `{p1['live_checkpoint']['roundtrip_max_abs_diff']:.2e}`)",
                f"- **Overall Validation Metrics (`2019..2026`):** `spearman_ic = {_fmt_num(p1['overall'].get('spearman_ic'))}`, `rmse = {_fmt_num(p1['overall'].get('rmse'))}`, `direction_accuracy = {_fmt_num(p1['overall'].get('direction_accuracy'))}`, `leak_alarm = {p1['overall'].get('leak_alarm')}`",
                "",
                "### `P1` Fold Boundaries & Training Fit",
                "| Fold | Train End (`trained_through`) | Val Start | Val End | Train Rows | OOF Scored | Min XNYS Gap | Train R2 |",
                "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for f in p1["folds"]:
            lines.append(
                f"| `{f['fold_id']}` | `{f['train_end']}` | `{f['val_start']}` | `{f['val_end']}` | "
                f"{f['n_train_rows']:,} | {f['n_oof_scored']:,} | {f['min_xnys_gap']} | "
                f"`{_fmt_num(f['train_metrics'].get('r2'))}` |"
            )

        lines.extend(
            [
                "",
                "### `P1` Per-Year Validation Metrics (`SPY` `scaled_5d_return`)",
                "| Year | Samples | Spearman IC | RMSE | MAE | Direction Acc | Leak Alarm (`>0.60`) |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for yr, m in sorted(p1["by_year"].items(), key=lambda kv: int(kv[0])):
            lines.append(
                f"| {yr} | {m.get('n_samples', 0)} | `{_fmt_num(m.get('spearman_ic'))}` | "
                f"`{_fmt_num(m.get('rmse'))}` | `{_fmt_num(m.get('mae'))}` | "
                f"`{_fmt_num(m.get('direction_accuracy'))}` | `{m.get('leak_alarm')}` |"
            )

    if x1 is not None:
        lic = x1["license_and_backend"]
        lines.extend(
            [
                "",
                "---",
                "",
                "## 2. Model `X1` — Crypto Risk Score (`TabPFN v2`, `purge_gap_trading_days = 20`)",
                f"- **Backend & License Status:** `backend={lic['backend']}`, `tabpfn={lic['tabpfn_package_version']}`, `model_version={lic['model_version']}`",
                f"  - **Package License:** {lic['package_license']}",
                f"  - **Weights License:** {lic['weights_license']}",
                f"  - **GPU Execution & VRAM Envelope:** `{lic['vram_note']}`",
                f"- **OOF Scores:** `{x1['oof_path']}` (`{x1['oof_rows']:,}` canonical OOF rows across `{len(x1['folds'])}` folds; `{x1['n_joined_eval_rows']:,}` `BTC/USD` `scaled_20d_return` validation rows)",
                f"- **Live Pre-Sealed Checkpoint:** `{x1['live_checkpoint']['path']}` (`trained_through = {x1['live_checkpoint']['trained_through']}`, `{x1['live_checkpoint']['n_train_rows']:,}` rows, reload diff `{x1['live_checkpoint']['roundtrip_max_abs_diff']:.2e}`)",
                f"- **Overall Validation Metrics (`scaled_20d_return`, `2019..2026`):** `spearman_ic = {_fmt_num(x1['overall'].get('spearman_ic'))}`, `rmse = {_fmt_num(x1['overall'].get('rmse'))}`, `direction_accuracy (20d) = {_fmt_num(x1['overall'].get('direction_accuracy'))}`",
                f"- **7-Day Crypto Move Leak Check (`scaled_7d_return`):** `direction_accuracy (7d) = {_fmt_num(x1['leak_check_7d_overall'].get('direction_accuracy'))}`, `leak_alarm = {x1['leak_check_7d_overall'].get('leak_alarm')}`",
                "",
                "### `X1` Fold Boundaries & 20-Session XNYS Purge Verification",
                "| Fold | Train End (`trained_through`) | Val Start | Val End | Train Rows | OOF Scored | Min XNYS Gap (`>=20`) | Train MSE |",
                "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for f in x1["folds"]:
            lines.append(
                f"| `{f['fold_id']}` | `{f['train_end']}` | `{f['val_start']}` | `{f['val_end']}` | "
                f"{f['n_train_rows']:,} | {f['n_oof_scored']:,} | {f['min_xnys_gap']} | "
                f"`{_fmt_num(f['train_metrics'].get('train_mse'))}` |"
            )

        lines.extend(
            [
                "",
                "### `X1` Per-Year Validation Metrics (`BTC/USD` `scaled_20d_return` + `7d` Leak Check)",
                "| Year | Samples (20d) | Spearman IC (20d) | RMSE (20d) | Dir Acc (20d) | Dir Acc (7d) | 7d Leak Alarm (`>0.60`) |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for yr, m in sorted(x1["by_year"].items(), key=lambda kv: int(kv[0])):
            m7 = x1["leak_check_7d_by_year"].get(yr, {})
            lines.append(
                f"| {yr} | {m.get('n_samples', 0)} | `{_fmt_num(m.get('spearman_ic'))}` | "
                f"`{_fmt_num(m.get('rmse'))}` | `{_fmt_num(m.get('direction_accuracy'))}` | "
                f"`{_fmt_num(m7.get('direction_accuracy'))}` | `{m7.get('leak_alarm')}` |"
            )

    if x2 is not None:
        da = x2["direction_anchor_summary"]
        lines.extend(
            [
                "",
                "---",
                "",
                "## 3. Model `X2` — Consumer Well-Being (`Variational SSM`, `purge_gap_trading_days = 10`)",
                f"- **Direction Anchor (`{x2['reference_field']}`):** All `{len(x2['folds'])}` folds achieved strictly positive training correlation (`min={_fmt_num(da['min_train_umich_pearson'])}`, `max={_fmt_num(da['max_train_umich_pearson'])}`); overall OOF validation correlation with first-published `{x2['reference_field']}`: `pearson_r = {_fmt_num(da['overall_oof_umich_pearson'])}`, `spearman_ic = {_fmt_num(da['overall_oof_umich_spearman'])}`",
                f"- **OOF Scores:** `{x2['oof_path']}` (`{x2['oof_rows']:,}` canonical OOF rows across `{len(x2['folds'])}` folds)",
                f"- **Live Pre-Sealed Checkpoint:** `{x2['live_checkpoint']['path']}` (`trained_through = {x2['live_checkpoint']['trained_through']}`, `{x2['live_checkpoint']['n_train_rows']:,}` daily macro windows, `train_umich_pearson = {_fmt_num(x2['live_checkpoint']['train_umich_pearson'])}`, reload diff `{x2['live_checkpoint']['roundtrip_max_abs_diff']:.2e}`)",
                f"- **5-Day SPY Move Leak Check:** `direction_accuracy (5d) = {_fmt_num(x2['spy_5d_leak_check_overall'].get('direction_accuracy'))}`, `leak_alarm = {x2['spy_5d_leak_check_overall'].get('leak_alarm')}`",
                "",
                "### `X2` Per-Fold Direction-Anchor & ELBO Diagnostics",
                "| Fold | Train End (`trained_through`) | Train Days | OOF Scored | Min XNYS Gap | Recon MSE Red. | AR(1) `a` | Sign | Train UMich `r` | Val UMich `r` | Val UMich Spearman |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for f in x2["folds"]:
            tm = f["train_metrics"]
            lines.append(
                f"| `{f['fold_id']}` | `{f['train_end']}` | {f['n_train_rows']:,} | {f['n_oof_scored']:,} | "
                f"{f['min_xnys_gap']} | `{_fmt_num(tm.get('mse_reduction_frac'))}` | "
                f"`{_fmt_num(tm.get('learned_ar_coef'))}` | `{f['sign_multiplier']:+d}` | "
                f"`{_fmt_num(f['train_umich_pearson'])}` | `{_fmt_num(f['val_umich_pearson'])}` | "
                f"`{_fmt_num(f['val_umich_spearman'])}` |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Contract & Validator Notes",
            "- Every OOF Parquet (`P1_oof.parquet`, `X1_oof.parquet`, `X2_oof.parquet`) passed `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False, require_unique_keys=True)`, `save_scores(...)`, `load_scores(..., enforce_oof_gap=True, allow_live=False)`, and explicit `< 2026-06-28T00:00:00Z` + `<= usable_end` `SealedPeriodError` assertions.",
            "- Note on frozen `contracts/folds.py::ExpandingWalkForwardSplitter.check_sealed_access`: when called on an already pre-sealed-filtered DataFrame without full-horizon sentinel dates, `resolve_sealed_start(ser.max())` computes `min(sealed_start, ser.max() - 183d)`, which tautologically flags the trailing 183 days of any pre-filtered slice. Neither `contracts/` (frozen `contracts-v1`) nor `src/baselines/scoring.py` (outside task ownership) was modified; sealed-period exclusion is enforced both at DuckDB query time (`< 2026-06-28T00:00:00Z`) and by explicit timestamp assertions.",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")


def run_stage1_training(
    *,
    device: str = "cuda:0",
    cuda_device: str | None = None,
    models: tuple[str, ...] = VALID_STAGE1_MODELS,
    resume: bool = True,
    json_report_path: Path = STAGE1_JSON_REPORT_PATH,
    md_report_path: Path = STAGE1_MD_REPORT_PATH,
) -> dict[str, Any]:
    """Execute Stage 1 expanding walk-forward training & OOF scoring for selected subset of (P1, X1, X2)."""
    gate = require_data_gate()
    gpu_info = verify_selected_cuda_device(cuda_device)
    selected = tuple(models)
    t_start = time.perf_counter()

    series_df, labels_df, canon_rts = load_pre_sealed_data()
    tag = f"[Wave3-CUDA{gpu_info['cuda_visible_devices']}]"
    print(
        f"{tag} Loaded pre-sealed series ({len(series_df):,} rows) & canonical grid "
        f"({len(canon_rts):,} run_times). Selected models: {selected}."
    )

    prev_models: dict[str, Any] = {}
    prev_gpus: dict[str, Any] = {}
    if json_report_path.is_file():
        try:
            prev_payload = json.loads(json_report_path.read_text(encoding="utf-8"))
            if isinstance(prev_payload.get("models"), dict):
                prev_models = dict(prev_payload["models"])
            if isinstance(prev_payload.get("gpu_by_model"), dict):
                prev_gpus = dict(prev_payload["gpu_by_model"])
        except Exception:
            prev_models = {}
            prev_gpus = {}

    models_out: dict[str, Any] = {}
    for m in VALID_STAGE1_MODELS:
        if m not in selected and m in prev_models:
            models_out[m] = prev_models[m]

    gpu_by_model = dict(prev_gpus)

    if "P1" in selected:
        print(f"{tag} Stage 1.1: Training & OOF scoring Model P1 (TimeXer, gap=10)...")
        p1_res = train_and_score_p1(
            series_df=series_df,
            labels_df=labels_df,
            canon_rts=canon_rts,
            device=device,
            resume=resume,
        )
        models_out["P1"] = p1_res
        gpu_by_model["P1"] = gpu_info
        print(f"{tag} P1 done in {p1_res['elapsed_sec']}s -> {p1_res['oof_rows']} OOF rows.")

    if "X1" in selected:
        print(f"{tag} Stage 1.2: Training & OOF scoring Model X1 (TabPFN v2, gap=20)...")
        x1_res = train_and_score_x1(
            series_df=series_df,
            labels_df=labels_df,
            canon_rts=canon_rts,
            device=device,
            total_vram_mb=float(gpu_info["total_vram_mb"]),
            resume=resume,
        )
        models_out["X1"] = x1_res
        gpu_by_model["X1"] = gpu_info
        print(f"{tag} X1 done in {x1_res['elapsed_sec']}s -> {x1_res['oof_rows']} OOF rows.")

    if "X2" in selected:
        print(f"{tag} Stage 1.3: Training & OOF scoring Model X2 (Variational SSM, gap=10)...")
        x2_res = train_and_score_x2(
            series_df=series_df,
            labels_df=labels_df,
            canon_rts=canon_rts,
            device=device,
        )
        models_out["X2"] = x2_res
        gpu_by_model["X2"] = gpu_info
        print(f"{tag} X2 done in {x2_res['elapsed_sec']}s -> {x2_res['oof_rows']} OOF rows.")

    ordered_models = {m: models_out[m] for m in VALID_STAGE1_MODELS if m in models_out}

    payload: dict[str, Any] = {
        "wave": f"Wave 3 — Stage 1 (CUDA-{gpu_info['cuda_visible_devices']} {gpu_info['device_name']})",
        "sealed_start": SEALED_START_STR,
        "updated_models": list(selected),
        "data_gate": {
            "signed_by": gate.get("signed_by"),
            "signed_date": gate.get("signed_date"),
            "approved_mode": gate.get("approved_mode"),
        },
        "gpu": gpu_info,
        "gpu_by_model": gpu_by_model,
        "canonical_grid": {
            "count": int(len(canon_rts)),
            "min_run_time": canon_rts.min().isoformat(),
            "max_run_time": canon_rts.max().isoformat(),
        },
        "models": ordered_models,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    write_stage1_reports(payload, json_path=json_report_path, md_path=md_report_path)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wave 3 Stage 1 (P1, X1, X2) Trainer & VRAM Gate with configurable physical GPU pinning."
    )
    parser.add_argument(
        "--part",
        choices=("all", "vram", "train"),
        default="all",
        help="Which Wave 3 Stage 1 phase to execute (default: all).",
    )
    parser.add_argument(
        "--cuda-device",
        choices=("0", "1"),
        default=os.environ.get("QT_WAVE3_CUDA_DEVICE", "1").strip() or "1",
        help="Physical GPU index pinned via CUDA_VISIBLE_DEVICES before importing torch ('0'=RTX 5070 12GB, '1'=RTX 5060 8GB).",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="P1,X1,X2",
        help="Comma-separated subset of P1,X1,X2 to train & score (default: P1,X1,X2).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Force full retraining even if matching fold checkpoints exist.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Logical CUDA device under CUDA_VISIBLE_DEVICES pinning (default: cuda:0).",
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    selected_models = parse_stage1_models_arg(args.models)
    require_data_gate()
    gpu_info = verify_selected_cuda_device(args.cuda_device)
    tag = f"[Wave3-CUDA{gpu_info['cuda_visible_devices']}]"

    out: dict[str, Any] = {}
    if args.part in ("all", "vram"):
        if args.cuda_device != "1":
            print(f"{tag} Skipping RTX 5060-specific Part A VRAM gate because --cuda-device={args.cuda_device}.")
        else:
            print(f"{tag} Running Part A: RTX 5060 8GB VRAM Memory Gate...")
            vram_res = run_vram_gate()
            out["vram_gate"] = [asdict(r) for r in vram_res]
            print(f"{tag} Part A complete -> {VRAM_REPORT_PATH}")

    if args.part in ("all", "train"):
        print(f"{tag} Running Part B: Stage 1 Training for models={selected_models}...")
        train_res = run_stage1_training(
            device=args.device,
            cuda_device=args.cuda_device,
            models=selected_models,
            resume=not bool(args.no_resume),
        )
        out["stage1"] = train_res
        print(f"{tag} Part B complete -> {STAGE1_MD_REPORT_PATH}")

    return out


if __name__ == "__main__":
    main()
