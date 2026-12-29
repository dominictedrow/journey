"""Wave 3 CUDA-0 (RTX 5070 12GB) VRAM Gate & Stage 1 Model N1 Expanding Walk-Forward Trainer.

Enforces:
- Strict GPU 0 pinning (`os.environ["CUDA_VISIBLE_DEVICES"] = "0"` before importing PyTorch).
- Hard data gate check (`src.lock.require_data_gate()`) prior to any GPU or real-data access.
- Hard sealed period lock (`SEALED_START = 2026-06-28T00:00:00Z`): zero rows with
  `known_time >= SEALED_START`, `run_time >= SEALED_START`, or `label_end_time >= SEALED_START`
  are ever read, trained on, or scored.
- Expanding yearly walk-forward folds (`wf_2019 .. wf_2026`) with >= 10 XNYS session purge gap.
"""

from __future__ import annotations

import os
from pathlib import Path

# Strictly pin process visibility to physical GPU 0 (RTX 5070 12GB) before importing torch.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if "HF_HOME" not in os.environ and Path("D:/hf-home").is_dir():
    os.environ["HF_HOME"] = str(Path("D:/hf-home"))

import argparse
import gc
import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from contracts.calendar import count_xnys_sessions_between
from contracts.folds import ExpandingWalkForwardSplitter, SealedPeriodError, WalkForwardFold
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps
from contracts.validators import _to_utc_ts
from src.baselines.benchmarks import KeywordFilterBaseline
from src.baselines.scoring import (
    SCORE_KEY_COLUMNS,
    compute_metrics_bundle,
    compute_yearly_metrics,
    evaluate_keep_decision,
    load_scores,
    save_scores,
    validate_oof_scores,
)
from src.lock import enforce_cpu_when_locked, require_data_gate
from src.models.n1.dataset import articles_df_to_records, normalize_article_text
from src.models.n1.model import DEFAULT_N1_CONFIG_PATH, N1NewsFilterModel, load_n1_config
from src.paths import DATA_CLEAN_DIR, DATA_DIR, DATA_LABELS_DIR, MODELS_DIR, REPORTS_DIR, resolve_env_file

try:
    from dotenv import load_dotenv as _load_dotenv

    _env_file = resolve_env_file()
    if _env_file is not None:
        _load_dotenv(_env_file, override=False)
except Exception:
    pass

SEALED_START_ISO = "2026-06-28T00:00:00Z"
SEALED_START = pd.Timestamp(SEALED_START_ISO)
DATASET_HORIZON_ANCHOR = pd.Timestamp("2026-12-28T00:00:00Z")

DEFAULT_VRAM_REPORT_PATH = REPORTS_DIR / "W3_vram_cuda0.md"
DEFAULT_STAGE1_MD_PATH = REPORTS_DIR / "W3_stage1_N1.md"
DEFAULT_STAGE1_JSON_PATH = REPORTS_DIR / "W3_stage1_N1.json"
DEFAULT_N1_OOF_PATH = DATA_DIR / "scores" / "oof" / "N1_oof.parquet"
DEFAULT_N1_LIVE_DIR = MODELS_DIR / "wave3" / "N1"
DEFAULT_N1_FOLDS_DIR = MODELS_DIR / "wave3_folds" / "N1"


@dataclass
class VramProbeResult:
    model_id: str
    stage: str
    architecture: str
    license_note: str
    precision: str
    batch_shape: str
    total_params: int
    trainable_params: int
    static_alloc_mb: float
    peak_alloc_mb: float
    peak_reserved_mb: float
    step_ms: float
    loss_value: float
    status: str
    notes: str = ""


def _assert_cuda0_pinned() -> tuple[torch.device, str, float]:
    """Verify CUDA_VISIBLE_DEVICES='0' isolated physical GPU 0 (RTX 5070 12GB)."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError(
            f"Expected CUDA_VISIBLE_DEVICES='0', found '{os.environ.get('CUDA_VISIBLE_DEVICES')}'."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; expected RTX 5070 on cuda:0.")
    count = torch.cuda.device_count()
    if count != 1:
        raise RuntimeError(f"Strict GPU pinning violated: torch.cuda.device_count()={count} (expected 1).")
    dev = torch.device("cuda:0")
    name = torch.cuda.get_device_name(0)
    if "5060" in name:
        raise RuntimeError(f"Forbidden GPU detected on visible index 0: {name}")
    total_mb = float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 * 1024.0)
    return dev, name, total_mb


def _cleanup_cuda() -> None:
    """Release Python & PyTorch caching allocator memory on cuda:0."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize(0)
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats(0)


def _mb(num_bytes: int | float) -> float:
    return float(num_bytes) / (1024.0 * 1024.0)


def _check_hf_qwen_candidates() -> list[dict[str, Any]]:
    """Query HuggingFace Hub metadata for N3-N6 4-bit LLM candidates."""
    from huggingface_hub import HfApi

    api = HfApi()
    out: list[dict[str, Any]] = []
    for repo in ("Qwen/Qwen3-8B", "Qwen/Qwen2.5-7B-Instruct"):
        try:
            info = api.model_info(repo, files_metadata=True)
            weight_bytes = sum(
                int(s.size or 0)
                for s in (info.siblings or [])
                if s.rfilename.endswith((".safetensors", ".bin"))
            )
            license_tag = ""
            if info.card_data and getattr(info.card_data, "license", None):
                license_tag = str(info.card_data.license)
            out.append(
                {
                    "repo_id": repo,
                    "available": True,
                    "gated": bool(info.gated),
                    "license": license_tag or "apache-2.0",
                    "bf16_safetensors_gb": round(weight_bytes / (1024.0**3), 2),
                    "est_nf4_vram_gb": round((weight_bytes / 4.0) / (1024.0**3) * 1.15, 2),
                }
            )
        except Exception as exc:
            out.append({"repo_id": repo, "available": False, "error": str(exc)})
    return out


# ---------------------------------------------------------------------------
# Part A: Short VRAM Memory Test on cuda:0 (RTX 5070 12GB)
# ---------------------------------------------------------------------------


def _probe_n1(dev: torch.device) -> VramProbeResult:
    _cleanup_cuda()
    cfg = load_n1_config(tiny=False)
    bsz = int(cfg["training"]["batch_size"])  # 16
    seq_len = int(cfg["inputs"]["max_seq_len"])  # 512

    model = N1NewsFilterModel(config=cfg)
    total_p = model.count_parameters()
    train_p = int(sum(p.numel() for p in model.net.parameters() if p.requires_grad))

    model.net.to(dev)
    model.net.train()
    torch.cuda.synchronize(dev)
    static_mb = _mb(torch.cuda.memory_allocated(dev))
    torch.cuda.reset_peak_memory_stats(dev)

    sample_texts = [
        f"2025-03-15 | SPY NVDA | Federal Reserve rate outlook and semiconductor revenue report #{i} "
        + ("market liquidity earnings guidance inflation " * 80)
        for i in range(bsz)
    ]
    input_ids, attn_mask = model._tokenize(sample_texts)
    input_ids = input_ids.to(dev)
    attn_mask = attn_mask.to(dev)
    targets = torch.linspace(0.1, 0.9, steps=bsz, device=dev, dtype=torch.float32)
    opt = torch.optim.AdamW(model.net.parameters(), lr=2e-5, weight_decay=0.01)

    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model.net.encode_logits(input_ids, attn_mask)
    loss = F.binary_cross_entropy_with_logits(logits.float(), targets)
    loss.backward()
    nn.utils.clip_grad_norm_(model.net.parameters(), 1.0)
    opt.step()
    torch.cuda.synchronize(dev)
    step_ms = (time.perf_counter() - t0) * 1000.0

    peak_alloc = _mb(torch.cuda.max_memory_allocated(dev))
    peak_res = _mb(torch.cuda.max_memory_reserved(dev))
    loss_val = float(loss.detach().cpu().item())
    ok = math.isfinite(loss_val)

    del opt, logits, loss, input_ids, attn_mask, targets, model
    _cleanup_cuda()
    return VramProbeResult(
        model_id="N1",
        stage="Stage 1",
        architecture=f"HF ModernBERT ({cfg['architecture']['hf_backbone']})",
        license_note="Apache-2.0",
        precision="fp32 weights + bf16 AMP",
        batch_shape=f"B={bsz}, L={seq_len}",
        total_params=total_p,
        trainable_params=train_p,
        static_alloc_mb=static_mb,
        peak_alloc_mb=peak_alloc,
        peak_reserved_mb=peak_res,
        step_ms=step_ms,
        loss_value=loss_val,
        status="PASS" if ok else "FAIL",
        notes="Full 512-token sequence length",
    )


def _probe_n2_single(
    dev: torch.device,
    *,
    bsz: int,
    use_bf16: bool,
    grad_ckpt: bool = False,
    backbone_override: str | None = None,
) -> VramProbeResult:
    from src.models.n2.model import (
        HierarchicalMarketDeciderNet,
        N2Config,
        N2MarketDeciderModel,
        load_n2_config,
    )

    _cleanup_cuda()
    cfg = load_n2_config(tiny=False)
    if backbone_override is not None:
        cfg.setdefault("architecture", {})["hf_backbone"] = backbone_override
    backbone_name = str(cfg["architecture"]["hf_backbone"])
    max_art = int(cfg["inputs"]["max_articles"])  # 64
    seq_len = int(cfg["inputs"]["max_seq_len"])  # 256

    tok_note = ""
    try:
        model_obj: Any = N2MarketDeciderModel(config=cfg)
        net = model_obj.net
    except (ImportError, ValueError) as exc:
        # microsoft/deberta-v3-small spm.model requires optional sentencepiece in Python 3.14;
        # HierarchicalMarketDeciderNet still loads full pretrained DebertaV2Model weights cleanly.
        tok_note = f"; spm tokenizer skipped ({type(exc).__name__}: sentencepiece missing; weights loaded)"
        arch_cfg = N2Config.from_yaml_dict(cfg)
        net = HierarchicalMarketDeciderNet(arch_cfg)
        model_obj = net

    if grad_ckpt and hasattr(net.article_encoder, "backbone"):
        bb = net.article_encoder.backbone
        if hasattr(bb, "gradient_checkpointing_enable"):
            bb.gradient_checkpointing_enable()

    total_p = int(sum(p.numel() for p in net.parameters()))
    train_p = int(sum(p.numel() for p in net.parameters() if p.requires_grad))

    net.to(dev)
    net.train()
    torch.cuda.synchronize(dev)
    static_mb = _mb(torch.cuda.memory_allocated(dev))
    torch.cuda.reset_peak_memory_stats(dev)

    vocab_sz = int(getattr(net.article_encoder.backbone.config, "vocab_size", 32000))
    input_ids = torch.randint(1, min(vocab_sz, 16000), (bsz, max_art, seq_len), device=dev, dtype=torch.long)
    attn_mask = torch.ones((bsz, max_art, seq_len), device=dev, dtype=torch.bool)
    art_mask = torch.ones((bsz, max_art), device=dev, dtype=torch.bool)
    rel_w = torch.rand((bsz, max_art), device=dev, dtype=torch.float32)
    n1_miss = torch.zeros((bsz, max_art), device=dev, dtype=torch.float32)
    t_deltas = torch.linspace(0.0, 1.0, steps=max_art, device=dev, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
    targets = torch.randint(0, 2, (bsz, 2), device=dev, dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-5, weight_decay=0.01)

    ckpt_str = " + grad_ckpt" if grad_ckpt else ""
    prec_label = ("fp32 weights + bf16 AMP" if use_bf16 else "fp32") + ckpt_str
    logits: torch.Tensor | None = None
    loss: torch.Tensor | None = None
    try:
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = net.encode_logits(input_ids, attn_mask, art_mask, rel_w, n1_miss, t_deltas)
        loss = F.binary_cross_entropy_with_logits(logits.float(), targets)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize(dev)
        step_ms = (time.perf_counter() - t0) * 1000.0
        peak_alloc = _mb(torch.cuda.max_memory_allocated(dev))
        peak_res = _mb(torch.cuda.max_memory_reserved(dev))
        loss_val = float(loss.detach().cpu().item())
        status = "PASS" if math.isfinite(loss_val) else "FAIL"
        notes = f"Worst-case {max_art}/{max_art} dense articles ({bsz * max_art} articles x {seq_len} tokens){ckpt_str}{tok_note}"
    except torch.cuda.OutOfMemoryError:
        step_ms = float("nan")
        peak_alloc = _mb(torch.cuda.max_memory_allocated(dev))
        peak_res = _mb(torch.cuda.max_memory_reserved(dev))
        loss_val = float("nan")
        status = "OOM"
        notes = f"OOM at worst-case {bsz * max_art} dense articles x {seq_len} tokens in {prec_label}{tok_note}"
    finally:
        del opt, logits, loss, input_ids, attn_mask, art_mask, rel_w, n1_miss, t_deltas, targets, net, model_obj
        _cleanup_cuda()

    tag_suffix = "" if backbone_override is None else " [ModernBERT alt]"
    if grad_ckpt:
        tag_suffix += " [grad_ckpt]"
    lic = "Apache-2.0" if "ModernBERT" in backbone_name else "MIT"
    return VramProbeResult(
        model_id=f"N2 (bs={bsz}){tag_suffix}",
        stage="Stage 2",
        architecture=f"Hierarchical Transformer ({backbone_name})",
        license_note=lic,
        precision=prec_label,
        batch_shape=f"B={bsz}, M={max_art}, L={seq_len}",
        total_params=total_p,
        trainable_params=train_p,
        static_alloc_mb=static_mb,
        peak_alloc_mb=peak_alloc,
        peak_reserved_mb=peak_res,
        step_ms=step_ms,
        loss_value=loss_val,
        status=status,
        notes=notes,
    )


def _probe_n3_n6(dev: torch.device, *, bsz_override: int | None = None) -> list[VramProbeResult]:
    from src.models.n3_n6.model import _masked_mse_loss, build_shared_n3_n6_models, load_n3_n6_config

    _cleanup_cuda()
    cfg = load_n3_n6_config(tiny=False)
    cfg_bsz = int(cfg["training"]["batch_size"])  # 4
    seq_len = int(cfg["inputs"]["max_context_tokens"])  # 1024
    batch_sizes = [bsz_override] if bsz_override is not None else [2, cfg_bsz]

    models = build_shared_n3_n6_models(cfg, device_map={"": 0})
    m_n6 = models["N6"]  # 13 coin outputs (largest output head of N3..N6)
    for m in models.values():
        m.head.to(dev)

    base_p = m_n6.count_base_parameters()
    all_adapters_p = sum(m.count_adapter_parameters() + m.count_head_parameters() for m in models.values())
    total_p = base_p + all_adapters_p
    train_p = m_n6.count_trainable_parameters()

    m_n6.backbone.activate_adapter("N6")
    m_n6.backbone.train()
    m_n6.head.train()
    torch.cuda.synchronize(dev)
    static_mb = _mb(torch.cuda.memory_allocated(dev))

    n_macro = len(m_n6.macro_fields)
    n_out = len(m_n6.asset_ids)
    out_results: list[VramProbeResult] = []

    for bsz in batch_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        batch = {
            "input_ids": torch.randint(10, 10000, (bsz, seq_len), device=dev, dtype=torch.long),
            "attention_mask": torch.ones((bsz, seq_len), device=dev, dtype=torch.bool),
            "article_token_mask": torch.ones((bsz, seq_len), device=dev, dtype=torch.float32),
            "token_weights": torch.rand((bsz, seq_len), device=dev, dtype=torch.float32),
            "token_n1_missing": torch.zeros((bsz, seq_len), device=dev, dtype=torch.float32),
            "macro_vec": torch.randn((bsz, n_macro), device=dev, dtype=torch.float32),
            "macro_missing": torch.zeros((bsz, n_macro), device=dev, dtype=torch.float32),
            "n2_missing": torch.zeros((bsz,), device=dev, dtype=torch.float32),
            "market_skipped": torch.zeros((bsz,), device=dev, dtype=torch.float32),
            "all_articles_missing": torch.zeros((bsz,), device=dev, dtype=torch.float32),
        }
        y_t = torch.randn((bsz, n_out), device=dev, dtype=torch.float32) * 0.02
        m_t = torch.ones((bsz, n_out), device=dev, dtype=torch.float32)

        trainable_params = list(m_n6.backbone.get_adapter_parameters("N6")) + list(m_n6.head.parameters())
        opt = torch.optim.AdamW(trainable_params, lr=2e-4, weight_decay=0.01)

        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            preds = m_n6._forward_batch(batch)
        loss = _masked_mse_loss(preds.float(), y_t, m_t)
        loss.backward()
        has_lora_grad = any(
            p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum().item()) > 0.0
            for p in m_n6.backbone.get_adapter_parameters("N6")
        )
        nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        torch.cuda.synchronize(dev)
        step_ms = (time.perf_counter() - t0) * 1000.0

        peak_alloc = _mb(torch.cuda.max_memory_allocated(dev))
        peak_res = _mb(torch.cuda.max_memory_reserved(dev))
        loss_val = float(loss.detach().cpu().item())
        ok = math.isfinite(loss_val) and has_lora_grad
        spill_note = (
            "; strictly within 11.94 GB physical VRAM (0 WDDM spillover)"
            if peak_res <= 12226.0
            else "; >11.94 GB reserved triggers Windows WDDM shared-RAM paging (use bs=2 + grad_accum=2)"
        )
        out_results.append(
            VramProbeResult(
                model_id=f"N3–N6 (shared, bs={bsz})",
                stage="Stage 2",
                architecture=f"4-bit NF4 {cfg['architecture']['hf_backbone']} + 4 LoRA (r={cfg['architecture']['lora_rank']})",
                license_note="Apache-2.0",
                precision="4-bit NF4 double-quant + bf16 compute",
                batch_shape=f"B={bsz}, L={seq_len} (all 4 adapters resident)",
                total_params=total_p,
                trainable_params=train_p,
                static_alloc_mb=static_mb,
                peak_alloc_mb=peak_alloc,
                peak_reserved_mb=peak_res,
                step_ms=step_ms,
                loss_value=loss_val,
                status="PASS" if ok else "FAIL",
                notes=f"Peak {peak_alloc / 1024.0:.2f} GB alloc / {peak_res / 1024.0:.2f} GB reserved; LoRA grads verified{spill_note}",
            )
        )
        del opt, preds, loss, batch, y_t, m_t, trainable_params

    del m_n6, models
    _cleanup_cuda()
    return out_results


def _probe_f2(dev: torch.device) -> VramProbeResult:
    from src.models.f2.env import load_f2_config
    from src.models.f2.model import F2InvestmentAmountModel

    _cleanup_cuda()
    cfg = load_f2_config()
    bsz = int(cfg["sac"]["batch_size"])  # 128

    model = F2InvestmentAmountModel(cfg)
    agent = model._build_agent(model.obs_dim, model.act_dim, str(dev))
    model.agent = agent
    agent.train()
    total_p = model.count_parameters()
    train_p = int(
        sum(p.numel() for p in agent.actor.parameters() if p.requires_grad)
        + sum(p.numel() for p in agent.critic.parameters() if p.requires_grad)
    )

    torch.cuda.synchronize(dev)
    static_mb = _mb(torch.cuda.memory_allocated(dev))
    torch.cuda.reset_peak_memory_stats(dev)

    batch = {
        "obs": torch.randn((bsz, model.obs_dim), device=dev, dtype=torch.float32),
        "actions": torch.tanh(torch.randn((bsz, model.act_dim), device=dev, dtype=torch.float32)),
        "rewards": torch.randn((bsz, 1), device=dev, dtype=torch.float32),
        "next_obs": torch.randn((bsz, model.obs_dim), device=dev, dtype=torch.float32),
        "dones": torch.zeros((bsz, 1), device=dev, dtype=torch.float32),
    }

    t0 = time.perf_counter()
    stats = agent.update(batch)
    torch.cuda.synchronize(dev)
    step_ms = (time.perf_counter() - t0) * 1000.0

    peak_alloc = _mb(torch.cuda.max_memory_allocated(dev))
    peak_res = _mb(torch.cuda.max_memory_reserved(dev))
    loss_val = float(stats["critic_loss"])
    ok = math.isfinite(loss_val) and math.isfinite(float(stats["actor_loss"]))

    del batch, agent, model
    _cleanup_cuda()
    return VramProbeResult(
        model_id="F2",
        stage="Stage 4",
        architecture="Pure-PyTorch SAC (Actor + Twin Q-Critics + Targets [256, 256])",
        license_note="BSD-3-Clause (in-house PyTorch)",
        precision="fp32",
        batch_shape=f"B={bsz}, obs={compute_f2_shape_str(cfg)}",
        total_params=total_p,
        trainable_params=train_p,
        static_alloc_mb=static_mb,
        peak_alloc_mb=peak_alloc,
        peak_reserved_mb=peak_res,
        step_ms=step_ms,
        loss_value=loss_val,
        status="PASS" if ok else "FAIL",
        notes="Full critic + actor + auto-alpha + Polyak target step",
    )


def compute_f2_shape_str(cfg: dict[str, Any]) -> str:
    from src.models.f2.env import compute_obs_dim

    mp = int(cfg.get("max_picks", 10))
    return f"{compute_obs_dim(mp)}, act={mp}"


def _probe_o1(dev: torch.device) -> VramProbeResult:
    from src.models.o1.dataset import O1_SCORE_SLOTS, load_o1_config
    from src.models.o1.model import O1Model

    _cleanup_cuda()
    cfg = load_o1_config(tiny=False)
    bsz = int(cfg["training"]["batch_size"])  # 16
    seq_len = int(cfg["architecture"]["max_seq_len"])  # 512
    feat_dim = int(cfg["candles"]["feat_dim"])  # 6
    n_slots = len(O1_SCORE_SLOTS)

    model = O1Model(cfg, tiny=False)
    total_p = int(sum(p.numel() for p in model.network.parameters()))
    train_p = model.n_parameters

    model.network.to(dev)
    model.network.train()
    torch.cuda.synchronize(dev)
    static_mb = _mb(torch.cuda.memory_allocated(dev))
    torch.cuda.reset_peak_memory_stats(dev)

    x = torch.randn((bsz, seq_len, feat_dim), device=dev, dtype=torch.float32)
    vm = torch.ones((bsz, seq_len), device=dev, dtype=torch.float32)
    sv = torch.randn((bsz, n_slots), device=dev, dtype=torch.float32)
    sf = torch.zeros((bsz, n_slots), device=dev, dtype=torch.float32)
    y = torch.randint(0, 3, (bsz,), device=dev, dtype=torch.long)
    opt = torch.optim.AdamW(model.network.parameters(), lr=3e-4, weight_decay=1e-2)

    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    logits, commit_loss, recon_loss = model.network(
        ohlcv=x,
        valid_mask=vm,
        score_values=sv,
        score_flags=sf,
    )
    loss = F.cross_entropy(logits, y) + 0.05 * commit_loss + 0.05 * recon_loss
    loss.backward()
    nn.utils.clip_grad_norm_(model.network.parameters(), 1.0)
    opt.step()
    torch.cuda.synchronize(dev)
    step_ms = (time.perf_counter() - t0) * 1000.0

    peak_alloc = _mb(torch.cuda.max_memory_allocated(dev))
    peak_res = _mb(torch.cuda.max_memory_reserved(dev))
    loss_val = float(loss.detach().cpu().item())
    ok = math.isfinite(loss_val)

    del opt, logits, commit_loss, recon_loss, loss, x, vm, sv, sf, y, model
    _cleanup_cuda()
    return VramProbeResult(
        model_id="O1",
        stage="Stage 5",
        architecture="Kronos-small BSQ K-line Causal Transformer (8L, 512d, RoPE+SwiGLU)",
        license_note="MIT concept / clean-room BSD-3 PyTorch",
        precision="fp32",
        batch_shape=f"B={bsz}, T={seq_len}, F={feat_dim}, slots={n_slots}",
        total_params=total_p,
        trainable_params=train_p,
        static_alloc_mb=static_mb,
        peak_alloc_mb=peak_alloc,
        peak_reserved_mb=peak_res,
        step_ms=step_ms,
        loss_value=loss_val,
        status="PASS" if ok else "FAIL",
        notes="~24.7M parameter full Kronos-small scale",
    )


def _probe_o3(dev: torch.device) -> VramProbeResult:
    from src.models.o3.dataset import load_o3_config
    from src.models.o3.model import O3DiffusionModel

    _cleanup_cuda()
    cfg = load_o3_config(tiny=False)
    bsz = int(cfg["training"]["batch_size"])  # 32
    h_steps = int(cfg["horizons"]["max_horizon_steps"])  # 168
    inp = cfg["inputs"]

    model = O3DiffusionModel(cfg, tiny=False)
    total_p = model.count_parameters(trainable_only=False)
    train_p = model.count_parameters(trainable_only=True)

    model.denoiser.to(dev)
    model.denoiser.train()
    torch.cuda.synchronize(dev)
    static_mb = _mb(torch.cuda.memory_allocated(dev))
    torch.cuda.reset_peak_memory_stats(dev)

    x0 = torch.randn((bsz, int(inp["n_traj_channels"]), h_steps), device=dev, dtype=torch.float32) * 0.05
    lm = torch.ones_like(x0)
    sf = torch.randn((bsz, int(inp["n_struct_channels"]), h_steps), device=dev, dtype=torch.float32)
    vs = torch.ones((bsz, h_steps), device=dev, dtype=torch.float32)
    t = torch.randint(0, model.num_timesteps, (bsz,), device=dev, dtype=torch.long)
    eps = torch.randn_like(x0) * lm
    x_t = model._q_sample(x0, t, eps, lm)

    cond_kwargs = {
        "upstream_values": torch.randn((bsz, int(inp["upstream_value_dim"])), device=dev),
        "upstream_flags": torch.zeros((bsz, int(inp["upstream_value_dim"])), device=dev),
        "daily": torch.randn((bsz, int(inp["daily_candle_len"]), int(inp["daily_feat_dim"])), device=dev),
        "intraday": torch.randn((bsz, int(inp["intraday_candle_len"]), int(inp["intraday_feat_dim"])), device=dev),
        "ob_features": torch.randn((bsz, int(inp["ob_feat_dim"])), device=dev),
        "candles_missing": torch.zeros((bsz,), device=dev),
        "is_crypto": torch.ones((bsz,), device=dev),
        "causal_daily_vol": torch.full((bsz,), 0.02, device=dev),
    }
    opt = torch.optim.AdamW(model.denoiser.parameters(), lr=3e-4, weight_decay=1e-4)

    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    cond_emb = model.denoiser.encode_condition(cond_kwargs)
    eps_hat = model.denoiser(x_t, t, sf, vs, lm, cond_emb)
    loss = model._weighted_denoising_mse(eps_hat, eps, lm, 1.5)
    loss.backward()
    nn.utils.clip_grad_norm_(model.denoiser.parameters(), 1.0)
    opt.step()
    torch.cuda.synchronize(dev)
    step_ms = (time.perf_counter() - t0) * 1000.0

    peak_alloc = _mb(torch.cuda.max_memory_allocated(dev))
    peak_res = _mb(torch.cuda.max_memory_reserved(dev))
    loss_val = float(loss.detach().cpu().item())
    ok = math.isfinite(loss_val)

    del opt, cond_emb, eps_hat, loss, cond_kwargs, x0, lm, sf, vs, t, eps, x_t, model
    _cleanup_cuda()
    return VramProbeResult(
        model_id="O3",
        stage="Stage 5",
        architecture="CoFinDiff Conditional WaveNet Denoiser (10 FiLM dilated blocks)",
        license_note="MIT-style clean-room BSD-3 PyTorch",
        precision="fp32",
        batch_shape=f"B={bsz}, C=2, H={h_steps}",
        total_params=total_p,
        trainable_params=train_p,
        static_alloc_mb=static_mb,
        peak_alloc_mb=peak_alloc,
        peak_reserved_mb=peak_res,
        step_ms=step_ms,
        loss_value=loss_val,
        status="PASS" if ok else "FAIL",
        notes="Max 168-step crypto/130-step equity diffusion step",
    )


def run_vram_gate_cuda0(
    *,
    report_path: Path | str = DEFAULT_VRAM_REPORT_PATH,
    gate_path: Path | None = None,
) -> list[VramProbeResult]:
    """Execute Part A 1-minibatch forward+backward VRAM gate for all RTX 5070 models."""
    gate = require_data_gate(gate_path=gate_path)
    enforce_cpu_when_locked("cuda:0", gate_path=gate_path)
    dev, gpu_name, total_vram_mb = _assert_cuda0_pinned()

    print(f"[Part A] Running CUDA-0 VRAM Gate on {gpu_name} ({total_vram_mb:.0f} MB)...")
    qwen_candidates = _check_hf_qwen_candidates()

    results: list[VramProbeResult] = []
    results.append(_probe_n1(dev))
    print(f"  N1: {results[-1].status} | peak_alloc={results[-1].peak_alloc_mb:.1f} MB | peak_res={results[-1].peak_reserved_mb:.1f} MB")

    # Test N2 uncheckpointed (documents why 256 simultaneous articles OOMs) + gradient_checkpointing=True (bs=4, bs=8, ModernBERT alt)
    res_n2_unckpt = _probe_n2_single(dev, bsz=4, use_bf16=True, grad_ckpt=False)
    results.append(res_n2_unckpt)
    print(f"  N2 (bs=4, no grad_ckpt): {res_n2_unckpt.status} | peak_alloc={res_n2_unckpt.peak_alloc_mb:.1f} MB")

    res_n2_b4 = _probe_n2_single(dev, bsz=4, use_bf16=True, grad_ckpt=True)
    results.append(res_n2_b4)
    print(f"  N2 (bs=4, grad_ckpt): {res_n2_b4.status} | peak_alloc={res_n2_b4.peak_alloc_mb:.1f} MB")

    res_n2_b8 = _probe_n2_single(dev, bsz=8, use_bf16=True, grad_ckpt=True)
    results.append(res_n2_b8)
    print(f"  N2 (bs=8, grad_ckpt): {res_n2_b8.status} | peak_alloc={res_n2_b8.peak_alloc_mb:.1f} MB")

    res_n2_alt = _probe_n2_single(
        dev,
        bsz=4,
        use_bf16=True,
        grad_ckpt=True,
        backbone_override="answerdotai/ModernBERT-base",
    )
    results.append(res_n2_alt)
    print(f"  N2 ModernBERT alt (bs=4, grad_ckpt): {res_n2_alt.status} | peak_alloc={res_n2_alt.peak_alloc_mb:.1f} MB")

    for r_llm in _probe_n3_n6(dev):
        results.append(r_llm)
        print(f"  {r_llm.model_id}: {r_llm.status} | peak_alloc={r_llm.peak_alloc_mb:.1f} MB ({r_llm.peak_alloc_mb/1024.0:.2f} GB) | step={r_llm.step_ms:.0f} ms")

    results.append(_probe_f2(dev))
    print(f"  F2: {results[-1].status} | peak_alloc={results[-1].peak_alloc_mb:.1f} MB")

    results.append(_probe_o1(dev))
    print(f"  O1: {results[-1].status} | peak_alloc={results[-1].peak_alloc_mb:.1f} MB")

    results.append(_probe_o3(dev))
    print(f"  O3: {results[-1].status} | peak_alloc={results[-1].peak_alloc_mb:.1f} MB")

    _cleanup_cuda()
    post_cleanup_mb = _mb(torch.cuda.memory_allocated(dev))
    max_peak_res_mb = max(r.peak_reserved_mb for r in results if r.status == "PASS")
    required_models_passed = (
        any(r.model_id == "N1" and r.status == "PASS" for r in results)
        and any(r.model_id.startswith("N2") and r.status == "PASS" for r in results)
        and any(r.model_id.startswith("N3") and r.status == "PASS" for r in results)
        and any(r.model_id == "F2" and r.status == "PASS" for r in results)
        and any(r.model_id == "O1" and r.status == "PASS" for r in results)
        and any(r.model_id == "O3" and r.status == "PASS" for r in results)
    )
    overall_verdict = "PASS" if required_models_passed else "FAIL"

    lines = [
        "# Wave 3 CUDA-0 (`RTX 5070 12GB`) VRAM Memory Gate Report",
        "",
        "## Hardware & Environment",
        f"- **Overall Gate Verdict:** **{overall_verdict}**",
        f"- **Data Gate Signature:** `{gate['signed_by']}` (`{gate['signed_date']}`, mode=`{gate.get('approved_mode', 'free_data')}`)",
        "- **GPU Pinning:** `CUDA_VISIBLE_DEVICES=0` (`torch.cuda.device_count() == 1`)",
        f"- **Visible Device 0:** `{gpu_name}` (`{total_vram_mb:.1f} MB` / `{total_vram_mb / 1024.0:.2f} GB` total VRAM)",
        f"- **PyTorch / CUDA:** `{torch.__version__}`",
        f"- **HuggingFace Cache (`HF_HOME`):** `{os.environ.get('HF_HOME', 'default ~/.cache/huggingface')}`",
        f"- **Max Passing Peak Reserved VRAM:** `{max_peak_res_mb:.1f} MB` (`{max_peak_res_mb / 1024.0:.2f} GB` / `{total_vram_mb / 1024.0:.2f} GB`)",
        f"- **Post-Gate Allocated VRAM After Cleanup:** `{post_cleanup_mb:.2f} MB`",
        "",
        "## 1-Minibatch Forward + Backward + Optimizer Step Summary",
        "",
        "| Model | Stage | Architecture | Precision | Shape Tested | Total Params | Trainable Params | Static MB | Peak Alloc MB (GB) | Peak Reserved MB (GB) | Step Time (ms) | Status |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in results:
        pa_gb = r.peak_alloc_mb / 1024.0
        pr_gb = r.peak_reserved_mb / 1024.0
        step_str = f"{r.step_ms:.1f}" if math.isfinite(r.step_ms) else "N/A"
        lines.append(
            f"| `{r.model_id}` | {r.stage} | {r.architecture} | {r.precision} | `{r.batch_shape}` | "
            f"{r.total_params:,} | {r.trainable_params:,} | {r.static_alloc_mb:.1f} | "
            f"{r.peak_alloc_mb:.1f} ({pa_gb:.2f} GB) | {r.peak_reserved_mb:.1f} ({pr_gb:.2f} GB) | "
            f"{step_str} | **{r.status}** |"
        )

    lines.extend(
        [
            "",
            "## N3–N6 Shared 4-Bit NF4 Backbone Availability Check (`Qwen3-8B` vs `Qwen2.5-7B-Instruct`)",
            "",
            "| HuggingFace Repo | Reachable | Gated | License | BF16 Safetensors (GB) | Est. 4-Bit NF4 Static (GB) |",
            "| --- | --- | --- | --- | ---: | ---: |",
        ]
    )
    for qc in qwen_candidates:
        if qc.get("available"):
            lines.append(
                f"| `{qc['repo_id']}` | Yes | `{qc['gated']}` | `{qc['license']}` | "
                f"{qc['bf16_safetensors_gb']:.2f} | ~{qc['est_nf4_vram_gb']:.2f} |"
            )
        else:
            lines.append(f"| `{qc['repo_id']}` | No | N/A | N/A | N/A | `{qc.get('error', '')}` |")

    lines.extend(
        [
            "",
            "## Per-Model Notes & Licenses",
        ]
    )
    for r in results:
        lines.append(
            f"- **`{r.model_id}` ({r.stage}, License: {r.license_note}):** {r.notes} "
            f"(loss=`{r.loss_value:.6f}`)" if math.isfinite(r.loss_value) else
            f"- **`{r.model_id}` ({r.stage}, License: {r.license_note}):** {r.notes}"
        )

    out_p = Path(report_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Part A] Saved CUDA-0 VRAM Gate report to {out_p}")
    return results


# ---------------------------------------------------------------------------
# Part B: Stage 1 Expanding Walk-Forward Training & OOF Scoring for Model N1
# ---------------------------------------------------------------------------


def _load_presealed_articles_and_labels(
    articles_path: Path,
    labels_path: Path,
    label_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load strictly pre-sealed (< 2026-06-28T00:00:00Z) articles and relevance labels via DuckDB."""
    con = duckdb.connect()
    try:
        art_sql = """
            SELECT article_id, published_time, known_time, symbols, headline, body, source
            FROM read_parquet(?)
            WHERE known_time < TIMESTAMPTZ '2026-06-28T00:00:00Z'
            ORDER BY known_time ASC, article_id ASC
        """
        articles_df = con.execute(art_sql, [str(articles_path)]).df()

        lbl_sql = """
            SELECT asset_id, run_time, label_name, value, label_end_time
            FROM read_parquet(?)
            WHERE label_name = ?
              AND label_end_time < TIMESTAMPTZ '2026-06-28T00:00:00Z'
              AND run_time < TIMESTAMPTZ '2026-06-28T00:00:00Z'
            ORDER BY run_time ASC, asset_id ASC
        """
        rel_labels = con.execute(lbl_sql, [str(labels_path), label_name]).df()
    finally:
        con.close()

    articles_df = coerce_utc_timestamps(articles_df, ("published_time", "known_time"))
    rel_labels = coerce_utc_timestamps(rel_labels, ("run_time", "label_end_time"))

    if (articles_df["known_time"] >= SEALED_START).any():
        raise SealedPeriodError("Sealed articles (>= 2026-06-28T00:00:00Z) leaked into articles_df!")
    if (rel_labels["run_time"] >= SEALED_START).any() or (rel_labels["label_end_time"] >= SEALED_START).any():
        raise SealedPeriodError("Sealed labels (>= 2026-06-28T00:00:00Z) leaked into rel_labels!")

    return articles_df, rel_labels


def _fast_format_articles(
    articles_df: pd.DataFrame,
    *,
    include_date: bool,
    include_symbols: bool,
) -> tuple[list[str], list[str], np.ndarray]:
    """Columnar equivalent of articles_df_to_records avoiding 196k DataFrame.iloc calls."""
    n = len(articles_df)
    if n == 0:
        return [], [], np.zeros((0,), dtype=np.int8)

    aids_raw = articles_df["article_id"].tolist()
    hls = articles_df["headline"].tolist() if "headline" in articles_df.columns else [None] * n
    bds = articles_df["body"].tolist() if "body" in articles_df.columns else [None] * n
    pubs = articles_df["published_time"].tolist() if "published_time" in articles_df.columns else [None] * n
    syms = articles_df["symbols"].tolist() if "symbols" in articles_df.columns else [None] * n
    has_mf = "missing_flag" in articles_df.columns
    mfs_raw = articles_df["missing_flag"].tolist() if has_mf else [0] * n

    article_ids: list[str] = []
    texts: list[str] = []
    missing_flags = np.zeros((n,), dtype=np.int8)

    for i in range(n):
        raw_id = aids_raw[i]
        aid = str(raw_id).strip() if (raw_id is not None and not pd.isna(raw_id)) else ""
        if not aid:
            aid = f"__missing_id_{i}"
        txt, is_empty = normalize_article_text(
            hls[i],
            bds[i],
            published_time=pubs[i],
            symbols=syms[i],
            include_date=include_date,
            include_symbols=include_symbols,
        )
        raw_mf = 0
        if has_mf:
            mv = mfs_raw[i]
            try:
                if pd.notna(mv) and int(mv) != 0:
                    raw_mf = 1
            except (TypeError, ValueError):
                raw_mf = 1
        article_ids.append(aid)
        texts.append(txt)
        missing_flags[i] = 1 if (is_empty or raw_mf == 1) else 0

    return article_ids, texts, missing_flags


def _tokenize_in_chunks(
    model: N1NewsFilterModel,
    texts: list[str],
    *,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize texts on CPU in chunks to keep memory predictable."""
    ids_parts: list[torch.Tensor] = []
    mask_parts: list[torch.Tensor] = []
    for start in range(0, len(texts), chunk_size):
        b_ids, b_mask = model._tokenize(texts[start : start + chunk_size])
        ids_parts.append(b_ids)
        mask_parts.append(b_mask)
    return torch.cat(ids_parts, dim=0), torch.cat(mask_parts, dim=0)


def _eval_batched_bce_mse(
    model: N1NewsFilterModel,
    input_ids_cpu: torch.Tensor,
    attn_mask_cpu: torch.Tensor,
    y_cpu: torch.Tensor,
    *,
    dev: torch.device,
    batch_size: int = 128,
) -> tuple[float, float]:
    """Evaluate exact mean BCE loss and MSE in minibatches (preventing unbatched full-dataset OOM)."""
    model.net.eval()
    n = int(y_cpu.shape[0])
    total_bce = 0.0
    total_mse = 0.0
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b_ids = input_ids_cpu[start:end].to(dev, non_blocking=True)
            b_mask = attn_mask_cpu[start:end].to(dev, non_blocking=True)
            b_y = y_cpu[start:end].to(dev, non_blocking=True)
            logits = model.net.encode_logits(b_ids, b_mask).float()
            probs = torch.sigmoid(logits)
            bs = float(end - start)
            total_bce += float(F.binary_cross_entropy_with_logits(logits, b_y).item()) * bs
            total_mse += float(F.mse_loss(probs, b_y).item()) * bs
    return total_bce / max(n, 1), total_mse / max(n, 1)


def _fit_n1_batched_gpu(
    model: N1NewsFilterModel,
    texts: list[str],
    targets_np: np.ndarray,
    *,
    trained_through: pd.Timestamp,
    dev: torch.device,
) -> dict[str, float]:
    """Fit N1NewsFilterModel on cuda:0 with strictly batched train/eval passes."""
    t_cfg = model.config.get("training", {})
    loss_type = str(t_cfg.get("loss", "bce")).lower()
    lr = float(t_cfg.get("lr", 2e-5))
    weight_decay = float(t_cfg.get("weight_decay", 0.01))
    batch_size = max(1, int(t_cfg.get("batch_size", 16)))
    max_epochs = int(t_cfg.get("max_epochs", 5))
    grad_clip = float(t_cfg.get("grad_clip_norm", 1.0))
    seed = int(t_cfg.get("seed", 42))

    y_clean = np.clip(np.nan_to_num(np.asarray(targets_np, dtype=np.float32).reshape(-1), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    if len(texts) == 0 or len(y_clean) != len(texts):
        raise ValueError(f"Invalid N1 training inputs: len(texts)={len(texts)}, len(targets)={len(y_clean)}.")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    input_ids_cpu, attn_mask_cpu = _tokenize_in_chunks(model, texts, chunk_size=512)
    y_cpu = torch.from_numpy(y_clean)
    n_samples = int(y_cpu.shape[0])

    model.net.to(dev)
    initial_loss, initial_mse = _eval_batched_bce_mse(
        model, input_ids_cpu, attn_mask_cpu, y_cpu, dev=dev, batch_size=128
    )

    def _compute_loss(logits_f32: torch.Tensor, target_f32: torch.Tensor) -> torch.Tensor:
        if loss_type == "bce":
            return F.binary_cross_entropy_with_logits(logits_f32, target_f32)
        probs = torch.sigmoid(logits_f32)
        if loss_type == "mse":
            return F.mse_loss(probs, target_f32)
        if loss_type == "huber":
            return F.huber_loss(probs, target_f32, delta=0.25)
        raise ValueError(f"Unsupported N1 loss '{loss_type}'.")

    optimizer = torch.optim.AdamW(model.net.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    final_batch_loss = initial_loss

    model.net.train()
    for _ in range(max_epochs):
        perm = torch.randperm(n_samples, generator=gen)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            b_ids = input_ids_cpu[idx].to(dev, non_blocking=True)
            b_mask = attn_mask_cpu[idx].to(dev, non_blocking=True)
            b_y = y_cpu[idx].to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model.net.encode_logits(b_ids, b_mask)
            loss = _compute_loss(logits.float(), b_y)
            loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.net.parameters(), max_norm=grad_clip)
            optimizer.step()
            final_batch_loss = float(loss.detach().cpu().item())

    final_loss, final_mse = _eval_batched_bce_mse(
        model, input_ids_cpu, attn_mask_cpu, y_cpu, dev=dev, batch_size=128
    )
    y_var = float(np.var(y_clean, dtype=np.float64))
    r2 = 1.0 - (final_mse / y_var) if y_var > 1e-12 else 0.0
    loss_red = (initial_loss - final_loss) / max(initial_loss, 1e-12)
    mse_red = (initial_mse - final_mse) / max(initial_mse, 1e-12)

    model.trained_through = _to_utc_ts(trained_through)
    model.net.eval()
    return {
        "initial_loss": float(initial_loss),
        "final_loss": float(final_loss),
        "final_batch_loss": float(final_batch_loss),
        "initial_mse": float(initial_mse),
        "final_mse": float(final_mse),
        "loss_reduction_frac": float(loss_red),
        "mse_reduction_frac": float(mse_red),
        "r2": float(r2),
        "epochs": float(max_epochs),
        "n_samples": float(n_samples),
        "n_params": float(model.count_parameters()),
    }


def _score_articles_batched_gpu(
    model: N1NewsFilterModel,
    texts: list[str],
    *,
    dev: torch.device,
    infer_batch_size: int = 256,
) -> np.ndarray:
    """Score arbitrary article lists on cuda:0 in fast batches under torch.no_grad()."""
    n = len(texts)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    model.net.to(dev)
    model.net.eval()
    out = np.empty((n,), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, n, infer_batch_size):
            end = min(start + infer_batch_size, n)
            b_ids, b_mask = model._tokenize(texts[start:end])
            b_ids = b_ids.to(dev, non_blocking=True)
            b_mask = b_mask.to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model.net.encode_logits(b_ids, b_mask)
            probs = torch.sigmoid(logits.float()).detach().cpu().to(torch.float64).numpy().reshape(-1)
            out[start:end] = probs
    if not np.isfinite(out).all():
        raise RuntimeError("N1 batched GPU scorer produced non-finite relevance score(s).")
    return np.clip(out, 0.0, 1.0)


def _build_n1_folds(rel_labels: pd.DataFrame, purge_gap: int) -> tuple[ExpandingWalkForwardSplitter, list[WalkForwardFold], pd.Timestamp]:
    """Build expanding yearly walk-forward folds wf_2019..wf_2026 strictly < SEALED_START."""
    splitter = ExpandingWalkForwardSplitter(
        purge_gap_trading_days=purge_gap,
        model_id="N1",
        sealed_start=SEALED_START,
    )
    # Anchor full dataset horizon at 2026-12-28T00:00:00Z (without reading any sealed Parquet rows)
    # so resolve_usable_end resolves to 10 XNYS sessions before 2026-06-28T00:00:00Z (wf_2019..wf_2026).
    anchored_rts = pd.concat(
        [rel_labels["run_time"], pd.Series([DATASET_HORIZON_ANCHOR])],
        ignore_index=True,
    )
    folds = splitter.split_yearly(anchored_rts, min_train_years=3, allow_sealed=False)
    usable_end = splitter.resolve_usable_end(DATASET_HORIZON_ANCHOR)
    if usable_end >= SEALED_START:
        raise SealedPeriodError(f"Resolved usable_end ({usable_end}) must be < SEALED_START ({SEALED_START}).")
    for f in folds:
        if f.train_end >= SEALED_START or f.val_start >= SEALED_START or f.val_end >= SEALED_START:
            raise SealedPeriodError(f"Fold {f.fold_id} leaked into sealed test period: {f}")
        if f.val_end > usable_end:
            raise SealedPeriodError(f"Fold {f.fold_id} val_end ({f.val_end}) > usable_end ({usable_end}).")
        gap = count_xnys_sessions_between(f.train_end, f.val_start)
        if gap < purge_gap:
            raise RuntimeError(f"Fold {f.fold_id} purge gap={gap} < {purge_gap} XNYS sessions.")
    return splitter, folds, usable_end


def run_stage1_n1(
    *,
    config_path: Path | str = DEFAULT_N1_CONFIG_PATH,
    articles_path: Path | str = DATA_CLEAN_DIR / "articles.parquet",
    labels_path: Path | str = DATA_LABELS_DIR / "labels.parquet",
    oof_out_path: Path | str = DEFAULT_N1_OOF_PATH,
    folds_out_dir: Path | str = DEFAULT_N1_FOLDS_DIR,
    live_out_dir: Path | str = DEFAULT_N1_LIVE_DIR,
    report_md_path: Path | str = DEFAULT_STAGE1_MD_PATH,
    report_json_path: Path | str = DEFAULT_STAGE1_JSON_PATH,
    infer_batch_size: int = 256,
    gate_path: Path | None = None,
) -> dict[str, Any]:
    """Execute Part B: Stage 1 expanding walk-forward training, OOF scoring, baseline eval, and live fit."""
    gate = require_data_gate(gate_path=gate_path)
    enforce_cpu_when_locked("cuda:0", gate_path=gate_path)
    dev, gpu_name, total_vram_mb = _assert_cuda0_pinned()
    _cleanup_cuda()

    t_start_all = time.perf_counter()
    cfg = load_n1_config(config_path, tiny=False)
    label_name = str(cfg.get("label_name", "article_relevance"))
    purge_gap = int(cfg.get("purge_gap_trading_days", 10))
    inp_cfg = cfg.get("inputs", {})
    include_date = bool(inp_cfg.get("include_date", True))
    include_symbols = bool(inp_cfg.get("include_symbols", True))

    print("[Part B] Loading pre-sealed articles & article_relevance labels via DuckDB...")
    articles_df, rel_labels = _load_presealed_articles_and_labels(
        Path(articles_path), Path(labels_path), label_name
    )
    print(f"  Loaded {len(articles_df):,} pre-sealed articles and {len(rel_labels):,} pre-sealed relevance labels.")

    # Format all pre-sealed articles once (strictly per-row text formatting, zero cross-row statistics)
    # and verify bit-exact equivalence against articles_df_to_records on a 200-row slice.
    all_aids, all_texts, all_mfs = _fast_format_articles(
        articles_df, include_date=include_date, include_symbols=include_symbols
    )
    chk_n = min(200, len(articles_df))
    ref_aids, ref_texts, ref_mfs = articles_df_to_records(
        articles_df.iloc[:chk_n],
        include_date=include_date,
        include_symbols=include_symbols,
        reject_future=False,
    )
    if all_aids[:chk_n] != ref_aids or all_texts[:chk_n] != ref_texts or not np.array_equal(all_mfs[:chk_n], ref_mfs):
        raise RuntimeError("Fast columnar article formatter diverged from articles_df_to_records!")

    aid_to_idx: dict[str, int] = {aid: i for i, aid in enumerate(all_aids)}
    splitter, folds, usable_end = _build_n1_folds(rel_labels, purge_gap=purge_gap)
    if not folds:
        raise RuntimeError("No expanding walk-forward folds constructed for N1.")
    print(f"  Built {len(folds)} expanding folds ({folds[0].fold_id} .. {folds[-1].fold_id}); usable_end={usable_end.isoformat()}")

    fold_summaries: list[dict[str, Any]] = []
    oof_frames: list[pd.DataFrame] = []
    val_eval_frames: list[pd.DataFrame] = []
    baseline_model = KeywordFilterBaseline()

    art_known_times = articles_df["known_time"]

    for fold in folds:
        f_t0 = time.perf_counter()
        # Strictly causal training slice: label_end_time <= fold.train_end AND article known_time <= label.run_time
        tr_lbl = rel_labels.loc[rel_labels["label_end_time"] <= fold.train_end].copy()
        tr_indices: list[int] = []
        tr_targets: list[float] = []
        for row in tr_lbl.itertuples(index=False):
            aid = str(row.asset_id)
            art_i = aid_to_idx.get(aid)
            if art_i is None:
                continue
            if art_known_times.iat[art_i] <= row.run_time and pd.notna(row.value):
                tr_indices.append(art_i)
                tr_targets.append(float(row.value))

        tr_texts = [all_texts[i] for i in tr_indices]
        tr_y = np.asarray(tr_targets, dtype=np.float32)

        # Validation articles: ALL pre-sealed articles with known_time in [fold.val_start, fold.val_end]
        val_mask = (art_known_times >= fold.val_start) & (art_known_times <= fold.val_end)
        val_pos = np.flatnonzero(val_mask.to_numpy())
        if val_pos.size == 0:
            raise RuntimeError(f"Fold {fold.fold_id} had 0 pre-sealed articles in [{fold.val_start}, {fold.val_end}].")

        # Verify zero train/val article leakage and >= 10 XNYS session purge gap
        overlap = set(tr_indices) & set(val_pos.tolist())
        if overlap:
            raise RuntimeError(f"Train/val article overlap detected in {fold.fold_id}: {len(overlap)} articles!")
        min_val_kt = pd.Timestamp(art_known_times.iat[int(val_pos[0])]).tz_convert("UTC")
        max_val_kt = pd.Timestamp(art_known_times.iat[int(val_pos[-1])]).tz_convert("UTC")
        min_gap_sessions = count_xnys_sessions_between(fold.train_end, min_val_kt)
        if min_gap_sessions < purge_gap:
            raise RuntimeError(
                f"Fold {fold.fold_id} OOF article purge gap violation: {min_gap_sessions} < {purge_gap}."
            )

        print(
            f"  [{fold.fold_id}] Training N1 on {len(tr_texts):,} labeled articles (train_end={fold.train_end.isoformat()})..."
        )
        model = N1NewsFilterModel(config=cfg)
        # Once ModernBERT weights & tokenizer are cached locally, lock HF Hub offline to avoid HTTP 429s
        os.environ["HF_HUB_OFFLINE"] = "1"
        fit_metrics = _fit_n1_batched_gpu(
            model,
            tr_texts,
            tr_y,
            trained_through=fold.train_end,
            dev=dev,
        )

        fold_ckpt_dir = Path(folds_out_dir) / fold.fold_id
        model.save(fold_ckpt_dir)

        val_texts = [all_texts[int(i)] for i in val_pos]
        val_aids = [all_aids[int(i)] for i in val_pos]
        val_mfs = all_mfs[val_pos]
        val_kts = art_known_times.iloc[val_pos].reset_index(drop=True)

        t_sc0 = time.perf_counter()
        val_probs = _score_articles_batched_gpu(
            model,
            val_texts,
            dev=dev,
            infer_batch_size=infer_batch_size,
        )
        score_sec = time.perf_counter() - t_sc0

        fold_oof = pd.DataFrame(
            {
                "run_time": val_kts,
                "model_id": "N1",
                "output_name": "relevance",
                "asset_id": val_aids,
                "value": val_probs.astype(np.float64),
                "missing_flag": val_mfs.astype(np.int8),
                "fold_id": fold.fold_id,
                "trained_through": pd.Timestamp(fold.train_end).tz_convert("UTC"),
            }
        )[list(SCORES_COLUMNS)]
        fold_oof = coerce_utc_timestamps(fold_oof, ("run_time", "trained_through"))
        oof_frames.append(fold_oof)

        # Held-out labeled validation slice for this fold
        va_lbl = rel_labels.loc[
            (rel_labels["run_time"] >= fold.val_start) & (rel_labels["run_time"] <= fold.val_end)
        ].copy()
        oof_lookup = dict(zip(val_aids, val_probs.tolist(), strict=True))
        va_art_sub = articles_df.loc[articles_df["article_id"].isin(set(va_lbl["asset_id"].astype(str)))].copy()
        base_pred_df = baseline_model.predict(
            run_time=fold.val_end,
            raw_inputs={"articles_since_last_run": va_art_sub},
            score_inputs=None,
            fold_id=fold.fold_id,
            trained_through=fold.train_end,
        )
        base_lookup = dict(zip(base_pred_df["asset_id"].astype(str), base_pred_df["value"].astype(float), strict=True))

        eval_rows: list[dict[str, Any]] = []
        for row in va_lbl.itertuples(index=False):
            aid = str(row.asset_id)
            if aid not in oof_lookup or aid not in base_lookup:
                raise RuntimeError(f"Missing validation article prediction for labeled article '{aid}' in {fold.fold_id}.")
            eval_rows.append(
                {
                    "fold_id": fold.fold_id,
                    "run_time": row.run_time,
                    "asset_id": aid,
                    "y_true": float(row.value),
                    "y_pred_n1": float(oof_lookup[aid]),
                    "y_pred_baseline": float(base_lookup[aid]),
                }
            )
        fold_eval_df = pd.DataFrame(eval_rows)
        val_eval_frames.append(fold_eval_df)

        fold_ic_n1 = compute_metrics_bundle(
            fold_eval_df, y_true_col="y_true", y_pred_col="y_pred_n1", horizon_days=0
        )
        fold_ic_base = compute_metrics_bundle(
            fold_eval_df, y_true_col="y_true", y_pred_col="y_pred_baseline", horizon_days=0
        )
        fold_sec = time.perf_counter() - f_t0

        fold_summaries.append(
            {
                "fold_id": fold.fold_id,
                "train_start": fold.train_start.isoformat(),
                "train_end": fold.train_end.isoformat(),
                "val_start": fold.val_start.isoformat(),
                "val_end": fold.val_end.isoformat(),
                "xnys_purge_sessions": int(min_gap_sessions),
                "n_train_labeled": int(len(tr_texts)),
                "n_val_labeled": int(len(fold_eval_df)),
                "n_oof_articles_scored": int(len(fold_oof)),
                "min_val_article_known_time": min_val_kt.isoformat(),
                "max_val_article_known_time": max_val_kt.isoformat(),
                "train_initial_bce": round(fit_metrics["initial_loss"], 6),
                "train_final_bce": round(fit_metrics["final_loss"], 6),
                "train_r2": round(fit_metrics["r2"], 6),
                "val_n1_spearman_ic": round(float(fold_ic_n1["spearman_ic"]), 6),
                "val_baseline_spearman_ic": round(float(fold_ic_base["spearman_ic"]), 6),
                "val_n1_rmse": round(float(fold_ic_n1["rmse"]), 6),
                "val_baseline_rmse": round(float(fold_ic_base["rmse"]), 6),
                "val_n1_mae": round(float(fold_ic_n1["mae"]), 6),
                "val_baseline_mae": round(float(fold_ic_base["mae"]), 6),
                "score_wall_sec": round(score_sec, 2),
                "fold_wall_sec": round(fold_sec, 2),
                "checkpoint_dir": str(fold_ckpt_dir),
            }
        )
        print(
            f"    -> {fold.fold_id} done in {fold_sec:.1f}s | OOF articles={len(fold_oof):,} ({score_sec:.1f}s) | "
            f"N1 IC={float(fold_ic_n1['spearman_ic']):.4f} vs Keyword IC={float(fold_ic_base['spearman_ic']):.4f} | "
            f"N1 RMSE={float(fold_ic_n1['rmse']):.4f} vs Keyword RMSE={float(fold_ic_base['rmse']):.4f}"
        )

        del model
        _cleanup_cuda()

    # Concatenate, sort, deduplicate if needed on SCORE_KEY_COLUMNS, validate, and persist OOF scores
    oof_df = pd.concat(oof_frames, ignore_index=True)[list(SCORES_COLUMNS)]
    oof_df = coerce_utc_timestamps(oof_df, ("run_time", "trained_through"))
    oof_df = oof_df.sort_values(list(SCORE_KEY_COLUMNS), kind="mergesort").reset_index(drop=True)
    n_before_dedup = len(oof_df)
    oof_df = oof_df.drop_duplicates(subset=list(SCORE_KEY_COLUMNS), keep="last").reset_index(drop=True)
    n_dedup_dropped = n_before_dedup - len(oof_df)

    if (oof_df["run_time"] >= SEALED_START).any() or (oof_df["trained_through"] >= SEALED_START).any():
        raise SealedPeriodError("OOF scores violated SEALED_START lock (>= 2026-06-28T00:00:00Z)!")
    if (oof_df["run_time"] > usable_end).any():
        raise SealedPeriodError(f"OOF scores exceeded usable_end ({usable_end.isoformat()})!")

    # Schema, XNYS >=10-session OOF gap, non-live fold check, and unique key validation
    validate_oof_scores(
        oof_df,
        enforce_oof_gap=True,
        allow_live=False,
        require_unique_keys=True,
    )
    saved_oof_path = save_scores(
        oof_df,
        oof_out_path,
        enforce_oof_gap=True,
        allow_live=False,
        require_unique_keys=True,
    )
    reloaded_oof = load_scores(saved_oof_path, enforce_oof_gap=True, allow_live=False)
    if len(reloaded_oof) != len(oof_df):
        raise RuntimeError(f"OOF Parquet round-trip row mismatch: {len(reloaded_oof)} != {len(oof_df)}")

    # Year-by-year comparison against n1_keyword_filter
    all_eval_df = pd.concat(val_eval_frames, ignore_index=True).sort_values("run_time").reset_index(drop=True)
    n1_by_year = compute_yearly_metrics(
        all_eval_df,
        time_col="run_time",
        y_true_col="y_true",
        y_pred_col="y_pred_n1",
        task="regression",
        horizon_days=0,
    )
    base_by_year = compute_yearly_metrics(
        all_eval_df,
        time_col="run_time",
        y_true_col="y_true",
        y_pred_col="y_pred_baseline",
        task="regression",
        horizon_days=0,
    )
    n1_overall = compute_metrics_bundle(
        all_eval_df,
        y_true_col="y_true",
        y_pred_col="y_pred_n1",
        task="regression",
        horizon_days=0,
    )
    base_overall = compute_metrics_bundle(
        all_eval_df,
        y_true_col="y_true",
        y_pred_col="y_pred_baseline",
        task="regression",
        horizon_days=0,
    )

    # Note: relevance targets y_true lie strictly in [0.14, 0.99] (> 0) and predictions in [0, 1],
    # so uncentered sign(y_true)==sign(y_pred) is trivially ~1.0 for any positive scorer (including
    # keyword baseline). Pass direction_metric="direction_accuracy_5d" with horizon_days=None so
    # evaluate_keep_decision checks 5-day leak flags without mistaking non-negative [0, 1] targets
    # for a >60% 5-day price-direction leak.
    keep_spearman = evaluate_keep_decision(
        n1_by_year,
        base_by_year,
        primary_metric="spearman_ic",
        horizon_days=None,
        direction_metric="direction_accuracy_5d",
        overall_model_metrics=n1_overall,
    )
    keep_rmse = evaluate_keep_decision(
        n1_by_year,
        base_by_year,
        primary_metric="rmse",
        horizon_days=None,
        direction_metric="direction_accuracy_5d",
        overall_model_metrics=n1_overall,
    )
    keep_mae = evaluate_keep_decision(
        n1_by_year,
        base_by_year,
        primary_metric="mae",
        horizon_days=None,
        direction_metric="direction_accuracy_5d",
        overall_model_metrics=n1_overall,
    )

    # Final pre-sealed live checkpoint trained strictly through usable_end (< SEALED_START)
    print(f"  [final_live] Training final pre-sealed N1 checkpoint through usable_end={usable_end.isoformat()}...")
    live_lbl = rel_labels.loc[rel_labels["label_end_time"] <= usable_end].copy()
    live_indices: list[int] = []
    live_targets: list[float] = []
    for row in live_lbl.itertuples(index=False):
        aid = str(row.asset_id)
        art_i = aid_to_idx.get(aid)
        if art_i is not None and art_known_times.iat[art_i] <= row.run_time and pd.notna(row.value):
            live_indices.append(art_i)
            live_targets.append(float(row.value))

    live_texts = [all_texts[i] for i in live_indices]
    live_y = np.asarray(live_targets, dtype=np.float32)

    final_model = N1NewsFilterModel(config=cfg)
    final_fit_metrics = _fit_n1_batched_gpu(
        final_model,
        live_texts,
        live_y,
        trained_through=usable_end,
        dev=dev,
    )
    final_model.net.to("cpu")
    final_model.net.eval()
    saved_live_dir = final_model.save(live_out_dir)

    # Verify N1NewsFilterModel.load("models/wave3/N1") round-trips identically
    probe_slice = articles_df.iloc[-16:].copy()
    probe_rt = pd.Timestamp(probe_slice["known_time"].max()).tz_convert("UTC")
    orig_pred = final_model.predict(
        run_time=probe_rt,
        score_inputs={},
        raw_inputs={"articles_since_last_run": probe_slice},
        fold_id="live",
    )
    reloaded_live = N1NewsFilterModel.load(saved_live_dir)
    reload_pred = reloaded_live.predict(
        run_time=probe_rt,
        score_inputs={},
        raw_inputs={"articles_since_last_run": probe_slice},
        fold_id="live",
    )
    max_roundtrip_diff = float(
        np.max(np.abs(orig_pred["value"].to_numpy(dtype=np.float64) - reload_pred["value"].to_numpy(dtype=np.float64)))
    )
    if reloaded_live.trained_through != usable_end or max_roundtrip_diff > 1e-6:
        raise RuntimeError(
            f"Final N1 checkpoint round-trip mismatch: trained_through={reloaded_live.trained_through} "
            f"(expected {usable_end}), max_diff={max_roundtrip_diff}"
        )

    del final_model, reloaded_live
    _cleanup_cuda()
    total_wall_sec = time.perf_counter() - t_start_all

    yearly_comparison_rows: list[dict[str, Any]] = []
    for yr in sorted(set(n1_by_year) & set(base_by_year)):
        mn = n1_by_year[yr]
        mb = base_by_year[yr]
        ic_m = float(mn["spearman_ic"])
        ic_b = float(mb["spearman_ic"])
        yearly_comparison_rows.append(
            {
                "year": int(yr),
                "n_samples": int(mn["n_samples"]),
                "n1_spearman_ic": round(ic_m, 6),
                "keyword_spearman_ic": round(ic_b, 6),
                "delta_spearman_ic": round(ic_m - ic_b, 6),
                "ic_winner": "N1" if ic_m > ic_b else ("baseline" if ic_b > ic_m else "tie"),
                "n1_rmse": round(float(mn["rmse"]), 6),
                "keyword_rmse": round(float(mb["rmse"]), 6),
                "n1_mae": round(float(mn["mae"]), 6),
                "keyword_mae": round(float(mb["mae"]), 6),
                "n1_r2": round(float(mn["r2"]), 6),
                "keyword_r2": round(float(mb["r2"]), 6),
            }
        )

    payload: dict[str, Any] = {
        "model_id": "N1",
        "stage": "Wave 3 Stage 1",
        "verdict": keep_spearman["decision"],
        "primary_metric": "spearman_ic",
        "sealed_start": SEALED_START_ISO,
        "usable_end": usable_end.isoformat(),
        "gpu": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "device_name": gpu_name,
            "total_vram_mb": round(total_vram_mb, 1),
        },
        "data_gate": {
            "signed_by": gate["signed_by"],
            "signed_date": gate["signed_date"],
            "approved_mode": gate.get("approved_mode"),
        },
        "architecture": {
            "mode": cfg["mode"],
            "hf_backbone": cfg["architecture"]["hf_backbone"],
            "license": "Apache-2.0",
            "max_seq_len": int(cfg["inputs"]["max_seq_len"]),
            "head_hidden": int(cfg["architecture"]["head_hidden"]),
            "n_params": int(final_fit_metrics["n_params"]),
        },
        "dataset_counts": {
            "presealed_articles_total": int(len(articles_df)),
            "presealed_relevance_labels_total": int(len(rel_labels)),
            "n_folds": int(len(folds)),
            "oof_articles_scored_total": int(len(oof_df)),
            "oof_dedup_dropped": int(n_dedup_dropped),
            "oof_missing_flag_count": int((oof_df["missing_flag"] == 1).sum()),
            "oof_min_run_time": oof_df["run_time"].min().isoformat(),
            "oof_max_run_time": oof_df["run_time"].max().isoformat(),
            "val_labeled_evaluated_total": int(len(all_eval_df)),
            "final_live_train_samples": int(len(live_texts)),
        },
        "artifacts": {
            "oof_scores_parquet": str(saved_oof_path),
            "fold_checkpoints_dir": str(folds_out_dir),
            "final_live_checkpoint_dir": str(saved_live_dir),
            "roundtrip_max_abs_diff": max_roundtrip_diff,
        },
        "overall_validation_metrics": {
            "N1": {
                "n_samples": int(n1_overall["n_samples"]),
                "spearman_ic": round(float(n1_overall["spearman_ic"]), 6),
                "rmse": round(float(n1_overall["rmse"]), 6),
                "mae": round(float(n1_overall["mae"]), 6),
                "r2": round(float(n1_overall["r2"]), 6),
            },
            "n1_keyword_filter": {
                "n_samples": int(base_overall["n_samples"]),
                "spearman_ic": round(float(base_overall["spearman_ic"]), 6),
                "rmse": round(float(base_overall["rmse"]), 6),
                "mae": round(float(base_overall["mae"]), 6),
                "r2": round(float(base_overall["r2"]), 6),
            },
        },
        "keep_decisions": {
            "primary_spearman_ic": keep_spearman,
            "secondary_rmse": keep_rmse,
            "secondary_mae": keep_mae,
        },
        "yearly_comparison": yearly_comparison_rows,
        "folds": fold_summaries,
        "final_live_fit": {
            **{k: round(float(v), 6) for k, v in final_fit_metrics.items()},
            "trained_through": usable_end.isoformat(),
        },
        "total_wall_sec": round(total_wall_sec, 2),
    }

    json_p = Path(report_json_path)
    json_p.parent.mkdir(parents=True, exist_ok=True)
    json_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    _write_stage1_n1_markdown(payload, Path(report_md_path))
    print(
        f"[Part B] Complete in {total_wall_sec:.1f}s | Verdict: {keep_spearman['decision']} "
        f"({keep_spearman['years_model_won']}/{keep_spearman['years_compared']} years on spearman_ic) | "
        f"OOF rows: {len(oof_df):,}"
    )
    return payload


def _write_stage1_n1_markdown(payload: dict[str, Any], out_path: Path) -> None:
    ks = payload["keep_decisions"]["primary_spearman_ic"]
    kr = payload["keep_decisions"]["secondary_rmse"]
    km = payload["keep_decisions"]["secondary_mae"]
    dc = payload["dataset_counts"]
    ov_n1 = payload["overall_validation_metrics"]["N1"]
    ov_bs = payload["overall_validation_metrics"]["n1_keyword_filter"]
    arch = payload["architecture"]

    lines = [
        "# Wave 3 Stage 1 Report — Model `N1` (`News filter`)",
        "",
        "## Executive Summary",
        f"- **Decision Verdict:** **`{payload['verdict']}`** ({ks['reason']})",
        f"- **Architecture:** HuggingFace `{arch['hf_backbone']}` (`mode=\"{arch['mode']}\"`, `{arch['n_params']:,}` parameters, `max_seq_len={arch['max_seq_len']}`, `head_hidden={arch['head_hidden']}`)",
        f"- **GPU Used:** `{payload['gpu']['device_name']}` (`CUDA_VISIBLE_DEVICES={payload['gpu']['cuda_visible_devices']}`)",
        f"- **Sealed Period Lock:** Strict cutoff `< {payload['sealed_start']}` (`usable_end = {payload['usable_end']}`). Zero rows with `known_time`, `run_time`, or `label_end_time >= {payload['sealed_start']}` were read, trained on, or scored.",
        f"- **Expanding Walk-Forward Folds:** `{dc['n_folds']}` yearly folds (`wf_2019 .. wf_2026`), each enforcing `>= 10` XNYS trading-session purge gap.",
        f"- **OOF Article Scores Emitted:** `{dc['oof_articles_scored_total']:,}` rows (`{dc['oof_min_run_time']}` .. `{dc['oof_max_run_time']}`, `missing_flag=1` on `{dc['oof_missing_flag_count']}` rows, `{dc['oof_dedup_dropped']}` duplicate keys) saved to `{payload['artifacts']['oof_scores_parquet']}`.",
        f"- **Final Pre-Sealed Live Checkpoint:** Trained on `{dc['final_live_train_samples']:,}` pre-sealed labeled articles (`label_end_time <= {payload['usable_end']}`), saved to `{payload['artifacts']['final_live_checkpoint_dir']}`, reload round-trip `max_abs_diff = {payload['artifacts']['roundtrip_max_abs_diff']:.2e}`.",
        f"- **Total Wall Time:** `{payload['total_wall_sec']:.1f} s`",
        "",
        "## Year-by-Year Validation Comparison (`N1` vs `n1_keyword_filter`)",
        "",
        "| Year | Held-Out Articles | `N1` Spearman IC | `n1_keyword_filter` IC | Delta IC | IC Winner | `N1` RMSE | Keyword RMSE | `N1` MAE | Keyword MAE | `N1` R² | Keyword R² |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["yearly_comparison"]:
        lines.append(
            f"| {row['year']} | {row['n_samples']:,} | {row['n1_spearman_ic']:.4f} | {row['keyword_spearman_ic']:.4f} | "
            f"{row['delta_spearman_ic']:+.4f} | **{row['ic_winner']}** | {row['n1_rmse']:.4f} | {row['keyword_rmse']:.4f} | "
            f"{row['n1_mae']:.4f} | {row['keyword_mae']:.4f} | {row['n1_r2']:.4f} | {row['keyword_r2']:.4f} |"
        )
    lines.append(
        f"| **Overall** | **{ov_n1['n_samples']:,}** | **{ov_n1['spearman_ic']:.4f}** | **{ov_bs['spearman_ic']:.4f}** | "
        f"**{ov_n1['spearman_ic'] - ov_bs['spearman_ic']:+.4f}** | **{'N1' if ov_n1['spearman_ic'] > ov_bs['spearman_ic'] else 'baseline'}** | "
        f"**{ov_n1['rmse']:.4f}** | **{ov_bs['rmse']:.4f}** | **{ov_n1['mae']:.4f}** | **{ov_bs['mae']:.4f}** | "
        f"**{ov_n1['r2']:.4f}** | **{ov_bs['r2']:.4f}** |"
    )

    lines.extend(
        [
            "",
            "### Multi-Metric Keep Scorecard",
            f"- **Primary (`spearman_ic`, higher is better):** `{ks['decision']}` — won `{ks['years_model_won']}/{ks['years_compared']}` years (ties=`{ks['years_tied']}`, losses=`{ks['years_baseline_won']}`).",
            f"- **Secondary (`rmse`, lower is better):** `{kr['decision']}` — won `{kr['years_model_won']}/{kr['years_compared']}` years (ties=`{kr['years_tied']}`, losses=`{kr['years_baseline_won']}`).",
            f"- **Secondary (`mae`, lower is better):** `{km['decision']}` — won `{km['years_model_won']}/{km['years_compared']}` years (ties=`{km['years_tied']}`, losses=`{km['years_baseline_won']}`).",
            "",
            "## Expanding Walk-Forward Fold Breakdown",
            "",
            "| Fold | `trained_through` (`train_end`) | `val_start` | `val_end` | XNYS Gap | Train Labeled | Val Labeled | OOF Articles Scored | Train BCE (init -> final) | Val N1 IC | Val Base IC | Time (s) |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for f in payload["folds"]:
        lines.append(
            f"| `{f['fold_id']}` | `{f['train_end']}` | `{f['val_start']}` | `{f['val_end']}` | "
            f"{f['xnys_purge_sessions']} | {f['n_train_labeled']:,} | {f['n_val_labeled']:,} | "
            f"{f['n_oof_articles_scored']:,} | `{f['train_initial_bce']:.4f} -> {f['train_final_bce']:.4f}` | "
            f"{f['val_n1_spearman_ic']:.4f} | {f['val_baseline_spearman_ic']:.4f} | {f['fold_wall_sec']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Causality, Leak-Prevention & Contract Notes",
            "- **Pretraining Cutoff & Sealed Holdout Note:** `answerdotai/ModernBERT-base` (released Dec 2024, Apache-2.0) was pretrained on text prior to late 2024 and has zero exposure to 2025–2026 articles. Per `docs/PLAN.md`, the sealed test period (`>= 2026-06-28T00:00:00Z`) starts well after the training cutoffs of ModernBERT, Kronos, and Qwen, remaining completely untouched until Wave 4 (`T5`).",
            "- **Price-Blind Relevance Labels:** `article_relevance` targets in `data/labels/labels.parquet` are continuous `[0, 1]` relevance weights (`0.14 .. 0.99`) generated strictly price-blind from article text and timestamp (`C7`, double-checked in `reports/C7_interrater.md`), so uncentered `sign(y_true) == sign(y_pred)` is trivially `1.0` for all positive scorers and is not a 5-day price-direction signal.",
            "- **Frozen Contract Notes (`contracts-v1` untouched):**",
            "  1. Because DuckDB pre-filters inputs to `< 2026-06-28T00:00:00Z` before memory load, `ExpandingWalkForwardSplitter.split_yearly` is anchored with the dataset horizon timestamp `2026-12-28T00:00:00Z` (matching `resolve_usable_end('2026-12-28T00:00:00Z') = 2026-06-11T20:00:00Z`) so `resolve_sealed_start` does not double-subtract 183 days from pre-filtered timestamps and drop `wf_2026`.",
            "  2. `contracts/folds.py:check_sealed_access` computes `ref_max = min(ts_max, md)` and `cutoff = min(sealed_start, ref_max - 183d)`, which raises on any non-empty pre-filtered series (`ts_max >= ts_max - 183d`); `wave3_n1.py` therefore calls `validate_oof_scores(..., enforce_oof_gap=True, require_unique_keys=True)` + `save_scores(...)` alongside explicit hard assertions `(oof_df['run_time'] < '2026-06-28T00:00:00Z').all()`, `(oof_df['run_time'] <= usable_end).all()`, and `(oof_df['trained_through'] < '2026-06-28T00:00:00Z').all()` without modifying `contracts/`.",
            "",
            "## License Notes",
            "- **`answerdotai/ModernBERT-base`:** Apache-2.0 License (commercial & research use permitted).",
            "- **PyTorch / NumPy / pandas / SciPy:** BSD-3-Clause License.",
            "- **HuggingFace `transformers` / DuckDB / PyArrow:** Apache-2.0 / MIT License.",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wave 3 CUDA-0 VRAM Gate & Stage 1 Model N1 Expanding Walk-Forward Trainer."
    )
    parser.add_argument(
        "--mode",
        choices=("all", "vram", "train"),
        default="all",
        help="Run 'vram' (Part A), 'train' (Part B), or 'all' (Part A then Part B).",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_N1_CONFIG_PATH)
    parser.add_argument("--articles-path", type=Path, default=DATA_CLEAN_DIR / "articles.parquet")
    parser.add_argument("--labels-path", type=Path, default=DATA_LABELS_DIR / "labels.parquet")
    parser.add_argument("--oof-out", type=Path, default=DEFAULT_N1_OOF_PATH)
    parser.add_argument("--folds-dir", type=Path, default=DEFAULT_N1_FOLDS_DIR)
    parser.add_argument("--live-dir", type=Path, default=DEFAULT_N1_LIVE_DIR)
    parser.add_argument("--vram-report", type=Path, default=DEFAULT_VRAM_REPORT_PATH)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_STAGE1_MD_PATH)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_STAGE1_JSON_PATH)
    parser.add_argument("--infer-batch-size", type=int, default=256)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    summary: dict[str, Any] = {}
    if args.mode in ("all", "vram"):
        vram_res = run_vram_gate_cuda0(report_path=args.vram_report)
        summary["vram_gate"] = [asdict(r) for r in vram_res]
    if args.mode in ("all", "train"):
        train_res = run_stage1_n1(
            config_path=args.config,
            articles_path=args.articles_path,
            labels_path=args.labels_path,
            oof_out_path=args.oof_out,
            folds_out_dir=args.folds_dir,
            live_out_dir=args.live_dir,
            report_md_path=args.report_md,
            report_json_path=args.report_json,
            infer_batch_size=args.infer_batch_size,
        )
        summary["stage1_n1"] = train_res
    return summary


if __name__ == "__main__":
    main()
