"""Phase 8b LLM pretraining loop (doc 08 §7, D-072(e), D-082).

Trains ``DecoderTrunk`` on uint16 memmap token shards produced by
``scripts/build_pretrain_corpus.py``. Runs on a single GPU (5070 by default; device-agnostic
cuda -> mps -> cpu, fp32 on MPS), enforces ``resources.check_start`` (RAM cap + 18:00-19:45 ET
blackout), pauses cleanly with a resume checkpoint if the blackout window opens mid-run, and
logs validation loss curves to ``history.jsonl`` for EXP-008.

    python -m qt.models.llm.train
    python -m qt.models.llm.train --corpus data/pretrain_corpus --ckpt data/pretrain_ckpt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from qt.common import config
from qt.common.config import LlmCfg, LlmFinetuneCfg, LlmPretrainCfg, ResourcesCfg
from qt.models.llm.data import FineTuneSample, collate_finetune
from qt.models.llm.heads import LanguageTargets, delta_loss, language_loss, lm_loss
from qt.models.llm.numeric import ContextMode
from qt.models.llm.passes import DigestExpert, DigestLlmSpec, NewsLLM, NewsLlmSpec
from qt.models.llm.trunk import DecoderTrunk, TrunkSpec
from qt.models.train import device as dev_mod
from qt.models.train import memmap, resources

CKPT_FILE = "latest.pt"
BEST_CKPT_FILE = "best.pt"
HISTORY_FILE = "history.jsonl"


@dataclass(frozen=True)
class FineTuneResult:
    status: Literal["completed", "paused_blackout"]
    epoch: int
    total_epochs: int
    active_context: ContextMode
    fallback_to_hybrid: bool
    fallback_reason: str | None
    best_val_loss: float
    val_metrics: dict[str, float]
    ckpt_path: Path
    best_ckpt_path: Path
    history_path: Path


@dataclass(frozen=True)
class PretrainResult:
    status: Literal["completed", "paused_blackout"]
    step: int
    total_steps: int
    tokens_seen: int
    last_train_loss: float
    best_val_loss: float
    ckpt_path: Path
    history_path: Path


class ShardLoader:
    """Memory-mapped uint16 token shard sampler (zero full-corpus RAM load)."""

    def __init__(self, shard_paths: list[Path], ctx: int, seed: int) -> None:
        if not shard_paths:
            raise ValueError("ShardLoader requires at least one shard")
        self.shards = [memmap.open_u16_ro(p) for p in shard_paths]
        self.lengths = [len(s) for s in self.shards]
        if any(n <= ctx for n in self.lengths):
            raise ValueError(f"every shard must have > ctx ({ctx}) tokens; got {self.lengths}")
        self.ctx = ctx
        self.rng = np.random.default_rng(seed)
        weights = np.asarray([n - ctx for n in self.lengths], dtype=np.float64)
        self.probs = weights / weights.sum()

    def next_batch(self, batch_size: int, device: torch.device) -> tuple[Tensor, Tensor]:
        xs = np.empty((batch_size, self.ctx), dtype=np.int64)
        ys = np.empty((batch_size, self.ctx), dtype=np.int64)
        shard_idxs = self.rng.choice(len(self.shards), size=batch_size, p=self.probs)
        for i, si in enumerate(shard_idxs):
            s = self.shards[int(si)]
            hi = len(s) - self.ctx - 1
            start = int(self.rng.integers(0, hi + 1))
            chunk = np.asarray(s[start : start + self.ctx + 1], dtype=np.int64)
            xs[i] = chunk[:-1]
            ys[i] = chunk[1:]
        return torch.from_numpy(xs).to(device), torch.from_numpy(ys).to(device)


def cosine_lr(step: int, total_steps: int, lr: float, min_lr: float, warmup_steps: int) -> float:
    """Linear warmup for ``warmup_steps``, then cosine decay to ``min_lr``."""
    if warmup_steps > 0 and step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    if total_steps <= warmup_steps:
        return min_lr
    progress = min(1.0, max(0.0, (step - warmup_steps) / (total_steps - warmup_steps)))
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _save_ckpt(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def _append_history(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@torch.no_grad()
def evaluate(
    model: DecoderTrunk,
    loader: ShardLoader,
    *,
    batches: int,
    micro_batch: int,
    dev: torch.device,
    use_bf16: bool,
) -> float:
    was_training = model.training
    model.eval()
    acc_dtype = torch.float32 if dev.type == "mps" else torch.float64
    loss_acc = torch.zeros((), dtype=acc_dtype, device=dev)
    for _ in range(batches):
        x, y = loader.next_batch(micro_batch, dev)
        if use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lm_loss(model.forward_lm(x), y)
        else:
            loss = lm_loss(model.forward_lm(x), y)
        loss_acc += loss.detach().to(acc_dtype)
    if was_training:
        model.train()
    return float(loss_acc.item()) / max(1, batches)


def pretrain_lm(
    spec: TrunkSpec,
    pre_cfg: LlmPretrainCfg,
    res_cfg: ResourcesCfg,
    *,
    corpus_dir: Path,
    ckpt_dir: Path,
    ctx: int,
    total_steps: int,
    gpu: int | None = 0,
    compile_mode: str = "off",
    resume: bool = True,
    check_resources: bool = True,
    now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
    free_ram: int | None = None,
) -> PretrainResult:
    """Run (or resume) LM pretraining on uint16 shards with blackout & RAM guards."""
    if check_resources:
        resources.check_start(res_cfg, now_fn(), free_ram=free_ram)

    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    train_paths = [corpus_dir / n for n in manifest["train_shards"]]
    val_paths = [corpus_dir / n for n in manifest["val_shards"]]

    plan = dev_mod.detect(gpu, compile_mode)
    dev = torch.device(plan.device)
    use_bf16 = plan.autocast == "bfloat16"

    torch.manual_seed(pre_cfg.seed)
    model = DecoderTrunk(spec).to(dev)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=pre_cfg.lr,
        weight_decay=pre_cfg.weight_decay,
        fused=plan.fused_adamw,
    )

    ckpt_path = ckpt_dir / CKPT_FILE
    history_path = ckpt_dir / HISTORY_FILE
    start_step = 0
    tokens_seen = 0
    best_val = float("inf")
    last_train = float("nan")

    if resume and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        tokens_seen = int(state["tokens_seen"])
        best_val = float(state.get("best_val_loss", float("inf")))
        last_train = float(state.get("last_train_loss", float("nan")))

    train_loader = ShardLoader(train_paths, ctx=ctx, seed=pre_cfg.seed + start_step)
    val_loader = ShardLoader(val_paths, ctx=ctx, seed=pre_cfg.seed + 10_000)

    tokens_per_step = pre_cfg.micro_batch * pre_cfg.grad_accum * ctx
    model.train()

    for step in range(start_step, total_steps):
        if check_resources and resources.in_blackout(now_fn(), res_cfg.train_blackout_et):
            _save_ckpt(
                ckpt_path,
                {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "best_val_loss": best_val,
                    "last_train_loss": last_train,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                },
            )
            return PretrainResult(
                status="paused_blackout",
                step=step,
                total_steps=total_steps,
                tokens_seen=tokens_seen,
                last_train_loss=last_train,
                best_val_loss=best_val,
                ckpt_path=ckpt_path,
                history_path=history_path,
            )

        lr = cosine_lr(step, total_steps, pre_cfg.lr, pre_cfg.min_lr, pre_cfg.warmup_steps)
        for pg in opt.param_groups:
            pg["lr"] = lr

        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        acc_dtype = torch.float32 if dev.type == "mps" else torch.float64
        accum_loss = torch.zeros((), dtype=acc_dtype, device=dev)
        for _ in range(pre_cfg.grad_accum):
            x, y = train_loader.next_batch(pre_cfg.micro_batch, dev)
            if use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = lm_loss(model.forward_lm(x), y) / pre_cfg.grad_accum
            else:
                loss = lm_loss(model.forward_lm(x), y) / pre_cfg.grad_accum
            loss.backward()
            accum_loss += loss.detach().to(acc_dtype)

        torch.nn.utils.clip_grad_norm_(model.parameters(), pre_cfg.grad_clip)
        opt.step()
        last_train = float(accum_loss.item())
        tokens_seen += tokens_per_step
        done_step = step + 1
        dt = time.perf_counter() - t0

        is_last = done_step == total_steps
        if done_step == 1 or done_step % 50 == 0:
            print(
                f"step {done_step}/{total_steps} | tokens={tokens_seen:,} | "
                f"train_loss={last_train:.4f} | lr={lr:.2e} | {dt:.2f}s/step",
                flush=True,
            )
        if done_step % pre_cfg.eval_every == 0 or is_last:
            val_loss = evaluate(
                model,
                val_loader,
                batches=pre_cfg.eval_batches,
                micro_batch=pre_cfg.micro_batch,
                dev=dev,
                use_bf16=use_bf16,
            )
            best_val = min(best_val, val_loss)
            print(
                f"[eval] step {done_step}/{total_steps} | train_loss={last_train:.4f} | "
                f"val_loss={val_loss:.4f} | best={best_val:.4f}",
                flush=True,
            )
            _append_history(
                history_path,
                {
                    "step": done_step,
                    "tokens_seen": tokens_seen,
                    "train_loss": round(last_train, 6),
                    "val_loss": round(val_loss, 6),
                    "lr": lr,
                    "step_s": round(dt, 3),
                    "ts": now_fn().isoformat(),
                },
            )

        if done_step % pre_cfg.ckpt_every == 0 or is_last:
            _save_ckpt(
                ckpt_path,
                {
                    "step": done_step,
                    "tokens_seen": tokens_seen,
                    "best_val_loss": best_val,
                    "last_train_loss": last_train,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                },
            )

    return PretrainResult(
        status="completed",
        step=total_steps,
        total_steps=total_steps,
        tokens_seen=tokens_seen,
        last_train_loss=last_train,
        best_val_loss=best_val,
        ckpt_path=ckpt_path,
        history_path=history_path,
    )


def total_steps_for(llm_cfg: LlmCfg) -> int:
    pre = llm_cfg.pretrain
    tokens_per_step = pre.micro_batch * pre.grad_accum * llm_cfg.pretrain_ctx
    return max(1, math.ceil(llm_cfg.pretrain_tokens / tokens_per_step))


@torch.no_grad()
def evaluate_finetune(
    model: NewsLLM,
    samples: Sequence[FineTuneSample],
    *,
    micro_batch: int,
    huber_delta: float,
    lang_weight: float,
    delta_weight: float,
    context: ContextMode,
    pad_id: int,
    dev: torch.device,
    use_bf16: bool,
) -> dict[str, float]:
    """Compute per-head validation losses and classification accuracies on ``samples``."""
    was_training = model.training
    model.eval()
    acc_dtype = torch.float32 if dev.type == "mps" else torch.float64
    totals: dict[str, Tensor] = {
        "tickers_bce": torch.zeros((), dtype=acc_dtype, device=dev),
        "keywords_bce": torch.zeros((), dtype=acc_dtype, device=dev),
        "sentiment_ce": torch.zeros((), dtype=acc_dtype, device=dev),
        "event_ce": torch.zeros((), dtype=acc_dtype, device=dev),
        "delta_huber": torch.zeros((), dtype=acc_dtype, device=dev),
        "total_loss": torch.zeros((), dtype=acc_dtype, device=dev),
    }
    sent_correct = torch.zeros((), dtype=torch.int64, device=dev)
    ev_correct = torch.zeros((), dtype=torch.int64, device=dev)
    n_items = 0
    n_batches = 0

    for start in range(0, len(samples), micro_batch):
        batch = collate_finetune(samples[start : start + micro_batch], pad_id=pad_id).to(dev)
        if use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lang_out, delta_out = model(
                    batch.text_ids,
                    batch.asset_values,
                    batch.market_values,
                    mentioned_mask=batch.mentioned_mask,
                    text_mask=batch.text_mask,
                    context=context,
                )
        else:
            lang_out, delta_out = model(
                batch.text_ids,
                batch.asset_values,
                batch.market_values,
                mentioned_mask=batch.mentioned_mask,
                text_mask=batch.text_mask,
                context=context,
            )
        l_lang, parts = language_loss(lang_out, batch.lang_targets)
        l_delta = delta_loss(
            delta_out,
            batch.asset_delta_target,
            batch.market_delta_target,
            huber_delta=huber_delta,
        )
        total = lang_weight * l_lang + delta_weight * l_delta

        totals["tickers_bce"] += parts["tickers"].detach().to(acc_dtype)
        totals["keywords_bce"] += parts["keywords"].detach().to(acc_dtype)
        totals["sentiment_ce"] += parts["sentiment"].detach().to(acc_dtype)
        totals["event_ce"] += parts["event"].detach().to(acc_dtype)
        totals["delta_huber"] += l_delta.detach().to(acc_dtype)
        totals["total_loss"] += total.detach().to(acc_dtype)

        s_pred = lang_out.sentiment.argmax(dim=-1)
        sent_correct += (s_pred == batch.lang_targets.sentiment).sum()
        ev_correct += (lang_out.event.argmax(dim=-1) == batch.lang_targets.event).sum()
        n_items += batch.text_ids.shape[0]
        n_batches += 1

    if was_training:
        model.train()
    denom = max(1, n_batches)
    out = {k: float(v.item()) / denom for k, v in totals.items()}
    out["sentiment_acc"] = int(sent_correct.item()) / max(1, n_items)
    out["event_acc"] = int(ev_correct.item()) / max(1, n_items)
    return out


def finetune_llm(
    spec: NewsLlmSpec,
    ft_cfg: LlmFinetuneCfg,
    res_cfg: ResourcesCfg,
    train_samples: Sequence[FineTuneSample],
    val_samples: Sequence[FineTuneSample],
    *,
    ckpt_dir: Path,
    pretrain_ckpt: Path | None = None,
    max_finetune_hours: float = 48.0,
    pad_id: int = 0,
    gpu: int | None = 0,
    compile_mode: str = "off",
    resume: bool = True,
    check_resources: bool = True,
    check_start_ram: bool = True,
    now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
    free_ram: int | None = None,
) -> FineTuneResult:
    """Fine-tune ``NewsLLM`` (language heads + Δ head) from a pretrained trunk checkpoint.

    Keeps the live hybrid fallback trigger active (build plan step 5): if ``spec.numeric.context``
    is ``"full"`` and either an OOM occurs or projected runtime exceeds ``max_finetune_hours``,
    switches to ``"hybrid"`` and records ``fallback_to_hybrid=True`` in the result.
    """
    if not train_samples or not val_samples:
        raise ValueError("finetune_llm requires non-empty train_samples and val_samples")
    if check_resources and check_start_ram:
        resources.check_start(res_cfg, now_fn(), free_ram=free_ram)
    elif check_resources and resources.in_blackout(now_fn(), res_cfg.train_blackout_et):
        raise resources.ResourceError("training blackout (evening builds)")

    plan = dev_mod.detect(gpu, compile_mode)
    dev = torch.device(plan.device)
    use_bf16 = plan.autocast == "bfloat16"

    torch.manual_seed(ft_cfg.seed)
    model = NewsLLM(spec).to(dev)
    if pretrain_ckpt is not None and pretrain_ckpt.exists():
        pt = torch.load(pretrain_ckpt, map_location=dev, weights_only=False)
        model.trunk.load_state_dict(pt["model"], strict=True)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=ft_cfg.lr,
        weight_decay=ft_cfg.weight_decay,
        fused=plan.fused_adamw,
    )

    ckpt_path = ckpt_dir / CKPT_FILE
    best_path = ckpt_dir / BEST_CKPT_FILE
    history_path = ckpt_dir / HISTORY_FILE

    start_epoch = 0
    best_val = float("inf")
    last_val_metrics: dict[str, float] = {}
    active_context: ContextMode = spec.numeric.context
    fallback_to_hybrid = False
    fallback_reason: str | None = None

    if resume and ckpt_path.exists():
        st = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        start_epoch = int(st["epoch"])
        best_val = float(st.get("best_val_loss", float("inf")))
        last_val_metrics = dict(st.get("val_metrics", {}))
        active_context = st.get("active_context", active_context)
        fallback_to_hybrid = bool(st.get("fallback_to_hybrid", False))
        fallback_reason = st.get("fallback_reason")

    eff_bs = ft_cfg.micro_batch * ft_cfg.grad_accum
    steps_per_epoch = max(1, math.ceil(len(train_samples) / eff_bs))
    total_opt_steps = steps_per_epoch * ft_cfg.epochs
    warmup_steps = int(round(total_opt_steps * ft_cfg.warmup_frac))
    rng = np.random.default_rng(ft_cfg.seed)
    global_step = start_epoch * steps_per_epoch

    for epoch in range(start_epoch, ft_cfg.epochs):
        if check_resources and resources.in_blackout(now_fn(), res_cfg.train_blackout_et):
            _save_ckpt(
                ckpt_path,
                {
                    "epoch": epoch,
                    "best_val_loss": best_val,
                    "val_metrics": last_val_metrics,
                    "active_context": active_context,
                    "fallback_to_hybrid": fallback_to_hybrid,
                    "fallback_reason": fallback_reason,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                },
            )
            return FineTuneResult(
                status="paused_blackout",
                epoch=epoch,
                total_epochs=ft_cfg.epochs,
                active_context=active_context,
                fallback_to_hybrid=fallback_to_hybrid,
                fallback_reason=fallback_reason,
                best_val_loss=best_val,
                val_metrics=last_val_metrics,
                ckpt_path=ckpt_path,
                best_ckpt_path=best_path,
                history_path=history_path,
            )

        model.train()
        order = rng.permutation(len(train_samples)).tolist()
        opt.zero_grad(set_to_none=True)
        accum_count = 0
        acc_dtype = torch.float32 if dev.type == "mps" else torch.float64
        epoch_loss = torch.zeros((), dtype=acc_dtype, device=dev)
        n_micro = 0
        t_ep = time.perf_counter()

        for start in range(0, len(order), ft_cfg.micro_batch):
            idxs = order[start : start + ft_cfg.micro_batch]
            batch = collate_finetune([train_samples[i] for i in idxs], pad_id=pad_id).to(dev)
            t_micro = time.perf_counter()
            try:
                if use_bf16:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lang_out, delta_out = model(
                            batch.text_ids,
                            batch.asset_values,
                            batch.market_values,
                            mentioned_mask=batch.mentioned_mask,
                            text_mask=batch.text_mask,
                            context=active_context,
                        )
                        l_lang, _ = language_loss(lang_out, batch.lang_targets)
                        l_delta = delta_loss(
                            delta_out,
                            batch.asset_delta_target,
                            batch.market_delta_target,
                            huber_delta=spec.heads.huber_delta,
                        )
                        loss = (
                            ft_cfg.lang_loss_weight * l_lang
                            + ft_cfg.delta_loss_weight * l_delta
                        ) / ft_cfg.grad_accum
                else:
                    lang_out, delta_out = model(
                        batch.text_ids,
                        batch.asset_values,
                        batch.market_values,
                        mentioned_mask=batch.mentioned_mask,
                        text_mask=batch.text_mask,
                        context=active_context,
                    )
                    l_lang, _ = language_loss(lang_out, batch.lang_targets)
                    l_delta = delta_loss(
                        delta_out,
                        batch.asset_delta_target,
                        batch.market_delta_target,
                        huber_delta=spec.heads.huber_delta,
                    )
                    loss = (
                        ft_cfg.lang_loss_weight * l_lang + ft_cfg.delta_loss_weight * l_delta
                    ) / ft_cfg.grad_accum
                loss.backward()
            except torch.OutOfMemoryError:
                if active_context != "full":
                    raise
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                active_context = "hybrid"
                fallback_to_hybrid = True
                fallback_reason = "oom_in_full_context"
                opt.zero_grad(set_to_none=True)
                accum_count = 0
                continue

            micro_s = time.perf_counter() - t_micro
            if active_context == "full" and n_micro == 0:
                proj_h = (
                    micro_s
                    * math.ceil(len(train_samples) / ft_cfg.micro_batch)
                    * ft_cfg.epochs
                    / 3600.0
                )
                if proj_h > max_finetune_hours:
                    active_context = "hybrid"
                    fallback_to_hybrid = True
                    fallback_reason = f"projected_{proj_h:.1f}h_over_{max_finetune_hours:.1f}h"

            epoch_loss += loss.detach().to(acc_dtype) * ft_cfg.grad_accum
            n_micro += 1
            accum_count += 1
            is_end = start + ft_cfg.micro_batch >= len(order)
            if accum_count >= ft_cfg.grad_accum or is_end:
                lr = cosine_lr(
                    global_step, total_opt_steps, ft_cfg.lr, ft_cfg.min_lr, warmup_steps
                )
                for pg in opt.param_groups:
                    pg["lr"] = lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), ft_cfg.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                accum_count = 0
                global_step += 1
                if global_step % 100 == 0 or global_step == 1:
                    ep_steps = global_step - epoch * steps_per_epoch
                    elapsed = time.perf_counter() - t_ep
                    s_per_step = elapsed / max(1, ep_steps)
                    rem_h = s_per_step * max(0, total_opt_steps - global_step) / 3600.0
                    avg_l = float(epoch_loss.item()) / max(1, n_micro)
                    print(
                        f"ft ep={epoch + 1}/{ft_cfg.epochs} step={global_step}/{total_opt_steps} "
                        f"loss={avg_l:.4f} lr={lr:.2e} {s_per_step:.2f}s/step eta={rem_h:.2f}h",
                        flush=True,
                    )

        val_metrics = evaluate_finetune(
            model,
            val_samples,
            micro_batch=ft_cfg.micro_batch,
            huber_delta=spec.heads.huber_delta,
            lang_weight=ft_cfg.lang_loss_weight,
            delta_weight=ft_cfg.delta_loss_weight,
            context=active_context,
            pad_id=pad_id,
            dev=dev,
            use_bf16=use_bf16,
        )
        last_val_metrics = val_metrics
        train_avg = float(epoch_loss.item()) / max(1, n_micro)
        ep_done = epoch + 1
        _append_history(
            history_path,
            {
                "epoch": ep_done,
                "train_loss": round(train_avg, 6),
                "context": active_context,
                "epoch_s": round(time.perf_counter() - t_ep, 2),
                **{f"val_{k}": round(v, 6) for k, v in val_metrics.items()},
                "ts": now_fn().isoformat(),
            },
        )

        payload = {
            "epoch": ep_done,
            "best_val_loss": min(best_val, val_metrics["total_loss"]),
            "val_metrics": val_metrics,
            "active_context": active_context,
            "fallback_to_hybrid": fallback_to_hybrid,
            "fallback_reason": fallback_reason,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
        }
        if val_metrics["total_loss"] < best_val:
            best_val = val_metrics["total_loss"]
            _save_ckpt(best_path, payload)
        _save_ckpt(ckpt_path, payload)

    return FineTuneResult(
        status="completed",
        epoch=ft_cfg.epochs,
        total_epochs=ft_cfg.epochs,
        active_context=active_context,
        fallback_to_hybrid=fallback_to_hybrid,
        fallback_reason=fallback_reason,
        best_val_loss=best_val,
        val_metrics=last_val_metrics,
        ckpt_path=ckpt_path,
        best_ckpt_path=best_path,
        history_path=history_path,
    )


# ---------------------------------------------------------------- Stage B2: 1-pass text-only expert
@dataclass(frozen=True)
class TextOnlySample:
    """Lightweight 1-pass text-only training sample for ``DigestExpert`` (no numeric panels)."""

    article_id: int
    released_at: datetime
    known_at: datetime
    text_ids: list[int]
    tickers_target: np.ndarray     # (A,) float32
    keywords_target: np.ndarray    # (K,) float32
    sentiment_target: int
    event_target: int


@dataclass(frozen=True)
class TextOnlyBatch:
    text_ids: Tensor
    text_mask: Tensor
    lang_targets: LanguageTargets

    def to(self, device: torch.device, *, non_blocking: bool = False) -> TextOnlyBatch:
        return TextOnlyBatch(
            text_ids=self.text_ids.to(device, non_blocking=non_blocking),
            text_mask=self.text_mask.to(device, non_blocking=non_blocking),
            lang_targets=LanguageTargets(
                tickers=self.lang_targets.tickers.to(device, non_blocking=non_blocking),
                keywords=self.lang_targets.keywords.to(device, non_blocking=non_blocking),
                sentiment=self.lang_targets.sentiment.to(device, non_blocking=non_blocking),
                event=self.lang_targets.event.to(device, non_blocking=non_blocking),
            ),
        )


def collate_text_only(samples: Sequence[TextOnlySample], *, pad_id: int = 0) -> TextOnlyBatch:
    if not samples:
        raise ValueError("collate_text_only requires at least one sample")
    b = len(samples)
    max_t = max(max(1, len(s.text_ids)) for s in samples)
    ids = np.full((b, max_t), pad_id, dtype=np.int64)
    mask = np.zeros((b, max_t), dtype=bool)
    for i, s in enumerate(samples):
        n_tok = len(s.text_ids)
        if n_tok > 0:
            ids[i, :n_tok] = s.text_ids
            mask[i, :n_tok] = True
    tickers = np.stack([s.tickers_target for s in samples], axis=0).astype(np.float32, copy=False)
    keywords = np.stack([s.keywords_target for s in samples], axis=0).astype(np.float32, copy=False)
    sentiment = np.asarray([s.sentiment_target for s in samples], dtype=np.int64)
    event = np.asarray([s.event_target for s in samples], dtype=np.int64)
    return TextOnlyBatch(
        text_ids=torch.from_numpy(ids),
        text_mask=torch.from_numpy(mask),
        lang_targets=LanguageTargets(
            tickers=torch.from_numpy(tickers),
            keywords=torch.from_numpy(keywords),
            sentiment=torch.from_numpy(sentiment),
            event=torch.from_numpy(event),
        ),
    )


@torch.no_grad()
def evaluate_digest_expert(
    model: DigestExpert,
    samples: Sequence[TextOnlySample],
    *,
    micro_batch: int,
    pad_id: int,
    dev: torch.device,
    use_bf16: bool,
) -> dict[str, float]:
    """Compute per-head validation losses and accuracies for a 1-pass ``DigestExpert``."""
    was_training = model.training
    model.eval()
    acc_dtype = torch.float32 if dev.type == "mps" else torch.float64
    totals: dict[str, Tensor] = {
        "tickers_bce": torch.zeros((), dtype=acc_dtype, device=dev),
        "keywords_bce": torch.zeros((), dtype=acc_dtype, device=dev),
        "sentiment_ce": torch.zeros((), dtype=acc_dtype, device=dev),
        "event_ce": torch.zeros((), dtype=acc_dtype, device=dev),
        "total_loss": torch.zeros((), dtype=acc_dtype, device=dev),
    }
    sent_correct = torch.zeros((), dtype=torch.int64, device=dev)
    ev_correct = torch.zeros((), dtype=torch.int64, device=dev)
    n_items = 0
    n_batches = 0

    for start in range(0, len(samples), micro_batch):
        batch = collate_text_only(samples[start : start + micro_batch], pad_id=pad_id).to(
            dev, non_blocking=(dev.type == "cuda")
        )
        if use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lang_out = model.language_pass(batch.text_ids, text_mask=batch.text_mask)
        else:
            lang_out = model.language_pass(batch.text_ids, text_mask=batch.text_mask)
        l_lang, parts = language_loss(lang_out, batch.lang_targets)

        totals["tickers_bce"] += parts["tickers"].detach().to(acc_dtype)
        totals["keywords_bce"] += parts["keywords"].detach().to(acc_dtype)
        totals["sentiment_ce"] += parts["sentiment"].detach().to(acc_dtype)
        totals["event_ce"] += parts["event"].detach().to(acc_dtype)
        totals["total_loss"] += l_lang.detach().to(acc_dtype)

        sent_correct += (lang_out.sentiment.argmax(dim=-1) == batch.lang_targets.sentiment).sum()
        ev_correct += (lang_out.event.argmax(dim=-1) == batch.lang_targets.event).sum()
        n_items += batch.text_ids.shape[0]
        n_batches += 1

    if was_training:
        model.train()
    denom = max(1, n_batches)
    out = {k: float(v.item()) / denom for k, v in totals.items()}
    out["sentiment_acc"] = int(sent_correct.item()) / max(1, n_items)
    out["event_acc"] = int(ev_correct.item()) / max(1, n_items)
    return out


def finetune_digest_expert(
    spec: DigestLlmSpec,
    ft_cfg: LlmFinetuneCfg,
    res_cfg: ResourcesCfg,
    train_samples: Sequence[TextOnlySample],
    val_samples: Sequence[TextOnlySample],
    *,
    ckpt_dir: Path,
    expert_name: str = "stock",
    pretrain_ckpt: Path | None = None,
    pad_id: int = 0,
    gpu: int | None = 0,
    compile_mode: str = "off",
    micro_batch_override: int | None = None,
    grad_accum_override: int | None = None,
    resume: bool = True,
    check_resources: bool = True,
    check_start_ram: bool = True,
    now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
    free_ram: int | None = None,
) -> FineTuneResult:
    """Fine-tune one 1-pass text-only ``DigestExpert`` from the pretrained trunk checkpoint."""
    if not train_samples or not val_samples:
        raise ValueError("finetune_digest_expert requires non-empty train_samples and val_samples")
    if check_resources and check_start_ram:
        resources.check_start(res_cfg, now_fn(), free_ram=free_ram)
    elif check_resources and resources.in_blackout(now_fn(), res_cfg.train_blackout_et):
        raise resources.ResourceError("training blackout (evening builds)")

    plan = dev_mod.detect(gpu, compile_mode)
    dev = torch.device(plan.device)
    use_bf16 = plan.autocast == "bfloat16"

    mb = max(1, int(micro_batch_override or ft_cfg.micro_batch))
    ga = max(1, int(grad_accum_override or ft_cfg.grad_accum))

    torch.manual_seed(ft_cfg.seed)
    model = DigestExpert(spec).to(dev)
    if pretrain_ckpt is not None and pretrain_ckpt.exists():
        pt = torch.load(pretrain_ckpt, map_location=dev, weights_only=False)
        model.trunk.load_state_dict(pt["model"], strict=True)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=ft_cfg.lr,
        weight_decay=ft_cfg.weight_decay,
        fused=plan.fused_adamw,
    )

    ckpt_path = ckpt_dir / CKPT_FILE
    best_path = ckpt_dir / BEST_CKPT_FILE
    history_path = ckpt_dir / HISTORY_FILE

    start_epoch = 0
    best_val = float("inf")
    last_val_metrics: dict[str, float] = {}

    if resume and ckpt_path.exists():
        st = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        start_epoch = int(st["epoch"])
        best_val = float(st.get("best_val_loss", float("inf")))
        last_val_metrics = dict(st.get("val_metrics", {}))

    eff_bs = mb * ga
    steps_per_epoch = max(1, math.ceil(len(train_samples) / eff_bs))
    total_opt_steps = steps_per_epoch * ft_cfg.epochs
    warmup_steps = int(round(total_opt_steps * ft_cfg.warmup_frac))
    rng = np.random.default_rng(ft_cfg.seed)
    global_step = start_epoch * steps_per_epoch

    for epoch in range(start_epoch, ft_cfg.epochs):
        if check_resources and resources.in_blackout(now_fn(), res_cfg.train_blackout_et):
            _save_ckpt(
                ckpt_path,
                {
                    "epoch": epoch,
                    "best_val_loss": best_val,
                    "val_metrics": last_val_metrics,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                },
            )
            return FineTuneResult(
                status="paused_blackout",
                epoch=epoch,
                total_epochs=ft_cfg.epochs,
                active_context="hybrid",
                fallback_to_hybrid=False,
                fallback_reason=None,
                best_val_loss=best_val,
                val_metrics=last_val_metrics,
                ckpt_path=ckpt_path,
                best_ckpt_path=best_path,
                history_path=history_path,
            )

        model.train()
        order = rng.permutation(len(train_samples)).tolist()
        opt.zero_grad(set_to_none=True)
        accum_count = 0
        acc_dtype = torch.float32 if dev.type == "mps" else torch.float64
        epoch_loss = torch.zeros((), dtype=acc_dtype, device=dev)
        n_micro = 0
        t_ep = time.perf_counter()

        for start in range(0, len(order), mb):
            idxs = order[start : start + mb]
            batch = collate_text_only([train_samples[i] for i in idxs], pad_id=pad_id).to(
                dev, non_blocking=(dev.type == "cuda")
            )
            if use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lang_out = model.language_pass(batch.text_ids, text_mask=batch.text_mask)
                    l_lang, _ = language_loss(lang_out, batch.lang_targets)
                    loss = l_lang / ga
            else:
                lang_out = model.language_pass(batch.text_ids, text_mask=batch.text_mask)
                l_lang, _ = language_loss(lang_out, batch.lang_targets)
                loss = l_lang / ga
            loss.backward()

            epoch_loss += loss.detach().to(acc_dtype) * ga
            n_micro += 1
            accum_count += 1
            is_end = start + mb >= len(order)
            if accum_count >= ga or is_end:
                lr = cosine_lr(
                    global_step, total_opt_steps, ft_cfg.lr, ft_cfg.min_lr, warmup_steps
                )
                for pg in opt.param_groups:
                    pg["lr"] = lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), ft_cfg.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                accum_count = 0
                global_step += 1
                if global_step % 100 == 0 or global_step == 1:
                    ep_steps = global_step - epoch * steps_per_epoch
                    elapsed = time.perf_counter() - t_ep
                    s_per_step = elapsed / max(1, ep_steps)
                    rem_m = s_per_step * max(0, total_opt_steps - global_step) / 60.0
                    avg_l = float(epoch_loss.item()) / max(1, n_micro)
                    print(
                        f"moe[{expert_name}] ep={epoch + 1}/{ft_cfg.epochs} "
                        f"step={global_step}/{total_opt_steps} loss={avg_l:.4f} "
                        f"lr={lr:.2e} {s_per_step:.2f}s/step eta={rem_m:.1f}m",
                        flush=True,
                    )

        val_metrics = evaluate_digest_expert(
            model,
            val_samples,
            micro_batch=mb,
            pad_id=pad_id,
            dev=dev,
            use_bf16=use_bf16,
        )
        last_val_metrics = val_metrics
        train_avg = float(epoch_loss.item()) / max(1, n_micro)
        ep_done = epoch + 1
        _append_history(
            history_path,
            {
                "expert": expert_name,
                "epoch": ep_done,
                "train_loss": round(train_avg, 6),
                "epoch_s": round(time.perf_counter() - t_ep, 2),
                **{f"val_{k}": round(v, 6) for k, v in val_metrics.items()},
                "ts": now_fn().isoformat(),
            },
        )
        print(
            f"moe[{expert_name}] ep={ep_done}/{ft_cfg.epochs} done "
            f"train={train_avg:.4f} val={val_metrics['total_loss']:.4f} "
            f"sent_acc={val_metrics['sentiment_acc']:.3f} ev_acc={val_metrics['event_acc']:.3f}",
            flush=True,
        )

        payload = {
            "epoch": ep_done,
            "best_val_loss": min(best_val, val_metrics["total_loss"]),
            "val_metrics": val_metrics,
            "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "optimizer": opt.state_dict(),
        }
        if val_metrics["total_loss"] < best_val:
            best_val = val_metrics["total_loss"]
            _save_ckpt(best_path, payload)
        _save_ckpt(ckpt_path, payload)

    return FineTuneResult(
        status="completed",
        epoch=ft_cfg.epochs,
        total_epochs=ft_cfg.epochs,
        active_context="hybrid",
        fallback_to_hybrid=False,
        fallback_reason=None,
        best_val_loss=best_val,
        val_metrics=last_val_metrics,
        ckpt_path=ckpt_path,
        best_ckpt_path=best_path,
        history_path=history_path,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--no-guard", action="store_true")
    args = ap.parse_args(argv)

    settings = config.load()
    models_cfg = settings.config.models
    llm_cfg = models_cfg.llm
    slot = models_cfg.for_slot("llm")
    spec = TrunkSpec.from_cfg(
        llm_cfg,
        models_cfg.tokenizer.vocab,
        dropout=slot.dropout,
        checkpointing=True,
    )
    steps = args.max_steps if args.max_steps is not None else total_steps_for(llm_cfg)
    res = pretrain_lm(
        spec,
        llm_cfg.pretrain,
        models_cfg.resources,
        corpus_dir=args.corpus or Path(llm_cfg.pretrain.corpus_dir),
        ckpt_dir=args.ckpt or Path(llm_cfg.pretrain.ckpt_dir),
        ctx=llm_cfg.pretrain_ctx,
        total_steps=steps,
        gpu=slot.gpu,
        compile_mode=slot.compile,
        resume=not args.no_resume,
        check_resources=not args.no_guard,
    )
    print(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
