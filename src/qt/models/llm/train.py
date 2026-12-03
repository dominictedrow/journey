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
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from qt.common import config
from qt.common.config import LlmCfg, LlmPretrainCfg, ResourcesCfg
from qt.models.llm.heads import lm_loss
from qt.models.llm.trunk import DecoderTrunk, TrunkSpec
from qt.models.train import device as dev_mod
from qt.models.train import memmap, resources

CKPT_FILE = "latest.pt"
HISTORY_FILE = "history.jsonl"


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
    losses: list[float] = []
    for _ in range(batches):
        x, y = loader.next_batch(micro_batch, dev)
        if use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lm_loss(model.forward_lm(x), y)
        else:
            loss = lm_loss(model.forward_lm(x), y)
        losses.append(float(loss.item()))
    if was_training:
        model.train()
    return float(sum(losses) / max(1, len(losses)))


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
        accum_loss = 0.0
        for _ in range(pre_cfg.grad_accum):
            x, y = train_loader.next_batch(pre_cfg.micro_batch, dev)
            if use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = lm_loss(model.forward_lm(x), y) / pre_cfg.grad_accum
            else:
                loss = lm_loss(model.forward_lm(x), y) / pre_cfg.grad_accum
            loss.backward()
            accum_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), pre_cfg.grad_clip)
        opt.step()
        last_train = accum_loss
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
