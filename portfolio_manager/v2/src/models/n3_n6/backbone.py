"""Shared causal LLM backbone + 4 LoRA adapters for Models N3, N4, N5, N6.

Two modes:
- ``mode="tiny_cpu"``: Lightweight pure-PyTorch causal Transformer decoder with real
  multi-adapter LoRA low-rank layers (``A @ B``) sharing ONE frozen base model across
  N3, N4, N5, and N6. Runs strictly on CPU with zero network downloads.
- ``mode="hf_4bit"``: Production 4B-9B HuggingFace causal LM loaded with 4-bit NF4
  quantization + ``peft`` multi-adapter LoRA. Strictly guarded behind
  ``src.lock.require_data_gate()`` so Wave 1 never downloads weights or touches GPUs.
"""

from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.lock import require_data_gate

ADAPTER_NAMES: tuple[str, ...] = ("N3", "N4", "N5", "N6")


@dataclass
class BackboneConfig:
    mode: str = "tiny_cpu"
    vocab_size: int = 1024
    max_seq_len: int = 96
    d_model: int = 32
    n_heads: int = 2
    n_layers: int = 2
    d_ff: int = 64
    dropout: float = 0.0
    lora_rank: int = 4
    lora_alpha: float = 8.0
    lora_dropout: float = 0.0
    tiny_target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2")
    hf_backbone: str = "Qwen/Qwen3-8B"
    bnb_quant_type: str = "nf4"
    bnb_double_quant: bool = True
    bnb_compute_dtype: str = "bfloat16"
    hf_target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    @classmethod
    def from_yaml_dict(cls, cfg: dict[str, Any]) -> "BackboneConfig":
        arch = cfg.get("architecture", {})
        mode = str(cfg.get("mode", arch.get("mode", "tiny_cpu"))).lower()
        if mode not in ("tiny_cpu", "hf_4bit"):
            raise ValueError(f"Unsupported n3_n6 mode '{mode}'. Expected 'tiny_cpu' or 'hf_4bit'.")
        return cls(
            mode=mode,
            vocab_size=int(arch.get("vocab_size", 1024)),
            max_seq_len=int(arch.get("max_seq_len", 96)),
            d_model=int(arch.get("d_model", 32)),
            n_heads=int(arch.get("n_heads", 2)),
            n_layers=int(arch.get("n_layers", 2)),
            d_ff=int(arch.get("d_ff", 64)),
            dropout=float(arch.get("dropout", 0.0)),
            lora_rank=int(arch.get("lora_rank", 4)),
            lora_alpha=float(arch.get("lora_alpha", 8.0)),
            lora_dropout=float(arch.get("lora_dropout", 0.0)),
            tiny_target_modules=tuple(
                str(m) for m in arch.get("tiny_target_modules", ("q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2"))
            ),
            hf_backbone=str(arch.get("hf_backbone", "Qwen/Qwen3-8B")),
            bnb_quant_type=str(arch.get("bnb_quant_type", "nf4")),
            bnb_double_quant=bool(arch.get("bnb_double_quant", True)),
            bnb_compute_dtype=str(arch.get("bnb_compute_dtype", "bfloat16")),
            hf_target_modules=tuple(
                str(m)
                for m in arch.get(
                    "hf_target_modules",
                    ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
                )
            ),
        )


class LoRALinear(nn.Module):
    """Frozen shared base Linear wrapped with named trainable LoRA adapters (``delta = (x @ A^T @ B^T) * alpha/r``)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        rank: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.0,
        adapter_names: tuple[str, ...] = ADAPTER_NAMES,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {rank}.")
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.base = nn.Linear(in_features, out_features, bias=bias)
        for p in self.base.parameters():
            p.requires_grad = False

        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        for name in adapter_names:
            self.add_adapter(name)

    def add_adapter(self, adapter_name: str) -> None:
        if adapter_name in self.lora_A:
            return
        param_a = nn.Parameter(torch.empty(self.rank, self.in_features))
        param_b = nn.Parameter(torch.zeros(self.out_features, self.rank))
        nn.init.kaiming_uniform_(param_a, a=math.sqrt(5))
        self.lora_A[adapter_name] = param_a
        self.lora_B[adapter_name] = param_b

    def forward(self, x: torch.Tensor, adapter_name: str) -> torch.Tensor:
        base_out = self.base(x)
        if adapter_name not in self.lora_A:
            raise KeyError(f"Unknown LoRA adapter '{adapter_name}'. Available: {list(self.lora_A.keys())}")
        a_mat = self.lora_A[adapter_name]
        b_mat = self.lora_B[adapter_name]
        delta = F.linear(F.linear(self.dropout(x), a_mat), b_mat) * self.scaling
        return base_out + delta


class CausalSelfAttentionLoRA(nn.Module):
    """Multi-head causal self-attention with shared frozen weights + per-task LoRA projections."""

    def __init__(self, cfg: BackboneConfig, adapter_names: tuple[str, ...] = ADAPTER_NAMES) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model ({cfg.d_model}) must be divisible by n_heads ({cfg.n_heads}).")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.attn_drop = nn.Dropout(cfg.dropout)

        def _make_proj(name: str) -> nn.Module:
            if name in cfg.tiny_target_modules:
                return LoRALinear(
                    cfg.d_model,
                    cfg.d_model,
                    bias=False,
                    rank=cfg.lora_rank,
                    alpha=cfg.lora_alpha,
                    dropout=cfg.lora_dropout,
                    adapter_names=adapter_names,
                )
            lin = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            for p in lin.parameters():
                p.requires_grad = False
            return lin

        self.q_proj = _make_proj("q_proj")
        self.k_proj = _make_proj("k_proj")
        self.v_proj = _make_proj("v_proj")
        self.o_proj = _make_proj("o_proj")

    @staticmethod
    def _apply_proj(proj: nn.Module, x: torch.Tensor, adapter_name: str) -> torch.Tensor:
        if isinstance(proj, LoRALinear):
            return proj(x, adapter_name)
        return proj(x)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
        adapter_name: str,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        q = self._apply_proj(self.q_proj, x, adapter_name).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self._apply_proj(self.k_proj, x, adapter_name).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self._apply_proj(self.v_proj, x, adapter_name).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Strictly causal mask: position t cannot attend to t' > t
        causal = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), -1e9)

        # Mask padded key positions (ensure position 0 is always valid to prevent NaN softmax)
        valid_keys = attention_mask.to(dtype=torch.bool).clone()
        valid_keys[:, 0] = True
        scores = scores.masked_fill(~valid_keys.unsqueeze(1).unsqueeze(2), -1e9)

        probs = torch.softmax(scores, dim=-1)
        probs = self.attn_drop(probs)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self._apply_proj(self.o_proj, ctx, adapter_name)


class CausalTransformerBlockLoRA(nn.Module):
    """Pre-norm causal Transformer block with shared frozen base + multi-adapter LoRA."""

    def __init__(self, cfg: BackboneConfig, adapter_names: tuple[str, ...] = ADAPTER_NAMES) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        for p in self.ln1.parameters():
            p.requires_grad = False
        for p in self.ln2.parameters():
            p.requires_grad = False

        self.attn = CausalSelfAttentionLoRA(cfg, adapter_names=adapter_names)

        def _make_ff(name: str, d_in: int, d_out: int) -> nn.Module:
            if name in cfg.tiny_target_modules:
                return LoRALinear(
                    d_in,
                    d_out,
                    bias=True,
                    rank=cfg.lora_rank,
                    alpha=cfg.lora_alpha,
                    dropout=cfg.lora_dropout,
                    adapter_names=adapter_names,
                )
            lin = nn.Linear(d_in, d_out, bias=True)
            for p in lin.parameters():
                p.requires_grad = False
            return lin

        self.fc1 = _make_ff("fc1", cfg.d_model, cfg.d_ff)
        self.fc2 = _make_ff("fc2", cfg.d_ff, cfg.d_model)
        self.resid_drop = nn.Dropout(cfg.dropout)

    @staticmethod
    def _apply_proj(proj: nn.Module, x: torch.Tensor, adapter_name: str) -> torch.Tensor:
        if isinstance(proj, LoRALinear):
            return proj(x, adapter_name)
        return proj(x)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
        adapter_name: str,
    ) -> torch.Tensor:
        x = x + self.resid_drop(self.attn(self.ln1(x), attention_mask, adapter_name))
        h = F.gelu(self._apply_proj(self.fc1, self.ln2(x), adapter_name))
        x = x + self.resid_drop(self._apply_proj(self.fc2, h, adapter_name))
        return x


class TinyCausalTransformerBackbone(nn.Module):
    """CPU-friendly causal Transformer backbone with ONE frozen base and 4 LoRA adapters."""

    def __init__(self, cfg: BackboneConfig, adapter_names: tuple[str, ...] = ADAPTER_NAMES) -> None:
        super().__init__()
        self.cfg = cfg
        self.adapter_names = tuple(adapter_names)
        self.hidden_size = cfg.d_model

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(
            [CausalTransformerBlockLoRA(cfg, adapter_names=self.adapter_names) for _ in range(cfg.n_layers)]
        )
        self.out_norm = nn.LayerNorm(cfg.d_model)

        self.freeze_base()

    def freeze_base(self) -> None:
        """Freeze every non-LoRA parameter so all 4 tasks share an immutable base."""
        for name, param in self.named_parameters():
            if "lora_A." in name or "lora_B." in name:
                continue
            param.requires_grad = False

    def activate_adapter(self, adapter_name: str) -> None:
        """Enable gradients strictly for ``adapter_name``; keep base & other adapters frozen."""
        if adapter_name not in self.adapter_names:
            raise KeyError(f"Unknown adapter '{adapter_name}'. Available: {self.adapter_names}")
        for name, param in self.named_parameters():
            if f"lora_A.{adapter_name}" in name or f"lora_B.{adapter_name}" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

    def get_adapter_parameters(self, adapter_name: str) -> list[nn.Parameter]:
        return [
            p
            for name, p in self.named_parameters()
            if f"lora_A.{adapter_name}" in name or f"lora_B.{adapter_name}" in name
        ]

    def get_adapter_state_dict(self, adapter_name: str) -> dict[str, torch.Tensor]:
        return {
            name: param.detach().cpu().clone()
            for name, param in self.named_parameters()
            if f"lora_A.{adapter_name}" in name or f"lora_B.{adapter_name}" in name
        }

    def load_adapter_state_dict(self, adapter_name: str, state: dict[str, torch.Tensor]) -> None:
        own = dict(self.named_parameters())
        expected_keys = {
            name
            for name in own
            if f"lora_A.{adapter_name}" in name or f"lora_B.{adapter_name}" in name
        }
        missing = expected_keys - set(state.keys())
        if missing:
            raise KeyError(f"Missing LoRA parameters for adapter '{adapter_name}': {sorted(missing)}")
        with torch.no_grad():
            for k in expected_keys:
                own[k].copy_(state[k].to(device=own[k].device, dtype=own[k].dtype))

    def get_base_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            name: param.detach().cpu().clone()
            for name, param in self.state_dict().items()
            if "lora_A." not in name and "lora_B." not in name
        }

    def load_base_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        own = self.state_dict()
        with torch.no_grad():
            for name, tensor in state.items():
                if name in own and "lora_A." not in name and "lora_B." not in name:
                    own[name].copy_(tensor.to(device=own[name].device, dtype=own[name].dtype))

    def count_base_parameters(self) -> int:
        return int(
            sum(
                p.numel()
                for name, p in self.named_parameters()
                if "lora_A." not in name and "lora_B." not in name
            )
        )

    def count_adapter_parameters(self, adapter_name: str) -> int:
        return int(sum(p.numel() for p in self.get_adapter_parameters(adapter_name)))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        adapter_name: str,
    ) -> torch.Tensor:
        """Return causal Transformer output hidden states ``(B, T, d_model)``."""
        bsz, seq_len = input_ids.shape
        if seq_len > self.cfg.max_seq_len:
            input_ids = input_ids[:, : self.cfg.max_seq_len]
            attention_mask = attention_mask[:, : self.cfg.max_seq_len]
            seq_len = self.cfg.max_seq_len

        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.tok_emb(input_ids.clamp(0, self.cfg.vocab_size - 1)) + self.pos_emb(pos_ids)
        x = self.emb_drop(x)
        for blk in self.blocks:
            x = blk(x, attention_mask, adapter_name)
        return self.out_norm(x)


def load_hf_4bit_backbone(
    cfg: BackboneConfig,
    *,
    gate_path: Path | None = None,
    device_map: str = "auto",
    adapter_names: tuple[str, ...] = ADAPTER_NAMES,
) -> "HF4BitLoRABackbone":
    """Load production 4B-9B 4-bit quantized HF causal LM + 4 peft LoRA adapters.

    Strictly calls ``require_data_gate()`` first so Wave 1 never downloads weights or touches GPUs.
    """
    require_data_gate(gate_path=gate_path)
    return HF4BitLoRABackbone(cfg, device_map=device_map, adapter_names=adapter_names)


class HF4BitLoRABackbone(nn.Module):
    """Production 4B-9B HF causal LM with 4-bit NF4 quantization and 4 peft LoRA adapters."""

    def __init__(
        self,
        cfg: BackboneConfig,
        *,
        device_map: str = "auto",
        adapter_names: tuple[str, ...] = ADAPTER_NAMES,
        gate_path: Path | None = None,
    ) -> None:
        require_data_gate(gate_path=gate_path)
        super().__init__()
        self.cfg = cfg
        self.adapter_names = tuple(adapter_names)

        try:
            import bitsandbytes  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "bitsandbytes is required for mode='hf_4bit' production training (4-bit NF4 quantization). "
                "Install it in the conda 'ai' environment after Dom signs reports/data_gate.json."
            ) from exc

        os.environ.setdefault("USE_HUB_KERNELS", "0")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

        compute_dtype = getattr(torch, cfg.bnb_compute_dtype, torch.bfloat16)
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.bnb_quant_type,
            bnb_4bit_use_double_quant=cfg.bnb_double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(cfg.hf_backbone, local_files_only=True)
        except OSError:
            self.tokenizer = AutoTokenizer.from_pretrained(cfg.hf_backbone)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        try:
            base = AutoModel.from_pretrained(
                cfg.hf_backbone,
                quantization_config=bnb_cfg,
                device_map=device_map,
                use_kernels=False,
                local_files_only=True,
            )
        except OSError:
            base = AutoModel.from_pretrained(
                cfg.hf_backbone,
                quantization_config=bnb_cfg,
                device_map=device_map,
                use_kernels=False,
            )
        if hasattr(base, "set_use_kernels"):
            base.set_use_kernels(False)
        base = prepare_model_for_kbit_training(base)

        lora_cfg = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            target_modules=list(cfg.hf_target_modules),
            task_type=TaskType.FEATURE_EXTRACTION,
        )
        self.model = get_peft_model(base, lora_cfg, adapter_name=self.adapter_names[0])
        for name in self.adapter_names[1:]:
            self.model.add_adapter(name, lora_cfg)
        self.hidden_size = int(getattr(self.model.config, "hidden_size"))

    def activate_adapter(self, adapter_name: str) -> None:
        if adapter_name not in self.adapter_names:
            raise KeyError(f"Unknown adapter '{adapter_name}'. Available: {self.adapter_names}")
        self.model.set_adapter(adapter_name)
        for name, param in self.model.named_parameters():
            is_active = f"lora_A.{adapter_name}" in name or f"lora_B.{adapter_name}" in name
            param.requires_grad = is_active

    def get_adapter_parameters(self, adapter_name: str) -> list[nn.Parameter]:
        return [
            p
            for name, p in self.model.named_parameters()
            if f"lora_A.{adapter_name}" in name or f"lora_B.{adapter_name}" in name
        ]

    def get_adapter_state_dict(self, adapter_name: str) -> dict[str, torch.Tensor]:
        return {
            name: param.detach().cpu().clone()
            for name, param in self.model.named_parameters()
            if f"lora_A.{adapter_name}" in name or f"lora_B.{adapter_name}" in name
        }

    def load_adapter_state_dict(self, adapter_name: str, state: dict[str, torch.Tensor]) -> None:
        own = dict(self.model.named_parameters())
        with torch.no_grad():
            for k, v in state.items():
                if k in own:
                    own[k].copy_(v.to(device=own[k].device, dtype=own[k].dtype))

    def get_base_state_dict(self) -> dict[str, torch.Tensor]:
        raise NotImplementedError("4-bit quantized base weights are reloaded from hf_backbone identifier.")

    def load_base_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        raise NotImplementedError("4-bit quantized base weights are reloaded from hf_backbone identifier.")

    def count_base_parameters(self) -> int:
        return int(sum(p.numel() for n, p in self.model.named_parameters() if "lora_" not in n))

    def count_adapter_parameters(self, adapter_name: str) -> int:
        return int(sum(p.numel() for p in self.get_adapter_parameters(adapter_name)))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        adapter_name: str,
    ) -> torch.Tensor:
        self.model.set_adapter(adapter_name)
        valid = attention_mask.to(dtype=torch.long).clone()
        valid[:, 0] = 1
        outputs = self.model(input_ids=input_ids, attention_mask=valid)
        return outputs.last_hidden_state


def build_shared_backbone(
    cfg: dict[str, Any],
    *,
    gate_path: Path | None = None,
    device_map: str = "auto",
) -> TinyCausalTransformerBackbone | HF4BitLoRABackbone:
    """Create ONE shared backbone for N3-N6 according to ``cfg['mode']``."""
    b_cfg = BackboneConfig.from_yaml_dict(copy.deepcopy(cfg))
    if b_cfg.mode == "tiny_cpu":
        return TinyCausalTransformerBackbone(b_cfg, adapter_names=ADAPTER_NAMES)
    return load_hf_4bit_backbone(b_cfg, gate_path=gate_path, device_map=device_map, adapter_names=ADAPTER_NAMES)
