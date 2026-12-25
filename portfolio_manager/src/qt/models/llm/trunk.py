"""Decoder-only LLM trunk (doc 08 §6.1, D-071, D-072).

Ported from Dom's nano-gpt_manual style: pre-norm, tied input/output embeddings, 4d FFN with
configurable activation (default ReLU) and Kaiming normal init on the FFN layers, PyTorch default
init on attention and embeddings, RoPE positional encoding (works at both 2k pretrain and 72k
full context without a 72k position table), SDPA causal attention, optional per-block gradient
checkpointing, and optional Attention Residuals behind ``attn_residuals``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from qt.common.config import LlmCfg

Activation = Literal["relu", "gelu", "swiglu"]


@dataclass(frozen=True)
class TrunkSpec:
    vocab_size: int
    layers: int
    heads: int
    d: int
    activation: Activation = "relu"
    attn_residuals: bool = False
    dropout: float = 0.0
    checkpointing: bool = False
    rope_base: float = 10_000.0

    def __post_init__(self) -> None:
        if self.d % self.heads != 0:
            raise ValueError(f"d ({self.d}) must be divisible by heads ({self.heads})")
        if (self.d // self.heads) % 2 != 0:
            raise ValueError(f"head_dim ({self.d // self.heads}) must be even for RoPE")

    @classmethod
    def from_cfg(
        cls,
        cfg: LlmCfg,
        vocab_size: int,
        *,
        dropout: float = 0.0,
        checkpointing: bool = False,
    ) -> TrunkSpec:
        return cls(
            vocab_size=vocab_size,
            layers=cfg.layers,
            heads=cfg.heads,
            d=cfg.d,
            activation=cfg.activation,
            attn_residuals=cfg.attn_residuals,
            dropout=dropout,
            checkpointing=checkpointing,
        )


def _kaiming_linear(n_in: int, n_out: int) -> nn.Linear:
    lin = nn.Linear(n_in, n_out)
    nn.init.kaiming_normal_(lin.weight, mode="fan_in", nonlinearity="relu")
    nn.init.zeros_(lin.bias)
    return lin


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary embedding to ``x`` of shape ``(B, H, T, Dh)``."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class _FFN(nn.Module):
    def __init__(self, d: int, activation: Activation, dropout: float) -> None:
        super().__init__()
        self.activation = activation
        self.drop = nn.Dropout(dropout)
        if activation == "swiglu":
            hidden = max(8, (int(8 * d / 3) // 8) * 8)
            self.w1 = _kaiming_linear(d, hidden)
            self.w2 = _kaiming_linear(d, hidden)
            self.w3 = _kaiming_linear(hidden, d)
        else:
            self.w1 = _kaiming_linear(d, 4 * d)
            self.w2 = _kaiming_linear(4 * d, d)
            self.w3 = None

    def forward(self, x: Tensor) -> Tensor:
        if self.activation == "swiglu":
            assert self.w3 is not None
            return self.drop(self.w3(F.silu(self.w1(x)) * self.w2(x)))
        act = F.relu if self.activation == "relu" else F.gelu
        return self.drop(self.w2(self.drop(act(self.w1(x)))))


class _AttnResidualGate(nn.Module):
    """Attention Residuals over prior layer states (Kimi Attention Residuals, doc 08 §6.1).

    Computes a learned pseudo-query attention distribution over the stack of prior hidden states
    ``[h_0, ..., h_k]`` (normalized) to form the residual input to the next sublayer.
    """

    def __init__(self, d: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.query = nn.Parameter(torch.zeros(d))

    def forward(self, states: list[Tensor]) -> Tensor:
        # Stack: (N, B, T, d) -> keys normalized, dot with query -> softmax over N.
        stacked = torch.stack(states, dim=0)
        keys = self.norm(stacked)
        logits = torch.einsum("nbtd,d->nbt", keys, self.query)
        weights = torch.softmax(logits, dim=0).unsqueeze(-1)
        return (weights * stacked).sum(dim=0)


class DecoderBlock(nn.Module):
    def __init__(self, spec: TrunkSpec) -> None:
        super().__init__()
        self.heads = spec.heads
        self.head_dim = spec.d // spec.heads
        self.dropout = spec.dropout
        self.ln1 = nn.LayerNorm(spec.d)
        self.ln2 = nn.LayerNorm(spec.d)
        self.qkv = nn.Linear(spec.d, 3 * spec.d)
        self.proj = nn.Linear(spec.d, spec.d)
        self.resid_drop = nn.Dropout(spec.dropout)
        self.ffn = _FFN(spec.d, spec.activation, spec.dropout)

    def attn_sublayer(
        self, x: Tensor, cos: Tensor, sin: Tensor, attn_mask: Tensor | None
    ) -> Tensor:
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.ln1(x))
            .view(b, t, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        drop_p = self.dropout if self.training else 0.0
        a = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=drop_p,
            is_causal=attn_mask is None,
        )
        out = self.proj(a.transpose(1, 2).reshape(b, t, d))
        return self.resid_drop(out)

    def ffn_sublayer(self, x: Tensor) -> Tensor:
        return self.ffn(self.ln2(x))

    def forward(
        self, x: Tensor, cos: Tensor, sin: Tensor, attn_mask: Tensor | None = None
    ) -> Tensor:
        x = x + self.attn_sublayer(x, cos, sin, attn_mask)
        x = x + self.ffn_sublayer(x)
        return x


def build_causal_mask(key_valid_mask: Tensor) -> Tensor:
    """Combine a ``(B, T)`` boolean valid-token mask with a causal lower-triangular mask.

    Returns a ``(B, 1, T, T)`` boolean mask where ``True`` means attention is allowed.
    Every query is always allowed to attend to itself so padded rows never produce NaNs in softmax.
    """
    b, t = key_valid_mask.shape
    causal = torch.tril(torch.ones(t, t, dtype=torch.bool, device=key_valid_mask.device))
    # (B, 1, 1, T) & (1, 1, T, T) -> (B, 1, T, T)
    mask = causal.view(1, 1, t, t) & key_valid_mask.view(b, 1, 1, t)
    eye = torch.eye(t, dtype=torch.bool, device=key_valid_mask.device).view(1, 1, t, t)
    return mask | eye


class DecoderTrunk(nn.Module):
    """Shared decoder-only transformer trunk with tied token embeddings."""

    def __init__(self, spec: TrunkSpec) -> None:
        super().__init__()
        self.spec = spec
        self.tok_emb = nn.Embedding(spec.vocab_size, spec.d)
        # Tied embeddings: std=0.02 (nanoGPT) keeps initial lm_logits near ln(vocab) (~10.4).
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.emb_drop = nn.Dropout(spec.dropout)
        self.blocks = nn.ModuleList(DecoderBlock(spec) for _ in range(spec.layers))
        if spec.attn_residuals:
            self.attn_res_gates = nn.ModuleList(
                _AttnResidualGate(spec.d) for _ in range(2 * spec.layers)
            )
        else:
            self.attn_res_gates = None
        self.ln_f = nn.LayerNorm(spec.d)

        head_dim = spec.d // spec.heads
        inv_freq = 1.0 / (spec.rope_base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("_inv_freq", inv_freq, persistent=False)
        self.register_buffer("_rope_cos_cache", None, persistent=False)
        self.register_buffer("_rope_sin_cache", None, persistent=False)
        self._rope_max_len: int = 0

    def _rope(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[Tensor, Tensor]:
        cos_cache = self._rope_cos_cache
        sin_cache = self._rope_sin_cache
        if (
            cos_cache is None
            or sin_cache is None
            or self._rope_max_len < seq_len
            or cos_cache.device != device
            or cos_cache.dtype != dtype
        ):
            cache_len = max(seq_len, self._rope_max_len)
            with torch.inference_mode(False), torch.no_grad():
                pos = torch.arange(cache_len, device=device, dtype=torch.float32)
                freqs = torch.outer(pos, self._inv_freq.to(device=device, dtype=torch.float32))
                cos_cache = freqs.cos().to(dtype=dtype).view(1, 1, cache_len, -1)
                sin_cache = freqs.sin().to(dtype=dtype).view(1, 1, cache_len, -1)
            self._rope_cos_cache = cos_cache
            self._rope_sin_cache = sin_cache
            self._rope_max_len = cache_len
        return cos_cache[:, :, :seq_len, :], sin_cache[:, :, :seq_len, :]

    def embed_tokens(self, token_ids: Tensor) -> Tensor:
        return self.emb_drop(self.tok_emb(token_ids))

    def forward_embeds(
        self,
        x: Tensor,
        *,
        valid_mask: Tensor | None = None,
        checkpointing: bool | None = None,
    ) -> Tensor:
        """Run the trunk on pre-embedded tokens ``x`` of shape ``(B, T, d)``.

        ``valid_mask`` is an optional ``(B, T)`` boolean mask (``True`` = real token, ``False`` =
        pad/masked). When ``None`` or all-``True``, fast causal SDPA runs with ``is_causal=True``.
        """
        use_ckpt = self.spec.checkpointing if checkpointing is None else checkpointing
        use_ckpt = use_ckpt and self.training
        t = x.shape[1]
        cos, sin = self._rope(t, x.device, x.dtype)
        attn_mask = (
            None
            if valid_mask is None or bool(valid_mask.all())
            else build_causal_mask(valid_mask)
        )

        if self.attn_res_gates is None:
            for blk in self.blocks:
                if use_ckpt:
                    x = checkpoint(blk, x, cos, sin, attn_mask, use_reentrant=False)
                else:
                    x = blk(x, cos, sin, attn_mask)
            return self.ln_f(x)

        states: list[Tensor] = [x]
        for i, blk in enumerate(self.blocks):
            h_in = self.attn_res_gates[2 * i](states)
            if use_ckpt:
                delta_a = checkpoint(
                    blk.attn_sublayer, h_in, cos, sin, attn_mask, use_reentrant=False
                )
            else:
                delta_a = blk.attn_sublayer(h_in, cos, sin, attn_mask)
            states.append(delta_a)

            h_ff = self.attn_res_gates[2 * i + 1](states)
            if use_ckpt:
                delta_f = checkpoint(blk.ffn_sublayer, h_ff, use_reentrant=False)
            else:
                delta_f = blk.ffn_sublayer(h_ff)
            states.append(delta_f)

        return self.ln_f(sum(states))

    def lm_logits(self, hidden: Tensor) -> Tensor:
        """Project final hidden states to vocabulary logits using tied token embeddings."""
        return F.linear(hidden, self.tok_emb.weight)

    def forward_lm(
        self,
        token_ids: Tensor,
        *,
        valid_mask: Tensor | None = None,
        checkpointing: bool | None = None,
    ) -> Tensor:
        h = self.forward_embeds(
            self.embed_tokens(token_ids),
            valid_mask=valid_mask,
            checkpointing=checkpointing,
        )
        return self.lm_logits(h)
