"""Paged KV cache and reference naive KV cache for incremental LLM decoding (doc 08 §6.7).

Implements a fixed-block physical KV pool + per-sequence logical-to-physical block table
(the base for EXP-006). ``greedy_decode`` runs identically with either ``NaiveKVCache`` or
``PagedKVCache`` so §11 can verify bit-for-bit equivalence.
"""

from __future__ import annotations

from typing import Literal, Protocol

import torch
from torch import Tensor
from torch.nn import functional as F

from qt.models.llm.trunk import DecoderTrunk, _apply_rope


class KVCache(Protocol):
    @property
    def seq_len(self) -> int: ...

    def append_and_read(
        self, layer_idx: int, k_new: Tensor, v_new: Tensor
    ) -> tuple[Tensor, Tensor]: ...

    def advance(self, n_tokens: int) -> None: ...


class NaiveKVCache:
    """Reference contiguous KV cache storing ``(B, H, T, Dh)`` per layer."""

    def __init__(self, num_layers: int) -> None:
        self.num_layers = num_layers
        self._k: list[Tensor | None] = [None] * num_layers
        self._v: list[Tensor | None] = [None] * num_layers
        self._seq_len = 0

    @property
    def seq_len(self) -> int:
        return self._seq_len

    def append_and_read(
        self, layer_idx: int, k_new: Tensor, v_new: Tensor
    ) -> tuple[Tensor, Tensor]:
        k_prev, v_prev = self._k[layer_idx], self._v[layer_idx]
        if k_prev is None:
            k_full, v_full = k_new, v_new
        else:
            assert v_prev is not None
            k_full = torch.cat((k_prev, k_new), dim=2)
            v_full = torch.cat((v_prev, v_new), dim=2)
        self._k[layer_idx] = k_full
        self._v[layer_idx] = v_full
        return k_full, v_full

    def advance(self, n_tokens: int) -> None:
        self._seq_len += n_tokens


class PagedKVCache:
    """Fixed-block paged KV cache with a physical block pool and per-sequence block tables."""

    def __init__(
        self,
        *,
        num_layers: int,
        batch_size: int,
        heads: int,
        head_dim: int,
        block_size: int,
        num_blocks: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if block_size < 1 or num_blocks < 1:
            raise ValueError("block_size and num_blocks must be >= 1")
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.heads = heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.device = device
        self.dtype = dtype

        pool_shape = (num_layers, num_blocks, heads, block_size, head_dim)
        self.k_pool = torch.zeros(pool_shape, device=device, dtype=dtype)
        self.v_pool = torch.zeros(pool_shape, device=device, dtype=dtype)
        # Pop from end so lowest block indices allocate first (deterministic).
        self.free_blocks: list[int] = list(range(num_blocks - 1, -1, -1))
        self.block_tables: list[list[int]] = [[] for _ in range(batch_size)]
        self._seq_len = 0

    @property
    def seq_len(self) -> int:
        return self._seq_len

    def num_allocated_blocks(self) -> int:
        return self.num_blocks - len(self.free_blocks)

    def _ensure_blocks(self, total_len: int) -> None:
        need = (total_len + self.block_size - 1) // self.block_size
        for b in range(self.batch_size):
            table = self.block_tables[b]
            while len(table) < need:
                if not self.free_blocks:
                    raise RuntimeError(
                        f"PagedKVCache out of blocks (num_blocks={self.num_blocks}, "
                        f"block_size={self.block_size}, batch_size={self.batch_size})"
                    )
                table.append(self.free_blocks.pop())

    def append_and_read(
        self, layer_idx: int, k_new: Tensor, v_new: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Write ``k_new, v_new`` ``(B, H, T_new, Dh)`` into paged blocks and gather full K, V."""
        b, h, t_new, dh = k_new.shape
        if b != self.batch_size or h != self.heads or dh != self.head_dim:
            raise ValueError(
                f"shape mismatch: got {(b, h, t_new, dh)}, expected "
                f"({self.batch_size}, {self.heads}, *, {self.head_dim})"
            )
        start = self._seq_len
        end = start + t_new
        self._ensure_blocks(end)

        bs = self.block_size
        k_layer = self.k_pool[layer_idx]
        v_layer = self.v_pool[layer_idx]

        for bi in range(b):
            table = self.block_tables[bi]
            pos = start
            src = 0
            while src < t_new:
                blk_idx = pos // bs
                offset = pos % bs
                take = min(bs - offset, t_new - src)
                phys = table[blk_idx]
                k_layer[phys, :, offset : offset + take, :] = k_new[bi, :, src : src + take, :]
                v_layer[phys, :, offset : offset + take, :] = v_new[bi, :, src : src + take, :]
                pos += take
                src += take

        # Gather logical sequence [0, end) into contiguous (B, H, end, Dh).
        n_logical = (end + bs - 1) // bs
        k_out = torch.empty((b, h, end, dh), device=self.device, dtype=self.dtype)
        v_out = torch.empty((b, h, end, dh), device=self.device, dtype=self.dtype)
        for bi in range(b):
            phys_ids = self.block_tables[bi][:n_logical]
            # (n_logical, H, bs, Dh) -> (H, n_logical * bs, Dh) -> slice :end
            k_cat = k_layer[phys_ids].permute(1, 0, 2, 3).reshape(h, n_logical * bs, dh)
            v_cat = v_layer[phys_ids].permute(1, 0, 2, 3).reshape(h, n_logical * bs, dh)
            k_out[bi] = k_cat[:, :end, :]
            v_out[bi] = v_cat[:, :end, :]
        return k_out, v_out

    def advance(self, n_tokens: int) -> None:
        self._seq_len += n_tokens

    def free_seq(self, batch_idx: int) -> None:
        """Return a sequence's physical blocks back to the free list."""
        self.free_blocks.extend(reversed(self.block_tables[batch_idx]))
        self.block_tables[batch_idx] = []


def _rope_slice(
    trunk: DecoderTrunk, offset: int, seq_len: int, device: torch.device, dtype: torch.dtype
) -> tuple[Tensor, Tensor]:
    pos = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, trunk._inv_freq.to(device=device, dtype=torch.float32))
    cos = freqs.cos().to(dtype=dtype).view(1, 1, seq_len, -1)
    sin = freqs.sin().to(dtype=dtype).view(1, 1, seq_len, -1)
    return cos, sin


def _cached_attn(
    trunk: DecoderTrunk,
    layer_idx: int,
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    cache: KVCache,
    offset: int,
) -> Tensor:
    blk = trunk.blocks[layer_idx]
    b, t, d = x.shape
    q, k, v = (
        blk.qkv(blk.ln1(x))
        .view(b, t, 3, blk.heads, blk.head_dim)
        .permute(2, 0, 3, 1, 4)
    )
    q = _apply_rope(q, cos, sin)
    k = _apply_rope(k, cos, sin)
    k_full, v_full = cache.append_and_read(layer_idx, k, v)
    t_full = k_full.shape[2]

    if t == 1:
        a = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=None, is_causal=False)
    elif offset == 0:
        a = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=None, is_causal=True)
    else:
        q_pos = torch.arange(offset, offset + t, device=x.device).unsqueeze(1)
        k_pos = torch.arange(t_full, device=x.device).unsqueeze(0)
        mask = (k_pos <= q_pos).view(1, 1, t, t_full)
        a = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask, is_causal=False)

    return blk.proj(a.transpose(1, 2).reshape(b, t, d))


@torch.no_grad()
def forward_cached_step(
    trunk: DecoderTrunk, token_ids: Tensor, cache: KVCache
) -> Tensor:
    """Run one prefill or decode step through ``trunk`` using ``cache``; returns LM logits."""
    was_training = trunk.training
    if was_training:
        trunk.eval()
    try:
        offset = cache.seq_len
        t = token_ids.shape[1]
        x = trunk.tok_emb(token_ids)
        cos, sin = _rope_slice(trunk, offset, t, x.device, x.dtype)

        if trunk.attn_res_gates is None:
            for i, blk in enumerate(trunk.blocks):
                x = x + _cached_attn(trunk, i, x, cos, sin, cache, offset)
                x = x + blk.ffn_sublayer(x)
            h = trunk.ln_f(x)
        else:
            states: list[Tensor] = [x]
            for i, blk in enumerate(trunk.blocks):
                h_in = trunk.attn_res_gates[2 * i](states)
                delta_a = _cached_attn(trunk, i, h_in, cos, sin, cache, offset)
                states.append(delta_a)
                h_ff = trunk.attn_res_gates[2 * i + 1](states)
                delta_f = blk.ffn_sublayer(h_ff)
                states.append(delta_f)
            h = trunk.ln_f(sum(states))

        cache.advance(t)
        return trunk.lm_logits(h)
    finally:
        if was_training:
            trunk.train()


@torch.no_grad()
def greedy_decode(
    trunk: DecoderTrunk,
    prompt_ids: Tensor,
    max_new_tokens: int,
    *,
    cache_kind: Literal["paged", "naive"] = "paged",
    block_size: int = 16,
    eos_id: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Greedy-decode ``max_new_tokens`` from ``prompt_ids`` ``(B, T_prompt)``.

    Returns ``(full_ids, step_logits)`` where ``step_logits`` has shape
    ``(B, generated_steps, vocab_size)``.
    """
    b, t_prompt = prompt_ids.shape
    total_max = t_prompt + max_new_tokens
    spec = trunk.spec

    cache: KVCache
    if cache_kind == "naive":
        cache = NaiveKVCache(spec.layers)
    else:
        blocks_per_seq = (total_max + block_size - 1) // block_size
        cache = PagedKVCache(
            num_layers=spec.layers,
            batch_size=b,
            heads=spec.heads,
            head_dim=spec.d // spec.heads,
            block_size=block_size,
            num_blocks=b * blocks_per_seq,
            device=prompt_ids.device,
            dtype=trunk.tok_emb.weight.dtype,
        )

    logits = forward_cached_step(trunk, prompt_ids, cache)
    next_logits = logits[:, -1, :]
    generated: list[Tensor] = []
    logits_hist: list[Tensor] = []

    for _ in range(max_new_tokens):
        logits_hist.append(next_logits)
        next_tok = next_logits.argmax(dim=-1, keepdim=True)
        generated.append(next_tok)
        if eos_id is not None and bool((next_tok == eos_id).all().item()):
            break
        step_out = forward_cached_step(trunk, next_tok, cache)
        next_logits = step_out[:, -1, :]

    full_ids = torch.cat([prompt_ids, *generated], dim=1) if generated else prompt_ids
    step_logits = (
        torch.stack(logits_hist, dim=1)
        if logits_hist
        else next_logits.new_empty((b, 0, spec.vocab_size))
    )
    return full_ids, step_logits
