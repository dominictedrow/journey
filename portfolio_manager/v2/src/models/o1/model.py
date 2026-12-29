"""Model O1: Chart history — Pure PyTorch Kronos-small BSQ K-line Transformer + Fusion Head.

Reference concept:
  - Kronos: A Foundation Model for the Language of Financial Markets (arXiv:2508.02739;
    shiyu-coder/Kronos, MIT License).
  - Pure PyTorch clean-room implementation with ZERO internet downloads:
      * Binary Spherical Quantization (BSQ) hierarchical K-line tokenizer (coarse s1 + fine s2
        bits on the unit hypersphere with straight-through estimator + reconstruction loss)
      * Causal Decoder-only Transformer backbone with RMSNorm, Rotary Position Embeddings
        (RoPE), and SwiGLU feed-forward blocks (~24.7M params at full Kronos-small scale,
        up to 512 OHLCV candles)
      * Fusion classification head combining pooled chart representation with all 11 upstream
        scores (F1, N3, N4, P1-P5, X1-X3) using learned missing-value embeddings + 0/1 flags
      * Calibrated 3-class probabilities (prob_bullish, prob_bearish, prob_neutral) summing to 1.0
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from contracts.model_base import BaseV2Model
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps
from contracts.validators import _to_utc_ts
from src.lock import enforce_cpu_when_locked
from src.models.o1.dataset import (
    O1_CLASS_NAMES,
    O1_SCORE_SLOTS,
    O1Dataset,
    O1FeatureScaler,
    extract_o1_score_arrays,
    load_o1_config,
    normalize_o1_candles_input,
)


def count_parameters(module: nn.Module) -> int:
    """Return total number of trainable parameters in a PyTorch module."""
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Position Embeddings (RoPE) for causal self-attention."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}.")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.shape[2]
        cos = self.cos_cached[:seq_len].to(dtype=q.dtype, device=q.device).unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[:seq_len].to(dtype=q.dtype, device=q.device).unsqueeze(0).unsqueeze(0)
        return _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x * cos) + (rotated * sin)


class BSQKlineTokenizer(nn.Module):
    """Binary Spherical Quantization (BSQ) hierarchical K-line tokenizer (coarse s1 + fine s2).

    Maps each OHLCV feature bar onto the unit hypersphere S^{k-1}, applies sign quantization
    with a straight-through estimator (STE), splits into coarse (s1) and fine (s2) bit groups,
    embeds both into d_model, and reconstructs the input bar for auxiliary self-supervision.
    """

    def __init__(
        self,
        *,
        in_dim: int,
        d_model: int,
        bsq_bits: int = 18,
        bsq_coarse_bits: int = 10,
        decoder_hidden: int = 128,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not (1 <= bsq_coarse_bits < bsq_bits):
            raise ValueError(
                f"bsq_coarse_bits ({bsq_coarse_bits}) must satisfy 1 <= bsq_coarse_bits < bsq_bits ({bsq_bits})."
            )
        self.bsq_bits = int(bsq_bits)
        self.bsq_coarse_bits = int(bsq_coarse_bits)
        self.bsq_fine_bits = self.bsq_bits - self.bsq_coarse_bits
        self.scale = 1.0 / math.sqrt(float(self.bsq_bits))

        self.enc_in = nn.Linear(in_dim, decoder_hidden)
        self.enc_norm = RMSNorm(decoder_hidden, eps=norm_eps)
        self.enc_out = nn.Linear(decoder_hidden, self.bsq_bits)

        self.coarse_emb = nn.Linear(self.bsq_coarse_bits, d_model, bias=False)
        self.fine_emb = nn.Linear(self.bsq_fine_bits, d_model, bias=False)
        self.emb_norm = RMSNorm(d_model, eps=norm_eps)

        self.decoder = nn.Sequential(
            nn.Linear(self.bsq_bits, decoder_hidden),
            nn.GELU(),
            nn.Linear(decoder_hidden, in_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (token_emb [B, T, d_model], commit_loss, recon_loss)."""
        h = F.silu(self.enc_norm(self.enc_in(x)))
        z = self.enc_out(h)
        z_norm = F.normalize(z, p=2, dim=-1, eps=1e-6)

        signs = torch.where(z_norm >= 0.0, torch.ones_like(z_norm), -torch.ones_like(z_norm))
        q = signs * self.scale
        q_st = z_norm + (q - z_norm).detach()

        s1 = q_st[..., : self.bsq_coarse_bits]
        s2 = q_st[..., self.bsq_coarse_bits :]
        token_emb = self.emb_norm(self.coarse_emb(s1) + self.fine_emb(s2))

        recon = self.decoder(q_st)
        vm = valid_mask.unsqueeze(-1)
        denom = vm.sum().clamp(min=1.0)
        commit_loss = ((z_norm - q.detach()).pow(2).mean(dim=-1, keepdim=True) * vm).sum() / denom
        recon_loss = ((recon - x.detach()).pow(2).mean(dim=-1, keepdim=True) * vm).sum() / denom
        return token_emb, commit_loss, recon_loss


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with Rotary Position Embeddings (RoPE)."""

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q, k = rope(q, k)
        attn_drop = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=attn_drop)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block matching modern decoder-only Transformer backbones."""

    def __init__(self, *, d_model: int, ff_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, ff_dim, bias=False)
        self.w_up = nn.Linear(d_model, ff_dim, bias=False)
        self.w_down = nn.Linear(ff_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class KronosTransformerBlock(nn.Module):
    """Pre-norm causal Transformer block: RMSNorm -> RoPE Causal Attn -> RMSNorm -> SwiGLU."""

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        ff_dim: int,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model, eps=norm_eps)
        self.attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)
        self.ffn_norm = RMSNorm(d_model, eps=norm_eps)
        self.ffn = SwiGLU(d_model=d_model, ff_dim=ff_dim, dropout=dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        x = x + self.resid_dropout(self.attn(self.attn_norm(x), rope))
        x = x + self.resid_dropout(self.ffn(self.ffn_norm(x)))
        return x


class KronosSmallClassifier(nn.Module):
    """Kronos-small BSQ K-line causal Transformer with 11-model upstream score fusion head."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        arch = config["active_architecture"] if "active_architecture" in config else config["architecture"]
        in_dim = int(cfg_val) if (cfg_val := config["candles"].get("feat_dim")) is not None else 6
        self.max_seq_len = int(arch["max_seq_len"])
        self.d_model = int(arch["d_model"])
        self.n_slots = len(O1_SCORE_SLOTS)

        n_layers = int(arch["n_layers"])
        n_heads = int(arch["n_heads"])
        ff_dim = int(arch["ff_dim"])
        bsq_bits = int(arch["bsq_bits"])
        bsq_coarse_bits = int(arch["bsq_coarse_bits"])
        bsq_dec_hidden = int(arch.get("bsq_decoder_hidden", 128))
        score_hidden = int(arch["score_hidden_dim"])
        fusion_hidden = int(arch["fusion_hidden_dim"])
        dropout = float(arch["dropout"])
        rope_base = float(arch.get("rope_base", 10000.0))
        norm_eps = float(arch.get("norm_eps", 1e-6))

        self.tokenizer = BSQKlineTokenizer(
            in_dim=in_dim,
            d_model=self.d_model,
            bsq_bits=bsq_bits,
            bsq_coarse_bits=bsq_coarse_bits,
            decoder_hidden=bsq_dec_hidden,
            norm_eps=norm_eps,
        )
        self.rope = RotaryEmbedding(head_dim=self.d_model // n_heads, max_seq_len=self.max_seq_len, base=rope_base)
        self.blocks = nn.ModuleList(
            [
                KronosTransformerBlock(
                    d_model=self.d_model,
                    n_heads=n_heads,
                    ff_dim=ff_dim,
                    dropout=dropout,
                    norm_eps=norm_eps,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(self.d_model, eps=norm_eps)

        # Learned embeddings for padded bars and completely missing candle histories.
        self.pad_token_emb = nn.Parameter(torch.zeros(1, 1, self.d_model))
        self.candle_missing_emb = nn.Parameter(torch.zeros(1, self.d_model))

        # Learned per-slot missing values for skipped upstream markets/branches (PLAN.md rule).
        self.score_missing_values = nn.Parameter(torch.zeros(self.n_slots))
        self.score_encoder = nn.Sequential(
            nn.Linear(2 * self.n_slots, score_hidden),
            nn.LayerNorm(score_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.fusion_head = nn.Sequential(
            nn.Linear(self.d_model + score_hidden + 1, fusion_hidden),
            nn.LayerNorm(fusion_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, len(O1_CLASS_NAMES)),
        )

        # Post-hoc temperature calibration buffer (stored inside state_dict checkpoint).
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def _sanitize_scores(
        self, score_values: torch.Tensor, score_flags: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        finite = torch.isfinite(score_values)
        flag_clean = torch.where(
            torch.isfinite(score_flags) & (score_flags > 0.5),
            torch.ones_like(score_flags),
            torch.zeros_like(score_flags),
        )
        eff_flag = torch.where(finite, flag_clean, torch.ones_like(flag_clean))
        safe_val = torch.nan_to_num(score_values, nan=0.0, posinf=0.0, neginf=0.0)
        missing_exp = self.score_missing_values.view(1, -1).expand_as(safe_val)
        eff_val = torch.where(eff_flag > 0.5, missing_exp, safe_val)
        return eff_val, eff_flag

    def forward(
        self,
        *,
        ohlcv: torch.Tensor,
        valid_mask: torch.Tensor,
        score_values: torch.Tensor,
        score_flags: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (logits [B, 3], bsq_commit_loss, bsq_recon_loss)."""
        seq_len = ohlcv.shape[1]
        if seq_len > self.max_seq_len:
            ohlcv = ohlcv[:, -self.max_seq_len :, :]
            valid_mask = valid_mask[:, -self.max_seq_len :]

        finite_bar = torch.isfinite(ohlcv).all(dim=-1)
        eff_mask = torch.where(
            torch.isfinite(valid_mask) & (valid_mask > 0.5) & finite_bar,
            torch.ones_like(valid_mask),
            torch.zeros_like(valid_mask),
        )
        safe_x = torch.nan_to_num(ohlcv, nan=0.0, posinf=0.0, neginf=0.0)

        tok_emb, commit_loss, recon_loss = self.tokenizer(safe_x, eff_mask)
        pad_emb = self.pad_token_emb.expand_as(tok_emb)
        h = torch.where(eff_mask.unsqueeze(-1) > 0.5, tok_emb, pad_emb)

        for block in self.blocks:
            h = block(h, self.rope)
        h = self.final_norm(h)

        # Pool valid bars (blend of last timestep + valid-bar mean); fallback if 100% missing.
        valid_counts = eff_mask.sum(dim=1, keepdim=True)
        has_any = (valid_counts > 0.5).to(h.dtype)
        candle_missing_flag = (1.0 - has_any)
        mean_pool = (h * eff_mask.unsqueeze(-1)).sum(dim=1) / valid_counts.clamp(min=1.0)
        last_pool = h[:, -1, :]
        chart_pool = 0.5 * (mean_pool + last_pool)
        chart_pool = has_any * chart_pool + candle_missing_flag * self.candle_missing_emb.expand_as(chart_pool)

        eff_sv, eff_sf = self._sanitize_scores(score_values, score_flags)
        score_h = self.score_encoder(torch.cat([eff_sv, eff_sf], dim=-1))

        fused = torch.cat([chart_pool, score_h, candle_missing_flag], dim=-1)
        logits = self.fusion_head(fused)
        return logits, commit_loss, recon_loss

    def predict_probs(self, logits: torch.Tensor) -> torch.Tensor:
        temp = self.temperature.clamp(min=1e-3, max=100.0)
        return F.softmax(logits / temp, dim=-1)


class O1Model(BaseV2Model):
    """Contract-compliant wrapper around KronosSmallClassifier (model_id='O1')."""

    model_id = "O1"

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        tiny: bool = False,
        scaler: O1FeatureScaler | None = None,
        trained_through: pd.Timestamp | None = None,
    ) -> None:
        resolved = dict(config) if config is not None else load_o1_config(tiny=tiny)
        if "active_architecture" not in resolved:
            key = "tiny_architecture" if tiny else "architecture"
            resolved["active_architecture"] = dict(resolved[key])
        if "active_training" not in resolved:
            key = "smoke_training" if tiny else "training"
            resolved["active_training"] = dict(resolved[key])
        super().__init__(resolved)

        self.max_seq_len = int(self.config["active_architecture"]["max_seq_len"])
        self.candle_fields = dict(self.config["candles"]["fields"])
        self.network = KronosSmallClassifier(self.config)
        self.scaler: O1FeatureScaler | None = scaler
        self.trained_through: pd.Timestamp | None = (
            _to_utc_ts(trained_through) if trained_through is not None else None
        )

    @property
    def n_parameters(self) -> int:
        return count_parameters(self.network)

    def load_pretrained_backbone(self, checkpoint_path: Path | str) -> dict[str, list[str]]:
        """Load local pretrained Kronos-small compatible weights (zero network downloads)."""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Local pretrained checkpoint not found: {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        incompatible = self.network.load_state_dict(state, strict=False)
        return {
            "missing_keys": list(incompatible.missing_keys),
            "unexpected_keys": list(incompatible.unexpected_keys),
        }

    def _prepare_arrays(
        self,
        *,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        asset_ids: list[str] | None = None,
        run_times: list[pd.Timestamp] | None = None,
        enforce_oof_gap: bool = False,
        allow_live: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
        self.validate_inputs(score_inputs, raw_inputs, strict_required=True)
        assert score_inputs is not None and raw_inputs is not None

        ohlcv, vmask, resolved_ids = normalize_o1_candles_input(
            raw_inputs["asset_candles"],
            max_seq_len=self.max_seq_len,
            asset_ids=asset_ids,
            run_times=run_times,
            fields=self.candle_fields,
        )
        bsz = ohlcv.shape[0]
        sv, sf = extract_o1_score_arrays(
            score_inputs,
            batch_size=bsz,
            asset_ids=resolved_ids,
            run_times=run_times,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
        )
        return ohlcv, vmask, sv, sf, resolved_ids

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        targets_raw = dataset.get("targets")
        if targets_raw is None:
            raise ValueError("Training dataset must include 'targets' array of class indices (0, 1, 2).")
        targets_np = np.asarray(targets_raw, dtype=np.int64).reshape(-1)

        if smoke:
            device = enforce_cpu_when_locked("cpu")
        torch_device = torch.device(device)
        self.network.to(torch_device)

        train_cfg = dict(self.config["active_training"])
        _set_seed(int(train_cfg.get("seed", 42)))

        run_times = dataset.get("run_times")
        asset_ids = dataset.get("asset_ids")
        ohlcv_raw, vmask, sv, sf, _ = self._prepare_arrays(
            score_inputs=dataset.get("score_inputs"),
            raw_inputs=dataset.get("raw_inputs"),
            asset_ids=asset_ids,
            run_times=run_times,
            enforce_oof_gap=not smoke,
            allow_live=False,
        )
        if targets_np.shape[0] != ohlcv_raw.shape[0]:
            raise ValueError(f"targets length ({targets_np.shape[0]}) != batch size ({ohlcv_raw.shape[0]}).")

        scaler_cfg = self.config["scaler"]
        self.scaler = O1FeatureScaler.fit(
            ohlcv_raw,
            vmask,
            clip_abs=float(scaler_cfg.get("clip_abs", 10.0)),
            eps=float(scaler_cfg.get("eps", 1e-6)),
        )
        ohlcv_scaled = self.scaler.transform(ohlcv_raw, vmask)

        if run_times:
            self.trained_through = max(_to_utc_ts(ts) for ts in run_times)

        ds = O1Dataset(
            ohlcv=ohlcv_scaled,
            valid_mask=vmask,
            score_values=sv,
            score_flags=sf,
            targets=targets_np,
        )
        bs = max(1, min(int(train_cfg["batch_size"]), len(ds)))
        loader = DataLoader(ds, batch_size=bs, shuffle=True)

        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=float(train_cfg["learning_rate"]),
            weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        )
        epochs = int(train_cfg["epochs"])
        grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
        w_commit = float(train_cfg.get("bsq_commit_weight", 0.05))
        w_recon = float(train_cfg.get("bsq_recon_weight", 0.05))
        up_drop = float(train_cfg.get("upstream_missing_dropout", 0.0))
        label_smooth = float(train_cfg.get("label_smoothing", 0.0))

        initial_loss = float("nan")
        final_loss = float("nan")

        self.network.train()
        for epoch in range(epochs):
            ep_losses: list[float] = []
            for batch in loader:
                x = batch["ohlcv"].to(torch_device)
                m = batch["valid_mask"].to(torch_device)
                b_sv = batch["score_values"].to(torch_device)
                b_sf = batch["score_flags"].to(torch_device)
                y = batch["target"].to(torch_device)

                valid_y = y >= 0
                if not bool(valid_y.any()):
                    continue
                if up_drop > 0.0:
                    b_sf = torch.maximum(b_sf, (torch.rand_like(b_sf) < up_drop).to(b_sf.dtype))

                optimizer.zero_grad(set_to_none=True)
                logits, commit_loss, recon_loss = self.network(
                    ohlcv=x,
                    valid_mask=m,
                    score_values=b_sv,
                    score_flags=b_sf,
                )
                ce_loss = F.cross_entropy(logits[valid_y], y[valid_y], label_smoothing=label_smooth)
                total_loss = ce_loss + w_commit * commit_loss + w_recon * recon_loss
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=grad_clip)
                optimizer.step()
                ep_losses.append(float(ce_loss.detach().cpu().item()))

            if ep_losses:
                mean_ce = float(np.mean(ep_losses))
                if epoch == 0:
                    initial_loss = mean_ce
                final_loss = mean_ce

        probs = self._predict_probs_from_arrays(ohlcv_scaled, vmask, sv, sf, device=device)
        valid_mask_np = targets_np >= 0
        if bool(valid_mask_np.any()):
            preds_cls = np.argmax(probs[valid_mask_np], axis=-1)
            acc = float(np.mean(preds_cls == targets_np[valid_mask_np]))
        else:
            acc = float("nan")

        return {
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "train_accuracy": acc,
            "n_params": float(self.n_parameters),
            "epochs": float(epochs),
        }

    def calibrate_temperature(self, val_dataset: dict[str, Any], *, device: str = "cpu") -> float:
        """Fit positive scalar temperature on a validation dataset by minimizing NLL."""
        safe_device = enforce_cpu_when_locked(device)
        ohlcv_raw, vmask, sv, sf, _ = self._prepare_arrays(
            score_inputs=val_dataset.get("score_inputs"),
            raw_inputs=val_dataset.get("raw_inputs"),
            asset_ids=val_dataset.get("asset_ids"),
            run_times=val_dataset.get("run_times"),
            enforce_oof_gap=False,
            allow_live=True,
        )
        targets_np = np.asarray(val_dataset["targets"], dtype=np.int64).reshape(-1)
        valid = targets_np >= 0
        if not bool(valid.any()):
            return float(self.network.temperature.item())

        ohlcv_s = self.scaler.transform(ohlcv_raw, vmask) if self.scaler is not None else ohlcv_raw
        torch_device = torch.device(safe_device)
        self.network.to(torch_device).eval()
        logit_chunks: list[torch.Tensor] = []
        n_tot = ohlcv_s.shape[0]
        with torch.no_grad():
            for s in range(0, n_tot, 128):
                e = min(n_tot, s + 128)
                l_chunk, _, _ = self.network(
                    ohlcv=torch.from_numpy(ohlcv_s[s:e]).to(torch_device),
                    valid_mask=torch.from_numpy(vmask[s:e]).to(torch_device),
                    score_values=torch.from_numpy(sv[s:e]).to(torch_device),
                    score_flags=torch.from_numpy(sf[s:e]).to(torch_device),
                )
                logit_chunks.append(l_chunk)
        logits = torch.cat(logit_chunks, dim=0) if logit_chunks else torch.empty((0, 3), device=torch_device)
        logits_v = logits[torch.from_numpy(valid).to(torch_device)]
        y_v = torch.from_numpy(targets_np[valid]).to(torch_device)

        best_t = 1.0
        best_nll = float("inf")
        for cand_t in np.geomspace(0.25, 5.0, 41):
            with torch.no_grad():
                nll = float(F.cross_entropy(logits_v / float(cand_t), y_v).item())
            if nll < best_nll:
                best_nll = nll
                best_t = float(cand_t)
        with torch.no_grad():
            self.network.temperature.fill_(best_t)
        return best_t

    def _predict_probs_from_arrays(
        self,
        ohlcv_scaled: np.ndarray,
        vmask: np.ndarray,
        sv: np.ndarray,
        sf: np.ndarray,
        *,
        device: str = "cpu",
    ) -> np.ndarray:
        safe_device = enforce_cpu_when_locked(device)
        torch_device = torch.device(safe_device)
        self.network.to(torch_device).eval()
        prob_chunks: list[np.ndarray] = []
        n_tot = ohlcv_scaled.shape[0]
        with torch.no_grad():
            for s in range(0, n_tot, 128):
                e = min(n_tot, s + 128)
                l_chunk, _, _ = self.network(
                    ohlcv=torch.from_numpy(ohlcv_scaled[s:e]).to(torch_device),
                    valid_mask=torch.from_numpy(vmask[s:e]).to(torch_device),
                    score_values=torch.from_numpy(sv[s:e]).to(torch_device),
                    score_flags=torch.from_numpy(sf[s:e]).to(torch_device),
                )
                prob_chunks.append(self.network.predict_probs(l_chunk).cpu().numpy().astype(np.float64))
        probs = np.concatenate(prob_chunks, axis=0) if prob_chunks else np.empty((0, 3), dtype=np.float64)
        probs = np.nan_to_num(probs, nan=1.0 / 3.0, posinf=1.0, neginf=0.0)
        probs = np.clip(probs, 0.0, 1.0)
        row_sums = probs.sum(axis=-1, keepdims=True)
        probs = np.where(row_sums > 0.0, probs / np.maximum(row_sums, 1e-12), 1.0 / 3.0)
        return probs

    def predict_proba(
        self,
        *,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        asset_ids: list[str] | None = None,
        run_times: list[pd.Timestamp] | None = None,
        device: str = "cpu",
        enforce_oof_gap: bool = False,
        allow_live: bool = True,
    ) -> tuple[np.ndarray, list[str]]:
        """Validate wiring inputs and return ([B, 3] calibrated probs, asset_ids)."""
        ohlcv_raw, vmask, sv, sf, resolved_ids = self._prepare_arrays(
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            asset_ids=asset_ids,
            run_times=run_times,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
        )
        ohlcv_scaled = self.scaler.transform(ohlcv_raw, vmask) if self.scaler is not None else np.nan_to_num(ohlcv_raw)
        probs = self._predict_probs_from_arrays(ohlcv_scaled, vmask, sv, sf, device=device)
        return probs, resolved_ids

    def predict(
        self,
        *,
        run_time: pd.Timestamp,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
        asset_ids: list[str] | None = None,
        device: str = "cpu",
    ) -> pd.DataFrame:
        """Return calibrated 3-class probabilities conforming strictly to SCORES_SCHEMA."""
        rt = _to_utc_ts(run_time)
        is_live = str(fold_id).lower() == "live"
        probs, resolved_ids = self.predict_proba(
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            asset_ids=asset_ids,
            run_times=[rt] * len(asset_ids) if asset_ids is not None else [rt],
            device=device,
            enforce_oof_gap=not is_live,
            allow_live=is_live,
        )
        tt = _to_utc_ts(trained_through) if trained_through is not None else (
            self.trained_through if self.trained_through is not None else rt
        )

        rows: list[dict[str, Any]] = []
        for i, aid in enumerate(resolved_ids):
            for j, out_name in enumerate(O1_CLASS_NAMES):
                rows.append(
                    {
                        "run_time": rt,
                        "model_id": self.model_id,
                        "output_name": out_name,
                        "asset_id": str(aid),
                        "value": float(probs[i, j]),
                        "missing_flag": 0,
                        "fold_id": str(fold_id),
                        "trained_through": tt,
                    }
                )
        df = pd.DataFrame(rows, columns=list(SCORES_COLUMNS))
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        df["missing_flag"] = df["missing_flag"].astype("int8")
        return self.format_scores_df(df, enforce_oof_gap=True if not is_live else False)

    def save(self, path: Path | str) -> Path:
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(self.config, indent=2), encoding="utf-8")
        torch.save(self.network.state_dict(), out_dir / "weights.pt")
        if self.scaler is not None:
            self.scaler.save(out_dir / "scaler.json")
        meta = {
            "model_id": self.model_id,
            "n_parameters": self.n_parameters,
            "temperature": float(self.network.temperature.item()),
            "trained_through": self.trained_through.isoformat() if self.trained_through is not None else None,
        }
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, path: Path | str) -> "O1Model":
        in_dir = Path(path)
        cfg = json.loads((in_dir / "config.json").read_text(encoding="utf-8"))
        scaler_path = in_dir / "scaler.json"
        scaler = O1FeatureScaler.load(scaler_path) if scaler_path.is_file() else None
        meta = json.loads((in_dir / "metadata.json").read_text(encoding="utf-8"))
        tt = pd.Timestamp(meta["trained_through"]) if meta.get("trained_through") else None
        model = cls(config=cfg, scaler=scaler, trained_through=tt)
        state = torch.load(in_dir / "weights.pt", map_location="cpu", weights_only=True)
        model.network.load_state_dict(state, strict=True)
        model.network.eval()
        return model
