"""Shared-base + 4-LoRA-adapter BaseV2Model wrappers for Models N3, N4, N5, and N6.

Models:
- N3 (`N3EquityRiskLLMModel`):      output `equity_risk_on`          (1 scalar for SPY)
- N4 (`N4CryptoRiskLLMModel`):      output `crypto_risk_on`          (1 scalar for BTC/USD)
- N5 (`N5SectorIncreaseLLMModel`):  output `sector_projected_return` (11 sector ETFs)
- N6 (`N6CoinIncreaseLLMModel`):    output `coin_projected_return`   (approved coins from assets.yaml)

All four share ONE causal LLM backbone (`TinyCausalTransformerBackbone` in `tiny_cpu` mode,
or `HF4BitLoRABackbone` in production `hf_4bit` mode behind `src.lock.require_data_gate()`),
each with its own LoRA adapter (`A @ B`), N1-weighted output-token pooling, macro fusion MLP,
learned missing/skipped embeddings, and regression/multi-output head.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from contracts.model_base import BaseV2Model
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps
from contracts.validators import _to_utc_ts, validate_scores
from src.lock import enforce_cpu_when_locked
from src.models.n3_n6.backbone import (
    ADAPTER_NAMES,
    BackboneConfig,
    HF4BitLoRABackbone,
    TinyCausalTransformerBackbone,
    build_shared_backbone,
)
from src.models.n3_n6.dataset import (
    collate_packed_samples,
    get_flat_macro_fields,
    pack_sample_for_llm,
    resolve_model_assets,
)
from src.paths import CONFIGS_DIR

DEFAULT_N3_N6_CONFIG_PATH = CONFIGS_DIR / "models" / "n3_n6.yaml"


def load_n3_n6_config(path: Path | str | None = None, *, tiny: bool = False) -> dict[str, Any]:
    """Load unified N3-N6 YAML configuration; overlay offline ``tiny_cpu`` settings when ``tiny=True``."""
    cfg_path = Path(path) if path is not None else DEFAULT_N3_N6_CONFIG_PATH
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if tiny and "tiny_cpu" in cfg:
        cfg = copy.deepcopy(cfg)
        tiny_cfg = dict(cfg["tiny_cpu"])
        cfg["mode"] = str(tiny_cfg.get("mode", "tiny_cpu"))
        inp = cfg.setdefault("inputs", {})
        for key in ("max_context_tokens", "max_macro_tokens", "min_article_tokens", "max_articles"):
            if key in tiny_cfg:
                inp[key] = int(tiny_cfg[key])
        arch = dict(cfg.get("architecture", {}))
        arch.update(tiny_cfg)
        cfg["architecture"] = arch
    return cfg


def empty_scores_df() -> pd.DataFrame:
    """Return an empty DataFrame conforming strictly to frozen SCORES_SCHEMA."""
    df = pd.DataFrame(columns=list(SCORES_COLUMNS))
    df["value"] = df["value"].astype("float64")
    df["missing_flag"] = df["missing_flag"].astype("int8")
    return coerce_utc_timestamps(df, ("run_time", "trained_through"))


def _masked_mse_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    valid = (mask > 0.5).to(dtype=preds.dtype)
    denom = valid.sum().clamp(min=1.0)
    sq_err = ((preds - targets) ** 2) * valid
    return sq_err.sum() / denom


class NewsTaskAdapterHead(nn.Module):
    """N1-weighted output pooling + macro fusion + skipped-market handling + regression head."""

    def __init__(
        self,
        *,
        d_model: int,
        n_macro: int,
        n_outputs: int,
        head_hidden: int = 32,
        head_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_macro = int(n_macro)
        self.n_outputs = int(n_outputs)

        # Learned fallback weight (in (0, 1)) for article tokens lacking a valid N1 score.
        self.missing_n1_logit = nn.Parameter(torch.tensor(0.0))
        # Learned embeddings for empty articles, missing N2 switch, and skipped market.
        self.empty_articles_emb = nn.Parameter(torch.randn(d_model) * 0.02)
        self.n2_missing_emb = nn.Parameter(torch.randn(d_model) * 0.02)
        self.skipped_market_emb = nn.Parameter(torch.randn(d_model) * 0.02)
        # Learned output emitted with missing_flag=1 when N2 turns off this market.
        self.learned_missing_value = nn.Parameter(torch.zeros(n_outputs))

        self.macro_proj = nn.Sequential(
            nn.Linear(2 * n_macro, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.pool_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, head_hidden),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(head_hidden, n_outputs),
        )

        # Training-only macro scaler buffers (never fitted on validation/test rows).
        self.register_buffer("macro_mean", torch.zeros(n_macro, dtype=torch.float32))
        self.register_buffer("macro_std", torch.ones(n_macro, dtype=torch.float32))

    def set_macro_scaler(self, mean: np.ndarray, std: np.ndarray) -> None:
        with torch.no_grad():
            self.macro_mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.macro_mean.device))
            safe_std = np.where(np.asarray(std, dtype=np.float32) > 1e-6, std, 1.0)
            self.macro_std.copy_(torch.as_tensor(safe_std, dtype=torch.float32, device=self.macro_std.device))

    def pool_hidden_states(
        self,
        hidden: torch.Tensor,
        article_token_mask: torch.Tensor,
        token_weights: torch.Tensor,
        token_n1_missing: torch.Tensor,
        all_articles_missing: torch.Tensor,
    ) -> torch.Tensor:
        """Weighted mean over article output tokens using N1 relevance scores (learned fallback if missing)."""
        dtype = hidden.dtype
        art_mask = article_token_mask.to(dtype=dtype)
        safe_w = torch.nan_to_num(token_weights.to(dtype=dtype), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        safe_n1_mf = torch.nan_to_num(token_n1_missing.to(dtype=dtype), nan=1.0, posinf=1.0, neginf=1.0).clamp(0.0, 1.0)

        fallback_w = torch.sigmoid(self.missing_n1_logit).to(dtype=dtype)
        eff_w = torch.where(safe_n1_mf > 0.5, fallback_w, safe_w) * art_mask
        weight_sum = eff_w.sum(dim=1, keepdim=True)  # (B, 1)

        weighted_sum = (hidden * eff_w.unsqueeze(-1)).sum(dim=1)  # (B, D)
        pooled = weighted_sum / weight_sum.clamp(min=1e-6)

        no_weight = (weight_sum.squeeze(-1) <= 1e-6) | (all_articles_missing.to(dtype=dtype) > 0.5)
        empty_emb = self.empty_articles_emb.to(dtype=dtype).unsqueeze(0).expand_as(pooled)
        return torch.where(no_weight.unsqueeze(-1), empty_emb, pooled)

    def forward(
        self,
        hidden: torch.Tensor,
        *,
        article_token_mask: torch.Tensor,
        token_weights: torch.Tensor,
        token_n1_missing: torch.Tensor,
        macro_vec: torch.Tensor,
        macro_missing: torch.Tensor,
        n2_missing: torch.Tensor,
        market_skipped: torch.Tensor,
        all_articles_missing: torch.Tensor,
    ) -> torch.Tensor:
        pooled = self.pool_hidden_states(
            hidden,
            article_token_mask,
            token_weights,
            token_n1_missing,
            all_articles_missing,
        )
        dtype = pooled.dtype
        safe_macro = torch.nan_to_num(macro_vec.to(dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
        safe_mm = torch.nan_to_num(macro_missing.to(dtype=torch.float32), nan=1.0, posinf=1.0, neginf=1.0).clamp(0.0, 1.0)
        scaled = ((safe_macro - self.macro_mean.to(safe_macro.device)) / self.macro_std.to(safe_macro.device).clamp(min=1e-6))
        scaled = scaled * (1.0 - safe_mm)
        macro_feat = self.macro_proj(torch.cat([scaled, safe_mm], dim=-1).to(dtype=dtype))

        n2_mf = torch.nan_to_num(n2_missing.to(dtype=dtype), nan=1.0, posinf=1.0, neginf=1.0).clamp(0.0, 1.0)
        skip_f = torch.nan_to_num(market_skipped.to(dtype=dtype), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        fused = (
            pooled
            + macro_feat
            + n2_mf.unsqueeze(-1) * self.n2_missing_emb.to(dtype=dtype).unsqueeze(0)
            + skip_f.unsqueeze(-1) * self.skipped_market_emb.to(dtype=dtype).unsqueeze(0)
        )
        raw_out = self.head(self.pool_norm(fused))

        # When N2 turns off the market, emit the learned missing value vector cleanly.
        skipped_bool = skip_f > 0.5
        missing_val = self.learned_missing_value.to(dtype=raw_out.dtype).unsqueeze(0).expand_as(raw_out)
        return torch.where(skipped_bool.unsqueeze(-1), missing_val, raw_out)


class _BaseNewsLoRAModel(BaseV2Model):
    """Common implementation for N3, N4, N5, and N6 sharing one causal LLM + per-task LoRA adapter."""

    adapter_name: str
    market: str

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        shared_backbone: TinyCausalTransformerBackbone | HF4BitLoRABackbone | None = None,
        gate_path: Path | None = None,
    ) -> None:
        resolved = copy.deepcopy(config) if config is not None else load_n3_n6_config(tiny=True)
        super().__init__(resolved)
        self.output_name = self.spec.output_names[0]
        self.asset_ids: list[str] = resolve_model_assets(self.model_id, self.config)
        self.macro_fields: tuple[str, ...] = get_flat_macro_fields(self.config)
        self.backbone_cfg = BackboneConfig.from_yaml_dict(self.config)

        if shared_backbone is not None:
            self.backbone = shared_backbone
        else:
            self.backbone = build_shared_backbone(self.config, gate_path=gate_path)

        arch = self.config.get("architecture", {})
        self.head = NewsTaskAdapterHead(
            d_model=int(self.backbone.hidden_size),
            n_macro=len(self.macro_fields),
            n_outputs=len(self.asset_ids),
            head_hidden=int(arch.get("head_hidden", 32)),
            head_dropout=float(arch.get("head_dropout", 0.0)),
        )
        self.trained_through: pd.Timestamp | None = None

    def get_tokenizer(self) -> Any:
        return getattr(self.backbone, "tokenizer", None)

    def count_base_parameters(self) -> int:
        return self.backbone.count_base_parameters()

    def count_adapter_parameters(self) -> int:
        return self.backbone.count_adapter_parameters(self.adapter_name)

    def count_head_parameters(self) -> int:
        return int(sum(p.numel() for p in self.head.parameters()))

    def count_parameters(self) -> int:
        return self.count_base_parameters() + self.count_adapter_parameters() + self.count_head_parameters()

    def count_trainable_parameters(self) -> int:
        return self.count_adapter_parameters() + self.count_head_parameters()

    def _fit_macro_scaler(self, macro_vec: np.ndarray, macro_missing: np.ndarray) -> None:
        """Fit mean/std strictly on non-missing training observations (PLAN.md Rule 4)."""
        n_f = macro_vec.shape[1]
        mean = np.zeros((n_f,), dtype=np.float32)
        std = np.ones((n_f,), dtype=np.float32)
        for j in range(n_f):
            valid = (macro_missing[:, j] < 0.5) & np.isfinite(macro_vec[:, j])
            if np.any(valid):
                vals = macro_vec[valid, j].astype(np.float64)
                mean[j] = np.float32(vals.mean())
                s = float(vals.std(ddof=0))
                std[j] = np.float32(s if s > 1e-6 else 1.0)
        self.head.set_macro_scaler(mean, std)

    def _forward_batch(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        hidden = self.backbone(
            batch["input_ids"],
            batch["attention_mask"],
            adapter_name=self.adapter_name,
        )
        return self.head(
            hidden,
            article_token_mask=batch["article_token_mask"],
            token_weights=batch["token_weights"],
            token_n1_missing=batch["token_n1_missing"],
            macro_vec=batch["macro_vec"],
            macro_missing=batch["macro_missing"],
            n2_missing=batch["n2_missing"],
            market_skipped=batch["market_skipped"],
            all_articles_missing=batch["all_articles_missing"],
        )

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        resolved_device = enforce_cpu_when_locked(device)
        if smoke:
            resolved_device = "cpu"
        torch_dev = torch.device(resolved_device)

        samples = list(dataset.get("samples", []))
        raw_targets = dataset.get("targets")
        if not samples or raw_targets is None:
            raise ValueError(f"{self.model_id} dataset must contain non-empty 'samples' and 'targets'.")

        y_np = np.asarray(raw_targets, dtype=np.float32).reshape(len(samples), len(self.asset_ids))
        raw_mask = dataset.get("target_mask")
        if raw_mask is None:
            m_np = np.isfinite(y_np).astype(np.float32)
        else:
            m_np = np.asarray(raw_mask, dtype=np.float32).reshape(len(samples), len(self.asset_ids))
            m_np = (m_np > 0.5).astype(np.float32) * np.isfinite(y_np).astype(np.float32)
        y_np = np.nan_to_num(y_np, nan=0.0, posinf=0.0, neginf=0.0)

        t_cfg = self.config.get("smoke_training" if smoke else "training", {})
        lr = float(t_cfg.get("lr", 0.015 if smoke else 2e-4))
        weight_decay = float(t_cfg.get("weight_decay", 0.0 if smoke else 0.01))
        batch_size = max(1, int(t_cfg.get("batch_size", 16 if smoke else 4)))
        max_epochs = int(t_cfg.get("max_epochs", 120 if smoke else 3))
        grad_clip = float(t_cfg.get("grad_clip_norm", 1.0))
        seed = int(t_cfg.get("seed", 42))

        torch.manual_seed(seed)
        arrs = collate_packed_samples(samples)
        self._fit_macro_scaler(arrs["macro_vec"], arrs["macro_missing"])

        batch = {k: torch.from_numpy(v).to(torch_dev) for k, v in arrs.items()}
        y_t = torch.from_numpy(y_np).to(torch_dev)
        m_t = torch.from_numpy(m_np).to(torch_dev)

        if self.backbone_cfg.mode == "tiny_cpu":
            self.backbone.to(torch_dev)
        self.head.to(torch_dev)
        self.backbone.activate_adapter(self.adapter_name)

        trainable_params = list(self.backbone.get_adapter_parameters(self.adapter_name)) + list(self.head.parameters())
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

        self.backbone.eval()
        self.head.eval()
        with torch.no_grad():
            init_pred = self._forward_batch(batch)
            initial_loss = float(_masked_mse_loss(init_pred, y_t, m_t).item())

        self.backbone.train()
        self.head.train()
        n_samples = len(samples)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        final_batch_loss = initial_loss
        for _ in range(max_epochs):
            perm = torch.randperm(n_samples, generator=gen).to(torch_dev)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                sub = {k: v[idx] for k, v in batch.items()}
                preds = self._forward_batch(sub)
                loss = _masked_mse_loss(preds, y_t[idx], m_t[idx])
                loss.backward()
                if grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)
                optimizer.step()
                final_batch_loss = float(loss.item())

        self.backbone.eval()
        self.head.eval()
        with torch.no_grad():
            final_pred = self._forward_batch(batch)
            final_loss = float(_masked_mse_loss(final_pred, y_t, m_t).item())
            obs = m_t > 0.5
            if obs.any():
                y_obs = y_t[obs]
                y_var = float(((y_obs - y_obs.mean()) ** 2).mean().item())
                r2 = 1.0 - (final_loss / y_var) if y_var > 1e-12 else 0.0
            else:
                r2 = 0.0
            mse_red = (initial_loss - final_loss) / max(initial_loss, 1e-12)

        if dataset.get("trained_through") is not None:
            self.trained_through = _to_utc_ts(dataset["trained_through"])

        return {
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "final_batch_loss": final_batch_loss,
            "mse_reduction_frac": float(mse_red),
            "r2": float(r2),
            "epochs": float(max_epochs),
            "n_samples": float(n_samples),
            "n_observed_targets": float(m_t.sum().item()),
            "n_base_params": float(self.count_base_parameters()),
            "n_adapter_params": float(self.count_adapter_parameters()),
            "n_head_params": float(self.count_head_parameters()),
            "n_trainable_params": float(self.count_trainable_parameters()),
        }

    def predict_packed(self, packed: dict[str, Any]) -> tuple[np.ndarray, int]:
        """Run inference on one packed sample -> ``(values float64 [n_outputs], missing_flag 0/1)``."""
        market_skipped = int(float(packed.get("market_skipped", 0.0)) > 0.5)
        all_art_missing = bool(packed.get("all_articles_missing", True))
        n2_missing = int(float(packed.get("n2_missing", 1.0)) > 0.5)

        if market_skipped == 1:
            vals = self.head.learned_missing_value.detach().cpu().to(torch.float64).numpy().copy()
            if not np.isfinite(vals).all():
                raise RuntimeError(f"{self.model_id} learned_missing_value contains non-finite entries.")
            return vals, 1

        arrs = collate_packed_samples([packed])
        dev = next(self.head.parameters()).device
        batch = {k: torch.from_numpy(v).to(dev) for k, v in arrs.items()}
        self.backbone.eval()
        self.head.eval()
        with torch.no_grad():
            out = self._forward_batch(batch)
        vals = out.detach().cpu().to(torch.float64).numpy().reshape(len(self.asset_ids))
        if not np.isfinite(vals).all():
            raise RuntimeError(f"{self.model_id} produced non-finite output value(s).")
        mf = 1 if (all_art_missing or n2_missing == 1) else 0
        return vals, mf

    def predict(
        self,
        *,
        run_time: pd.Timestamp,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Validate wiring inputs strictly and emit SCORES_SCHEMA DataFrame."""
        self.validate_inputs(score_inputs, raw_inputs, strict_required=False)
        rt = _to_utc_ts(run_time)
        is_live = str(fold_id).lower() == "live"
        if trained_through is not None:
            tt = _to_utc_ts(trained_through)
        elif self.trained_through is not None:
            tt = self.trained_through
        elif is_live:
            tt = rt
        else:
            raise ValueError("trained_through must be provided for non-live OOF predictions.")

        sc_in = score_inputs or {}
        raw_in = raw_inputs or {}
        art_key = "equity_articles" if self.market == "equities" else "crypto_articles"

        packed = pack_sample_for_llm(
            articles_df=raw_in.get(art_key),
            n1_scores_df=sc_in.get("N1"),
            n2_scores_df=sc_in.get("N2"),
            raw_macro_inputs={
                "fomc": raw_in.get("fomc"),
                "cpi": raw_in.get("cpi"),
                "sentiment_positioning": raw_in.get("sentiment_positioning"),
            },
            run_time=rt,
            market=self.market,
            config=self.config,
            tokenizer=self.get_tokenizer(),
            reject_future_articles=True,
            reject_future_macro=False,
        )
        vals, mf = self.predict_packed(packed)
        n = len(self.asset_ids)
        df = pd.DataFrame(
            {
                "run_time": [rt] * n,
                "model_id": [self.model_id] * n,
                "output_name": [self.output_name] * n,
                "asset_id": list(self.asset_ids),
                "value": vals.astype(np.float64),
                "missing_flag": np.full((n,), mf, dtype=np.int8),
                "fold_id": [str(fold_id)] * n,
                "trained_through": [tt] * n,
            }
        )[list(SCORES_COLUMNS)]
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        validate_scores(df, enforce_oof_gap=True, allow_live=is_live)
        return df

    def adapter_payload(self) -> dict[str, Any]:
        """Return plain ``weights_only=True`` safe payload for this task's adapter + head."""
        return {
            "model_id": self.model_id,
            "adapter_name": self.adapter_name,
            "asset_ids": list(self.asset_ids),
            "macro_fields": list(self.macro_fields),
            "adapter_state": self.backbone.get_adapter_state_dict(self.adapter_name),
            "head_state": {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()},
            "trained_through": self.trained_through.isoformat() if self.trained_through is not None else None,
        }

    def load_adapter_payload(self, payload: dict[str, Any]) -> None:
        self.backbone.load_adapter_state_dict(self.adapter_name, payload["adapter_state"])
        self.head.load_state_dict(payload["head_state"])
        backbone_dev = next(self.backbone.parameters()).device
        self.head.to(backbone_dev)
        self.head.eval()
        if payload.get("trained_through") is not None:
            self.trained_through = _to_utc_ts(payload["trained_through"])

    def save(self, path: Path | str) -> Path:
        """Save standalone model (base state for ``tiny_cpu`` + adapter + head + metadata)."""
        out_path = Path(path)
        meta = {
            "model_id": self.model_id,
            "adapter_name": self.adapter_name,
            "config": copy.deepcopy(self.config),
            "asset_ids": list(self.asset_ids),
            "macro_fields": list(self.macro_fields),
            "trained_through": self.trained_through.isoformat() if self.trained_through is not None else None,
            "n_base_params": self.count_base_parameters(),
            "n_adapter_params": self.count_adapter_parameters(),
            "n_head_params": self.count_head_parameters(),
        }
        payload: dict[str, Any] = {
            "metadata": meta,
            "adapter_state": self.backbone.get_adapter_state_dict(self.adapter_name),
            "head_state": {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()},
        }
        if self.backbone_cfg.mode == "tiny_cpu":
            payload["base_state"] = self.backbone.get_base_state_dict()

        if out_path.suffix == ".pt":
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, out_path)
            return out_path
        out_path.mkdir(parents=True, exist_ok=True)
        torch.save(payload, out_path / "weights.pt")
        (out_path / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        shared_backbone: TinyCausalTransformerBackbone | HF4BitLoRABackbone | None = None,
        gate_path: Path | None = None,
    ) -> "_BaseNewsLoRAModel":
        in_path = Path(path)
        if in_path.is_file():
            payload = torch.load(in_path, map_location="cpu", weights_only=True)
            meta = payload["metadata"]
        else:
            payload = torch.load(in_path / "weights.pt", map_location="cpu", weights_only=True)
            meta = json.loads((in_path / "metadata.json").read_text(encoding="utf-8"))

        cfg = copy.deepcopy(meta["config"])
        model = cls(config=cfg, shared_backbone=shared_backbone, gate_path=gate_path)
        if shared_backbone is None and "base_state" in payload:
            model.backbone.load_base_state_dict(payload["base_state"])
        model.backbone.load_adapter_state_dict(model.adapter_name, payload["adapter_state"])
        model.head.load_state_dict(payload["head_state"])
        if model.backbone_cfg.mode == "tiny_cpu":
            model.backbone.to("cpu")
        model.backbone.eval()
        backbone_dev = next(model.backbone.parameters()).device
        model.head.to(backbone_dev)
        model.head.eval()
        if meta.get("trained_through") is not None:
            model.trained_through = _to_utc_ts(meta["trained_through"])
        return model


class N3EquityRiskLLMModel(_BaseNewsLoRAModel):
    """Model N3: Equity risk LLM (shared base + LoRA adapter -> scalar SPY risk-on score)."""

    model_id = "N3"
    adapter_name = "N3"
    market = "equities"


class N4CryptoRiskLLMModel(_BaseNewsLoRAModel):
    """Model N4: Crypto risk LLM (shared base + LoRA adapter -> scalar BTC/USD risk-on score)."""

    model_id = "N4"
    adapter_name = "N4"
    market = "crypto"


class N5SectorIncreaseLLMModel(_BaseNewsLoRAModel):
    """Model N5: Sector increase LLM (shared base + LoRA adapter -> 11 sector ETF projected returns)."""

    model_id = "N5"
    adapter_name = "N5"
    market = "equities"


class N6CoinIncreaseLLMModel(_BaseNewsLoRAModel):
    """Model N6: Coin increase LLM (shared base + LoRA adapter -> approved coin projected returns)."""

    model_id = "N6"
    adapter_name = "N6"
    market = "crypto"


MODEL_CLASSES: dict[str, type[_BaseNewsLoRAModel]] = {
    "N3": N3EquityRiskLLMModel,
    "N4": N4CryptoRiskLLMModel,
    "N5": N5SectorIncreaseLLMModel,
    "N6": N6CoinIncreaseLLMModel,
}


def build_shared_n3_n6_models(
    config: dict[str, Any] | None = None,
    *,
    gate_path: Path | None = None,
    device_map: str = "auto",
) -> dict[str, _BaseNewsLoRAModel]:
    """Instantiate ONE shared causal LLM backbone and wrap it with all 4 task models N3-N6."""
    cfg = copy.deepcopy(config) if config is not None else load_n3_n6_config(tiny=True)
    backbone = build_shared_backbone(cfg, gate_path=gate_path, device_map=device_map)
    return {
        mid: MODEL_CLASSES[mid](config=cfg, shared_backbone=backbone)
        for mid in ADAPTER_NAMES
    }


def save_shared_n3_n6(models: dict[str, _BaseNewsLoRAModel], out_dir: Path | str) -> Path:
    """Save the shared base weights ONCE plus all 4 LoRA adapters and heads under ``out_dir``."""
    target = Path(out_dir)
    adapters_dir = target / "adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)

    ref = next(iter(models.values()))
    cfg = copy.deepcopy(ref.config)
    meta: dict[str, Any] = {
        "model_ids": [m for m in ADAPTER_NAMES if m in models],
        "config": cfg,
        "mode": ref.backbone_cfg.mode,
        "n_base_params": ref.count_base_parameters(),
        "adapters": {},
    }
    if ref.backbone_cfg.mode == "tiny_cpu":
        torch.save(ref.backbone.get_base_state_dict(), target / "base.pt")

    for mid in ADAPTER_NAMES:
        if mid not in models:
            continue
        m = models[mid]
        payload = m.adapter_payload()
        torch.save(payload, adapters_dir / f"{mid}.pt")
        meta["adapters"][mid] = {
            "asset_ids": list(m.asset_ids),
            "n_adapter_params": m.count_adapter_parameters(),
            "n_head_params": m.count_head_parameters(),
            "trained_through": m.trained_through.isoformat() if m.trained_through is not None else None,
        }

    (target / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return target


def load_shared_n3_n6(
    in_dir: Path | str,
    *,
    gate_path: Path | None = None,
    device_map: str = "auto",
) -> dict[str, _BaseNewsLoRAModel]:
    """Reload ONE shared base backbone + all saved adapters/heads from ``in_dir``."""
    target = Path(in_dir)
    meta = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
    cfg = copy.deepcopy(meta["config"])
    models = build_shared_n3_n6_models(cfg, gate_path=gate_path, device_map=device_map)
    ref = next(iter(models.values()))
    if ref.backbone_cfg.mode == "tiny_cpu":
        base_state = torch.load(target / "base.pt", map_location="cpu", weights_only=True)
        ref.backbone.load_base_state_dict(base_state)
        ref.backbone.to("cpu")
    ref.backbone.eval()

    adapters_dir = target / "adapters"
    for mid in meta.get("model_ids", []):
        p = adapters_dir / f"{mid}.pt"
        if p.is_file() and mid in models:
            payload = torch.load(p, map_location="cpu", weights_only=True)
            models[mid].load_adapter_payload(payload)
    return models
