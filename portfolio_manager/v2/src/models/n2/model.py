"""Hierarchical Transformer architecture and BaseV2Model wrapper for Model N2 (Market decider).

Architecture (per docs/PLAN.md):
1. Article-level text encoder produces a vector per article (reusing N1's encoder building
   blocks with N2's OWN independent weights — ``mode="hf"`` for ModernBERT/DeBERTa or
   ``mode="tiny_cpu"`` for pure-PyTorch hashed-token Transformer).
2. Each article vector is multiplied by N1's continuous relevance weight ``w in [0, 1]``.
   Missing/skipped N1 scores fall back to a learned scalar weight ``sigmoid(missing_n1_logit)``
   plus a learned 0/1 missing-flag embedding.
3. A time-ordered cross-article causal Transformer aggregates the sequence starting from a
   learnable ``[EMPTY_SUMMARY]`` token at index 0 (guaranteeing zero NaNs even when there are
   0 articles).
4. A dual binary head emits ``(trade_equities_prob, trade_crypto_prob)`` in ``[0, 1]``.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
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
from src.models.n1.model import HashedTransformerTextEncoder, HFTextEncoder
from src.models.n2.dataset import align_articles_and_n1_scores, collate_n2_windows
from src.paths import CONFIGS_DIR

DEFAULT_N2_CONFIG_PATH = CONFIGS_DIR / "models" / "n2.yaml"


def load_n2_config(path: Path | str | None = None, *, tiny: bool = False) -> dict[str, Any]:
    """Load N2 YAML configuration; when tiny=True, overlay the offline tiny_cpu architecture."""
    cfg_path = Path(path) if path is not None else DEFAULT_N2_CONFIG_PATH
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if tiny and "tiny_cpu" in cfg:
        cfg = copy.deepcopy(cfg)
        tiny_cfg = dict(cfg["tiny_cpu"])
        cfg["mode"] = str(tiny_cfg.get("mode", "tiny_cpu"))
        inp = cfg.setdefault("inputs", {})
        inp["max_seq_len"] = int(tiny_cfg.get("max_seq_len", 32))
        inp["max_articles"] = int(tiny_cfg.get("max_articles", 12))
        arch = dict(cfg.get("architecture", {}))
        arch.update(tiny_cfg)
        cfg["architecture"] = arch
    return cfg


@dataclass
class N2Config:
    mode: str = "tiny_cpu"
    max_seq_len: int = 32
    max_articles: int = 12
    vocab_size: int = 1024
    article_d_model: int = 24
    article_n_heads: int = 2
    article_n_layers: int = 1
    article_d_ff: int = 48
    article_chunk_size: int = 16
    d_model: int = 24
    n_heads: int = 2
    n_layers: int = 1
    d_ff: int = 48
    dropout: float = 0.0
    head_hidden: int = 32
    hf_backbone: str = "microsoft/deberta-v3-small"
    load_pretrained: bool = False
    hf_config_dict: dict[str, Any] | None = None

    @classmethod
    def from_yaml_dict(cls, cfg: dict[str, Any]) -> "N2Config":
        inp = cfg.get("inputs", {})
        arch = cfg.get("architecture", {})
        mode = str(cfg.get("mode", arch.get("mode", "tiny_cpu"))).lower()
        if mode not in ("tiny_cpu", "hf"):
            raise ValueError(f"Unsupported N2 mode '{mode}'. Expected 'tiny_cpu' or 'hf'.")
        return cls(
            mode=mode,
            max_seq_len=int(inp.get("max_seq_len", arch.get("max_seq_len", 32))),
            max_articles=int(inp.get("max_articles", arch.get("max_articles", 12))),
            vocab_size=int(arch.get("vocab_size", 1024)),
            article_d_model=int(arch.get("article_d_model", 24)),
            article_n_heads=int(arch.get("article_n_heads", 2)),
            article_n_layers=int(arch.get("article_n_layers", 1)),
            article_d_ff=int(arch.get("article_d_ff", 48)),
            article_chunk_size=int(arch.get("article_chunk_size", 16)),
            d_model=int(arch.get("d_model", 24)),
            n_heads=int(arch.get("n_heads", 2)),
            n_layers=int(arch.get("n_layers", 1)),
            d_ff=int(arch.get("d_ff", 48)),
            dropout=float(arch.get("dropout", 0.0)),
            head_hidden=int(arch.get("head_hidden", 32)),
            hf_backbone=str(arch.get("hf_backbone", "microsoft/deberta-v3-small")),
            load_pretrained=bool(arch.get("load_pretrained", mode == "hf")),
            hf_config_dict=arch.get("hf_config_dict"),
        )


class HierarchicalMarketDeciderNet(nn.Module):
    """Two-level hierarchical Transformer: article encoder -> N1 weighting -> causal aggregator."""

    def __init__(self, cfg: N2Config) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model ({cfg.d_model}) must be divisible by n_heads ({cfg.n_heads}).")

        self.article_encoder: nn.Module
        if cfg.mode == "tiny_cpu":
            self.article_encoder = HashedTransformerTextEncoder(
                vocab_size=cfg.vocab_size,
                max_seq_len=cfg.max_seq_len,
                d_model=cfg.article_d_model,
                n_heads=cfg.article_n_heads,
                n_layers=cfg.article_n_layers,
                d_ff=cfg.article_d_ff,
                dropout=cfg.dropout,
                out_dim=cfg.d_model,
            )
        else:
            self.article_encoder = HFTextEncoder(
                backbone_name=cfg.hf_backbone,
                load_pretrained=cfg.load_pretrained,
                hf_config_dict=cfg.hf_config_dict,
                out_dim=cfg.d_model,
            )

        # Learned fallback weight (in (0, 1)) + 0/1 flag embedding when N1 score is missing.
        self.missing_n1_logit = nn.Parameter(torch.tensor(0.0))
        self.n1_missing_emb = nn.Embedding(2, cfg.d_model)
        self.time_proj = nn.Linear(1, cfg.d_model)

        # Position 0 holds [EMPTY_SUMMARY], positions 1..max_articles hold chronological articles.
        self.empty_summary_token = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.pos_emb = nn.Embedding(cfg.max_articles + 1, cfg.d_model)
        self.seq_in_norm = nn.LayerNorm(cfg.d_model)
        self.seq_drop = nn.Dropout(cfg.dropout)

        cross_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cross_article_encoder = nn.TransformerEncoder(
            cross_layer,
            num_layers=cfg.n_layers,
            enable_nested_tensor=False,
        )
        self.seq_out_norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.head_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.head_hidden, 2),
        )

    def _encode_valid_articles(
        self,
        flat_ids: torch.Tensor,
        flat_mask: torch.Tensor,
    ) -> torch.Tensor:
        chunk = max(0, int(self.cfg.article_chunk_size))
        n = int(flat_ids.shape[0])
        if n == 0:
            return flat_ids.new_zeros((0, self.cfg.d_model), dtype=torch.float32)
        if chunk == 0 or n <= chunk:
            return self.article_encoder(flat_ids, flat_mask)
        parts = [
            self.article_encoder(flat_ids[i : i + chunk], flat_mask[i : i + chunk])
            for i in range(0, n, chunk)
        ]
        return torch.cat(parts, dim=0)

    def encode_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        article_mask: torch.Tensor,
        rel_weights: torch.Tensor,
        n1_missing: torch.Tensor,
        time_deltas: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass returning dual logits ``(B, 2)`` for ``[equities, crypto]``."""
        bsz, m_slots, seq_len = input_ids.shape
        device = input_ids.device

        if m_slots > self.cfg.max_articles:
            # Keep the most recent max_articles while preserving chronological order.
            input_ids = input_ids[:, -self.cfg.max_articles :, :]
            attention_mask = attention_mask[:, -self.cfg.max_articles :, :]
            article_mask = article_mask[:, -self.cfg.max_articles :]
            rel_weights = rel_weights[:, -self.cfg.max_articles :]
            n1_missing = n1_missing[:, -self.cfg.max_articles :]
            time_deltas = time_deltas[:, -self.cfg.max_articles :]
            m_slots = self.cfg.max_articles

        art_valid = article_mask.to(dtype=torch.bool)
        flat_valid = art_valid.reshape(-1)
        art_vecs = self.empty_summary_token.new_zeros((bsz * m_slots, self.cfg.d_model))

        if flat_valid.any():
            valid_ids = input_ids.reshape(bsz * m_slots, seq_len)[flat_valid]
            valid_attn = attention_mask.reshape(bsz * m_slots, seq_len)[flat_valid]
            encoded_valid = self._encode_valid_articles(valid_ids, valid_attn).to(dtype=art_vecs.dtype)
            art_vecs = art_vecs.clone()
            art_vecs[flat_valid] = encoded_valid

        art_vecs = art_vecs.reshape(bsz, m_slots, self.cfg.d_model)

        # Multiply each article vector by N1's relevance weight (learned fallback when missing).
        safe_rw = torch.nan_to_num(rel_weights.to(dtype=art_vecs.dtype), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        safe_mf = torch.nan_to_num(n1_missing.to(dtype=art_vecs.dtype), nan=1.0, posinf=1.0, neginf=1.0).clamp(0.0, 1.0)
        safe_td = torch.nan_to_num(time_deltas.to(dtype=art_vecs.dtype), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

        fallback_w = torch.sigmoid(self.missing_n1_logit).to(dtype=art_vecs.dtype)
        eff_weight = torch.where(safe_mf > 0.5, fallback_w, safe_rw)
        weighted_vecs = art_vecs * eff_weight.unsqueeze(-1)

        art_tokens = (
            weighted_vecs
            + self.time_proj(safe_td.unsqueeze(-1))
            + self.n1_missing_emb((safe_mf > 0.5).to(dtype=torch.long))
        )
        art_tokens = art_tokens * art_valid.to(dtype=art_vecs.dtype).unsqueeze(-1)

        # Prepend [EMPTY_SUMMARY] at index 0 so causal attention never has an all-masked row.
        empty_tok = self.empty_summary_token.expand(bsz, 1, self.cfg.d_model)
        seq = torch.cat([empty_tok, art_tokens], dim=1)  # (B, 1 + M, d_model)
        total_len = 1 + m_slots

        pos_ids = torch.arange(total_len, device=device).unsqueeze(0).expand(bsz, total_len)
        seq = self.seq_drop(self.seq_in_norm(seq + self.pos_emb(pos_ids)))

        valid_seq = torch.cat([torch.ones((bsz, 1), dtype=torch.bool, device=device), art_valid], dim=1)
        pad_mask = ~valid_seq
        causal_mask = torch.triu(torch.ones((total_len, total_len), dtype=torch.bool, device=device), diagonal=1)

        h = self.seq_out_norm(
            self.cross_article_encoder(seq, mask=causal_mask, src_key_padding_mask=pad_mask)
        )

        # Gather hidden state at the latest valid article (or index 0 when a run has 0 articles).
        slot_positions = torch.arange(1, total_len, device=device).unsqueeze(0).expand(bsz, m_slots)
        last_idx = torch.where(art_valid, slot_positions, torch.zeros_like(slot_positions)).max(dim=1).values
        pooled = h[torch.arange(bsz, device=device), last_idx]
        return self.head(pooled)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        article_mask: torch.Tensor,
        rel_weights: torch.Tensor,
        n1_missing: torch.Tensor,
        time_deltas: torch.Tensor,
    ) -> torch.Tensor:
        return torch.sigmoid(
            self.encode_logits(input_ids, attention_mask, article_mask, rel_weights, n1_missing, time_deltas)
        )


class N2MarketDeciderModel(BaseV2Model):
    """Portfolio Manager v2 wrapper for Model N2 (Market decider)."""

    model_id = "N2"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        resolved = config if config is not None else load_n2_config(tiny=True)
        super().__init__(resolved)
        self.output_names = self.spec.output_names  # ("trade_equities_prob", "trade_crypto_prob")
        self.equities_asset_id = str(self.config.get("equities_asset_id", "SPY"))
        self.crypto_asset_id = str(self.config.get("crypto_asset_id", "BTC/USD"))
        self.arch_cfg = N2Config.from_yaml_dict(self.config)
        self.net = HierarchicalMarketDeciderNet(self.arch_cfg)
        self.tokenizer: Any = None
        if self.arch_cfg.mode == "hf" and self.arch_cfg.load_pretrained and self.arch_cfg.hf_config_dict is None:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.arch_cfg.hf_backbone)
        self.trained_through: pd.Timestamp | None = None

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def _collate(self, windows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        vocab = self.arch_cfg.vocab_size
        if self.arch_cfg.mode == "hf" and self.tokenizer is None:
            vocab = int((self.arch_cfg.hf_config_dict or {}).get("vocab_size", 1024))
        arrays = collate_n2_windows(
            windows,
            max_articles=self.arch_cfg.max_articles,
            max_seq_len=self.arch_cfg.max_seq_len,
            vocab_size=vocab,
            tokenizer=self.tokenizer,
        )
        return {k: torch.from_numpy(v) for k, v in arrays.items()}

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        resolved_device = enforce_cpu_when_locked(device)
        if smoke:
            resolved_device = "cpu"
        torch_dev = torch.device(resolved_device)

        windows = list(dataset.get("windows", []))
        raw_targets = dataset.get("targets")
        if raw_targets is None or len(windows) == 0:
            raise ValueError("N2 dataset must contain non-empty 'windows' and 'targets'.")
        y_np = np.asarray(raw_targets, dtype=np.float32).reshape(-1, 2)
        if y_np.shape[0] != len(windows):
            raise ValueError(f"N2 windows length ({len(windows)}) != targets rows ({y_np.shape[0]}).")
        y_np = np.clip(np.nan_to_num(y_np, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

        t_cfg = self.config.get("smoke_training" if smoke else "training", {})
        lr = float(t_cfg.get("lr", 0.006 if smoke else 3e-5))
        weight_decay = float(t_cfg.get("weight_decay", 0.0 if smoke else 0.01))
        batch_size = max(1, int(t_cfg.get("batch_size", 16 if smoke else 8)))
        max_epochs = int(t_cfg.get("max_epochs", 100 if smoke else 8))
        grad_clip = float(t_cfg.get("grad_clip_norm", 1.0))
        seed = int(t_cfg.get("seed", 42))
        pw_eq = float(t_cfg.get("pos_weight_equities", 1.0))
        pw_cr = float(t_cfg.get("pos_weight_crypto", 1.0))

        torch.manual_seed(seed)
        batch = {k: v.to(torch_dev) for k, v in self._collate(windows).items()}
        y = torch.from_numpy(y_np).to(torch_dev)
        pos_weight = torch.tensor([pw_eq, pw_cr], dtype=torch.float32, device=torch_dev)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        self.net.to(torch_dev)
        self.net.train()
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        n_samples = int(y.shape[0])

        with torch.no_grad():
            init_logits = self.net.encode_logits(**batch)
            init_probs = torch.sigmoid(init_logits)
            initial_loss = float(criterion(init_logits, y).item())
            initial_acc = float(((init_probs >= 0.5).to(y.dtype) == (y >= 0.5).to(y.dtype)).to(torch.float32).mean().item())

        gen = torch.Generator(device="cpu").manual_seed(seed)
        final_batch_loss = initial_loss
        for _ in range(max_epochs):
            perm = torch.randperm(n_samples, generator=gen).to(torch_dev)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                logits = self.net.encode_logits(**{k: v[idx] for k, v in batch.items()})
                loss = criterion(logits, y[idx])
                loss.backward()
                if grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=grad_clip)
                optimizer.step()
                final_batch_loss = float(loss.item())

        self.net.eval()
        with torch.no_grad():
            final_logits = self.net.encode_logits(**batch)
            final_probs = torch.sigmoid(final_logits)
            final_loss = float(criterion(final_logits, y).item())
            preds_bin = (final_probs >= 0.5).to(y.dtype)
            targ_bin = (y >= 0.5).to(y.dtype)
            final_acc = float((preds_bin == targ_bin).to(torch.float32).mean().item())
            eq_acc = float((preds_bin[:, 0] == targ_bin[:, 0]).to(torch.float32).mean().item())
            cr_acc = float((preds_bin[:, 1] == targ_bin[:, 1]).to(torch.float32).mean().item())
            loss_red = (initial_loss - final_loss) / max(initial_loss, 1e-12)

        if dataset.get("trained_through") is not None:
            self.trained_through = _to_utc_ts(dataset["trained_through"])

        return {
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "final_batch_loss": final_batch_loss,
            "loss_reduction_frac": float(loss_red),
            "initial_acc": initial_acc,
            "final_acc": final_acc,
            "equities_acc": eq_acc,
            "crypto_acc": cr_acc,
            "epochs": float(max_epochs),
            "n_samples": float(n_samples),
            "n_params": float(self.count_parameters()),
        }

    def predict_window(self, window: dict[str, Any]) -> tuple[np.ndarray, bool]:
        """Run single aligned window -> ``(probs float64 [2], window_missing bool)``."""
        batch = self._collate([window])
        device = next(self.net.parameters()).device
        self.net.eval()
        with torch.no_grad():
            probs = self.net(**{k: v.to(device) for k, v in batch.items()})
        vals = probs.detach().cpu().to(torch.float64).numpy().reshape(2)
        if not np.isfinite(vals).all():
            raise RuntimeError("N2 produced non-finite probability output(s).")
        vals = np.clip(vals, 0.0, 1.0)
        return vals, bool(window.get("window_missing", True))

    def predict(
        self,
        *,
        run_time: pd.Timestamp,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Validate wiring and return 2-row SCORES_SCHEMA DataFrame for N2."""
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

        n1_scores = (score_inputs or {}).get("N1")
        articles_df = (raw_inputs or {}).get("filtered_articles")
        inp = self.config.get("inputs", {})
        window = align_articles_and_n1_scores(
            articles_df,
            n1_scores,
            rt,
            include_date=bool(inp.get("include_date", True)),
            include_symbols=bool(inp.get("include_symbols", True)),
            max_articles=self.arch_cfg.max_articles,
            lookback_days=float(inp.get("lookback_days", 2.0)),
            reject_future_articles=True,
        )
        probs, win_missing = self.predict_window(window)
        mf_int = 1 if win_missing else 0

        df = pd.DataFrame(
            {
                "run_time": [rt, rt],
                "model_id": [self.model_id, self.model_id],
                "output_name": [self.output_names[0], self.output_names[1]],
                "asset_id": [self.equities_asset_id, self.crypto_asset_id],
                "value": np.array([float(probs[0]), float(probs[1])], dtype=np.float64),
                "missing_flag": np.array([mf_int, mf_int], dtype=np.int8),
                "fold_id": [str(fold_id), str(fold_id)],
                "trained_through": [tt, tt],
            }
        )[list(SCORES_COLUMNS)]
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        validate_scores(df, enforce_oof_gap=True, allow_live=is_live)
        return df

    def save(self, path: Path | str) -> Path:
        out_path = Path(path)
        cfg_copy = copy.deepcopy(self.config)
        if isinstance(self.net.article_encoder, HFTextEncoder):
            cfg_copy.setdefault("architecture", {})["hf_config_dict"] = self.net.article_encoder.hf_config_dict
            cfg_copy.setdefault("architecture", {})["load_pretrained"] = False

        meta = {
            "model_id": self.model_id,
            "config": cfg_copy,
            "arch_cfg": asdict(self.arch_cfg),
            "trained_through": self.trained_through.isoformat() if self.trained_through is not None else None,
            "n_params": self.count_parameters(),
        }
        state_cpu = {k: v.detach().cpu() for k, v in self.net.state_dict().items()}
        if out_path.suffix == ".pt":
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": state_cpu, "metadata": meta}, out_path)
            return out_path
        out_path.mkdir(parents=True, exist_ok=True)
        torch.save(state_cpu, out_path / "weights.pt")
        (out_path / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(str(out_path / "tokenizer"))
        return out_path

    @classmethod
    def load(cls, path: Path | str) -> "N2MarketDeciderModel":
        in_path = Path(path)
        tok_dir: Path | None = None
        if in_path.is_file():
            payload = torch.load(in_path, map_location="cpu", weights_only=True)
            state_dict = payload["state_dict"]
            meta = payload["metadata"]
        else:
            state_dict = torch.load(in_path / "weights.pt", map_location="cpu", weights_only=True)
            meta = json.loads((in_path / "metadata.json").read_text(encoding="utf-8"))
            cand = in_path / "tokenizer"
            if cand.is_dir():
                tok_dir = cand

        cfg = copy.deepcopy(meta["config"])
        if str(cfg.get("mode", "")).lower() == "hf":
            cfg.setdefault("architecture", {})["load_pretrained"] = False

        model = cls(config=cfg)
        model.net.load_state_dict(state_dict)
        model.net.to("cpu")
        model.net.eval()
        if tok_dir is not None:
            from transformers import AutoTokenizer

            model.tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
        if meta.get("trained_through") is not None:
            model.trained_through = _to_utc_ts(meta["trained_through"])
        return model
