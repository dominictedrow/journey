"""Text encoder architectures and BaseV2Model wrapper for Model N1 (News filter).

Supports two modes:
- ``mode="hf"``: HuggingFace ModernBERT (``answerdotai/ModernBERT-base``, Apache-2.0) or
  DeBERTa-v3 (``microsoft/deberta-v3-small``, MIT) backbone for real training after the
  data gate is signed. Also supports offline config construction + offline reload with
  zero internet downloads.
- ``mode="tiny_cpu"``: Lightweight pure-PyTorch hashed-token Transformer text encoder
  (BSD-3-Clause PyTorch primitives only, zero network calls) for fast CPU smoke tests.

Output is a continuous relevance score in ``[0, 1]`` per article (kept as a weight for
downstream models N2-N6, not a hard cutoff).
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
from src.models.n1.dataset import articles_df_to_records, tokenize_hashed_texts
from src.paths import CONFIGS_DIR

DEFAULT_N1_CONFIG_PATH = CONFIGS_DIR / "models" / "n1.yaml"


def load_n1_config(path: Path | str | None = None, *, tiny: bool = False) -> dict[str, Any]:
    """Load N1 YAML configuration; when tiny=True, overlay the offline tiny_cpu architecture."""
    cfg_path = Path(path) if path is not None else DEFAULT_N1_CONFIG_PATH
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if tiny and "tiny_cpu" in cfg:
        cfg = copy.deepcopy(cfg)
        tiny_cfg = dict(cfg["tiny_cpu"])
        cfg["mode"] = str(tiny_cfg.get("mode", "tiny_cpu"))
        cfg.setdefault("inputs", {})["max_seq_len"] = int(tiny_cfg.get("max_seq_len", 48))
        arch = dict(cfg.get("architecture", {}))
        arch.update(tiny_cfg)
        cfg["architecture"] = arch
    return cfg


def empty_scores_df() -> pd.DataFrame:
    """Return an empty DataFrame with exact frozen SCORES_SCHEMA column names and dtypes."""
    df = pd.DataFrame(columns=list(SCORES_COLUMNS))
    df["value"] = df["value"].astype("float64")
    df["missing_flag"] = df["missing_flag"].astype("int8")
    return coerce_utc_timestamps(df, ("run_time", "trained_through"))


@dataclass
class N1Config:
    mode: str = "tiny_cpu"
    max_seq_len: int = 48
    vocab_size: int = 1024
    d_model: int = 32
    n_heads: int = 2
    n_layers: int = 1
    d_ff: int = 64
    dropout: float = 0.0
    head_hidden: int = 32
    hf_backbone: str = "answerdotai/ModernBERT-base"
    load_pretrained: bool = False
    hf_config_dict: dict[str, Any] | None = None

    @classmethod
    def from_yaml_dict(cls, cfg: dict[str, Any]) -> "N1Config":
        inp = cfg.get("inputs", {})
        arch = cfg.get("architecture", {})
        mode = str(cfg.get("mode", arch.get("mode", "tiny_cpu"))).lower()
        if mode not in ("tiny_cpu", "hf"):
            raise ValueError(f"Unsupported N1 mode '{mode}'. Expected 'tiny_cpu' or 'hf'.")
        return cls(
            mode=mode,
            max_seq_len=int(inp.get("max_seq_len", arch.get("max_seq_len", 48))),
            vocab_size=int(arch.get("vocab_size", 1024)),
            d_model=int(arch.get("d_model", 32)),
            n_heads=int(arch.get("n_heads", 2)),
            n_layers=int(arch.get("n_layers", 1)),
            d_ff=int(arch.get("d_ff", 64)),
            dropout=float(arch.get("dropout", 0.0)),
            head_hidden=int(arch.get("head_hidden", 32)),
            hf_backbone=str(arch.get("hf_backbone", "answerdotai/ModernBERT-base")),
            load_pretrained=bool(arch.get("load_pretrained", mode == "hf")),
            hf_config_dict=arch.get("hf_config_dict"),
        )


def masked_mean_pool(hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    """Safely mean-pool token hidden states using boolean/binary ``attn_mask`` (1 = valid)."""
    mask_f = attn_mask.to(dtype=hidden.dtype)
    if mask_f.shape[1] > 0:
        # Ensure position 0 is always included if a row happens to be all-masked.
        row_sums = mask_f.sum(dim=1, keepdim=True)
        empty_rows = (row_sums < 0.5).squeeze(-1)
        if empty_rows.any():
            mask_f = mask_f.clone()
            mask_f[empty_rows, 0] = 1.0
    denom = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    return (hidden * mask_f.unsqueeze(-1)).sum(dim=1) / denom


class HashedTransformerTextEncoder(nn.Module):
    """Lightweight pure-PyTorch hashed-token Transformer encoder (zero internet downloads)."""

    def __init__(
        self,
        *,
        vocab_size: int = 1024,
        max_seq_len: int = 48,
        d_model: int = 32,
        n_heads: int = 2,
        n_layers: int = 1,
        d_ff: int = 64,
        dropout: float = 0.0,
        out_dim: int | None = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.out_dim = out_dim if out_dim is not None else d_model

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.in_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.pool_proj = nn.Sequential(
            nn.Linear(2 * d_model, self.out_dim),
            nn.GELU(),
            nn.LayerNorm(self.out_dim),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, L)`` token IDs and valid mask (`True`=valid) to ``(B, out_dim)``."""
        bsz, seq_len = input_ids.shape
        if seq_len > self.max_seq_len:
            input_ids = input_ids[:, : self.max_seq_len]
            attention_mask = attention_mask[:, : self.max_seq_len]
            seq_len = self.max_seq_len

        valid = attention_mask.to(dtype=torch.bool).clone()
        # Defensive guard: PyTorch attention produces NaN if an entire row is masked out.
        valid[:, 0] = True
        pad_mask = ~valid

        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.token_emb(input_ids.clamp(0, self.vocab_size - 1)) + self.pos_emb(pos_ids)
        x = self.in_drop(self.in_norm(x))
        h = self.out_norm(self.encoder(x, src_key_padding_mask=pad_mask))

        cls_vec = h[:, 0, :]
        mean_vec = masked_mean_pool(h, valid)
        return self.pool_proj(torch.cat([cls_vec, mean_vec], dim=-1))


class HFTextEncoder(nn.Module):
    """HuggingFace ModernBERT / DeBERTa-v3 text encoder wrapper.

    Supports both pretrained loading (real training after data gate sign-off) and
    config-only construction (offline architecture checks and weight reloads).
    """

    def __init__(
        self,
        *,
        backbone_name: str,
        load_pretrained: bool = True,
        hf_config_dict: dict[str, Any] | None = None,
        out_dim: int | None = None,
    ) -> None:
        super().__init__()
        from transformers import AutoConfig, AutoModel

        self.backbone_name = backbone_name
        if hf_config_dict is not None:
            cfg_copy = dict(hf_config_dict)
            model_type = str(cfg_copy.pop("model_type"))
            hf_cfg = AutoConfig.for_model(model_type, **cfg_copy)
            self.backbone = AutoModel.from_config(hf_cfg)
        elif load_pretrained:
            self.backbone = AutoModel.from_pretrained(backbone_name)
            hf_cfg = self.backbone.config
        else:
            hf_cfg = AutoConfig.from_pretrained(backbone_name, local_files_only=True)
            self.backbone = AutoModel.from_config(hf_cfg)

        self.hf_config_dict = self.backbone.config.to_dict()
        hidden_size = int(getattr(self.backbone.config, "hidden_size"))
        self.hidden_size = hidden_size
        self.out_dim = out_dim if out_dim is not None else hidden_size
        self.proj: nn.Module = (
            nn.Identity()
            if self.out_dim == hidden_size
            else nn.Sequential(nn.Linear(hidden_size, self.out_dim), nn.GELU(), nn.LayerNorm(self.out_dim))
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        valid = attention_mask.to(dtype=torch.long).clone()
        valid[:, 0] = 1
        outputs = self.backbone(input_ids=input_ids, attention_mask=valid)
        last_hidden = outputs.last_hidden_state
        pooled = masked_mean_pool(last_hidden, valid)
        return self.proj(pooled)


class N1NewsFilterNet(nn.Module):
    """Relevance scoring network: text encoder + MLP head -> sigmoid in ``[0, 1]``."""

    def __init__(self, cfg: N1Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder: nn.Module
        if cfg.mode == "tiny_cpu":
            self.encoder = HashedTransformerTextEncoder(
                vocab_size=cfg.vocab_size,
                max_seq_len=cfg.max_seq_len,
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_layers=cfg.n_layers,
                d_ff=cfg.d_ff,
                dropout=cfg.dropout,
                out_dim=cfg.d_model,
            )
            enc_dim = cfg.d_model
        else:
            self.encoder = HFTextEncoder(
                backbone_name=cfg.hf_backbone,
                load_pretrained=cfg.load_pretrained,
                hf_config_dict=cfg.hf_config_dict,
                out_dim=None,
            )
            enc_dim = int(self.encoder.out_dim)

        self.head = nn.Sequential(
            nn.Linear(enc_dim, cfg.head_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.head_hidden, 1),
        )

    def encode_logits(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        vec = self.encoder(input_ids, attention_mask)
        return self.head(vec).squeeze(-1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.encode_logits(input_ids, attention_mask))


class N1NewsFilterModel(BaseV2Model):
    """Portfolio Manager v2 wrapper for Model N1 (News filter)."""

    model_id = "N1"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        resolved = config if config is not None else load_n1_config(tiny=True)
        super().__init__(resolved)
        self.output_name = self.spec.output_names[0]  # "relevance"
        self.arch_cfg = N1Config.from_yaml_dict(self.config)
        self.net = N1NewsFilterNet(self.arch_cfg)
        self.tokenizer: Any = None
        if self.arch_cfg.mode == "hf" and self.arch_cfg.load_pretrained and self.arch_cfg.hf_config_dict is None:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.arch_cfg.hf_backbone)
        self.trained_through: pd.Timestamp | None = None

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def _tokenize(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = self.arch_cfg.max_seq_len
        if self.arch_cfg.mode == "hf" and self.tokenizer is not None:
            enc = self.tokenizer(
                texts,
                padding="max_length",
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            return enc["input_ids"].to(torch.long), enc["attention_mask"].to(torch.bool)
        if self.arch_cfg.mode == "hf":
            # Fallback deterministic hashed ids bounded by backbone vocab_size (offline HF tests).
            hf_vocab = int((self.arch_cfg.hf_config_dict or {}).get("vocab_size", 1024))
            ids_np, mask_np = tokenize_hashed_texts(texts, vocab_size=hf_vocab, max_seq_len=max_len)
            return torch.from_numpy(ids_np), torch.from_numpy(mask_np)
        ids_np, mask_np = tokenize_hashed_texts(
            texts,
            vocab_size=self.arch_cfg.vocab_size,
            max_seq_len=max_len,
        )
        return torch.from_numpy(ids_np), torch.from_numpy(mask_np)

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        resolved_device = enforce_cpu_when_locked(device)
        if smoke:
            resolved_device = "cpu"
        torch_dev = torch.device(resolved_device)

        texts = list(dataset.get("texts", []))
        raw_targets = dataset.get("targets")
        if raw_targets is None or len(texts) == 0:
            raise ValueError("N1 dataset must contain non-empty 'texts' and 'targets'.")
        y_np = np.asarray(raw_targets, dtype=np.float32).reshape(-1)
        if len(y_np) != len(texts):
            raise ValueError(f"N1 texts length ({len(texts)}) != targets length ({len(y_np)}).")
        y_np = np.clip(np.nan_to_num(y_np, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

        t_cfg = self.config.get("smoke_training" if smoke else "training", {})
        loss_type = str(t_cfg.get("loss", "bce")).lower()
        lr = float(t_cfg.get("lr", 0.005 if smoke else 2e-5))
        weight_decay = float(t_cfg.get("weight_decay", 0.0 if smoke else 0.01))
        batch_size = max(1, int(t_cfg.get("batch_size", 16)))
        max_epochs = int(t_cfg.get("max_epochs", 80 if smoke else 5))
        grad_clip = float(t_cfg.get("grad_clip_norm", 1.0))
        seed = int(t_cfg.get("seed", 42))

        torch.manual_seed(seed)
        if self.arch_cfg.mode == "tiny_cpu":
            # Reset weights deterministically when running from a fresh smoke fit? No, keep caller state.
            pass

        input_ids, attn_mask = self._tokenize(texts)
        input_ids = input_ids.to(torch_dev)
        attn_mask = attn_mask.to(torch_dev)
        y = torch.from_numpy(y_np).to(torch_dev)

        self.net.to(torch_dev)
        self.net.train()

        def _compute_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            if loss_type == "bce":
                return nn.functional.binary_cross_entropy_with_logits(logits, target)
            probs = torch.sigmoid(logits)
            if loss_type == "mse":
                return nn.functional.mse_loss(probs, target)
            if loss_type == "huber":
                return nn.functional.huber_loss(probs, target, delta=0.25)
            raise ValueError(f"Unsupported N1 loss '{loss_type}'. Expected 'bce', 'mse', or 'huber'.")

        optimizer = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        n_samples = int(y.shape[0])

        with torch.no_grad():
            init_logits = self.net.encode_logits(input_ids, attn_mask)
            init_probs = torch.sigmoid(init_logits)
            initial_loss = float(_compute_loss(init_logits, y).item())
            initial_mse = float(nn.functional.mse_loss(init_probs, y).item())

        gen = torch.Generator(device="cpu").manual_seed(seed)
        final_batch_loss = initial_loss
        for _ in range(max_epochs):
            perm = torch.randperm(n_samples, generator=gen).to(torch_dev)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                logits = self.net.encode_logits(input_ids[idx], attn_mask[idx])
                loss = _compute_loss(logits, y[idx])
                loss.backward()
                if grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=grad_clip)
                optimizer.step()
                final_batch_loss = float(loss.item())

        self.net.eval()
        with torch.no_grad():
            final_logits = self.net.encode_logits(input_ids, attn_mask)
            final_probs = torch.sigmoid(final_logits)
            final_loss = float(_compute_loss(final_logits, y).item())
            final_mse = float(nn.functional.mse_loss(final_probs, y).item())
            y_var = float(((y - y.mean()) ** 2).mean().item())
            r2 = 1.0 - (final_mse / y_var) if y_var > 1e-12 else 0.0
            loss_red = (initial_loss - final_loss) / max(initial_loss, 1e-12)
            mse_red = (initial_mse - final_mse) / max(initial_mse, 1e-12)

        if dataset.get("trained_through") is not None:
            self.trained_through = _to_utc_ts(dataset["trained_through"])

        return {
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "final_batch_loss": final_batch_loss,
            "initial_mse": initial_mse,
            "final_mse": final_mse,
            "loss_reduction_frac": float(loss_red),
            "mse_reduction_frac": float(mse_red),
            "r2": float(r2),
            "epochs": float(max_epochs),
            "n_samples": float(n_samples),
            "n_params": float(self.count_parameters()),
        }

    def predict_articles(
        self,
        articles_df: pd.DataFrame | None,
        *,
        run_time: pd.Timestamp | str | None = None,
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Return ``(article_ids, relevance_scores [0, 1], missing_flags int8)``."""
        inp = self.config.get("inputs", {})
        article_ids, texts, missing_flags = articles_df_to_records(
            articles_df,
            run_time=run_time,
            include_date=bool(inp.get("include_date", True)),
            include_symbols=bool(inp.get("include_symbols", True)),
            reject_future=True,
        )
        if len(article_ids) == 0:
            return [], np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.int8)

        device = next(self.net.parameters()).device
        self.net.eval()
        infer_bs = max(1, int(self.config.get("inference", {}).get("batch_size", 64)))
        prob_chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), infer_bs):
                b_ids, b_mask = self._tokenize(texts[start : start + infer_bs])
                b_probs = self.net(b_ids.to(device), b_mask.to(device))
                prob_chunks.append(b_probs.detach().cpu().to(torch.float64).numpy().reshape(-1))
        vals = np.concatenate(prob_chunks, axis=0) if prob_chunks else np.zeros((0,), dtype=np.float64)
        if not np.isfinite(vals).all():
            raise RuntimeError("N1 produced non-finite relevance score(s).")
        vals = np.clip(vals, 0.0, 1.0)
        return article_ids, vals, missing_flags

    def predict(
        self,
        *,
        run_time: pd.Timestamp,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Validate wiring and return article-level SCORES_SCHEMA DataFrame (`asset_id=article_id`)."""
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

        articles_df = (raw_inputs or {}).get("articles_since_last_run")
        article_ids, vals, missing_flags = self.predict_articles(articles_df, run_time=rt)
        if len(article_ids) == 0:
            return empty_scores_df()

        df = pd.DataFrame(
            {
                "run_time": [rt] * len(article_ids),
                "model_id": [self.model_id] * len(article_ids),
                "output_name": [self.output_name] * len(article_ids),
                "asset_id": article_ids,
                "value": vals.astype(np.float64),
                "missing_flag": missing_flags.astype(np.int8),
                "fold_id": [str(fold_id)] * len(article_ids),
                "trained_through": [tt] * len(article_ids),
            }
        )[list(SCORES_COLUMNS)]
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        validate_scores(df, enforce_oof_gap=True, allow_live=is_live)
        return df

    def save(self, path: Path | str) -> Path:
        out_path = Path(path)
        cfg_copy = copy.deepcopy(self.config)
        if isinstance(self.net.encoder, HFTextEncoder):
            cfg_copy.setdefault("architecture", {})["hf_config_dict"] = self.net.encoder.hf_config_dict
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
    def load(cls, path: Path | str) -> "N1NewsFilterModel":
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
