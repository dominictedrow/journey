"""Stage B3 ``delta_mlp`` training, vote-panel backfill, and live scoring job.

Usage:
    python -m qt.models.delta_mlp.job --fit [--panel-dir data/vote_panel] [--llm-version 2]
    python -m qt.models.delta_mlp.job --backfill-panel --version 1 [--panel-dir data/vote_panel]
    python -m qt.models.delta_mlp.job --score --version 1 --run-id live_1 \
        --asof 2026-01-15T23:30:00Z
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg
import torch
from torch.utils.data import DataLoader

from qt.common.config import DeltaMlpCfg, Settings
from qt.common.paths import REPO_ROOT
from qt.features import catalog as catalog_mod
from qt.features import registry as feat_reg
from qt.features.matrix import features_asof
from qt.models import registry
from qt.models.delta_mlp.data import (
    DeltaMlpDataset,
    DigestRow,
    digest_vector_dim,
    encode_digest_record,
    fit_panel_feature_stats,
    holdout_cutoff_et,
    load_preholdout_digests_by_day,
    mentioned_mask_for_tickers,
)
from qt.models.delta_mlp.model import DeltaMlp, delta_mlp_loss
from qt.models.llm.infer import (
    DayDeltaResult,
    _recent_catalyst_assets,
    aggregate_day_deltas,
    apply_delta_to_panel,
    fresh_catalyst_flag,
    mutable_delta_feature_mask,
    standardize_panel,
    write_adjusted_features,
    write_risk_events,
)
from qt.models.train.device import detect
from qt.models.train.resources import check_start
from qt.models.votes.data import _atomic_save_npy, open_vote_panel

log = logging.getLogger(__name__)
NAME = "delta_mlp"
SLOT = "delta_mlp"


def _resolve_panel_dir(settings: Settings, panel_dir: Path | None = None) -> Path:
    if panel_dir is not None:
        return Path(panel_dir)
    p = Path(settings.config.models.votes.panel_dir)
    return p if p.is_absolute() else (REPO_ROOT / p)


def _resolve_llm_model_version(
    conn: psycopg.Connection,
    *,
    llm_model: str | None = None,
    llm_version: int | None = None,
) -> tuple[str | None, int | None]:
    """Resolve ``(llm_model, llm_version)`` from explicit args, active LLM slot, or DB."""
    if llm_model is not None and llm_version is not None:
        return str(llm_model), int(llm_version)

    active_llm = registry.active(conn, "llm")
    if active_llm is not None and not active_llm[0].startswith("stub_"):
        m = str(llm_model) if llm_model is not None else active_llm[0]
        v = int(llm_version) if llm_version is not None else int(active_llm[1])
        return m, v

    if llm_version is not None:
        row = conn.execute(
            "SELECT model, version FROM article_digest WHERE version = %s "
            "ORDER BY scored_at DESC LIMIT 1",
            (int(llm_version),),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT model, version FROM article_digest "
            "ORDER BY scored_at DESC, version DESC LIMIT 1"
        ).fetchone()
    if row is None or row[0] is None:
        return llm_model, llm_version
    return str(row[0]), int(row[1])


def _load_asset_tickers(conn: psycopg.Connection, asset_ids: Sequence[int]) -> list[str]:
    ids = [int(a) for a in asset_ids]
    if not ids:
        return []
    rows = conn.execute(
        "SELECT asset_id, ticker FROM assets WHERE asset_id = ANY(%s)",
        (ids,),
    ).fetchall()
    by_id = {int(r[0]): str(r[1]) for r in rows}
    return [by_id.get(aid, str(aid)) for aid in ids]


def _feature_keys_and_pins(
    settings: Settings,
    asset_features: Sequence[str],
    market_features: Sequence[str],
) -> tuple[list[tuple[str, int]], list[tuple[str, int]], dict[str, int]]:
    catalog_mod.register_all(settings.config.features)
    specs = feat_reg.current_specs()
    ver_by_name = {s.name: int(s.version) for s in specs}
    af_keys = [(str(n), ver_by_name.get(str(n), 1)) for n in asset_features]
    mf_keys = [(str(n), ver_by_name.get(str(n), 1)) for n in market_features]
    pins = {n: v for n, v in af_keys + mf_keys}
    return af_keys, mf_keys, pins


def _next_version(conn: psycopg.Connection, name: str = NAME) -> int:
    row = conn.execute(
        "SELECT COALESCE(MAX(version), 0) + 1 FROM model_registry WHERE name = %s",
        (name,),
    ).fetchone()
    return int(row[0]) if row else 1


def _walk_forward_day_split(
    dates: np.ndarray,
    valid_days: Sequence[int],
    *,
    val_frac: float,
    embargo_days: int,
) -> tuple[list[int], list[int]]:
    """Chronological day-level train/val split with an embargo gap (hard rule: no random splits)."""
    days_sorted = sorted({int(d) for d in valid_days})
    if len(days_sorted) < 2:
        raise ValueError(f"need at least 2 distinct digest days to split, got {len(days_sorted)}")
    n_val = max(1, int(round(len(days_sorted) * val_frac)))
    n_val = min(n_val, len(days_sorted) - 1)
    val_days = days_sorted[-n_val:]
    val_start = pd.Timestamp(dates[val_days[0]])
    cutoff = val_start - pd.Timedelta(days=int(embargo_days))
    train_days = [d for d in days_sorted[:-n_val] if pd.Timestamp(dates[d]) <= cutoff]
    if not train_days:
        raise ValueError(
            f"embargo_days={embargo_days} removed all training days; "
            "increase span or reduce embargo"
        )
    return train_days, val_days


def fit_delta_mlp(
    conn: psycopg.Connection,
    settings: Settings,
    *,
    panel_dir: Path | None = None,
    llm_model: str | None = None,
    llm_version: int | None = None,
    root: Path | None = None,
    skip_resource_check: bool = False,
) -> tuple[str, int, dict[str, Any]]:
    """Train ``DeltaMlp`` on pre-holdout digests -> next-session deltas and register it.

    NEVER calls ``registry.activate`` (activation is a manual gate).
    """
    if not skip_resource_check:
        check_start(settings.config.models.resources, datetime.now(UTC))

    cfg = settings.config.models.delta_mlp
    slot_cfg = settings.config.models.for_slot(SLOT)
    events = list(settings.config.models.llm.events)
    pdir = _resolve_panel_dir(settings, panel_dir)
    panel = open_vote_panel(pdir)

    llm_m, llm_v = _resolve_llm_model_version(
        conn, llm_model=llm_model, llm_version=llm_version
    )
    digests_by_day = load_preholdout_digests_by_day(conn, settings, llm_m, llm_v, panel)

    cutoff = holdout_cutoff_et(settings)
    cutoff_ns = np.datetime64(pd.Timestamp(cutoff).tz_convert("UTC").tz_localize(None), "ns")

    # Strict PIT: next-session target day (d + 1) must also be strictly pre-holdout.
    valid_days = [
        d
        for d in sorted(digests_by_day)
        if (d + 1) < panel.n_days and panel.dates[d + 1] < cutoff_ns
    ]
    if len(valid_days) < 2:
        raise ValueError(
            f"insufficient pre-holdout digest days with next-session targets: {len(valid_days)}"
        )

    train_days, val_days = _walk_forward_day_split(
        panel.dates,
        valid_days,
        val_frac=cfg.val_frac,
        embargo_days=cfg.embargo_days,
    )
    train_day_set = set(train_days)
    val_day_set = set(val_days)

    train_samples = [rec for d in train_days for rec in digests_by_day[d]]
    val_samples = [rec for d in val_days for rec in digests_by_day[d]]
    if not train_samples or not val_samples:
        raise ValueError(
            f"empty split: n_train={len(train_samples)}, n_val={len(val_samples)}"
        )

    # Fit per-feature (mean, std) strictly on training days (no lookahead).
    asset_mean, asset_std, market_mean, market_std = fit_panel_feature_stats(panel, train_days)

    asset_ids = [int(a) for a in panel.asset_ids]
    asset_tickers = _load_asset_tickers(conn, asset_ids)
    af_keys, mf_keys, pins = _feature_keys_and_pins(
        settings, panel.asset_features, panel.market_features
    )
    dig_in_dim = digest_vector_dim(events, cfg.keyword_hash_dim)

    train_ds = DeltaMlpDataset(
        train_samples,
        panel,
        asset_tickers,
        events,
        cfg.keyword_hash_dim,
        asset_mean,
        asset_std,
        market_mean,
        market_std,
        delta_clip=cfg.delta_clip,
    )
    val_ds = DeltaMlpDataset(
        val_samples,
        panel,
        asset_tickers,
        events,
        cfg.keyword_hash_dim,
        asset_mean,
        asset_std,
        market_mean,
        market_std,
        delta_clip=cfg.delta_clip,
    )

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.micro_batch,
        shuffle=True,
        generator=gen,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.micro_batch,
        shuffle=False,
        num_workers=0,
    )

    plan = detect(slot_cfg.gpu, "off")
    device = torch.device(plan.device)
    use_cuda = device.type == "cuda"

    model = DeltaMlp(
        n_asset_features=panel.n_asset_features,
        n_market_features=panel.n_market_features,
        digest_in_dim=dig_in_dim,
        cfg=cfg,
        dropout=slot_cfg.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=slot_cfg.lr,
        weight_decay=slot_cfg.weight_decay,
        fused=plan.fused_adamw or None,
    )
    acc_dtype = torch.float32 if device.type == "mps" else torch.float64

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    best_epoch = 0
    bad_epochs = 0
    last_train_loss = float("nan")
    epochs_ran = 0

    try:
        for epoch in range(1, slot_cfg.max_epochs + 1):
            epochs_ran = epoch
            model.train()
            tr_sum = torch.zeros((), dtype=acc_dtype, device=device)
            tr_n = 0
            for a_in, m_in, ment, dig, tgt_a, tgt_m in train_loader:
                bs = int(a_in.shape[0])
                a_in = a_in.to(device)
                m_in = m_in.to(device)
                ment = ment.to(device)
                dig = dig.to(device)
                tgt_a = tgt_a.to(device)
                tgt_m = tgt_m.to(device)

                optimizer.zero_grad(set_to_none=True)
                if use_cuda:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred_a, pred_m = model(a_in, m_in, ment, dig)
                        loss = delta_mlp_loss(
                            pred_a, pred_m, tgt_a, tgt_m, huber_delta=cfg.huber_delta
                        )
                else:
                    pred_a, pred_m = model(a_in, m_in, ment, dig)
                    loss = delta_mlp_loss(
                        pred_a, pred_m, tgt_a, tgt_m, huber_delta=cfg.huber_delta
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), slot_cfg.grad_clip)
                optimizer.step()

                tr_sum += loss.detach().to(acc_dtype) * bs
                tr_n += bs
            last_train_loss = float(tr_sum.item()) / max(1, tr_n)

            model.eval()
            va_sum = torch.zeros((), dtype=acc_dtype, device=device)
            va_n = 0
            with torch.no_grad():
                for a_in, m_in, ment, dig, tgt_a, tgt_m in val_loader:
                    bs = int(a_in.shape[0])
                    a_in = a_in.to(device)
                    m_in = m_in.to(device)
                    ment = ment.to(device)
                    dig = dig.to(device)
                    tgt_a = tgt_a.to(device)
                    tgt_m = tgt_m.to(device)
                    if use_cuda:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            pred_a, pred_m = model(a_in, m_in, ment, dig)
                            vloss = delta_mlp_loss(
                                pred_a, pred_m, tgt_a, tgt_m, huber_delta=cfg.huber_delta
                            )
                    else:
                        pred_a, pred_m = model(a_in, m_in, ment, dig)
                        vloss = delta_mlp_loss(
                            pred_a, pred_m, tgt_a, tgt_m, huber_delta=cfg.huber_delta
                        )
                    va_sum += vloss.detach().to(acc_dtype) * bs
                    va_n += bs
            val_loss = float(va_sum.item()) / max(1, va_n)

            log.info(
                "delta_mlp_epoch epoch=%d train_loss=%.6f val_loss=%.6f",
                epoch,
                last_train_loss,
                val_loss,
            )

            if val_loss + slot_cfg.min_delta < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(
                    {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                )
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= slot_cfg.patience:
                    break
    finally:
        model.to("cpu")
        del model, optimizer
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    version = _next_version(conn, NAME)
    conf: dict[str, Any] = {
        "delta_mlp": cfg.model_dump(mode="json"),
        "slot": slot_cfg.model_dump(mode="json"),
        "llm_model": llm_m,
        "llm_version": llm_v,
        "events": events,
    }
    metrics: dict[str, Any] = {
        "best_val_loss": float(best_val_loss),
        "last_train_loss": float(last_train_loss),
        "best_epoch": int(best_epoch),
        "epochs_ran": int(epochs_ran),
        "n_train_samples": int(len(train_samples)),
        "n_val_samples": int(len(val_samples)),
        "n_train_days": int(len(train_day_set)),
        "n_val_days": int(len(val_day_set)),
        "n_assets": int(len(asset_ids)),
        "n_asset_features": int(len(af_keys)),
        "n_market_features": int(len(mf_keys)),
    }

    model_dir = registry.register(
        conn,
        NAME,
        version,
        SLOT,
        conf,
        pins,
        metrics,
        root=root,
    )
    torch.save(best_state, model_dir / "weights.pt")
    np.savez(
        model_dir / "feature_std.npz",
        asset_mean=asset_mean.astype(np.float32),
        asset_std=asset_std.astype(np.float32),
        market_mean=market_mean.astype(np.float32),
        market_std=market_std.astype(np.float32),
    )
    schema = {
        "asset_ids": asset_ids,
        "asset_tickers": asset_tickers,
        "asset_feature_keys": [[k, v] for k, v in af_keys],
        "market_feature_keys": [[k, v] for k, v in mf_keys],
        "events": events,
        "keyword_hash_dim": int(cfg.keyword_hash_dim),
        "digest_in_dim": int(dig_in_dim),
        "llm_model": llm_m,
        "llm_version": llm_v,
    }
    (model_dir / "schema.json").write_text(
        json.dumps(schema, indent=2, sort_keys=True), encoding="utf-8"
    )
    return NAME, version, metrics


# ---------------------------------------------------------------- loading & inference helpers
@dataclass(frozen=True)
class LoadedDeltaMlp:
    model: DeltaMlp
    cfg: DeltaMlpCfg
    asset_ids: list[int]
    asset_tickers: list[str]
    asset_feature_keys: list[tuple[str, int]]
    market_feature_keys: list[tuple[str, int]]
    events: list[str]
    asset_mean: np.ndarray
    asset_std: np.ndarray
    market_mean: np.ndarray
    market_std: np.ndarray
    device: torch.device
    llm_model: str | None
    llm_version: int | None


def load_registered_delta_mlp(
    name: str,
    version: int,
    *,
    gpu: int | None = None,
    root: Path | None = None,
) -> LoadedDeltaMlp:
    """Load a registered ``delta_mlp`` bundle from ``models/<name>/<version>/``."""
    d = registry.model_dir(name, version, root)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    schema = json.loads((d / "schema.json").read_text(encoding="utf-8"))
    cfg = DeltaMlpCfg.model_validate(meta["config"]["delta_mlp"])

    stds = np.load(d / "feature_std.npz")
    asset_mean = stds["asset_mean"].astype(np.float32)
    asset_std = stds["asset_std"].astype(np.float32)
    market_mean = stds["market_mean"].astype(np.float32)
    market_std = stds["market_std"].astype(np.float32)

    asset_ids = [int(x) for x in schema["asset_ids"]]
    asset_tickers = [str(x) for x in schema["asset_tickers"]]
    af_keys = [(str(k[0]), int(k[1])) for k in schema["asset_feature_keys"]]
    mf_keys = [(str(k[0]), int(k[1])) for k in schema["market_feature_keys"]]
    events = [str(e) for e in schema["events"]]
    dig_in_dim = int(schema["digest_in_dim"])

    model = DeltaMlp(
        n_asset_features=len(af_keys),
        n_market_features=len(mf_keys),
        digest_in_dim=dig_in_dim,
        cfg=cfg,
        dropout=0.0,
    )
    state = torch.load(d / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    plan = detect(gpu, "off")
    device = torch.device(plan.device)
    model.to(device).eval()

    return LoadedDeltaMlp(
        model=model,
        cfg=cfg,
        asset_ids=asset_ids,
        asset_tickers=asset_tickers,
        asset_feature_keys=af_keys,
        market_feature_keys=mf_keys,
        events=events,
        asset_mean=asset_mean,
        asset_std=asset_std,
        market_mean=market_mean,
        market_std=market_std,
        device=device,
        llm_model=schema.get("llm_model"),
        llm_version=int(schema["llm_version"]) if schema.get("llm_version") is not None else None,
    )


@torch.no_grad()
def _predict_day_article_deltas(
    loaded: LoadedDeltaMlp,
    raw_assets: np.ndarray,
    raw_market: np.ndarray,
    digests: Sequence[DigestRow],
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Run ``DeltaMlp`` over one day's digests, returning ``(article_ids, per_a, per_m)``."""
    n_a = len(loaded.asset_ids)
    n_af = len(loaded.asset_feature_keys)
    n_mf = len(loaded.market_feature_keys)
    if not digests:
        return (
            [],
            np.zeros((0, n_a, n_af), dtype=np.float32),
            np.zeros((0, n_mf), dtype=np.float32),
        )

    in_a = standardize_panel(raw_assets, loaded.asset_mean, loaded.asset_std)
    in_m = standardize_panel(raw_market, loaded.market_mean, loaded.market_std)
    a_base = torch.as_tensor(in_a, dtype=torch.float32, device=loaded.device).unsqueeze(0)
    m_base = torch.as_tensor(in_m, dtype=torch.float32, device=loaded.device).unsqueeze(0)

    mb = max(1, int(loaded.cfg.micro_batch))
    use_cuda = loaded.device.type == "cuda"
    a_chunks: list[np.ndarray] = []
    m_chunks: list[np.ndarray] = []
    art_ids: list[int] = [int(r.article_id) for r in digests]

    for start in range(0, len(digests), mb):
        chunk = digests[start : start + mb]
        b = len(chunk)
        ment_np = np.stack(
            [mentioned_mask_for_tickers(r.tickers, loaded.asset_tickers) for r in chunk],
            axis=0,
        )
        dig_np = np.stack(
            [
                encode_digest_record(
                    r.sentiment,
                    r.event_type,
                    r.keywords,
                    loaded.events,
                    loaded.cfg.keyword_hash_dim,
                )
                for r in chunk
            ],
            axis=0,
        )
        ment_t = torch.from_numpy(ment_np).to(device=loaded.device, dtype=torch.bool)
        dig_t = torch.from_numpy(dig_np).to(device=loaded.device, dtype=torch.float32)
        a_t = a_base.expand(b, -1, -1)
        m_t = m_base.expand(b, -1)

        if use_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_a, pred_m = loaded.model(a_t, m_t, ment_t, dig_t)
        else:
            pred_a, pred_m = loaded.model(a_t, m_t, ment_t, dig_t)
        a_chunks.append(pred_a.detach().float().cpu().numpy())
        m_chunks.append(pred_m.detach().float().cpu().numpy())

    out_a = np.concatenate(a_chunks, axis=0)
    out_m = np.concatenate(m_chunks, axis=0)
    asset_mut = mutable_delta_feature_mask([k[0] for k in loaded.asset_feature_keys])
    market_mut = mutable_delta_feature_mask([k[0] for k in loaded.market_feature_keys])
    out_a[:, :, ~asset_mut] = 0.0
    out_m[:, ~market_mut] = 0.0
    return art_ids, out_a, out_m


# ---------------------------------------------------------------- backfill_vote_panel_deltas
@torch.no_grad()
def backfill_vote_panel_deltas(
    conn: psycopg.Connection,
    settings: Settings,
    name: str,
    version: int,
    *,
    panel_dir: Path | None = None,
    llm_model: str | None = None,
    llm_version: int | None = None,
    root: Path | None = None,
) -> dict[str, int]:
    """Score all pre-holdout days in ``panel_dir`` and atomically update adj/news_meta arrays."""
    slot_cfg = settings.config.models.for_slot(SLOT)
    loaded = load_registered_delta_mlp(name, version, gpu=slot_cfg.gpu, root=root)
    use_cuda = loaded.device.type == "cuda"
    pdir = _resolve_panel_dir(settings, panel_dir)
    panel = open_vote_panel(pdir)

    try:
        llm_m = llm_model if llm_model is not None else loaded.llm_model
        llm_v = llm_version if llm_version is not None else loaded.llm_version
        if llm_m is None or llm_v is None:
            llm_m, llm_v = _resolve_llm_model_version(conn, llm_model=llm_m, llm_version=llm_v)

        digests_by_day = load_preholdout_digests_by_day(conn, settings, llm_m, llm_v, panel)
        cutoff = holdout_cutoff_et(settings)
        cutoff_ns = np.datetime64(pd.Timestamp(cutoff).tz_convert("UTC").tz_localize(None), "ns")

        n_t = panel.n_days
        n_a = panel.n_assets
        cfg = loaded.cfg

        # Build output arrays in memory (copying existing adj/news_meta so any post-cutoff
        # rows remain untouched).
        out_adj_a = np.array(panel.adj_asset, dtype=np.float32, copy=True)
        out_adj_m = np.array(panel.adj_market, dtype=np.float32, copy=True)
        out_news_meta = np.array(panel.news_meta, dtype=np.float32, copy=True)

        asset_fnames = [k[0] for k in loaded.asset_feature_keys]
        market_fnames = [k[0] for k in loaded.market_feature_keys]
        cat_history: deque[np.ndarray] = deque(maxlen=max(0, cfg.catalyst_days - 1))
        days_scored = 0
        days_with_news = 0
        articles_scored = 0

        for t in range(n_t):
            if panel.dates[t] >= cutoff_ns:
                continue
            days_scored += 1
            raw_a = np.asarray(panel.raw_asset[t], dtype=np.float32)
            raw_m = np.asarray(panel.raw_market[t], dtype=np.float32)
            day_digs = digests_by_day.get(t, [])

            if day_digs:
                days_with_news += 1
                articles_scored += len(day_digs)
                art_ids, per_a, per_m = _predict_day_article_deltas(loaded, raw_a, raw_m, day_digs)
                res = aggregate_day_deltas(
                    art_ids,
                    per_a,
                    per_m,
                    delta_clip=cfg.delta_clip,
                    delta_top_frac=cfg.delta_top_frac,
                    catalyst_top_frac=cfg.catalyst_top_frac,
                    risk_article_share=cfg.risk_article_share,
                )
                out_adj_a[t] = apply_delta_to_panel(
                    raw_a,
                    res.asset_delta,
                    feature_std=loaded.asset_std,
                    feature_names=asset_fnames,
                ).astype(np.float32)
                out_adj_m[t] = apply_delta_to_panel(
                    raw_m,
                    res.market_delta,
                    feature_std=loaded.market_std,
                    feature_names=market_fnames,
                ).astype(np.float32)
                cat_flags = fresh_catalyst_flag(
                    list(cat_history), res.catalyst_today, catalyst_days=cfg.catalyst_days
                )
                out_news_meta[t, :, 0] = res.news_shock
                out_news_meta[t, :, 1] = cat_flags.astype(np.float32)
                out_news_meta[t, :, 2] = 1.0
                if cfg.catalyst_days > 1:
                    cat_history.append(res.catalyst_today)
            else:
                out_adj_a[t] = raw_a
                out_adj_m[t] = raw_m
                empty_cat = np.zeros((n_a,), dtype=bool)
                cat_flags = fresh_catalyst_flag(
                    list(cat_history), empty_cat, catalyst_days=cfg.catalyst_days
                )
                out_news_meta[t, :, 0] = 0.0
                out_news_meta[t, :, 1] = cat_flags.astype(np.float32)
                out_news_meta[t, :, 2] = 0.0
                if cfg.catalyst_days > 1:
                    cat_history.append(empty_cat)

        # Release read-only memmap handles before atomic file replacement (required on Windows).
        del panel
        gc.collect()

        _atomic_save_npy(out_adj_a, pdir / "adj_asset.npy")
        _atomic_save_npy(out_adj_m, pdir / "adj_market.npy")
        _atomic_save_npy(out_news_meta, pdir / "news_meta.npy")

        return {
            "days_scored": days_scored,
            "days_with_news": days_with_news,
            "articles_scored": articles_scored,
        }
    finally:
        del loaded
        if use_cuda:
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- live score_day
def _panel_from_db(
    conn: psycopg.Connection,
    asof: datetime,
    loaded: LoadedDeltaMlp,
    lookback_days: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fetch PIT raw feature panel at ``asof`` matching the registered ``delta_mlp`` schema."""
    all_keys = list(dict.fromkeys(loaded.asset_feature_keys + loaded.market_feature_keys))
    mat = features_asof(conn, asof, all_keys, lookback=timedelta(days=lookback_days))

    n_a = len(loaded.asset_ids)
    n_af = len(loaded.asset_feature_keys)
    n_mf = len(loaded.market_feature_keys)
    asset_vals = np.full((n_a, n_af), np.nan, dtype=np.float32)
    market_vals = np.full((n_mf,), np.nan, dtype=np.float32)

    all_names = [k[0] for k in all_keys]
    multi = {n for n in all_names if all_names.count(n) > 1}
    col_of = lambda n, v: f"{n}@v{v}" if n in multi else n  # noqa: E731

    for j, (fname, fver) in enumerate(loaded.market_feature_keys):
        c = col_of(fname, fver)
        if c in mat.market.index:
            market_vals[j] = float(mat.market.loc[c])

    if not mat.assets.empty:
        aid_pos = {aid: i for i, aid in enumerate(loaded.asset_ids)}
        for j, (fname, fver) in enumerate(loaded.asset_feature_keys):
            c = col_of(fname, fver)
            if c not in mat.assets.columns:
                continue
            for aid, val in mat.assets[c].items():
                pos = aid_pos.get(int(aid))
                if pos is not None:
                    asset_vals[pos, j] = float(val)

    return asset_vals, market_vals


def _load_window_digests(
    conn: psycopg.Connection,
    asof: datetime,
    window_hours: int,
    llm_model: str | None,
    llm_version: int | None,
) -> list[DigestRow]:
    """Load today's ``article_digest`` rows released in ``(asof - window_hours, asof]``."""
    lo = asof - timedelta(hours=int(window_hours))
    clauses = ["a.released_at > %s", "a.released_at <= %s"]
    params: list[Any] = [lo, asof]
    if llm_model is not None and llm_version is not None:
        clauses.append("d.model = %s AND d.version = %s")
        params.extend([str(llm_model), int(llm_version)])

    sql = (
        "SELECT d.article_id, a.released_at, d.tickers, d.keywords, d.sentiment, d.event_type "
        "FROM article_digest d JOIN articles a USING (article_id) "
        f"WHERE {' AND '.join(clauses)} "
        "ORDER BY a.released_at ASC, d.article_id ASC"
    )
    rows = conn.execute(sql, tuple(params)).fetchall()
    return [
        DigestRow(
            article_id=int(r[0]),
            released_at=r[1],
            day_idx=0,
            tickers=tuple(str(t) for t in (r[2] or ())),
            keywords=tuple(str(k).strip() for k in (r[3] or ()) if k and str(k).strip()),
            sentiment=float(r[4]) if r[4] is not None else 0.0,
            event_type=str(r[5] or "other"),
        )
        for r in rows
    ]


@torch.no_grad()
def score_day(
    conn: psycopg.Connection,
    settings: Settings,
    name: str,
    version: int,
    run_id: str,
    asof: datetime,
    *,
    root: Path | None = None,
) -> DayDeltaResult:
    """Live scoring for ``slots.run_chain``: reads today's digests, writes risk + adj features."""
    slot_cfg = settings.config.models.for_slot(SLOT)
    loaded = load_registered_delta_mlp(name, version, gpu=slot_cfg.gpu, root=root)
    use_cuda = loaded.device.type == "cuda"
    try:
        cfg = loaded.cfg
        raw_assets, raw_market = _panel_from_db(
            conn, asof, loaded, lookback_days=cfg.lookback_days
        )

        # Prefer active non-stub LLM model/version; otherwise fall back to schema's LLM.
        active_llm = registry.active(conn, "llm")
        if active_llm is not None and not active_llm[0].startswith("stub_"):
            llm_m, llm_v = active_llm[0], int(active_llm[1])
        else:
            llm_m, llm_v = loaded.llm_model, loaded.llm_version

        digests = _load_window_digests(
            conn,
            asof,
            settings.config.models.news.window_hours,
            llm_m,
            llm_v,
        )
        art_ids, per_a, per_m = _predict_day_article_deltas(
            loaded, raw_assets, raw_market, digests
        )
        result = aggregate_day_deltas(
            art_ids,
            per_a,
            per_m,
            delta_clip=cfg.delta_clip,
            delta_top_frac=cfg.delta_top_frac,
            catalyst_top_frac=cfg.catalyst_top_frac,
            risk_article_share=cfg.risk_article_share,
        )

        write_risk_events(conn, run_id, result.risk_events)

        offset = cfg.news_feature_version_offset
        prev_cat_ids = _recent_catalyst_assets(conn, asof, cfg.catalyst_days, 1 + offset)
        prev_cat_mask = np.array([aid in prev_cat_ids for aid in loaded.asset_ids], dtype=bool)
        catalyst_flags = prev_cat_mask | result.catalyst_today

        asset_fnames = [k[0] for k in loaded.asset_feature_keys]
        market_fnames = [k[0] for k in loaded.market_feature_keys]
        adj_assets = apply_delta_to_panel(
            raw_assets,
            result.asset_delta,
            feature_std=loaded.asset_std,
            feature_names=asset_fnames,
        )
        adj_market = apply_delta_to_panel(
            raw_market,
            result.market_delta,
            feature_std=loaded.market_std,
            feature_names=market_fnames,
        )

        write_adjusted_features(
            conn,
            asof,
            run_id,
            asset_ids=loaded.asset_ids,
            asset_feature_keys=loaded.asset_feature_keys,
            market_feature_keys=loaded.market_feature_keys,
            adjusted_assets=adj_assets,
            adjusted_market=adj_market,
            news_shock=result.news_shock,
            catalyst_flags=catalyst_flags,
            news_available=result.news_available,
            version_offset=offset,
        )
        return result
    finally:
        del loaded
        if use_cuda:
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    from qt.common import config
    from qt.common import logging as qtlog
    from qt.db import conn as dbconn

    ap = argparse.ArgumentParser(prog="python -m qt.models.delta_mlp.job")
    ap.add_argument("--fit", action="store_true", help="train and register a new delta_mlp version")
    ap.add_argument(
        "--backfill-panel",
        action="store_true",
        help="score pre-holdout vote_panel days and update adj_asset/adj_market/news_meta",
    )
    ap.add_argument("--score", action="store_true", help="run live score_day for one decision time")
    ap.add_argument("--panel-dir", type=Path, default=None, help="override vote_panel directory")
    ap.add_argument("--llm-version", type=int, default=None, help="LLM version in article_digest")
    ap.add_argument("--version", type=int, default=None, help="delta_mlp version to run")
    ap.add_argument(
        "--asof", type=datetime.fromisoformat, default=None, help="ISO asof for --score"
    )
    ap.add_argument("--run-id", type=str, default=None, help="run_id for --score")
    a = ap.parse_args(argv)

    if not (a.fit or a.backfill_panel or a.score):
        ap.error("nothing to do: pass --fit, --backfill-panel, or --score")

    settings = config.load()
    connect = lambda: dbconn.connect(settings)  # noqa: E731
    qtlog.setup(settings, connect=connect)

    with connect() as conn:
        if a.fit:
            name, ver, metrics = fit_delta_mlp(
                conn,
                settings,
                panel_dir=a.panel_dir,
                llm_version=a.llm_version,
            )
            conn.commit()
            print(json.dumps({"name": name, "version": ver, "metrics": metrics}, indent=2))
            if not (a.backfill_panel or a.score):
                return 0
            if a.version is None:
                a.version = ver

        if a.backfill_panel:
            ver = a.version
            if ver is None:
                act = registry.active(conn, SLOT)
                if act is None or act[0].startswith("stub_"):
                    ap.error("--backfill-panel requires --version when no delta_mlp is active")
                name_bp, ver = act
            else:
                name_bp = NAME
            summary = backfill_vote_panel_deltas(
                conn,
                settings,
                name_bp,
                int(ver),
                panel_dir=a.panel_dir,
                llm_version=a.llm_version,
            )
            print(json.dumps({"name": name_bp, "version": int(ver), **summary}, indent=2))

        if a.score:
            if a.asof is None or not a.run_id:
                ap.error("--score requires --asof and --run-id")
            asof = a.asof.replace(tzinfo=a.asof.tzinfo or UTC)
            ver = a.version
            if ver is None:
                act = registry.active(conn, SLOT)
                if act is None or act[0].startswith("stub_"):
                    ap.error("--score requires --version when no delta_mlp is active")
                name_sc, ver = act
            else:
                name_sc = NAME
            res = score_day(conn, settings, name_sc, int(ver), a.run_id, asof)
            conn.commit()
            print(
                json.dumps(
                    {
                        "name": name_sc,
                        "version": int(ver),
                        "news_available": res.news_available,
                        "n_risk_events": len(res.risk_events),
                    },
                    indent=2,
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
