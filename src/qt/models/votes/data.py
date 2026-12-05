"""Shared on-disk memmap feature panel & target loader for Phase 9 vote models (D-083, D-085).

Instead of materializing a 7 GB+ flat matrix per model/window, we export ONE versioned panel:
- ``raw_asset.npy``:  ``(T, A, Fa)`` float16/float32 raw asset features
- ``adj_asset.npy``:  ``(T, A, Fa)`` float16/float32 LLM-adjusted asset features (falls back to raw)
- ``raw_market.npy``: ``(T, Fm)``    float32 raw market-level features
- ``adj_market.npy``: ``(T, Fm)``    float32 LLM-adjusted market features (falls back to raw)
- ``news_meta.npy``:  ``(T, A, 3)``  float32 ``[news_shock, news_catalyst, news_available]``
- ``meta.json``:      dates (ISO UTC), asset_ids, asset_features, market_features, feature_families

Each vote model opens the panel read-only (``mmap_mode="r"``) and slices ``5d`` or ``64d`` windows
on the fly per micro-batch, keeping CPU RSS well under ``resources.ram_cap_gb`` (4 GB).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg

from qt.common.config import Settings
from qt.labels.build import MARKET_NAME

NEWS_META_COLS = ("news_shock", "news_catalyst", "news_available")


@dataclass
class VotePanel:
    """Read-only handle to the shared on-disk vote feature panel."""

    dates: np.ndarray  # (T,) datetime64[ns] UTC
    asset_ids: np.ndarray  # (A,) int64
    asset_features: list[str]
    market_features: list[str]
    feature_families: dict[str, str]
    raw_asset: np.ndarray  # (T, A, Fa)
    adj_asset: np.ndarray  # (T, A, Fa)
    raw_market: np.ndarray  # (T, Fm)
    adj_market: np.ndarray  # (T, Fm)
    news_meta: np.ndarray  # (T, A, 3)

    @property
    def n_days(self) -> int:
        return int(len(self.dates))

    @property
    def n_assets(self) -> int:
        return int(len(self.asset_ids))

    @property
    def n_asset_features(self) -> int:
        return len(self.asset_features)

    @property
    def n_market_features(self) -> int:
        return len(self.market_features)

    def day_index(self, asof: datetime | pd.Timestamp) -> int:
        """Return the latest panel day index ``<= asof`` (strict PIT), or -1 if none."""
        ts = pd.Timestamp(asof)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        target = np.datetime64(ts.tz_localize(None), "ns")
        idx = int(np.searchsorted(self.dates, target, side="right")) - 1
        return idx

    def slice_window(self, arr: np.ndarray, day_idx: int, window: int) -> np.ndarray:
        """Left-pad with NaN if ``day_idx + 1 < window``; returns ``(window, ...)`` float32."""
        start = day_idx - window + 1
        if start >= 0:
            return np.asarray(arr[start : day_idx + 1], dtype=np.float32)
        pad = -start
        tail = np.asarray(arr[0 : day_idx + 1], dtype=np.float32)
        out = np.full((window, *arr.shape[1:]), np.nan, dtype=np.float32)
        out[pad:] = tail
        return out


def _atomic_save_npy(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.npy")
    np.save(tmp, arr)
    tmp.replace(path)


def export_vote_panel(
    panel_dir: Path,
    *,
    dates: list[datetime] | np.ndarray,
    asset_ids: list[int] | np.ndarray,
    asset_features: list[str],
    market_features: list[str],
    feature_families: dict[str, str],
    raw_asset: np.ndarray,
    adj_asset: np.ndarray,
    raw_market: np.ndarray,
    adj_market: np.ndarray,
    news_meta: np.ndarray,
) -> Path:
    """Atomically write the shared vote panel arrays and metadata to ``panel_dir``."""
    panel_dir.mkdir(parents=True, exist_ok=True)
    d_idx = pd.DatetimeIndex(pd.to_datetime(dates, utc=True)).as_unit("ns")
    _atomic_save_npy(np.asarray(raw_asset, dtype=np.float32), panel_dir / "raw_asset.npy")
    _atomic_save_npy(np.asarray(adj_asset, dtype=np.float32), panel_dir / "adj_asset.npy")
    _atomic_save_npy(np.asarray(raw_market, dtype=np.float32), panel_dir / "raw_market.npy")
    _atomic_save_npy(np.asarray(adj_market, dtype=np.float32), panel_dir / "adj_market.npy")
    _atomic_save_npy(np.asarray(news_meta, dtype=np.float32), panel_dir / "news_meta.npy")
    meta = {
        "dates": [ts.isoformat() for ts in d_idx],
        "asset_ids": [int(a) for a in asset_ids],
        "asset_features": list(asset_features),
        "market_features": list(market_features),
        "feature_families": dict(feature_families),
    }
    meta_path = panel_dir / "meta.json"
    tmp = meta_path.with_name(f"meta.json.tmp{os.getpid()}")
    tmp.write_text(json.dumps(meta), encoding="utf-8")
    tmp.replace(meta_path)
    return panel_dir


def open_vote_panel(panel_dir: Path) -> VotePanel:
    """Open an exported vote panel read-only via memory-mapped arrays."""
    meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
    dates = (
        pd.DatetimeIndex(pd.to_datetime(meta["dates"], utc=True))
        .as_unit("ns")
        .tz_localize(None)
        .to_numpy()
    )
    return VotePanel(
        dates=dates,
        asset_ids=np.asarray(meta["asset_ids"], dtype=np.int64),
        asset_features=list(meta["asset_features"]),
        market_features=list(meta["market_features"]),
        feature_families=dict(meta.get("feature_families", {})),
        raw_asset=np.load(panel_dir / "raw_asset.npy", mmap_mode="r"),
        adj_asset=np.load(panel_dir / "adj_asset.npy", mmap_mode="r"),
        raw_market=np.load(panel_dir / "raw_market.npy", mmap_mode="r"),
        adj_market=np.load(panel_dir / "adj_market.npy", mmap_mode="r"),
        news_meta=np.load(panel_dir / "news_meta.npy", mmap_mode="r"),
    )


def build_vote_panel_from_db(
    conn: psycopg.Connection,
    settings: Settings,
    panel_dir: Path,
    *,
    chunk_days: int = 30,
) -> VotePanel:
    """Stream raw + news-adjusted features from Postgres in UTC chunks into ``panel_dir``."""
    from qt.features import catalog
    from qt.features import registry as feat_reg

    catalog.register_all(settings.config.features)
    specs = feat_reg.current_specs()
    asset_specs = [s for s in specs if s.kind == "asset"]
    market_specs = [s for s in specs if s.kind == "market"]
    asset_features = sorted(s.name for s in asset_specs)
    market_features = sorted(s.name for s in market_specs)
    families = {s.name: s.group for s in specs}
    af_idx = {n: i for i, n in enumerate(asset_features)}
    mf_idx = {n: i for i, n in enumerate(market_features)}
    nm_idx = {n: i for i, n in enumerate(NEWS_META_COLS)}
    offset = settings.config.models.llm.infer.news_feature_version_offset

    # Distinct decision timestamps and tracked assets
    asof_rows = conn.execute("SELECT DISTINCT asof FROM features ORDER BY asof").fetchall()
    if not asof_rows:
        raise ValueError("features table is empty; cannot build vote panel")
    dates = [r[0] for r in asof_rows]
    # Psycopg returns tz-aware UTC datetimes; dict lookup by datetime directly avoids
    # constructing 100M+ pd.Timestamp objects inside the streaming loop.
    date_to_i: dict[datetime, int] = {d: i for i, d in enumerate(dates)}

    asset_rows = conn.execute(
        "SELECT asset_id FROM assets WHERE asset_id > 0 ORDER BY asset_id"
    ).fetchall()
    asset_ids = [int(r[0]) for r in asset_rows]
    asset_to_j = {a: j for j, a in enumerate(asset_ids)}

    n_t, n_a, n_fa, n_fm = len(dates), len(asset_ids), len(asset_features), len(market_features)
    panel_dir.mkdir(parents=True, exist_ok=True)
    # Write directly to memmaps so RAM stays well below resources.ram_cap_gb (4 GB).
    raw_asset_p = panel_dir / "raw_asset.npy"
    adj_asset_p = panel_dir / "adj_asset.npy"
    raw_asset = np.lib.format.open_memmap(
        raw_asset_p, mode="w+", dtype=np.float32, shape=(n_t, n_a, n_fa)
    )
    adj_asset = np.lib.format.open_memmap(
        adj_asset_p, mode="w+", dtype=np.float32, shape=(n_t, n_a, n_fa)
    )
    raw_asset[:] = np.nan
    adj_asset[:] = np.nan
    raw_market = np.full((n_t, n_fm), np.nan, dtype=np.float32)
    adj_market = np.full((n_t, n_fm), np.nan, dtype=np.float32)
    news_meta = np.zeros((n_t, n_a, 3), dtype=np.float32)

    raw_versions = {s.name: s.version for s in specs}
    adj_versions = {s.name: s.version + offset for s in specs}

    # Stream in UTC date chunks to stay strictly within RAM cap.
    n_chunks = (n_t + chunk_days - 1) // chunk_days
    for chunk_idx, start_i in enumerate(range(0, n_t, chunk_days), 1):
        lo = dates[start_i]
        hi = dates[min(start_i + chunk_days - 1, n_t - 1)]
        with conn.cursor() as cur:
            cur.execute(
                "SELECT asof, asset_id, feature_name, feature_version, value "
                "FROM features WHERE asof >= %s AND asof <= %s",
                (lo, hi),
            )
            while True:
                batch = cur.fetchmany(100_000)
                if not batch:
                    break
                for asof, aid, fname, fver, val in batch:
                    if val is None:
                        continue
                    ti = date_to_i.get(asof)
                    if ti is None:
                        continue
                    v = float(val)
                    if fname in nm_idx and aid in asset_to_j:
                        news_meta[ti, asset_to_j[aid], nm_idx[fname]] = v
                        continue
                    if aid == 0:
                        k = mf_idx.get(fname)
                        if k is None:
                            continue
                        if fver == raw_versions.get(fname):
                            raw_market[ti, k] = v
                        elif fver == adj_versions.get(fname):
                            adj_market[ti, k] = v
                    else:
                        j = asset_to_j.get(aid)
                        k = af_idx.get(fname)
                        if j is None or k is None:
                            continue
                        if fver == raw_versions.get(fname):
                            raw_asset[ti, j, k] = v
                        elif fver == adj_versions.get(fname):
                            adj_asset[ti, j, k] = v
        if chunk_idx % 10 == 0 or chunk_idx == n_chunks:
            print(f"vote_panel: chunk {chunk_idx}/{n_chunks} ({hi.date()})", flush=True)

    # Fallback: where adjusted value is absent (pre-news history), adjusted == raw (Δ = 0).
    for start_i in range(0, n_t, chunk_days):
        end_i = min(start_i + chunk_days, n_t)
        ra = raw_asset[start_i:end_i]
        aa = adj_asset[start_i:end_i]
        adj_asset[start_i:end_i] = np.where(np.isfinite(aa), aa, ra)
    raw_asset.flush()
    adj_asset.flush()
    del raw_asset, adj_asset

    adj_market = np.where(np.isfinite(adj_market), adj_market, raw_market)
    _atomic_save_npy(raw_market, panel_dir / "raw_market.npy")
    _atomic_save_npy(adj_market, panel_dir / "adj_market.npy")
    _atomic_save_npy(news_meta, panel_dir / "news_meta.npy")
    d_idx = pd.DatetimeIndex(pd.to_datetime(dates, utc=True)).as_unit("ns")
    meta = {
        "dates": [ts.isoformat() for ts in d_idx],
        "asset_ids": [int(a) for a in asset_ids],
        "asset_features": list(asset_features),
        "market_features": list(market_features),
        "feature_families": dict(families),
    }
    meta_path = panel_dir / "meta.json"
    tmp = meta_path.with_name(f"meta.json.tmp{os.getpid()}")
    tmp.write_text(json.dumps(meta), encoding="utf-8")
    tmp.replace(meta_path)
    return open_vote_panel(panel_dir)


@dataclass(frozen=True)
class VoteTargets:
    """Labeled ``(day, market)`` rows for walk-forward training and OOF evaluation."""

    asofs: list[datetime]
    day_indices: np.ndarray  # (N,) int64 index into VotePanel.dates
    markets: list[str]  # (N,) "equity" | "crypto"
    decision: np.ndarray  # (N,) datetime64[D]
    known: np.ndarray  # (N,) datetime64[D]
    y: np.ndarray  # (N,) int64 in {-1, 0, +1}

    def __len__(self) -> int:
        return int(len(self.y))


def load_market_cash_targets(
    conn: psycopg.Connection,
    settings: Settings,
    panel: VotePanel,
) -> VoteTargets:
    """Load all ``market_cash`` labels for equity + crypto aligned to ``panel`` days."""
    rows_out: list[tuple[datetime, int, str, Any, Any, int]] = []
    for market, sym in settings.config.labels.market_labels.items():
        q_rows = conn.execute(
            "SELECT l.decision_at, l.known_at, l.label "
            "FROM labels l JOIN assets a USING (asset_id) "
            "WHERE l.label_name = %s AND l.version = %s AND a.ticker IN (%s, %s) "
            "ORDER BY l.decision_at",
            (MARKET_NAME, settings.config.labels.version, sym, f"{sym}/USD"),
        ).fetchall()
        for dec_at, known_at, label in q_rows:
            di = panel.day_index(dec_at)
            if di < 0:
                continue
            rows_out.append((dec_at, di, market, dec_at, known_at, int(label)))

    rows_out.sort(key=lambda r: (r[0], r[2]))
    if not rows_out:
        return VoteTargets(
            asofs=[],
            day_indices=np.zeros(0, dtype=np.int64),
            markets=[],
            decision=np.zeros(0, dtype="datetime64[D]"),
            known=np.zeros(0, dtype="datetime64[D]"),
            y=np.zeros(0, dtype=np.int64),
        )
    return VoteTargets(
        asofs=[r[0] for r in rows_out],
        day_indices=np.array([r[1] for r in rows_out], dtype=np.int64),
        markets=[r[2] for r in rows_out],
        decision=np.array(
            [pd.Timestamp(r[3]).tz_convert("UTC").date() for r in rows_out],
            dtype="datetime64[D]",
        ),
        known=np.array(
            [pd.Timestamp(r[4]).tz_convert("UTC").date() for r in rows_out],
            dtype="datetime64[D]",
        ),
        y=np.array([r[5] for r in rows_out], dtype=np.int64),
    )
