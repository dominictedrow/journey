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
import logging
import os
import warnings
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import psycopg

from qt.common.config import Settings
from qt.common.paths import REPO_ROOT
from qt.labels.build import MARKET_NAME

log = logging.getLogger(__name__)
_ET = ZoneInfo("America/New_York")

NEWS_META_COLS = ("news_shock", "news_catalyst", "news_available")
_CS_STATS = ("mean", "std", "p10", "p50", "p90")


def _summarize_asset_cube(
    arr: np.ndarray,
    asset_mask: np.ndarray,
    chunk_days: int = 256,
) -> np.ndarray:
    """Summarize ``(T, A, Fa)`` over ``asset_mask`` into ``(T, 5 * Fa)`` float32."""
    n_t, _, n_fa = arr.shape
    out = np.full((n_t, n_fa * len(_CS_STATS)), np.nan, dtype=np.float32)
    for s0 in range(0, n_t, chunk_days):
        s1 = min(n_t, s0 + chunk_days)
        chunk = np.asarray(arr[s0:s1], dtype=np.float32)[:, asset_mask, :]
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            c_mean = np.nanmean(chunk, axis=1)
            c_std = np.nanstd(chunk, axis=1)
            q = np.nanpercentile(chunk, [10.0, 50.0, 90.0], axis=1)
        stacked = np.stack([c_mean, c_std, q[0], q[1], q[2]], axis=-1)
        out[s0:s1] = stacked.reshape(s1 - s0, n_fa * len(_CS_STATS))
    return out


def build_mlp_cross_section_tables(
    panel: VotePanel,
    *,
    chunk_days: int = 256,
) -> dict[str, np.ndarray]:
    """Build market-separated compact ``(T, F_cs)`` daily cross-section tables for MLP/Polymarket.

    For each market (``"equity"``, ``"crypto"``), computes per-day stats strictly over that
    market's assets (avoiding equity/crypto cross-section mixing):
    ``[raw_asset (5*Fa), adj_asset (5*Fa), raw_market (Fm), adj_market (Fm), news_meta_mean (3)]``.
    Strictly per-day (zero cross-day lookahead).
    """
    n_t = panel.n_days
    n_fa = panel.n_asset_features
    n_fm = panel.n_market_features
    n_nm = int(panel.news_meta.shape[2]) if panel.n_assets > 0 else 0

    eq_mask = panel.market_asset_mask("equity")
    cr_mask = panel.market_asset_mask("crypto")
    raw_mkt = np.asarray(panel.raw_market, dtype=np.float32) if n_fm > 0 else None
    adj_mkt = np.asarray(panel.adj_market, dtype=np.float32) if n_fm > 0 else None

    def _build_one(mask: np.ndarray) -> np.ndarray:
        cols: list[np.ndarray] = []
        if panel.n_assets > 0 and n_fa > 0:
            cols.append(_summarize_asset_cube(panel.raw_asset, mask, chunk_days=chunk_days))
            cols.append(_summarize_asset_cube(panel.adj_asset, mask, chunk_days=chunk_days))
        if raw_mkt is not None and adj_mkt is not None:
            cols.append(raw_mkt)
            cols.append(adj_mkt)
        if n_nm > 0:
            cs_nm = np.zeros((n_t, n_nm), dtype=np.float32)
            for s0 in range(0, n_t, chunk_days):
                s1 = min(n_t, s0 + chunk_days)
                chunk = np.asarray(panel.news_meta[s0:s1], dtype=np.float32)[:, mask, :]
                with np.errstate(all="ignore"):
                    cs_nm[s0:s1] = np.nan_to_num(np.nanmean(chunk, axis=1), nan=0.0)
            cols.append(cs_nm)
        if not cols:
            return np.empty((n_t, 0), dtype=np.float32)
        return np.concatenate(cols, axis=1).astype(np.float32, copy=False)

    eq_table = _build_one(eq_mask)
    if np.array_equal(eq_mask, cr_mask):
        return {"equity": eq_table, "crypto": eq_table}
    return {"equity": eq_table, "crypto": _build_one(cr_mask)}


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
    asset_classes: list[str] | None = None  # optional (A,) e.g. "equity" | "etf" | "crypto"
    _eq_session_cache: np.ndarray | None = field(
        default=None, init=False, repr=False, compare=False
    )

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

    def market_asset_mask(self, market: str) -> np.ndarray:
        """Return boolean ``(A,)`` mask of assets belonging to ``market`` ('equity' or 'crypto').

        Uses explicit ``asset_classes`` metadata when present. Otherwise, on a mixed 7-day
        calendar where some assets are finite on Sat/Sun and others are all-NaN on Sat/Sun,
        infers crypto vs equity from weekend activity; falls back to all-True for homogeneous
        panels (preserving legacy test behavior).
        """
        n_a = self.n_assets
        if n_a == 0:
            return np.zeros(0, dtype=bool)
        if self.asset_classes is not None and len(self.asset_classes) == n_a:
            is_crypto = np.array(
                [str(c).lower() == "crypto" for c in self.asset_classes], dtype=bool
            )
            mask = is_crypto if market == "crypto" else ~is_crypto
            return mask if np.any(mask) else np.ones(n_a, dtype=bool)

        # Fallback inference for panels without asset_classes metadata: detect 7-day mixed calendar.
        if self.n_days > 0 and self.n_asset_features > 0:
            weekdays = pd.DatetimeIndex(self.dates).day_of_week.to_numpy()
            wknd = np.flatnonzero(weekdays >= 5)
            if len(wknd) > 0:
                sample_wknd = wknd[
                    np.linspace(0, len(wknd) - 1, min(len(wknd), 32), dtype=int)
                ]
                wknd_slice = np.asarray(self.adj_asset[sample_wknd], dtype=np.float32)
                active_on_wknd = np.any(np.isfinite(wknd_slice), axis=(0, 2))
                if np.any(active_on_wknd) and not np.all(active_on_wknd):
                    mask = active_on_wknd if market == "crypto" else ~active_on_wknd
                    return mask if np.any(mask) else np.ones(n_a, dtype=bool)

        return np.ones(n_a, dtype=bool)

    def equity_session_indices(self, chunk_days: int = 256) -> np.ndarray:
        """Return sorted 1D int64 day indices that have finite equity asset data (XNYS sessions).

        Skips weekend/holiday days where all equity assets are NaN so equity lookback windows
        are aligned to actual trading sessions rather than a 7-day calendar.
        """
        if self._eq_session_cache is not None:
            return self._eq_session_cache
        n_t = self.n_days
        if n_t == 0:
            self._eq_session_cache = np.zeros(0, dtype=np.int64)
            return self._eq_session_cache
        eq_mask = self.market_asset_mask("equity")
        if self.n_assets == 0 or self.n_asset_features == 0 or not np.any(eq_mask):
            self._eq_session_cache = np.arange(n_t, dtype=np.int64)
            return self._eq_session_cache

        has_eq = np.zeros(n_t, dtype=bool)
        for s0 in range(0, n_t, chunk_days):
            s1 = min(n_t, s0 + chunk_days)
            a_blk = np.asarray(self.adj_asset[s0:s1], dtype=np.float32)[:, eq_mask, :]
            has_eq[s0:s1] = np.any(np.isfinite(a_blk), axis=(1, 2))
        idx = np.flatnonzero(has_eq).astype(np.int64)
        self._eq_session_cache = idx if len(idx) > 0 else np.arange(n_t, dtype=np.int64)
        return self._eq_session_cache

    def slice_window_sessions(
        self,
        arr: np.ndarray,
        day_idx: int,
        window: int,
        session_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Strict-PIT ``window``-session slice ending at or before ``day_idx`` (left-padded NaN)."""
        if session_indices is None or len(session_indices) == self.n_days:
            return self.slice_window(arr, day_idx, window)
        pos = int(np.searchsorted(session_indices, day_idx, side="right"))
        start = max(0, pos - window)
        sel = session_indices[start:pos]
        if len(sel) == window:
            return np.asarray(arr[sel], dtype=np.float32)
        out = np.full((window, *arr.shape[1:]), np.nan, dtype=np.float32)
        if len(sel) > 0:
            out[window - len(sel) :] = np.asarray(arr[sel], dtype=np.float32)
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
    asset_classes: list[str] | None = None,
) -> Path:
    """Atomically write the shared vote panel arrays and metadata to ``panel_dir``."""
    panel_dir.mkdir(parents=True, exist_ok=True)
    d_idx = pd.DatetimeIndex(pd.to_datetime(dates, utc=True)).as_unit("ns")
    _atomic_save_npy(np.asarray(raw_asset, dtype=np.float32), panel_dir / "raw_asset.npy")
    _atomic_save_npy(np.asarray(adj_asset, dtype=np.float32), panel_dir / "adj_asset.npy")
    _atomic_save_npy(np.asarray(raw_market, dtype=np.float32), panel_dir / "raw_market.npy")
    _atomic_save_npy(np.asarray(adj_market, dtype=np.float32), panel_dir / "adj_market.npy")
    _atomic_save_npy(np.asarray(news_meta, dtype=np.float32), panel_dir / "news_meta.npy")
    meta: dict[str, Any] = {
        "dates": [ts.isoformat() for ts in d_idx],
        "asset_ids": [int(a) for a in asset_ids],
        "asset_features": list(asset_features),
        "market_features": list(market_features),
        "feature_families": dict(feature_families),
    }
    if asset_classes is not None:
        meta["asset_classes"] = [str(c) for c in asset_classes]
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
        asset_classes=list(meta["asset_classes"]) if "asset_classes" in meta else None,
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
        "SELECT asset_id, asset_class FROM assets WHERE asset_id > 0 ORDER BY asset_id"
    ).fetchall()
    asset_ids = [int(r[0]) for r in asset_rows]
    asset_classes = [str(r[1]) if len(r) > 1 and r[1] is not None else "equity" for r in asset_rows]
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
                    if aid is None or aid == 0:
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
        "asset_classes": asset_classes,
        "asset_features": list(asset_features),
        "market_features": list(market_features),
        "feature_families": dict(families),
    }
    meta_path = panel_dir / "meta.json"
    tmp = meta_path.with_name(f"meta.json.tmp{os.getpid()}")
    tmp.write_text(json.dumps(meta), encoding="utf-8")
    tmp.replace(meta_path)
    return open_vote_panel(panel_dir)


def panel_is_fresh_for(panel: VotePanel, asof: datetime) -> bool:
    """Return True if ``panel.dates[-1]`` covers ``asof``'s America/New_York calendar date."""
    if panel.n_days == 0:
        return False
    asof_utc = asof.replace(tzinfo=UTC) if asof.tzinfo is None else asof.astimezone(UTC)
    asof_et = asof_utc.astimezone(_ET).date()
    last_et = pd.Timestamp(panel.dates[-1], tz="UTC").tz_convert(_ET).date()
    return last_et >= asof_et


def build_live_vote_panel_from_db(
    conn: psycopg.Connection,
    settings: Settings,
    asof: datetime,
    *,
    lookback_days: int = 160,
    reference_dir: Path | None = None,
) -> VotePanel:
    """Build a compact in-memory ``VotePanel`` directly from Postgres ``features``.

    Covers ``[asof - lookback_days, asof]`` (~160 calendar days, ~50-60 MB in RAM instead of
    the 3.2 GB full-history on-disk memmap), aligned to the exact ``asset_ids``,
    ``asset_features``, ``market_features``, and ``asset_classes`` schema of ``reference_dir``
    (or ``settings.config.models.votes.panel_dir``) when ``meta.json`` is present.
    Raises ``RuntimeError`` if Postgres ``features`` does not cover ``asof``'s ET date.
    """
    from qt.features import catalog
    from qt.features import registry as feat_reg

    if reference_dir is not None:
        ref_dir = Path(reference_dir)
    else:
        p = Path(settings.config.models.votes.panel_dir)
        ref_dir = p if p.is_absolute() else (REPO_ROOT / p)

    catalog.register_all(settings.config.features)
    specs = feat_reg.current_specs()
    offset = int(settings.config.models.llm.infer.news_feature_version_offset)

    meta_path = ref_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        asset_ids = [int(a) for a in meta["asset_ids"]]
        asset_features = list(meta["asset_features"])
        market_features = list(meta["market_features"])
        families = dict(meta.get("feature_families", {}))
        if "asset_classes" in meta and len(meta["asset_classes"]) == len(asset_ids):
            asset_classes: list[str] | None = [str(c) for c in meta["asset_classes"]]
        elif asset_ids:
            cls_rows = conn.execute(
                "SELECT asset_id, asset_class FROM assets WHERE asset_id = ANY(%s)",
                (asset_ids,),
            ).fetchall()
            cls_map = {int(aid): str(c or "equity") for aid, c in cls_rows}
            asset_classes = [cls_map.get(a, "equity") for a in asset_ids]
        else:
            asset_classes = []
    else:
        asset_specs = [s for s in specs if s.kind == "asset"]
        market_specs = [s for s in specs if s.kind == "market"]
        asset_features = sorted(s.name for s in asset_specs)
        market_features = sorted(s.name for s in market_specs)
        families = {s.name: s.group for s in specs}
        asset_rows = conn.execute(
            "SELECT asset_id, asset_class FROM assets WHERE asset_id > 0 ORDER BY asset_id"
        ).fetchall()
        asset_ids = [int(r[0]) for r in asset_rows]
        asset_classes = [
            str(r[1]) if len(r) > 1 and r[1] is not None else "equity" for r in asset_rows
        ]

    raw_versions = {s.name: int(s.version) for s in specs}
    for name in asset_features:
        raw_versions.setdefault(name, 1)
    for name in market_features:
        raw_versions.setdefault(name, 1)
    adj_versions = {name: ver + offset for name, ver in raw_versions.items()}

    asof_utc = asof.replace(tzinfo=UTC) if asof.tzinfo is None else asof.astimezone(UTC)
    asof_et = asof_utc.astimezone(_ET).date()
    lo_utc = asof_utc - timedelta(days=int(lookback_days))

    asof_rows = conn.execute(
        "SELECT DISTINCT asof FROM features WHERE asof >= %s AND asof <= %s ORDER BY asof",
        (lo_utc, asof_utc),
    ).fetchall()
    if not asof_rows:
        raise RuntimeError(
            f"features table has no rows in [{lo_utc.isoformat()}, {asof_utc.isoformat()}]; "
            "cannot build live vote panel"
        )
    dates = [r[0] for r in asof_rows]
    last_dt = dates[-1]
    last_utc = last_dt.replace(tzinfo=UTC) if last_dt.tzinfo is None else last_dt.astimezone(UTC)
    last_et = last_utc.astimezone(_ET).date()
    if last_et < asof_et:
        raise RuntimeError(
            f"live vote panel is stale: latest feature date {last_et.isoformat()} < "
            f"asof ET date {asof_et.isoformat()}"
        )

    date_to_i: dict[datetime, int] = {
        (d.replace(tzinfo=UTC) if d.tzinfo is None else d.astimezone(UTC)): i
        for i, d in enumerate(dates)
    }
    asset_to_j = {a: j for j, a in enumerate(asset_ids)}
    af_idx = {n: i for i, n in enumerate(asset_features)}
    mf_idx = {n: i for i, n in enumerate(market_features)}
    nm_idx = {n: i for i, n in enumerate(NEWS_META_COLS)}

    n_t, n_a, n_fa, n_fm = len(dates), len(asset_ids), len(asset_features), len(market_features)
    raw_asset = np.full((n_t, n_a, n_fa), np.nan, dtype=np.float32)
    adj_asset = np.full((n_t, n_a, n_fa), np.nan, dtype=np.float32)
    raw_market = np.full((n_t, n_fm), np.nan, dtype=np.float32)
    adj_market = np.full((n_t, n_fm), np.nan, dtype=np.float32)
    news_meta = np.zeros((n_t, n_a, 3), dtype=np.float32)

    with conn.cursor() as cur:
        cur.execute(
            "SELECT asof, asset_id, feature_name, feature_version, value "
            "FROM features WHERE asof >= %s AND asof <= %s",
            (dates[0], dates[-1]),
        )
        while True:
            batch = cur.fetchmany(100_000)
            if not batch:
                break
            for row_asof, aid, fname, fver, val in batch:
                if val is None:
                    continue
                key_dt = (
                    row_asof.replace(tzinfo=UTC)
                    if row_asof.tzinfo is None
                    else row_asof.astimezone(UTC)
                )
                ti = date_to_i.get(key_dt)
                if ti is None:
                    continue
                v = float(val)
                if fname in nm_idx and aid in asset_to_j:
                    news_meta[ti, asset_to_j[aid], nm_idx[fname]] = v
                    continue
                if aid is None or aid == 0:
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

    adj_asset = np.where(np.isfinite(adj_asset), adj_asset, raw_asset)
    adj_market = np.where(np.isfinite(adj_market), adj_market, raw_market)
    d_arr = (
        pd.DatetimeIndex(pd.to_datetime(dates, utc=True))
        .as_unit("ns")
        .tz_localize(None)
        .to_numpy()
    )
    log.info(
        "live_vote_panel_built",
        extra={
            "days": n_t,
            "assets": n_a,
            "last_et": last_et.isoformat(),
            "asof_et": asof_et.isoformat(),
        },
    )
    return VotePanel(
        dates=d_arr,
        asset_ids=np.asarray(asset_ids, dtype=np.int64),
        asset_features=asset_features,
        market_features=market_features,
        feature_families=families,
        raw_asset=raw_asset,
        adj_asset=adj_asset,
        raw_market=raw_market,
        adj_market=adj_market,
        news_meta=news_meta,
        asset_classes=asset_classes,
    )


@dataclass(frozen=True)
class VoteTargets:
    """Labeled ``(day, market)`` rows for walk-forward training and OOF evaluation."""

    asofs: list[datetime]
    day_indices: np.ndarray  # (N,) int64 index into VotePanel.dates
    markets: list[str]  # (N,) "equity" | "crypto"
    decision: np.ndarray  # (N,) datetime64[D]
    known: np.ndarray  # (N,) datetime64[D]
    y: np.ndarray  # (N,) int64 in {-1, 0, +1}
    y_cont: np.ndarray | None = None  # (N,) float32 clipped excess_ret / (sigma * sqrt(h))

    def __len__(self) -> int:
        return int(len(self.y))


def load_market_cash_targets(
    conn: psycopg.Connection,
    settings: Settings,
    panel: VotePanel,
    *,
    horizon_days: int = 7,
) -> VoteTargets:
    """Load all ``market_cash`` labels for equity + crypto aligned to ``panel`` days."""
    rows_out: list[tuple[datetime, int, str, Any, Any, int, float]] = []
    horizon_map = getattr(settings.config.labels, "horizon", {}) or {}
    for market, sym in settings.config.labels.market_labels.items():
        h = float(horizon_map.get(market, horizon_days))
        sqrt_h = float(np.sqrt(max(h, 1.0)))
        q_rows = conn.execute(
            "SELECT l.decision_at, l.known_at, l.label, l.excess_ret, l.sigma "
            "FROM labels l JOIN assets a USING (asset_id) "
            "WHERE l.label_name = %s AND l.version = %s AND a.ticker IN (%s, %s) "
            "ORDER BY l.decision_at",
            (MARKET_NAME, settings.config.labels.version, sym, f"{sym}/USD"),
        ).fetchall()
        for row in q_rows:
            dec_at, known_at, label = row[0], row[1], row[2]
            excess_ret = row[3] if len(row) > 3 else None
            sigma = row[4] if len(row) > 4 else None
            di = panel.day_index(dec_at)
            if di < 0:
                continue
            y_cont_val = np.nan
            if excess_ret is not None and sigma is not None:
                er_f = float(excess_ret)
                sg_f = float(sigma)
                if np.isfinite(er_f) and np.isfinite(sg_f) and sg_f > 0.0:
                    y_cont_val = float(np.clip(er_f / (sg_f * sqrt_h), -4.0, 4.0))
            rows_out.append((dec_at, di, market, dec_at, known_at, int(label), y_cont_val))

    rows_out.sort(key=lambda r: (r[0], r[2]))
    if not rows_out:
        return VoteTargets(
            asofs=[],
            day_indices=np.zeros(0, dtype=np.int64),
            markets=[],
            decision=np.zeros(0, dtype="datetime64[D]"),
            known=np.zeros(0, dtype="datetime64[D]"),
            y=np.zeros(0, dtype=np.int64),
            y_cont=np.zeros(0, dtype=np.float32),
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
        y_cont=np.array([r[6] for r in rows_out], dtype=np.float32),
    )
