"""LLM fine-tuning job (doc 08 §6.2–6.3, D-072): ``python -m qt.models.llm.job --fit``.

- Loads pre-holdout labeled articles (strictly PIT: ``released_at < holdout.start``,
  ``known_at < holdout.start``, and ``known_at <= asof``) and daily feature panels from Postgres.
- Shares per-session feature panels across articles on the same date via a lazy ``Sequence``
  so RAM stays well below ``resources.ram_cap_gb``.
- Fine-tunes ``NewsLLM`` starting from ``llm.pretrain.ckpt_dir / latest.pt`` using
  :func:`qt.models.llm.train.finetune_llm` (respecting RAM/blackout guards & hybrid fallback).
- Registers the resulting bundle (``weights.pt``, ``meta.json``, ``tokenizer.json``,
  ``vocab.json``, ``feature_std.npz``, ``schema.json``) in ``model_registry`` without
  auto-activating (activation is a manual gate).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, overload

import numpy as np
import pandas as pd
import psycopg
from tokenizers import Tokenizer

from qt.common.calendar import ET
from qt.common.config import LlmCfg, Settings
from qt.features import catalog as catalog_mod
from qt.features import registry as feat_reg
from qt.models import registry
from qt.models.svm.vocab import Vocab

if TYPE_CHECKING:
    from qt.models.llm.data import FineTuneSample
    from qt.models.llm.train import FineTuneResult, TextOnlySample

log = logging.getLogger(__name__)
NAME = "llm_news"
SLOT = "llm"

_ITEM_CODE_RE = re.compile(r"\b(\d+\.\d{2})\b")
_TITLE_ITEMS_RE = re.compile(r"\b8-K\s+items?\b(.*)$", re.I)
_INLINE_ITEMS_RE = re.compile(r"\b8-K\s+items?\s+([\[\]'\"\d.,\s]+)", re.I)
_BODY_ITEM_RE = re.compile(r"\bItem\s+(\d+\.\d{2})\b", re.I)


def extract_8k_items(
    text: str,
    *,
    title: str | None = None,
    items: Sequence[str] | str | None = None,
) -> list[str]:
    """Extract EDGAR 8-K item codes (e.g. ``['2.02', '9.01']``) from metadata or title/text."""
    raw_codes: list[str] = []
    if items is not None:
        if isinstance(items, str):
            raw_codes = _ITEM_CODE_RE.findall(items)
        else:
            for item in items:
                raw_codes.extend(_ITEM_CODE_RE.findall(str(item)))
    if not raw_codes and title:
        m = _TITLE_ITEMS_RE.search(title)
        if m:
            raw_codes = _ITEM_CODE_RE.findall(m.group(1))
    if not raw_codes and text:
        first_line = text.split("\n", 1)[0]
        m = _TITLE_ITEMS_RE.search(first_line)
        if m:
            raw_codes = _ITEM_CODE_RE.findall(m.group(1))
        if not raw_codes:
            m = _INLINE_ITEMS_RE.search(text)
            if m:
                raw_codes = _ITEM_CODE_RE.findall(m.group(1))
        if not raw_codes:
            raw_codes = _BODY_ITEM_RE.findall(text)
    return list(dict.fromkeys(raw_codes))


@dataclass(frozen=True)
class _ArticleRecord:
    article_id: int
    released_at: datetime
    known_at: datetime
    text_ids: list[int]
    mentioned_mask: np.ndarray
    keyword_idx: np.ndarray        # sparse positive indices into closed vocab (saves ~1.2 GB RAM)
    sentiment_target: int
    event_target: int
    day_t: date
    day_next: date


class IndexedFineTuneDataset(Sequence["FineTuneSample"]):
    """Memory-lean ``Sequence[FineTuneSample]`` sharing per-session feature panels."""

    def __init__(
        self,
        records: list[_ArticleRecord],
        asset_panels: dict[date, np.ndarray],
        market_panels: dict[date, np.ndarray],
        asset_std: np.ndarray,
        market_std: np.ndarray,
        n_keywords: int,
        delta_clip: float,
        *,
        asset_mean: np.ndarray | None = None,
        market_mean: np.ndarray | None = None,
    ) -> None:
        self._records = records
        self._asset_panels = asset_panels
        self._market_panels = market_panels
        self._asset_std = asset_std
        self._market_std = market_std
        self._asset_mean = asset_mean
        self._market_mean = market_mean
        self._n_keywords = n_keywords
        self._delta_clip = delta_clip

    def __len__(self) -> int:
        return len(self._records)

    @overload
    def __getitem__(self, index: int) -> FineTuneSample: ...

    @overload
    def __getitem__(self, index: slice) -> list[FineTuneSample]: ...

    def __getitem__(self, index: int | slice) -> FineTuneSample | list[FineTuneSample]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        from qt.models.llm.data import FineTuneSample, compute_delta_targets
        from qt.models.llm.infer import standardize_panel

        rec = self._records[index]
        a_t = np.asarray(self._asset_panels[rec.day_t], dtype=np.float32)
        a_next = np.asarray(self._asset_panels[rec.day_next], dtype=np.float32)
        m_t = np.asarray(self._market_panels[rec.day_t], dtype=np.float32)
        m_next = np.asarray(self._market_panels[rec.day_next], dtype=np.float32)

        a_delta = compute_delta_targets(a_t, a_next, self._asset_std, clip=self._delta_clip)
        m_delta = compute_delta_targets(m_t, m_next, self._market_std, clip=self._delta_clip)

        a_in = standardize_panel(a_t, self._asset_mean, self._asset_std)
        m_in = standardize_panel(m_t, self._market_mean, self._market_std)

        kw = np.zeros((self._n_keywords,), dtype=np.float32)
        if rec.keyword_idx.size > 0:
            kw[rec.keyword_idx] = 1.0

        return FineTuneSample(
            article_id=rec.article_id,
            released_at=rec.released_at,
            known_at=rec.known_at,
            text_ids=rec.text_ids,
            mentioned_mask=rec.mentioned_mask,
            asset_values=a_in,
            market_values=m_in,
            tickers_target=rec.mentioned_mask.astype(np.float32),
            keywords_target=kw,
            sentiment_target=rec.sentiment_target,
            event_target=rec.event_target,
            asset_delta_target=a_delta,
            market_delta_target=m_delta,
        )


def _streaming_feature_stats(
    panels: dict[date, np.ndarray],
    days: list[date],
    shape: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-feature ``(mean, std)`` over ``days`` via two-pass streaming (O(1) RAM).

    Two-pass centered variance avoids catastrophic cancellation on large-scale features
    such as ``gli ~ 1e13`` while keeping constant features as ``NaN`` std for Huber delta masking.
    """
    n_feat = shape[-1]
    cnt = np.zeros((n_feat,), dtype=np.int64)
    s1 = np.zeros((n_feat,), dtype=np.float64)
    for d in days:
        flat = panels[d].reshape(-1, n_feat).astype(np.float64)
        fin = np.isfinite(flat)
        safe = np.where(fin, flat, 0.0)
        cnt += fin.sum(axis=0)
        s1 += safe.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(cnt > 0, s1 / cnt, 0.0)

    sq = np.zeros((n_feat,), dtype=np.float64)
    for d in days:
        flat = panels[d].reshape(-1, n_feat).astype(np.float64)
        fin = np.isfinite(flat)
        diff = np.where(fin, flat - mean, 0.0)
        sq += (diff * diff).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        var = np.where(cnt > 1, np.maximum(0.0, sq / cnt), np.nan)
        std = np.sqrt(var)
    std = np.where(np.isfinite(std) & (std > 1e-12), std, np.nan)
    return mean.astype(np.float32), std.astype(np.float32)


def _streaming_feature_std(
    panels: dict[date, np.ndarray],
    days: list[date],
    shape: tuple[int, ...],
) -> np.ndarray:
    """Compute per-feature std over ``days`` without stacking the whole array in RAM."""
    _, std = _streaming_feature_stats(panels, days, shape)
    return std


def _load_or_build_panel_cache(
    conn: psycopg.Connection,
    settings: Settings,
    start_date: date,
    end_date: date,
    cache_dir: Path,
) -> tuple[
    list[int],
    list[str],
    list[tuple[str, int]],
    list[tuple[str, int]],
    dict[date, np.ndarray],
    dict[date, np.ndarray],
]:
    """Load panels from disk-backed memmap cache if present, else stream from DB and cache."""
    meta_file = cache_dir / "panel_meta.json"
    a_file = cache_dir / "asset_panels.npy"
    m_file = cache_dir / "market_panels.npy"

    catalog_mod.register_all(settings.config.features)
    specs = feat_reg.current_specs()
    expected_af = [[s.name, s.version] for s in specs if s.kind == "asset"]
    expected_mf = [[s.name, s.version] for s in specs if s.kind == "market"]

    if meta_file.exists() and a_file.exists() and m_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if (
            meta.get("start_date") == str(start_date)
            and meta.get("end_date") == str(end_date)
            and meta.get("asset_feature_keys") == expected_af
            and meta.get("market_feature_keys") == expected_mf
        ):
            a_mm = np.load(a_file, mmap_mode="r")
            m_mm = np.load(m_file, mmap_mode="r")
            dates = [date.fromisoformat(s) for s in meta["dates"]]
            asset_panels = {d: a_mm[i] for i, d in enumerate(dates)}
            market_panels = {d: m_mm[i] for i, d in enumerate(dates)}
            af_keys = [(str(k[0]), int(k[1])) for k in expected_af]
            mf_keys = [(str(k[0]), int(k[1])) for k in expected_mf]
            log.info("panel_cache_hit", extra={"dates": len(dates), "dir": str(cache_dir)})
            return (
                [int(x) for x in meta["asset_ids"]],
                [str(x) for x in meta["asset_tickers"]],
                af_keys,
                mf_keys,
                asset_panels,
                market_panels,
            )

    asset_ids, asset_tickers, af_keys, mf_keys, asset_panels, market_panels = (
        _load_schema_and_panels(conn, settings, start_date, end_date)
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    dates = sorted(asset_panels)
    if dates:
        a_shape = (len(dates), *asset_panels[dates[0]].shape)
        m_shape = (len(dates), *market_panels[dates[0]].shape)
        a_mm = np.lib.format.open_memmap(a_file, mode="w+", dtype=np.float32, shape=a_shape)
        m_mm = np.lib.format.open_memmap(m_file, mode="w+", dtype=np.float32, shape=m_shape)
        for i, d in enumerate(dates):
            a_mm[i] = asset_panels[d]
            m_mm[i] = market_panels[d]
        del a_mm, m_mm
        meta_file.write_text(
            json.dumps(
                {
                    "start_date": str(start_date),
                    "end_date": str(end_date),
                    "dates": [str(d) for d in dates],
                    "asset_ids": asset_ids,
                    "asset_tickers": asset_tickers,
                    "asset_feature_keys": expected_af,
                    "market_feature_keys": expected_mf,
                }
            ),
            encoding="utf-8",
        )
        # Re-open read-only memmap views and release the in-RAM dicts immediately.
        a_mm_ro = np.load(a_file, mmap_mode="r")
        m_mm_ro = np.load(m_file, mmap_mode="r")
        asset_panels = {d: a_mm_ro[i] for i, d in enumerate(dates)}
        market_panels = {d: m_mm_ro[i] for i, d in enumerate(dates)}

    return asset_ids, asset_tickers, af_keys, mf_keys, asset_panels, market_panels


def _load_schema_and_panels(
    conn: psycopg.Connection,
    settings: Settings,
    start_date: date,
    end_date: date,
) -> tuple[
    list[int],
    list[str],
    list[tuple[str, int]],
    list[tuple[str, int]],
    dict[date, np.ndarray],
    dict[date, np.ndarray],
]:
    """Load current registered feature specs and daily PIT panels in ``[start_date, end_date]``.

    Streams in 30-day UTC chunks with ``fetchmany`` and stores ``float32`` arrays.
    """
    catalog_mod.register_all(settings.config.features)
    specs = feat_reg.current_specs()
    af_keys = [(s.name, s.version) for s in specs if s.kind == "asset"]
    mf_keys = [(s.name, s.version) for s in specs if s.kind == "market"]

    asset_rows = conn.execute(
        "SELECT asset_id, ticker FROM assets "
        "WHERE asset_class IN ('equity', 'etf', 'crypto') ORDER BY asset_id"
    ).fetchall()
    asset_ids = [int(r[0]) for r in asset_rows]
    asset_tickers = [str(r[1]) for r in asset_rows]
    aid_pos = {aid: i for i, aid in enumerate(asset_ids)}
    af_pos = {k: i for i, k in enumerate(af_keys)}
    mf_pos = {k: i for i, k in enumerate(mf_keys)}

    all_keys = af_keys + mf_keys
    fnames = [k[0] for k in all_keys]
    fvers = [k[1] for k in all_keys]

    n_a, n_af, n_mf = len(asset_ids), len(af_keys), len(mf_keys)
    asset_panels: dict[date, np.ndarray] = {}
    market_panels: dict[date, np.ndarray] = {}

    cur_start = start_date
    while cur_start <= end_date:
        cur_end = min(end_date, cur_start + timedelta(days=29))
        t_lo = datetime.combine(cur_start, time.min, tzinfo=ET).astimezone(UTC)
        t_hi = datetime.combine(cur_end, time.max, tzinfo=ET).astimezone(UTC)
        with conn.cursor() as cur:
            cur.execute(
                "SELECT asof, asset_id, feature_name, feature_version, value FROM features "
                "WHERE asof >= %s AND asof <= %s "
                "AND (feature_name, feature_version) IN "
                "(SELECT * FROM unnest(%s::text[], %s::int[]))",
                (t_lo, t_hi, fnames, fvers),
            )
            while True:
                batch = cur.fetchmany(100_000)
                if not batch:
                    break
                for asof_ts, aid, fname, fver, val in batch:
                    if val is None:
                        continue
                    d = asof_ts.astimezone(ET).date()
                    key = (str(fname), int(fver))
                    if aid is None:
                        j = mf_pos.get(key)
                        if j is not None:
                            arr = market_panels.setdefault(
                                d, np.full((n_mf,), np.nan, dtype=np.float32)
                            )
                            arr[j] = float(val)
                    else:
                        i = aid_pos.get(int(aid))
                        j = af_pos.get(key)
                        if i is not None and j is not None:
                            arr = asset_panels.setdefault(
                                d, np.full((n_a, n_af), np.nan, dtype=np.float32)
                            )
                            arr[i, j] = float(val)
        cur_start = cur_end + timedelta(days=1)

    common = sorted(set(asset_panels) & set(market_panels))
    asset_panels = {d: asset_panels[d] for d in common}
    market_panels = {d: market_panels[d] for d in common}
    return asset_ids, asset_tickers, af_keys, mf_keys, asset_panels, market_panels


def _article_sentiment_and_known(
    arts: pd.DataFrame,
    rets: dict[str, pd.DataFrame],
    asof: datetime,
    n_bins: int,
) -> dict[int, tuple[int, datetime]]:
    """Compute PIT closed ``(sentiment_bin, known_at)`` per article (D-072(c))."""
    from qt.models.llm.data import sentiment_bin

    cut = np.datetime64(pd.Timestamp(asof).tz_convert("UTC").tz_localize(None), "ns")
    out: dict[int, tuple[int, datetime]] = {}
    for a in arts.itertuples(index=False):
        t0 = np.datetime64(pd.Timestamp(a.released_at).tz_convert("UTC").tz_localize(None), "ns")
        best_z: float | None = None
        best_r, best_sig = 0.0, 1.0
        known: list[np.datetime64] = []
        open_ = False
        for t in a.tickers:
            s = rets.get(t)
            if s is None:
                continue
            rel = s["released_at"].to_numpy(dtype="datetime64[ns]")
            after = rel > t0
            if not after.any():
                open_ = True
                break
            i = int(after.argmax())
            r, sig = float(s["r"].iat[i]), float(s["sigma"].iat[i])
            if not (np.isfinite(r) and np.isfinite(sig) and sig > 0):
                continue
            if rel[i] > cut:
                open_ = True
                break
            z = abs(r / sig)
            if best_z is None or z > best_z:
                best_z, best_r, best_sig = z, r, sig
            known.append(rel[i])
        if open_ or not known:
            continue
        sbin = sentiment_bin(best_r, best_sig, n_bins=n_bins)
        out[int(a.article_id)] = (sbin, pd.Timestamp(max(known), tz="UTC").to_pydatetime())
    return out


def _active_svm_vocab(conn: psycopg.Connection, root: Path | None) -> Vocab:
    svm = registry.active(conn, "svm")
    if svm is None or svm[0] == "stub_svm":
        raise RuntimeError("LLM fine-tune requires an active trained SVM (for its closed vocab)")
    return Vocab.load(registry.model_dir(svm[0], svm[1], root))


def fit(
    conn: psycopg.Connection,
    settings: Settings,
    asof: datetime,
    *,
    root: Path | None = None,
    max_articles: int | None = None,
    resume: bool = True,
) -> tuple[str, int | None, FineTuneResult]:
    """Build PIT fine-tuning dataset from Postgres, run ``finetune_llm``, and register."""
    import torch

    from qt.labels.build import adjusted_series
    from qt.models.llm.data import (
        encode_article_text,
        event_class,
        walk_forward_split_articles,
    )
    from qt.models.llm.infer import sanitize_article_text
    from qt.models.llm.passes import NewsLlmSpec
    from qt.models.llm.train import BEST_CKPT_FILE, CKPT_FILE, finetune_llm
    from qt.models.svm.job import load_articles
    from qt.models.svm.label import return_frame
    from qt.validation.holdout import check_training

    cfg: LlmCfg = settings.config.models.llm
    ms = settings.config.models.for_slot(SLOT)
    holdout = settings.config.validation.holdout

    tok_path = Path(cfg.pretrain.corpus_dir) / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"pretrain tokenizer not found at {tok_path}")
    tok = Tokenizer.from_file(str(tok_path))
    voc = _active_svm_vocab(conn, root)

    arts = load_articles(conn, settings, asof)
    decision = pd.to_datetime(arts["released_at"], utc=True).dt.tz_convert(ET).dt.date
    arts = arts[(decision < holdout.start).to_numpy()].reset_index(drop=True)  # D-063
    if max_articles is not None and len(arts) > max_articles:
        arts = arts.iloc[-max_articles:].reset_index(drop=True)
    if arts.empty:
        raise RuntimeError(f"llm fit at {asof}: no pre-holdout articles found")

    tickers = {t for ts in arts["tickers"] for t in ts}
    assets_df, series, bench = adjusted_series(conn, settings, asof, tickers)
    rets: dict[str, pd.DataFrame] = {}
    for aid, s in series.items():
        a = assets_df.loc[aid]
        tk = a["ticker"]
        key = tk if tk in tickers else tk.removesuffix("/USD")
        if key in tickers:
            rets[key] = return_frame(s, bench(a["asset_class"], tk), settings.config.labels)

    sent_map = _article_sentiment_and_known(arts, rets, asof, n_bins=cfg.sentiment_bins)
    del assets_df, series, bench, rets
    gc.collect()
    # D-063: refuse any article whose label only becomes known on or after holdout.start.
    sent_map = {
        aid: (sbin, known_at)
        for aid, (sbin, known_at) in sent_map.items()
        if known_at.astimezone(ET).date() < holdout.start
    }
    arts = arts[arts["article_id"].isin(sent_map)].reset_index(drop=True)
    if len(arts) < 2:
        raise RuntimeError(f"llm fit at {asof}: only {len(arts)} closed-label articles")

    min_day = pd.to_datetime(arts["released_at"], utc=True).dt.tz_convert(ET).dt.date.min()
    max_day = min(holdout.start, asof.astimezone(ET).date())
    ckpt_dir = Path(cfg.finetune.ckpt_dir)
    asset_ids, asset_tickers, af_keys, mf_keys, asset_panels, market_panels = (
        _load_or_build_panel_cache(conn, settings, min_day, max_day, ckpt_dir / "panel_cache")
    )
    panel_dates = sorted(asset_panels)
    if len(panel_dates) < 2:
        raise RuntimeError("llm fit: need at least 2 feature panel dates")
    date_to_next = {panel_dates[i]: panel_dates[i + 1] for i in range(len(panel_dates) - 1)}
    panel_arr = np.array(panel_dates)

    # Precompute closed-vocab keyword indices as sparse CSR rows (avoids 1.2 GB dense float32).
    clean_texts = [sanitize_article_text(str(t or "")) for t in arts["text"]]
    kw_csr = voc.transform(clean_texts)

    ticker_to_idx: dict[str, int] = {}
    for i, tk in enumerate(asset_tickers):
        ticker_to_idx[tk] = i
        ticker_to_idx[tk.removesuffix("/USD")] = i

    records: list[_ArticleRecord] = []
    for row_i, row in enumerate(arts.itertuples(index=False)):
        aid_i = int(row.article_id)
        sbin, known_at = sent_map[aid_i]
        ts = pd.Timestamp(row.released_at)
        ts_utc = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        rel_dt = ts_utc.to_pydatetime()
        art_day = rel_dt.astimezone(ET).date()
        known_day = known_at.astimezone(ET).date()
        if art_day >= holdout.start or known_day >= holdout.start:
            continue
        # Latest panel date <= art_day that also has a next session strictly before holdout.
        pos = int(np.searchsorted(panel_arr, art_day, side="right")) - 1
        if pos < 0:
            continue
        day_t = panel_dates[pos]
        day_next = date_to_next.get(day_t)
        if day_next is None or day_next >= holdout.start:
            continue

        ment = np.zeros(len(asset_ids), dtype=bool)
        for tk in row.tickers:
            idx = ticker_to_idx.get(tk)
            if idx is not None:
                ment[idx] = True

        clean = clean_texts[row_i]
        text_ids = encode_article_text(tok, clean, max_tokens=cfg.finetune.max_text_tokens)
        src = str(row.source)
        items_8k = (
            extract_8k_items(
                str(row.text or ""),
                title=getattr(row, "title", None),
                items=getattr(row, "items", None),
            )
            if src == "edgar_8k"
            else None
        )
        ev_cls = event_class(src, clean, items_8k or None, cfg)
        kw_idx = kw_csr[row_i].indices.astype(np.int32)
        records.append(
            _ArticleRecord(
                article_id=aid_i,
                released_at=rel_dt,
                known_at=known_at,
                text_ids=text_ids,
                mentioned_mask=ment,
                keyword_idx=kw_idx,
                sentiment_target=sbin,
                event_target=ev_cls,
                day_t=day_t,
                day_next=day_next,
            )
        )

    del clean_texts, kw_csr, arts

    if len(records) < 2:
        raise RuntimeError(f"llm fit: only {len(records)} articles aligned to feature panels")

    check_training([r.released_at.astimezone(ET).date() for r in records], holdout)
    check_training([r.known_at.astimezone(ET).date() for r in records], holdout)

    train_idx, val_idx = walk_forward_split_articles(
        [r.released_at for r in records],
        val_frac=cfg.finetune.val_frac,
        embargo_days=cfg.finetune.embargo_days,
    )
    train_recs = [records[i] for i in train_idx]
    val_recs = [records[i] for i in val_idx]

    # Fit per-feature (mean, std) strictly on training dates without stacking whole array in RAM.
    train_days = sorted({r.day_t for r in train_recs})
    asset_mean, asset_std = _streaming_feature_stats(
        asset_panels, train_days, (len(asset_ids), len(af_keys))
    )
    market_mean, market_std = _streaming_feature_stats(market_panels, train_days, (len(mf_keys),))

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        ckpt_dir / "feature_std.npz",
        asset_std=asset_std,
        market_std=market_std,
        asset_mean=asset_mean,
        market_mean=market_mean,
    )

    n_kw = len(voc.terms)
    train_ds = IndexedFineTuneDataset(
        train_recs,
        asset_panels,
        market_panels,
        asset_std,
        market_std,
        n_kw,
        cfg.delta_clip,
        asset_mean=asset_mean,
        market_mean=market_mean,
    )
    val_ds = IndexedFineTuneDataset(
        val_recs,
        asset_panels,
        market_panels,
        asset_std,
        market_std,
        n_kw,
        cfg.delta_clip,
        asset_mean=asset_mean,
        market_mean=market_mean,
    )

    spec = NewsLlmSpec.from_cfg(
        cfg,
        vocab_size=tok.get_vocab_size(),
        n_assets=len(asset_ids),
        n_asset_features=len(af_keys),
        n_market_features=len(mf_keys),
        n_keywords=len(voc.terms),
        dropout=ms.dropout,
        checkpointing=True,
    )
    pretrain_ckpt = Path(cfg.pretrain.ckpt_dir) / CKPT_FILE
    pad_id = tok.token_to_id("<pad>") or 0

    res = finetune_llm(
        spec,
        cfg.finetune,
        settings.config.models.resources,
        train_ds,
        val_ds,
        ckpt_dir=ckpt_dir,
        pretrain_ckpt=pretrain_ckpt if pretrain_ckpt.exists() else None,
        max_finetune_hours=cfg.max_finetune_hours,
        pad_id=pad_id,
        gpu=ms.gpu,
        compile_mode=ms.compile,
        resume=resume,
        check_start_ram=False,
    )

    if res.status != "completed":
        log.info(
            "llm_fit_paused",
            extra={"status": res.status, "epoch": res.epoch, "ckpt_path": str(res.ckpt_path)},
        )
        return NAME, None, res

    version = 1 + (
        conn.execute(
            "SELECT max(version) FROM model_registry WHERE name = %s", (NAME,)
        ).fetchone()[0]
        or 0
    )
    pins = {fname: fver for fname, fver in af_keys + mf_keys}
    conf = {
        "llm": cfg.model_dump(mode="json"),
        "trainer": ms.model_dump(mode="json"),
        "asof": asof.isoformat(),
        "holdout_start": str(holdout.start),
        "active_context": res.active_context,
        "fallback_to_hybrid": res.fallback_to_hybrid,
    }
    metrics = {
        "best_val_loss": res.best_val_loss,
        "epochs_completed": res.epoch,
        "status": res.status,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        **res.val_metrics,
    }
    d = registry.register(conn, NAME, version, SLOT, conf, pins, metrics, root=root)

    best_ckpt = ckpt_dir / BEST_CKPT_FILE
    src_ckpt = best_ckpt if best_ckpt.exists() else (ckpt_dir / CKPT_FILE)
    st = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    torch.save(st["model"], d / "weights.pt")
    shutil.copy2(tok_path, d / "tokenizer.json")
    voc.save(d)
    np.savez(
        d / "feature_std.npz",
        asset_std=asset_std,
        market_std=market_std,
        asset_mean=asset_mean,
        market_mean=market_mean,
    )
    (d / "schema.json").write_text(
        json.dumps(
            {
                "asset_ids": asset_ids,
                "asset_tickers": asset_tickers,
                "asset_feature_keys": [list(k) for k in af_keys],
                "market_feature_keys": [list(k) for k in mf_keys],
            }
        ),
        encoding="utf-8",
    )
    conn.commit()
    log.info("llm_fit", extra={"version": version, **metrics})
    return NAME, version, res


# ---------------------------------------------------------------- Stage B2: 2-expert MoE fit
@dataclass(frozen=True)
class _TextOnlyRecord:
    article_id: int
    released_at: datetime
    known_at: datetime
    text_ids: list[int]
    mentioned_mask: np.ndarray
    keyword_idx: np.ndarray
    sentiment_target: int
    event_target: int


class IndexedTextOnlyDataset(Sequence["TextOnlySample"]):
    """Memory-lean ``Sequence[TextOnlySample]`` for 1-pass ``DigestExpert`` fine-tuning."""

    def __init__(self, records: list[_TextOnlyRecord], n_keywords: int) -> None:
        self._records = records
        self._n_keywords = n_keywords

    def __len__(self) -> int:
        return len(self._records)

    @overload
    def __getitem__(self, index: int) -> TextOnlySample: ...

    @overload
    def __getitem__(self, index: slice) -> list[TextOnlySample]: ...

    def __getitem__(self, index: int | slice) -> TextOnlySample | list[TextOnlySample]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        from qt.models.llm.train import TextOnlySample

        rec = self._records[index]
        kw = np.zeros((self._n_keywords,), dtype=np.float32)
        if rec.keyword_idx.size > 0:
            kw[rec.keyword_idx] = 1.0
        return TextOnlySample(
            article_id=rec.article_id,
            released_at=rec.released_at,
            known_at=rec.known_at,
            text_ids=rec.text_ids,
            tickers_target=rec.mentioned_mask.astype(np.float32),
            keywords_target=kw,
            sentiment_target=rec.sentiment_target,
            event_target=rec.event_target,
        )


def _load_asset_schema(
    conn: psycopg.Connection,
) -> tuple[list[int], list[str], list[str]]:
    rows = conn.execute(
        "SELECT asset_id, ticker, asset_class FROM assets "
        "WHERE asset_class IN ('equity', 'etf', 'crypto') ORDER BY asset_id"
    ).fetchall()
    asset_ids = [int(r[0]) for r in rows]
    asset_tickers = [str(r[1]) for r in rows]
    crypto_tickers = [str(r[1]) for r in rows if str(r[2]).lower() == "crypto"]
    return asset_ids, asset_tickers, crypto_tickers


def fit_moe_expert(
    conn: psycopg.Connection,
    settings: Settings,
    asof: datetime,
    expert_name: str,
    *,
    ckpt_root: Path | None = None,
    root: Path | None = None,
    gpu: int | None = 0,
    micro_batch: int | None = None,
    grad_accum: int | None = None,
    max_articles: int | None = None,
    resume: bool = True,
) -> dict[str, object]:
    """Fine-tune one 1-pass ``DigestExpert`` ('stock' or 'crypto') strictly pre-holdout."""
    from qt.labels.build import adjusted_series
    from qt.models.llm.data import (
        encode_article_text,
        event_class,
        walk_forward_split_articles,
    )
    from qt.models.llm.infer import sanitize_article_text
    from qt.models.llm.passes import (
        EXPERT_CRYPTO,
        EXPERT_STOCK,
        DigestLlmSpec,
        route_article_domain,
    )
    from qt.models.llm.train import CKPT_FILE, finetune_digest_expert
    from qt.models.svm.job import load_articles
    from qt.models.svm.label import return_frame
    from qt.validation.holdout import check_training

    if expert_name not in ("stock", "crypto"):
        raise ValueError(f"expert_name must be 'stock' or 'crypto', got {expert_name!r}")
    target_domain = EXPERT_CRYPTO if expert_name == "crypto" else EXPERT_STOCK

    cfg: LlmCfg = settings.config.models.llm
    ms = settings.config.models.for_slot(SLOT)
    holdout = settings.config.validation.holdout

    tok_path = Path(cfg.pretrain.corpus_dir) / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"pretrain tokenizer not found at {tok_path}")
    tok = Tokenizer.from_file(str(tok_path))
    voc = _active_svm_vocab(conn, root)

    asset_ids, asset_tickers, crypto_tickers = _load_asset_schema(conn)
    crypto_set = frozenset(
        tok_s.upper()
        for t in crypto_tickers
        for tok_s in (str(t), str(t).removesuffix("/USD"))
    )

    arts = load_articles(conn, settings, asof)
    decision = pd.to_datetime(arts["released_at"], utc=True).dt.tz_convert(ET).dt.date
    arts = arts[(decision < holdout.start).to_numpy()].reset_index(drop=True)
    dom_mask = [
        route_article_domain(str(r.source), r.tickers, crypto_set) == target_domain
        for r in arts.itertuples(index=False)
    ]
    arts = arts[dom_mask].reset_index(drop=True)
    if max_articles is not None and len(arts) > max_articles:
        arts = arts.iloc[-max_articles:].reset_index(drop=True)
    if len(arts) < 4:
        raise RuntimeError(f"moe[{expert_name}] fit: only {len(arts)} pre-holdout articles")

    tickers = {t for ts in arts["tickers"] for t in ts}
    assets_df, series, bench = adjusted_series(conn, settings, asof, tickers)
    rets: dict[str, pd.DataFrame] = {}
    for aid, s in series.items():
        a = assets_df.loc[aid]
        tk = a["ticker"]
        key = tk if tk in tickers else tk.removesuffix("/USD")
        if key in tickers:
            rets[key] = return_frame(s, bench(a["asset_class"], tk), settings.config.labels)

    sent_map = _article_sentiment_and_known(arts, rets, asof, n_bins=cfg.sentiment_bins)
    del assets_df, series, bench, rets
    gc.collect()
    sent_map = {
        aid: (sbin, known_at)
        for aid, (sbin, known_at) in sent_map.items()
        if known_at.astimezone(ET).date() < holdout.start
    }
    arts = arts[arts["article_id"].isin(sent_map)].reset_index(drop=True)
    if len(arts) < 4:
        raise RuntimeError(f"moe[{expert_name}] fit: only {len(arts)} closed-label articles")

    clean_texts = [sanitize_article_text(str(t or "")) for t in arts["text"]]
    kw_csr = voc.transform(clean_texts)
    ticker_to_idx: dict[str, int] = {}
    for i, tk in enumerate(asset_tickers):
        ticker_to_idx[tk] = i
        ticker_to_idx[tk.removesuffix("/USD")] = i

    records: list[_TextOnlyRecord] = []
    for row_i, row in enumerate(arts.itertuples(index=False)):
        aid_i = int(row.article_id)
        sbin, known_at = sent_map[aid_i]
        ts = pd.Timestamp(row.released_at)
        ts_utc = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        rel_dt = ts_utc.to_pydatetime()
        if rel_dt.astimezone(ET).date() >= holdout.start:
            continue
        if known_at.astimezone(ET).date() >= holdout.start:
            continue
        ment = np.zeros(len(asset_ids), dtype=bool)
        for tk in row.tickers:
            idx = ticker_to_idx.get(tk)
            if idx is not None:
                ment[idx] = True
        clean = clean_texts[row_i]
        text_ids = encode_article_text(tok, clean, max_tokens=cfg.finetune.max_text_tokens)
        src = str(row.source)
        items_8k = (
            extract_8k_items(
                str(row.text or ""),
                title=getattr(row, "title", None),
                items=getattr(row, "items", None),
            )
            if src == "edgar_8k"
            else None
        )
        ev_cls = event_class(src, clean, items_8k or None, cfg)
        kw_idx = kw_csr[row_i].indices.astype(np.int32)
        records.append(
            _TextOnlyRecord(
                article_id=aid_i,
                released_at=rel_dt,
                known_at=known_at,
                text_ids=text_ids,
                mentioned_mask=ment,
                keyword_idx=kw_idx,
                sentiment_target=sbin,
                event_target=ev_cls,
            )
        )

    del clean_texts, kw_csr, arts
    check_training([r.released_at.astimezone(ET).date() for r in records], holdout)
    check_training([r.known_at.astimezone(ET).date() for r in records], holdout)

    train_idx, val_idx = walk_forward_split_articles(
        [r.released_at for r in records],
        val_frac=cfg.finetune.val_frac,
        embargo_days=cfg.finetune.embargo_days,
    )
    train_ds = IndexedTextOnlyDataset([records[i] for i in train_idx], len(voc.terms))
    val_ds = IndexedTextOnlyDataset([records[i] for i in val_idx], len(voc.terms))

    spec = DigestLlmSpec.from_cfg(
        cfg,
        vocab_size=tok.get_vocab_size(),
        n_assets=len(asset_ids),
        n_keywords=len(voc.terms),
        dropout=ms.dropout,
        checkpointing=True,
    )
    base_ckpt = ckpt_root if ckpt_root is not None else Path(cfg.finetune.ckpt_dir) / "moe"
    exp_ckpt = base_ckpt / expert_name
    pretrain_ckpt = Path(cfg.pretrain.ckpt_dir) / CKPT_FILE
    pad_id = tok.token_to_id("<pad>") or 0

    res = finetune_digest_expert(
        spec,
        cfg.finetune,
        settings.config.models.resources,
        train_ds,
        val_ds,
        ckpt_dir=exp_ckpt,
        expert_name=expert_name,
        pretrain_ckpt=pretrain_ckpt if pretrain_ckpt.exists() else None,
        pad_id=pad_id,
        gpu=gpu,
        compile_mode="off",
        micro_batch_override=micro_batch,
        grad_accum_override=grad_accum,
        resume=resume,
        check_start_ram=False,
    )
    summary = {
        "expert": expert_name,
        "status": res.status,
        "epoch": res.epoch,
        "best_val_loss": res.best_val_loss,
        "val_metrics": res.val_metrics,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "best_ckpt_path": str(res.best_ckpt_path),
        "ckpt_path": str(res.ckpt_path),
    }
    (exp_ckpt / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def fit_moe(
    conn: psycopg.Connection,
    settings: Settings,
    asof: datetime,
    *,
    gpus: Sequence[int] = (0, 1),
    micro_batch_stock: int = 16,
    micro_batch_crypto: int = 12,
    grad_accum: int = 2,
    ckpt_root: Path | None = None,
    root: Path | None = None,
    max_articles: int | None = None,
    resume: bool = True,
) -> tuple[str, int | None, dict[str, object]]:
    """Train both experts in parallel (stock on GPU 0, crypto on GPU 1) and register MoE bundle."""
    import torch

    cfg: LlmCfg = settings.config.models.llm
    ms = settings.config.models.for_slot(SLOT)
    holdout = settings.config.validation.holdout
    base_ckpt = ckpt_root if ckpt_root is not None else Path(cfg.finetune.ckpt_dir) / "moe"
    base_ckpt.mkdir(parents=True, exist_ok=True)

    avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
    valid_gpus = [int(g) for g in gpus if 0 <= int(g) < avail]

    if len(valid_gpus) >= 2:
        specs = [
            ("stock", valid_gpus[0], micro_batch_stock),
            ("crypto", valid_gpus[1], micro_batch_crypto),
        ]
        procs: list[tuple[str, int, subprocess.Popen[str]]] = []
        for exp_name, gpu_id, mb in specs:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            cmd = [
                sys.executable,
                "-m",
                "qt.models.llm.job",
                "--fit-moe",
                "--expert",
                exp_name,
                "--asof",
                asof.isoformat(),
                "--gpus",
                "0",
                "--micro-batch",
                str(mb),
                "--grad-accum",
                str(grad_accum),
            ]
            if max_articles is not None:
                cmd.extend(["--max-articles", str(max_articles)])
            if not resume:
                cmd.append("--no-resume")
            if root is not None:
                cmd.extend(["--_worker-root", str(root)])
            procs.append((exp_name, gpu_id, subprocess.Popen(cmd, env=env, text=True)))

        failed: list[tuple[str, int, int]] = []
        for exp_name, gpu_id, proc in procs:
            rc = proc.wait()
            if rc != 0:
                failed.append((exp_name, gpu_id, rc))
        if failed:
            raise RuntimeError(f"fit-moe worker(s) failed: {failed}")

        stock_sum = json.loads((base_ckpt / "stock" / "summary.json").read_text(encoding="utf-8"))
        crypto_sum = json.loads((base_ckpt / "crypto" / "summary.json").read_text(encoding="utf-8"))
    else:
        gpu0 = valid_gpus[0] if valid_gpus else None
        stock_sum = fit_moe_expert(
            conn,
            settings,
            asof,
            "stock",
            ckpt_root=base_ckpt,
            root=root,
            gpu=gpu0,
            micro_batch=micro_batch_stock,
            grad_accum=grad_accum,
            max_articles=max_articles,
            resume=resume,
        )
        crypto_sum = fit_moe_expert(
            conn,
            settings,
            asof,
            "crypto",
            ckpt_root=base_ckpt,
            root=root,
            gpu=gpu0,
            micro_batch=micro_batch_crypto,
            grad_accum=grad_accum,
            max_articles=max_articles,
            resume=resume,
        )

    if stock_sum["status"] != "completed" or crypto_sum["status"] != "completed":
        return NAME, None, {"stock": stock_sum, "crypto": crypto_sum}

    tok_path = Path(cfg.pretrain.corpus_dir) / "tokenizer.json"
    voc = _active_svm_vocab(conn, root)
    asset_ids, asset_tickers, crypto_tickers = _load_asset_schema(conn)

    version = 1 + (
        conn.execute(
            "SELECT max(version) FROM model_registry WHERE name = %s", (NAME,)
        ).fetchone()[0]
        or 0
    )
    conf = {
        "architecture": "moe_2expert",
        "llm": cfg.model_dump(mode="json"),
        "trainer": ms.model_dump(mode="json"),
        "asof": asof.isoformat(),
        "holdout_start": str(holdout.start),
        "experts": ["stock", "crypto"],
    }
    metrics = {
        "architecture": "moe_2expert",
        "stock_best_val_loss": stock_sum["best_val_loss"],
        "crypto_best_val_loss": crypto_sum["best_val_loss"],
        "stock_n_train": stock_sum["n_train"],
        "stock_n_val": stock_sum["n_val"],
        "crypto_n_train": crypto_sum["n_train"],
        "crypto_n_val": crypto_sum["n_val"],
        **{f"stock_{k}": v for k, v in dict(stock_sum["val_metrics"]).items()},
        **{f"crypto_{k}": v for k, v in dict(crypto_sum["val_metrics"]).items()},
    }
    # Register ONLY — NEVER call registry.activate!
    d = registry.register(conn, NAME, version, SLOT, conf, {}, metrics, root=root)

    for _exp_name, exp_sum, out_name in (
        ("stock", stock_sum, "stock_expert.pt"),
        ("crypto", crypto_sum, "crypto_expert.pt"),
    ):
        best_p = Path(str(exp_sum["best_ckpt_path"]))
        src_p = best_p if best_p.exists() else Path(str(exp_sum["ckpt_path"]))
        st = torch.load(src_p, map_location="cpu", weights_only=False)
        torch.save(st["model"], d / out_name)

    shutil.copy2(tok_path, d / "tokenizer.json")
    voc.save(d)
    (d / "schema.json").write_text(
        json.dumps(
            {
                "asset_ids": asset_ids,
                "asset_tickers": asset_tickers,
                "crypto_tickers": crypto_tickers,
                "asset_feature_keys": [],
                "market_feature_keys": [],
            }
        ),
        encoding="utf-8",
    )
    conn.commit()
    log.info("llm_moe_fit", extra={"version": version, **metrics})
    return NAME, version, metrics


def _partition_ids_for_gpus(
    article_ids: Sequence[int], gpus: Sequence[int]
) -> list[tuple[int, list[int]]]:
    """Partition article IDs across GPUs (62%/38% for asymmetric 2-GPU 5070/5060, else even)."""
    n = len(article_ids)
    if n == 0 or not gpus:
        return []
    if len(gpus) == 1:
        return [(int(gpus[0]), list(article_ids))]
    if len(gpus) == 2:
        split = int(round(n * 0.62))
        parts = [list(article_ids[:split]), list(article_ids[split:])]
        return [(int(g), p) for g, p in zip(gpus, parts, strict=True) if p]
    out: list[tuple[int, list[int]]] = []
    k = len(gpus)
    for idx, g in enumerate(gpus):
        lo = (n * idx) // k
        hi = (n * (idx + 1)) // k
        if hi > lo:
            out.append((int(g), list(article_ids[lo:hi])))
    return out


def _resolve_backfill_model_version(
    conn: psycopg.Connection, explicit: int | None
) -> tuple[str, int]:
    if explicit is not None:
        return NAME, int(explicit)
    active = registry.active(conn, SLOT)
    if active is not None and not active[0].startswith("stub_"):
        return active[0], int(active[1])
    row = conn.execute(
        "SELECT max(version) FROM model_registry WHERE name = %s", (NAME,)
    ).fetchone()
    if row is None or row[0] is None:
        raise RuntimeError(f"no registered {NAME!r} model found for --backfill-digests")
    return NAME, int(row[0])


def backfill_digests_dual_gpu(
    conn: psycopg.Connection,
    settings: Settings,
    *,
    model_version: int | None = None,
    gpus: Sequence[int] = (0, 1),
    sources: Sequence[str] = ("edgar_8k", "crypto_archive"),
    micro_batch: int = 48,
    limit: int | None = None,
    root: Path | None = None,
) -> int:
    """Orchestrate single- or dual-GPU language-pass backfill into ``article_digest``."""
    import torch

    from qt.models.llm.infer import backfill_language_digests, pending_digest_article_ids

    name, version = _resolve_backfill_model_version(conn, model_version)
    pending = pending_digest_article_ids(
        conn, settings, name, version, sources=sources, limit=limit
    )
    if not pending:
        log.info("backfill_digests_complete n_written=0 (nothing pending)")
        return 0

    avail_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    valid_gpus = [int(g) for g in gpus if 0 <= int(g) < avail_gpus]
    if len(valid_gpus) <= 1 or len(pending) < 256:
        gpu_arg = valid_gpus[0] if valid_gpus else None
        return backfill_language_digests(
            conn,
            settings,
            name,
            version,
            article_ids=pending,
            sources=sources,
            gpu=gpu_arg,
            micro_batch=micro_batch,
            root=root,
        )

    shards = _partition_ids_for_gpus(pending, valid_gpus)
    log.info(
        "backfill_digests_dual_gpu_launch model=%s version=%d total=%d shards=%s",
        name,
        version,
        len(pending),
        [(g, len(ids)) for g, ids in shards],
    )
    procs: list[tuple[int, subprocess.Popen[str], Path]] = []
    with tempfile.TemporaryDirectory(prefix="qt_digest_backfill_") as tmp_dir:
        for gpu_id, shard_ids in shards:
            ids_path = Path(tmp_dir) / f"ids_gpu{gpu_id}.json"
            ids_path.write_text(json.dumps(shard_ids), encoding="utf-8")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            cmd = [
                sys.executable,
                "-m",
                "qt.models.llm.job",
                "--backfill-digests",
                "--model-version",
                str(version),
                "--gpus",
                "0",
                "--micro-batch",
                str(micro_batch),
                "--sources",
                ",".join(sources),
                "--_worker-ids-file",
                str(ids_path),
            ]
            if root is not None:
                cmd.extend(["--_worker-root", str(root)])
            proc = subprocess.Popen(cmd, env=env, text=True)
            procs.append((gpu_id, proc, ids_path))

        failed: list[tuple[int, int]] = []
        for gpu_id, proc, _ in procs:
            rc = proc.wait()
            if rc != 0:
                failed.append((gpu_id, rc))
        if failed:
            raise RuntimeError(f"backfill-digests worker(s) failed: {failed}")

    row = conn.execute(
        "SELECT count(*) FROM article_digest WHERE model = %s AND version = %s "
        "AND article_id = ANY(%s)",
        (name, version, pending),
    ).fetchone()
    return int(row[0]) if row else 0


def main(argv: list[str] | None = None) -> int:
    from qt.common import config
    from qt.common import logging as qtlog
    from qt.db import conn as dbconn
    from qt.models.llm.infer import backfill_language_digests
    from qt.models.train.resources import check_start

    ap = argparse.ArgumentParser(prog="python -m qt.models.llm.job")
    ap.add_argument("--fit", action="store_true", help="fine-tune and register a new LLM version")
    ap.add_argument(
        "--fit-moe",
        action="store_true",
        help="fine-tune Stage B2 2-expert text-only MoE LLM (stock on GPU 0, crypto on GPU 1)",
    )
    ap.add_argument(
        "--expert",
        choices=("stock", "crypto"),
        default=None,
        help="train only one MoE expert (used internally by --fit-moe workers)",
    )
    ap.add_argument(
        "--backfill-digests",
        action="store_true",
        help="run language-pass-only backfill into article_digest for pre-holdout articles",
    )
    ap.add_argument("--asof", type=datetime.fromisoformat, help="label cutoff (default now)")
    ap.add_argument("--max-articles", type=int, default=None, help="optional cap on articles")
    ap.add_argument("--no-resume", action="store_true", help="ignore existing finetune checkpoint")
    ap.add_argument("--model-version", type=int, default=None, help="LLM version for backfill")
    ap.add_argument("--gpus", default="0,1", help="comma-separated GPU indices")
    ap.add_argument("--micro-batch", type=int, default=48, help="micro-batch size")
    ap.add_argument("--grad-accum", type=int, default=2, help="grad accum steps for --fit-moe")
    ap.add_argument(
        "--sources",
        default="edgar_8k,crypto_archive",
        help="comma-separated article sources for backfill",
    )
    ap.add_argument("--limit", type=int, default=None, help="optional article cap for backfill")
    ap.add_argument("--_worker-ids-file", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_worker-root", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if not a.fit and not a.fit_moe and not a.backfill_digests:
        ap.error("nothing to do: pass --fit, --fit-moe, or --backfill-digests")

    settings = config.load()
    connect = lambda: dbconn.connect(settings)  # noqa: E731
    qtlog.setup(settings, connect=connect)

    if a.backfill_digests:
        srcs = [s.strip() for s in a.sources.split(",") if s.strip()]
        root = Path(a._worker_root) if a._worker_root else None
        with connect() as conn:
            if a._worker_ids_file:
                ids = json.loads(Path(a._worker_ids_file).read_text(encoding="utf-8"))
                name, version = _resolve_backfill_model_version(conn, a.model_version)
                gpu_val = int(a.gpus.split(",")[0]) if a.gpus.strip() else None
                n_written = backfill_language_digests(
                    conn,
                    settings,
                    name,
                    version,
                    article_ids=ids,
                    sources=srcs,
                    gpu=gpu_val,
                    micro_batch=a.micro_batch,
                    root=root,
                )
                print(f"worker gpu={gpu_val} wrote {n_written} digests for {name}@{version}")
            else:
                gpu_list = [int(g.strip()) for g in a.gpus.split(",") if g.strip()]
                n_written = backfill_digests_dual_gpu(
                    conn,
                    settings,
                    model_version=a.model_version,
                    gpus=gpu_list,
                    sources=srcs,
                    micro_batch=a.micro_batch,
                    limit=a.limit,
                    root=root,
                )
                print(f"backfill-digests complete: {n_written} rows in article_digest")
        return 0

    now = datetime.now(UTC)
    check_start(settings.config.models.resources, now)
    asof = a.asof.replace(tzinfo=a.asof.tzinfo or UTC) if a.asof else now
    root = Path(a._worker_root) if a._worker_root else None
    with connect() as conn:
        if a.fit_moe:
            gpu_list = [int(g.strip()) for g in a.gpus.split(",") if g.strip()]
            if a.expert is not None:
                res_exp = fit_moe_expert(
                    conn,
                    settings,
                    asof,
                    a.expert,
                    root=root,
                    gpu=gpu_list[0] if gpu_list else None,
                    micro_batch=a.micro_batch,
                    grad_accum=a.grad_accum,
                    max_articles=a.max_articles,
                    resume=not a.no_resume,
                )
                print(json.dumps(res_exp, indent=2, default=str))
            else:
                name, version, metrics = fit_moe(
                    conn,
                    settings,
                    asof,
                    gpus=gpu_list,
                    grad_accum=a.grad_accum,
                    root=root,
                    max_articles=a.max_articles,
                    resume=not a.no_resume,
                )
                print(
                    json.dumps(
                        {"name": name, "version": version, "metrics": metrics},
                        indent=2,
                        default=str,
                    )
                )
            return 0
        name, version, res = fit(
            conn,
            settings,
            asof,
            max_articles=a.max_articles,
            resume=not a.no_resume,
        )
        if version is None:
            print(
                f"paused {name} (status={res.status}, epoch={res.epoch}/{res.total_epochs}); "
                f"not registered — resume from {res.ckpt_path}"
            )
        else:
            print(
                f"registered {name} v{version}: best_val_loss={res.best_val_loss:.4f}",
                res.val_metrics,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
