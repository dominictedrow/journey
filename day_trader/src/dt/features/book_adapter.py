"""Dual-Tier Microstructure Book Adapter (Tier B Databento L3 <-> Tier C Free L1 + VCRB/PoC).

Produces the exact ``BookSnapshotContract`` tensors regardless of data tier, enforcing
strict PIT filtering (``released_at <= as_of_utc``) on every input stream.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from dt.collect.alpaca_sip_iex import L1_EVENT_CODES, IexL1Event
from dt.common.calendar import IntradaySessionCalendar
from dt.common.config import BookAdapterCfg, load_settings
from dt.common.schemas import BookSnapshotContract

_EPS = 1e-9


def _require_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        raise ValueError(f"as_of_utc must be timezone-aware UTC; got {ts!r}")
    return ts.astimezone(UTC)


def stoikov_micro_price(
    bid_px: np.ndarray | float,
    bid_sz: np.ndarray | float,
    ask_px: np.ndarray | float,
    ask_sz: np.ndarray | float,
    *,
    levels: int = 3,
) -> float:
    """Compute multi-level Stoikov volume-imbalance weighted micro-price.

    For 1 level: ``(bid_px * ask_sz + ask_px * bid_sz) / (bid_sz + ask_sz)``.
    For multiple levels ``l = 0..levels-1``: exponentially distance-weighted average
    of per-level imbalance-adjusted micro-prices.
    """
    bp = np.atleast_1d(np.asarray(bid_px, dtype=np.float64))[:levels]
    bs = np.maximum(np.atleast_1d(np.asarray(bid_sz, dtype=np.float64))[:levels], 0.0)
    ap = np.atleast_1d(np.asarray(ask_px, dtype=np.float64))[:levels]
    az = np.maximum(np.atleast_1d(np.asarray(ask_sz, dtype=np.float64))[:levels], 0.0)

    valid = np.isfinite(bp) & np.isfinite(ap) & (bp > 0.0) & (ap > 0.0)
    if not np.any(valid):
        return 0.0

    bp, bs, ap, az = bp[valid], bs[valid], ap[valid], az[valid]
    decay = np.power(0.5, np.arange(len(bp), dtype=np.float64))
    w_bid = float(np.sum(decay * bs))
    w_ask = float(np.sum(decay * az))
    tot = w_bid + w_ask
    best_bid = float(bp[0])
    best_ask = float(ap[0])
    if tot <= _EPS:
        return 0.5 * (best_bid + best_ask)
    # Multi-level Stoikov micro-price bounded strictly inside [best_bid, best_ask]
    return float((best_bid * w_ask + best_ask * w_bid) / tot)


def _mbo_action_to_code(action: str, side: str) -> tuple[int, float]:
    act = action.upper()
    sd = side.upper()
    is_bid = sd in ("B", "BID", "BUY", "1", "+1")
    is_ask = sd in ("A", "ASK", "S", "SELL", "-1")
    side_val = 1.0 if is_bid else (-1.0 if is_ask else 0.0)

    if act in ("A", "ADD"):
        return (L1_EVENT_CODES["Bid_Add"] if is_bid else L1_EVENT_CODES["Ask_Add"]), side_val
    if act in ("C", "CANCEL", "R", "CLEAR"):
        return (L1_EVENT_CODES["Bid_Pull"] if is_bid else L1_EVENT_CODES["Ask_Pull"]), side_val
    if act in ("T", "F", "TRADE", "FILL"):
        if is_bid:
            return L1_EVENT_CODES["Buy_Trade"], 1.0
        if is_ask:
            return L1_EVENT_CODES["Sell_Trade"], -1.0
        return L1_EVENT_CODES["Neutral_Trade"], 0.0
    if act in ("M", "MODIFY"):
        return L1_EVENT_CODES["Quote_Modify"], side_val
    return L1_EVENT_CODES["Neutral_Trade"], side_val


def _compute_slow_stats_from_bars_and_events(
    *,
    as_of_utc: datetime,
    mid_price: float,
    spread_ticks: float,
    l1_depth: float,
    ofi_1m: float,
    add_rate: float,
    cancel_rate: float,
    trade_rate: float,
    bars_1m_df: pd.DataFrame | None,
    calendar: IntradaySessionCalendar | None,
    slow_dim: int,
) -> np.ndarray:
    """Build the 12-dim physical-clock slow context vector strictly using data <= as_of_utc."""
    drift_1m = 0.0
    drift_5m = 0.0
    drift_15m = 0.0
    rv_15m = 0.0

    if bars_1m_df is not None and not bars_1m_df.empty:
        rel_col = "released_at" if "released_at" in bars_1m_df.columns else "ts"
        rel_ts = pd.to_datetime(bars_1m_df[rel_col], utc=True)
        hist = bars_1m_df[rel_ts <= as_of_utc].sort_values(rel_col, kind="mergesort")
        closes = hist["close"].to_numpy(dtype=np.float64)
        if len(closes) >= 2:
            c_now = closes[-1] if closes[-1] > 0 else max(mid_price, _EPS)
            if len(closes) >= 2 and closes[-2] > 0:
                drift_1m = float(math.log(c_now / closes[-2]))
            if len(closes) >= 6 and closes[-6] > 0:
                drift_5m = float(math.log(c_now / closes[-6]))
            elif closes[0] > 0:
                drift_5m = float(math.log(c_now / closes[0]))
            if len(closes) >= 16 and closes[-16] > 0:
                drift_15m = float(math.log(c_now / closes[-16]))
            elif closes[0] > 0:
                drift_15m = float(math.log(c_now / closes[0]))
            tail = closes[-16:]
            if len(tail) >= 2:
                rets = np.diff(np.log(np.maximum(tail, _EPS)))
                rv_15m = float(np.sqrt(np.mean(rets * rets)))

    otr = float((add_rate + cancel_rate) / max(trade_rate, 1e-3))
    cal = calendar or IntradaySessionCalendar()
    mins_left = cal.minutes_to_flat(as_of_utc)
    time_to_1555_norm = float(np.clip(mins_left / 385.0, 0.0, 1.0))

    raw = np.array(
        [
            drift_1m,
            drift_5m,
            drift_15m,
            rv_15m,
            float(spread_ticks),
            float(math.log1p(max(l1_depth, 0.0))),
            float(math.log1p(max(add_rate, 0.0))),
            float(math.log1p(max(cancel_rate, 0.0))),
            float(math.log1p(max(trade_rate, 0.0))),
            float(math.log1p(max(otr, 0.0))),
            float(ofi_1m),
            time_to_1555_norm,
        ],
        dtype=np.float32,
    )
    if len(raw) == slow_dim:
        return raw
    out = np.zeros(slow_dim, dtype=np.float32)
    n = min(slow_dim, len(raw))
    out[:n] = raw[:n]
    return out


def from_databento_l3(
    mbo_df: pd.DataFrame,
    mbp10_df: pd.DataFrame,
    *,
    as_of_utc: datetime,
    bars_1m_df: pd.DataFrame | None = None,
    calendar: IntradaySessionCalendar | None = None,
    cfg: BookAdapterCfg | None = None,
) -> BookSnapshotContract:
    """Assemble ``BookSnapshotContract`` from Tier B Databento L3 MBO + MBP-10 streams.

    Strictly filters all inputs to ``released_at <= as_of_utc`` before computing any
    ring buffer, LOB tensor, slow stat, or liquidity wall feature.
    """
    t_utc = _require_utc(as_of_utc)
    bcfg = cfg or load_settings().features.book_adapter
    tick = bcfg.tick_size_es
    ring_len = bcfg.event_ring_len
    lob_len = bcfg.lob_seq_len
    n_levels = bcfg.lob_levels
    wall_k = bcfg.wall_levels_per_side

    # Strict PIT slice
    if not mbo_df.empty:
        mbo_rel = pd.to_datetime(
            mbo_df["released_at"] if "released_at" in mbo_df.columns else mbo_df["ts_event"],
            utc=True,
        )
        mbo_pit = mbo_df[mbo_rel <= t_utc].sort_values("ts_event", kind="mergesort")
    else:
        mbo_pit = mbo_df

    if not mbp10_df.empty:
        mbp_rel = pd.to_datetime(
            mbp10_df["released_at"] if "released_at" in mbp10_df.columns else mbp10_df["ts_event"],
            utc=True,
        )
        mbp_pit = mbp10_df[mbp_rel <= t_utc].sort_values("ts_event", kind="mergesort")
    else:
        mbp_pit = mbp10_df

    # Extract latest MBP-10 state and build (lob_len, 4 * n_levels) tensor
    lob_seq = np.zeros((lob_len, 4 * n_levels), dtype=np.float32)
    bid_pxs = np.zeros(n_levels, dtype=np.float64)
    bid_szs = np.zeros(n_levels, dtype=np.float64)
    ask_pxs = np.zeros(n_levels, dtype=np.float64)
    ask_szs = np.zeros(n_levels, dtype=np.float64)

    twa_spread_ticks = 1.0
    if not mbp_pit.empty:
        tail_mbp = mbp_pit.iloc[-lob_len:]
        cols_order: list[str] = []
        for lvl in range(n_levels):
            idx = f"{lvl:02d}"
            cols_order.extend([f"ask_px_{idx}", f"ask_sz_{idx}", f"bid_px_{idx}", f"bid_sz_{idx}"])
        raw_mat = tail_mbp[cols_order].to_numpy(dtype=np.float64)
        # Convert prices to relative ticks around each row's mid-price for stationarity
        row_mid = 0.5 * (raw_mat[:, 0] + raw_mat[:, 2])
        norm_mat = raw_mat.copy()
        for lvl in range(n_levels):
            base = 4 * lvl
            norm_mat[:, base] = (raw_mat[:, base] - row_mid) / tick
            norm_mat[:, base + 1] = np.log1p(np.maximum(raw_mat[:, base + 1], 0.0))
            norm_mat[:, base + 2] = (raw_mat[:, base + 2] - row_mid) / tick
            norm_mat[:, base + 3] = np.log1p(np.maximum(raw_mat[:, base + 3], 0.0))

        m_rows = len(norm_mat)
        lob_seq[lob_len - m_rows :] = norm_mat.astype(np.float32)
        if m_rows < lob_len and m_rows > 0:
            lob_seq[: lob_len - m_rows] = norm_mat[0].astype(np.float32)

        last_row = raw_mat[-1]
        for lvl in range(n_levels):
            base = 4 * lvl
            ask_pxs[lvl] = last_row[base]
            ask_szs[lvl] = last_row[base + 1]
            bid_pxs[lvl] = last_row[base + 2]
            bid_szs[lvl] = last_row[base + 3]

        spreads = np.maximum((raw_mat[:, 0] - raw_mat[:, 2]) / tick, 0.0)
        twa_spread_ticks = float(np.mean(spreads))

    if bid_pxs[0] > 0 and ask_pxs[0] > 0:
        mid_price = 0.5 * (bid_pxs[0] + ask_pxs[0])
        micro_price = stoikov_micro_price(bid_pxs, bid_szs, ask_pxs, ask_szs, levels=3)
        spread_ticks = max((ask_pxs[0] - bid_pxs[0]) / tick, 0.0)
    elif not mbo_pit.empty:
        mid_price = float(mbo_pit["price"].iloc[-1])
        micro_price = mid_price
        spread_ticks = 1.0
    else:
        mid_price = 0.0
        micro_price = 0.0
        spread_ticks = 0.0

    # Build 128-event MBO ring buffer
    event_types = np.full(ring_len, L1_EVENT_CODES["Neutral_Trade"], dtype=np.int64)
    event_cont = np.zeros((ring_len, 5), dtype=np.float32)

    add_cnt = 0.0
    cancel_cnt = 0.0
    trade_cnt = 0.0
    ofi_1m = 0.0
    window_start = t_utc - timedelta(seconds=60)

    # Track per-tick-bin event stats for wall features
    bin_add: dict[int, float] = {}
    bin_pull: dict[int, float] = {}
    bin_vol: dict[int, float] = {}

    if not mbo_pit.empty:
        ts_all = pd.to_datetime(mbo_pit["ts_event"], utc=True)
        # Recent 60s window for rates & OFI
        recent = mbo_pit[ts_all >= window_start]
        for row in recent.itertuples(index=False):
            code, sd = _mbo_action_to_code(str(row.action), str(row.side))
            sz = float(row.size)
            px = float(row.price)
            pbin = int(round(px / (bcfg.vcrb_bin_ticks * tick)))
            if code in (L1_EVENT_CODES["Bid_Add"], L1_EVENT_CODES["Ask_Add"]):
                add_cnt += 1.0
                ofi_1m += sd * sz
                bin_add[pbin] = bin_add.get(pbin, 0.0) + sz
            elif code in (L1_EVENT_CODES["Bid_Pull"], L1_EVENT_CODES["Ask_Pull"]):
                cancel_cnt += 1.0
                ofi_1m -= sd * sz
                bin_pull[pbin] = bin_pull.get(pbin, 0.0) + sz
            elif code in (L1_EVENT_CODES["Buy_Trade"], L1_EVENT_CODES["Sell_Trade"]):
                trade_cnt += 1.0
                ofi_1m += sd * sz
                bin_vol[pbin] = bin_vol.get(pbin, 0.0) + sz

        tail_mbo = mbo_pit.iloc[-ring_len:]
        tail_ts = pd.to_datetime(tail_mbo["ts_event"], utc=True).to_list()
        offset = ring_len - len(tail_mbo)
        prev_ts: pd.Timestamp | None = None
        pairs = zip(tail_mbo.itertuples(index=False), tail_ts, strict=True)
        for idx_i, (row, rts) in enumerate(pairs):
            pos = offset + idx_i
            code, sd = _mbo_action_to_code(str(row.action), str(row.side))
            event_types[pos] = code
            px = float(row.price)
            sz = max(float(row.size), 0.0)
            ref_best = bid_pxs[0] if (sd >= 0 and bid_pxs[0] > 0) else (
                ask_pxs[0] if (sd < 0 and ask_pxs[0] > 0) else mid_price
            )
            tick_dist = abs(px - ref_best) / tick if ref_best > 0 else 0.0
            dt_us = (
                max((rts - prev_ts).total_seconds() * 1e6, 0.0) if prev_ts is not None else 0.0
            )
            prev_ts = rts
            signed_px_rel = ((px - mid_price) / tick) if mid_price > 0 else 0.0
            event_cont[pos] = np.array(
                [
                    sd,
                    math.log1p(tick_dist),
                    math.log1p(sz),
                    math.log1p(dt_us),
                    float(np.clip(signed_px_rel, -50.0, 50.0)),
                ],
                dtype=np.float32,
            )

    l1_depth = float(bid_szs[0] + ask_szs[0])
    slow_stats = _compute_slow_stats_from_bars_and_events(
        as_of_utc=t_utc,
        mid_price=mid_price,
        spread_ticks=twa_spread_ticks,
        l1_depth=l1_depth,
        ofi_1m=float(math.copysign(math.log1p(abs(ofi_1m)), ofi_1m)),
        add_rate=add_cnt / 60.0,
        cancel_rate=cancel_cnt / 60.0,
        trade_rate=trade_cnt / 60.0,
        bars_1m_df=bars_1m_df,
        calendar=calendar,
        slow_dim=bcfg.slow_stat_dim,
    )

    # Top-5 Bid & Ask liquidity wall tensors (5, 8):
    # [dist_ticks, log_liq, vcrb_share, ofi_local, pull_rate, add_rate, q_surv, is_poc]
    total_vol = sum(bin_vol.values()) + _EPS
    poc_bin = max(bin_vol, key=lambda k: bin_vol[k]) if bin_vol else None
    bid_walls = np.zeros((wall_k, 8), dtype=np.float32)
    ask_walls = np.zeros((wall_k, 8), dtype=np.float32)

    def _fill_walls(
        pxs: np.ndarray, szs: np.ndarray, target: np.ndarray, side_sign: float
    ) -> None:
        order = np.argsort(-szs)[:wall_k]
        for rank, lvl in enumerate(order):
            px = float(pxs[lvl])
            sz = max(float(szs[lvl]), 0.0)
            if px <= 0.0 and sz <= 0.0:
                continue
            pbin = int(round(px / (bcfg.vcrb_bin_ticks * tick)))
            dist_t = abs(mid_price - px) / tick if mid_price > 0 else float(lvl + 1)
            v_share = bin_vol.get(pbin, 0.0) / total_vol
            add_r = bin_add.get(pbin, 0.0) / 60.0
            pull_r = bin_pull.get(pbin, 0.0) / 60.0
            ofi_loc = side_sign * (add_r - pull_r)
            q_surv = float(np.clip(sz / (sz + bin_pull.get(pbin, 0.0) + 1.0), 0.0, 1.0))
            is_poc = 1.0 if (poc_bin is not None and pbin == poc_bin) else 0.0
            target[rank] = np.array(
                [
                    dist_t,
                    math.log1p(sz),
                    v_share,
                    ofi_loc,
                    math.log1p(pull_r),
                    math.log1p(add_r),
                    q_surv,
                    is_poc,
                ],
                dtype=np.float32,
            )

    _fill_walls(bid_pxs, bid_szs, bid_walls, 1.0)
    _fill_walls(ask_pxs, ask_szs, ask_walls, -1.0)

    return BookSnapshotContract(
        tier="databento_l3",
        as_of_utc=t_utc,
        mid_price=float(mid_price),
        micro_price=float(micro_price),
        spread_ticks=float(spread_ticks),
        event_types=event_types,
        event_cont=event_cont,
        slow_stats=slow_stats,
        lob_seq=lob_seq,
        bid_walls=bid_walls,
        ask_walls=ask_walls,
    )


def from_tier_c_l1_vp(
    l1_events: Sequence[IexL1Event] | pd.DataFrame,
    *,
    as_of_utc: datetime,
    spy_to_es_basis: float = 0.0,
    basis_ratio: float = 10.0,
    bars_1m_df: pd.DataFrame | None = None,
    calendar: IntradaySessionCalendar | None = None,
    cfg: BookAdapterCfg | None = None,
) -> BookSnapshotContract:
    """Assemble ``BookSnapshotContract`` from Tier C L1 quotes/trades + decaying VCRB/PoC profile.

    Maps equity ETF prices (e.g. SPY) to ES tick coordinates via
    ``es_px = basis_ratio * px + spy_to_es_basis``, constructs an exponentially decaying
    intraday Volume-at-Price (VCRB) profile strictly from events with ``released_at <= as_of_utc``,
    and emits the EXACT same contract shapes as Tier B Databento L3.
    """
    t_utc = _require_utc(as_of_utc)
    bcfg = cfg or load_settings().features.book_adapter
    tick = bcfg.tick_size_es
    bin_width = bcfg.vcrb_bin_ticks * tick
    ring_len = bcfg.event_ring_len
    lob_len = bcfg.lob_seq_len
    n_levels = bcfg.lob_levels
    wall_k = bcfg.wall_levels_per_side
    halflife_sec = bcfg.vcrb_decay_halflife_min * 60.0

    # Normalize input stream into list of dicts strictly filtered by released_at <= t_utc
    records: list[dict[str, float | int | datetime | str | None]] = []
    if isinstance(l1_events, pd.DataFrame):
        if not l1_events.empty:
            rel_col = "released_at" if "released_at" in l1_events.columns else "ts"
            rel_s = pd.to_datetime(l1_events[rel_col], utc=True)
            pit_df = l1_events[rel_s <= t_utc].sort_values(rel_col, kind="mergesort")
            for row in pit_df.itertuples(index=False):
                rec_ts = pd.Timestamp(getattr(row, rel_col)).to_pydatetime().astimezone(UTC)
                ev_ts = (
                    pd.Timestamp(row.ts).to_pydatetime().astimezone(UTC)
                    if hasattr(row, "ts")
                    else rec_ts
                )
                kind = str(getattr(row, "kind", "trade"))
                agg = int(getattr(row, "aggressor_side", 0) or 0)
                if kind == "trade":
                    if agg > 0:
                        label = "Buy_Trade"
                    elif agg < 0:
                        label = "Sell_Trade"
                    else:
                        label = "Neutral_Trade"
                    px = float(getattr(row, "trade_px", 0.0) or 0.0)
                    sz = float(getattr(row, "trade_sz", 0.0) or 0.0)
                    side = agg
                else:
                    label = str(getattr(row, "event_label", "Bid_Add"))
                    bp = getattr(row, "bid_px", None)
                    ap = getattr(row, "ask_px", None)
                    px = float(bp if bp is not None else (ap or 0.0))
                    sz = float(getattr(row, "bid_sz", 0.0) or getattr(row, "ask_sz", 0.0) or 0.0)
                    side = 1 if label.startswith("Bid") else -1
                bp_v = getattr(row, "bid_px", None)
                bs_v = getattr(row, "bid_sz", None)
                ap_v = getattr(row, "ask_px", None)
                as_v = getattr(row, "ask_sz", None)
                records.append(
                    {
                        "ts_utc": ev_ts,
                        "released_at": rec_ts,
                        "event_code": L1_EVENT_CODES.get(label, L1_EVENT_CODES["Neutral_Trade"]),
                        "side": side,
                        "price": px,
                        "size": sz,
                        "bid_px": float(bp_v) if bp_v is not None else None,
                        "bid_sz": float(bs_v) if bs_v is not None else None,
                        "ask_px": float(ap_v) if ap_v is not None else None,
                        "ask_sz": float(as_v) if as_v is not None else None,
                        "kind": kind,
                    }
                )
    else:
        for ev in l1_events:
            rel_t = _require_utc(ev.released_at)
            if rel_t <= t_utc:
                records.append(
                    {
                        "ts_utc": _require_utc(ev.ts_utc),
                        "released_at": rel_t,
                        "event_code": int(ev.event_code),
                        "side": int(ev.side),
                        "price": float(ev.price),
                        "size": float(ev.size),
                        "bid_px": ev.bid_px,
                        "bid_sz": ev.bid_sz,
                        "ask_px": ev.ask_px,
                        "ask_sz": ev.ask_sz,
                        "kind": ev.kind,
                    }
                )
        records.sort(key=lambda r: (r["released_at"], r["ts_utc"]))  # type: ignore[arg-type]

    def _to_es(px: float | None) -> float | None:
        if px is None or not math.isfinite(px) or px <= 0.0:
            return None
        return basis_ratio * px + spy_to_es_basis

    # Build exponentially decaying VCRB liquidity profile and track L1 quote state
    vcrb_bins: dict[int, float] = {}
    bin_add: dict[int, float] = {}
    bin_pull: dict[int, float] = {}
    latest_bid_px: float | None = None
    latest_bid_sz: float = 0.0
    latest_ask_px: float | None = None
    latest_ask_sz: float = 0.0
    last_es_px: float = 0.0

    add_cnt = 0.0
    cancel_cnt = 0.0
    trade_cnt = 0.0
    ofi_1m = 0.0
    spread_samples: list[float] = []
    window_start = t_utc - timedelta(seconds=60)

    # Also keep per-event snapshots for lob_seq construction (last lob_len events)
    snap_history: list[tuple[float, float, float, float]] = []

    for rec in records:
        ev_ts = rec["released_at"]
        assert isinstance(ev_ts, datetime)
        age_sec = max((t_utc - ev_ts).total_seconds(), 0.0)
        decay = 0.5 ** (age_sec / halflife_sec)

        bp = _to_es(rec["bid_px"])  # type: ignore[arg-type]
        ap = _to_es(rec["ask_px"])  # type: ignore[arg-type]
        es_px = _to_es(float(rec["price"]))  # type: ignore[arg-type]
        sz = max(float(rec["size"]), 0.0)  # type: ignore[arg-type]
        code = int(rec["event_code"])  # type: ignore[arg-type]
        side = float(rec["side"])  # type: ignore[arg-type]

        if bp is not None:
            latest_bid_px = bp
            if rec["bid_sz"] is not None:
                latest_bid_sz = max(float(rec["bid_sz"]), 0.0)  # type: ignore[arg-type]
        if ap is not None:
            latest_ask_px = ap
            if rec["ask_sz"] is not None:
                latest_ask_sz = max(float(rec["ask_sz"]), 0.0)  # type: ignore[arg-type]
        if es_px is not None:
            last_es_px = es_px
            pbin = int(round(es_px / bin_width))
            weight_mult = 2.0 if rec["kind"] == "trade" else 0.5
            vcrb_bins[pbin] = vcrb_bins.get(pbin, 0.0) + decay * weight_mult * sz

            if ev_ts >= window_start:
                if code in (L1_EVENT_CODES["Bid_Add"], L1_EVENT_CODES["Ask_Add"]):
                    add_cnt += 1.0
                    ofi_1m += side * sz
                    bin_add[pbin] = bin_add.get(pbin, 0.0) + sz
                elif code in (L1_EVENT_CODES["Bid_Pull"], L1_EVENT_CODES["Ask_Pull"]):
                    cancel_cnt += 1.0
                    ofi_1m -= side * sz
                    bin_pull[pbin] = bin_pull.get(pbin, 0.0) + sz
                elif code in (L1_EVENT_CODES["Buy_Trade"], L1_EVENT_CODES["Sell_Trade"]):
                    trade_cnt += 1.0
                    ofi_1m += side * sz

        if (
            latest_bid_px is not None
            and latest_ask_px is not None
            and latest_ask_px >= latest_bid_px
        ):
            snap_history.append((latest_ask_px, latest_ask_sz, latest_bid_px, latest_bid_sz))
            spread_samples.append((latest_ask_px - latest_bid_px) / tick)

    if latest_bid_px is not None and latest_ask_px is not None:
        mid_price = 0.5 * (latest_bid_px + latest_ask_px)
        micro_price = stoikov_micro_price(
            latest_bid_px, latest_bid_sz, latest_ask_px, latest_ask_sz, levels=1
        )
        spread_ticks = max((latest_ask_px - latest_bid_px) / tick, 0.0)
    else:
        mid_price = last_es_px
        micro_price = last_es_px
        spread_ticks = 1.0 if last_es_px > 0.0 else 0.0

    # Build 128-event ring buffer
    event_types = np.full(ring_len, L1_EVENT_CODES["Neutral_Trade"], dtype=np.int64)
    event_cont = np.zeros((ring_len, 5), dtype=np.float32)
    tail_recs = records[-ring_len:]
    offset = ring_len - len(tail_recs)
    prev_t: datetime | None = None
    for i, rec in enumerate(tail_recs):
        pos = offset + i
        code = int(rec["event_code"])  # type: ignore[arg-type]
        sd = float(rec["side"])  # type: ignore[arg-type]
        es_px = _to_es(float(rec["price"])) or mid_price  # type: ignore[arg-type]
        sz = max(float(rec["size"]), 0.0)  # type: ignore[arg-type]
        ev_t = rec["released_at"]
        assert isinstance(ev_t, datetime)
        dt_us = max((ev_t - prev_t).total_seconds() * 1e6, 0.0) if prev_t is not None else 0.0
        prev_t = ev_t

        ref_best = (
            latest_bid_px
            if (sd >= 0 and latest_bid_px is not None)
            else (latest_ask_px if (sd < 0 and latest_ask_px is not None) else mid_price)
        )
        dist_t = abs(es_px - ref_best) / tick if ref_best > 0 else 0.0
        signed_rel = ((es_px - mid_price) / tick) if mid_price > 0 else 0.0
        event_types[pos] = code
        event_cont[pos] = np.array(
            [
                sd,
                math.log1p(dist_t),
                math.log1p(sz),
                math.log1p(dt_us),
                float(np.clip(signed_rel, -50.0, 50.0)),
            ],
            dtype=np.float32,
        )

    # Synthesize 10-level LOB sequence from L1 quote + decaying VCRB ladder
    lob_seq = np.zeros((lob_len, 4 * n_levels), dtype=np.float32)
    tail_snaps = snap_history[-lob_len:]
    if tail_snaps:
        start_row = lob_len - len(tail_snaps)
        for idx_r, (ap, az, bp, bs) in enumerate(tail_snaps):
            rmid = 0.5 * (ap + bp)
            row_vec = np.zeros(4 * n_levels, dtype=np.float32)
            # Level 0 = live L1 quote
            row_vec[0] = float((ap - rmid) / tick)
            row_vec[1] = float(math.log1p(max(az, 0.0)))
            row_vec[2] = float((bp - rmid) / tick)
            row_vec[3] = float(math.log1p(max(bs, 0.0)))
            # Levels 1..9 = decaying VCRB synthetic depth ladder at +/- lvl ticks
            base_ask_bin = int(round(ap / bin_width))
            base_bid_bin = int(round(bp / bin_width))
            for lvl in range(1, n_levels):
                a_bin = base_ask_bin + lvl
                b_bin = base_bid_bin - lvl
                a_px = a_bin * bin_width
                b_px = b_bin * bin_width
                a_sz = vcrb_bins.get(a_bin, 0.0)
                b_sz = vcrb_bins.get(b_bin, 0.0)
                c = 4 * lvl
                row_vec[c] = float((a_px - rmid) / tick)
                row_vec[c + 1] = float(math.log1p(max(a_sz, 0.0)))
                row_vec[c + 2] = float((b_px - rmid) / tick)
                row_vec[c + 3] = float(math.log1p(max(b_sz, 0.0)))
            lob_seq[start_row + idx_r] = row_vec
        if start_row > 0:
            lob_seq[:start_row] = lob_seq[start_row]

    # Top-5 Bid & Top-5 Ask liquidity wall tensors from VCRB/PoC profile
    total_vcrb = sum(vcrb_bins.values()) + _EPS
    poc_bin = max(vcrb_bins, key=lambda k: vcrb_bins[k]) if vcrb_bins else None
    mid_bin = int(round(mid_price / bin_width)) if mid_price > 0 else 0

    bid_candidates = [(b, v) for b, v in vcrb_bins.items() if b <= mid_bin]
    ask_candidates = [(b, v) for b, v in vcrb_bins.items() if b >= mid_bin]
    bid_candidates.sort(key=lambda x: (-x[1], -x[0]))
    ask_candidates.sort(key=lambda x: (-x[1], x[0]))

    bid_walls = np.zeros((wall_k, 8), dtype=np.float32)
    ask_walls = np.zeros((wall_k, 8), dtype=np.float32)

    def _fill_vcrb_walls(
        cands: list[tuple[int, float]], target: np.ndarray, side_sign: float
    ) -> None:
        for rank, (pbin, vol) in enumerate(cands[:wall_k]):
            px = pbin * bin_width
            dist_t = abs(mid_price - px) / tick if mid_price > 0 else float(rank + 1)
            v_share = vol / total_vcrb
            add_r = bin_add.get(pbin, 0.0) / 60.0
            pull_r = bin_pull.get(pbin, 0.0) / 60.0
            ofi_loc = side_sign * (add_r - pull_r)
            q_surv = float(np.clip(vol / (vol + bin_pull.get(pbin, 0.0) + 1.0), 0.0, 1.0))
            is_poc = 1.0 if (poc_bin is not None and pbin == poc_bin) else 0.0
            target[rank] = np.array(
                [
                    dist_t,
                    math.log1p(max(vol, 0.0)),
                    v_share,
                    ofi_loc,
                    math.log1p(pull_r),
                    math.log1p(add_r),
                    q_surv,
                    is_poc,
                ],
                dtype=np.float32,
            )

    _fill_vcrb_walls(bid_candidates, bid_walls, 1.0)
    _fill_vcrb_walls(ask_candidates, ask_walls, -1.0)

    twa_spread = float(np.mean(spread_samples)) if spread_samples else spread_ticks
    slow_stats = _compute_slow_stats_from_bars_and_events(
        as_of_utc=t_utc,
        mid_price=mid_price,
        spread_ticks=twa_spread,
        l1_depth=float(latest_bid_sz + latest_ask_sz),
        ofi_1m=float(math.copysign(math.log1p(abs(ofi_1m)), ofi_1m)),
        add_rate=add_cnt / 60.0,
        cancel_rate=cancel_cnt / 60.0,
        trade_rate=trade_cnt / 60.0,
        bars_1m_df=bars_1m_df,
        calendar=calendar,
        slow_dim=bcfg.slow_stat_dim,
    )

    return BookSnapshotContract(
        tier="free_live_l1_vp",
        as_of_utc=t_utc,
        mid_price=float(mid_price),
        micro_price=float(micro_price),
        spread_ticks=float(spread_ticks),
        event_types=event_types,
        event_cont=event_cont,
        slow_stats=slow_stats,
        lob_seq=lob_seq,
        bid_walls=bid_walls,
        ask_walls=ask_walls,
    )
