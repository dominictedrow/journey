"""Point-in-time Polymarket macro bucket features (Phase 9d, doc 09 §6.2).

For each configured macro bucket (``elections``, ``fed_policy``, ``tariffs_trade``,
``fiscal_shutdown``) and UTC decision timestamp ``T``:

1. Select the active contract strictly satisfying ``created_at <= T < resolved_at`` (with at least
   one observable tick ``released_at <= T`` and ``ts <= T``), preferring the nearest upcoming
   ``end_date >= T`` (ties broken deterministically by ``(created_at, market_id)`` — never mutable
   scrape-time ``volume_usd``).
2. Compute daily probability change ``delta_p`` **strictly within the same contract** so contract
   rolls across expiries never inject artificial jumps into ``dp_1d``, ``dp_5d``, or ``dp_20d``.
3. Compute ``poly_<bucket>_log_vol`` strictly from point-in-time tick activity up to ``T``
   (``log1p(tick_count_asof)``), never from mutable scrape-time ``volume_usd``.
4. Never interpolate or fabricate missing ticks: when no active contract has ticks by ``T``,
   ``poly_<bucket>_available = 0.0`` and ``prob = NaN``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

BUCKET_FEATURE_SUFFIXES = ("prob", "dp_1d", "dp_5d", "dp_20d", "log_vol", "available")


def feature_names(buckets: Sequence[str]) -> list[str]:
    """Ordered list of Polymarket feature column names for ``buckets``."""
    return [f"poly_{b}_{s}" for b in buckets for s in BUCKET_FEATURE_SUFFIXES]


def _to_utc_ts(x: Any) -> pd.Timestamp:
    ts = pd.Timestamp(x)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _select_active_contract(
    bucket_markets: pd.DataFrame,
    ticks_by_token: dict[str, tuple[np.ndarray, np.ndarray]],
    asof_ns: int,
) -> tuple[str, float, int] | None:
    """Pick ``(yes_token_id, latest_prob, pit_tick_count)`` active at ``asof_ns``, or None."""
    if bucket_markets.empty:
        return None

    created_ok = bucket_markets["created_ns"].to_numpy() <= asof_ns
    resolved_ns = bucket_markets["resolved_ns"].to_numpy()
    # NaT sentinel is np.iinfo(np.int64).min; treat NaT as unresolved (still active).
    nat = np.iinfo(np.int64).min
    resolved_ok = (resolved_ns == nat) | (resolved_ns > asof_ns)
    cand = bucket_markets[created_ok & resolved_ok]
    if cand.empty:
        return None

    best_key: tuple[int, int, int, str] | None = None
    best_val: tuple[str, float, int] | None = None
    for row in cand.itertuples(index=False):
        tok = str(row.yes_token_id)
        series = ticks_by_token.get(tok)
        if series is None:
            continue
        ts_arr, prob_arr = series
        idx = int(np.searchsorted(ts_arr, asof_ns, side="right")) - 1
        if idx < 0:
            continue

        end_ns = int(row.end_ns)
        created_ns = int(row.created_ns)
        market_id = str(row.market_id)
        # Prefer nearest future end_date (group 0, ascending end_ns), else latest past end_date
        # (group 1, descending end_ns); break ties deterministically with immutable PIT metadata
        # (created_ns, market_id) — never mutable scrape-time volume_usd.
        if end_ns != nat and end_ns >= asof_ns:
            key = (0, end_ns, created_ns, market_id)
        else:
            key = (1, -end_ns if end_ns != nat else 0, created_ns, market_id)

        if best_key is None or key < best_key:
            best_key = key
            best_val = (tok, float(prob_arr[idx]), idx + 1)

    return best_val


def _latest_prob(
    ticks_by_token: dict[str, tuple[np.ndarray, np.ndarray]],
    token: str,
    asof_ns: int,
) -> float | None:
    series = ticks_by_token.get(token)
    if series is None:
        return None
    ts_arr, prob_arr = series
    idx = int(np.searchsorted(ts_arr, asof_ns, side="right")) - 1
    if idx < 0:
        return None
    return float(prob_arr[idx])


def build_bucket_features(
    markets: pd.DataFrame,
    ticks: pd.DataFrame,
    asofs: Sequence[datetime],
    buckets: Sequence[str],
) -> pd.DataFrame:
    """Compute PIT bucket features indexed by sorted UTC ``asofs``.

    ``markets`` requires columns: ``market_id, bucket, yes_token_id, created_at, end_date,
    resolved_at`` (``volume_usd`` is ignored to prevent scrape-time lookahead).
    ``ticks`` requires columns: ``yes_token_id, ts, prob, released_at``.
    """
    cols = feature_names(buckets)
    if not asofs:
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], tz="UTC", name="asof"))

    asof_idx = (
        pd.DatetimeIndex([_to_utc_ts(a) for a in asofs], name="asof")
        .as_unit("ns")
        .sort_values()
    )
    asof_ns_arr = asof_idx.asi8
    n_days = len(asof_idx)

    # Index ticks by token sorted by effective PIT timestamp max(released_at, ts) so neither
    # future released_at nor future ts can ever leak into asof.
    ticks_by_token: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if not ticks.empty:
        nat = np.iinfo(np.int64).min
        rel_arr = (
            pd.to_datetime(ticks["released_at"], utc=True)
            .dt.as_unit("ns")
            .astype("int64")
            .to_numpy()
        )
        if "ts" in ticks.columns:
            ts_arr = (
                pd.to_datetime(ticks["ts"], utc=True)
                .dt.as_unit("ns")
                .astype("int64")
                .to_numpy()
            )
            eff_ns = np.where(
                (rel_arr == nat) | (ts_arr == nat), nat, np.maximum(rel_arr, ts_arr)
            )
        else:
            eff_ns = rel_arr
        tdf = pd.DataFrame(
            {
                "yes_token_id": ticks["yes_token_id"].astype(str).to_numpy(),
                "eff_ns": eff_ns,
                "prob": ticks["prob"].to_numpy(dtype=np.float64),
            }
        )
        tdf = tdf[tdf["eff_ns"] != nat].sort_values(["yes_token_id", "eff_ns"], kind="stable")
        for tok, grp in tdf.groupby("yes_token_id", sort=False):
            ticks_by_token[str(tok)] = (
                grp["eff_ns"].to_numpy(dtype=np.int64),
                grp["prob"].to_numpy(dtype=np.float64),
            )

    # Pre-parse market timestamps once (normalized to ns).
    if not markets.empty:
        mdf = markets[["market_id", "bucket", "yes_token_id", "created_at", "end_date",
                       "resolved_at"]].copy()
        for col, dst in (
            ("created_at", "created_ns"),
            ("end_date", "end_ns"),
            ("resolved_at", "resolved_ns"),
        ):
            ts_col = pd.to_datetime(mdf[col], utc=True).dt.as_unit("ns")
            mdf[dst] = ts_col.astype("int64")
        # Markets with null created_at cannot be proven PIT-known -> exclude.
        nat = np.iinfo(np.int64).min
        mdf = mdf[mdf["created_ns"] != nat]
    else:
        mdf = pd.DataFrame(
            columns=[
                "market_id", "bucket", "yes_token_id",
                "created_ns", "end_ns", "resolved_ns",
            ]
        )

    data: dict[str, np.ndarray] = {}
    for bucket in buckets:
        bm = mdf[mdf["bucket"] == bucket]
        prob_arr = np.full(n_days, np.nan, dtype=np.float64)
        dp_1d = np.zeros(n_days, dtype=np.float64)
        log_vol = np.zeros(n_days, dtype=np.float64)
        avail = np.zeros(n_days, dtype=np.float64)

        for i, t_ns in enumerate(asof_ns_arr):
            picked = _select_active_contract(bm, ticks_by_token, int(t_ns))
            if picked is None:
                continue
            tok, p_now, pit_ticks = picked
            prob_arr[i] = p_now
            log_vol[i] = float(np.log1p(float(pit_ticks)))
            avail[i] = 1.0
            if i > 0:
                # Same-contract delta strictly within ``tok`` -> zero jump across contract rolls.
                p_prev = _latest_prob(ticks_by_token, tok, int(asof_ns_arr[i - 1]))
                if p_prev is not None:
                    dp_1d[i] = p_now - p_prev

        csum = np.cumsum(dp_1d)
        dp_5d = np.empty(n_days, dtype=np.float64)
        dp_20d = np.empty(n_days, dtype=np.float64)
        for i in range(n_days):
            dp_5d[i] = csum[i] - (csum[i - 5] if i >= 5 else 0.0)
            dp_20d[i] = csum[i] - (csum[i - 20] if i >= 20 else 0.0)

        data[f"poly_{bucket}_prob"] = prob_arr
        data[f"poly_{bucket}_dp_1d"] = dp_1d
        data[f"poly_{bucket}_dp_5d"] = dp_5d
        data[f"poly_{bucket}_dp_20d"] = dp_20d
        data[f"poly_{bucket}_log_vol"] = log_vol
        data[f"poly_{bucket}_available"] = avail

    return pd.DataFrame(data, index=asof_idx, columns=cols)


def compute_polymarket_features(
    conn: Any,
    asofs: Sequence[datetime],
    buckets: Sequence[str],
) -> pd.DataFrame:
    """Load PIT markets and ticks from Postgres up to ``max(asofs)`` and build bucket features."""
    if not asofs:
        return build_bucket_features(pd.DataFrame(), pd.DataFrame(), asofs, buckets)

    utc_asofs = [_to_utc_ts(a) for a in asofs]
    min_asof = min(utc_asofs).to_pydatetime()
    max_asof = max(utc_asofs).to_pydatetime()
    m_rows = conn.execute(
        "SELECT market_id, bucket, yes_token_id, created_at, end_date, resolved_at "
        "FROM polymarket_markets "
        "WHERE bucket = ANY(%s) AND (resolved_at IS NULL OR resolved_at > %s)",
        (list(buckets), min_asof),
    ).fetchall()
    markets = pd.DataFrame(
        m_rows,
        columns=[
            "market_id", "bucket", "yes_token_id", "created_at",
            "end_date", "resolved_at",
        ],
    )
    if markets.empty:
        return build_bucket_features(markets, pd.DataFrame(), asofs, buckets)

    tokens = markets["yes_token_id"].unique().tolist()
    t_rows = conn.execute(
        "SELECT yes_token_id, ts, prob, released_at FROM raw_polymarket_ticks "
        "WHERE yes_token_id = ANY(%s) AND released_at <= %s AND ts <= %s "
        "ORDER BY yes_token_id, released_at",
        (tokens, max_asof, max_asof),
    ).fetchall()
    ticks = pd.DataFrame(t_rows, columns=["yes_token_id", "ts", "prob", "released_at"])
    return build_bucket_features(markets, ticks, asofs, buckets)
