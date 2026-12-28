"""Order-book fill-survival label builders conforming to LABELS_SCHEMA (Model O2).

Offset sign convention matches ``configs/models/o2.yaml`` verbatim:
  - Buy  limit price: ``mid * (1 - offset_bps * 1e-4)`` (negative offset = aggressive)
  - Sell limit price: ``mid * (1 + offset_bps * 1e-4)`` (negative offset = aggressive)

Fill detection against real future market events strictly inside ``(run_time, run_time + max_horizon]``:
  - Buy fills if any subsequent trade price ``<= limit_price`` OR any subsequent L0 ask ``<= limit_price``.
  - Sell fills if any subsequent trade price ``>= limit_price`` OR any subsequent L0 bid ``>= limit_price``.
  (With optional ``strict_through=True`` requiring strict inequality ``<`` / ``>``.)

Label naming matches ``src/models/o2/train.py`` verbatim:
  - ``order_fill_m{m}_filled``: ``1.0`` if filled inside ``max_horizon``, else ``0.0`` (right-censored).
  - ``order_fill_m{m}_bucket``: 0-based first bucket index in ``[0, len(time_bucket_edges_sec) - 1]``
    where ``dt_sec <= edges[b]``; unfilled orders are right-censored at the final bucket index
    ``len(edges) - 1``.
  - ``label_end_time``: exact timestamp of first filling trade/quote if filled, or
    ``run_time + max_horizon`` if unfilled (always strictly ``> run_time``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml

from contracts.schemas import coerce_utc_timestamps
from contracts.validators import validate_order_book
from src.labels.price_labels import _empty_labels_df, _finalize_labels
from src.paths import CONFIGS_DIR

OrderSide = Literal["buy", "sell"]


def load_o2_survival_config(path: Path | str | None = None) -> tuple[list[float], list[float]]:
    cfg_path = Path(path) if path is not None else (CONFIGS_DIR / "models" / "o2.yaml")
    cfg: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    surv = cfg["survival"]
    offsets = [float(x) for x in surv["offset_grid_bps"]]
    edges = [float(x) for x in surv["time_bucket_edges_sec"]]
    if len(offsets) < 1:
        raise ValueError("offset_grid_bps must be non-empty.")
    if len(edges) < 1 or any(edges[i] <= 0.0 for i in range(len(edges))) or any(
        edges[i] >= edges[i + 1] for i in range(len(edges) - 1)
    ):
        raise ValueError(f"time_bucket_edges_sec must be strictly ascending and > 0, got {edges}.")
    return offsets, edges


def compute_limit_price(mid: float, offset_bps: float, side: OrderSide) -> float:
    """Compute candidate passive/aggressive limit price matching configs/models/o2.yaml."""
    if mid <= 0.0 or not np.isfinite(mid):
        raise ValueError(f"mid must be finite and > 0, got {mid}.")
    if side == "buy":
        return float(mid * (1.0 - offset_bps * 1e-4))
    if side == "sell":
        return float(mid * (1.0 + offset_bps * 1e-4))
    raise ValueError(f"Invalid side '{side}'; expected 'buy' or 'sell'.")


def assign_time_bucket(dt_sec: float, bucket_edges_sec: list[float] | tuple[float, ...]) -> int:
    """Map elapsed fill time ``0 < dt_sec <= edges[-1]`` to 0-based bucket index."""
    for b, edge in enumerate(bucket_edges_sec):
        if dt_sec <= edge:
            return b
    return len(bucket_edges_sec) - 1


def _extract_l0_snapshots(order_book_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse ORDER_BOOK_SCHEMA rows into per-(asset_id, time) valid L0 bid/ask/mid snapshots."""
    validate_order_book(order_book_df)
    l0 = order_book_df.loc[order_book_df["level"] == 0].copy()
    if l0.empty:
        return pd.DataFrame(columns=["asset_id", "time", "bid", "ask", "mid"])
    l0 = coerce_utc_timestamps(l0, ("time",))
    l0["side"] = l0["side"].astype(str).str.lower()
    l0 = l0.sort_values(["asset_id", "time", "side", "source", "price"]).drop_duplicates(
        subset=["asset_id", "time", "side"], keep="last"
    )
    piv = l0.pivot(index=["asset_id", "time"], columns="side", values="price").reset_index()
    if "bid" not in piv.columns or "ask" not in piv.columns:
        return pd.DataFrame(columns=["asset_id", "time", "bid", "ask", "mid"])
    piv = piv.loc[
        np.isfinite(piv["bid"])
        & np.isfinite(piv["ask"])
        & (piv["bid"] > 0.0)
        & (piv["ask"] > 0.0)
        & (piv["ask"] >= piv["bid"])
    ].copy()
    if piv.empty:
        return pd.DataFrame(columns=["asset_id", "time", "bid", "ask", "mid"])
    piv["mid"] = 0.5 * (piv["bid"] + piv["ask"])
    return piv[["asset_id", "time", "bid", "ask", "mid"]].sort_values(["asset_id", "time"]).reset_index(drop=True)


def _extract_trade_prices(trades_df: pd.DataFrame | None, *, price_field: str = "trade_price") -> pd.DataFrame:
    """Extract sorted finite positive trade prices indexed by ``event_time`` (actual print time)."""
    if trades_df is None or trades_df.empty:
        return pd.DataFrame(columns=["asset_id", "time", "price"])
    sub = trades_df.loc[trades_df["field"] == price_field].copy()
    if sub.empty:
        return pd.DataFrame(columns=["asset_id", "time", "price"])
    sub = coerce_utc_timestamps(sub, ("event_time",))
    sub["price"] = pd.to_numeric(sub["value"], errors="coerce")
    sub = sub.loc[np.isfinite(sub["price"]) & (sub["price"] > 0.0)]
    if sub.empty:
        return pd.DataFrame(columns=["asset_id", "time", "price"])
    out = pd.DataFrame(
        {
            "asset_id": sub["asset_id"].astype(str),
            "time": sub["event_time"],
            "price": sub["price"].astype(np.float64),
        }
    )
    return out.sort_values(["asset_id", "time"]).reset_index(drop=True)


def build_fill_labels(
    order_book_df: pd.DataFrame,
    trades_df: pd.DataFrame | None = None,
    *,
    side: OrderSide = "buy",
    offset_grid_bps: list[float] | tuple[float, ...] | None = None,
    time_bucket_edges_sec: list[float] | tuple[float, ...] | None = None,
    label_prefix: str = "order_fill",
    price_field: str = "trade_price",
    require_full_horizon: bool = True,
    strict_through: bool = False,
    use_future_quotes: bool = True,
    o2_config_path: Path | str | None = None,
) -> pd.DataFrame:
    """Build discrete-time fill-survival labels conforming to ``LABELS_SCHEMA``.

    For each valid L0 snapshot at ``run_time`` and each offset index ``m`` in
    ``offset_grid_bps``, emits:
      - ``{label_prefix}_m{m}_filled`` (``1.0`` or ``0.0``)
      - ``{label_prefix}_m{m}_bucket`` (0-based bucket index; ``n_buckets - 1`` if unfilled)
    """
    if order_book_df is None or order_book_df.empty:
        return _empty_labels_df()
    if side not in ("buy", "sell"):
        raise ValueError(f"Invalid side '{side}'; expected 'buy' or 'sell'.")

    default_offsets, default_edges = load_o2_survival_config(o2_config_path)
    offsets = [float(x) for x in (offset_grid_bps if offset_grid_bps is not None else default_offsets)]
    edges = [float(x) for x in (time_bucket_edges_sec if time_bucket_edges_sec is not None else default_edges)]
    n_buckets = len(edges)
    max_horizon_sec = float(edges[-1])
    max_horizon_ns = int(round(max_horizon_sec * 1e9))

    snaps = _extract_l0_snapshots(order_book_df)
    if snaps.empty:
        return _empty_labels_df()
    trades = _extract_trade_prices(trades_df, price_field=price_field)

    rows: list[dict[str, Any]] = []
    for asset_id, g_snap in snaps.groupby("asset_id", sort=True):
        g_snap = g_snap.sort_values("time").reset_index(drop=True)
        snap_ns = g_snap["time"].astype("int64").to_numpy()
        snap_mid = g_snap["mid"].to_numpy(dtype=np.float64)
        snap_quote_px = (
            g_snap["ask"].to_numpy(dtype=np.float64) if side == "buy" else g_snap["bid"].to_numpy(dtype=np.float64)
        )

        g_tr = trades.loc[trades["asset_id"] == asset_id].sort_values("time")
        tr_ns = g_tr["time"].astype("int64").to_numpy() if not g_tr.empty else np.empty(0, dtype=np.int64)
        tr_px = g_tr["price"].to_numpy(dtype=np.float64) if not g_tr.empty else np.empty(0, dtype=np.float64)

        # Build unified chronologically sorted stream of candidate filling prices strictly for this asset
        ev_ns_parts = []
        ev_px_parts = []
        if use_future_quotes:
            ev_ns_parts.append(snap_ns)
            ev_px_parts.append(snap_quote_px)
        if len(tr_ns) > 0:
            ev_ns_parts.append(tr_ns)
            ev_px_parts.append(tr_px)
        if not ev_ns_parts:
            continue

        ev_ns = np.concatenate(ev_ns_parts)
        ev_px = np.concatenate(ev_px_parts)
        order = np.argsort(ev_ns, kind="mergesort")
        ev_ns = ev_ns[order]
        ev_px = ev_px[order]
        max_obs_ns = int(ev_ns[-1])

        for i in range(len(snap_ns)):
            rns = int(snap_ns[i])
            horizon_end_ns = rns + max_horizon_ns
            if require_full_horizon and max_obs_ns < horizon_end_ns:
                continue

            lo_idx = int(np.searchsorted(ev_ns, rns, side="right"))
            hi_idx = int(np.searchsorted(ev_ns, horizon_end_ns, side="right"))
            fut_ns = ev_ns[lo_idx:hi_idx]
            fut_px = ev_px[lo_idx:hi_idx]
            if not require_full_horizon and len(fut_ns) == 0:
                continue

            rt = pd.Timestamp(rns, unit="ns", tz="UTC")
            horizon_end_ts = pd.Timestamp(horizon_end_ns, unit="ns", tz="UTC")
            mid = float(snap_mid[i])

            for m, off_bps in enumerate(offsets):
                limit_px = compute_limit_price(mid, off_bps, side)
                if len(fut_px) > 0:
                    if side == "buy":
                        hits = fut_px < limit_px if strict_through else fut_px <= limit_px
                    else:
                        hits = fut_px > limit_px if strict_through else fut_px >= limit_px
                    hit_indices = np.flatnonzero(hits)
                else:
                    hit_indices = np.empty(0, dtype=np.int64)

                if len(hit_indices) > 0:
                    first_k = int(hit_indices[0])
                    fill_ns = int(fut_ns[first_k])
                    dt_sec = (fill_ns - rns) / 1e9
                    filled_val = 1.0
                    bucket_val = float(assign_time_bucket(dt_sec, edges))
                    end_ts = pd.Timestamp(fill_ns, unit="ns", tz="UTC")
                else:
                    filled_val = 0.0
                    bucket_val = float(n_buckets - 1)
                    end_ts = horizon_end_ts

                if end_ts <= rt:
                    continue

                rows.append(
                    {
                        "asset_id": str(asset_id),
                        "run_time": rt,
                        "label_name": f"{label_prefix}_m{m}_filled",
                        "value": filled_val,
                        "label_end_time": end_ts,
                    }
                )
                rows.append(
                    {
                        "asset_id": str(asset_id),
                        "run_time": rt,
                        "label_name": f"{label_prefix}_m{m}_bucket",
                        "value": bucket_val,
                        "label_end_time": end_ts,
                    }
                )

    return _finalize_labels(rows)


__all__ = [
    "assign_time_bucket",
    "build_fill_labels",
    "compute_limit_price",
    "load_o2_survival_config",
]
