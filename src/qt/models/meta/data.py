"""Phase 10a Meta Learner dataset builder, OOF stacking guard, and batch collator (D-084, D-087).

Constructs per-day variable-length asset token sets combining:
- Weekly screened equities (``universe_weekly``) + ETFs + active crypto pool (~130 tokens/day).
- Per-asset raw + LLM-adjusted delta features, ``news_shock`` / ``news_catalyst`` /
  ``news_available``, and 5-day per-asset ``article_digest`` summary (mean sentiment, event counts).
- Broadcast day-level context: all 5 vote slots' (``mlp``, ``cnn1``, ``cnn2``, ``transformer``,
  ``polymarket``) ``equity`` & ``crypto`` votes + availability flags, market vector features, and
  filtered HMM regime probabilities + macro quadrant one-hot.
- Per-asset current portfolio weight ``w_i`` (``0.0`` in historical OOF training; reconciled weight
  at live inference) and asset-class id (``equity=0``, ``etf=1``, ``crypto=2``, ``other/pad=3``).

Hard stacking rule (doc 10 §3.4):
- Training MUST consume ONLY ``model_votes`` rows with ``kind = 'oof'`` and dates strictly before
  ``validation.holdout.start``. Any ``kind != 'oof'`` or holdout-period row raises ``OOFLeakError``.
"""

from __future__ import annotations

import bisect
import logging
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg
import torch

from qt.common.calendar import ET
from qt.common.config import HoldoutCfg, MetaModelCfg, Settings
from qt.features.regime.quadrant import QUADRANTS
from qt.labels.build import LABEL_NAME
from qt.models.slots import MARKETS, VOTE_SLOTS
from qt.models.votes.data import VotePanel
from qt.validation.holdout import check_training, in_holdout

ASSET_CLASS_TO_ID: dict[str, int] = {
    "equity": 0,
    "etf": 1,
    "crypto": 2,
    "other": 3,
}
PAD_CLASS_ID: int = 3
N_ASSET_CLASSES: int = 4
REGIME_QUADRANTS: tuple[str, ...] = QUADRANTS
DIGEST_LOOKBACK_DAYS: int = 5
VOTE_FEATURES_PER_MARKET: int = 5  # (p_up, p_flat, p_down, vote, available)
NEUTRAL_VOTE: tuple[float, float, float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.5, 0.0)

log = logging.getLogger(__name__)

# Wave 4: Curated per-asset features retained in ``--compact`` mode so assets on day ``t``
# have distinct cross-sectional vectors alongside day-level votes and regime context.
COMPACT_ASSET_FEATURES: frozenset[str] = frozenset(
    {
        # Returns & momentum
        "ret_1d",
        "ret_5d",
        "ret_21d",
        "ret_63d",
        "ret_126d",
        "mom_12_1",
        "comp_momentum",
        # Volatility & drawdown
        "rvol_21d",
        "rvol_63d",
        "atr_14_pct",
        "gk_vol_21d",
        "downside_dev_63d",
        "max_dd_63d",
        "comp_low_vol",
        # Volume & liquidity
        "vol_z_21d",
        "amihud_21d",
        # Trend & mean reversion
        "rsi_14",
        "bb_pctb_20",
        "macd_hist_p",
        "p_sma50",
        "p_sma200",
        "mr_z_63d",
        # Market link
        "beta_63d",
        "corr_spy_63d",
        # Earnings & factor composites
        "earn_days_next",
        "earn_surprise_last",
        "comp_value",
        "comp_quality",
        "comp_growth",
    }
)
COMPACT_ASSET_FAMILIES: frozenset[str] = frozenset(
    {
        "price_returns",
        "price_vol",
        "price_liquidity",
        "price_trend",
        "composite",
        "earnings",
    }
)


class OOFLeakError(ValueError):
    """Raised when non-OOF (e.g. ``live``) or holdout-period vote rows enter meta training."""


# ---------------------------------------------------------------- record types
@dataclass(frozen=True)
class AssetInfo:
    asset_id: int
    ticker: str
    asset_class: str


@dataclass(frozen=True)
class VoteRow:
    """One row from ``model_votes`` mapped to its canonical vote slot."""

    kind: str  # 'oof' | 'live'
    asof: datetime
    slot: str
    market: str  # 'equity' | 'crypto'
    p_up: float
    p_flat: float
    p_down: float
    vote: float


@dataclass(frozen=True)
class RegimeRow:
    """One PIT row from ``regime``."""

    asof: datetime
    hmm_calm: float
    hmm_normal: float
    hmm_stress: float
    quadrant: str | None


@dataclass(frozen=True)
class DigestEvent:
    """One PIT ``article_digest`` row joined with ``articles.released_at``."""

    released_at: datetime
    asset_ids: tuple[int, ...]
    sentiment: float
    event_type: str


@dataclass(frozen=True)
class AssetLabelRow:
    """One PIT triple-barrier label row for ``(decision_at, asset_id)``."""

    decision_at: datetime
    known_at: datetime
    asset_id: int
    label: int  # -1 | 0 | +1
    meta_target: float


@dataclass(frozen=True)
class MetaDaySample:
    """Variable-length asset token set for a single decision timestamp ``asof``."""

    asof: datetime
    decision_date: np.datetime64  # datetime64[D]
    known_date: np.datetime64  # datetime64[D] (max known_date of labeled tokens, or decision_date)
    asset_ids: np.ndarray  # (N_t,) int64
    asset_class: np.ndarray  # (N_t,) int64 in [0, 3]
    features: np.ndarray  # (N_t, F) float32
    meta_target: np.ndarray  # (N_t,) float32 (NaN when unlabeled)
    label: np.ndarray  # (N_t,) int8 (-1, 0, +1; 0 when unlabeled)
    labeled_mask: np.ndarray  # (N_t,) bool


# ---------------------------------------------------------------- date helpers
def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _asof_et_date(dt: datetime) -> date:
    return _to_utc(dt).astimezone(ET).date()


def _asof_day64(dt: datetime) -> np.datetime64:
    return np.datetime64(_asof_et_date(dt), "D")


def _validate_drop_slots(drop_vote_slots: Collection[str] | None) -> frozenset[str]:
    if not drop_vote_slots:
        return frozenset()
    unknown = set(drop_vote_slots) - set(VOTE_SLOTS)
    if unknown:
        raise ValueError(
            f"unknown vote slots in drop_vote_slots: {sorted(unknown)}; "
            f"expected subset of {VOTE_SLOTS}"
        )
    return frozenset(drop_vote_slots)


# ---------------------------------------------------------------- strict OOF guard
def validate_oof_vote_rows(rows: Sequence[VoteRow], holdout: HoldoutCfg) -> None:
    """Validate that EVERY training vote row is ``kind == 'oof'`` and strictly ``< holdout.start``.

    Raises ``OOFLeakError`` (subclass of ``ValueError``) on any violation.
    """
    for r in rows:
        if r.kind != "oof":
            raise OOFLeakError(
                f"in-sample/non-OOF vote row (kind={r.kind!r}, slot={r.slot!r}, "
                f"asof={r.asof.isoformat()}) is forbidden in meta training"
            )
        d = _asof_day64(r.asof)
        if bool(in_holdout(np.array([d], dtype="datetime64[D]"), holdout).any()):
            raise OOFLeakError(
                f"holdout vote row (slot={r.slot!r}, asof={r.asof.isoformat()} >= "
                f"holdout.start={holdout.start}) is forbidden in meta training"
            )


def load_oof_votes(
    conn: psycopg.Connection,
    holdout: HoldoutCfg,
    *,
    slot_models: Mapping[str, tuple[str, int]] | None = None,
) -> list[VoteRow]:
    """Load ONLY ``kind = 'oof'`` votes strictly before ``holdout.start``.

    If ``slot_models`` is omitted, selects the newest ``(model, version)`` per vote slot that has
    ``kind = 'oof'`` rows in ``model_votes``.
    """
    holdout_cutoff = pd.Timestamp(holdout.start, tz=ET).to_pydatetime()
    chosen: dict[str, tuple[str, int]] = {}
    if slot_models is not None:
        chosen = {str(s): (str(m), int(v)) for s, (m, v) in slot_models.items()}
    else:
        latest_rows = conn.execute(
            "SELECT DISTINCT ON (r.slot) r.slot, v.model, v.version "
            "FROM model_votes v "
            "JOIN model_registry r ON r.name = v.model AND r.version = v.version "
            "WHERE v.kind = 'oof' AND r.slot = ANY(%s) "
            "ORDER BY r.slot, v.version DESC, v.created_at DESC",
            (list(VOTE_SLOTS),),
        ).fetchall()
        for slot, model, version in latest_rows:
            chosen[str(slot)] = (str(model), int(version))

    if not chosen:
        return []

    out: list[VoteRow] = []
    for slot, (model, version) in sorted(chosen.items()):
        q_rows = conn.execute(
            "SELECT kind, asof, market, p_up, p_flat, p_down, vote "
            "FROM model_votes "
            "WHERE kind = 'oof' AND model = %s AND version = %s AND asof < %s "
            "ORDER BY asof, market",
            (model, version, holdout_cutoff),
        ).fetchall()
        for kind, asof, market, p_up, p_flat, p_down, vote in q_rows:
            out.append(
                VoteRow(
                    kind=str(kind),
                    asof=_to_utc(asof),
                    slot=slot,
                    market=str(market),
                    p_up=float(p_up),
                    p_flat=float(p_flat),
                    p_down=float(p_down),
                    vote=float(vote),
                )
            )

    validate_oof_vote_rows(out, holdout)
    return out


def load_live_votes(
    conn: psycopg.Connection,
    run_id: str,
    asof: datetime,
) -> list[VoteRow]:
    """Load ``kind = 'live'`` votes for ``run_id`` (fallback: latest live rows at ``asof``)."""
    rows = conn.execute(
        "SELECT v.kind, v.asof, r.slot, v.market, v.p_up, v.p_flat, v.p_down, v.vote "
        "FROM model_votes v "
        "JOIN model_registry r ON r.name = v.model AND r.version = v.version "
        "WHERE v.kind = 'live' AND v.run_id = %s AND r.slot = ANY(%s) "
        "ORDER BY r.slot, v.market",
        (run_id, list(VOTE_SLOTS)),
    ).fetchall()
    if not rows:
        rows = conn.execute(
            "SELECT DISTINCT ON (r.slot, v.market) "
            "v.kind, v.asof, r.slot, v.market, v.p_up, v.p_flat, v.p_down, v.vote "
            "FROM model_votes v "
            "JOIN model_registry r ON r.name = v.model AND r.version = v.version "
            "WHERE v.kind = 'live' AND v.asof <= %s AND r.slot = ANY(%s) "
            "ORDER BY r.slot, v.market, v.asof DESC, v.created_at DESC",
            (_to_utc(asof), list(VOTE_SLOTS)),
        ).fetchall()
    return [
        VoteRow(
            kind=str(kind),
            asof=_to_utc(row_asof),
            slot=str(slot),
            market=str(market),
            p_up=float(p_up),
            p_flat=float(p_flat),
            p_down=float(p_down),
            vote=float(vote),
        )
        for kind, row_asof, slot, market, p_up, p_flat, p_down, vote in rows
    ]


# ---------------------------------------------------------------- DB auxiliary loaders
def load_assets_info(conn: psycopg.Connection, asset_ids: Sequence[int]) -> dict[int, AssetInfo]:
    """Load ``(asset_id, ticker, asset_class)`` for ``asset_ids``."""
    ids = [int(a) for a in asset_ids]
    if not ids:
        return {}
    rows = conn.execute(
        "SELECT asset_id, ticker, asset_class FROM assets WHERE asset_id = ANY(%s)",
        (ids,),
    ).fetchall()
    return {
        int(aid): AssetInfo(asset_id=int(aid), ticker=str(tkr), asset_class=str(cls))
        for aid, tkr, cls in rows
    }


def load_universe_weekly(
    conn: psycopg.Connection,
    *,
    max_week: date | None = None,
) -> dict[date, set[int]]:
    """Load PIT ``universe_weekly`` screened ``asset_id`` sets keyed by ``week`` date."""
    if max_week is not None:
        rows = conn.execute(
            "SELECT week, asset_id FROM universe_weekly "
            "WHERE tier_eligible = true AND week <= %s ORDER BY week, asset_id",
            (max_week,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT week, asset_id FROM universe_weekly "
            "WHERE tier_eligible = true ORDER BY week, asset_id"
        ).fetchall()
    out: dict[date, set[int]] = {}
    for wk, aid in rows:
        out.setdefault(wk, set()).add(int(aid))
    return out


def load_regime_rows(
    conn: psycopg.Connection,
    *,
    max_asof: datetime | None = None,
) -> list[RegimeRow]:
    """Load latest-version ``regime`` rows strictly ``<= max_asof`` (when provided)."""
    if max_asof is not None:
        rows = conn.execute(
            "SELECT DISTINCT ON (asof) asof, hmm_calm, hmm_normal, hmm_stress, quadrant "
            "FROM regime WHERE asof <= %s "
            "ORDER BY asof, regime_version DESC",
            (_to_utc(max_asof),),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT DISTINCT ON (asof) asof, hmm_calm, hmm_normal, hmm_stress, quadrant "
            "FROM regime ORDER BY asof, regime_version DESC"
        ).fetchall()
    return [
        RegimeRow(
            asof=_to_utc(asof),
            hmm_calm=float(calm) if calm is not None else float("nan"),
            hmm_normal=float(norm) if norm is not None else float("nan"),
            hmm_stress=float(stress) if stress is not None else float("nan"),
            quadrant=None if quad is None else str(quad),
        )
        for asof, calm, norm, stress, quad in rows
    ]


def load_digest_events(
    conn: psycopg.Connection,
    assets: Mapping[int, AssetInfo],
    *,
    min_asof: datetime | None = None,
    max_asof: datetime | None = None,
) -> list[DigestEvent]:
    """Load PIT ``article_digest`` rows mapped to ``asset_id``s via ticker."""
    ticker_to_aid: dict[str, int] = {}
    for info in assets.values():
        ticker_to_aid[info.ticker] = info.asset_id
        if info.ticker.endswith("/USD"):
            ticker_to_aid.setdefault(info.ticker.removesuffix("/USD"), info.asset_id)

    clauses: list[str] = []
    params: list[Any] = []
    if min_asof is not None:
        clauses.append("a.released_at >= %s")
        params.append(_to_utc(min_asof))
    if max_asof is not None:
        clauses.append("a.released_at <= %s")
        params.append(_to_utc(max_asof))
    where_sql = f"WHERE {' AND '.join(clauses)} " if clauses else ""
    rows = conn.execute(
        "SELECT released_at, tickers, sentiment, event_type FROM ("
        "SELECT DISTINCT ON (d.article_id) "
        "a.released_at, d.article_id, d.tickers, d.sentiment, d.event_type "
        "FROM article_digest d JOIN articles a USING (article_id) "
        f"{where_sql}ORDER BY d.article_id, d.version DESC, d.scored_at DESC"
        ") sub ORDER BY released_at, article_id",
        tuple(params) if params else None,
    ).fetchall()

    out: list[DigestEvent] = []
    for released_at, tickers, sentiment, event_type in rows:
        aids = tuple(
            sorted({ticker_to_aid[str(t)] for t in (tickers or ()) if str(t) in ticker_to_aid})
        )
        if not aids:
            continue
        out.append(
            DigestEvent(
                released_at=_to_utc(released_at),
                asset_ids=aids,
                sentiment=float(sentiment),
                event_type=str(event_type),
            )
        )
    return out


def load_asset_labels(
    conn: psycopg.Connection,
    settings: Settings,
    *,
    holdout: HoldoutCfg,
) -> list[AssetLabelRow]:
    """Load pre-holdout triple-barrier asset labels (``decision_at < holdout.start`` and
    ``known_at < holdout.start``)."""
    holdout_cutoff = pd.Timestamp(holdout.start, tz=ET).to_pydatetime()
    rows = conn.execute(
        "SELECT decision_at, known_at, asset_id, label, meta_target "
        "FROM labels "
        "WHERE label_name = %s AND version = %s "
        "AND decision_at < %s AND known_at < %s "
        "ORDER BY decision_at, asset_id",
        (LABEL_NAME, settings.config.labels.version, holdout_cutoff, holdout_cutoff),
    ).fetchall()
    return [
        AssetLabelRow(
            decision_at=_to_utc(dec),
            known_at=_to_utc(known),
            asset_id=int(aid),
            label=int(lbl),
            meta_target=float(mt),
        )
        for dec, known, aid, lbl, mt in rows
    ]


def load_reconciled_portfolio_weights(
    conn: psycopg.Connection,
    asof: datetime,
) -> dict[int, float]:
    """Estimate current portfolio weights ``w_i`` from ``positions`` and ``portfolio_daily``."""
    nav_row = conn.execute(
        "SELECT nav FROM portfolio_daily WHERE date <= %s ORDER BY date DESC LIMIT 1",
        (_asof_et_date(asof),),
    ).fetchone()
    if nav_row is None or nav_row[0] is None or float(nav_row[0]) <= 0.0:
        return {}
    nav = float(nav_row[0])
    pos_rows = conn.execute(
        "SELECT asset_id, qty, COALESCE(peak_price, avg_cost) FROM positions WHERE qty <> 0"
    ).fetchall()
    weights: dict[int, float] = {}
    for aid, qty, px in pos_rows:
        if px is None:
            continue
        weights[int(aid)] = float(qty) * float(px) / nav
    return weights


# ---------------------------------------------------------------- feature assembly
def select_day_assets(
    panel_asset_ids: np.ndarray,
    assets: Mapping[int, AssetInfo],
    universe_weekly: Mapping[date, set[int]],
    day_date: date,
    cfg: MetaModelCfg,
    *,
    sorted_weeks: Sequence[date] | None = None,
) -> list[int]:
    """Select the day's asset token universe respecting screening & crypto bypass flags."""
    weeks = list(sorted_weeks) if sorted_weeks is not None else sorted(universe_weekly)
    wk_idx = bisect.bisect_right(weeks, day_date) - 1
    screened_set: set[int] | None = universe_weekly[weeks[wk_idx]] if wk_idx >= 0 else None

    selected: list[int] = []
    for raw_aid in panel_asset_ids:
        aid = int(raw_aid)
        info = assets.get(aid)
        cls = info.asset_class if info is not None else "other"
        if cls == "equity":
            if cfg.screened_only_equities and screened_set is not None:
                if aid not in screened_set:
                    continue
            selected.append(aid)
        elif cls == "etf":
            selected.append(aid)
        elif cls == "crypto":
            if not cfg.crypto_bypass_screen and screened_set is not None:
                if aid not in screened_set:
                    continue
            selected.append(aid)
        else:
            # Non-tradable indices/futures/fx are excluded from asset tokens.
            continue
    return selected


def select_compact_asset_feature_indices(
    panel: VotePanel,
    *,
    include_xs: bool = False,
) -> list[int]:
    """Select curated per-asset feature column indices for ``--compact`` mode.

    Matches canonical return/volatility/liquidity/momentum/trend/earnings feature names
    (or their corresponding raw feature families, excluding derived ``_tsz252`` / ``_xs``
    / ``_xs_sec`` copies). When ``include_xs=True``, also retains ``<base>_xs`` and
    ``<base>_xs_sec`` cross-sectional rank features whose ``<base>`` belongs to
    ``COMPACT_ASSET_FEATURES`` or ``COMPACT_ASSET_FAMILIES``. Returns an empty list if
    the panel has no matching curated features.
    """
    fams = panel.feature_families or {}
    indices: list[int] = []
    for idx, name in enumerate(panel.asset_features):
        if name in COMPACT_ASSET_FEATURES:
            indices.append(idx)
            continue
        is_xs_sec = name.endswith("_xs_sec")
        is_xs = (not is_xs_sec) and name.endswith("_xs")
        if is_xs_sec or is_xs:
            if not include_xs:
                continue
            base = name[: -len("_xs_sec")] if is_xs_sec else name[: -len("_xs")]
            if base in COMPACT_ASSET_FEATURES or fams.get(base) in COMPACT_ASSET_FAMILIES:
                indices.append(idx)
            continue
        fam = fams.get(name)
        if fam in COMPACT_ASSET_FAMILIES and not name.endswith("_tsz252"):
            indices.append(idx)
    return indices


def compact_asset_feature_names(
    panel: VotePanel,
    *,
    include_xs: bool = False,
    include_adj_delta: bool = False,
) -> list[str]:
    """Return ordered per-asset feature names retained in ``--compact`` mode."""
    idx = select_compact_asset_feature_indices(panel, include_xs=include_xs)
    names = [panel.asset_features[i] for i in idx]
    if include_adj_delta:
        names.extend(f"{name}__adj_delta" for name in list(names))
    return names


def _is_non_neutral_vote(row: VoteRow) -> bool:
    """Return True if ``row`` carries a real (non-placeholder) vote distribution."""
    vals = (row.p_up, row.p_flat, row.p_down, row.vote)
    if not all(math.isfinite(v) for v in vals):
        return False
    return not (
        math.isclose(row.p_up, NEUTRAL_VOTE[0], abs_tol=1e-6)
        and math.isclose(row.p_flat, NEUTRAL_VOTE[1], abs_tol=1e-6)
        and math.isclose(row.p_down, NEUTRAL_VOTE[2], abs_tol=1e-6)
        and math.isclose(row.vote, NEUTRAL_VOTE[3], abs_tol=1e-6)
    )


def earliest_non_neutral_oof_date(
    oof_votes: Sequence[VoteRow],
    *,
    drop_vote_slots: Collection[str] | None = None,
) -> date | None:
    """Return the earliest ET date with at least one real (non-neutral) OOF vote, or ``None``."""
    dropped = _validate_drop_slots(drop_vote_slots)
    earliest: date | None = None
    for r in oof_votes:
        if r.slot in dropped:
            continue
        if not _is_non_neutral_vote(r):
            continue
        d = _asof_et_date(r.asof)
        if earliest is None or d < earliest:
            earliest = d
    return earliest


def meta_feature_dim(
    panel: VotePanel,
    cfg: MetaModelCfg,
    n_events: int,
    *,
    compact_inputs: bool = False,
    compact_asset_features: bool = True,
    compact_include_xs: bool | None = None,
    compact_include_adj_delta: bool | None = None,
) -> int:
    """Compute exact per-asset token feature dimension ``F``."""
    vote_dim = len(VOTE_SLOTS) * len(MARKETS) * VOTE_FEATURES_PER_MARKET
    regime_dim = (3 + len(REGIME_QUADRANTS)) if cfg.include_regime else 0
    if compact_inputs:
        use_xs = (
            bool(getattr(cfg, "compact_include_xs", False))
            if compact_include_xs is None
            else bool(compact_include_xs)
        )
        use_adj_delta = (
            bool(getattr(cfg, "compact_include_adj_delta", False))
            if compact_include_adj_delta is None
            else bool(compact_include_adj_delta)
        )
        compact_idx = (
            select_compact_asset_feature_indices(panel, include_xs=use_xs)
            if compact_asset_features
            else []
        )
        if compact_idx:
            asset_dim = len(compact_idx) * (2 if use_adj_delta else 1)
            news_dim = int(panel.news_meta.shape[2]) + 1 + int(n_events)
            return asset_dim + news_dim + vote_dim + regime_dim
        return vote_dim + regime_dim
    asset_num_dim = 2 * panel.n_asset_features  # raw + delta
    news_dim = int(panel.news_meta.shape[2]) + 1 + int(n_events)
    market_dim = 2 * panel.n_market_features  # raw + delta
    weight_dim = 1 if cfg.include_portfolio_weight else 0
    return asset_num_dim + news_dim + market_dim + vote_dim + regime_dim + weight_dim


def _build_vote_vector(
    votes_for_day: Mapping[tuple[str, str], VoteRow],
    dropped: frozenset[str],
) -> np.ndarray:
    """Build flat ``(len(VOTE_SLOTS) * len(MARKETS) * 5,)`` broadcast vote vector."""
    vec = np.empty(len(VOTE_SLOTS) * len(MARKETS) * VOTE_FEATURES_PER_MARKET, dtype=np.float32)
    off = 0
    for slot in VOTE_SLOTS:
        for market in MARKETS:
            row = None if slot in dropped else votes_for_day.get((slot, market))
            if row is None:
                vec[off : off + 5] = NEUTRAL_VOTE
            else:
                vec[off] = row.p_up
                vec[off + 1] = row.p_flat
                vec[off + 2] = row.p_down
                vec[off + 3] = row.vote
                vec[off + 4] = 1.0
            off += 5
    return vec


def _build_regime_vector(row: RegimeRow | None) -> np.ndarray:
    """Build ``(7,)`` vector: ``[hmm_calm, hmm_normal, hmm_stress, quad_0..quad_3]``."""
    out = np.full(3 + len(REGIME_QUADRANTS), np.nan, dtype=np.float32)
    if row is None:
        return out
    out[0] = row.hmm_calm
    out[1] = row.hmm_normal
    out[2] = row.hmm_stress
    if row.quadrant is not None:
        for i, q in enumerate(REGIME_QUADRANTS):
            out[3 + i] = 1.0 if row.quadrant == q else 0.0
    return out


def _index_votes_by_day(rows: Sequence[VoteRow]) -> dict[date, dict[tuple[str, str], VoteRow]]:
    by_day: dict[date, dict[tuple[str, str], VoteRow]] = {}
    for r in rows:
        d = _asof_et_date(r.asof)
        by_day.setdefault(d, {})[(r.slot, r.market)] = r
    return by_day


def _index_regime_by_day(rows: Sequence[RegimeRow]) -> tuple[list[date], list[RegimeRow]]:
    by_day: dict[date, RegimeRow] = {}
    for r in rows:
        by_day[_asof_et_date(r.asof)] = r
    days = sorted(by_day)
    return days, [by_day[d] for d in days]


def _digest_summary_for_day(
    digests: Sequence[DigestEvent],
    digest_ts: Sequence[datetime],
    asof: datetime,
    asset_ids: Sequence[int],
    event_to_idx: Mapping[str, int],
    n_events: int,
) -> np.ndarray:
    """Compute ``(N_t, 1 + n_events)`` 5-day per-asset ``[mean_sentiment, event_counts...]``."""
    out = np.zeros((len(asset_ids), 1 + n_events), dtype=np.float32)
    if not digests or not asset_ids:
        return out
    asof_utc = _to_utc(asof)
    lo_utc = asof_utc - timedelta(days=DIGEST_LOOKBACK_DAYS)
    lo_i = bisect.bisect_left(digest_ts, lo_utc)
    hi_i = bisect.bisect_right(digest_ts, asof_utc)
    if lo_i >= hi_i:
        return out

    aid_to_pos = {int(a): i for i, a in enumerate(asset_ids)}
    sent_sum = np.zeros(len(asset_ids), dtype=np.float64)
    sent_cnt = np.zeros(len(asset_ids), dtype=np.int64)
    default_ev = event_to_idx.get("other", n_events - 1 if n_events > 0 else 0)

    for k in range(lo_i, hi_i):
        ev = digests[k]
        ev_idx = event_to_idx.get(ev.event_type, default_ev)
        for aid in ev.asset_ids:
            pos = aid_to_pos.get(aid)
            if pos is None:
                continue
            sent_sum[pos] += ev.sentiment
            sent_cnt[pos] += 1
            if n_events > 0:
                out[pos, 1 + ev_idx] += 1.0

    has = sent_cnt > 0
    out[has, 0] = (sent_sum[has] / sent_cnt[has]).astype(np.float32)
    return out


def build_day_sample(
    panel: VotePanel,
    day_idx: int,
    asof: datetime,
    assets: Mapping[int, AssetInfo],
    cfg: MetaModelCfg,
    *,
    universe_weekly: Mapping[date, set[int]] | None = None,
    sorted_weeks: Sequence[date] | None = None,
    votes_for_day: Mapping[tuple[str, str], VoteRow] | None = None,
    regime_row: RegimeRow | None = None,
    digests: Sequence[DigestEvent] = (),
    digest_ts: Sequence[datetime] | None = None,
    events: Sequence[str] = (),
    portfolio_weights: Mapping[int, float] | None = None,
    day_labels: Mapping[int, AssetLabelRow] | None = None,
    drop_vote_slots: Collection[str] | None = None,
    compact_inputs: bool = False,
    compact_asset_features: bool = True,
    compact_include_xs: bool | None = None,
    compact_include_adj_delta: bool | None = None,
) -> MetaDaySample:
    """Build one ``MetaDaySample`` for ``panel`` at ``day_idx`` / ``asof``."""
    effective_drop = (
        tuple(getattr(cfg, "drop_vote_slots", ()) or ())
        if drop_vote_slots is None
        else drop_vote_slots
    )
    dropped = _validate_drop_slots(effective_drop)
    use_xs = (
        bool(getattr(cfg, "compact_include_xs", False))
        if compact_include_xs is None
        else bool(compact_include_xs)
    )
    use_adj_delta = (
        bool(getattr(cfg, "compact_include_adj_delta", False))
        if compact_include_adj_delta is None
        else bool(compact_include_adj_delta)
    )
    day_date = _asof_et_date(asof)
    selected_ids = select_day_assets(
        panel.asset_ids,
        assets,
        universe_weekly or {},
        day_date,
        cfg,
        sorted_weeks=sorted_weeks,
    )
    aid_to_panel = {int(a): j for j, a in enumerate(panel.asset_ids)}
    panel_pos = [aid_to_panel[a] for a in selected_ids]

    n_tok = len(selected_ids)
    n_events = len(events)
    in_dim = meta_feature_dim(
        panel,
        cfg,
        n_events,
        compact_inputs=compact_inputs,
        compact_asset_features=compact_asset_features,
        compact_include_xs=use_xs,
        compact_include_adj_delta=use_adj_delta,
    )

    feat = np.empty((n_tok, in_dim), dtype=np.float32)
    cls_ids = np.array(
        [
            ASSET_CLASS_TO_ID.get(assets[a].asset_class if a in assets else "other", PAD_CLASS_ID)
            for a in selected_ids
        ],
        dtype=np.int64,
    )

    vote_vec = _build_vote_vector(votes_for_day or {}, dropped)
    regime_vec = _build_regime_vector(regime_row) if cfg.include_regime else np.zeros(0, np.float32)

    if n_tok > 0:
        if compact_inputs:
            compact_idx = (
                select_compact_asset_feature_indices(panel, include_xs=use_xs)
                if compact_asset_features
                else []
            )
            if compact_idx:
                raw_a_sub = np.asarray(
                    panel.raw_asset[day_idx, panel_pos, :][:, compact_idx], dtype=np.float32
                )
                c_parts: list[np.ndarray] = [raw_a_sub]
                if use_adj_delta:
                    adj_a_sub = np.asarray(
                        panel.adj_asset[day_idx, panel_pos, :][:, compact_idx], dtype=np.float32
                    )
                    delta_a_sub = np.where(
                        np.isfinite(adj_a_sub) & np.isfinite(raw_a_sub),
                        adj_a_sub - raw_a_sub,
                        0.0,
                    ).astype(np.float32)
                    c_parts.append(delta_a_sub)
                news_m = np.asarray(panel.news_meta[day_idx, panel_pos, :], dtype=np.float32)
                ev_map = {e: i for i, e in enumerate(events)}
                ts_list = (
                    digest_ts if digest_ts is not None else [d.released_at for d in digests]
                )
                dig_feat = _digest_summary_for_day(
                    digests, ts_list, asof, selected_ids, ev_map, n_events
                )
                vote_bcast = np.broadcast_to(vote_vec[None, :], (n_tok, len(vote_vec)))
                c_parts.extend([news_m, dig_feat, vote_bcast])
                if cfg.include_regime:
                    c_parts.append(np.broadcast_to(regime_vec[None, :], (n_tok, len(regime_vec))))
                feat = np.concatenate(c_parts, axis=1).astype(np.float32, copy=False)
            else:
                ctx = np.concatenate([vote_vec, regime_vec]) if cfg.include_regime else vote_vec
                feat[:] = ctx[None, :]
        else:
            raw_a = np.asarray(panel.raw_asset[day_idx, panel_pos, :], dtype=np.float32)
            adj_a = np.asarray(panel.adj_asset[day_idx, panel_pos, :], dtype=np.float32)
            delta_a = np.where(np.isfinite(adj_a) & np.isfinite(raw_a), adj_a - raw_a, 0.0).astype(
                np.float32
            )
            news_m = np.asarray(panel.news_meta[day_idx, panel_pos, :], dtype=np.float32)
            ev_map = {e: i for i, e in enumerate(events)}
            ts_list = (
                digest_ts if digest_ts is not None else [d.released_at for d in digests]
            )
            dig_feat = _digest_summary_for_day(
                digests, ts_list, asof, selected_ids, ev_map, n_events
            )
            raw_m = np.asarray(panel.raw_market[day_idx, :], dtype=np.float32)
            adj_m = np.asarray(panel.adj_market[day_idx, :], dtype=np.float32)
            delta_m = np.where(np.isfinite(adj_m) & np.isfinite(raw_m), adj_m - raw_m, 0.0).astype(
                np.float32
            )
            mkt_bcast = np.broadcast_to(
                np.concatenate([raw_m, delta_m])[None, :], (n_tok, 2 * panel.n_market_features)
            )
            vote_bcast = np.broadcast_to(vote_vec[None, :], (n_tok, len(vote_vec)))

            parts: list[np.ndarray] = [raw_a, delta_a, news_m, dig_feat, mkt_bcast, vote_bcast]
            if cfg.include_regime:
                parts.append(np.broadcast_to(regime_vec[None, :], (n_tok, len(regime_vec))))
            if cfg.include_portfolio_weight:
                w_map = portfolio_weights or {}
                w_col = np.array(
                    [[float(w_map.get(a, 0.0))] for a in selected_ids], dtype=np.float32
                )
                parts.append(w_col)
            feat = np.concatenate(parts, axis=1).astype(np.float32, copy=False)

    meta_target = np.full(n_tok, np.nan, dtype=np.float32)
    label = np.zeros(n_tok, dtype=np.int8)
    labeled_mask = np.zeros(n_tok, dtype=bool)
    dec64 = np.datetime64(day_date, "D")
    max_known = dec64

    if day_labels:
        for i, aid in enumerate(selected_ids):
            lr = day_labels.get(aid)
            if lr is None or not np.isfinite(lr.meta_target):
                continue
            if _to_utc(lr.known_at) <= _to_utc(lr.decision_at):
                continue
            meta_target[i] = float(lr.meta_target)
            label[i] = int(lr.label)
            labeled_mask[i] = True
            k64 = _asof_day64(lr.known_at)
            if k64 > max_known:
                max_known = k64

    return MetaDaySample(
        asof=_to_utc(asof),
        decision_date=dec64,
        known_date=max_known,
        asset_ids=np.asarray(selected_ids, dtype=np.int64),
        asset_class=cls_ids,
        features=feat,
        meta_target=meta_target,
        label=label,
        labeled_mask=labeled_mask,
    )


# ---------------------------------------------------------------- dataset & scaler
def collate_meta_days(samples: Sequence[MetaDaySample]) -> dict[str, torch.Tensor]:
    """Pad a batch of variable-length ``MetaDaySample``s into ``(B, N_max, ...)`` CPU tensors."""
    bsz = len(samples)
    if bsz == 0:
        raise ValueError("cannot collate an empty batch of MetaDaySamples")
    in_dim = int(samples[0].features.shape[1])
    n_max = max(1, max(len(s.asset_ids) for s in samples))

    x = np.zeros((bsz, n_max, in_dim), dtype=np.float32)
    asset_class = np.full((bsz, n_max), PAD_CLASS_ID, dtype=np.int64)
    mask = np.zeros((bsz, n_max), dtype=bool)
    target = np.zeros((bsz, n_max), dtype=np.float32)
    label = np.zeros((bsz, n_max), dtype=np.int64)
    valid_mask = np.zeros((bsz, n_max), dtype=bool)

    for b, s in enumerate(samples):
        n = len(s.asset_ids)
        if n == 0:
            continue
        x[b, :n, :] = s.features
        asset_class[b, :n] = s.asset_class
        mask[b, :n] = True
        lab_m = s.labeled_mask
        valid_mask[b, :n] = lab_m
        target[b, :n] = np.where(lab_m, s.meta_target, 0.0)
        label[b, :n] = np.where(lab_m, s.label, 0)

    return {
        "x": torch.from_numpy(x),
        "asset_class": torch.from_numpy(asset_class),
        "mask": torch.from_numpy(mask),
        "target": torch.from_numpy(target),
        "label": torch.from_numpy(label),
        "valid_mask": torch.from_numpy(valid_mask),
    }


class MetaDayDataset:
    """Collection of PIT pre-holdout ``MetaDaySample``s with walk-forward date arrays."""

    def __init__(self, samples: Sequence[MetaDaySample]) -> None:
        self.samples: list[MetaDaySample] = list(samples)
        if not self.samples:
            self.in_dim = 0
            self.decision = np.zeros(0, dtype="datetime64[D]")
            self.known = np.zeros(0, dtype="datetime64[D]")
        else:
            self.in_dim = int(self.samples[0].features.shape[1])
            self.decision = np.array([s.decision_date for s in self.samples], dtype="datetime64[D]")
            self.known = np.array([s.known_date for s in self.samples], dtype="datetime64[D]")

    def __len__(self) -> int:
        return len(self.samples)

    def get_batch(self, indices: np.ndarray | Sequence[int]) -> dict[str, torch.Tensor]:
        idx = [int(i) for i in indices]
        return collate_meta_days([self.samples[i] for i in idx])


@dataclass(frozen=True)
class MetaScaler:
    """Per-feature standardization fit strictly on valid (unmasked) tokens of ``inner.fit`` days."""

    mean: np.ndarray  # (F,) float32
    std: np.ndarray  # (F,) float32
    _dev_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @classmethod
    def fit_days(cls, dataset: MetaDayDataset, fit_indices: np.ndarray) -> MetaScaler:
        """Fit NaN-safe column mean/std strictly on valid tokens in ``fit_indices``."""
        if len(fit_indices) == 0:
            raise ValueError("fit_indices must be non-empty")
        f_dim = dataset.in_dim
        count = np.zeros(f_dim, dtype=np.float64)
        mean = np.zeros(f_dim, dtype=np.float64)
        m2 = np.zeros(f_dim, dtype=np.float64)

        for idx in fit_indices:
            arr = np.asarray(dataset.samples[int(idx)].features, dtype=np.float64)
            if arr.shape[0] == 0:
                continue
            valid = np.isfinite(arr)
            n_b = valid.sum(axis=0)
            has = n_b > 0
            if not np.any(has):
                continue
            safe = np.where(valid, arr, 0.0)
            mean_b = np.zeros(f_dim, dtype=np.float64)
            mean_b[has] = safe.sum(axis=0)[has] / n_b[has]
            diff = np.where(valid, arr - mean_b[None, :], 0.0)
            m2_b = (diff * diff).sum(axis=0)

            n_tot = count + n_b
            delta = mean_b - mean
            upd = n_tot > 0
            mean_new = mean.copy()
            mean_new[upd] = mean[upd] + delta[upd] * (n_b[upd] / n_tot[upd])
            w = np.where(upd, count * n_b / np.maximum(n_tot, 1.0), 0.0)
            m2_new = m2 + m2_b + (delta * delta) * w
            count, mean, m2 = n_tot, mean_new, m2_new

        var = np.where(count > 0, m2 / np.maximum(count, 1.0), 1.0)
        std = np.sqrt(np.maximum(var, 0.0))
        std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def _device_stats(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        stats = self._dev_cache.get(device)
        if stats is None:
            with torch.inference_mode(False), torch.no_grad():
                mean_t = torch.as_tensor(self.mean, dtype=torch.float32, device=device)
                std_t = torch.as_tensor(self.std, dtype=torch.float32, device=device)
            stats = (mean_t, std_t)
            self._dev_cache[device] = stats
        return stats

    def clear_device_cache(self) -> None:
        """Release cached per-device mean/std tensors so GPU VRAM can be reclaimed."""
        self._dev_cache.clear()

    def transform_tensor(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Standardize ``(B, N, F)``, replace NaNs with 0, and zero out padded tokens."""
        mean, std = self._device_stats(x.device)
        z = (x.float() - mean) / std
        z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        return z * mask.to(dtype=torch.bool).unsqueeze(-1).to(dtype=z.dtype)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            np.savez(f, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path: Path) -> MetaScaler:
        with np.load(path) as z:
            return cls(mean=z["mean"].astype(np.float32), std=z["std"].astype(np.float32))


# ---------------------------------------------------------------- full dataset builder
def build_meta_dataset(
    panel: VotePanel,
    assets: Mapping[int, AssetInfo],
    labels: Sequence[AssetLabelRow],
    oof_votes: Sequence[VoteRow],
    cfg: MetaModelCfg,
    holdout: HoldoutCfg,
    *,
    universe_weekly: Mapping[date, set[int]] | None = None,
    regime_rows: Sequence[RegimeRow] = (),
    digests: Sequence[DigestEvent] = (),
    events: Sequence[str] = (),
    drop_vote_slots: Collection[str] | None = None,
    compact_inputs: bool = False,
    compact_include_xs: bool | None = None,
    compact_include_adj_delta: bool | None = None,
    align_to_oof_votes: bool | None = None,
) -> MetaDayDataset:
    """Build a strictly pre-holdout, OOF-validated ``MetaDayDataset`` from in-memory inputs.

    Enforces:
    1. Every vote row in ``oof_votes`` has ``kind == 'oof'`` and ``asof < holdout.start``.
    2. Every included training day has ``decision_date < holdout.start`` and
       ``known_date < holdout.start``.
    3. Historical portfolio weight ``w_i = 0.0`` (D-087(c)).
    4. When ``align_to_oof_votes`` is enabled (default from ``cfg.align_to_oof_votes`` / ``True``),
       drops pre-OOF training days strictly before the earliest date with real (non-neutral)
       OOF votes so training does not fit on neutral vote placeholders. Gracefully falls back
       if no non-neutral OOF votes exist.
    """
    validate_oof_vote_rows(oof_votes, holdout)
    effective_drop = (
        tuple(getattr(cfg, "drop_vote_slots", ()) or ())
        if drop_vote_slots is None
        else drop_vote_slots
    )
    dropped = _validate_drop_slots(effective_drop)
    use_xs = (
        bool(getattr(cfg, "compact_include_xs", False))
        if compact_include_xs is None
        else bool(compact_include_xs)
    )
    use_adj_delta = (
        bool(getattr(cfg, "compact_include_adj_delta", False))
        if compact_include_adj_delta is None
        else bool(compact_include_adj_delta)
    )

    votes_by_day = _index_votes_by_day(oof_votes)
    reg_days, reg_list = _index_regime_by_day(regime_rows)
    sorted_weeks = sorted(universe_weekly) if universe_weekly else []
    sorted_digests = sorted(digests, key=lambda d: d.released_at)
    digest_ts = [d.released_at for d in sorted_digests]

    do_align = (
        bool(getattr(cfg, "align_to_oof_votes", True))
        if align_to_oof_votes is None
        else bool(align_to_oof_votes)
    )
    min_vote_date: date | None = (
        earliest_non_neutral_oof_date(oof_votes, drop_vote_slots=dropped)
        if do_align
        else None
    )

    labels_by_day: dict[date, dict[int, AssetLabelRow]] = {}
    asof_by_day: dict[date, datetime] = {}
    for lr in labels:
        d = _asof_et_date(lr.decision_at)
        k = _asof_et_date(lr.known_at)
        d64 = np.datetime64(d, "D")
        k64 = np.datetime64(k, "D")
        if bool(in_holdout(np.array([d64, k64], dtype="datetime64[D]"), holdout).any()):
            continue
        labels_by_day.setdefault(d, {})[lr.asset_id] = lr
        asof_by_day[d] = max(asof_by_day.get(d, _to_utc(lr.decision_at)), _to_utc(lr.decision_at))

    dropped_pre_oof = 0
    samples: list[MetaDaySample] = []
    for d in sorted(labels_by_day):
        if min_vote_date is not None and d < min_vote_date:
            dropped_pre_oof += 1
            continue
        asof = asof_by_day[d]
        day_idx = panel.day_index(asof)
        if day_idx < 0:
            continue
        r_idx = bisect.bisect_right(reg_days, d) - 1
        reg_row = reg_list[r_idx] if r_idx >= 0 else None

        sample = build_day_sample(
            panel,
            day_idx,
            asof,
            assets,
            cfg,
            universe_weekly=universe_weekly,
            sorted_weeks=sorted_weeks,
            votes_for_day=votes_by_day.get(d, {}),
            regime_row=reg_row,
            digests=sorted_digests,
            digest_ts=digest_ts,
            events=events,
            portfolio_weights=None,  # 0.0 in historical OOF training (D-087(c))
            day_labels=labels_by_day[d],
            drop_vote_slots=dropped,
            compact_inputs=compact_inputs,
            compact_include_xs=use_xs,
            compact_include_adj_delta=use_adj_delta,
        )
        if len(sample.asset_ids) > 0 and bool(sample.labeled_mask.any()):
            samples.append(sample)

    if dropped_pre_oof > 0 and min_vote_date is not None:
        log.info(
            "meta_aligned_to_oof_votes",
            extra={
                "min_oof_vote_date": min_vote_date.isoformat(),
                "dropped_pre_oof_days": dropped_pre_oof,
                "kept_days": len(samples),
            },
        )

    ds = MetaDayDataset(samples)
    if len(ds) > 0:
        check_training(ds.decision, holdout)
        check_training(ds.known, holdout)
    return ds


def build_meta_dataset_from_db(
    conn: psycopg.Connection,
    settings: Settings,
    panel: VotePanel,
    *,
    drop_vote_slots: Collection[str] | None = None,
    compact_inputs: bool = False,
    compact_include_xs: bool | None = None,
    compact_include_adj_delta: bool | None = None,
    slot_models: Mapping[str, tuple[str, int]] | None = None,
    align_to_oof_votes: bool | None = None,
) -> MetaDayDataset:
    """Load all PIT pre-holdout tables from Postgres and assemble ``MetaDayDataset``."""
    cfg = settings.config.models.meta
    holdout = settings.config.validation.holdout
    holdout_cutoff = pd.Timestamp(holdout.start, tz=ET).to_pydatetime()

    use_xs = (
        bool(getattr(cfg, "compact_include_xs", False))
        if compact_include_xs is None
        else bool(compact_include_xs)
    )
    use_adj_delta = (
        bool(getattr(cfg, "compact_include_adj_delta", False))
        if compact_include_adj_delta is None
        else bool(compact_include_adj_delta)
    )
    effective_drop = (
        tuple(getattr(cfg, "drop_vote_slots", ()) or ())
        if drop_vote_slots is None
        else drop_vote_slots
    )

    assets = load_assets_info(conn, [int(a) for a in panel.asset_ids])
    oof_votes = load_oof_votes(conn, holdout, slot_models=slot_models)
    labels = load_asset_labels(conn, settings, holdout=holdout)
    universe_weekly = load_universe_weekly(conn, max_week=holdout.start)
    regime_rows = load_regime_rows(conn, max_asof=holdout_cutoff) if cfg.include_regime else []
    use_compact_asset = compact_inputs and bool(
        select_compact_asset_feature_indices(panel, include_xs=use_xs)
    )
    digests = (
        []
        if (compact_inputs and not use_compact_asset)
        else load_digest_events(conn, assets, max_asof=holdout_cutoff)
    )
    events = list(settings.config.models.llm.events)

    return build_meta_dataset(
        panel=panel,
        assets=assets,
        labels=labels,
        oof_votes=oof_votes,
        cfg=cfg,
        holdout=holdout,
        universe_weekly=universe_weekly,
        regime_rows=regime_rows,
        digests=digests,
        events=events,
        drop_vote_slots=effective_drop,
        compact_inputs=compact_inputs,
        compact_include_xs=use_xs,
        compact_include_adj_delta=use_adj_delta,
        align_to_oof_votes=align_to_oof_votes,
    )
