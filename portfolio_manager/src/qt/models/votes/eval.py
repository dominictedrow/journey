"""Out-of-fold & live vote writers and OOS evaluation metrics (Phase 9, D-068/D-083)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np
import psycopg
from scipy.stats import spearmanr

from qt.models.slots import vote_of


def write_oof_votes(
    conn: psycopg.Connection,
    model: str,
    version: int,
    rows: Sequence[tuple[int, datetime, str, float, float, float]],
) -> int:
    """Insert ``kind = 'oof'`` rows into ``model_votes``.

    Each row is ``(fold_id, asof, market, p_down, p_flat, p_up)``.
    """
    if not rows:
        return 0
    recs = []
    for fold_id, asof, market, p_down, p_flat, p_up in rows:
        pu = float(np.clip(p_up, 0.0, 1.0))
        pf = float(np.clip(p_flat, 0.0, 1.0))
        pd_ = float(np.clip(p_down, 0.0, 1.0))
        recs.append(
            (int(fold_id), asof, model, int(version), market, pu, pf, pd_, vote_of(pu, pd_))
        )
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO model_votes "
            "(kind, fold_id, asof, model, version, market, p_up, p_flat, p_down, vote) "
            "VALUES ('oof', %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            recs,
        )
    return len(recs)


def write_live_votes(
    conn: psycopg.Connection,
    run_id: str,
    asof: datetime,
    model: str,
    version: int,
    probs_by_market: dict[str, tuple[float, float, float]],
) -> int:
    """Insert ``kind = 'live'`` votes into ``model_votes``.

    ``probs_by_market`` maps ``market`` -> ``(p_down, p_flat, p_up)``.
    """
    recs = []
    for market, (p_down, p_flat, p_up) in probs_by_market.items():
        pu = float(np.clip(p_up, 0.0, 1.0))
        pf = float(np.clip(p_flat, 0.0, 1.0))
        pd_ = float(np.clip(p_down, 0.0, 1.0))
        recs.append((run_id, asof, model, int(version), market, pu, pf, pd_, vote_of(pu, pd_)))
    if not recs:
        return 0
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO model_votes "
            "(kind, run_id, asof, model, version, market, p_up, p_flat, p_down, vote) "
            "VALUES ('live', %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            recs,
        )
    return len(recs)


def _log_loss(probs: np.ndarray, y_cls: np.ndarray) -> float:
    eps = 1e-12
    p = np.clip(probs[np.arange(len(y_cls)), y_cls], eps, 1.0)
    return float(-np.mean(np.log(p)))


def _brier(probs: np.ndarray, y_cls: np.ndarray) -> float:
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y_cls)), y_cls] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def _ece(probs: np.ndarray, y_cls: np.ndarray, n_bins: int = 10) -> float:
    p_up = probs[:, 2]
    is_up = (y_cls == 2).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p_up)
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p_up >= lo) & (p_up <= hi if hi == 1.0 else p_up < hi)
        if not np.any(m):
            continue
        ece += (m.sum() / n) * abs(float(is_up[m].mean()) - float(p_up[m].mean()))
    return float(ece)


def _rank_ic(votes: np.ndarray, y: np.ndarray) -> float:
    if len(votes) < 3 or np.std(votes) == 0 or np.std(y) == 0:
        return 0.0
    rho, _ = spearmanr(votes, y)
    return 0.0 if not np.isfinite(rho) else float(rho)


def evaluate_oof_votes(
    probs: np.ndarray,
    y: np.ndarray,
    markets: Sequence[str],
) -> dict[str, Any]:
    """Compute OOS log loss, Brier, ECE, accuracy, and Spearman rank IC per market and overall.

    ``probs`` has shape ``(N, 3)`` ordered ``[p_down, p_flat, p_up]``; ``y`` in ``{-1, 0, +1}``.
    Rows where ``probs`` is NaN (never tested in walk-forward) are excluded automatically.
    """
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    mkts = np.asarray(list(markets))
    valid = np.all(np.isfinite(probs), axis=1)

    def _subset(mask: np.ndarray) -> dict[str, float | int]:
        n = int(mask.sum())
        if n == 0:
            return {"n": 0}
        p = probs[mask]
        yt = y[mask]
        yc = yt + 1
        votes = np.array([vote_of(float(r[2]), float(r[0])) for r in p], dtype=np.float64)
        # Constant class-frequency prior for reference
        prior_p = np.array([(yc == c).mean() for c in range(3)], dtype=np.float64)
        prior_mat = np.broadcast_to(prior_p, p.shape)
        pred_cls = np.argmax(p, axis=1)
        non_flat = yt != 0
        dir_acc = (
            float(((p[non_flat, 2] > p[non_flat, 0]) == (yt[non_flat] > 0)).mean())
            if np.any(non_flat)
            else 0.0
        )
        return {
            "n": n,
            "log_loss": _log_loss(p, yc),
            "prior_log_loss": _log_loss(prior_mat, yc),
            "brier": _brier(p, yc),
            "ece": _ece(p, yc),
            "accuracy": float((pred_cls == yc).mean()),
            "flat_pred_rate": float((pred_cls == 1).mean()),
            "directional_accuracy": dir_acc,
            "rank_ic": _rank_ic(votes, yt),
        }

    out: dict[str, Any] = {"overall": _subset(valid)}
    for m in ("equity", "crypto"):
        out[m] = _subset(valid & (mkts == m))
    return out
