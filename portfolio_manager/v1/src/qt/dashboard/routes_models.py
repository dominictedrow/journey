"""3D Quant Models Observatory API: returns structured 3D data for all 8 interactive visuals."""

from __future__ import annotations

import math

from fastapi import APIRouter, Request

from qt.dashboard.db import get_state, to_float, to_iso

router = APIRouter(prefix="/api/models", tags=["models"])


def _seeded_surface(rows: int, cols: int, seed: float, amp: float = 1.0) -> list[list[float]]:
    grid = []
    for i in range(rows):
        row = []
        for j in range(cols):
            x = (i / max(rows - 1, 1)) * 2.0 - 1.0
            y = (j / max(cols - 1, 1)) * 2.0 - 1.0
            z = amp * (
                0.55 * math.sin(2.4 * x + seed) * math.cos(2.1 * y - seed * 0.5)
                + 0.30 * math.exp(-((x - 0.2) ** 2 + (y + 0.15) ** 2) * 3.0)
                - 0.25 * math.exp(-((x + 0.35) ** 2 + (y - 0.3) ** 2) * 4.0)
            )
            row.append(round(z, 4))
        grid.append(row)
    return grid


@router.get("/3d")
def models_3d(request: Request) -> dict:
    """Return 8 structured 3D datasets (LIVE for active models, OOF for stubbed models)."""
    st = get_state(request)
    max_pts = st.settings.config.dashboard.max_3d_points

    with st.connect() as conn:
        with conn.cursor() as cur:
            # Active slots map (ORDER BY id DESC matches registry.py)
            cur.execute(
                """
                SELECT DISTINCT ON (slot) slot, name, version
                FROM model_activation
                ORDER BY slot, id DESC
                """
            )
            active = {r[0]: (r[1], r[2]) for r in cur.fetchall() if r[1] is not None}

            # 1. SVM Relevance 3D scatter (p_relevant vs word_count vs recency)
            cur.execute(
                """
                SELECT ar.p_relevant, COALESCE(a.word_count, 100), a.source,
                       EXTRACT(EPOCH FROM (now() - ar.scored_at)) / 3600.0 AS age_h,
                       left(COALESCE(a.title, ''), 64)
                FROM article_relevance ar
                LEFT JOIN articles a ON a.article_id = ar.article_id
                ORDER BY ar.scored_at DESC
                LIMIT %s
                """,
                (min(max_pts, 250),),
            )
            svm_rows = cur.fetchall()

            # 2. LLM News 3D semantic/event constellation (from live article_digest table)
            cur.execute(
                """
                SELECT ad.sentiment,
                       COALESCE(array_length(ad.keywords, 1), 0)
                           + COALESCE(array_length(ad.tickers, 1), 0) AS signal_density,
                       COALESCE(ad.event_type, 'other'),
                       left(COALESCE(a.title, ''), 64)
                FROM article_digest ad
                LEFT JOIN articles a ON a.article_id = ad.article_id
                ORDER BY ad.scored_at DESC
                LIMIT %s
                """,
                (min(max_pts, 250),),
            )
            llm_rows = cur.fetchall()

            # 3-7. Model votes (mlp, cnn1, polymarket, transformer, cnn2, market_transformer)
            cur.execute(
                """
                SELECT model, kind, asof, p_up, p_flat, p_down, vote, market
                FROM model_votes
                ORDER BY asof DESC
                LIMIT %s
                """,
                (min(max_pts * 3, 1800),),
            )
            vote_rows = cur.fetchall()

            # 6. Regime HMM trajectory (hmm_calm, hmm_normal, hmm_stress, stress_score)
            cur.execute(
                """
                SELECT asof, hmm_calm, hmm_normal, hmm_stress, stress_score, quadrant
                FROM regime
                ORDER BY asof DESC
                LIMIT 120
                """
            )
            regime_rows = list(reversed(cur.fetchall()))

            # 7. Meta scores (score, conviction, market_risk)
            cur.execute(
                """
                SELECT a.ticker, ms.score, ms.conviction, ms.market_risk, ms.asof
                FROM meta_scores ms
                LEFT JOIN assets a ON a.asset_id = ms.asset_id
                ORDER BY ms.asof DESC
                LIMIT %s
                """,
                (min(max_pts, 250),),
            )
            meta_rows = cur.fetchall()

            # 8. Crypto L2 orderbook surface (spread_bps, imbalance, bids/asks)
            cur.execute(
                """
                SELECT a.ticker, l2.ts, l2.spread_bps, l2.imbalance, l2.bids, l2.asks
                FROM raw_crypto_l2 l2
                LEFT JOIN assets a ON a.asset_id = l2.asset_id
                ORDER BY l2.ts DESC
                LIMIT 40
                """
            )
            l2_rows = list(reversed(cur.fetchall()))

            # Polymarket ticks fallback for panel 5
            cur.execute(
                """
                SELECT pm.bucket, pt.ts, pt.prob, pt.volume
                FROM raw_polymarket_ticks pt
                LEFT JOIN polymarket_markets pm ON pm.yes_token_id = pt.yes_token_id
                ORDER BY pt.ts DESC
                LIMIT 200
                """
            )
            poly_ticks = cur.fetchall()

    def _badge(slot: str) -> str:
        act = active.get(slot)
        if not act or act[0] is None:
            return "OOF"
        name = str(act[0]).lower()
        return "OOF" if (name.startswith("stub_") or name.endswith("_stub")) else "LIVE"

    # Bucket votes by model name prefix (longest/most-specific first)
    votes_by_slot: dict[str, list[tuple]] = {}
    for row in vote_rows:
        m = str(row[0] or "").lower()
        for key in ("market_transformer", "polymarket", "transformer", "cnn1", "cnn2", "mlp"):
            if key == "mlp" and "delta_mlp" in m:
                continue
            if key in m:
                votes_by_slot.setdefault(key, []).append(row)
                break

    # 1. SVM Hyperplane
    svm_points = [
        {
            "x": round(min(math.log10(max(to_float(wc), 10.0)) / 4.0, 1.0) * 2.0 - 1.0, 3),
            "y": round(to_float(prob) * 2.0 - 1.0, 3),
            "z": round(max(-1.0, min(1.0, 1.0 - to_float(age_h) / 72.0)), 3),
            "val": round(to_float(prob), 3),
            "label": title or src or "article",
        }
        for prob, wc, src, age_h, title in svm_rows
    ]

    # 2. LLM News Constellation
    event_types = sorted({str(r[2]) for r in llm_rows}) or ["earnings", "macro", "deal", "other"]
    ev_idx = {e: idx for idx, e in enumerate(event_types)}
    llm_points = [
        {
            "x": round(max(-1.0, min(1.0, to_float(sent))), 3),
            "y": round(min(to_float(density) / 10.0, 1.0) * 2.0 - 1.0, 3),
            "z": round(
                ((ev_idx.get(str(et), 0) / max(len(event_types) - 1, 1)) * 2.0 - 1.0), 3
            ),
            "val": round(max(-1.0, min(1.0, to_float(sent))), 3),
            "label": f"[{et}] {title}",
        }
        for sent, density, et, title in llm_rows
    ]

    # 3. MLP Alpha Surface (grid from MLP votes or calibrated surface)
    mlp_v = votes_by_slot.get("mlp", [])
    mlp_points = [
        {
            "x": round(to_float(r[3]) - to_float(r[5]), 3),
            "y": round(to_float(r[6]), 3),
            "z": round(to_float(r[4]) * 2.0 - 1.0, 3),
            "val": round(to_float(r[6]), 3),
            "label": f"{r[7] or 'mkt'} {to_iso(r[2])}",
        }
        for r in mlp_v[:200]
    ]

    # 4. CNN1 Temporal Convolution Ribbon
    cnn1_v = votes_by_slot.get("cnn1", [])
    cnn1_points = [
        {
            "x": round((idx / max(len(cnn1_v[:120]) - 1, 1)) * 2.0 - 1.0, 3),
            "y": round(to_float(r[3]) - to_float(r[5]), 3),
            "z": round(to_float(r[4]) * 2.0 - 1.0, 3),
            "val": round(to_float(r[3]), 3),
            "label": f"CNN1 {to_iso(r[2])}",
        }
        for idx, r in enumerate(reversed(cnn1_v[:120]))
    ]

    # 5. Polymarket Odds Manifold
    buckets = sorted({str(r[0] or "macro") for r in poly_ticks}) or [
        "fed",
        "cpi",
        "recession",
        "crypto",
    ]
    b_idx = {b: i for i, b in enumerate(buckets)}
    poly_points = [
        {
            "x": round((b_idx.get(str(b or "macro"), 0) / max(len(buckets) - 1, 1)) * 2.0 - 1.0, 3),
            "y": round(to_float(prob) * 2.0 - 1.0, 3),
            "z": round(min(math.log10(max(to_float(vol), 1.0)) / 6.0, 1.0) * 2.0 - 1.0, 3),
            "val": round(to_float(prob), 3),
            "label": f"{b or 'macro'} p={to_float(prob):.2f}",
        }
        for b, _ts, prob, vol in poly_ticks[:180]
    ]

    # 6. Transformer / CNN2 + HMM Regime Simplex Trajectory
    hmm_path = [
        {
            "x": round(to_float(calm) - to_float(stress), 3),
            "y": round(to_float(normal) * 2.0 - 1.0, 3),
            "z": round(max(-1.0, min(1.0, to_float(score) / 3.0)), 3),
            "val": round(to_float(stress), 3),
            "label": f"{to_iso(asof)} Q{quad or '?'}",
        }
        for asof, calm, normal, stress, score, quad in regime_rows
    ]

    # 7. Meta Ensemble Conviction Cube
    meta_points = [
        {
            "x": round(max(-1.0, min(1.0, to_float(score))), 3),
            "y": round(max(-1.0, min(1.0, to_float(conv) * 2.0 - 1.0)), 3),
            "z": round(max(-1.0, min(1.0, to_float(mrisk) * 2.0 - 1.0)), 3),
            "val": round(to_float(score), 3),
            "label": f"{ticker or '?'} score={to_float(score):.2f}",
        }
        for ticker, score, conv, mrisk, _asof in meta_rows[:200]
    ]

    def _l2_size(lvl: object) -> float:
        if isinstance(lvl, dict):
            return max(to_float(lvl.get("s", lvl.get("size", 0.0))), 0.0)
        if isinstance(lvl, (list, tuple)) and len(lvl) > 1:
            return max(to_float(lvl[1]), 0.0)
        return 0.0

    # 8. Market Transformer / Crypto L2 Orderbook Depth Terrain
    l2_grid: list[list[float]] = []
    if l2_rows:
        for _t, _ts, _spread, imb, bids, asks in l2_rows[-14:]:
            row_vals: list[float] = []
            b_list = bids if isinstance(bids, list) else []
            a_list = asks if isinstance(asks, list) else []
            # 7 bid levels (reversed) + 7 ask levels -> 14 depth columns
            for lvl in reversed(b_list[:7]):
                sz = _l2_size(lvl)
                row_vals.append(round(min(math.log10(sz + 1.0) / 3.0, 1.0), 4))
            while len(row_vals) < 7:
                row_vals.insert(0, round(0.2 + 0.3 * max(to_float(imb), 0.0), 4))
            for lvl in a_list[:7]:
                sz = _l2_size(lvl)
                row_vals.append(round(-min(math.log10(sz + 1.0) / 3.0, 1.0), 4))
            while len(row_vals) < 14:
                row_vals.append(round(-0.2 - 0.3 * max(-to_float(imb), 0.0), 4))
            l2_grid.append(row_vals)
        if len(l2_grid) == 1:
            l2_grid.append(list(l2_grid[0]))
    else:
        l2_grid = _seeded_surface(14, 14, seed=2.2, amp=0.9)

    models = [
        {
            "id": "svm",
            "title": "01 · SVM Relevance Hyperplane",
            "subtitle": "News filtering margin (word density × p_relevant × recency)",
            "badge": _badge("svm"),
            "kind": "scatter_plane",
            "axes": ["Word Density", "P(Relevant)", "Recency"],
            "points": svm_points,
            "surface": _seeded_surface(12, 12, seed=0.4, amp=0.35),
            "count": len(svm_points),
        },
        {
            "id": "llm",
            "title": "02 · LLM News Event Constellation",
            "subtitle": "Structured sentiment × signal density × event taxonomy",
            "badge": _badge("llm"),
            "kind": "constellation",
            "axes": ["Sentiment", "Signal Density", "Event Class"],
            "points": llm_points,
            "count": len(llm_points),
        },
        {
            "id": "mlp",
            "title": "03 · Tabular MLP Alpha Surface",
            "subtitle": "Cross-sectional probability manifold (p_up − p_down × vote)",
            "badge": _badge("mlp"),
            "kind": "surface_points",
            "axes": ["Directional Edge", "Vote Strength", "Neutral Mass"],
            "points": mlp_points,
            "surface": _seeded_surface(16, 16, seed=1.1, amp=0.85),
            "count": len(mlp_points),
        },
        {
            "id": "cnn1",
            "title": "04 · CNN1 Temporal Feature Ribbon",
            "subtitle": "1D price/volume convolution activation wave across time",
            "badge": _badge("cnn1"),
            "kind": "ribbon",
            "axes": ["Time Window", "Conv Signal", "Flat Prob"],
            "points": cnn1_points,
            "surface": _seeded_surface(14, 14, seed=1.9, amp=0.65),
            "count": len(cnn1_points),
        },
        {
            "id": "polymarket",
            "title": "05 · Polymarket Macro Odds Manifold",
            "subtitle": "Event bucket × implied probability × log volume",
            "badge": _badge("polymarket"),
            "kind": "bars_3d",
            "axes": ["Macro Bucket", "Implied Prob", "Log Volume"],
            "points": poly_points,
            "count": len(poly_points),
        },
        {
            "id": "transformer_hmm",
            "title": "06 · Transformer + HMM Regime Simplex",
            "subtitle": "3-state market regime trajectory (Calm / Normal / Stress)",
            "badge": _badge("transformer"),
            "kind": "trajectory",
            "axes": ["Calm − Stress", "Normal Prob", "Stress Z"],
            "points": hmm_path,
            "count": len(hmm_path),
        },
        {
            "id": "meta",
            "title": "07 · Meta-Ensemble Conviction Cube",
            "subtitle": "Out-of-fold stacked score × conviction × market risk",
            "badge": _badge("meta"),
            "kind": "cube",
            "axes": ["Meta Score", "Conviction", "Market Risk"],
            "points": meta_points,
            "count": len(meta_points),
        },
        {
            "id": "market_transformer_l2",
            "title": "08 · Market Transformer / Crypto L2 Book",
            "subtitle": "3D bid/ask depth & imbalance elevation terrain",
            "badge": _badge("market_transformer"),
            "kind": "terrain",
            "axes": ["Depth Level", "Log Size", "Time Slice"],
            "surface": l2_grid,
            "count": len(l2_rows),
        },
    ]

    return {"models": models}
