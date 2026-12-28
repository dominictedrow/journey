"""Model slot contracts and their stubs (component doc 07 §3, D-068).

Every slot has a fixed output contract. Until its phase replaces it, each slot runs an honest
no-op stub, so the daily cycle decides exactly as the momentum baseline does today:

- svm (8a): P(relevant) per article -> ``article_relevance``. Stub: 1.0 for every article;
  a trained SVM (``qt.models.svm.job``) once one is activated.
- llm (8b): a delta per feature, clipped to +-1. Stub: 0 for every feature (adjusted = raw).
- delta_mlp (Stage B3): standalone price-modification MLP mapping ``article_digest`` + raw
  features to per-asset and market deltas. Stub: 0 for every feature (adjusted = raw).
- vote slots (9): per run, an ``equity`` and a ``crypto`` vote, each P(up/flat/down)
  -> ``model_votes``. Stub: the class frequencies of the market_cash label (a constant prior).
- meta (10a): score s and conviction c per asset -> ``meta_scores``. Stub: passes the
  baseline's live (s, c) through unchanged.
- market_transformer (10b): the limit price per order. Stub: the executor's existing q70 rule
  (nothing new is stored).
"""

from __future__ import annotations

import gc
import inspect
import json
from collections.abc import Iterable
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from qt.common.config import SLOT_NAMES, Settings
from qt.labels.build import MARKET_NAME
from qt.models import registry

STUB_VERSION = 1
VOTE_SLOTS = ("mlp", "cnn1", "cnn2", "transformer", "polymarket")
MARKETS = ("equity", "crypto")


def stub_name(slot: str) -> str:
    return f"stub_{slot}"


def ensure_stubs(conn: psycopg.Connection, root: Path | None = None) -> None:
    """Register every slot's stub and activate it where the slot has no active model yet."""
    for slot in SLOT_NAMES:
        registry.register(conn, stub_name(slot), STUB_VERSION, slot, {"stub": True}, {},
                          root=root)  # fmt: skip
        if registry.active(conn, slot) is None:
            registry.activate(conn, slot, stub_name(slot), STUB_VERSION, "phase 7 stub")


def active_versions(conn: psycopg.Connection) -> dict[str, str]:
    """``{slot: name@version}`` of the active models (for ``runs.model_versions``)."""
    out = {}
    for slot in SLOT_NAMES:
        a = registry.active(conn, slot)
        out[slot] = None if a is None else f"{a[0]}@{a[1]}"
    return out


# ---------------------------------------------------------------- svm (8a)
def svm_stub(conn: psycopg.Connection, article_ids: Iterable[int]) -> int:
    """Score every article P(relevant) = 1.0 ("keep all"). Returns rows written."""
    rows = [(int(a), stub_name("svm"), STUB_VERSION, 1.0) for a in article_ids]
    if not rows:
        return 0
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO article_relevance (article_id, model, version, p_relevant) "
                        "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING", rows)  # fmt: skip
    return len(rows)


# ---------------------------------------------------------------- llm (8b)
def llm_stub(feature_names: Iterable[str]) -> dict[str, float]:
    """Delta 0 for every feature: the adjusted feature version equals the raw one."""
    return dict.fromkeys(feature_names, 0.0)


# ---------------------------------------------------------------- delta_mlp (Stage B3)
def delta_mlp_stub(feature_names: Iterable[str]) -> dict[str, float]:
    """Delta 0 for every feature: the adjusted feature version equals the raw one."""
    return dict.fromkeys(feature_names, 0.0)


# ---------------------------------------------------------------- vote slots (9)
def vote_of(p_up: float, p_down: float) -> float:
    """The passed-on vote P(up) / (P(up) + P(down)); 0.5 when neither side has mass."""
    d = p_up + p_down
    return 0.5 if d <= 0 else p_up / d


def prior(labels: Iterable[int]) -> tuple[float, float, float]:
    """(p_up, p_flat, p_down) class frequencies of -1/0/1 labels; uniform if there are none."""
    a = np.asarray(list(labels), dtype=int)
    if a.size == 0:
        return (1 / 3, 1 / 3, 1 / 3)
    return (float((a == 1).mean()), float((a == 0).mean()), float((a == -1).mean()))


def market_labels(conn: psycopg.Connection, settings: Settings, asof: datetime,
                  holdout_start: date) -> dict[str, np.ndarray]:  # fmt: skip
    """market_cash labels per market that a fit at ``asof`` may use: known by ``asof`` (PIT) and
    decided before the sealed holdout (D-063)."""
    out = {}
    for market, sym in settings.config.labels.market_labels.items():
        rows = conn.execute(
            "SELECT l.label FROM labels l JOIN assets a USING (asset_id) "
            "WHERE l.label_name = %s AND l.version = %s AND a.ticker IN (%s, %s) "
            "AND l.known_at <= %s AND l.decision_at < %s",
            (MARKET_NAME, settings.config.labels.version, sym, f"{sym}/USD", asof,
             pd.Timestamp(holdout_start, tz="America/New_York").to_pydatetime()),
        ).fetchall()  # fmt: skip
        out[market] = np.array([r[0] for r in rows], dtype=int)
    return out


def vote_stub_slot(conn: psycopg.Connection, slot: str, labs: dict[str, np.ndarray],
                   run_id: str, asof: datetime) -> list[tuple]:  # fmt: skip
    """Write one vote slot's prior stub votes for both markets."""
    recs = []
    for market in MARKETS:
        pu, pf, pd_ = prior(labs.get(market, []))
        recs.append((run_id, asof, stub_name(slot), STUB_VERSION, market, pu, pf, pd_,
                     vote_of(pu, pd_)))  # fmt: skip
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO model_votes (kind, run_id, asof, model, version, market, p_up, p_flat, "
            "p_down, vote) VALUES ('live', %s, %s, %s, %s, %s, %s, %s, %s, %s)", recs)
    return recs


def vote_stubs(conn: psycopg.Connection, settings: Settings, run_id: str, asof: datetime,
               holdout_start: date) -> pd.DataFrame:  # fmt: skip
    """Write each vote slot's prior vote for both markets. Returns the rows written."""
    labs = market_labels(conn, settings, asof, holdout_start)
    recs = []
    for slot in VOTE_SLOTS:
        recs.extend(vote_stub_slot(conn, slot, labs, run_id, asof))
    return pd.DataFrame(recs, columns=["run_id", "asof", "model", "version", "market", "p_up",
                                       "p_flat", "p_down", "vote"])  # fmt: skip


# ---------------------------------------------------------------- meta (10a)
def write_meta_scores(conn: psycopg.Connection, run_id: str, asof: datetime, model: str,
                      version: int, scores: pd.DataFrame) -> int:  # fmt: skip
    """Store a DataFrame[s, c] indexed by asset_id. NaN is stored as NaN (float8), never NULL,
    so the frame reads back bit for bit."""
    rows = [(run_id, int(a), asof, float(r.s), float(r.c), model, version)
            for a, r in scores.iterrows()]  # fmt: skip
    if rows:
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO meta_scores (run_id, asset_id, asof, score, conviction, model, "
                "version) VALUES (%s, %s, %s, %s, %s, %s, %s)", rows)
    return len(rows)


def load_meta_scores(conn: psycopg.Connection, run_id: str, model: str,
                     version: int) -> pd.DataFrame:  # fmt: skip
    """The meta_scores of one run and model as DataFrame[s, c] by asset_id, sorted."""
    rows = conn.execute("SELECT asset_id, score, conviction FROM meta_scores WHERE run_id = %s "
                        "AND model = %s AND version = %s ORDER BY asset_id",
                        (run_id, model, version)).fetchall()  # fmt: skip
    idx = pd.Index([int(r[0]) for r in rows], name="asset_id", dtype="int64")
    return pd.DataFrame({"s": [r[1] for r in rows], "c": [r[2] for r in rows]}, index=idx,
                        dtype=float)  # fmt: skip


def meta_stub(conn: psycopg.Connection, run_id: str, asof: datetime,
              scores: pd.DataFrame) -> pd.DataFrame:  # fmt: skip
    """Pass the baseline's live (s, c) through: store them, then return what was stored."""
    write_meta_scores(conn, run_id, asof, stub_name("meta"), STUB_VERSION, scores)
    return load_meta_scores(conn, run_id, stub_name("meta"), STUB_VERSION)


def load_meta_scores_asof(conn: psycopg.Connection, asof: datetime, model: str,
                          version: int) -> pd.DataFrame:  # fmt: skip
    """The newest run's meta_scores at ``asof`` (the 09:00 re-run reuses the 18:30 scores)."""
    row = conn.execute("SELECT run_id FROM meta_scores WHERE asof = %s AND model = %s AND "
                       "version = %s ORDER BY run_id DESC LIMIT 1",
                       (asof, model, version)).fetchone()  # fmt: skip
    if row is None:
        return load_meta_scores(conn, "", model, version)  # empty frame, same shape
    return load_meta_scores(conn, row[0], model, version)


def run_chain(conn: psycopg.Connection, settings: Settings, run_id: str, asof: datetime,
              baseline_scores: pd.DataFrame) -> pd.DataFrame:  # fmt: skip
    """The 18:30 slot chain (doc 07 §4): news quota -> svm -> llm -> delta_mlp -> votes -> meta.
    Every slot runs its active model. The svm (8a), llm (8b), delta_mlp (Stage B3), vote (9), and
    meta (10a) slots dispatch to their active runners when non-stub; market_transformer (10b) runs
    during exec_place. Returns the meta slot's (s, c)."""
    ensure_stubs(conn)
    for slot in SLOT_NAMES:
        a = registry.active(conn, slot)
        if slot not in (
            "svm",
            "llm",
            "delta_mlp",
            *VOTE_SLOTS,
            "meta",
            "market_transformer",
        ) and a != (
            stub_name(slot),
            STUB_VERSION,
        ):
            raise NotImplementedError(f"slot {slot}: active model {a} has no runner yet")
    from qt.news import quota

    nc = settings.config.models.news
    svm = registry.active(conn, "svm")
    ids = quota.candidates(conn, asof, nc.window_hours)
    if svm == (stub_name("svm"), STUB_VERSION):
        svm_stub(conn, ids)
    else:
        from qt.models.svm.job import score

        score(conn, settings, svm[0], svm[1], ids)
    selected = quota.select(conn, asof, nc.window_hours, nc.quota_per_day, *svm)
    llm = registry.active(conn, "llm")
    if llm != (stub_name("llm"), STUB_VERSION):
        from qt.models.llm.infer import score_day

        score_day(conn, settings, llm[0], llm[1], run_id, asof, selected)
        gc.collect()

    delta_mlp = registry.active(conn, "delta_mlp")
    if delta_mlp != (stub_name("delta_mlp"), STUB_VERSION):
        from qt.models.delta_mlp.job import score_day as score_delta_mlp

        score_delta_mlp(conn, settings, delta_mlp[0], delta_mlp[1], run_id, asof)
        gc.collect()

    def _accepts_panel(fn: object) -> bool:
        try:
            return "panel" in inspect.signature(fn).parameters  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False

    # Phase 9 per-slot vote dispatch (D-085 (b)): active trained slots run their runner;
    # remaining slots write their prior stub. Build ONE compact live VotePanel from Postgres
    # after llm/delta_mlp finish writing today's adjusted features and share it across votes + meta.
    active_votes = {slot: registry.active(conn, slot) for slot in VOTE_SLOTS}
    meta = registry.active(conn, "meta")
    vote_runners: dict[str, object] = {}
    if any(v != (stub_name(s), STUB_VERSION) for s, v in active_votes.items()):
        from qt.models import votes as votes_pkg

        for slot, active_vote in active_votes.items():
            if active_vote == (stub_name(slot), STUB_VERSION):
                continue
            runner = votes_pkg.get_vote_runner(slot)
            if runner is None:
                try:
                    from qt.models.votes import job as _vote_job  # noqa: F401
                except ImportError:
                    pass
                runner = votes_pkg.get_vote_runner(slot)
            vote_runners[slot] = runner

    meta_score_day = None
    if meta != (stub_name("meta"), STUB_VERSION):
        from qt.models.meta.job import score_day as meta_score_day

    needs_live_panel = any(
        r is not None and _accepts_panel(r) for r in vote_runners.values()
    ) or (meta_score_day is not None and _accepts_panel(meta_score_day))

    live_panel = None
    if needs_live_panel:
        from qt.models.votes.data import build_live_vote_panel_from_db

        live_panel = build_live_vote_panel_from_db(conn, settings, asof)

    try:
        labs = market_labels(conn, settings, asof, settings.config.validation.holdout.start)
        for slot in VOTE_SLOTS:
            active_vote = active_votes[slot]
            if active_vote == (stub_name(slot), STUB_VERSION):
                vote_stub_slot(conn, slot, labs, run_id, asof)
            else:
                runner = vote_runners.get(slot)
                if live_panel is not None and runner is not None and _accepts_panel(runner):
                    runner(  # type: ignore[operator]
                        conn, settings, active_vote[0], active_vote[1], run_id, asof,
                        panel=live_panel,
                    )
                else:
                    from qt.models.votes import score_vote_slot

                    score_vote_slot(
                        conn, settings, slot, active_vote[0], active_vote[1], run_id, asof
                    )
        del labs
        gc.collect()

        conn.execute("UPDATE runs SET model_versions = %s WHERE run_id = %s",
                     (json.dumps(active_versions(conn)), run_id))  # fmt: skip
        if meta == (stub_name("meta"), STUB_VERSION):
            return meta_stub(conn, run_id, asof, baseline_scores)
        assert meta_score_day is not None
        if live_panel is not None and _accepts_panel(meta_score_day):
            out = meta_score_day(conn, settings, meta[0], meta[1], run_id, asof, panel=live_panel)
        else:
            out = meta_score_day(conn, settings, meta[0], meta[1], run_id, asof)
        gc.collect()
        return out
    finally:
        del live_panel
        gc.collect()
