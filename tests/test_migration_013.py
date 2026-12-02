from datetime import UTC, datetime

import psycopg
import pytest

pytestmark = pytest.mark.db

T0 = datetime(2026, 11, 24, 23, 0, tzinfo=UTC)
# table -> a harmless UPDATE statement that must be blocked
APPEND_ONLY = {
    "model_registry": "UPDATE model_registry SET slot = 'x'",
    "model_activation": "UPDATE model_activation SET note = 'x'",
    "model_votes": "UPDATE model_votes SET vote = 0.9",
    "meta_scores": "UPDATE meta_scores SET score = 1",
    "article_relevance": "UPDATE article_relevance SET p_relevant = 0.1",
}


# Postgres refuses a lone TRUNCATE of a referenced table before the trigger runs.
TRUNC = {"model_registry": "TRUNCATE model_registry, model_activation, model_votes, article_digest"}


def _reg(c, name="stub", version=1):
    c.execute("INSERT INTO model_registry (name, version, slot, config, pins) "
              "VALUES (%s, %s, 'vote', '{}', '{}')", (name, version))


def _vote(c, kind="live", run_id="r1", fold_id=None, market="equity", p_up=0.3, vote=0.5):
    c.execute(
        "INSERT INTO model_votes (kind, run_id, fold_id, asof, model, version, market, "
        "p_up, p_flat, p_down, vote) VALUES (%s, %s, %s, %s, 'stub', 1, %s, %s, 0.3, 0.4, %s)",
        (kind, run_id, fold_id, T0, market, p_up, vote))


def _asset(c):
    return c.execute(
        "INSERT INTO assets (ticker, asset_class) VALUES ('SPY', 'etf') RETURNING asset_id"
    ).fetchone()[0]


def _seed(c):
    """One row in every append-only table."""
    _reg(c)
    aid = _asset(c)
    c.execute("INSERT INTO model_activation (slot, name, version) VALUES ('vote', 'stub', 1)")
    _vote(c)
    c.execute("INSERT INTO meta_scores (run_id, asset_id, asof, model, version, score) "
              "VALUES ('r1', %s, %s, 'stub', 1, 0.5)", (aid, T0))
    art = c.execute(
        "INSERT INTO articles (url, url_hash, source, released_at) "
        "VALUES ('http://x', 'h1', 's', %s) RETURNING article_id", (T0,)).fetchone()[0]
    c.execute("INSERT INTO article_relevance (article_id, model, version, p_relevant) "
              "VALUES (%s, 'stub', 1, 0.9)", (art,))


def test_tables_exist(db_conn):
    for t in APPEND_ONLY:
        assert db_conn.execute("SELECT to_regclass(%s)", (t,)).fetchone()[0] is not None


def test_append_only(db_conn):
    _seed(db_conn)
    for table, upd in APPEND_ONLY.items():
        for stmt in (upd, f"DELETE FROM {table}", TRUNC.get(table, f"TRUNCATE {table}")):
            with pytest.raises(psycopg.errors.InsufficientPrivilege, match="append-only"):
                db_conn.execute(stmt)
        assert db_conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 1


def test_kind_checks(db_conn):
    _reg(db_conn)
    for kw in ({"kind": "live", "run_id": None}, {"kind": "oof", "run_id": None, "fold_id": None},
               {"kind": "bogus"}, {"market": "fx"}, {"p_up": 1.5}, {"vote": -0.1}):
        with pytest.raises(psycopg.errors.CheckViolation):
            with db_conn.transaction():
                _vote(db_conn, **kw)
    _vote(db_conn, kind="oof", run_id=None, fold_id=0)


def test_unique_indexes(db_conn):
    _reg(db_conn)
    _vote(db_conn)
    with pytest.raises(psycopg.errors.UniqueViolation):
        with db_conn.transaction():
            _vote(db_conn)
    _vote(db_conn, market="crypto")
    _vote(db_conn, kind="oof", run_id=None, fold_id=0)
    with pytest.raises(psycopg.errors.UniqueViolation):
        with db_conn.transaction():
            _vote(db_conn, kind="oof", run_id=None, fold_id=0)
    _vote(db_conn, kind="oof", run_id=None, fold_id=1)


def test_votes_fk(db_conn):
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        _vote(db_conn)


def test_meta_scores_two_models_and_nan(db_conn):
    aid = _asset(db_conn)
    for m in ("a", "b"):
        db_conn.execute(
            "INSERT INTO meta_scores (run_id, asset_id, asof, model, version, conviction) "
            "VALUES ('r1', %s, %s, %s, 1, 'NaN')", (aid, T0, m))
    rows = db_conn.execute("SELECT conviction FROM meta_scores").fetchall()
    assert len(rows) == 2 and all(r[0] != r[0] for r in rows)
    with pytest.raises(psycopg.errors.UniqueViolation):
        db_conn.execute("INSERT INTO meta_scores (run_id, asset_id, asof, model, version) "
                        "VALUES ('r1', %s, %s, 'a', 1)", (aid, T0))
