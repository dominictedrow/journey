from datetime import UTC, datetime

import psycopg
import pytest

pytestmark = pytest.mark.db

T0 = datetime(2026, 11, 24, 23, 0, tzinfo=UTC)


def _setup(c) -> int:
    c.execute("INSERT INTO model_registry (name, version, slot, config, pins) "
              "VALUES ('llm', 1, 'llm', '{}', '{}')")  # fmt: skip
    return c.execute("INSERT INTO articles (url, url_hash, source, released_at) "
                     "VALUES ('http://x', 'h1', 's', %s) RETURNING article_id", (T0,)).fetchone()[0]


def _digest(c, aid, sentiment=0.2, model="llm"):
    c.execute("INSERT INTO article_digest (article_id, model, version, tickers, keywords, "
              "sentiment, event_type) VALUES (%s, %s, 1, '{AAPL}', '{beat estimates}', %s, "
              "'earnings')",
              (aid, model, sentiment))  # fmt: skip


def test_insert_and_read(db_conn):
    aid = _setup(db_conn)
    _digest(db_conn, aid)
    row = db_conn.execute("SELECT tickers, keywords, sentiment, event_type FROM article_digest"
                          ).fetchone()  # fmt: skip
    assert row == (["AAPL"], ["beat estimates"], 0.2, "earnings")


@pytest.mark.parametrize("stmt", ["UPDATE article_digest SET sentiment = 0.1",
                                  "DELETE FROM article_digest", "TRUNCATE article_digest"])
def test_append_only(db_conn, stmt):
    _digest(db_conn, _setup(db_conn))
    with pytest.raises(psycopg.errors.InsufficientPrivilege, match="append-only"):
        db_conn.execute(stmt)


def test_checks(db_conn):
    aid = _setup(db_conn)
    with pytest.raises(psycopg.errors.CheckViolation):
        _digest(db_conn, aid, sentiment=1.5)
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        _digest(db_conn, aid, model="unregistered")
    _digest(db_conn, aid)
    with pytest.raises(psycopg.errors.UniqueViolation):
        _digest(db_conn, aid)
