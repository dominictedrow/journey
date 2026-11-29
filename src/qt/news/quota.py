"""Daily news quota for the LLM slot (component doc 07 §5, D-068).

At decision time T, the candidates are the articles first seen in the ``window_hours`` up to T
(``released_at`` in (T - window, T], point-in-time). Duplicates (``near_dup_of`` set: exact title or
SimHash near-dup) go first. The rest are ranked by the SVM slot's P(relevant), highest first,
ties broken by the earliest ``released_at``, and the top ``quota_per_day`` are kept. An article the
SVM model hasn't scored ranks last.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import psycopg


def candidates(conn: psycopg.Connection, t: datetime, window_hours: int) -> list[int]:
    """Non-duplicate article ids first seen in (t - window, t]."""
    rows = conn.execute("SELECT article_id FROM articles WHERE released_at > %s AND "
                        "released_at <= %s AND near_dup_of IS NULL ORDER BY article_id",
                        (t - timedelta(hours=window_hours), t)).fetchall()  # fmt: skip
    return [r[0] for r in rows]


def select(conn: psycopg.Connection, t: datetime, window_hours: int, quota: int,
           svm_model: str, svm_version: int) -> list[int]:  # fmt: skip
    """The article ids that go to the LLM slot at ``t``, best first."""
    rows = conn.execute(
        "SELECT a.article_id FROM articles a LEFT JOIN article_relevance r "
        "ON r.article_id = a.article_id AND r.model = %s AND r.version = %s "
        "WHERE a.released_at > %s AND a.released_at <= %s AND a.near_dup_of IS NULL "
        "ORDER BY r.p_relevant DESC NULLS LAST, a.released_at, a.article_id LIMIT %s",
        (svm_model, svm_version, t - timedelta(hours=window_hours), t, quota),
    ).fetchall()
    return [r[0] for r in rows]
