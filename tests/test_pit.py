"""Unit tests for chunked column-wise ``qt.db.pit.frame_asof`` parity and edge cases."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

import pandas as pd
import pytest

from qt.db import pit


@dataclass(frozen=True)
class _ColDesc:
    name: str


class _FakeCursor:
    def __init__(self, columns: list[str], rows: list[tuple[Any, ...]]) -> None:
        self.description = [_ColDesc(c) for c in columns]
        self._rows = list(rows)
        self._pos = 0
        self.fetchmany_sizes: list[int] = []

    def fetchmany(self, size: int = 1) -> list[tuple[Any, ...]]:
        self.fetchmany_sizes.append(size)
        if self._pos >= len(self._rows):
            return []
        end = min(self._pos + size, len(self._rows))
        batch = self._rows[self._pos : end]
        self._pos = end
        return batch

    def fetchall(self) -> list[tuple[Any, ...]]:
        batch = self._rows[self._pos :]
        self._pos = len(self._rows)
        return batch


class _FakeConn:
    def __init__(self, columns: list[str], rows: list[tuple[Any, ...]]) -> None:
        self._columns = columns
        self._rows = rows
        self.last_cursor: _FakeCursor | None = None
        self.queries: list[tuple[Any, list[Any]]] = []

    def execute(self, query: Any, params: list[Any]) -> _FakeCursor:
        self.queries.append((query, list(params)))
        cur = _FakeCursor(self._columns, self._rows)
        self.last_cursor = cur
        return cur


def test_frame_asof_empty_preserves_columns() -> None:
    cols = ["asset_id", "fiscal_period", "metric", "value", "unit", "accession", "released_at"]
    conn = _FakeConn(cols, [])
    asof = datetime(2026, 12, 21, 23, 0, tzinfo=UTC)

    got = pit.frame_asof(conn, "raw_fundamentals", asof, columns=cols, chunk_size=3)
    expected = pd.DataFrame([], columns=cols)

    assert got.empty
    assert list(got.columns) == cols
    pd.testing.assert_frame_equal(got, expected, check_dtype=True)
    assert conn.last_cursor is not None
    assert conn.last_cursor.fetchmany_sizes == [3]


def test_frame_asof_multichunk_parity_with_mixed_types() -> None:
    cols = ["asset_id", "period", "value", "decimal_val", "metric", "payload", "released_at"]
    t0 = datetime(2026, 1, 15, 21, 0, tzinfo=UTC)
    rows: list[tuple[Any, ...]] = [
        (
            100 + (i % 4),
            date(2025, (i % 12) + 1, 1),
            None if i % 5 == 0 else float(i) * 1.25,
            Decimal(f"{i}.50"),
            None if i == 7 else f"tag_{i}",
            {"idx": i, "tags": [i, i + 1]},
            t0,
        )
        for i in range(11)
    ]
    conn = _FakeConn(cols, rows)

    got = pit.frame_asof(
        conn,
        "raw_fundamentals",
        t0,
        where={"unit": "USD"},
        where_in={"asset_id": [100, 101, 102, 103]},
        where_gte={"released_at": datetime(2022, 1, 1, tzinfo=UTC)},
        columns=cols,
        chunk_size=3,
    )
    expected = pd.DataFrame(rows, columns=cols)

    assert conn.last_cursor is not None
    # 11 rows in chunks of 3 -> batches of 3, 3, 3, 2, then [] (5 calls)
    assert len(conn.last_cursor.fetchmany_sizes) == 5
    pd.testing.assert_frame_equal(got, expected, check_dtype=True, check_exact=True)


def test_frame_asof_rejects_naive_asof_and_unknown_table() -> None:
    conn = _FakeConn(["a"], [])
    with pytest.raises(ValueError, match="point-in-time table"):
        pit.frame_asof(conn, "not_a_pit_table", datetime(2026, 1, 1, tzinfo=UTC))
    with pytest.raises(ValueError, match="timezone-aware"):
        pit.frame_asof(conn, "raw_prices", datetime(2026, 1, 1))
