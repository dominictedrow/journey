"""Offline unit and integration tests for dt.orchestrator.live_session RTH daemon."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pandas as pd
import pytest

from dt.collect.alpaca_sip_iex import AlpacaSipCollector, IexL1StreamParser
from dt.collect.yahoo_intraday import YahooIntradayPoller
from dt.common.calendar import ET, IntradaySessionCalendar
from dt.common.config import ALPACA_PAPER_BASE_URL, DtSettings, load_settings
from dt.common.paths import dt_path
from dt.common.schemas import OrderMode, OrderTicket
from dt.execution.alpaca_paper import (
    AlpacaPaperExecutionClient,
    AlpacaPaperOrderPort,
    BrokerRouteOutcome,
)
from dt.execution.executor import PaperOrderExecutor
from dt.execution.scod_gate import FeedHealth
from dt.orchestrator.live_session import (
    LiveRthSessionDaemon,
    insert_equity_1m_bars,
    insert_futures_1m_bars,
    insert_l1_ticks,
    is_within_rth_window,
    record_paper_execution_audit,
    verify_isolated_paper_account,
)


def _isolated_test_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DtSettings:
    """Load DtSettings using synthetic PK paper test secrets without reading host .env files."""
    monkeypatch.setenv("ALPACA_API_KEY_ID", "PK_DT_UNIT_TEST_KEY")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "dt_unit_test_secret_value")
    empty_env = tmp_path / "nonexistent_unit_test.env"
    return load_settings(env_file=empty_env, prefer_local_env=False)


def _normalize_sql(query: Any) -> str:
    rendered = query.as_string(None) if hasattr(query, "as_string") else str(query)
    return " ".join(rendered.replace('"', "").split())


def _extract_outer_select_expr(clean_sql: str) -> str | None:
    if not clean_sql.lower().startswith("select "):
        return None
    body = clean_sql[7:]
    depth = 0
    in_quote = False
    lower_body = body.lower()
    for i, ch in enumerate(body):
        if ch == "'":
            in_quote = not in_quote
        elif not in_quote and ch == "(":
            depth += 1
        elif not in_quote and ch == ")":
            depth = max(0, depth - 1)
        elif (
            not in_quote
            and depth == 0
            and lower_body[i : i + 6] == " from "
        ):
            return body[:i].strip()
    return None


def _parse_iso_utc(raw: str) -> datetime:
    cleaned = raw.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(cleaned)
    return parsed.astimezone(UTC) if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _split_sql_csv(expr: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    in_quote = False
    for ch in expr:
        if ch == "'":
            in_quote = not in_quote
            cur.append(ch)
        elif not in_quote and ch == "(":
            depth += 1
            cur.append(ch)
        elif not in_quote and ch == ")":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif not in_quote and depth == 0 and ch == ",":
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


class _FakeDbStore:
    """In-memory SQL-recording fake psycopg store for append-only dt.* tables and PM bridge."""

    def __init__(self) -> None:
        self.executed: list[tuple[str, Any]] = []
        self.tables: dict[str, list[dict[str, Any]]] = {
            "dt.raw_l1_ticks": [],
            "dt.raw_equity_1m": [],
            "dt.raw_futures_1m": [],
            "dt.paper_orders": [],
            "dt.paper_fills": [],
        }
        self._seen_keys: dict[str, set[tuple[Any, ...]]] = {
            "dt.raw_equity_1m": set(),
            "dt.raw_futures_1m": set(),
            "dt.paper_orders": set(),
        }
        self._next_order_id = 1
        self.commits = 0
        self.rollbacks = 0

    def connect(self, *_args: Any, **_kwargs: Any) -> _FakeConn:
        return _FakeConn(self, read_only=False)

    def connect_readonly(self, *_args: Any, **_kwargs: Any) -> _FakeConn:
        return _FakeConn(self, read_only=True)

    def _store_insert(self, clean_sql: str, params: Any) -> tuple[int, list[tuple[Any, ...]]]:
        m = re.match(
            r"INSERT\s+INTO\s+([A-Za-z0-9_.]+)\s*\(([^)]+)\)\s*VALUES\s*\((.+?)\)"
            r"(?:\s+ON\s+CONFLICT|\s+RETURNING|\s*;|\s*$)",
            clean_sql,
            flags=re.IGNORECASE,
        )
        if m is None:
            is_order = "insert into dt.paper_orders" in clean_sql.lower()
            if is_order:
                oid = self._next_order_id
                self._next_order_id += 1
                return 1, [(oid,)]
            return 1, []

        table = m.group(1).lower()
        cols = [c.strip().lower() for c in m.group(2).split(",")]
        val_tokens = _split_sql_csv(m.group(3))

        row: dict[str, Any] = {}
        if isinstance(params, Mapping):
            pos_iter = iter(())
            for col, tok in zip(cols, val_tokens, strict=False):
                nm = re.match(r"^%\(([^)]+)\)s$", tok)
                if nm is not None:
                    row[col] = params.get(nm.group(1))
                elif tok.startswith("'") and tok.endswith("'"):
                    row[col] = tok[1:-1]
                elif tok.lower() in ("true", "false"):
                    row[col] = tok.lower() == "true"
                elif tok.lower() == "null":
                    row[col] = None
                else:
                    row[col] = params.get(col)
        else:
            seq = list(params) if isinstance(params, (list, tuple)) else []
            pos_iter = iter(seq)
            for col, tok in zip(cols, val_tokens, strict=False):
                if "%s" in tok:
                    row[col] = next(pos_iter, None)
                elif tok.startswith("'") and tok.endswith("'"):
                    row[col] = tok[1:-1]
                elif tok.lower() in ("true", "false"):
                    row[col] = tok.lower() == "true"
                elif tok.lower() == "null":
                    row[col] = None
                else:
                    row[col] = None

        on_conflict_nothing = "on conflict" in clean_sql.lower() and "do nothing" in (
            clean_sql.lower()
        )
        if table == "dt.raw_equity_1m":
            key = (row.get("ticker"), row.get("ts"), row.get("source"))
            if on_conflict_nothing and key in self._seen_keys[table]:
                return 0, []
            self._seen_keys[table].add(key)
        elif table == "dt.raw_futures_1m":
            key = (
                row.get("symbol"),
                row.get("ts"),
                row.get("source"),
                bool(row.get("is_roll_adjusted", False)),
            )
            if on_conflict_nothing and key in self._seen_keys[table]:
                return 0, []
            self._seen_keys[table].add(key)
        elif table == "dt.paper_orders":
            cid_key = (row.get("client_order_id"),)
            if on_conflict_nothing and cid_key in self._seen_keys[table]:
                for existing in self.tables[table]:
                    if existing.get("client_order_id") == row.get("client_order_id"):
                        return 0, [(existing["order_id"],)]
            self._seen_keys[table].add(cid_key)
            oid = self._next_order_id
            self._next_order_id += 1
            row["order_id"] = oid
            self.tables.setdefault(table, []).append(row)
            return 1, [(oid,)]

        self.tables.setdefault(table, []).append(row)
        return 1, []

    def _run_select(
        self, clean_sql: str, params: Any
    ) -> tuple[list[tuple[Any, ...]], list[SimpleNamespace]]:
        low = clean_sql.lower()
        if low.strip().rstrip(";") == "select 1":
            return [(1,)], [SimpleNamespace(name="one")]

        target_tbl: str | None = None
        for tbl in ("dt.raw_equity_1m", "dt.raw_futures_1m", "dt.raw_l1_ticks"):
            if f"from {tbl}" in low:
                target_tbl = tbl
                break
        if target_tbl is None:
            return [], []

        outer_sel = _extract_outer_select_expr(clean_sql)
        if outer_sel is None:
            return [], []
        sel_expr = re.sub(r"^distinct\s+on\s*\([^)]*\)\s*", "", outer_sel, flags=re.I)
        raw_cols = _split_sql_csv(sel_expr)
        col_names: list[str] = []
        for rc in raw_cols:
            as_parts = re.split(r"\s+as\s+", rc.strip(), flags=re.I)
            leaf = as_parts[-1].strip().split(".")[-1].strip().lower()
            col_names.append(leaf)

        rows = list(self.tables.get(target_tbl, []))
        param_vals: list[Any] = []
        if isinstance(params, Mapping):
            param_vals = list(params.values())
        elif isinstance(params, (list, tuple)):
            param_vals = list(params)
        elif params is not None:
            param_vals = [params]

        dt_vals = [v.astimezone(UTC) for v in param_vals if isinstance(v, datetime)]
        if dt_vals and "released_at" in low:
            upper = max(dt_vals)
            rows = [
                r
                for r in rows
                if isinstance(r.get("released_at"), datetime)
                and r["released_at"].astimezone(UTC) <= upper
            ]
            if len(dt_vals) >= 2:
                lower = min(dt_vals)
                rows = [
                    r
                    for r in rows
                    if isinstance(r.get("ts", r.get("released_at")), datetime)
                    and r.get("ts", r["released_at"]).astimezone(UTC) >= lower
                ]

        sym_col = "ticker" if target_tbl == "dt.raw_equity_1m" else "symbol"
        known_syms = {str(r.get(sym_col, "")) for r in rows}
        sym_filter: set[str] | None = None
        for v in param_vals:
            if isinstance(v, (list, tuple, set)) and v and all(isinstance(x, str) for x in v):
                sym_filter = {str(x) for x in v}
                break
            if isinstance(v, str) and v in known_syms:
                sym_filter = {v}
                break
        if sym_filter is not None:
            rows = [r for r in rows if str(r.get(sym_col, "")) in sym_filter]

        desc_order = bool(re.search(r"order\s+by\s+[^;]*\bdesc\b", low))
        rows.sort(
            key=lambda r: r.get("ts") or r.get("released_at") or datetime.min.replace(tzinfo=UTC),
            reverse=desc_order,
        )
        m_lim = re.search(r"\blimit\s+(\d+)", low)
        if m_lim is not None:
            rows = rows[: int(m_lim.group(1))]
        else:
            for v in param_vals:
                if isinstance(v, int) and not isinstance(v, bool) and "limit" in low and v > 0:
                    rows = rows[:v]
                    break

        tuples = [tuple(r.get(c) for c in col_names) for r in rows]
        descr = [SimpleNamespace(name=c) for c in col_names]
        return tuples, descr


class _FakeCursor:
    def __init__(self, store: _FakeDbStore, *, read_only: bool = False) -> None:
        self._store = store
        self._read_only = read_only
        self._current: list[tuple[Any, ...]] = []
        self.description: list[SimpleNamespace] | None = None
        self.rowcount: int = 0

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def execute(self, query: Any, params: Any = None) -> _FakeCursor:
        clean = _normalize_sql(query)
        self._store.executed.append((clean, params))
        low = clean.lower()
        if low.startswith("insert into"):
            if self._read_only:
                raise PermissionError("Write attempted on read-only connection")
            rc, ret = self._store._store_insert(clean, params)
            self.rowcount = rc
            self._current = ret
            self.description = [SimpleNamespace(name="order_id")] if ret else None
        elif low.startswith(("select", "with")):
            rows, descr = self._store._run_select(clean, params)
            self._current = rows
            self.rowcount = len(rows)
            self.description = descr
        else:
            self._current = []
            self.rowcount = 0
            self.description = None
        return self

    def executemany(self, query: Any, params_seq: Iterable[Any]) -> _FakeCursor:
        clean = _normalize_sql(query)
        batch = list(params_seq)
        self._store.executed.append((clean, batch))
        if self._read_only and clean.lower().startswith("insert into"):
            raise PermissionError("Write attempted on read-only connection")
        total = 0
        last_ret: list[tuple[Any, ...]] = []
        for item in batch:
            rc, ret = self._store._store_insert(clean, item)
            total += rc
            if ret:
                last_ret = ret
        self.rowcount = total
        self._current = last_ret
        return self

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._current[0] if self._current else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._current)


class _FakeConn:
    def __init__(self, store: _FakeDbStore, *, read_only: bool = False) -> None:
        self._store = store
        self._read_only = read_only
        self.closed = False

    def __enter__(self) -> _FakeConn:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def cursor(self, *_args: Any, **_kwargs: Any) -> _FakeCursor:
        return _FakeCursor(self._store, read_only=self._read_only)

    def commit(self) -> None:
        self._store.commits += 1

    def rollback(self) -> None:
        self._store.rollbacks += 1

    def close(self) -> None:
        self.closed = True


class _FakeAlpacaBroker:
    """Deterministic test double implementing AlpacaPaperOrderPort + verify_paper_account."""

    def __init__(
        self,
        account_number: str = "PA3A190001",
        *,
        equity: str = "1000.00",
        buying_power: str = "1000.00",
        status: str = "ACTIVE",
    ) -> None:
        self.base_url = ALPACA_PAPER_BASE_URL
        self.account_payload: dict[str, Any] = {
            "account_number": account_number,
            "equity": equity,
            "buying_power": buying_power,
            "cash": equity,
            "status": status,
            "shorting_enabled": False,
        }
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def verify_paper_account(self) -> dict[str, Any]:
        return dict(self.account_payload)

    def get_account(self) -> dict[str, Any]:
        return dict(self.account_payload)

    def close(self) -> None:
        self.closed = True

    def sync_target_ticket(
        self,
        ticket: OrderTicket,
        *,
        target_signed_units: int,
        unit_shares: float,
        market_price: float,
        tick_size: float,
        inverse_etf_symbol: str = "SH",
        inverse_etf_price: float | None = None,
    ) -> BrokerRouteOutcome:
        call = {
            "ticket": ticket,
            "target_signed_units": target_signed_units,
            "unit_shares": unit_shares,
            "market_price": market_price,
            "tick_size": tick_size,
            "inverse_etf_symbol": inverse_etf_symbol,
            "inverse_etf_price": inverse_etf_price,
        }
        self.calls.append(call)

        if ticket.mode == OrderMode.HOLD:
            return BrokerRouteOutcome(None, None, None, None, None, "hold_noop")
        if ticket.mode == OrderMode.FLATTEN or target_signed_units == 0:
            return BrokerRouteOutcome(
                "SPY",
                f"ord-flat-{len(self.calls)}",
                f"dt-spy-sell-flat{len(self.calls):04d}",
                "sell",
                Decimal("0.60"),
                "flattened",
            )
        if target_signed_units > 0:
            qty = Decimal(str(round(target_signed_units * unit_shares, 6)))
            return BrokerRouteOutcome(
                "SPY",
                f"ord-buy-{len(self.calls)}",
                f"dt-spy-buy-{len(self.calls):04d}",
                "buy",
                qty,
                "routed_spy",
            )
        return BrokerRouteOutcome(
            inverse_etf_symbol,
            f"ord-sh-{len(self.calls)}",
            f"dt-sh-buy-{len(self.calls):04d}",
            "buy",
            Decimal("30.50"),
            "routed_inverse_etf",
        )


def test_prefer_local_env_overrides_ambient_v1_alpaca_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALPACA_API_KEY_ID", "PK_AMBIENT_V1_KEY")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "ambient_v1_secret")

    tmp_env = tmp_path / ".env"
    tmp_env.write_text(
        "ALPACA_API_KEY_ID=PK_LOCAL_DT_KEY\nALPACA_API_SECRET_KEY=local_dt_secret\n",
        encoding="utf-8",
    )

    # Without prefer_local_env, ambient shell environment takes precedence
    ambient_settings = load_settings(env_file=tmp_env, prefer_local_env=False)
    assert ambient_settings.secrets.alpaca_api_key_id is not None
    assert ambient_settings.secrets.alpaca_api_key_id.get_secret_value() == "PK_AMBIENT_V1_KEY"

    # With prefer_local_env=True, day_trader's local .env overrides ambient v1/v2 keys
    settings = load_settings(env_file=tmp_env, prefer_local_env=True)
    assert settings.secrets.alpaca_api_key_id is not None
    assert settings.secrets.alpaca_api_key_id.get_secret_value() == "PK_LOCAL_DT_KEY"
    assert settings.secrets.alpaca_api_secret_key is not None
    assert settings.secrets.alpaca_api_secret_key.get_secret_value() == "local_dt_secret"


def test_verify_isolated_paper_account_blocks_v1_v2_and_live_accounts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _isolated_test_settings(tmp_path, monkeypatch)

    # Isolated day_trader $1,000 paper account PA3A19... passes verification
    ok_broker = _FakeAlpacaBroker(
        account_number="PA3A190001",
        equity="1000.00",
        buying_power="1000.00",
        status="ACTIVE",
    )
    assert isinstance(ok_broker, AlpacaPaperOrderPort)
    acct = verify_isolated_paper_account(settings, broker_client=ok_broker)
    assert acct["account_number"] == "PA3A190001"
    assert float(acct["equity"]) == pytest.approx(1000.0)

    # v1 paper account prefix (PA3BKC*), v2 paper account prefix (PA3BRJ*), and non-PA live account
    for forbidden_acct in ("PA3BKC9999", "PA3BRJ9999", "LIVE12345"):
        bad_broker = _FakeAlpacaBroker(
            account_number=forbidden_acct,
            equity="1000.00",
            buying_power="1000.00",
            status="ACTIVE",
        )
        with pytest.raises(PermissionError):
            verify_isolated_paper_account(settings, broker_client=bad_broker)

    # Also verify via real AlpacaPaperExecutionClient + httpx.MockTransport returning v1 prefix
    mock_http = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "account_number": "PA3BKC9999",
                    "equity": "100000.00",
                    "buying_power": "200000.00",
                    "status": "ACTIVE",
                },
            )
        )
    )
    real_client = AlpacaPaperExecutionClient(
        "PK_DT_UNIT_TEST_KEY",
        "dt_unit_test_secret_value",
        http_client=mock_http,
    )
    with pytest.raises(PermissionError):
        verify_isolated_paper_account(settings, broker_client=real_client)


def test_is_within_rth_window_regular_early_close_and_holiday() -> None:
    cal = IntradaySessionCalendar()

    def _check_et(y: int, m: int, d: int, hh: int, mm: int) -> bool:
        ts_utc = datetime(y, m, d, hh, mm, tzinfo=ET).astimezone(UTC)
        return is_within_rth_window(
            cal,
            ts_utc,
            warmup_start_et="09:25",
            shutdown_delay_min=1,
        )

    # Regular XNYS session (Wednesday 2026-12-23, closes 16:00 ET)
    assert _check_et(2026, 12, 23, 9, 24) is False
    assert _check_et(2026, 12, 23, 9, 25) is True
    assert _check_et(2026, 12, 23, 15, 55) is True
    assert _check_et(2026, 12, 23, 16, 1) is True
    assert _check_et(2026, 12, 23, 16, 5) is False

    # Early-close XNYS session (Black Friday 2026-11-27, closes 13:00 ET)
    assert _check_et(2026, 11, 27, 12, 55) is True
    assert _check_et(2026, 11, 27, 13, 1) is True
    assert _check_et(2026, 11, 27, 14, 0) is False

    # Thanksgiving holiday (2026-11-26) and Saturday (2026-12-26)
    assert _check_et(2026, 11, 26, 11, 0) is False
    assert _check_et(2026, 12, 26, 11, 0) is False


def test_alpaca_collector_iex_feed_allows_realtime_closed_1m_bars_while_sip_clamps_16m(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _isolated_test_settings(tmp_path, monkeypatch)
    now_utc = datetime(2026, 12, 23, 15, 0, 0, tzinfo=UTC)
    start_utc = now_utc - timedelta(minutes=30)
    seen_params: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_params.append(dict(request.url.params))
        body = {
            "bars": {
                "SPY": [
                    # Closes at 14:44:00Z == now_utc - 16m (valid for both SIP and IEX)
                    {
                        "t": "2026-12-23T14:43:00Z",
                        "o": 584.80,
                        "h": 584.95,
                        "l": 584.75,
                        "c": 584.90,
                        "v": 12000,
                        "vw": 584.86,
                        "n": 140,
                    },
                    # Closes at 15:00:00Z == now_utc (realtime closed bar: IEX ok, SIP clamped)
                    {
                        "t": "2026-12-23T14:59:00Z",
                        "o": 584.95,
                        "h": 585.05,
                        "l": 584.90,
                        "c": 585.00,
                        "v": 15000,
                        "vw": 584.99,
                        "n": 175,
                    },
                    # Closes at 15:01:00Z > now_utc (incomplete bar: must ALWAYS be dropped!)
                    {
                        "t": "2026-12-23T15:00:00Z",
                        "o": 585.00,
                        "h": 585.10,
                        "l": 584.98,
                        "c": 585.04,
                        "v": 2100,
                        "vw": 585.02,
                        "n": 30,
                    },
                ]
            },
            "next_page_token": None,
        }
        return httpx.Response(200, json=body)

    transport = httpx.MockTransport(handler)
    with AlpacaSipCollector(settings=settings, transport=transport) as collector:
        df_iex = collector.fetch_bars_1m(
            ["SPY"],
            start_utc=start_utc,
            end_utc=now_utc + timedelta(minutes=1),
            now_utc=now_utc,
            feed="iex",
        )
        df_sip = collector.fetch_bars_1m(
            ["SPY"],
            start_utc=start_utc,
            end_utc=now_utc,
            now_utc=now_utc,
            feed="sip",
        )

    assert seen_params[0]["feed"] == "iex"
    assert seen_params[0]["end"] == "2026-12-23T15:00:00Z"
    assert len(df_iex) == 2
    assert (df_iex["source"] == "alpaca_iex").all()
    assert df_iex["released_at"].max() == pd.Timestamp(now_utc)
    assert (df_iex["released_at"] <= pd.Timestamp(now_utc)).all()

    assert seen_params[1]["feed"] == "sip"
    assert seen_params[1]["end"] == "2026-12-23T14:44:00Z"
    assert len(df_sip) == 1
    assert (df_sip["source"] == "alpaca_sip").all()
    assert df_sip["released_at"].max() == pd.Timestamp(now_utc - timedelta(minutes=16))


def test_append_only_db_inserts_l1_ticks_bars_and_paper_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _isolated_test_settings(tmp_path, monkeypatch)
    store = _FakeDbStore()
    conn = store.connect()

    # 1. insert_l1_ticks with parsed IexL1StreamParser quote + trade events
    parser = IexL1StreamParser()
    t0 = datetime(2026, 12, 23, 15, 0, 0, tzinfo=UTC)
    quote_events = parser.parse_message(
        {
            "T": "q",
            "S": "SPY",
            "bp": 585.00,
            "bs": 100,
            "ap": 585.01,
            "as": 120,
            "t": t0.isoformat(),
        },
        receipt_utc=t0 + timedelta(milliseconds=10),
    )
    trade_events = parser.parse_message(
        {
            "T": "t",
            "S": "SPY",
            "p": 585.01,
            "s": 30,
            "t": t0.isoformat(),
        },
        receipt_utc=t0 + timedelta(milliseconds=25),
    )
    all_events = [*quote_events, *trade_events]
    assert len(all_events) == 3

    assert insert_l1_ticks(conn, []) == 0
    inserted_ticks = insert_l1_ticks(conn, all_events, source="alpaca_iex_ws")
    assert inserted_ticks == 3
    assert any(
        "insert into dt.raw_l1_ticks" in sql.lower() for sql, _ in store.executed
    )

    # 2. insert_equity_1m_bars & insert_futures_1m_bars with ON CONFLICT ... DO NOTHING
    eq_df = pd.DataFrame(
        [
            {
                "ticker": "SPY",
                "ts": t0 - timedelta(minutes=1),
                "open": 584.90,
                "high": 585.05,
                "low": 584.85,
                "close": 585.00,
                "volume": 14000.0,
                "vwap": 584.97,
                "trade_count": 165,
                "source": "alpaca_iex",
                "released_at": t0,
            }
        ]
    )
    fut_df = pd.DataFrame(
        [
            {
                "symbol": "ES=F",
                "ts": t0 - timedelta(minutes=1),
                "open": 6049.50,
                "high": 6050.75,
                "low": 6049.25,
                "close": 6050.25,
                "volume": 2400.0,
                "vwap": 6050.17,
                "source": "yahoo_1m",
                "is_roll_adjusted": False,
                "released_at": t0,
            }
        ]
    )
    n_eq = insert_equity_1m_bars(conn, eq_df)
    n_fut = insert_futures_1m_bars(conn, fut_df)
    assert n_eq == 1
    assert n_fut == 1

    eq_sqls = [
        sql.lower() for sql, _ in store.executed if "insert into dt.raw_equity_1m" in sql.lower()
    ]
    fut_sqls = [
        sql.lower() for sql, _ in store.executed if "insert into dt.raw_futures_1m" in sql.lower()
    ]
    assert eq_sqls and all("on conflict" in s and "do nothing" in s for s in eq_sqls)
    assert fut_sqls and all("on conflict" in s and "do nothing" in s for s in fut_sqls)

    # 3. record_paper_execution_audit: skip flat HOLD -> HOLD, write orders + fills on trade/flatten
    executor = PaperOrderExecutor.from_settings(
        settings,
        api_key_id="PK_DT_UNIT_TEST_KEY",
        account_id="PA3A190001",
    )
    ts_mid = datetime(2026, 12, 23, 10, 30, tzinfo=ET).astimezone(UTC)

    # Pure flat HOLD -> HOLD returns None and performs zero paper_orders/paper_fills writes
    rec_hold, _ = executor.process_ticket(
        OrderTicket(
            decision_ts_utc=ts_mid,
            symbol="SPY",
            mode=OrderMode.HOLD,
            contracts=0,
            limit_offset_ticks=0,
            bracket_idx=0,
            stop_ticks=15,
            target_ticks=25,
        ),
        FeedHealth(quote_age_s=1.0, bar_age_s=1.0),
        market_price=585.00,
    )
    exec_count_before = len(store.executed)
    assert record_paper_execution_audit(conn, rec_hold) is None
    assert not any(
        "paper_orders" in sql.lower() or "paper_fills" in sql.lower()
        for sql, _ in store.executed[exec_count_before:]
    )

    # Marketable buy fill (0 -> +2) writes dt.paper_orders + dt.paper_fills
    rec_buy, _ = executor.process_ticket(
        OrderTicket(
            decision_ts_utc=ts_mid + timedelta(minutes=1),
            symbol="SPY",
            mode=OrderMode.MARKETABLE_LONG,
            contracts=2,
            limit_offset_ticks=0,
            bracket_idx=0,
            stop_ticks=15,
            target_ticks=25,
            expected_edge_usd=3.50,
        ),
        FeedHealth(quote_age_s=1.0, bar_age_s=1.0),
        market_price=585.00,
    )
    assert rec_buy.fill_price is not None
    oid_buy = record_paper_execution_audit(conn, rec_buy)
    assert oid_buy is not None and oid_buy >= 1

    # Flatten fill (+2 -> 0) also writes dt.paper_orders + dt.paper_fills
    ts_flat = datetime(2026, 12, 23, 15, 55, tzinfo=ET).astimezone(UTC)
    rec_flat, _ = executor.process_ticket(
        OrderTicket(
            decision_ts_utc=ts_flat,
            symbol="SPY",
            mode=OrderMode.FLATTEN,
            contracts=0,
            limit_offset_ticks=0,
            bracket_idx=0,
            stop_ticks=15,
            target_ticks=25,
        ),
        FeedHealth(quote_age_s=1.0, bar_age_s=1.0),
        market_price=585.30,
    )
    assert rec_flat.fill_price is not None
    oid_flat = record_paper_execution_audit(conn, rec_flat)
    assert oid_flat is not None and oid_flat > oid_buy

    order_inserts = [
        sql for sql, _ in store.executed if "insert into dt.paper_orders" in sql.lower()
    ]
    fill_inserts = [
        sql for sql, _ in store.executed if "insert into dt.paper_fills" in sql.lower()
    ]
    assert len(order_inserts) == 2
    assert len(fill_inserts) == 2
    assert not any(
        any(verb in sql.lower() for verb in ("update ", "delete ", "truncate "))
        for sql, _ in store.executed
    )


def test_live_rth_daemon_spy_price_scaling_exp032_checkpoint_and_1555_flatten(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _isolated_test_settings(tmp_path, monkeypatch)
    store = _FakeDbStore()
    fake_broker = _FakeAlpacaBroker(account_number="PA3A190001", equity="1000.00")

    etf_base_prices: dict[str, float] = {
        "SPY": 585.00,
        "SH": 11.50,
        "IVV": 586.00,
        "VOO": 537.00,
        "RSP": 178.00,
        "TLT": 92.00,
        "IEF": 95.00,
        "HYG": 78.50,
        "FXY": 61.20,
        "VIXY": 14.20,
    }
    yahoo_base_prices: dict[str, float] = {
        "ES=F": 6050.00,
        "MES=F": 6050.00,
        "ZN=F": 110.25,
        "ZT=F": 102.75,
        "6J=F": 0.00652,
        "^VIX": 15.80,
        "^VIX1D": 13.90,
        "^VIX9D": 14.90,
    }

    def alpaca_handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        syms = [s.strip().upper() for s in params.get("symbols", "SPY").split(",") if s.strip()]
        req_start = _parse_iso_utc(params["start"]).replace(second=0, microsecond=0)
        req_end = _parse_iso_utc(params["end"]).replace(second=0, microsecond=0)
        win_start = max(req_start, req_end - timedelta(minutes=165))

        bars_payload: dict[str, list[dict[str, Any]]] = {}
        n_mins = max(0, int((req_end - win_start).total_seconds() // 60))
        for s_idx, sym in enumerate(syms):
            base = etf_base_prices.get(sym, 150.0 + 3.0 * s_idx)
            sym_bars: list[dict[str, Any]] = []
            for m in range(n_mins):
                bar_start = win_start + timedelta(minutes=m)
                drift = 0.002 * ((m % 11) - 5)
                px = round(base + drift, 4)
                sym_bars.append(
                    {
                        "t": bar_start.isoformat().replace("+00:00", "Z"),
                        "o": round(px - 0.02, 4),
                        "h": round(px + 0.05, 4),
                        "l": round(px - 0.05, 4),
                        "c": px,
                        "v": 10000 + 50 * (m % 20),
                        "vw": px,
                        "n": 120,
                    }
                )
            bars_payload[sym] = sym_bars
        return httpx.Response(200, json={"bars": bars_payload, "next_page_token": None})

    # 06:30 ET -> >=210 warmup bars by 10:00 ET
    day_anchor = datetime(2026, 12, 23, 11, 30, tzinfo=UTC)
    yahoo_timestamps = [int((day_anchor + timedelta(minutes=m)).timestamp()) for m in range(575)]

    def yahoo_handler(request: httpx.Request) -> httpx.Response:
        from urllib.parse import unquote

        raw_sym = unquote(request.url.path.rsplit("/", 1)[-1])
        base = yahoo_base_prices.get(raw_sym, 6050.0)
        step = 0.00001 if base < 1.0 else 0.05
        closes = [base + step * ((i % 13) - 6) for i in range(len(yahoo_timestamps))]
        opens = [c - step * 0.5 for c in closes]
        highs = [c + step * 1.5 for c in closes]
        lows = [c - step * 1.5 for c in closes]
        vols = [2000 + 25 * (i % 15) for i in range(len(yahoo_timestamps))]
        body = {
            "chart": {
                "result": [
                    {
                        "timestamp": yahoo_timestamps,
                        "indicators": {
                            "quote": [
                                {
                                    "open": opens,
                                    "high": highs,
                                    "low": lows,
                                    "close": closes,
                                    "volume": vols,
                                }
                            ]
                        },
                    }
                ]
            }
        }
        return httpx.Response(200, json=body)

    sip_collector = AlpacaSipCollector(
        settings=settings,
        transport=httpx.MockTransport(alpaca_handler),
    )
    yahoo_poller = YahooIntradayPoller(
        settings=settings,
        transport=httpx.MockTransport(yahoo_handler),
    )

    exp032_dir = dt_path(settings.data.live_session.default_checkpoint_dir)
    ckpt_dir = exp032_dir if exp032_dir.exists() else None

    daemon = LiveRthSessionDaemon(
        settings=settings,
        checkpoint_dir=ckpt_dir,
        device="cpu",
        connect_fn=store.connect,
        readonly_connect_fn=store.connect_readonly,
        broker_client=fake_broker,
        sip_collector=sip_collector,
        yahoo_poller=yahoo_poller,
        enable_ws_stream=False,
    )

    # Verify models/exp032 checkpoint bundle loads cleanly when present (including 48-dim scod_gate)
    if (exp032_dir / "scod_gate.npz").exists():
        scod_gate = daemon.ensemble.executor.scod_gate
        assert scod_gate.is_fitted is True
        assert scod_gate._mean is not None
        assert scod_gate._mean.shape == (48,)

    # 1. Decision at 10:00 ET on regular session 2026-12-23
    ts_1000_et = datetime(2026, 12, 23, 10, 0, tzinfo=ET).astimezone(UTC)
    poll_counts = daemon.poll_and_persist_1m_bars(ts_1000_et)
    assert sum(poll_counts.values()) > 0

    parser = IexL1StreamParser()
    q_ts = ts_1000_et - timedelta(seconds=2)
    t_ts = ts_1000_et - timedelta(seconds=1)
    spy_l1_events = [
        *parser.parse_message(
            {
                "T": "q",
                "S": "SPY",
                "bp": 585.00,
                "bs": 150,
                "ap": 585.01,
                "as": 140,
                "t": q_ts.isoformat(),
            },
            receipt_utc=q_ts,
        ),
        *parser.parse_message(
            {
                "T": "t",
                "S": "SPY",
                "p": 585.01,
                "s": 40,
                "t": t_ts.isoformat(),
            },
            receipt_utc=t_ts,
        ),
    ]
    n_ingested = daemon.ingest_l1_events(spy_l1_events, flush_force=True)
    assert n_ingested == len(spy_l1_events)
    assert daemon.flush_pending_ticks() == 0

    res_1000 = daemon.run_1m_decision(ts_1000_et)
    mkt_px_1000 = float(res_1000["market_price"])
    assert 550.0 <= mkt_px_1000 <= 620.0
    assert mkt_px_1000 == pytest.approx(585.005, abs=2.5)
    assert mkt_px_1000 < 1000.0  # SPY $585 scale, NEVER 10x ES 5850 scale

    # 2. Simulate open 2-contract position & run 15:55 ET flat-by-close decision
    ts_1555_et = datetime(2026, 12, 23, 15, 55, tzinfo=ET).astimezone(UTC)
    sip_collector._last_req_mono = 0.0
    daemon.poll_and_persist_1m_bars(ts_1555_et)
    q_1555 = ts_1555_et - timedelta(seconds=1)
    daemon.ingest_l1_events(
        parser.parse_message(
            {
                "T": "q",
                "S": "SPY",
                "bp": 585.10,
                "bs": 120,
                "ap": 585.12,
                "as": 120,
                "t": q_1555.isoformat(),
            },
            receipt_utc=q_1555,
        ),
        flush_force=True,
    )

    daemon.ensemble.executor.position_contracts = 2
    daemon.ensemble.executor.avg_entry_price = 585.00
    calls_before_1555 = len(fake_broker.calls)

    res_1555 = daemon.run_1m_decision(ts_1555_et)
    assert res_1555["executed_mode"] == "FLATTEN"
    assert daemon.ensemble.executor.position_contracts == 0
    assert len(fake_broker.calls) > calls_before_1555
    flat_call = fake_broker.calls[-1]
    assert flat_call["ticket"].mode == OrderMode.FLATTEN or flat_call["target_signed_units"] == 0
    assert flat_call["target_signed_units"] == 0
    assert 550.0 <= float(flat_call["market_price"]) <= 620.0

    # Direct broker flatten helper also routes target_signed_units == 0 at SPY scale
    flat_outcome = daemon.enforce_broker_flatten(ts_1555_et, market_price=585.11)
    assert flat_outcome is not None
    assert fake_broker.calls[-1]["target_signed_units"] == 0

    # 3. Saturday session exits immediately outside RTH window with cycles_run == 0
    sat_res = daemon.run_session(
        now_fn=lambda: datetime(2026, 12, 26, 15, 0, tzinfo=UTC),
        poll_sleep_fn=lambda _s: None,
    )
    assert sat_res["status"] == "outside_rth_window"
    assert sat_res["cycles_run"] == 0

    # 4. Active RTH run_session(max_cycles=1) warms up from DB, runs 1 cycle, and flattens cleanly
    sip_collector._last_req_mono = 0.0
    rth_res = daemon.run_session(
        now_fn=lambda: datetime(2026, 12, 23, 15, 54, 55, tzinfo=ET).astimezone(UTC),
        max_cycles=1,
        poll_sleep_fn=lambda _s: None,
    )
    assert rth_res["status"] == "completed"
    assert rth_res["account_number"] == "PA3A190001"
    assert rth_res["cycles_run"] == 1
    assert rth_res["last_decision"] is not None
    assert 550.0 <= float(rth_res["last_decision"]["market_price"]) <= 620.0

    sip_collector.close()
    yahoo_poller.close()
