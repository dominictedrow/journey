"""API and regression tests for the Quant Pipeline Dashboard FastAPI backend."""

from __future__ import annotations

import math
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from qt.common import config
from qt.dashboard.app import create_app
from qt.dashboard.db import to_float
from qt.dashboard.ws import _read_complete_lines


class _ScriptedCursor:
    """Minimal scripted cursor returning queued result sets per execute()."""

    def __init__(self, responses: list[list[tuple]]):
        self._responses = list(responses)
        self._current: list[tuple] = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=None):
        self._current = self._responses.pop(0) if self._responses else []

    def fetchall(self):
        return list(self._current)

    def fetchone(self):
        return self._current[0] if self._current else None


class _ScriptedConn:
    def __init__(self, responses: list[list[tuple]]):
        self._cursor = _ScriptedCursor(responses)

    def cursor(self):
        return self._cursor

    def commit(self):
        pass

    def rollback(self):
        pass


def _client_with(responses: list[list[tuple]]) -> TestClient:
    settings = config.load(profile="paper")
    conn = _ScriptedConn(responses)

    @contextmanager
    def connect():
        yield conn

    app = create_app(settings=settings, connect=connect)
    return TestClient(app)


def test_to_float_rejects_nan_and_inf():
    assert to_float(float("nan"), 0.0) == 0.0
    assert to_float(float("inf"), -1.0) == -1.0
    assert to_float(float("-inf"), 2.5) == 2.5
    assert math.isfinite(to_float("NaN"))
    assert to_float("12.5") == 12.5


def test_portfolio_pnl_normalizes_spy_overlay():
    d1, d2 = date(2026, 11, 1), date(2026, 11, 2)
    client = _client_with(
        [
            # portfolio_daily
            [(d1, 100000.0, 20000.0, 0.0), (d2, 102000.0, 20000.0, -0.01)],
            # SPY raw_prices
            [(d1, 500.0), (d2, 505.0)],
        ]
    )
    res = client.get("/api/portfolio/pnl?range=ALL")
    assert res.status_code == 200
    body = res.json()
    assert body["benchmark"] == "SPY"
    assert len(body["series"]) == 2
    assert body["series"][0]["benchmark_value"] == 100000.0
    assert body["series"][1]["benchmark_value"] == 101000.0
    assert body["series"][1]["portfolio_return_pct"] == 2.0
    assert body["series"][1]["benchmark_return_pct"] == 1.0


def test_portfolio_pnl_empty_db_returns_200():
    client = _client_with([[]])
    res = client.get("/api/portfolio/pnl?range=1M")
    assert res.status_code == 200
    assert res.json()["series"] == []


def test_position_history_404_when_missing():
    client = _client_with([[]])
    res = client.get("/api/portfolio/position/999999/history")
    assert res.status_code == 404


def test_controls_toggle_and_command():
    ts = datetime(2026, 12, 9, 15, 0, tzinfo=UTC)
    client = _client_with([[("news_loop", False, "maintenance", ts)]])
    res = client.post("/api/controls/news_loop", json={"enabled": False, "reason": "maintenance"})
    assert res.status_code == 200
    assert res.json()["enabled"] is False
    assert res.json()["component"] == "news_loop"

    cmd_client = _client_with(
        [
            [("__all__", False, "paused via dashboard", ts)],
            [(7, "pause_all", ts, None)],
        ]
    )
    cmd_res = cmd_client.post("/api/controls/command", json={"command": "pause_all"})
    assert cmd_res.status_code == 200
    assert cmd_res.json()["command"] == "pause_all"

    bad_res = cmd_client.post("/api/controls/command", json={"command": "invalid_cmd"})
    assert bad_res.status_code == 422


def test_models_3d_returns_eight_models_and_handles_dict_l2_and_deactivated_slots():
    ts = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
    client = _client_with(
        [
            # model_activation: svm active, mlp deactivated (None), cnn1 stub
            [("svm", "svm_relevance", 1), ("mlp", None, None), ("cnn1", "stub_cnn1", 1)],
            [],  # svm
            [],  # llm article_digest
            [],  # model_votes
            [],  # regime
            [],  # meta_scores
            # raw_crypto_l2 with {"p", "s"} dicts (real crypto_l2.py schema)
            [
                (
                    "BTC/USD",
                    ts,
                    1.2,
                    0.3,
                    [{"p": 95000.0, "s": 12.5}, {"p": 94990.0, "s": 8.0}],
                    [{"p": 95010.0, "s": 10.0}],
                )
            ],
            [],  # polymarket
        ]
    )
    res = client.get("/api/models/3d")
    assert res.status_code == 200
    models = {m["id"]: m for m in res.json()["models"]}
    assert len(models) == 8
    assert models["svm"]["badge"] == "LIVE"
    assert models["mlp"]["badge"] == "OOF"
    assert models["cnn1"]["badge"] == "OOF"
    # Verify real L2 dict sizes produced non-zero bid/ask elevation and >=2 rows for 3D plane
    l2_surface = models["market_transformer_l2"]["surface"]
    assert len(l2_surface) >= 2
    l2_row = l2_surface[0]
    assert any(v > 0.3 for v in l2_row)
    assert any(v < -0.3 for v in l2_row)


def test_spa_path_traversal_blocked():
    client = _client_with([])
    for attack in ("/..%2F..%2F.env", "/../../.env", "/..%5C..%5C.env"):
        res = client.get(attack)
        # Must never serve .env contents
        assert "ALPACA_API_SECRET_KEY" not in res.text
        assert "POSTGRES_PASSWORD" not in res.text


def test_ws_read_complete_lines_waits_for_newline(tmp_path: Path):
    p = tmp_path / "qt_20261209.jsonl"
    p.write_text('{"level":"INFO","msg":"first"}\n{"level":"INFO","msg":"part', encoding="utf-8")
    batch, offset = _read_complete_lines(p, 0)
    assert len(batch) == 1
    assert batch[0]["msg"] == "first"
    # Complete the second line
    with p.open("a", encoding="utf-8") as fh:
        fh.write('ial"}\n')
    batch2, offset2 = _read_complete_lines(p, offset)
    assert len(batch2) == 1
    assert batch2[0]["msg"] == "partial"
    assert offset2 == p.stat().st_size


def test_cancelled_order_has_zero_pnl():
    ts = datetime(2026, 12, 9, 15, 0, tzinfo=UTC)
    client = _client_with(
        [
            # orders query: 1 cancelled order (filled_qty=0) and 1 filled buy order
            [
                (
                    "ord-1", 10, "AAPL", "Apple", "equity", "1", "buy",
                    10, 0, None, 200.0, "cancelled", ts, None, None,
                ),
                (
                    "ord-2", 10, "AAPL", "Apple", "equity", "1", "buy",
                    10, 10, 200.0, 200.0, "filled", ts, ts, 200.0,
                ),
            ],
            # _latest_prices
            [(10, 210.0)],
        ]
    )
    res = client.get("/api/portfolio/orders")
    assert res.status_code == 200
    orders = {o["order_id"]: o for o in res.json()["orders"]}
    assert orders["ord-1"]["pnl_usd"] == 0.0
    assert orders["ord-2"]["pnl_usd"] == 100.0


def test_health_models_includes_all_slot_names():
    client = _client_with([[], [], [], []])
    res = client.get("/api/health/models")
    assert res.status_code == 200
    slots = [m["slot"] for m in res.json()["models"]]
    assert slots == list(config.SLOT_NAMES)
    assert "delta_mlp" in slots


def test_controls_rejects_blank_component():
    client = _client_with([])
    res = client.post("/api/controls/%20%20", json={"enabled": False})
    assert res.status_code == 400
