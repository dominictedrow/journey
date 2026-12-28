"""PaperBroker: paper guards, Decimal wire format, idempotent submit, rejects, paging, quotes."""

import json
from datetime import UTC, datetime
from decimal import Decimal

import httpx
import pytest

from fakes_broker import FakeBroker
from qt.collect.http import HttpClient
from qt.common.config import ALPACA_PAPER_BASE_URL
from qt.execution.broker import BrokerReject, PaperBroker
from test_http import Recorder


def make(settings, responses, key="PKTEST"):
    rec = Recorder(responses)
    http = HttpClient(
        settings.config.collect.http, transport=httpx.MockTransport(rec),
        sleep=lambda s: None, rng=lambda: 0.0,
    )  # fmt: skip
    return PaperBroker(http, settings.config.collect.alpaca, key, "secret"), rec


def submit(b, **kw):
    args = dict(symbol="SPY", side="buy", qty=Decimal("1.5"), type="limit", tif="day",
                limit_price=Decimal("552.30"), client_order_id="qt-1-entry-1")  # fmt: skip
    return b.submit(**(args | kw))


def test_key_guard(settings):
    with pytest.raises(ValueError):
        make(settings, [], key="AKLIVE")


def test_pa_guard(settings):
    b, _ = make(settings, [httpx.Response(200, json={"account_number": "123"})])
    with pytest.raises(RuntimeError):
        b.verify_paper()
    b, _ = make(settings, [httpx.Response(200, json={"account_number": "PA1"})])
    assert b.verify_paper()["account_number"] == "PA1"


def test_base_url_fixed(settings):
    b, rec = make(settings, [httpx.Response(200, json={})])
    b.account()
    assert str(rec.calls[0].url).startswith(ALPACA_PAPER_BASE_URL)
    assert rec.calls[0].headers["APCA-API-KEY-ID"] == "PKTEST"
    with pytest.raises(TypeError):
        PaperBroker(b.http, b.cfg, "PKX", "s", base_url="https://api.alpaca.markets")  # type: ignore


def test_decimal_wire_format(settings):
    b, rec = make(settings, [httpx.Response(200, json={"id": "o1"})])
    submit(b, stop_price=Decimal("0.1") + Decimal("0.2"))
    body = json.loads(rec.calls[0].content)
    assert body["limit_price"] == "552.30" and body["qty"] == "1.5" and body["stop_price"] == "0.3"


def test_client_order_id_length(settings):
    b, _ = make(settings, [])
    with pytest.raises(ValueError):
        submit(b, client_order_id="x" * 129)


def test_submit_idempotent_after_503(settings):
    existing = {"id": "o9", "client_order_id": "qt-1-entry-1"}
    retries = settings.config.collect.http.retries + 1
    b, rec = make(settings, [httpx.Response(503)] * retries + [httpx.Response(200, json=existing)])
    assert submit(b) == existing
    assert "by_client_order_id" in str(rec.calls[-1].url)


def test_submit_5xx_not_found_reraises(settings):
    from qt.collect.http import HttpError

    retries = settings.config.collect.http.retries + 1
    b, _ = make(settings, [httpx.Response(503)] * retries + [httpx.Response(404)])
    with pytest.raises(HttpError):
        submit(b)


def test_duplicate_422_returns_existing(settings):
    existing = {"id": "o9"}
    dup = httpx.Response(422, json={"message": "client_order_id must be unique"})
    b, _ = make(settings, [dup, httpx.Response(200, json=existing)])
    assert submit(b) == existing


def test_reject_422(settings):
    b, rec = make(settings, [httpx.Response(422, json={"message": "insufficient qty"})])
    with pytest.raises(BrokerReject) as ei:
        submit(b)
    assert ei.value.status == 422 and "insufficient qty" in ei.value.body
    assert len(rec.calls) == 1


def test_cancel_noop_when_final(settings):
    b, _ = make(settings, [httpx.Response(422, json={"message": "already filled"})])
    b.cancel("o1")
    b, _ = make(settings, [httpx.Response(404)])
    b.cancel("o1")
    b, _ = make(settings, [httpx.Response(204)])
    b.cancel("o1")


def test_order_by_client_id_404(settings):
    b, _ = make(settings, [httpx.Response(404)])
    assert b.order_by_client_id("nope") is None


def test_fills_paging(settings):
    p1 = [{"id": f"a{i}"} for i in range(100)]
    p2 = [{"id": "z1"}]
    b, rec = make(settings, [httpx.Response(200, json=p1), httpx.Response(200, json=p2)])
    out = b.fills(datetime(2026, 11, 1, tzinfo=UTC))
    assert len(out) == 101
    assert rec.calls[1].url.params["page_token"] == "a99"
    assert rec.calls[0].url.params["direction"] == "asc"


def test_latest_quotes_both_classes(settings):
    stock = {"quotes": {"SPY": {"bp": 552.3, "ap": 552.35, "t": "2026-11-27T15:00:00.123456789Z"}}}
    crypto = {"quotes": {"BTC/USD": {"bp": 90000.5, "ap": 90010, "t": "2026-11-27T15:00:00Z"}}}
    b, rec = make(settings, [httpx.Response(200, json=stock), httpx.Response(200, json=crypto)])
    q = b.latest_quotes(["SPY", "BTC/USD"])
    assert q["SPY"]["bid"] == Decimal("552.3") and q["SPY"]["ask"] == Decimal("552.35")
    assert q["SPY"]["t"] == datetime(2026, 11, 27, 15, 0, 0, 123456, tzinfo=UTC)
    assert q["BTC/USD"]["ask"] == Decimal("90010")
    assert rec.calls[0].url.params["feed"] == "iex"  # live SIP quotes are paid: 403 on free
    assert rec.calls[1].url.path == "/v1beta3/crypto/us/latest/quotes"


def test_asset_encodes_slash(settings):
    b, rec = make(settings, [httpx.Response(200, json={})])
    b.asset("BTC/USD")
    assert rec.calls[0].url.raw_path.decode().startswith("/v2/assets/BTC%2FUSD")


def test_fake_broker_idempotent():
    f = FakeBroker()
    a = f.submit(symbol="SPY", side="buy", qty=Decimal("1"), type="market", tif="day",
                 client_order_id="c1")  # fmt: skip
    assert f.submit(symbol="SPY", side="buy", qty=Decimal("1"), type="market", tif="day",
                    client_order_id="c1") == a  # fmt: skip
