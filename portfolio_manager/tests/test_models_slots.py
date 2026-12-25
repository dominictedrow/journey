"""Phase 7 step 2a/2b: model registry, slot stubs, news quota."""

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from qt.common.config import SLOT_NAMES
from qt.models import registry, slots
from qt.news import quota

T = datetime(2026, 11, 24, 23, 0, tzinfo=UTC)  # 18:00 ET


# ---------------------------------------------------------------- pure
def test_vote_of_and_prior():
    assert slots.vote_of(0.3, 0.1) == pytest.approx(0.75)
    assert slots.vote_of(0.0, 0.0) == 0.5
    assert slots.prior([1, 1, 0, -1]) == (0.5, 0.25, 0.25)
    assert slots.prior([]) == pytest.approx((1 / 3, 1 / 3, 1 / 3))


def test_llm_stub_is_zero_delta():
    assert slots.llm_stub(["a", "b"]) == {"a": 0.0, "b": 0.0}


def test_check_pins():
    registry.check_pins({"ret_63d": 1}, {"ret_63d": 1, "x": 2})
    with pytest.raises(RuntimeError, match="pins"):
        registry.check_pins({"ret_63d": 1}, {"ret_63d": 2})
    with pytest.raises(RuntimeError, match="pins"):
        registry.check_pins({"ret_63d": 1}, {})


# ---------------------------------------------------------------- DB
def _asset(c, ticker, cls):
    return c.execute("INSERT INTO assets (ticker, asset_class) VALUES (%s, %s) RETURNING asset_id",
                     (ticker, cls)).fetchone()[0]  # fmt: skip


@pytest.mark.db
def test_registry_roundtrip_and_activation(db_conn, tmp_path):
    c = db_conn
    d = registry.register(c, "m", 1, "mlp", {"lr": 1}, {"ret_63d": 1}, root=tmp_path)
    assert (d / "meta.json").exists()
    registry.register(c, "m", 1, "mlp", {"lr": 1}, {"ret_63d": 1}, root=tmp_path)  # no-op
    with pytest.raises(RuntimeError, match="bump"):
        registry.register(c, "m", 1, "mlp", {"lr": 2}, {"ret_63d": 1}, root=tmp_path)
    assert registry.active(c, "mlp") is None
    registry.activate(c, "mlp", "m", 1)
    registry.register(c, "m", 2, "mlp", {"lr": 2}, {"ret_63d": 1}, root=tmp_path)
    registry.activate(c, "mlp", "m", 2)
    assert registry.active(c, "mlp") == ("m", 2)  # latest row wins
    with pytest.raises(RuntimeError, match="slot"):
        registry.activate(c, "cnn1", "m", 2)
    with pytest.raises(RuntimeError, match="not registered"):
        registry.activate(c, "mlp", "m", 9)
    assert registry.pins_of(c, "m", 2) == {"ret_63d": 1}


@pytest.mark.db
def test_ensure_stubs_activates_every_slot_once(db_conn, tmp_path):
    c = db_conn
    registry.register(c, "real", 1, "mlp", {}, {}, root=tmp_path)
    registry.activate(c, "mlp", "real", 1)
    slots.ensure_stubs(c, root=tmp_path)
    slots.ensure_stubs(c, root=tmp_path)  # idempotent
    av = slots.active_versions(c)
    assert set(av) == set(SLOT_NAMES)
    assert av["mlp"] == "real@1"  # an active real model is not replaced
    assert av["meta"] == "stub_meta@1"
    n = c.execute("SELECT count(*) FROM model_activation WHERE slot = 'meta'").fetchone()[0]
    assert n == 1


@pytest.mark.db
def test_vote_stubs_are_the_pit_prior(db_conn, settings, tmp_path):
    c = db_conn
    slots.ensure_stubs(c, root=tmp_path)
    spy, btc = _asset(c, "SPY", "etf"), _asset(c, "BTC/USD", "crypto")
    c.execute("INSERT INTO label_registry (label_name, version, params) VALUES "
              "('market_cash', 1, '{}')")  # fmt: skip
    hs = date(2025, 12, 1)
    d0 = datetime(2025, 6, 2, 22, 0, tzinfo=UTC)

    def lab(aid, i, label, known=None):
        dec = d0 + timedelta(days=i)
        c.execute("INSERT INTO labels (decision_at, asset_id, label_name, version, label, "
                  "meta_target, excess_ret, sigma, known_at) "
                  "VALUES (%s, %s, 'market_cash', 1, %s, 0, 0, 0.01, %s)",
                  (dec, aid, label, known or dec + timedelta(days=7)))  # fmt: skip

    for i, lb in enumerate([1, 1, 1, -1]):
        lab(spy, i, lb)
    lab(spy, 10, -1, known=T + timedelta(hours=1))  # not known at T: excluded
    lab(spy, 200, -1)  # decided in the holdout (2025-12-19): excluded
    lab(btc, 0, 0)
    out = slots.vote_stubs(c, settings, "r1", T, hs)
    assert len(out) == 2 * len(slots.VOTE_SLOTS)
    eq = out[out.market == "equity"].iloc[0]
    assert (eq.p_up, eq.p_flat, eq.p_down, eq.vote) == (0.75, 0.0, 0.25, 0.75)
    cr = out[out.market == "crypto"].iloc[0]
    assert (cr.p_flat, cr.vote) == (1.0, 0.5)
    n = c.execute("SELECT count(*) FROM model_votes WHERE run_id = 'r1' AND kind = 'live'")
    assert n.fetchone()[0] == 10


@pytest.mark.db
def test_meta_stub_round_trips_bit_for_bit(db_conn, tmp_path):
    c = db_conn
    slots.ensure_stubs(c, root=tmp_path)
    ids = [_asset(c, t, "equity") for t in ("AAA", "BBB", "CCC")]
    scores = pd.DataFrame({"s": [0.1234567890123, np.nan, -0.5], "c": [0.61, np.nan, np.nan]},
                          index=pd.Index(ids, name="asset_id", dtype="int64"))  # fmt: skip
    got = slots.meta_stub(c, "r1", T, scores)
    pd.testing.assert_frame_equal(got, scores.sort_index())


@pytest.mark.db
def test_svm_stub_and_quota(db_conn, tmp_path):
    c = db_conn
    slots.ensure_stubs(c, root=tmp_path)

    def art(i, released, dup_of=None):
        return c.execute(
            "INSERT INTO articles (url, url_hash, source, released_at, near_dup_of) "
            "VALUES (%s, %s, 'test', %s, %s) RETURNING article_id",
            (f"u{i}", f"h{i}", released, dup_of)).fetchone()[0]  # fmt: skip

    a1 = art(1, T - timedelta(hours=5))
    a2 = art(2, T - timedelta(hours=3))
    art(3, T - timedelta(hours=2), dup_of=a1)  # duplicate: dropped
    art(4, T + timedelta(minutes=1))  # after T: PIT excludes
    art(5, T - timedelta(hours=25))  # older than 24 h
    a6 = art(6, T - timedelta(hours=1))
    assert quota.candidates(c, T, 24) == [a1, a2, a6]
    assert slots.svm_stub(c, [a1, a2]) == 2  # a6 left unscored: ranks last
    assert quota.select(c, T, 24, 10, "stub_svm", 1) == [a1, a2, a6]  # ties -> earliest first
    assert quota.select(c, T, 24, 2, "stub_svm", 1) == [a1, a2]
    c.execute("INSERT INTO model_registry (name, version, slot, config, pins) "
              "VALUES ('svm_x', 1, 'svm', '{}', '{}')")  # fmt: skip
    c.execute("INSERT INTO article_relevance (article_id, model, version, p_relevant) VALUES "
              "(%s, 'svm_x', 1, 0.2), (%s, 'svm_x', 1, 0.9)", (a1, a6))  # fmt: skip
    assert quota.select(c, T, 24, 2, "svm_x", 1) == [a6, a1]
