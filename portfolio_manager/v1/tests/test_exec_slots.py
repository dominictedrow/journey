"""Phase 7 step 2c: the slot chain inside the rules decision (cycle._slot_scores)."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from qt.execution import cycle
from qt.models import registry, slots

pytestmark = pytest.mark.db

T = datetime(2026, 11, 24, 23, 0, tzinfo=UTC)


@pytest.fixture
def env(db_conn, monkeypatch, tmp_path):
    monkeypatch.setattr(registry, "MODELS_DIR", tmp_path)
    sent = []
    monkeypatch.setattr(cycle.alerts, "alert", lambda *a, **k: sent.append(a) or True)
    c = db_conn
    c.execute("INSERT INTO runs (run_id, stage, profile, config_hash, git_sha) "
              "VALUES ('r1830', 'rules_daily', 'dev', 'x', 'x')")  # fmt: skip
    ids = [c.execute("INSERT INTO assets (ticker, asset_class) VALUES (%s, 'equity') "
                     "RETURNING asset_id", (t,)).fetchone()[0] for t in ("BBB", "AAA", "CCC")]
    # the baseline's live frame: unsorted ids, NaN s and c, as live_scores returns it
    scores = pd.DataFrame({"s": [0.7, np.nan, -0.25], "c": [0.61, np.nan, np.nan]},
                          index=pd.Index(ids, name="asset_id", dtype="int64"))  # fmt: skip
    return c, scores, sent


def test_1830_chain_passes_scores_through_bit_for_bit(env, settings):
    c, scores, sent = env
    got, stale = cycle._slot_scores(c, settings, "r1830", T, scores, rerun=False)
    assert stale == () and not sent
    pd.testing.assert_frame_equal(got, scores.sort_index())
    ids = [*scores.index, 999]  # the input builder only ever reindexes by asset id
    pd.testing.assert_frame_equal(got.reindex(ids), scores.reindex(ids))
    n = c.execute("SELECT count(*) FROM model_votes WHERE run_id = 'r1830'").fetchone()[0]
    assert n == 2 * len(slots.VOTE_SLOTS)
    mv = c.execute("SELECT model_versions FROM runs WHERE run_id = 'r1830'").fetchone()[0]
    assert mv["meta"] == "stub_meta@1" and len(mv) == 10 and mv["delta_mlp"] == "stub_delta_mlp@1"


def test_0900_rerun_reads_the_stored_scores_and_writes_nothing(env, settings):
    c, scores, _ = env
    cycle._slot_scores(c, settings, "r1830", T, scores, rerun=False)
    before = c.execute("SELECT (SELECT count(*) FROM model_votes), "
                       "(SELECT count(*) FROM meta_scores)").fetchone()  # fmt: skip
    got, stale = cycle._slot_scores(c, settings, "r0900", T, scores, rerun=True)
    assert stale == ()
    pd.testing.assert_frame_equal(got, scores.sort_index())
    after = c.execute("SELECT (SELECT count(*) FROM model_votes), "
                      "(SELECT count(*) FROM meta_scores)").fetchone()  # fmt: skip
    assert after == before


def test_rerun_without_stored_scores_is_no_trade(env, settings):
    c, scores, sent = env
    got, stale = cycle._slot_scores(c, settings, "r0900", T, scores, rerun=True)
    assert got.empty and stale == ("slot:chain",) and sent[0][0] == "critical"


def test_failed_slot_is_no_trade_and_rolls_back(env, settings, tmp_path):
    c, scores, sent = env
    slots.ensure_stubs(c)
    registry.register(c, "real_mlp", 1, "mlp", {}, {}, root=tmp_path)
    registry.activate(c, "mlp", "real_mlp", 1)  # a real model with no runner yet
    got, stale = cycle._slot_scores(c, settings, "r1830", T, scores, rerun=False)
    assert got.empty and stale == ("slot:chain",) and sent
    assert c.execute("SELECT count(*) FROM model_votes").fetchone()[0] == 0
    assert c.execute("SELECT count(*) FROM meta_scores").fetchone()[0] == 0
