"""Phase 5 exits: every row of the spec's exit table, with expected values worked by hand."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime

import pandas as pd
import pytest

from qt.common.config import load
from qt.rules.exits import ExitSignal, check_exit, exits, update_position
from qt.rules.reasons import Reason
from qt.rules.types import Book, EngineInput, EngineState, Position, Regime


@pytest.fixture(scope="module")
def cfg():
    return load().config.rules


def pos(tier="standards", **kw) -> Position:
    """entry 100, ATR 2, peak 100 unless overridden."""
    base = dict(
        asset_id=1, ticker="X", asset_class="equity", tier=tier, qty=10.0,
        entry_date=date(2025, 1, 2), entry_price=100.0, entry_atr=2.0, peak_price=100.0,
    )  # fmt: skip
    base.update(kw)
    return Position(**base)


def reason(p: Position, price: float, cfg) -> Reason | None:
    s = check_exit(p, price, cfg)
    return s.reason if s else None


# ---- update_position -------------------------------------------------------------------------
def test_update_peak_and_low_c_runs(cfg):
    p = pos("leaders", peak_price=110.0, low_c_runs=2)
    bar = cfg.exits["leaders"].signal_exit_c
    p = update_position(p, 105.0, round(bar - 0.01, 4), cfg)
    assert (p.peak_price, p.low_c_runs) == (110.0, 3)
    # c exactly at signal_exit_c is not below -> reset; a higher close lifts the peak to 120
    p = update_position(p, 120.0, bar, cfg)
    assert (p.peak_price, p.low_c_runs) == (120.0, 0)


def test_update_does_not_mutate_and_nan_c_keeps_runs(cfg):
    p = pos("standards", low_c_runs=1)
    q = update_position(p, 101.0, float("nan"), cfg)
    assert p.peak_price == 100.0 and q.peak_price == 101.0 and q.low_c_runs == 1


def test_update_protected_tier_only_peak(cfg):
    p = pos("anchors", low_c_runs=0)
    q = update_position(p, 130.0, 0.01, cfg)  # c far below any bar, runs must not move
    assert (q.peak_price, q.low_c_runs) == (130.0, 0)


# ---- leaders ---------------------------------------------------------------------------------
def test_leaders_trailing_stop(cfg):
    p = pos("leaders", peak_price=120.0)
    # 120 * (1 - 0.12) = 105.6: 105.6 fires, 106.0 does not
    assert reason(p, 105.6, cfg) is Reason.STOP_TRAIL
    assert reason(p, 106.0, cfg) is None


def test_leaders_signal_exit_after_two_runs(cfg):
    assert reason(pos("leaders", low_c_runs=1), 100.0, cfg) is None
    assert reason(pos("leaders", low_c_runs=2), 100.0, cfg) is Reason.EXIT_SIGNAL


# ---- standards -------------------------------------------------------------------------------
def test_standards_hard_stop(cfg):
    # 100 - 2.5*2 = 95
    s = check_exit(pos("standards"), 95.0, cfg)
    assert s == ExitSignal(1, Reason.STOP_HARD, 1.0)
    assert check_exit(pos("standards"), 95.01, cfg) is None


def test_standards_trail_only_after_one_atr_gain(cfg):
    # peak 102 = entry + 1*2 arms the trail: 102 - 2.0*2 = 98
    assert reason(pos(peak_price=102.0), 98.0, cfg) is Reason.STOP_TRAIL
    assert reason(pos(peak_price=102.0), 98.5, cfg) is None
    # peak 101.9 is below the arming level, so 98 is above the hard stop of 95 -> no exit
    assert reason(pos(peak_price=101.9), 98.0, cfg) is None


def test_standards_time_limit_15_sessions(cfg):
    assert reason(pos(sessions_held=14), 100.0, cfg) is None
    assert reason(pos(sessions_held=15), 100.0, cfg) is Reason.EXIT_TIME


def test_standards_no_signal_exit_before_min_hold(cfg):
    # signal_exit_runs 1, min_hold_sessions 2
    assert reason(pos(low_c_runs=1, sessions_held=1), 100.0, cfg) is None
    assert reason(pos(low_c_runs=0, sessions_held=2), 100.0, cfg) is None
    assert reason(pos(low_c_runs=1, sessions_held=2), 100.0, cfg) is Reason.EXIT_SIGNAL


# ---- satellites ------------------------------------------------------------------------------
def test_satellites_hard_stop(cfg):
    # 100 - 2.0*2 = 96
    assert reason(pos("satellites"), 96.0, cfg) is Reason.STOP_HARD
    assert reason(pos("satellites"), 96.5, cfg) is None


def test_satellites_partial_once_then_trail(cfg):
    # partial level 100 + 2.5*2 = 105; half (0.5) sold
    s = check_exit(pos("satellites", peak_price=105.0), 105.0, cfg)
    assert s == ExitSignal(1, Reason.STOP_PARTIAL, 0.5)
    # after the partial: no second partial; trail at peak 110 - 1.5*2 = 107
    p = pos("satellites", peak_price=110.0, partial_taken=True)
    assert reason(p, 108.0, cfg) is None
    assert reason(p, 107.0, cfg) is Reason.STOP_TRAIL
    # trail is not armed before the partial: peak 110, price 107 gives the partial, not a trail
    assert reason(pos("satellites", peak_price=110.0), 107.0, cfg) is Reason.STOP_PARTIAL


def test_satellites_time_limit_10_sessions(cfg):
    assert reason(pos("satellites", sessions_held=9), 100.0, cfg) is None
    assert reason(pos("satellites", sessions_held=10), 100.0, cfg) is Reason.EXIT_TIME


# ---- asymmetric ------------------------------------------------------------------------------
def test_asymmetric_seven_day_limit(cfg):
    assert reason(pos("asymmetric", days_held=6), 100.0, cfg) is None
    assert reason(pos("asymmetric", days_held=7), 100.0, cfg) is Reason.EXIT_TIME


def test_asymmetric_exits_once_c_below_060(cfg):
    bar = cfg.exits["asymmetric"].signal_exit_c
    p = update_position(pos("asymmetric"), 100.0, round(bar - 0.01, 4), cfg)  # runs 1
    assert p.low_c_runs == 1 and reason(p, 100.0, cfg) is Reason.EXIT_SIGNAL
    p = update_position(pos("asymmetric"), 100.0, bar, cfg)  # not below
    assert reason(p, 100.0, cfg) is None


def test_asymmetric_partial_and_hard_stop(cfg):
    assert check_exit(pos("asymmetric"), 106.0, cfg).fraction == 0.5
    assert reason(pos("asymmetric"), 96.0, cfg) is Reason.STOP_HARD


# ---- crypto risk -----------------------------------------------------------------------------
def test_crypto_risk_stop_and_time(cfg):
    p = pos("crypto_risk", asset_class="crypto", entry_atr=10.0)
    # 100 - 2.5*10 = 75
    assert reason(p, 75.0, cfg) is Reason.STOP_HARD
    assert reason(p, 76.0, cfg) is None
    assert reason(replace(p, days_held=9), 100.0, cfg) is None
    assert reason(replace(p, days_held=10), 100.0, cfg) is Reason.EXIT_TIME
    assert reason(replace(p, low_c_runs=1), 100.0, cfg) is Reason.EXIT_SIGNAL


# ---- protected, priority ---------------------------------------------------------------------
@pytest.mark.parametrize("tier", ["anchors", "supports", "crypto_core"])
def test_protected_tiers_never_exit(cfg, tier):
    p = pos(tier, sessions_held=999, days_held=999, low_c_runs=99)
    assert check_exit(p, 1.0, cfg) is None


def test_priority_stop_over_time_over_signal(cfg):
    # standards at 90: hard stop (95) and time (15) and signal (runs 1) all true -> hard stop
    p = pos("standards", sessions_held=15, low_c_runs=1)
    assert reason(p, 90.0, cfg) is Reason.STOP_HARD
    # no stop: time beats signal
    assert reason(p, 100.0, cfg) is Reason.EXIT_TIME
    # hard stop beats trail when both fire (price 90 is below 95 and below the trail 106)
    assert reason(replace(p, peak_price=110.0), 90.0, cfg) is Reason.STOP_HARD
    # satellites: partial beats time
    s = pos("satellites", sessions_held=10, peak_price=105.0)
    assert reason(s, 105.0, cfg) is Reason.STOP_PARTIAL


# ---- exits() ---------------------------------------------------------------------------------
def make_input(positions: dict[int, Position], cand: pd.DataFrame) -> EngineInput:
    book = Book(cash=10000.0, positions=positions)
    return EngineInput(
        asof=datetime(2025, 3, 3, 21, 0), session=date(2025, 3, 3), is_monday_cycle=True,
        book=book, candidates=cand, regime=Regime("goldilocks", 0.1, 0.0),
        returns=pd.DataFrame({1: [0.0] * 63}), state=EngineState(),
    )  # fmt: skip


def test_exits_updates_state_and_signals(cfg):
    cand = pd.DataFrame({"price": [105.0, 100.0], "c": [0.9, 0.3]}, index=[1, 2])
    positions = {
        1: pos("satellites", asset_id=1),  # price 105 = partial level -> STOP_PARTIAL
        2: pos("leaders", asset_id=2, low_c_runs=1),  # c 0.3 < 0.478 -> runs 2 -> EXIT_SIGNAL
        3: pos("standards", asset_id=3, low_c_runs=1),  # not in candidates: state kept, no signal
    }
    new, sigs = exits(make_input(positions, cand), cfg)
    assert {(s.asset_id, s.reason) for s in sigs} == {
        (1, Reason.STOP_PARTIAL),
        (2, Reason.EXIT_SIGNAL),
    }
    assert new[1].partial_taken and new[1].peak_price == 105.0
    assert new[2].low_c_runs == 2
    assert new[3] is positions[3]
    assert not positions[1].partial_taken  # input untouched
