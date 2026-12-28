"""Mode state machine (component doc 05 section 6.3, section 10). Expected values worked by hand."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime

import pandas as pd
import pytest

from qt.common.config import load
from qt.rules.modes import opportunity_candidates, set_mode
from qt.rules.types import Book, EngineInput, EngineState, Mode, Position, Regime

CFG = load().config.rules
SESSION = date(2024, 3, 4)


def make_inp(*, hmm=0.1, score=0.0, state=None, cash=1500.0, cands=None) -> EngineInput:
    # 85 shares at 100 = 8500 of position; cash 1500 -> NAV 10000, cash fraction 15%
    if cands is None:
        cands = pd.DataFrame(
            {
                "ticker": ["AAA"],
                "asset_class": ["equity"],
                "tradable": [True],
                "s": [0.0],
                "c": [0.5],
                "price": [100.0],
            },
            index=pd.Index([1], name="asset_id"),
        )
    aid = int(cands.index[0])
    pos = Position(aid, "AAA", "equity", "standards", 85.0, SESSION, 100.0, 2.0, 100.0)
    book = Book(cash=cash, positions={aid: pos}, peak_nav=10000.0, prev_nav=10000.0)
    return EngineInput(
        asof=datetime(2024, 3, 4, 15, tzinfo=UTC),
        session=SESSION,
        is_monday_cycle=True,
        book=book,
        candidates=cands,
        regime=Regime("goldilocks", hmm, score),
        returns=pd.DataFrame(),
        state=state or EngineState(),
    )


def opp_cands(n_good=2, n_total=20) -> pd.DataFrame:
    """n_total tradable equities, asset_id 100.., s = 0..n_total-1. The top n_good by s get
    c = 0.80, the rest 0.45 (< min_c). cut = 90% quantile of s = 17.1 -> only s = 18, 19 pass s."""
    s = list(range(n_total))
    c = [0.8 if x >= n_total - n_good else 0.45 for x in s]
    return pd.DataFrame(
        {
            "ticker": [f"T{i}" for i in s],
            "asset_class": "equity",
            "tradable": True,
            "s": [float(x) for x in s],
            "c": c,
            "price": 100.0,
        },
        index=pd.Index(range(100, 100 + n_total), name="asset_id"),
    )


def test_config_values_pinned():
    # drift between configs/rules.yaml and these tests fails loudly
    assert CFG.modes.normal.cash_target == 0.15
    assert CFG.modes.opportunity.cash_floor == 0.10
    assert CFG.modes.opportunity.min_candidates == 2
    assert CFG.modes.opportunity.min_c == 0.496
    assert CFG.modes.risk_off.cash_target == 0.25
    assert CFG.modes.risk_off.exit_days == 2
    assert CFG.modes.risk_off.crypto_core_scale == 0.5
    assert CFG.opportunity.restore_days == 10


def test_normal_by_default():
    d = set_mode(make_inp(), CFG)
    assert d.mode is Mode.NORMAL
    assert (d.cash_target, d.cash_floor) == (0.15, 0.15)
    assert (d.active_equity_scale, d.crypto_risk_scale, d.crypto_core_scale) == (1.0, 1.0, 1.0)
    assert d.opportunity_ids == ()


@pytest.mark.parametrize("hmm,score", [(0.61, 0.0), (0.1, 2.1)])
def test_risk_off_triggers(hmm, score):
    # P(stress) > 0.6 or score > 2 enters; cash 25%, active equity x0.5, crypto risk x0, core x0.5
    d = set_mode(make_inp(hmm=hmm, score=score), CFG)
    assert d.mode is Mode.RISK_OFF
    assert (d.cash_target, d.cash_floor) == (0.25, 0.25)
    assert (d.active_equity_scale, d.crypto_risk_scale, d.crypto_core_scale) == (0.5, 0.0, 0.5)
    assert d.state.mode_since == SESSION


def test_risk_off_thresholds_are_strict():
    assert set_mode(make_inp(hmm=0.60, score=2.0), CFG).mode is Mode.NORMAL


def test_risk_off_exit_after_two_calm_days_and_streak_reset():
    st = EngineState(mode=Mode.RISK_OFF, mode_since=date(2024, 2, 1))
    # 1 calm cycle (P(stress) 0.3 < 0.4): still risk-off, streak 1 (< exit_days=2)
    d = set_mode(make_inp(hmm=0.3, state=st), CFG)
    assert d.mode is Mode.RISK_OFF and d.state.risk_off_calm_days == 1
    st = d.state
    # 0.45 is >= 0.4 but below the 0.6 entry bar: stays risk-off, streak resets to 0
    d = set_mode(make_inp(hmm=0.45, state=st), CFG)
    assert d.mode is Mode.RISK_OFF and d.state.risk_off_calm_days == 0
    st = d.state
    # 1st calm cycle: streak 1, still risk-off; 2nd calm cycle exits to Normal
    st = set_mode(make_inp(hmm=0.3, state=st), CFG).state
    assert st.mode is Mode.RISK_OFF and st.risk_off_calm_days == 1
    d = set_mode(make_inp(hmm=0.3, state=st), CFG)
    assert d.mode is Mode.NORMAL
    assert d.state.risk_off_calm_days == 0 and d.state.mode_since == SESSION
    assert d.cash_target == 0.15 and d.active_equity_scale == 1.0 and d.crypto_core_scale == 1.0


def test_risk_off_nan_hmm_preserves_calm_days():
    st = EngineState(mode=Mode.RISK_OFF, mode_since=date(2024, 2, 1), risk_off_calm_days=1)
    # Missing HMM row (NaN) with normal stress_score preserves risk_off_calm_days == 1
    d = set_mode(make_inp(hmm=float("nan"), score=0.5, state=st), CFG)
    assert d.mode is Mode.RISK_OFF and d.state.risk_off_calm_days == 1
    # Next valid calm day advances 1 -> 2 and exits to NORMAL
    d2 = set_mode(make_inp(hmm=0.3, score=0.5, state=d.state), CFG)
    assert d2.mode is Mode.NORMAL and d2.state.risk_off_calm_days == 0
    # NaN HMM with high stress_score (> 2.0) still resets calm_days to 0
    d3 = set_mode(make_inp(hmm=float("nan"), score=2.5, state=st), CFG)
    assert d3.mode is Mode.RISK_OFF and d3.state.risk_off_calm_days == 0


def test_risk_off_high_score_blocks_calm_streak():
    # P(stress) calm but score 2.5 > 2 still counts as stressed: streak resets
    st = EngineState(mode=Mode.RISK_OFF, risk_off_calm_days=3)
    d = set_mode(make_inp(hmm=0.1, score=2.5, state=st), CFG)
    assert d.mode is Mode.RISK_OFF and d.state.risk_off_calm_days == 0


def test_opportunity_candidates_filters_and_order():
    # s = 0..19, cut 17.1 -> ids 118 (s=18) and 119 (s=19), both c 0.8: tie broken by asset_id
    assert opportunity_candidates(make_inp(cands=opp_cands()), CFG) == (118, 119)
    c = opp_cands()
    c.loc[119, "c"] = 0.9  # higher c first
    assert opportunity_candidates(make_inp(cands=c), CFG) == (119, 118)
    c.loc[118, "c"] = round(CFG.modes.opportunity.min_c - 0.01, 4)  # below min_c -> dropped
    assert opportunity_candidates(make_inp(cands=c), CFG) == (119,)
    c.loc[119, "tradable"] = False  # untradable names are dropped before ranking
    # 19 tradable, s 0..18: cut = 0 + 0.9*18 = 16.2 -> only s=17 (id 117) and 18 (id 118) pass
    # the s test; 118 fails c; 117 has c below min_c -> nobody qualifies
    c.loc[117, "c"] = round(CFG.modes.opportunity.min_c - 0.05, 4)
    assert opportunity_candidates(make_inp(cands=c), CFG) == ()


def test_opportunity_candidates_are_per_asset_class():
    c = opp_cands()
    c.loc[100:109, "asset_class"] = "crypto"  # crypto s 0..9, equity s 10..19
    c["c"] = 0.8
    # crypto cut = 8.1 -> {s=9 -> id 109}; equity cut = 10 + 8.1 = 18.1 -> {id 119}
    assert set(opportunity_candidates(make_inp(cands=c), CFG)) == {109, 119}


def test_opportunity_entry_conditions():
    d = set_mode(make_inp(cands=opp_cands(2)), CFG)
    assert d.mode is Mode.OPPORTUNITY
    assert d.state.opportunity_day == 1 and d.state.mode_since == SESSION
    assert set(d.opportunity_ids) == {118, 119}
    # floor 10% while the cash target to restore stays 15%
    assert (d.cash_target, d.cash_floor) == (0.15, 0.10)
    assert (d.active_equity_scale, d.crypto_risk_scale) == (1.0, 1.0)
    # one qualifying candidate (< min 2) -> Normal
    assert set_mode(make_inp(cands=opp_cands(1)), CFG).mode is Mode.NORMAL
    # stress score 1.0 is not < 1.0; P(stress) 0.30 is not < 0.30
    assert set_mode(make_inp(cands=opp_cands(2), score=1.0), CFG).mode is Mode.NORMAL
    assert set_mode(make_inp(cands=opp_cands(2), hmm=0.30), CFG).mode is Mode.NORMAL
    ok = set_mode(make_inp(cands=opp_cands(2), hmm=0.29, score=0.99), CFG)
    assert ok.mode is Mode.OPPORTUNITY


def test_opportunity_day_counts_then_ends_when_cash_restored():
    # 8500 + 1000 cash -> 1000/9500 = 10.5% < 15%: stays, day counts 1 -> 2; no candidates needed
    st = EngineState(mode=Mode.OPPORTUNITY, opportunity_day=1, mode_since=date(2024, 3, 1))
    d = set_mode(make_inp(cash=1000.0, cands=opp_cands(0), state=st), CFG)
    assert d.mode is Mode.OPPORTUNITY and d.state.opportunity_day == 2
    assert d.cash_floor == 0.10
    # cash 1500 / 10000 = 15% >= 15% after day 1 -> Normal, counter cleared
    d = set_mode(make_inp(cash=1500.0, state=replace(st, opportunity_day=3)), CFG)
    assert d.mode is Mode.NORMAL and d.state.opportunity_day == 0
    assert d.state.mode_since == SESSION and d.opportunity_ids == ()


def test_opportunity_entry_cycle_does_not_end_on_cash():
    # entry cycle is day 1; the cash test only applies from the next cycle
    d = set_mode(make_inp(cash=1500.0, cands=opp_cands(2)), CFG)
    assert d.mode is Mode.OPPORTUNITY and d.state.opportunity_day == 1


def test_opportunity_ends_after_restore_days():
    # previous day 9 -> today is day 10 (still Opportunity, engine force-trims); then it ends
    st = EngineState(mode=Mode.OPPORTUNITY, opportunity_day=9)
    d = set_mode(make_inp(cash=1000.0, state=st), CFG)
    assert d.mode is Mode.OPPORTUNITY and d.state.opportunity_day == 10
    d = set_mode(make_inp(cash=1000.0, state=d.state), CFG)
    assert d.mode is Mode.NORMAL and d.state.opportunity_day == 0


def test_risk_off_beats_opportunity():
    d = set_mode(make_inp(cands=opp_cands(2), hmm=0.7), CFG)
    assert d.mode is Mode.RISK_OFF and d.opportunity_ids == ()
    st = EngineState(mode=Mode.OPPORTUNITY, opportunity_day=4)
    d = set_mode(make_inp(cash=1000.0, hmm=0.7, state=st), CFG)
    assert d.mode is Mode.RISK_OFF and d.state.opportunity_day == 0
    assert d.cash_floor == 0.25


def test_leaving_risk_off_does_not_enter_opportunity_same_cycle():
    st = EngineState(mode=Mode.RISK_OFF, risk_off_calm_days=CFG.modes.risk_off.exit_days - 1)
    d = set_mode(make_inp(hmm=0.1, cands=opp_cands(2), state=st), CFG)
    assert d.mode is Mode.NORMAL
