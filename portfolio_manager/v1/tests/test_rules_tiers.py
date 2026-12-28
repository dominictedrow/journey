"""Phase 5 tiers: eligibility, tier mapping, anchor selection and the Supports cadence."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from qt.common.config import load
from qt.rules.reasons import Reason
from qt.rules.tiers import (
    anchor_eligible,
    is_act_week,
    is_regime_week,
    map_tiers,
    s_percentile,
    select_anchors,
    supports,
)
from qt.rules.types import Book, EngineInput, EngineState, Position, Regime

CFG = load().config.rules

BASE = {
    "ticker": "X", "asset_class": "equity", "tradable": True, "s": 0.0, "c": 0.5,
    "price": 100.0, "atr": 2.0, "sigma_63d": 0.30, "history_days": 400.0, "adv_usd": 1e9,
}  # fmt: skip
ANCHOR = {
    "market_cap_usd": 300e9, "vol_252d": 0.20, "beta_252d": 0.9, "fcf_pos_quarters": 4,
    "fcf_margin": 0.20, "net_debt_ebitda": 1.0, "quality_rank": 0.8, "low_vol_rank": 0.5,
}  # fmt: skip


def frame(rows: dict[int, dict]) -> pd.DataFrame:
    out = {}
    for a, over in rows.items():
        r = {**BASE, "ticker": f"T{a}", **over}
        out[a] = r
    return pd.DataFrame.from_dict(out, orient="index")


def universe(over: dict[int, dict] | None = None, n: int = 10) -> pd.DataFrame:
    """ids 1..n equities, s = id (so id n is the top 10%), c = 0.5 (qualifies for nothing)."""
    rows = {i: {"s": float(i)} for i in range(1, n + 1)}
    for a, o in (over or {}).items():
        rows[a] = {**rows.get(a, {}), **o}
    return frame(rows)


def make_input(
    cand: pd.DataFrame,
    positions: dict[int, Position] | None = None,
    state: EngineState | None = None,
    session: date = date(2021, 1, 4),
    monday: bool = True,
    regime: Regime | None = None,
) -> EngineInput:
    return EngineInput(
        asof=datetime(2021, 1, 4, 14, tzinfo=UTC),
        session=session,
        is_monday_cycle=monday,
        book=Book(cash=10000.0, positions=positions or {}),
        candidates=cand,
        regime=regime or Regime("goldilocks", 0.1, 0.0),
        returns=pd.DataFrame(),
        state=state or EngineState(),
    )


def held(a: int, tier: str, ticker: str | None = None) -> Position:
    return Position(a, ticker or f"T{a}", "equity", tier, 1.0, date(2020, 12, 1), 100.0, 2.0, 100.0)


# ---------------------------------------------------------------- percentile + anchors
def test_s_percentile_is_per_asset_class():
    # equities s=1,2,3,4 -> 0.25..1.0; crypto s=10,20 -> 0.5, 1.0
    cr = {"asset_class": "crypto"}
    rows = {1: {"s": 1.0}, 2: {"s": 2.0}, 3: {"s": 3.0}, 4: {"s": 4.0}}
    rows |= {5: {"s": 10.0, **cr}, 6: {"s": 20.0, **cr}}
    df = frame(rows)
    assert s_percentile(df).tolist() == [0.25, 0.5, 0.75, 1.0, 0.5, 1.0]


def test_anchor_eligible_all_pass_and_each_criterion_fails():
    a = CFG.eligibility.anchors
    lo, hi = a.beta_range
    fail = {
        "market_cap_usd": a.min_market_cap_usd - 1e9,
        "vol_252d": a.max_vol_252d + 0.01,
        "beta_252d": lo - 0.01,
        "fcf_pos_quarters": a.fcf_positive_quarters - 1,
        "fcf_margin": a.min_fcf_margin - 0.01,
        "net_debt_ebitda": a.max_net_debt_ebitda + 0.1,
        "quality_rank": a.min_quality_rank - 0.01,
    }
    rows = {0: ANCHOR}
    for i, (k, v) in enumerate(fail.items(), start=1):
        rows[i] = {**ANCHOR, k: v}
    rows[20] = {**ANCHOR, "beta_252d": hi + 0.01}  # above the beta range
    rows[21] = {**ANCHOR, "vol_252d": np.nan}  # missing -> not qualifying
    rows[22] = {**ANCHOR, "asset_class": "etf"}  # equities only
    rows[23] = {
        **ANCHOR,
        "beta_252d": hi,
        "market_cap_usd": a.min_market_cap_usd,
    }  # boundaries pass
    ok = anchor_eligible(frame(rows), CFG)
    assert ok[0] and ok[23]
    assert not ok.drop([0, 23]).any()


def test_select_anchors_non_monday_unchanged():
    st = EngineState(anchors=(7,), anchor_fail_weeks={7: 1})
    inp = make_input(frame({1: ANCHOR}), state=st, monday=False)
    anchors, new = select_anchors(inp, CFG)
    assert anchors == (7,) and new is st


def test_select_anchors_non_monday_backfills_when_empty():
    # Monday was skipped / had no anchors -> Tuesday immediately backfills empty anchor slots
    cand = frame({1: ANCHOR, 2: {**ANCHOR, "quality_rank": 0.9, "low_vol_rank": 0.9},
                  3: {**ANCHOR, "quality_rank": 0.75, "low_vol_rank": 0.7}})  # fmt: skip
    inp = make_input(cand, state=EngineState(anchors=()), monday=False)
    anchors, new = select_anchors(inp, CFG)
    assert anchors == (2, 3) and new.anchors == (2, 3)


def test_select_anchors_fills_top_two_by_quality_plus_low_vol():
    # composites: id1 0.8+0.5=1.3, id2 0.9+0.9=1.8, id3 0.75+0.7=1.45 -> top 2 = ids 2, 3
    cand = frame({1: ANCHOR, 2: {**ANCHOR, "quality_rank": 0.9, "low_vol_rank": 0.9},
                  3: {**ANCHOR, "quality_rank": 0.75, "low_vol_rank": 0.7}})  # fmt: skip
    anchors, st = select_anchors(make_input(cand), CFG)
    assert anchors == (2, 3) and st.anchors == (2, 3)


def test_select_anchors_too_few_eligible_leaves_empty_slot():
    cand = frame({1: ANCHOR, 2: {**ANCHOR, "quality_rank": 0.1}})
    anchors, _ = select_anchors(make_input(cand), CFG)
    assert anchors == (1,)


def test_anchor_two_week_replacement():
    # incumbent 1 fails (quality 0.1). Week 1: kept, fail count 1. Week 2: dropped, 3 fills in.
    cand = frame({1: {**ANCHOR, "quality_rank": 0.1}, 2: ANCHOR, 3: ANCHOR})
    st = EngineState(anchors=(1, 2))
    a1, st1 = select_anchors(make_input(cand, state=st), CFG)
    assert a1 == (1, 2) and st1.anchor_fail_weeks == {1: 1}
    a2, st2 = select_anchors(make_input(cand, state=st1), CFG)
    assert a2 == (2, 3) and st2.anchor_fail_weeks == {}


def test_anchor_passing_week_resets_fail_count():
    cand = frame({1: ANCHOR, 2: ANCHOR})
    st = EngineState(anchors=(1, 2), anchor_fail_weeks={1: 1})
    a, new = select_anchors(make_input(cand, state=st), CFG)
    assert a == (1, 2) and new.anchor_fail_weeks == {}


def test_anchor_missing_incumbent_counts_as_failing():
    cand = frame({2: ANCHOR})
    st = EngineState(anchors=(1, 2), anchor_fail_weeks={1: 1})
    a, _ = select_anchors(make_input(cand, state=st), CFG)
    assert a == (2,)


def test_anchor_new_entry_needs_history_but_incumbent_is_kept():
    cand = frame({1: {**ANCHOR, "history_days": 100}, 2: {**ANCHOR, "history_days": 100}})
    a, _ = select_anchors(make_input(cand), CFG)
    assert a == ()  # new names blocked
    a, _ = select_anchors(make_input(cand, state=EngineState(anchors=(1,))), CFG)
    assert a == (1,)  # held name kept


# ---------------------------------------------------------------- map_tiers
LEADER = {"c": 0.70, "momentum_rank": 0.6, "quality_rank": 0.5}


def tiers_of(cand: pd.DataFrame, anchors: tuple[int, ...] = (), **kw) -> dict:
    return map_tiers(make_input(cand, **kw), anchors, CFG).to_dict()


def test_leader_criteria_each():
    # id 10 is top 10% (s pct 1.0). Boundary values pass.
    assert tiers_of(universe({10: LEADER}))[10] == "leaders"
    for bad in (
        {"c": round(CFG.eligibility.leaders.min_c - 0.01, 4)},
        {"momentum_rank": 0.59},
        {"quality_rank": 0.49},
        {"momentum_rank": np.nan},
        {"quality_rank": np.nan},
    ):
        t = tiers_of(universe({10: {**LEADER, **bad}}))
        assert t.get(10) != "leaders", bad
    # top 10% of 10 names is 1 name: id 9 (pct 0.9) is outside (strictly above 0.9 needed)
    assert tiers_of(universe({9: LEADER})).get(9) != "leaders"


def test_standards_criteria():
    # top 25% of 10 -> pct > 0.75 -> ids 8, 9, 10 (0.8, 0.9, 1.0); id 7 (0.7) fails
    mc = CFG.eligibility.standards.min_c
    assert tiers_of(universe({8: {"c": mc}}))[8] == "standards"
    assert 8 not in tiers_of(universe({8: {"c": round(mc - 0.01, 4)}}))
    assert 7 not in tiers_of(universe({7: {"c": 0.9}}))


def test_satellite_criteria():
    # top 30% of 10 -> pct > 0.7 -> ids 8..10; c >= satellites.min_c (below standards), value >= 0.8
    sat = {"c": CFG.eligibility.satellites.min_c, "value_rank": 0.8}
    assert tiers_of(universe({8: sat}))[8] == "satellites"
    assert 8 not in tiers_of(universe({8: {**sat, "value_rank": 0.79}}))
    assert 8 not in tiers_of(universe({8: {**sat, "value_rank": np.nan}}))
    assert 7 not in tiers_of(universe({7: sat}))  # pct 0.7: 4th of 10, outside the top 30%


def test_highest_tier_wins_one_tier_per_ticker():
    # id 10 meets leaders, standards and satellites -> leaders only
    t = tiers_of(universe({10: {**LEADER, "value_rank": 0.9}}))
    assert t[10] == "leaders" and list(t).count(10) == 1
    # standards beats satellites
    assert tiers_of(universe({8: {"c": 0.62, "value_rank": 0.9}}))[8] == "standards"


def test_anchor_beats_leader_and_etf_untradable_never_active():
    cand = universe({10: LEADER, 9: {**LEADER, "tradable": False},
                     8: {**LEADER, "asset_class": "etf"}})  # fmt: skip
    t = tiers_of(cand, anchors=(10,))
    assert t[10] == "anchors" and 9 not in t and 8 not in t


def test_held_name_keeps_its_tier():
    # id 3 would qualify for nothing, but it is held as a satellite -> keeps it; a held anchor
    # that left the anchor list does not keep "anchors"
    cand = universe({10: LEADER})
    t = tiers_of(cand, positions={3: held(3, "satellites"), 4: held(4, "anchors")})
    assert t[3] == "satellites" and 4 not in t and t[10] == "leaders"


def test_short_history_blocks_new_entry_but_keeps_held():
    short = {**LEADER, "history_days": 251}
    assert 10 not in tiers_of(universe({10: short}))
    assert tiers_of(universe({10: {**LEADER, "history_days": 252}}))[10] == "leaders"
    t = tiers_of(universe({10: short}), positions={10: held(10, "leaders")})
    assert t[10] == "leaders"


def _crypto(over: dict | None = None) -> pd.DataFrame:
    rows = {1: {"asset_class": "crypto", "ticker": "DOGE/USD", "c": 0.65, "history_days": 90.0,
                "adv_usd": 50_000.0, **(over or {})}}  # fmt: skip
    return frame(rows)


def test_crypto_risk_criteria():
    min_adv = CFG.eligibility.crypto_risk.min_adv_30d_usd
    assert tiers_of(_crypto())[1] == "crypto_risk"
    assert 1 not in tiers_of(_crypto({"c": round(CFG.eligibility.crypto_risk.min_c - 0.01, 4)}))
    assert 1 not in tiers_of(_crypto({"adv_usd": min_adv - 1.0}))
    assert 1 not in tiers_of(_crypto({"history_days": 89.0}))
    assert 1 not in tiers_of(_crypto({"tradable": False}))
    # crypto core tickers never get an active tier
    assert 1 not in tiers_of(_crypto({"ticker": "BTC/USD"}))
    # held crypto risk is kept even with a short history
    t = tiers_of(_crypto({"history_days": 10.0}), positions={1: held(1, "crypto_risk", "DOGE/USD")})
    assert t[1] == "crypto_risk"


ASYM = {
    "c": 0.75, "p_up": 0.6, "upper_barrier": 0.15, "p_down": 0.2, "lower_barrier": 0.10,
    "sigma_63d": 0.60, "news_shock_pct": 0.95, "catalyst_days_ago": 5.0,
}  # fmt: skip


def test_asymmetric_all_conditions_and_each_failure():
    # reward 0.6*0.15 = 0.09, risk 0.2*0.10 = 0.02 -> 4.5 >= 3; sigma 0.6 vs median 0.3 -> 2x
    assert tiers_of(universe({10: ASYM}))[10] == "asymmetric"
    fails = [{"c": round(CFG.eligibility.asymmetric.min_c - 0.01, 4)}, {"p_up": 0.3},
             {"sigma_63d": 0.59}, {"news_shock_pct": 0.94},
             {"catalyst_days_ago": 6.0}, {"catalyst_days_ago": np.nan}, {"p_down": np.nan},
             {"lower_barrier": 0.0}]  # fmt: skip
    for bad in fails:  # 0.3*0.15 / 0.02 = 2.25 < 3 for the p_up case
        assert tiers_of(universe({10: {**ASYM, **bad}})).get(10) != "asymmetric", bad
    # not in the top 2%: id 9 has pct 0.9
    assert tiers_of(universe({9: ASYM})).get(9) != "asymmetric"


def test_asymmetric_never_fires_without_its_columns():
    cand = universe({10: {"c": 0.75, "sigma_63d": 0.6}})
    assert "asymmetric" not in tiers_of(cand).values()


def test_asymmetric_takes_one_name_the_highest_c():
    # top 2% of 100 names -> pct > 0.98 -> ids 99 and 100; both qualify, the higher c wins
    cand = universe({100: ASYM, 99: ASYM, 98: ASYM}, n=100)
    cand.loc[99, "c"] = 0.9
    cand.loc[98, "c"] = 0.95  # pct 0.98: outside the top 2% despite the highest c
    t = tiers_of(cand)
    assert [a for a, v in t.items() if v == "asymmetric"] == [99]


def test_held_asymmetric_blocks_a_second_one():
    t = tiers_of(universe({10: ASYM, 3: {}}), positions={3: held(3, "asymmetric")})
    assert t[3] == "asymmetric" and t.get(10) != "asymmetric"


# ---------------------------------------------------------------- supports cadence
def test_regime_and_act_weeks():
    assert is_regime_week(date(2021, 1, 4), CFG) and not is_act_week(date(2021, 1, 4), CFG)
    assert is_act_week(date(2021, 1, 11), CFG) and not is_regime_week(date(2021, 1, 11), CFG)
    assert is_regime_week(date(2021, 1, 18), CFG) and not is_act_week(date(2021, 1, 18), CFG)
    assert is_act_week(date(2021, 1, 25), CFG)


def sup_cand(gld: dict | None = None) -> pd.DataFrame:
    return frame({
        100: {"ticker": "GLD", "asset_class": "etf", **({"p_sma200": 0.9} if gld is None else gld)},
        101: {"ticker": "DBC", "asset_class": "etf", "p_sma200": 0.9},
        102: {"ticker": "IEF", "asset_class": "etf"},
    })  # fmt: skip


def hold_etfs(*tickers: str) -> dict[int, Position]:
    return {200 + i: held(200 + i, "supports", t) for i, t in enumerate(tickers)}


def test_supports_first_run_sets_from_quadrant():
    inp = make_input(sup_cand(), regime=Regime("goldilocks", 0.1, 0.0))
    d = supports(inp, CFG)
    assert d.tickers == {"bond": "IEF", "commodity": "GLD", "broad": "VTI"}
    assert d.state.supports_set == "goldilocks" and d.state.supports_read == "goldilocks"
    assert d.switches == ()


def test_supports_regime_week_stores_read_without_switching():
    st = EngineState(supports_set="goldilocks", supports_read="goldilocks")
    inp = make_input(sup_cand(), positions=hold_etfs("IEF", "GLD"), state=st,
                     session=date(2021, 1, 18), regime=Regime("reflation", 0.1, 0.0))  # fmt: skip
    d = supports(inp, CFG)
    assert d.state.supports_read == "reflation" and d.state.supports_set == "goldilocks"
    assert d.switches == () and d.tickers["bond"] == "IEF" and d.tickers["commodity"] == "GLD"


@pytest.mark.parametrize(
    "session", [date(2021, 1, 25), date(2021, 1, 26)]
)  # Monday, holiday-style Tuesday
def test_supports_act_week_switches(session):
    # read reflation != set goldilocks: bond IEF -> SHY (default), commodity GLD -> DBC (reflation)
    st = EngineState(supports_set="goldilocks", supports_read="reflation")
    inp = make_input(sup_cand(), positions=hold_etfs("IEF", "GLD"), state=st, session=session,
                     regime=Regime("reflation", 0.1, 0.0))  # fmt: skip
    d = supports(inp, CFG)
    assert d.switches == (("bond", "IEF", "SHY"), ("commodity", "GLD", "DBC"))
    assert d.reasons == (Reason.EXIT_SUPPORT_SWITCH,) * 2
    assert d.tickers == {"bond": "SHY", "commodity": "DBC", "broad": "VTI"}
    assert d.state.supports_set == "reflation"


def test_supports_non_monday_cycle_does_nothing():
    st = EngineState(supports_set="goldilocks", supports_read="reflation")
    inp = make_input(sup_cand(), positions=hold_etfs("IEF", "GLD"), state=st, monday=False,
                     session=date(2021, 1, 27), regime=Regime("reflation", 0.9, 5.0))  # fmt: skip
    d = supports(inp, CFG)
    assert d.switches == () and d.state == st
    assert d.tickers["bond"] == "IEF" and d.tickers["commodity"] == "GLD"


def test_supports_tlt_stress_override_on_act_week_only():
    st = EngineState(supports_set="goldilocks", supports_read="goldilocks")
    kw = dict(positions=hold_etfs("IEF", "GLD"), state=st)
    r = Regime("goldilocks", 0.6, 0)
    stressed = make_input(sup_cand(), session=date(2021, 1, 25), regime=r, **kw)
    assert supports(stressed, CFG).switches == (("bond", "IEF", "TLT"),)
    calm = make_input(
        sup_cand(), session=date(2021, 1, 25), regime=Regime("goldilocks", 0.59, 0), **kw
    )
    assert supports(calm, CFG).switches == ()
    off_week = make_input(
        sup_cand(), session=date(2021, 1, 18), regime=Regime("goldilocks", 0.9, 0), **kw
    )
    assert supports(off_week, CFG).switches == ()


def test_supports_tlt_reverts_when_stress_ends_on_next_act_week():
    st = EngineState(supports_set="goldilocks", supports_read="goldilocks")
    inp = make_input(sup_cand(), positions=hold_etfs("TLT", "GLD"), state=st,
                     session=date(2021, 1, 25), regime=Regime("goldilocks", 0.2, 0))  # fmt: skip
    assert supports(inp, CFG).switches == (("bond", "TLT", "IEF"),)


def test_commodity_bought_low_gate():
    def gate(gld):
        inp = make_input(sup_cand(gld))
        return supports(inp, CFG).buy_allowed

    assert gate({"p_sma200": 1.0})["commodity"] is True  # price <= SMA200 (boundary)
    assert gate({"p_sma200": 1.2, "mr_z": -1.0})["commodity"] is True  # z <= -1
    assert gate({"p_sma200": 1.2, "mr_z": -0.5})["commodity"] is False
    assert gate({"p_sma200": 1.2})["commodity"] is False  # z missing
    assert gate({})["commodity"] is False  # both missing
    b = gate({"p_sma200": 1.2})
    assert b["bond"] is True and b["broad"] is True


def test_asymmetric_zero_median_sigma_is_never_inf_eligible():
    cand = universe({10: ASYM, **{i: {"sigma_63d": 0.0} for i in range(1, 10)}})
    assert tiers_of(cand).get(10) != "asymmetric"
