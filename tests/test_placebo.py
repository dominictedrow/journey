"""Placebo exhibits: circular-shift covariate placebo and random-date restriction placebo."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
import pytest

from chokepoint.experiments import placebo as pl

LEAD = "acp_advisories.panama.draft_neopanamax_ft_lead2w"
STATE = "gatun.panama.lake_level_ft"


def _frame(weeks: pd.DatetimeIndex, name: str, values, offset_days) -> pd.DataFrame:
    offsets = pd.to_timedelta(np.broadcast_to(offset_days, len(weeks)), unit="D")
    return pd.DataFrame(
        {
            "week_start": weeks,
            "feature": name,
            "value": np.asarray(values, dtype="float64"),
            "available_at": weeks - offsets,
        }
    )


@pytest.fixture
def two_features(sunday_weeks) -> pd.DataFrame:
    weeks = sunday_weeks("2022-01-02", 60)
    rng = np.random.default_rng(1)
    lead = _frame(weeks, LEAD, rng.normal(48, 1, 60), 14)
    # A sparse state feature with gaps and a varying publication lag.
    keep = np.ones(40, dtype=bool)
    keep[[5, 6, 7, 20, 31]] = False
    state_weeks = sunday_weeks("2022-03-06", 40)[keep]
    lags = -rng.integers(1, 20, size=len(state_weeks))
    state = _frame(state_weeks, STATE, rng.normal(80, 2, len(state_weeks)), lags)
    frame = pd.concat([lead, state], ignore_index=True)
    frame["feature"] = frame["feature"].astype("string")
    return frame


def _offsets(frame: pd.DataFrame) -> pd.Series:
    return frame["week_start"] - frame["available_at"]


# --------------------------------------------------------------------------------------
# circular_shift
# --------------------------------------------------------------------------------------


def test_circular_shift_preserves_schema_counts_and_values(two_features):
    shifted = pl.circular_shift(two_features, 17)
    assert list(shifted.columns) == list(two_features.columns)
    assert (shifted.dtypes == two_features.dtypes).all()
    assert shifted["feature"].value_counts().to_dict() == (
        two_features["feature"].value_counts().to_dict()
    )
    for name in (LEAD, STATE):
        before = Counter(two_features.loc[two_features["feature"] == name, "value"])
        after = Counter(shifted.loc[shifted["feature"] == name, "value"])
        assert before == after
        # The rows really moved, and no week is duplicated.
        moved = shifted.loc[shifted["feature"] == name, "week_start"]
        assert not moved.duplicated().any()
        assert (moved.to_numpy() != two_features.loc[
            two_features["feature"] == name, "week_start"].to_numpy()).any()
    # Each row keeps its own publication offset.
    pd.testing.assert_series_equal(_offsets(shifted), _offsets(two_features))
    # Weeks stay inside each feature's own span.
    for name, block in shifted.groupby("feature"):
        original = two_features.loc[two_features["feature"] == name, "week_start"]
        assert block["week_start"].min() >= original.min()
        assert block["week_start"].max() <= original.max()


def test_circular_shift_identity_at_zero_and_grid_length(two_features):
    pd.testing.assert_frame_equal(pl.circular_shift(two_features, 0), two_features)
    lengths = pl.feature_grid_lengths(two_features)
    assert lengths == {LEAD: 60, STATE: 40}
    for name, length in lengths.items():
        only = pl.circular_shift(two_features, length, feature_names=[name])
        pd.testing.assert_frame_equal(only, two_features)
    pd.testing.assert_frame_equal(pl.circular_shift(two_features, 120), two_features)
    pd.testing.assert_frame_equal(pl.circular_shift(two_features, -120), two_features)


def test_circular_shift_unnamed_feature_untouched(two_features):
    shifted = pl.circular_shift(two_features, 9, feature_names=[LEAD])
    state = two_features["feature"] == STATE
    pd.testing.assert_frame_equal(shifted.loc[state], two_features.loc[state])
    assert (shifted.loc[~state, "week_start"] != two_features.loc[~state, "week_start"]).any()


def test_circular_shift_rolls_gap_pattern(two_features):
    k = 11
    shifted = pl.circular_shift(two_features, k, feature_names=[STATE])
    original = two_features.loc[two_features["feature"] == STATE]
    first = original["week_start"].min()
    length = 40
    before = set(((original["week_start"] - first) / pd.Timedelta(days=7)).astype(int))
    after_rows = shifted.loc[shifted["feature"] == STATE]
    after = set(((after_rows["week_start"] - first) / pd.Timedelta(days=7)).astype(int))
    assert after == {(p + k) % length for p in before}
    missing_before = set(range(length)) - before
    missing_after = set(range(length)) - after
    assert missing_after == {(p + k) % length for p in missing_before}
    # The value at position p moves to p + k (mod L), with its offset.
    by_pos = original.assign(pos=((original["week_start"] - first) / pd.Timedelta(days=7)))
    for _, row in by_pos.iterrows():
        new_week = first + pd.Timedelta(days=7 * ((int(row["pos"]) + k) % length))
        hit = after_rows.loc[after_rows["week_start"] == new_week]
        assert len(hit) == 1
        assert hit["value"].iloc[0] == row["value"]
        assert hit["available_at"].iloc[0] == new_week - (row["week_start"] - row["available_at"])


# --------------------------------------------------------------------------------------
# draw_shifts
# --------------------------------------------------------------------------------------


def test_draw_shifts_reproducible_and_bounded():
    a = pl.draw_shifts(200, 500, min_shift=26, seed=3)
    b = pl.draw_shifts(200, 500, min_shift=26, seed=3)
    c = pl.draw_shifts(200, 500, min_shift=26, seed=4)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a.min() >= 26 and a.max() <= 174
    assert a.min() == 26 and a.max() == 174  # both ends reachable with 500 draws
    assert np.issubdtype(a.dtype, np.integer)
    assert set(pl.draw_shifts(52, 50, min_shift=26, seed=0)) == {26}
    with pytest.raises(ValueError, match="no room"):
        pl.draw_shifts(51, 5, min_shift=26, seed=0)


# --------------------------------------------------------------------------------------
# run_circular_placebo
# --------------------------------------------------------------------------------------


@pytest.fixture
def driven_panel(sunday_weeks):
    weeks = sunday_weeks("2021-01-03", 200)
    rng = np.random.default_rng(7)
    x = np.zeros(200)
    for t in range(1, 200):
        x[t] = 0.6 * x[t - 1] + rng.normal()
    y = 30.0 + 4.0 * x + rng.normal(0, 0.3, 200)
    weekly = pd.DataFrame({"portid": "chokepoint2", "week_start": weeks, "n_total": y})
    feats = _frame(weeks, LEAD, 48.0 + x, 14)
    return weekly, feats


def test_true_alignment_beats_every_shift(driven_panel):
    weekly, feats = driven_panel
    result = pl.run_circular_placebo(
        weekly, feats, n_shifts=5, seed=0,
        chokepoints=["chokepoint2"], horizons=[2], min_train=100, step=4,
    )
    assert list(result.columns) == list(pl.PLACEBO_COLUMNS)
    assert len(result) == 6
    truth = result.loc[result["draw"] == -1]
    assert len(truth) == 1 and int(truth["shift"].iloc[0]) == 0
    placebos = result.loc[result["draw"] >= 0]
    assert (placebos["shift"] >= 26).all() and (placebos["shift"] <= 174).all()
    assert (placebos["refused"] == "").all()
    assert (result["n_origins"] > 20).all()
    true_wape = float(truth["wape"].iloc[0])
    assert (placebos["wape"] > true_wape).all()

    summary = pl.placebo_summary(result)
    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["true_wape"] == pytest.approx(true_wape)
    assert row["p_value"] == pytest.approx(1 / 6)
    assert row["n_placebo"] == 5 and row["n_refused"] == 0
    assert row["placebo_mean"] > true_wape
    assert row["placebo_p05"] > true_wape


def test_unreachable_shift_is_recorded_not_dropped(driven_panel, sunday_weeks):
    weekly, feats = driven_panel
    # A sparse state feature: three rows early, one at the very end, published 8 weeks late.
    weeks = sunday_weeks("2021-01-03", 200)
    sparse_weeks = weeks[[0, 1, 2, 199]]
    sparse = _frame(sparse_weeks, STATE, [80.0, 81.0, 82.0, 83.0], -56)
    frame = pd.concat([feats, sparse], ignore_index=True)
    # A shift of 194 moves the early rows to weeks 194-196: published after every origin.
    result = pl.run_circular_placebo(
        weekly, frame, n_shifts=0, shifts=[194, 50],
        chokepoints=["chokepoint2"], horizons=[2], min_train=100, step=4,
    )
    refused = result.loc[result["shift"] == 194]
    assert len(refused) == 1
    assert refused["wape"].isna().all()
    assert STATE in refused["refused"].iloc[0]
    ok = result.loc[result["shift"] == 50]
    assert ok["wape"].notna().all() and (ok["refused"] == "").all()
    summary = pl.placebo_summary(result).iloc[0]
    assert summary["n_refused"] == 1 and summary["n_placebo"] == 1


# --------------------------------------------------------------------------------------
# random-date placebo
# --------------------------------------------------------------------------------------


@pytest.fixture
def weekly_y(sunday_weeks):
    weeks = sunday_weeks("2015-01-04", 520)
    rng = np.random.default_rng(11)
    season = 3.0 * np.sin(2 * np.pi * np.arange(520) / 52.18)
    return pd.Series(100.0 + season + rng.normal(0, 2.0, 520), index=weeks)


def _two_episodes(index: pd.DatetimeIndex) -> pd.Series:
    flag = pd.Series(0, index=index, dtype="int64")
    flag.iloc[200:215] = 1
    flag.iloc[400:420] = 1
    return flag


def test_restriction_indicator_and_episodes(sunday_weeks):
    weeks = sunday_weeks("2023-01-01", 12)
    drafts = [50.0, 49.0, 48.0, 50.5, 44.0, 44.0, 44.0]
    frame = pd.concat(
        [
            _frame(weeks[[0, 1, 2, 3, 6, 7, 8]], LEAD, drafts, 14),
            _frame(weeks, STATE, np.full(12, 10.0), -3),
        ],
        ignore_index=True,
    )
    ind = pl.restriction_indicator(frame, weeks=weeks)
    assert ind.tolist() == [0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0]
    assert ind.index.equals(weeks)
    own = pl.restriction_indicator(frame)
    assert own.index[0] == weeks[0] and own.index[-1] == weeks[8]
    assert pl.episodes(ind) == [(weeks[1], 2), (weeks[6], 3)]
    assert pl.episodes(pd.Series([1, 1, 0, 1], index=weeks[:4])) == [
        (weeks[0], 2), (weeks[3], 1)
    ]


def test_effect_matches_hand_computation(weekly_y):
    ind = _two_episodes(weekly_y.index)
    baseline = weekly_y.rolling(52).mean().shift(1)
    dev = weekly_y - baseline
    ok = dev.notna()
    on = ind.astype(bool)
    expected = dev[ok & on].mean() - dev[ok & ~on].mean()
    assert pl.effect(weekly_y, ind) == pytest.approx(expected)


def test_planted_drop_is_detected(weekly_y):
    ind = _two_episodes(weekly_y.index)
    y = weekly_y.where(ind == 0, weekly_y * 0.8)
    out = pl.random_date_placebo(y, ind, n_draws=1000, seed=0)
    assert out["n_episodes"] == 2 and out["n_draws"] == 1000
    assert out["placebo_effects"].shape == (1000,)
    assert out["true_effect"] < -15.0
    assert out["p_value"] < 0.05
    assert out["p_value"] == pytest.approx(1 / 1001)


@pytest.mark.parametrize("seed", [0, 1])
def test_noise_is_not_significant(weekly_y, seed):
    ind = _two_episodes(weekly_y.index)
    out = pl.random_date_placebo(weekly_y, ind, n_draws=1000, seed=seed)
    assert out["p_value"] > 0.1


def test_random_date_placebo_reproducible(weekly_y):
    ind = _two_episodes(weekly_y.index)
    a = pl.random_date_placebo(weekly_y, ind, n_draws=300, seed=5)
    b = pl.random_date_placebo(weekly_y, ind, n_draws=300, seed=5)
    c = pl.random_date_placebo(weekly_y, ind, n_draws=300, seed=6)
    np.testing.assert_array_equal(a["placebo_effects"], b["placebo_effects"])
    assert a["p_value"] == b["p_value"]
    assert not np.array_equal(a["placebo_effects"], c["placebo_effects"])


def test_placebo_placements_keep_length_and_season(weekly_y):
    index = weekly_y.index
    true_eps = pl.episodes(_two_episodes(index))
    masks, starts = pl.placebo_indicators(index, true_eps, n_draws=500, seed=2, jitter_weeks=6)
    assert masks.shape == (500, len(index)) and starts.shape == (500, 2)
    for draw in range(500):
        for column, (start, length) in enumerate(true_eps):
            s = starts[draw, column]
            assert 0 <= s <= len(index) - length
            assert masks[draw, s : s + length].all()
            # Season-matched: within jitter (plus a week of calendar drift) of the same
            # week of year.
            week_of_year = index[s].day_of_year
            target = pd.Timestamp(start).day_of_year
            gap = min(abs(week_of_year - target), 365 - abs(week_of_year - target))
            assert gap <= 7 * 7 + 1
    # Moves actually happen, across several years.
    assert len(set(starts[:, 0] // 52)) >= 5
    # Without overlap, each draw flags exactly the total episode length.
    overlap_free = np.abs(starts[:, 0] - starts[:, 1]) >= 20
    assert (masks[overlap_free].sum(axis=1) == 35).all()


def test_random_date_placebo_is_fast(weekly_y):
    import time

    ind = _two_episodes(weekly_y.index)
    started = time.perf_counter()
    pl.random_date_placebo(weekly_y, ind, n_draws=1000, seed=0)
    assert time.perf_counter() - started < 2.0


def test_placebo_summary_counts_distinct_shifts_not_draws():
    """Audit c3: shifts are drawn with replacement, so the summary says how many differ."""
    rows = [{"draw": -1, "shift": 0, "chokepoint": "chokepoint1", "horizon": 2,
             "model": "m", "wape": 5.0, "n_origins": 100, "refused": ""}]
    for draw, shift in enumerate([40, 40, 60, 80, 80]):
        rows.append({"draw": draw, "shift": shift, "chokepoint": "chokepoint1", "horizon": 2,
                     "model": "m", "wape": 6.0, "n_origins": 100, "refused": ""})
    summary = pl.placebo_summary(pd.DataFrame(rows)).iloc[0]
    assert summary["n_placebo"] == 5 and summary["n_distinct_shifts"] == 3
