"""Triple-barrier labels: hand calcs, routing and no-lookahead (component doc §4, §10)."""

import math

import numpy as np
import pytest

from qt.common.config import load
from qt.labels.barrier import (
    benchmark_for,
    ewma_sigma,
    excess_log_returns,
    label_asset,
    triple_barrier,
)

CFG = load().config.labels
H, M, SPAN, MINP = 5, 1.5, 63, 63
N_HIST = 80  # history rows before the decision row T


def _prefix(seed: int = 0) -> np.ndarray:
    """N_HIST + 1 log returns of a calm, non-degenerate history (r[0] NaN slot included)."""
    rng = np.random.default_rng(seed)
    return np.concatenate([[0.0], rng.normal(0.0, 0.01, N_HIST)])


def _closes(log_rets: np.ndarray) -> np.ndarray:
    return 100.0 * np.exp(np.cumsum(log_rets))


def _barrier_at_t(prefix: np.ndarray) -> float:
    """Hand barrier: sigma uses rows <= T only, i.e. exactly the prefix."""
    r = excess_log_returns(_closes(prefix), None)
    sigma_t = ewma_sigma(r, SPAN, MINP)[-1]
    return M * sigma_t * math.sqrt(H)


def _label_path(path_moves, seed: int = 0):
    """Label at T for the given h forward moves, written as multiples of the barrier."""
    pre = _prefix(seed)
    b = _barrier_at_t(pre)
    fwd = np.asarray(path_moves, dtype=float) * b
    lf = triple_barrier(_closes(np.concatenate([pre, fwd])), None, H, M, SPAN, MINP)
    return lf, len(pre) - 1, b


@pytest.mark.parametrize(
    ("moves", "want"),
    [
        ([0.6, 0.6, -0.1, 0.0, 0.0], 1),  # crosses +b on day 2
        ([-0.4, -0.7, 0.9, 0.9, 0.0], -1),  # -b on day 2, later +b doesn't matter
        ([0.3, -0.3, 0.3, -0.3, 0.3], 0),  # never touches
        ([3.0, -9.0, 0.0, 0.0, 0.0], 1),  # gap through +b in one close: that side decides
        ([-2.5, 9.0, 0.0, 0.0, 0.0], -1),  # gap down first
        ([0.2, 0.2, 0.2, 0.2, 0.19], 0),  # ends at 0.99 b: just inside
        ([0.2, 0.2, 0.2, 0.2, 0.21], 1),  # touches on the last day
    ],
)
def test_hand_paths(moves, want):
    lf, t, b = _label_path(moves)
    assert lf.label[t] == want
    assert lf.excess_ret[t] == pytest.approx(sum(moves) * b)
    assert lf.meta_target[t] == pytest.approx(sum(moves) * b / (lf.sigma[t] * math.sqrt(H)))
    assert lf.known_idx[t] == t + H


def test_short_history_has_no_label():
    lf, _, _ = _label_path([0.6, 0.6, 0, 0, 0])
    assert np.isnan(lf.label[: MINP - 1]).all()  # sigma needs 63 returns


def test_horizon_not_elapsed_has_no_label_unless_delisted():
    pre = _prefix()
    closes = _closes(np.concatenate([pre, [0.001, 0.002]]))  # only 2 rows after T
    t = len(pre) - 1
    lf = triple_barrier(closes, None, H, M, SPAN, MINP)
    assert np.isnan(lf.label[t]) and lf.known_idx[t] == -1
    gone = triple_barrier(closes, None, H, M, SPAN, MINP, delisted=True)
    assert gone.label[t] == 0 and gone.known_idx[t] == t + 2  # truncated path, known at last trade
    assert gone.excess_ret[t] == pytest.approx(0.003)


def test_delisting_crash_is_the_final_day():
    pre = _prefix()
    b = _barrier_at_t(pre)
    closes = _closes(
        np.concatenate([pre, [0.0, -3 * b]])
    )  # delisting return appended as last close
    t = len(pre) - 1
    assert triple_barrier(closes, None, H, M, SPAN, MINP, delisted=True).label[t] == -1


def test_missing_bar_in_window_has_no_label():
    pre = _prefix()
    closes = _closes(np.concatenate([pre, [0.001] * H]))
    closes[len(pre) + 1] = np.nan
    lf = triple_barrier(closes, None, H, M, SPAN, MINP)
    assert np.isnan(lf.label[len(pre) - 1])


def test_benchmark_is_subtracted():
    """Same excess path over a moving benchmark gives the same label as over cash."""
    pre = _prefix()
    b = _barrier_at_t(pre)
    moves = np.array([0.6, 0.6, 0, 0, 0]) * b
    excess = np.concatenate([pre, moves])
    bench_lr = np.random.default_rng(7).normal(0.0, 0.02, len(excess))
    bench_lr[0] = 0.0
    bench = _closes(bench_lr)
    asset = bench * np.exp(np.cumsum(excess))
    t = len(pre) - 1
    over_bench = triple_barrier(asset, bench, H, M, SPAN, MINP)
    over_cash = triple_barrier(_closes(excess), None, H, M, SPAN, MINP)
    assert over_bench.label[t] == over_cash.label[t] == 1
    assert over_bench.excess_ret[t] == pytest.approx(over_cash.excess_ret[t])


def test_asset_equal_to_benchmark_has_no_label():
    closes = _closes(np.concatenate([_prefix(), [0.01] * H]))
    lf = triple_barrier(closes, closes, H, M, SPAN, MINP)
    assert np.isnan(lf.label).all()  # zero excess vol: no barrier to cross


def test_no_lookahead():
    """Changing anything after T+h leaves the label at T alone; sigma at T never moves."""
    pre = _prefix()
    fwd = np.array([0.001, -0.002, 0.003, 0.0, 0.001, 0.05, -0.08, 0.02])
    base = _closes(np.concatenate([pre, fwd]))
    t = len(pre) - 1
    a = triple_barrier(base, None, H, M, SPAN, MINP)
    shocked = base.copy()
    shocked[t + H + 1 :] *= 5.0
    b = triple_barrier(shocked, None, H, M, SPAN, MINP)
    assert a.label[t] == b.label[t] and a.excess_ret[t] == b.excess_ret[t]
    assert a.sigma[t] == b.sigma[t]
    early = base.copy()
    early[t + 1 :] *= 2.0  # shocking the window itself moves only rows >= t
    assert triple_barrier(early, None, H, M, SPAN, MINP).sigma[t] == a.sigma[t]


@pytest.mark.parametrize(
    ("cls", "sym", "want"),
    [
        ("equity", "AAPL", "SPY"),
        ("etf", "XLK", "SPY"),
        ("crypto", "BTC/USD", None),
        ("crypto", "ETH", None),
        ("crypto", "SOLUSD", None),
        ("crypto", "DOGE/USD", "BTC"),
    ],
)
def test_benchmark_routing(cls, sym, want):
    assert benchmark_for(cls, sym, CFG) == want


def test_class_horizons_from_config():
    """Crypto uses 7 rows (calendar days), stocks 5 (sessions); the multiplier is 0.75 (D-094)."""
    assert (CFG.horizon["crypto"], CFG.horizon["equity"], CFG.horizon["etf"]) == (7, 5, 5)
    assert set(CFG.barrier_mult.values()) == {0.75}
    closes = _closes(np.concatenate([_prefix(), [0.001] * 10]))
    lf = label_asset(closes, None, "crypto", CFG)
    t = N_HIST
    assert lf.known_idx[t] == t + 7
