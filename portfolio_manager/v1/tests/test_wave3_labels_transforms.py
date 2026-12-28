"""Wave 3 targeted tests: barrier +-inf rejection, chunked label build, streaming transforms."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
import pandas as pd
import pytest

from qt.common.config import load
from qt.features import inputs, transform_tier2
from qt.features.transform_tier1 import OhlcChartImageTransform, PeriodicEncodingTransform
from qt.features.transform_tier2 import (
    GafTransform,
    MtfTransform,
    RecurrencePlotTransform,
    SpectrogramTransform,
)
from qt.features.transform_tier3 import (
    FIBONACCI_RATIOS,
    FibonacciLevelTransform,
    PlaceboLevelTransform,
)
from qt.labels import barrier
from qt.labels import build as labels_build

S = load()
H, M, SPAN, MINP = 5, 1.5, 63, 63


def _calm_closes(n: int = 100, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lr = np.concatenate([[0.0], rng.normal(0.0, 0.01, n - 1)])
    return 100.0 * np.exp(np.cumsum(lr))


# ---------------------------------------------------------------------------
# 1. barrier.py: +-inf / zero / negative / overflow rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_price", [0.0, -5.0, np.inf, -np.inf])
def test_barrier_rejects_nonfinite_and_nonpositive_prices(bad_price: float) -> None:
    closes = _calm_closes(100, seed=1)
    t = 80
    closes[t + 2] = bad_price
    lf = barrier.triple_barrier(closes, None, H, M, SPAN, MINP)

    # Decision row t sees bad_price inside its forward window -> must have no label.
    assert np.isnan(lf.label[t])
    assert np.isnan(lf.excess_ret[t])
    assert np.isnan(lf.meta_target[t])
    assert lf.known_idx[t] == -1

    # No row anywhere may ever contain +-inf or +-1.797e308.
    for arr in (lf.label, lf.excess_ret, lf.meta_target, lf.sigma):
        non_nan = arr[~np.isnan(arr)]
        assert np.all(np.isfinite(non_nan))
        assert np.all(np.abs(non_nan) < 1e300)


@pytest.mark.parametrize("bad_bench", [0.0, np.inf, -np.inf])
def test_barrier_rejects_nonfinite_benchmark_prices(bad_bench: float) -> None:
    asset = _calm_closes(100, seed=2)
    bench = _calm_closes(100, seed=3)
    t = 80
    bench[t + 1] = bad_bench
    lf = barrier.triple_barrier(asset, bench, H, M, SPAN, MINP)

    assert np.isnan(lf.label[t])
    assert lf.known_idx[t] == -1
    for arr in (lf.label, lf.excess_ret, lf.meta_target, lf.sigma):
        non_nan = arr[~np.isnan(arr)]
        assert np.all(np.isfinite(non_nan))
        assert np.all(np.abs(non_nan) < 1e300)


@pytest.mark.parametrize("inf_val", [np.inf, -np.inf])
def test_triple_barrier_rejects_direct_inf_forward_returns(
    monkeypatch: pytest.MonkeyPatch, inf_val: float
) -> None:
    """Even if excess_log_returns yielded +-inf directly, triple_barrier must reject it cleanly."""
    closes = _calm_closes(100, seed=4)
    raw_r = barrier.excess_log_returns(closes, None)
    t = 80
    injected = raw_r.copy()
    injected[t + 2] = inf_val

    monkeypatch.setattr(barrier, "excess_log_returns", lambda _c, _b: injected)
    lf = barrier.triple_barrier(closes, None, H, M, SPAN, MINP)

    assert np.isnan(lf.label[t])
    assert np.isnan(lf.excess_ret[t])
    assert np.isnan(lf.meta_target[t])
    assert lf.known_idx[t] == -1

    for arr in (lf.label, lf.excess_ret, lf.meta_target, lf.sigma):
        non_nan = arr[~np.isnan(arr)]
        assert np.all(np.isfinite(non_nan))
        assert np.all(np.abs(non_nan) < 1e300)


def test_ewma_sigma_sanitizes_inf() -> None:
    r = np.random.default_rng(5).normal(0.0, 0.01, 90)
    r[0] = np.nan
    r[30] = np.inf
    r[31] = -np.inf
    sigma = barrier.ewma_sigma(r, SPAN, MINP)
    non_nan = sigma[~np.isnan(sigma)]
    assert len(non_nan) > 0
    assert np.all(np.isfinite(non_nan))


# ---------------------------------------------------------------------------
# 2. labels/build.py: chunked streaming build
# ---------------------------------------------------------------------------


def _seed_label_build_db(conn: Any, n_days: int = 90) -> tuple[date, date, datetime]:
    """Insert SPY, AAPL, MSFT, and BTC/USD assets + daily bars into a fresh test DB."""
    assets_to_insert = [
        ("SPY", "etf", "SPDR S&P 500"),
        ("AAPL", "equity", "Apple"),
        ("MSFT", "equity", "Microsoft"),
        ("BTC/USD", "crypto", "Bitcoin"),
    ]
    aids: dict[str, int] = {}
    for ticker, cls, name in assets_to_insert:
        row = conn.execute(
            "INSERT INTO assets (ticker, asset_class, name) VALUES (%s, %s, %s) RETURNING asset_id",
            (ticker, cls, name),
        ).fetchone()
        aids[ticker] = int(row[0])

    days = pd.bdate_range("2026-01-02", periods=n_days).date
    rng = np.random.default_rng(11)
    for _ticker, aid in aids.items():
        closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, n_days)))
        for d, c in zip(days, closes, strict=True):
            ts = pd.Timestamp(d, tz="America/New_York") + pd.Timedelta(hours=16)
            rel = ts + pd.Timedelta(minutes=30)
            conn.execute(
                "INSERT INTO raw_prices "
                "(asset_id, timeframe, ts, open, high, low, close, volume, source, released_at) "
                "VALUES (%s, '1d', %s, %s, %s, %s, %s, %s, 'alpaca', %s)",
                (aid, ts.tz_convert(UTC), c, c * 1.01, c * 0.99, c, 1e6, rel.tz_convert(UTC)),
            )
    now = (pd.Timestamp(days[-1], tz="UTC") + pd.Timedelta(days=2)).to_pydatetime()
    return days[0], days[-1], now


def test_labels_build_streams_in_chunks_with_identical_output(
    db_conn: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    since, until, now = _seed_label_build_db(db_conn, n_days=95)

    # Track asset_ids passed to load_bars during chunked build.
    calls: list[list[int] | None] = []
    orig_load_bars = inputs.load_bars

    def _spy_load_bars(*args: Any, **kwargs: Any) -> pd.DataFrame:
        aids = kwargs.get("asset_ids")
        calls.append(None if aids is None else list(aids))
        return orig_load_bars(*args, **kwargs)

    monkeypatch.setattr(inputs, "load_bars", _spy_load_bars)

    written_chunked = labels_build.build(db_conn, S, since, until, now=now, chunk_size=2)
    assert written_chunked > 0
    # Must never load the entire universe with asset_ids=None.
    assert all(c is not None for c in calls)
    # After the initial special/benchmark load, each chunk has <= chunk_size assets.
    assert any(len(c) <= 2 for c in calls[1:] if c is not None)

    rows_chunked = db_conn.execute(
        "SELECT decision_at, asset_id, label_name, label, meta_target, "
        "excess_ret, sigma, known_at FROM labels WHERE version = %s "
        "ORDER BY label_name, asset_id, decision_at",
        (S.config.labels.version,),
    ).fetchall()

    # Re-run under version + 1 with a single large chunk -> must produce identical rows.
    next_v = S.config.labels.version + 1
    s_next = replace(
        S,
        config=S.config.model_copy(
            update={"labels": S.config.labels.model_copy(update={"version": next_v})}
        ),
    )
    written_single = labels_build.build(db_conn, s_next, since, until, now=now, chunk_size=100)
    assert written_single == written_chunked

    rows_single = db_conn.execute(
        "SELECT decision_at, asset_id, label_name, label, meta_target, "
        "excess_ret, sigma, known_at FROM labels WHERE version = %s "
        "ORDER BY label_name, asset_id, decision_at",
        (next_v,),
    ).fetchall()
    assert rows_chunked == rows_single

    # Both triple_barrier and market_cash labels must be present.
    label_names = {r[2] for r in rows_chunked}
    assert label_names == {labels_build.LABEL_NAME, labels_build.MARKET_NAME}


def test_labels_build_invalid_chunk_size_raises(db_conn: Any) -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        labels_build.build(db_conn, S, date(2026, 1, 1), date(2026, 1, 10), chunk_size=0)


# ---------------------------------------------------------------------------
# 3. Tier 1 streaming equivalence
# ---------------------------------------------------------------------------


def test_periodic_transform_frame_matches_encode_array() -> None:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=30, freq="B", tz="UTC")
    df = pd.DataFrame(
        {
            "asof": dates,
            "asset_id": ["AAPL"] * 30,
            "feature_name": ["ret_1d"] * 30,
            "feature_version": [1] * 30,
            "value": rng.normal(0.0, 1.0, 30),
        }
    )
    t = PeriodicEncodingTransform(n_freqs=3, mode="quantile")
    params = t.fit(df)
    expanded = t.transform_frame(df, params, version=2)

    u = t._scale_to_unit(df, params)
    enc = t.encode_array(u)
    assert list(expanded.columns) == list(df.columns)
    assert len(expanded) == len(df) * 6
    assert (expanded["feature_version"] == 2).all()
    for ch in range(6):
        np.testing.assert_allclose(
            expanded["value"].to_numpy()[ch * 30 : (ch + 1) * 30],
            enc[:, ch],
            rtol=1e-12,
            atol=1e-12,
        )


def test_ohlc_apply_streams_without_materializing_transform_ohlcv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(9)
    dates = pd.date_range("2024-01-01", periods=25, freq="B")
    records: list[dict[str, Any]] = []
    for asset in ("AAPL", "MSFT"):
        price = 100.0
        for dt in dates:
            o = price
            c = max(1.0, o * (1.0 + rng.normal(0.0, 0.02)))
            hi = max(o, c) * 1.01
            lo = min(o, c) * 0.99
            vol = float(rng.uniform(1e5, 2e6))
            for fn, val in (("open", o), ("high", hi), ("low", lo), ("close", c), ("volume", vol)):
                records.append(
                    {
                        "asof": dt,
                        "asset_id": asset,
                        "feature_name": fn,
                        "feature_version": 1,
                        "value": val,
                    }
                )
            price = c
    long_df = pd.DataFrame(records)
    t = OhlcChartImageTransform(window=8, height=16)
    params = t.fit(long_df)

    # Compute reference summaries via transform_ohlcv before monkeypatching it away.
    wide = (
        long_df.groupby(["asof", "asset_id", "feature_name"], sort=False)["value"]
        .last()
        .unstack("feature_name")
        .reset_index()
    )
    ref_images = t.transform_ohlcv(wide, params)
    ref_means = {k: float(img[1].mean()) for k, img in ref_images.items()}
    expected = np.array(
        [ref_means[(a, s)] for a, s in zip(long_df["asof"], long_df["asset_id"], strict=True)],
        dtype=float,
    )

    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("apply() must stream instead of calling transform_ohlcv()")

    monkeypatch.setattr(t, "transform_ohlcv", _forbid)
    got = t.apply(long_df, params).to_numpy()
    np.testing.assert_array_equal(got, expected)


# ---------------------------------------------------------------------------
# 4. Tier 2 streaming equivalence & no panel materialization in apply()
# ---------------------------------------------------------------------------


def _make_tier2_panel(n_days: int = 45, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D", tz="UTC")
    records: list[dict[str, Any]] = []
    for asset_id in (1, 2):
        for feat in ("ret_1d", "vol_20d"):
            vals = np.sin(0.2 * np.arange(n_days) + asset_id) + rng.normal(0.0, 0.1, n_days)
            for dt, val in zip(dates, vals, strict=True):
                records.append(
                    {
                        "asof": dt,
                        "asset_id": asset_id,
                        "feature_name": feat,
                        "feature_version": 1,
                        "value": float(val),
                    }
                )
    return pd.DataFrame(records)


@pytest.mark.parametrize(
    "transform",
    [
        GafTransform(window=8, method="summation"),
        GafTransform(window=8, method="difference"),
        GafTransform(window=8, method="both"),
        MtfTransform(window=8, n_bins=6),
        RecurrencePlotTransform(window=8, threshold_quantile=0.25, soft=False),
        RecurrencePlotTransform(window=8, threshold_quantile=0.25, soft=True),
        SpectrogramTransform(window=16, nperseg=8, noverlap=4, mode="stft"),
        SpectrogramTransform(window=16, nperseg=8, noverlap=4, mode="morlet"),
    ],
    ids=lambda t: f"{t.name}_{getattr(t, 'method', getattr(t, 'mode', getattr(t, 'soft', '')))}",
)
def test_tier2_apply_streams_without_transform_panel_and_matches_reference(
    transform: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _make_tier2_panel(n_days=45)
    train = rows[rows["asof"] <= pd.Timestamp("2024-01-25", tz="UTC")]
    params = transform.fit(train)

    # Compute exact reference from transform_panel.
    panel = transform.transform_panel(rows, params)
    if isinstance(transform, GafTransform):
        tri_k = 1 if transform.window > 1 else 0
        tri_r, tri_c = np.triu_indices(transform.window, k=tri_k)
        ref = np.mean(panel[:, :, tri_r, tri_c], axis=(1, 2), dtype=np.float64)
    else:
        ref = np.mean(panel, axis=(1, 2), dtype=np.float64)

    # Force small chunk size to exercise multi-chunk streaming AND forbid full-panel calls.
    monkeypatch.setattr(transform_tier2, "_WINDOW_CHUNK_SIZE", 7)

    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("apply() must not materialize full panel/series tensor")

    monkeypatch.setattr(transform, "transform_panel", _forbid)
    monkeypatch.setattr(transform, "transform_series", _forbid)

    got = transform.apply(rows, params).to_numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-7)


# ---------------------------------------------------------------------------
# 5. Tier 3 streaming fit / apply / transform_matrix / transform_frame
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "transform",
    [
        FibonacciLevelTransform(window=10, primary_ratio=None),
        FibonacciLevelTransform(window=10, primary_ratio=FIBONACCI_RATIOS[3]),
        PlaceboLevelTransform(window=10, primary_ratio=None),
    ],
    ids=["fib_nearest", "fib_primary", "placebo_nearest"],
)
def test_tier3_streaming_fit_and_apply_match_batch_without_full_raw_matrix(
    transform: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _make_tier2_panel(n_days=40, seed=13)
    train = rows[rows["asof"] <= pd.Timestamp("2024-01-25", tz="UTC")]

    # Compute batch reference mean/std from compute_raw_distances.
    raw_train = transform.compute_raw_distances(train)
    raw_all = transform.compute_raw_distances(rows)

    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("fit/apply/transform_matrix must stream without compute_raw_distances")

    monkeypatch.setattr(type(transform), "compute_raw_distances", _forbid)

    params = transform.fit(train)
    for feat, grp in train.groupby("feature_name", sort=False):
        pos = train.index.get_indexer(grp.index)
        for j in range(len(transform.ratios)):
            col = raw_train[pos, j]
            finite = col[np.isfinite(col)]
            np.testing.assert_allclose(params.stats[str(feat)].mean[j], np.mean(finite), rtol=1e-12)
            np.testing.assert_allclose(
                params.stats[str(feat)].std[j], np.std(finite, ddof=0), rtol=1e-12
            )

    mat = transform.transform_matrix(rows, params)
    ser = transform.apply(rows, params).to_numpy()
    frame = transform.transform_frame(rows, params, version=5)

    if transform.primary_ratio is not None:
        idx = params.ratios.index(transform.primary_ratio)
        np.testing.assert_array_equal(ser, mat[:, idx])
    else:
        nearest = np.argmin(np.abs(raw_all), axis=1)
        np.testing.assert_array_equal(ser, mat[np.arange(len(rows)), nearest])

    assert len(frame) == len(rows) * len(params.ratios)
    assert list(frame.columns) == list(rows.columns)
    for j in range(len(params.ratios)):
        np.testing.assert_array_equal(
            frame["value"].to_numpy()[j * len(rows) : (j + 1) * len(rows)],
            mat[:, j],
        )
