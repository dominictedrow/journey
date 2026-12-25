"""Strictly causal FeaturePipeline assembling exact tensors for all 7 specialists & Graphormer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from dt.common.calendar import IntradaySessionCalendar
from dt.common.config import DtSettings, load_settings
from dt.features.geometry_entropy import (
    causal_bures_manifold_features,
    causal_fdispen,
    causal_levy_area_rsig,
)
from dt.features.sp_complex import (
    compute_abdi_ranaldo_edge_spread,
    compute_countdown_clocks,
    compute_es_spy_basis_zscore,
    compute_fcix_dispersion,
    compute_letf_rebalance_flow,
    compute_vix1d_term_structure,
)
from dt.features.stationarity import apply_tffd_causal, causal_modwt_db4

_EPS = 1e-9


@dataclass(frozen=True)
class FeatureBundle:
    """Strictly causal decision-time feature bundle at bar index ``t``."""

    decision_ts_utc: datetime
    fredformer_input: np.ndarray  # (128, 36) float32
    sundial_input: np.ndarray  # (128, 16) float32
    cgcma_bars: np.ndarray  # (32, 24) float32
    macro_regime_state: np.ndarray  # (24,) float32
    deltalag_panel: np.ndarray  # (N<=500, 24, 10) float32
    graphormer_candles: np.ndarray  # (61, 48) float32


def _causal_log_returns(px: np.ndarray) -> np.ndarray:
    arr = np.maximum(np.asarray(px, dtype=np.float64), _EPS)
    out = np.zeros(len(arr), dtype=np.float64)
    if len(arr) > 1:
        out[1:] = np.diff(np.log(arr))
    return out


def _causal_rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    out = np.zeros(n, dtype=np.float64)
    for t in range(n):
        seg = arr[max(0, t - window + 1) : t + 1]
        out[t] = float(np.std(seg))
    return out


def _causal_rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    out = np.zeros(n, dtype=np.float64)
    cs = np.cumsum(arr)
    for t in range(n):
        start = max(0, t - window + 1)
        total = cs[t] - (cs[start - 1] if start > 0 else 0.0)
        out[t] = total / float(t - start + 1)
    return out


def _causal_rolling_slope(x: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    out = np.zeros(n, dtype=np.float64)
    for t in range(n):
        seg = arr[max(0, t - window + 1) : t + 1]
        m = len(seg)
        if m < 2:
            continue
        idx = np.arange(m, dtype=np.float64)
        idx_c = idx - np.mean(idx)
        denom = float(np.dot(idx_c, idx_c))
        if denom > _EPS:
            out[t] = float(np.dot(idx_c, seg - np.mean(seg)) / denom)
    return out


def _slice_left_pad(mat: np.ndarray, end_idx: int, seq_len: int) -> np.ndarray:
    """Extract causal window ending at ``end_idx`` (inclusive), left-padded to ``seq_len``."""
    feat_dim = mat.shape[1]
    out = np.zeros((seq_len, feat_dim), dtype=np.float32)
    start = max(0, end_idx - seq_len + 1)
    seg = mat[start : end_idx + 1]
    m = len(seg)
    if m > 0:
        out[seq_len - m :] = seg.astype(np.float32)
    return out


def build_deltalag_panel(
    stock_panel_raw: np.ndarray | None,
    end_idx: int,
    *,
    lookback_bars: int = 24,
    stock_feat_dim: int = 10,
    max_stocks: int = 500,
    pm_priors: Sequence[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Build strictly causal cross-sectionally z-scored quote-synced stock panel ``(N, T, F)``.

    ``stock_panel_raw`` has shape ``(T_total, N, F_raw)`` where each bar ``t`` is computed
    strictly from NBBO quote midpoints and volumes at bar ``t``. Cross-sectional z-scoring
    is applied independently at each historical bar ``s <= end_idx`` and clipped to ``[-3, 3]``.
    """
    if stock_panel_raw is None or stock_panel_raw.size == 0:
        return np.zeros((min(max_stocks, 16), lookback_bars, stock_feat_dim), dtype=np.float32)

    raw = np.asarray(stock_panel_raw, dtype=np.float64)
    if raw.ndim != 3:
        raise ValueError(f"stock_panel_raw must have shape (T, N, F); got {raw.shape}")

    _, n_stocks_raw, f_raw = raw.shape
    n_stocks = min(n_stocks_raw, max_stocks)
    start = max(0, end_idx - lookback_bars + 1)
    seg = raw[start : end_idx + 1, :n_stocks, :]  # (m, N, f_raw)
    m = seg.shape[0]

    out = np.zeros((n_stocks, lookback_bars, stock_feat_dim), dtype=np.float32)
    # Cross-sectionally z-score each bar strictly at that bar (zero cross-time leakage)
    use_f = min(f_raw, stock_feat_dim)
    for t_rel in range(m):
        frame = seg[t_rel, :, :use_f].copy()  # (N, use_f)
        valid_mask = np.all(np.isfinite(frame), axis=1)
        frame = np.where(np.isfinite(frame), frame, 0.0)
        if np.any(valid_mask):
            mu = np.mean(frame[valid_mask], axis=0, keepdims=True)
            sd = np.std(frame[valid_mask], axis=0, keepdims=True)
            z = np.where(sd > 1e-8, (frame - mu) / np.maximum(sd, 1e-8), 0.0)
            z = np.clip(z, -3.0, 3.0)
            z[~valid_mask] = 0.0
        else:
            z = np.zeros_like(frame)
        out[:, lookback_bars - m + t_rel, :use_f] = z.astype(np.float32)

    # Inject PIT portfolio_manager priors into trailing feature slots when dimensions allow
    if pm_priors and use_f < stock_feat_dim:
        n_pri = min(len(pm_priors), n_stocks)
        for i in range(n_pri):
            pr = pm_priors[i]
            if stock_feat_dim - use_f >= 1:
                out[i, :, -1] = float(np.clip(pr.get("conviction", 0.0), -3.0, 3.0))
            if stock_feat_dim - use_f >= 2:
                out[i, :, -2] = float(np.clip(pr.get("meta_score", 0.0), -3.0, 3.0))

    return out


class FeaturePipeline:
    """Strictly causal end-to-end feature generator feeding all 7 specialists & Graphormer."""

    def __init__(
        self,
        settings: DtSettings | None = None,
        *,
        calendar: IntradaySessionCalendar | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.calendar = calendar or IntradaySessionCalendar(
            exchange=self.settings.data.calendar.exchange,
            flat_by_et=self.settings.data.calendar.flat_by_et,
            early_flat_by_et=self.settings.data.calendar.early_flat_by_et,
            moc_cutoff_et=self.settings.data.calendar.moc_cutoff_et,
        )

    def compute_feature_matrix(
        self,
        es_bars: pd.DataFrame,
        *,
        spy_close: np.ndarray | None = None,
        zn_close: np.ndarray | None = None,
        jpy_close: np.ndarray | None = None,
        vix: np.ndarray | None = None,
        vix1d: np.ndarray | None = None,
        vix9d: np.ndarray | None = None,
        sector_returns: np.ndarray | None = None,
        stock_returns: np.ndarray | None = None,
        stock_weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[datetime]]:
        """Compute a strictly causal ``(T, 48)`` master candle feature matrix from bar series.

        Every column at row ``t`` depends ONLY on inputs at indices ``0..t``.
        """
        if es_bars.empty:
            return np.zeros((0, 48), dtype=np.float32), []

        ts_col = "released_at" if "released_at" in es_bars.columns else "ts"
        timestamps = [
            pd.Timestamp(x).to_pydatetime() for x in pd.to_datetime(es_bars[ts_col], utc=True)
        ]
        n = len(timestamps)

        o = es_bars["open"].to_numpy(dtype=np.float64)
        h = es_bars["high"].to_numpy(dtype=np.float64)
        low = es_bars["low"].to_numpy(dtype=np.float64)
        c = es_bars["close"].to_numpy(dtype=np.float64)
        v = es_bars["volume"].to_numpy(dtype=np.float64)

        log_c = np.log(np.maximum(c, _EPS))
        ret_1m = _causal_log_returns(c)
        hl_range = np.log(np.maximum(h, _EPS) / np.maximum(low, _EPS))
        oc_body = np.log(np.maximum(c, _EPS) / np.maximum(o, _EPS))
        log_vol = np.log1p(np.maximum(v, 0.0))

        # Stationarity: fixed-d causal T-FFD + causal db4 MODWT (4 details + 1 approx)
        tffd_035 = apply_tffd_causal(log_c, 0.35)
        tffd_055 = apply_tffd_causal(log_c, 0.55)
        modwt_d, modwt_a = causal_modwt_db4(ret_1m, levels=4)

        # Rolling realized vol & momentum (strictly causal)
        rv_5 = _causal_rolling_std(ret_1m, 5)
        rv_15 = _causal_rolling_std(ret_1m, 15)
        rv_60 = _causal_rolling_std(ret_1m, 60)
        mom_5 = _causal_rolling_mean(ret_1m, 5)
        mom_15 = _causal_rolling_mean(ret_1m, 15)
        mom_60 = _causal_rolling_mean(ret_1m, 60)

        # Cross-asset series with safe neutral defaults
        ratio = self.settings.data.tier_c_free.yahoo.basis_ratio_spy_to_es
        spy_c = spy_close if spy_close is not None else (c / ratio)
        zn_c = zn_close if zn_close is not None else np.ones(n, dtype=np.float64) * 110.0
        jpy_c = jpy_close if jpy_close is not None else np.ones(n, dtype=np.float64) * 0.0065
        vix_s = vix if vix is not None else np.full(n, 16.0, dtype=np.float64)
        v1d_s = vix1d if vix1d is not None else np.full(n, 14.0, dtype=np.float64)
        v9d_s = vix9d if vix9d is not None else np.full(n, 15.0, dtype=np.float64)

        spy_ret = _causal_log_returns(spy_c)
        zn_ret = _causal_log_returns(zn_c)
        jpy_ret = _causal_log_returns(jpy_c)
        v1d_ret = _causal_log_returns(v1d_s)

        # Geometry & Entropy (all strictly causal)
        fdispen = causal_fdispen(ret_1m)
        rsig_in = np.column_stack([ret_1m, spy_ret, zn_ret, v1d_ret])
        rsig = causal_levy_area_rsig(rsig_in)  # (n, 6)

        if sector_returns is None:
            # Synthesize deterministic 11-sector fallback from available series if omitted
            sec_mat = np.column_stack(
                [ret_1m, spy_ret, zn_ret, jpy_ret, hl_range, oc_body,
                 modwt_d[0], modwt_d[1], modwt_d[2], modwt_d[3], modwt_a]
            )
        else:
            sec_mat = np.asarray(sector_returns, dtype=np.float64)
        bures = causal_bures_manifold_features(sec_mat)

        # S&P Complex
        basis = compute_es_spy_basis_zscore(c, spy_c)
        vix_ts = compute_vix1d_term_structure(v1d_s, vix_s, v9d_s, timestamps)
        clocks = compute_countdown_clocks(timestamps, calendar=self.calendar)

        # Cumulative return from first bar of sequence (or session open)
        cum_ret_open = np.log(np.maximum(c, _EPS) / max(float(o[0]), _EPS))
        letf_flow = compute_letf_rebalance_flow(cum_ret_open, clocks["minutes_to_1550_moc"])
        edge_spread = compute_abdi_ranaldo_edge_spread(o, h, low, c)

        if stock_returns is not None:
            fcix = compute_fcix_dispersion(stock_returns, weights=stock_weights)
        else:
            fcix = compute_fcix_dispersion(sec_mat)

        # Assemble exact 48 causal channels
        cols = [
            ret_1m,                           # 0
            hl_range,                         # 1
            oc_body,                          # 2
            log_vol,                          # 3
            tffd_035,                         # 4
            tffd_055,                         # 5
            modwt_d[0],                       # 6
            modwt_d[1],                       # 7
            modwt_d[2],                       # 8
            modwt_d[3],                       # 9
            modwt_a,                          # 10
            rv_5,                             # 11
            rv_15,                            # 12
            rv_60,                            # 13
            mom_5,                            # 14
            mom_15,                           # 15
            mom_60,                           # 16
            spy_ret,                          # 17
            zn_ret,                           # 18
            jpy_ret,                          # 19
            v1d_ret,                          # 20
            fdispen,                          # 21
            rsig[:, 0],                       # 22
            rsig[:, 1],                       # 23
            rsig[:, 2],                       # 24
            rsig[:, 3],                       # 25
            rsig[:, 4],                       # 26
            rsig[:, 5],                       # 27
            bures["bures_velocity"],          # 28
            bures["absorption_ratio"],        # 29
            bures["top_eig_share"],           # 30
            basis["basis_zscore"],            # 31
            vix_ts["vix1d_unfrozen_ratio"],   # 32
            vix_ts["vix9d_vix_ratio"],        # 33
            vix_ts["vix1d_frozen_flag"].astype(np.float64),  # 34
            fcix["fcix_corr"],                # 35
            fcix["fcix_dispersion"],          # 36
            letf_flow,                        # 37
            edge_spread,                      # 38
            clocks["minutes_to_macro"] / 390.0,      # 39
            clocks["minutes_to_1550_moc"] / 390.0,   # 40
            clocks["minutes_to_1555_flat"] / 390.0,  # 41
            cum_ret_open,                     # 42
            basis["basis_raw"],               # 43
            _causal_rolling_slope(log_c, 5),  # 44
            _causal_rolling_slope(log_c, 30), # 45
            _causal_rolling_slope(log_c, 120),# 46
            np.log(np.maximum(vix_s, 1.0)),   # 47
        ]
        mat = np.column_stack(cols)
        mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return mat, timestamps

    def assemble_at(
        self,
        es_bars: pd.DataFrame,
        bar_idx: int,
        *,
        spy_close: np.ndarray | None = None,
        zn_close: np.ndarray | None = None,
        jpy_close: np.ndarray | None = None,
        vix: np.ndarray | None = None,
        vix1d: np.ndarray | None = None,
        vix9d: np.ndarray | None = None,
        sector_returns: np.ndarray | None = None,
        stock_returns: np.ndarray | None = None,
        stock_weights: np.ndarray | None = None,
        stock_panel_raw: np.ndarray | None = None,
        pm_regime: dict[str, Any] | None = None,
        pm_priors: Sequence[dict[str, Any]] | None = None,
        polymarket: dict[str, dict[str, float]] | None = None,
    ) -> FeatureBundle:
        """Assemble all downstream model tensors strictly at decision bar ``bar_idx``."""
        if bar_idx < 0 or bar_idx >= len(es_bars):
            raise IndexError(f"bar_idx {bar_idx} out of bounds for {len(es_bars)} bars")

        # Hard slice inputs to [:bar_idx + 1] so future rows are never even passed in
        sl = slice(0, bar_idx + 1)
        master, timestamps = self.compute_feature_matrix(
            es_bars.iloc[sl],
            spy_close=spy_close[sl] if spy_close is not None else None,
            zn_close=zn_close[sl] if zn_close is not None else None,
            jpy_close=jpy_close[sl] if jpy_close is not None else None,
            vix=vix[sl] if vix is not None else None,
            vix1d=vix1d[sl] if vix1d is not None else None,
            vix9d=vix9d[sl] if vix9d is not None else None,
            sector_returns=sector_returns[sl] if sector_returns is not None else None,
            stock_returns=stock_returns[sl] if stock_returns is not None else None,
            stock_weights=stock_weights,
        )

        mcfg = self.settings.models
        f_seq = mcfg.fredformer.seq_len       # 128
        f_ch = mcfg.fredformer.in_channels    # 36
        s_seq = mcfg.sundial_flow.seq_len     # 128
        s_ch = mcfg.sundial_flow.in_channels  # 16
        c_seq = mcfg.cgcma.bar_seq_len        # 32
        c_ch = mcfg.cgcma.bar_feat_dim        # 24
        g_nodes = mcfg.graphormer.past_candles + 1  # 61
        g_dim = mcfg.graphormer.candle_feat_dim     # 48

        fredformer_in = _slice_left_pad(master[:, :f_ch], bar_idx, f_seq)
        sundial_in = _slice_left_pad(master[:, :s_ch], bar_idx, s_seq)
        cgcma_bars = _slice_left_pad(master[:, :c_ch], bar_idx, c_seq)
        graphormer_candles = _slice_left_pad(master[:, :g_dim], bar_idx, g_nodes)

        # MacroHFT 24-dim regime state: 3-scale slopes/vols + complex + PM regime + Polymarket
        state_dim = mcfg.macro_regime.state_dim  # 24
        row = master[bar_idx]
        macro_state = np.zeros(state_dim, dtype=np.float32)
        base_vals = [
            row[44], row[45], row[46],        # 5m, 30m, 120m slopes
            row[11], row[12], row[13],        # 5m, 15m, 60m realized vols
            row[21],                          # FDispEn
            row[28], row[29],                 # Bures velocity, Absorption Ratio
            row[31],                          # ES-SPY basis zscore
            row[32], row[33], row[34],        # VIX1D/VIX unfrozen, VIX9D/VIX, frozen flag
            row[35], row[36],                 # FCIX corr, dispersion
            row[37], row[38],                 # LETF flow, EDGE spread
            row[39], row[40], row[41],        # Countdown clocks
        ]
        # PM regime & polymarket tail (4 dims -> total 24)
        reg = (pm_regime or {}).get("regime", pm_regime or {})
        hmm_calm = float(reg.get("hmm_calm") or 0.33)
        hmm_stress = float(reg.get("hmm_stress") or 0.0)
        stress_score = float(reg.get("stress_score") or 0.0)
        poly_delta = 0.0
        if polymarket:
            deltas = [v.get("delta_60m", 0.0) for v in polymarket.values()]
            poly_delta = float(np.mean(deltas)) if deltas else 0.0
        base_vals.extend([hmm_calm, hmm_stress, stress_score, poly_delta])
        n_fill = min(state_dim, len(base_vals))
        macro_state[:n_fill] = np.asarray(base_vals[:n_fill], dtype=np.float32)

        deltalag_panel = build_deltalag_panel(
            stock_panel_raw[sl] if stock_panel_raw is not None else None,
            bar_idx,
            lookback_bars=mcfg.deltalag.lookback_bars,
            stock_feat_dim=mcfg.deltalag.stock_feat_dim,
            max_stocks=mcfg.deltalag.max_stocks,
            pm_priors=pm_priors,
        )

        return FeatureBundle(
            decision_ts_utc=timestamps[bar_idx],
            fredformer_input=fredformer_in,
            sundial_input=sundial_in,
            cgcma_bars=cgcma_bars,
            macro_regime_state=macro_state,
            deltalag_panel=deltalag_panel,
            graphormer_candles=graphormer_candles,
        )
