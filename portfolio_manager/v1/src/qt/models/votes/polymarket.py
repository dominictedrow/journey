"""Phase 9d Polymarket vote model (doc 09 §6.3; D-083, D-085).

Exact 9a MLP clone taking a 5-day window of PIT Polymarket macro-bucket features
(``prob``, ``dp_1d``, ``dp_5d``, ``dp_20d``, ``log_vol``, ``available`` per bucket)
concatenated directly with the 5-day numeric vote panel features and scalar market flag.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from qt.common.config import VotePolymarketCfg
from qt.models.votes.data import VotePanel, build_mlp_cross_section_tables

DAYS_PER_MONTH = 30.4375
NUM_CLASSES = 3
_MARKET_TO_FLAG: dict[str, float] = {"equity": 0.0, "crypto": 1.0}


def _make_activation(name: str) -> nn.Module:
    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"unsupported activation: {name!r}")


def _init_gain_name(activation: str) -> str:
    if activation == "gelu":
        return "relu"
    if activation in ("tanh", "relu"):
        return activation
    raise ValueError(f"unsupported activation: {activation!r}")


class PolymarketVoteDataset:
    """Streaming dataset concatenating Polymarket bucket windows with 9a numeric features.

    Conforms to :class:`qt.models.train.streaming.StreamingDataset`.
    """

    def __init__(
        self,
        panel: VotePanel,
        poly_features: np.ndarray,
        day_indices: Sequence[int] | np.ndarray,
        markets: Sequence[str],
        window_days: int = 5,
        *,
        input_mode: str = "full",
        return_dict: bool = False,
        cs_tables: dict[str, np.ndarray] | None = None,
    ) -> None:
        if window_days < 1:
            raise ValueError(f"window_days must be >= 1, got {window_days}")
        if input_mode not in ("full", "cross_section"):
            raise ValueError(f"input_mode must be 'full' or 'cross_section', got {input_mode!r}")

        poly_arr = np.asarray(poly_features)
        if poly_arr.ndim != 2:
            raise ValueError(f"poly_features must be 2D (T, F_poly), got shape {poly_arr.shape}")
        if poly_arr.shape[0] != panel.n_days:
            raise ValueError(
                f"poly_features.shape[0] ({poly_arr.shape[0]}) != panel.n_days ({panel.n_days})"
            )

        day_arr = np.asarray(day_indices, dtype=np.int64)
        if day_arr.ndim != 1:
            raise ValueError(f"day_indices must be 1D, got shape {day_arr.shape}")
        if len(day_arr) != len(markets):
            raise ValueError(
                f"day_indices length ({len(day_arr)}) != markets length ({len(markets)})"
            )
        if len(day_arr) > 0 and (int(day_arr.min()) < 0 or int(day_arr.max()) >= panel.n_days):
            raise ValueError(
                f"day_indices out of bounds for panel.n_days={panel.n_days}: "
                f"[{int(day_arr.min())}, {int(day_arr.max())}]"
            )

        mkt_list = list(markets)
        mkt_flags = np.empty(len(mkt_list), dtype=np.float32)
        for i, m in enumerate(mkt_list):
            if m not in _MARKET_TO_FLAG:
                raise ValueError(f"unknown market {m!r}; expected one of {sorted(_MARKET_TO_FLAG)}")
            mkt_flags[i] = _MARKET_TO_FLAG[m]

        self.panel = panel
        self.poly_features = poly_arr
        self._day_indices = day_arr
        self._markets = mkt_list
        self._market_flags = mkt_flags
        self.window_days = int(window_days)
        self.input_mode = input_mode
        self.return_dict = bool(return_dict)
        self._eq_sessions = panel.equity_session_indices()
        self._cs_tables: dict[str, np.ndarray] | None = None

        self._poly_size = self.window_days * int(poly_arr.shape[1])
        flag_extra = 0 if self.return_dict else 1

        if input_mode == "cross_section":
            tables = cs_tables if cs_tables is not None else build_mlp_cross_section_tables(panel)
            self._cs_tables = tables
            self._cs_size = self.window_days * int(tables["equity"].shape[1])
            self._raw_asset_size = 0
            self._adj_asset_size = 0
            self._raw_market_size = 0
            self._adj_market_size = 0
            self._news_meta_size = 0
            self._numeric_size = self._cs_size + flag_extra
        else:
            self._cs_size = 0
            self._raw_asset_size = self.window_days * int(np.prod(panel.raw_asset.shape[1:]))
            self._adj_asset_size = self.window_days * int(np.prod(panel.adj_asset.shape[1:]))
            self._raw_market_size = self.window_days * int(np.prod(panel.raw_market.shape[1:]))
            self._adj_market_size = self.window_days * int(np.prod(panel.adj_market.shape[1:]))
            self._news_meta_size = self.window_days * int(np.prod(panel.news_meta.shape[1:]))
            self._numeric_size = (
                self._raw_asset_size
                + self._adj_asset_size
                + self._raw_market_size
                + self._adj_market_size
                + self._news_meta_size
                + flag_extra
            )
        self._in_dim = self._poly_size + self._numeric_size

    @property
    def poly_dim(self) -> int:
        return self._poly_size

    @property
    def numeric_dim(self) -> int:
        return self._numeric_size

    @property
    def in_dim(self) -> int:
        return self._in_dim

    def __len__(self) -> int:
        return int(len(self._day_indices))

    def get_batch(self, indices: np.ndarray) -> torch.Tensor | dict[str, torch.Tensor]:
        """Return ``(B, in_dim)`` tensor or ``{x, market_flag}`` dict, preserving NaNs."""
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = int(len(idx_arr))
        if bsz == 0:
            empty_x = torch.empty((0, self._in_dim), dtype=torch.float32)
            if self.return_dict:
                return {"x": empty_x, "market_flag": torch.empty((0,), dtype=torch.float32)}
            return empty_x

        out = np.empty((bsz, self._in_dim), dtype=np.float32)
        w = self.window_days
        p = self.panel
        has_eq_skip = len(self._eq_sessions) < p.n_days
        o0 = self._poly_size

        if self._cs_tables is not None:
            o1 = o0 + self._cs_size
            for row_i, sample_i in enumerate(idx_arr):
                di = int(self._day_indices[sample_i])
                mkt = self._markets[sample_i]
                use_eq = mkt == "equity" and has_eq_skip
                tbl = self._cs_tables[mkt]
                if use_eq:
                    pw = p.slice_window_sessions(self.poly_features, di, w, self._eq_sessions)
                    cw = p.slice_window_sessions(tbl, di, w, self._eq_sessions)
                else:
                    pw = p.slice_window(self.poly_features, di, w)
                    cw = p.slice_window(tbl, di, w)
                out[row_i, :o0] = pw.reshape(-1)
                out[row_i, o0:o1] = cw.reshape(-1)
                if not self.return_dict:
                    out[row_i, o1] = self._market_flags[sample_i]
        else:
            o1 = o0 + self._raw_asset_size
            o2 = o1 + self._adj_asset_size
            o3 = o2 + self._raw_market_size
            o4 = o3 + self._adj_market_size
            o5 = o4 + self._news_meta_size

            for row_i, sample_i in enumerate(idx_arr):
                di = int(self._day_indices[sample_i])
                mkt = self._markets[sample_i]
                use_eq = mkt == "equity" and has_eq_skip
                if use_eq:
                    pw = p.slice_window_sessions(self.poly_features, di, w, self._eq_sessions)
                    ra = p.slice_window_sessions(p.raw_asset, di, w, self._eq_sessions)
                    aa = p.slice_window_sessions(p.adj_asset, di, w, self._eq_sessions)
                    rm = p.slice_window_sessions(p.raw_market, di, w, self._eq_sessions)
                    am = p.slice_window_sessions(p.adj_market, di, w, self._eq_sessions)
                    nm = p.slice_window_sessions(p.news_meta, di, w, self._eq_sessions)
                else:
                    pw = p.slice_window(self.poly_features, di, w)
                    ra = p.slice_window(p.raw_asset, di, w)
                    aa = p.slice_window(p.adj_asset, di, w)
                    rm = p.slice_window(p.raw_market, di, w)
                    am = p.slice_window(p.adj_market, di, w)
                    nm = p.slice_window(p.news_meta, di, w)
                out[row_i, :o0] = pw.reshape(-1)
                out[row_i, o0:o1] = ra.reshape(-1)
                out[row_i, o1:o2] = aa.reshape(-1)
                out[row_i, o2:o3] = rm.reshape(-1)
                out[row_i, o3:o4] = am.reshape(-1)
                out[row_i, o4:o5] = nm.reshape(-1)
                if not self.return_dict:
                    out[row_i, o5] = self._market_flags[sample_i]

        x_t = torch.from_numpy(out)
        if self.return_dict:
            mf = torch.from_numpy(self._market_flags[idx_arr].copy())
            return {"x": x_t, "market_flag": mf}
        return x_t


class VotePolymarket(nn.Module):
    """Phase 9d Polymarket vote MLP with dedicated Polymarket branch and separate market heads."""

    def __init__(
        self,
        in_dim: int,
        cfg: VotePolymarketCfg,
        dropout: float = 0.1,
        *,
        poly_dim: int | None = None,
    ) -> None:
        super().__init__()
        if in_dim < 1:
            raise ValueError(f"in_dim must be >= 1, got {in_dim}")
        self.in_dim = int(in_dim)
        self.cfg = cfg
        self.skip_connections = bool(cfg.skip_connections)
        self.separate_market_heads = bool(getattr(cfg, "separate_market_heads", False))
        poly_branch_dim = int(getattr(cfg, "poly_branch_dim", 64))

        use_poly_branch = (
            poly_dim is not None and 0 < int(poly_dim) < self.in_dim and poly_branch_dim > 0
        )
        self.poly_dim = int(poly_dim) if use_poly_branch and poly_dim is not None else 0
        self.poly_branch_dim = poly_branch_dim if use_poly_branch else 0
        num_in_dim = self.in_dim - self.poly_dim if use_poly_branch else self.in_dim

        self.input_proj = nn.Sequential(
            nn.Linear(num_in_dim, cfg.hidden),
            nn.LayerNorm(cfg.hidden),
            _make_activation(cfg.activation),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(cfg.hidden, cfg.hidden),
                    nn.LayerNorm(cfg.hidden),
                    _make_activation(cfg.activation),
                    nn.Dropout(dropout),
                )
                for _ in range(cfg.layers)
            ]
        )
        self.poly_proj: nn.Sequential | None = (
            nn.Sequential(
                nn.Linear(self.poly_dim, self.poly_branch_dim),
                nn.LayerNorm(self.poly_branch_dim),
                _make_activation(cfg.activation),
                nn.Dropout(dropout),
            )
            if use_poly_branch
            else None
        )
        penult_dim = cfg.hidden + self.poly_branch_dim
        self.head = nn.Linear(penult_dim, NUM_CLASSES)
        if self.separate_market_heads:
            self.head_crypto_weight: nn.Parameter | None = nn.Parameter(
                torch.empty(NUM_CLASSES, penult_dim)
            )
            self.head_crypto_bias: nn.Parameter | None = nn.Parameter(torch.zeros(NUM_CLASSES))
        else:
            self.register_parameter("head_crypto_weight", None)
            self.register_parameter("head_crypto_bias", None)
        self._init_weights()

    def _init_weights(self) -> None:
        gain_name = _init_gain_name(self.cfg.activation)
        hidden_linears: list[nn.Linear] = [self.input_proj[0]]  # type: ignore[list-item]
        for block in self.blocks:
            hidden_linears.append(block[0])  # type: ignore[arg-type]
        if self.poly_proj is not None:
            hidden_linears.append(self.poly_proj[0])  # type: ignore[arg-type]

        if self.cfg.init == "xavier_normal":
            gain = nn.init.calculate_gain(gain_name)
            for lin in hidden_linears:
                nn.init.xavier_normal_(lin.weight, gain=gain)
                nn.init.zeros_(lin.bias)
            nn.init.xavier_normal_(self.head.weight, gain=1.0)
            nn.init.zeros_(self.head.bias)
            if self.head_crypto_weight is not None and self.head_crypto_bias is not None:
                nn.init.xavier_normal_(self.head_crypto_weight, gain=1.0)
                nn.init.zeros_(self.head_crypto_bias)
        elif self.cfg.init == "kaiming_normal":
            for lin in hidden_linears:
                nn.init.kaiming_normal_(lin.weight, nonlinearity=gain_name)
                nn.init.zeros_(lin.bias)
            nn.init.xavier_normal_(self.head.weight, gain=1.0)
            nn.init.zeros_(self.head.bias)
            if self.head_crypto_weight is not None and self.head_crypto_bias is not None:
                nn.init.xavier_normal_(self.head_crypto_weight, gain=1.0)
                nn.init.zeros_(self.head_crypto_bias)
        else:
            raise ValueError(f"unsupported init: {self.cfg.init!r}")

    def forward(
        self,
        x: torch.Tensor,
        market_flag: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.poly_proj is not None:
            x_poly = x[:, : self.poly_dim]
            x_num = x[:, self.poly_dim :]
            h = self.input_proj(x_num)
            for block in self.blocks:
                h = h + block(h) if self.skip_connections else block(h)
            h_poly = self.poly_proj(x_poly)
            penult = torch.cat([h, h_poly], dim=-1)
        else:
            h = self.input_proj(x)
            for block in self.blocks:
                h = h + block(h) if self.skip_connections else block(h)
            penult = h

        logits_eq = self.head(penult)
        if (
            self.head_crypto_weight is not None
            and self.head_crypto_bias is not None
            and market_flag is not None
        ):
            logits_cr = F.linear(penult, self.head_crypto_weight, self.head_crypto_bias)
            is_crypto = (market_flag.reshape(-1) > 0.5).unsqueeze(-1)
            return torch.where(is_crypto, logits_cr, logits_eq)
        return logits_eq


def check_polymarket_history_months(
    dates: Sequence[Any] | np.ndarray,
    avail_mask: np.ndarray,
    min_months: float = 6.0,
) -> tuple[bool, float]:
    """Check whether PIT Polymarket bucket coverage spans at least ``min_months``.

    Parameters
    ----------
    dates:
        Sequence or array of timestamps/dates aligned with ``avail_mask``.
    avail_mask:
        1D boolean/numeric array where ``> 0`` indicates coverage on that day, or 2D ``(T, B)``
        array where a day counts as available if ``np.any(avail_mask > 0, axis=1)``.
    min_months:
        Minimum required calendar span in months (default ``6.0``).

    Returns
    -------
    tuple[bool, float]
        ``(meets_gate, span_months)`` using ``(max_avail_date - min_avail_date).days / 30.4375``.
    """
    mask = np.asarray(avail_mask)
    if mask.ndim == 2:
        day_avail = np.any(mask > 0, axis=1)
    elif mask.ndim == 1:
        day_avail = mask > 0
    else:
        raise ValueError(f"avail_mask must be 1D or 2D, got ndim={mask.ndim}")

    n_dates = len(dates)
    if n_dates != len(day_avail):
        raise ValueError(
            f"dates length ({n_dates}) != avail_mask length ({len(day_avail)})"
        )

    avail_indices = np.flatnonzero(day_avail)
    if len(avail_indices) < 2:
        return False, 0.0

    avail_dates = [dates[int(i)] for i in avail_indices]
    ts = pd.to_datetime(avail_dates, utc=True)
    span_days = (ts.max() - ts.min()).days
    span_months = float(span_days) / DAYS_PER_MONTH
    return span_months >= min_months, span_months
