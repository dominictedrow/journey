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

from qt.common.config import VotePolymarketCfg
from qt.models.votes.data import VotePanel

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
    ) -> None:
        if window_days < 1:
            raise ValueError(f"window_days must be >= 1, got {window_days}")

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

        mkt_flags = np.empty(len(markets), dtype=np.float32)
        for i, m in enumerate(markets):
            if m not in _MARKET_TO_FLAG:
                raise ValueError(f"unknown market {m!r}; expected one of {sorted(_MARKET_TO_FLAG)}")
            mkt_flags[i] = _MARKET_TO_FLAG[m]

        self.panel = panel
        self.poly_features = poly_arr
        self._day_indices = day_arr
        self._market_flags = mkt_flags
        self.window_days = int(window_days)

        self._poly_size = self.window_days * int(poly_arr.shape[1])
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
            + 1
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

    def get_batch(self, indices: np.ndarray) -> torch.Tensor:
        """Return CPU float32 tensor of shape ``(B, in_dim)`` with NaNs preserved."""
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = int(len(idx_arr))
        if bsz == 0:
            return torch.empty((0, self._in_dim), dtype=torch.float32)

        out = np.empty((bsz, self._in_dim), dtype=np.float32)
        w = self.window_days
        o0 = self._poly_size
        o1 = o0 + self._raw_asset_size
        o2 = o1 + self._adj_asset_size
        o3 = o2 + self._raw_market_size
        o4 = o3 + self._adj_market_size
        o5 = o4 + self._news_meta_size

        for row_i, sample_i in enumerate(idx_arr):
            di = int(self._day_indices[sample_i])
            out[row_i, :o0] = self.panel.slice_window(self.poly_features, di, w).reshape(-1)
            out[row_i, o0:o1] = self.panel.slice_window(self.panel.raw_asset, di, w).reshape(-1)
            out[row_i, o1:o2] = self.panel.slice_window(self.panel.adj_asset, di, w).reshape(-1)
            out[row_i, o2:o3] = self.panel.slice_window(self.panel.raw_market, di, w).reshape(-1)
            out[row_i, o3:o4] = self.panel.slice_window(self.panel.adj_market, di, w).reshape(-1)
            out[row_i, o4:o5] = self.panel.slice_window(self.panel.news_meta, di, w).reshape(-1)
            out[row_i, o5] = self._market_flags[sample_i]

        return torch.from_numpy(out)


class VotePolymarket(nn.Module):
    """Phase 9d Polymarket vote MLP — exact architectural clone of the 9a numeric MLP."""

    def __init__(self, in_dim: int, cfg: VotePolymarketCfg, dropout: float = 0.1) -> None:
        super().__init__()
        if in_dim < 1:
            raise ValueError(f"in_dim must be >= 1, got {in_dim}")
        self.in_dim = int(in_dim)
        self.cfg = cfg
        self.skip_connections = bool(cfg.skip_connections)

        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, cfg.hidden),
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
        self.head = nn.Linear(cfg.hidden, NUM_CLASSES)
        self._init_weights()

    def _init_weights(self) -> None:
        gain_name = _init_gain_name(self.cfg.activation)
        hidden_linears: list[nn.Linear] = [self.input_proj[0]]  # type: ignore[list-item]
        for block in self.blocks:
            hidden_linears.append(block[0])  # type: ignore[arg-type]

        if self.cfg.init == "xavier_normal":
            gain = nn.init.calculate_gain(gain_name)
            for lin in hidden_linears:
                nn.init.xavier_normal_(lin.weight, gain=gain)
                nn.init.zeros_(lin.bias)
            nn.init.xavier_normal_(self.head.weight, gain=1.0)
            nn.init.zeros_(self.head.bias)
        elif self.cfg.init == "kaiming_normal":
            for lin in hidden_linears:
                nn.init.kaiming_normal_(lin.weight, nonlinearity=gain_name)
                nn.init.zeros_(lin.bias)
            nn.init.xavier_normal_(self.head.weight, gain=1.0)
            nn.init.zeros_(self.head.bias)
        else:
            raise ValueError(f"unsupported init: {self.cfg.init!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for block in self.blocks:
            h = h + block(h) if self.skip_connections else block(h)
        return self.head(h)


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
