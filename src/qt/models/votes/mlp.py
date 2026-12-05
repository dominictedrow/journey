"""Phase 9a MLP vote model and streaming dataset (D-083).

Streams flattened ``window_days`` slices directly from the read-only ``VotePanel`` memmap on a
per-micro-batch basis (no full matrix materialization in RAM). Architecture matches
``docs/components/09_vote_models.md`` §3.1:

    Linear(in_dim, hidden) -> LayerNorm -> act -> Dropout
    layers x [Linear(hidden, hidden) -> LayerNorm -> act -> Dropout]  (no skip by default)
    Linear(hidden, 3)  (3-class softmax vote: down, flat, up)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from qt.common.config import VoteMlpCfg
from qt.models.votes.data import VotePanel

MARKET_FLAGS: dict[str, float] = {"equity": 0.0, "crypto": 1.0}
NUM_CLASSES = 3


def _make_activation(name: str) -> nn.Module:
    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"unsupported activation {name!r}; expected one of ('tanh', 'relu', 'gelu')")


def _init_nonlinearity(activation: str) -> str:
    # PyTorch's calculate_gain / kaiming_normal_ do not accept "gelu"; "relu" is the standard proxy.
    return "relu" if activation == "gelu" else activation


class MlpVoteDataset:
    """Streaming dataset yielding flattened ``(B, in_dim)`` float32 windows from a ``VotePanel``."""

    def __init__(
        self,
        panel: VotePanel,
        day_indices: Sequence[int] | np.ndarray,
        markets: Sequence[str],
        window_days: int = 5,
    ) -> None:
        if window_days < 1:
            raise ValueError(f"window_days must be >= 1, got {window_days}")
        self.panel = panel
        self.day_indices = np.asarray(day_indices, dtype=np.int64)
        self.markets = list(markets)
        if len(self.day_indices) != len(self.markets):
            raise ValueError(
                f"day_indices ({len(self.day_indices)}) and markets ({len(self.markets)}) "
                "must have equal length"
            )
        if len(self.day_indices) > 0 and (
            np.any(self.day_indices < 0) or np.any(self.day_indices >= panel.n_days)
        ):
            raise ValueError(
                f"day_indices must be in [0, {panel.n_days}), "
                f"got min={int(self.day_indices.min())}, max={int(self.day_indices.max())}"
            )
        flags: list[float] = []
        for market in self.markets:
            if market not in MARKET_FLAGS:
                raise ValueError(
                    f"unknown market {market!r}; expected one of {sorted(MARKET_FLAGS)}"
                )
            flags.append(MARKET_FLAGS[market])
        self._market_flags = np.asarray(flags, dtype=np.float32)
        self.window_days = int(window_days)

        w = self.window_days
        a = panel.n_assets
        fa = panel.n_asset_features
        fm = panel.n_market_features
        nm_c = int(panel.news_meta.shape[2])

        self._n_asset = w * a * fa
        self._n_market = w * fm
        self._n_news = w * a * nm_c
        self._in_dim = 2 * self._n_asset + 2 * self._n_market + self._n_news + 1

    @property
    def in_dim(self) -> int:
        return self._in_dim

    def __len__(self) -> int:
        return int(len(self.day_indices))

    def get_batch(self, indices: np.ndarray) -> torch.Tensor:
        """Build a ``(B, in_dim)`` CPU float32 tensor on the fly, preserving NaNs for scaling."""
        idx = np.asarray(indices, dtype=np.int64)
        out = np.empty((len(idx), self._in_dim), dtype=np.float32)
        if len(idx) == 0:
            return torch.from_numpy(out)

        w = self.window_days
        p = self.panel
        s0 = 0
        s1 = s0 + self._n_asset
        s2 = s1 + self._n_asset
        s3 = s2 + self._n_market
        s4 = s3 + self._n_market
        s5 = s4 + self._n_news

        for row_i, sample_i in enumerate(idx):
            di = int(self.day_indices[sample_i])
            out[row_i, s0:s1] = p.slice_window(p.raw_asset, di, w).reshape(-1)
            out[row_i, s1:s2] = p.slice_window(p.adj_asset, di, w).reshape(-1)
            out[row_i, s2:s3] = p.slice_window(p.raw_market, di, w).reshape(-1)
            out[row_i, s3:s4] = p.slice_window(p.adj_market, di, w).reshape(-1)
            out[row_i, s4:s5] = p.slice_window(p.news_meta, di, w).reshape(-1)
            out[row_i, s5] = self._market_flags[sample_i]

        return torch.from_numpy(out)


class VoteMlp(nn.Module):
    """Market-level 3-class MLP vote model (down, flat, up)."""

    def __init__(self, in_dim: int, cfg: VoteMlpCfg, dropout: float = 0.1) -> None:
        super().__init__()
        if in_dim < 1:
            raise ValueError(f"in_dim must be >= 1, got {in_dim}")
        self.in_dim = int(in_dim)
        self.cfg = cfg
        self.skip_connections = cfg.skip_connections

        self.in_proj = nn.Sequential(
            nn.Linear(self.in_dim, cfg.hidden),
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
        nonlin = _init_nonlinearity(self.cfg.activation)
        hidden_linears: list[nn.Linear] = [self.in_proj[0]]  # type: ignore[list-item]
        hidden_linears.extend(block[0] for block in self.blocks)  # type: ignore[misc]

        if self.cfg.init == "xavier_normal":
            gain = nn.init.calculate_gain(nonlin)
            for layer in hidden_linears:
                nn.init.xavier_normal_(layer.weight, gain=gain)
                nn.init.zeros_(layer.bias)
            nn.init.xavier_normal_(self.head.weight, gain=1.0)
            nn.init.zeros_(self.head.bias)
        elif self.cfg.init == "kaiming_normal":
            for layer in hidden_linears:
                nn.init.kaiming_normal_(layer.weight, nonlinearity=nonlin)
                nn.init.zeros_(layer.bias)
            nn.init.kaiming_normal_(self.head.weight, nonlinearity="linear")
            nn.init.zeros_(self.head.bias)
        else:
            raise ValueError(
                f"unsupported init {self.cfg.init!r}; "
                "expected 'xavier_normal' or 'kaiming_normal'"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for block in self.blocks:
            h = h + block(h) if self.skip_connections else block(h)
        return self.head(h)
