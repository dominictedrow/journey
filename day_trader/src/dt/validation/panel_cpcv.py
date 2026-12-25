"""Multi-Session Panel Combinatorial Purged Cross-Validation (CPCV) & PBO."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np

from dt.common.calendar import ET
from dt.common.config import ValidationCfg


@dataclass(frozen=True)
class PanelCpcvSplit:
    """Single CPCV(N, k) train/test split with explicit purge and embargo exclusions."""

    split_id: int
    test_groups: tuple[int, ...]
    train_indices: np.ndarray
    test_indices: np.ndarray
    purged_indices: np.ndarray
    embargoed_indices: np.ndarray


@dataclass(frozen=True)
class PanelCpcvPath:
    """Reconstructed complete OOS backtest path spanning all N session groups."""

    path_id: int
    group_to_split: dict[int, int]
    test_indices: np.ndarray


@dataclass(frozen=True)
class PboResult:
    """Probability of Backtest Overfitting (Bailey et al., 2014) across CPCV splits."""

    pbo: float
    logits: np.ndarray
    oos_ranks: np.ndarray
    selected_trials: np.ndarray


class PanelCpcv:
    """Multi-Session Panel CPCV(N, k) with purge + embargo and phi backtest path reconstruction."""

    def __init__(
        self,
        n_groups: int = 6,
        n_test_groups: int = 2,
        purge_minutes: int = 30,
        embargo_minutes: int = 60,
    ) -> None:
        if n_groups < 3:
            raise ValueError(f"n_groups must be >= 3, got {n_groups}")
        if not (1 <= n_test_groups < n_groups):
            raise ValueError(
                f"n_test_groups ({n_test_groups}) must satisfy 1 <= k < n_groups ({n_groups})"
            )
        if purge_minutes < 0 or embargo_minutes < 0:
            raise ValueError("purge_minutes and embargo_minutes must be non-negative")

        self.n_groups = n_groups
        self.n_test_groups = n_test_groups
        self.purge_minutes = purge_minutes
        self.embargo_minutes = embargo_minutes

    @classmethod
    def from_config(cls, cfg: ValidationCfg) -> PanelCpcv:
        return cls(
            n_groups=cfg.cpcv_groups,
            n_test_groups=cfg.cpcv_test_groups,
            purge_minutes=cfg.purge_minutes,
            embargo_minutes=cfg.embargo_minutes,
        )

    @property
    def num_splits(self) -> int:
        return math.comb(self.n_groups, self.n_test_groups)

    @property
    def num_paths(self) -> int:
        return math.comb(self.n_groups - 1, self.n_test_groups - 1)

    def _assign_session_groups(self, timestamps_utc: Sequence[datetime]) -> np.ndarray:
        """Partition whole XNYS (America/New_York) trading sessions into N contiguous groups."""
        if len(timestamps_utc) == 0:
            raise ValueError("timestamps_utc cannot be empty")
        session_dates: list[date] = [ts.astimezone(ET).date() for ts in timestamps_utc]
        unique_sessions = sorted(set(session_dates))
        if len(unique_sessions) < self.n_groups:
            raise ValueError(
                f"Need at least {self.n_groups} distinct trading sessions, "
                f"got {len(unique_sessions)}"
            )

        # Split sorted sessions into N contiguous chunks as evenly as possible
        chunks = np.array_split(np.arange(len(unique_sessions)), self.n_groups)
        date_to_group: dict[date, int] = {}
        for g_idx, chunk in enumerate(chunks):
            for s_idx in chunk:
                date_to_group[unique_sessions[int(s_idx)]] = g_idx

        return np.asarray([date_to_group[d] for d in session_dates], dtype=np.int64)

    @staticmethod
    def _contiguous_blocks(groups: tuple[int, ...]) -> list[tuple[int, int]]:
        """Merge adjacent group indices into contiguous (start_group, end_group) blocks."""
        sorted_g = sorted(groups)
        blocks: list[tuple[int, int]] = []
        start = sorted_g[0]
        prev = sorted_g[0]
        for g in sorted_g[1:]:
            if g == prev + 1:
                prev = g
            else:
                blocks.append((start, prev))
                start = g
                prev = g
        blocks.append((start, prev))
        return blocks

    def split(
        self,
        timestamps_utc: Sequence[datetime],
        label_end_utc: Sequence[datetime] | None = None,
    ) -> list[PanelCpcvSplit]:
        """Generate all ``C(N, k)`` purged + embargoed splits over whole trading sessions."""
        ts_list = list(timestamps_utc)
        n = len(ts_list)
        ts_sec = np.asarray([t.timestamp() for t in ts_list], dtype=np.float64)

        purge_sec = float(self.purge_minutes) * 60.0
        embargo_sec = float(self.embargo_minutes) * 60.0

        if label_end_utc is not None:
            if len(label_end_utc) != n:
                raise ValueError("label_end_utc length must match timestamps_utc")
            end_sec = np.asarray([t.timestamp() for t in label_end_utc], dtype=np.float64)
            # Enforce at least purge_sec horizon
            end_sec = np.maximum(end_sec, ts_sec + purge_sec)
        else:
            end_sec = ts_sec + purge_sec

        group_ids = self._assign_session_groups(ts_list)
        all_idx = np.arange(n, dtype=np.int64)

        splits: list[PanelCpcvSplit] = []
        for split_id, test_groups in enumerate(
            itertools.combinations(range(self.n_groups), self.n_test_groups)
        ):
            is_test = np.isin(group_ids, test_groups)
            test_idx = all_idx[is_test]

            is_purged = np.zeros(n, dtype=bool)
            is_embargoed = np.zeros(n, dtype=bool)

            for g_start, g_end in self._contiguous_blocks(test_groups):
                block_mask = (group_ids >= g_start) & (group_ids <= g_end)
                t_start = float(ts_sec[block_mask].min())
                t_end = float(ts_sec[block_mask].max())

                # Purge: any non-test sample whose [ts_i, end_i] overlaps [t_start, t_end]
                # or falls within purge_sec before test start
                overlap = (~is_test) & (ts_sec <= t_end) & (end_sec >= t_start)
                is_purged |= overlap

                # Embargo: any non-test sample strictly after t_end within embargo_sec
                emb = (~is_test) & (ts_sec > t_end) & (ts_sec <= t_end + embargo_sec)
                is_embargoed |= emb

            train_mask = (~is_test) & (~is_purged) & (~is_embargoed)
            splits.append(
                PanelCpcvSplit(
                    split_id=split_id,
                    test_groups=tuple(test_groups),
                    train_indices=all_idx[train_mask],
                    test_indices=test_idx,
                    purged_indices=all_idx[is_purged],
                    embargoed_indices=all_idx[is_embargoed],
                )
            )
        return splits

    def reconstruct_paths(
        self,
        timestamps_utc: Sequence[datetime],
        splits: Sequence[PanelCpcvSplit] | None = None,
    ) -> list[PanelCpcvPath]:
        """Reconstruct the exact ``phi = C(N-1, k-1)`` complete OOS backtest paths."""
        if splits is None:
            splits = self.split(timestamps_utc)
        group_ids = self._assign_session_groups(timestamps_utc)
        phi = self.num_paths

        # For each group g in 0..N-1, collect all split_ids where g is in test_groups.
        # By combinatorics, every group appears in exactly phi = C(N-1, k-1) splits.
        group_splits: dict[int, list[int]] = {g: [] for g in range(self.n_groups)}
        for sp in splits:
            for g in sp.test_groups:
                group_splits[g].append(sp.split_id)

        for g, sp_list in group_splits.items():
            if len(sp_list) != phi:
                raise RuntimeError(
                    f"Group {g} appeared in {len(sp_list)} splits, expected phi={phi}"
                )

        paths: list[PanelCpcvPath] = []
        for p_idx in range(phi):
            mapping: dict[int, int] = {}
            idx_parts: list[np.ndarray] = []
            for g in range(self.n_groups):
                sp_id = group_splits[g][p_idx]
                mapping[g] = sp_id
                sp_test = splits[sp_id].test_indices
                g_test = sp_test[group_ids[sp_test] == g]
                idx_parts.append(g_test)
            full_idx = np.concatenate(idx_parts) if idx_parts else np.zeros(0, dtype=np.int64)
            paths.append(
                PanelCpcvPath(
                    path_id=p_idx,
                    group_to_split=mapping,
                    test_indices=full_idx,
                )
            )
        return paths


def compute_pbo(
    is_scores: np.ndarray,
    oos_scores: np.ndarray,
) -> PboResult:
    """Compute Probability of Backtest Overfitting (PBO) from ``(S, M)`` IS/OOS score matrices."""
    is_arr = np.asarray(is_scores, dtype=np.float64)
    oos_arr = np.asarray(oos_scores, dtype=np.float64)
    if is_arr.ndim != 2 or is_arr.shape != oos_arr.shape:
        raise ValueError(
            f"is_scores and oos_scores must be matching 2D arrays, "
            f"got {is_arr.shape} vs {oos_arr.shape}"
        )
    n_splits, n_trials = is_arr.shape
    if n_trials < 2:
        raise ValueError("PBO requires at least 2 strategy trials")

    selected = np.argmax(is_arr, axis=1)
    oos_ranks = np.zeros(n_splits, dtype=np.float64)
    logits = np.zeros(n_splits, dtype=np.float64)

    for s in range(n_splits):
        m_star = int(selected[s])
        row = oos_arr[s]
        # Relative rank in (0, 1) using mid-rank tie handling clamped away from {0, 1}
        less = float(np.sum(row < row[m_star]))
        equal = float(np.sum(row == row[m_star]))
        rank_pos = less + 0.5 * equal
        omega = float(np.clip(rank_pos / float(n_trials), 1e-6, 1.0 - 1e-6))
        oos_ranks[s] = omega
        logits[s] = math.log(omega / (1.0 - omega))

    pbo = float(np.mean(logits < 0.0))
    return PboResult(
        pbo=pbo,
        logits=logits,
        oos_ranks=oos_ranks,
        selected_trials=selected,
    )


def make_synthetic_session_timestamps(
    session_dates: Sequence[date],
    bars_per_session: int = 390,
) -> list[datetime]:
    """Helper generating UTC 1m bar close timestamps for synthetic testing."""
    out: list[datetime] = []
    for d in session_dates:
        start_et = datetime(d.year, d.month, d.day, 9, 31, tzinfo=ET)
        for m in range(bars_per_session):
            out.append((start_et + timedelta(minutes=m)).astimezone(ET).astimezone())
    return out
