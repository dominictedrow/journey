"""Time-ordered splits with purge + embargo (component doc §5, Q3/Q8, D-050).

Rows are labelled panel rows with a ``decision`` date (T) and a ``known`` date (when the label's
last bar closed). Shuffled k-fold is banned; both schemes keep every test block contiguous in time.

- ``walk_forward``: expanding window, quarterly test blocks. Used for ALL training, the meta
  learner's out-of-fold set and every reported verdict.
- ``cpcv``: combinatorial purged CV. Model selection and overfitting checks ONLY. Its folds are
  tagged ``scheme="cpcv"`` and ``build_oof`` refuses them.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from qt.common.config import ValidationCfg
from qt.validation.holdout import check_scoring, check_training, in_holdout


@dataclass(frozen=True)
class Fold:
    id: int
    scheme: str  # "walk_forward" | "cpcv"
    train_idx: np.ndarray
    test_idx: np.ndarray
    test_blocks: tuple[tuple[np.datetime64, np.datetime64], ...]  # inclusive [start, end] per block


def _days(x) -> np.ndarray:
    return np.asarray(x, dtype="datetime64[D]")


def _purge_mask(
    decision: np.ndarray,
    known: np.ndarray,
    blocks: tuple[tuple[np.datetime64, np.datetime64], ...],
    embargo_end: list[np.datetime64],
) -> np.ndarray:
    """True for rows that may train: label window [decision, known] doesn't touch any test block,
    and decision isn't inside the embargo after a block."""
    keep = np.ones(len(decision), dtype=bool)
    for (s, e), emb in zip(blocks, embargo_end, strict=True):
        overlaps = (decision <= e) & (known >= s)
        embargoed = (decision > e) & (decision <= emb)
        keep &= ~(overlaps | embargoed)
    return keep


def _embargo_end(unique_dates: np.ndarray, block_end: np.datetime64, n_rows: int) -> np.datetime64:
    """The decision date ``n_rows`` unique dates after ``block_end`` (block_end if n_rows == 0)."""
    after = unique_dates[unique_dates > block_end]
    if n_rows == 0 or len(after) == 0:
        return block_end
    return after[min(n_rows, len(after)) - 1]


def _assert_no_leak(decision, known, train_idx, blocks) -> None:
    """Independent of the purge: no training label may be known on/after any test block starts,
    when it was decided before that block. A purge bug can't hide behind this."""
    d, k = decision[train_idx], known[train_idx]
    for s, e in blocks:
        before = d < s
        assert not np.any(k[before] >= s), (
            "training label known after test block start (purge leak)"
        )
        inside = (d >= s) & (d <= e)
        assert not inside.any(), "training row inside a test block"


def walk_forward(decision, known, cfg: ValidationCfg) -> Iterator[Fold]:
    """Expanding-window folds: train on everything before the test block (purged), test it."""
    decision, known = _days(decision), _days(known)
    pre = ~in_holdout(decision, cfg.holdout)
    if not pre.any():
        return
    months = cfg.walk_forward.test_block_months
    s = pd.Timestamp(cfg.walk_forward.first_train_end) + pd.Timedelta(days=1)
    last = pd.Timestamp(decision[pre].max())
    holdout_start = np.datetime64(cfg.holdout.start, "D")
    i = 0
    while s <= last:
        nxt = s + pd.DateOffset(months=months)
        s64 = np.datetime64(s.date(), "D")
        e64 = min(
            np.datetime64((nxt - pd.Timedelta(days=1)).date(), "D"),
            holdout_start - np.timedelta64(1, "D"),
        )
        s, i = nxt, i + 1
        test = np.flatnonzero(pre & (decision >= s64) & (decision <= e64))
        if len(test) == 0:
            continue
        blocks = ((s64, e64),)
        cand = pre & (decision < s64)
        train = np.flatnonzero(cand & _purge_mask(decision, known, blocks, [e64]))
        _assert_no_leak(decision, known, train, blocks)
        check_training(decision[train], cfg.holdout)
        yield Fold(i, "walk_forward", train, test, blocks)


def cpcv(decision, known, cfg: ValidationCfg) -> list[Fold]:
    """N contiguous blocks of pre-holdout dates; each k-subset is a test set (purged, embargoed)."""
    decision, known = _days(decision), _days(known)
    pre = ~in_holdout(decision, cfg.holdout)
    uniq = np.unique(decision[pre])
    n, k = cfg.cpcv.n_blocks, cfg.cpcv.k_test
    if not 0 < k < n or len(uniq) < n:
        raise ValueError(
            f"cpcv needs 0 < k < N and at least N dates (N={n}, k={k}, dates={len(uniq)})"
        )
    groups = np.array_split(uniq, n)
    bounds = [(g[0], g[-1]) for g in groups]
    folds = []
    for fid, test_groups in enumerate(combinations(range(n), k)):
        blocks = tuple(bounds[g] for g in test_groups)
        in_test = np.zeros(len(decision), dtype=bool)
        for s, e in blocks:
            in_test |= (decision >= s) & (decision <= e)
        emb = [_embargo_end(uniq, e, cfg.embargo_rows) for _, e in blocks]
        cand = pre & ~in_test
        train = np.flatnonzero(cand & _purge_mask(decision, known, blocks, emb))
        _assert_no_leak(decision, known, train, blocks)
        check_training(decision[train], cfg.holdout)
        folds.append(Fold(fid, "cpcv", train, np.flatnonzero(pre & in_test), blocks))
    return folds


def cpcv_paths(cfg: ValidationCfg) -> list[list[tuple[int, int]]]:
    """Backtest paths as lists of (block, fold_id): path p uses the p-th fold that tests each block.
    N=6, k=2 -> C(5,1) = 5 paths covering all 6 blocks."""
    n, k = cfg.cpcv.n_blocks, cfg.cpcv.k_test
    by_block: dict[int, list[int]] = {b: [] for b in range(n)}
    for fid, test_groups in enumerate(combinations(range(n), k)):
        for b in test_groups:
            by_block[b].append(fid)
    n_paths = len(by_block[0])
    return [[(b, by_block[b][p]) for b in range(n)] for p in range(n_paths)]


def build_oof(folds: list[Fold], preds: list[np.ndarray], n_rows: int, decision, cfg) -> np.ndarray:
    """Out-of-fold prediction matrix (n_rows x n_out) from walk-forward folds only.

    Each row gets at most one prediction, from a model that never trained on it. CPCV folds are
    refused (they train on the future for some blocks). Rows never tested stay NaN.
    """
    if any(f.scheme != "walk_forward" for f in folds):
        raise ValueError(
            "build_oof only accepts walk-forward folds; CPCV is for model selection only"
        )
    shaped = [
        np.asarray(p, dtype=float).reshape(len(f.test_idx), -1)
        for f, p in zip(folds, preds, strict=True)
    ]
    out = np.full((n_rows, shaped[0].shape[1]), np.nan)
    seen = np.zeros(n_rows, dtype=bool)
    for f, p2 in zip(folds, shaped, strict=True):
        if seen[f.test_idx].any():
            raise ValueError("a row appears in two test blocks")
        if np.intersect1d(f.train_idx, f.test_idx).size:
            raise ValueError("fold trains on its own test rows")
        out[f.test_idx] = p2
        seen[f.test_idx] = True
    check_scoring(np.asarray(decision, dtype="datetime64[D]")[seen], cfg.holdout)
    return out
