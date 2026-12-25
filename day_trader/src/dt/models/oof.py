"""Purged + Embargoed Walk-Forward Out-of-Fold (OOF) splitter, trainer, and cache helpers.

Enforces strict non-overlapping label horizons between training and test folds:
- Purge: removes any training sample whose label interval ``[t0, t1]`` overlaps the
  test start (within ``purge_minutes``).
- Embargo: excludes post-test samples within ``embargo_minutes`` after test end
  (used in combinatorial/k-fold modes and recorded on every fold).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from dt.common.calendar import ET
from dt.common.config import OofCfg, load_settings
from dt.common.schemas import SpecialistOutput


def _to_utc_list(timestamps: Sequence[datetime]) -> list[datetime]:
    out: list[datetime] = []
    for i, ts in enumerate(timestamps):
        if isinstance(ts, pd.Timestamp):
            ts = ts.to_pydatetime()
        if ts.tzinfo is None:
            raise ValueError(f"timestamps[{i}] must be timezone-aware UTC; got {ts!r}")
        out.append(ts.astimezone(UTC))
    return out


@dataclass(frozen=True)
class WalkForwardFold:
    """Single purged + embargoed walk-forward or k-fold split."""

    fold_id: int
    train_indices: np.ndarray
    test_indices: np.ndarray
    train_start_utc: datetime
    train_end_utc: datetime
    test_start_utc: datetime
    test_end_utc: datetime
    purged_count: int
    embargoed_count: int


class PurgedWalkForwardSplitter:
    """Purged + Embargoed chronological splitter preventing label-horizon leakage."""

    def __init__(
        self,
        *,
        n_splits: int | None = None,
        purge_minutes: int | None = None,
        embargo_minutes: int | None = None,
        min_train_sessions: int | None = None,
        mode: Literal["walk_forward", "purged_kfold"] = "walk_forward",
        cfg: OofCfg | None = None,
    ) -> None:
        ocfg = cfg or load_settings().models.oof
        self.n_splits = ocfg.n_splits if n_splits is None else n_splits
        self.purge_minutes = ocfg.purge_minutes if purge_minutes is None else purge_minutes
        self.embargo_minutes = ocfg.embargo_minutes if embargo_minutes is None else embargo_minutes
        self.min_train_sessions = (
            ocfg.min_train_sessions if min_train_sessions is None else min_train_sessions
        )
        self.mode = mode

        if self.n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        if self.purge_minutes < 0 or self.embargo_minutes < 0:
            raise ValueError("purge_minutes and embargo_minutes must be >= 0")

    def split(
        self,
        t0_utc: Sequence[datetime],
        t1_utc: Sequence[datetime],
    ) -> list[WalkForwardFold]:
        """Generate chronologically ordered purged/embargoed folds."""
        t0_list = _to_utc_list(t0_utc)
        t1_list = _to_utc_list(t1_utc)
        n = len(t0_list)
        if len(t1_list) != n:
            raise ValueError("t0_utc and t1_utc must have identical length")
        if n < self.n_splits + 1:
            raise ValueError(f"Need at least {self.n_splits + 1} samples; got {n}")

        # Verify monotone t0 ordering and t1 >= t0
        for i in range(n):
            if t1_list[i] < t0_list[i]:
                raise ValueError(f"Sample {i} has t1_utc < t0_utc")
            if i > 0 and t0_list[i] < t0_list[i - 1]:
                raise ValueError("t0_utc must be sorted in non-decreasing chronological order")

        purge_td = timedelta(minutes=self.purge_minutes)
        embargo_td = timedelta(minutes=self.embargo_minutes)

        # Partition indices into chronological test blocks
        session_dates = [ts.astimezone(ET).date() for ts in t0_list]
        unique_sessions = sorted(set(session_dates))

        test_blocks: list[np.ndarray] = []
        if self.mode == "walk_forward":
            if len(unique_sessions) >= self.min_train_sessions + self.n_splits:
                # Session-aligned walk-forward splits
                rem_sessions = unique_sessions[self.min_train_sessions :]
                sess_chunks = np.array_split(rem_sessions, self.n_splits)
                for chunk in sess_chunks:
                    cset = set(chunk.tolist())
                    idxs = np.array(
                        [i for i, d in enumerate(session_dates) if d in cset],
                        dtype=np.int64,
                    )
                    if len(idxs) > 0:
                        test_blocks.append(idxs)
            else:
                # Index-block expanding walk-forward fallback for compact intraday datasets
                blocks = np.array_split(np.arange(n, dtype=np.int64), self.n_splits + 1)
                test_blocks = [b for b in blocks[1:] if len(b) > 0]
        else:
            # Purged k-fold across all chronological blocks
            blocks = np.array_split(np.arange(n, dtype=np.int64), self.n_splits)
            test_blocks = [b for b in blocks if len(b) > 0]

        folds: list[WalkForwardFold] = []
        for fold_id, test_idx in enumerate(test_blocks):
            test_start = t0_list[int(test_idx[0])]
            test_end = max(t1_list[int(j)] for j in test_idx)
            purge_cutoff = test_start - purge_td
            embargo_cutoff = test_end + embargo_td

            train_list: list[int] = []
            purged = 0
            embargoed = 0

            test_set = set(test_idx.tolist())
            for i in range(n):
                if i in test_set:
                    continue
                ti0 = t0_list[i]
                ti1 = t1_list[i]

                if ti0 < test_start:
                    # Pre-test sample: MUST finish strictly before test_start AND satisfy purge gap
                    if ti1 >= test_start or ti1 > purge_cutoff:
                        purged += 1
                        continue
                    train_list.append(i)
                else:
                    # Post-test sample: never used in walk_forward; embargoed in purged_kfold
                    if self.mode == "walk_forward":
                        continue
                    if ti0 < embargo_cutoff:
                        embargoed += 1
                        continue
                    train_list.append(i)

            if not train_list:
                continue

            train_arr = np.asarray(train_list, dtype=np.int64)
            folds.append(
                WalkForwardFold(
                    fold_id=fold_id,
                    train_indices=train_arr,
                    test_indices=test_idx,
                    train_start_utc=t0_list[int(train_arr[0])],
                    train_end_utc=t1_list[int(train_arr[-1])],
                    test_start_utc=test_start,
                    test_end_utc=test_end,
                    purged_count=purged,
                    embargoed_count=embargoed,
                )
            )
        return folds


def run_oof_trainer(
    specialist_name: str,
    t0_utc: Sequence[datetime],
    t1_utc: Sequence[datetime],
    fit_and_predict_fn: Callable[[WalkForwardFold], Sequence[SpecialistOutput]],
    *,
    splitter: PurgedWalkForwardSplitter | None = None,
) -> tuple[list[SpecialistOutput], list[int]]:
    """Execute purged walk-forward OOF training and collect strictly ``is_oof=True`` outputs."""
    sp = splitter or PurgedWalkForwardSplitter()
    folds = sp.split(t0_utc, t1_utc)

    all_outputs: list[SpecialistOutput] = []
    all_fold_ids: list[int] = []
    seen_ts: set[datetime] = set()

    for fold in folds:
        preds = fit_and_predict_fn(fold)
        for out in preds:
            if out.specialist_name != specialist_name:
                raise ValueError(
                    f"Expected specialist_name={specialist_name!r}, got {out.specialist_name!r}"
                )
            if not out.is_oof:
                raise ValueError("OOF trainer only accepts SpecialistOutput with is_oof=True")
            ts_utc = out.decision_ts_utc.astimezone(UTC)
            if ts_utc in seen_ts:
                raise ValueError(f"Duplicate OOF decision_ts_utc detected: {ts_utc.isoformat()}")
            seen_ts.add(ts_utc)
            all_outputs.append(out)
            all_fold_ids.append(fold.fold_id)

    return all_outputs, all_fold_ids


def save_oof_parquet(
    outputs: Sequence[SpecialistOutput],
    fold_ids: Sequence[int],
    path: Path,
) -> Path:
    """Serialize SpecialistOutput OOF predictions to Parquet using pathlib."""
    if len(outputs) != len(fold_ids):
        raise ValueError("outputs and fold_ids must have identical length")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "specialist_name": o.specialist_name,
            "fold_id": int(fid),
            "decision_ts": o.decision_ts_utc.astimezone(UTC),
            "is_oof": bool(o.is_oof),
            "scalars_json": json.dumps(o.scalars, sort_keys=True),
            "scalar_vec": o.scalar_vec.astype(np.float32).tolist(),
            "latent": o.latent.astype(np.float32).tolist(),
        }
        for o, fid in zip(outputs, fold_ids, strict=True)
    ]
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, target)
    return target


def load_oof_parquet(path: Path) -> tuple[list[SpecialistOutput], list[int]]:
    """Load cached SpecialistOutput OOF predictions from Parquet."""
    p = Path(path)
    df = pq.read_table(p).to_pandas()
    outputs: list[SpecialistOutput] = []
    fold_ids: list[int] = []
    for row in df.itertuples(index=False):
        ts = pd.Timestamp(row.decision_ts).to_pydatetime().astimezone(UTC)
        outputs.append(
            SpecialistOutput(
                specialist_name=str(row.specialist_name),
                decision_ts_utc=ts,
                scalars=json.loads(str(row.scalars_json)),
                scalar_vec=np.asarray(row.scalar_vec, dtype=np.float32),
                latent=np.asarray(row.latent, dtype=np.float32),
                is_oof=bool(row.is_oof),
            )
        )
        fold_ids.append(int(row.fold_id))
    return outputs, fold_ids


def write_oof_to_db(
    conn: Any,
    outputs: Sequence[SpecialistOutput],
    fold_ids: Sequence[int],
) -> int:
    """Persist SpecialistOutput OOF rows into ``dt.specialist_oof`` (insert-only)."""
    if len(outputs) != len(fold_ids):
        raise ValueError("outputs and fold_ids must have identical length")
    if not outputs:
        return 0

    sql_stmt = """
        INSERT INTO dt.specialist_oof
            (specialist_name, fold_id, decision_ts, is_oof, scalars, latent)
        VALUES (%s, %s, %s, %s, %s::jsonb, %s)
        ON CONFLICT (specialist_name, fold_id, decision_ts, is_oof) DO NOTHING
    """
    inserted = 0
    with conn.cursor() as cur:
        for out, fid in zip(outputs, fold_ids, strict=True):
            cur.execute(
                sql_stmt,
                (
                    out.specialist_name,
                    int(fid),
                    out.decision_ts_utc.astimezone(UTC),
                    bool(out.is_oof),
                    json.dumps(out.scalars, sort_keys=True),
                    [float(x) for x in out.latent.ravel()],
                ),
            )
            inserted += cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
    return inserted
