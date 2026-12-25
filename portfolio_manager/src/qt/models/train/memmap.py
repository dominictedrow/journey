"""Shared on-disk float16 training matrix (D-068 Q14/Q21).

The matrix is exported once to ``<dir>/<key>.f16.npy``. Every job opens it read-only with
``mmap_mode="r"``, so the OS keeps one shared copy in its page cache, not one per process. Windows
won't delete or replace a file that is still mapped, so a key is written to a temp name, then
moved into place with ``os.replace``. A key is never rewritten (a new matrix means a new key), and
old keys are deleted best-effort.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def path_for(d: Path, key: str) -> Path:
    return d / f"{key}.f16.npy"


_F16_MAX = float(np.finfo(np.float16).max)
_EXPORT_CHUNK_ROWS = 65_536


def _sanitize_f16(arr: np.ndarray) -> np.ndarray:
    """Clip finite values and replace ±inf into float16 finite range while preserving NaN."""
    f = np.asarray(arr, dtype=np.float64)
    f = np.nan_to_num(f, nan=np.nan, posinf=_F16_MAX, neginf=-_F16_MAX)
    np.clip(f, -_F16_MAX, _F16_MAX, out=f)
    return f.astype(np.float16)


def export(x: np.ndarray, d: Path, key: str) -> Path:
    """Write ``x`` as float16 under ``key`` unless that key already exists. Returns its path."""
    p = path_for(d, key)
    if p.exists():
        return p
    d.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(x)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    m = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=arr.shape)
    if arr.ndim == 0 or arr.shape[0] == 0:
        m[...] = _sanitize_f16(arr)
    else:
        for start in range(0, arr.shape[0], _EXPORT_CHUNK_ROWS):
            end = min(start + _EXPORT_CHUNK_ROWS, arr.shape[0])
            m[start:end] = _sanitize_f16(arr[start:end])
    m.flush()
    del m
    tmp.replace(p)  # atomic move into place (os.replace)
    return p


def open_ro(p: Path) -> np.memmap:
    return np.load(p, mmap_mode="r")


def export_u16(tokens: np.ndarray, p: Path) -> Path:
    """Atomically write a 1D ``uint16`` token shard to ``p`` via temp file + ``os.replace``."""
    arr = np.asarray(tokens, dtype=np.uint16).reshape(-1)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    m = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint16, shape=arr.shape)
    m[:] = arr
    m.flush()
    del m
    tmp.replace(p)
    return p


def open_u16_ro(p: Path) -> np.memmap:
    """Open a ``uint16`` token shard read-only as a memory-mapped array."""
    return np.load(p, mmap_mode="r")


def rows(m: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Load just these rows (one fold's window) into RAM as float32."""
    return np.asarray(m[np.sort(idx)], dtype=np.float32)


def prune(d: Path, keep: set[str]) -> list[str]:
    """Delete every matrix whose key isn't in ``keep``; a file still mapped by a job is skipped
    (Windows PermissionError) and tried again next time. Returns the keys deleted."""
    gone = []
    for p in d.glob("*.f16.npy"):
        key = p.name.removesuffix(".f16.npy")
        if key in keep:
            continue
        try:
            p.unlink()
            gone.append(key)
        except PermissionError:
            pass
    return gone
