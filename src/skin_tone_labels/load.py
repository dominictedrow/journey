"""Fetch, cache and read the two public SCIN CSVs.

SCIN is credited and its licence linked in the README. Nothing here is committed: the
files land in ``data/``, which is gitignored, and are fetched at run time. Image bytes
are never downloaded by this module -- the study is about labels, not pixels.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pandas as pd

BASE_URL = "https://storage.googleapis.com/dx-scin-public-data/"

FILES: dict[str, str] = {
    "cases": "dataset/scin_cases.csv",
    "labels": "dataset/scin_labels.csv",
}

#: Expected case count for release 1.0.0 (RESEARCH.md section 5). A mismatch means the
#: upstream release changed; that is a finding, not something to paper over.
N_CASES = 5033


def data_dir() -> Path:
    """Where cached CSVs live. Override with ``SKIN_TONE_LABELS_DATA``."""
    env = os.environ.get("SKIN_TONE_LABELS_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "data"


def cached_path(name: str, *, root: Path | None = None) -> Path:
    """Local path for one of :data:`FILES`, whether or not it exists yet."""
    if name not in FILES:
        raise KeyError(f"unknown SCIN file {name!r}; expected one of {sorted(FILES)}")
    root = data_dir() if root is None else root
    return root / Path(FILES[name]).name


def fetch(name: str, *, root: Path | None = None, force: bool = False) -> Path:
    """Download one SCIN CSV into the cache if it is not already there.

    Writes to a ``.part`` file and renames, so an interrupted download never leaves a
    truncated CSV that later looks like a cache hit.
    """
    target = cached_path(name, root=root)
    if target.exists() and not force:
        return target

    import httpx

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    url = BASE_URL + FILES[name]

    with httpx.stream("GET", url, timeout=120.0, follow_redirects=True) as response:
        response.raise_for_status()
        declared = response.headers.get("content-length")
        with open(partial, "wb") as handle:
            handle.writelines(response.iter_bytes(chunk_size=1 << 20))

    written = partial.stat().st_size
    if declared is not None and written != int(declared):
        partial.unlink(missing_ok=True)
        raise OSError(f"{url}: got {written} bytes, server declared {declared}")
    if written == 0:
        partial.unlink(missing_ok=True)
        raise OSError(f"{url}: empty response")

    shutil.move(str(partial), str(target))
    return target


def _read(name: str, *, root: Path | None = None, fetch_if_missing: bool = True) -> pd.DataFrame:
    """Read one SCIN CSV as strings.

    Everything is read as ``str`` on purpose. ``weighted_skin_condition_label`` is a dict
    literal containing commas, Fitzpatrick values are coded strings, and letting pandas
    infer types turns empty cells into NaN inconsistently across columns -- which is how a
    denominator quietly changes between tables (D-013).
    """
    path = cached_path(name, root=root)
    if not path.exists():
        if not fetch_if_missing:
            raise FileNotFoundError(
                f"{path} is not cached. Run skin_tone_labels.load.fetch({name!r}) first."
            )
        path = fetch(name, root=root)
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[])


def load_cases(*, root: Path | None = None, fetch_if_missing: bool = True) -> pd.DataFrame:
    """``scin_cases.csv``: self-reported Fitzpatrick, demographics, image paths."""
    return _read("cases", root=root, fetch_if_missing=fetch_if_missing)


def load_labels(*, root: Path | None = None, fetch_if_missing: bool = True) -> pd.DataFrame:
    """``scin_labels.csv``: dermatologist Fitzpatrick, Monk US/India, condition labels."""
    return _read("labels", root=root, fetch_if_missing=fetch_if_missing)


def load_scin(
    *, root: Path | None = None, fetch_if_missing: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both CSVs, in the order ``(cases, labels)``."""
    return (
        load_cases(root=root, fetch_if_missing=fetch_if_missing),
        load_labels(root=root, fetch_if_missing=fetch_if_missing),
    )
