"""Fetching, snapshotting and content-addressing for every data source in the project.

This module is the shared interface S03's covariate fetchers import, so the three things
it fixes are fixed here once and not re-decided per source:

1.  **The hash is taken over the canonicalised frame, never over raw bytes.** ArcGIS
    re-serialises its JSON between calls: key order, whitespace and float formatting all
    move, so two byte-identical datasets hash differently and every verification fails for
    no reason. :func:`frame_sha256` sorts the rows, pins the dtypes and pins the float
    format, then hashes the CSV encoding of that. It is reproducible across machines and
    across pandas versions.
2.  **Every fetch lands in a dated snapshot and a manifest row.** PortWatch restates
    history in method batches and publishes no vintage archive (D-004), so the only way a
    later reader can tell which version of the truth a number was scored against is for the
    number to cite a ``manifest_hash``. This is where that hash comes from.
3.  **Vintage trimming is explicit.** :func:`as_of` is how a backtest asks for the data as
    it stood on a date, rather than every caller re-implementing a tail trim.

Two fetch routes, deliberately:

*   :func:`get_json` / :func:`page_arcgis` for query APIs, which have no fixed URL per
    dataset and therefore no stable file to register with ``pooch``.
*   :func:`fetch_file` for the file sources (Gatun CSV, holiday-cn JSON, GPR xlsx, ...),
    which is ``pooch``-backed: download on demand, verify against a registry, cache.

``docs/PLAN.md`` S01 asked for everything to go through ``pooch``. It cannot: ``pooch``
addresses a file by URL and known hash, and a paged FeatureServer query is neither. The
guarantee the plan wanted — nothing is trusted unless it is hash-addressable — is kept by
having both routes write the same manifest row (D-020).

Nothing fetched here is ever committed (D-008). ``data/`` is gitignored apart from
``MANIFEST.json``, which is our own derived metadata about third-party data, not the data.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

__all__ = [
    "MANIFEST_PATH",
    "SCHEMA_VERSION",
    "SNAPSHOT_ROOT",
    "FetchError",
    "ManifestEntry",
    "as_of",
    "canonical_bytes",
    "canonicalise",
    "fetch_file",
    "frame_sha256",
    "get_json",
    "latest_snapshot_date",
    "load_snapshot",
    "page_arcgis",
    "read_manifest",
    "record_manifest",
    "redact",
    "snapshot_path",
    "write_snapshot",
]

# Bumped whenever the canonicalisation rules or the tidy-frame schema change, which
# invalidates every stored hash. A reader comparing hashes across schema versions is
# comparing nothing, so the version travels with the hash in every manifest row.
SCHEMA_VERSION = "1"

# The canonical float format. Six decimals is far more precision than any count or tonnage
# figure in this project carries, and pinning it stops a numpy repr change silently
# altering every hash.
FLOAT_FORMAT = "%.6f"

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SNAPSHOT_ROOT = DATA_DIR / "snapshots"
MANIFEST_PATH = DATA_DIR / "MANIFEST.json"
CACHE_DIR = DATA_DIR / "cache"

# Deliberately generic. A User-Agent is sent to every third-party service this project
# touches, and a repository URL carries an account name with it; the services here ask for
# a contact string nowhere in their terms, so none is given.
USER_AGENT = "chokepoint-research/0.1 (automated research client; polite, cached, backed off)"

# IMF terms permit redistribution with attribution but prohibit automated bulk download
# without permission, so the client is deliberately slow and incremental: one dataset per
# snapshot, a pause between pages, and a hard ceiling on pages so a server-side change
# cannot turn the loop into a hammer.
PAGE_PAUSE_SECONDS = 0.5
MAX_PAGES = 500
DEFAULT_TIMEOUT = 60.0
DEFAULT_RETRIES = 5


class FetchError(RuntimeError):
    """A fetch failed in a way that must not be papered over with partial data."""


def redact(url: str) -> str:
    """A URL with its query string replaced by ``?<query redacted>``.

    Several sources here are keyed — EIA, USDA FAS, CDS — and a key travels in the query
    string. An exception message gets printed into logs, pasted into a handoff and read by
    whoever is debugging, and a manifest row is **committed to a public repository**, so
    neither may carry a raw URL. Redaction happens at both boundaries rather than at every
    call site, because the call sites are written by six different people.
    """
    head, separator, _ = url.partition("?")
    return f"{head}?<query redacted>" if separator else head


@dataclass(frozen=True)
class ManifestEntry:
    """One row of ``data/MANIFEST.json``: what was fetched, when, and what it hashed to.

    ``sha256`` is the canonical-frame hash, not a hash of the stored file. Parquet
    embeds a writer version and compression settings, so the file hash changes when
    pyarrow is upgraded even though the data has not moved.
    """

    source: str
    url: str
    fetched_at_utc: str
    rows: int
    date_min: str | None
    date_max: str | None
    schema_version: str
    sha256: str
    path: str
    columns: list[str] = field(default_factory=list)
    note: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------------------
# Canonicalisation and hashing
# --------------------------------------------------------------------------------------


def canonicalise(
    frame: pd.DataFrame,
    *,
    sort_by: Sequence[str],
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return ``frame`` in the one arrangement this project considers canonical.

    Row order, column order and dtypes are all pinned, because all three affect the
    serialisation and none of them carry meaning. Dates become ``YYYY-MM-DD`` strings so
    that a timezone-naive timestamp, a date object and a date string all hash alike.
    """
    missing = [c for c in sort_by if c not in frame.columns]
    if missing:
        raise KeyError(f"cannot canonicalise: sort keys {missing} are not columns")

    out = frame.copy()
    if columns is not None:
        unknown = [c for c in columns if c not in out.columns]
        if unknown:
            raise KeyError(f"cannot canonicalise: columns {unknown} are not present")
        out = out.loc[:, list(columns)]
    else:
        out = out.loc[:, sorted(out.columns)]

    for name in out.columns:
        series = out[name]
        if pd.api.types.is_datetime64_any_dtype(series):
            out[name] = series.dt.strftime("%Y-%m-%d")
        elif isinstance(series.dtype, pd.PeriodDtype):
            out[name] = series.astype(str)
        elif pd.api.types.is_bool_dtype(series):
            out[name] = series.astype("boolean")
        elif pd.api.types.is_integer_dtype(series):
            out[name] = series.astype("Int64")
        elif pd.api.types.is_float_dtype(series):
            out[name] = series.astype("float64")

    out = out.sort_values(list(sort_by), kind="stable").reset_index(drop=True)
    return out


def canonical_bytes(
    frame: pd.DataFrame,
    *,
    sort_by: Sequence[str],
    columns: Sequence[str] | None = None,
) -> bytes:
    """The exact bytes :func:`frame_sha256` hashes. Separate so a test can read them."""
    canonical = canonicalise(frame, sort_by=sort_by, columns=columns)
    text = canonical.to_csv(
        index=False,
        float_format=FLOAT_FORMAT,
        lineterminator="\n",
        date_format="%Y-%m-%d",
    )
    return text.encode("utf-8")


def frame_sha256(
    frame: pd.DataFrame,
    *,
    sort_by: Sequence[str],
    columns: Sequence[str] | None = None,
) -> str:
    """SHA-256 of the canonicalised frame, hex encoded."""
    return hashlib.sha256(canonical_bytes(frame, sort_by=sort_by, columns=columns)).hexdigest()


# --------------------------------------------------------------------------------------
# Snapshots
# --------------------------------------------------------------------------------------


def snapshot_path(source: str, *, snapshot_date: date | None = None) -> Path:
    """``data/snapshots/YYYY-MM-DD/<source>.parquet`` (D-004)."""
    stamp = (snapshot_date or datetime.now(UTC).date()).isoformat()
    return SNAPSHOT_ROOT / stamp / f"{source}.parquet"


def latest_snapshot_date(source: str) -> date | None:
    """The newest snapshot date holding ``source``, or ``None`` if there is none."""
    if not SNAPSHOT_ROOT.is_dir():
        return None
    dated: list[date] = []
    for child in SNAPSHOT_ROOT.iterdir():
        if not child.is_dir() or not (child / f"{source}.parquet").is_file():
            continue
        try:
            dated.append(date.fromisoformat(child.name))
        except ValueError:
            continue  # not a snapshot directory
    return max(dated) if dated else None


def write_snapshot(
    frame: pd.DataFrame,
    *,
    source: str,
    sort_by: Sequence[str],
    url: str,
    snapshot_date: date | None = None,
    date_col: str | None = "date",
    note: str = "",
    record: bool = True,
) -> ManifestEntry:
    """Write a dated snapshot of ``frame`` and return (and by default record) its manifest row."""
    if frame.empty:
        raise FetchError(f"refusing to snapshot an empty frame for {source!r}")

    path = snapshot_path(source, snapshot_date=snapshot_date)
    path.parent.mkdir(parents=True, exist_ok=True)
    canonical = canonicalise(frame, sort_by=sort_by)
    frame.to_parquet(path, index=False)

    if date_col and date_col in frame.columns:
        dates = pd.to_datetime(frame[date_col], errors="coerce").dropna()
        date_min = dates.min().date().isoformat() if len(dates) else None
        date_max = dates.max().date().isoformat() if len(dates) else None
    else:
        date_min = date_max = None

    entry = ManifestEntry(
        source=source,
        url=redact(url),
        fetched_at_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        rows=len(frame),
        date_min=date_min,
        date_max=date_max,
        schema_version=SCHEMA_VERSION,
        sha256=hashlib.sha256(
            canonical.to_csv(
                index=False,
                float_format=FLOAT_FORMAT,
                lineterminator="\n",
                date_format="%Y-%m-%d",
            ).encode("utf-8")
        ).hexdigest(),
        path=path.relative_to(PROJECT_ROOT).as_posix(),
        columns=sorted(frame.columns),
        note=note,
    )
    if record:
        record_manifest(entry)
    return entry


def load_snapshot(source: str, *, snapshot_date: date | None = None) -> pd.DataFrame:
    """Read a stored snapshot back. Defaults to the newest one for ``source``."""
    if snapshot_date is None:
        snapshot_date = latest_snapshot_date(source)
        if snapshot_date is None:
            raise FileNotFoundError(
                f"no snapshot of {source!r} under {SNAPSHOT_ROOT}. "
                "Fetch one first: python -m chokepoint.portwatch --snapshot"
            )
    path = snapshot_path(source, snapshot_date=snapshot_date)
    if not path.is_file():
        raise FileNotFoundError(f"no snapshot at {path}")
    return pd.read_parquet(path)


# --------------------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------------------


def read_manifest() -> dict[str, Any]:
    """The committed manifest, or an empty skeleton if it does not exist yet."""
    if not MANIFEST_PATH.is_file():
        return {"schema_version": SCHEMA_VERSION, "entries": []}
    with MANIFEST_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def record_manifest(entry: ManifestEntry) -> None:
    """Merge ``entry`` into ``data/MANIFEST.json``, keyed by (source, snapshot path).

    Re-fetching the same source on the same day replaces that row rather than appending,
    so the manifest stays one row per snapshot and a repeated run is idempotent.
    """
    manifest = read_manifest()
    entries = [
        existing
        for existing in manifest.get("entries", [])
        if not (existing.get("source") == entry.source and existing.get("path") == entry.path)
    ]
    entries.append(entry.to_json())
    entries.sort(key=lambda row: (row.get("source", ""), row.get("path", "")))
    manifest["schema_version"] = SCHEMA_VERSION
    manifest["entries"] = entries

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")


# --------------------------------------------------------------------------------------
# Vintage
# --------------------------------------------------------------------------------------


def as_of(
    frame: pd.DataFrame,
    cutoff: str | date | pd.Timestamp,
    *,
    date_col: str = "date",
    available_col: str | None = None,
) -> pd.DataFrame:
    """The frame as it could have been known on ``cutoff``.

    ``date_col`` is the reference period. ``available_col``, where a source has one, is
    the publication date, and it is the column that actually governs: a monthly index
    covering September is not known in September (D-006). When a source carries a
    publication date, filtering on the reference period instead is leakage, so pass
    ``available_col`` and the cut is made on it.

    This trims the tail only. It cannot undo a restatement — PortWatch's history is not
    archived by vintage, so a snapshot taken today and trimmed to 2023 is still today's
    *view* of 2023. That residual is why snapshots are dated and hashed, and it is stated
    in the README rather than hidden behind this function.
    """
    cut = pd.Timestamp(cutoff)
    column = available_col or date_col
    if column not in frame.columns:
        raise KeyError(f"as_of: {column!r} is not a column of this frame")
    stamps = pd.to_datetime(frame[column], errors="coerce")
    if stamps.isna().any():
        raise FetchError(
            f"as_of: {int(stamps.isna().sum())} unparseable values in {column!r}; "
            "a missing availability date cannot be assumed to be in the past"
        )
    return frame.loc[stamps <= cut].copy()


# --------------------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------------------


def _sleep(seconds: float) -> None:
    if not os.environ.get("CHOKEPOINT_NO_SLEEP"):
        time.sleep(seconds)


def get_json(
    url: str,
    params: dict[str, Any] | None = None,
    *,
    client: httpx.Client | None = None,
    retries: int = DEFAULT_RETRIES,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """GET JSON with exponential backoff and jitter.

    ArcGIS reports its own errors inside a 200 response, as ``{"error": {...}}``, so a
    bare ``raise_for_status`` is not enough and the body is checked too.
    """
    owned = client is None
    client = client or httpx.Client(
        timeout=timeout, headers={"User-Agent": USER_AGENT}, follow_redirects=True
    )
    try:
        last: Exception | None = None
        for attempt in range(retries):
            if attempt:
                _sleep(min(2.0**attempt, 30.0) + random.uniform(0, 0.5))
            try:
                response = client.get(url, params=params)
                if response.status_code in (429, 500, 502, 503, 504):
                    last = FetchError(f"{response.status_code} from {redact(url)}")
                    continue
                response.raise_for_status()
                payload = response.json()
            except (httpx.HTTPError, json.JSONDecodeError) as exc:
                last = exc
                continue
            if isinstance(payload, dict) and "error" in payload:
                # An ArcGIS error body is not transient; retrying a bad `where` clause
                # just asks the same wrong question five times.
                raise FetchError(f"ArcGIS error from {redact(url)}: {payload['error']}")
            return payload
        raise FetchError(f"giving up on {redact(url)} after {retries} attempts: {last}")
    finally:
        if owned:
            client.close()


def page_arcgis(
    query_url: str,
    params: dict[str, Any],
    *,
    client: httpx.Client | None = None,
    max_pages: int = MAX_PAGES,
) -> Iterator[list[dict[str, Any]]]:
    """Yield pages of ArcGIS feature attributes, following ``exceededTransferLimit``.

    **The page size is read from the server, never assumed.** The chokepoints layer
    returns 10,000 rows per page while the published FAQ says 1,000; a hardcoded 1,000-row
    stride truncates nothing today and everything on the day the server changes its mind.
    So the offset advances by the number of rows actually returned.

    ``resultRecordCount`` is deliberately not sent. Asking for a page size the server will
    not honour is how the stride and the offset come apart.
    """
    owned = client is None
    client = client or httpx.Client(
        timeout=DEFAULT_TIMEOUT, headers={"User-Agent": USER_AGENT}, follow_redirects=True
    )
    try:
        offset = 0
        for page in range(max_pages):
            if page:
                _sleep(PAGE_PAUSE_SECONDS)
            payload = get_json(
                query_url, {**params, "resultOffset": offset, "f": "json"}, client=client
            )
            features = payload.get("features", [])
            rows = [feature.get("attributes", {}) for feature in features]
            if rows:
                yield rows
            # Both conditions matter. A server can set the flag and still return an empty
            # page at the end of a dataset, and an honest final page clears the flag.
            if not payload.get("exceededTransferLimit") or not rows:
                return
            offset += len(rows)
        raise FetchError(
            f"page_arcgis hit the {max_pages}-page ceiling on {redact(query_url)}. "
            "Either the dataset grew enormously or the paging loop is not advancing; "
            "do not raise the ceiling without checking which."
        )
    finally:
        if owned:
            client.close()


def fetch_file(
    url: str,
    *,
    source: str,
    known_hash: str | None = None,
    fname: str | None = None,
) -> Path:
    """``pooch``-backed download for file sources: cache, verify, return a local path.

    ``known_hash=None`` downloads and reports the hash rather than verifying it, which is
    the right behaviour the first time a source is seen and the wrong behaviour
    thereafter — pin it in the caller's registry once it is known.
    """
    import pooch  # imported lazily: the API sources do not need it

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return Path(
        pooch.retrieve(
            url=url,
            known_hash=known_hash,
            fname=fname,
            path=CACHE_DIR / source,
            progressbar=False,
        )
    )
