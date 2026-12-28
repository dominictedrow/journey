"""Wave 1 Task D8: ALFRED first-published US macro vintage downloader.

Downloads initial-release (first-published) macro vintages from FRED/ALFRED
(``output_type=4`` with windowing on ``series/vintagedates`` + earliest-``known_time``
deduplication per observation date), saves untouched raw JSON responses under
``data/raw/d8_alfred_macro/``, and normalizes to ``contracts.schemas.SERIES_SCHEMA``
at ``data/clean/d8_alfred_macro/series.parquet``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from contracts.schemas import SERIES_COLUMNS, read_parquet, write_parquet
from contracts.validators import validate_series
from src.ingest.common import (
    RateLimitedClient,
    ResumeState,
    check_disk_budget,
    get_env_key,
    log_waiting_for_dom,
)
from src.paths import DATA_CLEAN_DIR, DATA_RAW_DIR

log = logging.getLogger(__name__)

FRED_BASE_URL = "https://api.stlouisfed.org/fred"
DEFAULT_OBS_START = "2016-01-01"
DEFAULT_REALTIME_START = "2016-01-01"
DEFAULT_REALTIME_END = "9999-12-31"
DEFAULT_MAX_VINTAGES_PER_WINDOW = 1500
DEFAULT_PAGE_LIMIT = 100000
DEFAULT_RPS = 1.5
ET_TZ = ZoneInfo("America/New_York")

DEFAULT_RAW_DIR = DATA_RAW_DIR / "d8_alfred_macro"
DEFAULT_CLEAN_PATH = DATA_CLEAN_DIR / "d8_alfred_macro" / "series.parquet"


@dataclass(frozen=True)
class AlfredSeriesSpec:
    """Configuration for one ALFRED macro series."""

    series_id: str
    field: str
    asset_id: str
    release_time_et: str
    category: str


# Conservative ET release times placed strictly after observed FRED last_updated timestamps.
D8_SERIES_SPECS: tuple[AlfredSeriesSpec, ...] = (
    AlfredSeriesSpec("CPIAUCSL", "us_cpi_index", "MACRO", "09:15", "cpi"),
    AlfredSeriesSpec("UNRATE", "us_unemployment", "MACRO", "09:15", "unemployment"),
    AlfredSeriesSpec("GDP", "us_gdp_nominal", "MACRO", "09:15", "gdp"),
    AlfredSeriesSpec("A191RL1Q225SBEA", "us_gdp_qoq", "MACRO", "09:15", "gdp"),
    AlfredSeriesSpec("CSUSHPINSA", "us_real_estate", "MACRO", "12:30", "real_estate"),
    AlfredSeriesSpec("HOUST", "us_housing_starts", "MACRO", "09:15", "real_estate"),
    AlfredSeriesSpec("SOFR", "sofr", "MACRO", "08:30", "sofr"),
    AlfredSeriesSpec("DGS10", "us_10y_yield", "MACRO", "18:00", "rates"),
    AlfredSeriesSpec("DGS2", "us_2y_yield", "MACRO", "18:00", "rates"),
    AlfredSeriesSpec("FEDFUNDS", "fed_funds_rate", "MACRO", "18:00", "rates"),
    AlfredSeriesSpec("DTWEXBGS", "us_broad_dollar", "MACRO", "18:00", "dollar"),
    AlfredSeriesSpec("WALCL", "us_fed_assets", "MACRO", "18:00", "liquidity"),
    AlfredSeriesSpec("M2SL", "us_m2", "MACRO", "13:30", "liquidity"),
    AlfredSeriesSpec("UMCSENT", "consumer_sentiment_umich", "MACRO", "12:00", "sentiment"),
    AlfredSeriesSpec("INDPRO", "world_industrial_production", "MACRO", "10:00", "industrial_production"),
)

SPECS_BY_ID: dict[str, AlfredSeriesSpec] = {s.series_id: s for s in D8_SERIES_SPECS}


def parse_fred_value(raw_val: object) -> float | None:
    """Convert FRED string value to float, returning None for missing markers ('.', '')."""
    if raw_val is None:
        return None
    s = str(raw_val).strip()
    if s in ("", ".", "NaN", "nan", "null", "None"):
        return None
    val = float(s)
    return val if math.isfinite(val) else None


def at_et_utc(d: date, hhmm: str) -> pd.Timestamp:
    """Convert wall-clock HH:MM in America/New_York on date ``d`` to a UTC Timestamp."""
    parts = [int(p) for p in hhmm.split(":")]
    local_dt = datetime.combine(d, time(*parts), tzinfo=ET_TZ)
    return pd.Timestamp(local_dt.astimezone(UTC))


def build_vintage_windows(
    vintages: Sequence[date],
    *,
    max_vintages: int = DEFAULT_MAX_VINTAGES_PER_WINDOW,
    realtime_end: str = DEFAULT_REALTIME_END,
) -> list[tuple[date, date | None, str, str]]:
    """Split sorted unique vintage dates into chunks <= max_vintages (FRED caps at 2000).

    Returns list of ``(start_date, end_date_or_none, start_iso, end_iso)``.
    """
    ordered = sorted(set(vintages))
    if not ordered:
        return []
    if max_vintages < 1:
        raise ValueError("max_vintages must be >= 1")
    windows: list[tuple[date, date | None, str, str]] = []
    for i in range(0, len(ordered), max_vintages):
        w_start = ordered[i]
        nxt = ordered[i + max_vintages] if i + max_vintages < len(ordered) else None
        if nxt is not None:
            w_end_d = nxt - timedelta(days=1)
            w_end_iso = w_end_d.isoformat()
        else:
            w_end_d = date.fromisoformat(realtime_end) if realtime_end != "9999-12-31" else None
            w_end_iso = realtime_end
        windows.append((w_start, w_end_d, w_start.isoformat(), w_end_iso))
    return windows


def normalize_observations_to_series(
    observations: Iterable[Mapping[str, Any]],
    spec: AlfredSeriesSpec,
) -> pd.DataFrame:
    """Normalize raw ALFRED observations to SERIES_SCHEMA using earliest known_time per date."""
    rows: list[dict[str, Any]] = []
    source_name = f"alfred:{spec.series_id}"
    for obs in observations:
        val = parse_fred_value(obs.get("value"))
        if val is None:
            continue
        obs_date = date.fromisoformat(str(obs["date"]))
        rt_start = date.fromisoformat(str(obs["realtime_start"]))
        event_ts = pd.Timestamp(datetime.combine(obs_date, time(0, 0), tzinfo=UTC))
        known_ts = at_et_utc(rt_start, spec.release_time_et)
        if known_ts < event_ts:
            log.warning(
                "ALFRED %s observation %s had realtime_start %s < date; clamping known_time to event_time.",
                spec.series_id,
                obs_date.isoformat(),
                rt_start.isoformat(),
            )
            known_ts = event_ts
        rows.append(
            {
                "asset_id": spec.asset_id,
                "event_time": event_ts,
                "known_time": known_ts,
                "field": spec.field,
                "value": float(val),
                "source": source_name,
            }
        )

    if not rows:
        return pd.DataFrame(
            {
                "asset_id": pd.Series(dtype="object"),
                "event_time": pd.Series(dtype="datetime64[ns, UTC]"),
                "known_time": pd.Series(dtype="datetime64[ns, UTC]"),
                "field": pd.Series(dtype="object"),
                "value": pd.Series(dtype="float64"),
                "source": pd.Series(dtype="object"),
            }
        )

    df = pd.DataFrame(rows, columns=list(SERIES_COLUMNS))
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True).astype("datetime64[ns, UTC]")
    df["known_time"] = pd.to_datetime(df["known_time"], utc=True).astype("datetime64[ns, UTC]")
    # Deduplicate to earliest known_time (first-published vintage) per (asset_id, field, event_time)
    df = (
        df.sort_values(["asset_id", "field", "event_time", "known_time", "value"])
        .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="first")
        .reset_index(drop=True)
    )
    return df


class AlfredApiError(RuntimeError):
    """Raised when FRED/ALFRED API returns an unexpected non-200 response."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"FRED API HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message


class AlfredClient:
    """Rate-limited FRED/ALFRED HTTP client saving untouched raw JSON payloads."""

    def __init__(
        self,
        api_key: str,
        *,
        http_client: RateLimitedClient | None = None,
        base_url: str = FRED_BASE_URL,
        rps: float = DEFAULT_RPS,
        page_limit: int = DEFAULT_PAGE_LIMIT,
    ) -> None:
        if not api_key:
            raise ValueError("FRED_API_KEY is required")
        self._api_key = api_key
        self._owns_client = http_client is None
        self._http = http_client or RateLimitedClient(rps=rps, timeout=30.0, max_retries=4)
        self.base_url = base_url.rstrip("/")
        self.page_limit = page_limit

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> "AlfredClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _get_raw_json(self, endpoint: str, params: dict[str, Any], raw_out_path: Path) -> dict[str, Any]:
        query = {"api_key": self._api_key, "file_type": "json", **params}
        resp = self._http.get(f"{self.base_url}/{endpoint}", params=query)
        if resp.status_code != 200:
            try:
                err_msg = resp.json().get("error_message", resp.text[:300])
            except Exception:
                err_msg = resp.text[:300]
            raise AlfredApiError(resp.status_code, str(err_msg))
        raw_out_path.parent.mkdir(parents=True, exist_ok=True)
        raw_out_path.write_bytes(resp.content)
        return resp.json()

    def fetch_vintage_dates(
        self,
        series_id: str,
        *,
        realtime_start: str,
        realtime_end: str,
        raw_dir: Path,
    ) -> list[date]:
        """Fetch all vintage dates for ``series_id`` in [realtime_start, realtime_end]."""
        out: list[date] = []
        offset = 0
        page = 0
        while True:
            raw_path = raw_dir / f"vintagedates_p{page:03d}.json"
            try:
                payload = self._get_raw_json(
                    "series/vintagedates",
                    {
                        "series_id": series_id,
                        "realtime_start": realtime_start,
                        "realtime_end": realtime_end,
                        "limit": 10000,
                        "offset": offset,
                    },
                    raw_path,
                )
            except AlfredApiError as exc:
                # FRED returns HTTP 500 on series/vintagedates when 0 vintages exist in the range.
                if exc.status_code == 500 and page == 0:
                    log.info("No vintage dates returned for %s in [%s..%s] (HTTP 500).", series_id, realtime_start, realtime_end)
                    return []
                raise
            batch = payload.get("vintage_dates", [])
            out.extend(date.fromisoformat(v) for v in batch)
            offset += len(batch)
            page += 1
            total = int(payload.get("count", len(out)))
            if not batch or offset >= total:
                return out

    def fetch_observations_window(
        self,
        series_id: str,
        *,
        obs_start: str,
        obs_end: str | None,
        rt_start: str,
        rt_end: str,
        raw_dir: Path,
        window_tag: str,
    ) -> list[dict[str, Any]]:
        """Fetch initial-release observations (output_type=4), splitting on HTTP 400 vintage-cap errors."""
        try:
            return self._paginate_observations(
                series_id=series_id,
                obs_start=obs_start,
                obs_end=obs_end,
                rt_start=rt_start,
                rt_end=rt_end,
                raw_dir=raw_dir,
                window_tag=window_tag,
            )
        except AlfredApiError as exc:
            msg_lower = exc.message.lower()
            if exc.status_code == 400 and "no vintage dates exist" in msg_lower:
                return []
            if exc.status_code != 400 or "vintage dates" not in msg_lower:
                raise
            d_start = date.fromisoformat(rt_start)
            d_end = date.today() if rt_end == DEFAULT_REALTIME_END else date.fromisoformat(rt_end)
            if (d_end - d_start).days < 1:
                raise
            mid = d_start + timedelta(days=(d_end - d_start).days // 2)
            next_start = mid + timedelta(days=1)
            log.info("Splitting ALFRED window %s [%s..%s] at %s", series_id, rt_start, rt_end, mid.isoformat())
            left = self.fetch_observations_window(
                series_id,
                obs_start=obs_start,
                obs_end=obs_end,
                rt_start=rt_start,
                rt_end=mid.isoformat(),
                raw_dir=raw_dir,
                window_tag=f"{window_tag}_a",
            )
            right = self.fetch_observations_window(
                series_id,
                obs_start=obs_start,
                obs_end=obs_end,
                rt_start=next_start.isoformat(),
                rt_end=rt_end,
                raw_dir=raw_dir,
                window_tag=f"{window_tag}_b",
            )
            return left + right

    def _paginate_observations(
        self,
        *,
        series_id: str,
        obs_start: str,
        obs_end: str | None,
        rt_start: str,
        rt_end: str,
        raw_dir: Path,
        window_tag: str,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        offset = 0
        page = 0
        while True:
            params: dict[str, Any] = {
                "series_id": series_id,
                "observation_start": obs_start,
                "realtime_start": rt_start,
                "realtime_end": rt_end,
                "output_type": 4,
                "limit": self.page_limit,
                "offset": offset,
            }
            if obs_end is not None:
                params["observation_end"] = obs_end
            raw_path = raw_dir / f"obs_{window_tag}_p{page:03d}.json"
            payload = self._get_raw_json("series/observations", params, raw_path)
            batch = payload.get("observations", [])
            out.extend(batch)
            offset += len(batch)
            page += 1
            total = int(payload.get("count", len(out)))
            if not batch or offset >= total:
                return out


def _load_observations_from_raw_dir(series_raw_dir: Path) -> list[dict[str, Any]]:
    """Reload untouched raw JSON observation pages from disk."""
    obs: list[dict[str, Any]] = []
    for path in sorted(series_raw_dir.glob("obs_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        obs.extend(payload.get("observations", []))
    return obs


class AlfredDownloader:
    """Resumable downloader + normalizer for D8 ALFRED first-published macro series."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        specs: Sequence[AlfredSeriesSpec] = D8_SERIES_SPECS,
        raw_dir: Path = DEFAULT_RAW_DIR,
        clean_path: Path = DEFAULT_CLEAN_PATH,
        max_vintages_per_window: int = DEFAULT_MAX_VINTAGES_PER_WINDOW,
        rps: float = DEFAULT_RPS,
        http_client: RateLimitedClient | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else (get_env_key("FRED_API_KEY") or "")
        self.specs = tuple(specs)
        self.raw_dir = Path(raw_dir)
        self.clean_path = Path(clean_path)
        self.max_vintages_per_window = max_vintages_per_window
        self.rps = rps
        self._http_client = http_client

    def download_all(
        self,
        *,
        obs_start: str = DEFAULT_OBS_START,
        obs_end: str | None = None,
        realtime_start: str = DEFAULT_REALTIME_START,
        realtime_end: str = DEFAULT_REALTIME_END,
        refresh: bool = False,
        estimated_gb: float = 0.01,
    ) -> pd.DataFrame:
        """Download all configured series with ResumeState, save raw JSON + clean Parquet."""
        ok_disk, free_gb, disk_msg = check_disk_budget(estimated_gb, data_dir=self.clean_path.parent)
        if not ok_disk:
            log_waiting_for_dom("D8", f"Disk budget blocked full download ({free_gb:.2f} GB free): {disk_msg}")
            raise RuntimeError(disk_msg)

        if not self._api_key:
            log_waiting_for_dom("D8", "FRED_API_KEY is missing from environment / .env.")
            raise RuntimeError("FRED_API_KEY not found via get_env_key('FRED_API_KEY').")

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        state = ResumeState(self.raw_dir / "_resume_state.json")
        run_sig = f"{obs_start}|{obs_end or ''}|{realtime_start}|{realtime_end}"
        if refresh or state.data.get("meta", {}).get("run_sig") != run_sig:
            if state.data.get("meta", {}).get("run_sig") != run_sig:
                state.data["completed"] = []
                state.data["cursors"] = {}
                state.data.setdefault("meta", {})["run_sig"] = run_sig
                state.save()
            elif refresh:
                state.data["completed"] = []
                state.data["cursors"] = {}
                state.save()

        frames: list[pd.DataFrame] = []
        with AlfredClient(
            self._api_key,
            http_client=self._http_client,
            rps=self.rps,
        ) as client:
            for spec in self.specs:
                series_raw_dir = self.raw_dir / spec.series_id
                series_raw_dir.mkdir(parents=True, exist_ok=True)
                done_key = f"series:{spec.series_id}"
                if not refresh and state.is_done(done_key) and any(series_raw_dir.glob("obs_*.json")):
                    raw_obs = _load_observations_from_raw_dir(series_raw_dir)
                else:
                    if refresh:
                        for old_file in series_raw_dir.glob("*.json"):
                            old_file.unlink()
                    rt_start_d = date.fromisoformat(realtime_start)
                    rt_end_d = date.today() if realtime_end == DEFAULT_REALTIME_END else date.fromisoformat(realtime_end)
                    if (rt_end_d - rt_start_d).days <= self.max_vintages_per_window:
                        windows = [(rt_start_d, None if realtime_end == DEFAULT_REALTIME_END else rt_end_d, realtime_start, realtime_end)]
                    else:
                        vintages = client.fetch_vintage_dates(
                            spec.series_id,
                            realtime_start=realtime_start,
                            realtime_end=realtime_end,
                            raw_dir=series_raw_dir,
                        )
                        windows = build_vintage_windows(
                            vintages,
                            max_vintages=self.max_vintages_per_window,
                            realtime_end=realtime_end,
                        )
                    raw_obs = []
                    for idx, (_, _, w_start_iso, w_end_iso) in enumerate(windows):
                        win_key = f"window:{spec.series_id}:{idx:03d}"
                        win_glob = list(series_raw_dir.glob(f"obs_w{idx:03d}_*.json"))
                        if not refresh and state.is_done(win_key) and win_glob:
                            for p in sorted(win_glob):
                                raw_obs.extend(json.loads(p.read_text(encoding="utf-8")).get("observations", []))
                        else:
                            for stale in win_glob:
                                stale.unlink()
                            batch = client.fetch_observations_window(
                                spec.series_id,
                                obs_start=obs_start,
                                obs_end=obs_end,
                                rt_start=w_start_iso,
                                rt_end=w_end_iso,
                                raw_dir=series_raw_dir,
                                window_tag=f"w{idx:03d}",
                            )
                            raw_obs.extend(batch)
                            state.mark_done(win_key)
                    state.mark_done(done_key)

                df_series = normalize_observations_to_series(raw_obs, spec)
                frames.append(df_series)

        non_empty = [f for f in frames if not f.empty]
        if non_empty:
            combined = pd.concat(non_empty, ignore_index=True)
            combined = (
                combined.sort_values(["asset_id", "field", "event_time", "known_time", "value"])
                .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="first")
                .reset_index(drop=True)
            )
        else:
            combined = normalize_observations_to_series([], self.specs[0])

        validate_series(combined, allow_nan_values=False)
        write_parquet(combined, self.clean_path, "series")
        roundtrip = read_parquet(self.clean_path, "series")
        validate_series(roundtrip, allow_nan_values=False)
        return roundtrip


def run_d8_download(
    *,
    sample_week: bool = False,
    obs_start: str = DEFAULT_OBS_START,
    obs_end: str | None = None,
    refresh: bool = False,
    series_ids: Sequence[str] | None = None,
    raw_dir: Path | None = None,
    clean_path: Path | None = None,
) -> pd.DataFrame:
    """Entry point for running either a 1-week sample validation or full 2016-now D8 backfill."""
    specs = tuple(SPECS_BY_ID[sid] for sid in series_ids) if series_ids else D8_SERIES_SPECS
    base_raw = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR
    base_clean = Path(clean_path) if clean_path is not None else DEFAULT_CLEAN_PATH

    if sample_week:
        end_d = date.today()
        start_d = end_d - timedelta(days=7)
        target_raw = base_raw / "_sample_week"
        target_clean = base_clean.parent / "sample_week_series.parquet"
        dl = AlfredDownloader(specs=specs, raw_dir=target_raw, clean_path=target_clean)
        return dl.download_all(
            obs_start=start_d.isoformat(),
            obs_end=end_d.isoformat(),
            realtime_start=start_d.isoformat(),
            realtime_end=DEFAULT_REALTIME_END,
            refresh=True,
            estimated_gb=0.001,
        )

    dl = AlfredDownloader(specs=specs, raw_dir=base_raw, clean_path=base_clean)
    return dl.download_all(
        obs_start=obs_start,
        obs_end=obs_end,
        realtime_start=obs_start,
        realtime_end=DEFAULT_REALTIME_END,
        refresh=refresh,
        estimated_gb=0.01,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download ALFRED first-published macro series (Task D8).")
    parser.add_argument("--sample-week", action="store_true", help="Download a 1-week sample and validate.")
    parser.add_argument("--refresh", action="store_true", help="Ignore resume checkpoints and refetch.")
    parser.add_argument("--obs-start", default=DEFAULT_OBS_START, help="Observation start YYYY-MM-DD.")
    parser.add_argument("--obs-end", default=None, help="Observation end YYYY-MM-DD.")
    parser.add_argument("--series", nargs="*", default=None, help="Optional subset of FRED series IDs.")
    args = parser.parse_args(argv)

    df = run_d8_download(
        sample_week=args.sample_week,
        obs_start=args.obs_start,
        obs_end=args.obs_end,
        refresh=args.refresh,
        series_ids=args.series,
    )
    print(f"D8 complete: {len(df)} rows across {df['source'].nunique() if not df.empty else 0} series.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
