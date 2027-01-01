"""Weather and wave covariates from Open-Meteo: ERA5 and ERA5-Ocean at fixed points.

Data by Open-Meteo.com (CC BY 4.0), derived from Copernicus ERA5 reanalysis. No key (D-005).

Choices this module makes, and why
----------------------------------
*   **``models=era5`` on the archive API.** The default ``best_match`` can blend in the
    near-real-time ECMWF IFS analysis. That would give recent weeks a shorter real lag and a
    different model from the training years. Open-Meteo's docs advise ERA5 alone for a
    consistent long series.
*   **``models=era5_ocean`` on the marine API.** The default marine model returns nulls
    before about October 2021 (RESEARCH section 3). A null is never turned into zero here:
    a week with any null day has no row.
*   **ERA5 only, no visibility** (null in the archive API).
*   **Points, not boxes.** One ERA5 cell per chokepoint, at the point in :data:`POINTS`.
    Wind and gusts come from the same coordinates as the waves. The Panama watershed is the
    unweighted mean of three cells (Gatun, Alajuela, upper Chagres); a day missing any of
    the three is missing. The coordinates are this module's own choice of approach water,
    not a published definition of each strait.

Availability
------------
A week is complete on its Saturday and is stamped available :data:`AVAILABLE_LAG_DAYS` = 8
days later (``week_start + 14``). Open-Meteo documents a 5-day delay for ERA5 and
ERA5-Ocean; on 2026-12-31 the newest non-null day from both endpoints was 2026-12-25 (6
days, observed). The other 2 days are this module's margin.

Residual leak: only the current vintage is served. Recent ERA5 is the preliminary ERA5T,
later replaced by final ERA5 (normally without material change), so a historical row can
differ slightly from what was served on its ``available_at``. Rows before Open-Meteo or
ERA5T offered that delay are stamped with the same modern lag.

Variables
---------
``wind_speed_max_mean``
    weekly mean of daily maximum 10 m wind speed, km/h
``wind_gust_max``
    weekly maximum 10 m gust, km/h
``wave_height_max_mean``, ``wave_height_max``
    weekly mean and maximum of daily maximum significant wave height, m
``precipitation_sum``, ``precipitation_sum_28d``
    watershed rain in mm: the week's total, and the 28 days ending on its Saturday
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import httpx
import pandas as pd

from chokepoint import features, fetch

__all__ = [
    "ARCHIVE_URL",
    "AVAILABLE_LAG_DAYS",
    "MARINE_URL",
    "POINTS",
    "RAW_COLUMNS",
    "SOURCE",
    "OpenMeteoSource",
    "parse_payload",
]

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"

AVAILABLE_LAG_DAYS = 8
ROLLING_DAYS = 28
RAW_COLUMNS = ("date", "geography", "point", "variable", "value")

#: geography -> {point label: (latitude, longitude)}.
POINTS: dict[str, dict[str, tuple[float, float]]] = {
    "suez": {"port_said_approach": (31.6, 32.4)},
    "panama": {"colon_approach": (9.6, -79.9)},
    "bosporus": {"black_sea_entrance": (41.4, 29.2)},
    "bab_el_mandeb": {"strait": (12.5, 43.5)},
    "malacca": {"mid_strait": (2.5, 101.5)},
    "hormuz": {"strait": (26.5, 56.5)},
    "cape": {"agulhas_bank": (-34.9, 20.9)},
    "gibraltar": {"strait": (35.95, -5.6)},
    "panama_watershed": {
        "gatun": (9.20, -79.90),
        "alajuela": (9.25, -79.60),
        "upper_chagres": (9.40, -79.40),
    },
}

_WIND = ("wind_speed_10m_max", "wind_gusts_10m_max")
_RAIN = ("precipitation_sum",)
_WAVE = ("wave_height_max",)

#: (daily field, weekly aggregation, variable slug)
_WEEKLY = (
    ("wind_speed_10m_max", "mean", "wind_speed_max_mean"),
    ("wind_gusts_10m_max", "max", "wind_gust_max"),
    ("wave_height_max", "mean", "wave_height_max_mean"),
    ("wave_height_max", "max", "wave_height_max"),
    ("precipitation_sum", "sum", "precipitation_sum"),
)


def _requests() -> list[tuple[str, str, str, tuple[str, ...], str]]:
    """``(url, geography, point, daily fields, model)``, one per location and endpoint."""
    out = []
    for geography, points in POINTS.items():
        for point in points:
            if geography == "panama_watershed":
                out.append((ARCHIVE_URL, geography, point, _RAIN, "era5"))
            else:
                out.append((ARCHIVE_URL, geography, point, _WIND, "era5"))
                out.append((MARINE_URL, geography, point, _WAVE, "era5_ocean"))
    return out


def parse_payload(payload: Mapping[str, Any], *, geography: str, point: str) -> pd.DataFrame:
    """One Open-Meteo response as long :data:`RAW_COLUMNS` rows, nulls kept as NaN."""
    daily = payload["daily"]
    dates = pd.to_datetime(daily["time"])
    blocks = [
        pd.DataFrame(
            {
                "date": dates,
                "geography": geography,
                "point": point,
                "variable": name,
                "value": pd.to_numeric(pd.Series(values), errors="coerce").astype("float64"),
            }
        )
        for name, values in daily.items()
        if name != "time"
    ]
    return pd.concat(blocks, ignore_index=True)


@dataclass(frozen=True)
class OpenMeteoSource:
    """:class:`chokepoint.features.CovariateSource` for Open-Meteo."""

    meta: features.SourceMeta

    def fetch(
        self,
        *,
        start: date,
        end: date,
        snapshot_date: date | None = None,
        client: httpx.Client | None = None,
    ) -> pd.DataFrame:
        """One request per location and endpoint over the whole range, paced, then snapshot."""
        end = min(end, datetime.now(UTC).date())
        # Open-Meteo weighs a long range as many calls (about one per 14 days) against a
        # limit of 600 a minute, so the pause grows with the range.
        pause = max(1.0, ((end - start).days + 1) / 14 / 10)
        blocks = []
        for index, (url, geography, point, fields, model) in enumerate(_requests()):
            if index:
                fetch._sleep(pause)
            latitude, longitude = POINTS[geography][point]
            payload = fetch.get_json(
                url,
                {
                    "latitude": latitude,
                    "longitude": longitude,
                    "start_date": start.isoformat(),
                    "end_date": end.isoformat(),
                    "daily": ",".join(fields),
                    "models": model,
                    "timezone": "UTC",
                },
                client=client,
            )
            blocks.append(parse_payload(payload, geography=geography, point=point))
        raw = pd.concat(blocks, ignore_index=True)
        fetch.write_snapshot(
            raw,
            source=self.meta.name,
            sort_by=["date", "geography", "point", "variable"],
            url=f"{ARCHIVE_URL} + {MARINE_URL}",
            snapshot_date=snapshot_date,
            note="daily, models=era5 and era5_ocean, timezone=UTC",
        )
        return raw

    def to_features(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Daily point values to Sunday weeks; a week with any missing day has no row."""
        missing = [column for column in RAW_COLUMNS if column not in raw.columns]
        if missing:
            raise features.FeatureError(f"openmeteo raw frame is missing {missing}")
        if raw.duplicated(subset=["date", "geography", "point", "variable"]).any():
            raise features.FeatureError("openmeteo raw frame repeats a day for one point")
        unknown = set(zip(raw["geography"], raw["point"], strict=True)) - {
            (geography, point) for geography, points in POINTS.items() for point in points
        }
        if unknown:
            raise features.FeatureError(f"openmeteo: unknown (geography, point) {sorted(unknown)}")

        blocks: list[pd.DataFrame] = []
        observed = raw.dropna(subset=["value"]).assign(date=lambda f: pd.to_datetime(f["date"]))
        for (geography, field), group in observed.groupby(["geography", "variable"]):
            by_day = group.groupby("date")["value"].agg(["mean", "count"])
            by_day = by_day.loc[by_day["count"] == len(POINTS[geography]), "mean"]
            daily = by_day.rename("value").reset_index()
            for source_field, how, variable in _WEEKLY:
                if source_field == field:
                    blocks.append(self._weekly(daily, geography, variable, how=how, min_days=7))
            if field == "precipitation_sum":
                # Trailing window over the calendar, so a gap voids every sum it touches.
                calendar_days = by_day.asfreq("D")
                rolled = calendar_days.rolling(ROLLING_DAYS, min_periods=ROLLING_DAYS).sum()
                saturdays = rolled.loc[rolled.index.day_of_week == 5].dropna()
                blocks.append(
                    self._weekly(
                        saturdays.rename("value").rename_axis("date").reset_index(),
                        geography,
                        f"precipitation_sum_{ROLLING_DAYS}d",
                        how="last",
                        min_days=1,
                    )
                )

        blocks = [block for block in blocks if len(block)]
        if not blocks:
            empty = pd.DataFrame({column: [] for column in features.FEATURE_COLUMNS})
            return features.validate_features(empty, source=self.meta.name)
        return features.validate_features(
            pd.concat(blocks, ignore_index=True), source=self.meta.name
        )

    def _weekly(
        self, daily: pd.DataFrame, geography: str, variable: str, *, how: str, min_days: int
    ) -> pd.DataFrame:
        if daily.empty:
            return pd.DataFrame(columns=list(features.FEATURE_COLUMNS))
        weekly = features.weekly_from_daily(
            daily,
            value_columns=["value"],
            available_lag_days=AVAILABLE_LAG_DAYS,
            how=how,
            min_days=min_days,
        )
        weekly["feature"] = self.meta.feature(geography, variable)
        return weekly.loc[:, list(features.FEATURE_COLUMNS)]


SOURCE = OpenMeteoSource(
    meta=features.SourceMeta(
        name="openmeteo",
        url="https://open-meteo.com/",
        licence="CC BY 4.0 (attribute Open-Meteo.com; contains Copernicus ERA5 information)",
        cadence="daily source values, aggregated to Sunday weeks",
        publication=(
            "All variables (wind, gust, wave height, precipitation): stamped 8 days after "
            "the week's Saturday. ERA5 and ERA5-Ocean are documented at a 5-day delay and "
            "were observed at 6 days on 2026-12-31; the rest is margin. Current vintage "
            "only: preliminary ERA5T is later replaced by final ERA5."
        ),
        lead="None. These are observations of past weather, never forecasts.",
        geographies=tuple(POINTS),
        variables=(
            *(variable for _, _, variable in _WEEKLY),
            f"precipitation_sum_{ROLLING_DAYS}d",
        ),
        notes="Precipitation is the Panama watershed only; wind and waves are the 8 chokepoints.",
    )
)
