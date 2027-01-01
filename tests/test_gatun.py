"""Offline tests of ``sources.gatun`` on hand-built payloads (no ACP values are committed)."""

from __future__ import annotations

from datetime import date

import httpx
import pandas as pd
import pytest

from chokepoint import backtest, features, fetch
from chokepoint.sources import gatun

LEVEL = "gatun.gatun_lake.level_ft"
LEAD2 = "gatun.gatun_lake.projected_level_ft_lead2w"
LEAD4 = "gatun.gatun_lake.projected_level_ft_lead4w"


def _text(payload_dir, name: str) -> str:
    return (payload_dir / "gatun" / name).read_bytes().decode("utf-8")


def _history(payload_dir) -> pd.DataFrame:
    return gatun.parse_history(_text(payload_dir, "history.csv")).assign(record="history")


def _vintage(payload_dir, name: str, issued: str) -> pd.DataFrame:
    frame = gatun.parse_projection(_text(payload_dir, name), vintage_date=date.fromisoformat(issued))
    return frame.assign(record="projection")


def _raw(*frames: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(frames, ignore_index=True).reindex(columns=list(gatun.RAW_COLUMNS))


@pytest.fixture
def raw(payload_dir) -> pd.DataFrame:
    return _raw(
        _history(payload_dir),
        _vintage(payload_dir, "projection_a.csv", "2026-01-04"),
        _vintage(payload_dir, "projection_b.csv", "2026-01-18"),
    )


def _rows(frame: pd.DataFrame, feature: str) -> dict[str, tuple[float, str]]:
    part = frame.loc[frame["feature"] == feature]
    return {
        str(row.week_start.date()): (round(row.value, 4), str(row.available_at.date()))
        for row in part.itertuples()
    }


def test_source_satisfies_the_interface(raw):
    assert isinstance(gatun.SOURCE, features.CovariateSource)
    emitted = set(gatun.SOURCE.to_features(raw)["feature"])
    assert emitted == {gatun.SOURCE.meta.feature("gatun_lake", v) for v in
                       gatun.SOURCE.meta.variables}


def test_history_values_and_publication_dates(raw):
    """Saturday + 3 days; a 4-day week and the unfinished last week emit nothing."""
    assert _rows(gatun.SOURCE.to_features(raw), LEVEL) == {
        "2026-01-04": (80.3, "2026-01-13"),
        "2026-01-11": (81.2, "2026-01-20"),
        "2026-01-25": (83.3, "2026-02-03"),
    }


def test_each_lead_takes_the_newest_vintage_old_enough(raw):
    out = gatun.SOURCE.to_features(raw)
    # Vintage B is issued exactly 14 days before week 02-01, so it wins that week at
    # lead 2. The 2-day week 02-08 of vintage A is too short to count.
    assert _rows(out, LEAD2) == {
        "2026-01-18": (81.0, "2026-01-04"),
        "2026-02-01": (82.0, "2026-01-18"),
        "2026-02-08": (83.0, "2026-01-18"),
    }
    assert _rows(out, LEAD4) == {"2026-02-01": (80.0, "2026-01-04")}
    draft = _rows(out, "gatun.gatun_lake.projected_neopanamax_draft_ft_lead2w")
    assert draft["2026-02-08"] == (49.0, "2026-01-18")


def test_a_vintage_one_day_too_late_is_not_used(payload_dir):
    out = gatun.SOURCE.to_features(
        _raw(
            _vintage(payload_dir, "projection_a.csv", "2026-01-04"),
            _vintage(payload_dir, "projection_b.csv", "2026-01-19"),
        )
    )
    assert _rows(out, LEAD2)["2026-02-01"] == (80.0, "2026-01-04")


def test_a_later_vintage_never_changes_what_was_already_known(payload_dir):
    first = _vintage(payload_dir, "projection_a.csv", "2026-01-04")
    second = _vintage(payload_dir, "projection_b.csv", "2026-01-19")
    before = gatun.SOURCE.to_features(_raw(first))
    after = gatun.SOURCE.to_features(_raw(first, second))
    cutoff = "2026-01-18"
    pd.testing.assert_frame_equal(
        backtest.features_as_known(before, cutoff).reset_index(drop=True),
        backtest.features_as_known(after, cutoff).reset_index(drop=True),
    )


def test_projection_preamble_is_skipped_and_a_format_change_raises(payload_dir):
    frame = gatun.parse_projection(
        _text(payload_dir, "projection_a.csv"), vintage_date=date(2026, 1, 4)
    )
    assert len(frame) == 11
    assert frame["date"].iloc[0] == pd.Timestamp("2026-01-18")
    assert frame["projected_panamax_draft_ft"].iloc[0] == 38.0
    with pytest.raises(fetch.FetchError):
        gatun.parse_projection("a\nb\nc,d\n1,2\n", vintage_date=date(2026, 1, 4))


def test_to_features_survives_the_harness(raw, harness_smoke):
    harness_smoke(gatun.SOURCE.to_features(raw))


def test_projection_features_alone_survive_the_harness(payload_dir, harness_smoke):
    harness_smoke(
        gatun.SOURCE.to_features(_raw(_vintage(payload_dir, "projection_a.csv", "2026-01-04")))
    )


def test_fetch_archives_every_vintage_under_its_download_date(payload_dir, tmp_path, monkeypatch):
    for name, value in {
        "PROJECT_ROOT": tmp_path,
        "SNAPSHOT_ROOT": tmp_path / "snapshots",
        "MANIFEST_PATH": tmp_path / "MANIFEST.json",
        "CACHE_DIR": tmp_path / "cache",
    }.items():
        monkeypatch.setattr(fetch, name, value)
    served = {"projection": "projection_a.csv"}

    def handler(request: httpx.Request) -> httpx.Response:
        is_history = request.url.path.endswith(gatun.HISTORY_FILE)
        name = "history.csv" if is_history else served["projection"]
        return httpx.Response(200, content=_text(payload_dir, name).encode())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        window = {"start": date(2026, 1, 1), "end": date(2026, 1, 31), "client": client}
        monkeypatch.setattr(gatun, "_today", lambda: date(2026, 1, 4))
        gatun.SOURCE.fetch(**window)
        served["projection"] = "projection_b.csv"
        monkeypatch.setattr(gatun, "_today", lambda: date(2026, 1, 18))
        raw = gatun.SOURCE.fetch(**window)
        with pytest.raises(ValueError, match="back-date"):
            gatun.SOURCE.fetch(**window, snapshot_date=date(2026, 1, 4))

    assert list(raw.columns) == list(gatun.RAW_COLUMNS)
    projected = raw.loc[raw["record"] == "projection"]
    assert sorted(set(projected["vintage_date"])) == [
        pd.Timestamp("2026-01-04"),
        pd.Timestamp("2026-01-18"),
    ]
    assert raw.loc[raw["record"] == "history", "date"].max() == pd.Timestamp("2026-01-31")
    assert _rows(gatun.SOURCE.to_features(raw), LEAD2)["2026-02-01"] == (82.0, "2026-01-18")
    assert len(fetch.read_manifest()["entries"]) == 4


@pytest.mark.network
def test_live_files_still_parse():
    with httpx.Client(headers={"User-Agent": "research-client/0.1"}, timeout=90) as client:
        history = gatun.parse_history(client.get(gatun.HISTORY_URL).text)
        projection = gatun.parse_projection(
            client.get(gatun.PROJECTION_URL).text, vintage_date=date.today()
        )
    assert history["date"].min() == pd.Timestamp("1965-01-01")
    assert projection["projected_level_ft"].notna().all()


def test_download_without_a_client_uses_a_dated_cache_name(tmp_path, monkeypatch):
    """pooch reuses a cached fname forever, so the name must change with the day."""
    names = []

    def fake(url, *, source, known_hash=None, fname=None):
        names.append(fname)
        path = tmp_path / fname
        path.write_bytes(b"\xef\xbb\xbfx\n")
        return path

    monkeypatch.setattr(fetch, "fetch_file", fake)
    for day in (date(2026, 1, 4), date(2026, 1, 5)):
        assert gatun._download("u", "f.csv", today=day, client=None) == "x\n"
    assert names == ["2026-01-04_f.csv", "2026-01-05_f.csv"]
