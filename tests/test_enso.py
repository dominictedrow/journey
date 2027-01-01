"""Offline tests of the ENSO source.

The HTML payloads are trimmed from pages recorded from CPC on 31 Dec 2026, one per era of
the format. Synthetic status and Synopsis strings below are marked as such by being inline.
"""

from __future__ import annotations

from datetime import date

import httpx
import pandas as pd
import pytest

from chokepoint import features, fetch
from chokepoint.sources import enso

ISSUES = {"jun2001": "2001-06-01", "mar2005": "2005-03-01", "aug2009": "2009-08-01",
          "apr2024": "2024-04-01"}  # fmt: skip


def _row(kind: str, key: str, day: str, text: str) -> tuple:
    return kind, key, pd.Timestamp(day), "https://example.invalid/", text


def _raw(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(enso.RAW_COLUMNS))


@pytest.fixture
def raw(payload_dir) -> pd.DataFrame:
    folder = payload_dir / "enso"
    rows = [
        _row("discussion", key, day, (folder / f"{key}.html").read_text(encoding="utf-8"))
        for key, day in ISSUES.items()
    ]
    for line in (folder / "oni.txt").read_text().splitlines():
        rows.append(_row("oni", line[:9], "2026-01-01", line))
    for line in (folder / "wksst.txt").read_text().splitlines():
        rows.append(_row("wksst", line[:10], "2026-01-01", line))
    return _raw(rows)


@pytest.fixture
def frame(raw) -> pd.DataFrame:
    return enso.SOURCE.to_features(raw)


def _one(frame: pd.DataFrame, variable: str) -> pd.DataFrame:
    return frame.loc[frame["feature"] == f"enso.nino34.{variable}"].reset_index(drop=True)


def test_source_satisfies_the_protocol_and_owns_its_namespace(frame):
    assert isinstance(enso.SOURCE, features.CovariateSource)
    features.validate_features(frame, source="enso")
    assert {name.split(".")[2] for name in frame["feature"]} <= set(enso.SOURCE.meta.variables)


def test_statement_is_stamped_with_the_printed_date_and_carried_at_most_five_weeks(frame):
    april = _one(frame, "headline_prob_neutral")
    assert list(april["week_start"]) == list(pd.date_range("2024-04-07", periods=5, freq="7D"))
    assert set(april["available_at"]) == {pd.Timestamp("2024-04-11")}
    assert set(april["value"]) == {85.0}


def test_statement_stops_the_week_before_the_next_issue():
    page = "issued by CPC {} <p>ENSO Alert System Status: {}</p>"
    out = enso.SOURCE.to_features(
        _raw(
            [
                _row("discussion", "a", "2024-04-01", page.format("11 April 2024", "Not Active")),
                _row("discussion", "b", "2024-05-01", page.format("9 May 2024", "La Nina Watch")),
            ]
        )
    )
    la_nina = _one(out, "alert_la_nina")
    first = la_nina.loc[la_nina["available_at"] == pd.Timestamp("2024-04-11")]
    assert first["week_start"].max() == pd.Timestamp("2024-04-28")
    assert set(first["value"]) == {0.0}  # "Not Active" is a stated zero, not a gap
    assert la_nina.loc[la_nina["week_start"] == pd.Timestamp("2024-05-05"), "value"].item() == 1.0


def test_missing_status_or_probability_is_no_row(frame):
    before_alerts = frame.loc[frame["week_start"].between("2001-06-01", "2005-12-31")]
    assert before_alerts.empty  # 2001 has neither; 2005 has a Synopsis without a number
    august_2009 = frame.loc[frame["available_at"] == pd.Timestamp("2009-08-06"), "feature"]
    assert {name.split(".")[2] for name in august_2009} == {
        "alert_el_nino",
        "alert_la_nina",
        "alert_final",
    }


def test_combined_status(frame):
    april = frame.loc[frame["week_start"] == pd.Timestamp("2024-04-07")].set_index("feature")
    assert april.loc["enso.nino34.alert_el_nino", "value"] == 2.0
    assert april.loc["enso.nino34.alert_la_nina", "value"] == 1.0


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("Not Active", (0, 0, 0)),
        ("El Ni&ntilde;o Watch", (1, 0, 0)),
        ("La Niña Advisory", (0, 2, 0)),
        ("Final El Niño Advisory / La Niña Watch", (0, 1, 1)),
        ("Final La Niña Advisory", (0, 0, -1)),
    ],
)
def test_status_mapping(status, expected):
    out = enso.parse_alert_status(status)
    assert (out["alert_el_nino"], out["alert_la_nina"], out["alert_final"]) == expected


def test_unknown_status_is_loud():
    with pytest.raises(features.FeatureError):
        enso.parse_alert_status("El Nino Emergency")


@pytest.mark.parametrize(
    ("synopsis", "expected"),
    [
        ("There is a 50% chance that El Niño conditions will develop.", ("el_nino", 50.0)),
        ("El Niño is likely to transition to ENSO-neutral (~60% chance).", ("neutral", 60.0)),
        ("ENSO-neutral is favored, with a 70% chance of La Niña.", ("la_nina", 70.0)),
        ("La Niña is favored to persist (50-60% chance).", ("la_nina", 55.0)),
        ("El Niño is likely (greater than an 81&#37; chance).", ("el_nino", 81.0)),
        ("La Niña is expected to continue through spring 2008.", None),
        ("Chances are near 60% this winter.", None),
    ],
)
def test_headline_probability_refers_to_a_named_state(synopsis, expected):
    assert enso.parse_headline_probability(synopsis) == expected


def test_mistyped_issue_year_is_skipped_rather_than_backdated():
    page = "issued by CPC 10 January 2018 <p>ENSO Alert System Status: El Nino Watch</p>"
    with pytest.warns(UserWarning, match="believable publication date"):
        out = enso.SOURCE.to_features(_raw([_row("discussion", "jan2019", "2019-01-01", page)]))
    assert out.empty


def test_oni_sits_on_the_centre_month_and_is_released_after_the_season_ends(frame):
    oni = _one(frame, "oni_current_vintage")
    october = oni.loc[oni["week_start"].dt.month == 10]  # SON 2026
    assert list(october["week_start"]) == list(pd.date_range("2026-10-04", periods=4, freq="7D"))
    assert set(october["available_at"]) == {pd.Timestamp("2026-12-10")}
    assert set(october["value"]) == {2.73}


def test_weekly_sst_maps_wednesday_to_sunday_and_publishes_next_monday(frame):
    ssta = _one(frame, "weekly_ssta_current_vintage").iloc[-1]
    assert ssta["week_start"] == pd.Timestamp("2026-12-20")  # centred Wed 23 Dec
    assert ssta["available_at"] == pd.Timestamp("2026-12-28")  # Monday
    assert ssta["value"] == 3.6
    assert _one(frame, "weekly_sst_current_vintage").iloc[-1]["value"] == 30.2


def test_discussion_features_survive_the_harness(frame, harness_smoke):
    harness_smoke(frame.loc[frame["week_start"].between("2024-01-01", "2024-12-31")])


def test_observed_indices_survive_the_harness(harness_smoke):
    # Synthetic lines in the real fixed-width and ONI layouts: the recorded rows are too
    # few and too recent to give the harness an origin after their publication.
    seasons = ("DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ")
    rows = [
        _row("oni", f"{season}", "2022-01-01", f"  {season} 2022  27.00   0.50")
        for season in seasons
    ]
    for wednesday in pd.date_range("2022-01-05", periods=60, freq="7D"):
        line = f" {wednesday:%d%b%Y}".upper() + "     " + "     ".join(["27.0 0.5"] * 4)
        rows.append(_row("wksst", f"{wednesday:%Y-%m-%d}", "2022-01-01", line))
    harness_smoke(enso.SOURCE.to_features(_raw(rows)))


def test_fetch_follows_the_text_link_caches_issues_and_snapshots(
    payload_dir, tmp_path, monkeypatch
):
    monkeypatch.setenv("CHOKEPOINT_NO_SLEEP", "1")
    for attribute, path in {
        "PROJECT_ROOT": tmp_path,
        "SNAPSHOT_ROOT": tmp_path / "snapshots",
        "MANIFEST_PATH": tmp_path / "MANIFEST.json",
        "CACHE_DIR": tmp_path / "cache",
    }.items():
        monkeypatch.setattr(fetch, attribute, path)

    folder = payload_dir / "enso"
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen.append(url)
        if url == enso.ARCHIVE_URL:
            links = ("apr2024", "may2024")
            return httpx.Response(
                200,
                text="".join(
                    f'<a href="/products/analysis_monitoring/enso_disc_{m}/">' for m in links
                ),
            )
        if url == enso.ONI_URL:
            return httpx.Response(200, content=(folder / "oni.txt").read_bytes())
        if url == enso.WKSST_URL:
            return httpx.Response(200, content=(folder / "wksst.txt").read_bytes())
        if url.endswith("enso_disc_apr2024/"):
            return httpx.Response(200, text='<a href="./ensodisc.shtml">English</a>')
        if url.endswith("enso_disc_apr2024/ensodisc.shtml"):
            return httpx.Response(200, content=(folder / "apr2024.html").read_bytes())
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        for _ in range(2):
            with pytest.warns(UserWarning, match="may2024"):
                raw = enso.SOURCE.fetch(
                    start=date(2024, 1, 1),
                    end=date(2024, 12, 31),
                    snapshot_date=date(2026, 12, 31),
                    client=client,
                )

    assert list(raw["kind"]) == ["discussion"]  # the 2026 index rows are outside the window
    assert sum("apr2024" in url for url in seen) == 2  # second run read the cache
    assert (tmp_path / "snapshots" / "2026-12-31" / "enso.parquet").is_file()
    assert not _one(enso.SOURCE.to_features(raw), "headline_prob_neutral").empty


def test_a_view_source_dump_is_unwrapped_before_parsing():
    """The March 2019 discussion is archived as a view-source rendering. An escaped tag
    must not read as the alert status."""
    from chokepoint.sources import enso as en

    original = ('<p>Issued by CLIMATE PREDICTION CENTER 14 March 2019</p>'
                '<td><b>ENSO Alert System Status:</b> <font>El Ni&ntilde;o Advisory</font></td>')
    import html as _html
    cells = "".join(
        f'<tr><td class="line-number"></td><td class="line-content">'
        f'<span class="html-tag">{_html.escape(line)}</span></td></tr>'
        for line in original.split("</p>")
    )
    dump = f"<table>{cells}</table>"
    parsed = en.parse_discussion(dump)
    assert parsed["values"]["alert_el_nino"] == 2.0
    assert parsed["published"] == pd.Timestamp("2019-03-14")
