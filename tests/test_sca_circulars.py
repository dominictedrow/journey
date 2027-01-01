"""Offline tests of ``sources.sca_circulars`` on synthetic SCA payloads.

``tests/fixtures/payloads/sca/circulars.json`` holds nine paraphrased, synthetic circular
pages in the shape the site serves: an index row plus the JSON article payload, with HTML
trimmed of styling and empty paragraphs and graph links trimmed to one. The two
``index_page*.html`` files are the index in its observed shape, cut to three and two rows.
Their pager control name is deliberately not the live one, so that the test exercises
discovery rather than a constant. Each document keeps the real one's structure and facts:
IDs, circular numbers and references, dates, percentages, rate codes, vessel segments, slugs.
It also keeps the short phrases the parser keys on ("remain in force until", "rebate of
X%"). The prose is reworded, and no SCA text is committed.
"""

from __future__ import annotations

import json
from datetime import date
from urllib.parse import parse_qs

import httpx
import numpy as np
import pandas as pd
import pytest

from chokepoint import announcements as ann
from chokepoint import features, fetch
from chokepoint.sources import sca_circulars as sca

FIXTURE_PAGER = "ctl00$ctl60$g_0f1e2d3c_aaaa_bbbb_cccc_0123456789ab$ctl00$_aspNetContentPager"


@pytest.fixture
def circulars(payload_dir) -> dict[str, dict]:
    return json.loads((payload_dir / "sca" / "circulars.json").read_text(encoding="utf-8"))


def _index_row(entry: dict) -> dict:
    row = {new: entry["index"][old] for old, new in sca._ROW_FIELDS.items()}
    row["publishing_date"] = pd.Timestamp(
        pd.to_datetime(row["publishing_date"], format="%d %B %Y")
    )
    return row


def _parse(circulars, circular_id: str, prior: pd.DataFrame | None = None) -> pd.DataFrame:
    entry = circulars[circular_id]
    return sca.parse_circular(_index_row(entry), entry["payload"], prior=prior)


def _one(frame: pd.DataFrame, measure: str) -> pd.Series:
    rows = frame.loc[frame["measure"] == measure]
    assert len(rows) == 1, f"{measure}: {len(rows)} rows in {list(frame['measure'])}"
    return rows.iloc[0]


def _index_frame(circulars) -> pd.DataFrame:
    return pd.DataFrame([_index_row(entry) for entry in circulars.values()])


def _raw(circulars, fetched_on: str | None = "2026-12-31") -> pd.DataFrame:
    raw = _index_frame(circulars)
    raw["payload"] = [json.dumps(circulars[i]["payload"]) for i in raw["id"]]
    raw["fetched_on"] = pd.Timestamp(fetched_on) if fetched_on else pd.NaT
    return raw.reindex(columns=list(sca.RAW_COLUMNS))


def _payload(text: str) -> dict:
    return {
        "updatingArticles": [],
        "Articles": [
            {
                "ID": 1,
                "ArticleName": "Article One:",
                "ArticleText": text,
                "ArticlesUpdatedByThisArticle": [],
                "ArticlesUpdatedThisArticle": [],
            }
        ],
    }


def _row(circular_id: str, title: str, published: str, brief: str = "") -> dict:
    return {
        "id": circular_id,
        "title": title,
        "brief": brief,
        "publishing_date": pd.Timestamp(published),
        "server_url": f"/English/Navigation/NavigationCirculars/Pages/x{circular_id}.aspx",
        "file_leaf_ref": f"x{circular_id}.aspx",
    }


# --------------------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------------------


def test_index_page_rows_count_form_and_pager(payload_dir):
    page = (payload_dir / "sca" / "index_page1.html").read_text(encoding="utf-8")
    rows, total, form, target = sca.parse_index_page(page)
    assert total == 5
    assert list(rows["id"]) == ["528", "527", "523"]
    assert list(rows.columns) == list(sca.INDEX_COLUMNS)
    assert rows["publishing_date"].iloc[0] == pd.Timestamp("2026-12-23")
    # &#xD;&#xA; decoded and collapsed, &quot;/curly quotes intact, no trailing whitespace.
    assert "\r" not in rows["brief"].iloc[1] and rows["brief"].iloc[1].endswith("directions")
    assert rows["server_url"].iloc[0].endswith("/PC_54_2026.aspx")
    assert target == FIXTURE_PAGER
    assert form["__VIEWSTATE"] == "/wEPDwUBMA9kFgJmPAGE1"
    assert {"__EVENTVALIDATION", "__VIEWSTATEGENERATOR", "__REQUESTDIGEST"} <= set(form)


def test_index_page_without_a_count_raises():
    with pytest.raises(fetch.FetchError, match="TotalItemsCount"):
        sca.parse_index_page("<html><Row ID='1'></Row></html>")


def test_postback_form_carries_state_and_asks_for_the_page():
    body = sca.postback_form(
        {"__VIEWSTATE": "v", "__EVENTVALIDATION": "e", "__EVENTTARGET": "", "X": "1"},
        FIXTURE_PAGER,
        7,
    )
    assert body == {
        "__VIEWSTATE": "v",
        "__EVENTVALIDATION": "e",
        "__EVENTTARGET": FIXTURE_PAGER,
        "__EVENTARGUMENT": "7",
        "X": "1",
    }
    with pytest.raises(fetch.FetchError, match="__VIEWSTATE"):
        sca.postback_form({"__EVENTVALIDATION": "e"}, FIXTURE_PAGER, 2)


def test_count_mismatch_raises():
    frame = pd.DataFrame({"id": ["1", "2", "2"]})
    with pytest.raises(fetch.FetchError, match="TotalItemsCount=3"):
        sca.check_count(frame, 3)
    sca.check_count(pd.DataFrame({"id": ["1", "2"]}), 2)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    for name, value in {
        "PROJECT_ROOT": tmp_path,
        "SNAPSHOT_ROOT": tmp_path / "snapshots",
        "MANIFEST_PATH": tmp_path / "MANIFEST.json",
        "CACHE_DIR": tmp_path / "cache",
    }.items():
        monkeypatch.setattr(fetch, name, value)
    monkeypatch.setenv("CHOKEPOINT_NO_SLEEP", "1")
    monkeypatch.setattr(sca, "_today", lambda: date(2026, 12, 31))
    return tmp_path


def _site(payload_dir, circulars, log, *, page2="index_page2.html"):
    pages = {
        name: (payload_dir / "sca" / name).read_text(encoding="utf-8")
        for name in ("index_page1.html", page2)
    }

    def handler(request: httpx.Request) -> httpx.Response:
        log.append(request)
        if request.url.path.endswith("GetUpdatedCircularsAndArticles"):
            circular_id = request.url.params["circularSPID"]
            entry = circulars.get(circular_id)
            payload = entry["payload"] if entry else {"updatingArticles": [], "Articles": []}
            return httpx.Response(200, json=payload)
        if request.method == "POST":
            form = parse_qs(request.content.decode())
            assert form["__EVENTTARGET"] == [FIXTURE_PAGER]
            assert form["__EVENTARGUMENT"] == ["2"]
            assert form["__VIEWSTATE"] == ["/wEPDwUBMA9kFgJmPAGE1"]
            return httpx.Response(200, text=pages[page2])
        return httpx.Response(200, text=pages["index_page1.html"])

    return httpx.MockTransport(handler)


def test_harvest_pages_by_postback_and_caches(payload_dir, circulars, isolated):
    log: list[httpx.Request] = []
    with httpx.Client(transport=_site(payload_dir, circulars, log)) as client:
        index = sca.harvest_index(client)
        assert list(index["id"]) == ["528", "527", "523", "470", "432"]
        assert [r.method for r in log] == ["GET", "POST"]
        again = sca.harvest_index(client)  # same UTC day: served from the cache
    assert len(log) == 2
    pd.testing.assert_frame_equal(index, again)


def test_harvest_that_stops_short_raises(payload_dir, circulars, isolated):
    log: list[httpx.Request] = []
    transport = _site(payload_dir, circulars, log, page2="index_page1.html")
    with httpx.Client(transport=transport) as client, pytest.raises(
        fetch.FetchError, match="no new rows"
    ):
        sca.harvest_index(client)


# --------------------------------------------------------------------------------------
# One circular
# --------------------------------------------------------------------------------------


def test_html_to_text_normalises_nbsp_tags_and_bidi_marks():
    text = sca.html_to_text(
        "<h4><span>granted a rebate of&nbsp;</span><b>40</b>%\u00a0of <span>\u200e</span>"
        "dues</h4><p>remain <span>inforce</span> until</p>"
    )
    assert text == "granted a rebate of 40% of dues remain inforce until"


def test_general_dues_change_one_row_per_segment(circulars):
    out = _parse(circulars, "383")
    values = dict(zip(out["measure"], out["value"], strict=True))
    plus15 = ["container", "crude_tanker", "product_tanker", "lpg", "lng", "chemical",
              "vehicle_carrier", "cruise", "sfu"]
    plus5 = ["dry_bulk", "general_cargo", "roro", "other"]
    assert values == {
        **{f"dues_change_pct.{s}": 15.0 for s in plus15},
        **{f"dues_change_pct.{s}": 5.0 for s in plus5},
    }
    assert set(out["effective_from"]) == {pd.Timestamp("2024-01-15")}
    assert out["effective_to"].isna().all()
    # Para (c) names an exemption with no number; circular 8/2023 sets it, not this one.
    assert not out["measure"].str.startswith("route_exemption").any()


def test_laden_and_ballast_surcharges_from_rate_codes(circulars):
    out = _parse(circulars, "365")
    assert _one(out, "surcharge_pct.crude_tanker_laden")["value"] == 25.0
    assert _one(out, "surcharge_pct.crude_tanker_ballast")["value"] == 15.0
    assert set(out["effective_from"]) == {pd.Timestamp("2023-04-01")}


def test_surcharge_amendment_takes_the_new_rate_not_the_old(circulars):
    row = _one(_parse(circulars, "523"), "surcharge_pct.container")
    assert row["value"] == 17.0  # "amended to be 17% ... rather than 12%"
    assert row["effective_from"] == pd.Timestamp("2027-03-15")
    assert row["announced_on"] == pd.Timestamp("2026-12-23")
    assert "c2_2026" in row["revises"]


def test_unconditional_rebate_for_a_period_of_90_days(circulars):
    row = _one(_parse(circulars, "432"), "rebate_pct.container_130k")
    assert row["value"] == 15.0
    assert row["effective_from"] == pd.Timestamp("2025-05-15")
    assert row["effective_to"] == pd.Timestamp("2025-05-15") + pd.Timedelta(days=89)


def test_route_rebate_is_the_lineage_maximum_on_sailing_dates(circulars):
    row = _one(_parse(circulars, "389"), "route_rebate_max_pct.container.c2_2016")
    assert row["value"] == 60.0  # 40 / 60 / 50 by range
    assert (row["effective_from"], row["effective_to"]) == (
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-06-30"),
    )
    assert "sailing dates" in row["note"]


def test_renewal_with_no_graph_links_is_parsed_from_text_and_carries_the_value(circulars):
    payload = circulars["409"]["payload"]
    assert payload["updatingArticles"] == []
    assert all(not a["ArticlesUpdatedByThisArticle"] for a in payload["Articles"])
    prior = _parse(circulars, "389")
    row = _one(_parse(circulars, "409", prior=prior), "route_rebate_max_pct.container.c2_2016")
    assert row["value"] == 60.0
    assert row["effective_from"] == row["announced_on"] == pd.Timestamp("2024-06-05")
    assert row["effective_to"] == pd.Timestamp("2024-12-31")


def test_renewal_without_its_lineage_in_prior_emits_nothing_rather_than_guessing(circulars):
    assert _parse(circulars, "409").empty  # the text states no percentage


def test_renewal_and_suspension_follow_the_lineage(circulars):
    prior = _parse(circulars, "432")
    renewed = _parse(circulars, "450", prior=prior)
    row = _one(renewed, "rebate_pct.container_130k")
    assert (row["value"], row["effective_from"], row["effective_to"]) == (
        15.0,
        pd.Timestamp("2025-07-29"),
        pd.Timestamp("2025-12-31"),
    )
    prior = pd.concat([prior, renewed], ignore_index=True)
    cancel = _one(_parse(circulars, "470", prior=prior), "rebate_pct.container_130k")
    assert cancel["action"] == "cancel"
    assert np.isnan(cancel["value"])
    assert cancel["effective_from"] == pd.Timestamp("2026-04-07")
    assert pd.isna(cancel["effective_to"])
    assert "c3_2025" in cancel["revises"]


def test_procedural_circular_emits_no_rows(circulars):
    assert _parse(circulars, "429").empty


def test_route_rebate_behind_nbsp_is_read():
    text = (
        "<p>1)&nbsp;Laden or ballast “Containerships” coming from ports at the US Gulf and "
        "heading to “Port Klang” shall be granted a rebate&nbsp;of&nbsp;45<span>%</span>.</p>"
        "<p>This circular applies to vessels sailing from port of origin from the 1<sup>st"
        "</sup>&nbsp;of March 2027 until the 31<sup>st</sup> of August 2027.</p>"
    )
    out = sca.parse_circular(_row("9001", "Circular No. (9/2027)", "2027-02-01"), _payload(text))
    row = _one(out, "route_rebate_max_pct.container.c9_2027")
    assert row["value"] == 45.0
    assert row["effective_to"] == pd.Timestamp("2027-08-31")


def test_an_unknown_rate_group_or_two_segments_emit_nothing():
    rate_11 = (
        "<p>Vessels [Rate (11) of the Transit Dues Schedule] will be charged with a surcharge "
        "of 9% from Suez Canal normal transit dues.</p><p>Applicable from 1 May 2027.</p>"
    )
    two = (
        "<p>“Containerships” and “Vehicles Carriers” will be charged with a surcharge of 9% "
        "from Suez Canal normal transit dues.</p><p>Applicable from 1 May 2027.</p>"
    )
    for text in (rate_11, two):
        row = _row("9002", "Circular No. (4/2027)", "2027-04-01")
        assert sca.parse_circular(row, _payload(text)).empty


def test_parse_payloads_matches_the_ground_truth_on_the_fixture_documents(circulars):
    parsed = sca.parse_payloads(_index_frame(circulars), {k: v["payload"] for k, v in
                                                          circulars.items()})
    truth = ann.load_ground_truth("sca_circulars")
    truth = truth.loc[truth["source_id"].isin({f"SCA-{i}" for i in circulars})]
    report = ann.score_against_ground_truth(parsed, truth)
    assert report["missed"] == [] and report["spurious"] == []
    assert report["field_errors"] == []
    assert report["matched_rows"] == report["truth_rows"] == 21


# --------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------


def _rows(frame: pd.DataFrame, variable: str) -> dict[str, tuple[float, str]]:
    name = features.feature_name("sca_circulars", "suez", variable)
    part = frame.loc[frame["feature"] == name]
    return {
        str(r.week_start.date()): (round(r.value, 4), str(r.available_at.date()))
        for r in part.itertuples()
    }


def test_to_features_validates_and_uses_declared_names(circulars):
    assert isinstance(sca.SOURCE, features.CovariateSource)
    out = sca.SOURCE.to_features(_raw(circulars))
    features.validate_features(out, source="sca_circulars")
    declared = {sca.SOURCE.meta.feature("suez", v) for v in sca.SOURCE.meta.variables}
    assert set(out["feature"]) <= declared
    assert "sca_circulars.suez.surcharge_pct_container_lead2w" in set(out["feature"])


def test_no_lead_row_is_available_later_than_its_lead_allows(circulars):
    out = sca.SOURCE.to_features(_raw(circulars))
    lead = out["feature"].str.extract(r"_lead(\d+)w$")[0].astype(int)
    limit = out["week_start"] - pd.to_timedelta(lead * 7, unit="D")
    assert (out["available_at"] <= limit).all()


def test_dues_change_appears_only_on_fully_covered_weeks_known_in_time(circulars):
    out = sca.SOURCE.to_features(_raw(circulars))
    lead4 = _rows(out, "dues_change_pct_container_lead4w")
    assert "2024-01-14" not in lead4  # six of seven days in force, and no default
    assert lead4["2024-01-21"] == (15.0, "2023-10-16")


def test_route_aggregate_counts_lineages_and_carries_renewals(circulars):
    out = sca.SOURCE.to_features(_raw(circulars))
    value = _rows(out, "route_rebate_max_pct_container_lead2w")
    active = _rows(out, "route_rebates_active_container_lead2w")
    assert value["2024-02-04"] == (60.0, "2023-12-13")
    assert active["2024-02-04"] == (1.0, "2023-12-13")
    # Renewal 409 (5 June 2024) is what keeps July 2024 at 60.
    assert value["2024-07-21"] == (60.0, "2024-06-05")
    # Lead 4 for the week of 30 June reads as of 2 June, before the renewal: only 30 June
    # itself is covered, so the week is 60 on one day in seven.
    lead4 = _rows(out, "route_rebate_max_pct_container_lead4w")
    assert lead4["2024-06-30"] == (round(60 / 7, 4), "2023-12-13")
    assert value["2025-02-02"] == (0.0, "2025-01-19")
    assert active["2025-02-02"][0] == 0.0


def test_features_stop_at_the_harvest_day_plus_the_longest_lead(circulars):
    out = sca.SOURCE.to_features(_raw(circulars, fetched_on="2027-02-01"))
    assert out["week_start"].max() == pd.Timestamp("2027-01-31") + pd.Timedelta(weeks=4)
    later = _rows(out, "surcharge_pct_container_lead2w")
    assert later["2027-02-28"] == (0.0, "2027-02-14")  # nothing in force yet: default


def test_to_features_survives_the_harness(circulars, harness_smoke):
    harness_smoke(sca.SOURCE.to_features(_raw(circulars)))


def test_fetch_snapshots_raw_and_reuses_the_payload_cache(payload_dir, circulars, isolated):
    log: list[httpx.Request] = []
    window = {"start": date(2025, 1, 1), "end": date(2026, 12, 31)}
    with httpx.Client(transport=_site(payload_dir, circulars, log)) as client:
        raw = sca.SOURCE.fetch(**window, client=client)
        api_calls = [r for r in log if "SCAAPI" in str(r.url)]
        assert sorted(r.url.params["circularSPID"] for r in api_calls) == [
            "432", "470", "523", "527", "528"
        ]
        assert api_calls[0].url.params["lang"] == "English"
        assert {r.url.params["circularSPID"]: r.url.params["publishingDate"]
                for r in api_calls}["432"] == "05/13/2025"
        log.clear()
        sca.SOURCE.fetch(**window, client=client)
    assert log == []  # index cached for the day, payloads cached for good
    assert list(raw.columns) == list(sca.RAW_COLUMNS)
    assert set(raw["fetched_on"]) == {pd.Timestamp("2026-12-31")}
    entries = fetch.read_manifest()["entries"]
    assert [e["source"] for e in entries] == ["sca_circulars"]
    assert entries[0]["rows"] == 5
    features.validate_features(sca.SOURCE.to_features(raw), source="sca_circulars")


def test_fetch_ignores_a_late_start_because_a_lineage_needs_its_history(
    payload_dir, circulars, isolated
):
    """Periodical 3/2026 suspends Circular 3/2025, and a renewal states no percentage of
    its own: dropping documents published before ``start`` strands the lineage.
    build_features' default start is 2018, and 2/2016 is renewed every six months."""
    log: list[httpx.Request] = []
    with httpx.Client(transport=_site(payload_dir, circulars, log)) as client:
        raw = sca.SOURCE.fetch(start=date(2026, 1, 1), end=date(2026, 12, 31), client=client)
    assert "432" in set(raw["id"].astype(str))  # published 2025-05-13
    parsed = sca.parse_payloads(
        raw.assign(publishing_date=pd.to_datetime(raw["publishing_date"])),
        {str(i): json.loads(p) for i, p in zip(raw["id"], raw["payload"])},
    )
    suspension = parsed.loc[parsed["source_id"] == "SCA-470"]
    assert list(suspension["action"]) == ["cancel"]


# --------------------------------------------------------------------------------------
# Ground truth against the real cache (needs a prior `SOURCE.fetch`)
# --------------------------------------------------------------------------------------


@pytest.mark.network
@pytest.mark.slow
def test_ground_truth_score_on_the_cached_archive():
    cache = fetch.CACHE_DIR / "sca"
    # The FAT drive writes ._* AppleDouble sidecars next to every file; they are not data.
    indexes = sorted(cache.glob("index_*.json")) if cache.is_dir() else []
    if not indexes:
        pytest.skip(f"no harvested SCA index under {cache}; run sca_circulars.SOURCE.fetch first")
    index = pd.DataFrame(json.loads(indexes[-1].read_text(encoding="utf-8")))
    index["publishing_date"] = pd.to_datetime(index["publishing_date"])
    payloads = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in cache.glob("*.json")
        if not path.stem.startswith(("index_", "._"))
    }
    truth = ann.load_ground_truth("sca_circulars")
    wanted = {s.removeprefix("SCA-") for s in truth["source_id"]}
    if not wanted <= set(payloads):
        pytest.skip(f"cache lacks payloads for {sorted(wanted - set(payloads))}")
    report = ann.score_against_ground_truth(sca.parse_payloads(index, payloads), truth)
    assert report["row_precision"] >= 0.95, report
    assert report["row_recall"] >= 0.9, report
    for name, score in report["fields"].items():
        assert score["precision"] >= 0.9, (name, report["field_errors"])
