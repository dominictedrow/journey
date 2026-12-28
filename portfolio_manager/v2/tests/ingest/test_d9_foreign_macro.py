"""Unit tests for Wave 1 Task D9 (foreign policy rates and first-published GDP)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import httpx
import pandas as pd
import pytest

from contracts.schemas import SERIES_SCHEMA, read_parquet, write_parquet
from contracts.validators import ContractViolationError, validate_series
from src.ingest.d9_foreign_macro.downloader import (
    D9Downloader,
    parse_alfred_observations,
    parse_bis_cbpol_csv,
    parse_bis_zip_bytes,
    parse_cbc_tw_policy_rates,
    parse_dgbas_tw_saqr_xlsx,
    parse_oecd_qna_growth_csv,
    parse_oecd_stes_revisions_ea20_qoq,
)


def _make_bis_csv_bytes() -> bytes:
    csv_text = (
        "FREQ:Frequency,REF_AREA:Reference area,TIME_PERIOD:Time period or range,OBS_VALUE:Observation Value\n"
        "D: Daily,US: United States,2026-12-18,4.375\n"
        "D: Daily,XM: Euro area,2026-12-18,3.00\n"
        "D: Daily,GB: United Kingdom,2026-12-18,4.75\n"
        "D: Daily,JP: Japan,2016-09-21,-0.1\n"
        "D: Daily,CN: China,2026-12-18,1.50\n"
        "D: Daily,IN: India,2026-10-19,6.50\n"
        "D: Daily,KR: Korea,2026-12-07,3.00\n"
        "D: Daily,CA: Canada,2026-12-18,3.25\n"
        "M: Monthly,US: United States,2026-12,4.375\n"
        "D: Daily,BR: Brazil,2026-12-18,12.25\n"
        "D: Daily,US: United States,2026-12-19,\n"
    )
    return csv_text.encode("utf-8")


def _make_bis_zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("WS_CBPOL_csv_flat.csv", _make_bis_csv_bytes())
    return buf.getvalue()


def _make_dgbas_xlsx_bytes() -> bytes:
    """Build a minimal valid 6-sheet XLSX archive with sheet6 containing Taiwan saqr data."""
    buf = io.BytesIO()
    shared = [
        "Title",
        "2015Q4",
        "2016Q1",
        "2026Q2(r)",
        "2026Q3(p)",
        "2026Q4(f)",
        "2027Q1(f)",
    ]
    ss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        + "".join(f"<si><t>{s}</t></si>" for s in shared)
        + "</sst>"
    )
    empty_sheet = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData/></worksheet>"
    )
    sheet6_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        '<row r="1"><c r="A1" t="s"><v>0</v></c></row>'
        '<row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2"><v>0.40</v></c></row>'
        '<row r="3"><c r="A3" t="s"><v>2</v></c><c r="B3"><v>1.46</v></c></row>'
        '<row r="4"><c r="A4" t="s"><v>3</v></c><c r="B4"><v>2.33</v></c></row>'
        '<row r="5"><c r="A5" t="s"><v>4</v></c><c r="B5"><v>2.86</v></c></row>'
        '<row r="6"><c r="A6" t="s"><v>5</v></c><c r="B6"><v>2.11</v></c></row>'
        '<row r="7"><c r="A7" t="s"><v>6</v></c><c r="B7"><v>1.07</v></c></row>'
        "</sheetData></worksheet>"
    )
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("xl/sharedStrings.xml", ss_xml)
        for i in range(1, 6):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", empty_sheet)
        zf.writestr("xl/worksheets/sheet6.xml", sheet6_xml)
    return buf.getvalue()


def test_parse_bis_zip_maps_xm_to_eu_and_de() -> None:
    df = parse_bis_zip_bytes(_make_bis_zip_bytes(), start_date="2016-01-01")
    validate_series(df, allow_nan_values=False)
    assert set(df["asset_id"].unique()) == {"US", "EU", "DE", "UK", "JP", "CN", "IN", "KR", "CA"}
    assert (df["field"] == "policy_rate").all()
    assert (df["known_time"] > df["event_time"]).all()
    eu_val = df.loc[df["asset_id"] == "EU", "value"].iloc[0]
    de_val = df.loc[df["asset_id"] == "DE", "value"].iloc[0]
    assert eu_val == pytest.approx(3.0)
    assert de_val == pytest.approx(3.0)
    assert "BR" not in set(df["asset_id"])


def test_parse_bis_sdmx_plain_columns() -> None:
    csv_text = (
        "FREQ,REF_AREA,TIME_PERIOD,OBS_VALUE\n"
        "D,US,2026-12-18,4.375\n"
        "D,XM,2026-12-18,3.0\n"
    )
    df = parse_bis_cbpol_csv(csv_text, start_date="2026-12-01")
    assert set(df["asset_id"]) == {"US", "EU", "DE"}
    assert len(df) == 3


def test_parse_alfred_observations_earliest_vintage_and_causality() -> None:
    obs = [
        {"date": "2026-07-01", "realtime_start": "2026-12-15", "value": "2.10"},
        {"date": "2026-07-01", "realtime_start": "2026-11-16", "value": "1.97"},
        {"date": "2026-04-01", "realtime_start": "2026-03-01", "value": "1.50"},  # bad rt < date
        {"date": "2026-01-01", "realtime_start": "2026-05-15", "value": "."},
    ]
    df = parse_alfred_observations(
        obs, asset_id="IN", field="gdp_first_pub", series_id="NAEXKP01INQ657S"
    )
    validate_series(df, allow_nan_values=False)
    assert len(df) == 2
    q3 = df.loc[df["event_time"] == pd.Timestamp("2026-07-01", tz="UTC")].iloc[0]
    assert q3["value"] == pytest.approx(1.97)
    assert q3["known_time"].date().isoformat() == "2026-11-16"
    assert (df["known_time"] >= df["event_time"]).all()


def test_parse_cbc_tw_policy_rates_carry_forward_and_priority() -> None:
    daily = {
        "data": {
            "dataSets": [
                ["20151218", "1.625", "2.000", "3.875"],
                ["20160325", "1.500", "1.875", "3.750"],
                ["20240322", "2.000", "2.375", "4.250"],
            ]
        }
    }
    monthly = {
        "data": {
            "dataSets": [
                ["2016M01", "1.63", "2.00", "3.88"],
                ["2026M10", "2.00", "2.38", "-"],
            ]
        }
    }
    df = parse_cbc_tw_policy_rates(daily, monthly, start_date="2016-01-01")
    validate_series(df, allow_nan_values=False)
    jan = df.loc[df["event_time"] == pd.Timestamp("2016-01-01", tz="UTC")].iloc[0]
    # Exact 3-decimal carry-forward from EG28D01en beats rounded 1.63 from EG2AM01en
    assert jan["value"] == pytest.approx(1.625)
    assert jan["source"] == "cbc_tw:EG28D01en"
    oct_26 = df.loc[df["event_time"] == pd.Timestamp("2026-10-01", tz="UTC")].iloc[0]
    assert oct_26["value"] == pytest.approx(2.0)
    assert oct_26["known_time"] == pd.Timestamp("2026-11-01 06:00:00", tz="UTC")


def test_parse_oecd_stes_revisions_ea20_uses_earliest_edition_only() -> None:
    csv_text = (
        "REF_AREA,MEASURE,EDITION,TIME_PERIOD,OBS_VALUE\n"
        "EA20,B1GQ_Q,202305,2023-Q1,100.0\n"
        "EA20,B1GQ_Q,202308,2023-Q1,101.0\n"
        "EA20,B1GQ_Q,202308,2023-Q2,102.01\n"
        "EA20,B1GQ_Q,202311,2023-Q1,100.5\n"
        "EA20,B1GQ_Q,202311,2023-Q2,105.0\n"
    )
    df = parse_oecd_stes_revisions_ea20_qoq(csv_text, min_quarter="2023-Q2")
    validate_series(df, allow_nan_values=False)
    assert len(df) == 1
    row = df.iloc[0]
    # Uses edition 202308 (102.01 / 101.0 - 1)*100 = 1.0%, NOT revised 202311!
    assert row["asset_id"] == "EU"
    assert row["field"] == "gdp_first_pub"
    assert row["value"] == pytest.approx(1.0)
    assert row["known_time"] == pd.Timestamp("2023-09-01 00:00:00", tz="UTC")


def test_parse_oecd_qna_growth_and_dgbas_tw_excludes_forecasts() -> None:
    oecd_csv = (
        "REF_AREA,TIME_PERIOD,OBS_VALUE\n"
        "CHN,2026-Q2,0.9\n"
        "CHN,2026-Q3,1.2\n"
        "EA,2026-Q3,0.391392\n"
        "USA,2026-Q3,1.046169\n"
    )
    qna_df = parse_oecd_qna_growth_csv(oecd_csv, start_quarter="2016-Q1")
    validate_series(qna_df, allow_nan_values=False)
    assert set(qna_df["asset_id"]) == {"CN", "EU", "US"}
    assert (qna_df["field"] == "gdp_qoq").all()

    tw_df = parse_dgbas_tw_saqr_xlsx(_make_dgbas_xlsx_bytes(), start_quarter="2016Q1")
    validate_series(tw_df, allow_nan_values=False)
    assert list(tw_df["event_time"].dt.strftime("%Y-%m-%d")) == [
        "2016-01-01",
        "2026-04-01",
        "2026-07-01",
    ]
    assert list(tw_df["value"]) == pytest.approx([1.46, 2.33, 2.86])


def test_downloader_resumes_and_writes_valid_parquet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.ingest.d9_foreign_macro.downloader.log_waiting_for_dom", lambda *a, **k: None)

    bis_zip = _make_bis_zip_bytes()
    dgbas_xlsx = _make_dgbas_xlsx_bytes()
    oecd_stes_csv = (
        "REF_AREA,MEASURE,EDITION,TIME_PERIOD,OBS_VALUE\n"
        "EA20,B1GQ_Q,202308,2023-Q1,100.0\n"
        "EA20,B1GQ_Q,202308,2023-Q2,100.5\n"
    )
    oecd_qna_csv = (
        "REF_AREA,TIME_PERIOD,OBS_VALUE\n"
        "CHN,2026-Q3,1.2\n"
        "USA,2026-Q3,1.0\n"
    )
    cbc_daily = json.dumps({"data": {"dataSets": [["20160701", "1.375", "1.750", "3.625"]]}})
    cbc_monthly = json.dumps({"data": {"dataSets": [["2026M10", "2.00", "2.38", "-"]]}})

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if "stats.bis.org" in url:
            return httpx.Response(503, text="unavailable")
        if "data.bis.org" in url:
            return httpx.Response(200, content=bis_zip)
        if "api.stlouisfed.org" in url:
            sid = request.url.params.get("series_id", "")
            if sid == "IRSTCB01JPM156N":
                return httpx.Response(
                    200,
                    json={
                        "observations": [
                            {"date": "2016-01-01", "realtime_start": "2016-02-01", "value": "0.3"}
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "observations": [
                        {"date": "2020-01-01", "realtime_start": "2020-05-15", "value": "0.5"}
                    ]
                },
            )
        if "DF_STES_REVISIONS" in url:
            return httpx.Response(200, text=oecd_stes_csv)
        if "DF_QNA_EXPENDITURE_GROWTH_OECD" in url:
            return httpx.Response(200, text=oecd_qna_csv)
        if "EG28D01en" in url:
            return httpx.Response(200, text=cbc_daily)
        if "EG2AM01en" in url:
            return httpx.Response(200, text=cbc_monthly)
        if "webdata2008saar" in url:
            return httpx.Response(200, content=dgbas_xlsx)
        return httpx.Response(404)

    raw_dir = tmp_path / "raw"
    clean_path = tmp_path / "clean" / "series.parquet"
    transport = httpx.MockTransport(handler)

    with D9Downloader(raw_dir=raw_dir, clean_path=clean_path, fred_api_key="dummy", rps=50.0) as dl:
        dl.client._client = httpx.Client(transport=transport)
        df1 = dl.download_all(start_date="2016-01-01")

    assert clean_path.is_file()
    assert len(calls) > 0
    read_back = read_parquet(clean_path, "series")
    validate_series(read_back, allow_nan_values=False)
    assert len(read_back) == len(df1)
    # C5 F1 PIT guard: clean output must NEVER contain revised gdp_qoq rows
    assert "gdp_qoq" not in set(read_back["field"].unique())
    assert set(read_back["field"].unique()) == {"policy_rate", "gdp_first_pub"}
    assert set(read_back.loc[read_back["field"] == "policy_rate", "asset_id"].unique()) == {
        "CN", "JP", "EU", "UK", "DE", "IN", "KR", "CA", "US", "TW"
    }
    assert set(read_back.loc[read_back["field"] == "gdp_first_pub", "asset_id"].unique()) == {
        "US", "IN", "JP", "UK", "DE", "KR", "CA", "EU"
    }

    # Verify exact PyArrow schema match
    import pyarrow.parquet as pq

    tbl = pq.read_table(clean_path)
    assert tbl.schema.equals(SERIES_SCHEMA, check_metadata=False)

    # Verify point-in-time run_time filter catches future known_time
    with pytest.raises(ContractViolationError, match="Future known_time"):
        validate_series(read_back, run_time=pd.Timestamp("2020-01-01", tz="UTC"))

    # Second run must resume from disk and issue ZERO HTTP requests
    calls.clear()
    with D9Downloader(raw_dir=raw_dir, clean_path=clean_path, fred_api_key="dummy", rps=50.0) as dl2:
        dl2.client._client = httpx.Client(transport=transport)
        df2 = dl2.download_all(start_date="2016-01-01")

    assert calls == []
    assert len(df2) == len(df1)
    # Smoke check write_parquet roundtrip with empty DataFrame
    empty_p = tmp_path / "empty.parquet"
    write_parquet(df2.iloc[0:0], empty_p, "series")
    assert read_parquet(empty_p, "series").empty


def test_real_d9_clean_parquet_has_zero_gdp_qoq_rows_if_present() -> None:
    clean_dir = Path(__file__).resolve().parents[2] / "data" / "clean" / "d9_foreign_macro"
    clean_path = clean_dir / "series.parquet"
    if not clean_path.is_file():
        pytest.skip("Full D9 series.parquet not yet downloaded")
    df = read_parquet(clean_path, "series")
    validate_series(df, allow_nan_values=False)
    assert int((df["field"] == "gdp_qoq").sum()) == 0
    assert set(df["field"].unique()) == {"policy_rate", "gdp_first_pub"}
    assert set(df.loc[df["field"] == "policy_rate", "asset_id"].unique()) == {
        "CN", "JP", "EU", "UK", "DE", "IN", "KR", "CA", "US", "TW"
    }
    assert set(df.loc[df["field"] == "gdp_first_pub", "asset_id"].unique()) == {
        "US", "IN", "JP", "UK", "DE", "KR", "CA", "EU"
    }
    sample_path = clean_dir / "sample_week_series.parquet"
    if sample_path.is_file():
        sdf = read_parquet(sample_path, "series")
        validate_series(sdf, allow_nan_values=False)
        assert int((sdf["field"] == "gdp_qoq").sum()) == 0
