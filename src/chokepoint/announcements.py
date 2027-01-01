"""Announced policy as data: what an authority said, when it said it, and for which days.

S04 parses two archives — ACP advisories to shipping and SCA navigation circulars — and
both reduce to the same object: an **announcement**, one row per measure an issuing
document sets for a range of days. This module is the contract between the two parsers
and everything downstream, frozen by the lead before either builder started (D-035).

**Three dates that must never collapse into one** (D-014). ``announced_on`` is the day the
document was issued. ``effective_from``/``effective_to`` are the days it describes. The
**realised** outcome is what was actually in force on those days, which is only known
after every later document has been read: the 2023-10-30 advisory A-48-2023 announced 18
booking slots from 1 February 2024, and A-54-2023 replaced that with 24 from 16 January
before February arrived. A parser that writes "18 slots in February" has produced a
feature that both knows the future and is wrong about it.

The realised schedule is therefore never stored. It is **computed**, by :func:`resolve`,
as "what the archive said about day *d*, reading only documents issued on or before
*as_of*", and the realised outcome is simply ``resolve`` with ``as_of`` after the last
document. One rule does all of it:

    For each measure and each day, the value in force is the one set by the **most
    recently announced** document whose effective range covers that day. A later
    document wins over an earlier one for the days both cover, and only those days.

That rule handles every case found in the ACP and SCA texts without a special case:
postponements (A-22-2023 moves a step from 30 May to 13 June by restating both), brought
forward steps (A-17-2023 pulls A-14's and A-16's dates earlier), reversals (A-54-2023),
renewals that extend a rebate's end date (SCA periodicals), and suspensions
(``action == "cancel"``, which paints "nothing in force" over its days).

**Fixed lead, as in gatun** (D-029, D-034). A feature row is one ``(feature, week_start)``,
so many vintages of belief about one week reduce to a fixed distance from it:
``<variable>_lead2w`` for week *W* is :func:`resolve` at ``as_of = W - 14 days``, and
``_lead4w`` at ``W - 28``. ``available_at`` is the latest ``announced_on`` among the
documents that set that week's value, which is never later than ``as_of`` and which makes
the row exactly as reachable as it should be: if every winning document was issued by
``W - 28``, no later document covers those days, so the ``lead2w`` value *is* the value
known at ``W - 28`` and may honestly be used there. A week whose value is only a default
(no document covers it) is stamped ``as_of`` itself.

Pure and offline, like :mod:`chokepoint.features`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from chokepoint import features
from chokepoint.calendar import WEEK_START_SUNDAY

__all__ = [
    "ACP_MEASURES",
    "ACTIONS",
    "ANNOUNCEMENT_COLUMNS",
    "OUTCOMES",
    "SCA_KINDS",
    "SCA_MEASURE_PATTERN",
    "SCA_SEGMENTS",
    "AnnouncementError",
    "load_ground_truth",
    "outcomes",
    "resolve",
    "score_against_ground_truth",
    "validate_announcements",
    "weekly_at_lead",
]


class AnnouncementError(ValueError):
    """An announcement table breaks the contract."""


#: One row per (document, measure, effective range).
#:
#: ``source_id``   the issuing document, in the source's own spelling: ``A-48-2023`` for an
#:                 ACP advisory, ``SCA-<index ID>`` for an SCA circular page.
#: ``announced_on`` the date printed on the document (ACP) or its publishing date (SCA).
#: ``measure``     from the source module's closed vocabulary.
#: ``value``       the number the document sets; NaN only when ``action == "cancel"``.
#: ``effective_from`` / ``effective_to``  inclusive; ``effective_to`` NaT means "until
#:                 further notice".
#: ``action``      ``set`` or ``cancel``.
#: ``revises``     ``;``-joined ``source_id`` or circular references the document names as
#:                 the one it postpones, amends, renews or cancels. Informational: the
#:                 resolution rule does not need it, and that is deliberate — the SCA
#:                 amendment graph is incomplete on the site itself (see RESEARCH §11.2).
#: ``note``        free text; parser provenance such as the sentence a value came from.
ANNOUNCEMENT_COLUMNS: tuple[str, ...] = (
    "source_id",
    "announced_on",
    "measure",
    "value",
    "effective_from",
    "effective_to",
    "action",
    "revises",
    "note",
)

ACTIONS: tuple[str, ...] = ("set", "cancel")

#: What :func:`outcomes` says about each row, with the realised schedule as judge.
OUTCOMES: tuple[str, ...] = (
    "realised",  # every day it set was still in force once every later document was read
    "partially_realised",  # some of its days survived, some were overwritten
    "superseded",  # a later document replaced it on every day before any took effect
    "not_yet_effective",  # its effective range starts after the reference date
)

# --------------------------------------------------------------------------------------
# The two closed vocabularies (D-035). Frozen with the ground-truth files, which use them.
# --------------------------------------------------------------------------------------

#: ACP advisories. A draft is feet TFW; slots are daily booking slots on booking (transit)
#: dates; a lane outage is the number of lanes out at that lock (0 when none announced).
ACP_MEASURES: dict[str, str] = {
    "draft_neopanamax_ft": "maximum authorised draft, Neopanamax locks, feet TFW",
    "draft_panamax_ft": "maximum authorised draft, Panamax locks, feet TFW",
    "booking_slots_total": "daily booking slots, both lock sets",
    "booking_slots_neopanamax": "daily booking slots, Neopanamax locks",
    "booking_slots_panamax": "daily booking slots, Panamax locks (supers + regulars)",
    "transit_capacity_daily": "stated average daily transit capacity, where given instead of slots",
    "lane_outage_gatun": "lanes out of service, Gatun Locks",
    "lane_outage_pedro_miguel": "lanes out of service, Pedro Miguel Locks",
    "lane_outage_miraflores": "lanes out of service, Miraflores Locks",
    "lane_outage_agua_clara": "lanes out of service, Agua Clara Locks",
    "lane_outage_cocoli": "lanes out of service, Cocoli Locks",
}

#: SCA vessel segments, following the transit dues schedule's rate groups. A laden/ballast
#: suffix is used only where a document sets the two differently.
SCA_SEGMENTS: tuple[str, ...] = (
    "container",
    "container_130k",  # containerships of Suez Canal Net Tonnage 130,000 or above
    "crude_tanker",
    "crude_tanker_laden",
    "crude_tanker_ballast",
    "product_tanker",
    "product_tanker_laden",
    "lng",
    "lpg",
    "chemical",
    "dry_bulk",
    "vehicle_carrier",
    "general_cargo",
    "roro",
    "cruise",
    "sfu",  # special floating units, rate (12)
    "other",  # "other vessels", rate (13)
)

#: SCA measure kinds. The first three are one value per segment; the route kinds are one
#: value per segment **per circular lineage**, because several route rebates for one
#: segment are in force at once and latest-wins must not let one overwrite another.
SCA_KINDS: dict[str, str] = {
    "dues_change_pct": "change to the normal transit dues schedule, percent",
    "surcharge_pct": "temporary surcharge on normal (or total) transit dues, percent",
    "rebate_pct": "unconditional rebate granted upon transit, percent",
    "route_rebate_max_pct": "largest route rebate a circular lineage grants, percent",
    "route_exemption_pct": "percentage points of a dues increase a route is exempted from",
}

_SEGMENT_ALT = "|".join(sorted(SCA_SEGMENTS, key=len, reverse=True))
#: ``<kind>.<segment>`` or, for route kinds, ``<kind>.<segment>.c<N>_<YYYY>`` where the
#: lineage names the **base** circular (``c2_2016``), not the periodical renewing it.
SCA_MEASURE_PATTERN: re.Pattern[str] = re.compile(
    rf"(?:(?:dues_change_pct|surcharge_pct|rebate_pct)\.(?:{_SEGMENT_ALT}))"
    rf"|(?:(?:route_rebate_max_pct|route_exemption_pct)\.(?:{_SEGMENT_ALT})\.c\d+_\d{{4}})"
)

MEASURE_PATTERN = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)*$")

_DATE_COLUMNS = ("announced_on", "effective_from", "effective_to")
_TEXT_COLUMNS = ("source_id", "measure", "action", "revises", "note")


def validate_announcements(
    frame: pd.DataFrame,
    *,
    measures: Sequence[str] | re.Pattern[str] | None = None,
    name: str = "announcements",
) -> pd.DataFrame:
    """Return ``frame`` in canonical form, or raise :class:`AnnouncementError`.

    ``measures`` is the source's closed vocabulary — a list of names, or a compiled
    pattern for sources whose measure names carry a lineage (``route_rebate_pct.container.
    c2_2016``). Canonical: exactly :data:`ANNOUNCEMENT_COLUMNS`, dates normalised to
    midnight, text as ``string``, sorted by ``announced_on`` with the input order kept
    within a day (that order is the tie-break :func:`resolve` uses).
    """
    if not isinstance(frame, pd.DataFrame):
        raise AnnouncementError(f"{name} is a {type(frame).__name__}, not a DataFrame")
    missing = [column for column in ANNOUNCEMENT_COLUMNS if column not in frame.columns]
    if missing:
        raise AnnouncementError(f"{name} is missing {missing}")
    extra = [column for column in frame.columns if column not in ANNOUNCEMENT_COLUMNS]
    if extra:
        raise AnnouncementError(
            f"{name} carries extra columns {extra}. Put provenance in 'note'; an outcome "
            "column belongs to the ground-truth file, never to parser output."
        )
    out = frame.loc[:, list(ANNOUNCEMENT_COLUMNS)].copy()

    for column in _DATE_COLUMNS:
        out[column] = pd.to_datetime(out[column], errors="coerce")
        stamped = out[column].dropna()
        if (stamped != stamped.dt.normalize()).any():
            raise AnnouncementError(f"{name}: '{column}' carries a time of day")
    for column in ("announced_on", "effective_from"):
        if out[column].isna().any():
            raise AnnouncementError(
                f"{name}: {int(out[column].isna().sum())} rows have no '{column}'. An "
                "undated announcement cannot be placed before or after anything."
            )
    backwards = out["effective_to"].notna() & (out["effective_to"] < out["effective_from"])
    if backwards.any():
        first = out.loc[backwards].iloc[0]
        raise AnnouncementError(
            f"{name}: {first['source_id']} {first['measure']} ends "
            f"{first['effective_to'].date()} before it starts {first['effective_from'].date()}"
        )

    for column in _TEXT_COLUMNS:
        out[column] = out[column].astype("string").fillna("")
    for column in ("source_id", "measure", "action"):
        if (out[column] == "").any():
            raise AnnouncementError(f"{name}: some rows have an empty '{column}'")

    bad_action = sorted(set(out["action"]) - set(ACTIONS))
    if bad_action:
        raise AnnouncementError(f"{name}: unknown action(s) {bad_action}; use {ACTIONS}")

    bad_measure = sorted(m for m in set(out["measure"]) if not MEASURE_PATTERN.match(m))
    if bad_measure:
        raise AnnouncementError(f"{name}: malformed measure name(s) {bad_measure[:5]}")
    if measures is not None:
        if isinstance(measures, re.Pattern):
            unknown = sorted(m for m in set(out["measure"]) if not measures.fullmatch(m))
        else:
            unknown = sorted(set(out["measure"]) - set(measures))
        if unknown:
            raise AnnouncementError(
                f"{name}: measure(s) {unknown[:5]} are not in this source's vocabulary. "
                "A new measure is added to the vocabulary by the lead, not invented here."
            )

    out["value"] = pd.to_numeric(out["value"], errors="coerce").astype("float64")
    is_set = out["action"] == "set"
    if out.loc[is_set, "value"].isna().any():
        first = out.loc[is_set & out["value"].isna()].iloc[0]
        raise AnnouncementError(
            f"{name}: {first['source_id']} sets {first['measure']} to no value. A "
            "document that sets nothing is a 'cancel', or it is not a row."
        )
    if not np.isfinite(out.loc[is_set, "value"]).all():
        raise AnnouncementError(f"{name}: a 'set' row holds an infinite value")
    if out.loc[~is_set, "value"].notna().any():
        raise AnnouncementError(f"{name}: a 'cancel' row carries a value; leave it empty")

    key = ["source_id", "measure", "effective_from"]
    duplicated = out.duplicated(subset=key, keep=False)
    if duplicated.any():
        first = out.loc[duplicated].iloc[0]
        raise AnnouncementError(
            f"{name}: {int(duplicated.sum())} rows repeat (source_id, measure, "
            f"effective_from), first {first['source_id']} {first['measure']} "
            f"{first['effective_from'].date()}. One document sets one value per day."
        )

    out = out.sort_values("announced_on", kind="stable").reset_index(drop=True)
    return out


def _paint(
    rows: pd.DataFrame, days: pd.DatetimeIndex
) -> tuple[np.ndarray, np.ndarray]:
    """Latest-announced-wins over ``days`` for one measure.

    Returns the value per day (NaN where nothing is in force) and the index into ``rows``
    of the winning row per day (-1 where none). ``rows`` must already be in resolution
    order: ascending ``announced_on``, input order within a day.
    """
    values = np.full(len(days), np.nan)
    winner = np.full(len(days), -1, dtype=np.int64)
    if not len(days):
        return values, winner
    day_ns = days.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    starts = rows["effective_from"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    ends_raw = rows["effective_to"]
    ends = np.where(
        ends_raw.isna().to_numpy(),
        np.iinfo(np.int64).max,
        ends_raw.to_numpy(dtype="datetime64[ns]").astype(np.int64),
    )
    vals = rows["value"].to_numpy(dtype="float64")
    for position in range(len(rows)):
        lo = np.searchsorted(day_ns, starts[position], side="left")
        hi = np.searchsorted(day_ns, ends[position], side="right")
        if hi <= lo:
            continue
        values[lo:hi] = vals[position]  # NaN for a cancel: nothing in force
        winner[lo:hi] = position
    return values, winner


def resolve(
    announcements: pd.DataFrame,
    *,
    as_of: pd.Timestamp | str | None,
    start: pd.Timestamp | str,
    end: pd.Timestamp | str,
    measures: Sequence[str] | None = None,
) -> pd.DataFrame:
    """The value of each measure on each day from ``start`` to ``end``, as known at ``as_of``.

    Only documents with ``announced_on <= as_of`` are read; ``as_of=None`` reads them all,
    which is the **realised** schedule. Long frame: ``date, measure, value, source_id,
    announced_on``, one row per day per measure, ``value`` NaN (and ``source_id`` empty)
    where nothing was in force — either no document covered the day or the winning
    document was a ``cancel``, whose ``source_id`` is kept so the two can be told apart.
    """
    frame = validate_announcements(announcements)
    if as_of is not None:
        frame = frame.loc[frame["announced_on"] <= pd.Timestamp(as_of)]
    days = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
    wanted = sorted(set(frame["measure"])) if measures is None else list(measures)

    blocks: list[pd.DataFrame] = []
    for measure in wanted:
        rows = frame.loc[frame["measure"] == measure].reset_index(drop=True)
        values, winner = _paint(rows, days)
        has = winner >= 0
        source_id = np.full(len(days), "", dtype=object)
        announced = np.full(len(days), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        if has.any():
            source_id[has] = rows["source_id"].to_numpy(dtype=object)[winner[has]]
            announced[has] = rows["announced_on"].to_numpy(dtype="datetime64[ns]")[winner[has]]
        blocks.append(
            pd.DataFrame(
                {
                    "date": days,
                    "measure": measure,
                    "value": values,
                    "source_id": pd.array(source_id, dtype="string"),
                    "announced_on": announced,
                }
            )
        )
    if not blocks:
        return pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "measure": pd.Series(dtype="string"),
                "value": pd.Series(dtype="float64"),
                "source_id": pd.Series(dtype="string"),
                "announced_on": pd.Series(dtype="datetime64[ns]"),
            }
        )
    out = pd.concat(blocks, ignore_index=True)
    out["measure"] = out["measure"].astype("string")
    return out


def outcomes(
    announcements: pd.DataFrame, *, reference: pd.Timestamp | str
) -> pd.Series:
    """Did what each row announced come true? Judged day by day up to ``reference``.

    A row is ``realised`` if the realised schedule (every document read) holds **its
    value** on every one of its days, ``partially_realised`` if on some, ``superseded`` if
    on none. It is judged on value, not on which document won: A-12-2024 restates A-10's 24
    slots for the same days, and A-10 was not wrong. A ``cancel`` is a claim that nothing
    is in force. An open-ended row is judged on its days up to ``reference``. Aligned to
    the canonical order of :func:`validate_announcements`.
    """
    frame = validate_announcements(announcements)
    reference = pd.Timestamp(reference)
    labels = pd.Series("", index=frame.index, dtype="string")
    for measure in sorted(set(frame["measure"])):
        mask = frame["measure"] == measure
        rows = frame.loc[mask]
        start = rows["effective_from"].min()
        end = max(reference, rows["effective_to"].max()) if rows["effective_to"].notna().any() else reference
        if start > end:
            labels.loc[mask] = "not_yet_effective"
            continue
        days = pd.date_range(start, end, freq="D")
        realised, _ = _paint(rows.reset_index(drop=True), days)
        for index, row in rows.iterrows():
            if row["effective_from"] > reference:
                labels.loc[index] = "not_yet_effective"
                continue
            last = reference if pd.isna(row["effective_to"]) else min(row["effective_to"], reference)
            covered = (days >= row["effective_from"]) & (days <= last)
            if not covered.any():
                labels.loc[index] = "superseded"
                continue
            if row["action"] == "cancel":
                kept = np.isnan(realised[covered])
            else:
                kept = np.isclose(realised[covered], row["value"], rtol=0, atol=1e-9)
            if kept.all():
                labels.loc[index] = "realised"
            elif kept.any():
                labels.loc[index] = "partially_realised"
            else:
                labels.loc[index] = "superseded"
    return labels


def weekly_at_lead(
    announcements: pd.DataFrame,
    *,
    source: str,
    geography: str,
    variables: Mapping[str, str],
    weeks: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    lead_weeks: int,
    defaults: Mapping[str, float] | None = None,
    min_days: int = 7,
) -> pd.DataFrame:
    """:data:`features.FEATURE_COLUMNS` rows for each week, as known ``lead_weeks`` before it.

    ``variables`` maps a measure to its feature variable slug; the feature is
    ``<source>.<geography>.<slug>_lead<N>w``. For week *W* the value is the mean over its
    seven days of :func:`resolve` at ``as_of = W - 7 * lead_weeks`` days. A day with
    nothing in force takes ``defaults[measure]`` if one is given (a lane outage that is
    not announced is zero lanes out) and otherwise does not count; a week with fewer than
    ``min_days`` counted days has no row. ``available_at`` is the latest ``announced_on``
    among the week's winning documents, or ``as_of`` if only defaults filled it.
    """
    if lead_weeks < 1:
        raise AnnouncementError("lead_weeks must be at least 1: lead 0 is a nowcast of policy")
    if not 1 <= min_days <= 7:
        raise AnnouncementError("min_days is a count of days in a week, 1 to 7")
    defaults = dict(defaults or {})
    unknown_defaults = sorted(set(defaults) - set(variables))
    if unknown_defaults:
        raise AnnouncementError(f"defaults for measures not in variables: {unknown_defaults}")
    frame = validate_announcements(announcements)
    week_index = pd.DatetimeIndex(pd.to_datetime(list(weeks))).unique().sort_values()
    off_anchor = week_index[week_index.day_of_week != WEEK_START_SUNDAY]
    if len(off_anchor):
        raise AnnouncementError(
            f"weeks must start on Sunday (D-022); first offender {off_anchor[0].date()}"
        )
    lag = pd.Timedelta(days=7 * lead_weeks)

    records: list[dict[str, object]] = []
    for measure, slug in variables.items():
        feature = features.feature_name(source, geography, f"{slug}_lead{lead_weeks}w")
        rows = frame.loc[frame["measure"] == measure]
        for week in week_index:
            as_of = week - lag
            known = rows.loc[rows["announced_on"] <= as_of].reset_index(drop=True)
            days = pd.date_range(week, periods=7, freq="D")
            values, winner = _paint(known, days)
            in_force = winner >= 0
            filled = values.copy()
            if measure in defaults:
                filled[np.isnan(filled)] = defaults[measure]
            counted = ~np.isnan(filled)
            if counted.sum() < min_days:
                continue
            winners = winner[in_force & ~np.isnan(values)]
            if len(winners):
                stamped = known["announced_on"].to_numpy(dtype="datetime64[ns]")[winners].max()
                available = pd.Timestamp(stamped)
            else:
                available = as_of
            # A cancel that wins a day is itself information about that day.
            cancels = winner[in_force & np.isnan(values)]
            if len(cancels):
                stamped = known["announced_on"].to_numpy(dtype="datetime64[ns]")[cancels].max()
                available = max(available, pd.Timestamp(stamped)) if len(winners) else pd.Timestamp(stamped)
            records.append(
                {
                    "week_start": week,
                    "feature": feature,
                    "value": float(filled[counted].mean()),
                    "available_at": available,
                }
            )
    out = pd.DataFrame(records, columns=list(features.FEATURE_COLUMNS))
    return features.validate_features(out, source=source)


# --------------------------------------------------------------------------------------
# Ground truth and parser scoring
# --------------------------------------------------------------------------------------

GROUND_TRUTH_FILES: dict[str, str] = {
    "acp_advisories": "acp_ground_truth.csv",
    "sca_circulars": "sca_ground_truth.csv",
    # Held out from the parser authors. Never put these in a builder's brief: a held-out
    # set shown to the person writing the rules becomes an in-sample set (S04 handoff).
    "acp_advisories_holdout": "acp_holdout.csv",
    "sca_circulars_holdout": "sca_holdout.csv",
}

#: Fields scored per matched row. The key is (source_id, measure, effective_from).
SCORED_FIELDS: tuple[str, ...] = ("announced_on", "value", "effective_to", "action")


def load_ground_truth(source: str) -> pd.DataFrame:
    """The hand-coded sample for one parser, as package data.

    Columns: :data:`ANNOUNCEMENT_COLUMNS` plus ``outcome``. A row whose ``measure`` is
    ``none`` says "this document sets no measure": a parser emitting anything for it is a
    false positive. Every ``source_id`` in the file is coded **completely**.
    """
    from importlib.resources import files

    name = GROUND_TRUTH_FILES[source]
    with files("chokepoint.data").joinpath(name).open("r", encoding="utf-8") as handle:
        frame = pd.read_csv(handle, dtype=str, keep_default_na=False)
    for column in _DATE_COLUMNS:
        frame[column] = pd.to_datetime(frame[column].replace("", None), errors="coerce")
    frame["value"] = pd.to_numeric(frame["value"].replace("", None), errors="coerce")
    return frame


def _key(frame: pd.DataFrame) -> pd.Series:
    start = pd.to_datetime(frame["effective_from"]).dt.strftime("%Y-%m-%d")
    return frame["source_id"].astype(str) + "|" + frame["measure"].astype(str) + "|" + start


def score_against_ground_truth(parsed: pd.DataFrame, truth: pd.DataFrame) -> dict[str, object]:
    """Field-level precision and recall of ``parsed`` on the documents ``truth`` codes.

    Rows are matched on ``(source_id, measure, effective_from)``. **Row** precision is
    matched / parsed rows for the coded documents; row recall is matched / truth rows.
    A **field** is correct when it equals the truth exactly (dates) or to 1e-6 (values);
    field precision and recall divide the correct count by parsed and truth rows
    respectively, so a missed row costs every field. Returned with the mismatches listed,
    because a score without the rows behind it cannot be argued with.
    """
    parsed = validate_announcements(parsed)
    coded = set(truth["source_id"])
    expected = truth.loc[truth["measure"] != "none"].copy()
    got = parsed.loc[parsed["source_id"].isin(coded)].copy()
    expected["key"] = _key(expected).to_numpy()
    got["key"] = _key(got).to_numpy()
    merged = expected.merge(got, on="key", suffixes=("_true", "_parsed"))

    report: dict[str, object] = {
        "documents": len(coded),
        "truth_rows": len(expected),
        "parsed_rows": len(got),
        "matched_rows": len(merged),
        "row_precision": len(merged) / len(got) if len(got) else float("nan"),
        "row_recall": len(merged) / len(expected) if len(expected) else float("nan"),
        "missed": sorted(set(expected["key"]) - set(got["key"])),
        "spurious": sorted(set(got["key"]) - set(expected["key"])),
        "fields": {},
        "field_errors": [],
    }
    for field_name in SCORED_FIELDS:
        left, right = merged[f"{field_name}_true"], merged[f"{field_name}_parsed"]
        if field_name == "value":
            same = (left.isna() & right.isna()) | (
                (left - right).abs().fillna(float("inf")) <= 1e-6
            )
        else:
            same = (left.isna() & right.isna()) | (left.astype(str) == right.astype(str))
        same = same.fillna(False).astype(bool)
        correct = int(same.sum())
        report["fields"][field_name] = {
            "precision": correct / len(got) if len(got) else float("nan"),
            "recall": correct / len(expected) if len(expected) else float("nan"),
        }
        for _, row in merged.loc[~same].iterrows():
            report["field_errors"].append(
                {"key": row["key"], "field": field_name,
                 "truth": str(row[f"{field_name}_true"]), "parsed": str(row[f"{field_name}_parsed"])}
            )
    return report
