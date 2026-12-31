"""Turn the two SCIN CSVs into one tidy frame keyed by ``case_id``.

Four measurements of skin tone on the same photographs, put on comparable footing:

=================  ===========================================  ==============================
Column             Source                                       Scale
=================  ===========================================  ==============================
``fst_self``       the person in the photo, sun-response items   Fitzpatrick 1-6
``fst_derm_modal`` up to 3 US board-certified dermatologists     Fitzpatrick 1-6
``monk_us``        trained annotator, US                         Monk 1-10
``monk_india``     trained annotator, India                      Monk 1-10
=================  ===========================================  ==============================

Fitzpatrick and Monk are different scales measuring different things and are never mapped
onto each other here (see ``docs/PLAN.md`` S02). Values are integers so that ordinal
statistics work; the bins are pre-registered in D-003 and must not be re-cut after seeing
results.

Missingness is three-valued and is never silently merged (D-013). Each label carries a
``*_status`` column:

``ok``
    a usable value is present.
``missing``
    the cell is empty.
``declined``
    self-report only: ``NONE_IDENTIFIED``, i.e. the person was asked and did not pick a type.
``ungradable``
    Monk only: the annotator marked the images ungradable for skin tone.
"""

from __future__ import annotations

import math

import pandas as pd

from .load import load_scin

#: Pre-registered bins, D-003. Mapping is value -> bin label.
FST_BINS: dict[int, str] = {1: "I-II", 2: "I-II", 3: "III-IV", 4: "III-IV", 5: "V-VI", 6: "V-VI"}
MONK_BINS: dict[int, str] = {
    1: "1-3", 2: "1-3", 3: "1-3",
    4: "4-6", 5: "4-6", 6: "4-6",
    7: "7-10", 8: "7-10", 9: "7-10", 10: "7-10",
}

FST_BIN_ORDER: list[str] = ["I-II", "III-IV", "V-VI"]
MONK_BIN_ORDER: list[str] = ["1-3", "4-6", "7-10"]

#: The four labels, in the order tables should present them.
TONE_LABELS: list[str] = ["fst_self", "fst_derm_modal", "monk_us", "monk_india"]

#: Which scale each label is on, so callers never compare across scales by accident.
LABEL_SCALE: dict[str, str] = {
    "fst_self": "fitzpatrick",
    "fst_derm_1": "fitzpatrick",
    "fst_derm_2": "fitzpatrick",
    "fst_derm_3": "fitzpatrick",
    "fst_derm_modal": "fitzpatrick",
    "monk_us": "monk",
    "monk_india": "monk",
}

_STATUS_VALUES = ("ok", "missing", "declined", "ungradable")


def _parse_fst(series: pd.Series) -> pd.Series:
    """``'FST3'`` -> ``3``; ``''`` and ``'NONE_IDENTIFIED'`` -> NA."""
    text = series.astype("string").str.strip()
    numeric = text.str.removeprefix("FST")
    numeric = numeric.where(numeric.str.fullmatch(r"[1-6]"), other=pd.NA)
    return numeric.astype("Int64")


def _parse_monk(series: pd.Series) -> pd.Series:
    """``'7'`` -> ``7``; ``''`` -> NA. Tone 10 is real and must survive (RESEARCH 8.3)."""
    text = series.astype("string").str.strip()
    text = text.where(text.str.fullmatch(r"([1-9]|10)"), other=pd.NA)
    return text.astype("Int64")


def _parse_gradable(series: pd.Series) -> pd.Series:
    """SCIN writes gradability as ``True``/``False`` or ``YES``/``NO``, plus empty."""
    text = series.astype("string").str.strip().str.upper()
    return text.map({"TRUE": True, "YES": True, "FALSE": False, "NO": False}).astype("boolean")


def _status(value: pd.Series, *, declined: pd.Series | None = None,
            gradable: pd.Series | None = None) -> pd.Series:
    """Three-valued missingness per D-013, as an ordered-free categorical."""
    status = pd.Series("missing", index=value.index, dtype="object")
    if declined is not None:
        status[declined.fillna(False)] = "declined"
    if gradable is not None:
        status[gradable.eq(False).fillna(False)] = "ungradable"
    status[value.notna()] = "ok"
    return pd.Categorical(status, categories=list(_STATUS_VALUES))


def derm_modal(frame: pd.DataFrame) -> pd.Series:
    """Collapse dermatologist raters 1-3 to one Fitzpatrick value, per D-012.

    The mode over whichever raters are present. Where there is no unique mode -- two raters
    disagreeing, or three all different -- the median is taken and rounded **toward the
    darker type**. With a single rater this is exactly that rater's value, so no case is
    lost relative to a rater-1-only label.

    Rounding darker is deliberately the direction that shrinks the self-report-vs-
    dermatologist gap this repo reports, so the tie rule cannot be said to manufacture the
    headline.
    """
    raters = frame[["fst_derm_1", "fst_derm_2", "fst_derm_3"]]

    def collapse(row: pd.Series) -> object:
        values = [int(v) for v in row if pd.notna(v)]
        if not values:
            return pd.NA
        counts = pd.Series(values).value_counts()
        top = counts[counts == counts.max()]
        if len(top) == 1:
            return int(top.index[0])
        values.sort()
        middle = len(values) // 2
        if len(values) % 2:
            return values[middle]
        # Even count with no unique mode: the median, rounded toward the darker type
        # (D-012). Two raters at FST2 and FST5 give 3.5 -> 4, not the darker rater's 5;
        # returning values[middle] here was the S05 audit's finding 1 (D-024).
        return math.ceil((values[middle - 1] + values[middle]) / 2)

    return raters.apply(collapse, axis=1).astype("Int64")


def _binned(value: pd.Series, mapping: dict[int, str], order: list[str]) -> pd.Series:
    mapped = value.map(mapping)
    return pd.Categorical(mapped, categories=order, ordered=True)


def harmonize(
    cases: pd.DataFrame | None = None,
    labels: pd.DataFrame | None = None,
    **load_kwargs: object,
) -> pd.DataFrame:
    """One row per case, all four tone labels plus statuses, bins and condition presence.

    Pass ``cases``/``labels`` to harmonize frames you already hold; omit both and the CSVs
    are loaded (and fetched if absent).
    """
    if cases is None or labels is None:
        loaded_cases, loaded_labels = load_scin(**load_kwargs)  # type: ignore[arg-type]
        cases = loaded_cases if cases is None else cases
        labels = loaded_labels if labels is None else labels

    merged = cases[["case_id", "fitzpatrick_skin_type"]].merge(
        labels, on="case_id", how="outer", validate="one_to_one", indicator=True
    )
    unmatched = merged.loc[merged["_merge"] != "both", "case_id"]
    if len(unmatched):
        raise ValueError(
            f"{len(unmatched)} case_id(s) present in only one CSV, e.g. "
            f"{list(unmatched.head(3))}. The release changed; do not drop them silently."
        )
    merged = merged.drop(columns="_merge")

    out = pd.DataFrame({"case_id": merged["case_id"].astype("string")})

    # --- self-reported Fitzpatrick -------------------------------------------------
    raw_self = merged["fitzpatrick_skin_type"].astype("string").str.strip()
    out["fst_self"] = _parse_fst(raw_self)
    out["fst_self_status"] = _status(
        out["fst_self"], declined=raw_self.eq("NONE_IDENTIFIED")
    )

    # --- dermatologist Fitzpatrick ---------------------------------------------------
    for i in (1, 2, 3):
        out[f"fst_derm_{i}"] = _parse_fst(merged[f"dermatologist_fitzpatrick_skin_type_label_{i}"])
        gradable = _parse_gradable(
            merged[f"dermatologist_gradable_for_fitzpatrick_skin_type_{i}"]
        )
        out[f"fst_derm_{i}_gradable"] = gradable
        out[f"fst_derm_{i}_status"] = _status(out[f"fst_derm_{i}"], gradable=gradable)
    out["fst_derm_n_raters"] = out[["fst_derm_1", "fst_derm_2", "fst_derm_3"]].notna().sum(axis=1)
    out["fst_derm_modal"] = derm_modal(out)
    # Ungradable if any rater flagged the images ungradable and no rater gave a value.
    # Without this every NA here was reported as "missing", the merge D-013 forbids: all 663
    # NA cases carry at least one ungradable flag (S05 audit finding 2, D-024).
    any_ungradable = (
        out[["fst_derm_1_gradable", "fst_derm_2_gradable", "fst_derm_3_gradable"]]
        .eq(False)
        .any(axis=1)
    )
    out["fst_derm_modal_status"] = _status(
        out["fst_derm_modal"], gradable=(~any_ungradable).astype("boolean")
    )

    # --- Monk, two rater pools --------------------------------------------------------
    for pool in ("us", "india"):
        value = _parse_monk(merged[f"monk_skin_tone_label_{pool}"])
        gradable = _parse_gradable(merged[f"gradable_for_monk_skin_tone_{pool}"])
        out[f"monk_{pool}"] = value
        out[f"monk_{pool}_gradable"] = gradable
        out[f"monk_{pool}_status"] = _status(value, gradable=gradable)

    # --- pre-registered bins, D-003 ---------------------------------------------------
    for label in ("fst_self", "fst_derm_1", "fst_derm_modal"):
        out[f"{label}_bin"] = _binned(out[label], FST_BINS, FST_BIN_ORDER)
    for pool in ("us", "india"):
        out[f"monk_{pool}_bin"] = _binned(out[f"monk_{pool}"], MONK_BINS, MONK_BIN_ORDER)

    # --- the audit target -------------------------------------------------------------
    # An unlabelled case carries the literal dict "{}", not an empty cell. Testing for ""
    # alone marks all 5,033 cases as labelled instead of 3,061.
    weighted = merged["weighted_skin_condition_label"].astype("string").str.strip()
    out["has_condition_label"] = (~weighted.isin(["", "{}"])).fillna(False)
    out["weighted_skin_condition_label"] = weighted.where(out["has_condition_label"], pd.NA)
    # dermatologist_gradable_for_skin_condition_* is a three-valued enum
    # (DEFAULT_YES_... / NO_IMAGE_QUALITY_INSUFFICIENT / YES_..._NO_DISCERNIBLE_PATHOLOGY),
    # not the YES/NO used for Fitzpatrick gradability. A rater contributed iff the cell is
    # non-empty, whatever verdict it records.
    condition_grades = merged[
        [f"dermatologist_gradable_for_skin_condition_{i}" for i in (1, 2, 3)]
    ].apply(lambda col: col.astype("string").str.strip().ne(""))
    out["n_condition_raters"] = condition_grades.sum(axis=1).astype("int64")

    return out.set_index("case_id", drop=False)


def summarise_label(tidy: pd.DataFrame, label: str) -> pd.Series:
    """Counts for one tone label: every scale point, then each missingness reason.

    Scale points with zero cases are kept (Monk 10 has 0 for India) so that tables line up
    across labels and an empty cell never looks like a dropped row.
    """
    if label not in LABEL_SCALE:
        raise KeyError(f"{label!r} is not a tone label; expected one of {sorted(LABEL_SCALE)}")
    points = range(1, 7) if LABEL_SCALE[label] == "fitzpatrick" else range(1, 11)
    counts = tidy[label].value_counts().reindex(points, fill_value=0).astype(int)
    counts.index = [str(i) for i in points]

    status_col = f"{label}_status"
    if status_col in tidy:
        statuses = tidy[status_col].value_counts()
        for reason in ("missing", "declined", "ungradable"):
            n = int(statuses.get(reason, 0))
            if n:
                counts[reason] = n
    total = len(tidy)
    counts["total"] = total
    if counts.drop("total").sum() != total:
        raise AssertionError(f"{label}: counts sum to {counts.drop('total').sum()}, not {total}")
    return counts
