"""Whose skin tone? Change the stratification label, watch the fairness verdict move.

    conda run --no-capture-output -n ceo_stim streamlit run app/streamlit_app.py --server.port 8501

Reads only the saved audit in data/ (run the S04 CLI first). Nothing is recomputed here except
the agreement matrix, with the same functions S02 used.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from skin_tone_labels.fairness import THIN_STRATUM, TONE_LABELS, fairness_path
from skin_tone_labels.harmonize import harmonize
from skin_tone_labels.targets import load_split
from skin_tone_labels.verdict import load_contrasts, load_sensitivity, replication_table
from skin_tone_labels.view import (
    BACKBONE_NAMES,
    LABEL_NAMES,
    METRIC_NAMES,
    agreement_matrix,
    distribution,
    gaps,
    strata,
)

# Reference palette (dataviz skill): categorical slot 1 for the selected label, a recessive
# neutral for the rest. One series, so no legend; identity is carried by the axis labels.
SELECTED = "#257de0"
OTHERS = "#9c9c9c"
ZERO_LINE = "rgba(128,128,128,0.6)"

st.set_page_config(page_title="Whose skin tone?", layout="wide")


@st.cache_data
def load_fairness(backbone: str) -> pd.DataFrame:
    return pd.read_parquet(fairness_path(backbone))


@st.cache_data
def load_tidy_and_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    return harmonize(), load_split()


@st.cache_data
def load_verdict() -> pd.DataFrame:
    return replication_table(load_contrasts(), load_sensitivity())


@st.cache_data
def load_agreement() -> pd.DataFrame:
    tidy, _ = load_tidy_and_split()
    return agreement_matrix(tidy)


def interval_chart(frame: pd.DataFrame, x: str, selected: str | None, title: str,
                   zero: bool, hover_n: str) -> go.Figure:
    colours = [SELECTED if selected is None or v == selected else OTHERS for v in frame[x]]
    figure = go.Figure(
        go.Scatter(
            x=frame[x],
            y=frame["value"],
            mode="markers",
            marker={"size": 11, "color": colours, "line": {"width": 2, "color": "white"}},
            error_y={
                "type": "data",
                "symmetric": False,
                "array": frame["high"] - frame["value"],
                "arrayminus": frame["value"] - frame["low"],
                "thickness": 2,
                "width": 6,
                "color": OTHERS,
            },
            customdata=frame[["low", "high", hover_n]].to_numpy(),
            hovertemplate="%{x}<br>%{y:+.3f} [%{customdata[0]:+.3f}, %{customdata[1]:+.3f}]"
            "<br>n = %{customdata[2]}<extra></extra>",
        )
    )
    if zero:
        figure.add_hline(y=0, line_width=1, line_dash="dot", line_color=ZERO_LINE)
    figure.update_layout(
        title=title, height=360, margin={"l": 10, "r": 10, "t": 50, "b": 10}, showlegend=False
    )
    figure.update_xaxes(showgrid=False)
    figure.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    return figure


# --- controls: the one dropdown that matters, plus the analysis settings ------------------

st.title("Whose skin tone?")
st.markdown(
    "SCIN carries four measurements of skin tone for the **same** photographs. Pick one to "
    "stratify by. The model, its predictions and the cases stay fixed. Only the label changes."
)

label = st.selectbox(
    "Stratify the fairness audit by", TONE_LABELS, format_func=lambda k: LABEL_NAMES[k]
)

with st.sidebar:
    st.header("Analysis settings")
    backbone = st.selectbox("Model backbone", list(BACKBONE_NAMES), format_func=BACKBONE_NAMES.get)
    metric = st.radio("Metric", list(METRIC_NAMES), format_func=METRIC_NAMES.get)
    sample = st.radio(
        "Cases",
        ["all", "complete"],
        format_func={"all": "All 3,061 labelled cases",
                     "complete": "1,412 cases carrying all four labels"}.get,
        help="With 'all', each label covers the cases it has. With 'complete', every label "
        "describes identical people, so a difference cannot come from who was measured.",
    )
    space = st.radio(
        "Condition classes",
        ["all", "shared"],
        format_func={"all": "All classes", "shared": "Only classes present in both ends"}.get,
        help="Thin dark strata hold only a few of the eleven conditions. 'Shared' compares "
        "both ends on the same conditions (D-026).",
    )
    st.caption("Gap = lightest stratum minus darkest. Positive means the model does better "
               "on lighter skin. Every number has a 95% bootstrap interval.")

try:
    fairness = load_fairness(backbone)
except FileNotFoundError:
    st.error(f"No audit for {backbone}. Run `python -m skin_tone_labels.fairness --backbone "
             f"{backbone} --sample all` and `--sample complete` first.")
    st.stop()

# --- the verdict under the chosen label ------------------------------------------------------

gap_table = gaps(fairness, metric, sample, space)
chosen = gap_table.set_index("label").loc[label]
left, right = st.columns([1, 2])
with left:
    st.markdown(f"**{METRIC_NAMES[metric]} gap** under *{LABEL_NAMES[label]}*")
    st.metric("Lightest minus darkest", f"{chosen['gap']:+.3f}", label_visibility="collapsed")
    st.markdown(f"95% interval **[{chosen['low']:+.3f}, {chosen['high']:+.3f}]**")
    st.markdown(f"An auditor using only this label would report: **{chosen['verdict']}**.")
    if chosen["n_dark"] < THIN_STRATUM:
        st.warning(f"The darkest stratum here holds only {chosen['n_dark']} cases.")
with right:
    per_stratum = strata(fairness, label, metric, sample)
    st.plotly_chart(
        interval_chart(per_stratum, "stratum", None,
                       f"{METRIC_NAMES[metric]} by {LABEL_NAMES[label]} stratum (all classes)",
                       zero=False, hover_n="n"),
        use_container_width=True,
    )

st.subheader("Same model, four labels")
strip = gap_table.rename(columns={"gap": "value"})
strip["name"] = strip["name"] + "<br><sub>darkest n = " + strip["n_dark"].astype(str) + "</sub>"
st.plotly_chart(
    interval_chart(strip, "name", strip.loc[strip["label"] == label, "name"].iloc[0],
                   f"{METRIC_NAMES[metric]} gap under each label", zero=True, hover_n="n_dark"),
    use_container_width=True,
)
with st.expander("Table view"):
    st.dataframe(
        gap_table[["name", "gap", "low", "high", "n_dark", "verdict"]].rename(
            columns={"name": "label", "n_dark": "darkest n"}
        ),
        hide_index=True,
        use_container_width=True,
    )

# --- the inferential answer and the context ---------------------------------------------------

tab_verdict, tab_labels, tab_agreement, tab_caveats = st.tabs(
    ["Does the verdict move?", "The four labels", "How well they agree", "Caveats"]
)

with tab_verdict:
    st.markdown(
        "Side-by-side intervals can't show that two gaps differ. This tab tests "
        "`gap(a) − gap(b)` with the two labels paired on the same 1,412 cases (D-022). A pair "
        "counts as **moving the verdict** only under the rule fixed in advance (D-029): clear "
        "of zero with all classes and with shared classes, surviving Holm correction in both, "
        "on both CLIP and DINOv2, with the same sign on ResNet-50 and without duplicate-image "
        "cases."
    )
    try:
        verdict = load_verdict()
        shown = verdict.assign(
            pair=verdict["label_a"].map(LABEL_NAMES) + " vs " + verdict["label_b"].map(LABEL_NAMES),
            metric=verdict["metric"].map(METRIC_NAMES),
        )
        columns = ["pair", "metric", "status", "passes_on", "n_dark_a", "n_dark_b"]
        for b in BACKBONE_NAMES:
            shown[b] = shown.apply(
                lambda r, b=b: f"{r[b]:+.3f} [{r[f'{b}_low']:+.3f}, {r[f'{b}_high']:+.3f}]", axis=1
            )
            columns.append(b)
        st.dataframe(
            shown[columns].rename(
                columns={"passes_on": "passes on", "n_dark_a": "darkest n (a)",
                         "n_dark_b": "darkest n (b)", **BACKBONE_NAMES}
            ),
            hide_index=True,
            use_container_width=True,
        )
    except FileNotFoundError as error:
        st.info(f"Verdict not computed yet: {error}")

with tab_labels:
    tidy, split = load_tidy_and_split()
    dist = distribution(split, tidy)
    st.markdown("Cases per pre-registered bin (D-003), then why a label is absent (D-013).")
    st.dataframe(
        dist.pivot(index="group", columns="label", values="n")
        .reindex([g for g in dist["group"].unique()]),
        use_container_width=True,
    )

with tab_agreement:
    st.markdown(
        "Kappa only where two labels share a scale. Fitzpatrick and Monk have no mapping "
        "between them, so those pairs get Spearman rank correlation (D-014)."
    )
    st.dataframe(load_agreement(), hide_index=True, use_container_width=True)

with tab_caveats:
    st.markdown(
        f"""
- **This is a study of labels, not a medical tool** (D-005). The classifier exists only so
  there is something to audit. It is deliberately ordinary (D-001).
- **The darkest strata are thin.** Under Monk-India the darkest bin holds 27 cases, or 9 on the
  common sample. Strata under {THIN_STRATUM} cases are flagged. Contrasts that rest on the
  9-case stratum are shown but never quoted (D-023).
- **ResNet-50 barely works** (macro AUC ≈ 0.59). It is a noise-floor control, never a finding
  of its own (D-021).
- 13 cases share identical images with another case. The headline is also checked without
  them (D-025).
- Data: SCIN (Google LLC, Stanford Medicine) under the SCIN Data Use License, modified here by
  harmonising and binning the labels.
"""
    )
