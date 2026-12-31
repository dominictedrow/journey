"""Regime labels, so a model cannot look skilful by having learned one step change.

Scoring per regime is not a nicety, it is the check that separates skill from memory
(``CLAUDE.md``). The Red Sea diversion moved Bab el-Mandeb from 77 transits a day to 39 in
seven weeks and Cape of Good Hope from 49 to 86. A model that learned where that step is
will beat a trailing mean comfortably on a pooled score while having learned nothing that
transfers to a week it has not seen, and a single overall WAPE cannot tell the two apart.
Reporting the same metric inside and outside the event windows can.

What a regime is here
---------------------
A **named window on one chokepoint's calendar**, taken from ``docs/RESEARCH.md`` §5 and §2,
where the level of the series is known to have moved for a reason that is not ordinary
variation. Weeks in no window are labelled ``baseline``. Nothing is excluded by labelling:
:data:`REGIME_WINDOWS` drives a reporting split, and the one actual exclusion in the project
is Hormuz after 2026-03-01 (D-007), which lives in ``results.headline_rows`` because it is
about the truth being corrupted rather than about the level having moved.

Why the dates are PortWatch's rather than the news
--------------------------------------------------
Where RESEARCH §5 records both a news date and a PortWatch event date they differ, sometimes
by a month: the Galaxy Leader was seized on 2023-11-19 and PortWatch's Red Sea event opens
on 2023-12-16. The windows here follow **the date the series moved**, because the question
a regime split answers is "did the model's error change when the level changed", and the
level changed when the ships rerouted, not when the wire reported it. The news dates are
kept in the notes so the gap is visible rather than quietly resolved.

The Panama labels come from §2's own suggestion — onset 2023-03-01, acute 2023-11-03 to
2024-08-05, normal from 2024-09-01 — and the 2026 draft episode is labelled separately
because it is a second, milder restriction cycle rather than a continuation of the first.

This module holds dates and nothing else. It fits no models, reads no data, and is imported
by the scoring path only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

__all__ = [
    "BASELINE",
    "REGIME_WINDOWS",
    "RegimeWindow",
    "label_weeks",
    "regime_frame",
]

#: The label for a week inside no named window. Not "normal": the baseline period contains
#: plenty of ordinary disruption, it is simply none of the ones named here.
BASELINE = "baseline"


@dataclass(frozen=True)
class RegimeWindow:
    """One named window on one chokepoint. ``end`` is inclusive; ``None`` means open-ended."""

    chokepoint: str
    regime: str
    start: str
    end: str | None
    note: str

    @property
    def start_week(self) -> pd.Timestamp:
        return pd.Timestamp(self.start)

    @property
    def end_week(self) -> pd.Timestamp | None:
        return None if self.end is None else pd.Timestamp(self.end)

    def contains(self, week: pd.Timestamp) -> bool:
        if week < self.start_week:
            return False
        return self.end_week is None or week <= self.end_week


#: The windows, from ``docs/RESEARCH.md`` §5 and §2. Order matters only where two windows on
#: the same chokepoint overlap: the **later-starting** window wins, so the 2026 Red Sea
#: escalation is distinguishable from the open-ended diversion it sits inside.
REGIME_WINDOWS: tuple[RegimeWindow, ...] = (
    # ---------------------------------------------------------------- Panama (chokepoint2)
    RegimeWindow(
        chokepoint="chokepoint2",
        regime="panama_drought_onset",
        start="2023-03-01",
        end="2023-11-02",
        note=(
            "Neopanamax draft stepped down 49.5 / 49.0 / 48.5 ft from 2023-03-01, reaching "
            "47.0 ft on 2023-05-03 and ~44 ft by late October. The level is falling but the "
            "series has not yet broken: §2 suggests onset from 2023-03-01."
        ),
    ),
    RegimeWindow(
        chokepoint="chokepoint2",
        regime="panama_drought_acute",
        start="2023-11-03",
        end="2024-08-05",
        note=(
            "PortWatch's own Panama event window. Booking slots cut to 25 then 24 on "
            "2023-11-03 and 11-07; transits troughed at 19.5/day in Jan 2024 against ~33 in "
            "2022, a 41% fall. The 2023-10-30 announcement of 22/20/18 slots was later eased "
            "and must not be labelled as realised (D-014)."
        ),
    ),
    RegimeWindow(
        chokepoint="chokepoint2",
        regime="panama_draft_2026",
        start="2026-07-03",
        end=None,
        note=(
            "The second, milder restriction cycle: advisory A-18 set 49.5 ft from 2026-07-03, "
            "stepping to 49.0, 48.5 and 48.0 ft, partially reversed by A-36 and A-42, then "
            "49.0 ft again from 2026-12-27. Panama ran ~34-35 transits/day in April 2026 and "
            "27-28 in October to December. Labelled separately from the 2023-24 drought "
            "because it is a distinct episode, not a continuation."
        ),
    ),
    # ----------------------------------------- Red Sea: Bab el-Mandeb, Suez, Cape of Good Hope
    RegimeWindow(
        chokepoint="chokepoint4",
        regime="red_sea_diversion",
        start="2023-12-16",
        end=None,
        note=(
            "PortWatch event date. The Galaxy Leader was seized on 2023-11-19, a month "
            "earlier, but the series moved when the ships rerouted: Bab el-Mandeb 77 "
            "transits/day in Nov 2023 to 39 in Jan 2024 and ~31-33 through 2025."
        ),
    ),
    RegimeWindow(
        chokepoint="chokepoint4",
        regime="red_sea_blockade_2026",
        start="2026-07-20",
        end=None,
        note=(
            "Houthi blockade on Saudi shipping, 2026-07-20 (MARAD 2026-013). Bab el-Mandeb "
            "fell from 34 transits/day in July to 26-28 from August to December 2026. A "
            "second step down inside the diversion regime, so it is its own window."
        ),
    ),
    RegimeWindow(
        chokepoint="chokepoint1",
        regime="red_sea_diversion",
        start="2023-12-16",
        end=None,
        note="Suez fell from 77 transits/day to 48, settling near 37. Same event as Bab el-Mandeb.",
    ),
    RegimeWindow(
        chokepoint="chokepoint7",
        regime="red_sea_diversion",
        start="2023-12-16",
        end=None,
        note=(
            "The reroute's other side: Cape of Good Hope rose from 49 transits/day to 86 by "
            "Feb 2024. A regime split that only labelled the falls would let a model look "
            "skilful on the one series where the step was upward."
        ),
    ),
    RegimeWindow(
        chokepoint="chokepoint7",
        regime="cape_decline_2026",
        start="2026-11-01",
        end=None,
        note=(
            "Cape of Good Hope fell to 70-74 transits/day in November and December 2026. "
            "**RESEARCH §5 records that the cause was not investigated**, so this window is "
            "a labelled anomaly rather than an explained event, and any claim about it must "
            "say so."
        ),
    ),
    # --------------------------------------------------------------- Hormuz (chokepoint6)
    RegimeWindow(
        chokepoint="chokepoint6",
        regime="hormuz_war",
        start="2026-03-01",
        end=None,
        note=(
            "PortWatch event from 2026-03-01: 89 transits on 26 Feb, 20 on 1 Mar, 0 on 4 Mar, "
            "monthly 3-13 since. These weeks are **also out of headline scoring** (D-007) "
            "because GPS jamming corrupts the AIS truth here and the residual error is "
            "unquantified — Windward reported 61% of logged Hormuz transits in Aug 2026 were "
            "false. The label and the exclusion are separate mechanisms: this one says the "
            "level moved, `results.HORMUZ_HEADLINE_CUTOFF` says the measurement cannot be "
            "trusted."
        ),
    ),
)


def label_weeks(
    chokepoint: str, weeks: Sequence[pd.Timestamp] | pd.DatetimeIndex
) -> pd.Series:
    """Label each week of one chokepoint, returning a Series indexed by week.

    Where windows overlap the later-starting one wins, so a week inside both the Red Sea
    diversion and the 2026 blockade is labelled with the blockade — the finer event is the
    informative one, and the coarser is recoverable from the window table.
    """
    index = pd.DatetimeIndex(pd.to_datetime(pd.Index(weeks)))
    windows = sorted(
        (window for window in REGIME_WINDOWS if window.chokepoint == chokepoint),
        key=lambda window: window.start_week,
    )
    labels = [BASELINE] * len(index)
    for window in windows:
        for position, week in enumerate(index):
            if window.contains(week):
                labels[position] = window.regime
    return pd.Series(labels, index=index, name="regime", dtype="string")


def regime_frame(weekly: pd.DataFrame, *, week_column: str = "week_start") -> pd.DataFrame:
    """A ``(chokepoint, week_start, regime)`` frame, shaped for ``results.score_forecasts``.

    Takes the weekly panel so the labels cover exactly the weeks that exist, rather than a
    generated calendar that might not line up with the one the backtest walked.
    """
    for column in ("portid", week_column):
        if column not in weekly.columns:
            raise KeyError(f"regime_frame needs a {column!r} column")
    blocks: list[pd.DataFrame] = []
    for chokepoint, block in weekly.groupby("portid", sort=True):
        weeks = pd.DatetimeIndex(pd.to_datetime(block[week_column]).sort_values().unique())
        labels = label_weeks(str(chokepoint), weeks)
        blocks.append(
            pd.DataFrame(
                {
                    "chokepoint": str(chokepoint),
                    "week_start": labels.index,
                    "regime": labels.to_numpy(),
                }
            )
        )
    if not blocks:
        return pd.DataFrame(columns=["chokepoint", "week_start", "regime"])
    return pd.concat(blocks, ignore_index=True)
