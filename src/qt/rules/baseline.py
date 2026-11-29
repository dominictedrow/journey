"""Momentum baseline score source (component doc §8).

s = comp_momentum (equity/etf) or the cross-sectional percentile of ret_63d (crypto).
c = isotonic P(up | a barrier was hit) = P(label == +1 | label != 0, s) (D-059), refit per
walk-forward fold and asset class on that fold's decisive (label != 0) training rows only, applied
to every row of that fold's test block (out-of-fold, no lookahead).
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from qt.common import config
from qt.common.config import RulesCfg, ValidationCfg
from qt.rules.inputs import asof_dates
from qt.validation import splits


def scores_s(feats: pd.DataFrame) -> pd.Series:
    """feats: asof, asset_id, asset_class, comp_momentum, ret_63d -> s by (asof, asset_id)."""
    f = feats.set_index(["asof", "asset_id"])
    crypto = f["asset_class"] == "crypto"
    pct = f["ret_63d"].where(crypto).groupby(level="asof").rank(pct=True)  # crypto only
    return pct.where(crypto, f["comp_momentum"]).rename("s")


def fit_oof_c(panel: pd.DataFrame, vcfg: ValidationCfg, min_train_rows: int) -> pd.Series:
    """panel: decision, known (datetime64[D]), asset_id, asset_class, s, label -> c per row.

    c = P(up | barrier hit): trained on fold-train rows with label != 0 (y = label == +1),
    predicted for every test row with an s, including label-0 rows.
    """
    c = pd.Series(np.nan, index=panel.index, name="c")
    for fold in splits.walk_forward(panel.decision, panel.known, vcfg):
        train, test = panel.iloc[fold.train_idx], panel.iloc[fold.test_idx]
        for cls, te in test.groupby("asset_class"):
            tr = train[(train["asset_class"] == cls) & train["s"].notna() & (train["label"] != 0)]
            if len(tr) < min_train_rows:  # counts decisive rows only
                continue
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1, increasing=True)
            iso.fit(tr["s"].to_numpy(float), (tr["label"] == 1).to_numpy(float))
            ok = te["s"].notna()
            c.loc[te.index[ok]] = iso.predict(te.loc[ok, "s"].to_numpy(float))
    return c


def _et_day(asof: pd.Series) -> pd.Series:
    """ET decision date (naive midnight). Naive values are taken as dates; tz-aware as instants."""
    a = pd.to_datetime(asof)
    if a.dt.tz is None:
        return a.dt.normalize()
    return asof_dates(a)


class MomentumBaseline:
    """ScoreSource over a precomputed frame with columns asof, asset_id, s, c."""

    def __init__(self, frame: pd.DataFrame) -> None:
        f = frame.dropna(subset=["s", "c"])
        day = _et_day(f["asof"])
        self._by_asof = {k: g.set_index("asset_id")[["s", "c"]] for k, g in f.groupby(day)}
        self._empty = pd.DataFrame({"s": [], "c": []}, index=pd.Index([], name="asset_id"))

    def scores(self, asof) -> pd.DataFrame:
        """asof: a date, naive or tz-aware Timestamp -> the rows of that ET decision date."""
        return self._by_asof.get(_et_day(pd.Series([asof])).iloc[0], self._empty)


def load_panel(conn, cfg: RulesCfg, holdout_start: date | None = None) -> pd.DataFrame:
    """Labelled panel (decision, known, asset_id, asset_class, s, label) from the DB.

    Never reads the sealed holdout: labels with decision_at, and features with asof, before
    ``holdout_start`` (default validation.holdout.start).
    """
    hs = holdout_start or config.load().config.validation.holdout.start
    hs = datetime(hs.year, hs.month, hs.day, tzinfo=UTC)
    lab = pd.DataFrame(
        conn.execute(
            "SELECT l.decision_at, l.known_at, l.asset_id, a.asset_class, l.label "
            "FROM labels l JOIN assets a USING (asset_id) WHERE l.label_name = 'triple_barrier' "
            "AND l.decision_at < %s "
            "AND l.version = (SELECT max(version) FROM labels WHERE label_name = 'triple_barrier')",
            (hs,),
        ).fetchall(),
        columns=["asof", "known_at", "asset_id", "asset_class", "label"],
    )
    ft = pd.DataFrame(
        conn.execute(
            "SELECT f.asof, f.asset_id, a.asset_class, f.feature_name, f.value FROM features f "
            "JOIN assets a USING (asset_id) WHERE f.feature_version = 1 "
            "AND f.feature_name IN ('comp_momentum', 'ret_63d') AND f.asof < %s",
            (hs,),
        ).fetchall(),
        columns=["asof", "asset_id", "asset_class", "feature_name", "value"],
    )
    wide = ft.pivot_table(
        index=["asof", "asset_id", "asset_class"], columns="feature_name", values="value"
    ).reset_index()
    s = scores_s(wide).reset_index()
    p = lab.merge(s, on=["asof", "asset_id"], how="left")

    known = pd.to_datetime(p["known_at"], utc=True).dt.tz_convert(None)
    return p.assign(decision=asof_dates(p["asof"]).to_numpy().astype("datetime64[D]"),
                    known=known.to_numpy().astype("datetime64[D]"))


# ---------------------------------------------------------------- live scoring (Phase 6, D-063)
def fit_live_c(panel: pd.DataFrame, holdout_start: date, asof: datetime,
               min_train_rows: int) -> dict[str, IsotonicRegression]:  # fmt: skip
    """One isotonic c per asset class for the live cycle, fit on every decisive label that is
    both before the sealed holdout (decision < holdout_start) and known by ``asof`` (PIT).
    The holdout's labels never reach a live fit (D-063)."""
    hs = np.datetime64(holdout_start, "D")
    known_by = np.datetime64(pd.Timestamp(asof).tz_convert(None).date(), "D")
    ok = (panel["decision"] < hs) & (panel["known"] <= known_by)
    ok &= panel["s"].notna() & (panel["label"] != 0)
    fits = {}
    for cls, tr in panel[ok].groupby("asset_class"):
        if len(tr) < min_train_rows:
            continue
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1, increasing=True)
        iso.fit(tr["s"].to_numpy(float), (tr["label"] == 1).to_numpy(float))
        fits[str(cls)] = iso
    return fits


def live_scores(conn, asof: datetime, fits: dict[str, IsotonicRegression]) -> pd.DataFrame:
    """s and c for the feature rows at decision time ``asof`` -> DataFrame[s, c] by asset_id.
    Classes without a fit get c = NaN (the engine treats a missing c as no conviction)."""
    rows = conn.execute(
        "SELECT f.asof, f.asset_id, a.asset_class, f.feature_name, f.value FROM features f "
        "JOIN assets a USING (asset_id) WHERE f.feature_version = 1 "
        "AND f.feature_name IN ('comp_momentum', 'ret_63d') AND f.asof = %s",
        (asof,),
    ).fetchall()
    empty = pd.DataFrame({"s": [], "c": []}, index=pd.Index([], name="asset_id"))
    if not rows:
        return empty
    ft = pd.DataFrame(rows, columns=["asof", "asset_id", "asset_class", "feature_name", "value"])
    wide = ft.pivot_table(
        index=["asof", "asset_id", "asset_class"], columns="feature_name", values="value"
    ).reset_index()
    for col in ("comp_momentum", "ret_63d"):
        if col not in wide:
            wide[col] = np.nan
    s = scores_s(wide).reset_index(level="asof", drop=True)
    cls = wide.set_index("asset_id")["asset_class"]
    out = pd.DataFrame({"s": s}).reindex(cls.index)
    out["c"] = np.nan
    for k, iso in fits.items():
        m = (cls == k) & out["s"].notna()
        if m.any():
            out.loc[m, "c"] = iso.predict(out.loc[m, "s"].to_numpy(float))
    out.index.name = "asset_id"
    return out
