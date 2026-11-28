"""Momentum baseline score source (component doc §8).

s = comp_momentum (equity/etf) or the cross-sectional percentile of ret_63d (crypto).
c = isotonic P(label == +1 | s), refit per walk-forward fold and asset class on that fold's
training rows only, applied to that fold's test block (out-of-fold, no lookahead).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from qt.common.config import RulesCfg, ValidationCfg
from qt.validation import splits


def scores_s(feats: pd.DataFrame) -> pd.Series:
    """feats: asof, asset_id, asset_class, comp_momentum, ret_63d -> s by (asof, asset_id)."""
    f = feats.set_index(["asof", "asset_id"])
    crypto = f["asset_class"] == "crypto"
    pct = f["ret_63d"].where(crypto).groupby(level="asof").rank(pct=True)  # crypto only
    return pct.where(crypto, f["comp_momentum"]).rename("s")


def fit_oof_c(panel: pd.DataFrame, vcfg: ValidationCfg, min_train_rows: int) -> pd.Series:
    """panel: decision, known (datetime64[D]), asset_id, asset_class, s, label -> c per row."""
    c = pd.Series(np.nan, index=panel.index, name="c")
    for fold in splits.walk_forward(panel.decision, panel.known, vcfg):
        train, test = panel.iloc[fold.train_idx], panel.iloc[fold.test_idx]
        for cls, te in test.groupby("asset_class"):
            tr = train[(train["asset_class"] == cls) & train["s"].notna()]
            if len(tr) < min_train_rows:
                continue
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1, increasing=True)
            iso.fit(tr["s"].to_numpy(float), (tr["label"] == 1).to_numpy(float))
            ok = te["s"].notna()
            c.loc[te.index[ok]] = iso.predict(te.loc[ok, "s"].to_numpy(float))
    return c


class MomentumBaseline:
    """ScoreSource over a precomputed frame with columns asof, asset_id, s, c."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self._by_asof = {
            k: g.set_index("asset_id")[["s", "c"]]
            for k, g in frame.dropna(subset=["s", "c"]).groupby("asof")
        }
        self._empty = pd.DataFrame({"s": [], "c": []}, index=pd.Index([], name="asset_id"))

    def scores(self, asof) -> pd.DataFrame:
        return self._by_asof.get(pd.Timestamp(asof), self._empty)


def load_panel(conn, cfg: RulesCfg) -> pd.DataFrame:
    """Labelled panel (decision, known, asset_id, asset_class, s, label) from the DB."""
    lab = pd.DataFrame(
        conn.execute(
            "SELECT l.decision_at, l.known_at, l.asset_id, a.asset_class, l.label "
            "FROM labels l JOIN assets a USING (asset_id) WHERE l.label_name = 'triple_barrier' "
            "AND l.version = (SELECT max(version) FROM labels WHERE label_name = 'triple_barrier')"
        ).fetchall(),
        columns=["asof", "known_at", "asset_id", "asset_class", "label"],
    )
    ft = pd.DataFrame(
        conn.execute(
            "SELECT f.asof, f.asset_id, a.asset_class, f.feature_name, f.value FROM features f "
            "JOIN assets a USING (asset_id) WHERE f.feature_version = 1 "
            "AND f.feature_name IN ('comp_momentum', 'ret_63d')"
        ).fetchall(),
        columns=["asof", "asset_id", "asset_class", "feature_name", "value"],
    )
    wide = ft.pivot_table(
        index=["asof", "asset_id", "asset_class"], columns="feature_name", values="value"
    ).reset_index()
    s = scores_s(wide).reset_index()
    p = lab.merge(s, on=["asof", "asset_id"], how="left")

    def day(col):
        return (
            pd.to_datetime(p[col], utc=True).dt.tz_convert(None).to_numpy().astype("datetime64[D]")
        )

    return p.assign(decision=day("asof"), known=day("known_at"))
