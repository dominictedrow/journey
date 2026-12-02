"""SVM relevance label (component doc 08 §4.2, D-072).

An article is relevant if any tracked asset it mentions makes a big move in its next session:
|excess log return| > ``label_sigma`` × its daily vol. "Next session" = the first daily bar
released after the article. The return is that bar's close-to-close excess log return vs the
asset's label benchmark (SPY for equities/ETFs, cash for BTC/ETH/SOL, BTC for other coins: the
same rule as the triple-barrier labels), and the vol is the EWMA std known before that bar.
The label is known when that bar is released (the next close), and not before.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from qt.common.config import LabelsCfg
from qt.labels.barrier import ewma_sigma, excess_log_returns


def return_frame(adj: pd.DataFrame, bench: pd.Series | None, cfg: LabelsCfg) -> pd.DataFrame:
    """One asset's per-bar ``released_at``, excess log return ``r`` and ``sigma`` (the EWMA std
    of r up to the bar before). ``adj``: date, adj_close, released_at, sorted by date."""
    close = adj["adj_close"].to_numpy(dtype=float)
    b = None if bench is None else bench.reindex(adj["date"]).to_numpy(dtype=float)
    r = excess_log_returns(close, b)
    sig = ewma_sigma(r, cfg.sigma_span, cfg.sigma_min_periods)
    return pd.DataFrame({
        "released_at": pd.to_datetime(adj["released_at"], utc=True).to_numpy(),
        "r": r,
        "sigma": np.concatenate([[np.nan], sig[:-1]]),
    })  # fmt: skip


def label_articles(arts: pd.DataFrame, rets: dict[str, pd.DataFrame], mult: float,
                   asof: datetime) -> pd.DataFrame:  # fmt: skip
    """Closed labels at ``asof``. ``arts``: article_id, released_at, tickers. ``rets``: ticker ->
    :func:`return_frame`. Returns article_id, label (0/1), known_at for the articles whose every
    usable mentioned asset has its next bar released by ``asof``. Articles with no usable asset
    (untracked, or not enough history for a vol) are left out."""
    cut = np.datetime64(pd.Timestamp(asof).tz_convert("UTC").tz_localize(None), "ns")
    out = []
    for a in arts.itertuples(index=False):
        t0 = np.datetime64(pd.Timestamp(a.released_at).tz_convert("UTC").tz_localize(None), "ns")
        hit, known, open_ = False, [], False
        for t in a.tickers:
            s = rets.get(t)
            if s is None:
                continue
            rel = s["released_at"].to_numpy(dtype="datetime64[ns]")
            after = rel > t0
            if not after.any():
                open_ = True  # no bar after the article yet
                break
            i = int(after.argmax())
            r, sig = s["r"].iat[i], s["sigma"].iat[i]
            if not (np.isfinite(r) and np.isfinite(sig) and sig > 0):
                continue
            if rel[i] > cut:
                open_ = True
                break
            hit |= abs(r) > mult * sig
            known.append(rel[i])
        if open_ or not known:
            continue
        out.append((a.article_id, int(hit), pd.Timestamp(max(known), tz="UTC")))
    return pd.DataFrame(out, columns=["article_id", "label", "known_at"])
