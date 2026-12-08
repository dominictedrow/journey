"""SVM relevance job (component doc 08 §4, D-072): ``python -m qt.models.svm.job --fit``.

- **fit**: closed labels at ``asof``, decided before the sealed holdout (D-063), split by date
  into fit | val (purged). The vocab is picked on the fit rows only. One seed on the shared trainer
  (binary MSE), validation log loss + AUC into the registry. The model is registered, **not
  activated**: activating it is a manual step (D-072 `min_labeled`, the Phase 8 exit gate).
- **score**: P(relevant) for given articles -> ``article_relevance`` (insert-only). The 18:30
  chain calls it when a trained SVM is the active ``svm`` model.
- **keep**: the keep set, ``p >= keep_p`` plus the day's top ``keep_top``, derived at read time.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from qt.collect.edgar_8k import SOURCE as EDGAR_8K
from qt.common.calendar import ET
from qt.common.config import Settings, SvmCfg
from qt.models import registry

log = logging.getLogger(__name__)
NAME = "svm_relevance"
SLOT = "svm"


def feeds(settings: Settings) -> list[str]:
    """The one-hot's feeds: the RSS feeds + EDGAR 8-K text (D-072: 6)."""
    return sorted(settings.config.collect.news.feeds) + [EDGAR_8K]


def load_articles(conn: psycopg.Connection, settings: Settings, asof: datetime | None = None,
                  ids: list[int] | None = None) -> pd.DataFrame:  # fmt: skip
    """article_id, source, released_at, tickers, text (title + the body's first ``max_chars``).
    Either every non-duplicate article with a ticker released by ``asof``, or ``ids``."""
    if ids is not None:
        where, args = "article_id = ANY(%s)", [list(ids)]
    else:
        where = "released_at <= %s AND near_dup_of IS NULL AND cardinality(tickers) > 0"
        args = [asof]
    rows = conn.execute(
        "SELECT article_id, source, released_at, tickers, "
        "concat_ws(E'\\n', title, left(body, %s)) FROM articles "
        f"WHERE {where} ORDER BY released_at, article_id",
        [settings.config.models.svm.max_chars, *args],
    ).fetchall()  # fmt: skip
    return pd.DataFrame(rows, columns=["article_id", "source", "released_at", "tickers", "text"])


def features(voc, texts, sources, feed_names: list[str]) -> np.ndarray:
    """Dense float32 [TF-IDF over the closed vocab | feed one-hot]."""
    tf = voc.transform(list(texts)).toarray()
    oh = (np.asarray(sources)[:, None] == np.asarray(feed_names)[None, :]).astype(np.float32)
    return np.hstack([tf, oh])


def labeled(conn: psycopg.Connection, settings: Settings, asof: datetime) -> pd.DataFrame:
    """Articles with a closed label at ``asof`` (+ label, known_at), oldest first."""
    from qt.labels.build import adjusted_series
    from qt.models.svm.label import label_articles, return_frame

    arts = load_articles(conn, settings, asof)
    if arts.empty:
        return arts.assign(label=pd.Series(dtype=int), known_at=pd.Series(dtype=object))
    tickers = {t for ts in arts["tickers"] for t in ts}
    assets, series, bench = adjusted_series(conn, settings, asof, tickers)
    rets = {}
    for aid, s in series.items():
        a = assets.loc[aid]
        t = a["ticker"]
        key = t if t in tickers else t.removesuffix("/USD")  # crypto: "BTC" in text
        if key in tickers:
            rets[key] = return_frame(s, bench(a["asset_class"], t), settings.config.labels)
    lab = label_articles(arts, rets, settings.config.models.svm.label_sigma, asof)
    return arts.merge(lab, on="article_id")


def fit(conn: psycopg.Connection, settings: Settings, asof: datetime,
        root: Path | None = None) -> tuple[str, int]:  # fmt: skip
    """Fit, register (not activate) and return (name, version)."""
    from sklearn.metrics import log_loss, roc_auc_score

    from qt.models.svm import vocab
    from qt.models.svm.model import builder
    from qt.models.train.device import detect
    from qt.models.train.split import inner_split
    from qt.models.train.trainer import train_one

    cfg, ms = settings.config.models.svm, settings.config.models.for_slot(SLOT)
    holdout = settings.config.validation.holdout
    df = labeled(conn, settings, asof)
    decision = pd.to_datetime(df["released_at"], utc=True).dt.tz_convert(ET).dt.date
    known = pd.to_datetime(df["known_at"], utc=True).dt.tz_convert(ET).dt.date
    pre_holdout = ((decision < holdout.start) & (known < holdout.start)).to_numpy()
    df = df[pre_holdout].reset_index(drop=True)  # D-063
    y = df["label"].to_numpy(dtype=np.float32)
    if len(df) == 0 or y.min() == y.max():
        raise RuntimeError(f"svm fit at {asof}: {len(df)} labeled rows, need both classes")
    day = lambda s: pd.to_datetime(s, utc=True).dt.tz_convert(ET).dt.date.to_numpy()  # noqa: E731
    inner = inner_split(day(df["released_at"]), day(df["known_at"]), np.arange(len(df)),
                        ms.val_frac, ms.cal_frac, holdout)  # fmt: skip
    voc = vocab.build(df["text"].iloc[inner.fit].tolist(), y[inner.fit], cfg.ngram)
    names = feeds(settings)
    x = features(voc, df["text"], df["source"], names)
    plan = detect(ms.gpu, ms.compile)
    f = train_one(builder(cfg), x, y, inner, ms, plan, seed=0, loss="mse")
    p = _sigmoid(f.logits(x[inner.val])[:, 0])
    yv = y[inner.val]
    metrics = {"val_log_loss": float(log_loss(yv, p, labels=[0, 1])),
               "val_auc": float(roc_auc_score(yv, p)) if yv.min() != yv.max() else None,
               "n_fit": len(inner.fit), "n_val": len(inner.val),
               "pos_rate_fit": float(y[inner.fit].mean()), "best_epoch": f.best_epoch,
               "device": f.device, "n_terms": len(voc.terms)}  # fmt: skip
    version = 1 + (conn.execute("SELECT max(version) FROM model_registry WHERE name = %s",
                                (NAME,)).fetchone()[0] or 0)  # fmt: skip
    conf = {"svm": cfg.model_dump(mode="json"), "trainer": ms.model_dump(mode="json"),
            "feeds": names, "asof": asof.isoformat(),
            "holdout_start": str(holdout.start)}  # fmt: skip
    d = registry.register(conn, NAME, version, SLOT, conf, {}, metrics, root=root)
    f.save(d)
    voc.save(d)
    conn.commit()
    log.info("svm_fit", extra={"version": version, **metrics})
    return NAME, version


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def predict(name: str, version: int, arts: pd.DataFrame,
            root: Path | None = None) -> np.ndarray:  # fmt: skip
    """P(relevant) for ``arts`` (load_articles columns) with a registered SVM, on the CPU."""
    import torch

    from qt.models.svm.model import builder
    from qt.models.svm.vocab import Vocab
    from qt.models.train.scaler import Scaler

    d = registry.model_dir(name, version, root)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    voc, scaler = Vocab.load(d), Scaler.load(d / "scaler.npz")
    x = features(voc, arts["text"], arts["source"], meta["config"]["feeds"])
    net = builder(SvmCfg.model_validate(meta["config"]["svm"]))(x.shape[1], 1, 0.0)  # as trained
    net.load_state_dict(torch.load(d / "weights.pt", map_location="cpu", weights_only=True))
    net.eval()
    with torch.no_grad():
        z = net(torch.as_tensor(scaler.transform(x))).numpy()[:, 0].astype(np.float64)
    return _sigmoid(z)


def score(conn: psycopg.Connection, settings: Settings, name: str, version: int,
          article_ids, root: Path | None = None) -> int:  # fmt: skip
    """Write P(relevant) for ``article_ids`` into ``article_relevance``. Returns rows written."""
    arts = load_articles(conn, settings, ids=[int(a) for a in article_ids])
    if arts.empty:
        return 0
    p = predict(name, version, arts, root)
    rows = [(int(a), name, version, float(v)) for a, v in zip(arts["article_id"], p, strict=True)]
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO article_relevance (article_id, model, version, p_relevant) "
                        "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING", rows)  # fmt: skip
    return len(rows)


def keep(p: pd.Series, keep_p: float, keep_top: int) -> set[int]:
    """The day's keep set from P(relevant) by article_id: ``p >= keep_p`` plus the top ``keep_top``
    (ties broken by the smaller article_id)."""
    top = p.sort_index().sort_values(ascending=False, kind="stable").head(keep_top).index
    return {int(a) for a in p.index[p >= keep_p]} | {int(a) for a in top}


def main(argv: list[str] | None = None) -> int:
    from qt.common import config
    from qt.common import logging as qtlog
    from qt.db import conn as dbconn
    from qt.models.train.resources import check_start

    ap = argparse.ArgumentParser(prog="python -m qt.models.svm.job")
    ap.add_argument("--fit", action="store_true", help="fit and register a new SVM version")
    ap.add_argument("--asof", type=datetime.fromisoformat, help="label cutoff (default now)")
    a = ap.parse_args(argv)
    if not a.fit:
        ap.error("nothing to do: pass --fit")
    settings = config.load()
    connect = lambda: dbconn.connect(settings)  # noqa: E731
    qtlog.setup(settings, connect=connect)
    now = datetime.now(UTC)
    check_start(settings.config.models.resources, now)
    asof = (a.asof.replace(tzinfo=a.asof.tzinfo or UTC)) if a.asof else now
    with connect() as conn:
        name, version = fit(conn, settings, asof)
        print(f"registered {name} v{version}:",
              registry_metrics(conn, name, version))  # fmt: skip
    return 0


def registry_metrics(conn: psycopg.Connection, name: str, version: int) -> dict:
    return conn.execute("SELECT metrics FROM model_registry WHERE name = %s AND version = %s",
                        (name, version)).fetchone()[0]  # fmt: skip


if __name__ == "__main__":
    raise SystemExit(main())
