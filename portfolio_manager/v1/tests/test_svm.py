"""Phase 8 step 2: the SVM relevance model (doc 08 §4, §11)."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import torch

from qt.common.config import NgramCfg, SvmCfg
from qt.execution import cycle
from qt.models import registry, slots
from qt.models.svm import job, label, vocab
from qt.models.svm.model import builder
from qt.models.train import device
from qt.models.train.device import DevicePlan
from qt.models.train.split import Inner
from qt.models.train.trainer import train_one

CPU = DevicePlan("cpu", None, False, False)
T = datetime(2026, 11, 24, 23, 0, tzinfo=UTC)


def _ts(s):
    return pd.Timestamp(s, tz="UTC")


# ---------------------------------------------------------------- label
def test_label_next_bar_threshold_and_known_at():
    rel = pd.to_datetime(["2025-01-02 21:30", "2025-01-03 21:30", "2025-01-06 21:30"], utc=True)
    rets = {"AAA": pd.DataFrame({"released_at": rel, "r": [0.0, 0.031, -0.01],
                                 "sigma": [np.nan, 0.02, 0.02]}),  # 0.031 > 1.5 × 0.02
            "BBB": pd.DataFrame({"released_at": rel, "r": [0.0, 0.01, 0.01],
                                 "sigma": [0.02, 0.02, 0.02]})}  # fmt: skip
    arts = pd.DataFrame({
        "article_id": [1, 2, 3, 4, 5],
        "released_at": [_ts("2025-01-03 14:00"), _ts("2025-01-03 14:00"),
                        _ts("2025-01-03 22:00"), _ts("2025-01-03 14:00"), _ts("2025-01-07")],
        "tickers": [["AAA"], ["BBB"], ["AAA"], ["ZZZ"], ["AAA"]],
    })  # fmt: skip
    got = label.label_articles(arts, rets, 1.5, _ts("2025-01-10")).set_index("article_id")
    assert got.loc[1, "label"] == 1 and got.loc[1, "known_at"] == rel[1]
    assert got.loc[2, "label"] == 0
    assert got.loc[3, "label"] == 0 and got.loc[3, "known_at"] == rel[2]  # after close: next bar
    assert 4 not in got.index and 5 not in got.index  # untracked; no bar after it yet
    # the label is unknown before its bar is released (the next close)
    early = label.label_articles(arts, rets, 1.5, rel[1] - pd.Timedelta(seconds=1))
    assert 1 not in set(early["article_id"])
    assert 1 in set(label.label_articles(arts, rets, 1.5, rel[1])["article_id"])


def test_label_any_mentioned_asset_and_return_frame(settings):
    adj = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=100).date,
                        "adj_close": np.exp(np.cumsum(np.full(100, 0.01))),
                        "released_at": pd.date_range("2024-01-01 22:00", periods=100,
                                                     tz="UTC")})  # fmt: skip
    f = label.return_frame(adj, None, settings.config.labels)
    assert np.isnan(f["r"].iat[0]) and np.isclose(f["r"].iat[5], 0.01)
    # shifted by one bar: the vol is the one known before the bar
    assert np.isnan(f["sigma"].iat[settings.config.labels.sigma_min_periods])
    rel = pd.to_datetime(["2025-01-03 21:30"], utc=True)
    calm = pd.DataFrame({"released_at": rel, "r": [0.001], "sigma": [0.02]})
    big = pd.DataFrame({"released_at": rel, "r": [-0.05], "sigma": [0.02]})
    arts = pd.DataFrame({"article_id": [1], "released_at": [_ts("2025-01-03")],
                         "tickers": [["A", "B"]]})  # fmt: skip
    got = label.label_articles(arts, {"A": calm, "B": big}, 1.5, _ts("2025-02-01"))
    assert got["label"][0] == 1


# ---------------------------------------------------------------- vocab, features, keep
NG = NgramCfg(n=[1, 3], top_k=20, rebuild="weekly", hash_bits=18)
POS = ["company cuts full year guidance", "profit warning guidance cut announced"] * 6
NEG = ["board meeting scheduled for monday", "annual report filed with the commission"] * 6


def test_vocab_is_closed_and_fit_rows_only():
    texts, y = POS + NEG, np.array([1] * len(POS) + [0] * len(NEG))
    v = vocab.build(texts, y, NG)
    assert "guidance" in v.terms and len(v.terms) <= NG.top_k
    assert all(1 <= len(t.split()) <= 3 for t in v.terms)
    assert v.transform(["zebra quokka"]).nnz == 0  # outside the vocab: no feature
    assert vocab.build(texts, y, NG).terms == v.terms  # deterministic
    # leak check: a perfectly predictive word in a later (non-fit) row changes nothing
    big = NG.model_copy(update={"top_k": 1000})
    later = (texts + ["quokka guidance"] * 6, np.concatenate([y, np.ones(6)]))
    assert any("quokka" in t for t in vocab.build(*later, big).terms)  # it would be picked ...
    n = len(texts)  # ... but fit() passes only the fit rows
    assert vocab.build(later[0][:n], later[1][:n], big).terms == vocab.build(texts, y, big).terms


def test_vocab_roundtrip(tmp_path):
    v = vocab.build(POS + NEG, np.array([1] * 12 + [0] * 12), NG)
    v.save(tmp_path)
    w = vocab.Vocab.load(tmp_path)
    assert w.terms == v.terms and (w.transform(POS) != v.transform(POS)).nnz == 0


def test_one_hot_covers_the_feeds(settings):
    names = job.feeds(settings)
    assert len(names) == 6 and names[-1] == "edgar_8k"
    v = vocab.build(POS + NEG, np.array([1] * 12 + [0] * 12), NG)
    x = job.features(v, ["guidance cut", "x"], [names[0], "edgar_8k"], names)
    assert x.dtype == np.float32 and x.shape == (2, len(v.terms) + 6)
    assert x[0, len(v.terms)] == 1 and x[1, -1] == 1 and x[:, len(v.terms):].sum() == 2


def test_keep_rule_hand_case():
    p = pd.Series([0.9, 0.55, 0.1, 0.3, 0.3, 0.05], index=[10, 11, 12, 13, 14, 15])
    assert job.keep(p, 0.5, 0) == {10, 11}
    assert job.keep(p, 0.5, 3) == {10, 11, 13}  # top 3: 0.9, 0.55, then the 0.3 tie -> id 13
    assert job.keep(p, 0.95, 2) == {10, 11}
    assert job.keep(p, 0.01, 0) == set(p.index)


# ---------------------------------------------------------------- model + trainer
def test_model_shape_and_kaiming():
    torch.manual_seed(0)
    net = builder(SvmCfg(hidden=256, layers=2, label_sigma=1.5, keep_p=0.5, keep_top=20,
                         min_labeled=1, max_chars=100, ngram=NG))(1000, 1, 0.1)  # fmt: skip
    lins = [m for m in net if isinstance(m, torch.nn.Linear)]
    assert [(m.in_features, m.out_features) for m in lins] == [(1000, 256), (256, 256), (256, 1)]
    assert abs(float(lins[0].weight.detach().std()) - (2 / 1000) ** 0.5) < 0.003  # Kaiming fan_in
    assert all(float(m.bias.detach().abs().sum()) == 0 for m in lins)


def test_trainer_binary_mse_path(settings):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 5)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.float32)
    inner = Inner(np.arange(300), np.arange(300, 400), np.arange(0))
    ms = settings.config.models.for_slot("svm").model_copy(update={"max_epochs": 30})
    f = train_one(builder(settings.config.models.svm), x, y, inner, ms, CPU, 0, loss="mse")
    p = 1 / (1 + np.exp(-f.logits(x[300:])[:, 0]))
    assert ((p > 0.5) == (y[300:] == 1)).mean() > 0.9
    assert f.temperature is None and f.iso is None and f.history[f.best_epoch] < 0.1


# ---------------------------------------------------------------- fit -> register -> score -> chain
@pytest.fixture
def fitted(db_conn, settings, monkeypatch, tmp_path):
    monkeypatch.setattr(registry, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(device, "detect", lambda gpu, mode: CPU)
    n = 120
    rel = pd.date_range("2025-01-01 15:00", periods=n, freq="D", tz="UTC")
    pos = np.arange(n) % 3 == 0
    df = pd.DataFrame({
        "article_id": np.arange(n), "source": np.where(pos, "edgar_8k", "cnbc_markets"),
        "released_at": rel, "tickers": [["AAA"]] * n,
        "text": np.where(pos, "company cuts guidance sharply", "routine board meeting notice"),
        "label": pos.astype(int), "known_at": rel + pd.Timedelta(hours=7),
    })  # fmt: skip
    # one row inside the sealed holdout: dropped by the fit (D-063), not an error
    hold = df.iloc[[0]].assign(article_id=999, released_at=_ts("2025-12-02 15:00"),
                               known_at=_ts("2025-12-02 22:00"),
                               text="holdoutonlyword")  # fmt: skip
    monkeypatch.setattr(job, "labeled", lambda c, s, a: pd.concat([df, hold], ignore_index=True))
    name, v = job.fit(db_conn, settings, T)
    return db_conn, name, v


@pytest.mark.db
def test_fit_registers_with_metrics_not_activated(fitted, settings):
    c, name, v = fitted
    m = job.registry_metrics(c, name, v)
    assert m["val_auc"] == 1.0 and m["val_log_loss"] < 0.3 and m["n_fit"] + m["n_val"] == 120
    d = registry.model_dir(name, v)
    assert {"weights.pt", "scaler.npz", "vocab.json", "meta.json"} <= {p.name for p in d.iterdir()}
    assert not any("holdoutonlyword" in t for t in vocab.Vocab.load(d).terms)
    assert registry.active(c, "svm") is None  # registered only
    assert job.fit(c, settings, T)[1] == v + 1  # every fit is a new version


ARTS = [("edgar_8k", "company cuts guidance sharply"),
        ("cnbc_markets", "routine board meeting notice")]


@pytest.mark.db
def test_score_and_chain_use_the_active_svm(fitted, settings, monkeypatch):
    c, name, v = fitted
    monkeypatch.setattr(cycle.alerts, "alert", lambda *a, **k: True)
    ids = [c.execute("INSERT INTO articles (url, url_hash, source, released_at, title) VALUES "
                     "(%s, %s, %s, %s, %s) RETURNING article_id",
                     (f"u{i}", f"h{i}", src, T - timedelta(hours=i + 1), text)).fetchone()[0]
           for i, (src, text) in enumerate(ARTS)]
    arts = job.load_articles(c, settings, ids=ids)  # oldest first
    p = dict(zip(arts["article_id"], job.predict(name, v, arts), strict=True))
    assert p[ids[0]] > 0.5 > p[ids[1]]
    slots.ensure_stubs(c)
    registry.activate(c, "svm", name, v)
    c.execute("INSERT INTO runs (run_id, stage, profile, config_hash, git_sha) "
              "VALUES ('r1', 'rules_daily', 'dev', 'x', 'x')")  # fmt: skip
    scores = pd.DataFrame({"s": [0.1], "c": [0.6]}, index=pd.Index([1], name="asset_id"))
    c.execute("INSERT INTO assets (asset_id, ticker, asset_class) OVERRIDING SYSTEM VALUE "
              "VALUES (1, 'AAA', 'equity')")  # fmt: skip
    got, stale = cycle._slot_scores(c, settings, "r1", T, scores, rerun=False)
    assert stale == ()
    rows = dict(c.execute("SELECT article_id, p_relevant FROM article_relevance WHERE model = %s "
                          "AND version = %s", (name, v)).fetchall())  # fmt: skip
    assert set(rows) == set(ids) and np.allclose([rows[i] for i in ids], [p[i] for i in ids])
    mv = c.execute("SELECT model_versions FROM runs WHERE run_id = 'r1'").fetchone()[0]
    assert mv["svm"] == f"{name}@{v}"
    with pytest.raises(Exception):  # noqa: B017  insert-only
        c.execute("UPDATE article_relevance SET p_relevant = 0")
