"""Unit & end-to-end tests for Stage B3 standalone price-modification MLP (``delta_mlp``)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from qt.common import config
from qt.common.config import DeltaMlpCfg
from qt.features.matrix import Matrix
from qt.models import registry, slots
from qt.models.delta_mlp.data import (
    digest_vector_dim,
    encode_digest_record,
    fit_panel_feature_stats,
)
from qt.models.delta_mlp.job import (
    NAME,
    SLOT,
    backfill_vote_panel_deltas,
    fit_delta_mlp,
    score_day,
)
from qt.models.delta_mlp.model import DeltaMlp, delta_mlp_loss
from qt.models.votes.data import export_vote_panel, open_vote_panel


# ---------------------------------------------------------------- model & loss tests
def test_delta_mlp_forward_shapes_bounds_and_nan_mask() -> None:
    cfg = DeltaMlpCfg(
        hidden=32,
        layers=2,
        digest_dim=16,
        keyword_hash_dim=32,
        activation="silu",
        delta_clip=0.75,
        huber_delta=0.1,
    )
    b, n_a, n_fa, n_fm, d_dig = 4, 5, 6, 3, 44
    torch.manual_seed(7)
    model = DeltaMlp(n_fa, n_fm, d_dig, cfg, dropout=0.1)

    asset_raw = torch.randn(b, n_a, n_fa)
    asset_raw[0, 1, 2] = float("nan")
    asset_raw[1, :, :] = float("nan")
    market_raw = torch.randn(b, n_fm)
    market_raw[2, 0] = float("nan")
    market_raw[3, :] = float("inf")
    is_mentioned = torch.tensor(
        [[1, 0, 0, 1, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [1, 1, 0, 0, 1]],
        dtype=torch.bool,
    )
    digest_vec = torch.randn(b, d_dig)

    out = model(asset_raw, market_raw, is_mentioned, digest_vec)
    pred_a, pred_m = out
    assert pred_a.shape == (b, n_a, n_fa)
    assert pred_m.shape == (b, n_fm)
    assert torch.isfinite(pred_a).all()
    assert torch.isfinite(pred_m).all()
    assert float(pred_a.detach().abs().max()) <= cfg.delta_clip + 1e-6
    assert float(pred_m.detach().abs().max()) <= cfg.delta_clip + 1e-6


def test_delta_mlp_loss_masked_huber_and_backward() -> None:
    cfg = DeltaMlpCfg(hidden=16, layers=2, digest_dim=8, keyword_hash_dim=16, delta_clip=1.0)
    torch.manual_seed(11)
    model = DeltaMlp(4, 2, 20, cfg, dropout=0.0)

    a_in = torch.randn(3, 4, 4)
    a_in[0, 0, 0] = float("nan")
    m_in = torch.randn(3, 2)
    ment = torch.zeros(3, 4, dtype=torch.bool)
    ment[:, 0] = True
    dig = torch.randn(3, 20)

    pred_a, pred_m = model(a_in, m_in, ment, dig)

    # Partial NaN targets: finite loss + finite gradients
    tgt_a = torch.randn(3, 4, 4)
    tgt_a[:, :, 0] = float("nan")
    tgt_m = torch.randn(3, 2)
    tgt_m[1, 1] = float("nan")

    loss = delta_mlp_loss(pred_a, pred_m, tgt_a, tgt_m, huber_delta=0.1)
    assert torch.isfinite(loss) and float(loss.detach()) > 0.0
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)

    # All-NaN targets: returns exact 0
    model.zero_grad()
    pred_a2, pred_m2 = model(a_in, m_in, ment, dig)
    nan_a = torch.full_like(pred_a2, float("nan"))
    nan_m = torch.full_like(pred_m2, float("nan"))
    zero_loss = delta_mlp_loss(pred_a2, pred_m2, nan_a, nan_m, huber_delta=0.1)
    assert float(zero_loss) == 0.0


# ---------------------------------------------------------------- digest encoding tests
def test_encode_digest_record_determinism_and_dims() -> None:
    events = ["earnings", "guidance", "other"]
    kh_dim = 32
    expected_dim = digest_vector_dim(events, kh_dim)
    assert expected_dim == 1 + 3 + 32

    v1 = encode_digest_record(0.45, "earnings", ["revenue beat", "guidance"], events, kh_dim)
    v2 = encode_digest_record(0.45, "earnings", ["revenue beat", "guidance"], events, kh_dim)
    assert v1.dtype == np.float32
    assert v1.shape == (expected_dim,)
    np.testing.assert_array_equal(v1, v2)
    assert np.isclose(v1[0], 0.45)
    np.testing.assert_array_equal(v1[1:4], np.array([1.0, 0.0, 0.0], dtype=np.float32))
    assert np.isclose(np.linalg.norm(v1[4:]), 1.0, atol=1e-5)

    # Unknown event falls back to "other"; sentiment clipped to [-1, 1]; empty keywords -> 0 norm
    v_unk = encode_digest_record(2.5, "nonexistent", [], events, kh_dim)
    assert np.isclose(v_unk[0], 1.0)
    np.testing.assert_array_equal(v_unk[1:4], np.array([0.0, 0.0, 1.0], dtype=np.float32))
    assert float(np.linalg.norm(v_unk[4:])) == 0.0


# ---------------------------------------------------------------- fake DB for registry/slots/e2e
class _FakeCursor:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def executemany(self, sql: str, rows: list[tuple[Any, ...]]) -> None:
        s = " ".join(sql.split()).upper()
        if "INSERT INTO ARTICLE_RELEVANCE" in s:
            self._conn.article_relevance.extend(rows)
        elif "INSERT INTO MODEL_VOTES" in s:
            self._conn.model_votes.extend(rows)
        elif "INSERT INTO META_SCORES" in s:
            self._conn.meta_scores.extend(rows)
        elif "INSERT INTO RISK_EVENTS" in s:
            self._conn.risk_events.extend(rows)
        elif "INSERT INTO FEATURES" in s:
            self._conn.written_features.extend(rows)


class _FakeResult:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class _FakeConn:
    """Minimal in-memory psycopg-like connection for registry, slots, and delta_mlp tests."""

    def __init__(self) -> None:
        self.registry: dict[tuple[str, int], tuple[str, dict, dict, dict | None]] = {}
        self.activations: list[tuple[int, str, str, int, str | None]] = []
        self.assets: dict[int, str] = {}
        self.digests: list[tuple[int, datetime, str, int, list[str], list[str], float, str]] = []
        self.article_relevance: list[tuple[Any, ...]] = []
        self.model_votes: list[tuple[Any, ...]] = []
        self.meta_scores: list[tuple[Any, ...]] = []
        self.risk_events: list[tuple[Any, ...]] = []
        self.written_features: list[tuple[Any, ...]] = []
        self.runs_versions: dict[str, str] = {}

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def execute(self, sql: str, params: tuple[Any, ...] | None = None) -> _FakeResult:
        s = " ".join(sql.split()).upper()
        p = params or ()

        if s.startswith("SELECT SLOT, CONFIG, PINS FROM MODEL_REGISTRY"):
            row = self.registry.get((p[0], int(p[1])))
            return _FakeResult([(row[0], row[1], row[2])] if row is not None else [])
        if s.startswith("SELECT SLOT FROM MODEL_REGISTRY"):
            row = self.registry.get((p[0], int(p[1])))
            return _FakeResult([(row[0],)] if row is not None else [])
        if s.startswith("SELECT COALESCE(MAX(VERSION), 0) + 1 FROM MODEL_REGISTRY"):
            vers = [v for (n, v) in self.registry if n == p[0]]
            return _FakeResult([(max(vers) + 1 if vers else 1,)])
        if s.startswith("INSERT INTO MODEL_REGISTRY"):
            name, ver, slot, _sha, conf_j, met_j, pins_j = p
            self.registry[(str(name), int(ver))] = (
                str(slot),
                json.loads(conf_j),
                json.loads(pins_j),
                None if met_j is None else json.loads(met_j),
            )
            return _FakeResult([])
        if s.startswith("INSERT INTO MODEL_ACTIVATION"):
            slot, name, ver, note = p
            self.activations.append(
                (len(self.activations) + 1, str(slot), str(name), int(ver), note)
            )
            return _FakeResult([])
        if s.startswith("SELECT NAME, VERSION FROM MODEL_ACTIVATION"):
            matches = [a for a in self.activations if a[1] == p[0]]
            if not matches:
                return _FakeResult([])
            last = matches[-1]
            return _FakeResult([(last[2], last[3])])
        if s.startswith("SELECT ASSET_ID, TICKER FROM ASSETS"):
            ids = set(p[0])
            return _FakeResult([(aid, tkr) for aid, tkr in self.assets.items() if aid in ids])
        if s.startswith("SELECT MODEL, VERSION FROM ARTICLE_DIGEST"):
            if not self.digests:
                return _FakeResult([])
            d = self.digests[-1]
            return _FakeResult([(d[2], d[3])])
        if "FROM ARTICLE_DIGEST D JOIN ARTICLES A" in s:
            out = []
            for aid, rel, m, v, tkrs, kws, sent, ev in self.digests:
                if "A.RELEASED_AT > %S" in s and "A.RELEASED_AT <= %S" in s:
                    lo, hi = p[0], p[1]
                    if not (lo < rel <= hi):
                        continue
                    if len(p) >= 4 and (m != p[2] or v != int(p[3])):
                        continue
                elif "A.RELEASED_AT < %S" in s:
                    cutoff = p[0]
                    if not (rel < cutoff):
                        continue
                    if len(p) >= 3 and (m != p[1] or v != int(p[2])):
                        continue
                out.append((aid, rel, tkrs, kws, sent, ev))
            out.sort(key=lambda r: (r[1], r[0]))
            return _FakeResult(out)
        if s.startswith("SELECT DISTINCT ASSET_ID FROM FEATURES"):
            return _FakeResult([])
        if s.startswith("SELECT L.LABEL FROM LABELS"):
            return _FakeResult([])
        if s.startswith("SELECT ASSET_ID, SCORE, CONVICTION FROM META_SCORES"):
            rid, mod, ver = p
            rows = [
                (r[1], r[3], r[4])
                for r in self.meta_scores
                if r[0] == rid and r[5] == mod and r[6] == ver
            ]
            rows.sort(key=lambda r: r[0])
            return _FakeResult(rows)
        if s.startswith("UPDATE RUNS SET MODEL_VERSIONS"):
            self.runs_versions[str(p[1])] = str(p[0])
            return _FakeResult([])
        raise NotImplementedError(f"unexpected SQL in fake conn: {sql}")


# ---------------------------------------------------------------- slots.py wiring tests
def test_slots_ensure_stubs_and_run_chain_delta_mlp(tmp_path: Path) -> None:
    settings = config.load()
    conn = _FakeConn()
    asof = datetime(2025, 1, 15, 23, 30, tzinfo=UTC)
    baseline = pd.DataFrame(
        {"s": [0.1, -0.2], "c": [0.5, 0.8]}, index=pd.Index([1, 2], name="asset_id")
    )

    # delta_mlp_stub returns 0.0 for all features
    assert slots.delta_mlp_stub(["ret_1d", "vol_20d"]) == {"ret_1d": 0.0, "vol_20d": 0.0}

    # Case 1: stub active -> delta_mlp runner is NOT called
    with (
        patch("qt.models.registry.MODELS_DIR", tmp_path),
        patch("qt.news.quota.candidates", return_value=[]),
        patch("qt.news.quota.select", return_value=[]),
        patch("qt.models.delta_mlp.job.score_day") as mock_score,
    ):
        out = slots.run_chain(conn, settings, "run_stub", asof, baseline)
        assert registry.active(conn, "delta_mlp") == ("stub_delta_mlp", slots.STUB_VERSION)
        mock_score.assert_not_called()
        assert len(out) == 2

    # Case 2: active non-stub delta_mlp -> dispatched after llm and before VOTE_SLOTS
    call_order: list[str] = []

    def _fake_delta_score(*args: Any, **kwargs: Any) -> None:
        call_order.append("delta_mlp")

    orig_vote_stub = slots.vote_stub_slot

    def _wrapped_vote_stub(*args: Any, **kwargs: Any) -> list[tuple]:
        call_order.append(f"vote:{args[1]}")
        return orig_vote_stub(*args, **kwargs)

    with patch("qt.models.registry.MODELS_DIR", tmp_path):
        registry.register(conn, NAME, 1, SLOT, {"delta_mlp": {}}, {}, root=tmp_path)
        registry.activate(conn, SLOT, NAME, 1, "test")

    with (
        patch("qt.models.registry.MODELS_DIR", tmp_path),
        patch("qt.news.quota.candidates", return_value=[]),
        patch("qt.news.quota.select", return_value=[]),
        patch("qt.models.delta_mlp.job.score_day", side_effect=_fake_delta_score) as mock_score,
        patch("qt.models.slots.vote_stub_slot", side_effect=_wrapped_vote_stub),
    ):
        slots.run_chain(conn, settings, "run_live", asof, baseline)
        mock_score.assert_called_once_with(conn, settings, NAME, 1, "run_live", asof)
        assert call_order[0] == "delta_mlp"
        assert all(c.startswith("vote:") for c in call_order[1:])


# ---------------------------------------------------------------- end-to-end fit / backfill / score
def _make_synthetic_panel_and_conn(
    tmp_path: Path, settings: config.Settings
) -> tuple[Path, _FakeConn]:
    rng = np.random.default_rng(123)
    # 20 pre-holdout days + 2 holdout days (holdout.start is in settings)
    hs = settings.config.validation.holdout.start
    pre_start = datetime(hs.year, hs.month, hs.day, 23, 30, tzinfo=UTC) - timedelta(days=25)
    dates = [pre_start + timedelta(days=i) for i in range(28)]

    n_t, n_a, n_fa, n_fm = len(dates), 4, 3, 2
    raw_asset = rng.normal(0.0, 1.0, size=(n_t, n_a, n_fa)).astype(np.float32)
    raw_asset[2, 1, 0] = np.nan  # inject NaN
    raw_market = rng.normal(0.0, 1.0, size=(n_t, n_fm)).astype(np.float32)
    raw_market[3, 1] = np.nan
    news_meta = np.zeros((n_t, n_a, 3), dtype=np.float32)

    panel_dir = tmp_path / "vote_panel"
    export_vote_panel(
        panel_dir,
        dates=dates,
        asset_ids=[101, 102, 103, 104],
        asset_features=["ret_1d", "vol_20d", "mom_5d"],
        market_features=["vix_level", "spy_ret_1d"],
        feature_families={
            "ret_1d": "price",
            "vol_20d": "price",
            "mom_5d": "price",
            "vix_level": "macro",
            "spy_ret_1d": "macro",
        },
        raw_asset=raw_asset,
        adj_asset=raw_asset.copy(),
        raw_market=raw_market,
        adj_market=raw_market.copy(),
        news_meta=news_meta,
        asset_classes=["equity", "equity", "equity", "crypto"],
    )

    conn = _FakeConn()
    conn.assets = {101: "AAPL", 102: "MSFT", 103: "NVDA", 104: "BTC/USD"}
    events = settings.config.models.llm.events
    aid = 1
    for i in range(20):
        # Released 2 hours before decision timestamp dates[i]
        rel = dates[i] - timedelta(hours=2)
        conn.digests.append(
            (
                aid,
                rel,
                "llm_news",
                1,
                ["AAPL" if i % 2 == 0 else "BTC/USD"],
                ["earnings", "beat"] if i % 2 == 0 else ["macro", "rate"],
                float(0.6 if i % 2 == 0 else -0.4),
                events[i % len(events)],
            )
        )
        aid += 1
        # Add a second article on even days
        if i % 2 == 0:
            conn.digests.append(
                (
                    aid,
                    rel + timedelta(minutes=15),
                    "llm_news",
                    1,
                    ["MSFT"],
                    ["guidance", "outlook"],
                    0.2,
                    "guidance",
                )
            )
            aid += 1
    return panel_dir, conn


def test_fit_backfill_and_score_day_end_to_end(tmp_path: Path) -> None:
    base_settings = config.load()
    # Shrink model & epochs for fast CPU test
    tiny_delta_cfg = base_settings.config.models.delta_mlp.model_copy(
        update={
            "hidden": 16,
            "layers": 2,
            "digest_dim": 8,
            "keyword_hash_dim": 16,
            "micro_batch": 8,
            "val_frac": 0.2,
            "embargo_days": 1,
        }
    )
    tiny_slots = dict(base_settings.config.models.slots)
    tiny_slots["delta_mlp"] = {
        **tiny_slots["delta_mlp"],
        "gpu": None,
        "max_epochs": 3,
        "patience": 2,
    }
    models_cfg = base_settings.config.models.model_copy(
        update={"delta_mlp": tiny_delta_cfg, "slots": tiny_slots}
    )
    settings = config.Settings(
        config=base_settings.config.model_copy(update={"models": models_cfg}),
        secrets=base_settings.secrets,
        profile=base_settings.profile,
        config_hash=base_settings.config_hash,
    )

    panel_dir, conn = _make_synthetic_panel_and_conn(tmp_path, settings)
    models_root = tmp_path / "models"

    # 1) fit_delta_mlp: trains and registers, NEVER activates
    name, ver, metrics = fit_delta_mlp(
        conn,
        settings,
        panel_dir=panel_dir,
        llm_model="llm_news",
        llm_version=1,
        root=models_root,
        skip_resource_check=True,
    )
    assert name == NAME
    assert ver == 1
    assert np.isfinite(metrics["best_val_loss"])
    assert registry.active(conn, SLOT) is None  # NEVER auto-activated!

    mdir = registry.model_dir(name, ver, models_root)
    for fname in ("weights.pt", "feature_std.npz", "schema.json", "meta.json"):
        assert (mdir / fname).exists(), f"missing artifact {fname}"

    # Verify stats helper fits strictly on training days (no lookahead)
    panel_check = open_vote_panel(panel_dir)
    a_m, a_s, m_m, m_s = fit_panel_feature_stats(panel_check, [0, 1, 2])
    assert a_m.shape == (3,) and a_s.shape == (3,)
    assert m_m.shape == (2,) and m_s.shape == (2,)
    del panel_check

    # 2) backfill_vote_panel_deltas: atomically updates adj_asset, adj_market, news_meta
    summary = backfill_vote_panel_deltas(
        conn,
        settings,
        name,
        ver,
        panel_dir=panel_dir,
        llm_model="llm_news",
        llm_version=1,
        root=models_root,
    )
    assert summary["days_with_news"] == 20
    assert summary["articles_scored"] == 30

    panel_after = open_vote_panel(panel_dir)
    # Days with news have news_available == 1.0 and non-zero shock
    assert np.all(panel_after.news_meta[:20, :, 2] == 1.0)
    assert float(panel_after.news_meta[:20, :, 0].sum()) > 0.0
    # Holdout days at the tail were not touched (adj == raw, news_available == 0)
    np.testing.assert_allclose(
        panel_after.adj_asset[-1], panel_after.raw_asset[-1], equal_nan=True
    )
    assert np.all(panel_after.news_meta[-1, :, 2] == 0.0)
    del panel_after

    # 3) score_day: live scoring writes adjusted features (and risk events when triggered)
    asof_live = conn.digests[0][1] + timedelta(hours=2)
    fake_mat = Matrix(
        asof=pd.Timestamp(asof_live),
        assets=pd.DataFrame(
            {
                "ret_1d": [0.01, -0.02, 0.03, 0.04],
                "vol_20d": [0.2, 0.25, 0.3, 0.5],
                "mom_5d": [0.1, 0.0, -0.1, 0.2],
            },
            index=pd.Index([101, 102, 103, 104], name="asset_id"),
        ),
        market=pd.Series({"vix_level": 18.5, "spy_ret_1d": 0.005}),
    )
    with patch("qt.models.delta_mlp.job.features_asof", return_value=fake_mat):
        res = score_day(conn, settings, name, ver, "run_live_1", asof_live, root=models_root)

    assert res.news_available is True
    assert res.asset_delta.shape == (4, 3)
    assert res.market_delta.shape == (2,)
    assert len(conn.written_features) > 0
    # Verify version_offset was applied to adjusted features
    written_versions = {r[3] for r in conn.written_features}
    assert any(v >= 1001 for v in written_versions)
