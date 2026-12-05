"""Tests for Phase 9 Step 6: unified vote job CLI, walk-forward OOF trainer, and live runners."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from qt.common.config import Settings, load
from qt.models.train.resources import ResourceError
from qt.models.votes import (
    clear_vote_runners,
    get_vote_runner,
    score_vote_slot,
)
from qt.models.votes import job as vote_job
from qt.models.votes.data import VotePanel, VoteTargets, export_vote_panel, open_vote_panel


# ---------------------------------------------------------------- fake DB connection
class _FakeResult:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class _FakeCursor:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def executemany(self, sql: str, params_seq: list[tuple[Any, ...]]) -> None:
        norm = " ".join(sql.split()).lower()
        if "insert into model_votes" in norm:
            registered = {(r[0], r[1]) for r in self._conn.registry_rows}
            for rec in params_seq:
                # Both oof and live rows place (model, version) at indices (2, 3)
                model_key = (rec[2], rec[3])
                if model_key not in registered:
                    raise RuntimeError(
                        f"FK violation: model_votes references unregistered {model_key}"
                    )
            if "'oof'" in norm:
                self._conn.oof_votes.extend(params_seq)
            elif "'live'" in norm:
                self._conn.live_votes.extend(params_seq)
        elif "insert into model_activation" in norm:
            self._conn.activations.extend(params_seq)


@dataclass
class _FakeConn:
    """In-memory psycopg-compatible fake connection enforcing registry->votes FK."""

    registry_rows: list[tuple[Any, ...]] = field(default_factory=list)
    activations: list[tuple[Any, ...]] = field(default_factory=list)
    oof_votes: list[tuple[Any, ...]] = field(default_factory=list)
    live_votes: list[tuple[Any, ...]] = field(default_factory=list)
    # Digest rows: (released_at, tickers, keywords, sentiment, event_type[, model, version])
    digests: list[tuple[Any, ...]] = field(default_factory=list)
    assets: list[tuple[Any, ...]] = field(default_factory=list)
    poly_markets: list[tuple[Any, ...]] = field(default_factory=list)
    poly_ticks: list[tuple[Any, ...]] = field(default_factory=list)
    active_slots: dict[str, tuple[str, int]] = field(default_factory=dict)
    digest_queries: list[tuple[str, Any]] = field(default_factory=list)
    committed: int = 0

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def commit(self) -> None:
        self.committed += 1

    def execute(self, sql: str, params: Any = None) -> _FakeResult:
        norm = " ".join(sql.split()).lower()
        if "select max(version) from model_registry" in norm:
            name = params[0]
            vers = [r[1] for r in self.registry_rows if r[0] == name]
            return _FakeResult([(max(vers) if vers else None,)])
        if "select slot, config, pins from model_registry" in norm:
            name, version = params
            for r in self.registry_rows:
                if r[0] == name and r[1] == version:
                    return _FakeResult([(r[2], json.loads(r[4]), json.loads(r[6]))])
            return _FakeResult([])
        if "select name, version from model_activation" in norm:
            slot = params[0]
            act = self.active_slots.get(slot)
            return _FakeResult([act] if act is not None else [])
        if "insert into model_registry" in norm:
            self.registry_rows.append(tuple(params))
            return _FakeResult([])
        if "insert into model_activation" in norm:
            self.activations.append(tuple(params))
            return _FakeResult([])
        if "select model, version from article_digest" in norm:
            for r in reversed(self.digests):
                if len(r) >= 7:
                    return _FakeResult([(r[5], r[6])])
            return _FakeResult([("llm_news", 1)] if self.digests else [])
        if "from article_digest" in norm:
            self.digest_queries.append((norm, params))
            rows = list(self.digests)
            p_iter = iter(params or ())
            if "d.model = %s and d.version = %s" in norm:
                m_name, m_ver = next(p_iter), next(p_iter)
                rows = [
                    r
                    for r in rows
                    if (len(r) < 7 or (r[5] == m_name and r[6] == m_ver))
                ]
            if "a.released_at >= %s" in norm:
                lo = next(p_iter)
                rows = [r for r in rows if r[0] >= lo]
            if "a.released_at <= %s" in norm:
                hi = next(p_iter)
                rows = [r for r in rows if r[0] <= hi]
            if "a.released_at < %s" in norm:
                hi_ex = next(p_iter)
                rows = [r for r in rows if r[0] < hi_ex]
            return _FakeResult([r[:5] for r in rows])
        if "from assets" in norm:
            return _FakeResult(list(self.assets))
        if "from polymarket_markets" in norm:
            return _FakeResult(list(self.poly_markets))
        if "from raw_polymarket_ticks" in norm:
            cutoff = params[1]
            return _FakeResult([r for r in self.poly_ticks if r[3] <= cutoff])
        raise AssertionError(f"unexpected SQL in fake conn: {sql}")


# ---------------------------------------------------------------- synthetic fixtures
def _make_fast_settings(
    tmp_path: Path,
    *,
    cnn1_row_order: str = "family",
) -> Settings:
    """Build a lightweight Settings object for fast CPU-only walk-forward tests."""
    base = load()
    cfg = base.config

    # Fast validation window matching our 150-day synthetic calendar (2023-01-02 .. 2023-05-31).
    wf = cfg.validation.walk_forward.model_copy(
        update={"first_train_end": date(2023, 3, 15), "test_block_months": 1}
    )
    holdout = cfg.validation.holdout.model_copy(update={"start": date(2023, 5, 16)})
    validation = cfg.validation.model_copy(update={"walk_forward": wf, "holdout": holdout})

    # Fast tiny architectures & 2 seeds on CPU.
    votes_cfg = cfg.models.votes.model_copy(
        update={
            "panel_dir": str(tmp_path / "panel"),
            "mlp": cfg.models.votes.mlp.model_copy(
                update={"window_days": 3, "hidden": 16, "layers": 1, "micro_batch": 16}
            ),
            "cnn1": cfg.models.votes.cnn1.model_copy(
                update={
                    "window_days": 8,
                    "channels": [4, 8],
                    "kernel": 3,
                    "pool": 2,
                    "spp_levels": [1, 2],
                    "row_order": cnn1_row_order,
                    "micro_batch": 8,
                }
            ),
            "polymarket": cfg.models.votes.polymarket.model_copy(
                update={"window_days": 3, "hidden": 16, "layers": 1, "micro_batch": 16}
            ),
            "transformer": cfg.models.votes.transformer.model_copy(
                update={
                    "window_days": 8,
                    "layers": 1,
                    "heads": 2,
                    "d": 16,
                    "conv_kernel": 3,
                    "micro_batch": 8,
                }
            ),
            "cnn2": cfg.models.votes.cnn2.model_copy(
                update={
                    "window_days": 3,
                    "channels": [4, 8],
                    "kernel": 3,
                    "pool": 2,
                    "spp_levels": [1, 2],
                    "vocab_top_k": 8,
                    "micro_batch": 8,
                }
            ),
        }
    )

    defaults = cfg.models.defaults.model_copy(
        update={
            "max_epochs": 2,
            "patience": 2,
            "seeds": 2,
            "gpu": None,
            "compile": "off",
            "val_frac": 0.15,
            "cal_frac": 0.15,
            "lr": 1e-2,
        }
    )
    slots_overrides = {
        k: {**v, "gpu": None, "seeds": 2, "max_epochs": 2, "patience": 2}
        for k, v in cfg.models.slots.items()
    }
    models_cfg = cfg.models.model_copy(
        update={"defaults": defaults, "slots": slots_overrides, "votes": votes_cfg}
    )
    new_cfg = cfg.model_copy(update={"validation": validation, "models": models_cfg})
    return Settings(
        profile=base.profile,
        config=new_cfg,
        secrets=base.secrets,
        config_hash=base.config_hash,
    )


def _make_synthetic_panel_and_targets(
    panel_dir: Path,
    *,
    n_days: int = 150,
    n_assets: int = 3,
) -> tuple[VotePanel, VoteTargets, list[datetime]]:
    rng = np.random.default_rng(123)
    start = datetime(2023, 1, 2, 23, 30, tzinfo=UTC)
    dates = [start + timedelta(days=i) for i in range(n_days)]
    asset_ids = [101 + i for i in range(n_assets)]
    asset_features = ["mom_5d", "vol_5d"]
    market_features = ["vix_level", "spy_ret"]
    families = {
        "mom_5d": "momentum",
        "vol_5d": "volatility",
        "vix_level": "macro",
        "spy_ret": "momentum",
    }

    raw_asset = rng.normal(
        0.0, 1.0, size=(n_days, n_assets, len(asset_features))
    ).astype(np.float32)
    adj_asset = raw_asset + rng.normal(0.0, 0.05, size=raw_asset.shape).astype(np.float32)
    raw_market = rng.normal(0.0, 1.0, size=(n_days, len(market_features))).astype(np.float32)
    adj_market = raw_market + rng.normal(0.0, 0.05, size=raw_market.shape).astype(np.float32)
    news_meta = rng.uniform(0.0, 1.0, size=(n_days, n_assets, 3)).astype(np.float32)

    export_vote_panel(
        panel_dir,
        dates=dates,
        asset_ids=asset_ids,
        asset_features=asset_features,
        market_features=market_features,
        feature_families=families,
        raw_asset=raw_asset,
        adj_asset=adj_asset,
        raw_market=raw_market,
        adj_market=adj_market,
        news_meta=news_meta,
    )
    panel = open_vote_panel(panel_dir)

    # Build equity + crypto targets for every day (label known 1 day after decision).
    asofs: list[datetime] = []
    day_indices: list[int] = []
    markets: list[str] = []
    decisions: list[date] = []
    knowns: list[date] = []
    ys: list[int] = []
    for di, dt in enumerate(dates):
        for mkt in ("equity", "crypto"):
            asofs.append(dt)
            day_indices.append(di)
            markets.append(mkt)
            decisions.append(dt.date())
            knowns.append((dt + timedelta(days=1)).date())
            ys.append(int((di + (0 if mkt == "equity" else 1)) % 3 - 1))

    targets = VoteTargets(
        asofs=asofs,
        day_indices=np.asarray(day_indices, dtype=np.int64),
        markets=markets,
        decision=np.asarray(decisions, dtype="datetime64[D]"),
        known=np.asarray(knowns, dtype="datetime64[D]"),
        y=np.asarray(ys, dtype=np.int64),
    )
    return panel, targets, dates


# ---------------------------------------------------------------- 1. Registration tests
def test_import_registers_all_five_vote_runners() -> None:
    clear_vote_runners()
    vote_job.register_all_vote_runners()
    for slot in ("mlp", "cnn1", "polymarket", "transformer", "cnn2"):
        runner = get_vote_runner(slot)
        assert callable(runner), f"runner for slot {slot!r} was not registered"


# ---------------------------------------------------------------- 2. History guard tests
def test_check_news_history_months_spans() -> None:
    assert vote_job.check_news_history_months([], 6.0) == (False, 0.0)
    d0 = datetime(2025, 1, 1, 15, 0, tzinfo=UTC)
    assert vote_job.check_news_history_months([d0], 6.0) == (False, 0.0)
    # Same day twice -> 1 distinct date -> (False, 0.0)
    assert vote_job.check_news_history_months([d0, d0 + timedelta(hours=2)], 6.0) == (False, 0.0)

    short_ok, short_m = vote_job.check_news_history_months(
        [d0, d0 + timedelta(days=90)], 6.0
    )
    assert not short_ok and 2.5 < short_m < 3.5

    long_ok, long_m = vote_job.check_news_history_months(
        [d0, d0 + timedelta(days=200)], 6.0
    )
    assert long_ok and long_m >= 6.0


@pytest.mark.parametrize("slot", ["transformer", "cnn2"])
def test_news_history_guard_refuses_short_history(tmp_path: Path, slot: str) -> None:
    settings = _make_fast_settings(tmp_path)
    panel_dir = tmp_path / "panel"
    panel, targets, dates = _make_synthetic_panel_and_targets(panel_dir)
    conn = _FakeConn(
        # Only 30 days of digests -> ~1 month < 6 months
        digests=[
            (dates[10], ["AAPL"], ["earnings", "beat"], 0.6, "other"),
            (dates[40], ["AAPL"], ["guidance", "cut"], -0.4, "other"),
        ],
        assets=[
            (101, "AAPL", "equity", "Information Technology"),
            (102, "MSFT", "equity", "Information Technology"),
            (103, "BTC/USD", "crypto", None),
        ],
    )
    with pytest.raises(RuntimeError, match="news history"):
        vote_job.fit_slot(
            conn,
            settings,
            slot,
            panel_dir=panel_dir,
            root=tmp_path / "models",
            allow_short_history=False,
            skip_resource_check=True,
            panel=panel,
            targets=targets,
        )


def test_polymarket_history_guard_refuses_short_history(tmp_path: Path) -> None:
    settings = _make_fast_settings(tmp_path)
    panel_dir = tmp_path / "panel"
    panel, targets, dates = _make_synthetic_panel_and_targets(panel_dir)
    # Empty polymarket_markets -> 0 months coverage < 6 months
    conn = _FakeConn()
    with pytest.raises(RuntimeError, match="polymarket history"):
        vote_job.fit_slot(
            conn,
            settings,
            "polymarket",
            panel_dir=panel_dir,
            root=tmp_path / "models",
            allow_short_history=False,
            skip_resource_check=True,
            panel=panel,
            targets=targets,
        )


# ---------------------------------------------------------------- 3. Resource guard test
def test_fit_slot_enforces_resource_blackout_guard(tmp_path: Path) -> None:
    settings = _make_fast_settings(tmp_path)
    panel_dir = tmp_path / "panel"
    panel, targets, _ = _make_synthetic_panel_and_targets(panel_dir)
    conn = _FakeConn()
    # 18:30 ET in December = 23:30 UTC -> inside evening train_blackout_et window.
    blackout_now = datetime(2026, 12, 4, 23, 30, tzinfo=UTC)
    with pytest.raises(ResourceError, match="blackout"):
        vote_job.fit_slot(
            conn,
            settings,
            "mlp",
            panel_dir=panel_dir,
            root=tmp_path / "models",
            now=blackout_now,
            skip_resource_check=False,
            panel=panel,
            targets=targets,
        )


# ---------------------------------------------------------------- 4. End-to-end fit + score
def test_end_to_end_mlp_fit_register_and_score_roundtrip(tmp_path: Path) -> None:
    settings = _make_fast_settings(tmp_path)
    panel_dir = tmp_path / "panel"
    models_root = tmp_path / "models"
    panel, targets, dates = _make_synthetic_panel_and_targets(panel_dir)
    conn = _FakeConn()

    summary = vote_job.fit_slot(
        conn,
        settings,
        "mlp",
        panel_dir=panel_dir,
        root=models_root,
        skip_resource_check=True,
        panel=panel,
        targets=targets,
    )

    assert summary["slot"] == "mlp"
    assert summary["model"] == "vote_mlp"
    assert summary["version"] == 1
    assert summary["n_folds"] >= 1
    assert summary["n_oof"] > 0
    assert len(conn.oof_votes) == summary["n_oof"]

    # Registered in model_registry, NEVER activated in model_activation!
    assert len(conn.registry_rows) == 1
    assert conn.registry_rows[0][0] == "vote_mlp"
    assert conn.registry_rows[0][1] == 1
    assert conn.activations == []

    # Check saved seed artifacts + artifact_meta.json
    mdir = Path(summary["model_dir"])
    assert (mdir / "artifact_meta.json").exists()
    assert (mdir / "seed_0" / "weights.pt").exists()
    assert (mdir / "seed_0" / "scaler.npz").exists()
    assert (mdir / "seed_1" / "weights.pt").exists()
    assert (mdir / "seed_1" / "calibration.json").exists()

    # Live scoring reloads artifacts and writes equity + crypto live votes summing to ~1.0.
    asof = dates[-1]
    n_live = vote_job.score_slot(
        conn,
        settings,
        "mlp",
        "vote_mlp",
        1,
        "run_test_mlp",
        asof,
        root=models_root,
        panel_dir=panel_dir,
    )
    assert n_live == 2
    assert len(conn.live_votes) == 2
    by_market = {row[4]: (row[5], row[6], row[7]) for row in conn.live_votes}
    assert set(by_market) == {"equity", "crypto"}
    for probs in by_market.values():
        assert abs(sum(probs) - 1.0) < 1e-5
        assert all(0.0 <= p <= 1.0 for p in probs)


def test_end_to_end_cnn1_correlation_and_cnn2_roundtrip(tmp_path: Path) -> None:
    # 1) CNN #1 with correlation row order & use_scaler=False (no scaler.npz)
    settings_cnn1 = _make_fast_settings(tmp_path, cnn1_row_order="correlation")
    panel_dir = tmp_path / "panel"
    models_root = tmp_path / "models"
    panel, targets, dates = _make_synthetic_panel_and_targets(panel_dir)
    conn1 = _FakeConn()

    sum1 = vote_job.fit_slot(
        conn1,
        settings_cnn1,
        "cnn1",
        panel_dir=panel_dir,
        root=models_root,
        skip_resource_check=True,
        panel=panel,
        targets=targets,
    )
    mdir1 = Path(sum1["model_dir"])
    assert (mdir1 / "row_perm.npy").exists()
    assert (mdir1 / "seed_0" / "scaler.npz").exists()  # channel-0-only scaling via return_dict=True
    assert conn1.activations == []

    n_live1 = vote_job.score_slot(
        conn1,
        settings_cnn1,
        "cnn1",
        "vote_cnn1",
        1,
        "run_test_cnn1",
        dates[-1],
        root=models_root,
        panel_dir=panel_dir,
    )
    assert n_live1 == 2
    assert {r[4] for r in conn1.live_votes} == {"equity", "crypto"}
    for r in conn1.live_votes:
        assert abs((r[5] + r[6] + r[7]) - 1.0) < 1e-5

    # 2) CNN #2 with allow_short_history=True -> vocab.json saved + live score roundtrip
    digests = [
        (
            dt,
            ["AAPL", "BTC"] if i % 2 == 0 else ["MSFT"],
            ["earnings", "beat", "growth"] if i % 2 == 0 else ["guidance", "cut", "margin"],
            0.5 if i % 2 == 0 else -0.5,
            "other",
        )
        for i, dt in enumerate(dates)
    ]
    conn2 = _FakeConn(
        digests=digests,
        assets=[
            (101, "AAPL", "equity", "Information Technology"),
            (102, "MSFT", "equity", "Information Technology"),
            (103, "BTC/USD", "crypto", None),
        ],
    )
    sum2 = vote_job.fit_slot(
        conn2,
        settings_cnn1,
        "cnn2",
        panel_dir=panel_dir,
        root=models_root,
        allow_short_history=True,
        skip_resource_check=True,
        panel=panel,
        targets=targets,
    )
    mdir2 = Path(sum2["model_dir"])
    assert (mdir2 / "vocab.json").exists()
    assert conn2.activations == []

    n_live2 = vote_job.score_slot(
        conn2,
        settings_cnn1,
        "cnn2",
        "vote_cnn2",
        1,
        "run_test_cnn2",
        dates[-1],
        root=models_root,
        panel_dir=panel_dir,
    )
    assert n_live2 == 2
    assert {r[4] for r in conn2.live_votes} == {"equity", "crypto"}
    for r in conn2.live_votes:
        assert abs((r[5] + r[6] + r[7]) - 1.0) < 1e-5


def test_score_vote_slot_dispatches_via_registered_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _make_fast_settings(tmp_path)
    panel_dir = tmp_path / "panel"
    models_root = tmp_path / "models"
    panel, targets, dates = _make_synthetic_panel_and_targets(panel_dir)
    conn = _FakeConn()

    vote_job.fit_slot(
        conn,
        settings,
        "mlp",
        panel_dir=panel_dir,
        root=models_root,
        skip_resource_check=True,
        panel=panel,
        targets=targets,
    )
    monkeypatch.setattr("qt.models.registry.MODELS_DIR", models_root)
    vote_job.register_all_vote_runners()

    written = score_vote_slot(conn, settings, "mlp", "vote_mlp", 1, "run_dispatch", dates[-1])
    assert written == 2
    assert {r[4] for r in conn.live_votes} == {"equity", "crypto"}


def test_end_to_end_transformer_and_polymarket_roundtrip(tmp_path: Path) -> None:
    settings = _make_fast_settings(tmp_path)
    panel_dir = tmp_path / "panel"
    models_root = tmp_path / "models"
    panel, targets, dates = _make_synthetic_panel_and_targets(panel_dir)

    # 1) Transformer with two LLM versions in article_digest -> pins active LLM (v2) only.
    digests = [
        (dt, ["AAPL"], ["earnings", "beat"], 0.6, "other", "llm_news", 1)
        for dt in dates
    ] + [
        (dt, ["MSFT"], ["guidance", "raise"], 0.4, "other", "llm_news", 2)
        for dt in dates
    ]
    conn_t = _FakeConn(
        digests=digests,
        active_slots={"llm": ("llm_news", 2)},
    )
    sum_t = vote_job.fit_slot(
        conn_t,
        settings,
        "transformer",
        panel_dir=panel_dir,
        root=models_root,
        allow_short_history=True,
        skip_resource_check=True,
        panel=panel,
        targets=targets,
    )
    mdir_t = Path(sum_t["model_dir"])
    meta_t = json.loads((mdir_t / "artifact_meta.json").read_text(encoding="utf-8"))
    assert meta_t["llm_model"] == "llm_news" and meta_t["llm_version"] == 2
    kw_vocab = json.loads((mdir_t / "keyword_vocab.json").read_text(encoding="utf-8"))
    assert set(kw_vocab) == {"guidance", "raise"}  # v1 keywords excluded!
    assert conn_t.activations == []

    n_live_t = vote_job.score_slot(
        conn_t,
        settings,
        "transformer",
        "vote_transformer",
        1,
        "run_test_transformer",
        dates[-1],
        root=models_root,
        panel_dir=panel_dir,
    )
    assert n_live_t == 2
    assert {r[4] for r in conn_t.live_votes} == {"equity", "crypto"}
    for r in conn_t.live_votes:
        assert abs((r[5] + r[6] + r[7]) - 1.0) < 1e-5
    # Live digest query must include both min_asof (>=) and max_asof (<=) bounds.
    live_sql, _ = conn_t.digest_queries[-1]
    assert "a.released_at >= %s" in live_sql and "a.released_at <= %s" in live_sql

    # 2) Polymarket roundtrip with synthetic active contract + ticks.
    first_bucket = sorted(settings.config.collect.polymarket.buckets)[0]
    conn_p = _FakeConn(
        poly_markets=[
            (
                "mkt_1",
                first_bucket,
                "tok_yes_1",
                dates[0] - timedelta(days=5),
                dates[-1] + timedelta(days=30),
                None,
                500_000.0,
            )
        ],
        poly_ticks=[
            ("tok_yes_1", dt - timedelta(hours=1), 0.4 + 0.002 * i, dt - timedelta(hours=1))
            for i, dt in enumerate(dates)
        ],
    )
    sum_p = vote_job.fit_slot(
        conn_p,
        settings,
        "polymarket",
        panel_dir=panel_dir,
        root=models_root,
        allow_short_history=True,
        skip_resource_check=True,
        panel=panel,
        targets=targets,
    )
    assert sum_p["model"] == "vote_polymarket" and sum_p["version"] == 1
    assert conn_p.activations == []

    n_live_p = vote_job.score_slot(
        conn_p,
        settings,
        "polymarket",
        "vote_polymarket",
        1,
        "run_test_poly",
        dates[-1],
        root=models_root,
        panel_dir=panel_dir,
    )
    assert n_live_p == 2
    assert {r[4] for r in conn_p.live_votes} == {"equity", "crypto"}
    for r in conn_p.live_votes:
        assert abs((r[5] + r[6] + r[7]) - 1.0) < 1e-5


def test_holdout_excluded_from_history_guards_and_final_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _make_fast_settings(tmp_path)
    panel_dir = tmp_path / "panel"
    models_root = tmp_path / "models"
    # 300 days starting 2023-01-02: pre-holdout is only ~4.5 months (< 6), holdout adds ~5.5 months.
    panel, targets, dates = _make_synthetic_panel_and_targets(panel_dir, n_days=300)

    # Digests span 9+ months total, but ONLY ~4 months before holdout.start (2023-05-16).
    conn_news = _FakeConn(
        digests=[
            (dates[5], ["AAPL"], ["earnings"], 0.5, "other", "llm_news", 1),
            (dates[100], ["AAPL"], ["guidance"], -0.2, "other", "llm_news", 1),
            (dates[280], ["AAPL"], ["holdout_only"], 0.9, "other", "llm_news", 1),
        ],
    )
    with pytest.raises(RuntimeError, match="news history"):
        vote_job.fit_slot(
            conn_news,
            settings,
            "transformer",
            panel_dir=panel_dir,
            root=models_root,
            allow_short_history=False,
            skip_resource_check=True,
            panel=panel,
            targets=targets,
        )

    # Polymarket ticks span 9+ months total, but ONLY ~4 months before holdout.start.
    first_bucket = sorted(settings.config.collect.polymarket.buckets)[0]
    conn_poly = _FakeConn(
        poly_markets=[
            (
                "mkt_h",
                first_bucket,
                "tok_h",
                dates[0] - timedelta(days=5),
                dates[-1] + timedelta(days=30),
                None,
                100_000.0,
            )
        ],
        poly_ticks=[
            ("tok_h", dates[5], 0.5, dates[5]),
            ("tok_h", dates[100], 0.55, dates[100]),
            ("tok_h", dates[280], 0.65, dates[280]),
        ],
    )
    with pytest.raises(RuntimeError, match="polymarket history"):
        vote_job.fit_slot(
            conn_poly,
            settings,
            "polymarket",
            panel_dir=panel_dir,
            root=models_root,
            allow_short_history=False,
            skip_resource_check=True,
            panel=panel,
            targets=targets,
        )

    # Verify rows with decision < holdout.start and known >= holdout.start are excluded.
    holdout_start = np.datetime64(settings.config.validation.holdout.start, "D")
    # Make multi-day labels (known = decision + 5 days) so boundary rows straddle holdout.start.
    long_known = targets.decision + np.timedelta64(5, "D")
    straddle_targets = VoteTargets(
        asofs=targets.asofs,
        day_indices=targets.day_indices,
        markets=targets.markets,
        decision=targets.decision,
        known=long_known,
        y=targets.y,
    )
    seen_train_indices: list[np.ndarray] = []
    orig_inner_split = vote_job.inner_split

    def _spy_inner_split(dec: Any, known: Any, train_idx: np.ndarray, *args: Any, **kwargs: Any):
        seen_train_indices.append(np.asarray(train_idx, dtype=np.int64))
        return orig_inner_split(dec, known, train_idx, *args, **kwargs)

    monkeypatch.setattr(vote_job, "inner_split", _spy_inner_split)
    conn_mlp = _FakeConn()
    vote_job.fit_slot(
        conn_mlp,
        settings,
        "mlp",
        panel_dir=panel_dir,
        root=models_root,
        skip_resource_check=True,
        panel=panel,
        targets=straddle_targets,
    )
    final_train_idx = seen_train_indices[-1]
    assert np.all(straddle_targets.decision[final_train_idx] < holdout_start)
    assert np.all(straddle_targets.known[final_train_idx] < holdout_start)


# ---------------------------------------------------------------- 5. CLI parser tests
def test_cli_parser_options() -> None:
    parser = vote_job.build_parser()
    args = parser.parse_args(
        [
            "--slot",
            "cnn2",
            "--build-panel",
            "--fit",
            "--score",
            "--allow-short-history",
            "--panel-dir",
            "/tmp/custom_panel",
            "--asof",
            "2026-01-15T23:30:00+00:00",
            "--run-id",
            "run_123",
            "--version",
            "4",
        ]
    )
    assert args.slot == "cnn2"
    assert args.build_panel is True
    assert args.fit is True
    assert args.score is True
    assert args.allow_short_history is True
    assert args.panel_dir == Path("/tmp/custom_panel")
    assert args.asof == datetime(2026, 1, 15, 23, 30, tzinfo=UTC)
    assert args.run_id == "run_123"
    assert args.version == 4

    with pytest.raises(SystemExit):
        parser.parse_args(["--slot", "invalid_slot", "--fit"])
