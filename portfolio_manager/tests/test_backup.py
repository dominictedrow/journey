from contextlib import contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from qt.db import backup
from qt.db.conn import connect


@pytest.mark.db
@pytest.mark.slow
def test_backup_roundtrip(settings, db, backup_db_name, tmp_path):
    with connect(settings, "primary", db) as c:
        aid = c.execute(
            "INSERT INTO assets (ticker, asset_class) VALUES ('BTC', 'crypto') RETURNING asset_id"
        ).fetchone()[0]
        t = datetime(2026, 11, 24, tzinfo=UTC)
        for i in range(3):
            c.execute(
                "INSERT INTO raw_prices (asset_id, ts, close, source, released_at) "
                "VALUES (%s, %s + make_interval(days => %s), 1, 'alpaca', %s)",
                (aid, t, i, t),
            )

    # Pre-existing old dumps to exercise pruning.
    for d in range(1, 10):
        (tmp_path / f"qt_202611{d:02d}.dump").write_bytes(b"old")

    res = backup.run_backup(
        settings,
        src_db=db,
        dst_db=backup_db_name,
        dump_dir=tmp_path,
        now=datetime(2026, 11, 26, 2, 0, tzinfo=UTC),  # 21:00 ET on the 25th
    )
    assert res.ok, res.mismatches
    assert res.row_counts["raw_prices"] == 3 and res.row_counts["assets"] == 1
    assert res.dump_file.exists() and res.dump_bytes > 0
    kept = sorted(p.name for p in tmp_path.glob("qt_*.dump"))
    assert len(kept) == settings.config.backup.keep_dumps and kept[-1] == "qt_20261125.dump"

    with connect(settings, "backup", backup_db_name) as b:
        assert b.execute("SELECT count(*) FROM raw_prices").fetchone()[0] == 3
        hts = {
            r[0]
            for r in b.execute(
                "SELECT hypertable_name FROM timescaledb_information.hypertables"
            ).fetchall()
        }
        assert hts == {
            "raw_prices",
            "features",
            "predictions",
            "labels",
            "raw_crypto_l2",
            "raw_polymarket_ticks",
        }


@pytest.mark.db
@pytest.mark.slow
def test_rows_written_during_the_dump_are_not_a_mismatch(settings, db, backup_db_name, tmp_path,
                                                         monkeypatch):  # fmt: skip
    """A write that commits while pg_dump runs (S22: the 8-K backfill) is in neither side."""
    real = backup.dump

    def dump_while_writing(*a, **k):
        with connect(settings, "primary", db) as w:  # another session, committed
            w.execute("INSERT INTO assets (ticker, asset_class) VALUES ('LATE', 'equity')")
        return real(*a, **k)

    monkeypatch.setattr(backup, "dump", dump_while_writing)
    res = backup.run_backup(settings, src_db=db, dst_db=backup_db_name, dump_dir=tmp_path,
                            now=datetime(2026, 11, 26, 2, 0, tzinfo=UTC))  # fmt: skip
    assert res.ok, res.mismatches
    assert res.row_counts["assets"] == 0


@pytest.mark.db
@pytest.mark.slow
def test_refuses_same_cluster(settings, db, tmp_path, monkeypatch):
    # Point "backup" at the primary port: the system_identifier guard must stop the drop.
    same = settings.config.db.model_copy(update={"backup_port": settings.config.db.port})
    cfg = settings.config.model_copy(update={"db": same})
    secrets = settings.secrets.model_copy(update={"backup_database_url": None})
    bad = type(settings)(settings.profile, cfg, secrets, settings.config_hash)
    if secrets.postgres_password is None:
        pytest.skip("needs POSTGRES_PASSWORD")
    dump_file = tmp_path / "x.dump"
    dump_file.write_bytes(b"")
    with pytest.raises(backup.BackupError, match="SAME Postgres cluster"):
        backup.restore(bad, dump_file, db)
    with connect(settings, "primary", db) as c:  # primary DB untouched
        assert c.execute("SELECT 1 FROM schema_migrations LIMIT 1").fetchone()


def test_prune_ignores_appledouble(tmp_path):
    for d in range(1, 4):
        (tmp_path / f"qt_202611{d:02d}.dump").write_bytes(b"x")
    (tmp_path / "._qt_20261101.dump").write_bytes(b"x")
    doomed = backup.prune(tmp_path, keep=2)
    assert [p.name for p in doomed] == ["qt_20261101.dump"]


@pytest.mark.parametrize("push_enabled", [False, True])
def test_backup_ok_push_is_gated(settings, tmp_path, monkeypatch, push_enabled):
    pushed: list[tuple[object, ...]] = []
    alerts_cfg = settings.config.app.alerts.model_copy(update={"backup_ok_push": push_enabled})
    app_cfg = settings.config.app.model_copy(update={"alerts": alerts_cfg})
    cfg = settings.config.model_copy(update={"app": app_cfg})
    patched_settings = type(settings)(settings.profile, cfg, settings.secrets, settings.config_hash)

    fake_res = backup.BackupResult(
        dump_file=tmp_path / "qt_20261125.dump",
        dump_bytes=2_500_000,
        row_counts={"assets": 10},
    )

    @contextmanager
    def fake_run_context(stage, s, connect):
        yield SimpleNamespace(run_id="20261125T2100Z-backup-abcd", status="ok", note=None)

    monkeypatch.setattr("qt.common.runs.run_context", fake_run_context)
    monkeypatch.setattr(backup, "run_backup", lambda s: fake_res)
    monkeypatch.setattr(backup, "_record", lambda *a, **k: None)
    monkeypatch.setattr(backup.alerts, "alert", lambda *a, **k: pushed.append(a) or True)

    assert backup.backup_job(patched_settings, connect=lambda: None) is True
    assert len(pushed) == (1 if push_enabled else 0)
    if push_enabled:
        assert pushed[0][0] == "info" and pushed[0][1] == "backup_ok"


def test_connect_retry_recovers_from_transient_operational_error(settings, monkeypatch):
    import psycopg

    calls = 0
    slept: list[float] = []

    def fake_connect(s, target="primary", dbname=None):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise psycopg.OperationalError("connection timeout expired")
        return "ok-conn"

    monkeypatch.setattr(backup.dbconn, "connect", fake_connect)
    conn = backup._connect_retry(
        settings, "primary", "qt_test", retries=3, backoff_s=0.5, sleep=slept.append
    )
    assert conn == "ok-conn"
    assert calls == 3
    assert slept == [0.5, 1.0]

    calls = 0
    with pytest.raises(psycopg.OperationalError, match="connection timeout"):
        backup._connect_retry(
            settings, "primary", "qt_test", retries=1, backoff_s=0.1, sleep=lambda _: None
        )
    assert calls == 2
