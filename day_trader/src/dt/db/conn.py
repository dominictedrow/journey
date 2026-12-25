"""PostgreSQL / TimescaleDB connection helpers for day_trader."""

from __future__ import annotations

from urllib.parse import quote_plus

import psycopg

from dt.common.config import DtSettings, load_settings


def build_conninfo(
    settings: DtSettings | None = None,
    *,
    use_backup: bool = False,
) -> str:
    """Build a psycopg libpq connection string from DtSettings."""
    cfg = settings or load_settings()
    db = cfg.data.db
    port = db.backup_port if use_backup else db.port
    user = cfg.secrets.postgres_user
    pw = (
        cfg.secrets.postgres_password.get_secret_value()
        if cfg.secrets.postgres_password is not None
        else None
    )

    if pw is None and cfg.secrets.database_url is not None and not use_backup:
        base_url = cfg.secrets.database_url.get_secret_value()
        sep = "&" if "?" in base_url else "?"
        if "connect_timeout=" in base_url:
            return base_url
        return f"{base_url}{sep}connect_timeout={db.connect_timeout_s}"

    auth = f"{quote_plus(user)}:{quote_plus(pw)}" if pw else quote_plus(user)
    return (
        f"postgresql://{auth}@{db.host}:{port}/{db.name}"
        f"?connect_timeout={db.connect_timeout_s}"
    )


def connect(
    settings: DtSettings | None = None,
    *,
    read_only: bool = False,
    autocommit: bool = False,
    use_backup: bool = False,
) -> psycopg.Connection:
    """Open a psycopg connection to the local TimescaleDB instance.

    When ``read_only=True``, sets session characteristics to READ ONLY so queries
    against ``portfolio_manager``'s ``public.*`` tables cannot mutate state.
    """
    conninfo = build_conninfo(settings=settings, use_backup=use_backup)
    conn = psycopg.connect(conninfo, autocommit=autocommit)
    if read_only:
        with conn.cursor() as cur:
            cur.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
        if not autocommit:
            conn.commit()
    return conn


def connect_readonly(
    settings: DtSettings | None = None,
    *,
    use_backup: bool = False,
) -> psycopg.Connection:
    """Open a strictly read-only connection for PIT queries into ``public.*``."""
    return connect(settings=settings, read_only=True, autocommit=False, use_backup=use_backup)


def is_db_reachable(settings: DtSettings | None = None) -> bool:
    """Return True if TimescaleDB responds to a lightweight SELECT 1."""
    try:
        with connect(settings=settings, read_only=True) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                row = cur.fetchone()
                return bool(row and row[0] == 1)
    except Exception:
        return False
