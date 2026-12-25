"""Idempotent SQL migration runner for the isolated ``dt`` PostgreSQL schema."""

from __future__ import annotations

from pathlib import Path

import psycopg

from dt.common.paths import MIGRATIONS_DIR, visible_files
from dt.db.conn import connect


def list_migration_files(migrations_dir: Path | None = None) -> list[Path]:
    """Return sorted migration SQL files skipping macOS AppleDouble artifacts."""
    mdir = migrations_dir or MIGRATIONS_DIR
    return visible_files(mdir, "*.sql")


def apply_migrations(
    conn: psycopg.Connection,
    migrations_dir: Path | None = None,
    *,
    commit: bool = True,
) -> list[str]:
    """Apply all unapplied SQL migrations in order and return newly applied filenames.

    Set ``commit=False`` when running inside a test transaction that will be rolled back.
    """
    files = list_migration_files(migrations_dir)
    applied_now: list[str] = []

    with conn.cursor() as cur:
        cur.execute("CREATE SCHEMA IF NOT EXISTS dt")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS dt.schema_migrations (
                version    text        PRIMARY KEY,
                applied_at timestamptz NOT NULL DEFAULT now()
            )
            """
        )
        cur.execute("SELECT version FROM dt.schema_migrations")
        already_applied = {row[0] for row in cur.fetchall()}

        for sql_path in files:
            version = sql_path.name
            if version in already_applied:
                continue
            sql_text = sql_path.read_text(encoding="utf-8")
            cur.execute(sql_text)
            cur.execute(
                "INSERT INTO dt.schema_migrations (version) VALUES (%s) ON CONFLICT DO NOTHING",
                (version,),
            )
            applied_now.append(version)

    if commit:
        conn.commit()
    return applied_now


def main() -> None:
    """CLI entrypoint: ``python -m dt.db.migrate``."""
    with connect(read_only=False) as conn:
        applied = apply_migrations(conn, commit=True)
    if applied:
        print(f"Applied dt migrations: {', '.join(applied)}")
    else:
        print("dt schema already up to date.")


if __name__ == "__main__":
    main()
