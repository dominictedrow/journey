"""Model registry (component doc 07 §7, D-069).

A version is a row in ``model_registry`` (append-only, like ``label_registry``) plus a folder
``models/<name>/<version>/`` holding ``meta.json`` (config, metrics, git SHA, pins) and whatever
weight/scaler files the trainer writes. The active version per slot is the newest
``model_activation`` row (insert-only, latest wins). No torch import here: the live path uses it.
"""

from __future__ import annotations

import json
from pathlib import Path

import psycopg

from qt.common.paths import REPO_ROOT
from qt.common.runs import git_sha

MODELS_DIR = REPO_ROOT / "models"


def model_dir(name: str, version: int, root: Path | None = None) -> Path:
    return (root or MODELS_DIR) / name / str(version)


def register(conn: psycopg.Connection, name: str, version: int, slot: str, config: dict,
             pins: dict, metrics: dict | None = None,
             root: Path | None = None) -> Path:  # fmt: skip
    """Register (name, version) and write its meta.json. Re-registering the same definition is a
    no-op; a different config or pin set under the same version is refused (bump the version)."""
    row = conn.execute("SELECT slot, config, pins FROM model_registry WHERE name = %s AND "
                       "version = %s", (name, version)).fetchone()  # fmt: skip
    if row is not None:
        if (row[0], row[1], row[2]) != (slot, config, pins):
            raise RuntimeError(f"model {name} v{version} already registered with a different "
                               "definition: bump the version")  # fmt: skip
    else:
        conn.execute(
            "INSERT INTO model_registry (name, version, slot, git_sha, config, metrics, pins) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
            (name, version, slot, git_sha(), json.dumps(config),
             None if metrics is None else json.dumps(metrics), json.dumps(pins)),
        )  # fmt: skip
    d = model_dir(name, version, root)
    d.mkdir(parents=True, exist_ok=True)
    meta = {"name": name, "version": version, "slot": slot, "config": config, "pins": pins,
            "metrics": metrics}  # fmt: skip
    (d / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return d


def activate(conn: psycopg.Connection, slot: str, name: str, version: int, note: str = "") -> None:
    """Make (name, version) the active model of ``slot`` (a new activation row)."""
    row = conn.execute("SELECT slot FROM model_registry WHERE name = %s AND version = %s",
                       (name, version)).fetchone()  # fmt: skip
    if row is None:
        raise RuntimeError(f"model {name} v{version} is not registered")
    if row[0] != slot:
        raise RuntimeError(f"model {name} v{version} belongs to slot {row[0]}, not {slot}")
    conn.execute("INSERT INTO model_activation (slot, name, version, note) VALUES (%s, %s, %s, %s)",
                 (slot, name, version, note or None))  # fmt: skip


def active(conn: psycopg.Connection, slot: str) -> tuple[str, int] | None:
    """The active (name, version) of ``slot``, or None if never activated."""
    row = conn.execute("SELECT name, version FROM model_activation WHERE slot = %s "
                       "ORDER BY id DESC LIMIT 1", (slot,)).fetchone()  # fmt: skip
    return None if row is None or row[0] is None else (row[0], int(row[1]))


def pins_of(conn: psycopg.Connection, name: str, version: int) -> dict:
    row = conn.execute("SELECT pins FROM model_registry WHERE name = %s AND version = %s",
                       (name, version)).fetchone()  # fmt: skip
    if row is None:
        raise RuntimeError(f"model {name} v{version} is not registered")
    return row[0]


def check_pins(pins: dict, available: dict) -> None:
    """Refuse to run a model whose pinned ``{feature: version}`` set isn't what the live features
    provide (a missing feature or a different version)."""
    bad = {f: (v, available.get(f)) for f, v in pins.items() if available.get(f) != v}
    if bad:
        raise RuntimeError(f"feature pins don't match the live feature set: {bad}")
