"""Pytest configuration for Portfolio Manager v2.

Isolates ``src.lock.DATA_GATE_PATH`` to an unsigned temporary gate during unit
tests so:
  1. Unit tests can never accidentally trigger real-data or GPU training even
     after ``reports/data_gate.json`` is signed in Wave 3.
  2. All Wave 1 ``DataGateLockedError`` lock-enforcement unit tests remain
     deterministic regardless of whether ``reports/data_gate.json`` is currently
     signed on disk.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

# Enforce strictly CPU-only execution across all pytest suites so unit tests never touch GPUs.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import pytest

import src.lock as lock_mod
from src.lock import REQUIRED_DATASETS


@pytest.fixture(scope="session")
def unsigned_default_gate_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    gate_dir = tmp_path_factory.mktemp("unsigned_gate")
    gate_file = gate_dir / "data_gate.json"
    payload = {
        "schema_version": 1,
        "signed_by": None,
        "signed_date": None,
        "datasets": {
            ds: {"status": "PASS", "row_count": 100}
            for ds in REQUIRED_DATASETS
        },
    }
    gate_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return gate_file


@pytest.fixture(autouse=True)
def _isolate_default_data_gate(
    monkeypatch: pytest.MonkeyPatch,
    unsigned_default_gate_path: Path,
) -> None:
    monkeypatch.setattr(lock_mod, "DATA_GATE_PATH", unsigned_default_gate_path)
