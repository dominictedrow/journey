"""Tests for the hard training lock (W1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.lock import (
    REQUIRED_DATASETS,
    DataGateLockedError,
    enforce_cpu_when_locked,
    is_gate_signed,
    load_data_gate,
    require_data_gate,
)
from src.paths import DATA_GATE_PATH


def _make_gate(all_pass: bool = True, signed_by: str | None = "Dom", signed_date: str | None = "2026-12-27") -> dict:
    return {
        "schema_version": 1,
        "signed_by": signed_by,
        "signed_date": signed_date,
        "datasets": {
            ds: {"status": "PASS" if all_pass else "PENDING", "row_count": 100}
            for ds in REQUIRED_DATASETS
        },
    }


def test_default_repo_gate_blocks_training() -> None:
    assert not is_gate_signed()
    with pytest.raises(DataGateLockedError):
        require_data_gate()


def test_unsigned_gate_blocked_even_when_all_pass(tmp_path: Path) -> None:
    p = tmp_path / "data_gate.json"
    p.write_text(json.dumps(_make_gate(all_pass=True, signed_by=None, signed_date=None)), encoding="utf-8")
    with pytest.raises(DataGateLockedError, match="UNSIGNED"):
        require_data_gate(p)


def test_signed_gate_blocked_if_any_dataset_not_pass(tmp_path: Path) -> None:
    gate = _make_gate(all_pass=True)
    gate["datasets"]["earnings"]["status"] = "FAIL"
    p = tmp_path / "data_gate.json"
    p.write_text(json.dumps(gate), encoding="utf-8")
    with pytest.raises(DataGateLockedError, match="earnings"):
        require_data_gate(p)


def test_signed_gate_blocked_if_dataset_missing(tmp_path: Path) -> None:
    gate = _make_gate(all_pass=True)
    del gate["datasets"]["labels"]
    p = tmp_path / "data_gate.json"
    p.write_text(json.dumps(gate), encoding="utf-8")
    with pytest.raises(DataGateLockedError, match="labels"):
        require_data_gate(p)


def test_fully_passed_and_signed_gate_unlocks(tmp_path: Path) -> None:
    p = tmp_path / "data_gate.json"
    p.write_text(json.dumps(_make_gate(all_pass=True)), encoding="utf-8")
    res = require_data_gate(p)
    assert res["signed_by"] == "Dom"
    assert is_gate_signed(p)


def test_gpu_blocked_while_gate_unsigned(tmp_path: Path) -> None:
    p = tmp_path / "data_gate.json"
    p.write_text(json.dumps(_make_gate(all_pass=True, signed_by=None)), encoding="utf-8")
    assert enforce_cpu_when_locked("cpu", p) == "cpu"
    with pytest.raises(DataGateLockedError):
        enforce_cpu_when_locked("cuda", p)


def test_live_repo_data_gate_file_schema_valid() -> None:
    gate = load_data_gate(DATA_GATE_PATH)
    assert isinstance(gate.get("datasets"), dict)
    for ds in REQUIRED_DATASETS:
        assert ds in gate["datasets"]
        assert str(gate["datasets"][ds].get("status", "")).upper() == "PASS"
