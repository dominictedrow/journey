"""Hard training lock for Portfolio Manager v2.

Every real-data training script MUST call ``require_data_gate()`` as its first action.
Training is strictly blocked unless ``reports/data_gate.json`` lists EVERY required
dataset with ``status == "PASS"`` AND includes Dom's explicit signature
(``signed_by`` and ``signed_date``). Smoke tests on fake data use a separate path
and MUST stay on CPU while the gate is unsigned.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from src.paths import DATA_GATE_PATH

REQUIRED_DATASETS: tuple[str, ...] = (
    "stock_and_etf_candles",
    "crypto_candles",
    "commodity_candles",
    "news",
    "relevance_labels",
    "fomc_and_us_macro",
    "foreign_rates_and_gdp",
    "sentiment_positioning_move",
    "etf_positioning",
    "earnings",
    "sp500_membership_and_sectors",
    "order_books",
    "labels",
)


class DataGateLockedError(RuntimeError):
    """Raised when real-data training or GPU execution is attempted before the data gate is signed."""


def load_data_gate(gate_path: Path | None = None) -> dict[str, Any]:
    path = Path(gate_path) if gate_path is not None else DATA_GATE_PATH
    if not path.is_file():
        raise DataGateLockedError(f"Data gate file missing: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DataGateLockedError(f"Failed to parse data gate JSON at {path}: {exc}") from exc


def is_gate_signed(gate_path: Path | None = None) -> bool:
    try:
        require_data_gate(gate_path=gate_path)
        return True
    except DataGateLockedError:
        return False


def require_data_gate(gate_path: Path | None = None) -> dict[str, Any]:
    """Verify every required dataset passed and Dom signed reports/data_gate.json.

    Raises ``DataGateLockedError`` if anything is missing, failed, pending, or unsigned.
    """
    data = load_data_gate(gate_path=gate_path)

    signed_by = str(data.get("signed_by") or "").strip()
    signed_date = str(data.get("signed_date") or "").strip()
    if not signed_by or not signed_date:
        raise DataGateLockedError(
            "Data gate is UNSIGNED. Real-data training is locked until Dom approves and signs "
            "reports/data_gate.json (signed_by + signed_date)."
        )

    datasets = data.get("datasets")
    if not isinstance(datasets, dict):
        raise DataGateLockedError("Data gate JSON is missing a valid 'datasets' mapping.")

    failures: list[str] = []
    for ds in REQUIRED_DATASETS:
        entry = datasets.get(ds)
        if not isinstance(entry, dict):
            failures.append(f"{ds}: MISSING")
            continue
        status = str(entry.get("status") or "").upper()
        if status != "PASS":
            failures.append(f"{ds}: {status or 'UNSET'}")

    if failures:
        raise DataGateLockedError(
            "Data gate has non-passing required datasets — real-data training blocked: "
            + ", ".join(failures)
        )

    return data


def enforce_cpu_when_locked(device: str = "cpu", gate_path: Path | None = None) -> str:
    """Prevent GPU usage prior to data gate sign-off."""
    requested = str(device).lower()
    if requested != "cpu" and not is_gate_signed(gate_path=gate_path):
        raise DataGateLockedError(
            f"GPU device '{device}' requested while data gate is unsigned. "
            "Graphics cards must remain unused until Dom signs reports/data_gate.json."
        )
    if not is_gate_signed(gate_path=gate_path):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    return requested
