"""Cross-platform pathlib helpers for Portfolio Manager v2."""

from __future__ import annotations

from pathlib import Path

V2_ROOT = Path(__file__).resolve().parent.parent
PORTFOLIO_MANAGER_ROOT = V2_ROOT.parent
MONOREPO_ROOT = PORTFOLIO_MANAGER_ROOT.parent

CONFIGS_DIR = V2_ROOT / "configs"
CONTRACTS_DIR = V2_ROOT / "contracts"
DATA_DIR = V2_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_CLEAN_DIR = DATA_DIR / "clean"
DATA_FEATURES_DIR = DATA_DIR / "features"
DATA_LABELS_DIR = DATA_DIR / "labels"
MODELS_DIR = V2_ROOT / "models"
REPORTS_DIR = V2_ROOT / "reports"
TESTS_DIR = V2_ROOT / "tests"
FAKE_DATA_DIR = TESTS_DIR / "fake_data"

DATA_GATE_PATH = REPORTS_DIR / "data_gate.json"
WAITING_FOR_DOM_PATH = REPORTS_DIR / "waiting-for-dom.md"
STATUS_PATH = REPORTS_DIR / "status.md"


def resolve_env_file() -> Path | None:
    """Locate .env at v2 root, portfolio_manager root, or monorepo root."""
    for candidate in (V2_ROOT / ".env", PORTFOLIO_MANAGER_ROOT / ".env", MONOREPO_ROOT / ".env"):
        if candidate.is_file():
            return candidate
    return None


def ensure_data_dirs() -> None:
    """Create standard data/raw, clean, features, labels directories."""
    for d in (DATA_RAW_DIR, DATA_CLEAN_DIR, DATA_FEATURES_DIR, DATA_LABELS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
