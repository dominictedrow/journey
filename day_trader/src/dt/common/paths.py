"""Package-relative paths using pathlib only (cross-platform rule)."""

from __future__ import annotations

import os
from pathlib import Path


def _find_root() -> Path:
    override = os.environ.get("DT_HOME")
    if override:
        return Path(override).resolve()
    # day_trader/src/dt/common/paths.py -> parents[3] is day_trader/
    return Path(__file__).resolve().parents[3]


def _find_monorepo_root(pkg_root: Path) -> Path:
    for candidate in (pkg_root, *pkg_root.parents):
        if (candidate / "docker-compose.yml").exists():
            return candidate
    for candidate in (pkg_root, *pkg_root.parents):
        if (candidate / ".env").exists():
            return candidate
    return pkg_root


DT_ROOT: Path = _find_root()
MONOREPO_ROOT: Path = _find_monorepo_root(DT_ROOT)
CONFIG_DIR: Path = DT_ROOT / "configs"
ROOT_ENV_FILE: Path = MONOREPO_ROOT / ".env"
LOCAL_ENV_FILE: Path = DT_ROOT / ".env"
ENV_FILE: Path = LOCAL_ENV_FILE if LOCAL_ENV_FILE.exists() else ROOT_ENV_FILE
MIGRATIONS_DIR: Path = DT_ROOT / "src" / "dt" / "db" / "migrations"


def dt_path(rel: str | Path) -> Path:
    """Resolve a relative path against ``DT_ROOT``."""
    p = Path(rel)
    return p if p.is_absolute() else DT_ROOT / p


def visible_files(directory: Path, pattern: str) -> list[Path]:
    """Sorted glob skipping macOS AppleDouble files (``._*``)."""
    return sorted(p for p in directory.glob(pattern) if not p.name.startswith("._"))
