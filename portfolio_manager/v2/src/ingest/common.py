"""Shared HTTP rate-limiting, resume state, .env loading, and disk guard for Wave 1 downloaders."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

from src.paths import (
    DATA_DIR,
    MONOREPO_ROOT,
    PORTFOLIO_MANAGER_ROOT,
    V2_ROOT,
    WAITING_FOR_DOM_PATH,
)

MAX_SINGLE_DOWNLOAD_GB = 20.0
MIN_FREE_DISK_GB = 50.0


def load_v2_env() -> None:
    """Load layered secrets (monorepo root -> portfolio_manager -> v2) without printing values."""
    merged: dict[str, str | None] = {}
    for candidate in (MONOREPO_ROOT / ".env", PORTFOLIO_MANAGER_ROOT / ".env", V2_ROOT / ".env"):
        if candidate.is_file():
            merged.update(dotenv_values(candidate))
    for k, v in merged.items():
        if v is not None and k not in os.environ:
            os.environ[k] = v


def get_env_key(name: str) -> str | None:
    load_v2_env()
    val = os.environ.get(name, "").strip()
    return val if val else None


def check_disk_budget(estimated_gb: float, data_dir: Path | None = None) -> tuple[bool, float, str]:
    """Check whether downloading estimated_gb stays within 20 GB single-task cap and >= 50 GB free."""
    target = data_dir or DATA_DIR
    target.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target).free / (1024**3)
    if estimated_gb > MAX_SINGLE_DOWNLOAD_GB:
        return False, free_gb, f"Estimated size {estimated_gb:.2f} GB exceeds {MAX_SINGLE_DOWNLOAD_GB:.0f} GB cap"
    if free_gb - estimated_gb < MIN_FREE_DISK_GB:
        return (
            False,
            free_gb,
            f"Projected free disk {free_gb - estimated_gb:.2f} GB falls below {MIN_FREE_DISK_GB:.0f} GB floor",
        )
    return True, free_gb, "OK"


def log_waiting_for_dom(task_id: str, message: str) -> None:
    """Append an action item to reports/waiting-for-dom.md safely."""
    WAITING_FOR_DOM_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = f"- **[{task_id}]** {message}\n"
    existing = WAITING_FOR_DOM_PATH.read_text(encoding="utf-8") if WAITING_FOR_DOM_PATH.is_file() else ""
    if line not in existing:
        with WAITING_FOR_DOM_PATH.open("a", encoding="utf-8") as fh:
            fh.write(line)


class ResumeState:
    """Simple JSON checkpoint file so any downloader resumes cleanly after interruption."""

    def __init__(self, state_path: Path) -> None:
        self.path = Path(state_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"completed": [], "cursors": {}, "meta": {}}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return {"completed": [], "cursors": {}, "meta": {}}

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    def is_done(self, item: str) -> bool:
        return item in self.data.get("completed", [])

    def mark_done(self, item: str) -> None:
        comp = self.data.setdefault("completed", [])
        if item not in comp:
            comp.append(item)
            self.save()


class RateLimitedClient:
    """Minimal thread-safe rate-limited HTTP client with exponential backoff and Retry-After."""

    def __init__(
        self,
        *,
        rps: float = 2.0,
        timeout: float = 30.0,
        max_retries: int = 4,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.min_interval = 1.0 / max(rps, 0.05)
        self.max_retries = max_retries
        self._lock = threading.Lock()
        self._last_ts = 0.0
        self._client = httpx.Client(timeout=timeout, headers=headers or {}, follow_redirects=True)

    def _throttle(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self.min_interval - (now - self._last_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_ts = time.monotonic()

    def get(self, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> httpx.Response:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                resp = self._client.get(url, params=params, headers=headers)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    retry_after = resp.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else (1.5 * (2**attempt))
                    time.sleep(min(delay, 30.0))
                    continue
                return resp
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(min(1.5 * (2**attempt), 20.0))
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Exhausted retries for {url}")

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "RateLimitedClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
