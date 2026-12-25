"""Cross-platform & GEMINI.md hard-rule guard across all day_trader source and scripts."""

from __future__ import annotations

import re

from dt.common.config import ALPACA_PAPER_BASE_URL, EXECUTION_MODE_LOCKED, load_settings
from dt.common.paths import DT_ROOT, visible_files

SRC = DT_ROOT / "src"
SCRIPTS = DT_ROOT / "scripts"
BAD_PATTERNS = [
    (re.compile(r"""["'](/Users|/Volumes|/home|/tmp|/var|/etc)/"""), "hard-coded POSIX path"),
    (re.compile(r"\bos\.path\."), "os.path usage (use pathlib)"),
    (re.compile(r"""["'][A-Za-z]:\\\\"""), "hard-coded Windows path"),
]


def test_no_hardcoded_paths_or_os_path():
    problems: list[str] = []
    for root in (SRC, SCRIPTS):
        for py in (p for p in root.rglob("*.py") if not p.name.startswith("._")):
            for lineno, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
                for rx, reason in BAD_PATTERNS:
                    if rx.search(line):
                        problems.append(f"{py.relative_to(DT_ROOT)}:{lineno}: {reason}")
    assert not problems, "\n".join(problems)


def test_no_shell_scripts_in_day_trader():
    shells = [
        p.name
        for p in visible_files(SCRIPTS, "*")
        if p.suffix in {".sh", ".bash", ".zsh", ".bat", ".ps1"}
    ]
    assert not shells


def test_paper_only_constants_and_yaml_configs_locked():
    settings = load_settings()
    assert EXECUTION_MODE_LOCKED == "PAPER_SIM_ONLY"
    assert ALPACA_PAPER_BASE_URL == "https://paper-api.alpaca.markets"
    assert settings.risk_exec.paper_lock.execution_mode == "PAPER_SIM_ONLY"
    assert settings.risk_exec.paper_lock.alpaca_paper_url == "https://paper-api.alpaca.markets"
    assert settings.risk_exec.paper_lock.required_key_prefix == "PK"
    assert settings.risk_exec.paper_lock.required_account_prefix == "PA"
