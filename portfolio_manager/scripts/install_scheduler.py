"""Install the collector scheduler as a login service (component doc section 7).

macOS: writes ``~/Library/LaunchAgents/com.qt.scheduler.plist`` (RunAtLoad, KeepAlive, logs to
``logs/``) and loads it with ``launchctl bootstrap``. Windows: registers the Task Scheduler task
``service.windows.task_name`` (component doc 12 section 5) running ``pythonw.exe`` from the conda
env that runs this installer.

    uv run python scripts/install_scheduler.py              # install + load (replaces old one)
    uv run python scripts/install_scheduler.py --dry-run    # print the plist only
    uv run python scripts/install_scheduler.py --uninstall
    uv run python scripts/install_scheduler.py --status
"""

from __future__ import annotations

import argparse
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LABEL = "com.qt.scheduler"


def venv_python() -> Path:
    env = os.environ.get("UV_PROJECT_ENVIRONMENT")
    venv = Path(env).expanduser() if env else Path.home() / ".venvs" / "quant_trader"
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        raise SystemExit(f"venv python not found at {py}; run `uv sync` first")
    return py


def _path_env() -> str:
    dirs = []
    for tool in ("docker", "uv", "git"):  # backup shells out to docker compose
        found = shutil.which(tool)
        if found:
            dirs.append(str(Path(found).parent))
    dirs += ["/usr/local/bin", "/opt/homebrew/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"]
    return os.pathsep.join(dict.fromkeys(dirs))


def service_log_dir() -> Path:
    """launchd's own stdout/stderr files. Kept off the repo drive: launchd can't open files on an
    external (exFAT) volume when it spawns the job and fails with EX_CONFIG (78). The app's
    real logs still go to ``logs/`` via QT_HOME."""
    return Path.home() / "Library" / "Logs" / "quant_trader"


CAFFEINATE = Path("/usr/bin/caffeinate")


def program(py: Path) -> list[str]:
    """The scheduler, wrapped in ``caffeinate -is`` so the Mac doesn't idle-sleep (-i), or sleep
    at all on AC power (-s), while it runs: sleep stops the news loop and the 5-day gate (D-030).
    caffeinate exits when its child does, so KeepAlive still restarts a crash. Closing the lid
    still sleeps the Mac unless it's in clamshell mode with an external display."""
    cmd = [str(py), "-m", "qt.orchestrator.scheduler"]
    return [str(CAFFEINATE), "-is", *cmd] if CAFFEINATE.exists() else cmd


def plist(py: Path) -> dict:
    logs = service_log_dir()
    return {
        "Label": LABEL,
        "ProgramArguments": program(py),
        "WorkingDirectory": str(Path.home()),
        "EnvironmentVariables": {
            "QT_PROFILE": "paper",
            "QT_HOME": str(REPO),
            "PATH": _path_env(),
            "PYTHONUNBUFFERED": "1",
        },
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 30,  # launchd waits this long between crash restarts
        "ProcessType": "Background",
        "StandardOutPath": str(logs / "scheduler.out.log"),
        "StandardErrorPath": str(logs / "scheduler.err.log"),
    }


def agent_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def _launchctl(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True, check=check)


def _domain() -> str:
    return f"gui/{os.getuid()}"


def _wait_unloaded(timeout_s: float = 30.0) -> bool:
    """bootout returns before the old process has exited; bootstrapping during that window
    fails with "5: Input/output error". Wait until launchd no longer knows the label."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _launchctl("print", f"{_domain()}/{LABEL}", check=False).returncode != 0:
            return True
        time.sleep(0.5)
    return False


def install_macos(dry_run: bool) -> int:
    data = plistlib.dumps(plist(venv_python())).decode()
    if dry_run:
        print(data)
        return 0
    p = agent_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    service_log_dir().mkdir(parents=True, exist_ok=True)
    _launchctl("bootout", f"{_domain()}/{LABEL}", check=False)  # replace a running copy
    if not _wait_unloaded():
        print(f"{LABEL} did not unload within 30 s; not reinstalling", file=sys.stderr)
        return 1
    p.write_text(data, encoding="utf-8")
    r = _launchctl("bootstrap", _domain(), str(p), check=False)
    if r.returncode != 0:
        print(f"launchctl bootstrap failed: {r.stderr.strip()}", file=sys.stderr)
        return 1
    print(f"installed and loaded {p}")
    return 0


def uninstall_macos() -> int:
    _launchctl("bootout", f"{_domain()}/{LABEL}", check=False)
    p = agent_path()
    if p.exists():
        p.unlink()
    print(f"unloaded {LABEL}; removed {p}")
    return 0


def status_macos() -> int:
    r = _launchctl("print", f"{_domain()}/{LABEL}", check=False)
    if r.returncode != 0:
        print(f"{LABEL} is not loaded")
        return 1
    keep = ("state =", "pid =", "last exit code", "runs =")
    print("\n".join(ln.strip() for ln in r.stdout.splitlines() if ln.strip().startswith(keep)))
    return 0


# ---------------------------------------------------------------- Windows (Task Scheduler)
TASK_NS = "http://schemas.microsoft.com/windows/2004/02/mit/task"


def windows_cfg():
    from qt.common import config

    return config.load(profile="paper").config.app.service.windows


def pythonw(exe: Path | None = None) -> Path:
    """pythonw.exe next to the interpreter running this script (no console, so no window)."""
    py = Path(exe or sys.executable)
    pw = py.with_name("pythonw.exe")
    if not pw.exists():
        raise SystemExit(f"pythonw.exe not found next to {py}")
    return pw


def _user() -> str:
    dom, user = os.environ.get("USERDOMAIN"), os.environ.get("USERNAME")
    if not user:
        raise SystemExit("USERNAME is not set; can't build the logon trigger")
    return f"{dom}\\{user}" if dom else user


def task_xml(cfg, pyw: Path, user: str) -> str:
    """The task definition. Built with ElementTree, so no value is spliced into markup."""
    ET.register_namespace("", TASK_NS)

    def sub(parent: ET.Element, tag: str, text: str | None = None, **attrs: str) -> ET.Element:
        e = ET.SubElement(parent, f"{{{TASK_NS}}}{tag}", attrs)
        if text is not None:
            e.text = text
        return e

    task = ET.Element(f"{{{TASK_NS}}}Task", {"version": "1.4"})
    sub(sub(task, "RegistrationInfo"), "Description", "quant_trader collector scheduler (paper)")
    triggers = sub(task, "Triggers")
    trig = sub(triggers, "LogonTrigger")
    sub(trig, "Enabled", "true")
    sub(trig, "UserId", user)
    sub(trig, "Delay", f"PT{cfg.logon_delay_min}M")
    # Watchdog: a time trigger from install, re-firing every interval forever. IgnoreNew makes
    # it a no-op while the scheduler runs and relaunches it if killed. RestartOnFailure covers
    # only launch failures; a logon trigger's repetition only starts at a real sign-in (S12).
    wd = sub(triggers, "TimeTrigger")
    sub(wd, "StartBoundary", datetime.now().replace(microsecond=0).isoformat())
    sub(wd, "Enabled", "true")
    sub(sub(wd, "Repetition"), "Interval", f"PT{cfg.restart_interval_min}M")
    pr = sub(sub(task, "Principals"), "Principal", id="Author")
    sub(pr, "UserId", user)
    sub(pr, "LogonType", "InteractiveToken")
    sub(pr, "RunLevel", "LeastPrivilege")
    st = sub(task, "Settings")
    for tag, val in (
        ("MultipleInstancesPolicy", "IgnoreNew"),
        ("DisallowStartIfOnBatteries", "false"),
        ("StopIfGoingOnBatteries", "false"),
        ("AllowHardTerminate", "true"),
        ("StartWhenAvailable", "true"),
        ("RunOnlyIfNetworkAvailable", "false"),
        ("AllowStartOnDemand", "true"),
        ("Enabled", "true"),
        ("Hidden", "false"),
        ("RunOnlyIfIdle", "false"),
        ("WakeToRun", "false"),
        ("ExecutionTimeLimit", "PT0S"),
        ("Priority", "7"),
    ):
        sub(st, tag, val)
    rof = sub(st, "RestartOnFailure")
    sub(rof, "Interval", f"PT{cfg.restart_interval_min}M")
    sub(rof, "Count", str(cfg.restart_count))
    ex = sub(sub(task, "Actions", Context="Author"), "Exec")
    sub(ex, "Command", str(pyw))
    sub(ex, "Arguments", "-m qt.orchestrator.scheduler --profile paper")
    sub(ex, "WorkingDirectory", str(REPO))
    return ET.tostring(task, encoding="unicode", xml_declaration=False)


def _schtasks(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["schtasks", *args], capture_output=True, text=True, check=False)


def install_windows(dry_run: bool) -> int:
    cfg = windows_cfg()
    xml = task_xml(cfg, pythonw(), _user())
    if dry_run:
        print(xml)
        return 0
    with tempfile.TemporaryDirectory() as d:  # schtasks wants UTF-16 for /XML
        f = Path(d) / "task.xml"
        f.write_text('<?xml version="1.0" encoding="UTF-16"?>\n' + xml, encoding="utf-16")
        r = _schtasks("/Create", "/XML", str(f), "/TN", cfg.task_name, "/F")
    if r.returncode != 0:
        print(f"schtasks /Create failed: {(r.stderr or r.stdout).strip()}", file=sys.stderr)
        return 1
    r = _schtasks("/Run", "/TN", cfg.task_name)  # start now, don't wait for the next sign-in
    print(
        f"installed {cfg.task_name}"
        + ("" if r.returncode == 0 else " (start failed; runs at logon)")
    )
    return 0


def uninstall_windows() -> int:
    name = windows_cfg().task_name
    _schtasks("/End", "/TN", name)
    r = _schtasks("/Delete", "/TN", name, "/F")
    print(f"removed {name}" if r.returncode == 0 else f"{name} was not installed")
    return 0


def status_windows() -> int:
    name = windows_cfg().task_name
    r = _schtasks("/Query", "/TN", name, "/V", "/FO", "LIST")
    if r.returncode != 0:
        print(f"{name} is not installed")
        return 1
    keep = ("Status:", "Last Run Time:", "Last Result:", "Next Run Time:")
    print("\n".join(ln.strip() for ln in r.stdout.splitlines() if ln.strip().startswith(keep)))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Install the qt collector scheduler service.")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--uninstall", action="store_true")
    g.add_argument("--status", action="store_true")
    args = ap.parse_args(argv)

    if sys.platform == "darwin":
        if args.uninstall:
            return uninstall_macos()
        if args.status:
            return status_macos()
        return install_macos(args.dry_run)
    if os.name == "nt":
        if args.uninstall:
            return uninstall_windows()
        if args.status:
            return status_windows()
        return install_windows(args.dry_run)
    raise NotImplementedError(f"unsupported platform {sys.platform}")


if __name__ == "__main__":
    sys.exit(main())
