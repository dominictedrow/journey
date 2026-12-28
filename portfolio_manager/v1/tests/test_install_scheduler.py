"""Phase 12: Windows Task Scheduler branch of scripts/install_scheduler.py (schtasks mocked)."""

import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from qt.common.paths import REPO_ROOT

_spec = importlib.util.spec_from_file_location(
    "install_scheduler", REPO_ROOT / "scripts" / "install_scheduler.py"
)
inst = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(inst)
NS = {"t": inst.TASK_NS}


def test_task_xml_has_spec_settings(settings):
    cfg = settings.config.app.service.windows
    pyw = Path("C:/env/pythonw.exe")
    root = ET.fromstring(inst.task_xml(cfg, pyw, "PC\\dom"))
    get = lambda p: root.find(p, NS).text  # noqa: E731
    assert get("t:Triggers/t:LogonTrigger/t:UserId") == "PC\\dom"
    assert get("t:Triggers/t:LogonTrigger/t:Delay") == f"PT{cfg.logon_delay_min}M"
    assert (
        get("t:Triggers/t:TimeTrigger/t:Repetition/t:Interval") == f"PT{cfg.restart_interval_min}M"
    )
    assert root.find("t:Triggers/t:TimeTrigger/t:Repetition/t:Duration", NS) is None  # forever
    assert get("t:Principals/t:Principal/t:LogonType") == "InteractiveToken"
    assert get("t:Settings/t:MultipleInstancesPolicy") == "IgnoreNew"
    assert get("t:Settings/t:ExecutionTimeLimit") == "PT0S"
    assert get("t:Settings/t:RestartOnFailure/t:Count") == str(cfg.restart_count)
    assert get("t:Actions/t:Exec/t:Command") == str(pyw)
    assert get("t:Actions/t:Exec/t:Arguments") == "-m qt.orchestrator.scheduler --profile paper"
    assert get("t:Actions/t:Exec/t:WorkingDirectory") == str(inst.REPO)


def test_install_calls_schtasks_create_then_run(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(inst, "windows_cfg", lambda: settings.config.app.service.windows)
    monkeypatch.setattr(inst, "pythonw", lambda: tmp_path / "pythonw.exe")
    monkeypatch.setattr(inst, "_user", lambda: "PC\\dom")
    calls = []

    def fake(*args):
        if args[0] == "/Create":  # file must be readable UTF-16 XML while schtasks runs
            text = Path(args[2]).read_text(encoding="utf-16")
            ET.fromstring(text.split("\n", 1)[1])
        calls.append(args[0])
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(inst, "_schtasks", fake)
    assert inst.install_windows(dry_run=False) == 0
    assert calls == ["/Create", "/Run"]


def test_pythonw_missing_fails_clearly(tmp_path):
    with pytest.raises(SystemExit, match="pythonw.exe not found"):
        inst.pythonw(tmp_path / "python.exe")
