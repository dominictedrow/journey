"""Phase 12: scripts/verify_setup.py checks against fakes (no real DB, task or powercfg)."""

import importlib.util
from types import SimpleNamespace

from pydantic import SecretStr

from qt.common.paths import REPO_ROOT

_spec = importlib.util.spec_from_file_location(
    "verify_setup", REPO_ROOT / "scripts" / "verify_setup.py"
)
vs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vs)


def _settings(**secrets):
    vals = {k: SecretStr("x") for k in vs.REQUIRED_KEYS} | {"alpaca_api_key_id": SecretStr("PKabc")}
    vals |= secrets

    class S(SimpleNamespace):
        def has(self, name):
            v = getattr(self, name, None)
            return bool(v and v.get_secret_value())

    return SimpleNamespace(
        secrets=S(**vals), config=SimpleNamespace(db=SimpleNamespace(connect_timeout_s=5))
    )


def test_keys():
    assert vs.check_keys(_settings(fred_api_key=None))[0] == "FAIL"
    assert vs.check_keys(_settings(alpaca_api_key_id=SecretStr("AKlive")))[0] == "FAIL"
    assert vs.check_keys(_settings())[0] == "WARN"  # finnhub blank
    assert vs.check_keys(_settings(finnhub_api_key=SecretStr("f")))[0] == "PASS"
    msg = vs.check_keys(_settings(fred_api_key=None, sosovalue_api_key=SecretStr("SECRETVAL")))[1]
    assert "SECRETVAL" not in msg


def test_localhost_url_warns():
    s = _settings(database_url=SecretStr("postgresql://qt:pw@localhost:5432/qt"))
    status, msg = vs.check_db_urls(s)
    assert status == "WARN" and "pw" not in msg
    assert vs.check_db_urls(_settings())[0] == "PASS"


def test_db_down_fails():
    def down(*_a, **_k):
        raise OSError("refused")

    assert vs.check_db(_settings(), connect=down) == ("FAIL", "primary unreachable: OSError")


def test_task_status(settings):
    def fake(out, rc=0):
        return lambda *a, **k: SimpleNamespace(returncode=rc, stdout=out)

    assert vs.check_task(settings, fake("Status:  Running\n"))[0] == "PASS"
    assert vs.check_task(settings, fake("Status:  Ready\n"))[0] == "FAIL"
    assert vs.check_task(settings, fake("", rc=1))[0] == "WARN"
