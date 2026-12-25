from __future__ import annotations

import pytest
from pydantic import ValidationError

from qt.common.config import ExecutionCfg


def test_execution_loads(settings) -> None:
    e = settings.config.execution
    assert e.schedule_et.place == "09:45"
    assert e.schedule_et.fills_every_min == 5
    assert e.entry_limit_atr == 0.25
    assert e.max_order_nav_frac == 0.10
    assert e.qty_tolerance == 1e-6
    assert e.report.dir == "reports/slippage"


def _raw(settings) -> dict:
    return settings.config.execution.model_dump()


def test_unknown_key_rejected(settings) -> None:
    d = _raw(settings)
    d["bogus"] = 1
    with pytest.raises(ValidationError):
        ExecutionCfg.model_validate(d)


def test_bad_time_rejected(settings) -> None:
    d = _raw(settings)
    d["schedule_et"]["place"] = "9:45pm"
    with pytest.raises(ValidationError):
        ExecutionCfg.model_validate(d)
