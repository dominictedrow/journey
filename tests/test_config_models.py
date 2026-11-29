from __future__ import annotations

import pytest
from pydantic import ValidationError

from qt.common.config import SLOT_NAMES, ConfigError, ModelsCfg


def test_models_loads(settings) -> None:
    m = settings.config.models
    assert set(m.slots) == set(SLOT_NAMES)
    assert m.resources.ram_cap_gb == 4
    assert m.resources.train_blackout_et == ["18:00", "19:45"]
    assert m.news.quota_per_day == 150


def test_for_slot_merges_overrides(settings) -> None:
    m = settings.config.models
    s = m.for_slot("llm")
    assert s.kind == "llm" and s.seeds == 1 and s.lr == m.defaults.lr
    assert m.for_slot("svm").calibration == "none"


def test_vote_and_meta(settings) -> None:
    m = settings.config.models
    for n in ("mlp", "cnn1", "cnn2", "transformer", "polymarket"):
        s = m.for_slot(n)
        assert (s.kind, s.seeds, s.calibration) == ("vote", 3, "temperature")
    meta = m.for_slot("meta")
    assert meta.seeds == 3 and meta.calibration == "isotonic" and meta.split == "none"


def test_both_gpus_used(settings) -> None:
    assert {settings.config.models.for_slot(n).gpu for n in SLOT_NAMES} == {0, 1}


def test_unknown_slot_rejected(settings) -> None:
    with pytest.raises(ConfigError):
        settings.config.models.for_slot("bogus")


def _raw(settings) -> dict:
    return settings.config.models.model_dump()


def test_unknown_override_key_rejected(settings) -> None:
    d = _raw(settings)
    d["slots"]["mlp"]["bogus"] = 1
    with pytest.raises(ValidationError):
        ModelsCfg.model_validate(d)


def test_bad_enum_rejected(settings) -> None:
    d = _raw(settings)
    d["slots"]["mlp"]["calibration"] = "platt"
    with pytest.raises(ValidationError):
        ModelsCfg.model_validate(d)


def test_slot_set_must_match(settings) -> None:
    d = _raw(settings)
    del d["slots"]["svm"]
    with pytest.raises(ValidationError):
        ModelsCfg.model_validate(d)
