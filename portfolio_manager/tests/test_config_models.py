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


def test_news_model_blocks(settings) -> None:
    m = settings.config.models
    assert m.tokenizer.vocab == 32000 and m.tokenizer.special[0] == "<pad>"
    s = m.svm
    assert (s.label_sigma, s.keep_p, s.keep_top, s.min_labeled) == (1.5, 0.5, 20, 2000)
    assert (m.llm.layers, m.llm.heads, m.llm.d, m.llm.context) == (24, 8, 512, "hybrid")
    assert len(m.llm.events) == 11 and m.llm.event_8k_items["2.02"] == "earnings"


@pytest.mark.parametrize("patch", [
    {"event_8k_items": {"2.02": "not_an_event"}},
    {"event_keywords": {"bogus": ["x"]}},
    {"events": ["earnings", "guidance"]},  # no "other"
    {"d": 500},  # not divisible by 8 heads
])
def test_llm_cfg_rejects(settings, patch) -> None:
    from qt.common.config import LlmCfg

    with pytest.raises(ValidationError):
        LlmCfg.model_validate({**settings.config.models.llm.model_dump(), **patch})
