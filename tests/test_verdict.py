"""D-029 as code: the rule that decides which contrasts count, tested on hand-built rows."""

from __future__ import annotations

import pandas as pd

from skin_tone_labels.verdict import (
    MOVES,
    NOT_ESTABLISHED,
    SUGGESTIVE,
    replication_table,
)

METRICS = ("balanced_accuracy", "macro_auc")


def _contrast(backbone: str, point: float, *, clears: bool) -> dict[str, object]:
    row: dict[str, object] = {
        "backbone": backbone,
        "label_a": "fst_self",
        "label_b": "fst_derm_modal",
        "n_dark_a": 247,
        "n_dark_b": 80,
    }
    for metric in ("accuracy", *METRICS):
        for suffix in ("", "_shared"):
            row[f"{metric}{suffix}"] = point
            row[f"{metric}{suffix}_low"] = point - 0.05 if clears else point - 0.5
            row[f"{metric}{suffix}_high"] = point + 0.05 if clears else point + 0.5
            row[f"{metric}{suffix}_moves"] = clears
            row[f"{metric}{suffix}_p_holm"] = 0.01 if clears else 0.6
            row[f"{metric}{suffix}_moves_holm"] = clears
    return row


def _sensitivity(point: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"backbone": b, "label_a": "fst_self", "label_b": "fst_derm_modal", "space": s}
            | {m: point for m in METRICS}
            for b in ("clip-vit-b32", "dinov2-small", "resnet50")
            for s in ("all classes", "shared")
        ]
    )


def _status(contrasts: list[dict[str, object]], sensitivity: pd.DataFrame) -> str:
    table = replication_table(pd.DataFrame(contrasts), sensitivity)
    return table[table["metric"] == "balanced_accuracy"]["status"].iloc[0]


def test_replicated_on_both_working_backbones_moves_the_verdict() -> None:
    rows = [
        _contrast("clip-vit-b32", -0.2, clears=True),
        _contrast("dinov2-small", -0.15, clears=True),
        _contrast("resnet50", -0.05, clears=False),
    ]
    assert _status(rows, _sensitivity(-0.1)) == MOVES


def test_one_working_backbone_is_only_suggestive() -> None:
    rows = [
        _contrast("clip-vit-b32", -0.2, clears=True),
        _contrast("dinov2-small", -0.05, clears=False),
        _contrast("resnet50", -0.05, clears=False),
    ]
    assert _status(rows, _sensitivity(-0.1)) == SUGGESTIVE


def test_a_sign_flip_on_the_control_blocks_the_claim() -> None:
    rows = [
        _contrast("clip-vit-b32", -0.2, clears=True),
        _contrast("dinov2-small", -0.15, clears=True),
        _contrast("resnet50", +0.05, clears=False),
    ]
    assert _status(rows, _sensitivity(-0.1)) == SUGGESTIVE


def test_a_sign_flip_without_duplicates_blocks_the_claim() -> None:
    rows = [
        _contrast("clip-vit-b32", -0.2, clears=True),
        _contrast("dinov2-small", -0.15, clears=True),
        _contrast("resnet50", -0.05, clears=False),
    ]
    sens = _sensitivity(-0.1)
    sens.loc[0, "balanced_accuracy"] = +0.01
    assert _status(rows, sens) == SUGGESTIVE


def test_nothing_clearing_is_not_established() -> None:
    rows = [_contrast(b, -0.1, clears=False) for b in ("clip-vit-b32", "dinov2-small", "resnet50")]
    assert _status(rows, _sensitivity(-0.1)) == NOT_ESTABLISHED
