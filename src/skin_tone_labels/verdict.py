"""D-029 as code: which label-pair contrasts count as moving the fairness verdict.

The rule was fixed before the regenerated results existed, and it lives here, not in prose,
so the write-up and the app cannot apply it differently. A contrast **moves the verdict** only
if, on the four-way-complete sample:

(a) its interval clears zero in both the all-class and the shared label space (D-026),
(b) it survives Holm in both spaces,
(c) (a) and (b) hold on **both** working backbones, CLIP and DINOv2,
(d) its point estimate has the same sign on ResNet-50 (the noise-floor control, D-021), and
    the same sign on every backbone after removing duplicate-feature cases (D-025).

Meeting (a)-(b) on exactly one working backbone is "suggestive, not replicated".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .fairness import HOLM_METRICS, contrast_path
from .load import data_dir

WORKING = ("clip-vit-b32", "dinov2-small")
CONTROL = "resnet50"
BACKBONES = (*WORKING, CONTROL)

MOVES = "moves the verdict"
SUGGESTIVE = "suggestive, not replicated"
NOT_ESTABLISHED = "not established"


def passes_a_b(row: pd.Series, metric: str) -> bool:
    return bool(
        row[f"{metric}_moves"]
        and row[f"{metric}_shared_moves"]
        and row[f"{metric}_moves_holm"]
        and row[f"{metric}_shared_moves_holm"]
    )


def load_contrasts(root: Path | None = None) -> pd.DataFrame:
    frames = []
    for backbone in BACKBONES:
        path = contrast_path(backbone, root=root)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing; run: python -m skin_tone_labels.fairness "
                f"--backbone {backbone} --sample complete"
            )
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True)


def load_sensitivity(root: Path | None = None) -> pd.DataFrame:
    path = (data_dir() if root is None else root) / "sensitivity_duplicates.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run scripts/sensitivity_duplicates.py")
    return pd.read_parquet(path)


def replication_table(contrasts: pd.DataFrame, sensitivity: pd.DataFrame) -> pd.DataFrame:
    """One row per (label pair, metric): the D-029 status and the evidence behind it."""
    rows = []
    pairs = contrasts[["label_a", "label_b"]].drop_duplicates().itertuples(index=False)
    for label_a, label_b in pairs:
        pair = contrasts[(contrasts["label_a"] == label_a) & (contrasts["label_b"] == label_b)]
        by_backbone = {row["backbone"]: row for _, row in pair.iterrows()}
        sens = sensitivity[(sensitivity["label_a"] == label_a) & (sensitivity["label_b"] == label_b)]
        for metric in HOLM_METRICS:
            passing = [b for b in WORKING if b in by_backbone and passes_a_b(by_backbone[b], metric)]
            signs = {b: np.sign(by_backbone[b][metric]) for b in BACKBONES if b in by_backbone}
            reference = signs.get(WORKING[0], 0.0)
            same_sign_control = signs.get(CONTROL, 0.0) == reference and reference != 0
            sens_signs = set(np.sign(sens[metric].dropna()))
            same_sign_dedup = sens_signs == {reference} if reference != 0 else False
            agree_working = len({signs.get(b) for b in WORKING}) == 1

            if len(passing) == 2 and agree_working and same_sign_control and same_sign_dedup:
                status = MOVES
            elif len(passing) >= 1:
                status = SUGGESTIVE
            else:
                status = NOT_ESTABLISHED

            row = {
                "label_a": label_a,
                "label_b": label_b,
                "metric": metric,
                "status": status,
                "passes_on": ", ".join(passing) or "-",
                "same_sign_control": same_sign_control,
                "same_sign_without_duplicates": same_sign_dedup,
                "n_dark_a": int(pair["n_dark_a"].iloc[0]),
                "n_dark_b": int(pair["n_dark_b"].iloc[0]),
            }
            for backbone, r in by_backbone.items():
                row[f"{backbone}"] = r[metric]
                row[f"{backbone}_low"] = r[f"{metric}_low"]
                row[f"{backbone}_high"] = r[f"{metric}_high"]
                row[f"{backbone}_p_holm"] = r[f"{metric}_p_holm"]
                row[f"{backbone}_shared_p_holm"] = r[f"{metric}_shared_p_holm"]
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    table = replication_table(load_contrasts(), load_sensitivity())
    pd.set_option("display.width", 200)
    for _, row in table.iterrows():
        cells = "  ".join(
            f"{b.split('-')[0]} {row[b]:+.3f} [{row[f'{b}_low']:+.3f},{row[f'{b}_high']:+.3f}] "
            f"pH {row[f'{b}_p_holm']:.3f}/{row[f'{b}_shared_p_holm']:.3f}"
            for b in BACKBONES
        )
        print(f"{row['label_a']:15s} vs {row['label_b']:15s} {row['metric']:17s} "
              f"dark n {row['n_dark_a']}/{row['n_dark_b']}  -> {row['status'].upper()}")
        print(f"    {cells}")
    table.to_parquet(data_dir() / "verdict.parquet", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
