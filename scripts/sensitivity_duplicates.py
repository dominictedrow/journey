"""S05 sensitivity: the headline contrast without cases whose features duplicate another case.

The S05 audit found 5 groups of cases (11 in all) with byte-identical image sets, hence
identical pooled features, split across folds (D-025). The probe has seen the exact feature
vector of each such test case during training. The split is fixed (D-019), so instead of
regrouping, this re-scores the paired contrasts with those cases removed from the audit.

    conda run --no-capture-output -n ceo_stim python scripts/sensitivity_duplicates.py
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from skin_tone_labels.fairness import (
    METRICS,
    TONE_LABELS,
    audit_frame,
    bootstrap_gap_contrast,
    ends,
    format_interval,
    shared_classes,
)
from skin_tone_labels.features import feature_columns, load_features
from skin_tone_labels.harmonize import harmonize
from skin_tone_labels.load import data_dir

BACKBONES = ("clip-vit-b32", "dinov2-small", "resnet50")


def duplicate_feature_cases(backbone: str) -> set[str]:
    """Every case whose pooled feature vector is identical to another case's."""
    features = load_features(backbone)
    columns = feature_columns(features)
    key = pd.util.hash_pandas_object(features[columns].round(5), index=False)
    key.index = features["case_id"].astype(str).to_numpy()
    counts = key.map(key.value_counts())
    return set(key.index[counts.to_numpy() > 1])


def main() -> int:
    tidy = harmonize()
    rows = []
    for backbone in BACKBONES:
        drop = duplicate_feature_cases(backbone)
        audit = audit_frame(backbone, sample="complete", tidy=tidy)
        keep = ~audit.frame["case_id"].astype(str).isin(drop).to_numpy()
        trimmed = replace(
            audit,
            frame=audit.frame[keep],
            truth_index=audit.truth_index[keep],
            predicted_index=audit.predicted_index[keep],
            probabilities=audit.probabilities[keep],
        )
        print(f"--- {backbone}: {len(drop)} duplicate-feature cases overall, "
              f"{int((~keep).sum())} in the complete sample, n {len(audit.frame)} -> {len(trimmed.frame)}")
        for index, label_a in enumerate(TONE_LABELS):
            for label_b in TONE_LABELS[index + 1 :]:
                la, da = ends(trimmed, label_a)
                lb, db = ends(trimmed, label_b)
                shared = shared_classes(trimmed, la, da, lb, db)
                for space, classes in (("all classes", None), ("shared", shared)):
                    c = bootstrap_gap_contrast(trimmed, label_a, label_b, classes=classes)
                    row = {"backbone": backbone, "label_a": label_a, "label_b": label_b,
                           "space": space, "n_dark_a": int(da.sum()), "n_dark_b": int(db.sum())}
                    for m in METRICS:
                        row[m], row[f"{m}_low"], row[f"{m}_high"] = c[m]
                    rows.append(row)
                    if (label_a, label_b) == ("fst_self", "fst_derm_modal"):
                        print(f"  FST pair [{space:11s}] bal.acc "
                              f"{format_interval(*c['balanced_accuracy'])}  macroAUC "
                              f"{format_interval(*c['macro_auc'])}")
    out = data_dir() / "sensitivity_duplicates.parquet"
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
