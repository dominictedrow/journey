"""One toy training job on a shared float16 memmap (Phase 7 exit gate, doc 07 §12).

Run two at once, one per GPU, with qt.models.train.resources.launch (CUDA_VISIBLE_DEVICES), so
each sees its GPU as cuda:0. Prints one JSON line: device, peak RSS, val loss first/best.

    python scripts/train_toy.py <matrix.f16.npy> [--cpu]
"""

import argparse
import json
import sys
from datetime import UTC, datetime

import numpy as np
from torch import nn

from qt.common.config import load
from qt.models.train import device, memmap, resources, trainer
from qt.models.train.split import inner_split


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("matrix")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    settings = load(profile="dev")
    resources.check_start(settings.config.models.resources, datetime.now(UTC))  # refuse, don't OOM
    m = memmap.open_ro(a.matrix)  # column 0 is the label, the rest are inputs
    n = m.shape[0]
    data = memmap.rows(m, np.arange(n))
    x, y = data[:, 1:], data[:, 0].astype(int)
    # 10 rows a day, like a cross-section; keeps 20k rows (~2018 to mid-2023) clear of the holdout
    days = np.datetime64("2018-01-01") + (np.arange(n) // 10).astype("timedelta64[D]")
    inner = inner_split(days, days + np.timedelta64(1, "D"), np.arange(n), 0.15, 0.1,
                        settings.config.validation.holdout)  # fmt: skip
    ms = settings.config.models.for_slot("mlp").model_copy(update={"max_epochs": 10, "seeds": 1})
    plan = device.pick(None if a.cpu else 0, "off", cuda=not a.cpu, mps=False)

    def build(d, k, p):
        return nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Dropout(p), nn.Linear(64, k))

    f = trainer.train_one(build, x, y, inner, ms, plan, seed=0)
    print(json.dumps({"device": f.device, "peak_rss_gb": resources.peak_rss_gb(),
                      "loss0": f.history[0], "best": min(f.history)}))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
