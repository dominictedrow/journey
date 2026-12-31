# Training

**The Windows box is not needed for this project.**

Everything here is tabular: a few thousand weekly observations across 28 chokepoints, fitted
with SARIMAX and LightGBM. It runs in seconds to minutes on the M3 Mac. There is no torch
dependency (see `pyproject.toml`) and adding one needs a new decision row in `DECISIONS.md`.

Long backtests go through the shared queue so they don't fight the sibling projects for RAM:

```
conda run --no-capture-output -n ceo_stim python scripts/heavy.py \
    python -m chokepoint.backtest --horizon 4
```

If a later session genuinely needs a GPU — a spatiotemporal or deep model, after the
baselines have been beaten — this file gets the one command to run after `git pull` on the
Windows box (RTX 5070, 12 GB; RTX 5060, 8 GB; separate cards, so size for one).
