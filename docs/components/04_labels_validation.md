# Component 04: Labels + validation harness

> Build spec for Phase 4. Written from Dom's answers in [`docs/interrogation/04_labels_validation.md`](../interrogation/04_labels_validation.md) (S09, 2026-11-27).
> Where this file and `docs/spec/system_spec_v2.md` disagree, this file wins. Decision: D-050.
> Items marked **(default)** were not asked in the questioning. Claude picked them; **Dom accepted all 7** (S09, D-051).

## 1. Purpose
Give every later phase the same two things:
- **Labels:** the shared target every model predicts (the triple-barrier class), the meta learner's
  vol-scaled return, and the realized excess return used for IC.
- **A validation harness:** time-ordered splits with purge and embargo, CPCV for overfitting checks, a
  sealed holdout, the metrics, the cost model and the per-run report. Phases 5, 7, 9 and 10 call it.
  They never write their own splitter.

Out of scope: the rules engine and the full portfolio backtester (Phase 5), models (Phases 7–10), and
the executor's next-session low/high target (Phase 10, Market Transformer).

## 2. Scope
| In Phase 4 | Deferred |
|---|---|
| Triple-barrier labels, meta target, realized excess return (§4) | Executor target (ATR-unit next-session low/high) → Phase 10 |
| `labels` table + registry rows (migration 011) | Sample weights for label overlap (AFML ch. 4) → Phase 7 trainer **(default)** |
| Walk-forward splitter with purge + embargo (§5.1) | Ablation (spec item 6) → Phase 10a, it needs the meta learner |
| CPCV splitter, PBO, deflated Sharpe (§5.2) | |
| Sealed holdout guard (§5.3) | |
| Metrics incl. Newey-West IC t-stat (§6) | |
| Cost model + 1×/2×/3× stress (§7) | |
| Signal backtest for Sharpe/Sortino/MDD/turnover (§7.2) | |
| Run report (§8) | |

## 3. Point-in-time contract for labels
A label is *about* the future by definition, so the rule applies to when it may be **used**, not to its inputs:
- Each label row stores `decision_at` (T) and `known_at`. `known_at` is the release time of the last bar
  inside the horizon (stocks: the close of session T+h; crypto: T + 7 calendar days).
- A training fold whose cutoff is C may only use label rows with `known_at <= C`. The purge (§5.1)
  enforces this. There's also a separate assert in the splitter, so a purge bug can't hide it.
- Labels are computed from the same split/dividend-adjusted bars as features (`features/adjust.py`),
  never from raw closes.

## 4. Labels (`qt/labels/`)
| Item | Rule | Source |
|---|---|---|
| Horizon h | 5 XNYS sessions for stocks/ETFs; 7 calendar days for crypto | spec |
| Benchmark | stocks/ETFs vs SPY; BTC, ETH, SOL vs cash (raw return); other coins vs BTC | spec, Q2 |
| Excess return path | R_t = cumulative asset log return − cumulative benchmark log return, day by day over the horizon **(default: log)** | |
| σ | 63-day EWMA of daily excess-return vol, known at T (no lookahead) | spec |
| Barriers | ±m·σ·√h, symmetric, m = 1.5 for every class (config per class) | Q1 |
| Class label | +1 if R hits +barrier first, −1 if −barrier first, 0 if neither by day h | spec |
| Same-day touch | if one daily close crosses both barriers (a gap), the sign of that day's R decides **(default)** | |
| Meta target | realized h-day excess return ÷ (σ·√h) | spec |
| IC target | realized h-day excess return | spec |
| Barrier check | on daily closes, not intraday highs/lows **(default)**, to match the daily feature cadence | |

- Rows: one per (asset, decision date) wherever features exist and the horizon has fully elapsed. A
  row whose horizon hasn't elapsed doesn't exist yet. It is never written as NaN and overwritten later.
- Short history: σ needs 63 days. Before that, no label row **(default)**.
- Delisted mid-horizon: the label uses the bars up to the last trade. A delisting return (if there is
  one in corp actions) counts as the final day **(default)**.
- Storage: migration 011 `labels` hypertable, append-only, keyed (asset_id, decision_at, label_name,
  version), plus registry rows like the features (D-036 pattern). A formula change means a new version,
  never an overwrite.
- Job: `labels_daily` in the scheduler after `features_daily` (writes the rows whose horizon just
  closed) and `labels_backfill` CLI with `--only` like features.

## 5. Splits (`qt/validation/splits.py`)
### 5.1 Walk-forward (all training, OOF set, final evaluation) (Q3, Q8)
- Expanding window. The first training window is 2016-01-01 → 2020-12-31 and the first test block is
  2021-Q1. Test blocks are calendar quarters, rolled up to the holdout boundary: 20 folds, 2021-Q1 →
  2025-Q4, with the last one cut at the holdout (2025-10-01 → 2025-11-30).
- **Purge:** drop training rows whose label window [T, known_at] overlaps the test block.
- **Embargo:** also drop training rows within 5 sessions after each test block. This matters only for
  folds that train after a test block, which never happens in walk-forward, but the shared code applies
  it for CPCV.
- Output: an iterator of `Fold(id, train_idx, test_idx, train_end, test_start, test_end)`, deterministic
  for a given config and data range.
- The OOF set is the concatenation of each fold's test predictions. Every row has exactly one OOF
  prediction, from a model that never saw it.

### 5.2 CPCV (model selection and overfitting checks only) (Q8)
- N = 6 contiguous blocks over the pre-holdout range, k = 2 test blocks → 15 splits, 5 backtest paths.
  Purge and embargo as in §5.1, on both sides of each test block.
- Outputs: PBO (probability of backtest overfitting) and deflated Sharpe ratio across the variants a
  model phase tries.
- **Hard fence:** CPCV predictions are tagged `scheme=cpcv`. The OOF builder and every reported verdict
  refuse that tag. A test injects a CPCV prediction into the OOF set and expects an error.

### 5.3 Sealed holdout (Q4)
- `holdout_start` is fixed in config on the day Phase 4 is built (the last 12 months, about 2025-12). It
  is a date, not "now − 12 months", so it never slides.
- Any split, metric or report call that would score a row with `decision_at >= holdout_start` raises,
  unless `validation.holdout.unlock: true` is set. That flag is for the go-live decision only, and
  setting it gets a DECISIONS entry.
- Training may never use holdout rows, even with the flag set.

## 6. Metrics (`qt/validation/metrics.py`)
| Metric | Definition |
|---|---|
| Log loss, Brier | multiclass over {−1, 0, +1}; per fold and pooled |
| Calibration | 10-bin reliability table of P(up) vs realized frequency; ECE |
| Daily rank IC | Spearman of score vs realized h-day excess return across assets, per decision date |
| IC significance | Newey-West HAC t-stat on the daily IC series, lag = h − 1 (4 stocks/ETFs, 6 crypto) (Q6) |
| Keep bar | mean IC > 0.03 **and** NW t > 2 (spec bar, honest t) |
| Sharpe, Sortino, MDD, turnover | from the signal backtest (§7.2), at 1×, 2×, 3× costs |
Stocks and crypto are scored separately and then pooled, with both in the report **(default)**.

## 7. Costs and the signal backtest (`qt/validation/costs.py`, `backtest.py`)
### 7.1 Costs (Q5)
- Per side: equities and ETFs 10 bps, crypto **40 bps** (25 bps taker + spread/slippage). This
  overrides the spec's 30 bps (D-050).
- Every backtest runs at 1×, 2× and 3× those costs.
- Once paper fills exist (Phase 6), measured slippage replaces these numbers through config. That
  change gets a DECISIONS entry.

### 7.2 Signal backtest **(default)**
Phase 5 builds the real rules-engine backtester. Phase 4 needs a simple one so the metrics have a
portfolio to score:
- Each decision date, go long the top decile by score within each class, equal weight, held for h,
  staggered in 1/h tranches (the standard way to trade overlapping horizons without daily full turnover).
- Long-only, matching the system (no shorts). The benchmark-relative P&L is reported next to the
  absolute P&L.
- Turnover = traded notional / NAV per day. Costs are applied per side on traded notional.

## 8. Run report (Q7)
`reports/validation/<run_id>/`:
- `summary.md`: run config hash, data range, holdout boundary, a per-fold table and an overall table
  (log loss, Brier, ECE, mean IC, NW t, Sharpe/Sortino/MDD/turnover at 1×/2×/3×), the calibration table,
  and the keep-bar verdict.
- `folds.csv`: one row per fold with every metric. `daily_ic.csv`: date, class, IC, n_assets.
- CPCV runs add `cpcv.md` (PBO, deflated Sharpe, path Sharpes). No charts and no new dependency.

## 9. Package layout
```
qt/labels/      barrier.py (pure label math), build.py (job + backfill CLI), registry hookup
qt/validation/  splits.py, holdout.py, metrics.py, costs.py, backtest.py, harness.py (run + report)
src/qt/db/migrations/011_labels.sql
configs/labels.yaml, configs/validation.yaml
```

## 10. Tests
- **Labels:** hand-calculated paths for up-first, down-first, neither, a gap crossing both barriers, a
  short history, a delisting mid-horizon, the crypto 7-day calendar and early-close sessions. Benchmark
  routing (SPY / cash / BTC).
- **Leak test (exit-gate):** inject future information into one feature (e.g. tomorrow's return). A
  correctly purged walk-forward must score suspiciously high on it *and* the leak detector, a feature
  whose OOS IC beats a configured ceiling, must flag it. A planted purge bug (purge disabled) must make
  the `known_at <= cutoff` assert fail.
- **Toy reproduction (exit-gate):** a synthetic panel with a known signal (IC ≈ 0.05 by construction)
  recovers mean IC within tolerance and NW t > 2. A pure-noise panel gives |IC| ≈ 0 and NW t < 2.
- **Splits:** no train/test overlap after purge; fold count and dates for the configured range;
  determinism; CPCV gives 15 splits; a CPCV prediction in the OOF set raises.
- **Holdout:** scoring a holdout row raises without the flag; training on one raises even with it.
- **Metrics:** NW t matches a hand calc on a short autocorrelated series; Brier and log loss on fixed arrays.
- **Costs:** a known trade list at 1×/2×/3×.
- Full suite and ruff green.

## 11. Acceptance criteria (exit gate)
1. Migration 011 applies; a re-run is a no-op.
2. `labels` backfilled for the full feature history, with a registry row per label (name, version).
3. The toy reproduction passes (§10).
4. The leak test fails when leakage is injected on purpose and passes when it isn't (master plan gate).
5. The holdout guard and CPCV fence tests pass.
6. A sample walk-forward run, using a trivial momentum score as a stand-in model, writes a complete
   `reports/validation/<run_id>/`.
7. `labels_daily` runs unattended for 3 sessions (on Windows, after the Phase 12 switchover).
8. Tests and ruff green.

## 12. Config (every number lives here)
`configs/labels.yaml`: horizons per class, benchmark map, σ span (63), barrier multiplier per class (1.5).
`configs/validation.yaml`: first-train end (2020-12-31), test block (quarter), embargo (5 sessions), CPCV
(N=6, k=2), holdout start + unlock flag, NW lags per class, keep bar (0.03, 2.0), costs per class
(10/40 bps) and stress multipliers (1, 2, 3), signal-backtest decile, leak-detector IC ceiling.

## 13. Dependencies
None new: numpy, pandas, scipy (via scikit-learn) cover the metrics. The Newey-West estimator is
~15 lines, so statsmodels isn't added.

## 14. Build status (S09)
Built early (D-051), with no DB rows: `qt/labels/barrier.py`, `qt/validation/{splits,holdout,metrics,costs,backtest,harness}.py`,
`configs/labels.yaml`, `configs/validation.yaml`, `tests/test_labels.py` (21), `tests/test_validation.py` (21).
Exit gate: 3 ✅ (toy reproduction), 4 ✅ (injected leak flagged; planted purge bug trips the assert), 5 ✅ (holdout
guard, CPCV fence), 8 ✅ (804 passed, ruff clean). Still to do, after the Windows data rebuild: 1–2 (migration 011
`labels` + backfill job), 6 (sample run on real data), 7 (`labels_daily` unattended).

## 15. Build status (S13, D-056)
Built: migration `011_labels.sql` (`labels`, `label_registry`), `qt/labels/build.py` (`python -m qt.labels.build
--since/--until/--daily`), `labels_daily` in the scheduler (19:30 ET), `scripts/validation_sample.py`,
`tests/test_labels_build.py`. Exit gate: 1 ✅ (011 applied, re-run no-op), 2 ✅ (1,748,941 rows 2016-01-04 →
2026-11-21, registry row `triple_barrier` v1), 6 ✅ (`reports/validation/20261128T0924Z-validation-bc10/`,
momentum stand-in: pooled IC +0.0135, NW t 1.28, drop), 8 ✅. Open: 7 (`labels_daily` unattended for 3
sessions, counting from 2026-11-30).
