# Handoff: S22 · 2026-12-02 · Phase 7 gate passed, Phase 8 step 2 (SVM)

**Phase:** 7 (gate), 8 (build, step 2)
**Session goal:** check the first stub cycle, apply 015 + start the 8-K backfill, build the SVM
**Outcome:** 🟡 the step is built and green, Dom's check and the commit are pending; the backfill is still running

## What was done
- **The Phase 7 gate passed.** `20261201T2330Z-rules_daily-13a2` finished `ok`. `runs.model_versions` lists all 9 stubs,
  `model_votes` has 10 rows (5 slots × 2 markets, uniform prior), and `meta_scores` passes the baseline's 561
  rows through (533 scored; 28 NaN are assets the baseline left unscored itself).
- The **$1 smoke test window (12-01 10:00–15:15 ET) was missed**. The session started at 00:42 ET on 12-02.
- Migration **015 applied** to live. **8-K backfill started** (a loop of 14 `--source edgar_8k` runs, in the background).
- **Phase 8 step 2 built** (D-079): `models/svm/{label,vocab,model,job}.py`, `train_one(loss="mse")`,
  `labels.build.adjusted_series` (split out of `build`), and `run_chain` runs the active SVM.
- Live dry run of `job.labeled()` (read-only): 1,241 closed labels in 7 s, peak 0.5 GB. Positive rate: 8-K 28%,
  cnbc 31%, cointelegraph 2%.

## Files touched
| File | Change |
|---|---|
| `src/qt/models/svm/*` | new: label, vocab, model, job |
| `src/qt/models/train/trainer.py` | `loss` arg: `ce` (unchanged) or `mse` (binary, no calibration) |
| `src/qt/labels/build.py` | `adjusted_series()` helper (with an optional ticker filter) |
| `src/qt/models/slots.py` | `run_chain`: the trained-SVM path |
| `src/qt/common/config.py`, `configs/models.yaml` | `svm.max_chars`, `svm.ngram.hash_bits`, svm slot `cal_frac: 0` |
| `tests/test_svm.py` | new, 10 tests |
| `DECISIONS.md` | D-079 |

## Tests
- `python -m pytest`: 1179 passed, 1 skipped (the live smoke test). `ruff check .` is clean.
- `test_two_toy_jobs_one_per_gpu_within_ram_cap` fails because of the environment, not the code. The RAM guard refused
  (1.6 GB free < 4 GB cap) while the backfill and the scheduler were running. It's the same known issue as S18.

## Decisions made (also in DECISIONS.md)
- D-079: the SVM build details
- D-080: (a) activate the 8-K-trained SVM on RSS; the `min_labeled` gate is retired

## State of the system
- DB: migrations through 015. `articles` edgar_8k is backfilling (run 1 of 14 started 12-01 16:43 local time)
- Scheduler: restarted 12-02 02:41 UTC (PID 31348) to load the D-081 backup fix; no SVM job was added. A stale `collect_news` "running" row from 11-29 is an orphan from an earlier restart
- Git: step 2 committed (local, not pushed)

## Blockers / surprises
- **D-063 vs D-072:** every RSS article falls inside the sealed holdout (≥ 2025-12-01), so the SVM can only ever fit on
  pre-holdout 8-Ks. The 2,000-labeled-RSS activation gate can't be met by training data, and a weekly refit has
  nothing new to learn. Dom needs to decide (see the questions below).

## Next exact task
1. (done) Step 2 committed.
2. When the backfill shows `pending` 0, run the first real fit: `python -m qt.models.svm.job --fit`. Log the
   val log loss and AUC (an EXP row).
3. Phase 4 gate 7 checks for 12-01 and 12-02. The first `exec_preopen` with holdings (D-075).
4. Rerun the $1 smoke test in market hours: `QT_LIVE_SMOKE=1 python -m pytest tests/test_live_smoke.py -s`.
5. Phase 8 step 3 (the LLM trunk).

## Questions to ask Dom next session
- Answered: **(a)** (D-080), activate the 8-K SVM on RSS once fitted.
- SVM activation gate under D-063:
  - (a) Activate a pre-holdout 8-K-trained SVM on RSS (domain shift; the RSS feed columns are always 0 in training).
  - (b) Keep the stub until the holdout unlocks.
  - (c) Let the news models train on holdout news. This breaks D-063 for text and needs a D entry.
