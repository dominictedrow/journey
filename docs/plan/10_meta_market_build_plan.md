# Phase 10 build plan (10a Meta Learner + 10b Market Transformer + Crypto L2 Recorder)

> Written by the main agent on 2026-12-05 from `docs/components/10_meta_market.md` (D-084) and the Phase 7/8/9 codebase (`models/slots.py`, `models/train/streaming.py`, `models/votes/data.py`, `execution/orders.py`, `execution/cycle.py`).
> **Status: approved by Dom 2026-12-05 (D-087), all three decisions (a)–(c) locked in.** Step 1 (Migration 017 + crypto L2 collector + Phase 10 config contracts) starts immediately while Phase 9 v1 models train.

## What the scan found
1. **OOF vote table (`model_votes`, migration 013) is already populated and ready for 10a stacking.**
   - `vote_mlp v1` has already written `2,964` walk-forward OOF rows (`kind='oof'`); `vote_cnn1 v1` and `vote_polymarket v1` are training now on the exact same 20 quarterly walk-forward folds (`< 2025-12-01`).
   - Gated slots (`transformer`, `cnn2` — waiting on 6+ months of live news) automatically contribute `available = 0` + constant class prior in the 10a Meta Learner input vector, so Meta Learner v1 can train right after Phase 9 v1s finish and seamlessly pick up `9b` votes later.
2. **Weekly screened universe + ETFs + crypto pool (`~130` tokens/day).**
   - `universe_weekly` (Phase 3) already stores the weekly screened equity list (`~80` names) with PIT `asof`. Combining `universe_weekly` + `extra_etfs` + active crypto pool gives a clean, survivorship-free variable-length sequence (`N_t <= 150` asset tokens per day) for 10a's 12-layer bidirectional cross-asset SDPA transformer.
3. **Isotonic calibration (`s -> c`) is already built into `models/train/calibrate.py`.**
   - `fit_isotonic` maps raw scalar scores `s` on the held-out `cal` slice (`label != 0`, `y = (label == +1)`) monotonically to `c in [0, 1]`, matching `meta_scores` and the Phase 5 rules engine contract bit-for-bit.
4. **10b Market Transformer replaces only the `q70` limit-price rule.**
   - `execution/orders.py` computes the limit price per order; wiring `market_transformer` behind a clean hook with automatic fallback to `q70` on any missing artifact/error preserves the NO-TRADE / safe-fallback invariant while keeping the rules engine as sole order generator.
   - Alpaca's free crypto orderbook endpoint (`/v1beta3/crypto/us/latest/orderbooks`) requires no paid tier and can populate append-only `raw_crypto_l2` (Migration 017) on a 15-minute cadence (`collect/crypto_l2.py`) right away.
5. **Parallel subagent execution (`D-086`).**
   - Once Step 1 (Migration 017 + config contracts) lands, **10a Meta Learner** (`models/meta/*`) and **10b Market Transformer** (`models/market_transformer/*`) have 100% disjoint file ownership and can be built in parallel by the `master` fleet + audited by `code-reviewer`.

## Decisions for Dom (before Step 1)
- **(a) Start Migration 017 + `collect/crypto_l2.py` right away** (while Phase 9 v1s finish training) so real crypto L2 snapshots start accruing immediately. OK?
- **(b) Build 10a (`models/meta/*`) and 10b (`models/market_transformer/*`) in parallel via `master`** after Step 1 locks the config & DB contracts, then train `meta v1` + `market_transformer v1` (historical bars Stage 1) on RTX 5070 (`gpu: 0`) sequentially after `cnn1` and `polymarket` finish. OK?
- **(c) 10a training portfolio-weight feature `w_i`:** During historical OOF training (where no live portfolio book exists), pass `w_i = 0.0` (with a small random-dropout augmentation option later) and pass the real reconciled current portfolio weights during live inference in `slots.run_chain`. OK?

## Steps

| # | Step | Files | Done when |
|---|---|---|---|
| 1 | **Migration 017 + Config contracts + Crypto L2 collector.** Add `raw_crypto_l2` hypertable + `qt_block_mutation` append-only triggers; add `meta:` & `market_transformer:` blocks in `configs/models.yaml` and `crypto_l2:` block in `configs/collect.yaml` + Pydantic schemas in `common/config.py`; build `collect/crypto_l2.py` and wire into scheduler (`news_loop` 15-min cadence). | `src/qt/db/migrations/017_crypto_l2.sql`, `configs/models.yaml`, `configs/collect.yaml`, `src/qt/common/config.py`, `src/qt/collect/crypto_l2.py`, `src/qt/orchestrator/jobs.py`, `tests/test_crypto_l2.py` | Migration + append-only trigger tests pass; live L2 snapshot collector writes clean PIT rows |
| 2 | **10a Meta Learner (`models/meta/`, parallel worker A).** Build `meta/data.py` (daily screened equities + ETFs + crypto token builder, strictly OOF `model_votes` loader with in-sample leak guard, HMM regime + quadrant + LLM digest summary + portfolio weight), `meta/model.py` (12L × 8H `d=256` bidirectional SDPA encoder, pre-LN, ReLU FFN with Kaiming-normal init, shared `Linear(256, 1)` scalar head), and `meta/job.py` (walk-forward Huber fit + held-out isotonic `s -> c` calibration, 3 seeds, `slots.run_chain` live runner replacing `stub_meta@1`). | `src/qt/models/meta/{__init__,data,model,job}.py`, `src/qt/models/slots.py`, `tests/test_meta_learner.py` | Permutation-invariance test, padded-mask isolation test, OOF-only leak test, isotonic monotonicity test, and `slots.run_chain` integration test pass |
| 3 | **10b Market Transformer (`models/market_transformer/`, parallel worker B).** Build `market_transformer/data.py` (historical bar favorable-extreme `% move` target builder + IEX quote / crypto L2 feature extractor), `market_transformer/model.py` (6L × 16H `d=512` SDPA encoder, ReLU FFN with Kaiming init, 9-quantile `q10..q90` pinball loss head + auxiliary `buy/sell` CE head), and `market_transformer/job.py` + executor hook in `execution/orders.py` (falls back cleanly to `q70` when stub or error). | `src/qt/models/market_transformer/{__init__,data,model,job}.py`, `src/qt/execution/orders.py`, `tests/test_market_transformer.py` | Pinball loss + quantile non-crossing/sanity tests, aux CE head test, executor `q70` fallback test pass |
| 4 | **Train & Evaluate v1s (`EXP-002`, `EXP-003`, `EXP-009`, `EXP-021`, `EXP-022`).** Pre-register & run walk-forward training for `meta v1` (full inputs + EXP-002 drop-one vote ablations + EXP-003 compact inputs) and `market_transformer v1` (Stage 1 on 2016+ bars, EXP-009 fill-rate & slippage check vs `q70`). | `experiments/EXP-*/`, `EXPERIMENTS.md` | All OOS metrics logged; `meta v1` beats EXP-001b & best single vote model before activating; `market_transformer v1` stays behind `EXP-009` gate until $\ge 300$ paper fills confirm lower slippage |
| V | **Verify.** Full `pytest` + `ruff` + independent `code-reviewer` pass on `models/meta/`, `models/market_transformer/`, `collect/crypto_l2.py`, and `execution/orders.py`. | | Clean |
| G | **Exit gate.** Active `meta` model runs end-to-end in the live `18:30 ET` paper cycle (`meta_scores`, `runs.model_versions`); `market_transformer` promoted only when `EXP-009` passes. Report → handoff. | `docs/handoffs/`, `START_HERE.md` | `MASTER_PLAN.md` Phase 10 gate met |
| S | Dom scores; push on his OK. | | |

Every step ends with `pytest` + `ruff` clean. Main alone commits (staged by name) and never pushes without Dom's explicit OK.
