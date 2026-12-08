# Handoff: S25 · 2026-12-07 · Phase 8 gate passed + Phases 9 & 10 built & trained (Phase 11 next)

*(Covers continuous work from S23–S25, 2026-12-03 through 2026-12-07; no separate S23/S24 handoffs were written — all work is in git history `d24bc5c..f7c6d9e`.)*

**Phase:** Phase 8 exit gate **PASSED** · Phase 9 built & unblocked v1s trained · Phase 10 built & v1/v2 trained · **Next: Phase 11 (Go-Live)**
**Session goal:** Close Phase 8 (live SVM + LLM cycle), build & train all unblocked Phase 9 vote models + Phase 9c Tiers 1–3 transforms + Phase 10 (Meta Learner + Market Transformer + crypto L2 collector), and fix obvious v1 bottlenecks.
**Outcome:** ✅ done

## What was done
- **Phase 8 closed & live:**
  - Pretrained & fine-tuned 24L × 8H × 512d homemade LLM (`EXP-016` pretrain PPL ~29.5; `EXP-017` `llm_news v1` event acc 80.4%, Δ Huber 0.0172), activated alongside `svm_relevance@1`.
  - Restarted paper scheduler (`pythonw.exe -m qt.orchestrator.scheduler --profile paper`) so it loaded updated `slots.py`; verified live end-to-end `rules_daily` (`20261205T0331Z-rules_daily-339a`) scoring 103 RSS articles (`svm_relevance@1`), digesting 99 articles (`llm_news@1`), and writing 70,049 news-adjusted features + 2,371 news metadata rows.
  - Re-ran blackout-blocked Step V GPU/RAM test → full non-live suite `1,224/1,224` green.
- **Phase 9 built & trained (D-083, D-085, D-086, D-089, D-090):**
  - Applied **Migration 016** (`polymarket_markets` + append-only `raw_polymarket_ticks`), backfilled 449 Polymarket macro markets / 96,186 ticks (`0` rejected; `elections` 700d, `fed_policy` 632d, `fiscal_shutdown` 194d pre-holdout PIT coverage), wired daily collector into `congress_daily`.
  - Built shared streaming trainer (`models/train/streaming.py`), shared 10-year `VotePanel` memmap (`data/vote_panel/`, 133/133 chunks), OOF writer/evaluator, atomic per-fold OOF checkpointing (`data/vote_ckpt/`), and per-slot dispatch in `slots.run_chain`.
  - Built all 5 vote models (`mlp`, `cnn1`, `polymarket`, `transformer`, `cnn2`) + unified `votes/job.py` CLI (`79` tests green, independent `code-reviewer` pass) and **Phase 9c Tiers 1–3** (11 transforms in `features/transform_tier{1,2,3}.py`, `96` tests green, independent `code-reviewer` pass).
  - Backfilled `market_cash` labels since 2016 (`15,418` rows).
  - Trained & registered all unblocked Phase 9 vote v1s (20 expanding quarterly folds, `< 2025-12-01`, `2,964` OOF rows each in `model_votes`): `vote_mlp v1` (`EXP-018`), `vote_cnn1 v1` (`EXP-019`, 14 min via `1,017 × 32` `cross_section`), `vote_polymarket v1` (`EXP-020`). `transformer` and `cnn2` remain gated on 6+ months of live filtered news.
- **Phase 10 built & trained (D-084, D-087, D-088, D-090):**
  - Applied **Migration 017** (`raw_crypto_l2` append-only hypertable) and wired 15-min `collect/crypto_l2.py` into `news_loop` (verified live `3/3` books: `BTC/USD`, `ETH/USD`, `SOL/USD`).
  - Built **10a Meta Learner** (`models/meta/*`, 12L × 8H × 256d cross-asset SDPA + isotonic calibration, wired into `slots.run_chain` & 09:00 `preopen_rerun`) and **10b Market Transformer** (`models/market_transformer/*`, 6L × 16H × 512d pinball quantiles + aux side CE, wired into `execution/cycle.py` / `pricing.py` with automatic `q70` fallback), audited by `code-reviewer` (both Criticals and all 4 Majors fixed, `32/32` tests green).
  - Trained & registered `meta_learner v1` (`EXP-021`, full inputs) & `v2` (`EXP-003`, `--compact`), and `market_transformer v1` (`EXP-022`) & `v2` (`EXP-023`, split-filtered + `target_clip=0.25`, cutting OOS pinball loss by **52%**).
  - Pinned all GPU training slots exclusively to **RTX 5070 (`gpu: 0`)** per **D-088** (nothing sent to RTX 5060 `gpu: 1`).

## Key Decisions made (also in DECISIONS.md)
- **D-083:** Phase 9 vote models spec (`docs/components/09_vote_models.md`).
- **D-084:** Phase 10 Meta Learner + Market Transformer spec (`docs/components/10_meta_market.md`).
- **D-085:** Phase 9 build plan approved (`docs/plan/09_vote_models_build_plan.md`).
- **D-086:** Re-enabled parallel `master`/`slave`/`code-reviewer` subagent workflow in `CLAUDE.md` (Main keeps shared contracts, migrations, training, and all git mutations).
- **D-087:** Phase 10 build plan approved (`docs/plan/10_meta_market_build_plan.md`).
- **D-088:** Pin all GPU training slots to `gpu: 0` (RTX 5070 12 GB); stop sending jobs to `gpu: 1` (RTX 5060).
- **D-089:** Shorten `cnn1` lookback 64d → 32d + native NCHW `GroupNorm(1, C)`.
- **D-090:** Fix v1 bottlenecks (`cnn1` `cross_section` `1,017 × 32`, `market_transformer` split filter + `target_clip=0.25`, `meta` stronger reg).

## Experiments logged (also in EXPERIMENTS.md)
- **EXP-015 (`RETAIN`):** `svm_relevance v1` — val AUC `0.7875`, LL `0.5596` (**ACTIVE**).
- **EXP-016 (`RETAIN`):** 24L LLM pretrain — best val loss `3.3859` (PPL ~29.5).
- **EXP-017 (`RETAIN`):** `llm_news v1` — event acc `80.4%`, Δ Huber `0.0172` (**ACTIVE**).
- **EXP-018 (`REJECT`):** `vote_mlp v1` — overall IC `+0.0514` (crypto `+0.1145`), LL `0.6921` vs prior `0.5664` (OOF saved).
- **EXP-019 (`REJECT`):** `vote_cnn1 v1` (`1,017 × 32`, 14m) — LL `0.5984`, ECE `0.031` (eq `0.0186`), acc `83.4%`, IC `-0.0347` (OOF saved).
- **EXP-020 (`REJECT`):** `vote_polymarket v1` — LL `0.6906`, IC `-0.0121` (OOF saved).
- **EXP-021 (`REJECT`):** `meta_learner v1` (full) — Huber `0.2810`, Spearman IC `-0.0153`, binary LL `0.7048`.
- **EXP-003 (`REJECT`):** `meta_learner v2` (`--compact`) — Huber `0.2808`, Spearman IC `-0.0093`, binary LL `0.7155`.
- **EXP-022 (`REJECT`):** `market_transformer v1` — pinball `0.0271`, fill `87.1%`, slip `+270 bps` vs `q70` `-122 bps`.
- **EXP-023 (`REJECT`):** `market_transformer v2` (split-filtered + `clip=0.25`) — pinball `0.0131` (-52%), final val `0.0474` (-84%), fill `85.8%`, slip `+265 bps` vs `q70` `-122 bps` (revealed buy/sell sign-mixing in shared quantile head).

## State of the system
- **DB:** Docker `qt_db` + `qt_db_backup` healthy; migrations applied through **017** (`016_polymarket.sql`, `017_crypto_l2.sql`); `vote_panel` built through `2026-12-03`; `market_cash` labels backfilled since 2016; `polymarket` (449 markets / 96,186 ticks) and `crypto_l2` live.
- **Active slots:** `svm = svm_relevance@1`, `llm = llm_news@1`; all other 7 slots safely on stubs (`stub_*@1`) while v2/v3 model iterations continue.
- **Scheduler:** Running (`pythonw.exe -m qt.orchestrator.scheduler --profile paper`).
- **Git:** Branch `vibe/quant_trader`, clean working tree at `f7c6d9e` (**31 local commits ahead of `origin/vibe/quant_trader` — NOT pushed; needs Dom's explicit OK**).

## Next exact task
1. **Phase 11 (Go-Live) questioning:** Work through `docs/interrogation/11_go_live.md` one question at a time with Dom and write `docs/components/11_go_live.md` (the final component spec in the repo).
2. **Push check:** Ask Dom for OK to push the 31 local commits on `vibe/quant_trader`.
3. **Optional model v3 iterations (once Phase 11 spec is locked):**
   - `market_transformer v3`: unify target to positive favorable excursion `y_fav >= 0` (or split buy/sell heads) to fix the buy/sell sign-mixing diagnostic from `EXP-023` and challenge `q70`.
   - `meta_learner v3`: lean curated per-asset feature subset (`QuantileRankGauss` momentum/vol/quality/LLM shock) + 3 OOF votes + HMM regime into a leaner 4-layer trunk.
4. **Operational carry-overs:** Market-hours (`10:00–15:15 ET`) `$1` live smoke test (`QT_LIVE_SMOKE=1 python -m pytest tests/test_live_smoke.py -s`); confirm first `exec_preopen` with equity holdings (D-075).

## Questions to ask Dom next session
- Ready to start Phase 11 Go-Live Q&A (`docs/interrogation/11_go_live.md`)?
- OK to push the 31+ local commits on `vibe/quant_trader` to `origin`?
