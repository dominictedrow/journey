# Experiments

Each experiment is **pre-registered**:
1. Write `experiments/EXP-###_<slug>/design.md` from [`experiments/_TEMPLATE.md`](experiments/_TEMPLATE.md) and commit it **before** running anything.
2. Write `results.md` after the run.
3. Add a row to this index.

Verdicts: `RETAIN` · `REJECT` · `INCONCLUSIVE` · `RUNNING` · `PLANNED`

| ID | Date | Phase | Hypothesis (one line) | Key metric(s) | Result | Verdict | Folder |
|---|---|---|---|---|---|---|---|
| EXP-001 | 2026-11-28 | 5 | The baseline scorer (s = momentum rank, c = isotonic P(up | barrier hit), D-059) through the rules engine sets the bar | Sharpe after 1× costs, rank IC + NW t, MDD | Sharpe 0.67 (2×: 0.65, 3×: 0.63), MDD 26.6%, IC equity +0.001 (t 0.10), crypto −0.005 (t −0.31), ECE 0.004 | SUPERSEDED by EXP-001b | [EXP-001](experiments/EXP-001_momentum_baseline/) |
| EXP-001b | 2026-11-29 | 5 | EXP-001 re-run after D-064 (core tiers exempt from redundancy and the ADV cap) | Sharpe after 1× costs, MDD | Sharpe 0.69 (2×: 0.67, 3×: 0.65, open: 0.69), MDD 26.6%; IC/ECE unchanged | RETAIN (bar, replaces EXP-001; D-065) | [EXP-001](experiments/EXP-001_momentum_baseline/) run `20261129T0508Z-exp001-b4eb` |
| EXP-002 | — | 7 | Ablation: dropping each base model in turn. Keep a model only if it lowers the meta learner's out-of-sample loss | meta OOS log loss | — | PLANNED | — |
| EXP-003 | 2026-12-07 | 10a | Meta learner on base outputs + regime only (`--compact`, stronger reg), vs full input set (EXP-021) | OOS log loss, IC | Huber 0.2808, Spearman IC -0.0093 (vs -0.0153 full), binary LL 0.7155, Brier 0.2556 (`n=816,490`, 20 folds) | REJECT (`stub_meta@1` kept; needs lean per-asset features) | [EXP-003](experiments/EXP-003_meta_compact/) |
| EXP-004 | — | 7/8 | Shared LLM-adjusted inputs vs raw inputs for MLP / CNN #1 (cost of correlated errors) | meta OOS loss, inter-model correlation | — | PLANNED | — |
| EXP-005 | — | 7 | CNN #1: 2D convolutions vs 1D-over-time fallback; feature-family row order vs correlation clustering | OOS IC | — | PLANNED | — |
| EXP-006 | — | 8 | KV-cache manipulation experiments on the homemade LLM | tokens/s, memory, quality | — | PLANNED | — |
| EXP-007 | — | 8 | LLM size sweep inside 50–125M params | extraction F1, Δ usefulness | — | PLANNED | — |
| EXP-008 | — | 3 | HY OAS proxy: `BAA10Y` vs ICE series over the overlap window (D-001) | correlation, HMM state agreement | — | PLANNED | — |
| EXP-009 | — | 10 | Price-transformer limit head vs the q70 rule | fill rate, slippage bps | — | PLANNED | — |
| EXP-010 | — | 7 | Pipeline parallelism on one device (micro-batched stages): learning exercise, parity with the unsplit model | memory, throughput, parity | — | — | PLANNED | — |
| EXP-011 | — | 8 | 2-expert MoE (learned top-1 router + balancing loss) vs dense LLM | val loss, expert load, Δ usefulness | — | — | PLANNED | — |
| EXP-012 | — | 8/9 | Attention Residuals (Block AttnRes) vs standard residual | val loss, OOS IC, memory | — | — | PLANNED | — |
| EXP-013 | — | 9 | Spatial pyramid pooling vs global pooling (CNN #1, CNN #2) | OOS IC | — | — | PLANNED | — |
| EXP-014 | — | 8 | Speculative decoding on the LLM (small draft model) | tokens/s, output agreement | — | — | PLANNED | — |
| EXP-015 | 2026-12-02 | 8 | First real 8a SVM relevance fit on pre-cutoff EDGAR 8-Ks (D-079, D-080) | val AUC, val log loss | val AUC 0.7875, val log loss 0.5596 (`n_fit=53,919`, `n_val=8,851`) | RETAIN (activated on `svm` slot) | [EXP-015](experiments/EXP-015_svm_relevance_v1/) |
| EXP-016 | 2026-12-03 | 8 | 8b LLM pretraining (24L × 8H × 512d, ~92M params, 1.3B tokens, D-082) | val loss, PPL | best val loss 3.3859 (step 9000), final 3.3861 (PPL ~29.5, 9,919 steps on 5070) | RETAIN (backbone for Step 5) | [EXP-016](experiments/EXP-016_llm_pretrain_24L/) |
| EXP-017 | 2026-12-04 | 8 | 8b LLM multi-task fine-tuning (`llm_news v1`, hybrid context, 3 epochs on 53k pre-holdout articles) | val total loss, event/sent acc, Δ Huber | val total 3.2057, event acc 80.4%, sent acc 24.3%, tickers BCE 0.0090, kw BCE 0.1428, Δ Huber 0.0172 (`n_train=53,275`, `n_val=9,417`) | RETAIN (activated on `llm` slot) | [EXP-017](experiments/EXP-017_llm_news_v1/) |
| EXP-018 | 2026-12-04 | 9a | 9a MLP vote model (5-day flat raw+adj numeric + news meta, 6×256 tanh) vs prior & EXP-001b bar | OOS log loss, rank IC, Brier, ECE | OOS log loss 0.6921 vs prior 0.5664, overall IC +0.0514 (equity -0.0393, crypto +0.1145), ECE 0.0819 (`n=2,964`, 20 folds) | REJECT (`stub_mlp@1` kept; OOF saved for Phase 10) | [EXP-018](experiments/EXP-018_vote_mlp/) |
| EXP-019 | 2026-12-07 | 9a | 9a CNN #1 vote model (32-day cross-section `1,017×32` 2D conv + SPP, D-090) vs prior & EXP-001b bar | OOS log loss, rank IC, Brier, ECE | OOS log loss 0.5984 vs prior 0.5664, Brier 0.2997, ECE 0.0310 (eq 0.0186), acc 83.4%, IC -0.0347 (`n=2,964`, 20 folds, 14m) | REJECT (`stub_cnn1@1` kept; OOF saved for Phase 10) | [EXP-019](experiments/EXP-019_vote_cnn1/) |
| EXP-020 | 2026-12-06 | 9d | 9d Polymarket vote model (5-day macro buckets + numeric MLP clone) vs prior & EXP-001b bar | OOS log loss, rank IC, Brier, ECE | OOS log loss 0.6906 vs prior 0.5664, overall IC -0.0121 (equity -0.0238, crypto -0.0038), ECE 0.0780 (`n=2,964`, 20 folds) | REJECT (`stub_polymarket@1` kept; OOF saved for Phase 10) | [EXP-020](experiments/EXP-020_vote_polymarket/) |
| EXP-021 | 2026-12-06 | 10a | 10a Meta Learner v1 (12L × 8H × 256d cross-asset SDPA + isotonic calibration) vs EXP-001b | OOS Huber, rank IC, calibrated log loss / ECE | Huber 0.2810, Spearman IC -0.0153, binary log loss 0.7048, Brier 0.2518 (`n=816,490`, 20 folds) | REJECT (`stub_meta@1` kept; v1 baseline) | [EXP-021](experiments/EXP-021_meta_learner_v1/) |
| EXP-022 | 2026-12-06 | 10b | 10b Market Transformer v1 (Stage 1 bars, 6L × 16H × 512d pinball quantiles) vs q70 rule (EXP-009) | pinball loss, fill rate, slippage bps | OOF pinball 0.0271, aux acc 94.5%, fill 87.1% vs 70%±5%, slip +270 bps vs q70 -122 bps (`n=1.65M`, 20 folds) | REJECT (`q70` kept; split/outlier clip needed for v2) | [EXP-022](experiments/EXP-022_market_transformer_v1/) |
| EXP-023 | 2026-12-07 | 10b | 10b Market Transformer v2 (split-filtered + `target_clip=0.25`, D-090) vs EXP-022 & `q70` | pinball loss, fill rate, slippage bps | OOF pinball 0.0131 (-52%), final val 0.047 (-84%), fill 85.8%, slip +265 bps vs q70 -122 bps (`n=1.65M`, 20 folds) | REJECT (`q70` kept; unified `y_fav>=0` head needed for v3) | [EXP-023](experiments/EXP-023_market_transformer_v2/) |
| EXP-024 | 2026-12-10 | 8–10 | Full-System Upgrade Stage B (2-expert MoE `llm_news@2`, standalone `delta_mlp@1`, 2× `vote_cnn1@3` `silu`+focal, dual-GPU `--gpus 0,1`) vs Stage A baseline (D-093) | OOS IC, log loss, Brier, ECE, Huber | `vote_mlp@3` IC `+0.0495` (eq `+0.0855`, 5×), `vote_polymarket@3` IC `+0.0771` (+76%, cr `+0.0950`), `vote_cnn1@3` LL `0.6914` (-0.0947) / ECE `0.0699` (-44%), `vote_transformer@2` LL `0.5860` / IC `-0.0581` (1.5× faster), `meta_learner@5` Huber `0.2838` / LL `0.7644` (-0.0872) / Brier `0.2753` | KEEP (registered; pending Dom's promotion decision) | [EXP-024](experiments/EXP-024_stage_a_vs_b/) |

EXP-018+ (one per data transform Dom keeps in Phase 9 Q15) are added after pre-registration.
