# EXP-033: Portfolio Manager v2 Wave 3 — Full 21-Model Expanding Walk-Forward OOF Training & Baseline Keep/Fallback Routing (`free_data` Mode)

## Design (pre-registered)
- **Date / phase / session:** 2026-12-29 / `portfolio_manager/v2` Wave 3 (`D-107`, Session 42)
- **Hypothesis:** Training all **21 `portfolio_manager/v2` models** (`N1..N6`, `P1..P5`, `X1..X4`, `F1..F2`, `O1..O4`) in strict topological stage order (`Stage 0` baselines -> `Stage 1`..`Stage 6`) on the `13/13 PASS` `free_data` corpus (`2016–2026-06-11`, strictly before `SEALED_START = 2026-06-28T00:00:00Z`) with exact `>= 10` XNYS session purge gaps (`>= 20` for `X1` 20d crypto risk) and **year-by-year majority `KEEP` / `FALLBACK_TO_BASELINE` routing** (`--use-kept-or-baseline`) will:
  1. Keep only neural/LLM/tabular architectures that genuinely beat their causal domain baseline in a majority of out-of-fold validation years (`leak_alarm == False`), while routing non-winning upstream slots to their stronger Stage 0 / domain baseline OOF scores so downstream ranker (`F1`), sizing (`F2`), and price-level (`O1..O4`) models never compound upstream overfit.
  2. Produce `21/21` pre-sealed live checkpoints (`models/wave3/`, `trained_through < 2026-06-28T00:00:00Z`) that load cleanly in `load_pipeline_models_from_dir` and execute end-to-end through `PortfolioPipelineRunner` with `0` sealed-period accesses and `100%` valid bracket order geometry.
- **Why it matters:** Completes Wave 3 of `portfolio_manager/v2` (`docs/PLAN.md`) without opening a single row of the 6-month sealed holdout (`2026-06-28 .. 2026-12-28`, reserved exclusively for Wave 4 `T5`).
- **Data (`portfolio_manager/v2/data/`, `reports/data_gate.json` signed `2026-12-28`, `free_data`):**
  - `data/clean/series.parquet` (`26.8M` rows across `D1` `798` `1d` + `36` `30m`, `D3` `13` crypto coins `30m`/`2h`/`1d`, `D5` `6` commodities, `D7`–`D10` first-published ALFRED/BIS/OECD/CFTC/MOVE/ETF flows, `D11` `775`-ticker sanitized SEC EDGAR financials, `D12` PIT S&P 500 membership & GICS reshuffles).
  - `data/clean/articles.parquet` (`429,573` unified `2016–2026` PIT Alpaca News, exact-UTC FOMC statements, deduped GDELT, and SEC Form 8-K filings).
  - `data/clean/order_book.parquet` (`D2` stock L1/trades + `D4` streamed OKX 10-level L2; note `100%` of `D2`/`D4` snapshots lie inside `>= 2026-10-01`, so pre-sealed `< 2026-06-28T00:00:00Z` queries return `0` rows without opening the sealed window).
  - `data/labels/labels.parquet` (`7,345,250` rows across `30` forward return, barrier, fill, and `7,992` price-blind `article_relevance` labels).
- **Splits & Leak Guards:**
  - **Hard Sealed Holdout Lock (`SEALED_START = 2026-06-28T00:00:00Z`):** Every DuckDB query pushes down `known_time < '2026-06-28T00:00:00Z'` and `label_end_time < '2026-06-28T00:00:00Z'`; purge-safe `usable_end = 2026-06-11T20:00:00Z` (`2026-05-28T20:00:00Z` for 20-session `X1`).
  - **Expanding Yearly Walk-Forward Folds:** `wf_2019..wf_2026` (Stages 0–3), `y2022..y2026` (Stages 4–5), `y2024..y2026` (Stage 6 `O4`), every row validated by `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False)`.
  - **Independent Stage-Gate Leak Audits:** Dedicated read-only CPU leak-auditor verification after every stage (`W3_audit_stage1_*` .. `W3_audit_stage6_o4_final`), including `<= 2024-12-31` entity/date redaction memorization audit on `Qwen/Qwen3-8B` LoRA (`N3..N6`), causal future-truncation parity (`max_abs_diff = 0.0`), and 5-seed label-permutation null checks.
- **Hardware & GPU Pinning Rule:**
  - At most **1 GPU job per physical card** at any moment: Physical GPU 0 (`NVIDIA GeForce RTX 5070`, 12 GB, `CUDA_VISIBLE_DEVICES=0`) and Physical GPU 1 (`NVIDIA GeForce RTX 5060`, 8 GB, `CUDA_VISIBLE_DEVICES=1`); all baselines, `F1`, `X4`, and leak auditors pinned to CPU (`CUDA_VISIBLE_DEVICES=-1`).
- **Decision Rule (`evaluate_keep_decision`):**
  - **`KEEP`** if the model beats its registered Stage 0 / domain baseline on its primary out-of-fold validation metric in a strict majority (`> 50%`) of compared years with `leak_alarm == False` (or passes unsupervised anchor + masked-reconstruction criteria for `X2`/`X3`).
  - **`FALLBACK_TO_BASELINE`** otherwise: downstream stages consume the winning baseline's `*_baseline_oof.parquet`, while all 21 live pre-sealed checkpoints remain saved in `models/wave3/` for Wave 4 ablation / live orchestration.
