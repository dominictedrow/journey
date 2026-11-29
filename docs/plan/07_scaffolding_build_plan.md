# Phase 7 build plan (pipeline completion + shared model framework)

> Written by the main agent (Opus) in S18, 2026-11-29, from `docs/components/07_model_scaffolding.md` (D-068) and two
> Sonnet research reports (RA1: external facts + reuse scan; RA2: verified RA1, extended). Follows `docs/plan/AGENTIC_WORKFLOW.md`.
> **Status: approved by Dom 2026-11-29 (D-069).**

## What the research changed
1. **Migration 013 is not all CREATEs.**
   - `meta_scores` already exists (002:173). Its PK is `(run_id, asset_id)`, it has no model/version column and
     it isn't append-only. 013 adds `model`, `version`, a new PK `(run_id, asset_id, model, version)` and the
     `qt_block_mutation` triggers. The unused `market_risk` column stays as it is (nullable).
   - The legacy `predictions` table (per-asset votes) and the `article_scores` table are left untouched and unused.
     New tables: `model_votes` and `article_relevance`.
   - The **active version** goes in an append-only `model_activation(slot, name, version, created_at, id)` table.
     The latest row per slot wins, as in `engine_state` (012). Swapping a model is a money-path event, so it gets a
     row, never an UPDATE.
   - `model_registry` copies `label_registry` (011): append-only, PK `(name, version)`, and a sync step that refuses
     a changed config under the same version.
2. **Market labels get a new label name, not a new version.**
   - BTC is already labelled vs cash. SPY is labelled vs SPY, so its label is always 0.
   - Add `label_name = "market_cash"` for SPY and BTC, with a new `market_labels: {equity: SPY, crypto: BTC}` key in
     `labels.yaml`. `LABEL_NAME` in `labels/build.py` becomes a parameter.
   - Version 1, and with it EXP-001, stays byte-identical.
3. **The slot chain runs once, in `run_rules_daily`, not inside `_decide`.**
   - The 09:00 stress re-run calls `_decide` again with the same `run_id`. Writes inside `_decide` would therefore
     double-insert into append-only tables.
   - So the chain scores and writes before `_decide_and_save`, and the re-run reloads the stored `meta_scores` for
     that run.
   - `runs.model_versions` (an existing jsonb column) gets the active `{slot: name@version}` map.
4. **Bit-for-bit pass-through.**
   - The meta stub writes every row `live_scores` returns, including the NaN-`c` rows (float8 keeps NaN).
   - The rules read them back sorted, with the same dtype and index.
   - Tests pin `assert_frame_equal(scores, loaded)` and identical `ProposedOrder` lists against the direct baseline path.
   - These tests are written **before** `cycle.py` is touched.
5. **Keys.**
   - `asof` is a timestamptz equal to the 18:00 ET feature grid time, so the joins to `features` and `labels` are exact.
   - `model_votes` has a `kind ∈ {live, oof}` column, so the meta learner's out-of-fold training votes never share
     a key space with live votes.
   - Live PK: `(run_id, model, version, market)`. OOF: unique on `(model, version, market, asof, fold_id)`.
6. **Dependencies (none are declared today).**
   - torch 2.11.0+cu128 sits in the user site, not the conda env.
   - `triton-windows>=3.7,<3.8` has a cp314 wheel. Nobody has tested `torch.compile` on sm_120 with it.
   - Step 0 below settles this before any trainer code. If compile fails, `compile: auto` falls back to eager.
     bf16 and fused AdamW already ran on both GPUs (RA1).
7. **Config placement.** `Config` is keyed by YAML file stem, so the quota goes in `configs/models.yaml` as `ModelsCfg.news.quota_per_day`.
8. **Suite speed.**
   - `import torch` costs 2–5 s, so it stays lazy inside `qt.models.train` and never runs on the rules path.
   - `torch.compile` stays out of default tests.
   - New markers: `gpu` and `multigpu`. The default run excludes them and `slow`.
9. **Other checks.**
   - `torch.cuda.can_device_access_peer(0,1)` is False, so PP/EP copies stage through host RAM.
   - Parity tests run in fp32 eager with deterministic flags and `CUBLAS_WORKSPACE_CONFIG`.
   - Throughput of the split is an EXP, not a gate.
   - Liger on Windows is unverified. It is an optional import behind `fused_ce`, falling back to `F.cross_entropy`.
10. **MPS can't run here.** The device choice is a pure function, unit-tested with monkeypatch. The exit report will
    say "MPS: selection logic tested, not executed". The Mac legacy gate can run the toy job later.

## Decisions for Dom
- **(a)** Clean up the torch install: install torch 2.11.0+cu128 into the conda `ai` env and remove the user-site copy.
  Declare `torch`, `psutil` and `triton-windows` (Windows only) in `pyproject.toml`, with a cu128 uv index for Windows and
  Linux. The Mac keeps the default wheel. OK?
- **(b)** Active model version = an append-only `model_activation` table (latest row wins), not an `active` flag. OK?
- **(c)** Leave the legacy `predictions` and `article_scores` tables untouched and unused, and keep `meta_scores.market_risk`. OK?

These go in DECISIONS as D-069 once approved.

## Steps
| # | Step | Who | Files (disjoint per worker) |
|---|---|---|---|
| 0 | **Env + compile probe:** torch into the conda env (after (a)), install `triton-windows<3.8`, compile a toy MLP (fwd + bwd, bf16) on cuda:0 and cuda:1. Result → `docs/research/torch_compile_probe.md`; it sets the `compile` default | Main | `scripts/probe_torch_compile.py`, `pyproject.toml` |
| 1a | Migration 013 (`model_registry`, `model_activation`, `model_votes`, `article_relevance`, `meta_scores` ALTER + triggers) + migration test + `test_migrate` lists | Worker 1 | `db/migrations/013_models.sql`, `tests/test_migration_013.py`, `tests/test_migrate.py` |
| 1b | `ModelsCfg` + `configs/models.yaml` (defaults, the 9 slots `svm, llm, mlp, cnn1, cnn2, transformer, polymarket, meta, market_transformer`, resources, news quota) + `gpu`/`multigpu` markers | Worker 2 | `common/config.py`, `configs/models.yaml`, `pyproject.toml` (markers), `tests/test_config_models.py` |
| 1c | Market labels (`market_cash` for SPY + BTC), registry sync per label name, hand-computed + no-lookahead tests | Worker 3 | `labels/barrier.py`, `labels/build.py`, `configs/labels.yaml`, `tests/test_labels_market.py` |
| — | Dom's check of step 1 (light), commit | Dom | |
| 2a | `models/registry.py` (save/load `models/<name>/<version>/`, sync, activate, pin check) + `models/slots.py` (contracts + 5 stubs) | Worker 1 | `models/registry.py`, `models/slots.py`, `tests/test_models_registry.py`, `tests/test_models_slots.py` |
| 2b | `news/quota.py` (dedup first, SVM P desc, `released_at` asc, PIT) | Worker 2 | `news/quota.py`, `tests/test_news_quota.py` |
| 2c | **Wiring** (coupled, so Main does it): first the bit-for-bit tests, then the chain in `run_rules_daily`, the rules read `meta_scores`, the re-run reloads them, stale slot → NO TRADE, `runs.model_versions` | Main + Helper (tests) | `execution/cycle.py`, `tests/test_exec_slots.py` |
| — | Dom's check of step 2, commit | Dom | |
| 3 | **Trainer core** (coupled): `device` (pure picker), `scaler` (fit on train only + leak test), `loader`, `trainer` (AdamW fused, clip, autocast, compile auto, early stop, seeds), `calibrate` (temperature on log T via LBFGS; isotonic reusing baseline's), `split` (wraps `validation.splits.walk_forward` + `check_training`). Toy model trains on CPU in default tests, CUDA under `gpu` | Main + Helper (tests) | `models/train/{device,scaler,loader,trainer,calibrate,split}.py`, `tests/test_train_*.py` |
| — | Dom's check of step 3, commit | Dom | |
| 4a | `augment.py` (stationary block bootstrap with label recompute, mixup with soft labels; train rows only) | Worker 1 | `models/train/augment.py`, `tests/test_train_augment.py` |
| 4b | `memmap.py` (temp + `os.replace` into a hashed name, read-only open, retry delete) + `resources.py` (psutil RAM cap, free VRAM, blackout window, `CUDA_VISIBLE_DEVICES` launcher) | Worker 2 | `models/train/{memmap,resources}.py`, `tests/test_train_resources.py` |
| 4c | `parallel.py` (single-process PP stages + EP experts, 12:8) + parity tests (`multigpu`) + `features/transforms.py` hook with an identity transform + no-lookahead test | Worker 3 | `models/train/parallel.py`, `features/transforms.py`, `tests/test_train_parallel.py`, `tests/test_transforms.py` |
| V | **Verify:** CR1 → Debugger 1 (correctness, the bit-for-bit path, NO TRADE), CR2 → Debugger 2 (spec + hard rules: PIT, append-only, config numbers, no random splits, cross-platform), QA (full `pytest` incl. `gpu`/`multigpu`, `ruff`) → Main loops until clean | Sonnet ×5, Main | |
| G | **Exit gate:** one paper daily cycle through all stubs (18:30 run on the live DB); two toy jobs at once, one per GPU, inside the RAM cap; PP parity across both GPUs. Report → handoff | Main | |
| S | Dom scores; push on his OK | Dom | |

All subagents run on Sonnet. Main commits after each check, staged by name. Every step ends with `pytest` + `ruff` clean.
Phase 6 work (Mon probe, step G restart) runs alongside; Phase 7 doesn't touch `execution/` except `cycle.py` in 2c,
which is done **after** the Mon probe so the probe runs on known code.
