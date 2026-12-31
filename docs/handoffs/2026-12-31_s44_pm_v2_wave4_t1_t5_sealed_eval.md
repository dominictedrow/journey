# Handoff — Session 44 (`2026-12-31`): `portfolio_manager/v2` Wave 4 `T1`–`T5` Pre-Sealed & One-Shot Sealed Evaluation

- **Checkpoint:** `v50` (`D-109`, `EXP-035`)
- **Branch:** `vibe/quant_trader` (frozen pre-`T5` commit `18a54ce` pushed to `origin/vibe/quant_trader`)
- **Sealed Holdout (`2026-06-28 .. 2026-12-28`):** **OPENED ONCE (`T5`, zero retuning)**
- **Live Production Services:** `\quant_trader\scheduler` (`Running`), Docker `qt_db` (`:54320`, healthy) & `qt_db_backup` (`:54321`, healthy) — untouched throughout.

## What Was Done
1. **Committed & Pushed `EXP-034` (`18a54ce`):** Secret-scanned (`0` hits), explicitly staged `71` files, committed and pushed to `origin/vibe/quant_trader` before opening the sealed holdout.
2. **Wave 4 `T1`–`T4` Pre-Sealed Evaluation (`portfolio_manager/v2/src/backtest/wave4_t1_t4.py` -> `reports/W4_T1_T4_presealed.{json,md}`):**
   - `2024–2026-H1` (full stack with `O4`): **`+67.76%`** (`2024 +35.43%` SR `1.224`, `2025 +6.15%`, `2026-H1 +16.70%` SR `1.196`); `O4` ablation proved **`+29.7 pp`** lift (`-22.38%` vs `-52.11%`).
   - `2022` bear market (pre-`O4`, fixed vol exits, high crypto churn) lost `-52.53%`, pulling the full `2022–2026-H1` total to `-22.38%`.
3. **Wave 4 `T5` One-Shot Sealed Evaluation (`portfolio_manager/v2/src/backtest/wave4_t5_sealed.py` -> `reports/W4_T5_sealed.{json,md}`):**
   - Ran frozen `18a54ce` (`13/21` `KEEP` + `8/21` live baseline adapters) sequentially across `52/52` twice-weekly XNYS closes (`2026-06-29 .. 2026-12-24`, `cuda:0`, `9,754s`, `0` errors).
   - **Result (`\$1,000` Paper, `1×` costs):** `\$1,000.00 -> \$824.94` (**`-17.51%`**, Sharpe `-1.987`, Sortino `-2.392`, Max DD `19.87%`, `21` trades: `3` TP / `14` SL / `2` Day-14 / `2` EoD, `28.6%` win rate, `\$2.47` costs) vs `SPY +0.47%` (`11.62%` MDD) and `BTC/USD -17.80%` (`50.27%` MDD).
   - **What worked vs what hurt:** `N2` kept crypto OFF `52/52` runs (completely sidestepping BTC's `50.3%` drawdown), and `F1` median 5d Rank IC was `+0.0191` (`52.0%` positive runs, mean `-0.0214`), but concentrated `20%`-NAV single-stock entries with tight `O4` stop-losses suffered `14/21` stop-outs in the choppy sideways `2026-H2` equity tape.

## Next Steps
1. On Dom's OK: commit and push Wave 4 `T1`–`T5` scripts, reports, and `v50` governance files.
2. Follow Dom's decision on `portfolio_manager/v2`: hold `T6` paper gate, run forward shadow paper on `PA3BRJ...`, or address the `O4` stop-out concentration / `F1` sparsity in a `v2.1` design (evaluated on fresh forward paper data).
