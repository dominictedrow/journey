# Handoff: S36 · 2026-12-23 · Live Profitability Audit, Active Swing Turnover & Fill-Rate Fix Pack (D-100)

**Phase:** Live 10/10 Paper Operations & Portfolio Optimization, step (b) build & deploy
**Session goal:** Review Monday–Wednesday live trading after S35, run a 3-agent diagnostic audit across signal attribution, rules/turnover bottlenecks, and execution/fill rates, and ship the complete fix pack before Wednesday evening's `18:30 ET` `rules_daily` cycle.
**Outcome:** ✅ done

## What was done
- **Monday–Wednesday live inspection (`PA3F45BHP`):**
  - Confirmed Docker `qt_db` / `qt_db_backup` healthy after reboot, zero `unknown`-tier positions, gap-anchored `BTC/USD` (`-118.2 bps`) and `VTI` (`-29.3 bps`) filled cleanly, `hmm_p_stress` v2 logged `0.038` (`calm_days: 0 -> 1`), and first 2 single-stock equity orders (`BSX`, `INTU`) reached the book (`NAV = $9,642.89`, `61.6%` cash).
- **3-agent read-only diagnostic audit (`2026-12-01..2026-12-23`):**
  1. *Execution & `market_transformer@3`:* Found 9/14 context columns (`quote`/`l2`/`notional_over_adv`) were `0.0` during training (`mean=0, std=1`), causing live Alpaca IEX `q_sp ≈ 620 bps` to hit untrained random `ctx_proj` weights and blow out `INTU`'s limit (`$276.93 -> $268.18`); found `target_quantile: 0.70 -> 0.80` lifts Dec counterfactual fill rate `84.8% -> 97.0%` (`-18.9 bps` arrival slippage); traced `INTU` `0.9472`-share unprotectable stop bug and Monday's `(1655347, 7)` `object`-array `MemoryError` in `load_fundamentals` / `pit.frame_asof`.
  2. *Signal & Model Attribution:* Found `meta_learner@10` equity `c` spans `[0.4674, 0.5021]` (starving `leaders >= 0.51` and `standards >= 0.50`), equity vote leaders `vote_mlp@4` (`spy_1d r=+0.59`, `ew_3d hit=100%`) and `vote_polymarket@4` (`ew_3d rho=+1.00`) are positive while crypto signals are inverted, and `delta_mlp@1` was mutating static features (`history_days +184d`, `amihud_21d +830k`).
  3. *Rules & Turnover:* Found `sizing.py` `2c - 1` dead-zone zeroed out any candidate with `c <= 0.50` (`COF` in `satellites`), permanent `_sleeve_drift` (`crypto_risk = 0%` vs `25.5%` static allocation) forced daily `REBAL_SLEEVE` dip-buys into unstopped `crypto_core` (77% of total `-$306` drawdown), `switching_hurdle: 0.08` locked rotation forever, and Monday-only `select_anchors()` + NaN HMM resets stranded `11.3%` NAV after Monday's `features` `MemoryError`.
- **Implemented & verified the 3-domain fix pack (`D-100`) via 3 parallel builders:**
  - Masked untrained `BarContextScaler` columns, set `market_transformer.target_quantile: 0.80` (read live in `limit_price_for_order`), and rounded `0.5 <= qty < 1.0` stop-bearing equity buys to `1` whole share.
  - Fixed `sizing.py` `2c - 1` dead-zone, compared `_sleeve_drift` against effective cycle sleeve targets, cut `crypto_core` (`17.85% -> 7.5%`, `0.5×` `< SMA200` and `risk_off` scaling) while shifting `+14%` NAV to active equities (`leaders 20%`, `standards 16.5%`, `satellites 8.4%`), aligned `min_c` + Active Swing exits/rotation (`switching_hurdle: 0.008`, `risk_off.exit_days: 2`, `order_cap: 12`), backfilled empty `anchors` on Tue–Fri, and preserved `risk_off_calm_days` across `NaN` HMM days.
  - Bounded daily `load_fundamentals` lookback (4 yr pre-`bar_since`), chunked `pit.frame_asof` column-wise (`50k`/chunk), added `<50%` equity-feature coverage `NO TRADE` guard in `InputBuilder` + `cycle.py`, and masked static/structural features in `delta_mlp` with `±5×` cross-sectional robust-std clamping.
- **Read-only live DB simulation (`2026-12-22` scores, simulating `12/23` `calm_days: 1 -> 2`):** Confirmed exit `risk_off -> normal`, `anchors = ['CL', 'CTAS']`, `$1,355` trimmed from `< SMA200` `crypto_core`, and `$3,461` deployed across 9 single-stock equities (`COR`, `CL`, `SNA`, `COF`, `BSX`, `PGR`, `CVX`, `INTU`, `FSLR`) spanning all 4 equity tiers.

## Files touched
| File | Change |
|---|---|
| `configs/models.yaml` | `market_transformer.target_quantile: 0.7 -> 0.8` |
| `configs/rules.yaml` | Reallocated `+14%` NAV from passive crypto to active equities, aligned `min_c`, Active Swing rotation/exits, `crypto_core` trend/`risk_off` scales, `exit_days: 2`, `order_cap: 12` |
| `src/qt/common/config.py` | Added backward-compatible `RiskOffModeCfg.crypto_core_scale` and `RulesCfg.crypto_core_below_sma200_scale` |
| `src/qt/models/market_transformer/{data,job}.py` | `BarContextScaler.untrained_ctx_mask` zeroing untrained quote/L2 columns; live `target_quantile` lookup |
| `src/qt/execution/{pricing,cycle}.py` | Whole-share rounding (`0.5..0.99 -> 1`) on stop-bearing equity buys; propagate `tier` + `InputBuilder.stale_feeds` |
| `src/qt/rules/{sizing,tiers,modes,engine,inputs}.py` | Fixed `2c - 1` dead-zone, Tue–Fri empty-anchor backfill, NaN HMM calm-streak preservation, effective-target `_sleeve_drift`, `crypto_core` trend/`risk_off` scaling, `<50%` equity feature coverage `NO TRADE` guard |
| `src/qt/db/pit.py`, `src/qt/features/build.py` | Chunked column-wise `frame_asof` (`50k` rows) + bounded 4-yr pre-`bar_since` `load_fundamentals` lookback |
| `src/qt/models/llm/infer.py`, `src/qt/models/delta_mlp/{data,job}.py` | Static/structural feature mask + `±5×` cross-sectional robust-std clamping in `delta_mlp` |
| `tests/test_*` (14 files, 3 new) | Unit & integration coverage for all fixes (`test_pit.py`, `test_delta_mlp.py`, `test_exec_cycle.py`, updated rules/exec/MT/features suites) |

## Tests
- Command: `python -m ruff check .` → `All checks passed!`
- Command: `python -m pytest tests/test_rules_*.py tests/test_exec_*.py tests/test_market_transformer.py tests/test_crypto_l2.py tests/test_pit.py tests/test_delta_mlp.py tests/test_features_foundation.py tests/test_llm_infer.py tests/test_config.py -q`
- Result: **253 passed, 0 failed** (`94.46s`), plus `tests/test_features_build.py` (**14 passed, 0 failed**).

## Decisions made (also in DECISIONS.md)
- D-100: Full-Chain Live Profitability, Active Swing Turnover & Fill-Rate Fix Pack.

## Experiments (also in EXPERIMENTS.md)
- None (live execution/rules/data/inference hardening; active model checkpoints unchanged).

## State of the system
- DB: migrations applied up to **018**; live paper trading active (`10 / 10` trained models, `0` stubs).
- Scheduler running? **yes** (`\quant_trader\scheduler`, restarted after commit).
- Git: branch `vibe/quant_trader`, committed and pushed to `origin/vibe/quant_trader`.

## Blockers / surprises
- `market_transformer@3`'s `BarContextScaler` had `mean=0, std=1` on 9 untrained quote/L2 columns because daily OHLCV training passed `quote=None, l2=None`; live Alpaca IEX wide spreads (`~620 bps`) were multiplying into untrained random weights until masked today.
- Crypto vote heads (`vote_cnn1@6`, `vote_polymarket@4`, `vote_transformer@4`) are flat/inverted on live Dec crypto while equity `vote_mlp@4` and `vote_polymarket@4` are genuinely positive — cutting `crypto_core` and shifting `+14%` NAV to active equities aligns capital with where live model IC actually lives.

## Next exact task
1. **Monitor Wednesday `2026-12-23` 18:30 ET `rules_daily` + Thursday `2026-12-24` (early-close session) `exec_place`:** Verify mode flips `risk_off -> normal`, `crypto_core` trims cleanly, `anchors` (`CL`/`CTAS`) and active equities (`leaders`/`standards`/`satellites`) fill at ~`q80` limits, and whole-share stops arm on every active equity fill.
2. **Next model quality upgrade (when ready):** Retrain/clean up crypto vote heads (`vote_cnn1`, `vote_polymarket`, `vote_transformer`) and consider retraining `meta_learner` once `delta_mlp` clean deltas accumulate.
3. **Operational carry-overs:** Market-hours (`10:00–15:15 ET`) `$1` live smoke test (`QT_LIVE_SMOKE=1 python -m pytest tests/test_live_smoke.py -s`); confirm first `exec_preopen` with single-stock equity holdings (`D-075`).

## Questions to ask Dom next session
- How did Wednesday night's `rules_daily` proposals and Thursday's 09:45 ET fills look across the new single-stock equity book?
- Ready to design a separate standalone S&P intraday (`spy_intraday`) research repo/module once the daily book is humming?
