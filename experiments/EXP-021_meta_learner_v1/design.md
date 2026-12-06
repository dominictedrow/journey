# EXP-021: Phase 10a Meta Learner v1 (12L × 8H × 256d cross-asset transformer + isotonic calibration)

## Design (pre-registered)
- **Date / phase / session:** 2026-12-06 / Phase 10a / S25
- **Hypothesis:** A 12-layer bidirectional cross-asset SDPA transformer (`d=256, 8 heads`, ReLU FFN with Kaiming-normal init, shared scalar head `s` + held-out isotonic calibration `s -> c`) operating on the weekly screened equity list (~80 stocks) + ETFs + crypto pool (~130 tokens/day) with strictly OOF Phase 9 votes, LLM features, raw features, filtered HMM regime probs + quadrant, and portfolio weight beats the EXP-001b momentum baseline (`equity IC +0.001, crypto IC -0.005, ECE 0.004`) on walk-forward OOS rank IC and calibration.
- **Why it matters:** First end-to-end v1 of the Phase 10a Meta Learner replacing `stub_meta@1` once verified against the EXP-001b bar.
- **Data:**
  - `data/vote_panel` (`2016-01-01..2025-11-30`, strictly `< holdout.start = 2025-12-01`), `universe_weekly` + ETFs + crypto pool, `model_votes (kind='oof')` (`vote_mlp v1`, `vote_polymarket v1`; gated/pending vote slots marked `available=0`), `labels (meta_target, label)`.
- **Splits:**
  - Expanding quarterly walk-forward (`validation.splits.walk_forward`), purge + 5-day embargo, `val_frac = 0.15`, `cal_frac = 0.10`, both `decision` and `known` strictly `< 2025-12-01`.
- **Baseline to beat:** EXP-001b momentum baseline (`equity IC +0.001, crypto IC -0.005`).
- **Model / config:** `configs/models.yaml` (`slots.meta` + `meta:`: `layers: 12, heads: 8, d: 256, activation: relu, huber_delta: 0.5, seeds: 3, calibration: isotonic, gpu: 0`).
- **Metrics:** OOS masked Huber loss, cross-sectional Spearman rank IC, isotonic-calibrated Brier / log loss / ECE on `label != 0`.
- **Decision rule:** RETAIN (eligible for `meta` slot activation after EXP-002/EXP-003 ablations) if OOS rank IC beats EXP-001b and calibrated log loss beats prior; REJECT otherwise.
- **Leak checks:** Strict `kind='oof'` guard (`OOFLeakError` on any live/holdout vote), fold-local `MetaScaler` fit on `inner.fit` only, isotonic fit on `inner.cal` only.
