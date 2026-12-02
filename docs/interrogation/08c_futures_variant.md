# Questioning: Phase 8c · Futures variant (NQ + ES)

> Ask Dom **one question at a time**. Record each answer under the question as `**A:**`. When every question is
> answered, write `docs/components/08c_futures_variant.md`.
> Origin: Dom, 2026-11-30 (D-074). "Instead of choosing how to manipulate the portfolio, the entire ML pipeline just
> trades NQ and SPY futures. A different version of the pipeline, with all the same inputs and different outputs."

## What it is
- **Same:** collectors, features, news models (8a/8b), the vote models (9) and the meta learner (10). Every input is
  unchanged.
- **Different:** the outputs. There's no portfolio allocation over stocks, ETFs and crypto. The output is a position
  in two contracts: Nasdaq-100 (NQ) and S&P 500 (ES; "SPY futures").
- It runs beside the main pipeline as a second variant and doesn't replace it.

## Known constraints (found 2026-11-30)
- **Alpaca has no futures trading.** Its trading API covers stocks, options and crypto only, so the
  `PaperBroker` path can't place these orders.
- **Account size.** One full NQ contract is about $20 × 21,000 ≈ $420k notional, and its margin is tens of thousands
  of dollars, so it doesn't fit the $10k paper account. The micros (MNQ $2/pt, MES $5/pt) do.
- **Data.** `NQ=F` (yfinance) is already collected as context (`configs/collect.yaml`), and `ES=F` isn't yet.
  yfinance continuous series splice the roll, so labels need a roll rule.
- **It can't run before Phase 10.** It needs the vote models and the meta learner. Only the futures labels and the
  data collection can start early, so history builds up.

## Questions
1. **Broker / fills.** (A) An in-house simulated futures book: fills from bars plus the cost model, no broker, free.
   (B) An IBKR paper account through TWS/IB Gateway: real paper fills, but it needs an IBKR account and a new
   adapter. (C) Another broker's sim (Tradovate, NinjaTrader). Recommended: A now, B before any go-live talk.
   **A:** (A) an in-house simulated book: fills from bars plus the cost model. Revisit IBKR before any go-live. (Dom, 2026-12-01)
2. **Contracts.** Micros (MNQ, MES), which fit $10k, or full-size, which don't? Recommended: micros.
   **A:** Micros, MNQ ($2/pt) + MES ($5/pt). The multiplier lives in config. (Dom, 2026-12-01)
3. **Output shape.** Per contract: (A) direction only (long / flat / short at a fixed size), (B) direction + size from
   the meta probability (vol-targeted), or (C) a target exposure from −1 to +1? Is shorting allowed (it's free in futures)?
   **A:** (A) direction only: long / flat / short, 1 contract when in. Shorting is allowed. (Dom, 2026-12-01)
4. **Horizon + labels.** The same next-session / triple-barrier horizon as the main pipeline, on NQ/ES returns? Do
   the vote models get new heads trained on futures labels, or do we map the existing per-asset votes (e.g. QQQ/SPY,
   index members) onto the two contracts?
   **A:** New futures heads. The vote models and the meta learner get a head trained on NQ/ES triple-barrier
   labels, and its 3 classes map directly to short / flat / long. (Dom, 2026-12-01)
5. **Holding.** Daily (enter near the open, exit by the close, or hold overnight)? The futures session is almost
   24 h, so when is decision time T: the 18:00 ET build or the 09:00 pre-open?
   **A:** Intraday is the default: decide pre-open, enter 09:30, flat by 16:00 ET. **Also try holding overnight**
   (decide at 18:30, hold to the next decision) as a pre-registered EXP against the intraday default. The hold mode
   is a config value. (Dom, 2026-12-01)
6. **Roll.** Roll on a fixed day before expiry (e.g. 8 days before, the usual ES/NQ roll), or by volume crossover?
   **A:** Fixed, 8 days before the 3rd-Friday expiry (the days are a config value). The continuous label series is
   back-adjusted at those roll dates, so the roll gap never shows up as a return. (Dom, 2026-12-01)
7. **Rules engine.** Which Phase 5 rules carry over (breakers, vol target, NO TRADE on stale feeds, stress score)?
   What are the new limits (max contracts, a daily loss stop)?
   **A:** NO TRADE on stale feeds, the stress score and the breakers all carry over. On top of them:
   - at most 1 MNQ and 1 MES open;
   - a protective stop at k × ATR from entry, checked on 1-min bars;
   - a daily loss stop at X% of equity that flattens and blocks entries until the next session.
   k and X live in config. Stress doesn't force flat: a short stays allowed in risk-off. (Dom, 2026-12-01)
8. **Scoring.** What does it have to beat? Buy-and-hold MES/MNQ, and the main pipeline's Sharpe over the same window?
   **A:** It's kept if its OOS Sharpe after 1× costs beats buy-and-hold MES/MNQ over the same exposure window
   (intraday or overnight). The main pipeline's Sharpe is reported beside it but doesn't decide.
   (Dom, 2026-12-01)

**Questioning complete (2026-12-01). Spec: `docs/components/08c_futures_variant.md`.**
