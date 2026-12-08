# Questioning: Phase 11 · Go-live gate

> Ask Dom **one question at a time**. Record each answer under the question as `**A:**`. When every question is answered, write `docs/components/11_go_live.md`, covering interfaces, config keys, tests and acceptance criteria.
> Spec reference: Validation (go-live gate)

1. After 3 months of paper trading, what are the live-capital size and the ramp schedule?
   **A:** Start live capital at **$10,000** (matching the paper trading account). No fixed ramp schedule committed yet — ramp will be decided after observing the 3-month paper-trading run and the final model suite's actual performance. Target framing: ~30%/yr for a hands-off risk posture, and an aggressive stretch goal of ~30% in 2 months during the paper run (with a strong 1-month proof already encouraging), while keeping capital-size ramp decisions discretionary post-paper review (config-driven capital/ramp tiers ready when enabled).
2. Who flips the switch, and how (a config flag plus a separate live key, with a confirmation step)?
   **A:** Only Dom, via a configurable flag (e.g., `live` profile / `go_live.enabled: true`) combined with separate live brokerage API keys in `.env` and an explicit manual confirmation step (never automatic). Keep the live-credential validation and execution adapter **broker-agnostic** behind the broker interface — live trading may use a brokerage other than Alpaca Markets, so do not hard-code Alpaca-only key formats or endpoints for live mode.
3. What is the kill switch, and what are the manual-reset procedures?
   **A:** A CLI kill switch (e.g., `python -m qt.go_live.kill` / `--flatten` optional) that immediately persists a halted state in DB (`engine_state`), cancels open orders (with optional flatten-to-cash flag), and blocks any new order placement across all scheduled jobs until cleared. Manual reset is lightweight and directly Dom's choice — a simple CLI resume command (`--resume` with reason logged to `risk_events` / `engine_state`) without heavy multi-step hoops.
4. Any extra criteria beyond the spec's (drawdown under 1.5× backtest worst, IC within 1 SE)?
   **A:** Yes:
   - Must **not be losing on a weekly basis** at the end of the 3-month paper window (net positive paper return and non-negative weekly win-rate / trailing weekly P&L — no persistent weekly bleed).
   - Explicitly measure **down-market / S&P 500 resilience** (excess return vs `SPY` overall and specifically during `SPY` down weeks/periods): performing strongly while the S&P 500 is falling is a key confidence / green-light signal on the go-live scorecard.
