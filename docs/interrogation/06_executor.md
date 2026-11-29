# Questioning: Phase 6 · Executor (Alpaca paper)

> Ask Dom **one question at a time**. Record each answer under the question as `**A:**`. When every question is answered, write `docs/components/06_executor.md`, covering interfaces, config keys, tests and acceptance criteria.
> Spec reference: Execution layer

1. **D-003:** whole shares only, so broker-side GTC stops work, or fractional with daily re-armed DAY stops?
   **A:** Fractional: it lets sizing be more exact (Dom, 2026-11-29, D-061). So stops are DAY orders re-armed every session; Q2 has to be re-asked on that basis.
2. **Equity stops:** fixed stops as `stop` orders and Leaders as `trailing_stop` (GTC; auto-cancelled after 90 days, so the executor renews them). OK?
   **Re-asked after D-061:** fractional orders are DAY-only (no GTC, no trailing_stop).
   **A:** Re-arm DAY stops (Dom, 2026-11-29). In each session's pre-open cycle the executor places a DAY `stop` for every held position. For Leaders it works out the trailing level each cycle and replaces the stop with a new DAY stop. There is one code path for all positions.
3. **Crypto stops (D-004):** use stop_limit, with the limit how far below the stop? Trailing done by the executor each cycle?
   **A:** ATR-scaled (Dom, 2026-11-29): limit = stop − k × ATR, with k in config (proposed default k = 0.5 × the daily ATR(14) the rules engine already uses). It is a GTC stop_limit that rests at the broker 24/7. The executor moves it each cycle for trailing (D-004), and if the stop_limit isn't filled it falls back to a market sell on the next cycle.
4. **Pre-open check:** what counts as a "large news_shock" on a held name (top 5%?) before the price transformer exists?
   **A:** Stress only until Phase 8 (Dom, 2026-11-29). For now only a stress-score move > 1 triggers a re-run; there is no news trigger. Once the LLM exists (Phase 8), add news_shock_pct ≥ 0.95 on a held name, the same top-5% bar the asymmetric tier already uses. Accepted gap: an overnight shock on a held name is handled only by its stop until then.
5. **The machine has to be awake at 09:00, 09:45 and 15:30 ET.** Is the Mac on during market hours until the Windows move?
   **Re-asked:** Windows has been home since D-047, so the question is now how the Windows PC stays awake for 06:00, 06:45 and 12:30 PT.
   **A:** Never sleep plus a missed-cycle alert (Dom, 2026-11-29). Dom sets the PC to never sleep on AC power. The executor sends an ntfy alert when a cycle is late or missed, and flags any position whose DAY stop isn't armed. No wake-timer code.
6. **Reconciliation:** if Alpaca positions differ from the DB, halt the cycle and alert, or trust Alpaca?
   **A:** Trust Alpaca and auto-sync the DB (Dom, 2026-11-29). The cycle carries on trading. To keep the append-only rule, the sync appends a reconciliation event (the diff, the run_id, and Alpaca's state) rather than overwriting history. Every mismatch is logged at WARNING so lost fills or duplicate orders still show up in the weekly report.
7. Should the weekly slippage report be Markdown in `reports/`?
   **A:** Yes (Dom, 2026-11-29). A weekly scheduler job writes `reports/slippage/YYYY-Www.md`: one summary table by asset class and order type, the 10 worst fills, and the reconciliation mismatches from Q6. It sends an ntfy alert when realised slippage is above the modeled cost by more than a config threshold.
8. **(Added in S15.)** Entry limit price before the price transformer exists (q70 arrives in Phase 7)?
   **A:** Prior close − k × ATR for buys, prior close + k × ATR for sells (Dom, 2026-11-29). k is in config (proposed default 0.25). This is a passive limit that tries to imitate q70's ~70% fill rate without a model. Phase 7 swaps in q70 behind the same function. The measured fill rate goes in the weekly report, because it can drift from EXP-001's VWAP fill assumption.
