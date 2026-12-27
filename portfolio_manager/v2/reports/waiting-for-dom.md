# Waiting for Dom

Items logged automatically during the hands-off Waves 0–2 build. Agents keep building everything else and stop at the Data Gate.

## Missing API Keys
- **`ALPHA_VANTAGE_API_KEY` (Task D11 — Earnings Estimates):** Not currently set in `.env`. Per Dom's approval (2026-12-27), `D11` is running now with SEC EDGAR actuals only; add `ALPHA_VANTAGE_API_KEY` to `.env` to begin the 25 req/day estimates backfill.

## Paid / External Contact Data
- **Task D13 (Contact Paid Data):** Skipped until Dom adds the paid dataset / schema.

## Data Gate Decisions (Needed at Gate Sign-Off)
- [ ] **Stock order books:** wait for contact's depth data, or approve starting with free best bid and ask (`D2`).
- [ ] **Earnings estimates:** wait for Alpha Vantage estimates, or approve starting with SEC EDGAR actuals only (`D11`).

## Notes Logged by Agents
*(Appended below as tasks finish.)*
