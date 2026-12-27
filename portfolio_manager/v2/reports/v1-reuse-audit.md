# Portfolio Manager v1 -> v2 Reuse Audit (Task R0)

High-value pure Python / reference utilities in `portfolio_manager/v1/` available as design references (decoupled from Postgres):
- `v1/src/qt/collect/http.py`: `HostRateLimiter` + `HttpClient` backoff/Retry-After pattern.
- `v1/src/qt/common/calendar.py`: `exchange_calendars` (`XNYS`) early-close & previous/next session helpers.
- `v1/src/qt/collect/pit.py`: Battle-tested `known_time` (`released_at`) rules for bars, ALFRED vintages, SEC EDGAR `acceptanceDateTime`, SoSoValue T+1 settlement, FOMC/CPI schedules.
- `v1/src/qt/collect/{alpaca,fred,edgar,sosovalue,yfin,calendars}.py`: API pagination, ALFRED 2000-vintage windowing, SEC `acceptance_map`, Alpaca `PK` guard & 15m SIP recent guard.
- `v1/configs/{cik_overrides,sector_overrides,sic_to_gics}.yaml`: Curated delisted S&P 500 CIKs and SIC->GICS mappings for D11/D12.
- `v1/src/qt/features/adjust.py`: PIT backward split/dividend adjustment.
- `v1/src/qt/execution/{broker,pricing,crypto}.py`: Reference for Alpaca `PK`/`PA` hard-lock, Decimal tick rounding, idempotent `client_order_id`, wash-trade cancel-before-replace, and crypto `stop_limit` safety order pattern.

Do NOT reuse: `v1/src/qt/db/*`, `v1/src/qt/collect/base.py`, `v1/src/qt/rules/*`, `v1/src/qt/models/*` (architectures), `v1/src/qt/dashboard/*`, `v1/src/qt/orchestrator/*`.
