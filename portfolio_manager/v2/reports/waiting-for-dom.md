# Waiting for Dom

Items tracked through Waves 0–2 and Data Gate remediation (`2026-12-28`).

## Resolved Data Gate Scope Choices (Recorded by Dom on 2026-12-28)
- [x] **Stock order books (`D2`):** `approve_free_top_of_book_snapshots` — Backfilled `50` cross-sector S&P 500 stocks × `60` XNYS sessions (`2026-10-01..2026-12-24`) with O2-bucket-aligned RTH sub-bursts (`147,202` L1 quote rows + `362,698` trade rows).
- [x] **Earnings estimates (`D11`):** `approve_edgar_actuals_only` — Backfilled `775 / 777` historical & current S&P 500 tickers (`729` SEC CIKs, `1,740,059` sanitized financial rows with exact UTC `acceptanceDateTime`). `ALPHA_VANTAGE_API_KEY` remains optional for future upgrade.
- [x] **Pre-April-2026 historical news (`D6` / `D7` / `D11`):** Supplemented `2016–2026` with `95,364` strictly PIT SEC EDGAR Form 8-K corporate event filings (`data/clean/d11_earnings/articles_8k.parquet`), merged with `331,674` full-body Alpaca News articles (`2026-04-29..2026-12-28`), `2,444` deduplicated GDELT headlines, and `91` FOMC statements into unified `data/clean/articles.parquet` (`429,573` articles spanning `2016-01-04..2026-12-28`).
- [x] **Free-tier upstream boundaries (`D4`, `D5`, `D10`):**
  - `D4`: Streamed `105` daily OKX 400lv archives (`35` continuous days `2026-11-22..2026-12-28` across `BTC/USD`, `ETH/USD`, `SOL/USD`) into `3,034,000` clean 10-level L2 rows (`0.101 GB` on disk, `<< 20 GB` cap).
  - `D5`: Repaired Yahoo `1d` OHLC envelope inversions (`0` remaining) and floored April-2020 negative WTI settlements to `0.01` in clean Parquet; retained full `2016–2026` `1d` + 60-day Yahoo `30m` bars.
  - `D10`: Fixed CFTC holiday/shutdown release timestamps and `move_index` US bond-market close timestamps; HTTP-403-blocked `aaii_bull_bear` treated as optional missing feature (local file drop-in hook ready).

## Next Human Gate Required Before Wave 3 GPU Training
- [ ] **Data Gate Sign-Off (`reports/data_gate.json`):** All **13 / 13** datasets are now `"status": "PASS"` (`"ready_to_train_free_data": true`), and `signed_by` / `signed_date` remain `null` as required by `AGENTS.md`. Reply **`"OK to train"`** whenever you want to sign `reports/data_gate.json` and unlock Wave 3 dual-GPU real-data model training for `portfolio_manager/v2`.

## Standing Pre-Wave-5 Notes (Non-Blocking for Wave 3 Training)
- **[M8 / X1 TabPFN License]:** `configs/models/x1.yaml` pins `model_version: v2` (Apache-2.0 + attribution) with a runtime guard blocking non-commercial v2.5+ weights. Confirm license before real-money trading.
- **[D3 Binance Vision License]:** `data.binance.vision` historical klines are CC BY-NC-SA 4.0 (free for research and personal trading with your own funds; commercial products/redistribution prohibited without enterprise license).
- **[S3 Live Market-Hours Paper Bracket Smoke]:** Isolated `$1,000` Alpaca paper account (`PA3BRJ...` in gitignored `portfolio_manager/v2/.env`) is configured with `allow_fractional_equities: true` and hybrid whole-share native bracket / sub-share `DAY` + RTH watcher exits. Run 1 live market-hours paper smoke test before Wave 5 paper deployment.
