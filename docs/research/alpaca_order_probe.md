# Alpaca paper order probe (06 build plan step 0)

Raw results, appended by `scripts/probe_alpaca_orders.py`.

## `market` · 2026-11-30 17:38 UTC

| Step | Result | Detail |
|---|---|---|
| account_number | PA prefix ok | PA... (9 chars) |
| CRASH | HttpError | GET data.alpaca.markets/v2/stocks/quotes/latest -> HTTP 403 |

## `market` · 2026-11-30 17:55 UTC

| Step | Result | Detail |
|---|---|---|
| account_number | PA prefix ok | PA... (9 chars) |
| fractional DAY limit buy | accepted (pending_new) | {'id': 'a14db48d-573b-4605-95c9-f6e8da81339f', 'qty': '0.01', 'type': 'limit', 'time_in_force': 'day', 'order_class': ''} |
| duplicate client_order_id (raw POST) | REJECTED 422 | {"code":40010001,"message":"client_order_id must be unique"} |
| spy1: $5 fractional market buy | accepted (pending_new) | {'id': '46011ecb-34fa-4fb2-a883-5d909369e5f6', 'qty': '0.0068', 'type': 'market', 'time_in_force': 'day', 'order_class': ''} |
| spy1: filled | yes | 0.0068 |
| fractional DAY stop sell (market hours) | accepted (new) | {'id': 'b2df77db-9462-4478-a562-60e77f3be266', 'qty': '0.0068', 'type': 'stop', 'time_in_force': 'day', 'order_class': ''} |
| fractional stop after 3 s | new |  |
| plain limit buy on held name, stop resting | REJECTED 403 | {"code":40310000,"existing_order_id":"b2df77db-9462-4478-a562-60e77f3be266","message":"potential wash trade detected. use complex orders","reject_reason":"opposite side market/stop order exists"} |
| bracket buy (1 share) on held name, stop resting | accepted (pending_new) | {'id': '5b4fa8aa-00ed-40c5-afed-afebc4f2dd63', 'qty': '1', 'type': 'limit', 'time_in_force': 'day', 'order_class': 'bracket'} |
| market sell sent right after the stop cancel | accepted (pending_new) | {'id': '56272dd0-b7fd-4a9d-bac6-df980c437a0f', 'qty': '0.0068', 'type': 'market', 'time_in_force': 'day', 'order_class': ''} |
| stop cancel completed after | 1500 ms | canceled |
| spy1 sold | yes |  |
| 0.0001 BTC market buy | REJECTED 403 | {"code":40310000,"message":"cost basis must be \u003e= minimal amount of order 10"} |
| BTC position after fee | 0 | buy not filled |
| spy2: $5 fractional market buy | accepted (pending_new) | {'id': '36e4a956-6de6-42ff-aafd-7c8b38b97157', 'qty': '0.0068', 'type': 'market', 'time_in_force': 'day', 'order_class': ''} |
| spy2: filled | yes | 0.0068 |
| cancel_probe_orders | 0 cancelled |  |

## `crypto` · 2026-11-30 20:01 UTC

| Step | Result | Detail |
|---|---|---|
| 0.0003 BTC market buy | accepted (pending_new) | {'id': 'c4eda859-f9d4-4cf6-a751-35eb8eca23d6', 'qty': '0.0003', 'type': 'market', 'time_in_force': 'gtc', 'order_class': ''} |
| BTC position after fee | 0.00029925 | filled |
| crypto GTC stop_limit sell | accepted (new) | {'id': '746c1e55-8a36-41d0-8e14-f10c88937e67', 'qty': '0.00029925', 'type': 'stop_limit', 'time_in_force': 'gtc', 'order_class': ''} |
| BTC market sell (flatten) | accepted (pending_new) | {'id': '84f2ce0f-321c-4b95-987b-edb763871ccf', 'qty': '0.00029925', 'type': 'market', 'time_in_force': 'gtc', 'order_class': ''} |
| BTC flattened | yes | 0 |

## Pre-open run dropped (D-075, 2026-12-01)

The paper reset to $10k (new account `PA3F45...`, created 2026-12-01 02:43 UTC) removed the probe's SPY, so a
pre-open stop would only have been rejected for lack of shares. The 09:00 `exec_preopen` job places fractional DAY
stops on real positions, so its first run with holdings answers the question. A rejected stop raises the watchdog
alert. `data/probe/state.json` is set back to 0 so no one runs `preopen` against an empty account by mistake.
