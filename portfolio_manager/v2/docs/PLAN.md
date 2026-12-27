# Portfolio Manager build plan

Dec 27, 2026 · @Dom

## The plan in brief

Build all the code and collect all the data at the same time, then train only after the data passes a gate that you sign. The build runs in Google Antigravity, with subagents working in parallel on separate files.

**Hands-off build:** one prompt runs Waves 0 to 2 with no check-ins. Agents use the placeholder settings, log anything that needs you in `reports/waiting-for-dom.md`, and keep going. They stop at the data gate and wait for your OK. The build leaves both graphics cards alone, so other work can keep running.

1. **Wave 0, foundations.** Three agents set up the repo, freeze the data formats and make fake data for testing.
2. **Wave 1, parallel build.** 32 tasks run side by side: 13 collect data, 15 write model code and 4 build the trading system.
3. **Wave 2, check and join.** Fresh agents audit the data, hunt for leaks and run the whole pipeline on fake data.
4. **Data gate.** Nothing trains on real data until every required dataset passes and you sign.
5. **Wave 3, training.** Six stages, limited by your two graphics cards.
6. **Wave 4, testing.** Agents that didn’t build the models try to break the results.
7. **Wave 5, paper trading.** The full system runs with fake money.

**Why this is fast:** once the data formats are frozen, model code doesn’t have to wait for downloads.

**Why it stays accurate:** no agent approves its own work, each file has one owner, and training is locked in code.

## Flowchart

![Diagram: Three branches of scores decide what to trade, how much and at what price (pipeline flowchart · 21 models in 5 groups)](images/chart-f0c89522979636bf.png)

+ 21 models, one run every other day
+ Raw data, stored with the time it became known · news, candles, order books, macro, sentiment, earnings, open positions
+ News
  + News filter · text encoder
  + Market decider · hierarchical transformer
  + Four news LLMs · equity risk, crypto risk · sector moves, coin moves · one base, four adapters
+ Price 1: market trackers
  + S&P tracker · TimeXer
  + International tracker · graph attention + GRU
  + Crypto tracker · Mamba-style
  + Commodity tracker · mixture of experts
  + Fat cap tracker · MASTER-style
+ Macro
  + Crypto risk score · TabPFN
  + Global health score · masked autoencoder
  + GDP projection · MIDAS regression
  + Consumer well-being · state-space model
+ Final: pick and size
  + Asset decision · LightGBM ranker: buy the top, short the bottom
  + Investment amount · reinforcement learning: dollars per pick
+ Price 2: price each order
  + Chart history · Kronos-small: direction
  + Order book tracker · fill-probability model
  + Trajectory generator · diffusion, 100 paths
  + Combined verdict · multi-head MLP
+ Alpaca order: dollars + entry, take profit and stop loss (highlighted) · closes at take profit, stop loss or day 14, whichever comes first
+ Raw data, stored with the time it became known → News
+ Raw data, stored with the time it became known → Price 1: market trackers
+ Raw data, stored with the time it became known → Macro
+ News filter → Market decider
+ Market decider → Four news LLMs
+ S&P tracker → International tracker
+ International tracker → Crypto tracker
+ Crypto tracker → Commodity tracker
+ Commodity tracker → Fat cap tracker
+ International tracker → Global health score
+ Global health score → GDP projection
+ News → Final: pick and size
+ Price 1: market trackers → Final: pick and size
+ Macro → Final: pick and size
+ Asset decision → Investment amount
+ Asset decision → Price 2: price each order
+ Chart history → Order book tracker
+ Chart history → Trajectory generator
+ Chart history → Combined verdict
+ Order book tracker → Combined verdict
+ Trajectory generator → Combined verdict
+ Combined verdict → Alpaca order: dollars + entry, take profit and stop loss
+ Investment amount → Alpaca order: dollars + entry, take profit and stop loss

The drawing shows the main path. Three kinds of links are left off to keep it readable: trackers also share scores with later trackers they don’t sit next to, market and risk scores also feed Price 2, and raw data also feeds the Final and Price 2 models. The wiring table below has every link.

## Wiring table

Agents build from this table. An input not listed here is a mistake. “Score” means the model’s output, and “change” means a raw past price change.

| ID | Model | Scores it receives | Raw data it receives |
| --- | --- | --- | --- |
| N1 | News filter | None | All articles since the last run |
| N2 | Market decider | N1 | Filtered articles |
| N3 | Equity risk LLM | N1, N2 | Equity articles, FOMC, CPI, sentiment and positioning |
| N4 | Crypto risk LLM | N1, N2 | Crypto articles, FOMC, CPI, sentiment and positioning |
| N5 | Sector increase LLM | N1, N2 | Same as N3 |
| N6 | Coin increase LLM | N1, N2 | Same as N4 |
| P1 | S&P tracker | None | SPY candles, commodity and crypto changes, tracker set |
| P2 | International tracker | P1 | 9 ETF candles; S&P, commodity and crypto changes; tracker set |
| P3 | Crypto tracker | P1, P2 | BTC, ETH and SOL candles; S&P, international and commodity changes; tracker set |
| P4 | Commodity tracker | P1, P3 | 6 commodity candles; S&P, crypto and international changes; tracker set |
| P5 | Fat cap tracker | P1, P2, P4 | 10 stock candles; S&P, international and commodity changes; tracker set |
| X1 | Crypto risk score | None | Dollar, MOVE, crypto performance, ETF positioning, commodity changes, inflation, unemployment, liquidity, foreign central banks |
| X2 | Consumer well-being | None | Dollar, SOFR, inflation, liquidity, real estate, unemployment, rates, sentiment and positioning |
| X3 | Global health score | P2 | Full macro set |
| X4 | GDP projection | X3 | Full macro set |
| F1 | Asset decision | N1 to N6, P1 to P5, X1 to X4 | One row per asset, S&P change, portfolio status |
| F2 | Investment amount | N1 to N6, P1 to P5, X1 to X4, F1 | S&P change, cash, open positions |
| O1 | Chart history | F1, N3, N4, P1 to P5, X1, X2, X3 | The asset’s candles |
| O2 | Order book tracker | F1, O1, N3, N4, P1 to P5, X1 | Recent order book |
| O3 | Trajectory generator | F1, O1, N3, N4, P1 to P5, X1 | The asset’s candles, recent order book |
| O4 | Combined verdict | O1, O2, O3 | None |

**Tracker set:** volume, earnings, interest rate movement and global liquidity.

**Full macro set:** dollar value, interest rate movement, real estate, ETF positioning, crypto performance, earnings, DAT (digital asset treasury) prices, MOVE index, investor sentiment and positioning, SOFR, inflation, global liquidity, FOMC, CPI, unemployment, and foreign central bank sentiment and rates.

## Design spec

### Goals and trading rules

The system finds trades in S&P 500 stocks and crypto coins, sizes them and prices the orders. Learned scores make the decisions, with only a few fixed rules.

- **Schedule:** one run every other day. Orders go out separately.
- **Holding period:** 2 to 14 calendar days, with a typical trade lasting about 6.
- **Exits:** each trade closes at take profit, stop loss or day 14, whichever comes first. If day 14 is a weekend or holiday, close stocks on the last trading day before it. Cancel leftover exit orders first.
- **Direction:** stocks can be bought or shorted. Coins can only be bought, so a bearish coin is skipped.
- **Shorts:** the account needs at least $2,000 in equity, the stock should be on Alpaca’s easy-to-borrow list, and each short has a fixed size cap.
- **Repeat picks:** skip an asset that is already held.
- **Disagreements:** skip a pick when the ranker and the chart analyzer disagree on direction.
- **Skipped markets:** when the decider turns off a market, its scores become a learned “missing” value plus a 0/1 flag.
- **Alt coins:** unlocked only when the crypto risk score is bullish enough.

### Rules for every label

- The label is always a **future** price move. The past move is an input, never the label.
- “Scaled” means divided by the asset’s normal move over the same length of time, measured only from earlier data.
- 5 trading days for stocks equals 7 calendar days for crypto, and 10 equals 14.

### News models

**N1. News filter**

- **Output:** relevance from 0 to 1 per article
- **Architecture:** fine-tuned text encoder (ModernBERT or DeBERTa class)
- **Label:** relevance scores from an AI labeling agent that sees only the article and its date
- **Build notes:** keep every article’s score. Later models use it as a weight, not just a cutoff.

**N2. Market decider**

- **Output:** two yes/no answers, crypto and equities
- **Architecture:** hierarchical transformer. One part reads articles, and a second reads across them in time order.
- **Label:** crypto is a yes if BTC’s scaled 7-calendar-day move rises past the cutoff. Equities are a yes if the S&P’s scaled 5-day move passes the cutoff in either direction.
- **Build notes:** multiply article vectors by N1’s score. Two switches give “both” and “none” for free.

**N3 and N4. Risk LLMs**

- **Output:** one risk-on score per market
- **Architecture:** one shared LLM (4B to 9B, 4-bit), a LoRA adapter for each, and a regression head
- **Equity label:** the S&P’s next 10-day return divided by its volatility over those days
- **Crypto label:** an alt coin basket’s next 14-calendar-day return minus BTC’s
- **Build notes:** average the output tokens, weighting each article by its N1 score. Sort by relevance and cut to fit the context.

**N5 and N6. Increase LLMs**

- **Output:** projected percent change per sector (N5) or per coin (N6)
- **Architecture:** the same base LLM with two more adapters and a multi-output head
- **Label:** each sector’s next 5-day return, or each coin’s next 7-calendar-day return

### Price 1 trackers

All five read 2 days of 30-minute candles and about 60 daily candles for their own assets. That is 26 half-hour candles for stocks and 96 for crypto. Aim for 50,000 to 1 million parameters each.

**P1. S&P tracker**

- **Output:** one score
- **Architecture:** TimeXer, with SPY as the main series and everything else as outside variables
- **Label:** the S&P’s scaled 5-day move

**P2. International tracker**

- **Assets:** China, Japan, EU, UK, Germany, India, South Korea, Canada, Taiwan
- **Output:** one score per ETF
- **Architecture:** a GRU per ETF, then graph attention between countries
- **Label:** each ETF’s scaled 5-day move

**P3. Crypto tracker**

- **Assets:** BTC, ETH, SOL
- **Output:** one score
- **Architecture:** Mamba-style state-space model
- **Label:** the average of the three coins’ scaled 7-calendar-day moves

**P4. Commodity tracker**

- **Assets:** gold, silver, oil, copper, coffee, sugar
- **Output:** one score per commodity, plus their average as the market score
- **Architecture:** mixture of experts, with small convolutional networks (TCNs) as experts and a gate that sees which commodity it is
- **Label:** each commodity’s scaled 5-day move
- **Build notes:** log how often each expert is used, so you notice if one takes over

**P5. Fat cap tracker**

- **Assets:** NVIDIA, Alphabet, Meta, Broadcom, Amazon, Microsoft, Tesla, Apple, Micron, AMD
- **Output:** one score per stock
- **Architecture:** a small MASTER-style transformer. S&P, international and commodity scores go into its market gate.
- **Label:** each stock’s scaled 5-day move minus the S&P’s

### Macro models

**X1. Crypto risk score**

- **Output:** one score
- **Architecture:** TabPFN, which reads the training table as context
- **Label:** BTC’s scaled move over 20 trading days (28 calendar days)
- **Build notes:** check the license before trading real money with it

**X2. Consumer well-being**

- **Output:** one score
- **Architecture:** variational state-space model with one hidden trend
- **Label:** none
- **Build notes:** tie its direction to a consumer sentiment series so it can’t flip when retrained

**X3. Global health score**

- **Output:** 1 to 4 numbers
- **Architecture:** masked autoencoder, plus a step that shrinks its vector
- **Label:** none. It learns by filling in hidden inputs.
- **Build notes:** tie the main number to a reference series, such as world industrial production

**X4. GDP projection**

- **Output:** projected GDP change for China, Japan, the EU, the UK, Germany, India, South Korea, Canada, the US and Taiwan
- **Architecture:** MIDAS regression, which blends daily, monthly and quarterly data
- **Label:** GDP growth as first published

### Final models

**F1. Asset decision**

- **Output:** a ranking of S&P 500 stocks and approved coins. The top is for buying and the bottom stocks are for shorting.
- **Architecture:** LightGBM ranker
- **Label:** each asset’s next return, over 5 trading days or 7 calendar days
- **Build notes:** every asset needs its own row with recent returns, volatility, volume, sector and earnings. Market scores alone are the same for every stock and can’t rank them. Use the S&P 500 list as it stood on each date.

**F2. Investment amount**

- **Output:** dollars per pick, long or short, plus cash
- **Architecture:** SAC reinforcement learning (PPO as the backup)
- **Label:** none. The reward is risk-adjusted profit after costs.
- **Build notes:** the simulator must include spreads, overnight gaps, overlapping trades and the day-14 exit. Until O4 is trained, it uses the starting exit levels below.

### Price 2 models

**O1. Chart history**

- **Output:** the chance of bullish, bearish or neutral
- **Architecture:** Kronos-small (24.7M parameters, up to 512 candles) with a small head that also reads the scores
- **Label:** which comes first: take profit, stop loss or the time limit (10 trading days or 14 calendar days)

**O2. Order book tracker**

- **Output:** the chance of a fill at each price, then the best price from a rule that weighs fill chance against savings
- **Architecture:** fill-probability survival model
- **Label:** whether, and how fast, an order at each price would have filled
- **Build notes:** build two input modes: full depth, and best bid and ask only. That way stocks work with free data.

**O3. Trajectory generator**

- **Output:** about 100 price paths over the full hold. Stocks use 130 steps of 30 minutes; crypto uses 168 steps of 2 hours.
- **Architecture:** conditional diffusion (CoFinDiff style)
- **Label:** none. It learns from real past paths.
- **Build notes:** include overnight jumps. Compare against a GARCH simulation.

**O4. Combined verdict**

- **Output:** entry price, take profit and stop loss
- **Architecture:** multi-head MLP on a summary of the paths, fill chances and direction
- **Label:** the profit or loss each set of levels would have made at prices you could actually have traded
- **Starting levels:** take profit at 2.8 times the asset’s normal daily move, stop loss at 1.4 times
- **Build notes:** predict positive distances, then flip them for shorts, so the levels are always in a valid order

## Shared rules for every agent

These are frozen in Wave 0. An agent that needs one changed must stop and ask the orchestrator.

### Repo layout

```
portfolio-manager/
  AGENTS.md              short rules every agent loads
  docs/PLAN.md           this plan, exported as Markdown
  .agents/agents/        the subagent definitions
  configs/               assets.yaml, rules.yaml, one file per model
  contracts/             data formats and validators
  data/                  raw/, clean/, features/, labels/ (never in Git)
  src/ingest/<source>/   one folder per data agent
  src/features/          shared feature code
  src/labels/            label builders
  src/models/<id>/       one folder per model: n1, p1, x1...
  src/baselines/         CatBoost versions and the scoring tools
  src/backtest/          simulator and costs
  src/live/              run script, orders, exit watcher
  tests/                 mirrors src/
  reports/               data checks, training results, audits
```

### Data formats

Store everything as Parquet and read it with DuckDB, because 32GB of memory won’t hold it all at once.

| Table | Required columns |
| --- | --- |
| Series (prices, macro, sentiment) | asset\_id, event\_time, known\_time, field, value, source |
| Articles | article\_id, published\_time, known\_time, symbols, headline, body, source |
| Order book | asset\_id, time, side, level, price, size, source |
| Labels | asset\_id, run\_time, label\_name, value, label\_end\_time |
| Scores | run\_time, model\_id, output\_name, asset\_id, value, missing\_flag, fold\_id, trained\_through |

### Rules that prevent leaks

1. **Every row has a known\_time.** That is when you could first have seen it, not the period it describes. All joins use known\_time at or before run\_time.
2. **All times are UTC.** Convert for display only.
3. **Use first-published macro numbers,** never later revisions.
4. **Fit scalers on training data only.**
5. **Leave a gap** between training and test data as long as the label: 10 trading days for most models, 20 for X1.
6. **Later models train only on out-of-fold scores.** Each score’s trained\_through date, plus the gap, must come before its run\_time.
7. **The final test period stays sealed.** Agents can’t open it until Wave 4.

### Rules for working in parallel

1. Each task owns the files listed for it and edits nothing else.
2. Each agent works in its own Git worktree and branch.
3. A different agent verifies every task.
4. Finished means the tests pass and a short report is saved in `reports/`.
5. Commits use only Dom’s name, with no agent as author or co-author.
6. API keys live in `.env`. Agents never print, copy or commit them.
7. Only Alpaca **paper** keys go on the machine until Wave 5 is finished.

### The training lock

Every training script calls one function first. It stops the script unless `reports/data_gate.json` lists every required dataset as passed and has your signature line. The only exception is a smoke test on fake data, which uses a separate command.

## Running the agents

Use **Google Antigravity**. Don’t build around Jules: it is [read-only now and shuts down on December 31, 2026](https://www.llms.blog/posts/google-jules-coding-agent-shutdown-antigravity).

### What matters for this plan

- **Reusable subagents** are Markdown files in [`.agents/agents/`](https://antigravity.google/docs/subagents/). Each sets its own role, tools and model.
- **Isolation:** start file-writing subagents in `branch` mode, which gives each one its own Git worktree.
- **Clean context:** a subagent doesn’t see the main chat, so every task prompt has to name the plan section it needs.
- **No published limit** on how many run at once. Start with 6 to 8 and add more if your PC and quota keep up.
- **Quota:** Ultra [refreshes every five hours](https://kipt.me/guides/antigravity-rate-limits) and also has a weekly cap. Cheaper Flash models stretch it much further than Pro.

### Which model for which job

| Work | Model | Why |
| --- | --- | --- |
| Orchestrator, model code, simulator | Pro | Hard to get right, expensive to redo |
| Leak and accuracy audits | Pro | One missed leak ruins every result |
| Downloaders, file checks, tests, docs | Flash | Clear tasks with clear tests |

### Setup

1. Work inside WSL2, with the repo on the Linux drive.
2. Create a private GitHub repo and copy the subagent files from the prompts section.
3. Set the permission preset to **Auto**, which auto-approves edits and keeps commands sandboxed.
4. Add Deny rules for reading `.env` and for Alpaca’s live trading address.
5. Test one small download first. If the sandbox blocks the network or the .env file, allow that one script, not everything. Then check quota with `/usage` before each wave.

### Useful commands

| Command | Use |
| --- | --- |
| `/agents` | See every subagent and its state |
| `Alt+J` | Jump to one waiting for approval |
| `k` in the agent panel | Stop a stuck subagent |
| `/boost` | Throw a team at one hard bug |

Avoid `/swarm` and `/teamwork` for the main build. They choose their own split of the work, and this plan already assigns every file.

## Build waves

![Diagram: Data, models and systems are built together, but training waits for the gate (build waves · 3 parallel lanes, 1 gate)](images/chart-2748de86f67b0d02.png)

+ Wave 0: foundations · 3 agents freeze the repo and data formats
+ Wave 1: data lane · 13 tasks · download, clean, timestamp
+ Wave 1: model lane · 15 tasks · write code, test on fake data
+ Wave 1: system lane · 4 tasks · simulator, orders, exits
+ Wave 2: check and join · 10 fresh agents audit data, build labels and run the full pipeline on fake data
+ Data gate (highlighted) · all passed + you sign?
+ Wave 3: train · 6 stages, 2 graphics cards
+ Wave 4: test · 5 agents try to break it
+ Wave 5: paper trade · fake money, real markets
+ Wave 0: foundations → Wave 1: data lane
+ Wave 0: foundations → Wave 1: model lane
+ Wave 0: foundations → Wave 1: system lane
+ Wave 1: data lane → Wave 2: check and join
+ Wave 1: model lane → Wave 2: check and join
+ Wave 1: system lane → Wave 2: check and join
+ Wave 2: check and join → Data gate
+ Data gate → Wave 1: data lane: no: fix the missing data
+ Data gate → Wave 3: train: yes: unlock training
+ Wave 3: train → Wave 4: test
+ Wave 4: test → Wave 5: paper trade

Wave 1 carries most of the work and has no waiting inside it. If a download is slow, only its own checks wait, while model and system work keeps moving.

## Tasks by wave

### Wave 0: foundations

These run mostly in order, because everything else depends on them.

| ID | Task | Owns | Finished when |
| --- | --- | --- | --- |
| W1 | Create the repo, environment, test runner and training lock | Root files, `configs/`, `src/lock.py` | Tests run, and a training script refuses to start |
| W2 | Write the data formats, validators and as-of join | `contracts/` | A test row with a future known\_time is rejected |
| W3 | Make fake data for every table, matching the formats | `tests/fake_data/` | Every validator passes on the fake data |

If the old pipeline’s repo is handy, also send one read-only agent to list any code worth reusing.

**Before Wave 1:** a verifier and a leak auditor both have to pass the data formats. The orchestrator then tags the commit `contracts-v1` and continues without waiting.

### Wave 1: data lane

Each agent owns `src/ingest/<source>/` and its tests. Every downloader must resume after a stop, respect rate limits and save the raw files untouched.

| ID | Collects | Source | Notes |
| --- | --- | --- | --- |
| D1 | 30-minute and daily candles for S&P 500 stocks (past and present members), SPY, 9 country ETFs, sector ETFs and DAT stocks | Alpaca, since 2016 | Handle splits and dividends the same way everywhere |
| D2 | Best bid, best ask and trades for a sample of stocks | Alpaca, since 2016 | Start with 50 stocks and 60 days. Full history would fill your drive. |
| D3 | 30-minute, 2-hour and daily candles for approved coins | Binance files, Alpaca | Check Binance’s license |
| D4 | Order book depth for approved coins | CryptoHFTData, since June 28, 2025; OKX, since March 2023 | Sample hours first, then estimate total size |
| D5 | 30-minute and daily candles for 6 commodities | Dukascopy | Coffee and sugar start in late 2017 |
| D6 | Stock and crypto news | Alpaca news, since 2015 | Flag articles with no body text |
| D7 | Geopolitical news and FOMC statements | GDELT, Federal Reserve | Store release times, not just dates |
| D8 | US macro: CPI, unemployment, GDP, real estate, SOFR, rates, dollar, liquidity | ALFRED | First-published values |
| D9 | Foreign policy rates and GDP | BIS, OECD, Taiwan’s statistics office | Check China and India coverage |
| D10 | MOVE, futures positioning, sentiment, crypto ETF flows | Yahoo, CFTC, AAII, Fear and Greed, SoSoValue, Farside | Use release dates |
| D11 | Company financials, and earnings against estimates | SEC EDGAR, Alpha Vantage | **Start this one first.** See the note below. |
| D12 | S&P 500 membership by date, sectors and market calendars | Public list, Alpaca | Include removed companies |
| D13 | A loader for whatever your contact sends | Paid data | Write it once the format is known |

**D11 is the slowest download.** The free Alpha Vantage key allows 25 requests a day. At one request per company, 500 companies take about 20 days, and past members add more. Get the key on day one.

### Wave 1: model lane

Each agent owns `src/models/<id>/`, its config and its tests. These run on fake data only.

| ID | Builds | Plan section |
| --- | --- | --- |
| M1 | S&P tracker (TimeXer) | P1 |
| M2 | International tracker (graph attention + GRU) | P2 |
| M3 | Crypto tracker (Mamba-style) | P3 |
| M4 | Commodity tracker (mixture of experts) | P4 |
| M5 | Fat cap tracker (MASTER-style) | P5 |
| M6 | News filter and market decider | N1, N2 |
| M7 | Shared LLM, four adapters and their heads | N3 to N6 |
| M8 | Crypto risk score and GDP projection | X1, X4 |
| M9 | Consumer well-being and global health | X2, X3 |
| M10 | Asset decision (LightGBM ranker) | F1 |
| M11 | Investment amount (SAC) | F2 |
| M12 | Chart history and order book tracker | O1, O2 |
| M13 | Trajectory generator and its GARCH baseline | O3 |
| M14 | Combined verdict | O4 |
| M15 | CatBoost baselines and shared scoring tools | All trackers |

**Finished when:**

- It accepts exactly the inputs in the wiring table and returns the right output shape.
- It can memorize 32 fake examples, which proves it can learn.
- Missing values and skipped branches don’t crash it.
- Saving and loading gives identical outputs.
- It runs on the processor with a tiny version of the model. Graphics card memory is checked after you OK training.

### Wave 1: system lane

| ID | Builds | Owns | Finished when |
| --- | --- | --- | --- |
| S1 | Trade simulator with spreads, gaps, shorting, overlapping trades and all three exits | `src/backtest/` | Ten hand-worked trades match to the cent |
| S2 | Run script that calls all 21 models in order | `src/live/run.py` | It finishes on fake data with either market switched off |
| S3 | Alpaca paper orders, shorting checks and the day-14 close | `src/live/orders.py` | A paper order opens and closes correctly for a long and a short |
| S4 | Crypto exit watcher that runs around the clock | `src/live/watcher.py` | It exits correctly after a restart or a lost connection |

For S4, Alpaca can’t link crypto exits. Keep a stop-limit order at Alpaca as protection, and have the watcher cancel it before taking profit. Your PC has to stay on while coins are held.

### Wave 2: check and join

None of these agents built what they check. Checks start as each task finishes, so nobody waits for the slowest download.

| ID | Task | Finished when |
| --- | --- | --- |
| C1 to C4 | Audit the data: prices, news, macro, order books | Gaps, duplicates and odd values are listed, and 20 random rows per source match the original site |
| C5 | Audit known\_time on every source | Every sampled row could really have been seen at that time |
| C6 | Build the price, barrier and fill labels | 20 labels worked by hand match |
| C7 | Label article relevance for the filter | 5,000 articles are labeled, and a second agent agrees on most of a 500-article sample |
| C8 | Join features and check for leaks | Shuffled labels score no better than chance |
| C9 | Merge all branches | The full test suite passes on the main branch |
| C10 | Run the full pipeline on fake data | News to paper order, with no manual steps |

For C7, the labeling agent may remember what happened after an old article. Tell it to judge only the article and its date, and give it no price data.

### Wave 4: test

| ID | Task | Finished when |
| --- | --- | --- |
| T1 | Walk-forward backtest after costs | A report for each year, not just the total |
| T2 | Hunt for leaks | It has tried shuffled dates, delayed inputs and removed features |
| T3 | Remove one model at a time | You know which of the 21 models help |
| T4 | Stress test bad periods, wide spreads and missed fills | The worst loss is known |
| T5 | Open the sealed test period once | The result is reported, good or bad |

### Wave 5: paper trade

Run the full system on Alpaca paper trading for at least 30 finished trades. One agent writes a report after each run comparing fills, exits and scores against the backtest. You decide if and when to use real money.

## Data gate

Training on real data stays locked until every required row passes its audit. Sign by adding your name and the date to `reports/data_gate.json`.

| Dataset | Minimum to pass | Feeds |
| --- | --- | --- |
| Stock and ETF candles | 2016 to now, including removed S&P 500 companies | P1, P2, P5, F1, O1, O3 |
| Crypto candles | BTC and ETH since 2017, other coins from their listing date | P3, X1, O1, O3 |
| Commodity candles | All six, each from its earliest date | P4 |
| News | 2016 to now, with publish times | N1 to N6 |
| Relevance labels | 5,000 articles, double-checked | N1 |
| FOMC and US macro | 2016 to now, first-published values | N3 to N6, all macro models |
| Foreign rates and GDP | All ten economies, or a written list of gaps | X1, X3, X4 |
| Sentiment, positioning, MOVE | 2016 to now where it exists | N3 to N6, X1 to X4 |
| ETF positioning | Crypto fund flows since January 2024, missing before that | X1, X3, X4 |
| Earnings | Actual results and release times for every company | Trackers, F1, X3, X4 |
| S&P 500 membership and sectors | 2016 to now | F1 |
| Order books | Crypto depth, plus one stock option below | O2, O3 |
| Labels | All price, barrier and fill labels pass the hand check | Every labeled model |

### Two choices only you can make at the gate

- [ ] **Stock order books:** wait for your contact’s depth data, or approve starting with free best bid and ask
- [ ] **Earnings estimates:** wait for all of them, or approve starting with actual results only

The build doesn’t wait on either choice. It reports “ready with free data” as soon as the free versions pass, and keeps collecting the rest. You can OK training then, or wait for the full data. If you start early, only the affected models need retraining later.

## Training order

Subagents can’t speed this part up much, because your two graphics cards set the pace. One trainer agent manages a queue with one job per card, while other agents score finished models and prepare the next stage.

| Stage | Models | RTX 5070 (12GB) | RTX 5060 (8GB) | Processor |
| --- | --- | --- | --- | --- |
| 0 | Baselines |  |  | CatBoost for every tracker |
| 1 | N1, P1, X1, X2 | N1 | P1, X1, then X2 |  |
| 2 | N2 to N6, P2 to P5 | N2, then the four adapters | P2, P3, P4, P5 in order |  |
| 3 | X3, X4 |  | X3 | X4 |
| 4 | F1, F2 | F2 |  | F1 |
| 5 | O1, O2, O3 | O1, then O3 | O2 | GARCH baseline |
| 6 | O4 |  | O4 |  |

Card placements are estimates. Confirm them with a short memory test on each card as the first job after your OK.

### How each stage runs

1. Train on an expanding window. For example, train on 2016 to 2018 and score 2019, then train on 2016 to 2019 and score 2020.
2. Save those out-of-fold scores. They are the only scores the next stage may use.
3. Compare against the baseline on validation data.
4. An auditor that didn’t train the model signs off, and the stage is frozen.

### The sealed test period

Reserve the most recent stretch, at least six months. It must start after the training cutoff of every pretrained model used, including the LLM, Kronos and the text encoder. That is the only fair test of the news models.

News scores from before the LLM’s cutoff may be too good, because the LLM may remember what happened. Also train a copy with company names and dates hidden, and compare the two.

### When to keep a model

| Model | Must beat |
| --- | --- |
| Trackers | CatBoost, in most of the yearly tests |
| Filter | Simple keyword counts |
| Decider | Always answering “both” |
| News LLMs | A basic sentiment score |
| Asset decision | Ranking by recent returns |
| Investment amount | Equal-sized positions |
| Trajectories | GARCH simulation |
| Combined verdict | The fixed 2.8 and 1.4 starting levels |

If a model loses, use its baseline and move on. Treat direction accuracy above 60% on 5-day moves as a likely leak, and audit it before celebrating.

## Prompts to paste

First export this plan as Markdown and save it as `docs/PLAN.md`. The drawings may not come through, but the wiring table carries the same links.

### AGENTS.md

```
# Rules for every agent
- Read docs/PLAN.md, section "Shared rules for every agent", before starting.
- Edit only the files your task owns. If you need another file changed, stop and report it.
- Never change contracts/ after the contracts-v1 tag.
- Never train on real data unless reports/data_gate.json is signed.
- Never sign the gate yourself. Only Dom's "OK to train" prompt allows it.
- Never use the graphics cards before the gate is signed.
- If you need Dom, log it in reports/waiting-for-dom.md and move to other work.
- Never open the sealed test period.
- Never open, print or commit .env. Scripts load keys from it. Use paper trading keys only.
- Join data on known_time, never on event_time.
- Commit as the repo owner only. Add no co-author lines.
- If something is missing or fails, say so plainly. Never invent data or results.
- Finish with a report in reports/<task-id>.md: what you built, test output, known gaps.
```

### .agents/agents/data-builder.md

```
---
name: data-builder
description: Builds one data downloader for one source, tasks D1 to D13.
tools:
  - read_file
  - write_file
  - edit_file
  - run_command
mainAgent: false
model: flash
commandExecutionPolicy: sandbox
---
You build one downloader. Read your task row and the data formats in docs/PLAN.md.
Check the source's current docs for limits and license, and record both in your report.
The downloader must resume after a stop, respect rate limits, keep raw files unchanged
and set known_time correctly. Download a one-week sample first, validate it and estimate
the full size. If a download would pass 20 GB or leave under 50 GB free, keep the
sample, log it in reports/waiting-for-dom.md and finish the rest of the task.
```

### .agents/agents/model-builder.md

```
---
name: model-builder
description: Writes and tests the code for one model task, M1 to M15. Never trains on real data.
tools:
  - read_file
  - write_file
  - edit_file
  - run_command
mainAgent: false
model: pro
commandExecutionPolicy: sandbox
---
You build one model. Read its entry in the Design spec and its row in the Wiring table.
Use exactly those inputs. Work only with tests/fake_data. Write the network, loss, data
loader, training script behind the training lock, scoring script and tests. Meet every
"Finished when" point for the model lane. Prefer the paper's official code when its
license allows, and note the license in your report.
```

### .agents/agents/system-builder.md

```
---
name: system-builder
description: Builds the simulator, run script, orders and exit watcher, tasks S1 to S4.
tools:
  - read_file
  - write_file
  - edit_file
  - run_command
mainAgent: false
model: pro
commandExecutionPolicy: sandbox
---
You build one part of the trading system. Follow "Goals and trading rules" exactly.
Use Alpaca paper trading only. Assume the connection can drop at any moment. Never leave
a position without a planned exit.
```

### .agents/agents/verifier.md

```
---
name: verifier
description: Independently checks one finished task it did not build.
tools:
  - read_file
  - run_command
mainAgent: false
model: flash
commandExecutionPolicy: sandbox
---
You check someone else's work and do not fix it. Rerun the tests yourself. Compare the
result with the task's "Finished when" points in docs/PLAN.md. Try three inputs the
builder probably didn't consider. Reply PASS or FAIL, with evidence for each point.
```

### .agents/agents/leak-auditor.md

```
---
name: leak-auditor
description: Hunts for future information leaking into features, labels, folds or tests.
tools:
  - read_file
  - run_command
mainAgent: false
model: pro
commandExecutionPolicy: sandbox
---
Assume there is a leak and try to find it. Check known_time joins, revised macro data,
scalers, fold gaps, trained_through dates, S&P 500 membership and overlapping labels.
Shuffle labels and delay inputs by one day to see what changes. Do not fix anything.
Report each problem with the file, the line and a small example that proves it.
```

### Build everything, then wait

```
You are the orchestrator. Read docs/PLAN.md in full. Run Waves 0, 1 and 2 to the end
without checking in with me. Then stop at the data gate and wait. Do not train on real
data and do not use the graphics cards.

Wave 0: run W1, W2 and W3 in order. Use the placeholder settings in the plan. When a
verifier and a leak-auditor both pass the data formats, tag contracts-v1 and continue.

Wave 1: start D11 first. Then keep 6 to 8 subagents running, mixing the data, model and
system lanes. Use data-builder for D tasks, model-builder for M tasks and system-builder
for S tasks. Give each one branch isolation, its task ID and the plan sections to read.
Send a verifier when each task finishes. On FAIL, return the evidence to a builder, up
to 3 times. After that, log it and move on. Merge only on PASS. Skip D13 until I add
the paid data.

Wave 2: start each check as soon as the tasks it needs have passed.

If you need me (a missing key, a blocked site, a license question, a very large
download), add it to reports/waiting-for-dom.md and keep working on everything else.
Never work around a block or invent data. Update reports/status.md after every task.

When nothing is left to do, fill in reports/data_gate.json without signing it. Then give
me one summary: what works, what failed, what is still downloading, what needs me, and
whether we are ready to train with free data or with all data. Then wait.
```

### Continue after a pause or a quota limit

```
You are the orchestrator. Read docs/PLAN.md, reports/status.md and
reports/waiting-for-dom.md. Check that every task marked done really passes its tests.
Then continue Waves 0 to 2 from where they stopped, under the same rules as before.
Stop at the data gate and wait for my OK to train.
```

### Check the gate again later

```
Fill in reports/data_gate.json from the audit reports. For each required dataset, give
the date range, row count, known gaps and PASS or FAIL. Use a leak-auditor to confirm
it. Show me anything that failed and the two choices I need to make. Do not sign it.
```

### OK to train

```
OK to train. I have read the gate report and approve training with [free data / all data].
Sign reports/data_gate.json with my name and today's date.

First run a short memory test of each model on its assigned graphics card. Then run the
training order in docs/PLAN.md, one stage at a time, with at most one job per card.
While a job trains, use subagents to score finished models and prepare the next stage.
After each stage, run a leak-auditor, compare against the baselines and save the table.
Continue if the audit passes. Stop and tell me if it finds a leak or a job keeps failing.
Do not open the sealed test period.
```

## What only you can do

### Before Wave 0

- [ ] Get free keys for Alpaca (paper), FRED, Alpha Vantage and SoSoValue
- [ ] Send your contact the data request from the [design doc](https://claude.ai/artifact/Ds1pGxGkdQz7CzNR5ok1dX)
- [ ] Check free drive space. Order books and quotes are the largest files.

### Placeholder settings

The defaults below are placeholders in `configs/rules.yaml`. The build uses them as they are unless you change them first. You can still edit them before training. The cutoffs can be tuned later on validation data.

| Decision | Placeholder default |
| --- | --- |
| Coins the ranker can pick | BTC, ETH, SOL, plus alts that are on Alpaca and have at least 3 years of candles |
| Decider says “none” | No new trades that run. Open trades keep running. |
| Decider cutoff | 0.25 of a normal move |
| Alt coin unlock | Crypto risk score in its top 40% |
| Largest single short | 3% of the account |
| DAT stocks | Strategy (MSTR), plus others you choose |

### Main risks

| Risk | What the plan does |
| --- | --- |
| Agents claim success on broken code | A separate verifier reruns every test |
| Future data leaks into training | known\_time on every row, plus a leak audit at every stage |
| Agents overwrite each other | One owner per file and separate worktrees |
| Quota runs out mid-wave | `reports/status.md` lets a new session pick up where the last one stopped |
| 21 models hide which ones work | Every model has a baseline, and Wave 4 removes them one at a time |
| News models look better than they are | A sealed test period after the LLM’s cutoff |
| Crypto exits fail while the PC is off | A stop-limit order stays at Alpaca, though a fast drop can skip past it |

## Sources

**Antigravity and Google AI Ultra**, checked December 27, 2026

- [Antigravity docs: custom subagents](https://antigravity.google/docs/subagents/)
- [Antigravity multi-agent guide](https://orbtile.com/guides/google-antigravity-multi-agent)
- [Antigravity command list](https://devhints.io/antigravity)
- [Antigravity rate limits](https://kipt.me/guides/antigravity-rate-limits)
- [Jules shutdown dates](https://www.llms.blog/posts/google-jules-coding-agent-shutdown-antigravity), read only as a search extract

**Design and data**

- [Portfolio Manager design doc](https://claude.ai/artifact/Ds1pGxGkdQz7CzNR5ok1dX), with links for every data source
- [Candidate architectures](https://claude.ai/artifact/5LukKwPPy9e8tukmFYBFEd), with the research behind each model
- [Original Lucid chart](https://lucid.app/lucidchart/6709f923-f819-43cf-a363-dc2845d14e57/edit)

Task counts, card placements, cutoffs and pass marks are planning choices, not measured results.
