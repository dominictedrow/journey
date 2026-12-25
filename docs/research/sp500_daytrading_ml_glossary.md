# Companion Technical Glossary: Post-2022 Day-Trading ML, Microstructure, S&P 500 Mechanics & Stochastic Time-Series Terminology

**Purpose:** This glossary translates every specialized mathematical operator, market-microstructure concept, S&P 500 / 0DTE derivatives mechanic, causal leakage pathology, and paper-specific acronym from [sp500_daytrading_ml_compendium.md](file:///c:/Users/blazi/AI_projects/Vibe_models/quant_pipeline/docs/research/sp500_daytrading_ml_compendium.md) into plain English alongside its exact technical meaning. Like the compendium, this document is strictly explanatory and makes zero architectural or pipeline prescriptions.

---

## How to Use This Glossary
- **Sections 1–6** group concepts thematically so related terms clarify one another, explaining each term in **Plain English** first and **Technical Role in the Papers** second.
- **Section 7** provides a rapid **A–Z Paper & Model Decoder** summarizing every named 2022–2026 architecture and benchmark from the compendium in 1–2 sentences.

---

# 1. Market Microstructure, Order Books & Execution Mechanics

### Adverse Selection & Post-Fill Markout
- **Plain English:** Getting filled on a resting limit order *specifically because* a better-informed or faster trader knows the price is about to move against you.
- **Technical Role:** Measured by **post-fill markout**: for a passive buy filled at price $p_{\text{fill}}$ at time $\tau$ (side $s = +1$), the markout over horizon $W$ (e.g., 1 second to 1 minute) is $s \cdot (m_{\tau + W} - p_{\text{fill}})$. Negative markout indicates a **toxic fill**—the market ran right through your resting bid and kept dropping. Passive execution models (`Competing-Risks Mamba`, `PULSE`, `DGM-PIA`) explicitly separate benign liquidity-providing fills from toxic fills.

### Amihud Illiquidity & Realized Bipower Amihud (`RBPAmihud`)
- **Plain English:** How much the price moves per dollar of trading volume—a quick gauge of how "thin" or illiquid a stock currently is.
- **Technical Role:** Classical daily Amihud divides absolute daily return $|R_d|$ by daily dollar volume, which breaks intraday when a news jump occurs on light volume. `RBPAmihud` replaces $|R_d|$ with intraday **Bipower Variation** ($\sqrt{\frac{\pi}{2}\sum |r_i||r_{i-1}|}$) divided by rolling dollar volume, stripping discontinuous news jumps so only genuine continuous book thinness is measured.

### Bid-Ask Bounce Aliasing
- **Plain English:** The illusion of predictable zig-zag price reversals caused simply by alternating buyer-initiated trades hitting the ask and seller-initiated trades hitting the bid, even while the true fair price hasn't moved at all.
- **Technical Role:** If spread is $s$, raw trade-to-trade price changes have mechanical lag-1 correlation $\rho_1 \approx -0.5$ ($\operatorname{Cov}(\Delta P_t, \Delta P_{t-1}) = -s^2/4$). Models trained to predict raw last-trade returns often report $15\%\text{--}25\%$ out-of-sample $R^2$ purely by predicting the next bounce across the spread—an edge that loses $100\%$ in live trading once you pay the spread.

### Closing Auction Imbalance (`NOII` / `NOIR` / `MOC` / `LOC` / `imb_ADV`)
- **Plain English:** In the final 10–15 minutes of the US equity session (`15:50–16:00 ET`), exchanges lock in **Market-on-Close (`MOC`)** and **Limit-on-Close (`LOC`)** orders from institutions and ETFs that *must* execute at the official 4:00 PM closing print, broadcasting live buy/sell surpluses every second.
- **Technical Role:** **Net Order Imbalance Information (`NOII`)** broadcasts paired shares $P_t$, unpaired imbalance shares $I_t$, and an indicative clearing price. `NOIR` scales $I_t / (P_t + |I_t|)$, while `imb_ADV` scales $I_t$ by 20-day Average Daily Volume. On index rebalance or options "Triple/Quadruple Witching" days, paired shares $P_t$ swell $20\times$, making `NOIR` look tiny even when `imb_ADV` signals massive directional closing pressure.

### `EDGE` Spread Estimator
- **Plain English:** A formula that estimates the hidden bid-ask spread using *only* standard Open-High-Low-Close (`OHLC`) candle bars when tick-by-tick quote feeds aren't available.
- **Technical Role:** Developed by Ardia, Guidotti & Kroencke (2024). Older OHLC spread formulas (Roll, Corwin-Schultz) collapse toward zero on 1-minute bars with few trades or flat highs/lows. `EDGE` uses Generalized Method of Moments (`GMM`) on cross-products of open-to-high/low midpoint returns and close-to-midpoint returns, remaining unbiased on sparse intraday bars and immune to overnight price gaps.

### Implementation Shortfall (`IS`), `TWAP` & `VWAP`
- **Plain English:** Benchmarks for how cheaply a bot executes a large trade.
  - **`IS` (Implementation Shortfall):** Total slippage comparing your actual average fill price against the untouched mid-price at the exact moment you decided to trade (**arrival price** $P_0$).
  - **`TWAP` (Time-Weighted Average Price):** Splitting an order evenly across time slices.
  - **`VWAP` (Volume-Weighted Average Price):** Executing proportionally to market volume across the window.
- **Technical Role:** Execution RL bots (`MacMic`, `EarnHFT`, `ORDC-CATE`) optimize basis-point (`bps`, where $1\text{ bp} = 0.01\%$) advantage over arrival price or TWAP/VWAP. *Causal warning:* Using *full-day* realized VWAP inside an intraday step reward leaks afternoon volume/prices into morning decisions.

### Intermarket Sweep Order (`ISO`) & Odd-Lot Quotes
- **Plain English:**
  - **`ISO`:** A special institutional order flag (`'F'` on the US consolidated tape) telling an exchange: *"Execute my order immediately against your book without checking if another exchange has a slightly better price—I am simultaneously sweeping those other exchanges myself."* A hallmark of urgent institutional aggression.
  - **Odd-Lot:** Orders smaller than 100 shares (e.g., 17 shares of a \$500 mega-cap stock). Historically ignored by consolidated `NBBO` top-of-book rules, modern HFTs and algorithms routinely post liquidity *inside* the official 100-share bid-ask spread using odd lots.
- **Technical Role:** Separating `ISO` sweeps and inside-spread odd lots from off-exchange retail trades dramatically sharpens order-flow toxicity features (Section 6.3.1).

### Kyle's Lambda ($\lambda$) & Trade-Time $\lambda_{\text{TT}}$
- **Plain English:** The slope linking net signed order flow to price change—how many cents a stock moves when net buyers hit it with $X$ shares or dollars.
- **Technical Role:** Measuring $\lambda$ over fixed 5-minute clock buckets mixes dead midday lulls with frenzied bursts. **Trade-Time $\lambda_{\text{TT}}$** measures price impact over blocks of fixed *dollar volume* (e.g., every $0.5\%$ of yesterday's median daily dollar volume), stabilizing impact estimates across regimes.

### Level-1 (`L1` / `BBO` / `NBBO`), Level-2 (`L2` / `MBP`) & Level-3 (`L3` / `MBO`) Data
- **Plain English:** The three tiers of order-book visibility:
  - **`L1` (`BBO` / `NBBO`):** Only the single best bid price/size and best ask price/size (on one exchange = `BBO`; aggregated across all US exchanges = **National Best Bid and Offer, `NBBO`**).
  - **`L2` (Market-By-Price, `MBP`):** Total aggregated share volume resting at the top $K$ price rungs (typically 5 or 10 levels deep on each side), e.g. `[AskPrice1, AskVol1, BidPrice1, BidVol1, ..., Level10]`. You see *total* volume per price, not individual orders.
  - **`L3` (Market-By-Order, `MBO`):** Every single atomic order message (`Add`, `Cancel`, `Modify`, `Execute`) tagged with its unique Order ID, nanosecond timestamp, price, and size (e.g., NASDAQ `ITCH` or reconstructed `LOBSTER` data).
- **Technical Role:** `L2` cannot distinguish whether 1,000 shares vanished from the best bid because a seller aggressively *hit* the bid or because a market maker nervously *cancelled* their quote; `L3` (`MBOFormer`, `LOBS5`, `LOBRE`) sees the exact difference and tracks exact queue position.

### Liquidity Withdrawal Index (`LWI`) & LOB Resilience ($\hat{\kappa}_t$)
- **Plain English:**
  - **`LWI`:** Measures how fast market makers are *pulling* (cancelling) their resting quotes relative to depth and new additions—catching "book fades" milliseconds before an aggressive breakout trade even prints.
  - **LOB Resilience ($\hat{\kappa}_t$):** How quickly resting liquidity refills after a large sweep wipes out the best price level. Fast refill ($\tau_{1/2} < 100\text{ ms}$) signals an absorbed fakeout; zero or negative recovery signals genuine liquidity exhaustion and trend continuation.

### Marketable Limit Order vs. Passive Limit Order & Price-Time `FIFO` Queue
- **Plain English:**
  - **Passive Limit Order (Maker):** Resting on your own side of the book waiting for someone else to hit you. Orders at the same price execute in **First-In, First-Out (`FIFO`)** order: `Q_ahead` is total volume ahead of you in line, and `Q_behind` is volume queued behind you.
  - **Marketable Limit Order (Taker):** A limit order priced at or across the opposite quote so it executes immediately, capped at a worst-case limit price so you don't get slipped infinitely if the book suddenly thins out while your packet is in flight (`Delayed HJB-QVI`).

### Mid-Price, Weighted Mid-Price (`wmid`) & Stoikov Markovian Micro-Price
- **Plain English:** Ways to define the "true instantaneous price" between the bid $P^b$ and ask $P^a$:
  - **Mid-Price:** Simple average $M_t = (P_t^a + P_t^b)/2$. Ignores whether 10,000 shares sit on the bid vs. 100 shares on the ask.
  - **Weighted Mid-Price (`wmid`):** $\frac{V_t^b P_t^a + V_t^a P_t^b}{V_t^b + V_t^a}$. Tilts toward the thinner side (if the bid has huge volume $V^b$ and the ask is tiny $V^a$, price is likely to tick up toward $P^a$). However, `wmid` still exhibits slight high-frequency mean-reverting noise.
  - **Stoikov Micro-Price ($P_t^{\text{micro}}$):** Models spread and queue imbalance as a discrete Markov chain and solves for the *exact expected mid-price infinitely many quote transitions ahead*, yielding a mathematically martingale (zero-autocorrelation, bounce-free) prediction target.

### Order Flow Imbalance (`OFI`) & Integrated Multi-Level OFI (`ofi^I`)
- **Plain English:** Net buying minus selling pressure inferred directly from how bid and ask prices and queue sizes change, *even when zero trades occur* (e.g., buyers piling additional limit volume onto the bid counts as positive `OFI`; sellers lowering their ask price counts as negative `OFI`).
- **Technical Role:** Formalized by Cont, Kukanov & Stoikov (`DeepOF` extends it across 10 book levels). **Integrated OFI (`ofi^I`)** combines all 10 book levels into a single scalar using the 1st Principal Component (`PCA`) weight vector fitted on the trailing 20 days, capturing ~89% of multi-level supply/demand pressure without multicollinearity.

### Relative Tick Size ($\theta = \text{tick}/P$) — Large-Tick vs. Small-Tick Regimes
- **Plain English:** How wide the minimum \$0.01 price increment is relative to a stock's share price.
  - **Large-Tick Stock** (e.g., a \$12 stock where \$0.01 is 8.3 bps): Spread is almost always locked at 1 cent with massive, deep FIFO queues at every penny level. Queue erosion is smooth and highly forecastable over short horizons.
  - **Small-Tick Stock** (e.g., a \$600 stock where \$0.01 is 0.17 bps): Spread spans many empty penny levels, quotes jump across sparse rungs, and L2 grid convolutions struggle (`LOBFrame`).

### Skew-Sniffing / Price-Reading HFT
- **Plain English:** When a market-making bot holds too much long inventory, textbook models tell it to lower both its bid and ask slightly ("skewing" its quotes) to attract buyers and deter sellers. Predatory HFTs detect that asymmetric quote shift, deduce that the bot is desperate to unload inventory, and front-run it (`DGM-PIA` learns to camouflage inventory skew).

### `SIP`, `TRF` (`Exchange == 'D'`) & Quote-Midpoint Retail Signing
- **Plain English:** In US equities, retail broker orders (Robinhood, Schwab, Fidelity) rarely go directly to public exchanges like NYSE/NASDAQ; instead, wholesalers (Citadel Securities, Virtu) internalize and fill them off-exchange by giving tiny fractions of a cent of price improvement (e.g., \$100.0012), then report the print to a **Trade Reporting Facility (`TRF`, exchange code `'D'`)** broadcast over the consolidated **Securities Information Processor (`SIP`)** tape.
- **Technical Role:** Old rules (Boehmer et al. `BJZZ`) assumed sub-penny decimals `.01–.49` meant retail sell and `.51–.99` meant retail buy—which misses ~65% of retail volume when spreads exceed \$0.01. Modern **Quote-Midpoint Signing** (Barber et al., 2024) identifies retail via off-exchange sub-penny TRF flags, then signs direction by comparing execution price against the exact NBBO midpoint at execution time $t_{\text{exec}}^-$, while delaying feature ingestion until actual `SIP` publication time $t_{\text{pub}} \ge t_{\text{exec}}$.

### Transient Price Impact & Volterra Propagator Kernel $G(t-s)$
- **Plain English:** When you buy a large slice of stock or futures, you push the price up temporarily, and as liquidity slowly refills over subsequent seconds/minutes, part of that push decays like a wake behind a boat.
- **Technical Role:** Modeled as a convolution integral $\int_0^t G(t-s) u_s\,ds$, where $u_s$ is trading speed and $G(\tau)$ is the **propagator kernel** (typically decaying as a power law $\tau^{-\gamma}$). **Gatheral's No-Dynamic-Arbitrage Condition** requires $G$ to be positive-definite so an optimizer cannot hallucinate free money via rapid pump-and-dump round-trip oscillations (`Pessimistic Volterra`, `ICON-OCnet`).

### `VPIN` (Volume-Synchronized Probability of Informed Trading)
- **Plain English:** An order-flow toxicity meter computed on equal-volume buckets rather than clock minutes, measuring how one-sided aggressive buying vs. selling has become right before liquidity providers pull their quotes (e.g., Flash Crash conditions). `Exact/Signed VPIN` replaces flawed Gaussian bulk volume approximations with exact tick/quote-signed volume imbalances.

---

# 2. Sampling Clocks, Signal Filtering, Causality & Validation Math

### Càdlàg vs. Càglàd ($t^+$ vs. $t^-$) & Filtration ($\mathcal{F}_t$-Measurable)
- **Plain English:** Pinpointing whether a variable includes or excludes the event happening at exact nanosecond $t$:
  - **$\mathcal{F}_t$-measurable:** Computable strictly from information that has already arrived at or before time $t$ (zero peek into the future).
  - **Càdlàg ($t^+$, right-continuous with left limits):** State *immediately after* event $t$ updates the book.
  - **Càglàd ($t^-$, left-continuous with right limits):** State *an infinitesimal instant before* event $t$ arrives.
- **Technical Role:** When predicting the arrival probability/hazard $\lambda^*(t_i^-)$ of trade $i$ (`S2P2`, `sd-PNHP`) or signing trade $i$ against the quote midpoint, you **must** use the *càglàd* pre-event state at $t_i^-$. Using $t_i^+$ leaks the trade's own book depletion into the input predicting that very trade!

### `CPCV` (Combinatorially Purged Cross-Validation) & Panel Purging / Embargo
- **Plain English:** Standard $K$-fold cross-validation shuffles or splits data naively, leaking overlapping multi-bar labels across train/test boundaries; standard single walk-forward testing gives you only *one* historical equity path (which could be lucky or unlucky). `CPCV` divides chronological trading sessions into $N$ sequential blocks, tests all $\binom{N}{k}$ combinations of $k$ test blocks, deletes (**purges**) any training label whose forward horizon overlaps a test block, adds a quarantine buffer (**embargo**) after each test block so rolling features reset, and stitches test blocks into $\binom{N-1}{k-1}$ distinct out-of-sample backtest equity curves.
- **Technical Role:** **Multi-Session Panel CPCV** enforces purging *simultaneously across all 500 S&P stocks* at shared timestamps—you cannot train on `AAPL` at 11:00 AM Tuesday while testing on `MSFT` at 11:00 AM Tuesday, because the shared market factor leaks straight across tickers.

### Deflated Sharpe Ratio (`DSR`), `PBO` & Paleologo's Rademacher Anti-Serum (`RAS`)
- **Plain English:** Mathematical tests that punish "backtest shopping" (trying 200 model tweaks and picking the one with the highest Sharpe ratio).
  - **`DSR` (Deflated Sharpe Ratio):** Calculates the probability that your winning backtest Sharpe ratio beats the expected maximum Sharpe of $N_{\text{eff}}$ pure-noise random trials, penalizing fat tails (kurtosis), negative skew, and return autocorrelation.
  - **`PBO` (Probability of Backtest Overfitting):** Computed via Combinatorially Symmetric Cross-Validation (`CSCV`), measuring how often the model configuration ranked #1 in-sample falls below median out-of-sample.
  - **`RAS` (Rademacher Anti-Serum):** Introduced by Giuseppe Paleologo (2025). Unlike `DSR` (which estimates how many "independent" trials you ran), `RAS` takes your entire $T \times N$ matrix of *every* trial's bar-by-bar returns, flips random $\pm 1$ Rademacher coin signs per day/block, measures the exact maximum noise Sharpe your search space can manufacture (**Rademacher Complexity** $\widehat{\mathcal{R}}_T$), and subtracts $2\widehat{\mathcal{R}}_T$ to give a distribution-free lower bound on true live Sharpe.

### Directional-Change (`DC`) Intrinsic Time, Overshoot (`OSV`) & The "ZigZag Catastrophe"
- **Plain English:** Instead of slicing charts into 1-minute or 5-minute bars, `DC` ignores time completely and ticks *only* when price reverses by at least $\delta\%$ (say $0.15\%$) from its most recent high or low. After a $\delta\%$ reversal confirms at $t_{\text{DC}}$, any further trend continuation before the *next* opposite reversal is called **Overshoot (`OS`)**. Running 10 thresholds $\delta_1 < \dots < \delta_{10}$ in parallel builds a **Multi-Threshold DC (`MTDC`)** tensor.
- **Technical Role — The ZigZag Catastrophe:** Many naive scripts plot "ZigZag" tops and bottoms at the exact peak timestamp $t^{\text{ext}}$. In real life at $t^{\text{ext}}$, *you do not know price is at a peak until later at $t_{\text{DC}} > t^{\text{ext}}$ when price has already dropped $\delta\%$!* Indexing any feature or label at $t^{\text{ext}}$ leaks a guaranteed future $\delta\%$ move.

### Epps Effect & Phantom Lead-Lag
- **Plain English:** The phenomenon where two tightly linked stocks (or `SPY` and a mid-cap S&P constituent) appear *uncorrelated* at 1-second or 10-second intervals—and where `SPY` appears to "predict" the mid-cap stock—purely because `SPY` trades 100 times per second while the mid-cap last traded 12 seconds ago!
- **Technical Role:** Using last-trade prices creates **phantom lead-lag**: the mid-cap's live `NBBO` bid/ask quotes actually already shifted 11.99 seconds ago in lockstep with `SPY`, so you cannot buy the mid-cap at its stale 12-second-old trade print. Fixes: **Quote-to-Quote NBBO midpoint synchronization** and the **Hayashi-Yoshida (`HY`)** overlapping-interval covariance estimator.

### Information-Driven Clocks (Imbalance Bars, Run Bars) & Subordinated Brownian Motion
- **Plain English:** Wall-clock 1-minute bars oversample dead lunchtime noise and undersample violent 9:30 AM or FOMC bursts. Under **Subordinated Brownian Motion**, market returns look messy and fat-tailed in clock time, but become clean and near-Gaussian when sampled every fixed unit of *information activity*.
  - **Volume / Dollar Bars:** Close a bar every $V$ shares or $\$D$ traded.
  - **Imbalance / Run Bars:** Close a bar early whenever one-sided net signed buying/selling (or consecutive buy/sell runs) exceeds statistical expectations.
  - **Adaptive-EMA Thresholding:** Prevents **bar starvation** (where one huge opening print inflates an unconstrained moving-average threshold so high that zero bars close for the next three hours).

### Meta-Labeling & `SOPS` (Sigmoid Optimal Position Sizing)
- **Plain English:** Splitting trading into two separate models:
  - **Primary Model ($M_1$):** Predicts *direction only* (`+1` long or `-1` short) with high sensitivity.
  - **Secondary Meta-Model ($M_2$):** Predicts *whether $M_1$'s current trade will actually make money after paying live spread and fees* (`1` = take trade, `0` = pass / `NO TRADE`), trained **exclusively on out-of-fold predictions of $M_1$**.
  - **`SOPS`:** Converts calibrated win probability $\hat{p}_t \in [0,1]$ into continuous position size via an S-curve with an exact **dead-zone** forcing position size $= 0$ whenever expected edge fails to clear live transaction cost hurdles.

### `MODWT`, `VMD`, `SSA` / `M-SSA` & Two-Sided De-Noising Leakage
- **Plain English:** Signal-processing methods that split a noisy price series into fast noise ripples and smoother underlying waves—and one of the single biggest sources of accidental backtest cheating in academic ML papers:
  - **`MODWT` (Maximal Overlap Discrete Wavelet Transform):** Splits a signal across dyadic time scales ($2, 4, 8, 16\dots$ bars) without downsampling. **Crucial Distinction:** One-sided *wavelet analysis coefficients* $\tilde{W}_{j,t}$ look strictly backward ($t, t-1, \dots$) and are 100% causal; **Multiresolution Analysis (`MRA`) reconstructed details** run a second synthesis pass *forward* in time ($t+1 \dots t+105$), leaking over a hundred future bars!
  - **`VMD` (Variational Mode Decomposition):** Splits a window into $K$ narrowband frequency modes via **ADMM** optimization. Running `VMD` (or `EMD` / `CEEMDAN` / Savitzky-Golay) across a whole dataset before slicing train/test windows leaks every future crash backward ($R^2 > 0.98$ mirage). **Sample-Wise `VMDNet`** runs `VMD` strictly inside each historical lookback window $[t-W+1, t]$.
  - **`SSA` (Singular Spectrum Analysis) & Wildi's `M-SSA`:** `SSA` embeds a series into a lagged Hankel trajectory matrix and decomposes via SVD; only the **bottom-right corner element** of the reconstructed matrix is strictly causal at real-time edge $t$. **Wildi's `M-SSA` (Multivariate Smooth Sign Accuracy)** designs causal real-time filters that explicitly constrain lag-1 output autocorrelation $\rho_1$ so the signal flips sign infrequently (controlling average holding time $\operatorname{HT} = \pi/\arccos(\rho_1)$ via Rice's zero-crossing formula so spread costs don't eat the edge).

### Pearson `IC` (Information Coefficient)
- **Plain English:** The cross-sectional correlation at timestamp $t$ between your model's predicted scores across all 500 stocks and those 500 stocks' actual subsequent returns. Even an `IC` of $0.03\text{--}0.06$, consistently achieved across hundreds of independent stocks/intervals net of costs, compounds rapidly in cross-sectional equity strategies.

### Tri-Timestamp Point-in-Time (`PIT`) Contract (`t_occ`, `t_wire`, `t_emb`)
- **Plain English:** Every external event (headline, SEC 8-K, Fed remark, TRF trade) actually has *three* timestamps:
  1. **`t_occ` (Occurrence / Period Timestamp):** When the underlying event happened (or the fiscal quarter ended—e.g., a Q3 13F institutional holdings file has period-end `Sept 30` even though it wasn't filed until `Nov 14`!).
  2. **`t_wire` (Publication / Receipt Timestamp):** When the packet actually hit your server over the wire.
  3. **`t_emb` (Feature / Embedding Completion Timestamp):** `t_wire` plus the milliseconds/seconds required for your speech-to-text or LLM encoder to finish computing the vector.
- **Technical Role:** Strict causality requires masking out every event where `t_emb > t_decision`.

### Triple-Barrier Labeling (`TBL`), Trend-Scanning & Concurrency Attribution
- **Plain English:**
  - **`TBL`:** Instead of asking *"Where is price in exactly 15 minutes?"* (which ignores getting stopped out 3 minutes in), you draw a box starting at entry: an upper **profit-take barrier**, a lower **stop-loss barrier** (scaled by live volatility $\hat{\sigma}_t$ with a minimum bps floor above the spread), and a right-hand **time-expiration / session-close vertical barrier**. Whichever wall price touches first (**first-passage stopping time** $\tau^*$) sets the label.
  - **Trend-Scanning:** Fits forward linear regressions across multiple candidate horizons $L \in \{5, 10, 20, 30, 60\}$ bars and labels the entry using the $t$-statistic of the strongest horizon, avoiding arbitrary stop-loss widths.
  - **Concurrency Attribution:** If 40 tick-imbalance bars fire in 90 seconds, all 40 bars share almost the exact same 30-minute forward price path. Weighting each bar by $1/\text{concurrency}$ prevents bursts of overlapping samples from dominating gradient descent.

### Volume-Centred Range Bars (`VCRB`) & Point of Control (`PoC`)
- **Plain English:** A bar closes whenever high-to-low range spans $R$ ticks (e.g., 8 ticks on `ES` futures). Instead of recording just `OHLC`, `VCRB` finds the **Point of Control (`PoC`)**—the single tick price inside that bar where the *most* volume traded—and builds a centered spatial histogram of aggressive buy/sell volume $M$ ticks above and below that `PoC`.

---

# 3. S&P 500 Index Complex, 0DTE Options & Cross-Asset Arbitrage Terminology

### `0DTE`, `SPX` / `SPXW` & `OPRA` (`SLAN` / `MLAT`)
- **Plain English:**
  - **`0DTE` (Zero Days to Expiration):** Options expiring at 4:00 PM ET *today*. Since May 2022, Cboe lists `SPXW` P.M.-settled cash options expiring every single trading day (Mon–Fri), now accounting for ~50%+ of all S&P 500 option volume.
  - **`OPRA` (Options Price Reporting Authority):** The consolidated real-time US options tick feed broadcasting quotes and trades across all US options exchanges, including trade-condition flags like `SLAN`/`MLAT` (multi-leg complex spreads such as iron condors or verticals, whose net delta/gamma impact differs starkly from outright single-leg directional bets).

### `AP` (Authorized Participant), `NSCC PCF`, `iNAV` & Operational Shorting
- **Plain English:** How `SPY`, `IVV`, and `VOO` stay glued to the actual 500 stocks in the S&P 500:
  - **`PCF` (Portfolio Composition File):** Published each morning via `NSCC`, listing the exact share quantities of all 500 stocks and cash needed to create or redeem one 50,000-share ETF creation unit.
  - **`iNAV` (Intraday Indicative NAV):** The real-time fair value of the ETF computed directly from the 500 constituent `NBBO` midpoints + `PCF` weights (official 15-second `SPY.IV` prints are too stale for intraday trading).
  - **`AP` Arbitrage & Operational Shorting:** When retail buyers push `SPY` above its 500-stock `iNAV`, **Authorized Participants** (major broker-dealers) short-sell `SPY` shares instantly to satisfy demand (**operational shorting**, utilizing T+1/T+6 ETF creation settlement windows before assembling and delivering the underlying 500-stock basket). Also, `SPY` is a legacy **Unit Investment Trust (`UIT`)** (cannot reinvest intra-quarter dividends or lend securities smoothly), whereas `IVV`/`VOO` are open-end funds—creating measurable institutional hedging vs. buy-and-hold flow wedges (`Section 6.2.2`).

### `DSPX`, `VIXEQ`, `FCIX` & Dispersion / Implied Correlation ($\bar{\rho}_{\text{imp}}$)
- **Plain English:** Index volatility (`VIX`) depends on *two* things: how volatile the 500 individual stocks are, AND whether they move *together* or cancel each other out.
  - **`VIXEQ`:** Option-implied average volatility of single S&P 500 stocks.
  - **`DSPX` (Cboe S&P 500 Dispersion Index):** Measures how much implied single-stock volatility exceeds index volatility.
  - **Implied Correlation ($\bar{\rho}_{\text{imp}} \approx 1 - \text{DSPX}^2/\text{VIXEQ}^2$):** When hedge funds pile into "dispersion trades" (selling index options while buying single-stock options like NVDA/AAPL/TSLA), $\bar{\rho}_{\text{imp}}$ gets crushed below $0.15$. If a macro shock hits, all 500 stocks suddenly drop *together* ($\rho_{\text{real}} \to 0.85+$), forcing violent index short-covering air-pockets.
  - **`FCIX` (Financial Chaos Index, Ataei et al., 2026):** Real-time realized cross-sectional variance gap $\sum w_i \hat{\sigma}_i^2 - \hat{\sigma}_{\text{index}}^2$ computed directly from 1-minute `NBBO` midquotes in $\mathcal{O}(N)$ time.

### Durrleman No-Arbitrage Conditions, `SSVI`, `PCHIP`, `GNO` & `ARBITER` (`ICNN`)
- **Plain English:** Raw 0DTE option quotes across strikes are noisy, gappy, and asynchronous. If you connect them with a naive spline, the resulting curve implies negative probabilities (**butterfly arbitrage**) or cheaper longer-dated options than shorter-dated ones (**calendar arbitrage**).
  - **Durrleman Conditions:** Exact mathematical inequalities on implied total variance $w(k,\tau) = \sigma_{\text{imp}}^2 \tau$ that guarantee strictly non-negative risk-neutral probabilities everywhere.
  - **`SSVI` / `PCHIP`:** Parametric (**Surface Stochastic Volatility Inspired**) or shape-preserving monotonic cubic (`PCHIP`) interpolators.
  - **`GNO` (Graph Neural Operator) & `ARBITER` (`ICNN` — Input-Convex Neural Network):** Neural option-surface smoothers that constrain network weights to be non-negative (`W_z >= 0`) with convex activations so $\partial_{kk}^2 \hat{C} \ge 0$ (zero butterfly arbitrage) holds *by mathematical construction* across arbitrary irregular option quote clouds in $\sim 1\text{ ms}$.

### `ES`–`SPY` Scarce-Balance-Sheet `TVECM` Basis & `CovIS` (Covariance Information Share)
- **Plain English:**
  - **`ES`–`SPY` Basis:** `ES` (CME E-mini S&P 500 futures, multiplier \$50 $\times$ index) trades slightly higher than $10 \times \text{SPY}$ to reflect interest rates (`SOFR`) minus expected dividends until futures expiration. Post-2022 bank balance-sheet capital rules (Basel) mean dealers demand an extra variable financing spread $s_t^{\text{imp}}$ above `SOFR`. A **Threshold Vector Error Correction Model (`TVECM`)** recognizes a "no-arbitrage band" caused by bid-ask crossing costs: inside the band, `ES` and `SPY` drift loosely; outside the band, arbitrage bots snap the lagging leg back.
  - **`CovIS` (Covariance Information Share):** Measures *what percentage of real-time S&P price discovery is happening on CME `ES` futures vs. NYSE/NASDAQ `SPY` cash* without depending on variable ordering (`ES` normally drives ~88% of discovery, plunging to ~45%–60% during 9:30 AM open and 3:50 PM closing equity auctions). *Latency note:* Chicago (`CME` Aurora) and New Jersey (`NYSE`/`NASDAQ`) are separated by a ~4.0 ms microwave/fiber speed-of-light floor!

### `GEX` (Naive Gamma Exposure) vs. `NPG` (Signed Customer-Flow Net Position Gamma)
- **Plain English:** Option Market Makers (`OMMs` / dealers) aim to stay market-neutral by trading `ES` futures to offset the delta of options customers trade with them.
  - **Positive Dealer Gamma ($\operatorname{NPG} > 0$):** Dealers are net *long* options; as `ES` rises, dealers gain long delta and *sell* `ES` into rallies (and *buy* `ES` on dips), pinning and dampening intraday volatility.
  - **Negative Dealer Gamma ($\operatorname{NPG} < 0$):** Dealers are net *short* options; as `ES` drops, dealers must *sell* more `ES` into the drop (and *buy* `ES` into rallies), pouring gasoline on intraday trends.
- **Technical Role — Why Naive `GEX` Fails on 0DTE:** Popular retail `GEX` charts use morning Open Interest (`OI`) and arbitrarily assume *"dealers are always long calls and short puts."* Academic OPRA flow audits (Adams et al., 2024/2025) prove both assumptions fail on 0DTE: (1) $75\%\text{--}85\%$ of 0DTE trades open and close *the same day*, never appearing in morning `OI`, and (2) customers net-*buy* both 0DTE calls and puts, leaving dealers *short* upside call gamma! **`NPG`** tracks cumulative real-time signed customer OPRA order flow on top of rolled inventory.

### Higher-Order Option Greeks (`Vanna` / `VEX`, `Charm` / `CEX`, `Vomma`, `Speed`) & `DOFI` / `VOFI`
- **Plain English:** Why option dealers are forced to buy or sell `ES` futures *even when the S&P 500 price hasn't moved*:
  - **`Vanna` ($\partial \Delta / \partial \sigma$, aggregated as `VEX`):** How option delta changes when implied volatility (`IV`) drops or spikes. Dealers are typically net short out-of-the-money (`OTM`) puts; when a feared FOMC/CPI event passes and `IV` crushes ($\Delta \sigma < 0$), those short puts suddenly lose negative delta, forcing dealers to mechanically *buy back* `ES` futures hedges ("Vanna rally").
  - **`Charm` ($-\partial \Delta / \partial \tau$, aggregated as `CEX`):** "Delta bleed"—how option delta decays purely as the clock ticks toward 4:00 PM expiration ($\tau \to 0$). In the final 2 hours of a 0DTE afternoon, `Charm` scales as $1/\tau$: OTM options decay rapidly toward 0 delta (and ITM options toward $\pm 1$), triggering deterministic afternoon `ES` hedge unwinds.
  - **`Vomma` ($\partial^2 C / \partial \sigma^2$) & `Speed` ($\partial \Gamma / \partial S$):** Convexity of Vega to vol spikes (`Vomma`), and how violently Gamma itself jumps across a strike (`Speed` explodes near 3:45–4:00 PM ET at ATM strikes, turning smooth hedging into binary pin-risk cliffs).
  - **`DOFI` / `QOFI` / `VOFI`:** Summing every live OPRA option trade (`DOFI`) or quote change (`QOFI`) weighted by its pre-trade Delta ($\Delta$) or Vega ($\mathcal{V}$, `VOFI`), directly measuring how many synthetic `ES` shares customers just forced onto dealer books this second.

### Hayashi-Yoshida (`HY`) Covariance, `Absorption Ratio` ($z_t^{\text{AR}}$) & `Spectral Entropy`
- **Plain English:**
  - **`HY` Estimator:** Computes true tick-by-tick covariance between two stocks that trade at different random timestamps by summing the product of any two price changes whose inter-trade time intervals overlap at all—completely defeating Epps staleness bias without waiting for 5-minute bars.
  - **`Absorption Ratio` ($z_t^{\text{AR}}$) & `Spectral Entropy`:** Fraction of total 500-stock variance explained by the top few PCA eigenvectors. When $z_t^{\text{AR}}$ spikes (and Spectral Entropy drops), diverse sector dynamics have collapsed into a single tightly coupled macro risk factor—a classic fragility precursor before air-pocket selloffs.

### `LETF` End-of-Day Rebalancing ($L(L-1)$ Formula)
- **Plain English:** Leveraged ETFs (`SPXL` $+3\times$, `SSO` $+2\times$) and Inverse ETFs (`SH` $-1\times$, `SDS` $-2\times$, `SPXU` $-3\times$) promise a fixed *daily* multiple $L$ of the S&P 500 return. Mathematically, **both leveraged long AND inverse funds must rebalance in the SAME direction as the day's move near the 4:00 PM close!**
- **Technical Role:** Rebalance dollar demand equals $\operatorname{AUM} \cdot L(L - 1) \frac{R_{0 \to t}}{1 + L R_{0 \to t}}$. Notice that for a $+3\times$ bull ETF, $3(3-1) = +6$, while for a $-3\times$ bear ETF, $(-3)(-3-1) = +12$! Whether the S&P 500 is up $+2\%$ or down $-2\%$ by 3:30 PM ET, *both* bull and bear LETFs must buy into rallies and sell into drops between 3:30 and 4:00 PM ET (unless absorbed by positive dealer `NPG`).

### `RND` (Risk-Neutral Density), Breeden-Litzenberger & Local Edgeworth Expansion
- **Plain English:** Extracting the market's implied probability distribution for where the S&P 500 will close at 4:00 PM directly from 0DTE option prices.
- **Technical Role:** By **Breeden-Litzenberger (1978)**, the second derivative of option price with respect to strike ($\partial^2 C / \partial K^2$) equals the risk-neutral probability density (`RND`). Taking raw second differences on discrete \$5-wide SPX strikes amplifies quote noise wildly; **Local Edgeworth Expansion** fits a smooth Gaussian-plus-Hermite-polynomial skew/kurtosis/Poisson-jump curve tailored to ultra-short $\tau \to 0$ horizons first, yielding clean left-crash vs. right-squeeze tail probabilities.

### `VIX1D`, The 15:00 ET Freeze Pathology & Inverted `0DTE BKM VRP`
- **Plain English:**
  - **`VIX1D` & Its Two Intraday Traps:** Cboe's 1-day volatility index blends today's expiring 0DTE options ($\sigma_1^2$) with tomorrow's 1DTE options ($\sigma_2^2$) to maintain a constant 24-hour horizon. Trap 1: As the day progresses from 9:30 AM to 4:00 PM, `VIX1D`'s weight shifts from 96% today's options to 100% *tomorrow's* options (contaminating afternoon `VIX1D` with overnight CPI/NVDA gap risk). **Trap 2 (15:00 ET Freeze):** At exactly 3:00 PM ET, Cboe *freezes* the 0DTE leg $\sigma_1^2$ at its 3:00 PM value for the rest of the day, making raw `VIX1D` blind to 3:00–4:00 PM 0DTE panic!
  - **`VRP` (Variance Risk Premium) & `0DTE BKM`:** `VRP` is implied variance minus expected actual realized variance (`BKM` = Bakshi-Kapadia-Madan model-free option-strip integral). On 30-day `VIX`, `VRP` comes mostly from expensive downside crash-protection puts. On **0DTE**, Almeida et al. (2024/2025) proved `VRP` is *inverted*: retail traders overpay heavily for **upside 0DTE lottery calls**, making bloated upside `0DTE VRP+` a negative predictor of short-term returns.

### `ZN` / `ZT` (`TLFI`) & `6J` JPY Carry-Unwind Tail Beta
- **Plain English:** Crucial 23-hour CME Globex macro futures coupled to `ES`:
  - **`ZN` / `ZT`:** 10-Year and 2-Year US Treasury Note futures. Stock-bond correlation $\rho(\text{ES}, \text{ZN})$ flips sign across macro regimes: negative during recession/growth scares ("flight-to-safety" where bonds rally as stocks fall) vs. positive during inflation/Fed-hawkish shocks (falling bonds drag stocks down). **`TLFI` (Treasury Liquidity Fragility Index)** tracks `ZN` bid-ask spread divided by top-book depth; Treasury book thinning regularly precedes equity volatility spikes.
  - **`6J`:** Japanese Yen futures. Global macro funds borrow cheaply in Yen (short `6J`) to buy high-momentum US tech/S&P equities (long `ES`). Sudden Yen surges (`6J` spikes during Asian/European overnight hours, e.g., August 2024 BoJ unwind) force violent cross-margin `ES` liquidations (`Lower-Tail Co-Exceedance`).

---

# 4. Sequence, Graph, Spectral & Foundation-Model Architecture Terminology

### `adaLN-Zero` & `FiLM` (Conditional Feature Modulation)
- **Plain English:** Lightweight ways to let an external context vector (like volatility regime or a fresh macro news shock) steer a neural network without concatenating huge input vectors:
  - **`FiLM` (Feature-wise Linear Modulation):** Computes scale $\gamma(c_t)$ and shift $\beta(c_t)$ from context $c_t$, rescaling hidden activations via $\gamma(c_t) \odot h + \beta(c_t)$ (`MacroHFT`).
  - **`adaLN-Zero` (Zero-Initialized Adaptive LayerNorm):** Initializes the projection producing $(\gamma_t, \beta_t, \alpha_t)$ to **exact zeros** (`W_zero = 0`). That way, on the 95% of quiet intraday bars with no news, a pretrained foundation backbone (`CoRA`, `DiTS`) runs 100% undisturbed, smoothly waking up multiplicative volatility scaling $1+\gamma_t$ only when real exogenous shocks hit.

### `BSQ` (Binary Spherical Quantization) vs. `VQ-VAE` & Straight-Through Estimator (`STE`)
- **Plain English:** How foundation models (`Kronos`) turn continuous 6-channel `OHLCVA` candlestick shapes into discrete "words" (tokens) for GPT-style autoregressive generation:
  - **`VQ-VAE` Codebook Collapse:** Traditional Vector Quantization learns a table of $K$ prototype vectors, which notoriously collapses so 95% of financial bars map to just a handful of prototypes while rare crash candles get ignored.
  - **`BSQ`:** Eliminates learned prototype tables completely—it projects the candle latent onto a $L$-dimensional unit sphere and snaps each coordinate to $+1/\sqrt{L}$ or $-1/\sqrt{L}$ (the corners of a hypercube, giving $2^L$ crisp binary tokens). Because `sign(z)` has zero derivative, **`STE` (Straight-Through Estimator)** passes gradients straight across the rounding step during backpropagation.

### Channel Independence (`CI`) vs. Channel Mixing (`CM`) & Variate-Inverted Attention
- **Plain English:** Given $V$ stocks or features over $L$ past bars (`[B, L, V]`):
  - **Traditional Timestamp Tokenization:** Squashes all $V$ features at bar $t$ into a single vector token of length $D$, then runs attention across time $1 \dots L$. In noisy financial panels, squashing 500 unaligned stocks into one vector destroys distinct lead-lag phases and immediately overfits spurious cross-correlations.
  - **Channel Independence (`CI`):** Processes every single stock/feature series $v \in \{1 \dots V\}$ *separately* through the same shared temporal weights (`PatchTST`, `CI-STHPAN`, `FinCast`), preventing noisy cross-channel overfitting.
  - **Variate-Inverted Attention (`iTransformer`, `S-Mamba`):** Flips the matrix on its side! Each *entire lookback series* of length $L$ becomes **one variate token** (`[B, V, D]`), and attention or Bidirectional Mamba runs across the $V$ stocks/indicators to learn cross-asset relationships while simple per-stock MLPs advance time.

### Graph, Hypergraph, Simplicial Complex (`TMFG`) & Hermitian Magnetic Laplacian
- **Plain English:** Four increasingly rich ways to connect $N=500$ stocks (or 40 LOB book columns):
  - **Standard Graph (`GAT` / `HeteGAT`):** Pairwise edges $(i,j)$ connecting two nodes at a time. Standard Graph Attention (`GAT`) averages neighbor states (**homophily**), which ruins negatively correlated hedging pairs unless positive and negative correlations are split into separate `HeteGAT` channels (`THGNN`).
  - **Hypergraph (`HyperGCN`, `FactorGCL`, `CI-STHPAN`, `MaGNet`):** A **hyperedge** connects *an entire group of stocks simultaneously* (e.g., all 35 stocks exposed to AI capex or rising 10Y yields), represented by an $N \times M$ incidence matrix $H$. Multiplying $H(H^\top E)$ costs linear $\mathcal{O}(NMd)$ rather than quadratic $\mathcal{O}(N^2 d)$!
  - **Simplicial Complex & `TMFG` (`HLOB`):** **Triangulated Maximally Filtered Graph (`TMFG`)** extracts a sparse, planar backbone from a correlation/mutual-information matrix made of triangles (3-cliques) and 3D tetrahedra (4-cliques). `HLOB` runs convolutions directly over 2-way edges, 3-way triangles, and 4-way tetrahedra to capture multi-level quote layering.
  - **Hermitian Adjacency & Magnetic Laplacian (`Lévy-Hermitian`):** Standard symmetric graphs can't tell if Stock A *leads* Stock B or vice versa, and directed real matrices have messy complex eigenvalues that break spectral GNNs. Putting directed lead-lag scores onto the imaginary unit $\mathbf{i} = \sqrt{-1}$ ($A_{ij} = \mathbf{i}(M_{ij} - M_{ji}) = \overline{A_{ji}}$) creates a **Hermitian matrix** whose eigenvalues are 100% real while its complex phase angles cleanly rank upstream market leaders vs. downstream followers!

### `MoE` (Sparse Mixture-of-Experts)
- **Plain English:** Instead of running every input patch through one giant Feed-Forward Network (`FFN`), an `MoE` layer houses $E$ smaller specialist FFNs (e.g., 8 or 32 "experts" specializing in opening auctions, quiet consolidation, or crash volatility) and uses a lightweight router to activate only the **Top-$k$** (usually $k=1$ or $2$) experts per token (`Time-MoE`, `Moirai-MoE`, `FinCast`, `MaGNet`), scaling capacity without slowing inference. An auxiliary **load-balancing loss** prevents the router from dumping 100% of tokens onto one expert.

### `NTK` Spectral Bias (`1/f^\beta`), `rFFT`/`irFFT`, Gibbs Ringing & `Nyström` Attention
- **Plain English:**
  - **`NTK` (Neural Tangent Kernel) Spectral Bias:** Financial prices and volume follow a $1/f^\beta$ power law—slow multi-hour trends carry huge variance energy, while fast 1-to-5-minute alpha ripples carry tiny energy. Under standard MSE loss, gradient descent (`NTK`) locks onto slow trends immediately and leaves fast alpha frequencies severely under-trained. `Fredformer` takes the **Real Fast Fourier Transform (`rFFT`)**, normalizes every frequency sub-band to equal variance, runs linear-cost **Nyström Landmark Attention**, and inverts via `irFFT`.
  - **Gibbs Ringing:** Because `FFT` mathematically assumes the end of your window wraps smoothly back into the start of your window ($x_T = x_1$), any trending intraday window has a sharp cliff between $x_1$ and $x_T$, causing artificial high-frequency ripples ("Gibbs ringing") at the live right-hand edge $t=T$.

### `Null-Event Sink Token` ($k_\varnothing, v_\varnothing = \mathbf{0}$)
- **Plain English:** When fusing breaking news or SEC filings into a 1-minute tick model via Cross-Attention, ~95% of lookback windows have *zero* news events. Standard softmax attention requires weights to sum to $1.0$—forcing it to attend to stale 3-hour-old noise or crashing with `0/0 = NaN` on empty windows. Prepending a learnable **null-event key** $k_\varnothing$ paired with a hard-zero value vector $v_\varnothing = \mathbf{0}$ lets the model safely dump 100% of attention onto "nothing happened" (`CGCMA`).

### Pinball (Quantile) Loss, Quantile Crossing & Student-$t$ Mixture (`SMM`)
- **Plain English:**
  - **Pinball Loss:** Asymmetric tilted absolute-error loss $\max(\tau e, (\tau - 1)e)$ that trains a head directly to output the $\tau$-th percentile (e.g., $\tau = 0.05, 0.50, 0.95$) without assuming Gaussian errors (`Chronos-Bolt`, `FinCast`). **Quantile Crossing** happens during wild volatility jumps when an unconstrained 10th-percentile head accidentally outputs a higher number than the 50th-percentile head, requiring monotonic sorting or softplus-gap heads.
  - **Student-$t$ Mixture Model (`SMM`, `Toto`):** Outputs $K$ weighted Student-$t$ distributions with learned degrees of freedom $\nu_k > 2$, capturing asymmetric fat-tailed crash risk far better than Gaussian NLL.

### `RevIN`, `BiN` (Bilinear Normalization) & Non-Stationary Wrappers (`SAN`, `Dish-TS`, `SIN`, `FAN`)
- **Plain English:** Neural networks hate non-stationary drift (e.g., `ES` trading at 4,100 in 2023 and 6,000+ in 2025, or 9:30 AM volatility being $5\times$ higher than 12:30 PM).
  - **`RevIN` (Reversible Instance Normalization):** Subtracts the mean $\mu$ and divides by standard deviation $\sigma$ *of each individual lookback window* on the way into the model, then multiplies $\sigma$ and adds $\mu$ back onto the forecast on the way out. *Weakness:* If a single violent 9:30 AM candle sits inside a 2-hour window, $\sigma$ blows up and squashes the quiet 11:15 AM bars near zero.
  - **`BiN` (Bilinear Normalization, `TLOB`):** Blends *temporal* standardization (across time $T$ per LOB feature) with *spatial* standardization (across the 40 LOB book levels at each tick $t$) via learned weights $\gamma_1, \gamma_2$.
  - **`SAN` (Slice-Level Adaptive Norm):** Normalizes short 6-to-12-bar slices independently and uses a separate lightweight network to predict whether volatility $\hat{\sigma}_y$ will expand or contract over the forecast horizon. (`SIN` learns shift-equivariant basis masks; `FAN` strips top-$K$ non-stationary Fourier waves first.)

### `RoPE`, `ALiBi` & `SwiGLU`
- **Plain English:** Modern Transformer building blocks replacing 2017 sinusoidal positions and ReLU:
  - **`RoPE` (Rotary Position Embeddings):** Rotates query/key vectors in 2D complex planes by angles proportional to time index $t$, making dot-products depend naturally on relative lag $t - t'$.
  - **`ALiBi` (Attention with Linear Biases):** Subtracts a linear distance penalty $-\omega \cdot (t - t')$ directly from causal attention logits, enforcing smooth exponential recency bias without extra parameters (`MDGNN`, `Time-IMM`).
  - **`SwiGLU`:** Gated activation $\operatorname{SiLU}(W_g x) \odot (W_u x)$ used in modern LLMs and TSFMs (`MarS`, `FinCast`, `Time-MoE`).

### State-Space Models (`SSM`: `S4`, `S5`, `S6`/Mamba), `HiPPO`, `ZOH` & Parallel Prefix Scan
- **Plain English:** Architectures bridging RNNs and Transformers—they train in parallel across thousands of steps in $\mathcal{O}(L)$ linear time (no $\mathcal{O}(L^2)$ Transformer attention bottleneck) and step tick-by-tick in live trading in $\mathcal{O}(1)$ constant memory (no growing KV-cache!):
  - **Continuous `SSM` & `HiPPO`:** Tracks a hidden vector $h'(t) = \mathbf{A}h(t) + \mathbf{B}x(t)$, where `HiPPO` initializes matrix $\mathbf{A}$ (with negative real parts = **Hurwitz stability**, so states never explode) to compress rolling history onto orthogonal Legendre polynomials (naturally approximating power-law long memory).
  - **`ZOH` (Zero-Order Hold):** Exact formula converting continuous $(\mathbf{A}, \mathbf{B})$ over discrete time step $\Delta_t$ into step multipliers $\bar{\mathbf{A}}_t = \exp(\Delta_t \mathbf{A})$.
  - **Selectivity (`S6` / Mamba):** Earlier `S4`/`S5` used *fixed* $\Delta, \mathbf{B}, \mathbf{C}$ for every tick. **Mamba** computes $\Delta_t, \mathbf{B}_t, \mathbf{C}_t$ dynamically *from the current tick $x_t$*: when $x_t$ is meaningless bid-ask noise, $\Delta_t \to 0$ ($\bar{\mathbf{A}}_t \to \mathbf{I}$, freezing memory untouched); when $x_t$ is a massive sweep, $\Delta_t$ spikes ($\bar{\mathbf{A}}_t \to \mathbf{0}$, flushing stale state instantly).
  - **Parallel Associative Prefix Scan:** Because multiplying linear steps $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$ is associative, GPUs compute a 10,000-tick sequence in $\log_2(10000) \approx 14$ tree-reduction steps inside ultra-fast chip `SRAM`.

### `xLSTM` (`sLSTM` / `mLSTM`) & `RWKV` (`WKV`)
- **Plain English:** Post-2023 linear-complexity recurrent rivals to Mamba and Transformers:
  - **`xLSTM` (Extended LSTM, Beck et al. 2024):** Fixes classic LSTM's two fatal flaws: (1) **Exponential Gating** ($\exp(\cdot)$ stabilized in log-space) replaces flat `sigmoid` gates so the cell can instantly overwrite outdated memory upon a surprise market shock, and (2) **`mLSTM` (Matrix LSTM)** upgrades the scalar hidden vector $c_t \in \mathbb{R}^d$ into a full $d \times d$ outer-product covariance matrix $\mathbf{C}_t = f'_t \mathbf{C}_{t-1} + i'_t v_t k_t^\top$, running in parallel like Linear Attention during training and $\mathcal{O}(d^2)$ recurrently per live tick.
  - **`RWKV-TS`:** Linear-complexity Transformer alternative combining **Token-Shift** (blending $x_t$ and $x_{t-1}$, automatically computing 1st-order tick differences) with exponentially decaying **WKV** numerator/denominator accumulators $(a_t, b_t)$ in $\mathcal{O}(1)$ live memory.

---

# 5. Continuous-Time Calculus, Rough Paths, Stochastic Control & RL Terminology

### Censored Survival Analysis, Competing Risks & `CIF` (Cumulative Incidence Function)
- **Plain English:** Predicting *how long* a resting passive limit order will take to fill—and *how* its life ends:
  - **Right-Censoring:** If you place a passive limit buy and cancel it 8 seconds later because price ran away upward, its true fill time wasn't 8 seconds—it was *> 8 seconds* (unobserved / right-censored). If you train a model *only* on orders that actually filled, the model becomes wildly over-optimistic (`Conv-Transformer Survival` fixes this via right-censored survival likelihood $\hat{S}(C_i)$).
  - **Competing Risks & `CIF` (`Competing-Risks Mamba`):** A resting limit order doesn't just "fill or not fill"—it terminates in one of three competing ways: (1) **Benign Fill** (price bounces in your favor), (2) **Toxic Fill** (price slices straight through you), or (3) **Pre-Fill Cancel**. **`CIF_k(t)`** is the cumulative probability that specific outcome $k$ happens within duration $t$.

### Changepoint Detection: `ARL`, `E-Detector` (`e-SR`/`e-CUSUM`), `SD-BOCPD` & `FOCuS`
- **Plain English:** Ultra-fast mathematical smoke alarms that detect the exact tick when a market regime shifts (e.g., quiet mean-reversion snapping into an informed institutional sweep):
  - **`ARL` (Average Run Length):** Expected number of ticks between false alarms when nothing has actually changed ($\operatorname{ARL} \ge 1/\alpha$).
  - **`E-Detectors` / Test Supermartingales:** Distribution-free "virtual wealth" processes where you bet fraction $\lambda_t$ against the calm regime at each tick; under calm conditions expected wealth cannot grow ($\mathbb{E}[e_t \mid \mathcal{F}_{t-1}] \le 1$), so wealth crossing $1/\alpha$ mathematically proves a regime break without assuming Gaussian returns!
  - **`BOCPD` & `GAS` (`SD-BOCPD`):** **Bayesian Online Changepoint Detection** tracks the probability distribution of **run length** $r_t$ ("how many ticks since the last regime reset?"). **`GAS` (Generalized Autoregressive Score)** updates Student-$t$ parameters smoothly inside each run using Fisher-scaled log-likelihood gradients so fat-tailed single outliers aren't confused with structural breaks.
  - **`FOCuS` (Functional Pruning CUSUM):** Evaluates the exact Generalized Likelihood Ratio (`GLR`) changepoint test across *every possible unknown start time and shift size simultaneously* in **under 200 nanoseconds** per tick by pruning dominated quadratic curves down to a tiny stack of 5–15 candidates.

### Conformal Prediction (`Conformal PID`, `DtACI`, `NexCP`, `CopulaCPTS`)
- **Plain English:** A wrapper around *any* black-box forecaster that outputs prediction bands $[\hat{y}_t - q_t, \hat{y}_t + q_t]$ guaranteed to contain actual price $1-\alpha$ (e.g., 90%) of the time—*with zero assumptions about Gaussian distributions!*
  - **Nonconformity Score & Exchangeability:** Classic conformal prediction measures past absolute errors (**nonconformity scores**) and assumes data points are **exchangeable** (order doesn't matter)—which intraday volatility clustering violates.
  - **`ACI` / `DtACI` (Dynamically Tuned Adaptive Conformal Inference):** Shrinks $\alpha_t$ (widening bands) immediately when a shock breaches the interval, running multiple learning rates in parallel via **sleeping-expert** weights so bands both expand fast on crashes and tighten fast afterward.
  - **`Conformal PID`:** Uses control-engineering Proportional-Integral-Derivative feedback (`tan` integrator + an exogenous volatility **Scorecaster** like `RV`/`VIX`) to guarantee exact long-run coverage in $< 10\,\mu\text{s}$.
  - **`NexCP`:** Weights recent errors exponentially more than old errors with exact Total Variation drift bounds.
  - **`CopulaCPTS`:** Connects multi-step horizons ($t+1 \dots t+10$) via an empirical **copula** (joint dependency function) so 10-bar forecast tubes are 25%–55% tighter than naive union (`Bonferroni`) bounds.

### Diffusion (`DDPM`), Flow Matching (`OT-CFM` / `TSFlow` / `TimeFlow`) & Schrödinger Bridges (`SBTS`)
- **Plain English:** Three generations of generative models that output an entire cloud of realistic future multi-bar price trajectories (instead of one blurry average line):
  - **`DDPM` (Denoising Diffusion Probabilistic Models, `TSDiff`, `Diffusion-TS`, `TMDM`):** Corrupts future paths into pure Gaussian static across 50–100 steps and trains a neural net to iteratively denoise static back into price paths (`Tweedie Self-Guidance` steers unconditional paths to match observed history; slow at $50\text{--}500\text{ ms}$).
  - **`OT-CFM` (Optimal-Transport Conditional Flow Matching, `TSFlow`, `Sundial`, `FlowHFT`):** Draws **straight-line velocity paths** from a noise prior (or an autocorrelation-matched **Gaussian Process `GP` prior** in `TSFlow`) directly to target trajectories, cutting generation down to **4–10 fast deterministic Euler ODE steps ($1.5\text{--}10\text{ ms}$)**.
  - **`SBTS` (Entropic Schrödinger Bridge):** Solves for the exact stochastic diffusion process (`Doob's h-transform`) closest to a reference Brownian motion that transports current history into the full multi-step empirical distribution of historical paths via a closed-form **Nadaraya-Watson** kernel formula (zero neural training required).

### `HJB` PDE, `HJB-QVI`, `Deep Galerkin Method` (`DGM`) & `CBF-QP`
- **Plain English:** Continuous-time optimal control and safety-shield math used in execution and market-making bots:
  - **`HJB` (Hamilton-Jacobi-Bellman PDE) & `HJB-QVI`:** The continuous-time master differential equation of optimal control (the continuous cousin of RL's Bellman equation). Adding **`QVI` (Quasi-Variational Inequality)** handles discrete **impulse actions**—moments where paying a fixed spread/fee to fire an immediate order beats waiting (`Delayed HJB-QVI`).
  - **`DGM` (Deep Galerkin Method, `DGM-PIA`):** Traditional PDE grid solvers crash above 3–4 variables ("curse of dimensionality"). `DGM` trains a smooth neural network $V_\theta(t, q, m)$ directly to make the `HJB` differential equation residual equal zero across randomly sampled states, running live inference in $< 20\,\mu\text{s}$.
  - **`CBF-QP` (Control Barrier Function Quadratic Program, `Tail-Safe`):** A white-box mathematical "safety cage" sitting between an RL neural net and the broker API. In $0.1\text{ ms}$, a tiny convex Quadratic Program (`OSQP`) minimally clips any RL action that would breach hard max-drawdown/inventory barriers or churn inside an ellipsoidal **No-Trade Band**.

### Itô vs. Stratonovich Integral & The Half-Step Lookahead Trap
- **Plain English:** When integrating trading position $\xi_t$ against price changes $dX_t$ to compute trading profit $\int_0^T \xi_t\,dX_t$:
  - **Itô Integral (Left-Point Evaluation):** Evaluates position $\xi_{t_i}$ chosen *before* price change $\Delta X_{t_{i+1}} = X_{t_{i+1}} - X_{t_i}$ occurs: $\sum_i \xi_{t_i}(X_{t_{i+1}} - X_{t_i})$. **All real financial trading PnL is strictly Itô.**
  - **Stratonovich Integral ($\int \xi_t \circ dX_t$, Midpoint / Trapezoidal Evaluation):** Averages position across the start and end of the step: $\frac{1}{2}(\xi_{t_i} + \xi_{t_{i+1}})\Delta X_{t_{i+1}} = \text{Itô PnL} + \frac{1}{2}\sum_i \Delta\xi_{t_{i+1}}\Delta X_{t_{i+1}}$.
- **Technical Role:** Standard continuous piecewise-linear **Path Signatures** obey Stratonovich calculus! If you compute PnL directly via naive signature concatenation without converting to Itô (or applying the **Hoff Lead-Lag transform**), that extra $\frac{1}{2}[\xi, X]_T$ quadratic covariation term credits your backtest with **half of every tick's move after seeing which way the tick moved**—creating massive fake Sharpe ratios (`Section 4.1.1`).

### Koopman Operator, `DMD`, `Takens Delay Embedding` & Strange Attractors
- **Plain English:** Dynamical-systems tools imported from fluid physics into time-series forecasting:
  - **Koopman Operator & `DMD` (Dynamic Mode Decomposition):** Even if a market system $x_{t+1} = F(x_t)$ is fiercely nonlinear in raw features, **Koopman theory** says lifting $x_t$ into a higher-dimensional observable dictionary $z_t = g(x_t)$ turns time evolution into a simple **linear matrix multiplication** $z_{t+1} = \mathbf{K} z_t$ (`Koopa`, `KNF`, `K2VAE`), where eigenvalues of $\mathbf{K}$ reveal exact oscillation frequencies and exponential decay rates (`DMD` estimates $\mathbf{K}$ via ridge least-squares).
  - **Takens Delay Embedding & Strange Attractors (`Attraos`):** **Takens' Theorem** proves you can reconstruct the hidden 3D/mD phase-space geometry (**attractor**) of a partially observed dynamical system simply by stacking lagged copies of *one* observable: $\mathbf{u}_t = [x_t, x_{t-\tau}, x_{t-2\tau}, \dots, x_{t-(m-1)\tau}]^\top$. (*Causal rule:* Always lag *backward* $t - k\tau$, never forward $t + k\tau$!)

### `MTPP` (Marked Temporal Point Process) & `Hawkes Process`
- **Plain English:** Instead of slicing irregular tick streams into artificial 1-second buckets (which are mostly empty zeros or smudge burst ordering), point processes model the exact continuous arrival timestamps $\{t_1, t_2, \dots\}$ and event types/sizes (**marks** $m_i$, e.g., "Aggressive Buy 500 shares"):
  - **Conditional Intensity / Hazard $\lambda_m^*(t^-)$:** Instantaneous arrival rate (events per second) of mark $m$ right before time $t$.
  - **Hawkes Process (Self- & Cross-Excitation):** "Earthquake aftershock" math—every aggressive trade spikes the arrival probability of *more* trades and quote cancellations over the next few milliseconds (`sd-PNHP`, `SBA-THP`, `S2P2`), decaying exponentially or via power-law **Omori kernels**.

### `ODE`, `CDE` (`Log-NCDE`), `SDE` & Liquid `CfC` Networks
- **Plain English:** Continuous-time neural networks built for irregular tick arrivals $(\Delta t_1 = 0.0002\text{s}, \Delta t_2 = 4.7\text{s})$:
  - **`Neural ODE`:** Evolves hidden state smoothly *between* events ($\frac{dz}{dt} = f_\theta(z)$), with no way for incoming stream values to steer the trajectory continuously.
  - **`Neural CDE` (Controlled Differential Equation):** The continuous-time limit of an RNN—an incoming continuous control path $X_t$ drives state updates via $dz_t = f_\theta(z_t)\,dX_t$. **`Log-NCDE`** compresses long chunks of ticks into compact depth-2 **Log-Signatures** and computes vector-field **Lie Brackets** $[f_i, f_j](z)$ (measuring how non-commuting order-book shocks interact via forward-mode Jacobian-Vector Products `jvp`), speeding integration up dramatically.
  - **`Neural SDE` (Stochastic Differential Equation):** Adds continuous Brownian diffusion noise + stochastic volatility (`HReC-SDE` adds mean-reverting **Ornstein-Uhlenbeck** pull $-\Theta z_t\,dt$ so long market halts/gaps don't explode hidden states).
  - **`CfC` (Closed-Form Continuous-Time Liquid Net):** Solves the liquid differential equation *analytically* into a single closed-form sigmoid/tanh formula—handling arbitrary $\Delta t_i$ in $20\,\mu\text{s}$ with zero numerical ODE solver steps!

### Path Signatures, Log-Signatures, Lévy Area, Shuffle Product & Hoff Lead-Lag ($\mathcal{L}\mathcal{L}$)
- **Plain English:** A universal mathematical summary of *the exact geometric shape and sequential ordering* of a multi-dimensional price/order-flow path $X_t \in \mathbb{R}^d$ over an interval $[s, t]$, completely invariant to how fast or irregularly ticks arrived:
  - **Level-1 Signature $S^{(1)}$:** Simply net start-to-end change $\Delta X^i = X_t^i - X_s^i$ (what a standard OHLC close-to-close return sees).
  - **Level-2 Signature $S^{(2)}$ & Lévy Area:** Iterated double integrals $\int_{s < u < v < t} dX_u^i\,dX_v^j$. Its antisymmetric half $L_{ij} = \frac{1}{2}(S^{(i,j)} - S^{(j,i)})$ is the **signed Lévy Area**—positive if Channel $i$ moved *first* and Channel $j$ followed, negative if $j$ moved first and $i$ followed! Two paths with identical start, high, low, and close have completely opposite Lévy Areas depending on whether `ES` moved before `AAPL` or vice versa.
  - **Chen's Identity & Shuffle Product ($\sqcup\!\!\sqcup$):** **Chen's Identity** lets you update a rolling signature on each new tick in $\mathcal{O}(1)$ time via tensor multiplication; the **Shuffle Product** proves that *any* polynomial/nonlinear function of a path equals a simple *linear* dot-product on its signature!
  - **Log-Signature:** Strips redundant symmetric products out of the full signature, shrinking dimension from $d + d^2$ down to $d + d(d-1)/2$.
  - **Hoff Lead-Lag Transform ($\mathcal{L}\mathcal{L}$):** Doubles a $d$-dimensional tick path into a $2d$-dimensional staggered zig-zag `(Lead, Lag)` path so the signature automatically captures exact discrete realized variance (**Quadratic Variation, `QV`**) and Itô-safe causal trading integrals.
  - **Randomized Signatures (`rSig`) & Volterra Signatures (`VSig`):** Because $d^M$ explodes when $d = 100$ stocks, **`rSig`** projects the signature into $K \approx 256$ fixed random **Johnson-Lindenstrauss** reservoir dimensions requiring only fast Ridge (`Tikhonov`) regression (`< 50 \mu s`). **`VSig`** embeds power-law decay $(t-u)^{H-1/2}$ inside the integral so old shocks fade naturally without sharp rolling-window cliff drops.

### Rough Volatility, Hurst Exponent ($H$), `fBm`/`fGn`, `QRH`, `Zumbach Effect` & `Rough HAR-MA(1)`
- **Plain English:** Classical finance assumed volatility follows smooth Brownian motion ($H = 0.5$). Post-2014/2022 high-frequency econometrics proved log realized volatility is **rough**—jagged and strongly anti-persistent at short lags, governed by **fractional Brownian motion (`fBm`)** with **Hurst exponent $H \approx 0.1 \ll 0.5$** ($H < 0.5$ = rough/mean-reverting increments `fGn`; $H = 0.5$ = random walk; $H > 0.5$ = smooth persistent trend).
  - **`QRH` (Quadratic Rough Heston) & Strong Zumbach Effect:** Empirical markets exhibit the **Zumbach Effect**: future volatility depends not just on past volatility, but *quadratically on past directional price trends*—a steady directional selloff inflates variance far more than choppy sideways action of equal variance, letting `QRH` jointly fit both `SPX` and `VIX` option smiles.
  - **`HAR` & `Rough HAR-MA(1)`:** Classic **Heterogeneous Autoregressive (`HAR`)** models predict tomorrow's log Realized Volatility from 1-day, 5-day (weekly), and 22-day (monthly) averages. Bennedsen et al. (2026) proved that simply adding one negative **Moving-Average innovation lag** $\theta \varepsilon_{t-1}$ (`HAR-MA(1)`, Wold decomposition) captures rough $H \approx 0.1$ behavior in $\mathcal{O}(1)$ arithmetic! (*Cont & Das Caveat:* Unfiltered bid-ask bounce noise on smooth $H=0.5$ volatility creates fake $H \approx 0.1$ estimates unless 5m/pre-averaged or range-based volatility is used.)

### Statistical Jump Models (`CJM` / `SJM`) & The Viterbi Two-Sided Smoothing Trap
- **Plain English:**
  - **`SJM` / `CJM` (Sparse / Continuous Statistical Jump Models):** Traditional Gaussian **Hidden Markov Models (`HMMs`)** flip-flop wildly between "bull" and "crash" states every few bars whenever fat-tailed returns hit. `CJM` replaces fragile Gaussian likelihoods with $\ell_1$-sparse feature clustering plus an explicit **jump penalty $\lambda \|\mathbf{p}_t - \mathbf{p}_{t-1}\|_1$** that refuses to switch regime probabilities $\mathbf{p}_t$ unless cumulative evidence outweighs $\lambda$.
  - **The Viterbi / Forward-Backward Smoothing Trap:** Standard `HMM` and `CJM` libraries default to `.predict()` / **Viterbi** or **Forward-Backward smoothing** ($\hat{\mathbf{p}}_{t \mid T}$), which looks *backward from the end of the dataset $T$* so it quietly shifts into "Crash Regime" *10 bars before the crash actually happened*! Live trading and valid backtests must strictly run the **1-step forward causal filter** ($\hat{\mathbf{p}}_{t \mid t}$).

### Tail-Risk RL (`IQN`, `CVaR`, `EVT` / `GPD`), `VIB`, `TTA` ($H$-Step Blind Spot), `SCOD`, `InfoNCE` & `JEPA`
- **Plain English:**
  - **`VaR` vs. `CVaR` & `EVT`/`GPD` (`EX-DRL`, `Tail-Safe`):** 99% **Value-at-Risk (`VaR`)** asks *"What is my 99th-percentile bad loss?"* (ignoring how catastrophic the worst 1% gets). **Conditional VaR (`CVaR` / Expected Shortfall)** averages *all* losses in that worst 1% tail. **`IQN` (Implicit Quantile Network)** learns the full return distribution across quantiles, while **Extreme Value Theory (`EVT`)** fits the mathematical **Generalized Pareto Distribution (`GPD`)** to losses beyond a high threshold so 99.5% tail gradients don't starve for samples.
  - **`VIB` (Variational Information Bottleneck, `ORDC-CATE`):** Compresses noisy 40-column order books down to 4–8 numbers penalized by KL divergence so an offline RL agent *cannot memorize specific historical dates*, retaining only short-term drift and queue depth.
  - **`TTA` (Test-Time Adaptation) & The $H$-Step Label-Delay Blind Spot (`FSNet`, `OneNet`, `Proceed`):** Updating neural weights live during the trading day. **Critical Trap:** If at 10:15 AM your model predicts the 15-minute return to 10:30 AM ($H=15$), *you do not know the true answer for 10:15 AM until 10:30 AM!* At 10:16 AM, the newest resolved ground-truth label you are legally allowed to take a gradient on is from **10:01 AM** ($t - H$).
  - **`SCOD` (Selective Classification Under OOD Shift):** Combines in-distribution win probability with an Out-of-Distribution (`OOD`) density-ratio detector so the bot outputs **`NO TRADE`** both when expected edge < live spread *and* when an unprecedented macro shock pushes features outside historical training support.
  - **`InfoNCE` & `JEPA` (`TS-JEPA`):** **`InfoNCE`** is contrastive self-supervised loss pulling matching views together and pushing unrelated windows apart (`SoftCLT` softens binary $0/1$ repulsion so two windows in the same volatility regime aren't falsely pushed apart). **`JEPA` (Joint-Embedding Predictive Architecture)** predicts future *abstract latent states* of a slowly moving `EMA` target encoder (with `stop-gradient` to prevent zero-collapse) instead of predicting raw noisy ticks—automatically ignoring unpredictable coin-flip return noise while locking onto persistent volatility and liquidity regimes.

---

# 6. Fractional Calculus, Entropies, TDA, Optimal Transport & Riemannian Manifolds

### 2D Polar & Phase-Space Time-Series Imaging (`GASF`, `GADF`, `MTF`, `URP`)
- **Plain English:** Turning a 1D price/flow window of length $W$ into a 4-channel $W \times W$ square "image" `[B, 4, W, W]` for 2D vision encoders:
  - **`GASF` / `GADF` (Gramian Angular Summation / Difference Fields):** Maps causal $\tanh$-bounded values into polar angles $\phi_i = \arccos(\tilde{x}_i)$ and computes all pairwise $\cos(\phi_i + \phi_j)$ and $\sin(\phi_i - \phi_j)$ temporal relationships. (*Causal warning:* Standard textbook `[min, max]` scaling across a window erases whether volatility is calm or crashing and breaks out-of-sample with `NaN`!)
  - **`MTF` (Markov Transition Field) & `URP` (Unthresholded Recurrence Plot):** Entry $(i,j)$ records empirical state-transition probability from bin $q_i \to q_j$ (`MTF`) or Euclidean phase-space proximity $\|\mathbf{s}_i - \mathbf{s}_j\|$ (`URP`).

### Entropies & Complexity: `FDispEn` (`DCEC`), `ERTE` (Rényi Transfer Entropy) & `ETC` (Effort-to-Compress)
- **Plain English:** Fast scalar gauges ($< 50\,\mu\text{s}$) measuring whether a rolling price window is pure 50/50 random noise (high entropy $\to$ untradable martingale) or structured directional flow (low entropy / high complexity):
  - **`MAD` (Median Absolute Deviation):** Outlier-proof cousin of standard deviation ($\operatorname{median}(|x_i - \operatorname{median}(x)|) \times 1.4826$).
  - **`FDispEn` (Fluctuation Dispersion Entropy) & `DCEC`:** Classic Permutation Entropy only checks *rank order* (treating a steady 1-cent creep $\{+0.01, +0.02, +0.03\}$ identically to a violent jump $\{+0.01, +0.02, +4.50\}$!). `FDispEn` maps amplitudes via `MAD` normal CDF into $c$ magnitude bins first, pairing entropy with **Jensen-Shannon Statistical Complexity ($C_{\text{JS}}$)** to separate structured deterministic trends from both white noise and dead markets.
  - **`ERTE` (Effective Rényi Symbolic Transfer Entropy):** Measures asymmetric *directional information flow* from Asset $X$ (`ES` futures) to Asset $Y$ (a constituent stock), raising transition probabilities to fractional **escort powers** $p^q$ ($q \in [0.2, 0.5]$) to amplify rare tail-contagion shocks and subtracting shuffled-surrogate noise bias.
  - **`ETC` (Effort-to-Compress):** Counts how many iterative pair-replacement compression steps collapse a discretized return sequence to a constant string—converging cleanly on short 50-to-100-bar intraday windows where classic Lempel-Ziv (`LZ76`) complexity is far too noisy.

### Fractional Differentiation (`FFD` / `T-FFD`) & Fractional Cointegration (`TV-FCVAR`)
- **Plain English:**
  - **The Memory-Stationarity Dilemma & `FFD`:** Raw log-prices ($d=1$ integrated, $I(1)$) drift unboundedly and break ML generalization, so everyone takes 1st differences (returns, $d=1$: $X_t - X_{t-1}$)—which completely erases multi-hour price-level support/resistance memory! **Fractional Differentiation** applies a fractional derivative $d \in (0.2, 0.6)$ (e.g. $d = 0.35$) via binomial **Grünwald-Letnikov** weights, finding the *smallest* $d^*(t)$ that passes stationarity (`ADF`/Whittle) tests while retaining ~70%–85% correlation with price memory. **Tempered `T-FFD`** adds a gentle exponential decay $e^{-\lambda k}$ so you only need ~120 lag bars instead of 600+ bars.
  - **`TV-FCVAR` (Time-Varying Fractional Cointegration VAR):** Classic pairs trading / `VECM` assumes two linked assets have $I(1)$ prices whose spread reverts quickly at exponential $I(0)$ speed ($b=1$). In reality, multi-asset arbitrage spreads often decay *slowly with long memory* ($0 < b < d \le 1$). `TV-FCVAR` tracks both the fractional equilibrium error $\mathbf{z}_t$ and the persistence gap $d_t - b_t$ online (**Phillips Triangular Normalization** locks the first asset's weight to $1.0$ so rolling eigenvectors never randomly flip $+1 \leftrightarrow -1$).

### Kramers–Moyal Coefficients, Pawula's Theorem & Staggered Bipower Variation (`BPV`)
- **Plain English:** Directly extracting the three physical forces driving a price series at the *exact current price level $x_t$* over short lookback windows:
  1. **1st Kramers–Moyal Moment $\hat{D}^{(1)}(x_t)$ (Local Drift):** Is price being pulled back toward a liquidity magnet (mean-reverting well) or pushed away?
  2. **2nd Moment $\hat{b}^2(x_t)$ (Continuous Diffusive Variance):** Background Brownian chop.
  3. **4th / 6th Moments $\hat{\lambda}_J(x_t)$ (Jump Intensity via Pawula's Theorem):** By **Pawula's Theorem**, a pure continuous diffusion has *zero* higher-order conditional moments ($n \ge 3$); non-zero 4th/6th moments mathematically isolate discontinuous Poisson jump arrival rates!
  - **Staggered Bipower Variation (`BPV`) & Signed Jump Semivariance:** Total Realized Variance `RV` ($\sum r_i^2$) mixes smooth volatility and sudden jumps. `BPV` ($\frac{\pi}{2}\sum |r_i||r_{i-1}|$) strips jumps out, so `RV - BPV` isolates jump variance (`RV+ - RV-` separates upside vs. downside jump energy). **Staggering** by 1 extra bar ($|r_i||r_{i-2}|$) prevents consecutive zero-return bars or bid-ask bounces from biasing `BPV` downward.

### Multifractal Spectra: Wavelet Leaders (`WL-MF`) & `DA-MFDFA`
- **Plain English:** Single-Hurst models assume market roughness $H$ is uniform everywhere; **multifractal** operators measure how small quiet fluctuations obey a different scaling exponent than violent crash bursts (**intermittency**):
  - **Wavelet Leaders Log-Cumulants $(c_1, c_2, c_3)$:** Computes local multi-scale wavelet maxima (**Wavelet Leaders**) to extract average smoothness/Hölder regularity ($c_1$), multifractal burstiness/intermittency width ($-c_2 \ge 0$), and crash-singularity asymmetry ($c_3$).
  - **`DA-MFDFA` (Double Asymmetric Multifractal Detrended Fluctuation Analysis):** Measures generalized Hurst persistence $H(q)$ separately across four quadrants (Price Up/Down $\times$ Volume/VIX Rising/Falling), subtracting **block-shuffled surrogates** so fat-tailed Student-$t$ distributions aren't mistaken for true temporal memory.

### Optimal Transport (`OT`): Wasserstein ($W_p$), Sliced-Wasserstein ($SW_2$) & Sinkhorn Divergence
- **Plain English:** Instead of summarizing the last 50 bars by just mean and standard deviation (which look identical for a calm bell curve and a bimodal pre-breakout distribution), **Optimal Transport** treats the last 50 bars as a *probability cloud* $\mu_t$ and measures the minimum "earth-mover work" needed to morph that cloud into prototype regime clouds (**Wasserstein Barycenters** $\bar{\nu}_k$, as in `WK-Means`):
  - **1D Wasserstein ($W_p$):** Exact in $20\,\mu\text{s}$ simply by sorting the 50 returns and comparing quantiles!
  - **Sliced-Wasserstein ($SW_2$):** Projects multi-feature clouds (e.g., `[Return, Spread, OFI]`) onto 64–128 uniform 1D directions (**Sobol quasi-random rays**) and averages their fast 1D sorted distances.
  - **Debiased Sinkhorn Divergence ($S_\varepsilon$):** Full multi-dimensional Optimal Transport smoothed with entropy $\varepsilon$ so GPU matrix scaling solves it smoothly, minus self-transport bias terms so $S_\varepsilon(\mu, \mu) = 0$ exactly—catching joint toxic rotations (like returns skewing negative *simultaneously* as spreads widen).

### Riemannian `SPD` Covariance Manifolds (`AIRM`, `Log-Euclidean`, `Bures-Wasserstein`, `SPDNet`, `RMT`)
- **Plain English:** An $n \times n$ Realized Covariance matrix $\Sigma_t$ across stocks/sectors is **Symmetric Positive-Definite (`SPD`, written $\mathcal{S}_{++}^n$)**—meaning all its eigenvalues are positive variances. If you flatten $\Sigma_t$ into numbers and feed them straight into an MLP or Euclidean average, linear combinations easily produce *impossible negative variances* and distorted correlations because `SPD` matrices live on a curved cone (**Riemannian Manifold**), not flat Euclidean space!
  - **Fréchet / Karcher Mean ($\bar{\Sigma}$) & Tangent-Space Log Map ($\operatorname{vech}(\operatorname{Log}_{\bar{\Sigma}}(\Sigma_t))$):** Finds the true geometric center $\bar{\Sigma}$ on the curved cone, projects $\Sigma_t$ onto the flat **tangent plane** at $\bar{\Sigma}$ via a matrix logarithm, and packs the upper triangle (`vech`, $n(n+1)/2$ numbers) safely into downstream models.
  - **`AIRM` vs. `Log-Euclidean` vs. `Bures-Wasserstein` (`GWB`):** **`AIRM` (Affine-Invariant)** and **`Log-Euclidean`** take $\log(\lambda_i)$ of eigenvalues—which blows up to $-\infty$ whenever your intraday lookback window has fewer bars than stocks ($T < n$, rank-deficient zero eigenvalues $\mathcal{S}_+^n$)! **`Bures-Wasserstein` (`GWB`)** uses matrix square roots $\Sigma^{1/2}$ instead of $\log$, remaining 100% smooth and crash-proof even on rank-deficient 15-bar covariance matrices!
  - **`SPDNet` (`BiMap`, `ReEig`, `LogEig` & Stiefel Manifold):** Neural layers operating directly on covariance matrices: `BiMap` compresses $n \times n \to m \times m$ via orthogonal **Stiefel** matrices $\mathbf{W}^\top \Sigma \mathbf{W}$, `ReEig` floors tiny eigenvalues at $\epsilon > 0$ (like ReLU for eigenvalues!), and `LogEig` maps cleanly to flat Euclidean output space.
  - **`RMT` (Random Matrix Theory) & Marchenko-Pastur Bulk Clipping / Stieltjes Shrinkage:** When estimating correlations among $n=50$ stocks over $T=100$ bars, **Marchenko-Pastur Law** gives the exact mathematical cutoff $\lambda_+ = \sigma^2(1 + \sqrt{n/T})^2$ below which sample eigenvalues are pure random estimation noise—letting you clip noise eigenvalues flat (`RMT-AIRM`) or apply heavy Ridge (`Stieltjes`) shrinkage (`Kelly et al., 2024`).

### Topological Data Analysis (`TDA`): Persistent Homology ($H_0, H_1$), Landscapes, Images & Persistent Entropy
- **Plain English:** Measuring the *geometric shape* of a 500-stock cloud (or a Takens phase-space trajectory) as you gradually inflate balls of radius $\epsilon$ around every data point (**Vietoris-Rips Filtration**):
  - **$H_0$ (Connected Components) & $H_1$ (1D Loops / Holes):** Tracks the exact radius $\epsilon_{\text{birth}}$ where clusters merge or closed oscillatory loops appear, and $\epsilon_{\text{death}}$ where they fill in (**Persistence Diagram**). Before intraday air-pockets or volatility spikes, scattered 500-stock clouds collapse onto tight 1D synchronization filaments, causing loop lifetimes and **Persistent Entropy** to shift sharply.
  - **Persistence Landscapes & Persistence Images:** Because a raw Persistence Diagram has a *different number of dots* on every bar (which neural nets can't ingest), **Landscapes** convert dots into fixed-size piecewise-linear "mountain range" functions `[B, K, R]`, and **Persistence Images** smooth dots onto a fixed 2D pixel grid `[B, 2, G_x, G_y]`.

---

# 7. Rapid A–Z Decoder of Named Papers, Architectures & Benchmarks (2022–2026)

| Name / Acronym | Year | Plain-English 1-Sentence Decoder |
| :--- | :---: | :--- |
| **`ABIDES-MARL`** | 2025 | Multi-agent market simulator adding random network wire-latency jitter so execution/MM bots face realistic strategic counterparty spread-widening. |
| **`AEDL`** | 2025 | Adaptive Event-Driven Labeling pairing directional-change/activity clocks with volatility-scaled triple-barrier stopping times. |
| **`AMA-LSTM`** | 2024 | Adversarial multimodal earnings-call volatility model pairing transcript text with speaker-debiased vocal pitch/hesitation audio frames. |
| **`ARBITER`** | 2025 | Input-Convex Neural Network (`ICNN`) smoothing noisy option implied-volatility surfaces with mathematically guaranteed zero butterfly/calendar arbitrage. |
| **`Attraos`** | 2024 | Chaos-theory forecaster combining backward causal Takens delay embeddings with multi-resolution HiPPO state-space scans to evolve phase-space attractors. |
| **`Axial-LOB`** | 2022 | Factorizes 2D attention over 10-level LOB snapshots into fast gated 1D row (feature) and 1D column (time) passes without rigid CNN column pairing. |
| **`Bi-Mamba+`** | 2024 | Patch Mamba backbone with an automatic correlation-density switch (`SRA Decider`) choosing between Channel-Independent and Channel-Mixing modes. |
| **`BTSF`** | 2022 | Self-supervised pretraining fusing time-domain and phase-preserving complex frequency representations via iterative bilinear outer products. |
| **`CARD`** | 2024 | Channel-Aligned Transformer using causal EMA-smoothed Queries/Keys to stop attention jitter and an $l^{-1/2}$ horizon-decay loss. |
| **`CfC`** | 2022 | Closed-Form Continuous-time liquid network solving irregular-tick $\Delta t$ state decay analytically in $\sim 25\,\mu\text{s}$ with zero ODE solver steps. |
| **`CGCMA`** | 2026 | Causal lag-penalized cross-attention fusing irregular news/events into dense intraday bars using a null-event sink token and an absorption trust gate. |
| **`Chimera`** | 2024 | Native 2D Selective State-Space Model scanning simultaneously across time and variates with real trend heads and complex oscillatory seasonal heads. |
| **`Chronos` / `Chronos-Bolt`** | 2024 | Amazon TSFMs: `Chronos-T5` quantizes scaled values into 4,096 vocabulary bins; `Chronos-Bolt` replaces slow token decoding with a $250\times$-faster direct patch-quantile head. |
| **`ChronosX`** | 2025 | Adapter wrapper injecting strictly causal past-only news/surprises (`IIB`) separately from known future calendar schedules (`OIB`) into frozen TSFMs. |
| **`CI-STHPAN`** | 2024 | S&P 500 graph-hypergraph network pairing channel-independent masked patch pretraining with Dynamic Time Warping (`DTW`) elastic group hyperedges. |
| **`CJM` / `SJM`** | 2024 | Continuous/Sparse Statistical Jump Models replacing flickery Gaussian HMMs with sparse feature weighting and total-variation regime-switch penalties. |
| **`Conformal PID`** | 2023 | Control-theoretic distribution-free uncertainty wrapper adjusting prediction intervals online in $< 10\,\mu\text{s}$ with guaranteed adversarial coverage. |
| **`CopulaCPTS`** | 2024 | Shrinks multi-step horizon conformal prediction tubes by 25%–55% by modeling cross-horizon error dependence via an empirical copula. |
| **`CoRA` & `DiTS`** | 2025/26 | Inject Granger-filtered exogenous shocks into frozen TSFMs or Flow-Matching Diffusion Transformers via zero-initialized `adaLN-Zero` modulation. |
| **`CoST`** | 2022 | Self-supervised pretraining splitting causal dilated-CNN trend contrastive learning from complex FFT amplitude/phase contrastive learning. |
| **`DeepOF` & `LOBFrame`** | 2023/24 | Multi-horizon neural alpha model fed stationary 10-level piecewise Order Flow Imbalances (`DeepOF`), audited across small/medium/large tick tiers (`LOBFrame`). |
| **`DeltaLag`** | 2025 | Cross-stock attention explicitly scoring and Top-$K$ pruning pair-specific discrete lead-lag offsets $\delta \in \{1..L_{\max}\}$ from leader $j$ to lagger $i$. |
| **`DGM-PIA`** | 2025 | Solves high-dimensional market-making HJB differential equations mesh-free (`< 20 \mu s`) while camouflaging inventory skew against predatory HFTs. |
| **`Diffusion-TS`** | 2024 | Interpretable diffusion generator decoding clean paths via polynomial trend + Fourier harmonic layers under time-and-FFT loss. |
| **`Dish-TS`** | 2023 | Dual-CONET normalization wrapper learning separate lookback and forecast horizon mean/scale projections (vulnerable to unbounded level drift). |
| **`DLinear` / `NLinear`** | 2023 | Single-layer linear time-series baselines (algebraically equivalent to affine OLS) exposing when heavy Transformers overfit low-SNR noise. |
| **`DS3M` & `GRASS`** | 2023/25 | Switching state-space models coupling discrete per-asset regime jumps with dynamic directed contagion graphs across assets. |
| **`DtACI`** | 2024 | Adaptive Conformal Inference running parallel sleeping-expert learning rates to track abrupt intraday volatility jumps without calm-regime oscillation. |
| **`EarnHFT`** | 2024 | Hierarchical HFT RL bot distilling an exact offline dynamic-programming $Q^*$-teacher into fee/regime specialist DDQNs routed every 60 seconds. |
| **`EX-DRL` & `Tail-Safe`** | 2024/25 | Tail-risk RL combining Generalized Pareto Extreme-Value `CVaR` critics with a white-box `CBF-QP` drawdown barrier and no-trade band. |
| **`FactorGCL`** | 2025 | Cascading hypergraph network stripping known human factors and learned hidden beta factors sequentially to isolate and contrastively regularize pure residual alpha. |
| **`FAN` & `SIN`** | 2024 | Non-stationary normalizers stripping instance-wise top-$K$ Fourier trends (`FAN`) or selecting shift-equivariant orthogonal normalization bases (`SIN`). |
| **`FASCL`** | 2026 | Financial contrastive pretraining aligning stock embeddings with forward cross-stock return correlation distributions for zero-shot stat-arb peer matching. |
| **`FinCast`** | 2025 | 1B-parameter sparse-MoE foundation model pretrained *exclusively* on 20B+ financial bars across frequencies (1s–1w) with joint point-and-quantile pinball heads. |
| **`FITS`** | 2024 | Sub-10k-parameter (`< 0.15 ms`) forecaster performing complex linear frequency interpolation (`rFFT` $\to$ complex matrix $\to$ `irFFT`). |
| **`FlowHFT`** | 2025 | Multimodal market-making policy using 2-to-5-step Optimal-Transport Flow Matching + local HJB tick-grid refinement to avoid Gaussian action averaging. |
| **`FOCuS`** | 2023 | Functional-pruning CUSUM detector evaluating exact all-window, all-magnitude changepoint maximums in `< 200 nanoseconds` per tick. |
| **`Fredformer`** | 2024 | Eliminates `1/f^\beta` low-frequency Transformer bias by whitening individual `rFFT` spectral sub-bands before running linear Nyström cross-variate attention. |
| **`Fréchet-HAR-SPDNet`** | 2025 | Forecasts intraday realized covariance matrices directly on the curved `SPD` manifold using daily/weekly/monthly Riemannian Fréchet means and Stiefel `BiMap` layers. |
| **`FSNet`** | 2023 | Online test-time adaptation scaling conv weights via fast/slow delayed gradient EMAs and recalling historical regime weights from associative memory on sharp breaks. |
| **`HiMTM` & `SimMTM`** | 2024 | Masked time-series pretraining reconstructing series via multi-masked neighbor manifold aggregation (`SimMTM`) or hierarchical unmasked-only pyramids (`HiMTM`). |
| **`HLOB`** | 2024 | Topological LOB CNN filtering 40 book nodes through a Triangulated Maximally Filtered Graph (`TMFG`) to convolve over 2-edges, 3-triangles, and 4-tetrahedra. |
| **`HReC-SDE`** | 2026 | Irregular-tick controlled Neural SDE stabilized by Ornstein-Uhlenbeck restoring drift and coupled Heston/CIR stochastic variance. |
| **`ICON-OCnet`** | 2025 | Pretrained in-context operator Transformer inferring today's unknown transient market-impact Volterra kernel on the fly from 3–10 recent execution episodes. |
| **`IMM`** | 2023 | Multi-level futures market-making RL combining multi-horizon drift supervision, expert imitation, and queue-preserving quote diffing. |
| **`InfoTS`** | 2023 | Information-aware self-supervised framework proving which time-series data augmentations preserve vs. destroy financial stylized facts. |
| **`iTransformer`** | 2024 | Flips Transformer tokenization so each asset's whole lookback window is one token, running self-attention strictly across assets/features. |
| **`JAX-LOB`** | 2023 | GPU-vectorized flat-array XLA limit-order-book matching engine processing $> 3 \times 10^6$ L3 messages/sec across thousands of parallel books. |
| **`K2VAE`** | 2025 | Probabilistic forecaster embedding a linear Koopman operator and neural-gain Kalman filter inside a single-pass VAE (`< 5 ms` ensemble trajectories). |
| **`Koopa` & `KNF`** | 2023 | Koopman operator forecasters separating global Fourier-invariant dynamics from local ridge-DMD transient shock operators (`Koopa`) or closed-loop error feedback (`KNF`). |
| **`Kronos`** | 2025 | Financial candlestick foundation model pretrained on 12B+ `OHLCVA` bars using codebook-free Binary Spherical Quantization (`BSQ`) preserving exact candle geometry. |
| **`Lévy-Hermitian`** | 2022 | Discovers clock-invariant directional stock lead-lag networks using rough-path degree-2 Lévy Areas embedded into complex Hermitian adjacency matrices. |
| **`LOBCAST`** | 2024 | Empirical benchmark proving >80% F1 scores on static FI-2010 drop to 34%–42% on realistic causal NASDAQ LOBSTER tapes once spread hurdles are enforced. |
| **`LOBRE`** | 2026 | Self-supervised L3 message encoder pretrained via masked message modeling and aggregate future order-arrival/imbalance activity targets. |
| **`LOBS5`** | 2023 | Tokenizes atomic 9-field NASDAQ L3 messages into 22 sub-tokens scanned by dual-timescale `S5` state-space layers coupled to `JAX-LOB`. |
| **`Log-NCDE`** | 2024 | Integrates irregular-tick Neural Controlled Differential Equations over coarse intervals using depth-2 log-signatures and vector-field Lie brackets. |
| **`MacMic`** | 2024 | Hierarchical order-execution RL pairing a strictly causal Stacking HMM regime filter with a minute slice-scheduler and sub-second passive limit placer. |
| **`MacroHFT`** | 2024 | Intraday RL soft-mixing 6 `FiLM`-modulated trend/vol specialist policies anchored on rare crashes by a $k$-NN episodic memory bank. |
| **`MaGNet`** | 2025 | Cross-sectional S&P 500 architecture combining per-stock Mamba+MoE encoders with a causal space-time hypergraph and Jensen-Shannon regime hyperedges. |
| **`MambaTS`** | 2024 | Cross-variate patch Mamba removing blurring `Conv1D` layers, adding selective $\Delta$-dropout, and solving an `ATSP` lead-lag asset scan order. |
| **`MarS` / `LMM`** | 2025 | Billion-parameter Large Market Model coupling a 1-minute 3-channel order-batch Transformer with an atomic L3 order Transformer and live matching engine. |
| **`MASTER`** | 2024 | Market-Guided Stock Transformer using an index/dispersion regime vector to gate stock features prior to alternating intra-stock and $N \times N$ inter-stock attention. |
| **`MBOFormer` / `MBOFusion`** | 2026 | Ultra-compact (`7.2k–14.4k` parameter) L1-cache-resident L3 atomic-event Transformers running in `< 100 \mu s` on CPU, fused with a 12-dim physical-clock EMA context. |
| **`MDGNN`** | 2024 | Multiplex graph network fusing point-in-time institutional, supply-chain, sector, and correlation graphs with `ALiBi`-decayed temporal attention. |
| **`ModernTCN`** | 2024 | Pure convolutional backbone decoupling wide-receptive-field depthwise temporal convolutions (`K=51..55`) from grouped feature and cross-variate `1x1` convolutions. |
| **`Moirai` / `Moirai-MoE`** | 2024/25 | Salesforce universal multivariate TSFMs flattening arbitrary numbers of target/covariate series via binary variate attention biases and 4-distribution mixture heads. |
| **`MSE-ITT` & `Time-LLM`** | 2024/25 | Multimodal LLM adaptations reprogramming patches onto text prototypes (`Time-LLM`) or chronologically interleaving tick and news tokens across modality-specific FFNs (`MSE-ITT`). |
| **`NexCP`** | 2023 | Non-exchangeable conformal prediction weighting recent out-of-sample residuals geometrically to bound coverage under continuous market drift. |
| **`OneNet`** | 2023 | Online streaming ensemble dynamically weighting a temporal backbone and cross-variate backbone using delayed Exponentiated Gradient + zero-lag RL disagreement offsets. |
| **`ORDC-CATE`** | 2023 | Offline execution RL compressing raw LOB contexts through a Variational Information Bottleneck (`CATE`) so policies cannot memorize historical training dates. |
| **`Pathformer`** | 2024 | Multi-scale Transformer dynamically routing volatile bars to fine patches (`P <= 4`) and quiet consolidation to coarse patches (`P >= 24`) via dual intra/inter-patch attention. |
| **`Proceed`** | 2025 | Proactive online test-time adapter bridging the $H$-bar label-delay blind spot by predicting low-rank weight modulations directly from unlabeled covariate shift. |
| **`PULSE`** | 2024 | Updates deep adverse-selection / toxic-flow detectors online in `< 250 \mu s` on CPU using low-rank subspace Extended Kalman Filtering as fill markouts mature. |
| **`QRM-DDQN`** | 2025 | Execution RL trained inside an endogenous Queue-Reactive point-process LOB tracking exact 3-way `(ahead, bot, behind)` FIFO queue priority. |
| **`Relaver`** | 2025 | Latency-compensated execution RL augmenting state with in-flight uncommitted orders and live round-trip wire telemetry $\hat{\tau}_{\text{RTT}}$ plus minimum hold commitments. |
| **`rSig`** | 2023/25 | Randomized Path Signatures projecting exponential $\mathcal{O}(d^M)$ multi-asset signature geometry into `< 50 \mu s` fixed random Johnson-Lindenstrauss reservoirs. |
| **`RWKV-TS`** | 2024 | Linear-time recurrent Transformer using 1-step Token-Shift differences and $\mathcal{O}(1)$ exponentially decaying `WKV` accumulators without KV-cache growth. |
| **`S-Mamba`** | 2025 | Variate-inverted Mamba scanning bidirectionally across the $V$ asset tokens in $\mathcal{O}(V)$ linear time while per-asset MLPs step forward in time. |
| **`S2P2`** | 2024 | Continuous-time state-space point process evolving complex HiPPO memory with instantaneous Dirac jumps at irregular tick arrivals (`< 50 \mu s` CPU step). |
| **`SAMBA`** | 2025 | Pairs temporal Mamba sequence encoding with Chebyshev-polynomial adaptive graph convolutions over 80+ technical and cross-index indicators. |
| **`SAN`** | 2023 | Slice-level Adaptive Normalization whitening short sub-window slices independently and predicting future horizon slice volatility via a detached Stage-1 net. |
| **`SBA-THP` & `sd-PNHP`** | 2022/25 | Financial point-process architectures conditioning parallel continuous-time LSTMs on book state (`sd-PNHP`) or biasing causal self-attention logits by shock trade size (`SBA-THP`). |
| **`SBTS`** | 2024 | Training-free path-space Entropic Schrödinger Bridge generating joint multi-step paths via closed-form Nadaraya-Watson kernel drift. |
| **`SCOD`** | 2024 | Selective Classification Under OOD Shift combining calibrated win probabilities with density-ratio OOD scores to trigger cost-aware `NO TRADE` abstention. |
| **`SD-BOCPD`** | 2025 | Score-Driven Bayesian Online Changepoint Detection embedding Student-$t$ GAS updates inside run-length hypotheses to separate smooth metaorder flow from regime breaks. |
| **`Sig-Trading` & `SigFormer`** | 2023 | Path-signature portfolio/hedging systems solving closed-form expected-signature QPs (`Sig-Trading`) or running grade-by-grade causal tensor attention (`SigFormer`). |
| **`SigGate` & `VSig`** | 2025/26 | Driving recurrent forget gates via Hoff lead-lag sliding signatures (`SigGate`), or embedding rough power-law memory decay directly inside Volterra Signatures (`VSig`). |
| **`SigKer-NSDE`** | 2023 | Trains conditional Neural SDE market path generators non-adversarially using the PDE-based strictly proper Signature Kernel score. |
| **`SiMBA`** | 2024 | Stabilizes wide-channel Mamba stacks by mixing hidden feature channels in the frequency domain via block-diagonal complex `EinFFT` layers. |
| **`SoftCLT`** | 2024 | Replaces hard binary contrastive negatives with continuous distance-weighted instance and lag similarities so windows in shared market regimes aren't repelled. |
| **`StockMixer`** | 2024 | Pure MLP cross-sectional S&P 500 architecture pairing multi-scale causal triangular time mixing with an $\mathcal{O}(Nm)$ rank-$m$ (`m=8`) market-factor bottleneck (`< 0.5 ms`). |
| **`Sundial`** | 2025 | Trillion-point foundation Transformer equipped with a continuous `TimeFlow` Optimal-Transport ODE velocity head sampling 100 joint future paths in `5–15 ms`. |
| **`TF-C`** | 2022 | Time-Frequency Consistency pretraining enforcing latent alignment between time-domain encoders and frequency-domain encoders. |
| **`THGNN`** | 2022 | Dynamic equity graph network splitting positive and negative return correlations into separate heterogeneous GAT branches to prevent hedging-pair oversmoothing. |
| **`TiDE`** | 2023 | Fast residual MLP encoder-decoder cleanly separating static metadata, past-only observed shocks, and known future calendar covariates. |
| **`Time-IMM`** | 2025 | Irregular multimodal fusion engine aligning asynchronous timestamps via causal Gaussian kernel averaging (`RecAvg`) or `Time2Vec` + continuous `ALiBi` cross-attention. |
| **`Time-MoE`** | 2025 | Billion-parameter point-wise SwiGLU sparse Mixture-of-Experts foundation model with multi-resolution direct forecast heads. |
| **`TimeMachine`** | 2024 | Quadruple-Mamba two-scale resolution pyramid capturing coarse drift and fine fluctuations across both time and channel axes. |
| **`TimeMixer` / `TimeMixer++`** | 2024/25 | Multi-scale bottom-up seasonal and top-down trend MLP pyramids (`TimeMixer`), upgraded to 2D dominant-period axial time-imaging (`TimeMixer++`). |
| **`TimesFM`** | 2024 | Google decoder-only patched TSFM emitting $4\times$-wider output horizon patches (`h_out=128` vs. `p_in=32`) to slash rollout error compounding. |
| **`TimeXer`** | 2024 | Fuses noisy external macro/event series into endogenous patches safely through a single summary Global Token cross-attention bottleneck. |
| **`TLOB`** | 2025 | Dual-attention LOB Transformer alternating temporal and 40-level spatial self-attention behind a differentiable Bilinear Normalization (`BiN`) layer and spread-hurdle labels. |
| **`TMDM`** | 2024 | Centers a conditional multi-asset diffusion bridge directly around a deterministic Transformer point forecast so diffusion models only residual covariance shocks. |
| **`Toto`** | 2024/25 | Datadog multivariate TSFM interleaving temporal RoPE attention with proportional cross-variate blocks and a fat-tailed Student-$t$ Mixture (`SMM`) head. |
| **`TS-JEPA`** | 2025 | Augmentation-free latent-predictive pretraining predicting EMA target patch embeddings under $\ell_1$ loss, ignoring coin-flip tick noise to isolate slow regime states. |
| **`TSDiff` & `TSFlow`** | 2023/25 | Probabilistic path generators: `TSDiff` steers S4 diffusion at test time via observation self-guidance; `TSFlow` flows from an autocorrelation-matched GP prior in 4–16 ODE steps (`2 ms`). |
| **`VMDNet`** | 2025 | Runs Variational Mode Decomposition strictly inside each causal sliding window (`[t-W+1, t]`) and learns to discount right-edge boundary jitter via mode-specific TCNs. |
| **`xLSTMTime` & `StoxLSTM`** | 2024/25 | Financial adaptations of exponential-gated scalar (`sLSTM`) and $d \times d$ covariance-matrix (`mLSTM`) recurrent backbones (`StoxLSTM` adds variational latent state transitions). |
