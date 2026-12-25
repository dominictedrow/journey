# Black-Box Input / Output & Data-Curation Specifications for the 7 Selected Architectures

**Purpose:** Treats each of your 7 chosen architectures (`#1 MBOFusion`, `#2 TLOB`, `#3 DeltaLag`, `#6 Fredformer`, `#8 Sundial`, `#9 CGCMA`, `#10 MacroHFT`) strictly as a **plug-and-play black box** for flowchart design—specifying the exact raw feeds required, when the box fires (clock), the exact input tensors/columns, the data curation required upstream, and every primary + tap-able output vector coming out of the box. Internal layer math is omitted.

---

## Box #1: `MBOFusion` (2026) — Atomic Order-Event + Slow Context Reader
- **Feed Required:** Level-3 Market-By-Order (`MBO`) atomic order feed on a single instrument (e.g., CME `ES` futures MDP 3.0 or `SPY` NASDAQ ITCH)—every individual order `Add`, `Cancel`, `Modify`, and `Trade` message.
- **When It Fires (Clock):** Event-driven (can fire on every book event, every $N$-th event, or be queried at any snapshot instant $t$ using the latest 128 events in its ring buffer). Latency: **`< 0.1 ms` on CPU**.
- **Exact Inputs (3 Plugs):**
  1. **`event_types` — Shape `[128]` (Integers `0..3`):** The last 128 atomic events on that instrument (`0 = Add Limit Order`, `1 = Cancel Order`, `2 = Modify Order`, `3 = Trade Execution`).
  2. **`event_scalars` — Shape `[128, 4]` (Floats):** Four numbers per event:
     - `col 0`: **Order Side** (`+1.0` = Bid / Buy, `-1.0` = Ask / Sell).
     - `col 1`: **Tick Distance From Best Quote** (`log(1 + tick_offset)` measured against the standing best bid/ask *immediately before* that event arrived; `0` = right at the touch).
     - `col 2`: **Order Size** (`log(1 + contracts_or_shares)`).
     - `col 3`: **Elapsed Time Since Previous Event** (`log(1 + delta_t_microseconds)`).
  3. **`slow_context` — Shape `[12]` (Floats):** A 12-number physical-clock summary sampled at current instant $t$ so quote-stuffing bursts don't blind the 128-event buffer:
     - Multi-minute trailing mid-price return/drift (e.g., 1m, 5m, 15m),
     - Trailing realized volatility,
     - Time-weighted bid-ask spread,
     - Resting Level-1 bid & ask depth,
     - Recent order-add arrival rate (`events/sec`),
     - Recent cancel arrival rate (`events/sec`),
     - Recent trade execution rate (`trades/sec`),
     - Order-to-trade ratio,
     - Normalized fraction of trading session remaining (`time_to_1600_ET`, `1.0` at open $\to$ `0.0` at close).
- **Data Curation Handled Before the Box:**
  - Zero raw dollar prices (`6012.25`) ever enter—everything is converted to **integer tick offsets** from the pre-event best quote so the model never breaks when the S&P hits new highs.
  - Heavy-tailed sizes and microsecond gaps get `log1p` compression + rolling training-fold Z-score scaling.
  - Exchange multi-fill sweeps (one market order matching 6 resting limit orders at the exact same nanosecond) are ordered strictly by exchange sequence ID.
- **Exact Outputs Coming Out of the Box:**
  - **Primary Output — `dir_probs` `[3]` (Floats summing to `1.0`):** `[P(Down), P(Flat_Inside_Deadband), P(Up)]` over a short microstructure horizon (typically next 1 to 10 seconds or next 50–100 book updates), plus derivable net directional score `P(Up) - P(Down) in [-1, +1]`.
  - **Tap-able Latent Vector — `h_mbo` `[32]` (Floats):** Compact fused microstructure state vector right before the 3-way classifier head (can be sampled at bar closes or ticks to feed downstream bar or execution models).

---

## Box #2: `TLOB` (2025) — Level-2 Multi-Level Order-Book Snapshot Reader
- **Feed Required:** Level-2 (`MBP`) 10-level order-book snapshots on a single instrument (`ES` or `SPY`, or per liquid mega-cap)—aggregated total volume at the top 10 Bid prices and top 10 Ask prices (no individual Order IDs needed).
- **When It Fires (Clock):** Every Level-2 book update or fixed sub-second snapshot grid (e.g., every `100 ms`, `250 ms`, or `1 sec`). Latency: **`1–3 ms` on GPU**.
- **Exact Input (1 Plug):**
  - **`lob_window` — Shape `[128, 40]` (Floats):** The last 128 snapshots of the 10-level book, ordered at each row as:
    `[AskPrice_1, AskVol_1, BidPrice_1, BidVol_1, AskPrice_2, AskVol_2, BidPrice_2, BidVol_2, ..., Level_10]`
    *(Optional upgrade: adding or substituting the 20 stationary piecewise Bid/Ask **Order Flow Imbalance** columns so unit-root price drift is already differenced).*
- **Data Curation Handled Before the Box:**
  - **Flush across session boundaries/halts:** Never let a 128-row window straddle yesterday's 4:00 PM close and today's 9:30 AM open.
  - Coarse rolling multi-day Z-score baseline per column; `TLOB`'s built-in **Bilinear Normalization (`BiN`)** front-end then automatically centers local price drift across the 128 rows while preserving cross-level volume ratios across the 40 columns *strictly inside each 128-step slice*.
  - Training labels compare trailing smoothed mid-price vs. forward smoothed mid-price and only tag `Up` or `Down` when the move **exceeds the empirical bid-ask spread**.
- **Exact Outputs Coming Out of the Box:**
  - **Primary Output — `spread_clear_probs` `[3]` (Floats summing to `1.0`):** `[P(Down_Beyond_Spread), P(No_Spread_Clearing_Move), P(Up_Beyond_Spread)]` over short horizon $h$ (e.g., 5s–60s). Note that `1 - P(Flat)` directly measures **probability that an imminent move is large enough to beat the spread**.
  - **Tap-able Latent Vector — `h_tlob` `[64]` or `[128]` (Floats):** Compressed terminal spatial-temporal book vector summarizing 10-level depth pressure and spoofing/layering geometry.

---

## Box #3: `DeltaLag` (2025) — 500-Stock Dynamic Lead-Lag Ripple Finder
- **Feed Required:** Synchronized intraday bar panel across all `N = 500` S&P 500 constituents (optionally adding `ES`/`SPY`/`ZN` as extra nodes `N = 503`), built strictly from **NBBO Bid/Ask Quote Midpoints** + traded volume.
- **When It Fires (Clock):** Synchronized bar close across the cross-section (e.g., every **15-second**, **30-second**, **1-minute**, or **5-minute** bar). Latency: **`< 3 ms` on GPU** for all 500 stocks simultaneously.
- **Exact Input (1 Plug):**
  - **`stock_panel` — Shape `[500, T, F]` (Floats):**
    - `500`: Active point-in-time S&P 500 constituent slots.
    - `T`: Trailing lookback bars (typically `T = 20` to `30` bars, allowing lag search up to `L_max = 5` to `10` bars back).
    - `F`: `6` to `16` per-stock bar features: `[Midpoint_Open_Ret, Midpoint_High_Ret, Midpoint_Low_Ret, Midpoint_Close_Ret, Diurnally_Adjusted_RVOL, Quoted_Spread_Bps, Quote_Imbalance, Midpoint_VWAP_Dev]`.
- **Data Curation Handled Before the Box:**
  - **Quote-to-Quote Synchronization (Mandatory):** Every stock's bar OHLC is computed from its prevailing **NBBO quote midpoint** at exact bar boundaries—never last-trade prints (which create fake lead-lag toward fast-trading stocks when a slower S&P stock hasn't traded in 12 seconds).
  - **Diurnal Volume Adjustment & Cross-Sectional Z-Scoring:** Volume divided by trailing 20-day time-of-day median; features cross-sectionally Z-scored and clipped at `±3 sigma` at each bar close; halted stocks masked to zero.
- **Exact Outputs Coming Out of the Box:**
  - **Primary Output — `stock_leadlag_scores` `[500]` (Floats):** Predicted next-bar relative outperformance / ranking score $\hat{y}_i$ for each of the 500 S&P stocks.
    - *For index (`ES`/`SPY`) trading:* Taking the **market-cap-weighted sum** $\sum_{i=1}^{500} w_i^{\text{cap}} \hat{y}_i$ (or the spread between mega-cap leader scores and lagging constituent scores) yields a direct scalar **Index Catch-Up / Ripple Impulse** predicting whether lagging S&P components are about to pull the index higher or lower!
  - **Tap-able Diagnostic Output — `sparse_leader_graph` `[500, K_top, 3]`:** For every stock $i$, the exact **Top-$K$ (`K = 5..15`) active `(Leader_Ticker_ID, Lag_Bars_Ago, Attention_Weight)`** pairs driving it right now, plus **`lag_aligned_features` `[500, F]`** (the gathered raw historical features of those discovered leaders).

---

## Box #6: `Fredformer` (2024) — Multi-Frequency Intraday Bar Forecaster
- **Feed Required:** Synchronized multivariate intraday bar streams—any combination of `V` continuous intraday series (e.g., `V = 20` to `100` channels covering `ES`/`SPY` returns, 0DTE `NPG`/`DOFI`/`Charm`/`Vanna`, `ES-SPY` basis, `DSPX`/`FCIX` dispersion, `ZN` 10Y yields, `6J` Yen, sector midpoint returns, breadth, and microstructure summary bars).
- **When It Fires (Clock):** Equidistant bar clock (e.g., every **10-second**, **1-minute**, or **5-minute** bar close; FFT requires evenly spaced time steps). Latency: **`1–3 ms` on GPU**.
- **Exact Input (1 Plug):**
  - **`multivariate_bars` — Shape `[L, V]` (Floats):**
    - `L`: Trailing lookback length (power-of-2 or even lengths like `L = 64`, `96`, `128`, or `256` bars give the cleanest `rFFT` frequency bins).
    - `V`: Number of parallel input series/features (`V` channels).
- **Data Curation Handled Before the Box:**
  - **Stationary / Detrended Channels Only (No Raw Index Levels):** Raw price levels (`6015.50`) have start-vs-end height jumps across window `L` that cause FFT "Gibbs ringing" edge distortion. Price channels enter as **log-returns** or **Tempered Fractional Differences (`T-FFD`, $d \approx 0.35$)**, volume/volatility channels enter **time-of-day deseasonalized**, and overnight gaps enter as a separate non-FFT feature or session-aligned window.
  - Per-window causal `RevIN` centering runs at the entry/exit of the box, while internal `rFFT` sub-band whitening automatically boosts quiet 2–15m cycle bands to equal footing with slow multi-hour drift.
- **Exact Outputs Coming Out of the Box:**
  - **Primary Output — `multi_step_forecast` `[H, V]` (or `[H, V_target]` Floats):** Point trajectory forecast for the next `H` bars (e.g., next `H = 5`, `15`, or `30` bars, bar-by-bar) across your target series (such as `ES` micro-price return path, realized volatility path, and order-flow path).
  - **Tap-able Latent Vector — `h_freq` `[V, D]` (Floats):** Frequency-debiased embeddings per channel isolating fast, medium, and slow cyclical states before `irFFT` reconstruction.

---

## Box #8: `Sundial` (2025) — Probabilistic Multi-Bar Path Generator (`TimeFlow`)
- **Feed Required:** Continuous historical bar sequence of the target series you want full Monte Carlo risk/barrier paths for (e.g., `ES` or `SPY` midpoint/micro-price bar increments or fractionally differenced prices).
- **When It Fires (Clock):** Uniform bar clock (e.g., every **1-minute**, **15-second**, or **adaptive activity** bar close). Latency: **`5–15 ms` on GPU** for **100 parallel future paths** simultaneously.
- **Exact Inputs (2 Plugs):**
  1. **`target_history` — Shape `[T]` (or `[N_series, T]` Floats, processed channel-independently):** Trailing continuous history in multiples of patch size `16` (e.g., `T = 128`, `256`, or `512` bars).
  2. **`obs_mask` — Shape `[T]` (Binary `0/1`):** `1` for observed bars, `0` for any padded/pre-open slots.
  *(Note: If you want `Sundial`'s `TimeFlow` velocity head to also condition on external embeddings from your other models rather than pure univariate `ES` history, `Sundial`'s conditioning vector `h_T` accepts concatenated external context via fine-tuning or zero-initialized `adaLN-Zero` modulation).*
- **Data Curation Handled Before the Box:**
  - Feed **bounce-free midpoint/micro-price log-returns** (or cumulative intra-session log-return path) rather than raw trade prints; `Sundial` handles per-window causal mean/std scaling (`RevIN`) internally and inverts scaling onto all 100 generated trajectories.
- **Exact Outputs Coming Out of the Box:**
  - **Primary Output — `sampled_paths` `[100, H]` (Floats):** `M = 100` (or `256`) **jointly correlated future bar-by-bar price/return trajectories** over the next `H` steps (e.g., next `16` or `32` bars).
  - **Derived Risk & Barrier Scalars Computed Directly From Those 100 Paths (`< 0.1 ms` math on `[100, H]`):**
    - `p_hit_target_first` $\in [0, 1]$: Fraction of the 100 paths that touch `+Target` *before* touching `-Stop` prior to horizon `H`.
    - `p_hit_stop_first` $\in [0, 1]$: Fraction of paths hitting `-Stop` first.
    - `expected_return` & `quantile_fan`: Median (`p50`), `p10`, `p25`, `p75`, `p90` at every future minute `1..H`.
    - `cvar_95`: Average worst-case loss across the worst 5% of simulated paths (**Expected Shortfall**).
    - `path_skew`: Upside tail excursion divided by downside tail excursion.

---

## Box #9: `CGCMA` (2026) — Breaking-News & Macro-Event-to-Bar Fusion Engine
- **Feed Required:** Two asynchronous streams:
  1. Continuous numeric market bar stream (or hidden states from a numeric bar model), AND
  2. Real-time discrete text/macro events (wire headlines, SEC 8-K filings, scheduled econ prints like CPI/NFP/PMI formatted as text/surprise vectors, FOMC statements/Q&A chunks) converted to vectors by a frozen fast text encoder.
- **When It Fires (Clock):** At every numeric bar close `t` (e.g., every **10-second** or **1-minute** bar). Latency: **`< 1–2 ms` on GPU** once incoming text embeddings are cached asynchronously upon arrival.
- **Exact Inputs (5 Plugs):**
  1. **`numeric_bars` (`X_endo`) — Shape `[L, C]` (Floats):** Last `L` bars of numeric market features (or upstream numeric model embeddings) up to bar `t`.
  2. **`event_embeddings` (`E_exo`) — Shape `[M_max, D_emb]` (Floats):** Pre-computed text embeddings (e.g., `D_emb = 384` or `768`) for up to `M_max` (e.g., `16` or `32`) recent events within the lookback window. *(Can be all-padding when zero news occurred!)*
  3. **`wire_lags` (`dt_wire`) — Shape `[L, M_max]` (Floats):** Exact age in seconds `t - t_wire >= 0` of each event `k` at bar `t`.
  4. **`causal_ready_mask` (`dt_emb_mask`) — Shape `[L, M_max]` (Booleans):** `True` **only** if the text arrived *and* finished LLM embedding on or before bar close `t` (`t_emb <= t`); `False` otherwise.
  5. **`event_metadata` (`U_meta`) — Shape `[M_max, D_meta]` (Floats):** Source tier/credibility flag, event category (macro print vs. single-stock 8-K vs. Fed speak vs. wire headline), and cosine novelty score.
- **Data Curation Handled Before the Box:**
  - **Tri-Timestamp Gate:** Logs `t_occ` (event time), `t_wire` (packet receipt), and `t_emb` (encoder finish time), masking strictly on `t_emb <= t`.
  - **Cosine Novelty Deduplication:** Drops or down-weights syndicated duplicate headlines (`cosine_sim > 0.92` within trailing 15 minutes) so wire-spam doesn't trick the freshness clock into thinking a 10-minute-old story is brand new.
  - **Built-in Null-Event Sink:** When `causal_ready_mask` is all-`False` (95% of intraday bars), the box automatically routes 100% of attention to its zero-value sink token—no `NaN`s and zero stale-news bleed.
- **Exact Outputs Coming Out of the Box:**
  - **Primary Output 1 — `event_adjusted_forecast` `[H]` (Floats):** Multi-step forward return/drift forecast incorporating any live unabsorbed event shock (collapsing smoothly to the pure numeric forecast when no fresh news is active).
  - **Primary Output 2 — `news_trust_gate` (`g_bar`) `[1]` (Scalar in `[0.0, 1.0]`):** Exact diagnostic telling downstream boxes **how much active, unabsorbed news shock is currently driving the state** (`0.0` = quiet/no news or shock already fully priced into `ES`; near `1.0` = fresh unabsorbed catalyst in progress).
  - **Tap-able Latent Vector — `h_fused` `[D]` (Floats):** The event-modulated market state vector $\tilde{h}_t$.

---

## Box #10: `MacroHFT` (2024) — Multi-Regime Specialist Policy Mixer & Crash-Memory Executor
- **Feed Required:** Consolidated market/signal state vector at decision time `t` + rolling macro trend/volatility context + **the bot's own live private account/position telemetry**.
- **When It Fires (Clock):** Tactical execution clock (e.g., every **1-second**, **5-second**, **15-second**, or **1-minute** decision step). Latency: **`< 1.5 ms` on GPU/CPU** (including nearest-neighbor crash-memory lookup).
- **Exact Inputs (3 Plugs):**
  1. **`market_and_signal_state` (`s_mkt`) — Shape `[F_micro]` (Floats, typically `32` to `300` numbers):** Whatever live market features and upstream model outputs you feed into the decision layer (e.g., book spreads/depths, 0DTE gamma/flow scalars, and/or predictions/probabilities/quantiles tapped from your upstream boxes).
  2. **`regime_context` (`c_macro`) — Shape `[F_macro]` (Floats, `6` to `8` numbers):** Strictly backward-looking linear price-trend slopes and realized return volatility computed across 3 trailing timescales (e.g., trailing `5m / 30m / 120m` slope and vol). Used by the 6 specialist sub-agents (`Up/Flat/Down × High-Vol/Low-Vol`) and their `FiLM` modulation gates.
  3. **`private_bot_state` (`s_priv`) — Shape `[4]` (Floats):**
     - `col 0`: **Current Normalized Position** (e.g., `-1.0` full short, `0.0` flat, `+1.0` full long, or discrete/fractional contract count).
     - `col 1`: **Current Unrealized Trade PnL** (in volatility-scaled bps since entry).
     - `col 2`: **Normalized Session Time Remaining** (`1.0` at 9:30 AM $\to$ `0.0` at your 3:55 PM flat-by-close cutoff).
     - `col 3`: **Live Round-Trip Friction Ratio** (`current_spread_plus_fees / current_volatility`).
- **Data Curation Handled Before the Box:**
  - Rolling causal Z-scores on all continuous `s_mkt` and `c_macro` inputs.
  - **Strict Training-Only Isolation:** During offline training, historical data is sliced into 6 trend/vol buckets (using training-fold 33rd/67th percentile cutoffs) and an episodic crash memory bank (`<= 10,000` key-value historical states) is populated strictly from past training folds—never validation/test dates.
  - Training reward deducts realistic half-spread + slippage + commission on every position change `|action - current_position|`.
- **Exact Outputs Coming Out of the Box:**
  - **Primary Output 1 — `action_q_values` `[N_actions]` & `target_position`:** Expected friction-adjusted action values across discrete target position levels (e.g., `{-1 Short, 0 Flat, +1 Long}` or tiered contract sizes `{-2, -1, 0, +1, +2}`), yielding the chosen **Target Position** (`argmax`).
  - **Primary Output 2 — `specialist_weights` `[6]` (Floats summing to `1.0`):** The live soft-mixing weights showing which of the 6 regime specialists (`High-Vol Downtrend`, `Low-Vol Flat`, `High-Vol Uptrend`, etc.) is currently in control.
  - **Primary Output 3 — `crash_memory_q` `[N_actions]` & `memory_similarity` `[1]`:** Nearest-neighbor historical crash/squeeze value estimate and cosine similarity to the closest past tail event in memory (a natural red-flag alarm when similarity to historical flash-crash books spikes).

---

## Side-by-Side I/O & Clock Cheat Sheet (For Flowchart Wiring)

| Box | Natural Clock | What Goes IN | What Comes OUT |
| :--- | :--- | :--- | :--- |
| **`#1 MBOFusion`** | L3 Order Event (`< 0.1 ms`) | Last `128` raw `Add/Cancel/Trade` tick events `[128, 5]` + `12` slow multi-min stats | `[P(Down), P(Flat), P(Up)]` (1–10s horizon) + `32`-dim micro-state |
| **`#2 TLOB`** | L2 Book Snapshot (`100ms–1s`) | Last `128` 10-level Bid/Ask price-volume snapshots `[128, 40]` | `[P(Down), P(Flat), P(Up)]` **clearing spread** + `64`-dim L2 state |
| **`#3 DeltaLag`** | Sync Cross-Stock Bar (`15s–5m`) | All `500` S&P stocks' NBBO-midpoint bar features `[500, T=20..30, F]` | `500` stock lead-lag scores (cap-weighted = **Index Ripple**) + Top-$K$ `(Leader, Lag)` map |
| **`#6 Fredformer`** | Uniform Bar Close (`10s–5m`) | `[L=64..256, V]` stationary intraday indicator, flow, basis & 0DTE series | `[H, V_target]` multi-bar trajectory forecast + `[V, D]` frequency-balanced latents |
| **`#8 Sundial`** | Uniform Bar Close (`15s–5m`) | `[T=128..512]` bounce-free target return series (+ mask / optional context) | **`100` full future `H`-bar paths `[100, H]`** $\to$ `P(Target before Stop)`, quantiles & `CVaR` |
| **`#9 CGCMA`** | Bar Close + Async Events (`10s–1m`) | `[L, C]` numeric bars + `[M_max, D_emb]` news/8-K/macro vectors + wire/embed timestamps | `[H]` event-adjusted return forecast + **`[0..1]` active-news trust scalar** + fused latent |
| **`#10 MacroHFT`** | Tactical Step (`1s–1m`) | Market/model signals `[F_micro]` + 3-scale trend/vol `[F_macro]` + **bot inventory/PnL/time `[4]`** | **Target position** (`{-1, 0, +1}` or tiers) + `[6]` regime weights + crash-memory similarity |
