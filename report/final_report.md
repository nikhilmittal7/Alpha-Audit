# AlphaAudit — NSE Strategy Validation & Backtesting Lab
*Algorithmic Strategy Design and Honest Backtesting on the Indian Equity Market*  
**Author:** Nikhil Mittal · MBA (FinTech & AI) · LinkedIn: https://www.linkedin.com/in/nikhil-mittal-049520290

> **Disclaimer:** *Educational research project, not investment advice.* All transaction costs, statutory taxes, and risk-free rate proxies are conservative placeholders configured in `config.yaml` and must be verified against current NSE/SEBI circulars, broker charge sheets, and RBI/CCIL T-bill yields before relying on any figure.

---

## 1. Objective & Executive Summary

Most retail algorithmic trading showcases fail because they commit silent look-ahead bias, ignore Indian equity delivery charges and slippage, overfit parameters on the full historical sample, and hide drawdowns. This study applies institutional backtesting discipline to four simple, rule-based long-only strategies on the Indian equity market (`^NSEI` and five liquid Nifty 50 large-cap stocks) from **2012-01-03 to 2026-12-18** (**14.96 years**, 3,674 trading days).

**Honest Headline Result (at 1× placeholder delivery costs ≈ 0.3225% round-trip, zero leverage, `shift(1)` execution, `rf = 6.5%` p.a.):**
- **Buy & Hold (Nifty 50)** delivered **12.25% CAGR**, **16.04% volatility**, **0.40 Sharpe**, and **-38.44% max drawdown** (`INR 10.0L → INR 53.90L`).
- The classic **MA Crossover (50/200)** failed badly (**3.85% CAGR, -0.17 Sharpe, -42.42% max drawdown**), ranking at the **4.0th percentile** of 1,000 exposure-matched random-signal simulations (`p = 0.960`).
- **MA Crossover (20/50)** trailed Buy & Hold over the full sample (**8.01% CAGR, 0.17 Sharpe**) but cut max drawdown nearly in half (**-21.49%**) and beat Buy & Hold on risk-adjusted return in the 2020–2026 out-of-sample test window (**0.43 vs 0.34 Sharpe**).
- **RSI Mean Reversion (Filtered: `RSI<30 & Close>SMA200`)** generated high per-trade quality (**66.7% win rate, 6.86 PF, -4.63% max DD**) but fired only **6 trades in 15 years (2.3% exposure)**, yielding **0.74% CAGR** with idle cash at 0%. Removing the trend filter destroyed capital (**-1.42% CAGR, -39.22% unrecovered drawdown**).
- **Cross-Sectional Momentum Top-2 (6M–1M)** achieved the highest headline return (**14.60% CAGR, 0.44 Sharpe**), *but* carries severe **survivorship bias** (today's 5 winners chosen in hindsight), deeper drawdown (**-45.52%**), high cost drag (**INR 6.98 lakh** paid; falls to **11.68% CAGR** below Buy & Hold at 3× costs).
- **Rolling Walk-Forward MA optimization** suffered severe overfitting decay: **mean in-sample Sharpe +0.58 collapsed to mean out-of-sample Sharpe -0.21** (stitched OOS CAGR **3.40%** vs **10.17%** Buy & Hold over identical dates).

---

## 2. Data & Data Quality Audit

All data were downloaded via the free `yfinance` API with `auto_adjust=True`, cached locally in `data/raw/`, validated in `src/data_loader.py`, and saved to `data/processed/`.

| Ticker | Start | End | Years | Rows | Missing | Dupes | Zero-Vol Days | Outliers (>20%) | Max Gap (days) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `^NSEI` | 2012-01-03 | 2026-12-18 | 14.96 | 3,674 | 0 | 0 | 283 (7.70%) | 0 | 6 |
| `RELIANCE.NS` | 2012-01-02 | 2026-12-18 | 14.96 | 3,691 | 0 | 0 | 4 (0.11%) | 0 | 6 |
| `HDFCBANK.NS` | 2012-01-02 | 2026-12-18 | 14.96 | 3,691 | 0 | 0 | 4 (0.11%) | 0 | 6 |
| `TCS.NS` | 2012-01-02 | 2026-12-18 | 14.96 | 3,691 | 0 | 0 | 4 (0.11%) | 0 | 6 |
| `INFY.NS` | 2012-01-02 | 2026-12-18 | 14.96 | 3,691 | 0 | 0 | 4 (0.11%) | 1 | 6 |
| `ICICIBANK.NS` | 2012-01-02 | 2026-12-18 | 14.96 | 3,691 | 0 | 0 | 4 (0.11%) | 0 | 6 |

**Audit findings & limitations:**
1. **Single flagged outlier (`INFY.NS`, 2013-04-12: `-21.26%`)**: Verified as a genuine market event (Infosys Q4 FY13 earnings/guidance sell-off), so it was **retained**, not dropped.
2. **Zero-volume days**: `^NSEI` reports 283 zero-volume sessions (7.70%)—a known Yahoo Finance index artifact, not missing trading days. Each stock has 4 zero-volume sessions (0.11%), consistent with special Muhurat/truncated sessions.
3. **Survivorship bias**: The five individual NSE stocks represent *today's* dominant Nifty leaders. Any cross-sectional stock strategy evaluated on them has upward hindsight bias relative to a point-in-time Nifty 50 constituent archive.
4. **Price-index vs Total Return Index**: `^NSEI` excludes dividend reinvestment (~1.2%–1.5%/yr historically), making index-timing comparisons slightly *easier* than beating the true Nifty 50 TRI.
5. **Free vendor risk**: Yahoo Finance occasionally drops candles or revises corporate-action adjustments retroactively; production research requires licensed exchange bhavcopy data.

---

## 3. Methodology & Anti-Bias Controls

### 3.1 Execution & No-Look-Ahead Convention
- Every indicator (`SMA`, `EMA`, Wilder's `RSI`, Bollinger Bands, `ROC`, `6M-1M` momentum) is implemented from scratch in `src/indicators.py` using strictly backward-looking operations.
- Every strategy returns raw binary signals (`0/1`) or weights (row sum ≤ 1.0) computed on day `t` close.
- `src/backtest.py` enforces **`position[t+1] = raw_signal[t]`** (`shift_days >= 1` enforced by runtime guard and unit tests). Uninvested cash earns 0% return (explicitly conservative when comparing Sharpe against `rf = 6.5%`).
- Equity compounds multiplicatively: `equity[t] = equity[t-1] * (1 - cost_frac[t]) * (1 + gross_ret[t])`.

### 3.2 Transaction Cost Model (Placeholder Defaults)
Per-side Indian equity delivery charges configured in `config.yaml`:

| Component | Buy Side | Sell Side | Notes |
| :--- | ---: | ---: | :--- |
| Brokerage | 0.0000% | 0.0000% | Discount broker delivery placeholder |
| STT | 0.1000% | 0.1000% | Delivery STT placeholder |
| Exchange txn + SEBI | 0.00317% | 0.00317% | NSE cash + SEBI turnover fee placeholder |
| GST (18% on brok+exch+SEBI) | 0.00057% | 0.00057% | Statutory tax placeholder |
| Stamp duty | 0.0150% | 0.0000% | Buy side only placeholder |
| Slippage | 0.0500% | 0.0500% | Conservative large-cap impact placeholder |
| **Total (1× default)** | **0.1687%** | **0.1537%** | **~0.3225% round-trip** |

> *Verify current rates against your broker's charge sheet, NSE/SEBI circulars, and the Finance Act before live trading.*

### 3.3 Strategies Tested
- **Buy & Hold (`^NSEI`)**: Enters on day 2 (`shift(1)`), pays 1× buy cost (`INR 1,687`), holds continuously.
- **MA Crossover (50/200 and 20/50)**: Long when `fast SMA > slow SMA`, else cash.
- **RSI Mean Reversion (Filtered & Unfiltered)**: Enter when `RSI(14) < 30` (and `Close > SMA(200)` for filtered), exit when `RSI(14) > 55` or after 20 trading days (time stop).
- **Momentum Top-2 (6M–1M)**: Rebalances at the last trading day of each calendar month (shifted to execute next trading day), holding top 2 of the 5 stocks equal-weighted by return from `t-126` to `t-21`.

### 3.4 Verification Suite (`pytest`)
All 10 automated unit tests pass (`tests/test_no_lookahead.py`, `tests/test_metrics.py`, `tests/test_costs.py`), proving: (1) a +50% jump triggering a buy signal earns **0%** on the signal day, (2) future price shocks cannot alter past indicators/signals, (3) cross-sectional momentum changes weights strictly at month-ends (no daily rebalance leak), (4) metrics match hand-calculated values to `1e-12`, and (5) costs decrease final equity monotonically.

*Real-world audit note:* An initial run caught a `PeriodIndex.shift(-1)` bug in momentum rebalancing that caused daily turnover (486 trades, `16.80×` annual turnover, `INR 16.0L` fees). Wrapping the index in `pd.Series` fixed it to true monthly rebalancing (101 rebalance periods, `3.98×` turnover) and a regression test now guards against recurrence.

---

## 4. Core Backtest Results (1× Transaction Costs)

### 4.1 Full Period (2012-01-03 to 2026-12-18)

| Strategy | CAGR | Vol | Sharpe | Sortino | Max DD | Calmar | Win% | PF | Avg Trade | Trades | Exposure | Ann Turn | Cost (INR) |
|:---|:---|:---|---:|---:|:---|---:|:---|---:|:---|---:|:---|:---|---:|
| Buy & Hold (Nifty 50) | 12.25% | 16.04% | 0.40 | 0.55 | -38.44% | 0.32 | 100.0% | inf | 439.00% | 1 | 100.0% | 0.03x | 1,687 |
| MA Crossover (50/200) | 3.85% | 11.82% | -0.17 | -0.23 | -42.42% | 0.09 | 40.0% | 2.83 | 7.95% | 10 | 68.6% | 0.72x | 46,414 |
| MA Crossover (20/50) | 8.01% | 10.85% | 0.17 | 0.24 | -21.49% | 0.37 | 48.5% | 2.89 | 4.18% | 33 | 66.0% | 2.30x | 202,401 |
| RSI Mean Rev (Filtered) | 0.74% | 2.23% | -2.57 | -3.94 | -4.63% | 0.16 | 66.7% | 6.86 | 1.82% | 6 | 2.3% | 0.41x | 20,592 |
| RSI Mean Rev (Unfiltered) | -1.42% | 8.08% | -0.94 | -1.15 | -39.22% | -0.04 | 55.0% | 0.67 | -0.78% | 20 | 9.3% | 1.37x | 63,592 |
| Momentum Top-2 (6M-1M) | 14.60% | 21.80% | 0.44 | 0.63 | -45.52% | 0.32 | 58.4% | 2.34 | 2.33% | 101 | 96.1% | 3.98x | 697,597 |

*Note: Buy & Hold shows 1 open mark-to-market trade (`PF = inf`) entered 2012-01-03; therefore the sliced 2020+ test table shows 0 new entries.*

![Equity Curves vs Benchmark](figures/01_equity_curves.png)

![Underwater Drawdowns](figures/02_drawdowns.png)

### 4.2 Train (2012–2019) vs Out-of-Sample Test (2020–2026)

**Train Period (2012-01-03 to 2019-12-31):**

| Strategy | CAGR | Vol | Sharpe | Sortino | Max DD | Calmar | Win% | PF | Avg Trade | Trades | Exposure | Ann Turn | Cost (INR) |
|:---|:---|:---|---:|---:|:---|---:|:---|---:|:---|---:|:---|:---|---:|
| Buy & Hold (Nifty 50) | 12.85% | 14.43% | 0.46 | 0.66 | -22.52% | 0.57 | 100.0% | inf | 439.00% | 1 | 99.9% | 0.06x | 1,687 |
| MA Crossover (50/200) | 4.99% | 10.67% | -0.10 | -0.14 | -15.21% | 0.33 | 33.3% | 1.27 | 1.65% | 6 | 67.0% | 0.71x | 22,118 |
| MA Crossover (20/50) | 5.20% | 10.38% | -0.09 | -0.12 | -21.49% | 0.24 | 52.6% | 2.09 | 2.39% | 19 | 66.8% | 2.39x | 69,953 |
| RSI Mean Rev (Filtered) | 0.63% | 2.27% | -2.57 | -3.72 | -4.31% | 0.15 | 66.7% | 4.13 | 1.67% | 3 | 2.0% | 0.39x | 10,067 |
| RSI Mean Rev (Unfiltered) | 0.68% | 6.19% | -0.91 | -1.24 | -13.31% | 0.05 | 54.5% | 1.59 | 0.52% | 11 | 9.4% | 1.42x | 38,534 |
| Momentum Top-2 (6M-1M) | 13.81% | 19.51% | 0.43 | 0.61 | -26.39% | 0.52 | 58.8% | 2.53 | 2.21% | 51 | 92.6% | 3.55x | 144,786 |

**Out-of-Sample Test Period (2020-01-01 to 2026-12-18):**

| Strategy | CAGR | Vol | Sharpe | Sortino | Max DD | Calmar | Win% | PF | Avg Trade | Trades | Exposure | Ann Turn | Cost (INR) |
|:---|:---|:---|---:|---:|:---|---:|:---|---:|:---|---:|:---|:---|---:|
| Buy & Hold (Nifty 50) | 11.57% | 17.70% | 0.34 | 0.46 | -38.44% | 0.30 | 0.0% | 0.00 | 0.00% | 0 | 100.0% | 0.00x | 0 |
| MA Crossover (50/200) | 2.57% | 13.00% | -0.24 | -0.31 | -36.69% | 0.07 | 50.0% | 12.56 | 17.40% | 4 | 70.3% | 0.73x | 16,662 |
| MA Crossover (20/50) | 11.29% | 11.36% | 0.43 | 0.61 | -20.70% | 0.55 | 42.9% | 3.96 | 6.60% | 14 | 65.1% | 2.19x | 89,483 |
| RSI Mean Rev (Filtered) | 0.85% | 2.18% | -2.58 | -4.28 | -4.63% | 0.18 | 66.7% | 23.29 | 1.97% | 3 | 2.7% | 0.44x | 10,023 |
| RSI Mean Rev (Unfiltered) | -3.74% | 9.80% | -1.00 | -1.18 | -32.67% | -0.11 | 55.6% | 0.43 | -2.36% | 9 | 9.1% | 1.32x | 23,772 |
| Momentum Top-2 (6M-1M) | 15.50% | 24.13% | 0.45 | 0.65 | -45.30% | 0.34 | 58.0% | 2.20 | 2.45% | 50 | 100.0% | 4.46x | 203,121 |

![Example Period Signals — Jun 2019 to Dec 2022](figures/03_trade_signals_example.png)

---

## 5. Robustness & Validation

### 5.1 Train-Only Selection & Parameter Sensitivity Heatmaps
Optimizing strictly on the 2012–2019 train set selected:
- **MA Crossover `(80/250)`**: Train Sharpe **`+0.14`**, Train CAGR **`7.73%`** → Out-of-sample (2020–2026) Sharpe **`-0.15`**, CAGR **`3.26%`**, Max DD **`-38.44%`**.
- **RSI Filtered `(20/45)`**: Train Sharpe **`0.00`** (0 trades) → Out-of-sample made **0 trades** (0.0% exposure).

The MA sensitivity heatmap is predominantly negative-Sharpe red/orange across the entire grid in 2012–2019; only a narrow lower-right edge (`fast=60–100, slow=200–250`) barely turns positive (`+0.06` to `+0.14`), far below Buy & Hold's `+0.46`. That is **not** a robust edge plateau.

![MA Parameter Sensitivity Heatmap](figures/05_ma_sensitivity_heatmap.png)

### 5.2 Rolling Walk-Forward Optimization (3Y Train → 1Y Test, 12 Folds)
Re-optimizing `(fast, slow)` every year on the prior 3 years (2015–2026 OOS) produced **severe overfitting decay**:
- **Mean In-Sample Sharpe:** `+0.58`
- **Mean Out-of-Sample Sharpe:** `-0.21` (decay of **`-0.79` Sharpe units per fold!**)
- **Stitched OOS Curve (2015–2026):** **3.40% CAGR**, **-0.20 Sharpe**, **-41.50% Max DD** — vs **Buy & Hold 10.17% CAGR, 0.28 Sharpe, -38.44% Max DD** over the exact same dates.

Only 3 of 12 folds improved out-of-sample over in-sample (2017, 2021, 2023—strong unidirectional bull years). The worst collapse occurred in **2020** (train `2017–2019` picked `60/250`, OOS Sharpe `-1.27`, CAGR `-23.26%`, MDD `-41.50%`) and **2026** (train `2023–2025` picked `10/125`, OOS Sharpe `-2.47`, CAGR `-9.52%`).

![Walk-Forward Stitched Out-of-Sample Curve](figures/08_walk_forward.png)

### 5.3 Cost Sensitivity (0×, 1×, 2×, 3× Default Model)

| Strategy | 0× CAGR (Sharpe) | 1× CAGR (Sharpe) | 2× CAGR (Sharpe) | 3× CAGR (Sharpe) | 3× Cost Paid (INR) |
|:---|---:|---:|---:|---:|---:|
| Buy & Hold (Nifty 50) | 12.26% (0.40) | 12.25% (0.40) | 12.24% (0.40) | 12.22% (0.39) | 5,062 |
| MA Crossover (50/200) | 4.09% (-0.15) | 3.85% (-0.17) | 3.61% (-0.19) | 3.36% (-0.21) | 134,397 |
| MA Crossover (20/50) | 8.82% (0.23) | 8.01% (0.17) | 7.21% (0.10) | 6.42% (0.03) | 532,508 |
| RSI Mean Rev (Filtered) | 0.87% (-2.52) | 0.74% (-2.57) | 0.60% (-2.62) | 0.47% (-2.66) | 60,671 |
| RSI Mean Rev (Unfiltered) | -0.98% (-0.88) | -1.42% (-0.94) | -1.85% (-0.99) | -2.29% (-1.04) | 179,858 |
| Momentum Top-2 (6M-1M) | 16.08% (0.50) | 14.60% (0.44) | 13.13% (0.38) | 11.68% (0.32) | 1,639,537 |

Higher-turnover strategies erode sharply: **Momentum Top-2 loses 4.40 percentage points of CAGR** moving from 0× to 3× costs (`16.08% → 11.68%`), dropping *below* Buy & Hold once real-world impact costs widen.

![Cost Sensitivity Decay](figures/07_cost_sensitivity.png)

### 5.4 Objective Market Regimes & Calendar-Year Returns
Using lagged (`t-1`) Nifty 50 features (Bull: 2,013 days; Sideways: 1,069 days; Bear: 372 days; Warmup: 220 days):
- **Bull:** Momentum led (`+12.53%` ann.); Buy & Hold `+6.27%`, MA 50/200 `+5.87%`, MA 20/50 `+5.72%`.
- **Sideways:** Buy & Hold `+9.60%` ann.; MA 50/200 lagged at `+3.65%`, Momentum turned negative (`-0.95%`), and RSI Unfiltered lost `-4.40%`.
- **Bear (note on lagging labels!):** Because `dd <= -10% AND SMA200 slope < 0` activates *after* a sharp decline has already occurred, the Bear bucket captures major **V-shaped post-crash recoveries** (e.g., Apr–Aug 2020), explaining why Buy & Hold (`+52.99%` ann.) and Momentum (`+83.32%` ann.) surged while MA 50/200 stayed in cash (`-3.94%` ann.).

![Annual Returns](figures/04_annual_returns.png)

![Regime Performance](figures/11_regime_performance.png)

![Rolling 1-Year Sharpe](figures/09_rolling_sharpe.png)

### 5.5 Exposure-Matched Monte Carlo Random-Signal Baseline (1,000 Runs)
- **MA Crossover (50/200)** at **68.6% exposure**: Actual Sharpe **`-0.17`** vs random median **`+0.11`** (5th–95th pct: `-0.16` to `+0.37`). Ranks at the **4.0th percentile (`p = 0.960`)** — statistically worse than random entry/exit timing at the same market exposure!
- **RSI Mean Rev (Filtered)** at **2.3% exposure**: Actual Sharpe **`-2.57`** vs random median **`-2.99`**. Ranks at the **63.8th percentile (`p = 0.362`)** — *cannot reject the null hypothesis of pure luck*.

![Monte Carlo Random-Signal Baseline](figures/10_monte_carlo_baseline.png)

---

## 6. Dedicated Failure Analysis

### 6.1 Worst Drawdown Periods & Market Context
| Strategy | Max DD | Peak Start | Trough | Recovery | Duration (days) | What Happened |
|:---|---:|:---|:---|:---|---:|:---|
| Buy & Hold (`^NSEI`) | -38.44% | 2020-01-14 | 2020-03-23 | 2020-11-09 | 300 | COVID-19 liquidity shock & rapid V-shaped recovery |
| MA Crossover (50/200) | -42.42% | 2018-08-28 | 2020-09-24 | 2023-12-04 | 1,924 | Rode the entire COVID crash down (`-30.86%` trade), sold at `8,263`, missed recovery to `11,372` |
| MA Crossover (20/50) | -21.49% | 2014-11-28 | 2016-04-07 | 2017-05-10 | 894 | Prolonged 2015–16 earnings slowdown & sideways whipsaws (`-16.75%` in 2015) |
| RSI Mean Rev (Filtered) | -4.63% | 2024-11-06 | 2024-11-21 | 2026-02-03 | 454 | Modest dip inside 2024–25 correction; tiny exposure kept loss shallow |
| RSI Mean Rev (Unfiltered) | -39.22% | 2015-08-28 | 2020-03-23 | **Unrecovered** | **4,130+** | Repeatedly bought falling knives during 2015–16 and Mar 2020 (`-26.31%` in 2020) |
| Momentum Top-2 (6M-1M) | -45.52% | 2019-12-20 | 2020-03-23 | 2020-07-16 | 209 | Concentrated 2-stock beta exposure hit harder than Nifty 50 during COVID crash |

### 6.2 Where Strategies Lost to Buy & Hold — and Why
- **MA 50/200** underperformed Buy & Hold in **11 of 15 calendar years** (notably **2020: -16.77% vs +14.90%** and **2026 YTD: -10.76% vs -1.53%**). Its signal lag makes it structurally ill-suited for fast V-shaped crashes common in Indian equities.
- **MA 20/50** suffered **8 whipsaw losses ≤25 trading days** out of 33 closed trades (**24.2% whipsaw rate**, avg loss **`-5.20%`**), hurting sharply in 2015 (**-16.75%** vs `-4.06%`) and 2022 (**-12.12%** vs `+4.33%`). *(MA 50/200 recorded 0 short ≤25-day whipsaws only because its holding period averages 251 days — it bled slowly instead.)*
- **RSI Filtered** failed via **opportunity cost**: it sat in cash 97.7% of the time during India's structural 2012–2026 bull run.
- **RSI Unfiltered** failed via **left-tail risk**: buying oversold readings below the 200-day SMA repeatedly entered cascading sell-offs.
- **Momentum Top-2** lagged sharply in **sideways rotation regimes** (2015: `-5.63%`, 2016: `-5.26%`, 2023: `+7.26%` vs Nifty `+20.03%`).

### 6.3 What Would Break in Live Trading
1. **Gap opens & circuit limits:** Overnight macro shocks (e.g., election surprises, RBI/Fed announcements, March 2020 lower circuits) prevent execution near prior close prices.
2. **Illiquid slippage:** Our 0.05%/side placeholder fails during panics or on mid/small-cap stocks where bid-ask spreads spike 5×–10×.
3. **Corporate actions & taxes:** Short-term capital gains tax (STCG) on active equity turnover compounds drag far beyond statutory transaction fees — a passive index fund defers capital gains indefinitely.
4. **Data discrepancies:** Free Yahoo Finance quotes vs exchange feeds can diverge on ticks, holidays, and splits.
5. **Behavioral abandonment:** Holding MA 50/200 through a **1,924-day (5.3-year) underwater drawdown** while watching friends compound passively in Nifty 50 is psychologically brutal; most real investors quit near the bottom.

### 6.4 Final Honest Verdict per Strategy
- **MA Crossover (50/200) — WOULD NOT DEPLOY.** Returned 3.85% CAGR (-0.17 Sharpe), deeper drawdown (-42.42%) than Buy & Hold, 5.3-year recovery, and ranked in the 4th percentile of random timing (`p = 0.960`).
- **MA Crossover (20/50) — WOULD NOT DEPLOY STANDALONE.** Though 2020–2026 OOS Sharpe reached 0.43 vs 0.34 for Buy & Hold with lower drawdown (-20.70%), full-sample CAGR lagged by 4.24%/yr, 24.2% of trades whipsawed, and walk-forward re-optimization decayed sharply (-0.21 avg OOS Sharpe).
- **RSI Mean Reversion (Filtered) — WOULD NOT DEPLOY STANDALONE.** Positive trade expectancy (+1.82% avg trade, 66.7% win rate), *but* only 6 trades in 15 years (`p = 0.362` vs random) and 97.7% idle cash. Could only be considered as an occasional tactical overlay alongside a liquid T-bill/cash sleeve — never a primary equity strategy.
- **RSI Mean Reversion (Unfiltered) — DEFINITELY WOULD NOT DEPLOY.** Negative CAGR (-1.42%), unrecovered -39.22% drawdown over 11+ years, and -0.78% average trade loss.
- **Momentum Top-2 (6M–1M) — WOULD NOT DEPLOY AS TESTED.** Attractive 14.60% headline CAGR is **not trustworthy** due to severe survivorship bias in the 5-stock universe, -45.52% drawdown, and high cost sensitivity (falls below Nifty 50 at 3× costs). It *is* worth re-testing on a true point-in-time Nifty 100/200 universe with a trend filter and lower turnover.

---

## 7. Conclusion & Next Steps

The central lesson of honest backtesting on NSE equities is sobering and valuable: **simple textbook rules on Nifty 50 generally fail to beat disciplined Buy & Hold net of realistic costs and out-of-sample checks.** Most published "winning" backtests owe their appeal to look-ahead bias, survivorship bias, zero costs, or in-sample parameter fitting.

**Recommended next steps for real research:**
1. Rebuild the momentum universe using **point-in-time historical Nifty 100/200 constituents** (eliminating survivorship bias).
2. Add **idle cash yield** (e.g., actual historical India 91-day T-bill/liquid ETF returns) and **post-tax STCG/LTCG modeling** to make timing comparisons economically complete.
3. Cross-check Python trade logs (`report/tables/trades_*.csv`) against TradingView using `pine/ma_crossover.pine` and `pine/rsi_mean_reversion.pine`.
