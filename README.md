# AlphaAudit — NSE Strategy Validation & Backtesting Lab
*Algorithmic Strategy Design and Honest Backtesting on the Indian Equity Market*  
**By Nikhil Mittal** · MBA (FinTech & AI) · [LinkedIn](https://www.linkedin.com/in/nikhil-mittal-049520290)

> **Disclaimer:** *Educational research project, not investment advice.* Default transaction cost rates and the risk-free rate proxy in `config.yaml` are conservative educational placeholders — verify current rates from your broker's charge sheet, NSE/SEBI circulars, and RBI/CCIL T-bill yields before relying on them.

**Problem, Method & Honest Result:** Simple textbook trading strategies often look impressive in naive backtests because of look-ahead bias, omitted Indian delivery costs, and overfitting; this reproducible Python/pytest/TradingView framework rigorously evaluates moving-average crossovers, RSI mean reversion, and monthly cross-sectional momentum on NSE data (`^NSEI` + 5 Nifty large caps, **2012-01-03 to 2026-12-18**) with strict `shift(1)` execution, conservative Indian delivery costs (~0.3225% round-trip placeholder), walk-forward validation, and a 1,000-run Monte Carlo baseline — finding that **none of the single-index rules reliably beat Nifty 50 Buy & Hold (12.25% CAGR, 0.40 Sharpe) net of costs and out-of-sample checks**, with MA 50/200 lagging severely (3.85% CAGR, -42.42% max DD, 4th percentile vs random timing) and walk-forward Sharpe collapsing from +0.58 in-sample to -0.21 out-of-sample.

---

## Quick Start (One Command)

```powershell
# Windows (inside algo-backtest-project/)
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe run_all.py
```

To force fresh Yahoo Finance downloads (bypassing `data/raw/` cache):
```powershell
.\.venv\Scripts\python.exe run_all.py --refresh-data
```

On macOS/Linux (or with `make`):
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v && python run_all.py
```

---

## Headline Results (Full Period: 2012-01-03 to 2026-12-18, 1× Costs ≈ 0.3225% Round-Trip)

| Strategy | CAGR | Vol | Sharpe | Sortino | Max DD | Calmar | Win% | PF | Avg Trade | Trades | Exposure | Ann Turn | Cost (INR) |
|:---|:---|:---|---:|---:|:---|---:|:---|---:|:---|---:|:---|:---|---:|
| Buy & Hold (Nifty 50) | 12.25% | 16.04% | 0.40 | 0.55 | -38.44% | 0.32 | 100.0% | inf | 439.00% | 1 | 100.0% | 0.03x | 1,687 |
| MA Crossover (50/200) | 3.85% | 11.82% | -0.17 | -0.23 | -42.42% | 0.09 | 40.0% | 2.83 | 7.95% | 10 | 68.6% | 0.72x | 46,414 |
| MA Crossover (20/50) | 8.01% | 10.85% | 0.17 | 0.24 | -21.49% | 0.37 | 48.5% | 2.89 | 4.18% | 33 | 66.0% | 2.30x | 202,401 |
| RSI Mean Rev (Filtered) | 0.74% | 2.23% | -2.57 | -3.94 | -4.63% | 0.16 | 66.7% | 6.86 | 1.82% | 6 | 2.3% | 0.41x | 20,592 |
| RSI Mean Rev (Unfiltered) | -1.42% | 8.08% | -0.94 | -1.15 | -39.22% | -0.04 | 55.0% | 0.67 | -0.78% | 20 | 9.3% | 1.37x | 63,592 |
| Momentum Top-2 (6M-1M) | 14.60% | 21.80% | 0.44 | 0.63 | -45.52% | 0.32 | 58.4% | 2.34 | 2.33% | 101 | 96.1% | 3.98x | 697,597 |

*Full Train/Test/Walk-Forward/Cost/Regime/Monte Carlo tables live in `report/tables/` and narrative analysis in [`report/final_report.md`](report/final_report.md) (and [`report/final_report.pdf`](report/final_report.pdf)).*

---

## Key Charts

![Equity Curves vs Benchmark](report/figures/01_equity_curves.png)
![Walk-Forward Overfitting Check](report/figures/08_walk_forward.png)
![Cost Sensitivity Decay](report/figures/07_cost_sensitivity.png)
![Monte Carlo Baseline](report/figures/10_monte_carlo_baseline.png)

---

## Project Structure

```text
algo-backtest-project/
├── README.md
├── requirements.txt
├── config.yaml                  # Tickers, dates, costs, rf proxy, windows, grids
├── run_all.py                   # One-command reproducible pipeline
├── Makefile
├── pytest.ini
├── data/
│   ├── raw/                     # Cached auto-adjusted yfinance CSVs
│   └── processed/               # Cleaned OHLCV, close matrix & validation JSON/CSV
├── src/
│   ├── data_loader.py           # Download, cache, validate (missing/dupes/outliers/0-vol)
│   ├── indicators.py            # SMA, EMA, Wilder RSI, Bollinger, ROC, 6M-1M momentum
│   ├── strategies.py            # Long-only rule-based strategy classes (0/1 or weights)
│   ├── backtest.py              # Vectorized engine (shift >= 1, asymmetric Indian costs)
│   ├── metrics.py               # CAGR, Sharpe, Sortino, MDD+dates, Calmar, PF, turnover
│   ├── validation.py            # Sensitivity grids, walk-forward, 1,000-run Monte Carlo
│   ├── analysis.py              # Regimes, annual returns, cost decay, whipsaws, roll Sharpe
│   ├── plots.py                 # All publication-quality PNG charts
│   ├── build_notebooks.py       # Generates the 3 Jupyter notebooks
│   └── export_pdf.py            # Exports report/final_report.md -> final_report.pdf
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_strategy_backtest.ipynb
│   └── 03_robustness_and_failure_analysis.ipynb
├── pine/
│   ├── ma_crossover.pine        # TradingView Pine v5 (process_orders_on_close=false)
│   └── rsi_mean_reversion.pine  # TradingView Pine v5 (process_orders_on_close=false)
├── tests/
│   ├── test_no_lookahead.py
│   ├── test_metrics.py
│   └── test_costs.py
└── report/
    ├── figures/                 # 12 PNG charts
    ├── tables/                  # CSV, Markdown, trade logs, summary_results.json
    ├── final_report.md
    └── final_report.pdf
```

---

## Limitations (Read Carefully!)

- **Survivorship bias:** The 5 individual NSE stocks (`RELIANCE.NS`, `HDFCBANK.NS`, `TCS.NS`, `INFY.NS`, `ICICIBANK.NS`) are today's large-cap winners; Momentum Top-2 results are *not* directly deployable without a point-in-time Nifty 100/200 constituent universe.
- **Cost & tax assumptions:** Delivery cost rates (~0.169% buy / ~0.154% sell incl. 0.05% slippage) are placeholders and omit STCG/LTCG taxes, which heavily penalize high-turnover equity strategies relative to Buy & Hold.
- **Idle cash = 0%:** Uninvested periods do not earn liquid-fund/T-bill interest, penalizing low-exposure strategies like RSI Filtered (2.3% exposure) in Sharpe vs `rf = 6.5%`.
- **Data quality:** Free `yfinance` data shows 283 zero-volume days on `^NSEI` (index vendor artifact) and `^NSEI` is price-only (excludes ~1.2%–1.5%/yr dividends vs Nifty 50 TRI).
- **Sample period & overfitting risk:** Nearly 15 years (2012–2026) still covers only one major pandemic crash and one structural Indian equity bull cycle; parameter tuning across 49+ MA combos creates substantial overfitting risk, as confirmed by walk-forward decay (+0.58 IS → -0.21 OOS Sharpe).

---

## Resume-Ready Bullets

- Engineered a reproducible, zero-look-ahead NSE algorithmic backtesting framework in Python (`pandas`, `numpy`, `scipy`, `pytest`, `yfinance`) modeling asymmetric Indian equity delivery costs (STT, stamp duty, exchange fees, GST, slippage) with full unit-test verification.
- Evaluated 5 rule-based strategies across **14.96 years (3,674 trading days)** of Nifty 50 and large-cap data using train/test splits, **12-fold rolling walk-forward validation**, cost-sensitivity stress tests (0×–3×), objective regime attribution, and **1,000-run exposure-matched Monte Carlo baselines**.
- Demonstrated rigorous quantitative skepticism by exposing textbook strategy failures (MA 50/200: 3.85% CAGR, -42.42% max DD, 4th percentile vs random; walk-forward Sharpe decay +0.58 → -0.21) and documenting survivorship bias in cross-sectional momentum.
- Built matching TradingView **Pine Script v5** strategies (`process_orders_on_close=false`) for trade-list cross-validation and published a complete research report with 12 diagnostic charts and 3 executed Jupyter notebooks.
