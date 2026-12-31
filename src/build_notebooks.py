"""Build the three educational Jupyter notebooks programmatically using nbformat."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def _md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def _code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def build_notebooks(project_root: Path) -> list[Path]:
    nb_dir = project_root / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    # ------------------------------------------------------------------
    # Notebook 1: Data Cleaning & Validation
    # ------------------------------------------------------------------
    nb1 = nbf.v4.new_notebook()
    nb1.cells = [
        _md("""
# 01 — Data Cleaning & Validation (NSE Daily OHLCV)
*Educational research project, not investment advice.*

This notebook loads cached auto-adjusted NSE data downloaded via `yfinance` (`^NSEI` and 5 liquid Nifty large caps), inspects missing values, duplicates, zero-volume sessions, extreme return outliers (>20%), and documents free-data limitations including **survivorship bias**.
"""),
        _code("""
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import yaml

ROOT = Path("..").resolve()
with open(ROOT / "config.yaml") as f:
    cfg = yaml.safe_load(f)

summary = pd.read_csv(ROOT / "data/processed/data_validation_summary.csv")
summary
"""),
        _code("""
with open(ROOT / "data/processed/data_validation_report.json") as f:
    report = json.load(f)

for r in report:
    if r["outlier_count"] > 0:
        print(f"{r['ticker']} — {r['outlier_count']} day(s) with |ret| > {r['outlier_threshold']*100:.0f}%:")
        for o in r["outlier_dates"]:
            print("  ", o)
    else:
        print(f"{r['ticker']} — no extreme |ret| > {r['outlier_threshold']*100:.0f}% outliers.")
"""),
        _code("""
bench = pd.read_csv(ROOT / "data/processed/IDX_NSEI.csv", parse_dates=["Date"], index_col="Date")
close_mat = pd.read_csv(ROOT / "data/processed/stocks_close_matrix.csv", parse_dates=["Date"], index_col="Date")

fig, ax = plt.subplots(figsize=(11, 4.5))
(bench["Close"] / bench["Close"].iloc[0] * 100).plot(ax=ax, label="^NSEI (Indexed=100)", color="#1f2937", lw=2)
for col in close_mat.columns:
    s = close_mat[col].dropna()
    (s / s.iloc[0] * 100).plot(ax=ax, alpha=0.65, lw=1.2, label=col)
ax.set_title("Normalized Auto-Adjusted Price Series (Indexed to 100)")
ax.set_ylabel("Index Level (Base = 100)")
ax.legend(ncol=3, fontsize=8)
plt.tight_layout()
plt.show()
"""),
        _md("""
### Key Data Limitations
- **Survivorship bias**: The 5 individual stocks (`RELIANCE.NS`, `HDFCBANK.NS`, `TCS.NS`, `INFY.NS`, `ICICIBANK.NS`) are *today's* dominant Nifty leaders. Selecting them in hindsight inflates cross-sectional momentum returns compared with a true point-in-time Nifty 50 constituent universe.
- **Zero-volume days on `^NSEI`**: Yahoo Finance commonly reports `0` volume for indices; this does not mean NSE did not trade, so zero-volume flags on the index must be interpreted separately from single stocks.
- **Free data vendor errors**: Yahoo Finance occasionally drops candles or revises adjustment factors retroactively. Always cross-check outlier dates against official NSE bhavcopy archives for production research.
"""),
    ]
    p1 = nb_dir / "01_data_cleaning.ipynb"
    nbf.write(nb1, p1)
    paths.append(p1)

    # ------------------------------------------------------------------
    # Notebook 2: Strategy Backtest
    # ------------------------------------------------------------------
    nb2 = nbf.v4.new_notebook()
    nb2.cells = [
        _md("""
# 02 — Honest Strategy Backtesting (No Look-Ahead, With Indian Costs)
*Educational research project, not investment advice.*

Re-runs all strategies directly from `src/` modules with strict `shift(1)` execution and conservative default per-side transaction costs, comparing **Full**, **Train (2012–2019)**, and **Test (2020–latest)** metrics.
"""),
        _code("""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import yaml

ROOT = Path("..").resolve()
sys.path.insert(0, str(ROOT))

from src.backtest import compute_cost_rates, run_single_asset_backtest, run_portfolio_backtest, slice_backtest_result
from src.metrics import compute_metrics, format_metrics_table_markdown
from src.strategies import build_default_strategies

with open(ROOT / "config.yaml") as f:
    cfg = yaml.safe_load(f)

bench = pd.read_csv(ROOT / "data/processed/IDX_NSEI.csv", parse_dates=["Date"], index_col="Date")
close_mat = pd.read_csv(ROOT / "data/processed/stocks_close_matrix.csv", parse_dates=["Date"], index_col="Date")
rates = compute_cost_rates(cfg["costs"], multiplier=1.0)
print(f"1x placeholder cost rates -> Buy: {rates.effective_buy_rate*100:.4f}%, Sell: {rates.effective_sell_rate*100:.4f}%, Round-trip: {rates.round_trip_rate*100:.4f}%")
"""),
        _code("""
strats = build_default_strategies(cfg)
rf = cfg["risk_free_rate"]
tdpy = cfg["trading_days_per_year"]
init_cap = cfg["project"]["initial_capital"]

results = {}
for k in ["benchmark", "ma_50_200", "ma_20_50", "rsi_filtered", "rsi_unfiltered"]:
    s = strats[k]
    results[k] = run_single_asset_backtest(bench, s.generate_signals(bench), rates, init_cap, name=s.name, shift_days=1)

mom = strats["momentum"]
results["momentum"] = run_portfolio_backtest(close_mat, mom.generate_weights(close_mat), rates, init_cap, name=mom.name, shift_days=1)

full_df = pd.DataFrame([compute_metrics(r, rf, tdpy) for r in results.values()])
print("=== FULL PERIOD (1x Costs) ===")
full_df[["strategy", "cagr", "ann_volatility", "sharpe", "sortino", "max_drawdown", "calmar", "num_trades", "exposure", "total_cost_inr"]]
"""),
        _code("""
test_df = pd.DataFrame([
    compute_metrics(slice_backtest_result(r, cfg["split"]["test_start"], cfg["split"]["test_end"]), rf, tdpy)
    for r in results.values()
])
print("=== OUT-OF-SAMPLE TEST PERIOD (2020+, 1x Costs) ===")
test_df[["strategy", "cagr", "ann_volatility", "sharpe", "max_drawdown", "win_rate", "num_trades", "exposure"]]
"""),
        _code("""
fig, ax = plt.subplots(figsize=(11, 5))
for r in results.values():
    ax.plot(r.equity.index, r.equity.values / 1e5, label=r.name, lw=1.6)
ax.axvline(pd.Timestamp(cfg["split"]["train_end"]), color="gray", linestyle=":", label="Train/Test split")
ax.set_title("Strategy Equity Curves (INR Lakhs, Net of 1x Costs)")
ax.set_ylabel("INR Lakhs")
ax.legend(ncol=2, fontsize=8)
plt.tight_layout()
plt.show()
"""),
        _code("""
# Sample trades from MA 50/200 (compare these dates vs TradingView pine/ma_crossover.pine)
results["ma_50_200"].trades.head(10)
"""),
    ]
    p2 = nb_dir / "02_strategy_backtest.ipynb"
    nbf.write(nb2, p2)
    paths.append(p2)

    # ------------------------------------------------------------------
    # Notebook 3: Robustness & Failure Analysis
    # ------------------------------------------------------------------
    nb3 = nbf.v4.new_notebook()
    nb3.cells = [
        _md("""
# 03 — Robustness, Overfitting Checks & Failure Analysis
*Educational research project, not investment advice.*

Inspects all precomputed stress-test artifacts from `run_all.py`:
1. Train-only parameter sensitivity heatmaps (plateaus vs fragile spikes)
2. Walk-forward optimization (IS vs OOS Sharpe decay)
3. Cost sensitivity (0x / 1x / 2x / 3x)
4. Objective market regime analysis (Bull / Sideways / Bear)
5. Whipsaws & worst drawdown periods
6. Exposure-matched Monte Carlo random-signal baseline (1,000 runs)
"""),
        _code("""
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

ROOT = Path("..").resolve()
T = ROOT / "report/tables"
F = ROOT / "report/figures"

print("=== WALK-FORWARD FOLDS (3Y Train -> 1Y Test) ===")
wf = pd.read_csv(T / "walk_forward_folds.csv")
wf
"""),
        _code("""
print("=== COST SENSITIVITY (0x, 1x, 2x, 3x) ===")
cs = pd.read_csv(T / "cost_sensitivity.csv")
cs.pivot(index="strategy", columns="cost_multiplier", values="cagr").mul(100).round(2)
"""),
        _code("""
print("=== REGIME PERFORMANCE (Annualized Return %) ===")
reg = pd.read_csv(T / "regime_performance.csv")
reg.pivot(index="regime", columns="strategy", values="ann_return").mul(100).round(2)
"""),
        _code("""
print("=== WHIPSAW ANALYSIS (MA Crossovers) ===")
display(pd.read_csv(T / "whipsaw_analysis.csv"))
print("=== WORST DRAWDOWNS ===")
display(pd.read_csv(T / "worst_drawdowns.csv"))
print("=== MONTE CARLO RANDOM-SIGNAL BASELINE ===")
display(pd.read_csv(T / "monte_carlo_summary.csv"))
"""),
        _code("""
for img_name in [
    "05_ma_sensitivity_heatmap.png",
    "07_cost_sensitivity.png",
    "08_walk_forward.png",
    "10_monte_carlo_baseline.png",
    "11_regime_performance.png",
]:
    p = F / img_name
    if p.exists():
        print(img_name)
        display(Image(filename=str(p), width=850))
"""),
    ]
    p3 = nb_dir / "03_robustness_and_failure_analysis.ipynb"
    nbf.write(nb3, p3)
    paths.append(p3)

    return paths


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    created = build_notebooks(root)
    for p in created:
        print(f"Created notebook: {p}")
