"""Clean, publication-quality charts saved to report/figures/ as PNGs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.backtest import BacktestResult
from src.indicators import rsi, sma
from src.metrics import drawdown_series

# Consistent visual palette
PALETTE = {
    "Buy & Hold (Nifty 50)": "#1f2937",
    "MA Crossover (50/200)": "#2563eb",
    "MA Crossover (20/50)": "#0ea5e9",
    "RSI Mean Rev (Filtered)": "#16a34a",
    "RSI Mean Rev (Unfiltered)": "#ea580c",
    "Momentum Top-2 (6M-1M)": "#9333ea",
}


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 150,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.fontsize": 8.8,
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
        }
    )


def _color_for(name: str, fallback_idx: int = 0) -> str:
    if name in PALETTE:
        return PALETTE[name]
    defaults = ["#dc2626", "#0d9488", "#d97706", "#4f46e5", "#be123c"]
    return defaults[fallback_idx % len(defaults)]


def plot_equity_curves(
    results: dict[str, BacktestResult],
    out_dir: Path,
    train_end: str = "2019-12-31",
    log_scale: bool = False,
    filename: str = "01_equity_curves.png",
    title: str = "Equity Curves vs Benchmark (Net of Transaction Costs, INR 10L Initial)",
) -> Path:
    setup_style()
    fig, ax = plt.subplots(figsize=(12, 6.2))
    for i, (_, res) in enumerate(results.items()):
        lw = 2.2 if "Buy & Hold" in res.name else 1.7
        ls = "--" if "Unfiltered" in res.name else "-"
        ax.plot(
            res.equity.index,
            res.equity.values / 1e5,
            label=res.name,
            color=_color_for(res.name, i),
            linewidth=lw,
            linestyle=ls,
        )

    split_dt = pd.Timestamp(train_end)
    if split_dt > min(r.equity.index.min() for r in results.values()):
        ax.axvline(split_dt, color="#64748b", linestyle=":", linewidth=1.4, label=f"Train/Test Split ({train_end})")

    if log_scale:
        ax.set_yscale("log")
        ax.set_ylabel("Portfolio Value (INR Lakhs, log scale)")
    else:
        ax.set_ylabel("Portfolio Value (INR Lakhs)")

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, ncol=2)
    fig.text(0.99, 0.01, "Educational research project, not investment advice.", ha="right", fontsize=7.5, color="#64748b")
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    out = out_dir / filename
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_drawdowns(
    results: dict[str, BacktestResult],
    out_dir: Path,
    train_end: str = "2019-12-31",
) -> Path:
    setup_style()
    fig, ax = plt.subplots(figsize=(12, 5.4))
    for i, (_, res) in enumerate(results.items()):
        dd = drawdown_series(res.equity) * 100.0
        lw = 2.0 if "Buy & Hold" in res.name else 1.4
        ax.plot(dd.index, dd.values, label=res.name, color=_color_for(res.name, i), linewidth=lw)
        if "Buy & Hold" in res.name:
            ax.fill_between(dd.index, dd.values, 0, color="#1f2937", alpha=0.08)

    ax.axvline(pd.Timestamp(train_end), color="#64748b", linestyle=":", linewidth=1.3)
    ax.set_title("Underwater / Drawdown Curves (Net of Costs)")
    ax.set_ylabel("Drawdown from Peak (%)")
    ax.set_xlabel("Date")
    ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.92)
    fig.text(0.99, 0.01, "Educational research project, not investment advice.", ha="right", fontsize=7.5, color="#64748b")
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    out = out_dir / "02_drawdowns.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_trade_signals_example(
    benchmark_df: pd.DataFrame,
    ma_res: BacktestResult,
    rsi_res: BacktestResult,
    out_dir: Path,
    start: str = "2019-06-01",
    end: str = "2022-12-31",
) -> Path:
    """Buy/sell markers on Nifty 50 price chart for COVID crash + rally + 2022 volatility."""
    setup_style()
    sub = benchmark_df.loc[start:end].copy()
    sub["SMA50"] = sma(benchmark_df["Close"], 50).loc[start:end]
    sub["SMA200"] = sma(benchmark_df["Close"], 200).loc[start:end]
    sub["RSI14"] = rsi(benchmark_df["Close"], 14).loc[start:end]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.0]})

    # Panel 1: MA 50/200
    ax1.plot(sub.index, sub["Close"], color="#111827", linewidth=1.4, label="Nifty 50 Close")
    ax1.plot(sub.index, sub["SMA50"], color="#2563eb", linewidth=1.1, label="SMA 50")
    ax1.plot(sub.index, sub["SMA200"], color="#dc2626", linewidth=1.1, label="SMA 200")
    ma_pos = ma_res.positions.loc[start:end]
    ma_chg = ma_pos.diff().fillna(0.0)
    buys = sub.index[ma_chg > 0.5]
    sells = sub.index[ma_chg < -0.5]
    ax1.scatter(buys, sub.loc[buys, "Close"], marker="^", s=75, color="#16a34a", zorder=5, label="Entry (t+1)")
    ax1.scatter(sells, sub.loc[sells, "Close"], marker="v", s=75, color="#dc2626", zorder=5, label="Exit (t+1)")
    ax1.set_title("Example Period Signals: MA Crossover (50/200) — Nifty 50 (Jun 2019 – Dec 2022)")
    ax1.set_ylabel("Nifty 50 Index")
    ax1.legend(loc="upper left", ncol=3)

    # Panel 2: RSI Mean Rev Filtered
    ax2.plot(sub.index, sub["Close"], color="#111827", linewidth=1.4, label="Nifty 50 Close")
    ax2.plot(sub.index, sub["SMA200"], color="#dc2626", linewidth=1.0, linestyle="--", label="SMA 200 Filter")
    rsi_pos = rsi_res.positions.loc[start:end]
    rsi_chg = rsi_pos.diff().fillna(0.0)
    r_buys = sub.index[rsi_chg > 0.5]
    r_sells = sub.index[rsi_chg < -0.5]
    ax2.scatter(r_buys, sub.loc[r_buys, "Close"], marker="^", s=70, color="#16a34a", zorder=5, label="Entry (t+1)")
    ax2.scatter(r_sells, sub.loc[r_sells, "Close"], marker="v", s=70, color="#ea580c", zorder=5, label="Exit (t+1)")
    ax2.set_title("Example Period Signals: RSI Mean Reversion (Filtered, RSI<30 & Close>SMA200)")
    ax2.set_ylabel("Nifty 50 Index")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper left", ncol=2)

    fig.tight_layout()
    out = out_dir / "03_trade_signals_example.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_annual_returns(annual_df: pd.DataFrame, out_dir: Path) -> Path:
    setup_style()
    pct = annual_df * 100.0
    fig, ax = plt.subplots(figsize=(13.2, 5.8))
    x = np.arange(len(pct.index))
    n_s = len(pct.columns)
    width = 0.82 / max(n_s, 1)
    for i, col in enumerate(pct.columns):
        offset = (i - (n_s - 1) / 2.0) * width
        ax.bar(x + offset, pct[col].values, width=width, label=col, color=_color_for(col, i), alpha=0.92)
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in pct.index])
    ax.set_ylabel("Calendar Year Net Return (%)")
    ax.set_title("Calendar-Year Returns by Strategy (Net of Costs)")
    ax.legend(loc="upper left", ncol=3, frameon=True, facecolor="white")
    fig.tight_layout()
    out = out_dir / "04_annual_returns.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_sensitivity_heatmaps(
    ma_sharpe_train: pd.DataFrame,
    ma_cagr_train: pd.DataFrame,
    rsi_sharpe_train: pd.DataFrame,
    rsi_cagr_train: pd.DataFrame,
    out_dir: Path,
) -> tuple[Path, Path]:
    setup_style()
    # 1. MA Heatmap (TRAIN ONLY to show honest in-sample landscape)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.3))
    sns.heatmap(ma_sharpe_train, annot=True, fmt=".2f", cmap="RdYlGn", center=0.35, ax=axes[0], cbar_kws={"label": "Sharpe"})
    axes[0].set_title("MA Crossover — Train Sharpe (2012–2019)")
    sns.heatmap(ma_cagr_train * 100.0, annot=True, fmt=".1f", cmap="RdYlGn", center=8.0, ax=axes[1], cbar_kws={"label": "CAGR (%)"})
    axes[1].set_title("MA Crossover — Train CAGR % (2012–2019)")
    fig.suptitle("Parameter Sensitivity Heatmap (Train Period Only — Check for Plateaus vs Spikes)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_ma = out_dir / "05_ma_sensitivity_heatmap.png"
    fig.savefig(out_ma, bbox_inches="tight")
    plt.close(fig)

    # 2. RSI Heatmap (TRAIN ONLY)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    sns.heatmap(rsi_sharpe_train, annot=True, fmt=".2f", cmap="RdYlGn", center=0.0, ax=axes[0], cbar_kws={"label": "Sharpe"})
    axes[0].set_title("RSI Mean Rev (Filtered) — Train Sharpe (2012–2019)")
    sns.heatmap(rsi_cagr_train * 100.0, annot=True, fmt=".1f", cmap="RdYlGn", center=3.0, ax=axes[1], cbar_kws={"label": "CAGR (%)"})
    axes[1].set_title("RSI Mean Rev (Filtered) — Train CAGR % (2012–2019)")
    fig.suptitle("RSI Threshold Sensitivity (Train Period Only)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_rsi = out_dir / "06_rsi_sensitivity_heatmap.png"
    fig.savefig(out_rsi, bbox_inches="tight")
    plt.close(fig)
    return out_ma, out_rsi


def plot_cost_sensitivity(cost_df: pd.DataFrame, out_dir: Path) -> Path:
    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2))
    for i, strat in enumerate(cost_df["strategy"].unique()):
        sub = cost_df[cost_df["strategy"] == strat].sort_values("cost_multiplier")
        c = _color_for(strat, i)
        ax1.plot(sub["cost_multiplier"], sub["cagr"] * 100.0, marker="o", linewidth=1.9, label=strat, color=c)
        ax2.plot(sub["cost_multiplier"], sub["sharpe"], marker="o", linewidth=1.9, label=strat, color=c)

    ax1.set_title("CAGR Decay vs Transaction Cost Multiplier")
    ax1.set_xlabel("Cost Multiplier (1x = Default Conservative Model)")
    ax1.set_ylabel("CAGR (%)")
    ax1.set_xticks(sorted(cost_df["cost_multiplier"].unique()))

    ax2.set_title("Sharpe Ratio Decay vs Transaction Cost Multiplier")
    ax2.set_xlabel("Cost Multiplier (1x = Default Conservative Model)")
    ax2.set_ylabel("Annualized Sharpe Ratio")
    ax2.set_xticks(sorted(cost_df["cost_multiplier"].unique()))
    ax2.axhline(0.0, color="#64748b", linestyle="--", linewidth=0.9)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, facecolor="white", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    out = out_dir / "07_cost_sensitivity.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_walk_forward(wf_out: dict[str, Any], out_dir: Path) -> Path:
    setup_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.6), gridspec_kw={"height_ratios": [1.3, 1.0]})

    oos_eq = wf_out["oos_equity"]
    b_eq = wf_out["benchmark_oos_equity"]
    f_eq = wf_out["fixed_ma_oos_equity"]

    ax1.plot(b_eq.index, b_eq.values / 1e5, label="Buy & Hold (same OOS dates)", color="#1f2937", linewidth=2.0)
    ax1.plot(oos_eq.index, oos_eq.values / 1e5, label="Walk-Forward Re-Optimized MA (OOS)", color="#dc2626", linewidth=1.8)
    if not f_eq.empty:
        ax1.plot(f_eq.index, f_eq.values / 1e5, label="Fixed MA 50/200 (same OOS dates)", color="#2563eb", linewidth=1.6, linestyle="--")
    ax1.set_title("Stitched Out-of-Sample Walk-Forward Equity Curve (3Y Train → 1Y Test)")
    ax1.set_ylabel("Portfolio Value (INR Lakhs)")
    ax1.legend(loc="upper left")

    folds = wf_out["folds"]
    if not folds.empty:
        x = np.arange(len(folds))
        w = 0.36
        ax2.bar(x - w / 2, folds["is_sharpe"], width=w, label="Best Train (In-Sample) Sharpe", color="#94a3b8")
        ax2.bar(x + w / 2, folds["oos_sharpe"], width=w, label="Next Year (Out-of-Sample) Sharpe", color="#dc2626")
        ax2.axhline(0.0, color="#334155", linewidth=0.9)
        ax2.set_xticks(x)
        ax2.set_xticklabels(folds["test_window"], rotation=25)
        ax2.set_ylabel("Sharpe Ratio")
        ax2.set_title("In-Sample vs Out-of-Sample Sharpe by Walk-Forward Fold (Overfitting Check)")
        ax2.legend(loc="best")

    fig.tight_layout()
    out = out_dir / "08_walk_forward.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_rolling_sharpe(rolling_dict: dict[str, pd.Series], out_dir: Path) -> Path:
    setup_style()
    fig, ax = plt.subplots(figsize=(12, 5.2))
    for i, (name, s) in enumerate(rolling_dict.items()):
        lw = 2.0 if "Buy & Hold" in name else 1.4
        ax.plot(s.index, s.values, label=name, color=_color_for(name, i), linewidth=lw)
    ax.axhline(0.0, color="#334155", linewidth=1.0, linestyle="--")
    ax.set_title("Rolling 1-Year (252-Day) Annualized Sharpe Ratio")
    ax.set_ylabel("Rolling Sharpe (excess over rf)")
    ax.set_xlabel("Date")
    ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="white")
    fig.tight_layout()
    out = out_dir / "09_rolling_sharpe.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_monte_carlo(mc_results: list[dict[str, Any]], out_dir: Path) -> Path:
    setup_style()
    n = len(mc_results)
    fig, axes = plt.subplots(1, n, figsize=(6.2 * n, 4.9), squeeze=False)
    for idx, mc in enumerate(mc_results):
        ax = axes[0, idx]
        arr = mc["mc_sharpes"]
        p_low, p_high = np.percentile(arr, [1, 99])
        margin = max((p_high - p_low) * 0.15, 0.1)
        x_min = min(p_low - margin, mc["actual_sharpe"] - margin * 0.5)
        x_max = max(p_high + margin, mc["actual_sharpe"] + margin * 0.5)
        clipped = arr[(arr >= x_min) & (arr <= x_max)]
        sns.histplot(clipped, bins=35, kde=True, color="#94a3b8", edgecolor="white", ax=ax, alpha=0.85)
        ax.set_xlim(x_min, x_max)
        ax.axvline(mc["actual_sharpe"], color="#dc2626", linewidth=2.3, label=f"Actual: {mc['actual_sharpe']:.2f} (p={mc['p_value_sharpe']:.3f})")
        ax.axvline(mc["mc_median_sharpe"], color="#1f2937", linestyle="--", linewidth=1.4, label=f"Random Median: {mc['mc_median_sharpe']:.2f}")
        ax.set_title(
            f"{mc['strategy_name']}\nExposure={mc['target_exposure']*100:.1f}%, Rank={mc['percentile_rank_sharpe']:.1f}th pct"
        )
        ax.set_xlabel("Sharpe Ratio (1,000 Exposure-Matched Random Runs)")
        ax.set_ylabel("Count")
        ax.legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Monte Carlo Exposure-Matched Random-Signal Baseline (Net of Costs)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = out_dir / "10_monte_carlo_baseline.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_regime_performance(regime_df: pd.DataFrame, out_dir: Path) -> Path:
    setup_style()
    fig, ax = plt.subplots(figsize=(12, 5.4))
    piv = regime_df.pivot(index="regime", columns="strategy", values="ann_return") * 100.0
    order = [r for r in ["Bull", "Sideways", "Bear"] if r in piv.index]
    piv = piv.loc[order]
    x = np.arange(len(piv.index))
    n_s = len(piv.columns)
    w = 0.80 / max(n_s, 1)
    for i, col in enumerate(piv.columns):
        ax.bar(x + (i - (n_s - 1) / 2.0) * w, piv[col].values, width=w, label=col, color=_color_for(col, i))
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(piv.index)
    ax.set_ylabel("Annualized Return in Regime (%)")
    ax.set_title("Strategy Performance by Objective Nifty 50 Market Regime (Lagged Indicator)")
    ax.legend(loc="best", ncol=2, frameon=True, facecolor="white")
    fig.tight_layout()
    out = out_dir / "11_regime_performance.png"
    fig.savefig(out)
    plt.close(fig)
    return out
