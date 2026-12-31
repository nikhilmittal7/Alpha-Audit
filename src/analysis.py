"""Robustness & failure analysis helpers:
- Cost sensitivity (0x, 1x, 2x, 3x)
- Calendar year returns table
- Objective market regime classification (Bull / Bear / Sideways) & per-regime stats
- Rolling 1-year Sharpe ratio
- Whipsaw counting for MA crossover strategies
- Worst drawdown period analysis
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.backtest import (
    BacktestResult,
    compute_cost_rates,
    run_portfolio_backtest,
    run_single_asset_backtest,
)
from src.indicators import sma
from src.metrics import compute_metrics, drawdown_series, max_drawdown_details


def classify_market_regimes(
    benchmark_df: pd.DataFrame,
    sma_window: int = 200,
    slope_lookback: int = 20,
    bear_drawdown_threshold: float = -0.10,
    bull_slope_threshold: float = 0.005,
) -> pd.Series:
    """Classify each trading day objectively as Bull, Bear, or Sideways.

    Uses lagged (t-1) benchmark features so regime attribution itself has zero
    look-ahead leakage relative to day t returns:
    - Bear: drawdown from running peak <= bear_drawdown_threshold AND 200-SMA slope < 0
    - Bull: Close > 200-SMA AND 200-SMA 20-day % slope >= bull_slope_threshold
    - Sideways: all other days (after 200-SMA warmup; warmup days labeled 'Warmup')
    """
    close = benchmark_df["Close"].astype(float)
    ma200 = sma(close, sma_window)
    ma_slope = ma200.pct_change(slope_lookback)
    dd = drawdown_series(close)

    # Shift indicators by 1 so regime label for day t reflects state entering day t
    c_prev = close.shift(1)
    ma_prev = ma200.shift(1)
    slope_prev = ma_slope.shift(1)
    dd_prev = dd.shift(1)

    regime = pd.Series("Sideways", index=benchmark_df.index, name="Regime")
    warmup = ma_prev.isna() | slope_prev.isna()
    is_bear = (dd_prev <= bear_drawdown_threshold) & (slope_prev < 0)
    is_bull = (c_prev > ma_prev) & (slope_prev >= bull_slope_threshold)

    regime.loc[is_bull] = "Bull"
    regime.loc[is_bear] = "Bear"
    regime.loc[warmup] = "Warmup"
    return regime


def annual_returns_table(results: dict[str, BacktestResult]) -> pd.DataFrame:
    """Compute calendar-year net returns (%) for every strategy."""
    cols = {}
    for name, res in results.items():
        yearly = (1.0 + res.returns).groupby(res.returns.index.year).prod() - 1.0
        cols[res.name] = yearly
    df = pd.DataFrame(cols)
    df.index.name = "Year"
    return df


def regime_performance_table(
    results: dict[str, BacktestResult],
    regimes: pd.Series,
    trading_days_per_year: int = 252,
    risk_free_rate: float = 0.065,
) -> pd.DataFrame:
    """Compute annualized return, vol, Sharpe, and day count by regime."""
    rows: list[dict[str, Any]] = []
    valid_regimes = ["Bull", "Sideways", "Bear"]
    rf_daily = risk_free_rate / float(trading_days_per_year)

    for reg in valid_regimes:
        mask = regimes == reg
        days = int(mask.sum())
        if days < 10:
            continue
        for key, res in results.items():
            sub = res.returns.reindex(regimes.index)[mask].dropna()
            if len(sub) < 5:
                continue
            comp = float((1.0 + sub).prod())
            ann_ret = comp ** (trading_days_per_year / len(sub)) - 1.0 if comp > 0 else -1.0
            std_d = float(sub.std(ddof=1))
            ann_vol = std_d * np.sqrt(trading_days_per_year)
            sharpe = (
                float((sub - rf_daily).mean()) / std_d * np.sqrt(trading_days_per_year)
                if std_d > 0
                else 0.0
            )
            rows.append(
                {
                    "regime": reg,
                    "days": int(len(sub)),
                    "strategy": res.name,
                    "ann_return": ann_ret,
                    "ann_vol": ann_vol,
                    "sharpe": sharpe,
                    "cum_return": comp - 1.0,
                }
            )
    return pd.DataFrame(rows)


def cost_sensitivity_analysis(
    benchmark_df: pd.DataFrame,
    close_matrix: pd.DataFrame,
    strategies_signals: dict[str, pd.Series | pd.DataFrame],
    costs_cfg: dict[str, Any],
    multipliers: list[float],
    risk_free_rate: float,
    initial_capital: float = 1_000_000.0,
    trading_days_per_year: int = 252,
) -> pd.DataFrame:
    """Re-run all strategies at each cost multiplier (e.g. 0x, 1x, 2x, 3x)."""
    rows: list[dict[str, Any]] = []
    for mult in multipliers:
        rates = compute_cost_rates(costs_cfg, multiplier=mult)
        for strat_name, sig_or_w in strategies_signals.items():
            if isinstance(sig_or_w, pd.DataFrame):
                res = run_portfolio_backtest(
                    close_matrix,
                    sig_or_w,
                    cost_rates=rates,
                    initial_capital=initial_capital,
                    name=strat_name,
                )
            else:
                res = run_single_asset_backtest(
                    benchmark_df,
                    sig_or_w,
                    cost_rates=rates,
                    initial_capital=initial_capital,
                    name=strat_name,
                )
            m = compute_metrics(res, risk_free_rate, trading_days_per_year)
            rows.append(
                {
                    "strategy": strat_name,
                    "cost_multiplier": float(mult),
                    "round_trip_cost_pct": rates.round_trip_rate * 100.0,
                    "cagr": m["cagr"],
                    "sharpe": m["sharpe"],
                    "max_drawdown": m["max_drawdown"],
                    "total_cost_inr": m["total_cost_inr"],
                    "final_equity_inr": m["final_equity_inr"],
                    "ann_turnover": m["ann_turnover"],
                }
            )
    return pd.DataFrame(rows)


def rolling_sharpe(
    returns: pd.Series,
    window: int = 252,
    risk_free_rate: float = 0.065,
    trading_days_per_year: int = 252,
) -> pd.Series:
    """Rolling annualized Sharpe ratio over `window` trading days."""
    rf_daily = risk_free_rate / float(trading_days_per_year)
    excess = returns - rf_daily
    roll_mean = excess.rolling(window).mean()
    roll_std = returns.rolling(window).std(ddof=1)
    rs = (roll_mean / roll_std.replace(0.0, np.nan)) * np.sqrt(trading_days_per_year)
    return rs


def whipsaw_analysis(
    res: BacktestResult,
    regimes: pd.Series | None = None,
    short_hold_days: int = 25,
    loss_threshold: float = 0.0,
) -> dict[str, Any]:
    """Quantify whipsaws: losing trades exiting within `short_hold_days` trading days."""
    trades = res.trades
    if trades is None or trades.empty:
        return {
            "strategy": res.name,
            "total_closed_trades": 0,
            "whipsaw_count": 0,
            "whipsaw_pct": 0.0,
            "whipsaws_in_sideways": 0,
            "avg_whipsaw_loss_pct": 0.0,
        }
    closed = trades[~trades["is_open"]] if "is_open" in trades.columns else trades
    if closed.empty:
        return {
            "strategy": res.name,
            "total_closed_trades": 0,
            "whipsaw_count": 0,
            "whipsaw_pct": 0.0,
            "whipsaws_in_sideways": 0,
            "avg_whipsaw_loss_pct": 0.0,
        }
    whip_mask = (closed["net_return"] < loss_threshold) & (closed["hold_days"] <= short_hold_days)
    whips = closed.loc[whip_mask]
    sideways_count = 0
    if regimes is not None and not whips.empty:
        entry_reg = regimes.reindex(whips["entry_date"]).fillna("Unknown")
        sideways_count = int((entry_reg == "Sideways").sum())
    return {
        "strategy": res.name,
        "total_closed_trades": int(len(closed)),
        "whipsaw_count": int(len(whips)),
        "whipsaw_pct": round(100.0 * len(whips) / len(closed), 1),
        "whipsaws_in_sideways": sideways_count,
        "avg_whipsaw_loss_pct": round(float(whips["net_return"].mean() * 100.0), 2)
        if not whips.empty
        else 0.0,
    }


def worst_drawdown_summary(results: dict[str, BacktestResult]) -> pd.DataFrame:
    """Summarize each strategy's worst drawdown period."""
    rows = []
    for _, res in results.items():
        eq_anchored = pd.concat(
            [
                pd.Series([res.initial_capital], index=[res.equity.index[0] - pd.Timedelta(days=1)]),
                res.equity,
            ]
        )
        dd = max_drawdown_details(eq_anchored)
        rows.append(
            {
                "strategy": res.name,
                "max_drawdown": dd["max_drawdown"],
                "dd_start": dd["dd_start"],
                "dd_trough": dd["dd_trough"],
                "dd_recovery": dd["dd_recovery"],
                "dd_duration_days": dd["dd_duration_days"],
            }
        )
    return pd.DataFrame(rows)
