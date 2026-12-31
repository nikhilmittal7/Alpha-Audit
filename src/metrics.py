"""Performance and risk metrics for honest backtest evaluation.

All formulas are transparent and tested against hand-calculated values in
tests/test_metrics.py.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.backtest import BacktestResult


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Percentage drawdown series from running peak (<= 0)."""
    running_max = equity.cummax()
    return (equity / running_max) - 1.0


def max_drawdown_details(equity: pd.Series) -> dict[str, Any]:
    """Compute maximum drawdown along with peak (start), trough, and recovery dates."""
    if equity.empty or len(equity) < 2:
        return {
            "max_drawdown": 0.0,
            "dd_start": None,
            "dd_trough": None,
            "dd_recovery": None,
            "dd_duration_days": 0,
        }
    dd = drawdown_series(equity)
    trough_dt = dd.idxmin()
    max_dd = float(dd.loc[trough_dt])
    if max_dd == 0.0:
        return {
            "max_drawdown": 0.0,
            "dd_start": None,
            "dd_trough": None,
            "dd_recovery": None,
            "dd_duration_days": 0,
        }

    peak_val = equity.loc[:trough_dt].max()
    start_dt = equity.loc[:trough_dt].idxmax()

    after = equity.loc[trough_dt:]
    recov_candidates = after[after >= peak_val]
    recovery_dt = recov_candidates.index[0] if len(recov_candidates) > 0 else None

    if recovery_dt is not None:
        duration_days = int((recovery_dt - start_dt).days)
    else:
        duration_days = int((equity.index[-1] - start_dt).days)

    return {
        "max_drawdown": max_dd,
        "dd_start": start_dt.strftime("%Y-%m-%d"),
        "dd_trough": trough_dt.strftime("%Y-%m-%d"),
        "dd_recovery": recovery_dt.strftime("%Y-%m-%d") if recovery_dt is not None else "Unrecovered",
        "dd_duration_days": duration_days,
    }


def compute_metrics_from_series(
    returns: pd.Series,
    equity: pd.Series,
    risk_free_rate: float = 0.065,
    trading_days_per_year: int = 252,
) -> dict[str, float]:
    """Core return/risk ratios from daily net returns & equity curve."""
    r = returns.dropna()
    n = len(r)
    if n < 2 or equity.iloc[0] <= 0:
        return {
            "total_return": 0.0,
            "cagr": 0.0,
            "ann_volatility": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_drawdown": 0.0,
            "calmar": 0.0,
        }

    # Exact compounding based on trading-day count N / 252
    # (For tiny synthetic tests this matches hand calculation exactly.)
    years = n / float(trading_days_per_year)
    total_return = float((equity.iloc[-1] / equity.iloc[0]) - 1.0)
    # If equity starts at initial_capital before first day's return, use compounded (1+r).prod()
    compounded = float((1.0 + r).prod())
    total_return_comp = compounded - 1.0
    cagr = float(compounded ** (1.0 / years) - 1.0) if compounded > 0 and years > 0 else -1.0

    # Annualized volatility (sample std, ddof=1)
    std_daily = float(r.std(ddof=1))
    ann_vol = std_daily * np.sqrt(trading_days_per_year)

    # Excess daily return over simple daily risk-free proxy
    rf_daily = risk_free_rate / float(trading_days_per_year)
    excess = r - rf_daily
    mean_excess = float(excess.mean())
    sharpe = (mean_excess / std_daily * np.sqrt(trading_days_per_year)) if std_daily > 0 else 0.0

    # Sortino ratio: downside deviation relative to rf_daily (LPM2 target = rf_daily)
    downside_diff = np.minimum(excess.to_numpy(), 0.0)
    downside_dev_daily = float(np.sqrt(np.mean(downside_diff ** 2)))
    sortino = (
        (mean_excess / downside_dev_daily * np.sqrt(trading_days_per_year))
        if downside_dev_daily > 0
        else 0.0
    )

    mdd = float(drawdown_series(equity).min())
    calmar = (cagr / abs(mdd)) if mdd < 0 else 0.0

    return {
        "total_return": total_return_comp,
        "cagr": cagr,
        "ann_volatility": ann_vol,
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": mdd,
        "calmar": float(calmar),
        "total_return_equity": total_return,
    }


def compute_metrics(
    res: BacktestResult,
    risk_free_rate: float = 0.065,
    trading_days_per_year: int = 252,
) -> dict[str, Any]:
    """Compute the complete required metrics dictionary for a BacktestResult."""
    # Build equity anchored at initial_capital on day before slice start for exact CAGR/DD
    eq_anchored = pd.concat(
        [
            pd.Series(
                [res.initial_capital],
                index=[res.equity.index[0] - pd.Timedelta(days=1)],
            ),
            res.equity,
        ]
    )
    core = compute_metrics_from_series(
        returns=res.returns,
        equity=eq_anchored,
        risk_free_rate=risk_free_rate,
        trading_days_per_year=trading_days_per_year,
    )
    dd_info = max_drawdown_details(eq_anchored)

    # Exposure (fraction of trading days invested > 0)
    if isinstance(res.positions, pd.DataFrame):
        exposure_series = res.positions.sum(axis=1)
    else:
        exposure_series = res.positions
    exposure = float((exposure_series > 1e-8).mean())
    avg_weight = float(exposure_series.mean())

    # Annualized one-way turnover
    years = len(res.returns) / float(trading_days_per_year)
    ann_turnover = float(res.turnover.sum() / years) if years > 0 else 0.0
    total_cost_inr = float(res.cost_inr.sum())
    total_cost_pct_init = float(total_cost_inr / res.initial_capital) if res.initial_capital > 0 else 0.0

    # Trade-level statistics (closed trades only for win rate/PF; total count noted)
    trades = res.trades
    if trades is not None and not trades.empty:
        closed = trades[~trades["is_open"]] if "is_open" in trades.columns else trades
        eval_trades = closed if not closed.empty else trades
        num_trades = int(len(eval_trades))
        num_trades_incl_open = int(len(trades))
        rets_t = eval_trades["net_return"].to_numpy()
        wins = rets_t[rets_t > 0]
        losses = rets_t[rets_t < 0]
        win_rate = float(len(wins) / len(rets_t)) if len(rets_t) > 0 else 0.0
        avg_trade_ret = float(np.mean(rets_t)) if len(rets_t) > 0 else 0.0
        gross_win = float(np.sum(wins))
        gross_loss = float(np.abs(np.sum(losses)))
        profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (np.inf if gross_win > 0 else 0.0)
        avg_hold_days = float(eval_trades["hold_days"].mean())
    else:
        num_trades = 0
        num_trades_incl_open = 0
        win_rate = 0.0
        avg_trade_ret = 0.0
        profit_factor = 0.0
        avg_hold_days = 0.0

    return {
        "strategy": res.name,
        "start_date": res.equity.index[0].strftime("%Y-%m-%d"),
        "end_date": res.equity.index[-1].strftime("%Y-%m-%d"),
        "trading_days": int(len(res.returns)),
        "final_equity_inr": float(res.equity.iloc[-1]),
        "total_return": core["total_return"],
        "cagr": core["cagr"],
        "ann_volatility": core["ann_volatility"],
        "sharpe": core["sharpe"],
        "sortino": core["sortino"],
        "max_drawdown": dd_info["max_drawdown"],
        "dd_start": dd_info["dd_start"],
        "dd_trough": dd_info["dd_trough"],
        "dd_recovery": dd_info["dd_recovery"],
        "dd_duration_days": dd_info["dd_duration_days"],
        "calmar": core["calmar"],
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "avg_trade_return": avg_trade_ret,
        "avg_hold_days": avg_hold_days,
        "num_trades": num_trades,
        "num_trades_incl_open": num_trades_incl_open,
        "exposure": exposure,
        "avg_invested_weight": avg_weight,
        "ann_turnover": ann_turnover,
        "total_cost_inr": total_cost_inr,
        "total_cost_pct_initial": total_cost_pct_init,
    }


def format_metrics_table_markdown(df: pd.DataFrame) -> str:
    """Render a clean human-readable Markdown table from a metrics DataFrame."""
    disp = pd.DataFrame(
        {
            "Strategy": df["strategy"],
            "CAGR": df["cagr"].map(lambda x: f"{x * 100:.2f}%"),
            "Vol": df["ann_volatility"].map(lambda x: f"{x * 100:.2f}%"),
            "Sharpe": df["sharpe"].map(lambda x: f"{x:.2f}"),
            "Sortino": df["sortino"].map(lambda x: f"{x:.2f}"),
            "Max DD": df["max_drawdown"].map(lambda x: f"{x * 100:.2f}%"),
            "Calmar": df["calmar"].map(lambda x: f"{x:.2f}"),
            "Win%": df["win_rate"].map(lambda x: f"{x * 100:.1f}%"),
            "PF": df["profit_factor"].map(
                lambda x: "inf" if np.isinf(x) else f"{x:.2f}"
            ),
            "Avg Trade": df["avg_trade_return"].map(lambda x: f"{x * 100:.2f}%"),
            "Trades": df["num_trades"].map(lambda x: f"{int(x)}"),
            "Exposure": df["exposure"].map(lambda x: f"{x * 100:.1f}%"),
            "Ann Turn": df["ann_turnover"].map(lambda x: f"{x:.2f}x"),
            "Cost (INR)": df["total_cost_inr"].map(lambda x: f"{x:,.0f}"),
        }
    )
    return disp.to_markdown(index=False)
