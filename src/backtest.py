"""Vectorized long-only backtest engine with strict no-lookahead shifting and costs.

Execution convention (documented explicitly):
- A raw signal computed on day t's close is shifted forward by 1 trading day:
      position[t+1] = raw_signal[t]
- Return earned while holding from close of day t to close of day t+1 is:
      asset_ret[t+1] = Close[t+1] / Close[t] - 1
- Costs are charged on every weight change delta_w[t] = position[t] - position[t-1]:
      buy_turnover[t]  = sum(max(delta_w[t], 0))
      sell_turnover[t] = sum(max(-delta_w[t], 0))
      cost_frac[t]     = multiplier * (buy_turnover[t] * buy_rate + sell_turnover[t] * sell_rate)
- Equity evolves multiplicatively:
      equity[t] = equity[t-1] * (1 - cost_frac[t]) * (1 + gross_ret[t])
  so equity can never turn artificially negative and total INR cost paid is exact.

Long-only, no leverage (0 <= position <= 1, row sums <= 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CostRates:
    """Per-side transaction cost rates as decimal fractions."""

    buy_rate: float
    sell_rate: float
    multiplier: float = 1.0

    @property
    def effective_buy_rate(self) -> float:
        return self.buy_rate * self.multiplier

    @property
    def effective_sell_rate(self) -> float:
        return self.sell_rate * self.multiplier

    @property
    def round_trip_rate(self) -> float:
        return (self.buy_rate + self.sell_rate) * self.multiplier


def compute_cost_rates(costs_cfg: dict[str, Any], multiplier: float = 1.0) -> CostRates:
    """Build per-side buy & sell decimal cost rates from config['costs'].

    GST applies to brokerage + exchange transaction charges + SEBI turnover fee.
    Stamp duty applies to BUY side only.
    STT and slippage are applied per side as configured.
    """
    brokerage = float(costs_cfg["brokerage_rate"])
    stt_buy = float(costs_cfg["stt_buy_rate"])
    stt_sell = float(costs_cfg["stt_sell_rate"])
    exchange = float(costs_cfg["exchange_txn_rate"])
    sebi = float(costs_cfg["sebi_charge_rate"])
    gst_rate = float(costs_cfg["gst_rate"])
    stamp_buy = float(costs_cfg["stamp_duty_buy_rate"])
    slippage = float(costs_cfg["slippage_rate"])

    gst_base = brokerage + exchange + sebi
    gst = gst_rate * gst_base

    buy_rate = brokerage + stt_buy + exchange + sebi + gst + stamp_buy + slippage
    sell_rate = brokerage + stt_sell + exchange + sebi + gst + slippage
    return CostRates(buy_rate=buy_rate, sell_rate=sell_rate, multiplier=float(multiplier))


@dataclass
class BacktestResult:
    """Full output of a single backtest run."""

    name: str
    equity: pd.Series
    returns: pd.Series
    gross_returns: pd.Series
    positions: pd.DataFrame | pd.Series
    raw_signals: pd.DataFrame | pd.Series
    turnover: pd.Series          # one-way turnover fraction per day: sum(|delta_w|)/2 or sum(buy+sell)/2
    two_way_turnover: pd.Series  # buy_turnover + sell_turnover
    cost_frac: pd.Series
    cost_inr: pd.Series
    trades: pd.DataFrame
    initial_capital: float
    cost_rates: CostRates


def _extract_single_asset_trades(
    close: pd.Series,
    position: pd.Series,
    cost_rates: CostRates,
    initial_capital: float,
    equity: pd.Series,
) -> pd.DataFrame:
    """Build round-trip trade log from realized shifted position Series (0/1).

    When position transitions 0 -> 1 on day i:
      entry occurs at Close[i-1] (the close right after signal day i-1, earning ret[i]).
    When position transitions 1 -> 0 on day j:
      exit occurs at Close[j-1] (the last close where the trade was held).
    """
    pos = position.to_numpy()
    px = close.to_numpy()
    dates = close.index
    eq = equity.to_numpy()

    trades: list[dict[str, Any]] = []
    in_trade = False
    entry_idx = 0
    entry_eq = initial_capital

    buy_r = cost_rates.effective_buy_rate
    sell_r = cost_rates.effective_sell_rate

    for i in range(len(pos)):
        prev_p = pos[i - 1] if i > 0 else 0
        curr_p = pos[i]

        if not in_trade and prev_p == 0 and curr_p == 1:
            in_trade = True
            # Entry is effective at close of i-1 (for i=0 fallback to 0)
            entry_idx = max(i - 1, 0)
            entry_eq = eq[entry_idx] if i > 0 else initial_capital
        elif in_trade and prev_p == 1 and curr_p == 0:
            exit_idx = max(i - 1, entry_idx)
            entry_px = px[entry_idx]
            exit_px = px[exit_idx]
            gross_ret = (exit_px / entry_px) - 1.0 if entry_px > 0 else 0.0
            net_ret = (1.0 - buy_r) * (1.0 + gross_ret) * (1.0 - sell_r) - 1.0
            pnl_inr = entry_eq * net_ret
            trades.append(
                {
                    "entry_date": dates[entry_idx],
                    "exit_date": dates[exit_idx],
                    "entry_price": float(entry_px),
                    "exit_price": float(exit_px),
                    "hold_days": int(exit_idx - entry_idx),
                    "gross_return": float(gross_ret),
                    "cost_pct": float(gross_ret - net_ret),
                    "net_return": float(net_ret),
                    "pnl_inr": float(pnl_inr),
                    "is_open": False,
                }
            )
            in_trade = False

    # Close out any still-open trade at final bar as mark-to-market (flagged is_open=True)
    if in_trade:
        exit_idx = len(pos) - 1
        entry_px = px[entry_idx]
        exit_px = px[exit_idx]
        gross_ret = (exit_px / entry_px) - 1.0 if entry_px > 0 else 0.0
        net_ret = (1.0 - buy_r) * (1.0 + gross_ret) - 1.0
        pnl_inr = entry_eq * net_ret
        trades.append(
            {
                "entry_date": dates[entry_idx],
                "exit_date": dates[exit_idx],
                "entry_price": float(entry_px),
                "exit_price": float(exit_px),
                "hold_days": int(exit_idx - entry_idx),
                "gross_return": float(gross_ret),
                "cost_pct": float(gross_ret - net_ret),
                "net_return": float(net_ret),
                "pnl_inr": float(pnl_inr),
                "is_open": True,
            }
        )

    cols = [
        "entry_date",
        "exit_date",
        "entry_price",
        "exit_price",
        "hold_days",
        "gross_return",
        "cost_pct",
        "net_return",
        "pnl_inr",
        "is_open",
    ]
    return pd.DataFrame(trades, columns=cols)


def run_single_asset_backtest(
    df: pd.DataFrame,
    raw_signal: pd.Series,
    cost_rates: CostRates,
    initial_capital: float = 1_000_000.0,
    name: str = "Strategy",
    shift_days: int = 1,
    charge_initial_entry: bool = True,
) -> BacktestResult:
    """Run a vectorized long-only single-asset backtest.

    Parameters
    ----------
    shift_days : int
        Must be >= 1 for live-tradeable backtests (enforces no look-ahead bias).
    """
    if shift_days < 1:
        raise ValueError("shift_days must be >= 1 to prevent look-ahead bias.")

    close = df["Close"].astype(float)
    raw = raw_signal.reindex(close.index).fillna(0).clip(0, 1).astype(float)

    # STRICT NO-LOOKAHEAD SHIFT: signal at t close takes effect on t+1 return
    position = raw.shift(shift_days).fillna(0.0)

    # Asset daily close-to-close returns
    asset_ret = close.pct_change().fillna(0.0)
    gross_ret = position * asset_ret

    # Weight changes & costs
    prev_pos = position.shift(1).fillna(0.0 if charge_initial_entry else float(position.iloc[0]))
    delta = position - prev_pos
    buy_turn = delta.clip(lower=0.0)
    sell_turn = (-delta).clip(lower=0.0)
    two_way_turn = buy_turn + sell_turn
    one_way_turn = two_way_turn / 2.0

    cost_frac = buy_turn * cost_rates.effective_buy_rate + sell_turn * cost_rates.effective_sell_rate
    cost_frac = cost_frac.clip(0.0, 0.9999)

    net_ret = (1.0 - cost_frac) * (1.0 + gross_ret) - 1.0

    equity_arr = np.empty(len(close), dtype=float)
    cost_inr_arr = np.empty(len(close), dtype=float)
    prev_eq = float(initial_capital)
    cf_vals = cost_frac.to_numpy()
    nr_vals = net_ret.to_numpy()

    for i in range(len(close)):
        cost_inr_arr[i] = prev_eq * cf_vals[i]
        curr_eq = prev_eq * (1.0 + nr_vals[i])
        equity_arr[i] = curr_eq
        prev_eq = curr_eq

    equity = pd.Series(equity_arr, index=close.index, name=name)
    cost_inr = pd.Series(cost_inr_arr, index=close.index, name=f"{name}_cost_inr")

    trades = _extract_single_asset_trades(
        close=close,
        position=position.astype(int),
        cost_rates=cost_rates,
        initial_capital=initial_capital,
        equity=equity,
    )

    return BacktestResult(
        name=name,
        equity=equity,
        returns=net_ret,
        gross_returns=gross_ret,
        positions=position,
        raw_signals=raw,
        turnover=one_way_turn,
        two_way_turnover=two_way_turn,
        cost_frac=cost_frac,
        cost_inr=cost_inr,
        trades=trades,
        initial_capital=float(initial_capital),
        cost_rates=cost_rates,
    )


def run_portfolio_backtest(
    close_matrix: pd.DataFrame,
    raw_weights: pd.DataFrame,
    cost_rates: CostRates,
    initial_capital: float = 1_000_000.0,
    name: str = "Portfolio Strategy",
    shift_days: int = 1,
) -> BacktestResult:
    """Run a vectorized long-only multi-asset portfolio backtest.

    Enforces weights sum <= 1.0 and strict shifting by `shift_days >= 1`.
    Also generates per-rebalance pseudo-trades (portfolio rebalance period returns)
    for trade-level metrics (win rate, profit factor, avg period return).
    """
    if shift_days < 1:
        raise ValueError("shift_days must be >= 1 to prevent look-ahead bias.")

    closes = close_matrix.astype(float)
    raw_w = raw_weights.reindex(closes.index).fillna(0.0).clip(lower=0.0)
    # Enforce no leverage
    row_sums = raw_w.sum(axis=1)
    scale = (1.0 / row_sums.replace(0.0, np.nan)).clip(upper=1.0).fillna(1.0)
    raw_w = raw_w.mul(scale, axis=0)

    # Strict no-lookahead shift
    pos_w = raw_w.shift(shift_days).fillna(0.0)

    asset_rets = closes.pct_change().fillna(0.0)
    gross_ret = (pos_w * asset_rets).sum(axis=1)

    prev_w = pos_w.shift(1).fillna(0.0)
    delta = pos_w - prev_w
    buy_turn = delta.clip(lower=0.0).sum(axis=1)
    sell_turn = (-delta).clip(lower=0.0).sum(axis=1)
    two_way_turn = buy_turn + sell_turn
    one_way_turn = two_way_turn / 2.0

    cost_frac = (
        buy_turn * cost_rates.effective_buy_rate
        + sell_turn * cost_rates.effective_sell_rate
    ).clip(0.0, 0.9999)

    net_ret = (1.0 - cost_frac) * (1.0 + gross_ret) - 1.0

    equity_arr = np.empty(len(closes), dtype=float)
    cost_inr_arr = np.empty(len(closes), dtype=float)
    prev_eq = float(initial_capital)
    cf_vals = cost_frac.to_numpy()
    nr_vals = net_ret.to_numpy()

    for i in range(len(closes)):
        cost_inr_arr[i] = prev_eq * cf_vals[i]
        curr_eq = prev_eq * (1.0 + nr_vals[i])
        equity_arr[i] = curr_eq
        prev_eq = curr_eq

    equity = pd.Series(equity_arr, index=closes.index, name=name)
    cost_inr = pd.Series(cost_inr_arr, index=closes.index, name=f"{name}_cost_inr")

    # Build rebalance-period trade log (each period between weight changes while invested)
    rebal_mask = two_way_turn > 1e-8
    rebal_dates = list(closes.index[rebal_mask])
    trades_rows: list[dict[str, Any]] = []
    for k, start_dt in enumerate(rebal_dates):
        if pos_w.loc[start_dt].sum() <= 1e-8:
            continue
        end_dt = rebal_dates[k + 1] if k + 1 < len(rebal_dates) else closes.index[-1]
        is_open = k + 1 >= len(rebal_dates)
        # Period slice: from start_dt inclusive to previous bar before next rebal
        s_idx = closes.index.get_loc(start_dt)
        e_idx = closes.index.get_loc(end_dt) if is_open else closes.index.get_loc(end_dt) - 1
        if e_idx < s_idx:
            continue
        eq_before = equity.iloc[s_idx - 1] if s_idx > 0 else initial_capital
        eq_after = equity.iloc[e_idx]
        period_net = (eq_after / eq_before) - 1.0 if eq_before > 0 else 0.0
        g_slice = gross_ret.iloc[s_idx : e_idx + 1]
        period_gross = float((1.0 + g_slice).prod() - 1.0)
        trades_rows.append(
            {
                "entry_date": closes.index[s_idx],
                "exit_date": closes.index[e_idx],
                "entry_price": np.nan,
                "exit_price": np.nan,
                "hold_days": int(e_idx - s_idx + 1),
                "gross_return": float(period_gross),
                "cost_pct": float(period_gross - period_net),
                "net_return": float(period_net),
                "pnl_inr": float(eq_after - eq_before),
                "is_open": bool(is_open),
            }
        )

    cols = [
        "entry_date",
        "exit_date",
        "entry_price",
        "exit_price",
        "hold_days",
        "gross_return",
        "cost_pct",
        "net_return",
        "pnl_inr",
        "is_open",
    ]
    trades_df = pd.DataFrame(trades_rows, columns=cols)

    return BacktestResult(
        name=name,
        equity=equity,
        returns=net_ret,
        gross_returns=gross_ret,
        positions=pos_w,
        raw_signals=raw_w,
        turnover=one_way_turn,
        two_way_turnover=two_way_turn,
        cost_frac=cost_frac,
        cost_inr=cost_inr,
        trades=trades_df,
        initial_capital=float(initial_capital),
        cost_rates=cost_rates,
    )


def slice_backtest_result(
    res: BacktestResult,
    start_date: str | None,
    end_date: str | None,
) -> BacktestResult:
    """Slice a completed BacktestResult cleanly to a date window without re-running warmup.

    Rebases equity to initial_capital at the start of the slice while preserving
    exact daily returns, costs, exposure, and trades exiting/entering inside the window.
    """
    mask = pd.Series(True, index=res.equity.index)
    if start_date is not None:
        mask &= res.equity.index >= pd.Timestamp(start_date)
    if end_date is not None:
        mask &= res.equity.index <= pd.Timestamp(end_date)

    idx = res.equity.index[mask]
    if len(idx) == 0:
        raise ValueError(f"No dates in [{start_date}, {end_date}] for {res.name}")

    sub_rets = res.returns.loc[idx]
    sub_gross = res.gross_returns.loc[idx]
    sub_turn = res.turnover.loc[idx]
    sub_two_way = res.two_way_turnover.loc[idx]
    sub_cf = res.cost_frac.loc[idx]

    # Rebase equity to initial_capital using cumulative returns inside window
    sub_eq = res.initial_capital * (1.0 + sub_rets).cumprod()
    sub_eq.name = res.name
    # Recompute cost in INR on the rebased slice equity
    prev_eq = sub_eq.shift(1).fillna(res.initial_capital)
    sub_cost_inr = prev_eq * sub_cf

    sub_pos = res.positions.loc[idx]
    sub_raw = res.raw_signals.loc[idx]

    if not res.trades.empty:
        t_start = pd.Timestamp(idx[0])
        t_end = pd.Timestamp(idx[-1])
        sub_trades = res.trades[
            (res.trades["entry_date"] >= t_start) & (res.trades["entry_date"] <= t_end)
        ].copy()
    else:
        sub_trades = res.trades.copy()

    return BacktestResult(
        name=res.name,
        equity=sub_eq,
        returns=sub_rets,
        gross_returns=sub_gross,
        positions=sub_pos,
        raw_signals=sub_raw,
        turnover=sub_turn,
        two_way_turnover=sub_two_way,
        cost_frac=sub_cf,
        cost_inr=sub_cost_inr,
        trades=sub_trades,
        initial_capital=res.initial_capital,
        cost_rates=res.cost_rates,
    )
