"""Tests proving transaction costs reduce returns monotonically and match formula."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import compute_cost_rates, run_single_asset_backtest, run_portfolio_backtest


SAMPLE_COSTS_CFG = {
    "brokerage_rate": 0.0003,
    "stt_buy_rate": 0.0010,
    "stt_sell_rate": 0.0010,
    "exchange_txn_rate": 0.00003,
    "sebi_charge_rate": 0.000001,
    "gst_rate": 0.18,
    "stamp_duty_buy_rate": 0.00015,
    "slippage_rate": 0.0005,
}


def test_cost_rate_formula_exact():
    rates = compute_cost_rates(SAMPLE_COSTS_CFG, multiplier=1.0)
    gst_base = 0.0003 + 0.00003 + 0.000001
    expected_buy = 0.0003 + 0.0010 + 0.00003 + 0.000001 + 0.18 * gst_base + 0.00015 + 0.0005
    expected_sell = 0.0003 + 0.0010 + 0.00003 + 0.000001 + 0.18 * gst_base + 0.0005
    assert rates.effective_buy_rate == pytest.approx(expected_buy, rel=1e-12)
    assert rates.effective_sell_rate == pytest.approx(expected_sell, rel=1e-12)
    # Buy side > sell side because of stamp duty
    assert rates.effective_buy_rate > rates.effective_sell_rate


def test_costs_reduce_single_asset_returns_monotonically():
    dates = pd.bdate_range("2022-01-01", periods=50)
    closes = 100.0 * (1.001 ** np.arange(50))
    df = pd.DataFrame({"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": 1000}, index=dates)

    # Active alternating signal that generates multiple round-trip trades
    sig = pd.Series([1 if (i // 5) % 2 == 0 else 0 for i in range(50)], index=dates)

    finals = []
    costs_paid = []
    for mult in [0.0, 1.0, 2.0, 3.0]:
        rates = compute_cost_rates(SAMPLE_COSTS_CFG, multiplier=mult)
        res = run_single_asset_backtest(df, sig, cost_rates=rates, initial_capital=1_000_000.0)
        finals.append(float(res.equity.iloc[-1]))
        costs_paid.append(float(res.cost_inr.sum()))

    assert costs_paid[0] == pytest.approx(0.0, abs=1e-12)
    assert all(finals[i] > finals[i + 1] for i in range(len(finals) - 1))
    assert all(costs_paid[i] < costs_paid[i + 1] for i in range(len(costs_paid) - 1))


def test_costs_reduce_portfolio_returns_monotonically():
    dates = pd.bdate_range("2022-01-01", periods=40)
    mat = pd.DataFrame(
        {
            "A": 100.0 * (1.002 ** np.arange(40)),
            "B": 100.0 * (1.001 ** np.arange(40)),
        },
        index=dates,
    )
    w = pd.DataFrame(0.0, index=dates, columns=["A", "B"])
    for i in range(40):
        if (i // 10) % 2 == 0:
            w.iloc[i] = [1.0, 0.0]
        else:
            w.iloc[i] = [0.0, 1.0]

    finals = []
    for mult in [0.0, 1.0, 2.0, 3.0]:
        rates = compute_cost_rates(SAMPLE_COSTS_CFG, multiplier=mult)
        res = run_portfolio_backtest(mat, w, cost_rates=rates, initial_capital=1_000_000.0)
        finals.append(float(res.equity.iloc[-1]))

    assert all(finals[i] > finals[i + 1] for i in range(len(finals) - 1))
