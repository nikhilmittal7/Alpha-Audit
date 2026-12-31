"""Tests verifying performance metrics match hand-calculated values on tiny examples."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.metrics import compute_metrics_from_series, max_drawdown_details


def test_metrics_hand_calculated_exact():
    """Verify total return, CAGR, volatility, Sharpe, Sortino, MDD, Calmar by hand."""
    # Suppose 4 daily returns with trading_days_per_year=4 (so exactly 1.0 year!)
    # Daily returns: +10%, -10%, +20%, -5%
    rets = pd.Series(
        [0.10, -0.10, 0.20, -0.05],
        index=pd.bdate_range("2023-01-02", periods=4),
    )
    # Equity starting at 100 before day 0:
    eq_vals = [100.0, 110.0, 99.0, 118.8, 112.86]
    eq_dates = [rets.index[0] - pd.Timedelta(days=1)] + list(rets.index)
    equity = pd.Series(eq_vals, index=eq_dates)

    rf_annual = 0.04  # rf_daily = 0.01
    m = compute_metrics_from_series(rets, equity, risk_free_rate=rf_annual, trading_days_per_year=4)

    # Hand-calculated values:
    # compounded = 1.10 * 0.90 * 1.20 * 0.95 = 1.1286 -> total return = 0.1286
    expected_total = 1.10 * 0.90 * 1.20 * 0.95 - 1.0
    assert m["total_return"] == pytest.approx(expected_total, rel=1e-12)
    # years = 4 / 4 = 1.0 -> CAGR == total_return
    assert m["cagr"] == pytest.approx(expected_total, rel=1e-12)

    # Sample std (ddof=1):
    expected_std_d = float(np.std([0.10, -0.10, 0.20, -0.05], ddof=1))
    expected_ann_vol = expected_std_d * np.sqrt(4.0)
    assert m["ann_volatility"] == pytest.approx(expected_ann_vol, rel=1e-12)

    # Excess returns over rf_daily = 0.01: [0.09, -0.11, 0.19, -0.06]
    excess = np.array([0.09, -0.11, 0.19, -0.06])
    expected_sharpe = (excess.mean() / expected_std_d) * np.sqrt(4.0)
    assert m["sharpe"] == pytest.approx(expected_sharpe, rel=1e-12)

    # Downside deviation relative to rf_daily = sqrt(mean(min(excess, 0)^2))
    dd_dev = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    expected_sortino = (excess.mean() / dd_dev) * np.sqrt(4.0)
    assert m["sortino"] == pytest.approx(expected_sortino, rel=1e-12)

    # Max drawdown: peak 110 -> trough 99 => -10%
    assert m["max_drawdown"] == pytest.approx(-0.10, rel=1e-12)
    # Calmar = CAGR / |MDD|
    assert m["calmar"] == pytest.approx(expected_total / 0.10, rel=1e-12)


def test_max_drawdown_dates_and_recovery():
    """Verify exact peak start, trough, and recovery date detection."""
    dates = pd.to_datetime([
        "2023-01-01",
        "2023-01-02",
        "2023-01-03",
        "2023-01-04",
        "2023-01-05",
        "2023-01-06",
    ])
    eq = pd.Series([100.0, 120.0, 90.0, 100.0, 125.0, 115.0], index=dates)
    info = max_drawdown_details(eq)
    assert info["max_drawdown"] == pytest.approx(-0.25, rel=1e-12)  # (90 - 120) / 120
    assert info["dd_start"] == "2023-01-02"
    assert info["dd_trough"] == "2023-01-03"
    assert info["dd_recovery"] == "2023-01-05"
    assert info["dd_duration_days"] == 3


def test_max_drawdown_unrecovered():
    dates = pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03"])
    eq = pd.Series([100.0, 80.0, 85.0], index=dates)
    info = max_drawdown_details(eq)
    assert info["max_drawdown"] == pytest.approx(-0.20, rel=1e-12)
    assert info["dd_recovery"] == "Unrecovered"
