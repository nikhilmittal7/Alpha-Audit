"""Tests proving strict no-lookahead bias across indicators, strategies, and backtest engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import CostRates, run_single_asset_backtest, run_portfolio_backtest
from src.indicators import ema, momentum_skip_recent, rsi, sma
from src.strategies import (
    CrossSectionalMomentumStrategy,
    MovingAverageCrossoverStrategy,
    RSIMeanReversionStrategy,
)


def _make_df(closes: list[float]) -> pd.DataFrame:
    dates = pd.bdate_range("2020-01-01", periods=len(closes))
    arr = np.array(closes, dtype=float)
    return pd.DataFrame(
        {"Open": arr, "High": arr, "Low": arr, "Close": arr, "Volume": 1000},
        index=dates,
    )


def test_signal_cannot_capture_same_day_jump():
    """Adversarial test: a huge +50% jump triggers a buy signal on day t close.

    A look-ahead bug would earn the +50% jump on day t. With shift(1), the engine
    MUST earn 0% on day t and only begin earning returns on day t+1.
    """
    # Flat at 100 for 20 days, then jump to 150 on day 20 (index 20), then flat at 150
    closes = [100.0] * 20 + [150.0] + [150.0] * 5
    df = _make_df(closes)

    # Strategy buys on day t close whenever Close > 120 (turns 1 exactly on day 20)
    raw_signal = (df["Close"] > 120.0).astype(int)
    assert raw_signal.iloc[19] == 0
    assert raw_signal.iloc[20] == 1

    zero_costs = CostRates(buy_rate=0.0, sell_rate=0.0, multiplier=0.0)
    res = run_single_asset_backtest(df, raw_signal, cost_rates=zero_costs, initial_capital=100_000.0)

    # Position on day 20 (jump day) MUST still be 0!
    assert res.positions.iloc[20] == 0.0
    assert res.gross_returns.iloc[20] == pytest.approx(0.0, abs=1e-12)
    # Position on day 21 is 1, when price stayed flat (150 -> 150), so return is 0%
    assert res.positions.iloc[21] == 1.0
    assert res.equity.iloc[-1] == pytest.approx(100_000.0, abs=1e-9)


def test_future_perturbation_cannot_change_past_signals():
    """Changing future prices after day k must NEVER alter indicators or signals at <= k."""
    rng = np.random.default_rng(7)
    base_rets = rng.normal(0.0005, 0.015, 300)
    base_closes = 1000.0 * np.cumprod(1.0 + base_rets)

    perturbed_closes = base_closes.copy()
    cut = 220
    # Violently shock future prices after index `cut`
    perturbed_closes[cut + 1 :] *= 5.0

    df_a = _make_df(base_closes.tolist())
    df_b = _make_df(perturbed_closes.tolist())

    # Indicators strictly causal
    for fn, kwargs in [
        (sma, {"window": 20}),
        (ema, {"span": 20}),
        (rsi, {"period": 14}),
        (momentum_skip_recent, {"lookback_days": 63, "skip_days": 10}),
    ]:
        sa = fn(df_a["Close"], **kwargs).iloc[: cut + 1]
        sb = fn(df_b["Close"], **kwargs).iloc[: cut + 1]
        pd.testing.assert_series_equal(sa, sb, check_names=False)

    # Strategies strictly causal
    for strat in [
        MovingAverageCrossoverStrategy(fast=10, slow=30),
        RSIMeanReversionStrategy(rsi_period=14, entry_threshold=35, exit_threshold=55, use_trend_filter=True, trend_sma=50),
        RSIMeanReversionStrategy(rsi_period=14, entry_threshold=35, exit_threshold=55, use_trend_filter=False),
    ]:
        sig_a = strat.generate_signals(df_a).iloc[: cut + 1]
        sig_b = strat.generate_signals(df_b).iloc[: cut + 1]
        pd.testing.assert_series_equal(sig_a, sig_b)


def test_shift_zero_is_rejected():
    """Backtest engine must refuse shift_days < 1."""
    df = _make_df([100.0, 101.0, 102.0])
    sig = pd.Series([0, 1, 1], index=df.index)
    zero_costs = CostRates(0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="shift_days"):
        run_single_asset_backtest(df, sig, cost_rates=zero_costs, shift_days=0)


def test_cross_sectional_momentum_cannot_peek_same_day():
    """Rebalance signal computed on month-end t takes effect on t+1, never day t."""
    dates = pd.bdate_range("2020-01-01", "2021-03-31")
    n = len(dates)
    close_a = pd.Series(np.linspace(100, 200, n), index=dates)
    close_b = pd.Series(np.linspace(100, 105, n), index=dates)
    # Massive shock on asset B on one day right at month end
    months = pd.Series(dates.to_period("M"), index=dates)
    month_ends = dates[months != months.shift(-1)]
    shock_dt = month_ends[8]
    close_b.loc[shock_dt:] = close_b.loc[shock_dt:] * 3.0

    mat = pd.DataFrame({"A": close_a, "B": close_b})
    strat = CrossSectionalMomentumStrategy(lookback_months=6, skip_months=1, top_n=1)
    w = strat.generate_weights(mat)

    zero_costs = CostRates(0.0, 0.0, 0.0)
    res = run_portfolio_backtest(mat, w, cost_rates=zero_costs)
    # On shock_dt itself, weights MUST equal prior day's raw weights, NOT shock_dt's raw weights
    idx_pos = mat.index.get_loc(shock_dt)
    pd.testing.assert_series_equal(
        res.positions.iloc[idx_pos],
        w.iloc[idx_pos - 1],
        check_names=False,
    )
    # Verify weights ONLY change on month-end signal rows (monthly rebalance, never daily!)
    changed_rows = w.diff().abs().sum(axis=1) > 1e-12
    assert set(w.index[changed_rows]).issubset(set(month_ends))
    # And no leverage ever
    assert (res.positions.sum(axis=1) <= 1.0 + 1e-12).all()
