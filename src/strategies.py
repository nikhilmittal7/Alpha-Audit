"""Rule-based long-only trading strategies.

Every strategy outputs RAW signals computed at day t's close (0 = cash, 1 = long,
or target portfolio weights summing to <= 1.0 for cross-sectional strategies).
The backtest engine ALWAYS shifts signals forward by 1 trading day before applying
returns to prevent look-ahead bias.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd

from src.indicators import momentum_skip_recent, rsi, sma


class BaseSingleAssetStrategy(ABC):
    """Abstract base class for single-asset long-only strategies."""

    name: str

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Return a 0/1 integer Series aligned to df.index, computed on day t close."""


class BuyAndHoldStrategy(BaseSingleAssetStrategy):
    """Always-long benchmark strategy."""

    def __init__(self, name: str = "Buy & Hold (Nifty 50)") -> None:
        self.name = name

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        sig = pd.Series(1, index=df.index, dtype=int, name=self.name)
        return sig


class MovingAverageCrossoverStrategy(BaseSingleAssetStrategy):
    """Long when fast SMA > slow SMA, else cash (long-only, no leverage)."""

    def __init__(
        self,
        fast: int = 50,
        slow: int = 200,
        name: str | None = None,
    ) -> None:
        if fast >= slow:
            raise ValueError(f"fast ({fast}) must be < slow ({slow})")
        self.fast = int(fast)
        self.slow = int(slow)
        self.name = name or f"MA Crossover ({self.fast}/{self.slow})"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        close = df["Close"]
        fast_ma = sma(close, self.fast)
        slow_ma = sma(close, self.slow)
        raw = (fast_ma > slow_ma).astype(int)
        # Ensure flat before both SMAs are defined
        raw = raw.where(fast_ma.notna() & slow_ma.notna(), 0)
        raw.name = self.name
        return raw.astype(int)


class RSIMeanReversionStrategy(BaseSingleAssetStrategy):
    """RSI(14) mean reversion with optional trend filter and time stop.

    Rules (evaluated on day t close):
    - Entry (when flat): RSI < entry_threshold AND (Close > SMA(trend_sma) if use_trend_filter)
    - Exit (when long):  RSI > exit_threshold OR bars_held >= max_hold_days
    """

    def __init__(
        self,
        rsi_period: int = 14,
        entry_threshold: float = 30.0,
        exit_threshold: float = 55.0,
        trend_sma: int = 200,
        max_hold_days: int = 20,
        use_trend_filter: bool = True,
        name: str | None = None,
    ) -> None:
        if entry_threshold >= exit_threshold:
            raise ValueError(
                f"entry_threshold ({entry_threshold}) must be < exit_threshold ({exit_threshold})"
            )
        self.rsi_period = int(rsi_period)
        self.entry_threshold = float(entry_threshold)
        self.exit_threshold = float(exit_threshold)
        self.trend_sma = int(trend_sma)
        self.max_hold_days = int(max_hold_days)
        self.use_trend_filter = bool(use_trend_filter)
        if name is None:
            tag = "Filtered" if self.use_trend_filter else "Unfiltered"
            self.name = f"RSI Mean Rev ({tag})"
        else:
            self.name = name

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        close = df["Close"]
        rsi_vals = rsi(close, self.rsi_period).to_numpy()
        close_vals = close.to_numpy()
        if self.use_trend_filter:
            trend_vals = sma(close, self.trend_sma).to_numpy()
        else:
            trend_vals = np.full(len(close_vals), -np.inf)

        n = len(close_vals)
        signals = np.zeros(n, dtype=int)
        in_pos = 0
        days_held = 0

        for i in range(n):
            r = rsi_vals[i]
            c = close_vals[i]
            tr = trend_vals[i]

            if np.isnan(r) or np.isnan(c) or (self.use_trend_filter and np.isnan(tr)):
                signals[i] = 0
                in_pos = 0
                days_held = 0
                continue

            if in_pos == 0:
                trend_ok = (not self.use_trend_filter) or (c > tr)
                if r < self.entry_threshold and trend_ok:
                    in_pos = 1
                    days_held = 1  # will be held starting t+1
            else:
                days_held += 1
                if r > self.exit_threshold or days_held > self.max_hold_days:
                    in_pos = 0
                    days_held = 0

            signals[i] = in_pos

        return pd.Series(signals, index=df.index, dtype=int, name=self.name)


class CrossSectionalMomentumStrategy:
    """Monthly-rebalanced cross-sectional momentum (long-only, equal weight).

    At the last trading day of each calendar month t:
    - Rank stocks by `lookback_months`-month return skipping the most recent
      `skip_months` month(s): Close[t - skip_days] / Close[t - lookback_days] - 1.
    - Select top `top_n` stocks with valid (non-NaN) momentum scores and equal-weight them.
      (Optional safety: only hold stocks with positive momentum; here we keep pure
      relative top-N as requested, always fully invested once warmup completes.)
    - Carry weights forward until next month-end rebalance signal.
    - Backtest engine shifts weights by 1 trading day (executed next trading day).
    """

    def __init__(
        self,
        lookback_months: int = 6,
        skip_months: int = 1,
        top_n: int = 2,
        name: str | None = None,
    ) -> None:
        if lookback_months <= skip_months:
            raise ValueError("lookback_months must be > skip_months")
        self.lookback_months = int(lookback_months)
        self.skip_months = int(skip_months)
        self.top_n = int(top_n)
        self.name = name or f"Momentum Top-{self.top_n} ({self.lookback_months}M-{self.skip_months}M)"

    def generate_weights(self, close_matrix: pd.DataFrame) -> pd.DataFrame:
        """Return target weights DataFrame (sum <= 1.0), signaled on day t close."""
        lookback_days = self.lookback_months * 21
        skip_days = self.skip_months * 21

        mom = close_matrix.apply(
            lambda col: momentum_skip_recent(col, lookback_days=lookback_days, skip_days=skip_days)
        )

        # Identify last trading day of each calendar month present in the data.
        # Wrap in pd.Series so .shift(-1) shifts rows, NOT PeriodIndex calendar periods!
        months = pd.Series(close_matrix.index.to_period("M"), index=close_matrix.index)
        is_month_end = months != months.shift(-1)
        # Do not treat the very last row of an incomplete dataset as a forced signal;
        # shifting positions by 1 ensures the final bar's signal is never traded anyway.

        weights = pd.DataFrame(np.nan, index=close_matrix.index, columns=close_matrix.columns)

        for dt in close_matrix.index[is_month_end]:
            scores = mom.loc[dt].dropna()
            if len(scores) < self.top_n:
                weights.loc[dt] = 0.0
                continue
            top_assets = scores.sort_values(ascending=False).iloc[: self.top_n].index
            w_row = pd.Series(0.0, index=close_matrix.columns)
            w_row.loc[top_assets] = 1.0 / self.top_n
            weights.loc[dt] = w_row

        weights = weights.ffill().fillna(0.0)
        return weights


def build_default_strategies(config: dict[str, Any]) -> dict[str, Any]:
    """Instantiate all default strategies from config.yaml."""
    sc = config["strategies"]
    return {
        "benchmark": BuyAndHoldStrategy("Buy & Hold (Nifty 50)"),
        "ma_50_200": MovingAverageCrossoverStrategy(
            fast=sc["ma_50_200"]["fast"],
            slow=sc["ma_50_200"]["slow"],
            name="MA Crossover (50/200)",
        ),
        "ma_20_50": MovingAverageCrossoverStrategy(
            fast=sc["ma_20_50"]["fast"],
            slow=sc["ma_20_50"]["slow"],
            name="MA Crossover (20/50)",
        ),
        "rsi_filtered": RSIMeanReversionStrategy(
            **sc["rsi_filtered"],
            name="RSI Mean Rev (Filtered)",
        ),
        "rsi_unfiltered": RSIMeanReversionStrategy(
            **sc["rsi_unfiltered"],
            name="RSI Mean Rev (Unfiltered)",
        ),
        "momentum": CrossSectionalMomentumStrategy(
            **sc["momentum"],
            name=f"Momentum Top-{sc['momentum']['top_n']} (6M-1M)",
        ),
    }
