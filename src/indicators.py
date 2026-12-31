"""Technical indicators implemented from scratch with pandas/numpy.

All indicators are strictly causal (backward-looking): the value at index t
depends only on prices at indices <= t. No look-ahead bias.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple Moving Average over `window` periods."""
    if window <= 0:
        raise ValueError(f"SMA window must be positive, got {window}")
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential Moving Average with `span` periods (adjust=False, causal)."""
    if span <= 0:
        raise ValueError(f"EMA span must be positive, got {span}")
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index (RSI) implemented from scratch.

    Uses Wilder's smoothing (alpha = 1 / period, adjust=False) matching
    TradingView's `ta.rsi()` convention.
    """
    if period <= 0:
        raise ValueError(f"RSI period must be positive, got {period}")
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # Handle edge cases: pure gains -> 100, pure losses -> 0, flat -> 50
    out = out.where(~((avg_loss == 0.0) & (avg_gain > 0.0)), 100.0)
    out = out.where(~((avg_gain == 0.0) & (avg_loss > 0.0)), 0.0)
    out = out.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    out.iloc[:period] = np.nan
    return out


def bollinger_bands(
    series: pd.Series,
    window: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """Bollinger Bands (middle SMA, upper band, lower band, %B, bandwidth)."""
    if window <= 0:
        raise ValueError(f"Bollinger window must be positive, got {window}")
    mid = sma(series, window)
    std = series.rolling(window=window, min_periods=window).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    band_width = (upper - lower) / mid.replace(0.0, np.nan)
    pct_b = (series - lower) / (upper - lower).replace(0.0, np.nan)
    return pd.DataFrame(
        {
            "bb_mid": mid,
            "bb_upper": upper,
            "bb_lower": lower,
            "bb_width": band_width,
            "bb_pct_b": pct_b,
        },
        index=series.index,
    )


def roc(series: pd.Series, period: int = 126) -> pd.Series:
    """Rate of Change (momentum) over `period` trading days as a decimal return."""
    if period <= 0:
        raise ValueError(f"ROC period must be positive, got {period}")
    return series.pct_change(periods=period)


def momentum_skip_recent(
    series: pd.Series,
    lookback_days: int = 126,
    skip_days: int = 21,
) -> pd.Series:
    """Classic Jegadeesh-Titman momentum: return from t-lookback to t-skip.

    Strictly causal: at day t, uses Close[t - skip_days] / Close[t - lookback_days] - 1.
    Skipping the most recent month avoids short-term reversal effects.
    """
    if lookback_days <= skip_days:
        raise ValueError("lookback_days must be greater than skip_days")
    if skip_days < 0:
        raise ValueError("skip_days must be >= 0")
    end_px = series.shift(skip_days)
    start_px = series.shift(lookback_days)
    return (end_px / start_px) - 1.0
