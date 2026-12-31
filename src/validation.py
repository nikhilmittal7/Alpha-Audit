"""Validation & robustness suite:
1. Train/test split evaluation (select params on train only, report on test)
2. Rolling walk-forward optimization (3Y train, 1Y test, stitched OOS curve)
3. Parameter sensitivity grids (MA fast/slow, RSI entry/exit)
4. Exposure-matched random-entry / block-shuffled Monte Carlo baseline (1,000 runs)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.backtest import (
    BacktestResult,
    CostRates,
    run_single_asset_backtest,
    slice_backtest_result,
)
from src.metrics import compute_metrics, compute_metrics_from_series
from src.strategies import (
    MovingAverageCrossoverStrategy,
    RSIMeanReversionStrategy,
)


def ma_parameter_grid(
    df: pd.DataFrame,
    fast_list: list[int],
    slow_list: list[int],
    cost_rates: CostRates,
    risk_free_rate: float,
    trading_days_per_year: int = 252,
    initial_capital: float = 1_000_000.0,
    eval_start: str | None = None,
    eval_end: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute Sharpe and CAGR grids across (fast, slow) MA crossover parameters.

    Runs signals on the full df (so slow SMA warmup doesn't starve eval_start),
    then slices metrics strictly to [eval_start, eval_end] — e.g. train period only!
    """
    sharpe_mat = pd.DataFrame(index=fast_list, columns=slow_list, dtype=float)
    cagr_mat = pd.DataFrame(index=fast_list, columns=slow_list, dtype=float)

    best_sharpe = -np.inf
    best_params: dict[str, Any] = {}

    for fast in fast_list:
        for slow in slow_list:
            if fast >= slow:
                sharpe_mat.loc[fast, slow] = np.nan
                cagr_mat.loc[fast, slow] = np.nan
                continue
            strat = MovingAverageCrossoverStrategy(fast=fast, slow=slow)
            sig = strat.generate_signals(df)
            res = run_single_asset_backtest(
                df, sig, cost_rates=cost_rates, initial_capital=initial_capital, name=strat.name
            )
            if eval_start is not None or eval_end is not None:
                res = slice_backtest_result(res, eval_start, eval_end)
            m = compute_metrics(res, risk_free_rate, trading_days_per_year)
            sharpe_mat.loc[fast, slow] = m["sharpe"]
            cagr_mat.loc[fast, slow] = m["cagr"]
            if m["sharpe"] > best_sharpe:
                best_sharpe = m["sharpe"]
                best_params = {
                    "fast": int(fast),
                    "slow": int(slow),
                    "train_sharpe": float(m["sharpe"]),
                    "train_cagr": float(m["cagr"]),
                }

    sharpe_mat.index.name = "Fast SMA"
    sharpe_mat.columns.name = "Slow SMA"
    cagr_mat.index.name = "Fast SMA"
    cagr_mat.columns.name = "Slow SMA"
    return sharpe_mat, cagr_mat, best_params


def rsi_parameter_grid(
    df: pd.DataFrame,
    entry_list: list[float],
    exit_list: list[float],
    cost_rates: CostRates,
    risk_free_rate: float,
    use_trend_filter: bool = True,
    rsi_period: int = 14,
    trend_sma: int = 200,
    max_hold_days: int = 20,
    trading_days_per_year: int = 252,
    initial_capital: float = 1_000_000.0,
    eval_start: str | None = None,
    eval_end: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute Sharpe and CAGR grids across (entry, exit) RSI thresholds."""
    sharpe_mat = pd.DataFrame(index=entry_list, columns=exit_list, dtype=float)
    cagr_mat = pd.DataFrame(index=entry_list, columns=exit_list, dtype=float)

    best_sharpe = -np.inf
    best_params: dict[str, Any] = {}

    for ent in entry_list:
        for ext in exit_list:
            if ent >= ext:
                sharpe_mat.loc[ent, ext] = np.nan
                cagr_mat.loc[ent, ext] = np.nan
                continue
            strat = RSIMeanReversionStrategy(
                rsi_period=rsi_period,
                entry_threshold=ent,
                exit_threshold=ext,
                trend_sma=trend_sma,
                max_hold_days=max_hold_days,
                use_trend_filter=use_trend_filter,
            )
            sig = strat.generate_signals(df)
            res = run_single_asset_backtest(
                df, sig, cost_rates=cost_rates, initial_capital=initial_capital, name=strat.name
            )
            if eval_start is not None or eval_end is not None:
                res = slice_backtest_result(res, eval_start, eval_end)
            m = compute_metrics(res, risk_free_rate, trading_days_per_year)
            sharpe_mat.loc[ent, ext] = m["sharpe"]
            cagr_mat.loc[ent, ext] = m["cagr"]
            if m["sharpe"] > best_sharpe:
                best_sharpe = m["sharpe"]
                best_params = {
                    "entry_threshold": float(ent),
                    "exit_threshold": float(ext),
                    "train_sharpe": float(m["sharpe"]),
                    "train_cagr": float(m["cagr"]),
                }

    sharpe_mat.index.name = "RSI Entry (<)"
    sharpe_mat.columns.name = "RSI Exit (>)"
    cagr_mat.index.name = "RSI Entry (<)"
    cagr_mat.columns.name = "RSI Exit (>)"
    return sharpe_mat, cagr_mat, best_params


def run_walk_forward_ma(
    df: pd.DataFrame,
    fast_list: list[int],
    slow_list: list[int],
    cost_rates: CostRates,
    risk_free_rate: float,
    train_years: int = 3,
    test_years: int = 1,
    step_years: int = 1,
    trading_days_per_year: int = 252,
    initial_capital: float = 1_000_000.0,
) -> dict[str, Any]:
    """Rolling walk-forward optimization for MA Crossover.

    For each rolling window [train_start, train_end]:
      1. Optimize (fast, slow) maximizing Sharpe strictly inside train window.
      2. Apply those exact parameters out-of-sample in [test_start, test_end]
         (using prior history only for indicator warmup — zero peeking into test).
      3. Stitch consecutive out-of-sample daily return streams into one curve.
    Also tracks mean in-sample Sharpe vs stitched out-of-sample Sharpe to measure decay.
    """
    # Precompute daily net returns & Sharpe-ready series for every (fast, slow) combo once
    combo_cache: dict[tuple[int, int], BacktestResult] = {}
    for fast in fast_list:
        for slow in slow_list:
            if fast >= slow:
                continue
            strat = MovingAverageCrossoverStrategy(fast=fast, slow=slow)
            sig = strat.generate_signals(df)
            combo_cache[(fast, slow)] = run_single_asset_backtest(
                df, sig, cost_rates=cost_rates, initial_capital=initial_capital, name=strat.name
            )

    min_year = int(df.index.min().year)
    max_year = int(df.index.max().year)

    fold_rows: list[dict[str, Any]] = []
    oos_returns_parts: list[pd.Series] = []
    oos_pos_parts: list[pd.Series] = []
    oos_cost_parts: list[pd.Series] = []
    is_returns_parts: list[pd.Series] = []

    train_start_yr = min_year
    while train_start_yr + train_years <= max_year:
        train_end_yr = train_start_yr + train_years - 1
        test_start_yr = train_end_yr + 1
        test_end_yr = min(test_start_yr + test_years - 1, max_year)

        t0 = f"{train_start_yr}-01-01"
        t1 = f"{train_end_yr}-12-31"
        o0 = f"{test_start_yr}-01-01"
        o1 = f"{test_end_yr}-12-31"

        train_idx = df.index[(df.index >= t0) & (df.index <= t1)]
        test_idx = df.index[(df.index >= o0) & (df.index <= o1)]
        if len(train_idx) < 200 or len(test_idx) < 30:
            train_start_yr += step_years
            continue

        best_combo: tuple[int, int] | None = None
        best_is_sharpe = -np.inf
        best_is_cagr = 0.0

        for combo, res in combo_cache.items():
            sub_r = res.returns.loc[train_idx]
            sub_eq = initial_capital * (1.0 + sub_r).cumprod()
            m = compute_metrics_from_series(sub_r, sub_eq, risk_free_rate, trading_days_per_year)
            if m["sharpe"] > best_is_sharpe:
                best_is_sharpe = m["sharpe"]
                best_is_cagr = m["cagr"]
                best_combo = combo

        if best_combo is None:
            train_start_yr += step_years
            continue

        best_res = combo_cache[best_combo]
        # Note: charge boundary switch cost if needed? Using precomputed net returns from combo
        # is clean and conservative (includes warmup); we log the OOS slice directly.
        oos_r = best_res.returns.loc[test_idx]
        oos_eq = initial_capital * (1.0 + oos_r).cumprod()
        oos_m = compute_metrics_from_series(oos_r, oos_eq, risk_free_rate, trading_days_per_year)

        # In-sample curve for comparison (non-overlapping last year of train? Log full train Sharpe)
        is_r = best_res.returns.loc[train_idx]
        oos_returns_parts.append(oos_r)
        oos_pos_parts.append(best_res.positions.loc[test_idx])
        oos_cost_parts.append(best_res.cost_frac.loc[test_idx])
        is_returns_parts.append(is_r)

        fold_rows.append(
            {
                "train_window": f"{train_start_yr}-{train_end_yr}",
                "test_window": f"{test_start_yr}" if test_start_yr == test_end_yr else f"{test_start_yr}-{test_end_yr}",
                "selected_fast": int(best_combo[0]),
                "selected_slow": int(best_combo[1]),
                "is_sharpe": float(best_is_sharpe),
                "is_cagr": float(best_is_cagr),
                "oos_sharpe": float(oos_m["sharpe"]),
                "oos_cagr": float(oos_m["cagr"]),
                "oos_max_dd": float(oos_m["max_drawdown"]),
                "sharpe_decay": float(oos_m["sharpe"] - best_is_sharpe),
            }
        )
        train_start_yr += step_years

    folds_df = pd.DataFrame(fold_rows)
    if oos_returns_parts:
        stitched_oos_rets = pd.concat(oos_returns_parts)
        stitched_oos_rets = stitched_oos_rets[~stitched_oos_rets.index.duplicated(keep="first")].sort_index()
        stitched_oos_eq = initial_capital * (1.0 + stitched_oos_rets).cumprod()
        stitched_oos_eq.name = "Walk-Forward MA (OOS)"
        eq_anchored = pd.concat(
            [pd.Series([initial_capital], index=[stitched_oos_eq.index[0] - pd.Timedelta(days=1)]), stitched_oos_eq]
        )
        oos_summary = compute_metrics_from_series(
            stitched_oos_rets, eq_anchored, risk_free_rate, trading_days_per_year
        )
    else:
        stitched_oos_rets = pd.Series(dtype=float)
        stitched_oos_eq = pd.Series(dtype=float)
        oos_summary = {}

    # Also compute benchmark over exact stitched OOS dates
    bench_oos_rets = df["Close"].pct_change().fillna(0.0).reindex(stitched_oos_rets.index)
    # Apply 1x buy cost on day 0 of stitched window for fair comparison
    if len(bench_oos_rets) > 0:
        bench_oos_rets = bench_oos_rets.copy()
        bench_oos_rets.iloc[0] = (1.0 - cost_rates.effective_buy_rate) * (1.0 + bench_oos_rets.iloc[0]) - 1.0
        bench_oos_eq = initial_capital * (1.0 + bench_oos_rets).cumprod()
        bench_oos_eq.name = "Buy & Hold (OOS dates)"
        eq_b_anc = pd.concat(
            [pd.Series([initial_capital], index=[bench_oos_eq.index[0] - pd.Timedelta(days=1)]), bench_oos_eq]
        )
        bench_summary = compute_metrics_from_series(
            bench_oos_rets, eq_b_anc, risk_free_rate, trading_days_per_year
        )
    else:
        bench_oos_eq = pd.Series(dtype=float)
        bench_summary = {}

    # Fixed 50/200 MA over exact same OOS dates
    fixed_res = combo_cache.get((50, 200))
    if fixed_res is not None and len(stitched_oos_rets) > 0:
        fixed_oos_rets = fixed_res.returns.reindex(stitched_oos_rets.index)
        fixed_oos_eq = initial_capital * (1.0 + fixed_oos_rets).cumprod()
        fixed_oos_eq.name = "Fixed MA 50/200 (OOS dates)"
        eq_f_anc = pd.concat(
            [pd.Series([initial_capital], index=[fixed_oos_eq.index[0] - pd.Timedelta(days=1)]), fixed_oos_eq]
        )
        fixed_summary = compute_metrics_from_series(
            fixed_oos_rets, eq_f_anc, risk_free_rate, trading_days_per_year
        )
    else:
        fixed_oos_eq = pd.Series(dtype=float)
        fixed_summary = {}

    return {
        "folds": folds_df,
        "oos_returns": stitched_oos_rets,
        "oos_equity": stitched_oos_eq,
        "oos_summary": oos_summary,
        "benchmark_oos_equity": bench_oos_eq,
        "benchmark_oos_summary": bench_summary,
        "fixed_ma_oos_equity": fixed_oos_eq,
        "fixed_ma_oos_summary": fixed_summary,
        "mean_is_sharpe": float(folds_df["is_sharpe"].mean()) if not folds_df.empty else 0.0,
        "mean_oos_sharpe": float(folds_df["oos_sharpe"].mean()) if not folds_df.empty else 0.0,
    }


def monte_carlo_random_baseline(
    df: pd.DataFrame,
    strategy_result: BacktestResult,
    cost_rates: CostRates,
    risk_free_rate: float,
    n_runs: int = 1000,
    block_length: int = 20,
    seed: int = 42,
    trading_days_per_year: int = 252,
) -> dict[str, Any]:
    """Exposure-matched block-randomized signal baseline (Monte Carlo).

    Constructs `n_runs` random binary exposure sequences matching the strategy's
    target average time-in-market (`exposure`) using random contiguous blocks of
    length ~ Geometric(1/block_length) (so turnover is realistic, not daily noise),
    charges the exact same transaction costs, and compares Sharpe & CAGR against
    the real strategy.
    """
    rng = np.random.default_rng(seed)
    rets = df["Close"].pct_change().fillna(0.0).to_numpy()
    n = len(rets)

    if isinstance(strategy_result.positions, pd.DataFrame):
        pos_s = (strategy_result.positions.sum(axis=1) > 1e-8).astype(float)
    else:
        pos_s = strategy_result.positions.astype(float)
    target_exposure = float(pos_s.mean())
    buy_r = cost_rates.effective_buy_rate
    sell_r = cost_rates.effective_sell_rate
    rf_daily = risk_free_rate / float(trading_days_per_year)
    years = n / float(trading_days_per_year)

    # Use alternating on/off durations matching target exposure & block_length
    mean_on = max(float(block_length), 1.0)
    mean_off = max(mean_on * (1.0 - target_exposure) / max(target_exposure, 1e-4), 1.0)

    mc_sharpes = np.empty(n_runs, dtype=float)
    mc_cagrs = np.empty(n_runs, dtype=float)
    mc_mdds = np.empty(n_runs, dtype=float)

    for run in range(n_runs):
        sig = np.zeros(n, dtype=float)
        idx = 0
        state = 1 if rng.random() < target_exposure else 0
        while idx < n:
            mean_len = mean_on if state == 1 else mean_off
            dur = max(1, int(rng.geometric(1.0 / mean_len)))
            end = min(idx + dur, n)
            if state == 1:
                sig[idx:end] = 1.0
            idx = end
            state = 1 - state

        # Shift by 1 for consistency
        pos = np.empty(n, dtype=float)
        pos[0] = 0.0
        pos[1:] = sig[:-1]

        prev_pos = np.empty(n, dtype=float)
        prev_pos[0] = 0.0
        prev_pos[1:] = pos[:-1]

        delta = pos - prev_pos
        buy_t = np.maximum(delta, 0.0)
        sell_t = np.maximum(-delta, 0.0)
        cost = buy_t * buy_r + sell_t * sell_r

        strat_r = (1.0 - cost) * (1.0 + pos * rets) - 1.0
        comp = np.prod(1.0 + strat_r)
        cagr = comp ** (1.0 / years) - 1.0 if comp > 0 else -1.0
        std_d = np.std(strat_r, ddof=1)
        excess_m = np.mean(strat_r - rf_daily)
        sharpe = (excess_m / std_d * np.sqrt(trading_days_per_year)) if std_d > 0 else 0.0

        eq = np.cumprod(1.0 + strat_r)
        peak = np.maximum.accumulate(eq)
        mdd = np.min(eq / peak - 1.0)

        mc_sharpes[run] = sharpe
        mc_cagrs[run] = cagr
        mc_mdds[run] = mdd

    actual_metrics = compute_metrics(strategy_result, risk_free_rate, trading_days_per_year)
    actual_sharpe = actual_metrics["sharpe"]
    actual_cagr = actual_metrics["cagr"]

    pct_beat_sharpe = float(np.mean(actual_sharpe > mc_sharpes))
    pct_beat_cagr = float(np.mean(actual_cagr > mc_cagrs))
    p_value_sharpe = float(np.mean(mc_sharpes >= actual_sharpe))

    return {
        "strategy_name": strategy_result.name,
        "target_exposure": target_exposure,
        "n_runs": n_runs,
        "actual_sharpe": actual_sharpe,
        "actual_cagr": actual_cagr,
        "actual_max_dd": actual_metrics["max_drawdown"],
        "mc_sharpes": mc_sharpes,
        "mc_cagrs": mc_cagrs,
        "mc_mdds": mc_mdds,
        "mc_mean_sharpe": float(np.mean(mc_sharpes)),
        "mc_std_sharpe": float(np.std(mc_sharpes, ddof=1)),
        "mc_median_sharpe": float(np.median(mc_sharpes)),
        "mc_p5_sharpe": float(np.percentile(mc_sharpes, 5)),
        "mc_p95_sharpe": float(np.percentile(mc_sharpes, 95)),
        "percentile_rank_sharpe": pct_beat_sharpe * 100.0,
        "percentile_rank_cagr": pct_beat_cagr * 100.0,
        "p_value_sharpe": p_value_sharpe,
    }
