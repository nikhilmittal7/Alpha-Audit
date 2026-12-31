"""One-command reproducible runner for the complete NSE honest backtest pipeline.

Usage:
    python run_all.py
    python run_all.py --refresh-data   # Force re-download from yfinance

Educational research project, not investment advice.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.analysis import (
    annual_returns_table,
    classify_market_regimes,
    cost_sensitivity_analysis,
    regime_performance_table,
    rolling_sharpe,
    whipsaw_analysis,
    worst_drawdown_summary,
)
from src.backtest import (
    compute_cost_rates,
    run_portfolio_backtest,
    run_single_asset_backtest,
    slice_backtest_result,
)
from src.data_loader import load_all_data
from src.metrics import compute_metrics, format_metrics_table_markdown
from src.plots import (
    plot_annual_returns,
    plot_cost_sensitivity,
    plot_drawdowns,
    plot_equity_curves,
    plot_monte_carlo,
    plot_regime_performance,
    plot_rolling_sharpe,
    plot_sensitivity_heatmaps,
    plot_trade_signals_example,
    plot_walk_forward,
)
from src.strategies import (
    MovingAverageCrossoverStrategy,
    RSIMeanReversionStrategy,
    build_default_strategies,
)
from src.validation import (
    ma_parameter_grid,
    monte_carlo_random_baseline,
    rsi_parameter_grid,
    run_walk_forward_ma,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_all")


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars to JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, (np.ndarray,)):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    return obj


def _evaluate_period(
    results: dict[str, Any],
    start_date: str | None,
    end_date: str | None,
    rf: float,
    tdpy: int,
) -> pd.DataFrame:
    rows = []
    for key, res in results.items():
        sub = res if (start_date is None and end_date is None) else slice_backtest_result(res, start_date, end_date)
        rows.append(compute_metrics(sub, risk_free_rate=rf, trading_days_per_year=tdpy))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full NSE honest backtest pipeline.")
    parser.add_argument("--refresh-data", action="store_true", help="Ignore raw CSV cache and re-download.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    with open(project_root / "config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.refresh_data:
        config["data"]["use_cache"] = False

    tables_dir = project_root / config["outputs"]["tables_dir"]
    figures_dir = project_root / config["outputs"]["figures_dir"]
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    rf = float(config["risk_free_rate"])
    tdpy = int(config["trading_days_per_year"])
    init_cap = float(config["project"]["initial_capital"])
    seed = int(config["project"]["random_seed"])
    costs_cfg = config["costs"]
    rates_1x = compute_cost_rates(costs_cfg, multiplier=1.0)

    logger.info(
        "Cost model (1x placeholder): Buy=%.4f%%, Sell=%.4f%%, Round-trip=%.4f%%",
        rates_1x.effective_buy_rate * 100,
        rates_1x.effective_sell_rate * 100,
        rates_1x.round_trip_rate * 100,
    )

    # 1. Load & validate data
    data_bundle = load_all_data(config, project_root)
    bench_df = data_bundle["benchmark"]
    close_mat = data_bundle["close_matrix"]
    logger.info(
        "Benchmark %s: %d clean rows (%s -> %s)",
        config["data"]["benchmark_ticker"],
        len(bench_df),
        bench_df.index.min().strftime("%Y-%m-%d"),
        bench_df.index.max().strftime("%Y-%m-%d"),
    )

    # 2. Build strategies & generate RAW signals (computed at day t close)
    strats = build_default_strategies(config)
    raw_signals: dict[str, pd.Series | pd.DataFrame] = {}
    results: dict[str, Any] = {}

    for key in ["benchmark", "ma_50_200", "ma_20_50", "rsi_filtered", "rsi_unfiltered"]:
        s = strats[key]
        sig = s.generate_signals(bench_df)
        raw_signals[s.name] = sig
        res = run_single_asset_backtest(
            bench_df,
            sig,
            cost_rates=rates_1x,
            initial_capital=init_cap,
            name=s.name,
            shift_days=1,
            charge_initial_entry=True,
        )
        results[key] = res
        # Save trade log CSV (especially useful for TradingView comparison!)
        res.trades.to_csv(tables_dir / f"trades_{key}.csv", index=False)

    # Cross-sectional momentum strategy across configured NSE large caps
    mom_strat = strats["momentum"]
    mom_weights = mom_strat.generate_weights(close_mat)
    raw_signals[mom_strat.name] = mom_weights
    mom_res = run_portfolio_backtest(
        close_mat,
        mom_weights,
        cost_rates=rates_1x,
        initial_capital=init_cap,
        name=mom_strat.name,
        shift_days=1,
    )
    results["momentum"] = mom_res
    mom_res.trades.to_csv(tables_dir / "trades_momentum.csv", index=False)

    # Save daily equity curves CSV
    eq_df = pd.DataFrame({res.name: res.equity for res in results.values()})
    eq_df.to_csv(tables_dir / "equity_curves.csv")

    # 3. Full / Train / Test metrics tables (1x costs)
    split_cfg = config["split"]
    metrics_full = _evaluate_period(results, None, None, rf, tdpy)
    metrics_train = _evaluate_period(results, split_cfg["train_start"], split_cfg["train_end"], rf, tdpy)
    metrics_test = _evaluate_period(results, split_cfg["test_start"], split_cfg["test_end"], rf, tdpy)

    for label, df_m in [("full", metrics_full), ("train", metrics_train), ("test", metrics_test)]:
        df_m.to_csv(tables_dir / f"metrics_{label}.csv", index=False)
        md_text = format_metrics_table_markdown(df_m)
        (tables_dir / f"metrics_{label}.md").write_text(md_text, encoding="utf-8")

    logger.info("\n=== FULL PERIOD METRICS (1x Costs) ===\n%s", format_metrics_table_markdown(metrics_full))
    logger.info("\n=== TEST PERIOD METRICS (2020+, 1x Costs) ===\n%s", format_metrics_table_markdown(metrics_test))

    # Sanity check: flag any unexpectedly huge Sharpe
    for _, row in metrics_full.iterrows():
        if row["sharpe"] > 2.0:
            logger.warning(
                "PLAUSIBILITY ALERT: %s has full-period Sharpe=%.2f > 2.0 — inspect for bugs/bias!",
                row["strategy"],
                row["sharpe"],
            )

    # 4. Train-only parameter selection & sensitivity grids (2012-2019 ONLY)
    val_cfg = config["validation"]
    ma_sharpe_train, ma_cagr_train, best_ma_train = ma_parameter_grid(
        bench_df,
        fast_list=val_cfg["ma_grid"]["fast"],
        slow_list=val_cfg["ma_grid"]["slow"],
        cost_rates=rates_1x,
        risk_free_rate=rf,
        trading_days_per_year=tdpy,
        initial_capital=init_cap,
        eval_start=split_cfg["train_start"],
        eval_end=split_cfg["train_end"],
    )
    ma_sharpe_train.to_csv(tables_dir / "ma_sensitivity_sharpe_train.csv")
    ma_cagr_train.to_csv(tables_dir / "ma_sensitivity_cagr_train.csv")

    # Evaluate train-selected MA params strictly out-of-sample on test
    sel_ma_strat = MovingAverageCrossoverStrategy(fast=best_ma_train["fast"], slow=best_ma_train["slow"])
    sel_ma_res = run_single_asset_backtest(
        bench_df, sel_ma_strat.generate_signals(bench_df), rates_1x, init_cap, name=f"Train-Selected MA ({best_ma_train['fast']}/{best_ma_train['slow']})"
    )
    sel_ma_test_m = compute_metrics(slice_backtest_result(sel_ma_res, split_cfg["test_start"], split_cfg["test_end"]), rf, tdpy)

    rsi_sharpe_train, rsi_cagr_train, best_rsi_train = rsi_parameter_grid(
        bench_df,
        entry_list=val_cfg["rsi_grid"]["entry"],
        exit_list=val_cfg["rsi_grid"]["exit"],
        cost_rates=rates_1x,
        risk_free_rate=rf,
        use_trend_filter=True,
        rsi_period=config["strategies"]["rsi_filtered"]["rsi_period"],
        trend_sma=config["strategies"]["rsi_filtered"]["trend_sma"],
        max_hold_days=config["strategies"]["rsi_filtered"]["max_hold_days"],
        trading_days_per_year=tdpy,
        initial_capital=init_cap,
        eval_start=split_cfg["train_start"],
        eval_end=split_cfg["train_end"],
    )
    rsi_sharpe_train.to_csv(tables_dir / "rsi_sensitivity_sharpe_train.csv")
    rsi_cagr_train.to_csv(tables_dir / "rsi_sensitivity_cagr_train.csv")

    sel_rsi_strat = RSIMeanReversionStrategy(
        rsi_period=config["strategies"]["rsi_filtered"]["rsi_period"],
        entry_threshold=best_rsi_train["entry_threshold"],
        exit_threshold=best_rsi_train["exit_threshold"],
        trend_sma=config["strategies"]["rsi_filtered"]["trend_sma"],
        max_hold_days=config["strategies"]["rsi_filtered"]["max_hold_days"],
        use_trend_filter=True,
    )
    sel_rsi_res = run_single_asset_backtest(
        bench_df,
        sel_rsi_strat.generate_signals(bench_df),
        rates_1x,
        init_cap,
        name=f"Train-Selected RSI ({int(best_rsi_train['entry_threshold'])}/{int(best_rsi_train['exit_threshold'])})",
    )
    sel_rsi_test_m = compute_metrics(slice_backtest_result(sel_rsi_res, split_cfg["test_start"], split_cfg["test_end"]), rf, tdpy)

    # 5. Walk-Forward Optimization (MA Crossover, 3Y train -> 1Y test)
    wf_cfg = val_cfg["walk_forward"]
    logger.info("Running rolling walk-forward (%dY train / %dY test)...", wf_cfg["train_years"], wf_cfg["test_years"])
    wf_out = run_walk_forward_ma(
        bench_df,
        fast_list=val_cfg["ma_grid"]["fast"],
        slow_list=val_cfg["ma_grid"]["slow"],
        cost_rates=rates_1x,
        risk_free_rate=rf,
        train_years=wf_cfg["train_years"],
        test_years=wf_cfg["test_years"],
        step_years=wf_cfg["step_years"],
        trading_days_per_year=tdpy,
        initial_capital=init_cap,
    )
    wf_out["folds"].to_csv(tables_dir / "walk_forward_folds.csv", index=False)

    # 6. Cost sensitivity (0x, 1x, 2x, 3x)
    logger.info("Running cost sensitivity across multipliers %s...", costs_cfg["cost_multipliers"])
    cost_df = cost_sensitivity_analysis(
        bench_df,
        close_mat,
        raw_signals,
        costs_cfg,
        multipliers=costs_cfg["cost_multipliers"],
        risk_free_rate=rf,
        initial_capital=init_cap,
        trading_days_per_year=tdpy,
    )
    cost_df.to_csv(tables_dir / "cost_sensitivity.csv", index=False)

    # 7. Annual returns, objective regimes, whipsaws, worst drawdowns, rolling Sharpe
    ann_df = annual_returns_table(results)
    ann_df.to_csv(tables_dir / "annual_returns.csv")

    regimes = classify_market_regimes(bench_df, **config["regime"])
    regime_counts = regimes.value_counts().to_dict()
    reg_df = regime_performance_table(results, regimes, trading_days_per_year=tdpy, risk_free_rate=rf)
    reg_df.to_csv(tables_dir / "regime_performance.csv", index=False)

    whipsaws = [
        whipsaw_analysis(results["ma_50_200"], regimes, short_hold_days=25),
        whipsaw_analysis(results["ma_20_50"], regimes, short_hold_days=25),
    ]
    pd.DataFrame(whipsaws).to_csv(tables_dir / "whipsaw_analysis.csv", index=False)

    dd_summary = worst_drawdown_summary(results)
    dd_summary.to_csv(tables_dir / "worst_drawdowns.csv", index=False)

    roll_s = {
        res.name: rolling_sharpe(res.returns, window=252, risk_free_rate=rf, trading_days_per_year=tdpy)
        for key, res in results.items()
        if key in ["benchmark", "ma_50_200", "rsi_filtered", "momentum"]
    }

    # 8. Monte Carlo exposure-matched random baseline (1,000 runs)
    mc_cfg = val_cfg["monte_carlo"]
    logger.info("Running Monte Carlo baseline (%d runs each)...", mc_cfg["n_runs"])
    mc_ma50 = monte_carlo_random_baseline(
        bench_df, results["ma_50_200"], rates_1x, rf,
        n_runs=mc_cfg["n_runs"], block_length=60, seed=seed, trading_days_per_year=tdpy
    )
    mc_rsi = monte_carlo_random_baseline(
        bench_df, results["rsi_filtered"], rates_1x, rf,
        n_runs=mc_cfg["n_runs"], block_length=15, seed=seed + 1, trading_days_per_year=tdpy
    )
    mc_summary = [
        {k: v for k, v in mc.items() if not isinstance(v, np.ndarray)}
        for mc in [mc_ma50, mc_rsi]
    ]
    pd.DataFrame(mc_summary).to_csv(tables_dir / "monte_carlo_summary.csv", index=False)

    # 9. Generate all charts
    logger.info("Generating PNG charts in %s...", figures_dir)
    plot_equity_curves(results, figures_dir, train_end=split_cfg["train_end"], log_scale=False, filename="01_equity_curves.png")
    plot_equity_curves(results, figures_dir, train_end=split_cfg["train_end"], log_scale=True, filename="01b_equity_curves_log.png", title="Equity Curves vs Benchmark — Log Scale (Net of Costs)")
    plot_drawdowns(results, figures_dir, train_end=split_cfg["train_end"])
    plot_trade_signals_example(bench_df, results["ma_50_200"], results["rsi_filtered"], figures_dir, start="2019-06-01", end="2022-12-31")
    plot_annual_returns(ann_df, figures_dir)
    plot_sensitivity_heatmaps(ma_sharpe_train, ma_cagr_train, rsi_sharpe_train, rsi_cagr_train, figures_dir)
    plot_cost_sensitivity(cost_df, figures_dir)
    plot_walk_forward(wf_out, figures_dir)
    plot_rolling_sharpe(roll_s, figures_dir)
    plot_monte_carlo([mc_ma50, mc_rsi], figures_dir)
    plot_regime_performance(reg_df, figures_dir)

    # 10. Save master JSON summary (strictly generated from live run)
    summary = {
        "data_bounds": {
            "start": bench_df.index.min().strftime("%Y-%m-%d"),
            "end": bench_df.index.max().strftime("%Y-%m-%d"),
            "benchmark_rows": int(len(bench_df)),
            "benchmark_ticker": config["data"]["benchmark_ticker"],
            "stock_tickers": list(config["data"]["stock_tickers"]),
        },
        "cost_model_1x": {
            "buy_rate_pct": rates_1x.effective_buy_rate * 100.0,
            "sell_rate_pct": rates_1x.effective_sell_rate * 100.0,
            "round_trip_pct": rates_1x.round_trip_rate * 100.0,
        },
        "risk_free_rate_pct": rf * 100.0,
        "train_selected_ma": {
            "selection": best_ma_train,
            "oos_test_metrics": sel_ma_test_m,
        },
        "train_selected_rsi": {
            "selection": best_rsi_train,
            "oos_test_metrics": sel_rsi_test_m,
        },
        "walk_forward": {
            "mean_is_sharpe": wf_out["mean_is_sharpe"],
            "mean_oos_sharpe": wf_out["mean_oos_sharpe"],
            "oos_summary": wf_out["oos_summary"],
            "benchmark_oos_summary": wf_out["benchmark_oos_summary"],
            "fixed_ma_oos_summary": wf_out["fixed_ma_oos_summary"],
            "n_folds": int(len(wf_out["folds"])),
        },
        "regime_day_counts": regime_counts,
        "whipsaws": whipsaws,
        "monte_carlo": mc_summary,
        "full_metrics": metrics_full.to_dict(orient="records"),
        "train_metrics": metrics_train.to_dict(orient="records"),
        "test_metrics": metrics_test.to_dict(orient="records"),
    }
    with open(tables_dir / "summary_results.json", "w", encoding="utf-8") as f:
        json.dump(_json_safe(summary), f, indent=2)

    logger.info("Pipeline completed cleanly! Outputs saved to %s and %s", tables_dir, figures_dir)


if __name__ == "__main__":
    main()
