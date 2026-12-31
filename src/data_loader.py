"""Data downloading, caching, validation, and preprocessing for NSE data.

Uses yfinance (free data source) with auto-adjusted OHLCV prices, caches raw
downloads to data/raw/, handles download failures gracefully, and runs data
quality checks (missing values, duplicate dates, >20% daily return outliers,
zero-volume days).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def _sanitize_ticker(ticker: str) -> str:
    """Convert ticker symbol to a safe filename stem."""
    return ticker.replace("^", "IDX_").replace(".", "_").replace("/", "_")


def _flatten_yf_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance output columns across yfinance versions."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out.columns = [str(c).strip().title() for c in out.columns]
    # Keep standard OHLCV columns where available
    wanted = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in out.columns]
    out = out[wanted]
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out.index.name = "Date"
    return out


def download_ticker(
    ticker: str,
    start_date: str,
    end_date: str | None,
    raw_dir: Path,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Download auto-adjusted OHLCV data for a single ticker, with local CSV cache.

    Returns (dataframe, source_status) where source_status is 'downloaded' or 'cache'.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path = raw_dir / f"{_sanitize_ticker(ticker)}.csv"

    if use_cache and cache_path.exists():
        try:
            df = pd.read_csv(cache_path, parse_dates=["Date"], index_col="Date")
            if not df.empty:
                logger.info("Loaded %s from cache (%d rows)", ticker, len(df))
                return df, "cache"
        except Exception as exc:
            logger.warning("Failed reading cache for %s (%s); re-downloading.", ticker, exc)

    try:
        logger.info("Downloading %s (%s -> %s) via yfinance...", ticker, start_date, end_date or "latest")
        raw = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        df = _flatten_yf_columns(raw)
        if df.empty:
            raise ValueError(f"yfinance returned empty DataFrame for {ticker}")
        df.to_csv(cache_path)
        logger.info("Saved %s to %s (%d rows)", ticker, cache_path, len(df))
        return df, "downloaded"
    except Exception as exc:
        logger.error("Download failed for %s: %s", ticker, exc)
        if cache_path.exists():
            logger.warning("Falling back to stale cache for %s", ticker)
            df = pd.read_csv(cache_path, parse_dates=["Date"], index_col="Date")
            return df, "cache_fallback"
        raise RuntimeError(
            f"Unable to download {ticker} and no local cache exists at {cache_path}."
        ) from exc


def validate_ohlcv(
    df: pd.DataFrame,
    ticker: str,
    outlier_threshold: float = 0.20,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and minimally clean a single OHLCV DataFrame.

    Checks performed:
    - Duplicate index dates (keeps last occurrence, logs count)
    - Unsorted dates (sorts ascending)
    - Missing values in OHLCV columns (reports count; drops rows with NaN Close)
    - Non-positive prices (reports and drops)
    - Zero-volume days (reports count; NOTE: ^NSEI index on Yahoo often reports 0 volume)
    - Extreme single-day return outliers (|ret| > outlier_threshold; flagged, NOT silently dropped)
    - High < Low or OHLC inconsistencies (reports count)
    """
    issues: dict[str, Any] = {"ticker": ticker}
    work = df.copy()

    # Sort index
    is_sorted = work.index.is_monotonic_increasing
    work = work.sort_index()
    issues["was_unsorted"] = bool(not is_sorted)

    # Raw row count
    issues["raw_rows"] = int(len(work))

    # Duplicates
    dup_count = int(work.index.duplicated(keep="last").sum())
    if dup_count > 0:
        work = work[~work.index.duplicated(keep="last")]
    issues["duplicate_dates_removed"] = dup_count

    # Missing values before cleaning
    na_by_col = {col: int(work[col].isna().sum()) for col in work.columns}
    issues["missing_values_before"] = na_by_col
    issues["total_missing_before"] = int(sum(na_by_col.values()))

    # Drop rows with missing or non-positive Close
    bad_close_mask = work["Close"].isna() | (work["Close"] <= 0)
    bad_close_count = int(bad_close_mask.sum())
    if bad_close_count > 0:
        work = work.loc[~bad_close_mask]
    issues["invalid_close_rows_dropped"] = bad_close_count

    # Forward-fill isolated missing O/H/L from Close only if present
    for col in ["Open", "High", "Low"]:
        if col in work.columns:
            missing_ohl = int(work[col].isna().sum())
            if missing_ohl > 0:
                work[col] = work[col].fillna(work["Close"])

    # Fill missing Volume with NaN-safe count (do not invent fake volume)
    if "Volume" in work.columns:
        zero_vol = int((work["Volume"].fillna(0) == 0).sum())
    else:
        zero_vol = int(len(work))
    issues["zero_volume_days"] = zero_vol
    issues["zero_volume_pct"] = round(100.0 * zero_vol / max(len(work), 1), 2)

    # OHLC sanity check
    if {"Open", "High", "Low", "Close"}.issubset(work.columns):
        high_lt_low = int((work["High"] < work["Low"]).sum())
    else:
        high_lt_low = 0
    issues["high_lt_low_days"] = high_lt_low

    # Extreme return outliers (flag only — keep real market events like circuit moves/crashes)
    rets = work["Close"].pct_change().dropna()
    outliers = rets[rets.abs() > outlier_threshold]
    issues["outlier_threshold"] = outlier_threshold
    issues["outlier_count"] = int(len(outliers))
    issues["outlier_dates"] = [
        {"date": idx.strftime("%Y-%m-%d"), "return_pct": round(float(val) * 100.0, 2)}
        for idx, val in outliers.items()
    ]

    # Longest gap between consecutive trading dates (calendar days)
    if len(work) > 1:
        date_diffs = work.index.to_series().diff().dt.days.dropna()
        max_gap = int(date_diffs.max())
        max_gap_date = date_diffs.idxmax().strftime("%Y-%m-%d")
    else:
        max_gap, max_gap_date = 0, None
    issues["max_calendar_gap_days"] = max_gap
    issues["max_calendar_gap_end_date"] = max_gap_date

    # Summary bounds
    issues["clean_rows"] = int(len(work))
    issues["start_date"] = work.index.min().strftime("%Y-%m-%d") if not work.empty else None
    issues["end_date"] = work.index.max().strftime("%Y-%m-%d") if not work.empty else None
    if len(work) > 1:
        years = (work.index.max() - work.index.min()).days / 365.25
    else:
        years = 0.0
    issues["years_covered"] = round(float(years), 2)

    return work, issues


def load_all_data(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """Download, cache, validate, and save processed CSVs for benchmark & stocks.

    Returns dict with keys:
      - 'benchmark': cleaned OHLCV DataFrame for benchmark ticker
      - 'stocks': dict[ticker -> cleaned OHLCV DataFrame]
      - 'close_matrix': aligned Close price DataFrame for all stock tickers (inner date join on benchmark)
      - 'validation_report': list of per-ticker validation dicts
      - 'sources': dict[ticker -> status]
    """
    data_cfg = config["data"]
    raw_dir = project_root / data_cfg["raw_dir"]
    proc_dir = project_root / data_cfg["processed_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    bench_ticker = data_cfg["benchmark_ticker"]
    stock_tickers = list(data_cfg["stock_tickers"])
    all_tickers = [bench_ticker] + stock_tickers

    validation_report: list[dict[str, Any]] = []
    sources: dict[str, str] = {}
    cleaned: dict[str, pd.DataFrame] = {}

    for ticker in all_tickers:
        raw_df, status = download_ticker(
            ticker=ticker,
            start_date=data_cfg["start_date"],
            end_date=data_cfg.get("end_date"),
            raw_dir=raw_dir,
            use_cache=bool(data_cfg.get("use_cache", True)),
        )
        clean_df, report = validate_ohlcv(
            raw_df,
            ticker=ticker,
            outlier_threshold=float(data_cfg.get("outlier_return_threshold", 0.20)),
        )
        report["source"] = status
        sources[ticker] = status
        cleaned[ticker] = clean_df
        validation_report.append(report)

        out_path = proc_dir / f"{_sanitize_ticker(ticker)}.csv"
        clean_df.to_csv(out_path)

    benchmark_df = cleaned[bench_ticker]
    stocks_dict = {t: cleaned[t] for t in stock_tickers}

    # Build aligned close price matrix on benchmark trading calendar
    close_df = pd.DataFrame(index=benchmark_df.index)
    for t in stock_tickers:
        close_df[t] = cleaned[t]["Close"].reindex(benchmark_df.index)
    close_df.to_csv(proc_dir / "stocks_close_matrix.csv")

    # Save validation summary as JSON and CSV for notebooks & reporting
    with open(proc_dir / "data_validation_report.json", "w", encoding="utf-8") as f:
        json.dump(validation_report, f, indent=2)

    flat_rows = []
    for r in validation_report:
        flat_rows.append(
            {
                "ticker": r["ticker"],
                "source": r["source"],
                "start_date": r["start_date"],
                "end_date": r["end_date"],
                "years": r["years_covered"],
                "raw_rows": r["raw_rows"],
                "clean_rows": r["clean_rows"],
                "duplicates_removed": r["duplicate_dates_removed"],
                "missing_before": r["total_missing_before"],
                "invalid_close_dropped": r["invalid_close_rows_dropped"],
                "zero_vol_days": r["zero_volume_days"],
                "zero_vol_pct": r["zero_volume_pct"],
                "outliers_gt_20pct": r["outlier_count"],
                "max_gap_days": r["max_calendar_gap_days"],
            }
        )
    pd.DataFrame(flat_rows).to_csv(proc_dir / "data_validation_summary.csv", index=False)

    return {
        "benchmark": benchmark_df,
        "stocks": stocks_dict,
        "close_matrix": close_df,
        "validation_report": validation_report,
        "sources": sources,
    }
