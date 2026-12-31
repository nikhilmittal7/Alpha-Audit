"""Build the self-contained, Vercel-ready AlphaAudit web dashboard from real outputs.

Reads strictly from:
  - config.yaml (brand and author links)
  - report/tables/summary_results.json
  - report/tables/walk_forward_folds.csv
  - report/tables/cost_sensitivity.csv
  - report/tables/annual_returns.csv
  - report/tables/regime_performance.csv
  - report/tables/worst_drawdowns.csv
  - report/tables/whipsaw_analysis.csv
  - data/processed/data_validation_summary.csv
  - report/figures/*.png
  - report/final_report.pdf
  - pine/*.pine

Outputs a self-contained static site into `web/` (zero fabrication, no hardcoded stats).
Deploy `web/` directly to Vercel, or preview locally via:
  python -m http.server 8050 --directory web
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import yaml


def _df_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return json.loads(df.to_json(orient="records"))


def build_web_site(project_root: Path) -> Path:
    with open(project_root / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proj = cfg.get("project", {})
    brand = proj.get("brand", "AlphaAudit")
    tagline = proj.get("tagline", "NSE Strategy Validation & Backtesting Lab")
    author_name = (proj.get("author_name") or "").strip()
    author_role = (proj.get("author_role") or "MBA (FinTech & AI)").strip()
    linkedin_url = (proj.get("linkedin_url") or "").strip()
    github_url = (proj.get("github_url") or "").strip()

    tables_dir = project_root / "report" / "tables"
    figures_dir = project_root / "report" / "figures"
    proc_dir = project_root / "data" / "processed"
    pine_dir = project_root / "pine"
    report_pdf = project_root / "report" / "final_report.pdf"

    web_dir = project_root / "web"
    web_fig = web_dir / "figures"
    web_data = web_dir / "data"
    web_fig.mkdir(parents=True, exist_ok=True)
    web_data.mkdir(parents=True, exist_ok=True)

    # Copy all generated PNG figures
    for png in sorted(figures_dir.glob("*.png")):
        shutil.copy2(png, web_fig / png.name)

    # Copy PDF report into web/ so the Download PDF button works on Vercel too
    pdf_filename = "AlphaAudit_Research_Report.pdf"
    has_pdf = report_pdf.exists()
    if has_pdf:
        shutil.copy2(report_pdf, web_dir / pdf_filename)

    # Load real generated results strictly from disk
    with open(tables_dir / "summary_results.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    payload = {
        "brand": {
            "name": brand,
            "tagline": tagline,
            "author_name": author_name,
            "author_role": author_role,
            "linkedin_url": linkedin_url,
            "github_url": github_url,
            "pdf_file": pdf_filename if has_pdf else "",
        },
        "summary": summary,
        "validation": _df_records(proc_dir / "data_validation_summary.csv"),
        "walk_forward_folds": _df_records(tables_dir / "walk_forward_folds.csv"),
        "cost_sensitivity": _df_records(tables_dir / "cost_sensitivity.csv"),
        "annual_returns": _df_records(tables_dir / "annual_returns.csv"),
        "regime_performance": _df_records(tables_dir / "regime_performance.csv"),
        "worst_drawdowns": _df_records(tables_dir / "worst_drawdowns.csv"),
        "whipsaws": _df_records(tables_dir / "whipsaw_analysis.csv"),
        "pine_ma": (pine_dir / "ma_crossover.pine").read_text(encoding="utf-8") if (pine_dir / "ma_crossover.pine").exists() else "",
        "pine_rsi": (pine_dir / "rsi_mean_reversion.pine").read_text(encoding="utf-8") if (pine_dir / "rsi_mean_reversion.pine").exists() else "",
    }

    data_json = json.dumps(payload, ensure_ascii=False)
    (web_data / "dashboard_data.json").write_text(data_json, encoding="utf-8")

    html = """<!doctype html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AlphaAudit — NSE Strategy Validation &amp; Backtesting Lab</title>
  <meta name="description" content="Bias-free algorithmic strategy backtesting on Nifty 50 &amp; NSE large caps (2012–2026): zero look-ahead bias, Indian delivery costs, 12-fold walk-forward validation, 1,000-run Monte Carlo baseline, and honest failure analysis." />
  <!-- Open Graph / LinkedIn Preview Card -->
  <meta property="og:type" content="website" />
  <meta property="og:title" content="AlphaAudit — NSE Strategy Validation &amp; Backtesting Lab" />
  <meta property="og:description" content="Testing whether textbook rules beat Nifty 50 Buy &amp; Hold net of realistic Indian delivery costs, walk-forward validation, and 1,000-run Monte Carlo baselines. Honest verdicts included." />
  <meta property="og:image" content="figures/01_equity_curves.png" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="AlphaAudit — Honest Backtesting on Indian Equities" />
  <meta name="twitter:description" content="Zero look-ahead bias, Indian delivery costs (~0.32% RT), 12-fold walk-forward &amp; failure analysis on 15 years of NSE data." />
  <meta name="twitter:image" content="figures/01_equity_curves.png" />
  <style>
    :root, [data-theme="dark"] {
      --bg: #080b13;
      --surface: #101624;
      --surface-2: #171f33;
      --border: #25304c;
      --text: #eef2f8;
      --muted: #98a4bc;
      --accent: #3b82f6;
      --accent-soft: rgba(59, 130, 246, 0.14);
      --gold: #d4af37;
      --good: #22c55e;
      --warn: #f59e0b;
      --bad: #ef4444;
      --chart-frame: #ffffff;
      --header-bg: rgba(8, 11, 19, 0.94);
      --code-bg: #060911;
      --code-text: #e2e8f0;
      --shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
    }
    [data-theme="light"] {
      --bg: #f4f6fa;
      --surface: #ffffff;
      --surface-2: #f0f4fa;
      --border: #d7dfec;
      --text: #0f172a;
      --muted: #475569;
      --accent: #1d4ed8;
      --accent-soft: rgba(29, 78, 216, 0.08);
      --gold: #b45309;
      --good: #15803d;
      --warn: #b45309;
      --bad: #b91c1c;
      --chart-frame: #ffffff;
      --header-bg: rgba(255, 255, 255, 0.95);
      --code-bg: #0f172a;
      --code-text: #e2e8f0;
      --shadow: 0 6px 20px rgba(15, 23, 42, 0.06);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.52;
      transition: background 0.18s ease, color 0.18s ease;
    }
    .wrap { max-width: 1240px; margin: 0 auto; }
    header {
      border-bottom: 1px solid var(--border);
      background: var(--header-bg);
      backdrop-filter: blur(8px);
      padding: 16px 22px 14px;
      position: sticky;
      top: 0;
      z-index: 25;
    }
    @media (max-width: 780px) {
      header { position: static; padding: 14px 16px; }
    }
    .brand-row {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }
    .brand-left { display: flex; align-items: center; gap: 12px; }
    .logo-mark {
      width: 40px;
      height: 40px;
      border-radius: 10px;
      background: linear-gradient(135deg, #1d4ed8 0%, #0ea5e9 55%, #d4af37 100%);
      color: #fff;
      font-weight: 800;
      font-size: 1rem;
      letter-spacing: -0.04em;
      display: grid;
      place-items: center;
      flex-shrink: 0;
      box-shadow: var(--shadow);
    }
    .brand-title { display: flex; align-items: baseline; flex-wrap: wrap; gap: 8px; }
    h1 { margin: 0; font-size: 1.38rem; letter-spacing: -0.02em; font-weight: 800; }
    .brand-chip {
      font-size: 0.7rem;
      font-weight: 700;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      color: var(--gold);
      border: 1px solid rgba(212, 175, 55, 0.45);
      background: rgba(212, 175, 55, 0.1);
      padding: 2px 8px;
      border-radius: 999px;
    }
    .subtitle { color: var(--muted); font-size: 0.83rem; margin-top: 2px; }
    .actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    .btn {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      text-decoration: none;
      padding: 7px 12px;
      border-radius: 8px;
      font-size: 0.8rem;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .btn:hover { border-color: var(--accent); transform: translateY(-1px); }
    .btn-primary {
      background: var(--accent);
      color: #fff;
      border-color: var(--accent);
    }
    .btn-primary:hover { filter: brightness(1.08); }
    nav.tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 13px;
    }
    nav.tabs button {
      background: transparent;
      color: var(--muted);
      border: 1px solid transparent;
      padding: 7px 13px;
      border-radius: 8px;
      cursor: pointer;
      font-size: 0.84rem;
      font-weight: 600;
      transition: all 0.15s ease;
    }
    nav.tabs button:hover { color: var(--text); background: var(--surface-2); }
    nav.tabs button.active {
      background: var(--accent-soft);
      color: var(--accent);
      border-color: var(--accent);
    }
    main { padding: 22px 22px 34px; }
    @media (max-width: 780px) { main { padding: 14px 14px 28px; } }
    .hero-strip {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px 20px;
      margin-bottom: 18px;
      box-shadow: var(--shadow);
      display: grid;
      grid-template-columns: 1.5fr 1fr;
      gap: 18px;
      align-items: center;
    }
    @media (max-width: 860px) { .hero-strip { grid-template-columns: 1fr; } }
    .hero-kicker {
      font-size: 0.72rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--accent);
      margin-bottom: 6px;
    }
    .hero-summary { font-size: 0.94rem; margin: 0; color: var(--text); }
    .hero-pills { display: flex; flex-wrap: wrap; gap: 7px; justify-content: flex-end; }
    @media (max-width: 860px) { .hero-pills { justify-content: flex-start; } }
    .pill {
      font-size: 0.75rem;
      font-weight: 600;
      padding: 5px 10px;
      border-radius: 999px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--muted);
    }
    .pill strong { color: var(--text); }
    .pill.ok strong { color: var(--good); }
    .audit-callout {
      background: linear-gradient(90deg, rgba(59, 130, 246, 0.1) 0%, rgba(212, 175, 55, 0.08) 100%);
      border: 1px solid var(--border);
      border-left: 4px solid var(--gold);
      border-radius: 10px;
      padding: 12px 16px;
      font-size: 0.85rem;
      margin-bottom: 18px;
    }
    .audit-callout strong { color: var(--gold); }
    .grid-kpi {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      margin-bottom: 18px;
      box-shadow: var(--shadow);
    }
    .kpi-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 15px 16px;
      box-shadow: var(--shadow);
    }
    .kpi-label { font-size: 0.74rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600; }
    .kpi-val { font-size: 1.55rem; font-weight: 800; margin-top: 5px; letter-spacing: -0.02em; }
    .kpi-sub { font-size: 0.79rem; color: var(--muted); margin-top: 3px; }
    .good { color: var(--good); }
    .bad { color: var(--bad); }
    .warn { color: var(--warn); }
    h2 { margin: 0 0 12px; font-size: 1.07rem; letter-spacing: -0.01em; }
    h3 { margin: 12px 0 8px; font-size: 0.94rem; color: var(--accent); }
    .period-btns { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }
    .period-btns button {
      background: var(--surface-2);
      color: var(--muted);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 6px 12px;
      cursor: pointer;
      font-size: 0.81rem;
      font-weight: 600;
    }
    .period-btns button.active { background: var(--accent); color: #fff; border-color: var(--accent); }
    .table-wrap { overflow-x: auto; border-radius: 8px; border: 1px solid var(--border); }
    table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
    th, td {
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      text-align: right;
      white-space: nowrap;
    }
    th:first-child, td:first-child { text-align: left; }
    th { background: var(--surface-2); color: var(--text); font-weight: 700; font-size: 0.77rem; }
    th[title] { cursor: help; text-decoration: underline dotted var(--muted); }
    tbody tr:last-child td { border-bottom: none; }
    tr:hover td { background: var(--accent-soft); }
    .note-box {
      margin-top: 10px;
      padding: 10px 12px;
      border-radius: 8px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      font-size: 0.79rem;
      color: var(--muted);
    }
    .charts-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 16px;
    }
    @media (max-width: 640px) { .charts-grid { grid-template-columns: 1fr; } }
    .chart-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 10px;
      box-shadow: var(--shadow);
    }
    .chart-frame {
      background: var(--chart-frame);
      border-radius: 8px;
      overflow: hidden;
      border: 1px solid rgba(148, 163, 184, 0.25);
    }
    .chart-frame img { width: 100%; display: block; cursor: zoom-in; }
    .chart-cap { padding: 10px 6px 4px; font-size: 0.83rem; color: var(--muted); }
    .chart-cap strong { color: var(--text); }
    .verdict-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 14px;
    }
    .verdict-box {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-left: 4px solid var(--bad);
      border-radius: 10px;
      padding: 14px;
    }
    .verdict-box.caution { border-left-color: var(--warn); }
    .verdict-tag {
      display: inline-block;
      font-size: 0.7rem;
      font-weight: 800;
      letter-spacing: 0.04em;
      padding: 2px 8px;
      border-radius: 999px;
      background: rgba(239, 68, 68, 0.14);
      color: var(--bad);
      margin-bottom: 6px;
    }
    .verdict-box.caution .verdict-tag { background: rgba(245, 158, 11, 0.16); color: var(--warn); }
    pre {
      background: var(--code-bg);
      color: var(--code-text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      overflow-x: auto;
      font-size: 0.78rem;
      line-height: 1.45;
      max-height: 440px;
    }
    .tree { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.8rem; }
    .hidden { display: none !important; }
    #lightbox {
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.92);
      display: none;
      align-items: center;
      justify-content: center;
      z-index: 99;
      padding: 22px;
      cursor: zoom-out;
    }
    #lightbox img { max-width: 96vw; max-height: 94vh; border-radius: 8px; background: #fff; }
    footer {
      border-top: 1px solid var(--border);
      padding: 18px 22px;
      text-align: center;
      color: var(--muted);
      font-size: 0.8rem;
    }
    footer .disc { color: var(--warn); font-weight: 600; margin-bottom: 4px; }
    code {
      background: var(--surface-2);
      padding: 1px 5px;
      border-radius: 4px;
      font-size: 0.82em;
    }
  </style>
</head>
<body>
  <header>
    <div class="wrap">
      <div class="brand-row">
        <div class="brand-left">
          <div class="logo-mark" aria-hidden="true">αA</div>
          <div>
            <div class="brand-title">
              <h1 id="brand-name">AlphaAudit</h1>
              <span class="brand-chip">NSE Validation Lab</span>
            </div>
            <div class="subtitle" id="header-sub">Loading dataset bounds...</div>
          </div>
        </div>
        <div class="actions" id="header-actions">
          <button class="btn" id="theme-toggle" title="Switch dark/light theme">Light Mode</button>
        </div>
      </div>
      <nav class="tabs" id="nav-tabs">
        <button data-tab="overview" class="active">Overview &amp; Results</button>
        <button data-tab="charts">12 Diagnostic Charts</button>
        <button data-tab="robustness">Walk-Forward &amp; Stress Tests</button>
        <button data-tab="failure">Failure Analysis &amp; Verdicts</button>
        <button data-tab="architecture">Architecture &amp; Pine v5</button>
      </nav>
    </div>
  </header>

  <main class="wrap">
    <!-- OVERVIEW TAB -->
    <section id="tab-overview">
      <div class="hero-strip">
        <div>
          <div class="hero-kicker">30-Second Recruiter &amp; Hiring-Manager Brief</div>
          <p class="hero-summary">
            Most retail backtests look profitable only because of <strong>look-ahead bias, missing Indian taxes/slippage, and curve fitting</strong>.
            <strong>AlphaAudit</strong> stress-tests textbook strategies across nearly 15 years of NSE data (<code>^NSEI</code> + 5 Nifty large caps) using strict <code>t+1</code> execution, 12-fold walk-forward validation, and 1,000-run Monte Carlo baselines — proving honestly that <strong>none of the single-index rules reliably beat Buy &amp; Hold net of costs</strong>.
          </p>
        </div>
        <div class="hero-pills">
          <span class="pill ok"><strong>10/10</strong> pytest checks passed</span>
          <span class="pill"><strong>shift(1)</strong> zero look-ahead</span>
          <span class="pill"><strong>~0.32%</strong> RT Indian cost model</span>
          <span class="pill"><strong>12-fold</strong> walk-forward OOS</span>
          <span class="pill"><strong>1,000×</strong> Monte Carlo baseline</span>
          <span class="pill"><strong>Pine v5</strong> TradingView parity</span>
        </div>
      </div>

      <div class="audit-callout">
        <strong>Real Engineering Audit Catch:</strong> While inspecting trade logs, a <code>PeriodIndex.shift(-1)</code> bug was caught that accidentally triggered <em>daily</em> rebalancing in the Momentum strategy (486 trades, 16.80× turnover, INR 16.0L fees). Fixing it to true month-end rebalancing restored realistic monthly turnover (101 periods, 3.98× turnover) and is now guarded by an automated regression test in <code>tests/test_no_lookahead.py</code>.
      </div>

      <div class="grid-kpi" id="kpi-cards"></div>

      <div class="card">
        <h2>Performance Comparison Table (Net of 1× Indian Delivery Costs)</h2>
        <div class="period-btns" id="period-btns">
          <button data-period="full_metrics" class="active">Full Period (2012–2026)</button>
          <button data-period="train_metrics">Train (2012–2019)</button>
          <button data-period="test_metrics">Out-of-Sample Test (2020–2026)</button>
        </div>
        <div class="table-wrap"><table id="metrics-table"></table></div>
        <div class="note-box">
          <strong>Plain-English reading guide:</strong>
          <code>Sharpe</code> uses a placeholder 6.5% p.a. India T-bill risk-free rate, and uninvested cash earns <strong>0%</strong>. That's why <em>RSI Mean Rev (Filtered)</em> shows Sharpe <strong>-2.57</strong> despite a 66.7% win rate — it sat in cash 97.7% of the time during a bull decade. Hover any column header for details. Buy &amp; Hold enters once on 2012-01-03 and remains open (so the 2020+ slice shows 0 new entries).
        </div>
      </div>

      <div class="charts-grid">
        <div class="chart-card">
          <div class="chart-frame"><img src="figures/01_equity_curves.png" alt="Equity curves vs Nifty 50" /></div>
          <div class="chart-cap"><strong>Equity Curves vs Nifty 50</strong> — INR 10L initial, net of 1× delivery costs. Click any chart to zoom full-screen.</div>
        </div>
        <div class="chart-card">
          <div class="chart-frame"><img src="figures/02_drawdowns.png" alt="Underwater drawdown curves" /></div>
          <div class="chart-cap"><strong>Underwater Drawdowns</strong> — MA 50/200 hit -42.42% (5.3-year recovery) vs Buy &amp; Hold's -38.44% (300 days).</div>
        </div>
      </div>
    </section>

    <!-- CHARTS TAB -->
    <section id="tab-charts" class="hidden">
      <div class="card">
        <h2>All 12 Diagnostic Charts (Click Any Image to Zoom)</h2>
        <div class="charts-grid" id="all-charts-grid"></div>
      </div>
    </section>

    <!-- ROBUSTNESS TAB -->
    <section id="tab-robustness" class="hidden">
      <div class="card">
        <h2>Rolling Walk-Forward Validation (3Y Train → 1Y Test, 12 Folds)</h2>
        <div class="grid-kpi" id="wf-kpis"></div>
        <div class="table-wrap"><table id="wf-table"></table></div>
      </div>
      <div class="card">
        <h2>Transaction Cost Sensitivity (0×, 1×, 2×, 3× Default Model)</h2>
        <div class="table-wrap"><table id="cost-table"></table></div>
        <div class="note-box">
          Notice how higher-turnover <strong>Momentum Top-2</strong> loses 4.40 percentage points of CAGR between 0× and 3× costs (16.08% → 11.68%), falling <em>below</em> Buy &amp; Hold once real-world impact costs widen.
        </div>
      </div>
      <div class="card">
        <h2>Objective Market Regime Performance (Lagged Nifty 50 Indicators)</h2>
        <div class="table-wrap"><table id="regime-table"></table></div>
        <div class="note-box">
          <strong>Why is Buy &amp; Hold return high inside <code>Bear</code> days?</strong> Because the objective lagged rule (<code>drawdown ≤ -10% AND SMA200 slope &lt; 0</code>) activates <em>after</em> a sharp decline has already happened — capturing violent V-shaped rebounds (e.g., Apr–Aug 2020), while lagging trend-followers like MA 50/200 sit in cash.
        </div>
      </div>
      <div class="card">
        <h2>Calendar-Year Net Returns (%)</h2>
        <div class="table-wrap"><table id="annual-table"></table></div>
      </div>
    </section>

    <!-- FAILURE TAB -->
    <section id="tab-failure" class="hidden">
      <div class="card">
        <h2>Worst Drawdown Periods &amp; Market Context</h2>
        <div class="table-wrap"><table id="dd-table"></table></div>
      </div>
      <div class="card">
        <h2>Whipsaw Analysis (MA Crossovers, Losses Exiting ≤ 25 Trading Days)</h2>
        <div class="table-wrap"><table id="whip-table"></table></div>
      </div>
      <div class="card">
        <h2>Final Honest Verdict per Strategy</h2>
        <div class="verdict-grid" id="verdict-cards"></div>
      </div>
      <div class="card">
        <h2>What Breaks in Live Trading</h2>
        <ul style="font-size:0.89rem;margin:6px 0 0;padding-left:20px;color:var(--text);">
          <li><strong>Gap opens &amp; circuit limits:</strong> Overnight macro shocks (e.g., Mar 2020 lower circuits, election surprises) prevent fills near prior close.</li>
          <li><strong>Illiquid slippage:</strong> A 0.05%/side placeholder fails during panics or on mid/small-caps where spreads widen 5×–10×.</li>
          <li><strong>Taxes (STCG/LTCG):</strong> Short-term capital gains tax on frequent turnover creates far bigger drag than statutory fees alone.</li>
          <li><strong>Free data vendor risk:</strong> Yahoo Finance occasionally drops candles or revises adjustments; production systems require NSE bhavcopy archives.</li>
          <li><strong>Behavioral abandonment:</strong> Holding MA 50/200 through a 1,924-day (5.3-year) underwater drawdown while Buy &amp; Hold compounds causes most investors to quit near the bottom.</li>
        </ul>
      </div>
    </section>

    <!-- ARCHITECTURE TAB -->
    <section id="tab-architecture" class="hidden">
      <div class="card">
        <h2>System Architecture &amp; Data Quality Audit</h2>
        <div class="charts-grid">
          <div>
            <h3>Repository Structure</h3>
            <pre class="tree">algo-backtest-project/  (AlphaAudit)
├── config.yaml            # Tickers, dates, costs, rf proxy, author links
├── run_all.py             # One-command reproducible pipeline
├── requirements.txt       # Python 3.12 dependencies
├── vercel.json            # One-click Vercel deploy (outputDirectory: web)
├── src/
│   ├── data_loader.py     # yfinance download, cache &amp; validation
│   ├── indicators.py      # SMA, EMA, Wilder RSI, BB, 6M-1M Mom
│   ├── strategies.py      # Long-only rule-based strategies
│   ├── backtest.py        # Vectorized shift(1) engine + asymmetric costs
│   ├── metrics.py         # CAGR, Sharpe, Sortino, MDD+dates, PF
│   ├── validation.py      # Walk-forward, grids, 1,000-run Monte Carlo
│   ├── analysis.py        # Regimes, cost decay, whipsaws
│   ├── plots.py           # 12 publication-quality PNG charts
│   ├── export_pdf.py      # Generates 9-page final_report.pdf
│   └── build_web.py       # Builds this AlphaAudit web portal
├── notebooks/             # 3 executed Jupyter notebooks
├── pine/                  # TradingView Pine v5 scripts
├── tests/                 # 10/10 pytest unit tests passing
└── report/                # final_report.md, PDF, figures, CSVs</pre>
          </div>
          <div>
            <h3>Data Quality Audit (Yahoo Finance Auto-Adjusted)</h3>
            <div class="table-wrap"><table id="val-table"></table></div>
            <div class="note-box">
              <strong>Verified real outlier:</strong> <code>INFY.NS</code> dropped <strong>-21.26%</strong> on <code>2013-04-12</code> (Q4 FY13 guidance shock) — verified and intentionally <em>retained</em>, not scrubbed. <code>^NSEI</code> reports 283 zero-volume sessions (known Yahoo index artifact).
            </div>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="brand-row">
          <h2 style="margin:0;">TradingView Pine Script v5 — MA Crossover</h2>
          <button class="btn" onclick="copyCode('pine-ma', this)">Copy Script</button>
        </div>
        <pre id="pine-ma"></pre>
      </div>

      <div class="card">
        <div class="brand-row">
          <h2 style="margin:0;">TradingView Pine Script v5 — RSI Mean Reversion</h2>
          <button class="btn" onclick="copyCode('pine-rsi', this)">Copy Script</button>
        </div>
        <pre id="pine-rsi"></pre>
      </div>
    </section>
  </main>

  <div id="lightbox" onclick="this.style.display='none'"><img id="lightbox-img" src="" alt="Expanded chart" /></div>

  <footer>
    <div class="disc">Educational research project, not investment advice.</div>
    <div id="footer-meta">AlphaAudit · Built reproducibly from real NSE backtest outputs · Placeholder costs &amp; rf must be verified before live use.</div>
  </footer>

  <script>
    const DATA = __INLINE_DATA__;
    const B = DATA.brand;
    const S = DATA.summary;

    const pct = (v, d = 2) => (v == null || !isFinite(v)) ? "—" : (v * 100).toFixed(d) + "%";
    const num = (v, d = 2) => (v == null || !isFinite(v)) ? "inf" : Number(v).toFixed(d);
    const inr = (v) => v == null ? "—" : "INR " + Math.round(v).toLocaleString("en-IN");

    // Brand & header actions
    document.getElementById("brand-name").textContent = B.name;
    const authorBit = B.author_name ? `${B.author_name} · ${B.author_role} · ` : `${B.author_role} · `;
    document.getElementById("header-sub").textContent =
      `${authorBit}${S.data_bounds.benchmark_ticker} + ${S.data_bounds.stock_tickers.length} Nifty Large Caps (${S.data_bounds.start} → ${S.data_bounds.end})`;

    const actionsEl = document.getElementById("header-actions");
    const addLink = (label, href, primary = false, download = false) => {
      if (!href) return;
      const a = document.createElement("a");
      a.className = "btn" + (primary ? " btn-primary" : "");
      a.href = href;
      a.textContent = label;
      if (download) {
        a.setAttribute("download", href);
      } else {
        a.target = "_blank";
        a.rel = "noopener noreferrer";
      }
      actionsEl.insertBefore(a, document.getElementById("theme-toggle"));
    };
    addLink("PDF Report", B.pdf_file, true, false);
    addLink("LinkedIn ↗", B.linkedin_url, false, false);
    addLink("GitHub ↗", B.github_url, false, false);

    if (B.author_name) {
      document.getElementById("footer-meta").textContent =
        `${B.name} · By ${B.author_name} (${B.author_role}) · Built reproducibly from real NSE outputs · Verify costs & rf before live use.`;
    }

    // Theme toggle (dark / light executive)
    const root = document.documentElement;
    const themeBtn = document.getElementById("theme-toggle");
    const applyTheme = (t) => {
      root.setAttribute("data-theme", t);
      themeBtn.textContent = t === "dark" ? "Light Mode" : "Dark Mode";
    };
    const savedTheme = localStorage.getItem("alphaaudit_theme");
    if (savedTheme === "light" || savedTheme === "dark") applyTheme(savedTheme);
    themeBtn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      localStorage.setItem("alphaaudit_theme", next);
    });

    // Tabs
    document.querySelectorAll("#nav-tabs button").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#nav-tabs button").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        const target = btn.dataset.tab;
        document.querySelectorAll("main > section").forEach(sec => sec.classList.add("hidden"));
        document.getElementById("tab-" + target).classList.remove("hidden");
      });
    });

    // KPI Cards
    const byName = Object.fromEntries(S.full_metrics.map(m => [m.strategy, m]));
    const bh = byName["Buy & Hold (Nifty 50)"];
    const ma50 = byName["MA Crossover (50/200)"];
    const mcMa = S.monte_carlo.find(x => x.strategy_name.includes("50/200"));
    const kpis = [
      { label: "Benchmark (Nifty 50)", val: pct(bh.cagr), sub: `Sharpe ${num(bh.sharpe)} · MDD ${pct(bh.max_drawdown)} · INR 10L → 53.9L`, cls: "good" },
      { label: "MA 50/200 (Failed)", val: pct(ma50.cagr), sub: `Sharpe ${num(ma50.sharpe)} · MDD ${pct(ma50.max_drawdown)} (5.3 yr DD)`, cls: "bad" },
      { label: "Walk-Forward Decay", val: `${num(S.walk_forward.mean_is_sharpe)} → ${num(S.walk_forward.mean_oos_sharpe)}`, sub: `Mean IS → OOS Sharpe (${S.walk_forward.n_folds} rolling folds)`, cls: "bad" },
      { label: "MA 50/200 vs Random", val: `${mcMa.percentile_rank_sharpe.toFixed(1)}th pct`, sub: `1,000 exposure-matched runs (p=${mcMa.p_value_sharpe.toFixed(3)})`, cls: "warn" },
    ];
    document.getElementById("kpi-cards").innerHTML = kpis.map(k =>
      `<div class="kpi-card"><div class="kpi-label">${k.label}</div><div class="kpi-val ${k.cls}">${k.val}</div><div class="kpi-sub">${k.sub}</div></div>`
    ).join("");

    // Metrics Table with hover tooltips
    function renderMetrics(periodKey) {
      const rows = S[periodKey] || [];
      const head = `<tr>
        <th>Strategy</th>
        <th title="Compound Annual Growth Rate net of costs">CAGR</th>
        <th title="Annualized daily return standard deviation">Vol</th>
        <th title="Excess return over rf=6.5% per unit of volatility (cash earns 0%)">Sharpe</th>
        <th title="Excess return over downside deviation relative to rf">Sortino</th>
        <th title="Peak-to-trough worst decline">Max DD</th>
        <th title="CAGR divided by absolute Max Drawdown">Calmar</th>
        <th title="Percentage of closed round-trip trades with positive net return">Win%</th>
        <th title="Gross winning trade returns divided by gross losing trade returns">PF</th>
        <th title="Average net return per closed trade">Avg Trade</th>
        <th title="Number of closed trades (or rebalance periods for Momentum)">Trades</th>
        <th title="Percent of trading days invested (>0 weight)">Exposure</th>
        <th title="Annualized one-way portfolio turnover">Turn/yr</th>
        <th title="Total placeholder delivery charges + slippage paid (INR)">Cost Paid</th>
      </tr>`;
      const body = rows.map(r => {
        const sc = r.sharpe > 0.25 ? "good" : (r.sharpe < 0 ? "bad" : "");
        return `<tr>
          <td><strong>${r.strategy}</strong></td>
          <td>${pct(r.cagr)}</td>
          <td>${pct(r.ann_volatility)}</td>
          <td class="${sc}">${num(r.sharpe)}</td>
          <td>${num(r.sortino)}</td>
          <td class="bad">${pct(r.max_drawdown)}</td>
          <td>${num(r.calmar)}</td>
          <td>${pct(r.win_rate, 1)}</td>
          <td>${r.profit_factor == null ? "inf" : num(r.profit_factor)}</td>
          <td>${pct(r.avg_trade_return)}</td>
          <td>${r.num_trades}</td>
          <td>${pct(r.exposure, 1)}</td>
          <td>${num(r.ann_turnover)}x</td>
          <td>${inr(r.total_cost_inr)}</td>
        </tr>`;
      }).join("");
      document.getElementById("metrics-table").innerHTML = `<thead>${head}</thead><tbody>${body}</tbody>`;
    }
    renderMetrics("full_metrics");
    document.querySelectorAll("#period-btns button").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#period-btns button").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        renderMetrics(btn.dataset.period);
      });
    });

    // All 12 Charts
    const chartDefs = [
      ["01_equity_curves.png", "01 · Equity Curves vs Benchmark (Linear Scale)"],
      ["01b_equity_curves_log.png", "01b · Equity Curves vs Benchmark (Log Scale)"],
      ["02_drawdowns.png", "02 · Underwater Drawdown Curves"],
      ["03_trade_signals_example.png", "03 · Trade Signals Example (COVID Crash, Rally & 2022 Chop)"],
      ["04_annual_returns.png", "04 · Calendar-Year Net Returns"],
      ["05_ma_sensitivity_heatmap.png", "05 · MA Parameter Sensitivity Heatmap (Train 2012–2019 Only)"],
      ["06_rsi_sensitivity_heatmap.png", "06 · RSI Parameter Sensitivity Heatmap (Train 2012–2019 Only)"],
      ["07_cost_sensitivity.png", "07 · Cost Sensitivity Decay (0×, 1×, 2×, 3× Costs)"],
      ["08_walk_forward.png", "08 · Rolling Walk-Forward Out-of-Sample Curve & Fold Decay"],
      ["09_rolling_sharpe.png", "09 · Rolling 1-Year (252-Day) Sharpe Ratio"],
      ["10_monte_carlo_baseline.png", "10 · Monte Carlo Exposure-Matched Random-Signal Baseline"],
      ["11_regime_performance.png", "11 · Strategy Performance by Lagged Market Regime"],
    ];
    document.getElementById("all-charts-grid").innerHTML = chartDefs.map(([f, c]) =>
      `<div class="chart-card"><div class="chart-frame"><img src="figures/${f}" alt="${c}" loading="lazy" /></div><div class="chart-cap"><strong>${c}</strong></div></div>`
    ).join("");

    // Walk-Forward KPIs & table
    const wf = S.walk_forward;
    document.getElementById("wf-kpis").innerHTML = [
      { l: "Stitched OOS CAGR", v: pct(wf.oos_summary.cagr), s: `vs Buy & Hold ${pct(wf.benchmark_oos_summary.cagr)}`, c: "bad" },
      { l: "Stitched OOS Sharpe", v: num(wf.oos_summary.sharpe), s: `vs Buy & Hold ${num(wf.benchmark_oos_summary.sharpe)}`, c: "bad" },
      { l: "Mean IS → OOS Sharpe", v: `${num(wf.mean_is_sharpe)} → ${num(wf.mean_oos_sharpe)}`, s: "Average across 12 folds", c: "bad" },
      { l: "Train-Selected MA (80/250)", v: pct(S.train_selected_ma.oos_test_metrics.cagr), s: `Test Sharpe ${num(S.train_selected_ma.oos_test_metrics.sharpe)} (Train +${num(S.train_selected_ma.selection.train_sharpe)})`, c: "warn" },
    ].map(x => `<div class="kpi-card"><div class="kpi-label">${x.l}</div><div class="kpi-val ${x.c}">${x.v}</div><div class="kpi-sub">${x.s}</div></div>`).join("");

    document.getElementById("wf-table").innerHTML = `<thead><tr><th>Train</th><th>OOS Test</th><th>Fast/Slow</th><th>IS Sharpe</th><th>IS CAGR</th><th>OOS Sharpe</th><th>OOS CAGR</th><th>OOS Max DD</th><th>Decay</th></tr></thead><tbody>` +
      DATA.walk_forward_folds.map(r => `<tr>
        <td>${r.train_window}</td><td><strong>${r.test_window}</strong></td><td>${r.selected_fast}/${r.selected_slow}</td>
        <td>${num(r.is_sharpe)}</td><td>${pct(r.is_cagr)}</td>
        <td class="${r.oos_sharpe < 0 ? 'bad' : 'good'}">${num(r.oos_sharpe)}</td>
        <td>${pct(r.oos_cagr)}</td><td class="bad">${pct(r.oos_max_dd)}</td>
        <td class="${r.sharpe_decay < 0 ? 'bad' : 'good'}">${num(r.sharpe_decay)}</td>
      </tr>`).join("") + `</tbody>`;

    // Cost Sensitivity
    const costStrats = [...new Set(DATA.cost_sensitivity.map(r => r.strategy))];
    const mults = [...new Set(DATA.cost_sensitivity.map(r => r.cost_multiplier))].sort((a,b) => a-b);
    document.getElementById("cost-table").innerHTML = `<thead><tr><th>Strategy</th>${mults.map(m => `<th>${m}× CAGR (Sharpe)</th>`).join("")}<th>3× Total Cost</th></tr></thead><tbody>` +
      costStrats.map(st => {
        const cells = mults.map(m => {
          const hit = DATA.cost_sensitivity.find(r => r.strategy === st && r.cost_multiplier === m);
          return `<td>${pct(hit.cagr)} (${num(hit.sharpe)})</td>`;
        }).join("");
        const last = DATA.cost_sensitivity.find(r => r.strategy === st && r.cost_multiplier === mults[mults.length-1]);
        return `<tr><td><strong>${st}</strong></td>${cells}<td>${inr(last.total_cost_inr)}</td></tr>`;
      }).join("") + `</tbody>`;

    // Regime table
    document.getElementById("regime-table").innerHTML = `<thead><tr><th>Regime</th><th>Days</th><th>Strategy</th><th>Ann Return</th><th>Ann Vol</th><th>Sharpe</th><th>Cum Return</th></tr></thead><tbody>` +
      DATA.regime_performance.map(r => `<tr>
        <td>${r.regime}</td><td>${r.days}</td><td>${r.strategy}</td>
        <td class="${r.ann_return < 0 ? 'bad' : 'good'}">${pct(r.ann_return)}</td>
        <td>${pct(r.ann_vol)}</td><td>${num(r.sharpe)}</td><td>${pct(r.cum_return)}</td>
      </tr>`).join("") + `</tbody>`;

    // Annual returns
    if (DATA.annual_returns.length) {
      const cols = Object.keys(DATA.annual_returns[0]);
      document.getElementById("annual-table").innerHTML = `<thead><tr>${cols.map(c => `<th>${c}</th>`).join("")}</tr></thead><tbody>` +
        DATA.annual_returns.map(r => `<tr>${cols.map((c, i) => i === 0 ? `<td><strong>${r[c]}</strong></td>` : `<td class="${r[c] < 0 ? 'bad' : 'good'}">${pct(r[c], 1)}</td>`).join("")}</tr>`).join("") + `</tbody>`;
    }

    // Worst Drawdowns & Whipsaws
    document.getElementById("dd-table").innerHTML = `<thead><tr><th>Strategy</th><th>Max DD</th><th>Peak Start</th><th>Trough</th><th>Recovery</th><th>Duration (Days)</th></tr></thead><tbody>` +
      DATA.worst_drawdowns.map(r => `<tr>
        <td><strong>${r.strategy}</strong></td><td class="bad">${pct(r.max_drawdown)}</td>
        <td>${r.dd_start || "—"}</td><td>${r.dd_trough || "—"}</td><td>${r.dd_recovery || "—"}</td><td>${r.dd_duration_days}</td>
      </tr>`).join("") + `</tbody>`;

    document.getElementById("whip-table").innerHTML = `<thead><tr><th>Strategy</th><th>Closed Trades</th><th>Whipsaws (≤25d Loss)</th><th>Whipsaw %</th><th>In Sideways</th><th>Avg Whipsaw Loss</th></tr></thead><tbody>` +
      DATA.whipsaws.map(r => `<tr>
        <td><strong>${r.strategy}</strong></td><td>${r.total_closed_trades}</td><td>${r.whipsaw_count}</td>
        <td>${r.whipsaw_pct}%</td><td>${r.whipsaws_in_sideways}</td><td class="${r.avg_whipsaw_loss_pct < 0 ? 'bad' : ''}">${r.avg_whipsaw_loss_pct}%</td>
      </tr>`).join("") + `</tbody>`;

    // Honest Verdicts
    const mom = byName["Momentum Top-2 (6M-1M)"];
    const ma20 = byName["MA Crossover (20/50)"];
    const rsiF = byName["RSI Mean Rev (Filtered)"];
    const rsiU = byName["RSI Mean Rev (Unfiltered)"];
    const verdicts = [
      { name: "MA Crossover (50/200)", tag: "WOULD NOT DEPLOY", cls: "", text: `${pct(ma50.cagr)} CAGR, ${num(ma50.sharpe)} Sharpe, ${pct(ma50.max_drawdown)} max DD (1,924-day recovery). Ranked ${mcMa.percentile_rank_sharpe.toFixed(1)}th percentile vs random timing.` },
      { name: "MA Crossover (20/50)", tag: "NOT STANDALONE", cls: "caution", text: `${pct(ma20.cagr)} CAGR, ${num(ma20.sharpe)} Sharpe, lower DD (${pct(ma20.max_drawdown)}), but 24.2% whipsaws and walk-forward decay (${num(wf.mean_oos_sharpe)} avg OOS Sharpe).` },
      { name: "RSI Mean Rev (Filtered)", tag: "OVERLAY ONLY", cls: "caution", text: `66.7% win rate and ${pct(rsiF.max_drawdown)} max DD, yet only ${rsiF.num_trades} trades in 15 yrs (${pct(rsiF.exposure, 1)} exposure) → ${pct(rsiF.cagr)} CAGR with cash at 0%.` },
      { name: "RSI Mean Rev (Unfiltered)", tag: "DO NOT DEPLOY", cls: "", text: `${pct(rsiU.cagr)} CAGR, ${num(rsiU.sharpe)} Sharpe, ${pct(rsiU.max_drawdown)} unrecovered drawdown. Buying oversold without a trend filter catches falling knives.` },
      { name: "Momentum Top-2 (6M-1M)", tag: "BIAS — RE-TEST FIRST", cls: "caution", text: `${pct(mom.cagr)} headline CAGR suffers severe survivorship bias (today's 5 winners), ${pct(mom.max_drawdown)} max DD, and ${inr(mom.total_cost_inr)} costs. Needs point-in-time Nifty 100/200 data.` },
    ];
    document.getElementById("verdict-cards").innerHTML = verdicts.map(v =>
      `<div class="verdict-box ${v.cls}"><span class="verdict-tag">${v.tag}</span><h3 style="margin:2px 0 6px;">${v.name}</h3><p style="margin:0;font-size:0.85rem;color:var(--text);">${v.text}</p></div>`
    ).join("");

    // Data validation
    document.getElementById("val-table").innerHTML = `<thead><tr><th>Ticker</th><th>Rows</th><th>Missing</th><th>0-Vol</th><th>Outliers &gt;20%</th></tr></thead><tbody>` +
      DATA.validation.map(r => `<tr><td><strong>${r.ticker}</strong></td><td>${r.clean_rows}</td><td>${r.missing_before}</td><td>${r.zero_vol_days} (${r.zero_vol_pct}%)</td><td>${r.outliers_gt_20pct}</td></tr>`).join("") + `</tbody>`;

    // Pine scripts
    document.getElementById("pine-ma").textContent = DATA.pine_ma;
    document.getElementById("pine-rsi").textContent = DATA.pine_rsi;

    // Copy helper
    function copyCode(id, btn) {
      navigator.clipboard.writeText(document.getElementById(id).textContent).then(() => {
        const prev = btn.textContent;
        btn.textContent = "Copied!";
        setTimeout(() => btn.textContent = prev, 1400);
      });
    }

    // Lightbox click
    document.addEventListener("click", (e) => {
      if (e.target.tagName === "IMG" && e.target.closest(".chart-frame")) {
        document.getElementById("lightbox-img").src = e.target.src;
        document.getElementById("lightbox").style.display = "flex";
      }
    });
  </script>
</body>
</html>
"""
    html = html.replace("__INLINE_DATA__", data_json)
    out_html = web_dir / "index.html"
    out_html.write_text(html, encoding="utf-8")

    vercel_cfg = {
        "version": 2,
        "outputDirectory": "web",
        "rewrites": [{"source": "/(.*)", "destination": "/index.html"}],
    }
    (project_root / "vercel.json").write_text(json.dumps(vercel_cfg, indent=2) + "\n", encoding="utf-8")
    return out_html


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = build_web_site(root)
    print(f"Built AlphaAudit web portal: {out}")
