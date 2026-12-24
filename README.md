# Risk Ghost Stock Analyzer: Exposing Latent Concentration Risk and Market Impact

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Live App](https://img.shields.io/badge/Live%20App-Streamlit%20Cloud-FF4B4B?logo=streamlit)](https://risk-ghost-stock-analyzer-a2gmf7buzk5ms6icvqludo.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests Passing](https://img.shields.io/badge/tests-34%20passed-brightgreen.svg)](tests/)

#### Live App: [Visit Live App](https://risk-ghost-stock-analyzer-a2gmf7buzk5ms6icvqludo.streamlit.app/)
#### Research Report: [Read the full methodology & empirical results report (`docs/REPORT.md`)](docs/REPORT.md)

---

## 1. Project Overview

Retail portfolio dashboards typically display only **Weight %** (capital allocation) and **Current Price**. That simplicity conceals two critical portfolio risks:

1. **Latent Concentration Risk:** An investor holding several stocks often assumes equal nominal weights guarantee diversification. In reality, volatile and positively correlated assets can contribute **50% to 90% of total portfolio variance** (Euler homogeneous risk decomposition).
2. **Liquidity Illusion:** Selling positions large relative to **Average Daily Volume (ADV)** moves prices against the investor, causing liquidation delays and execution slippage (Almgren–Chriss square-root impact heuristic).

**Risk Ghost Stock Analyzer** evaluates multi-asset portfolios against live online price and volume data retrieved via Yahoo Finance (`yfinance`). It provides an interactive Streamlit web platform, a command-line interface (CLI), and a reproducible **strict zero-lookahead walk-forward backtester** to compute:

* **Euler Risk Attribution:** Capital Weight % vs. Marginal, Component, and Percentage Risk Contribution (including empirical hedge detection where RC < 0)
* **Covariance Estimation:** Ledoit–Wolf shrinkage (default), Sample, and finite-sample normalized EWMA (`λ = 0.94`)
* **Liquidity & Market Impact:** Trailing 30-trading-day ADV, fractional Days to Exit (`20% ADV` participation cap), and Almgren–Chriss square-root slippage %
* **Tail Risk & Efficiency:** Historical 95% VaR, Historical 95% CVaR (Expected Shortfall), Parametric Normal VaR, and currency-matched annualized Sharpe, Sortino, and Calmar ratios
* **Three Risk Parity Solvers (Side-by-Side):**
  1. Damped 1-Step Heuristic (`rebalance_heuristic_1step`, baseline alias of `rebalance_to_equal_risk`)
  2. Exact Unconstrained Risk Parity via **Spinu (2013) Cyclical Coordinate Descent (CCD)**
  3. **Liquidity-Constrained Risk Parity** via **SLSQP** with per-asset ADV exit-horizon caps and weight caps
* **Composite 0–100 Health Score (UI Heuristic):** Scale-invariant **Effective N** concentration, scale-aware fractional-day liquidity, regime-realistic 95% CVaR (`1% → 5%`), currency-matched Sharpe efficiency, and an **Institutional Hard-Limit Rating Gate** (`Resilient`, `Moderate`, `Fragile`, `High Risk`) so high liquidity cannot mask extreme concentration or tail risk
* **Historical Crisis Stress Tests:** One-click presets for **2008 GFC**, **2020 COVID-19 Crash**, and **Jan 2025 AI & Power Selloff**
* **Covariance-Aware Monte Carlo:** 1,000 correlated 60-day paths via Cholesky factorization with spectral PSD clipping

---

## 2. Key Architecture & Features

### 2.1 Inline Company Search & Dual-Class Disambiguation (No Allowlist)
- Search companies directly on the Home Page (**Add Stock Inline → Search Company or Ticker**) backed by `@st.cache_data(ttl=300)` so typing does not spam Yahoo Finance.
- Results display clearly as `{Company Name} ({Share Class/Type}) — {TICKER} [{Exchange}, {Currency}]` and reset immediately when searching for a second stock.
- **Dual-Class Awareness:** Known dual-class issuers (e.g., `GOOGL` Class A Voting vs. `GOOG` Class C Non-Voting, `BRK-A` vs. `BRK-B`, `NWSA`/`NWS`, `FOXA`/`FOX`, `UAA`/`UA`, `ZG`/`Z`, `LEN`/`LEN-B`, `BF-A`/`BF-B`, `HEI`/`HEI-A`) surface all active share classes side by side instead of silently collapsing to one symbol.
- **Direct Ticker Bypass:** Enter exact tickers directly (e.g., `MSFT`, `TCS.NS`, `VOD.L`, `005930.KS`) without extra clicks.
- **Duplicate & Overlap Safeguards:** Re-adding an existing ticker warns the user and offers **Update / Sum Shares** instead of duplicating rows; holding two share classes of the same issuer triggers a high-correlation covariance-conditioning note.
- `src/charts.py` formats slippage ticks to 2 decimal places (`0.05%`, `0.06%`), staggers labels vertically near `x = 0` to prevent overlap, shows the 5-day dashed limit when `max_days >= 1.0`, and auto-scales the x-axis for sub-0.5d portfolios.

### 2.2 Online-Only Market Data, FX Alignment & Caching
- **Zero Fake Fallbacks:** Operates on live, in-memory data retrieved from Yahoo Finance. Network timeouts, rate limits, missing tickers, and calendar gaps surface clear diagnostic messages with retry controls.
- **Split Windows:** Covariance, VaR/CVaR, and Sharpe/Sortino use the full selected lookback window (`60d`, `126d`, `252d` default, or `504d`, or explicit crisis/custom dates), while liquidity metrics use strictly the **trailing 30 trading days** of volume (`adv_window = 30`).
- **Multi-Currency Support:** Automatically detects quote currencies, normalizes London Stock Exchange pence (`GBp`/`GBX` → `GBP`), and aligns daily FX histories via `align_fx_to_calendar()` (date-only normalized union with `.ffill().bfill()` across differing US/UK/India holiday calendars) into the chosen reporting currency (`USD`, `EUR`, `GBP`, `INR`, `JPY`, `CAD`, `AUD`, `CHF`) with currency-matched risk-free rates (`USD`: 4.5%, `INR`: 6.5%, `EUR`: 3.0%, `GBP`: 4.5%).
- **Streamlit Caching:** Public market data and FX series are cached with a 1-hour TTL (`@st.cache_data(ttl=3600)`); company search is cached with a 5-minute TTL (`@st.cache_data(ttl=300)`). Private user portfolios are never globally cached.

### 2.3 Zero-Lookahead Walk-Forward Backtester & Reproducible Experiments
- `src/backtester.py` runs rolling monthly (`rebalance_every = 21`) walk-forward evaluations with strict causality: at rebalance index `t`, covariance uses `[t - lookback_days, t - 1]`, ADV uses `[t - adv_window, t - 1]`, weights apply strictly to day `t` returns (`shift(1)` invariant), and Almgren–Chriss slippage is deducted on rebalance turnover.
- `experiments/run_paper_experiments.py` reproduces all tables and white-background 300-DPI PDF/PNG figures in `experiments/results/` and `experiments/figures/`.

### 2.4 Clean Modular Architecture
```text
Risk-Ghost-Stock-Analyzer/
├── app.py                              # Main Streamlit web application (inline search, presets, solvers)
├── project.py                          # CLI entry point (--start, --end, --preset, --cov)
├── requirements.txt                    # Python dependencies (incl. scipy & scikit-learn)
├── pytest.ini                          # Pytest configuration
├── LICENSE                             # MIT License
├── README.md                           # Project documentation & usage guide
├── .streamlit/
│   └── config.toml                     # Streamlit dark theme & server configuration
├── data/
│   └── portfolio.csv                   # Default sample portfolio holdings
├── docs/
│   └── REPORT.md                       # Full mathematical methodology & empirical results report
├── experiments/
│   ├── run_paper_experiments.py        # Reproducible walk-forward & crisis experiment runner
│   ├── results/
│   │   ├── walk_forward_summary.csv    # 2019-2026 out-of-sample walk-forward metrics
│   │   ├── crisis_stress_summary.csv   # 2008 GFC, 2020 COVID, 2025 AI Selloff metrics
│   │   └── tables_latex.tex            # Booktabs LaTeX tables
│   └── figures/
│       ├── equity_curves.pdf (.png)
│       ├── drawdown_comparison.pdf (.png)
│       └── pre_crash_concentration.pdf (.png)
├── src/
│   ├── __init__.py                     # Package initializer & public API exports
│   ├── analytics.py                    # Covariance, Euler, VaR/CVaR, Sharpe/Sortino, CCD, SLSQP RP, Health Score
│   ├── backtester.py                   # Strict zero-lookahead rolling walk-forward backtester
│   ├── charts.py                       # Dark-mode Matplotlib visualizations
│   ├── data_provider.py                # yfinance provider, FX alignment, crisis presets, dual-class search
│   └── portfolio_manager.py            # Multi-currency normalization & diagnostic orchestrator
└── tests/
    ├── __init__.py
    ├── test_project.py                 # 34 offline unit tests (math, CCD, ADV cap, Health Score, zero-lookahead)
    └── test_smoke.py                   # 3 optional live network smoke tests
```

---

## 3. Mathematical Methodology

Every formula below matches the exact Python implementation in `src/analytics.py` and `src/data_provider.py`.

### 3.1 Euler Homogeneous Risk Decomposition

Portfolio volatility $\sigma_p = \sqrt{\mathbf{w}^T \mathbf{\Sigma} \mathbf{w}}$ is homogeneous of degree 1:

$$
\text{MRC}_i = \frac{(\mathbf{\Sigma} \mathbf{w})_i}{\sigma_p}, \qquad
\text{CRC}_i = w_i \cdot \text{MRC}_i, \qquad
\sum_{i=1}^n \text{CRC}_i = \sigma_p
$$

$$
\text{RC}_i = \frac{\text{CRC}_i}{\sigma_p} \times 100 = \frac{w_i (\mathbf{\Sigma} \mathbf{w})_i}{\mathbf{w}^T \mathbf{\Sigma} \mathbf{w}} \times 100, \qquad
\sum_{i=1}^n \text{RC}_i = 100
$$

### 3.2 Covariance Estimators (`estimate_covariance`)
- **Ledoit–Wolf Shrinkage (default):** `sklearn.covariance.LedoitWolf().fit(returns).covariance_`
- **Sample Covariance:** `returns_df.cov().values` (`ddof=1`)
- **EWMA (`lam = 0.94`):** Finite-sample normalized RiskMetrics exponential weighting

### 3.3 Almgren–Chriss Square-Root Liquidity Model (`adv_window = 30`)

Preserves actual fractional trading days by default (`floor_to_one_day=False`):

$$
\text{Days to Exit}_i = \frac{\text{Shares}_i}{0.20 \times \text{ADV}_{30, i}}, \qquad
\text{Expected Slippage}_i = 0.05 + 0.5 \times \sigma_i \times \sqrt{\frac{\text{Shares}_i}{\text{ADV}_{30, i}}}
$$

*Note: Slippage is an illustrative heuristic (5 bps retail spread baseline + square-root impact), not a guaranteed broker execution quote.*

### 3.4 Risk Parity Solvers

1. **1-Step Damped Heuristic (`rebalance_heuristic_1step`):** Uses a bounded square-root multiplier (neutral `1.0x` for `RC_i <= 0`, capped `1.5x` for `0 < RC_i < 1`), projected onto `[w_min, w_max]`:

$$
\text{multiplier}_i = \mathrm{clip}\left(\sqrt{\frac{\text{Target RC}}{\text{RC}_i}}, \; 0.5, \; 2.0\right)
$$

2. **Exact Unconstrained Risk Parity (`solve_risk_parity_ccd`):** Spinu (2013) Cyclical Coordinate Descent solving $\min_{x > 0} \frac{1}{2} x^T \Sigma x - \sum_i b_i \ln(x_i)$ with exact updates (no clamping on $x_i$):

$$
c_i = (\mathbf{\Sigma} x)_i - \Sigma_{ii} x_i, \qquad
x_i \leftarrow \frac{-c_i + \sqrt{c_i^2 + 4 \Sigma_{ii} b_i}}{2 \Sigma_{ii}}, \qquad
w = \frac{x}{\sum_j x_j}
$$

3. **Liquidity-Constrained Risk Parity (`solve_liquidity_constrained_risk_parity`):** SLSQP minimizing $\sum_i (\text{RC}_i(w) - 100 b_i)^2$ subject to $\sum_i w_i = 1$ and $0 \le w_i \le u_i$, where:

$$
u_i = \min\left(w_{\max},\; \frac{0.20 \cdot \text{ADV}_{30, i} \cdot d_{\max} \cdot P_i}{V}\right)
$$

### 3.5 Tail Risk, Ratios, Health Score & Monte Carlo
- **Historical VaR / CVaR (95%, 1-day):** Non-negative loss percentages; CVaR averages tail returns at or below the 5th-percentile cutoff (`CVaR₉₅ >= VaR₉₅ >= 0`). Parametric Normal VaR is computed alongside.
- **Annualized Ratios (252 trading days):** Currency-matched Sharpe, Sortino (downside deviation vs. daily `r_f`), and Calmar ratios.
- **Composite 0–100 Health Score (`calculate_portfolio_health_score`):**
  - *Concentration (0–25):* Scale-invariant Risk-Based Effective N (`n_eff = 1 / sum(rc_norm^2)`), normalized diversification ratio `div_ratio = (n_eff - 1) / (N - 1)` for `N >= 2`, scored as `25 * (div_ratio ** 1.5)`.
  - *Liquidity (0–25):* `15 * max(0, 1 - max_days_to_exit / 10) + 10 * max(0, 1 - max_slippage_pct / 2)` (using `floor_to_one_day=False`).
  - *Tail Risk (0–25):* Linear decay on daily 95% CVaR from `25` pts (`<= 1.0%`) to `0` pts (`>= 5.0%`).
  - *Efficiency (0–25):* Piecewise linear Sharpe mapping (`-0.5 → 0`, `0.0 → 8`, `1.0 → 18`, `>= 2.0 → 25`).
  - *Hard-Limit Rating Gate:* Caps score at `<= 34.9` (`High Risk`) if `n_eff < 1.5`, `CVaR95 >= 5.0%`, or `max_days_to_exit >= 10.0`; caps at `<= 54.9` (no better than `Fragile`) if `(N >= 4 and top2_rc_pct >= 75%)`, `Sharpe < 0`, or `max_days_to_exit >= 5.0`. Otherwise: `>= 75` `Resilient`, `55–74.9` `Moderate`, `35–54.9` `Fragile`, `< 35` `High Risk`.
- **Monte Carlo Simulation:** 1,000 correlated 60-day paths via Cholesky factorization $L = \mathrm{chol}(\mathbf{\Sigma}_{\text{PSD}})$ with spectral clipping $\max(\lambda_i, 10^{-8})$ for robustness.

---

## 4. Empirical Highlights (`2019-01-01` to `2026-06-29`, Net of Slippage)

Generated deterministically by `python experiments/run_paper_experiments.py` on a 12-asset universe (`AAPL`, `MSFT`, `NVDA`, `TSLA`, `JPM`, `JNJ`, `XOM`, `IWM`, `IJR`, `TLT`, `GLD`, `XLU`; 1,882 out-of-sample trading days, 89 monthly rebalances):

| Strategy | Ann. Return (%) | Ann. Vol (%) | Sharpe | Sortino | Max DD (%) | CVaR₉₅ (%) | Avg. Turnover (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Equal Weight (1/N) | 25.57 | 18.61 | 1.074 | 1.533 | -31.61 | 2.72 | 2.67 |
| 1-Step Heuristic | 17.04 | 12.70 | 0.947 | 1.337 | -22.71 | 1.86 | 2.83 |
| Exact CCD RP (Sample) | 15.31 | 11.45 | 0.910 | 1.282 | -19.78 | 1.69 | 2.85 |
| **Liq.-Constrained RP (LW)** | **16.36** | **11.84** | **0.960** | **1.354** | **-20.36** | **1.75** | **2.79** |

Full crisis stress-test tables (`2008_gfc`, `2020_covid`, `2025_ai_selloff`), LaTeX exports, and figures are documented in [docs/REPORT.md](docs/REPORT.md) and stored in `experiments/`.

---

## 5. How to Run Locally

### 5.1 Installation
Ensure Python 3.10+ is installed:
```bash
pip install -r requirements.txt
```

### 5.2 Streamlit Web Application
```bash
streamlit run app.py
```

### 5.3 Command-Line Interface (CLI)
```bash
# Default portfolio (data/portfolio.csv, USD, 252d lookback, Ledoit-Wolf)
python project.py

# Backward-compatible positional args
python project.py data/portfolio.csv EUR

# Optional flags: crisis presets, custom dates, covariance method
python project.py --preset 2008_gfc
python project.py data/portfolio.csv USD --start 2020-01-01 --end 2020-06-30 --cov ewma
python project.py data/portfolio.csv USD --cov sample
```

### 5.4 Reproducible Paper Experiments
```bash
python experiments/run_paper_experiments.py
```

### 5.5 Automated Testing & Static Checks
Run the offline test suite (34 unit tests, 0 network dependencies):
```bash
pytest -v
```

Optional live Yahoo Finance smoke tests:
```bash
# PowerShell
$env:RUN_ONLINE_SMOKE="1"; pytest tests/test_smoke.py -v

# Bash
RUN_ONLINE_SMOKE=1 pytest tests/test_smoke.py -v
```

---

## 6. How to Use the Application

> **Live App:** [Visit Live App](https://risk-ghost-stock-analyzer-a2gmf7buzk5ms6icvqludo.streamlit.app/)

#### Step 1 — Build Your Portfolio Directly on the Home Page
- Use the inline **data editor** to edit tickers/shares directly, **or** search by company name or exact ticker in **Add Stock Inline → Search Company or Ticker**.
- Pick the exact listing from **Select Exact Match** (showing share class, exchange, and currency — e.g., `GOOGL` Class A Voting vs. `GOOG` Class C Non-Voting), enter **Shares**, and click **Add Stock** (or **Update / Sum Shares** if already held).
- Alternatively, open **Import Portfolio from CSV** or click a **one-click preset** (`2008 GFC`, `2020 COVID-19`, `Jan 2025 AI Selloff`, `Tech Giants (US)`, `Global Mixed FX`).

#### Step 2 — Choose Analysis Parameters
- Select **Base Currency** (`USD`, `EUR`, `GBP`, `INR`, `JPY`, `CAD`, `AUD`, `CHF`), **Lookback Window** (`60d`, `126d`, `252d`, `504d`), and **Covariance Method** (`Ledoit-Wolf`, `Sample`, `EWMA`).
- Liquidity ADV automatically uses the trailing 30 trading days.

#### Step 3 — Review Health Score, Tail Risk & Concentration
- Inspect the **0–100 Composite Health Score** (`Resilient`, `Moderate`, `Fragile`, or `High Risk`) and its 4 sub-score bars (`Concentration`, `Liquidity`, `Tail Risk`, `Efficiency`).
- Check **Total Valuation**, **Annualized Volatility**, **Top 2 Risk Concentration**, **Liquidity Profile**, **95% Historical VaR / CVaR**, and currency-matched **Sharpe / Sortino Ratios**.

#### Step 4 — Compare Risk Attribution, Drawdowns & Actions
- Analyze the **Capital Weight % vs. True Risk Contribution %** bar chart, **Correlation Matrix**, **Historical Drawdown** trajectories, and **Liquidity Matrix** (2-decimal slippage ticks and auto-scaled sub-0.5d x-axis).
- Review the plain-English **Risk Parity Solver Comparison** table (`Current Money %`, `Current Risk %`, `Suggested Target %`, and `Action`: `Trim`, `Add`, or `Hold`), and optionally expand **View Technical Solver Comparison** to inspect 1-Step Heuristic vs. Exact CCD vs. Constrained RP side by side.
- Download the full diagnostic table as CSV.

#### Step 5 — Explore Monte Carlo, Discovery & Methodology
- Inspect the **60-day Covariance-Aware Monte Carlo** fan chart and 5th / 50th / 95th percentile bounds.
- Use **Company Discovery** for expanded multi-listing searches and **Methodology & Disclosures** for complete formulas and provider notices.

---

## 7. Regulatory & Provider Disclosures
- **Data Source:** Market data is fetched online via `yfinance`.
- **Unofficial Status:** `yfinance` is an unofficial community library and is neither affiliated with nor endorsed by Yahoo Inc.
- **Redistribution Terms:** Open-source licensing of this software does not grant unrestricted redistribution rights to underlying financial data. Quotes and heuristic indicators are intended solely for personal research, educational diagnostic analysis, and quantitative finance study.

---

## 8. License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
