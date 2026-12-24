# Risk Ghost: Exposing Latent Concentration Risk and Market Impact in Multi-Asset Portfolio Construction

**Author:** Omkar M. Mhatre  
**Repository:** `OmkarMhatre007/Risk-Ghost-Stock-Analyzer`

---

## Abstract

Consumer portfolio interfaces almost universally report nominal capital weights ($w_i$) and last-traded screen prices. This representation masks two structural risk failures: **latent concentration risk**, in which volatile and positively correlated assets dominate total portfolio variance despite equal capital allocation, and **liquidity illusion**, in which screen prices are conflated with executable liquidation prices regardless of Average Daily Volume (ADV).

This report documents **Risk Ghost**, an open-source quantitative diagnostic and rolling walk-forward backtesting platform implemented in Python. The system combines Euler homogeneous risk decomposition, Ledoit–Wolf shrinkage covariance estimation, Almgren–Chriss square-root execution slippage modeling, exact unconstrained Risk Parity via Spinu (2013) Cyclical Coordinate Descent (CCD), and liquidity-constrained Risk Parity via Sequential Least Squares Programming (SLSQP). Across an out-of-sample walk-forward evaluation (`2019-01-01` to `2026-06-29`, 1,882 trading days, 89 monthly rebalances, net of execution slippage) on a 12-asset multi-class universe, equal-weight allocation achieved higher raw annualized return (25.57%) during a technology-led bull cycle but incurred **18.61% annualized volatility**, **-31.61% maximum drawdown**, and **2.72% daily 95% CVaR**. By contrast, liquidity-constrained Risk Parity with Ledoit–Wolf shrinkage reduced annualized volatility to **11.84%**, compressed maximum drawdown to **-20.36%**, lowered daily 95% CVaR to **1.75%**, and improved risk-adjusted efficiency over both the 1-step heuristic (Sharpe 0.960 vs. 0.947) and unconstrained sample-covariance CCD (0.960 vs. 0.910). Across three historical stress-test episodes (`2008_gfc`, `2020_covid`, `2025_ai_selloff`), Risk Parity variants consistently cut realized volatility, tail loss, and peak-to-trough drawdowns relative to equal capital allocation.

---

## 1. Introduction

Standard retail brokerage dashboards summarize diversification through nominal capital weights:

$$w_i = \frac{\text{Capital}_i}{\sum_{j=1}^{n} \text{Capital}_j}$$

This metric treats a dollar allocated to a low-volatility Treasury ETF as equivalent in risk to a dollar allocated to a high-beta equity. Two recurring failure modes motivate a risk- and liquidity-aware diagnostic:

### 1.1 Latent Concentration Risk
Equal capital allocation across correlated, high-volatility equities routinely concentrates 50%–80% of portfolio variance in a small subset of holdings. The March 2021 default of Archegos Capital Management—where correlated, leveraged equity exposures triggered over \$10 billion in realized counterparty losses—illustrates how nominal breadth fails to protect against covariance-driven tail losses.

### 1.2 Liquidity Risk and Execution Slippage
Screen prices reflect marginal trade sizes rather than full-position liquidation capacity. Unwinding positions large relative to ADV forces execution across multiple trading sessions and drives adverse price impact. The August 2012 Knight Capital loss (\$440 million realized within 45 minutes while unwinding unintended inventory) underscores the cost of ignoring market depth.

---

## 2. Related Work

- **Euler Risk Decomposition & Risk Parity:** Euler's theorem for degree-1 homogeneous functions decomposes portfolio volatility linearly across holdings. Risk Parity (Dalio, 1996; Roncalli, 2013) replaces equal capital budgeting with equal risk budgeting; Spinu (2013) and Griveau-Billion et al. (2013) formulated unconstrained Risk Parity as a strictly convex minimization solved efficiently by Cyclical Coordinate Descent.
- **Shrinkage Covariance Estimation:** Ledoit & Wolf (2004) showed that sample covariance matrices suffer substantial estimation error in finite samples and introduced optimal linear shrinkage toward a structured target to improve conditioning and out-of-sample stability.
- **Market Microstructure:** Almgren & Chriss (2000) formalized temporary and permanent execution impact as a function of participation rate and asset volatility. Institutional desks commonly bound daily trading volume to 10%–20% of ADV to contain nonlinear impact.

---

## 3. Mathematical Methodology

Every formula below mirrors the exact Python implementation in `src/analytics.py`, `src/data_provider.py`, and `src/backtester.py`.

```mermaid
flowchart TD
    Data["Historical Market Data (yfinance)"] --> FX["Base Currency FX & Subunit Normalization"]
    FX --> Rets["Daily Simple Returns (Full Window, default 252d)"]
    FX --> ADV["Trailing ADV Window (default 30d)"]
    Rets --> Cov["Covariance Estimation (Ledoit-Wolf / Sample / EWMA)"]
    Cov --> Euler["Euler Risk Decomposition (MRC, CRC, RC %)"]
    Cov --> Solvers["Solvers: 1-Step Heuristic | Spinu CCD | SLSQP ADV-RP"]
    ADV --> Impact["Almgren-Chriss Slippage & Fractional Days to Exit"]
    ADV --> Solvers
    Rets --> Tail["Tail Risk (VaR/CVaR) & Ratios (Sharpe/Sortino/Calmar)"]
```

### 3.1 Covariance Estimation (`estimate_covariance`)
From daily simple returns $r_t = (P_t - P_{t-1}) / P_{t-1}$ over the full estimation window (default `lookback_days = 252`), three symmetric estimators are supported:

1. **Sample Covariance (`"sample"`):** Unbiased sample covariance (`ddof=1`).
2. **Ledoit–Wolf Shrinkage (`"ledoit_wolf"`, default):** Optimal linear shrinkage toward a scaled identity target via `sklearn.covariance.LedoitWolf().fit(returns).covariance_`.
3. **Exponentially Weighted Moving Average (`"ewma"`):** Finite-sample normalized RiskMetrics weighting with decay $\lambda \in (0, 1)$ (default $\lambda = 0.94$):

$$X_t = r_t - \bar{r}, \qquad w_t = \frac{(1 - \lambda)\lambda^{T - 1 - t}}{\sum_{s=0}^{T-1}(1 - \lambda)\lambda^{T - 1 - s}}, \qquad \Sigma_{\text{EWMA}} = \sum_{t=0}^{T-1} w_t X_t X_t^T$$

### 3.2 Euler Homogeneous Risk Decomposition (`calculate_risk_contribution`)
Given normalized weights $w \in \mathbb{R}^n$ and covariance $\Sigma \in \mathbb{R}^{n \times n}$, portfolio volatility $\sigma_p = \sqrt{w^T \Sigma w}$ is homogeneous of degree 1:

$$\text{MRC}_i = \frac{(\Sigma w)_i}{\sigma_p}, \qquad \text{CRC}_i = w_i \cdot \text{MRC}_i, \qquad \sum_{i=1}^{n} \text{CRC}_i = \sigma_p$$

$$RC_i = \frac{\text{CRC}_i}{\sigma_p} \times 100 = \frac{w_i (\Sigma w)_i}{w^T \Sigma w} \times 100, \qquad \sum_{i=1}^{n} RC_i = 100$$

Note that negative cross-asset covariance can produce legitimate negative risk contributions ($RC_i < 0$), identifying empirical portfolio hedges.

### 3.3 Market Impact & Days to Liquidate (`calculate_market_impact`)
Liquidity metrics use a **trailing 30 trading-day ADV window** (`adv_window = 30`, decoupled from the covariance estimation window):

$$\text{ADV}_{i} = \frac{1}{W_{\text{adv}}} \sum_{s=t-W_{\text{adv}}}^{t-1} V_{i, s}, \qquad W_{\text{adv}} = 30$$

By default (`floor_to_one_day = False`), actual fractional trading days are preserved without imposing a 1-day floor (an optional `floor_to_one_day = True` flag exists for legacy reporting):

$$\text{Days to Exit}_i = \frac{Q_i}{0.20 \times \text{ADV}_i}$$

Expected execution slippage (in percentage points) applies the Almgren–Chriss square-root heuristic with a 0.05% (5 bps) retail bid–ask spread baseline, where $\sigma_i$ denotes daily volatility expressed in percentage points (i.e., $100 \times \sigma_{\text{daily}, i}$ when $\sigma_{\text{daily}, i} \le 1.0$):

$$\text{Expected Slippage}_i = 0.05 + 0.5 \times \sigma_i \times \sqrt{\frac{Q_i}{\text{ADV}_i}}$$

*Disclosure:* Slippage is an illustrative market-impact heuristic rather than a live broker execution quote.

### 3.4 Risk-Balancing Heuristic & Exact Risk Parity Solvers

Three allocation algorithms are implemented and compared side by side:

1. **1-Step Damped Heuristic Baseline (`rebalance_heuristic_1step`, alias of `rebalance_to_equal_risk`):**
   With target risk share $RC^* = 100 / n$, each holding receives a bounded multiplier $m_i$ that never inverts non-positive risk contributions:

$$
m_i = \begin{cases} 1.0, & RC_i \le 0 \\ 1.5, & 0 < RC_i < 1.0 \\ \mathrm{clip}\left(\sqrt{\frac{RC^*}{RC_i}},\; 0.5,\; 2.0\right), & RC_i \ge 1.0 \end{cases}
$$

   Raw weights $w_i^{\text{raw}} = w_i m_i / \sum_j w_j m_j$ are iteratively projected onto `[eff_min, eff_max]` summing to 1.0, where `eff_max = max(w_max, 1.05 / n)` and `eff_min = min(w_min, 0.95 / n)`.

2. **Exact Unconstrained Risk Parity (`solve_risk_parity_ccd`):**
   Implements Spinu (2013) / Griveau-Billion et al. (2013) Cyclical Coordinate Descent on the strictly convex objective in unnormalized coordinates $x > 0$ (no clamping applied to $x_i$):

$$
\min_{x > 0} \; \frac{1}{2} x^T \Sigma x - \sum_{i=1}^{n} b_i \ln(x_i)
$$

   with exact coordinate updates for each $i = 1, \dots, n$:

$$
c_i = (\Sigma x)_i - \Sigma_{ii} x_i, \qquad x_i \leftarrow \frac{-c_i + \sqrt{c_i^2 + 4 \Sigma_{ii} b_i}}{2 \Sigma_{ii}}
$$

   At convergence, weights are normalized as $w = x / \sum_j x_j$, verifying $\max_i |RC_i(w) - b_i| < \text{tol}$.

3. **Liquidity-Constrained Risk Parity (`solve_liquidity_constrained_risk_parity`):**
   Computes per-asset ADV upper bounds in base currency for portfolio value $V$ and maximum exit horizon $d_{\max}$ (default 5.0 trading days, `max_weight = 0.30`):

$$
u_i^{\text{adv}} = \frac{0.20 \cdot \text{ADV}_i \cdot d_{\max} \cdot P_i}{V}, \qquad u_i = \min(w_{\max}, u_i^{\text{adv}})
$$

   If $\sum_i u_i < 1.0$, the solver relaxes `max_weight` proportionally across assets with ADV headroom when $\sum_i u_i^{\text{adv}} \ge 1.0$; if even aggregate ADV capacity falls below 1.0, it scales bounds proportionally to restore feasibility and emits a `RuntimeWarning`. Normalized weights are solved via `scipy.optimize.minimize(..., method="SLSQP")`:

$$
\min_{w} \sum_{i=1}^{n} \bigl(RC_i(w) - 100 b_i\bigr)^2 \quad \text{s.t.} \quad \sum_{i=1}^{n} w_i = 1, \quad 0 \le w_i \le u_i
$$

### 3.5 Tail Risk & Currency-Matched Performance Ratios
- **Historical VaR & CVaR (`calculate_var_cvar`, $\alpha = 1 - \text{confidence}$):**

$$
\text{cutoff} = \mathrm{percentile}(r, 100\alpha), \quad \text{VaR} = \max(0, -100 \cdot \text{cutoff}), \quad \text{CVaR} = \max\left(0, -100 \cdot \mathrm{mean}(r \mid r \le \text{cutoff})\right)
$$

  Parametric Normal VaR is computed alongside as $\max(0, -100(\mu + \Phi^{-1}(\alpha)\sigma))$.

- **Risk-Adjusted Ratios (`calculate_risk_adjusted_ratios`, 252 trading days/yr):**
  Using currency-matched annual risk-free rates (`USD`: 4.5%, `INR`: 6.5%, `EUR`: 3.0%, `GBP`: 4.5%), daily rate `r_f_daily = r_f / 252`, and excess return `e_t = r_t - r_f_daily`:

$$
\text{Sharpe} = \frac{\bar{e}}{\sigma_r}\sqrt{252}, \qquad \text{Sortino} = \frac{\bar{e}}{\sqrt{\mathrm{mean}(\min(e_t, 0)^2)}}\sqrt{252}, \qquad \text{Calmar} = \frac{\text{Ann. Return}}{|\text{MDD}|}
$$

- **Maximum Drawdown (`calculate_max_drawdown`):**

$$
\text{MDD} = \min_t \frac{P_t - \max_{0 \le \tau \le t} P_\tau}{\max_{0 \le \tau \le t} P_\tau} \times 100
$$

- **Monte Carlo Simulation (`run_monte_carlo`):** Generates 1,000 correlated 60-day paths via Cholesky factorization $\Sigma = LL^T$ (with eigenvalue clipping $\max(\lambda_i, 10^{-8})$ if empirical noise produces a non-PSD matrix).

---

## 4. System Architecture & Interactive Demo

The repository is structured into modular, testable components:

- **`src/data_provider.py`:** Retrieves daily prices, volumes, and metadata online via `yfinance`, normalizes London Stock Exchange pence (`GBp`/`GBX` $\to$ `GBP`), aligns multi-currency FX rates onto mixed-exchange equity calendars via `align_fx_to_calendar()` (date-only normalized union + `.ffill().bfill()` so regional holidays do not introduce spurious missing-FX errors), defines the three historical crisis presets (`CRISIS_PRESETS`), computes trailing 30-day ADV (`calculate_trailing_adv`), and provides dual-class share registry and helper functions (`DUAL_CLASS_GROUPS`, `is_likely_exact_ticker`, `find_dual_class_siblings_in_portfolio`) so `search_company()` surfaces active sibling share classes (e.g., `GOOGL` Class A Voting and `GOOG` Class C Non-Voting) without silently collapsing them.
- **`src/analytics.py`:** Pure NumPy/SciPy/scikit-learn quantitative engine implementing all covariance estimators, Euler risk decomposition, liquidity heuristics, tail-risk and performance ratios, Spinu CCD, SLSQP ADV-constrained Risk Parity, drawdown, and Monte Carlo projections.
- **`src/backtester.py`:** Rolling walk-forward backtest engine enforcing strict causality: at rebalance index $t$, covariance uses $[t - L, t - 1]$, ADV uses $[t - W_{\text{adv}}, t - 1]$, weights apply strictly to day-$t$ returns (`shift(1)` invariant), and Almgren–Chriss slippage is deducted on realized rebalance turnover.
- **`experiments/run_paper_experiments.py`:** Reproducible benchmark script exporting CSV summaries, `booktabs` LaTeX tables, and white-background 300-DPI PDF/PNG figures.
- **`app.py` (Interactive Demo):** Streamlit web application featuring an inline portfolio builder with cached company/ticker search (`@st.cache_data(ttl=300)`), dual-class share disambiguation, direct ticker bypass, duplicate-ticker and same-issuer correlation warnings, one-click historical crisis preset buttons, covariance/lookback selectors, a plain-English 5-column target-allocation action table (`Current Money %`, `Current Risk %`, `Suggested Target %`, `Action`) with a collapsible technical solver comparison (`1-Step Heuristic` vs. `Exact CCD` vs. `Constrained RP`), tail-risk cards, and interactive charts (including 2-decimal slippage formatting, collision-free label spacing, and sub-0.5d x-axis auto-scaling in `src/charts.py`). For usability in the live demo only, `app.py` displays the scale-invariant **0–100 Composite Health Score** (Effective N concentration, fractional-day liquidity, CVaR95 `1% -> 5%` tail-risk decay, piecewise Sharpe efficiency, and an institutional hard-limit rating gate capping ratings at `High Risk` or `Fragile` under severe risk breaches); all empirical comparisons in Section 5 rely strictly on standalone quantitative metrics.
- **`project.py`:** Command-line interface supporting CSV portfolios, custom date ranges (`--start`/`--end`), crisis presets (`--preset`), and covariance choices (`--cov`).
- **`tests/test_project.py`:** Offline automated test suite (34 passing unit tests) verifying mathematical invariants, CCD convergence, ADV cap enforcement, VaR/CVaR ordering, Ledoit–Wolf PSD guarantees, scale-invariant Health Score hard-limit gates, and strict zero-lookahead causality in the walk-forward backtester.

---

## 5. Empirical Results

All results below were generated deterministically by `python experiments/run_paper_experiments.py` using real Yahoo Finance daily data, `$10,000,000` initial capital, monthly rebalancing (every 21 trading days), `lookback_days = 252`, `adv_window = 30`, `max_days_to_exit = 5.0`, `max_weight = 0.30`, and USD risk-free rate `4.5%`. Raw outputs are stored in `experiments/results/` (`walk_forward_summary.csv`, `crisis_stress_summary.csv`, `tables_latex.tex`).

### 5.1 Out-of-Sample Walk-Forward Evaluation (`2019-01-01` to `2026-06-29`)

Universe (12 instruments spanning large-cap equities, small-cap ETFs, bonds, gold, and defensive utilities): `AAPL`, `MSFT`, `NVDA`, `TSLA`, `JPM`, `JNJ`, `XOM`, `IWM`, `IJR`, `TLT`, `GLD`, `XLU` (1,882 out-of-sample trading days, 89 monthly rebalances, warm-up from `2017-12-01`).

| Strategy | Ann. Return (%) | Ann. Vol (%) | Sharpe | Sortino | Calmar | Max DD (%) | VaR₉₅ (%) | CVaR₉₅ (%) | Avg. Turnover (%) | Slip. (bps/yr) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Equal Weight (1/N) | 25.57 | 18.61 | 1.074 | 1.533 | 0.775 | -31.61 | 1.67 | 2.72 | 2.67 | 4.6 |
| 1-Step Heuristic | 17.04 | 12.70 | 0.947 | 1.337 | 0.727 | -22.71 | 1.14 | 1.86 | 2.83 | 4.4 |
| Exact CCD RP (Sample) | 15.31 | 11.45 | 0.910 | 1.282 | 0.754 | -19.78 | 1.05 | 1.69 | 2.85 | 4.4 |
| **Liq.-Constrained RP (LW)** | **16.36** | **11.84** | **0.960** | **1.354** | **0.779** | **-20.36** | **1.06** | **1.75** | **2.79** | **4.3** |

*Findings:*
- Equal-weight achieved the highest raw return (25.57%) because the 2019–2026 sample was heavily propelled by `NVDA` and `TSLA`, but absorbed **18.61% volatility**, **-31.61% max drawdown**, and **2.72% daily CVaR₉₅**.
- Among the three risk-balancing strategies, **Liquidity-Constrained RP (Ledoit–Wolf)** achieved the highest **Sharpe (0.960)**, **Sortino (1.354)**, and **Calmar (0.779)** ratios—outperforming both the 1-step heuristic and exact sample-covariance CCD while incurring the lowest annual slippage drag (4.3 bps/yr) and turnover (2.79%).
- Exact CCD RP (Sample) delivered the lowest overall volatility (11.45%), max drawdown (-19.78%), and CVaR₉₅ (1.69%).
- Publication figures: `experiments/figures/equity_curves.pdf` and `experiments/figures/drawdown_comparison.pdf`.

### 5.2 Historical Crisis Stress Tests (252-Day Trailing Warm-Up)

Each preset uses era-valid tickers (no post-crisis IPOs) with a 252-day trailing warm-up prior to crisis onset. Pre-crash Euler concentration diagnostics are shown in `experiments/figures/pre_crash_concentration.pdf`.

| Crisis (Eval Window) | Strategy | Cum. Net (%) | Ann. Vol (%) | Sharpe | Max DD (%) | CVaR₉₅ (%) | Avg. Turnover (%) | Slip. Drag (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **2008 GFC** (`2008-01-02`–`2009-06-29`) | Equal Weight (1/N) | -20.69 | 27.50 | -0.594 | -37.92 | 3.97 | 3.17 | 0.06 |
| | 1-Step Heuristic | -11.78 | 17.55 | -0.647 | -23.95 | 2.40 | 3.34 | 0.07 |
| | Exact CCD RP (Sample) | -7.76 | 13.49 | -0.643 | -17.30 | 1.76 | 2.58 | 0.05 |
| | Liq.-Constrained RP (LW) | -10.96 | 17.02 | -0.627 | -23.56 | 2.35 | 3.09 | 0.06 |
| **2020 COVID-19** (`2020-01-02`–`2020-06-29`) | Equal Weight (1/N) | 17.79 | 56.38 | 0.864 | -44.03 | 9.23 | 7.64 | 0.07 |
| | 1-Step Heuristic | 4.95 | 49.19 | 0.434 | -42.60 | 8.54 | 4.13 | 0.03 |
| | Exact CCD RP (Sample) | 13.88 | 27.35 | 1.051 | -27.30 | 4.54 | 6.18 | 0.04 |
| | Liq.-Constrained RP (LW) | 11.74 | 41.99 | 0.725 | -37.47 | 7.23 | 6.68 | 0.05 |
| **2025 AI Selloff** (`2024-11-01`–`2025-03-28`) | Equal Weight (1/N) | -4.11 | 36.53 | -0.290 | -21.66 | 6.20 | 4.97 | 0.03 |
| | 1-Step Heuristic | -2.30 | 22.28 | -0.449 | -12.99 | 3.68 | 5.71 | 0.03 |
| | Exact CCD RP (Sample) | -1.32 | 18.35 | -0.462 | -9.87 | 2.98 | 3.56 | 0.02 |
| | Liq.-Constrained RP (LW) | -2.50 | 21.65 | -0.494 | -12.92 | 3.66 | 3.36 | 0.02 |

*Key observations:*
- In the **2008 GFC**, `XLF` and `XLE` drove disproportionate pre-crash risk while `TLT` carried negative risk contribution. Risk Parity strategies reduced peak-to-trough drawdown from **-37.92%** (equal weight) to **-17.30%** (Exact CCD) and **-23.56%** (Liq.-Constrained RP), cutting daily CVaR₉₅ nearly in half.
- In the **2020 COVID-19** shock, `NVDA` and `TSLA` dominated pre-crash risk; Exact CCD halved annualized volatility (27.35% vs. 56.38%), cut drawdown from -44.03% to -27.30%, and led all strategies in Sharpe (1.051).
- In the **2025 AI & Power Selloff**, `NVDA`, `AVGO`, `VST`, and `CEG` exhibited elevated pre-crash Euler risk shares; all three risk-balancing approaches cut drawdown from -21.66% to between -9.87% and -12.99% and lowered daily CVaR₉₅ from 6.20% to 2.98%–3.68%.

---

## 6. Limitations & Survivorship Bias

1. **Survivorship Bias:** The 2019–2026 walk-forward universe comprises ETFs and large-cap equities that remained continuously listed through June 2026. Although the crisis presets select era-valid tickers (e.g., omitting `TSLA` from `2008_gfc`), delisted equities and bankrupt firms are not represented in the historical Yahoo Finance feed, which can bias long-horizon return estimates upward.
2. **Data Provider Limitations:** `yfinance` is an unofficial community interface subject to rate limits, dividend/split retroactive adjustments, and occasional missing volume bars. It is suitable for research and diagnostics rather than regulated trade execution.
3. **Static Covariance & Gaussian Assumptions:** Historical covariance and Cholesky-based Monte Carlo assume stationary return distributions and underestimate fat-tail kurtosis, volatility clustering, and sudden correlation convergence during systemic crises.
4. **Heuristic Market Impact:** The Almgren–Chriss square-root formula uses a fixed 5 bps spread floor and symmetric impact coefficient; it omits intraday order-book depth, dark-pool liquidity, auction imbalances, and temporary vs. permanent impact decay.
5. **Fixed Risk-Free Rate & Zero Taxes/Fees:** Performance ratios apply a constant currency-matched risk-free rate across each backtest window rather than historical Treasury bill yields, and net returns exclude taxes, borrow costs, and brokerage commissions.
6. **Feasibility Relaxation:** Because `solve_liquidity_constrained_risk_parity` caps individual weights at `max_weight = 0.30` and ADV exit capacity, highly concentrated or small-count portfolios ($N \le 3$) can cause $\sum u_i < 1.0$, triggering proportional relaxation of `max_weight` (documented via `RuntimeWarning`).

---

## 7. AI-Assistance Disclosure

AI coding assistance was used to draft and refactor code modules, unit tests, experiment scripts, and documentation formatting during development. All mathematical formulations, backtest causality guarantees, executed empirical outputs, and interpretations were verified by running automated unit tests and deterministic experiment scripts against live retrieved market data.

---

## 8. References

1. Almgren, R., & Chriss, N. (2000). *Optimal Execution of Portfolio Transactions*. Journal of Risk, 3(2), 5–39.
2. Dalio, R. (1996). *The All Weather Story*. Bridgewater Associates Whitepaper.
3. Griveau-Billion, T., Richard, J.-C., & Roncalli, T. (2013). *A Fast Algorithm for Computing High-Dimensional Risk Parity Portfolios*. SSRN Working Paper 2325255.
4. Ledoit, O., & Wolf, M. (2004). *A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices*. Journal of Multivariate Analysis, 88(2), 365–411.
5. Prudential Regulation Authority & Financial Conduct Authority (2021). *Supervisory Review of the Default of Archegos Capital Management*. Bank of England / FCA Joint Report.
6. Roncalli, T. (2013). *Introduction to Risk Parity and Budgeting*. Chapman and Hall/CRC Financial Mathematics Series.
7. Spinu, F. (2013). *An Algorithm for Computing Risk Parity Weights*. SSRN Working Paper 2297383.
8. U.S. Securities and Exchange Commission (2013). *In the Matter of Knight Capital Americas LLC*. Administrative Proceeding File No. 3-15570.
