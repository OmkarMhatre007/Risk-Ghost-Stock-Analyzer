"""
Quantitative Portfolio Analytics & Risk Engine for Risk Ghost.

Implements:
- Euler homogeneous risk decomposition (Marginal, Component, and Percentage Risk Contribution).
- Almgren-Chriss square-root heuristic liquidity analysis (ADV and days to exit).
- Covariance estimation (Ledoit-Wolf shrinkage, sample, and EWMA).
- Tail risk metrics (Historical VaR, Historical CVaR / Expected Shortfall, Parametric Normal VaR).
- Currency-matched risk-adjusted ratios (Sharpe, Sortino, Calmar).
- Illustrative 1-step risk-balancing adjustment heuristic (`rebalance_heuristic_1step`).
- Exact unconstrained Risk Parity via Spinu (2013) Cyclical Coordinate Descent (CCD).
- Liquidity-constrained Risk Parity via SLSQP optimization.
- Composite 0-100 portfolio health score heuristic.
- Maximum drawdown calculation.
- Covariance-aware multivariate Monte Carlo scenario analysis.
"""

import math
import warnings
from typing import Dict, List, Optional, Tuple, TypedDict
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.covariance import LedoitWolf


class RiskAdjustedRatios(TypedDict):
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: Optional[float]
    annualized_return_pct: float
    annualized_volatility_pct: float
    rf_annual: float


class HealthScoreResult(TypedDict):
    total_score: float
    concentration_score: float
    liquidity_score: float
    tail_risk_score: float
    efficiency_score: float
    top2_rc_pct: float
    n_eff: float
    div_ratio: float
    rating: str
    formula_note: str

DEFAULT_RISK_FREE_RATES: Dict[str, float] = {
    "USD": 0.045,
    "INR": 0.065,
    "EUR": 0.030,
    "GBP": 0.045,
}


def calculate_risk_contribution(weights: np.ndarray, cov_matrix: np.ndarray) -> np.ndarray:
    """
    Computes Percentage Risk Contribution (RC %) using Euler's decomposition.
    
    Mathematical formula:
        sigma_p = sqrt(w.T @ Sigma @ w)
        MRC = (Sigma @ w) / sigma_p
        CRC_i = w_i * MRC_i = w_i * (Sigma @ w)_i / sigma_p
        RC_%_i = (CRC_i / sigma_p) * 100 = (w_i * (Sigma @ w)_i / sigma_p^2) * 100
        
    Invariant:
        sum(RC_%_i) == 100.0% (for positive portfolio variance)
    """
    w = np.array(weights, dtype=float)
    cov = np.array(cov_matrix, dtype=float)

    if w.ndim != 1:
        raise ValueError("Weights must be a 1D array.")
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("Covariance matrix must be a 2D square matrix.")
    if len(w) != cov.shape[0]:
        raise ValueError(f"Dimension mismatch: {len(w)} weights vs {cov.shape[0]}x{cov.shape[1]} covariance matrix.")

    port_var = float(w @ cov @ w)
    if port_var <= 0.0:
        return np.zeros(len(w))

    port_vol = math.sqrt(port_var)
    mrc = (cov @ w) / port_vol
    crc = w * mrc
    rc_pct = (crc / port_vol) * 100.0
    return rc_pct


def calculate_component_risk_contributions(weights: np.ndarray, cov_matrix: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Returns:
        portfolio_vol: Total portfolio volatility sigma_p
        mrc: Marginal Risk Contributions vector
        crc: Component Risk Contributions vector (reconciles sum(crc) == sigma_p)
    """
    w = np.array(weights, dtype=float)
    cov = np.array(cov_matrix, dtype=float)
    port_var = float(w @ cov @ w)
    if port_var <= 0.0:
        return 0.0, np.zeros(len(w)), np.zeros(len(w))

    port_vol = math.sqrt(port_var)
    mrc = (cov @ w) / port_vol
    crc = w * mrc
    return port_vol, mrc, crc


def calculate_market_impact(
    shares_owned: float,
    adv: float,
    volatility: float,
    floor_to_one_day: bool = False,
) -> Tuple[float, float]:
    """
    Computes heuristic liquidity metrics:
    1. Days to Exit: Estimated trading days assuming an institutional 20% ADV volume
       participation cap: Days = Shares / (0.20 * ADV).
       Preserves actual fractional trading days unless floor_to_one_day=True.
    2. Expected Slippage %: Almgren-Chriss square-root market impact heuristic with
       a 0.05% (5 bps) baseline retail bid-ask spread assumption:
       Slippage % = 0.05 + 0.5 * vol_pct * sqrt(Shares / ADV)

    Note: These are educational heuristic estimates, not guaranteed execution broker quotes.
    """
    if shares_owned < 0:
        raise ValueError("Shares owned cannot be negative")
    if shares_owned == 0:
        return 0.0, 0.0
    if adv <= 0:
        raise ValueError("ADV must be positive")
    if volatility < 0:
        raise ValueError("Volatility cannot be negative")

    raw_days = shares_owned / (0.20 * adv)
    days_to_exit = max(1.0, raw_days) if floor_to_one_day else raw_days

    vol_pct = volatility * 100.0 if volatility <= 1.0 else volatility
    slippage_pct = 0.05 + 0.5 * vol_pct * math.sqrt(shares_owned / adv)

    return round(float(slippage_pct), 2), float(days_to_exit)


def format_days_to_exit(days: float) -> str:
    """Formats estimated days to exit for clear UI display without deceptive rounding."""
    if days == 0.0:
        return "0.0 d"
    if days < 0.01:
        return "< 0.01 d"
    if days < 0.1:
        return f"{days:.3f} d"
    if days < 1.0:
        return f"{days:.2f} d"
    return f"{days:.1f} d"


def rebalance_to_equal_risk(
    risk_contributions: np.ndarray,
    weights: np.ndarray,
    max_weight: float = 0.30,
    min_weight: float = 0.01,
) -> np.ndarray:
    """
    Illustrative heuristic risk-balancing adjustment toward equal risk contribution.

    Mathematical Design & Constraints:
    - Never directly inverts negative or near-zero risk contributions.
    - Assets acting as hedges (RC <= 0) or negligible risk contributors (RC < 1%)
      do not receive explosive scaling; their multipliers remain neutral.
    - Assets with excessive risk contribution (RC > Target) receive dampening multipliers.
    - Assets with modest positive risk contribution (0 < RC < Target) receive bounded scaling.
    - Uses a damped square-root ratio: multiplier = clip(sqrt(target_rc / rc_i), 0.5, 2.0).
    - Enforces position bounds: w_min <= w_i <= w_max (with w_max >= 1.05 / N).
    - Iteratively normalizes so sum(w_i) == 1.0000.

    Important: This is an illustrative heuristic adjustment, NOT an exact non-linear equal-risk optimizer.
    """
    rc = np.array(risk_contributions, dtype=float)
    w = np.array(weights, dtype=float)

    if len(rc) == 0 or len(w) == 0:
        raise ValueError("Inputs cannot be empty")
    if len(rc) != len(w):
        raise ValueError("Risk contributions and weights must have matching length.")

    n = len(rc)
    if n == 1:
        return np.array([1.0], dtype=float)

    target_rc = 100.0 / n
    # Ensure position constraints are mathematically feasible for N assets
    effective_max = max(max_weight, 1.05 / n)
    effective_min = min(min_weight, 0.95 / n)

    multipliers = []
    for r_val in rc:
        if r_val <= 0.0:
            # Asset is an empirical variance reducer / hedge.
            # Do NOT invert negative numbers; keep multiplier neutral (1.0).
            multipliers.append(1.0)
        elif r_val < 1.0:
            # Near-zero positive risk: apply modest capped scaling (max 1.5x)
            multipliers.append(1.5)
        else:
            # Damped square-root scaling ratio
            ratio = math.sqrt(target_rc / r_val)
            multipliers.append(float(np.clip(ratio, 0.5, 2.0)))

    # Compute raw target weights
    w_raw = w * np.array(multipliers)
    if np.sum(w_raw) <= 0:
        w_raw = np.ones(n) / n
    else:
        w_raw = w_raw / np.sum(w_raw)

    # Iterative projection onto [effective_min, effective_max] and sum == 1
    w_adj = w_raw.copy()
    for _ in range(25):
        w_clipped = np.clip(w_adj, effective_min, effective_max)
        excess = 1.0 - np.sum(w_clipped)
        if abs(excess) < 1e-7:
            w_adj = w_clipped
            break
        unconstrained = (w_clipped > effective_min + 1e-6) & (w_clipped < effective_max - 1e-6)
        if not np.any(unconstrained):
            w_adj = w_clipped + excess / n
            break
        w_clipped[unconstrained] += excess * (w_clipped[unconstrained] / np.sum(w_clipped[unconstrained]))
        w_adj = w_clipped

    # Guaranteed normalization
    w_final = w_adj / np.sum(w_adj)
    return np.round(w_final, 6)


# Baseline alias preserving the 1-step heuristic alongside exact optimizers
rebalance_heuristic_1step = rebalance_to_equal_risk


def estimate_covariance(
    returns_df: pd.DataFrame,
    method: str = "ledoit_wolf",
    lam: float = 0.94,
) -> np.ndarray:
    """
    Estimates the daily asset return covariance matrix Sigma.

    Supported methods:
    - "sample": Unbiased sample covariance (ddof=1):
        Sigma = returns_df.cov().values
    - "ledoit_wolf": Ledoit-Wolf linear shrinkage toward a scaled identity matrix
      via `sklearn.covariance.LedoitWolf().fit(returns_df.values).covariance_`.
    - "ewma": Finite-sample normalized RiskMetrics Exponentially Weighted Moving Average
      covariance with decay factor `lam` (0 < lam < 1, default 0.94):
        X_t = r_t - mean(r)
        w_t = ((1 - lam) * lam^(T - 1 - t)) / sum_{s=0}^{T-1} ((1 - lam) * lam^(T - 1 - s))
        Sigma = sum_{t=0}^{T-1} w_t * (X_t @ X_t.T)

    Always returns a symmetric 2D float64 NumPy array.
    """
    if not isinstance(returns_df, pd.DataFrame) or returns_df.empty:
        raise ValueError("returns_df must be a non-empty DataFrame.")
    if len(returns_df) < 2:
        raise ValueError("At least 2 return observations are required to estimate covariance.")

    clean_returns = returns_df.dropna()
    if len(clean_returns) < 2:
        raise ValueError("At least 2 complete return observations are required to estimate covariance.")

    method_key = method.strip().lower()
    if method_key == "sample":
        cov = clean_returns.cov().values.astype(float)
    elif method_key == "ledoit_wolf":
        lw = LedoitWolf().fit(clean_returns.values.astype(float))
        cov = np.asarray(lw.covariance_, dtype=float)
    elif method_key == "ewma":
        if not (0.0 < lam < 1.0):
            raise ValueError("EWMA decay factor `lam` must lie strictly in (0, 1).")
        X = clean_returns.values.astype(float)
        X = X - X.mean(axis=0, keepdims=True)
        T = X.shape[0]
        ages = np.arange(T - 1, -1, -1, dtype=float)
        raw_weights = (1.0 - lam) * (lam ** ages)
        w = raw_weights / np.sum(raw_weights)
        X_weighted = X * np.sqrt(w)[:, np.newaxis]
        cov = X_weighted.T @ X_weighted
    else:
        raise ValueError(
            f"Unsupported covariance estimation method '{method}'. "
            "Choose from 'ledoit_wolf', 'sample', or 'ewma'."
        )

    cov = 0.5 * (cov + cov.T)
    return cov


def calculate_var_cvar(
    portfolio_returns: np.ndarray | pd.Series,
    confidence: float = 0.95,
) -> Dict[str, float]:
    """
    Computes daily tail-risk metrics from decimal portfolio returns (e.g., -0.02 = -2%),
    reporting all losses as non-negative percentages:

    Mathematical formulas (with alpha = 1 - confidence):
        cutoff = percentile(r, alpha * 100)
        historical_var_pct  = max(0, -cutoff * 100)
        historical_cvar_pct = max(0, -mean(r[r <= cutoff]) * 100)
        parametric_var_pct  = max(0, -(mu + Phi^{-1}(alpha) * sigma) * 100)

    where mu = mean(r), sigma = std(r, ddof=1), and Phi^{-1} is the standard normal
    inverse CDF (`scipy.stats.norm.ppf`).

    Invariant:
        historical_cvar_pct >= historical_var_pct >= 0.0
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly between 0 and 1.")

    r = np.asarray(portfolio_returns, dtype=float).ravel()
    r = r[~np.isnan(r)]
    if r.size == 0:
        raise ValueError("portfolio_returns must contain at least one valid observation.")

    alpha = 1.0 - confidence
    cutoff = float(np.percentile(r, alpha * 100.0))
    tail = r[r <= cutoff]

    hist_var_pct = max(0.0, -cutoff * 100.0)
    hist_cvar_pct = max(0.0, -float(np.mean(tail)) * 100.0) if tail.size > 0 else hist_var_pct

    mu = float(np.mean(r))
    sigma = float(np.std(r, ddof=1)) if r.size > 1 else 0.0
    z_alpha = float(norm.ppf(alpha))
    param_var_pct = max(0.0, -(mu + z_alpha * sigma) * 100.0)

    return {
        "confidence": float(confidence),
        "historical_var_pct": float(hist_var_pct),
        "historical_cvar_pct": float(hist_cvar_pct),
        "parametric_var_pct": float(param_var_pct),
    }


def calculate_risk_adjusted_ratios(
    portfolio_returns: np.ndarray | pd.Series,
    rf_annual: float = 0.045,
    max_drawdown_pct: float | None = None,
) -> RiskAdjustedRatios:
    """
    Computes annualized risk-adjusted performance ratios from decimal daily returns
    using 252 trading days per year:

        rf_daily = rf_annual / 252
        excess_t = r_t - rf_daily
        annualized_return_pct = mean(r) * 252 * 100
        annualized_volatility_pct = std(r, ddof=1) * sqrt(252) * 100
        sharpe_ratio = (mean(excess) / std(r, ddof=1)) * sqrt(252)
        downside_dev = sqrt(mean(min(excess, 0)^2))
        sortino_ratio = (mean(excess) / downside_dev) * sqrt(252)
        calmar_ratio = annualized_return_pct / abs(max_drawdown_pct)   (if max_drawdown_pct provided and nonzero)

    If std(r, ddof=1) <= 1e-12, sharpe_ratio is 0.0.
    If downside_dev <= 1e-12, sortino_ratio is 0.0.
    """
    r = np.asarray(portfolio_returns, dtype=float).ravel()
    r = r[~np.isnan(r)]
    if r.size < 2:
        raise ValueError("At least 2 valid return observations are required.")

    trading_days = 252.0
    rf_daily = float(rf_annual) / trading_days
    excess = r - rf_daily
    mean_excess = float(np.mean(excess))
    std_daily = float(np.std(r, ddof=1))

    sharpe_ratio = (mean_excess / std_daily) * math.sqrt(trading_days) if std_daily > 1e-12 else 0.0

    downside = np.minimum(excess, 0.0)
    downside_dev = math.sqrt(float(np.mean(downside ** 2)))
    sortino_ratio = (mean_excess / downside_dev) * math.sqrt(trading_days) if downside_dev > 1e-12 else 0.0

    ann_return_pct = float(np.mean(r)) * trading_days * 100.0
    ann_vol_pct = std_daily * math.sqrt(trading_days) * 100.0

    calmar_ratio: Optional[float] = None
    if max_drawdown_pct is not None:
        mdd_abs = abs(float(max_drawdown_pct))
        if mdd_abs > 1e-12:
            calmar_ratio = ann_return_pct / mdd_abs

    return {
        "sharpe_ratio": float(sharpe_ratio),
        "sortino_ratio": float(sortino_ratio),
        "calmar_ratio": float(calmar_ratio) if calmar_ratio is not None else None,
        "annualized_return_pct": float(ann_return_pct),
        "annualized_volatility_pct": float(ann_vol_pct),
        "rf_annual": float(rf_annual),
    }


def solve_risk_parity_ccd(
    cov_matrix: np.ndarray,
    risk_budgets: np.ndarray | None = None,
    tol: float = 1e-8,
    max_iter: int = 500,
) -> np.ndarray:
    """
    Exact unconstrained Risk Parity (Equal Risk Contribution when budgets are equal)
    via Spinu (2013) / Griveau-Billion et al. (2013) Cyclical Coordinate Descent (CCD).

    Solves the strictly convex formulation in unnormalized coordinates x > 0:
        min_{x > 0}  0.5 * (x.T @ Sigma @ x) - sum_i b_i * ln(x_i)

    Coordinate update for each asset i = 0, ..., n - 1 (NO clamping of x_i):
        c_i = (Sigma @ x)_i - Sigma_{ii} * x_i
        x_i = (-c_i + sqrt(c_i^2 + 4 * Sigma_{ii} * b_i)) / (2 * Sigma_{ii})

    At convergence, returns normalized long-only weights:
        w = x / sum(x)
    satisfying:
        RC_i = w_i * (Sigma @ w)_i / (w.T @ Sigma @ w) == b_i
    """
    cov = np.asarray(cov_matrix, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("cov_matrix must be a 2D square matrix.")
    n = cov.shape[0]
    if n == 0:
        raise ValueError("cov_matrix cannot be empty.")
    if n == 1:
        return np.array([1.0], dtype=float)

    cov = 0.5 * (cov + cov.T)
    diag = np.diag(cov)
    if np.any(diag <= 0.0):
        raise ValueError("All diagonal variances of cov_matrix must be strictly positive for CCD.")

    if risk_budgets is None:
        b = np.full(n, 1.0 / n, dtype=float)
    else:
        b = np.asarray(risk_budgets, dtype=float).ravel()
        if len(b) != n:
            raise ValueError(f"Dimension mismatch: {len(b)} risk budgets vs {n}x{n} covariance matrix.")
        if np.any(b <= 0.0):
            raise ValueError("All risk budgets must be strictly positive for CCD.")
        b = b / np.sum(b)

    # Strictly positive inverse-volatility initialization
    x = 1.0 / np.sqrt(diag)
    converged = False

    for _ in range(max_iter):
        for i in range(n):
            sigma_ii = float(diag[i])
            c_i = float(cov[i] @ x) - sigma_ii * float(x[i])
            x[i] = (-c_i + math.sqrt(c_i * c_i + 4.0 * sigma_ii * float(b[i]))) / (2.0 * sigma_ii)

        w = x / np.sum(x)
        port_var = float(w @ cov @ w)
        if port_var > 0.0:
            rc_frac = (w * (cov @ w)) / port_var
            if float(np.max(np.abs(rc_frac - b))) < tol:
                converged = True
                break

    if not converged:
        warnings.warn(
            f"Spinu CCD did not reach risk-budget tolerance {tol} within {max_iter} iterations.",
            RuntimeWarning,
            stacklevel=2,
        )

    return x / np.sum(x)


def solve_liquidity_constrained_risk_parity(
    cov_matrix: np.ndarray,
    prices: np.ndarray,
    adv: np.ndarray,
    portfolio_value: float,
    max_days_to_exit: float = 5.0,
    max_weight: float = 0.30,
    risk_budgets: np.ndarray | None = None,
) -> np.ndarray:
    """
    Liquidity-constrained Risk Parity on normalized weights w using SLSQP.

    Per-asset upper bound:
        adv_cap_i = (0.20 * adv_i * max_days_to_exit * price_i) / portfolio_value
        u_i = min(max_weight, adv_cap_i)

    Feasibility safeguard:
        Requires sum(u_i) >= 1.0.
        - If sum(u_i) < 1.0 but sum(adv_cap_i) >= 1.0, relaxes `max_weight` proportionally
          on assets with ADV headroom while preserving strict per-asset ADV caps (emits RuntimeWarning).
        - If sum(adv_cap_i) < 1.0, scales upper bounds proportionally to sum to 1.0 (emits RuntimeWarning).

    Optimization problem solved via `scipy.optimize.minimize(..., method="SLSQP")`:
        min_w   sum_i (RC_%_i(w) - target_RC_%_i)^2
        s.t.    sum_i w_i = 1.0
                0.0 <= w_i <= u_i   for all i

    where:
        RC_%_i(w) = (w_i * (Sigma @ w)_i / (w.T @ Sigma @ w)) * 100
        target_RC_%_i = b_i * 100
    """
    cov = np.asarray(cov_matrix, dtype=float)
    prices_arr = np.asarray(prices, dtype=float).ravel()
    adv_arr = np.asarray(adv, dtype=float).ravel()

    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("cov_matrix must be a 2D square matrix.")
    n = cov.shape[0]
    if n == 0:
        raise ValueError("cov_matrix cannot be empty.")
    if len(prices_arr) != n or len(adv_arr) != n:
        raise ValueError("prices and adv lengths must match cov_matrix dimension.")
    if portfolio_value <= 0.0:
        raise ValueError("portfolio_value must be strictly positive.")
    if max_days_to_exit <= 0.0:
        raise ValueError("max_days_to_exit must be strictly positive.")
    if max_weight <= 0.0:
        raise ValueError("max_weight must be strictly positive.")

    if n == 1:
        return np.array([1.0], dtype=float)

    cov = 0.5 * (cov + cov.T)

    if risk_budgets is None:
        b = np.full(n, 1.0 / n, dtype=float)
    else:
        b = np.asarray(risk_budgets, dtype=float).ravel()
        if len(b) != n:
            raise ValueError(f"Dimension mismatch: {len(b)} risk budgets vs {n}x{n} covariance matrix.")
        if np.any(b <= 0.0):
            raise ValueError("All risk budgets must be strictly positive.")
        b = b / np.sum(b)

    target_rc_pct = b * 100.0

    # Compute per-asset ADV upper bound assuming 20% daily volume participation
    adv_cap = (0.20 * np.maximum(adv_arr, 0.0) * max_days_to_exit * np.maximum(prices_arr, 0.0)) / portfolio_value
    u = np.minimum(max_weight, adv_cap)

    # Ensure feasibility: sum(u_i) >= 1.0
    if float(np.sum(u)) < 1.0 - 1e-12:
        total_adv_cap = float(np.sum(adv_cap))
        if total_adv_cap >= 1.0 - 1e-12:
            warnings.warn(
                "Sum of upper bounds under max_weight is below 1.0; relaxing max_weight "
                "on assets with ADV headroom to preserve liquidity caps and restore feasibility.",
                RuntimeWarning,
                stacklevel=2,
            )
            deficit = 1.0 - float(np.sum(u))
            headroom = np.maximum(adv_cap - u, 0.0)
            headroom_sum = float(np.sum(headroom))
            if headroom_sum > 0.0:
                u = np.minimum(u + deficit * (headroom / headroom_sum), adv_cap)
        else:
            warnings.warn(
                f"Portfolio exceeds aggregate ADV liquidation capacity within {max_days_to_exit} days "
                f"(sum(u_i)={float(np.sum(u)):.4f} < 1.0). Scaling upper bounds proportionally to restore feasibility.",
                RuntimeWarning,
                stacklevel=2,
            )
            if total_adv_cap > 0.0:
                u = adv_cap / total_adv_cap
            else:
                u = np.full(n, 1.0, dtype=float)

    def _project_to_bounded_simplex(w_vec: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """Projects weights onto {0 <= w <= upper, sum(w) == 1} preserving upper bounds."""
        w_p = np.clip(w_vec, 0.0, upper)
        for _ in range(100):
            residual = 1.0 - float(np.sum(w_p))
            if abs(residual) <= 1e-12:
                break
            if residual > 0.0:
                slack = upper - w_p
                free = slack > 1e-15
                if not np.any(free):
                    break
                step = residual * (slack[free] / float(np.sum(slack[free])))
                w_p[free] = np.minimum(w_p[free] + step, upper[free])
            else:
                free = w_p > 1e-15
                if not np.any(free):
                    break
                step = (-residual) * (w_p[free] / float(np.sum(w_p[free])))
                w_p[free] = np.maximum(w_p[free] - step, 0.0)
        return w_p

    # Initialize from projected unconstrained CCD solution (fallback: proportional to u)
    try:
        w_ccd = solve_risk_parity_ccd(cov, risk_budgets=b)
        w0 = _project_to_bounded_simplex(w_ccd, u)
    except Exception:
        w0 = _project_to_bounded_simplex(u / float(np.sum(u)), u)

    def objective(w: np.ndarray) -> float:
        port_var = float(w @ cov @ w)
        if port_var <= 1e-18:
            return 1e12
        rc_pct = (w * (cov @ w)) / port_var * 100.0
        diff = rc_pct - target_rc_pct
        return float(np.sum(diff * diff))

    bounds = [(0.0, float(u_i)) for u_i in u]
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]

    res = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )

    candidate = res.x if (res.success and np.all(np.isfinite(res.x))) else (
        res.x if (np.all(np.isfinite(res.x)) and objective(res.x) < objective(w0)) else w0
    )
    w_opt = _project_to_bounded_simplex(candidate, u)
    return w_opt


def calculate_portfolio_health_score(
    rc_pct: np.ndarray,
    weights: np.ndarray,
    max_days_to_exit: float,
    max_slippage_pct: float,
    cvar_95_pct: float,
    sharpe_ratio: float,
) -> HealthScoreResult:
    """
    Scale-invariant institutional heuristic 0-100 Composite Portfolio Health Score
    built from 4 equally weighted sub-scores (0.0 to 25.0 each) plus hard-limit gates:

    1. concentration_score (0-25): Scale-invariant Risk-Based Effective N:
           rc_pos = max(rc_pct / 100.0, 0.0)
           rc_norm = rc_pos / sum(rc_pos)   (uniform 1/N if sum == 0)
           hhi = sum(rc_norm^2)
           n_eff = 1.0 / hhi
           div_ratio = clip((n_eff - 1.0) / (N - 1.0), 0.0, 1.0)   (0.0 if N == 1)
           concentration_score = 25.0 * (div_ratio ** 1.5)

    2. liquidity_score (0-25): Scale-aware exit horizon (fractional days) and slippage:
           days_score = 15.0 * max(0.0, 1.0 - max(0.0, max_days_to_exit) / 10.0)
           slip_score = 10.0 * max(0.0, 1.0 - max(0.0, max_slippage_pct) / 2.0)
           liquidity_score = clip(days_score + slip_score, 0.0, 25.0)

    3. tail_risk_score (0-25): Daily 95% CVaR linear decay between 1.0% and 5.0%:
           tail_risk_score = interp(cvar_95_pct, [1.0, 5.0], [25.0, 0.0])

    4. efficiency_score (0-25): Annualized Sharpe piecewise linear mapping:
           efficiency_score = interp(sharpe_ratio, [-0.5, 0.0, 1.0, 2.0], [0.0, 8.0, 18.0, 25.0])

    5. Institutional Hard-Limit Rating Gate:
           raw_total = concentration_score + liquidity_score + tail_risk_score + efficiency_score
           - If n_eff < 1.5 OR cvar_95_pct >= 5.0 OR max_days_to_exit >= 10.0:
                 total_score = min(raw_total, 34.9), rating = "High Risk"
           - Else if (N >= 4 and top2_rc_pct >= 75.0) OR sharpe_ratio < 0.0 OR max_days_to_exit >= 5.0:
                 total_score = min(raw_total, 54.9), rating = "High Risk" if total_score < 35.0 else "Fragile"
           - Else:
                 total_score = raw_total
                 >= 75.0 -> "Resilient", 55.0-74.9 -> "Moderate", 35.0-54.9 -> "Fragile", < 35.0 -> "High Risk"
    """
    rc_arr = np.asarray(rc_pct, dtype=float).ravel()
    w_arr = np.asarray(weights, dtype=float).ravel()
    if len(rc_arr) == 0 or len(rc_arr) != len(w_arr):
        raise ValueError("rc_pct and weights must be non-empty arrays of equal length.")

    n = len(rc_arr)
    top2_rc_pct = float(np.sum(np.sort(rc_arr)[::-1][: min(2, n)]))

    rc_pos = np.maximum(rc_arr / 100.0, 0.0)
    rc_sum = float(np.sum(rc_pos))
    rc_norm = (rc_pos / rc_sum) if rc_sum > 0.0 else np.full(n, 1.0 / n, dtype=float)
    hhi = float(np.sum(rc_norm ** 2))
    n_eff = float(1.0 / hhi) if hhi > 0.0 else 1.0

    if n >= 2:
        div_ratio = float(np.clip((n_eff - 1.0) / (n - 1.0), 0.0, 1.0))
        concentration_score = float(np.clip(25.0 * (div_ratio ** 1.5), 0.0, 25.0))
    else:
        div_ratio = 0.0
        concentration_score = 0.0

    days_score = 15.0 * max(0.0, 1.0 - max(0.0, float(max_days_to_exit)) / 10.0)
    slip_score = 10.0 * max(0.0, 1.0 - max(0.0, float(max_slippage_pct)) / 2.0)
    liquidity_score = float(np.clip(days_score + slip_score, 0.0, 25.0))

    tail_risk_score = float(np.interp(float(cvar_95_pct), [1.0, 5.0], [25.0, 0.0]))
    efficiency_score = float(
        np.interp(float(sharpe_ratio), [-0.5, 0.0, 1.0, 2.0], [0.0, 8.0, 18.0, 25.0])
    )

    raw_total = float(concentration_score + liquidity_score + tail_risk_score + efficiency_score)

    if n_eff < 1.5 or float(cvar_95_pct) >= 5.0 or float(max_days_to_exit) >= 10.0:
        total_score = min(raw_total, 34.9)
        rating = "High Risk"
    elif (n >= 4 and top2_rc_pct >= 75.0) or float(sharpe_ratio) < 0.0 or float(max_days_to_exit) >= 5.0:
        total_score = min(raw_total, 54.9)
        rating = "High Risk" if total_score < 35.0 else "Fragile"
    else:
        total_score = raw_total
        if total_score >= 75.0:
            rating = "Resilient"
        elif total_score >= 55.0:
            rating = "Moderate"
        elif total_score >= 35.0:
            rating = "Fragile"
        else:
            rating = "High Risk"

    return {
        "total_score": round(total_score, 2),
        "concentration_score": round(concentration_score, 2),
        "liquidity_score": round(liquidity_score, 2),
        "tail_risk_score": round(tail_risk_score, 2),
        "efficiency_score": round(efficiency_score, 2),
        "top2_rc_pct": round(top2_rc_pct, 2),
        "n_eff": round(n_eff, 2),
        "div_ratio": round(div_ratio, 4),
        "rating": rating,
        "formula_note": (
            "Heuristic 0-100 score = Concentration(25, 25*div_ratio^1.5 from Effective N) + "
            "Liquidity(25, 15*(1-days/10) + 10*(1-slip/2)) + "
            "Tail Risk(25, CVaR95 1%->5%) + Efficiency(25, Sharpe -0.5..2.0), "
            "with hard-limit caps at <=34.9 (High Risk) and <=54.9 (Fragile)."
        ),
    }


def evaluate_rebalanced_portfolio(
    suggested_weights: np.ndarray,
    cov_matrix: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Evaluates the resulting portfolio standard deviation and new Euler risk contributions
    under the suggested adjusted weights.
    Returns:
        new_portfolio_volatility (float, daily std)
        new_crc (np.ndarray, component risk contributions)
        new_rc_pct (np.ndarray, percentage risk contributions, sums to 100%)
    """
    w = np.array(suggested_weights, dtype=float)
    cov = np.array(cov_matrix, dtype=float)
    port_var = float(w.T @ cov @ w)
    if port_var <= 0:
        return 0.0, np.zeros_like(w), np.zeros_like(w)

    port_vol = math.sqrt(port_var)
    mrc = (cov @ w) / port_vol
    crc = w * mrc
    rc_pct = (w * (cov @ w)) / port_var * 100.0
    return port_vol, crc, rc_pct


def calculate_max_drawdown(prices: List[float] | np.ndarray | pd.Series) -> float:
    """
    Computes maximum peak-to-trough historical drawdown percentage:
        MDD = min_t (P_t - peak_t) / peak_t * 100%
    """
    p_arr = np.array(prices, dtype=float)
    if len(p_arr) <= 1:
        return 0.0

    peak = p_arr[0]
    max_dd = 0.0
    for p in p_arr:
        if p > peak:
            peak = p
        if peak > 0:
            dd = (p - peak) / peak
            if dd < max_dd:
                max_dd = dd

    return round(float(max_dd) * 100.0, 2)


def calculate_portfolio_timeseries(
    base_prices_df: pd.DataFrame,
    shares: List[float],
) -> Tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """
    Computes portfolio historical valuation series, daily returns, and covariance matrix.
    base_prices_df: DataFrame of closing prices already converted into the base reporting currency.
    shares: Quantity of shares per instrument.
    Returns:
        portfolio_val_series: Historical portfolio value series in base currency
        returns_df: Asset daily returns DataFrame
        cov_matrix: Covariance matrix of daily returns
    """
    shares_arr = np.array(shares, dtype=float)

    # Asset daily simple returns
    prev = base_prices_df.shift(1)
    returns_df = ((base_prices_df - prev) / prev).dropna()
    cov_matrix = returns_df.cov()

    # Historical portfolio value each day
    val_df = base_prices_df.mul(shares_arr, axis=1)
    port_val_series = val_df.sum(axis=1)

    return port_val_series, returns_df, cov_matrix


def run_monte_carlo(
    weights: np.ndarray,
    returns_df: pd.DataFrame,
    initial_value: float = 100000.0,
    horizon_days: int = 60,
    num_simulations: int = 1000,
    seed: int = 42,
) -> Dict[str, np.ndarray | float]:
    """
    Covariance-aware Monte Carlo scenario analysis using multivariate normal daily returns.
    
    Assumptions:
    - Daily returns follow a stationary multivariate normal distribution N(mu, Sigma).
    - Preserves empirical cross-asset correlations via Cholesky decomposition of Sigma.
    - Constant weights over the projection horizon (no dynamic intraday rebalancing).
    - Statistical percentiles (e.g., 5th and 95th) represent confidence bounds, not hard worst-case limits.
    """
    np.random.seed(seed)
    w = np.array(weights, dtype=float)
    mean_vec = returns_df.mean().values
    cov_mat = returns_df.cov().values

    n_assets = len(w)

    # Cholesky factorization for correlated random shocks
    # Use eigenvalue clipping if covariance is non-positive-definite due to empirical noise
    try:
        L = np.linalg.cholesky(cov_mat)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(cov_mat)
        vals_clipped = np.maximum(vals, 1e-8)
        cov_psd = vecs @ np.diag(vals_clipped) @ vecs.T
        L = np.linalg.cholesky(cov_psd)

    # Simulated paths: (num_simulations, horizon_days + 1)
    paths = np.zeros((num_simulations, horizon_days + 1))
    paths[:, 0] = initial_value

    for t in range(1, horizon_days + 1):
        # Uncorrelated standard normal draws (num_simulations, n_assets)
        Z = np.random.standard_normal((num_simulations, n_assets))
        # Correlated returns: R = mu + Z @ L.T
        sim_returns = mean_vec + Z @ L.T
        # Portfolio return for each simulation: r_p = sim_returns @ w
        port_r = sim_returns @ w
        paths[:, t] = paths[:, t - 1] * (1.0 + port_r)

    median_path = np.median(paths, axis=0)
    p5_path = np.percentile(paths, 5, axis=0)
    p95_path = np.percentile(paths, 95, axis=0)
    p25_path = np.percentile(paths, 25, axis=0)
    p75_path = np.percentile(paths, 75, axis=0)

    final_values = paths[:, -1]
    final_returns = (final_values - initial_value) / initial_value * 100.0

    return {
        "paths": paths,
        "median_path": median_path,
        "p5_path": p5_path,
        "p95_path": p95_path,
        "p25_path": p25_path,
        "p75_path": p75_path,
        "p5_final_return": float(np.percentile(final_returns, 5)),
        "median_final_return": float(np.percentile(final_returns, 50)),
        "p95_final_return": float(np.percentile(final_returns, 95)),
    }

