"""
Walk-Forward Portfolio Backtester for Risk Ghost.

Implements a rolling walk-forward evaluation engine with STRICT ZERO LOOKAHEAD BIAS:
- At each rebalance index t (default every 21 trading days):
  - Covariance is estimated strictly from trailing returns [t - lookback_days, t - 1].
  - ADV is estimated strictly from trailing volumes [t - adv_window, t - 1].
  - Latest prices used for share sizing and ADV caps are strictly from t - 1.
- Weights w_{t-1} (drifted between rebalances) are applied strictly to day t returns r_t.
- Almgren-Chriss square-root execution slippage is deducted on rebalance turnover |w_new - w_old|.

Supported strategies:
1. "equal_weight": 1/N nominal capital baseline.
2. "heuristic_1step": Risk Ghost damped 1-step square-root risk-balancing heuristic.
3. "exact_rp_sample": Unconstrained Spinu (2013) CCD Risk Parity with sample covariance.
4. "liq_constrained_rp_lw": Liquidity-constrained SLSQP Risk Parity with Ledoit-Wolf
   shrinkage covariance and trailing ADV liquidation cap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.analytics import (
    DEFAULT_RISK_FREE_RATES,
    calculate_market_impact,
    calculate_max_drawdown,
    calculate_risk_adjusted_ratios,
    calculate_risk_contribution,
    calculate_var_cvar,
    estimate_covariance,
    rebalance_heuristic_1step,
    solve_liquidity_constrained_risk_parity,
    solve_risk_parity_ccd,
)

SUPPORTED_STRATEGIES: Tuple[str, ...] = (
    "equal_weight",
    "heuristic_1step",
    "exact_rp_sample",
    "liq_constrained_rp_lw",
)

STRATEGY_LABELS: Dict[str, str] = {
    "equal_weight": "Equal Weight (1/N)",
    "heuristic_1step": "1-Step Heuristic",
    "exact_rp_sample": "Exact CCD RP (Sample)",
    "liq_constrained_rp_lw": "Liq.-Constrained RP (LW)",
}


@dataclass
class BacktestResult:
    """Structured output from a walk-forward backtest across one or more strategies."""
    equity_curves: pd.DataFrame
    gross_equity_curves: pd.DataFrame
    daily_returns: pd.DataFrame
    gross_daily_returns: pd.DataFrame
    drawdowns: pd.DataFrame
    weights_history: Dict[str, pd.DataFrame]
    turnover_history: Dict[str, pd.Series]
    slippage_cost_history: Dict[str, pd.Series]
    summary_df: pd.DataFrame
    rebalance_dates: List[pd.Timestamp]
    parameters: Dict[str, object]


def _compute_target_weights(
    strategy: str,
    ret_window: pd.DataFrame,
    vol_window: pd.DataFrame,
    prev_prices: np.ndarray,
    prev_weights: np.ndarray,
    portfolio_value: float,
    max_days_to_exit: float,
    max_weight: float,
) -> np.ndarray:
    """
    Computes target portfolio weights strictly from past windows [t - L, t - 1].
    """
    n_assets = ret_window.shape[1]

    if strategy == "equal_weight":
        return np.full(n_assets, 1.0 / n_assets, dtype=float)

    if strategy == "heuristic_1step":
        cov_sample = estimate_covariance(ret_window, method="sample")
        rc_pct = calculate_risk_contribution(prev_weights, cov_sample)
        return rebalance_heuristic_1step(
            risk_contributions=rc_pct,
            weights=prev_weights,
            max_weight=max_weight,
            min_weight=0.01,
        )

    if strategy == "exact_rp_sample":
        cov_sample = estimate_covariance(ret_window, method="sample")
        # Ensure positive diagonal variances for Spinu CCD
        if np.any(np.diag(cov_sample) <= 0.0):
            cov_sample = cov_sample + np.eye(n_assets) * 1e-8
        return solve_risk_parity_ccd(cov_sample)

    if strategy == "liq_constrained_rp_lw":
        cov_lw = estimate_covariance(ret_window, method="ledoit_wolf")
        adv_prev = vol_window.mean().values.astype(float)
        return solve_liquidity_constrained_risk_parity(
            cov_matrix=cov_lw,
            prices=prev_prices,
            adv=adv_prev,
            portfolio_value=max(portfolio_value, 1e-6),
            max_days_to_exit=max_days_to_exit,
            max_weight=max_weight,
        )

    raise ValueError(
        f"Unsupported strategy '{strategy}'. Choose from {list(SUPPORTED_STRATEGIES)}."
    )


def _compute_rebalance_slippage_cost(
    w_old: np.ndarray,
    w_new: np.ndarray,
    portfolio_value: float,
    prev_prices: np.ndarray,
    adv_prev: np.ndarray,
    daily_vols_prev: np.ndarray,
) -> Tuple[float, float]:
    """
    Computes total fractional slippage cost and one-way turnover for a rebalance
    using the Almgren-Chriss square-root market impact model:
        turnover_i = |w_new_i - w_old_i|
        shares_traded_i = (turnover_i * portfolio_value) / prev_price_i
        slippage_pct_i = 0.05 + 0.5 * vol_pct_i * sqrt(shares_traded_i / adv_i)
        total_cost_frac = sum_i turnover_i * (slippage_pct_i / 100)
        one_way_turnover = 0.5 * sum_i turnover_i
    """
    delta_w = np.abs(w_new - w_old)
    one_way_turnover = 0.5 * float(np.sum(delta_w))
    total_cost_frac = 0.0

    for i in range(len(w_new)):
        tw_i = float(delta_w[i])
        if tw_i <= 1e-12:
            continue
        price_i = float(prev_prices[i])
        adv_i = float(adv_prev[i])
        vol_i = float(daily_vols_prev[i])
        if price_i <= 0.0 or adv_i <= 0.0:
            # Conservative fallback cost when liquidity/price cannot be computed
            total_cost_frac += tw_i * 0.005
            continue
        shares_traded = (tw_i * portfolio_value) / price_i
        slip_pct, _ = calculate_market_impact(
            shares_owned=shares_traded,
            adv=adv_i,
            volatility=max(vol_i, 0.0),
        )
        total_cost_frac += tw_i * (slip_pct / 100.0)

    # Bound cost strictly below 100% of portfolio value
    total_cost_frac = float(np.clip(total_cost_frac, 0.0, 0.99))
    return total_cost_frac, one_way_turnover


def _compute_drawdown_series(equity: pd.Series) -> pd.Series:
    """Computes percentage drawdown series from an equity curve."""
    running_peak = equity.cummax()
    dd = (equity - running_peak) / running_peak * 100.0
    return dd


def _summarize_strategy(
    strategy: str,
    net_returns: pd.Series,
    gross_returns: pd.Series,
    net_equity: pd.Series,
    gross_equity: pd.Series,
    turnovers: pd.Series,
    slippage_costs: pd.Series,
    rf_annual: float,
) -> Dict[str, object]:
    """Computes standardized out-of-sample performance and risk metrics."""
    n_days = len(net_returns)
    if n_days < 2:
        raise ValueError(f"Strategy '{strategy}' produced fewer than 2 out-of-sample days.")

    years = n_days / 252.0
    cagr_net_pct = ((float(net_equity.iloc[-1]) / float(net_equity.iloc[0])) ** (1.0 / years) - 1.0) * 100.0
    cagr_gross_pct = ((float(gross_equity.iloc[-1]) / float(gross_equity.iloc[0])) ** (1.0 / years) - 1.0) * 100.0
    cum_net_pct = (float(net_equity.iloc[-1]) / float(net_equity.iloc[0]) - 1.0) * 100.0
    cum_gross_pct = (float(gross_equity.iloc[-1]) / float(gross_equity.iloc[0]) - 1.0) * 100.0

    mdd_pct = calculate_max_drawdown(net_equity.values)
    ratios = calculate_risk_adjusted_ratios(
        net_returns.values,
        rf_annual=rf_annual,
        max_drawdown_pct=mdd_pct,
    )
    var_cvar = calculate_var_cvar(net_returns.values, confidence=0.95)

    avg_turnover_pct = float(turnovers.mean() * 100.0) if len(turnovers) > 0 else 0.0
    total_slip_drag_pct = cum_gross_pct - cum_net_pct
    ann_slip_bps = (cagr_gross_pct - cagr_net_pct) * 100.0

    return {
        "strategy": strategy,
        "label": STRATEGY_LABELS.get(strategy, strategy),
        "n_days": int(n_days),
        "n_rebalances": int(len(turnovers)),
        "annualized_return_pct": round(float(cagr_net_pct), 2),
        "gross_annualized_return_pct": round(float(cagr_gross_pct), 2),
        "net_of_slippage_return_pct": round(float(cagr_net_pct), 2),
        "cumulative_net_return_pct": round(float(cum_net_pct), 2),
        "annualized_volatility_pct": round(float(ratios["annualized_volatility_pct"]), 2),
        "sharpe_ratio": round(float(ratios["sharpe_ratio"]), 3),
        "sortino_ratio": round(float(ratios["sortino_ratio"]), 3),
        "calmar_ratio": round(float(ratios["calmar_ratio"]), 3) if ratios["calmar_ratio"] is not None else np.nan,
        "max_drawdown_pct": round(float(mdd_pct), 2),
        "var_95_pct": round(float(var_cvar["historical_var_pct"]), 2),
        "cvar_95_pct": round(float(var_cvar["historical_cvar_pct"]), 2),
        "avg_turnover_pct": round(avg_turnover_pct, 2),
        "total_slippage_drag_pct": round(float(total_slip_drag_pct), 2),
        "annualized_slippage_bps": round(float(ann_slip_bps), 1),
    }


def run_walk_forward_backtest(
    close_df: pd.DataFrame,
    volume_df: pd.DataFrame,
    strategies: Optional[List[str]] = None,
    lookback_days: int = 252,
    adv_window: int = 30,
    rebalance_every: int = 21,
    initial_capital: float = 1_000_000.0,
    max_days_to_exit: float = 5.0,
    max_weight: float = 0.30,
    base_currency: str = "USD",
    rf_annual: Optional[float] = None,
    eval_start_date: Optional[str | pd.Timestamp] = None,
    eval_end_date: Optional[str | pd.Timestamp] = None,
) -> BacktestResult:
    """
    Executes a rolling walk-forward backtest with strict zero lookahead bias.

    Index alignment & causality guarantee:
        returns_df = close_df.pct_change().dropna()
        prices_aligned = close_df.reindex(returns_df.index)
        volumes_aligned = volume_df.reindex(returns_df.index).fillna(0.0)

        For every out-of-sample day index t:
        - Covariance window: returns_df.iloc[t - lookback_days : t]   (ends strictly at t - 1)
        - ADV window:        volumes_aligned.iloc[t - adv_window : t] (ends strictly at t - 1)
        - Rebalance prices:  prices_aligned.iloc[t - 1]               (strictly t - 1 close)
        - Applied return:    r_p[t] = (1 - cost_t) * (1 + w_t @ r_t) - 1

    Between rebalances, held weights drift naturally with realized returns r_{t-1}.
    The initial allocation at the first evaluation day establishes the starting weights
    without charging a synthetic liquidation fee from cash; subsequent rebalances charge
    Almgren-Chriss execution slippage on realized turnover |w_new - w_drifted|.
    """
    if close_df.empty or volume_df.empty:
        raise ValueError("close_df and volume_df must be non-empty.")
    if lookback_days < 5:
        raise ValueError("lookback_days must be at least 5 trading days.")
    if adv_window < 1:
        raise ValueError("adv_window must be at least 1 trading day.")
    if rebalance_every < 1:
        raise ValueError("rebalance_every must be at least 1 trading day.")
    if initial_capital <= 0.0:
        raise ValueError("initial_capital must be strictly positive.")

    chosen_strategies = list(strategies) if strategies is not None else list(SUPPORTED_STRATEGIES)
    for s in chosen_strategies:
        if s not in SUPPORTED_STRATEGIES:
            raise ValueError(f"Unknown strategy '{s}'. Supported: {list(SUPPORTED_STRATEGIES)}")

    rf_rate = (
        float(rf_annual)
        if rf_annual is not None
        else DEFAULT_RISK_FREE_RATES.get(base_currency.strip().upper(), 0.045)
    )

    # Align price/volume series with simple daily returns
    clean_close = close_df.sort_index().ffill(limit=2).dropna()
    returns_df = clean_close.pct_change().dropna()
    prices_aligned = clean_close.reindex(returns_df.index)
    volumes_aligned = volume_df.sort_index().reindex(returns_df.index).ffill(limit=2).fillna(0.0)

    n_total = len(returns_df)
    n_assets = returns_df.shape[1]
    tickers = list(returns_df.columns)

    min_start = max(lookback_days, adv_window)
    if n_total <= min_start + 1:
        raise ValueError(
            f"Insufficient history ({n_total} return rows) for lookback={lookback_days}, "
            f"adv_window={adv_window}. Need at least {min_start + 2} rows."
        )

    # Determine out-of-sample evaluation index bounds
    idx = returns_df.index
    if eval_start_date is not None:
        start_ts = pd.Timestamp(eval_start_date)
        if getattr(idx, "tz", None) is not None and start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize(idx.tz)
        pos_matches = np.where(idx >= start_ts)[0]
        if len(pos_matches) == 0:
            raise ValueError(f"eval_start_date {eval_start_date} is after all available data.")
        start_idx = max(min_start, int(pos_matches[0]))
    else:
        start_idx = min_start

    if eval_end_date is not None:
        end_ts = pd.Timestamp(eval_end_date)
        if getattr(idx, "tz", None) is not None and end_ts.tzinfo is None:
            end_ts = end_ts.tz_localize(idx.tz)
        pos_matches = np.where(idx <= end_ts)[0]
        if len(pos_matches) == 0:
            raise ValueError(f"eval_end_date {eval_end_date} is before all available data.")
        end_idx = int(pos_matches[-1]) + 1
    else:
        end_idx = n_total

    if end_idx - start_idx < 2:
        raise ValueError("Out-of-sample evaluation window contains fewer than 2 trading days.")

    oos_dates = idx[start_idx:end_idx]
    rebalance_indices = list(range(start_idx, end_idx, rebalance_every))
    rebalance_set = set(rebalance_indices)
    rebalance_dates = [idx[t] for t in rebalance_indices]

    equity_curves: Dict[str, pd.Series] = {}
    gross_equity_curves: Dict[str, pd.Series] = {}
    daily_net_returns: Dict[str, pd.Series] = {}
    daily_gross_returns: Dict[str, pd.Series] = {}
    drawdowns: Dict[str, pd.Series] = {}
    weights_history: Dict[str, pd.DataFrame] = {}
    turnover_history: Dict[str, pd.Series] = {}
    slippage_cost_history: Dict[str, pd.Series] = {}
    summary_rows: List[Dict[str, object]] = []

    for strategy in chosen_strategies:
        net_val = float(initial_capital)
        gross_val = float(initial_capital)
        w_held = np.full(n_assets, 1.0 / n_assets, dtype=float)

        net_ret_list: List[float] = []
        gross_ret_list: List[float] = []
        net_eq_list: List[float] = []
        gross_eq_list: List[float] = []
        weight_records: List[np.ndarray] = []
        turn_dates: List[pd.Timestamp] = []
        turn_vals: List[float] = []
        cost_vals: List[float] = []

        for step, t in enumerate(range(start_idx, end_idx)):
            cost_frac = 0.0

            if t in rebalance_set:
                # STRICT CAUSAL WINDOWS: end at index t - 1 (exclusive slice [:t])
                ret_win = returns_df.iloc[t - lookback_days : t]
                vol_win = volumes_aligned.iloc[t - adv_window : t]
                prev_prices = prices_aligned.iloc[t - 1].values.astype(float)
                adv_prev = vol_win.mean().values.astype(float)
                daily_vols_prev = ret_win.std().values.astype(float)

                w_target = _compute_target_weights(
                    strategy=strategy,
                    ret_window=ret_win,
                    vol_window=vol_win,
                    prev_prices=prev_prices,
                    prev_weights=w_held,
                    portfolio_value=net_val,
                    max_days_to_exit=max_days_to_exit,
                    max_weight=max_weight,
                )

                if step == 0:
                    # Initial portfolio formation (no switching turnover fee)
                    turn_dates.append(idx[t])
                    turn_vals.append(0.0)
                    cost_vals.append(0.0)
                else:
                    cost_frac, one_way_to = _compute_rebalance_slippage_cost(
                        w_old=w_held,
                        w_new=w_target,
                        portfolio_value=net_val,
                        prev_prices=prev_prices,
                        adv_prev=adv_prev,
                        daily_vols_prev=daily_vols_prev,
                    )
                    turn_dates.append(idx[t])
                    turn_vals.append(one_way_to)
                    cost_vals.append(cost_frac)

                w_applied = w_target.copy()
            else:
                w_applied = w_held.copy()

            # Apply weights decided strictly prior to day t to realized day t return r_t
            r_t = returns_df.iloc[t].values.astype(float)
            gross_r_t = float(w_applied @ r_t)
            net_r_t = (1.0 - cost_frac) * (1.0 + gross_r_t) - 1.0

            gross_val *= 1.0 + gross_r_t
            net_val *= 1.0 + net_r_t

            weight_records.append(w_applied)
            gross_ret_list.append(gross_r_t)
            net_ret_list.append(net_r_t)
            gross_eq_list.append(gross_val)
            net_eq_list.append(net_val)

            # Drift weights end-of-day with realized asset returns for day t + 1
            grown = w_applied * (1.0 + r_t)
            grown_sum = float(np.sum(grown))
            if grown_sum > 1e-12:
                w_held = grown / grown_sum
            else:
                w_held = np.full(n_assets, 1.0 / n_assets, dtype=float)

        net_ret_s = pd.Series(net_ret_list, index=oos_dates, name=strategy)
        gross_ret_s = pd.Series(gross_ret_list, index=oos_dates, name=strategy)
        net_eq_s = pd.Series(net_eq_list, index=oos_dates, name=strategy)
        gross_eq_s = pd.Series(gross_eq_list, index=oos_dates, name=strategy)
        dd_s = _compute_drawdown_series(net_eq_s)
        w_df = pd.DataFrame(weight_records, index=oos_dates, columns=tickers)
        turn_s = pd.Series(turn_vals, index=turn_dates, name=strategy)
        cost_s = pd.Series(cost_vals, index=turn_dates, name=strategy)

        daily_net_returns[strategy] = net_ret_s
        daily_gross_returns[strategy] = gross_ret_s
        equity_curves[strategy] = net_eq_s
        gross_equity_curves[strategy] = gross_eq_s
        drawdowns[strategy] = dd_s
        weights_history[strategy] = w_df
        turnover_history[strategy] = turn_s
        slippage_cost_history[strategy] = cost_s

        summary_rows.append(
            _summarize_strategy(
                strategy=strategy,
                net_returns=net_ret_s,
                gross_returns=gross_ret_s,
                net_equity=net_eq_s,
                gross_equity=gross_eq_s,
                turnovers=turn_s.iloc[1:] if len(turn_s) > 1 else pd.Series(dtype=float),
                slippage_costs=cost_s.iloc[1:] if len(cost_s) > 1 else pd.Series(dtype=float),
                rf_annual=rf_rate,
            )
        )

    return BacktestResult(
        equity_curves=pd.DataFrame(equity_curves),
        gross_equity_curves=pd.DataFrame(gross_equity_curves),
        daily_returns=pd.DataFrame(daily_net_returns),
        gross_daily_returns=pd.DataFrame(daily_gross_returns),
        drawdowns=pd.DataFrame(drawdowns),
        weights_history=weights_history,
        turnover_history=turnover_history,
        slippage_cost_history=slippage_cost_history,
        summary_df=pd.DataFrame(summary_rows),
        rebalance_dates=rebalance_dates,
        parameters={
            "lookback_days": lookback_days,
            "adv_window": adv_window,
            "rebalance_every": rebalance_every,
            "initial_capital": initial_capital,
            "max_days_to_exit": max_days_to_exit,
            "max_weight": max_weight,
            "base_currency": base_currency,
            "rf_annual": rf_rate,
            "eval_start_date": str(oos_dates[0].date()),
            "eval_end_date": str(oos_dates[-1].date()),
        },
    )
