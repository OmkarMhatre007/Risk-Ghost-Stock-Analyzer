"""
Risk Ghost: Portfolio Risk & Liquidity Diagnostic (CLI Entry Point)

Quantifies latent concentration risk and execution liquidity using Euler's
homogeneous risk decomposition and the Almgren-Chriss square-root impact heuristic.
Uses online market data via yfinance without hardcoded universe restrictions or offline CSV fallbacks.
"""

import argparse
from pathlib import Path
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

# Ensure repository root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_provider import (
    CRISIS_PRESETS,
    DEFAULT_ADV_WINDOW,
    DEFAULT_LOOKBACK_PERIOD,
    fetch_historical_prices_and_volumes,
)
from src.portfolio_manager import analyze_portfolio, parse_portfolio_csv

DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_PORTFOLIO_PATH = DEFAULT_DATA_DIR / "portfolio.csv"

# Friendly convenience aliases for common names (not an allowlist or restriction)
CONVENIENCE_ALIASES = {
    "apple": "AAPL",
    "nvidia": "NVDA",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "tesla": "TSLA",
    "microsoft": "MSFT",
    "meta": "META",
    "facebook": "META",
    "amazon": "AMZN",
    "samsung": "005930.KS",
    "reliance": "RELIANCE.NS",
    "tcs": "TCS.NS",
    "infosys": "INFY.NS",
}

# Retained as empty dict or alias view for backward compatibility with external imports
STOCK_MAP = CONVENIENCE_ALIASES


def load_portfolio(filepath: str | Path | None = None) -> tuple[list[str], list[str], list[float]]:
    """
    Loads portfolio holdings from CSV.
    Accepts direct tickers or common company names.
    Does NOT restrict instruments to a hardcoded universe.
    Returns:
        stock_names: List of input identifiers
        tickers: List of resolved Yahoo Finance ticker symbols
        shares: List of share quantities
    """
    if filepath is None:
        target_path = DEFAULT_PORTFOLIO_PATH if DEFAULT_PORTFOLIO_PATH.exists() else Path("portfolio.csv")
    else:
        target_path = Path(filepath)
        if not target_path.exists() and (DEFAULT_DATA_DIR / target_path.name).exists():
            target_path = DEFAULT_DATA_DIR / target_path.name

    raw_holdings = parse_portfolio_csv(str(target_path))
    stock_names: list[str] = []
    tickers: list[str] = []
    shares: list[float] = []

    for name_or_ticker, qty in raw_holdings:
        clean_name = name_or_ticker.strip()
        lower_name = clean_name.lower()
        # Check convenience aliases first, otherwise use ticker directly
        ticker_sym = CONVENIENCE_ALIASES.get(lower_name, clean_name.upper())

        stock_names.append(clean_name)
        tickers.append(ticker_sym)
        shares.append(qty)

    return stock_names, tickers, shares


def load_data(
    tickers: list[str],
    period: str = DEFAULT_LOOKBACK_PERIOD,
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Online-only market data loader.
    Fetches historical closing prices and share volumes from Yahoo Finance into memory.
    Does not dump data to local CSVs and does not fall back to stale offline CSVs.
    """
    print(f"Fetching online market data for: {', '.join(tickers)}...")
    close_df, volume_df, _, _ = fetch_historical_prices_and_volumes(
        tickers=tickers,
        period=period,
        start_date=start_date,
        end_date=end_date,
    )
    print("Successfully retrieved online market data.")
    return close_df, volume_df


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Risk Ghost Stock Analyzer: Portfolio Risk & Liquidity Diagnostic (CLI)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python project.py\n"
            "  python project.py portfolio.csv USD\n"
            "  python project.py portfolio.csv EUR --cov sample\n"
            "  python project.py --preset 2008_gfc\n"
            "  python project.py portfolio.csv USD --start 2020-01-01 --end 2020-06-30 --cov ewma\n"
        ),
    )
    parser.add_argument(
        "portfolio",
        nargs="?",
        default=None,
        help="Path to portfolio CSV file (default: data/portfolio.csv)",
    )
    parser.add_argument(
        "currency",
        nargs="?",
        default="USD",
        help="Base reporting currency (default: USD, e.g. USD, EUR, GBP, INR)",
    )
    parser.add_argument(
        "--start",
        dest="start_date",
        default=None,
        help="Optional historical start date (YYYY-MM-DD). Must be paired with --end.",
    )
    parser.add_argument(
        "--end",
        dest="end_date",
        default=None,
        help="Optional historical end date (YYYY-MM-DD). Must be paired with --start.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(CRISIS_PRESETS.keys()),
        default=None,
        help="Historical crisis stress-test preset (sets window and default tickers if no CSV given).",
    )
    parser.add_argument(
        "--cov",
        dest="cov_method",
        choices=["ledoit_wolf", "sample", "ewma"],
        default="ledoit_wolf",
        help="Covariance estimation method (default: ledoit_wolf).",
    )
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    if bool(args.start_date) != bool(args.end_date):
        print("\n[Error] --start and --end must be provided together.")
        sys.exit(1)

    base_currency = args.currency.strip().upper()
    start_date = args.start_date
    end_date = args.end_date
    default_file = str(DEFAULT_PORTFOLIO_PATH if DEFAULT_PORTFOLIO_PATH.exists() else "portfolio.csv")

    print("\n" + "=" * 78)
    print("             Risk Ghost Stock Analyzer - Quantitative Finance")
    print("=" * 78)

    if args.preset:
        preset = CRISIS_PRESETS[args.preset]
        if start_date is None and end_date is None:
            start_date = str(preset["start_date"])
            end_date = str(preset["end_date"])
        print(f"Crisis Preset:  {args.preset} ({preset['label']})")

    if args.preset and args.portfolio is None:
        preset_tickers = list(CRISIS_PRESETS[args.preset]["tickers"])
        normalized_holdings = [(t, 100.0) for t in preset_tickers]
        print(f"Holdings:       Preset basket (100 shares each): {', '.join(preset_tickers)}")
    else:
        filepath = args.portfolio if args.portfolio is not None else default_file
        if not Path(filepath).exists() and (DEFAULT_DATA_DIR / Path(filepath).name).exists():
            filepath = str(DEFAULT_DATA_DIR / Path(filepath).name)
        print(f"Portfolio File: {filepath}")
        try:
            raw_holdings = parse_portfolio_csv(filepath)
        except Exception as e:
            print(f"\n[Error] Unable to load portfolio file '{filepath}': {e}")
            sys.exit(1)

        normalized_holdings = []
        for ident, qty in raw_holdings:
            sym = CONVENIENCE_ALIASES.get(ident.strip().lower(), ident.strip().upper())
            normalized_holdings.append((sym, qty))

    window_label = (
        f"{start_date} to {end_date}"
        if (start_date and end_date)
        else f"trailing {DEFAULT_LOOKBACK_PERIOD}"
    )
    print(f"Base Currency:  {base_currency}")
    print(f"Return Window:  {window_label} (ADV window: trailing {DEFAULT_ADV_WINDOW}d)")
    print(f"Covariance:     {args.cov_method}")

    print(f"\nAnalyzing {len(normalized_holdings)} holdings online...")
    try:
        result = analyze_portfolio(
            normalized_holdings,
            base_currency=base_currency,
            start_date=start_date,
            end_date=end_date,
            lookback_days=252,
            adv_window=DEFAULT_ADV_WINDOW,
            cov_method=args.cov_method,
        )
    except Exception as e:
        print(f"\n[Error] Analysis failed: {e}")
        sys.exit(1)

    print(f"\nMarket Data Timestamp (UTC): {result.fetch_timestamp}")
    if result.is_multi_currency:
        print(f"International FX conversions applied: {', '.join(result.fx_pairs_used)}")
    print(f"Total Valuation: {result.total_valuation_base:,.2f} {result.base_currency}")
    print(
        f"Portfolio Volatility: {result.daily_portfolio_volatility_pct:.2f}% daily "
        f"({result.annualized_portfolio_volatility_pct:.1f}% annualized)"
    )

    # Tail risk, efficiency, and composite health score summary
    print("\n--- Tail Risk, Efficiency & Health Summary ---")
    print(f"Historical VaR (95%, 1-day):   {result.var_95_pct:.2f}%")
    print(f"Historical CVaR (95%, 1-day):  {result.cvar_95_pct:.2f}%")
    print(f"Annualized Sharpe Ratio:       {result.sharpe_ratio:.2f}")
    print(f"Annualized Sortino Ratio:      {result.sortino_ratio:.2f}")
    hs = result.health_score
    if hs:
        print(
            f"Composite Health Score:        {hs['total_score']:.1f} / 100  "
            f"(Conc: {hs['concentration_score']:.1f}/25 | "
            f"Liq: {hs['liquidity_score']:.1f}/25 | "
            f"Tail: {hs['tail_risk_score']:.1f}/25 | "
            f"Eff: {hs['efficiency_score']:.1f}/25)"
        )

    # Section 1: Capital Weight vs Risk Contribution
    print("\n1. Capital Weight % vs. Risk Contribution % (Euler Decomposition):")
    print(f"{'Ticker':<12} | {'Currency':<8} | {'Weight %':<9} | {'Risk %':<9} | {'Diagnostic Note'}")
    print("-" * 78)
    for h in result.holdings:
        print(
            f"{h.ticker:<12} | {h.currency:<8} | {h.weight_pct:>8.1f}% | {h.risk_contribution_pct:>8.1f}% | {h.risk_flag}"
        )

    if result.archegos_alert:
        print(f"\n[!] Concentration Alert: Top 2 assets drive {result.top_two_risk_concentration_pct:.1f}% of portfolio risk.")
        print("    High covariance/volatility creates latent fragility despite nominal diversification.")

    # Section 2: Liquidity Diagnostics
    print(f"\n2. Heuristic Liquidity & Market Impact (Almgren-Chriss, trailing {DEFAULT_ADV_WINDOW}d ADV):")
    print(f"{'Ticker':<12} | {'Shares':<10} | {'ADV (Shares)':<14} | {'Days to Exit':<12} | {'Slippage %'}")
    print("-" * 78)
    for h in result.holdings:
        print(
            f"{h.ticker:<12} | {int(h.shares):>10,d} | {h.adv_shares:>14,.0f} | {h.days_to_exit:>10.1f} d | {h.slippage_pct:>9.2f}%"
        )
    print("   Note: Slippage is an illustrative model estimate (0.05% spread floor + square-root impact), not a broker quote.")

    # Section 3: Side-by-side Weight Optimization Comparison
    print("\n3. Risk Parity & Rebalancing Weight Comparison:")
    print(
        f"{'Ticker':<10} | {'Current Wt %':>12} | {'1-Step Heuristic %':>18} | "
        f"{'Exact CCD %':>11} | {'Liquidity-Constrained RP %':>26}"
    )
    print("-" * 88)
    for i, h in enumerate(result.holdings):
        ccd_pct = float(result.ccd_weights[i]) * 100.0 if i < len(result.ccd_weights) else 0.0
        liq_pct = float(result.liq_rp_weights[i]) * 100.0 if i < len(result.liq_rp_weights) else 0.0
        print(
            f"{h.ticker:<10} | {h.weight_pct:>11.1f}% | {h.suggested_weight_pct:>17.1f}% | "
            f"{ccd_pct:>10.1f}% | {liq_pct:>25.1f}%"
        )

    # Section 4: Drawdowns
    obs_count = len(result.base_prices_df)
    print(f"\n4. Historical Max Drawdowns ({obs_count} trading days, Base Currency):")
    for h in result.holdings:
        print(f"   {h.ticker:<12}: {h.max_drawdown_pct:>6.2f}%")

    print("\n" + "=" * 78 + "\n")


if __name__ == "__main__":
    main()
