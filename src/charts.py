"""
Matplotlib Charting Engine for Risk Ghost.

Styled with the Apple Careers iconic deep-dark aesthetic:
- Deep black and dark slate card backgrounds (#000000 / #161617).
- High-contrast crisp white typography (#ffffff / #f5f5f7).
- Vibrant Apple neon accents (electric blue, cyan, purple, coral, mint).
- Clean borders, no visual clutter, generous whitespace.
"""

from __future__ import annotations

import os
import tempfile
import warnings
from typing import Any

warnings.filterwarnings("ignore")

# Ensure writable cache directory for Matplotlib on Windows
if "MPLCONFIGDIR" not in os.environ:
    default_mpl = r"C:\Users\omkar\AppData\Local\matplotlib"
    if os.path.exists(default_mpl) and os.access(default_mpl, os.W_OK):
        os.environ["MPLCONFIGDIR"] = default_mpl
    else:
        mpl_dir = os.path.join(tempfile.gettempdir(), "matplotlib_risk_ghost")
        os.makedirs(mpl_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = mpl_dir

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import ticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from src.portfolio_manager import HoldingItem

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Apple Careers Dark Palette
APPLE_BG = "#000000"
APPLE_CARD_BG = "#161617"
APPLE_TEXT = "#f5f5f7"
APPLE_MUTED = "#86868b"
APPLE_BORDER = "#2c2c2e"
APPLE_BLUE = "#2997ff"
APPLE_CYAN = "#30b0c7"
APPLE_PURPLE = "#af52de"
APPLE_CORAL = "#ff453a"
APPLE_GREEN = "#30d158"
APPLE_ORANGE = "#ff9f0a"
APPLE_GRAY_BAR = "#3a3a3c"

# Custom Apple diverging colormap: coral (-1) -> deep card background (0) -> electric blue (+1)
APPLE_CORR_CMAP = LinearSegmentedColormap.from_list(
    "apple_diverging",
    [APPLE_CORAL, "#2c2c2e", APPLE_BLUE]
)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
plt.rcParams["text.color"] = APPLE_TEXT
plt.rcParams["axes.labelcolor"] = APPLE_MUTED
plt.rcParams["xtick.color"] = APPLE_MUTED
plt.rcParams["ytick.color"] = APPLE_MUTED
plt.rcParams["axes.edgecolor"] = APPLE_BORDER
plt.rcParams["axes.linewidth"] = 0.8


def create_figure(figsize: tuple[float, float] = (9, 4.5)) -> tuple[Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize, facecolor=APPLE_CARD_BG)
    ax.set_facecolor(APPLE_CARD_BG)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(APPLE_BORDER)
    ax.spines["bottom"].set_color(APPLE_BORDER)
    ax.tick_params(colors=APPLE_MUTED, labelsize=9)
    return fig, ax


def plot_capital_vs_risk(holdings: list[HoldingItem]) -> Figure:
    """
    Apple Careers Dark styled paired horizontal bar chart:
    Capital Weight % vs True Risk Contribution %.
    """
    fig, ax = create_figure(figsize=(9, max(3.6, len(holdings) * 0.75)))

    tickers = [h.ticker for h in holdings][::-1]
    weights = [h.weight_pct for h in holdings][::-1]
    risks = [h.risk_contribution_pct for h in holdings][::-1]

    y = np.arange(len(tickers))
    bar_height = 0.32

    # Capital Weight bars
    bars_w = ax.barh(
        y + bar_height / 2,
        weights,
        height=bar_height,
        color=APPLE_GRAY_BAR,
        label="Capital Weight %",
        edgecolor="none",
    )

    # Risk Contribution bars: vibrant coral if risk dominates, mint green if hedge/negative, else electric blue
    risk_colors = [
        APPLE_CORAL if (r - w) >= 10.0 else (APPLE_GREEN if r < 0 else APPLE_BLUE)
        for r, w in zip(risks, weights, strict=True)
    ]
    bars_r = ax.barh(
        y - bar_height / 2,
        risks,
        height=bar_height,
        color=risk_colors,
        label="Risk Contribution %",
        edgecolor="none",
    )

    ax.set_yticks(y)
    ax.set_yticklabels(tickers, fontsize=10, fontweight="bold", color=APPLE_TEXT)
    ax.set_xlabel("Percentage (%)", fontsize=10, color=APPLE_MUTED, labelpad=8)
    ax.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=100, decimals=0))
    ax.grid(axis="x", linestyle="--", alpha=0.2, color=APPLE_BORDER)

    # Value callouts on top of bars
    for bar in bars_w:
        width = bar.get_width()
        if width > 1:
            ax.text(
                width + 0.8,
                bar.get_y() + bar.get_height() / 2,
                f"{width:.1f}%",
                va="center",
                ha="left",
                fontsize=8.5,
                color=APPLE_MUTED,
            )

    for bar in bars_r:
        width = bar.get_width()
        if width > 1:
            ax.text(
                width + 0.8,
                bar.get_y() + bar.get_height() / 2,
                f"{width:.1f}%",
                va="center",
                ha="left",
                fontsize=8.5,
                fontweight="bold",
                color=APPLE_TEXT,
            )
        elif width < 0:
            ax.text(
                width - 0.8,
                bar.get_y() + bar.get_height() / 2,
                f"{width:.1f}%",
                va="center",
                ha="right",
                fontsize=8.5,
                fontweight="bold",
                color=APPLE_GREEN,
            )

    ax.legend(
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.15),
        ncol=2,
        fontsize=9,
        labelcolor=APPLE_TEXT,
    )
    fig.tight_layout()
    return fig


def plot_drawdown_history(base_prices_df: pd.DataFrame) -> Figure:
    """
    Historical peak-to-trough drawdown time series on deep-dark card background.
    """
    fig, ax = create_figure(figsize=(9, 4.2))

    palette = [APPLE_BLUE, APPLE_CYAN, APPLE_PURPLE, APPLE_CORAL, APPLE_ORANGE, APPLE_GREEN]

    for idx, col in enumerate(base_prices_df.columns):
        series = base_prices_df[col]
        rolling_max = series.cummax()
        dd = (series - rolling_max) / rolling_max * 100.0
        color = palette[idx % len(palette)]
        ax.plot(
            dd.index,
            dd.values,
            label=col,
            color=color,
            linewidth=2.0,
            alpha=0.9,
        )

    ax.axhline(0, color=APPLE_BORDER, linewidth=1.0)
    ax.set_ylabel("Drawdown (%)", fontsize=10, color=APPLE_MUTED, labelpad=8)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=100, decimals=0))
    ax.grid(True, linestyle="--", alpha=0.2, color=APPLE_BORDER)
    ax.legend(
        frameon=False,
        loc="lower left",
        ncol=min(5, len(base_prices_df.columns)),
        fontsize=8.5,
        labelcolor=APPLE_TEXT,
    )
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(corr_df: pd.DataFrame) -> Figure:
    """
    High-contrast correlation matrix heatmap styled for dark mode.
    """
    fig, ax = plt.subplots(figsize=(6.5, 5.5), facecolor=APPLE_CARD_BG)
    ax.set_facecolor(APPLE_CARD_BG)

    matrix = corr_df.values
    n = len(corr_df.columns)

    # High-contrast dark diverging colormap
    ax.imshow(matrix, cmap=APPLE_CORR_CMAP, vmin=-1.0, vmax=1.0)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(corr_df.columns, fontsize=9.5, fontweight="bold", color=APPLE_TEXT)
    ax.set_yticklabels(corr_df.columns, fontsize=9.5, fontweight="bold", color=APPLE_TEXT)

    ax.tick_params(top=False, bottom=False, left=False, right=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(n):
        for j in range(n):
            val = matrix[i, j]
            text_color = "#ffffff" if abs(val) > 0.45 else APPLE_MUTED
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.5,
                fontweight="normal",
            )

    fig.tight_layout()
    return fig


def plot_monte_carlo(mc_results: dict[str, Any], currency: str = "USD") -> Figure:
    """
    Apple Careers dark fan chart visualization of covariance-aware Monte Carlo projections.
    """
    fig, ax = create_figure(figsize=(9, 4.4))

    paths = mc_results["paths"]
    median_path = mc_results["median_path"]
    p5_path = mc_results["p5_path"]
    p95_path = mc_results["p95_path"]
    p25_path = mc_results["p25_path"]
    p75_path = mc_results["p75_path"]

    horizon = paths.shape[1] - 1
    days = np.arange(horizon + 1)

    # 5th to 95th percentile band (subtle cyan/blue glow)
    ax.fill_between(
        days,
        p5_path,
        p95_path,
        color=APPLE_CYAN,
        alpha=0.15,
        label="5th – 95th Percentile Confidence",
    )

    # 25th to 75th percentile band
    ax.fill_between(
        days,
        p25_path,
        p75_path,
        color=APPLE_BLUE,
        alpha=0.28,
        label="25th – 75th Interquartile Range",
    )

    # Median projection line
    ax.plot(
        days,
        median_path,
        color=APPLE_BLUE,
        linewidth=2.4,
        label="Median Projection",
    )

    ax.set_xlabel("Projection Horizon (Trading Days)", fontsize=10, color=APPLE_MUTED, labelpad=8)
    ax.set_ylabel(f"Simulated Valuation ({currency})", fontsize=10, color=APPLE_MUTED, labelpad=8)
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    ax.grid(True, linestyle="--", alpha=0.2, color=APPLE_BORDER)

    ax.legend(
        frameon=False,
        loc="upper left",
        fontsize=8.5,
        labelcolor=APPLE_TEXT,
    )
    fig.tight_layout()
    return fig


def plot_liquidity_matrix(holdings: list[HoldingItem]) -> Figure:
    """
    Visualizes days to exit against estimated slippage % on deep-dark card background.
    Formats y-axis slippage to 2 decimal places, auto-scales the x-axis for sub-0.5d
    portfolios, and enforces vertical label spacing to prevent overlap near x = 0.
    """
    fig, ax = create_figure(figsize=(9, 4.2))

    days = [float(h.days_to_exit) for h in holdings]
    slippage = [float(h.slippage_pct) for h in holdings]
    tickers = [h.ticker for h in holdings]

    max_days = max(days) if days else 0.0
    min_days = min(days) if days else 0.0
    min_slip = min(slippage) if slippage else 0.0
    max_slip = max(slippage) if slippage else 0.1

    colors = [APPLE_CORAL if (d >= 5.0 or s >= 3.0) else APPLE_CYAN for d, s in zip(days, slippage, strict=True)]

    ax.scatter(days, slippage, color=colors, s=140, alpha=0.9, edgecolors="#ffffff", linewidth=0.6, zorder=3)

    # Auto-scale x-axis: show 5-day dashed line only when max_days >= 1.0
    if max_days >= 1.0:
        ax.axvline(5.0, color=APPLE_ORANGE, linestyle="--", alpha=0.65, label="5-Day Participation Limit", zorder=2)
        x_right = max(5.5, max_days * 1.15)
        x_left = min(0.0, min_days) - x_right * 0.03
    elif max_days < 0.5:
        x_right = max(0.05, max_days * 1.35)
        x_left = -x_right * 0.06
    else:
        x_right = max(1.0, max_days * 1.25)
        x_left = -x_right * 0.05

    x_span = max(x_right - x_left, 1e-4)

    # Add generous y-padding so staggered labels near top/bottom never clip
    y_raw_span = max(max_slip - min_slip, 0.02)
    y_bottom = max(0.0, min_slip - y_raw_span * 0.25)
    y_top = max_slip + y_raw_span * 0.35
    y_span = max(y_top - y_bottom, 0.03)

    # Place labels with greedy vertical separation for points clustered in x
    order = sorted(range(len(tickers)), key=lambda idx: (slippage[idx], days[idx]))
    placed_xy: list[tuple[float, float]] = []
    min_dy = y_span * 0.11
    x_cluster_thresh = x_span * 0.14

    for rank, i in enumerate(order):
        px, py = days[i], slippage[i]
        ly = py
        for prev_x, prev_y in placed_xy:
            if abs(px - prev_x) < x_cluster_thresh and abs(ly - prev_y) < min_dy:
                ly = prev_y + min_dy
        # Keep label inside plot bounds; if pushed above y_top, nudge slightly right
        lx = px + x_span * (0.025 if rank % 2 == 0 else 0.045)
        if ly > y_top - y_span * 0.05:
            ly = max(y_bottom + y_span * 0.05, py - min_dy)
        placed_xy.append((px, ly))

        needs_leader = abs(ly - py) > y_span * 0.02
        ax.annotate(
            tickers[i],
            xy=(px, py),
            xytext=(lx, ly),
            fontsize=8.8,
            fontweight="bold",
            color=APPLE_TEXT,
            va="center",
            ha="left",
            arrowprops=dict(arrowstyle="-", color=APPLE_MUTED, lw=0.7, alpha=0.6) if needs_leader else None,
            zorder=4,
        )

    ax.set_xlabel("Days to Liquidate (20% ADV Limit)", fontsize=10, color=APPLE_MUTED, labelpad=8)
    ax.set_ylabel("Expected Slippage (%)", fontsize=10, color=APPLE_MUTED, labelpad=8)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=100, decimals=2))
    ax.set_xlim(left=x_left, right=x_right)
    ax.set_ylim(bottom=y_bottom, top=y_top)
    ax.grid(True, linestyle="--", alpha=0.2, color=APPLE_BORDER)
    if max_days >= 1.0:
        ax.legend(frameon=False, loc="upper right", fontsize=8.5, labelcolor=APPLE_TEXT)
    else:
        ax.text(
            0.98,
            0.95,
            "All holdings exit well under the 5-day limit",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.2,
            color=APPLE_GREEN,
            fontweight="bold",
        )
    fig.tight_layout()
    return fig
