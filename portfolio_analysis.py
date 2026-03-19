"""
Portfolio Analysis using yfinance
----------------------------------
Fetches historical price data, computes key portfolio metrics,
and generates four publication-quality charts.

Usage:
    python portfolio_analysis.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import yfinance as yf

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration — edit these to customise the portfolio
# ---------------------------------------------------------------------------
TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "JNJ", "SPY"]
WEIGHTS = [0.18, 0.18, 0.14, 0.14, 0.14, 0.12, 0.10]   # must sum to 1.0
START_DATE = "2021-01-01"
END_DATE = "2024-12-31"
RISK_FREE_RATE = 0.05   # annualised, used for Sharpe ratio
BENCHMARK = "SPY"       # ticker used as benchmark in performance chart

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")

STYLE = "seaborn-v0_8-whitegrid"
PALETTE = sns.color_palette("tab10")

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def fetch_data(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """
    Download adjusted close prices via yfinance.
    Caches to data/prices.csv so subsequent runs don't hit the API.

    Returns
    -------
    pd.DataFrame  — columns: tickers, index: date
    """
    cache_path = os.path.join(DATA_DIR, "prices.csv")

    if os.path.exists(cache_path):
        prices = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        # Re-use cache only if it covers the requested tickers and date range
        if (set(tickers).issubset(prices.columns)
                and str(prices.index.min().date()) <= start
                and str(prices.index.max().date()) >= end):
            print("Loaded prices from cache.")
            return prices[tickers].loc[start:end]

    print(f"Downloading data for {tickers} …")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]]
        prices.columns = tickers

    prices.dropna(how="all", inplace=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    prices.to_csv(cache_path)
    print(f"Saved prices to {cache_path}")
    return prices

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(prices: pd.DataFrame, weights: list[float],
                    rfr: float = RISK_FREE_RATE) -> dict:
    """
    Compute key portfolio and per-asset statistics.

    Parameters
    ----------
    prices  : pd.DataFrame of adjusted close prices
    weights : list of floats that sum to 1.0, aligned to prices.columns
    rfr     : annualised risk-free rate

    Returns
    -------
    dict with keys:
        daily_returns, portfolio_returns, cumulative_returns,
        annualized_return, annualized_volatility, sharpe_ratio,
        correlation_matrix, max_drawdown, summary_df
    """
    assert abs(sum(weights) - 1.0) < 1e-6, "Weights must sum to 1.0"

    daily_returns = prices.pct_change().dropna()
    w = np.array(weights)

    # Portfolio daily return (weighted sum)
    portfolio_returns = daily_returns.dot(w)
    portfolio_returns.name = "Portfolio"

    # Cumulative returns
    cumulative_returns = (1 + daily_returns).cumprod()
    cumulative_portfolio = (1 + portfolio_returns).cumprod()
    cumulative_portfolio.name = "Portfolio"
    all_cumulative = pd.concat([cumulative_returns, cumulative_portfolio], axis=1)

    # Per-asset annualised metrics
    ann_return = (1 + daily_returns.mean()) ** 252 - 1
    ann_vol = daily_returns.std() * np.sqrt(252)
    sharpe = (ann_return - rfr) / ann_vol

    # Portfolio-level metrics
    port_ann_return = float((1 + portfolio_returns.mean()) ** 252 - 1)
    port_ann_vol = float(portfolio_returns.std() * np.sqrt(252))
    port_sharpe = (port_ann_return - rfr) / port_ann_vol

    # Max drawdown (portfolio)
    cum = cumulative_portfolio
    rolling_max = cum.cummax()
    drawdown = (cum - rolling_max) / rolling_max
    max_drawdown = float(drawdown.min())

    # Summary table
    tickers = list(prices.columns)
    summary_df = pd.DataFrame({
        "Ann. Return": ann_return,
        "Ann. Volatility": ann_vol,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": [
            float((((1 + daily_returns[t]).cumprod() -
                    (1 + daily_returns[t]).cumprod().cummax()) /
                   (1 + daily_returns[t]).cumprod().cummax()).min())
            for t in tickers
        ],
        "Weight": weights,
    }, index=tickers)

    # Append portfolio row
    portfolio_row = pd.DataFrame({
        "Ann. Return": [port_ann_return],
        "Ann. Volatility": [port_ann_vol],
        "Sharpe Ratio": [port_sharpe],
        "Max Drawdown": [max_drawdown],
        "Weight": [1.0],
    }, index=["Portfolio"])
    summary_df = pd.concat([summary_df, portfolio_row])

    return {
        "daily_returns": daily_returns,
        "portfolio_returns": portfolio_returns,
        "cumulative_returns": all_cumulative,
        "annualized_return": port_ann_return,
        "annualized_volatility": port_ann_vol,
        "sharpe_ratio": port_sharpe,
        "correlation_matrix": daily_returns.corr(),
        "max_drawdown": max_drawdown,
        "summary_df": summary_df,
    }

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_price_history(prices: pd.DataFrame, output_dir: str = OUTPUT_DIR) -> str:
    """Normalised price chart (rebased to 100) for all tickers."""
    os.makedirs(output_dir, exist_ok=True)
    rebased = prices / prices.iloc[0] * 100

    fig, ax = plt.subplots(figsize=(12, 6))
    with plt.style.context(STYLE):
        for i, col in enumerate(rebased.columns):
            ax.plot(rebased.index, rebased[col], label=col,
                    linewidth=1.8, color=PALETTE[i % len(PALETTE)])

    ax.set_title("Normalised Price History (Base = 100)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Indexed Price")
    ax.legend(ncol=4, framealpha=0.8)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f"))
    fig.tight_layout()

    path = os.path.join(output_dir, "price_history.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_portfolio_performance(cumulative: pd.DataFrame, benchmark: str = BENCHMARK,
                               output_dir: str = OUTPUT_DIR) -> str:
    """Portfolio cumulative return vs benchmark."""
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))
    with plt.style.context(STYLE):
        ax.plot(cumulative.index, cumulative["Portfolio"] - 1,
                label="Portfolio", linewidth=2.2, color="#1f77b4")
        if benchmark in cumulative.columns:
            ax.plot(cumulative.index, cumulative[benchmark] - 1,
                    label=benchmark, linewidth=1.8, linestyle="--", color="#ff7f0e")

    # Annotate final returns
    final_port = cumulative["Portfolio"].iloc[-1] - 1
    ax.annotate(f"{final_port:.1%}", xy=(cumulative.index[-1], final_port),
                xytext=(-55, 8), textcoords="offset points",
                fontsize=9, color="#1f77b4")

    ax.axhline(0, color="grey", linewidth=0.8, linestyle=":")
    ax.set_title("Portfolio vs Benchmark — Cumulative Return", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.legend(framealpha=0.8)
    fig.tight_layout()

    path = os.path.join(output_dir, "portfolio_performance.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_correlation_heatmap(corr_matrix: pd.DataFrame, output_dir: str = OUTPUT_DIR) -> str:
    """Seaborn heatmap of return correlations."""
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, linewidths=0.5, ax=ax,
                annot_kws={"size": 9})
    ax.set_title("Return Correlation Matrix", fontsize=14, fontweight="bold")
    fig.tight_layout()

    path = os.path.join(output_dir, "correlation_heatmap.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_risk_return(summary_df: pd.DataFrame, output_dir: str = OUTPUT_DIR) -> str:
    """Risk-return scatter: annualised vol (x) vs annualised return (y)."""
    os.makedirs(output_dir, exist_ok=True)

    df = summary_df.copy()
    assets = df.drop(index="Portfolio", errors="ignore")
    portfolio = df.loc["Portfolio"] if "Portfolio" in df.index else None

    fig, ax = plt.subplots(figsize=(9, 7))
    with plt.style.context(STYLE):
        for i, (ticker, row) in enumerate(assets.iterrows()):
            ax.scatter(row["Ann. Volatility"], row["Ann. Return"],
                       s=120, color=PALETTE[i % len(PALETTE)], zorder=3)
            ax.annotate(ticker, (row["Ann. Volatility"], row["Ann. Return"]),
                        textcoords="offset points", xytext=(6, 4), fontsize=9)

        if portfolio is not None:
            ax.scatter(portfolio["Ann. Volatility"], portfolio["Ann. Return"],
                       s=280, marker="*", color="gold", edgecolors="black",
                       linewidths=0.8, zorder=5, label="Portfolio")
            ax.annotate("Portfolio", (portfolio["Ann. Volatility"], portfolio["Ann. Return"]),
                        textcoords="offset points", xytext=(6, 4),
                        fontsize=10, fontweight="bold")

    ax.set_title("Risk-Return Profile", fontsize=14, fontweight="bold")
    ax.set_xlabel("Annualised Volatility")
    ax.set_ylabel("Annualised Return")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.legend(framealpha=0.8)
    fig.tight_layout()

    path = os.path.join(output_dir, "risk_return.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def print_summary(summary_df: pd.DataFrame) -> None:
    pct_cols = ["Ann. Return", "Ann. Volatility", "Max Drawdown"]
    fmt_df = summary_df.copy()
    for col in pct_cols:
        fmt_df[col] = fmt_df[col].map("{:.2%}".format)
    fmt_df["Sharpe Ratio"] = fmt_df["Sharpe Ratio"].map("{:.2f}".format)
    fmt_df["Weight"] = fmt_df["Weight"].map("{:.0%}".format)
    print("\n" + "=" * 65)
    print("  PORTFOLIO SUMMARY")
    print("=" * 65)
    print(fmt_df.to_string())
    print("=" * 65 + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    prices = fetch_data(TICKERS, START_DATE, END_DATE)
    metrics = compute_metrics(prices, WEIGHTS)

    print_summary(metrics["summary_df"])

    paths = [
        plot_price_history(prices),
        plot_portfolio_performance(metrics["cumulative_returns"]),
        plot_correlation_heatmap(metrics["correlation_matrix"]),
        plot_risk_return(metrics["summary_df"]),
    ]

    print("Charts saved:")
    for p in paths:
        print(f"  {p}")

    print(f"\nPortfolio Sharpe Ratio : {metrics['sharpe_ratio']:.2f}")
    print(f"Portfolio Ann. Return  : {metrics['annualized_return']:.2%}")
    print(f"Portfolio Ann. Vol     : {metrics['annualized_volatility']:.2%}")
    print(f"Max Drawdown           : {metrics['max_drawdown']:.2%}")


if __name__ == "__main__":
    main()
