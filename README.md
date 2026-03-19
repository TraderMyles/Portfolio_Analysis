# Portfolio Analysis

A Python-based equity portfolio analyser that fetches historical price data via **yfinance**, computes risk-return metrics, and generates four publication-quality charts.

---

## Features

| | |
|---|---|
| **Data** | Adjusted close prices (splits & dividends accounted for), auto-cached locally |
| **Metrics** | Annualised return & volatility, Sharpe ratio, max drawdown — per asset and portfolio |
| **Charts** | Normalised price history · Portfolio vs benchmark · Correlation heatmap · Risk-return scatter |
| **Customisable** | Swap tickers, weights, date range, and risk-free rate in one config block |

---

## Sample Output

### Risk-Return Profile
![Risk-Return](outputs/risk_return.png)

### Portfolio vs SPY Benchmark
![Performance](outputs/portfolio_performance.png)

### Correlation Heatmap
![Heatmap](outputs/correlation_heatmap.png)

### Normalised Price History
![Prices](outputs/price_history.png)

---

## Quick Start

```bash
git clone https://github.com/<your-username>/Portfolio_Analysis.git
cd Portfolio_Analysis
pip install -r requirements.txt

# Run the script (downloads data, prints summary, saves charts)
python portfolio_analysis.py

# Or explore interactively
jupyter notebook Portfolio_Analysis.ipynb
```

---

## Project Structure

```
Portfolio_Analysis/
├── portfolio_analysis.py     # Core logic: data, metrics, charts
├── Portfolio_Analysis.ipynb  # Narrative notebook (imports from .py)
├── requirements.txt
├── data/
│   └── prices.csv            # Auto-generated cache (git-ignored)
└── outputs/
    └── *.png                 # Auto-generated charts (git-ignored)
```

---

## Methodology

**Annualised Return** — geometric mean of daily returns scaled to 252 trading days:
$$R_{ann} = (1 + \bar{r}_{daily})^{252} - 1$$

**Annualised Volatility** — daily return standard deviation scaled by $\sqrt{252}$

**Sharpe Ratio** — excess return per unit of risk (risk-free rate assumed 5%):
$$\text{Sharpe} = \frac{R_p - R_f}{\sigma_p}$$

**Max Drawdown** — largest peak-to-trough decline in cumulative NAV

Prices are **adjusted close** — splits and dividends are reflected, making multi-year comparisons accurate.

---

## Customisation

Open `portfolio_analysis.py` and edit the configuration block at the top:

```python
TICKERS = ["AAPL", "MSFT", "GOOGL", ...]   # any valid yfinance tickers
WEIGHTS = [0.18, 0.18, 0.14, ...]           # must sum to 1.0
START_DATE = "2021-01-01"
END_DATE   = "2024-12-31"
RISK_FREE_RATE = 0.05
```

---

## License

MIT
