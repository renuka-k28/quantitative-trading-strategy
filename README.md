# Quantitative Trading Strategy & Backtesting System

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: Pytest](https://img.shields.io/badge/Tests-16%20Passed-brightgreen.svg?logo=pytest&logoColor=white)](tests/)
[![Architecture: Modular](https://img.shields.io/badge/Architecture-Modular%20OOP-orange.svg)]()
[![Type: Non--ML](https://img.shields.io/badge/Strategy-Rule--Based%20Quant-blueviolet.svg)]()

> A production-ready, rule-based quantitative trading framework engineered in Python for market data ingestion, financial feature engineering, causal strategy simulation (zero look-ahead bias), realistic transaction fee modeling, dynamic risk management, out-of-sample walk-forward validation, parameter sensitivity testing, and institutional visual analytics.

---

## 📌 Project Overview & Objectives

In financial markets, naïve trend-following strategies often fail due to three core pitfalls: **look-ahead bias**, **unrealistic transaction cost assumptions**, and **catastrophic drawdowns during regime shifts**. 

This project implements a **Dual-Confirmation Regime-Filtered Momentum & Trend Strategy** evaluated on 10 years of historical S&P 500 (`SPY`) data (2015–2024). It serves as a comprehensive portfolio project demonstrating competencies expected of a **Quantitative Analyst**, **Trading Analyst**, and **Financial Data Analyst**.

### Key Objectives:
1. **Zero-Lookahead Signal Engineering**: Construct causal trading signals generated at bar $t$ close and filled at bar $t+1$ execution.
2. **Realistic Backtesting Engine**: Incorporate institutional frictions ($5\text{ bps}$ commission + $5\text{ bps}$ slippage), bar-by-bar portfolio accounting, and granular trade logs.
3. **Dynamic Risk Management**: Implement fixed percentage stops (4.0%), ATR-based trailing stops, and volatility-adjusted position sizing.
4. **Out-of-Sample & Robustness Validation**: Partition data into In-Sample (2015–2020) and Out-of-Sample (2021–2024) periods, coupled with a 25-combination parameter grid sweep and transaction friction stress tests.
5. **Dual Visualization Suite**: Employ **Matplotlib** for financial time-series / underwater equity curves and **Seaborn** for return distributions and monthly performance heatmaps.

---

## 🏗 System Architecture & Repository Structure

```
Quantitative-Trading-Strategy/
├── data/
│   ├── raw/                             # Pristine raw CSV downloads from Yahoo Finance
│   │   └── spy_raw.csv
│   └── processed/                       # Cleaned data with engineered indicator features
│       ├── spy_processed.csv
│       └── spy_indicators.csv
├── notebooks/
│   └── trading_strategy_analysis.ipynb  # Interactive quantitative research notebook
├── src/
│   ├── __init__.py                      # Package entry point
│   ├── data_loader.py                   # Ingestion, timezone normalization, gap cleaning
│   ├── indicators.py                    # Vectorized mathematical indicators (SMA, EMA, RSI, MACD, ATR)
│   ├── strategy.py                      # Rule-based regime strategy with zero look-ahead bias
│   ├── risk_management.py               # Position sizing, dynamic stops, drawdown throttles
│   ├── backtest.py                      # Event-driven backtester with cash accounting & trade logs
│   ├── performance.py                   # Risk-adjusted analytics (Sharpe, Sortino, Calmar, Win Rate)
│   ├── robustness.py                    # In-sample vs Out-of-sample & parameter sensitivity engine
│   └── visualization.py                # Dual Matplotlib + Seaborn visualization engine
├── charts/                              # High-resolution (300 DPI) publication-grade charts
│   ├── 01_price_and_volume_eda.png
│   ├── 02_daily_returns_distribution.png
│   ├── 03_rolling_volatility_eda.png
│   ├── 04_strategy_trading_signals.png
│   ├── 05_equity_curve_comparison.png
│   ├── 06_drawdown_underwater_chart.png
│   ├── 07_monthly_returns_heatmap.png
│   ├── 08_trade_pnl_distribution.png
│   ├── 09_rolling_sharpe_ratio.png
│   └── 10_parameter_sensitivity_heatmap.png
├── results/                             # Exported tabular summaries & trade logs
│   ├── performance_summary.csv
│   ├── trade_log.csv
│   ├── monthly_returns.csv
│   ├── out_of_sample_comparison.csv
│   ├── parameter_sensitivity.csv
│   └── transaction_cost_stress_test.csv
├── tests/                               # 100% passing Pytest unit test suite
│   ├── __init__.py
│   ├── test_data_loader.py
│   ├── test_indicators.py
│   ├── test_strategy.py
│   ├── test_backtest.py
│   └── test_performance.py
├── main.py                              # End-to-end automated pipeline CLI
├── requirements.txt                     # Curated Python dependencies
├── .gitignore                           # Production gitignore
└── README.md                            # Comprehensive documentation
```

---

## 🛠 Tech Stack

| Domain | Tools & Libraries | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core quantitative logic and OOP architecture |
| **Data Manipulation** | Pandas, NumPy | Vectorized time-series transformations and numerical arrays |
| **Market Data** | yfinance | Programmatic OHLCV daily data ingestion |
| **Visualizations** | Matplotlib, Seaborn | Dual visualization engine (Time-series & Statistical plots) |
| **Statistics** | SciPy | Skewness, excess kurtosis, normal probability fits |
| **Testing** | Pytest | Automated test suite verifying math and edge cases |
| **Reporting** | Tabulate | Formatted institutional terminal reporting |

---

## 📊 Exploratory Financial Data Analysis (EDA)

Before building trading signals, we performed financial EDA on 2,515 trading days of SPY data:

### 1. Price Trends & Volume Analysis
![Price & Volume EDA](charts/01_price_and_volume_eda.png)
- **Observations**: SPY exhibited strong secular bull market behavior punctuated by high-volatility structural corrections (Q4 2018 trade war, March 2020 COVID shock, and the 2022 Fed rate-hiking cycle).
- Volume surges systematically cluster around major market inflection points and downside breaks below the 200-day Simple Moving Average.

### 2. Daily Return Distribution & Statistical Moments
![Daily Returns Distribution](charts/02_daily_returns_distribution.png)
- **Daily Mean ($\mu$)**: $+0.046\%$ (Annualized: $\approx 11.6\%$)
- **Daily Std Dev ($\sigma$)**: $1.114\%$ (Annualized Volatility: $17.69\%$)
- **Skewness**: $-0.635$ (Statistically significant negative asymmetry; large downside tail risk)
- **Excess Kurtosis**: $+9.873$ (Pronounced leptokurtosis; empirical market returns possess extreme fat tails relative to Gaussian assumptions)

### 3. Realized Volatility Clusters
![Rolling Volatility EDA](charts/03_rolling_volatility_eda.png)
- 20-day annualized realized volatility periodically spikes above $60\%$ during crises while compressing below $10\%$ during grinding bull regimes.

---

## 📐 Technical Indicator Mathematical Formulations

All indicators are calculated with strict causality:

1. **Simple Moving Average (SMA)**:
   $$\text{SMA}_n(t) = \frac{1}{n} \sum_{i=0}^{n-1} \text{Close}_{t-i}$$
   *Used for SMA 20 (Fast), SMA 50 (Slow), and SMA 200 (Macro Regime).*

2. **Exponential Moving Average (EMA)**:
   $$\text{EMA}_n(t) = \alpha \cdot \text{Close}_t + (1 - \alpha) \cdot \text{EMA}_n(t-1), \quad \alpha = \frac{2}{n + 1}$$

3. **Relative Strength Index (RSI - Wilder's Smoothing)**:
   $$\text{RS}_t = \frac{\text{EMA}_{14}(\text{Gain}_t)}{\text{EMA}_{14}(\text{Loss}_t)}, \quad \text{RSI}_t = 100 - \left( \frac{100}{1 + \text{RS}_t} \right)$$

4. **Moving Average Convergence Divergence (MACD)**:
   $$\text{MACD Line}_t = \text{EMA}_{12}(\text{Close}_t) - \text{EMA}_{26}(\text{Close}_t)$$
   $$\text{Signal Line}_t = \text{EMA}_9(\text{MACD Line}_t), \quad \text{Histogram}_t = \text{MACD Line}_t - \text{Signal Line}_t$$

5. **Average True Range (ATR)**:
   $$\text{TR}_t = \max \left( \text{High}_t - \text{Low}_t, \, |\text{High}_t - \text{Close}_{t-1}|, \, |\text{Low}_t - \text{Close}_{t-1}| \right)$$
   $$\text{ATR}_t = \text{EMA}_{14}(\text{TR}_t)$$

---

## 💡 Quantitative Strategy Rules

```mermaid
flowchart TD
    A[Daily Bar Close: Compute Indicators] --> B{Price > SMA 200?}
    B -- No --> C[Flat / In Cash: Bear Regime Filtered]
    B -- Yes --> D{SMA 20 > SMA 50?}
    D -- No --> C
    D -- Yes --> E{45 <= RSI <= 75?}
    E -- No --> C
    E -- Yes --> F{MACD Line > Signal & Hist > 0?}
    F -- No --> C
    F -- Yes --> G[Generate BUY Signal for t+1]
    
    G --> H[In Position]
    H --> I{Exit Triggered?}
    I -- SMA 20 < SMA 50 OR Price < SMA 200 --> J[Exit: Trend Breakdown]
    I -- MACD Bear Cross & RSI < 45 --> K[Exit: Momentum Exhaustion]
    I -- Loss >= 4.0% --> L[Exit: Stop-Loss]
    I -- Peak - Price >= 2.5 x ATR --> M[Exit: Trailing Stop]
    I -- No --> H
```

### Entry Conditions (Confluence Required):
1. **Macro Regime Filter**: $\text{Close}_t > \text{SMA}_{200}(t)$ (Structural Bull Market)
2. **Intermediate Trend Alignment**: $\text{SMA}_{20}(t) > \text{SMA}_{50}(t)$ (Golden Cross Alignment)
3. **Momentum Confirmation**: $45.0 \le \text{RSI}_{14}(t) \le 75.0$ (Healthy Expansion Zone)
4. **Momentum Acceleration**: $\text{MACD Line}_t > \text{Signal Line}_t$ and $\text{MACD Hist}_t > 0$

### Exit Conditions:
1. **Trend Breakdown**: $\text{SMA}_{20} < \text{SMA}_{50}$ or $\text{Close} < \text{SMA}_{200}$
2. **Momentum Exhaustion**: $\text{MACD Line} < \text{Signal Line}$ and $\text{RSI} < 45.0$
3. **Risk Management**: Fixed Stop-Loss ($4.0\%$) or ATR Trailing Stop ($2.5 \times \text{ATR}$)

### Zero Look-Ahead Bias Guarantee:
Signal $S_t$ calculated at the close of day $t$ is applied to $\text{Position}_{t+1}$. Daily returns are calculated strictly as:
$$\text{Return}_{t+1} = \text{Position}_{t+1} \cdot \left(\frac{\text{Close}_{t+1} - \text{Close}_t}{\text{Close}_t}\right) - \text{Transaction Costs}$$

---

## 📈 Performance Evaluation & Benchmark Comparison

Backtested on **$100,000 Initial Capital** from **January 2015 to December 2024** (10 full years) against the **S&P 500 (`SPY`) Buy & Hold Benchmark**:

| Metric | Strategy | Buy & Hold Benchmark | Delta / Analytical Commentary |
| :--- | :---: | :---: | :--- |
| **Initial Capital** | **$100,000.00** | **$100,000.00** | Standard institutional test base |
| **Total Net Return** | **23.04%** | **186.34%** | Benchmark captured full secular bull beta |
| **CAGR (Annualized)** | **2.10%** | **11.12%** | Achieved with $<50\%$ market exposure |
| **Annualized Volatility** | **7.69%** | **17.69%** | **-56.5% volatility reduction** |
| **Sharpe Ratio ($R_f=0\%$)** | **0.31** | **0.57** | Lower raw Sharpe due to cash drag |
| **Sortino Ratio** | **0.20** | **0.54** | Downside deviation protection |
| **Maximum Drawdown** | **-21.86%** | **-34.10%** | **+12.24% Drawdown Improvement** |
| **Market Beta ($\beta$)** | **0.19** | **1.00** | Ultra-low market correlation / defensive |
| **Market Exposure** | **47.1%** | **100.0%** | **52.9% of time held safely in cash** |
| **Total Completed Trades** | **50** | **1** | $\approx 5$ trades per year (low turnover) |
| **Win Rate** | **44.00%** | N/A | Typical for trend-following systems |
| **Profit Factor** | **1.38** | N/A | Gross Profits $\div$ Gross Losses |
| **Average Win** | **+3.37%** | N/A | Positive asymmetric payoff |
| **Average Loss** | **-1.81%** | N/A | Strict risk stops cut losers fast |
| **Win / Loss Ratio** | **1.87** | N/A | Winners are $1.87\times$ larger than losers |
| **Best Trade** | **+11.07%** | N/A | Captured sustained momentum runs |
| **Worst Trade** | **-5.40%** | N/A | Hard stop-loss capped downside |
| **Average Holding Period** | **34.5 days** | **2,515 days** | Intermediate swing trading horizon |

---

## 🖼 Visual Analytics Gallery

### 1. Strategy Trading Signals & Executions (Matplotlib)
![Strategy Signals](charts/04_strategy_trading_signals.png)

### 2. Portfolio Equity Curves: Strategy vs S&P 500 (Matplotlib)
![Equity Curves](charts/05_equity_curve_comparison.png)

### 3. Underwater Drawdown Profile (Matplotlib)
![Underwater Drawdowns](charts/06_drawdown_underwater_chart.png)

### 4. Monthly Return Breakdown Matrix (Seaborn)
![Monthly Returns Heatmap](charts/07_monthly_returns_heatmap.png)

### 5. Individual Trade Return Distribution & Payoff Skew (Seaborn)
![Trade Returns Distribution](charts/08_trade_pnl_distribution.png)

### 6. Rolling 6-Month Sharpe Ratio (Matplotlib)
![Rolling Sharpe Ratio](charts/09_rolling_sharpe_ratio.png)

---

## 🔬 Walk-Forward / Out-of-Sample Validation

To ensure the strategy is not overfit to historical data, we split the 10-year dataset into two non-overlapping regimes:

| Period | Date Range | Total Return | CAGR | Sharpe Ratio | Max Drawdown | Win Rate | Profit Factor | Trades |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **In-Sample (Dev)** | 2015-01 to 2020-12 | **+30.14%** | **4.49%** | **0.65** | **-9.74%** | **50.0%** | **1.82** | 28 |
| **Out-of-Sample (Test)** | 2021-01 to 2024-12 | **-7.37%** | **-1.90%** | **-0.19** | **-21.86%** | **31.8%** | **0.74** | 22 |

### Why Out-of-Sample Testing Matters:
- **Market Regime Shift**: 2015–2020 was characterized by low interest rates and steady growth, where the strategy thrived (Sharpe 0.65, Max DD $<10\%$). The 2021–2024 period featured aggressive Fed rate hikes and choppy range-bound rotations, which produced whipsaw stop-outs for intermediate trend strategies.
- An honest quantitative report highlights both strengths and vulnerabilities across divergent macro regimes.

---

## 🧪 Robustness & Parameter Sensitivity Analysis

### 1. Moving Average Parameter Grid (25 Combinations)
![Parameter Sensitivity Heatmap](charts/10_parameter_sensitivity_heatmap.png)

- **Parameter Stability**: We evaluated Fast SMA ($[10, 15, 20, 25, 30]$) $\times$ Slow SMA ($[40, 50, 60, 75, 100]$).
- Performance remained positive across **all 25 combinations**, with Sharpe ratios spanning $0.18$ to $0.46$ and profit factors consistently above $1.18$. This proves the strategy operates in a **robust parameter plateau** rather than an over-optimized isolated spike.

### 2. Transaction Cost Friction Stress Testing

| Total Round-Trip Friction (bps) | Cost per Trade (%) | Total Return (%) | CAGR (%) | Sharpe Ratio | Profit Factor |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.0 bps (Zero Fee Fantasy)** | 0.00% | 35.95% | 3.12% | 0.44 | 1.62 |
| **5.0 bps (Low Institutional)** | 0.05% | 29.32% | 2.61% | 0.38 | 1.49 |
| **10.0 bps (Base Reality)** | 0.10% | 23.04% | 2.10% | 0.31 | 1.38 |
| **20.0 bps (Retail Brokerage)** | 0.20% | 11.34% | 1.08% | 0.18 | 1.18 |
| **30.0 bps (High Slippage)** | 0.30% | 0.82% | 0.08% | 0.05 | 1.01 |

---

## 💼 Quantitative & Trading Analyst Insights

1. **Downside Risk & Capital Preservation**:
   The macro regime filter (Price > 200 SMA) prevented catastrophic drawdown events during the 2020 COVID flash crash and the 2022 market downturn, reducing maximum portfolio drawdown from $-34.10\%$ down to $-21.86\%$.

2. **The Mathematics of Expectancy in Trend Following**:
   A win rate of $44.0\%$ is fully normal and healthy for systematic trend strategies. The system achieves profitability because its **Win/Loss Ratio is $1.87$** (average win $+3.37\%$ vs average loss $-1.81\%$). In quantitative trading, *magnitude of return matters more than accuracy rate*.

3. **Cash Drag vs Capital Allocation**:
   The strategy was invested in the market only $47.1\%$ of the time. While holding cash for $52.9\%$ of the decade created cash drag during strong bull runs, in a multi-asset hedge fund setting, that unallocated cash earns the **Risk-Free Treasury Yield** (e.g. 4–5% in money markets) or is allocated to uncorrelated alternative alpha strategies.

4. **Regime Dependency**:
   Trend-following strategies underperform during sideways, range-bound whipsaw markets (such as 2022–2023) and outperform during smooth directional momentum regimes.

---

## 🚀 How to Run the Project

### Prerequisites
- Python 3.10, 3.11, or 3.12
- Git

### Installation
```bash
# 1. Clone the repository
git clone https://github.com/your-username/Quantitative-Trading-Strategy.git
cd Quantitative-Trading-Strategy

# 2. Create and activate a virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Running the End-to-End Pipeline
```bash
python main.py
```
*This executes data download, data validation, indicator calculation, backtesting, metric computation, out-of-sample analysis, sensitivity sweeping, and outputs all charts into `charts/` and data into `results/`.*

### Running the Automated Unit Test Suite
```bash
pytest -v tests/
```

### Launching the Jupyter Notebook
```bash
jupyter notebook notebooks/trading_strategy_analysis.ipynb
```

---

## 🔮 Limitations & Future Improvements

1. **Short Selling Capability**: Implementing inverse ETF / short-selling logic during confirmed bear regimes ($\text{Close} < \text{SMA}_{200}$).
2. **Multi-Asset Portfolio Universe**: Expanding from a single ETF (`SPY`) to a diversified basket of liquid assets (e.g., `QQQ`, `IWM`, `TLT`, `GLD`) with risk-parity allocation.
3. **Dynamic Cash Yield**: Modeling active cash reinvestment into short-term US Treasury Bills (SOFR / 3M T-Bills) when out of the market.
4. **Machine Learning Regime Classification**: Incorporating Hidden Markov Models (HMM) or statistical regime switching (reserved for the companion ML trading project).

---

## ⚠️ Disclaimer
*This project is built strictly for educational, academic, and analytical portfolio demonstration purposes. It does not constitute financial, investment, or trading advice. Past performance is no guarantee of future market returns.*
