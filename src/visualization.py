"""
Quantitative Financial Visualization Engine
============================================

Implements institutional-quality visual analytics:
- Matplotlib: Price action with buy/sell execution markers, portfolio equity curves,
  underwater drawdowns, and rolling Sharpe ratios.
- Seaborn: Daily return distributions with KDE/skewness moments, trade PnL distributions,
  monthly performance returns heatmap, and parameter sensitivity heatmaps.
"""

import os
from typing import Optional, Dict, Any, List
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


# Global aesthetic configuration
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["grid.color"] = "#E5E5E5"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.alpha"] = 0.7


class Visualizer:
    """
    Financial plotting suite exporting publication-grade charts.
    """

    def __init__(self, charts_dir: str = "charts"):
        """
        Initialize Visualizer.

        Parameters
        ----------
        charts_dir : str
            Target directory to persist high-resolution PNG charts.
        """
        self.charts_dir = charts_dir
        os.makedirs(self.charts_dir, exist_ok=True)

    def plot_price_and_volume_eda(
        self,
        df: pd.DataFrame,
        symbol: str = "SPY",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        EDA Plot: Historical Price and Volume (Matplotlib).
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

        ax1.plot(df.index, df["Close"], color="#1f77b4", linewidth=1.5, label=f"{symbol} Close Price")
        if "SMA_50" in df.columns:
            ax1.plot(df.index, df["SMA_50"], color="#ff7f0e", linestyle="--", linewidth=1.2, label="SMA 50")
        if "SMA_200" in df.columns:
            ax1.plot(df.index, df["SMA_200"], color="#2ca02c", linestyle="-.", linewidth=1.2, label="SMA 200")

        ax1.set_title(f"{symbol} Historical Price & Trend Analysis (EDA)", fontsize=14, fontweight="bold", pad=12)
        ax1.set_ylabel("Price ($)", fontsize=11, fontweight="bold")
        ax1.legend(loc="upper left", frameon=True)
        ax1.grid(True, linestyle="--", alpha=0.5)

        # Volume subplot
        colors = np.where(df["Close"] >= df["Open"], "#2ca02c", "#d62728")
        ax2.bar(df.index, df["Volume"] / 1e6, color=colors, alpha=0.6, width=1.0)
        ax2.set_title("Trading Volume (Millions of Shares)", fontsize=11, fontweight="bold", pad=6)
        ax2.set_ylabel("Volume (M)", fontsize=10)
        ax2.set_xlabel("Date", fontsize=11, fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        save_file = save_path or os.path.join(self.charts_dir, "01_price_and_volume_eda.png")
        fig.savefig(save_file, dpi=300, bbox_inches="tight")
        print(f"[Visualizer] Saved: {save_file}")
        return fig

    def plot_daily_returns_distribution(
        self,
        df: pd.DataFrame,
        symbol: str = "SPY",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        EDA Plot: Daily Returns Distribution & Statistical Moments (Seaborn).
        """
        returns = df["Daily_Return"].dropna() * 100.0  # In percent

        mean_val = returns.mean()
        std_val = returns.std()
        skew_val = stats.skew(returns)
        kurt_val = stats.kurtosis(returns)

        fig, ax = plt.subplots(figsize=(12, 6))

        # Seaborn distribution plot
        sns.histplot(returns, kde=True, bins=70, color="#1f77b4", stat="density", alpha=0.45, ax=ax, label="Empirical Returns")

        # Overlay fitted normal distribution
        x = np.linspace(returns.min(), returns.max(), 500)
        p = stats.norm.pdf(x, mean_val, std_val)
        ax.plot(x, p, "r--", linewidth=1.8, label=f"Fitted Normal (μ={mean_val:.2f}%, σ={std_val:.2f}%)")

        ax.axvline(0, color="black", linestyle="-", linewidth=0.8, alpha=0.7)
        ax.axvline(mean_val, color="blue", linestyle=":", linewidth=1.5, label=f"Mean ({mean_val:.2f}%)")
        ax.axvline(mean_val - 2 * std_val, color="orange", linestyle="--", linewidth=1.2, label=f"-2σ ({mean_val - 2*std_val:.2f}%)")
        ax.axvline(mean_val + 2 * std_val, color="orange", linestyle="--", linewidth=1.2, label=f"+2σ ({mean_val + 2*std_val:.2f}%)")

        # Stats text box
        stats_text = (
            f"Sample Size: {len(returns):,}\n"
            f"Daily Mean: {mean_val:.3f}%\n"
            f"Daily Std Dev: {std_val:.3f}%\n"
            f"Skewness: {skew_val:.3f}\n"
            f"Excess Kurtosis: {kurt_val:.3f}\n"
            f"Annualized Vol: {std_val * np.sqrt(252):.2f}%"
        )
        ax.text(
            0.03,
            0.95,
            stats_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.9),
        )

        ax.set_title(f"{symbol} Daily Return Distribution & Kurtosis Analysis", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Daily Return (%)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Probability Density", fontsize=11, fontweight="bold")
        ax.legend(loc="upper right", frameon=True)
        ax.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        save_file = save_path or os.path.join(self.charts_dir, "02_daily_returns_distribution.png")
        fig.savefig(save_file, dpi=300, bbox_inches="tight")
        print(f"[Visualizer] Saved: {save_file}")
        return fig

    def plot_rolling_volatility_eda(
        self,
        df: pd.DataFrame,
        symbol: str = "SPY",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        EDA Plot: Rolling Volatility & Regime Changes (Matplotlib).
        """
        vol_20 = df["Daily_Return"].rolling(20).std() * np.sqrt(252) * 100.0
        vol_60 = df["Daily_Return"].rolling(60).std() * np.sqrt(252) * 100.0

        fig, ax = plt.subplots(figsize=(14, 6))

        ax.plot(df.index, vol_20, label="20-Day Realized Volatility (Annualized %)", color="#d62728", linewidth=1.4, alpha=0.85)
        ax.plot(df.index, vol_60, label="60-Day Realized Volatility (Annualized %)", color="#1f77b4", linewidth=1.8)

        # Baseline mean volatility
        mean_vol = vol_60.mean()
        ax.axhline(mean_vol, color="black", linestyle="--", linewidth=1.0, label=f"Historical Average ({mean_vol:.1f}%)")

        ax.set_title(f"{symbol} Historical Realized Volatility Clusters & Regimes", fontsize=14, fontweight="bold", pad=12)
        ax.set_ylabel("Annualized Volatility (%)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Date", fontsize=11, fontweight="bold")
        ax.legend(loc="upper right", frameon=True)
        ax.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        save_file = save_path or os.path.join(self.charts_dir, "03_rolling_volatility_eda.png")
        fig.savefig(save_file, dpi=300, bbox_inches="tight")
        print(f"[Visualizer] Saved: {save_file}")
        return fig

    def plot_strategy_trading_signals(
        self,
        df: pd.DataFrame,
        trades_df: pd.DataFrame,
        symbol: str = "SPY",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Strategy Plot: Price Chart with Moving Averages & Buy/Sell Markers (Matplotlib).
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

        # Price & Moving Averages
        ax1.plot(df.index, df["Close"], label=f"{symbol} Close", color="#333333", alpha=0.7, linewidth=1.2)
        if "SMA_20" in df.columns:
            ax1.plot(df.index, df["SMA_20"], label="SMA 20 (Fast)", color="#2ca02c", linewidth=1.2)
        if "SMA_50" in df.columns:
            ax1.plot(df.index, df["SMA_50"], label="SMA 50 (Slow)", color="#ff7f0e", linewidth=1.2)
        if "SMA_200" in df.columns:
            ax1.plot(df.index, df["SMA_200"], label="SMA 200 (Regime Filter)", color="#9467bd", linestyle="--", linewidth=1.2)

        # Plot Buy / Sell Executions from trades_df
        if not trades_df.empty:
            ax1.scatter(
                pd.to_datetime(trades_df["Entry_Date"]),
                trades_df["Entry_Price"],
                marker="^",
                color="#00AA00",
                s=100,
                label=f"Buy / Long Entry ({len(trades_df)})",
                zorder=5,
                edgecolors="black",
            )
            ax1.scatter(
                pd.to_datetime(trades_df["Exit_Date"]),
                trades_df["Exit_Price"],
                marker="v",
                color="#CC0000",
                s=100,
                label=f"Sell / Exit ({len(trades_df)})",
                zorder=5,
                edgecolors="black",
            )

        ax1.set_title(f"Quantitative Trading Strategy: Entry & Exit Signal Executions ({symbol})", fontsize=14, fontweight="bold", pad=12)
        ax1.set_ylabel("Price ($)", fontsize=11, fontweight="bold")
        ax1.legend(loc="upper left", frameon=True)
        ax1.grid(True, linestyle="--", alpha=0.5)

        # Position exposure subplot
        if "Position" in df.columns:
            ax2.fill_between(df.index, 0, df["Position"], color="#2ca02c", alpha=0.3, step="post", label="Strategy Market Exposure (1=Invested, 0=Cash)")
            ax2.set_ylim(-0.1, 1.2)
            ax2.set_yticks([0, 1])
            ax2.set_yticklabels(["Cash", "100% Long"])
            ax2.set_ylabel("Exposure", fontsize=10, fontweight="bold")
            ax2.set_xlabel("Date", fontsize=11, fontweight="bold")
            ax2.legend(loc="upper left", frameon=True)
            ax2.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        save_file = save_path or os.path.join(self.charts_dir, "04_strategy_trading_signals.png")
        fig.savefig(save_file, dpi=300, bbox_inches="tight")
        print(f"[Visualizer] Saved: {save_file}")
        return fig

    def plot_equity_curve_comparison(
        self,
        portfolio_df: pd.DataFrame,
        metrics: Dict[str, Any],
        symbol: str = "SPY",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Strategy vs Benchmark Equity Curves (Matplotlib).
        """
        fig, ax = plt.subplots(figsize=(14, 7))

        ax.plot(
            portfolio_df.index,
            portfolio_df["Portfolio_Equity"],
            label=f"Rule-Based Strategy (CAGR: {metrics['CAGR_Strategy']*100:.1f}%, Sharpe: {metrics['Sharpe_Strategy']:.2f})",
            color="#1f77b4",
            linewidth=2.2,
        )
        ax.plot(
            portfolio_df.index,
            portfolio_df["Benchmark_Equity"],
            label=f"Buy & Hold {symbol} Benchmark (CAGR: {metrics['CAGR_Benchmark']*100:.1f}%, Sharpe: {metrics['Sharpe_Benchmark']:.2f})",
            color="#7f7f7f",
            linestyle="--",
            linewidth=1.8,
        )

        ax.axhline(100000.0, color="black", linestyle=":", linewidth=1.0, alpha=0.7, label="Initial Capital ($100k)")

        ax.set_title("Portfolio Equity Growth: Strategy vs Buy & Hold Benchmark ($100k Base)", fontsize=14, fontweight="bold", pad=12)
        ax.set_ylabel("Portfolio Value ($ USD)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Date", fontsize=11, fontweight="bold")
        ax.yaxis.set_major_formatter("${x:,.0f}")
        ax.legend(loc="upper left", frameon=True, fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.5)

        # Performance summary overlay
        summary_box = (
            f"Strategy Total Return: {metrics['Total_Return_Strategy']*100:.1f}%\n"
            f"Benchmark Return: {metrics['Total_Return_Benchmark']*100:.1f}%\n"
            f"Strategy Max DD: {metrics['Max_Drawdown_Strategy']*100:.1f}%\n"
            f"Benchmark Max DD: {metrics['Max_Drawdown_Benchmark']*100:.1f}%\n"
            f"Strategy Exposure: {metrics['Exposure_Pct']:.1f}%"
        )
        ax.text(
            0.03,
            0.55,
            summary_box,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="center",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFFFFF", edgecolor="#B0C4DE", alpha=0.95),
        )

        plt.tight_layout()
        save_file = save_path or os.path.join(self.charts_dir, "05_equity_curve_comparison.png")
        fig.savefig(save_file, dpi=300, bbox_inches="tight")
        print(f"[Visualizer] Saved: {save_file}")
        return fig

    def plot_drawdown_curves(
        self,
        portfolio_df: pd.DataFrame,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Underwater Drawdown Comparison (Matplotlib).
        """
        fig, ax = plt.subplots(figsize=(14, 6))

        strat_dd = portfolio_df["Strategy_Drawdown"] * 100.0
        bench_dd = portfolio_df["Benchmark_Drawdown"] * 100.0

        ax.fill_between(portfolio_df.index, bench_dd, 0, color="#d62728", alpha=0.25, label=f"Benchmark Drawdown (Max: {bench_dd.min():.1f}%)")
        ax.plot(portfolio_df.index, bench_dd, color="#d62728", linewidth=1.0, alpha=0.6)

        ax.fill_between(portfolio_df.index, strat_dd, 0, color="#1f77b4", alpha=0.45, label=f"Strategy Drawdown (Max: {strat_dd.min():.1f}%)")
        ax.plot(portfolio_df.index, strat_dd, color="#1f77b4", linewidth=1.5)

        ax.set_title("Underwater Portfolio Drawdown Profile (Strategy vs Benchmark)", fontsize=14, fontweight="bold", pad=12)
        ax.set_ylabel("Drawdown (%)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Date", fontsize=11, fontweight="bold")
        ax.legend(loc="lower left", frameon=True)
        ax.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        save_file = save_path or os.path.join(self.charts_dir, "06_drawdown_underwater_chart.png")
        fig.savefig(save_file, dpi=300, bbox_inches="tight")
        print(f"[Visualizer] Saved: {save_file}")
        return fig

    def plot_monthly_returns_heatmap(
        self,
        portfolio_df: pd.DataFrame,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Monthly Performance 2D Heatmap (Seaborn).
        """
        # Resample daily portfolio returns into Monthly compounding returns
        daily_ret = portfolio_df["Strategy_Daily_Return"]
        monthly_ret = (1 + daily_ret).resample("ME" if hasattr(daily_ret.resample("ME"), "mean") else "M").prod() - 1.0

        monthly_df = pd.DataFrame({
            "Year": monthly_ret.index.year,
            "Month": monthly_ret.index.month,
            "Return": monthly_ret.values * 100.0,
        })

        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        heatmap_matrix = monthly_df.pivot(index="Year", columns="Month", values="Return")
        heatmap_matrix.columns = [month_names[m - 1] for m in heatmap_matrix.columns]

        fig, ax = plt.subplots(figsize=(13, max(5, len(heatmap_matrix) * 0.6)))

        cmap = sns.diverging_palette(10, 130, s=85, l=55, as_cmap=True)
        sns.heatmap(
            heatmap_matrix,
            annot=True,
            fmt=".1f",
            cmap=cmap,
            center=0.0,
            cbar_kws={"label": "Monthly Return (%)"},
            linewidths=0.5,
            ax=ax,
        )

        ax.set_title("Strategy Monthly Return Breakdown Matrix (%)", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Month", fontsize=11, fontweight="bold")
        ax.set_ylabel("Year", fontsize=11, fontweight="bold")

        plt.tight_layout()
        save_file = save_path or os.path.join(self.charts_dir, "07_monthly_returns_heatmap.png")
        fig.savefig(save_file, dpi=300, bbox_inches="tight")
        print(f"[Visualizer] Saved: {save_file}")
        return fig

    def plot_trade_return_distribution(
        self,
        trades_df: pd.DataFrame,
        metrics: Dict[str, Any],
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Trade PnL & Return Distribution (Seaborn).
        """
        if trades_df.empty:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.text(0.5, 0.5, "No Trades Executed", ha="center", va="center")
            return fig

        fig, ax = plt.subplots(figsize=(12, 6))

        trade_returns = trades_df["Trade_Return_Pct"]
        winning = trade_returns[trade_returns > 0]
        losing = trade_returns[trade_returns <= 0]

        # Seaborn histogram
        sns.histplot(trade_returns, bins=25, kde=True, color="#1f77b4", ax=ax, stat="count", alpha=0.6)

        ax.axvline(0, color="black", linestyle="-", linewidth=1.2)
        ax.axvline(trade_returns.mean(), color="blue", linestyle="--", linewidth=1.5, label=f"Mean Trade: {trade_returns.mean():.2f}%")

        stats_box = (
            f"Total Trades: {len(trades_df)}\n"
            f"Win Rate: {metrics['Win_Rate_Pct']:.1f}%\n"
            f"Profit Factor: {metrics['Profit_Factor']:.2f}\n"
            f"Avg Winner: {metrics['Avg_Win_Pct']:.2f}%\n"
            f"Avg Loser: {metrics['Avg_Loss_Pct']:.2f}%\n"
            f"Best Trade: {metrics['Best_Trade_Pct']:.2f}%\n"
            f"Worst Trade: {metrics['Worst_Trade_Pct']:.2f}%"
        )
        ax.text(
            0.75,
            0.95,
            stats_box,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.9),
        )

        ax.set_title("Trade Return Distribution & Win/Loss Statistics (Seaborn)", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Individual Trade Return (%)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Number of Trades", fontsize=11, fontweight="bold")
        ax.legend(loc="upper left", frameon=True)
        ax.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        save_file = save_path or os.path.join(self.charts_dir, "08_trade_pnl_distribution.png")
        fig.savefig(save_file, dpi=300, bbox_inches="tight")
        print(f"[Visualizer] Saved: {save_file}")
        return fig

    def plot_rolling_sharpe_ratio(
        self,
        portfolio_df: pd.DataFrame,
        window: int = 126,  # ~6 months
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Rolling 6-Month Sharpe Ratio (Matplotlib).
        """
        strat_ret = portfolio_df["Strategy_Daily_Return"]
        bench_ret = portfolio_df["Benchmark_Daily_Return"]

        strat_roll_sharpe = (strat_ret.rolling(window).mean() / strat_ret.rolling(window).std()) * np.sqrt(252)
        bench_roll_sharpe = (bench_ret.rolling(window).mean() / bench_ret.rolling(window).std()) * np.sqrt(252)

        fig, ax = plt.subplots(figsize=(14, 6))

        ax.plot(portfolio_df.index, strat_roll_sharpe, label=f"Strategy Rolling Sharpe ({window}d)", color="#1f77b4", linewidth=1.8)
        ax.plot(portfolio_df.index, bench_roll_sharpe, label=f"Benchmark Rolling Sharpe ({window}d)", color="#7f7f7f", linestyle="--", linewidth=1.3)

        ax.axhline(0, color="black", linestyle="-", linewidth=0.8, alpha=0.7)
        ax.axhline(1.0, color="#2ca02c", linestyle=":", linewidth=1.2, label="Sharpe = 1.0 (Good)")

        ax.set_title(f"Rolling {window}-Day (~6-Month) Risk-Adjusted Sharpe Ratio", fontsize=14, fontweight="bold", pad=12)
        ax.set_ylabel("Annualized Sharpe Ratio", fontsize=11, fontweight="bold")
        ax.set_xlabel("Date", fontsize=11, fontweight="bold")
        ax.legend(loc="upper right", frameon=True)
        ax.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        save_file = save_path or os.path.join(self.charts_dir, "09_rolling_sharpe_ratio.png")
        fig.savefig(save_file, dpi=300, bbox_inches="tight")
        print(f"[Visualizer] Saved: {save_file}")
        return fig

    def plot_parameter_sensitivity_heatmap(
        self,
        sensitivity_df: pd.DataFrame,
        metric: str = "Sharpe_Ratio",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Robustness Analysis: Parameter Sensitivity Heatmap (Seaborn).
        """
        if "Fast_MA" not in sensitivity_df.columns or "Slow_MA" not in sensitivity_df.columns:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.text(0.5, 0.5, "Sensitivity Data Missing Fast_MA / Slow_MA", ha="center", va="center")
            return fig

        pivot_table = sensitivity_df.pivot(index="Fast_MA", columns="Slow_MA", values=metric)

        fig, ax = plt.subplots(figsize=(10, 7))
        cmap = sns.color_palette("viridis", as_cmap=True)

        sns.heatmap(
            pivot_table,
            annot=True,
            fmt=".2f",
            cmap=cmap,
            cbar_kws={"label": f"Annualized {metric.replace('_', ' ')}"},
            linewidths=0.8,
            ax=ax,
        )

        ax.set_title(f"Parameter Robustness Grid: {metric.replace('_', ' ')} Heatmap (Seaborn)", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Slow Moving Average Window", fontsize=11, fontweight="bold")
        ax.set_ylabel("Fast Moving Average Window", fontsize=11, fontweight="bold")

        plt.tight_layout()
        save_file = save_path or os.path.join(self.charts_dir, "10_parameter_sensitivity_heatmap.png")
        fig.savefig(save_file, dpi=300, bbox_inches="tight")
        print(f"[Visualizer] Saved: {save_file}")
        return fig
