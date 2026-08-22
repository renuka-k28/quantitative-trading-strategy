"""
Performance Evaluation & Risk-Adjusted Quantitative Metrics
===========================================================

Calculates comprehensive financial analytics for investment strategies:
- Return metrics: Total Return, CAGR, Alpha, Average Trade Return
- Risk metrics: Annualized Volatility, Downside Deviation, Max Drawdown, Max DD Duration
- Risk-adjusted ratios: Sharpe Ratio, Sortino Ratio, Calmar Ratio, Profit Factor
- Trade execution metrics: Win Rate, Best/Worst Trade, Win/Loss Ratio, Exposure Time
"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd


class PerformanceMetrics:
    """
    Computes institutional risk, return, and trade statistics.
    """

    @staticmethod
    def calculate_cagr(start_val: float, end_val: float, num_years: float) -> float:
        """
        Calculate Compound Annual Growth Rate (CAGR).
        CAGR = (End_Val / Start_Val) ** (1 / num_years) - 1
        """
        if start_val <= 0 or end_val <= 0 or num_years <= 0:
            return 0.0
        return (end_val / start_val) ** (1.0 / num_years) - 1.0

    @staticmethod
    def calculate_sharpe_ratio(
        returns: pd.Series,
        risk_free_rate: float = 0.0,
        periods_per_year: int = 252,
    ) -> float:
        """
        Calculate Annualized Sharpe Ratio.
        Sharpe = ((E[R] - R_f) / std(R)) * sqrt(252)
        """
        excess_returns = returns - (risk_free_rate / periods_per_year)
        std = excess_returns.std()
        if std == 0 or np.isnan(std):
            return 0.0
        return (excess_returns.mean() / std) * np.sqrt(periods_per_year)

    @staticmethod
    def calculate_sortino_ratio(
        returns: pd.Series,
        risk_free_rate: float = 0.0,
        periods_per_year: int = 252,
    ) -> float:
        """
        Calculate Annualized Sortino Ratio.
        Sortino = ((E[R] - R_f) / Downside_Deviation) * sqrt(252)
        """
        excess_returns = returns - (risk_free_rate / periods_per_year)
        downside_returns = excess_returns[excess_returns < 0]
        if len(downside_returns) == 0:
            return 0.0
        downside_dev = np.sqrt(np.mean(downside_returns ** 2))
        if downside_dev == 0 or np.isnan(downside_dev):
            return 0.0
        return (excess_returns.mean() / downside_dev) * np.sqrt(periods_per_year)

    @staticmethod
    def calculate_drawdowns(equity_curve: pd.Series) -> Dict[str, Any]:
        """
        Calculate Maximum Drawdown and Max Drawdown Duration.
        """
        high_watermark = equity_curve.cummax()
        drawdown = (equity_curve - high_watermark) / high_watermark
        max_drawdown = float(drawdown.min())

        # Calculate max drawdown duration in trading days
        is_drawdown = drawdown < 0
        current_duration = 0
        max_duration = 0

        for in_dd in is_drawdown:
            if in_dd:
                current_duration += 1
                max_duration = max(max_duration, current_duration)
            else:
                current_duration = 0

        return {
            "max_drawdown": max_drawdown,
            "max_drawdown_duration_days": max_duration,
            "drawdown_series": drawdown,
        }

    @classmethod
    def compute_all_metrics(
        cls,
        portfolio_df: pd.DataFrame,
        trades_df: pd.DataFrame,
        risk_free_rate: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Compute full metric suite for both Strategy and Benchmark.

        Parameters
        ----------
        portfolio_df : pd.DataFrame
            Daily portfolio history.
        trades_df : pd.DataFrame
            Executed trades log.
        risk_free_rate : float
            Annual risk-free rate (e.g. 0.02 = 2.0%).

        Returns
        -------
        Dict[str, Any]
            Dictionary of calculated performance metrics.
        """
        # Time horizons
        total_days = len(portfolio_df)
        num_years = total_days / 252.0 if total_days > 0 else 1.0

        # Strategy Equity
        strat_start_val = portfolio_df["Portfolio_Equity"].iloc[0]
        strat_end_val = portfolio_df["Portfolio_Equity"].iloc[-1]
        strat_total_return = (strat_end_val - strat_start_val) / strat_start_val
        strat_cagr = cls.calculate_cagr(strat_start_val, strat_end_val, num_years)
        strat_vol = portfolio_df["Strategy_Daily_Return"].std() * np.sqrt(252)
        strat_sharpe = cls.calculate_sharpe_ratio(portfolio_df["Strategy_Daily_Return"], risk_free_rate)
        strat_sortino = cls.calculate_sortino_ratio(portfolio_df["Strategy_Daily_Return"], risk_free_rate)
        strat_dd = cls.calculate_drawdowns(portfolio_df["Portfolio_Equity"])
        strat_calmar = (strat_cagr / abs(strat_dd["max_drawdown"])) if strat_dd["max_drawdown"] != 0 else 0.0

        # Benchmark Equity
        bench_start_val = portfolio_df["Benchmark_Equity"].iloc[0]
        bench_end_val = portfolio_df["Benchmark_Equity"].iloc[-1]
        bench_total_return = (bench_end_val - bench_start_val) / bench_start_val
        bench_cagr = cls.calculate_cagr(bench_start_val, bench_end_val, num_years)
        bench_vol = portfolio_df["Benchmark_Daily_Return"].std() * np.sqrt(252)
        bench_sharpe = cls.calculate_sharpe_ratio(portfolio_df["Benchmark_Daily_Return"], risk_free_rate)
        bench_sortino = cls.calculate_sortino_ratio(portfolio_df["Benchmark_Daily_Return"], risk_free_rate)
        bench_dd = cls.calculate_drawdowns(portfolio_df["Benchmark_Equity"])
        bench_calmar = (bench_cagr / abs(bench_dd["max_drawdown"])) if bench_dd["max_drawdown"] != 0 else 0.0

        # Exposure time (% of days invested)
        exposure_pct = (portfolio_df["In_Position"].sum() / total_days) * 100.0 if total_days > 0 else 0.0

        # Beta and Alpha (CAPM)
        cov_matrix = np.cov(portfolio_df["Strategy_Daily_Return"], portfolio_df["Benchmark_Daily_Return"])
        bench_variance = cov_matrix[1, 1]
        beta = cov_matrix[0, 1] / bench_variance if bench_variance > 0 else 1.0
        alpha = (strat_cagr - (risk_free_rate + beta * (bench_cagr - risk_free_rate)))

        # Trade Log Statistics
        total_trades = len(trades_df)
        if total_trades > 0:
            winning_trades = trades_df[trades_df["Trade_PnL"] > 0]
            losing_trades = trades_df[trades_df["Trade_PnL"] < 0]
            win_rate = (len(winning_trades) / total_trades) * 100.0

            gross_profits = winning_trades["Trade_PnL"].sum()
            gross_losses = abs(losing_trades["Trade_PnL"].sum())
            profit_factor = (gross_profits / gross_losses) if gross_losses > 0 else (999.0 if gross_profits > 0 else 0.0)

            avg_win_pct = winning_trades["Trade_Return_Pct"].mean() if len(winning_trades) > 0 else 0.0
            avg_loss_pct = losing_trades["Trade_Return_Pct"].mean() if len(losing_trades) > 0 else 0.0
            win_loss_ratio = (avg_win_pct / abs(avg_loss_pct)) if avg_loss_pct != 0 else 0.0

            best_trade_pct = trades_df["Trade_Return_Pct"].max()
            worst_trade_pct = trades_df["Trade_Return_Pct"].min()
            avg_holding_days = trades_df["Holding_Days"].mean()
        else:
            win_rate = 0.0
            profit_factor = 0.0
            avg_win_pct = 0.0
            avg_loss_pct = 0.0
            win_loss_ratio = 0.0
            best_trade_pct = 0.0
            worst_trade_pct = 0.0
            avg_holding_days = 0.0

        metrics = {
            "Total_Return_Strategy": strat_total_return,
            "Total_Return_Benchmark": bench_total_return,
            "CAGR_Strategy": strat_cagr,
            "CAGR_Benchmark": bench_cagr,
            "Annual_Vol_Strategy": strat_vol,
            "Annual_Vol_Benchmark": bench_vol,
            "Sharpe_Strategy": strat_sharpe,
            "Sharpe_Benchmark": bench_sharpe,
            "Sortino_Strategy": strat_sortino,
            "Sortino_Benchmark": bench_sortino,
            "Max_Drawdown_Strategy": strat_dd["max_drawdown"],
            "Max_Drawdown_Benchmark": bench_dd["max_drawdown"],
            "Max_DD_Duration_Strategy_Days": strat_dd["max_drawdown_duration_days"],
            "Max_DD_Duration_Benchmark_Days": bench_dd["max_drawdown_duration_days"],
            "Calmar_Strategy": strat_calmar,
            "Calmar_Benchmark": bench_calmar,
            "Beta": beta,
            "Alpha": alpha,
            "Exposure_Pct": exposure_pct,
            "Total_Trades": total_trades,
            "Win_Rate_Pct": win_rate,
            "Profit_Factor": profit_factor,
            "Avg_Win_Pct": avg_win_pct,
            "Avg_Loss_Pct": avg_loss_pct,
            "Win_Loss_Ratio": win_loss_ratio,
            "Best_Trade_Pct": best_trade_pct,
            "Worst_Trade_Pct": worst_trade_pct,
            "Avg_Holding_Days": avg_holding_days,
            "Num_Years": num_years,
        }

        return metrics

    @classmethod
    def generate_comparison_table(cls, metrics: Dict[str, Any]) -> pd.DataFrame:
        """
        Build an institutional comparison table between Strategy and Benchmark.

        Parameters
        ----------
        metrics : Dict[str, Any]
            Output dictionary from compute_all_metrics.

        Returns
        -------
        pd.DataFrame
            Clean structured comparison DataFrame.
        """
        rows = [
            {"Metric": "Initial Capital", "Strategy": "$100,000.00", "Buy & Hold Benchmark": "$100,000.00"},
            {"Metric": "Total Return", "Strategy": f"{metrics['Total_Return_Strategy'] * 100:.2f}%", "Buy & Hold Benchmark": f"{metrics['Total_Return_Benchmark'] * 100:.2f}%"},
            {"Metric": "CAGR", "Strategy": f"{metrics['CAGR_Strategy'] * 100:.2f}%", "Buy & Hold Benchmark": f"{metrics['CAGR_Benchmark'] * 100:.2f}%"},
            {"Metric": "Annualized Volatility", "Strategy": f"{metrics['Annual_Vol_Strategy'] * 100:.2f}%", "Buy & Hold Benchmark": f"{metrics['Annual_Vol_Benchmark'] * 100:.2f}%"},
            {"Metric": "Sharpe Ratio (Rf=0%)", "Strategy": f"{metrics['Sharpe_Strategy']:.2f}", "Buy & Hold Benchmark": f"{metrics['Sharpe_Benchmark']:.2f}"},
            {"Metric": "Sortino Ratio", "Strategy": f"{metrics['Sortino_Strategy']:.2f}", "Buy & Hold Benchmark": f"{metrics['Sortino_Benchmark']:.2f}"},
            {"Metric": "Maximum Drawdown", "Strategy": f"{metrics['Max_Drawdown_Strategy'] * 100:.2f}%", "Buy & Hold Benchmark": f"{metrics['Max_Drawdown_Benchmark'] * 100:.2f}%"},
            {"Metric": "Max Drawdown Duration", "Strategy": f"{metrics['Max_DD_Duration_Strategy_Days']} days", "Buy & Hold Benchmark": f"{metrics['Max_DD_Duration_Benchmark_Days']} days"},
            {"Metric": "Calmar Ratio", "Strategy": f"{metrics['Calmar_Strategy']:.2f}", "Buy & Hold Benchmark": f"{metrics['Calmar_Benchmark']:.2f}"},
            {"Metric": "Market Beta", "Strategy": f"{metrics['Beta']:.2f}", "Buy & Hold Benchmark": "1.00"},
            {"Metric": "Alpha (Annualized)", "Strategy": f"{metrics['Alpha'] * 100:.2f}%", "Buy & Hold Benchmark": "0.00%"},
            {"Metric": "Market Exposure", "Strategy": f"{metrics['Exposure_Pct']:.1f}%", "Buy & Hold Benchmark": "100.0%"},
            {"Metric": "Total Completed Trades", "Strategy": f"{metrics['Total_Trades']}", "Buy & Hold Benchmark": "1"},
            {"Metric": "Win Rate", "Strategy": f"{metrics['Win_Rate_Pct']:.2f}%", "Buy & Hold Benchmark": "N/A"},
            {"Metric": "Profit Factor", "Strategy": f"{metrics['Profit_Factor']:.2f}", "Buy & Hold Benchmark": "N/A"},
            {"Metric": "Average Win", "Strategy": f"{metrics['Avg_Win_Pct']:.2f}%", "Buy & Hold Benchmark": "N/A"},
            {"Metric": "Average Loss", "Strategy": f"{metrics['Avg_Loss_Pct']:.2f}%", "Buy & Hold Benchmark": "N/A"},
            {"Metric": "Win / Loss Ratio", "Strategy": f"{metrics['Win_Loss_Ratio']:.2f}", "Buy & Hold Benchmark": "N/A"},
            {"Metric": "Best Trade", "Strategy": f"{metrics['Best_Trade_Pct']:.2f}%", "Buy & Hold Benchmark": "N/A"},
            {"Metric": "Worst Trade", "Strategy": f"{metrics['Worst_Trade_Pct']:.2f}%", "Buy & Hold Benchmark": "N/A"},
            {"Metric": "Avg Holding Period", "Strategy": f"{metrics['Avg_Holding_Days']:.1f} days", "Buy & Hold Benchmark": f"{int(metrics['Num_Years'] * 252)} days"},
        ]

        return pd.DataFrame(rows)
