"""
Robustness Analysis & Out-of-Sample Validation Engine
=====================================================

Performs quantitative stability checks:
1. Walk-Forward / Out-of-Sample Validation (In-Sample Dev Period vs Out-of-Sample Test Period).
2. Parameter Grid Sensitivity Analysis (Moving average combinations, RSI bands, stop losses).
3. Transaction Cost Friction Stress Testing (0 bps to 25 bps).
"""

from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd

from src.indicators import TechnicalIndicators
from src.strategy import RuleBasedStrategy
from src.risk_management import RiskManager
from src.backtest import BacktestEngine
from src.performance import PerformanceMetrics


class RobustnessAnalyzer:
    """
    Evaluates out-of-sample stability and multi-parameter sensitivity.
    """

    def __init__(self, df: pd.DataFrame, initial_capital: float = 100000.0):
        """
        Initialize analyzer.

        Parameters
        ----------
        df : pd.DataFrame
            Cleaned price data with indicators.
        initial_capital : float
            Starting cash.
        """
        self.df = df.copy()
        self.initial_capital = initial_capital

    def run_out_of_sample_split(
        self,
        split_date: str = "2021-01-01",
        fast_ma: int = 20,
        slow_ma: int = 50,
    ) -> Dict[str, Any]:
        """
        Split dataset into In-Sample (Development) and Out-of-Sample (Validation) periods.

        Parameters
        ----------
        split_date : str
            Date dividing development from unseen validation period.
        fast_ma : int
            Fast MA period.
        slow_ma : int
            Slow MA period.

        Returns
        -------
        Dict[str, Any]
            Comparative metrics for In-Sample vs Out-of-Sample periods.
        """
        print(f"[Robustness] Running In-Sample vs Out-of-Sample validation split at {split_date}...")

        # In-Sample period
        in_sample_df = self.df.loc[self.df.index < split_date].copy()
        # Out-of-Sample period
        out_sample_df = self.df.loc[self.df.index >= split_date].copy()

        # Run In-Sample
        strategy = RuleBasedStrategy(fast_ma=fast_ma, slow_ma=slow_ma)
        is_strat_df = strategy.generate_signals(in_sample_df)
        engine_is = BacktestEngine(initial_capital=self.initial_capital)
        port_is, trades_is = engine_is.run(is_strat_df)
        metrics_is = PerformanceMetrics.compute_all_metrics(port_is, trades_is)

        # Run Out-of-Sample
        oos_strat_df = strategy.generate_signals(out_sample_df)
        engine_oos = BacktestEngine(initial_capital=self.initial_capital)
        port_oos, trades_oos = engine_oos.run(oos_strat_df)
        metrics_oos = PerformanceMetrics.compute_all_metrics(port_oos, trades_oos)

        comparison_df = pd.DataFrame([
            {
                "Period": "In-Sample (Dev)",
                "Date_Range": f"{in_sample_df.index[0].strftime('%Y-%m')} to {in_sample_df.index[-1].strftime('%Y-%m')}",
                "Total_Return_Pct": round(metrics_is["Total_Return_Strategy"] * 100, 2),
                "CAGR_Pct": round(metrics_is["CAGR_Strategy"] * 100, 2),
                "Sharpe_Ratio": round(metrics_is["Sharpe_Strategy"], 2),
                "Sortino_Ratio": round(metrics_is["Sortino_Strategy"], 2),
                "Max_Drawdown_Pct": round(metrics_is["Max_Drawdown_Strategy"] * 100, 2),
                "Win_Rate_Pct": round(metrics_is["Win_Rate_Pct"], 2),
                "Profit_Factor": round(metrics_is["Profit_Factor"], 2),
                "Total_Trades": metrics_is["Total_Trades"],
            },
            {
                "Period": "Out-of-Sample (Test)",
                "Date_Range": f"{out_sample_df.index[0].strftime('%Y-%m')} to {out_sample_df.index[-1].strftime('%Y-%m')}",
                "Total_Return_Pct": round(metrics_oos["Total_Return_Strategy"] * 100, 2),
                "CAGR_Pct": round(metrics_oos["CAGR_Strategy"] * 100, 2),
                "Sharpe_Ratio": round(metrics_oos["Sharpe_Strategy"], 2),
                "Sortino_Ratio": round(metrics_oos["Sortino_Strategy"], 2),
                "Max_Drawdown_Pct": round(metrics_oos["Max_Drawdown_Strategy"] * 100, 2),
                "Win_Rate_Pct": round(metrics_oos["Win_Rate_Pct"], 2),
                "Profit_Factor": round(metrics_oos["Profit_Factor"], 2),
                "Total_Trades": metrics_oos["Total_Trades"],
            },
        ])

        return {
            "comparison_table": comparison_df,
            "metrics_in_sample": metrics_is,
            "metrics_out_of_sample": metrics_oos,
            "portfolio_is": port_is,
            "portfolio_oos": port_oos,
        }

    def run_parameter_sensitivity_grid(
        self,
        fast_windows: List[int] = [10, 15, 20, 25, 30],
        slow_windows: List[int] = [40, 50, 60, 75, 100],
    ) -> pd.DataFrame:
        """
        Sweep across Fast and Slow Moving Average parameter combinations.

        Parameters
        ----------
        fast_windows : List[int]
            Candidate short-term lookbacks.
        slow_windows : List[int]
            Candidate medium-term lookbacks.

        Returns
        -------
        pd.DataFrame
            Parameter grid results with Sharpe, CAGR, Max Drawdown, and Win Rate.
        """
        print(f"[Robustness] Evaluating parameter sensitivity across {len(fast_windows)}x{len(slow_windows)} combinations...")
        results = []

        base_df = self.df.copy()

        for fast in fast_windows:
            for slow in slow_windows:
                if fast >= slow:
                    continue

                # Ensure needed columns exist
                temp_df = base_df.copy()
                temp_df[f"SMA_{fast}"] = TechnicalIndicators.calculate_sma(temp_df["Close"], window=fast)
                temp_df[f"SMA_{slow}"] = TechnicalIndicators.calculate_sma(temp_df["Close"], window=slow)

                strategy = RuleBasedStrategy(fast_ma=fast, slow_ma=slow)
                strat_df = strategy.generate_signals(temp_df)
                engine = BacktestEngine(initial_capital=self.initial_capital)
                port_df, trades_df = engine.run(strat_df)
                metrics = PerformanceMetrics.compute_all_metrics(port_df, trades_df)

                results.append({
                    "Fast_MA": fast,
                    "Slow_MA": slow,
                    "Total_Return_Pct": round(metrics["Total_Return_Strategy"] * 100, 2),
                    "CAGR_Pct": round(metrics["CAGR_Strategy"] * 100, 2),
                    "Sharpe_Ratio": round(metrics["Sharpe_Strategy"], 2),
                    "Sortino_Ratio": round(metrics["Sortino_Strategy"], 2),
                    "Max_Drawdown_Pct": round(metrics["Max_Drawdown_Strategy"] * 100, 2),
                    "Win_Rate_Pct": round(metrics["Win_Rate_Pct"], 2),
                    "Profit_Factor": round(metrics["Profit_Factor"], 2),
                    "Total_Trades": metrics["Total_Trades"],
                })

        return pd.DataFrame(results)

    def run_transaction_cost_stress_test(
        self,
        cost_bps_levels: List[float] = [0.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0],
    ) -> pd.DataFrame:
        """
        Evaluate strategy resilience to varying broker commissions and execution slippage.
        """
        print(f"[Robustness] Stress testing transaction costs from {cost_bps_levels[0]} bps to {cost_bps_levels[-1]} bps...")
        results = []

        strategy = RuleBasedStrategy(fast_ma=20, slow_ma=50)
        strat_df = strategy.generate_signals(self.df)

        for cost_bps in cost_bps_levels:
            engine = BacktestEngine(
                initial_capital=self.initial_capital,
                commission_bps=cost_bps / 2.0,
                slippage_bps=cost_bps / 2.0,
            )
            port_df, trades_df = engine.run(strat_df)
            metrics = PerformanceMetrics.compute_all_metrics(port_df, trades_df)

            results.append({
                "Total_Cost_Bps": cost_bps,
                "Cost_Per_Trade_Pct": round(cost_bps / 100.0, 3),
                "Total_Return_Pct": round(metrics["Total_Return_Strategy"] * 100, 2),
                "CAGR_Pct": round(metrics["CAGR_Strategy"] * 100, 2),
                "Sharpe_Ratio": round(metrics["Sharpe_Strategy"], 2),
                "Profit_Factor": round(metrics["Profit_Factor"], 2),
            })

        return pd.DataFrame(results)
