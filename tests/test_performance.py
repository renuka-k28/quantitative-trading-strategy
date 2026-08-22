"""
Unit Tests: Performance Metrics & Benchmark Analytics
"""

import numpy as np
import pandas as pd
import pytest

from src.performance import PerformanceMetrics


def test_cagr_calculation():
    # $100 -> $200 in 3 years = (2)^(1/3) - 1 ≈ 25.99%
    cagr = PerformanceMetrics.calculate_cagr(100.0, 200.0, 3.0)
    assert abs(cagr - 0.259921) < 1e-4


def test_sharpe_ratio():
    # Zero variance returns
    flat_returns = pd.Series([0.01] * 252)
    sharpe_zero_var = PerformanceMetrics.calculate_sharpe_ratio(flat_returns)
    assert sharpe_zero_var == 0.0

    # Normal returns
    np.random.seed(42)
    daily_rets = pd.Series(np.random.normal(0.0005, 0.01, 252))
    sharpe = PerformanceMetrics.calculate_sharpe_ratio(daily_rets)
    assert not np.isnan(sharpe)
    assert isinstance(sharpe, (float, np.floating))


def test_drawdowns_calculation():
    equity = pd.Series([100, 110, 120, 90, 80, 100, 130])
    dd_dict = PerformanceMetrics.calculate_drawdowns(equity)

    # Max peak was 120, lowest valley after that was 80 -> (80 - 120)/120 = -33.33%
    assert abs(dd_dict["max_drawdown"] - (-40.0 / 120.0)) < 1e-5
    assert dd_dict["max_drawdown_duration_days"] >= 2


def test_full_metric_computation():
    dates = pd.date_range("2023-01-01", periods=252, freq="B")
    np.random.seed(42)
    strat_rets = pd.Series(np.random.normal(0.0006, 0.008, 252), index=dates)
    bench_rets = pd.Series(np.random.normal(0.0004, 0.012, 252), index=dates)

    strat_equity = 100000.0 * (1 + strat_rets).cumprod()
    bench_equity = 100000.0 * (1 + bench_rets).cumprod()

    port_df = pd.DataFrame(
        {
            "Portfolio_Equity": strat_equity,
            "Benchmark_Equity": bench_equity,
            "Strategy_Daily_Return": strat_rets,
            "Benchmark_Daily_Return": bench_rets,
            "In_Position": [1] * 252,
        },
        index=dates,
    )

    trades_df = pd.DataFrame([
        {"Trade_ID": 1, "Trade_PnL": 500.0, "Trade_Return_Pct": 5.0, "Holding_Days": 10},
        {"Trade_ID": 2, "Trade_PnL": -200.0, "Trade_Return_Pct": -2.0, "Holding_Days": 5},
    ])

    metrics = PerformanceMetrics.compute_all_metrics(port_df, trades_df)
    assert "CAGR_Strategy" in metrics
    assert "Sharpe_Strategy" in metrics
    assert metrics["Total_Trades"] == 2
    assert metrics["Win_Rate_Pct"] == 50.0
    assert metrics["Profit_Factor"] == 2.5  # 500 / 200

    comp_table = PerformanceMetrics.generate_comparison_table(metrics)
    assert isinstance(comp_table, pd.DataFrame)
    assert len(comp_table) > 10
