"""
Unit Tests: Backtesting Engine, Trade Execution & Risk Management
"""

import numpy as np
import pandas as pd
import pytest

from src.indicators import TechnicalIndicators
from src.strategy import RuleBasedStrategy
from src.risk_management import RiskManager
from src.backtest import BacktestEngine


@pytest.fixture
def backtest_ready_df():
    """Create sample data with generated positions."""
    dates = pd.date_range("2023-01-01", periods=100, freq="B")
    close = pd.Series(np.linspace(100, 150, 100), index=dates)
    high = close + 1.0
    low = close - 1.0
    open_p = close

    df = pd.DataFrame({"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": 1000000}, index=dates)
    df["Daily_Return"] = df["Close"].pct_change().fillna(0.0)
    df["ATR_14"] = 2.0

    # Synthetic alternating position: in trade from bar 10 to 40, bar 60 to 80
    pos = np.zeros(100, dtype=int)
    pos[10:40] = 1
    pos[60:80] = 1
    df["Position"] = pos
    return df


def test_backtest_cash_and_equity_integrity(backtest_ready_df):
    engine = BacktestEngine(initial_capital=100000.0, commission_bps=5.0, slippage_bps=5.0)
    port_df, trades_df = engine.run(backtest_ready_df)

    assert len(port_df) == len(backtest_ready_df)
    assert not port_df["Portfolio_Equity"].isna().any()
    assert (port_df["Portfolio_Equity"] > 0).all()
    assert len(trades_df) == 2  # Exactly 2 complete trades

    # Final cash + position value must equal portfolio equity
    last_row = port_df.iloc[-1]
    assert abs((last_row["Cash"] + last_row["Position_Value"]) - last_row["Portfolio_Equity"]) < 1e-4


def test_stop_loss_trigger():
    dates = pd.date_range("2023-01-01", periods=20, freq="B")
    # Price plummets from 100 down to 80
    close = pd.Series([100.0] * 5 + [98.0, 95.0, 90.0, 85.0, 80.0] + [80.0] * 10, index=dates)
    df = pd.DataFrame({"Open": close, "High": close + 0.5, "Low": close - 0.5, "Close": close, "Volume": 1000000}, index=dates)
    df["Daily_Return"] = df["Close"].pct_change().fillna(0.0)
    df["ATR_14"] = 1.0

    # Stay positioned long throughout
    df["Position"] = 1

    # 4% stop loss
    risk_mgr = RiskManager(stop_loss_pct=0.04, trailing_stop=False)
    engine = BacktestEngine(initial_capital=100000.0, risk_manager=risk_mgr)
    port_df, trades_df = engine.run(df)

    assert len(trades_df) >= 1
    assert "Stop Loss Triggered" in trades_df.iloc[0]["Exit_Reason"]
