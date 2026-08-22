"""
Unit Tests: Rule-Based Strategy & Signal Generation
"""

import numpy as np
import pandas as pd
import pytest

from src.indicators import TechnicalIndicators
from src.strategy import RuleBasedStrategy


@pytest.fixture
def synthetic_indicator_df():
    """Create a dataframe with clean indicators for deterministic signal testing."""
    dates = pd.date_range("2023-01-01", periods=300, freq="B")
    np.random.seed(42)

    # Bullish trend sequence
    close = pd.Series(np.linspace(100, 200, 300), index=dates)
    high = close + 1.0
    low = close - 1.0
    open_p = close

    df = pd.DataFrame({"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": 1000000}, index=dates)
    df["Daily_Return"] = df["Close"].pct_change().fillna(0.0)
    df = TechnicalIndicators.add_all_indicators(df)
    return df


def test_strategy_signal_generation(synthetic_indicator_df):
    strategy = RuleBasedStrategy(fast_ma=20, slow_ma=50, trend_filter_ma=200)
    strat_df = strategy.generate_signals(synthetic_indicator_df)

    assert "Raw_Signal" in strat_df.columns
    assert "Position" in strat_df.columns
    assert "Entry_Signal" in strat_df.columns
    assert "Exit_Signal" in strat_df.columns

    # Verify lookahead protection: Position at t must equal Raw_Signal at t-1
    np.testing.assert_array_equal(
        strat_df["Position"].iloc[1:].values,
        strat_df["Raw_Signal"].iloc[:-1].values,
    )


def test_position_values_binary(synthetic_indicator_df):
    strategy = RuleBasedStrategy()
    strat_df = strategy.generate_signals(synthetic_indicator_df)
    unique_positions = set(strat_df["Position"].unique())
    assert unique_positions.issubset({0, 1})
