"""
Unit Tests: Data Ingestion & Preprocessing
"""

import os
import numpy as np
import pandas as pd
import pytest

from src.data_loader import DataLoader


@pytest.fixture
def sample_raw_df():
    """Create a synthetic OHLCV dataframe for testing."""
    dates = pd.date_range(start="2023-01-01", periods=100, freq="B")
    np.random.seed(42)
    close = 100 + np.cumsum(np.random.randn(100))
    high = close + np.random.uniform(0.5, 2.0, size=100)
    low = close - np.random.uniform(0.5, 2.0, size=100)
    open_p = low + (high - low) * np.random.uniform(0.1, 0.9, size=100)
    volume = np.random.randint(1000000, 5000000, size=100)

    df = pd.DataFrame(
        {
            "Open": open_p,
            "High": high,
            "Low": low,
            "Close": close,
            "Adj_Close": close,
            "Volume": volume,
        },
        index=dates,
    )
    return df


def test_clean_and_process_structure(sample_raw_df, tmp_path):
    loader = DataLoader(raw_dir=str(tmp_path / "raw"), processed_dir=str(tmp_path / "processed"))
    processed_df = loader.clean_and_process(sample_raw_df, symbol="TEST", save_processed=True)

    assert "Daily_Return" in processed_df.columns
    assert "Log_Return" in processed_df.columns
    assert "Cumulative_Market_Return" in processed_df.columns
    assert len(processed_df) == 100
    assert not processed_df["Daily_Return"].isna().any()
    assert (processed_df["High"] >= processed_df["Low"]).all()


def test_missing_column_raises_error(tmp_path):
    loader = DataLoader(raw_dir=str(tmp_path / "raw"), processed_dir=str(tmp_path / "processed"))
    invalid_df = pd.DataFrame({"Close": [100, 101, 102]})

    with pytest.raises(ValueError, match="Missing required columns"):
        loader.clean_and_process(invalid_df, symbol="TEST")


def test_negative_price_handling(sample_raw_df, tmp_path):
    loader = DataLoader(raw_dir=str(tmp_path / "raw"), processed_dir=str(tmp_path / "processed"))
    sample_raw_df.iloc[10, sample_raw_df.columns.get_loc("Close")] = -50.0

    processed_df = loader.clean_and_process(sample_raw_df, symbol="TEST", save_processed=False)
    assert (processed_df["Close"] > 0).all()
