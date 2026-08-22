"""
Unit Tests: Technical Indicators & Quantitative Features
"""

import numpy as np
import pandas as pd
import pytest

from src.indicators import TechnicalIndicators


@pytest.fixture
def sample_price_series():
    """Create sample closing prices."""
    np.random.seed(42)
    return pd.Series(100 + np.cumsum(np.random.randn(250) + 0.1), index=pd.date_range("2023-01-01", periods=250))


def test_sma_calculation(sample_price_series):
    sma20 = TechnicalIndicators.calculate_sma(sample_price_series, window=20)
    assert len(sma20) == len(sample_price_series)
    assert sma20.iloc[:19].isna().all()
    assert not np.isnan(sma20.iloc[19])
    assert abs(sma20.iloc[19] - sample_price_series.iloc[:20].mean()) < 1e-6


def test_ema_calculation(sample_price_series):
    ema20 = TechnicalIndicators.calculate_ema(sample_price_series, window=20)
    assert len(ema20) == len(sample_price_series)
    assert not ema20.isna().any()
    assert ema20.iloc[0] == sample_price_series.iloc[0]


def test_rsi_bounds(sample_price_series):
    rsi = TechnicalIndicators.calculate_rsi(sample_price_series, period=14)
    assert len(rsi) == len(sample_price_series)
    valid_rsi = rsi.dropna()
    assert (valid_rsi >= 0.0).all()
    assert (valid_rsi <= 100.0).all()


def test_macd_calculation(sample_price_series):
    macd, signal, hist = TechnicalIndicators.calculate_macd(sample_price_series, 12, 26, 9)
    assert len(macd) == len(sample_price_series)
    assert len(signal) == len(sample_price_series)
    assert len(hist) == len(sample_price_series)
    # Check that Histogram = MACD - Signal
    np.testing.assert_allclose(hist.values, (macd - signal).values, rtol=1e-5)


def test_atr_calculation():
    dates = pd.date_range("2023-01-01", periods=50)
    high = pd.Series(np.linspace(105, 155, 50), index=dates)
    low = pd.Series(np.linspace(95, 145, 50), index=dates)
    close = pd.Series(np.linspace(100, 150, 50), index=dates)

    atr = TechnicalIndicators.calculate_atr(high, low, close, period=14)
    assert len(atr) == 50
    assert not atr.isna().any()
    assert (atr > 0).all()
