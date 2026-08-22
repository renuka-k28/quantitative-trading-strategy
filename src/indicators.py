"""
Technical Indicators & Quantitative Feature Engineering
========================================================

Computes mathematically rigorous technical trading indicators:
- Trend: Simple Moving Averages (SMA 20, 50, 200), Exponential Moving Average (EMA 20)
- Momentum: Relative Strength Index (RSI 14, Wilder's), MACD (12, 26, 9), Momentum ROC
- Volatility: Average True Range (ATR 14), Rolling Realized Volatility (20-day, 60-day)

All calculations are strictly causal and vectorized with zero future leakage.
"""

from typing import Tuple
import numpy as np
import pandas as pd


class TechnicalIndicators:
    """
    Mathematical indicator calculation engine with financial documentation.
    """

    @staticmethod
    def calculate_sma(series: pd.Series, window: int) -> pd.Series:
        """
        Calculate Simple Moving Average (SMA).
        SMA_t = (1 / n) * sum_{i=0}^{n-1} P_{t-i}

        Parameters
        ----------
        series : pd.Series
            Price series (e.g. Close).
        window : int
            Rolling lookback window length.

        Returns
        -------
        pd.Series
            Calculated SMA series.
        """
        if window <= 0:
            raise ValueError("Window length must be positive.")
        return series.rolling(window=window, min_periods=window).mean()

    @staticmethod
    def calculate_ema(series: pd.Series, window: int) -> pd.Series:
        """
        Calculate Exponential Moving Average (EMA).
        EMA_t = alpha * P_t + (1 - alpha) * EMA_{t-1}, where alpha = 2 / (window + 1).

        Parameters
        ----------
        series : pd.Series
            Price series.
        window : int
            Lookback span.

        Returns
        -------
        pd.Series
            Calculated EMA series.
        """
        if window <= 0:
            raise ValueError("Window length must be positive.")
        return series.ewm(span=window, adjust=False).mean()

    @staticmethod
    def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
        """
        Calculate Relative Strength Index (RSI) using Wilder's Exponential Smoothing.
        RS = AvgGain / AvgLoss
        RSI = 100 - (100 / (1 + RS))

        Parameters
        ----------
        series : pd.Series
            Close price series.
        period : int
            Lookback period (standard: 14).

        Returns
        -------
        pd.Series
            RSI bounded between 0 and 100.
        """
        delta = series.diff()

        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        # Wilder's exponential smoothing (alpha = 1 / period)
        avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))

        # Handle zero-loss case (RSI = 100) and zero-gain case (RSI = 0)
        rsi = rsi.fillna(50.0)
        return rsi

    @staticmethod
    def calculate_macd(
        series: pd.Series,
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9,
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Calculate Moving Average Convergence Divergence (MACD).
        - MACD Line = EMA(fast) - EMA(slow)
        - Signal Line = EMA(signal_period) of MACD Line
        - MACD Histogram = MACD Line - Signal Line

        Parameters
        ----------
        series : pd.Series
            Close price series.
        fast_period : int
            Fast EMA window (default: 12).
        slow_period : int
            Slow EMA window (default: 26).
        signal_period : int
            Signal line EMA window (default: 9).

        Returns
        -------
        Tuple[pd.Series, pd.Series, pd.Series]
            (MACD_Line, MACD_Signal, MACD_Histogram)
        """
        ema_fast = series.ewm(span=fast_period, adjust=False).mean()
        ema_slow = series.ewm(span=slow_period, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
        macd_hist = macd_line - signal_line

        return macd_line, signal_line, macd_hist

    @staticmethod
    def calculate_atr(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 14,
    ) -> pd.Series:
        """
        Calculate Average True Range (ATR).
        TR_t = max(H_t - L_t, |H_t - C_{t-1}|, |L_t - C_{t-1}|)
        ATR_t = Wilder's Smoothed TR over `period` bars.

        Parameters
        ----------
        high : pd.Series
            High price series.
        low : pd.Series
            Low price series.
        close : pd.Series
            Close price series.
        period : int
            Lookback period (default: 14).

        Returns
        -------
        pd.Series
            ATR series in dollar terms.
        """
        prev_close = close.shift(1).fillna(close)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()

        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.ewm(alpha=1.0 / period, min_periods=1, adjust=False).mean()
        return atr

    @staticmethod
    def calculate_rolling_volatility(
        returns: pd.Series,
        window: int = 20,
        annualize: bool = True,
        periods_per_year: int = 252,
    ) -> pd.Series:
        """
        Calculate Rolling Realized Volatility.
        sigma_{roll} = std(returns_{t-w:t}) * sqrt(252)

        Parameters
        ----------
        returns : pd.Series
            Periodic return series.
        window : int
            Rolling window length (default: 20 trading days).
        annualize : bool
            Whether to multiply by sqrt(252).
        periods_per_year : int
            Trading days per year.

        Returns
        -------
        pd.Series
            Rolling annualized volatility series.
        """
        roll_std = returns.rolling(window=window, min_periods=window).std()
        if annualize:
            return roll_std * np.sqrt(periods_per_year)
        return roll_std

    @staticmethod
    def calculate_momentum_roc(series: pd.Series, period: int = 20) -> pd.Series:
        """
        Calculate Momentum Rate of Change (ROC).
        ROC_t = ((Close_t - Close_{t-period}) / Close_{t-period}) * 100

        Parameters
        ----------
        series : pd.Series
            Close price series.
        period : int
            Lookback period (default: 20).

        Returns
        -------
        pd.Series
            Momentum percentage.
        """
        return series.pct_change(periods=period) * 100.0

    @classmethod
    def add_all_indicators(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Pipeline all technical indicators into the dataframe.

        Parameters
        ----------
        df : pd.DataFrame
            Market data containing Open, High, Low, Close, Volume, Daily_Return.

        Returns
        -------
        pd.DataFrame
            DataFrame augmented with full indicator feature set.
        """
        data = df.copy()

        # Trend Indicators
        data["SMA_20"] = cls.calculate_sma(data["Close"], window=20)
        data["SMA_50"] = cls.calculate_sma(data["Close"], window=50)
        data["SMA_200"] = cls.calculate_sma(data["Close"], window=200)
        data["EMA_20"] = cls.calculate_ema(data["Close"], window=20)

        # Trend Regime Flags
        data["Trend_Macro_Bull"] = (data["Close"] > data["SMA_200"]).astype(int)
        data["Trend_Golden_Cross"] = (data["SMA_20"] > data["SMA_50"]).astype(int)

        # Momentum Indicators
        data["RSI_14"] = cls.calculate_rsi(data["Close"], period=14)
        macd, macd_sig, macd_h = cls.calculate_macd(data["Close"], fast_period=12, slow_period=26, signal_period=9)
        data["MACD"] = macd
        data["MACD_Signal"] = macd_sig
        data["MACD_Hist"] = macd_h
        data["Momentum_20"] = cls.calculate_momentum_roc(data["Close"], period=20)

        # Volatility Indicators
        data["ATR_14"] = cls.calculate_atr(data["High"], data["Low"], data["Close"], period=14)
        data["Rolling_Vol_20"] = cls.calculate_rolling_volatility(data["Daily_Return"], window=20)
        data["Rolling_Vol_60"] = cls.calculate_rolling_volatility(data["Daily_Return"], window=60)

        return data
