"""
Rule-Based Quantitative Trading Strategy
=========================================

Implements a Dual-Confirmation Regime-Filtered Momentum Strategy.
Combines macroeconomic trend filters (SMA 200), intermediate moving average
alignment (SMA 20 > SMA 50), RSI momentum health filter, and MACD momentum
acceleration triggers with zero look-ahead bias.
"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd


class RuleBasedStrategy:
    """
    Regime-Filtered Momentum & Trend-Following Quantitative Strategy.
    """

    def __init__(
        self,
        fast_ma: int = 20,
        slow_ma: int = 50,
        trend_filter_ma: int = 200,
        rsi_lower_bound: float = 45.0,
        rsi_upper_bound: float = 75.0,
        use_macd: bool = True,
        use_macro_filter: bool = True,
    ):
        """
        Initialize strategy parameters.

        Parameters
        ----------
        fast_ma : int
            Short-term moving average period (default: 20).
        slow_ma : int
            Intermediate moving average period (default: 50).
        trend_filter_ma : int
            Macro regime trend filter moving average (default: 200).
        rsi_lower_bound : float
            Minimum RSI threshold required for bullish momentum (default: 45.0).
        rsi_upper_bound : float
            Maximum RSI threshold above which asset is overbought (default: 75.0).
        use_macd : bool
            Whether to enforce MACD > Signal Line confirmation (default: True).
        use_macro_filter : bool
            Whether to enforce Close > SMA 200 regime filter (default: True).
        """
        self.fast_ma = fast_ma
        self.slow_ma = slow_ma
        self.trend_filter_ma = trend_filter_ma
        self.rsi_lower_bound = rsi_lower_bound
        self.rsi_upper_bound = rsi_upper_bound
        self.use_macd = use_macd
        self.use_macro_filter = use_macro_filter

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate entry, exit, and continuous position signals across the dataset.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame containing Close, SMA_20, SMA_50, SMA_200, RSI_14, MACD, MACD_Signal, MACD_Hist.

        Returns
        -------
        pd.DataFrame
            Augmented dataframe containing:
            - Raw_Signal: Instantaneous signal generated at bar t close (1 for Buy/Hold, 0 for Flat).
            - Position: Actual trading position in effect (1 = Invested, 0 = In Cash).
            - Entry_Signal: 1 on the exact bar an entry trigger is generated.
            - Exit_Signal: 1 on the exact bar an exit trigger is generated.
        """
        data = df.copy()

        # Dynamic column names if custom windows are supplied
        fast_col = f"SMA_{self.fast_ma}" if f"SMA_{self.fast_ma}" in data.columns else "SMA_20"
        slow_col = f"SMA_{self.slow_ma}" if f"SMA_{self.slow_ma}" in data.columns else "SMA_50"
        trend_col = f"SMA_{self.trend_filter_ma}" if f"SMA_{self.trend_filter_ma}" in data.columns else "SMA_200"

        # Check required columns
        for col in [fast_col, slow_col, "RSI_14", "MACD", "MACD_Signal", "MACD_Hist"]:
            if col not in data.columns:
                raise ValueError(f"Required indicator column '{col}' missing from dataframe.")

        # 1. Macro Trend Filter (Price above 200 SMA)
        if self.use_macro_filter and trend_col in data.columns:
            macro_bull = data["Close"] > data[trend_col]
        else:
            macro_bull = pd.Series(True, index=data.index)

        # 2. Intermediate Golden Cross / Trend Alignment (SMA 20 > SMA 50)
        ma_bull = data[fast_col] > data[slow_col]

        # 3. Momentum Confirmation (RSI in healthy bullish acceleration zone)
        rsi_bull = (data["RSI_14"] >= self.rsi_lower_bound) & (data["RSI_14"] <= self.rsi_upper_bound)

        # 4. MACD Momentum Acceleration (MACD Line > Signal Line and Hist > 0)
        if self.use_macd:
            macd_bull = (data["MACD"] > data["MACD_Signal"]) & (data["MACD_Hist"] > 0)
        else:
            macd_bull = pd.Series(True, index=data.index)

        # Entry condition: Confluence of all bullish conditions
        entry_condition = macro_bull & ma_bull & rsi_bull & macd_bull

        # Exit condition: Trend breakdown or Momentum collapse
        exit_condition = (
            (~ma_bull)  # SMA 20 crosses below SMA 50
            | (data["Close"] < data[trend_col] if trend_col in data.columns else False)  # Falls below 200 SMA
            | ((data["MACD"] < data["MACD_Signal"]) & (data["RSI_14"] < self.rsi_lower_bound))  # Momentum collapse
        )

        # Build stateful position signal (prevents whipsaw oscillations)
        raw_position = np.zeros(len(data), dtype=int)
        current_state = 0

        for i in range(len(data)):
            if current_state == 0:
                if entry_condition.iloc[i]:
                    current_state = 1
            elif current_state == 1:
                if exit_condition.iloc[i]:
                    current_state = 0
            raw_position[i] = current_state

        data["Raw_Signal"] = raw_position

        # Lookahead Protection:
        # A signal generated at the CLOSE of day t can only be acted upon starting at day t+1.
        # Position is the shifted Raw_Signal to ensure 100% realistic zero look-ahead execution.
        data["Position"] = data["Raw_Signal"].shift(1).fillna(0).astype(int)

        # Discrete entry and exit execution triggers
        data["Entry_Signal"] = ((data["Position"] == 1) & (data["Position"].shift(1) == 0)).astype(int)
        data["Exit_Signal"] = ((data["Position"] == 0) & (data["Position"].shift(1) == 1)).astype(int)

        return data
