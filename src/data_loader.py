"""
Data Ingestion and Preprocessing Module
=======================================

Handles programmatic acquisition of historical OHLCV market data via Yahoo Finance,
validates integrity, cleans missing/abnormal bars, strips timezones, and formats
processed data ready for quantitative analysis.
"""

import os
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import yfinance as yf


class DataLoader:
    """
    Automates market data download, validation, cleaning, and persistence.
    """

    def __init__(self, raw_dir: str = "data/raw", processed_dir: str = "data/processed"):
        """
        Initialize the DataLoader with target directories.

        Parameters
        ----------
        raw_dir : str
            Directory to store raw CSV downloads.
        processed_dir : str
            Directory to store cleaned and processed CSV files.
        """
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)

    def fetch_data(
        self,
        symbol: str = "SPY",
        start_date: str = "2015-01-01",
        end_date: str = "2024-12-31",
        save_raw: bool = True,
    ) -> pd.DataFrame:
        """
        Fetch historical daily OHLCV market data programmatically.

        Parameters
        ----------
        symbol : str
            Ticker symbol (e.g., 'SPY', 'AAPL').
        start_date : str
            Start date in 'YYYY-MM-DD' format.
        end_date : str
            End date in 'YYYY-MM-DD' format.
        save_raw : bool
            Whether to save raw downloaded data to disk.

        Returns
        -------
        pd.DataFrame
            Raw market data with standardized column names and DatetimeIndex.
        """
        print(f"[DataLoader] Fetching historical data for {symbol} ({start_date} to {end_date})...")

        try:
            df = yf.download(
                symbol,
                start=start_date,
                end=end_date,
                auto_adjust=False,
                progress=False,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to download data for {symbol} from yfinance: {e}")

        if df is None or df.empty:
            raise ValueError(f"No data returned for symbol '{symbol}' between {start_date} and {end_date}.")

        # Handle yfinance multi-index column headers (e.g. ('Close', 'SPY') -> 'Close')
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Standardize column naming
        df = df.rename(
            columns={
                "Open": "Open",
                "High": "High",
                "Low": "Low",
                "Close": "Close",
                "Adj Close": "Adj_Close",
                "Volume": "Volume",
            }
        )

        # Fallback if Adj Close not present
        if "Adj_Close" not in df.columns and "Close" in df.columns:
            df["Adj_Close"] = df["Close"]

        # Ensure index is DatetimeIndex, timezone-naive, and sorted chronologically
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        df = df.sort_index()

        # Remove duplicate dates if any
        df = df[~df.index.duplicated(keep="first")]

        if save_raw:
            raw_path = os.path.join(self.raw_dir, f"{symbol.lower()}_raw.csv")
            df.to_csv(raw_path)
            print(f"[DataLoader] Raw data saved to {raw_path} ({len(df)} rows).")

        return df

    def clean_and_process(
        self,
        df: pd.DataFrame,
        symbol: str = "SPY",
        save_processed: bool = True,
    ) -> pd.DataFrame:
        """
        Clean, validate, and augment raw data with basic financial metrics.

        Parameters
        ----------
        df : pd.DataFrame
            Raw OHLCV data.
        symbol : str
            Ticker identifier.
        save_processed : bool
            Whether to save processed data to disk.

        Returns
        -------
        pd.DataFrame
            Cleaned and processed dataframe.
        """
        data = df.copy()

        # Required columns validation
        required_cols = ["Open", "High", "Low", "Close", "Volume"]
        missing_cols = [col for col in required_cols if col not in data.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        # Cast all numeric columns to float
        for col in required_cols + (["Adj_Close"] if "Adj_Close" in data.columns else []):
            data[col] = pd.to_numeric(data[col], errors="coerce")

        # Check for zero or negative prices
        price_cols = ["Open", "High", "Low", "Close"]
        for p_col in price_cols:
            invalid_prices = (data[p_col] <= 0).sum()
            if invalid_prices > 0:
                print(f"[DataLoader] Warning: Found {invalid_prices} non-positive prices in {p_col}. Replacing with NaN.")
                data.loc[data[p_col] <= 0, p_col] = np.nan

        # Forward fill and backward fill any isolated missing price entries
        data[price_cols] = data[price_cols].ffill().bfill()

        # Fill volume NaNs with 0
        data["Volume"] = data["Volume"].fillna(0)

        # High/Low sanity consistency (High >= Low, High >= Close, High >= Open, Low <= Close, Low <= Open)
        data["High"] = data[["High", "Open", "Close"]].max(axis=1)
        data["Low"] = data[["Low", "Open", "Close"]].min(axis=1)

        # Calculate primary returns
        data["Daily_Return"] = data["Close"].pct_change().fillna(0.0)
        data["Log_Return"] = np.log(data["Close"] / data["Close"].shift(1)).fillna(0.0)
        data["Cumulative_Market_Return"] = (1 + data["Daily_Return"]).cumprod()

        if save_processed:
            processed_path = os.path.join(self.processed_dir, f"{symbol.lower()}_processed.csv")
            data.to_csv(processed_path)
            print(f"[DataLoader] Processed data saved to {processed_path} ({len(data)} rows).")

        return data

    def load_or_fetch(
        self,
        symbol: str = "SPY",
        start_date: str = "2015-01-01",
        end_date: str = "2024-12-31",
        force_reload: bool = False,
    ) -> pd.DataFrame:
        """
        Load processed data from cache if available; otherwise fetch from source.

        Parameters
        ----------
        symbol : str
            Ticker symbol.
        start_date : str
            Start date.
        end_date : str
            End date.
        force_reload : bool
            If True, ignore cache and fetch fresh data.

        Returns
        -------
        pd.DataFrame
            Cleaned market data.
        """
        processed_path = os.path.join(self.processed_dir, f"{symbol.lower()}_processed.csv")

        if os.path.exists(processed_path) and not force_reload:
            print(f"[DataLoader] Loading cached processed data from {processed_path}...")
            df = pd.read_csv(processed_path, index_col=0, parse_dates=True)
            return df

        raw_df = self.fetch_data(symbol=symbol, start_date=start_date, end_date=end_date)
        processed_df = self.clean_and_process(raw_df, symbol=symbol)
        return processed_df
