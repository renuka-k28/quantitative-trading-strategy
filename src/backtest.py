"""
Institutional Backtesting Engine
================================

Event-driven / bar-by-bar backtesting engine supporting:
- Initial cash allocation ($100,000 default).
- Realistic transaction fees and slippage modeling.
- Dynamic stop-loss and trailing-stop integration.
- Granular daily portfolio accounting (Cash, Shares, Equity, Drawdowns).
- Detailed trade log generation with holding periods, PnL, and exit rationale.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.risk_management import RiskManager


class BacktestEngine:
    """
    Backtesting engine simulating realistic order execution and risk controls.
    """

    def __init__(
        self,
        initial_capital: float = 100000.0,
        commission_bps: float = 5.0,  # 5 basis points = 0.05%
        slippage_bps: float = 5.0,    # 5 basis points = 0.05%
        risk_manager: Optional[RiskManager] = None,
    ):
        """
        Initialize the BacktestEngine.

        Parameters
        ----------
        initial_capital : float
            Initial starting capital in USD (default: $100,000).
        commission_bps : float
            Broker commission in basis points per trade execution (1 bps = 0.01%).
        slippage_bps : float
            Estimated market slippage in basis points per execution.
        risk_manager : Optional[RiskManager]
            RiskManager instance for position sizing and stop loss evaluation.
        """
        self.initial_capital = initial_capital
        self.transaction_cost_pct = (commission_bps + slippage_bps) / 10000.0
        self.risk_manager = risk_manager or RiskManager()

    def run(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run simulation across the input dataframe.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with OHLCV data, indicators, and 'Position' or 'Raw_Signal'.

        Returns
        -------
        Tuple[pd.DataFrame, pd.DataFrame]
            (portfolio_history_df, trades_log_df)
        """
        data = df.copy()

        # Initialize portfolio state variables
        cash = self.initial_capital
        shares = 0
        in_position = False
        entry_price = 0.0
        entry_date = None
        highest_price_since_entry = 0.0

        # Storage for daily tracking
        portfolio_records = []
        trades = []
        trade_id = 0
        cumulative_pnl = 0.0

        # Benchmark setup
        first_close = data["Close"].iloc[0]

        for i in range(len(data)):
            current_date = data.index[i]
            current_close = float(data["Close"].iloc[i])
            current_open = float(data["Open"].iloc[i]) if "Open" in data.columns else current_close
            current_atr = float(data["ATR_14"].iloc[i]) if "ATR_14" in data.columns else None

            # Desired position for today from strategy (already shifted for zero look-ahead)
            target_pos = int(data["Position"].iloc[i]) if "Position" in data.columns else int(data["Raw_Signal"].iloc[max(0, i - 1)])

            exit_triggered = False
            exit_reason = ""

            # 1. Evaluate intra-trade risk if in position
            if in_position:
                highest_price_since_entry = max(highest_price_since_entry, current_close)
                should_exit, reason = self.risk_manager.evaluate_exit_risk(
                    entry_price=entry_price,
                    current_price=current_close,
                    highest_price_since_entry=highest_price_since_entry,
                    current_atr=current_atr,
                )
                if should_exit:
                    exit_triggered = True
                    exit_reason = reason

            # 2. Check for Strategy Signal Exit
            if in_position and (target_pos == 0) and not exit_triggered:
                exit_triggered = True
                exit_reason = "Strategy Signal Exit (Trend/Momentum Reversal)"

            # 3. Process Exit Execution
            if in_position and exit_triggered:
                effective_exit_price = current_close * (1.0 - self.transaction_cost_pct)
                gross_proceeds = shares * current_close
                net_proceeds = shares * effective_exit_price
                cost_of_exit = gross_proceeds - net_proceeds

                trade_cost_basis = shares * entry_price
                trade_pnl = net_proceeds - trade_cost_basis
                trade_return_pct = (effective_exit_price - entry_price) / entry_price
                cumulative_pnl += trade_pnl
                holding_days = (current_date - entry_date).days if entry_date else 0

                cash += net_proceeds

                trades.append({
                    "Trade_ID": trade_id,
                    "Entry_Date": entry_date,
                    "Exit_Date": current_date,
                    "Holding_Days": holding_days,
                    "Entry_Price": round(entry_price, 2),
                    "Exit_Price": round(effective_exit_price, 2),
                    "Shares": shares,
                    "Cost_Basis": round(trade_cost_basis, 2),
                    "Net_Proceeds": round(net_proceeds, 2),
                    "Trade_PnL": round(trade_pnl, 2),
                    "Trade_Return_Pct": round(trade_return_pct * 100, 2),
                    "Cumulative_PnL": round(cumulative_pnl, 2),
                    "Portfolio_Value": round(cash, 2),
                    "Exit_Reason": exit_reason,
                })

                in_position = False
                shares = 0
                entry_price = 0.0
                entry_date = None
                highest_price_since_entry = 0.0

            # 4. Process Entry Execution
            if (not in_position) and (target_pos == 1) and (not exit_triggered):
                # Calculate position sizing
                current_portfolio_val = cash
                new_shares, capital_to_allocate = self.risk_manager.calculate_position_size(
                    portfolio_value=current_portfolio_val,
                    current_price=current_close,
                    atr=current_atr,
                    method="fixed_fraction",
                    cost_buffer_pct=self.transaction_cost_pct * 1.5,
                )

                if new_shares > 0:
                    effective_entry_price = current_close * (1.0 + self.transaction_cost_pct)
                    total_entry_cost = new_shares * effective_entry_price

                    if total_entry_cost > cash:
                        new_shares = int(cash // effective_entry_price)
                        total_entry_cost = new_shares * effective_entry_price

                    if new_shares > 0 and total_entry_cost <= cash:
                        cash -= total_entry_cost
                        shares = new_shares
                        entry_price = effective_entry_price
                        entry_date = current_date
                        highest_price_since_entry = current_close
                        in_position = True
                        trade_id += 1

            # 5. End of Day Accounting
            pos_value = shares * current_close
            portfolio_equity = cash + pos_value
            benchmark_equity = self.initial_capital * (current_close / first_close)

            portfolio_records.append({
                "Date": current_date,
                "Close": current_close,
                "Cash": cash,
                "Shares": shares,
                "Position_Value": pos_value,
                "Portfolio_Equity": portfolio_equity,
                "Benchmark_Equity": benchmark_equity,
                "In_Position": 1 if in_position else 0,
            })

        # Assemble DataFrames
        portfolio_df = pd.DataFrame(portfolio_records).set_index("Date")
        portfolio_df["Strategy_Daily_Return"] = portfolio_df["Portfolio_Equity"].pct_change().fillna(0.0)
        portfolio_df["Benchmark_Daily_Return"] = portfolio_df["Benchmark_Equity"].pct_change().fillna(0.0)

        # High-Water Marks & Drawdowns
        portfolio_df["Strategy_High_Watermark"] = portfolio_df["Portfolio_Equity"].cummax()
        portfolio_df["Strategy_Drawdown"] = (portfolio_df["Portfolio_Equity"] - portfolio_df["Strategy_High_Watermark"]) / portfolio_df["Strategy_High_Watermark"]

        portfolio_df["Benchmark_High_Watermark"] = portfolio_df["Benchmark_Equity"].cummax()
        portfolio_df["Benchmark_Drawdown"] = (portfolio_df["Benchmark_Equity"] - portfolio_df["Benchmark_High_Watermark"]) / portfolio_df["Benchmark_High_Watermark"]

        trades_df = pd.DataFrame(trades)
        if trades_df.empty:
            trades_df = pd.DataFrame(columns=[
                "Trade_ID", "Entry_Date", "Exit_Date", "Holding_Days", "Entry_Price", "Exit_Price",
                "Shares", "Cost_Basis", "Net_Proceeds", "Trade_PnL", "Trade_Return_Pct",
                "Cumulative_PnL", "Portfolio_Value", "Exit_Reason"
            ])

        return portfolio_df, trades_df
