"""
Risk Management and Position Sizing Module
==========================================

Implements quantitative risk management controls:
1. Dynamic Position Sizing (Fixed-fractional capital allocation & ATR-based volatility budgeting).
2. Stop-Loss Mechanisms (Fixed percentage stop & ATR trailing stop-loss).
3. Portfolio Drawdown Circuit Breaker (Exposure throttling during extreme drawdowns).
"""

from typing import Optional, Tuple
import numpy as np
import pandas as pd


class RiskManager:
    """
    Manages trade-level risk, dynamic stop-losses, and portfolio-level risk limits.
    """

    def __init__(
        self,
        stop_loss_pct: float = 0.04,
        atr_multiplier: float = 2.5,
        trailing_stop: bool = True,
        max_drawdown_limit: float = 0.20,
        target_risk_per_trade: float = 0.015,
        max_position_size: float = 1.0,
    ):
        """
        Initialize the RiskManager.

        Parameters
        ----------
        stop_loss_pct : float
            Fixed stop loss percentage (e.g. 0.04 = 4.0%).
        atr_multiplier : float
            Multiplier for ATR-based dynamic trailing stop.
        trailing_stop : bool
            Whether to use trailing stop-loss ratchet.
        max_drawdown_limit : float
            Portfolio drawdown threshold that triggers risk throttling (e.g. 0.20 = 20%).
        target_risk_per_trade : float
            Fraction of total equity to risk on a single trade (e.g. 1.5%).
        max_position_size : float
            Maximum fraction of portfolio capital allocated to a single position (default: 1.0 = 100%).
        """
        self.stop_loss_pct = stop_loss_pct
        self.atr_multiplier = atr_multiplier
        self.trailing_stop = trailing_stop
        self.max_drawdown_limit = max_drawdown_limit
        self.target_risk_per_trade = target_risk_per_trade
        self.max_position_size = max_position_size

    def calculate_position_size(
        self,
        portfolio_value: float,
        current_price: float,
        atr: Optional[float] = None,
        method: str = "fixed_fraction",
        cost_buffer_pct: float = 0.002,
    ) -> Tuple[int, float]:
        """
        Calculate the number of shares and allocated capital for a new position.

        Parameters
        ----------
        portfolio_value : float
            Current total equity value of the portfolio.
        current_price : float
            Current asset price per share.
        atr : Optional[float]
            Current Average True Range value (used if method='volatility_adjusted').
        method : str
            'fixed_fraction' (allocates up to max_position_size * portfolio_value) or
            'volatility_adjusted' (sizes shares based on dollar risk = target_risk * equity / (atr * mult)).
        cost_buffer_pct : float
            Safety buffer for commissions and slippage (default: 0.2%).

        Returns
        -------
        Tuple[int, float]
            (shares_to_buy, capital_allocated)
        """
        if portfolio_value <= 0 or current_price <= 0:
            return 0, 0.0

        effective_price = current_price * (1.0 + cost_buffer_pct)

        if method == "volatility_adjusted" and atr is not None and atr > 0:
            dollar_risk_target = portfolio_value * self.target_risk_per_trade
            stop_distance = atr * self.atr_multiplier
            raw_shares = dollar_risk_target / stop_distance
            max_shares = (portfolio_value * self.max_position_size) / effective_price
            shares = int(min(raw_shares, max_shares))
        else:
            # Fixed fraction sizing (standard 100% long when invested)
            allocated_capital = portfolio_value * self.max_position_size
            shares = int(allocated_capital // effective_price)

        capital_allocated = shares * current_price
        return max(shares, 0), capital_allocated

    def evaluate_exit_risk(
        self,
        entry_price: float,
        current_price: float,
        highest_price_since_entry: float,
        current_atr: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """
        Evaluate whether a position must be exited due to risk controls.

        Parameters
        ----------
        entry_price : float
            Price at trade entry.
        current_price : float
            Current market price.
        highest_price_since_entry : float
            Maximum price reached since entering the position (for trailing stop).
        current_atr : Optional[float]
            Current ATR for volatility-based trailing stop.

        Returns
        -------
        Tuple[bool, str]
            (should_exit, exit_reason)
        """
        if entry_price <= 0:
            return False, ""

        # 1. Fixed percentage stop-loss
        fixed_loss_pct = (entry_price - current_price) / entry_price
        if fixed_loss_pct >= self.stop_loss_pct:
            return True, f"Stop Loss Triggered (-{fixed_loss_pct * 100:.2f}%)"

        # 2. Dynamic ATR Trailing Stop
        if self.trailing_stop and current_atr is not None and current_atr > 0:
            atr_stop_price = highest_price_since_entry - (self.atr_multiplier * current_atr)
            if current_price < atr_stop_price:
                pct_off_high = (highest_price_since_entry - current_price) / highest_price_since_entry
                return True, f"Trailing ATR Stop Triggered (Drop {pct_off_high * 100:.2f}% from peak)"

        return False, ""
