"""Ledger: cash, stock and option positions, mark-to-model valuation and portfolio Greeks."""

from __future__ import annotations

import numpy as np

from config import CONTRACT_MULTIPLIER, TRADING_DAYS_PER_YEAR

M = CONTRACT_MULTIPLIER


class Portfolio:
    def __init__(self, n_paths: int, n_options: int, initial_cash: float = 0.0):
        self.cash = np.full(n_paths, float(initial_cash))
        self.shares = np.zeros(n_paths)
        self.positions = np.zeros((n_paths, n_options), dtype=np.int64)

    def book_option_trades(self, quantity: np.ndarray, price: np.ndarray) -> None:
        """quantity > 0 means we bought. Both arrays shape (P, N)."""
        quantity = np.asarray(quantity, dtype=np.int64)
        self.cash -= M * np.sum(quantity * price, axis=1)
        self.positions += quantity

    def book_stock_trade(self, shares: np.ndarray, price: np.ndarray, cost: np.ndarray) -> None:
        """shares > 0 means we bought stock. `cost` (>= 0) is commission + slippage, in dollars."""
        if np.any(cost < 0):
            raise ValueError("transaction costs cannot be negative")
        self.cash -= shares * price + cost
        self.shares += shares

    def settle_expired(self, expired: np.ndarray, intrinsic: np.ndarray) -> np.ndarray:
        """Cash-settle options flagged in `expired` (shape (N,)) at intrinsic value (P, N)."""
        proceeds = M * np.sum(self.positions[:, expired] * intrinsic[:, expired], axis=1)
        self.cash += proceeds
        self.positions[:, expired] = 0
        return proceeds

    def option_value(self, theo: np.ndarray) -> np.ndarray:
        return M * np.sum(self.positions * theo, axis=1)

    def equity(self, spot: np.ndarray, theo: np.ndarray) -> np.ndarray:
        """Mark-to-model value: cash + stock + options at theoretical value."""
        return self.cash + self.shares * spot + self.option_value(theo)

    def risk(self, greeks: dict[str, np.ndarray], spot: np.ndarray) -> dict[str, np.ndarray]:
        """Portfolio Greeks in trader units (all shape (P,))."""
        pos = self.positions
        gamma_shares = M * np.sum(pos * greeks["gamma"], axis=1)
        return {
            "delta_shares": self.shares + M * np.sum(pos * greeks["delta"], axis=1),
            "gamma_shares": gamma_shares,
            "dollar_gamma_1pct": 0.5 * gamma_shares * (0.01 * spot) ** 2,
            "vega_per_vol_pt": M * np.sum(pos * greeks["vega"], axis=1) / 100.0,
            "theta_per_day": M * np.sum(pos * greeks["theta"], axis=1) / TRADING_DAYS_PER_YEAR,
            "rho_per_pct": M * np.sum(pos * greeks["rho"], axis=1) / 100.0,
        }

    def gross_contracts(self) -> np.ndarray:
        return np.sum(np.abs(self.positions), axis=1)
