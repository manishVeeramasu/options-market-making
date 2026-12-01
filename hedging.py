"""Delta-hedging policies (none / periodic / threshold) and execution costs."""

from __future__ import annotations

import numpy as np

from config import HedgeConfig


def hedge_due(step: int, delta_shares: np.ndarray, cfg: HedgeConfig) -> np.ndarray:
    """Boolean per path: do we hedge at this step?"""
    if cfg.mode == "none":
        return np.zeros_like(delta_shares, dtype=bool)
    if cfg.mode == "periodic":
        if cfg.interval_steps < 1:
            raise ValueError("interval_steps must be >= 1")
        return np.full(delta_shares.shape, step % cfg.interval_steps == 0)
    if cfg.mode == "threshold":
        return np.abs(delta_shares) > cfg.band_shares
    raise ValueError(f"unknown hedge mode {cfg.mode!r}")


def hedge_order(delta_shares: np.ndarray, due: np.ndarray) -> np.ndarray:
    """Shares to trade: the opposite of current delta, rounded to whole shares."""
    return np.where(due, -np.round(delta_shares), 0.0)


def execution_cost(shares: np.ndarray, spot: np.ndarray, cfg: HedgeConfig) -> np.ndarray:
    """Commission + slippage in dollars, always >= 0 and proportional to |shares|."""
    abs_shares = np.abs(shares)
    return abs_shares * cfg.commission_per_share + abs_shares * spot * cfg.slippage_bps / 1e4
