"""Quoting strategies: fixed, inventory-skewed (vega/delta, Avellaneda-Stoikov style), vol-adjusted,
combined.
"""

from __future__ import annotations

import numpy as np

from config import Config


class QuoteEngine:
    def __init__(self, cfg: Config, n_paths: int):
        self.cfg = cfg
        q = cfg.quoting
        if q.strategy not in ("fixed", "inventory", "volatility", "combined"):
            raise ValueError(f"unknown strategy {q.strategy!r}")
        self.ewma_var = np.full(n_paths, cfg.options.implied_vol ** 2)

    def update_realized_vol(self, log_return: np.ndarray) -> None:
        """EWMA: var <- lambda * var + (1 - lambda) * r^2 / dt   (annualised)."""
        lam = self.cfg.quoting.vol_ewma_lambda
        self.ewma_var = lam * self.ewma_var + (1 - lam) * log_return**2 / self.cfg.dt_years

    def spread_multiplier(self, implied_vol: np.ndarray) -> np.ndarray:
        """Realized/implied vol ratio, clipped. Used by the volatility strategies. Shape (P,)."""
        q = self.cfg.quoting
        if q.strategy not in ("volatility", "combined"):
            return np.ones_like(implied_vol)
        return np.clip(np.sqrt(self.ewma_var) / implied_vol, q.vol_spread_floor, q.vol_spread_cap)

    def make_quotes(self, *, theo: np.ndarray, delta: np.ndarray, vega_pt: np.ndarray,
                    positions: np.ndarray, portfolio_vega: np.ndarray, portfolio_delta: np.ndarray,
                    implied_vol: np.ndarray, active: np.ndarray):
        """Return bid, ask, bid_active, ask_active (all shape (P, N))."""
        q, lim = self.cfg.quoting, self.cfg.limits
        tick = q.tick_size

        half = q.half_spread_vol_points * vega_pt * self.spread_multiplier(implied_vol)[:, None]
        half = np.maximum(half, tick)                       # never quote tighter than a tick

        skew = np.zeros_like(theo)
        if q.strategy in ("inventory", "combined"):
            v_norm = np.clip(portfolio_vega / lim.max_abs_vega_per_vol_point, -2, 2)[:, None]
            d_norm = np.clip(portfolio_delta / lim.max_abs_delta_shares, -2, 2)[:, None]
            vega_max = np.maximum(np.max(np.where(active, vega_pt, 0.0), axis=1, keepdims=True), 1e-12)
            skew = -half * (q.inventory_skew * v_norm * vega_pt / vega_max
                            + q.delta_skew * d_norm * delta)

        bid = np.floor((theo + skew - half) / tick + 1e-9) * tick
        ask = np.ceil((theo + skew + half) / tick - 1e-9) * tick
        ask = np.maximum(ask, bid + tick)                   # bid < ask always

        bid_active = (active & (bid > 0) & (positions < lim.max_contracts_per_option)
                      & (portfolio_vega < lim.max_abs_vega_per_vol_point)[:, None])
        ask_active = (active & (positions > -lim.max_contracts_per_option)
                      & (portfolio_vega > -lim.max_abs_vega_per_vol_point)[:, None])
        return bid, ask, bid_active, ask_active
