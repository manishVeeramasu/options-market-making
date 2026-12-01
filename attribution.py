"""Second-order Greek P&L attribution with an explicit residual."""

from __future__ import annotations

import numpy as np

from config import CONTRACT_MULTIPLIER

M = CONTRACT_MULTIPLIER
COMPONENTS = ("spread_capture", "hedge_costs", "carry", "option_delta", "stock_delta",
              "gamma", "theta", "vega", "residual")


def attribute_options(*, positions: np.ndarray, greeks: dict[str, np.ndarray], d_spot: np.ndarray,
                      d_vol: np.ndarray, dt_years: float, theo_start: np.ndarray,
                      theo_end: np.ndarray) -> dict[str, np.ndarray]:
    """Decompose the option book's revaluation over one step. All outputs shape (P,)."""
    pos = positions * M
    ds = d_spot[:, None]
    dv = d_vol[:, None]
    parts = {
        "option_delta": np.sum(pos * greeks["delta"] * ds, axis=1),
        "gamma": np.sum(pos * 0.5 * greeks["gamma"] * ds**2, axis=1),
        "theta": np.sum(pos * greeks["theta"] * dt_years, axis=1),
        "vega": np.sum(pos * greeks["vega"] * dv, axis=1),
    }
    actual = np.sum(pos * (theo_end - theo_start), axis=1)
    parts["residual"] = actual - sum(parts.values())
    parts["actual"] = actual
    return parts
