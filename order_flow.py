"""Customer order flow: Poisson uninformed arrivals with intensity A*exp(-k*delta), plus informed traders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import OrderFlowConfig


@dataclass
class Fills:
    """Contracts customers traded with us this step (non-negative integers, shape (P, N))."""
    customer_sells: np.ndarray     # we buy these at our bid
    customer_buys: np.ndarray      # we sell these at our ask
    informed_sells: np.ndarray
    informed_buys: np.ndarray


def arrival_probability(distance_vol_points: np.ndarray, flow: OrderFlowConfig,
                        dt_days: float) -> np.ndarray:
    """P(at least one uninformed arrival in dt) = 1 - exp(-A e^{-k delta} dt)."""
    delta = np.maximum(distance_vol_points, -5.0)
    intensity = flow.base_rate_per_day * np.exp(-flow.decay_per_vol_point * delta)
    return 1.0 - np.exp(-intensity * dt_days)


def generate_fills(*, bid: np.ndarray, ask: np.ndarray, theo: np.ndarray,
                   vega_per_vol_point: np.ndarray, bid_active: np.ndarray,
                   ask_active: np.ndarray, theo_next: np.ndarray, flow: OrderFlowConfig,
                   dt_days: float, rng: np.random.Generator) -> Fills:
    """Draw this step's customer orders against our quotes."""
    shape = theo.shape
    u_buy, u_sell, u_inf = rng.random(shape), rng.random(shape), rng.random(shape)
    sizes = rng.integers(flow.min_size, flow.max_size + 1, size=(3,) + shape)

    vega_safe = np.maximum(vega_per_vol_point, 1e-4)       # deep wings have ~0 vega
    ask_distance = (ask - theo) / vega_safe
    bid_distance = (theo - bid) / vega_safe

    unin_buy = ask_active & (u_buy < arrival_probability(ask_distance, flow, dt_days))
    unin_sell = bid_active & (u_sell < arrival_probability(bid_distance, flow, dt_days))

    p_informed = 1.0 - np.exp(-flow.informed_rate_per_day * dt_days)
    informed_arrives = u_inf < p_informed
    inf_buy = informed_arrives & ask_active & (theo_next > ask)
    inf_sell = informed_arrives & bid_active & (theo_next < bid)

    customer_buys = unin_buy * sizes[0] + inf_buy * sizes[2]
    customer_sells = unin_sell * sizes[1] + inf_sell * sizes[2]
    return Fills(customer_sells=customer_sells.astype(int), customer_buys=customer_buys.astype(int),
                 informed_sells=(inf_sell * sizes[2]).astype(int),
                 informed_buys=(inf_buy * sizes[2]).astype(int))
