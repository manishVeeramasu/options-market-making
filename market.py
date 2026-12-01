"""Underlying price and implied-vol paths under the physical measure (GBM, regime switching, Heston,
shocks).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import TRADING_DAYS_PER_YEAR, Config


@dataclass
class MarketPaths:
    spot: np.ndarray
    realized_vol: np.ndarray
    implied_vol: np.ndarray
    dt_years: float

    @property
    def n_paths(self) -> int:
        return self.spot.shape[0]

    @property
    def n_steps(self) -> int:
        return self.spot.shape[1] - 1


def _shock_profile(cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-step arrays describing a one-off shock that decays with a 10-day half-life."""
    n, spd = cfg.n_steps, cfg.sim.steps_per_day
    log_jump = np.zeros(n)
    rv_mult = np.ones(n)
    iv_add = np.zeros(n + 1)
    m = cfg.market
    if m.shock_day is None:
        return log_jump, rv_mult, iv_add
    k = int(round(m.shock_day * spd))
    if not 0 <= k < n:
        raise ValueError("shock_day must fall inside the simulation")
    log_jump[k] = np.log1p(m.shock_return)
    steps_after = np.arange(n + 1) - (k + 1)           # implied vol reprices right after the jump
    decay = np.where(steps_after >= 0, 0.5 ** (steps_after / (10 * spd)), 0.0)
    iv_add[:] = m.shock_implied_vol * decay
    rv_mult[:] = 1.0 + (m.shock_realized_vol_multiplier - 1.0) * decay[:-1] * (np.arange(n) >= k)
    return log_jump, rv_mult, iv_add


def simulate_market(cfg: Config, rng: np.random.Generator) -> MarketPaths:
    """Generate n_paths independent price paths according to cfg.market.model."""
    m, P, n, dt = cfg.market, cfg.sim.n_paths, cfg.n_steps, cfg.dt_years
    z = rng.standard_normal((P, n))
    log_jump, rv_mult, iv_add = _shock_profile(cfg)

    if m.model == "gbm":
        realized = np.full((P, n), m.realized_vol) * rv_mult
        implied = np.full((P, n + 1), cfg.options.implied_vol)

    elif m.model == "regime":
        # Convert daily switching probabilities to per-step probabilities.
        spd = cfg.sim.steps_per_day
        p_cs = 1 - (1 - m.prob_calm_to_stressed_per_day) ** (1 / spd)
        p_sc = 1 - (1 - m.prob_stressed_to_calm_per_day) ** (1 / spd)
        u = rng.random((P, n))
        stressed = np.zeros((P, n + 1), dtype=bool)
        for t in range(n):
            switch_prob = np.where(stressed[:, t], p_sc, p_cs)
            stressed[:, t + 1] = np.where(u[:, t] < switch_prob, ~stressed[:, t], stressed[:, t])
        realized = np.where(stressed[:, :-1], m.stressed_vol, m.calm_vol) * rv_mult
        implied = np.where(stressed, m.stressed_implied_vol, m.calm_implied_vol)

    elif m.model == "heston":
        z_v = m.heston_rho * z + np.sqrt(1 - m.heston_rho**2) * rng.standard_normal((P, n))
        v = np.empty((P, n + 1))
        v[:, 0] = m.heston_v0
        for t in range(n):
            v_pos = np.maximum(v[:, t], 0.0)
            v[:, t + 1] = (v[:, t] + m.heston_kappa * (m.heston_theta - v_pos) * dt
                           + m.heston_xi * np.sqrt(v_pos * dt) * z_v[:, t])
        realized = np.sqrt(np.maximum(v[:, :-1], 0.0)) * rv_mult
        tau = 21 / TRADING_DAYS_PER_YEAR
        kt = m.heston_kappa * tau
        exp_var = m.heston_theta + (np.maximum(v, 0.0) - m.heston_theta) * (1 - np.exp(-kt)) / kt
        implied = np.sqrt(exp_var)
    else:
        raise ValueError(f"unknown market model {m.model!r}")

    log_ret = (m.drift - 0.5 * realized**2) * dt + realized * np.sqrt(dt) * z + log_jump
    spot = np.empty((P, n + 1))
    spot[:, 0] = m.spot0
    spot[:, 1:] = m.spot0 * np.exp(np.cumsum(log_ret, axis=1))
    implied = implied + iv_add
    return MarketPaths(spot=spot, realized_vol=realized, implied_vol=implied, dt_years=dt)


def realized_vol_of_path(spot: np.ndarray, dt_years: float) -> np.ndarray:
    """Annualised realized vol of each path: sqrt(sum of squared log returns / total time)."""
    log_ret = np.diff(np.log(spot), axis=-1)
    return np.sqrt(np.sum(log_ret**2, axis=-1) / (log_ret.shape[-1] * dt_years))
