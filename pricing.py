"""Black-Scholes-Merton pricing, Greeks and implied volatility.

Conventions: T in years, r and q continuously compounded, vol annualised (0.20 = 20%)."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq
from scipy.special import ndtr

OptionType = Literal["call", "put"]


def _option_sign(option_type: OptionType) -> int:
    """Return +1 for a call and -1 for a put (the 'phi' in the unified formula)."""
    if option_type == "call":
        return 1
    if option_type == "put":
        return -1
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def _validate_inputs(spot, strike, time_to_expiry, rate, div_yield, vol) -> None:
    """Validate pricing inputs."""
    for name, value in (("spot", spot), ("strike", strike), ("time_to_expiry", time_to_expiry),
                        ("rate", rate), ("div_yield", div_yield), ("vol", vol)):
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be finite (got NaN or infinity)")
    if np.any(spot <= 0):
        raise ValueError("spot must be strictly positive")
    if np.any(strike <= 0):
        raise ValueError("strike must be strictly positive")
    if np.any(time_to_expiry < 0):
        raise ValueError("time_to_expiry must be non-negative (years)")
    if np.any(vol < 0):
        raise ValueError("vol must be non-negative")


def d1_d2(
    spot: ArrayLike,
    strike: ArrayLike,
    time_to_expiry: ArrayLike,
    rate: ArrayLike,
    div_yield: ArrayLike,
    vol: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the BSM quantities d1 and d2."""
    spot, strike, time_to_expiry, rate, div_yield, vol = (
        np.asarray(x, dtype=float)
        for x in (spot, strike, time_to_expiry, rate, div_yield, vol)
    )
    total_std = vol * np.sqrt(time_to_expiry)
    d1 = (np.log(spot / strike) + (rate - div_yield + 0.5 * vol**2) * time_to_expiry) / total_std
    d2 = d1 - total_std
    return d1, d2


def bsm_price(
    spot: ArrayLike,
    strike: ArrayLike,
    time_to_expiry: ArrayLike,
    rate: ArrayLike,
    div_yield: ArrayLike,
    vol: ArrayLike,
    option_type: OptionType,
) -> float | np.ndarray:
    """Black-Scholes-Merton price of a European call or put."""
    phi = _option_sign(option_type)
    price = bsm_price_phi(spot, strike, time_to_expiry, rate, div_yield, vol, phi)
    return price.item() if price.ndim == 0 else price


def _as_arrays(*values):
    """Convert every input to a float NumPy array (scalars become 0-d arrays)."""
    return tuple(np.asarray(v, dtype=float) for v in values)


def bsm_price_phi(spot, strike, time_to_expiry, rate, div_yield, vol, phi) -> np.ndarray:
    """Vectorised BSM price where phi (+1 call / -1 put) may itself be an array."""
    spot, strike, time_to_expiry, rate, div_yield, vol, phi = _as_arrays(
        spot, strike, time_to_expiry, rate, div_yield, vol, phi)
    _validate_inputs(spot, strike, time_to_expiry, rate, div_yield, vol)

    discounted_spot = spot * np.exp(-div_yield * time_to_expiry)     # S*exp(-qT)
    discounted_strike = strike * np.exp(-rate * time_to_expiry)      # K*exp(-rT)

    # T = 0 or vol = 0: value is deterministic
    degenerate = (time_to_expiry == 0) | (vol == 0)
    deterministic_value = np.maximum(phi * (discounted_spot - discounted_strike), 0.0)

    safe_t = np.where(degenerate, 1.0, time_to_expiry)
    safe_vol = np.where(degenerate, 1.0, vol)
    d1, d2 = d1_d2(spot, strike, safe_t, rate, div_yield, safe_vol)
    stochastic_value = phi * (
        spot * np.exp(-div_yield * safe_t) * ndtr(phi * d1)
        - strike * np.exp(-rate * safe_t) * ndtr(phi * d2)
    )

    price = np.where(degenerate, deterministic_value, stochastic_value)
    return np.maximum(price, 0.0)


GREEK_NAMES = ("delta", "gamma", "vega", "theta", "rho")


def _norm_pdf(x):
    """Standard normal density n(x) = exp(-x^2/2) / sqrt(2*pi)."""
    return np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)


def bsm_greeks_phi(spot, strike, time_to_expiry, rate, div_yield, vol, phi) -> dict[str, np.ndarray]:
    """Analytical BSM Greeks for calls (phi=+1) and puts (phi=-1), vectorised."""
    spot, strike, time_to_expiry, rate, div_yield, vol, phi = _as_arrays(
        spot, strike, time_to_expiry, rate, div_yield, vol, phi)
    _validate_inputs(spot, strike, time_to_expiry, rate, div_yield, vol)

    degenerate = (time_to_expiry == 0) | (vol == 0)
    safe_t = np.where(degenerate, 1.0, time_to_expiry)
    safe_vol = np.where(degenerate, 1.0, vol)
    d1, d2 = d1_d2(spot, strike, safe_t, rate, div_yield, safe_vol)
    sqrt_t = np.sqrt(safe_t)
    disc_q = np.exp(-div_yield * safe_t)
    disc_r = np.exp(-rate * safe_t)
    pdf_d1 = _norm_pdf(d1)

    delta = phi * disc_q * ndtr(phi * d1)
    gamma = disc_q * pdf_d1 / (spot * safe_vol * sqrt_t)
    vega = spot * disc_q * pdf_d1 * sqrt_t
    theta = (-spot * disc_q * pdf_d1 * safe_vol / (2.0 * sqrt_t)
             - phi * rate * strike * disc_r * ndtr(phi * d2)
             + phi * div_yield * spot * disc_q * ndtr(phi * d1))
    rho = phi * strike * safe_t * disc_r * ndtr(phi * d2)

    t = time_to_expiry
    dq, dr = np.exp(-div_yield * t), np.exp(-rate * t)
    itm = phi * (spot * dq - strike * dr) > 0
    det_delta = np.where(itm, phi * dq, 0.0)
    det_theta = np.where(itm & (t > 0), phi * (div_yield * spot * dq - rate * strike * dr), 0.0)
    det_rho = np.where(itm, phi * strike * t * dr, 0.0)

    return {
        "delta": np.where(degenerate, det_delta, delta),
        "gamma": np.where(degenerate, 0.0, gamma),
        "vega": np.where(degenerate, 0.0, vega),
        "theta": np.where(degenerate, det_theta, theta),
        "rho": np.where(degenerate, det_rho, rho),
    }


def bsm_greeks(spot, strike, time_to_expiry, rate, div_yield, vol,
               option_type: OptionType) -> dict[str, float | np.ndarray]:
    """Greeks for a single option type ('call' or 'put')."""
    greeks = bsm_greeks_phi(spot, strike, time_to_expiry, rate, div_yield, vol,
                            _option_sign(option_type))
    return {k: (v.item() if v.ndim == 0 else v) for k, v in greeks.items()}


def vega_per_vol_point(vega):
    """Convert raw vega (per 1.00 vol) to dollars per 1 vol point (0.01)."""
    return np.asarray(vega) / 100.0


def theta_per_day(theta, days_per_year: float = 365.0):
    """Convert theta per year into theta per day (365 calendar or 252 trading days)."""
    return np.asarray(theta) / days_per_year


def numerical_greeks(spot, strike, time_to_expiry, rate, div_yield, vol,
                     option_type: OptionType) -> dict[str, float]:
    """Central finite-difference Greeks for one option (scalars only)."""
    def price(s=spot, t=time_to_expiry, r=rate, v=vol):
        return bsm_price(s, strike, t, r, div_yield, v, option_type)

    h_s = 1e-3 * spot
    h_v = 1e-4
    h_r = 1e-5
    h_t = min(1e-5, 0.5 * time_to_expiry)
    p0 = price()
    return {
        "delta": (price(s=spot + h_s) - price(s=spot - h_s)) / (2 * h_s),
        "gamma": (price(s=spot + h_s) - 2 * p0 + price(s=spot - h_s)) / h_s**2,
        "vega": (price(v=vol + h_v) - price(v=max(vol - h_v, 0.0))) / (vol + h_v - max(vol - h_v, 0.0)),
        # theta = -dV/dT
        "theta": -(price(t=time_to_expiry + h_t) - price(t=time_to_expiry - h_t)) / (2 * h_t),
        "rho": (price(r=rate + h_r) - price(r=rate - h_r)) / (2 * h_r),
    }


def price_bounds(spot, strike, time_to_expiry, rate, div_yield,
                 option_type: OptionType) -> tuple[float, float]:
    """Model-free bounds for a European option."""
    phi = _option_sign(option_type)
    fs = spot * np.exp(-div_yield * time_to_expiry)
    fk = strike * np.exp(-rate * time_to_expiry)
    lower = max(phi * (fs - fk), 0.0)
    upper = fs if phi == 1 else fk
    return float(lower), float(upper)


def implied_vol(price: float, spot: float, strike: float, time_to_expiry: float, rate: float,
                div_yield: float, option_type: OptionType, vol_low: float = 1e-6,
                vol_high: float = 5.0, tol: float = 1e-10) -> float:
    """Solve bsm_price(sigma) = price for sigma with Brent's method."""
    if time_to_expiry <= 0 or not np.isfinite(price):
        return float("nan")
    lower, upper = price_bounds(spot, strike, time_to_expiry, rate, div_yield, option_type)
    if price <= lower or price >= upper:
        return float("nan")

    def objective(sigma: float) -> float:
        return bsm_price(spot, strike, time_to_expiry, rate, div_yield, sigma, option_type) - price

    f_low, f_high = objective(vol_low), objective(vol_high)
    if f_low > 0 or f_high < 0:          # root not inside the bracket
        return float("nan")
    return float(brentq(objective, vol_low, vol_high, xtol=tol, maxiter=200))
