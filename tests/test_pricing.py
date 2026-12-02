"""Tests for pricing.py: BSM prices, Greeks and implied volatility."""

import numpy as np
import pytest

from pricing import bsm_price, d1_d2

SPOTS = np.array([1.0, 50.0, 100.0, 150.0, 1_000.0])
STRIKE = 100.0
EXPIRIES = np.array([1 / 365, 30 / 365, 0.5, 1.0, 3.0])
VOLS = np.array([0.01, 0.2, 0.5, 1.5])
RATE, DIV = 0.05, 0.02


def grid():
    s, t, v = np.meshgrid(SPOTS, EXPIRIES, VOLS, indexing="ij")
    return s.ravel(), t.ravel(), v.ravel()


def test_worked_example():
    """Hand calculation: S=K=100, T=0.25, r=5%, q=1%, σ=20%."""
    d1, d2 = d1_d2(100, 100, 0.25, 0.05, 0.01, 0.20)
    assert d1 == pytest.approx(0.15)
    assert d2 == pytest.approx(0.05)
    assert bsm_price(100, 100, 0.25, 0.05, 0.01, 0.20, "call") == pytest.approx(4.474037, abs=1e-6)
    assert bsm_price(100, 100, 0.25, 0.05, 0.01, 0.20, "put") == pytest.approx(3.481505, abs=1e-6)


def test_textbook_benchmark_hull():
    """Standard textbook example (Hull, Options, Futures & Other Derivatives): S=42, K=40, T=0.5, r=10%, σ=20%, no dividends -> call ≈ 4.76, put ≈ 0.81."""
    assert bsm_price(42, 40, 0.5, 0.10, 0.0, 0.20, "call") == pytest.approx(4.7594, abs=1e-4)
    assert bsm_price(42, 40, 0.5, 0.10, 0.0, 0.20, "put") == pytest.approx(0.8086, abs=1e-4)


def test_put_call_parity_across_grid():
    """C - P = S·e^(-qT) - K·e^(-rT) must hold for every input, independent of σ."""
    s, t, v = grid()
    call = bsm_price(s, STRIKE, t, RATE, DIV, v, "call")
    put = bsm_price(s, STRIKE, t, RATE, DIV, v, "put")
    forward_diff = s * np.exp(-DIV * t) - STRIKE * np.exp(-RATE * t)
    # Tolerance scales with the spot level: 1e-9 relative to max(S, 1).
    assert np.all(np.abs((call - put) - forward_diff) <= 1e-9 * np.maximum(1, s))


def test_no_arbitrage_bounds_across_grid():
    """Call between max(S·e^-qT - K·e^-rT, 0) and S·e^-qT; put between max(K·e^-rT - S·e^-qT, 0) and K·e^-rT."""
    s, t, v = grid()
    fs, fk = s * np.exp(-DIV * t), STRIKE * np.exp(-RATE * t)
    call = bsm_price(s, STRIKE, t, RATE, DIV, v, "call")
    put = bsm_price(s, STRIKE, t, RATE, DIV, v, "put")
    tol = 1e-12 * np.maximum(1, s)
    assert np.all(call >= np.maximum(fs - fk, 0) - tol) and np.all(call <= fs + tol)
    assert np.all(put >= np.maximum(fk - fs, 0) - tol) and np.all(put <= fk + tol)


def test_price_at_expiry_equals_payoff():
    spots = np.array([80.0, 100.0, 120.0])
    np.testing.assert_allclose(bsm_price(spots, 100, 0, RATE, DIV, 0.3, "call"), [0, 0, 20])
    np.testing.assert_allclose(bsm_price(spots, 100, 0, RATE, DIV, 0.3, "put"), [20, 0, 0])


def test_zero_vol_is_discounted_forward_intrinsic():
    """With σ = 0 the future is certain, so the call is worth max(S·e^-qT - K·e^-rT, 0)."""
    expected = max(100 * np.exp(-DIV) - 95 * np.exp(-RATE), 0)
    assert bsm_price(100, 95, 1.0, RATE, DIV, 0.0, "call") == pytest.approx(expected)


def test_small_vol_converges_to_zero_vol_limit():
    """Continuity: a tiny σ should give nearly the σ = 0 answer (no jump at the edge case)."""
    p_tiny = bsm_price(100, 95, 1.0, RATE, DIV, 1e-8, "call")
    p_zero = bsm_price(100, 95, 1.0, RATE, DIV, 0.0, "call")
    assert p_tiny == pytest.approx(p_zero, abs=1e-8)


def test_price_increases_with_vol():
    """More uncertainty never lowers an option's value (vega >= 0)."""
    vols = np.linspace(0.05, 1.0, 50)
    prices = bsm_price(100, 110, 0.5, RATE, DIV, vols, "call")
    assert np.all(np.diff(prices) > 0)


def test_extreme_moneyness_is_finite():
    deep_otm = bsm_price(1.0, 100, 1 / 365, RATE, DIV, 0.2, "call")
    deep_itm = bsm_price(1_000.0, 100, 1 / 365, RATE, DIV, 0.2, "call")
    assert deep_otm == pytest.approx(0.0, abs=1e-300)
    assert np.isfinite(deep_itm)


def test_scalar_in_scalar_out():
    assert isinstance(bsm_price(100, 100, 1, 0.05, 0, 0.2, "call"), float)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(spot=-1), dict(spot=0), dict(strike=0), dict(time_to_expiry=-0.1),
        dict(vol=-0.2), dict(option_type="straddle"),
        dict(spot=float("nan")), dict(vol=float("inf")), dict(rate=float("nan")),
    ],
)
def test_invalid_inputs_raise(kwargs):
    base = dict(spot=100, strike=100, time_to_expiry=1, rate=0.05, div_yield=0, vol=0.2,
                option_type="call")
    base.update(kwargs)
    with pytest.raises(ValueError):
        bsm_price(**base)


def test_prices_never_negative_far_otm():
    """Floating-point cancellation must not produce a negative option value."""
    strikes = np.geomspace(100, 1e6, 200)
    calls = bsm_price(100, strikes, 0.1, RATE, DIV, 0.2, "call")
    puts = bsm_price(100, 1e4 / strikes, 0.1, RATE, DIV, 0.2, "put")
    assert np.all(calls >= 0) and np.all(puts >= 0)


from pricing import (bsm_greeks, bsm_greeks_phi, bsm_price_phi, implied_vol,  # noqa: E402
                     numerical_greeks, price_bounds, theta_per_day, vega_per_vol_point)

GREEK_CASES = [
    (100, 100, 0.25, 0.05, 0.01, 0.20),
    (100, 80, 1.0, 0.03, 0.02, 0.35),
    (100, 130, 0.1, 0.00, 0.00, 0.50),
    (50, 55, 2.0, 0.06, 0.03, 0.15),
]


@pytest.mark.parametrize("case", GREEK_CASES)
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_analytical_greeks_match_finite_differences(case, option_type):
    analytic = bsm_greeks(*case, option_type)
    numeric = numerical_greeks(*case, option_type)
    for name in ("delta", "gamma", "vega", "theta", "rho"):
        assert analytic[name] == pytest.approx(numeric[name], rel=1e-4, abs=1e-6), name


def test_worked_example_greeks():
    """Hand-checkable Greeks for S=K=100, T=.25, r=5%, q=1%, vol=20%."""
    g = bsm_greeks(100, 100, 0.25, 0.05, 0.01, 0.20, "call")
    assert g["delta"] == pytest.approx(np.exp(-0.0025) * 0.559618, abs=1e-5)
    assert vega_per_vol_point(g["vega"]) == pytest.approx(99.750312 * 0.394479 * 0.5 / 100, abs=1e-5)
    assert theta_per_day(g["theta"]) < 0


def test_greek_identities():
    """Model relationships: call delta - put delta = e^{-qT}; same gamma and vega for call and put; and the BSM PDE  theta + (r-q) S delta + 0.5 sigma^2 S^2 gamma = r V."""
    S, K, T, r, q, v = 100, 95, 0.5, 0.04, 0.015, 0.3
    c, p = bsm_greeks(S, K, T, r, q, v, "call"), bsm_greeks(S, K, T, r, q, v, "put")
    assert c["delta"] - p["delta"] == pytest.approx(np.exp(-q * T))
    assert c["gamma"] == pytest.approx(p["gamma"]) and c["vega"] == pytest.approx(p["vega"])
    for g, kind in ((c, "call"), (p, "put")):
        V = bsm_price(S, K, T, r, q, v, kind)
        lhs = g["theta"] + (r - q) * S * g["delta"] + 0.5 * v**2 * S**2 * g["gamma"]
        assert lhs == pytest.approx(r * V, rel=1e-10)


def test_greeks_at_expiry():
    g = bsm_greeks(110, 100, 0.0, 0.05, 0.0, 0.2, "call")
    assert g["delta"] == 1.0 and g["gamma"] == 0.0 and g["vega"] == 0.0
    g = bsm_greeks(90, 100, 0.0, 0.05, 0.0, 0.2, "call")
    assert g["delta"] == 0.0


def test_phi_array_matches_single_type():
    strikes = np.array([90.0, 100.0, 110.0, 90.0, 100.0, 110.0])
    phi = np.array([1, 1, 1, -1, -1, -1])
    mixed = bsm_price_phi(100, strikes, 0.3, 0.05, 0.01, 0.25, phi)
    calls = bsm_price(100, strikes[:3], 0.3, 0.05, 0.01, 0.25, "call")
    puts = bsm_price(100, strikes[3:], 0.3, 0.05, 0.01, 0.25, "put")
    np.testing.assert_allclose(mixed, np.concatenate([calls, puts]))
    g = bsm_greeks_phi(100, strikes, 0.3, 0.05, 0.01, 0.25, phi)
    assert np.all(g["delta"][:3] > 0) and np.all(g["delta"][3:] < 0)


@pytest.mark.parametrize("vol", [0.05, 0.2, 0.6, 2.0])
@pytest.mark.parametrize("strike", [60.0, 100.0, 140.0])
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_implied_vol_recovers_input(vol, strike, option_type):
    price = bsm_price(100, strike, 0.5, 0.04, 0.01, vol, option_type)
    lo, hi = price_bounds(100, strike, 0.5, 0.04, 0.01, option_type)
    if price - lo < 1e-8:          # no time value left: vol is not identifiable
        pytest.skip("price indistinguishable from intrinsic")
    assert implied_vol(price, 100, strike, 0.5, 0.04, 0.01, option_type) == pytest.approx(vol, rel=1e-6)


def test_implied_vol_rejects_arbitrage_prices():
    lo, hi = price_bounds(100, 90, 0.5, 0.05, 0.0, "call")
    assert np.isnan(implied_vol(lo - 0.01, 100, 90, 0.5, 0.05, 0.0, "call"))  # below intrinsic
    assert np.isnan(implied_vol(hi + 0.01, 100, 90, 0.5, 0.05, 0.0, "call"))  # above spot
    assert np.isnan(implied_vol(5.0, 100, 90, 0.0, 0.05, 0.0, "call"))        # expired
    assert np.isnan(implied_vol(float("nan"), 100, 90, 0.5, 0.05, 0.0, "call"))
