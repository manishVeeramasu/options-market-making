from dataclasses import replace

import numpy as np

from config import Config, QuotingConfig
from market_maker import QuoteEngine

P, N = 3, 4
THEO = np.tile(np.array([0.50, 2.00, 4.50, 8.00]), (P, 1))
VEGA = np.tile(np.array([0.05, 0.15, 0.20, 0.12]), (P, 1))
DELTA = np.tile(np.array([0.1, 0.4, 0.55, 0.8]), (P, 1))
ACTIVE = np.ones((P, N), bool)


def quote(strategy="fixed", vega=np.zeros(P), delta=np.zeros(P), positions=None, **qk):
    cfg = Config(quoting=QuotingConfig(strategy=strategy, **qk))
    eng = QuoteEngine(cfg, P)
    return eng, eng.make_quotes(theo=THEO, delta=DELTA, vega_pt=VEGA,
                                positions=np.zeros((P, N), int) if positions is None else positions,
                                portfolio_vega=vega, portfolio_delta=delta,
                                implied_vol=np.full(P, 0.2), active=ACTIVE)


def test_bid_below_theo_below_ask_and_on_ticks():
    _, (bid, ask, *_ ) = quote()
    assert np.all(bid < THEO) and np.all(ask > THEO) and np.all(ask > bid)
    np.testing.assert_allclose(np.round(bid * 100), bid * 100, atol=1e-9)


def test_half_spread_scales_with_vega():
    _, (bid, ask, *_ ) = quote(half_spread_vol_points=2.0)
    np.testing.assert_allclose((ask - bid)[0], 2 * 2.0 * VEGA[0], atol=0.011)


def test_inventory_skew_direction():
    """Long vega -> quotes shift DOWN (sell more, buy less); short vega -> UP."""
    _, (b0, a0, *_ ) = quote("inventory")
    _, (b_long, a_long, *_ ) = quote("inventory", vega=np.full(P, 1000.0))
    _, (b_short, a_short, *_ ) = quote("inventory", vega=np.full(P, -1000.0))
    assert np.all(b_long <= b0) and np.all(a_long <= a0) and (a_long < a0).any()
    assert np.all(b_short >= b0) and np.all(a_short >= a0) and (b_short > b0).any()


def test_fixed_strategy_ignores_inventory():
    _, (b0, a0, *_ ) = quote("fixed")
    _, (b1, a1, *_ ) = quote("fixed", vega=np.full(P, 1500.0))
    np.testing.assert_array_equal(b0, b1)


def test_volatility_strategy_widens_when_realized_high():
    eng, (b0, a0, *_ ) = quote("volatility")
    eng.ewma_var[:] = 0.40**2                 # realized 40 vs implied 20 -> 2x spread
    b1, a1, *_ = eng.make_quotes(theo=THEO, delta=DELTA, vega_pt=VEGA, positions=np.zeros((P, N), int),
                                 portfolio_vega=np.zeros(P), portfolio_delta=np.zeros(P),
                                 implied_vol=np.full(P, 0.2), active=ACTIVE)
    assert np.all(a1 - b1 >= a0 - b0) and np.mean(a1 - b1) > 1.8 * np.mean(a0 - b0)


def test_limits_switch_off_the_risk_increasing_side():
    pos = np.zeros((P, N), int)
    pos[:, 0] = 200                                       # at per-option limit
    _, (_, _, bid_on, ask_on) = quote(positions=pos)
    assert not bid_on[:, 0].any() and ask_on[:, 0].all()
    _, (_, _, bid_on, ask_on) = quote(vega=np.full(P, 5000.0))  # over vega limit
    assert not bid_on.any() and ask_on.all()
