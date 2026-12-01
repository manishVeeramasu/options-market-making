import numpy as np
import pytest

from config import OrderFlowConfig
from order_flow import arrival_probability, generate_fills

SHAPE = (200_000, 1)


def quotes(half_spread_vp=1.0, theo=5.0, vega=0.2):
    theo_a = np.full(SHAPE, theo)
    vega_a = np.full(SHAPE, vega)
    return dict(bid=theo_a - half_spread_vp * vega_a, ask=theo_a + half_spread_vp * vega_a,
                theo=theo_a, vega_per_vol_point=vega_a,
                bid_active=np.ones(SHAPE, bool), ask_active=np.ones(SHAPE, bool))


def test_arrival_probability_formula():
    flow = OrderFlowConfig(base_rate_per_day=6.0, decay_per_vol_point=1.2)
    p = arrival_probability(np.array([1.0]), flow, dt_days=1 / 13)
    assert p[0] == pytest.approx(1 - np.exp(-6.0 * np.exp(-1.2) / 13))


def test_wider_quotes_get_fewer_fills():
    flow = OrderFlowConfig()
    rates = []
    for h in (0.5, 1.0, 2.0):
        q = quotes(h)
        f = generate_fills(**q, theo_next=q["theo"], flow=flow, dt_days=1 / 13,
                           rng=np.random.default_rng(0))
        rates.append((f.customer_buys > 0).mean())
    assert rates[0] > rates[1] > rates[2]
    expected = 1 - np.exp(-6.0 * np.exp(-1.2 * 1.0) / 13)
    assert rates[1] == pytest.approx(expected, rel=0.03)


def test_inactive_side_never_fills():
    q = quotes()
    q["ask_active"] = np.zeros(SHAPE, bool)
    f = generate_fills(**q, theo_next=q["theo"] + 10, flow=OrderFlowConfig(informed_rate_per_day=50),
                       dt_days=1 / 13, rng=np.random.default_rng(1))
    assert f.customer_buys.sum() == 0
    assert f.customer_sells.sum() > 0


def test_informed_trade_direction():
    """If the option will be worth MORE next step, informed traders only buy from us."""
    q = quotes()
    flow = OrderFlowConfig(base_rate_per_day=0.0, informed_rate_per_day=13.0)
    f = generate_fills(**q, theo_next=q["ask"] + 0.5, flow=flow, dt_days=1 / 13,
                       rng=np.random.default_rng(2))
    assert f.informed_buys.sum() > 0 and f.informed_sells.sum() == 0
    np.testing.assert_array_equal(f.customer_buys, f.informed_buys)


def test_common_random_numbers_same_draws():
    q = quotes()
    a = generate_fills(**q, theo_next=q["theo"], flow=OrderFlowConfig(), dt_days=1 / 13,
                       rng=np.random.default_rng(3))
    b = generate_fills(**q, theo_next=q["theo"], flow=OrderFlowConfig(), dt_days=1 / 13,
                       rng=np.random.default_rng(3))
    np.testing.assert_array_equal(a.customer_buys, b.customer_buys)


def test_sizes_within_bounds():
    q = quotes(0.0)
    f = generate_fills(**q, theo_next=q["theo"], flow=OrderFlowConfig(min_size=2, max_size=4),
                       dt_days=1.0, rng=np.random.default_rng(4))
    filled = f.customer_buys[f.customer_buys > 0]
    assert filled.min() >= 2 and filled.max() <= 4
