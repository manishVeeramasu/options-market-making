import numpy as np
import pytest

from config import HedgeConfig
from hedging import execution_cost, hedge_due, hedge_order


def test_hedge_direction_offsets_delta():
    orders = hedge_order(np.array([300.4, -250.0, 0.0]), np.array([True, True, True]))
    assert orders.tolist() == [-300.0, 250.0, 0.0]          # long delta -> sell shares


def test_periodic_and_threshold_policies():
    d = np.array([100.0, 600.0])
    periodic = HedgeConfig(mode="periodic", interval_steps=3)
    assert hedge_due(0, d, periodic).all() and not hedge_due(1, d, periodic).any()
    threshold = HedgeConfig(mode="threshold", band_shares=500)
    assert hedge_due(1, d, threshold).tolist() == [False, True]
    assert not hedge_due(0, d, HedgeConfig(mode="none")).any()
    with pytest.raises(ValueError):
        hedge_due(0, d, HedgeConfig(mode="sometimes"))


def test_costs_symmetric_and_proportional():
    cfg = HedgeConfig(commission_per_share=0.01, slippage_bps=2.0)
    c = execution_cost(np.array([100.0, -100.0, 0.0]), np.array([50.0, 50.0, 50.0]), cfg)
    assert c[0] == pytest.approx(100 * 0.01 + 100 * 50 * 2e-4)
    assert c[0] == c[1] and c[2] == 0.0
