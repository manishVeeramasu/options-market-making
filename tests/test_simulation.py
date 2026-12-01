"""Integration tests: the whole simulator, end to end."""

from dataclasses import replace

import numpy as np
import pytest

from attribution import attribute_options
from config import (Config, HedgeConfig, MarketConfig, OptionsConfig, OrderFlowConfig, QuotingConfig,
                    SimulationConfig)
from pricing import bsm_greeks_phi, bsm_price_phi
from simulation import build_option_table, run_simulation

SMALL = SimulationConfig(n_paths=100, n_days=30, steps_per_day=13)


def test_pnl_reconciles_exactly_every_step():
    res = run_simulation(Config(sim=SMALL, flow=OrderFlowConfig(informed_rate_per_day=2.0)))
    assert np.abs(res.reconciliation_error).max() < 1e-6
    total = sum(res.total_parts().values())
    np.testing.assert_allclose(total, res.final_pnl, atol=1e-5)


def test_reproducible_with_same_seed():
    a = run_simulation(Config(sim=SMALL)).final_pnl
    b = run_simulation(Config(sim=SMALL)).final_pnl
    np.testing.assert_array_equal(a, b)


def test_common_random_numbers_share_market_across_strategies():
    a = run_simulation(Config(sim=SMALL, quoting=QuotingConfig(strategy="fixed")))
    b = run_simulation(Config(sim=SMALL, quoting=QuotingConfig(strategy="combined")))
    np.testing.assert_array_equal(a.market.spot, b.market.spot)


def test_expiry_settles_front_month():
    """21-day options expire on day 21: afterwards no position may remain in them."""
    res = run_simulation(Config(sim=SMALL))
    table = build_option_table(res.cfg)
    assert res.contracts_traded.mean() > 0
    # gross contracts drop at expiry and remain in back month only
    t_exp = 21 * SMALL.steps_per_day
    assert np.all(res.gross_contracts[:, t_exp] <= res.gross_contracts[:, t_exp - 1] + 0)
    assert np.isnan(res.recorded["bid"][t_exp:, table.expiry_step == t_exp]).all()


def test_position_limits_respected():
    cfg = Config(sim=SMALL, flow=OrderFlowConfig(base_rate_per_day=200.0),
                 limits=replace(Config().limits, max_contracts_per_option=15))
    res = run_simulation(cfg)
    # gross contracts can never exceed 15 per option * 20 options
    assert res.gross_contracts.max() <= 15 * 20


def test_unhedged_has_no_stock_and_hedged_is_delta_neutral():
    unhedged = run_simulation(Config(sim=SMALL, hedge=HedgeConfig(mode="none")))
    assert unhedged.hedge_shares_traded.sum() == 0
    hedged = run_simulation(Config(sim=SMALL, hedge=HedgeConfig(mode="periodic", interval_steps=1)))
    assert np.abs(hedged.risk["delta_shares"]).mean() < 0.2 * np.abs(unhedged.risk["delta_shares"]).mean()
    static = run_simulation(Config(sim=replace(SMALL, initial_positions=((4, 50),)),
                                   flow=OrderFlowConfig(base_rate_per_day=0.0, informed_rate_per_day=0.0)))
    assert np.abs(static.risk["delta_shares"][:, 1:]).max() < 0.1 * 50 * 100


def test_hedged_long_gamma_pnl_matches_volatility_spread():
    """The core gamma-theta result. Long 100 ATM straddles, hedged every step, no customer flow and no costs. Expected P&L = sum_t 0.5 Gamma S^2 (sigma_realized^2 - sigma_implied^2) dt. Realized 30 vs implied 20 -> should make money; realized 10 -> should lose money."""
    sim = SimulationConfig(n_paths=2_000, n_days=15, steps_per_day=26, initial_positions=((4, 100), (5, 100)))
    for realized, sign in ((0.30, 1), (0.10, -1)):
        cfg = Config(market=MarketConfig(realized_vol=realized, drift=0.0),
                     flow=OrderFlowConfig(base_rate_per_day=0.0, informed_rate_per_day=0.0),
                     hedge=HedgeConfig(mode="periodic", interval_steps=1, commission_per_share=0.0,
                                       slippage_bps=0.0), sim=sim)
        res = run_simulation(cfg)
        dollar_gamma = res.risk["dollar_gamma_1pct"] * 1e4        # = 0.5 Gamma S^2
        theory = np.sum(dollar_gamma * (realized**2 - 0.20**2) * cfg.dt_years, axis=1)
        pnl = res.final_pnl
        assert np.sign(pnl.mean()) == sign
        assert pnl.mean() == pytest.approx(theory.mean(), rel=0.10)


def test_attribution_small_move_has_small_residual():
    S, K, T = np.array([100.0]), np.array([[95.0, 100.0, 105.0]]), 0.2
    phi = np.array([[1.0, 1.0, -1.0]])
    g = bsm_greeks_phi(S[:, None], K, T, 0.03, 0.0, 0.25, phi)
    v0 = bsm_price_phi(S[:, None], K, T, 0.03, 0.0, 0.25, phi)
    dt = 1 / 252 / 13
    v1 = bsm_price_phi(S[:, None] + 0.3, K, T - dt, 0.03, 0.0, 0.255, phi)
    parts = attribute_options(positions=np.array([[10, -5, 3]]), greeks=g, d_spot=np.array([0.3]),
                              d_vol=np.array([0.005]), dt_years=dt, theo_start=v0, theo_end=v1)
    explained = parts["option_delta"] + parts["gamma"] + parts["theta"] + parts["vega"]
    assert abs(parts["residual"][0]) < 0.02 * abs(explained[0])
