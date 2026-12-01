"""Statistical tests for market.py. With many paths, sample moments must match theory within a few standard errors; a fixed seed keeps the tests deterministic."""

from dataclasses import replace

import numpy as np
import pytest

from config import Config, MarketConfig, SimulationConfig
from market import realized_vol_of_path, simulate_market


def make_cfg(**market_kwargs) -> Config:
    return Config(market=MarketConfig(**market_kwargs),
                  sim=SimulationConfig(n_paths=20_000, n_days=21, steps_per_day=4))


def test_gbm_log_return_moments():
    cfg = make_cfg(drift=0.10, realized_vol=0.25)
    paths = simulate_market(cfg, np.random.default_rng(1))
    lr = np.diff(np.log(paths.spot), axis=1).ravel()
    dt = cfg.dt_years
    se_mean = 0.25 * np.sqrt(dt) / np.sqrt(lr.size)
    assert abs(lr.mean() - (0.10 - 0.5 * 0.25**2) * dt) < 4 * se_mean
    assert lr.std() == pytest.approx(0.25 * np.sqrt(dt), rel=0.01)


def test_gbm_terminal_mean_is_physical_drift():
    """E[S_T] = S_0 e^{mu T} under P: the drift is mu, NOT the risk-free rate."""
    cfg = make_cfg(drift=0.30, realized_vol=0.20)
    paths = simulate_market(cfg, np.random.default_rng(2))
    T = cfg.n_steps * cfg.dt_years
    s_T = paths.spot[:, -1]
    assert abs(s_T.mean() - 100 * np.exp(0.30 * T)) < 4 * s_T.std() / np.sqrt(s_T.size)


def test_same_seed_same_paths_and_different_seed_differs():
    cfg = make_cfg()
    a = simulate_market(cfg, np.random.default_rng(7)).spot
    b = simulate_market(cfg, np.random.default_rng(7)).spot
    c = simulate_market(cfg, np.random.default_rng(8)).spot
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_realized_vol_estimator_recovers_sigma():
    cfg = make_cfg(realized_vol=0.30, drift=0.0)
    paths = simulate_market(cfg, np.random.default_rng(3))
    assert realized_vol_of_path(paths.spot, cfg.dt_years).mean() == pytest.approx(0.30, rel=0.01)


def test_regime_model_visits_both_states_and_iv_follows():
    cfg = make_cfg(model="regime", prob_calm_to_stressed_per_day=0.2, prob_stressed_to_calm_per_day=0.2)
    # Paths start calm; over a year the start-up transient is negligible.
    cfg = replace(cfg, sim=replace(cfg.sim, n_paths=2_000, n_days=252))
    paths = simulate_market(cfg, np.random.default_rng(4))
    assert set(np.unique(paths.realized_vol)) == {0.15, 0.40}
    assert set(np.unique(paths.implied_vol)) == {0.17, 0.38}
    # stationary share of stressed time = p_cs / (p_cs + p_sc) = 0.5
    assert (paths.realized_vol == 0.40).mean() == pytest.approx(0.5, abs=0.03)


def test_heston_variance_mean_reverts_to_theta():
    cfg = make_cfg(model="heston", heston_v0=0.09, heston_theta=0.04, heston_kappa=5.0)
    cfg = replace(cfg, sim=replace(cfg.sim, n_days=126))
    paths = simulate_market(cfg, np.random.default_rng(5))
    v = paths.realized_vol**2
    T = cfg.n_steps * cfg.dt_years
    expected_end = 0.04 + (0.09 - 0.04) * np.exp(-5.0 * T)     # E[v_T] for the CIR process
    assert v[:, -1].mean() == pytest.approx(expected_end, rel=0.05)
    assert np.all(paths.realized_vol >= 0)


def test_shock_moves_spot_and_implied_vol():
    cfg = make_cfg(shock_day=10, shock_return=-0.10, shock_implied_vol=0.15, realized_vol=1e-9, drift=0.0)
    paths = simulate_market(cfg, np.random.default_rng(6))
    k = 10 * cfg.sim.steps_per_day
    assert paths.spot[0, k + 1] / paths.spot[0, k] == pytest.approx(0.90, rel=1e-6)
    assert paths.implied_vol[0, k] == pytest.approx(0.20)
    assert paths.implied_vol[0, k + 1] == pytest.approx(0.35)
