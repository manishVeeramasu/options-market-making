import numpy as np
import pytest

from analytics import max_drawdown, mean_ci, paired_comparison, summarize


def test_max_drawdown_known_curve():
    eq = np.array([[0, 10, 4, 12, 3, 8]], dtype=float)
    assert max_drawdown(eq)[0] == 9.0          # peak 12 -> trough 3


def test_mean_ci_covers_true_mean_about_95_percent():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(2000):
        _, lo, hi = mean_ci(rng.normal(1.0, 2.0, 30))
        hits += lo <= 1.0 <= hi
    assert hits / 2000 == pytest.approx(0.95, abs=0.015)


def test_paired_comparison_beats_unpaired_under_common_noise():
    rng = np.random.default_rng(1)
    luck = rng.normal(0, 100, 500)                 # shared path luck
    a = luck + 2.0 + rng.normal(0, 1, 500)
    b = luck + rng.normal(0, 1, 500)
    out = paired_comparison(a, b)
    assert out["mean_diff"] == pytest.approx(2.0, abs=0.2)
    assert out["se_paired"] < out["se_unpaired"] / 20
    assert out["p_value"] < 1e-10


def test_summarize_fields_and_sharpe_sign():
    rng = np.random.default_rng(2)
    daily = rng.normal(10, 50, (200, 20))
    equity = np.concatenate([np.zeros((200, 1)), np.cumsum(daily, axis=1)], axis=1)
    s = summarize(equity[:, -1], daily, equity)
    assert s["sharpe_annualised"] == pytest.approx(10 / 50 * np.sqrt(252), rel=0.1)
    assert s["cvar5_pnl"] <= s["p5_pnl"] <= s["median_pnl"]
