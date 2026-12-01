import numpy as np
import pytest

from portfolio import Portfolio
from pricing import bsm_greeks_phi


def test_buying_option_reduces_cash_and_adds_position():
    book = Portfolio(n_paths=1, n_options=2)
    book.book_option_trades(np.array([[3, 0]]), np.array([[2.50, 1.00]]))
    assert book.cash[0] == pytest.approx(-3 * 2.50 * 100)
    assert book.positions.tolist() == [[3, 0]]


def test_selling_option_increases_cash():
    book = Portfolio(1, 1)
    book.book_option_trades(np.array([[-2]]), np.array([[4.0]]))
    assert book.cash[0] == pytest.approx(800.0) and book.positions[0, 0] == -2


def test_stock_trade_with_cost():
    book = Portfolio(1, 1)
    book.book_stock_trade(np.array([100.0]), np.array([50.0]), np.array([1.5]))
    assert book.cash[0] == pytest.approx(-5001.5) and book.shares[0] == 100
    with pytest.raises(ValueError):
        book.book_stock_trade(np.array([1.0]), np.array([50.0]), np.array([-1.0]))


def test_round_trip_at_theo_is_pnl_neutral():
    """Buy and sell the same option at theo: equity unchanged; buy at 1.90 when theo is 2.00: +$10/contract."""
    book = Portfolio(1, 1)
    theo = np.array([[2.0]])
    start = book.equity(np.array([100.0]), theo)[0]
    book.book_option_trades(np.array([[5]]), theo)
    book.book_option_trades(np.array([[-5]]), theo)
    assert book.equity(np.array([100.0]), theo)[0] == pytest.approx(start)
    book.book_option_trades(np.array([[1]]), np.array([[1.90]]))
    assert book.equity(np.array([100.0]), theo)[0] - start == pytest.approx(10.0)


def test_expiry_settlement_converts_to_cash_without_changing_equity():
    book = Portfolio(1, 2)
    book.book_option_trades(np.array([[2, -1]]), np.array([[1.0, 1.0]]))
    payoff = np.array([[5.0, 3.0]])                  # intrinsic values at expiry
    before = book.equity(np.array([100.0]), payoff)[0]
    proceeds = book.settle_expired(np.array([True, True]), payoff)
    assert proceeds[0] == pytest.approx(100 * (2 * 5.0 - 1 * 3.0))
    assert book.positions.sum() == 0
    assert book.equity(np.array([100.0]), payoff)[0] == pytest.approx(before)


def test_portfolio_delta_and_units():
    """Long 10 ATM calls (delta ~0.56) and short 560 shares -> roughly delta-neutral."""
    book = Portfolio(1, 1)
    g = bsm_greeks_phi(np.array([[100.0]]), 100.0, 0.25, 0.05, 0.01, 0.2, 1.0)
    book.book_option_trades(np.array([[10]]), np.array([[4.47]]))
    book.book_stock_trade(np.array([-round(1000 * g["delta"][0, 0])]), np.array([100.0]), np.array([0.0]))
    risk = book.risk(g, np.array([100.0]))
    assert abs(risk["delta_shares"][0]) < 0.5
    assert risk["vega_per_vol_pt"][0] == pytest.approx(10 * 100 * g["vega"][0, 0] / 100)
    assert risk["theta_per_day"][0] < 0                     # long options decay
