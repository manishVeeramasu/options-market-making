"""Event loop: price -> hedge -> quote -> fill -> move -> carry -> attribute -> settle."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from attribution import COMPONENTS, attribute_options
from config import CONTRACT_MULTIPLIER, Config
from hedging import execution_cost, hedge_due, hedge_order
from market import MarketPaths, simulate_market
from market_maker import QuoteEngine
from order_flow import generate_fills
from portfolio import Portfolio
from pricing import bsm_greeks_phi, bsm_price_phi

M = CONTRACT_MULTIPLIER


@dataclass
class OptionTable:
    strike: np.ndarray          # (N,)
    expiry_step: np.ndarray     # (N,) step index at which the option expires
    phi: np.ndarray             # (N,) +1 call / -1 put
    label: list[str]

    @property
    def n(self) -> int:
        return self.strike.size


def build_option_table(cfg: Config) -> OptionTable:
    strikes, steps, phis, labels = [], [], [], []
    for days in cfg.options.expiries_days:
        for pct in cfg.options.strike_pcts:
            for phi, kind in ((1, "C"), (-1, "P")):
                k = round(cfg.market.spot0 * pct, 2)
                strikes.append(k)
                steps.append(days * cfg.sim.steps_per_day)
                phis.append(phi)
                labels.append(f"{days}d {k:g}{kind}")
    return OptionTable(np.array(strikes), np.array(steps), np.array(phis, dtype=float), labels)


@dataclass
class SimulationResult:
    cfg: Config
    options: OptionTable
    market: MarketPaths
    equity: np.ndarray                         # (P, n+1)
    pnl_parts: dict[str, np.ndarray]           # each (P, n): attribution per step
    risk: dict[str, np.ndarray]                # each (P, n): portfolio Greeks after trading
    gross_contracts: np.ndarray                # (P, n)
    contracts_traded: np.ndarray               # (P,)
    informed_contracts: np.ndarray             # (P,)
    hedge_shares_traded: np.ndarray            # (P,)
    n_hedges: np.ndarray                       # (P,)
    reconciliation_error: np.ndarray           # (P, n) should be ~1e-9
    recorded: dict[str, np.ndarray] = field(default_factory=dict)  # one path, for the GIF

    @property
    def final_pnl(self) -> np.ndarray:
        return self.equity[:, -1] - self.equity[:, 0]

    def daily_pnl(self) -> np.ndarray:
        spd = self.cfg.sim.steps_per_day
        return np.diff(self.equity[:, ::spd], axis=1)

    def total_parts(self) -> dict[str, np.ndarray]:
        return {k: v.sum(axis=1) for k, v in self.pnl_parts.items()}


def _time_to_expiry(table: OptionTable, step: int, dt: float) -> np.ndarray:
    return np.maximum(table.expiry_step - step, 0) * dt


def run_simulation(cfg: Config, market: MarketPaths | None = None) -> SimulationResult:
    seed_seq = np.random.SeedSequence(cfg.sim.seed)
    market_seed, flow_seed = seed_seq.spawn(2)
    if market is None:
        market = simulate_market(cfg, np.random.default_rng(market_seed))
    flow_rng = np.random.default_rng(flow_seed)

    table = build_option_table(cfg)
    P, N, n, dt = market.n_paths, table.n, market.n_steps, market.dt_years
    dt_days = 1.0 / cfg.sim.steps_per_day
    r, q = cfg.options.rate, cfg.options.div_yield
    K, phi = table.strike[None, :], table.phi[None, :]

    book = Portfolio(P, N, cfg.sim.initial_cash)
    quoter = QuoteEngine(cfg, P)

    def value(step):
        S = market.spot[:, step][:, None]
        T = _time_to_expiry(table, step, dt)[None, :]
        iv = market.implied_vol[:, step][:, None]
        return S, T, iv

    S0, T0, iv0 = value(0)
    theo0 = bsm_price_phi(S0, K, T0, r, q, iv0, phi)
    if cfg.sim.initial_positions:
        qty = np.zeros((P, N), dtype=np.int64)
        for option_id, contracts in cfg.sim.initial_positions:
            qty[:, option_id] = contracts
        book.book_option_trades(qty, theo0)

    equity = np.empty((P, n + 1))
    equity[:, 0] = book.equity(market.spot[:, 0], theo0)
    parts = {k: np.zeros((P, n)) for k in COMPONENTS}
    risk_keys = ("delta_shares", "dollar_gamma_1pct", "vega_per_vol_pt", "theta_per_day", "rho_per_pct")
    risk = {k: np.zeros((P, n)) for k in risk_keys}
    gross = np.zeros((P, n))
    recon = np.zeros((P, n))
    traded = np.zeros(P)
    informed = np.zeros(P)
    hedge_shares = np.zeros(P)
    n_hedges = np.zeros(P)
    rp = cfg.sim.record_path
    rec = {k: np.full((n, N), np.nan) for k in ("theo", "bid", "ask")}
    rec.update({k: np.zeros((n, N)) for k in ("we_bought", "we_sold")})

    for t in range(n):
        S_t, T_t, iv_t = value(t)
        spot_t = market.spot[:, t]
        theo = bsm_price_phi(S_t, K, T_t, r, q, iv_t, phi)
        greeks = bsm_greeks_phi(S_t, K, T_t, r, q, iv_t, phi)
        vega_pt = greeks["vega"] / 100.0
        active = np.broadcast_to(T_t > 0, (P, N))

        equity_before_trades = book.equity(spot_t, theo)
        inherited = book.risk(greeks, spot_t)
        due = hedge_due(t, inherited["delta_shares"], cfg.hedge)
        shares = hedge_order(inherited["delta_shares"], due)
        cost = execution_cost(shares, spot_t, cfg.hedge)
        book.book_stock_trade(shares, spot_t, cost)
        hedge_shares += np.abs(shares)
        n_hedges += (shares != 0)

        # quote against post-hedge risk
        pre = book.risk(greeks, spot_t)
        bid, ask, bid_on, ask_on = quoter.make_quotes(
            theo=theo, delta=greeks["delta"], vega_pt=vega_pt, positions=book.positions,
            portfolio_vega=pre["vega_per_vol_pt"], portfolio_delta=pre["delta_shares"],
            implied_vol=market.implied_vol[:, t], active=active)

        S_n, T_n, iv_n = value(t + 1)
        theo_next = bsm_price_phi(S_n, K, T_n, r, q, iv_n, phi)

        fills = generate_fills(bid=bid, ask=ask, theo=theo, vega_per_vol_point=vega_pt,
                               bid_active=bid_on, ask_active=ask_on, theo_next=theo_next,
                               flow=cfg.flow, dt_days=dt_days, rng=flow_rng)
        lim = cfg.limits.max_contracts_per_option
        we_buy = np.minimum(fills.customer_sells, np.maximum(lim - book.positions, 0))
        we_sell = np.minimum(fills.customer_buys, np.maximum(lim + book.positions, 0))
        book.book_option_trades(we_buy, bid)
        book.book_option_trades(-we_sell, ask)
        spread = M * np.sum(we_buy * (theo - bid) + we_sell * (ask - theo), axis=1)
        traded += np.sum(we_buy + we_sell, axis=1)
        informed += np.sum(np.minimum(fills.informed_sells, we_buy)
                           + np.minimum(fills.informed_buys, we_sell), axis=1)

        if not np.allclose(book.equity(spot_t, theo) - equity_before_trades, spread - cost, atol=1e-6):
            raise RuntimeError("trade booking does not reconcile with spread capture")

        final = book.risk(greeks, spot_t)
        for k in risk_keys:
            risk[k][:, t] = final[k]
        gross[:, t] = book.gross_contracts()

        d_spot = market.spot[:, t + 1] - spot_t
        d_vol = market.implied_vol[:, t + 1] - market.implied_vol[:, t]
        opt = attribute_options(positions=book.positions, greeks=greeks, d_spot=d_spot, d_vol=d_vol,
                                dt_years=dt, theo_start=theo, theo_end=theo_next)
        parts["spread_capture"][:, t] = spread
        parts["hedge_costs"][:, t] = -cost
        parts["stock_delta"][:, t] = book.shares * d_spot
        carry = book.cash * np.expm1(r * dt) + book.shares * spot_t * q * dt
        book.cash += carry
        parts["carry"][:, t] = carry
        for k in ("option_delta", "gamma", "theta", "vega", "residual"):
            parts[k][:, t] = opt[k]

        expired = (table.expiry_step == t + 1)
        if expired.any():
            book.settle_expired(expired, theo_next)        # at T=0 theo is the payoff
        equity[:, t + 1] = book.equity(market.spot[:, t + 1], theo_next)

        explained = sum(parts[k][:, t] for k in COMPONENTS)
        recon[:, t] = (equity[:, t + 1] - equity[:, t]) - explained

        quoter.update_realized_vol(np.log(market.spot[:, t + 1] / spot_t))

        rec["theo"][t], rec["bid"][t], rec["ask"][t] = theo[rp], np.where(bid_on[rp], bid[rp], np.nan), \
            np.where(ask_on[rp], ask[rp], np.nan)
        rec["we_bought"][t], rec["we_sold"][t] = we_buy[rp], we_sell[rp]

    rec["spot"] = market.spot[rp]
    return SimulationResult(cfg=cfg, options=table, market=market, equity=equity, pnl_parts=parts,
                            risk=risk, gross_contracts=gross, contracts_traded=traded,
                            informed_contracts=informed, hedge_shares_traded=hedge_shares,
                            n_hedges=n_hedges, reconciliation_error=recon, recorded=rec)
