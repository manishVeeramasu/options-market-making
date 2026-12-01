"""Simulation parameters. The simulator uses a 252-trading-day year throughout."""

from __future__ import annotations

from dataclasses import dataclass, field

TRADING_DAYS_PER_YEAR = 252
CONTRACT_MULTIPLIER = 100


@dataclass(frozen=True)
class MarketConfig:
    """How the underlying moves: the physical (real-world) measure P."""
    spot0: float = 100.0
    drift: float = 0.08                    # mu: real-world expected return per year
    realized_vol: float = 0.20             # sigma used to generate prices (gbm)
    model: str = "gbm"
    # regime switching
    calm_vol: float = 0.15
    stressed_vol: float = 0.40
    prob_calm_to_stressed_per_day: float = 0.02
    prob_stressed_to_calm_per_day: float = 0.10
    calm_implied_vol: float = 0.17
    stressed_implied_vol: float = 0.38
    heston_v0: float = 0.04
    heston_kappa: float = 3.0
    heston_theta: float = 0.04
    heston_xi: float = 0.6
    heston_rho: float = -0.7
    shock_day: float | None = None
    shock_return: float = -0.10
    shock_implied_vol: float = 0.15        # additive, e.g. +15 vol points
    shock_realized_vol_multiplier: float = 2.0


@dataclass(frozen=True)
class OptionsConfig:
    """The listed options the market maker quotes (calls and puts on every strike/expiry)."""
    strike_pcts: tuple[float, ...] = (0.90, 0.95, 1.00, 1.05, 1.10)
    expiries_days: tuple[int, ...] = (21, 63)
    implied_vol: float = 0.20
    rate: float = 0.04
    div_yield: float = 0.01


@dataclass(frozen=True)
class OrderFlowConfig:
    """Customer orders. Uninformed arrivals per option and side follow a Poisson process with
    intensity lambda(delta) = base_rate * exp(-decay * delta), delta = quote distance from theo
    in VOL POINTS (so the same rule makes sense for cheap and expensive options).
    """
    base_rate_per_day: float = 6.0
    decay_per_vol_point: float = 1.2       # k: how fast flow dies as quotes widen
    informed_rate_per_day: float = 1.0
    min_size: int = 1
    max_size: int = 10                     # contracts, uniform integer


@dataclass(frozen=True)
class QuotingConfig:
    """Market-maker quoting strategy."""
    strategy: str = "fixed"
    half_spread_vol_points: float = 1.0
    inventory_skew: float = 1.0
    delta_skew: float = 0.0
    vol_ewma_lambda: float = 0.97
    vol_spread_floor: float = 0.5          # spread multiplier clipped to [floor, cap]
    vol_spread_cap: float = 3.0
    tick_size: float = 0.01


@dataclass(frozen=True)
class RiskLimits:
    max_contracts_per_option: int = 200
    max_abs_vega_per_vol_point: float = 2_000.0   # $ P&L per 1 vol point move
    max_abs_delta_shares: float = 5_000.0          # used for the delta skew normalisation


@dataclass(frozen=True)
class HedgeConfig:
    """mode: "none" | "periodic" (every interval_steps) | "threshold" (when |delta| > band)."""
    mode: str = "periodic"
    interval_steps: int = 1
    band_shares: float = 500.0
    commission_per_share: float = 0.005
    slippage_bps: float = 1.0              # paid on top of mid when trading stock


@dataclass(frozen=True)
class SimulationConfig:
    n_paths: int = 500
    n_days: int = 42
    steps_per_day: int = 13                # 30-minute steps over a 6.5h session
    seed: int = 20261128
    initial_cash: float = 0.0
    initial_positions: tuple[tuple[int, int], ...] = ()
    record_path: int = 0


@dataclass(frozen=True)
class Config:
    market: MarketConfig = field(default_factory=MarketConfig)
    options: OptionsConfig = field(default_factory=OptionsConfig)
    flow: OrderFlowConfig = field(default_factory=OrderFlowConfig)
    quoting: QuotingConfig = field(default_factory=QuotingConfig)
    limits: RiskLimits = field(default_factory=RiskLimits)
    hedge: HedgeConfig = field(default_factory=HedgeConfig)
    sim: SimulationConfig = field(default_factory=SimulationConfig)

    @property
    def dt_years(self) -> float:
        return 1.0 / (TRADING_DAYS_PER_YEAR * self.sim.steps_per_day)

    @property
    def n_steps(self) -> int:
        return self.sim.n_days * self.sim.steps_per_day
