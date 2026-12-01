"""CLI: python main.py {demo,experiments,figures,all} [--paths N]"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import visualizations as viz
from analytics import result_summary
from config import Config
from experiments import _base, _with, run_all
from simulation import run_simulation

RESULTS = Path(__file__).resolve().parent / "results"


def demo(n_paths: int) -> None:
    res = run_simulation(_base(n_paths))
    for k, v in result_summary(res).items():
        print(f"{k:>28}: {v:,.2f}")


def figures(n_paths: int) -> None:
    out = RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    base = _base(n_paths)
    regime = _with(base, market={"model": "regime"})
    strategies = {s: run_simulation(_with(regime, quoting={"strategy": s}))
                  for s in ("fixed", "inventory", "volatility", "combined")}
    viz.cumulative_pnl_by_strategy(strategies, out / "cumulative_pnl_strategies.png",
                                   "Cumulative P&L by quoting strategy (regime-switching vol market)")
    viz.inventory_over_time({k: strategies[k] for k in ("fixed", "inventory")}, out / "inventory_exposure.png")
    viz.greeks_over_time(strategies["combined"], out / "portfolio_greeks.png")

    hedged = run_simulation(base)
    unhedged = run_simulation(_with(base, hedge={"mode": "none"}))
    viz.pnl_distributions({"delta-hedged every step": hedged.final_pnl, "unhedged": unhedged.final_pnl},
                          out / "hedged_vs_unhedged.png", "Hedged vs unhedged market making: final P&L distribution")
    viz.pnl_distributions({"fixed spread": strategies["fixed"].final_pnl,
                           "inventory-skewed": strategies["inventory"].final_pnl},
                          out / "pnl_distribution_strategies.png",
                          "Monte Carlo P&L distribution, regime market (same paths for both)")
    shock = run_simulation(_with(base, market={"shock_day": 20.0, "shock_return": -0.10, "shock_implied_vol": 0.15}))
    viz.attribution_bars({"baseline": result_summary(hedged), "regime market": result_summary(strategies["fixed"]),
                          "crash day 20 (−10%, +15 vp)": result_summary(shock)}, out / "pnl_attribution.png")

    exp = {name: pd.read_csv(RESULTS / f"{name}.csv") for name in
           ("02_spread_width", "08_informed_flow", "05_discrete_hedging_error", "04_hedging_frequency")}
    viz.sensitivity_panels(exp["02_spread_width"], exp["08_informed_flow"], exp["05_discrete_hedging_error"],
                           exp["04_hedging_frequency"], out / "sensitivity_analysis.png")
    viz.quote_animation(strategies["inventory"], option_index=14, path=out / "market_making.gif")
    print(f"figures written to {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("demo", "experiments", "figures", "all"))
    p.add_argument("--paths", type=int, default=500)
    a = p.parse_args()
    if a.command == "demo":
        demo(a.paths)
    if a.command in ("experiments", "all"):
        run_all(RESULTS, n_paths=a.paths)
        print(f"experiment tables written to {RESULTS}")
    if a.command in ("figures", "all"):
        figures(a.paths)


if __name__ == "__main__":
    main()
