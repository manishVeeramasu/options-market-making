"""Research experiments run with common random numbers."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from analytics import paired_comparison, result_summary
from config import (Config, HedgeConfig, MarketConfig, OrderFlowConfig, QuotingConfig,
                    SimulationConfig)
from simulation import run_simulation

BASE = Config()
HEADLINE = ["mean_pnl", "ci95_low", "ci95_high", "std_pnl", "p5_pnl", "sharpe_annualised",
            "contracts_per_path", "informed_share", "mean_abs_vega_per_vol_pt"]
ATTRIB = ["attr_spread_capture", "attr_option_delta", "attr_stock_delta", "attr_gamma", "attr_theta",
          "attr_vega", "attr_carry", "attr_hedge_costs", "attr_residual"]


def _base(n_paths: int) -> Config:
    return replace(BASE, sim=replace(BASE.sim, n_paths=n_paths))


def _row(label: dict, res) -> dict:
    return {**label, **result_summary(res)}


def _with(cfg: Config, **sections) -> Config:
    """Return cfg with some sections changed, e.g. _with(cfg, quoting={'strategy': 'inventory'})."""
    return replace(cfg, **{k: replace(getattr(cfg, k), **v) for k, v in sections.items()})


def strategy_comparison(n_paths: int):
    meta = dict(
        question="Do inventory- and volatility-adaptive quotes improve on fixed-spread market making?",
        hypothesis="Inventory skew reduces vega exposure and P&L variance at little cost in mean P&L; "
                   "vol-adjusted spreads help mainly when realized vol moves (regime market).",
        independent="quoting strategy (fixed / inventory / volatility / combined); market (gbm, regime)",
        dependent="mean & std of 42-day P&L, Sharpe, mean |vega|, paired difference vs fixed",
        method="Same seed -> identical market paths and customer draws for every strategy (CRN); "
               "paired t-test of per-path P&L differences.")
    rows = []
    for market in ("gbm", "regime"):
        base = _with(_base(n_paths), market={"model": market})
        results = {s: run_simulation(_with(base, quoting={"strategy": s}))
                   for s in ("fixed", "inventory", "volatility", "combined")}
        for s, res in results.items():
            cmp_ = paired_comparison(res.final_pnl, results["fixed"].final_pnl)
            rows.append({**_row({"market": market, "strategy": s}, res),
                         "diff_vs_fixed": cmp_["mean_diff"], "diff_ci_low": cmp_["ci95_low"],
                         "diff_ci_high": cmp_["ci95_high"], "diff_p_value": cmp_["p_value"],
                         "se_paired": cmp_["se_paired"], "se_unpaired": cmp_["se_unpaired"],
                         "std_ratio_vs_fixed": res.final_pnl.std() / results["fixed"].final_pnl.std()})
    return pd.DataFrame(rows), meta


def spread_width(n_paths: int):
    meta = dict(
        question="How does quoted spread width trade off volume against edge per trade?",
        hypothesis="P&L is hump-shaped in spread: too tight gives up edge and is picked off by informed "
                   "flow; too wide kills volume.",
        independent="half-spread in vol points (fixed strategy)",
        dependent="mean P&L, contracts traded, spread capture, adverse-selection loss (option delta)",
        method="Fixed strategy, base market (realized = implied = 20%), informed flow 1/day/option.")
    rows = [_row({"half_spread_vp": h}, run_simulation(_with(_base(n_paths), quoting={"half_spread_vol_points": h})))
            for h in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)]
    return pd.DataFrame(rows), meta


def inventory_sensitivity(n_paths: int):
    meta = dict(
        question="How strongly should quotes be skewed against vega inventory?",
        hypothesis="More skew -> smaller average vega exposure and lower P&L dispersion when implied vol "
                   "moves; too much skew sacrifices spread capture.",
        independent="inventory_skew kappa (inventory strategy)",
        dependent="mean |vega|, std P&L, mean P&L, vega P&L",
        method="Regime market (implied vol jumps between 17 and 38), so vega exposure actually matters.")
    base = _with(_base(n_paths), market={"model": "regime"}, quoting={"strategy": "inventory"})
    rows = [_row({"inventory_skew": k}, run_simulation(_with(base, quoting={"inventory_skew": k})))
            for k in (0.0, 0.5, 1.0, 2.0, 4.0)]
    return pd.DataFrame(rows), meta


def hedging_frequency(n_paths: int):
    meta = dict(
        question="How does hedging frequency trade hedging cost against P&L variance?",
        hypothesis="Less frequent hedging lowers costs but raises P&L std; threshold hedging gets "
                   "most of the risk reduction at lower cost.",
        independent="hedge policy (periodic every k steps; threshold band in shares)",
        dependent="std P&L, hedge costs, mean P&L, hedges per path",
        method="Base market-making run; 13 steps = 1 trading day.")
    base = _base(n_paths)
    rows = []
    for k in (1, 2, 4, 13, 26, 65):
        rows.append(_row({"policy": f"every {k} steps"},
                         run_simulation(_with(base, hedge={"mode": "periodic", "interval_steps": k}))))
    for band in (250, 1000, 3000):
        rows.append(_row({"policy": f"band {band} sh"},
                         run_simulation(_with(base, hedge={"mode": "threshold", "band_shares": band}))))
    rows.append(_row({"policy": "never"}, run_simulation(_with(base, hedge={"mode": "none"}))))
    return pd.DataFrame(rows), meta


def discrete_hedging_error(n_paths: int):
    meta = dict(
        question="How large is the error from hedging a short straddle at discrete times (no costs)?",
        hypothesis="With realized = implied vol, mean P&L ~ 0 and the std of hedging error scales with "
                   "sqrt(time between hedges) (Derman-Kamal / Natenberg's discrete hedging discussion).",
        independent="hedge interval (steps)",
        dependent="mean and std of final P&L; std relative to hedging every step",
        method="Short 100 ATM 63-day straddles at theo, no customer flow, zero costs, 21 days, "
               "realized = implied = 20%.")
    base = Config(flow=OrderFlowConfig(base_rate_per_day=0.0, informed_rate_per_day=0.0),
                  hedge=HedgeConfig(commission_per_share=0.0, slippage_bps=0.0),
                  sim=SimulationConfig(n_paths=max(n_paths, 2000), n_days=21,
                                       initial_positions=((14, -100), (15, -100))))
    rows = []
    for k in (1, 2, 4, 13, 26, 65):
        res = run_simulation(_with(base, hedge={"mode": "periodic", "interval_steps": k}))
        rows.append({"interval_steps": k, "hedges_per_day": 13 / k, "mean_pnl": res.final_pnl.mean(),
                     "std_pnl": res.final_pnl.std(ddof=1)})
    df = pd.DataFrame(rows)
    df["std_ratio"] = df["std_pnl"] / df["std_pnl"].iloc[0]
    df["sqrt_k_theory"] = np.sqrt(df["interval_steps"])
    return df, meta


def hedged_vs_unhedged(n_paths: int):
    meta = dict(
        question="What does delta hedging buy a market maker?",
        hypothesis="Hedging leaves mean P&L roughly unchanged (minus costs) but cuts std and tail loss.",
        independent="hedge mode (every step vs never), strategy (fixed / combined)",
        dependent="mean, std, 5% quantile, CVaR, max drawdown",
        method="Base market, CRN across arms.")
    rows = []
    for s in ("fixed", "combined"):
        for mode in ("periodic", "none"):
            res = run_simulation(_with(_base(n_paths), quoting={"strategy": s}, hedge={"mode": mode}))
            rows.append(_row({"strategy": s, "hedge": "hedged" if mode == "periodic" else "unhedged"}, res))
    return pd.DataFrame(rows), meta


def realized_vs_implied(n_paths: int):
    meta = dict(
        question="How does the gap between realized and implied vol affect a market maker?",
        hypothesis="Customers are net buyers/sellers at random, so the book's gamma averages near zero "
                   "and the effect is second-order, but P&L dispersion rises with realized vol.",
        independent="realized vol (implied fixed at 20%)",
        dependent="mean P&L, gamma P&L, theta P&L, std P&L",
        method="Fixed vs combined strategies, CRN.")
    rows = []
    for rv in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        for s in ("fixed", "combined"):
            rows.append(_row({"realized_vol": rv, "strategy": s},
                             run_simulation(_with(_base(n_paths), market={"realized_vol": rv},
                                                  quoting={"strategy": s}))))
    return pd.DataFrame(rows), meta


def informed_flow(n_paths: int):
    meta = dict(
        question="How does informed order flow erode market-making profits?",
        hypothesis="Losses to informed traders grow roughly linearly in their arrival rate; wider "
                   "spreads are the defence.",
        independent="informed arrival rate per option per day; half-spread (1 vs 2 vol points)",
        dependent="mean P&L, informed share of volume, option-delta (adverse selection) P&L",
        method="Fixed strategy, CRN.")
    rows = []
    for rate in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
        for h in (1.0, 2.0):
            rows.append(_row({"informed_rate": rate, "half_spread_vp": h},
                             run_simulation(_with(_base(n_paths), flow={"informed_rate_per_day": rate},
                                                  quoting={"half_spread_vol_points": h}))))
    return pd.DataFrame(rows), meta


def transaction_costs(n_paths: int):
    meta = dict(
        question="How do stock transaction costs change the optimal hedging policy?",
        hypothesis="As slippage rises, hedging every step becomes expensive and a threshold band wins.",
        independent="slippage (bps) x policy (every step / every day / 1000-share band)",
        dependent="mean P&L, std P&L, hedge costs",
        method="Base market-making run, CRN.")
    rows = []
    for bps in (0.0, 1.0, 2.0, 5.0, 10.0):
        for label, h in (("every step", {"mode": "periodic", "interval_steps": 1}),
                         ("daily", {"mode": "periodic", "interval_steps": 13}),
                         ("band 1000", {"mode": "threshold", "band_shares": 1000})):
            rows.append(_row({"slippage_bps": bps, "policy": label},
                             run_simulation(_with(_base(n_paths), hedge={**h, "slippage_bps": bps}))))
    return pd.DataFrame(rows), meta


def volatility_regimes(n_paths: int):
    meta = dict(
        question="How do market-making results differ across volatility dynamics?",
        hypothesis="Regime switches and stochastic vol create vega P&L and fatter tails; adaptive "
                   "quoting helps most there.",
        independent="market model (gbm / regime / heston) x strategy (fixed / combined)",
        dependent="mean, std, 5% quantile, vega P&L",
        method="CRN within each market model.")
    rows = []
    for model in ("gbm", "regime", "heston"):
        for s in ("fixed", "combined"):
            rows.append(_row({"market": model, "strategy": s},
                             run_simulation(_with(_base(n_paths), market={"model": model},
                                                  quoting={"strategy": s}))))
    return pd.DataFrame(rows), meta


def extreme_moves(n_paths: int):
    meta = dict(
        question="What happens to the book in a crash-and-vol-spike scenario?",
        hypothesis="A gap down with a vol spike hurts a book that is short vega/gamma; inventory skew "
                   "limits the damage by keeping vega small.",
        independent="shock size (spot -10%/-20%, implied +15/+30 vol pts on day 20) x strategy",
        dependent="mean P&L, 5% quantile, CVaR, vega and gamma P&L",
        method="GBM with a one-off shock that decays with a 10-day half-life.")
    rows = []
    for ret, iv in ((0.0, 0.0), (-0.10, 0.15), (-0.20, 0.30)):
        for s in ("fixed", "combined"):
            m = {"shock_day": 20.0 if ret else None, "shock_return": ret, "shock_implied_vol": iv}
            rows.append(_row({"shock": f"{ret:+.0%} / +{iv*100:.0f}vp", "strategy": s},
                             run_simulation(_with(_base(n_paths), market=m, quoting={"strategy": s}))))
    return pd.DataFrame(rows), meta


EXPERIMENTS = {
    "01_strategy_comparison": strategy_comparison,
    "02_spread_width": spread_width,
    "03_inventory_sensitivity": inventory_sensitivity,
    "04_hedging_frequency": hedging_frequency,
    "05_discrete_hedging_error": discrete_hedging_error,
    "06_hedged_vs_unhedged": hedged_vs_unhedged,
    "07_realized_vs_implied": realized_vs_implied,
    "08_informed_flow": informed_flow,
    "09_transaction_costs": transaction_costs,
    "10_volatility_regimes": volatility_regimes,
    "11_extreme_moves": extreme_moves,
}


def run_all(out_dir: Path, n_paths: int = 500, only: list[str] | None = None) -> dict[str, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables, md = {}, ["# Experiment results (simulated data)\n",
                      f"Generated by `python main.py experiments` with n_paths={n_paths}, "
                      f"seed={BASE.sim.seed}. All results are SIMULATED. They describe the model, "
                      "not real markets. Dollar P&L is per 42-day run unless stated otherwise.\n"]
    for name, fn in EXPERIMENTS.items():
        if only and name not in only:
            continue
        df, meta = fn(n_paths)
        df.to_csv(out_dir / f"{name}.csv", index=False)
        tables[name] = df
        md.append(f"\n## {name}\n")
        for key in ("question", "hypothesis", "independent", "dependent", "method"):
            md.append(f"- **{key.capitalize()}:** {meta[key]}")
        label_cols = [c for c in df.columns if c not in set(HEADLINE + ATTRIB) and not c.startswith(("attr_", "ci95", "diff_", "se_"))
                      and df[c].dtype == object or c in ("half_spread_vp", "inventory_skew", "realized_vol",
                                                         "informed_rate", "slippage_bps", "interval_steps")]
        show = list(dict.fromkeys(label_cols + [c for c in df.columns if c in HEADLINE + ATTRIB + [
            "diff_vs_fixed", "diff_p_value", "std_ratio_vs_fixed", "hedges_per_day", "std_ratio",
            "sqrt_k_theory", "cvar5_pnl", "median_max_drawdown", "hedges_per_path"]]))
        md.append("\n" + df[show].round(3).to_markdown(index=False) + "\n")
    (out_dir / "experiments.md").write_text("\n".join(md))
    return tables
