"""Charts and the quote animation, generated from simulator output."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
STRATEGY_COLOR = dict(zip(("fixed", "inventory", "volatility", "combined"), SERIES))
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SIM_NOTE = "Simulated data (model output, not market history)"


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "legend.frameon": False, "lines.linewidth": 2.0, "figure.dpi": 110,
    })


def _finish(fig, path: Path, note: str = SIM_NOTE) -> None:
    fig.text(0.01, 0.005, note, fontsize=8, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _dollars(ax, axis="y"):
    def f(v, _):
        if abs(v) >= 10_000:
            return f"${v/1000:,.0f}k"
        if abs(v) >= 1000:
            return f"${v/1000:,.1f}k"
        return f"${v:,.0f}"
    fmt = matplotlib.ticker.FuncFormatter(f)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def cumulative_pnl_by_strategy(results: dict, path: Path, title: str) -> None:
    """Mean cumulative P&L with a 5-95% band across paths, one line per strategy."""
    _style()
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, res in results.items():
        spd = res.cfg.sim.steps_per_day
        days = np.arange(res.equity.shape[1]) / spd
        eq = res.equity - res.equity[:, :1]
        c = STRATEGY_COLOR.get(name, SERIES[len(ax.lines) % 8])
        if name in ("fixed", "inventory"):
            ax.fill_between(days, np.percentile(eq, 5, axis=0), np.percentile(eq, 95, axis=0), color=c,
                            alpha=0.12, lw=0)
        ax.plot(days, eq.mean(axis=0), color=c, label=f"{name}  (end ${eq[:, -1].mean()/1000:,.1f}k ± {eq[:, -1].std()/1000:,.1f}k)")
    ax.set(title=title, xlabel="Trading day", ylabel="Cumulative P&L (mean; 5–95% band for fixed & inventory)")
    _dollars(ax)
    ax.legend(loc="upper left")
    _finish(fig, path)


def pnl_distributions(groups: dict[str, np.ndarray], path: Path, title: str) -> None:
    """Overlaid histograms of final P&L, with mean and 5% quantile marked."""
    _style()
    fig, ax = plt.subplots(figsize=(9, 5))
    all_x = np.concatenate(list(groups.values()))
    bins = np.linspace(np.percentile(all_x, 0.5), np.percentile(all_x, 99.5), 70)
    for i, (name, x) in enumerate(groups.items()):
        c = SERIES[i]
        ax.hist(x, bins=bins, color=c, alpha=0.45, label=f"{name}: mean ${x.mean()/1000:,.1f}k, "
                f"std ${x.std()/1000:,.1f}k, 5% q ${np.percentile(x, 5)/1000:,.1f}k")
        ax.axvline(np.percentile(x, 5), color=c, lw=1.2, ls="--")
    ax.set(title=title, xlabel="Final P&L per path (dashed = 5% quantile)", ylabel="Number of paths")
    _dollars(ax, "x")
    ax.legend(loc="upper left", fontsize=9)
    _finish(fig, path)


def greeks_over_time(res, path: Path, path_index: int = 0) -> None:
    """Portfolio Greeks for one simulated path: four small multiples, one measure each."""
    _style()
    spd = res.cfg.sim.steps_per_day
    days = np.arange(res.risk["delta_shares"].shape[1]) / spd
    panels = [("delta_shares", "Net delta (shares)"), ("vega_per_vol_pt", "Vega ($ per vol point)"),
              ("dollar_gamma_1pct", "Gamma ($ P&L for a 1% move)"), ("theta_per_day", "Theta ($ per day)")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
    for ax, (key, label) in zip(axes.ravel(), panels):
        ax.plot(days, res.risk[key][path_index], color=SERIES[0], lw=1.4)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(label, fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("Trading day")
    fig.suptitle(f"Portfolio Greeks over time: {res.cfg.quoting.strategy} strategy, one path", fontweight="bold", color=INK)
    _finish(fig, path)


def inventory_over_time(results: dict, path: Path) -> None:
    """Mean absolute vega and gross contracts over time, per strategy (two panels, one scale each)."""
    _style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, res in results.items():
        spd = res.cfg.sim.steps_per_day
        days = np.arange(res.gross_contracts.shape[1]) / spd
        c = STRATEGY_COLOR[name]
        a1.plot(days, np.abs(res.risk["vega_per_vol_pt"]).mean(axis=0), color=c, label=name, lw=1.6)
        a2.plot(days, res.gross_contracts.mean(axis=0), color=c, label=name, lw=1.6)
    a1.set(title="Mean |net vega| ($ per vol point)", xlabel="Trading day")
    a2.set(title="Mean gross option inventory (contracts)", xlabel="Trading day")
    a1.legend()
    fig.suptitle("Inventory exposure: fixed vs inventory-skewed quoting (regime market)", fontweight="bold", color=INK)
    _finish(fig, path)


def attribution_bars(parts_by_scenario: dict[str, dict[str, float]], path: Path) -> None:
    """Mean P&L by component; one bar group per component, one bar per scenario."""
    _style()
    comps = ["spread_capture", "option_delta", "stock_delta", "gamma", "theta", "vega", "carry",
             "hedge_costs", "residual"]
    labels = ["Spread\ncapture", "Option\ndelta", "Stock\n(hedge)", "Gamma", "Theta", "Vega", "Carry",
              "Hedge\ncosts", "Residual"]
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.8 / len(parts_by_scenario)
    x = np.arange(len(comps))
    for i, (name, parts) in enumerate(parts_by_scenario.items()):
        vals = [parts[f"attr_{c}"] for c in comps]
        ax.bar(x + (i - (len(parts_by_scenario) - 1) / 2) * width, vals, width * 0.92, color=SERIES[i], label=name)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, labels)
    ax.set(title="P&L attribution (mean per 42-day path). Components sum exactly to total P&L",
           ylabel="Mean P&L contribution")
    _dollars(ax)
    ax.legend()
    _finish(fig, path)


def sensitivity_panels(spread: pd.DataFrame, informed: pd.DataFrame, hedge_err: pd.DataFrame,
                       hedge_freq: pd.DataFrame, path: Path) -> None:
    """Four experiment results as small multiples (each panel has its own single y-axis)."""
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    a = axes[0, 0]
    a.errorbar(spread.half_spread_vp, spread.mean_pnl, yerr=[spread.mean_pnl - spread.ci95_low,
               spread.ci95_high - spread.mean_pnl], color=SERIES[0], marker="o", ms=6, capsize=3)
    a.set(title="Mean P&L vs half-spread (95% CI)", xlabel="Half-spread (vol points)")
    _dollars(a)
    a = axes[0, 1]
    for i, h in enumerate(sorted(informed.half_spread_vp.unique())):
        d = informed[informed.half_spread_vp == h]
        a.plot(d.informed_rate, d.mean_pnl, color=SERIES[i], marker="o", ms=6, label=f"half-spread {h:g} vp")
    a.axhline(0, color=INK2, lw=0.8)
    a.set(title="Adverse selection: mean P&L vs informed flow", xlabel="Informed orders per option per day")
    a.legend()
    _dollars(a)
    a = axes[1, 0]
    a.plot(hedge_err.interval_steps, hedge_err.std_ratio, color=SERIES[0], marker="o", ms=6, label="simulated")
    a.plot(hedge_err.interval_steps, hedge_err.sqrt_k_theory, color=SERIES[1], ls="--", label="theory √k")
    a.set(title="Discrete hedging error: std relative to hedging every step",
          xlabel="Steps between hedges (13 = once a day)", xscale="log")
    a.legend()
    a = axes[1, 1]
    d = hedge_freq[hedge_freq.policy != "never"]
    a.scatter(-d.attr_hedge_costs, d.std_pnl, color=SERIES[0], s=40, zorder=3)
    for j, (_, row) in enumerate(d.sort_values("attr_hedge_costs").iterrows()):
        a.annotate(row.policy, (-row.attr_hedge_costs, row.std_pnl), fontsize=8, color=INK2,
                   xytext=(-60 if j % 2 else 4, 8 if j % 2 else -12), textcoords="offset points")
    a.set(title="Hedging frontier: cost vs risk", xlabel="Mean hedging cost per path", ylabel="Std of P&L")
    _dollars(a)
    _dollars(a, "x")
    fig.suptitle("Strategy sensitivity analysis", fontweight="bold", color=INK)
    _finish(fig, path)


def quote_animation(res, option_index: int, path: Path, window: int = 65, frames: int = 150,
                    fps: int = 8) -> None:
    """GIF of theo, bid/ask and our fills for one option on one path (actual simulator output)."""
    _style()
    rec = res.recorded
    theo, bid, ask = rec["theo"][:, option_index], rec["bid"][:, option_index], rec["ask"][:, option_index]
    bought, sold = rec["we_bought"][:, option_index], rec["we_sold"][:, option_index]
    n = theo.size
    spd = res.cfg.sim.steps_per_day
    label = res.options.label[option_index]
    ends = np.linspace(window, n, frames).astype(int)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 1]},
                                  dpi=90)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.83, bottom=0.11, hspace=0.35)
    fig.suptitle(f"Market making the {label}: {res.cfg.quoting.strategy} quotes (simulated)",
                 fontsize=11, fontweight="bold", color=INK)

    def draw(i):
        e = ends[i]
        s = max(0, e - window)
        t = np.arange(s, e) / spd
        ax.clear(), ax2.clear()
        ax.fill_between(t, bid[s:e], ask[s:e], color=SERIES[0], alpha=0.18, lw=0, step="post", label="our bid–ask")
        ax.step(t, theo[s:e], where="post", color=INK, lw=1.3, label="theoretical value (BSM)")
        b, so = bought[s:e] > 0, sold[s:e] > 0
        ax.scatter(t[b], bid[s:e][b], marker="^", s=50, color=SERIES[2], zorder=3, label="we buy at bid")
        ax.scatter(t[so], ask[s:e][so], marker="v", s=50, color=SERIES[1], zorder=3, label="we sell at ask")
        ax.set_ylabel("Option price ($)")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, ncol=4, handletextpad=0.4)
        ax2.plot(t, rec["spot"][s:e], color=SERIES[6], lw=1.2)
        ax2.set_ylabel("Spot ($)")
        ax2.set_xlabel("Trading day")
        cum = res.equity[res.cfg.sim.record_path, e] - res.equity[res.cfg.sim.record_path, 0]
        ax2.set_title(f"Cumulative book P&L on this path (all options): ${cum:,.0f}", fontsize=9, color=INK2)

    anim = FuncAnimation(fig, draw, frames=frames)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
