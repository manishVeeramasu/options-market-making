"""P&L statistics: confidence intervals, paired comparisons, tail risk, drawdown, Sharpe."""

from __future__ import annotations

import numpy as np
from scipy import stats

TRADING_DAYS = 252


def max_drawdown(equity: np.ndarray) -> np.ndarray:
    """Largest peak-to-trough fall of each equity curve (positive dollars). equity: (P, T)."""
    running_peak = np.maximum.accumulate(equity, axis=1)
    return np.max(running_peak - equity, axis=1)


def mean_ci(x: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Mean and a t-based confidence interval across independent observations."""
    x = np.asarray(x, dtype=float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(x.size)
    half = stats.t.ppf(0.5 + level / 2, df=x.size - 1) * se
    return float(m), float(m - half), float(m + half)


def summarize(final_pnl: np.ndarray, daily_pnl: np.ndarray, equity: np.ndarray) -> dict[str, float]:
    m, lo, hi = mean_ci(final_pnl)
    var5 = np.percentile(final_pnl, 5)
    pooled = daily_pnl.ravel()
    sharpe = pooled.mean() / pooled.std(ddof=1) * np.sqrt(TRADING_DAYS) if pooled.std() > 0 else np.nan
    return {
        "mean_pnl": m, "ci95_low": lo, "ci95_high": hi,
        "median_pnl": float(np.median(final_pnl)),
        "std_pnl": float(final_pnl.std(ddof=1)),
        "p5_pnl": float(var5),                                       # 5% quantile ("VaR" level)
        "cvar5_pnl": float(final_pnl[final_pnl <= var5].mean()),    # mean of the worst 5%
        "prob_loss": float((final_pnl < 0).mean()),
        "sharpe_annualised": float(sharpe),
        "median_max_drawdown": float(np.median(max_drawdown(equity))),
    }


def paired_comparison(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Compare strategy A with B on matched paths (A - B)."""
    d = np.asarray(a) - np.asarray(b)
    m, lo, hi = mean_ci(d)
    se_paired = d.std(ddof=1) / np.sqrt(d.size)
    se_unpaired = np.sqrt(np.var(a, ddof=1) / a.size + np.var(b, ddof=1) / b.size)
    t_res = stats.ttest_rel(a, b)
    try:
        wilcoxon_p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        wilcoxon_p = float("nan")
    return {"mean_diff": m, "ci95_low": lo, "ci95_high": hi, "t_stat": float(t_res.statistic),
            "p_value": float(t_res.pvalue), "wilcoxon_p": wilcoxon_p,
            "se_paired": float(se_paired), "se_unpaired": float(se_unpaired),
            "share_paths_A_better": float((d > 0).mean())}


def execution_stats(contracts_traded, informed_contracts, n_hedges, hedge_shares) -> dict[str, float]:
    traded = np.asarray(contracts_traded, dtype=float)
    return {
        "contracts_per_path": float(traded.mean()),
        "informed_share": float(np.sum(informed_contracts) / max(np.sum(traded), 1)),
        "hedges_per_path": float(np.mean(n_hedges)),
        "hedge_shares_per_path": float(np.mean(hedge_shares)),
    }


def result_summary(res) -> dict[str, float]:
    """All headline statistics for one SimulationResult."""
    out = summarize(res.final_pnl, res.daily_pnl(), res.equity)
    out.update(execution_stats(res.contracts_traded, res.informed_contracts, res.n_hedges,
                               res.hedge_shares_traded))
    for k, v in res.total_parts().items():
        out[f"attr_{k}"] = float(v.mean())
    out["mean_abs_vega_per_vol_pt"] = float(np.abs(res.risk["vega_per_vol_pt"]).mean())
    out["mean_abs_delta_shares"] = float(np.abs(res.risk["delta_shares"]).mean())
    out["max_abs_vega_per_vol_pt"] = float(np.abs(res.risk["vega_per_vol_pt"]).max())
    return out
