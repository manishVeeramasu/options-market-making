# Options Market-Making Simulator

Monte Carlo simulation of an options market maker. The book is 20 European options (5 strikes, 2 expiries, calls and puts) priced with Black-Scholes. The market maker quotes around theoretical value, trades against informed and uninformed customers, delta-hedges with stock, and tracks P&L by source: spread capture, delta, gamma, theta, vega, carry and costs, plus a residual. I used it to compare quoting and hedging strategies on identical simulated paths.

All results below are from simulation and depend on the model's assumptions.

![quotes and fills](results/figures/market_making.gif)

![sensitivity analysis](results/figures/sensitivity_analysis.png)

## Running it

```bash
pip install -r requirements.txt
python main.py demo          # one 500-path run, prints a summary
python main.py experiments   # writes results/*.csv and results/experiments.md (~2 min)
python main.py figures       # writes results/figures/ (~20 s)
python -m pytest
```

Seed is fixed in `config.py`, so runs are reproducible.

## How it works

Each 30-minute step:

1. Price every option with BSM (dividend yield included) and compute Greeks.
2. Hedge the delta left over from the previous step's fills (none / every k steps / threshold band). Costs are commission plus slippage.
3. Quote. The half-spread is set in vol points and converted to dollars with vega. Depending on the strategy, quotes are skewed against portfolio vega and delta (an options version of the Avellaneda-Stoikov inventory adjustment) and/or widened when recent realized vol is above implied.
4. Customers arrive. Uninformed orders follow a Poisson process with intensity A*exp(-k*delta), where delta is the quote's distance from theo in vol points. Informed traders know the next step's value and only trade when it beats our quote.
5. The market moves. Options: GBM, two-state regime switching (realized and implied vol switch together), Heston, or a one-off crash with a vol spike.
6. Accrue interest and dividends, attribute the step's P&L, and settle expiries.

The P&L components reconcile to the change in portfolio equity at every step (checked in the loop and in the tests).

| File | Contents |
|---|---|
| `pricing.py` | BSM price, analytical and finite-difference Greeks, implied vol (Brent) |
| `market.py` | price and implied-vol paths |
| `order_flow.py` | customer arrivals |
| `market_maker.py` | quoting strategies and limits |
| `hedging.py` | hedge policy and costs |
| `portfolio.py` | cash, positions, valuation, Greeks |
| `attribution.py` | Taylor-expansion P&L attribution |
| `simulation.py` | main loop |
| `analytics.py` | statistics (CIs, paired comparisons, tail risk, drawdown) |
| `experiments.py` | experiments |
| `visualizations.py` | charts and animation |

## Results

500 paths of 42 trading days each. The base case is realized vol = implied vol = 20%, with informed flow at 1 order per option per day. Strategies are compared on the same paths and customer draws, using paired tests. Full tables are in `results/experiments.md`.

- Spread width: mean P&L peaks around a 1 vol point half-spread. At 4 vol points most of the remaining volume is informed and the book loses money.
- Inventory skew: in the regime-switching market, skewing on vega lowered P&L std from $24.2k to $17.3k and raised the 5th percentile from $14.6k to $24.4k. The mean fell by $1.7k (paired 95% CI -$3.2k to -$0.1k). With constant implied vol it made no material difference.
- Hedging frequency: with no flow and realized = implied, hedging error std grew with the square root of the hedge interval (7.94x at 65 steps vs sqrt(65) = 8.06). A 1,000-share band gave about the same risk as hedging every step at 37% lower cost.
- Hedged vs unhedged: similar mean, but std drops from $101k to $11k.
- Informed flow: mean P&L falls roughly linearly with informed intensity and turns negative between 2 and 4 informed orders per option per day.
- Realized vs implied vol: higher realized vol hurt mainly through informed traders rather than gamma. The vol-adjusted spread rule widened too much and did worse than a fixed spread at 40% realized vol.
- Crash (-20%, +30 vol points): the 5th percentile is -$211k, and the attribution residual is large (-$16.9k) because a second-order Taylor expansion doesn't hold for a move that size. Inventory skew did not help here.
- Sanity check: a delta-hedged long straddle earns within 10% of sum(0.5*Gamma*S^2*(realized^2 - implied^2)*dt), with the right sign either way.

## Limitations

- Dollar P&L levels depend on chosen order-flow parameters (A, k, informed rate). The comparisons between strategies are the meaningful output.
- Flat implied vol across strikes, so vega is a single number.
- Fills happen at our quote whenever a customer arrives. There's no order book and no competing market makers.
- The vega limit is checked before each step, so one step's fills can overshoot it.
- Annualized Sharpe uses pooled daily P&L and assumes independent days, which inventory makes untrue. It is reported for reference only.
