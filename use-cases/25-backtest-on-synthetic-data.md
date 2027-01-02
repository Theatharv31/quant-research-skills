# Use case 25: Exit levels for a spread trade, from 25 past trades and no backtest of the rule

**Skill:** [`backtest-on-synthetic-data`](../skills/backtest-on-synthetic-data/SKILL.md)
**Input:** [`examples/backtest-on-synthetic-data.json`](../examples/backtest-on-synthetic-data.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A mean-reversion strategy on a spread has made 25 past trades. For each, the strategy gave a forecast at entry, the level the spread should return to (from 95 to 105), and the spread was recorded for 60 steps after entry.

A new long position is entered at 100 with a forecast of 102. The researcher wants three things:
- exit levels that are not tuned to those 25 paths;
- the best stop-loss if the profit target is fixed at 3σ;
- the best rule if risk management caps the stop-loss at 4σ.

The data is synthetic: an O-U process with a half-life of 8 steps and σ = 0.4.

## Ask Claude

> Use backtest-on-synthetic-data: fit the spread from these 25 trades and give me the exits for the new position.

```text
python3 -I skills/backtest-on-synthetic-data/scripts/otr.py < examples/backtest-on-synthetic-data.json
```

The `rules` section uses the fitted φ and σ, rounded. The run used 20,000 paths and a maximum holding period of 60 steps.

## What the helper reports

- **Fit (step 1):** 1,500 transitions, φ = 0.919, σ = 0.412, half-life 8.2 steps. The true values are 0.917, 0.4 and 8. The book's printed estimator gives φ = 0.502, and a warning explains why.
- **The best rule (5a):** profit-taking at 4σ (1.65 above entry) and stop-loss at 8.5σ (3.50 below).
  - Sharpe ratio per trade 7.99 (standard error 0.11);
  - mean holding period 15 steps;
  - 99.4% of exits at the profit target, none at the stop, 0.6% at the time limit.
- **Near-optimal region:** 8 nodes within two standard errors, all with profit-taking 4σ and stop-losses from 6.5σ to 10σ. The worst node (0.5σ both ways) has a Sharpe ratio of 0.50.
- **Profit target fixed at 3σ (5b):** the best stop-loss is 8.5σ, with a Sharpe ratio of 6.77 and a mean holding period of 10.6 steps.
- **Stop-loss capped at 4σ (5c):** the best is profit-taking 4.5σ with stop-loss 4σ, a Sharpe ratio of **3.76**. 1.5% of exits hit the stop and 1.2% the time limit.

## How to read it

- **The profit target is set by the forecast.** The entry is 2.0 below the forecast, about 4.9σ. The best profit-taking of 4σ takes most of that gap without waiting for the last part, which the process closes slowly.
- **The stop-loss hardly matters to the Sharpe ratio, as long as it is wide.** Any stop from 6.5σ to 10σ is within the noise of the best, and none of them triggered in the simulation. Set it for the risk it caps if the model is wrong, not for Sharpe.
- **The 4σ cap halves the Sharpe ratio, from 7.99 to 3.76.** A tight stop closes positions that would have reverted. The cost is worth showing to whoever sets the limit. It is also the book's market-maker lesson (13.6.1): a tight stop with a wide target is the worst rule for a mean-reverting price.
- **The book's estimator.** With forecasts that differ from trade to trade, the printed formula (13.7) gives φ = 0.50, a half-life of 1 step instead of 8. Rules derived from it would take profits far too early. The helper fits (13.5) directly.
- **These numbers are the model's, not a promise.** A Sharpe ratio of 8 per trade holds only if the spread really reverts to the forecast at this speed. In the skill's experiment B, the same kind of rule earned 0.62 when the true level was not the forecast, and lost money when the forecast had the wrong sign. Check the forecasts' track record before trusting the exits.

**Conclusion to report:** "From 25 past trades we fitted an O-U process (half-life 8.2 steps, σ = 0.41). On 20,000 simulated paths, the best exits for a long entered at 100 with a forecast of 102 are a profit target 1.65 above entry (4σ) and a stop-loss 3.50 below (8.5σ). Any stop from 6.5σ to 10σ is equivalent, and the stop never triggered. Capping the stop at 4σ would cut the Sharpe ratio per trade from 8.0 to 3.8. These levels assume the forecast is right; we will recheck them if the forecasts' hit rate or the half-life changes."
