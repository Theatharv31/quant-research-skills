# Use case 22: From meta-label probabilities to positions, and a limit price the book gets wrong

**Skill:** [`bet-sizing`](../skills/bet-sizing/SKILL.md)
**Input:** [`examples/bet-sizing.json`](../examples/bet-sizing.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A primary model issued 240 long or short signals over 3,000 bars. Each signal's bet lasts 5 to 40 bars, until the first barrier is touched. A meta-labelling model gives each signal a probability of being right, from 0.5 to 0.95 (mean 0.65). The researcher wants to turn these into positions. The data is synthetic.

The researcher wants four things:
- a size for each signal;
- one position at each time, when bets overlap;
- sizes from the signals' timing alone, as a check;
- a limit price for a short entry, using the book's own example mirrored.

## Ask Claude

> Use bet-sizing: size these signals, combine the overlapping bets, and give me the limit price for the short order.

```text
python3 -I skills/bet-sizing/scripts/bet_size.py < examples/bet-sizing.json
```

## What the helper reports

- **Sizes (AFML 10.3, times the primary side):**
  - p = 0.576 gives 0.12, p = 0.822 gives 0.60, p = 0.880 gives 0.76 (on a short signal, −0.76);
  - mean absolute size 0.28, against 0.15 for half Kelly;
  - 2.9% of bets are at 0.9 of full size or more.
- **Active bets (10.4–10.5), step 0.1:** 454 change points, with at most 7 bets active at once and no position 25% of the time.

  | | Averaged, step 0.1 | Latest bet overrides |
  |---|---:|---:|
  | Total size traded | 77.8 | 126.5 |
  | Position changes | 347 | 305 |

- **Concurrency (10.2):** at most 6 long and 4 short bets at once. Mean absolute size 0.24 with the budget rule and 0.47 with the mixture rule.
- **Dynamic (10.6):** forecast 85, price 100, calibrated to size 0.95 at a divergence of 10 (w = 10.80). The target is −97, a sell of 97 units with limit price **87.634**.
- **Warnings:**
  - the sizes assume calibrated probabilities;
  - the budget and mixture sizes use the whole sample, so they look ahead in a backtest.

## How to read it

- **Check calibration first.** The sizes are only as good as the probabilities. If the meta-model is overconfident, these sizes are too large. In the skill's simulation, probabilities three times too confident turned a growing strategy into a losing one under full Kelly and under the book's rule, while half Kelly still grew. Check a reliability table on out-of-sample folds before trading these sizes.
- **Averaging cut the traded size by 39%, but not the number of trades.** With only a few bets overlapping, each start or end moves the average past a 0.1 step. If costs are per trade, try a coarser step and compare the net result.
- **Budget vs mixture:** both use the whole sample (the largest count; the fitted mixture). Before backtesting them, recompute them from past data only.
- **The limit price.** The book's Snippet 10.4 is correct for this example's long version (limit 112.3657 for a buy of 97 units). For this short, the same code returns **−80.86**, a negative price. The correct limit, the average over the 97 units of the price at which each unit's size is reached, is 87.634, the mirror image of 112.366.

**Conclusion to report:** "Signals are sized by the book's probability rule times the primary side (mean size 0.28 of maximum). We averaged the active bets with a 0.1 step, which cut the traded size by 39% against overriding each bet with the next. The meta-model's calibration was checked out of sample before sizing. Limit prices use the corrected rule for buys and sells, not the book's Snippet 10.4, which is wrong for sell orders."
