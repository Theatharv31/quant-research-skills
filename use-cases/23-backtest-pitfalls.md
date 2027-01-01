# Use case 23: The best of 48 backtests, ten good days, and eight open problems

**Skill:** [`backtest-pitfalls`](../skills/backtest-pitfalls/SKILL.md)
**Input:** [`examples/backtest-pitfalls.json`](../examples/backtest-pitfalls.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A researcher backtested a trend rule on 12 instruments over 5 years of daily returns (1,260 days). Over several weeks they ran 48 variants, changing the rule after looking at most results, and kept the best one, on instrument I07. It has an annualised Sharpe ratio of 0.67. The data is synthetic: every variant is noise, and the kept one is the best because of ten days with a 5% gain added.

They logged every run and answered the review questions as well as they could.

## Ask Claude

> Use backtest-pitfalls: review this backtest before I show it to the team.

```text
python3 -I skills/backtest-pitfalls/scripts/pitfalls.py < examples/backtest-pitfalls.json
```

## What the helper reports

- **Review:** 8 problems, 7 checks not done, 6 passed.
  - The problems: no hypothesis written before the backtest, funding costs not modelled, no risk metrics, a model built for one instrument, research not finished before backtesting, no scenarios, changes made after seeing backtests, and selection by one path instead of PBO.
  - `run_next`: point-in-time-audit, claim-to-test, backtest-pitfalls, cost-and-turnover, return-robustness, ensemble-methods, purged-cross-validation, selection-bias-check.
- **Trials:**

  | | |
  |---|---|
  | Trials logged | 48 |
  | Made after looking at a backtest | 32 |
  | Selected (v31) Sharpe ratio | 0.0421 per day (0.67 annualised), rank 1 of 48 |
  | Best of 48 expected with no skill | 0.0623 per day (0.99 annualised) |

  The helper also writes the hand-off input for selection-bias-check.
- **PnL:**
  - removing the best 13 of 1,260 days (1.0%) takes the total to zero;
  - without the best 1% of days the Sharpe ratio is −0.001, and without the best 5% it is −0.09.
- **By instrument:** I07 makes 36% of the rule's total across the 12 instruments. The total without it is still positive (1.06).
- **Warnings:**
  - checks not answered;
  - the Sharpe ratio is not above the best of 48 with no skill;
  - 32 trials made after looking at a backtest;
  - one instrument of 12;
  - 13 days carry the total.

The hand-off, passed to `selection-bias-check`:

```text
python3 -I skills/selection-bias-check/scripts/selection.py
```

It reports a **Deflated Sharpe Ratio of 0.23** (the probability that the true Sharpe ratio is above what the best of 48 with no skill would show). The Probabilistic Sharpe Ratio against zero is 0.93, and the minimum track record length at 95% is 1,490 days, against the 1,260 available.

## How to read it

- **Not a discovery.** The kept variant's Sharpe ratio is below what the best of 48 useless variants would show on average, and its Deflated Sharpe Ratio is 0.23. Against zero, with no allowance for the search, the same track record looks like 0.93. That is the gap selection bias opens.
- **The backtest was used as a research tool.** Two thirds of the variants were made after seeing a result (Snippet 11.1). Under the book's recommendation 6, the next step is to start over with a hypothesis fixed in advance, not to try a 49th variant.
- **Thirteen days.** Even before the trial count, the result is a handful of days. Those days need their own explanation, and the report should show the tail risk that comes with a strategy that depends on them.
- **The other instruments are not confirmation.** Their total is positive, but these are 11 noise series. Noise of that size gives totals of either sign, with a standard deviation of about 1.2. The by-instrument check shows where the result sits; it does not test it.
- **Seven checks not answered.** An unchecked item is not a pass. Executable prices, period choice and borrow costs can each make or break a daily strategy.

**Conclusion to report:** "The kept rule was the best of 48 backtests, 32 of them made after seeing earlier results. Its Sharpe ratio (0.67 annualised) is below the best expected from 48 variants with no skill (0.99), and its Deflated Sharpe Ratio is 0.23. Its total profit depends on 13 of 1,260 days. We do not consider it a discovery. We will fix a hypothesis and a test in advance, and run a new test on data not used here."
