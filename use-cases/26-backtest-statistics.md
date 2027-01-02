# Use case 26: The full statistics of a dip-buying backtest, and the ones that change the verdict

**Skill:** [`backtest-statistics`](../skills/backtest-statistics/SKILL.md)
**Input:** [`examples/backtest-statistics.json`](../examples/backtest-statistics.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A strategy buys one product after a 3% fall over 5 days and holds it for 3 to 8 days. The backtest covers 3 years of business days on capital of 1,000,000, and charges:
- costs of 0.01 per unit traded;
- slippage of 1.5 basis points of the dollars traded.

It was the best of 40 variants tried, and the daily Sharpe ratios of those variants have a variance of 0.0004. The headline is an annualised Sharpe ratio of about 1.

The researcher also has three more inputs:
- a meta-labeling overlay that chose which of 300 signals to take;
- the monthly holdings of a 6-asset book, for attribution;
- the book's month-end valuations, with one outside deposit.

The data is synthetic.

## Ask Claude

> Use backtest-statistics: give me the full ch. 14 report for this backtest, and tell me which numbers matter for this kind of strategy.

```text
python3 -I skills/backtest-statistics/scripts/backtest_stats.py < examples/backtest-statistics.json
```

## What the helper reports

**General characteristics (`positions`):**
- 35 bets in 2.9 years (12 a year), all long. The holding period is 7.4 days on average.
- The strategy is in the market 24% of the time. When it holds a position, the position averages 502,000 (at most 791,000, or 0.79 times capital).
- Leverage, the average position over all days divided by capital, is 0.12. Annualised turnover is 12.3 times capital.
- Correlation to the underlying is 0.46.

**Performance:**
- PnL is 187,442 before slippage: 191,562 from the longs, less 4,120 of costs. After slippage it is 182,095, a total return of 18.2%, or 5.7% a year.
- 54% of the bets made money. The average hit is +1.68% of capital and the average miss −0.85%, a payoff ratio of 1.97.

**Efficiency (`returns`):**

| | Value |
|---|---:|
| Sharpe ratio, annualised | 1.06 |
| Skewness, kurtosis | 1.29, 16.7 |
| PSR against 0 | **0.971** |
| DSR, 40 trials | **0.743** |
| Expected best Sharpe ratio of 40 unskilled trials, annualised | 0.70 |
| Minimum track record length at 95% | 567 days (the backtest has 756) |

**Runs:**
- Maximum drawdown 9.0%, with a 95th percentile of 4.7%.
- Recovered drawdowns lasted at most 0.21 years.
- **The largest drawdown is still open, after 1.87 years.**
- 71% of the daily returns are exactly zero, because the strategy is flat most of the time. So the helper points to the `bets` section for the hit ratio and concentration.
- Per bet, the concentration of gains is 0.031, of losses 0.043, and of bets per month 0.018. All are low.

**Implementation shortfall:**
- 17.8 turnovers. Per turnover: fees 231, slippage 300, and dollar performance 10,218.
- **Return on execution costs is 19.2**, a large multiple, as the book asks.

**Classification (`classification`, the overlay):**
- 32% of the signals were profitable.
- Accuracy 0.79, precision 0.70, recall 0.57, F1 0.63.
- Negative log-loss −0.502, against −0.624 for always predicting the base rate.

**Attribution (`attribution`, monthly, by sector):**
- The portfolio's rates index beat the universe's rates index: excess +0.056% a month, information ratio 0.49.
- Credit was about even (−0.15). Equity lagged (−1.26).
- By liquidity, the low-liquidity holdings beat their universe (information ratio 1.06).

**Time-weighted return (`twrr`, GIPS style):** 19.6% over 2.9 years, or 6.4% a year. The money-weighted return was 5.7% a year: the deposit arrived before weaker months.

## How to read it

- **The verdict changes at the DSR.** An annualised Sharpe ratio of 1.06 with a PSR of 0.97 would pass on its own. But 40 unskilled variants would be expected to produce a best Sharpe ratio of about 0.70 by luck, and against that bar the DSR is 0.74, below 0.95. As a discovery, this result is not significant. Report it with the 40 trials; don't report it without them.
- **For this strategy type, the runs matter most.** It buys falls in a product with rare gaps down, so it should be judged by its losses and their duration, not by its average. The 95th-percentile drawdown is modest, but the current drawdown has lasted 1.9 of the 3 years. Investors would see that first.
- **It isn't market-neutral, and it doesn't claim to be.** It is long only, with a 0.46 correlation to the product. The warning about the ratio of longs applies to strategies meant to be market-neutral. Part of the return is simply holding the product after falls, which `edge-attribution` would split from the timing skill.
- **Execution is not the risk here.** A return on execution costs of 19 means costs could be many times worse before the profit goes. Capacity is limited by position size (0.79 times capital at most), not by turnover.
- **The overlay adds information.** Its log-loss beats the base rate. On 32% positives, F1 (0.63) is a better summary than accuracy (0.79).
- **Label it as theoretical performance.** Under GIPS this is backtested (theoretical) performance. It may be shown only as labelled supplemental information, and never linked to a live track record.

**Conclusion to report:** "Backtested (theoretical) performance, 3 years, net of fees and slippage: 18.2% total, time-weighted 5.7% a year. 35 long bets of 7 days on average, 54% hit ratio, payoff 1.97. Annualised Sharpe ratio 1.06, PSR 0.97, but DSR 0.74 after 40 trials, so not significant as a discovery. Maximum drawdown 9.0%, still open after 1.9 years. Return on execution costs 19. The strategy needs a longer record, or far fewer trials, before it can be called skill."
