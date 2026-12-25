# Use case 8: Sharpe 1.2 before costs. What survives the fees?

**Skill:** [`cost-and-turnover`](../skills/cost-and-turnover/SKILL.md)
**Input:** [`examples/cost-and-turnover.json`](../examples/cost-and-turnover.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A daily long/short book on **6 assets** over **240 days**: dollar-neutral, gross exposure 1, rebalanced to a fast-moving signal every day. The backtest reports an annualised **Sharpe of 1.2 before costs**. A realistic all-in cost for this book is about **10 bp one way**: taker fee plus half-spread plus slippage.

## Ask Claude

> Use cost-and-turnover on these daily target weights and returns, with drifted turnover.
> What's the breakeven cost, and does a no-trade buffer of 2% or 5% help?

## What the helper reports

```text
python3 -I skills/cost-and-turnover/scripts/costs.py < examples/cost-and-turnover.json
```

| Buffer | Turnover / year | Breakeven | Net Sharpe @ 0 bp | @ 2 bp | @ 5 bp | @ 10 bp |
|---|---:|---:|---:|---:|---:|---:|
| 0 (trade to target) | 411× | **7.7 bp** | 1.20 | 0.89 | 0.42 | **−0.36** |
| 2% | 360× | 9.3 bp | 1.34 | 1.05 | 0.62 | −0.09 |
| 5% | 291× | **11.5 bp** | 1.45 | 1.19 | 0.82 | **0.19** |

At 10 bp without a buffer, costs eat **130%** of the gross return (`cost_share_of_gross` 1.296). With the 5% buffer they eat 87%.

### Check by hand (no buffer)

Breakeven = mean gross return per day ÷ mean traded per day:
(0.3170 / 365) ÷ 1.1257 = 0.000772 = **7.72 bp**. At that cost, the mean net return is exactly zero.

## How to read it

- **The book trades about 1.1× its equity every day.** At that speed the "Sharpe 1.2" is mostly a statement about execution. It is gone at a realistic 10 bp cost.
- **A buffer helps but does not rescue it.** The 5% band cuts turnover by 29% and raises the breakeven to 11.5 bp. At 10 bp the net Sharpe is still only 0.19, and the margin over the real cost is about 1.15×, far below a comfortable 2×.
- **The gross Sharpe also moves with the buffer** (1.20 → 1.45) because the held book differs from the target. Over 240 days that difference is within noise, so judge the buffer on turnover and net results. The buffer width is also one more tried variant for `selection-bias-check`.
- **Linear costs are the optimistic case.** Market impact grows with size, so the true breakeven at scale is lower.

**Conclusion to report:** "Turnover 411× per year, breakeven 7.7 bp against a realistic 10 bp cost: not viable as specified. A 5% buffer raises the breakeven to 11.5 bp, which is still too thin. Next steps: slow the signal, trade as maker, or drop it."
