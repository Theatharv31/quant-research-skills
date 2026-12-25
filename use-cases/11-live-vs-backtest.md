# Use case 11: Live is behind the backtest. Where does the money go?

**Skill:** [`live-vs-backtest`](../skills/live-vs-backtest/SKILL.md)
**Input:** [`examples/live-vs-backtest.json`](../examples/live-vs-backtest.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A strategy ran live for one week on 6 assets and made **120 decisions**. The same code ran in shadow mode, logging each decision's id, the price and size the backtest would have used, its signal strength, and the P&L the backtest attributes to it: **528.13** in total. The backtest assumed **2 bp** of slippage. The venue's fills are tagged with the decision id. One fill came from a manual trade.

## Ask Claude

> Use live-vs-backtest. Match fills to decisions, split slippage, delay and misses by signal strength in 5 buckets, and tell me where the gap comes from.

```text
python3 -I skills/live-vs-backtest/scripts/reconcile.py < examples/live-vs-backtest.json
```

## What the helper reports

| | Value |
|---|---|
| Decisions / filled / missed | 120 / 103 / **17** |
| Backtest P&L of missed decisions | **131.81** (25% of 528.13) |
| Slippage, bp (mean / median / p90 / max) | **5.50** / 4.67 / 10.56 / 30.82 |
| Slippage, notional-weighted | 5.36 bp |
| Slippage cost / fees | 53.56 / 45.17 |
| Delay to first fill, s (mean / median / p90) | 1.06 / 0.82 / 2.10 |
| Fill ratio (mean) | 0.97 |
| Unmatched fills | `manual-1` |

**By signal strength (bucket 1 = weakest)**

| Bucket | Signal range | Decisions | Missed | Mean slippage (bp) | Mean fill ratio |
|---|---|---:|---:|---:|---:|
| 1 | 0.00–0.28 | 24 | 2 | 2.27 | 1.000 |
| 2 | 0.28–0.62 | 24 | 0 | 3.00 | 0.982 |
| 3 | 0.63–0.95 | 24 | 3 | 4.15 | 0.974 |
| 4 | 0.96–1.91 | 24 | 4 | 7.00 | 0.970 |
| 5 | 1.96–6.90 | 24 | **8** | **13.56** | **0.903** |

## How to read it

- **Slippage is almost 3× the backtest's assumption** (5.5 bp against 2 bp), and its tail is long (p90 10.6 bp).
- **The cost lands on the best trades.** Slippage rises steadily from 2.3 bp on the weakest signals to 13.6 bp on the strongest. The strongest bucket also has a third of its decisions missed (8 of 24) and the lowest fill ratio. Strong signals happen when the market is already moving, so the backtest's same-price fills are most wrong exactly where it expects most of its profit.
- **Misses are the biggest single item.** Decisions that never filled carried 131.81, a quarter of the backtest P&L, compared with 53.56 of slippage cost. Fixing order handling for strong signals matters more than shaving fees.
- **Every fill must be explained.** `manual-1` is not a strategy decision. Remove it from strategy P&L and record why it exists.
- **Next steps:**
  - Re-run the backtest with slippage and miss rates by signal bucket.
  - Test passive or faster execution for the top bucket.
  - Re-check `cost-and-turnover` with the measured cost.

**Conclusion to report:** "17 of 120 decisions missed (25% of backtest P&L). Slippage averaged 5.5 bp against 2 bp assumed, rising to 13.6 bp in the strongest-signal bucket, where 8 of 24 decisions missed. The backtest overstates its best trades the most."
