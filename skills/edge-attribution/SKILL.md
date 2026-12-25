---
name: edge-attribution
description: Separate a trading signal's apparent edge into market direction, asset selection and genuine alpha by comparing each trade with a same-window benchmark, with costs and long/short signs handled correctly. Use when a long-only or short-only result looks strong, when long and short sides disagree, or before calling a signal predictive.
---

# Edge attribution

**Question this answers:** is this profit skill, or just exposure the market paid for?

A long-only crypto strategy in a bull market looks good almost regardless of what it selects. Raw returns cannot tell timing, selection and luck apart. Benchmarks over the same window can.

Use it for event-driven or discretionary-rule strategies with clear entry and exit times. For continuous portfolio returns, regress them on factor returns instead (e.g. market, size and momentum for crypto, as in Liu, Tsyvinski & Wu, 2022).

## 1. Build benchmarks over the same windows

For every trade, compute the benchmark's raw return over **exactly** the trade's [entry, exit] window, in the same direction:

| Benchmark | What beating it shows |
|---|---|
| Equal-weight basket of the eligible universe | Asset selection beyond market direction |
| The same asset at random or matched times | Timing beyond holding the asset |
| A simple trigger (e.g. "after a 3% market drop") | The rule adds something beyond a known effect |
| Assets matched on trailing return, volatility and liquidity | Selection beyond known characteristics |

Fix the benchmark before looking at results. Choose the universe from what was eligible **at entry**.

## 2. Get signs and costs right

```bash
python3 -I scripts/attribution.py < trades.json
```

For each leg: `net = sign × raw_return − cost`, with sign +1 for long and −1 for short. The cost is always subtracted. A common bug writes the short side as `−(raw − cost)`, which *credits* the cost to shorts. The helper's tests cover this.

`charge_benchmark` must be stated explicitly:
- `true` compares against an alternative you could trade, so it pays the same costs.
- `false` compares against a frictionless reference.

## 3. Read the output

- **mean_excess and t-stats.** `t_iid` assumes independent trades. `t_clustered` groups trades by UTC entry day, because trades entered at the same time share a market move. Trust the clustered number, and note how many clusters there are. With fewer than about 30, it's weak evidence either way.
- **beta_to_benchmark.** Close to 1 with excess near zero means the strategy is mostly the benchmark.
- **hit_rate_vs_benchmark.** The share of trades that beat their benchmark.
- **By side.** Report long and short separately. Unequal trade counts across sides can make one side look better through exposure alone.

## 4. State what would falsify the edge

Before running, write the result that would make you drop the claim, e.g. "if clustered excess t < 2 against the equal-weight basket, the edge is market timing". Check that one first.

## 5. Report

Give per side: the trade count, mean net, mean benchmark, mean excess, clustered t, the number of clusters and beta. Conclude in one sentence which explanation survives: market direction, timing, selection, or none.

## References

- Y. Liu, A. Tsyvinski, X. Wu (2022), "Common Risk Factors in Cryptocurrency", *Journal of Finance* 77(2).
- A. C. Cameron, D. L. Miller (2015), "A Practitioner's Guide to Cluster-Robust Inference", *Journal of Human Resources* 50(2).
