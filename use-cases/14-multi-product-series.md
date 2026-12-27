# Use case 14: A basket, a rolled future and a hedged portfolio as one series each

**Skill:** [`multi-product-series`](../skills/multi-product-series/SKILL.md)
**Input:** [`examples/multi-product-series.json`](../examples/multi-product-series.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A researcher needs three series before any modelling:

1. **A long/short basket** of three assets (50% AAA, 30% BBB, −20% CCC), rebalanced every 21 bars over 126 daily bars. BBB is priced in a foreign currency, so its `point_value` is the exchange rate. AAA pays two dividends of 0.45. Costs are 5–8 bp per unit of value traded.
2. **A futures position** held through two rolls over 180 days. The raw prices are a known continuous price plus a basis that grows with each later contract (contango), so every roll creates a jump nobody earned.
3. **A hedged portfolio** of four assets that share one market factor (betas 1.2, 1.0, 0.8 and 0.5), with risk targeted at 1% per period.

## Ask Claude

> Use multi-product-series: the ETF trick for the basket with costs, the futures roll (backward), and PCA weights with the default risk distribution and a 1% risk target.

```text
python3 -I skills/multi-product-series/scripts/series.py < examples/multi-product-series.json
```

## What the helper reports

**ETF trick**

| | Value |
|---|---|
| Rebalances | 6 |
| Final value K, gross | 0.9524 |
| Rebalance costs: book formula / turnover only | **0.00621** / 0.00069 |
| Final value net of book costs | 0.9462 |
| Cost of trading one unit of the series (mean) | 5.9 bp of its value |

Re-running with the exchange rate and the dividends left out gives a final value of 0.9430 instead of 0.9524.

**Futures roll**

| | Roll on 2 March | Roll on 1 May |
|---|---:|---:|
| Gap (new open − old close) | 27.46 | 30.33 |
| Raw return on the roll bar | 0.96% | 0.87% |
| Rolled return | 0.30% | 0.24% |
| True return of the continuous price | 0.24% | 0.21% |

Total return over 180 days: raw **18.78%**, rolled price index **17.27%**, true **17.22%**. No rolled price was non-positive.

**PCA weights**

| Component | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| Variance explained | 87.9% | 4.8% | 4.2% | 3.1% |

The first eigenvector (0.64, 0.57, 0.43, 0.28) lines up with the betas: it is the market factor. With all risk on the smallest component, the weights are AAA −1.85, BBB +2.21, CCC −0.09, DDD −0.11, for a volatility of exactly 1%. Their exposure to the market factor is −0.15, against 1.82 for the first component.

## How to read it

- **The ETF trick gives one tradable series.** It handles rebalances at the next open, currency, dividends and costs, and its `series` output (value and volume) can go straight into `single-product-bars`. Leaving out the exchange rate and dividends would have misstated the final value by about 1%.
- **Choose the cost basis consciously.** The book's formula closes and reopens every position, so it charges 9× more here than counting only the units that changed. That fits a roll into new contracts, not a reweighting of the same assets. Report which one you used.
- **Raw futures prices lie at every roll.** The raw series earns 0.96% and 0.87% on the two roll days, most of it the basis between contracts. It overstates the total return by 1.6 points. The rolled series is within 0.06% of the truth on the roll days and 0.04% elsewhere, so the gap method is close but not exact: the old contract's move between its last close and the new contract's open is removed with the gap.
- **The smallest-component portfolio hedges the factor, at a price.** It is close to market-neutral, but it reaches gross leverage above 4 to deliver 1% volatility, and it rests on the least reliably estimated part of the covariance matrix. Re-estimate on a later window before trading it.

**Conclusion to report:** "Basket: 0.9524 gross, 0.9462 after book-formula costs (0.9517 counting turnover only). Futures: rolled index +17.27% against +18.78% raw (true +17.22%). Hedge: smallest-component weights give 1% volatility with beta −0.15 but gross leverage above 4, so they are re-estimated before use."
