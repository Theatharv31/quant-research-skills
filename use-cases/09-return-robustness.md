# Use case 9: Sharpe 2.2 over three years. One year, one clock?

**Skill:** [`return-robustness`](../skills/return-robustness/SKILL.md)
**Input:** [`examples/return-robustness.json`](../examples/return-robustness.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A daily strategy has net returns from 2023-01-01 to 2025-12-31 (1,096 days):
- **Annualised Sharpe:** 2.19.
- **iid t-stat:** 3.79.

Each day is labelled with a regime known at the time: the market index's trailing 30-day return up or down. The backtest rebalanced at **08:00 UTC**. The researcher also reran the last year at five other hours: 00h, 04h, 12h, 16h and 20h.

## Ask Claude

> Use return-robustness with max_lag 10. Correct the Sharpe ratio for autocorrelation, break it down by year and regime, and check how lucky the 08h rebalance was.

```text
python3 -I skills/return-robustness/scripts/robustness.py < examples/return-robustness.json
```

## What the helper reports

**Serial correlation**

| | Naive | Corrected |
|---|---:|---:|
| Annual Sharpe ratio | 2.19 | **1.97** (Lo; η = 17.20 instead of √365 = 19.10) |
| t-stat of the mean | 3.79 | **3.41** (Newey-West, lag 10) |

ρ₁ = 0.124 and ρ₂ = 0.017, so mild positive autocorrelation.

**By year**

| Year | Days | Sharpe | t | Sum of returns |
|---|---:|---:|---:|---:|
| 2023 | 365 | −0.84 | −0.84 | −19.1% |
| 2024 | 366 | **5.32** | 5.33 | **+118.9%** |
| 2025 | 365 | 2.19 | 2.19 | +50.7% |

- 2024 accounts for **79%** of the summed return.
- **Without 2024: Sharpe 0.69, t = 0.97** (730 days).

**By regime (market index trailing 30 days)**

| Regime | Days | Sharpe | t |
|---|---:|---:|---:|
| Market down | 518 | 2.31 | 2.75 |
| Market up | 578 | 2.07 | 2.61 |

**Rebalance hour (last year)**

| Offset | 00h | 04h | **08h** | 12h | 16h | 20h |
|---|---:|---:|---:|---:|---:|---:|
| Sharpe | −0.47 | 0.84 | **1.26** | 0.61 | 0.94 | −0.08 |

- The reported 08h is **rank 1 of 6**. The median is 0.72, the spread (max − min) is 1.72, and the **tranched** Sharpe (equal weight across all six hours) is **0.57**.

### Check by hand

Lo's factor scales the naive Sharpe by η/√q = 17.203 / 19.105 = 0.900, so 2.187 × 0.900 = **1.969**.

## How to read it

- **The autocorrelation correction is modest.** The Sharpe falls about 10% (2.19 → 1.97) and t falls from 3.79 to 3.41. It's worth reporting, but it doesn't change the conclusion.
- **The year split does change it.** Almost four-fifths of the return came in 2024. Without that year the strategy is indistinguishable from zero (t = 0.97). The claim supported by the data is "it worked in 2024", not "it works".
- **Regimes don't explain it.** The edge is similar in market-up and market-down periods, so the 2024 effect is not simply a bull-market effect. Something else specific to 2024 drove it, and that needs a hypothesis before any more testing.
- **The reported clock is the luckiest one.** 08h is the best of six hours. Two hours lose money. A fair estimate of next year is closer to the median (0.72) or the tranched book (0.57) than to 1.26. If the strategy goes ahead, trading it in tranches across several hours removes the dependence on one clock.

**Conclusion to report:** "Lo-adjusted Sharpe 1.97 (NW t 3.41), but 79% of the return came in 2024, and without 2024 the t-stat is 0.97. Last year, the reported 08:00 rebalance was the best of 6 hours (median 0.72, tranched 0.57). Not yet evidence of a persistent edge."
