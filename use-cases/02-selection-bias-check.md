# Use case 2: The best of 20 dip-buying rules. Is it real?

**Skill:** [`selection-bias-check`](../skills/selection-bias-check/SKILL.md)
**Input:** [`examples/selection-bias-check.json`](../examples/selection-bias-check.json) (synthetic)

## Situation

A researcher tested **20 dip-buying entry rules** (RSI, Bollinger, drawdown, volume, funding and open-interest triggers). Six have p < 0.05 on their own, and the best has p = 0.0004.

Separately, the final strategy has a daily Sharpe ratio of **0.12** (about 2.3 annualised) over **730 days**, with skew −0.6 and kurtosis 6. It was picked from about **120 configurations** whose daily Sharpe ratios had a variance of about 0.0016.

## Ask Claude

> Use selection-bias-check. Here are the p-values for all 20 rules we tried, including the ones we dropped.
> Also deflate the final strategy's Sharpe for the 120 configurations we evaluated.

## What the helper reports

```text
python3 -I skills/selection-bias-check/scripts/selection.py < examples/selection-bias-check.json
```

**Multiple testing** (real output, abbreviated):

| Rule | Raw p | Holm | BH | Bonferroni |
|---|---:|---:|---:|---:|
| `rsi_14_lt_25` | 0.0004 | **0.008** | **0.008** | **0.008** |
| `rsi_14_lt_30` | 0.0031 | 0.0589 | **0.031** | 0.062 |
| `rsi_7_lt_20` | 0.0120 | 0.216 | 0.080 | 0.24 |
| `bb_20_2_lower` | 0.0210 | 0.357 | 0.105 | 0.42 |
| `bb_20_25_lower` | 0.0380 | 0.608 | 0.150 | 0.76 |
| `drop_3pct_1h` | 0.0450 | 0.675 | 0.150 | 0.90 |

Rejected at α = 0.05: **Holm and Bonferroni: 1 rule. BH: 2 rules.** (Six were "significant" before correction.)

**Sharpe ratio after selection:**

```json
"psr": 0.9990,
"sr0_expected_max": 0.1038,
"dsr": 0.6627
```

## How to read it

- **Six significant rules shrink to one or two.** The others are what a search of 20 produces by chance. `rsi_14_lt_25` and `rsi_14_lt_30` are near-duplicates, so they are not two independent discoveries.
- **PSR ≈ 0.999 is misleading on its own.** It answers "is SR > 0?" for a single pre-specified strategy.
- **DSR ≈ 0.66 is the honest number.** The best of 120 *unskilled* configurations would be expected to reach a daily Sharpe of about 0.104. The observed 0.12 is only slightly above that, so there is roughly a two-in-three chance it beats luck. That's below the usual 0.95 bar.
- **The result depends on N.** If the real number of configurations tried was larger, the DSR drops further. Report a range if N is uncertain.

**Conclusion to report:** "One rule survives FWER control (Holm). The strategy's DSR is 0.66 for N = 120, so this is not yet evidence of skill. It needs a frozen, timestamped holdout."
