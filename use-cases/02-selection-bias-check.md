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

---

## Part 2: How long a track record would be enough?

The same run also reports the **Minimum Track Record Length** at 95% confidence:

```json
"min_trl":        {"n_obs_required": 205.8,   "n_obs_available": 730, "sufficient": true},
"min_trl_vs_sr0": {"n_obs_required": 11188.1, "n_obs_available": 730, "sufficient": false}
```

- **Against zero:** about 206 days would be enough to say "SR > 0" with 95% confidence for a single, pre-specified strategy, and 730 are available.
- **Against the deflated hurdle (0.104):** the strategy would need about **11,188 days (around 31 years)** at this Sharpe ratio to clear the best-of-120 hurdle with 95% confidence. The edge over the hurdle is so small that no realistic amount of extra history fixes it. A cleaner test is needed: a frozen out-of-sample period with no further selection.

Check by hand (vs zero): 1 + (1 + 0.6 × 0.12 + (6 − 1)/4 × 0.12²) × (1.6449 / 0.12)² = 1 + 1.09 × 187.9 = **205.8**.

## Part 3: The whole search, tested with PBO

**Input:** [`examples/selection-bias-pbo.json`](../examples/selection-bias-pbo.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

Here the researcher still has the daily returns of **all 24 lookback variants** of a rule over 384 days. The data is pure noise by construction: every variant has zero true edge, and all share a common market factor, so they are correlated like real variants.

> Use selection-bias-check on the full matrix of 24 variants: what is the probability of backtest overfitting with 16 blocks?

```json
"pbo": 0.5157,
"n_splits": 12870,
"selected_is_sharpe_mean": 0.0644,
"selected_oos_sharpe_mean": -0.0464,
"prob_oos_loss": 0.8313,
"degradation_slope": -0.837,
"most_selected": [{"config": "lookback_025", "splits": 4023}, {"config": "lookback_015", "splits": 2379}, ...]
```

### How to read it

- **The in-sample winner is a coin flip out of sample.** In about half of the 12,870 splits it lands at or below the out-of-sample median (PBO 0.52), and in 83% of splits it loses money out of sample.
- **The better it looks in-sample, the worse it does out of sample** (slope −0.84). This is the signature of selection on noise.
- **No stable winner.** The "best" lookback changes between splits.
- **One PBO value is noisy.** Over 20 noise samples generated the same way, PBO ranged from **0.19 to 0.80** (median 0.52). This sample was chosen because it is closest to that median, not because it looks good. A single low PBO is therefore not proof of an edge. Read it with DSR and a frozen holdout.

**Conclusion to report:** "With all 24 variants, PBO is 0.52 and the selected variant loses out of sample in 83% of splits. The search shows no evidence of a persistent best configuration."

## Part 4: 30 variants against a benchmark. Which ones really beat it?

**Input:** [`examples/selection-bias-reality-check.json`](../examples/selection-bias-reality-check.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

The researcher has 500 days of daily returns for **30 variants** of a rule and for the benchmark basket they trade against. By construction, **only `v07` has a true edge** (0.15% per day over the benchmark). The other 29 have none.

> Use selection-bias-check's reality check: 30 variants against the benchmark, stationary bootstrap with mean block 10, 2,000 resamples, seed 1.

```json
"best": "v07",
"reality_check_p": 0.0,
"romano_wolf": [
  {"strategy": "v07", "mean_excess_per_period": 0.00191, "p_adjusted": 0.0,   "rejected": true},
  {"strategy": "v19", "mean_excess_per_period": 0.00085, "p_adjusted": 0.489, "rejected": false},
  {"strategy": "v09", "mean_excess_per_period": 0.00068, "p_adjusted": 0.760, "rejected": false},
  ...
]
```

### How to read it

- **The real edge is found.** `v07` beats the benchmark even after accounting for all 30 variants. A p of 0.0 means none of the 2,000 resamples reached its statistic, so p < 1/2,000.
- **Luck is not.** `v19` has a naive t-stat of 1.90 against the benchmark, a one-sided p of about 0.03, which looks "significant" on its own. Its Romano-Wolf adjusted p is **0.49**. It is what the best of 29 no-edge variants looks like.
- **Randomness is explicit.** The seed, the number of resamples and the Monte Carlo error are in the output. With seeds 1, 2 and 3, the Reality Check p was 0.0000, 0.0000 and 0.0005, `v19`'s adjusted p was 0.489, 0.481 and 0.492, and only `v07` was rejected each time. Rerun with another seed whenever a result is near α.

**Conclusion to report:** "Of 30 variants, only v07 beats the benchmark at 5% family-wise error (Romano-Wolf p < 0.0005). The next best, v19 (naive t 1.90), is consistent with luck (adjusted p 0.49)."
