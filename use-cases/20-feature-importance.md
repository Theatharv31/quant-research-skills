# Use case 20: Two features that look useless alone, and a random column that passes

**Skill:** [`feature-importance`](../skills/feature-importance/SKILL.md)
**Input:** [`examples/feature-importance.json`](../examples/feature-importance.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A classifier scores 67.9% accuracy on five folds, against 48.1% for always predicting the training fold's majority class. The researcher wants to know which of its features matter before building a strategy on them, and which can be dropped.

The data is synthetic, so the truth is known. There are 1,500 independent observations, so contiguous folds need no purging. The six features are all standard normal:
- **`ret_5`** has a direct effect on the label. **`ret_10`** is a near-copy of it (correlation 0.95).
- **`vol_ratio` and `spread_z`** matter only together: the label depends on the product of their signs, so neither says anything alone.
- **`probe_1` and `probe_2`** are random columns, added on purpose as a bar that real features must beat.

The model is 25 bagged trees, each split trying one random feature (the book's `max_features=1`). The generator computed three things:
- per-tree MDI from a fit on all the data;
- MDA: accuracy on each test fold before and after permuting each feature;
- SFI: the same model fitted on each feature alone.

## Ask Claude

> Use feature-importance on these results. Which features matter, which are substitutes, and what can I drop?

```text
python3 -I skills/feature-importance/scripts/importance.py < examples/feature-importance.json
```

## What the helper reports

| Feature | MDI (equal share 0.167) | MDA (s.e.) | SFI accuracy (baseline 0.481) |
|---|---:|---:|---:|
| `ret_5` | 0.373 | 0.173 (0.025) | 0.664 |
| `ret_10` | 0.297 | 0.181 (0.020) | 0.649 |
| `spread_z` | 0.110 | 0.043 (0.015) | 0.478 |
| `vol_ratio` | 0.083 | 0.038 (0.010) | 0.508 |
| `probe_2` (random) | 0.077 | 0.014 (0.006) | 0.515 |
| `probe_1` (random) | 0.060 | 0.006 (0.008) | 0.479 |

- **Bars:** the best probe scores 0.077 on MDI, 0.014 on MDA and 0.515 on SFI.
- **Groups:** `ret_5` and `ret_10` form one correlation group. Their MDI sum is 0.670.
- **Flags:** `vol_ratio` and `spread_z` are flagged as joint effects.
- **Warnings:** a random probe passes the 2-standard-error rule in MDA; a random probe also beats the SFI baseline, so that baseline is too easy; MDI is in-sample only; the correlated pair splits MDI between them.

## How to read it

- **The random probe `probe_2` passes both naive tests.** Its MDA is 2.4 standard errors above 0, and alone it scores 0.515 against a 0.481 baseline. With six features tested on five dependent folds, the 2-standard-error rule lets noise through. The constant forecast also scores below a coin flip here, so it is an easy bar. The probes set a fairer bar: every real feature must beat 0.014 on MDA and 0.515 on SFI.
- **`vol_ratio` and `spread_z` are not useless.** Alone they score 0.508 and 0.478, no better than the probes, so SFI would drop them. But permuting either lowers the full model's accuracy by roughly 1.3–1.5 points. On the book's MDA scale (the score drop relative to the room left to a perfect score) that is 0.038 and 0.043, well above the probes. That is a joint effect: they matter only together (AFML 8.4.1). Judged by SFI alone, the researcher would have dropped both.
- **`ret_5` and `ret_10` share one signal.** MDI splits it between them (0.37 and 0.30), and their group carries 0.67 of the total. Each still has a large MDA here, likely because the trees split on both, and permuting one breaks its splits even though the other remains. In the skill's experiment, a near-copy cut MDA by more than half but did not remove it (section 6). Before dropping either, permute them together (clustered MDA) or replace both with their first principal component (eigenvalue 1.95 of 6).
- **MDI ranks the features in the same order as MDA** (rank agreement 0.94), but it is in-sample. On data with no signal it spreads importance over every feature (section 6 of the skill).

**Conclusion to report:** "Out of sample (MDA, 5 folds), `ret_5`/`ret_10` (one correlated group) and the pair `vol_ratio`/`spread_z` carry the model's skill. The pair has no effect alone (SFI at the level of random probes) but lowers accuracy by about 1.3–1.5 points when permuted, so it acts jointly. A random probe passed the 2-standard-error rule, so we required every feature to beat the best probe. We keep all four features and test whether one of `ret_5`/`ret_10` can be dropped by permuting them as a group."
