---
name: selection-bias-check
description: Decide whether a backtested strategy or signal survives the number of variants that were tried, using multiple-testing corrections (Holm, Benjamini-Hochberg, Bonferroni) and the Probabilistic and Deflated Sharpe Ratios. Use when a "best" strategy was picked from many, before reporting a Sharpe ratio or a p-value as significant.
---

# Selection-bias check

**Question this answers:** after accounting for everything that was tried, is the winner still distinguishable from luck?

Use it whenever a result came out of a search: parameter sweeps, feature mining, rule generation, or repeated tweaks after looking at the test data. Don't use it for a single test that was fully pre-specified (just report it), or for questions about bugs or leakage (use `point-in-time-audit`).

## 1. Reconstruct the trial family first

The correction is only as honest as the family it is given.

- **List every variant evaluated:** parameters, features, universes, directions, exits, cost assumptions, and rules that were "just checked" and dropped. Include the failures.
- **Include earlier rounds.** If the test period was looked at and the strategy changed afterwards, that period is now development data.
- **Note dependence.** Variants that differ only slightly are strongly correlated. Bonferroni and Holm stay valid but become conservative. Say so.
- **If the full history of trials is lost, say so.** A table of winners only can't support a claim about the whole search.

## 2. Fixed family with p-values: adjust them

```bash
echo '{"pvalues": {"alpha": 0.05, "values": {"rule_a": 0.003, "rule_b": 0.04}}}' \
  | python3 -I scripts/selection.py
```

- **Holm** controls the family-wise error rate and is never less powerful than Bonferroni (Holm, 1979). Use it when you need "no false positives".
- **Benjamini–Hochberg** controls the false discovery rate under independence or positive dependence (Benjamini & Hochberg, 1995). Use it when you screen many candidates and can accept some false positives.
- Adjusting only the survivors of an earlier screen is wrong. Adjust the full family.

## 3. Sharpe ratio after a search: deflate it

All Sharpe ratios here are **per period, not annualised**, and `n_obs` counts the same periods.

```bash
echo '{"sharpe": {"returns": [...], "n_trials": 200, "sr_variance": 0.0009}}' \
  | python3 -I scripts/selection.py
```

- **PSR** is the probability that the true Sharpe exceeds a benchmark, given the sample length, skewness and kurtosis (Bailey & López de Prado, 2012). Negative skew and fat tails lower it.
- **DSR** is the PSR measured against the Sharpe ratio you would expect from the *best of N unskilled trials* (Bailey & López de Prado, 2014). `sr_variance` is the variance of the per-period Sharpe ratios across all N trials, and must be computed from those trials, not guessed.
- If N is unknown, report DSR for a range of plausible N and say which one you believe.

## 4. Robustness that corrections cannot give

- **Chronological holdout.** Freeze the rule before seeing new data, with a timestamped spec.
- **Stability across sub-periods, assets and sides.** An edge that lives in one month, one coin or one regime is fragile.
- **Dependence-aware alternatives.** For a large set of strategies compared to a benchmark, consider White's Reality Check (2000) or Hansen's SPA test (2005), run over the full family.

## 5. Report

State the family size and how it was counted, the correction used, the adjusted p-values or DSR, and what's left uncertain, e.g. "N between 150 and 400; DSR ranges from 0.71 to 0.86".

## References

- S. Holm (1979), "A Simple Sequentially Rejective Multiple Test Procedure", *Scandinavian Journal of Statistics* 6(2).
- Y. Benjamini, Y. Hochberg (1995), "Controlling the False Discovery Rate", *JRSS B* 57(1).
- D. Bailey, M. López de Prado (2012), "The Sharpe Ratio Efficient Frontier", *Journal of Risk* 15(2).
- D. Bailey, M. López de Prado (2014), "The Deflated Sharpe Ratio", *Journal of Portfolio Management* 40(5).
- H. White (2000), "A Reality Check for Data Snooping", *Econometrica* 68(5).
- P. R. Hansen (2005), "A Test for Superior Predictive Ability", *Journal of Business & Economic Statistics* 23(4).
- C. Harvey, Y. Liu, H. Zhu (2016), "... and the Cross-Section of Expected Returns", *Review of Financial Studies* 29(1).
