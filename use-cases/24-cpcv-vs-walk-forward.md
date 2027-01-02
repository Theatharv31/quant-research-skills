# Use case 24: Walk-forward or CPCV? The best of 55 models is just as optimistic under both

**Skills:** [`purged-cross-validation`](../skills/purged-cross-validation/SKILL.md), [`selection-bias-check`](../skills/selection-bias-check/SKILL.md)
**Code:** [`experiments/cpcv_vs_walk_forward.py`](../experiments/cpcv_vs_walk_forward.py) (a simulation with a known truth; needs numpy)

## Situation

A researcher tries 55 models and keeps the best. They have read that combinatorial purged cross-validation (CPCV, AFML ch. 12) overfits less than walk-forward, because it gives many backtest paths instead of one. Does choosing the best model by CPCV instead of walk-forward give a more honest estimate of how it will do next?

The test is a simulation where the truth is known:
- **Data:** 2,000 daily observations and 10 random features (independent, standard normal). The next day's return is b × feature 1 plus noise with a 1% standard deviation.
- **Three scenarios:**
  - A: no signal (b = 0).
  - B: a weak, stable signal in feature 1. Trading the sign of feature 1 alone has an annualised Sharpe ratio of about 1.
  - C: the same signal for the first 1,000 days, then none, and none afterwards.
- **The 55 models:** every OLS model, with an intercept, on 1 or 2 of the 10 features. Position = sign of the forecast.
- **Walk-forward:** 10 folds, expanding window; the first fold is never tested, so one path over 1,800 days. Each model is scored by the Sharpe ratio of that path.
- **CPCV:** 10 groups, 2 in test, 1% embargo: 45 splits and 9 paths over all 2,000 days. Each model is scored by the mean Sharpe ratio of its 9 paths.
- **Truth:** each method's best model is refitted on all 2,000 days and traded on 2,000 new days from the process that follows.
- **Repeats:** 200 per scenario, with fixed seeds. The splits come from this repo's helper (`purged_cv.py`).

The design was fixed before the first run. The paired comparisons and the PBO were added after it, on the same data.

## Run it

```text
python3 experiments/cpcv_vs_walk_forward.py 200 > out.json
```

## Results

Sharpe ratios are annualised. "Looked like" is the winner's score; "earned" is its Sharpe ratio on the 2,000 new days. Averages over 200 repeats.

| Scenario | Walk-forward: looked like → earned | CPCV: looked like → earned | Optimism, walk-forward minus CPCV |
|---|---|---|---|
| A: no signal | 0.59 → 0.03 | 0.55 → 0.02 | 0.02 ± 0.02 |
| B: stable weak signal | 1.06 → 0.81 | 1.10 → 0.81 | −0.04 ± 0.02 |
| C: signal stops halfway | 0.71 → 0.02 | 0.69 → 0.02 | 0.02 ± 0.03 |

"Optimism" is looked-like minus earned, and the last column is its paired difference with its standard error. A Sharpe ratio measured on 2,000 days has a standard error of about 0.36, so single repeats vary a lot; the averages are what matter.

**The CPCV winner's 9 paths:**

| Scenario | Paths positive (of 9), mean | All 9 positive | Lowest and highest path, mean |
|---|---:|---:|---|
| A: no signal | 8.5 | 78% of repeats | 0.30 to 0.78 |
| B: stable weak signal | 8.9 | 97% | 0.90 to 1.29 |
| C: signal stops halfway | 8.8 | 91.5% | 0.46 to 0.90 |

**Which model each method picked.** The two methods picked the same model in 17.5% (A), 27.5% (B) and 23% (C) of repeats. In B, the winner contained the real feature in 88% of repeats under walk-forward and 93.5% under CPCV. Where exactly one of the two picked it, CPCV did 15 times and walk-forward 4 (sign test, p = 0.02). Both winners then earned the same on new days (0.806 and 0.805).

**Probability of Backtest Overfitting** (`selection-bias-check`, CSCV with 10 blocks on the 55 models' walk-forward returns):

| Scenario | Median PBO | PBO above 0.5 | 10th to 90th percentile |
|---|---:|---:|---|
| A: no signal | 0.54 | 53.5% of repeats | 0.24 to 0.79 |
| B: stable weak signal | 0.17 | 13.5% | 0.00 to 0.58 |
| C: signal stops halfway | 0.49 | 47% | 0.16 to 0.79 |

## How to read it

- **CPCV did not reduce the optimism of choosing the best of 55.** In every scenario both winners overstated their future Sharpe ratio by a similar amount: the paired differences are within two standard errors of zero, and in B CPCV was, if anything, slightly more optimistic (0.04 ± 0.02). The optimism comes from choosing the maximum of 55 noisy scores, and both methods choose a maximum.
- **Many good-looking paths are not evidence.** With no signal at all, the CPCV winner had 9 positive paths out of 9 in 78% of repeats. The paths reuse the same data and share training sets, so they are correlated, and the winner was chosen because its paths looked good. A distribution of Sharpe ratios for the model you selected is still a selected distribution.
- **CPCV did help in one way.** With a real signal, it picked a model containing the real feature more often. Here that made no measurable difference to what the winner earned (0.805 against 0.806); the experiment does not break down why.
- **Training on later data did not hurt CPCV here.** In scenario C, CPCV trains on data after the test groups, including the period with no signal, and walk-forward never does. Both were equally wrong: each saw the signal in the history and could not know it had stopped. No validation scheme on past data detects a change that happens after it.
- **The check that flagged the no-signal case accounts for the search.** PBO's median was 0.54 on noise and 0.17 with a real signal. (The winners' scores also differ on average, 0.59 against 1.06, but a single score doesn't say which case you are in.) But one PBO is noisy: on noise, 10% of repeats were below 0.24. Use PBO together with the Deflated Sharpe Ratio (`selection-bias-check`), and count every model tried.
- **Limits.** One simulation design: independent, normally distributed data, linear models, 55 variants, one signal strength and one CPCV setting. Other designs can give other results. Arian, Norouzi Mobarekeh and Seco (2024) compare out-of-sample testing methods in a synthetic controlled environment, with other models, metrics and data; their results may differ from these. This use case shows that CPCV alone does not remove selection bias, not that it is never better.

**Conclusion to report:** "In 200 simulated repeats per scenario, choosing the best of 55 models by CPCV was as optimistic as choosing by walk-forward: with no signal, the winner looked like a Sharpe ratio of 0.55–0.59 and earned 0.02–0.03 on new data, and its 9 CPCV paths were all positive in 78% of repeats. CPCV picked the real feature more often (93.5% against 88%), with no difference in what the winner earned. Changing the split did not correct for the search. We use walk-forward to estimate live behaviour, and the Deflated Sharpe Ratio and PBO, with every model counted, to decide whether a result survives the search."

## References

- M. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley, ch. 12 "Backtesting through Cross-Validation" (12.2 walk-forward, 12.4 CPCV, 12.5 how CPCV addresses backtest overfitting).
- D. H. Bailey, J. M. Borwein, M. López de Prado, Q. J. Zhu (2017), "The Probability of Backtest Overfitting", *Journal of Computational Finance* 20(4).
- H. Arian, D. Norouzi Mobarekeh, L. Seco (2024), "Backtest overfitting in the machine learning era: A comparison of out-of-sample testing methods in a synthetic controlled environment", *Knowledge-Based Systems* 305, 112477.
