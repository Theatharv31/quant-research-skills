# Use case 21: Accuracy and log loss pick different trees

**Skill:** [`hyperparameter-tuning`](../skills/hyperparameter-tuning/SKILL.md)
**Input:** [`examples/hyperparameter-tuning.json`](../examples/hyperparameter-tuning.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A researcher is tuning a bagged-tree model whose probability will set the position size. They tried five settings, from shallow trees with large leaves to fully grown trees, and must choose one.

The data is synthetic:
- 1,200 independent observations, so contiguous folds need no purging.
- Six standard normal features. The label is the sign of a return that depends on two features and an interaction; the other three features are noise.
- Each observation's weight is the size of its return, as with AFML ch. 4 weights from absolute returns.

Each setting has out-of-fold probabilities from 5 folds. The researcher also wants 20 random candidates for a wider search.

## Ask Claude

> Use hyperparameter-tuning: which setting should I use? Positions are sized by the probability.

```text
python3 -I skills/hyperparameter-tuning/scripts/tuning.py < examples/hyperparameter-tuning.json
```

## What the helper reports

All scores are weighted by the return sizes.

| Setting (15 trees) | Log loss (s.e.) | Accuracy | Brier | Mean top probability | Log loss from confident misses |
|---|---:|---:|---:|---:|---:|
| depth 2, leaf 50 | 0.628 (0.007) | 0.684 | 0.218 | 0.58 | 0% |
| depth 4, leaf 20 | 0.603 (0.007) | 0.696 | 0.207 | 0.61 | 0% |
| depth 6, leaf 5 | 0.583 (0.005) | **0.710** | 0.198 | 0.65 | 2% |
| depth 10, leaf 2 | **0.565** (0.007) | 0.708 | **0.190** | 0.71 | 16% |
| depth 16, leaf 1 | 0.591 (0.010) | 0.689 | 0.199 | 0.71 | 20% |
| Base-rate forecast | 0.696 | 0.473 | 0.251 | | |

- **Winners:** log loss, Brier and F1 pick depth 10; accuracy picks depth 6.
- **Gain of the best over the base-rate forecast:** 0.131 in log loss, 19 standard errors.
- **Within one standard error of the best:** only depth 10.
- **Sampler:** 20 candidates; with 5 folds that is 100 fits, or 101 with the refit.
- **Warnings:**
  - accuracy and log loss disagree;
  - the best score is the maximum of 5 trials and is biased upward;
  - the 20 candidates are 20 more trials.

## How to read it

- **Sizing decides the score.** Positions grow with the probability, so the score must count confidence: log loss (AFML 9.4). Accuracy's pick, depth 6, is ahead by 0.2 percentage points, far less than the fold noise. Log loss separates the two by 0.018, more than two standard errors of either. The Brier score, which is bounded and so less driven by a few extreme forecasts, agrees with log loss.
- **Deeper is not always better.** Fully grown trees (depth 16, leaf 1) are as confident as depth 10 (mean top probability 0.71), but one fifth of their log loss comes from confident misses. They are confidently wrong more often, which is what costs money when size follows confidence.
- **There is something to tune.** The best setting beats the base-rate forecast by 19 standard errors. On data with no signal this gap is the first thing to vanish.
- **The score is still optimistic.** 0.565 is the best of 5 trials, and the 20 random candidates add 20 more. Report a nested-CV or later-period score, not this one, and pass the total trial count to `selection-bias-check`.

**Conclusion to report:** "Positions are sized by probability, so we tuned on sample-weighted log loss with 5 folds. Of 5 settings, depth 10 / leaf 2 scored best (0.565 vs 0.696 for the base-rate forecast). Accuracy preferred depth 6 by 0.2 points, within noise. Fully grown trees lost a fifth of their log loss to confident misses. The tuned score is optimistic (5 trials so far); performance will be reported from nested CV."
