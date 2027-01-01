# Use case 18: A random forest that scores 64% on a target with nothing to find

**Skill:** [`ensemble-methods`](../skills/ensemble-methods/SKILL.md)
**Input:** [`examples/ensemble-methods.json`](../examples/ensemble-methods.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A researcher fits a bagged tree ensemble to predict whether the price will be higher in 20 bars, and its out-of-bag accuracy is 64.5%. A label is made at every bar, so each label spans 21 bars and overlaps its neighbours.

The data is synthetic, so the truth is known:
- **Prices are a random walk** (sd 1% per bar, 1,600 bars). The direction over the next 20 bars can't be predicted from anything.
- **Features:** returns over the last 5, 20 and 60 bars, and the sd of the last 50 returns.
- **The ensemble:** 40 classification trees (depth 6, at least 5 rows per leaf, 2 of the 4 features tried at each split), each fitted on a full-size bootstrap sample of the first 1,000 labels, like a random forest. The generator builds them in plain Python.
- **Scores computed by the generator:** the out-of-bag accuracy; purged 5-fold CV of the same recipe (folds in time order, training labels that overlap the test fold removed); the trees' probabilities on the 500 later labels that start after the last training label ends.

## Ask Claude

> Use ensemble-methods on this forest. Is the 64.5% real, and would more trees or a different setup help?

```text
python3 -I skills/ensemble-methods/scripts/ensemble.py < examples/ensemble-methods.json
```

## What the helper reports

**Out-of-bag vs. purged CV:**

| Score | Accuracy |
|---|---:|
| Out-of-bag | 0.645 |
| Purged 5-fold CV (mean of 0.54, 0.505, 0.495, 0.44, 0.53) | 0.502 (naive standard error 0.018) |
| Gap | 0.143, **8.2 naive standard errors** |

Fold scores are dependent, so the standard error is only a rough guide (Bengio & Grandvalet, 2004). A gap of 0.14 is large by any measure.

**On the 500 later labels:**

| | Accuracy at 0.5 | Brier score |
|---|---:|---:|
| Ensemble of 40 trees | 0.490 | 0.2573 |
| Mean single tree | 0.507 | 0.2950 |
| Best single tree (best in each column, possibly different trees) | 0.582 | 0.2546 |
| Always the more frequent outcome / constant forecast | 0.524 | 0.2494 |

The last row uses the later labels' own outcome share, so it is a slightly optimistic reference.

**Plan from the labels:** mean uniqueness 0.049, so the book's `max_samples` would be 0.049: 49 of the 1,000 labels per tree.

**What averaging did:** the trees disagree on the same label by a variance of 0.039 (`within_obs_spread`), far from 0, so they are not copies of each other despite the overlap, likely helped by trying 2 of the 4 features at each split. Averaging removed an ambiguity of 0.0377 from the mean tree's Brier score (0.2950 − 0.0377 = 0.2573). Unlimited trees would lower it by about 0.001 more, in expectation (`limit_gain`).

**Warnings:** labels overlap (mean uniqueness 0.049); each tree would see only 49 labels at that `max_samples`; one tree beats the ensemble; no detectable skill against a constant forecast; accuracy no better than the majority outcome; out-of-bag inflated against purged CV.

## How to read it

- **The 64.5% is an artefact.** The target is unpredictable, and purged CV (50.2%) and the later labels (49.0%, below the 52.4% of always guessing the majority) agree. The out-of-bag score is inflated because each left-out label has near-copies — neighbours sharing 20 of its 21 bars — inside the trees' training samples (AFML 6.3.3).
- **Averaging did its job, on variance only.** The ensemble's Brier score is well below the mean tree's (0.257 against 0.295): bagging removed variance, as 6.3.1 says. But it is still worse than a constant forecast, because there is no signal to keep. Bagging can't create signal.
- **The best tree is luck.** The target is unpredictable, so the best tree's 58.2% is chance. The 500 later labels overlap too, so they carry far less information than 500 independent ones, and the best of 40 trees stands out by more than a count of 500 suggests. Picking it would be a selection effect (`selection-bias-check`).
- **Training vs. CV would likely have said "variance".** Flexible trees tend to fit training labels much better than they do in CV, the symptom of variance (training accuracy is not reported here). The test that separates it from noise is section 2, step 2 of the skill: purged CV stays at the constant forecast however the trees are averaged or constrained. Here the error is noise, so more trees, `max_samples` or boosting won't create skill. In the skill's simulation (section 4), `max_samples` and a leaf floor reduced the out-of-bag inflation but did not remove it.

**Conclusion to report:** "The forest's out-of-bag accuracy of 64.5% is not evidence of skill. With labels overlapping (mean uniqueness 0.049), purged 5-fold CV gives 50.2%, 14 points lower (about 8 naive standard errors), and the 500 later labels give 49.0% against 52.4% for always predicting the majority outcome. Averaging 40 trees lowered the Brier score from 0.295 to 0.257, but not below the 0.249 of a constant forecast. We find no detectable predictive signal in these features (the data was built with none), and report purged CV, not out-of-bag scores."
