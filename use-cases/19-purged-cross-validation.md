# Use case 19: Half of every training set overlaps the test set

**Skill:** [`purged-cross-validation`](../skills/purged-cross-validation/SKILL.md)
**Input:** [`examples/purged-cross-validation.json`](../examples/purged-cross-validation.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A researcher has 863 event-based labels and wants to cross-validate a classifier on them. Their first attempt was scikit-learn's `KFold(5, shuffle=True)`, the default in many tutorials. The second was plain `KFold(5)` in time order. Which is safe, and what should be used instead?

The data is synthetic:
- **Prices:** a random walk of 6,000 hourly bars (sd 0.5% per bar).
- **Events:** a symmetric CUSUM filter fires when the cumulative return since the last event reaches ±1% (`bar-sampling-methods`): 863 events.
- **Labels:** each runs from its event to the first touch of ±1.5% or 48 bars, whichever comes first (a triple barrier, `labeling-methods`). So spans vary, and a label is often still open when the next events fire.
- **The input** holds the label start and end times, a request for purged 5-fold splits with a 48-hour embargo, and the two splits the researcher tried (5 shuffled, 5 plain), for auditing.

## Ask Claude

> Use purged-cross-validation on these labels. Do my shuffled and plain 5-fold splits leak, and what should I use instead?

```text
python3 -I skills/purged-cross-validation/scripts/purged_cv.py < examples/purged-cross-validation.json
```

## What the helper reports

**The labels:** while a label is open, a median of 1 and at most 9 later events start (`label_span_in_observations`).

**Audit of the researcher's splits** (training labels that overlap a test label):

| Split | Training set | Overlapping a test label | Share |
|---|---:|---:|---:|
| Shuffled, fold 1 | 690 | 353 | 51% |
| Shuffled, fold 2 | 690 | 365 | 53% |
| Shuffled, fold 3 | 690 | 374 | 54% |
| Shuffled, fold 4 | 691 | 373 | 54% |
| Shuffled, fold 5 | 691 | 378 | 55% |
| Plain, folds 1–5 | 690–691 | 1, 4, 3, 4, 2 | under 1% |

All 10 splits are flagged as leaking. The shuffled ones are also flagged as scattered: each test set is broken into about 138 separate blocks.

**Purged 5-fold with a 48-hour embargo** (the `split` section):

| Fold | Test | Train | Purged | Embargoed |
|---:|---:|---:|---:|---:|
| 1 | 173 | 683 | 1 | 6 |
| 2 | 173 | 677 | 4 | 9 |
| 3 | 173 | 683 | 3 | 4 |
| 4 | 172 | 681 | 4 | 6 |
| 5 | 172 | 689 | 2 | 0 |

At most 1.9% of a training set is lost (1.1% on average). The last fold has nothing after it to embargo.

**Other schemes on the same labels** (the same input with a different `split` section, and an audit of scikit-learn's `TimeSeriesSplit`):
- **CPCV with 6 groups, 2 in test:** 15 splits and 5 backtest paths. Each split trains on 64–65% of the data (67% before purging and embargo).
- **Walk-forward, 5 folds:** 4 tested folds, training on 172, 344, 518 and 689 labels. 1 or 2 are purged each time, because they were still open when the test fold began.
- **`TimeSeriesSplit(5)`** leaks 1–3 labels per split with `gap=0`, still leaks with `gap=1` and `gap=2`, and is clean from `gap=5`. The longest label spans 9 later events, so a gap of 9 would be the safe choice without checking.

## How to read it

- **Shuffled k-fold is unusable here.** More than half of every training set overlaps a test label. The book's exercise 7.1 asks exactly this. With a flexible model this inflates the score even on features with no signal: in the skill's simulation (section 6), a random forest scored 68–71% on pure noise with shuffled folds.
- **Plain k-fold leaks only at the fold edges,** 14 labels out of about 3,450 training rows across the five folds. It is small here because labels are short relative to the folds. With longer labels, more folds, or a very flexible model, it grows. There is no reason to keep it when purging costs about 1% of the data.
- **Purged k-fold with an embargo costs almost nothing here** and removes the overlap. Use it for model development and tuning. The embargo length (48 hours, the longest label) should also cover the longest feature lookback.
- **For a backtest,** walk-forward gives the single historical path; CPCV gives 5 paths, so a distribution of Sharpe ratios. Both keep purging.
- **`TimeSeriesSplit` needs a gap chosen from the labels,** not a guess. With event-based labels, spans counted in observations vary; audit the split.

**Conclusion to report:** "Shuffled 5-fold CV leaks: 51–55% of each training set overlaps a test label. Plain 5-fold leaks only at fold edges (14 labels in total). We use purged 5-fold CV with a 48-hour embargo, which drops at most 1.9% of a training set, for model development, and report the scheme, embargo and data lost with every score."
