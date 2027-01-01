---
name: purged-cross-validation
description: Chooses, builds and checks cross-validation for financial machine learning, following AFML ch. 7 and 12 - why shuffled and plain k-fold leak when labels overlap in time and features are serially correlated, purging, the embargo, purged k-fold, walk-forward, and combinatorial purged CV (CPCV) with its backtest paths, and which to use for model development, hyper-parameter tuning, feature importance or backtesting. Builds purged and embargoed train/test splits from label start and end times, and audits any existing split (scikit-learn KFold, TimeSeriesSplit, custom folds) for leakage. Use when choosing a validation scheme, when cross-validating or tuning (GridSearchCV) a model on time-series, triple-barrier or other overlapping labels, when CV scores look too good or keep rising with the number of folds, when setting an embargo, or when a backtest needs more than one path.
---

# Purged cross-validation

**Question this answers:** does the score come from the model, or from test information that leaked into training?

Cross-validation (CV) estimates how a model does on data it was not fitted on. In finance, standard k-fold CV fails for two reasons (López de Prado, 2018, 7.3):
1. **Leakage:** observations are not IID. Labels overlap in time and features are serially correlated, so the training set carries information about the test set. This skill fixes that.
2. **Selection bias:** the same test data is used again and again while developing the model. No split fixes that; count the trials (`selection-bias-check`).

The book is blunt: "Overfitting will take place, and CV will not be able to detect it. In fact, CV will contribute to overfitting through hyper-parameter tuning" (7.1).

**Where it sits:** after labels and sample weights (`labeling-methods`, AFML ch. 3–4) and features (`stationary-features`, ch. 5). Every later step scores models with it: ensembles (`ensemble-methods`, ch. 6), feature importance (`feature-importance`, ch. 8), hyper-parameter tuning (`hyperparameter-tuning`, ch. 9), backtesting (ch. 12). Whether each input was known at decision time is a separate check (`point-in-time-audit`).

**Terms used here:**
- **Label span:** the interval [t₀, t₁] a label depends on, e.g. from the event to the first barrier touch.
- **Overlap:** two labels overlap if their spans share time.
- **Purge:** remove from training every label that overlaps a test label.
- **Embargo:** also remove training observations that start right after a test window.
- **Fold:** one contiguous block of test observations, in time order.
- **Path:** one full set of out-of-sample forecasts covering every observation once (ch. 12).

## 1. How leakage happens (AFML 7.3)

- Serially correlated feature: X_t ≈ X_t+1. Labels built on overlapping data: Y_t ≈ Y_t+1. Put t in training and t+1 in the test set, and the model can "predict" Y_t+1 from its memory of Y_t, "even if X is an irrelevant feature".
- The book's condition: leakage needs (X_i, Y_i) ≈ (X_j, Y_j). Overlapping features alone, or correlated labels alone, are not enough.
- Leakage makes a real signal look a bit better. The harm is with irrelevant features: it creates false discoveries.
- **Shuffled k-fold is the worst case.** Every test observation has overlapping neighbours in training. In our audit of scikit-learn's `KFold(5, shuffle=True)` on 500 labels spanning 11 bars each, 91–100% of each training set overlapped a test label. Roughly, a fraction 1 − (1 − 1/k)^(2h) does, for k folds and labels looking h bars ahead.
- **Plain (unshuffled) k-fold leaks only at the fold edges:** about h labels on each side of every test fold. Less, but not zero.

The book lists two remedies, and they combine:
1. **Drop the overlapping training labels** (purge; section 3).
2. **Make the model unable to exploit a leak:** early stopping of the base estimators, and bagging with `max_samples` set to the average uniqueness or with the sequential bootstrap (`ensemble-methods`).

## 2. Choose the scheme

| Purpose | Scheme | Why |
|---|---|---|
| Model development: compare models, features, labels; ensembles; feature importance (ch. 8) | **Purged k-fold with embargo** (7.4) | Each fold trains on most of the data; overlap removed |
| Hyper-parameter tuning (`hyperparameter-tuning`, ch. 9) | **Purged k-fold inside the search** (e.g. `GridSearchCV(cv=...)` with purged splits), then an outer evaluation the search never saw (nested CV: Varma & Simon, 2006; Cawley & Talbot, 2010) | Tuning on leaky folds selects the parameters that leak best (7.1) |
| A historical simulation you can reconcile with paper trading | **Walk-forward**, purged, no embargo needed (12.2) | Only the past is used; one path, the real one |
| A backtest that should not depend on one historical path | **CPCV** (12.4) | Many paths, so a distribution of the Sharpe ratio, not one number |
| "How would the strategy do in a period like X?" | **CV with X as the test fold** (12.3) | A scenario, not a history; train on everything else, purged and embargoed |
| The final check before going live | **A later, untouched hold-out**, used once | Every other score has been looked at many times |

- **Plain k-fold is fine only when labels don't overlap and features carry no information across folds.** In our simulation, one-bar-ahead labels (whose returns don't overlap) showed no leak under any scheme (section 6). In time-series statistics, Bergmeir, Hyndman & Koo (2018) show standard k-fold is valid for purely autoregressive models "provided the models considered have uncorrelated errors"; that is a narrow case, not the rule for trading labels.
- **Never shuffle** time-ordered observations before k-fold (7.3; exercise 7.1).
- **Walk-forward is not automatically safe.** It still needs purging: a label that starts before the test window but ends inside it is a leak (12.2: "t1.index falls within the training set, but t1.values fall within the testing set"). And it has its own problems (12.2.1): one path, easy to overfit; results depend on the order of the data; early decisions use little data.
- **Related methods in statistics:** h-block CV removes the h observations before and after each test point (Burman, Chow & Nolan, 1994); hv-block CV tests a block of observations instead of one and is consistent for model selection under stationarity (Racine, 2000). Purging differs in using each label's real span, not a fixed h.

## 3. Purging and the embargo (AFML 7.4)

**Purge.** A training label overlaps a test label if either starts inside the other's span (the book's three conditions, 7.4.1). Purge on both sides of every test fold.
- **Touching labels:** Snippet 7.1 treats closed intervals, so a label ending exactly when a test label starts is purged; Snippet 7.3 keeps it. The helper purges it by default (`endpoint_overlap: true`). Set it to false only when the two labels share no random draw, e.g. close-to-close returns over adjacent bars.
- **Cost:** each fold loses about one label span of training data on each side. With long labels and many folds that is a lot (the helper reports `lost_to_purge_and_embargo`). Use fewer folds, not no purge.

**Embargo.** Purging removes label overlap. Serially correlated features can leak past that, so also drop training observations that start within h of the end of a test window (7.4.2).
- **Only after the test fold, not before:** training labels that ended before the test started held information that "was available at the testing time".
- **How long:** the book suggests "A small value h ≈ .01T often suffices", checked by confirming that performance "does not improve indefinitely by increasing k → T". Snippet 7.3 counts h in observations; with event-sampled or irregular bars, set it as a duration instead.
- **A practical floor (our reasoning, not the book's):** a training observation whose feature lookback window reaches back into the test period has features computed partly from test data. An embargo at least as long as the longest feature lookback removes those.
- Walk-forward needs no embargo: training always precedes the test (12.2).

**The k check (7.4.1).** If CV scores keep rising as you increase the number of folds k, the extra scores come from leaks: more folds means more fold edges, and more overlapping neighbours in training. Some rise is legitimate (each fold trains on more data), but it should level off. Section 6 shows what this looks like.

## 4. Walk-forward and CPCV (AFML ch. 12)

**Walk-forward (12.2):** train on everything that ended before the test fold, test, roll forward. The first fold is never tested. A rolling window (`max_train`) keeps only recent data.

**CPCV (12.4):** split T observations into N groups in time order (the first N − 1 groups have ⌊T/N⌋ observations, the last takes the rest). Every choice of k test groups is one split:
- number of splits: C(N, k);
- number of paths: φ[N, k] = (k/N)·C(N, k) = C(N − 1, k − 1);
- each split trains on a fraction 1 − k/N of the data before purging; the book assumes k ≤ N/2.
- **k = 1** is ordinary purged k-fold (one path). **k = 2** gives N − 1 paths while training on 1 − 2/N of the data. For a target number of paths φ with k = 2, set N = φ + 1.
- Each path gives one Sharpe ratio, so CPCV yields a distribution instead of one number. The paths share training data, so they are correlated: the variance of their mean is φ⁻¹σ²(1 + (φ − 1)ρ) (12.5), and it does not shrink to zero with more paths unless ρ does.
- Which test forecast goes in which path follows the book's Figure 12.2; the helper returns the assignment.
- Picking the best of many strategies by CPCV is still selection: measure the Probability of Backtest Overfitting with `selection-bias-check`.

## 5. Scores from the folds

- **Metric (9.4):** the book prefers negative log loss to accuracy for investment models: accuracy ignores how confident a wrong call was, and position size follows confidence. Weighted by the sample weights, log loss tracks PnL more closely. For meta-labelling with many negatives, the book uses F1 (9.2).
- **Sample weights in the score:** pass them to both `fit` and the scorer. In current scikit-learn (metadata routing, since 1.4) `cross_validate`/`cross_val_score` take `params={"sample_weight": w}`; with `sklearn.set_config(enable_metadata_routing=True)`, a scorer built with `make_scorer(...).set_score_request(sample_weight=True)` and an estimator with `.set_fit_request(sample_weight=True)` receive them. The book's `cvScore` (Snippet 7.4) does the same by hand.
- **Fold scores are not independent.** Their naive standard error is too small: the usual CV confidence intervals "may have coverage far below the desired level" (Bates, Hastie & Tibshirani, 2024); no unbiased estimator of k-fold CV's variance exists (Bengio & Grandvalet, 2004). Treat the spread across folds as a rough guide.
- **Compare with a constant forecast** (always the majority class), scored on the same folds. A model at that level has learned nothing, whatever the CV number looks like.

## 6. What leakage looks like: our simulation

Not from the book. scikit-learn 1.6.1 random forests (100 trees) on targets with **no signal**:
- **Data:** a random walk of 3,000 bars; features are trailing 5-, 20- and 60-bar returns and a 20-bar volatility; a label at every bar, the sign of the return over the next h bars.
- **CV:** the first 70% of bars. Folds in time order except "shuffled". "Purged" drops training labels that overlap the test fold; "embargo" adds 30 bars (1% of T); walk-forward trains only on labels that ended before the fold.
- **Reference:** a model fitted on the first 70% and tested on the last 30%.
- **Scale:** each cell is the median of 8 series.

Labels spanning 21 bars (h = 20); the later test scored 0.492:

| Folds k | Shuffled | Plain, in order | Purged | Purged + embargo | Walk-forward |
|---:|---:|---:|---:|---:|---:|
| 3 | 0.682 | 0.510 | 0.515 | 0.512 | 0.515 |
| 5 | 0.682 | 0.515 | 0.511 | 0.505 | 0.514 |
| 10 | 0.694 | 0.523 | 0.519 | 0.522 | 0.512 |
| 20 | 0.701 | 0.522 | 0.515 | 0.517 | 0.506 |
| 40 | 0.706 | 0.528 | 0.515 | 0.516 | 0.506 |

Labels spanning 2 bars (h = 1): every scheme scored between 0.495 and 0.511 at every k, and the later test 0.508.

So:
- **Shuffled k-fold found a 68–71% "edge" in pure noise,** and it grew with k, as the book predicts for leaky CV (7.4.1).
- **Plain k-fold in time order leaked a little** (0.510 rising to 0.528 as k grew): only the labels at fold edges overlap, and more folds mean more edges. The rise is small next to the fold-to-fold noise here; it would not stand out in one run.
- **Purged, purged + embargo and walk-forward stayed within about 0.02 of 0.5 and did not trend with k.**
- **The embargo made no measurable difference here.** These features only look back, and the target has no memory beyond the label, so purging already removed the leak. The embargo protects against memory that outlasts the label; this test does not have any, so it cannot show the embargo's value.
- **With 2-bar labels nothing leaked,** shuffled included: leakage needs overlap.
- This shows the schemes are not inflated when there is no signal. It does not measure how accurate they are when there is one.

## 7. The book's code on current libraries

Checked on pandas 3.0.2 and scikit-learn 1.6.1:
- **Snippet 7.1** (`getTrainTimes`) fails: `Series.iteritems` was removed in pandas 2.0 (use `.items()`).
- **Snippet 7.2** (`getEmbargoTimes`) fails: `Series.append` was removed in pandas 2.0 (use `pd.concat`).
- **Snippet 7.3** (`PurgedKFold`) raises `KeyError` with a datetime index, the book's intended use: on pandas 3, `self.t1[test_indices]` treats the integers as index labels, not positions. Use `self.t1.iloc[test_indices]`.
- **Snippet 7.3 bug (any version):** if no label in a test fold ends after the start of the fold's last observation (e.g. the last fold, when labels are cut off at the end of the data), the observations from that point on (less the embargo) are put in both the training and the test set. The helper never does this, and its `audit` catches it.
- **Snippet 9.1** fails: `GridSearchCV(iid=...)` was removed in scikit-learn 0.24.
- **`cross_val_score(fit_params=...)`** was removed in 1.6; use `params=`.
- **The two bugs cited in 7.5:**
  - issue 6231 (scorers don't know `classes_`, so log loss can fail when a test fold lacks a class) is still open: pass `labels=` to `log_loss` yourself, as Snippet 7.4 does;
  - the book describes issue 9144 as scoring without sample weights. That issue is actually about `neg_log_loss` failing when not all labels are predicted; it was closed as a duplicate of 6231. Weighted scoring was issue 4632, resolved by metadata routing (above).
- **`TimeSeriesSplit(gap=g)`** (since 0.24) is walk-forward that drops g observations between train and test. For fixed-horizon labels sampled every bar, purging is g = h; with variable spans it is not enough. Audit it with the helper.

## 8. The helper

Standard library only. Run it from this skill's directory; don't read the code (if you need the full schema, read only the docstring at the top of `scripts/purged_cv.py`):

```bash
python3 -I scripts/purged_cv.py < cv.json
```

On bad input it prints `{"error": "..."}` to stderr and exits 2; unknown keys are refused. Read the message, fix the input, rerun.

**Observations** (one of):
- `"labels": {"start": [...], "end": [...]}`: each label's span, sorted by start. Numbers in one unit (bar index, epoch seconds), or ISO 8601 with a UTC offset, or `{"epoch": ..., "unit": "ms"}`. With `labeling-methods` triple-barrier output, `start` is the event time and `end` is `t1`.
- `"fixed_horizon": {"n_observations": T, "horizon": h}`: label i spans bars [i, i + h].

**Build splits:**

```json
{"labels": {"start": ["2025-01-06T01:00:00Z", "..."], "end": ["2025-01-06T09:00:00Z", "..."]},
 "split": {"scheme": "kfold", "n_splits": 5, "embargo": {"duration": 172800},
           "return_indices": true}}
```

- `scheme`: `"kfold"` (`n_splits`, optional `embargo`), `"walk_forward"` (`n_splits`, optional `max_train`), `"cpcv"` (`n_groups`, `n_test_groups`, optional `embargo`).
- `embargo`: `{"observations": n}`, `{"fraction": 0.01}` (int(T × f) observations, as Snippet 7.3) or `{"duration": d}` (in the label-time unit; seconds for timestamps).
- `return_indices: true` adds `train_ranges` and `test_ranges` per split: inclusive `[first, last]` position runs. To use them in scikit-learn:

```python
import numpy as np
def expand(r): return np.concatenate([np.arange(a, b + 1) for a, b in r])
cv = [(expand(s["train_ranges"]), expand(s["test_ranges"])) for s in out["split"]["splits"]]
GridSearchCV(model, grid, cv=cv)   # any scikit-learn cv= accepts a list of (train, test)
```

**Audit existing splits:**

```json
{"labels": {"start": [...], "end": [...]},
 "audit": {"splits": [{"train": [...], "test": [...]}], "embargo": {"observations": 30}}}
```

From scikit-learn: `[{"train": tr.tolist(), "test": te.tolist()} for tr, te in cv.split(X)]`, with X in the same order as the labels.

**What to read in the output:**
- `observations.label_span_in_observations`: how many later observations start while a label is open (median, max). This is how far leakage reaches in observations.
- `split.splits[]`: per split, `test_positions`, `test_windows` (the time span purged around), `n_train`, `n_purged`, `n_embargoed`; CPCV adds `test_groups`, and `split` adds `groups`, `n_paths` and `paths` (a list of `[group, split]` pairs per path, 0-based).
- `split.train_fraction` and `lost_to_purge_and_embargo`: how much training data the scheme keeps.
- `audit.splits[]`: `in_train_and_test`, `train_overlapping_test`, `train_in_embargo` (with an `embargo`), `test_blocks` (many blocks means shuffled), `train_after_test`, `clean_train`, `leak`.
- `warnings`: act on every one.

## 9. Workflow (copy this checklist)

```text
- [ ] Label spans (start, end) for every observation (labeling-methods)
- [ ] Choose the scheme for the purpose (section 2)
- [ ] Embargo: at least the longest feature lookback; 1% of T as the book's start
- [ ] Build the splits with the helper; note the data lost to purging
- [ ] Audit any split built elsewhere (scikit-learn, a library, a colleague's code)
- [ ] Score with sample weights in both fit and scorer; log loss (F1 for meta-labels)
- [ ] Compare with a constant forecast on the same folds
- [ ] Rerun with a larger k: scores should level off, not keep rising
- [ ] Tune inside purged folds; evaluate on folds or a period the tuning never saw
- [ ] Count every configuration tried as a trial (selection-bias-check)
- [ ] Report (section 10)
```

## 10. Report

- the scheme and why (section 2); k, or N and k for CPCV, and the number of paths;
- the embargo and how it was chosen; `endpoint_overlap`;
- the share of training data lost to purging and embargo;
- the scores per fold or path, the metric, the constant-forecast score, and the spread (not a naive standard error);
- the k check, if run;
- the audit result for any externally built split;
- the number of configurations tried.

## References

- M. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley:
  - ch. 7 "Cross-Validation in Finance": 7.1 Motivation; 7.2 The Goal of Cross-Validation; 7.3 Why K-Fold CV Fails in Finance; 7.4 A Solution: Purged K-Fold CV (7.4.1 Purging the Training Set, 7.4.2 Embargo, 7.4.3 The Purged K-Fold Class); 7.5 Bugs in Sklearn's Cross-Validation; Snippets 7.1–7.4; exercises 7.1–7.5;
  - ch. 9: 9.2 Grid Search Cross-Validation (Snippet 9.1); 9.4 Scoring and Hyper-parameter Tuning;
  - ch. 12 "Backtesting through Cross-Validation": 12.2 The Walk-Forward Method; 12.3 The Cross-Validation Method; 12.4 The Combinatorial Purged Cross-Validation Method; 12.5 How CPCV Addresses Backtest Overfitting.
- D. H. Bailey, J. M. Borwein, M. López de Prado, Q. J. Zhu (2017), "The Probability of Backtest Overfitting", *Journal of Computational Finance* 20(4), 39–69.
- P. Burman, E. Chow, D. Nolan (1994), "A Cross-Validatory Method for Dependent Data", *Biometrika* 81(2), 351–358.
- J. Racine (2000), "Consistent Cross-Validatory Model-Selection for Dependent Data: hv-Block Cross-Validation", *Journal of Econometrics* 99(1), 39–61.
- C. Bergmeir, R. J. Hyndman, B. Koo (2018), "A Note on the Validity of Cross-Validation for Evaluating Autoregressive Time Series Prediction", *Computational Statistics & Data Analysis* 120, 70–83.
- S. Varma, R. Simon (2006), "Bias in Error Estimation When Using Cross-Validation for Model Selection", *BMC Bioinformatics* 7, 91.
- G. C. Cawley, N. L. C. Talbot (2010), "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation", *Journal of Machine Learning Research* 11, 2079–2107.
- S. Bates, T. Hastie, R. Tibshirani (2024), "Cross-Validation: What Does It Estimate and How Well Does It Do It?", *Journal of the American Statistical Association* 119(546), 1434–1445.
- Y. Bengio, Y. Grandvalet (2004), "No Unbiased Estimator of the Variance of K-Fold Cross-Validation", *Journal of Machine Learning Research* 5, 1089–1105.
- scikit-learn: issues 6231 (open), 9144 (closed as a duplicate of 6231) and 4632 (weighted scoring; metadata routing in `cross_validate`, 1.4); `TimeSeriesSplit(gap=)` and `GridSearchCV(iid=)` removal, 0.24; `fit_params` removed from `cross_val_score`, 1.6. pandas 2.0 removed `Series.iteritems` and `Series.append`.

Further reading (background, not cited above):

- D. H. Bailey, J. M. Borwein, M. López de Prado, Q. J. Zhu (2014), "Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on Out-of-Sample Performance", *Notices of the American Mathematical Society* 61(5), 458ff.
- M. Stone (1974), "Cross-Validatory Choice and Assessment of Statistical Predictions", *Journal of the Royal Statistical Society B* 36(2), 111–133.
- R. Kohavi (1995), "A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection", *IJCAI-95*, vol. 2, 1137–1144.
- S. Arlot, A. Celisse (2010), "A Survey of Cross-Validation Procedures for Model Selection", *Statistics Surveys* 4, 40–79.
- C. Bergmeir, J. M. Benítez (2012), "On the Use of Cross-Validation for Time Series Predictor Evaluation", *Information Sciences* 191, 192–213.
- L. J. Tashman (2000), "Out-of-Sample Tests of Forecasting Accuracy: An Analysis and Review", *International Journal of Forecasting* 16(4), 437–450.
- R. J. Hyndman, G. Athanasopoulos (2021), *Forecasting: Principles and Practice*, 3rd ed., OTexts: 5.10 Time series cross-validation.
- C. Nadeau, Y. Bengio (2003), "Inference for the Generalization Error", *Machine Learning* 52(3), 239–281.
- D. R. Roberts et al. (2017), "Cross-Validation Strategies for Data with Temporal, Spatial, Hierarchical, or Phylogenetic Structure", *Ecography* 40(8), 913–929.
