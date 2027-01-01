---
name: ensemble-methods
description: Decides whether and how to ensemble a model, following AFML ch. 6 - the three sources of error (bias or underfitting, variance or overfitting, noise), bagging (bootstrap aggregation) and its variance formula, majority-vote accuracy, random forests, boosting, bagging vs. boosting on low signal-to-noise financial data, and how overlapping labels inflate out-of-bag scores. Plans the number of members and max_samples from label uniqueness, and diagnoses a bagged ensemble from its members' held-out predictions. Use when choosing between a single model, bagging, a random forest or gradient boosting (XGBoost, LightGBM), when diagnosing bias vs. variance or a model that overfits or underfits, when setting n_estimators, max_samples or max_features, when an out-of-bag score looks too good, or when combining several models' forecasts (stacking, averaging).
---

# Ensemble methods

**Question this answers:** which error is the model suffering from, will an ensemble reduce it, and is the ensemble's score real?

An ensemble combines many learners of the same algorithm into one that performs better than any of them. Ensembles help reduce bias and/or variance (López de Prado, 2018, section 6.2). They cannot reduce noise. In finance, overfitting "is often a greater concern than underfitting" because of the low signal-to-noise ratio (6.6). Overlapping labels also inflate the out-of-bag score used to judge an ensemble (6.3.3).

**Where it sits:** after labels and sample weights (`labeling-methods`, AFML ch. 3–4) and stationary features (`stationary-features`, ch. 5); before feature importance (`feature-importance`, ch. 8), hyper-parameter tuning (`hyperparameter-tuning`, ch. 9) and the backtest (`selection-bias-check`). Every score here comes from purged cross-validation (ch. 7; `purged-cross-validation`).

**Terms used here:**
- **Member:** one fitted learner in the ensemble (a tree, an estimator).
- **σ², ρ (AFML 6.3.1):** a member's forecast variance and the mean correlation between members, both over the randomness of training at a fixed input. Not the noise variance σ²_ε of section 1.
- **ū:** mean label uniqueness (AFML 4.4), from `labeling-methods`.
- **Purged CV:** k-fold in time order, removing training labels that overlap the test fold, plus an embargo after it (AFML 7.4; `purged-cross-validation` builds the folds).
- **Constant forecast:** always predicting the majority class (or the mean outcome).

## 1. The three errors (AFML 6.2)

For y = f(x) + ε, with noise variance σ²_ε, the expected squared error of a fitted model f̂ splits into three parts. The expectation is over training sets and ε; the split is additive for squared error only (the book's equation in 6.2; Hastie, Tibshirani & Friedman, 2009, 7.3; Geman, Bienenstock & Doursat, 1992):

E[(y − f̂(x))²] = (E[f̂(x)] − f(x))² + V[f̂(x)] + σ²_ε

| Error | Cause (book's words) | What helps |
|---|---|---|
| **Bias** (underfit) | "unrealistic assumptions" | a more flexible model, better features; boosting (6.5) |
| **Variance** (overfit) | "sensitivity to small changes in the training set" | bagging, random forests (6.3–6.4); simpler members |
| **Noise** | unpredictable changes, measurement error; "the irreducible error" | nothing in the model: better labels or data |

## 2. Decide: answer in order

1. **Judge every score by purged CV,** never by out-of-bag or shuffled k-fold (section 4). Get ū from `labeling-methods` and run `plan.samples`.
2. **Compare purged CV with a constant forecast.** Training vs. CV does not separate variance from noise: a flexible learner on a target with nothing to find scores high in training and at the baseline in CV, exactly like variance.
   - **CV clearly above the constant forecast,** and it rises when you average (bag) or regularise → **variance**. Go to step 4.
   - **CV at the constant forecast** whatever you do → **noise** (or missing features). Stop. No ensemble fixes this. To be sure, refit with the labels shuffled in blocks longer than a label (a permutation null): CV should match it.
   - **CV above the constant forecast but low, and training low too** → **bias**. Go to step 5.
3. **Members no better than chance → stop.** If members are about equally accurate on every observation, a vote of members with accuracy p ≤ 1/k can't beat them (6.3.2). With unbalanced classes, use the most frequent class's share as the bar. Real members are better on some observations than others, and the vote can then gain or lose: Breiman (1996) shows aggregation helps where a member's most likely vote is right, and "poor predictors can be transformed into worse ones" elsewhere. The helper's `diagnose` measures the vote on your data.
4. **Variance → bag.** Averaging N members leaves variance σ²(ρ + (1 − ρ)/N), which never falls below σ²ρ (6.3.1). Bagging helps unstable learners (trees, subset selection in regression) and can slightly hurt stable ones such as nearest neighbours (Breiman, 1996). It works by smoothing hard decisions such as tree splits (Bühlmann & Yu, 2002).
   - **With overlapping labels (ū well below 1),** the book argues that full-size bootstrap samples repeat near-identical observations, so members become alike and bagging stops helping (6.3.3). Its remedies, best last (4.5): dropping overlapping labels (not advised), `max_samples = ū` or a small multiple of it (`BaggingClassifier`, and `RandomForestClassifier` in current scikit-learn, section 7), and the sequential bootstrap (4.5.1; not in scikit-learn).
   - **For random forests, 6.4 adds:** fewer features per split (`max_features`), a leaf-size floor (`min_weight_fraction_leaf`, e.g. 5%), `class_weight='balanced_subsample'`, and fitting on PCA components of the features.
   - **Pass the sample weights** from uniqueness and return attribution (AFML 4.4–4.6) to `fit`.
   - `diagnose` shows whether members really are alike (`within_obs_spread`) and whether more would help (`limit_gain`).
5. **Bias with a real signal → boosting, carefully.** AdaBoost (Freund & Schapire, 1997) and gradient boosting (Friedman, 2001) reduce bias and variance. But "correcting bias comes at the cost of greater risk of overfitting", and the book argues bagging is generally preferable in finance: overfitting is the bigger danger at low signal-to-noise, and bagging runs in parallel (6.6). Reweighting boosters also degrade under label noise (Dietterich, 2000). If you boost:
   - use shrinkage and row subsampling (Hastie et al., 10.12; Friedman, 2002), with the subsample sized with ū in mind, like `max_samples`;
   - choose the number of rounds on purged folds. Built-in early stopping on a random validation split (`validation_fraction`/`n_iter_no_change`, or random XGBoost/LightGBM eval sets) leaks across overlapping labels, and so does `oob_improvement_`.
6. **Too much data for one model → bag early-stopped members** (6.7): e.g. SVMs with a low `max_iter`, fitted in parallel. The variance early stopping adds "can be more than offset" by averaging enough independent members; any bias it adds stays.

## 3. The helper

Standard library only. Run it from this skill's directory; don't read the code (if you need the full schema, read only the docstring at the top of `scripts/ensemble.py`):

```bash
python3 -I scripts/ensemble.py < ensemble.json
```

On bad input it prints `{"error": "..."}` to stderr and exits 2; unknown keys are refused. Read the message, fix the input, rerun.

**Plan** (before fitting):

```json
{"plan": {
  "variance": {"sigma": 1.0, "rho": 0.5, "n_estimators": [1, 10, 100, 1000]},
  "vote": {"accuracy": 0.53, "classes": 2, "n_estimators": [1, 101, 1001]},
  "samples": {"uniqueness": 0.049, "n_observations": 1000}
}}
```

- `variance`: `sigma` only sets the scale (use 1 and read `share_of_single`). ρ can't be estimated from one fit; try a range (0.2, 0.5, 0.8). Returns `rows` (variance for each N), `floor_variance` (σ²ρ) and `n_within_10pct_of_floor`.
- `vote`: `accuracy` is one member's purged-CV accuracy. Returns, for each N, `book_snippet_6_1` and `plurality_accuracy` (section 5), and `book_min_n`, the book's "sufficiently large N", p/(p − 1/k)².
- `samples`: `uniqueness` is `labeling-methods`' `concurrency.mean_uniqueness` for the training labels; or pass that helper's `labels` list as `labels`. Returns `max_samples` and `draws_per_member`.

**Diagnose** (after fitting). Diagnose averaged ensembles only (bagging, random forests, equally weighted forecasts), not boosting stages: a boosted model is a weighted sum of its stages, not their average. For boosting, pass only `oob_score` and `cv_scores`.

```json
{"diagnose": {
  "kind": "probability",
  "members": [[0.52, 0.47, "..."], [0.61, 0.44, "..."]],
  "y": [1, 0, "..."],
  "oob_score": 0.645, "cv_scores": [0.54, 0.505, 0.495, 0.44, 0.53]
}}
```

- `members`: one list per member, with its predictions on the same observations held out from every member's training (a purged fold or a later period). From scikit-learn (checked on 1.6.1):
  - random forest: `[t.predict_proba(X_test)[:, 1].tolist() for t in rf.estimators_]`, with `y = (y_test == rf.classes_[1]).astype(int).tolist()`;
  - `BaggingClassifier`: `[e.predict_proba(X_test[:, f])[:, 1].tolist() for e, f in zip(bag.estimators_, bag.estimators_features_)]`;
  - regressors: `[t.predict(X_test).tolist() for t in model.estimators_]`;
  - for `"class"`, a forest's trees return class indices: `rf.classes_[t.predict(X_test).astype(int)].tolist()`.
- `kind`:
  - `"probability"`: binary, each member's probability of the class coded 1 in `y`. scikit-learn's forests and bagging average these probabilities.
  - `"value"`: regression.
  - `"class"`: predicted labels, any number of classes, as a hard vote.
  - For k > 2 classes, pass labels with `"class"`, or run `"probability"` once per class.
- `oob_score` and `cv_scores` use the same metric (a classifier's `oob_score_` is accuracy); set `"higher_is_better": false` for losses. `sizes` sets the ensemble sizes in the curve.

**What to read in the output** (`diagnose`):
- `within_obs_spread`: how much members disagree on the same observation, the σ²(1 − ρ) that more members average away. `cross_obs_corr` is not the book's ρ: it mostly reflects shared signal.
- `score` (with `y`):
  - `ensemble`, `mean_member`, `best_member`, `constant_forecast` (squared error; Brier for probabilities);
  - `ambiguity`: how much averaging removed (Krogh & Vedelsby, 1995: ensemble error = mean member error − ambiguity);
  - `curve`: the expected error with fewer members;
  - `limit_gain`: the expected further gain from unlimited members (expected, not a bound);
  - `accuracy_at_0_5` (probability).
- For `"class"`: `score.ensemble` (vote accuracy, ties split), `score.curve`, and `breiman` (strength, `rho_bar` and the error bound ρ̄(1 − s²)/s², Breiman, 2001, Theorem 2.3, which the paper calls likely loose).
- `oob_vs_cv`: `oob_better_by` (out-of-bag minus the mean CV score) and `gap_in_naive_se` (that gap over sd(cv_scores)/√folds). Fold scores are dependent, so this is a rough guide (Bengio & Grandvalet, 2004).
- `warnings`: act on every one.

## 4. Out-of-bag scores with overlapping labels

The book says redundant observations inflate out-of-bag accuracy, because bootstrap samples put near-copies of each out-of-bag observation in the bag: "ignore the out-of-bag accuracy results" and cross-validate without shuffling (6.3.3).

Our own simulation (not from the book) tested this with random forests (200 trees, scikit-learn 1.6.1) on a target with **no signal**:
- **Data:** a random walk of 3,000 bars with four trailing-return and volatility features, and a label at every bar (the sign of the return over the next h bars).
- **Fitting and CV:** the first 70% of bars, in 5 time-ordered folds. "Purged" removes training labels that overlap the test fold, with no embargo.
- **Test:** the remaining 30%. "Always-majority" is the majority share in this test period.
- **Scale:** each row is the median over 12 series.

| Label spans | Setting | Out-of-bag | Shuffled 5-fold | Purged 5-fold | Later test | Always-majority |
|---|---|---:|---:|---:|---:|---:|
| 2 bars (h = 1) | default | 0.497 | 0.500 | 0.499 | 0.499 | 0.507 |
| 6 bars (h = 5) | default | 0.636 | 0.630 | 0.502 | 0.496 | 0.511 |
| 21 bars (h = 20) | default | 0.698 | 0.692 | 0.499 | 0.488 | 0.528 |
| 21 bars | `max_samples` = 1/21 | 0.640 | 0.627 | 0.484 | 0.475 | 0.528 |
| 21 bars | `min_weight_fraction_leaf` = 0.05 | 0.624 | 0.619 | 0.491 | 0.471 | 0.528 |

So:
- The inflation grows with the overlap. Shuffled k-fold is inflated the same way, so agreement between the two proves nothing.
- `max_samples` = ū and a 5% leaf floor reduced the inflation but did not remove it. We did not test the sequential bootstrap, other values, or the book's rule of raising the leaf floor until out-of-bag matches out-of-sample k-fold accuracy (6.4).
- Purged CV was within 0.02 of the later test in every row. This shows it is not inflated when there is no signal; it does not measure its accuracy when there is one.

## 5. Majority voting: what Snippet 6.1 computes

Snippet 6.1 computes P[X > N/k], where X is the number of correct votes. The book calls this a necessary, non-sufficient condition for a correct vote; it is necessary only if ties count as losses. The helper also computes the exact plurality-vote accuracy (our addition). It assumes members are independent, each is right with the same probability p on every observation, wrong votes spread evenly over the other classes, and ties are split at random.
- **Two classes, odd N:** the two agree (N = 11, p = 0.55: both 0.633).
- **Even N:** the snippet drops ties, so it understates (N = 10: 0.504 against 0.621).
- **Three or more classes:** the snippet usually overstates, more as N grows (N = 100, p = 1/3, k = 3: 0.481 against 0.333; at chance the vote gains nothing). For small N divisible by k, ties make it understate (N = 3: 0.259 against 0.333).
- Real members are correlated and uneven, so measure the vote with `diagnose`.

## 6. Combining different models

This is not in AFML ch. 6, which defines an ensemble over one algorithm. Briefly:
- **Simple averages are hard to beat.** Combining forecasts often beats the best single model (Bates & Granger, 1969; Timmermann, 2006). Simple averages often beat estimated "optimal" weights, because of the error in estimating the weights (Smith & Wallis, 2009).
- **Stacking** fits a combiner on the members' out-of-fold predictions (Wolpert, 1992; Breiman, 1996, "Stacked Regressions"; Hastie et al., 8.8). With overlapping labels, those folds must be purged and embargoed, and the whole stack needs its own outer purged evaluation.
- Every model and weighting scheme tried is a trial (`selection-bias-check`).

## 7. scikit-learn today vs. the book's code

Checked on scikit-learn 1.6.1:
- `base_estimator=` is now `estimator=` (renamed in 1.2). The old name raises an error.
- `max_features='auto'` raises an error (deprecated in 1.1). `RandomForestClassifier` defaults to `'sqrt'`. `DecisionTreeClassifier` defaults to all features, so inside `BaggingClassifier` set `max_features='sqrt'` explicitly to keep per-split sampling.
- `RandomForestClassifier(max_samples=ū)` works (since 0.22), so the book's workaround of wrapping trees or forests in `BaggingClassifier` to set it (4.5, 6.4) is no longer needed. When you also pass `sample_weight`, check your version's docs for how the two interact.
- The out-of-bag bug the book warns about (issue 8933: wrong scores when labels are not coded 0…k−1) was fixed in 0.19.

## 8. Workflow (copy this checklist)

```text
- [ ] Labels with uniqueness (labeling-methods); run plan.samples
- [ ] Purged, embargoed CV folds (purged-cross-validation; AFML ch. 7)
- [ ] Purged CV vs a constant forecast: variance, bias or noise (section 2, step 2)
- [ ] Choose the method (section 2); set max_samples, max_features, leaf size, weights
- [ ] Fit; run diagnose on the members' held-out predictions, with y and the
      out-of-bag and CV scores
- [ ] Read every warning and act on it
- [ ] Count every configuration tried as a trial (selection-bias-check)
- [ ] Report (section 9)
```

## 9. Report

- the purged CV score against a constant forecast, the error diagnosed, the method chosen and why;
- ū, `max_samples`, `max_features`, leaf size, weights, number of members;
- `within_obs_spread`, the ensemble's error against the mean member and the constant forecast, and `limit_gain`;
- the purged CV score, and the out-of-bag score only beside it, with the gap;
- the warnings and how each was handled, and the number of configurations tried.

## References

- M. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley:
  - ch. 6 "Ensemble Methods": 6.2 The Three Sources of Errors; 6.3 Bootstrap Aggregation (6.3.1 Variance Reduction, 6.3.2 Improved Accuracy, 6.3.3 Observation Redundancy); 6.4 Random Forest; 6.5 Boosting; 6.6 Bagging vs. Boosting in Finance; 6.7 Bagging for Scalability; Snippets 6.1–6.2;
  - ch. 4: 4.4–4.6, including 4.5 Bagging Classifiers and Uniqueness and 4.5.1 Sequential Bootstrap;
  - ch. 7: 7.4 Purged K-Fold CV.
- T. Hastie, R. Tibshirani, J. Friedman (2009), *The Elements of Statistical Learning*, 2nd ed., Springer: 7.3 The Bias–Variance Decomposition; 8.7 Bagging; 8.8 Model Averaging and Stacking; ch. 10 Boosting and Additive Trees; ch. 15 Random Forests; ch. 16 Ensemble Learning.
- L. Breiman (1996), "Bagging Predictors", *Machine Learning* 24(2), 123–140.
- L. Breiman (1996), "Stacked Regressions", *Machine Learning* 24(1), 49–64.
- L. Breiman (2001), "Random Forests", *Machine Learning* 45(1), 5–32.
- P. Bühlmann, B. Yu (2002), "Analyzing Bagging", *Annals of Statistics* 30(4), 927–961.
- Y. Freund, R. E. Schapire (1997), "A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting", *Journal of Computer and System Sciences* 55(1), 119–139.
- J. H. Friedman (2001), "Greedy Function Approximation: A Gradient Boosting Machine", *Annals of Statistics* 29(5), 1189–1232.
- J. H. Friedman (2002), "Stochastic Gradient Boosting", *Computational Statistics & Data Analysis* 38(4), 367–378.
- T. G. Dietterich (2000), "An Experimental Comparison of Three Methods for Constructing Ensembles of Decision Trees: Bagging, Boosting, and Randomization", *Machine Learning* 40(2), 139–157.
- S. Geman, E. Bienenstock, R. Doursat (1992), "Neural Networks and the Bias/Variance Dilemma", *Neural Computation* 4(1), 1–58.
- A. Krogh, J. Vedelsby (1995), "Neural Network Ensembles, Cross Validation, and Active Learning", *Advances in Neural Information Processing Systems* 7, 231–238.
- Y. Bengio, Y. Grandvalet (2004), "No Unbiased Estimator of the Variance of K-Fold Cross-Validation", *Journal of Machine Learning Research* 5, 1089–1105.
- D. H. Wolpert (1992), "Stacked Generalization", *Neural Networks* 5(2), 241–259.
- J. M. Bates, C. W. J. Granger (1969), "The Combination of Forecasts", *Operational Research Quarterly* 20(4), 451–468.
- A. Timmermann (2006), "Forecast Combinations", in *Handbook of Economic Forecasting*, vol. 1, ch. 4, 135–196, Elsevier.
- J. Smith, K. F. Wallis (2009), "A Simple Explanation of the Forecast Combination Puzzle", *Oxford Bulletin of Economics and Statistics* 71(3), 331–355.
- Origins of boosting, cited in 6.5:
  - M. Kearns, L. Valiant (1989), "Cryptographic Limitations on Learning Boolean Formulae and Finite Automata", *Proceedings of the 21st Annual ACM Symposium on Theory of Computing*, 433–444;
  - R. E. Schapire (1990), "The Strength of Weak Learnability", *Machine Learning* 5(2), 197–227.
- N. de Condorcet (1785), *Essai sur l'application de l'analyse à la probabilité des décisions rendues à la pluralité des voix*; the jury theorem the book points to in 6.3.2.
- scikit-learn issue 8933, "BUG: BaggingClassifier.oob_score_ should not change with class label", fixed in 0.19.
