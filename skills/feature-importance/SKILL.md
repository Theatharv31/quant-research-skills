---
name: feature-importance
description: Decides which features a financial ML model really uses, following AFML ch. 8 - MDI (mean decrease impurity), MDA (mean decrease accuracy, permutation importance) and SFI (single feature importance), substitution effects between correlated features, orthogonal features by PCA with the weighted Kendall's tau check against PCA rank, clustered MDI and MDA, and parallelized vs stacked importance across instruments. Summarises per-tree MDI, per-fold permuted scores and single-feature scores from scikit-learn into normalised importances with standard errors, verdicts against random probe columns, and flags (in-sample only, substitute, joint effect, detrimental), builds the orthogonal features, and groups correlated features. Use when asking which features matter, before a backtest, when choosing or dropping features, when feature_importances_ or permutation_importance results look odd, when correlated features share or hide importance, or when feature importance is computed with shuffled or leaky cross-validation.
---

# Feature importance

**Question this answers:** which features carry the model's out-of-sample skill, and which only look important?

The book's rule: "Backtesting is not a research tool. Feature importance is." (Snippet 8.1). Rerunning backtests until one looks good finds false strategies; studying which features matter, and whether that holds across instruments and periods, is research (8.1–8.2).

**Where it sits:** after labels (`labeling-methods`), stationary features (`stationary-features`), a model choice (`ensemble-methods`) and purged cross-validation (`purged-cross-validation`, ch. 7). Before hyper-parameter tuning (`hyperparameter-tuning`, ch. 9) and any backtest (`selection-bias-check`).

**Terms used here:**
- **Substitution effect:** a feature's estimated importance drops because related features carry the same information. The ML version of multicollinearity (8.3).
- **Joint effect:** a feature helps only together with others.
- **In-sample (IS) / out-of-sample (OOS):** measured on the data the model was fitted on, or on purged test folds.
- **Constant forecast:** always predicting the majority class, scored on the same folds.

## 1. The three methods and what each can see

| | MDI (8.3.1) | MDA (8.3.2) | SFI (8.4.1) |
|---|---|---|---|
| What it measures | Impurity reduction from splits on the feature, averaged over trees | Drop in OOS score when the feature's test values are permuted | OOS score of a model fitted on the feature alone |
| In or out of sample | In-sample | Out-of-sample (purged CV) | Out-of-sample (purged CV) |
| Models | Trees only | Any | Any |
| Can say "nothing matters" | No: shares sum to 1, noise gets some | Yes | Yes |
| Substitution effects | Dilutes: two identical features share the importance | Understates each substitute | None: one feature at a time |
| Joint effects | Sees them | Sees them | Misses them |
| Cost | Free after one fit | One fit per fold, one prediction per feature | One fit per feature per fold |

- **MDI** needs `max_features=1` in each tree, or features that are rarely the best split are never used (masking). With `max_features=1`, a 0 means the feature was never drawn, so the book leaves zeros out of the mean (Snippet 8.2). Its importances add up to 1, so compare them with the equal share 1/N. MDI is also unreliable when predictors differ in scale of measurement or number of categories (Strobl et al., 2007); scikit-learn's guide warns it favours high-cardinality (typically numerical) features.
- **MDA** is the book's name for permutation importance (Breiman, 2001). It must use purged, embargoed CV; score with negative log loss or accuracy (F1 for meta-labels); and a negative value means the feature hurts.
- **SFI** avoids substitution completely, but "joint effects and hierarchical importance are lost" (8.4.1): a feature useful only with another looks useless.

## 2. Which method, when

1. **First check the model has skill:** its purged CV score against a constant forecast (`purged-cross-validation`). If the gap is not clearly larger than the fold-to-fold noise (as a rough rule, more than 2 standard errors of the fold scores), every importance explains noise. Stop.
2. **Add random probe columns** (2–5 columns of pure noise) and require every feature to beat the best probe. With many features and dependent folds, the 2-standard-error rule and the constant forecast are both easy bars: in the use case, a probe passed both. Give probes the same persistence as your features (e.g. AR(1) series with a similar autocorrelation): a row-shuffled probe has no memory, so it is an easier bar than a slow noise feature. This step is our addition, not the book's.
3. **Start with MDA on purged folds.** It is the only one of the three that measures what the model uses out of sample, with all features present.
4. **Run SFI alongside it.** Read the pair ("above" means above the best probe, or 2 s.e. above the baseline without probes):

| MDA | SFI | Reading | Action |
|---|---|---|---|
| above | above | Important, and not just in combination | Keep |
| not above | above | **Substitute:** its information is also in other features | Look for its correlated partners; use clustered MDA or orthogonal features (sections 3–4) before dropping anything |
| above | not above | **Joint effect:** useful only with others | Keep; don't judge it alone |
| not above | not above | Not useful in this model | Candidate to drop (count it as a trial) |
| hurts | any | Detrimental | Candidate to drop |

5. **Use MDI as a fast screen,** not as evidence: above the equal share is necessary, not sufficient. Where MDI and MDA disagree, trust MDA.
6. **If features are correlated,** run the analysis on orthogonal features or on clusters (sections 3–4), then map back.
7. **Across instruments,** choose parallelized or stacked importance (8.5; next subsection).

**Examples:**
- A 5-bar and a 10-bar momentum feature correlate at 0.9. MDA gives each little importance; SFI says each predicts well alone. They are substitutes: permute them together (clustered MDA) or replace them by their first principal component.
- A volatility feature that predicts nothing alone but changes how momentum works: MDA high, SFI at baseline. A joint effect; keep it.
- A feature with top MDI and MDA near 0: the trees split on it in-sample, but it does not help out of sample. Don't report it as important.

### Across instruments: parallelized vs. stacked (8.5)

The book describes two ways to study importance over a universe of instruments.

**Parallelized:** for each instrument i, build its own dataset (X_i, y_i), compute the importance of each feature j by each method k, then combine the results across the universe into one importance per feature and method.
- **For:** fast, because each instrument runs separately, in parallel.
- **Evidence it gives:** "Features that are important across a wide variety of instruments are more likely to be associated with an underlying phenomenon, particularly when these feature importances exhibit high rank correlation across the criteria" (MDI, MDA, SFI). The book suggests studying the mechanism behind such features.
- **Against:** because of substitution effects, important features may swap ranks from one instrument to the next, which makes each per-instrument estimate noisier. The book calls this relatively minor when averaging over a large enough universe.

**Stacked ("features stacking"):** transform each instrument's features so they have a similar distribution (the book's example: standardised on a rolling trailing window), stack all instruments into one dataset (X, y), and fit one classifier, "as if the entire investment universe were in fact a single instrument". Then run MDA, SFI and MDI once on it.
- **For** (the book's four points):
  1. the classifier is fitted on a much larger dataset;
  2. the importance comes out directly, with no weighting scheme to combine results;
  3. conclusions are more general and less biased by outliers or overfitting;
  4. scores are not averaged across instruments, so substitution effects don't dampen them.
- **Against:** it can need a lot of memory and computing (the book points to its HPC chapters, 20–22).
- The author usually prefers stacking, for importance and "whenever a classifier can be fit on a set of instruments, including for the purpose of model prediction", because it lowers the chance of overfitting one instrument or a small dataset.

**Which to use** (our reading of the above, not a rule from the book):
- **Stacked** when the question is "which features matter across the universe" and the features can be made comparable across instruments. This is the default.
- **Parallelized** when the stacked data doesn't fit in memory or time, or when you want to see how consistent each feature is across instruments: a feature that ranks high on most instruments, by all three methods, is stronger evidence than one high average driven by a few instruments.
- If instruments are few, parallelized averages are noisy (the book's remedy, a large universe, isn't available); stacking is the better fit.

**Cautions when stacking** (ours, following from purging, not from ch. 8):
- The rolling standardisation must use past data only (a trailing window, as the book says), or it leaks the future.
- Split folds by time, not by row: instruments trade at the same times, and their labels can overlap in time across instruments, so an instrument's test period should not appear in another instrument's training rows. Purge and embargo on the label times (`purged-cross-validation`).

**With the helper:** stacked, run it once on the combined results. Parallelized, run it per instrument and combine the `mean` values yourself; report how spread out the ranks are across instruments, not only the average.

**Example:** two momentum features that are close substitutes. Run per instrument, one ranks first on some instruments and the other on the rest, so each instrument's ranking looks unstable, and the average still shares the credit between them. Stacked, they are scored once on all the data; if they stay substitutes there too, treat them as a group (section 4).

## 3. Orthogonal features (8.4.2)

Standardise the features (Z), eigen-decompose Z'Z, and use P = ZW, the principal components, as features (Snippet 8.5). They are uncorrelated, so linear substitution effects disappear.
- **Why standardise:** centring orients the first component along the data; scaling makes PCA explain correlations, not the largest variances (8.4.2).
- **Keep the fewest components explaining 95% of the variance** (the book's default). This also reduces dimension.
- **The check:** PCA ranks components without seeing the labels. If MDI, MDA or SFI, which use the labels, rank the same components highest, that is evidence the pattern is not entirely overfit. The book measures this with the weighted Kendall's tau between importance and inverse PCA rank, which weights agreement among the top components most (Snippet 8.6; Vigna, 2015).
- **Limits:**
  - PCA removes linear substitution only ("does not prevent all substitution effects").
  - A component mixes several original features; read its loadings before saying which original feature matters.
  - Fit PCA on the training folds and apply the same loadings to the test fold; the book's snippet fits it on all the data.
  - A high tau with few components can happen by chance: compare it with a run on shuffled labels (section 6).

## 4. Clustered importance (López de Prado, 2020)

Not in AFML. The same author's later book proposes clustered MDI and MDA for substitutes that PCA can't separate, including non-linear ones (López de Prado, 2020, ch. 6; slides: SSRN 3517595). In short:
- group the features by dependence, so that substitutes fall in the same group;
- **clustered MDI:** add up the MDI of the features in each group;
- **clustered MDA:** permute all the features of a group together, with one permutation, so no substitute is left for the model to fall back on.

We could not check the book's text directly. The description above comes from the author's slides as summarised by third-party implementations, and matches scikit-learn's own advice for correlated features: "cluster features that are correlated and only keep one feature from each cluster" (user guide, permutation importance).

What the helper does: `clusters` groups features by average-linkage clustering on 1 − |correlation|, a simpler method than the book's ONC algorithm, and sums MDI within each group. For clustered MDA, permute each group in your own code and pass the group names in `mda.names`. In our experiment, permuting a feature and its near-copy together gave an MDA of 0.46, against 0.18 and 0.14 when each was permuted alone (section 6).

**Related fixes in the literature:**
- **Conditional permutation** permutes a feature within groups of similar values of its correlated features (Strobl et al., 2008).
- **Permuting makes the model extrapolate** to feature combinations that never occur when features are correlated; refitting without the feature avoids that, at more cost (Hooker, Mentch & Zhou, 2021).

## 5. The helper

Standard library only. Run it from this skill's directory; don't read the code (if you need the full schema, read only the docstring at the top of `scripts/importance.py`):

```bash
python3 -I scripts/importance.py < importance.json
```

On bad input it prints `{"error": "..."}` to stderr and exits 2; unknown keys are refused. Read the message, fix the input, rerun.

**Collect the numbers in scikit-learn** (checked on 1.6.1):

```python
import numpy as np
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import log_loss

clf = BaggingClassifier(estimator=DecisionTreeClassifier(criterion="entropy", max_features=1,
                        class_weight="balanced"), n_estimators=500, max_features=1.0)
# folds: purged, embargoed (train, test) index pairs from purged-cross-validation
base, permuted = [], []
rng = np.random.default_rng(0)
for tr, te in folds:
    fit = clf.fit(X[tr], y[tr], sample_weight=w[tr])
    def score(Xt):
        return -log_loss(y[te], fit.predict_proba(Xt), sample_weight=w[te], labels=fit.classes_)
    base.append(score(X[te]))
    row = []
    for j in range(X.shape[1]):
        Xp = X[te].copy()
        Xp[:, j] = rng.permutation(Xp[:, j])      # a NumPy copy: the book's pandas line fails on pandas 3
        row.append(score(Xp))
    permuted.append(row)
per_tree = [t.feature_importances_.tolist() for t in clf.fit(X, y, sample_weight=w).estimators_]
```

For SFI, score the same model on `X[:, [j]]` alone, fold by fold. For clustered MDA, permute all columns of a group with the same permutation, and pass group names in `mda.names`.

**Input:**

```json
{"features": ["ret5", "ret20", "vol20", "probe_1"],
 "probes": ["probe_1"],
 "mdi": {"per_tree": [[0.3, 0.3, 0.2, 0.2], "..."]},
 "mda": {"scoring": "neg_log_loss", "base": [-0.69, "..."], "permuted": [[-0.70, -0.69, -0.69, -0.69], "..."],
         "baseline": -0.693},
 "sfi": {"scoring": "neg_log_loss", "scores": [[-0.69, -0.70, -0.69, -0.69], "..."], "baseline": -0.693},
 "pca": {"X": [[0.1, 0.2, 1.1, -0.4], "..."], "variance_threshold": 0.95},
 "clusters": {"min_abs_corr": 0.7},
 "rank_check": {"importance": "mdi"}}
```

Every section is optional; give at least one. `probes` names random columns you added; each method then reports `best_probe` and, per feature, `above_probes`, and the flags use that bar. `clusters` reuses `pca.X` unless it has its own `X`. `rank_check` needs importances of PC_1…PC_m, in order: run the model on the orthogonal features first, then pass that run's section name, or a list, with `eigenvalues`.

**What to read in the output:**
- `mdi.importance[]`: `mean` (shares add up to 1), `se`, `trees` (trees that used it), `above_equal_share` (above 1/N).
- `mda.importance[]`: `mean` (Snippet 8.3's relative score drop), `se`, `verdict` ("helps out of sample" if mean > 2 s.e., "hurts", or "no evidence"); `base_score`, and `base_minus_baseline`.
- `sfi.importance[]`: `mean` score, `se`, `minus_baseline`, `verdict`.
- `pca`: `eigenvalues_all` (of the correlation matrix; the book's Z'Z values are these times T − 1), `n_kept`, `components` with their top loadings, `loadings`, and `orthogonal_features` if asked.
- `clusters.groups` and `mdi_by_group` (MDI summed within each group).
- `rank_check.weighted_kendall_tau`.
- `rank_agreement_spearman`: rank agreement between the methods.
- `flags`: "in-sample only", "possible substitute" (with correlated partners), "joint effect", "detrimental". With probes, they use the probe bar.
- `warnings`: act on every one.

The 2-standard-error rule is rough: fold scores are dependent, so the standard error is too small (Bengio & Grandvalet, 2004; see `purged-cross-validation`).

## 6. What the methods do: our experiments

Not from the book. scikit-learn 1.6.1, bagged entropy trees with `max_features=1` unless stated.

**A. The book's test (8.6), one run.** `make_classification`: 10,000 observations, 40 features (10 informative, 10 redundant linear combinations of them, 20 noise); 200 trees; 10 folds.

| Method | Informative + redundant above the best noise feature (of 20) | Noise features flagged |
|---|---:|---|
| MDI | 20 | 0 of 20 above 1/N |
| MDA, accuracy (base 0.825) | 19 | 0 of 20 above 2 s.e. |
| MDA, negative log loss | 20 | 0 of 20 above 2 s.e. |
| SFI, accuracy | 14 | 5 of the 10 informative features rank below the best noise feature |

- This matches the book's figures 8.2–8.4: MDI and MDA separate signal from noise here; SFI misses several informative features, because the label depends on combinations of features (the book lists 6 below noise: 5 informative and 1 redundant).
- **Masking:** MDI's share going to the 20 noise features was 34% with `max_features=1`, 14% with `'sqrt'` and 10% with all features. With all features, informative features took 53% and their redundant copies 38%. `max_features=1` gives every feature a chance, as the book intends, at the price of a larger floor for noise.
- **PCA (95% of variance):** 28 components. The weighted tau between importance and inverse PCA rank was 0.48 (MDI) and 0.52 (MDA); with the labels shuffled, MDI's tau over 5 runs was −0.11 to 0.28. So the agreement is real but modest here (the book reports 0.82 for the example in its Figure 8.1). Accuracy on the components fell to 0.632 from 0.825; we did not isolate why (the dropped components, or rotated features being harder for trees that split on one axis).

**B. Substitutes and joint effects**, 4,000 observations, 6 repetitions, means. The label depends on x1 and x2; "copy" is x1 plus small noise (correlation about 0.995):

| | MDI | MDA (log loss) | SFI accuracy |
|---|---:|---:|---:|
| x1, no copy in the data | 0.336 | 0.398 | |
| x1, with the copy | 0.217 | 0.176 | 0.651 |
| copy | 0.219 | 0.144 | 0.646 |
| x1 and copy permuted together (clustered MDA) | | 0.460 | |

- MDI split x1's importance between the two. MDA of each fell by more than half, but neither went to 0: the book says MDA "will make both features appear to be outright irrelevant" for identical features; with a near-copy and bagged trees we saw a large understatement, not zero. SFI was unaffected. Permuting the pair together recovered, and exceeded, the single feature's MDA.
- **XOR:** a label that depends only on whether two features have the same sign (10% of labels flipped). SFI scored each feature 0.503 and 0.502 (a coin flip); MDA scored them 0.774 and 0.780; MDI 0.275 and 0.259, against at most 0.118 for 4 noise features. SFI alone would drop both.

**C. No signal, overlapping labels.** The random walk of `purged-cross-validation`'s simulation: 3,000 bars, labels over the next 20 bars, four trailing-return and volatility features, random forests of 100 trees, 5 folds, medians of 8 series:

| | ret5 | ret20 | ret60 | vol20 | Model accuracy | Features above 2 s.e. |
|---|---:|---:|---:|---:|---:|---:|
| MDI (equal share 0.25) | 0.218 | 0.246 | 0.271 | 0.266 | | |
| MDA, shuffled k-fold | 0.113 | 0.197 | 0.258 | 0.223 | 0.665 | 4 |
| MDA, purged k-fold | −0.010 | −0.023 | 0.005 | −0.016 | 0.503 | 0 |

- With shuffled folds, MDA declared every feature important in pure noise, and the slow features most, likely because they tell the model where in time an observation sits, which is what the leak rewards. Purged folds found nothing, correctly.
- MDI spread importance over all four, near the equal share: it cannot say "nothing here".

## 7. The book's code on current libraries

Checked on pandas 3.0.2, numpy 2.1.3, scipy 1.17.1 and scikit-learn 1.6.1:
- **Snippet 8.3 (MDA) fails:** `np.random.shuffle(X1_[j].values)` raises "array is read-only" under pandas 3. Permute a NumPy copy, as in section 5.
- **Snippet 8.7** fails: `pd.datetime` and `DatetimeIndex(periods=..., end=...)` no longer exist (use `pd.date_range`); `xrange` is Python 2.
- **Snippet 8.8** fails: `BaggingClassifier(base_estimator=...)` is now `estimator=`. Snippet 8.9 is Python 2 (`izip`, `print` statements).
- **Snippet 8.2 (MDI):** runs. Its standard error divides by the total number of trees even after zeros become NaN; the helper divides by the trees that used the feature. With fully grown trees no importance is exactly 0, so the NaN step changes nothing; with shallow trees (depth 3, 20 features), 73% of entries were 0.
- **Snippets 8.5 and 8.6** run unchanged; 8.6 gives the book's 0.8133.
- In scikit-learn, a tree with `max_features=1` still splits when the one feature drawn cannot: it keeps searching other features (checked), so "only one random feature is considered per level" is approximate.

## 8. Workflow (copy this checklist)

```text
- [ ] Model beats a constant forecast on purged CV (else stop)
- [ ] Add random probe columns
- [ ] Correlation groups of the features (clusters); note substitutes
- [ ] MDA on purged, embargoed folds, with sample weights and log loss
- [ ] SFI on the same folds, with the constant forecast as baseline
- [ ] MDI (max_features=1) as a screen only
- [ ] Read the pairs (section 2): substitutes, joint effects, in-sample only
- [ ] Substitutes: clustered MDA, or PCA features plus the weighted tau
- [ ] Null run: the same analysis with labels shuffled in blocks
- [ ] Across instruments: stacked (time-split folds, trailing standardisation) or parallelized (rank spread)
- [ ] Count every feature set tried as a trial (selection-bias-check)
- [ ] Report (section 9)
```

## 9. Report

- the model's purged CV score against the constant forecast;
- for each feature (or group): MDA with s.e., SFI against the baseline, MDI against 1/N, and the reading from section 2;
- the correlation groups, and how substitutes were handled;
- for PCA runs: components kept, the weighted tau, and the same tau on shuffled labels;
- across instruments: stacked or parallelized, and for parallelized, how consistent the ranks were across instruments;
- the null run, the CV scheme, and the number of feature sets tried.

## References

- M. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley, ch. 8 "Feature Importance": 8.1 Motivation; 8.2 The Importance of Feature Importance; 8.3 Feature Importance with Substitution Effects (8.3.1 Mean Decrease Impurity, 8.3.2 Mean Decrease Accuracy); 8.4 Feature Importance without Substitution Effects (8.4.1 Single Feature Importance, 8.4.2 Orthogonal Features); 8.5 Parallelized vs. Stacked Feature Importance; 8.6 Experiments with Synthetic Data; Snippets 8.1–8.10; exercises 8.1–8.5.
- M. López de Prado (2020), *Machine Learning for Asset Managers*, Cambridge University Press (Elements in Quantitative Finance), ch. 6 "Feature Importance Analysis"; and "Clustered Feature Importance (Presentation Slides)", SSRN 3517595.
- L. Breiman (2001), "Random Forests", *Machine Learning* 45(1), 5–32: section 10, permutation ("noising up") importance.
- G. Louppe, L. Wehenkel, A. Sutera, P. Geurts (2013), "Understanding Variable Importances in Forests of Randomized Trees", *Advances in Neural Information Processing Systems* 26.
- C. Strobl, A.-L. Boulesteix, A. Zeileis, T. Hothorn (2007), "Bias in Random Forest Variable Importance Measures: Illustrations, Sources and a Solution", *BMC Bioinformatics* 8, 25.
- C. Strobl, A.-L. Boulesteix, T. Kneib, T. Augustin, A. Zeileis (2008), "Conditional Variable Importance for Random Forests", *BMC Bioinformatics* 9, 307.
- G. Hooker, L. Mentch, S. Zhou (2021), "Unrestricted Permutation Forces Extrapolation: Variable Importance Requires at Least One More Model, or There Is No Free Variable Importance", *Statistics and Computing* 31(6), 82.
- S. Vigna (2015), "A Weighted Correlation Index for Rankings with Ties", *Proceedings of the 24th International Conference on World Wide Web*, 1166–1176.
- Y. Bengio, Y. Grandvalet (2004), "No Unbiased Estimator of the Variance of K-Fold Cross-Validation", *Journal of Machine Learning Research* 5, 1089–1105.
- scikit-learn user guide, "Permutation feature importance" (misleading values on strongly correlated features); `permutation_importance` since 0.22, with `sample_weight` since 0.24; `BaggingClassifier(base_estimator=)` renamed `estimator=` in 1.2 and removed in 1.4.

Further reading (background, not cited above):

- A. P. White, W. Z. Liu (1994), "Technical Note: Bias in Information-Based Measures in Decision Tree Induction", *Machine Learning* 15(3), 321–329 (cited in 8.3.1).
- X. Li, Y. Wang, S. Basu, K. Kumbier, B. Yu (2019), "A Debiased MDI Feature Importance Measure for Random Forests", *Advances in Neural Information Processing Systems* 32: MDI "incorrectly assigns high importance to noisy features", more so for deep trees.
- S. Nembrini, I. R. König, M. N. Wright (2018), "The Revival of the Gini Importance?", *Bioinformatics* 34(21), 3711–3718.
- B. Gregorutti, B. Michel, P. Saint-Pierre (2017), "Correlation and Variable Importance in Random Forests", *Statistics and Computing* 27(3), 659–678.
- A. Fisher, C. Rudin, F. Dominici (2019), "All Models are Wrong, but Many are Useful: Learning a Variable's Importance by Studying an Entire Class of Prediction Models Simultaneously", *Journal of Machine Learning Research* 20(177), 1–81.
- S. M. Lundberg, S.-I. Lee (2017), "A Unified Approach to Interpreting Model Predictions", *Advances in Neural Information Processing Systems* 30 (SHAP).
- D. A. Belsley, E. Kuh, R. E. Welsch (1980), *Regression Diagnostics: Identifying Influential Data and Sources of Collinearity*, Wiley (cited in 8.3).
- I. T. Jolliffe (2002), *Principal Component Analysis*, 2nd ed., Springer.
