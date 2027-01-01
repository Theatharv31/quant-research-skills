---
name: hyperparameter-tuning
description: Tunes hyper-parameters of financial machine learning models without leakage or false confidence, following AFML ch. 9 - grid and randomized search inside purged k-fold CV, log-uniform sampling of scale parameters, and the tuning score - neg log loss (cross-entropy) when positions are sized by the forecast's probability, accuracy when every bet has the same size, F1 for meta-labelling, always with sample weights and against a constant base-rate forecast. Scores each configuration's out-of-fold probabilities (log loss, accuracy, Brier, F1, confident misses, calibration), flags when accuracy and log loss pick different winners, lists configurations within one standard error, draws random-search candidates, and measures the optimism of the tuned score with nested CV. Use when tuning or choosing hyper-parameters, setting up GridSearchCV or RandomizedSearchCV, choosing a scoring metric for a trading model, or reporting a tuned model's CV score.
---

# Hyper-parameter tuning

**Question this answers:** which hyper-parameters to use, judged by a score that matches how the model will trade, and how good the tuned model really is.

The book's warning: "When this is not done properly, the algorithm is likely to overfit, and live performance will disappoint" (9.1). Tuning is a search, and a search over noisy CV scores finds noise unless three things are right: the folds don't leak (ch. 7), the score matches the trading decision (9.4), and the winner's score is not taken at face value (ch. 9 does not cover this; section 5).

**Where it sits:** after labels and sample weights (`labeling-methods`, AFML ch. 3–4), features (`stationary-features`), a model family (`ensemble-methods`), purged CV (`purged-cross-validation`, ch. 7) and feature importance (`feature-importance`, ch. 8). Before bet sizing (`bet-sizing`, ch. 10) and backtests; every configuration tried is a trial for `selection-bias-check`.

**Terms used here:**
- **Hyper-parameter:** a setting chosen before fitting (tree depth, leaf size, C, learning rate), not learned from the data.
- **Configuration / trial:** one set of hyper-parameter values, scored by CV.
- **Inner / outer CV:** the folds the search uses to choose, and separate folds that score the chosen model (nested CV).
- **Log loss (cross-entropy):** minus the mean log-probability the model gave the true class. Lower is better; "neg log loss" is its negative, so higher is better (9.4).
- **Base-rate forecast:** always predict the training folds' class shares. The bar every configuration must beat.
- **Proper scoring rule:** a score that is best, in expectation, when the forecast probabilities are the true ones. Log loss and the Brier score are strictly proper; accuracy is not (Gneiting & Raftery, 2007).

## 1. What chapter 9 says

| Section | Content | In one line |
|---|---|---|
| 9.2 Grid search CV | `GridSearchCV` with the purged k-fold splitter (Snippet 9.1); an option to bag the tuned model; `MyPipeline` to pass sample weights (Snippet 9.2) | "a reasonable first approach" when little is known about the data |
| 9.3 Randomized search CV | `RandomizedSearchCV` in the same function (Snippet 9.3) | the number of trials is fixed whatever the number of parameters, and irrelevant parameters cost little (Bergstra et al., 2011; Bergstra & Bengio, 2012) |
| 9.3.1 Log-uniform | a distribution whose log is uniform on [log a, log b] (Snippet 9.4) | for positive parameters such as C and gamma, where 0.01 → 1 matters as much as 1 → 100 |
| 9.4 Scoring | F1 for meta-labelling; neg log loss, not accuracy, for an investment strategy | log loss weighs confident misses; with sample weights it reflects the PnL variables |

The chapter assumes the splitter from ch. 7 (`purged-cross-validation`) and the sample weights from ch. 4 (`labeling-methods`).

## 2. Choose the tuning score

The score decides the winner, so it must reward what makes money in your strategy. Ask first: **how will positions be sized?**

| Positions sized by | Tune on | Why |
|---|---|---|
| The forecast's probability (ch. 10 bet sizing) | **Neg log loss, with sample weights** | The book's two reasons below |
| Nothing: every bet the same size | **Accuracy** (weighted) is defensible; log loss is still a safe choice | Only the side matters (AFML exercise 9.6 asks this question). In our experiment, tuning by log loss did no worse for equal-size bets (section 7, A) |
| Meta-labelling: take the trade or not | **F1**, as in Snippets 9.1 and 9.3; check log loss too if the size comes from the probability | See "F1" below |

**The book's reasons for log loss over accuracy** (9.4):
1. **Confidence.** "accuracy accounts equally for an erroneous buy prediction with high probability and for an erroneous buy prediction with low probability", and it "can offset a miss with high probability with a hit with low probability". If the position grows with confidence, a confident miss is a large loss. Log loss charges −ln p for the true class, so a miss at 0.9 costs −ln 0.1 = 2.30 and a miss at 0.6 costs 0.92.
2. **Sample weights.** With weights from absolute returns (ch. 4), weighted log loss uses "the correct label for the side, probability for the position size, and sample weight for the observation's return/outcome": the variables of a PnL calculation. It is a proxy, not the PnL itself.

The book's Figure 9.2, recomputed: two forecasts of "1", one right and one wrong, both with probability p. Accuracy is 50% for every p; log loss rises with p:

| p | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---:|---:|---:|---:|---:|
| log loss | 0.693 | 0.714 | 0.780 | 0.916 | 1.204 |

**Always compare with the base-rate forecast.** The book motivates F1 by saying a model that calls everything negative "will achieve high 'accuracy' or 'neg_log_loss'". Our check (10.8% positives, one weak feature, 10,000 test rows):

| | Accuracy | Neg log loss | F1 |
|---|---:|---:|---:|
| Constant base rate | 0.892 | −0.347 | 0 |
| Logistic model with real signal | 0.890 | −0.305 | 0.047 |

Accuracy ranks the useless constant above the real model. Log loss ranks them correctly, but −0.347 "looks good" only if you don't compare it with the base rate. So: always report the gain over the base-rate forecast, in standard errors. The helper does.

**F1 for meta-labelling:**
- F1 is 0 for a model that never says "take the trade", which is the book's point.
- The fair bar is not 0 but **"take every trade"**: F1 = 2π/(1 + π), with π the share of profitable trades. A meta-model that doesn't beat that adds nothing to the primary model. The helper reports it as the F1 baseline.
- F1 uses the 0.5 threshold only and ignores the probabilities. If the meta-model's probability sets the bet size (ch. 10), its calibration matters: check log loss as well.
- Snippet 9.1 switches to F1 whenever the labels are exactly {0, 1}. Side labels coded 0/1 (not −1/1) would get F1 by accident; choose the score explicitly.
- F1 changes if the labels are swapped; accuracy and log loss don't (the book notes this; checked).

**Log loss has a cost:** it is unbounded. One confident miss can decide the winner, and the chosen model may be the one that happened to avoid it. Look at the share of log loss from confident misses (the helper reports it), and compare with the Brier score, which is also strictly proper but bounded (Brier, 1950; Gneiting & Raftery, 2007). If log loss and Brier pick different winners, the difference is in a few extreme forecasts.

## 3. Search: grid, random, log-uniform

- **Grid search** tries every combination: 5 values of C × 5 of gamma = 25 nodes; with 10 folds, 250 fits plus one refit (AFML exercise 9.1). Cost multiplies with every parameter added.
- **Random search** draws n configurations from distributions. Bergstra & Bengio (2012): "randomly chosen trials are more efficient for hyper-parameter optimization than trials on a grid", because "for most data sets only a few of the hyper-parameters really matter, but … different hyper-parameters are important on different data sets". With the same budget, a grid tries each parameter at only its few listed values; random search tries a new value of every parameter each time.
- **Log-uniform** for positive parameters whose effect is multiplicative (C, gamma, regularisation strength, learning rate, minimum leaf size). The book: U[0, 100] puts 99% of draws above 1, although C can matter as much between 0.01 and 1 as between 1 and 100 (9.3.1). Grids should grow the same way: Hsu, Chang & Lin recommend "exponentially growing sequences of C and γ". In scikit-learn use `scipy.stats.loguniform(a, b)` (SciPy ≥ 1.4); the book's `logUniform_gen` still works.
- **Integer parameters** (leaf size, depth, trees): the helper's `int_log_uniform` floors a log-uniform draw on [low, high + 1), so P(k) = ln((k+1)/k) / ln((high+1)/low).
- **Budget = trials.** Every configuration scored is a trial. Record the number (section 5).

## 4. CV inside the search

- **Purged, embargoed folds** (`purged-cross-validation`), passed as `cv=` to the search. With overlapping labels, shuffled k-fold rewards memorising neighbours, so the search picks the most overfit model. In our simulation (section 7, B) it chose leaf size 1–3 in every run, with a CV log loss of 0.61 that looked better than a coin flip (0.693); on later data the same model scored 0.79, worse than a coin flip. Purged folds chose leaf size 100–300.
- **Sample weights in fitting and in scoring.** `GridSearchCV.fit(X, y, sample_weight=w)` passes the weights to the model's `fit` only; the score is **not** weighted (checked on scikit-learn 1.6.1: `best_score_` equals the unweighted fold mean). To weight the score, enable metadata routing (scikit-learn ≥ 1.4; still experimental and off by default) and request `sample_weight` for the scorer; or score the folds yourself, as the book's `cvScore` (ch. 7) does, and pass the probabilities to the helper.
- **Folds missing a class:** `log_loss` fails on a fold with one class unless `labels=` is given (the problem behind the book's link to scikit-learn issue 9144).
- **Refit:** after the search, the book refits the best configuration on all the data (Snippet 9.1, step 2), optionally bagged (ch. 6).

## 5. The tuned score is biased upward

Chapter 9 does not discuss this, and it matters most. The best CV score is the maximum of many noisy estimates, so it is too high:
- Varma & Simon (2006): "The CV error estimate for the classifier with the optimal parameters was found to be a substantially biased estimate of the true error"; "A nested CV procedure provides an almost unbiased estimate of the true error."
- Cawley & Talbot (2010): "the degradation in performance due to over-fitting the model selection criterion can be surprisingly large", and common evaluation practices are "susceptible to a form of selection bias".

What to do:
1. **Don't report the search's best score as the model's performance.** Report a score the search never saw: nested CV (outer folds score the chosen configuration; inner folds choose it) or a later held-out period. Purge between outer test folds and inner training data too.
2. **Prefer the simplest configuration within one standard error of the best:** the "one-standard-error rule" of Hastie, Tibshirani & Friedman (2009, 7.10): "choose the most parsimonious model whose error is no more than one standard error above the error of the best model". Differences inside one standard error are noise. The fold standard error is itself too small, because folds are dependent (Bengio & Grandvalet, 2004), so the rule is, if anything, lenient.
3. **Count the trials** and pass them, with the strategy's returns, to `selection-bias-check` (deflated Sharpe ratio; Bailey & López de Prado, 2014).

In our simulation on pure noise (section 7, C), the best of 64 configurations had a CV log loss below a coin flip's in 45% of runs; the nested CV outer score stayed above it.

## 6. The helper

Standard library only. Run it from this skill's directory; don't read the code (if you need the full schema, read only the docstring at the top of `scripts/tuning.py`):

```bash
python3 -I scripts/tuning.py < tuning.json
```

On bad input it prints `{"error": "..."}` to stderr and exits 2; unknown keys are refused. Read the message, fix the input, rerun.

**Collect out-of-fold probabilities in scikit-learn** (checked on 1.6.1):

```python
import numpy as np
from sklearn.base import clone

# folds: purged, embargoed (train, test) index pairs from purged-cross-validation
# candidates: from the helper's "sample" section, or a grid
configs = []
for c in candidates:
    p = np.full(len(y), np.nan)
    for tr, te in folds:
        m = clone(model).set_params(**c).fit(X[tr], y[tr], sample_weight=w[tr])
        p[te] = m.predict_proba(X[te])[:, list(m.classes_).index(1)]
    configs.append({"name": str(c), "params": c, "p": p.tolist()})
fold_of = np.empty(len(y), int)
for k, (_, te) in enumerate(folds):
    fold_of[te] = k
# observations in no test fold (e.g. dropped by the embargo) must be left out of labels/folds/p
```

**Or weight the score inside `GridSearchCV`** (routing is experimental in scikit-learn):

```python
import sklearn
from sklearn.metrics import make_scorer, log_loss
from sklearn.model_selection import GridSearchCV
sklearn.set_config(enable_metadata_routing=True)
scorer = make_scorer(log_loss, greater_is_better=False, response_method="predict_proba",
                     labels=[0, 1]).set_score_request(sample_weight=True)
est = model.set_fit_request(sample_weight=True)
gs = GridSearchCV(est, grid, scoring=scorer, cv=folds).fit(X, y, sample_weight=w)
```

**Input:**

```json
{"scores": {"labels": [1, 0, "..."], "folds": [0, 0, "..."], "weights": [0.8, 1.9, "..."],
            "bets": "probability",
            "configs": [{"name": "depth=4", "params": {"max_depth": 4}, "p": [0.61, 0.42, "..."]}, "..."]},
 "sample": {"space": {"C": {"log_uniform": [0.01, 100]}, "min_samples_leaf": {"int_log_uniform": [1, 200]},
                      "criterion": {"choice": ["gini", "entropy"]}}, "n": 25, "seed": 0, "folds": 5},
 "nested": {"inner_best": [0.61, 0.63], "outer": [0.66, 0.68], "lower_is_better": true}}
```

Every section is optional; give at least one. `bets` sets the primary score: `probability` → log loss, `equal` → accuracy, `meta_labeling` → F1. For more than two classes give `proba` rows instead of `p`. `sample` also takes `grid` (every combination).

**What to read in the output:**
- `scores.best`, `scores.primary_score`, and `scores.best_minus_baseline`: the gain over the base-rate forecast, its standard error over folds, and the gain in standard errors. Below 2: there may be nothing to tune.
- `scores.winner_by_score`: the winner under each score. If accuracy and log loss disagree, section 2 decides which to follow.
- `scores.within_one_se_of_best`: the configurations you cannot tell apart; pick the simplest.
- per configuration: `log_loss`, `accuracy`, `brier`, `f1` (mean, se, per fold); `confident_misses` (the share of weight and of log loss from misses at probability ≥ `confident`); `calibration` (binary: 5 probability bins, the forecast vs the observed frequency).
- `scores.trials`: pass it on to `selection-bias-check`.
- `sample.candidates` (and `fits` if `folds` was given); `nested.optimism`: how much the inner best score flatters the outer score.
- `warnings`: act on every one.

## 7. What the choices do: our experiments

Not from the book. scikit-learn 1.6.1.

**A. Tuning by accuracy vs by log loss, then trading the result.** 4,000 training observations, 10 features (5 informative, with one interaction); the label is the sign of a return whose size is exponential and is the sample weight. 36 gradient-boosting configurations (learning rate 0.03–1, 50–800 iterations, depth 2, 4 or unlimited), 5-fold CV; the chosen configuration is refitted and traded on 40,000 fresh observations, with positions 2p − 1 (linear), the ch. 10 size 2Φ(z) − 1, or equal size. 20 runs:

| Tuned by | Test accuracy | Test log loss | Sharpe per bet, linear size | ch. 10 size | equal size |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.663 | 0.614 | 0.289 | 0.289 | 0.237 |
| Log loss | 0.665 | 0.612 | 0.291 | 0.290 | 0.239 |
| Weighted log loss | 0.663 | 0.613 | 0.289 | 0.289 | 0.237 |
| Brier | 0.665 | 0.612 | 0.291 | 0.290 | 0.239 |

- Accuracy and log loss chose different configurations in 13 of 20 runs. In those 13, the log-loss choice had the higher Sharpe ratio in 12 with linear sizing and in 9 with equal sizing. Over all 20 runs, the mean difference (log loss minus accuracy, linear sizing) was 0.0021, standard error 0.0009.
- **The effect was small here.** Across the 36 configurations, test accuracy and test log loss both ranked the Sharpe ratios almost perfectly (Spearman 0.985 and −0.971), so either score would have avoided the bad configurations. The most overconfident one (learning rate 1, 800 iterations, unlimited depth) had a CV log loss of 2.59 against 0.61 and accuracy 0.62 against 0.66: both scores rejected it.
- The log-loss choice did no worse even for equal-size bets, where the book's confidence argument does not apply.
- Weighting the score by the return size did not help here, because in this simulation the size of a return is unrelated to the features. The book's argument for weights needs returns whose size the model can tell apart.
- So the case for log loss is real but, in a setting like this, modest. It matters most when configurations differ in confidence more than in accuracy, as in use case 21.

**B. Leaky folds pick overfit models.** A random walk with no signal, 3,000 bars, labels over the next 20 bars, four trailing-return and volatility features, random forests of 100 trees, tuning the minimum leaf size over 1, 3, 10, 30, 100, 300 by log loss; 8 series, medians:

| Inner CV | Leaf sizes chosen | Best CV log loss | Later period log loss | Later accuracy |
|---|---|---:|---:|---:|
| Shuffled 5-fold | 1 or 3 (all 8) | 0.609 | 0.795 | 0.494 |
| Purged 5-fold, 1% embargo | 100 or 300 (all 8) | 0.701 | 0.707 | 0.490 |

A coin flip scores 0.693. Shuffled folds made pure noise look learnable and chose the model that memorises most. Purged folds found nothing better than a coin flip, which is the truth.

**C. The best of many trials flatters.** No signal at all: 1,000 observations, 10 random features, labels a fair coin, so no model can beat log loss ln 2 = 0.693. Random forests of 50 trees with random depth, leaf size and feature share; 5-fold CV; 20 runs:

| Configurations tried | Best CV log loss (mean) | Runs where the best beat a coin flip |
|---:|---:|---:|
| 1 | 0.702 | 0% |
| 4 | 0.696 | 20% |
| 16 | 0.694 | 40% |
| 64 | 0.693 | 45% |

- Each model fits noise, so a single configuration scores worse than a coin flip. Searching makes the best one look like a coin flip or better, by luck.
- Nested CV (5 outer folds, 4 inner folds, 16 configurations): the inner best averaged 0.6935; the outer score of the chosen configuration averaged 0.6956, worse than a coin flip, which is the truth.
- The effect here is small in absolute terms because the data has no signal to find; what matters is that the search turns "worse than a coin" into "apparently better" in almost half the runs.

**D. Grid vs random search, and log-uniform vs uniform** (AFML exercises 9.1–9.2, smaller): `make_classification`, 1,000 observations, 10 features (5 informative), an RBF SVC, neg log loss on 5 folds, C and gamma in [0.01, 100]:

| Search, 25 configurations | Best CV neg log loss |
|---|---:|
| The book's 5 × 5 grid | −0.223 (C = 1, gamma = 0.1) |
| Random, log-uniform (10 seeds) | mean −0.222, range −0.233 to −0.218 |
| Random, uniform (10 seeds) | mean −0.631, range −0.696 to −0.384 |

Uniform draws put 98% of the C values above 1, and most gamma values far too high; the log-uniform search matched the grid with the same budget.

## 8. The book's code on current libraries

Checked on pandas 3.0.2, numpy 2.1.3, scipy 1.17.1 and scikit-learn 1.6.1:
- **Snippets 9.1 and 9.3 fail:** `GridSearchCV(..., iid=False)` raises TypeError (`iid` was deprecated in scikit-learn 0.22 and removed in 0.24); drop it. `BaggingClassifier(base_estimator=...)` raises TypeError (renamed `estimator=` in 1.2, old name removed in 1.4); use `estimator=`.
- **Snippet 9.2 (`MyPipeline`) still works, and is still needed** without metadata routing: `Pipeline.fit(X, y, sample_weight=w)` raises ValueError; scikit-learn asks for `stepname__sample_weight=w`.
- **Weighted scoring:** passing `sample_weight` to the search's `fit` does not weight the CV score (section 4).
- **Snippet 9.4** runs after converting the Python 2 `print` statements; its KS test on 10,000 draws gave p = 0.52. `scipy.stats.loguniform` does the same.
- **`log_loss(eps=...)`** fails: `eps` was deprecated in 1.3 and removed in 1.5; probabilities are now clipped at the machine epsilon of their dtype (a certain miss costs −ln(2.2·10⁻¹⁶) ≈ 36).
- **Issue 9144:** the book says to work around "this sklearn bug" with `cvScore`. That issue is `neg_log_loss` failing when a fold lacks a class; it was closed in the discussion as a duplicate of issue 6231, which is still open. Passing `labels=` to `log_loss` avoids it.
- The book's log-loss formula matches scikit-learn's `log_loss`, with and without weights (checked, 3 classes).

## 9. Workflow (copy this checklist)

```text
- [ ] How will positions be sized? -> primary score (section 2)
- [ ] Purged, embargoed folds (purged-cross-validation); sample weights ready
- [ ] Search space: log-uniform for scale parameters; random search if > 2-3 parameters
- [ ] Record the number of configurations (trials)
- [ ] Out-of-fold probabilities per configuration, weighted scores
- [ ] Best vs base-rate forecast, in standard errors (else stop: nothing to tune)
- [ ] Accuracy vs log loss winners; confident misses; Brier as a check
- [ ] Pick the simplest configuration within one standard error of the best
- [ ] Nested CV or a later period for the reported score
- [ ] Refit on all data (optionally bagged, ch. 6)
- [ ] Trials -> selection-bias-check
- [ ] Report (section 10)
```

## 10. Report

- the sizing rule and the primary score; whether sample weights were used in fitting and in scoring;
- the search space, the method (grid / random, with seed), and the number of configurations;
- the CV scheme (purging, embargo, folds);
- the chosen configuration, the configurations within one standard error, and whether accuracy and log loss agreed;
- the gain over the base-rate forecast in standard errors;
- the nested-CV or later-period score, not only the search's best score;
- the trial count passed to `selection-bias-check`.

## References

- M. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley, ch. 9 "Hyper-Parameter Tuning with Cross-Validation": 9.1 Motivation; 9.2 Grid Search Cross-Validation; 9.3 Randomized Search Cross-Validation (9.3.1 Log-Uniform Distribution); 9.4 Scoring and Hyper-Parameter Tuning; Snippets 9.1–9.4; exercises 9.1–9.6. Also ch. 4 (sample weights), ch. 7 (purged k-fold, `cvScore`), ch. 10 (bet sizing).
- J. Bergstra, R. Bardenet, Y. Bengio, B. Kégl (2011), "Algorithms for Hyper-Parameter Optimization", *Advances in Neural Information Processing Systems* 24.
- J. Bergstra, Y. Bengio (2012), "Random Search for Hyper-Parameter Optimization", *Journal of Machine Learning Research* 13, 281–305.
- S. Varma, R. Simon (2006), "Bias in Error Estimation When Using Cross-Validation for Model Selection", *BMC Bioinformatics* 7, 91.
- G. C. Cawley, N. L. C. Talbot (2010), "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation", *Journal of Machine Learning Research* 11, 2079–2107.
- T. Gneiting, A. E. Raftery (2007), "Strictly Proper Scoring Rules, Prediction, and Estimation", *Journal of the American Statistical Association* 102(477), 359–378.
- G. W. Brier (1950), "Verification of Forecasts Expressed in Terms of Probability", *Monthly Weather Review* 78(1), 1–3.
- T. Hastie, R. Tibshirani, J. Friedman (2009), *The Elements of Statistical Learning*, 2nd ed., Springer, section 7.10 (the one-standard-error rule).
- C.-W. Hsu, C.-C. Chang, C.-J. Lin, "A Practical Guide to Support Vector Classification", technical report, National Taiwan University.
- Y. Bengio, Y. Grandvalet (2004), "No Unbiased Estimator of the Variance of K-Fold Cross-Validation", *Journal of Machine Learning Research* 5, 1089–1105.
- D. H. Bailey, M. López de Prado (2014), "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality", *Journal of Portfolio Management* 40(5), 94–107.
- scikit-learn: `GridSearchCV`/`RandomizedSearchCV` (`iid` deprecated in 0.22, removed in 0.24; metadata routing for the searches since 1.4, experimental and off by default); `log_loss` (`eps` deprecated in 1.3, removed in 1.5); issues 9144 and 6231. SciPy: `stats.loguniform` (since 1.4).

Further reading (background, not cited above):

- A. Niculescu-Mizil, R. Caruana (2005), "Predicting Good Probabilities with Supervised Learning", *Proceedings of the 22nd International Conference on Machine Learning*, 625–632: boosted trees and stumps distort probabilities, Naive Bayes pushes them toward 0 and 1, bagged trees are well calibrated; relevant when the probability sets the bet size.
- The other works in the book's chapter bibliography (Chapelle et al. 2002; Hutter, Hoos & Leyton-Brown 2011; Maclaurin, Duvenaud & Adams 2015; Martinez-Cantin 2014) cover gradient-based and Bayesian (sequential model-based) tuning.
