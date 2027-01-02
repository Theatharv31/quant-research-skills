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

## 4. Walk-forward, CV and CPCV as backtests (AFML ch. 12)

Chapter 12 uses the same splits to backtest a strategy, not only to score a model. Each method gives forecasts for the test observations, and from those a PnL series and a Sharpe ratio.

**Walk-forward (12.2):** train on everything that ended before the test fold, test, roll forward. The first fold is never tested. A rolling window (`max_train`) keeps only recent data.
- Advantages: "a clear historical interpretation. Its performance can be reconciled with paper trading", and trailing data means no leakage if purging is done (no embargo needed).
- **Pitfalls (12.2.1):**
  1. "A single scenario is tested (the historical path), which can be easily overfit."
  2. The result depends on the order of the data. The book: "it is as easy to overfit a walk-forward backtest as to overfit a walk-backward backtest, and the fact that changing the sequence of observations yields inconsistent outcomes is evidence of that overfitting."
  3. Early decisions use little data. With a warm-up of t₀ of T observations, the first half of the decisions use on average (T + 3t₀)/4 observations, a fraction ¼ + ¾·t₀/T of the sample. A longer warm-up shortens the backtest.

**CV as a backtest (12.3):** each test fold is predicted by a model trained on everything else, purged and embargoed. It answers "how would the strategy do in a period like this?", not "how did it do?".
- Advantages: k scenarios, of which only one is the historical sequence; every decision is made on training sets of equal size; every observation is tested once, with no warm-up.
- Disadvantages: still one path ("one and only one forecast generated per observation"); no historical interpretation; leakage is possible, because training data comes after the test, so purging and the embargo are required.

**CPCV (12.4):** split T observations into N groups in time order (the first N − 1 groups have ⌊T/N⌋ observations, the last takes the rest). Every choice of k test groups is one split:
- number of splits: C(N, k);
- number of paths: φ[N, k] = (k/N)·C(N, k) = C(N − 1, k − 1);
- each split trains on a fraction 1 − k/N of the data before purging; the book assumes k ≤ N/2.
- **k = 1** is ordinary purged k-fold (one path). **k = 2** gives N − 1 paths while training on 1 − 2/N of the data. For a target number of paths φ with k = 2, set N = φ + 1.
- Which test forecast goes in which path follows the book's Figure 12.2; the helper returns the assignment.
- **Cost:** C(N, k) model fits. For φ = 1,000 paths with k = 2, that is N = 1,001 and 500,500 fits (exercise 12.4).

**Why CPCV should overfit less (12.5, the book's argument):**
1. If I strategies with no skill are backtested and their Sharpe ratios y_i have mean 0 and standard deviation σ[y], the best of them is expected to show E[max y] ≈ σ[y]·((1 − γ)Φ⁻¹(1 − 1/I) + γΦ⁻¹(1 − 1/(I e))), γ ≈ 0.5772 (the book cites Bailey et al., 2014, for the proof). The larger σ[y], the larger the false discovery.
2. Walk-forward has high σ[y]: "A large portion of the decisions are based on a small portion of the dataset." So the number of trials I must be controlled; without it, FWER, FDR or PBO can't be computed.
3. CV lowers that variance by training every model on equal, large parts of the data, but still estimates the Sharpe ratio from one path.
4. CPCV averages φ paths. With σ_i² the variance of strategy i's Sharpe ratios across paths and ρ_i their average correlation, the variance of the mean is φ⁻¹σ_i²(1 + (φ − 1)ρ_i), below σ_i² whenever ρ_i < 1. "The more uncorrelated the paths are, ρ_i ≪ 1, the lower CPCV's variance will be." Zero variance is not reachable, because φ has an upper bound.
5. A researcher who doesn't know N and k in advance can't tune the strategy to the paths: a referee can ask for CPCV with given N and k, and "his overfitting efforts will be easily defeated."

**What our simulations show** (section 6, "Walk-forward, CV and CPCV compared"; not from the book):
- **The paths share one dataset, so they are strongly correlated.** The spread of the Sharpe ratio across one dataset's paths was about half the error of the CPCV mean across datasets with no signal (0.23 vs 0.43), and about a third with a signal (0.14 vs 0.40). The spread across paths is a lower bound on the uncertainty, not a confidence interval.
- **CPCV did not reduce selection bias.** Choosing the best of 55 variants by the CPCV mean or by walk-forward gave the same optimism and the same Sharpe ratio on new data, within one standard error, with no signal, a stable signal, and a signal that stopped halfway. With no signal, the CPCV winner had all 9 paths positive in 78% of runs: "positive on every path" is weak evidence.
- **Walk-forward was biased low when there was a signal** (0.77 vs a true 0.90; purged k-fold 0.87, CPCV 0.86): its early models were trained on little data, the book's third pitfall.
- **A CPCV mean was less noisy than one purged k-fold path** (spread 0.43 vs 0.50 with no signal). Walk-forward was the least noisy with no signal (0.38), because its folds don't share training data in both directions.
- **So:** use CPCV for the distribution and for a test the researcher can't tune to, as the book says. Still count every variant and deflate the Sharpe ratio or estimate PBO (`selection-bias-check`); CPCV alone did not do that job here.

**Exercises 12.1–12.5** (our answers; the book gives none):
- 12.1, an AR(1) momentum strategy with Sharpe 1.5 forward and −1.5 on the reversed series: there are no mathematical grounds to disregard the reversed result. A stationary Gaussian AR(1) has the same distribution forward and backward, because its distribution is fixed by its autocovariances, which are symmetric in the lag. A strategy that exploited the AR(1) structure would work in both directions; the two results together point to overfitting (12.2.1).
- 12.2, reporting the shorter warm-up (1.5) and not the longer one (0.7): selection bias. Both are trials; report both and count them.
- 12.3, reporting walk-forward (1.5) and not CV (0.7): selection bias, for the same reason.
- 12.4, 1,000 paths from 100,000 forecasts: C(N − 1, k − 1) = 1,000 with k ≤ N/2 has one solution, N = 1,001 and k = 2 (we checked every N up to 100,000). Each group then has about 100 forecasts, and there are 500,500 splits to fit.
- 12.5, a CPCV mean Sharpe ratio of −1 (standard deviation 0.5) withheld and the paper resubmitted elsewhere: the CPCV result is evidence against the claim. Hiding it is the selective reporting that chapter 11 warns against (record every backtest, recommendation 4).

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

### Walk-forward, CV and CPCV compared

Not from the book. Numpy least squares; the splits come from this skill's helper.
- **Data:** 2,000 daily observations, 10 features drawn independently from N(0, 1), next-day return r = b·x₁ + e with e ~ N(0, 1%), labels one day long.
- **Signal cases:** b = 0 (no signal); b = 0.0791% (sign(x₁) alone has an annualised Sharpe ratio of about 1); or that b for the first 1,000 days and 0 afterwards.
- **Strategy:** the position is the sign of a least-squares forecast.
- **Schemes:**
  - walk-forward: 10 folds, the first never tested, so one path over 1,800 days;
  - purged k-fold: 10 folds, 1% embargo;
  - CPCV: N = 10, k = 2, 1% embargo, giving 45 splits and 9 paths.
- **Truth:** the model refitted on all 2,000 days and traded on new days from the same process.
- Sharpe ratios are annualised with √252.

**1. How noisy is each backtest's Sharpe ratio?** One fixed model (features 1 and 2, with an intercept), no selection; 500 datasets; truth measured on 20,000 new days:

| | No signal: mean (spread) | Signal: mean (spread) | Signal: error vs truth (RMSE) |
|---|---|---|---:|
| Truth | 0.00 | 0.90 | |
| Walk-forward, one path | 0.03 (0.38) | 0.77 (0.42) | 0.44 |
| Purged k-fold, one path | 0.03 (0.50) | 0.87 (0.41) | 0.41 |
| CPCV, mean of 9 paths | 0.03 (0.43) | 0.86 (0.40) | 0.40 |
| CPCV, spread across the 9 paths of one dataset | 0.23 | 0.14 | |

- Walk-forward is biased low when there is a signal: its early models are trained on little data.
- With no signal, one purged k-fold path was the noisiest. Our explanation: each fold's model is trained on the other folds' returns, in both directions, so the folds' PnLs are positively correlated. In walk-forward a fold's model never uses later returns. The same happened without an intercept (spread 0.47 vs 0.37).
- Averaging CPCV's paths reduced the spread of k-fold (0.50 to 0.43), but did not beat walk-forward with no signal. The spread across the paths of one dataset (0.23) was about half the real error of their mean (0.43): the paths reuse the same returns.

**2. Does choosing by CPCV overfit less?** (Use case 24 walks through this one; the code is in `experiments/`.) 55 variants, every least-squares model on 1 or 2 of the 10 features; each scheme picks the variant with the best score (walk-forward: its path's Sharpe ratio; CPCV: the mean over 9 paths); 200 datasets per case. Optimism is the chosen variant's score minus its Sharpe ratio on 2,000 new days:

| Case | Scheme | Chosen score | Sharpe on new days | Optimism (se) | Chose a model with x₁ |
|---|---|---:|---:|---|---:|
| No signal | Walk-forward | 0.59 | 0.03 | 0.56 (0.03) | 19% |
| | CPCV | 0.55 | 0.02 | 0.54 (0.03) | 18% |
| Stable signal | Walk-forward | 1.06 | 0.81 | 0.26 (0.04) | 88% |
| | CPCV | 1.10 | 0.81 | 0.29 (0.04) | 94% |
| Signal stops halfway | Walk-forward | 0.71 | 0.02 | 0.69 (0.03) | 57% |
| | CPCV | 0.69 | 0.02 | 0.67 (0.03) | 53% |

- **Same optimism.** Paired by dataset, walk-forward minus CPCV optimism was 0.02 (se 0.02), −0.04 (0.02) and 0.02 (0.03). The Sharpe ratios on new days differed by 0.02 (0.02), 0.00 (0.02) and −0.00 (0.02).
- **With a stable signal, CPCV chose a model containing x₁ more often.** In 15 datasets only CPCV chose one, and in 4 only walk-forward did (a sign test gives p ≈ 0.02). But the Sharpe ratio on new days was the same.
- **Every path positive is weak evidence.** With no signal, the CPCV winner was positive on all 9 paths in 78% of datasets.
- **PBO separated the cases.** Estimated on the 55 variants' walk-forward returns (`selection-bias-check`, 10 blocks), its median was 0.54 with no signal, 0.17 with a stable signal, and 0.49 when the signal stopped.
- **The limits of this simulation:**
  - the features are independent of each other and over time, so there is little to gain from training on more data;
  - it does not test the book's point 5, a researcher who tunes to a known path;
  - it is one design; with longer labels, serially correlated features or models that need more data, the schemes may differ more.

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
- [ ] Backtest: walk-forward for history, CPCV for a distribution (N, k fixed before looking)
- [ ] CPCV: path spread is a lower bound on uncertainty; all paths positive is weak evidence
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
- for a CPCV backtest: N, k, the mean Sharpe ratio and its spread across paths, with the caveat that paths share the data;
- the number of configurations tried.

## References

- M. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley:
  - ch. 7 "Cross-Validation in Finance": 7.1 Motivation; 7.2 The Goal of Cross-Validation; 7.3 Why K-Fold CV Fails in Finance; 7.4 A Solution: Purged K-Fold CV (7.4.1 Purging the Training Set, 7.4.2 Embargo, 7.4.3 The Purged K-Fold Class); 7.5 Bugs in Sklearn's Cross-Validation; Snippets 7.1–7.4; exercises 7.1–7.5;
  - ch. 9: 9.2 Grid Search Cross-Validation (Snippet 9.1); 9.4 Scoring and Hyper-parameter Tuning;
  - ch. 12 "Backtesting through Cross-Validation": 12.2 The Walk-Forward Method; 12.3 The Cross-Validation Method; 12.4 The Combinatorial Purged Cross-Validation Method; 12.5 How CPCV Addresses Backtest Overfitting; exercises 12.1–12.5.
- D. H. Bailey, J. M. Borwein, M. López de Prado, Q. J. Zhu (2017), "The Probability of Backtest Overfitting", *Journal of Computational Finance* 20(4), 39–69.
- D. H. Bailey, J. M. Borwein, M. López de Prado, Q. J. Zhu (2014), "Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on Out-of-Sample Performance", *Notices of the American Mathematical Society* 61(5), 458ff.
- P. Burman, E. Chow, D. Nolan (1994), "A Cross-Validatory Method for Dependent Data", *Biometrika* 81(2), 351–358.
- J. Racine (2000), "Consistent Cross-Validatory Model-Selection for Dependent Data: hv-Block Cross-Validation", *Journal of Econometrics* 99(1), 39–61.
- C. Bergmeir, R. J. Hyndman, B. Koo (2018), "A Note on the Validity of Cross-Validation for Evaluating Autoregressive Time Series Prediction", *Computational Statistics & Data Analysis* 120, 70–83.
- S. Varma, R. Simon (2006), "Bias in Error Estimation When Using Cross-Validation for Model Selection", *BMC Bioinformatics* 7, 91.
- G. C. Cawley, N. L. C. Talbot (2010), "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation", *Journal of Machine Learning Research* 11, 2079–2107.
- S. Bates, T. Hastie, R. Tibshirani (2024), "Cross-Validation: What Does It Estimate and How Well Does It Do It?", *Journal of the American Statistical Association* 119(546), 1434–1445.
- Y. Bengio, Y. Grandvalet (2004), "No Unbiased Estimator of the Variance of K-Fold Cross-Validation", *Journal of Machine Learning Research* 5, 1089–1105.
- scikit-learn: issues 6231 (open), 9144 (closed as a duplicate of 6231) and 4632 (weighted scoring; metadata routing in `cross_validate`, 1.4); `TimeSeriesSplit(gap=)` and `GridSearchCV(iid=)` removal, 0.24; `fit_params` removed from `cross_val_score`, 1.6. pandas 2.0 removed `Series.iteritems` and `Series.append`.

Further reading (background, not cited above):

- M. Stone (1974), "Cross-Validatory Choice and Assessment of Statistical Predictions", *Journal of the Royal Statistical Society B* 36(2), 111–133.
- R. Kohavi (1995), "A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection", *IJCAI-95*, vol. 2, 1137–1144.
- S. Arlot, A. Celisse (2010), "A Survey of Cross-Validation Procedures for Model Selection", *Statistics Surveys* 4, 40–79.
- C. Bergmeir, J. M. Benítez (2012), "On the Use of Cross-Validation for Time Series Predictor Evaluation", *Information Sciences* 191, 192–213.
- L. J. Tashman (2000), "Out-of-Sample Tests of Forecasting Accuracy: An Analysis and Review", *International Journal of Forecasting* 16(4), 437–450.
- R. J. Hyndman, G. Athanasopoulos (2021), *Forecasting: Principles and Practice*, 3rd ed., OTexts: 5.10 Time series cross-validation.
- C. Nadeau, Y. Bengio (2003), "Inference for the Generalization Error", *Machine Learning* 52(3), 239–281.
- D. R. Roberts et al. (2017), "Cross-Validation Strategies for Data with Temporal, Spatial, Hierarchical, or Phylogenetic Structure", *Ecography* 40(8), 913–929.
