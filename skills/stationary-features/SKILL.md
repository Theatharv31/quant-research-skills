---
name: stationary-features
description: Makes model features stationary while keeping as much memory as possible - fractional differentiation (fixed-width window FFD and expanding window), the search for the minimum d that passes an ADF unit-root test, a KPSS cross-check, the correlation kept with the original series, the data lost to the window, and choosing d on training data only. Use when preparing features for supervised learning, when a price, level, spread or cumulative feature (cumulative volume, order-flow imbalance, open interest) fails a stationarity or unit-root test, when choosing between returns and levels, or when asked about fracdiff, FFD, fractional differencing or keeping memory in stationary features.
---

# Stationary features

**Question this answers:** how little does a feature need to be differenced to be stationary, and how much of its memory survives?

Supervised learning needs stationary features: a new observation is mapped to many past labelled examples, and if the feature's distribution drifts there are no comparable examples (López de Prado, 2018, section 5.2). Returns (d = 1) are stationary but keep almost none of the price's memory; log prices keep all of it but are not stationary. Fractional differentiation searches the range in between. In the book's words, stationarity is "a necessary, non-sufficient condition" for a model's performance: this skill makes features usable, not predictive. Which features predict is the next step (feature importance, AFML ch. 8).

**Terms used here:**
- **d:** the order of differencing. d = 0 is the series itself, d = 1 its first difference, 0 < d < 1 a weighted sum of current and past values.
- **FFD:** fixed-width window fracdiff (book 5.5.2): the same weights for every value, dropping weights smaller than `threshold` (τ).
- **d\*:** the smallest d on the grid that meets the chosen criterion.
- **Book settings:** ADF with a constant and 1 lag, criterion `"adf"` (the helper's defaults, as the book's Snippet 5.4).
- **Strict settings:** ADF lags chosen by AIC, criterion `"adf_and_kpss"` (our addition).

## 1. Decide per feature: answer in order

1. **Is the feature already a change, ratio, rate or oscillator** (returns, a z-score, an RSI, a funding rate)?
   - Run the d search with `transform: "none"`. The grid starts at 0, so `d_star: 0` means no differencing is needed (book 5.6), and that is the answer.
   - The book (5.7) also suggests cumulating a feature and then applying FFD (`transform: "cumsum"`). Use it only if you want fracdiff memory on purpose: the cumulative sum has a unit root, and FFD at d\* < 1 keeps part of it (`weight_sum`, section 5). Prefer d = 0 when the feature already passes.
2. **Is it a level or a cumulative quantity** (a price, cumulative volume or order flow, open interest, a spread level)?
   - `transform: "log"` for prices and other positive levels; `"none"` for levels that can be zero or negative. Never `cumsum` a series that is already cumulative.
   - Prices must be one continuous series: back-adjust rolls, splits and other jumps first (`multi-product-series`). A jump enters every FFD value whose window contains it.
   - If the level drifts (a trend), use `"regression": "ct"` in `adf` and `kpss`: the FFD series keeps `weight_sum` × the trend.
3. **Set `search.until` to the last timestamp of the training window.** It is inclusive and must come before the test period. Choosing d on data the model is later tested on is look-ahead; the helper warns if `until` is null or at or after the last value.
4. **Choose the window threshold τ from the data length.** If unsure, use `threshold: 0.01` (the book's Snippet 5.4). Omitting it gives the helper's default, 1e-5 (Snippet 5.3), which needs thousands of values:

| τ | Window at d = 0.1 | d = 0.35 | d = 0.5 |
|---|---:|---:|---:|
| 1e-2 | 7 | 11 | 9 |
| 1e-3 | 61 | 60 | 43 |
| 1e-4 | 502 | 331 | 199 |
| 1e-5 | 4,075 | 1,825 | 926 |

   The widths follow from the weights alone. With 1,500 values, τ = 1e-5 leaves none at d = 0.1 or 0.35. Keep the window under a quarter of the values (the helper warns above that).
5. **Use FFD, not the expanding window.** The book's expanding window adds a negative drift (Figure 5.3), and its weight-loss rule drops much of the start: with τ = 0.01 and 1,200 values it dropped 795 values at d = 0.2 and 438 at d = 0.4.
6. **Run the book settings, then the strict settings, and decide d by section 5.** d\* depends on the test settings.

**One series per run.** Run the helper once per instrument and feature. Use one d per feature across instruments only if their d\* values agree; otherwise state the choice.

## 2. Minimal input (copy and edit)

The helper uses only the Python 3 standard library. Run it from this skill's directory; do not read it:

```bash
python3 -I scripts/fracdiff.py < fracdiff.json
```

On bad input it prints `{"error": "..."}` to stderr and exits 2: unknown keys, a missing `transform` or a missing `search.until` are refused, never guessed. Read the message, fix the input, rerun. A test that cannot run at one d is reported as `error` in that grid row.

Finding d with the book settings, for daily closes whose training window ends on 2027-12-31:

```json
{
  "series": [{"time": "2025-01-06T20:00:00Z", "value": 100.0}, "..."],
  "transform": "log",
  "method": "ffd",
  "threshold": 0.01,
  "search": {"until": "2027-12-31T20:00:00Z", "refine_step": 0.02},
  "include_series": false
}
```

The strict settings: in the input above, replace `search` with these two keys and keep everything else:

```json
"adf": {"regression": "c", "lags": {"auto": "aic"}},
"search": {"until": "2027-12-31T20:00:00Z", "criterion": "adf_and_kpss"}
```

Transforming the whole series at a chosen d (the output `series` is the feature, one value per timestamp after the window):

```json
{"series": ["..."], "transform": "log", "threshold": 0.01, "d": 0.4}
```

- `transform` is required: `"log"`, `"none"`, `"cumsum"` or `"log_cumsum"`.
- `bars` from `single-product-bars` work in place of `series`, with `"field": "close"`; the time is each bar's `end`.
- `d_values` defaults to 0, 0.1, …, 1 (Snippet 5.4).
- Leave KPSS on. `"kpss": false` only saves time on book-settings runs; the helper refuses it with `adf_and_kpss`.
- In a search, `series` holds the values at d\*, over the whole series. The full schema is in the docstring of `scripts/fracdiff.py`.

## 3. Workflow (copy this checklist)

```text
- [ ] For each feature, answer section 1: transform, threshold, until
- [ ] Run the book settings; on an error, read it, fix the input, rerun
- [ ] Run the strict settings; note d* and d_star_stable under both
- [ ] Read every warning (section 5) and act on it
- [ ] Choose d (section 5) and keep it fixed for the test period. Every d and threshold
      tried is a trial (selection-bias-check)
- [ ] Transform the whole series at that d (each value uses only past values)
- [ ] Check that the feature predicts (feature-importance, AFML ch. 8), with
      walk-forward or combinatorial purged validation (AFML ch. 7, 12)
- [ ] Report (section 7)
```

## 4. What the helper does

- **Weights** (book 5.4.2, Snippet 5.1): w₀ = 1, w_k = −w_{k−1}(d − k + 1)/k.
- **FFD** (5.5.2, Snippet 5.3): keep w₀…w_l while |w_k| ≥ τ; each value is Σ w_k x_{t−k} over that window, and the first l values are dropped. The book does not print `getWeights_FFD`; the helper follows the text of 5.5.2.
- **Expanding window** (5.5.1, Snippet 5.2): the value at t uses all weights up to t; the first `skipped` values are dropped exactly as Snippet 5.2 counts them.
- **The search** (5.6–5.7, Snippet 5.4): for each d, difference the series, test the values up to `until`, and report d\* as the smallest d meeting the criterion. `refine_step` scans in finer steps below the first grid pass (our addition). `d_star_stable` is the smallest grid d from which every larger grid d passes.
- **Tests:** ADF (default: constant, 1 lag, as the book) and KPSS (not in the book; null of stationarity, p-value bounded to 0.01–0.10, `pvalue_bound` says which side). Formulas, sources and validation against statsmodels and the book's snippets: the docstring of `scripts/fracdiff.py` and `docs/methodology.md`.
- **Per d:** `window_width` or `skipped`, `dropped`, `weight_sum`, `n_tested`, `adf`, `kpss`, `corr_with_original` (as Snippet 5.4).

## 5. Read the output

**d\* is a property of the test, not only of the data.** ADF's null is a unit root; KPSS's null is a short-memory stationary series. Each rejects series that are neither. Our own simulation (60 series per cell, n = 1,000 and 3,000 values, FFD, AIC lags up to the statsmodels default, KPSS with a constant and automatic lags; not from the book), median d\* with the number of series where no d up to 1 passed:

| True series | τ | Book settings (ADF, 1 lag) | ADF, AIC lags | ADF 1 lag and KPSS |
|---|---|---|---|---|
| Random walk (stationary only at d = 1) | 0.01 | 0.3 | 0.9 | 1.0 (5 of 60 none) |
| Random walk | 1e-4 | 0.2 | 0.3 | 0.6 at n = 1,000; 1.0 at n = 3,000 |
| Fractional order 0.4 (stationary: d\* = 0 is right) | 0.01 | 0.0 | 0.0 | 0.4 at n = 1,000; 0.7 at n = 3,000 |
| Fractional order 0.7 (not stationary) | 0.01 | 0.0 | 0.0 | 1.0 |

So:
- **The book settings under-difference.** On random walks they give d\* ≈ 0.3, much like the book's E-mini result (d ≈ 0.35, correlation 0.995, section 5.6). The book states that a series with a unit root has d\* < 1 and that all 87 futures in its Table 5.1 pass below 0.6. With a finite window that cannot make a unit root disappear (`weight_sum`, below), so "minimum d for stationarity" is a finite-sample, test-dependent number, not a property of the series. This does not show the book's futures results are wrong; the test cannot tell.
- **Adding KPSS over-differences long memory.** KPSS also rejects stationary series with long memory (Lee & Schmidt, 1996, study its power against such alternatives), which is the memory fracdiff tries to keep. Don't treat the d\* from the strict settings as the true one either.
- **`weight_sum`** is the sum of the weights applied. With a finite window and 0 < d < 1 it is not 0, and the output equals `weight_sum` × the oldest level in the window plus a combination of changes. A unit root, drift or jump in the input survives in the output, scaled by `weight_sum` (simple algebra, not from the book). It is 0 at d = 1.
- **Theory, for reference:** a fractionally integrated series of order δ is stationary only for δ < ½ (Hosking, 1981). Differencing a random walk by d leaves order 1 − d, so even an infinite window needs d > ½.

**What to do with a range:** treat d as a model choice, not a test result.
- Take the candidates: the book-settings d\*, the strict d\* (or the largest d tried), and d = 1.
- Build each feature, and keep the one that predicts best out of sample. Candidates with a large `weight_sum` still behave like levels: validate with walk-forward or combinatorial purged cross-validation (AFML ch. 12), since ordinary k-fold trains on periods after the test fold, and tree models can't extrapolate beyond the levels seen in training.
- Count each candidate as a trial, and keep the chosen d fixed out of sample.

**`warnings`:** act on these. They flag:
- d chosen on the whole series (`until` null, or at or after the last value);
- a window that drops over a quarter of the values;
- no d meeting the criterion (needing d > 1 points to a trend, drift or an order-2 series; the book links explosive series to d\* > 1), or d\* = 0;
- d\* resting on ADF alone (run the strict settings);
- KPSS rejecting stationarity at d\*;
- `weight_sum` above 0.05 at d\*;
- a result that is not monotone in d (`d_star_stable` differs from the first pass);
- fewer than 250 tested values (the tests have little power).

**Memory:** `corr_at_d_star` against `corr_at_d_1` shows how much the feature still resembles the level. It is a weak measure of useful memory: most of it is the shared random walk. Usefulness is decided by prediction, not by this correlation.

## 6. Beyond this skill

Not computed here:
- **Which features predict:** feature importance (MDI, MDA, SFI; AFML ch. 8), in `feature-importance`.
- **Validation without leakage:** purged and embargoed cross-validation (AFML ch. 7) and combinatorial purged cross-validation (ch. 12), both in `purged-cross-validation`.
- **Structural breaks** (AFML ch. 17): a break can make a level look non-stationary, or a differenced series look stationary within one regime.
- **Cointegration:** the book (5.7) presents FFD as an alternative to it for ML forecasting.

## 7. Report

State, for each feature:
- the transform, the method and τ, and the values dropped to the window;
- the training window used to choose d (`until`);
- d\* and `d_star_stable` under the book and strict settings, the d chosen and why;
- ADF and KPSS results, `weight_sum`, and the correlation with the original at the chosen d, against d = 1;
- the warnings and how each was handled;
- how the feature performed out of sample, or that this is still to be checked.

## References

- M. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley, ch. 5 "Fractionally Differentiated Features" (5.2 The Stationarity vs. Memory Dilemma, 5.4 The Method, 5.5 Implementation: 5.5.1 Expanding Window, 5.5.2 Fixed-Width Window Fracdiff, 5.6 Stationarity with Maximum Memory Preservation, 5.7 Conclusion; Snippets 5.1–5.4); ch. 7 (cross-validation), ch. 8 (feature importance), ch. 12 (combinatorial purged cross-validation), ch. 17 (structural breaks).
- J. R. M. Hosking (1981), "Fractional Differencing", *Biometrika* 68(1), 165–176.
- D. A. Dickey, W. A. Fuller (1979), "Distribution of the Estimators for Autoregressive Time Series with a Unit Root", *Journal of the American Statistical Association* 74(366), 427–431.
- S. E. Said, D. A. Dickey (1984), "Testing for Unit Roots in Autoregressive-Moving Average Models of Unknown Order", *Biometrika* 71(3), 599–607.
- G. W. Schwert (1989), "Tests for Unit Roots: A Monte Carlo Investigation", *Journal of Business & Economic Statistics* 7(2), 147–159.
- J. G. MacKinnon (1994), "Approximate Asymptotic Distribution Functions for Unit-Root and Cointegration Tests", *Journal of Business & Economic Statistics* 12(2), 167–176.
- J. G. MacKinnon (2010), "Critical Values for Cointegration Tests", Queen's Economics Department Working Paper No. 1227.
- D. Kwiatkowski, P. C. B. Phillips, P. Schmidt, Y. Shin (1992), "Testing the Null Hypothesis of Stationarity against the Alternative of a Unit Root", *Journal of Econometrics* 54(1–3), 159–178.
- B. Hobijn, P. H. Franses, M. Ooms (2004), "Generalizations of the KPSS-test for Stationarity", *Statistica Neerlandica* 58(4), 483–502.
- D. Lee, P. Schmidt (1996), "On the Power of the KPSS Test of Stationarity against Fractionally-Integrated Alternatives", *Journal of Econometrics* 73(1), 285–302.
- A. N. Jensen, M. Ø. Nielsen (2014), "A Fast Fractional Difference Algorithm", *Journal of Time Series Analysis* 35(5), 428–436 (cited by the book for fast computation; not used here).
