---
name: labeling-methods
description: Choose and build the labels a model learns from at each event - fixed-horizon labels with a constant or volatility-scaled threshold, the triple-barrier method, learning side and size, meta-labeling a primary model or a human's calls (the quantamental way), trend-scanning labels and dropping rare labels - with label overlap, precision, recall, F1, calibration and bet size for a meta-model (López de Prado, 2018, ch. 3; 2020, ch. 5). Use after choosing events (bar-sampling-methods) and before fitting any classifier, when deciding what "the trade worked" means, or when a strategy, rule or analyst already picks the side and only the size is left to learn.
---

# Labeling methods

**Question this answers:** what should a model learn to predict at each event, so that the target matches how the strategy will actually trade?

A label is a claim about what happened after a decision. If it doesn't match the strategy's real exits, the model learns the wrong thing, however good its features. The usual mistake is a fixed horizon with a fixed threshold: in calm periods almost every label is 0, in volatile ones almost none are, and the label ignores stops the strategy would have hit on the way.

Use it on any price series with events: bars from `single-product-bars` or `multi-product-series`, and events from `bar-sampling-methods` (or any list of decision times). Labels come out with `label_start` and `label_end`, ready for purging in `point-in-time-audit`.

## 1. Choose the method

Start from two questions: **does something already decide the side?** and **how will the position exit?**

| Situation | Method | Labels | Why |
|---|---|---|---|
| No side yet; the strategy exits on profit-taking, a stop-loss or a time limit | **Triple barrier, `mode: learn_side`** (book 3.4–3.5) | −1, 0, 1 | The label follows the path, so it matches stops and targets. Barriers must be symmetric: without a side, profit-taking and stop-loss can't be told apart. |
| No side yet; the position is held for a fixed time (a rebalance, a fixed-horizon forecast) | **Fixed horizon with `threshold_target_multiple`** (3.2–3.3) | −1, 0, 1 | Simple and matches the holding rule. Scaling τ by volatility keeps the share of 0 labels stable across regimes. |
| Same, and returns are close to homoscedastic (for example dollar bars that passed the `single-product-bars` diagnostics) | Fixed horizon with a constant `threshold` | −1, 0, 1 | Acceptable only after checking the label balance by regime. The book calls a constant τ on time bars "a very common error". |
| A rule, econometric model or fundamental view already gives the side; you want to learn when to act and how much | **Meta-labeling: triple barrier, `mode: meta`** (3.6–3.7) | 1 (the bet made money) or 0 | Machine learning decides only size, never side, so overfitting is limited. Barriers may be asymmetric, matching the real take-profit and stop. |
| The side comes from a person (a portfolio manager's or analyst's calls) | **The quantamental way: meta-labeling on the human's calls** (3.8) | 1 / 0, plus hit rate by `group` | Shows when to follow or dismiss each person's calls. The book's features: market state, and the person's condition. |
| You want to learn side and size together, with no primary model | Triple barrier `learn_side`, then size from the predicted probability (3.5, 10.3) | −1, 0, 1 | The class gives the side; the probability gives the size. Less robust than meta-labeling when a primary model exists. |
| The horizon itself is unknown (trend-following; "is this the start of a trend?") | **Trend scanning** (2020, ch. 5) | −1, 0, 1 and a t-value | It picks the look-forward window with the strongest trend; \|t\| can weight samples. No barrier width to choose. |
| One class is so rare that a classifier can't learn it | **`drop_rare_labels`** (3.9) | the remaining classes | Removes classes at or below a share (the book uses 5%) when three or more classes exist. |

Quick rules:
- **Prefer the triple barrier over the fixed horizon** whenever the strategy has, or would have, a stop. The book's reason: "It is simply unrealistic to build a strategy that profits from positions that would have been stopped-out by the exchange."
- **Prefer meta-labeling over learning the side** whenever any credible primary model exists, including a simple rule. The book recommends a primary model with high recall and a meta-model that raises precision.
- **Match the barriers to the strategy, not to the results.** Every barrier width, horizon and threshold you try is a trial (`selection-bias-check`).

## 2. Set up the inputs

- **Prices:** `series` [{time, value}] or `bars` with a `field` (default `close`). Labels use simple returns p_t1 / p_t0 − 1, as in the book.
- **Events:** [{time}] at bar times (the helper refuses times that aren't bars). Each can carry a `side` (−1, 0 or 1, where 0 means the primary model passes), a `target`, a `meta_probability` and a `group`. Other keys, such as the output of `bar-sampling-methods`, are ignored.
- **`entry` (required):** `event_bar` if the trade is filled at the event bar's price, `next_bar` if only at the next bar. It sets where every label starts. Choose it from how orders are really filled (`point-in-time-audit`).
- **Targets (the unit width of the barriers, book 3.3):** give `target` per event, or `volatility` to compute one at every event.
  - `volatility` is the EWMA standard deviation of returns over `return_lookback`: `{"bars": k}`, or `{"seconds": s}` for the book's rule (with s = 1 day it is the book's `getDailyVol`).
  - `span` is the EWMA span. It matches pandas' `ewm(span).std()`.
  - `min_returns` (default `span`) is the number of returns needed before an event gets a target. Events without one are dropped and counted.
  - The target uses returns up to the event bar only.
  - Match the lookback to the label horizon. A 1-day volatility is the wrong unit for a 10-minute label.

## 3. Methods

**Fixed horizon (book 3.2–3.3).**
- The return is r = p_{t0+h} / p_{t0} − 1. The label is 1 if r > τ, −1 if r < −τ, and 0 otherwise.
- τ is either a constant `threshold` or `threshold_target_multiple` × target.

**Triple barrier (book 3.4).**
- The barriers are:
  - **Profit-taking:** at `profit_taking` × target.
  - **Stop-loss:** at `stop_loss` × target. A multiple of 0 switches that barrier off.
  - **Vertical:** `{"bars": h}`, `{"seconds": s}` (the first bar at or after t0 + s), or `null` for none.
- The label ends at the first touch. Comparisons are strict, as in the book's code.
- **`learn_side`:** the label is the sign of the return at the touch. With `vertical_label: "zero"`, a touch of the vertical barrier is labelled 0. The book prefers the sign but suggests trying 0.
- **`meta`:** the label is 1 if the side-adjusted return is above 0, and 0 otherwise.
- `min_target` drops events whose target is too small to trade (the book's `minRet`).
- The output names the configuration [profit-taking, stop-loss, vertical] and how the book assesses it:
  - Useful: [1,1,1], [0,1,1] and [1,1,0].
  - Less realistic: [0,0,1], [1,0,1] and [1,0,0].
  - Refused: [0,1,0] ("aimless") and [0,0,0], which gives no label.
- **One deviation from the book:** events whose vertical barrier lies after the data are dropped. The book keeps those that touched a horizontal barrier, which keeps only the resolved ones near the end.

**Meta-labeling (book 3.6–3.7) and bet size (book 10.3).**
- The primary model's precision is the share of its bets labelled 1, and is the base rate a meta-model must beat. Taking every bet has recall 1 and F1 = 2p/(1 + p).
- With `meta_probability`, the helper reports, for each threshold, the number of bets kept, precision, recall, F1 and the mean return of the kept bets. It also gives the Brier score against a constant base-rate forecast, a calibration table, and bet sizes.
- The bet size is m = 2Φ(z) − 1, with z = (p − ½)/√(p(1 − p)), for p > ½. Otherwise the size is 0.
- **The probabilities must be out-of-sample**, from purged cross-validation (book ch. 7), or every number here is optimistic.

**The quantamental way (book 3.8).**
- Give each human call as an event with its `side` and a `group` (the person, desk or source).
- `by_group` reports each group's hit rate with a Wilson 95% interval, and its mean return. A group whose interval sits below the overall precision is a candidate to dismiss, or to bet smaller.
- A meta-model trained on those calls, with features such as market regime and the person's track record, then sizes each call.

**Trend scanning (López de Prado, 2020, ch. 5, as reproduced in public code).**
- For each horizon L in `horizons` [min, max], the helper fits an OLS regression of the price (`on: "price"` or `"log_price"`) on time over the L bars starting at t0.
- The label is the sign of the slope's t-value at the L with the largest |t|. `min_abs_t` gives 0 below that size; it is an option, not the book's.
- A perfect fit gives a non-finite t, which is set to 0 as in the reproduced code, and counted.
- The label ends at the end of the *longest* window, because all windows were looked at to choose it. `trend_end` gives the end of the chosen window.

**Dropping rare labels (book 3.9).**
- `drop_rare_labels: {"min_share": 0.05}` on any method. While three or more classes remain, the class whose share is at or below the minimum is dropped.
- Meta-labels have two classes, so nothing is dropped from them.

**Comparing settings.** Any method can be given a list of settings, which runs each on the same events (for example a constant against a volatility-scaled threshold).

## 4. Run it

```bash
python3 -I scripts/labels.py < labels.json
```

## 5. Read the output

- **`by_label`:** the counts, shares and mean return of each class. Look at the share of 0 labels in calm and volatile periods; a constant threshold makes it swing.
- **`dropped_*`:** events lost to warm-up, a small target, the end of the data or no barrier being touched. If many are lost, the label sample is no longer the event sample.
- **`by_barrier`:** which barrier ended the labels. Mostly vertical means the horizontal barriers are too wide for the horizon; mostly horizontal within a bar or two means they are too narrow.
- **`bars_held`, `concurrency`:**
  - Labels that overlap share returns and are not independent observations. Mean uniqueness is 1 when no labels overlap (book 4.3–4.4).
  - Below 1, weight samples by uniqueness, and purge and embargo in cross-validation. Feed `label_start`/`label_end` into `point-in-time-audit`.
- **`primary` and `by_group`:** a precision whose interval includes the break-even hit rate is not evidence of skill.
- **`meta_model.by_threshold`:** a meta-model is useful if precision and the mean return per kept bet rise at an acceptable cost in recall. Compare F1 with `f1_if_every_bet_taken`; a meta-model can raise precision without raising F1.
- **`meta_model.calibration` and Brier:** mean probability against hit rate in each bin. Overconfident probabilities inflate bet sizes. Calibrate them first (Platt scaling or isotonic regression, on held-out data). Meyer, Barziy & Joubert (2023) find that calibration matters most for fixed sizing functions such as this one.

## 6. Pitfalls

- **Look-ahead in the target:** the target and side must be known at the event. The helper's volatility uses returns up to the event bar only. If you supply `target` or `side`, check that it does the same.
- **Label windows leak in cross-validation:** a label uses prices up to `label_end`. Purge training labels that overlap the test window, and embargo after it (`point-in-time-audit`).
- **Meta-model trained and scored on the same data:** in-sample probabilities make every precision and F1 here optimistic.
- **Barriers tuned on results:** choose the profit-taking, stop-loss and vertical barrier from the strategy's risk rules, before testing. Count every setting you tried as a trial.
- **Labelling every bar:** neighbouring bars give nearly identical overlapping labels. Label at events (`bar-sampling-methods`).

## 7. Report

State:
- the events and their source, and the entry rule;
- the target (method, lookback, span) and the method's settings, with the book's assessment of the barrier configuration;
- the label counts by class, and in calm and volatile periods;
- the events dropped and why;
- the barriers touched and mean uniqueness;
- for meta-labels, the primary precision with its interval, and precision, recall and F1 at the chosen threshold against taking every bet, with calibration.

## References

- M. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley:
  - ch. 3 "Labeling" (3.2 The Fixed-Time Horizon Method, 3.3 Computing Dynamic Thresholds, 3.4 The Triple-Barrier Method, 3.5 Learning Side and Size, 3.6 Meta-Labeling, 3.7 How to Use Meta-Labeling, 3.8 The Quantamental Way, 3.9 Dropping Unnecessary Labels);
  - ch. 4 (sample weights: concurrency and uniqueness), ch. 7 (purged cross-validation) and ch. 10 (10.3 bet sizing from predicted probabilities).
- M. López de Prado (2020), *Machine Learning for Asset Managers*, Cambridge University Press, ch. 5 "Financial Labels" (trend scanning; implemented here as reproduced in public code).
- J. F. Joubert (2022), "Meta-Labeling: Theory and Framework", *Journal of Financial Data Science* 4(3), 31–44.
- M. Meyer, J. F. Joubert, M. Alfeus (2022), "Meta-Labeling Architecture", *Journal of Financial Data Science* 4(4), 10–24.
- M. Meyer, I. Barziy, J. F. Joubert (2023), "Meta-Labeling: Calibration and Position Sizing", *Journal of Financial Data Science* 5(2), 23–40.
- D. Thumm, P. Barucca, J. F. Joubert (2023), "Ensemble Meta-Labeling", *Journal of Financial Data Science* 5(1), 10–26.
- C. J. van Rijsbergen (1979), *Information Retrieval*, 2nd ed., Butterworths, ch. 7 (precision, recall and the F-measure).
- J. C. Platt (2000), "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods", in *Advances in Large Margin Classifiers*, MIT Press, 61–74.
- A. Niculescu-Mizil, R. Caruana (2005), "Predicting Good Probabilities with Supervised Learning", *Proceedings of the 22nd ICML*, 625–632.
- G. W. Brier (1950), "Verification of Forecasts Expressed in Terms of Probability", *Monthly Weather Review* 78(1), 1–3.
- E. B. Wilson (1927), "Probable Inference, the Law of Succession, and Statistical Inference", *Journal of the American Statistical Association* 22(158), 209–212.
- T. J. Moskowitz, Y. H. Ooi, L. H. Pedersen (2012), "Time Series Momentum", *Journal of Financial Economics* 104(2), 228–250 (ex-ante EWMA volatility, as for targets here).
