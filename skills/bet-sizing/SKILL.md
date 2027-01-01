---
name: bet-sizing
description: Turns forecasts into position sizes, following AFML ch. 10 - strategy-independent sizing from bet concurrency (budget, mixture of two Gaussians), meta-labelling, sizes from predicted probabilities with the z-statistic rule m = 2Phi(z) - 1 (binary and multi-class, one-versus-rest), averaging the bets still active, size discretisation against overtrading, and dynamic position sizes with limit prices (sigmoid and power functions), with the Kelly criterion and fractional Kelly as a benchmark. Computes sizes, averaged and discretised positions with turnover, concurrency sizes, and target positions with correct limit prices (the book's snippet is wrong for sells). Use when converting model probabilities or meta-labels into positions, choosing between equal, probability-based or Kelly sizing, when positions churn, when several signals overlap in time, or when setting limit prices for a target position.
---

# Bet sizing

**Question this answers:** given the forecasts, how large should each position be, and how should it change as new forecasts arrive and prices move?

The book's warning: "Your ML algorithm can achieve high accuracy, but if you do not size your bets properly, your investment strategy will inevitably lose money" (10.1). Its example: two strategies make the same correct forecast, but one adds when the price first moves against it and the other is forced to cut; the first makes 0.5, the second loses 0.125. Sizing decides how a correct forecast turns into PnL.

**Where it sits:** after the labels and meta-labels (`labeling-methods`, AFML ch. 3), a model (`ensemble-methods`), and tuning with a probability-aware score (`hyperparameter-tuning`, ch. 9). Before the backtest: sizes drive turnover and costs (`cost-and-turnover`) and every sizing rule tried is a trial (`selection-bias-check`); then review the backtest (`backtest-pitfalls`, ch. 11).

**Terms used here:**
- **Bet size m:** the position as a share of the maximum, in [−1, 1]; the sign is the side.
- **Active bet:** a bet between its start t0 and its end t1 (the first barrier touched, ch. 3).
- **Concurrency:** the number of active long bets c_l and short bets c_s at a time.
- **Calibrated probability:** among forecasts of probability p, a share p turn out right.
- **Kelly fraction:** the fraction of capital that maximises expected log wealth for a bet with known odds (Kelly, 1956).

## 1. What chapter 10 says

| Section | Method | Inputs |
|---|---|---|
| 10.2 | **Mixture:** fit two Gaussians to the net concurrency c = c_l − c_s; size (F(c) − F(0)) / (1 − F(0)) for c ≥ 0, (F(c) − F(0)) / F(0) for c < 0 | bet times and sides only |
| 10.2 | **Budget:** m = c_l / max c_l − c_s / max c_s, so the maximum position is not reached before the last concurrent signal | bet times and sides only |
| 10.2 | **Meta-labelling:** a second model gives the probability that the primary model's signal is right; that probability sets the size | a meta-model (ch. 3) |
| 10.3 | **Size from probability:** z = (p − 1/K) / √(p(1 − p)), m = x (2Φ(z) − 1); K classes, x the predicted label | calibrated probabilities |
| 10.4 | **Average the active bets** instead of letting each new bet override the last | sizes and t1 |
| 10.5 | **Discretise:** m* = round(m / d) d, d in (0, 1] | a step d |
| 10.6 | **Dynamic size and limit price:** m = x / √(w + x²), x = forecast − price; target int(m Q); a limit price that avoids realising losses | forecast price, market price, Q |

- The mixture: "we could size the bet as 0.9 when the probability of observing a signal of greater value is only 0.1". Stronger concurrency, larger size, but never all at once.
- 10.3: "Uncertainty is absolute when all outcomes are equally likely", so p = 1/K gives size 0. For meta-labelling, the predicted label is 1 (take the trade) or 0 (pass) and the size is multiplied by the primary model's side (Snippet 10.1).

## 2. Which sizing, when

1. **No model probabilities, only signals:** budget or mixture sizing from concurrency (10.2). They need nothing but the bets' times and sides, and keep room to add as signals pile up. Both use the whole sample's distribution (the maximum count, the fitted mixture): in a backtest use only past data, or the sizes look ahead.
2. **A meta-labelling model or a classifier with probabilities:** size from probability (10.3) or Kelly (section 3), **only after checking calibration** on out-of-sample folds. Both turn the probability into size; if p is overconfident, both bet too much.
3. **Overlapping bets:** average the active bets (10.4), then discretise (10.5). Without it, each new forecast resets the position.
4. **Execution:** dynamic sizes and limit prices (10.6) when the forecast is a price level and the position should shrink as the price approaches it.

**Examples:**
- A trend signal fires often and its bets overlap for weeks: budget sizing keeps each new signal adding a slice instead of jumping to full size.
- A meta-model says 0.62 that the primary long is right: 2Φ(z) − 1 gives 0.20 of the maximum; Kelly at even odds gives 0.24 (2p − 1), half Kelly 0.12.
- A model re-forecasts every bar with bets lasting 20 bars: averaging plus a 0.1 step cuts the number of trades; check the cost saved against the signal lost (section 7).

## 3. The probability rule and Kelly

The book's rule treats p as a test statistic against "no information" (p = 1/K). It is a mapping, not a test: the "z" has no sample size in it. For two outcomes:

| p | 0.55 | 0.6 | 0.7 | 0.8 | 0.9 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|
| AFML 2Φ(z) − 1 | 0.080 | 0.162 | 0.338 | 0.547 | 0.818 | 0.961 |
| Kelly at even odds, 2p − 1 | 0.10 | 0.20 | 0.40 | 0.60 | 0.80 | 0.90 |

- The two cross at p ≈ 0.882: the book's rule bets less than Kelly for weaker signals and more for stronger ones; it rounds to 1.000 at p = 0.99.
- **Kelly** (Kelly, 1956; Thorp, 2006): for a bet won with probability p paying b per unit staked, f* = (bp − q)/b, q = 1 − p; at even money "f* = p − q", i.e. 2p − 1. It maximises the long-run growth of capital when p and b are known.
- **Fractional Kelly:** p is estimated, not known. Thorp: "'half Kelly' has 3/4 the growth rate but much less chance of a big loss". MacLean, Thorp & Ziemba (2010): "The impact of estimation errors can be moderated with a fractional Kelly strategy", and "its suggested wagers may be very large".
- **Both rules need calibrated probabilities.** Many models' probabilities are not: boosted trees push them away from 0 and 1, Naive Bayes toward them (Niculescu-Mizil & Caruana, 2005), and an SVM's come from a separate Platt fit. Check with a reliability table (e.g. `hyperparameter-tuning`'s calibration bins; recalibrate with scikit-learn's `CalibratedClassifierCV`, sigmoid or isotonic; isotonic "tends to overfit" below about 1,000 calibration samples). In scikit-learn ≥ 1.9, `SVC(probability=True)` is deprecated in favour of `CalibratedClassifierCV(SVC(), ensemble=False)`.
- **More than two classes** (one-versus-rest): with K = 3, p = 0.5 already gives 0.26; with K = 10, 0.58. The rule sizes by how far p is above 1/K, not by the chance of being right; check that this is what you want when K is large.

**What miscalibration does** (our simulation, section 7, A): with calibrated probabilities, the book's rule and Kelly grew capital at almost the same rate; with probabilities three times too confident (on the logit scale), both lost capital while half Kelly still grew. The Sharpe ratio barely changed, because it ignores the scale of the bets. Overconfidence shows up in growth and drawdowns, not in the Sharpe ratio.

## 4. Averaging and discretisation (10.4–10.5)

- **Averaging:** at each time a bet starts or ends, the position is the mean size of the bets still active (t0 ≤ t < t1, or t1 unknown); 0 when none. The book: overriding each old bet with the new one "is likely to lead to excessive turnover".
- **Discretisation:** round the averaged size to a step d, so small changes don't trigger trades. The book's code (and this helper) rounds halves to even, as numpy and pandas do: with d = 0.2, 0.5 becomes 0.4 and 0.9 becomes 0.8. Floating point moves some values: with d = 0.1, 0.15 becomes 0.1.
- **The trade-off:** both cut turnover; both also delay or dampen the response to new information. Measure both sides with costs (section 7).

In the book's exercise 10.2 setting (10,000 daily bets, p uniform in [0.5, 1], random sides, holding 1–25 days; first 3,000 time points), turnover per time point was 0.66 with override and 0.05 with averaging; the number of position changes was 2,999 unrounded, 2,112 with d = 0.05 and 1,418 with d = 0.1.

## 5. Dynamic sizes and limit prices (10.6)

- Size m(w, x) = x / √(w + x²), x = f − p (forecast minus market price); target position int(m Q) with Q the maximum position. As p → f the target → 0: the position is taken off as the forecast is realised.
- **Calibrate w** from a chosen pair (x, m): w = x²(m⁻² − 1). The book: m = 0.95 at x = 10 gives w = 10.80; with f = 115, p = 100, Q = 100 the target is 97 (and 95 for f = 110).
- **Limit price:** the average, over the units to trade, of the price at which each unit's size would be the target: L(f, w, m) = f − m √(w / (1 − m²)). For the book's order of 97 units: 112.3657, between the price and the forecast. Because the function is monotonic, "the algorithm cannot realize losses as p_t → f_i".
- **The power function** m = sgn(x)|x|^w on x in [−1, 1] is the book's alternative: it reaches ±1 exactly and its curvature is set directly by w (exercise 10.6 asks for its equations). The helper uses x/s, with s the divergence at which the size reaches 1, calibrates w = ln m / ln(x/s), and inverts L = f − sgn(m) s |m|^(1/w). These equations are ours.

## 6. The helper

Standard library only. Run it from this skill's directory; don't read the code (if you need the full schema, read only the docstring at the top of `scripts/bet_size.py`):

```bash
python3 -I scripts/bet_size.py < bets.json
```

On bad input it prints `{"error": "..."}` to stderr and exits 2; unknown keys are refused. Read the message, fix the input, rerun.

**Input:**

```json
{"probability": {"p": [0.62, 0.81], "pred": [1, 1], "side": [1, -1], "step": 0.1,
                 "kelly": {"payoff_ratio": 1.0, "fraction": 0.5}},
 "active": {"bets": [{"t0": "2024-03-01T10:00", "t1": "2024-03-04T16:00", "size": 0.25},
                     {"t0": "2024-03-02T10:00", "t1": null, "size": -0.5}], "step": 0.1},
 "concurrency": {"bets": [{"t0": 0, "t1": 10, "side": 1}, {"t0": 3, "t1": 8, "side": -1}],
                 "methods": ["budget", "mixture"]},
 "dynamic": {"forecast": 115, "price": 100, "max_position": 100, "position": 0,
             "calibration": {"divergence": 10, "size": 0.95}, "function": "sigmoid"}}
```

Every section is optional; give at least one. `p` is the probability of the predicted label (at least 1/K). For meta-labelling, `pred` is 1 (take) or 0 (pass) and `side` is the primary model's side; for a classifier, `pred` is the predicted label's side (and size), e.g. −1 or 1. Times are numbers or ISO-8601 strings, all of one kind.

**What to read in the output:**
- `probability.size` (and `kelly_size`), `summary` (mean size, share at 90% or more of full size).
- `active.series`: per change point, the averaged (and discretised) size and the override size; `turnover`: total change and number of changes, averaged vs override.
- `concurrency.series`: long, short and net counts, `budget_size`, `mixture_size`; `mixture`: the fitted weights, means and standard deviations.
- `dynamic`: `w`, `target_position`, `order`, `limit_price`, `units`.
- `warnings`: act on every one.

## 7. What the choices do: our experiments

Not from the book.

**A. Sizing rules and calibration.** 200,000 even-money bets per run, 10 runs. Each bet has its own true probability (logit ~ N(0.2, 0.4²), mean probability of the better side 0.587). The model's probability is the truth (calibrated), the truth's logit times 3 (overconfident), or times 0.5 (underconfident). Position = size × capital; growth = mean log(1 + size × outcome):

| Probabilities | Sizing | Sharpe per bet | Log growth per bet |
|---|---|---:|---:|
| Calibrated | equal (size 1) | 0.176 | ruin at the first loss |
| | Kelly 2p − 1 | 0.218 | 0.0233 |
| | half Kelly | 0.218 | 0.0173 |
| | AFML 2Φ(z) − 1 | 0.218 | 0.0226 |
| Overconfident ×3 | Kelly 2p − 1 | 0.216 | **−0.0487** |
| | half Kelly | 0.216 | 0.0218 |
| | AFML 2Φ(z) − 1 | 0.218 | **−0.0568** |
| Underconfident ×0.5 | Kelly 2p − 1 | 0.218 | 0.0176 |
| | AFML 2Φ(z) − 1 | 0.218 | 0.0152 |

- Sizing by probability raised the Sharpe ratio from 0.176 (equal sizes) to 0.218: the bets with more edge got more capital.
- With calibrated p, Kelly grew fastest, as it should; the book's rule was close (0.0226 vs 0.0233).
- With overconfident p, full Kelly and the book's rule lost capital; half Kelly still grew (0.0218, close to calibrated full Kelly's 0.0233), because halving undid most of the overconfidence. Underconfident p only cost some growth.
- The Sharpe ratio hardly moved across calibrations: it is blind to bet scale. Judge a sizing rule by growth or drawdown, not by Sharpe alone.

**B. Averaging and discretisation, with costs.** 200,000 bars, bar volatility 1%, a slowly varying drift; a bet starts on 20% of bars, lasts 5–30 bars, and its side and probability come from a noisy estimate of the drift (AFML size). Costs in basis points of the traded notional; Sharpe annualised with 252 bars; 5 runs:

| Position | Gross Sharpe | Turnover per bar | Position changes per 1,000 bars | Net Sharpe, 1 / 5 / 10 bp |
|---|---:|---:|---:|---|
| Latest bet overrides | 2.78 | 0.041 | 213 | 2.77 / 2.72 / 2.65 |
| Average of active bets | 2.85 | 0.020 | 346 | 2.84 / 2.82 / 2.78 |
| Average, step 0.1 | 2.84 | 0.020 | 151 | 2.84 / 2.81 / 2.78 |
| Average, step 0.2 | 2.83 | 0.020 | 88 | 2.82 / 2.80 / 2.77 |
| Average, step 0.5 | 2.76 | 0.020 | 39 | 2.75 / 2.73 / 2.70 |

- Averaging halved the traded volume and raised the gross Sharpe a little, because it combines several forecasts instead of following the latest.
- But averaging **raised the number of trades**: every bet that starts or ends moves the average a little. With per-trade (fixed) costs or minimum order sizes, that matters. Discretising fixes it: a 0.1–0.2 step cut the trades by 56–75% at almost no cost in Sharpe; a 0.5 step started to lose signal.
- The signal here is strong and costs are small relative to it, so all net Sharpes are close; with a weaker signal the same turnover costs more.

**C. Budget vs mixture sizing** (the book's exercises 10.2–10.4): 10,000 daily bets, random sides, holding 1–25 days. Maximum concurrency 14 long and 15 short; net count from −13 to 13. The two sizes moved together (correlation 0.98), but the mixture's were larger: mean absolute size 0.49 against 0.21, and 8% of the time at 0.9 or more, against never for the budget. The budget divides by the largest count ever seen, so it stays small most of the time; the mixture's size is the count's percentile, so it is near full size whenever the count is in its tails.

## 8. The book's code on current libraries

Checked on pandas 3.0.2, numpy 2.1.3 and scipy 1.17.1:
- **Snippet 10.4 gives wrong limit prices for every sell order.** Its loop runs `range(abs(pos+sgn), abs(tPos+1))` and divides by `tPos-pos`. For a new long it is right (97 units, 112.3657). For the mirror short (forecast 85, price 100, target −97) it returns −80.86 instead of 87.63; for cutting a long from 97 to 67 (price 112) it loops over nothing and returns −0.0 instead of 109.69. Loop over the units actually traded, `range(pos+sgn, tPos+sgn, sgn)`, with signed sizes, and divide by their number. The helper does; its limit prices match the book's on new longs (checked on 200 random cases).
- Snippet 10.4 is Python 2 (`xrange`), and the printed `m**-2−1` has a non-ASCII minus; fix both.
- **Snippets 10.1–10.3** run on pandas 3 once `mpPandasObj` (ch. 20) is replaced by a loop. `pd.Series()` without a dtype is now `object`; give `dtype=float`. The helper's averaging matches the book's `mpAvgActiveSignals` and `discreteSignal` exactly on random bets.
- The mixture in 10.2 cites EF3M (López de Prado & Foreman, 2014), which matches "exactly the first three moments" algebraically. The helper fits by maximum likelihood (EM, several deterministic starts, variances floored at 10⁻⁴ of the sample variance because the counts are integers); its log-likelihood matches or beats scikit-learn's `GaussianMixture` with 20 starts.

## 9. Workflow (copy this checklist)

```text
- [ ] What drives size: concurrency only, probabilities, or a price forecast?
- [ ] Probabilities: calibration checked out of sample (recalibrate if not)
- [ ] Rule: AFML 2Phi(z)-1, or (fractional) Kelly with the payoff ratio; multi-class K noted
- [ ] Concurrency sizes from past data only (no full-sample max or fit in a backtest)
- [ ] Average the active bets; choose a step; compare turnover and net PnL with costs
- [ ] Dynamic sizes: calibrate w; limit prices for buys and sells (not Snippet 10.4 as printed)
- [ ] Count every sizing rule and step tried as a trial (selection-bias-check)
- [ ] Report (section 10)
```

## 10. Report

- the sizing rule and its inputs (probabilities, concurrency, price forecast); for probabilities, the calibration check;
- the averaging and the step, with turnover and the number of trades before and after;
- gross and net results at realistic costs (`cost-and-turnover`);
- for dynamic sizing: w, the calibration pair, and the limit-price rule;
- the sizing rules tried.

## References

- M. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley, ch. 10 "Bet Sizing": 10.1 Motivation; 10.2 Strategy-Independent Bet Sizing Approaches; 10.3 Bet Sizing from Predicted Probabilities; 10.4 Averaging Active Bets; 10.5 Size Discretization; 10.6 Dynamic Bet Sizes and Limit Prices; Snippets 10.1–10.4; exercises 10.1–10.7. Also ch. 3 (meta-labelling, the triple barrier and t1).
- M. López de Prado, M. Foreman (2014), "A Mixture of Gaussians Approach to Mathematical Portfolio Oversight: The EF3M Algorithm", *Quantitative Finance* 14(5), 913–930.
- T.-F. Wu, C.-J. Lin, R. C. Weng (2004), "Probability Estimates for Multi-class Classification by Pairwise Coupling", *Journal of Machine Learning Research* 5, 975–1005 (cited in 10.2 for how classifiers' probabilities are made).
- J. L. Kelly (1956), "A New Interpretation of Information Rate", *Bell System Technical Journal* 35(4), 917–926.
- E. O. Thorp (2006), "The Kelly Criterion in Blackjack, Sports Betting, and the Stock Market", in S. A. Zenios, W. T. Ziemba (eds.), *Handbook of Asset and Liability Management*, vol. 1, Elsevier, ch. 9, 385–428.
- L. C. MacLean, E. O. Thorp, W. T. Ziemba (2010), "Long-Term Capital Growth: The Good and Bad Properties of the Kelly and Fractional Kelly Capital Growth Criteria", *Quantitative Finance* 10(7), 681–687.
- A. Niculescu-Mizil, R. Caruana (2005), "Predicting Good Probabilities with Supervised Learning", *Proceedings of the 22nd International Conference on Machine Learning*, 625–632.
- A. P. Dempster, N. M. Laird, D. B. Rubin (1977), "Maximum Likelihood from Incomplete Data via the EM Algorithm", *Journal of the Royal Statistical Society, Series B* 39(1), 1–22.
- scikit-learn: `CalibratedClassifierCV` (sigmoid, isotonic; the isotonic overfitting note); `SVC(probability=True)` (Platt scaling with internal 5-fold CV; deprecated in 1.9). numpy and pandas `round` (halves to even).

Further reading (background, not cited above):

- J. C. Platt (2000), "Probabilities for SV Machines", in A. J. Smola et al. (eds.), *Advances in Large Margin Classifiers*, MIT Press, 61–74.
- T. Hastie, R. Tibshirani (1998), "Classification by Pairwise Coupling", *Annals of Statistics* 26(2), 451–471; E. L. Allwein, R. E. Schapire, Y. Singer (2000), "Reducing Multiclass to Binary: A Unifying Approach for Margin Classifiers", *Journal of Machine Learning Research* 1, 113–141 (both in the chapter's bibliography).
