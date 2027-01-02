---
name: backtest-pitfalls
description: Reviews a backtest for the errors in AFML ch. 11 "The Dangers of Backtesting" - the seven sins (survivorship, look-ahead, storytelling, data snooping, transaction costs, outliers, shorting) and the other common errors (funding, margin and stop-outs, non-standard metrics, hidden risks, unrepresentative periods, correlation for causation), why a flawless backtest is still probably a false discovery, why a backtest is not a research tool, the book's six recommendations, and strategy selection by the probability of backtest overfitting instead of one walk-forward path. Routes each problem to the skill that tests it, audits the log of every backtest run (trial count, changes made after seeing results, the Sharpe ratio expected from the best of N with no skill, hand-off to the Deflated Sharpe Ratio), and checks whether the PnL rests on a few outlier periods or one instrument. Use before trusting or reporting any backtest, when a backtest looks too good, or when a strategy was tuned by rerunning backtests.
---

# Backtest pitfalls

**Question this answers:** before anyone trusts this backtest, what could make it wrong, and which of those have been checked?

The book's view (11.1): "Backtesting is one of the most essential, and yet least understood, techniques in the quant arsenal." A backtest is a historical simulation of how a strategy would have performed; it is not an experiment and proves nothing. Its use: "a sanity check on a number of variables, including bet sizing, turnover, resilience to costs, and behavior under a given scenario" (11.2).

**Where it sits:** last, after labels, weights, features, model, tuning and bet sizing (`labeling-methods` through `bet-sizing`, AFML ch. 2–10) are fixed. It does not replace the skills that test each pitfall; it finds which ones apply and sends you there.

**Terms used here:**
- **Backtest overfitting:** "selection bias on multiple backtests" (11.5); a strategy that fits random historical patterns, which won't repeat.
- **Trial:** one backtest run on the dataset, including the ones thrown away.
- **Walk-forward:** a backtest that trains on the past and tests on the next period, moving forward in time; one path.
- **PBO:** the probability of backtest overfitting, estimated by combinatorially symmetric cross-validation (CSCV; Bailey et al., 2017).

## 1. What chapter 11 says

**11.2 The flawless backtest is "mission impossible".** The book lists the seven sins of Luo et al. (2014), in its own words (we could not obtain the Deutsche Bank paper itself):

| Sin | What goes wrong | Test it with |
|---|---|---|
| 1. Survivorship bias | The universe is today's, so delisted and bankrupt names are missing | `universe-and-data-audit` |
| 2. Look-ahead bias | Information used before it was public: "Take into account release dates, distribution delays, and backfill corrections" | `point-in-time-audit` |
| 3. Storytelling | A story made up afterwards to justify a random pattern | `claim-to-test` |
| 4. Data mining and data snooping | "Training the model on the testing set" | `purged-cross-validation`, `selection-bias-check` |
| 5. Transaction costs | Costs are hard to simulate: the only way to be certain is to trade | `cost-and-turnover`, `live-vs-backtest` |
| 6. Outliers | A strategy built on a few extreme outcomes that may not recur | this helper (`pnl`) |
| 7. Shorting | Borrow cost and availability are generally unknown | `cost-and-turnover` (as a cost) |

Other common errors it lists (after Sarfati, 2015): a non-standard way of computing performance (ch. 14); hidden risks; returns without other metrics; correlation taken for causation; an unrepresentative period; not expecting the unexpected; ignoring stop-out limits or margin calls; ignoring funding costs; forgetting practical aspects.

**11.3 "Even if your backtest is flawless, it is probably wrong."** Only an expert can produce a flawless backtest, and an expert has run thousands of them: this one is probably a false discovery. "The better you become at it, the more likely false discoveries will pop up." Beginners fall for the seven sins; professionals fall for multiple testing, selection bias and backtest overfitting.

**11.4 Backtesting is not a research tool.** Feature importance (ch. 8) is a research tool: it explains what the model found, before any performance is simulated. A backtest says little about why a strategy made money; there is always an after-the-fact story. "The purpose of a backtest is to discard bad models, not to improve them." "Never backtest until your model has been fully specified. If the backtest fails, start all over."

**11.5 Recommendations.** Backtest overfitting is hard to assess because the probability of a false positive changes with every test on the same data, and that count is usually unknown or unshared. Six steps help:
1. Develop models for asset classes or universes, not single securities. "If you find mistake X only on security Y, no matter how apparently profitable, it is likely a false discovery."
2. Bag (ch. 6): "If bagging deteriorates the performance of a strategy, it was likely overfit to a small number of observations or outliers."
3. Don't backtest until all research (ch. 1–10) is complete.
4. Record every backtest on a dataset, so PBO can be estimated and the Sharpe ratio deflated by the number of trials (ch. 14; Bailey & López de Prado, 2014).
5. Simulate scenarios rather than history (ch. 12): "It is harder to overfit the outcome of thousands of 'what if' scenarios." For exit levels, `backtest-on-synthetic-data` (ch. 13) does this.
6. If the backtest fails, start from scratch; don't reuse the results.

Snippet 11.1, the book's "Second Law of Backtesting": "Backtesting while researching is like drinking and driving. Do not research under the influence of a backtest."

**11.6 Strategy selection.** Walk-forward avoids leakage in time, but "it can be easily overfit": there is one test path, which can be rerun until a false positive appears. The book selects strategies by PBO with CSCV: split the T × N matrix of the N trials' returns into S blocks; for every way to take half of them as in-sample, take the in-sample best, find its relative rank out of sample, and its logit λ; PBO is the share of splits with λ ≤ 0 (the in-sample winner at or below the out-of-sample median). This is implemented in `selection-bias-check` (`pbo` section).

**Exercises 11.1–11.5** ask which sin each case commits. Our answers (not the book's; it gives none):
- 11.1, seasonally adjusted data aligned with its own month: look-ahead. Seasonal adjustment programs such as the Census Bureau's X-13ARIMA-SEATS apply central (two-sided) filters away from the end of the series, with asymmetric weights at the end, and the adjusted values are revised as new data arrive (its manual reports "revisions between the initial estimate and the most recent estimate"). So the final adjusted January value uses data from after January. Use values as first published (section 6, C).
- 11.2, a signal from the close executed at that close: look-ahead; the price that made the signal cannot also be the fill (section 6, B).
- 11.3, the 98.51% correlation between arcade revenue and computer science doctorates: correlation taken for causation, with no mechanism.
- 11.4, "September is the only month with negative average returns over 20, 50 and 100 years": data mining (the best of 12 months) and storytelling; a calendar pattern needs a reason and an out-of-sample test.
- 11.5, P/E ratios downloaded today and used for every past month: look-ahead (restated and backfilled values, release lags) and survivorship (today's list of stocks).

## 2. Which check, when

1. **Before the first backtest:** run `review` with what you know. Every "no" or "not checked" names the skill to run. Fix data problems (sins 1, 2) first; they invalidate everything after.
2. **While running backtests:** log every run (`trials`), with whether it was made after seeing an earlier result. If many were, the backtest has been used as a research tool: the out-of-sample period is now in-sample.
3. **Before reporting:** the Sharpe ratio against the best of N with no skill, then the Deflated Sharpe Ratio (`selection-bias-check`, with the hand-off this helper writes). With the full returns of every trial, estimate PBO there as well. For the rest of the report (drawdowns, concentration, execution costs, standard metrics), use `backtest-statistics` (ch. 14).
4. **Before trusting the PnL:** `pnl`: how many of the best periods carry the total, and whether one instrument does.

**Examples:**
- A rule found on one future, among twenty tried: the single-instrument warning, and the trial count for the deflated Sharpe ratio.
- A strategy with 0.8 annualised Sharpe over 5 years whose total goes to zero without its 10 best days: report it as a bet on rare events, with the tail risk it implies, not as a steady edge.
- A walk-forward backtest that was rerun 40 times with different settings: 40 trials, not one; use PBO on all 40.

## 3. The helper

Standard library only. Run it from this skill's directory; don't read the code (if you need the full schema, read only the docstring at the top of `scripts/pitfalls.py`):

```bash
python3 -I scripts/pitfalls.py < backtest.json
```

On bad input it prints `{"error": "..."}` to stderr and exits 2; unknown keys are refused. Read the message, fix the input, rerun.

**Input:**

```json
{"review": {"answers": {"universe_point_in_time": true, "costs_modelled": true,
                        "hypothesis_before_backtest": false, "no_changes_after_backtest": null}},
 "trials": {"log": [{"id": "v01", "sharpe": 0.012, "n_obs": 1260, "after_result": false, "instrument": "A"},
                    {"id": "v02", "sharpe": 0.041, "n_obs": 1260, "after_result": true, "instrument": "B",
                     "skew": 0.6, "kurtosis": 6.2}],
            "selected": "v02"},
 "pnl": {"returns": [0.004, -0.011, 0.002],
         "by_instrument": {"A": [0.001, 0.003], "B": [-0.002, 0.004]}}}
```

- `review.answers`: one entry per check, true (passes), false (fails) or null (not checked; same as leaving it out). The 21 checks, with the book's source for each: universe_point_in_time, data_timestamped_when_public, executable_prices, hypothesis_before_backtest, mechanism_not_just_correlation, test_data_untouched, costs_modelled, pnl_not_from_few_outliers, shorting_costs_modelled, funding_costs_modelled, stop_outs_and_margin_modelled, standard_performance_metrics, risk_metrics_reported, period_representative, universe_wide_model, bagging_checked, research_done_before_backtest, all_trials_recorded, scenarios_tested, no_changes_after_backtest, selected_by_pbo_not_single_path.
- `trials.log`: every backtest, with its Sharpe ratio **per period** (not annualised), all at one frequency. `after_result`: made after looking at an earlier backtest.
- `pnl`: per-period returns of the selected strategy; `by_instrument`: the same rule's returns on each instrument.

**What to read in the output:**
- `review`: `problems`, `not_checked` (each with its source and skill) and `run_next`, the skills to run in order.
- `trials`: `n_trials`, `expected_max_sharpe_no_skill`, the selected trial's `rank` and `above_expected_max`, `n_after_result`, and `selection_bias_check_input`: pass it to `selection-bias-check`'s `selection.py` for the Deflated Sharpe Ratio.
- `pnl.returns`: `best_periods_to_zero` (the fewest best periods whose removal leaves no profit) and the total and Sharpe ratio without the best 1% and 5%; `pnl.by_instrument`: each instrument's share and the total without the best.
- `warnings`: act on every one.

## 4. Reading the trial count

The expected maximum Sharpe ratio of N trials with no skill, used in the Deflated Sharpe Ratio (Bailey & López de Prado, 2014):

E[max SR] = √V ((1 − γ) Φ⁻¹(1 − 1/N) + γ Φ⁻¹(1 − 1/(N e))), γ ≈ 0.5772,

with V the variance of the trials' Sharpe ratios. It grows with N: for 5 years of daily returns (V = 1/1,260), the best of 10, 100 and 1,000 useless strategies is expected to show an annualised Sharpe ratio of about 0.70, 1.13 and 1.46 (our simulation: 0.71, 1.10, 1.45).
- **Count every run:** parameter changes, universes, periods, costs, exits. Near-duplicates overstate the effective N somewhat; not logging them understates it far more.
- **A selected Sharpe ratio below E[max SR]** is what luck alone would give. Above it, still run the Deflated Sharpe Ratio: it also accounts for the track record's length, skew and kurtosis.

## 5. Outliers and single instruments

- `best_periods_to_zero` of 1% of periods or fewer: the strategy's result is a few days. It may still be a real edge (for example, a crisis hedge), but report it as such, with its tail risk, not as an average return. Bagging (recommendation 2) and the by-year and by-regime view (`return-robustness`) are the next checks.
- One instrument carrying the total: recommendation 1. It is not a significance test: with 12 instruments of pure noise, some are positive by chance. Use it to decide what to test, then test it with the trial count.

## 6. What the pitfalls do: our experiments

Not from the book.

**A. Research under the influence (Snippet 11.1).** A researcher tries one strategy after another, each pure noise (5 years of daily returns, 1% daily volatility), and stops at the first with an annualised Sharpe ratio above 1. 2,000 runs:

| | |
|---|---:|
| Tries needed, median (mean) | 56 (80) |
| Found within 10 tries / within 100 | 11% / 72% |
| In-sample Sharpe ratio of the one kept | 1.15 |
| Its Sharpe ratio over the next 5 years | −0.01 (positive in 49% of runs) |

A Sharpe ratio above 1 over 5 years takes, on average, about 80 useless tries to find. If the count of tries is lost, nothing in the final backtest shows it.

**One rule on many instruments (recommendation 1).** The same noise rule on 50 instruments, 5 years, 1,000 runs: the best instrument's annualised Sharpe ratio averaged 1.00 (above 1 in 47% of runs); the rule on the whole universe averaged 0.01.

**B. Signal and fill at the same close (exercise 11.2).** An efficient price with 10 bp volatility per bar; the recorded close adds independent noise (a bid-ask bounce or a noisy print). A reversal rule: sell after an up bar, buy after a down bar. 100,000 bars, 10 runs:

| Noise in the close | Filled at the same close | Filled at another print, same time | Filled at the next close |
|---|---|---|---|
| 0 bp | −0.01 bp per bar (t −0.3) | −0.01 (t −0.3) | 0.01 (t 0.3) |
| 2 bp | **0.32 (t 9.7)** | 0.01 (t 0.3) | −0.00 (t −0.1) |
| 5 bp | **1.64 (t 42.8)** | 0.01 (t 0.2) | −0.01 (t −0.1) |
| 10 bp | **4.60 (t 87.2)** | −0.02 (t −0.4) | 0.02 (t 0.4) |

The profit is the noise in the one price used for both the signal and the fill. Any fill that is not that same print removes it. Even 2 bp of noise gives a t-statistic near 10 on a random walk.

**C. A two-sided filter (exercise 11.1).** A random walk, 20 years of daily prices; position −sign(price − 21-day moving average). 50 runs:

| Moving average | Annualised Sharpe ratio, mean (range) |
|---|---|
| Centred (uses the 10 days after t) | **4.80** (4.42 to 5.23) |
| Trailing (past 21 days) | 0.04 (−0.60 to 0.61) |

Any smoothed, filtered, adjusted or revised series can carry future data this way. Use the values as they were first published, and trailing filters only.

## 7. The book's material on current libraries

- Chapter 11 has no code apart from Snippet 11.1. PBO with CSCV is in `selection-bias-check` (its `pbo` section follows Bailey et al., 2017); the Deflated Sharpe Ratio and Minimum Track Record Length are there too.
- The book notes that scikit-learn has a walk-forward time-folds method; in current scikit-learn that is `TimeSeriesSplit`. It has a `gap` parameter but no purge by label end times;  use `purged-cross-validation` for both, and CPCV for more than one backtest path (ch. 12).

## 8. Workflow (copy this checklist)

```text
- [ ] Research complete (labels, weights, features, model, sizing) before the first backtest
- [ ] review: answer all 21 checks; run every skill in run_next
- [ ] Data first: survivorship (universe-and-data-audit), point in time (point-in-time-audit)
- [ ] Costs, borrow and funding in the PnL (cost-and-turnover)
- [ ] Every backtest logged, with after_result; no changes after seeing a backtest
- [ ] trials: selected Sharpe vs the best of N with no skill; Deflated Sharpe Ratio (selection-bias-check)
- [ ] With all trials' returns: PBO by CSCV, not one walk-forward path
- [ ] pnl: best periods to zero; by instrument; bagging does not hurt
- [ ] By year and regime, drawdowns (return-robustness)
- [ ] Report (section 9)
```

## 9. Report

- the review: problems, checks not done, and the result of each skill run;
- the number of backtests on this dataset, how many were made after seeing a result, the selected Sharpe ratio against the best of N with no skill, and the Deflated Sharpe Ratio (and PBO if run);
- how many best periods carry the total, and the share of the best instrument;
- the costs, borrow and funding assumptions;
- what would make you drop the strategy (set before it trades).

## References

- M. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley, ch. 11 "The Dangers of Backtesting": 11.1 Motivation; 11.2 Mission Impossible: The Flawless Backtest; 11.3 Even If Your Backtest Is Flawless, It Is Probably Wrong; 11.4 Backtesting Is Not a Research Tool; 11.5 A Few General Recommendations; 11.6 Strategy Selection; Snippet 11.1; exercises 11.1–11.5. Also ch. 6 (bagging), 8 (feature importance), 12 (backtesting through cross-validation) and 14 (backtest statistics).
- Y. Luo, M. Alvarez, S. Wang, J. Jussa, A. Wang, G. Rohal (2014), "Seven Sins of Quantitative Investing", Deutsche Bank Markets Research white paper. Cited through AFML 11.2; not read.
- O. Sarfati (2015), "Backtesting: A Practitioner's Guide to Assessing Strategies and Avoiding Pitfalls", Citi, CBOE 2015 Risk Management Conference. Cited through AFML 11.2; not read.
- D. H. Bailey, J. M. Borwein, M. López de Prado, Q. J. Zhu (2014), "Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on Out-of-Sample Performance", *Notices of the American Mathematical Society* 61(5), 458–471. "It takes a relatively small number of trials to identify an investment strategy with a spuriously high backtested performance"; with five years of data, "no more than forty-five independent model configurations should be tried" before an in-sample Sharpe ratio of 1 is expected from strategies with none.
- D. H. Bailey, J. M. Borwein, M. López de Prado, Q. J. Zhu (2017), "The Probability of Backtest Overfitting", *Journal of Computational Finance* 20(4), 39–69 (the book gives 39–70).
- D. H. Bailey, M. López de Prado (2014), "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality", *Journal of Portfolio Management* 40(5), 94–107.
- C. R. Harvey, Y. Liu, H. Zhu (2016), "... and the Cross-Section of Expected Returns", *Review of Financial Studies* 29(1), 5–68: "A new factor needs to clear a much higher hurdle, with a t-statistic greater than 3.0."
- U.S. Census Bureau, *X-13ARIMA-SEATS Reference Manual* (central and asymmetric Henderson filters; revisions history diagnostics).

Further reading (background, not cited above):

- C. R. Harvey, Y. Liu (2015), "Backtesting", *Journal of Portfolio Management* 42(1), 13–28 (a haircut for the Sharpe ratio under multiple testing).
- S. Arlot, A. Celisse (2010), "A Survey of Cross-Validation Procedures for Model Selection", *Statistics Surveys* 4, 40–79 (cited in 11.6).
- M. López de Prado (2017), "Finance as an Industrial Science", *Journal of Portfolio Management* 43(4), 5–9 (cited in 11.5).
