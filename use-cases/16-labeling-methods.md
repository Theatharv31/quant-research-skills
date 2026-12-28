# Use case 16: What should the model learn at each call?

**Skill:** [`labeling-methods`](../skills/labeling-methods/SKILL.md)
**Input:** [`examples/labeling-methods.json`](../examples/labeling-methods.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A desk has **2,400 hourly closes** and **109 calls** from two analysts, one every 20 bars from bar 200. Each call picks a side, long or short. The desk wants to know two things:
- **How to label the calls,** to train a model of the direction.
- **Whether a model should filter and size the analysts' calls.**

The data is synthetic, so the truth is known:
- **Volatility:** 0.25% per bar for the first 1,200 bars (calm), then 1% per bar (volatile).
- **Planted moves:** after each call, the price drifts for 10 bars in a planted direction, 0.5 sd per bar. The drift follows the analyst's side when the call is right.
- **Analyst skill:** analyst A is right with probability about 0.65 and analyst B about 0.45. The probability rises with a "conviction" score.
- **Meta-model probabilities:** a stand-in for a model trained elsewhere. They are the true probability plus noise (sd 0.05).

## Ask Claude

> Use labeling-methods on these calls. Compare fixed-horizon labels with a 2% threshold and with a volatility-scaled one, the triple barrier and trend scanning. Then meta-label the analysts' calls and check the meta-model.

```text
python3 -I skills/labeling-methods/scripts/labels.py < examples/labeling-methods.json
```

The setup:
- **Entry:** at the call bar's close (`entry: event_bar`).
- **Targets:** the EWMA sd of 10-bar returns (span 100, at least 100 returns). The median target is 2.9%; the range is 0.7% to 6.1%.
- **Fixed horizon:** 10 bars.
- **Triple barrier:** profit-taking and stop-loss at 1× target, with a 10-bar vertical barrier. The book rates this configuration, [1,1,1], as its standard setup.
- **Trend scanning:** windows of 5 to 20 bars, on log prices.

## What the helper reports

**Part 1: labels for learning the side** (compared with the planted direction separately, using the generator's `planted_direction`)

| Method | Labels that are 0 (calm / volatile) | Labels that match the planted direction (calm / volatile) | Labels with the wrong sign |
|---|---:|---:|---:|
| Fixed horizon, τ = 2% | **90%** / 17% | 10% / 83% | 0 |
| Fixed horizon, τ = 1 × target | 18% / 39% | 82% / 61% | 0 |
| Triple barrier (`learn_side`) | 0% / 0% | **98% / 93%** | 5 |
| Trend scanning, 5–20 bars | 0% / 0% | 94% / 92% | 8 |

- There are 50 calm calls and 59 volatile ones.
- Triple-barrier labels end at profit-taking 43 times, at the stop-loss 43 times and at the vertical barrier 23 times. They are held 7.1 bars on average.
- No labels overlap: the calls are 20 bars apart, so mean uniqueness is 1.0.

**Part 2: meta-labels on the analysts' calls** (`mode: meta`)

| | Bets | Hit rate (95% interval) | Mean return per bet |
|---|---:|---|---:|
| All calls | 109 | 0.46 (0.37–0.55) | −0.48% |
| Analyst A | 50 | **0.62 (0.48–0.74)** | +0.49% |
| Analyst B | 59 | **0.32 (0.22–0.45)** | −1.31% |

| Meta-model threshold | Every call | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 |
|---|---:|---:|---:|---:|---:|---:|
| Bets kept | 109 | 69 | 56 | 40 | 27 | 16 |
| Precision | 0.46 | 0.54 | 0.59 | 0.58 | 0.67 | 0.63 |
| Recall | 1.00 | 0.74 | 0.66 | 0.46 | 0.36 | 0.20 |
| F1 | **0.63** | 0.62 | 0.62 | 0.51 | 0.47 | 0.30 |
| Mean return of kept bets | −0.48% | +0.02% | +0.32% | +0.09% | +0.50% | +0.46% |

The meta-model's probabilities, checked against outcomes:
- **Brier score:** 0.243, against 0.248 for always forecasting the base rate.
- **Calibration:** in the 0.6–0.8 bin, the mean probability is 0.68 and the hit rate is 0.58.
- **Sizing:** bet sizes from the probabilities (book 10.3) set 40 bets to zero. The mean return per call goes from −0.48% unsized to +0.035% sized, or +0.24% per unit of size.

## How to read it

- **A constant threshold labels the calm half as "nothing happened".** With τ = 2%, 90% of calm calls are labelled 0, though every one was followed by a planted move. A model trained on these labels would learn that calm markets don't move, not where they move. Scaling τ by volatility brings the share of 0 labels to 18% calm and 39% volatile. That is far closer than 90% and 17%, but not equal in this sample of 50 and 59 calls.
- **Path labels recover the truth best.** The triple barrier matches the planted direction 98% and 93% of the time, because it ends the label when the move reaches one target. That is how a strategy with a take-profit and a stop would trade. Trend scanning comes close without any barrier width, at the cost of labels that span 19 bars.
- **Fixed-horizon labels are never wrong in sign here, but they often say 0.** That is abstention, not accuracy. Count the 0 labels as lost information.
- **The quantamental question has a partial answer.** With symmetric 1× barriers, break-even is a hit rate of about 0.5.
  - **Analyst B:** the interval (0.22–0.45) lies below break-even, and the calls lose 1.31% on average. That is evidence to dismiss B's calls, or bet smaller on them.
  - **Analyst A:** the interval (0.48–0.74) includes break-even, so 50 calls don't yet show skill. A would also be chosen *because* A did best on this data. Confirm on later calls before following A alone.
  - This is the case for meta-labeling human calls (book 3.8), with a `group` per person.
- **The meta-model improves precision and returns, but not F1.** Taking every call has F1 0.63, and no threshold beats it, because the probabilities are only slightly better than the base rate (Brier 0.243 against 0.248). The book recommends meta-labeling to raise F1 over a high-recall primary model. Here it raises precision and the return per bet, but not F1, so report both.
- **The probabilities are overconfident at the top.** In the 0.6–0.8 bin, the mean probability is 0.68 against a hit rate of 0.58. Bets chosen for a high, noisy probability are partly chosen for their noise. Calibrate on held-out data before sizing.

**Conclusion to report:** "On 109 analyst calls, constant-threshold fixed-horizon labels put 90% of calm-regime calls in class 0. Triple-barrier labels (1× EWMA target, 10-bar limit) match the planted direction for 98% of calm and 93% of volatile calls, so we label with the triple barrier. Meta-labels show analyst B right only 32% of the time (95% interval 22–45%, below break-even), so B's calls should be dismissed. Analyst A is right 62% of the time (48–74%), which is not yet distinguishable from break-even. Sizing by the meta-model's out-of-sample probabilities turns the mean return per call from −0.48% to +0.035%. It does not improve F1 over taking every call (0.62 against 0.63), and its probabilities are overconfident above 0.6, so they need calibrating before use."
