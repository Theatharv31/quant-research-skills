---
name: backtest-on-synthetic-data
description: Finds optimal profit-taking and stop-loss levels (an optimal trading rule) without backtesting them on history, following AFML ch. 13 - fit a discrete Ornstein-Uhlenbeck process to past opportunities (phi, sigma, half-life), simulate many synthetic paths from it, and score a mesh of profit-taking and stop-loss pairs by Sharpe ratio; the best pair, the best stop-loss for a given profit target, and the best profit target under a maximum stop-loss. Reports the near-optimal region and warns when the surface is flat (no optimal rule exists, as for a random walk). Covers the book's five-step algorithm, its experiments, the OTR conjecture and the closed-form follow-up, and errors in the book's estimator and code. Use whenever someone wants to set, tune or check take-profit, stop-loss or holding-period levels, triple-barrier widths, or exit rules for an existing position, especially before calibrating them on a historical backtest.
---

# Backtest on synthetic data

**Question this answers:** for a position that already exists, at what profit and at what loss should it be closed, without fitting those levels to the one historical path?

The book (13.2): exit thresholds "are usually calibrated via historical simulations. This practice leads to the problem of backtest overfitting, because these parameters target specific observations in-sample". Its alternative: characterise the process that generates the prices, then derive the best rule from that process, tested on many synthetic paths instead of one history.

**Where it sits:** after a strategy has a forecast for each opportunity (where the price should go, E₀[P_T]). It sets the horizontal barriers used in labelling (`labeling-methods`, AFML ch. 3) and in execution. It is about exits, not entries: the position already exists. For entry and exit thresholds of a mean-reversion strategy, the book points to Bertram (2010).

**Terms used here:**
- **Opportunity:** one position, from its entry price P₀ until it is closed.
- **Forecast E₀:** the level the strategy expects the price to reach, set at entry.
- **Profit-taking π̄ and stop-loss π̲:** close when the P&L per unit reaches π̄ > 0 or falls to π̲ < 0; a maximum holding period closes it anyway (the vertical barrier of ch. 3).
- **Trading rule R:** the pair (π̲, π̄). **OTR:** the optimal trading rule, the pair with the highest Sharpe ratio.
- **O-U process:** a price that reverts to a level; φ sets the speed, the half-life τ is the time to close half the gap.

## 1. What chapter 13 says

**The problem (13.3).** Calibrating (π̲, π̄) by brute force on a backtest, R* = argmax SR_R with SR_R = E[π_T | R] / σ[π_T | R] (13.1), is easy to overfit: two free parameters, and "a trivial overfit occurs when a pair targets a few outliers". A rule is overfit if its out-of-sample Sharpe ratio is expected to be below the median of the alternative rules (the PBO definition of ch. 11). Bailey et al. (2014) show that when performance has memory (serial dependence), in-sample optimisation can make out-of-sample performance negative.

**The framework (13.4).** Prices follow a discrete O-U process:

P_t = (1 − φ) E₀[P_T] + φ P_{t−1} + σ ε_t, ε_t ~ N(0, 1) (13.2)

- The P&L per unit is π_t = m(P_t − P₀). The book gives its Gaussian distribution (13.4), citing Bailey & López de Prado's stop-out paper. It is stationary if and only if φ ∈ (−1, 1).
- The mean as printed, m((1 − φ)E₀ Σφʲ − P₀), is exact only when P₀ = 0, as in all the book's simulations. In general it is m((1 − φ)E₀ Σ_{j<t} φʲ + φᵗP₀ − P₀). We checked this by simulation: with P₀ = 3, E₀ = 5, τ = 10, t = 10, the simulated mean was 1.00, the printed formula gives −0.50 and the corrected one 1.00. The variance as printed is right.
- Half-life: τ = −ln 2 / ln φ, for φ ∈ (0, 1); so φ = 2^(−1/τ). This follows from φ^τ = ½.

**The algorithm (13.5.1), five steps:**
1. **Fit φ and σ.** Write the model as P_t = E₀ + φ(P_{t−1} − E₀) + ξ_t (13.5). Stack all opportunities into X = P_{t−1} − E₀, Y = P_t and Z = E₀, and estimate by least squares.
2. **Build a mesh of (π̲, π̄) pairs.** The book uses π̲ ∈ {−σ/2, −σ, …, −10σ} and π̄ ∈ {σ/2, σ, …, 10σ}, a 20 × 20 mesh.
3. **Simulate many paths** (e.g. 100,000) from the fitted φ and σ. Use the observed P₀ and E₀ as seeds and a maximum holding period (e.g. 100).
4. **Apply every path to every node** and compute the Sharpe ratio of the exits (13.1).
5. **Use the results in one of three ways:**
   - **5a:** take the best node overall;
   - **5b:** if the strategy gives a profit target, find the best stop-loss for it;
   - **5c:** if management caps the stop-loss, find the best profit-taking within the cap.

**Results (13.6), on 25 combinations of E₀ ∈ {0, ±5, ±10} and τ ∈ {5, 10, 25, 50, 100}, with σ = 1 and a maximum holding period of 100:**
- **Zero equilibrium (market makers, 13.6.1).** With τ = 5, the best rule is a small profit target with a wide stop-loss: hold "until a small profit arises, even at the expense of experiencing some 5-fold or 7-fold unrealized losses". The worst is a tight stop with a wide profit target. As τ grows, the process nears a random walk and the surface flattens: "there is no optimal trading rule". Calibrating a rule on a random walk from history "would lead to backtest overfitting".
- **Positive equilibrium (position-takers, 13.6.2).** With E₀ = 5 and τ = 5, the Sharpe ratio is about 12, at a profit-taking near 6 and stop-losses from 4 to 10. It falls as τ rises: about 9, 2.7, 0.8 and 0.32.
- **Negative equilibrium (13.6.3).** This case is for a position already held that is expected to lose. It is the mirror image of the positive case, with Sharpe ratios around −12 and then −9.
- **The OTR conjecture (13.7):** "Given a financial instrument's price characterized by a discrete O-U process, there is a unique optimal trading rule in terms of a combination of profit-taking and stop-loss that maximizes the rule's Sharpe ratio." The book doesn't prove it, but argues that assuming it is safer than overfitting a rule to history.
- **The closed-form follow-up:** Lipton & López de Prado (2020) derive these optimal levels analytically for O-U processes "by using the method of heat potentials", answering what the book left as an open problem. They don't state that the optimum is unique.

**Exercises 13.1–13.6** (our answers; the book gives none):
- **13.1, a client's short entered at 100, with a profit target at 90 and a stop at 105.** For a short, a fall in price is a profit, so this is the book's positive case mirrored.
  - (a) The levels are reasonable if the expected level is about 10 below the entry, σ is about 1 price unit and the half-life is short. In our reproduction of {E₀, τ} = {10, 5} with the book's mesh, the best rule was a profit-taking of 10 and a stop-loss of 4 (Sharpe ratio 21). With a longer half-life the best stops were wide (7.5 to 10), so a stop at 5 would be too tight.
  - (b) A tight stop makes more sense under a process with momentum, where a move against the position tends to continue rather than revert.
- **13.2–13.4, fit futures dollar bars, find the OTR, compare products, compare before and after 15 March 2009.** Use `fit` on the opportunities of each product and period, then `rules`. Different OTRs across periods or products (outside their near-optimal regions) mean the rule must be refitted; that is exercise 13.4's point.
- **13.5, OTRs for 100 products.** With this helper, 100,000 paths on a 20 × 20 mesh take about 12 seconds per fit, so 100 products take about 20 minutes on one core; 10,000 paths take about a second each. Recalibrate when a refit moves the OTR outside the old near-optimal region, and keep the pre-computed surfaces.
- **13.6, parallelise.** Paths are independent, so split them across processes with different seeds and add up the sums.

## 2. When to use it

1. **Before tuning exit levels on a backtest.** If the price path between entry and exit looks mean-reverting (a spread, a basis, an inventory position, a mean-reversion signal), fit it and derive the rule here. This takes seconds and tries only one model, not 400 rules on one history.
2. **When the fit says the process is nearly a random walk** (a long half-life, or φ near 1). The surface will be flat, and the honest answer is that no rule is better than another. Choose exits for risk and capacity, not for Sharpe.
3. **When the strategy gives a profit target (5b) or the risk limit fixes a stop (5c):** use the constrained answers. Use case 25 shows how much a tight stop costs.
4. **Not for prices that don't mean-revert around the forecast** (trends, jumps, regime switches). The O-U model is then wrong, and so is the rule it gives. The method works with any process you can simulate, but this helper simulates O-U only.

**Examples:**
- A pairs-trading spread with a half-life of 8 bars, entered 5σ from its forecast: the rule is a profit target near 4σ with a wide stop (use case 25).
- A market maker's inventory with zero expected drift and a half-life of 5: take a small profit and keep a wide stop. A tight stop is the worst rule (13.6.1).
- Triple-barrier labels (ch. 3): use the OTR for the horizontal barriers instead of symmetric guesses. For the zero-equilibrium case the book notes that "performance is closest to neutral in the diagonal of the mesh, where profit-taking and stop-losses are symmetric", and asks you to keep this in mind when labelling.

## 3. The helper

Standard library only. Run it from this skill's directory; don't read the code (if you need the full schema, read only the docstring at the top of `scripts/otr.py`):

```bash
python3 -I scripts/otr.py < rule.json
```

On bad input it prints `{"error": "..."}` to stderr and exits 2; unknown keys are refused. Read the message, fix the input, rerun. 10,000 paths on a 20 × 20 mesh take about a second; 100,000 paths about 12 seconds.

**Input:**

```json
{"fit": {"opportunities": [{"prices": [98.1, 98.6, 99.4, 99.2], "forecast": 100.0},
                           {"prices": [103.0, 102.2, 101.9], "forecast": 101.0}]},
 "rules": {"half_life": 8, "sigma": 0.4, "forecast": 102.0, "entry": 100.0, "side": 1,
           "max_holding": 60, "n_paths": 20000, "seed": 7,
           "profit_target": 3.0, "max_stop_loss": 4.0}}
```

- **`fit`:** each opportunity is a price series from its entry, with the strategy's forecast for it. If the forecast is null, the helper estimates a level from that series alone; this isn't from the book, and it uses the same data twice.
- **`rules`:** give `phi` or `half_life`, plus `sigma`, `forecast` and `entry` in price units. The thresholds (`profit_taking`, `stop_loss`, `profit_target`, `max_stop_loss`) are in multiples of σ, with a default mesh of 0.5 to 10 in steps of 0.5. `side` is 1 for a long and −1 for a short.

**What to read in the output:**
- **`fit`:** `phi`, `sigma`, `half_life`, and `phi_book`, the book's printed estimator, reported for comparison only (section 6).
- **`rules.best`** (step 5a): its Sharpe ratio per trade with a standard error, the mean holding period, and the share of exits at each barrier. `best_in_price_units` gives the same levels in price units.
- **`rules.near_optimal`:** every node within two standard errors of the best. A large region means the exact choice doesn't matter; a region covering most of the mesh means there is no optimum.
- **`stop_loss_for_target`** (5b) and **`best_within_max_stop_loss`** (5c).
- **`nodes`:** the full surface, for a heat-map.
- **`warnings`:** act on every one.

## 4. Reading the surface

- **Sharpe ratios are per trade**, not annualised, and the book's are the same. A Sharpe ratio of 8 per trade is a statement about the model, not a promise: it assumes the forecast is right and the process is O-U with these parameters.
- **The best node on the edge of the mesh** means the optimum lies beyond it, so extend the mesh. In the book's positive cases the best stop-loss is often at the 10σ edge, meaning: hardly any stop.
- **A stop-out share near zero at the best node** means the stop-loss almost never triggers, so its level hardly matters to the Sharpe ratio. What matters is the risk it caps if the model is wrong.
- **The forecast drives everything.** The rule is optimal for the forecast E₀ you give it. If the real equilibrium is elsewhere, the rule can lose money (section 7, B).
- **Costs:** the book leaves them out "for educational purposes". Subtract a per-trade cost from each exit's P&L before comparing rules with very different holding periods.

## 5. Which process, which data

- **Fit on the opportunities the strategy actually trades**, each with its own entry and forecast, not on the whole price history. The model is the path from entry towards the forecast.
- **Check that φ is in (0, 1) and the half-life is shorter than the maximum holding period.** Otherwise most positions end at the time limit and the rule is about the clock, not the price.
- **Refit when the market changes** (exercise 13.4 compares before and after a break). Each refit and each mesh you try is a trial; record it (`backtest-pitfalls`).
- **If the residuals are not roughly Gaussian and independent** (fat tails, volatility clusters), the O-U simulation understates the tails. Simulate a process that matches them instead; the five steps stay the same.

## 6. The book's code and formulas on current libraries

Checked against the book's PDF, on numpy 2.1.3:
- **The estimator as printed (13.7), φ̂ = cov[Y, X] / cov[X, X] with Y = P_t, is wrong when forecasts differ across opportunities.** It regresses price levels on gaps and ignores Z. On this skill's example, 25 opportunities with forecasts from 95 to 105, it gives φ = 0.50, against 0.92 from least squares on (13.5); the true value is 0.917. Use Y − Z, as the model says. The helper fits (13.5) directly, with no intercept, and reports the printed version only for comparison.
- **The mesh in Snippet 13.1** is `np.linspace(0, 10, 21)`, a 21 × 21 mesh starting at 0, not the 20 × 20 mesh from σ/2 described in the text. A profit-taking of 0 closes at the first uptick.
- **Barriers in Snippet 13.2** are in price units, not multiples of σ. They match the text only because σ = 1 throughout.
- **The holding period:** Snippet 13.2 exits when `hp > maxHP`, so a position is held for 101 steps, not 100. The helper closes at exactly `max_holding`.
- **The rest of the snippets:** `main` returns only the last combination's output; `print` is Python 2; the Sharpe ratio uses `np.std` with n in the denominator; and pure-Python loops over 100,000 paths and 400 nodes are slow. The helper computes each path's first-passage times once for all levels.
- **Table 13.1** labels the figures 16.1 to 16.25; they are Figures 13.1 to 13.25.
- **Reproducing the book's results** (100,000 paths per case, the book's conventions): most match.

  | {E₀, τ} | Ours: Sharpe at (profit-taking, stop-loss) | Book |
  |---|---|---|
  | {5, 5} | 13.0 at (6, 6.5) | about 12, profit-taking near 6 |
  | {5, 10} | 9.8 at (5, 10) | about 9, around 5 and 7–10 |
  | {5, 25} | 2.6 at (3.5, 10) | 2.7, around 3 and 9–10 |
  | {5, 50} | 0.81 | 0.8 |
  | {5, 100} | 0.35 | 0.32 |
  | {−5, 5} | −12.9 at (6, 6) | around −12, stop-loss near 6 |
  | {0, 5} | **3.85 at (1.5, 10)**; this helper: 3.77 at (1.5, 9.5) | **"around 3.2"** |

  We could not reproduce the {0, 5} figure of about 3.2.
- **Use enough paths.** The literal Snippet 13.2 with 4,000 paths gave 8.2 at (5, 8) for {5, 10}. With 40,000 paths it gave 9.2 to 9.6, against 9.18 from 200,000. Rare stop-outs make the Sharpe ratio noisy, so use at least 10,000 paths, and check that the standard errors are small next to the differences that matter.

## 7. What the method does: our experiments

Not from the book.

**A. Exits chosen on history vs on synthetic data.** Three true O-U processes: E₀ = 0 with τ = 5; E₀ = 5 with τ = 10; and E₀ = 0 with τ = 100, nearly a random walk. Each uses σ = 1, a maximum holding period of 100 and the book's 20 × 20 mesh. The true Sharpe ratio of every node comes from 200,000 paths. In each run, a history of I past opportunities is drawn, and a rule is chosen in two ways:
- **History:** the best node on those I paths, by brute force (13.1);
- **Synthetic:** fit φ and σ on the same I paths, simulate 10,000 paths, and take the best node (steps 1–5a).

Each rule is scored by its true Sharpe ratio. There were 100 runs per cell; the values are means.

| Process | Past opportunities | History: in-sample Sharpe | History: true Sharpe | Synthetic: true Sharpe | Best possible |
|---|---:|---:|---:|---:|---:|
| E₀ = 0, τ = 5 | 20 | 5.80 | 1.53 (40%) | 3.72 (98%) | 3.78 |
| | 100 | 4.30 | 2.34 (62%) | 3.73 (99%) | |
| | 500 | 3.99 | 3.22 (85%) | 3.74 (99%) | |
| E₀ = 5, τ = 10 | 20 | 15.84 | 3.60 (37%) | 9.39 (97%) | 9.73 |
| | 100 | 11.55 | 5.63 (58%) | 9.53 (98%) | |
| | 500 | 10.17 | 7.90 (81%) | 9.50 (98%) | |
| E₀ = 0, τ = 100 | 20 | 0.91 | 0.03 (29%) | 0.10 (97%) | 0.10 |
| | 100 | 0.23 | 0.05 (49%) | 0.10 (97%) | |
| | 500 | 0.14 | 0.08 (81%) | 0.10 (98%) | |

- **The rule fitted to history overstated its Sharpe ratio** (15.8 in-sample against 3.6 true, with 20 opportunities) and chose worse rules. The synthetic rule was better in 84–100% of runs.
- **History catches up slowly:** even 500 past opportunities reached only 81–85% of the best.
- **The synthetic rule came within 1–4% of the best** from only 20 opportunities, because fitting two parameters takes far less data than choosing among 400 rules.
- **The limit of this test:** the data really was O-U, so the model was right. On real prices, model error is the cost of the synthetic approach, as B shows.

**B. When the model is wrong.** The rule that is optimal for E₀ = 5, τ = 10 (profit-taking 5, stop-loss 10; Sharpe ratio 9.75) was applied to other true processes, 200,000 paths each:

| True process | Sharpe of the old rule | Best rule for the true process |
|---|---:|---|
| E₀ = 5, τ = 25 (slower) | 2.32 | 2.58 at (3.5, 10) |
| E₀ = 2.5, τ = 10 (half the forecast) | 2.98 | 5.73 at (3, 10) |
| E₀ = 0, τ = 10 (no edge) | 0.62 | 2.04 at (1.5, 10) |
| E₀ = −2.5, τ = 10 (wrong sign) | **−0.53** | 0.29 at (0.5, 10) |

- A wrong half-life cost little, but a wrong forecast cost a lot. The rule's profit target is set by the forecast, so when the forecast is too optimistic, the rule waits for a profit that doesn't come.
- **Check the forecast's calibration before the rule's.**

## 8. Workflow (copy this checklist)

```text
- [ ] The position exists; the question is exits (entries: see Bertram, 2010)
- [ ] Opportunities: price path from each entry, with the forecast given at entry
- [ ] fit: phi in (0, 1), half-life shorter than the maximum holding period; residuals roughly Gaussian
- [ ] rules: the book's mesh (0.5 to 10 sigma) or wider if the best node is on the edge
- [ ] Enough paths: standard errors small next to the differences between nodes
- [ ] Read near_optimal: a flat surface means no optimal rule
- [ ] Profit target given -> stop_loss_for_target (5b); stop capped -> best_within_max_stop_loss (5c)
- [ ] Costs per trade subtracted if holding periods differ a lot
- [ ] Recheck the forecast; refit after breaks; record each fit and mesh as a trial
- [ ] Report (section 9)
```

## 9. Report

- the fitted φ, σ and half-life, from how many opportunities, and the forecast used;
- the mesh, the number of paths and the maximum holding period;
- the best rule in σ and in price units, its Sharpe ratio per trade with its standard error, and the near-optimal region;
- the constrained answers (5b and 5c) if used, and what the constraint costs;
- the share of exits at each barrier and the mean holding period;
- the caveats: an O-U model, a given forecast, no costs unless added.

## References

- M. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley, ch. 13 "Backtesting on Synthetic Data": 13.1 Motivation; 13.2 Trading Rules; 13.3 The Problem; 13.4 Our Framework; 13.5 Numerical Determination of Optimal Trading Rules (13.5.1 The Algorithm; 13.5.2 Implementation; Snippets 13.1–13.2); 13.6 Experimental Results; 13.7 Conclusion; exercises 13.1–13.6. Also ch. 3 (the triple barrier).
- P. Carr, M. López de Prado (2014), "Determining Optimal Trading Rules without Backtesting", arXiv:1408.1159; the working paper the chapter is based on.
- A. Lipton, M. López de Prado (2020), "A Closed-Form Solution for Optimal Ornstein–Uhlenbeck Driven Trading Strategies", *International Journal of Theoretical and Applied Finance* 23(8), 2050056.
- D. H. Bailey, M. López de Prado (2015), "Stop-Outs under Serial Correlation and 'The Triple Penance Rule'", *Journal of Risk* 18(2), 61–93 (cited in the book as a 2013 working paper, "Drawdown-based stop-outs and the triple penance rule"; Proposition 4 gives the Gaussian distribution of (13.4)).
- D. H. Bailey, J. M. Borwein, M. López de Prado, Q. J. Zhu (2014), "Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on Out-of-Sample Performance", *Notices of the American Mathematical Society* 61(5), 458–471: "the presence of memory in a strategy's performance series induces a compensation effect, which increases the chances for that strategy to be selected IS, only to underperform the rest OOS."
- D. H. Bailey, J. M. Borwein, M. López de Prado, Q. J. Zhu (2017), "The Probability of Backtest Overfitting", *Journal of Computational Finance* 20(4), 39–69.
- W. K. Bertram (2010), "Analytic Solutions for Optimal Statistical Arbitrage Trading", *Physica A* 389(11), 2234–2243 (cited in the book as a 2009 working paper): O-U trading with "the expected return, and the Sharpe ratio" as objectives.

Further reading (background, not cited above):

- D. H. Bailey, M. López de Prado (2012), "The Sharpe Ratio Efficient Frontier", *Journal of Risk* 15(2), 3–44 (cited in the chapter for the Sharpe ratio and its confidence interval).
- D. Easley, M. López de Prado, M. O'Hara (2011), "The Exchange of Flow Toxicity", *Journal of Trading* 6(2), 8–13 (cited in the chapter for market makers' "asymmetric payoff dilemma"; we could not check that phrase in the paper itself).
- T. Leung, X. Li (2015), "Optimal Mean Reversion Trading with Transaction Costs and Stop-Loss Exit", *International Journal of Theoretical and Applied Finance* 18(3), 1550020: "a higher stop-loss level always implies a lower optimal take-profit level."
