# Methodology

This note explains why each check exists, the exact formulas the helpers implement, and the conventions they enforce. It is meant for reviewers who want to verify the numbers rather than trust them.

## Why procedures, not more knowledge

An assistant working on a backtest rarely gets the arithmetic wrong. The errors that survive review are framing errors:

| Framing error | Typical symptom | Skill |
|---|---|---|
| Wrong sampling clock | Returns from time bars mix quiet and busy periods; fat tails and unstable variance are blamed on the market | `single-product-bars` |
| Wrong series | A basket ignores rebalancing, currency or costs; a futures series keeps the jumps at every roll | `multi-product-series` |
| Wrong sample | Every bar is treated as an observation, though most carry no event a strategy would act on | `bar-sampling-methods` |
| Wrong target | Labels use a fixed horizon and a constant threshold, so calm periods are all 0 and stops the strategy would hit are ignored; a model is asked to pick the side when a rule or analyst already does | `labeling-methods` |
| Wrong feature scale | A level feature drifts out of the range the model was trained on, or is replaced by returns that discard its memory; d is chosen on the whole sample, or read off one test as if it proved stationarity | `stationary-features` |
| Wrong model error | Bagging or boosting chosen without knowing whether the error is bias, variance or noise; an out-of-bag score inflated by overlapping labels is read as skill | `ensemble-methods` |
| Wrong validation | Shuffled or plain k-fold on labels that overlap in time, so training rows share information with the test rows and the score rises with the number of folds | `purged-cross-validation` |
| Wrong features | A feature is kept because its in-sample MDI is high, or dropped because it is useless alone or shares its information with a correlated feature | `feature-importance` |
| Wrong tuning | Hyper-parameters chosen by accuracy when positions are sized by probability, on leaky folds, or reported at the search's best CV score | `hyperparameter-tuning` |
| Wrong sizing | Full-size bets from uncalibrated probabilities, positions that churn with every new forecast, or limit prices from code that is wrong for sells | `bet-sizing` |
| Backtest used as a research tool | A backtest rerun and changed until it looks good, with the count of tries lost; a profit carried by a few days or one instrument | `backtest-pitfalls` |
| Exit levels fitted to history | Profit-taking and stop-loss chosen as the best of a grid on the one historical path | `backtest-on-synthetic-data` |
| Statistics that hide the risk | A Sharpe ratio reported without its trials, drawdown duration, loss concentration or execution costs; bets counted from trades | `backtest-statistics` |
| Wrong clock | A feature uses a bar, print or revision that wasn't published yet | `point-in-time-audit` |
| Wrong denominator | The best of many variants is reported as if it were the only one | `selection-bias-check` |
| Wrong benchmark | Market direction is read as skill; long vs short conclusions reflect the regime | `edge-attribution` |
| Wrong cash flows | Funding ignored, mis-signed, set to zero when missing, or charged on the wrong interval | `perp-pnl-ledger` |
| Wrong cost base | A before-cost Sharpe ratio is reported for a book whose turnover makes it unviable | `cost-and-turnover` |
| Wrong error model | Autocorrelated returns annualised with √T; one year or one rebalance clock carries the result | `return-robustness` |
| Wrong universe or data | Today's listings used for the past; gaps, frozen feeds and bad prints treated as prices | `universe-and-data-audit` |
| Wrong execution assumption | The backtest trades at the signal bar, while the live signal has decayed by the time orders go out | `signal-decay` |
| Wrong fills | Live slippage, delays and misses differ from the backtest, and concentrate on the strongest signals | `live-vs-backtest` |
| Wrong population | The ledger trades a different horizon, or the P&L is one outlier | `trade-ledger-profile` |
| Untestable source | An idea is adopted without a falsifiable statement or a kill rule | `claim-to-test` |
| Wrong attribution in a search | A side or horizon "doesn't work" because one gate removes it; an added condition is credited with an edge it doesn't add | `discovery-funnel` |

Each of these produces a result that re-computes perfectly, so re-running the calculation doesn't catch it. A written procedure applied *before* the number is interpreted does.

## Conventions shared by all helpers

- **Input and output.** JSON on stdin, JSON on stdout, exit code 2 with `{"error": ...}` on stderr for invalid input. The one exception is `bars.py`, which can also read trades from a CSV file line by line (`trades_csv`), so large tick files never have to fit in memory as JSON.
- **Time.**
  - Accepted formats: ISO 8601 with an explicit offset (`Z` or `±HH:MM`), or `{"epoch": <int>, "unit": "s|ms|us|ns"}`.
  - Naive timestamps and non-integer epochs are rejected.
  - Internally, all times are integer nanoseconds, so grid arithmetic is exact.
- **Unknown stays unknown.** Missing clocks, missing funding prints and unstated conventions produce an error or `null`/`unknown`, never a silent default.
- **Standard library only.** The helpers can run in locked-down environments and be audited line by line.

## Formulas

### Bars (`bars.py`)

Formulas follow López de Prado (2018), section 2.3.

- **Trade sign.** b_t is the given aggressor side, or by the tick rule b_t = sign(Δp_t) when Δp_t ≠ 0 and b_t = b_{t−1} otherwise. It carries across bar boundaries, and trades before the first price change have b = 0.
- **Standard bars** close when elapsed time, Σ1, Σv or Σ p·v·multiplier reaches the threshold. Trades are not split.
- **Imbalance bars**, with x = 1, v or p·v·multiplier: θ_T = Σ b_t x_t, closing at the first T with |θ_T| ≥ E₀[T]·|E₀[b x]|. For volume and dollar bars E₀[b x] = 2v⁺ − E₀[v], as in the book.
- **Runs bars:** θ_T = max(Σ_{b=1} x_t, Σ_{b=−1} x_t), closing at θ_T ≥ E₀[T]·max(P[b=1]·E₀[x|b=1], (1 − P[b=1])·E₀[x|b=−1]). Buys and sells are totals over the bar, not consecutive runs.
- **Expectations.** E₀[T] starts at `initial_expected_ticks`. The others start from the warm-up trades. After each bar that met its rule, each is updated as E ← (1 − α)E + α·(bar value), with α = 2/(span + 1). The bar value is the tick count, the mean b·x, the buy share, or the mean x per buy and per sell trade. Bars cut by a session break do not update them. With `expected_ticks: fixed`, E₀[T] is not updated.
- **Diagnostics** on close-to-close log returns r:
  - lag-1 autocorrelation Σ(r_t − r̄)(r_{t−1} − r̄) / Σ(r_t − r̄)²;
  - skewness S and excess kurtosis K from population moments;
  - Jarque-Bera JB = n/6·(S² + K²/4), with p = exp(−JB/2) (χ² with 2 degrees of freedom);
  - bars per ISO week over full weeks only;
  - coefficient of variation of the sample variances across calendar months or ISO weeks.

### Multi-product series (`series.py`)

Formulas follow López de Prado (2018), section 2.4, in the notation of the book.

- **ETF trick:**
  - K_t = K_{t−1} + Σ_i h_{i,t−1} φ_{i,t} (δ_{i,t} + d_{i,t}), with δ_{i,t} = p_{i,t} − o_{i,t} after a rebalance bar and p_{i,t} − p_{i,t−1} otherwise.
  - On rebalance bars h_{i,t} = ω_{i,t} K_t / (o_{i,t+1} φ_{i,t} Σ_j|ω_{j,t}|).
  - Rebalance cost: Σ_i (|h_{i,t−1}| p_{i,t} + |h_{i,t}| o_{i,t+1}) φ_{i,t} τ_i. The turnover-only variant is Σ_i |h_{i,t} − h_{i,t−1}| o_{i,t+1} φ_{i,t} τ_i.
  - Unit trade cost: Σ_i |h_{i,t−1}| p_{i,t} φ_{i,t} τ_i.
  - Volume: min_i v_{i,t}/|h_{i,t−1}|.
- **PCA weights:**
  - Eigen-decompose V = WΛW′ by cyclic Jacobi rotations, sorted with λ descending.
  - β_n = σ·√(R_n/λ_n) and ω = Wβ, so ω′Vω = σ² and component n carries R_n of it.
  - The default R puts everything on the smallest component.
- **Futures roll:**
  - At each contract change, gap = open(new) − close(previous bar). G_t = Σ gaps up to t; with `match_end`, G_t − G_T.
  - Rolled prices are raw − G.
  - Return_t = (rolled close_t − rolled close_{t−1}) / raw close_{t−1}, and the price index is Π(1 + return).

### Bar sampling (`sampling.py`)

- **Downsampling** (López de Prado, 2018, section 2.5.1): indices 0, s, 2s, …, or n indices drawn without replacement by `random.Random(seed)` and sorted.
- **Symmetric CUSUM filter** (section 2.5.2, the book's Snippet 2.4):
  - With Δx_t = x_t − x_{t−1}: S⁺_t = max(0, S⁺_{t−1} + Δx_t) and S⁻_t = min(0, S⁻_{t−1} + Δx_t).
  - An event fires if S⁻_t < −h (then S⁻ is reset), else if S⁺_t > h (then S⁺ is reset).
- **Volatility-scaled threshold** (our extension): h_t = k·√m_{t−1}. Here m starts as the mean of Δx² over the first `vol_span` changes and then follows m_t = (1 − α)m_{t−1} + αΔx_t².

### Labels (`labels.py`)

Formulas follow López de Prado (2018), ch. 3, and were checked against pandas replicas of the book's snippets on random data (0 mismatches).

- **Volatility target** (section 3.3, Snippet 3.1, generalised): r_i = p_i / p_ref − 1, with ref = i − k bars, or the last bar strictly before time_i − s. σ_i = the EWMA standard deviation of r up to i, α = 2/(span + 1), with pandas' adjust=True weights and bias correction, i.e. `ewm(span).std()`. Events get a target after `min_returns` returns (default `span`; `min_returns` = 2 with s = 1 day reproduces `getDailyVol`).
- **Fixed horizon** (section 3.2): r = p_{t0+h} / p_{t0} − 1; label 1 if r > τ, −1 if r < −τ, else 0; τ constant or k·σ_{t0}.
- **Triple barrier** (section 3.4, Snippets 3.2–3.7):
  - Path return (p_t / p_{t0} − 1)·side for t0 < t ≤ vertical.
  - Stop-loss if it is < −sl·σ, profit-taking if it is > pt·σ (strict); the first touch ends the label.
  - Vertical: t0 + h bars, or the first bar at or after time_{t0} + s.
  - `learn_side`: side = 1, pt = sl, label = sign of the return at the touch (or 0 at the vertical barrier, optionally). `meta`: label = 1 if the side-adjusted return > `meta_min_return` (0 in the book; a cost threshold is our extension), else 0.
  - Events with σ ≤ `min_target` are dropped. Events whose vertical barrier lies after the data are dropped (a deviation: the book keeps those that touched a horizontal barrier).
- **Trend scanning** (López de Prado, 2020, ch. 5, as reproduced in public code): for L in [L_min, L_max], t_L = b̂/se(b̂) of the OLS slope of y on 0..L−1 over the L bars from t0; label = sign(t_{L*}) with L* = argmax |t_L| (first on ties). Non-finite t is set to 0. The label ends at t0 + L_max − 1.
- **Concurrency and uniqueness** (sections 4.3–4.4): c_t = the number of labels with t0 ≤ t ≤ t1; ū_i = the mean of 1/c_t over the label's bars.
- **Meta-model** (sections 3.6–3.7): precision = TP/(TP + FP), recall = TP/(TP + FN), F1 = 2PR/(P + R) (van Rijsbergen, 1979) for "bet if p ≥ threshold"; taking every bet gives F1 = 2π/(1 + π) for base rate π. Brier score = mean (p − y)² (Brier, 1950), against π(1 − π) for a constant forecast.
- **Bet size** (section 10.3, Snippet 10.1 with two classes): z = (p − ½)/√(p(1 − p)) and m = 2Φ(z) − 1 for p > ½, else 0.
- **Hit-rate interval** (Wilson, 1927): with z = 1.96, centre (p̂ + z²/(2n))/(1 + z²/n) and half-width z/(1 + z²/n)·√(p̂(1 − p̂)/n + z²/(4n²)).
- **Dropping rare labels** (section 3.9, Snippet 3.8): while at least three classes remain and the smallest share is ≤ the minimum, drop that class.

### Fractional differentiation (`fracdiff.py`)

Formulas follow López de Prado (2018), ch. 5. The series match pandas replicas of Snippets 5.1–5.4, and the tests match statsmodels 0.15 `adfuller` and `kpss`, on random data (279 comparisons, 0 mismatches).

- **Weights** (section 5.4.2, Snippet 5.1): w₀ = 1, w_k = −w_{k−1}(d − k + 1)/k.
- **FFD** (section 5.5.2, Snippet 5.3): keep w₀…w_l with |w_k| ≥ τ; x̃_t = Σ_{k≤l} w_k x_{t−k} for t ≥ l. The book does not print `getWeights_FFD`; the text of 5.5.2 defines l.
- **Expanding window** (section 5.5.1, Snippet 5.2): x̃_t = Σ_{k≤t} w_k x_{t−k}; the first `skip` values are dropped, where skip counts the positions at which the cumulative |w| (from the longest lag, normalised by the total over the series) exceeds τ, as the snippet computes it.
- **Minimum d** (sections 5.6–5.7, Snippet 5.4): the smallest d on the grid with an ADF p-value below α on the values up to `until`; optionally also a KPSS p-value of at least α (our addition). corr = Pearson correlation of x̃ with x on the tested timestamps. `until` is inclusive. ADF results need not be monotone in d, so `d_star_stable` (the smallest grid d from which every larger grid d passes) is also reported. Indices are 0-based, so x̃_t exists for t ≥ l.
- **Weight sum:** for 0 < d < 1 and a finite window, Σw ≠ 0 and x̃_t = (Σw)·x_{t−l} + Σ_k w_k (x_{t−k} − x_{t−l}), so a unit root in x survives in x̃, scaled by Σw (arithmetic; not from the book).
- **ADF** (Dickey & Fuller, 1979; Said & Dickey, 1984): OLS of Δx_t on x_{t−1}, p lagged differences and the deterministic terms ("c", "ct" or "n"); statistic = t-value of x_{t−1}. Fixed p, or p chosen by AIC/BIC on a common sample up to ⌈12(n/100)^¼⌉ (statsmodels' default, attributed to Schwert, 1989), then refitted. p-value: MacKinnon (1994) response surface; critical values: MacKinnon (2010).
- **KPSS** (Kwiatkowski, Phillips, Schmidt & Shin, 1992): residuals e from the mean (or a linear trend); η = Σ S_t² / n² with S_t = Σ_{s≤t} e_s; long-run variance with Bartlett weights 1 − i/(L + 1); statistic η/σ̂². Lags L: statsmodels' "auto" rule (Hobijn, Franses & Ooms, 2004) or ⌈12(n/100)^¼⌉; p-value interpolated in the KPSS table, so bounded to [0.01, 0.10].

### Ensembles (`ensemble.py`)

Formulas follow López de Prado (2018), ch. 6, unless marked. Checked against numpy, scipy, exact enumeration, Monte Carlo and scikit-learn 1.6.1 forests (67 comparisons, 0 mismatches).

- **Bagged variance** (section 6.3.1): for N members with mean variance σ̄² and mean pairwise correlation ρ̄, V[mean] = σ̄²(ρ̄ + (1 − ρ̄)/N).
- **Snippet 6.1** (section 6.3.2): P[X > N/k] = 1 − Σ_{i=0}^{⌊N/k⌋} C(N, i) pⁱ(1 − p)^{N−i}, X ~ Binomial(N, p). The book's "sufficiently large N": p/(p − 1/k)², for p > 1/k. Ties at X = N/k count as losses, so for small N divisible by k it can fall below the plurality accuracy.
- **Plurality vote** (ours): Σ_c C(N, c) p^c (1 − p)^{N−c} · E[1{every wrong class has ≤ c votes} / (1 + number of wrong classes with exactly c)], the N − c wrong votes spread uniformly over k − 1 classes; for k ≥ 3 the expectation is computed by a recursion over the wrong classes (each gets Binomial(remaining, 1/classes left)). Agrees with enumeration of all vote counts to 1e-10. Assumes every member has the same p on every observation.
- **max_samples** (sections 4.5, 6.3.3): the mean label uniqueness.
- **Within-observation spread:** s̄² = mean over observations of the variance across members (N − 1 denominator). For members fitted on resamples of one training set D, which are independent given D, s̄² estimates E[V(f | D)] = σ²(1 − ρ) in the notation of 6.3.1 (σ², ρ over the randomness of training at fixed x); σ²ρ = V(E[f | D]) needs refits on other training sets.
- **Across observations** (not the book's σ², ρ): cross_obs_var = mean over members of the variance of its predictions; cross_obs_corr = mean covariance over distinct pairs / cross_obs_var, from Var(Σ f_i) = Σ V(f_i) + Σ_{i≠j} Cov(f_i, f_j).
- **Ambiguity decomposition** (Krogh & Vedelsby, 1995, eq. 10, equal weights): MSE(ensemble) = mean member MSE − mean over observations of (1/N) Σ_i (f_i − f̄)².
- **Fewer members** (algebra): for n members drawn without replacement from the N, E[MSE_n] = MSE_N + s̄²(1/n − 1/N); limit_gain = s̄²/N, the expected further gain from unlimited exchangeable members.
- **Class vote:** a tie scores 1/(number tied) when the true label is among them.
- **Breiman (2001), section 2.2:** raw margin rmg_i = 1{h_i = y} − 1{h_i = ĵ}, ĵ the wrong class with most votes for that observation; mr = mean of rmg over members; strength s = mean of mr; ρ̄ = mean over distinct member pairs of Cov(rmg_i, rmg_j) / mean over distinct pairs of sd_i·sd_j (the paper's E[ρ sd sd′]/E[sd sd′]); bound ρ̄(1 − s²)/s² (Theorem 2.3) for s > 0. For two classes ρ̄ is the sd-weighted mean pairwise correlation of the members' correctness.
- **Out-of-bag vs CV:** gap = oob − mean(cv), also in units of the naive sd(cv)/√k; fold scores are dependent and no unbiased estimator of k-fold CV variance exists (Bengio & Grandvalet, 2004), so this is a rough guide.

### Cross-validation (`purged_cv.py`)

Follows López de Prado (2018), ch. 7 and 12. Checked against the book's `PurgedKFold` (Snippet 7.3, with `.iloc` for positions), a brute-force implementation of the overlap and embargo definitions, the book's Figure 12.2, and scikit-learn splitters (1,141 comparisons, 0 mismatches).

- **Overlap** (7.4.1): labels [s_i, e_i] and [s_j, e_j] overlap if s_i ≤ e_j and e_i ≥ s_j (`endpoint_overlap: true`, as Snippet 7.1), or with strict inequalities (`false`, as Snippet 7.3).
- **Purge:** each contiguous test block [lo, hi] is one window [s_lo, max e over the block]; every training label overlapping a window is dropped.
- **Embargo** (7.4.2): after each window, the next n observations starting at or after its end (Snippet 7.3 counts from the first start ≥ the window end; with `endpoint_overlap: true`, from the first start > it), or those starting within a duration d of it. `fraction` f gives n = int(T·f).
- **k-fold folds:** numpy `array_split` sizes, the first T mod k folds one larger (as Snippet 7.3).
- **Walk-forward** (12.2): train = labels ending before the test fold starts (at or before, with `endpoint_overlap: false`); the first fold is not tested; `max_train` keeps the latest n.
- **CPCV** (12.4.1): N groups, the first N − 1 of ⌊T/N⌋ observations; C(N, k) splits in lexicographic order; φ = C(N − 1, k − 1) paths; path p takes, for each group, the p-th split (in order) that tests it (Figure 12.2).
- **Label span in observations:** for each i, the number of j > i with s_j ≤ e_i.
- **Audit:** the same purge and embargo applied to a given split's test blocks; also counts positions in both sets, and flags test sets made mostly of single-observation blocks.

### Feature importance (`importance.py`)

Follows López de Prado (2018), ch. 8. Checked against the book's Snippets 8.2, 8.3 and 8.5 (in pandas/numpy), scipy (`weightedtau`, `spearmanr`, average-linkage clustering) and scikit-learn forests (954 comparisons, 0 mismatches).

- **MDI** (Snippet 8.2): per feature, the mean over trees of its impurity share, leaving out zeros (the feature was never drawn with `max_features=1`) unless `zeros: "zero"`; means rescaled to sum to 1. Standard error: sd / √(trees that used the feature), rescaled the same way (the book divides by all trees).
- **MDA** (Snippet 8.3): per fold, (base − permuted) / −permuted for negative log loss, (base − permuted) / (1 − permuted) for accuracy, base − permuted otherwise; mean and sd/√folds. Verdict: "helps" if mean > 2 s.e., "hurts" if mean < −2 s.e.
- **SFI** (Snippet 8.4): mean and sd/√folds of each single-feature score; against `baseline` with the same 2 s.e. rule.
- **Probes** (ours): with random columns named in `probes`, a feature is "above probes" if its mean beats the best probe's mean; the flags then use that bar.
- **PCA** (Snippet 8.5): Z standardised with the sample sd; eigenvalues and eigenvectors of the correlation matrix Z'Z/(T − 1) by cyclic Jacobi rotations; components kept: the fewest with cumulative share ≥ the threshold; each eigenvector's largest loading made positive.
- **Weighted Kendall's tau** (Snippet 8.6; Vigna, 2015): hyperbolic weights 1/(r + 1) with r the 0-based rank, additive pair weights, averaged over the decreasing lexicographic rankings by (x, y) and (y, x), as `scipy.stats.weightedtau`'s default; computed between importances and 1/(PCA rank).
- **Groups:** average-linkage agglomerative clustering on 1 − |correlation|, merging while the average |correlation| between groups is at least `min_abs_corr`.

### Hyper-parameter tuning (`tuning.py`)

Follows López de Prado (2018), ch. 9. Checked against scikit-learn's `log_loss`, `accuracy_score`, `brier_score_loss` and `f1_score` with sample weights, binary and 3-class, including probabilities of exactly 0 and 1; `ParameterGrid`; and the sampler's distributions by KS and chi-square tests (2,759 comparisons, 0 mismatches).

- **Scores per fold**, weighted by `weights`: log loss −Σ w ln p(true) / Σ w with p clipped to [ε, 1 − ε], ε the float64 machine epsilon (as scikit-learn ≥ 1.5); accuracy by the most likely class; Brier (binary, as `brier_score_loss`; multi-class, the sum over classes); F1 at p > 0.5. Mean over folds and sd/√folds.
- **Baseline**, per fold: the other folds' weighted class shares as a constant forecast; the majority class for accuracy; "always positive" for F1, i.e. 2π/(1 + π).
- **Gain over the baseline:** the mean and standard error of the per-fold differences, best configuration minus baseline.
- **Within one standard error:** configurations whose mean primary score is within one standard error (of the best configuration) of the best (Hastie, Tibshirani & Friedman, 2009, 7.10).
- **Confident misses:** observations whose most likely class is wrong with probability ≥ `confident`; their share of weight and of the total weighted log loss.
- **Sampler:** Python's `random.Random(seed)`; log-uniform exp(U(ln a, ln b)); `int_log_uniform` the floor of a log-uniform draw on [a, b + 1).
- **Nested:** optimism = outer − inner best (lower-is-better scores), mean and sd/√(outer folds).

### Bet sizing (`bet_size.py`)

Follows López de Prado (2018), ch. 10. Checked against scipy's normal CDF, the book's pandas `mpAvgActiveSignals` and `discreteSignal` on random bets, a pandas count of concurrent bets, scikit-learn's `GaussianMixture` (log-likelihood), and Snippet 10.4 for new long positions (18,556 comparisons, 0 mismatches).

- **Size from probability:** z = (p − 1/K)/√(p(1 − p)), m = pred · (2Φ(z) − 1) · side, Φ from `math.erf`; p = 1 gives 1.
- **Kelly** (for comparison): max(0, p − (1 − p)/b) times the fraction; at b = 1, 2p − 1.
- **Averaging:** at each start or end time, the mean size of the bets with t0 ≤ t and (t < t1 or t1 open), else 0; computed by a sweep over sorted starts and ends.
- **Discretisation:** Python's `round` (halves to even, as numpy/pandas), capped to [−1, 1].
- **Concurrency:** long and short counts by the same rule; budget c_l / max c_l − c_s / max c_s; mixture by EM from 10 deterministic starts (quantile pairs, two spreads), best log-likelihood kept, variances floored at 10⁻⁴ of the sample variance.
- **Dynamic:** w = x²(m⁻² − 1); target int(m Q) (truncation toward 0); limit price = mean of f − m_j √(w/(1 − m_j²)) over the units j traded, m_j = j/Q, signed, from the current position (exclusive) to the target (inclusive). Power function: m = sgn(x) min(|x|/s, 1)^w, w = ln m* / ln(x*/s), inverse f − sgn(m) s |m|^(1/w).

### Backtest pitfalls (`pitfalls.py`)

Follows López de Prado (2018), ch. 11. Checked against scipy's normal quantile function, numpy and pandas on random trial logs and return series (2,148 comparisons, 0 mismatches); the expected maximum is the same number selection.py uses (a unit test runs both).

- **Review:** 21 fixed checks, each with its source in ch. 11 and the skill that tests it; true passes, false fails, null or missing is not checked. `run_next` lists the skills of the failed and unchecked items, once each, in check order.
- **Trials:** V is the sample variance (n − 1) of the trials' per-period Sharpe ratios; E[max SR] = √V ((1 − γ) Φ⁻¹(1 − 1/N) + γ Φ⁻¹(1 − 1/(N e))), Φ⁻¹ from `statistics.NormalDist`; rank = 1 + the number of trials with a higher Sharpe ratio.
- **PnL:** the k best periods are the k largest values (ties in input order), k = ⌈share · n⌉; best periods to zero is the smallest k with total − (sum of the k largest) ≤ 0. Sharpe ratios per period, sample standard deviation.

### Optimal trading rules (`otr.py`)

Follows López de Prado (2018), ch. 13. The fit was checked against numpy least squares (exact), and the simulated Sharpe ratios against an independent numpy simulation of 200,000 paths, within four combined standard errors (480 comparisons, 0 outside; largest z = 2.67). The book's 25 cases were reproduced with its own conventions (see the skill, section 6).

- **Fit:** φ = Σ X(Y − Z) / Σ X², the least-squares fit of (13.5) with no intercept; σ = standard deviation (n − 1) of Y − Z − φX. `phi_book` = cov[Y, X] / cov[X, X] as printed in (13.7). A missing forecast is estimated per series as a / (1 − b) from P_t = a + b P_{t−1}.
- **Paths:** P_t = (1 − φ)E₀ + φP_{t−1} + σε_t from P₀ = entry, ε from Python's `random.Random(seed).gauss`; π_t = side · (P_t − P₀), t = 1 … max_holding.
- **Exits:** for each path, the first step at which π_t ≥ each profit level and π_t ≤ −each stop level, found in one pass over sorted levels; a node exits at the earlier of the two, or at max_holding; the exit value is π at that step.
- **Scores:** mean, sd (n − 1), Sharpe ratio = mean/sd per trade, standard error √((1 − γ₃SR + (γ₄ − 1)/4 · SR²)/n) with sample skewness γ₃ and kurtosis γ₄; near-optimal = nodes with SR ≥ best − 2 · se(best). Ties go to the smaller stop-loss, then the smaller profit-taking.

### Multiple testing (`selection.py`)

For m p-values sorted ascending, p₍₁₎ ≤ … ≤ p₍ₘ₎:

- **Bonferroni:** p̃ᵢ = min(1, m·pᵢ)
- **Holm (1979), step-down:** p̃₍ᵢ₎ = max over j ≤ i of min(1, (m − j + 1)·p₍ⱼ₎)
- **Benjamini–Hochberg (1995), step-up:** p̃₍ᵢ₎ = min over j ≥ i of min(1, m·p₍ⱼ₎ / j)

A hypothesis is rejected when p̃ ≤ α.

### Backtest statistics (`backtest_stats.py`)

Follows López de Prado (2018), ch. 14. Checked against numpy, pandas 3.0.2, scipy and scikit-learn 1.6.1, and against Python 3 ports of Snippets 14.1–14.4 (1,858 comparisons, 0 outside tolerance). PSR and DSR agree with `selection.py`.

- **Bets:** a bet ends where the position is flattened or flips sign, or at the last step; only segments that hold a position count. Snippet 14.1 as printed also counts the first time stamp of a series that starts flat and the last of one that ends flat (wrong in 55 of 60 random series).
- **Holding period:** Snippet 14.2's average entry-time pairing, in days, weighted by units closed (identical on all 60 series).
- **Concentration:** h = (Σw² − 1/n)/(1 − 1/n), w = r/Σr, for n ≥ 2; per month, counts of bets per calendar month including empty months.
- **Drawdown:** on wealth starting at 1; an episode runs from a high-water mark to the first value above it. Time under water is that span; the open episode is reported apart. Snippet 14.4 measures to the next high-water mark followed by a drawdown instead (95th percentile different in 49 of 60 series; drawdowns equal).
- **Efficiency:** SR = mean/sd (n − 1) per period; PSR and DSR as in `selection.py`; information ratio = annualised mean/sd of returns minus benchmark.
- **Execution:** slippage = side · (fill − mid) · quantity; turnovers = dollars traded / (2 · capital).
- **Classification:** undefined precision, recall or F1 are null; log-loss clips probabilities at 1e-15, as scikit-learn.
- **Time-weighted return:** r_k = V_k/(V_(k−1) + F_(k−1)) − 1, linked; not annualised under one year (GIPS). Money-weighted return by bisection on the flows.

### Probabilistic and Deflated Sharpe Ratio (`selection.py`)

With per-period Sharpe ratio SR, T observations, skewness γ₃ and (non-excess) kurtosis γ₄:

```
PSR(SR*) = Φ( (SR − SR*) · √(T − 1) / √(1 − γ₃·SR + ((γ₄ − 1)/4)·SR²) )
```

(Bailey & López de Prado, 2012). The Deflated Sharpe Ratio evaluates PSR at the expected maximum Sharpe ratio of N unskilled trials whose Sharpe estimates have variance V:

```
SR₀ = √V · ( (1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)) ),   γ ≈ 0.5772 (Euler–Mascheroni)
DSR = PSR(SR₀)
```

(Bailey & López de Prado, 2014). When computed from a return series, SR uses the sample standard deviation (n − 1), and skewness and kurtosis use population central moments.

**Minimum Track Record Length** at confidence c is the T at which PSR(SR*) = c (Bailey & López de Prado, 2012):

```
MinTRL = 1 + (1 − γ₃·SR + ((γ₄ − 1)/4)·SR²) · ( Φ⁻¹(c) / (SR − SR*) )²
```

It is undefined when SR ≤ SR*. The helper reports it against SR* and, when N and V are given, against SR₀.

### Probability of Backtest Overfitting (`selection.py`)

Combinatorially symmetric cross-validation (Bailey, Borwein, López de Prado & Zhu, 2017) on a T × N matrix of per-period returns, one column per configuration tried:

1. Cut the rows into S contiguous blocks of equal size (S even; T divisible by S).
2. For each of the C(S, S/2) choices of S/2 blocks as in-sample (the rest out-of-sample), compute every configuration's Sharpe ratio on both halves.
3. Select n* = the configuration with the highest in-sample Sharpe ratio (ties go to the first name in sorted order).
4. Rank n* among the N out-of-sample Sharpe ratios (1 = worst, average rank for ties): ω = rank / (N + 1), λ = ln(ω / (1 − ω)).
5. **PBO** = share of splits with λ ≤ 0.

The helper also reports the share of splits in which n* loses out of sample, the OLS slope of n*'s out-of-sample on in-sample Sharpe across splits, and how often each configuration is selected. All splits are enumerated, so the result is deterministic. Sharpe ratios on each half are computed from pooled block sums and sums of squares with the sample (n − 1) variance.

### Reality Check and Romano-Wolf step-down (`selection.py`)

For K strategies with returns r_k,t and a benchmark b_t (default 0), excess returns are f_k,t = r_k,t − b_t, with T_k = √T·mean(f_k).

- **Resampling.** Stationary bootstrap (Politis & Romano, 1994). Blocks start at a uniform index, have Geometric(1/mean_block) length and wrap around the sample end. Every strategy is resampled with the same index sequence. Block sums are taken from prefix sums.
- **Reality Check** (White, 2000): p = #{b : maxₖ √T(mean*_b(fₖ) − mean(fₖ)) ≥ maxₖ Tₖ} / B.
- **Romano-Wolf adjusted p-values** (Romano & Wolf, 2005; computation as in Romano & Wolf, 2016). Order strategies by Tₖ descending. pⱼ = #{b : max over strategies j..K of the centred resampled statistic ≥ T₍ⱼ₎} / B, and p_adj,ⱼ = max(p_adj,ⱼ₋₁, pⱼ). The family-wise error rate is controlled at α by rejecting p_adj ≤ α.
- **Not studentized.** The seed, B and the Monte Carlo standard error √(p(1 − p)/B) are reported.

### Sharpe-ratio difference (`funnel.py`)

Ledoit & Wolf (2008), delta method, for two series on the same dates. Let v = (μ_a, μ_b, γ_a, γ_b), where γ = E[x²] and s² = γ − μ². Then

```
Δ = μ_a/s_a − μ_b/s_b
∇Δ = ( γ_a/s_a³, −γ_b/s_b³, −μ_a/(2s_a³), μ_b/(2s_b³) )
se = √( ∇Δ' Ψ ∇Δ / T ),   z = Δ / se,   p = 2(1 − Φ(|z|))
```

Ψ is the Newey-West (Bartlett) long-run covariance of yₜ = (aₜ − μ_a, bₜ − μ_b, aₜ² − γ_a, bₜ² − γ_b). Ledoit and Wolf recommend a prewhitened QS kernel or a studentized bootstrap. The Bartlett kernel is a simplification.

### Live reconciliation (`reconcile.py`)

Fills are grouped by decision id. For decision price P, side sign s (+1 buy, −1 sell) and fill VWAP V:

```
slippage_bps = s·(V − P)/P·10⁴        (positive = cost)
slippage_cost = slippage_bps/10⁴ · P · filled_qty
fill_ratio = filled_qty / decided_qty
delay = first fill time − decision time
```

Quantiles are nearest-rank. Signal buckets are equal-count groups after sorting by (signal, id). Fills with an unknown decision id, or whose asset or side disagrees with the decision, are reported separately and excluded.

### Signal decay (`decay.py`)

For delay d and period t, IC_t,d = Spearman(signalₜ, returnsₜ₊d) across the assets present in both, using average ranks for ties. A cross-section is used only if it has at least `min_assets` assets.

- **Per delay:** mean IC, sample sd, ICIR = mean / sd, t_iid = mean / (sd/√n), and t_NW with Bartlett weights, as in `robustness.py`.
- **Half-life:** OLS of ln(mean IC_d) on d over the leading run of delays with a positive mean IC (at least 2 points); half-life = ln 2 / (−slope). The fundamental law (Grinold, 1989), IR ≈ IC·√breadth, is used only for interpretation.

### Turnover and breakeven cost (`costs.py`)

For target weights w and per-period returns r, with c the weights before trading and h the weights held:

```
tradedₜ = Σᵢ |hᵢ − cᵢ|
grossₜ  = Σᵢ hᵢ·rᵢ
netₜ(k) = grossₜ − (k/10⁴)·tradedₜ
breakeven_bps = 10⁴ · mean(gross) / mean(traded)
```

- **Before trading.** With `drifted` basis, cᵢ = hᵢ,ₜ₋₁(1 + rᵢ,ₜ₋₁)/(1 + grossₜ₋₁). With `previous_target`, cᵢ = hᵢ,ₜ₋₁.
- **No-trade band of width b.** hᵢ = cᵢ if |wᵢ − cᵢ| ≤ b, else wᵢ − sign(wᵢ − cᵢ)·b.
- **Annualisation.** Annualised means use × periods_per_year. Sharpe ratios use mean / sample sd × √periods_per_year.

Costs are linear in traded notional. That understates cost at size, where impact grows with the trade. Novy-Marx & Velikov (2016) show how strongly turnover decides whether published anomalies survive trading costs.

### Serial correlation, sub-periods and timing luck (`robustness.py`)

For T per-period returns xₜ with mean m and lag L (default ⌊4(T/100)^(2/9)⌋):

```
γₖ = (1/T) Σₜ₌ₖ₊₁..T (xₜ − m)(xₜ₋ₖ − m),   ρₖ = γₖ / γ₀
t_NW = m / √( (γ₀ + 2 Σₖ₌₁..L (1 − k/(L+1))·γₖ) / T )        (Newey & West, 1987)
SR_q = η(q)·SR,  η(q) = q / √( q + 2 Σₖ₌₁..q−1 (q − k)·ρₖ )    (Lo, 2002)
```

- **Lo's adjustment.** q = periods_per_year, and ρₖ is set to 0 for k > L, so only estimated lags are used. Under independence η(q) = √q.
- **Sub-periods.** Buckets are UTC calendar years and, optionally, regime labels supplied per period. Each bucket reports n, the annualised mean and Sharpe, the iid t and the arithmetic sum of returns. "Without best bucket" recomputes the statistics after removing the bucket with the largest sum.
- **Offsets.** Each rebalance time's series gets its own Sharpe ratio. The reported offset is ranked from the best. The tranched series is the per-period equal-weight average across offsets.

### Book beta (`book_beta.py`)

OLS with an intercept, bookₜ = α + β·marketₜ + uₜ. The covariance is the Newey-West sandwich with Bartlett weights and no small-sample correction:

```
V = (X'X)⁻¹ · S · (X'X)⁻¹,   S = Σ_{|l|≤L} (1 − |l|/(L+1)) Σₜ xₜuₜ·uₜ₋ₗxₜ₋ₗ',   xₜ = (1, marketₜ)
```

At L = 0 the slope variance reduces to the heteroskedasticity-robust (HC0) form Σ(xₜ − x̄)²uₜ² / (Σ(xₜ − x̄)²)². Leg betas are separate OLS slopes. They add up to the book beta because OLS slopes are linear in the dependent variable. The hedged Sharpe uses bookₜ − β·marketₜ.

### Universe and bars (`audit.py`)

- **Tradeable window.** [listed, delisted). A trade is flagged if entry < listed or exit > delisted.
- **Assets in the sample.** Those whose window intersects the sample.
- **Alive at the end.** listed ≤ sample_end < delisted (or never delisted).
- **Bars.**
  - Expected bars run from the first to the last on-grid bar: every bar_seconds from the anchor (continuous trading), or every time in `calendar` (session trading; the venue's own calendar supplies holidays, half days and DST).
  - Returns are close-to-close log returns between adjacent grid bars only, never across a gap. With a calendar, adjacent means consecutive calendar times, so the return from one session's close to the next session's first bar is included.
  - Outliers satisfy |r − median| > k·MAD (Leys et al., 2013).
  - A stale run is ≥ `stale_run` consecutive identical closes.

### Excess return and clustered inference (`attribution.py`)

For trade i with side sᵢ ∈ {+1, −1}, raw asset return aᵢ, raw benchmark return bᵢ over the same window, and round-trip cost c:

```
strategy_netᵢ  = sᵢ·aᵢ − c
benchmark_netᵢ = sᵢ·bᵢ − c·[charge_benchmark]
excessᵢ        = strategy_netᵢ − benchmark_netᵢ
```

The cost is subtracted after the sign is applied, so it is always a charge.

- **t_iid** = mean(excess) / (sd(excess)/√n).
- **t_clustered** uses the cluster-robust variance of the mean with G clusters (UTC entry days) and the CR1 factor: Var = G/(G − 1) · Σ_g (Σ_{i∈g} eᵢ)² / n², where eᵢ = excessᵢ − mean. See Cameron & Miller (2015) on inference with few clusters.
- **beta_to_benchmark** = Cov(strategy_net, benchmark_net) / Var(benchmark_net) across trades.

### Perpetual-futures cash flows (`perp_ledger.py`)

For a linear perp position with side s, quantity q, entry/exit prices P₀/P₁ and fee rates f₀/f₁:

```
price_pnl = s·q·(P₁ − P₀)
fees      = q·P₀·f₀ + q·P₁·f₁
funding   = Σₜ −s·q·markₜ·rateₜ   over funding times t the position is exposed to
```

Exposure follows the stated boundary rule: `start_inclusive` (entry ≤ t < exit) or `end_inclusive` (entry < t ≤ exit). Funding times are generated on the grid anchor + k·interval. If any such time lacks a record, funding is `null`.

When a market's interval changes, `funding_schedule` splits time into segments [fromₖ, fromₖ₊₁), each with its own interval and anchor; the global grid applies before the first segment. Exposure times are the union, over segments, of grid times that lie inside both the segment and the holding window. A funding record off the grid of its own segment is rejected.

### Ledger profile (`ledger_profile.py`)

- **Holding time.** Measured in hours, bucketed as (lo, hi].
- **Overlap.** Defined within (strategy, asset, side) on half-open intervals [entry, exit). Touching trades do not overlap.
- **Concurrency.** A sweep where exits are processed before entries at the same instant.
- **Concentration.** The total without the single best trade, and without the best UTC exit day.
- **Capacity replay.** Trades are processed in entry order (ties by id). A trade is skipped if the number of open admitted trades for its (asset, side) has reached `max_per_asset_side`, or the total has reached `max_total`. A slot frees at the trade's exit, and a slot freed at t is available to an entry at t.

### Funnel and controls (`funnel.py`)

- **Stage counts.** The count at stage k is the number of candidates whose last passed stage is at or beyond k. Candidates dropping after stage k are tallied by `drop_reason`, and a missing reason is counted as `unrecorded`.
- **Welch's t.** For arm A against baseline B: t = (x̄_A − x̄_B) / √(s²_A/n_A + s²_B/n_B), with Welch–Satterthwaite degrees of freedom ν = (s²_A/n_A + s²_B/n_B)² / [ (s²_A/n_A)²/(n_A − 1) + (s²_B/n_B)²/(n_B − 1) ] (Welch, 1947). It treats trades as independent.

## References

- S. Holm (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics*, 6(2).
- Y. Benjamini, Y. Hochberg (1995). Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *Journal of the Royal Statistical Society, Series B*, 57(1).
- H. White (2000). A Reality Check for Data Snooping. *Econometrica*, 68(5).
- P. R. Hansen (2005). A Test for Superior Predictive Ability. *Journal of Business & Economic Statistics*, 23(4).
- D. Bailey, M. López de Prado (2012). The Sharpe Ratio Efficient Frontier. *Journal of Risk*, 15(2).
- D. Bailey, M. López de Prado (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality. *Journal of Portfolio Management*, 40(5).
- D. Bailey, J. Borwein, M. López de Prado, Q. Zhu (2017). The Probability of Backtest Overfitting. *Journal of Computational Finance*, 20(4).
- D. Politis, J. Romano (1994). The Stationary Bootstrap. *Journal of the American Statistical Association*, 89(428).
- J. Romano, M. Wolf (2005). Stepwise Multiple Testing as Formalized Data Snooping. *Econometrica*, 73(4).
- J. Romano, M. Wolf (2016). Efficient Computation of Adjusted p-Values for Resampling-Based Stepdown Multiple Testing. *Statistics & Probability Letters*, 113.
- O. Ledoit, M. Wolf (2008). Robust Performance Hypothesis Testing with the Sharpe Ratio. *Journal of Empirical Finance*, 15(5).
- A. Perold (1988). The Implementation Shortfall: Paper versus Reality. *Journal of Portfolio Management*, 14(3).
- R. Grinold (1989). The Fundamental Law of Active Management. *Journal of Portfolio Management*, 15(3).
- M. López de Prado (2018). *Advances in Financial Machine Learning*. Wiley, ch. 2.
- M. López de Prado (2018). *Advances in Financial Machine Learning*. Wiley, ch. 3 (labeling), ch. 4 (sample weights), ch. 10 (bet sizing).
- M. López de Prado (2020). *Machine Learning for Asset Managers*. Cambridge University Press, ch. 5 (financial labels).
- M. López de Prado (2018). *Advances in Financial Machine Learning*. Wiley, ch. 5 (fractionally differentiated features).
- J. R. M. Hosking (1981). Fractional Differencing. *Biometrika*, 68(1).
- M. López de Prado (2018). *Advances in Financial Machine Learning*. Wiley, ch. 7 (cross-validation in finance), ch. 9 (hyper-parameter tuning), ch. 12 (backtesting through cross-validation).
- P. Burman, E. Chow, D. Nolan (1994). A Cross-Validatory Method for Dependent Data. *Biometrika*, 81(2).
- J. Racine (2000). Consistent Cross-Validatory Model-Selection for Dependent Data: hv-Block Cross-Validation. *Journal of Econometrics*, 99(1).
- C. Bergmeir, R. J. Hyndman, B. Koo (2018). A Note on the Validity of Cross-Validation for Evaluating Autoregressive Time Series Prediction. *Computational Statistics & Data Analysis*, 120.
- S. Bates, T. Hastie, R. Tibshirani (2024). Cross-Validation: What Does It Estimate and How Well Does It Do It? *Journal of the American Statistical Association*, 119(546).
- Y. Bengio, Y. Grandvalet (2004). No Unbiased Estimator of the Variance of K-Fold Cross-Validation. *Journal of Machine Learning Research*, 5.
- M. López de Prado (2018). *Advances in Financial Machine Learning*. Wiley, ch. 8 (feature importance).
- S. Vigna (2015). A Weighted Correlation Index for Rankings with Ties. *Proceedings of the 24th International Conference on World Wide Web*, 1166–1176.
- M. López de Prado (2018). *Advances in Financial Machine Learning*. Wiley, ch. 9 (hyper-parameter tuning with cross-validation).
- J. Bergstra, Y. Bengio (2012). Random Search for Hyper-Parameter Optimization. *Journal of Machine Learning Research*, 13.
- S. Varma, R. Simon (2006). Bias in Error Estimation When Using Cross-Validation for Model Selection. *BMC Bioinformatics*, 7.
- G. C. Cawley, N. L. C. Talbot (2010). On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. *Journal of Machine Learning Research*, 11.
- T. Gneiting, A. E. Raftery (2007). Strictly Proper Scoring Rules, Prediction, and Estimation. *Journal of the American Statistical Association*, 102(477).
- T. Hastie, R. Tibshirani, J. Friedman (2009). *The Elements of Statistical Learning*, 2nd ed. Springer, section 7.10.
- M. López de Prado, M. Foreman (2014). A Mixture of Gaussians Approach to Mathematical Portfolio Oversight: The EF3M Algorithm. *Quantitative Finance*, 14(5).
- J. L. Kelly (1956). A New Interpretation of Information Rate. *Bell System Technical Journal*, 35(4).
- E. O. Thorp (2006). The Kelly Criterion in Blackjack, Sports Betting, and the Stock Market. *Handbook of Asset and Liability Management*, vol. 1, Elsevier.
- A. P. Dempster, N. M. Laird, D. B. Rubin (1977). Maximum Likelihood from Incomplete Data via the EM Algorithm. *Journal of the Royal Statistical Society, Series B*, 39(1).
- D. H. Bailey, J. M. Borwein, M. López de Prado, Q. J. Zhu (2014). Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on Out-of-Sample Performance. *Notices of the American Mathematical Society*, 61(5).
- P. Carr, M. López de Prado (2014). Determining Optimal Trading Rules without Backtesting. arXiv:1408.1159.
- A. Lipton, M. López de Prado (2020). A Closed-Form Solution for Optimal Ornstein–Uhlenbeck Driven Trading Strategies. *International Journal of Theoretical and Applied Finance*, 23(8).
- L. Breiman (2001). Random Forests. *Machine Learning*, 45(1).
- A. Krogh, J. Vedelsby (1995). Neural Network Ensembles, Cross Validation, and Active Learning. *Advances in Neural Information Processing Systems*, 7.
- D. A. Dickey, W. A. Fuller (1979). Distribution of the Estimators for Autoregressive Time Series with a Unit Root. *Journal of the American Statistical Association*, 74(366).
- S. E. Said, D. A. Dickey (1984). Testing for Unit Roots in Autoregressive-Moving Average Models of Unknown Order. *Biometrika*, 71(3).
- G. W. Schwert (1989). Tests for Unit Roots: A Monte Carlo Investigation. *Journal of Business & Economic Statistics*, 7(2).
- J. G. MacKinnon (1994). Approximate Asymptotic Distribution Functions for Unit-Root and Cointegration Tests. *Journal of Business & Economic Statistics*, 12(2).
- J. G. MacKinnon (2010). Critical Values for Cointegration Tests. Queen's Economics Department Working Paper 1227.
- D. Kwiatkowski, P. C. B. Phillips, P. Schmidt, Y. Shin (1992). Testing the Null Hypothesis of Stationarity against the Alternative of a Unit Root. *Journal of Econometrics*, 54(1–3).
- B. Hobijn, P. H. Franses, M. Ooms (2004). Generalizations of the KPSS-test for Stationarity. *Statistica Neerlandica*, 58(4).
- J. F. Joubert (2022). Meta-Labeling: Theory and Framework. *Journal of Financial Data Science*, 4(3).
- M. Meyer, I. Barziy, J. F. Joubert (2023). Meta-Labeling: Calibration and Position Sizing. *Journal of Financial Data Science*, 5(2).
- C. J. van Rijsbergen (1979). *Information Retrieval*, 2nd ed. Butterworths.
- G. W. Brier (1950). Verification of Forecasts Expressed in Terms of Probability. *Monthly Weather Review*, 78(1).
- E. B. Wilson (1927). Probable Inference, the Law of Succession, and Statistical Inference. *Journal of the American Statistical Association*, 22(158).
- P. Clark (1973). A Subordinated Stochastic Process Model with Finite Variance for Speculative Prices. *Econometrica*, 41(1).
- T. Ané, H. Geman (2000). Order Flow, Transaction Clock, and Normality of Asset Returns. *Journal of Finance*, 55(5).
- D. Easley, M. López de Prado, M. O'Hara (2012). The Volume Clock: Insights into the High-Frequency Paradigm. *Journal of Portfolio Management*, 39(1).
- C. Lee, M. Ready (1991). Inferring Trade Direction from Intraday Data. *Journal of Finance*, 46(2).
- C. Jarque, A. Bera (1987). A Test for Normality of Observations and Regression Residuals. *International Statistical Review*, 55(2).
- E. S. Page (1954). Continuous Inspection Schemes. *Biometrika*, 41(1–2).
- K. Lam, H. Yam (1997). CUSUM Techniques for Technical Trading in Financial Markets. *Financial Engineering and the Japanese Markets*, 4.
- A. Lo (2002). The Statistics of Sharpe Ratios. *Financial Analysts Journal*, 58(4).
- CFA Institute. *Global Investment Performance Standards (GIPS) for Firms*, 2020 edition.
- M. López de Prado, M. J. Lewis (2019). Detection of False Investment Strategies Using Unsupervised Learning Methods. *Quantitative Finance*, 19(9).
- W. Newey, K. West (1987). A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix. *Econometrica*, 55(3).
- C. Hoffstein (2018). Quantifying Timing Luck. Newfound Research blog.
- S. Brown, W. Goetzmann, R. Ibbotson, S. Ross (1992). Survivorship Bias in Performance Studies. *Review of Financial Studies*, 5(4).
- E. Elton, M. Gruber, C. Blake (1996). Survivorship Bias and Mutual Fund Performance. *Review of Financial Studies*, 9(4).
- C. Leys, C. Ley, O. Klein, P. Bernard, L. Licata (2013). Detecting outliers: Do not use standard deviation around the mean, use absolute deviation around the median. *Journal of Experimental Social Psychology*, 49(4).
- R. Novy-Marx, M. Velikov (2016). A Taxonomy of Anomalies and Their Trading Costs. *Review of Financial Studies*, 29(1).
- C. Harvey, Y. Liu, H. Zhu (2016). … and the Cross-Section of Expected Returns. *Review of Financial Studies*, 29(1).
- M. López de Prado (2018). *Advances in Financial Machine Learning*. Wiley.
- A. C. Cameron, D. L. Miller (2015). A Practitioner's Guide to Cluster-Robust Inference. *Journal of Human Resources*, 50(2).
- Y. Liu, A. Tsyvinski, X. Wu (2022). Common Risk Factors in Cryptocurrency. *Journal of Finance*, 77(2).
- S. He, A. Manela, O. Ross, V. von Wachter (2022). Fundamentals of Perpetual Futures. arXiv:2212.06888.
- E. Chan (2013). *Algorithmic Trading: Winning Strategies and Their Rationale*. Wiley.
- B. L. Welch (1947). The Generalization of "Student's" Problem when Several Different Population Variances are Involved. *Biometrika*, 34(1–2).
