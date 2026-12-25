# Methodology

This note explains why each check exists, the exact formulas the helpers implement, and the conventions they enforce. It is meant for reviewers who want to verify the numbers rather than trust them.

## Why procedures, not more knowledge

An assistant working on a backtest rarely gets the arithmetic wrong. The errors that survive review are framing errors:

| Framing error | Typical symptom | Skill |
|---|---|---|
| Wrong clock | A feature uses a bar, print or revision that wasn't published yet | `point-in-time-audit` |
| Wrong denominator | The best of many variants is reported as if it were the only one | `selection-bias-check` |
| Wrong benchmark | Market direction is read as skill; long vs short conclusions reflect the regime | `edge-attribution` |
| Wrong cash flows | Funding ignored, mis-signed, set to zero when missing, or charged on the wrong interval | `perp-pnl-ledger` |
| Wrong cost base | A before-cost Sharpe ratio is reported for a book whose turnover makes it unviable | `cost-and-turnover` |
| Wrong population | The ledger trades a different horizon, or the P&L is one outlier | `trade-ledger-profile` |
| Untestable source | An idea is adopted without a falsifiable statement or a kill rule | `claim-to-test` |
| Wrong attribution in a search | A side or horizon "doesn't work" because one gate removes it; an added condition is credited with an edge it doesn't add | `discovery-funnel` |

Each of these produces a result that re-computes perfectly, so re-running the calculation doesn't catch it. A written procedure applied *before* the number is interpreted does.

## Conventions shared by all helpers

- **Input and output.** JSON on stdin, JSON on stdout, exit code 2 with `{"error": ...}` on stderr for invalid input.
- **Time.**
  - Accepted formats: ISO 8601 with an explicit offset (`Z` or `±HH:MM`), or `{"epoch": <int>, "unit": "s|ms|us|ns"}`.
  - Naive timestamps and non-integer epochs are rejected.
  - Internally, all times are integer nanoseconds, so grid arithmetic is exact.
- **Unknown stays unknown.** Missing clocks, missing funding prints and unstated conventions produce an error or `null`/`unknown`, never a silent default.
- **Standard library only.** The helpers can run in locked-down environments and be audited line by line.

## Formulas

### Multiple testing (`selection.py`)

For m p-values sorted ascending, p₍₁₎ ≤ … ≤ p₍ₘ₎:

- **Bonferroni:** p̃ᵢ = min(1, m·pᵢ)
- **Holm (1979), step-down:** p̃₍ᵢ₎ = max over j ≤ i of min(1, (m − j + 1)·p₍ⱼ₎)
- **Benjamini–Hochberg (1995), step-up:** p̃₍ᵢ₎ = min over j ≥ i of min(1, m·p₍ⱼ₎ / j)

A hypothesis is rejected when p̃ ≤ α.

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
- R. Novy-Marx, M. Velikov (2016). A Taxonomy of Anomalies and Their Trading Costs. *Review of Financial Studies*, 29(1).
- C. Harvey, Y. Liu, H. Zhu (2016). … and the Cross-Section of Expected Returns. *Review of Financial Studies*, 29(1).
- M. López de Prado (2018). *Advances in Financial Machine Learning*. Wiley.
- A. C. Cameron, D. L. Miller (2015). A Practitioner's Guide to Cluster-Robust Inference. *Journal of Human Resources*, 50(2).
- Y. Liu, A. Tsyvinski, X. Wu (2022). Common Risk Factors in Cryptocurrency. *Journal of Finance*, 77(2).
- S. He, A. Manela, O. Ross, V. von Wachter (2022). Fundamentals of Perpetual Futures. arXiv:2212.06888.
- E. Chan (2013). *Algorithmic Trading: Winning Strategies and Their Rationale*. Wiley.
- B. L. Welch (1947). The Generalization of "Student's" Problem when Several Different Population Variances are Involved. *Biometrika*, 34(1–2).
