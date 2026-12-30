# Use case 17: How little differencing does a price feature need?

**Skill:** [`stationary-features`](../skills/stationary-features/SKILL.md)
**Input:** [`examples/stationary-features.json`](../examples/stationary-features.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A researcher wants the price level as a model feature for **1,500 session closes**. Log prices fail a stationarity test, and returns throw away where the price is. The book's answer is fractional differentiation at the smallest d that passes ADF (López de Prado, 2018, ch. 5). d is to be chosen on the first 1,000 sessions, the training window.

The data is synthetic, so the truth is known:
- **Log price** = a random walk (sd 1% per session) + a hidden mean-reverting deviation (AR(1), coefficient 0.95, shock sd 0.5%).
- **The random walk gives the series a unit root.** Strictly, it needs d = 1 to be stationary.
- **The deviation is the memory worth keeping:** it is what a model would want to learn from.

## Ask Claude

> Use stationary-features on these closes. Find the minimum d with the book's settings, choosing d on the first 1,000 sessions, then check how robust d* is.

```text
python3 -I skills/stationary-features/scripts/fracdiff.py < examples/stationary-features.json
```

The setup:
- **Transform:** log prices.
- **Method:** FFD with τ = 0.01, as in the book's Snippet 5.4 (an 11-session window at d\*).
- **Test:** ADF with a constant and one lag (the book's settings), d from 0 to 1 in steps of 0.1, refined in steps of 0.02.
- **Training window:** `search.until` is session 1,000, so 989 values are tested at d*.

## What the helper reports

**The book's settings** (the example as given):

| d | ADF statistic | ADF p-value | KPSS p-value | Correlation with log price |
|---:|---:|---:|---:|---:|
| 0 | −2.29 | 0.17 | ≤ 0.01 | 1.000 |
| 0.3 | −2.77 | 0.062 | ≤ 0.01 | 0.991 |
| **0.32 (d\*)** | **−2.90** | **0.046** | ≤ 0.01 | **0.989** |
| 0.4 | −3.42 | 0.010 | ≤ 0.01 | 0.979 |
| 0.6 | −6.19 | < 0.001 | ≤ 0.01 | 0.903 |
| 1.0 (returns) | −22.93 | < 0.001 | 0.025 | −0.007 |

- **d\* = 0.32** after the finer scan (the first grid value to pass, and `d_star_stable`, is 0.4). It keeps a correlation of 0.989 with log prices, against −0.007 for returns.
- **At d\* the weights sum to 0.345.** The feature contains about a third of the log price from 11 sessions earlier.
- **Warnings:** d\* rests on ADF alone; KPSS rejects stationarity at d\*; the weights don't sum to 0.

**The same data, other settings** (each changes one thing from the example):

| Setting | d\* | Correlation at d\* | Weight sum at d\* | Values tested |
|---|---:|---:|---:|---:|
| Book: ADF 1 lag, τ = 0.01 | 0.32 | 0.989 | 0.345 | 989 |
| ADF lags chosen by AIC | 0.82 | 0.632 | 0.051 | 995 |
| τ = 1e-4 | 0.26 | 0.899 | 0.166 | 567 |
| ADF and KPSS both (`adf_and_kpss`) | none up to 1 | — | — | — |
| ADF by AIC, and KPSS | none up to 1 | — | — | — |

With τ = 1e-4 the window is 433 sessions at d\* and 502 at d = 0.1, so a third of the data goes to filling it.

**Checking against the known truth.** The example rows also carry `hidden_deviation`, the true mean-reverting part, which the helper ignores. Over the training window (computed outside the helper, from the series the helper returns at each d):

| Feature | Correlation with the hidden deviation | Correlation with the next 5-session log return | Weight sum |
|---|---:|---:|---:|
| d = 0 (log price) | 0.162 | −0.165 | 1 |
| d = 0.32 (book settings) | 0.211 | −0.158 | 0.345 |
| d = 0.82 (AIC lags) | 0.202 | −0.130 | 0.051 |
| d = 1 (returns) | 0.104 | −0.031 | 0 |

This is one seed and in-sample, so it shows direction, not size.

## How to read it

- **d\* = 0.32 is not evidence that the feature is stationary.** The series has a unit root by construction. KPSS rejects stationarity at every d below 1, and the weight sum of 0.345 means the feature still carries a third of the random walk. The book's E-mini example (d ≈ 0.35, correlation 0.995) has similar numbers. With AIC choosing the lags (14 at d\* = 0.82), ADF needs d = 0.82.
- **d\* moves from 0.26 to 0.82 with the settings alone,** on the same data. A single d\* without its settings can't be checked or compared.
- **The strict criterion finds nothing, even at d = 1.** Returns are stationary by construction here, but KPSS gives p = 0.025 at d = 1. That is a false alarm: at the 5% level, even a well-sized test rejects a true null about 1 time in 20. One test result is weak evidence either way.
- **Fractional d keeps memory that returns lose.** Both fractional candidates track the hidden deviation about twice as well as returns (0.21 and 0.20 against 0.10), and relate more strongly to the next 5-session return.
- **d = 0.82 keeps almost as much of it as d = 0.32, with a seventh of the random walk** (weight sum 0.051 against 0.345). The 0.989 correlation of d = 0.32 with log prices is mostly the shared random walk, not useful memory. The log price itself (d = 0) also looks predictive in-sample, but it is the non-stationary level a model can't map to past examples.

**What to do:** treat d as a model choice. Build the feature at the candidates (0.32 from the book's settings, 0.82 from ADF with AIC, and 1 for returns) on the training window, and keep the one that predicts best out of sample. The 0.32 candidate still behaves like a level, so validate with walk-forward or combinatorial purged cross-validation (AFML ch. 12), not ordinary k-fold. Count each candidate as a trial. Keep the chosen d fixed in the test period.

**Conclusion to report:** "On 1,000 training sessions, the minimum d passing ADF (one lag, constant, τ = 0.01) is 0.32, with a correlation of 0.989 to log prices against −0.007 for returns. d\* is 0.26 with τ = 1e-4 and 0.82 with AIC-chosen lags, and no d up to 1 passes both ADF and KPSS. At d = 0.32 the weights sum to 0.345, so the feature keeps about a third of the price's random walk, and KPSS rejects its stationarity. Against the planted truth, d = 0.82 tracks the hidden mean-reverting part almost as well as d = 0.32 (correlation 0.20 against 0.21; returns 0.10) while keeping a seventh of the random walk. We therefore treat d as a hyperparameter and choose between 0.32, 0.82 and 1 by walk-forward validation on the training window."
