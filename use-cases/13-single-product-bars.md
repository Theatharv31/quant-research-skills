# Use case 13: Which clock should these trades be sampled on?

**Skill:** [`single-product-bars`](../skills/single-product-bars/SKILL.md)
**Input:** [`examples/single-product-bars.json`](../examples/single-product-bars.json), which reads [`examples/single-product-bars-trades.csv`](../examples/single-product-bars-trades.csv) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A researcher has **7,520 trades** of one product over **25 sessions** (6 January to 10 February 2025, one holiday). The product trades from 13:30 to 20:00 UTC. The data has no aggressor side. The plan was 30-minute bars.

The data is synthetic, so we know how it was made:

- Each trade moves the price by an iid amount, so returns per *trade* are well behaved.
- Activity varies a lot: some days have twice the trades of others, and trading clusters at the open and the close.
- On three days, a 40-minute burst of one-sided buying (85% buys) was planted.

## Ask Claude

> Use single-product-bars on this CSV. Compare 30-minute time bars with tick, volume and dollar bars of about 13 bars per session, plus dollar imbalance and tick runs bars, with and without updating E[T]. Sessions end at 20:00 UTC. Use weekly subsets for the variance check.

```text
python3 -I skills/single-product-bars/scripts/bars.py < examples/single-product-bars.json
```

The trades were signed by the tick rule; one trade, before the first price change, stayed unsigned.

## What the helper reports

| Bar type | Bars | Bars/week (CV) | Lag-1 autocorr. | Excess kurtosis | Jarque-Bera (p) | Weekly variance CV |
|---|---:|---|---:|---:|---|---:|
| time, 30 min | 324 | 61.8 (0.11) | +0.04 | 1.11 | **22.6** (0.00001) | 0.33 |
| tick, 25 | 312 | 62.2 (0.29) | +0.10 | 0.65 | 5.5 (0.06) | 0.26 |
| volume, 700 | 294 | 58.5 (0.29) | +0.08 | 0.21 | 0.5 (0.77) | **0.17** |
| dollar, 70k | 291 | 57.8 (0.28) | +0.07 | −0.05 | **0.1** (0.96) | 0.20 |
| dollar imbalance, E[T] by EWMA | 646 | 138.5 (0.62) | −0.02 | 5.60 | 873 (≈0) | 1.12 |
| dollar imbalance, E[T] fixed | 343 | 69.0 (0.29) | +0.08 | 1.08 | 17.8 (0.00014) | 0.34 |
| tick runs, E[T] by EWMA | 1,503 | 341.5 (0.31) | +0.03 | 0.31 | 7.8 (0.02) | 0.72 |
| tick runs, E[T] fixed | 341 | 70.5 (0.27) | +0.07 | −0.48 | 3.2 (0.20) | 0.22 |

For the EWMA versions, E[T] ran down to its lower bound of 5 trades. It was clipped **194 times** (dollar imbalance) and **720 times** (tick runs).

**How often each bar type closes during the planted buying bursts**, relative to normal trading. This was computed separately from the bar end times, with `include_bars: true`.

| time | tick | volume | dollar | dollar imbalance, fixed | tick runs, fixed |
|---:|---:|---:|---:|---:|---:|
| 0.8× | 1.0× | 0.5× | 0.8× | **1.7×** | 1.2× |

### Check by hand

Jarque-Bera = n/6 · (skewness² + excess kurtosis²/4). For time bars, n = 323 returns, skewness −0.334 and excess kurtosis 1.11, so 323/6 · (0.112 + 0.308) = **22.6**.

## How to read it

- **The clock matters, as theory predicts.** Time bars mix quiet and busy half-hours, so their returns have fat tails (JB 22.6). Volume and dollar bars hold a similar amount of trading each, and their returns are close to normal (JB 0.5 and 0.1). This is the subordination effect of Clark (1973), recovered on data where we know it is present.
- **Weekly bar counts are *more* stable for time bars here,** because the synthetic market has no trend in activity. The book's argument for dollar bars' stability concerns long samples in which prices and activity change over years. Read each diagnostic for what it measures.
- **The book's EWMA of E[T] collapsed.** Bars cut short by the rule pull E[T] down, and the next bars are shorter still. The helper's clipping count makes this visible. With E[T] fixed, the bars are stable.
- **Imbalance bars do what they are for.** With E[T] fixed, dollar imbalance bars close 1.7× more often during one-sided buying, while standard bars do not react. They are a tool for detecting order flow, not for normal returns (JB 17.8).

**Conclusion to report:** "Dollar bars of 70k (about 12 per session) are used for the return model: JB 0.1 against 22.6 for 30-minute bars. Dollar imbalance bars with fixed E[T] close 1.7× more often during one-sided flow and are kept as an event source. The book's EWMA update of E[T] collapsed on this data and is not used."
