# Use case 12: How much signal is left one day later?

**Skill:** [`signal-decay`](../skills/signal-decay/SKILL.md)
**Input:** [`examples/signal-decay.json`](../examples/signal-decay.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A daily cross-sectional signal on 20 assets over 300 days. The backtest trades each day's signal on the same day (delay 0). In production, the data arrives late, so orders go out one period later (delay 1).

The data is synthetic, so we know the truth. The signal is AR(1) with persistence 0.7, so the IC should fall roughly like 0.7^d, and the **true half-life is ln 2 / −ln 0.7 = 1.94 periods**.

## Ask Claude

> Use signal-decay with delays 0–5 and Newey-West lag 5. How much IC do we keep at delay 1, and what's the half-life?

```text
python3 -I skills/signal-decay/scripts/decay.py < examples/signal-decay.json
```

## What the helper reports

| Delay | Cross-sections | Mean rank IC | ICIR | t (iid) | t (NW) | Share > 0 | Retained |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 300 | 0.0904 | 0.411 | 7.11 | 6.66 | 65% | 100% |
| 1 | 299 | **0.0717** | 0.308 | 5.33 | 4.88 | 63% | **79%** |
| 2 | 298 | 0.0606 | 0.250 | 4.31 | 4.08 | 56% | 67% |
| 3 | 297 | 0.0349 | 0.152 | 2.62 | 2.60 | 56% | 39% |
| 4 | 296 | 0.0107 | 0.044 | 0.76 | 0.77 | 50% | 12% |
| 5 | 295 | 0.0180 | 0.081 | 1.40 | 1.45 | 51% | 20% |

**Half-life: 1.69 periods** (log-linear fit over delays 0–5, slope −0.409).

### Check by hand

- Retained at delay 1: 0.0717 / 0.0904 = **0.79**.
- Half-life: ln 2 / 0.4093 = **1.69**.

## How to read it

- **Delay 1 keeps about 79% of the IC.** That's still strongly significant (NW t 4.9), so the signal survives the production delay, but the expected information ratio falls roughly in proportion (fundamental law: IR ≈ IC × √breadth).
- **The signal is gone in 3–4 days.** By delay 4 the IC is indistinguishable from zero. A weekly rebalance would trade on almost nothing.
- **The half-life estimate is close to the truth but not exact.** The helper estimates 1.69 periods against a true 1.94. The individual ICs are noisy (sd about 0.22 per day), and the fit includes noisy tail delays. Treat a half-life as "about 2 days", not as a precise number. The table is the evidence.
- **Daily is the right rebalance frequency for this signal.** Faster execution would recover part of the 21% lost at delay 1. Whether that is worth paying for is a `cost-and-turnover` question.

**Conclusion to report:** "Rank IC 0.090 (NW t 6.7) at delay 0 and 0.072 (79% retained, NW t 4.9) at the production delay of 1 day. It's insignificant by day 4, with a half-life of about 1.7 days (true value in this synthetic test: 1.94)."
