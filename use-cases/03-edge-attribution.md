# Use case 3: "Longs work, shorts don't". Or is it the market?

**Skill:** [`edge-attribution`](../skills/edge-attribution/SKILL.md)
**Input:** [`examples/edge-attribution.json`](../examples/edge-attribution.json) (synthetic)

## Situation

A signal produced 8 long and 6 short trades during a rising market (April). After 15 bp round-trip costs:

- **Longs** made **+1.21%** per trade on average.
- **Shorts** lost **−0.40%** per trade.

The tempting conclusion is "keep the longs, drop the shorts".

For each trade we also have the return of an **equal-weight basket of the eligible assets**, taken over the same [entry, exit] window and in the same direction. The basket is charged the same cost, as a tradable alternative.

## Ask Claude

> Use edge-attribution. Compare each trade with the equal-weight basket over the same window, charge both legs 15 bp, cluster by entry day, and break it down by side.

## What the helper reports

```text
python3 -I skills/edge-attribution/scripts/attribution.py < examples/edge-attribution.json
```

| | Trades | Mean net | Mean basket | Mean excess | t (clustered) | Clusters | Beta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Long | 8 | +1.21% | +1.68% | **−0.46%** | **−3.79** | 7 | 1.07 |
| Short | 6 | −0.40% | −1.35% | **+0.95%** | **+8.50** | 6 | 1.20 |
| All | 14 | +0.52% | +0.38% | +0.14% | 0.78 | 11 | 0.71 |

(Real output, rounded. The hit rate against the basket is 12.5% for longs and 100% for shorts.)

## How to read it

- **The conclusion inverts.** The longs made money only because the market rose, and they did *worse* than simply holding the basket over the same hours. The shorts lost money, but lost much *less* than a short basket would have. The assets the signal chose to short were relatively weak.
- **The raw-return view was measuring market direction.** In a rising month nearly any long looks good and nearly any short looks bad.
- **Be careful with the strength of evidence.** 6 and 7 clusters are very few. The short-side t-stat is large, but it rests on six days of one month. Treat it as a hypothesis for a pre-registered test, not as a finding.
- **The costs and signs are right.** Each leg pays its 15 bp after the sign is applied, so the shorts are charged their cost, not credited it.

**Conclusion to report:** "Against a same-window equal-weight basket, the long side has negative excess (t ≈ −3.8, 7 clusters) and the short side positive excess (t ≈ 8.5, 6 clusters). The raw long/short split reflects market direction. Test short-side selection on a held-out period that includes falling markets."

---

## Part 2: A "market-neutral" book with a market beta of 0.26

**Input:** [`examples/edge-attribution-book-beta.json`](../examples/edge-attribution-book-beta.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

### Situation

A daily long/short book is **dollar-neutral**: 0.5 of equity long and 0.5 short. It ran for one year in a rising market and made a **Sharpe of 1.27**. The longs are high-beta assets and the shorts are lower-beta assets. We have daily book P&L, each leg's P&L, and the daily return of the market index.

### Ask Claude

> Use edge-attribution's book beta check against the market index, with Newey-West lag 5. Is this book really market-neutral?

```text
python3 -I skills/edge-attribution/scripts/book_beta.py < examples/edge-attribution-book-beta.json
```

### What the helper reports

| | Value |
|---|---:|
| Beta to the market | **0.260** (NW t = 19.2) |
| Long leg beta / short leg beta | +0.652 / −0.393 (sum 0.260) |
| Beta, first half / second half | 0.283 / 0.241 |
| R² | 0.49 |
| Alpha, annual | 10.7% (**NW t = 0.69**) |
| Return explained by beta, annual | 17.7% |
| Sharpe: book → after removing beta | **1.27 → 0.67** |

### How to read it

- **Dollar-neutral is not beta-neutral.** The long leg carries 0.65 of market beta and the short leg removes only 0.39. The book is net long 0.26 of the market.
- **Most of the return is the market.** Book mean = alpha + beta × mean(market) = 10.7% + 17.7% = 28.3% per year. So **62%** came from beta in a rising year.
- **What is left is not significant.** Alpha has a Newey-West t of 0.69, and the hedged Sharpe is 0.67. A market hedge of 0.26 per unit of equity would have shown that before anyone allocated capital to "market-neutral alpha".
- **Beta is fairly stable** (0.28 vs 0.24 across halves), so a static hedge is reasonable. Recheck it as the universe changes.

**Conclusion to report:** "The book has a market beta of 0.26 (t = 19), and 62% of its return is beta. The alpha (10.7% per year) is not significant (t = 0.69). Report it as beta-hedged, or hedge 0.26 of the market."
