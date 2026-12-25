# Use case 3: "Longs work, shorts don't". Or is it the market?

**Skill:** [`edge-attribution`](../skills/edge-attribution/SKILL.md)
**Input:** [`examples/edge-attribution.json`](../examples/edge-attribution.json) (synthetic)

## Situation

A signal produced 8 long and 6 short trades during a rising market (April). After 15 bp round-trip costs:

- **Longs** made **+1.21%** per trade on average.
- **Shorts** lost **−0.40%** per trade.

The tempting conclusion is "keep the longs, drop the shorts".

For each trade we also have the return of an **equal-weight basket of the eligible coins**, taken over the same [entry, exit] window and in the same direction. The basket is charged the same cost, as a tradable alternative.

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

- **The conclusion inverts.** The longs made money only because the market rose, and they did *worse* than simply holding the basket over the same hours. The shorts lost money, but lost much *less* than a short basket would have. The coins the signal chose to short were relatively weak.
- **The raw-return view was measuring market direction.** In a rising month nearly any long looks good and nearly any short looks bad.
- **Be careful with the strength of evidence.** 6 and 7 clusters are very few. The short-side t-stat is large, but it rests on six days of one month. Treat it as a hypothesis for a pre-registered test, not as a finding.
- **The costs and signs are right.** Each leg pays its 15 bp after the sign is applied, so the shorts are charged their cost, not credited it.

**Conclusion to report:** "Against a same-window equal-weight basket, the long side has negative excess (t ≈ −3.8, 7 clusters) and the short side positive excess (t ≈ 8.5, 6 clusters). The raw long/short split reflects market direction. Test short-side selection on a held-out period that includes falling markets."
