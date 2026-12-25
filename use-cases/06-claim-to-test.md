# Use case 6: Turning a social-media claim into one test

**Skill:** [`claim-to-test`](../skills/claim-to-test/SKILL.md)
**Template:** [`skills/claim-to-test/references/test-card.md`](../skills/claim-to-test/references/test-card.md)

> The claim below is a **made-up example** written for this guide. It does not describe a real post, author or result.

## Situation

A widely shared post says: *"When perp funding turns deeply negative, the market bounces. Buy anything with funding below −0.05% and hold a day. Works every time."*

## Ask Claude

> Use claim-to-test on this post. Write a test card for our perp data. We have hourly funding for 40 perps on one venue from 2022 to 2025. 2025 has not been looked at yet.

## The resulting test card (abridged)

```text
Date registered (UTC):  <date the card is committed, before any data is examined>

## Source
Citation:            social-media post (hypothetical example), no data or code provided
Extent read:         full post; no backtest, sample, venue, period or costs given
Source setting:      unspecified venue, period, universe and costs; "hold a day"

## Claim (narrowest the source supports)
"After an 8h-equivalent funding rate below -0.05%, the same asset's perp has a positive
 24h return." No effect size, costs or sample are given, so this is a hypothesis only.

## Differences from my setting
| Dimension | Source | Mine | Likely effect |
|---|---|---|---|
| Venue / instrument | unknown | one venue, 40 linear perps | funding levels differ by venue |
| Funding interval | unknown | hourly; convert to 8h-equivalent | threshold must be on the same basis |
| Period / regime | unknown | 2022-2024 development, 2025 holdout | 2022 bear market vs 2024 bull market |
| Costs | none | 10 bp round trip + funding paid while held | small edges may vanish |

## Test
Hypothesis:            negative funding extremes predict positive 24h returns in that asset
Competing explanations: (1) market-wide rebounds after selloffs (edge-attribution vs EW basket)
                        (2) short squeezes that only appear on illiquid assets
                        (3) look-ahead: funding print used before it was published (point-in-time-audit)
Development:           2022-01-01 to 2024-12-31
Holdout:               2025-01-01 to 2025-12-31, untouched until the final run
Primary metric:        mean 24h excess return vs same-window EW basket, net of 10 bp and funding
Inference:             clustered t by entry day
Variants allowed:      3 thresholds (-0.03%, -0.05%, -0.10%), counted in the trial family

## Decision rules
Pass if:  holdout clustered excess t > 2 at the pre-chosen threshold, same sign in 2025 H1 and H2
Kill if:  holdout excess <= 0, or the effect disappears against the EW basket in development
```

## Why this is useful

- **It forces precision.** "Works every time" becomes a single, measurable, cost-aware claim.
- **It names the alternatives up front.** A bounce after negative funding is often just a market-wide rebound. The test is designed to separate the two.
- **It limits the search.** Three thresholds, declared in advance, go into the trial family for `selection-bias-check`.
- **It records the kill rule.** If the idea fails, the card records why. Nobody needs to rediscover that in six months.
