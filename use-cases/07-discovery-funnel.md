# Use case 7: Why does the search never find a short, and is the extra condition worth it?

**Skill:** [`discovery-funnel`](../skills/discovery-funnel/SKILL.md)
**Input:** [`examples/discovery-funnel.json`](../examples/discovery-funnel.json) (synthetic)

## Situation

A rule-mining pipeline evaluated 16 candidate rules (8 long, 8 short) and ended with **3 traded rules, all long**. The team concluded that "shorts don't work in this market".

Separately, the best long rule is a parent rule plus one extra condition. It has a higher average return per trade than the parent.

## Ask Claude

> Use discovery-funnel. Here is the last stage each candidate reached, with drop reasons. Trace S03 and L04.
> Then compare the full rule against its parent, its single strongest condition and the unconditional baseline on the same opportunities.

## What the helper reports

```text
python3 -I skills/discovery-funnel/scripts/funnel.py < examples/discovery-funnel.json
```

**Funnel** (real output, summarised):

| Stage | Count | Conversion | Dropped after | Why |
|---|---:|---:|---:|---|
| eligible | 16 | | 2 | `no_trigger` 2 |
| proposed | 14 | 87.5% | **8** | `score_below_threshold` 7, **`unrecorded` 1** |
| scored | 6 | **42.9%** | 1 | `duplicate_of_L01` 1 |
| deduplicated | 5 | 83.3% | 1 | `rank_below_cutoff` 1 |
| selected | 4 | 80.0% | 1 | `no_fill_capacity` 1 |
| traded | 3 | 75.0% | | |

Traces: `S03` stopped after **proposed** (`score_below_threshold`). `L04` was selected but never filled (`no_fill_capacity`).

**Controls**, baseline = `parent`:

| Arm | n | Mean | Total | Mean − parent | Total − parent | Welch t |
|---|---:|---:|---:|---:|---:|---:|
| rule | 8 | 0.600% | 0.048 | +0.229% | **−0.004** | 0.73 |
| parent | 14 | 0.371% | 0.052 | | | |
| single_condition | 18 | 0.056% | 0.010 | −0.316% | −0.042 | −1.59 |
| unconditional | 20 | −0.115% | −0.023 | −0.486% | −0.075 | −2.59 |

## How to read it

- **One gate removes every short.** All six shorts that got past eligibility died at the scoring step, and one of those six has no logged reason. "Shorts don't work" is not supported. What is supported is "shorts fail this scoring gate". Next, check whether that gate is direction-specific: a sign convention, a long-biased reference return, or a fixed holding period used during scoring. Then re-run only that gate with the fix and compare.
- **Fix the logging gap.** The `unrecorded` drop is a candidate whose fate can't be explained.
- **One loss was operational, not statistical.** `L04` passed every research gate and was lost to capacity. That's a portfolio constraint, not evidence against the rule.
- **The extra condition doesn't earn its place.** It raises the mean per trade, but with fewer trades the total is lower, and the difference in means is far from significant (t = 0.73). The parent is clearly better than the single condition and the unconditional baseline, so the edge lives in the parent.
- **Count it.** The extra condition is one more trial for `selection-bias-check`.

**Conclusion to report:** "Discovery is limited at the scoring gate, which removes every short candidate. Investigate it for a direction-specific bias before concluding anything about shorts. The final extra condition adds no reliable value over its parent (Welch t = 0.73, lower total); prefer the parent."

---

## Part 2: Sharpe 2.62 vs 2.16. Is the filter really better?

**Input:** [`examples/discovery-funnel-sharpe-difference.json`](../examples/discovery-funnel-sharpe-difference.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

The parent rule and the rule with one extra filter were both run as daily books over the same 365 days. The filtered book has the higher annualised Sharpe ratio: **2.62 against 2.16**, a gain of 0.46.

> Use discovery-funnel's sharpe_difference with the rule as a and the parent as b, Newey-West lag 5.

```json
"sharpe_a": 0.1371, "sharpe_b": 0.1129, "difference": 0.0242,
"se": 0.0341, "z": 0.71, "p_value_two_sided": 0.478, "correlation": 0.833
```

Per-period Sharpe ratios × √365 give 2.62, 2.16 and a difference of 0.46.

### How to read it

- **A 0.46 Sharpe gain is not evidence here** (z = 0.71, p = 0.48). One year of daily data can't tell these two books apart.
- **The correlation helps, but not enough.** The books are 0.83 correlated, which makes the comparison sharper than comparing two unrelated strategies, and it is still far from significant.
- **What to do instead:** keep the simpler parent, unless the filter has a reason to work that was stated in advance and holds up out of sample. Count the filter as one more tried variant in `selection-bias-check`.

**Conclusion to report:** "The filter raises the annualised Sharpe from 2.16 to 2.62, but the Ledoit-Wolf test gives p = 0.48. There's no evidence it improves on the parent rule."
