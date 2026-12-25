# Use case 5: A "6–72 hour" dip-buyer that is really one trade

**Skill:** [`trade-ledger-profile`](../skills/trade-ledger-profile/SKILL.md)
**Input:** [`examples/trade-ledger-profile.json`](../examples/trade-ledger-profile.json) (synthetic)

## Situation

A dip-buying strategy is described as holding positions **between 6 and 72 hours**. Its 10-trade sample made **+13.1** units, with long win rate 37.5% and short win rate 100%.

## Ask Claude

> Use trade-ledger-profile with buckets at 6, 24 and 72 hours, and check against the stated 6–72h horizon.

## What the helper reports

```text
python3 -I skills/trade-ledger-profile/scripts/ledger_profile.py < examples/trade-ledger-profile.json
```

**Horizon:** median 14.5h, range 1.5h–76h. **6 of 10 trades (60%) fall outside the stated 6–72h window.**

| Bucket | Trades | P&L |
|---|---:|---:|
| ≤ 6h | 5 | −6.5 |
| (6, 24]h | 2 | +3.0 |
| (24, 72]h | 2 | +2.0 |
| > 72h | 1 | **+14.6** |

**Exit reasons:** stop 5 trades (−6.5) · target 2 (+2.0) · time 3 (+17.6)

**Concentration:**

```json
"total_pnl": 13.1,
"best_trade": {"id": "T06", "pnl": 14.6},
"total_without_best_trade": -1.5,
"best_exit_day": {"day": "2025-06-09", "pnl": 14.4},
"total_without_best_day": -1.3
```

**Structure:** 1 overlapping pair (`T01`/`T02`, BBB long); peak concurrency 3.

**Capacity replay** with one slot per (asset, side):

```json
"capacity": {"admitted": 9, "skipped": [{"id": "T02", "reason": "asset_side_full", "pnl": 2.1}],
             "pnl_all_trades": 13.1, "pnl_admitted": 11.0}
```

## How to read it

- **The strategy is not trading the horizon it claims.** Half the trades are stopped out within 6 hours, and the profit comes from one 76-hour hold. Any claim about a 6–72h edge is unsupported by this ledger.
- **The result is one trade.** Without `T06` the total is −1.5, and without its exit day it is −1.3. Ten trades and one outlier is an anecdote, not evidence.
- **The stop is the real parameter.** Five stops lost 6.5 in total. Test the stop level, and decide in advance whether stops are part of the strategy or a separate risk overlay.
- **Overlap and capacity.** `T01` and `T02` are both long BBB at the same time. With one slot per asset and side, `T02` could not have been taken, and the achievable P&L falls from 13.1 to 11.0.

**Conclusion to report:** "60% of trades fall outside the stated horizon, the total flips negative without the single best trade, and stops dominate the losses. Restate the strategy's horizon, fix the stop rule in advance, and collect far more trades before evaluating it."
