# Use case 4: Three perp positions, and one funding print is missing

**Skill:** [`perp-pnl-ledger`](../skills/perp-pnl-ledger/SKILL.md)
**Input:** [`examples/perp-pnl-ledger.json`](../examples/perp-pnl-ledger.json) (synthetic)

## Situation

Three USD-margined perpetual positions on a venue with an **8-hour funding grid** (00:00, 08:00, 16:00 UTC). A position pays funding if it is open at the funding time, entry ≤ t < exit (`start_inclusive`).

| Position | Side | Size | Entry → exit | Price move |
|---|---|---|---|---|
| `btc-long` | long | 0.2 BTC | 05-01 06:00 → 05-02 12:00 | 95,000 → 96,200 |
| `eth-short` | short | 5 ETH | 05-01 07:30 → 05-02 07:30 | 1,800 → 1,790 |
| `sol-long` | long | 40 SOL | 05-01 10:00 → 05-02 02:00 | 150.0 → 151.5 |

The funding file has every BTC and ETH print, but **SOL's 05-02 00:00 print is missing**.

## Ask Claude

> Use perp-pnl-ledger with an 8h grid and start-inclusive funding. Split price, fees and funding per position.

## What the helper reports

```text
python3 -I skills/perp-pnl-ledger/scripts/perp_ledger.py < examples/perp-pnl-ledger.json
```

| Position | Price P&L | Fees | Funding | Funding events | Net |
|---|---:|---:|---:|---:|---:|
| `btc-long` | 240.00 | 17.21 | **−8.81** | 4 | 213.98 |
| `eth-short` | 50.00 | 5.84 | **+5.66** | 3 | 49.82 |
| `sol-long` | 60.00 | 5.43 | **null** | 2 | **null** |
| **Total** | 350.00 | 28.48 | **null** | | **null** (321.52 before funding) |

`sol-long` reports `"missing_funding_times": ["2025-05-02T00:00:00Z"]`.

### Check by hand (BTC)

- Price: 0.2 × (96,200 − 95,000) = **240.00**
- Fees: 0.2 × 95,000 × 4.5 bp + 0.2 × 96,200 × 4.5 bp = 8.55 + 8.658 = **17.208**
- Funding at 05-01 08:00, 05-01 16:00, 05-02 00:00 and 05-02 08:00, where the long pays:
  −0.2 × (95,300×0.00012 + 95,800×0.00015 + 95,900×0.00010 + 96,100×0.00009) = **−8.809**

## How to read it

- **Funding has opposite signs by side.** The long paid about 4% of its price P&L in funding. The short *received* funding, which added about 11% to its result. In a sustained positive-funding regime this asymmetry matters.
- **The missing print is not zero.** Setting it to zero would silently overstate the SOL long, which would have paid funding if the rate was positive. The book total is therefore reported as **321.52 before funding**, with funding unknown, until the print is recovered.
- **The boundary rule matters.** With `end_inclusive`, a position opened exactly at a funding time would skip it and one closed exactly at a funding time would pay it. Use your venue's documented rule.

**Conclusion to report:** "Price +350.00, fees −28.48. Funding is known for BTC (−8.81) and ETH (+5.66) but unknown for SOL (one missing print), so the book net is 321.52 before funding."

---

## Part 2: The market switches to hourly funding mid-trade

**Input:** [`examples/perp-pnl-ledger-interval-switch.json`](../examples/perp-pnl-ledger-interval-switch.json) (synthetic)

### Situation

A **short of 10,000 XYZ** is held for 24 hours, 06-10 02:00 → 06-11 02:00, and the price rises from 0.500 to 0.560. Shorts are crowded, so funding is strongly negative and **shorts pay longs**. The 08:00 settlement hits the funding floor, and the venue moves XYZ from 8-hour to **hourly** settlement from 09:00. Since 2025-05-02, Binance documents this behaviour for its USDⓈ-M perpetuals: the switch happens without a separate announcement and is not reversed automatically.

A backtester that assumes "3 funding prints a day" only charges 08:00, 16:00 and 00:00.

### Ask Claude

> Use perp-pnl-ledger. XYZ moved to hourly funding from 2025-06-10 09:00 UTC. Declare it in the schedule.

```json
"funding_schedule": {"XYZ": [{"from": "2025-06-10T09:00:00Z", "interval_seconds": 3600}]}
```

### What the helper reports

| Run | Funding events | Funding | Net P&L |
|---|---:|---:|---:|
| With the schedule (08:00, then hourly 09:00 → 01:00) | 18 | **−99.95** | **−704.72** |
| Naive 8h grid (08:00, 16:00, 00:00 only) | 3 | −26.79 | −631.56 |
| Hourly records but **no** schedule | | **error** | |

Price P&L is −600.00 and fees are 4.77 in every run.

Without the schedule, the helper refuses to compute:

```text
funding['XYZ'][2]: time 2025-06-10T09:00:00Z is not on the funding grid in force at that time
(interval 28800s); if the venue changed this market's interval, declare it in funding_schedule
```

`observed_intervals` shows the switch directly from the records:

```json
[{"from": "2025-06-10T00:00:00Z", "to": "2025-06-10T08:00:00Z", "interval_seconds": 28800, "gaps": 1},
 {"from": "2025-06-10T08:00:00Z", "to": "2025-06-11T01:00:00Z", "interval_seconds": 3600, "gaps": 17}]
```

### Check by hand (naive run)

The short pays when the rate is negative, so cash = +qty × mark × rate:
10,000 × (0.520 × −0.0040 + 0.540 × −0.0008 + 0.558 × −0.0003) = −20.80 − 4.32 − 1.674 = **−26.794**.

### How to read it

- **The 8h assumption understates funding by 3.7×** here (−26.79 vs −99.95). That's about 73 of cost on a position that lost 600 on price, and it lands exactly on squeezed, crowded markets, where a short-biased strategy holds positions.
- **An error is better than a wrong number.** Hourly records on an 8h grid are rejected, so the mismatch can't be silently skipped.
- **Check the funding-interval history for every market in the sample**, not just the venue default, e.g. through the venue's funding-info endpoint. Declare each change in `funding_schedule`.

**Conclusion to report:** "XYZ switched to hourly funding at 09:00. Funding was −99.95 over 18 settlements, not −26.79 over 3. The position's net P&L is −704.72."
