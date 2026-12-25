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
| **Total** | 350.00 | 28.48 | **null** | | **null** (321.53 before funding) |

`sol-long` reports `"missing_funding_times": ["2025-05-02T00:00:00Z"]`.

### Check by hand (BTC)

- Price: 0.2 × (96,200 − 95,000) = **240.00**
- Fees: 0.2 × 95,000 × 4.5 bp + 0.2 × 96,200 × 4.5 bp = 8.55 + 8.658 = **17.208**
- Funding at 05-01 08:00, 05-01 16:00, 05-02 00:00 and 05-02 08:00, where the long pays:
  −0.2 × (95,300×0.00012 + 95,800×0.00015 + 95,900×0.00010 + 96,100×0.00009) = **−8.809**

## How to read it

- **Funding has opposite signs by side.** The long paid about 4% of its price P&L in funding. The short *received* funding, which added about 11% to its result. In a sustained positive-funding regime this asymmetry matters.
- **The missing print is not zero.** Setting it to zero would silently overstate the SOL long, which would have paid funding if the rate was positive. The book total is therefore reported as **321.53 before funding**, with funding unknown, until the print is recovered.
- **The boundary rule matters.** With `end_inclusive`, a position opened exactly at a funding time would skip it and one closed exactly at a funding time would pay it. Use your venue's documented rule.

**Conclusion to report:** "Price +350.00, fees −28.48. Funding is known for BTC (−8.81) and ETH (+5.66) but unknown for SOL (one missing print), so the book net is 321.53 before funding."
