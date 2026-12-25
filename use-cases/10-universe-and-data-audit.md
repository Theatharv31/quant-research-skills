# Use case 10: A backtest built from today's listings, on candles with holes

**Skill:** [`universe-and-data-audit`](../skills/universe-and-data-audit/SKILL.md)
**Input:** [`examples/universe-and-data-audit.json`](../examples/universe-and-data-audit.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A 2024 backtest traded 10 one-day trades across four assets: AAA, BBB, CCC and DDD. They made **+57.0** in total. The asset list came from the venue's **current** listings.

A point-in-time listing table shows:
- **two more assets, EEE and FFF, were tradeable in 2024 but were delisted** during the year;
- **DDD only listed on 2024-09-15.**

The strategy's hourly candles for AAA (2025-03-01 to 03-02) were downloaded from an API.

## Ask Claude

> Use universe-and-data-audit. Here's the point-in-time listing table and the trades, plus AAA's hourly bars. Check survivorship and data integrity.

```text
python3 -I skills/universe-and-data-audit/scripts/audit.py < examples/universe-and-data-audit.json
```

## What the helper reports

**Universe**

| Check | Result |
|---|---|
| Assets tradeable during the sample | 6 |
| Delisted during the sample | EEE, FFF |
| Delisted assets ever traded | **none** |
| Trades outside the tradeable window | **t04, t10: DDD `entry_before_listing`** |
| Assets alive at the end | 4 of 6 (67%) |
| P&L from assets alive at the end | 57.0 of 57.0 (100%) |

Flag: *"the strategy never traded an asset that was later delisted: check that delisted assets were eligible in the backtest"*.

**Bars (AAA, 1h)**

| Check | Result |
|---|---|
| Bars present / expected | 45 / 48 |
| Missing | 03-01 14:00, 15:00, 16:00 (outage) |
| Stale run | 9 identical closes from 03-02 05:00 |
| Zero volume | 8 bars, 03-02 06:00 → 13:00 |
| Return outliers (> 10 × MAD) | 03-02 17:00 **+0.300** (185 × MAD), 03-02 18:00 **−0.297** (183 × MAD) |
| Duplicates / off-grid / OHLC errors | none |

## How to read it

- **Two trades are impossible.** DDD did not exist on the exchange when t04 and t10 entered, before 2024-09-15. Their bars must come from backfilled data or a reused symbol. Remove them (+15.4 and +7.7, so 23.1 of the 57.0 total, or 41%) and find the source.
- **The universe is survivor-only.** Every trade, and all of the P&L, is in assets still listed at the end. EEE and FFF were eligible for most of 2024 but never appear, because they weren't in today's list. Rebuild the eligible set point-in-time and rerun, with delisted assets settled at their real final prices.
- **The candles need a rule before any signal touches them.**
  - The 3-hour gap is an outage. Don't let a return or indicator span it.
  - The 9-bar run of identical closes with zero volume is a frozen feed, not a quiet market. Treat it as missing.
  - The +30% / −30% pair is a single bad print that reverses on the next bar. Confirm it against a second source, then drop it.

**Conclusion to report:** "2 of 10 trades entered before DDD was listed (41% of P&L, removed). The universe excludes the two assets delisted in 2024, so it is being rebuilt point-in-time. AAA's bars have a 3-hour outage, a 9-hour frozen feed and one bad print, all now treated as missing."
