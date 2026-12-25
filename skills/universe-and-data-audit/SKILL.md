---
name: universe-and-data-audit
description: Audit a backtest's universe and price data - survivorship (trades outside an asset's listing window, a universe in which nothing ever delisted, delisted assets never traded) and bar integrity (missing bars, duplicates, off-grid timestamps, OHLC errors, zero volume, frozen feeds, bad prints). Use before trusting a backtest built from current exchange listings or from downloaded candles.
---

# Universe and data audit

**Question this answers:** could the backtest actually have traded these assets, and are the bars it used real?

Two silent failures:

1. **Survivorship.** The universe was built from today's listings. Coins that were delisted during the sample (often after a collapse) are missing, and coins listed late appear before they existed, sometimes on backfilled data. Both make results look better than any live trader could have done.
2. **Bad bars.** Exchange outages leave gaps. Some venues omit bars with no trades. Downloads duplicate or skip candles. A frozen feed repeats the last price, and single bad prints create huge fake returns. Any signal computed across these is computed on fiction.

## 1. Build the point-in-time listing table

For every asset that was **tradeable at any time** during the sample, record when it was listed and when it was delisted (`null` if still live). Take this from the venue's own listing and delisting announcements or a point-in-time data vendor, not from today's symbol list. Include assets the strategy never traded.

## 2. Run it

```bash
python3 -I scripts/audit.py < audit.json
```

- **`universe`:**
  - `trades_outside_tradeable_window`: entry before listing, exit after delisting.
  - `trades_on_unknown_assets`.
  - `assets_delisted_during_sample`, and which of them were ever traded.
  - `share_of_assets_alive_at_end`.
  - `pnl_from_assets_alive_at_end`.
  - `flags`.
- **`bars` (per series):**
  - Expected vs present bars, with `missing` times.
  - `duplicates`, `off_grid`, `ohlc_inconsistent`, `non_positive_price` and `zero_volume`.
  - `stale_runs`: repeated identical closes.
  - `return_outliers`: |r − median| > k × MAD of close-to-close log returns. No return is computed across a gap.

## 3. Read it

- **"No asset was delisted during the sample"** almost always means the list was built after the fact. Crypto universes lose members every year.
- **"Never traded an asset that was later delisted"** may be genuine, but check that delisted assets were in the eligible set. If they were excluded, rerun with them, using their real final prices or the venue's settlement price.
- **A trade before listing** means the data was backfilled or a symbol was reused. Remove those trades and find out where the bars came from.
- **Gaps:** decide on a rule, write it down, and apply it everywhere. Options are skipping signals that span a gap, forward-filling, or dropping the asset for that day. Never let a return be computed silently across a gap.
- **Stale runs with zero volume** are usually a dead feed, not a quiet market. Treat them as missing.
- **Return outliers that reverse** on the next bar, a spike and then back, are typical bad prints. Check them against a second source before deleting anything.

## 4. Report

List the counts per check, what you did about each, and how much P&L came from trades or bars that were changed. For example: "2 trades entered before DDD was listed (removed). EEE and FFF were delisted mid-sample and never traded, so the universe is being rebuilt. AAA had a 3-hour outage gap, a 9-bar frozen feed and a one-bar +30% print, all treated as missing."

## References

- S. Brown, W. Goetzmann, R. Ibbotson, S. Ross (1992), "Survivorship Bias in Performance Studies", *Review of Financial Studies* 5(4).
- E. Elton, M. Gruber, C. Blake (1996), "Survivorship Bias and Mutual Fund Performance", *Review of Financial Studies* 9(4).
- C. Leys, C. Ley, O. Klein, P. Bernard, L. Licata (2013), "Detecting outliers: Do not use standard deviation around the mean, use absolute deviation around the median", *Journal of Experimental Social Psychology* 49(4).
- Binance developer forum (2024), "Why Do Some Historical 1m-Kline Spot Data Files Not Have 1440 Entries for Non-Listing Days?" The answer attributes the gaps to trading halts, during which no klines are produced: https://dev.binance.vision/t/why-do-some-historical-1m-kline-spot-data-files-not-have-1440-entries-for-non-listing-days/30491
