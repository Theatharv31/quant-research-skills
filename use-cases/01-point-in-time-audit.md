# Use case 1: Is a 08:00 UTC signal using data from the future?

**Skill:** [`point-in-time-audit`](../skills/point-in-time-audit/SKILL.md)
**Input:** [`examples/point-in-time-audit.json`](../examples/point-in-time-audit.json) (synthetic)

## Situation

A strategy decides at **08:00:00 UTC** every day. Its features:

| Feature | What it is |
|---|---|
| `idx_1h_close` | close of the 07:00–08:00 hourly bar |
| `idx_4h_close` | close of the 04:00–08:00 four-hour bar |
| `idx_4h_close_prev` | close of the 00:00–04:00 four-hour bar |
| `funding_settled_0800` | funding rate settled at 08:00 |
| `open_interest_daily` | daily open-interest snapshot for 00:00, published 00:10 |
| `sentiment_score` | a third-party score stamped 07:30, with no publication log |

The backtest looks fine. In the backtest each bar's close is "known" at its timestamp. In live trading, data arrives a few seconds later.

## Ask Claude

> Use the point-in-time-audit skill on this feature list. Decision time is 08:00:00 UTC.
> The labels are 3-day forward returns; check the purge for a February test month.

## What the helper reports

```text
python3 -I skills/point-in-time-audit/scripts/pit_check.py < examples/point-in-time-audit.json
```

Availability (excerpt of the real output):

| Input | Status | Margin (s) | Why |
|---|---|---:|---|
| `idx_1h_close` | **late** | −3 | bar closes 08:00:00 but is ingested 08:00:03 |
| `idx_4h_close` | **late** | −3 | same: the bar ending at the decision cannot be used at the decision |
| `idx_4h_close_prev` | available | 14,397 | previous completed bar |
| `funding_settled_0800` | **tie** | 0 | known *exactly* at the decision, so the ordering rule must be stated |
| `open_interest_daily` | available | 28,080 | published 00:10, ingested 00:12 |
| `sentiment_score` | **unverified** | 1,800 | no publication or ingestion clock |

Purge for a February test window (labels span 3 days, 2-day embargo):

```json
"purge": {
  "test_samples": ["feb-15"],
  "purged": ["jan-30", "feb-27"],
  "embargoed": ["mar-01"],
  "train_keep": ["jan-10", "mar-10"]
}
```

## How to read it

- **Two features are look-ahead.** Using the bar that closes *at* the decision is one of the most common backtest leaks, in any market. Fix it by deciding a few seconds after the close (and modelling that delay), or by using the previous bar.
- **The funding tie is a decision, not a pass.** Whether the 08:00 settlement is usable at 08:00:00 depends on the venue's publication timing. Either delay the decision or use the previous funding print.
- **`unverified` is a gap.** Without a publication log, the sentiment feature can't be shown to be point-in-time. Get the vendor's timestamps, or add a conservative assumed delay and say so.
- **Purge.** `jan-30` and `feb-27` have labels that overlap the test month, so training on them leaks test-period prices. `mar-01` starts within the embargo right after the test window.

**Conclusion to report:** "Not point-in-time as built. Two features leak by 3 seconds, one is a tie, one is unverified. Re-run with a 5-second decision delay and the previous 4h bar, purge two samples and embargo one."
