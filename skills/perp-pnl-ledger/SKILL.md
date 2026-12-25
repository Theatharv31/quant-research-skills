---
name: perp-pnl-ledger
description: Compute perpetual-futures position P&L with price moves, trading fees and funding payments kept as separate signed cash flows, reporting missing funding as unknown rather than zero. Use when backtesting or reconciling perp strategies on venues such as Binance, Bybit, OKX or Hyperliquid, or when funding could change the sign of a result.
---

# Perpetual-futures P&L ledger

**Question this answers:** what cash did each position actually make, broken into price, fees and funding?

Funding often decides whether a perp strategy is profitable, especially for multi-day holds or crowded trades. Folding it into a return series hides that. Treating missing funding as zero hides it even more.

Use it for position-level P&L of linear (USD-margined) perpetuals. Don't use it for inverse (coin-margined) contracts, where P&L is in the base coin. Adapt the formula for those.

## 1. Settle the venue conventions first (and write them down)

- **Funding interval.** It differs between venues and can change per market, e.g. 8h on many centralised venues, 1h on others. Check the venue's documentation for each market and period.
- **Boundary rule.** Does a position opened or closed *exactly* at a funding time pay that interval? The helper requires you to choose (`start_inclusive`: entry ≤ t < exit, or `end_inclusive`: entry < t ≤ exit) instead of guessing.
- **Price basis.** Which price is funding notional computed on (mark, index or oracle), and which fee tier applies (maker or taker)?
- **Sign.** With a positive rate, longs pay shorts. The cash flow is `−sign × qty × price × rate`.

## 2. Run the ledger

```bash
python3 -I scripts/perp_ledger.py < positions.json
```

Per position it reports `price_pnl`, `fees`, `net_before_funding`, `funding`, `net_pnl` and `funding_events`. Funding times must lie on the stated grid.

If any expected funding time in the holding window has no record, `funding` and `net_pnl` are `null` and `missing_funding_times` lists the gaps. Fill them or report the result as "before funding". Never silently treat them as zero.

## 3. Check the result

- **Size of funding.** Compare total funding with total price P&L. If funding is more than a small fraction, the strategy is partly a funding trade, and its edge depends on the funding regime continuing.
- **Funding by side.** Look at funding separately for longs and shorts. In persistent positive-funding regimes, shorts collect and longs pay.
- **Funding and returns together.** A strategy that is long when funding is high is often long when the market is crowded.
- **Slippage and capacity.** Fees here are proportional, so add a slippage or impact model separately.

## 4. Report

Give totals for price, fees, funding and net, plus the list of positions with unknown funding. Never report a net figure that silently drops unknown funding.

## References

- S. He, A. Manela, O. Ross, V. von Wachter (2022), "Fundamentals of Perpetual Futures", arXiv:2212.06888.
- Venue documentation for funding intervals, caps, price basis and settlement timing (check the version in force for your sample period).
