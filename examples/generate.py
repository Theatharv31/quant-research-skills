#!/usr/bin/env python3
"""Regenerate the synthetic example inputs that are too large to write by hand.

    python3 -I examples/generate.py pbo   > examples/selection-bias-pbo.json
    python3 -I examples/generate.py costs > examples/cost-and-turnover.json
    python3 -I examples/generate.py robustness > examples/return-robustness.json
    python3 -I examples/generate.py beta  > examples/edge-attribution-book-beta.json
    python3 -I examples/generate.py audit > examples/universe-and-data-audit.json

Standard library only, fixed seeds. The committed JSON files are the reference
inputs; this script documents how they were made. The data is synthetic and
describes no real strategy or market.
"""

import json
import random
import sys


def pbo_example() -> dict:
    """24 lookback variants of one rule, 384 days. No variant has a true edge;
    all share a common market factor, so they are correlated like real variants.
    Seed 3 is the seed among 1-20 whose PBO (0.516) is closest to the median of
    those 20 runs (0.519; range 0.19-0.80). It was chosen to be typical, not flattering."""
    rng = random.Random(3)
    days, variants = 384, 24
    market = [rng.gauss(0.0, 0.02) for _ in range(days)]
    returns = {}
    for k in range(variants):
        loading = 0.3 + 0.02 * k
        returns[f"lookback_{5 + 5 * k:03d}"] = [
            round(loading * m + rng.gauss(0.0, 0.01), 6) for m in market]
    return {"pbo": {"n_blocks": 16, "returns": returns}}


def costs_example() -> dict:
    """A daily long/short book on 6 perps. The signal is a fast AR(1) process that
    weakly predicts the return of the period it is held over, so trading to it
    every day is costly. phi and beta were chosen so the example shows a book that
    is profitable before costs but not at a realistic taker cost."""
    rng = random.Random(20260102)
    assets = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    days, phi, beta, vol = 240, 0.3, 0.0003, 0.03
    signal = {a: rng.gauss(0.0, 1.0) for a in assets}
    periods = []
    for d in range(days):
        signal = {a: phi * signal[a] + (1 - phi * phi) ** 0.5 * rng.gauss(0.0, 1.0)
                  for a in assets}
        mean = sum(signal.values()) / len(assets)
        demeaned = {a: signal[a] - mean for a in assets}
        gross = sum(abs(v) for v in demeaned.values())
        weights = {a: round(v / gross, 6) for a, v in demeaned.items()}
        returns = {a: round(beta * signal[a] + rng.gauss(0.0, vol), 6) for a in assets}
        periods.append({"time": f"day-{d + 1:03d}", "weights": weights, "returns": returns})
    return {"periods_per_year": 365, "turnover_basis": "drifted",
            "cost_bps": [0, 2, 5, 10], "buffers": [0, 0.02, 0.05], "periods": periods}


def _day(d: int) -> str:
    from datetime import date, timedelta
    return (date(2023, 1, 1) + timedelta(days=d)).isoformat() + "T00:00:00Z"


def robustness_example() -> dict:
    """Three years of daily returns of a strategy whose edge sits mostly in one
    year, with mild positive autocorrelation, plus the same strategy run at six
    rebalance hours over the last year."""
    rng = random.Random(20260103)
    days = 1096                                    # 2023-01-01 .. 2025-12-31
    drift = {2023: 0.0001, 2024: 0.0030, 2025: 0.0002}
    btc, trail, prev, rows = [], [], 0.0, []
    for d in range(days):
        year = 2023 + (d >= 365) + (d >= 731)
        btc.append(rng.gauss(0.0008, 0.03))
        regime = "btc_up_30d" if sum(btc[-31:-1]) > 0 else "btc_down_30d"   # trailing, known at t
        r = drift[year] + 0.15 * prev + rng.gauss(0.0, 0.012)
        prev = r - drift[year]
        rows.append({"time": _day(d), "r": round(r, 6), "regime": regime})
    common = [rng.gauss(0.0012, 0.012) for _ in range(365)]
    offsets = {f"{h:02d}h": [round(c + rng.gauss(0.0, 0.006), 6) for c in common]
               for h in (0, 4, 8, 12, 16, 20)}
    return {"periods_per_year": 365, "max_lag": 10, "returns": rows,
            "offsets": offsets, "reported_offset": "08h"}


def beta_example() -> dict:
    """A dollar-neutral daily book over one year: long high-beta alts, short
    lower-beta alts, in a rising market. Leg P&L is per unit of equity."""
    rng = random.Random(20260104)
    rows = []
    for d in range(365):
        m = rng.gauss(0.002, 0.03)
        long_leg = 0.5 * (1.3 * m + 0.0004 + rng.gauss(0.0, 0.012))
        short_leg = -0.5 * (0.8 * m + rng.gauss(0.0, 0.012))
        rows.append({"time": _day(d + 731), "market": round(m, 6),
                     "long": round(long_leg, 6), "short": round(short_leg, 6),
                     "book": round(round(long_leg, 6) + round(short_leg, 6), 6)})
    return {"periods_per_year": 365, "nw_lag": 5, "rows": rows}


def audit_example() -> dict:
    """A universe check on a backtest built from today's listings, and hourly
    bars with an outage gap, a frozen feed and a bad print."""
    listings = {
        "AAA": {"listed": "2021-01-01T00:00:00Z", "delisted": None},
        "BBB": {"listed": "2021-01-01T00:00:00Z", "delisted": None},
        "CCC": {"listed": "2021-01-01T00:00:00Z", "delisted": None},
        "DDD": {"listed": "2024-09-15T00:00:00Z", "delisted": None},
        "EEE": {"listed": "2021-01-01T00:00:00Z", "delisted": "2024-07-01T00:00:00Z"},
        "FFF": {"listed": "2021-01-01T00:00:00Z", "delisted": "2024-11-20T00:00:00Z"},
    }
    trades = []
    plan = [("AAA", 40), ("BBB", 70), ("CCC", 110), ("DDD", 230), ("AAA", 260), ("BBB", 300),
            ("CCC", 330), ("DDD", 350), ("AAA", 200), ("DDD", 255)]
    pnls = [12.0, -3.5, 8.2, 15.4, -2.1, 6.3, 4.4, 9.8, -1.2, 7.7]
    from datetime import date, timedelta
    for i, ((asset, d), pnl) in enumerate(zip(plan, pnls)):
        day = date(2024, 1, 1) + timedelta(days=d)
        trades.append({"id": f"t{i + 1:02d}", "asset": asset,
                       "entry_time": f"{day.isoformat()}T08:00:00Z",
                       "exit_time": f"{(day + timedelta(days=1)).isoformat()}T08:00:00Z",
                       "pnl": pnl})
    rng = random.Random(20260105)
    bars, price = [], 100.0
    for h in range(48):
        if h in (14, 15, 16):                      # exchange outage: no bars at all
            continue
        if 30 <= h < 38:                           # frozen feed: same print repeated
            o = c = price
        else:
            o = price
            c = round(price * (1 + rng.gauss(0.0, 0.004)), 4)
        if h == 41:                                # bad print: one spike, then back
            c = round(price * 1.35, 4)
        hi, lo = max(o, c) * 1.001, min(o, c) * 0.999
        day, hour = divmod(h, 24)
        bars.append({"time": f"2025-03-{1 + day:02d}T{hour:02d}:00:00Z", "open": round(o, 4),
                     "high": round(hi, 4), "low": round(lo, 4), "close": c,
                     "volume": 0.0 if 30 <= h < 38 else round(rng.uniform(50, 150), 2)})
        price = c if h != 41 else o
    return {"universe": {"sample_start": "2024-01-01T00:00:00Z",
                         "sample_end": "2024-12-31T00:00:00Z",
                         "listings": listings, "trades": trades},
            "bars": {"bar_seconds": 3600, "stale_run": 6, "outlier_mad_k": 10,
                     "series": {"AAA": bars}}}


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    makers = {"pbo": pbo_example, "costs": costs_example, "robustness": robustness_example,
              "beta": beta_example, "audit": audit_example}
    if which not in makers:
        sys.exit("usage: generate.py " + "|".join(makers))
    json.dump(makers[which](), sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")
