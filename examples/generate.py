#!/usr/bin/env python3
"""Regenerate the synthetic example inputs that are too large to write by hand.

    python3 -I examples/generate.py pbo   > examples/selection-bias-pbo.json
    python3 -I examples/generate.py costs > examples/cost-and-turnover.json
    python3 -I examples/generate.py robustness > examples/return-robustness.json
    python3 -I examples/generate.py beta  > examples/edge-attribution-book-beta.json
    python3 -I examples/generate.py audit > examples/universe-and-data-audit.json
    python3 -I examples/generate.py rc    > examples/selection-bias-reality-check.json
    python3 -I examples/generate.py lw    > examples/discovery-funnel-sharpe-difference.json
    python3 -I examples/generate.py live  > examples/live-vs-backtest.json
    python3 -I examples/generate.py decay > examples/signal-decay.json
    python3 -I examples/generate.py trades > examples/single-product-bars-trades.csv
    python3 -I examples/generate.py bars  > examples/single-product-bars.json
    python3 -I examples/generate.py series > examples/multi-product-series.json
    python3 -I examples/generate.py sampling > examples/bar-sampling-methods.json
    python3 -I examples/generate.py labeling > examples/labeling-methods.json
    python3 -I examples/generate.py fracdiff > examples/stationary-features.json
    python3 -I examples/generate.py ensemble > examples/ensemble-methods.json
    python3 -I examples/generate.py purged_cv > examples/purged-cross-validation.json
    python3 -I examples/generate.py importance > examples/feature-importance.json
    python3 -I examples/generate.py tuning > examples/hyperparameter-tuning.json
    python3 -I examples/generate.py bet_sizing > examples/bet-sizing.json
    python3 -I examples/generate.py pitfalls > examples/backtest-pitfalls.json
    python3 -I examples/generate.py otr > examples/backtest-on-synthetic-data.json
    python3 -I examples/generate.py stats > examples/backtest-statistics.json

Standard library only, fixed seeds. The committed JSON files are the reference
inputs; this script documents how they were made. The data is synthetic and
describes no real strategy or market.
"""

import json
import math
import random
import sys
from datetime import date, timedelta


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
    mkt, trail, prev, rows = [], [], 0.0, []
    for d in range(days):
        year = 2023 + (d >= 365) + (d >= 731)
        mkt.append(rng.gauss(0.0008, 0.03))
        regime = "mkt_up_30d" if sum(mkt[-31:-1]) > 0 else "mkt_down_30d"   # trailing, known at t
        r = drift[year] + 0.15 * prev + rng.gauss(0.0, 0.012)
        prev = r - drift[year]
        rows.append({"time": _day(d), "r": round(r, 6), "regime": regime})
    common = [rng.gauss(0.0012, 0.012) for _ in range(365)]
    offsets = {f"{h:02d}h": [round(c + rng.gauss(0.0, 0.006), 6) for c in common]
               for h in (0, 4, 8, 12, 16, 20)}
    return {"periods_per_year": 365, "max_lag": 10, "returns": rows,
            "offsets": offsets, "reported_offset": "08h"}


def beta_example() -> dict:
    """A dollar-neutral daily book over one year: long high-beta assets, short
    lower-beta assets, in a rising market. Leg P&L is per unit of equity."""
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


def reality_check_example() -> dict:
    """30 variants of a daily rule over 500 days against a benchmark basket.
    One variant (v07) has a true edge of 0.15% per day over the benchmark; the
    other 29 have none."""
    rng = random.Random(20260106)
    days = 500
    bench = [rng.gauss(0.0005, 0.02) for _ in range(days)]
    strategies = {}
    for k in range(30):
        edge = 0.0015 if k == 7 else 0.0
        strategies[f"v{k:02d}"] = [round(b + edge + rng.gauss(0.0, 0.01), 6) for b in bench]
    return {"reality_check": {"strategies": strategies,
                              "benchmark": [round(b, 6) for b in bench],
                              "n_boot": 2000, "mean_block": 10, "seed": 1, "alpha": 0.05}}


def sharpe_difference_example() -> dict:
    """A parent rule's daily book (b) and the same rule with an extra filter (a),
    one year. The filtered book is the parent scaled down plus a small extra edge
    and its own noise."""
    rng = random.Random(20260107)
    parent, rule = [], []
    for _ in range(365):
        p = 0.0008 + rng.gauss(0.0, 0.01)
        parent.append(round(p, 6))
        rule.append(round(0.8 * p + 0.0004 + rng.gauss(0.0, 0.005), 6))
    return {"sharpe_difference": {"a": rule, "b": parent, "nw_lag": 5}}


def live_example() -> dict:
    """120 decisions over a week on 6 assets. Slippage and the chance of a missed
    or partial fill both rise with signal strength (strong signals chase moves)."""
    from datetime import datetime, timedelta, timezone
    rng = random.Random(20260108)
    assets = {"AAA": 100.0, "BBB": 25.0, "CCC": 4.0, "DDD": 60.0, "EEE": 1.5, "FFF": 12.0}
    start = datetime(2025, 6, 2, tzinfo=timezone.utc)
    decisions, fills = [], []
    for i in range(120):
        asset = sorted(assets)[i % 6]
        t = start + timedelta(minutes=84 * i)
        strength = round(rng.expovariate(1.0), 3)
        side = "buy" if rng.random() < 0.5 else "sell"
        price = round(assets[asset] * (1 + rng.gauss(0.0, 0.01)), 4)
        qty = round(1000.0 / price, 3)
        did = f"d{i + 1:03d}"
        decisions.append({"id": did, "asset": asset, "side": side,
                          "time": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "price": price, "qty": qty,
                          "signal": strength, "pnl": round(4.0 * strength + rng.gauss(0.0, 3.0), 2)})
        if rng.random() < 0.03 + 0.06 * strength:
            continue                                            # missed
        slip_bps = 1.5 + 4.0 * strength + rng.gauss(0.0, 2.0)
        s = 1 if side == "buy" else -1
        fill_px = round(price * (1 + s * slip_bps / 10_000), 4)
        ratio = 1.0 if rng.random() > 0.1 * strength else round(rng.uniform(0.3, 0.9), 2)
        delay = timedelta(milliseconds=int(300 + rng.expovariate(1 / 700)))
        fills.append({"decision_id": did, "asset": asset, "side": side,
                      "time": (t + delay).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
                      "price": fill_px, "qty": round(qty * ratio, 3),
                      "fee": round(fill_px * qty * ratio * 0.00045, 4)})
    fills.append({"decision_id": "manual-1", "asset": "AAA", "side": "buy",
                  "time": "2025-06-04T10:00:00Z", "price": 101.0, "qty": 5.0, "fee": 0.23})
    return {"n_buckets": 5, "decisions": decisions, "fills": fills}


def decay_example() -> dict:
    """20 assets, 300 days. The signal is AR(1) with phi = 0.7 and each period's
    return loads on that period's signal, so the IC at delay d falls like 0.7^d:
    the true half-life is ln 2 / -ln 0.7 = 1.94 periods."""
    rng = random.Random(20260109)
    assets = [f"a{k:02d}" for k in range(20)]
    phi = 0.7
    state = {a: rng.gauss(0.0, 1.0) for a in assets}
    periods = []
    from datetime import date, timedelta
    for d in range(300):
        state = {a: phi * state[a] + (1 - phi * phi) ** 0.5 * rng.gauss(0.0, 1.0) for a in assets}
        rets = {a: round(0.003 * state[a] + rng.gauss(0.0, 0.03), 5) for a in assets}
        periods.append({"time": (date(2025, 1, 1) + timedelta(days=d)).isoformat() + "T00:00:00Z",
                        "signal": {a: round(v, 4) for a, v in state.items()}, "returns": rets})
    return {"max_delay": 5, "min_assets": 10, "nw_lag": 5, "periods": periods}


def _session_days(n_days: int):
    """Weekday session dates from Monday 2025-01-06; one day per week (Wednesday of
    week 3) is a holiday. Sessions run 13:30-20:00 UTC."""
    import datetime as dt
    d, out = dt.date(2025, 1, 6), []
    while len(out) < n_days:
        if d.weekday() < 5 and d != dt.date(2025, 1, 22):
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def trades_csv() -> str:
    """Trades of one product traded in sessions (Clark-style subordination).
    Each trade moves the log price by an iid amount whose sign is the trade's
    side (or not at all, 40% of trades), so returns per *trade* are iid normal-ish
    while activity varies by day (lognormal) and within the day (U-shape). Time
    bars therefore mix very different numbers of trades and should show fatter
    tails than tick, volume or dollar bars. On three days a 40-minute burst of
    one-sided buying (p = 0.85) is planted."""
    import calendar
    import math
    rng = random.Random(20260201)
    days = _session_days(25)
    bursts = {3: 10_800, 11: 4_200, 19: 16_200}         # day index -> seconds after open
    lines, logp = ["time,price,size"], math.log(100.0)
    for di, d in enumerate(days):
        open_s = calendar.timegm((d.year, d.month, d.day, 13, 30, 0))
        n = max(60, int(300 * math.exp(rng.gauss(0.0, 0.5))))
        times = sorted(rng.betavariate(0.6, 0.6) * 23_399 for _ in range(n))   # U-shaped intraday
        last = -1
        for x in times:
            s = int(x)
            if s <= last:
                s = last + 1
            if s >= 23_400:
                break
            last = s
            b0 = bursts.get(di)
            p_buy = 0.85 if b0 is not None and b0 <= s < b0 + 2_400 else 0.5
            side = 1 if rng.random() < p_buy else -1
            if rng.random() < 0.6:
                logp += side * abs(rng.gauss(0.0, 0.0006))
            size = max(1, int(math.exp(rng.gauss(3.0, 0.8))))
            lines.append(f"{open_s + s},{math.exp(logp):.2f},{size}")
    return "\n".join(lines)


def bars_example() -> dict:
    days = _session_days(25)
    breaks = [f"{d.isoformat()}T20:00:00Z" for d in days]
    return {
        "trades_csv": {"path": "examples/single-product-bars-trades.csv", "time_unit": "s"},
        "multiplier": 1, "breaks": breaks, "include_bars": False, "variance_subperiod": "week",
        "bars": [
            {"name": "time_30m", "type": "time", "seconds": 1800, "anchor": "2025-01-06T13:30:00Z"},
            {"name": "tick_25", "type": "tick", "threshold": 25},
            {"name": "volume_700", "type": "volume", "threshold": 700},
            {"name": "dollar_70k", "type": "dollar", "threshold": 70_000},
            {"name": "dollar_imbalance_ewma", "type": "dollar_imbalance", "initial_expected_ticks": 25,
             "warmup_ticks": 300, "ewma_span": 20, "expected_ticks_bounds": [5, 200]},
            {"name": "dollar_imbalance_fixed", "type": "dollar_imbalance", "initial_expected_ticks": 25,
             "warmup_ticks": 300, "ewma_span": 20, "expected_ticks": "fixed"},
            {"name": "tick_runs_ewma", "type": "tick_runs", "initial_expected_ticks": 25,
             "warmup_ticks": 300, "ewma_span": 20, "expected_ticks_bounds": [5, 200]},
            {"name": "tick_runs_fixed", "type": "tick_runs", "initial_expected_ticks": 25,
             "warmup_ticks": 300, "ewma_span": 20, "expected_ticks": "fixed"},
        ]}


def series_example() -> dict:
    """Three parts. (1) ETF trick: a long/short basket of three assets, one of
    them priced in a foreign currency (point_value = FX rate) and one paying a
    dividend, rebalanced every 21 bars. (2) A futures roll whose raw prices are
    a known continuous price plus a known basis per contract, so every roll
    creates a fake jump in the raw series. (3) PCA weights from returns with one
    common factor (betas 1.2, 1.0, 0.8, 0.5)."""
    import math
    rng = random.Random(20260202)
    n = 126
    px = {"AAA": 50.0, "BBB": 30.0, "CCC": 80.0}
    fx = 1.10
    rows = []
    for t in range(n):
        m = rng.gauss(0.0003, 0.01)
        fx *= math.exp(rng.gauss(0.0, 0.004))
        assets = {}
        for a, beta in (("AAA", 1.1), ("BBB", 0.9), ("CCC", 1.3)):
            o = px[a] * math.exp(rng.gauss(0.0, 0.003))
            px[a] = o * math.exp(beta * m + rng.gauss(0.0, 0.008))
            assets[a] = {"open": round(o, 4), "close": round(px[a], 4),
                         "volume": int(math.exp(rng.gauss(11.0, 0.3)))}
        assets["BBB"]["point_value"] = round(fx, 5)
        if t in (40, 103):
            assets["AAA"]["dividend"] = 0.45
        row = {"time": _day(t + 731), "assets": assets}
        if t % 21 == 0 and t < n - 1:
            row["weights"] = {"AAA": 0.5, "BBB": 0.3, "CCC": -0.2}
        rows.append(row)
    etf = {"initial_value": 1.0, "cost_per_dollar": {"AAA": 0.0005, "BBB": 0.0008, "CCC": 0.0005},
           "bars": rows}

    true_p, roll_rows = 4000.0, []
    basis = {"XYZ-2503": 0.0, "XYZ-2506": 30.0, "XYZ-2509": 62.0}   # contango: later contracts dearer
    for t in range(180):
        contract = "XYZ-2503" if t < 60 else ("XYZ-2506" if t < 120 else "XYZ-2509")
        o_true = true_p * math.exp(rng.gauss(0.0, 0.002))
        true_p = o_true * math.exp(rng.gauss(0.0002, 0.009))
        roll_rows.append({"time": _day(t + 731), "contract": contract,
                          "open": round(o_true + basis[contract], 2),
                          "close": round(true_p + basis[contract], 2),
                          "true_close": round(true_p, 2)})
    roll = {"bars": roll_rows, "match_end": True}

    betas = {"AAA": 1.2, "BBB": 1.0, "CCC": 0.8, "DDD": 0.5}
    rets = {a: [] for a in betas}
    for _ in range(250):
        f = rng.gauss(0.0, 0.01)
        for a, b in betas.items():
            rets[a].append(round(b * f + rng.gauss(0.0, 0.004), 6))
    pca = {"returns": rets, "risk_target": 0.01}
    return {"etf_trick": etf, "futures_roll": roll, "pca_weights": pca}


def sampling_example() -> dict:
    """1,500 hourly bar closes: a random walk (sd 0.2% per bar) with eight planted
    moves of 2.5% spread over 5 bars, at known bars."""
    import math
    rng = random.Random(20260203)
    planted = {150: 1, 320: -1, 505: 1, 690: -1, 840: 1, 1010: -1, 1200: 1, 1390: -1}
    logp, bars = math.log(100.0), []
    for t in range(1500):
        drift = 0.0
        for start, sign in planted.items():
            if start <= t < start + 5:
                drift = sign * 0.005
        logp += drift + rng.gauss(0.0, 0.002)
        h = t + 24 * 5
        bars.append({"end": f"2025-01-{1 + h // 24:02d}T{h % 24:02d}:00:00Z" if h < 24 * 31
                     else f"2025-02-{1 + (h - 744) // 24:02d}T{(h - 744) % 24:02d}:00:00Z" if h < 744 + 24 * 28
                     else f"2025-03-{1 + (h - 1416) // 24:02d}T{(h - 1416) % 24:02d}:00:00Z",
                     "close": round(math.exp(logp), 4)})
    return {"bars": bars, "field": "close", "transform": "log",
            "downsample": {"method": "linspace", "step": 10},
            "cusum": {"threshold": 0.015},
            "cusum_grid": [0.005, 0.01, 0.015, 0.02, 0.03],
            "planted_moves_start_index": sorted(planted)}


def labeling_example() -> dict:
    """2,400 hourly closes: sd 0.25% per bar for the first 1,200 bars, then 1% (four
    times calmer, then volatile). Every 20 bars from bar 200 an analyst ("analyst_a"
    or "analyst_b", at random) calls a side at random. The call is right with
    probability q = base + 0.3 * (conviction - 0.5), base 0.65 for analyst_a and
    0.45 for analyst_b, conviction uniform on [0, 1]. Over the next 10 bars the price
    drifts 0.5 sd per bar in the planted direction (the side if right, else the
    opposite). meta_probability is a stand-in for a meta-model trained elsewhere:
    q plus N(0, 0.05) noise, clipped to [0.02, 0.98]."""
    import math
    from datetime import datetime, timedelta, timezone
    rng = random.Random(20260204)
    n, t0 = 2400, datetime(2025, 1, 6, tzinfo=timezone.utc)
    calls = {}
    for e in range(200, n - 20, 20):
        side = rng.choice([-1, 1])
        group = rng.choice(["analyst_a", "analyst_b"])
        conviction = rng.random()
        q = (0.65 if group == "analyst_a" else 0.45) + 0.3 * (conviction - 0.5)
        right = rng.random() < q
        p = min(0.98, max(0.02, q + rng.gauss(0.0, 0.05)))
        calls[e] = {"side": side, "group": group, "q": q,
                    "planted_direction": side if right else -side, "meta_probability": round(p, 3)}
    logp, series, drift_until, drift = math.log(100.0), [], -1, 0.0
    for t in range(n):
        sd = 0.0025 if t < 1200 else 0.01
        step = drift * sd if t <= drift_until else 0.0
        logp += step + rng.gauss(0.0, sd)
        series.append({"time": (t0 + timedelta(hours=t)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                       "value": round(math.exp(logp), 4)})
        if t in calls:
            drift, drift_until = 0.5 * calls[t]["planted_direction"], t + 10
    events = [{"time": series[e]["time"], "side": c["side"], "group": c["group"],
               "meta_probability": c["meta_probability"],
               "planted_direction": c["planted_direction"]} for e, c in sorted(calls.items())]
    return {
        "series": series, "events": events, "entry": "event_bar",
        "volatility": {"return_lookback": {"bars": 10}, "span": 100, "min_returns": 100},
        "fixed_horizon": [{"horizon_bars": 10, "threshold": 0.02},
                          {"horizon_bars": 10, "threshold_target_multiple": 1.0}],
        "triple_barrier": [{"mode": "learn_side", "profit_taking": 1.0, "stop_loss": 1.0,
                            "vertical": {"bars": 10}},
                           {"mode": "meta", "profit_taking": 1.0, "stop_loss": 1.0,
                            "vertical": {"bars": 10},
                            "meta_thresholds": [0.5, 0.55, 0.6, 0.65, 0.7]}],
        "trend_scanning": {"horizons": [5, 20], "on": "log_price"},
    }


def fracdiff_example() -> dict:
    """1,500 session closes. Log price = random walk (sd 1% per session) + a hidden
    mean-reverting deviation (AR(1), coefficient 0.95, shock sd 0.5%). The random walk
    gives the series a unit root, so strictly it needs d = 1; the deviation is the
    memory a model would want to keep. d is chosen on the first 1,000 sessions.
    hidden_deviation is the true deviation, for checking only: the helper ignores it."""
    import math
    rng = random.Random(20260205)
    days = _session_days(1500)
    walk, dev, series = math.log(100.0), 0.0, []
    for day in days:
        walk += rng.gauss(0.0, 0.01)
        dev = 0.95 * dev + rng.gauss(0.0, 0.005)
        series.append({"time": f"{day.isoformat()}T20:00:00Z",
                       "value": round(math.exp(walk + dev), 4),
                       "hidden_deviation": round(dev, 6)})
    return {"series": series, "transform": "log", "method": "ffd", "threshold": 0.01,
            "search": {"until": f"{days[999].isoformat()}T20:00:00Z", "refine_step": 0.02},
            "include_series": False}


def _tree_fit(X, y, idx, rng, max_depth, min_leaf, n_feat, imp=None):
    """A small classification tree (Gini, binary 0/1 labels) grown on rows idx.
    Each split looks at n_feat features drawn at random, as a random forest does.
    Returns nested tuples: ("leaf", p1) or ("split", feature, threshold, left, right).
    If imp is a dict, each split adds its impurity decrease (in n * Gini units) to
    imp[feature]: the raw material of MDI."""
    ones = sum(y[i] for i in idx)
    n = len(idx)
    if max_depth == 0 or n < 2 * min_leaf or ones == 0 or ones == n:
        return ("leaf", ones / n)
    best = None
    feats = rng.sample(range(len(X[0])), n_feat)
    for f in feats:
        order = sorted(idx, key=lambda i: X[i][f])
        left1 = 0
        for pos in range(1, n):
            left1 += y[order[pos - 1]]
            if pos < min_leaf or n - pos < min_leaf:
                continue
            a, b = X[order[pos - 1]][f], X[order[pos]][f]
            if a == b:
                continue
            r1 = ones - left1
            gl = pos - left1 * left1 / pos
            gr = (n - pos) - r1 * r1 / (n - pos)
            score = gl + gr                      # n * weighted Gini impurity
            if best is None or score < best[0]:
                best = (score, f, (a + b) / 2, order[:pos], order[pos:])
    if best is None:
        return ("leaf", ones / n)
    score, f, thr, li, ri = best
    if imp is not None:
        imp[f] = imp.get(f, 0.0) + (n - ones * ones / n) - score
    return ("split", f, thr, _tree_fit(X, y, li, rng, max_depth - 1, min_leaf, n_feat, imp),
            _tree_fit(X, y, ri, rng, max_depth - 1, min_leaf, n_feat, imp))


def _tree_prob(node, x):
    while node[0] == "split":
        node = node[3] if x[node[1]] <= node[2] else node[4]
    return node[1]


def ensemble_example() -> dict:
    """Bagged classification trees on overlapping labels, with no signal to find.
    1,600 bars of a random walk (sd 1% per bar). At each bar from 60 on: four
    features (returns over 5, 20 and 60 bars, sd of the last 50 returns) and a
    label, 1 if the log return over the next 20 bars is positive. Each label spans
    21 bars, so neighbouring labels share most of their outcome. The target is
    unpredictable by construction: any accuracy above the base rate is an artefact.
    Training: the first 1,000 labels. 40 trees (depth 6, at least 5 rows per leaf,
    2 of 4 features per split), each on a bootstrap sample of full size, as a
    random forest. Out-of-bag accuracy as scikit-learn computes it; purged 5-fold CV
    of the same recipe (folds in time order, training labels that overlap the test
    fold removed); test: the labels starting after the last training label ends.
    Members' test probabilities go to the diagnostic."""
    import math
    rng = random.Random(20270101)
    n_bars, h = 1600, 20
    lp = [0.0]
    rets = []
    for _ in range(n_bars - 1):
        r = rng.gauss(0.0, 0.01)
        rets.append(r)
        lp.append(lp[-1] + r)
    X, y, t0 = [], [], []
    for t in range(60, n_bars - h):
        window = rets[t - 50:t]
        m = sum(window) / 50
        X.append([round(lp[t] - lp[t - 5], 8), round(lp[t] - lp[t - 20], 8),
                  round(math.sqrt(sum((v - m) ** 2 for v in window) / 49), 8), round(lp[t] - lp[t - 60], 8)])
        y.append(1 if lp[t + h] - lp[t] > 0 else 0)
        t0.append(t)
    n_train = 1000
    tr = list(range(n_train))
    te = [i for i in range(n_train, len(y)) if t0[i] > t0[n_train - 1] + h]
    # uniqueness (AFML 4.3-4.4): label i covers bars t0..t0+h inclusive
    conc = [0] * n_bars
    for i in tr:
        for b in range(t0[i], t0[i] + h + 1):
            conc[b] += 1
    uniq = [sum(1.0 / conc[b] for b in range(t0[i], t0[i] + h + 1)) / (h + 1) for i in tr]

    def fit_forest(rows, n_trees, seed):
        r = random.Random(seed)
        trees, oob = [], []
        for _ in range(n_trees):
            draw = [rows[r.randrange(len(rows))] for _ in range(len(rows))]
            inbag = set(draw)
            trees.append(_tree_fit(X, y, draw, r, 6, 5, 2))
            oob.append([i for i in rows if i not in inbag])
        return trees, oob

    trees, oob = fit_forest(tr, 40, 1)
    sums, counts = {}, {}
    for tree, rows in zip(trees, oob):
        for i in rows:
            sums[i] = sums.get(i, 0.0) + _tree_prob(tree, X[i])
            counts[i] = counts.get(i, 0) + 1
    oob_acc = sum(1 for i in sums if (sums[i] / counts[i] >= 0.5) == (y[i] == 1)) / len(sums)
    cv = []
    for k in range(5):
        fold = tr[k * 200:(k + 1) * 200]
        lo, hi = t0[fold[0]], t0[fold[-1]] + h
        train = [i for i in tr if t0[i] + h < lo or t0[i] > hi]
        ftrees, _ = fit_forest(train, 40, 100 + k)
        hits = sum(1 for i in fold
                   if (sum(_tree_prob(t, X[i]) for t in ftrees) / len(ftrees) >= 0.5) == (y[i] == 1))
        cv.append(round(hits / len(fold), 6))
    members = [[round(_tree_prob(t, X[i]), 6) for i in te] for t in trees]
    return {"plan": {"samples": {"uniqueness": round(sum(uniq) / len(uniq), 6), "n_observations": n_train}},
            "diagnose": {"kind": "probability", "members": members, "y": [y[i] for i in te],
                         "oob_score": round(oob_acc, 6), "cv_scores": cv}}


def purged_cv_example() -> dict:
    """Event-sampled labels on 6,000 hourly bars of a random walk (sd 0.5% per bar).
    An event fires when the cumulative log return since the last event reaches
    +-1% (a symmetric CUSUM filter). Each label runs from its event to the first
    touch of +-1.5% or 48 bars, whichever comes first, so spans vary and overlap.
    The audit section holds two split schemes a researcher might try first:
    shuffled 5-fold (random.shuffle, seed below) and plain contiguous 5-fold."""
    from datetime import datetime, timedelta, timezone
    rng = random.Random(20270102)
    n, t0 = 6000, datetime(2025, 1, 6, tzinfo=timezone.utc)
    logp = [0.0]
    for _ in range(n - 1):
        logp.append(logp[-1] + rng.gauss(0.0, 0.005))
    events, acc = [], 0.0
    for t in range(1, n):
        acc += logp[t] - logp[t - 1]
        if abs(acc) >= 0.01:
            events.append(t)
            acc = 0.0
    ends = []
    for e in events:
        end = min(e + 48, n - 1)
        for t in range(e + 1, end + 1):
            if abs(logp[t] - logp[e]) >= 0.015:
                end = t
                break
        ends.append(end)

    def ts(i):
        return (t0 + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M:%SZ")

    m = len(events)
    order = list(range(m))
    rng.shuffle(order)
    size = [m // 5 + (1 if i < m % 5 else 0) for i in range(5)]
    shuffled, lo = [], 0
    for sz in size:
        test = sorted(order[lo:lo + sz])
        lo += sz
        tset = set(test)
        shuffled.append({"train": [i for i in range(m) if i not in tset], "test": test})
    plain, lo = [], 0
    for sz in size:
        test = list(range(lo, lo + sz))
        plain.append({"train": [i for i in range(m) if i < lo or i >= lo + sz], "test": test})
        lo += sz
    return {"labels": {"start": [ts(e) for e in events], "end": [ts(x) for x in ends]},
            "split": {"scheme": "kfold", "n_splits": 5, "embargo": {"duration": 48 * 3600}},
            "audit": {"splits": shuffled + plain}}


def feature_importance_example() -> dict:
    """1,500 independent observations (labels don't overlap, so contiguous folds need
    no purging) and six features, all N(0, 1):
    - ret_5 carries a main effect; ret_10 is a near-copy of it (correlation 0.95);
    - vol_ratio and spread_z matter only together: the label depends on the product
      of their signs (a joint effect, invisible to each alone);
    - probe_1 and probe_2 are random columns added on purpose as a bar to beat.
    Label: 1 if 0.7 * ret_5 + 0.7 * sign(vol_ratio) * sign(spread_z) + N(0, 1) > 0.
    The names are only labels; the data is synthetic.
    Model: 25 bagged trees (depth 5, at least 10 rows per leaf, one random feature per
    split, as the book's max_features=1). 5 contiguous folds. MDA: accuracy before and
    after permuting each feature's test values. SFI: the same model on each feature
    alone. Baseline: the training fold's majority class, scored on the test fold.
    MDI: per-tree impurity decrease shares from a fit on all observations."""
    rng = random.Random(20270103)
    n = 1500
    names = ["ret_5", "ret_10", "vol_ratio", "spread_z", "probe_1", "probe_2"]
    X, y = [], []
    for _ in range(n):
        r5 = rng.gauss(0.0, 1.0)
        r10 = 0.95 * r5 + (1 - 0.95 ** 2) ** 0.5 * rng.gauss(0.0, 1.0)
        vr, sz = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
        joint = (1 if vr > 0 else -1) * (1 if sz > 0 else -1)
        X.append([round(v, 6) for v in (r5, r10, vr, sz, rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0))])
        y.append(1 if 0.7 * r5 + 0.7 * joint + rng.gauss(0.0, 1.0) > 0 else 0)

    def forest(rows, cols, seed, with_imp=False):
        r = random.Random(seed)
        Xs = [[X[i][c] for c in cols] for i in range(n)]
        trees, imps = [], []
        for _ in range(25):
            draw = [rows[r.randrange(len(rows))] for _ in range(len(rows))]
            imp = {} if with_imp else None
            trees.append(_tree_fit(Xs, y, draw, r, 5, 10, 1, imp))
            imps.append(imp)
        return trees, Xs, imps

    def accuracy(trees, rows, Xs):
        return sum(1 for i in rows if (sum(_tree_prob(t, Xs[i]) for t in trees) / len(trees) >= 0.5)
                   == (y[i] == 1)) / len(rows)

    folds = [list(range(k * 300, (k + 1) * 300)) for k in range(5)]
    base, permuted, sfi, baseline = [], [], [], []
    for k, te in enumerate(folds):
        tr = [i for i in range(n) if i < te[0] or i > te[-1]]
        majority = 1 if 2 * sum(y[i] for i in tr) >= len(tr) else 0
        baseline.append(sum(1 for i in te if y[i] == majority) / len(te))
        trees, Xs, _ = forest(tr, range(6), 100 + k)
        base.append(round(accuracy(trees, te, Xs), 6))
        row = []
        for j in range(6):
            col = [Xs[i][j] for i in te]
            rng.shuffle(col)
            Xp = [r[:] for r in Xs]
            for i, v in zip(te, col):
                Xp[i][j] = v
            row.append(round(accuracy(trees, te, Xp), 6))
        permuted.append(row)
        srow = []
        for j in range(6):
            t1, X1, _ = forest(tr, [j], 200 + 10 * k + j)
            srow.append(round(accuracy(t1, te, X1), 6))
        sfi.append(srow)
    trees, _, imps = forest(list(range(n)), range(6), 7, with_imp=True)
    per_tree = []
    for imp in imps:
        tot = sum(imp.values())
        per_tree.append([round(imp.get(j, 0.0) / tot, 6) for j in range(6)])
    bl = round(sum(baseline) / len(baseline), 6)
    return {"features": names, "probes": ["probe_1", "probe_2"],
            "mdi": {"per_tree": per_tree},
            "mda": {"scoring": "accuracy", "base": base, "permuted": permuted, "baseline": bl},
            "sfi": {"scoring": "accuracy", "scores": sfi, "baseline": bl},
            "pca": {"X": X, "variance_threshold": 0.95},
            "clusters": {"min_abs_corr": 0.7}}


def tuning_example() -> dict:
    """1,200 independent observations, six features, all N(0, 1). The label is the
    sign of a return: 1 if 0.8 * x1 - 0.6 * x2 + 0.5 * x1 * x3 + N(0, 1) > 0; the
    return's size is exponential with mean 1 and is the observation's weight (as in
    AFML ch. 4, weights from absolute returns). x4..x6 are noise. The data is synthetic.
    Five configurations of 15 bagged trees (one random feature per split), from
    shallow to fully grown; out-of-fold probabilities from 5 contiguous folds (no
    label overlap, so no purging is needed)."""
    rng = random.Random(20270104)
    n = 1200
    X, y, w = [], [], []
    for _ in range(n):
        x = [rng.gauss(0.0, 1.0) for _ in range(6)]
        up = 0.8 * x[0] - 0.6 * x[1] + 0.5 * x[0] * x[2] + rng.gauss(0.0, 1.0) > 0
        X.append([round(v, 6) for v in x])
        y.append(1 if up else 0)
        w.append(round(rng.expovariate(1.0), 6))
    grid = [("depth=2, leaf=50", 2, 50), ("depth=4, leaf=20", 4, 20), ("depth=6, leaf=5", 6, 5),
            ("depth=10, leaf=2", 10, 2), ("depth=16, leaf=1", 16, 1)]
    folds = [k * n // 5 for k in range(6)]
    fold_of = [min(i * 5 // n, 4) for i in range(n)]
    configs = []
    for ci, (name, depth, leaf) in enumerate(grid):
        p = [0.0] * n
        for k in range(5):
            te = range(folds[k], folds[k + 1])
            tr = [i for i in range(n) if i < folds[k] or i >= folds[k + 1]]
            r = random.Random(1000 * ci + k)
            trees = [_tree_fit(X, y, [tr[r.randrange(len(tr))] for _ in range(len(tr))], r, depth, leaf, 1)
                     for _ in range(15)]
            for i in te:
                p[i] = round(sum(_tree_prob(t, X[i]) for t in trees) / len(trees), 6)
        configs.append({"name": name, "params": {"max_depth": depth, "min_samples_leaf": leaf,
                                                 "n_estimators": 15, "max_features": 1}, "p": p})
    return {"scores": {"labels": y, "folds": fold_of, "weights": w, "bets": "probability",
                       "configs": configs},
            "sample": {"space": {"max_depth": {"int_uniform": [2, 16]},
                                 "min_samples_leaf": {"int_log_uniform": [1, 200]},
                                 "max_features": {"choice": [1, "sqrt", None]}},
                       "n": 20, "seed": 7, "folds": 5}}


def bet_sizing_example() -> dict:
    """A primary model issues 240 long or short signals over 3,000 bars; each has a
    holding period of 5 to 40 bars (t0 to t1, the first barrier touched). A
    meta-labelling model gives each signal a probability of being right, in [0.5, 0.95].
    The data is synthetic. Sections: sizes from the probabilities (meta-labelling, with
    the primary side) and Kelly for comparison; the same sizes averaged over the bets
    still active and discretised in steps of 0.1; sizes from concurrency alone (budget
    and mixture); and the book's dynamic-position example (AFML Snippet 10.4), short side."""
    rng = random.Random(20270105)
    t0s = sorted(rng.sample(range(0, 2950), 240))
    bets, p, side = [], [], []
    for t0 in t0s:
        t1 = t0 + rng.randint(5, 40)
        s = 1 if rng.random() < 0.55 else -1
        prob = round(0.5 + 0.45 * rng.random() ** 1.8, 4)
        bets.append((t0, t1, s))
        p.append(prob)
        side.append(s)
    z = [(q - 0.5) / (q * (1 - q)) ** 0.5 for q in p]
    size = [round(s_ * (2 * (0.5 * (1 + math.erf(v / 2 ** 0.5))) - 1), 6) for s_, v in zip(side, z)]
    return {"probability": {"p": p, "pred": [1] * len(p), "side": side,
                            "kelly": {"payoff_ratio": 1.0, "fraction": 0.5}},
            "active": {"bets": [{"t0": a, "t1": b, "size": m} for (a, b, _), m in zip(bets, size)], "step": 0.1},
            "concurrency": {"bets": [{"t0": a, "t1": b, "side": s_} for a, b, s_ in bets]},
            "dynamic": {"forecast": 85, "price": 100, "max_position": 100, "position": 0,
                        "calibration": {"divergence": 10, "size": 0.95}}}


def backtest_pitfalls_example() -> dict:
    """A researcher ran 48 backtests of a trend rule over 5 years of daily returns
    (1,260 days) on 12 instruments, changing the rule after most of them, and kept the
    best one. The data is synthetic: every variant is noise, and the kept one is the best
    only because of a few large up days (5% each, added until its Sharpe ratio beats
    all the others). Sections: the review answers, the trial log (Sharpe ratios
    per day), and the selected variant's daily returns, overall and by instrument."""
    rng = random.Random(20270111)
    n_days = 1260
    insts = [f"I{k:02d}" for k in range(1, 13)]
    log = []
    for k in range(48):
        log.append({"id": f"v{k + 1:02d}", "sharpe": round(rng.gauss(0.0, 1 / math.sqrt(n_days)), 6),
                    "n_obs": n_days, "after_result": k > 0 and rng.random() < 0.7,
                    "instrument": insts[k % 12]})
    sel = log[30]
    target = max(e["sharpe"] for e in log if e is not sel) + 0.002
    rets = [rng.gauss(0.0, 0.01) for _ in range(n_days)]
    days = rng.sample(range(n_days), 60)

    def sharpe(xs):
        mu = sum(xs) / len(xs)
        return mu / math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))

    while sharpe([round(x, 6) for x in rets]) <= target:
        rets[days.pop()] += 0.05
    rets = [round(x, 6) for x in rets]
    m = sum(rets) / n_days
    m2 = sum((x - m) ** 2 for x in rets) / n_days
    m3 = sum((x - m) ** 3 for x in rets) / n_days
    m4 = sum((x - m) ** 4 for x in rets) / n_days
    sd = math.sqrt(sum((x - m) ** 2 for x in rets) / (n_days - 1))
    sel.update({"sharpe": round(m / sd, 6), "skew": round(m3 / m2 ** 1.5, 4),
                "kurtosis": round(m4 / m2 ** 2, 4)})
    by_inst = {i: [round(rng.gauss(0.0, 0.01), 6) for _ in range(n_days)] for i in insts}
    by_inst[sel["instrument"]] = rets
    answers = {"universe_point_in_time": True, "data_timestamped_when_public": True,
               "executable_prices": None, "hypothesis_before_backtest": False,
               "mechanism_not_just_correlation": None, "test_data_untouched": True,
               "costs_modelled": True, "pnl_not_from_few_outliers": None,
               "shorting_costs_modelled": None, "funding_costs_modelled": False,
               "standard_performance_metrics": True, "risk_metrics_reported": False,
               "period_representative": None, "universe_wide_model": False,
               "bagging_checked": None, "research_done_before_backtest": False,
               "all_trials_recorded": True, "scenarios_tested": False,
               "no_changes_after_backtest": False, "selected_by_pbo_not_single_path": False}
    return {"review": {"answers": answers},
            "trials": {"log": log, "selected": sel["id"]},
            "pnl": {"returns": rets, "by_instrument": by_inst}}


def synthetic_backtest_example() -> dict:
    """A spread that reverts to a forecast level. 25 past opportunities, each 60 steps
    from its entry price, with the forecast the strategy gave at entry; the process is a
    discrete Ornstein-Uhlenbeck process with a half-life of 8 steps and sigma 0.4. The
    data is synthetic. Sections: fit (AFML 13.5.1, step 1) on the 25 opportunities, and
    rules for a new long position entered at 100 with a forecast of 102, using the
    fitted phi and sigma (rounded), with a profit target of 3 sigma (step 5b) and a
    maximum stop-loss of 4 sigma (step 5c)."""
    rng = random.Random(20270113)
    phi, sigma = 2 ** (-1 / 8), 0.4
    opps = []
    for _ in range(25):
        e0 = round(rng.uniform(95, 105), 2)
        p = round(e0 - rng.uniform(3, 7) * sigma * (1 if rng.random() < 0.5 else -1), 4)
        prices = [p]
        for _t in range(60):
            p = e0 + phi * (p - e0) + sigma * rng.gauss(0.0, 1.0)
            prices.append(round(p, 4))
        opps.append({"prices": prices, "forecast": e0})
    xs, ys = [], []
    for o in opps:
        e0, pr = o["forecast"], o["prices"]
        xs += [v - e0 for v in pr[:-1]]
        ys += [v - e0 for v in pr[1:]]
    phi_hat = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
    res = [y - phi_hat * x for x, y in zip(xs, ys)]
    m = sum(res) / len(res)
    sigma_hat = math.sqrt(sum((e - m) ** 2 for e in res) / (len(res) - 1))
    return {"fit": {"opportunities": opps},
            "rules": {"phi": round(phi_hat, 4), "sigma": round(sigma_hat, 4), "forecast": 102.0,
                      "entry": 100.0, "side": 1, "max_holding": 60, "n_paths": 20000, "seed": 7,
                      "profit_target": 3.0, "max_stop_loss": 4.0}}


def backtest_statistics_example() -> dict:
    """One strategy's backtest, in the sections of AFML ch. 14. Synthetic data.
    The strategy buys one product after a 3% fall over 5 days and holds it for
    3 to 8 days. The price partly reverts after falls, but has rare gaps down.
    3 years of business days on
    capital of 1,000,000; costs 0.01 per unit traded plus slippage of 1.5 bp of
    the dollars traded. It is the best of 40 variants tried (variance of their
    daily Sharpe ratios 0.0004). Returns, bets and execution all come from the
    same positions. A meta-labeling overlay decided which of 300 signals to take;
    the book holds 6 assets for the attribution example, and had one outside
    deposit. Sections: positions, returns, bets, execution, classification,
    attribution, twrr."""
    rng = random.Random(20270114)
    days = []
    d = date(2023, 1, 2)
    while len(days) < 756:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    times = [x.isoformat() for x in days]
    px, x, level = [], 0.0, math.log(100.0)
    for _ in days:
        level += rng.gauss(0.0002, 0.004)
        x = 0.75 * x + rng.gauss(0.0, 0.012)
        if rng.random() < 0.01:
            level -= rng.uniform(0.04, 0.08)
        px.append(round(math.exp(level + x), 4))
    pos, held, left = [], 0, 0
    for i in range(len(days)):
        if left > 0:
            left -= 1
            if left == 0:
                held = 0
        elif i >= 5 and px[i] < px[i - 5] * 0.97:
            held, left = rng.choice([4000, 6000, 8000]), rng.randint(3, 8)
        pos.append(held)
    cap, cpu, slip_bp = 1_000_000.0, 0.01, 1.5
    pnl = [0.0] * len(days)
    traded = 0.0
    fees = 0.0
    for i in range(1, len(days)):
        dq = abs(pos[i] - pos[i - 1])
        traded += dq * px[i]
        fees += cpu * dq
        pnl[i] = pos[i - 1] * (px[i] - px[i - 1]) - cpu * dq - slip_bp * 1e-4 * dq * px[i]
    slippage = slip_bp * 1e-4 * traded
    # book value grows with the P&L: returns on the start-of-day value
    rets, value = [], cap
    for i in range(len(days)):
        rets.append(round(pnl[i] / value, 8))
        value += pnl[i]
    under = [0.0] + [round(px[i] / px[i - 1] - 1, 8) for i in range(1, len(days))]
    bet_r, bet_t, acc, holding = [], [], 0.0, False
    for i in range(1, len(days)):
        acc += pnl[i]
        holding = holding or pos[i - 1] != 0
        if (pos[i] == 0 and pos[i - 1] != 0) or i == len(days) - 1:
            if holding:
                bet_r.append(round(acc / cap, 8))
                bet_t.append(times[i])
            acc, holding = 0.0, False
    # meta-labeling: 300 signals, 35% profitable; the overlay's probability
    y_true, y_pred, prob = [], [], []
    for _ in range(300):
        y = 1 if rng.random() < 0.35 else 0
        pr = min(max(rng.gauss(0.5 if y else 0.33, 0.15), 0.01), 0.99)
        y_true.append(y)
        prob.append(round(pr, 3))
        y_pred.append(1 if pr > 0.5 else 0)
    # attribution: 6 assets, 24 months, two risk classes
    assets = ["a1", "a2", "a3", "a4", "a5", "a6"]
    sector = {"a1": "rates", "a2": "rates", "a3": "credit", "a4": "credit", "a5": "credit", "a6": "equity"}
    liq = {a: ["high" if (rng.random() < 0.7 if a in ("a1", "a3", "a6") else rng.random() < 0.3) else "low"
               for _ in range(24)] for a in assets}
    edge = {"rates": 0.002, "credit": 0.0, "equity": -0.001}
    ar, wt, uw = {}, {}, {}
    raw_w = {a: [rng.uniform(0.5, 1.5) for _ in range(24)] for a in assets}
    raw_u = {a: [rng.uniform(0.5, 1.5) for _ in range(24)] for a in assets}
    for a in assets:
        ar[a] = [round(rng.gauss(0.005 + edge[sector[a]] * (1 if raw_w[a][t] > 1 else -1), 0.02), 5)
                 for t in range(24)]
    for t in range(24):
        sw = sum(raw_w[a][t] for a in assets)
        su = sum(raw_u[a][t] for a in assets)
        for a in assets:
            wt.setdefault(a, []).append(round(raw_w[a][t] / sw, 5))
            uw.setdefault(a, []).append(round(raw_u[a][t] / su, 5))
    # valuations at month ends and at one large deposit
    vals, v = [], 1_000_000.0
    month_ends = [x for i, x in enumerate(days) if i + 1 == len(days) or days[i + 1].month != x.month]
    dep_at = month_ends[17]
    for x in month_ends:
        v *= 1 + rng.gauss(0.012, 0.025)
        vals.append({"time": x.isoformat(), "value": round(v, 2),
                     "flow": 500000.0 if x == dep_at else 0.0})
        if x == dep_at:
            v += 500000.0
    vals.insert(0, {"time": "2022-12-30", "value": 1_000_000.0, "flow": 0.0})
    return {"positions": {"times": times, "positions": pos, "prices": px, "capital": cap,
                          "cost_per_unit": cpu},
            "returns": {"returns": rets, "times": times, "periods_per_year": 252, "underlying": under,
                        "n_trials": 40, "sr_variance": 0.0004},
            "bets": {"returns": bet_r, "times": bet_t},
            "execution": {"fees": round(fees, 2), "slippage": round(slippage, 2), "traded": round(traded, 2),
                          "pnl": round(sum(pnl), 2), "capital": cap},
            "classification": {"y_true": y_true, "y_pred": y_pred, "prob": prob},
            "attribution": {"returns": ar, "weights": wt, "universe_weights": uw,
                            "classes": {"sector": sector, "liquidity": liq}, "periods_per_year": 12},
            "twrr": {"valuations": vals}}


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    makers = {"pbo": pbo_example, "costs": costs_example, "robustness": robustness_example,
              "beta": beta_example, "audit": audit_example, "rc": reality_check_example,
              "lw": sharpe_difference_example, "live": live_example, "decay": decay_example,
              "bars": bars_example, "series": series_example, "sampling": sampling_example,
              "labeling": labeling_example, "fracdiff": fracdiff_example,
              "ensemble": ensemble_example, "purged_cv": purged_cv_example,
              "importance": feature_importance_example,
              "tuning": tuning_example,
              "bet_sizing": bet_sizing_example,
              "pitfalls": backtest_pitfalls_example,
              "otr": synthetic_backtest_example,
              "stats": backtest_statistics_example}
    if which == "trades":
        sys.stdout.write(trades_csv() + "\n")
        sys.exit(0)
    if which not in makers:
        sys.exit("usage: generate.py trades|" + "|".join(makers))
    json.dump(makers[which](), sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")
