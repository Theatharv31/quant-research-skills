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


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    makers = {"pbo": pbo_example, "costs": costs_example, "robustness": robustness_example,
              "beta": beta_example, "audit": audit_example, "rc": reality_check_example,
              "lw": sharpe_difference_example, "live": live_example, "decay": decay_example,
              "bars": bars_example, "series": series_example, "sampling": sampling_example,
              "labeling": labeling_example, "fracdiff": fracdiff_example}
    if which == "trades":
        sys.stdout.write(trades_csv() + "\n")
        sys.exit(0)
    if which not in makers:
        sys.exit("usage: generate.py trades|" + "|".join(makers))
    json.dump(makers[which](), sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")
