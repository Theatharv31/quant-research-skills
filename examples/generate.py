#!/usr/bin/env python3
"""Regenerate the synthetic example inputs that are too large to write by hand.

    python3 -I examples/generate.py pbo   > examples/selection-bias-pbo.json
    python3 -I examples/generate.py costs > examples/cost-and-turnover.json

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


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    makers = {"pbo": pbo_example, "costs": costs_example}
    if which not in makers:
        sys.exit("usage: generate.py pbo|costs")
    json.dump(makers[which](), sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")
