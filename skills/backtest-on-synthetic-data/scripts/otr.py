#!/usr/bin/env python3
"""Optimal trading rules on synthetic data (AFML ch. 13): fit a discrete
Ornstein-Uhlenbeck process, simulate paths from it, and score a mesh of
profit-taking and stop-loss pairs by their Sharpe ratio.

Reads one JSON object on stdin and writes one JSON object on stdout.
Standard library only. Sections (all optional, at least one required):

"fit": {"opportunities": [{"prices": [...], "forecast": 105.0}, ...]}
    Step 1 (13.5.1). Each opportunity is a price series in time order that
    starts at its entry price P_0, with its forecast E_0[P_T] (the level the
    price is expected to converge to). The model is
        P_t = E0 + phi * (P_{t-1} - E0) + xi_t          (13.5)
    Stacking all opportunities, X = P_{t-1} - E0, Y = P_t, Z = E0 (13.6):
        phi   = sum(X * (Y - Z)) / sum(X^2)   (least squares, no intercept)
        sigma = sqrt(var(Y - Z - phi X))      (n - 1 denominator)
    Also reported: phi_book = cov[Y, X] / cov[X, X], the book's (13.7) as
    printed. It equals phi when X has mean zero; when forecasts differ across
    opportunities or X has a non-zero mean, the two differ.
    If an opportunity's "forecast" is null, E0 is estimated from that series
    alone by the regression P_t = a + b P_{t-1} (E0 = a / (1 - b)); this is
    not in the book. Half-life: tau = -ln 2 / ln phi, for 0 < phi < 1.

"rules": {"phi": 0.933 | "half_life": 10, "sigma": 1.0, "forecast": 5.0,
          "entry": 0.0, "side": 1, "max_holding": 100,
          "profit_taking": [0.5, 1.0, ...], "stop_loss": [0.5, 1.0, ...],
          "n_paths": 10000, "seed": 1,
          "profit_target": 3.0, "max_stop_loss": 4.0}
    Steps 2-5. Paths follow (13.2): P_t = (1 - phi) E0 + phi P_{t-1} + sigma e_t,
    e_t ~ N(0, 1), P_0 = entry. P&L per unit: pi_t = side * (P_t - P_0).
    Thresholds are in multiples of sigma (the book's mesh is sigma/2 ... 10 sigma;
    default 0.5, 1.0, ..., 10.0 for both, 20 x 20). A path exits at the first
    t with pi_t >= pt * sigma or pi_t <= -sl * sigma, or at t = max_holding;
    the exit value is pi_t at that step (not the barrier). For each node:
    mean, sd (n - 1), Sharpe ratio = mean / sd (per trade, not annualised),
    its standard error sqrt((1 - g3 SR + (g4 - 1)/4 SR^2) / n) with g3, g4 the
    sample skewness and (non-excess) kurtosis of the exits, the mean holding
    period and the share of exits at each barrier.
    5a: the node with the highest Sharpe ratio, and every node within two of
    its standard errors ("near_optimal"). 5b: with "profit_target" (a value
    on the profit_taking list), the best stop-loss for it. 5c: with
    "max_stop_loss", the best node whose stop-loss is at most that.
    Random numbers come from Python's random.Random(seed): the same seed gives
    the same paths.
"""

from __future__ import annotations

import json
import math
import random
import sys

MAX_SERIES_OBS = 1_000_000
MAX_NODES = 2_500
MAX_WORK = 60_000_000          # n_paths * (max_holding + nodes)
DEFAULT_GRID = [0.5 * k for k in range(1, 21)]


class InputError(ValueError):
    """Bad input; reported as {"error"} on stderr with exit code 2."""


def _refuse_unknown(obj, allowed, where):
    if not isinstance(obj, dict):
        raise InputError(f"{where}: must be an object")
    extra = sorted(set(obj) - set(allowed))
    if extra:
        raise InputError(f"{where}: unknown key(s) {extra}; allowed: {sorted(allowed)}")


def _num(v, field):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise InputError(f"{field} must be a number")
    if not math.isfinite(v):
        raise InputError(f"{field} must be finite")
    return float(v)


def _int(v, field, lo, hi):
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise InputError(f"{field} must be an integer from {lo} to {hi}")
    return v


def _r(x, d=6):
    return None if x is None else round(x, d)


def half_life(phi):
    return -math.log(2.0) / math.log(phi) if 0.0 < phi < 1.0 else None


# ---------------------------------------------------------------- fit

def _ar1_level(prices):
    """E0 from P_t = a + b P_{t-1}: a / (1 - b)."""
    x, y = prices[:-1], prices[1:]
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((u - mx) ** 2 for u in x)
    if sxx == 0:
        raise InputError("fit: a series with constant prices has no level to estimate")
    b = sum((u - mx) * (v - my) for u, v in zip(x, y)) / sxx
    if b >= 1.0:
        return None, b
    return (my - b * mx) / (1.0 - b), b


def run_fit(sec, warnings):
    _refuse_unknown(sec, {"opportunities"}, "fit")
    opps = sec.get("opportunities")
    if not isinstance(opps, list) or not opps:
        raise InputError("fit.opportunities must be a non-empty list")
    X, Y, Z, est = [], [], [], []
    total = 0
    for i, o in enumerate(opps):
        w = f"fit.opportunities[{i}]"
        _refuse_unknown(o, {"prices", "forecast"}, w)
        pr = o.get("prices")
        if not isinstance(pr, list) or len(pr) < 3:
            raise InputError(f"{w}.prices needs at least 3 prices")
        pr = [_num(v, f"{w}.prices[{j}]") for j, v in enumerate(pr)]
        total += len(pr)
        if total > MAX_SERIES_OBS:
            raise InputError(f"fit: more than {MAX_SERIES_OBS} prices in all")
        if o.get("forecast") is None:
            e0, b = _ar1_level(pr)
            if e0 is None:
                raise InputError(f"{w}: no forecast given and the series does not mean-revert "
                                 f"(slope {b:.4f} >= 1), so no level can be estimated")
            est.append({"opportunity": i, "forecast": _r(e0), "slope": _r(b)})
        else:
            e0 = _num(o["forecast"], f"{w}.forecast")
        for t in range(1, len(pr)):
            X.append(pr[t - 1] - e0)
            Y.append(pr[t])
            Z.append(e0)
    n = len(X)
    sxx = sum(x * x for x in X)
    if sxx == 0:
        raise InputError("fit: every price equals its forecast; phi is not defined")
    phi = sum(x * (y - z) for x, y, z in zip(X, Y, Z)) / sxx
    resid = [y - z - phi * x for x, y, z in zip(X, Y, Z)]
    mr = sum(resid) / n
    sigma = math.sqrt(sum((e - mr) ** 2 for e in resid) / (n - 1))
    mx, my = sum(X) / n, sum(Y) / n
    cxx = sum((x - mx) ** 2 for x in X)
    phi_book = (sum((x - mx) * (y - my) for x, y in zip(X, Y)) / cxx) if cxx > 0 else None
    out = {"n_transitions": n, "n_opportunities": len(opps), "phi": _r(phi, 8),
           "sigma": _r(sigma, 8), "half_life": _r(half_life(phi)),
           "phi_book": _r(phi_book, 8), "estimated_forecasts": est}
    if not 0.0 < phi < 1.0:
        warnings.append(f"phi = {phi:.4f} is outside (0, 1): the fitted process does not revert "
                        "smoothly to the forecast, and the half-life is not defined.")
    elif half_life(phi) > 100:
        warnings.append(f"The half-life ({half_life(phi):.1f} steps) is long: the process is close "
                        "to a random walk, and the Sharpe ratio surface will be nearly flat (13.6.1).")
    if phi_book is not None and abs(phi_book - phi) > 0.01:
        warnings.append(f"The book's printed estimator (13.7) gives phi = {phi_book:.4f}, not {phi:.4f}: "
                        "it fits an intercept that (13.5) does not have, and ignores differences in E0 "
                        "across opportunities. phi is the least-squares fit of (13.5) itself.")
    if est:
        warnings.append("Forecasts estimated from the series themselves use the same data as phi; "
                        "the book takes E0 from the strategy's forecast.")
    return out


# ---------------------------------------------------------------- rules

def _grid(v, field):
    if v is None:
        return list(DEFAULT_GRID)
    if not isinstance(v, list) or not v:
        raise InputError(f"{field} must be a non-empty list of positive numbers (multiples of sigma)")
    g = [_num(x, f"{field}[{i}]") for i, x in enumerate(v)]
    if any(x <= 0 for x in g):
        raise InputError(f"{field} values must be > 0 (multiples of sigma)")
    if len(set(g)) != len(g):
        raise InputError(f"{field} has repeated values")
    return sorted(g)


def _first_passage(levels, path, above):
    """For sorted positive levels, the first step at which path >= level
    (above) or path <= -level (below); None if never."""
    out = [None] * len(levels)
    k = 0
    for t, v in enumerate(path):
        x = v if above else -v
        while k < len(levels) and x >= levels[k]:
            out[k] = t
            k += 1
        if k == len(levels):
            break
    return out


def run_rules(sec, warnings):
    _refuse_unknown(sec, {"phi", "half_life", "sigma", "forecast", "entry", "side", "max_holding",
                          "profit_taking", "stop_loss", "n_paths", "seed", "profit_target",
                          "max_stop_loss"}, "rules")
    if ("phi" in sec) == ("half_life" in sec):
        raise InputError("rules needs exactly one of phi or half_life")
    if "phi" in sec:
        phi = _num(sec["phi"], "rules.phi")
        if not -1.0 < phi < 1.0:
            raise InputError("rules.phi must be in (-1, 1), the condition for stationarity (13.4)")
    else:
        hl = _num(sec["half_life"], "rules.half_life")
        if hl <= 0:
            raise InputError("rules.half_life must be > 0")
        phi = 2.0 ** (-1.0 / hl)
    if "sigma" not in sec or "forecast" not in sec:
        raise InputError("rules needs sigma and forecast")
    sigma = _num(sec["sigma"], "rules.sigma")
    if sigma <= 0:
        raise InputError("rules.sigma must be > 0")
    e0 = _num(sec["forecast"], "rules.forecast")
    p0 = _num(sec.get("entry", 0.0), "rules.entry")
    side = sec.get("side", 1)
    if side not in (1, -1) or isinstance(side, bool):
        raise InputError("rules.side must be 1 (long) or -1 (short)")
    hmax = _int(sec.get("max_holding", 100), "rules.max_holding", 1, 10_000)
    n = _int(sec.get("n_paths", 10_000), "rules.n_paths", 100, 1_000_000)
    seed = _int(sec.get("seed", 1), "rules.seed", 0, 2 ** 63 - 1)
    pts = _grid(sec.get("profit_taking"), "rules.profit_taking")
    sls = _grid(sec.get("stop_loss"), "rules.stop_loss")
    if len(pts) * len(sls) > MAX_NODES:
        raise InputError(f"rules: more than {MAX_NODES} nodes in the mesh")
    if n * (hmax + len(pts) * len(sls)) > MAX_WORK:
        raise InputError("rules: n_paths x (max_holding + nodes) is too large for this helper; "
                         "lower n_paths or the mesh")
    target = sec.get("profit_target")
    if target is not None:
        target = _num(target, "rules.profit_target")
        if target not in pts:
            raise InputError("rules.profit_target must be one of the profit_taking values")
    max_sl = sec.get("max_stop_loss")
    if max_sl is not None:
        max_sl = _num(max_sl, "rules.max_stop_loss")
        if max_sl < sls[0]:
            raise InputError("rules.max_stop_loss is below every stop_loss value")

    rng = random.Random(seed)
    npt, nsl = len(pts), len(sls)
    pt_abs = [x * sigma for x in pts]
    sl_abs = [x * sigma for x in sls]
    s1 = [[0.0] * nsl for _ in range(npt)]
    s2 = [[0.0] * nsl for _ in range(npt)]
    s3 = [[0.0] * nsl for _ in range(npt)]
    s4 = [[0.0] * nsl for _ in range(npt)]
    hold = [[0] * nsl for _ in range(npt)]
    n_pt = [[0] * nsl for _ in range(npt)]
    n_sl = [[0] * nsl for _ in range(npt)]
    drift = (1.0 - phi) * e0
    gauss = rng.gauss
    for _ in range(n):
        p = p0
        path = []
        for _t in range(hmax):
            p = drift + phi * p + sigma * gauss(0.0, 1.0)
            path.append(side * (p - p0))
        tp = _first_passage(pt_abs, path, True)
        ts = _first_passage(sl_abs, path, False)
        last = hmax - 1
        for a in range(npt):
            ta = tp[a]
            ra1, ra2, ra3, ra4 = s1[a], s2[a], s3[a], s4[a]
            for b in range(nsl):
                tb = ts[b]
                if ta is not None and (tb is None or ta <= tb):
                    t = ta
                    n_pt[a][b] += 1
                elif tb is not None:
                    t = tb
                    n_sl[a][b] += 1
                else:
                    t = last
                x = path[t]
                x2 = x * x
                ra1[b] += x
                ra2[b] += x2
                ra3[b] += x2 * x
                ra4[b] += x2 * x2
                hold[a][b] += t + 1

    nodes = []
    for a in range(npt):
        for b in range(nsl):
            m = s1[a][b] / n
            c2 = max(s2[a][b] / n - m * m, 0.0)
            sd = math.sqrt(c2 * n / (n - 1))
            if sd > 0:
                c3 = s3[a][b] / n - 3 * m * s2[a][b] / n + 2 * m ** 3
                c4 = s4[a][b] / n - 4 * m * s3[a][b] / n + 6 * m * m * s2[a][b] / n - 3 * m ** 4
                g3 = c3 / c2 ** 1.5 if c2 > 0 else 0.0
                g4 = c4 / c2 ** 2 if c2 > 0 else 3.0
                sr = m / sd
                v = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr
                se = math.sqrt(v / n) if v > 0 else None
            else:
                sr, se = None, None
            nodes.append({"profit_taking": pts[a], "stop_loss": sls[b], "mean": _r(m),
                          "sd": _r(sd), "sharpe": _r(sr), "sharpe_se": _r(se),
                          "mean_holding": _r(hold[a][b] / n, 3),
                          "share_profit_taking": _r(n_pt[a][b] / n, 4),
                          "share_stop_loss": _r(n_sl[a][b] / n, 4),
                          "share_max_holding": _r((n - n_pt[a][b] - n_sl[a][b]) / n, 4)})
    scored = [x for x in nodes if x["sharpe"] is not None]
    if not scored:
        raise InputError("rules: every exit had the same value; no Sharpe ratio can be computed")

    def best_of(cands):
        return max(cands, key=lambda x: (x["sharpe"], -x["stop_loss"], -x["profit_taking"]))

    best = best_of(scored)
    bar = best["sharpe"] - 2.0 * (best["sharpe_se"] or 0.0)
    near = [x for x in scored if x["sharpe"] >= bar]
    worst = min(scored, key=lambda x: x["sharpe"])
    out = {"phi": _r(phi, 8), "half_life": _r(half_life(phi)), "sigma": sigma, "forecast": e0,
           "entry": p0, "side": side, "max_holding": hmax, "n_paths": n, "seed": seed,
           "n_nodes": len(nodes),
           "best": best,
           "best_in_price_units": {"profit_taking": _r(best["profit_taking"] * sigma),
                                   "stop_loss": _r(best["stop_loss"] * sigma)},
           "near_optimal": {"n_nodes": len(near),
                            "profit_taking_range": [min(x["profit_taking"] for x in near),
                                                    max(x["profit_taking"] for x in near)],
                            "stop_loss_range": [min(x["stop_loss"] for x in near),
                                                max(x["stop_loss"] for x in near)]},
           "worst": {k: worst[k] for k in ("profit_taking", "stop_loss", "sharpe")},
           "nodes": nodes}
    if target is not None:
        out["stop_loss_for_target"] = best_of([x for x in scored if x["profit_taking"] == target])
    if max_sl is not None:
        out["best_within_max_stop_loss"] = best_of([x for x in scored if x["stop_loss"] <= max_sl])

    if best["profit_taking"] in (pts[0], pts[-1]) or best["stop_loss"] in (sls[0], sls[-1]):
        warnings.append("The best node is on the edge of the mesh; extend the mesh in that direction.")
    if len(near) > 0.25 * len(nodes):
        warnings.append(f"{len(near)} of {len(nodes)} nodes are within two standard errors of the best: "
                        "the surface is flat, so there is no clear optimal rule (13.6.1); a rule picked "
                        "from history here would be a fluke.")
    if best["sharpe_se"] is not None and best["sharpe"] < 2.0 * best["sharpe_se"]:
        warnings.append("The best Sharpe ratio is within two standard errors of zero.")
    if half_life(phi) is not None and half_life(phi) > hmax:
        warnings.append(f"The half-life ({half_life(phi):.1f}) exceeds max_holding ({hmax}): most "
                        "positions will be closed by the time limit, not by convergence.")
    if side * (e0 - p0) < 0:
        warnings.append("The forecast is a loss for this side: the rule minimises losses on an "
                        "existing position (13.6.3); a rational trader would not enter it.")
    warnings.append("These rules are optimal for the fitted process only. Refit when the process may "
                    "have changed (exercise 13.4), and count each refit and mesh tried as a trial.")
    return out


def main(payload):
    _refuse_unknown(payload, {"fit", "rules"}, "input")
    if not any(k in payload for k in ("fit", "rules")):
        raise InputError("provide at least one of fit, rules")
    warnings, out = [], {}
    if "fit" in payload:
        out["fit"] = run_fit(payload["fit"], warnings)
    if "rules" in payload:
        out["rules"] = run_rules(payload["rules"], warnings)
    out["warnings"] = warnings
    return out


if __name__ == "__main__":
    try:
        result = main(json.load(sys.stdin))
    except (InputError, json.JSONDecodeError, OverflowError, RecursionError) as exc:
        sys.stderr.write(json.dumps({"error": str(exc)}) + "\n")
        sys.exit(2)
    json.dump(result, sys.stdout, indent=1)
    sys.stdout.write("\n")
