#!/usr/bin/env python3
"""Turn forecasts into bet sizes, average and discretise them, size from bet
concurrency, and compute dynamic target positions with limit prices.

Reads one JSON object on stdin and writes one JSON object on stdout.
Standard library only.  Follows López de Prado (2018), Advances in Financial
Machine Learning, ch. 10, unless noted.

Sections (at least one):

"probability": {                     size from predicted probabilities (10.3)
  "p": [0.62, 0.81, ...],            probability of the predicted label
  "pred": [1, -1, ...],              the predicted label: its side (and size)
                                     x in [-1, 1]; for meta-labelling 1 (take
                                     the trade) or 0 (pass)
  "side": [1, -1, ...],              optional: the primary model's side
                                     (meta-labelling); multiplies the size
  "classes": 2,                      number of possible labels (default 2)
  "step": 0.1,                       optional: discretise (10.5)
  "kelly": {"payoff_ratio": 1.0,     optional (binary only, ours): Kelly
            "fraction": 0.5}         fraction p - (1 - p) / b, times the
                                     fraction, for comparison
}

"active": {                          average the bets still active (10.4)
  "bets": [{"t0": "2024-01-02T10:00", "t1": "2024-01-05T16:00", "size": 0.4},
           ...],                     t0/t1 numbers or ISO-8601 times; t1 null
                                     means still open
  "step": 0.1                        optional: discretise the average (10.5)
}

"concurrency": {                     strategy-independent sizes (10.2)
  "bets": [{"t0": ..., "t1": ..., "side": 1}, ...],
  "methods": ["budget", "mixture"]   default both
}

"dynamic": {                         dynamic position and limit price (10.6)
  "forecast": 115, "price": 100,     f and the market price p
  "max_position": 100, "position": 0,
  "calibration": {"divergence": 10, "size": 0.95},
  "function": "sigmoid",             or "power" (then also "scale": the
  "scale": 20                        divergence at which the size reaches 1)
}

Definitions:
- 10.3: z = (p - 1/K) / sqrt(p (1 - p)), size = pred * (2 Phi(z) - 1)
  [* side]; K = number of classes.
- 10.4: at each time when a bet starts or ends, the mean size of the bets
  with t0 <= t and (t < t1 or t1 open); 0 when none.  "Override" (for
  comparison): the size of the latest bet still active.
- 10.5: round(m / step) * step, capped to [-1, 1]; halves round to even, as
  the book's pandas code does.
- 10.2 budget: c_long / max(c_long) - c_short / max(c_short).
- 10.2 mixture: a two-Gaussian mixture fitted to c = c_long - c_short by
  maximum likelihood (EM; the book cites the EF3M moment-matching method of
  López de Prado & Foreman, 2014), then (F(c) - F(0)) / (1 - F(0)) for c >= 0
  and (F(c) - F(0)) / F(0) for c < 0, F the mixture CDF.
- 10.6 sigmoid: m = x / sqrt(w + x^2), x = f - p, w = x*^2 (m*^-2 - 1) from the
  calibration pair; target = int(m * Q); the limit price is the mean, over the
  units traded from the current position to the target, of the price at which
  each unit's size would be the target: L = f - m sqrt(w / (1 - m^2)).
  Power (the book's alternative; the equations are ours, exercise 10.6):
  m = sign(x) |x / s|^w for |x| <= s (1 beyond), w = ln m* / ln(x* / s),
  L = f - sign(m) s |m|^(1/w).

On bad input: {"error": "..."} on stderr, exit code 2.
"""

import datetime
import json
import math
import sys

MAX_BETS = 200_000
MAX_POSITION = 1_000_000


class InputError(ValueError):
    pass


def _refuse_unknown(obj, allowed, where):
    if not isinstance(obj, dict):
        raise InputError(f"{where}: must be an object")
    extra = sorted(set(obj) - set(allowed))
    if extra:
        raise InputError(f"{where}: unknown key(s) {extra}; allowed: {sorted(allowed)}")


def _num(v, field):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise InputError(f"{field}: expected a number, got {v!r}")
    v = float(v)
    if not math.isfinite(v):
        raise InputError(f"{field}: not finite")
    return v


def _r(x, d=6):
    return None if x is None else round(x, d)


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _step(m, step):
    v = round(m / step) * step          # Python rounds halves to even, like numpy
    return max(-1.0, min(1.0, v))


def _step_arg(sec, where):
    if "step" not in sec:
        return None
    s = _num(sec["step"], f"{where}.step")
    if not 0 < s <= 1:
        raise InputError(f"{where}.step: in (0, 1]")
    return s


# ----------------------------------------------------------------- 10.3
def afml_size(p, k):
    if p >= 1.0:
        return 1.0
    z = (p - 1.0 / k) / math.sqrt(p * (1.0 - p))
    return 2.0 * _phi(z) - 1.0


def run_probability(sec, warnings):
    _refuse_unknown(sec, {"p", "pred", "side", "classes", "step", "kelly"}, "probability")
    p = sec.get("p")
    if not isinstance(p, list) or not p:
        raise InputError("probability.p: a non-empty list")
    if len(p) > MAX_BETS:
        raise InputError(f"probability.p: at most {MAX_BETS}")
    n = len(p)
    k = sec.get("classes", 2)
    if isinstance(k, bool) or not isinstance(k, int) or k < 2:
        raise InputError("probability.classes: an integer >= 2")
    p = [_num(v, "probability.p") for v in p]
    for v in p:
        if not 1.0 / k - 1e-12 <= v <= 1:
            raise InputError(f"probability.p: {v} is outside [1/{k}, 1]; p must be the probability of the "
                             "predicted (most likely) label")
    pred = sec.get("pred", [1] * n)
    if not isinstance(pred, list) or len(pred) != n:
        raise InputError(f"probability.pred: one per probability ({n})")
    pred = [_num(v, "probability.pred") for v in pred]
    if any(abs(v) > 1 for v in pred):
        raise InputError("probability.pred: in [-1, 1]")
    side = None
    if "side" in sec:
        side = sec["side"]
        if not isinstance(side, list) or len(side) != n:
            raise InputError(f"probability.side: one per probability ({n})")
        side = [_num(v, "probability.side") for v in side]
        if any(v not in (-1.0, 1.0) for v in side):
            raise InputError("probability.side: -1 or 1")
        if any(v < 0 for v in pred):
            raise InputError("probability.pred: with 'side' (meta-labelling), pred is 0 or 1")
    step = _step_arg(sec, "probability")
    sizes, raw = [], []
    for i in range(n):
        m = pred[i] * afml_size(p[i], k) * (side[i] if side else 1.0)
        raw.append(m)
        sizes.append(_step(m, step) if step else m)
    out = {"n": n, "classes": k, "size": [_r(v) for v in sizes]}
    if step:
        out["size_before_step"] = [_r(v) for v in raw]
    absz = [abs(v) for v in sizes]
    out["summary"] = {"mean_abs_size": _r(sum(absz) / n), "share_zero": _r(sum(v == 0 for v in absz) / n),
                      "share_at_least_0.9": _r(sum(v >= 0.9 for v in absz) / n)}
    if "kelly" in sec:
        kc = sec["kelly"]
        _refuse_unknown(kc, {"payoff_ratio", "fraction"}, "probability.kelly")
        if k != 2:
            raise InputError("probability.kelly: binary outcomes only (classes = 2)")
        b = _num(kc.get("payoff_ratio", 1.0), "probability.kelly.payoff_ratio")
        fr = _num(kc.get("fraction", 1.0), "probability.kelly.fraction")
        if b <= 0 or not 0 < fr <= 1:
            raise InputError("probability.kelly: payoff_ratio > 0 and fraction in (0, 1]")
        ks = []
        for i in range(n):
            f = max(0.0, p[i] - (1 - p[i]) / b) * fr
            ks.append(_r(min(f, 1.0) * (1.0 if pred[i] >= 0 else -1.0) * abs(pred[i]) * (side[i] if side else 1.0)))
        out["kelly_size"] = ks
        warnings.append("Kelly sizes are the growth-optimal fraction of capital only if p is calibrated and "
                        "the payoff ratio is right; with estimated p, fractional Kelly is the usual choice.")
    if sum(v >= 0.9 for v in absz) / n > 0.25:
        warnings.append("More than a quarter of the bets are at 90% of full size or more: check that the "
                        "probabilities are calibrated; overconfident probabilities give near-full bets.")
    warnings.append("Sizes from probabilities assume calibrated probabilities: check calibration on "
                    "out-of-sample folds (hyperparameter-tuning reports it).")
    return out


# ----------------------------------------------------------------- times
def _times(bets, where, need):
    kind = None
    parsed = []
    for i, b in enumerate(bets):
        _refuse_unknown(b, {"t0", "t1"} | need, f"{where}[{i}]")
        row = []
        for key in ("t0", "t1"):
            v = b.get(key)
            if key == "t0" and v is None:
                raise InputError(f"{where}[{i}].t0: required")
            if v is None:
                row.append(None)
                continue
            if isinstance(v, bool):
                raise InputError(f"{where}[{i}].{key}: a number or an ISO-8601 time")
            if isinstance(v, (int, float)):
                k, val = "num", _num(v, f"{where}[{i}].{key}")
            elif isinstance(v, str):
                try:
                    d = datetime.datetime.fromisoformat(v)
                except ValueError:
                    raise InputError(f"{where}[{i}].{key}: not an ISO-8601 time: {v!r}")
                k, val = ("aware" if d.tzinfo else "naive"), d
            else:
                raise InputError(f"{where}[{i}].{key}: a number or an ISO-8601 time")
            if kind is None:
                kind = k
            elif kind != k:
                raise InputError(f"{where}: times must all be numbers, or all ISO times with (or all "
                                 "without) a time zone")
            row.append((val, v))
        if row[1] is not None and row[1][0] < row[0][0]:
            raise InputError(f"{where}[{i}]: t1 is before t0")
        parsed.append(row)
    return parsed


def _sweep(parsed, values):
    """Change points and, at each, the active bets' mean value (book rule)."""
    events = {}
    for row in parsed:
        events.setdefault(row[0][0], row[0][1])
        if row[1] is not None:
            events.setdefault(row[1][0], row[1][1])
    order = sorted(events)
    starts = sorted(range(len(parsed)), key=lambda i: parsed[i][0][0])
    ends = sorted((i for i in range(len(parsed)) if parsed[i][1] is not None), key=lambda i: parsed[i][1][0])
    si = ei = 0
    active = set()
    out = []
    for t in order:
        while si < len(starts) and parsed[starts[si]][0][0] <= t:
            active.add(starts[si])
            si += 1
        while ei < len(ends) and parsed[ends[ei]][1][0] <= t:
            active.discard(ends[ei])
            ei += 1
        out.append((t, events[t], sorted(active)))
    return out


def run_active(sec, warnings):
    _refuse_unknown(sec, {"bets", "step"}, "active")
    bets = sec.get("bets")
    if not isinstance(bets, list) or not bets:
        raise InputError("active.bets: a non-empty list")
    if len(bets) > MAX_BETS:
        raise InputError(f"active.bets: at most {MAX_BETS}")
    parsed = _times(bets, "active.bets", {"size"})
    sizes = []
    for i, b in enumerate(bets):
        if "size" not in b:
            raise InputError(f"active.bets[{i}].size: required")
        m = _num(b["size"], f"active.bets[{i}].size")
        if abs(m) > 1:
            raise InputError(f"active.bets[{i}].size: in [-1, 1]")
        sizes.append(m)
    step = _step_arg(sec, "active")
    rows = _sweep(parsed, sizes)
    series, prev_avg, prev_over = [], 0.0, 0.0
    t_avg = t_over = 0.0
    changes_avg = changes_over = 0
    for t, label, act in rows:
        avg = sum(sizes[i] for i in act) / len(act) if act else 0.0
        if step:
            avg = _step(avg, step)
        latest = max(act, key=lambda i: (parsed[i][0][0], i)) if act else None
        over = sizes[latest] if latest is not None else 0.0
        t_avg += abs(avg - prev_avg)
        t_over += abs(over - prev_over)
        changes_avg += abs(avg - prev_avg) > 1e-12
        changes_over += abs(over - prev_over) > 1e-12
        prev_avg, prev_over = avg, over
        series.append({"t": label, "active": len(act), "size": _r(avg), "override_size": _r(over)})
    out = {"points": len(series), "series": series,
           "turnover": {"average": _r(t_avg), "override": _r(t_over),
                        "changes_average": changes_avg, "changes_override": changes_over}}
    if t_over > 0:
        out["turnover"]["average_over_override"] = _r(t_avg / t_over, 4)
    if step is None:
        warnings.append("No discretisation: every new forecast changes the position a little. Consider a "
                        "step (AFML 10.5) and compare the number of changes.")
    return out


# ----------------------------------------------------------------- 10.2
def _norm_cdf(x, mu, sd):
    return _phi((x - mu) / sd)


def fit_mixture(xs):
    """Two-Gaussian mixture by EM from several deterministic starts; the best
    log-likelihood wins. Variances are floored at 1e-4 of the sample variance,
    so a component cannot collapse onto one repeated value (counts are integers)."""
    n = len(xs)
    srt = sorted(xs)
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / n
    if var <= 0:
        raise InputError("concurrency: the net count never changes; nothing to fit")
    floor = var * 1e-4
    sd0 = math.sqrt(var)
    starts = []
    for lo, hi, w0 in ((0.25, 0.75, 0.5), (0.1, 0.9, 0.5), (0.05, 0.5, 0.3), (0.5, 0.95, 0.7),
                       (0.02, 0.98, 0.5)):
        a, b = srt[int(lo * (n - 1))], srt[int(hi * (n - 1))]
        if a == b:
            a, b = mean - sd0, mean + sd0
        for s in (sd0, sd0 / 3):
            starts.append(([a, b], [s, s], [w0, 1 - w0]))
    best = None
    for mu, sd, wt in starts:
        fit = _em(xs, list(mu), list(sd), list(wt), floor)
        if best is None or fit["log_likelihood"] > best["log_likelihood"] + 1e-12:
            best = fit
    best["starts"] = len(starts)
    return best


def _em(xs, mu, sd, wt, floor):
    n = len(xs)
    ll_old = -math.inf
    for it in range(2000):
        resp = []
        ll = 0.0
        for x in xs:
            d = [wt[j] * math.exp(-0.5 * ((x - mu[j]) / sd[j]) ** 2) / (sd[j] * math.sqrt(2 * math.pi))
                 for j in range(2)]
            s = d[0] + d[1]
            if s <= 0:
                s = 1e-300
            ll += math.log(s)
            resp.append(d[0] / s)
        r0 = sum(resp)
        r1 = n - r0
        if r0 < 1e-9 or r1 < 1e-9:
            break
        mu = [sum(r * x for r, x in zip(resp, xs)) / r0, sum((1 - r) * x for r, x in zip(resp, xs)) / r1]
        v0 = sum(r * (x - mu[0]) ** 2 for r, x in zip(resp, xs)) / r0
        v1 = sum((1 - r) * (x - mu[1]) ** 2 for r, x in zip(resp, xs)) / r1
        sd = [math.sqrt(max(v0, floor)), math.sqrt(max(v1, floor))]
        wt = [r0 / n, r1 / n]
        if abs(ll - ll_old) < 1e-10 * max(1.0, abs(ll)):
            ll_old = ll
            break
        ll_old = ll
    ll = 0.0
    for x in xs:
        s = sum(wt[j] * math.exp(-0.5 * ((x - mu[j]) / sd[j]) ** 2) / (sd[j] * math.sqrt(2 * math.pi))
                for j in range(2))
        ll += math.log(max(s, 1e-300))
    return {"weights": wt, "means": mu, "sds": sd, "log_likelihood": ll, "iterations": it + 1}


def run_concurrency(sec, warnings):
    _refuse_unknown(sec, {"bets", "methods"}, "concurrency")
    bets = sec.get("bets")
    if not isinstance(bets, list) or not bets:
        raise InputError("concurrency.bets: a non-empty list")
    if len(bets) > MAX_BETS:
        raise InputError(f"concurrency.bets: at most {MAX_BETS}")
    methods = sec.get("methods", ["budget", "mixture"])
    if not isinstance(methods, list) or not methods or not set(methods) <= {"budget", "mixture"}:
        raise InputError("concurrency.methods: a list from 'budget', 'mixture'")
    parsed = _times(bets, "concurrency.bets", {"side"})
    sides = []
    for i, b in enumerate(bets):
        s = b.get("side")
        if s not in (-1, 1) or isinstance(s, bool):
            raise InputError(f"concurrency.bets[{i}].side: -1 or 1")
        sides.append(s)
    rows = _sweep(parsed, sides)
    cl = [sum(1 for i in act if sides[i] > 0) for _, _, act in rows]
    cs = [sum(1 for i in act if sides[i] < 0) for _, _, act in rows]
    c = [a - b for a, b in zip(cl, cs)]
    series = [{"t": label, "long": a, "short": b, "net": a - b} for (_, label, _), a, b in zip(rows, cl, cs)]
    out = {"points": len(series), "max_long": max(cl), "max_short": max(cs)}
    if "budget" in methods:
        ml, ms = max(cl), max(cs)
        for row, a, b in zip(series, cl, cs):
            row["budget_size"] = _r((a / ml if ml else 0.0) - (b / ms if ms else 0.0))
        if ml == 0 or ms == 0:
            warnings.append("Budget sizing: there are no " + ("long" if ml == 0 else "short") +
                            " bets, so that side's term is 0.")
        warnings.append("Budget sizing uses the maximum concurrency over the whole sample, which is only "
                        "known afterwards; in a backtest use the maximum seen so far, or a fixed budget.")
    if "mixture" in methods:
        fit = fit_mixture([float(v) for v in c])

        def cdf(x):
            return sum(fit["weights"][j] * _norm_cdf(x, fit["means"][j], fit["sds"][j]) for j in range(2))
        f0 = cdf(0.0)
        for row, v in zip(series, c):
            fv = cdf(float(v))
            if v >= 0:
                m = (fv - f0) / (1 - f0) if f0 < 1 else 0.0
            else:
                m = (fv - f0) / f0 if f0 > 0 else 0.0
            row["mixture_size"] = _r(m)
        out["mixture"] = {"weights": [_r(v) for v in fit["weights"]], "means": [_r(v) for v in fit["means"]],
                          "sds": [_r(v) for v in fit["sds"]], "log_likelihood": _r(fit["log_likelihood"]),
                          "iterations": fit["iterations"], "F_at_0": _r(f0)}
        warnings.append("Mixture sizing fits all the net counts at once; in a backtest refit it on past "
                        "counts only. The fit here is EM (maximum likelihood), not the book's EF3M.")
    out["series"] = series
    return out


# ----------------------------------------------------------------- 10.6
def run_dynamic(sec, warnings):
    _refuse_unknown(sec, {"forecast", "price", "max_position", "position", "calibration", "function", "scale"},
                    "dynamic")
    f = _num(sec.get("forecast"), "dynamic.forecast")
    p = _num(sec.get("price"), "dynamic.price")
    qmax = sec.get("max_position")
    q = sec.get("position", 0)
    for name, v in (("max_position", qmax), ("position", q)):
        if isinstance(v, bool) or not isinstance(v, int):
            raise InputError(f"dynamic.{name}: an integer")
    if not 1 <= qmax <= MAX_POSITION:
        raise InputError(f"dynamic.max_position: from 1 to {MAX_POSITION}")
    if abs(q) > qmax:
        raise InputError("dynamic.position: |position| <= max_position")
    cal = sec.get("calibration")
    _refuse_unknown(cal, {"divergence", "size"}, "dynamic.calibration")
    xc = _num(cal.get("divergence"), "dynamic.calibration.divergence")
    mc = _num(cal.get("size"), "dynamic.calibration.size")
    if xc <= 0 or not 0 < mc < 1:
        raise InputError("dynamic.calibration: divergence > 0 and size in (0, 1)")
    fn = sec.get("function", "sigmoid")
    if fn not in ("sigmoid", "power"):
        raise InputError("dynamic.function: 'sigmoid' or 'power'")
    if fn == "sigmoid":
        if "scale" in sec:
            raise InputError("dynamic.scale: only for the power function")
        w = xc ** 2 * (mc ** -2 - 1)

        def size(x):
            return x / math.sqrt(w + x * x)

        def inv(m):
            return f - m * math.sqrt(w / (1 - m * m))
    else:
        s = _num(sec.get("scale"), "dynamic.scale")
        if s <= xc:
            raise InputError("dynamic.scale: must exceed calibration.divergence (the size reaches 1 at scale)")
        w = math.log(mc) / math.log(xc / s)

        def size(x):
            a = min(abs(x) / s, 1.0)
            return math.copysign(a ** w, x) if x != 0 else 0.0

        def inv(m):
            return f - math.copysign(s * abs(m) ** (1 / w), m) if m != 0 else f
    x = f - p
    m = size(x)
    target = int(m * qmax)
    order = target - q
    out = {"function": fn, "w": _r(w, 10), "divergence": _r(x), "size": _r(m), "target_position": target,
           "order": order}
    if order != 0:
        sgn = 1 if order > 0 else -1
        units = range(q + sgn, target + sgn, sgn)
        prices = [inv(j / qmax) for j in units]
        out["limit_price"] = _r(sum(prices) / len(prices))
        out["units"] = len(prices)
        lo, hi = min(p, f), max(p, f)
        if not lo - 1e-9 <= out["limit_price"] <= hi + 1e-9:
            warnings.append("The limit price is outside [price, forecast]: the current position is far from "
                            "the target implied by the current price.")
    else:
        out["limit_price"] = None
    if fn == "sigmoid" and abs(target) >= qmax:
        warnings.append("Target at the maximum position.")
    return out


def main(payload):
    _refuse_unknown(payload, {"probability", "active", "concurrency", "dynamic"}, "input")
    if not any(k in payload for k in ("probability", "active", "concurrency", "dynamic")):
        raise InputError("provide at least one of probability, active, concurrency, dynamic")
    warnings, out = [], {}
    if "probability" in payload:
        out["probability"] = run_probability(payload["probability"], warnings)
    if "active" in payload:
        out["active"] = run_active(payload["active"], warnings)
    if "concurrency" in payload:
        out["concurrency"] = run_concurrency(payload["concurrency"], warnings)
    if "dynamic" in payload:
        out["dynamic"] = run_dynamic(payload["dynamic"], warnings)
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
