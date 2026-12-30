#!/usr/bin/env python3
"""Fractionally differentiate a feature and find the minimum d that makes it
stationary while keeping as much memory as possible.

Reads one JSON object on stdin and writes one JSON object on stdout.
Standard library only. Timestamps: ISO 8601 with an offset, or
{"epoch": <int>, "unit": "s"|"ms"|"us"|"ns"}.

{
  "series": [{"time": <ts>, "value": 4.61}],                     # or:
  "bars": [<bars from single-product-bars>], "field": "close",   # time = bar "end"

  "transform": "log" | "none" | "cumsum" | "log_cumsum",   # required, applied before differencing
  "method": "ffd" | "expanding",          # default "ffd" (fixed-width window, AFML 5.5.2)
  "threshold": 1e-5,                      # ffd: drop weights with |w_k| < threshold (default 1e-5)
                                          # expanding: weight-loss threshold (default 0.01)

  "d": 0.4,                               # transform at one d, or:
  "search": {"until": <ts> | null,        # required: test only values up to this time (null = all)
             "d_values": [0, 0.1, ..., 1],          # default: 0 to 1 in steps of 0.1
             "refine_step": 0.02 | null,            # optional finer scan below the first pass
             "criterion": "adf" | "adf_and_kpss",  # default "adf" (the book); see the SKILL
             # until is inclusive: values at or before it are tested; it must precede the test period
             "alpha": 0.05},

  "adf": {"regression": "c" | "ct" | "n",           # default "c", as Snippet 5.4
          "lags": 1 | {"auto": "aic" | "bic", "max_lags": null}},   # default 1, as Snippet 5.4
  "kpss": {"regression": "c" | "ct", "lags": "auto" | "legacy" | 4} | false,   # default {"c","auto"}
  "include_series": true
}

Sources: Lopez de Prado (2018), Advances in Financial Machine Learning (AFML),
ch. 5. Weights (5.4.2, Snippet 5.1): w_0 = 1, w_k = -w_{k-1} (d - k + 1) / k.
FFD (5.5.2, Snippet 5.3): keep w_0..w_l where |w_l| >= threshold and
|w_{l+1}| < threshold; x~_t = sum_k w_k x_{t-k} for every t with a full window
(the first l values are dropped). The book does not print getWeights_FFD; this
follows the text of 5.5.2. Expanding window (5.5.1, Snippet 5.2): x~_t uses
w_0..w_t on all values up to t; the first `skip` values are dropped, where skip
is the number of positions at which the cumulative share of |w| (summed from the
longest lag, normalised by the total over the series length) exceeds the
threshold, exactly as Snippet 5.2 computes it.

Minimum d (5.6, Snippet 5.4 and the chapter's conclusion): the smallest d whose
FFD series has an ADF p-value below alpha. The book's code uses
adfuller(maxlag=1, regression='c', autolag=None) on daily log prices with
threshold 0.01; those are the ADF defaults here. corr is the Pearson correlation
between the prepared series (d = 0) and the differentiated series on the tested
timestamps, as in Snippet 5.4.
d_star is the first d on the grid (or the refined scan) that meets the criterion.
ADF results need not be monotone in d, so d_star_stable is also reported: the
smallest grid d from which every larger grid d meets the criterion.

weight_sum is the sum of the weights applied. For 0 < d < 1 and a finite window it is
not 0, and x~_t = weight_sum * x_{t-l} + sum_k w_k (x_{t-k} - x_{t-l}): the
output keeps weight_sum times an earlier level, so a unit root in x survives,
scaled down. This is arithmetic, not a claim from the book.

ADF: the regression and lag search of statsmodels.tsa.stattools.adfuller
(0.15); p-value from MacKinnon (1994), critical values from MacKinnon (2010),
with the coefficients statsmodels uses. KPSS (not in AFML; a second opinion
with the opposite null): Kwiatkowski, Phillips, Schmidt & Shin (1992), with the
statsmodels lag rules ("auto": Hobijn, Franses & Ooms; "legacy":
ceil(12 (n/100)^(1/4))) and p-values interpolated in the KPSS table, so they are
bounded to [0.01, 0.10].
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from operator import mul

_UNIT_NS = {"s": 1_000_000_000, "ms": 1_000_000, "us": 1_000, "ns": 1}
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_SEC = 1_000_000_000
_MAX_WORK = 150_000_000          # multiply-adds across all d values; keeps a run under ~a minute
_TOP_KEYS = ("series", "bars", "field", "transform", "method", "threshold", "d", "search",
             "adf", "kpss", "include_series")

# MacKinnon (1994) p-value surfaces and MacKinnon (2010) critical values, N = 1,
# as used by statsmodels.tsa.adfvalues.
_TAU_MAX = {"c": 2.74, "ct": 0.7, "n": math.inf}
_TAU_MIN = {"c": -18.83, "ct": -16.18, "n": -19.04}
_TAU_STAR = {"c": -1.61, "ct": -2.89, "n": -1.04}
_TAU_SMALLP = {"c": (2.1659, 1.4412, 0.038269), "ct": (3.2512, 1.6047, 0.049588),
               "n": (0.6344, 1.2378, 0.032496)}
_TAU_LARGEP = {"c": (1.7339, 0.93202, -0.12745, -0.010368),
               "ct": (2.5261, 0.61654, -0.37956, -0.060285),
               "n": (0.4797, 0.93557, -0.06999, 0.033066)}
_TAU_2010 = {
    "c": ((-3.43035, -6.5393, -16.786, -79.433), (-2.86154, -2.8903, -4.234, -40.04),
          (-2.56677, -1.5384, -2.809, 0.0)),
    "ct": ((-3.95877, -9.0531, -28.428, -134.155), (-3.41049, -4.3904, -9.036, -45.374),
           (-3.12705, -2.5856, -3.925, -22.38)),
    "n": ((-2.56574, -2.2358, -3.627, 0.0), (-1.941, -0.2686, -3.365, 31.223),
          (-1.61682, 0.2656, -2.714, 25.364)),
}
_KPSS_CRIT = {"c": (0.347, 0.463, 0.574, 0.739), "ct": (0.119, 0.146, 0.176, 0.216)}
_KPSS_P = (0.10, 0.05, 0.025, 0.01)


# ---------------------------------------------------------------- input helpers

def parse_ts(value, field: str) -> int:
    if isinstance(value, dict):
        if set(value) != {"epoch", "unit"}:
            raise ValueError(f"{field}: epoch object needs exactly 'epoch' and 'unit'")
        epoch, unit = value["epoch"], value["unit"]
        if isinstance(epoch, bool) or not isinstance(epoch, int) or unit not in _UNIT_NS:
            raise ValueError(f"{field}: epoch must be an integer and unit one of {sorted(_UNIT_NS)}")
        return epoch * _UNIT_NS[unit]
    if isinstance(value, str):
        text = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"{field}: not ISO 8601: {value!r}") from exc
        if dt.tzinfo is None or dt.utcoffset() is None:
            raise ValueError(f"{field}: timestamp {value!r} has no UTC offset")
        d = dt - _EPOCH
        return (d.days * 86_400 + d.seconds) * _SEC + d.microseconds * 1_000
    raise ValueError(f"{field}: expected ISO string with offset or epoch object")


def iso(ns: int) -> str:
    seconds, rem = divmod(ns, _SEC)
    text = datetime.fromtimestamp(seconds, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    if rem:
        text += f".{rem:09d}".rstrip("0")
    return text + "Z"


def _finite(x, field: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"{field} must be a finite number")
    return float(x)


def _check_keys(spec, allowed, field):
    if not isinstance(spec, dict):
        raise ValueError(f"{field} must be an object")
    extra = set(spec) - set(allowed)
    if extra:
        raise ValueError(f"{field}: unknown keys {sorted(extra)}")


def load_series(payload):
    if ("series" in payload) == ("bars" in payload):
        raise ValueError("give exactly one of 'series' or 'bars'")
    if "series" in payload:
        if "field" in payload:
            raise ValueError("'field' applies only to 'bars'")
        rows, field, tkey, name = payload["series"], "value", "time", "series"
    else:
        rows, field, tkey, name = payload["bars"], payload.get("field", "close"), "end", "bars"
    if not isinstance(rows, list) or len(rows) < 3:
        raise ValueError("need at least 3 values")
    times, values = [], []
    for j, r in enumerate(rows):
        f = f"{name}[{j}]"
        if not isinstance(r, dict):
            raise ValueError(f"{f} must be an object")
        t = parse_ts(r.get(tkey), f"{f}.{tkey}")
        x = _finite(r.get(field), f"{f}.{field}")
        if times and t <= times[-1]:
            raise ValueError(f"{f}: times must be strictly increasing")
        times.append(t)
        values.append(x)
    return times, values


def prepare(values, transform):
    if transform not in ("log", "none", "cumsum", "log_cumsum"):
        raise ValueError("transform must be 'log' (prices and other positive levels), 'none', "
                         "'cumsum' (AFML 5.7: guarantees some differencing is needed) or "
                         "'log_cumsum'; it is required because the right choice depends on the feature")
    out = list(values)
    if transform in ("log", "log_cumsum"):
        for j, x in enumerate(out):
            if x <= 0:
                raise ValueError(f"value {j} is {x}: transform 'log' needs every value > 0")
        out = [math.log(x) for x in out]
    if transform in ("cumsum", "log_cumsum"):
        acc, cs = 0.0, []
        for x in out:
            acc += x
            cs.append(acc)
        out = cs
    return out


# ---------------------------------------------------------------- weights and fracdiff

def weights_expanding(d, size):
    """w_0..w_{size-1} (Snippet 5.1)."""
    w = [1.0]
    for k in range(1, size):
        w.append(-w[-1] / k * (d - k + 1))
    return w


def weights_ffd(d, threshold, max_width):
    """w_0..w_l with |w_k| >= threshold (5.5.2). None if wider than max_width."""
    w = [1.0]
    k = 1
    while True:
        w_ = -w[-1] / k * (d - k + 1)
        if abs(w_) < threshold:
            return w
        w.append(w_)
        if len(w) - 1 > max_width:
            return None
        k += 1


def ffd(x, d, threshold):
    """Return (first index with a value, values from that index, weights)."""
    w = weights_ffd(d, threshold, len(x))
    if w is None or len(w) > len(x):
        return None, [], w
    width = len(w) - 1
    rw = w[::-1]                              # oldest lag first, as in Snippet 5.3
    return width, [sum(map(mul, rw, x[i - width:i + 1])) for i in range(width, len(x))], w


def expanding(x, d, threshold):
    n = len(x)
    w = weights_expanding(d, n)
    rw = w[::-1]
    total, acc, cum = sum(abs(v) for v in rw), 0.0, []
    for v in rw:
        acc += abs(v)
        cum.append(acc / total)
    skip = sum(1 for c in cum if c > threshold)
    return skip, [sum(map(mul, rw[n - 1 - i:], x[:i + 1])) for i in range(skip, n)], w


def work_estimate(method, d, threshold, n):
    if method == "expanding":
        return n * n // 2
    w = weights_ffd(d, threshold, n)
    return n if w is None else n * len(w)


# ---------------------------------------------------------------- statistics

def _dot(a, b):
    return math.fsum(map(mul, a, b))


def qr_columns(cols):
    """Modified Gram-Schmidt with one re-orthogonalisation. Returns (Q, R)."""
    q, k = [], len(cols)
    r = [[0.0] * k for _ in range(k)]
    for j, c in enumerate(cols):
        v = list(c)
        for _ in range(2):
            for i, qi in enumerate(q):
                p = _dot(qi, v)
                r[i][j] += p
                v = [a - p * b for a, b in zip(v, qi)]
        nv = math.sqrt(_dot(v, v))
        if nv == 0.0 or nv < 1e-12 * math.sqrt(max(_dot(c, c), 1e-300)):
            raise ValueError("regressors are collinear (is the series constant?)")
        r[j][j] = nv
        q.append([a / nv for a in v])
    return q, r


def ols(y, cols):
    """Return (beta, se, ssr) for y on the given columns."""
    q, r = qr_columns(cols)
    k, n = len(cols), len(y)
    qty = [_dot(qi, y) for qi in q]
    beta = [0.0] * k
    for i in range(k - 1, -1, -1):
        beta[i] = (qty[i] - math.fsum(r[i][j] * beta[j] for j in range(i + 1, k))) / r[i][i]
    fitted = [math.fsum(beta[j] * cols[j][t] for j in range(k)) for t in range(n)]
    ssr = math.fsum((a - b) ** 2 for a, b in zip(y, fitted))
    rinv = [[0.0] * k for _ in range(k)]           # R^-1 (upper triangular)
    for i in range(k):
        rinv[i][i] = 1.0 / r[i][i]
        for j in range(i + 1, k):
            rinv[i][j] = -math.fsum(rinv[i][m] * r[m][j] for m in range(i, j)) / r[j][j]
    s2 = ssr / (n - k)
    se = [math.sqrt(s2 * math.fsum(rinv[i][j] ** 2 for j in range(i, k))) for i in range(k)]
    return beta, se, ssr


def _trend_cols(regression, nobs):
    cols = []
    if regression in ("c", "ct"):
        cols.append([1.0] * nobs)
    if regression == "ct":
        cols.append([float(t) for t in range(1, nobs + 1)])
    return cols


def _adf_design(x, lags):
    dx = [b - a for a, b in zip(x, x[1:])]
    nobs = len(dx) - lags
    y = dx[lags:]
    level = x[lags:lags + nobs]
    lagcols = [dx[lags - j:lags - j + nobs] for j in range(1, lags + 1)]
    return y, level, lagcols


def _llf_ic(ssr, nobs, k, how):
    llf = -nobs / 2.0 * (math.log(2 * math.pi) + math.log(ssr / nobs) + 1)
    return -2 * llf + (2 * k if how == "aic" else math.log(nobs) * k)


def _norm_cdf(z):
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def mackinnon_p(stat, regression):
    if stat > _TAU_MAX[regression]:
        return 1.0
    if stat < _TAU_MIN[regression]:
        return 0.0
    coef = _TAU_SMALLP[regression] if stat <= _TAU_STAR[regression] else _TAU_LARGEP[regression]
    return _norm_cdf(sum(c * stat ** i for i, c in enumerate(coef)))


def mackinnon_crit(regression, nobs):
    return {lvl: sum(b / nobs ** i for i, b in enumerate(row))
            for lvl, row in zip(("1%", "5%", "10%"), _TAU_2010[regression])}


def adf(x, regression, lags_spec):
    n0 = len(x)
    if max(x) == min(x):
        raise ValueError("series is constant")
    ntrend = len(regression) if regression != "n" else 0
    bound = n0 // 2 - ntrend - 1
    out = {"regression": regression}
    if isinstance(lags_spec, int):
        if lags_spec > bound:
            raise ValueError(f"ADF lags {lags_spec} too many for {n0} observations "
                             f"(at most {max(bound, 0)})")
        used = lags_spec
    else:
        how, maxlag = lags_spec["auto"], lags_spec["max_lags"]
        if maxlag is None:
            maxlag = min(bound, int(math.ceil(12.0 * (n0 / 100.0) ** 0.25)))
            if maxlag < 0:
                raise ValueError("series too short for the ADF regression")
        elif maxlag > bound:
            raise ValueError(f"ADF max_lags {maxlag} too many for {n0} observations "
                             f"(at most {max(bound, 0)})")
        y, level, lagcols = _adf_design(x, maxlag)
        nobs = len(y)
        cols = _trend_cols(regression, nobs) + [level] + lagcols
        q, _ = qr_columns(cols)
        start = ntrend + 1
        resid = list(y)
        for qi in q[:start]:
            p = _dot(qi, resid)
            resid = [a - p * b for a, b in zip(resid, qi)]
        best = None
        for lag in range(0, maxlag + 1):
            if lag:
                qi = q[start + lag - 1]
                p = _dot(qi, resid)
                resid = [a - p * b for a, b in zip(resid, qi)]
            ic = _llf_ic(math.fsum(v * v for v in resid), nobs, start + lag, how)
            if best is None or (ic, lag) < best:
                best = (ic, lag)
        used = best[1]
        out.update({"autolag": how, "max_lags": maxlag, "ic": best[0]})
    y, level, lagcols = _adf_design(x, used)
    nobs = len(y)
    if nobs <= ntrend + 1 + used:
        raise ValueError("series too short for the ADF regression")
    beta, se, _ = ols(y, [level] + lagcols + _trend_cols(regression, nobs))
    stat = beta[0] / se[0]
    out.update({"stat": stat, "pvalue": mackinnon_p(stat, regression), "lags": used,
                "nobs": nobs, "critical": mackinnon_crit(regression, nobs)})
    return out


def kpss(x, regression, lags_spec):
    n = len(x)
    if max(x) == min(x):
        raise ValueError("series is constant")
    if regression == "ct":
        t =[float(i) for i in range(1, n + 1)]
        beta, _, _ = ols(x, [[1.0] * n, t])
        resid = [a - beta[0] - beta[1] * b for a, b in zip(x, t)]
    else:
        m = math.fsum(x) / n
        resid = [a - m for a in x]
    if lags_spec == "legacy":
        lags = min(int(math.ceil(12.0 * (n / 100.0) ** 0.25)), n - 1)
    elif lags_spec == "auto":
        covlags = int(n ** (2.0 / 9.0))
        s0 = math.fsum(v * v for v in resid) / n
        s1 = 0.0
        for i in range(1, covlags + 1):
            prod = _dot(resid[i:], resid[:n - i]) / (n / 2.0)
            s0 += prod
            s1 += i * prod
        s_hat = s1 / s0
        lags = min(int(1.1447 * (s_hat * s_hat) ** (1.0 / 3.0) * n ** (1.0 / 3.0)), n - 1)
    else:
        lags = lags_spec
        if lags >= n:
            raise ValueError(f"KPSS lags ({lags}) must be < number of observations ({n})")
    acc, cs2 = 0.0, []
    for v in resid:
        acc += v
        cs2.append(acc * acc)
    eta = math.fsum(cs2) / (n * n)
    s = math.fsum(v * v for v in resid)
    for i in range(1, lags + 1):
        s += 2 * _dot(resid[i:], resid[:n - i]) * (1.0 - i / (lags + 1.0))
    stat = eta / (s / n)
    crit = _KPSS_CRIT[regression]
    if stat <= crit[0]:
        p, bound = _KPSS_P[0], "at_least"
    elif stat >= crit[-1]:
        p, bound = _KPSS_P[-1], "at_most"
    else:
        j = max(i for i in range(len(crit)) if crit[i] <= stat)
        f = (stat - crit[j]) / (crit[j + 1] - crit[j])
        p, bound = _KPSS_P[j] + f * (_KPSS_P[j + 1] - _KPSS_P[j]), None
    return {"regression": regression, "stat": stat, "pvalue": p, "pvalue_bound": bound,
            "lags": lags, "nobs": n,
            "critical": dict(zip(("10%", "5%", "2.5%", "1%"), crit))}


def pearson(a, b):
    n = len(a)
    ma, mb = math.fsum(a) / n, math.fsum(b) / n
    da, db = [v - ma for v in a], [v - mb for v in b]
    den = math.sqrt(_dot(da, da) * _dot(db, db))
    return None if den == 0 else _dot(da, db) / den


# ---------------------------------------------------------------- one d

def evaluate(d, ctx):
    x, times, method, thr = ctx["x"], ctx["times"], ctx["method"], ctx["threshold"]
    if method == "ffd":
        first, vals, w = ffd(x, d, thr)
        if first is None:
            return {"d": d, "error": f"the FFD window at d={d} is longer than the series; "
                                     "raise the threshold or use more data"}, None
        row = {"d": d, "window_width": first}
    else:
        first, vals, w = expanding(x, d, thr)
        if not vals:
            return {"d": d, "error": f"the weight-loss threshold drops every value at d={d}; "
                                     "raise the threshold or use more data"}, None
        row = {"d": d, "skipped": first}
    row["dropped"] = first
    row["weight_sum"] = math.fsum(w)
    row["weights_head"] = w[:6]
    idx = range(first, len(x))
    if ctx["until"] is not None:
        idx = [i for i in idx if times[i] <= ctx["until"]]
    tested = [vals[i - first] for i in idx]
    row["n_tested"] = len(tested)
    series = [{"time": iso(times[i]), "value": v} for i, v in zip(range(first, len(x)), vals)]
    if len(tested) < 20:
        row["error"] = f"only {len(tested)} values to test after dropping {first}; need at least 20"
        return row, series
    try:
        row["adf"] = adf(tested, ctx["adf_reg"], ctx["adf_lags"])
    except ValueError as exc:
        row["error"] = f"ADF: {exc}"
        return row, series
    if ctx["kpss"] is not None:
        try:
            row["kpss"] = kpss(tested, *ctx["kpss"])
        except ValueError as exc:
            row["kpss_error"] = str(exc)
    row["corr_with_original"] = pearson([x[i] for i in idx], tested)
    row["adf_rejects_unit_root"] = row["adf"]["pvalue"] < ctx["alpha"]
    if "kpss" in row:
        row["kpss_rejects_stationarity"] = row["kpss"]["pvalue"] < ctx["alpha"]
    return row, series


# ---------------------------------------------------------------- parsing options

def _d_value(v, field):
    d = _finite(v, field)
    if d < 0:
        raise ValueError(f"{field} must be >= 0")
    return d


def parse_options(payload):
    method = payload.get("method", "ffd")
    if method not in ("ffd", "expanding"):
        raise ValueError("method must be 'ffd' (recommended, AFML 5.5.2) or 'expanding'")
    thr = payload.get("threshold", 1e-5 if method == "ffd" else 0.01)
    thr = _finite(thr, "threshold")
    if method == "ffd" and not 0 < thr < 1:
        raise ValueError("ffd threshold must be in (0, 1): weights with |w_k| below it are dropped")
    if method == "expanding" and not 0 < thr <= 1:
        raise ValueError("expanding threshold must be in (0, 1]: the tolerated weight loss")
    a = payload.get("adf", {})
    _check_keys(a, ("regression", "lags"), "adf")
    reg = a.get("regression", "c")
    if reg not in ("c", "ct", "n"):
        raise ValueError("adf.regression must be 'c', 'ct' or 'n'")
    lags = a.get("lags", 1)
    if isinstance(lags, dict):
        _check_keys(lags, ("auto", "max_lags"), "adf.lags")
        if lags.get("auto") not in ("aic", "bic"):
            raise ValueError("adf.lags.auto must be 'aic' or 'bic'")
        ml = lags.get("max_lags")
        if ml is not None and (isinstance(ml, bool) or not isinstance(ml, int) or ml < 0):
            raise ValueError("adf.lags.max_lags must be a non-negative integer or null")
        lags = {"auto": lags["auto"], "max_lags": ml}
    elif isinstance(lags, bool) or not isinstance(lags, int) or lags < 0:
        raise ValueError("adf.lags must be a non-negative integer or {'auto': 'aic'|'bic'}")
    k = payload.get("kpss", {})
    if k is False:
        kp = None
    else:
        _check_keys(k, ("regression", "lags"), "kpss")
        kr = k.get("regression", "c")
        if kr not in ("c", "ct"):
            raise ValueError("kpss.regression must be 'c' or 'ct'")
        kl = k.get("lags", "auto")
        if kl not in ("auto", "legacy") and (isinstance(kl, bool) or not isinstance(kl, int) or kl < 0):
            raise ValueError("kpss.lags must be 'auto', 'legacy' or a non-negative integer")
        kp = (kr, kl)
    return method, thr, reg, lags, kp


def parse_search(spec):
    _check_keys(spec, ("until", "d_values", "refine_step", "alpha", "criterion"), "search")
    if "until" not in spec:
        raise ValueError("search.until is required: the last time whose values may be used to "
                         "choose d (the end of the training window), or null to use the whole "
                         "series (look-ahead if the feature is then used out of sample)")
    until = None if spec["until"] is None else parse_ts(spec["until"], "search.until")
    dv = spec.get("d_values", [round(0.1 * i, 10) for i in range(11)])
    if not isinstance(dv, list) or not dv:
        raise ValueError("search.d_values must be a non-empty list")
    dv = sorted({_d_value(v, f"search.d_values[{i}]") for i, v in enumerate(dv)})
    step = spec.get("refine_step")
    if step is not None:
        step = _finite(step, "search.refine_step")
        if not 0 < step < 1:
            raise ValueError("search.refine_step must be in (0, 1)")
    alpha = _finite(spec.get("alpha", 0.05), "search.alpha")
    if not 0 < alpha < 0.5:
        raise ValueError("search.alpha must be in (0, 0.5)")
    crit = spec.get("criterion", "adf")
    if crit not in ("adf", "adf_and_kpss"):
        raise ValueError("search.criterion must be 'adf' (AFML: ADF p < alpha) or 'adf_and_kpss' "
                         "(also require KPSS not to reject stationarity)")
    return until, dv, step, alpha, crit


# ---------------------------------------------------------------- warnings

def build_warnings(out, n):
    w = []
    s = out.get("search")
    rows = s["grid"] if s else [out["result"]]
    for r in rows:
        if r.get("dropped", 0) > 0.25 * n:
            w.append(f"d={r['d']}: {r['dropped']} of {n} values are dropped to fill the window; "
                     "raise the threshold, use more data, or accept a shorter feature history")
            break
    if s:
        if s["until"] is None or s["until_covers_all"]:
            w.append("d was chosen on the whole series (search.until is null or at/after the last "
                     "value): if the feature feeds a backtest, set search.until to the end of the "
                     "training window and keep d fixed out of sample")
        if s["d_star"] is None:
            w.append("no d in d_values met the criterion: try d_values above the largest tried "
                     "(needing d > 1 points to a trend, drift or an order-2 series; AFML 5.6 links "
                     "explosive series to d* > 1), or check for breaks and splices")
        elif s["d_star"] == 0:
            w.append("the series meets the criterion at d = 0: by this test no differencing is "
                     "needed (AFML 5.6). ADF also rejects on long-memory series that are not "
                     "stationary, so confirm with criterion 'adf_and_kpss' before relying on it")
        if s["criterion"] == "adf" and s["d_star"] is not None:
            w.append("d* rests on ADF alone, whose null is a unit root: it can reject on series "
                     "that are still non-stationary, and d* moves with adf.lags and threshold. "
                     "Rerun with adf.lags {'auto': 'aic'} and criterion 'adf_and_kpss' and report "
                     "the range of d*")
        best = s.get("at_d_star")
        if best and best.get("kpss_rejects_stationarity"):
            w.append(f"at d*={s['d_star']} ADF rejects a unit root but KPSS rejects stationarity: "
                     "the evidence is mixed (a unit root kept by the window, a trend, breaks, or "
                     "stationary long memory, which KPSS also rejects); see the SKILL, section 5")
        if best and abs(best.get("weight_sum", 0.0)) > 0.05:
            w.append(f"at d*={s['d_star']} the weights sum to {best['weight_sum']:.3f}, not 0: the "
                     "differenced series still contains that multiple of the oldest level in its "
                     "window, so if the input has a unit root the output keeps it, scaled down")
        if best and best.get("n_tested", 0) < 250:
            w.append(f"only {best['n_tested']} values were tested at d*: unit-root tests have low "
                     "power on short samples, so d* is imprecise")
        if s["d_star_stable"] != s["d_star_grid"]:
            w.append(f"the first grid d to pass ({s['d_star_grid']}) is followed by a larger d that fails: "
                     "the result is not monotone in d. d_star_stable "
                     f"({s['d_star_stable'] if s['d_star_stable'] is not None else 'none: the largest d fails'}) is the smallest grid d from which every larger "
                     "one passes")
        if s["d_values"][0] > 0:
            w.append("d_values does not include 0: you cannot tell whether differencing was needed")
    errs = [r["d"] for r in rows if "error" in r]
    if errs:
        w.append(f"no test at d = {errs}: see each row's error")
    return w


# ---------------------------------------------------------------- main

def main() -> int:
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            raise ValueError("input must be a JSON object")
        _check_keys(payload, _TOP_KEYS, "input")
        times, raw = load_series(payload)
        transform = payload.get("transform")
        x = prepare(raw, transform)
        method, thr, reg, lags, kp = parse_options(payload)
        include = payload.get("include_series", True)
        if not isinstance(include, bool):
            raise ValueError("include_series must be true or false")
        if ("d" in payload) == ("search" in payload):
            raise ValueError("give exactly one of 'd' (transform at one d) or 'search' (find the "
                             "minimum d that passes ADF)")
        ctx = {"x": x, "times": times, "method": method, "threshold": thr, "adf_reg": reg,
               "adf_lags": lags, "kpss": kp, "until": None, "alpha": 0.05}
        out = {"n_values": len(x), "transform": transform, "method": method, "threshold": thr,
               "first_time": iso(times[0]), "last_time": iso(times[-1])}
        if "d" in payload:
            d = _d_value(payload["d"], "d")
            if work_estimate(method, d, thr, len(x)) > _MAX_WORK:
                raise ValueError("this run is too large for the standard-library helper: raise "
                                 "the threshold, or shorten or downsample the series")
            row, series = evaluate(d, ctx)
            if series is None:
                raise ValueError(row["error"])
            out["result"] = row
            chosen = series
        else:
            until, dv, step, alpha, crit = parse_search(payload["search"])
            if crit == "adf_and_kpss" and kp is None:
                raise ValueError("criterion 'adf_and_kpss' needs the KPSS test: remove 'kpss': false")
            ctx["until"], ctx["alpha"] = until, alpha
            ok = (lambda r: r.get("adf_rejects_unit_root") is True) if crit == "adf" else \
                (lambda r: r.get("adf_rejects_unit_root") is True and r.get("kpss_rejects_stationarity") is False)
            total = sum(work_estimate(method, d, thr, len(x)) for d in dv)
            if total > _MAX_WORK:
                raise ValueError("this search is too large for the standard-library helper: "
                                 "raise the threshold, use fewer d_values, or shorten or "
                                 "downsample the series")
            grid, series_by_d = [], {}
            for d in dv:
                row, series = evaluate(d, ctx)
                grid.append(row)
                series_by_d[d] = series
            passed = [r for r in grid if ok(r)]
            d_star = passed[0]["d"] if passed else None
            stable = None
            for r in reversed(grid):
                if not ok(r):
                    break
                stable = r["d"]
            refined = []
            if d_star is not None and step is not None:
                below = [r["d"] for r in grid if r["d"] < d_star]
                lo = below[-1] if below else None
                if lo is not None:
                    k = 1
                    while lo + k * step < d_star - 1e-12:
                        dd = round(lo + k * step, 10)
                        if work_estimate(method, dd, thr, len(x)) > _MAX_WORK:
                            break
                        row, series = evaluate(dd, ctx)
                        refined.append(row)
                        series_by_d[dd] = series
                        if ok(row):
                            d_star = dd
                            break
                        k += 1
            s = {"until": None if until is None else iso(until), "d_values": dv, "alpha": alpha,
                 "criterion": crit,
                 "rule": ("smallest d with ADF p-value < alpha (AFML 5.6-5.7)" if crit == "adf" else
                          "smallest d with ADF p-value < alpha and KPSS p-value >= alpha"),
                 "until_covers_all": until is None or until >= times[-1],
                 "grid": grid, "d_star": d_star, "d_star_grid": passed[0]["d"] if passed else None,
                 "d_star_stable": stable}
            if refined:
                s["refined"] = refined
            if d_star is not None:
                s["at_d_star"] = next(r for r in grid + refined if r["d"] == d_star)
                s["corr_at_d_star"] = s["at_d_star"]["corr_with_original"]
            one = next((r for r in grid if r["d"] == 1.0 and "corr_with_original" in r), None)
            if one is not None:
                s["corr_at_d_1"] = one["corr_with_original"]
            out["search"] = s
            chosen = series_by_d.get(d_star) if d_star is not None else None
        out["warnings"] = build_warnings(out, len(x))
        if include and chosen is not None:
            out["series"] = chosen
    except (ValueError, TypeError, AttributeError, ZeroDivisionError, OverflowError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
