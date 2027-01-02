#!/usr/bin/env python3
"""Backtest statistics (AFML ch. 14): the numbers a backtest report should carry.

Reads one JSON object on stdin and writes one JSON object on stdout.
Standard library only. Sections (all optional, at least one required):

"positions": {"times": [...], "positions": [...], "prices": [...],
              "capital": 1e6, "cost_per_unit": 0.0}
    General characteristics and performance (14.3, 14.4) from a series of target
    positions (units held from that time until the next) and prices. "times" are
    ISO 8601 dates or datetimes, or numbers in days; strictly increasing.
    P&L per step: pnl_t = pos_(t-1) * (price_t - price_(t-1)) - cost_per_unit * |pos_t - pos_(t-1)|;
    the terminal position is charged its liquidation cost.
    Bets (Snippet 14.1): a bet ends when the position is flattened or flips sign,
    or at the last time. Only segments that hold a non-zero position count as bets.
    Average dollar position = mean of |pos| * price over all steps (used for
    leverage); also reported over the steps with a position.
    Average holding period (Snippet 14.2): the average entry-time pairing
    algorithm, in days, weighted by the units closed. Open units at the end are
    not counted. "capital" (optional): the capital the strategy runs on, for
    leverage, turnover and bet returns.

"returns": {"returns": [...], "periods_per_year": 252, "times": [...] (optional),
            "benchmark": [...], "underlying": [...], "sr_benchmark": 0.0,
            "n_trials": 100, "sr_variance": 0.002}
    Performance, runs and efficiency (14.4, 14.5, 14.7) of per-period returns.
    Annualised return = (prod(1 + r))^(1/y) - 1 with y = T / periods_per_year.
    SR = mean / sd (sd with n - 1) per period; annualised SR = SR * sqrt(a).
    PSR (Bailey and Lopez de Prado, 2012), per period:
        PSR(SR*) = Phi((SR - SR*) sqrt(T - 1) / sqrt(1 - g3 SR + (g4 - 1)/4 SR^2))
    with sample skewness g3 and non-excess kurtosis g4 (population moments).
    DSR (Bailey and Lopez de Prado, 2014): PSR at
        SR* = sqrt(V) ((1 - gamma) Phi^-1(1 - 1/N) + gamma Phi^-1(1 - 1/(N e)))
    "sr_variance" V is the variance of the trials' per-period Sharpe ratios.
    Information ratio: annualised mean / sd of (returns - benchmark).
    Drawdowns: wealth W_t = prod(1 + r) starting at 1. An episode starts at a
    high-water mark followed by a loss and ends when W first exceeds that mark.
    DD = 1 - min / HWM; time under water = time from the HWM to the recovery
    (years if "times" are given, else periods). The unrecovered episode at the
    end counts in DD, and is reported apart for time under water. Percentiles
    are linear (numpy's default).
    HHI concentration (14.5.1) of the positive and negative returns:
        h = (sum(w^2) - 1/n) / (1 - 1/n), w = r / sum(r), defined for n >= 2.
    The hit ratio, average hits and misses, and monthly concentration belong
    to bets: see the "bets" section.

"bets": {"returns": [...], "times": [...]}
    Hit ratio, average return of hits and misses, and HHI of positive, negative
    and monthly counts, for per-bet returns (one entry per bet, time = bet end).

"execution": {"fills": [{"side": 1, "qty": 10, "price": 100.02, "mid": 100.0,
                         "fee": 0.5}, ...], "pnl": 1234.0, "capital": 1e6}
    Implementation shortfall (14.6). side is +1 for a buy and -1 for a sell.
    slippage = side * (price - mid) * qty; traded dollars = price * qty.
    Portfolio turnovers = traded dollars / (2 * capital) (a full turnover sells
    and buys the whole book). "pnl" is the dollar performance after fees and
    slippage. Or give totals: {"fees": f, "slippage": s, "traded": d, "pnl": p,
    "capital": c}.

"classification": {"y_true": [0, 1, ...], "y_pred": [0, 1, ...],
                   "prob": [0.3, 0.8, ...]}
    Accuracy, precision, recall, F1, negative log-loss (14.8). Undefined scores
    are null (scikit-learn returns 0 with a warning). Reports the degenerate
    cases of Table 14.1. "prob" is the predicted probability of label 1.

"attribution": {"returns": {"a": [...], ...}, "weights": {"a": [...], ...},
                "universe_weights": {"a": [...], ...},
                "classes": {"duration": {"a": "short", "b": "long", ...}},
                "periods_per_year": 12}
    PnL attribution by risk class (14.9). For each class and category, the
    portfolio's weights inside the category are rescaled to sum to one and give
    a portfolio index; the universe's weights give a universe index; excess =
    portfolio index - universe index. A category may change over time: give a
    list of labels, one per period, instead of one label. Weights at t apply to
    returns at t (lag them yourself).

"twrr": {"valuations": [{"time": "2024-01-31", "value": 101.0, "flow": 0.0}, ...]}
    GIPS-style time-weighted return. Each row is the portfolio value just before
    an external cash flow, and the flow (in > 0, out < 0) at that time.
        r_k = V_k / (V_(k-1) + F_(k-1)) - 1, linked geometrically;
    annualised over the years between the first and last time (365.25-day
    years). Also the money-weighted return (IRR) of the same flows, for contrast.
    Or "modified_dietz": {"start": t0, "end": t1, "start_value": v0,
    "end_value": v1, "flows": [{"time": t, "amount": x}, ...]}
        MD = (V1 - V0 - sum F) / (V0 + sum w_i F_i), w_i = (D - d_i) / D,
    with d_i days from the start: the daily-weighted approximation.

Errors: {"error": "..."} on stderr, exit 2. Unknown keys are refused.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import date, datetime
from statistics import NormalDist

EULER_GAMMA = 0.5772156649015329
_N = NormalDist()
MAX_OBS = 2_000_000
DAYS_PER_YEAR = 365.25


def _refuse_unknown(section: dict, allowed: set, name: str) -> None:
    extra = sorted(set(section) - allowed)
    if extra:
        raise ValueError(f"{name}: unknown keys {extra}; allowed {sorted(allowed)}")


def _num(x, field: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"{field} must be a finite number")
    return float(x)


def _nums(xs, field: str, min_len: int = 1) -> list:
    if not isinstance(xs, list) or len(xs) < min_len:
        raise ValueError(f"{field} must be a list of at least {min_len} numbers")
    if len(xs) > MAX_OBS:
        raise ValueError(f"{field}: at most {MAX_OBS} values")
    return [_num(v, f"{field}[{i}]") for i, v in enumerate(xs)]


def _to_days(t, field: str) -> float:
    if isinstance(t, (int, float)) and not isinstance(t, bool):
        return _num(t, field)
    if isinstance(t, str):
        try:
            d = datetime.fromisoformat(t.replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(f"{field} must be an ISO 8601 date or a number of days") from None
        if d.tzinfo is not None:
            d = d.replace(tzinfo=None) - d.utcoffset()
        return (d - datetime(1970, 1, 1)).total_seconds() / 86400.0
    raise ValueError(f"{field} must be an ISO 8601 date or a number of days")


def _times(ts, field: str, n: int) -> list:
    if not isinstance(ts, list) or len(ts) != n:
        raise ValueError(f"{field} must be a list of {n} times")
    days = [_to_days(t, f"{field}[{i}]") for i, t in enumerate(ts)]
    for i in range(1, n):
        if days[i] <= days[i - 1]:
            raise ValueError(f"{field} must be strictly increasing (index {i})")
    return days


def _month_key(day: float) -> tuple:
    d = date(1970, 1, 1).fromordinal(date(1970, 1, 1).toordinal() + int(math.floor(day)))
    return d.year, d.month


def _r(x, nd=6):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    return round(x, nd) + 0.0


def _mean(xs):
    return sum(xs) / len(xs)


def _sd(xs):
    n = len(xs)
    if n < 2:
        return None
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))


def _corr(a, b):
    n = len(a)
    if n < 3:
        return None
    ma, mb = _mean(a), _mean(b)
    sab = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    saa = sum((x - ma) ** 2 for x in a)
    sbb = sum((y - mb) ** 2 for y in b)
    if saa == 0 or sbb == 0:
        return None
    return sab / math.sqrt(saa * sbb)


def _percentile(xs, q):
    """Linear interpolation, as numpy.percentile's default."""
    if not xs:
        return None
    s = sorted(xs)
    pos = (len(s) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def hhi(values):
    """AFML 14.5.1 / Snippet 14.3, defined for n >= 2 (the snippet requires n >= 3)."""
    n = len(values)
    if n < 2:
        return None
    tot = sum(values)
    if tot == 0:
        return None
    w2 = sum((v / tot) ** 2 for v in values)
    return (w2 - 1.0 / n) / (1.0 - 1.0 / n)


def _monthly_counts(days):
    keys = [_month_key(d) for d in days]
    (y0, m0), (y1, m1) = min(keys), max(keys)
    counts = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    out = []
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        out.append(counts.get((y, m), 0))
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def moments(xs):
    n = len(xs)
    m = _mean(xs)
    m2 = sum((x - m) ** 2 for x in xs) / n
    if m2 == 0:
        raise ValueError("returns have zero variance")
    m3 = sum((x - m) ** 3 for x in xs) / n
    m4 = sum((x - m) ** 4 for x in xs) / n
    return m3 / m2 ** 1.5, m4 / m2 ** 2


def psr(sr, sr_star, n_obs, skew, kurt):
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if denom <= 0:
        raise ValueError("PSR denominator is not positive; check skew, kurtosis and SR units")
    return _N.cdf((sr - sr_star) * math.sqrt(n_obs - 1) / math.sqrt(denom))


def expected_max_sr(n_trials, sr_variance):
    return math.sqrt(sr_variance) * ((1 - EULER_GAMMA) * _N.inv_cdf(1 - 1.0 / n_trials)
                                     + EULER_GAMMA * _N.inv_cdf(1 - 1.0 / (n_trials * math.e)))


def min_trl(sr, sr_star, skew, kurt, conf=0.95):
    if sr <= sr_star:
        return None
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    return 1 + denom * (_N.inv_cdf(conf) / (sr - sr_star)) ** 2


def drawdowns(wealth, days=None):
    """wealth[0] is the starting value. Returns episodes (start, trough, end index or None)."""
    eps = []
    hwm_i, hwm = 0, wealth[0]
    in_dd, trough_i = False, 0
    for i in range(1, len(wealth)):
        w = wealth[i]
        if w > hwm:
            if in_dd:
                eps.append((hwm_i, trough_i, i))
                in_dd = False
            hwm_i, hwm = i, w
        elif w < hwm:
            if not in_dd:
                in_dd, trough_i = True, i
            elif w < wealth[trough_i]:
                trough_i = i
    if in_dd:
        eps.append((hwm_i, trough_i, None))
    return eps


def _dd_stats(wealth, days, dollars=False):
    eps = drawdowns(wealth, days)
    dds, tuws, open_tuw = [], [], None
    for s, tr, e in eps:
        dd = wealth[s] - wealth[tr] if dollars else 1 - wealth[tr] / wealth[s]
        dds.append(dd)
        end = e if e is not None else len(wealth) - 1
        t = ((days[end] - days[s]) / DAYS_PER_YEAR) if days else (end - s)
        if e is None:
            open_tuw = t
        else:
            tuws.append(t)
    return {"n_episodes": len(eps), "max_drawdown": _r(max(dds) if dds else 0.0),
            "drawdown_95th_percentile": _r(_percentile(dds, 95)),
            "max_time_under_water": _r(max(tuws) if tuws else None),
            "time_under_water_95th_percentile": _r(_percentile(tuws, 95)),
            "open_drawdown": _r(dds[-1]) if eps and eps[-1][2] is None else None,
            "open_time_under_water": _r(open_tuw),
            "time_unit": "years" if days else "periods"}


# ---------------------------------------------------------------- positions
def bet_segments(pos):
    """Snippet 14.1 with the phantom bets removed: (start, end) index pairs of
    segments that end at a flattening, a flip or the last step, and hold a
    non-zero position. The segment (start, end] gets the P&L of steps start+1..end."""
    ends = []
    for i in range(1, len(pos)):
        if (pos[i] == 0 and pos[i - 1] != 0) or pos[i] * pos[i - 1] < 0:
            ends.append(i)
    if not ends or ends[-1] != len(pos) - 1:
        ends.append(len(pos) - 1)
    segs, start = [], 0
    for e in ends:
        held = [pos[j] for j in range(start, e) if pos[j] != 0]
        if held:
            segs.append((start, e, 1 if held[0] > 0 else -1))
        start = e
    return segs


def holding_period(pos, days):
    """Snippet 14.2 (average entry-time pairing), in days."""
    t_entry, num, den = 0.0, 0.0, 0.0
    t0 = days[0]
    for i in range(1, len(pos)):
        dpos = pos[i] - pos[i - 1]
        td = days[i] - t0
        if dpos * pos[i - 1] >= 0:
            if pos[i] != 0:
                t_entry = (t_entry * pos[i - 1] + td * dpos) / pos[i]
        else:
            if pos[i] * pos[i - 1] < 0:
                w = abs(pos[i - 1])
                num += (td - t_entry) * w
                den += w
                t_entry = td
            else:
                w = abs(dpos)
                num += (td - t_entry) * w
                den += w
    return num / den if den > 0 else None


def positions_section(sec):
    _refuse_unknown(sec, {"times", "positions", "prices", "capital", "cost_per_unit"}, "positions")
    pos = _nums(sec.get("positions"), "positions.positions", 2)
    n = len(pos)
    px = _nums(sec.get("prices"), "positions.prices", 2)
    if len(px) != n:
        raise ValueError("positions.prices must have one price per position")
    if any(p <= 0 for p in px):
        raise ValueError("positions.prices must be positive")
    days = _times(sec.get("times"), "positions.times", n)
    cost = _num(sec.get("cost_per_unit", 0.0), "positions.cost_per_unit")
    if cost < 0:
        raise ValueError("positions.cost_per_unit must be >= 0")
    cap = sec.get("capital")
    if cap is not None:
        cap = _num(cap, "positions.capital")
        if cap <= 0:
            raise ValueError("positions.capital must be positive")
    years = (days[-1] - days[0]) / DAYS_PER_YEAR
    warnings = []

    pnl = [0.0] * n
    pnl_long = 0.0
    traded = abs(pos[0]) * px[0]
    fees = cost * abs(pos[0])
    pnl[0] = -cost * abs(pos[0])
    for i in range(1, n):
        g = pos[i - 1] * (px[i] - px[i - 1])
        c = cost * abs(pos[i] - pos[i - 1])
        pnl[i] = g - c
        fees += c
        traded += abs(pos[i] - pos[i - 1]) * px[i]
        if pos[i - 1] > 0:
            pnl_long += g
    liq = cost * abs(pos[-1])
    pnl[-1] -= liq
    fees += liq
    total = sum(pnl)

    segs = bet_segments(pos)
    bet_pnl = [sum(pnl[j] for j in range(s + 1, e + 1)) for s, e, _ in segs]
    if segs:
        bet_pnl[0] += pnl[0] if segs[0][0] == 0 else 0.0
    gross_pos = [abs(p) * x for p, x in zip(pos, px)]
    avg_pos = _mean(gross_pos[:-1]) if n > 1 else gross_pos[0]
    held_pos = [g for g in gross_pos if g > 0]
    avg_held = _mean(held_pos) if held_pos else 0.0
    hits = [b for b in bet_pnl if b > 0]
    misses = [b for b in bet_pnl if b <= 0]
    dprice = [px[i] - px[i - 1] for i in range(1, n)]

    out = {
        "time_range": {"start_days": _r(days[0]), "end_days": _r(days[-1]), "years": _r(years)},
        "n_bets": len(segs),
        "bets_per_year": _r(len(segs) / years) if years > 0 else None,
        "n_trades": sum(1 for i in range(1, n) if pos[i] != pos[i - 1]) + (1 if pos[0] != 0 else 0),
        "ratio_of_longs": _r(sum(1 for s in segs if s[2] > 0) / len(segs)) if segs else None,
        "average_holding_period_days": _r(holding_period(pos, days)),
        "average_dollar_position": _r(avg_pos),
        "average_dollar_position_when_held": _r(avg_held),
        "max_dollar_position": _r(max(gross_pos)),
        "share_of_time_in_market": _r(sum(1 for p in pos[:-1] if p != 0) / (n - 1)),
        "pnl": _r(total),
        "pnl_from_longs_before_costs": _r(pnl_long),
        "costs": _r(fees),
        "hit_ratio": _r(len(hits) / len(bet_pnl)) if bet_pnl else None,
        "average_pnl_hits": _r(_mean(hits)) if hits else None,
        "average_pnl_misses": _r(_mean(misses)) if misses else None,
        "correlation_to_underlying": _r(_corr(pnl[1:], dprice)),
    }
    if cap is not None:
        out["capital"] = cap
        out["leverage"] = _r(avg_pos / cap)
        out["max_position_to_capital"] = _r(max(gross_pos) / cap)
        out["annualized_turnover"] = _r(traded / years / cap) if years > 0 else None
        out["average_return_hits"] = _r(_mean(hits) / cap) if hits else None
        out["average_return_misses"] = _r(_mean(misses) / cap) if misses else None
        if out["leverage"] is not None and out["leverage"] > 1:
            warnings.append(f"Average position is {out['leverage']:.2f} times capital: leverage must be "
                            "funded, and its cost charged (14.3).")
    if avg_held > 0 and max(gross_pos) > 3 * avg_held:
        warnings.append("The largest position is more than 3 times the average position held: check whether "
                        "the result relies on a few extreme bets (14.3).")
    if segs and len(segs) >= 10:
        rl = out["ratio_of_longs"]
        if rl < 0.3 or rl > 0.7:
            warnings.append(f"Ratio of longs is {rl:.2f}. For a long-short strategy meant to be market "
                            "neutral it should be near 0.5 (14.3).")
    c = out["correlation_to_underlying"]
    if c is not None and abs(c) > 0.5:
        warnings.append(f"Correlation to the underlying is {c:.2f}: the strategy is largely holding or "
                        "shorting the underlying (14.3).")
    return out, warnings


# ---------------------------------------------------------------- returns and bets
def _concentration(rets, days):
    pos = [r for r in rets if r >= 0]
    neg = [r for r in rets if r < 0]
    out = {"hhi_positive": _r(hhi(pos)), "hhi_negative": _r(hhi(neg))}
    if days is not None:
        out["hhi_per_month"] = _r(hhi(_monthly_counts(days)))
    return out


def returns_section(sec):
    _refuse_unknown(sec, {"returns", "periods_per_year", "times", "benchmark", "underlying",
                          "sr_benchmark", "n_trials", "sr_variance", "min_trl_confidence"}, "returns")
    r = _nums(sec.get("returns"), "returns.returns", 3)
    n = len(r)
    if any(x <= -1 for x in r):
        raise ValueError("returns.returns must be > -1 (simple returns per period)")
    a = _num(sec.get("periods_per_year", 252), "returns.periods_per_year")
    if a <= 0:
        raise ValueError("returns.periods_per_year must be positive")
    days = _times(sec["times"], "returns.times", n) if "times" in sec else None
    warnings = []

    growth = 1.0
    wealth = [1.0]
    for x in r:
        growth *= 1 + x
        wealth.append(growth)
    years = n / a
    sd = _sd(r)
    if sd == 0:
        raise ValueError("returns have zero variance")
    sr = _mean(r) / sd
    g3, g4 = moments(r)
    sr_star = _num(sec.get("sr_benchmark", 0.0), "returns.sr_benchmark")
    conf = _num(sec.get("min_trl_confidence", 0.95), "returns.min_trl_confidence")
    if not 0 < conf < 1:
        raise ValueError("returns.min_trl_confidence must be in (0, 1)")
    out = {
        "n_obs": n,
        "years": _r(years),
        "total_return": _r(growth - 1),
        "annualized_return": _r(growth ** (1 / years) - 1) if growth > 0 else None,
        "mean": _r(_mean(r), 8),
        "sd": _r(sd, 8),
        "skew": _r(g3),
        "kurtosis": _r(g4),
        "sharpe_per_period": _r(sr),
        "sharpe_annualized": _r(sr * math.sqrt(a)),
        "sr_benchmark_per_period": sr_star,
        "psr": _r(psr(sr, sr_star, n, g3, g4)),
        "min_track_record_length": _r(min_trl(sr, sr_star, g3, g4, conf), 2),
        "positive_share": _r(sum(1 for x in r if x > 0) / n),
        "zero_share": _r(sum(1 for x in r if x == 0) / n),
    }
    if "n_trials" in sec or "sr_variance" in sec:
        nt = sec.get("n_trials")
        if isinstance(nt, bool) or not isinstance(nt, int) or nt < 2:
            raise ValueError("returns.n_trials must be an integer >= 2")
        v = _num(sec.get("sr_variance"), "returns.sr_variance")
        if v <= 0:
            raise ValueError("returns.sr_variance must be positive")
        sr0 = expected_max_sr(nt, v)
        out["dsr"] = _r(psr(sr, sr0, n, g3, g4))
        out["dsr_benchmark_per_period"] = _r(sr0)
        out["dsr_benchmark_annualized"] = _r(sr0 * math.sqrt(a))
        if math.sqrt(v) > 3 * abs(sr) and abs(sr) > 0:
            warnings.append("sr_variance looks large next to the per-period Sharpe ratio: it must be the "
                            "variance of per-period (not annualised) Sharpe ratios across the trials.")
    if "benchmark" in sec:
        b = _nums(sec["benchmark"], "returns.benchmark", n)
        if len(b) != n:
            raise ValueError("returns.benchmark must have one value per return")
        ex = [x - y for x, y in zip(r, b)]
        te = _sd(ex)
        out["information_ratio"] = _r(_mean(ex) / te * math.sqrt(a)) if te else None
        out["tracking_error_annualized"] = _r(te * math.sqrt(a)) if te else None
    if "underlying" in sec:
        u = _nums(sec["underlying"], "returns.underlying", n)
        if len(u) != n:
            raise ValueError("returns.underlying must have one value per return")
        out["correlation_to_underlying"] = _r(_corr(r, u))
        c = out["correlation_to_underlying"]
        if c is not None and abs(c) > 0.5:
            warnings.append(f"Correlation to the underlying is {c:.2f}: the strategy is largely holding or "
                            "shorting the underlying (14.3).")
    dd_days = ([days[0] - (days[1] - days[0])] + days) if days else None
    out["drawdowns"] = _dd_stats(wealth, dd_days)
    out["concentration"] = _concentration(r, None)
    if out["zero_share"] > 0.2:
        warnings.append(f"{out['zero_share']:.0%} of the returns are exactly zero (flat periods). Hit ratio and "
                        "concentration are defined on bets (14.4, 14.5.1): use the bets section for them.")
    if out["psr"] is not None and out["psr"] < 0.95:
        warnings.append(f"PSR is {out['psr']:.3f}, below 0.95: the Sharpe ratio is not significantly above "
                        f"{sr_star} at the 5% level (14.7.4).")
    if "dsr" in out and out["dsr"] < 0.95:
        warnings.append(f"DSR is {out['dsr']:.3f}, below 0.95: after {sec['n_trials']} trials the best Sharpe "
                        "ratio is not significant at the 5% level (14.7.3).")
    if g3 < -1 or g4 > 6:
        warnings.append(f"Skewness {g3:.2f} and kurtosis {g4:.2f}: returns are far from Normal, which the "
                        "annualised Sharpe ratio ignores. Read PSR, the 95th-percentile drawdown and the "
                        "concentration of losses.")
    if n < 24:
        warnings.append(f"Only {n} returns: every statistic here has a wide error.")
    if days is None:
        warnings.append("No times given: drawdown durations are in periods, and no monthly concentration.")
    return out, warnings


def bets_section(sec):
    _refuse_unknown(sec, {"returns", "times"}, "bets")
    r = _nums(sec.get("returns"), "bets.returns", 1)
    days = _times(sec["times"], "bets.times", len(r)) if "times" in sec else None
    hits = [x for x in r if x > 0]
    misses = [x for x in r if x <= 0]
    out = {"n_bets": len(r),
           "hit_ratio": _r(len(hits) / len(r)),
           "average_return_hits": _r(_mean(hits), 8) if hits else None,
           "average_return_misses": _r(_mean(misses), 8) if misses else None,
           "payoff_ratio": _r(_mean(hits) / -_mean(misses)) if hits and misses and _mean(misses) < 0 else None}
    if days is not None and days[-1] > days[0]:
        out["bets_per_year"] = _r(len(r) / ((days[-1] - days[0]) / DAYS_PER_YEAR))
    out.update(_concentration(r, days))
    w = []
    for k, v in (("hhi_positive", "a few large gains"), ("hhi_negative", "a few large losses"),
                 ("hhi_per_month", "a few months")):
        if out.get(k) is not None and out[k] > 0.1:
            w.append(f"{k} = {out[k]:.3f}: results are concentrated in {v} (14.5.1).")
    return out, w


# ---------------------------------------------------------------- execution
def execution_section(sec):
    _refuse_unknown(sec, {"fills", "fees", "slippage", "traded", "pnl", "capital"}, "execution")
    pnl = _num(sec.get("pnl"), "execution.pnl")
    cap = _num(sec.get("capital"), "execution.capital")
    if cap <= 0:
        raise ValueError("execution.capital must be positive")
    if "fills" in sec:
        if any(k in sec for k in ("fees", "slippage", "traded")):
            raise ValueError("execution: give either fills or fees/slippage/traded totals")
        fills = sec["fills"]
        if not isinstance(fills, list) or not fills:
            raise ValueError("execution.fills must be a non-empty list")
        fees = slip = traded = 0.0
        for i, f in enumerate(fills):
            if not isinstance(f, dict):
                raise ValueError(f"execution.fills[{i}] must be an object")
            _refuse_unknown(f, {"side", "qty", "price", "mid", "fee"}, f"execution.fills[{i}]")
            side = f.get("side")
            if side not in (1, -1) or isinstance(side, bool):
                raise ValueError(f"execution.fills[{i}].side must be 1 (buy) or -1 (sell)")
            q = _num(f.get("qty"), f"execution.fills[{i}].qty")
            p = _num(f.get("price"), f"execution.fills[{i}].price")
            m = _num(f.get("mid"), f"execution.fills[{i}].mid")
            fe = _num(f.get("fee", 0.0), f"execution.fills[{i}].fee")
            if q <= 0 or p <= 0 or m <= 0 or fe < 0:
                raise ValueError(f"execution.fills[{i}]: qty, price, mid must be > 0 and fee >= 0")
            fees += fe
            slip += side * (p - m) * q
            traded += p * q
    else:
        fees = _num(sec.get("fees"), "execution.fees")
        slip = _num(sec.get("slippage"), "execution.slippage")
        traded = _num(sec.get("traded"), "execution.traded")
        if fees < 0 or traded <= 0:
            raise ValueError("execution: fees must be >= 0 and traded > 0")
    turnovers = traded / (2 * cap)
    costs = fees + slip
    out = {"fees": _r(fees), "slippage": _r(slip), "traded": _r(traded), "turnovers": _r(turnovers),
           "fees_per_turnover": _r(fees / turnovers),
           "slippage_per_turnover": _r(slip / turnovers),
           "dollar_performance_per_turnover": _r(pnl / turnovers),
           "return_on_execution_costs": _r(pnl / costs) if costs > 0 else None,
           "slippage_bps_of_traded": _r(slip / traded * 1e4, 3)}
    w = []
    roec = out["return_on_execution_costs"]
    if roec is not None and roec < 3:
        w.append(f"Return on execution costs is {roec:.2f}: execution only {max(roec, 0):.1f} times worse "
                 "than assumed would remove the profit. It should be a large multiple (14.6).")
    return out, w


# ---------------------------------------------------------------- classification
def classification_section(sec):
    _refuse_unknown(sec, {"y_true", "y_pred", "prob"}, "classification")
    yt, yp = sec.get("y_true"), sec.get("y_pred")
    for nm, ys in (("y_true", yt), ("y_pred", yp)):
        if not isinstance(ys, list) or not ys or any(v not in (0, 1) or isinstance(v, bool) for v in ys):
            raise ValueError(f"classification.{nm} must be a non-empty list of 0 and 1")
    if len(yt) != len(yp):
        raise ValueError("classification.y_true and y_pred must have the same length")
    n = len(yt)
    tp = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 0)
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec is not None and rec is not None and prec + rec > 0 else (
        0.0 if prec is not None and rec is not None else None)
    out = {"n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
           "base_rate": _r((tp + fn) / n),
           "accuracy": _r((tp + tn) / n), "precision": _r(prec), "recall": _r(rec), "f1": _r(f1)}
    # F1 with the labels switched (14.8, when positives dominate)
    prec0 = tn / (tn + fn) if tn + fn else None
    rec0 = tn / (tn + fp) if tn + fp else None
    out["f1_negative_class"] = _r(2 * prec0 * rec0 / (prec0 + rec0)) if prec0 and rec0 else (
        0.0 if prec0 is not None and rec0 is not None else None)
    degenerate = []
    if tn + fp == 0:
        degenerate.append("observed all 1s")
    if tp + fn == 0:
        degenerate.append("observed all 0s")
    if tn + fn == 0:
        degenerate.append("predicted all 1s")
    if tp + fp == 0:
        degenerate.append("predicted all 0s")
    out["degenerate_cases"] = degenerate
    w = []
    if "prob" in sec:
        pr = _nums(sec["prob"], "classification.prob", n)
        if len(pr) != n or any(p < 0 or p > 1 for p in pr):
            raise ValueError("classification.prob must have one probability in [0, 1] per case")
        eps = 1e-15
        ll = -sum(math.log(min(max(p, eps), 1 - eps)) if y == 1 else math.log(min(max(1 - p, eps), 1 - eps))
                  for y, p in zip(yt, pr)) / n
        out["neg_log_loss"] = _r(-ll)
        br = (tp + fn) / n
        if 0 < br < 1:
            base_ll = -(br * math.log(br) + (1 - br) * math.log(1 - br))
            out["neg_log_loss_base_rate"] = _r(-base_ll)
            if ll >= base_ll:
                w.append("Log-loss is no better than always predicting the base rate: the probabilities "
                         "carry no information (ch. 9).")
    if degenerate:
        w.append("Degenerate case (Table 14.1): " + ", ".join(degenerate) + ". Some scores are undefined (null).")
    br = (tp + fn) / n
    if br > 0.5 and out["f1_negative_class"] is not None:
        w.append(f"Positives are {br:.0%} of cases: accuracy and F1 flatter a classifier that says 1 to "
                 "everything. Read f1_negative_class (14.8).")
    elif br < 0.2 and out["accuracy"] is not None and out["accuracy"] > 0.8:
        w.append(f"Positives are only {br:.0%} of cases: accuracy is high even for a classifier that says 0 "
                 "to everything. Read F1 (14.8).")
    return out, w


# ---------------------------------------------------------------- attribution
def attribution_section(sec):
    _refuse_unknown(sec, {"returns", "weights", "universe_weights", "classes", "periods_per_year"}, "attribution")
    rets, wts, uw, classes = (sec.get(k) for k in ("returns", "weights", "universe_weights", "classes"))
    for nm, d in (("returns", rets), ("weights", wts), ("universe_weights", uw), ("classes", classes)):
        if not isinstance(d, dict) or not d:
            raise ValueError(f"attribution.{nm} must be a non-empty object")
    assets = sorted(rets)
    if sorted(wts) != assets or sorted(uw) != assets:
        raise ValueError("attribution: returns, weights and universe_weights must have the same assets")
    T = None
    R, W, U = {}, {}, {}
    for a in assets:
        R[a] = _nums(rets[a], f"attribution.returns.{a}", 1)
        W[a] = _nums(wts[a], f"attribution.weights.{a}", 1)
        U[a] = _nums(uw[a], f"attribution.universe_weights.{a}", 1)
        T = T or len(R[a])
        if not len(R[a]) == len(W[a]) == len(U[a]) == T:
            raise ValueError(f"attribution: asset {a} needs {T} returns and weights")
    ppy = _num(sec.get("periods_per_year", 12), "attribution.periods_per_year")
    total = [sum(W[a][t] * R[a][t] for a in assets) for t in range(T)]
    out = {"periods": T, "portfolio_total_return_sum": _r(sum(total), 8), "classes": {}}
    w = []
    for cname, mapping in classes.items():
        if not isinstance(mapping, dict) or sorted(mapping) != assets:
            raise ValueError(f"attribution.classes.{cname} must give a category for every asset")
        lab = {}
        for a in assets:
            v = mapping[a]
            if isinstance(v, str):
                lab[a] = [v] * T
            elif isinstance(v, list) and len(v) == T and all(isinstance(x, str) for x in v):
                lab[a] = v
            else:
                raise ValueError(f"attribution.classes.{cname}.{a} must be a label or {T} labels")
        cats = sorted({c for a in assets for c in lab[a]})
        res = {}
        contrib_sum = 0.0
        for c in cats:
            pidx, uidx, contrib, share = [], [], 0.0, []
            for t in range(T):
                mem = [a for a in assets if lab[a][t] == c]
                ws = sum(W[a][t] for a in mem)
                us = sum(U[a][t] for a in mem)
                contrib += sum(W[a][t] * R[a][t] for a in mem)
                share.append(ws)
                pidx.append(sum(W[a][t] * R[a][t] for a in mem) / ws if abs(ws) > 1e-12 else None)
                uidx.append(sum(U[a][t] * R[a][t] for a in mem) / us if abs(us) > 1e-12 else None)
            contrib_sum += contrib
            pairs = [(p, u) for p, u in zip(pidx, uidx) if p is not None and u is not None]
            p_only = [p for p in pidx if p is not None]
            ex = [p - u for p, u in pairs]
            sd_p, sd_e = (_sd(p_only) if len(p_only) > 1 else None), (_sd(ex) if len(ex) > 1 else None)
            res[c] = {"periods_held": len(p_only),
                      "average_weight": _r(_mean(share)),
                      "contribution_sum": _r(contrib, 8),
                      "portfolio_index_mean": _r(_mean(p_only), 8) if p_only else None,
                      "portfolio_index_sharpe_annualized": _r(_mean(p_only) / sd_p * math.sqrt(ppy)) if sd_p else None,
                      "excess_mean": _r(_mean(ex), 8) if ex else None,
                      "information_ratio": _r(_mean(ex) / sd_e * math.sqrt(ppy)) if sd_e else None}
        out["classes"][cname] = res
    if any(sum(W[a][t] for a in assets) < 0 or
           abs(sum(W[a][t] for a in assets)) < 0.2 * sum(abs(W[a][t]) for a in assets) for t in range(T)):
        w.append("Net weights are small next to gross weights (a long-short book): a category whose weights "
                 "net to near zero gives an unstable index. Attribute the long and short books separately.")
    return out, w


# ---------------------------------------------------------------- twrr
def _irr(times, flows, final_time, final_value):
    """Money-weighted return p.a.: sum F_i (1+x)^((T - t_i)/365.25) = V_T, flows into the portfolio > 0."""
    def f(x):
        return sum(F * (1 + x) ** ((final_time - t) / DAYS_PER_YEAR) for t, F in zip(times, flows)) - final_value
    lo, hi = -0.9999, 10.0
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        fm = f(mid)
        if flo * fm <= 0:
            hi = mid
        else:
            lo, flo = mid, fm
    return (lo + hi) / 2


def twrr_section(sec):
    _refuse_unknown(sec, {"valuations"}, "twrr")
    rows = sec.get("valuations")
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("twrr.valuations must be a list of at least 2 rows")
    t, v, fl = [], [], []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"twrr.valuations[{i}] must be an object")
        _refuse_unknown(row, {"time", "value", "flow"}, f"twrr.valuations[{i}]")
        t.append(_to_days(row.get("time"), f"twrr.valuations[{i}].time"))
        v.append(_num(row.get("value"), f"twrr.valuations[{i}].value"))
        fl.append(_num(row.get("flow", 0.0), f"twrr.valuations[{i}].flow"))
    for i in range(1, len(t)):
        if t[i] <= t[i - 1]:
            raise ValueError("twrr.valuations times must be strictly increasing")
    if v[0] + fl[0] <= 0:
        raise ValueError("twrr: the first value plus its flow must be positive")
    sub = []
    link = 1.0
    for i in range(1, len(t)):
        base = v[i - 1] + fl[i - 1]
        if base <= 0:
            raise ValueError(f"twrr: value plus flow at row {i - 1} is not positive")
        r = v[i] / base - 1
        sub.append(_r(r))
        link *= 1 + r
    years = (t[-1] - t[0]) / DAYS_PER_YEAR
    mwr = _irr(t[:-1], [v[0] + fl[0]] + fl[1:-1], t[-1], v[-1] + 0.0)
    out = {"sub_period_returns": sub, "twr": _r(link - 1), "years": _r(years),
           "twr_annualized": _r(link ** (1 / years) - 1) if years >= 1 else None,
           "mwr_annualized": _r(mwr)}
    w = []
    if years < 1:
        w.append("Less than a year: GIPS does not allow annualising returns for periods under a year.")
    if mwr is not None and years >= 1 and abs(mwr - out["twr_annualized"]) > 0.02:
        w.append("Time-weighted and money-weighted returns differ by more than 2 points a year: the timing "
                 "of the cash flows mattered. TWR measures the manager; MWR measures the investor's outcome.")
    return out, w


def dietz_section(sec):
    _refuse_unknown(sec, {"start", "end", "start_value", "end_value", "flows"}, "modified_dietz")
    t0 = _to_days(sec.get("start"), "modified_dietz.start")
    t1 = _to_days(sec.get("end"), "modified_dietz.end")
    if t1 <= t0:
        raise ValueError("modified_dietz.end must be after start")
    v0 = _num(sec.get("start_value"), "modified_dietz.start_value")
    v1 = _num(sec.get("end_value"), "modified_dietz.end_value")
    flows = sec.get("flows", [])
    if not isinstance(flows, list):
        raise ValueError("modified_dietz.flows must be a list")
    D = t1 - t0
    sf = swf = 0.0
    for i, f in enumerate(flows):
        if not isinstance(f, dict):
            raise ValueError(f"modified_dietz.flows[{i}] must be an object")
        _refuse_unknown(f, {"time", "amount"}, f"modified_dietz.flows[{i}]")
        ti = _to_days(f.get("time"), f"modified_dietz.flows[{i}].time")
        if not t0 <= ti <= t1:
            raise ValueError(f"modified_dietz.flows[{i}].time must be within the period")
        a = _num(f.get("amount"), f"modified_dietz.flows[{i}].amount")
        sf += a
        swf += (D - (ti - t0)) / D * a
    denom = v0 + swf
    if denom <= 0:
        raise ValueError("modified_dietz: average capital is not positive")
    out = {"return": _r((v1 - v0 - sf) / denom), "average_capital": _r(denom), "net_flows": _r(sf)}
    w = []
    if v0 > 0 and abs(sf) > 0.1 * v0:
        w.append("Flows exceed 10% of the starting value: Modified Dietz is an approximation here; value the "
                 "portfolio at each large flow and use twrr (GIPS requires valuation at large cash flows).")
    return out, w


SECTIONS = {"positions": positions_section, "returns": returns_section, "bets": bets_section,
            "execution": execution_section, "classification": classification_section,
            "attribution": attribution_section, "twrr": twrr_section, "modified_dietz": dietz_section}


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            raise ValueError("input must be a JSON object")
        _refuse_unknown(payload, set(SECTIONS), "input")
        if not payload:
            raise ValueError(f"give at least one section: {sorted(SECTIONS)}")
        out, warnings = {}, []
        for name, fn in SECTIONS.items():
            if name in payload:
                if not isinstance(payload[name], dict):
                    raise ValueError(f"{name} must be an object")
                res, w = fn(payload[name])
                out[name] = res
                warnings += [f"{name}: {x}" for x in w]
        out["warnings"] = warnings
    except (ValueError, TypeError, json.JSONDecodeError) as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        return 2
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
