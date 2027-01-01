#!/usr/bin/env python3
"""Checks for the errors in AFML ch. 11: a backtest review, a trial log, and
outlier and single-instrument concentration of the PnL.

Reads one JSON object on stdin and writes one JSON object on stdout.
Standard library only. Sections (all optional, at least one required):

"review": {"answers": {"<check>": true | false | null, ...}}
    One answer per check below; true means the backtest passes it, false
    that it fails, null (or leaving the key out) that it was not checked.
    Unknown check names are refused. The output lists the problems, the
    checks not done, the ones passed, and the skills to run next (in the
    order of the checks). The checks and their sources are in CHECKS.

"trials": {"log": [{"id": "v1", "sharpe": 0.05, "n_obs": 1000,
                    "after_result": false, "instrument": "A",
                    "skew": -0.2, "kurtosis": 4.0}, ...],
           "selected": "v7"}
    Every backtest run on the dataset, the discarded ones included. "sharpe"
    is per period (not annualised), all at the same frequency. "after_result"
    is true when this variant was made after looking at an earlier backtest
    (Snippet 11.1). "instrument", "skew" and "kurtosis" (non-excess, normal
    = 3) are optional; skew and kurtosis are used only for the selected trial.
    Reports N, the variance V of the Sharpe ratios across trials (n - 1
    denominator), and the Sharpe ratio expected from the best of N trials with
    no skill (Bailey and Lopez de Prado, 2014):
        E[max SR] = sqrt(V) * ((1 - g) * Phi^-1(1 - 1/N) + g * Phi^-1(1 - 1/(N e))),
        g = 0.5772156649 (Euler-Mascheroni).
    Also the selected trial's rank, and a "sharpe" section ready for
    selection-bias-check's selection.py (Deflated Sharpe Ratio).

"pnl": {"returns": [...]}                                  or
"pnl": {"by_instrument": {"A": [...], "B": [...], ...}}    (or both)
    Per-period returns (or PnL) in time order. For "returns": the share of
    the total made in the best 1% and 5% of periods, the total, mean and
    Sharpe ratio (per period) without them, and the fewest best periods whose
    removal takes the total to zero or below. The k best periods are the k
    largest values (ties in input order); k = ceil(share * n). For
    "by_instrument": each instrument's total and share of the overall total,
    and the total without the best instrument.
"""

from __future__ import annotations

import json
import math
import sys
from statistics import NormalDist

MAX_TRIALS = 100_000
MAX_OBS = 2_000_000
EULER_GAMMA = 0.5772156649015329
_N = NormalDist()

# key, question (passing answer is true), source in the book, skill to run
CHECKS = [
    ("universe_point_in_time",
     "The universe at each date is the one known then, including assets later delisted or bankrupt",
     "11.2 sin 1, survivorship bias", "universe-and-data-audit"),
    ("data_timestamped_when_public",
     "Every input is stamped with the time it became public (release dates, distribution delays, backfill corrections)",
     "11.2 sin 2, look-ahead bias", "point-in-time-audit"),
    ("executable_prices",
     "Trades are filled at prices available after the signal was computed, not at the price used to compute it",
     "11.2 sin 2, look-ahead bias (exercise 11.2)", "point-in-time-audit"),
    ("hypothesis_before_backtest",
     "The economic reason for the strategy was written down before the backtest was run",
     "11.2 sin 3, storytelling; 11.4", "claim-to-test"),
    ("mechanism_not_just_correlation",
     "There is a causal mechanism, not only a correlation (exercise 11.3)",
     "11.2, confusing correlation with causation", "claim-to-test"),
    ("test_data_untouched",
     "The test data was not used to train, select or tune the model",
     "11.2 sin 4, data mining and data snooping", "purged-cross-validation"),
    ("costs_modelled",
     "Transaction costs (fees, spread, market impact) are in the backtest",
     "11.2 sin 5, transaction costs", "cost-and-turnover"),
    ("pnl_not_from_few_outliers",
     "The result does not depend on a few extreme periods (run the pnl section)",
     "11.2 sin 6, outliers", "backtest-pitfalls"),
    ("shorting_costs_modelled",
     "Short positions pay borrow costs and are limited to what could be borrowed (or there are no shorts)",
     "11.2 sin 7, shorting", "cost-and-turnover"),
    ("funding_costs_modelled",
     "Funding costs of the positions are in the backtest",
     "11.2, ignoring funding costs", "cost-and-turnover"),
    ("stop_outs_and_margin_modelled",
     "Stop-out limits and margin calls are simulated",
     "11.2, ignoring stop-out limits or margin calls", "return-robustness"),
    ("standard_performance_metrics",
     "Performance is computed by a standard method (ch. 14)",
     "11.2, non-standard performance method", "return-robustness"),
    ("risk_metrics_reported",
     "Drawdowns, tails and exposures are reported, not only returns",
     "11.2, hidden risks; returns only", "return-robustness"),
    ("period_representative",
     "The sample period was not chosen after seeing results, and the result holds across years and regimes",
     "11.2, unrepresentative period (exercise 11.4)", "return-robustness"),
    ("universe_wide_model",
     "The model was developed for an asset class or universe, not for one security",
     "11.5 recommendation 1", "backtest-pitfalls"),
    ("bagging_checked",
     "Bagging the model does not make the strategy worse",
     "11.5 recommendation 2", "ensemble-methods"),
    ("research_done_before_backtest",
     "Labels, weights, features, model and bet sizing were fixed before the first backtest",
     "11.4; 11.5 recommendation 3", "backtest-pitfalls"),
    ("all_trials_recorded",
     "Every backtest run on this dataset is recorded, so the Sharpe ratio can be deflated and PBO estimated",
     "11.5 recommendation 4", "selection-bias-check"),
    ("scenarios_tested",
     "The strategy was tested on many scenarios or paths, not only on the one historical path",
     "11.5 recommendation 5", "purged-cross-validation"),
    ("no_changes_after_backtest",
     "The model was not adjusted after seeing a backtest; a failed backtest meant starting over",
     "11.4; 11.5 recommendation 6; Snippet 11.1", "backtest-pitfalls"),
    ("selected_by_pbo_not_single_path",
     "The strategy was chosen with a procedure that estimates overfitting (PBO by CSCV), not by one walk-forward path",
     "11.6", "selection-bias-check"),
]
_CHECK_KEYS = [c[0] for c in CHECKS]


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


def _series(v, field):
    if not isinstance(v, list):
        raise InputError(f"{field} must be a list of numbers")
    if len(v) < 2:
        raise InputError(f"{field} needs at least 2 values")
    if len(v) > MAX_OBS:
        raise InputError(f"{field} has more than {MAX_OBS} values")
    return [_num(x, f"{field}[{i}]") for i, x in enumerate(v)]


def _r(x, d=6):
    return None if x is None else round(x, d)


def _mean_sd(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, None
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var)


def _sharpe(xs):
    m, sd = _mean_sd(xs) if xs else (None, None)
    if m is None or sd is None or sd == 0:
        return None
    return m / sd


# ---------------------------------------------------------------- review

def run_review(sec, warnings):
    _refuse_unknown(sec, {"answers"}, "review")
    ans = sec.get("answers")
    _refuse_unknown(ans, _CHECK_KEYS, "review.answers")
    for k, v in ans.items():
        if v is not None and not isinstance(v, bool):
            raise InputError(f"review.answers.{k} must be true, false or null")
    problems, unchecked, passed, skills = [], [], [], []
    for key, question, source, skill in CHECKS:
        v = ans.get(key)
        item = {"check": key, "question": question, "source": source, "skill": skill}
        if v is True:
            passed.append(key)
            continue
        (problems if v is False else unchecked).append(item)
        if skill not in skills:
            skills.append(skill)
    if unchecked:
        warnings.append(f"{len(unchecked)} of {len(CHECKS)} checks were not answered; "
                        "an unchecked item is not a pass.")
    return {"n_checks": len(CHECKS), "n_problems": len(problems),
            "n_not_checked": len(unchecked), "n_passed": len(passed),
            "problems": problems, "not_checked": unchecked, "passed": passed,
            "run_next": skills}


# ---------------------------------------------------------------- trials

def expected_max_sharpe(n, var):
    """Expected maximum of n Sharpe ratios with mean 0 and variance var."""
    if n < 2:
        return None
    a = _N.inv_cdf(1.0 - 1.0 / n)
    b = _N.inv_cdf(1.0 - 1.0 / (n * math.e))
    return math.sqrt(var) * ((1.0 - EULER_GAMMA) * a + EULER_GAMMA * b)


def run_trials(sec, warnings):
    _refuse_unknown(sec, {"log", "selected"}, "trials")
    log = sec.get("log")
    if not isinstance(log, list) or not log:
        raise InputError("trials.log must be a non-empty list")
    if len(log) > MAX_TRIALS:
        raise InputError(f"trials.log has more than {MAX_TRIALS} entries")
    ids, rows = set(), []
    for i, e in enumerate(log):
        w = f"trials.log[{i}]"
        _refuse_unknown(e, {"id", "sharpe", "n_obs", "after_result", "instrument",
                            "skew", "kurtosis"}, w)
        tid = e.get("id")
        if not isinstance(tid, str) or not tid:
            raise InputError(f"{w}.id must be a non-empty string")
        if tid in ids:
            raise InputError(f"{w}.id {tid!r} is repeated")
        ids.add(tid)
        if "sharpe" not in e:
            raise InputError(f"{w}.sharpe is required")
        sr = _num(e["sharpe"], f"{w}.sharpe")
        n_obs = e.get("n_obs")
        if n_obs is not None and (isinstance(n_obs, bool) or not isinstance(n_obs, int) or n_obs < 2):
            raise InputError(f"{w}.n_obs must be an integer >= 2")
        after = e.get("after_result", None)
        if after is not None and not isinstance(after, bool):
            raise InputError(f"{w}.after_result must be true, false or null")
        inst = e.get("instrument")
        if inst is not None and not isinstance(inst, str):
            raise InputError(f"{w}.instrument must be a string")
        skew = _num(e["skew"], f"{w}.skew") if e.get("skew") is not None else None
        kurt = _num(e["kurtosis"], f"{w}.kurtosis") if e.get("kurtosis") is not None else None
        if kurt is not None and kurt < 1:
            raise InputError(f"{w}.kurtosis must be >= 1 (non-excess; normal = 3)")
        rows.append({"id": tid, "sr": sr, "n_obs": n_obs, "after": after, "inst": inst,
                     "skew": skew, "kurt": kurt})
    sel_id = sec.get("selected")
    if sel_id is None:
        sel = max(rows, key=lambda r: r["sr"])
        warnings.append("No trial was named as selected; the one with the highest Sharpe ratio is used.")
    else:
        sel = next((r for r in rows if r["id"] == sel_id), None)
        if sel is None:
            raise InputError(f"trials.selected {sel_id!r} is not an id in the log")

    n = len(rows)
    srs = [r["sr"] for r in rows]
    mean_sr, sd_sr = _mean_sd(srs)
    var_sr = None if sd_sr is None else sd_sr ** 2
    e_max = expected_max_sharpe(n, var_sr) if var_sr else None
    rank = 1 + sum(1 for s in srs if s > sel["sr"])
    n_after = sum(1 for r in rows if r["after"] is True)
    n_after_unknown = sum(1 for r in rows if r["after"] is None)
    insts = sorted({r["inst"] for r in rows if r["inst"] is not None})
    out = {"n_trials": n, "mean_sharpe": _r(mean_sr), "sharpe_variance": _r(var_sr, 8),
           "expected_max_sharpe_no_skill": _r(e_max),
           "selected": {"id": sel["id"], "sharpe": _r(sel["sr"]), "rank": rank,
                        "above_expected_max": None if e_max is None else sel["sr"] > e_max,
                        "instrument": sel["inst"]},
           "n_after_result": n_after, "n_after_result_unknown": n_after_unknown,
           "n_instruments": len(insts)}
    if n < 2:
        warnings.append("Only one trial is logged. If more were run, log them all: "
                        "the count is what the Sharpe ratio is deflated by.")
    elif var_sr == 0:
        warnings.append("All trials have the same Sharpe ratio; the expected maximum is not defined.")
    if e_max is not None and sel["sr"] <= e_max:
        warnings.append(f"The selected Sharpe ratio ({sel['sr']:.4g} per period) is not above "
                        f"what the best of {n} trials with no skill would show ({e_max:.4g}).")
    if n_after:
        warnings.append(f"{n_after} of {n} trials were made after looking at a backtest "
                        "(Snippet 11.1): the backtest was used as a research tool.")
    if len(insts) > 1 and sel["inst"] is not None:
        warnings.append(f"The selected trial is on one instrument ({sel['inst']}) of {len(insts)} "
                        "tried; a result found on one security only is likely a false discovery (11.5).")
    if sel["n_obs"] is not None and n >= 2 and var_sr:
        handoff = {"sr": _r(sel["sr"], 8), "n_obs": sel["n_obs"],
                   "skew": sel["skew"] if sel["skew"] is not None else 0.0,
                   "kurtosis": sel["kurt"] if sel["kurt"] is not None else 3.0,
                   "n_trials": n, "sr_variance": _r(var_sr, 10)}
        out["selection_bias_check_input"] = {"sharpe": handoff}
        if sel["skew"] is None or sel["kurt"] is None:
            warnings.append("The selected trial has no skew or kurtosis; the hand-off assumes "
                            "normal returns (skew 0, kurtosis 3). Give them, or pass the returns to selection.py.")
    else:
        warnings.append("Give n_obs for the selected trial (and at least two trials) to get the "
                        "hand-off input for selection-bias-check.")
    return out


# ---------------------------------------------------------------- pnl

def _drop_best(xs, k):
    order = sorted(range(len(xs)), key=lambda i: (-xs[i], i))
    drop = set(order[:k])
    return [x for i, x in enumerate(xs) if i not in drop], [xs[i] for i in order[:k]]


def _outliers(xs):
    n = len(xs)
    total = sum(xs)
    out = {"n_periods": n, "total": _r(total), "mean": _r(total / n), "sharpe": _r(_sharpe(xs))}
    for share in (0.01, 0.05):
        k = math.ceil(share * n)
        rest, best = _drop_best(xs, k)
        key = f"without_best_{int(share * 100)}pct"
        out[key] = {"periods_removed": k,
                    "share_of_total": _r(sum(best) / total) if total > 0 else None,
                    "total": _r(sum(rest)),
                    "mean": _r(sum(rest) / len(rest)) if rest else None,
                    "sharpe": _r(_sharpe(rest))}
    if total > 0:
        desc = sorted(xs, reverse=True)
        acc, k = total, 0
        while acc > 0 and k < n:
            acc -= desc[k]
            k += 1
        out["best_periods_to_zero"] = k
        out["best_periods_to_zero_share"] = _r(k / n)
    else:
        out["best_periods_to_zero"] = None
        out["best_periods_to_zero_share"] = None
    return out


def run_pnl(sec, warnings):
    _refuse_unknown(sec, {"returns", "by_instrument"}, "pnl")
    if "returns" not in sec and "by_instrument" not in sec:
        raise InputError("pnl needs returns or by_instrument")
    out = {}
    if "returns" in sec:
        xs = _series(sec["returns"], "pnl.returns")
        o = _outliers(xs)
        out["returns"] = o
        if o["total"] <= 0:
            warnings.append("The total PnL is not positive.")
        elif o["best_periods_to_zero_share"] <= 0.01:
            warnings.append(f"Removing the best {o['best_periods_to_zero']} of {len(xs)} periods "
                            "(1% or fewer) takes the total to zero: the result rests on a few outliers (sin 6).")
        elif o["best_periods_to_zero_share"] <= 0.05:
            warnings.append(f"Removing the best {o['best_periods_to_zero']} of {len(xs)} periods "
                            "(5% or fewer) takes the total to zero.")
    if "by_instrument" in sec:
        bi = sec["by_instrument"]
        if not isinstance(bi, dict) or len(bi) < 2:
            raise InputError("pnl.by_instrument must map at least 2 instruments to return lists")
        totals = {k: sum(_series(v, f"pnl.by_instrument.{k}")) for k, v in bi.items()}
        grand = sum(totals.values())
        order = sorted(totals, key=lambda k: (-totals[k], k))
        best = order[0]
        rows = [{"instrument": k, "total": _r(totals[k]),
                 "share_of_total": _r(totals[k] / grand) if grand > 0 else None} for k in order]
        without = grand - totals[best]
        out["by_instrument"] = {"n_instruments": len(totals), "total": _r(grand),
                                "n_positive": sum(1 for v in totals.values() if v > 0),
                                "instruments": rows, "best": best,
                                "total_without_best": _r(without)}
        if grand > 0 and without <= 0:
            warnings.append(f"Without {best} the total PnL is not positive: one instrument carries "
                            "the result (11.5, recommendation 1).")
        elif grand > 0 and totals[best] / grand > 0.5 and len(totals) >= 3:
            warnings.append(f"{best} makes more than half of the total PnL of {len(totals)} instruments.")
    return out


def main(payload):
    _refuse_unknown(payload, {"review", "trials", "pnl"}, "input")
    if not any(k in payload for k in ("review", "trials", "pnl")):
        raise InputError("provide at least one of review, trials, pnl")
    warnings, out = [], {}
    if "review" in payload:
        out["review"] = run_review(payload["review"], warnings)
    if "trials" in payload:
        out["trials"] = run_trials(payload["trials"], warnings)
    if "pnl" in payload:
        out["pnl"] = run_pnl(payload["pnl"], warnings)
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
