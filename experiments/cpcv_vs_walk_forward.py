#!/usr/bin/env python3
"""Walk-forward vs. combinatorial purged cross-validation (CPCV) for model selection.

A simulation with a known truth, for use case 24.  Needs numpy (the skills'
helpers don't); the splits come from the repo's standard-library helper
skills/purged-cross-validation/scripts/purged_cv.py.

Design (fixed before any result was seen):

  Data     T = 2,000 daily observations.  10 features x_j ~ N(0, 1), iid.
           Next-day return r = b * x_1 + e, e ~ N(0, 1%).  The label of
           observation t spans [t, t+1] (fixed horizon 1).
  Search   55 variants: every OLS model (with intercept) on 1 or 2 of the 10
           features.  Position = sign of the forecast; P&L = position * r.
  Methods  Walk-forward: 10 contiguous folds, expanding window, fold 0 never
           tested, so one path over 1,800 observations.
           CPCV: 10 groups, 2 in test, embargo 1% (20 observations): 45
           splits and 9 paths over all 2,000 observations.
           Each method scores every variant (walk-forward: the Sharpe ratio of
           its path; CPCV: the mean Sharpe ratio of its 9 paths) and selects
           the best.
  Truth    The selected variant is refitted on all 2,000 observations and
           traded on 2,000 new observations from the process that follows.
  Scenarios
           A  no signal: b = 0.
           B  stable weak signal in x_1: b = 0.0791% (sign(x_1) alone has an
              annualised Sharpe ratio of about 1).
           C  signal that stops: b as in B for the first 1,000 observations,
              0 afterwards and in the new observations.
  Repeats  200 per scenario, seed = 1000 * scenario + repeat.

Also reported (added after the first run, on the same data): paired
differences between the methods, and the Probability of Backtest Overfitting
(CSCV, 10 blocks) of the 55 variants' walk-forward path returns, computed by
the repo helper skills/selection-bias-check/scripts/selection.py.

Sharpe ratios are annualised with sqrt(252).  Output: one JSON object.
Usage:  python3 experiments/cpcv_vs_walk_forward.py [repeats] > out.json
"""

import itertools
import json
import math
import os
import subprocess
import sys

import numpy as np

T = 2000
T_NEW = 2000
N_FEAT = 10
SIGMA = 0.01
B_SIGNAL = 0.000791
N_GROUPS, N_TEST_GROUPS = 10, 2
WF_FOLDS = 10
EMBARGO_FRACTION = 0.01
ANN = math.sqrt(252)
HERE = os.path.dirname(os.path.abspath(__file__))
HELPER = os.path.join(HERE, "..", "skills", "purged-cross-validation", "scripts", "purged_cv.py")
PBO_HELPER = os.path.join(HERE, "..", "skills", "selection-bias-check", "scripts", "selection.py")

CONFIGS = [(j,) for j in range(N_FEAT)] + list(itertools.combinations(range(N_FEAT), 2))
SCENARIOS = {"A": "no signal", "B": "stable weak signal", "C": "signal stops halfway"}


def helper_splits(split):
    payload = {"fixed_horizon": {"n_observations": T, "horizon": 1},
               "split": dict(split, return_indices=True)}
    res = subprocess.run([sys.executable, "-I", HELPER], input=json.dumps(payload),
                         capture_output=True, text=True, check=True)
    return json.loads(res.stdout)["split"]


def pbo(pnl):
    """PBO (CSCV, 10 blocks) of the variants' walk-forward path returns, by the repo helper."""
    payload = {"pbo": {"n_blocks": 10, "returns": {f"v{c:02d}": [float(v) for v in pnl[c]]
                                                   for c in range(len(pnl))}}}
    res = subprocess.run([sys.executable, "-I", PBO_HELPER], input=json.dumps(payload),
                         capture_output=True, text=True, check=True)
    return json.loads(res.stdout)["pbo"]["pbo"]


def expand(ranges):
    return np.concatenate([np.arange(a, b + 1) for a, b in ranges])


def sharpe(x):
    sd = x.std(ddof=1)
    return float(x.mean() / sd * ANN) if sd > 0 else 0.0


def simulate(rng, scenario, n, future):
    x = rng.standard_normal((n, N_FEAT))
    b = np.zeros(n)
    if scenario == "B":
        b[:] = B_SIGNAL
    elif scenario == "C" and not future:
        b[: n // 2] = B_SIGNAL
    r = b * x[:, 0] + SIGMA * rng.standard_normal(n)
    return x, r


def fit_predict(z_train, y_train, z_test):
    """OLS for every variant from one Gram matrix; returns positions (variants x test)."""
    zz = z_train.T @ z_train
    zy = z_train.T @ y_train
    pos = np.empty((len(CONFIGS), z_test.shape[0]))
    for c, cfg in enumerate(CONFIGS):
        cols = [0] + [j + 1 for j in cfg]
        beta = np.linalg.solve(zz[np.ix_(cols, cols)], zy[cols])
        pos[c] = np.sign(z_test[:, cols] @ beta)
    return pos


def has_signal(cfg):
    return 0 in cfg


def one_repeat(scenario, seed, wf, cpcv, keep_detail=False):
    rng = np.random.default_rng(seed)
    x, r = simulate(rng, scenario, T, future=False)
    z = np.column_stack([np.ones(T), x])
    # walk-forward: one path
    wf_pnl = np.zeros((len(CONFIGS), 0))
    for s in wf["splits"]:
        tr, te = expand(s["train_ranges"]), expand(s["test_ranges"])
        wf_pnl = np.hstack([wf_pnl, fit_predict(z[tr], r[tr], z[te]) * r[te]])
    wf_score = np.array([sharpe(p) for p in wf_pnl])
    # CPCV: positions per split, then paths
    split_pos = []
    for s in cpcv["splits"]:
        tr, te = expand(s["train_ranges"]), expand(s["test_ranges"])
        full = np.full((len(CONFIGS), T), np.nan)
        full[:, te] = fit_predict(z[tr], r[tr], z[te])
        split_pos.append(full)
    groups = cpcv["groups"]
    path_sr = np.empty((len(CONFIGS), cpcv["n_paths"]))
    for p, path in enumerate(cpcv["paths"]):
        pos = np.full((len(CONFIGS), T), np.nan)
        for grp, split_i in path:
            lo, hi = groups[grp]
            pos[:, lo:hi + 1] = split_pos[split_i][:, lo:hi + 1]
        pnl = pos * r
        path_sr[:, p] = [sharpe(v) for v in pnl]
    cpcv_score = path_sr.mean(axis=1)
    # truth: refit on all T, trade T_NEW new observations
    xn, rn = simulate(rng, scenario, T_NEW, future=True)
    zn = np.column_stack([np.ones(T_NEW), xn])
    new_sr = np.array([sharpe(p) for p in fit_predict(z, r, zn) * rn])
    out = {"pbo": pbo(wf_pnl)}
    for name, score in (("walk_forward", wf_score), ("cpcv", cpcv_score)):
        c = int(np.argmax(score))
        rec = {"variant": c, "score": float(score[c]), "new_sharpe": float(new_sr[c]),
               "has_signal_feature": has_signal(CONFIGS[c])}
        if name == "cpcv":
            rec["paths_min"] = float(path_sr[c].min())
            rec["paths_max"] = float(path_sr[c].max())
            rec["paths_positive"] = int((path_sr[c] > 0).sum())
        out[name] = rec
    if keep_detail:
        c = out["walk_forward"]["variant"]
        out["detail"] = {
            "wf_winner_cpcv_paths": [round(float(v), 3) for v in path_sr[c]],
            "wf_pnl_all_variants": wf_pnl,
            "median_wf_score": float(np.median(wf_score)),
            "median_cpcv_score": float(np.median(cpcv_score)),
        }
    return out


def summarise(rows, method):
    sel = [row[method] for row in rows]
    score = np.array([s["score"] for s in sel])
    new = np.array([s["new_sharpe"] for s in sel])
    gap = score - new
    res = {
        "mean_selected_score": round(float(score.mean()), 3),
        "mean_new_sharpe": round(float(new.mean()), 3),
        "mean_optimism": round(float(gap.mean()), 3),
        "optimism_se": round(float(gap.std(ddof=1) / math.sqrt(len(gap))), 3),
        "share_new_sharpe_positive": round(float((new > 0).mean()), 3),
        "share_selected_with_signal_feature": round(float(np.mean([s["has_signal_feature"] for s in sel])), 3),
    }
    if method == "cpcv":
        res["mean_winner_path_min"] = round(float(np.mean([s["paths_min"] for s in sel])), 3)
        res["mean_winner_path_max"] = round(float(np.mean([s["paths_max"] for s in sel])), 3)
        pos = np.array([s["paths_positive"] for s in sel])
        res["mean_winner_paths_positive"] = round(float(pos.mean()), 3)
        res["share_winner_all_paths_positive"] = round(float((pos == 9).mean()), 3)
    return res


def paired(rows):
    """Walk-forward minus CPCV, repeat by repeat (both use the same data)."""
    d = np.array([(r["walk_forward"]["score"] - r["walk_forward"]["new_sharpe"])
                  - (r["cpcv"]["score"] - r["cpcv"]["new_sharpe"]) for r in rows])
    dn = np.array([r["walk_forward"]["new_sharpe"] - r["cpcv"]["new_sharpe"] for r in rows])
    wf_s = [r["walk_forward"]["has_signal_feature"] for r in rows]
    cp_s = [r["cpcv"]["has_signal_feature"] for r in rows]
    return {
        "optimism_diff_mean": round(float(d.mean()), 3),
        "optimism_diff_se": round(float(d.std(ddof=1) / math.sqrt(len(d))), 3),
        "new_sharpe_diff_mean": round(float(dn.mean()), 3),
        "new_sharpe_diff_se": round(float(dn.std(ddof=1) / math.sqrt(len(dn))), 3),
        "signal_only_walk_forward": int(sum(a and not b for a, b in zip(wf_s, cp_s))),
        "signal_only_cpcv": int(sum(b and not a for a, b in zip(wf_s, cp_s))),
    }


def main():
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    wf = helper_splits({"scheme": "walk_forward", "n_splits": WF_FOLDS})
    cpcv = helper_splits({"scheme": "cpcv", "n_groups": N_GROUPS, "n_test_groups": N_TEST_GROUPS,
                          "embargo": {"fraction": EMBARGO_FRACTION}})
    result = {
        "settings": {"T": T, "T_new": T_NEW, "features": N_FEAT, "variants": len(CONFIGS),
                     "sigma": SIGMA, "b_signal": B_SIGNAL, "repeats": repeats,
                     "walk_forward": {"folds": WF_FOLDS, "tested": wf["n_splits"]},
                     "cpcv": {"groups": N_GROUPS, "test_groups": N_TEST_GROUPS,
                              "splits": cpcv["n_splits"], "paths": cpcv["n_paths"],
                              "embargo_fraction": EMBARGO_FRACTION,
                              "train_fraction_min": cpcv["train_fraction"]["min"]}},
        "scenarios": {},
    }
    for si, (key, label) in enumerate(SCENARIOS.items()):
        rows = [one_repeat(key, 1000 * si + i, wf, cpcv, keep_detail=(i == 0)) for i in range(repeats)]
        both_same = float(np.mean([r["walk_forward"]["variant"] == r["cpcv"]["variant"] for r in rows]))
        first = rows[0]
        detail = first.pop("detail")
        wf_pnl = detail.pop("wf_pnl_all_variants")
        pbo_input = {"pbo": {"n_blocks": 10, "returns": {
            f"v{c}": [float(v) for v in wf_pnl[c]] for c in range(len(CONFIGS))}}}
        if key == "A":
            with open("pbo_input_A0.json", "w") as fh:  # current directory
                json.dump(pbo_input, fh)
        result["scenarios"][key] = {
            "label": label,
            "walk_forward": summarise(rows, "walk_forward"),
            "cpcv": summarise(rows, "cpcv"),
            "share_same_variant": round(both_same, 3),
            "paired_walk_forward_minus_cpcv": paired(rows),
            "pbo_walk_forward_paths": {
                "median": round(float(np.median([r["pbo"] for r in rows])), 3),
                "share_above_half": round(float(np.mean([r["pbo"] > 0.5 for r in rows])), 3),
                "q10": round(float(np.quantile([r["pbo"] for r in rows], 0.1)), 3),
                "q90": round(float(np.quantile([r["pbo"] for r in rows], 0.9)), 3)},
            "first_repeat": {"walk_forward": first["walk_forward"], "cpcv": first["cpcv"], **detail},
        }
    json.dump(result, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
