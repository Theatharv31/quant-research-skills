#!/usr/bin/env python3
"""Checks of the walk-forward vs. CPCV experiment (cpcv_vs_walk_forward.py).

Needs numpy; check 5 also needs scikit-learn.  Writes one JSON object.

  1. Splits and paths.  Rebuild every CPCV training set and every path
     independently of the helper (purge: the label [i, i+h] touches a test
     window; embargo: the next 1% after each window; paths: the p-th split
     that tests group g goes to path p, as in AFML Figure 12.2), and compare
     with the helper's, then compare the path Sharpe ratios of all 55 models
     on one dataset computed both ways.
  2. No search.  Score one model fixed in advance (feature 5 alone in A and
     C, feature 1 alone in B).  Without a search, both methods should show
     about zero optimism.
  3. Another CPCV rule.  Select by the lowest of the 9 paths instead of the
     mean.
  4. Serially correlated features and overlapping labels.  Features are
     AR(1) with coefficient 0.9 (unit variance); the model is trained on the
     5-day forward return (labels span [t, t+5], so purging matters) and
     trades the next day's return.
  5. A non-linear model.  Random forests (25 trees) with 12 settings of
     max_depth x min_samples_leaf x max_features on all 10 features; 30
     repeats per scenario, scenarios A and B.

In checks 2-4 the estimate is always the mean path Sharpe ratio (CPCV) or the
path Sharpe ratio (walk-forward); only the selection rule changes.

Usage:  python3 experiments/cpcv_checks.py [repeats=200] [forest_repeats=30] > checks.json
"""

import json
import math
import os
import sys
from itertools import combinations

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cpcv_vs_walk_forward as base  # noqa: E402

T, N_GROUPS, K = base.T, base.N_GROUPS, base.N_TEST_GROUPS
EMB = int(T * base.EMBARGO_FRACTION)


def helper_splits(split, horizon):
    import subprocess
    payload = {"fixed_horizon": {"n_observations": T, "horizon": horizon},
               "split": dict(split, return_indices=True)}
    res = subprocess.run([sys.executable, "-I", base.HELPER], input=json.dumps(payload),
                         capture_output=True, text=True, check=True)
    return json.loads(res.stdout)["split"]


def own_cpcv(horizon):
    """CPCV train/test sets and paths, built without the helper."""
    q = T // N_GROUPS
    groups = [(g * q, (g + 1) * q - 1) for g in range(N_GROUPS - 1)] + [((N_GROUPS - 1) * q, T - 1)]
    combos = list(combinations(range(N_GROUPS), K))
    splits = []
    for combo in combos:
        test = np.zeros(T, bool)
        drop = np.zeros(T, bool)
        for g in combo:
            lo, hi = groups[g]
            test[lo:hi + 1] = True
            w_end = hi + horizon                      # last time touched by the test labels
            drop[max(0, lo - horizon):min(T, w_end + 1)] = True   # labels [i, i+h] touching [lo, w_end]
            e0 = w_end + 1                            # first label starting after the window
            drop[min(T, e0):min(T, e0 + EMB)] = True  # embargo
        train = np.where(~test & ~drop)[0]
        splits.append({"train": train, "test": np.where(test)[0], "combo": combo})
    paths = [[] for _ in range(math.comb(N_GROUPS - 1, K - 1))]
    for g in range(N_GROUPS):
        used = [i for i, c in enumerate(combos) if g in c]
        for p, i in enumerate(used):
            paths[p].append((g, i))
    return groups, splits, paths


def check_splits_and_paths():
    out = {}
    for h in (1, 5):
        hp = helper_splits({"scheme": "cpcv", "n_groups": N_GROUPS, "n_test_groups": K,
                            "embargo": {"fraction": base.EMBARGO_FRACTION}}, h)
        groups, splits, paths = own_cpcv(h)
        same_groups = [list(g) for g in groups] == hp["groups"]
        same_train = all(np.array_equal(base.expand(s["train_ranges"]), o["train"])
                         for s, o in zip(hp["splits"], splits))
        same_test = all(np.array_equal(base.expand(s["test_ranges"]), o["test"])
                        for s, o in zip(hp["splits"], splits))
        same_paths = [[tuple(x) for x in p] for p in hp["paths"]] == paths
        covers = all(sorted(g for g, _ in p) == list(range(N_GROUPS)) for p in paths)
        tested = all(g in splits[i]["combo"] for p in paths for g, i in p)
        each_once = sorted((g, i) for p in paths for g, i in p) == sorted(
            (g, i) for i, s in enumerate(splits) for g in s["combo"])
        out[f"horizon_{h}"] = {"groups": same_groups, "train_sets": same_train,
                               "test_sets": same_test, "paths": same_paths,
                               "every_path_covers_every_group_once": covers,
                               "path_groups_are_tested_in_their_split": tested,
                               "every_group_split_pair_used_once": each_once}
    # path Sharpe ratios of all 55 models, computed both ways on one dataset
    rng = np.random.default_rng(0)
    x, r = base.simulate(rng, "A", T, future=False)
    z = np.column_stack([np.ones(T), x])
    hp = helper_splits({"scheme": "cpcv", "n_groups": N_GROUPS, "n_test_groups": K,
                        "embargo": {"fraction": base.EMBARGO_FRACTION}}, 1)
    groups, splits, paths = own_cpcv(1)

    def path_sharpes(split_list, path_list, group_list, get):
        pos_by_split = []
        for s in split_list:
            tr, te = get(s)
            full = np.full((len(base.CONFIGS), T), np.nan)
            full[:, te] = base.fit_predict(z[tr], r[tr], z[te])
            pos_by_split.append(full)
        res = np.empty((len(base.CONFIGS), len(path_list)))
        for p, path in enumerate(path_list):
            pos = np.full((len(base.CONFIGS), T), np.nan)
            for g, i in path:
                lo, hi = group_list[g]
                pos[:, lo:hi + 1] = pos_by_split[i][:, lo:hi + 1]
            res[:, p] = [base.sharpe(v) for v in pos * r]
        return res

    a = path_sharpes(hp["splits"], hp["paths"], hp["groups"],
                     lambda s: (base.expand(s["train_ranges"]), base.expand(s["test_ranges"])))
    b = path_sharpes(splits, paths, groups, lambda s: (s["train"], s["test"]))
    out["path_sharpes_max_abs_difference"] = float(np.abs(a - b).max())
    return out


# ---------- shared engine for checks 2-4 ----------

def simulate_ar(rng, scenario, n, future, phi=0.9, horizon=5):
    """AR(1) features (unit variance); returns for n + horizon days."""
    m = n + horizon
    e = rng.standard_normal((m, base.N_FEAT)) * math.sqrt(1 - phi * phi)
    x = np.empty((m, base.N_FEAT))
    x[0] = rng.standard_normal(base.N_FEAT)
    for t in range(1, m):
        x[t] = phi * x[t - 1] + e[t]
    b = np.zeros(m)
    if scenario == "B":
        b[:] = base.B_SIGNAL
    elif scenario == "C" and not future:
        b[: n // 2] = base.B_SIGNAL
    r = b * x[:, 0] + base.SIGMA * rng.standard_normal(m)   # r[t]: return from t to t+1
    y = np.array([r[t:t + horizon].sum() for t in range(n)])
    return x[:n], r[:n], y


def scores(z, y, r, wf, cpcv, predict):
    """Walk-forward path Sharpe and CPCV path Sharpe ratios for every model."""
    pnl = []
    for s in wf["splits"]:
        tr, te = base.expand(s["train_ranges"]), base.expand(s["test_ranges"])
        pnl.append(predict(z[tr], y[tr], z[te]) * r[te])
    wf_pnl = np.hstack(pnl)
    wf_score = np.array([base.sharpe(p) for p in wf_pnl])
    split_pos = []
    for s in cpcv["splits"]:
        tr, te = base.expand(s["train_ranges"]), base.expand(s["test_ranges"])
        full = np.full((wf_pnl.shape[0], len(r)), np.nan)
        full[:, te] = predict(z[tr], y[tr], z[te])
        split_pos.append(full)
    path_sr = np.empty((wf_pnl.shape[0], cpcv["n_paths"]))
    for p, path in enumerate(cpcv["paths"]):
        pos = np.full((wf_pnl.shape[0], len(r)), np.nan)
        for g, i in path:
            lo, hi = cpcv["groups"][g]
            pos[:, lo:hi + 1] = split_pos[i][:, lo:hi + 1]
        path_sr[:, p] = [base.sharpe(v) for v in pos * r]
    return wf_score, path_sr


def summary(gaps, new):
    g, n = np.array(gaps), np.array(new)
    return {"mean_optimism": round(float(g.mean()), 3),
            "optimism_se": round(float(g.std(ddof=1) / math.sqrt(len(g))), 3),
            "mean_new_sharpe": round(float(n.mean()), 3)}


def run_linear(scenario_sim, horizon, repeats, fixed):
    wf = helper_splits({"scheme": "walk_forward", "n_splits": base.WF_FOLDS}, horizon)
    cpcv = helper_splits({"scheme": "cpcv", "n_groups": N_GROUPS, "n_test_groups": K,
                          "embargo": {"fraction": base.EMBARGO_FRACTION}}, horizon)
    out = {}
    for si, key in enumerate(("A", "B", "C")):
        rec = {k: ([], []) for k in ("wf_max", "cpcv_mean_max", "cpcv_min_max",
                                     "fixed_wf", "fixed_cpcv")}
        for i in range(repeats):
            rng = np.random.default_rng(50_000 + 1000 * si + i)
            x, r, y = scenario_sim(rng, key, T, False)
            z = np.column_stack([np.ones(T), x])
            wf_score, path_sr = scores(z, y, r, wf, cpcv, base.fit_predict)
            xn, rn, _ = scenario_sim(rng, key, T, True)
            zn = np.column_stack([np.ones(T), xn])
            new = np.array([base.sharpe(p) for p in base.fit_predict(z, y, zn) * rn])
            picks = {"wf_max": (int(np.argmax(wf_score)), wf_score),
                     "cpcv_mean_max": (int(np.argmax(path_sr.mean(1))), path_sr.mean(1)),
                     "cpcv_min_max": (int(np.argmax(path_sr.min(1))), path_sr.mean(1))}
            for k, (c, sc) in picks.items():
                rec[k][0].append(sc[c] - new[c])
                rec[k][1].append(new[c])
            c = fixed[key]
            rec["fixed_wf"][0].append(wf_score[c] - new[c])
            rec["fixed_wf"][1].append(new[c])
            rec["fixed_cpcv"][0].append(path_sr[c].mean() - new[c])
            rec["fixed_cpcv"][1].append(new[c])
        out[key] = {k: summary(*v) for k, v in rec.items()}
    return out


def iid_sim(rng, key, n, future):
    x, r = base.simulate(rng, key, n, future)
    return x, r, r


def ar_sim(rng, key, n, future):
    return simulate_ar(rng, key, n, future)


def run_forest(repeats):
    from sklearn.ensemble import RandomForestRegressor
    grid = [(d, leaf, mf) for d in (2, 3, 5) for leaf in (20, 100) for mf in (1, 3)]

    def predict(ztr, ytr, zte):
        pos = np.empty((len(grid), zte.shape[0]))
        for c, (d, leaf, mf) in enumerate(grid):
            m = RandomForestRegressor(n_estimators=25, max_depth=d, min_samples_leaf=leaf,
                                      max_features=mf, random_state=c, n_jobs=1)
            m.fit(ztr[:, 1:], ytr)
            pos[c] = np.sign(m.predict(zte[:, 1:]))
        return pos

    wf = helper_splits({"scheme": "walk_forward", "n_splits": base.WF_FOLDS}, 1)
    cpcv = helper_splits({"scheme": "cpcv", "n_groups": N_GROUPS, "n_test_groups": K,
                          "embargo": {"fraction": base.EMBARGO_FRACTION}}, 1)
    out = {"variants": len(grid)}
    for si, key in enumerate(("A", "B")):
        rec = {k: ([], []) for k in ("wf_max", "cpcv_mean_max")}
        for i in range(repeats):
            rng = np.random.default_rng(90_000 + 1000 * si + i)
            x, r = base.simulate(rng, key, T, False)
            z = np.column_stack([np.ones(T), x])
            wf_score, path_sr = scores(z, r, r, wf, cpcv, predict)
            xn, rn = base.simulate(rng, key, T, True)
            zn = np.column_stack([np.ones(T), xn])
            new = np.array([base.sharpe(p) for p in predict(z, r, zn) * rn])
            for k, sc in (("wf_max", wf_score), ("cpcv_mean_max", path_sr.mean(1))):
                c = int(np.argmax(sc))
                rec[k][0].append(sc[c] - new[c])
                rec[k][1].append(new[c])
        out[key] = {k: summary(*v) for k, v in rec.items()}
    return out


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    forest_reps = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    fixed = {"A": base.CONFIGS.index((4,)), "B": base.CONFIGS.index((0,)), "C": base.CONFIGS.index((4,))}
    result = {
        "check1_splits_and_paths": check_splits_and_paths(),
        "check2_3_iid": run_linear(iid_sim, 1, reps, fixed),
        "check4_serial_correlation_overlapping_labels": run_linear(ar_sim, 5, reps, fixed),
        "check5_random_forest": run_forest(forest_reps),
    }
    json.dump(result, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
