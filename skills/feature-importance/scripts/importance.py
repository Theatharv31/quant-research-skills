#!/usr/bin/env python3
"""Summarise and check feature importances (MDI, MDA, SFI), build orthogonal
features (PCA), rank-check importance against PCA, and group substitutes.

Reads one JSON object on stdin and writes one JSON object on stdout.
Standard library only: fit the models elsewhere (e.g. scikit-learn) and pass
the raw numbers.  Follows López de Prado (2018), Advances in Financial Machine
Learning, ch. 8, unless noted.

Sections (at least one):

"features": ["f1", "f2", ...]       names, in column order (needed by mdi, mda,
                                    sfi; optional for pca and clusters)

"probes": ["probe_1", ...]          optional: features that are random columns
                                    added on purpose.  Each method then also
                                    reports whether a feature beats the best
                                    probe, and the flags use that bar.

"mdi": {"per_tree": [[...], ...],   one row per tree: its feature_importances_
        "zeros": "missing"}         "missing" (default; Snippet 8.2, for
                                    max_features=1): a 0 means the feature was
                                    never drawn, so it is left out of the mean.
                                    "zero": keep zeros.

"mda": {"scoring": "neg_log_loss" | "accuracy" | "other",
        "base": [s_1, ..., s_k],            score on each purged test fold
        "permuted": [[...], ...],           per fold, the score after permuting
                                            each feature (or group) in turn
        "names": [...],                     optional: column names for groups
        "baseline": b}                      optional: a constant forecast's
                                            score on the same folds
    importance per fold (Snippet 8.3): neg_log_loss (base - perm) / -perm;
    accuracy (base - perm) / (1 - perm); other: base - perm (rank only).

"sfi": {"scoring": ..., "scores": [[...], ...], "baseline": b}
    per fold, the score of a model fitted on each feature alone.

"pca": {"X": [[...], ...], "variance_threshold": 0.95, "return_features": false}
    rows = observations, columns = features (stationary ones).  Standardise,
    eigen-decompose Z'Z, keep the fewest components reaching the threshold
    (Snippet 8.5).  Fit it on training data only.

"clusters": {"X": [[...], ...] (or reuse pca.X), "min_abs_corr": 0.7}
    groups of features whose average |correlation| is at least min_abs_corr
    (average-linkage clustering on 1 - |corr|; not the ONC algorithm).

"rank_check": {"importance": "mdi" | "mda" | "sfi" | [numbers],
               "eigenvalues": [numbers]}   (optional if "pca" is given)
    weighted Kendall's tau (hyperbolic weights, as scipy.stats.weightedtau)
    between the importances of PC_1..PC_m and 1/rank (Snippet 8.6).

Errors: {"error": ...} on stderr, exit code 2.  Unknown keys are refused.
"""

from __future__ import annotations

import json
import math
import sys

MAX_FEATURES = 500
MAX_PCA_WORK = 300_000_000      # rows * features^2
MAX_CELLS = 5_000_000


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


def _vector(v, field, n=None):
    if not isinstance(v, list) or not v:
        raise InputError(f"{field}: must be a non-empty list of numbers")
    if n is not None and len(v) != n:
        raise InputError(f"{field}: has {len(v)} entries, expected {n}")
    return [_num(x, f"{field}[{i}]") for i, x in enumerate(v)]


def _matrix(m, field, ncol=None):
    if not isinstance(m, list) or not m:
        raise InputError(f"{field}: must be a non-empty list of rows")
    if not isinstance(m[0], list):
        raise InputError(f"{field}: rows must be lists (one row per tree / fold / observation)")
    ncol = ncol if ncol is not None else len(m[0])
    if len(m) * ncol > MAX_CELLS:
        raise InputError(f"{field}: at most {MAX_CELLS} numbers")
    return [_vector(r, f"{field}[{i}]", ncol) for i, r in enumerate(m)]


def _mean(xs):
    return sum(xs) / len(xs)


def _se(xs):
    n = len(xs)
    if n < 2:
        return None
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n)


def _r(x, d=6):
    return None if x is None else round(x, d)


def _rank(values):
    """Average ranks (1 = smallest)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a, b):
    ra, rb = _rank(a), _rank(b)
    ma, mb = _mean(ra), _mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return None if den == 0 else num / den


def weighted_tau(x, y):
    """Vigna's (2015) weighted tau with hyperbolic weights 1/(r+1) and additive
    pair weights, averaged over the two decreasing lexicographic rankings by
    (x, y) and (y, x): the default of scipy.stats.weightedtau."""
    n = len(x)

    def one(a, b):
        order = sorted(range(n), key=lambda i: (-a[i], -b[i]))
        rank = [0] * n
        for r, i in enumerate(order):
            rank[i] = r
        w = [1.0 / (rank[i] + 1) for i in range(n)]
        sxy = sxx = syy = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                wij = w[i] + w[j]
                da = (a[i] > a[j]) - (a[i] < a[j])
                db = (b[i] > b[j]) - (b[i] < b[j])
                sxy += wij * da * db
                sxx += wij * da * da
                syy += wij * db * db
        if sxx == 0 or syy == 0:
            return None
        return sxy / math.sqrt(sxx * syy)

    t1, t2 = one(x, y), one(y, x)
    if t1 is None or t2 is None:
        return None
    return (t1 + t2) / 2


# ---------------------------------------------------------------- importance

def run_mdi(sec, names, warnings):
    _refuse_unknown(sec, {"per_tree", "zeros"}, "mdi")
    n = len(names)
    rows = _matrix(sec.get("per_tree"), "mdi.per_tree", n)
    zeros = sec.get("zeros", "missing")
    if zeros not in ("missing", "zero"):
        raise InputError("mdi.zeros: 'missing' or 'zero'")
    for i, r in enumerate(rows):
        if any(v < 0 for v in r):
            raise InputError(f"mdi.per_tree[{i}]: importances can't be negative")
    n_zero = sum(1 for r in rows for v in r if v == 0)
    means, ses, counts = [], [], []
    for j in range(n):
        col = [r[j] for r in rows if not (zeros == "missing" and r[j] == 0)]
        counts.append(len(col))
        means.append(_mean(col) if col else 0.0)
        ses.append(_se(col) if col else None)
    total = sum(means)
    if total <= 0:
        raise InputError("mdi.per_tree: all importances are zero")
    rows_out = []
    for j in range(n):
        m = means[j] / total
        se = None if ses[j] is None else ses[j] / total
        rows_out.append({"feature": names[j], "mean": _r(m), "se": _r(se), "trees": counts[j],
                         "above_equal_share": m > 1 / n})
    rows_out.sort(key=lambda d: -d["mean"])
    if zeros == "missing" and n_zero == 0:
        warnings.append("MDI: no importance is exactly 0, so treating zeros as missing changed "
                        "nothing (fully grown trees use every feature somewhere).")
    if zeros == "missing" and any(c < len(rows) / 10 for c in counts):
        warnings.append("MDI: some features were used by fewer than 10% of the trees; their "
                        "means rest on few trees.")
    warnings.append("MDI is in-sample: every feature gets some importance, even pure noise "
                    "(AFML 8.3.1). Confirm with MDA or SFI on purged folds.")
    return {"equal_share": _r(1 / n), "importance": rows_out,
            "n_trees": len(rows), "zeros_treated_as_missing": n_zero if zeros == "missing" else 0}


def _fold_importance(scoring, base, perm, field):
    if scoring == "neg_log_loss":
        if base > 0 or perm > 0:
            raise InputError(f"{field}: neg_log_loss scores must be <= 0 (negative log loss)")
        if perm == 0:
            return None
        return (base - perm) / -perm
    if scoring == "accuracy":
        if not (0 <= base <= 1 and 0 <= perm <= 1):
            raise InputError(f"{field}: accuracy must be in [0, 1]")
        if perm == 1:
            return None
        return (base - perm) / (1 - perm)
    return base - perm


def _verdict(mean, se, pos, neg, none):
    if se is None:
        return "one fold: no standard error"
    if mean > 2 * se:
        return pos
    if mean < -2 * se:
        return neg
    return none


def run_mda(sec, names, warnings):
    _refuse_unknown(sec, {"scoring", "base", "permuted", "names", "baseline"}, "mda")
    scoring = sec.get("scoring")
    if scoring not in ("neg_log_loss", "accuracy", "other"):
        raise InputError("mda.scoring: 'neg_log_loss', 'accuracy' or 'other'")
    cols = names
    if "names" in sec:
        cols = sec["names"]
        if not isinstance(cols, list) or not cols or not all(isinstance(c, str) for c in cols):
            raise InputError("mda.names: a non-empty list of strings")
    if cols is None:
        raise InputError("mda: give 'features' (or mda.names)")
    base = _vector(sec.get("base"), "mda.base")
    perm = _matrix(sec.get("permuted"), "mda.permuted", len(cols))
    if len(perm) != len(base):
        raise InputError(f"mda: {len(base)} base scores but {len(perm)} rows of permuted scores")
    imp = []
    for i, (b, row) in enumerate(zip(base, perm)):
        imp.append([_fold_importance(scoring, b, p, f"mda fold {i}") for p in row])
    out_rows = []
    for j, c in enumerate(cols):
        vals = [imp[i][j] for i in range(len(base)) if imp[i][j] is not None]
        if not vals:
            out_rows.append({"feature": c, "mean": None, "se": None,
                             "verdict": "undefined (permuted score was perfect)"})
            continue
        m, se = _mean(vals), _se(vals)
        out_rows.append({"feature": c, "mean": _r(m), "se": _r(se),
                         "verdict": _verdict(m, se, "helps out of sample", "hurts out of sample",
                                             "no evidence")})
    out_rows.sort(key=lambda d: -(d["mean"] if d["mean"] is not None else -math.inf))
    out = {"scoring": scoring, "folds": len(base), "base_score": _r(_mean(base)),
           "base_se": _r(_se(base)), "importance": out_rows}
    if "baseline" in sec:
        bl = _num(sec["baseline"], "mda.baseline")
        out["baseline"] = bl
        out["base_minus_baseline"] = _r(_mean(base) - bl)
        se = _se(base)
        if se is not None and _mean(base) - bl <= 2 * se:
            warnings.append("MDA: the model itself is not clearly better than the constant "
                            "forecast on these folds; its feature importances explain noise.")
    if scoring == "other":
        warnings.append("MDA with scoring 'other': importances are raw score drops; use them "
                        "as a ranking only (AFML 8.3.2).")
    helps = [r for r in out_rows if r["verdict"] == "helps out of sample"]
    if not helps:
        warnings.append("MDA: no feature clearly helps out of sample (mean > 2 s.e.). Either "
                        "nothing here predicts, or substitutes hide each other: check SFI and "
                        "clusters.")
    if len(base) < 5:
        warnings.append("MDA: fewer than 5 folds; standard errors are very rough.")
    return out, {r["feature"]: r for r in out_rows}


def run_sfi(sec, names, warnings):
    _refuse_unknown(sec, {"scoring", "scores", "baseline"}, "sfi")
    scoring = sec.get("scoring")
    if scoring not in ("neg_log_loss", "accuracy", "other"):
        raise InputError("sfi.scoring: 'neg_log_loss', 'accuracy' or 'other'")
    scores = _matrix(sec.get("scores"), "sfi.scores", len(names))
    bl = _num(sec["baseline"], "sfi.baseline") if "baseline" in sec else None
    rows = []
    for j, c in enumerate(names):
        col = [r[j] for r in scores]
        m, se = _mean(col), _se(col)
        row = {"feature": c, "mean": _r(m), "se": _r(se)}
        if bl is not None:
            row["minus_baseline"] = _r(m - bl)
            row["verdict"] = _verdict(m - bl, se, "beats the baseline alone", "worse than the baseline",
                                      "no evidence alone")
        rows.append(row)
    rows.sort(key=lambda d: -d["mean"])
    if bl is None:
        warnings.append("SFI: no 'baseline' given; a single-feature score means little without "
                        "the constant forecast's score on the same folds.")
    return {"scoring": scoring, "folds": len(scores), "baseline": bl, "importance": rows}, \
        {r["feature"]: r for r in rows}


# ---------------------------------------------------------------- PCA

def _standardise(X, field):
    t, n = len(X), len(X[0])
    if t < 3:
        raise InputError(f"{field}: need at least 3 observations")
    means = [sum(r[j] for r in X) / t for j in range(n)]
    sds = []
    for j in range(n):
        v = sum((r[j] - means[j]) ** 2 for r in X) / (t - 1)
        if v <= 0:
            raise InputError(f"{field}: column {j} is constant")
        sds.append(math.sqrt(v))
    return [[(r[j] - means[j]) / sds[j] for j in range(n)] for r in X]


def _corr(Z):
    t, n = len(Z), len(Z[0])
    C = [[0.0] * n for _ in range(n)]
    for r in Z:
        for i in range(n):
            ri = r[i]
            if ri == 0.0:
                continue
            Ci = C[i]
            for j in range(i, n):
                Ci[j] += ri * r[j]
    for i in range(n):
        for j in range(i, n):
            C[i][j] /= (t - 1)
            C[j][i] = C[i][j]
    return C


def jacobi_eigen(A, tol=1e-13, max_sweeps=100):
    """Eigenvalues and eigenvectors (columns) of a symmetric matrix."""
    n = len(A)
    a = [row[:] for row in A]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        off = sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        scale = sum(a[i][i] ** 2 for i in range(n)) or 1.0
        if off <= tol * tol * scale:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) < 1e-300:
                    continue
                theta = (a[q][q] - a[p][p]) / (2 * apq)
                t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1))
                c = 1 / math.sqrt(t * t + 1)
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    vals = [a[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda i: -vals[i])
    vals = [vals[i] for i in order]
    vecs = [[v[k][i] for k in range(n)] for i in order]      # one list per eigenvector
    for vec in vecs:                                          # sign: largest |loading| positive
        big = max(range(n), key=lambda k: abs(vec[k]))
        if vec[big] < 0:
            for k in range(n):
                vec[k] = -vec[k]
    return vals, vecs


def _get_X(sec, field, names):
    X = sec.get("X")
    if not isinstance(X, list) or not X or not isinstance(X[0], list):
        raise InputError(f"{field}.X: a list of rows (observations), one column per feature")
    ncol = len(X[0])
    if names is not None and ncol != len(names):
        raise InputError(f"{field}.X: {ncol} columns but {len(names)} feature names")
    if ncol > MAX_FEATURES:
        raise InputError(f"{field}.X: at most {MAX_FEATURES} features")
    if len(X) * ncol * ncol > MAX_PCA_WORK:
        raise InputError(f"{field}.X: too large (rows x features^2 over {MAX_PCA_WORK}); subsample rows")
    return _matrix(X, f"{field}.X", ncol)


def run_pca(sec, names, warnings):
    _refuse_unknown(sec, {"X", "variance_threshold", "return_features"}, "pca")
    X = _get_X(sec, "pca", names)
    n = len(X[0])
    names = names or [f"x{j}" for j in range(n)]
    thr = _num(sec.get("variance_threshold", 0.95), "pca.variance_threshold")
    if not 0 < thr <= 1:
        raise InputError("pca.variance_threshold: must be in (0, 1]")
    ret = sec.get("return_features", False)
    if not isinstance(ret, bool):
        raise InputError("pca.return_features: true or false")
    Z = _standardise(X, "pca.X")
    C = _corr(Z)
    vals, vecs = jacobi_eigen(C)
    total = sum(vals)
    cum, kept, acc = [], None, 0.0
    for i, v in enumerate(vals):
        acc += v
        cum.append(acc / total)
        if kept is None and acc / total >= thr - 1e-12:
            kept = i + 1
    kept = kept or n
    comps = []
    for i in range(kept):
        load = vecs[i]
        top = sorted(range(n), key=lambda k: -abs(load[k]))[:5]
        comps.append({"component": f"PC_{i + 1}", "eigenvalue": _r(vals[i]),
                      "variance_share": _r(vals[i] / total), "cumulative": _r(cum[i]),
                      "top_loadings": [[names[k], _r(load[k], 4)] for k in top]})
    out = {"n_observations": len(X), "n_features": n, "variance_threshold": thr, "n_kept": kept,
           "eigenvalues_all": [_r(v) for v in vals], "components": comps,
           "loadings": {f"PC_{i + 1}": [_r(x, 6) for x in vecs[i]] for i in range(kept)},
           "max_abs_correlation": _r(max((abs(C[i][j]) for i in range(n) for j in range(i + 1, n)),
                                         default=0.0), 4)}
    if ret:
        out["orthogonal_features"] = [[_r(sum(z[k] * vecs[i][k] for k in range(n)), 8)
                                       for i in range(kept)] for z in Z]
    if vals[-1] < 1e-8 * max(vals[0], 1e-300):
        warnings.append("PCA: some eigenvalues are ~0: features are exact linear combinations "
                        "of others (like the book's 'redundant' features).")
    warnings.append("PCA: fit it on the training fold only and apply the same loadings to the "
                    "test fold. It removes linear substitution only (AFML 8.4.2).")
    return out, vals[:kept], C


# ---------------------------------------------------------------- clusters

def run_clusters(sec, names, pca_corr, warnings):
    _refuse_unknown(sec, {"X", "min_abs_corr"}, "clusters")
    if "X" in sec:
        X = _get_X(sec, "clusters", names)
        C = _corr(_standardise(X, "clusters.X"))
    elif pca_corr is not None:
        C = pca_corr
    else:
        raise InputError("clusters: give X, or a pca section to reuse its X")
    n = len(C)
    names = names or [f"x{j}" for j in range(n)]
    thr = _num(sec.get("min_abs_corr", 0.7), "clusters.min_abs_corr")
    if not 0 < thr <= 1:
        raise InputError("clusters.min_abs_corr: must be in (0, 1]")
    groups = [[i] for i in range(n)]

    def link(a, b):
        return sum(abs(C[i][j]) for i in a for j in b) / (len(a) * len(b))

    while len(groups) > 1:
        best, pair = -1.0, None
        for x in range(len(groups)):
            for y in range(x + 1, len(groups)):
                v = link(groups[x], groups[y])
                if v > best:
                    best, pair = v, (x, y)
        if best < thr:
            break
        x, y = pair
        groups[x] = sorted(groups[x] + groups[y])
        del groups[y]
    groups.sort(key=lambda g: g[0])
    out = []
    for g in groups:
        within = None
        if len(g) > 1:
            within = _r(sum(abs(C[i][j]) for i in g for j in g if i < j) / (len(g) * (len(g) - 1) / 2), 4)
        out.append({"features": [names[i] for i in g], "positions": g, "mean_abs_corr": within})
    multi = [o for o in out if len(o["features"]) > 1]
    if multi:
        warnings.append(f"{len(multi)} group(s) of features with average |correlation| >= {thr}: "
                        "MDI splits importance among them and MDA understates each. Permute each "
                        "group together for MDA (clustered MDA), and sum MDI within the group.")
    return {"min_abs_corr": thr, "groups": out, "n_groups": len(out),
            "note": "average-linkage on 1 - |corr|; not the ONC algorithm"}, groups, C


# ---------------------------------------------------------------- main

def main(payload):
    _refuse_unknown(payload, {"features", "probes", "mdi", "mda", "sfi", "pca", "clusters", "rank_check"},
                    "input")
    if not any(k in payload for k in ("mdi", "mda", "sfi", "pca", "clusters", "rank_check")):
        raise InputError("provide at least one of mdi, mda, sfi, pca, clusters, rank_check")
    names = payload.get("features")
    if names is not None:
        if not isinstance(names, list) or not names or not all(isinstance(x, str) for x in names):
            raise InputError("features: a non-empty list of names")
        if len(set(names)) != len(names):
            raise InputError("features: names must be unique")
        if len(names) > MAX_FEATURES:
            raise InputError(f"features: at most {MAX_FEATURES}")
    for key in ("mdi", "sfi"):
        if key in payload and names is None:
            raise InputError(f"{key}: give 'features' (names in column order)")
    probes = payload.get("probes")
    if probes is not None:
        if names is None:
            raise InputError("probes: give 'features' too")
        if not isinstance(probes, list) or not probes or not all(p in names for p in probes):
            raise InputError("probes: a non-empty list of names from 'features'")
        if len(set(probes)) == len(names):
            raise InputError("probes: at least one feature must not be a probe")
    warnings, out = [], {}
    mdi_map = mda_map = sfi_map = None
    if "mdi" in payload:
        out["mdi"] = run_mdi(payload["mdi"], names, warnings)
        mdi_map = {r["feature"]: r for r in out["mdi"]["importance"]}
    if "mda" in payload:
        out["mda"], mda_map = run_mda(payload["mda"], names, warnings)
    if "sfi" in payload:
        out["sfi"], sfi_map = run_sfi(payload["sfi"], names, warnings)
    if probes is not None:
        for key, mp in (("mdi", mdi_map), ("mda", mda_map), ("sfi", sfi_map)):
            if mp is None or not all(p in mp for p in probes):
                continue
            vals = [mp[p]["mean"] for p in probes if mp[p]["mean"] is not None]
            if not vals:
                continue
            bar = max(vals)
            out[key]["best_probe"] = _r(bar)
            for f, row in mp.items():
                if f not in probes and row["mean"] is not None:
                    row["above_probes"] = row["mean"] > bar
            if key == "mda" and any(mp[p]["verdict"] == "helps out of sample" for p in probes):
                warnings.append("MDA: a random probe passes the 2-standard-error rule. Fold scores are "
                                "dependent and many features are tested, so use the best probe as the bar.")
            if key == "sfi" and any(mp[p].get("verdict") == "beats the baseline alone" for p in probes):
                warnings.append("SFI: a random probe beats the baseline, so the baseline is too easy; "
                                "use the best probe as the bar.")
    eig, corr = None, None
    if "pca" in payload:
        out["pca"], eig, corr = run_pca(payload["pca"], names, warnings)
    groups = None
    if "clusters" in payload:
        out["clusters"], groups, corr2 = run_clusters(payload["clusters"], names, corr, warnings)
        corr = corr or corr2
        if mdi_map is not None and names is not None:
            per = []
            for g in out["clusters"]["groups"]:
                per.append({"features": g["features"],
                            "mdi_sum": _r(sum(mdi_map[f]["mean"] for f in g["features"]))})
            per.sort(key=lambda d: -d["mdi_sum"])
            out["clusters"]["mdi_by_group"] = per
    if "rank_check" in payload:
        rc = payload["rank_check"]
        _refuse_unknown(rc, {"importance", "eigenvalues"}, "rank_check")
        src = rc.get("importance")
        maps = {"mdi": mdi_map, "mda": mda_map, "sfi": sfi_map}
        if isinstance(src, str):
            if src not in maps or maps[src] is None:
                raise InputError(f"rank_check.importance: '{src}' needs that section in the same input")
            imp = [maps[src][f]["mean"] for f in names]
        else:
            imp = _vector(src, "rank_check.importance")
        ev = _vector(rc["eigenvalues"], "rank_check.eigenvalues") if "eigenvalues" in rc else eig
        if ev is None:
            raise InputError("rank_check: give eigenvalues, or a pca section")
        if len(ev) != len(imp):
            raise InputError(f"rank_check: {len(imp)} importances but {len(ev)} eigenvalues; "
                             "importances must be of PC_1..PC_m, in that order")
        if any(v is None for v in imp):
            raise InputError("rank_check: an importance is undefined")
        order = sorted(range(len(ev)), key=lambda i: -ev[i])
        pc_rank = [0] * len(ev)
        for r, i in enumerate(order):
            pc_rank[i] = r + 1
        tau = weighted_tau(imp, [1 / r for r in pc_rank])
        out["rank_check"] = {"weighted_kendall_tau": _r(tau, 4), "n": len(imp)}
        warnings.append("Weighted tau: compare it with the same statistic on labels shuffled in "
                        "blocks (a null run); with few components a high value is easy by chance.")
    # cross-method agreement and flags
    if names is not None:
        present = {k: m for k, m in (("mdi", mdi_map), ("mda", mda_map), ("sfi", sfi_map))
                   if m is not None and all(f in m for f in names)}
        if len(present) >= 2:
            agree = {}
            keys = sorted(present)
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    a = [present[keys[i]][f]["mean"] for f in names]
                    b = [present[keys[j]][f]["mean"] for f in names]
                    if None in a or None in b:
                        continue
                    agree[f"{keys[i]}_vs_{keys[j]}"] = _r(spearman(a, b), 4)
            out["rank_agreement_spearman"] = agree
        flags = []
        for f in names:
            mda_v = mda_map[f]["verdict"] if mda_map and f in mda_map else None
            sfi_v = sfi_map[f].get("verdict") if sfi_map and f in sfi_map else None
            mdi_up = mdi_map[f]["above_equal_share"] if mdi_map else None
            if probes is not None:
                if f in probes:
                    continue
                if mda_map and "above_probes" in mda_map.get(f, {}):
                    if mda_v == "helps out of sample" and not mda_map[f]["above_probes"]:
                        mda_v = "no evidence"
                if sfi_map and "above_probes" in sfi_map.get(f, {}):
                    sfi_v = "beats the baseline alone" if sfi_map[f]["above_probes"] else "no evidence alone"
                if mdi_map and "above_probes" in mdi_map.get(f, {}):
                    mdi_up = mdi_up and mdi_map[f]["above_probes"]
            partners = []
            if corr is not None and len(corr) == len(names):
                j = names.index(f)
                partners = [names[k] for k in sorted(range(len(names)), key=lambda k: -abs(corr[j][k]))
                            if k != j and abs(corr[j][k]) >= 0.5][:3]
            if mdi_up and mda_v == "no evidence":
                flags.append({"feature": f, "flag": "in-sample only",
                              "why": "above the MDI equal share, but MDA finds no out-of-sample effect"})
            if sfi_v == "beats the baseline alone" and mda_v == "no evidence":
                flags.append({"feature": f, "flag": "possible substitute",
                              "why": "predicts alone (SFI) but not when the others are present (MDA)",
                              "correlated_with": partners})
            if mda_v == "helps out of sample" and sfi_v == "no evidence alone":
                flags.append({"feature": f, "flag": "joint effect",
                              "why": "helps with the others (MDA) but not alone (SFI)"})
            if mda_v == "hurts out of sample":
                flags.append({"feature": f, "flag": "detrimental",
                              "why": "permuting it improved the out-of-sample score"})
        out["flags"] = flags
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
