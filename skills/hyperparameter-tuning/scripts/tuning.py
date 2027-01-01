#!/usr/bin/env python3
"""Score and compare hyper-parameter configurations from cross-validated
probabilities, draw random-search candidates, and measure the optimism of a
tuned score.

Reads one JSON object on stdin and writes one JSON object on stdout.
Standard library only: fit the models elsewhere (e.g. scikit-learn, with
purged folds) and pass each configuration's out-of-fold probabilities.
Follows López de Prado (2018), Advances in Financial Machine Learning, ch. 9,
unless noted.

Sections (at least one):

"scores": {
  "labels":  [1, 0, 1, ...],         true class of each observation
  "folds":   [0, 0, 1, ...],         test fold of each observation
  "weights": [0.4, 1.2, ...],        optional sample weights, used in every
                                     score (e.g. the absolute-return weights
                                     of AFML ch. 4)
  "classes": [0, 1],                 optional: class order of the probability
                                     columns (default: sorted labels)
  "configs": [{"name": "depth=3", "params": {...},
               "proba": [[0.4, 0.6], ...]}   one row per observation, one
               or "p": [0.6, ...]}, ...],    column per class; "p" is the
                                             probability of the last class
                                             (binary only)
  "bets": "probability",             how positions will be sized:
                                     "probability" (size from the forecast's
                                     confidence; primary score log loss),
                                     "equal" (same size whatever the
                                     confidence; accuracy), or
                                     "meta_labeling" (F1, as in AFML 9.2)
  "positive": 1,                     class counted as positive for F1
                                     (binary only; default the last class)
  "confident": 0.8,                  a miss is "confident" if the wrong
                                     class got at least this probability
  "trials": 40                       optional: configurations tried in all,
                                     if more than those given here
}

"sample": {
  "space": {"C": {"log_uniform": [0.01, 100]},
            "max_depth": {"int_uniform": [2, 8]},
            "min_samples_leaf": {"int_log_uniform": [1, 200]},
            "learning_rate": {"uniform": [0.01, 0.3]},
            "criterion": {"choice": ["gini", "entropy"]}},
  "n": 25, "seed": 0,                random search: n candidates
  -- or --
  "grid": {"C": [0.01, 1, 100], "gamma": [0.1, 1]},   every combination
  "folds": 5                         optional: report the number of fits
}

"nested": {"inner_best": [...],      per outer fold: the best inner CV score
           "outer": [...],           and the outer-fold score of that choice
           "lower_is_better": true}  (true for log loss and Brier)

Scores (weighted by "weights" if given, else equally):
- log loss: mean of -ln p(true class), p clipped to [eps, 1 - eps] with eps
  the float64 machine epsilon (as scikit-learn >= 1.5);
- accuracy: share whose most likely class is the true one (ties: the first
  class in "classes");
- Brier: binary, mean of (p(positive) - y)^2 as scikit-learn's
  brier_score_loss; more than two classes, mean of sum_k (p_k - y_k)^2
  (Brier, 1950);
- F1 (binary): 2 TP / (2 TP + FP + FN), predicting positive when
  p(positive) > 0.5; 0 when there are no positives at all.
Per configuration: mean over folds and standard error sd / sqrt(folds).
Baselines, per fold, from the other folds' (weighted) class shares: a
constant probability forecast (log loss, Brier), the majority class
(accuracy), and "always positive" (F1; for meta-labelling: take every trade
of the primary model).

On bad input: {"error": "..."} on stderr, exit code 2.
"""

import json
import math
import random
import sys

EPS = 2.220446049250313e-16
MAX_CELLS = 5_000_000
MAX_CONFIGS = 2_000
MAX_CANDIDATES = 100_000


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


def _mean(xs):
    return sum(xs) / len(xs)


def _se(xs):
    if len(xs) < 2:
        return None
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))


# ----------------------------------------------------------------- scores
def _fold_metrics(rows, labels, w, classes, pos, confident):
    """rows: probability rows of one fold; labels: class indices."""
    k = len(classes)
    tw = sum(w)
    ll = acc = brier = 0.0
    tp = fp = fn = 0.0
    conf_w = conf_ll = 0.0
    for p, y, wi in zip(rows, labels, w):
        pt = min(max(p[y], EPS), 1 - EPS)
        li = -math.log(pt)
        ll += wi * li
        top = max(range(k), key=lambda j: (p[j], -j))
        if top == y:
            acc += wi
        if k == 2:
            brier += wi * (p[pos] - (1.0 if y == pos else 0.0)) ** 2
            pred_pos = p[pos] > 0.5
            if pred_pos and y == pos:
                tp += wi
            elif pred_pos:
                fp += wi
            elif y == pos:
                fn += wi
        else:
            brier += wi * sum((p[j] - (1.0 if j == y else 0.0)) ** 2 for j in range(k))
        if top != y and p[top] >= confident:
            conf_w += wi
            conf_ll += wi * li
    out = {"log_loss": ll / tw, "accuracy": acc / tw, "brier": brier / tw}
    if k == 2:
        out["f1"] = 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
    return out, conf_w, conf_ll, ll


def _baseline(fold_labels, fold_w, other_share, classes, pos):
    k = len(classes)
    rows = [other_share] * len(fold_labels)
    m, _, _, _ = _fold_metrics(rows, fold_labels, fold_w, classes, pos, 2.0)
    majority = max(range(k), key=lambda j: (other_share[j], -j))
    tw = sum(fold_w)
    m["accuracy"] = sum(wi for y, wi in zip(fold_labels, fold_w) if y == majority) / tw
    if k == 2:
        tp = sum(wi for y, wi in zip(fold_labels, fold_w) if y == pos)
        fp = tw - tp
        m["f1"] = 0.0 if tp == 0 else 2 * tp / (2 * tp + fp)
    return m


def run_scores(sec, warnings):
    _refuse_unknown(sec, {"labels", "folds", "weights", "classes", "configs", "bets", "positive",
                          "confident", "trials"}, "scores")
    labels, folds = sec.get("labels"), sec.get("folds")
    if not isinstance(labels, list) or not labels:
        raise InputError("scores.labels: a non-empty list")
    n = len(labels)
    if not isinstance(folds, list) or len(folds) != n:
        raise InputError(f"scores.folds: one fold id per observation ({n})")
    for f in folds:
        if isinstance(f, bool) or not isinstance(f, (int, str)):
            raise InputError("scores.folds: fold ids must be integers or strings")
    classes = sec.get("classes")
    if classes is None:
        try:
            classes = sorted(set(labels))
        except TypeError:
            raise InputError("scores.labels: labels must all be numbers or all be strings")
    if not isinstance(classes, list) or len(classes) < 2 or len(set(map(json.dumps, classes))) != len(classes):
        raise InputError("scores.classes: at least two distinct classes")
    index = {json.dumps(c): i for i, c in enumerate(classes)}
    try:
        y = [index[json.dumps(v)] for v in labels]
    except KeyError as e:
        raise InputError(f"scores.labels: {e.args[0]} is not in classes")
    k = len(classes)
    if "weights" in sec:
        w = sec["weights"]
        if not isinstance(w, list) or len(w) != n:
            raise InputError(f"scores.weights: one weight per observation ({n})")
        w = [_num(v, "scores.weights") for v in w]
        if any(v < 0 for v in w):
            raise InputError("scores.weights: must be >= 0")
    else:
        w = [1.0] * n
    bets = sec.get("bets", "probability")
    if bets not in ("probability", "equal", "meta_labeling"):
        raise InputError("scores.bets: 'probability', 'equal' or 'meta_labeling'")
    if bets == "meta_labeling" and k != 2:
        raise InputError("scores.bets: meta_labeling needs two classes")
    pos = k - 1
    if "positive" in sec:
        if k != 2:
            raise InputError("scores.positive: only for two classes")
        if json.dumps(sec["positive"]) not in index:
            raise InputError("scores.positive: must be one of the classes")
        pos = index[json.dumps(sec["positive"])]
    confident = _num(sec.get("confident", 0.8), "scores.confident")
    if not 0.5 <= confident < 1:
        raise InputError("scores.confident: in [0.5, 1)")
    configs = sec.get("configs")
    if not isinstance(configs, list) or not configs:
        raise InputError("scores.configs: a non-empty list")
    if len(configs) > MAX_CONFIGS:
        raise InputError(f"scores.configs: at most {MAX_CONFIGS}")
    if len(configs) * n * k > MAX_CELLS:
        raise InputError(f"scores: configs x observations x classes must be at most {MAX_CELLS}")
    fold_ids = []
    for f in folds:
        if f not in fold_ids:
            fold_ids.append(f)
    if len(fold_ids) < 2:
        raise InputError("scores.folds: need at least two folds")
    members = {f: [i for i in range(n) if folds[i] == f] for f in fold_ids}
    for f, idx in members.items():
        if sum(w[i] for i in idx) <= 0:
            raise InputError(f"scores.folds: fold {f!r} has zero total weight")
    total_w = [0.0] * k
    for yi, wi in zip(y, w):
        total_w[yi] += wi
    # baselines: class shares of the other folds
    base_folds = []
    for f in fold_ids:
        idx = members[f]
        sh = list(total_w)
        for i in idx:
            sh[y[i]] -= w[i]
        s = sum(sh)
        if s <= 0:
            raise InputError("scores: a fold holds all the weight; need weight outside each fold")
        share = [max(v / s, 0.0) for v in sh]
        base_folds.append(_baseline([y[i] for i in idx], [w[i] for i in idx], share, classes, pos))
    metrics = ["log_loss", "accuracy", "brier"] + (["f1"] if k == 2 else [])
    lower = {"log_loss": True, "brier": True, "accuracy": False, "f1": False}
    baseline = {m: _r(_mean([b[m] for b in base_folds])) for m in metrics}

    names, results, raw = [], [], {}
    for ci, c in enumerate(configs):
        where = f"scores.configs[{ci}]"
        _refuse_unknown(c, {"name", "params", "proba", "p"}, where)
        name = c.get("name", f"config_{ci}")
        if not isinstance(name, str) or not name:
            raise InputError(f"{where}.name: a non-empty string")
        if name in names:
            raise InputError(f"{where}.name: duplicate name {name!r}")
        names.append(name)
        if ("proba" in c) == ("p" in c):
            raise InputError(f"{where}: give exactly one of 'proba' or 'p'")
        if "p" in c:
            if k != 2:
                raise InputError(f"{where}.p: only for two classes; use 'proba'")
            pv = c["p"]
            if not isinstance(pv, list) or len(pv) != n:
                raise InputError(f"{where}.p: one probability per observation ({n})")
            rows = []
            for v in pv:
                v = _num(v, f"{where}.p")
                if not 0 <= v <= 1:
                    raise InputError(f"{where}.p: probabilities must be in [0, 1]")
                rows.append([1 - v, v])
        else:
            pr = c["proba"]
            if not isinstance(pr, list) or len(pr) != n:
                raise InputError(f"{where}.proba: one row per observation ({n})")
            rows = []
            for r in pr:
                if not isinstance(r, list) or len(r) != k:
                    raise InputError(f"{where}.proba: each row needs {k} probabilities (one per class)")
                r = [_num(v, f"{where}.proba") for v in r]
                if any(v < 0 or v > 1 for v in r):
                    raise InputError(f"{where}.proba: probabilities must be in [0, 1]")
                if abs(sum(r) - 1) > 1e-4:
                    raise InputError(f"{where}.proba: each row must sum to 1")
                rows.append(r)
        per_fold = []
        conf_w = conf_ll = all_ll = 0.0
        for f in fold_ids:
            idx = members[f]
            m, cw, cl, tl = _fold_metrics([rows[i] for i in idx], [y[i] for i in idx], [w[i] for i in idx],
                                          classes, pos, confident)
            per_fold.append(m)
            conf_w += cw
            conf_ll += cl
            all_ll += tl
        raw[name] = per_fold
        row = {"name": name}
        if "params" in c:
            row["params"] = c["params"]
        for m in metrics:
            vals = [pf[m] for pf in per_fold]
            row[m] = {"mean": _r(_mean(vals)), "se": _r(_se(vals)),
                      "per_fold": [_r(v) for v in vals]}
        mean_top = sum(wi * max(r) for r, wi in zip(rows, w)) / sum(w)
        row["mean_top_probability"] = _r(mean_top)
        row["confident_misses"] = {"weight_share": _r(conf_w / sum(w)),
                                   "log_loss_share": _r(conf_ll / all_ll) if all_ll > 0 else 0.0}
        if k == 2:
            row["calibration"] = _calibration(rows, y, w, pos)
        results.append(row)

    primary = {"probability": "log_loss", "equal": "accuracy", "meta_labeling": "f1"}[bets]

    def best_of(m):
        key = (lambda r: r[m]["mean"]) if lower[m] else (lambda r: -r[m]["mean"])
        return min(results, key=key)

    winners = {m: best_of(m)["name"] for m in metrics}
    best = best_of(primary)
    se_b = best[primary]["se"] or 0.0
    close = [r["name"] for r in results
             if (r[primary]["mean"] <= best[primary]["mean"] + se_b if lower[primary]
                 else r[primary]["mean"] >= best[primary]["mean"] - se_b)]
    # paired fold differences, best minus baseline
    diffs = []
    for pf, b in zip(raw[best["name"]], base_folds):
        pf_val = pf[primary]
        diffs.append((b[primary] - pf_val) if lower[primary] else (pf_val - b[primary]))
    gap = _mean(diffs)
    se_gap = _se(diffs)
    trials = sec.get("trials", len(configs))
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < len(configs):
        raise InputError(f"scores.trials: an integer >= the number of configs ({len(configs)})")
    order = sorted(results, key=(lambda r: r[primary]["mean"]) if lower[primary] else (lambda r: -r[primary]["mean"]))
    out = {"observations": n, "folds": len(fold_ids), "classes": classes, "bets": bets,
           "primary_score": primary, "lower_is_better": lower[primary], "baseline": baseline,
           "best": best["name"], "best_minus_baseline": {"gain": _r(gap), "se": _r(se_gap),
                                                          "in_se": _r(gap / se_gap, 2) if se_gap else None},
           "within_one_se_of_best": close, "winner_by_score": winners, "trials": trials,
           "ranking": [r["name"] for r in order], "configs": results}
    # warnings
    if len(fold_ids) < 5:
        warnings.append(f"Only {len(fold_ids)} folds: the standard errors are rough.")
    if se_gap is not None and gap <= 2 * se_gap:
        warnings.append(f"The best configuration does not beat the constant baseline by 2 standard errors on "
                        f"{primary}: there may be nothing to tune.")
    if se_gap is None or gap <= 0:
        warnings.append(f"The best configuration is not better than the constant baseline on {primary}.")
    if winners["accuracy"] != winners["log_loss"]:
        warnings.append(f"Accuracy picks {winners['accuracy']!r}, log loss picks {winners['log_loss']!r}. "
                        "Accuracy ignores confidence; if positions are sized by probability, use log loss "
                        "(AFML 9.4).")
    if bets == "meta_labeling":
        warnings.append("F1 scores the 0.5 threshold only and ignores the probabilities. If bet sizes come from "
                        "the probability (AFML ch. 10), check log loss too.")
    if "weights" not in sec:
        warnings.append("No sample weights: every observation counts the same. AFML 9.4 scores with the "
                        "sample weights (e.g. absolute returns); note that GridSearchCV does not weight the "
                        "score unless metadata routing is enabled.")
    worst = max(results, key=lambda r: r["confident_misses"]["log_loss_share"])
    if worst["confident_misses"]["log_loss_share"] > 0.5:
        warnings.append(f"{worst['name']!r}: more than half its log loss comes from confident misses "
                        f"(wrong with p >= {confident}); it is overconfident.")
    if trials > 1:
        warnings.append(f"The best CV score is the maximum of {trials} trials and is biased upward. Estimate "
                        "performance with nested CV or a held-out period the search never saw, and record the "
                        "trial count (selection-bias-check).")
    if len(close) > 1:
        warnings.append(f"{len(close)} configurations are within one standard error of the best; the ranking "
                        "among them is noise. Prefer the simplest of them.")
    return out


def _calibration(rows, y, w, pos, bins=5):
    edges = [i / bins for i in range(bins + 1)]
    out = []
    ece = 0.0
    tw = sum(w)
    for b in range(bins):
        lo, hi = edges[b], edges[b + 1]
        idx = [i for i, r in enumerate(rows) if (lo <= r[pos] < hi) or (b == bins - 1 and r[pos] == 1.0)]
        sw = sum(w[i] for i in idx)
        if sw <= 0:
            continue
        mp = sum(w[i] * rows[i][pos] for i in idx) / sw
        fr = sum(w[i] for i in idx if y[i] == pos) / sw
        ece += sw / tw * abs(mp - fr)
        out.append({"bin": [lo, hi], "weight_share": _r(sw / tw), "mean_p": _r(mp), "observed": _r(fr)})
    return {"bins": out, "mean_abs_gap": _r(ece)}


# ----------------------------------------------------------------- sample
def run_sample(sec, warnings):
    _refuse_unknown(sec, {"space", "n", "seed", "grid", "folds"}, "sample")
    if ("space" in sec) == ("grid" in sec):
        raise InputError("sample: give exactly one of 'space' (random search) or 'grid'")
    folds = sec.get("folds")
    if folds is not None and (isinstance(folds, bool) or not isinstance(folds, int) or folds < 2):
        raise InputError("sample.folds: an integer >= 2")
    if "grid" in sec:
        g = sec["grid"]
        if not isinstance(g, dict) or not g:
            raise InputError("sample.grid: an object of parameter -> list of values")
        for key, vals in g.items():
            if not isinstance(vals, list) or not vals:
                raise InputError(f"sample.grid.{key}: a non-empty list")
        total = 1
        for vals in g.values():
            total *= len(vals)
        if total > MAX_CANDIDATES:
            raise InputError(f"sample.grid: {total} combinations; at most {MAX_CANDIDATES}")
        cands = [{}]
        for key, vals in g.items():
            cands = [dict(c, **{key: v}) for c in cands for v in vals]
        out = {"method": "grid", "nodes": total, "candidates": cands}
        if len(g) > 1:
            warnings.append("Grid search: each parameter is tried at only its listed values; with the same "
                            "budget, random search tries a new value of every parameter each time "
                            "(Bergstra & Bengio, 2012).")
    else:
        space = sec["space"]
        if not isinstance(space, dict) or not space:
            raise InputError("sample.space: an object of parameter -> distribution")
        n = sec.get("n")
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_CANDIDATES:
            raise InputError(f"sample.n: an integer from 1 to {MAX_CANDIDATES}")
        seed = sec.get("seed", 0)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise InputError("sample.seed: an integer")
        dists = {}
        for key, spec in space.items():
            where = f"sample.space.{key}"
            if not isinstance(spec, dict) or len(spec) != 1:
                raise InputError(f"{where}: one of log_uniform, uniform, int_uniform, int_log_uniform, choice")
            (kind, arg), = spec.items()
            if kind == "choice":
                if not isinstance(arg, list) or not arg:
                    raise InputError(f"{where}.choice: a non-empty list")
            elif kind in ("log_uniform", "uniform", "int_uniform", "int_log_uniform"):
                if not isinstance(arg, list) or len(arg) != 2:
                    raise InputError(f"{where}.{kind}: [low, high]")
                lo, hi = _num(arg[0], where), _num(arg[1], where)
                if not lo < hi:
                    raise InputError(f"{where}.{kind}: low must be below high")
                if kind in ("log_uniform", "int_log_uniform") and lo <= 0:
                    raise InputError(f"{where}.{kind}: low must be > 0")
                if kind.startswith("int") and (lo != int(lo) or hi != int(hi)):
                    raise InputError(f"{where}.{kind}: integer bounds")
                if kind == "uniform" and lo > 0 and hi / lo >= 100:
                    mid = math.sqrt(lo * hi)
                    warnings.append(f"{key}: uniform over [{arg[0]}, {arg[1]}] puts "
                                    f"{_r((hi - mid) / (hi - lo) * 100, 1)}% of draws above {_r(mid, 6)}, the "
                                    f"middle of the range on a log scale; for a scale parameter use log_uniform "
                                    f"(AFML 9.3.1).")
                arg = (lo, hi)
            else:
                raise InputError(f"{where}: unknown distribution {kind!r}")
            dists[key] = (kind, arg)
        rng = random.Random(seed)
        cands = []
        for _ in range(n):
            c = {}
            for key, (kind, arg) in dists.items():
                if kind == "choice":
                    c[key] = arg[rng.randrange(len(arg))]
                elif kind == "uniform":
                    c[key] = arg[0] + (arg[1] - arg[0]) * rng.random()
                elif kind == "log_uniform":
                    c[key] = math.exp(math.log(arg[0]) + (math.log(arg[1]) - math.log(arg[0])) * rng.random())
                elif kind == "int_uniform":
                    c[key] = int(arg[0]) + rng.randrange(int(arg[1]) - int(arg[0]) + 1)
                else:  # int_log_uniform: floor of a log-uniform draw on [low, high + 1)
                    lo, hi = math.log(arg[0]), math.log(arg[1] + 1)
                    v = int(math.floor(math.exp(lo + (hi - lo) * rng.random())))
                    c[key] = min(max(v, int(arg[0])), int(arg[1]))
            cands.append(c)
        out = {"method": "random", "n": n, "seed": seed, "candidates": cands}
    m = len(out["candidates"])
    if folds is not None:
        out["fits"] = {"search": m * folds, "with_refit": m * folds + 1}
    warnings.append(f"{m} candidates = {m} trials: record the count for the selection-bias check.")
    return out


# ----------------------------------------------------------------- nested
def run_nested(sec, warnings):
    _refuse_unknown(sec, {"inner_best", "outer", "lower_is_better"}, "nested")
    a, b = sec.get("inner_best"), sec.get("outer")
    if not isinstance(a, list) or not isinstance(b, list) or not a or len(a) != len(b):
        raise InputError("nested: inner_best and outer, one value per outer fold, same length")
    a = [_num(v, "nested.inner_best") for v in a]
    b = [_num(v, "nested.outer") for v in b]
    lower = sec.get("lower_is_better", True)
    if not isinstance(lower, bool):
        raise InputError("nested.lower_is_better: true or false")
    opt = [(y - x) if lower else (x - y) for x, y in zip(a, b)]
    out = {"outer_folds": len(a), "inner_best_mean": _r(_mean(a)), "outer_mean": _r(_mean(b)),
           "optimism": {"mean": _r(_mean(opt)), "se": _r(_se(opt))},
           "report": "outer_mean"}
    s = _se(opt)
    if s is not None and _mean(opt) > 2 * s:
        warnings.append("Nested CV: the inner best score is optimistic by more than 2 standard errors; "
                        "report the outer score, not the tuning score.")
    if len(a) < 3:
        warnings.append("Nested CV with fewer than 3 outer folds: the optimism estimate is rough.")
    return out


def main(payload):
    _refuse_unknown(payload, {"scores", "sample", "nested"}, "input")
    if not any(k in payload for k in ("scores", "sample", "nested")):
        raise InputError("provide at least one of scores, sample, nested")
    warnings, out = [], {}
    if "scores" in payload:
        out["scores"] = run_scores(payload["scores"], warnings)
    if "sample" in payload:
        out["sample"] = run_sample(payload["sample"], warnings)
    if "nested" in payload:
        out["nested"] = run_nested(payload["nested"], warnings)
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
