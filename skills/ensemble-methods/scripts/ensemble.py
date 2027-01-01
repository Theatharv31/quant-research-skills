#!/usr/bin/env python3
"""Plan and diagnose an ensemble: bagged variance, majority-vote accuracy,
max_samples from label uniqueness, and, from the members' out-of-sample
predictions, how much averaging helped and whether more members would help.

Reads one JSON object on stdin and writes one JSON object on stdout.
Standard library only.

{
  "plan": {
    "variance": {"sigma": 1.0, "rho": 0.3,                 # one member's forecast sd; mean correlation
                 "n_estimators": [1, 10, 100, 1000]},
    "vote": {"accuracy": 0.55, "classes": 2,               # one member's accuracy p; k classes
             "n_estimators": [1, 11, 101, 1001]},
    "samples": {"uniqueness": 0.05}                        # mean label uniqueness, or:
             | {"labels": [{"uniqueness": 0.04}, ...]},    # labels from labeling-methods
               # optional in samples: "n_observations": 5000
  },
  "diagnose": {
    "kind": "value" | "probability" | "class",    # required with members
    "members": [[...], [...]],       # one list per member: its predictions on the same held-out
                                     # observations, in the same order. Averaged ensembles only
                                     # (bagging, random forests), not boosting stages.
    "y": [...],                      # optional: outcomes (value: number; probability: 0/1 or
                                     #           true/false; class: any label)
    "sizes": [1, 5, 10, 50],         # optional: ensemble sizes for the curve
    "oob_score": 0.68, "cv_scores": [0.52, 0.55, 0.49],   # optional, same metric for both
    "higher_is_better": true                              # false for losses
  }
}

At least one of plan and diagnose. Unknown keys are refused.

Sources and formulas (Lopez de Prado (2018), Advances in Financial Machine
Learning (AFML), ch. 6):
- Variance of the average of N forecasts with mean variance sigma^2 and mean
  correlation rho (6.3.1): sigma^2 (rho + (1 - rho) / N). As N grows it falls to
  sigma^2 rho, not to 0. n_within_10pct_of_floor is the smallest N with
  (1 - rho) / N <= 0.1 rho.
- Snippet 6.1 (6.3.2): P[X > N/k] for X ~ Binomial(N, p), the chance that the
  correct class gets more than N/k votes. The book calls X > N/k a necessary,
  non-sufficient condition for a correct majority vote (necessary if ties count
  as losses). For k = 2 and odd N it equals the vote's accuracy; for even N it
  drops ties and so understates it. For k >= 3 it usually overstates it, more so
  as N grows, but can understate it for small N divisible by k (ties).
  book_min_n is the book's "sufficiently large N", p / (p - 1/k)^2, for p > 1/k.
- plurality_accuracy (ours, exact under stated assumptions): members vote
  independently; each is correct with probability p, otherwise votes for one of
  the k - 1 wrong classes with equal probability; the class with most votes wins
  and ties are split at random. Computed exactly by summing over the number of
  correct votes and, for k >= 3, a recursion over the wrong classes. The same p
  on every observation is also assumed: real members are better on some
  observations than others, and the vote can then gain or lose more
  (Breiman, 1996: "poor predictors can be transformed into worse ones").
- max_samples (6.3.3, 4.5): the fraction of observations drawn for each member
  set to the mean uniqueness of the labels ("or a small multiple of that", 4.5),
  as the book suggests for sklearn's BaggingClassifier. sum_of_uniqueness is mean
  uniqueness x n_observations; draws_per_member is its rounded value.

Diagnostics (members' predictions on the same out-of-sample observations):
- within_obs_spread: the mean over observations of the variance across members
  (n - 1 denominator). Members fitted on resamples of one training set are
  independent draws given that set, so this estimates the part of one member's
  variance that more members average away: sigma^2 (1 - rho) in the book's 6.3.1
  notation, where sigma^2 and rho are over the randomness of training at a fixed
  x. The shared part, sigma^2 rho, cannot be estimated from one fit; it needs
  refits on other training sets.
- cross_obs_var and cross_obs_corr: mean variance of each member's predictions
  across the observations, and mean covariance between members over distinct
  pairs / cross_obs_var. These are NOT the book's sigma^2 and rho: they mostly
  reflect shared signal and how the features vary. Use them only to see whether
  members move together. The near-copies warning (within_obs_spread under 1% of
  cross_obs_var) is a rough heuristic.
- For value and probability with y, squared error (MSE; for probabilities this is
  the Brier score). constant_forecast is the error of always forecasting the mean
  of y (its variance; for 0/1 outcomes, share x (1 - share)), a reference that
  uses the test outcomes, so it is slightly optimistic. Ambiguity decomposition (Krogh & Vedelsby, 1995): the
  ensemble's MSE = mean member MSE - mean ambiguity, where ambiguity is the mean
  squared distance of members from the ensemble average. Exact for a simple
  average.
- Expected MSE of an n-member average drawn at random (without replacement) from
  the N members: MSE_N + s2 (1/n - 1/N), where s2 is the mean over observations of
  the variance across members (n - 1 denominator). limit_gain = s2 / N estimates
  how much lower the MSE of an unlimited ensemble would be (members assumed
  exchangeable, as in bagging). Algebra, not from the book.
- class: plurality vote; a tie scores 1/(number tied) if the true label is among
  them (the expected accuracy of a random tie-break), and tied_votes counts the
  ties. Accuracy of the vote, mean and best member; vote accuracy for n members
  averaged over 50 random subsets (fixed seed). With y, Breiman's (2001, section 2)
  strength and correlation: raw margin rmg = I(h = y) - I(h = j), j the wrong
  class with most votes for that observation (Definition 2.2); mr = its mean over
  members; strength s = mean of mr over observations; rho_bar = mean over distinct
  member pairs of cov(rmg_i, rmg_j) / mean over distinct pairs of sd_i sd_j
  (eq. 7 and the definition of rho_bar below it); bound = rho_bar (1 - s^2) / s^2
  (Theorem 2.3, for s > 0; the paper calls it likely loose). Estimated from the
  observations and members given, not from the population.
- OOB vs CV: oob_score minus the mean of cv_scores, and that gap over the naive
  standard error sd(cv_scores) / sqrt(folds). Fold scores are dependent, and no
  unbiased estimator of the variance of k-fold CV exists (Bengio & Grandvalet,
  2004), so gap_in_naive_se is a rough guide, not a test. AFML 6.3.3: with
  redundant (overlapping) labels, out-of-bag scores are inflated; use purged
  cross-validation (AFML ch. 7) instead.
"""

from __future__ import annotations

import json
import math
import sys

_TOP_KEYS = ("plan", "diagnose")
_MAX_VOTE_WORK = 40_000_000      # inner steps of the plurality recursion, about 20 s
_MAX_DIAG = 20_000_000           # members x observations
_SUBSETS = 50
_MAX_N = 1_000_000               # largest ensemble size the planner accepts


# ---------------------------------------------------------------- validation

def _check_keys(spec, allowed, field):
    if not isinstance(spec, dict):
        raise ValueError(f"{field} must be an object")
    extra = set(spec) - set(allowed)
    if extra:
        raise ValueError(f"{field}: unknown keys {sorted(extra)}")


def _num(x, field):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    try:
        v = float(x)
    except OverflowError:
        raise ValueError(f"{field} must be a finite number") from None
    if not math.isfinite(v):
        raise ValueError(f"{field} must be a finite number")
    return v


def _int(x, field, minimum):
    if isinstance(x, bool) or not isinstance(x, int) or x < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return x


def _int_list(x, field, minimum, default, maximum=None):
    if x is None:
        return list(default)
    if not isinstance(x, list) or not x:
        raise ValueError(f"{field} must be a non-empty list of integers")
    vals = [_int(v, f"{field}[{i}]", minimum) for i, v in enumerate(x)]
    if maximum is not None and max(vals) > maximum:
        raise ValueError(f"{field}: at most {maximum}")
    return sorted(set(vals))


# ---------------------------------------------------------------- plan

def plan_variance(spec):
    _check_keys(spec, ("sigma", "rho", "n_estimators"), "plan.variance")
    if "sigma" not in spec or "rho" not in spec:
        raise ValueError("plan.variance needs sigma (one member's forecast sd) and rho (mean correlation)")
    sigma = _num(spec["sigma"], "plan.variance.sigma")
    rho = _num(spec["rho"], "plan.variance.rho")
    if sigma <= 0:
        raise ValueError("plan.variance.sigma must be > 0")
    if not 0 <= rho <= 1:
        raise ValueError("plan.variance.rho must be between 0 and 1")
    ns = _int_list(spec.get("n_estimators"), "plan.variance.n_estimators", 1, (1, 10, 100, 1000), _MAX_N)
    s2 = sigma * sigma
    rows = []
    for n in ns:
        v = s2 * (rho + (1 - rho) / n)
        rows.append({"n": n, "variance": v, "sd": math.sqrt(v), "share_of_single": v / s2})
    return {"sigma": sigma, "rho": rho, "rows": rows, "floor_variance": s2 * rho,
            "floor_sd": math.sqrt(s2 * rho),
            "n_within_10pct_of_floor": (max(1, math.ceil((1 - rho) / (0.1 * rho) - 1e-12)) if rho > 0 else None)}


def _log_binom_pmf(n, i, p):
    if p <= 0:
        return 0.0 if i == 0 else -math.inf
    if p >= 1:
        return 0.0 if i == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            + i * math.log(p) + (n - i) * math.log1p(-p))


def _binom_pmf(n, i, p):
    lp = _log_binom_pmf(n, i, p)
    return math.exp(lp) if lp > -745 else 0.0


def book_vote(n, p, k):
    """Snippet 6.1: 1 - sum_{i=0}^{floor(N/k)} C(N,i) p^i (1-p)^(N-i)."""
    top = int(math.floor(n / k))
    return max(0.0, 1.0 - sum(_binom_pmf(n, i, p) for i in range(0, top + 1)))


def _support(n, p, width=12.0):
    """Indices carrying essentially all Binomial(n, p) mass."""
    mu, sd = n * p, math.sqrt(max(n * p * (1 - p), 0.0))
    return max(0, int(math.floor(mu - width * sd - 1))), min(n, int(math.ceil(mu + width * sd + 1)))


def _wrong_ok(c, m, r):
    """E[1{all r wrong counts <= c} / (1 + #counts equal to c)] for m votes spread
    uniformly over r classes. Returns (value, work)."""
    # f[t][mm]: probability of mm votes still to place and t ties so far
    f = [[0.0] * (m + 1) for _ in range(r + 1)]
    f[0][m] = 1.0
    work = 0
    for cls in range(r, 0, -1):          # cls classes still to fill, this one included
        g = [[0.0] * (m + 1) for _ in range(r + 1)]
        q = 1.0 / cls
        for t in range(r + 1):
            row = f[t]
            for mm in range(m + 1):
                pr = row[mm]
                if pr == 0.0:
                    continue
                if cls == 1:
                    j_lo, j_hi = mm, mm
                else:
                    j_lo, j_hi = _support(mm, q)
                j_hi = min(j_hi, c)
                for j in range(j_lo, j_hi + 1):
                    w = _binom_pmf(mm, j, q) if cls > 1 else 1.0
                    if w == 0.0:
                        continue
                    nt = t + 1 if j == c else t
                    g[nt][mm - j] += pr * w
                work += max(1, j_hi - j_lo + 1)
        f = g
    return sum(f[t][0] / (1 + t) for t in range(r + 1)), work


def plurality_accuracy(n, p, k, budget):
    lo, hi = _support(n, p)
    if k == 2:
        total = 0.0
        for c in range(lo, hi + 1):
            w = _binom_pmf(n, c, p)
            if 2 * c > n:
                total += w
            elif 2 * c == n:
                total += 0.5 * w
        return min(1.0, total), 0
    total, work = 0.0, 0
    for c in range(lo, hi + 1):
        w = _binom_pmf(n, c, p)
        if w == 0.0:
            continue
        m = n - c
        if c * (k - 1) < m:               # some wrong class must exceed c
            continue
        val, wk = _wrong_ok(c, m, k - 1)
        work += wk
        if work > budget:
            return None, work
        total += w * val
    return min(1.0, total), work


def plan_vote(spec):
    _check_keys(spec, ("accuracy", "classes", "n_estimators"), "plan.vote")
    if "accuracy" not in spec or "classes" not in spec:
        raise ValueError("plan.vote needs accuracy (one member's probability of a correct vote) and classes")
    p = _num(spec["accuracy"], "plan.vote.accuracy")
    if not 0 < p < 1:
        raise ValueError("plan.vote.accuracy must be between 0 and 1 (exclusive)")
    k = _int(spec["classes"], "plan.vote.classes", 2)
    ns = _int_list(spec.get("n_estimators"), "plan.vote.n_estimators", 1, (1, 11, 101, 1001), _MAX_N)
    budget = _MAX_VOTE_WORK
    rows = []
    for n in ns:
        acc, work = plurality_accuracy(n, p, k, budget)
        budget -= work
        rows.append({"n": n, "book_snippet_6_1": book_vote(n, p, k),
                     "plurality_accuracy": acc})
    out = {"accuracy": p, "classes": k, "chance": 1.0 / k, "rows": rows,
           "book_min_n": (p / (p - 1.0 / k) ** 2 if p > 1.0 / k else None)}
    return out


def plan_samples(spec):
    _check_keys(spec, ("uniqueness", "labels", "n_observations"), "plan.samples")
    if ("uniqueness" in spec) == ("labels" in spec):
        raise ValueError("plan.samples needs exactly one of uniqueness or labels")
    if "uniqueness" in spec:
        u = _num(spec["uniqueness"], "plan.samples.uniqueness")
        n_lab = None
    else:
        labels = spec["labels"]
        if not isinstance(labels, list) or not labels:
            raise ValueError("plan.samples.labels must be a non-empty list of labels with a uniqueness field")
        us = []
        for i, lab in enumerate(labels):
            if not isinstance(lab, dict) or "uniqueness" not in lab:
                raise ValueError(f"plan.samples.labels[{i}] has no uniqueness (run labeling-methods with "
                                 "include_labels true)")
            us.append(_num(lab["uniqueness"], f"plan.samples.labels[{i}].uniqueness"))
        u = sum(us) / len(us)
        n_lab = len(us)
    if not 0 < u <= 1:
        raise ValueError("uniqueness must be in (0, 1]")
    n_obs = spec.get("n_observations", n_lab)
    if n_obs is not None:
        n_obs = _int(n_obs, "plan.samples.n_observations", 1)
    out = {"mean_uniqueness": u, "max_samples": u,
           "sum_of_uniqueness": (u * n_obs if n_obs else None),
           "n_observations": n_obs,
           "draws_per_member": (max(1, round(u * n_obs)) if n_obs else None)}
    return out


# ---------------------------------------------------------------- diagnose

class _Rng:
    """Small deterministic generator (64-bit LCG), so results match across Pythons."""

    def __init__(self, seed):
        self.s = seed & 0xFFFFFFFFFFFFFFFF

    def below(self, n):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return (self.s >> 33) % n

    def sample(self, n, k):
        idx = list(range(n))
        for i in range(k):
            j = i + self.below(n - i)
            idx[i], idx[j] = idx[j], idx[i]
        return idx[:k]


def _mean(xs):
    return sum(xs) / len(xs)


def _var(xs, ddof=0):
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - ddof)


def _default_sizes(n_members):
    out, s = [], 1
    while s < n_members:
        out.extend(x for x in (s, 2 * s, 5 * s) if x < n_members)
        s *= 10
    return sorted(set(out + [n_members]))


def _label(v, field):
    """Class labels: strings or integers; booleans and whole-number floats become integers."""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float) and math.isfinite(v) and v == int(v):
        return int(v)
    if isinstance(v, (str, int)):
        return v
    if isinstance(v, list):
        raise ValueError(f"{field} is a list; pass one predicted label per observation")
    raise ValueError(f"{field} must be a class label (string or integer)")


def _value(v, field, kind):
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, list):
        hint = ("; for probability, pass each member's predict_proba(X)[:, 1]" if kind == "probability"
                else "; pass one number per observation")
        raise ValueError(f"{field} is a list{hint}")
    return _num(v, field)


def _load_members(spec, kind):
    members = spec.get("members")
    if not isinstance(members, list) or len(members) < 2:
        raise ValueError("diagnose.members must be a list of at least 2 members' prediction lists")
    n_obs = None
    out = []
    for i, m in enumerate(members):
        if not isinstance(m, list) or not m:
            raise ValueError(f"diagnose.members[{i}] must be a non-empty list of predictions")
        if n_obs is None:
            n_obs = len(m)
        elif len(m) != n_obs:
            raise ValueError(f"diagnose.members[{i}] has {len(m)} predictions, members[0] has {n_obs}; "
                             "every member must predict the same observations in the same order")
        if kind == "class":
            out.append([_label(v, f"diagnose.members[{i}][{j}]") for j, v in enumerate(m)])
        else:
            row = [_value(v, f"diagnose.members[{i}][{j}]", kind) for j, v in enumerate(m)]
            if kind == "probability" and any(v < 0 or v > 1 for v in row):
                raise ValueError(f"diagnose.members[{i}] has a probability outside [0, 1]")
            out.append(row)
    if len(out) * n_obs > _MAX_DIAG:
        raise ValueError(f"members x observations = {len(out) * n_obs} exceeds {_MAX_DIAG}; "
                         "use fewer observations or members")
    return out, n_obs


def _load_y(spec, kind, n_obs):
    if "y" not in spec or spec["y"] is None:
        return None
    y = spec["y"]
    if not isinstance(y, list) or len(y) != n_obs:
        raise ValueError(f"diagnose.y must be a list with one outcome per observation ({n_obs}, the length "
                         "of each member's list); members must be one list per member. Transposed?")
    if kind == "class":
        return [_label(v, f"diagnose.y[{j}]") for j, v in enumerate(y)]
    vals = [_value(v, f"diagnose.y[{j}]", kind) for j, v in enumerate(y)]
    if kind == "probability" and any(v not in (0.0, 1.0) for v in vals):
        raise ValueError("diagnose.y must be 0 or 1 when kind is probability: 1 where the outcome is the "
                         "class whose probability the members give (classes_[1] in scikit-learn)")
    return vals


def diag_numeric(members, n_obs, y, sizes, kind):
    N = len(members)
    means = [_mean(m) for m in members]
    variances = [_var(m) for m in members]
    sigma2 = _mean(variances)
    avg = [sum(m[j] for m in members) / N for j in range(n_obs)]
    var_avg = _var(avg)
    # mean pairwise covariance from Var(sum) = sum var_i + sum_{i != j} cov_ij
    sum_var = sum(variances)
    var_sum = var_avg * N * N
    mean_cov = (var_sum - sum_var) / (N * (N - 1))
    rho = mean_cov / sigma2 if sigma2 > 0 else None
    out = {"members": N, "observations": n_obs, "kind": kind,
           "cross_obs_var": sigma2, "cross_obs_corr": rho,
           "member_mean_range": [min(means), max(means)]}
    # within-observation spread (n - 1 denominator) and ambiguity (n denominator)
    s2_obs = []
    for j in range(n_obs):
        col = [m[j] for m in members]
        s2_obs.append(_var(col, ddof=1))
    s2 = _mean(s2_obs)
    out["within_obs_spread"] = s2
    if y is not None:
        mse = [_mean([(m[j] - y[j]) ** 2 for j in range(n_obs)]) for m in members]
        ens_mse = _mean([(avg[j] - y[j]) ** 2 for j in range(n_obs)])
        ambiguity = s2 * (N - 1) / N
        name = "brier" if kind == "probability" else "mse"
        sc = {"metric": name, "ensemble": ens_mse, "mean_member": _mean(mse),
              "best_member": min(mse), "worst_member": max(mse),
              "ambiguity": ambiguity,
              "mean_member_minus_ambiguity": _mean(mse) - ambiguity,
              "constant_forecast": _var(y),
              "limit_gain": s2 / N,
              "curve": [{"n": n, "expected": ens_mse + s2 * (1.0 / n - 1.0 / N)} for n in sizes]}
        if kind == "probability":
            acc = [_mean([1.0 if (m[j] >= 0.5) == (y[j] == 1.0) else 0.0 for j in range(n_obs)])
                   for m in members]
            sc["accuracy_at_0_5"] = {
                "ensemble": _mean([1.0 if (avg[j] >= 0.5) == (y[j] == 1.0) else 0.0 for j in range(n_obs)]),
                "mean_member": _mean(acc), "best_member": max(acc),
                "base_rate": max(_mean(y), 1 - _mean(y))}
        out["score"] = sc
    else:
        out["spread_curve"] = [{"n": n, "expected_extra_vs_full": s2 * (1.0 / n - 1.0 / N)} for n in sizes]
    return out


def _plurality(votes):
    """The labels with most votes, sorted."""
    counts = {}
    for v in votes:
        counts[v] = counts.get(v, 0) + 1
    best = max(counts.values())
    return sorted((c for c in counts if counts[c] == best), key=lambda c: (str(type(c)), c))


def _vote_score(top, truth):
    """Expected accuracy of the vote with a random tie-break."""
    return 1.0 / len(top) if truth in top else 0.0


def diag_class(members, n_obs, y, sizes):
    N = len(members)
    votes = [[m[j] for m in members] for j in range(n_obs)]
    tops = [_plurality(col) for col in votes]
    ties = sum(1 for t in tops if len(t) > 1)
    agree = _mean([sum(1 for v in col if v == t[0]) / N for col, t in zip(votes, tops)])
    out = {"members": N, "observations": n_obs, "kind": "class",
           "mean_agreement_with_vote": agree, "tied_votes": ties}
    if y is not None:
        acc = [_mean([1.0 if m[j] == y[j] else 0.0 for j in range(n_obs)]) for m in members]
        classes = sorted(set(y) | {v for m in members for v in m}, key=lambda c: (str(type(c)), c))
        freq = max(sum(1 for v in y if v == c) for c in classes) / n_obs
        rng = _Rng(20270101)
        curve = []
        for n in sizes:
            reps = 1 if n == N else _SUBSETS
            tot = 0.0
            for _ in range(reps):
                idx = rng.sample(N, n)
                tot += _mean([_vote_score(_plurality([votes[j][i] for i in idx]), y[j])
                              for j in range(n_obs)])
            curve.append({"n": n, "accuracy": tot / reps})
        # Breiman (2001), 2.2: raw margin rmg = I(h = Y) - I(h = j_hat), j_hat the wrong class
        # with most votes; mr = mean over members; s = mean of mr; rho_bar over distinct pairs
        j_hat = []
        for col, t in zip(votes, y):
            counts = {}
            for v in col:
                if v != t:
                    counts[v] = counts.get(v, 0) + 1
            j_hat.append(min(counts, key=lambda c: (-counts[c], str(type(c)), c)) if counts else None)
        rmg = [[(1.0 if m[j] == y[j] else 0.0) - (1.0 if j_hat[j] is not None and m[j] == j_hat[j] else 0.0)
                for j in range(n_obs)] for m in members]
        mr = [sum(r[j] for r in rmg) / N for j in range(n_obs)]
        strength = _mean(mr)
        var_i = [_var(r) for r in rmg]
        sds = [math.sqrt(v) for v in var_i]
        # distinct member pairs only: the finite-N var(mr) also holds each member's own
        # variance, which would add about (1 - rho) / N
        pair_cov = (_var(mr) * N * N - sum(var_i)) / (N * (N - 1))
        pair_sd = (sum(sds) ** 2 - sum(v for v in var_i)) / (N * (N - 1))
        rho_bar = pair_cov / pair_sd if pair_sd > 0 else None
        out["breiman"] = {"strength": strength, "rho_bar": rho_bar,
                          "bound": (rho_bar * (1 - strength ** 2) / strength ** 2
                                    if rho_bar is not None and strength > 0 else None),
                          "error_of_vote_margin": _mean([1.0 if v < 0 else 0.0 for v in mr])}
        out["score"] = {"metric": "accuracy",
                        "ensemble": _mean([_vote_score(t, v) for t, v in zip(tops, y)]),
                        "mean_member": _mean(acc), "best_member": max(acc), "worst_member": min(acc),
                        "most_frequent_class_share": freq, "classes": len(classes), "curve": curve}
    return out


def diag_oob(spec):
    if "oob_score" not in spec and "cv_scores" not in spec:
        return None
    if "oob_score" not in spec or "cv_scores" not in spec:
        raise ValueError("diagnose needs both oob_score and cv_scores to compare them")
    oob = _num(spec["oob_score"], "diagnose.oob_score")
    cv = spec["cv_scores"]
    if not isinstance(cv, list) or len(cv) < 2:
        raise ValueError("diagnose.cv_scores must be a list of at least 2 fold scores")
    cv = [_num(v, f"diagnose.cv_scores[{i}]") for i, v in enumerate(cv)]
    hib = spec.get("higher_is_better", True)
    if not isinstance(hib, bool):
        raise ValueError("diagnose.higher_is_better must be true or false")
    m = _mean(cv)
    se = math.sqrt(_var(cv, ddof=1) / len(cv))
    gap = (oob - m) if hib else (m - oob)
    return {"oob_score": oob, "cv_mean": m, "cv_naive_se": se, "folds": len(cv),
            "oob_better_by": gap, "gap_in_naive_se": (gap / se if se > 0 else None)}


def diagnose(spec):
    _check_keys(spec, ("kind", "members", "y", "sizes", "oob_score", "cv_scores", "higher_is_better"),
                "diagnose")
    kind = spec.get("kind")
    if ("members" in spec or kind is not None) and kind not in ("value", "probability", "class"):
        raise ValueError("diagnose.kind must be 'value', 'probability' or 'class'")
    if "members" not in spec:
        out = {}
    else:
        members, n_obs = _load_members(spec, kind)
        y = _load_y(spec, kind, n_obs)
        sizes = [n for n in _int_list(spec.get("sizes"), "diagnose.sizes", 1, _default_sizes(len(members)))]
        if any(n > len(members) for n in sizes):
            raise ValueError(f"diagnose.sizes cannot exceed the number of members ({len(members)})")
        if kind == "class":
            out = diag_class(members, n_obs, y, sizes)
        else:
            out = diag_numeric(members, n_obs, y, sizes, kind)
    oob = diag_oob(spec)
    if oob is not None:
        out["oob_vs_cv"] = oob
    if "members" not in spec and oob is None:
        raise ValueError("diagnose needs members, or oob_score with cv_scores")
    return out


# ---------------------------------------------------------------- warnings

def warnings(out):
    w = []
    plan = out.get("plan", {})
    v = plan.get("variance")
    if v and v["rho"] >= 0.9:
        w.append(f"rho = {v['rho']}: averaging can remove at most {1 - v['rho']:.0%} of one member's variance. "
                 "Decorrelate members first (max_samples at the labels' uniqueness, fewer features per split, "
                 "sequential bootstrap) before adding more of them")
    vo = plan.get("vote")
    if vo:
        if vo["accuracy"] <= vo["chance"]:
            w.append("member accuracy is at or below chance (1/k): if every observation is as hard as the "
                     "average, voting cannot make it better (AFML 6.3.2); fix the members (bias or noise) "
                     "first. With unbalanced classes, compare with the most frequent class's share instead")
        if vo["classes"] >= 3:
            w.append("with 3 or more classes, book_snippet_6_1 is P[X > N/k], a necessary condition only, "
                     "not the vote's accuracy (usually above it; below it for small N divisible by k). "
                     "Use plurality_accuracy")
        if any(r["plurality_accuracy"] is None for r in vo["rows"]):
            w.append("plurality_accuracy is null where the exact computation is too large; use smaller N")
        w.append("vote figures assume members err independently, with the same accuracy on every "
                 "observation; measure the vote on your data with diagnose")
    s = plan.get("samples")
    if s:
        if s["mean_uniqueness"] < 0.5:
            w.append(f"mean uniqueness {s['mean_uniqueness']:.3f}: labels overlap, so out-of-bag scores are "
                     "inflated and, the book argues, members become alike (AFML 6.3.3). "
                     "Set max_samples to it (or a small multiple, AFML 4.5), or use the sequential bootstrap, "
                     "and score by purged CV")
        if s["draws_per_member"] is not None and s["draws_per_member"] < 100:
            w.append(f"each member would see only {s['draws_per_member']} observations; "
                     "keep members simple (shallow trees) or get more labels")
    d = out.get("diagnose", {})
    if d.get("within_obs_spread") is not None and d["cross_obs_var"] > 0 and \
            d["within_obs_spread"] < 0.01 * d["cross_obs_var"]:
        w.append("members barely disagree on any observation (within_obs_spread under 1% of cross_obs_var): "
                 "they are nearly the same model, so more of them add little")
    sc = d.get("score")
    if sc and sc.get("metric") in ("mse", "brier"):
        if sc["ensemble"] > sc["best_member"]:
            w.append("one member beats the ensemble on these observations; with many members this is "
                     "expected by chance, so do not pick that member by this score (selection-bias-check)")
        if sc["ensemble"] >= sc["constant_forecast"]:
            w.append("the ensemble's error is no lower than that of a constant forecast at the mean outcome "
                     "(constant_forecast, computed on these same outcomes): no detectable skill on these observations")
        if sc["limit_gain"] > 0.01 * sc["ensemble"]:
            w.append("more members would still lower the error by more than 1% (limit_gain)")
    if sc and sc.get("metric") == "accuracy":
        if sc["ensemble"] <= sc["most_frequent_class_share"]:
            w.append("the vote is no more accurate than always predicting the most frequent class")
    if sc and "accuracy_at_0_5" in sc:
        a = sc["accuracy_at_0_5"]
        if a["ensemble"] <= a["base_rate"]:
            w.append("accuracy at 0.5 is no better than always predicting the more frequent outcome")
    o = d.get("oob_vs_cv")
    if o and o["oob_better_by"] > 0 and (o["gap_in_naive_se"] is None or o["gap_in_naive_se"] > 2):
        w.append("the out-of-bag score beats the cross-validated score by more than 2 naive standard errors: "
                 "with overlapping labels the out-of-bag score is inflated (AFML 6.3.3). Report the "
                 "purged CV score, not the out-of-bag one")
    if d.get("observations") is not None and d["observations"] < 100:
        w.append(f"only {d['observations']} observations: the scores are noisy")
    return w


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            raise ValueError("input must be a JSON object")
        _check_keys(payload, _TOP_KEYS, "input")
        if not payload:
            raise ValueError("provide plan, diagnose or both")
        out = {}
        if "plan" in payload:
            spec = payload["plan"]
            _check_keys(spec, ("variance", "vote", "samples"), "plan")
            if not spec:
                raise ValueError("plan needs at least one of variance, vote, samples")
            out["plan"] = {}
            if "variance" in spec:
                out["plan"]["variance"] = plan_variance(spec["variance"])
            if "vote" in spec:
                out["plan"]["vote"] = plan_vote(spec["vote"])
            if "samples" in spec:
                out["plan"]["samples"] = plan_samples(spec["samples"])
        if "diagnose" in payload:
            out["diagnose"] = diagnose(payload["diagnose"])
        out["warnings"] = warnings(out)
    except (ValueError, TypeError, AttributeError, ZeroDivisionError, OverflowError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
