"""Tests for skills/ensemble-methods/scripts/ensemble.py.

Expected values are recomputed here independently: binomial sums with math.comb,
plurality accuracy by enumerating every vote count, and the algebraic identities
of the diagnostics. The helper was also checked against numpy, scipy, Monte Carlo
and scikit-learn forests (see docs/methodology.md)."""

import math
import unittest
from fractions import Fraction

from helpers import run_script


def run(payload):
    return run_script("ensemble-methods", "ensemble.py", payload)


def run_ok(test, payload):
    code, out, err = run(payload)
    test.assertEqual(code, 0, err)
    return out


def refused(test, payload, fragment):
    code, out, err = run(payload)
    test.assertEqual(code, 2)
    test.assertIsNone(out)
    test.assertIn(fragment, err)


class Lcg:
    def __init__(self, seed):
        self.s = seed

    def uniform(self):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) % 2 ** 64
        return (self.s >> 11) / 2 ** 53


def snippet_6_1(n, p, k):
    return 1 - sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, int(n / k) + 1))


def plurality_enumerated(n, p, k):
    """Sum over every vector of vote counts (exact, small n)."""
    q = (1 - p) / (k - 1)

    def comps(total, parts):
        if parts == 1:
            yield (total,)
            return
        for i in range(total + 1):
            for rest in comps(total - i, parts - 1):
                yield (i,) + rest

    acc = 0.0
    for cnt in comps(n, k):
        coef = math.factorial(n)
        for c in cnt:
            coef //= math.factorial(c)
        pr = coef * p ** cnt[0] * math.prod(q ** c for c in cnt[1:])
        top = max(cnt)
        if cnt[0] == top:
            acc += pr / sum(1 for c in cnt if c == top)
    return acc


class PlanVariance(unittest.TestCase):
    def test_book_formula(self):
        out = run_ok(self, {"plan": {"variance": {"sigma": 2.0, "rho": 0.3, "n_estimators": [1, 4, 100]}}})
        v = out["plan"]["variance"]
        for row in v["rows"]:
            self.assertAlmostEqual(row["variance"], 4.0 * (0.3 + 0.7 / row["n"]), places=12)
        self.assertAlmostEqual(v["floor_variance"], 1.2, places=12)
        self.assertEqual(v["n_within_10pct_of_floor"], 24)     # 0.7 / N <= 0.03

    def test_rho_zero_and_one(self):
        v0 = run_ok(self, {"plan": {"variance": {"sigma": 1, "rho": 0}}})["plan"]["variance"]
        self.assertIsNone(v0["n_within_10pct_of_floor"])
        self.assertAlmostEqual(v0["rows"][-1]["variance"], 0.001, places=12)
        v1 = run_ok(self, {"plan": {"variance": {"sigma": 1, "rho": 1}}})
        self.assertEqual(v1["plan"]["variance"]["n_within_10pct_of_floor"], 1)
        self.assertTrue(any("averaging can remove" in w for w in v1["warnings"]))


class PlanVote(unittest.TestCase):
    def test_snippet_6_1_book_case(self):
        out = run_ok(self, {"plan": {"vote": {"accuracy": 1 / 3, "classes": 3, "n_estimators": [100]}}})
        row = out["plan"]["vote"]["rows"][0]
        self.assertAlmostEqual(row["book_snippet_6_1"], snippet_6_1(100, 1 / 3, 3), places=10)
        self.assertAlmostEqual(row["book_snippet_6_1"], 0.4812, places=4)
        # at chance the vote gains nothing, whatever Snippet 6.1 prints
        self.assertAlmostEqual(row["plurality_accuracy"], 1 / 3, places=4)
        self.assertTrue(any("at or below chance" in w for w in out["warnings"]))
        self.assertTrue(any("not the vote's accuracy" in w for w in out["warnings"]))

    def test_two_classes_closed_form(self):
        for n, p in ((11, 0.55), (10, 0.55), (101, 0.52), (1001, 0.51)):
            out = run_ok(self, {"plan": {"vote": {"accuracy": p, "classes": 2, "n_estimators": [n]}}})
            row = out["plan"]["vote"]["rows"][0]
            exact = sum(Fraction(math.comb(n, c)) * Fraction(p) ** c * Fraction(1 - p) ** (n - c)
                        * (1 if 2 * c > n else Fraction(1, 2) if 2 * c == n else 0) for c in range(n + 1))
            self.assertAlmostEqual(row["plurality_accuracy"], float(exact), places=10)
            self.assertAlmostEqual(row["book_snippet_6_1"], snippet_6_1(n, p, 2), places=10)
        # even N: the snippet drops ties, the vote splits them
        out = run_ok(self, {"plan": {"vote": {"accuracy": 0.55, "classes": 2, "n_estimators": [10]}}})
        row = out["plan"]["vote"]["rows"][0]
        self.assertLess(row["book_snippet_6_1"], row["plurality_accuracy"])

    def test_three_or_more_classes_enumerated(self):
        for n, p, k in ((9, 0.4, 3), (12, 0.3, 4), (7, 0.5, 5), (20, 0.45, 3)):
            out = run_ok(self, {"plan": {"vote": {"accuracy": p, "classes": k, "n_estimators": [n]}}})
            row = out["plan"]["vote"]["rows"][0]
            self.assertAlmostEqual(row["plurality_accuracy"], plurality_enumerated(n, p, k), places=10)
            self.assertGreaterEqual(row["book_snippet_6_1"], row["plurality_accuracy"])

    def test_small_n_divisible_by_k(self):
        # ties at X = N/k: the snippet counts them as losses, so here it is below the vote
        out = run_ok(self, {"plan": {"vote": {"accuracy": 1 / 3, "classes": 3, "n_estimators": [3, 6]}}})
        for row in out["plan"]["vote"]["rows"]:
            self.assertAlmostEqual(row["plurality_accuracy"], 1 / 3, places=10)
            self.assertLess(row["book_snippet_6_1"], row["plurality_accuracy"])
        self.assertAlmostEqual(out["plan"]["vote"]["rows"][0]["book_snippet_6_1"], 7 / 27, places=12)

    def test_book_min_n(self):
        out = run_ok(self, {"plan": {"vote": {"accuracy": 0.6, "classes": 2}}})
        self.assertAlmostEqual(out["plan"]["vote"]["book_min_n"], 0.6 / 0.01, places=9)
        out = run_ok(self, {"plan": {"vote": {"accuracy": 0.5, "classes": 2}}})
        self.assertIsNone(out["plan"]["vote"]["book_min_n"])


class PlanSamples(unittest.TestCase):
    def test_from_labels(self):
        labels = [{"uniqueness": u, "t0": "ignored"} for u in (0.1, 0.2, 0.3)]
        out = run_ok(self, {"plan": {"samples": {"labels": labels}}})
        s = out["plan"]["samples"]
        self.assertAlmostEqual(s["max_samples"], 0.2, places=12)
        self.assertEqual(s["n_observations"], 3)
        self.assertTrue(any("labels overlap" in w for w in out["warnings"]))

    def test_draws(self):
        out = run_ok(self, {"plan": {"samples": {"uniqueness": 0.05, "n_observations": 10000}}})
        self.assertEqual(out["plan"]["samples"]["draws_per_member"], 500)
        self.assertFalse(any("would see only" in w for w in out["warnings"]))


def members_numeric(n_members, n_obs, seed, prob):
    g = Lcg(seed)
    signal = [g.uniform() - 0.5 for _ in range(n_obs)]
    shift = [0.1 * (g.uniform() - 0.5) for _ in range(n_members)]
    m = [[signal[j] + shift[i] + 0.6 * (g.uniform() - 0.5) for j in range(n_obs)] for i in range(n_members)]
    if prob:
        m = [[1 / (1 + math.exp(-3 * v)) for v in row] for row in m]
        y = [1 if g.uniform() < 1 / (1 + math.exp(-3 * s)) else 0 for s in signal]
    else:
        y = [s + 0.5 * (g.uniform() - 0.5) for s in signal]
    return m, y


class DiagnoseNumeric(unittest.TestCase):
    def check(self, kind):
        m, y = members_numeric(9, 150, 5, kind == "probability")
        out = run_ok(self, {"diagnose": {"kind": kind, "members": m, "y": y, "sizes": [1, 3, 9]}})
        d = out["diagnose"]
        N, n = len(m), len(y)
        avg = [sum(r[j] for r in m) / N for j in range(n)]

        def var(xs):
            mu = sum(xs) / len(xs)
            return sum((x - mu) ** 2 for x in xs) / len(xs)

        s2 = sum(var(r) for r in m) / N
        self.assertAlmostEqual(d["cross_obs_var"], s2, places=12)
        pair_cov = (var(avg) * N * N - sum(var(r) for r in m)) / (N * (N - 1))
        self.assertAlmostEqual(d["cross_obs_corr"], pair_cov / s2, places=12)
        spread = sum(sum((r[j] - avg[j]) ** 2 for r in m) / (N - 1) for j in range(n)) / n
        self.assertAlmostEqual(d["within_obs_spread"], spread, places=12)
        sc = d["score"]
        ens = sum((a - t) ** 2 for a, t in zip(avg, y)) / n
        self.assertAlmostEqual(sc["ensemble"], ens, places=12)
        self.assertAlmostEqual(sc["mean_member_minus_ambiguity"], ens, places=12)   # Krogh & Vedelsby
        self.assertAlmostEqual(sc["curve"][-1]["expected"], ens, places=12)
        mse = [sum((r[j] - y[j]) ** 2 for j in range(n)) / n for r in m]
        self.assertAlmostEqual(sc["curve"][0]["expected"], sum(mse) / N, places=12)
        self.assertAlmostEqual(sc["constant_forecast"], var(y), places=12)
        return out

    def test_value(self):
        self.check("value")

    def test_probability(self):
        out = self.check("probability")
        self.assertIn("accuracy_at_0_5", out["diagnose"]["score"])

    def test_identical_members(self):
        row = [0.1 * j for j in range(50)]
        out = run_ok(self, {"diagnose": {"kind": "value", "members": [row, row, row]}})
        self.assertAlmostEqual(out["diagnose"]["cross_obs_corr"], 1.0, places=12)
        self.assertAlmostEqual(out["diagnose"]["within_obs_spread"], 0.0, places=20)
        self.assertTrue(any("nearly the same model" in w for w in out["warnings"]))

    def test_lenient_inputs(self):
        # booleans as outcomes, a member given as whole numbers
        out = run_ok(self, {"diagnose": {"kind": "probability", "members": [[0.2, 0.9, 0.6], [0, 1, 1]],
                                         "y": [False, True, True]}})
        self.assertAlmostEqual(out["diagnose"]["score"]["ensemble"], ((0.1) ** 2 + 0.05 ** 2 + 0.2 ** 2) / 3,
                               places=12)
        refused(self, {"diagnose": {"kind": "probability", "members": [[[0.8, 0.2]], [[0.7, 0.3]]]}},
                "predict_proba(X)[:, 1]")
        refused(self, {"diagnose": {"kind": "value", "members": [[1.0, 2.0], [1.5, 2.5]], "y": [1.0]}},
                "Transposed?")


class DiagnoseClass(unittest.TestCase):
    def test_vote_and_breiman(self):
        y = [0, 1, 2, 0, 1, 2, 0, 0]
        members = [[0, 1, 2, 0, 1, 1, 0, 2],
                   [0, 1, 1, 0, 2, 2, 1, 0],
                   [1, 1, 2, 0, 1, 0, 0, 0]]
        out = run_ok(self, {"diagnose": {"kind": "class", "members": members, "y": y}})
        d = out["diagnose"]
        # observation 6 is a three-way tie that includes the truth: it scores 1/3
        self.assertAlmostEqual(d["score"]["ensemble"], (7 + 1 / 3) / 8, places=12)
        self.assertEqual(d["tied_votes"], 1)
        self.assertAlmostEqual(d["score"]["mean_member"], 17 / 24, places=12)
        # Breiman (2001) by hand: raw margins per member and observation
        rmg = []
        for m in members:
            row = []
            for j, t in enumerate(y):
                wrong = {}
                for mm in members:
                    if mm[j] != t:
                        wrong[mm[j]] = wrong.get(mm[j], 0) + 1
                jh = min(wrong, key=lambda c: (-wrong[c], c)) if wrong else None
                row.append((m[j] == t) - (jh is not None and m[j] == jh))
            rmg.append(row)
        n, N = len(y), len(members)
        mr = [sum(r[j] for r in rmg) / N for j in range(n)]
        s = sum(mr) / n

        def cov(a, b):
            ma, mb = sum(a) / n, sum(b) / n
            return sum((x - ma) * (z - mb) for x, z in zip(a, b)) / n

        pairs = [(i, k) for i in range(N) for k in range(N) if i != k]
        pair = sum(cov(rmg[i], rmg[k]) for i, k in pairs) / len(pairs)
        sdp = sum(math.sqrt(cov(rmg[i], rmg[i]) * cov(rmg[k], rmg[k])) for i, k in pairs) / len(pairs)
        self.assertAlmostEqual(d["breiman"]["strength"], s, places=12)
        self.assertAlmostEqual(d["breiman"]["rho_bar"], pair / sdp, places=12)
        self.assertAlmostEqual(d["breiman"]["bound"], pair / sdp * (1 - s * s) / (s * s), places=12)

    def test_string_labels_and_ties(self):
        out = run_ok(self, {"diagnose": {"kind": "class", "members": [["up", "down"], ["down", "up"]],
                                         "y": ["up", "up"]}})
        self.assertEqual(out["diagnose"]["tied_votes"], 2)
        self.assertAlmostEqual(out["diagnose"]["score"]["ensemble"], 0.5, places=12)

    def test_float_labels_from_trees(self):
        out = run_ok(self, {"diagnose": {"kind": "class", "members": [[1.0, 0.0, 1.0], [1, 0, 0], [1.0, 1.0, 1.0]],
                                         "y": [1, 0, True]}})
        self.assertAlmostEqual(out["diagnose"]["score"]["ensemble"], 1.0, places=12)


class OobVsCv(unittest.TestCase):
    def test_inflated(self):
        out = run_ok(self, {"diagnose": {"kind": "probability", "oob_score": 0.65,
                                         "cv_scores": [0.50, 0.52, 0.49, 0.51, 0.53]}})
        o = out["diagnose"]["oob_vs_cv"]
        self.assertAlmostEqual(o["oob_better_by"], 0.14, places=12)
        self.assertTrue(any("out-of-bag score is inflated" in w for w in out["warnings"]))

    def test_without_members_or_kind(self):
        out = run_ok(self, {"diagnose": {"oob_score": 0.7, "cv_scores": [0.5, 0.52, 0.51]}})
        self.assertIn("gap_in_naive_se", out["diagnose"]["oob_vs_cv"])

    def test_lower_is_better(self):
        out = run_ok(self, {"diagnose": {"kind": "value", "oob_score": 0.20, "cv_scores": [0.21, 0.22],
                                         "higher_is_better": False}})
        self.assertAlmostEqual(out["diagnose"]["oob_vs_cv"]["oob_better_by"], 0.015, places=12)


class Refusals(unittest.TestCase):
    def test_refusals(self):
        refused(self, {}, "provide plan")
        refused(self, {"plan": {}, "extra": 1}, "unknown keys")
        refused(self, {"plan": {"variance": {"sigma": 1}}}, "rho")
        refused(self, {"plan": {"variance": {"sigma": 1, "rho": 1.5}}}, "between 0 and 1")
        refused(self, {"plan": {"vote": {"accuracy": 1.0, "classes": 2}}}, "exclusive")
        refused(self, {"plan": {"samples": {"uniqueness": 0.1, "labels": []}}}, "exactly one")
        refused(self, {"plan": {"samples": {"labels": [{"t0": 1}]}}}, "no uniqueness")
        refused(self, {"diagnose": {"kind": "value", "members": [[1, 2], [1]]}}, "same observations")
        refused(self, {"diagnose": {"kind": "probability", "members": [[0.2], [1.2]]}}, "outside [0, 1]")
        refused(self, {"diagnose": {"kind": "probability", "members": [[0.2], [0.3]], "y": [2]}}, "0 or 1")
        refused(self, {"diagnose": {"kind": "value", "members": [[1.0], [2.0]], "sizes": [3]}}, "cannot exceed")
        refused(self, {"diagnose": {"kind": "value", "oob_score": 0.6}}, "both")
        refused(self, {"plan": {"vote": {"accuracy": 0.6, "classes": 2, "n_estimators": [10 ** 7]}}}, "at most")
        refused(self, {"plan": {"variance": {"sigma": 10 ** 400, "rho": 0.5}}}, "finite")
        refused(self, {"diagnose": {"kind": "tree"}}, "kind")


if __name__ == "__main__":
    unittest.main()
