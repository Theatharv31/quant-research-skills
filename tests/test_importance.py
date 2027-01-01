"""Tests for skills/feature-importance/scripts/importance.py.

Expected values are worked out here by hand or recomputed independently
(AFML Snippets 8.2, 8.3, 8.5, 8.6). The helper was also checked against
numpy, scipy (weightedtau, spearmanr, average-linkage clustering), pandas
versions of the book's snippets and scikit-learn forests (see
docs/methodology.md)."""

import math
import unittest

from helpers import run_script


def run(payload):
    return run_script("feature-importance", "importance.py", payload)


def run_ok(test, payload):
    code, out, err = run(payload)
    test.assertEqual(code, 0, err)
    return out


def refused(test, payload, fragment):
    code, out, err = run(payload)
    test.assertEqual(code, 2)
    test.assertIsNone(out)
    test.assertIn(fragment, err)


def by_name(rows):
    return {r["feature"]: r for r in rows}


class Lcg:
    def __init__(self, seed):
        self.s = seed

    def uniform(self):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) % 2 ** 64
        return (self.s >> 11) / 2 ** 53

    def normal(self):
        u1, u2 = max(self.uniform(), 1e-12), self.uniform()
        return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)


class MdiTests(unittest.TestCase):
    def test_zeros_as_missing_by_hand(self):
        # tree 1 never drew b; tree 2 never drew a.
        per_tree = [[0.6, 0.0, 0.4], [0.0, 0.5, 0.5], [0.2, 0.3, 0.5]]
        out = run_ok(self, {"features": ["a", "b", "c"], "mdi": {"per_tree": per_tree}})
        rows = by_name(out["mdi"]["importance"])
        # means over non-zero entries: a 0.4, b 0.4, c 0.46667; total 1.26667
        total = 0.4 + 0.4 + 1.4 / 3
        self.assertAlmostEqual(rows["a"]["mean"], 0.4 / total, places=6)
        self.assertAlmostEqual(rows["c"]["mean"], (1.4 / 3) / total, places=6)
        self.assertEqual(rows["a"]["trees"], 2)
        # se of a: sd(0.6, 0.2) / sqrt(2) = 0.2, scaled by the total
        self.assertAlmostEqual(rows["a"]["se"], 0.2 / total, places=6)
        self.assertEqual(out["mdi"]["zeros_treated_as_missing"], 2)
        self.assertAlmostEqual(out["mdi"]["equal_share"], 1 / 3, places=6)

    def test_zeros_kept(self):
        per_tree = [[0.6, 0.0, 0.4], [0.0, 0.5, 0.5]]
        out = run_ok(self, {"features": ["a", "b", "c"], "mdi": {"per_tree": per_tree, "zeros": "zero"}})
        rows = by_name(out["mdi"]["importance"])
        self.assertAlmostEqual(rows["a"]["mean"], 0.3, places=6)
        self.assertAlmostEqual(rows["c"]["mean"], 0.45, places=6)
        self.assertTrue(rows["c"]["above_equal_share"])
        self.assertFalse(rows["b"]["above_equal_share"])

    def test_in_sample_warning_always(self):
        out = run_ok(self, {"features": ["a", "b"], "mdi": {"per_tree": [[0.5, 0.5], [0.7, 0.3]]}})
        self.assertTrue(any("in-sample" in w for w in out["warnings"]))
        self.assertTrue(any("changed nothing" in w for w in out["warnings"]))


class MdaTests(unittest.TestCase):
    def test_log_loss_and_accuracy_formulas(self):
        # Snippet 8.3: log loss (base - perm) / -perm; accuracy (base - perm) / (1 - perm)
        out = run_ok(self, {"features": ["a", "b"], "mda": {
            "scoring": "neg_log_loss", "base": [-0.60, -0.62], "permuted": [[-0.69, -0.60], [-0.70, -0.61]]}})
        rows = by_name(out["mda"]["importance"])
        fa = [(-0.60 + 0.69) / 0.69, (-0.62 + 0.70) / 0.70]
        self.assertAlmostEqual(rows["a"]["mean"], sum(fa) / 2, places=6)
        sd = abs(fa[0] - fa[1]) / math.sqrt(2)
        self.assertAlmostEqual(rows["a"]["se"], sd / math.sqrt(2), places=6)
        out = run_ok(self, {"features": ["a"], "mda": {
            "scoring": "accuracy", "base": [0.6, 0.6, 0.6], "permuted": [[0.5], [0.5], [0.5]]}})
        self.assertAlmostEqual(out["mda"]["importance"][0]["mean"], 0.2, places=6)
        self.assertAlmostEqual(out["mda"]["importance"][0]["se"], 0.0, places=6)

    def test_verdicts(self):
        base = [0.60, 0.61, 0.59, 0.60, 0.60]
        perm = [[0.50, 0.60, 0.65], [0.52, 0.62, 0.66], [0.49, 0.58, 0.64],
                [0.51, 0.61, 0.65], [0.50, 0.59, 0.66]]
        out = run_ok(self, {"features": ["good", "none", "bad"],
                            "mda": {"scoring": "accuracy", "base": base, "permuted": perm}})
        rows = by_name(out["mda"]["importance"])
        self.assertEqual(rows["good"]["verdict"], "helps out of sample")
        self.assertEqual(rows["none"]["verdict"], "no evidence")
        self.assertEqual(rows["bad"]["verdict"], "hurts out of sample")
        self.assertTrue(any(f["flag"] == "detrimental" and f["feature"] == "bad" for f in out["flags"]))

    def test_groups_and_baseline(self):
        out = run_ok(self, {"mda": {"scoring": "accuracy", "names": ["cluster_1", "cluster_2"],
                                    "base": [0.52, 0.51, 0.53, 0.50, 0.52],
                                    "permuted": [[0.51, 0.52]] * 5, "baseline": 0.51}})
        self.assertEqual({r["feature"] for r in out["mda"]["importance"]}, {"cluster_1", "cluster_2"})
        self.assertAlmostEqual(out["mda"]["base_minus_baseline"], 0.006, places=6)
        self.assertTrue(any("not clearly better than the constant" in w for w in out["warnings"]))

    def test_other_scoring_is_rank_only(self):
        out = run_ok(self, {"features": ["a"], "mda": {"scoring": "other", "base": [0.3, 0.4],
                                                       "permuted": [[0.1], [0.2]]}})
        self.assertAlmostEqual(out["mda"]["importance"][0]["mean"], 0.2, places=6)
        self.assertTrue(any("ranking only" in w for w in out["warnings"]))


class SfiAndFlagsTests(unittest.TestCase):
    def test_substitute_and_joint_flags(self):
        feats = ["x1", "copy", "x2", "noise"]
        mda = {"scoring": "accuracy", "base": [0.70] * 5,
               "permuted": [[0.70, 0.70, 0.62, 0.70], [0.69, 0.70, 0.61, 0.71], [0.71, 0.70, 0.62, 0.70],
                            [0.70, 0.69, 0.63, 0.69], [0.70, 0.71, 0.62, 0.70]]}
        sfi = {"scoring": "accuracy", "baseline": 0.5,
               "scores": [[0.66, 0.66, 0.50, 0.50], [0.65, 0.66, 0.51, 0.49], [0.67, 0.65, 0.49, 0.50],
                          [0.66, 0.66, 0.50, 0.51], [0.66, 0.67, 0.50, 0.50]]}
        out = run_ok(self, {"features": feats, "mda": mda, "sfi": sfi})
        flags = {(f["feature"], f["flag"]) for f in out["flags"]}
        self.assertIn(("x1", "possible substitute"), flags)
        self.assertIn(("copy", "possible substitute"), flags)
        self.assertIn(("x2", "joint effect"), flags)
        self.assertNotIn(("noise", "possible substitute"), flags)
        rows = by_name(out["sfi"]["importance"])
        self.assertEqual(rows["x1"]["verdict"], "beats the baseline alone")
        self.assertAlmostEqual(rows["x1"]["minus_baseline"], 0.16, places=6)
        self.assertIn("mda_vs_sfi", out["rank_agreement_spearman"])

    def test_in_sample_only_flag(self):
        out = run_ok(self, {"features": ["a", "b"],
                            "mdi": {"per_tree": [[0.8, 0.2], [0.7, 0.3]]},
                            "mda": {"scoring": "accuracy", "base": [0.5, 0.5, 0.5],
                                    "permuted": [[0.5, 0.5], [0.51, 0.5], [0.49, 0.5]]}})
        self.assertIn(("a", "in-sample only"), {(f["feature"], f["flag"]) for f in out["flags"]})


class PcaTests(unittest.TestCase):
    def test_two_features_by_hand(self):
        # corr(a, b) = r: eigenvalues 1 + r and 1 - r, loadings (1, 1)/sqrt(2), (1, -1)/sqrt(2)
        a = [1.0, 2.0, 3.0, 4.0, 5.0]
        b = [2.0, 1.0, 4.0, 3.0, 5.0]
        r = 0.8
        out = run_ok(self, {"features": ["a", "b"], "pca": {"X": [[x, y] for x, y in zip(a, b)],
                                                            "variance_threshold": 0.95,
                                                            "return_features": True}})
        p = out["pca"]
        self.assertAlmostEqual(p["eigenvalues_all"][0], 1 + r, places=6)
        self.assertAlmostEqual(p["eigenvalues_all"][1], 1 - r, places=6)
        self.assertEqual(p["n_kept"], 2)
        s = 1 / math.sqrt(2)
        self.assertAlmostEqual(p["loadings"]["PC_1"][0], s, places=6)
        self.assertAlmostEqual(abs(p["loadings"]["PC_2"][0]), s, places=6)
        feats = p["orthogonal_features"]
        mean = [sum(row[i] for row in feats) / 5 for i in range(2)]
        cov = sum((row[0] - mean[0]) * (row[1] - mean[1]) for row in feats)
        self.assertAlmostEqual(cov, 0.0, places=6)
        out = run_ok(self, {"pca": {"X": [[x, y] for x, y in zip(a, b)], "variance_threshold": 0.9}})
        self.assertEqual(out["pca"]["n_kept"], 1)       # 1.8 / 2 = 0.9

    def test_redundant_feature_warning(self):
        rng = Lcg(7)
        X = []
        for _ in range(50):
            u, v = rng.normal(), rng.normal()
            X.append([u, v, u + 2 * v])
        out = run_ok(self, {"pca": {"X": X}})
        self.assertLess(out["pca"]["eigenvalues_all"][2], 1e-8)
        self.assertTrue(any("linear combinations" in w for w in out["warnings"]))
        self.assertEqual(out["pca"]["n_kept"], 2)


class RankCheckAndClusterTests(unittest.TestCase):
    def test_book_snippet_8_6(self):
        out = run_ok(self, {"rank_check": {"importance": [0.55, 0.33, 0.07, 0.05],
                                           "eigenvalues": [4.0, 3.0, 1.0, 2.0]}})
        self.assertAlmostEqual(out["rank_check"]["weighted_kendall_tau"], 0.8133, places=4)

    def test_perfect_and_reversed(self):
        ev = [5.0, 4.0, 3.0, 2.0, 1.0]
        same = run_ok(self, {"rank_check": {"importance": [9, 7, 5, 3, 1], "eigenvalues": ev}})
        rev = run_ok(self, {"rank_check": {"importance": [1, 3, 5, 7, 9], "eigenvalues": ev}})
        self.assertAlmostEqual(same["rank_check"]["weighted_kendall_tau"], 1.0, places=6)
        self.assertAlmostEqual(rev["rank_check"]["weighted_kendall_tau"], -1.0, places=6)

    def test_clusters_group_near_copies(self):
        rng = Lcg(3)
        X = []
        for _ in range(300):
            u, v, w = rng.normal(), rng.normal(), rng.normal()
            X.append([u, u + 0.1 * rng.normal(), v, v + 0.2 * rng.normal(), w])
        names = ["a", "a_copy", "b", "b_copy", "c"]
        per_tree = [[0.15, 0.15, 0.2, 0.2, 0.3]] * 3
        out = run_ok(self, {"features": names, "clusters": {"X": X, "min_abs_corr": 0.7},
                            "mdi": {"per_tree": per_tree}})
        groups = sorted(g["features"] for g in out["clusters"]["groups"])
        self.assertEqual(groups, [["a", "a_copy"], ["b", "b_copy"], ["c"]])
        sums = {tuple(g["features"]): g["mdi_sum"] for g in out["clusters"]["mdi_by_group"]}
        self.assertAlmostEqual(sums[("a", "a_copy")], 0.3, places=6)
        self.assertTrue(any("clustered MDA" in w for w in out["warnings"]))


class ProbeTests(unittest.TestCase):
    def test_probe_bar_and_flags(self):
        feats = ["a", "b", "probe"]
        mda = {"scoring": "accuracy", "base": [0.60] * 5,
               "permuted": [[0.50, 0.585, 0.585], [0.51, 0.59, 0.58], [0.50, 0.58, 0.59],
                            [0.49, 0.585, 0.585], [0.50, 0.59, 0.58]]}
        sfi = {"scoring": "accuracy", "baseline": 0.48,
               "scores": [[0.60, 0.51, 0.52], [0.61, 0.50, 0.51], [0.59, 0.52, 0.52],
                          [0.60, 0.51, 0.51], [0.60, 0.50, 0.52]]}
        out = run_ok(self, {"features": feats, "probes": ["probe"], "mda": mda, "sfi": sfi})
        mda_rows, sfi_rows = by_name(out["mda"]["importance"]), by_name(out["sfi"]["importance"])
        # b and the probe both pass 2 s.e. in MDA; only a is above the probe
        self.assertEqual(mda_rows["probe"]["verdict"], "helps out of sample")
        self.assertTrue(mda_rows["a"]["above_probes"])
        self.assertAlmostEqual(out["sfi"]["best_probe"], 0.516, places=6)
        self.assertFalse(sfi_rows["b"]["above_probes"])
        self.assertNotIn("above_probes", sfi_rows["probe"])
        text = " ".join(out["warnings"])
        self.assertIn("a random probe passes", text)
        self.assertIn("baseline is too easy", text)
        self.assertFalse(any(f["feature"] == "probe" for f in out["flags"]))

    def test_probe_refusals(self):
        refused(self, {"probes": ["x"], "pca": {"X": [[1, 2], [2, 1], [3, 5]]}}, "give 'features' too")
        refused(self, {"features": ["a"], "probes": ["z"], "mdi": {"per_tree": [[1.0]]}}, "names from")
        refused(self, {"features": ["a"], "probes": ["a"], "mdi": {"per_tree": [[1.0]]}}, "must not be a probe")


class InputTests(unittest.TestCase):
    def test_refusals(self):
        refused(self, {}, "at least one of")
        refused(self, {"features": ["a"], "mdi": {"per_tree": [[1.0]]}, "x": 1}, "unknown key")
        refused(self, {"mdi": {"per_tree": [[1.0]]}}, "give 'features'")
        refused(self, {"features": ["a", "a"], "mdi": {"per_tree": [[0.5, 0.5]]}}, "unique")
        refused(self, {"features": ["a", "b"], "mdi": {"per_tree": [[0.5]]}}, "expected 2")
        refused(self, {"features": ["a"], "mdi": {"per_tree": [[-0.1]]}}, "negative")
        refused(self, {"features": ["a"], "mda": {"scoring": "neg_log_loss", "base": [0.5],
                                                  "permuted": [[0.4]]}}, "<= 0")
        refused(self, {"features": ["a"], "mda": {"scoring": "accuracy", "base": [0.5, 0.6],
                                                  "permuted": [[0.4]]}}, "2 base scores")
        refused(self, {"features": ["a"], "mda": {"scoring": "f1x", "base": [0.5], "permuted": [[0.4]]}},
                "mda.scoring")
        refused(self, {"pca": {"X": [[1.0, 2.0], [1.0, 3.0], [1.0, 4.0]]}}, "constant")
        refused(self, {"rank_check": {"importance": "mdi"}}, "needs that section")
        refused(self, {"rank_check": {"importance": [1, 2], "eigenvalues": [1, 2, 3]}}, "2 importances")


if __name__ == "__main__":
    unittest.main()
