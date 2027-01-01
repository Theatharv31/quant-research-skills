"""Tests for skills/hyperparameter-tuning/scripts/tuning.py.

Expected values are worked out here by hand from the definitions (AFML 9.4
log loss; accuracy; Brier, 1950; F1). The helper was also checked against
scikit-learn's log_loss, accuracy_score, brier_score_loss and f1_score with
sample weights, and its sampler against scipy.stats.loguniform (see
docs/methodology.md)."""

import math
import unittest

from helpers import run_script


def run(payload):
    return run_script("hyperparameter-tuning", "tuning.py", payload)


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
    return {r["name"]: r for r in rows}


BASIC = {"labels": [1, 0, 1, 0], "folds": [0, 0, 1, 1],
         "configs": [{"name": "A", "p": [0.8, 0.3, 0.6, 0.4]},
                     {"name": "B", "p": [0.99, 0.6, 0.9, 0.2]}]}


class ScoreTests(unittest.TestCase):
    def test_hand_worked_binary(self):
        out = run_ok(self, {"scores": BASIC})["scores"]
        c = by_name(out["configs"])
        a, b = c["A"], c["B"]
        # A: fold 0 (-ln .8 - ln .7)/2, fold 1 -ln .6
        self.assertAlmostEqual(a["log_loss"]["per_fold"][0], (-math.log(0.8) - math.log(0.7)) / 2, places=6)
        self.assertAlmostEqual(a["log_loss"]["per_fold"][1], -math.log(0.6), places=6)
        self.assertAlmostEqual(a["log_loss"]["mean"], 0.400367, places=6)
        self.assertAlmostEqual(a["log_loss"]["se"], 0.110458, places=6)
        self.assertEqual(a["accuracy"]["mean"], 1.0)
        self.assertAlmostEqual(a["brier"]["per_fold"][0], 0.065, places=6)
        self.assertAlmostEqual(a["brier"]["per_fold"][1], 0.16, places=6)
        # B: one miss at p = 0.6 in fold 0
        self.assertAlmostEqual(b["log_loss"]["mean"], 0.313711, places=6)
        self.assertEqual(b["accuracy"]["per_fold"], [0.5, 1.0])
        self.assertAlmostEqual(b["brier"]["per_fold"][0], 0.18005, places=6)
        self.assertAlmostEqual(b["f1"]["per_fold"][0], 2 / 3, places=6)
        # winners disagree: accuracy A, log loss B
        self.assertEqual(out["winner_by_score"]["accuracy"], "A")
        self.assertEqual(out["winner_by_score"]["log_loss"], "B")
        self.assertEqual(out["primary_score"], "log_loss")
        self.assertEqual(out["best"], "B")
        self.assertEqual(out["within_one_se_of_best"], ["A", "B"])
        # baseline: the other fold's shares are 50/50
        self.assertAlmostEqual(out["baseline"]["log_loss"], math.log(2), places=6)
        self.assertEqual(out["baseline"]["accuracy"], 0.5)
        self.assertAlmostEqual(out["baseline"]["brier"], 0.25, places=6)
        self.assertAlmostEqual(out["baseline"]["f1"], 2 / 3, places=6)
        g = out["best_minus_baseline"]
        self.assertAlmostEqual(g["gain"], 0.379436, places=6)
        self.assertAlmostEqual(g["se"], 0.149459, places=6)
        self.assertAlmostEqual(g["in_se"], 2.54, places=2)
        text = " ".join(run_ok(self, {"scores": BASIC})["warnings"])
        self.assertIn("Accuracy picks 'A', log loss picks 'B'", text)
        self.assertIn("No sample weights", text)
        self.assertIn("maximum of 2 trials", text)

    def test_weights(self):
        sec = dict(BASIC, weights=[1, 3, 1, 1])
        a = by_name(run_ok(self, {"scores": sec})["scores"]["configs"])["A"]
        self.assertAlmostEqual(a["log_loss"]["per_fold"][0], (-math.log(0.8) - 3 * math.log(0.7)) / 4, places=6)
        self.assertAlmostEqual(a["brier"]["per_fold"][0], (0.04 + 3 * 0.09) / 4, places=6)

    def test_confident_misses(self):
        sec = dict(BASIC, confident=0.55)
        b = by_name(run_ok(self, {"scores": sec})["scores"]["configs"])["B"]
        total = -math.log(0.99) - math.log(0.4) - math.log(0.9) - math.log(0.8)
        self.assertAlmostEqual(b["confident_misses"]["weight_share"], 0.25, places=6)
        self.assertAlmostEqual(b["confident_misses"]["log_loss_share"], -math.log(0.4) / total, places=6)

    def test_bets_equal_and_meta(self):
        out = run_ok(self, {"scores": dict(BASIC, bets="equal")})["scores"]
        self.assertEqual(out["primary_score"], "accuracy")
        self.assertEqual(out["best"], "A")
        out = run_ok(self, {"scores": dict(BASIC, bets="meta_labeling")})
        self.assertEqual(out["scores"]["primary_score"], "f1")
        self.assertIn("F1 scores the 0.5 threshold only", " ".join(out["warnings"]))

    def test_no_positive_predictions_f1_zero(self):
        sec = {"labels": [1, 0, 1, 0], "folds": [0, 0, 1, 1], "configs": [{"name": "neg", "p": [0.4, 0.1, 0.3, 0.2]}]}
        c = run_ok(self, {"scores": sec})["scores"]["configs"][0]
        self.assertEqual(c["f1"]["per_fold"], [0.0, 0.0])

    def test_multiclass_brier_and_clipping(self):
        sec = {"labels": [0, 1, 2, 0], "folds": [0, 0, 1, 1],
               "configs": [{"name": "m", "proba": [[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.1, 0.1, 0.8],
                                                    [0.3, 0.4, 0.3]]},
                           {"name": "sure", "proba": [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0]]}]}
        out = run_ok(self, {"scores": sec})["scores"]
        c = by_name(out["configs"])
        self.assertEqual(c["m"]["brier"]["per_fold"], [0.38, 0.4])
        self.assertEqual(c["m"]["accuracy"]["per_fold"], [1.0, 0.5])
        self.assertNotIn("f1", c["m"])
        # a certain miss costs -ln(eps)
        self.assertAlmostEqual(c["sure"]["log_loss"]["per_fold"][1], -math.log(2.220446049250313e-16) / 2, places=4)
        self.assertEqual(c["sure"]["confident_misses"]["log_loss_share"], 1.0)

    def test_positive_class_and_string_labels(self):
        sec = {"labels": ["up", "down", "up", "down"], "folds": [0, 0, 1, 1], "positive": "down",
               "configs": [{"name": "A", "p": [0.8, 0.3, 0.6, 0.4]}]}
        out = run_ok(self, {"scores": sec})["scores"]
        self.assertEqual(out["classes"], ["down", "up"])
        c = out["configs"][0]
        # p is the probability of the last class ("up"); positive is "down": P(down) = 0.2, 0.7, 0.4, 0.6
        self.assertAlmostEqual(c["brier"]["per_fold"][0], (0.2 ** 2 + 0.3 ** 2) / 2, places=6)
        self.assertEqual(c["f1"]["per_fold"], [1.0, 1.0])

    def test_calibration_bins(self):
        sec = {"labels": [1, 0, 1, 1], "folds": [0, 0, 1, 1], "configs": [{"name": "c", "p": [0.9, 0.9, 0.1, 0.5]}]}
        cal = run_ok(self, {"scores": sec})["scores"]["configs"][0]["calibration"]
        bins = {tuple(b["bin"]): b for b in cal["bins"]}
        self.assertEqual(bins[(0.8, 1.0)]["observed"], 0.5)
        self.assertEqual(bins[(0.0, 0.2)]["observed"], 1.0)
        self.assertAlmostEqual(cal["mean_abs_gap"], 0.5 * 0.4 + 0.25 * 0.9 + 0.25 * 0.5, places=6)

    def test_nothing_to_tune_warning(self):
        sec = {"labels": [1, 0] * 10, "folds": [i // 4 for i in range(20)],
               "configs": [{"name": "flat", "p": [0.5] * 20}]}
        text = " ".join(run_ok(self, {"scores": sec})["warnings"])
        self.assertIn("not better than the constant baseline", text)


class SampleTests(unittest.TestCase):
    def test_grid(self):
        out = run_ok(self, {"sample": {"grid": {"C": [0.01, 0.1, 1, 10, 100], "gamma": [0.01, 0.1, 1, 10, 100]},
                                       "folds": 10}})
        s = out["sample"]
        self.assertEqual(s["nodes"], 25)
        self.assertEqual(s["fits"], {"search": 250, "with_refit": 251})
        self.assertEqual(s["candidates"][0], {"C": 0.01, "gamma": 0.01})
        self.assertEqual(s["candidates"][-1], {"C": 100, "gamma": 100})

    def test_random_reproducible_and_bounded(self):
        space = {"C": {"log_uniform": [0.01, 100]}, "leaf": {"int_log_uniform": [1, 200]},
                 "depth": {"int_uniform": [2, 8]}, "lr": {"uniform": [0.01, 0.3]}, "crit": {"choice": ["gini", "entropy"]}}
        a = run_ok(self, {"sample": {"space": space, "n": 2000, "seed": 7}})["sample"]["candidates"]
        b = run_ok(self, {"sample": {"space": space, "n": 2000, "seed": 7}})["sample"]["candidates"]
        self.assertEqual(a, b)
        self.assertTrue(all(0.01 <= c["C"] <= 100 for c in a))
        self.assertTrue(all(1 <= c["leaf"] <= 200 and isinstance(c["leaf"], int) for c in a))
        self.assertEqual({c["depth"] for c in a}, set(range(2, 9)))
        self.assertEqual({c["crit"] for c in a}, {"gini", "entropy"})
        # log-uniform: about half the draws below the geometric middle, 1
        below = sum(c["C"] < 1 for c in a) / len(a)
        self.assertLess(abs(below - 0.5), 0.05)
        # int_log_uniform: P(leaf = 1) = ln 2 / ln 201
        ones = sum(c["leaf"] == 1 for c in a) / len(a)
        self.assertLess(abs(ones - math.log(2) / math.log(201)), 0.03)

    def test_uniform_scale_warning(self):
        out = run_ok(self, {"sample": {"space": {"C": {"uniform": [0.01, 100]}}, "n": 3}})
        self.assertIn("99.0% of draws above 1.0", " ".join(out["warnings"]))


class NestedTests(unittest.TestCase):
    def test_optimism(self):
        out = run_ok(self, {"nested": {"inner_best": [0.60, 0.62, 0.61], "outer": [0.70, 0.69, 0.71]}})
        n = out["nested"]
        self.assertAlmostEqual(n["optimism"]["mean"], 0.09, places=6)
        self.assertAlmostEqual(n["optimism"]["se"], 0.01, places=6)
        self.assertIn("optimistic by more than 2 standard errors", " ".join(out["warnings"]))
        out = run_ok(self, {"nested": {"inner_best": [0.70, 0.66], "outer": [0.60, 0.62], "lower_is_better": False}})
        self.assertAlmostEqual(out["nested"]["optimism"]["mean"], 0.07, places=6)


class InputTests(unittest.TestCase):
    def test_refusals(self):
        refused(self, {}, "at least one of")
        refused(self, {"scores": dict(BASIC, extra=1)}, "unknown key")
        refused(self, {"scores": dict(BASIC, folds=[0, 0, 0, 0])}, "at least two folds")
        refused(self, {"scores": dict(BASIC, configs=[{"name": "A", "p": [0.5] * 4}, {"name": "A", "p": [0.5] * 4}])},
                "duplicate name")
        refused(self, {"scores": dict(BASIC, configs=[{"proba": [[0.5, 0.6]] * 4}])}, "sum to 1")
        refused(self, {"scores": dict(BASIC, configs=[{"p": [1.2, 0, 0, 0]}])}, "in [0, 1]")
        refused(self, {"scores": dict(BASIC, configs=[{"p": [0.5] * 4, "proba": [[0.5, 0.5]] * 4}])}, "exactly one")
        refused(self, {"scores": dict(BASIC, trials=1)}, "trials")
        refused(self, {"scores": dict(BASIC, positive=2)}, "one of the classes")
        refused(self, {"scores": {"labels": [0, 1, 2, 0], "folds": [0, 0, 1, 1], "bets": "meta_labeling",
                                  "configs": [{"proba": [[1, 0, 0]] * 4}]}}, "two classes")
        refused(self, {"scores": {"labels": [0, 1, 2, 0], "folds": [0, 0, 1, 1], "configs": [{"p": [0.5] * 4}]}},
                "only for two classes")
        refused(self, {"scores": dict(BASIC, labels=[1, 0, 1, 5], classes=[0, 1])}, "not in classes")
        refused(self, {"sample": {"space": {"C": {"log_uniform": [0, 1]}}, "n": 3}}, "must be > 0")
        refused(self, {"sample": {"space": {"C": {"normal": [0, 1]}}, "n": 3}}, "unknown distribution")
        refused(self, {"sample": {"space": {"C": {"uniform": [0, 1]}}, "grid": {"C": [1]}}}, "exactly one")
        refused(self, {"nested": {"inner_best": [1, 2], "outer": [1]}}, "same length")


if __name__ == "__main__":
    unittest.main()
