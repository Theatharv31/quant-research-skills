import math
import unittest
from statistics import NormalDist

from helpers import run_script

SKILL, SCRIPT = "selection-bias-check", "selection.py"
N = NormalDist()
GAMMA = 0.5772156649015329


class PValues(unittest.TestCase):
    def test_holm_bh_bonferroni_by_hand(self):
        code, out, err = run_script(SKILL, SCRIPT, {"pvalues": {
            "alpha": 0.05, "values": {"a": 0.01, "b": 0.04, "c": 0.03}}})
        self.assertEqual(code, 0, err)
        adj = out["pvalues"]["adjusted"]
        # sorted: a=.01, c=.03, b=.04 ; m = 3
        self.assertAlmostEqual(adj["holm"]["a"], 0.03)
        self.assertAlmostEqual(adj["holm"]["c"], 0.06)
        self.assertAlmostEqual(adj["holm"]["b"], 0.06)
        self.assertAlmostEqual(adj["bh"]["b"], 0.04)
        self.assertAlmostEqual(adj["bh"]["c"], 0.04)
        self.assertAlmostEqual(adj["bh"]["a"], 0.03)
        self.assertAlmostEqual(adj["bonferroni"]["b"], 0.12)
        rej = out["pvalues"]["rejected"]
        self.assertEqual(rej["holm"], ["a"])
        self.assertEqual(sorted(rej["bh"]), ["a", "b", "c"])
        self.assertEqual(rej["bonferroni"], ["a"])

    def test_invalid_p_is_rejected(self):
        code, _, err = run_script(SKILL, SCRIPT, {"pvalues": {"values": {"a": 1.5}}})
        self.assertEqual(code, 2)
        self.assertIn("[0, 1]", err)


class Sharpe(unittest.TestCase):
    def test_psr_normal_returns(self):
        code, out, err = run_script(SKILL, SCRIPT, {"sharpe": {
            "sr": 0.1, "n_obs": 101, "skew": 0.0, "kurtosis": 3.0}})
        self.assertEqual(code, 0, err)
        expected = N.cdf(0.1 * 10 / math.sqrt(1 + 0.5 * 0.01))
        self.assertAlmostEqual(out["sharpe"]["psr"], expected, places=12)
        self.assertAlmostEqual(out["sharpe"]["psr"], 0.8407, places=3)

    def test_negative_skew_and_fat_tails_lower_psr(self):
        base = {"sr": 0.1, "n_obs": 101, "skew": 0.0, "kurtosis": 3.0}
        _, a, _ = run_script(SKILL, SCRIPT, {"sharpe": base})
        _, b, _ = run_script(SKILL, SCRIPT, {"sharpe": {**base, "skew": -1.0, "kurtosis": 8.0}})
        self.assertLess(b["sharpe"]["psr"], a["sharpe"]["psr"])

    def test_deflated_sharpe_by_formula(self):
        n, var = 100, 0.0025
        code, out, err = run_script(SKILL, SCRIPT, {"sharpe": {
            "sr": 0.15, "n_obs": 1000, "skew": -0.3, "kurtosis": 4.0,
            "n_trials": n, "sr_variance": var}})
        self.assertEqual(code, 0, err)
        sr0 = math.sqrt(var) * ((1 - GAMMA) * N.inv_cdf(1 - 1 / n)
                                + GAMMA * N.inv_cdf(1 - 1 / (n * math.e)))
        s = out["sharpe"]
        self.assertAlmostEqual(s["sr0_expected_max"], sr0, places=12)
        self.assertAlmostEqual(s["sr0_expected_max"], 0.1265, places=3)
        denom = 1 + 0.3 * 0.15 + (4.0 - 1) / 4 * 0.15 ** 2
        self.assertAlmostEqual(s["dsr"], N.cdf((0.15 - sr0) * math.sqrt(999) / math.sqrt(denom)),
                               places=12)
        self.assertLess(s["dsr"], s["psr"])

    def test_moments_from_returns(self):
        xs = [0.01, -0.02, 0.03, 0.0, 0.01]
        code, out, err = run_script(SKILL, SCRIPT, {"sharpe": {"returns": xs}})
        self.assertEqual(code, 0, err)
        mean = sum(xs) / 5
        sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / 4)
        self.assertAlmostEqual(out["sharpe"]["sr"], mean / sd, places=12)
        self.assertEqual(out["sharpe"]["n_obs"], 5)

    def test_single_trial_cannot_be_deflated(self):
        code, _, err = run_script(SKILL, SCRIPT, {"sharpe": {
            "sr": 0.1, "n_obs": 100, "skew": 0, "kurtosis": 3, "n_trials": 1, "sr_variance": 0.01}})
        self.assertEqual(code, 2)
        self.assertIn("n_trials", err)


if __name__ == "__main__":
    unittest.main()
