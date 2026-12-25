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


class MinTRL(unittest.TestCase):
    def test_psr_at_min_trl_equals_confidence(self):
        sr, skew, kurt = 0.1, -0.5, 5.0
        code, out, err = run_script(SKILL, SCRIPT, {"sharpe": {
            "sr": sr, "n_obs": 400, "skew": skew, "kurtosis": kurt}})
        self.assertEqual(code, 0, err)
        need = out["sharpe"]["min_trl"]["n_obs_required"]
        denom = 1 - skew * sr + (kurt - 1) / 4 * sr * sr
        self.assertAlmostEqual(need, 1 + denom * (N.inv_cdf(0.95) / sr) ** 2, places=9)
        # By construction PSR(0) at T = MinTRL is exactly the confidence level.
        self.assertAlmostEqual(N.cdf(sr * math.sqrt(need - 1) / math.sqrt(denom)), 0.95,
                               places=12)
        self.assertTrue(out["sharpe"]["min_trl"]["sufficient"])  # 400 > ~288

    def test_min_trl_null_when_sr_not_above_benchmark(self):
        code, out, err = run_script(SKILL, SCRIPT, {"sharpe": {
            "sr": 0.05, "n_obs": 100, "skew": 0, "kurtosis": 3, "sr_benchmark": 0.05}})
        self.assertEqual(code, 0, err)
        self.assertIsNone(out["sharpe"]["min_trl"])

    def test_min_trl_against_deflated_hurdle_is_longer(self):
        code, out, err = run_script(SKILL, SCRIPT, {"sharpe": {
            "sr": 0.15, "n_obs": 1000, "skew": 0, "kurtosis": 3,
            "n_trials": 100, "sr_variance": 0.0025}})
        self.assertEqual(code, 0, err)
        s = out["sharpe"]
        self.assertGreater(s["min_trl_vs_sr0"]["n_obs_required"], s["min_trl"]["n_obs_required"])


class PBO(unittest.TestCase):
    def test_hand_computed_anti_persistent_case(self):
        # Blocks of 2 rows. a wins block 0 but loses block 1; b the reverse.
        # Split 1 (IS = block 0): a selected, OOS Sharpe a = 1.0607 < b = 3.5355 -> rank 1.
        # Split 2 (IS = block 1): b selected, OOS Sharpe b = 1.4142 < a = 2.1213 -> rank 1.
        code, out, err = run_script(SKILL, SCRIPT, {"pbo": {"n_blocks": 2, "returns": {
            "a": [1, 2, 5, 1], "b": [0.1, 0.3, 2, 3]}}})
        self.assertEqual(code, 0, err)
        p = out["pbo"]
        self.assertEqual(p["n_splits"], 2)
        self.assertEqual(p["pbo"], 1.0)
        self.assertAlmostEqual(p["lambda_median"], math.log(0.5))
        self.assertEqual(p["prob_oos_loss"], 0.0)
        self.assertIn("warning", p)

    def test_persistent_winner_has_zero_pbo(self):
        import random
        rng = random.Random(7)
        cfgs = {f"c{k:02d}": [rng.gauss(0, 0.01) for _ in range(160)] for k in range(12)}
        cfgs["winner"] = [x + 0.05 for x in cfgs["c00"]]
        code, out, err = run_script(SKILL, SCRIPT, {"pbo": {"n_blocks": 8, "returns": cfgs}})
        self.assertEqual(code, 0, err)
        p = out["pbo"]
        self.assertEqual(p["n_splits"], 70)  # C(8, 4)
        self.assertEqual(p["pbo"], 0.0)
        self.assertAlmostEqual(p["lambda_median"], math.log(13))  # rank 13 of 13
        self.assertEqual(p["most_selected"], [{"config": "winner", "splits": 70}])

    def test_pure_noise_is_not_reliably_selected(self):
        import random
        rng = random.Random(11)
        cfgs = {f"c{k:02d}": [rng.gauss(0, 0.01) for _ in range(320)] for k in range(20)}
        code, out, err = run_script(SKILL, SCRIPT, {"pbo": {"n_blocks": 8, "returns": cfgs}})
        self.assertEqual(code, 0, err)
        self.assertGreater(out["pbo"]["pbo"], 0.2)
        self.assertNotIn("warning", out["pbo"])

    def test_rows_must_divide_into_blocks(self):
        code, _, err = run_script(SKILL, SCRIPT, {"pbo": {"n_blocks": 4, "returns": {
            "a": [0.1, 0.2, 0.3, 0.1, 0.2], "b": [0.2, 0.1, 0.0, 0.3, 0.1]}}})
        self.assertEqual(code, 2)
        self.assertIn("divisible", err)


def noise_family(seed, k, t, strong=None):
    import random
    rng = random.Random(seed)
    fam = {}
    for j in range(k):
        xs = [rng.gauss(0, 0.01) for _ in range(t)]
        m = sum(xs) / t
        fam[f"n{j:02d}"] = [x - m for x in xs]          # exactly zero mean
    if strong:
        fam["strong"] = [rng.gauss(strong, 0.01) for _ in range(t)]
    return fam


class RealityCheck(unittest.TestCase):
    def test_strong_strategy_found_and_noise_not(self):
        fam = noise_family(3, 9, 250, strong=0.004)
        code, out, err = run_script(SKILL, SCRIPT, {"reality_check": {
            "strategies": fam, "n_boot": 500, "mean_block": 5, "seed": 42}})
        self.assertEqual(code, 0, err)
        rc = out["reality_check"]
        self.assertEqual(rc["best"], "strong")
        self.assertEqual(rc["reality_check_p"], 0.0)
        rejected = [r["strategy"] for r in rc["romano_wolf"] if r["rejected"]]
        self.assertEqual(rejected, ["strong"])
        p = [r["p_adjusted"] for r in rc["romano_wolf"]]
        self.assertEqual(p, sorted(p))                       # step-down p-values never decrease

    def test_zero_mean_family_is_not_significant(self):
        code, out, err = run_script(SKILL, SCRIPT, {"reality_check": {
            "strategies": noise_family(5, 10, 200), "n_boot": 500, "seed": 7}})
        self.assertEqual(code, 0, err)
        self.assertGreater(out["reality_check"]["reality_check_p"], 0.2)
        self.assertFalse(any(r["rejected"] for r in out["reality_check"]["romano_wolf"]))

    def test_seed_makes_it_reproducible(self):
        payload = {"reality_check": {"strategies": noise_family(9, 4, 120, strong=0.001),
                                     "n_boot": 300, "mean_block": 1, "seed": 11}}
        _, a, _ = run_script(SKILL, SCRIPT, payload)
        _, b, _ = run_script(SKILL, SCRIPT, payload)
        self.assertEqual(a, b)

    def test_benchmark_is_subtracted(self):
        fam = noise_family(2, 3, 100)
        bench = [0.001] * 100
        _, out, err = run_script(SKILL, SCRIPT, {"reality_check": {
            "strategies": fam, "benchmark": bench, "n_boot": 100}})
        for row in out["reality_check"]["romano_wolf"]:
            self.assertAlmostEqual(row["mean_excess_per_period"], -0.001, places=12)

    def test_benchmark_length_checked(self):
        code, _, err = run_script(SKILL, SCRIPT, {"reality_check": {
            "strategies": noise_family(2, 2, 50), "benchmark": [0.0] * 49}})
        self.assertEqual(code, 2)
        self.assertIn("same length", err)


if __name__ == "__main__":
    unittest.main()
