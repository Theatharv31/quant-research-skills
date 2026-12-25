import math
import unittest

from helpers import run_script

SKILL, SCRIPT = "return-robustness", "robustness.py"


def daily(values, start_day=1, year=2024, month=1):
    return [{"time": f"{year}-{month:02d}-{start_day + i:02d}T00:00:00Z", "r": v}
            for i, v in enumerate(values)]


def acf1(xs):
    m = sum(xs) / len(xs)
    g0 = sum((x - m) ** 2 for x in xs)
    return sum((xs[t] - m) * (xs[t - 1] - m) for t in range(1, len(xs))) / g0


XS = [0.010, 0.012, 0.008, -0.004, -0.006, 0.002, 0.009, 0.011, -0.003, 0.004,
      0.006, -0.002, 0.007, 0.010, 0.001, -0.005, 0.003, 0.008, 0.005, -0.001]


class Serial(unittest.TestCase):
    def test_acf_nw_and_lo_by_formula(self):
        code, out, err = run_script(SKILL, SCRIPT, {
            "periods_per_year": 4, "max_lag": 1, "returns": daily(XS)})
        self.assertEqual(code, 0, err)
        s = out["serial_correlation"]
        n, m = len(XS), sum(XS) / len(XS)
        rho = acf1(XS)
        self.assertAlmostEqual(s["acf"][0]["rho"], rho, places=12)
        g0 = sum((x - m) ** 2 for x in XS) / n
        g1 = sum((XS[t] - m) * (XS[t - 1] - m) for t in range(1, n)) / n
        self.assertAlmostEqual(s["t_newey_west"], m / math.sqrt((g0 + 2 * 0.5 * g1) / n),
                               places=10)
        sd = math.sqrt(sum((x - m) ** 2 for x in XS) / (n - 1))
        eta = 4 / math.sqrt(4 + 2 * 3 * rho)
        self.assertAlmostEqual(s["lo_eta"], eta, places=12)
        self.assertAlmostEqual(s["sharpe_annual_lo"], m / sd * eta, places=10)
        self.assertAlmostEqual(s["sharpe_annual_naive"], m / sd * 2, places=10)

    def test_positive_autocorrelation_lowers_lo_sharpe(self):
        trend = [0.01 * math.sin(i / 6) + 0.002 for i in range(60)]
        code, out, err = run_script(SKILL, SCRIPT, {
            "periods_per_year": 365, "max_lag": 5,
            "returns": daily(trend[:28]) + daily(trend[28:56], month=2) + daily(trend[56:], month=3)})
        self.assertEqual(code, 0, err)
        s = out["serial_correlation"]
        self.assertGreater(s["acf"][0]["rho"], 0.5)
        self.assertLess(s["sharpe_annual_lo"], s["sharpe_annual_naive"])
        self.assertLess(abs(s["t_newey_west"]), abs(out["overall"]["t_iid"]))


class Buckets(unittest.TestCase):
    def test_years_and_best_bucket(self):
        rows = daily([0.01] * 3 + [-0.002] * 2, start_day=27, year=2023, month=12) \
            + daily([0.001, -0.001, 0.002, 0.0, 0.001], start_day=1, year=2024)
        code, out, err = run_script(SKILL, SCRIPT, {"periods_per_year": 365, "returns": rows})
        self.assertEqual(code, 0, err)
        by = out["by_year"]
        self.assertEqual(by["buckets"]["2023"]["n"], 5)
        self.assertEqual(by["buckets"]["2024"]["n"], 5)
        self.assertEqual(by["summary"]["best_bucket"], "2023")
        self.assertAlmostEqual(by["summary"]["best_bucket_share_of_sum"], 0.026 / 0.029)
        self.assertEqual(by["summary"]["without_best_bucket"]["n"], 5)

    def test_regimes_must_be_complete(self):
        rows = daily(XS)
        rows[0]["regime"] = "up"
        code, _, err = run_script(SKILL, SCRIPT, {"periods_per_year": 365, "returns": rows})
        self.assertEqual(code, 2)
        self.assertIn("regime", err)

    def test_times_must_increase(self):
        rows = daily(XS)
        rows[5]["time"] = rows[4]["time"]
        code, _, err = run_script(SKILL, SCRIPT, {"periods_per_year": 365, "returns": rows})
        self.assertEqual(code, 2)
        self.assertIn("later than the previous", err)


class Offsets(unittest.TestCase):
    def test_rank_spread_and_tranche(self):
        a = [0.01, -0.005, 0.008, 0.002]
        b = [0.002, 0.001, -0.004, 0.003]
        c = [0.006, -0.002, 0.001, 0.0]
        code, out, err = run_script(SKILL, SCRIPT, {
            "periods_per_year": 365, "offsets": {"00h": a, "08h": b, "16h": c},
            "reported_offset": "00h"})
        self.assertEqual(code, 0, err)
        o = out["offsets"]
        srs = {k: v["sharpe_annual"] for k, v in o["by_offset"].items()}
        self.assertAlmostEqual(o["sharpe_spread"], max(srs.values()) - min(srs.values()))
        self.assertEqual(o["reported"]["rank_from_best"],
                         1 + sum(1 for v in srs.values() if v > srs["00h"]))
        tranche = [(x + y + z) / 3 for x, y, z in zip(a, b, c)]
        self.assertAlmostEqual(o["tranched"]["mean_annual"], sum(tranche) / 4 * 365)

    def test_offsets_must_align(self):
        code, _, err = run_script(SKILL, SCRIPT, {
            "periods_per_year": 365, "offsets": {"a": [0.1, 0.2, 0.0], "b": [0.1, 0.2]}})
        self.assertEqual(code, 2)
        self.assertIn("same length", err)


if __name__ == "__main__":
    unittest.main()
