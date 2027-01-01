"""Tests for skills/bet-sizing/scripts/bet_size.py.

Expected values come from AFML ch. 10 (the Snippet 10.4 example: w = 10.8033,
target 97, limit price 112.3657, and 95 for a forecast of 110), from
scipy.stats.norm for the 10.3 sizes, or are worked out here by hand. The
mixture fit was also checked against scikit-learn's GaussianMixture (see
docs/methodology.md)."""

import math
import unittest

from helpers import run_script


def run(payload):
    return run_script("bet-sizing", "bet_size.py", payload)


def run_ok(test, payload):
    code, out, err = run(payload)
    test.assertEqual(code, 0, err)
    return out


def refused(test, payload, fragment):
    code, out, err = run(payload)
    test.assertEqual(code, 2)
    test.assertIsNone(out)
    test.assertIn(fragment, err)


class ProbabilityTests(unittest.TestCase):
    def test_binary_sizes_match_scipy(self):
        p = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
        want = [0.0, 0.1617, 0.3375, 0.5467, 0.8176, 0.9611]   # 2 * norm.cdf(z) - 1
        got = run_ok(self, {"probability": {"p": p}})["probability"]["size"]
        for g, w in zip(got, want):
            self.assertAlmostEqual(g, w, places=4)

    def test_more_classes(self):
        out = run_ok(self, {"probability": {"p": [0.5, 0.9], "classes": 3}})["probability"]["size"]
        self.assertAlmostEqual(out[0], 0.2611, places=4)
        self.assertAlmostEqual(out[1], 0.9411, places=4)
        out = run_ok(self, {"probability": {"p": [0.1, 0.9], "classes": 10, "pred": [-1, 0.5]}})["probability"]["size"]
        self.assertEqual(out[0], 0.0)                            # p = 1/K: no information
        self.assertAlmostEqual(out[1], 0.5 * 0.9923, places=4)

    def test_meta_labelling_side(self):
        out = run_ok(self, {"probability": {"p": [0.7, 0.6], "pred": [1, 0], "side": [-1, 1]}})["probability"]
        self.assertAlmostEqual(out["size"][0], -0.3375, places=4)
        self.assertEqual(out["size"][1], 0.0)

    def test_step_and_kelly(self):
        out = run_ok(self, {"probability": {"p": [0.6, 0.8], "step": 0.1,
                                            "kelly": {"payoff_ratio": 2, "fraction": 0.5}}})["probability"]
        self.assertEqual(out["size"], [0.2, 0.5])                # 0.1617 -> 0.2, 0.5467 -> 0.5
        self.assertAlmostEqual(out["kelly_size"][0], 0.5 * (0.6 - 0.4 / 2), places=6)
        self.assertAlmostEqual(out["kelly_size"][1], 0.5 * (0.8 - 0.2 / 2), places=6)
        even = run_ok(self, {"probability": {"p": [0.6], "kelly": {}}})["probability"]["kelly_size"]
        self.assertAlmostEqual(even[0], 0.2, places=6)          # 2p - 1

    def test_overconfident_warning(self):
        out = run_ok(self, {"probability": {"p": [0.97, 0.99, 0.6]}})
        self.assertIn("More than a quarter", " ".join(out["warnings"]))


class ActiveTests(unittest.TestCase):
    BETS = [{"t0": 0, "t1": 2, "size": 0.5}, {"t0": 1, "t1": 4, "size": -0.2}, {"t0": 3, "t1": None, "size": 0.9}]

    def test_average_of_active_bets(self):
        out = run_ok(self, {"active": {"bets": self.BETS}})["active"]
        self.assertEqual([r["t"] for r in out["series"]], [0, 1, 2, 3, 4])
        self.assertEqual([r["size"] for r in out["series"]], [0.5, 0.15, -0.2, 0.35, 0.9])
        self.assertEqual([r["override_size"] for r in out["series"]], [0.5, -0.2, -0.2, 0.9, 0.9])
        self.assertAlmostEqual(out["turnover"]["average"], 2.3, places=6)
        self.assertAlmostEqual(out["turnover"]["override"], 2.3, places=6)
        self.assertEqual(out["turnover"]["changes_average"], 5)
        self.assertEqual(out["turnover"]["changes_override"], 3)

    def test_iso_times_and_halves_to_even(self):
        bets = [{"t0": "2024-01-01T00:00", "t1": "2024-01-03T00:00", "size": 0.9},
                {"t0": "2024-01-02T00:00", "t1": "2024-01-03T00:00", "size": 0.1}]
        out = run_ok(self, {"active": {"bets": bets, "step": 0.2}})["active"]
        s = out["series"]
        self.assertEqual(s[0]["t"], "2024-01-01T00:00")
        self.assertEqual(s[0]["size"], 0.8)                      # 0.9 / 0.2 = 4.5 -> 4
        self.assertEqual(s[1]["size"], 0.4)                      # mean 0.5 -> 2.5 -> 2
        self.assertEqual(s[2]["size"], 0.0)

    def test_starts_at_the_same_time(self):
        bets = [{"t0": 5, "t1": 6, "size": 1}, {"t0": 5, "t1": 7, "size": -1}]
        out = run_ok(self, {"active": {"bets": bets}})["active"]
        self.assertEqual([r["size"] for r in out["series"]], [0.0, -1.0, 0.0])
        self.assertEqual([r["active"] for r in out["series"]], [2, 1, 0])


class ConcurrencyTests(unittest.TestCase):
    BETS = [{"t0": 0, "t1": 10, "side": 1}, {"t0": 2, "t1": 5, "side": 1},
            {"t0": 3, "t1": 8, "side": -1}, {"t0": 6, "t1": 12, "side": -1}]

    def test_budget(self):
        out = run_ok(self, {"concurrency": {"bets": self.BETS, "methods": ["budget"]}})["concurrency"]
        self.assertEqual((out["max_long"], out["max_short"]), (2, 2))
        self.assertEqual([r["net"] for r in out["series"]], [1, 2, 1, 0, -1, 0, -1, 0])
        self.assertEqual([r["budget_size"] for r in out["series"]], [0.5, 1.0, 0.5, 0.0, -0.5, 0.0, -0.5, 0.0])

    def test_mixture_properties(self):
        bets = []
        for i in range(60):
            bets.append({"t0": i, "t1": i + 1 + (i * 7) % 11, "side": 1 if (i * 5) % 7 < 4 else -1})
        out = run_ok(self, {"concurrency": {"bets": bets, "methods": ["mixture"]}})["concurrency"]
        s = out["series"]
        for r in s:
            self.assertLessEqual(abs(r["mixture_size"]), 1.0)
            if r["net"] == 0:
                self.assertEqual(r["mixture_size"], 0.0)
            self.assertEqual(r["mixture_size"] > 0, r["net"] > 0)
        by_net = {}
        for r in s:
            by_net[r["net"]] = r["mixture_size"]
        nets = sorted(by_net)
        self.assertTrue(all(by_net[a] <= by_net[b] for a, b in zip(nets, nets[1:])))
        self.assertAlmostEqual(sum(out["mixture"]["weights"]), 1.0, places=5)


class DynamicTests(unittest.TestCase):
    BASE = {"forecast": 115, "price": 100, "max_position": 100, "position": 0,
            "calibration": {"divergence": 10, "size": 0.95}}

    def test_book_example(self):
        out = run_ok(self, {"dynamic": self.BASE})["dynamic"]
        self.assertAlmostEqual(out["w"], 10.803324, places=6)
        self.assertEqual(out["target_position"], 97)
        self.assertAlmostEqual(out["limit_price"], 112.3657, places=4)
        out = run_ok(self, {"dynamic": dict(self.BASE, forecast=110)})["dynamic"]
        self.assertEqual(out["target_position"], 95)

    def test_short_and_reducing_orders(self):
        out = run_ok(self, {"dynamic": dict(self.BASE, forecast=85)})["dynamic"]
        self.assertEqual(out["target_position"], -97)
        self.assertAlmostEqual(out["limit_price"], 87.6343, places=4)   # mirror of 112.3657
        out = run_ok(self, {"dynamic": dict(self.BASE, price=112, position=97)})["dynamic"]
        self.assertEqual(out["target_position"], 67)
        self.assertEqual(out["order"], -30)
        self.assertAlmostEqual(out["limit_price"], 109.6931, places=4)

    def test_power_function(self):
        sec = dict(self.BASE, function="power", scale=20)
        out = run_ok(self, {"dynamic": sec})["dynamic"]
        w = math.log(0.95) / math.log(0.5)
        self.assertAlmostEqual(out["w"], w, places=9)
        self.assertEqual(out["target_position"], int(0.75 ** w * 100))
        # one-unit order: the limit is the price at which the size is exactly that unit
        one = run_ok(self, {"dynamic": dict(sec, position=out["target_position"] - 1)})["dynamic"]
        lp = one["limit_price"]
        self.assertAlmostEqual(((115 - lp) / 20) ** w, out["target_position"] / 100, places=6)
        full = run_ok(self, {"dynamic": dict(sec, price=90)})["dynamic"]
        self.assertEqual(full["target_position"], 100)

    def test_no_order(self):
        out = run_ok(self, {"dynamic": dict(self.BASE, position=97)})["dynamic"]
        self.assertEqual(out["order"], 0)
        self.assertIsNone(out["limit_price"])


class InputTests(unittest.TestCase):
    def test_refusals(self):
        refused(self, {}, "at least one of")
        refused(self, {"probability": {"p": [0.4]}}, "outside [1/2, 1]")
        refused(self, {"probability": {"p": [0.6], "pred": [2]}}, "in [-1, 1]")
        refused(self, {"probability": {"p": [0.6], "pred": [-1], "side": [1]}}, "pred is 0 or 1")
        refused(self, {"probability": {"p": [0.6], "classes": 3, "kelly": {}}}, "binary outcomes only")
        refused(self, {"probability": {"p": [0.6], "step": 0}}, "in (0, 1]")
        refused(self, {"active": {"bets": [{"t0": 2, "t1": 1, "size": 0.1}]}}, "t1 is before t0")
        refused(self, {"active": {"bets": [{"t0": 1, "t1": "2024-01-01", "size": 0.1}]}}, "must all be numbers")
        refused(self, {"active": {"bets": [{"t0": "x", "size": 0.1}]}}, "ISO-8601")
        refused(self, {"active": {"bets": [{"t0": 1, "size": 1.5}]}}, "in [-1, 1]")
        refused(self, {"concurrency": {"bets": [{"t0": 1, "side": 0}]}}, "-1 or 1")
        refused(self, {"concurrency": {"bets": [{"t0": 1, "t1": None, "side": 1}], "methods": ["mixture"]}},
                "never changes")
        base = DynamicTests.BASE
        refused(self, {"dynamic": dict(base, calibration={"divergence": 10, "size": 1.0})}, "size in (0, 1)")
        refused(self, {"dynamic": dict(base, function="power", scale=5)}, "must exceed")
        refused(self, {"dynamic": dict(base, scale=20)}, "only for the power function")
        refused(self, {"dynamic": dict(base, position=101)}, "<= max_position")


if __name__ == "__main__":
    unittest.main()
