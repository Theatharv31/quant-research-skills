"""Tests for skills/backtest-on-synthetic-data/scripts/otr.py.

Expected values are worked out here by hand, or follow from the model:
a short position's outcomes are the long position's with the sign flipped
and the two barriers swapped, on the same paths. The simulated Sharpe ratios
were also checked against an independent numpy simulation and the fit against
numpy least squares (see docs/methodology.md)."""

import math
import random
import unittest

from helpers import run_script


def run(payload):
    return run_script("backtest-on-synthetic-data", "otr.py", payload)


def run_ok(test, payload):
    code, out, err = run(payload)
    test.assertEqual(code, 0, err)
    return out


def refused(test, payload, fragment):
    code, out, err = run(payload)
    test.assertEqual(code, 2)
    test.assertIsNone(out)
    test.assertIn(fragment, err)


def ar1(n, phi, sigma, e0, p0, seed):
    rng = random.Random(seed)
    p, out = p0, [p0]
    for _ in range(n):
        p = e0 + phi * (p - e0) + sigma * rng.gauss(0.0, 1.0)
        out.append(p)
    return out


class Fit(unittest.TestCase):
    def test_by_hand(self):
        # forecast 10: X = [-2, -1, 0.5], Y - Z = [-1, 0.5, 0] for prices 8, 9, 10.5, 10
        out = run_ok(self, {"fit": {"opportunities": [{"prices": [8, 9, 10.5, 10], "forecast": 10}]}})
        f = out["fit"]
        phi = (2 - 0.5 + 0) / (4 + 1 + 0.25)
        self.assertAlmostEqual(f["phi"], phi, places=7)
        resid = [-1 + 2 * phi, 0.5 + phi, -0.5 * phi]
        m = sum(resid) / 3
        self.assertAlmostEqual(f["sigma"], math.sqrt(sum((e - m) ** 2 for e in resid) / 2), places=7)
        self.assertEqual(f["n_transitions"], 3)

    def test_recovers_parameters(self):
        opps = [{"prices": ar1(400, 0.9, 0.5, 100.0, 95.0 + k, 11 + k), "forecast": 100.0}
                for k in range(10)]
        f = run_ok(self, {"fit": {"opportunities": opps}})["fit"]
        self.assertAlmostEqual(f["phi"], 0.9, delta=0.02)
        self.assertAlmostEqual(f["sigma"], 0.5, delta=0.02)
        self.assertAlmostEqual(f["half_life"], -math.log(2) / math.log(f["phi"]), places=5)

    def test_estimated_forecast(self):
        pr = ar1(3000, 0.8, 1.0, 50.0, 40.0, 5)
        f = run_ok(self, {"fit": {"opportunities": [{"prices": pr, "forecast": None}]}})["fit"]
        self.assertAlmostEqual(f["estimated_forecasts"][0]["forecast"], 50.0, delta=0.5)
        self.assertAlmostEqual(f["phi"], 0.8, delta=0.03)

    def test_book_estimator_differs_with_different_forecasts(self):
        opps = [{"prices": ar1(60, 0.7, 0.3, e0, 0.0, 20 + k), "forecast": e0}
                for k, e0 in enumerate([5.0, -5.0, 10.0])]
        out = run_ok(self, {"fit": {"opportunities": opps}})
        self.assertNotAlmostEqual(out["fit"]["phi"], out["fit"]["phi_book"], places=2)
        self.assertTrue(any("13.7" in w for w in out["warnings"]))


BASE = {"half_life": 5, "sigma": 1.0, "forecast": 0.0, "n_paths": 2000, "seed": 3,
        "profit_taking": [0.5, 2.0, 5.0], "stop_loss": [0.5, 2.0, 5.0], "max_holding": 50}


class Rules(unittest.TestCase):
    def test_short_mirrors_long(self):
        lo = run_ok(self, {"rules": dict(BASE, side=1)})["rules"]["nodes"]
        sh = run_ok(self, {"rules": dict(BASE, side=-1)})["rules"]["nodes"]
        get = {(x["profit_taking"], x["stop_loss"]): x for x in lo}
        for x in sh:
            y = get[(x["stop_loss"], x["profit_taking"])]
            self.assertAlmostEqual(x["sharpe"], -y["sharpe"], places=5)
            self.assertEqual(x["share_profit_taking"], y["share_stop_loss"])

    def test_vertical_barrier_mean(self):
        # barriers out of reach: every path exits at t = H; E[P_H - P_0] = (E0 - P0)(1 - phi^H)
        phi, h, e0, p0 = 0.9, 20, 3.0, 1.0
        r = run_ok(self, {"rules": {"phi": phi, "sigma": 0.01, "forecast": e0, "entry": p0,
                                    "max_holding": h, "n_paths": 500, "seed": 1,
                                    "profit_taking": [1e6], "stop_loss": [1e6]}})["rules"]
        node = r["nodes"][0]
        self.assertAlmostEqual(node["mean"], (e0 - p0) * (1 - phi ** h), delta=0.002)
        self.assertEqual(node["share_max_holding"], 1.0)
        self.assertEqual(node["mean_holding"], 20.0)

    def test_half_life_to_phi(self):
        r = run_ok(self, {"rules": dict(BASE, half_life=10)})["rules"]
        self.assertAlmostEqual(r["phi"], 2 ** (-1 / 10), places=8)

    def test_deterministic_and_best_logic(self):
        payload = {"rules": dict(BASE, forecast=2.0, profit_target=2.0, max_stop_loss=2.0)}
        a = run_ok(self, payload)["rules"]
        b = run_ok(self, payload)["rules"]
        self.assertEqual(a["best"], b["best"])
        best = max(a["nodes"], key=lambda x: x["sharpe"])
        self.assertEqual(a["best"]["sharpe"], best["sharpe"])
        t = [x for x in a["nodes"] if x["profit_taking"] == 2.0]
        self.assertEqual(a["stop_loss_for_target"]["sharpe"], max(x["sharpe"] for x in t))
        m = [x for x in a["nodes"] if x["stop_loss"] <= 2.0]
        self.assertEqual(a["best_within_max_stop_loss"]["sharpe"], max(x["sharpe"] for x in m))
        for x in a["nodes"]:
            self.assertAlmostEqual(x["share_profit_taking"] + x["share_stop_loss"]
                                   + x["share_max_holding"], 1.0, places=3)

    def test_random_walk_is_flat(self):
        rw = {k: v for k, v in BASE.items() if k != "half_life"}
        out = run_ok(self, {"rules": dict(rw, phi=0.99999, n_paths=3000,
                                          profit_taking=[1, 2, 3, 4], stop_loss=[1, 2, 3, 4])})
        self.assertTrue(any("flat" in w for w in out["warnings"]))

    def test_loss_forecast_warns(self):
        out = run_ok(self, {"rules": dict(BASE, forecast=-3.0)})
        self.assertTrue(any("13.6.3" in w for w in out["warnings"]))


class Refusals(unittest.TestCase):
    def test_refusals(self):
        refused(self, {}, "at least one")
        refused(self, {"fits": {}}, "unknown key")
        refused(self, {"fit": {"opportunities": []}}, "non-empty")
        refused(self, {"fit": {"opportunities": [{"prices": [1, 2]}]}}, "at least 3")
        refused(self, {"fit": {"opportunities": [{"prices": [1, 2, 3, 4], "forecast": None}]}},
                "does not mean-revert")
        refused(self, {"rules": dict(BASE, phi=0.5)}, "exactly one of phi or half_life")
        refused(self, {"rules": {"phi": 1.0, "sigma": 1, "forecast": 0}}, "stationarity")
        refused(self, {"rules": dict(BASE, sigma=0)}, "sigma must be > 0")
        refused(self, {"rules": dict(BASE, side=2)}, "side")
        refused(self, {"rules": dict(BASE, profit_taking=[0, 1])}, "> 0")
        refused(self, {"rules": dict(BASE, profit_target=3.0)}, "one of the profit_taking")
        refused(self, {"rules": dict(BASE, max_stop_loss=0.1)}, "below every")
        refused(self, {"rules": dict(BASE, n_paths=1_000_000, max_holding=1000)}, "too large")


if __name__ == "__main__":
    unittest.main()
