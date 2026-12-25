import math
import unittest

from helpers import run_script

SKILL, SCRIPT = "edge-attribution", "attribution.py"


def trade(tid, side, a, b, t="2025-01-01T08:00:00Z"):
    return {"id": tid, "side": side, "entry_time": t, "asset_return": a, "benchmark_return": b}


class Attribution(unittest.TestCase):
    def run_ok(self, payload):
        code, out, err = run_script(SKILL, SCRIPT, payload)
        self.assertEqual(code, 0, err)
        return out

    def test_long_and_short_costs_are_charged_not_credited(self):
        out = self.run_ok({"round_trip_cost_bps": 15, "charge_benchmark": True, "cluster": "none",
                           "trades": [trade("L", "long", 0.02, 0.01),
                                      trade("S", "short", -0.02, -0.01)]})
        for side in ("long", "short"):
            self.assertAlmostEqual(out[side]["mean_strategy_net"], 0.0185)
            self.assertAlmostEqual(out[side]["mean_benchmark_net"], 0.0085)
            self.assertAlmostEqual(out[side]["mean_excess"], 0.01)

    def test_flat_short_loses_its_cost(self):
        out = self.run_ok({"round_trip_cost_bps": 15, "charge_benchmark": False, "cluster": "none",
                           "trades": [trade("S", "short", 0.0, 0.0)]})
        self.assertAlmostEqual(out["short"]["mean_strategy_net"], -0.0015)
        self.assertAlmostEqual(out["short"]["mean_benchmark_net"], 0.0)
        self.assertAlmostEqual(out["short"]["mean_excess"], -0.0015)

    def test_beta_one_strategy_has_no_excess(self):
        # Strategy return equals the benchmark: all "edge" is market direction.
        trades = [trade(f"t{i}", "long", r, r) for i, r in enumerate([0.01, -0.02, 0.03, 0.005])]
        out = self.run_ok({"round_trip_cost_bps": 10, "charge_benchmark": True, "cluster": "none",
                           "trades": trades})
        self.assertAlmostEqual(out["all"]["beta_to_benchmark"], 1.0)
        self.assertAlmostEqual(out["all"]["mean_excess"], 0.0)

    def test_clustered_t_by_hand(self):
        # Excess values: day1 -> [0.01, 0.03], day2 -> [-0.01], day3 -> [0.02]
        trades = [trade("a", "long", 0.01, 0.0, "2025-01-01T01:00:00Z"),
                  trade("b", "long", 0.03, 0.0, "2025-01-01T05:00:00Z"),
                  trade("c", "long", -0.01, 0.0, "2025-01-02T01:00:00Z"),
                  trade("d", "long", 0.02, 0.0, "2025-01-03T01:00:00Z")]
        out = self.run_ok({"round_trip_cost_bps": 0, "charge_benchmark": False,
                           "cluster": "entry_day", "trades": trades})
        ex = [0.01, 0.03, -0.01, 0.02]
        m = sum(ex) / 4
        s = (0.01 + 0.03 - 2 * m) ** 2 + (-0.01 - m) ** 2 + (0.02 - m) ** 2
        var = (3 / 2) * s / 16
        self.assertEqual(out["all"]["n_clusters"], 3)
        self.assertAlmostEqual(out["all"]["t_clustered"], m / math.sqrt(var), places=12)

    def test_benchmark_charge_must_be_explicit(self):
        code, _, err = run_script(SKILL, SCRIPT, {"round_trip_cost_bps": 15,
                                                  "trades": [trade("x", "long", 0.0, 0.0)]})
        self.assertEqual(code, 2)
        self.assertIn("charge_benchmark", err)


if __name__ == "__main__":
    unittest.main()
