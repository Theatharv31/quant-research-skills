import math
import random
import unittest

from helpers import run_script

SKILL, SCRIPT = "signal-decay", "decay.py"
ASSETS = ["A", "B", "C", "D", "E"]


def period(i, signal, returns):
    return {"time": f"2025-01-{i + 1:02d}T00:00:00Z", "signal": signal, "returns": returns}


class Decay(unittest.TestCase):
    def test_perfect_then_reversed(self):
        up = dict(zip(ASSETS, [1.0, 2.0, 3.0, 4.0, 5.0]))
        down = dict(zip(ASSETS, [5.0, 4.0, 3.0, 2.0, 1.0]))
        periods = [period(i, up if i % 2 == 0 else down, up if i % 2 == 0 else down)
                   for i in range(12)]
        code, out, err = run_script(SKILL, SCRIPT, {"max_delay": 2, "periods": periods})
        self.assertEqual(code, 0, err)
        rows = out["by_delay"]
        self.assertAlmostEqual(rows[0]["mean_ic"], 1.0)
        self.assertAlmostEqual(rows[1]["mean_ic"], -1.0)
        self.assertAlmostEqual(rows[2]["mean_ic"], 1.0)
        self.assertEqual(rows[1]["n"], 11)
        self.assertIsNone(out["half_life_periods"])   # IC turns negative at delay 1

    def test_ties_use_average_ranks(self):
        sig = dict(zip(ASSETS, [1.0, 2.0, 2.0, 3.0, 4.0]))
        ret = dict(zip(ASSETS, [0.1, 0.2, 0.3, 0.4, 0.5]))
        code, out, err = run_script(SKILL, SCRIPT, {"max_delay": 0,
                                                    "periods": [period(i, sig, ret) for i in range(10)]})
        self.assertEqual(code, 0, err)
        rs, rr = [1, 2.5, 2.5, 4, 5], [1, 2, 3, 4, 5]
        m = 3.0
        expected = (sum((a - m) * (b - m) for a, b in zip(rs, rr))
                    / math.sqrt(sum((a - m) ** 2 for a in rs) * sum((b - m) ** 2 for b in rr)))
        self.assertAlmostEqual(out["by_delay"][0]["mean_ic"], expected, places=12)

    def test_half_life_matches_reported_ics(self):
        rng = random.Random(4)
        assets = [f"X{k}" for k in range(20)]
        state = {a: rng.gauss(0, 1) for a in assets}
        periods = []
        for i in range(60):
            state = {a: 0.6 * state[a] + 0.8 * rng.gauss(0, 1) for a in assets}
            rets = {a: 0.02 * state[a] + rng.gauss(0, 0.02) for a in assets}
            periods.append({"time": f"2025-{1 + i // 28:02d}-{1 + i % 28:02d}T00:00:00Z",
                            "signal": dict(state), "returns": rets})
        code, out, err = run_script(SKILL, SCRIPT, {"max_delay": 4, "periods": periods})
        self.assertEqual(code, 0, err)
        rows = out["by_delay"]
        self.assertGreater(rows[0]["mean_ic"], rows[2]["mean_ic"])
        pts = []
        for r in rows:
            if r["mean_ic"] is None or r["mean_ic"] <= 0:
                break
            pts.append((r["delay"], math.log(r["mean_ic"])))
        self.assertEqual(out["points_in_fit"], len(pts))
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
        self.assertAlmostEqual(out["log_ic_slope"], slope, places=12)
        if slope < 0:
            self.assertAlmostEqual(out["half_life_periods"], math.log(2) / -slope, places=12)

    def test_small_cross_sections_are_skipped(self):
        sig = {"A": 1.0, "B": 2.0, "C": 3.0}
        code, out, err = run_script(SKILL, SCRIPT, {"max_delay": 0, "min_assets": 5,
                                                    "periods": [period(i, sig, sig) for i in range(10)]})
        self.assertEqual(code, 0, err)
        self.assertEqual(out["by_delay"][0]["n"], 0)
        self.assertIsNone(out["by_delay"][0]["mean_ic"])


if __name__ == "__main__":
    unittest.main()
