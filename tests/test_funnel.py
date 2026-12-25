import math
import unittest

from helpers import run_script

SKILL, SCRIPT = "discovery-funnel", "funnel.py"

STAGES = ["eligible", "proposed", "scored", "selected", "traded"]
CANDIDATES = [
    {"id": "a", "reached": "eligible", "drop_reason": "no_proposal"},
    {"id": "b", "reached": "proposed", "drop_reason": "score_low"},
    {"id": "c", "reached": "proposed"},
    {"id": "d", "reached": "scored", "drop_reason": "duplicate"},
    {"id": "e", "reached": "selected", "drop_reason": "no_fill"},
    {"id": "f", "reached": "traded"},
    {"id": "g", "reached": "traded"},
]


class Funnel(unittest.TestCase):
    def setUp(self):
        code, out, err = run_script(SKILL, SCRIPT, {"funnel": {
            "stages": STAGES, "candidates": CANDIDATES, "track": ["b", "f", "zz"]}})
        self.assertEqual(code, 0, err)
        self.f = out["funnel"]

    def test_counts_and_conversion(self):
        self.assertEqual([r["count"] for r in self.f["stages"]], [7, 6, 4, 3, 2])
        self.assertAlmostEqual(self.f["stages"][2]["conversion_from_previous"], 4 / 6)
        self.assertAlmostEqual(self.f["overall_conversion"], 2 / 7)

    def test_drop_reasons_including_unrecorded(self):
        proposed = self.f["stages"][1]
        self.assertEqual(proposed["dropped_after"], 2)
        self.assertEqual(proposed["drop_reasons"], {"score_low": 1, "unrecorded": 1})
        self.assertNotIn("dropped_after", self.f["stages"][-1])

    def test_traced_candidates(self):
        t = {x["id"]: x for x in self.f["traced"]}
        self.assertEqual(t["b"]["status"], "dropped")
        self.assertEqual(t["b"]["dropped_before"], "scored")
        self.assertEqual(t["b"]["drop_reason"], "score_low")
        self.assertEqual(t["f"]["status"], "survived")
        self.assertEqual(t["zz"]["status"], "not in candidate list")

    def test_unknown_stage_is_rejected(self):
        code, _, err = run_script(SKILL, SCRIPT, {"funnel": {
            "stages": STAGES, "candidates": [{"id": "x", "reached": "filled"}]}})
        self.assertEqual(code, 2)
        self.assertIn("reached must be one of", err)


class Controls(unittest.TestCase):
    def test_welch_by_hand(self):
        code, out, err = run_script(SKILL, SCRIPT, {"controls": {
            "baseline": "parent",
            "arms": {"rule": [0.01, 0.03], "parent": [0.0, 0.01, 0.02]}}})
        self.assertEqual(code, 0, err)
        rule = out["controls"]["arms"]["rule"]
        se2 = 0.0002 / 2 + 0.0001 / 3
        self.assertAlmostEqual(rule["mean_minus_baseline"], 0.01)
        self.assertAlmostEqual(rule["total_minus_baseline"], 0.01)
        self.assertAlmostEqual(rule["welch_t_vs_baseline"], 0.01 / math.sqrt(se2), places=10)
        df = se2 ** 2 / ((0.0002 / 2) ** 2 / 1 + (0.0001 / 3) ** 2 / 2)
        self.assertAlmostEqual(rule["welch_df"], df, places=10)
        self.assertAlmostEqual(rule["welch_t_vs_baseline"], 0.8660, places=4)

    def test_higher_mean_can_have_lower_total(self):
        code, out, err = run_script(SKILL, SCRIPT, {"controls": {
            "baseline": "parent",
            "arms": {"rule": [0.02, 0.02], "parent": [0.01] * 10}}})
        self.assertEqual(code, 0, err)
        rule = out["controls"]["arms"]["rule"]
        self.assertGreater(rule["mean_minus_baseline"], 0)
        self.assertLess(rule["total_minus_baseline"], 0)

    def test_baseline_must_be_an_arm(self):
        code, _, err = run_script(SKILL, SCRIPT, {"controls": {
            "baseline": "nope", "arms": {"a": [0.1, 0.2], "b": [0.1, 0.0]}}})
        self.assertEqual(code, 2)
        self.assertIn("baseline", err)


A_SERIES = [0.01 * math.sin(1.3 * i) + 0.002 * math.cos(0.7 * i) + 0.001 for i in range(60)]
B_SERIES = [0.012 * math.sin(1.3 * i + 0.4) + 0.0005 for i in range(60)]


def lw_by_hand(a, b):
    """Independent lag-0 computation of the Ledoit-Wolf delta-method z."""
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    ga, gb = sum(x * x for x in a) / n, sum(x * x for x in b) / n
    sa, sb = math.sqrt(ga - ma * ma), math.sqrt(gb - mb * mb)
    grad = [ga / sa ** 3, -gb / sb ** 3, -ma / (2 * sa ** 3), mb / (2 * sb ** 3)]
    # gradient . y_t is a scalar series; its variance (lag 0) gives grad' Psi grad
    z = [sum(g * y for g, y in zip(grad, (x - ma, w - mb, x * x - ga, w * w - gb)))
         for x, w in zip(a, b)]
    var = sum(v * v for v in z) / n / n
    return ma / sa - mb / sb, math.sqrt(var)


class SharpeDifference(unittest.TestCase):
    def test_lag_zero_matches_hand_computation(self):
        code, out, err = run_script(SKILL, SCRIPT, {"sharpe_difference": {
            "a": A_SERIES, "b": B_SERIES, "nw_lag": 0}})
        self.assertEqual(code, 0, err)
        s = out["sharpe_difference"]
        diff, se = lw_by_hand(A_SERIES, B_SERIES)
        self.assertAlmostEqual(s["difference"], diff, places=12)
        self.assertAlmostEqual(s["se"], se, places=12)
        self.assertAlmostEqual(s["z"], diff / se, places=9)

    def test_identical_series_have_no_difference(self):
        code, out, err = run_script(SKILL, SCRIPT, {"sharpe_difference": {
            "a": A_SERIES, "b": list(A_SERIES)}})
        self.assertEqual(code, 0, err)
        s = out["sharpe_difference"]
        self.assertEqual(s["difference"], 0.0)
        self.assertTrue(s["z"] is None or abs(s["z"]) < 1e-6)
        self.assertAlmostEqual(s["correlation"], 1.0)

    def test_clear_improvement_is_significant(self):
        better = [x + 0.004 for x in A_SERIES]
        code, out, err = run_script(SKILL, SCRIPT, {"sharpe_difference": {
            "a": better, "b": A_SERIES, "nw_lag": 3}})
        self.assertEqual(code, 0, err)
        self.assertGreater(out["sharpe_difference"]["z"], 3)
        self.assertLess(out["sharpe_difference"]["p_value_two_sided"], 0.01)

    def test_lengths_must_match(self):
        code, _, err = run_script(SKILL, SCRIPT, {"sharpe_difference": {
            "a": A_SERIES, "b": B_SERIES[:-1]}})
        self.assertEqual(code, 2)
        self.assertIn("same length", err)


if __name__ == "__main__":
    unittest.main()
