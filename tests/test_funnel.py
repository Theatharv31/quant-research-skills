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


if __name__ == "__main__":
    unittest.main()
