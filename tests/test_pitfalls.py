"""Tests for skills/backtest-pitfalls/scripts/pitfalls.py.

Expected values are worked out here by hand, or come from
selection-bias-check's selection.py (the expected maximum Sharpe ratio must
be the same number in both helpers). The expected maximum was also checked
against scipy.stats.norm and a simulation (see docs/methodology.md)."""

import math
import unittest

from helpers import run_script


def run(payload):
    return run_script("backtest-pitfalls", "pitfalls.py", payload)


def run_ok(test, payload):
    code, out, err = run(payload)
    test.assertEqual(code, 0, err)
    return out


def refused(test, payload, fragment):
    code, out, err = run(payload)
    test.assertEqual(code, 2)
    test.assertIsNone(out)
    test.assertIn(fragment, err)


ALL_CHECKS = [
    "universe_point_in_time", "data_timestamped_when_public", "executable_prices",
    "hypothesis_before_backtest", "mechanism_not_just_correlation", "test_data_untouched",
    "costs_modelled", "pnl_not_from_few_outliers", "shorting_costs_modelled",
    "funding_costs_modelled", "stop_outs_and_margin_modelled", "standard_performance_metrics",
    "risk_metrics_reported", "period_representative", "universe_wide_model", "bagging_checked",
    "research_done_before_backtest", "all_trials_recorded", "scenarios_tested",
    "no_changes_after_backtest", "selected_by_pbo_not_single_path",
]


class Review(unittest.TestCase):
    def test_all_pass(self):
        out = run_ok(self, {"review": {"answers": {k: True for k in ALL_CHECKS}}})
        r = out["review"]
        self.assertEqual((r["n_checks"], r["n_problems"], r["n_not_checked"], r["n_passed"]),
                         (21, 0, 0, 21))
        self.assertEqual(r["run_next"], [])
        self.assertEqual(out["warnings"], [])

    def test_problems_unchecked_and_routing(self):
        answers = {k: True for k in ALL_CHECKS}
        answers.update({"universe_point_in_time": False, "costs_modelled": False,
                        "shorting_costs_modelled": None})
        del answers["all_trials_recorded"]
        r = run_ok(self, {"review": {"answers": answers}})["review"]
        self.assertEqual([p["check"] for p in r["problems"]],
                         ["universe_point_in_time", "costs_modelled"])
        self.assertEqual([p["check"] for p in r["not_checked"]],
                         ["shorting_costs_modelled", "all_trials_recorded"])
        # cost-and-turnover appears once although two checks route to it
        self.assertEqual(r["run_next"], ["universe-and-data-audit", "cost-and-turnover",
                                         "selection-bias-check"])
        self.assertIn("sin 1", r["problems"][0]["source"])

    def test_empty_answers_are_all_unchecked(self):
        out = run_ok(self, {"review": {"answers": {}}})
        self.assertEqual(out["review"]["n_not_checked"], 21)
        self.assertTrue(any("not a pass" in w for w in out["warnings"]))


class Trials(unittest.TestCase):
    LOG = [{"id": "a", "sharpe": 0.01, "n_obs": 500, "after_result": False, "instrument": "X"},
           {"id": "b", "sharpe": 0.03, "n_obs": 500, "after_result": True, "instrument": "X"},
           {"id": "c", "sharpe": -0.02, "n_obs": 500, "after_result": True, "instrument": "Y"},
           {"id": "d", "sharpe": 0.06, "n_obs": 500, "after_result": None, "instrument": "Y",
            "skew": -0.5, "kurtosis": 6.0}]

    def test_counts_rank_variance(self):
        out = run_ok(self, {"trials": {"log": self.LOG, "selected": "b"}})
        t = out["trials"]
        self.assertEqual(t["n_trials"], 4)
        self.assertAlmostEqual(t["mean_sharpe"], 0.02, places=9)
        # deviations .01, .01, .04, .04 from .02 -> squares sum .0034 / 3
        self.assertAlmostEqual(t["sharpe_variance"], 0.0034 / 3, places=8)
        self.assertEqual(t["selected"]["rank"], 2)
        self.assertEqual((t["n_after_result"], t["n_after_result_unknown"]), (2, 1))
        self.assertEqual(t["n_instruments"], 2)
        self.assertTrue(any("Snippet 11.1" in w for w in out["warnings"]))
        self.assertTrue(any("one instrument" in w for w in out["warnings"]))

    def test_expected_max_matches_selection_helper(self):
        t = run_ok(self, {"trials": {"log": self.LOG, "selected": "d"}})["trials"]
        handoff = t["selection_bias_check_input"]
        self.assertEqual(handoff["sharpe"]["n_trials"], 4)
        self.assertEqual((handoff["sharpe"]["skew"], handoff["sharpe"]["kurtosis"]), (-0.5, 6.0))
        code, sel, err = run_script("selection-bias-check", "selection.py", handoff)
        self.assertEqual(code, 0, err)
        self.assertAlmostEqual(sel["sharpe"]["sr0_expected_max"],
                               t["expected_max_sharpe_no_skill"], places=6)
        self.assertTrue(t["selected"]["above_expected_max"] is (0.06 > t["expected_max_sharpe_no_skill"]))

    def test_expected_max_two_trials_by_hand(self):
        # N = 2: Phi^-1(1/2) = 0, so E[max] = sqrt(V) * g * Phi^-1(1 - 1/(2e))
        log = [{"id": "a", "sharpe": 0.0}, {"id": "b", "sharpe": 0.1}]
        t = run_ok(self, {"trials": {"log": log}})["trials"]
        from statistics import NormalDist
        g = 0.5772156649015329
        want = math.sqrt(0.005) * g * NormalDist().inv_cdf(1 - 1 / (2 * math.e))
        self.assertAlmostEqual(t["expected_max_sharpe_no_skill"], want, places=6)
        self.assertEqual(t["selected"]["id"], "b")
        self.assertNotIn("selection_bias_check_input", t)

    def test_single_trial_warns(self):
        out = run_ok(self, {"trials": {"log": [{"id": "a", "sharpe": 0.1, "n_obs": 100}]}})
        self.assertIsNone(out["trials"]["expected_max_sharpe_no_skill"])
        self.assertTrue(any("Only one trial" in w for w in out["warnings"]))


class Pnl(unittest.TestCase):
    def test_outliers_by_hand(self):
        # 100 periods: 97 of -0.1, and 3 of +5 -> total 5.3
        xs = [-0.1] * 97 + [5.0, 5.0, 5.0]
        out = run_ok(self, {"pnl": {"returns": xs}})
        o = out["pnl"]["returns"]
        self.assertAlmostEqual(o["total"], 5.3, places=9)
        self.assertEqual(o["without_best_1pct"]["periods_removed"], 1)
        self.assertAlmostEqual(o["without_best_1pct"]["share_of_total"], 5 / 5.3, places=6)
        self.assertAlmostEqual(o["without_best_1pct"]["total"], 0.3, places=9)
        self.assertEqual(o["without_best_5pct"]["periods_removed"], 5)
        self.assertAlmostEqual(o["without_best_5pct"]["total"], -9.5, places=9)
        # removing two +5 periods leaves 5.3 - 10 < 0
        self.assertEqual(o["best_periods_to_zero"], 2)
        self.assertAlmostEqual(o["best_periods_to_zero_share"], 0.02)
        self.assertTrue(any("5% or fewer" in w for w in out["warnings"]))

    def test_one_outlier_in_two_hundred(self):
        xs = [0.01] * 199 + [-10.0]
        xs[5] = 20.0
        o = run_ok(self, {"pnl": {"returns": xs}})
        self.assertEqual(o["pnl"]["returns"]["best_periods_to_zero"], 1)
        self.assertTrue(any("sin 6" in w for w in o["warnings"]))

    def test_by_instrument(self):
        out = run_ok(self, {"pnl": {"by_instrument": {"A": [1.0, 2.0], "B": [-0.5, 0.0],
                                                      "C": [-0.5, -1.0]}}})
        b = out["pnl"]["by_instrument"]
        self.assertEqual(b["best"], "A")
        self.assertAlmostEqual(b["total"], 1.0)
        self.assertAlmostEqual(b["total_without_best"], -2.0)
        self.assertEqual(b["n_positive"], 1)
        self.assertEqual([r["instrument"] for r in b["instruments"]], ["A", "B", "C"])
        self.assertTrue(any("one instrument carries" in w for w in out["warnings"]))


class Refusals(unittest.TestCase):
    def test_refusals(self):
        refused(self, {}, "at least one")
        refused(self, {"reviews": {}}, "unknown key")
        refused(self, {"review": {"answers": {"costs": True}}}, "unknown key")
        refused(self, {"review": {"answers": {"costs_modelled": "yes"}}}, "true, false or null")
        refused(self, {"trials": {"log": []}}, "non-empty")
        refused(self, {"trials": {"log": [{"id": "a", "sharpe": 1}, {"id": "a", "sharpe": 2}]}},
                "repeated")
        refused(self, {"trials": {"log": [{"id": "a", "sharpe": 1}], "selected": "z"}},
                "not an id")
        refused(self, {"trials": {"log": [{"id": "a", "sharpe": 1, "kurtosis": 0.5}]}}, ">= 1")
        refused(self, {"trials": {"log": [{"id": "a"}]}}, "sharpe is required")
        refused(self, {"pnl": {}}, "returns or by_instrument")
        refused(self, {"pnl": {"returns": [1.0]}}, "at least 2")
        refused(self, {"pnl": {"returns": [1.0, "x"]}}, "must be a number")
        refused(self, {"pnl": {"by_instrument": {"A": [1.0, 2.0]}}}, "at least 2 instruments")


if __name__ == "__main__":
    unittest.main()
