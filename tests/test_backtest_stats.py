"""Tests for skills/backtest-statistics/scripts/backtest_stats.py.

Expected values are worked out here by hand. The helper was also checked
against numpy, pandas, scipy and scikit-learn, and against Python 3 ports of
AFML Snippets 14.1-14.4 (see docs/methodology.md)."""

import math
import unittest
from statistics import NormalDist

from helpers import run_script


def run(payload):
    return run_script("backtest-statistics", "backtest_stats.py", payload)


def run_ok(test, payload):
    code, out, err = run(payload)
    test.assertEqual(code, 0, err)
    return out


def refused(test, payload, fragment):
    code, out, err = run(payload)
    test.assertEqual(code, 2)
    test.assertIsNone(out)
    test.assertIn(fragment, err)


def pos_section(positions, prices=None, **kw):
    n = len(positions)
    sec = {"times": list(range(n)), "positions": positions, "prices": prices or [100.0] * n}
    sec.update(kw)
    return {"positions": sec}


class Bets(unittest.TestCase):
    def test_flat_start_and_end_is_one_bet(self):
        # Snippet 14.1 as printed counts 3 bets here (the first time and the last time
        # are added although no position is held in those segments).
        out = run_ok(self, pos_section([0, 1, 1, 0, 0]))["positions"]
        self.assertEqual(out["n_bets"], 1)
        self.assertEqual(out["ratio_of_longs"], 1.0)

    def test_flip_ends_a_bet(self):
        out = run_ok(self, pos_section([1, 1, -1, -1, 0]))["positions"]
        self.assertEqual(out["n_bets"], 2)
        self.assertEqual(out["ratio_of_longs"], 0.5)
        self.assertEqual(out["n_trades"], 3)

    def test_holding_period_by_hand(self):
        # 2 units bought on day 1; 1 sold on day 3 (held 2 days), 1 sold on day 4 (3 days)
        out = run_ok(self, pos_section([0, 2, 2, 1, 0]))["positions"]
        self.assertAlmostEqual(out["average_holding_period_days"], 2.5)
        # long 1 from day 0, flipped on day 2 (2 days), short closed on day 4 (2 days)
        out = run_ok(self, pos_section([1, 1, -1, -1, 0]))["positions"]
        self.assertAlmostEqual(out["average_holding_period_days"], 2.0)

    def test_pnl_costs_and_longs(self):
        out = run_ok(self, pos_section([1, 1, 0], [10.0, 11.0, 12.0], cost_per_unit=0.1,
                                       capital=100.0))["positions"]
        self.assertAlmostEqual(out["pnl"], 1.8)
        self.assertAlmostEqual(out["pnl_from_longs_before_costs"], 2.0)
        self.assertAlmostEqual(out["costs"], 0.2)
        self.assertEqual(out["hit_ratio"], 1.0)
        self.assertAlmostEqual(out["average_return_hits"], 0.018)


class Returns(unittest.TestCase):
    WEALTH = [1.0, 0.9, 0.95, 1.01, 1.02, 1.03, 1.04, 1.0, 1.02, 1.05]

    def test_drawdown_and_time_under_water(self):
        r = [b / a - 1 for a, b in zip(self.WEALTH, self.WEALTH[1:])]
        out = run_ok(self, {"returns": {"returns": r}})["returns"]
        dd = out["drawdowns"]
        # two episodes: 1 -> 0.9 (10%), recovered 3 periods later; 1.04 -> 1.0, recovered 3 later
        self.assertEqual(dd["n_episodes"], 2)
        self.assertAlmostEqual(dd["max_drawdown"], 0.1)
        self.assertAlmostEqual(dd["max_time_under_water"], 3)
        self.assertIsNone(dd["open_drawdown"])
        self.assertAlmostEqual(out["total_return"], 0.05)
        self.assertAlmostEqual(out["positive_share"], 7 / 9, places=5)

    def test_open_drawdown(self):
        out = run_ok(self, {"returns": {"returns": [0.1, -0.1, 0.05]}})["returns"]["drawdowns"]
        self.assertAlmostEqual(out["open_drawdown"], 1 - 0.99 / 1.1)  # wealth 1, 1.1, 0.99, 1.0395
        self.assertEqual(out["open_time_under_water"], 2)
        self.assertIsNone(out["max_time_under_water"])

    def test_sharpe_psr_dsr(self):
        r = [0.01, -0.02, 0.03, 0.0, 0.01, 0.02, -0.01, 0.015]
        out = run_ok(self, {"returns": {"returns": r, "periods_per_year": 12,
                                        "n_trials": 50, "sr_variance": 0.05}})["returns"]
        n = len(r)
        m = sum(r) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in r) / (n - 1))
        sr = m / sd
        self.assertAlmostEqual(out["sharpe_per_period"], sr, places=5)
        self.assertAlmostEqual(out["sharpe_annualized"], sr * math.sqrt(12), places=5)
        m2 = sum((x - m) ** 2 for x in r) / n
        g3 = sum((x - m) ** 3 for x in r) / n / m2 ** 1.5
        g4 = sum((x - m) ** 4 for x in r) / n / m2 ** 2
        z = sr * math.sqrt(n - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr * sr)
        self.assertAlmostEqual(out["psr"], NormalDist().cdf(z), places=5)
        self.assertLess(out["dsr"], out["psr"])
        self.assertAlmostEqual(out["annualized_return"],
                               math.prod(1 + x for x in r) ** (12 / n) - 1, places=5)

    def test_hhi_by_hand(self):
        # positives 1, 1, 2 -> weights .25 .25 .5 -> (0.375 - 1/3) / (2/3) = 0.0625; negatives equal -> 0
        out = run_ok(self, {"bets": {"returns": [0.01, 0.01, 0.02, -0.01, -0.01]}})["bets"]
        self.assertAlmostEqual(out["hhi_positive"], 0.0625)
        self.assertAlmostEqual(out["hhi_negative"], 0.0)
        self.assertAlmostEqual(out["hit_ratio"], 0.6)
        self.assertAlmostEqual(out["payoff_ratio"], (0.04 / 3) / 0.01, places=5)

    def test_monthly_concentration_counts_empty_months(self):
        times = ["2024-01-05", "2024-01-10", "2024-01-20", "2024-03-02"]
        out = run_ok(self, {"bets": {"returns": [0.01, -0.01, 0.02, 0.01], "times": times}})["bets"]
        # counts per month 3, 0, 1 -> weights .75 0 .25 -> (0.625 - 1/3) / (2/3) = 0.4375
        self.assertAlmostEqual(out["hhi_per_month"], 0.4375)


class Execution(unittest.TestCase):
    def test_totals(self):
        out = run_ok(self, {"execution": {"fees": 100.0, "slippage": 200.0, "traded": 1e6,
                                          "pnl": 3000.0, "capital": 1e5}})["execution"]
        self.assertAlmostEqual(out["turnovers"], 5.0)
        self.assertAlmostEqual(out["fees_per_turnover"], 20.0)
        self.assertAlmostEqual(out["slippage_per_turnover"], 40.0)
        self.assertAlmostEqual(out["dollar_performance_per_turnover"], 600.0)
        self.assertAlmostEqual(out["return_on_execution_costs"], 10.0)

    def test_fills(self):
        fills = [{"side": 1, "qty": 10, "price": 100.02, "mid": 100.0, "fee": 0.5},
                 {"side": -1, "qty": 10, "price": 100.97, "mid": 101.0, "fee": 0.5}]
        out = run_ok(self, {"execution": {"fills": fills, "pnl": 8.0, "capital": 1000.0}})["execution"]
        self.assertAlmostEqual(out["slippage"], 0.5)
        self.assertAlmostEqual(out["fees"], 1.0)
        self.assertAlmostEqual(out["return_on_execution_costs"], 8.0 / 1.5, places=5)


class Classification(unittest.TestCase):
    def test_scores_by_hand(self):
        out = run_ok(self, {"classification": {"y_true": [1, 1, 0, 0, 0], "y_pred": [1, 0, 1, 0, 0],
                                               "prob": [0.9, 0.4, 0.6, 0.2, 0.1]}})["classification"]
        self.assertEqual((out["tp"], out["fn"], out["fp"], out["tn"]), (1, 1, 1, 2))
        self.assertAlmostEqual(out["accuracy"], 0.6)
        self.assertAlmostEqual(out["precision"], 0.5)
        self.assertAlmostEqual(out["recall"], 0.5)
        self.assertAlmostEqual(out["f1"], 0.5)
        ll = -(math.log(0.9) + math.log(0.4) + math.log(0.4) + math.log(0.8) + math.log(0.9)) / 5
        self.assertAlmostEqual(out["neg_log_loss"], -ll, places=5)

    def test_degenerate_predicted_all_zeros(self):
        out = run_ok(self, {"classification": {"y_true": [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                               "y_pred": [0] * 10}})
        c = out["classification"]
        self.assertIsNone(c["precision"])
        self.assertIsNone(c["f1"])
        self.assertEqual(c["recall"], 0.0)
        self.assertAlmostEqual(c["accuracy"], 0.9)
        self.assertIn("predicted all 0s", c["degenerate_cases"])
        self.assertTrue(any("Read F1" in w for w in out["warnings"]))

    def test_predicted_all_ones(self):
        c = run_ok(self, {"classification": {"y_true": [1, 1, 1, 0], "y_pred": [1, 1, 1, 1]}})["classification"]
        self.assertAlmostEqual(c["accuracy"], c["precision"])
        self.assertEqual(c["recall"], 1.0)
        self.assertGreaterEqual(c["f1"], c["accuracy"])
        self.assertIsNone(c["f1_negative_class"])  # no predicted 0s: undefined (Table 14.1)


class Attribution(unittest.TestCase):
    def test_indices_by_hand(self):
        out = run_ok(self, {"attribution": {
            "returns": {"a": [0.02, 0.0], "b": [0.0, 0.02], "c": [0.01, 0.01]},
            "weights": {"a": [0.25, 0.25], "b": [0.25, 0.25], "c": [0.5, 0.5]},
            "universe_weights": {"a": [0.1, 0.1], "b": [0.3, 0.3], "c": [0.6, 0.6]},
            "classes": {"sector": {"a": "x", "b": "x", "c": "y"}}}})["attribution"]
        x = out["classes"]["sector"]["x"]
        # t0: portfolio (.25*.02)/.5 = .01, universe (.1*.02)/.4 = .005; t1: .01 and (.3*.02)/.4 = .015
        self.assertAlmostEqual(x["portfolio_index_mean"], 0.01)
        self.assertAlmostEqual(x["excess_mean"], 0.0)
        self.assertAlmostEqual(x["contribution_sum"], 0.01)
        y = out["classes"]["sector"]["y"]
        self.assertAlmostEqual(y["contribution_sum"], 0.01)
        self.assertAlmostEqual(x["contribution_sum"] + y["contribution_sum"], out["portfolio_total_return_sum"])


class Twrr(unittest.TestCase):
    def test_twr_ignores_flows_mwr_does_not(self):
        rows = [{"time": "2022-01-01", "value": 100.0, "flow": 0.0},
                {"time": "2022-07-02", "value": 110.0, "flow": 100.0},
                {"time": "2023-01-01", "value": 231.0}]
        out = run_ok(self, {"twrr": {"valuations": rows}})["twrr"]
        self.assertEqual(out["sub_period_returns"], [0.1, 0.1])
        self.assertAlmostEqual(out["twr"], 0.21)
        self.assertIsNone(out["twr_annualized"])  # 365 days < 365.25: not annualised

    def test_modified_dietz(self):
        out = run_ok(self, {"modified_dietz": {"start": 0, "end": 100, "start_value": 100.0,
                                               "end_value": 120.0,
                                               "flows": [{"time": 50, "amount": 10.0}]}})
        self.assertAlmostEqual(out["modified_dietz"]["return"], 10 / 105, places=6)


class Refusals(unittest.TestCase):
    def test_refusals(self):
        refused(self, {}, "at least one section")
        refused(self, {"sharpe": {}}, "unknown keys")
        refused(self, {"returns": {"returns": [0.1, 0.2, 0.3], "foo": 1}}, "unknown keys")
        refused(self, {"returns": {"returns": [0.1, 0.2]}}, "at least 3")
        refused(self, {"returns": {"returns": [0.1, -1.5, 0.2]}}, "> -1")
        refused(self, {"returns": {"returns": [0.1, 0.2, 0.3], "n_trials": 1, "sr_variance": 0.1}}, "n_trials")
        refused(self, {"classification": {"y_true": [1, 2], "y_pred": [1, 0]}}, "0 and 1")
        refused(self, pos_section([1, 1], times=None), "times")
        refused(self, {"positions": {"times": [1, 1], "positions": [1, 1], "prices": [1, 1]}}, "increasing")
        refused(self, {"execution": {"fees": 1, "slippage": 1, "traded": 10, "pnl": 1, "capital": 0}}, "capital")


if __name__ == "__main__":
    unittest.main()
