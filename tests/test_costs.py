import unittest

from helpers import run_script

SKILL, SCRIPT = "cost-and-turnover", "costs.py"


def period(label, weights, returns):
    return {"time": label, "weights": weights, "returns": returns}


FLIP = [period("d1", {"A": 1.0}, {"A": 0.01}),
        period("d2", {"A": 1.0}, {"A": -0.005}),
        period("d3", {"A": -1.0}, {"A": 0.002})]


class Costs(unittest.TestCase):
    def run_ok(self, p):
        code, out, err = run_script(SKILL, SCRIPT, p)
        self.assertEqual(code, 0, err)
        return out

    def test_breakeven_by_hand(self):
        # traded: 1 (from flat), 0, 2 -> mean 1 ; gross: .01, -.005, -.002 -> mean .001
        out = self.run_ok({"periods_per_year": 365, "turnover_basis": "previous_target",
                           "cost_bps": [0, 10], "periods": FLIP})
        r = out["by_buffer"][0]
        self.assertAlmostEqual(r["traded_per_period_mean"], 1.0)
        self.assertAlmostEqual(r["turnover_annual"], 365.0)
        self.assertAlmostEqual(r["breakeven_cost_bps"], 10.0)
        at_breakeven = r["cost_grid"][1]
        self.assertAlmostEqual(at_breakeven["net_mean_annual"], 0.0, places=12)
        self.assertAlmostEqual(at_breakeven["cost_share_of_gross"], 1.0)

    def test_initial_trade_can_be_excluded(self):
        out = self.run_ok({"periods_per_year": 365, "turnover_basis": "previous_target",
                           "count_initial_trade": False, "periods": FLIP})
        self.assertAlmostEqual(out["by_buffer"][0]["traded_per_period_mean"], 2 / 3)

    def test_drift_creates_turnover_even_with_constant_targets(self):
        periods = [period("d1", {"A": 0.5, "B": 0.5}, {"A": 0.10, "B": 0.0}),
                   period("d2", {"A": 0.5, "B": 0.5}, {"A": 0.0, "B": 0.0})]
        common = {"periods_per_year": 365, "count_initial_trade": False, "periods": periods}
        drifted = self.run_ok({**common, "turnover_basis": "drifted"})["by_buffer"][0]
        fixed = self.run_ok({**common, "turnover_basis": "previous_target"})["by_buffer"][0]
        # After d1 the book is A = 0.55/1.05, B = 0.50/1.05; rebalancing trades 2 * 0.5/21.
        self.assertAlmostEqual(drifted["traded_per_period_mean"], (1 / 21) / 2)
        self.assertAlmostEqual(fixed["traded_per_period_mean"], 0.0)
        self.assertIsNone(fixed["breakeven_cost_bps"])

    def test_buffer_trades_to_band_edge(self):
        periods = [period(f"d{i}", {"A": w}, {"A": 0.0}) for i, w in enumerate((0.5, 0.52, 0.6))]
        out = self.run_ok({"periods_per_year": 365, "turnover_basis": "previous_target",
                           "buffers": [0, 0.05], "periods": periods})
        no_band, band = out["by_buffer"]
        self.assertAlmostEqual(no_band["traded_per_period_mean"], (0.5 + 0.02 + 0.08) / 3)
        # 0 -> 0.45 (0.45), 0.45 -> 0.47 (0.02), 0.47 -> 0.55 (0.08)
        self.assertAlmostEqual(band["traded_per_period_mean"], (0.45 + 0.02 + 0.08) / 3)
        self.assertIsNone(band["gross_sharpe_annual"])  # zero returns, zero variance

    def test_held_asset_without_return_is_an_error(self):
        periods = [period("d1", {"A": 1.0}, {"A": 0.01}), period("d2", {"A": 1.0}, {"B": 0.01})]
        code, _, err = run_script(SKILL, SCRIPT, {"periods_per_year": 365,
                                                  "turnover_basis": "drifted", "periods": periods})
        self.assertEqual(code, 2)
        self.assertIn("no return", err)

    def test_turnover_basis_is_required(self):
        code, _, err = run_script(SKILL, SCRIPT, {"periods_per_year": 365, "periods": FLIP})
        self.assertEqual(code, 2)
        self.assertIn("turnover_basis", err)


if __name__ == "__main__":
    unittest.main()
