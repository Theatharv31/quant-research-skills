import math
import unittest

from helpers import run_script

SKILL, SCRIPT = "multi-product-series", "series.py"


def run_ok(case, payload):
    code, out, err = run_script(SKILL, SCRIPT, payload)
    case.assertEqual(code, 0, err)
    return out


def day(d):
    return f"2025-03-{d:02d}T21:00:00Z"


def asset(o, p, v=None, dividend=0.0):
    a = {"open": o, "close": p, "dividend": dividend}
    if v is not None:
        a["volume"] = v
    return a


class EtfTrick(unittest.TestCase):
    def test_hold_with_dividend_costs_and_volume(self):
        bars = [
            {"time": day(3), "assets": {"AAA": asset(9.8, 10.0), "BBB": asset(20.2, 20.0)},
             "weights": {"AAA": 0.5, "BBB": -0.5}},
            {"time": day(4), "assets": {"AAA": asset(10.0, 11.0, 100), "BBB": asset(20.0, 19.0, 50)}},
            {"time": day(5), "assets": {"AAA": asset(11.0, 12.0, 100, dividend=0.5),
                                        "BBB": asset(19.0, 21.0, 50)}},
        ]
        out = run_ok(self, {"etf_trick": {"bars": bars, "cost_per_dollar": {"AAA": 0.001, "BBB": 0.001}}})
        e = out["etf_trick"]
        # h = w K / (o_next * phi * sum|w|): AAA 0.5/10 = 0.05, BBB -0.5/20 = -0.025
        self.assertAlmostEqual(e["bars"][0]["holdings"]["AAA"], 0.05)
        self.assertAlmostEqual(e["bars"][0]["holdings"]["BBB"], -0.025)
        # bar 1 follows a rebalance: delta = close - open -> 1 + 0.05*1 + (-0.025)*(-1) = 1.075
        self.assertAlmostEqual(e["bars"][1]["value"], 1.075)
        # bar 2: delta = close change, AAA pays 0.5 -> 1.075 + 0.05*(1+0.5) - 0.025*2 = 1.1
        self.assertAlmostEqual(e["bars"][2]["value"], 1.1)
        # rebalance cost at bar 0 (book): (0 + |h| o_next) tau = (0.05*10 + 0.025*20) * 0.001
        self.assertAlmostEqual(e["bars"][0]["rebalance_cost"], 0.001)
        self.assertAlmostEqual(e["bars"][2]["value_net_of_costs"], 1.099)
        # one unit of the series at bar 1 trades |h| p: (0.05*11 + 0.025*19) * 0.001
        self.assertAlmostEqual(e["bars"][1]["unit_trade_cost"], 0.001025)
        # volume = min(100 / 0.05, 50 / 0.025) = 2000
        self.assertAlmostEqual(e["bars"][1]["volume"], 2000.0)
        self.assertEqual(e["series"][0], {"time": day(4), "price": e["bars"][1]["value"], "size": 2000.0})

    def test_rebalance_uses_open_to_close_and_both_cost_bases(self):
        bars = [
            {"time": day(3), "assets": {"AAA": asset(9.8, 10.0), "BBB": asset(20.2, 20.0)},
             "weights": {"AAA": 0.5, "BBB": -0.5}},
            {"time": day(4), "assets": {"AAA": asset(10.0, 11.0), "BBB": asset(20.0, 19.0)},
             "weights": {"AAA": 1.0}},
            {"time": day(5), "assets": {"AAA": asset(11.5, 12.0), "BBB": asset(20.5, 21.0)}},
        ]
        out = run_ok(self, {"etf_trick": {"bars": bars, "cost_per_dollar": {"AAA": 0.001, "BBB": 0.001}}})
        e = out["etf_trick"]
        h = 1.075 / 11.5
        self.assertAlmostEqual(e["bars"][1]["holdings"]["AAA"], h)
        self.assertNotIn("BBB", e["bars"][1]["holdings"])
        # bar 2 follows a rebalance: delta = 12.0 - 11.5
        self.assertAlmostEqual(e["bars"][2]["value"], 1.075 + h * 0.5)
        # book: close all old (|h_old| p_t) and open all new (|h_new| o_next)
        self.assertAlmostEqual(e["bars"][1]["rebalance_cost"], 0.001 * (0.05 * 11 + 0.025 * 19 + h * 11.5))
        # turnover only: |h - 0.05| * 11.5 + 0.025 * 20.5
        self.assertAlmostEqual(e["bars"][1]["rebalance_cost_turnover_only"],
                               0.001 * (abs(h - 0.05) * 11.5 + 0.025 * 20.5))

    def test_first_and_last_bar_rules(self):
        a = {"AAA": asset(10, 10)}
        for bars in ([{"time": day(3), "assets": a}, {"time": day(4), "assets": a}],
                     [{"time": day(3), "assets": a, "weights": {"AAA": 1}},
                      {"time": day(4), "assets": a, "weights": {"AAA": 1}}]):
            code, _, _ = run_script(SKILL, SCRIPT, {"etf_trick": {"bars": bars}})
            self.assertEqual(code, 2)


class PcaWeights(unittest.TestCase):
    def test_default_puts_risk_on_smallest_component(self):
        out = run_ok(self, {"pca_weights": {"cov": [[4.0, 0.0], [0.0, 1.0]], "names": ["AAA", "BBB"]}})
        p = out["pca_weights"]
        self.assertAlmostEqual(p["eigenvalues"][0], 4.0)
        self.assertAlmostEqual(p["eigenvalues"][1], 1.0)
        self.assertAlmostEqual(p["weights"]["AAA"], 0.0)
        self.assertAlmostEqual(p["weights"]["BBB"], 1.0)
        self.assertAlmostEqual(p["portfolio_variance"], 1.0)

    def test_risk_split_across_components(self):
        cov = [[2.0, 1.0], [1.0, 2.0]]                   # eigenvalues 3 and 1
        out = run_ok(self, {"pca_weights": {"cov": cov, "risk_distribution": [0.5, 0.5],
                                            "risk_target": 0.2}})
        p = out["pca_weights"]
        self.assertAlmostEqual(p["eigenvalues"][0], 3.0)
        self.assertAlmostEqual(p["eigenvalues"][1], 1.0)
        b1, b2 = 0.2 * math.sqrt(0.5 / 3), 0.2 * math.sqrt(0.5)
        v1, v2 = p["eigenvectors"]
        for name in ("x1", "x2"):
            self.assertAlmostEqual(abs(v1[name]), 1 / math.sqrt(2))
            self.assertAlmostEqual(p["weights"][name], b1 * v1[name] + b2 * v2[name])
        w = [p["weights"]["x1"], p["weights"]["x2"]]
        var = sum(w[i] * cov[i][j] * w[j] for i in range(2) for j in range(2))
        self.assertAlmostEqual(var, 0.04)
        for share in p["risk_share_by_component"]:
            self.assertAlmostEqual(share, 0.5)

    def test_three_assets_match_characteristic_equation(self):
        cov = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]]
        p = run_ok(self, {"pca_weights": {"cov": cov}})["pca_weights"]
        lam = p["eigenvalues"]
        self.assertAlmostEqual(sum(lam), 9.0)              # trace
        det = (4 * (3 * 2 - 0.04) - 1 * (1 * 2 - 0.1) + 0.5 * (0.2 - 1.5))
        self.assertAlmostEqual(lam[0] * lam[1] * lam[2], det)
        self.assertTrue(lam[0] >= lam[1] >= lam[2])

    def test_refuses_bad_risk_distribution(self):
        code, _, _ = run_script(SKILL, SCRIPT, {"pca_weights": {"cov": [[1, 0], [0, 1]],
                                                                "risk_distribution": [0.7, 0.7]}})
        self.assertEqual(code, 2)


class FuturesRoll(unittest.TestCase):
    BARS = [{"time": day(3), "contract": "XYZ-1", "open": 100.0, "close": 101.0},
            {"time": day(4), "contract": "XYZ-1", "open": 101.0, "close": 102.0},
            {"time": day(5), "contract": "XYZ-2", "open": 105.0, "close": 106.0},
            {"time": day(6), "contract": "XYZ-2", "open": 106.0, "close": 107.0}]

    def test_backward_roll(self):
        f = run_ok(self, {"futures_roll": {"bars": self.BARS}})["futures_roll"]
        self.assertEqual(f["rolls"], [{"time": day(5), "from": "XYZ-1", "to": "XYZ-2", "gap": 3.0}])
        # backward roll: earlier prices are shifted by the +3 gap so the last bar matches raw
        self.assertEqual([b["rolled_close"] for b in f["bars"]], [104.0, 105.0, 106.0, 107.0])
        self.assertAlmostEqual(f["bars"][1]["return"], 1 / 101)
        # the roll bar keeps only the new contract's open-to-close move: (106 - 105) / 102
        self.assertAlmostEqual(f["bars"][2]["return"], 1 / 102)
        self.assertAlmostEqual(f["bars"][3]["return"], 1 / 106)
        idx = (1 + 1 / 101) * (1 + 1 / 102) * (1 + 1 / 106)
        self.assertAlmostEqual(f["bars"][3]["price_index"], idx)

    def test_forward_roll_and_negative_prices(self):
        f = run_ok(self, {"futures_roll": {"bars": self.BARS, "match_end": False}})["futures_roll"]
        self.assertEqual([b["rolled_close"] for b in f["bars"]], [101.0, 102.0, 103.0, 104.0])
        bars = [dict(b) for b in self.BARS]
        bars[2]["open"], bars[2]["close"], bars[3]["open"], bars[3]["close"] = 1.0, 1.5, 1.5, 2.0
        f = run_ok(self, {"futures_roll": {"bars": bars}})["futures_roll"]
        self.assertGreater(f["non_positive_rolled_prices"], 0)   # gap -101: 100 - 101 < 0


if __name__ == "__main__":
    unittest.main()
