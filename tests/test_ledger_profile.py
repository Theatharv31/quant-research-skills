import unittest

from helpers import run_script

SKILL, SCRIPT = "trade-ledger-profile", "ledger_profile.py"


def t(tid, asset, side, a, b, pnl, reason="signal"):
    return {"id": tid, "strategy": "s1", "asset": asset, "side": side,
            "entry_time": a, "exit_time": b, "pnl": pnl, "exit_reason": reason}


TRADES = [
    t("t1", "ETH", "long", "2025-01-01T00:00:00Z", "2025-01-01T04:00:00Z", 1.0, "stop"),
    t("t2", "ETH", "long", "2025-01-01T02:00:00Z", "2025-01-01T14:00:00Z", -2.0, "stop"),
    t("t3", "BTC", "short", "2025-01-02T00:00:00Z", "2025-01-05T00:00:00Z", 10.0, "target"),
    t("t4", "BTC", "short", "2025-01-05T00:00:00Z", "2025-01-06T01:00:00Z", 3.0, "time"),
]


class LedgerProfile(unittest.TestCase):
    def setUp(self):
        code, out, err = run_script(SKILL, SCRIPT, {"horizon_edges_hours": [6, 24, 72],
                                                    "stated_horizon_hours": [6, 72],
                                                    "trades": TRADES})
        self.assertEqual(code, 0, err)
        self.out = out

    def test_horizon_buckets(self):
        b = self.out["horizon"]["buckets"]
        self.assertEqual(b["<=6h"], {"count": 1, "pnl": 1.0})
        self.assertEqual(b["(6,24]h"], {"count": 1, "pnl": -2.0})
        self.assertEqual(b["(24,72]h"], {"count": 2, "pnl": 13.0})
        self.assertEqual(b[">72h"], {"count": 0, "pnl": 0})
        self.assertEqual(self.out["horizon"]["outside_stated_horizon"]["ids"], ["t1"])

    def test_overlap_and_touching_trades(self):
        pairs = self.out["overlaps"]["pairs"]
        self.assertEqual(len(pairs), 1)
        self.assertEqual((pairs[0]["first"], pairs[0]["second"]), ("t1", "t2"))
        self.assertEqual(self.out["max_concurrent_trades"], 2)

    def test_concentration(self):
        c = self.out["concentration"]
        self.assertAlmostEqual(c["total_pnl"], 12.0)
        self.assertEqual(c["best_trade"]["id"], "t3")
        self.assertAlmostEqual(c["total_without_best_trade"], 2.0)
        self.assertEqual(c["best_exit_day"]["day"], "2025-01-05")
        self.assertAlmostEqual(c["total_without_best_day"], 2.0)

    def test_exit_reasons_and_sides(self):
        self.assertEqual(self.out["exit_reasons"]["stop"], {"count": 2, "pnl": -1.0})
        self.assertEqual(self.out["by_side"]["short"]["count"], 2)
        self.assertAlmostEqual(self.out["by_side"]["long"]["win_rate"], 0.5)

    def test_capacity_per_asset_side(self):
        code, out, err = run_script(SKILL, SCRIPT, {"trades": TRADES,
                                                    "capacity": {"max_per_asset_side": 1}})
        self.assertEqual(code, 0, err)
        cap = out["capacity"]
        # t2 enters while t1 (same ETH long) is open; t4 enters exactly when t3 exits.
        self.assertEqual(cap["skipped"], [{"id": "t2", "reason": "asset_side_full", "pnl": -2.0}])
        self.assertEqual(cap["admitted"], 3)
        self.assertAlmostEqual(cap["pnl_all_trades"], 12.0)
        self.assertAlmostEqual(cap["pnl_admitted"], 14.0)

    def test_capacity_total_limit(self):
        code, out, err = run_script(SKILL, SCRIPT, {"trades": TRADES, "capacity": {"max_total": 1}})
        self.assertEqual(code, 0, err)
        self.assertEqual([s["reason"] for s in out["capacity"]["skipped"]], ["total_full"])

    def test_capacity_needs_a_limit(self):
        code, _, err = run_script(SKILL, SCRIPT, {"trades": TRADES, "capacity": {}})
        self.assertEqual(code, 2)
        self.assertIn("max_per_asset_side", err)

    def test_exit_before_entry_is_rejected(self):
        bad = [t("x", "ETH", "long", "2025-01-02T00:00:00Z", "2025-01-01T00:00:00Z", 0.0)]
        code, _, err = run_script(SKILL, SCRIPT, {"trades": bad})
        self.assertEqual(code, 2)
        self.assertIn("after entry_time", err)


if __name__ == "__main__":
    unittest.main()
