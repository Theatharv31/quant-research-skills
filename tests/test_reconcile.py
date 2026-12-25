import unittest

from helpers import run_script

SKILL, SCRIPT = "live-vs-backtest", "reconcile.py"


def decision(did, side, price, qty, signal=None, pnl=None, asset="AAA", t="2025-01-01T00:00:00Z"):
    d = {"id": did, "asset": asset, "side": side, "time": t, "price": price, "qty": qty}
    if signal is not None:
        d["signal"] = signal
    if pnl is not None:
        d["pnl"] = pnl
    return d


def fill(did, side, price, qty, t="2025-01-01T00:00:02Z", asset="AAA", fee=0.0):
    return {"decision_id": did, "asset": asset, "side": side, "time": t,
            "price": price, "qty": qty, "fee": fee}


class Reconcile(unittest.TestCase):
    def test_slippage_vwap_delay_and_fill_ratio_by_hand(self):
        decisions = [decision("b1", "buy", 100.0, 2.0, pnl=5.0),
                     decision("s1", "sell", 50.0, 4.0, pnl=3.0),
                     decision("m1", "buy", 10.0, 1.0, pnl=7.0)]
        fills = [fill("b1", "buy", 101.0, 1.0, t="2025-01-01T00:00:03Z", fee=0.1),
                 fill("b1", "buy", 103.0, 1.0, t="2025-01-01T00:00:01Z", fee=0.1),
                 fill("s1", "sell", 49.5, 2.0, fee=0.05),
                 fill("zz", "buy", 1.0, 1.0),                    # unknown decision
                 fill("s1", "buy", 50.0, 1.0)]                   # wrong side
        code, out, err = run_script(SKILL, SCRIPT, {"decisions": decisions, "fills": fills})
        self.assertEqual(code, 0, err)
        per = {r["id"]: r for r in out["per_decision"]}
        # b1: VWAP 102 vs 100 on a buy = +200 bp; cost 0.02 * 100 * 2 = 4
        self.assertAlmostEqual(per["b1"]["slippage_bps"], 200.0)
        self.assertAlmostEqual(per["b1"]["slippage_cost"], 4.0)
        self.assertAlmostEqual(per["b1"]["delay_seconds"], 1.0)
        self.assertAlmostEqual(per["b1"]["fill_ratio"], 1.0)
        # s1: sold at 49.5 vs 50 = +100 bp cost; half filled
        self.assertAlmostEqual(per["s1"]["slippage_bps"], 100.0)
        self.assertAlmostEqual(per["s1"]["fill_ratio"], 0.5)
        self.assertAlmostEqual(out["slippage_cost_total"], 4.0 + 0.01 * 50 * 2)
        self.assertAlmostEqual(out["slippage_bps_notional_weighted"],
                               (200 * 200 + 100 * 100) / 300)
        self.assertEqual(out["missed"], {"count": 1, "ids": ["m1"], "backtest_pnl_of_missed": 7.0})
        self.assertEqual([u["decision_id"] for u in out["unmatched_fills"]], ["zz"])
        self.assertEqual(len(out["mismatched_fills"]), 1)
        self.assertAlmostEqual(out["fees_total"], 0.25)

    def test_signal_buckets(self):
        decisions = [decision(f"d{i}", "buy", 100.0, 1.0, signal=float(i)) for i in range(6)]
        fills = [fill(f"d{i}", "buy", 100.0 + i, 1.0) for i in range(4)]   # d4, d5 missed
        code, out, err = run_script(SKILL, SCRIPT, {"n_buckets": 3, "decisions": decisions,
                                                    "fills": fills})
        self.assertEqual(code, 0, err)
        b = out["by_signal_bucket"]
        self.assertEqual([x["decisions"] for x in b], [2, 2, 2])
        self.assertEqual([x["missed"] for x in b], [0, 0, 2])
        self.assertAlmostEqual(b[0]["mean_slippage_bps"], 50.0)    # 0 and 100 bp
        self.assertAlmostEqual(b[1]["mean_slippage_bps"], 250.0)   # 200 and 300 bp
        self.assertIsNone(b[2]["mean_slippage_bps"])

    def test_signal_on_all_or_none(self):
        decisions = [decision("a", "buy", 1.0, 1.0, signal=1.0), decision("b", "buy", 1.0, 1.0)]
        code, _, err = run_script(SKILL, SCRIPT, {"decisions": decisions, "fills": []})
        self.assertEqual(code, 2)
        self.assertIn("signal", err)

    def test_missed_pnl_unknown_when_not_given(self):
        code, out, err = run_script(SKILL, SCRIPT, {
            "decisions": [decision("a", "buy", 1.0, 1.0)], "fills": []})
        self.assertEqual(code, 0, err)
        self.assertIsNone(out["missed"]["backtest_pnl_of_missed"])


if __name__ == "__main__":
    unittest.main()
