import json
import os
import tempfile
import unittest

from helpers import run_script

SKILL, SCRIPT = "single-product-bars", "bars.py"


def tr(sec, price, size=1.0, side=None):
    row = {"time": f"2025-01-06T00:{sec // 60:02d}:{sec % 60:02d}Z", "price": price, "size": size}
    if side is not None:
        row["side"] = side
    return row


def run_ok(case, payload):
    code, out, err = run_script(SKILL, SCRIPT, payload)
    case.assertEqual(code, 0, err)
    return out


class StandardBars(unittest.TestCase):
    TRADES = [tr(0, 10.0, 2), tr(10, 11.0, 1), tr(20, 9.0, 3), tr(70, 10.0, 1), tr(80, 12.0, 4),
              tr(130, 12.5, 1), tr(140, 12.0, 2)]

    def test_tick_volume_dollar_and_time(self):
        out = run_ok(self, {"trades": self.TRADES, "bars": [
            {"type": "tick", "threshold": 3}, {"type": "volume", "threshold": 5},
            {"type": "dollar", "threshold": 50}, {"type": "time", "seconds": 60}]})
        tick, vol, dol, tim = out["bar_types"]
        b = tick["bars"]
        self.assertEqual([x["ticks"] for x in b], [3, 3])              # 7th trade left unfinished
        self.assertTrue(tick["unfinished_bar_dropped"])
        self.assertEqual((b[0]["open"], b[0]["high"], b[0]["low"], b[0]["close"]), (10, 11, 9, 9))
        self.assertEqual(b[0]["end"], "2025-01-06T00:00:20Z")
        self.assertAlmostEqual(b[0]["vwap"], (20 + 11 + 27) / 6)
        # volume 2+1+3 = 6 >= 5 (overshoot, trades are not split); then 1+4 = 5
        self.assertEqual([x["volume"] for x in vol["bars"]], [6.0, 5.0])
        # dollars 20, 31, 58 -> bar; 10, 58 -> bar; 12.5, 36.5 -> unfinished
        self.assertEqual([x["dollar"] for x in dol["bars"]], [58.0, 58.0])
        # one-minute bars: [0, 60) and [60, 120) close; [120, 180) is unfinished
        self.assertEqual([x["ticks"] for x in tim["bars"]], [3, 2])
        self.assertTrue(tim["unfinished_bar_dropped"])

    def test_tick_rule_and_unsigned_trades(self):
        trades = [tr(0, 10.0), tr(1, 10.0), tr(2, 11.0), tr(3, 11.0), tr(4, 10.0)]
        out = run_ok(self, {"trades": trades, "bars": [{"type": "tick", "threshold": 5}]})
        b = out["bar_types"][0]["bars"][0]
        self.assertEqual(out["settings"]["trade_sign"], "tick_rule")
        self.assertEqual(out["settings"]["unsigned_trades"], 2)       # before the first price change
        self.assertEqual((b["buy_volume"], b["sell_volume"]), (2.0, 1.0))

    def test_session_break_cuts_bars(self):
        out = run_ok(self, {"trades": self.TRADES, "breaks": ["2025-01-06T00:01:00Z"],
                            "bars": [{"type": "tick", "threshold": 3}]})
        b = out["bar_types"][0]["bars"]
        self.assertEqual([x["ticks"] for x in b], [3, 3])
        out = run_ok(self, {"trades": self.TRADES, "breaks": ["2025-01-06T00:00:15Z"],
                            "bars": [{"type": "tick", "threshold": 3}]})
        b = out["bar_types"][0]["bars"]
        self.assertEqual(b[0]["ticks"], 2)
        self.assertTrue(b[0]["closed_by_break"])
        self.assertEqual(b[1]["ticks"], 3)
        # a time bar ending exactly at the break is complete; one cut mid-interval is flagged
        out = run_ok(self, {"trades": self.TRADES, "breaks": ["2025-01-06T00:01:00Z",
                                                              "2025-01-06T00:02:15Z"],
                            "bars": [{"type": "time", "seconds": 60}]})
        b = out["bar_types"][0]["bars"]
        self.assertEqual([x["ticks"] for x in b], [3, 2, 1])   # 00:02:10 alone; 00:02:20 left open
        self.assertEqual([x.get("closed_by_break", False) for x in b], [False, False, True])

    def test_refusals(self):
        bad = [
            {"trades": [tr(5, 10.0), tr(1, 10.0)], "bars": [{"type": "tick", "threshold": 1}]},
            {"trades": [tr(0, 10.0, side="buy"), tr(1, 10.0)], "bars": [{"type": "tick", "threshold": 1}]},
            {"trades": [tr(0, 10.0)], "bars": [{"type": "range", "threshold": 1}]},
            {"trades": [tr(0, 10.0)], "bars": [{"type": "tick", "threshold": 1},
                                               {"type": "tick", "threshold": 2}]},
        ]
        for payload in bad:
            code, _, _ = run_script(SKILL, SCRIPT, payload)
            self.assertEqual(code, 2)


def signed(signs, start=0):
    return [tr(start + i, 100.0, 1.0, "buy" if s > 0 else "sell") for i, s in enumerate(signs)]


class InformationBars(unittest.TestCase):
    def test_tick_imbalance_by_hand(self):
        # Warm-up: 7 buys, 3 sells -> E[b] = 0.4; E[T] = 4 -> threshold 1.6.
        # span 1 -> alpha = 1, so each estimate becomes the last bar's value.
        warm = [1] * 7 + [-1] * 3
        body = [1, 1, -1, -1, 1, -1, 1, 1, 1]
        out = run_ok(self, {"trades": signed(warm + body), "bars": [
            {"type": "tick_imbalance", "initial_expected_ticks": 4, "warmup_ticks": 10, "ewma_span": 1}]})
        res = out["bar_types"][0]
        # bar 1: theta 1, 2 >= 1.6 -> 2 ticks; E[T] = 2, E[b] = 1 -> threshold 2
        # bar 2: theta -1, -2 -> 2 ticks; E[b] = -1 -> threshold 2
        # bar 3: theta 1, 0, 1, 2 -> 4 ticks; then one trade left over
        self.assertEqual([b["ticks"] for b in res["bars"]], [2, 2, 4])
        for got, want in zip([b["threshold"] for b in res["bars"]], [1.6, 2.0, 2.0]):
            self.assertAlmostEqual(got, want)
        self.assertTrue(res["unfinished_bar_dropped"])
        self.assertEqual(res["expected_ticks_path"]["last"], 4)

    def test_tick_runs_by_hand(self):
        # Warm-up: 6 buys, 4 sells -> P[buy] = 0.6; E[T] = 5 -> threshold 5 * 0.6 = 3.
        warm = [1] * 6 + [-1] * 4
        body = [1, -1, 1, -1, 1, -1, -1, -1, 1, 1, 1]
        out = run_ok(self, {"trades": signed(warm + body), "bars": [
            {"type": "tick_runs", "initial_expected_ticks": 5, "warmup_ticks": 10, "ewma_span": 1}]})
        res = out["bar_types"][0]
        # bar 1: buys reach 3 on the 5th trade (runs need not be consecutive) -> 5 ticks
        # bar 2: 3 sells -> 3 ticks; P[buy] = 0, E[T] = 3 -> threshold 3
        # bar 3: 3 buys -> 3 ticks
        self.assertEqual([b["ticks"] for b in res["bars"]], [5, 3, 3])
        for got in [b["threshold"] for b in res["bars"]]:
            self.assertAlmostEqual(got, 3.0)
        self.assertFalse(res["unfinished_bar_dropped"])

    def test_volume_imbalance_uses_signed_volume(self):
        # Warm-up: sizes 1 buys x5, sells of size 1 x5 -> E[b v] = 0 would give a zero
        # threshold; use buys of size 2 instead: E[b v] = (10 - 5) / 10 = 0.5; E[T] = 4 -> 2.
        warm = [tr(i, 100.0, 2.0, "buy") for i in range(5)] + \
               [tr(5 + i, 100.0, 1.0, "sell") for i in range(5)]
        body = [tr(20, 100.0, 1.5, "buy"), tr(21, 100.0, 1.0, "buy"), tr(22, 100.0, 1.0, "sell")]
        out = run_ok(self, {"trades": warm + body, "bars": [
            {"type": "volume_imbalance", "initial_expected_ticks": 4, "warmup_ticks": 10, "ewma_span": 1}]})
        bars = out["bar_types"][0]["bars"]
        self.assertEqual(bars[0]["ticks"], 2)                 # |1.5 + 1.0| = 2.5 >= 2
        self.assertAlmostEqual(bars[0]["threshold"], 2.0)

    def test_runs_warmup_needs_both_sides(self):
        code, _, err = run_script(SKILL, SCRIPT, {"trades": signed([1] * 12), "bars": [
            {"type": "tick_runs", "initial_expected_ticks": 5, "warmup_ticks": 10}]})
        self.assertEqual(code, 2)
        self.assertIn("warm-up", err)


class Diagnostics(unittest.TestCase):
    def test_weekly_counts_and_return_statistics(self):
        # Hourly trades for 5 weeks with alternating prices: hourly bars are perfectly
        # regular (cv 0) and returns alternate in sign (lag-1 autocorrelation near -1).
        trades = []
        for h in range(5 * 7 * 24):
            day, hour = divmod(h, 24)
            t = f"2025-01-{6 + day:02d}T{hour:02d}:30:00Z" if day < 26 else \
                f"2025-02-{day - 25:02d}T{hour:02d}:30:00Z"
            trades.append({"time": t, "price": 100.0 if h % 2 else 101.0, "size": 1.0})
        out = run_ok(self, {"trades": trades, "include_bars": False,
                            "bars": [{"type": "time", "seconds": 3600}]})
        d = out["bar_types"][0]["diagnostics"]
        self.assertNotIn("bars", out["bar_types"][0])
        self.assertEqual(d["bars_per_week"]["mean"], 168)
        self.assertEqual(d["bars_per_week"]["cv"], 0.0)
        self.assertLess(d["returns"]["lag1_autocorrelation"], -0.99)
        r = d["returns"]
        self.assertAlmostEqual(r["jarque_bera"],
                               r["n"] / 6 * (r["skewness"] ** 2 + r["excess_kurtosis"] ** 2 / 4))


class CsvInput(unittest.TestCase):
    def test_csv_matches_json(self):
        trades = StandardBars.TRADES
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.csv")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("ts,px,qty\n")
                for r in trades:
                    fh.write(f"{r['time']},{r['price']},{r['size']}\n")
            spec = [{"type": "tick", "threshold": 3}, {"type": "dollar", "threshold": 50}]
            a = run_ok(self, {"trades": trades, "bars": spec})
            b = run_ok(self, {"trades_csv": {"path": path, "columns": {"time": "ts", "price": "px",
                                                                         "size": "qty"}},
                              "bars": spec})
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
