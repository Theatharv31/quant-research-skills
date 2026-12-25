import unittest

from helpers import run_script

SKILL, SCRIPT = "universe-and-data-audit", "audit.py"

LISTINGS = {
    "AAA": {"listed": "2023-01-01T00:00:00Z", "delisted": None},
    "BBB": {"listed": "2023-01-01T00:00:00Z", "delisted": "2024-06-01T00:00:00Z"},
    "CCC": {"listed": "2024-03-01T00:00:00Z", "delisted": None},
    "OLD": {"listed": "2020-01-01T00:00:00Z", "delisted": "2023-06-01T00:00:00Z"},
}


def trade(tid, asset, t0, t1, pnl):
    return {"id": tid, "asset": asset, "entry_time": t0, "exit_time": t1, "pnl": pnl}


class Universe(unittest.TestCase):
    def test_windows_unknowns_and_alive_share(self):
        trades = [
            trade("a", "AAA", "2024-02-01T00:00:00Z", "2024-02-02T00:00:00Z", 10.0),
            trade("b", "BBB", "2024-05-31T00:00:00Z", "2024-06-02T00:00:00Z", -4.0),
            trade("c", "CCC", "2024-02-28T00:00:00Z", "2024-03-02T00:00:00Z", 3.0),
            trade("d", "DDD", "2024-04-01T00:00:00Z", "2024-04-02T00:00:00Z", 1.0),
        ]
        code, out, err = run_script(SKILL, SCRIPT, {"universe": {
            "sample_start": "2024-01-01T00:00:00Z", "sample_end": "2024-12-31T00:00:00Z",
            "listings": LISTINGS, "trades": trades}})
        self.assertEqual(code, 0, err)
        u = out["universe"]
        self.assertEqual(u["assets_in_sample"], 3)  # OLD delisted before the sample
        self.assertEqual(u["assets_delisted_during_sample"], ["BBB"])
        self.assertEqual(u["assets_delisted_and_traded"], ["BBB"])
        self.assertAlmostEqual(u["share_of_assets_alive_at_end"], 2 / 3)
        self.assertEqual(u["trades_outside_tradeable_window"], [
            {"id": "b", "asset": "BBB", "problems": ["exit_after_delisting"]},
            {"id": "c", "asset": "CCC", "problems": ["entry_before_listing"]}])
        self.assertEqual(u["trades_on_unknown_assets"], [{"id": "d", "asset": "DDD"}])
        self.assertAlmostEqual(u["pnl_total"], 10.0)
        self.assertAlmostEqual(u["pnl_from_assets_alive_at_end"], 13.0)
        self.assertEqual(u["flags"], [])

    def test_no_delistings_is_flagged(self):
        listings = {"AAA": LISTINGS["AAA"], "CCC": LISTINGS["CCC"]}
        code, out, err = run_script(SKILL, SCRIPT, {"universe": {
            "sample_start": "2024-04-01T00:00:00Z", "sample_end": "2024-12-31T00:00:00Z",
            "listings": listings,
            "trades": [trade("a", "AAA", "2024-05-01T00:00:00Z", "2024-05-02T00:00:00Z", 1.0)]}})
        self.assertEqual(code, 0, err)
        self.assertEqual(len(out["universe"]["flags"]), 1)
        self.assertIn("point-in-time", out["universe"]["flags"][0])


def bar(h, c, v=100.0, minute=0, o=None, hi=None, lo=None):
    o = c if o is None else o
    return {"time": f"2025-01-01T{h:02d}:{minute:02d}:00Z", "open": o,
            "high": max(o, c) if hi is None else hi, "low": min(o, c) if lo is None else lo,
            "close": c, "volume": v}


class Bars(unittest.TestCase):
    def test_every_defect_is_found(self):
        closes = [100, 101, 100.5, 101.2, 100.8, 101.1, 100.9, 101.3, 101.0, 100.7, 101.4, 101.2]
        series = [bar(h, c) for h, c in enumerate(closes)]           # 00:00 .. 11:00
        series[5] = bar(5, 101.1, v=0.0)                              # zero volume
        series += [bar(h, 102.0) for h in range(12, 18)]             # 12:00 .. 17:00 stale run of 6
        series.append(bar(19, 150.0))                                 # 18:00 missing; 19:00 spike
        series += [bar(h, 101.0 + 0.1 * (h % 2)) for h in range(20, 24)]
        series.append(bar(3, 101.2))                                  # duplicate 03:00
        series.append(bar(7, 101.3, minute=30))                       # off grid
        series.append(bar(8, 101.0, hi=100.0))                        # high below close
        code, out, err = run_script(SKILL, SCRIPT, {"bars": {
            "bar_seconds": 3600, "stale_run": 6, "outlier_mad_k": 10, "series": {"AAA": series}}})
        self.assertEqual(code, 0, err)
        s = out["bars"]["AAA"]
        self.assertEqual(s["bars_expected"], 24)
        self.assertEqual(s["bars_present"], 23)
        self.assertEqual(s["missing"], {"count": 1, "first": ["2025-01-01T18:00:00Z"]})
        self.assertEqual(s["duplicates"]["first"], ["2025-01-01T03:00:00Z",
                                                    "2025-01-01T08:00:00Z"])
        self.assertEqual(s["off_grid"]["first"], ["2025-01-01T07:30:00Z"])
        self.assertEqual(s["ohlc_inconsistent"]["first"], ["2025-01-01T08:00:00Z"])
        self.assertEqual(s["zero_volume"]["first"], ["2025-01-01T05:00:00Z"])
        self.assertEqual(s["stale_runs"], [{"from": "2025-01-01T12:00:00Z", "bars": 6}])
        # 19:00 -> 20:00 drops from 150 to 101 (the 18:00 gap blocks 17:00 -> 19:00).
        self.assertEqual([o["time"] for o in s["return_outliers"]], ["2025-01-01T20:00:00Z"])

    def test_session_calendar(self):
        # Weekday sessions, 2025-01-09 a holiday. Saturday 11th is not a session,
        # Tuesday 14th is missing. Weekends and holidays must not count as gaps.
        def day(d, c):
            return {"time": f"2025-01-{d:02d}T14:30:00Z", "open": c, "high": c, "low": c,
                    "close": c, "volume": 1.0}
        cal = [f"2025-01-{d:02d}T14:30:00Z" for d in (6, 7, 8, 10, 13, 14, 15, 16, 17)]
        closes = {6: 100, 7: 101, 8: 101, 10: 101, 11: 99, 13: 101, 15: 102, 16: 103, 17: 104}
        series = [day(d, c) for d, c in closes.items()]
        code, out, err = run_script(SKILL, SCRIPT, {"bars": {
            "calendar": cal, "stale_run": 4, "series": {"AAA": series}}})
        self.assertEqual(code, 0, err)
        s = out["bars"]["AAA"]
        self.assertEqual((s["bars_expected"], s["bars_present"]), (9, 8))
        self.assertEqual(s["missing"], {"count": 1, "first": ["2025-01-14T14:30:00Z"]})
        self.assertEqual(s["off_grid"]["first"], ["2025-01-11T14:30:00Z"])
        # Thu 7th .. Mon 13th are consecutive sessions across the holiday and the weekend.
        self.assertEqual(s["stale_runs"], [{"from": "2025-01-07T14:30:00Z", "bars": 4}])
        # The same data on a 24/7 daily grid reports the holiday and the weekend as gaps.
        code, out, err = run_script(SKILL, SCRIPT, {"bars": {
            "bar_seconds": 86400, "anchor": "2025-01-06T14:30:00Z", "series": {"AAA": series}}})
        self.assertEqual(code, 0, err)
        self.assertEqual(out["bars"]["AAA"]["missing"]["count"], 3)

    def test_grid_and_calendar_are_exclusive(self):
        for sec in ({"bar_seconds": 60, "calendar": ["2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z"]},
                    {"series": {"AAA": []}},
                    {"calendar": ["2025-01-02T00:00:00Z", "2025-01-01T00:00:00Z"],
                     "series": {"AAA": []}}):
            code, _, err = run_script(SKILL, SCRIPT, {"bars": sec})
            self.assertEqual(code, 2)
            self.assertIn("calendar", err)

    def test_bad_bar_size(self):
        code, _, err = run_script(SKILL, SCRIPT, {"bars": {"bar_seconds": 0, "series": {}}})
        self.assertEqual(code, 2)
        self.assertIn("bar_seconds", err)


if __name__ == "__main__":
    unittest.main()
