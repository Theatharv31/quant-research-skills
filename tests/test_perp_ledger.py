import unittest

from helpers import run_script

SKILL, SCRIPT = "perp-pnl-ledger", "perp_ledger.py"


def position(side="long", t0="2025-01-01T07:00:00Z", t1="2025-01-01T17:00:00Z"):
    return {"id": "p", "asset": "AAA", "side": side, "qty": 1, "entry_time": t0,
            "entry_price": 100000, "exit_time": t1, "exit_price": 101000,
            "entry_fee_bps": 4.5, "exit_fee_bps": 4.5}


FUNDING = {"AAA": [{"time": "2025-01-01T08:00:00Z", "rate": 0.0001, "mark_price": 100000},
                   {"time": "2025-01-01T16:00:00Z", "rate": 0.0001, "mark_price": 100000}]}


def payload(positions, funding=FUNDING, boundary="start_inclusive", **extra):
    return {"funding_interval_seconds": 28800, "funding_boundary": boundary,
            "positions": positions, "funding": funding, **extra}


class PerpLedger(unittest.TestCase):
    def run_ok(self, p):
        code, out, err = run_script(SKILL, SCRIPT, p)
        self.assertEqual(code, 0, err)
        return out

    def test_long_pays_positive_funding(self):
        pos = self.run_ok(payload([position("long")]))["positions"][0]
        self.assertAlmostEqual(pos["price_pnl"], 1000.0)
        self.assertAlmostEqual(pos["fees"], 45.0 + 45.45)
        self.assertEqual(pos["funding_events"], 2)
        self.assertAlmostEqual(pos["funding"], -20.0)
        self.assertAlmostEqual(pos["net_pnl"], 1000 - 90.45 - 20)

    def test_short_receives_positive_funding(self):
        pos = self.run_ok(payload([position("short")]))["positions"][0]
        self.assertAlmostEqual(pos["price_pnl"], -1000.0)
        self.assertAlmostEqual(pos["funding"], 20.0)

    def test_missing_funding_is_unknown_not_zero(self):
        out = self.run_ok(payload([position()], funding={"AAA": FUNDING["AAA"][:1]}))
        pos = out["positions"][0]
        self.assertIsNone(pos["funding"])
        self.assertIsNone(pos["net_pnl"])
        self.assertEqual(pos["missing_funding_times"], ["2025-01-01T16:00:00Z"])
        self.assertAlmostEqual(pos["net_before_funding"], 1000 - 90.45)
        self.assertIsNone(out["totals"]["net_pnl"])

    def test_boundary_rule_changes_which_payments_apply(self):
        p = position(t0="2025-01-01T08:00:00Z", t1="2025-01-01T16:00:00Z")
        start = self.run_ok(payload([p], boundary="start_inclusive"))["positions"][0]
        end = self.run_ok(payload([p], boundary="end_inclusive"))["positions"][0]
        self.assertEqual(start["funding_events"], 1)
        self.assertEqual(end["funding_events"], 1)
        self.assertAlmostEqual(start["funding"], -10.0)
        self.assertAlmostEqual(end["funding"], -10.0)
        # Exactly at 08:00 counts only for start_inclusive; 16:00 only for end_inclusive.
        only_08 = {"AAA": FUNDING["AAA"][:1]}
        self.assertIsNotNone(self.run_ok(payload([p], only_08, "start_inclusive"))["positions"][0]["funding"])
        self.assertIsNone(self.run_ok(payload([p], only_08, "end_inclusive"))["positions"][0]["funding"])

    def test_hourly_grid_with_nanosecond_epochs(self):
        base = 1735689600 * 10**9  # 2025-01-01T00:00:00Z in ns
        hour = 3600 * 10**9
        p = position(t0={"epoch": base + 30 * 60 * 10**9, "unit": "ns"},
                     t1={"epoch": base + 3 * hour + 30 * 60 * 10**9, "unit": "ns"})
        funding = {"AAA": [{"time": {"epoch": base + k * hour, "unit": "ns"},
                            "rate": 0.00001, "mark_price": 100000} for k in (1, 2, 3)]}
        out = self.run_ok({"funding_interval_seconds": 3600, "funding_boundary": "start_inclusive",
                           "positions": [p], "funding": funding})
        self.assertEqual(out["positions"][0]["funding_events"], 3)
        self.assertAlmostEqual(out["positions"][0]["funding"], -3.0)

    def test_boundary_is_required(self):
        code, _, err = run_script(SKILL, SCRIPT, payload([position()], boundary=None))
        self.assertEqual(code, 2)
        self.assertIn("funding_boundary", err)

    def test_off_grid_funding_time_is_rejected(self):
        bad = {"AAA": [{"time": "2025-01-01T08:30:00Z", "rate": 0.0001, "mark_price": 1}]}
        code, _, err = run_script(SKILL, SCRIPT, payload([position()], funding=bad))
        self.assertEqual(code, 2)
        self.assertIn("not on the funding grid", err)


SWITCH = {"AAA": [{"from": "2025-01-01T16:00:00Z", "interval_seconds": 3600}]}
SWITCH_FUNDING = {"AAA": [{"time": "2025-01-01T08:00:00Z", "rate": 0.0001, "mark_price": 100000}]
                  + [{"time": f"2025-01-01T{h}:00:00Z", "rate": 0.00002, "mark_price": 100000}
                     for h in (16, 17, 18, 19)]}


class FundingSchedule(unittest.TestCase):
    def run_ok(self, p):
        code, out, err = run_script(SKILL, SCRIPT, p)
        self.assertEqual(code, 0, err)
        return out

    def test_switch_from_8h_to_hourly(self):
        p = position(t1="2025-01-01T19:30:00Z")
        out = self.run_ok(payload([p], funding=SWITCH_FUNDING, funding_schedule=SWITCH))
        pos = out["positions"][0]
        # 08:00 on the 8h grid, then 16:00, 17:00, 18:00, 19:00 on the hourly grid.
        self.assertEqual(pos["funding_events"], 5)
        self.assertAlmostEqual(pos["funding"], -(10.0 + 4 * 2.0))
        self.assertEqual(out["observed_intervals"]["AAA"], [
            {"from": "2025-01-01T08:00:00Z", "to": "2025-01-01T16:00:00Z",
             "interval_seconds": 28800, "gaps": 1},
            {"from": "2025-01-01T16:00:00Z", "to": "2025-01-01T19:00:00Z",
             "interval_seconds": 3600, "gaps": 3}])
        self.assertEqual(out["settings"]["funding_schedule"]["AAA"][0]["anchor"],
                         "2025-01-01T16:00:00Z")

    def test_undeclared_switch_is_an_error_not_a_silent_skip(self):
        code, _, err = run_script(SKILL, SCRIPT, payload(
            [position(t1="2025-01-01T19:30:00Z")], funding=SWITCH_FUNDING))
        self.assertEqual(code, 2)
        self.assertIn("funding_schedule", err)

    def test_missing_hourly_print_is_reported(self):
        records = [r for r in SWITCH_FUNDING["AAA"] if r["time"] != "2025-01-01T18:00:00Z"]
        out = self.run_ok(payload([position(t1="2025-01-01T19:30:00Z")],
                                  funding={"AAA": records}, funding_schedule=SWITCH))
        pos = out["positions"][0]
        self.assertIsNone(pos["funding"])
        self.assertEqual(pos["missing_funding_times"], ["2025-01-01T18:00:00Z"])

    def test_other_assets_keep_the_default_grid(self):
        other = {**position(), "id": "e", "asset": "BBB"}
        funding = {**SWITCH_FUNDING, "BBB": FUNDING["AAA"]}
        out = self.run_ok(payload([other], funding=funding, funding_schedule=SWITCH))
        self.assertEqual(out["positions"][0]["funding_events"], 2)

    def test_segments_must_be_in_order(self):
        bad = {"AAA": [{"from": "2025-01-02T00:00:00Z", "interval_seconds": 3600},
                       {"from": "2025-01-01T00:00:00Z", "interval_seconds": 14400}]}
        code, _, err = run_script(SKILL, SCRIPT, payload([position()], funding_schedule=bad))
        self.assertEqual(code, 2)
        self.assertIn("later than the previous segment", err)


if __name__ == "__main__":
    unittest.main()
