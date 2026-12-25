import unittest

from helpers import run_script

SKILL, SCRIPT = "point-in-time-audit", "pit_check.py"


def avail(inputs, decision="2025-01-01T10:00:00Z", **extra):
    return {"availability": {"decision_time": decision, "inputs": inputs, **extra}}


class Availability(unittest.TestCase):
    def status(self, payload):
        code, out, err = run_script(SKILL, SCRIPT, payload)
        self.assertEqual(code, 0, err)
        return {r["name"]: r for r in out["availability"]["inputs"]}

    def test_all_clocks_before_decision_is_available(self):
        r = self.status(avail([{"name": "x", "event_time": "2025-01-01T08:00:00Z",
                                "published_time": "2025-01-01T08:05:00Z",
                                "ingested_time": "2025-01-01T08:06:00Z"}]))["x"]
        self.assertEqual(r["status"], "available")
        self.assertEqual(r["latest_known_clock"], "ingested")
        self.assertEqual(r["margin_seconds"], 6840.0)  # 08:06 -> 10:00

    def test_forming_bar_is_late(self):
        # A 4h bar opened at 08:00 closes at 12:00, after a 10:00 decision.
        r = self.status(avail([{"name": "bar4h", "bar_open": "2025-01-01T08:00:00Z",
                                "bar_seconds": 14400}]))["bar4h"]
        self.assertEqual(r["status"], "late")
        self.assertEqual(r["margin_seconds"], -7200.0)

    def test_missing_publication_clock_is_unverified_not_available(self):
        r = self.status(avail([{"name": "oi", "event_time": "2025-01-01T09:00:00Z"}]))["oi"]
        self.assertEqual(r["status"], "unverified")
        self.assertEqual(r["missing_clocks"], ["published", "ingested"])

    def test_no_clocks_is_unknown(self):
        r = self.status(avail([{"name": "z", "event_time": None}]))["z"]
        self.assertEqual(r["status"], "unknown")

    def test_tie_is_flagged_by_default_and_follows_policy(self):
        item = [{"name": "t", "event_time": "2025-01-01T10:00:00Z",
                 "published_time": "2025-01-01T10:00:00Z",
                 "ingested_time": "2025-01-01T10:00:00Z"}]
        self.assertEqual(self.status(avail(item))["t"]["status"], "tie")
        self.assertEqual(self.status(avail(item, tie_policy="unavailable"))["t"]["status"], "late")
        self.assertEqual(self.status(avail(item, tie_policy="available"))["t"]["status"], "available")

    def test_epoch_units_and_offsets_agree(self):
        # 2025-01-01T09:00:00Z == 1735722000 s; 11:00+02:00 == 09:00Z
        r = self.status(avail([
            {"name": "ms", "event_time": {"epoch": 1735722000000, "unit": "ms"},
             "published_time": "2025-01-01T11:00:00+02:00",
             "ingested_time": {"epoch": 1735722000, "unit": "s"}}]))["ms"]
        self.assertEqual(r["status"], "available")
        self.assertEqual(r["margin_seconds"], 3600.0)

    def test_naive_timestamp_is_rejected(self):
        code, _, err = run_script(SKILL, SCRIPT, avail(
            [{"name": "x", "event_time": "2025-01-01 08:00:00"}]))
        self.assertEqual(code, 2)
        self.assertIn("no UTC offset", err)

    def test_float_epoch_is_rejected(self):
        code, _, err = run_script(SKILL, SCRIPT, avail(
            [{"name": "x", "event_time": {"epoch": 1.7e12, "unit": "ms"}}]))
        self.assertEqual(code, 2)
        self.assertIn("integer", err)

    def test_published_before_event_is_rejected(self):
        code, _, err = run_script(SKILL, SCRIPT, avail(
            [{"name": "x", "event_time": "2025-01-01T08:00:00Z",
              "published_time": "2025-01-01T07:00:00Z"}]))
        self.assertEqual(code, 2)
        self.assertIn("before", err)


class Purge(unittest.TestCase):
    def test_purge_and_embargo(self):
        day = lambda d, h=0: f"2025-01-{d:02d}T{h:02d}:00:00Z"
        payload = {"purge": {"test_start": day(10), "test_end": day(20), "embargo_seconds": 86400,
                             "samples": [
                                 {"id": "A", "label_start": day(1), "label_end": day(3)},
                                 {"id": "B", "label_start": day(8), "label_end": day(11)},
                                 {"id": "C", "label_start": day(12), "label_end": day(15)},
                                 {"id": "D", "label_start": day(20, 12), "label_end": day(22)},
                                 {"id": "E", "label_start": day(25), "label_end": day(26)},
                                 {"id": "F", "label_start": day(19), "label_end": day(21)},
                             ]}}
        code, out, err = run_script(SKILL, SCRIPT, payload)
        self.assertEqual(code, 0, err)
        p = out["purge"]
        self.assertEqual(p["test_samples"], ["C"])
        self.assertEqual(p["purged"], ["B", "F"])
        self.assertEqual(p["embargoed"], ["D"])
        self.assertEqual(p["train_keep"], ["A", "E"])


if __name__ == "__main__":
    unittest.main()
