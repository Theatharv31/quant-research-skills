import unittest

from helpers import run_script

SKILL, SCRIPT = "bar-sampling-methods", "sampling.py"


def series(values):
    return [{"time": f"2025-01-06T{i // 60:02d}:{i % 60:02d}:00Z", "value": v}
            for i, v in enumerate(values)]


def run_ok(case, payload):
    code, out, err = run_script(SKILL, SCRIPT, payload)
    case.assertEqual(code, 0, err)
    return out


class Cusum(unittest.TestCase):
    def test_symmetric_filter_by_hand(self):
        # changes: +0.5 +0.7 -0.2 -0.7 -0.8 -0.1 +1.2, h = 1
        # S+ reaches 1.2 at i=2 (up); S- reaches -1.7 at i=5 (down); S+ reaches 1.2 at i=7 (up)
        values = [0, 0.5, 1.2, 1.0, 0.3, -0.5, -0.6, 0.6]
        c = run_ok(self, {"series": series(values), "transform": "none",
                          "cusum": {"threshold": 1.0}})["cusum"]
        self.assertEqual([(e["index"], e["direction"]) for e in c["events"]],
                         [(2, "up"), (5, "down"), (7, "up")])
        self.assertEqual((c["up"], c["down"], c["changes_eligible"]), (2, 1, 7))
        self.assertEqual(c["observations_between_events"], {"min": 2, "median": 2.5, "max": 3})

    def test_threshold_is_strict(self):
        c = run_ok(self, {"series": series([0.0, 1.0, 1.0]), "transform": "none",
                          "cusum": {"threshold": 1.0}})["cusum"]
        self.assertEqual(c["count"], 0)

    def test_volatility_scaled_threshold_uses_past_changes_only(self):
        # warm-up span 2: changes +0.1, -0.1 -> mean square 0.01 -> h = 2 * 0.1 = 0.2 at i=3.
        # i=3: change +0.3 > 0.2 -> up. The mean square then becomes (1/3)*0.01 + (2/3)*0.09,
        # so h at i=4 is 2*sqrt(0.0633...) = 0.503 and the change +0.4 does not trigger.
        values = [0.0, 0.1, 0.0, 0.3, 0.7]
        c = run_ok(self, {"series": series(values), "transform": "none",
                          "cusum": {"threshold_vol_multiple": 2.0, "vol_span": 2}})["cusum"]
        self.assertEqual([e["index"] for e in c["events"]], [3])
        self.assertEqual(c["changes_eligible"], 2)

    def test_grid_and_log_transform(self):
        prices = [100, 101, 103, 99, 98, 104]
        out = run_ok(self, {"series": series(prices), "transform": "log",
                            "cusum_grid": [0.01, 0.05, 0.5]})
        counts = [row["count"] for row in out["cusum_grid"]]
        self.assertEqual(counts, sorted(counts, reverse=True))
        self.assertEqual(counts[-1], 0)


class Downsample(unittest.TestCase):
    def test_linspace_and_seeded_uniform(self):
        s = series(list(range(1, 11)))
        d = run_ok(self, {"series": s, "transform": "none",
                          "downsample": {"method": "linspace", "step": 3}})["downsample"]
        self.assertEqual(d["times"], [s[i]["time"] for i in (0, 3, 6, 9)])
        u1 = run_ok(self, {"series": s, "transform": "none",
                           "downsample": {"method": "uniform", "n": 4, "seed": 7}})["downsample"]
        u2 = run_ok(self, {"series": s, "transform": "none",
                           "downsample": {"method": "uniform", "n": 4, "seed": 7}})["downsample"]
        self.assertEqual(u1, u2)
        self.assertEqual(u1["times"], sorted(u1["times"]))
        self.assertEqual(len(set(u1["times"])), 4)


class Inputs(unittest.TestCase):
    def test_bars_input_uses_end_time_and_field(self):
        bars = [{"end": f"2025-01-06T00:0{i}:00Z", "close": c, "vwap": c}
                for i, c in enumerate([100.0, 101.0, 99.0, 102.0])]
        out = run_ok(self, {"bars": bars, "field": "close", "transform": "log",
                            "cusum": {"threshold": 0.015}})
        self.assertEqual([e["time"] for e in out["cusum"]["events"]],
                         ["2025-01-06T00:02:00Z", "2025-01-06T00:03:00Z"])

    def test_refusals(self):
        for payload in ({"series": series([1, 2, 3]), "cusum": {"threshold": 1}},       # no transform
                        {"series": series([1, 2, 3]), "transform": "none"},              # no method
                        {"series": series([1, 2, 3]), "transform": "none",
                         "downsample": {"method": "uniform", "n": 2}},                   # no seed
                        {"series": series([1, -2, 3]), "transform": "log",
                         "cusum": {"threshold": 1}}):
            code, _, _ = run_script(SKILL, SCRIPT, payload)
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
