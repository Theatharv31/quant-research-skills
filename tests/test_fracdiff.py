import math
import unittest

from helpers import run_script

SKILL, SCRIPT = "stationary-features", "fracdiff.py"


def normals(n, seed):
    """Deterministic standard normals (64-bit LCG + Box-Muller), so reference values can be pinned."""
    state, out = seed, []
    while len(out) < n:
        state = (6364136223846793005 * state + 1442695040888963407) % 2**64
        u1 = ((state >> 11) + 1) / 2**53
        state = (6364136223846793005 * state + 1442695040888963407) % 2**64
        u2 = (state >> 11) / 2**53
        out.append(math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2))
    return out


def walk(n, seed, step=0.01, start=100.0):
    x, out = math.log(start), []
    for e in normals(n, seed):
        x += step * e
        out.append(math.exp(x))
    return out


def ar1(n, seed, phi=0.5):
    x, out = 0.0, []
    for e in normals(n, seed):
        x = phi * x + e
        out.append(x)
    return out


def ts(i):
    return {"epoch": 1_700_000_000 + 86_400 * i, "unit": "s"}


def series(values):
    return [{"time": ts(i), "value": v} for i, v in enumerate(values)]


def run_ok(case, payload):
    code, out, err = run_script(SKILL, SCRIPT, payload)
    case.assertEqual(code, 0, err)
    return out


def run_err(case, payload, fragment):
    code, out, err = run_script(SKILL, SCRIPT, payload)
    case.assertEqual(code, 2, f"expected a refusal, got {out}")
    case.assertIn(fragment, err)


class Weights(unittest.TestCase):
    def test_recursion_matches_binomial_series(self):
        out = run_ok(self, {"series": series([float(i % 7) for i in range(60)]), "transform": "none",
                            "d": 0.5, "threshold": 1e-3, "kpss": False})
        w = out["result"]["weights_head"]
        # (1-B)^0.5 = 1 - 0.5B - 0.125B^2 - 0.0625B^3 - 0.0390625B^4 ...
        for got, want in zip(w, [1.0, -0.5, -0.125, -0.0625, -0.0390625]):
            self.assertAlmostEqual(got, want, places=15)

    def test_d_zero_is_identity_and_d_one_is_first_difference(self):
        vals = [10.0, 12.0, 11.0, 15.0, 14.0, 13.0]
        out = run_ok(self, {"series": series(vals), "transform": "none", "d": 0, "kpss": False})
        self.assertEqual(out["result"]["window_width"], 0)
        self.assertEqual(out["result"]["weight_sum"], 1.0)
        self.assertEqual([r["value"] for r in out["series"]], vals)
        out = run_ok(self, {"series": series(vals), "transform": "none", "d": 1, "kpss": False})
        self.assertEqual(out["result"]["window_width"], 1)
        self.assertEqual([r["value"] for r in out["series"]], [2.0, -1.0, 4.0, -1.0, -1.0])
        self.assertEqual(out["result"]["weight_sum"], 0.0)

    def test_ffd_window_and_value(self):
        vals = [float(v) for v in range(1, 31)]
        out = run_ok(self, {"series": series(vals), "transform": "none", "d": 0.4,
                            "threshold": 0.01, "kpss": False})
        r = out["result"]
        w = [1.0]
        while True:
            nxt = -w[-1] / len(w) * (0.4 - len(w) + 1)
            if abs(nxt) < 0.01:
                break
            w.append(nxt)
        self.assertEqual(r["window_width"], len(w) - 1)
        t = len(vals) - 1
        want = sum(w[k] * vals[t - k] for k in range(len(w)))
        self.assertAlmostEqual(out["series"][-1]["value"], want, places=12)
        self.assertEqual(len(out["series"]), len(vals) - r["window_width"])
        self.assertAlmostEqual(r["weight_sum"], sum(w), places=14)
        self.assertGreater(r["weight_sum"], 0.05)
        self.assertEqual(out["series"][0]["time"], "2023-11-" + str(14 + r["window_width"]) + "T22:13:20Z")

    def test_expanding_threshold_one_keeps_everything(self):
        vals = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]
        out = run_ok(self, {"series": series(vals), "transform": "none", "d": 0.3,
                            "method": "expanding", "threshold": 1.0, "kpss": False})
        self.assertEqual(out["result"]["skipped"], 0)
        w = [1.0]
        for k in range(1, len(vals)):
            w.append(-w[-1] / k * (0.3 - k + 1))
        for t, row in enumerate(out["series"]):
            want = sum(w[k] * vals[t - k] for k in range(t + 1))
            self.assertAlmostEqual(row["value"], want, places=12)

    def test_expanding_skips_by_weight_loss(self):
        vals = walk(300, 5)
        out = run_ok(self, {"series": series(vals), "transform": "log", "d": 0.6,
                            "method": "expanding", "threshold": 0.2, "kpss": False})
        w = [1.0]
        for k in range(1, 300):
            w.append(-w[-1] / k * (0.6 - k + 1))
        rw = [abs(v) for v in reversed(w)]
        total, acc, skip = sum(rw), 0.0, 0
        for v in rw:
            acc += v
            skip += acc / total > 0.2
        self.assertEqual(out["result"]["skipped"], skip)
        self.assertGreater(skip, 0)


class Transforms(unittest.TestCase):
    def test_log_and_cumsum(self):
        vals = [1.0, math.e, math.e ** 3]
        out = run_ok(self, {"series": series(vals), "transform": "log", "d": 0, "kpss": False})
        self.assertEqual([round(r["value"], 12) for r in out["series"]], [0.0, 1.0, 3.0])
        out = run_ok(self, {"series": series(vals), "transform": "log_cumsum", "d": 0, "kpss": False})
        self.assertEqual([round(r["value"], 12) for r in out["series"]], [0.0, 1.0, 4.0])
        out = run_ok(self, {"series": series([1.0, -2.0, 3.0]), "transform": "cumsum", "d": 0,
                            "kpss": False})
        self.assertEqual([r["value"] for r in out["series"]], [1.0, -1.0, 2.0])

    def test_bars_input(self):
        bars = [{"end": ts(i), "close": p} for i, p in enumerate([100.0, 101.0, 99.0, 102.0])]
        out = run_ok(self, {"bars": bars, "transform": "log", "d": 1, "kpss": False})
        self.assertAlmostEqual(out["series"][0]["value"], math.log(101 / 100), places=12)


class StationarityTests(unittest.TestCase):
    """Reference values from statsmodels 0.15 adfuller / kpss on the same deterministic series."""

    RW = [math.log(p) for p in walk(400, 11)]
    AR = ar1(400, 12)

    def _test(self, vals, adf=None, kpss=None):
        payload = {"series": series(vals), "transform": "none", "d": 0, "include_series": False}
        if adf is not None:
            payload["adf"] = adf
        payload["kpss"] = kpss if kpss is not None else False
        return run_ok(self, payload)["result"]

    def test_adf_book_settings(self):
        a = self._test(self.RW)["adf"]
        self.assertAlmostEqual(a["stat"], -0.38904471689781966, places=9)
        self.assertAlmostEqual(a["pvalue"], 0.9119119109794908, places=9)
        self.assertEqual((a["lags"], a["nobs"]), (1, 398))
        self.assertAlmostEqual(a["critical"]["5%"], -2.868829424528516, places=12)
        self.assertAlmostEqual(a["critical"]["1%"], -3.4468876315017423, places=12)
        a = self._test(self.AR)["adf"]
        self.assertAlmostEqual(a["stat"], -10.43610125246829, places=9)
        self.assertAlmostEqual(a["pvalue"], 1.5649689276838554e-18, delta=1e-24)

    def test_adf_trend_and_aic(self):
        a = self._test(self.RW, adf={"regression": "ct", "lags": {"auto": "aic"}})["adf"]
        self.assertAlmostEqual(a["stat"], -2.6436760390867495, places=9)
        self.assertAlmostEqual(a["pvalue"], 0.26020388269931494, places=9)
        self.assertEqual((a["lags"], a["nobs"]), (0, 399))
        a = self._test(self.AR, adf={"regression": "ct", "lags": {"auto": "aic"}})["adf"]
        self.assertAlmostEqual(a["stat"], -12.15554587360105, places=9)
        self.assertEqual(a["lags"], 0)

    def test_kpss_auto(self):
        k = self._test(self.RW, kpss={"regression": "c", "lags": "auto"})["kpss"]
        self.assertAlmostEqual(k["stat"], 3.0776572898743946, places=9)
        self.assertEqual((k["pvalue"], k["pvalue_bound"], k["lags"]), (0.01, "at_most", 12))
        k = self._test(self.AR, kpss={"regression": "c", "lags": "auto"})["kpss"]
        self.assertAlmostEqual(k["stat"], 0.12071753218613723, places=9)
        self.assertEqual((k["pvalue"], k["pvalue_bound"], k["lags"]), (0.1, "at_least", 7))


class Search(unittest.TestCase):
    PRICES = walk(600, 21)

    def test_grid_and_d_star(self):
        out = run_ok(self, {"series": series(self.PRICES), "transform": "log", "threshold": 0.01,
                            "search": {"until": None}, "include_series": False})
        s = out["search"]
        self.assertEqual([r["d"] for r in s["grid"]], [round(0.1 * i, 10) for i in range(11)])
        passing = [r["d"] for r in s["grid"] if r["adf"]["pvalue"] < 0.05]
        self.assertEqual(s["d_star"], passing[0])
        self.assertEqual(s["criterion"], "adf")
        self.assertGreater(s["corr_at_d_star"], s["corr_at_d_1"])
        self.assertTrue(any("whole series" in w for w in out["warnings"]))
        self.assertTrue(any("rests on ADF alone" in w for w in out["warnings"]))

    def test_until_limits_tested_values(self):
        cut = ts(399)
        out = run_ok(self, {"series": series(self.PRICES), "transform": "log", "threshold": 0.01,
                            "search": {"until": cut, "d_values": [0.5]}, "kpss": False})
        row = out["search"]["grid"][0]
        self.assertEqual(row["n_tested"], 400 - row["window_width"])
        self.assertFalse(any("whole series" in w for w in out["warnings"]))
        self.assertEqual(len(out["series"]), 600 - row["window_width"])

    def test_stricter_criterion_never_lower(self):
        base = {"series": series(self.PRICES), "transform": "log", "threshold": 0.01,
                "include_series": False}
        a = run_ok(self, dict(base, search={"until": None}))["search"]["d_star"]
        b = run_ok(self, dict(base, search={"until": None, "criterion": "adf_and_kpss"}))["search"]
        if b["d_star"] is not None:
            self.assertGreaterEqual(b["d_star"], a)
            r = b["at_d_star"]
            self.assertTrue(r["adf_rejects_unit_root"])
            self.assertFalse(r["kpss_rejects_stationarity"])

    def test_until_after_last_value_warns(self):
        out = run_ok(self, {"series": series(self.PRICES), "transform": "log", "threshold": 0.01,
                            "search": {"until": ts(5000), "d_values": [0.5]}, "kpss": False,
                            "include_series": False})
        self.assertTrue(out["search"]["until_covers_all"])
        self.assertTrue(any("whole series" in w for w in out["warnings"]))

    def test_stable_d_star(self):
        out = run_ok(self, {"series": series(self.PRICES), "transform": "log", "threshold": 0.01,
                            "search": {"until": None}, "kpss": False, "include_series": False})
        s = out["search"]
        ok = [r.get("adf_rejects_unit_root") is True for r in s["grid"]]
        stable = None
        for r, good in zip(reversed(s["grid"]), reversed(ok)):
            if not good:
                break
            stable = r["d"]
        self.assertEqual(s["d_star_stable"], stable)
        self.assertEqual(s["d_star_grid"], next(r["d"] for r, g in zip(s["grid"], ok) if g))
        flagged = any("not monotone" in w for w in out["warnings"])
        self.assertEqual(flagged, s["d_star_stable"] != s["d_star_grid"])

    def test_refine_step(self):
        out = run_ok(self, {"series": series(self.PRICES), "transform": "log", "threshold": 0.01,
                            "search": {"until": None, "refine_step": 0.02}, "kpss": False,
                            "include_series": False})
        s = out["search"]
        coarse = next(r["d"] for r in s["grid"] if r.get("adf_rejects_unit_root"))
        if coarse > 0:
            self.assertIn("refined", s)
            self.assertLessEqual(s["d_star"], coarse)
            self.assertGreater(s["d_star"], coarse - 0.1)

    def test_stationary_series_needs_no_differencing(self):
        out = run_ok(self, {"series": series(ar1(400, 3)), "transform": "none",
                            "search": {"until": None}, "kpss": False, "include_series": False})
        self.assertEqual(out["search"]["d_star"], 0)
        self.assertTrue(any("d = 0" in w for w in out["warnings"]))

    def test_long_window_warns(self):
        out = run_ok(self, {"series": series(self.PRICES), "transform": "log", "threshold": 1e-4,
                            "d": 0.35, "kpss": False, "include_series": False})
        self.assertGreater(out["result"]["window_width"], 150)
        self.assertTrue(any("dropped to fill the window" in w for w in out["warnings"]))


class Refusals(unittest.TestCase):
    S = series([100.0, 101.0, 102.0, 101.5, 103.0])

    def test_transform_required(self):
        run_err(self, {"series": self.S, "d": 0.5}, "transform must be")

    def test_log_needs_positive(self):
        run_err(self, {"series": series([1.0, -1.0, 2.0]), "transform": "log", "d": 0.5}, "needs every value > 0")

    def test_exactly_one_of_d_and_search(self):
        run_err(self, {"series": self.S, "transform": "log"}, "exactly one of 'd'")
        run_err(self, {"series": self.S, "transform": "log", "d": 0.5, "search": {"until": None}},
                "exactly one of 'd'")

    def test_search_until_required(self):
        run_err(self, {"series": self.S, "transform": "log", "search": {}}, "search.until is required")

    def test_unknown_keys(self):
        run_err(self, {"series": self.S, "transform": "log", "d": 0.5, "thresh": 0.1}, "unknown keys")
        run_err(self, {"series": self.S, "transform": "log", "search": {"until": None, "dvalues": [0]}},
                "unknown keys")

    def test_bad_options(self):
        run_err(self, {"series": self.S, "transform": "log", "d": 0.5, "threshold": 0}, "threshold")
        run_err(self, {"series": self.S, "transform": "log", "d": -0.1}, "d must be >= 0")
        run_err(self, {"series": self.S, "transform": "log", "d": 0.5, "adf": {"lags": -1}}, "adf.lags")
        run_err(self, {"series": self.S, "transform": "log", "d": 0.5, "kpss": {"regression": "n"}},
                "kpss.regression")
        run_err(self, {"series": self.S, "transform": "log", "kpss": False,
                       "search": {"until": None, "criterion": "adf_and_kpss"}}, "needs the KPSS test")
        run_err(self, {"series": self.S, "field": "close", "transform": "log", "d": 0.5}, "'field' applies only")

    def test_times_must_increase(self):
        rows = [{"time": ts(1), "value": 1.0}, {"time": ts(0), "value": 2.0}, {"time": ts(2), "value": 3.0}]
        run_err(self, {"series": rows, "transform": "none", "d": 0.5}, "strictly increasing")

    def test_window_longer_than_series(self):
        run_err(self, {"series": self.S, "transform": "log", "d": 0.35, "threshold": 1e-5}, "longer than the series")

    def test_too_large(self):
        vals = walk(40000, 2)
        run_err(self, {"series": series(vals), "transform": "log", "method": "expanding",
                       "threshold": 0.5, "d": 0.4}, "too large")


if __name__ == "__main__":
    unittest.main()
