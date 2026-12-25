import math
import unittest

from helpers import run_script

SKILL, SCRIPT = "edge-attribution", "book_beta.py"

N = 40
MKT = [0.02 * math.sin(1.7 * i) + 0.004 * math.cos(0.3 * i) for i in range(N)]
NOISE_A = [0.003 * math.cos(2.3 * i + 1) for i in range(N)]
NOISE_B = [0.002 * math.sin(0.9 * i + 2) for i in range(N)]
LONG = [0.9 * m + a + 0.0005 for m, a in zip(MKT, NOISE_A)]
SHORT = [-0.4 * m + b for m, b in zip(MKT, NOISE_B)]
BOOK = [lg + sh for lg, sh in zip(LONG, SHORT)]


def rows(with_legs=True):
    out = []
    for i in range(N):
        r = {"time": f"2025-01-{1 + i // 24:02d}T{i % 24:02d}:00:00Z", "book": BOOK[i], "market": MKT[i]}
        if with_legs:
            r.update({"long": LONG[i], "short": SHORT[i]})
        out.append(r)
    return out


def ols(y, x):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxx = sum((a - mx) ** 2 for a in x)
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sxx
    return my - b * mx, b, sxx, mx


class BookBeta(unittest.TestCase):
    def test_beta_and_hc0_slope_error_at_lag_zero(self):
        rs = rows()
        y = [r["book"] for r in rs]
        x = [r["market"] for r in rs]
        code, out, err = run_script(SKILL, SCRIPT, {"periods_per_year": 365, "nw_lag": 0, "rows": rs})
        self.assertEqual(code, 0, err)
        a, b, sxx, mx = ols(y, x)
        self.assertAlmostEqual(out["beta"], b, places=12)
        self.assertAlmostEqual(out["alpha_per_period"], a, places=12)
        u = [c - a - b * v for v, c in zip(x, y)]
        hc0 = math.sqrt(sum((v - mx) ** 2 * e * e for v, e in zip(x, u))) / sxx
        self.assertAlmostEqual(out["se_beta_nw"], hc0, places=12)

    def test_leg_betas_add_up_to_book_beta(self):
        code, out, err = run_script(SKILL, SCRIPT, {"periods_per_year": 365, "rows": rows()})
        self.assertEqual(code, 0, err)
        legs = out["legs"]
        self.assertAlmostEqual(legs["sum_of_leg_betas"], out["beta"], places=12)
        self.assertGreater(legs["beta_long"], 0.8)
        self.assertLess(legs["beta_short"], -0.3)
        self.assertAlmostEqual(legs["max_abs_long_plus_short_minus_book"], 0.0, places=15)
        self.assertGreater(out["beta"], 0.4)  # "neutral" book with beta about 0.5

    def test_hedged_series_has_zero_beta(self):
        code, out, err = run_script(SKILL, SCRIPT, {"periods_per_year": 365, "rows": rows(False)})
        self.assertEqual(code, 0, err)
        self.assertNotIn("legs", out)
        self.assertAlmostEqual(out["mean_annual_from_beta"],
                               out["beta"] * sum(MKT) / N * 365, places=12)

    def test_needs_enough_rows(self):
        code, _, err = run_script(SKILL, SCRIPT, {"periods_per_year": 365, "rows": rows()[:10]})
        self.assertEqual(code, 2)
        self.assertIn("at least 20", err)


if __name__ == "__main__":
    unittest.main()
