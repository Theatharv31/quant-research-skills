import math
import unittest

from helpers import run_script

SKILL, SCRIPT = "labeling-methods", "labels.py"

PRICES = [100, 101, 103, 102, 99, 98, 100, 104, 105, 103]


def ts(i):
    return f"2025-01-06T{i // 60:02d}:{i % 60:02d}:00Z"


def series(values):
    return [{"time": ts(i), "value": v} for i, v in enumerate(values)]


def events(idx, **extra):
    out = []
    for k, i in enumerate(idx):
        e = {"time": ts(i)}
        for key, vals in extra.items():
            e[key] = vals[k]
        out.append(e)
    return out


def run_ok(case, payload):
    code, out, err = run_script(SKILL, SCRIPT, payload)
    case.assertEqual(code, 0, err)
    return out


def run_err(case, payload, text):
    code, out, err = run_script(SKILL, SCRIPT, payload)
    case.assertEqual(code, 2, out)
    case.assertIn(text, err)


class FixedHorizon(unittest.TestCase):
    def test_constant_threshold_by_hand(self):
        out = run_ok(self, {"series": series(PRICES), "events": events([0, 3, 6, 8]),
                            "entry": "event_bar",
                            "fixed_horizon": {"horizon_bars": 2, "threshold": 0.015}})["fixed_horizon"]
        # 103/100-1 = +3%, 98/102-1 = -3.9%, 105/100-1 = +5%; event at bar 8 has no bar 10
        self.assertEqual([r["label"] for r in out["labels"]], [1, -1, 1])
        self.assertEqual(out["dropped_beyond_data"], 1)
        self.assertAlmostEqual(out["labels"][1]["return"], 98 / 102 - 1)
        self.assertEqual(out["labels"][0]["label_end"], ts(2))

    def test_next_bar_entry(self):
        out = run_ok(self, {"series": series(PRICES), "events": events([0]), "entry": "next_bar",
                            "fixed_horizon": {"horizon_bars": 2, "threshold": 0.015}})["fixed_horizon"]
        # entry at bar 1 (101), exit bar 3 (102): +0.99% -> 0
        self.assertEqual(out["labels"][0]["label"], 0)
        self.assertEqual(out["labels"][0]["label_start"], ts(1))

    def test_dynamic_threshold_uses_target(self):
        out = run_ok(self, {"series": series(PRICES), "events": events([0, 3], target=[0.05, 0.01]),
                            "entry": "event_bar",
                            "fixed_horizon": {"horizon_bars": 2,
                                              "threshold_target_multiple": 1.0}})["fixed_horizon"]
        # +3% < 5% -> 0; -3.9% < -1% -> -1
        self.assertEqual([r["label"] for r in out["labels"]], [0, -1])
        self.assertEqual([r["threshold"] for r in out["labels"]], [0.05, 0.01])

    def test_drop_rare_labels(self):
        values = [100, 101, 102, 103, 104, 103, 102.5, 103, 104]
        base = {"series": series(values), "events": events(range(7)), "entry": "event_bar"}
        # labels 1,1,1,0,-1,0,1: -1 has share 1/7
        out = run_ok(self, dict(base, fixed_horizon={"horizon_bars": 2, "threshold": 0,
                                                     "drop_rare_labels": {"min_share": 0.2}}))
        fh = out["fixed_horizon"]
        self.assertEqual(fh["drop_rare_labels"]["dropped_classes"],
                         [{"label": -1, "count": 1, "share": 1 / 7}])
        self.assertEqual(fh["labelled"], 6)
        self.assertEqual(sorted(fh["by_label"]), ["0", "1"])
        out = run_ok(self, dict(base, fixed_horizon={"horizon_bars": 2, "threshold": 0,
                                                     "drop_rare_labels": {"min_share": 0.1}}))
        self.assertEqual(out["fixed_horizon"]["drop_rare_labels"]["dropped_classes"], [])


class TripleBarrier(unittest.TestCase):
    def test_side_labels_by_hand(self):
        out = run_ok(self, {"series": series(PRICES), "events": events([0, 3, 6], target=[0.02] * 3),
                            "entry": "event_bar",
                            "triple_barrier": {"mode": "learn_side", "profit_taking": 1, "stop_loss": 1,
                                               "vertical": {"bars": 3}}})["triple_barrier"]
        rows = out["labels"]
        self.assertEqual([(r["label"], r["barrier"], r["label_end"]) for r in rows],
                         [(1, "profit_taking", ts(2)), (-1, "stop_loss", ts(4)),
                          (1, "profit_taking", ts(7))])
        self.assertEqual(out["settings"]["configuration"], [1, 1, 1])
        self.assertEqual(out["concurrency"]["mean_uniqueness"], 1.0)
        self.assertEqual(out["by_barrier"], {"profit_taking": 2, "stop_loss": 1})

    def test_vertical_sign_or_zero(self):
        base = {"series": series(PRICES), "events": events([0], target=[0.05]), "entry": "event_bar"}
        tb = {"mode": "learn_side", "profit_taking": 1, "stop_loss": 1, "vertical": {"bars": 2}}
        r = run_ok(self, dict(base, triple_barrier=tb))["triple_barrier"]["labels"][0]
        self.assertEqual((r["barrier"], r["label"]), ("vertical", 1))
        r = run_ok(self, dict(base, triple_barrier=dict(tb, vertical_label="zero")))
        self.assertEqual(r["triple_barrier"]["labels"][0]["label"], 0)

    def test_vertical_in_seconds_is_first_bar_at_or_after(self):
        # bars are 1 minute apart; 90 s after bar 0 -> bar 2
        out = run_ok(self, {"series": series(PRICES), "events": events([0], target=[0.05]),
                            "entry": "event_bar",
                            "triple_barrier": {"mode": "learn_side", "profit_taking": 1, "stop_loss": 1,
                                               "vertical": {"seconds": 90}}})
        self.assertEqual(out["triple_barrier"]["labels"][0]["label_end"], ts(2))

    def test_overlap_and_uniqueness(self):
        out = run_ok(self, {"series": series(PRICES), "events": events([0, 1], target=[0.05, 0.05]),
                            "entry": "event_bar",
                            "triple_barrier": {"mode": "learn_side", "profit_taking": 1, "stop_loss": 1,
                                               "vertical": {"bars": 3}}})["triple_barrier"]
        # spans [0,3] and [1,4]: c = 1,2,2,2,1 -> each uniqueness (1 + 3 * 0.5) / 4
        self.assertAlmostEqual(out["concurrency"]["mean_uniqueness"], 0.625)
        self.assertEqual(out["concurrency"]["max_concurrent"], 2)
        self.assertEqual([r["uniqueness"] for r in out["labels"]], [0.625, 0.625])

    def test_drops_events_whose_vertical_barrier_is_after_the_data(self):
        out = run_ok(self, {"series": series(PRICES), "events": events([0, 8], target=[0.02, 0.001]),
                            "entry": "event_bar",
                            "triple_barrier": {"mode": "learn_side", "profit_taking": 1, "stop_loss": 1,
                                               "vertical": {"bars": 3}}})["triple_barrier"]
        # bar 8 would touch the stop at bar 9, but its vertical barrier (bar 11) is after the data
        self.assertEqual(out["labelled"], 1)
        self.assertEqual(out["dropped_beyond_data"], 1)

    def test_min_target_and_missing_target(self):
        out = run_ok(self, {"series": series(PRICES), "events": events([0, 3], target=[0.02, 0.005]),
                            "entry": "event_bar",
                            "triple_barrier": {"mode": "learn_side", "profit_taking": 1, "stop_loss": 1, "min_target": 0.01,
                                               "vertical": {"bars": 3}}})["triple_barrier"]
        self.assertEqual((out["labelled"], out["dropped_below_min_target"]), (1, 1))

    def test_refusals(self):
        base = {"series": series(PRICES), "events": events([0], target=[0.02]), "entry": "event_bar"}
        run_err(self, dict(base, triple_barrier={"mode": "learn_side", "profit_taking": 2, "stop_loss": 1,
                                                 "vertical": {"bars": 3}}), "symmetric")
        run_err(self, dict(base, triple_barrier={"mode": "learn_side", "profit_taking": 0, "stop_loss": 0,
                                                 "vertical": None}), "no barrier")
        run_err(self, dict(base, triple_barrier={"mode": "learn_side", "profit_taking": 0, "stop_loss": 1,
                                                 "vertical": None}), "aimless")
        run_err(self, dict(base, triple_barrier={"mode": "learn_side", "profit_taking": 1, "stop_loss": 1}), "vertical is required")
        run_err(self, dict(base, triple_barrier={"mode": "learn_side", "profit_taking": 1, "stop_loss": 1, "vertical": {"bars": 3},
                                                 "volatility": 1}), "unknown keys")


class MetaLabels(unittest.TestCase):
    def payload(self, **tb):
        return {"series": series(PRICES),
                "events": events([0, 3, 6], side=[-1, -1, 1], target=[0.02] * 3,
                                 meta_probability=[0.4, 0.7, 0.55], group=["a", "a", "b"]),
                "entry": "event_bar",
                "triple_barrier": dict({"mode": "meta", "profit_taking": 1, "stop_loss": 2,
                                        "vertical": {"bars": 3}}, **tb)}

    def test_meta_labels_by_hand(self):
        out = run_ok(self, self.payload(meta_thresholds=[0.5, 0.6]))["triple_barrier"]
        rows = out["labels"]
        # short from 100: no touch (stop at +4%), vertical at bar 3: 102 -> side-adjusted -2% -> 0
        # short from 102: 99 is -2.9% -> profit-taking -> 1; long from 100: 104 -> profit-taking -> 1
        self.assertEqual([(r["label"], r["barrier"]) for r in rows],
                         [(0, "vertical"), (1, "profit_taking"), (1, "profit_taking")])
        self.assertAlmostEqual(rows[0]["return"], -0.02)
        self.assertEqual(out["settings"]["mode"], "meta")
        prim = out["primary"]
        self.assertEqual((prim["bets"], prim["hits"]), (3, 2))
        self.assertAlmostEqual(prim["f1_if_every_bet_taken"], 2 * (2 / 3) / (1 + 2 / 3))
        self.assertEqual(out["by_group"]["a"]["hits"], 1)
        self.assertEqual(out["by_group"]["b"]["precision"], 1.0)
        mm = out["meta_model"]
        t5, t6 = mm["by_threshold"]
        self.assertEqual((t5["bets_kept"], t5["precision"], t5["recall"], t5["f1"]), (2, 1.0, 1.0, 1.0))
        self.assertEqual((t6["bets_kept"], t6["recall"]), (1, 0.5))
        self.assertAlmostEqual(t6["f1"], 2 / 3)
        self.assertAlmostEqual(mm["brier_score"], (0.16 + 0.09 + 0.2025) / 3)
        z = 0.2 / math.sqrt(0.7 * 0.3)
        self.assertAlmostEqual(rows[1]["bet_size"], math.erf(z / math.sqrt(2)))
        self.assertEqual(rows[0]["bet_size"], 0.0)

    def test_asymmetric_barriers_allowed_with_sides(self):
        self.assertEqual(run_ok(self, self.payload())["triple_barrier"]["settings"]["stop_loss"], 2)

    def test_side_zero_is_no_bet(self):
        p = self.payload()
        p["events"][0]["side"] = 0
        out = run_ok(self, p)["triple_barrier"]
        self.assertEqual((out["primary_no_bet"], out["primary"]["bets"]), (1, 2))

    def test_wilson_interval(self):
        p = self.payload()
        for e in p["events"]:
            e["group"] = "x"
        ci = run_ok(self, p)["triple_barrier"]["by_group"]["x"]["precision_95ci"]
        z = 1.959963984540054
        n, ph = 3, 2 / 3
        c = (ph + z * z / (2 * n)) / (1 + z * z / n)
        h = z / (1 + z * z / n) * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
        self.assertAlmostEqual(ci[0], c - h)
        self.assertAlmostEqual(ci[1], c + h)

    def test_partial_probabilities_refused(self):
        p = self.payload()
        del p["events"][1]["meta_probability"]
        run_err(self, p, "meta_probability")

    def test_vertical_label_refused_with_sides(self):
        run_err(self, self.payload(vertical_label="zero"), "vertical_label")

    def test_mode_required_and_meta_needs_sides(self):
        p = self.payload()
        del p["triple_barrier"]["mode"]
        run_err(self, p, "mode must be")
        p = self.payload()
        for e in p["events"]:
            del e["side"]
        run_err(self, p, "needs a 'side' on every event")

    def test_learn_side_ignores_sides_and_lists_compare_settings(self):
        p = self.payload()
        p["triple_barrier"] = [{"mode": "learn_side", "profit_taking": 1, "stop_loss": 1,
                                "vertical": {"bars": 3}},
                               dict(p["triple_barrier"])]
        side, meta = run_ok(self, p)["triple_barrier"]
        # same events as TripleBarrier.test_side_labels_by_hand
        self.assertEqual([r["label"] for r in side["labels"]], [1, -1, 1])
        self.assertNotIn("primary", side)
        self.assertEqual([r["label"] for r in meta["labels"]], [0, 1, 1])


class Volatility(unittest.TestCase):
    def test_pandas_ewm_std(self):
        out = run_ok(self, {"series": series(PRICES), "events": events([4, 9]), "entry": "event_bar",
                            "volatility": {"return_lookback": {"bars": 1}, "span": 3, "min_returns": 2},
                            "fixed_horizon": {"horizon_bars": 1,
                                              "threshold_target_multiple": 1}})
        rets = [PRICES[i] / PRICES[i - 1] - 1 for i in range(1, len(PRICES))]

        def ewm_std(xs):  # adjust=True weights and bias correction, written out
            a = 2 / 4
            w = [(1 - a) ** (len(xs) - 1 - i) for i in range(len(xs))]
            sw, sw2 = sum(w), sum(x * x for x in w)
            m = sum(wi * x for wi, x in zip(w, xs)) / sw
            var = sum(wi * (x - m) ** 2 for wi, x in zip(w, xs)) / sw
            return math.sqrt(var * sw * sw / (sw * sw - sw2))
        thr = [r["threshold"] for r in out["fixed_horizon"]["labels"]]
        self.assertAlmostEqual(thr[0], ewm_std(rets[:4]))
        self.assertEqual(out["volatility"]["events_with_target"], 2)
        # the event at bar 9 has a target but no bar 10
        self.assertEqual(out["fixed_horizon"]["dropped_beyond_data"], 1)

    def test_seconds_lookback_matches_book_rule(self):
        # 1-minute bars, lookback 120 s: last bar strictly before t - 120 s is 3 bars back
        common = {"series": series(PRICES), "events": events([6, 8]), "entry": "event_bar",
                  "fixed_horizon": {"horizon_bars": 1, "threshold_target_multiple": 1}}
        a = run_ok(self, dict(common, volatility={"return_lookback": {"seconds": 120}, "span": 3}))
        b = run_ok(self, dict(common, volatility={"return_lookback": {"bars": 3}, "span": 3}))
        self.assertEqual([r["threshold"] for r in a["fixed_horizon"]["labels"]],
                         [r["threshold"] for r in b["fixed_horizon"]["labels"]])

    def test_warmup_leaves_early_events_without_target(self):
        out = run_ok(self, {"series": series(PRICES), "events": events([1, 6]), "entry": "event_bar",
                            "volatility": {"return_lookback": {"bars": 1}, "span": 4},
                            "triple_barrier": {"mode": "learn_side", "profit_taking": 1, "stop_loss": 1,
                                               "vertical": {"bars": 2}}})
        self.assertEqual(out["volatility"]["events_without_target"], 1)
        self.assertEqual(out["triple_barrier"]["dropped_no_target"], 1)

    def test_targets_twice_refused(self):
        run_err(self, {"series": series(PRICES), "events": events([1], target=[0.01]), "entry": "event_bar",
                       "volatility": {"return_lookback": {"bars": 1}, "span": 3},
                       "fixed_horizon": {"horizon_bars": 1, "threshold": 0}}, "not both")


class TrendScanning(unittest.TestCase):
    def test_t_value_by_hand(self):
        out = run_ok(self, {"series": series([1, 2, 4, 3]), "events": events([0]), "entry": "event_bar",
                            "trend_scanning": {"horizons": [3, 3], "on": "price"}})["trend_scanning"]
        r = out["labels"][0]
        # slope 1.5, residuals (1/6, -1/3, 1/6), s^2 = 1/6, Sxx = 2
        self.assertAlmostEqual(r["t_value"], 1.5 / math.sqrt((1 / 6) / 2))
        self.assertEqual((r["label"], r["horizon"]), (1, 3))

    def test_sign_and_longest_window_end(self):
        up = [100 + i + 0.3 * (-1) ** i for i in range(14)]
        down = [200 - i + 0.3 * (-1) ** i for i in range(14)]
        for vals, lab in ((up, 1), (down, -1)):
            out = run_ok(self, {"series": series(vals), "events": events([0, 5]), "entry": "event_bar",
                                "trend_scanning": {"horizons": [3, 8], "on": "log_price"}})["trend_scanning"]
            self.assertEqual([r["label"] for r in out["labels"]], [lab, lab])
            self.assertEqual(out["labels"][0]["label_end"], ts(7))
            self.assertEqual(out["dropped_beyond_data"], 0)

    def test_perfect_line_counts_non_finite(self):
        out = run_ok(self, {"series": series([1, 2, 3, 4]), "events": events([0]), "entry": "event_bar",
                            "trend_scanning": {"horizons": [3, 4], "on": "price"}})["trend_scanning"]
        self.assertEqual(out["non_finite_t_values_set_to_0"], 2)
        self.assertEqual(out["labels"][0]["label"], 0)

    def test_min_abs_t(self):
        out = run_ok(self, {"series": series([1, 2, 4, 3]), "events": events([0]), "entry": "event_bar",
                            "trend_scanning": {"horizons": [3, 3], "on": "price", "min_abs_t": 6}})
        self.assertEqual(out["trend_scanning"]["labels"][0]["label"], 0)


class Inputs(unittest.TestCase):
    def test_refusals(self):
        fh = {"horizon_bars": 1, "threshold": 0}
        run_err(self, {"series": series(PRICES), "events": events([0]), "fixed_horizon": fh}, "entry must be")
        run_err(self, {"series": series(PRICES), "events": [{"time": "2025-01-06T00:00:30Z"}],
                       "entry": "event_bar", "fixed_horizon": fh}, "not one of the price times")
        run_err(self, {"series": series(PRICES), "events": events([0, 1], side=[1, None])[:1] + events([1]),
                       "entry": "event_bar", "fixed_horizon": fh}, "every event or for none")
        run_err(self, {"series": series(PRICES), "events": events([0]), "entry": "event_bar"},
                "at least one of")
        run_err(self, {"series": series(PRICES), "events": events([0, 0]), "entry": "event_bar",
                       "fixed_horizon": fh}, "duplicate")

    def test_bars_input_and_extra_event_keys(self):
        bars = [{"end": ts(i), "close": v} for i, v in enumerate(PRICES)]
        ev = [{"time": ts(0), "index": 0, "direction": "up"}]
        out = run_ok(self, {"bars": bars, "events": ev, "entry": "event_bar",
                            "fixed_horizon": {"horizon_bars": 2, "threshold": 0.015}, "include_labels": False})
        self.assertNotIn("labels", out["fixed_horizon"])
        self.assertEqual(out["fixed_horizon"]["by_label"]["1"]["count"], 1)




class Guards(unittest.TestCase):
    def test_methods_needing_barrier_units_refuse_without_targets(self):
        base = {"series": series(PRICES), "events": events([0, 3]), "entry": "event_bar"}
        run_err(self, dict(base, triple_barrier={"mode": "learn_side", "profit_taking": 1, "stop_loss": 1,
                                                 "vertical": {"bars": 3}}), "needs barrier units")
        run_err(self, dict(base, fixed_horizon={"horizon_bars": 2, "threshold_target_multiple": 1}),
                "needs barrier units")
        # warm-up longer than the data: also refused, with the fix in the message
        run_err(self, dict(base, volatility={"return_lookback": {"bars": 1}, "span": 50},
                           fixed_horizon={"horizon_bars": 2, "threshold_target_multiple": 1}),
                "min_returns")

    def test_unknown_top_level_key_refused(self):
        run_err(self, {"series": series(PRICES), "events": events([0]), "entry": "event_bar",
                       "volatilty": {}, "fixed_horizon": {"horizon_bars": 1, "threshold": 0}}, "unknown keys")

    def test_meta_min_return_counts_costs(self):
        p = MetaLabels.payload(self, meta_min_return=0.035)
        out = run_ok(self, p)["triple_barrier"]
        # side-adjusted returns: -2%, +2.94%, +4%: only the last beats 3.5%
        self.assertEqual([r["label"] for r in out["labels"]], [0, 0, 1])
        p = MetaLabels.payload(self)
        p["triple_barrier"]["mode"] = "learn_side"
        p["triple_barrier"]["stop_loss"] = 1
        p["triple_barrier"]["meta_min_return"] = 0.01
        run_err(self, p, "mode 'meta' only")

    def test_warnings(self):
        out = run_ok(self, {"series": series(PRICES), "events": events([0, 3, 6, 8], target=[0.02] * 4),
                            "entry": "event_bar",
                            "triple_barrier": {"mode": "learn_side", "profit_taking": 1, "stop_loss": 1,
                                               "vertical": {"bars": 3}}})["triple_barrier"]
        text = " ".join(out["warnings"])
        self.assertIn("only 3 labels", text)
        self.assertNotIn("events were dropped", text)
        out = run_ok(self, {"series": series(PRICES), "events": events([5, 6, 7, 8], target=[0.02] * 4),
                            "entry": "event_bar",
                            "triple_barrier": {"mode": "learn_side", "profit_taking": 1, "stop_loss": 1,
                                               "vertical": {"bars": 4}}})["triple_barrier"]
        self.assertIn("3 of 4 events were dropped", " ".join(out["warnings"]))


if __name__ == "__main__":
    unittest.main()
