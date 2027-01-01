"""Tests for skills/purged-cross-validation/scripts/purged_cv.py.

Expected splits are recomputed here from the definitions (AFML 7.4.1 overlap
conditions, 7.4.2 embargo, 12.4 combinatorial splits) by brute force. The
helper was also checked against the book's PurgedKFold (Snippet 7.3) and
scikit-learn splitters (see docs/methodology.md)."""

import math
import unittest
from itertools import combinations

from helpers import run_script


def run(payload):
    return run_script("purged-cross-validation", "purged_cv.py", payload)


def run_ok(test, payload):
    code, out, err = run(payload)
    test.assertEqual(code, 0, err)
    return out


def refused(test, payload, fragment):
    code, out, err = run(payload)
    test.assertEqual(code, 2)
    test.assertIsNone(out)
    test.assertIn(fragment, err)


def expand(ranges):
    return [i for a, b in ranges for i in range(a, b + 1)]


class Lcg:
    def __init__(self, seed):
        self.s = seed

    def randint(self, lo, hi):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) % 2 ** 64
        return lo + (self.s >> 33) % (hi - lo + 1)


def brute_train(starts, ends, blocks, emb_obs=None, emb_dur=None, closed=True):
    n = len(starts)
    test = {p for lo, hi in blocks for p in range(lo, hi + 1)}
    drop = set()
    for lo, hi in blocks:
        a, b = starts[lo], max(ends[lo:hi + 1])
        for p in range(n):
            if p in test:
                continue
            if (starts[p] <= b and ends[p] >= a) if closed else (starts[p] < b and ends[p] > a):
                drop.add(p)
        after = [p for p in range(hi + 1, n) if (starts[p] > b if closed else starts[p] >= b)]
        if emb_obs is not None and after:
            drop.update(p for p in range(after[0], min(n, after[0] + emb_obs)) if p not in test)
        if emb_dur is not None:
            drop.update(p for p in after if starts[p] <= b + emb_dur and p not in test)
    return [p for p in range(n) if p not in test and p not in drop]


def folds(n, k):
    q, r = divmod(n, k)
    out, lo = [], 0
    for i in range(k):
        hi = lo + q + (1 if i < r else 0)
        out.append((lo, hi - 1))
        lo = hi
    return out


class KFoldTests(unittest.TestCase):
    def test_fixed_horizon_by_hand(self):
        # 20 bars, labels span [i, i+2], 4 folds of 5; fold 1 is bars 5..9,
        # its window is [5, 11]: purge 3, 4 (end at 5, 6) and 10, 11.
        out = run_ok(self, {"fixed_horizon": {"n_observations": 20, "horizon": 2},
                            "split": {"scheme": "kfold", "n_splits": 4, "return_indices": True}})
        sp = out["split"]["splits"][1]
        self.assertEqual(expand(sp["test_ranges"]), list(range(5, 10)))
        self.assertEqual(expand(sp["train_ranges"]), [0, 1, 2] + list(range(12, 20)))
        self.assertEqual((sp["n_purged"], sp["n_embargoed"]), (4, 0))
        self.assertEqual(sp["test_windows"], [[5.0, 11.0]])

    def test_open_endpoints_keep_touching_labels(self):
        out = run_ok(self, {"fixed_horizon": {"n_observations": 20, "horizon": 2},
                            "endpoint_overlap": False,
                            "split": {"scheme": "kfold", "n_splits": 4, "return_indices": True}})
        sp = out["split"]["splits"][1]
        # label 3 = [3, 5] touches the test start 5; label 11 starts at the window end 11
        self.assertEqual(expand(sp["train_ranges"]), [0, 1, 2, 3] + list(range(11, 20)))

    def test_embargo_by_observations_and_fraction(self):
        base = {"fixed_horizon": {"n_observations": 100, "horizon": 4}}
        a = run_ok(self, dict(base, split={"scheme": "kfold", "n_splits": 5,
                                           "embargo": {"observations": 3}, "return_indices": True}))
        b = run_ok(self, dict(base, split={"scheme": "kfold", "n_splits": 5,
                                           "embargo": {"fraction": 0.03}, "return_indices": True}))
        self.assertEqual([s["train_ranges"] for s in a["split"]["splits"]],
                         [s["train_ranges"] for s in b["split"]["splits"]])
        sp = a["split"]["splits"][0]       # test 0..19, window [0, 23]: purge 20..23, embargo 24..26
        self.assertEqual(expand(sp["train_ranges"]), list(range(27, 100)))
        self.assertEqual((sp["n_purged"], sp["n_embargoed"]), (4, 3))
        last = a["split"]["splits"][4]     # nothing after the last fold to embargo
        self.assertEqual(last["n_embargoed"], 0)

    def test_random_labels_match_brute_force(self):
        rng = Lcg(11)
        for trial in range(24):
            n = rng.randint(15, 120)
            starts, t = [], 0
            for _ in range(n):
                t += rng.randint(0, 3)
                starts.append(t)
            ends = [s + rng.randint(0, 12) for s in starts]
            k = rng.randint(2, 6)
            closed = trial % 2 == 0
            emb = [None, {"observations": 2}, {"duration": 3.5}][trial % 3]
            split = {"scheme": "kfold", "n_splits": k, "return_indices": True}
            if emb:
                split["embargo"] = emb
            out = run_ok(self, {"labels": {"start": starts, "end": ends},
                                "endpoint_overlap": closed, "split": split})
            for (lo, hi), sp in zip(folds(n, k), out["split"]["splits"]):
                exp = brute_train(starts, ends, [(lo, hi)],
                                  emb.get("observations") if emb else None,
                                  emb.get("duration") if emb else None, closed)
                self.assertEqual(expand(sp["train_ranges"]), exp, (trial, sp["split"]))

    def test_timestamps_equal_seconds(self):
        iso_s = [f"2026-03-01T{h:02d}:00:00Z" for h in range(10)]
        iso_e = [f"2026-03-01T{h:02d}:30:00+00:00" for h in range(2, 12)]
        epo_s = [{"epoch": 1772323200000 + h * 3_600_000, "unit": "ms"} for h in range(10)]
        epo_e = [{"epoch": 1772323200 + h * 3600 + 9000, "unit": "s"} for h in range(10)]
        nums = {"start": [h * 3600 for h in range(10)], "end": [h * 3600 + 9000 for h in range(10)]}
        split = {"scheme": "kfold", "n_splits": 2, "embargo": {"duration": 3600}, "return_indices": True}
        outs = [run_ok(self, {"labels": lab, "split": split})
                for lab in ({"start": iso_s, "end": iso_e}, {"start": epo_s, "end": epo_e}, nums)]
        trains = [[s["train_ranges"] for s in o["split"]["splits"]] for o in outs]
        self.assertEqual(trains[0], trains[1])
        self.assertEqual(trains[0], trains[2])
        self.assertEqual(outs[0]["observations"]["time_unit"], "seconds")


class WalkForwardTests(unittest.TestCase):
    def test_train_only_resolved_past(self):
        out = run_ok(self, {"fixed_horizon": {"n_observations": 60, "horizon": 5},
                            "split": {"scheme": "walk_forward", "n_splits": 4, "return_indices": True}})
        self.assertEqual(out["split"]["n_splits"], 3)
        for sp in out["split"]["splits"]:
            lo = sp["test_positions"][0][0]
            self.assertEqual(expand(sp["train_ranges"]), list(range(0, lo - 5)))
            self.assertEqual(sp["n_purged"], 5)
        self.assertTrue(any("never tested" in w for w in out["warnings"]))

    def test_rolling_window(self):
        out = run_ok(self, {"fixed_horizon": {"n_observations": 60, "horizon": 1},
                            "split": {"scheme": "walk_forward", "n_splits": 3, "max_train": 10,
                                      "return_indices": True}})
        for sp in out["split"]["splits"]:
            lo = sp["test_positions"][0][0]
            self.assertEqual(expand(sp["train_ranges"]), list(range(lo - 11, lo - 1)))

    def test_embargo_refused(self):
        refused(self, {"fixed_horizon": {"n_observations": 60, "horizon": 1},
                       "split": {"scheme": "walk_forward", "n_splits": 3,
                                 "embargo": {"observations": 2}}}, "needs no embargo")


class CpcvTests(unittest.TestCase):
    def test_book_figure_12_2(self):
        out = run_ok(self, {"fixed_horizon": {"n_observations": 60, "horizon": 0},
                            "split": {"scheme": "cpcv", "n_groups": 6, "n_test_groups": 2}})
        sp = out["split"]
        self.assertEqual((sp["n_splits"], sp["n_paths"]), (15, 5))
        one_based = [[[g + 1, s + 1] for g, s in path] for path in sp["paths"]]
        self.assertEqual(one_based[0], [[1, 1], [2, 1], [3, 2], [4, 3], [5, 4], [6, 5]])
        self.assertEqual(one_based[1], [[1, 2], [2, 6], [3, 6], [4, 7], [5, 8], [6, 9]])
        self.assertAlmostEqual(sp["train_fraction_before_purge"], 1 - 2 / 6, places=6)

    def test_counts_and_coverage(self):
        for n_groups in range(2, 9):
            for k in range(1, n_groups):
                sp = run_ok(self, {"fixed_horizon": {"n_observations": 4 * n_groups, "horizon": 0},
                                   "split": {"scheme": "cpcv", "n_groups": n_groups,
                                             "n_test_groups": k}})["split"]
                self.assertEqual(sp["n_splits"], math.comb(n_groups, k))
                self.assertEqual(sp["n_paths"], k * math.comb(n_groups, k) // n_groups)
                for path in sp["paths"]:
                    self.assertEqual(sorted(g for g, _ in path), list(range(n_groups)))
                used = [tuple(x) for path in sp["paths"] for x in path]
                self.assertEqual(len(used), len(set(used)))

    def test_book_group_sizes_and_purge(self):
        # T = 23, N = 5: groups of floor(23/5) = 4, the last one 7
        out = run_ok(self, {"fixed_horizon": {"n_observations": 23, "horizon": 2},
                            "split": {"scheme": "cpcv", "n_groups": 5, "n_test_groups": 2,
                                      "embargo": {"observations": 1}, "return_indices": True}})
        self.assertEqual(out["split"]["groups"], [[0, 3], [4, 7], [8, 11], [12, 15], [16, 22]])
        starts = list(range(23))
        ends = [s + 2 for s in starts]
        groups = [(0, 3), (4, 7), (8, 11), (12, 15), (16, 22)]
        for combo, sp in zip(combinations(range(5), 2), out["split"]["splits"]):
            exp = brute_train(starts, ends, [groups[j] for j in combo], emb_obs=1)
            self.assertEqual(expand(sp["train_ranges"]), exp)
            self.assertEqual(sp["test_groups"], list(combo))

    def test_warns_when_test_is_most_of_the_data(self):
        out = run_ok(self, {"fixed_horizon": {"n_observations": 40, "horizon": 0},
                            "split": {"scheme": "cpcv", "n_groups": 5, "n_test_groups": 3}})
        self.assertTrue(any("less than half" in w for w in out["warnings"]))


class AuditTests(unittest.TestCase):
    def test_own_splits_are_clean(self):
        fh = {"n_observations": 200, "horizon": 6}
        out = run_ok(self, {"fixed_horizon": fh,
                            "split": {"scheme": "kfold", "n_splits": 5,
                                      "embargo": {"observations": 4}, "return_indices": True}})
        splits = [{"train": expand(s["train_ranges"]), "test": expand(s["test_ranges"])}
                  for s in out["split"]["splits"]]
        audit = run_ok(self, {"fixed_horizon": fh,
                              "audit": {"splits": splits, "embargo": {"observations": 4}}})
        self.assertEqual(audit["audit"]["n_leaking_splits"], 0)
        self.assertEqual(audit["warnings"], [])

    def test_plain_kfold_leaks_at_both_edges(self):
        n, h = 100, 3
        splits = []
        for lo, hi in folds(n, 4):
            test = list(range(lo, hi + 1))
            splits.append({"train": [p for p in range(n) if p < lo or p > hi], "test": test})
        out = run_ok(self, {"fixed_horizon": {"n_observations": n, "horizon": h},
                            "audit": {"splits": splits}})
        counts = [s["train_overlapping_test"]["count"] for s in out["audit"]["splits"]]
        self.assertEqual(counts, [3, 6, 6, 3])
        self.assertEqual(out["audit"]["splits"][1]["train_overlapping_test"]["first"], [22, 23, 24, 50, 51])

    def test_scattered_test_set_flagged(self):
        n = 60
        test = list(range(0, n, 5))
        splits = [{"train": [p for p in range(n) if p % 5], "test": test}]
        out = run_ok(self, {"fixed_horizon": {"n_observations": n, "horizon": 4},
                            "audit": {"splits": splits}})
        sp = out["audit"]["splits"][0]
        self.assertEqual(sp["test_blocks"], 12)
        self.assertEqual(sp["clean_train"], 0)      # every label reaches a test bar
        self.assertTrue(any("shuffled" in w for w in out["warnings"]))

    def test_same_observation_in_train_and_test(self):
        splits = [{"train": [0, 1, 2, 9], "test": [7, 8, 9]}]
        out = run_ok(self, {"fixed_horizon": {"n_observations": 10, "horizon": 0},
                            "audit": {"splits": splits}})
        self.assertEqual(out["audit"]["splits"][0]["in_train_and_test"], {"count": 1, "first": [9]})
        self.assertTrue(out["audit"]["splits"][0]["leak"])


class InputTests(unittest.TestCase):
    def test_refusals(self):
        fh = {"n_observations": 10, "horizon": 1}
        refused(self, {"fixed_horizon": fh}, "'split' and/or 'audit'")
        refused(self, {"fixed_horizon": fh, "split": {"scheme": "kfold", "n_splits": 2}, "x": 1},
                "unknown key")
        refused(self, {"labels": {"start": [0, 2, 1], "end": [1, 3, 4]},
                       "split": {"scheme": "kfold", "n_splits": 2}}, "not in time order")
        refused(self, {"labels": {"start": [0, 2], "end": [1, 1]},
                       "split": {"scheme": "kfold", "n_splits": 2}}, "ends before it starts")
        refused(self, {"labels": {"start": [0, "2026-01-01T00:00:00Z"], "end": [1, 2]},
                       "split": {"scheme": "kfold", "n_splits": 2}}, "mix of numbers")
        refused(self, {"labels": {"start": ["2026-01-01T00:00:00", "2026-01-01T01:00:00"],
                                  "end": ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"]},
                       "split": {"scheme": "kfold", "n_splits": 2}}, "no UTC offset")
        refused(self, {"fixed_horizon": fh, "split": {"scheme": "kfold", "n_splits": 2,
                                                      "embargo": {"fraction": 1.5}}}, "[0, 1)")
        refused(self, {"fixed_horizon": fh, "split": {"scheme": "cpcv", "n_groups": 4,
                                                      "n_test_groups": 4}}, "less than n_groups")
        refused(self, {"fixed_horizon": fh, "split": {"scheme": "kfold", "n_splits": 2,
                                                      "n_groups": 3}}, "not used by scheme")
        refused(self, {"fixed_horizon": fh, "audit": {"splits": [{"train": [0], "test": [10]}]}},
                "only 10 observations")
        refused(self, {"fixed_horizon": {"n_observations": 100, "horizon": 0},
                       "split": {"scheme": "cpcv", "n_groups": 30, "n_test_groups": 10}},
                "at most")

    def test_span_and_fold_warnings(self):
        out = run_ok(self, {"fixed_horizon": {"n_observations": 100, "horizon": 20},
                            "split": {"scheme": "kfold", "n_splits": 10}})
        self.assertEqual(out["observations"]["label_span_in_observations"], {"median": 20, "max": 20})
        text = " ".join(out["warnings"])
        self.assertIn("No embargo", text)
        self.assertIn("no longer than a typical label", text)
        self.assertIn("removed up to", text)


if __name__ == "__main__":
    unittest.main()
