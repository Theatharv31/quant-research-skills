#!/usr/bin/env python3
"""Purged and embargoed cross-validation splits, and a leakage audit of splits.

Reads one JSON object on stdin and writes one JSON object on stdout.
Standard library only.  Follows López de Prado (2018), Advances in Financial
Machine Learning, ch. 7 (purged k-fold CV, embargo) and ch. 12 (walk-forward,
combinatorial purged CV).

Observations are labels that span time.  Give them in time order of their
start, in one of two ways:

  "labels": {"start": [...], "end": [...]}
      start/end of each label (end >= start).  Numbers in any one unit (bar
      index, epoch seconds), or ISO 8601 strings with a UTC offset, or epoch
      objects {"epoch": 1740816000000, "unit": "ms"}.  Don't mix numbers with
      timestamps.  Timestamps are converted to seconds.
  "fixed_horizon": {"n_observations": T, "horizon": h}
      label i spans bars [i, i + h] (the last labels may run past the data).

Optional, for both sections:
  "endpoint_overlap": true   labels that only touch (one ends exactly where
      the other starts) count as overlapping and are purged.  AFML Snippet
      7.1 does this; Snippet 7.3 keeps them.  Set false only when a label
      ending at t shares no information with a label starting at t (e.g.
      close-to-close returns).

Sections (at least one):

"split": {
  "scheme": "kfold" | "walk_forward" | "cpcv",
  "n_splits": k,                 kfold and walk_forward: number of contiguous
                                 test folds (numpy array_split sizes, as in
                                 Snippet 7.3)
  "n_groups": N, "n_test_groups": k,   cpcv only (book 12.4: the first N-1
                                 groups have floor(T/N) observations)
  "embargo": {"observations": n} | {"fraction": f} | {"duration": d},
                                 kfold and cpcv.  fraction: int(T*f)
                                 observations, as in Snippet 7.3.  duration:
                                 in the unit of the label times (seconds for
                                 timestamps).  Default: no embargo.
  "max_train": n,                walk_forward only: keep the latest n
                                 training observations (rolling window)
  "return_indices": false        add train_ranges/test_ranges per split:
                                 inclusive [first, last] position runs
}

"audit": {
  "splits": [{"train": [positions], "test": [positions]}, ...],
  "embargo": same as above (optional)
}
  Checks each given split, e.g. from scikit-learn:
  [{"train": tr.tolist(), "test": te.tolist()} for tr, te in cv.split(X)]

Output: "observations" (count, label span in observations), then "split"
and/or "audit" results, and "warnings".  Errors: {"error": ...} on stderr,
exit code 2.
"""

from __future__ import annotations

import bisect
import json
import math
import sys
from datetime import datetime, timezone
from itertools import combinations

_UNIT_NS = {"s": 1_000_000_000, "ms": 1_000_000, "us": 1_000, "ns": 1}
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
MAX_OBS = 2_000_000
MAX_SPLITS = 10_000
MAX_LISTED = 5


class InputError(ValueError):
    pass


def _refuse_unknown(obj: dict, allowed: set, where: str) -> None:
    extra = sorted(set(obj) - allowed)
    if extra:
        raise InputError(f"{where}: unknown key(s) {extra}; allowed: {sorted(allowed)}")


def _int(value, field: str, lo: int | None = None) -> int:
    if isinstance(value, bool):
        raise InputError(f"{field}: expected an integer, got a boolean")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int):
        raise InputError(f"{field}: expected an integer, got {value!r}")
    if lo is not None and value < lo:
        raise InputError(f"{field}: must be >= {lo}, got {value}")
    return value


def _timestamp(value, field: str) -> float:
    """Seconds since the Unix epoch, from ISO text with offset or an epoch object."""
    if isinstance(value, dict):
        if set(value) != {"epoch", "unit"}:
            raise InputError(f"{field}: epoch object needs exactly 'epoch' and 'unit'")
        epoch, unit = value["epoch"], value["unit"]
        if isinstance(epoch, bool) or not isinstance(epoch, int):
            raise InputError(f"{field}: epoch must be an integer")
        if unit not in _UNIT_NS:
            raise InputError(f"{field}: unit must be one of {sorted(_UNIT_NS)}")
        return epoch * _UNIT_NS[unit] / 1e9
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise InputError(f"{field}: not ISO 8601: {value!r}") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise InputError(f"{field}: timestamp {value!r} has no UTC offset")
    return (dt - _EPOCH).total_seconds()


def _times(values, field: str):
    if not isinstance(values, list) or not values:
        raise InputError(f"{field}: must be a non-empty list")
    out, kinds = [], set()
    for i, v in enumerate(values):
        f = f"{field}[{i}]"
        if isinstance(v, bool) or v is None:
            raise InputError(f"{f}: expected a number or timestamp, got {v!r}")
        if isinstance(v, (int, float)):
            if not math.isfinite(v):
                raise InputError(f"{f}: not finite")
            kinds.add("number")
            out.append(float(v))
        elif isinstance(v, (str, dict)):
            kinds.add("timestamp")
            out.append(_timestamp(v, f))
        else:
            raise InputError(f"{f}: expected a number or timestamp, got {v!r}")
    return out, kinds


def parse_observations(payload: dict):
    has_labels, has_fixed = "labels" in payload, "fixed_horizon" in payload
    if has_labels == has_fixed:
        raise InputError("give exactly one of 'labels' or 'fixed_horizon'")
    if has_fixed:
        fh = payload["fixed_horizon"]
        if not isinstance(fh, dict):
            raise InputError("fixed_horizon: must be an object")
        _refuse_unknown(fh, {"n_observations", "horizon"}, "fixed_horizon")
        n = _int(fh.get("n_observations"), "fixed_horizon.n_observations", 2)
        h = _int(fh.get("horizon"), "fixed_horizon.horizon", 0)
        if n > MAX_OBS:
            raise InputError(f"fixed_horizon.n_observations: at most {MAX_OBS}")
        starts = [float(i) for i in range(n)]
        return starts, [s + h for s in starts], "bars"
    lab = payload["labels"]
    if not isinstance(lab, dict):
        raise InputError("labels: must be an object with 'start' and 'end' lists")
    _refuse_unknown(lab, {"start", "end"}, "labels")
    if "start" not in lab or "end" not in lab:
        raise InputError("labels: needs both 'start' and 'end'")
    starts, k1 = _times(lab["start"], "labels.start")
    ends, k2 = _times(lab["end"], "labels.end")
    if len(starts) != len(ends):
        raise InputError(f"labels: start has {len(starts)} entries, end has {len(ends)}")
    if len(starts) < 2:
        raise InputError("labels: need at least 2 observations")
    if len(starts) > MAX_OBS:
        raise InputError(f"labels: at most {MAX_OBS} observations")
    kinds = k1 | k2
    if len(kinds) > 1:
        raise InputError("labels: mix of numbers and timestamps; use one kind")
    for i in range(len(starts)):
        if ends[i] < starts[i]:
            raise InputError(f"labels: observation {i} ends before it starts")
        if i and starts[i] < starts[i - 1]:
            raise InputError(f"labels.start: not in time order at position {i}; "
                             "sort observations by label start first (the folds "
                             "are contiguous blocks in that order)")
    unit = "seconds" if kinds == {"timestamp"} else "input units"
    return starts, ends, unit


def parse_embargo(spec, field: str, n: int):
    """Return ('obs', count) or ('duration', d) or None."""
    if spec is None:
        return None
    if not isinstance(spec, dict) or len(spec) != 1:
        raise InputError(f"{field}: give one of {{'observations': n}}, "
                         "{'fraction': f}, {'duration': d}")
    (key, val), = spec.items()
    if key == "observations":
        return ("obs", _int(val, f"{field}.observations", 0))
    if key == "fraction":
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not 0 <= val < 1:
            raise InputError(f"{field}.fraction: must be a number in [0, 1)")
        return ("obs", int(n * val))
    if key == "duration":
        if isinstance(val, bool) or not isinstance(val, (int, float)) \
                or not math.isfinite(val) or val < 0:
            raise InputError(f"{field}.duration: must be a non-negative number")
        return ("duration", float(val))
    raise InputError(f"{field}: unknown key {key!r}; use observations, fraction or duration")


def span_in_observations(starts, ends):
    """For each label, how many later observations start while it is open."""
    n = len(starts)
    return [bisect.bisect_right(starts, ends[i], i + 1) - i - 1 for i in range(n)]


def _median(xs):
    s = sorted(xs)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


def _ranges(positions):
    out = []
    for p in positions:
        if out and p == out[-1][1] + 1:
            out[-1][1] = p
        else:
            out.append([p, p])
    return out


def array_split(n, k):
    """numpy.array_split sizes: the first n % k folds get one extra."""
    q, r = divmod(n, k)
    bounds, lo = [], 0
    for i in range(k):
        hi = lo + q + (1 if i < r else 0)
        bounds.append((lo, hi - 1))
        lo = hi
    return bounds


def book_groups(n, g):
    """AFML 12.4.1: groups 1..N-1 of floor(T/N) observations, the rest in N."""
    q = n // g
    bounds = [(i * q, (i + 1) * q - 1) for i in range(g - 1)]
    bounds.append(((g - 1) * q, n - 1))
    return bounds


def build_train(starts, ends, blocks, embargo, endpoint, candidates=None):
    """Purge and embargo training candidates around contiguous test blocks.

    Each block [lo, hi] of positions is tested as one window
    [start[lo], max end in the block] (AFML Snippet 7.3).  A candidate is
    purged if its label overlaps any window.  The embargo drops the next
    candidates after each window: n observations counted from the first
    position starting at or after the window's end (Snippet 7.3), or those
    starting within `duration` of it.
    Returns (train, purged, embargoed) sorted position lists."""
    n = len(starts)
    in_test = bytearray(n)
    windows = []
    for lo, hi in blocks:
        for p in range(lo, hi + 1):
            in_test[p] = 1
        windows.append((starts[lo], max(ends[lo:hi + 1]), hi))
    if candidates is None:
        candidates = [p for p in range(n) if not in_test[p]]
    order = sorted(windows)
    w_a = [w[0] for w in order]
    pref_b, m = [], -math.inf
    for w in order:
        m = max(m, w[1])
        pref_b.append(m)
    purged = set()
    for p in candidates:
        if in_test[p]:
            continue
        s, e = starts[p], ends[p]
        if endpoint:
            j = bisect.bisect_right(w_a, e) - 1
            if j >= 0 and pref_b[j] >= s:
                purged.add(p)
        else:
            j = bisect.bisect_left(w_a, e) - 1
            if j >= 0 and pref_b[j] > s:
                purged.add(p)
    embargoed = set()
    if embargo is not None:
        kind, val = embargo
        for a, b, hi in windows:
            begin = bisect.bisect_right(starts, b) if endpoint else bisect.bisect_left(starts, b)
            begin = max(begin, hi + 1)
            if kind == "obs":
                stop = min(n, begin + val)
            else:
                stop = bisect.bisect_right(starts, b + val)
            for p in range(begin, stop):
                if not in_test[p] and p not in purged:
                    embargoed.add(p)
    cand = set(candidates)
    train = [p for p in sorted(cand) if not in_test[p] and p not in purged and p not in embargoed]
    return train, sorted(purged & cand), sorted(embargoed & cand)


def _split_record(i, blocks, starts, ends, train, purged, embargoed, with_idx, extra=None):
    test = [p for lo, hi in blocks for p in range(lo, hi + 1)]
    rec = {"split": i}
    if extra:
        rec.update(extra)
    rec.update({
        "test_positions": [[lo, hi] for lo, hi in blocks],
        "test_windows": [[starts[lo], max(ends[lo:hi + 1])] for lo, hi in blocks],
        "n_test": len(test), "n_train": len(train),
        "n_purged": len(purged), "n_embargoed": len(embargoed),
    })
    if with_idx:
        rec["train_ranges"] = _ranges(train)
        rec["test_ranges"] = _ranges(test)
    return rec


def run_split(sec, starts, ends, endpoint, warnings):
    if not isinstance(sec, dict):
        raise InputError("split: must be an object")
    _refuse_unknown(sec, {"scheme", "n_splits", "n_groups", "n_test_groups", "embargo",
                          "max_train", "return_indices"}, "split")
    n = len(starts)
    scheme = sec.get("scheme")
    if scheme not in ("kfold", "walk_forward", "cpcv"):
        raise InputError("split.scheme: one of 'kfold', 'walk_forward', 'cpcv'")
    with_idx = sec.get("return_indices", False)
    if not isinstance(with_idx, bool):
        raise InputError("split.return_indices: must be true or false")
    embargo = parse_embargo(sec.get("embargo"), "split.embargo", n)
    allowed = {"kfold": {"n_splits", "embargo"}, "walk_forward": {"n_splits", "max_train"},
               "cpcv": {"n_groups", "n_test_groups", "embargo"}}[scheme]
    for key in ("n_splits", "n_groups", "n_test_groups", "embargo", "max_train"):
        if key in sec and key not in allowed:
            raise InputError(f"split.{key}: not used by scheme {scheme!r}"
                             + ("; walk-forward needs no embargo (AFML 12.2)" if key == "embargo" else ""))
    out = {"scheme": scheme, "splits": []}
    if scheme in ("kfold", "walk_forward"):
        k = _int(sec.get("n_splits"), "split.n_splits", 2)
        if k > n:
            raise InputError(f"split.n_splits: {k} folds for {n} observations")
        folds = array_split(n, k)
        if scheme == "kfold":
            for i, blk in enumerate(folds):
                tr, pu, em = build_train(starts, ends, [blk], embargo, endpoint)
                out["splits"].append(_split_record(i, [blk], starts, ends, tr, pu, em, with_idx))
        else:
            max_train = sec.get("max_train")
            if max_train is not None:
                max_train = _int(max_train, "split.max_train", 1)
            for i, (lo, hi) in enumerate(folds[1:], start=1):
                a = starts[lo]
                before = list(range(lo))
                if endpoint:
                    tr = [p for p in before if ends[p] < a]
                else:
                    tr = [p for p in before if ends[p] <= a]
                kept = set(tr)
                pu = [p for p in before if p not in kept]
                dropped_old = 0
                if max_train is not None and len(tr) > max_train:
                    dropped_old = len(tr) - max_train
                    tr = tr[-max_train:]
                rec = _split_record(i, [(lo, hi)], starts, ends, tr, pu, [], with_idx)
                rec["n_dropped_by_max_train"] = dropped_old
                out["splits"].append(rec)
            warnings.append(f"Walk-forward: fold 0 ({folds[0][1] + 1} observations) has no past "
                            "to train on and is never tested; later decisions use more data than "
                            "earlier ones (AFML 12.2.1).")
    else:
        g = _int(sec.get("n_groups"), "split.n_groups", 2)
        k = _int(sec.get("n_test_groups"), "split.n_test_groups", 1)
        if g > n:
            raise InputError(f"split.n_groups: {g} groups for {n} observations")
        if k >= g:
            raise InputError("split.n_test_groups: must be less than n_groups")
        n_combos = math.comb(g, k)
        if n_combos > MAX_SPLITS:
            raise InputError(f"split: C({g},{k}) = {n_combos} splits; at most {MAX_SPLITS}")
        groups = book_groups(n, g)
        combos = list(combinations(range(g), k))
        for i, combo in enumerate(combos):
            blocks = [groups[j] for j in combo]
            tr, pu, em = build_train(starts, ends, blocks, embargo, endpoint)
            out["splits"].append(_split_record(i, blocks, starts, ends, tr, pu, em, with_idx,
                                               {"test_groups": list(combo)}))
        n_paths = math.comb(g - 1, k - 1)
        paths = [[] for _ in range(n_paths)]
        for grp in range(g):
            used = [i for i, c in enumerate(combos) if grp in c]
            for p, split_i in enumerate(used):
                paths[p].append([grp, split_i])
        out["groups"] = [[lo, hi] for lo, hi in groups]
        out["n_paths"] = n_paths
        out["paths"] = paths
        out["train_fraction_before_purge"] = round(1 - k / g, 6)
        if k > g / 2:
            warnings.append(f"CPCV with {k} of {g} groups in test trains on less than half "
                            "the data; the book assumes n_test_groups <= n_groups/2 (12.4.1).")
    splits = out["splits"]
    out["n_splits"] = len(splits)
    fr = [s["n_train"] / n for s in splits]
    lost = [(s["n_purged"] + s["n_embargoed"]) / max(1, n - s["n_test"]) for s in splits]
    out["train_fraction"] = {"min": round(min(fr), 6), "mean": round(sum(fr) / len(fr), 6)}
    out["lost_to_purge_and_embargo"] = {"max": round(max(lost), 6),
                                        "mean": round(sum(lost) / len(lost), 6)}
    if embargo is None and scheme != "walk_forward":
        warnings.append("No embargo. Purging removes training labels that overlap the test "
                        "labels; an embargo also drops training observations right after each "
                        "test window, for features with memory beyond the label (AFML 7.4.2). "
                        "The book suggests about 1% of observations as a start.")
    if max(lost) > 0.2:
        warnings.append(f"Purging and embargo removed up to {max(lost):.0%} of a training set: "
                        "labels are long relative to the folds. Use fewer folds or shorter labels.")
    return out


def run_audit(sec, starts, ends, endpoint, warnings):
    if not isinstance(sec, dict):
        raise InputError("audit: must be an object")
    _refuse_unknown(sec, {"splits", "embargo"}, "audit")
    n = len(starts)
    embargo = parse_embargo(sec.get("embargo"), "audit.embargo", n)
    splits = sec.get("splits")
    if not isinstance(splits, list) or not splits:
        raise InputError("audit.splits: must be a non-empty list of {train, test}")
    results, any_leak, any_shuffled = [], False, False
    for i, sp in enumerate(splits):
        f = f"audit.splits[{i}]"
        if not isinstance(sp, dict):
            raise InputError(f"{f}: must be an object with 'train' and 'test'")
        _refuse_unknown(sp, {"train", "test"}, f)
        lists = {}
        for key in ("train", "test"):
            vals = sp.get(key)
            if not isinstance(vals, list) or not vals:
                raise InputError(f"{f}.{key}: must be a non-empty list of positions")
            seen = set()
            for j, v in enumerate(vals):
                v = _int(v, f"{f}.{key}[{j}]", 0)
                if v >= n:
                    raise InputError(f"{f}.{key}[{j}]: position {v} but only {n} observations")
                seen.add(v)
            lists[key] = sorted(seen)
        train, test = lists["train"], lists["test"]
        test_set = set(test)
        both = [p for p in train if p in test_set]
        blocks = [tuple(r) for r in _ranges(test)]
        cand = [p for p in train if p not in test_set]
        keep, pu, em = build_train(starts, ends, blocks, embargo, endpoint, candidates=cand)
        last_test_start = starts[test[-1]]
        rec = {
            "split": i, "n_train": len(train), "n_test": len(test),
            "test_blocks": len(blocks),
            "in_train_and_test": {"count": len(both), "first": both[:MAX_LISTED]},
            "train_overlapping_test": {"count": len(pu), "first": pu[:MAX_LISTED]},
            "train_after_test": sum(1 for p in cand if starts[p] > last_test_start),
        }
        if embargo is not None:
            rec["train_in_embargo"] = {"count": len(em), "first": em[:MAX_LISTED]}
        rec["clean_train"] = len(keep)
        leak = bool(both or pu or (embargo is not None and em))
        rec["leak"] = leak
        any_leak |= leak
        if len(blocks) > 1 and len(blocks) > len(test) / 2:
            any_shuffled = True
        results.append(rec)
    if any_leak:
        warnings.append("Leakage: some training observations are in the test set, overlap a "
                        "test label, or sit in the embargo. Rebuild the splits with the 'split' "
                        "section, or drop the listed positions.")
    if any_shuffled:
        warnings.append("Test sets are scattered, not contiguous blocks: this looks like "
                        "shuffled k-fold. With overlapping labels it leaks through the "
                        "neighbours of every test observation (AFML 7.3, exercise 7.1).")
    return {"splits": results, "n_leaking_splits": sum(r["leak"] for r in results)}


def main(payload) -> dict:
    if not isinstance(payload, dict):
        raise InputError("input must be a JSON object")
    _refuse_unknown(payload, {"labels", "fixed_horizon", "endpoint_overlap", "split", "audit"},
                    "input")
    if "split" not in payload and "audit" not in payload:
        raise InputError("provide a 'split' and/or 'audit' section")
    endpoint = payload.get("endpoint_overlap", True)
    if not isinstance(endpoint, bool):
        raise InputError("endpoint_overlap: must be true or false")
    starts, ends, unit = parse_observations(payload)
    span = span_in_observations(starts, ends)
    warnings: list = []
    out = {"observations": {
        "count": len(starts), "time_unit": unit,
        "label_span_in_observations": {"median": _median(span), "max": max(span)},
    }}
    if "split" in payload:
        out["split"] = run_split(payload["split"], starts, ends, endpoint, warnings)
        tests = [s["n_test"] for s in out["split"]["splits"]]
        if tests and _median(span) >= min(tests):
            warnings.append("A test fold is no longer than a typical label: most of each "
                            "neighbouring fold gets purged. Use fewer folds.")
    if "audit" in payload:
        out["audit"] = run_audit(payload["audit"], starts, ends, endpoint, warnings)
    out["warnings"] = warnings
    return out


if __name__ == "__main__":
    try:
        data = json.load(sys.stdin)
        result = main(data)
    except (InputError, json.JSONDecodeError, OverflowError) as exc:
        sys.stderr.write(json.dumps({"error": str(exc)}) + "\n")
        sys.exit(2)
    json.dump(result, sys.stdout, indent=1)
    sys.stdout.write("\n")
