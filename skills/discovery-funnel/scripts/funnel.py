#!/usr/bin/env python3
"""Stage-by-stage attrition of a signal search, and a rule-versus-controls comparison.

Reads one JSON object on stdin and writes one JSON object on stdout.
Standard library only. Sections (at least one required):

"funnel": {
    "stages": ["eligible", "proposed", "scored", "selected", "traded"],   # in pipeline order
    "candidates": [
        {"id": "r1", "reached": "scored", "drop_reason": "score_below_threshold"},
        {"id": "r2", "reached": "traded"}                    # reached the last stage
    ],
    "track": ["r1"]                                          # optional: ids to trace
}
    "reached" is the LAST stage the candidate passed. Candidates that did not reach the
    final stage should carry a drop_reason; missing reasons are counted as "unrecorded".

"controls": {
    "baseline": "parent",
    "arms": {"rule": [0.004, -0.002, ...], "parent": [...], "single_condition": [...]}
}
    Each arm is the list of per-trade net returns that arm produced on the SAME
    opportunity set and period, with the same costs and exit. Reports n, mean, total
    and Welch's t for each arm's mean against the baseline arm.
"""

from __future__ import annotations

import json
import math
import sys


def _finite(x, field):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"{field} must be a finite number")
    return float(x)


def funnel(section: dict) -> dict:
    stages = section.get("stages")
    if (not isinstance(stages, list) or len(stages) < 2
            or not all(isinstance(s, str) and s for s in stages) or len(set(stages)) != len(stages)):
        raise ValueError("funnel.stages must be a list of at least 2 unique stage names")
    index = {s: i for i, s in enumerate(stages)}
    cands = section.get("candidates")
    if not isinstance(cands, list) or not cands:
        raise ValueError("funnel.candidates must be a non-empty list")

    reached_idx, by_id = {}, {}
    for i, c in enumerate(cands):
        field = f"funnel.candidates[{i}]"
        cid = c.get("id")
        if cid is None or cid in by_id:
            raise ValueError(f"{field}: id is required and must be unique")
        stage = c.get("reached")
        if stage not in index:
            raise ValueError(f"{field}: reached must be one of {stages}")
        by_id[cid] = c
        reached_idx[cid] = index[stage]

    last = len(stages) - 1
    rows = []
    for k, stage in enumerate(stages):
        at_least = [cid for cid, r in reached_idx.items() if r >= k]
        row = {"stage": stage, "count": len(at_least)}
        if k > 0:
            prev = rows[-1]["count"]
            row["conversion_from_previous"] = len(at_least) / prev if prev else None
        if k < last:
            dropped = [cid for cid, r in reached_idx.items() if r == k]
            reasons = {}
            for cid in dropped:
                reason = by_id[cid].get("drop_reason") or "unrecorded"
                reasons[reason] = reasons.get(reason, 0) + 1
            row["dropped_after"] = len(dropped)
            row["drop_reasons"] = reasons
        rows.append(row)

    out = {"stages": rows,
           "overall_conversion": rows[-1]["count"] / rows[0]["count"] if rows[0]["count"] else None}

    track = section.get("track") or []
    if not isinstance(track, list):
        raise ValueError("funnel.track must be a list of ids")
    traced = []
    for cid in track:
        if cid not in by_id:
            traced.append({"id": cid, "status": "not in candidate list"})
            continue
        r = reached_idx[cid]
        traced.append({"id": cid, "last_stage": stages[r],
                       "status": "survived" if r == last else "dropped",
                       "dropped_before": stages[r + 1] if r < last else None,
                       "drop_reason": None if r == last else (by_id[cid].get("drop_reason") or "unrecorded")})
    if traced:
        out["traced"] = traced
    return out


def _summary(xs):
    n = len(xs)
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / (n - 1) if n > 1 else None
    return {"n": n, "mean": mean, "total": sum(xs), "var": var}


def controls(section: dict) -> dict:
    arms = section.get("arms")
    if not isinstance(arms, dict) or len(arms) < 2:
        raise ValueError("controls.arms must map at least 2 arm names to return lists")
    base = section.get("baseline")
    if base not in arms:
        raise ValueError("controls.baseline must name one of the arms")
    stats = {}
    for name, xs in arms.items():
        if not isinstance(xs, list) or not xs:
            raise ValueError(f"controls.arms[{name!r}] must be a non-empty list")
        stats[name] = _summary([_finite(x, f"controls.arms[{name!r}][]") for x in xs])

    b = stats[base]
    result = {}
    for name, s in stats.items():
        row = {"n": s["n"], "mean": s["mean"], "total": s["total"]}
        if name != base:
            row["mean_minus_baseline"] = s["mean"] - b["mean"]
            row["total_minus_baseline"] = s["total"] - b["total"]
            if s["var"] is not None and b["var"] is not None:
                se2 = s["var"] / s["n"] + b["var"] / b["n"]
                row["welch_t_vs_baseline"] = (s["mean"] - b["mean"]) / math.sqrt(se2) if se2 > 0 else None
                num = se2 ** 2
                den = (s["var"] / s["n"]) ** 2 / (s["n"] - 1) + (b["var"] / b["n"]) ** 2 / (b["n"] - 1)
                row["welch_df"] = num / den if den > 0 else None
            else:
                row["welch_t_vs_baseline"] = None
                row["welch_df"] = None
        result[name] = row
    return {"baseline": base, "arms": result,
            "note": "Welch t treats trades as independent; overlapping or same-time trades "
                    "make it optimistic. Compare totals as well as means."}


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            raise ValueError("input must be a JSON object")
        out = {}
        if "funnel" in payload:
            out["funnel"] = funnel(payload["funnel"])
        if "controls" in payload:
            out["controls"] = controls(payload["controls"])
        if not out:
            raise ValueError("provide a 'funnel' and/or 'controls' section")
    except (ValueError, TypeError, AttributeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
