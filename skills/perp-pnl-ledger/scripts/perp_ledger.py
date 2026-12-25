#!/usr/bin/env python3
"""Perpetual-futures position P&L with price, fees and funding kept separate.

Reads one JSON object on stdin and writes one JSON object on stdout.
Standard library only. Timestamps: ISO 8601 with an offset, or
{"epoch": <int>, "unit": "s"|"ms"|"us"|"ns"}.

{
  "funding_interval_seconds": 28800,        # venue funding period (e.g. 3600 or 28800)
  "funding_anchor": "1970-01-01T00:00:00Z", # any one funding timestamp on the grid
  "funding_boundary": "start_inclusive",    # REQUIRED: "start_inclusive" -> entry <= t < exit
                                            #           "end_inclusive"   -> entry <  t <= exit
  "positions": [
    {"id": "p1", "asset": "BTC", "side": "long" | "short", "qty": 0.5,
     "entry_time": <ts>, "entry_price": 60000, "exit_time": <ts>, "exit_price": 61000,
     "entry_fee_bps": 4.5, "exit_fee_bps": 4.5}
  ],
  "funding": {"BTC": [{"time": <ts>, "rate": 0.0001, "mark_price": 60500}]}
}

Funding sign: with a positive rate longs pay and shorts receive, so the cash flow
for a position is  -sign * qty * mark_price * rate  (sign = +1 long, -1 short).
Check your venue's documentation for its exact boundary rule and price basis.

If any funding time on the grid inside the holding window has no record, funding
for that position is reported as null (unknown), never as zero, and the missing
times are listed. net_pnl is then null too; net_before_funding is always given.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone

_UNIT_NS = {"s": 1_000_000_000, "ms": 1_000_000, "us": 1_000, "ns": 1}
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_SEC = 1_000_000_000


def parse_ts(value, field: str) -> int:
    if isinstance(value, dict):
        if set(value) != {"epoch", "unit"}:
            raise ValueError(f"{field}: epoch object needs exactly 'epoch' and 'unit'")
        epoch, unit = value["epoch"], value["unit"]
        if isinstance(epoch, bool) or not isinstance(epoch, int) or unit not in _UNIT_NS:
            raise ValueError(f"{field}: epoch must be an integer and unit one of {sorted(_UNIT_NS)}")
        return epoch * _UNIT_NS[unit]
    if isinstance(value, str):
        text = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"{field}: not ISO 8601: {value!r}") from exc
        if dt.tzinfo is None or dt.utcoffset() is None:
            raise ValueError(f"{field}: timestamp {value!r} has no UTC offset")
        d = dt - _EPOCH
        return (d.days * 86_400 + d.seconds) * _SEC + d.microseconds * 1_000
    raise ValueError(f"{field}: expected ISO string with offset or epoch object")


def iso(ns: int) -> str:
    seconds, rem = divmod(ns, _SEC)
    dt = datetime.fromtimestamp(seconds, tz=timezone.utc)
    text = dt.strftime("%Y-%m-%dT%H:%M:%S")
    if rem:
        text += f".{rem:09d}".rstrip("0")
    return text + "Z"


def _pos_number(x, field: str, allow_zero: bool = False) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"{field} must be a finite number")
    if x < 0 or (x == 0 and not allow_zero):
        raise ValueError(f"{field} must be {'>= 0' if allow_zero else '> 0'}")
    return float(x)


def grid_times(start: int, end: int, anchor: int, step: int, boundary: str):
    """Funding times on the grid that a position held over [start, end] is exposed to."""
    # Exact integer arithmetic: nanosecond timestamps exceed float precision.
    if boundary == "start_inclusive":
        t = anchor - ((anchor - start) // step) * step       # first grid time >= start
        in_window = lambda x: x < end
    else:
        t = anchor + ((start - anchor) // step) * step + step  # first grid time > start
        in_window = lambda x: x <= end
    times = []
    while in_window(t):
        times.append(t)
        t += step
    return times


def run(payload: dict) -> dict:
    step_s = payload.get("funding_interval_seconds")
    if isinstance(step_s, bool) or not isinstance(step_s, int) or step_s <= 0:
        raise ValueError("funding_interval_seconds must be a positive integer")
    step = step_s * _SEC
    anchor = parse_ts(payload.get("funding_anchor", "1970-01-01T00:00:00Z"), "funding_anchor")
    boundary = payload.get("funding_boundary")
    if boundary not in ("start_inclusive", "end_inclusive"):
        raise ValueError("funding_boundary is required: 'start_inclusive' or 'end_inclusive'")

    funding = {}
    for asset, records in (payload.get("funding") or {}).items():
        table = {}
        for j, r in enumerate(records):
            field = f"funding[{asset!r}][{j}]"
            t = parse_ts(r.get("time"), f"{field}.time")
            if (t - anchor) % step:
                raise ValueError(f"{field}: time {iso(t)} is not on the funding grid")
            if t in table:
                raise ValueError(f"{field}: duplicate funding time {iso(t)}")
            rate = r.get("rate")
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate):
                raise ValueError(f"{field}.rate must be a finite number")
            table[t] = (float(rate), _pos_number(r.get("mark_price"), f"{field}.mark_price"))
        funding[asset] = table

    positions = payload.get("positions")
    if not isinstance(positions, list) or not positions:
        raise ValueError("positions must be a non-empty list")

    results, seen = [], set()
    totals = {"price_pnl": 0.0, "fees": 0.0, "net_before_funding": 0.0}
    funding_total, funding_known = 0.0, True
    for i, p in enumerate(positions):
        field = f"positions[{i}]"
        pid = p.get("id")
        if pid is None or pid in seen:
            raise ValueError(f"{field}: id is required and must be unique")
        seen.add(pid)
        side = p.get("side")
        if side not in ("long", "short"):
            raise ValueError(f"{field}: side must be 'long' or 'short'")
        sign = 1.0 if side == "long" else -1.0
        asset = p.get("asset")
        if not isinstance(asset, str) or not asset:
            raise ValueError(f"{field}: asset is required")
        qty = _pos_number(p.get("qty"), f"{field}.qty")
        t0 = parse_ts(p.get("entry_time"), f"{field}.entry_time")
        t1 = parse_ts(p.get("exit_time"), f"{field}.exit_time")
        if t1 <= t0:
            raise ValueError(f"{field}: exit_time must be after entry_time")
        px0 = _pos_number(p.get("entry_price"), f"{field}.entry_price")
        px1 = _pos_number(p.get("exit_price"), f"{field}.exit_price")
        fee0 = _pos_number(p.get("entry_fee_bps"), f"{field}.entry_fee_bps", allow_zero=True)
        fee1 = _pos_number(p.get("exit_fee_bps"), f"{field}.exit_fee_bps", allow_zero=True)

        price_pnl = sign * qty * (px1 - px0)
        fees = qty * px0 * fee0 / 10_000 + qty * px1 * fee1 / 10_000
        due = grid_times(t0, t1, anchor, step, boundary)
        table = funding.get(asset, {})
        missing = [iso(t) for t in due if t not in table]
        if missing:
            fund = None
            funding_known = False
        else:
            fund = sum(-sign * qty * table[t][1] * table[t][0] for t in due)
            funding_total += fund

        net_before = price_pnl - fees
        totals["price_pnl"] += price_pnl
        totals["fees"] += fees
        totals["net_before_funding"] += net_before
        results.append({
            "id": pid, "asset": asset, "side": side,
            "holding_hours": (t1 - t0) / (3600 * _SEC),
            "price_pnl": price_pnl, "fees": fees, "net_before_funding": net_before,
            "funding_events": len(due), "funding": fund,
            "net_pnl": None if fund is None else net_before + fund,
            "missing_funding_times": missing,
        })

    totals["funding"] = funding_total if funding_known else None
    totals["net_pnl"] = totals["net_before_funding"] + funding_total if funding_known else None
    return {"settings": {"funding_interval_seconds": step_s, "funding_boundary": boundary,
                         "funding_anchor": iso(anchor)},
            "positions": results, "totals": totals}


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            raise ValueError("input must be a JSON object")
        out = run(payload)
    except (ValueError, TypeError, AttributeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
