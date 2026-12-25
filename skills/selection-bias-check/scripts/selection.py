#!/usr/bin/env python3
"""Multiple-testing corrections and selection-adjusted Sharpe ratios.

Reads one JSON object on stdin and writes one JSON object on stdout.
Standard library only. Sections (all optional, at least one required):

"pvalues": {"alpha": 0.05, "values": {"rule_a": 0.001, "rule_b": 0.02, ...}}
    Holm (1979) step-down, Benjamini-Hochberg (1995) step-up and Bonferroni.
    The family is exactly the supplied set. Include every tested variant,
    not only the ones that looked good.

"sharpe": {"returns": [...]}                      or
"sharpe": {"sr": 0.08, "n_obs": 500, "skew": -0.4, "kurtosis": 5.0}
    plus optional "sr_benchmark" (default 0) and, for the deflated ratio,
    "n_trials" (>= 2) and "sr_variance" (variance of the per-period Sharpe
    ratios across all trials). All Sharpe ratios are per period, NOT annualised,
    and must use the same sampling frequency as n_obs. Kurtosis is the
    non-excess fourth standardised moment (3.0 for a normal distribution).

    Probabilistic Sharpe Ratio (Bailey and Lopez de Prado, 2012):
        PSR(SR*) = Phi((SR - SR*) * sqrt(T - 1) / sqrt(1 - g3*SR + (g4 - 1)/4 * SR^2))
    Deflated Sharpe Ratio (Bailey and Lopez de Prado, 2014): PSR evaluated at
        SR0 = sqrt(V) * ((1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N e)))
"""

from __future__ import annotations

import json
import math
import sys
from statistics import NormalDist

EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


def _finite(x, field: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"{field} must be a finite number")
    return float(x)


def adjust_pvalues(section: dict) -> dict:
    alpha = _finite(section.get("alpha", 0.05), "pvalues.alpha")
    if not 0 < alpha < 1:
        raise ValueError("pvalues.alpha must be in (0, 1)")
    values = section.get("values")
    if not isinstance(values, dict) or not values:
        raise ValueError("pvalues.values must be a non-empty object of name -> p")
    items = []
    for name, p in values.items():
        p = _finite(p, f"pvalues.values[{name!r}]")
        if not 0 <= p <= 1:
            raise ValueError(f"pvalues.values[{name!r}] must be in [0, 1]")
        items.append((p, name))
    items.sort()
    m = len(items)

    # Holm: adjusted p_(i) = max_{j<=i} min(1, (m - j + 1) p_(j)), 1-based ranks
    holm, running = {}, 0.0
    for rank, (p, name) in enumerate(items, start=1):
        running = max(running, min(1.0, (m - rank + 1) * p))
        holm[name] = running

    # Benjamini-Hochberg: adjusted p_(i) = min_{j>=i} min(1, m p_(j) / j)
    bh, running = {}, 1.0
    for rank in range(m, 0, -1):
        p, name = items[rank - 1]
        running = min(running, min(1.0, m * p / rank))
        bh[name] = running

    bonf = {name: min(1.0, m * p) for p, name in items}

    def rejected(adj):
        return sorted((n for n, q in adj.items() if q <= alpha), key=lambda n: adj[n])

    return {
        "family_size": m,
        "alpha": alpha,
        "adjusted": {"holm": holm, "bh": bh, "bonferroni": bonf},
        "rejected": {"holm": rejected(holm), "bh": rejected(bh), "bonferroni": rejected(bonf)},
        "note": "Holm and Bonferroni control the family-wise error rate; BH controls the false "
                "discovery rate under independence or positive dependence. The family is only "
                "the supplied set.",
    }


def moments(returns) -> dict:
    if not isinstance(returns, list) or len(returns) < 3:
        raise ValueError("sharpe.returns needs at least 3 values")
    xs = [_finite(r, "sharpe.returns[]") for r in returns]
    n = len(xs)
    mean = sum(xs) / n
    dev = [x - mean for x in xs]
    m2 = sum(d * d for d in dev) / n
    if m2 == 0:
        raise ValueError("sharpe.returns has zero variance")
    m3 = sum(d ** 3 for d in dev) / n
    m4 = sum(d ** 4 for d in dev) / n
    sd = math.sqrt(sum(d * d for d in dev) / (n - 1))
    return {"sr": mean / sd, "n_obs": n, "skew": m3 / m2 ** 1.5, "kurtosis": m4 / m2 ** 2}


def psr(sr: float, sr_star: float, n_obs: int, skew: float, kurt: float) -> float:
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if denom <= 0:
        raise ValueError("PSR denominator is not positive; check skew, kurtosis and SR units")
    return _N.cdf((sr - sr_star) * math.sqrt(n_obs - 1) / math.sqrt(denom))


def expected_max_sr(n_trials: int, sr_variance: float) -> float:
    """Expected maximum of n_trials Sharpe estimates under a zero true Sharpe ratio."""
    return math.sqrt(sr_variance) * (
        (1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / n_trials)
        + EULER_GAMMA * _N.inv_cdf(1 - 1 / (n_trials * math.e))
    )


def sharpe_section(section: dict) -> dict:
    if "returns" in section:
        stats = moments(section["returns"])
        source = "returns"
    else:
        stats = {
            "sr": _finite(section.get("sr"), "sharpe.sr"),
            "n_obs": section.get("n_obs"),
            "skew": _finite(section.get("skew"), "sharpe.skew"),
            "kurtosis": _finite(section.get("kurtosis"), "sharpe.kurtosis"),
        }
        source = "summary"
    n_obs = stats["n_obs"]
    if isinstance(n_obs, bool) or not isinstance(n_obs, int) or n_obs < 2:
        raise ValueError("sharpe.n_obs must be an integer >= 2")
    if stats["kurtosis"] < 1:
        raise ValueError("sharpe.kurtosis must be >= 1 (non-excess; normal = 3)")

    sr_star = _finite(section.get("sr_benchmark", 0.0), "sharpe.sr_benchmark")
    out = {"source": source, **stats, "sr_benchmark": sr_star,
           "psr": psr(stats["sr"], sr_star, n_obs, stats["skew"], stats["kurtosis"])}

    if "n_trials" in section or "sr_variance" in section:
        n_trials = section.get("n_trials")
        if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 2:
            raise ValueError("sharpe.n_trials must be an integer >= 2")
        var = _finite(section.get("sr_variance"), "sharpe.sr_variance")
        if var < 0:
            raise ValueError("sharpe.sr_variance must be >= 0")
        sr0 = expected_max_sr(n_trials, var)
        out.update({
            "n_trials": n_trials,
            "sr_variance": var,
            "sr0_expected_max": sr0,
            "dsr": psr(stats["sr"], sr0, n_obs, stats["skew"], stats["kurtosis"]),
        })
    return out


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            raise ValueError("input must be a JSON object")
        out = {}
        if "pvalues" in payload:
            out["pvalues"] = adjust_pvalues(payload["pvalues"])
        if "sharpe" in payload:
            out["sharpe"] = sharpe_section(payload["sharpe"])
        if not out:
            raise ValueError("provide a 'pvalues' and/or 'sharpe' section")
    except (ValueError, TypeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
