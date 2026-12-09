"""Uncertainty for small eval sets.

Free models are not deterministic even at temperature 0 (provider batching/routing), and
22 scenarios is a small sample, so a single number hides how much it would move on a
re-run. Two tools:

- bootstrap_ci: resample SCENARIOS with replacement (each scenario's value is its mean over
  repeated runs) and take the 2.5 / 97.5 percentiles of the resampled means. This answers
  "how much could this average change with a different draw of scenarios and runs".
- paired_diff: compare two setups scenario by scenario (same scenarios in both), then
  bootstrap the mean difference. Pairing removes the scenario-difficulty variance, so a
  real difference shows up with far fewer runs than comparing two averages.

A difference counts as real only if its 95% interval excludes zero.
"""
from __future__ import annotations

import random
import statistics
from collections import defaultdict
from typing import Iterable


def per_scenario_means(rows: Iterable[tuple[str, float]]) -> dict[str, float]:
    """(scenario_id, value) pairs from repeated runs -> mean per scenario."""
    acc: dict[str, list[float]] = defaultdict(list)
    for sid, v in rows:
        acc[sid].append(v)
    return {sid: statistics.fmean(vs) for sid, vs in acc.items()}


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (values[0], values[0])
    rng = random.Random(seed)
    k = len(values)
    means = sorted(statistics.fmean(rng.choices(values, k=k)) for _ in range(n))
    lo = means[int((1 - level) / 2 * n)]
    hi = means[min(n - 1, int((1 + level) / 2 * n))]
    return (lo, hi)


def paired_diff(a: dict[str, float], b: dict[str, float], n: int = 2000, seed: int = 0) -> dict:
    """Mean of (b - a) over scenarios present in both, with a bootstrap 95% interval."""
    common = sorted(set(a) & set(b))
    diffs = [b[s] - a[s] for s in common]
    lo, hi = bootstrap_ci(diffs, n=n, seed=seed)
    return {"n": len(common), "mean_diff": statistics.fmean(diffs) if diffs else 0.0,
            "ci_lo": lo, "ci_hi": hi, "better": sum(d > 1e-9 for d in diffs),
            "worse": sum(d < -1e-9 for d in diffs), "same": sum(abs(d) <= 1e-9 for d in diffs),
            "significant": bool(diffs) and (lo > 0 or hi < 0)}
