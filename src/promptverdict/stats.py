"""The statistics that separate a real regression from noise."""

from __future__ import annotations

import math

import numpy as np


def bootstrap_interval(
    differences: list[float], alpha: float = 0.05, resamples: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """Confidence interval for the mean change, resampling whole test cases.

    `differences` has ONE number per test case: candidate pass rate minus baseline
    pass rate. Repeated answers to one question are related, so treating each answer
    as independent would make the interval too narrow.
    """
    values = np.asarray(differences, dtype=float)
    if values.size == 0:
        raise ValueError("need at least one test case")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, values.size, size=(resamples, values.size))
    means = values[picks].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def fisher_drop_p_value(base_passes: int, base_n: int, cand_passes: int, cand_n: int) -> float:
    """One-sided Fisher exact test: is the candidate's pass rate lower?

    If both versions were equally good, how often would chance alone give the
    candidate this few of the total passes, or fewer?
    """
    total_passes = base_passes + cand_passes
    total = math.comb(base_n + cand_n, total_passes)
    fewest = max(0, total_passes - base_n)
    ways = sum(
        math.comb(cand_n, k) * math.comb(base_n, total_passes - k)
        for k in range(fewest, cand_passes + 1)
    )
    return ways / total


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion. Used when reporting benchmark results."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)
