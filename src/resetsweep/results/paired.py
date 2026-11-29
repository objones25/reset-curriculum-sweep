"""Paired comparison of two arms on shared seeds (design spec 8.3): seed pairing, an exact
sign-flip test on the per-seed differences, its smallest attainable p and simulated power.

Pairing is on the base seed (``seed % 1000``, `scheduler.RETRY_SEED_OFFSET`). A
training-failure retry runs on ``base + 1000 * attempt``, outside the other arm's seed block, so a base is paired only when
both sides ran the same seed there; every other shared base is left out and counted.

The test is exact: every one of the ``2**n`` sign patterns of the n differences is
enumerated (n <= `MAX_PAIRED_SEEDS`), and p is the share whose ``|mean|`` is at least the
observed one, with the tolerance rule of `inference.permutation_p`. The observed pattern
counts, so p >= 2 / 2**n. A difference of exactly 0 is kept: both its signs are patterns,
so it doubles the count and the total alike (the same p as without it), and all-zero
differences give p = 1.

Plain numpy; every function raises `ValueError` on input it cannot test.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from resetsweep.sweep.scheduler import RETRY_SEED_OFFSET

MIN_PAIRED_SEEDS_FOR_VERDICT: Final = 8
MAX_PAIRED_SEEDS: Final = 20  # 2**20 sign patterns
_TIE_TOL: Final = 1e-12  # as `inference.permutation_p`
# Sums held at once while simulating: n_sim * 2**n would be 16 GB at n = 20.
_CHUNK_SUMS: Final = 1 << 22


@dataclass(frozen=True)
class Pairs:
    """The seed-paired differences of two arms."""

    bases: tuple[int, ...]  # base seeds (seed % 1000) paired, sorted
    diffs: tuple[float, ...]  # a - b on each
    n_excluded_retries: (
        int  # bases both arms have but left out: the two sides ran different seeds
    )


def _by_base(values: Mapping[int, float], *, side: str) -> dict[int, tuple[int, float]]:
    out: dict[int, tuple[int, float]] = {}
    for seed, value in values.items():
        if seed < 0:
            raise ValueError(f"{side}: seed {seed} is negative")
        if not math.isfinite(value):
            raise ValueError(f"{side}: non-finite value {value} on seed {seed}")
        base = seed % RETRY_SEED_OFFSET
        if base in out:
            raise ValueError(
                f"{side}: two ok runs on base seed {base} (seeds {out[base][0]} and "
                f"{seed}); one run stands for each slot"
            )
        out[base] = (seed, float(value))
    return out


def paired_diffs(a: Mapping[int, float], b: Mapping[int, float]) -> Pairs:
    """`a` minus `b` on every base seed both sides ran with the same seed.

    Keys are the seeds the runs used (a retry is ``1000 * attempt + base``). A shared base
    whose two seeds differ (one side retried, or both on different attempts) is left out and
    counted in `n_excluded_retries`. Raises ValueError for two ok seeds of one side on one
    base, a negative seed, or a non-finite value."""
    by_a = _by_base(a, side="a")
    by_b = _by_base(b, side="b")
    bases: list[int] = []
    diffs: list[float] = []
    excluded = 0
    for base in sorted(by_a.keys() & by_b.keys()):
        (seed_a, value_a), (seed_b, value_b) = by_a[base], by_b[base]
        if seed_a != seed_b:
            excluded += 1
            continue
        bases.append(base)
        diffs.append(value_a - value_b)
    return Pairs(bases=tuple(bases), diffs=tuple(diffs), n_excluded_retries=excluded)


def _check_n(n: int) -> None:
    if not 1 <= n <= MAX_PAIRED_SEEDS:
        raise ValueError(f"n must be in [1, {MAX_PAIRED_SEEDS}], got {n}")


def _sign_flip_ps(x: np.ndarray) -> np.ndarray:
    """The exact two-sided p of each row of `x` (rows: samples, columns: differences).

    Builds every pattern's sum by doubling: after column j the array holds the 2**(j+1)
    sums of the first j+1 columns, the all-plus pattern first. The all-plus sum is the
    observed one, computed by the same additions, so the observed pattern always counts."""
    n_rows, n = x.shape
    sums = np.zeros((n_rows, 1))
    for j in range(n):
        col = x[:, j : j + 1]
        sums = np.concatenate([sums + col, sums - col], axis=1)
    observed = np.abs(sums[:, :1])
    # On sums, n times the tolerance on means of `inference.permutation_p`.
    tol = n * _TIE_TOL * np.maximum(1.0, np.abs(x).max(axis=1, keepdims=True))
    hits = np.count_nonzero(np.abs(sums) >= observed - tol, axis=1)
    return hits / sums.shape[1]


def sign_flip_p(diffs: Sequence[float]) -> float:
    """Exact two-sided sign-flip p-value on ``|mean(diffs)|`` (module docstring).

    Raises ValueError for no differences, more than `MAX_PAIRED_SEEDS`, or a non-finite one."""
    x = np.asarray(diffs, dtype=float).ravel()
    _check_n(x.size)
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite value in the differences")
    return float(_sign_flip_ps(x[None, :])[0])


def min_attainable_p(n: int) -> float:
    """The smallest p `sign_flip_p` can give on n differences: 2 / 2**n (all of one sign)."""
    _check_n(n)
    return 2 / 2**n


def paired_power(
    *,
    effect: float,
    sd_diff: float,
    n: int,
    alpha: float = 0.05,
    n_sim: int = 2000,
    seed: int = 0,
) -> float:
    """The share of `n_sim` simulated samples of n normal differences (mean `effect`, sd
    `sd_diff`) whose `sign_flip_p` is at most `alpha`. Deterministic given `seed`.

    Raises ValueError for n outside [1, `MAX_PAIRED_SEEDS`], ``n_sim < 1``, `alpha` outside
    (0, 1), a negative `sd_diff`, or a non-finite `effect` or `sd_diff`."""
    _check_n(n)
    if n_sim < 1:
        raise ValueError(f"n_sim must be at least 1, got {n_sim}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not (math.isfinite(effect) and math.isfinite(sd_diff)) or sd_diff < 0.0:
        raise ValueError(
            f"effect and sd_diff must be finite and sd_diff >= 0, got {effect}, {sd_diff}"
        )
    samples = np.random.default_rng(seed).normal(effect, sd_diff, size=(n_sim, n))
    chunk = max(1, _CHUNK_SUMS >> n)
    rejected = 0
    for start in range(0, n_sim, chunk):
        ps = _sign_flip_ps(samples[start : start + chunk])
        rejected += int(np.count_nonzero(ps <= alpha))
    return rejected / n_sim
