"""Inference helpers for the sweep results analysis: an exact permutation test, probability of
improvement, Benjamini-Hochberg adjustment, Spearman correlation and two bootstrap intervals.

Everything is plain numpy (SciPy is a dev-only test oracle, never imported here). Every function
raises `ValueError` on empty or non-finite input rather than returning a default; the bootstraps
are deterministic given `seed` (``numpy.random.default_rng``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np

from resetsweep.sweep.stats import _as_scores, iqm, normalise

_MAX_SPLITS = 20_000
_TIE_TOL = 1e-12
_REJECT_RTOL = 1e-9
_FIELDS = ("arm", "uniform", "best")
_ANCHOR_ROLES = ("uniform", "best")


class BootstrapUndefined(ValueError):
    """Too many resamples had no value for the interval to mean anything."""


@dataclass(frozen=True)
class GroupSample:
    """Final scores of one group (task / rung) for an arm and for the two normalisation anchors.

    `arm_role` says when the arm *is* one of the anchors: ``"best"`` (the row's arm is the
    group's best arm) or ``"uniform"``; None for any other arm. One arm has one set of seeds,
    so `hierarchical_bootstrap_ci` then draws one resample for it and uses it in both roles.
    Equal values do not make two arms one: only this field does."""

    arm: Sequence[float]
    uniform: Sequence[float]
    best: Sequence[float]
    arm_role: Literal["uniform", "best"] | None = None


def permutation_p(a: Sequence[float], b: Sequence[float]) -> float:
    """Exact two-sided permutation p-value on ``|mean(a) - mean(b)|``.

    Enumerates all C(n_a + n_b, n_a) splits of the pooled sample and returns the share with
    ``|diff| >= observed - tol``, where ``tol = 1e-12 * max(1, max|x|)`` over the pooled sample
    (absolute 1e-12 for scores up to 1, scaled so float rounding cannot beat it at larger
    magnitudes). The observed split counts, so p > 0. This is P(|null| >=
    |observed|), not SciPy's ``2 * min(one-sided p)``; the two agree when ``len(a) == len(b)``.
    Raises `ValueError` if a side is empty or the split count exceeds 20,000.
    """
    xa = _as_scores(a, what="a")
    xb = _as_scores(b, what="b")
    n_a, n = xa.size, xa.size + xb.size
    n_splits = math.comb(n, n_a)
    if n_splits > _MAX_SPLITS:
        raise ValueError(f"{n_splits} splits exceeds the limit of {_MAX_SPLITS}")
    pooled = np.concatenate([xa, xb])
    tol = _TIE_TOL * max(1.0, float(np.abs(pooled).max()))
    observed = abs(xa.mean() - xb.mean())
    idx = np.array(list(combinations(range(n), n_a)))
    in_a = np.zeros((n_splits, n), dtype=bool)
    np.put_along_axis(in_a, idx, True, axis=1)
    rows = np.broadcast_to(pooled, (n_splits, n))
    # Each side's mean comes from its own elements; `total - sum_a` loses precision at large scale.
    mean_a = rows[in_a].reshape(n_splits, n_a).mean(axis=1)
    mean_b = rows[~in_a].reshape(n_splits, n - n_a).mean(axis=1)
    return float(np.count_nonzero(np.abs(mean_a - mean_b) >= observed - tol) / n_splits)


def prob_improvement(a: Sequence[float], b: Sequence[float]) -> float:
    """P(a > b) + 0.5 * P(a == b) over all (a_i, b_j) pairs."""
    xa = _as_scores(a, what="a")
    xb = _as_scores(b, what="b")
    gt = np.count_nonzero(xa[:, None] > xb[None, :])
    eq = np.count_nonzero(xa[:, None] == xb[None, :])
    return float((gt + 0.5 * eq) / (xa.size * xb.size))


def bh_adjust(p: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (step-up, monotone, capped at 1), in input order."""
    arr = _as_scores(p, what="p-values")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("p-values must lie in [0, 1]")
    m = arr.size
    order = np.argsort(arr)[::-1]  # largest first
    ranks = np.arange(m, 0, -1)
    # `p * (m / rank)`, not `p * m / rank`: the latter rounds 0.1 * 3 / 3 above 0.1.
    scaled = np.minimum.accumulate(arr[order] * (m / ranks))
    out = np.empty(m)
    out[order] = np.minimum(scaled, 1.0)
    return out.tolist()


def rejects(p_bh: float, q: float) -> bool:
    """Whether a BH-adjusted p-value rejects at level `q`: ``p_bh <= q``, with a relative
    tolerance of 1e-9 so that a p-value equal to q (3 against 3 separated seeds: 2/20 = 0.10)
    rejects whatever float rounding the adjustment added. Every BH decision goes through here.
    """
    return p_bh <= q * (1 + _REJECT_RTOL)


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    sorted_x = x[order]
    ranks = np.empty(x.size)
    start = 0
    while start < x.size:
        end = start
        while end + 1 < x.size and sorted_x[end + 1] == sorted_x[start]:
            end += 1
        ranks[order[start : end + 1]] = (start + end) / 2 + 1  # mean of 1-based ranks
        start = end + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation (Pearson on average ranks, so ties are handled).

    Raises `ValueError` if the lengths differ, n < 3, or either side is constant.
    """
    xs = _as_scores(x, what="x")
    ys = _as_scores(y, what="y")
    if xs.size != ys.size:
        raise ValueError(
            f"x and y must have the same length, got {xs.size} and {ys.size}"
        )
    if xs.size < 3:
        raise ValueError(f"spearman needs n >= 3, got {xs.size}")
    if np.ptp(xs) == 0 or np.ptp(ys) == 0:
        raise ValueError("spearman is undefined when a side is constant")
    rx = _average_ranks(xs) - (xs.size + 1) / 2
    ry = _average_ranks(ys) - (ys.size + 1) / 2
    r = float((rx * ry).sum() / math.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return min(1.0, max(-1.0, r))


def _check_boot_args(n_boot: int, alpha: float) -> None:
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not 0.0 < alpha < 1.0:  # also False for NaN
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")


def hierarchical_bootstrap_ci(
    groups: Mapping[str, GroupSample],
    *,
    stat: Callable[[np.ndarray], float] = iqm,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile CI of `stat` over groups' normalised arm scores, resampling hierarchically.

    Each resample (1) resamples seeds within the arm, uniform and best samples of every group,
    one draw per distinct arm: a group whose `arm_role` names an anchor reuses that anchor's
    draw for the arm (so an arm that is the best everywhere is exactly 1, and `uniform`
    exactly 0, in every resample), (2) normalises IQM(arm) between IQM(uniform) and IQM(best), skipping (and counting) groups
    where those two are equal in that resample, (3) resamples the remaining groups with
    replacement and (4) applies `stat`. A resample where every group was skipped has no value and
    is left out of the percentiles.

    Raises `BootstrapUndefined` (a `ValueError`) if more than half of all
    ``n_boot * n_groups`` group-resamples were skipped, since the interval would then describe
    only the lucky resamples. Raises `ValueError` for an `arm_role` that is not ``"uniform"``,
    ``"best"`` or None, or whose anchor's scores are not the arm's.
    """
    _check_boot_args(n_boot, alpha)
    if not groups:
        raise ValueError("empty groups")
    for k, g in groups.items():
        if g.arm_role is None:
            continue
        if g.arm_role not in _ANCHOR_ROLES:
            raise ValueError(
                f"group {k!r}: arm_role must be one of {_ANCHOR_ROLES} or None, "
                f"got {g.arm_role!r}"
            )
        if list(g.arm) != list(getattr(g, g.arm_role)):
            raise ValueError(
                f"group {k!r}: arm_role is {g.arm_role!r} but the arm's scores are not "
                f"the {g.arm_role} sample's"
            )
    roles = [g.arm_role for g in groups.values()]
    samples = [
        tuple(
            _as_scores(getattr(g, f), what=f"{f} scores for group {k!r}")
            for f in _FIELDS
        )
        for k, g in groups.items()
    ]
    rng = np.random.default_rng(seed)
    values: list[float] = []
    skipped = 0
    for _ in range(n_boot):
        normed: list[float] = []
        for (arm, uniform, best), role in zip(samples, roles, strict=True):
            low = iqm(uniform[rng.integers(uniform.size, size=uniform.size)])
            high = iqm(best[rng.integers(best.size, size=best.size)])
            # Drawn even when it is not used, so a role in one group does not shift the
            # random stream of the groups after it.
            arm_iqm = iqm(arm[rng.integers(arm.size, size=arm.size)])
            if role == "uniform":
                arm_iqm = low
            elif role == "best":
                arm_iqm = high
            if low == high:
                skipped += 1
                continue
            normed.append(normalise(arm_iqm, low=low, high=high))
        if not normed:
            continue
        pool = np.array(normed)
        values.append(float(stat(pool[rng.integers(pool.size, size=pool.size)])))
    if skipped > 0.5 * n_boot * len(samples):
        raise BootstrapUndefined(
            f"{skipped} of {n_boot * len(samples)} group-resamples skipped "
            "(uniform and best coincide); the CI would be meaningless"
        )
    lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def diff_of_means_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap CI of ``mean(a) - mean(b)``, resampling each side independently."""
    _check_boot_args(n_boot, alpha)
    xa = _as_scores(a, what="a")
    xb = _as_scores(b, what="b")
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = (
            xa[rng.integers(xa.size, size=xa.size)].mean()
            - xb[rng.integers(xb.size, size=xb.size)].mean()
        )
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
