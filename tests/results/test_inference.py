import math
import subprocess
import sys
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy import stats as scipy_stats

from resetsweep.results.inference import (
    GroupSample,
    bh_adjust,
    diff_of_means_ci,
    hierarchical_bootstrap_ci,
    permutation_p,
    prob_improvement,
    rejects,
    spearman,
)
from resetsweep.sweep.stats import iqm, normalise

_CROSS_CHECK_CASES = 50


# --- permutation_p ---------------------------------------------------------------------------


def test_permutation_complete_separation_5v5():
    assert permutation_p([1, 1, 1, 1, 1.0], [0, 0, 0, 0, 0.0]) == pytest.approx(2 / 252)


def test_permutation_identical_samples_is_one():
    assert permutation_p([0.2, 0.4], [0.2, 0.4]) == 1.0


def test_permutation_3v3_complete_separation():
    assert permutation_p([3, 4, 5.0], [0, 1, 2.0]) == pytest.approx(2 / 20)


def test_permutation_rejects_empty_side():
    with pytest.raises(ValueError, match="empty"):
        permutation_p([], [1.0])
    with pytest.raises(ValueError, match="empty"):
        permutation_p([1.0], [])


def test_permutation_rejects_non_finite():
    with pytest.raises(ValueError, match="non-finite"):
        permutation_p([1.0, math.nan], [1.0])


def test_permutation_rejects_more_than_20000_splits():
    # C(20, 10) = 184756 > 20000
    with pytest.raises(ValueError, match="20000"):
        permutation_p(list(range(10)), list(range(10, 20)))


def test_permutation_accepts_exactly_the_split_limit_boundary():
    # C(16, 8) = 12870 <= 20000 must run
    p = permutation_p(list(range(8)), list(range(8, 16)))
    assert p == pytest.approx(2 / 12870)


@given(
    st.lists(st.floats(0, 1), min_size=1, max_size=5),
    st.lists(st.floats(0, 1), min_size=1, max_size=5),
)
def test_permutation_p_in_unit_interval_and_symmetric(a, b):
    p = permutation_p(a, b)
    assert 0.0 < p <= 1.0
    assert permutation_p(b, a) == pytest.approx(p, abs=1e-12)


def test_permutation_large_magnitude_one_vs_one_is_one():
    # total-minus-subtraction rounding used to beat the absolute tolerance and give 0.5
    assert permutation_p([7584.38], [1069.69]) == 1.0


def _exact_permutation_p(a_cents, b_cents):
    """Reference on integer cents with Fractions: share of splits with |diff| >= observed."""
    pooled = a_cents + b_cents
    n, n_a = len(pooled), len(a_cents)

    def stat(idx):
        in_a = [pooled[i] for i in idx]
        out = [pooled[i] for i in range(n) if i not in idx]
        return abs(Fraction(sum(in_a), n_a) - Fraction(sum(out), n - n_a))

    observed = abs(Fraction(sum(a_cents), n_a) - Fraction(sum(b_cents), n - n_a))
    splits = list(combinations(range(n), n_a))
    return sum(stat(set(s)) >= observed for s in splits) / len(splits)


def test_permutation_matches_exact_fraction_reference_at_large_scale():
    rng = np.random.default_rng(424242)
    for _ in range(500):
        na, nb = (int(n) for n in rng.integers(1, 6, size=2))
        top = int(rng.choice([10**4, 10**6, 10**8]))  # cents: scores up to 1e2..1e6
        a = [int(v) for v in rng.integers(0, top, size=na)]
        b = [int(v) for v in rng.integers(0, top, size=nb)]
        got = permutation_p([v / 100 for v in a], [v / 100 for v in b])
        assert got == pytest.approx(_exact_permutation_p(a, b), abs=1e-12)


def _mean_diff(x, y, axis):
    return np.mean(x, axis=axis) - np.mean(y, axis=axis)


def _random_small_samples(seed):
    """50 seeded (a, b) cases, each side 2..5 long (SciPy needs >= 2 observations per sample); integer-valued draws give ties."""
    rng = np.random.default_rng(seed)
    for case in range(_CROSS_CHECK_CASES):
        na, nb = (int(n) for n in rng.integers(2, 6, size=2))
        if case % 2:
            yield (
                rng.integers(0, 4, size=na).astype(float),
                rng.integers(0, 4, size=nb).astype(float),
            )
        else:
            yield rng.random(na), rng.random(nb) + 0.1


def test_permutation_matches_scipy_null_distribution():
    """Like-with-like: SciPy's exact null distribution, our |diff| >= observed - 1e-12 count.

    SciPy's own two-sided p is 2 * min(P(null <= obs), P(null >= obs)) (scipy/stats/
    _resampling.py `two_sided`), which differs from ours (P(|null| >= |obs|)) when the sides
    have different sizes, because then the null distribution is not symmetric about 0. So here
    we reuse only SciPy's enumerated null distribution and observed statistic.
    """
    for a, b in _random_small_samples(20261127):
        res = scipy_stats.permutation_test(
            (a, b),
            _mean_diff,
            permutation_type="independent",
            alternative="two-sided",
            n_resamples=np.inf,  # pyright: ignore[reportArgumentType] # SciPy docs allow inf for exact
            vectorized=True,
        )
        expected = float(
            np.mean(np.abs(res.null_distribution) >= abs(res.statistic) - 1e-12)
        )
        assert permutation_p(a.tolist(), b.tolist()) == pytest.approx(
            expected, abs=1e-12
        )


def test_permutation_matches_scipy_p_value_for_equal_sizes():
    """With equal side sizes the null is symmetric about 0, so SciPy's two-sided p-value
    (2 * min of the one-sided p-values, clipped to 1) coincides with ours."""
    checked = 0
    for a, b in _random_small_samples(20261128):
        n = min(a.size, b.size)
        a, b = a[:n], b[:n]
        res = scipy_stats.permutation_test(
            (a, b),
            _mean_diff,
            permutation_type="independent",
            alternative="two-sided",
            n_resamples=np.inf,  # pyright: ignore[reportArgumentType] # SciPy docs allow inf for exact
            vectorized=True,
        )
        assert permutation_p(a.tolist(), b.tolist()) == pytest.approx(
            float(res.pvalue), abs=1e-12
        )
        checked += 1
    assert checked == _CROSS_CHECK_CASES


# --- prob_improvement ------------------------------------------------------------------------


def test_prob_improvement_counts_ties_half():
    assert prob_improvement([1, 0], [0, 0]) == pytest.approx(0.75)


def test_prob_improvement_extremes():
    assert prob_improvement([2, 3], [0, 1]) == 1.0
    assert prob_improvement([0, 1], [2, 3]) == 0.0
    assert prob_improvement([1, 1], [1, 1]) == 0.5


def test_prob_improvement_unequal_sizes():
    # pairs: (3>1, 3>2, 1<2... a=[3,1], b=[1,2,2]) -> 3>1,3>2,3>2,1=1,1<2,1<2 -> 3 + 0.5 = 3.5 / 6
    assert prob_improvement([3, 1], [1, 2, 2]) == pytest.approx(3.5 / 6)


def test_prob_improvement_rejects_empty_and_non_finite():
    with pytest.raises(ValueError, match="empty"):
        prob_improvement([], [1.0])
    with pytest.raises(ValueError, match="non-finite"):
        prob_improvement([1.0], [math.inf])


# --- bh_adjust -------------------------------------------------------------------------------


def test_bh_matches_hand_computation():
    assert bh_adjust([0.01, 0.04, 0.03, 0.2]) == pytest.approx(
        [0.04, 0.0533333, 0.0533333, 0.2], rel=1e-5
    )


@pytest.mark.parametrize("m", range(1, 13))
def test_family_of_equal_p_at_q_rejects_whatever_its_size(m: int):
    # 3 against 3 fully separated seeds give exactly p = 2/20 = 0.1 = q. The adjusted value
    # is 0.1 * m / m: float rounding must not make it depend on m (it did for m = 3, 6, 12).
    adjusted = bh_adjust([0.1] * m)
    assert all(rejects(p, 0.1) for p in adjusted)
    assert adjusted == pytest.approx([0.1] * m, abs=1e-15)


def test_rejects_is_inclusive_at_q_with_a_rounding_tolerance_only():
    assert rejects(0.1, 0.1)
    assert rejects(0.10000000000000002, 0.1)  # one ulp above: rounding, not evidence
    assert rejects(0.0, 0.1)
    assert not rejects(0.1000001, 0.1)
    assert not rejects(0.2, 0.1)


def test_bh_caps_at_one_and_keeps_input_order():
    assert bh_adjust([0.9, 0.8]) == pytest.approx([0.9, 0.9])
    assert bh_adjust([0.5, 0.001]) == pytest.approx([0.5, 0.002])


def test_bh_rejects_empty_and_out_of_range():
    with pytest.raises(ValueError, match="empty"):
        bh_adjust([])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        bh_adjust([0.5, 1.5])
    with pytest.raises(ValueError, match="non-finite"):
        bh_adjust([math.nan])


def test_bh_matches_scipy_on_seeded_cases():
    rng = np.random.default_rng(1)
    for _ in range(_CROSS_CHECK_CASES):
        m = int(rng.integers(1, 15))
        # include exact ties and boundary values
        p = np.round(rng.random(m), 2)
        got = bh_adjust(p.tolist())
        want = scipy_stats.false_discovery_control(p, method="bh")
        assert got == pytest.approx(want.tolist(), abs=1e-12)


# --- spearman --------------------------------------------------------------------------------


def test_spearman_perfect_and_tied():
    assert spearman([1, 2, 3], [10, 20, 30]) == 1.0
    assert spearman([1, 2, 3, 4], [1, 1, 2, 2]) == pytest.approx(0.8944272, rel=1e-6)


def test_spearman_negative():
    assert spearman([1, 2, 3], [3, 2, 1]) == -1.0


def test_spearman_rejects_small_constant_mismatched_and_non_finite():
    with pytest.raises(ValueError, match="n >= 3"):
        spearman([1, 2], [1, 2])
    with pytest.raises(ValueError, match="constant"):
        spearman([1, 1, 1], [1, 2, 3])
    with pytest.raises(ValueError, match="constant"):
        spearman([1, 2, 3], [5, 5, 5])
    with pytest.raises(ValueError, match="same length"):
        spearman([1, 2, 3], [1, 2, 3, 4])
    with pytest.raises(ValueError, match="non-finite"):
        spearman([1, 2, math.nan], [1, 2, 3])


def test_spearman_matches_scipy_on_seeded_cases():
    rng = np.random.default_rng(2)
    checked = 0
    while checked < _CROSS_CHECK_CASES:
        n = int(rng.integers(3, 12))
        x = rng.integers(0, 5, size=n).astype(float)  # many ties
        y = rng.integers(0, 5, size=n).astype(float)
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            continue
        want = scipy_stats.spearmanr(x, y).statistic
        assert spearman(x.tolist(), y.tolist()) == pytest.approx(float(want), abs=1e-12)
        checked += 1


# --- hierarchical_bootstrap_ci ---------------------------------------------------------------


def _groups() -> dict[str, GroupSample]:
    return {
        "g1": GroupSample(
            arm=[0.5, 0.6, 0.55, 0.65, 0.6],
            uniform=[0.1, 0.2, 0.15, 0.1, 0.2],
            best=[0.9, 1.0, 0.95, 0.9, 1.0],
        ),
        "g2": GroupSample(
            arm=[0.3, 0.35, 0.4, 0.3, 0.35],
            uniform=[0.0, 0.05, 0.0, 0.05, 0.0],
            best=[0.6, 0.65, 0.6, 0.7, 0.6],
        ),
        "g3": GroupSample(
            arm=[0.7, 0.75, 0.8, 0.7, 0.75],
            uniform=[0.2, 0.25, 0.2, 0.25, 0.2],
            best=[0.9, 0.95, 0.9, 0.95, 0.9],
        ),
    }


def _point_estimate(groups: dict[str, GroupSample]) -> float:
    normed = [
        normalise(
            iqm(np.array(g.arm)),
            low=iqm(np.array(g.uniform)),
            high=iqm(np.array(g.best)),
        )
        for g in groups.values()
    ]
    return iqm(np.array(normed))


def test_hierarchical_ci_is_deterministic_and_contains_point():
    groups = _groups()
    first = hierarchical_bootstrap_ci(groups, n_boot=500, seed=7)
    again = hierarchical_bootstrap_ci(groups, n_boot=500, seed=7)
    other = hierarchical_bootstrap_ci(groups, n_boot=500, seed=8)
    assert first == again
    assert first != other
    lo, hi = first
    assert lo < hi
    assert lo <= _point_estimate(groups) <= hi


def test_hierarchical_ci_resamples_groups():
    # constant seeds: only the group resampling can move the mean off 0.5
    groups = {
        f"g{v}": GroupSample(arm=[v] * 3, uniform=[0.0] * 3, best=[1.0] * 3)
        for v in (0.0, 0.5, 1.0)
    }
    lo, hi = hierarchical_bootstrap_ci(groups, stat=np.mean, n_boot=2000, seed=0)
    assert (lo, hi) == pytest.approx((0.0, 1.0))


def test_hierarchical_ci_resamples_arm_seeds():
    groups = {
        "g": GroupSample(arm=[0.2, 0.4, 0.6, 0.8], uniform=[0.0] * 3, best=[1.0] * 3)
    }
    lo, hi = hierarchical_bootstrap_ci(groups, n_boot=2000, seed=0)
    assert (lo, hi) == pytest.approx((0.2, 0.8))


def test_hierarchical_ci_resamples_anchor_seeds():
    groups = {
        "g": GroupSample(
            arm=[0.5] * 3, uniform=[0.0, 0.1, 0.2, 0.3], best=[1.0, 1.1, 1.2, 1.3]
        )
    }
    lo, hi = hierarchical_bootstrap_ci(groups, n_boot=2000, seed=0)
    assert lo < hi


def test_hierarchical_ci_uses_custom_stat():
    groups = _groups()
    lo, hi = hierarchical_bootstrap_ci(groups, stat=np.mean, n_boot=300, seed=1)
    assert lo < hi


def test_hierarchical_ci_raises_when_anchors_degenerate():
    zeros = [0.0] * 5
    groups = {"g": GroupSample(arm=[0.1] * 5, uniform=zeros, best=zeros)}
    with pytest.raises(ValueError, match="skipped"):
        hierarchical_bootstrap_ci(groups, n_boot=50)


def test_hierarchical_ci_raises_when_most_group_resamples_are_skipped():
    # IQM drops 2 values per end of 10, so both anchors are almost always 0 and equal.
    uniform = [0.0] * 9 + [1.0]
    best = [0.0] * 9 + [2.0]
    groups = {"g": GroupSample(arm=[0.5] * 5, uniform=uniform, best=best)}
    with pytest.raises(ValueError, match="skipped"):
        hierarchical_bootstrap_ci(groups, n_boot=200)


def test_hierarchical_ci_excludes_all_skipped_resamples_instead_of_nan():
    # One group, 2 seeds: the anchors' resampled IQMs coincide in 37.5% of resamples (< 50%),
    # so the CI is valid, and those resamples (every group skipped) must not leak NaN.
    groups = {"g": GroupSample(arm=[0.4, 0.6], uniform=[0.0, 1.0], best=[0.0, 1.0])}
    lo, hi = hierarchical_bootstrap_ci(groups, n_boot=400, seed=3)
    assert math.isfinite(lo)
    assert math.isfinite(hi)


def test_hierarchical_ci_input_validation():
    g = _groups()
    with pytest.raises(ValueError, match="empty"):
        hierarchical_bootstrap_ci({})
    with pytest.raises(ValueError, match="n_boot"):
        hierarchical_bootstrap_ci(g, n_boot=0)
    with pytest.raises(ValueError, match="alpha"):
        hierarchical_bootstrap_ci(g, alpha=1.0)
    bad = {"g": GroupSample(arm=[], uniform=[0.0], best=[1.0])}
    with pytest.raises(ValueError, match="empty"):
        hierarchical_bootstrap_ci(bad)
    nan = {"g": GroupSample(arm=[math.nan], uniform=[0.0], best=[1.0])}
    with pytest.raises(ValueError, match="non-finite"):
        hierarchical_bootstrap_ci(nan)


# --- diff_of_means_ci ------------------------------------------------------------------------


def test_diff_of_means_ci_is_deterministic_and_brackets_difference():
    a = [0.8, 0.9, 0.85, 0.95, 0.9]
    b = [0.1, 0.2, 0.15, 0.1, 0.2]
    first = diff_of_means_ci(a, b, n_boot=1000, seed=5)
    assert first == diff_of_means_ci(a, b, n_boot=1000, seed=5)
    lo, hi = first
    point = float(np.mean(a) - np.mean(b))
    assert lo <= point <= hi
    assert lo > 0.5  # clearly separated samples


def test_diff_of_means_ci_validation():
    with pytest.raises(ValueError, match="empty"):
        diff_of_means_ci([], [1.0])
    with pytest.raises(ValueError, match="n_boot"):
        diff_of_means_ci([1.0], [1.0], n_boot=0)
    with pytest.raises(ValueError, match="alpha"):
        diff_of_means_ci([1.0], [1.0], alpha=0.0)


# --- SciPy stays a test-only dependency ------------------------------------------------------


def test_scipy_is_not_imported_by_src():
    src = Path(__file__).resolve().parents[2] / "src"
    offenders = [
        str(p)
        for p in src.rglob("*.py")
        if any(
            line.lstrip().startswith(("import scipy", "from scipy"))
            for line in p.read_text().splitlines()
        )
    ]
    assert offenders == []


def test_importing_inference_does_not_import_scipy():
    code = (
        "import sys, resetsweep.results.inference;"
        "sys.exit(1 if any(m == 'scipy' or m.startswith('scipy.') for m in sys.modules) else 0)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


# --- final-review fix wave, theme B -------------------------------------------------------------

_NOISY = {
    "g1": ([0.1, 0.3, 0.2, 0.6, 0.4], [0.5, 0.9, 0.7, 0.6, 0.95]),
    "g2": ([0.0, 0.2, 0.1], [0.3, 0.8, 0.5]),
    "g3": ([0.4, 0.1, 0.3, 0.2], [0.6, 0.5, 0.9, 0.7]),
}


def test_an_arm_that_is_best_in_every_group_has_a_ci_of_exactly_one() -> None:
    """The arm is one arm: its resample is the best anchor's resample, so every normalised
    value is (high - low) / (high - low)."""
    groups = {
        k: GroupSample(arm=best, uniform=uniform, best=best, arm_role="best")
        for k, (uniform, best) in _NOISY.items()
    }
    assert hierarchical_bootstrap_ci(groups) == (1.0, 1.0)


def test_an_arm_that_is_uniform_in_every_group_has_a_ci_of_exactly_zero() -> None:
    groups = {
        k: GroupSample(arm=uniform, uniform=uniform, best=best, arm_role="uniform")
        for k, (uniform, best) in _NOISY.items()
    }
    assert hierarchical_bootstrap_ci(groups) == (0.0, 0.0)


def test_a_distinct_arm_with_the_best_arms_values_is_still_resampled_on_its_own() -> (
    None
):
    """Sharing a resample is for one arm in two roles, not for two arms with equal scores."""
    groups = {
        k: GroupSample(arm=list(best), uniform=uniform, best=best)
        for k, (uniform, best) in _NOISY.items()
    }
    low, high = hierarchical_bootstrap_ci(groups)
    assert low < 1.0 < high


def test_an_arm_role_must_match_the_anchor_it_names() -> None:
    wrong = {
        "g": GroupSample(
            arm=[0.5, 0.6], uniform=[0.0, 0.1], best=[0.9, 1.0], arm_role="best"
        )
    }
    with pytest.raises(ValueError, match="arm_role"):
        hierarchical_bootstrap_ci(wrong)
    unknown = {"g": GroupSample(arm=[0.9], uniform=[0.0], best=[0.9], arm_role="top")}  # pyright: ignore[reportArgumentType] # the bad value under test
    with pytest.raises(ValueError, match="arm_role"):
        hierarchical_bootstrap_ci(unknown)
