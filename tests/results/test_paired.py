"""The paired sign-flip test, its power, and seed pairing (spec 8.3)."""

import itertools
from collections.abc import Callable

import numpy as np
import pytest

from resetsweep.results.paired import (
    MAX_PAIRED_SEEDS,
    MIN_PAIRED_SEEDS_FOR_VERDICT,
    min_attainable_p,
    paired_diffs,
    paired_power,
    sign_flip_p,
)


def _brute_force_p(diffs: list[float]) -> float:
    """Every sign pattern in a plain loop: the share with |mean| >= the observed |mean|."""
    observed = abs(sum(diffs)) / len(diffs)
    patterns = list(itertools.product((1.0, -1.0), repeat=len(diffs)))
    hits = sum(
        abs(sum(s * d for s, d in zip(signs, diffs, strict=True))) / len(diffs)
        >= observed - 1e-12
        for signs in patterns
    )
    return hits / len(patterns)


def test_the_constants_are_the_specs():
    assert (MIN_PAIRED_SEEDS_FOR_VERDICT, MAX_PAIRED_SEEDS) == (8, 20)


def test_sign_flip_p_hand_computed():
    assert (
        sign_flip_p([1.0] * 5) == 2 / 32
        and sign_flip_p([1.0, -1.0]) == 1.0
        and sign_flip_p([0.3] * 8) == 2 / 256
    )
    assert sign_flip_p([0.0, 0.0, 0.0]) == 1.0


def test_sign_flip_p_matches_a_brute_force_enumeration():
    rng = np.random.default_rng(1)
    for n in range(1, 11):
        diffs = [float(v) for v in rng.normal(0.1, 0.3, n)]
        assert sign_flip_p(diffs) == pytest.approx(_brute_force_p(diffs), abs=1e-15)


def test_a_zero_difference_keeps_both_its_sign_patterns():
    # A zero difference is not dropped: both of its signs are patterns, the observed one
    # included, so it doubles the count and the total alike and the p-value is unchanged.
    assert sign_flip_p([0.0, 0.5, 0.5]) == sign_flip_p([0.5, 0.5]) == 0.5
    assert sign_flip_p([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) == 1.0


def test_sign_flip_p_is_exact_at_the_limit():
    assert sign_flip_p([1.0] * MAX_PAIRED_SEEDS) == 2 / 2**MAX_PAIRED_SEEDS


def test_five_paired_seeds_cannot_reach_005():
    assert min_attainable_p(5) == 0.0625 and min_attainable_p(8) == 0.0078125
    assert paired_power(effect=0.3, sd_diff=0.2, n=5) == 0.0


def test_a_true_effect_is_detected_at_the_planned_seed_count():  # AUDIT section 6
    assert (
        paired_power(effect=0.3, sd_diff=0.2, n=8) >= 0.85
    )  # 1.5 sd; a throwaway run gave 0.94


def test_the_test_holds_its_level_under_the_null():
    assert (
        paired_power(effect=0.0, sd_diff=0.2, n=8) <= 0.07
    )  # nominal 0.05; a throwaway run gave 0.043


def test_unequal_variances_do_not_inflate_the_error_rate():  # the old test: 0.166 at 5 vs 3 (W5 section 4)
    rng = np.random.default_rng(0)
    rejections = 0
    for _ in range(2000):
        a, b = rng.normal(0.5, 0.4, 8), rng.normal(0.5, 0.1, 8)
        rejections += sign_flip_p(list(a - b)) <= 0.05
    assert rejections / 2000 <= 0.07


def test_a_p_value_equal_to_alpha_rejects():
    # Five seeds of one sign give p = 2/32 = 0.0625 exactly: at alpha = 0.0625 every sample
    # of a huge effect rejects, since the rule is p <= alpha.
    assert paired_power(effect=5, sd_diff=0.1, n=5, alpha=0.0625) == 1.0


def test_paired_power_is_deterministic_given_its_seed():
    first = paired_power(effect=0.2, sd_diff=0.2, n=8, seed=3)
    assert paired_power(effect=0.2, sd_diff=0.2, n=8, seed=3) == first
    assert 0.0 < first < 1.0


def test_pairs_are_matched_by_seed():
    p = paired_diffs({0: 0.5, 1: 0.7, 4: 0.9}, {1: 0.2, 4: 0.4, 7: 0.0})
    assert (p.bases, p.diffs, p.n_excluded_retries) == (
        (1, 4),
        (pytest.approx(0.5), pytest.approx(0.5)),
        0,
    )


def test_a_retried_slot_pairs_only_with_the_same_seed():  # review 1 worst case 7
    p = paired_diffs(
        {200: 0.5, 1201: 0.7, 2202: 0.9, 203: 0.1},
        {200: 0.2, 201: 0.4, 2202: 0.3, 1203: 0.0},
    )
    assert (p.bases, p.n_excluded_retries) == (
        (200, 202),
        2,
    )  # 201: retry vs first; 203: first vs retry
    assert p.diffs == (
        pytest.approx(0.3),
        pytest.approx(0.6),
    )  # 202: both on attempt 2, the same seed 2202


def test_two_ok_runs_of_one_arm_on_one_base_are_an_error():
    with pytest.raises(ValueError):
        paired_diffs({200: 0.5, 1200: 0.6}, {200: 0.1})


def test_two_ok_runs_of_the_other_arm_on_one_base_are_an_error():
    with pytest.raises(ValueError, match="base seed 200"):
        paired_diffs({200: 0.1}, {200: 0.5, 1200: 0.6})


def test_no_shared_base_gives_no_pairs():
    p = paired_diffs({200: 0.5}, {201: 0.1})
    assert (p.bases, p.diffs, p.n_excluded_retries) == ((), (), 0)


def test_too_many_seeds_and_empty_input_are_errors():
    with pytest.raises(ValueError):
        sign_flip_p([0.1] * 21)
    with pytest.raises(ValueError):
        sign_flip_p([])


def test_non_finite_differences_are_errors():
    with pytest.raises(ValueError, match="non-finite"):
        sign_flip_p([0.1, float("nan")])
    with pytest.raises(ValueError, match="non-finite"):
        paired_diffs({200: float("inf")}, {200: 0.1})


@pytest.mark.parametrize("n", [0, MAX_PAIRED_SEEDS + 1])
def test_min_attainable_p_needs_a_seed_count_the_test_can_run(n: int):
    with pytest.raises(ValueError, match="n must be"):
        min_attainable_p(n)


@pytest.mark.parametrize(
    "call",
    [
        lambda: paired_power(effect=0.3, sd_diff=0.2, n=0),
        lambda: paired_power(effect=0.3, sd_diff=0.2, n=MAX_PAIRED_SEEDS + 1),
        lambda: paired_power(effect=0.3, sd_diff=0.2, n=8, n_sim=0),
        lambda: paired_power(effect=0.3, sd_diff=0.2, n=8, alpha=0.0),
        lambda: paired_power(effect=0.3, sd_diff=0.2, n=8, alpha=1.0),
        lambda: paired_power(effect=0.3, sd_diff=-0.1, n=8),
        lambda: paired_power(effect=float("nan"), sd_diff=0.2, n=8),
    ],
    ids=["n0", "n21", "n_sim0", "alpha0", "alpha1", "sd_negative", "effect_nan"],
)
def test_paired_power_rejects_invalid_settings(call: Callable[[], float]):
    with pytest.raises(ValueError):
        call()
