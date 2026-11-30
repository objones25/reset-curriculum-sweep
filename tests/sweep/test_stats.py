"""Statistics for the sweep ranking (spec section 6).

Expected values for `iqm` and the bootstrap were frozen only after `resetsweep.sweep.stats`
and the oracle `~/.claude/skills/robot-learning-expert/scripts/run_stats.py` agreed on the same
inputs (same seed, same draw order, so the intervals match exactly, not just approximately).
"""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from resetsweep.sweep import stats
from resetsweep.sweep.stats import (
    bootstrap_ci,
    iqm,
    normalise,
    stratified_bootstrap_ci,
)

NAN = float("nan")
FINITE = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)


# --- iqm ---------------------------------------------------------------------------------------


def test_iqm_of_known_array() -> None:
    assert iqm(np.arange(1.0, 9.0)) == pytest.approx(4.5)


def test_iqm_with_five_runs_keeps_the_middle_three() -> None:
    # floor(0.25 * 5) = 1 dropped from each end, as scipy.stats.trim_mean(0.25) and the oracle do
    assert iqm(np.array([0.0, 1.0, 2.0, 3.0, 100.0])) == pytest.approx(2.0)


def test_iqm_with_three_runs_equals_the_mean() -> None:
    assert iqm(np.array([1.0, 2.0, 6.0])) == pytest.approx(3.0)


def test_iqm_robust_to_outlier() -> None:
    clean = np.arange(1.0, 9.0)
    dirty = np.append(clean[:-1], 1000.0)
    assert iqm(dirty) == pytest.approx(4.5)
    assert dirty.mean() > 100.0


def test_iqm_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        iqm(np.array([]))


def test_iqm_rejects_nan() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        iqm(np.array([1.0, NAN, 3.0]))


@given(st.lists(FINITE, min_size=1, max_size=40), st.randoms(use_true_random=False))
def test_iqm_is_permutation_invariant(values: list[float], rnd) -> None:
    shuffled = list(values)
    rnd.shuffle(shuffled)
    assert iqm(np.array(values)) == pytest.approx(iqm(np.array(shuffled)))


@given(st.lists(FINITE, min_size=1, max_size=40))
def test_iqm_lies_between_min_and_max(values: list[float]) -> None:
    result = iqm(np.array(values))
    assert min(values) - 1e-6 <= result <= max(values) + 1e-6


# --- bootstrap ---------------------------------------------------------------------------------


def test_bootstrap_ci_matches_oracle_frozen_values() -> None:
    lo, hi = bootstrap_ci(np.arange(1.0, 9.0), seed=0)
    assert (lo, hi) == pytest.approx((2.5, 6.5))


def test_bootstrap_ci_is_deterministic_given_seed() -> None:
    x = np.arange(1.0, 9.0)
    assert bootstrap_ci(x, seed=3) == bootstrap_ci(x, seed=3)


def test_bootstrap_ci_differs_across_seeds() -> None:
    x = np.random.default_rng(1).normal(size=12)
    assert bootstrap_ci(x, seed=1) != bootstrap_ci(x, seed=2)


def test_bootstrap_ci_contains_point_estimate_and_narrows_with_n() -> None:
    big = np.random.default_rng(123).normal(size=80)
    small = big[:8]
    lo_s, hi_s = bootstrap_ci(small, seed=0)
    lo_b, hi_b = bootstrap_ci(big, seed=0)
    assert lo_s <= iqm(small) <= hi_s
    assert lo_b <= iqm(big) <= hi_b
    # oracle: small (-0.50212515, 0.82578446), big (-0.19728122, 0.26243466)
    assert (lo_s, hi_s) == pytest.approx((-0.5021251489194318, 0.8257844583347885))
    assert (lo_b, hi_b) == pytest.approx((-0.19728122025102907, 0.2624346820208628))
    assert hi_b - lo_b < hi_s - lo_s


def test_bootstrap_ci_accepts_a_custom_statistic() -> None:
    lo, hi = bootstrap_ci(np.full(6, 2.0), stat=np.mean, seed=0)
    assert (lo, hi) == (2.0, 2.0)


def test_stratified_resamples_within_task() -> None:
    # Task a is all 0s and task b all 10s. Resampling inside each task always yields 4 zeros and
    # 4 tens, so the pooled mean is exactly 5 in every replicate. Pooled resampling would not.
    by_task = {"a": np.zeros(4), "b": np.full(4, 10.0)}
    assert stratified_bootstrap_ci(by_task, stat=np.mean, seed=0) == (5.0, 5.0)


def test_stratified_bootstrap_matches_oracle_frozen_values() -> None:
    by_task = {
        "a": np.array([0.0, 1.0, 2.0, 3.0]),
        "b": np.array([10.0, 11.0, 12.0, 13.0]),
    }
    lo, hi = stratified_bootstrap_ci(by_task, seed=7)
    assert (lo, hi) == pytest.approx((5.74375, 7.25))


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, NAN])
def test_bootstrap_ci_rejects_bad_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        bootstrap_ci(np.arange(5.0), alpha=alpha)


def test_bootstrap_ci_rejects_nonpositive_n_boot() -> None:
    with pytest.raises(ValueError, match="n_boot"):
        bootstrap_ci(np.arange(5.0), n_boot=0)


def test_bootstrap_ci_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        bootstrap_ci(np.array([]))


def test_stratified_rejects_empty_task_and_empty_dict() -> None:
    with pytest.raises(ValueError, match="empty"):
        stratified_bootstrap_ci({"a": np.array([1.0]), "b": np.array([])})
    with pytest.raises(ValueError, match="empty"):
        stratified_bootstrap_ci({})


# --- normalise ---------------------------------------------------------------------------------


def test_normalise_maps_uniform_to_zero_best_to_one() -> None:
    assert normalise(0.2, low=0.2, high=0.8) == 0.0
    assert normalise(0.8, low=0.2, high=0.8) == 1.0
    assert normalise(0.5, low=0.2, high=0.8) == pytest.approx(0.5)


def test_normalise_allows_scores_below_uniform_to_go_negative() -> None:
    assert normalise(0.1, low=0.2, high=0.6) == pytest.approx(-0.25)


def test_normalise_degenerate_range_returns_zero_at_low() -> None:
    assert normalise(0.3, low=0.3, high=0.3) == 0.0


@pytest.mark.parametrize("score", [0.0, 0.31])
def test_normalise_degenerate_range_raises_for_other_scores(score: float) -> None:
    with pytest.raises(ValueError, match="high == low"):
        normalise(score, low=0.3, high=0.3)


def test_normalise_rejects_nan_inputs() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        normalise(NAN, low=0.0, high=1.0)


# --- the rung-0 key is gone (spec section 4.3) -------------------------------------------------


def test_stats_keeps_no_rung0_key() -> None:
    # Ranking is on the mean AUC alone (`selection.mean_score`); no caller may keep the old key.
    assert not {"rung0_key", "rung0_group_keys"} & set(dir(stats))
