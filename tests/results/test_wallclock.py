"""AUC over equal wall-clock time: the constant-cost approximation and the exact variant."""

import pytest

from resetsweep.results.wallclock import (
    auc_equal_wall,
    auc_equal_wall_exact,
    eval_runtimes,
)
from resetsweep.train import auc

STEPS = [0, 50, 100]
RAMP = [0.0, 0.5, 1.0]  # success rises in a straight line over the budget of 100


def _approx(wall_s: float, horizon_s: float, success: list[float] = RAMP) -> float:
    return auc_equal_wall(
        STEPS, success, step_budget=100, wall_s=wall_s, horizon_s=horizon_s
    )


def test_a_run_as_fast_as_uniform_has_its_plain_auc():
    assert _approx(10.0, 10.0) == pytest.approx(auc(STEPS, RAMP, step_budget=100))
    assert _approx(10.0, 10.0) == pytest.approx(0.5)
    bumpy = [0.2, 0.9, 0.4]
    assert _approx(7.0, 7.0, bumpy) == pytest.approx(auc(STEPS, bumpy, step_budget=100))


def test_a_run_twice_as_slow_is_scored_on_its_first_half_only():
    # In uniform's 10 s it gets to step 50: the area under 0 -> 0.5, over 10 s.
    assert _approx(20.0, 10.0) == pytest.approx(0.25)
    first_half = auc([0, 50], [0.0, 0.5], step_budget=50)
    assert _approx(20.0, 10.0) == pytest.approx(first_half)


def test_the_horizon_can_fall_inside_a_segment():
    # 4x slower: 10 s is step 25, where the line is at 0.25. Area 0.5 * 10 * 0.25 over 10.
    assert _approx(40.0, 10.0) == pytest.approx(0.125)


def test_a_faster_run_holds_its_final_success_to_the_horizon():
    # Done in 5 s with area 2.5, then 1.0 for the other 5 s: 7.5 over 10.
    assert _approx(5.0, 10.0) == pytest.approx(0.75)
    assert _approx(5.0, 10.0, [0.0, 0.5, 0.4]) == pytest.approx(
        (0.125 * 5 + 0.225 * 5 + 2.0) / 10
    )


def test_evaluations_past_the_budget_are_moved_to_it_as_auc_does():
    steps, success = [0, 50, 104], RAMP
    plain = auc(steps, success, step_budget=100)
    got = auc_equal_wall(steps, success, step_budget=100, wall_s=10.0, horizon_s=10.0)
    assert got == pytest.approx(plain)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"wall_s": 0.0, "horizon_s": 10.0},
        {"wall_s": 10.0, "horizon_s": 0.0},
        {"wall_s": float("nan"), "horizon_s": 10.0},
    ],
)
def test_times_must_be_positive(kwargs: dict[str, float]):
    with pytest.raises(ValueError, match="positive"):
        auc_equal_wall(STEPS, RAMP, step_budget=100, **kwargs)


def test_a_curve_needs_two_matching_points():
    with pytest.raises(ValueError, match="at least 2"):
        auc_equal_wall([0], [0.0], step_budget=100, wall_s=1.0, horizon_s=1.0)
    with pytest.raises(ValueError, match="at least 2"):
        auc_equal_wall_exact([0.0, 1.0], [0.0], horizon_s=1.0)


RUNTIMES = [2.0, 6.0, 10.0]  # seconds since the run started, at each evaluation


def test_exact_auc_integrates_success_over_the_logged_runtimes():
    # From 2 s: 0.25 * 4 + 0.75 * 4 = 4, over a horizon of 10 s. Nothing before 2 s.
    assert auc_equal_wall_exact(RUNTIMES, RAMP, horizon_s=10.0) == pytest.approx(0.4)


def test_exact_auc_stops_at_the_horizon_and_holds_a_finished_run_flat():
    assert auc_equal_wall_exact(RUNTIMES, RAMP, horizon_s=6.0) == pytest.approx(1 / 6)
    assert auc_equal_wall_exact(RUNTIMES, RAMP, horizon_s=4.0) == pytest.approx(
        0.5 * 2 * 0.25 / 4
    )
    assert auc_equal_wall_exact(RUNTIMES, RAMP, horizon_s=14.0) == pytest.approx(8 / 14)
    assert auc_equal_wall_exact(RUNTIMES, RAMP, horizon_s=1.0) == 0.0


def test_exact_and_approximate_agree_when_time_is_proportional_to_steps():
    runtimes = [0.0, 5.0, 10.0]
    exact = auc_equal_wall_exact(runtimes, RAMP, horizon_s=8.0)
    assert exact == pytest.approx(_approx(10.0, 8.0))


def test_exact_auc_refuses_runtimes_that_go_backwards():
    with pytest.raises(ValueError, match="non-decreasing"):
        auc_equal_wall_exact([2.0, 1.0], [0.0, 1.0], horizon_s=5.0)


def test_eval_runtimes_reads_the_evaluation_rows_of_a_stored_history():
    columns = {
        "_runtime": [1.5, 3.0, 4.0, None, 9],
        "eval/success": [0.0, None, 0.5, 0.75, 1],
        "ppo/entropy": [None, 1.0, 1.0, None, 1.0],
    }
    # The update row has no evaluation; the fourth row has an evaluation but no clock.
    assert eval_runtimes(columns) == ([1.5, 4.0, 9.0], [0.0, 0.5, 1.0])
    assert eval_runtimes({"eval/success": [0.0, 1.0]}) == ([], [])
    assert eval_runtimes({}) == ([], [])
