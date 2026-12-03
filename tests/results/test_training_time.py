from typing import Any

import pytest

from resetsweep.results.training_time import RunTime, ppo_bar, run_time


def _evals(success: list[float], *, s_per_eval: float = 10.0) -> list[dict[str, Any]]:
    """Eval rows as W&B stored them: step 0 has no training clock yet."""
    rows: list[dict[str, Any]] = []
    for i, y in enumerate(success):
        rows.append(
            {
                "eval/success": y,
                "env_steps/total": 1000 * i,
                "perf/train_wall_s": None if i == 0 else s_per_eval * i,
            }
        )
    return rows


def test_trained_is_the_start_of_the_last_unbroken_stretch_at_the_floor() -> None:
    r = run_time(_evals([0.0, 0.96, 0.5, 0.97, 1.0]))
    assert (r.trained_s, r.trained_steps) == (30.0, 3000)
    assert r.first_reach_s == 10.0
    assert r.stability == pytest.approx(2 / 3)  # .5, .97, 1.0 after the first reach
    assert (r.full_s, r.full_steps) == (40.0, 4000)


def test_a_run_that_ends_below_the_floor_was_never_trained() -> None:
    r = run_time(_evals([0.0, 0.99, 1.0, 0.94]))
    assert r.trained_s is None and r.trained_steps is None
    assert r.first_reach_s == 10.0
    assert r.stability == pytest.approx(1 / 2)  # 1.0 and 0.94


def test_a_run_that_never_reaches_the_floor_has_no_stability() -> None:
    r = run_time(_evals([0.0, 0.3, 0.6]))
    assert (r.trained_s, r.first_reach_s, r.stability) == (None, None, None)


def test_exactly_the_floor_counts_and_a_last_eval_reach_has_no_stability() -> None:
    r = run_time(_evals([0.0, 0.2, 0.95]))
    assert r.trained_s == 20.0
    assert r.stability is None  # no evaluation after the first reach


def test_trained_before_training_takes_no_time() -> None:
    r = run_time(_evals([1.0, 1.0]))
    assert (r.trained_s, r.trained_steps, r.stability) == (0.0, 0, 1.0)


def test_rows_in_any_order_and_non_eval_rows_are_ignored() -> None:
    rows = _evals([0.0, 0.96, 1.0])
    rows.append({"env_steps/total": 1500, "perf/train_wall_s": 15.0})  # a train-only row
    r = run_time(list(reversed(rows)))
    assert r.trained_s == 10.0


def test_a_missing_clock_after_step_zero_raises() -> None:
    rows = _evals([0.0, 0.5, 1.0])
    rows[2]["perf/train_wall_s"] = None
    with pytest.raises(ValueError, match="perf/train_wall_s"):
        run_time(rows)


def test_fewer_than_two_evaluations_raise() -> None:
    with pytest.raises(ValueError, match="evaluations"):
        run_time(_evals([0.0]))


def test_ppo_bar_is_the_trained_time_else_the_full_run() -> None:
    trained = RunTime(30.0, 3000, 10.0, 1.0, 40.0, 4000)
    never = RunTime(None, None, None, None, 40.0, 4000)
    assert ppo_bar(trained) == 30.0
    assert ppo_bar(never) == 40.0
