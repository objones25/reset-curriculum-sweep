"""The 25-point series the dashboard draws from a run's stored W&B history."""

import math
from typing import Any

import numpy as np
import pytest

from resetsweep.results.dashboard.history_curves import (
    GRID_POINTS,
    count_per_point,
    grid,
    iqm_per_point,
    key_family,
    round_values,
    run_series,
    with_shares,
)
from resetsweep.sweep.stats import iqm

BUDGET = 2400  # a grid step of 100


def _columns(rows: list[dict[str, Any]]) -> dict[str, list[Any]]:
    keys = dict.fromkeys(k for row in rows for k in row)
    return {k: [row.get(k) for row in rows] for k in keys}


def _values(rows: list[dict[str, Any]], key: str = "a") -> list[float | None]:
    series = run_series(_columns(rows), step_budget=BUDGET).values[key]
    return [None if math.isnan(v) else float(v) for v in series]


def test_grid_is_25_points_evenly_from_0_to_the_budget():
    assert GRID_POINTS == 25
    assert grid(2400) == [100 * i for i in range(25)]
    real = grid(8071729)  # not a multiple of 24: whole steps, ending on the budget
    assert len(real) == 25 and real[0] == 0 and real[-1] == 8071729
    assert real[1] == 8071729 // 24 and real == sorted(real)


def test_grid_needs_a_positive_budget():
    with pytest.raises(ValueError, match="step_budget"):
        grid(0)


def test_a_point_holds_the_last_value_logged_at_or_before_it():
    rows = [
        {"env_steps/total": 150.0, "a": 1.0},
        {"env_steps/total": 300.0, "a": 2.0},  # exactly on a grid point: counted there
        {"env_steps/total": 2400.0, "a": 5.0},
    ]
    assert _values(rows) == [None, None, 1.0, *[2.0] * 21, 5.0]


def test_values_are_never_interpolated():
    rows = [
        {"env_steps/total": 0.0, "a": 0.0},
        {"env_steps/total": 2400.0, "a": 24.0},
    ]
    assert _values(rows) == [*[0.0] * 24, 24.0]


def test_a_key_missing_from_a_row_or_logged_as_null_keeps_the_earlier_value():
    rows = [
        {"env_steps/total": 100.0, "a": 1.0},
        {"env_steps/total": 200.0, "b": 9.0},
        {"env_steps/total": 300.0, "a": None},
    ]
    assert _values(rows)[1:5] == [1.0, 1.0, 1.0, 1.0]


@pytest.mark.parametrize("nan", ["NaN", float("nan"), float("inf"), "-Infinity"])
def test_a_logged_value_that_is_not_finite_is_null_until_the_next_log(nan: Any):
    rows = [
        {"env_steps/total": 100.0, "a": 1.0},
        {"env_steps/total": 200.0, "a": nan},
        {"env_steps/total": 400.0, "a": 3.0},
    ]
    assert _values(rows)[1:5] == [1.0, None, None, 3.0]


def test_a_row_without_env_steps_total_is_placed_by_step():
    rows = [{"step": 100, "a": 1.0}, {"step": 200, "env_steps/total": None, "a": 2.0}]
    assert _values(rows)[1:3] == [1.0, 2.0]


def test_a_row_with_neither_clock_is_counted_and_not_placed():
    rows = [{"env_steps/total": 100.0, "a": 1.0}, {"a": 7.0}, {"_step": 3}]
    series = run_series(_columns(rows), step_budget=BUDGET)
    assert series.rows_unplaced == 2
    assert 7.0 not in series.values["a"]


def _updates(*, last: float) -> list[dict[str, Any]]:
    """An update every 100 steps, at 60, 160, ..., 2,360, then one ending at `last`."""
    rows = [{"env_steps/total": 100.0 * k - 40, "a": float(k)} for k in range(1, 25)]
    return [*rows, {"env_steps/total": last, "a": 99.0}]


def test_the_update_that_ends_just_past_the_budget_is_counted_at_the_budget():
    # The loop stops once total >= budget, so the last update may overshoot by one step.
    series = run_series(_columns(_updates(last=2460.0)), step_budget=BUDGET)
    assert series.values["a"][-2:].tolist() == [23.0, 99.0]
    assert series.rows_past_budget == 0


def test_a_step_past_the_budget_longer_than_any_earlier_update_is_not_placed():
    # 2,360 -> 2,499 is a step of 139; no update before it was longer than 100.
    series = run_series(_columns(_updates(last=2499.0)), step_budget=BUDGET)
    assert series.values["a"][-1] == 24.0 and series.rows_past_budget == 1


def test_a_row_at_five_times_the_budget_is_not_placed_and_is_counted():
    series = run_series(_columns(_updates(last=5 * 2400.0)), step_budget=BUDGET)
    assert series.values["a"][-2:].tolist() == [23.0, 24.0]  # 99.0 is nowhere
    assert 99.0 not in series.values["a"]
    assert series.rows_past_budget == 1
    assert np.nanmax(series.values["env_steps/total"]) == 2360.0


def test_only_the_first_step_past_the_budget_is_placed():
    rows = [
        *_updates(last=2450.0),
        {
            "env_steps/total": 2450.0,
            "b": 7.0,
        },  # the evaluation of that same last update
        {"env_steps/total": 2550.0, "a": 100.0},
        {"env_steps/total": 2650.0, "a": 101.0},
    ]
    series = run_series(_columns(rows), step_budget=BUDGET)
    assert series.values["a"][-1] == 99.0 and series.values["b"][-1] == 7.0
    assert series.rows_past_budget == 2


def test_a_lone_row_past_the_budget_has_no_update_length_to_be_checked_against():
    series = run_series(
        _columns([{"env_steps/total": 2460.0, "a": 2.0}]), step_budget=BUDGET
    )
    assert series.values == {} and series.rows_past_budget == 1


def test_of_two_rows_at_one_step_the_later_wins():
    rows = [{"env_steps/total": 100.0, "a": 1.0}, {"env_steps/total": 100.0, "a": 2.0}]
    assert _values(rows)[1] == 2.0


def test_rows_out_of_step_order_are_placed_by_step():
    rows = [{"env_steps/total": 300.0, "a": 3.0}, {"env_steps/total": 100.0, "a": 1.0}]
    assert _values(rows)[1:4] == [1.0, 1.0, 3.0]


def test_a_key_with_a_value_that_is_not_a_number_is_named_and_left_out():
    rows = [
        {"env_steps/total": 100.0, "a": 1.0, "note": "text", "flag": True},
        {"env_steps/total": 200.0, "a": 2.0, "note": 3.0, "nested": {"x": 1}},
    ]
    series = run_series(_columns(rows), step_budget=BUDGET)
    assert series.not_numeric == ("flag", "nested", "note")
    assert set(series.values) == {"env_steps/total", "a"}


def test_every_numeric_key_is_a_series_the_clocks_too():
    rows = [
        {"_step": 0, "_runtime": 1.5, "step": 100, "env_steps/total": 100.0},
        {"_step": 1, "_runtime": 4.5, "step": 200, "env_steps/total": 200.0},
    ]
    series = run_series(_columns(rows), step_budget=BUDGET)
    assert set(series.values) == {"_step", "_runtime", "step", "env_steps/total"}
    assert series.values["_runtime"][1:4].tolist() == [1.5, 4.5, 4.5]
    assert all(v.shape == (GRID_POINTS,) for v in series.values.values())


def test_an_empty_history_has_no_series():
    series = run_series({}, step_budget=BUDGET)
    assert series.values == {} and series.rows_unplaced == 0


def test_columns_of_unequal_length_are_refused():
    with pytest.raises(ValueError, match="length"):
        run_series({"step": [1, 2], "a": [1.0]}, step_budget=BUDGET)


def test_shares_divide_each_part_by_the_total_of_its_own_row():
    rows = [
        {"env_steps/total": 100.0, "env_steps/train": 100.0, "env_steps/walk": 0.0},
        {"env_steps/total": 400.0, "env_steps/train": 300.0, "env_steps/walk": 100.0},
        {"env_steps/total": 0.0, "env_steps/train": 0.0},
        {"env_steps/total": 500.0, "env_steps/scout": None, "a": 1.0},
        {"step": 600, "env_steps/screen": 6.0},
    ]
    shares = with_shares(_columns(rows))
    assert shares["env_steps/train_share"] == [1.0, 0.75, None, None, None]
    assert shares["env_steps/walk_share"] == [0.0, 0.25, None, None, None]
    assert "env_steps/scout_share" in shares and shares["a"][3] == 1.0
    # A part logged on a row with no total has no share there.
    assert shares["env_steps/screen_share"] == [None] * 5


def test_iqm_per_point_is_the_sweeps_iqm_over_the_seeds_with_a_value():
    rng = np.random.default_rng(0)
    values = rng.random((5, GRID_POINTS))
    values[:, 0] = np.nan  # before every seed's first log
    values[0, 1] = np.nan  # one seed has not logged yet
    out = iqm_per_point(values)
    assert math.isnan(out[0])
    assert out[1] == pytest.approx(iqm(values[1:, 1]))
    for j in range(2, GRID_POINTS):
        assert out[j] == pytest.approx(iqm(values[:, j]))


def test_values_are_rounded_to_5_significant_digits_or_the_whole_number():
    values = np.asarray([0.123456789, 1234.56789, 8071729.4, 1795000123.0, np.nan, 0.0])
    assert round_values(values) == [0.12346, 1234.6, 8071729, 1795000123, None, 0]
    assert [type(v) for v in round_values(np.asarray([3.0, 2.5e-7]))] == [int, float]


def test_count_per_point_is_the_number_of_seeds_with_a_value():
    values = np.asarray([[np.nan, 1.0, 2.0], [np.nan, np.nan, 3.0]])
    assert count_per_point(values) == [0, 1, 2]


FAMILIES = (
    ("cost", ("perf/*", "side/*", "_runtime")),
    ("ic", ("ic/*", "train/*")),
    ("budget", ("env_steps/*",)),
)


@pytest.mark.parametrize(
    ("key", "family"),
    [
        ("perf/wall_s", "cost"),
        ("_runtime", "cost"),
        ("ic/success", "ic"),
        ("train/curriculum_return", "ic"),
        ("env_steps/total", "budget"),
        ("_runtime_extra", None),  # a name is matched whole, a prefix up to its slash
        ("icx/success", None),
        ("step", None),
    ],
)
def test_a_keys_family_is_decided_by_its_name_alone(key: str, family: str | None):
    assert key_family(key, FAMILIES) == family
