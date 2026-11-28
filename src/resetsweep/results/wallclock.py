"""AUC of a learning curve over equal wall-clock time.

The headline AUC is over env steps charged, so an arm that costs twice the wall time per
step is not charged for it. Here every run of a task group and round is scored over the
same time, `horizon_s` (the median wall time of the group's `uniform` runs at that round):

    AUC_eqwall = (1 / horizon_s) * integral of success(t) dt over [0, horizon_s]

with success linear between evaluations, as in `train.auc`. A run that ends before the
horizon holds its final evaluation flat until it; a slower run is cut off at the horizon.

`auc_equal_wall` is an approximation from the stored final values: it places an evaluation
at env step s at time `s * wall_s / step_budget`, which assumes a constant cost per step
and so spreads a run's fixed start-up time over its steps. `auc_equal_wall_exact` uses the
times the evaluations were really logged at (W&B's `_runtime`, in the stored histories).

Pure functions: no database and no I/O.
"""

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

RUNTIME_KEY: Final = "_runtime"
EVAL_KEY: Final = "eval/success"


def _positive(value: float, name: str) -> None:
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be positive, got {value}")


def _area_to(
    times: Sequence[float], success: Sequence[float], horizon_s: float
) -> float:
    """Trapezoid area under the curve from its first point up to `horizon_s`; a segment the
    horizon falls inside counts up to it, at the interpolated success."""
    if len(times) != len(success) or len(times) < 2:
        raise ValueError(
            f"need matching times and success with at least 2 points, got {len(times)}, "
            f"{len(success)}"
        )
    if any(b < a for a, b in itertools.pairwise(times)):
        raise ValueError(f"times must be non-decreasing, got {list(times)}")
    area = 0.0
    points = list(zip(times, success, strict=True))
    for (t0, y0), (t1, y1) in itertools.pairwise(points):
        if t0 >= horizon_s:
            break
        end = min(t1, horizon_s)
        y_end = y0 + (y1 - y0) * (end - t0) / (t1 - t0) if t1 > t0 else y1
        area += (end - t0) * (y0 + y_end) / 2
    return area


def auc_equal_wall(
    steps: Sequence[int],
    success: Sequence[float],
    *,
    step_budget: int,
    wall_s: float,
    horizon_s: float,
) -> float:
    """The approximate equal-wall-clock AUC of one run (module docstring): evaluations at
    `steps` with `success`, a run that took `wall_s` seconds for `step_budget` env steps,
    scored over `horizon_s` seconds. Steps past the budget are moved to it, as `train.auc`
    does, so a run with `wall_s == horizon_s` gets exactly its `train.auc`. A run that ends
    before the horizon holds its final success from `wall_s` on.

    Raises ValueError for fewer than 2 points, steps that decrease, and a budget, wall time
    or horizon that is not positive."""
    _positive(float(step_budget), "step_budget")
    _positive(wall_s, "wall_s")
    _positive(horizon_s, "horizon_s")
    times = [min(s, step_budget) * wall_s / step_budget for s in steps]
    area = _area_to(times, success, horizon_s)
    area += success[-1] * max(0.0, horizon_s - wall_s)
    return area / horizon_s


def auc_equal_wall_exact(
    runtimes: Sequence[float], success: Sequence[float], *, horizon_s: float
) -> float:
    """The exact equal-wall-clock AUC of one run: evaluations logged `runtimes` seconds
    after the run started (`eval_runtimes`), scored over `horizon_s` seconds. Nothing is
    counted before the first evaluation, so the start-up time costs what it cost; a run
    whose last evaluation is before the horizon holds that success until it.

    Raises ValueError for fewer than 2 points, runtimes that decrease and a horizon that is
    not positive."""
    _positive(horizon_s, "horizon_s")
    area = _area_to(runtimes, success, horizon_s)
    area += success[-1] * max(0.0, horizon_s - runtimes[-1])
    return area / horizon_s


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def eval_runtimes(
    columns: Mapping[str, Sequence[Any]],
) -> tuple[list[float], list[float]]:
    """(runtimes, success) of a run's evaluations, in order, from its stored history
    columns (`store.read_history`): the rows that carry both a finite `eval/success` and a
    finite `_runtime`. Both lists are empty for a history without them."""
    runtimes: list[float] = []
    success: list[float] = []
    clock = columns.get(RUNTIME_KEY, [])
    evals = columns.get(EVAL_KEY, [])
    for t, y in zip(clock, evals, strict=False):
        at, value = _number(t), _number(y)
        if at is not None and value is not None:
            runtimes.append(at)
            success.append(value)
    return runtimes, success
