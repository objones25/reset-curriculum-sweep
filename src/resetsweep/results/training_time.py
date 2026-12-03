"""Time to a trained policy, the sweep's central measure: can chosen reset states train a
policy in less wall-clock time than plain PPO?

A run is *trained* from the first evaluation after which eval success stays at or above
`TRAINED_FLOOR` through its last evaluation ("held to the end"). Its time is
`perf/train_wall_s` logged with that evaluation: cumulative seconds in training iterations
(rollout to PPO update), evaluations and start-up excluded (`train.py`, `perf/train_wall_s`).
Runs shared a GPU with about three others, so these times carry contention noise.

Plain PPO's *bar* on a seed is its time to trained, or its whole training time when it never
trained: an arm trained sooner saved at least the difference. That is a lower bound, not proof
plain PPO would never train.

Pure functions: no database and no I/O.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

TRAINED_FLOOR: Final = 0.95
EVAL_KEY: Final = "eval/success"
STEPS_KEY: Final = "env_steps/total"
TRAIN_S_KEY: Final = "perf/train_wall_s"


@dataclass(frozen=True)
class RunTime:
    trained_s: float | None  # training seconds at the held-to-the-end eval; None: never
    trained_steps: int | None
    first_reach_s: float | None  # first eval at or above the floor, held or not
    stability: float | None  # share of evals after the first reach at or above the floor
    full_s: float  # training seconds of the whole run
    full_steps: int


def _clock(row: Mapping[str, Any], *, first: bool) -> float:
    value = row.get(TRAIN_S_KEY)
    if value is None:
        if first:
            return 0.0  # the evaluation before training: no iteration has run yet
        raise ValueError(f"an evaluation after step 0 has no {TRAIN_S_KEY}: {dict(row)}")
    return float(value)


def run_time(rows: Sequence[Mapping[str, Any]]) -> RunTime:
    """`RunTime` of one run from its history rows (any order; rows without `eval/success`
    are ignored). Raises ValueError with fewer than 2 evaluations, or when an evaluation after
    the first has no training clock."""
    evals = sorted(
        (r for r in rows if r.get(EVAL_KEY) is not None),
        key=lambda r: float(r.get(STEPS_KEY) or 0),
    )
    if len(evals) < 2:
        raise ValueError(f"need at least 2 evaluations, got {len(evals)}")
    success = [float(r[EVAL_KEY]) for r in evals]
    clock = [_clock(r, first=i == 0) for i, r in enumerate(evals)]
    steps = [int(r.get(STEPS_KEY) or 0) for r in evals]
    held: int | None = None
    for i in range(len(evals) - 1, -1, -1):
        if success[i] < TRAINED_FLOOR:
            break
        held = i
    first = next((i for i, y in enumerate(success) if y >= TRAINED_FLOOR), None)
    later = success[first + 1 :] if first is not None else []
    return RunTime(
        trained_s=None if held is None else clock[held],
        trained_steps=None if held is None else steps[held],
        first_reach_s=None if first is None else clock[first],
        stability=(sum(y >= TRAINED_FLOOR for y in later) / len(later)) if later else None,
        full_s=clock[-1],
        full_steps=steps[-1],
    )


def ppo_bar(r: RunTime) -> float:
    """The time an arm must beat on plain PPO's seed: its time to trained, else its whole
    training time (a lower bound on plain PPO's time to trained)."""
    return r.trained_s if r.trained_s is not None else r.full_s
