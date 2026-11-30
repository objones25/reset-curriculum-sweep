"""`CountingTask`: a task wrapper for tests of where the full validity check runs.

It counts `is_valid` calls and makes `is_valid` reject, beyond what the wrapped task
rejects, the rows a predicate names. `really_valid` gives the same verdict without counting,
for assertions. With `accept_task_starts`, rows inside the task-start noise box
(`|x| <= start_noise` in every qpos and qvel column, pendulum's start distribution) are
accepted whatever the predicate says, so a test can reject every pool state and still check
that the fallback rows are valid. Every other attribute is the wrapped task's (optional
hooks other than `canonicalize` are not seen: protocol checks read attributes statically).

Plain module (not only a fixture) so method and task tests both import it.
"""

from collections.abc import Callable

import torch
from torch import Tensor

from resetsweep.tasks.base import TASKS, Task, canonicalize
from resetsweep.types import StartStates

TASKS.load("resetsweep.tasks")

Predicate = Callable[[StartStates], Tensor]
PENDULUM_START_NOISE = 0.1  # tasks/pendulum.py _START_NOISE


class CountingTask:
    def __init__(
        self,
        reject: Predicate,
        *,
        accept_task_starts: bool = False,
        inner: Task | None = None,
        start_noise: float = PENDULUM_START_NOISE,
    ) -> None:
        self.inner: Task = inner or TASKS.construct("pendulum_sparse")  # pyright: ignore[reportAttributeAccessIssue] # registry is untyped
        self.reject = reject
        self.accept_task_starts = accept_task_starts
        self.start_noise = start_noise
        self.is_valid_calls = 0

    def __getattr__(self, name: str) -> object:
        return getattr(self.inner, name)

    def canonicalize(self, states: StartStates) -> StartStates:
        # Defined, not delegated: runtime protocol checks read attributes statically.
        return canonicalize(self.inner, states)

    def is_valid(self, states: StartStates) -> Tensor:
        self.is_valid_calls += 1
        return self.really_valid(states)

    def really_valid(self, states: StartStates) -> Tensor:
        ok = self.inner.is_valid(states) & ~self.reject(states)
        if self.accept_task_starts:
            x = torch.cat([states.qpos, states.qvel], dim=1)
            ok |= (x.abs() <= self.start_noise).all(dim=1)
        return ok


def reject_none(states: StartStates) -> Tensor:
    return torch.zeros(states.n, dtype=torch.bool)


def reject_all(states: StartStates) -> Tensor:
    return torch.ones(states.n, dtype=torch.bool)


RING_LOW, RING_HIGH = 1.0, 2.0  # ring states' angles; task starts sit within +-0.1


def ring_states(n: int) -> StartStates:
    """`n` in-box pendulum states, angles evenly spread over [RING_LOW, RING_HIGH)."""
    qpos = RING_LOW + (RING_HIGH - RING_LOW) * torch.arange(n).float().unsqueeze(1) / n
    return StartStates(qpos, torch.zeros(n, 1), torch.zeros(n, 0))


def first_half_of_the_ring(states: StartStates) -> Tensor:
    """The ring states with angles in the lower half of [RING_LOW, RING_HIGH)."""
    q = states.qpos[:, 0]
    return (q >= RING_LOW) & (q < (RING_LOW + RING_HIGH) / 2)
