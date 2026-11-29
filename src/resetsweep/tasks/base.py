"""The `Task` protocol: everything a reset method and the env need to know about a task."""

import math
from typing import Final, Protocol, runtime_checkable

import torch
from torch import Tensor

from resetsweep.registry import make_registry
from resetsweep.sim.batch import BatchSim
from resetsweep.types import Box, StartStates

TASKS = make_registry("task")

# Reward is charged `action_cost * sum(action^2)` each step. A task takes it as the
# keyword-only setting `action_cost`, so a pilot can run a task without the cost.
ACTION_COST_DEFAULT: Final = 0.01


def checked_action_cost(action_cost: float) -> float:
    if not action_cost >= 0.0:  # also rejects NaN
        raise ValueError(f"action_cost must be non-negative, got {action_cost}")
    return action_cost


class Task(Protocol):
    name: str
    mjcf: str
    obs_dim: int
    act_dim: int
    max_steps: int
    frame_skip: int
    hold_steps: int
    start_box: Box
    dense_sibling: str
    extra_dim: int

    def sample_start(self, n: int, gen: torch.Generator) -> StartStates: ...

    def canonical_start(self) -> StartStates: ...

    def observe(self, sim: BatchSim, extra: Tensor) -> Tensor: ...

    def reward(self, sim: BatchSim, extra: Tensor, action: Tensor) -> Tensor: ...

    def terminated(self, sim: BatchSim, extra: Tensor) -> Tensor: ...

    def success_now(self, sim: BatchSim, extra: Tensor) -> Tensor: ...

    def state_features(self, qpos: Tensor, qvel: Tensor, extra: Tensor) -> Tensor: ...

    def is_valid(self, states: StartStates) -> Tensor: ...

    def eval_states(self, n: int, seed: int) -> StartStates: ...


@runtime_checkable
class AppliesForce(Protocol):
    """Optional hook: tasks whose dynamics depend on where the agent is (a pit that pulls it
    back and slows it) return the generalized force `(nworld, nv)` to apply, or None. Called
    before every physics substep by `resetsweep.sim.dynamics.step_task`."""

    def applied_force(self, sim: BatchSim, extra: Tensor) -> Tensor | None: ...


@runtime_checkable
class InitsExtra(Protocol):
    """Optional hook: tasks whose `extra` is drawn at reset (a coin flip) set it here.
    `VecEnv` calls it for every episode start, with its own generator, and the result replaces
    the `extra` the reset method supplied. It returns shape `(states.n, extra_dim)`."""

    def init_extra(self, states: StartStates, gen: torch.Generator) -> Tensor: ...


@runtime_checkable
class Canonicalizes(Protocol):
    """Optional hook: tasks with unlimited hinge joints wrap those qpos entries into
    [-pi, pi). A swinging hinge accumulates angle past +-pi; the state is physically the
    same as the wrapped one, which is the one `start_box` and `is_valid` describe. Limited
    joints and slides are never touched. Callers use `canonicalize`, not the hook."""

    def canonicalize(self, states: StartStates) -> StartStates: ...


def canonicalize(task: Task, states: StartStates) -> StartStates:
    """`task.canonicalize(states)` for tasks with the hook, else `states` unchanged."""
    if isinstance(task, Canonicalizes):
        return task.canonicalize(states)
    return states


REWARD_MAX_DEFAULT = 1.0


@runtime_checkable
class BoundsReward(Protocol):
    """Optional attribute: the largest per-step reward the task can give. Sparse tasks pay a
    success indicator minus a non-negative action cost, so their bound is the default 1.0."""

    reward_max: float


def reward_max(task: Task) -> float:
    """`task.reward_max` for tasks that set it, else `REWARD_MAX_DEFAULT`."""
    if isinstance(task, BoundsReward):
        return task.reward_max
    return REWARD_MAX_DEFAULT


@runtime_checkable
class CheckedCheaply(Protocol):
    """Optional hook: tasks whose `is_valid` accepts states outside `start_box` give their
    own simulator-free pre-filter here (ramp: soft end stops, where a cart sits slightly
    past the joint range). It must never reject a state `is_valid` accepts. Callers use
    `cheap_valid`, not the hook."""

    def cheap_valid(self, states: StartStates) -> Tensor: ...


def _finite(states: StartStates) -> Tensor:
    return (
        torch.isfinite(states.qpos).all(dim=1)
        & torch.isfinite(states.qvel).all(dim=1)
        & torch.isfinite(states.extra).all(dim=1)
    )


def cheap_valid(task: Task, states: StartStates) -> Tensor:
    """The pre-filter for states offered to a pool (spec 5.7): finite and inside
    `task.start_box`, or the task's own `CheckedCheaply` hook; never a simulator. It is never
    stricter than `task.is_valid`, so the full check, run where a state becomes a start, has
    the last word."""
    finite = _finite(states)
    if isinstance(task, CheckedCheaply):
        return finite & task.cheap_valid(states)
    x = torch.cat([states.qpos, states.qvel], dim=1)
    low = task.start_box.low.to(x.device)
    high = task.start_box.high.to(x.device)
    return finite & ((x >= low) & (x <= high)).all(dim=1)


def prepare_candidates(
    task: Task, states: StartStates, *, full: bool = True
) -> tuple[StartStates, Tensor]:
    """The one path for reached states kept for later restarts: canonicalize, then mark the
    rows that are finite and accepted by `task.is_valid` (`full`), or by `cheap_valid` alone
    (`full=False`: pools that run the full check later, where a state becomes a start).
    Returns `(states, valid)`."""
    states = canonicalize(task, states)
    if not full:
        return states, cheap_valid(task, states)
    return states, _finite(states) & task.is_valid(states)


def wrap_angle(theta: Tensor) -> Tensor:
    """`theta` wrapped into [-pi, pi]. Angles already in [-pi, pi) pass through bit for bit
    (the remainder arithmetic would perturb them by float rounding); a wrapped angle can
    land exactly on pi through float32 rounding, which `start_box` still accepts."""
    wrapped = torch.remainder(theta + math.pi, 2 * math.pi) - math.pi
    inside = (theta >= -math.pi) & (theta < math.pi)
    return torch.where(inside, theta, wrapped)


def wrap_columns(states: StartStates, columns: tuple[int, ...]) -> StartStates:
    """`states` with the qpos `columns` (unlimited hinges) wrapped by `wrap_angle`."""
    qpos = states.qpos.clone()
    qpos[:, list(columns)] = wrap_angle(qpos[:, list(columns)])
    return StartStates(qpos, states.qvel, states.extra)
