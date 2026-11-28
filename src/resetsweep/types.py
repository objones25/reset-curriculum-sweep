"""Shared value types: start states, state boxes, the step-budget counter, and the failure
kinds of a run (spec section 4.5)."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from typing import Literal

import torch
from torch import Tensor

ExtraKind = Literal["walk", "screen", "scout"]
_EXTRA_KINDS: tuple[ExtraKind, ...] = ("walk", "screen", "scout")


FailureKind = Literal[
    "training", "non_finite", "timeout", "hang", "worker_died", "killed"
]
"""Why a run failed (spec section 4.5). `training` and `non_finite` are the run's own failures
and count against its arm; `timeout`, `hang` and `worker_died` are infrastructure losses,
reissued on the same seed; `killed` is a job stopped because its arm is no longer live."""

_NON_FINITE_REQUIRED: tuple[str, ...] = ("what", "iteration", "env_steps")


class NonFiniteError(RuntimeError):
    """A non-finite value in training; the pool records it as a `non_finite` failure.

    `diagnosis` must name `what` was non-finite, the `iteration` and the `env_steps` count
    (ValueError otherwise). The message is one line: "non-finite <what> at iteration
    <iteration> (env step <env_steps>)", then every other key in sorted order as key=value.
    """

    diagnosis: Mapping[str, float | int | str]

    def __init__(self, diagnosis: Mapping[str, float | int | str]) -> None:
        missing = [k for k in _NON_FINITE_REQUIRED if k not in diagnosis]
        if missing:
            raise ValueError(
                f"NonFiniteError diagnosis lacks required keys {missing}; got {sorted(diagnosis)}"
            )
        head = (
            f"non-finite {diagnosis['what']} at iteration {diagnosis['iteration']} "
            f"(env step {diagnosis['env_steps']})"
        )
        rest = [
            f"{k}={diagnosis[k]}"
            for k in sorted(diagnosis)
            if k not in _NON_FINITE_REQUIRED
        ]
        super().__init__(" ".join([head, *rest]))
        self.diagnosis = dict(diagnosis)

    def __reduce__(
        self,
    ) -> tuple[type["NonFiniteError"], tuple[dict[str, float | int | str]]]:
        # The default rebuilds from `args` (the message), which __init__ does not take.
        return (type(self), (dict(self.diagnosis),))


class BudgetExceeded(RuntimeError):
    """Total simulator steps went past the budget."""


class InvalidStartState(ValueError):
    """A reset method proposed a start state the env must not train on."""

    def __init__(self, method_name: str, row: int, reason: str) -> None:
        super().__init__(
            f"method {method_name!r} returned an invalid start state at row {row}: {reason}"
        )
        self.method_name = method_name
        self.row = row


@dataclass(frozen=True)
class StartStates:
    """Batch of start states; every field has `n` rows. `extra` may be `(n, 0)`."""

    qpos: Tensor
    qvel: Tensor
    extra: Tensor

    def __post_init__(self) -> None:
        if not (self.qpos.shape[0] == self.qvel.shape[0] == self.extra.shape[0]):
            raise ValueError(
                "qpos, qvel and extra must have the same number of rows, got "
                f"{self.qpos.shape[0]}, {self.qvel.shape[0]}, {self.extra.shape[0]}"
            )

    @property
    def n(self) -> int:
        return self.qpos.shape[0]

    def index(self, idx: Tensor) -> "StartStates":
        return StartStates(self.qpos[idx], self.qvel[idx], self.extra[idx])

    @staticmethod
    def cat(states: list["StartStates"]) -> "StartStates":
        if not states:
            raise ValueError("cat needs at least one StartStates")
        return StartStates(
            torch.cat([s.qpos for s in states]),
            torch.cat([s.qvel for s in states]),
            torch.cat([s.extra for s in states]),
        )


@dataclass(frozen=True)
class Box:
    """Axis-aligned bounds over `concat(qpos, qvel)`."""

    low: Tensor
    high: Tensor


class StepCounter:
    """Counts simulator steps against a hard budget; train and extra steps both count."""

    def __init__(self, *, budget: int) -> None:
        if budget <= 0:
            raise ValueError(f"budget must be positive, got {budget}")
        self._budget = budget
        self._train = 0
        self._extra: dict[str, int] = dict.fromkeys(_EXTRA_KINDS, 0)

    @property
    def train(self) -> int:
        return self._train

    @property
    def extra(self) -> dict[str, int]:
        return dict(self._extra)

    @property
    def total(self) -> int:
        return self._train + sum(self._extra.values())

    def add_train(self, n: int) -> None:
        self._check_count(n)
        self._train += n
        self._check_budget()

    def add_extra(self, n: int, kind: ExtraKind) -> None:
        self._check_count(n)
        if kind not in self._extra:
            raise ValueError(
                f"unknown extra kind {kind!r}; expected one of {_EXTRA_KINDS}"
            )
        self._extra[kind] += n
        self._check_budget()

    @staticmethod
    def _check_count(n: int) -> None:
        if n < 0:
            raise ValueError(f"step count must be non-negative, got {n}")

    def _check_budget(self) -> None:
        if self.total > self._budget:
            raise BudgetExceeded(f"step budget exceeded: {self.total} > {self._budget}")


@dataclass(frozen=True)
class Outcomes:
    """Finished episodes, one row each. `ep_len` counts the env clock, so it includes the
    staggered offset for first episodes; `full` is False for those. `start_step` is the
    number of vector steps completed before the episode began (negative for first episodes).
    `first_reward_step` is the episode clock (`ep_step`, same clock as `ep_len`) on the step
    the reward was first > 0, or -1 when `reached_reward` is False."""

    env_ids: Tensor
    ic_ids: Tensor
    ret: Tensor
    success: Tensor
    ep_len: Tensor
    reached_reward: Tensor
    first_reward_step: Tensor
    full: Tensor
    start_step: Tensor

    @staticmethod
    def cat(outcomes: list["Outcomes"]) -> "Outcomes":
        if not outcomes:
            raise ValueError("cat needs at least one Outcomes")
        return Outcomes(
            *(
                torch.cat([getattr(o, f.name) for o in outcomes])
                for f in fields(Outcomes)
            )
        )


@dataclass(frozen=True)
class StepOut:
    """One vector step. `obs` is after any reset; `final_obs` is before it (bootstrap value
    for truncated envs). `ic_ids` are the ids of each env's current episode, after reset."""

    obs: Tensor
    reward: Tensor
    terminated: Tensor
    truncated: Tensor
    final_obs: Tensor
    ic_ids: Tensor
    outcomes: Outcomes | None


@dataclass(frozen=True)
class RolloutStats:
    """PPO rollout data handed to scores. `ic_ids`, `adv`, `returns` and `values` are `(T, N)`
    (`T` vector steps, `N` envs); `start_obs` holds the observation at each IC's start, and
    `critic` maps a batch of observations to values in one call. `adv` must be raw GAE, not
    normalised per batch: the critic-loss scores read its sign and scale.

    `start_features` is `(capacity, f)`: row `i` holds the state features of IC `i`'s start
    state, valid for every IC (not only those in this rollout). The side-model scores read
    it; train.py must fill it from `state_features`, aligned by IC id like `start_obs`.

    `ic_versions` is `(T, N)` like `ic_ids`: the version of each cell's episode-start IC, from
    the method's `episode_versions()` stacked once per step next to `ic_ids`. Methods whose ICs
    get replaced (`visited_count`, `buffer_scored`) require it and drop cells whose IC was
    replaced after the episode started; it stays None for methods without versioned ICs."""

    ic_ids: Tensor
    adv: Tensor
    returns: Tensor
    values: Tensor
    start_obs: Tensor
    critic: Callable[[Tensor], Tensor]
    start_features: Tensor
    ic_versions: Tensor | None = None
