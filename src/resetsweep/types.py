"""Shared value types: start states, state boxes, the step-budget counter, the failure
kinds of a run (spec section 4.5), and the reset ledger (spec section 6)."""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from typing import ClassVar, Literal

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
    the reward was first > 0, or -1 when `reached_reward` is False. `first_success_step` is
    the same clock on the step success was first held (the step `success` became True: the
    task's `success_now` had been true for `hold_steps` consecutive steps), or -1 when
    `success` is False."""

    env_ids: Tensor
    ic_ids: Tensor
    ret: Tensor
    success: Tensor
    ep_len: Tensor
    reached_reward: Tensor
    first_reward_step: Tensor
    first_success_step: Tensor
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


class ResetLedgerError(RuntimeError):
    """A broken ledger invariant, found when the window is taken: a reset noted other than
    exactly once, a source code outside TASK/POOL/FALLBACK, or a full episode settled for an
    env that was never given a start source. A programmer error, never an operating one."""


# Slots of `ResetLedger._window`, one int64 vector so `take` reads it in one host sync.
_W_TASK, _W_POOL, _W_FALLBACK = 0, 1, 2
_W_TASK_N, _W_POOL_N = 3, 4  # full episodes by start source (task-like, pool)
_W_TASK_WINS, _W_POOL_WINS = 5, 6
_W_BAD_CODE, _W_MISNOTED, _W_UNSOURCED, _W_NOT_POOL = 7, 8, 9, 10
_W_SIZE = 11


def _rate(wins: int, n: int) -> float:
    return wins / n if n > 0 else math.nan


class ResetLedger:
    """Resets counted by source, and full episodes settled by the source they started from
    (spec section 6, "Resets by source" and "A churn-proof wasted-reset measure").

    - **Sources.** `TASK`: the `p_task` draw sent the reset to the task's own start
      distribution. `POOL`: the method's pool served it. `FALLBACK`: the pool could not serve
      it (empty, below its fill, inert), so it went to the task start without a `p_task` draw.
    - **Noting.** Every reset is noted exactly once with one source (`note`); `VecEnv` checks
      it after each reset (`close_reset`). `fell_back(env_ids)` turns envs noted POOL into
      FALLBACK, for a pool draw that could not serve them after `mix_task_start` noted them:
      their counts move and their episodes settle as task-side episodes. Task 18's bounded
      redraw in `Visited._draw` must call `fell_back(env_ids)` with the envs it fills from the
      task start (the draw is given its env ids, `methods.base.DrawFn`).
    - **Episodes.** `settle(outcomes)`, called by `VecEnv` before the method resets the
      finished envs, counts the full episodes among them (`Outcomes.full`), each by the
      source its env was last noted with, which is the one it started from. An episode ends
      when it terminates or is truncated at `max_steps`; both settle alike, by `full` alone.
      A first episode with a staggered clock is not full and is not counted. TASK and
      FALLBACK episodes are task episodes; POOL episodes are pool episodes.
    - **Windows.** `take()` returns this window's counts and empties them; the pool success
      share and `resets/wasted_share = 1 - pool_success_share` are cumulative over the run.
      Shares with a zero denominator are NaN.

    Everything stays on `device`; `note`, `settle` and `close_reset` never sync the host.
    Broken invariants are counted on the device and raised as `ResetLedgerError` by `take`,
    which syncs once. `pool_success_share` syncs once per call; `fell_back` never syncs. A bad
    *int* source raises at once.
    """

    TASK: ClassVar[int] = 0
    POOL: ClassVar[int] = 1
    FALLBACK: ClassVar[int] = 2
    _NO_SOURCE: ClassVar[int] = -1

    def __init__(self, num_envs: int, device: str) -> None:
        if num_envs <= 0:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        self.num_envs = num_envs
        self.device = device
        long = torch.long
        self._start = torch.full(
            (num_envs,), self._NO_SOURCE, dtype=long, device=device
        )
        self._noted = torch.zeros(num_envs, dtype=long, device=device)
        self._window = torch.zeros(_W_SIZE, dtype=long, device=device)
        self._pool_total = torch.zeros(
            2, dtype=long, device=device
        )  # (n, wins), cumulative

    def note(self, env_ids: Tensor, source: Tensor | int) -> None:
        """Note the start source of `env_ids`' new episodes: one code per row, or one for all."""
        if env_ids.dim() != 1:
            raise ValueError(f"env_ids must be 1-D, got shape {tuple(env_ids.shape)}")
        if isinstance(source, Tensor):
            if source.dtype == torch.bool or source.is_floating_point():
                raise TypeError(
                    f"source codes must be an integer tensor, got {source.dtype}"
                )
            if source.shape != env_ids.shape:
                raise ValueError(
                    f"one source code per env expected: {tuple(source.shape)} codes for "
                    f"{tuple(env_ids.shape)} envs"
                )
            codes = source.to(device=self.device, dtype=torch.long)
            bad = (codes < self.TASK) | (codes > self.FALLBACK)
            self._window[_W_BAD_CODE] += bad.sum()
        else:
            if isinstance(source, bool) or source not in (
                self.TASK,
                self.POOL,
                self.FALLBACK,
            ):
                raise ValueError(
                    f"source {source!r} is not TASK (0), POOL (1) or FALLBACK (2)"
                )
            codes = torch.full(
                env_ids.shape, source, dtype=torch.long, device=self.device
            )
        ids = env_ids.to(self.device)
        self._start[ids] = codes
        self._noted.index_add_(0, ids, torch.ones_like(codes))
        self._window.index_add_(
            0, codes.clamp(self.TASK, self.FALLBACK), torch.ones_like(codes)
        )

    def close_reset(self, env_ids: Tensor) -> None:
        """End one reset of `env_ids`: each must have been noted exactly once since the last
        `close_reset`, and no other env at all (checked at `take`)."""
        expected = torch.zeros_like(self._noted)
        expected[env_ids.to(self.device)] = 1
        self._window[_W_MISNOTED] += (self._noted != expected).sum()
        self._noted.zero_()

    def fell_back(self, env_ids: Tensor) -> None:
        """`env_ids`, noted POOL in this reset, were served from the task start instead: their
        start source becomes FALLBACK (so their episodes settle as task-side episodes) and the
        window's counts move from pool to fallback. A row is a violation, raised at `take`,
        unless its env was noted POOL in the current (not yet closed) reset and appears once
        in `env_ids`; only valid rows move."""
        ids = env_ids.to(self.device)
        hits = torch.zeros_like(self._noted).index_add_(0, ids, torch.ones_like(ids))
        valid = (
            (self._start[ids] == self.POOL) & (self._noted[ids] == 1) & (hits[ids] == 1)
        )
        moved = valid.sum()
        self._window[_W_NOT_POOL] += ids.numel() - moved
        self._window[_W_POOL] -= moved
        self._window[_W_FALLBACK] += moved
        # where, not a boolean index: a boolean index would sync the host
        self._start[ids] = torch.where(valid, self.FALLBACK, self._start[ids])

    def settle(self, outcomes: Outcomes) -> None:
        """Count `outcomes`' full episodes by the source their env was started from."""
        src = self._start[outcomes.env_ids.to(self.device)]
        full = outcomes.full.to(self.device)
        win = full & outcomes.success.to(self.device)
        pool = (src == self.POOL).long()
        self._window[_W_UNSOURCED] += (full & (src == self._NO_SOURCE)).sum()
        self._window.index_add_(0, _W_TASK_N + pool, full.long())
        self._window.index_add_(0, _W_TASK_WINS + pool, win.long())
        self._pool_total += torch.stack(
            [(full.long() * pool).sum(), (win.long() * pool).sum()]
        )

    def take(self) -> dict[str, float]:
        """This window's metrics, then the window is emptied (one host sync)."""
        w, (pool_n_total, pool_wins_total) = self._sync()
        self._window.zero_()
        if w[_W_BAD_CODE] or w[_W_MISNOTED] or w[_W_UNSOURCED] or w[_W_NOT_POOL]:
            raise ResetLedgerError(
                f"reset ledger: {w[_W_BAD_CODE]} notes with a source code outside "
                f"{{0, 1, 2}}, {w[_W_MISNOTED]} envs not noted exactly once in a reset, "
                f"{w[_W_UNSOURCED]} full episodes with no start source, "
                f"{w[_W_NOT_POOL]} fallbacks of envs not started from the pool"
            )
        task, pool = w[_W_TASK], w[_W_POOL]
        share = _rate(pool_wins_total, pool_n_total)
        return {
            "resets/task": float(task),
            "resets/pool": float(pool),
            "resets/fallback": float(w[_W_FALLBACK]),
            "resets/task_share": _rate(task, task + pool),
            "episodes/task_n": float(w[_W_TASK_N]),
            "episodes/pool_n": float(w[_W_POOL_N]),
            "episodes/task_success": _rate(w[_W_TASK_WINS], w[_W_TASK_N]),
            "episodes/pool_success": _rate(w[_W_POOL_WINS], w[_W_POOL_N]),
            "resets/wasted_share": 1.0 - share,
        }

    def pool_success_share(self) -> float:
        """Success share of every full pool episode so far; NaN before the first one."""
        n, wins = self._pool_total.tolist()
        return _rate(wins, n)

    def _sync(self) -> tuple[list[int], list[int]]:
        both: list[int] = torch.cat([self._window, self._pool_total]).tolist()
        return both[:_W_SIZE], both[_W_SIZE:]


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
    replaced after the episode started; it stays None for methods without versioned ICs.

    `start_filled` is `(capacity,)` bool: which rows of `start_obs` / `start_features` hold a
    filled IC (unfilled rows are the table's zero placeholders). None means every row is
    filled. Methods whose table fills over time set it before `observe_rollout`."""

    ic_ids: Tensor
    adv: Tensor
    returns: Tensor
    values: Tensor
    start_obs: Tensor
    critic: Callable[[Tensor], Tensor]
    start_features: Tensor
    ic_versions: Tensor | None = None
    start_filled: Tensor | None = None
