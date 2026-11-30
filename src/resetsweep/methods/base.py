"""The reset-method protocol, its shared context and the task-start mixing helper.

A method decides where each episode starts. `VecEnv` calls `reset` for every finished
episode (and once for all envs at the start) and `offer_visited` every `visit_every` steps;
the training loop calls `update` once per PPO iteration and logs `diagnostics`.

`ic_id` convention: `-1` marks a task-start row (from `task.sample_start`); scores ignore
those rows. Ids `>= 0` name an initial condition a score may track.

Reset sources (spec section 6): every `reset` notes each row's source on `ctx.resets` exactly
once: `TASK` for a `p_task` draw to the task start (and every `uniform` reset), `POOL` for a
row the method's pool serves, `FALLBACK` when the pool cannot serve the reset at all (empty,
below its fill, inert) and it goes to the task start without a `p_task` draw. `visited`'s
pool rows keep ic id -1, so the ic id does not tell the source; the ledger does.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Protocol

import torch
from torch import Tensor

from resetsweep.registry import make_registry
from resetsweep.scores.base import Score
from resetsweep.sim.rollouts import Rollouts
from resetsweep.tasks.base import Task
from resetsweep.types import (
    Outcomes,
    ResetLedger,
    RolloutStats,
    StartStates,
    StepCounter,
)

METHODS = make_registry("method")

P_TASK_DEFAULT = 0.5
P_TASK_SWEEP = (0.0, 0.2, 0.5, 0.8, 1.0)
TASK_START_IC_ID = -1
SPREAD_EPS = 1e-8
# A float32 draw over 2**16 entries sums to 1 within about 1e-4; a real mistake (a missing
# renormalisation, a dropped share) is off by far more.
PROBS_SUM_ATOL = 1e-3

DrawFn = Callable[[Tensor], tuple[StartStates, Tensor]]
"""A pool draw for the rows `mix_task_start` sends to the pool: given those rows' env ids
(`k` of them, already noted POOL), it returns `k` states and their `k` ic ids. A draw that
cannot serve some of them fills them from the task start and calls
`ctx.resets.fell_back(those env ids)`."""


@dataclass(frozen=True)
class MethodContext:
    """Everything a method is built from. `p_task` is the share of resets sent to the
    task's own start distribution; it must be in [0, 1]. `resets` is the run's reset ledger;
    the method notes the source of every reset on it. `VecEnv` checks that the ledger has
    one row per env (method tests reset more rows than envs, on a larger ledger)."""

    task: Task
    num_envs: int
    device: str
    gen: torch.Generator
    score: Score | None
    rollouts: Rollouts
    counter: StepCounter
    p_task: float
    resets: ResetLedger

    def __post_init__(self) -> None:
        if not 0.0 <= self.p_task <= 1.0:
            raise ValueError(f"p_task must be in [0, 1], got {self.p_task}")
        if self.num_envs <= 0:
            raise ValueError(f"num_envs must be positive, got {self.num_envs}")


class Method(Protocol):
    """Contract between a reset method and `VecEnv` / the training loop.

    `diagnostics()` returns floats and must contain `buffer_size`: the number of states or
    ICs currently held in the method's pool (0 if none). A method whose pool draw is not
    uniform (`buffer_scored`, `visited_count`, `own_success`) adds `draw_concentration` of
    that draw over its pool, and `trusted_share`, the share of its pool its score trusts
    (NaN without a score); all NaN while the pool is empty. `ball`, `genetic` and `walk`
    draw uniformly over their population, so they add `trusted_share` only (spec section
    6; W4 section 11, instrument 2). Diagnostics only read state: they never draw from
    `ctx.gen` or change what the method does next.
    """

    name: str
    accepts_scores: ClassVar[frozenset[str]]

    def __init__(self, ctx: MethodContext, **settings: object) -> None: ...

    def reset(
        self, env_ids: Tensor, outcomes: Outcomes | None
    ) -> tuple[StartStates, Tensor]: ...

    def offer_visited(
        self,
        env_ids: Tensor,
        qpos: Tensor,
        qvel: Tensor,
        extra: Tensor,
        ep_step: Tensor,
    ) -> None: ...

    def update(self, it: int, stats: RolloutStats) -> dict[str, float]: ...

    def diagnostics(self) -> dict[str, float]: ...

    def ic_states(self) -> StartStates | None:
        """The IC table, or None for a method without stable IC ids.

        When not None it has exactly `capacity` rows (the score's capacity) and row `i` is the
        start state of IC `i`, so `reset` only returns ic ids `-1` or in `[0, capacity)`. Rows
        of ICs not yet filled hold zeros: they are placeholders, never drawn and never valid
        states. train.py builds `RolloutStats.start_obs` and `start_features` from this table
        (via `task.observe` / `task.state_features`) so both stay aligned by IC id. The table
        is a copy; it changes whenever an IC is replaced, so rebuild it once per update.

        Methods that return a table also expose `episode_versions() -> Tensor` `(num_envs,)`;
        train.py stacks it once per step into `RolloutStats.ic_versions`, which their
        `update` requires (ValueError if None) to drop cells of replaced ICs.
        """
        ...


class MethodBase:
    """Defaults for methods with no visited-state intake, no learning and no pool."""

    name: str
    accepts_scores: ClassVar[frozenset[str]] = frozenset({"none"})

    def __init__(self, ctx: MethodContext) -> None:
        self.ctx = ctx

    def offer_visited(
        self,
        env_ids: Tensor,
        qpos: Tensor,
        qvel: Tensor,
        extra: Tensor,
        ep_step: Tensor,
    ) -> None:
        del env_ids, qpos, qvel, extra, ep_step

    def update(self, it: int, stats: RolloutStats) -> dict[str, float]:
        del it, stats
        return {}

    def ic_states(self) -> StartStates | None:
        return None

    def diagnostics(self) -> dict[str, float]:
        return {"buffer_size": 0.0}


def mix_task_start(
    ctx: MethodContext, env_ids: Tensor, draw_fn: DrawFn
) -> tuple[StartStates, Tensor]:
    """Start states for `env_ids`: each row independently comes from `task.sample_start`
    (with `ic_id = -1`) with probability `ctx.p_task`, otherwise from `draw_fn`, given the
    env ids of those `k` rows (`DrawFn`). Row order follows `env_ids`. Notes each row on
    `ctx.resets` as `TASK` or `POOL` before `draw_fn` runs, so a draw that cannot serve its
    rows can move them to fallback (`ResetLedger.fell_back`).

    Host-syncs once to size the two groups, which `VecEnv` already does on reset steps.
    """
    n = env_ids.numel()
    to_task = torch.rand(n, generator=ctx.gen, device=ctx.device) < ctx.p_task
    ctx.resets.note(env_ids, torch.where(to_task, ResetLedger.TASK, ResetLedger.POOL))
    task_rows = to_task.nonzero(as_tuple=True)[0]
    other_rows = (~to_task).nonzero(as_tuple=True)[0]
    parts: list[StartStates] = []
    ids: list[Tensor] = []
    if task_rows.numel() > 0:
        k = task_rows.numel()
        parts.append(to_device(ctx.task.sample_start(k, ctx.gen), ctx.device))
        ids.append(
            torch.full((k,), TASK_START_IC_ID, dtype=torch.long, device=ctx.device)
        )
    if other_rows.numel() > 0:
        states, ic_ids = draw_fn(env_ids[other_rows])
        _check_draw(states, ic_ids, other_rows.numel())
        parts.append(states)
        ids.append(ic_ids)
    order = torch.cat([task_rows, other_rows])
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(n, device=ctx.device)
    return StartStates.cat(parts).index(inverse), torch.cat(ids)[inverse]


def spread_ok(lp: Tensor, trusted: Tensor, threshold: float) -> bool:
    """Cull only when at least 2 ICs are trusted and their relative spread
    `(max - min) / max(|median|, 1e-8)` reaches `threshold` (2503.19037 L298-312
    analogue: no selection while all scores are near equal)."""
    values = lp[trusted]
    if values.numel() < 2:
        return False
    scale = max(abs(float(values.median())), SPREAD_EPS)
    return float(values.max() - values.min()) / scale >= threshold


def _check_draw(states: StartStates, ic_ids: Tensor, k: int) -> None:
    if states.n != k or ic_ids.shape != (k,):
        raise ValueError(
            f"draw_fn returned {states.n} states and ic_ids {tuple(ic_ids.shape)}, expected {k}"
        )


def to_device(states: StartStates, device: str) -> StartStates:
    return StartStates(
        states.qpos.to(device), states.qvel.to(device), states.extra.to(device)
    )


def draw_concentration(probs: Tensor) -> dict[str, float]:
    """How concentrated a pool draw is (spec section 6), for a 1-D distribution `probs` over
    the `n` pool entries (before `p_task`): `effective_pool_share = exp(H(p)) / n`, with H
    the entropy in nats and `0 log 0 = 0`, so 1.0 for a uniform draw and `1 / n` for a draw
    on one entry; `max_draw_prob = max(p)`. Raises ValueError unless `probs` is a non-empty
    1-D tensor of finite, non-negative entries summing to 1 within `PROBS_SUM_ATOL`. A few
    host syncs (diagnostics only); it reads `probs` only."""
    if probs.dim() != 1 or probs.numel() == 0:
        raise ValueError(
            f"draw_concentration needs a non-empty 1-D distribution, got {tuple(probs.shape)}"
        )
    p = probs.detach().double()
    total = float(p.sum())
    if not bool(torch.isfinite(p).all()) or bool((p < 0).any()):
        raise ValueError("draw_concentration needs finite, non-negative probabilities")
    if abs(total - 1.0) > PROBS_SUM_ATOL:
        raise ValueError(
            f"draw_concentration needs probabilities summing to 1, got {total}"
        )
    entropy = -float(torch.special.xlogy(p, p).sum())  # xlogy(0, 0) = 0
    return {
        "effective_pool_share": math.exp(entropy) / p.numel(),
        "max_draw_prob": float(p.max()),
    }
