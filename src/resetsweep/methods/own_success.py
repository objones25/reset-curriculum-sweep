"""M4 `own_success`: restart from states on the agent's own successful trajectories
(shortlist section 3, method 4; finding C; spec 5.4).

Capture (spec 5.4: "An episode is captured when it succeeded; its states up to the first
success are stored, tagged with steps-to-success"). `offer_visited` arrives every
`visit_every` steps, so each env keeps the states offered during its current episode with
their `ep_step`, whether or not the table is full (a refresh needs them). When an episode
ends with `success`, its states up to and including `Outcomes.first_success_step` (the
episode clock on the step success was first held) are stored as one trajectory, each tagged
with steps-to-success `first_success_step - ep_step`; states after the first success are
never stored. A state offered on the first-success step itself is kept, tagged 0 (ours: it is
the end of the successful approach; an episode started there still has to hold the goal for
`hold_steps`). Reward without success captures nothing: on a dense task the reward is paid
from the first step, and capturing on it stored one-state "trajectories" (audit W4 section
4). Stored states go through `prepare_candidates` (unlimited hinges wrapped into [-pi, pi),
then `task.is_valid`): invalid rows are dropped, the rest keep their order and tags, and a
trajectory with no valid state is not stored. A trajectory has room for every offer of a
whole episode: `M = states_per_trajectory(task) = ceil(task.max_steps / visit_every)` (66
for the 528-step maze_trap), so nothing before the success is cut. Episodes that started
from a stored state are not captured (ours): their trajectory is a tail of one already
stored, and storing them would fill the slots with tails of the first success.

IC table. Fixed: `max_trajectories x M` slots (`table_capacity(task)`); trajectory `t`
owns slots `[t * M, t * M + n_t)`, ordered in time (the slot nearest the success last).
While the table has room every captured success is stored.

Refresh (spec 5.4: "When the table is full, a new successful trajectory replaces the oldest
one, at most one per 2.0 episode lengths"). Once the table is full, a captured success is
stored only when `refresh_every_episodes * task.max_steps` vector steps (`interval_vsteps`,
the decimal count rounded up; `vector_steps`, read from the step counter) have passed since
the table last changed. It then takes the place of the trajectory stored longest ago: all
`M` of that trajectory's slots get a version bump and `score.forget`, its frontier window
is cleared, and its frontier restarts at the new trajectory's last state.
At most one refresh per reset call, and with the mark set by it, at most one per interval.
The mark is the vector step of the last store, a fill or a refresh, and it moves only when a
store changes the table: a due success whose states are all invalid leaves it, so the next
success still refreshes. Outcomes and rollout cells of episodes started from a replaced slot
are then stale and dropped (`ICVersions`), as for any IC table.

Draw. `uniform`: over every stored state of every stored trajectory. `frontier`: one
frontier index per trajectory, starting at the state nearest the success; candidates are the
frontier states, one per trajectory. Over the candidates the draw is uniform, or, with a
score, buffer_scored's step 2 (`score.probs` over the trusted candidates, the median of
those for untrusted ones, uniform when none is trusted). A `p_task` share goes to the task
start, and until the first trajectory is stored every reset does (inert). Every draw takes
`ctx.gen`, and candidates are listed by trajectory index then slot, so a run is set by its
seed. With the `steps_to_reward` score this is the score's rank weighting (beta = 1: weight
1/rank, tied ranks averaged): the draw favours the candidates nearest the success without
taking all of the probability, so `uniform` + S6 leans toward "restart next to the success"
rather than being uniform along the trajectory.

Frontier moves (2607.26417 L90: advance and retreat thresholds per context). The window is
the last `window` outcomes of episodes that started at the trajectory's current frontier
index. When it is full and its success rate is >= `advance` the index moves one state back
(further from the success); when it is <= `retreat` it moves one forward. The index stays
inside the trajectory, and the window empties whenever the index moves.
"""

import dataclasses
from typing import Literal

import torch
from torch import Tensor

from resetsweep.methods._slots import ICVersions, interval_vsteps, vector_steps
from resetsweep.methods.base import (
    METHODS,
    TASK_START_IC_ID,
    MethodBase,
    MethodContext,
    draw_concentration,
    mix_task_start,
    to_device,
)
from resetsweep.scores.base import ICTable, Score, median_fill
from resetsweep.scores.steps_to_reward import StepsToReward
from resetsweep.sim.env import VISIT_EVERY_DEFAULT
from resetsweep.tasks.base import Task, prepare_candidates
from resetsweep.types import Outcomes, ResetLedger, RolloutStats, StartStates

Order = Literal["uniform", "frontier"]
_ORDERS: tuple[Order, ...] = ("uniform", "frontier")

MAX_TRAJECTORIES_DEFAULT = 16
REFRESH_EVERY_EPISODES_DEFAULT = 2.0


def states_per_trajectory(task: Task) -> int:
    """Most offers one episode of `task` gets: `ceil(max_steps / visit_every)`. Offers come
    every `visit_every` vector steps, and an episode spans at most `max_steps` consecutive
    steps, which hold at most this many multiples of `visit_every`."""
    return -(-task.max_steps // VISIT_EVERY_DEFAULT)


def table_capacity(
    task: Task, *, max_trajectories: int = MAX_TRAJECTORIES_DEFAULT
) -> int:
    """IC-table size for `task`; the score's capacity must equal it."""
    return max_trajectories * states_per_trajectory(task)


@METHODS.register("own_success")
class OwnSuccess(MethodBase):
    """Restarts along stored successful trajectories; see the module docstring.

    Like `SlotBuffer` methods it drives its score: `reset` records outcomes (stale ones
    dropped) and `update` calls `score.observe_rollout` on current cells; with the
    `steps_to_reward` score it also calls `set_steps` for every stored state. The score is
    optional (`accepts_scores`); `phased` hands it a `success_band(pq)` score directly.

    Host syncs: none in `offer_visited`. `reset` syncs to find newly successful envs while
    the table has room or a refresh is due (never while a full table waits out its
    interval), and, in frontier order, to clear the windows of moved frontiers.
    """

    name = "own_success"
    accepts_scores = frozenset({"none", "steps_to_reward"})

    def __init__(
        self,
        ctx: MethodContext,
        *,
        order: Order = "uniform",
        advance: float = 0.8,
        retreat: float = 0.15,
        window: int = 10,
        max_trajectories: int = MAX_TRAJECTORIES_DEFAULT,
        refresh_every_episodes: float = REFRESH_EVERY_EPISODES_DEFAULT,
    ) -> None:
        if order not in _ORDERS:
            raise ValueError(f"order must be one of {_ORDERS}, got {order!r}")
        if not 0.0 <= retreat < advance <= 1.0:
            raise ValueError(
                f"retreat must be below advance, both in [0, 1]; got {retreat}, {advance}"
            )
        if window < 1 or max_trajectories < 1:
            raise ValueError(
                "window and max_trajectories must be at least 1, "
                f"got {window}, {max_trajectories}"
            )
        capacity = table_capacity(ctx.task, max_trajectories=max_trajectories)
        if ctx.score is not None and ctx.score.capacity != capacity:
            raise ValueError(
                f"score capacity {ctx.score.capacity} must equal the IC table size "
                f"{capacity} (table_capacity(task, max_trajectories=...))"
            )
        super().__init__(ctx)
        self._score: Score | None = ctx.score
        self._order: Order = order
        self._advance = advance
        self._retreat = retreat
        self._window = window
        self._k = max_trajectories
        self._m = states_per_trajectory(ctx.task)
        self._capacity = capacity
        self._refresh_vsteps = interval_vsteps(
            refresh_every_episodes, ctx.task.max_steps, name="refresh_every_episodes"
        )
        self._last_store_vsteps = 0  # the refresh mark: vector step of the last store
        d, n_env = ctx.device, ctx.num_envs
        canon = ctx.task.canonical_start()
        nq, nv, ne = canon.qpos.shape[1], canon.qvel.shape[1], ctx.task.extra_dim
        # IC table
        self._qpos = torch.zeros(capacity, nq, device=d)
        self._qvel = torch.zeros(capacity, nv, device=d)
        self._extra = torch.zeros(capacity, ne, device=d)
        self._steps = torch.zeros(capacity, dtype=torch.long, device=d)
        self._versions = ICVersions(capacity, n_env, d, owner=self.name)
        self._n_traj = 0
        self._stored = torch.zeros(0, dtype=torch.long, device=d)  # filled slot ids
        self._traj_len = torch.zeros(max_trajectories, dtype=torch.long, device=d)
        # Store order of each trajectory (host ints): the refresh replaces the smallest.
        self._stored_seq: list[int] = []
        self._n_stores = 0
        self._frontier = torch.zeros(max_trajectories, dtype=torch.long, device=d)
        self._frontier_window = ICTable(max_trajectories, d, history=window)
        # Current episode per env: one row per offer, M rows hold a whole episode.
        rows = self._m
        self._rows = rows
        self._ep_qpos = torch.zeros(n_env, rows, nq, device=d)
        self._ep_qvel = torch.zeros(n_env, rows, nv, device=d)
        self._ep_extra = torch.zeros(n_env, rows, ne, device=d)
        self._ep_step = torch.full((n_env, rows), -1, dtype=torch.long, device=d)
        self._ep_count = torch.zeros(n_env, dtype=torch.long, device=d)

    def offer_visited(
        self,
        env_ids: Tensor,
        qpos: Tensor,
        qvel: Tensor,
        extra: Tensor,
        ep_step: Tensor,
    ) -> None:
        # A ring per env; it never wraps at the default visit_every (M rows per episode).
        pos = self._ep_count[env_ids] % self._rows
        self._ep_qpos[env_ids, pos] = qpos
        self._ep_qvel[env_ids, pos] = qvel
        self._ep_extra[env_ids, pos] = extra
        self._ep_step[env_ids, pos] = ep_step
        self._ep_count[env_ids] += 1

    def reset(
        self, env_ids: Tensor, outcomes: Outcomes | None
    ) -> tuple[StartStates, Tensor]:
        if outcomes is not None:
            fresh = self._versions.drop_stale(outcomes)
            if self._score is not None:
                self._score.record(fresh)
            if self._order == "frontier" and self._n_traj > 0:
                self._move_frontiers(fresh)
        self.capture(env_ids, outcomes)
        if self._n_traj == 0:
            n = env_ids.numel()
            self.ctx.resets.note(env_ids, ResetLedger.FALLBACK)
            states = to_device(
                self.ctx.task.sample_start(n, self.ctx.gen), self.ctx.device
            )
            ids = torch.full(
                (n,), TASK_START_IC_ID, dtype=torch.long, device=self.ctx.device
            )
        else:
            states, ids = mix_task_start(
                self.ctx, env_ids, lambda ids: self._draw(ids.numel())
            )
        self._versions.start(env_ids, ids)
        return states, ids

    def capture(self, env_ids: Tensor, outcomes: Outcomes | None) -> None:
        """Store the trajectories of `outcomes` that succeeded (while the table has room, or
        one as a due refresh) and start a fresh trajectory for each of `env_ids`. `reset`
        calls it; `phased` calls it directly while another method draws the starts."""
        if outcomes is not None and (self._n_traj < self._k or self._refresh_due()):
            ok = (
                outcomes.success
                & (outcomes.first_success_step >= 0)
                & ~self._versions.started_from_table(outcomes.env_ids)
            )
            envs = outcomes.env_ids[ok].tolist()
            firsts = outcomes.first_success_step[ok].tolist()
            for env, first in zip(envs, firsts, strict=True):  # one store each, at most
                if self._n_traj < self._k:
                    self._store(env, first, self._n_traj)
                elif self._refresh_due():
                    self._store(env, first, self._oldest())
                else:
                    break
        self._ep_step[env_ids] = -1
        self._ep_count[env_ids] = 0
        self._versions.start(env_ids, torch.full_like(env_ids, TASK_START_IC_ID))

    def update(self, it: int, stats: RolloutStats) -> dict[str, float]:
        del it
        cells = self._versions.current_cells(stats)
        if self._score is not None:
            filled = torch.zeros(
                self._k * self._m, dtype=torch.bool, device=self.ctx.device
            )
            filled[self._stored] = True
            self._score.observe_rollout(dataclasses.replace(cells, start_filled=filled))
        return {}

    def episode_versions(self) -> Tensor:
        """`(num_envs,)` 0 for an episode started from a stored state, -1 for a task start."""
        return self._versions.episode_versions()

    def ic_states(self) -> StartStates:
        return StartStates(self._qpos.clone(), self._qvel.clone(), self._extra.clone())

    def diagnostics(self) -> dict[str, float]:
        """`buffer_size`: stored states; `trajectories`: stored trajectories.
        `effective_pool_share` and `max_draw_prob`: `draw_concentration` of the draw over
        every stored state (before p_task), a state that is not a candidate counting with
        weight 0, so in frontier order the share is at most trajectories / stored states.
        `trusted_share`: stored states the score trusts over `buffer_size`, NaN without a
        score. All NaN while inert. `frontier_steps_to_reward`
        (frontier order, its key unchanged): mean steps-to-success of the frontier states
        (NaN while inert)."""
        n_stored = self._stored.numel()
        nan = float("nan")
        draw = {"effective_pool_share": nan, "max_draw_prob": nan}
        trusted = nan
        frontier_steps = nan
        if n_stored > 0:
            draw = draw_concentration(self._stored_draw_probs())
            if self._score is not None:
                _, trusted_ids = self._score.values(self._stored)
                trusted = float(trusted_ids.float().mean())
            front = self._frontier_slots()
            frontier_steps = float(self._steps[front].float().mean())
        # Always present, NaN without a score: `phased` switches into this method mid-run,
        # and a key that stopped being logged would leave a stale value in the summary.
        diag = {
            "buffer_size": float(n_stored),
            **draw,
            "trusted_share": trusted,
            "trajectories": float(self._n_traj),
        }
        if self._order == "frontier":
            diag["frontier_steps_to_reward"] = frontier_steps
        return diag

    def _stored_draw_probs(self) -> Tensor:
        """`(buffer_size,)` the draw's weight of each stored state, in `_stored` order."""
        table = torch.zeros(self._capacity, device=self.ctx.device)
        cands = self._candidates()
        table[cands] = self._weights(cands)
        return table[self._stored]

    @property
    def n_trajectories(self) -> int:
        """Stored trajectories (at most `max_trajectories`)."""
        return self._n_traj

    def _refresh_due(self) -> bool:
        return vector_steps(self.ctx) - self._last_store_vsteps >= self._refresh_vsteps

    def _oldest(self) -> int:
        return min(range(self._n_traj), key=self._stored_seq.__getitem__)

    def _slots_of(self, t: int) -> Tensor:
        """Every slot trajectory `t` owns, stored or not."""
        return torch.arange(t * self._m, (t + 1) * self._m, device=self.ctx.device)

    def _store(self, env: int, first: int, t: int) -> None:
        """Store `env`'s episode up to `first` as trajectory `t`: a new one (`t ==
        n_trajectories`) or a refresh of a stored one. Nothing changes when no state is
        valid."""
        steps = self._ep_step[env]
        keep = ((steps >= 0) & (steps <= first)).nonzero(as_tuple=True)[0]
        rows = keep[torch.argsort(steps[keep], stable=True)][-self._m :]
        raw = StartStates(
            self._ep_qpos[env, rows],
            self._ep_qvel[env, rows],
            self._ep_extra[env, rows],
        )
        states, valid = prepare_candidates(self.ctx.task, raw)
        # Invalid rows are dropped; the rest keep their time order and steps-to-success.
        rows, states = rows[valid], states.index(valid)
        n = rows.numel()
        if n == 0:  # no valid state before the success: nothing to restart from
            return
        if t < self._n_traj:
            self._clear(t)
        else:
            self._n_traj += 1
            self._stored_seq.append(0)
        ids = torch.arange(t * self._m, t * self._m + n, device=self.ctx.device)
        self._qpos[ids] = states.qpos
        self._qvel[ids] = states.qvel
        self._extra[ids] = states.extra
        self._steps[ids] = first - steps[rows]
        self._traj_len[t] = n
        self._frontier[t] = n - 1
        self._stored_seq[t] = self._n_stores
        self._n_stores += 1
        self._last_store_vsteps = vector_steps(self.ctx)
        lengths = self._traj_len[: self._n_traj].tolist()
        self._stored = torch.cat(
            [self._slots_of(u)[:length] for u, length in enumerate(lengths)]
        )
        if isinstance(self._score, StepsToReward):
            self._score.set_steps(ids, self._steps[ids])

    def _clear(self, t: int) -> None:
        """Empty stored trajectory `t` before a refresh: outcomes of episodes started from
        its slots become stale, and its score and frontier window restart."""
        slots = self._slots_of(t)
        self._versions.bump(slots)
        self._qpos[slots] = 0.0
        self._qvel[slots] = 0.0
        self._extra[slots] = 0.0
        self._steps[slots] = 0
        if self._score is not None:
            self._score.forget(slots)
        self._frontier_window.forget(torch.tensor([t], device=self.ctx.device))

    def _frontier_slots(self) -> Tensor:
        t = torch.arange(self._n_traj, device=self.ctx.device)
        return t * self._m + self._frontier[: self._n_traj]

    def _candidates(self) -> Tensor:
        return self._stored if self._order == "uniform" else self._frontier_slots()

    def _weights(self, cands: Tensor) -> Tensor:
        uniform = torch.full(
            (cands.numel(),), 1.0 / cands.numel(), device=self.ctx.device
        )
        if self._score is None:
            return uniform
        _, trusted = self._score.values(cands)
        p_s = torch.zeros_like(uniform)
        trusted_ids = cands[trusted]
        if trusted_ids.numel() > 0:
            p_s[trusted] = self._score.probs(trusted_ids)
        p_s = median_fill(p_s, trusted)
        total = p_s.sum()
        return torch.where(total > 0, p_s / total.clamp(min=1e-30), uniform)

    def _draw(self, k: int) -> tuple[StartStates, Tensor]:
        cands = self._candidates()
        pick = torch.multinomial(
            self._weights(cands), k, replacement=True, generator=self.ctx.gen
        )
        idx = cands[pick]
        return StartStates(self._qpos[idx], self._qvel[idx], self._extra[idx]), idx

    def _move_frontiers(self, outcomes: Outcomes) -> None:
        ic = outcomes.ic_ids
        traj = ic.clamp(min=0) // self._m
        at_front = (ic >= 0) & (ic == traj * self._m + self._frontier[traj])
        tagged = torch.where(at_front, traj, torch.full_like(traj, -1))
        self._frontier_window.record(dataclasses.replace(outcomes, ic_ids=tagged))
        t = torch.arange(self._n_traj, device=self.ctx.device)
        full = self._frontier_window.count(t) >= self._window
        rate = self._frontier_window.success_rate(t)
        back = (full & (rate >= self._advance)).long()
        forward = (full & (rate <= self._retreat)).long()
        old = self._frontier[: self._n_traj]
        last = self._traj_len[: self._n_traj] - 1
        new = torch.minimum((old - back + forward).clamp(min=0), last)
        moved = t[new != old]
        self._frontier[: self._n_traj] = new
        if moved.numel() > 0:
            self._frontier_window.forget(moved)
