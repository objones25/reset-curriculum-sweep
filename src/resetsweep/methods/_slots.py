"""Shared base for visited-buffer methods with a stable IC table (`visited_count`,
`buffer_scored`), and the IC versioning those and `own_success` share (`ICVersions`).

Not a method itself (the leading underscore keeps `METHODS.load` from importing it as one).
"""

import dataclasses
import math
from fractions import Fraction
from typing import Final

import torch
from torch import Tensor

from resetsweep.methods.base import (
    TASK_START_IC_ID,
    MethodContext,
    draw_concentration,
    mix_task_start,
    to_device,
)
from resetsweep.methods.visited import CAPACITY_DEFAULT, DRAW_TRIES, Visited
from resetsweep.scores.base import Score
from resetsweep.types import Outcomes, ResetLedger, RolloutStats, StartStates

IC_CAPACITY_DEFAULT = 1024
PROMOTE_FRAC_DEFAULT = 0.1
PROMOTE_EVERY_EPISODES_DEFAULT: Final = 2.0


def vector_steps(ctx: MethodContext) -> int:
    """Vector steps of training so far: train env steps over the env count."""
    return ctx.counter.train // ctx.num_envs


def interval_vsteps(episodes: float, max_steps: int, *, name: str) -> int:
    """`episodes` episode lengths of `max_steps` in whole vector steps, rounded up, at least
    1. The count is read as the decimal it prints as (`Fraction(str(x))`): 0.1 episodes of a
    100-step task is 10 vector steps, where the binary float 0.1 (just above 1/10) would give
    11. `name` is the setting's name, for the error on a count that is not positive and
    finite."""
    if not (math.isfinite(episodes) and episodes > 0.0):
        raise ValueError(f"{name} must be positive and finite, got {episodes}")
    return max(1, math.ceil(Fraction(str(episodes)) * max_steps))


def countable_once_per_interval(last: int | None, now: int, interval: int) -> bool:
    """A retried event (a skipped plan, a rejected promotion target) that retries at every
    `update` counts at most once per interval of waiting: when none has been counted yet
    (`last` is None), or `interval` vector steps have passed since the last counted one."""
    return last is None or now - last >= interval


class ICVersions:
    """Version of each IC slot and of each env's episode-start IC, on device.

    A slot's version bumps whenever its IC is replaced (`bump`). `start` stamps each
    resetting env with the version of the IC it starts from (-1 for a task start). Outcomes
    and rollout cells whose stamp no longer matches the slot's version came from a replaced
    IC; `drop_stale` and `current_cells` turn their ic id into -1 so scores ignore them.
    """

    def __init__(
        self, capacity: int, num_envs: int, device: str, *, owner: str
    ) -> None:
        self.capacity = capacity
        self._owner = owner
        self.slot = torch.zeros(capacity, dtype=torch.long, device=device)
        self._env = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        self._ic_outcomes = torch.zeros((), dtype=torch.long, device=device)
        self._stale_outcomes = torch.zeros((), dtype=torch.long, device=device)

    def start(self, env_ids: Tensor, ids: Tensor) -> None:
        started = self.slot[ids.clamp(min=0)]
        self._env[env_ids] = torch.where(
            ids >= 0, started, torch.full_like(started, -1)
        )

    def bump(self, targets: Tensor) -> None:
        self.slot[targets] += 1

    def episode_versions(self) -> Tensor:
        """`(num_envs,)` version of each env's current episode-start IC (-1: task start)."""
        return self._env.clone()

    def started_from_table(self, env_ids: Tensor) -> Tensor:
        """`(k,)` bool: the env's current episode started from an IC slot."""
        return self._env[env_ids] >= 0

    def drop_stale(self, outcomes: Outcomes) -> Outcomes:
        ic = outcomes.ic_ids
        same = self.slot[ic.clamp(min=0)] == self._env[outcomes.env_ids]
        current = (ic >= 0) & same
        self._ic_outcomes += (ic >= 0).sum()
        self._stale_outcomes += ((ic >= 0) & ~same).sum()
        return dataclasses.replace(
            outcomes, ic_ids=torch.where(current, ic, torch.full_like(ic, -1))
        )

    def current_cells(self, stats: RolloutStats) -> RolloutStats:
        if stats.ic_versions is None:
            raise ValueError(
                f"{self._owner} needs RolloutStats.ic_versions (stack episode_versions() per "
                "step next to ic_ids); without it replaced ICs would get stale rollout cells"
            )
        if stats.ic_versions.shape != stats.ic_ids.shape:
            raise ValueError(
                f"ic_versions shape {tuple(stats.ic_versions.shape)} must match ic_ids "
                f"{tuple(stats.ic_ids.shape)}"
            )
        ic = stats.ic_ids
        lookup = ic.clamp(0, self.capacity - 1)
        current = (ic >= 0) & (stats.ic_versions == self.slot[lookup])
        # Out-of-range ids pass through unchanged, so the score still rejects them loudly.
        keep = current | (ic >= self.capacity)
        return dataclasses.replace(
            stats, ic_ids=torch.where(keep, ic, torch.full_like(ic, -1))
        )

    def stale_share(self) -> float:
        """Cumulative share of IC-started outcomes dropped as stale (NaN before any)."""
        total = int(self._ic_outcomes)
        return int(self._stale_outcomes) / total if total > 0 else float("nan")


class SlotBuffer(Visited):
    """Visit ring (`Visited`, the candidate pool) plus a stable IC table of `ic_capacity` slots.

    Why two tables: at sweep scale a ring slot lives `capacity * visit_every / num_envs` steps
    (65536 * 8 / 4096 = 128), shorter than many episodes, so ring slots as ICs would lose most
    outcomes to staleness and never reach a minimum count. The IC table changes only at
    promotion, at most once every `promote_every_episodes` episode lengths.

    Contract (Tasks 17-19 rely on it):

    - IC ids are IC-table slots in `[0, ic_capacity)`; task-start rows are `-1`. The score must
      have `capacity == ic_capacity` (checked at construction). `ic_states()` is the table.
    - Until the first promotion fills a slot, every reset goes to the task start.
    - The method drives its score: `reset` records outcomes and `update` calls
      `score.observe_rollout`. train.py must not call either itself.
    - `update(it, stats)` needs `stats.ic_versions` (raises ValueError if None): train.py
      stacks `episode_versions()` once per step next to the ic ids. Cells whose IC was replaced
      after their episode started become `-1` before the score sees them; outcomes get the
      same treatment in `reset`. Then promotion runs if it is due.
    - Interval (spec 5.2): promotion is due once `promote_every_episodes * task.max_steps`
      vector steps (`vector_steps`, read from the step counter) have passed since the last
      promotion that changed the table (a fill or a replacement; a due promotion that finds
      no eligible slot leaves the mark, so the next `update` tries again). The episode count
      is read as the decimal it prints as (`Fraction(str(x))`), then the product is rounded
      up to whole vector steps: 0.1 episodes of a 100-step task is 10 vector steps, where
      the binary float 0.1 (just above 1/10) would give 11. The first fill is not delayed:
      while the table has empty slots, every `update` fills them.
    - Promotion: empty slots are filled first, all at once, from distinct ring states drawn
      uniformly (ours: an empty slot holds nothing to lose). Once full, up to
      `ceil(promote_frac * ic_capacity)` slots are replaced by uniform ring draws, chosen
      among the eligible slots (`_eligible`): a random permutation of them by `ctx.gen`,
      stable-sorted by `_replace_priority` (lowest first) when that is given. Equal
      priorities therefore fall in a random order, never by slot index; with no priority (an
      uninformative score) the choice is uniformly random: exploratory replacement (spec 5.2,
      5.3). PLR replaces `l_min = argmin P_replay(l)` when its level buffer is full
      (papers/text/2010.03934_prioritized-level-replay.txt L1015-1027); here the staleness
      term no longer chooses (spec 5.2), and unlike PLR, which replaces only if the new level
      scores higher, a candidate here has no score yet, so it replaces unconditionally
      (ours). Replaced slots get `score.forget`, a version bump and fresh per-slot state.
    - Validity (spec 5.7): the ring holds states that passed only the cheap check
      (`tasks.base.cheap_valid`). A promotion runs `task.is_valid` on its candidates, one call
      per round on the targets still without a valid one; a rejected target takes the next
      unused ring state of the same seeded permutation, for at most `DRAW_TRIES` rounds (so
      with no rejection the RNG use and the result are those of an unchecked promotion, at
      one `is_valid` call). Only targets that got a valid candidate change: a fill fills that
      many slots, a replacement replaces those targets, and the others keep their IC. They
      are counted in `promote_rejected_total`, at most once per interval of waiting (a fill
      that comes up short, or a replacement with no valid candidate, retries at every
      `update`; `countable_once_per_interval`, as `_population` counts skipped plans). A
      promotion that changed no slot leaves the interval mark.
    - `slot_lifetime_episodes` (diagnostics): mean life of the replaced slots, from fill to
      replacement, in episode lengths (`task.max_steps` vector steps); NaN before any.

    Subclasses implement `_probs(size)`, may override `_eligible` and `_replace_priority`,
    and may hook `_on_write`, `_on_outcomes`, `_on_reset`, `_on_draw`, `_on_promote` and
    `_after_promotion`.
    """

    _lanes: int = 1

    def __init__(
        self,
        ctx: MethodContext,
        *,
        capacity: int = CAPACITY_DEFAULT,
        min_fill: int | None = None,
        ic_capacity: int = IC_CAPACITY_DEFAULT,
        promote_frac: float = PROMOTE_FRAC_DEFAULT,
        promote_every_episodes: float = PROMOTE_EVERY_EPISODES_DEFAULT,
    ) -> None:
        if ctx.score is None:
            raise ValueError(f"{self.name} needs a score; ctx.score is None")
        super().__init__(ctx, capacity=capacity, min_fill=min_fill)
        if not 1 <= ic_capacity <= capacity:
            raise ValueError(
                f"ic_capacity must be in [1, capacity={capacity}], got {ic_capacity}"
            )
        if not 0.0 < promote_frac <= 1.0:
            raise ValueError(f"promote_frac must be in (0, 1], got {promote_frac}")
        if ctx.score.capacity != ic_capacity:
            raise ValueError(
                f"score capacity {ctx.score.capacity} must equal ic_capacity {ic_capacity}"
            )
        self._score: Score = ctx.score
        self._ic_capacity = ic_capacity
        self._replace_max = math.ceil(promote_frac * ic_capacity)
        self._interval_vsteps = interval_vsteps(
            promote_every_episodes, ctx.task.max_steps, name="promote_every_episodes"
        )
        self._last_promotion_vsteps = 0
        self._ic_size = 0  # filled slots are the prefix [0, _ic_size)
        d = ctx.device
        self._ic_qpos = torch.zeros(ic_capacity, self._qpos.shape[1], device=d)
        self._ic_qvel = torch.zeros(ic_capacity, self._qvel.shape[1], device=d)
        self._ic_extra = torch.zeros(ic_capacity, self._extra.shape[1], device=d)
        self._versions = ICVersions(ic_capacity, ctx.num_envs, d, owner=self.name)
        self._filled_at = torch.zeros(ic_capacity, dtype=torch.long, device=d)  # vsteps
        self._lifetime_vsteps_total = 0
        self._replaced_total = 0
        self._promote_rejected_total = 0
        self._last_reject_count_vsteps: int | None = (
            None  # when a rejection last counted
        )

    def offer_visited(
        self,
        env_ids: Tensor,
        qpos: Tensor,
        qvel: Tensor,
        extra: Tensor,
        ep_step: Tensor,
    ) -> None:
        del ep_step
        slot = self._write(qpos, qvel, extra)
        self._on_write(env_ids, slot, qpos, qvel, extra)

    def reset(
        self, env_ids: Tensor, outcomes: Outcomes | None
    ) -> tuple[StartStates, Tensor]:
        if outcomes is not None:
            fresh = self._versions.drop_stale(outcomes)
            self._score.record(fresh)
            self._on_outcomes(fresh)
        if self._ic_size == 0:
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
                self.ctx, env_ids, lambda ids: self._draw_ics(ids.numel())
            )
        self._versions.start(env_ids, ids)
        self._on_reset(env_ids, ids)
        return states, ids

    def update(self, it: int, stats: RolloutStats) -> dict[str, float]:
        del it
        cells = self._versions.current_cells(stats)
        # The table's filled prefix, as of the table train.py read for this rollout.
        filled = torch.arange(self._ic_capacity, device=self.ctx.device) < self._ic_size
        self._score.observe_rollout(dataclasses.replace(cells, start_filled=filled))
        now = vector_steps(self.ctx)
        due = now - self._last_promotion_vsteps >= self._interval_vsteps
        if self._ic_size < self._ic_capacity or due:
            self._promote(now)
        return {}

    def episode_versions(self) -> Tensor:
        """`(num_envs,)` version of each env's current episode-start IC (-1: task start)."""
        return self._versions.episode_versions()

    def ic_versions(self) -> Tensor:
        """`(ic_capacity,)` current version of each IC slot; it bumps on every replacement."""
        return self._versions.slot.clone()

    def ic_states(self) -> StartStates:
        return StartStates(
            self._ic_qpos.clone(), self._ic_qvel.clone(), self._ic_extra.clone()
        )

    def slot_probs(self) -> Tensor:
        """Draw distribution over the filled IC slots `[0, buffer_size)`, before `p_task`."""
        return self._probs(self._ic_size)

    def diagnostics(self) -> dict[str, float]:
        """`buffer_size`: filled IC slots; `ring_size`: visited states in the ring.
        `effective_pool_share` and `max_draw_prob`: `draw_concentration` of the draw over
        the filled ICs (`_draw_probs`, before p_task); `trusted_share`: filled ICs the
        method trusts (`_trusted_slots`) over `buffer_size`; all three NaN before the first
        promotion. `stale_outcome_share`:
        cumulative share of IC-started outcomes dropped because the IC was replaced.
        `slot_lifetime_episodes`: mean fill-to-replacement life of every replaced slot so
        far, in episode lengths (NaN before the first replacement). `promote_rejected_total`:
        promotion targets left unchanged because no candidate passed `task.is_valid`, counted
        at most once per interval of retries. `ring_size` (like the ring's use in subclasses)
        includes ring states the full check would reject: offers run only the cheap check,
        which differs from `is_valid` only on contact tasks (`arm`, `claw`)."""
        size = self._ic_size
        nan = float("nan")
        draw = {"effective_pool_share": nan, "max_draw_prob": nan}
        trusted = nan
        if size > 0:
            draw = draw_concentration(self._draw_probs(size))
            trusted = float(self._trusted_slots(size).float().mean())
        stale = self._versions.stale_share()
        lifetime = float("nan")
        if self._replaced_total > 0:
            per_episode = self._replaced_total * self.ctx.task.max_steps
            lifetime = self._lifetime_vsteps_total / per_episode
        return {
            "buffer_size": float(size),
            "ring_size": float(int(self._size)),
            **draw,
            "trusted_share": trusted,
            "stale_outcome_share": stale,
            "slot_lifetime_episodes": lifetime,
            "promote_rejected_total": float(self._promote_rejected_total),
        }

    def _draw_ics(self, k: int) -> tuple[StartStates, Tensor]:
        """`k` IC slots drawn from `_probs`; consecutive groups of `_lanes` rows share one."""
        groups = -(-k // self._lanes)
        pick = torch.multinomial(
            self._probs(self._ic_size), groups, replacement=True, generator=self.ctx.gen
        )
        idx = pick.repeat_interleave(self._lanes)[:k]
        self._on_draw(idx)
        return self._ic_rows(idx), idx

    def _ic_rows(self, idx: Tensor) -> StartStates:
        return StartStates(self._ic_qpos[idx], self._ic_qvel[idx], self._ic_extra[idx])

    def _promote(self, now: int) -> None:
        """Fill empty slots, or replace eligible ones; `now` is the current vector step."""
        ring = int(self._size)
        if ring < self._min_fill:
            return
        device = self.ctx.device
        filling = self._ic_size < self._ic_capacity
        if filling:
            m = min(self._ic_capacity - self._ic_size, ring)
            targets = torch.arange(self._ic_size, self._ic_size + m, device=device)
        else:
            targets = self._replacement_targets(min(self._replace_max, ring))
            m = targets.numel()
            if m == 0:
                return
        got, candidates = self._valid_candidates(ring, m)
        candidates = candidates[got]
        n = candidates.numel()
        if n < m and countable_once_per_interval(
            self._last_reject_count_vsteps, now, self._interval_vsteps
        ):
            self._promote_rejected_total += m - n
            self._last_reject_count_vsteps = now
        # The interval runs from the last promotion that changed the table: one that found
        # no eligible slot, or no valid candidate, does not push the next back an interval.
        if n == 0:
            return
        if filling:  # filled slots stay the prefix [0, _ic_size)
            targets = targets[:n]
            self._ic_size += n
        else:
            targets = targets[got]
            lives = now - self._filled_at[targets]
            self._lifetime_vsteps_total += int(lives.sum())
            self._replaced_total += n
        self._last_promotion_vsteps = now
        self._filled_at[targets] = now
        self._ic_qpos[targets] = self._qpos[candidates]
        self._ic_qvel[targets] = self._qvel[candidates]
        self._ic_extra[targets] = self._extra[candidates]
        self._versions.bump(targets)
        self._score.forget(targets)
        self._on_promote(targets, candidates)
        self._after_promotion()

    def _valid_candidates(self, ring: int, m: int) -> tuple[Tensor, Tensor]:
        """`(got, candidates)`, both `(m,)`: distinct ring states for `m` targets, from one
        seeded permutation of the ring, checked by `task.is_valid` once per round on the
        targets still rejected; each round gives them the next unused entries, for at most
        `DRAW_TRIES` rounds. `got[i]` is False when target `i` found no valid candidate."""
        perm = torch.randperm(ring, generator=self.ctx.gen, device=self.ctx.device)
        candidates = perm[:m].clone()
        got = torch.zeros(m, dtype=torch.bool, device=self.ctx.device)
        pending = torch.arange(m, device=self.ctx.device)
        used = m
        for attempt in range(DRAW_TRIES):
            if attempt > 0:
                take = min(pending.numel(), ring - used)
                if take == 0:  # the ring is used up
                    break
                pending = pending[:take]
                candidates[pending] = perm[used : used + take]
                used += take
            ok = self.ctx.task.is_valid(self._ring_rows(candidates[pending]))
            got[pending] = ok
            pending = pending[~ok]
            if pending.numel() == 0:
                break
        return got, candidates

    def _replacement_targets(self, quota: int) -> Tensor:
        """Up to `quota` eligible slots of the full table, in replacement order: a random
        permutation (`ctx.gen`), stable-sorted by `_replace_priority` when it is given."""
        size = self._ic_size
        eligible = self._eligible(size).nonzero(as_tuple=True)[0]
        if eligible.numel() == 0:  # a dry spell: no score computation, no spread sync
            return eligible
        perm = torch.randperm(
            eligible.numel(), generator=self.ctx.gen, device=self.ctx.device
        )
        order = eligible[perm]
        priority = self._replace_priority(size)
        if priority is not None:
            order = order[torch.argsort(priority[order], stable=True)]
        return order[:quota]

    def _recorded_slots(self, outcomes: Outcomes) -> Tensor:
        """Each outcome's IC slot, or the spare row `ic_capacity` for rows scores ignore."""
        keep = outcomes.full & (outcomes.ic_ids >= 0)
        return torch.where(
            keep, outcomes.ic_ids, torch.full_like(outcomes.ic_ids, self._ic_capacity)
        )

    def _probs(self, size: int) -> Tensor:
        raise NotImplementedError

    def _draw_probs(self, size: int) -> Tensor:
        """`(size,)` the distribution `reset` draws filled slots from now (diagnostics only).
        Default: `_probs(size)`."""
        return self._probs(size)

    def _trusted_slots(self, size: int) -> Tensor:
        """`(size,)` bool: the filled slots whose score the method trusts (diagnostics only).
        Default: the score's own trust."""
        _, trusted = self._score.values(torch.arange(size, device=self.ctx.device))
        return trusted

    def _eligible(self, size: int) -> Tensor:
        """`(size,)` bool: which filled slots may be replaced now. Default: all."""
        return torch.ones(size, dtype=torch.bool, device=self.ctx.device)

    def _replace_priority(self, size: int) -> Tensor | None:
        """`(size,)` replacement priority, lowest replaced first, or None when the score is
        uninformative: the eligible slots are then replaced in a random order (exploratory
        replacement, spec 5.2-5.3). Default: the draw distribution `_probs(size)`."""
        return self._probs(size)

    def _on_write(
        self, env_ids: Tensor, slot: Tensor, qpos: Tensor, qvel: Tensor, extra: Tensor
    ) -> None:
        del env_ids, slot, qpos, qvel, extra

    def _on_outcomes(self, outcomes: Outcomes) -> None:
        del outcomes

    def _on_reset(self, env_ids: Tensor, ids: Tensor) -> None:
        del env_ids, ids

    def _on_draw(self, idx: Tensor) -> None:
        del idx

    def _on_promote(self, targets: Tensor, candidates: Tensor) -> None:
        """`targets` IC slots now hold the ring states at `candidates`."""
        del targets, candidates

    def _after_promotion(self) -> None:
        pass
