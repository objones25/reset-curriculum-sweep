"""M9 `phased`: the shortlist's section 1 item 5 "suggested build" (ours): restart from
visited states weighted by visit count until the agent has stored enough successes, then
along its own successful trajectories with a success-band score.

Composition, not inheritance: it builds an inner `visited_count` (with its own
`visit_count` score) and an inner `own_success` (with its own `success_band(form="pq")`
score) through `METHODS` and `SCORES`, so the arm's score stays None.

Contract for train.py:

- Until the switch, every call goes to `visited_count`; `own_success` still gets every
  `offer_visited` and is told about every reset (`capture`), so successful trajectories are
  stored even though `visited_count` drew the starts. `own_success` captures on success,
  not on reward (spec 5.4).
- The switch (spec 5.5) happens inside the `reset` call after which `own_success` holds at
  least `min_trajectories` trajectories and at least `min_explore_episodes` episode lengths
  of training have passed (`interval_vsteps`, counted in vector steps from the start of the
  run). It is one-way. That call and all later ones go to `own_success`, which is never
  inert at that point. A reward without success never switches, and with fewer than
  `min_trajectories` successes the method stays in its first phase for good. `phase` (0 or
  1) tells train.py which is active.
- `ic_states()`, `update()` and `score` forward to the active inner method. After a
  switch, `ic_states()` returns a different table (`visited_count`'s `IC_CAPACITY_DEFAULT`
  rows before, `own_success.table_capacity(task)` rows after) and `score` a different
  object, so train.py reads both once per update, after the rollout, as for any IC method.
- Phase epoch: `episode_versions()` returns the active inner version `v` tagged with the
  phase, `2 * v + phase` (task starts stay -1). `update` decodes the tags and turns every
  rollout cell recorded under the other phase, or with a negative tag, into ic id -1
  before forwarding,
  so no cell from before the switch reaches `own_success`, whatever the inner versions are.
  train.py stacks `episode_versions()` per step as for any IC method and never decodes it.
- Outcomes: phased remembers the phase each env's episode started in and sets ic id -1 on
  outcomes of episodes from the other phase before forwarding, so a `visited_count` slot
  id (up to 1023) never indexes `own_success`'s smaller table. The rewarded outcome that
  triggers the switch is one of these; if it succeeded, `own_success` still captures its
  trajectory, since capture keys on the env (stamped -1 by `capture`), not on the ic id.
- As with every IC method, the method drives the active score (`record`,
  `observe_rollout`); train.py must not call those itself.
"""

import dataclasses

import torch
from torch import Tensor

from resetsweep.methods._slots import IC_CAPACITY_DEFAULT, interval_vsteps, vector_steps
from resetsweep.methods.base import METHODS, MethodBase, MethodContext
from resetsweep.methods.own_success import (
    MAX_TRAJECTORIES_DEFAULT,
    Order,
    OwnSuccess,
    table_capacity,
)
from resetsweep.methods.visited_count import CountRule, VisitedCount
from resetsweep.scores.base import SCORES, Score
from resetsweep.scores.success_band import SuccessBand
from resetsweep.scores.visit_count import VisitCount
from resetsweep.types import Outcomes, RolloutStats, StartStates

_PHASES = 2  # the phase epoch is packed into episode versions as 2 * v + phase


@METHODS.register("phased")
class Phased(MethodBase):
    """`visited_count` until `min_trajectories` successes are stored and `min_explore_episodes`
    episode lengths have passed, then `own_success`; see the module docstring.

    Diagnostics are the active inner method's, plus `phase` (0.0 or 1.0), `switch_step`
    (the total step count at the switch; NaN before) and `trajectories_stored`.
    """

    name = "phased"
    accepts_scores = frozenset({"none"})

    def __init__(
        self,
        ctx: MethodContext,
        *,
        count: CountRule = "neighbour",
        radius: float = 0.5,
        order: Order = "frontier",
        min_trajectories: int = 4,
        min_explore_episodes: float = 2.0,
    ) -> None:
        if not 1 <= min_trajectories <= MAX_TRAJECTORIES_DEFAULT:
            raise ValueError(
                f"min_trajectories must be in [1, {MAX_TRAJECTORIES_DEFAULT}] (the table "
                f"holds that many), got {min_trajectories}"
            )
        min_explore_vsteps = interval_vsteps(
            min_explore_episodes, ctx.task.max_steps, name="min_explore_episodes"
        )
        if ctx.score is not None:
            raise ValueError(
                "phased builds its own scores (visit_count, then success_band pq); "
                f"ctx.score must be None, got {type(ctx.score).__name__}"
            )
        super().__init__(ctx)
        self._min_trajectories = min_trajectories
        self._min_explore_vsteps = min_explore_vsteps
        explore_score = SCORES.construct(
            "visit_count", capacity=IC_CAPACITY_DEFAULT, device=ctx.device
        )
        exploit_score = SCORES.construct(
            "success_band",
            capacity=table_capacity(ctx.task),
            device=ctx.device,
            form="pq",
        )
        if not isinstance(explore_score, VisitCount) or not isinstance(
            exploit_score, SuccessBand
        ):
            raise TypeError(
                f"registry built {type(explore_score).__name__} and "
                f"{type(exploit_score).__name__}"
            )
        explore = METHODS.construct(
            "visited_count",
            dataclasses.replace(ctx, score=explore_score),
            count=count,
            radius=radius,
        )
        exploit = METHODS.construct(
            "own_success",
            dataclasses.replace(ctx, score=exploit_score),
            order=order,
        )
        if not isinstance(explore, VisitedCount) or not isinstance(exploit, OwnSuccess):
            raise TypeError(
                f"registry built {type(explore).__name__} and {type(exploit).__name__}"
            )
        self._explore = explore
        self._exploit = exploit
        self._scores: tuple[Score, Score] = (explore_score, exploit_score)
        self._phase = 0
        self._switch_step = float("nan")
        # Phase each env's current episode started in; its ic id names that phase's table.
        self._env_phase = torch.zeros(ctx.num_envs, dtype=torch.long, device=ctx.device)

    @property
    def phase(self) -> int:
        return self._phase

    @property
    def score(self) -> Score:
        """The active inner method's score."""
        return self._scores[self._phase]

    def offer_visited(
        self,
        env_ids: Tensor,
        qpos: Tensor,
        qvel: Tensor,
        extra: Tensor,
        ep_step: Tensor,
    ) -> None:
        if self._phase == 0:
            self._explore.offer_visited(env_ids, qpos, qvel, extra, ep_step)
        self._exploit.offer_visited(env_ids, qpos, qvel, extra, ep_step)

    def reset(
        self, env_ids: Tensor, outcomes: Outcomes | None
    ) -> tuple[StartStates, Tensor]:
        if self._phase == 0:
            self._exploit.capture(env_ids, outcomes)
            if self._ready_to_switch():
                self._phase = 1
                self._switch_step = float(self.ctx.counter.total)
        if outcomes is not None:
            outcomes = self._same_phase(outcomes)
        self._env_phase[env_ids] = self._phase
        if self._phase == 1:
            return self._exploit.reset(env_ids, outcomes)
        return self._explore.reset(env_ids, outcomes)

    def _ready_to_switch(self) -> bool:
        return (
            self._exploit.n_trajectories >= self._min_trajectories
            and vector_steps(self.ctx) >= self._min_explore_vsteps
        )

    def _same_phase(self, outcomes: Outcomes) -> Outcomes:
        """`outcomes` with ic id -1 for episodes that started in the other phase: their ic
        ids name the other inner method's table, which may be larger than the active one."""
        other = self._env_phase[outcomes.env_ids] != self._phase
        ic = outcomes.ic_ids
        return dataclasses.replace(
            outcomes, ic_ids=torch.where(other, torch.full_like(ic, -1), ic)
        )

    def update(self, it: int, stats: RolloutStats) -> dict[str, float]:
        tags = stats.ic_versions
        if tags is None or tags.shape != stats.ic_ids.shape:
            return self._active().update(it, stats)  # the inner method raises on these
        # Keep only cells of IC-started episodes recorded in the active phase. A negative tag
        # is a task start or an episode the active method did not start (own_success stamps
        # -1 on episodes visited_count began), whose ic id may be out of its range.
        keep = (tags >= 0) & (tags % _PHASES == self._phase)
        versions = torch.where(tags >= 0, tags // _PHASES, tags)
        # The decoded inner versions are kept: an ic id of -1 alone makes scores skip a cell.
        current = dataclasses.replace(
            stats,
            ic_ids=torch.where(keep, stats.ic_ids, torch.full_like(tags, -1)),
            ic_versions=versions,
        )
        return self._active().update(it, current)

    def episode_versions(self) -> Tensor:
        """`(num_envs,)` active inner version `v` tagged as `2 * v + phase`; -1 stays -1."""
        v = self._active().episode_versions()
        return torch.where(v >= 0, v * _PHASES + self._phase, v)

    def ic_states(self) -> StartStates:
        return self._active().ic_states()

    def diagnostics(self) -> dict[str, float]:
        diag = self._active().diagnostics()
        diag["phase"] = float(self._phase)
        diag["switch_step"] = self._switch_step
        diag["trajectories_stored"] = float(self._exploit.n_trajectories)
        diag.pop(
            "first_reward_step", None
        )  # visited_count's; the switch is not a reward
        return diag

    def _active(self) -> VisitedCount | OwnSuccess:
        return self._exploit if self._phase == 1 else self._explore
