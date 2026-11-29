"""M8 `visited`: restart from states the training envs themselves passed through.

Every `visit_every` env steps `VecEnv` offers all envs' current states; the valid ones go
into a fixed-capacity ring buffer (all time offsets, so no bias towards episode starts), and
resets draw uniformly from it. Offers run only the cheap check (`tasks.base.cheap_valid`);
the full `task.is_valid` runs on the drawn rows (spec 5.7). Until the buffer holds `min_fill` states, resets use the task start
(noted as `FALLBACK` on the reset ledger, not as a `p_task` draw).
"""

import math
from typing import Final

import torch
from torch import Tensor

from resetsweep.methods.base import (
    METHODS,
    TASK_START_IC_ID,
    MethodBase,
    MethodContext,
    mix_task_start,
    to_device,
)
from resetsweep.tasks.base import prepare_candidates
from resetsweep.types import Outcomes, ResetLedger, StartStates

CAPACITY_DEFAULT = 65536
DRAW_TRIES: Final = 8
"""Rounds of `task.is_valid` a draw runs (the first draw plus 7 redraws of the rejected rows)
before the rows still rejected go to the task start."""


@METHODS.register("visited")
class Visited(MethodBase):
    """Ring buffer of visited states, all on device.

    `offer_visited` adds no host syncs and runs no simulator: it keeps the rows that pass
    `cheap_valid` (finite and inside `start_box`, or the task's own `CheckedCheaply` hook).
    Rejected rows are routed to a spare slot at index `capacity` instead of being filtered,
    and the write pointer advances by the device-side count of valid rows. High-velocity
    visited states are excluded on purpose: `VecEnv` would reject them as starts.
    The full `task.is_valid` (for `arm` and `claw` a CPU contact pass) runs where a state
    becomes a start: `reset` checks the drawn rows, redraws the rejected ones, at most
    `DRAW_TRIES` rounds in all, one `is_valid` call per round on the rows still rejected, and
    serves the rows still rejected from the task start, moved to `FALLBACK` on the ledger
    (`ResetLedger.fell_back`) and counted in `draw_fallback_total`. With no rejection a draw
    runs `is_valid` once.
    `reset` syncs once to read the fill level, and once per draw round. Buffer rows hold `qpos`, `qvel` and `extra`
    (so a restored state carries e.g. the trap), copied at offer time. Rows drawn from the
    buffer get `ic_id = -1`: they are not stable ICs (slots get overwritten), so scores ignore them.
    """

    name = "visited"

    def __init__(
        self,
        ctx: MethodContext,
        *,
        capacity: int = CAPACITY_DEFAULT,
        min_fill: int | None = None,
    ) -> None:
        super().__init__(ctx)
        min_fill = ctx.num_envs if min_fill is None else min_fill
        if capacity < ctx.num_envs:
            raise ValueError(
                f"capacity ({capacity}) must be at least num_envs ({ctx.num_envs}): one offer writes num_envs rows"
            )
        if not 1 <= min_fill <= capacity:
            raise ValueError(
                f"min_fill must be in [1, capacity={capacity}], got {min_fill}"
            )
        shape = ctx.task.canonical_start()
        self._capacity = capacity
        self._min_fill = min_fill
        d = ctx.device
        rows = capacity + 1  # last row absorbs rejected offers
        self._qpos = torch.zeros(rows, shape.qpos.shape[1], device=d)
        self._qvel = torch.zeros(rows, shape.qvel.shape[1], device=d)
        self._extra = torch.zeros(rows, ctx.task.extra_dim, device=d)
        self._ptr = torch.zeros((), dtype=torch.long, device=d)
        self._size = torch.zeros((), dtype=torch.long, device=d)
        self._draw_fallback_total = 0

    def offer_visited(
        self,
        env_ids: Tensor,
        qpos: Tensor,
        qvel: Tensor,
        extra: Tensor,
        ep_step: Tensor,
    ) -> None:
        del env_ids, ep_step
        self._write(qpos, qvel, extra)

    def _write(self, qpos: Tensor, qvel: Tensor, extra: Tensor) -> Tensor:
        """Store the rows that pass the cheap check, canonicalized (`prepare_candidates`
        with `full=False`); return each row's slot (`capacity` = rejected, the spare row)."""
        states, valid = prepare_candidates(
            self.ctx.task, StartStates(qpos, qvel, extra), full=False
        )
        rank = valid.long().cumsum(0) - 1
        slot = torch.where(
            valid,
            (self._ptr + rank) % self._capacity,
            torch.full_like(rank, self._capacity),
        )
        self._qpos[slot] = states.qpos
        self._qvel[slot] = states.qvel
        self._extra[slot] = states.extra
        added = valid.sum()
        self._ptr = (self._ptr + added) % self._capacity
        self._size = (self._size + added).clamp(max=self._capacity)
        return slot

    def reset(
        self, env_ids: Tensor, outcomes: Outcomes | None
    ) -> tuple[StartStates, Tensor]:
        del outcomes
        size = int(self._size)
        if size < self._min_fill:
            n = env_ids.numel()
            self.ctx.resets.note(env_ids, ResetLedger.FALLBACK)
            states = to_device(
                self.ctx.task.sample_start(n, self.ctx.gen), self.ctx.device
            )
            ids = torch.full(
                (n,), TASK_START_IC_ID, dtype=torch.long, device=self.ctx.device
            )
            return states, ids
        return mix_task_start(self.ctx, env_ids, lambda ids: self._draw(ids, size))

    def _draw(self, env_ids: Tensor, size: int) -> tuple[StartStates, Tensor]:
        """Uniform buffer rows for `env_ids` that pass `task.is_valid`, redrawn for at most
        `DRAW_TRIES` rounds; rows still rejected come from the task start (`fell_back`)."""
        gen, d = self.ctx.gen, self.ctx.device
        k = env_ids.numel()
        idx = torch.randint(0, size, (k,), generator=gen, device=d)
        pending = torch.arange(k, device=d)
        for attempt in range(DRAW_TRIES):
            if attempt > 0:
                idx[pending] = torch.randint(
                    0, size, (pending.numel(),), generator=gen, device=d
                )
            ok = self.ctx.task.is_valid(self._ring_rows(idx[pending]))
            pending = pending[~ok]
            if pending.numel() == 0:
                break
        states = self._ring_rows(idx)
        n = pending.numel()
        if n > 0:
            start = to_device(self.ctx.task.sample_start(n, gen), d)
            states.qpos[pending] = start.qpos
            states.qvel[pending] = start.qvel
            states.extra[pending] = start.extra
            self.ctx.resets.fell_back(env_ids[pending])
            self._draw_fallback_total += n
        return states, torch.full((k,), TASK_START_IC_ID, dtype=torch.long, device=d)

    def _ring_rows(self, idx: Tensor) -> StartStates:
        """Copies of the ring rows `idx`."""
        return StartStates(self._qpos[idx], self._qvel[idx], self._extra[idx])

    def buffer(self) -> StartStates:
        """Copy of the states currently stored, in slot order."""
        size = int(self._size)
        return StartStates(
            self._qpos[:size].clone(),
            self._qvel[:size].clone(),
            self._extra[:size].clone(),
        )

    def diagnostics(self) -> dict[str, float]:
        """`buffer_size`: stored states. `sampling_entropy`: entropy in nats over one atom
        (the task start, probability p_task) plus `buffer_size` equally likely states (each
        (1 - p_task) / buffer_size); 0.0 while below `min_fill`. `never_succeeded_share` is NaN:
        buffer slots are not tracked ICs. Entropy and size cover every stored state, including
        ones the full check would reject at the draw (offers run only the cheap check, which
        differs from `is_valid` only on contact tasks: `arm`, `claw`). `draw_fallback_total`: drawn rows served from the
        task start because `task.is_valid` rejected all `DRAW_TRIES` of their draws."""
        size = int(self._size)
        if size < self._min_fill:
            entropy = 0.0
        else:
            p = self.ctx.p_task
            entropy = (1 - p) * math.log(size / (1 - p)) if p < 1 else 0.0
            entropy -= p * math.log(p) if p > 0 else 0.0
        return {
            "sampling_entropy": entropy,
            "buffer_size": float(size),
            "never_succeeded_share": float("nan"),
            "draw_fallback_total": float(self._draw_fallback_total),
        }
