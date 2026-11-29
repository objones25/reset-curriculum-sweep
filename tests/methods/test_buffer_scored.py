import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import pytest
import torch
from counting_task import (
    CountingTask,
    first_half_of_the_ring,
    reject_all,
    reject_none,
    ring_states,
)
from torch import Tensor

from resetsweep.methods.base import MethodContext
from resetsweep.methods.buffer_scored import BufferScored
from resetsweep.methods.visited import DRAW_TRIES
from resetsweep.scores.base import Score
from resetsweep.scores.critic import CriticLoss
from resetsweep.scores.success_band import SuccessBand
from resetsweep.types import Outcomes, RolloutStats, StartStates

MakeCtx = Callable[..., MethodContext]
MakeScore = Callable[[int], Any]  # conftest.FixedScore


def _offer(method: BufferScored, qpos_values: Sequence[float]) -> None:
    n = len(qpos_values)
    method.offer_visited(
        torch.arange(n),
        torch.tensor(qpos_values).unsqueeze(1),
        torch.zeros(n, 1),
        torch.zeros(n, 0),
        torch.ones(n, dtype=torch.long),
    )


def _outcomes(
    env_ids: Sequence[int], ic_ids: Tensor, success: Sequence[bool]
) -> Outcomes:
    n = len(env_ids)
    return Outcomes(
        env_ids=torch.tensor(env_ids),
        ic_ids=ic_ids,
        ret=torch.tensor(success, dtype=torch.float32),
        success=torch.tensor(success, dtype=torch.bool),
        ep_len=torch.full((n,), 10),
        reached_reward=torch.tensor(success, dtype=torch.bool),
        first_reward_step=torch.where(torch.tensor(success), 5, -1),
        first_success_step=torch.where(torch.tensor(success), 5, -1),
        full=torch.ones(n, dtype=torch.bool),
        start_step=torch.zeros(n, dtype=torch.long),
    )


def _stats(
    ic_capacity: int,
    *,
    ic_ids: Tensor | None = None,
    ic_versions: Tensor | None = None,
    adv: Tensor | None = None,
) -> RolloutStats:
    """Rollout data; by default one task-start cell, which no score reads."""
    ids = torch.full((1, 1), -1) if ic_ids is None else ic_ids
    return RolloutStats(
        ic_ids=ids,
        adv=torch.zeros(ids.shape) if adv is None else adv,
        returns=torch.zeros(ids.shape),
        values=torch.zeros(ids.shape),
        start_obs=torch.zeros(ic_capacity, 1),
        critic=lambda obs: obs[:, 0],
        start_features=torch.zeros(ic_capacity, 1),
        ic_versions=torch.zeros(ids.shape, dtype=torch.long)
        if ic_versions is None
        else ic_versions,
    )


def _build(
    make_ctx: MakeCtx,
    *,
    capacity: int = 8,
    num_envs: int = 8,
    ic_capacity: int = 8,
    score: Score | None = None,
    **settings: object,
) -> tuple[BufferScored, Score]:
    score = score or SuccessBand(capacity=ic_capacity, device="cpu", form="pq")
    ctx = make_ctx(num_envs=num_envs, p_task=0.0, score=score)
    method = BufferScored(ctx, capacity=capacity, ic_capacity=ic_capacity, **settings)  # pyright: ignore[reportArgumentType] # typed settings passed through
    return method, score


def _filled_small(make_ctx: MakeCtx, **settings: object) -> tuple[BufferScored, Score]:
    """A method whose 8-slot IC table was filled from an 8-state ring at update 0."""
    method, score = _build(make_ctx, **settings)  # pyright: ignore[reportArgumentType] # typed settings passed through
    _offer(method, [0.1 * i for i in range(1, 9)])
    method.update(0, _stats(8))
    return method, score


def _report(
    method: BufferScored,
    env_ids: Sequence[int],
    ic_ids: Tensor,
    success: Sequence[bool],
) -> Tensor:
    """Finish the episodes of `env_ids` (started on `ic_ids`) and return their new ic ids."""
    _, new_ids = method.reset(
        torch.tensor(env_ids), _outcomes(env_ids, ic_ids, success)
    )
    return new_ids


def _count(score: Score, slot: int) -> int:
    assert isinstance(score, SuccessBand)
    return int(score.table.count(torch.tensor([slot]))[0])


def _advance(ctx: MethodContext, episodes: float) -> None:
    """Count `episodes` episode lengths of vector steps as training steps."""
    ctx.counter.add_train(int(episodes * ctx.task.max_steps) * ctx.num_envs)


def _advance_vsteps(ctx: MethodContext, vsteps: int) -> None:
    ctx.counter.add_train(vsteps * ctx.num_envs)


def _measure(
    method: BufferScored,
    slots: Iterable[int],
    n: int,
    *,
    env_ids: Iterable[int] | None = None,
) -> None:
    """Give each of `slots` `n` fresh full outcomes through `reset`: before each round, the
    env reporting for a slot is marked as having started its episode on that slot's current
    version (what a reset onto the slot would have recorded)."""
    ids = torch.tensor(list(slots), dtype=torch.long)
    envs = torch.arange(ids.numel()) if env_ids is None else torch.tensor(list(env_ids))
    assert envs.numel() == ids.numel()
    for _ in range(n):
        method._versions.start(envs, ids)  # pyright: ignore[reportPrivateUsage] # episodes started on `slots`
        method.reset(envs, _outcomes(envs.tolist(), ids, [False] * ids.numel()))


def test_resets_use_task_start_until_first_promotion(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    method, _ = _build(make_ctx)
    _offer(method, [0.1 * i for i in range(1, 9)])

    _, before = method.reset(torch.arange(8), None)
    method.update(0, _stats(8))
    _, after = method.reset(torch.arange(8), None)

    assert before.tolist() == [-1] * 8
    assert bool(((after >= 0) & (after < 8)).all())


def test_ic_ids_are_table_slots_and_ic_states_is_the_table(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    method, _ = _filled_small(make_ctx, capacity=16, ic_capacity=4)

    states, ids = method.reset(torch.arange(8), None)
    table = method.ic_states()

    assert table.n == 4
    assert bool(((ids >= 0) & (ids < 4)).all())
    assert torch.equal(table.qpos[ids], states.qpos)


def test_staleness_raises_probability_of_unvisited_ic(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    method, _ = _filled_small(make_ctx, ic_capacity=4, staleness_coef=0.3)

    _, drawn = method.reset(torch.tensor([0, 1]), None)

    probs = method.slot_probs()
    visited = torch.zeros(4, dtype=torch.bool)
    visited[drawn] = True
    # No slot has min_count outcomes, so the score part is uniform (0.25 each); a slot drawn
    # at the latest episode count has staleness 0 and keeps only (1 - rho) * 0.25.
    assert probs[visited].tolist() == pytest.approx([0.7 * 0.25] * int(visited.sum()))
    assert bool((probs[~visited].min() > probs[visited].max()).item())
    assert probs.sum().item() == pytest.approx(1.0)


def test_staleness_coef_zero_ignores_staleness(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    method, _ = _filled_small(make_ctx, ic_capacity=4, staleness_coef=0.0)

    method.reset(torch.tensor([0, 1]), None)

    assert method.slot_probs().tolist() == pytest.approx([0.25] * 4)


def _two_slots_with_outcomes(make_ctx: MakeCtx) -> tuple[BufferScored, int, int]:
    """slot_a gets 2 outcomes (1 success), slot_b 3 (1 success); min_count is 3."""
    method, _ = _filled_small(
        make_ctx, min_count=3, lanes=4, staleness_coef=0.0, rehearsal=0.0
    )
    _, ids = method.reset(torch.arange(8), None)
    _report(method, [0, 1], ids[[0, 1]], [True, False])
    _report(method, [4, 5, 6], ids[[4, 5, 6]], [True, False, False])
    return method, int(ids[0]), int(ids[4])


def test_min_count_marks_untrusted(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)

    method, slot_a, slot_b = _two_slots_with_outcomes(make_ctx)

    trusted = method.trusted()
    assert slot_a != slot_b
    assert not bool(trusted[slot_a])
    assert bool(trusted[slot_b])
    assert int(trusted.sum()) == 1


def test_untrusted_slots_get_the_median_trusted_probability(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)

    method, slot_a, slot_b = _two_slots_with_outcomes(make_ctx)

    # Only slot_b is trusted, so every slot carries its probability: uniform 1/8.
    assert slot_a != slot_b
    assert method.slot_probs().tolist() == pytest.approx([1 / 8] * 8)


def test_score_part_ranks_only_trusted_slots(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    method, _ = _filled_small(
        make_ctx, min_count=3, lanes=4, staleness_coef=0.0, rehearsal=0.0
    )
    _, ids = method.reset(torch.arange(8), None)
    slot_a, slot_b = int(ids[0]), int(ids[4])
    # slot_a: success 1/3, pq = 2/9; slot_b: success 0/3, pq = 0. Both trusted.
    _report(method, [0, 1, 2], ids[:3], [True, False, False])
    _report(method, [4, 5, 6], ids[4:7], [False, False, False])

    probs = method.slot_probs()

    # Rank weights over the 2 trusted slots only, beta = 1: 1 and 2^-1. The 6 untrusted
    # slots take the lower median of the two, 2^-1. Normalised over 8 slots.
    total = 1.0 + 7 * 2.0**-1
    assert slot_a != slot_b
    assert probs[slot_a].item() == pytest.approx(1.0 / total)
    assert probs[slot_b].item() == pytest.approx(2.0**-1 / total)


def _forgotten_probs(make_ctx: MakeCtx, *, rehearsal: float) -> tuple[Tensor, int]:
    """Slot probabilities after one slot succeeded once and then failed five times."""
    torch.manual_seed(0)
    method, _ = _filled_small(
        make_ctx, lanes=8, staleness_coef=0.0, rehearsal=rehearsal
    )
    _, ids = method.reset(torch.arange(8), None)
    _report(method, [0, 1, 2, 3, 4, 5], ids[:6], [True] + [False] * 5)
    return method.slot_probs(), int(ids[0])


def test_rehearsal_share_goes_to_forgotten_ics(make_ctx: MakeCtx) -> None:
    base, slot = _forgotten_probs(make_ctx, rehearsal=0.0)

    mixed, mixed_slot = _forgotten_probs(make_ctx, rehearsal=0.3)

    # Recent success 1/6 < 0.5 after a success: the slot is the only rehearsal candidate.
    others = torch.arange(8) != slot
    assert mixed_slot == slot
    assert mixed[slot].item() == pytest.approx(0.3 + 0.7 * base[slot].item())
    assert mixed[others].tolist() == pytest.approx((0.7 * base[others]).tolist())


def test_rehearsal_ignores_slots_still_succeeding(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    method, _ = _filled_small(make_ctx, lanes=8, staleness_coef=0.0, rehearsal=0.3)
    _, ids = method.reset(torch.arange(8), None)

    _report(method, [0, 1, 2], ids[:3], [True, True, False])  # recent success 2/3

    assert method.diagnostics()["rehearsal_candidates"] == 0.0


def test_lanes_assigns_same_ic_to_lane_group(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    method, _ = _build(make_ctx, capacity=16, num_envs=16, lanes=4)
    _offer(method, [0.05 * i for i in range(1, 17)])
    method.update(0, _stats(8))

    states, ids = method.reset(torch.arange(16), None)

    groups = ids.view(4, 4)
    assert bool((groups == groups[:, :1]).all())
    assert torch.equal(states.qpos[:, 0], method.ic_states().qpos[ids, 0])


def test_replaced_slot_is_forgotten_in_score(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    # min_count 2: the 2 outcomes make the slot eligible, and it alone (spec 5.2).
    method, score = _filled_small(
        make_ctx, ic_capacity=4, lanes=4, promote_frac=1.0, min_count=2
    )
    _, ids = method.reset(torch.arange(4), None)
    slot = int(ids[0])
    _report(method, [0, 1], ids[:2], [True, False])
    recorded = _count(score, slot)
    _advance(method.ctx, 2.0)

    method.update(1, _stats(4))  # promote_frac 1.0 replaces every eligible slot

    assert recorded == 2
    assert _count(score, slot) == 0


def test_outcome_from_replaced_slot_is_dropped(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    method, score = _filled_small(make_ctx, ic_capacity=4, lanes=4, promote_frac=1.0)
    _measure(method, slots=range(4), n=3, env_ids=range(4, 8))  # 12 fresh outcomes
    _, ids = method.reset(torch.arange(4), None)
    slot = int(ids[0])
    _advance(method.ctx, 2.0)

    method.update(1, _stats(4))  # the state envs 0-3 started from is replaced
    _report(method, [0, 1, 2], ids[:3], [True, False, True])

    assert _count(score, slot) == 0
    # Its 3 outcomes are the only stale ones, next to the 12 fresh ones measured first.
    assert method.diagnostics()["stale_outcome_share"] == pytest.approx(3 / 15)


def test_outcome_from_kept_slot_is_recorded(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    method, score = _filled_small(make_ctx, ic_capacity=4, lanes=4)
    _, ids = method.reset(torch.arange(4), None)

    _report(method, [0, 1, 2], ids[:3], [True, False, True])

    assert _count(score, int(ids[0])) == 3
    assert method.diagnostics()["stale_outcome_share"] == 0.0


def test_rollout_cells_from_replaced_slot_are_dropped(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    score = CriticLoss(capacity=1, device="cpu", form="abs_gae")
    method, _ = _build(
        make_ctx,
        num_envs=2,
        ic_capacity=1,
        score=score,
        promote_frac=1.0,
    )
    _offer(method, [0.1, 0.2])
    method.update(0, _stats(1))  # fills the single IC slot
    _measure(method, slots=[0], n=3, env_ids=[1])  # slot 0 becomes eligible
    method.reset(torch.tensor([0]), None)  # env 0 starts on slot 0
    _advance(method.ctx, 2.0)
    method.update(2, _stats(1))  # slot 0 replaced while env 0's episode runs on
    method.reset(torch.tensor([1]), None)  # env 1 starts on the new occupant
    versions = method.episode_versions()  # [old, new]
    stats = _stats(
        1,
        ic_ids=torch.zeros(2, 2, dtype=torch.long),
        ic_versions=versions.expand(2, 2).clone(),
        adv=torch.tensor([[5.0, 1.0], [5.0, 1.0]]),  # env 0 (old occupant) adv 5
    )

    method.update(3, stats)  # within the interval: observe only, no promotion

    lp, trusted = score.values(torch.tensor([0]))
    assert int(versions[0]) != int(versions[1])
    assert bool(trusted[0])
    assert lp.item() == pytest.approx(1.0)  # only env 1's cells; 3.0 if env 0 leaked


def test_update_requires_ic_versions(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    method, _ = _build(make_ctx)
    stats = RolloutStats(
        ic_ids=torch.zeros(1, 1, dtype=torch.long),
        adv=torch.zeros(1, 1),
        returns=torch.zeros(1, 1),
        values=torch.zeros(1, 1),
        start_obs=torch.zeros(8, 1),
        critic=lambda obs: obs[:, 0],
        start_features=torch.zeros(8, 1),
    )

    with pytest.raises(ValueError, match="ic_versions"):
        method.update(0, stats)


def _simulate_turnover(method: BufferScored, *, num_envs: int, updates: int) -> None:
    """Pendulum-like run: every tick (8 vector steps, counted) all envs offer a state;
    episodes last 13 ticks (104 steps), staggered; an update every 16 ticks. Successes are
    coin flips."""
    gen = torch.Generator().manual_seed(1)
    left = torch.randint(1, 14, (num_envs,), generator=gen)
    ids = torch.full((num_envs,), -1)
    for tick in range(16 * updates):
        qpos = (torch.rand(num_envs, 1, generator=gen) * 2 - 1) * 3.0
        method.offer_visited(
            torch.arange(num_envs),
            qpos,
            torch.zeros(num_envs, 1),
            torch.zeros(num_envs, 0),
            torch.full((num_envs,), 13) - left,
        )
        method.ctx.counter.add_train(8 * num_envs)
        left -= 1
        done = (left == 0).nonzero()[:, 0]
        success = torch.rand(done.numel(), generator=gen) < 0.5
        outcomes = _outcomes(done.tolist(), ids[done], success.tolist())
        _, ids[done] = method.reset(done, outcomes)
        left[done] = 13
        if (tick + 1) % 16 == 0:
            method.update(tick // 16, _stats(method.ic_states().n))


def test_ic_slots_become_trusted_under_realistic_turnover(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    num_envs = 512
    # Ring lifetime: 2048 slots / 512 offers per tick = 4 ticks = 32 steps, well under the
    # 104-step episodes, so ring slots never live long enough to collect an outcome.
    method, _ = _build(
        make_ctx, capacity=2048, num_envs=num_envs, ic_capacity=64, min_count=3
    )

    _simulate_turnover(method, num_envs=num_envs, updates=8)

    diag = method.diagnostics()
    assert int(method.trusted().sum()) >= 32
    assert diag["stale_outcome_share"] < 0.2


def test_rejects_score_capacity_other_than_ic_capacity(make_ctx: MakeCtx) -> None:
    score = SuccessBand(capacity=16, device="cpu", form="pq")

    with pytest.raises(ValueError, match="ic_capacity"):
        _build(make_ctx, ic_capacity=8, score=score)


def test_requires_a_score(make_ctx: MakeCtx) -> None:
    with pytest.raises(ValueError, match="needs a score"):
        BufferScored(make_ctx(num_envs=4), capacity=8)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("staleness_coef", 1.5),
        ("discount", 0.0),
        ("min_count", 0),
        ("rehearsal", -0.1),
        ("lanes", 0),
        ("promote_frac", 0.0),
        ("promote_every_episodes", 0.0),
    ],
)
def test_rejects_out_of_range_settings(
    make_ctx: MakeCtx, setting: str, value: float
) -> None:
    with pytest.raises(ValueError, match=setting):
        _build(make_ctx, **{setting: value})  # pyright: ignore[reportArgumentType] # one setting per case


def test_rejects_ic_capacity_above_ring_capacity(make_ctx: MakeCtx) -> None:
    with pytest.raises(ValueError, match="ic_capacity"):
        _build(make_ctx, capacity=8, ic_capacity=16)


# Replacement (spec 5.2): a 16-slot table, 4 slots per promotion, a FixedScore. --------------

_K = 16


def _filled(
    make_ctx: MakeCtx,
    fixed_score: MakeScore,
    seed: int = 0,
    *,
    fill_vsteps: int = 0,
    promote_every_episodes: float = 2.0,
) -> BufferScored:
    """A method whose 16-slot table was filled at update 0, at vector step `fill_vsteps`,
    from a 32-state ring, on a `FixedScore` that trusts every slot (lp 0) until a test
    sets it."""
    ctx = make_ctx(num_envs=_K, p_task=0.0, score=fixed_score(_K), seed=seed)
    method = BufferScored(
        ctx,
        capacity=32,
        ic_capacity=_K,
        promote_frac=0.25,
        promote_every_episodes=promote_every_episodes,
    )
    _advance_vsteps(ctx, fill_vsteps)
    _offer(method, [0.01 * i for i in range(1, 33)])
    method.update(0, _stats(_K))
    assert method.diagnostics()["buffer_size"] == _K
    return method


def _fixed(method: BufferScored) -> Any:
    """The method's `conftest.FixedScore`, whose `lp` and `trusted` the tests set."""
    score = method.ctx.score
    assert score is not None and hasattr(score, "trusted")
    return score


def _trust(method: BufferScored, slots: Sequence[int], lp: Sequence[float]) -> None:
    score = _fixed(method)
    score.trusted[list(slots)] = True
    score.lp[list(slots)] = torch.tensor(lp)


def _trust_all(method: BufferScored, lp: Tensor | None = None) -> None:
    score = _fixed(method)
    score.trusted[:] = True
    if lp is not None:
        score.lp = lp.clone().float()


def _untrust_all(method: BufferScored) -> None:
    _fixed(method).trusted[:] = False


def _draw_once(method: BufferScored) -> Tensor:
    """One reset of 8 envs from the table: the drawn slots get the latest staleness stamp."""
    _, ids = method.reset(torch.arange(8), None)
    return ids


def _changed(method: BufferScored, before: Tensor) -> list[int]:
    return (method.ic_versions() != before).nonzero().flatten().tolist()


def _promote_after(method: BufferScored, episodes: float, it: int = 1) -> list[int]:
    v = method.ic_versions().clone()
    _advance(method.ctx, episodes)
    method.update(it, _stats(_K))
    return _changed(method, v)


def test_no_promotion_before_two_episode_lengths(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    m = _filled(make_ctx, fixed_score)
    _trust_all(m)
    _measure(m, slots=range(16), n=3)  # F16: every slot eligible first
    v = m.ic_versions().clone()

    _advance(m.ctx, 1.9)
    m.update(1, _stats(_K))
    assert torch.equal(m.ic_versions(), v)
    _advance(m.ctx, 0.2)
    m.update(2, _stats(_K))
    assert (m.ic_versions() != v).sum() == 4


@pytest.mark.parametrize(
    ("episodes", "vsteps"), [(0.1, 10), (0.2, 20), (1.1, 110), (2.2, 220)]
)
def test_the_interval_is_the_decimal_episode_count_in_vector_steps(
    make_ctx: MakeCtx, fixed_score: MakeScore, episodes: float, vsteps: int
) -> None:
    # pendulum max_steps = 100; the binary float 0.1 is above 1/10, so an exact
    # Fraction(0.1) * 100 would round up to 11.
    m = _filled(make_ctx, fixed_score, promote_every_episodes=episodes)
    _trust_all(m, lp=torch.arange(16.0))
    _measure(m, slots=range(16), n=3)
    v = m.ic_versions().clone()

    _advance_vsteps(m.ctx, vsteps - 1)
    m.update(1, _stats(_K))
    early = _changed(m, v)
    _advance_vsteps(m.ctx, 1)
    m.update(2, _stats(_K))

    assert early == []
    assert _changed(m, v) == [0, 1, 2, 3]


def test_a_due_promotion_with_nothing_eligible_does_not_restart_the_interval(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    # Ruling (fix round 1): the interval mark moves only when a promotion changes the table.
    m = _filled(make_ctx, fixed_score, fill_vsteps=37)
    _trust_all(m, lp=torch.arange(16.0))
    _advance(m.ctx, 2.0)
    v = m.ic_versions().clone()
    m.update(1, _stats(_K))  # due, but no slot has an outcome yet
    dry = _changed(m, v)
    _measure(m, slots=range(16), n=3)

    m.update(2, _stats(_K))  # no time passed: still due
    first = _changed(m, v)
    v = m.ic_versions().clone()
    _advance(m.ctx, 1.9)
    m.update(3, _stats(_K))
    within = _changed(m, v)
    _advance(m.ctx, 0.2)
    m.update(4, _stats(_K))

    assert dry == []
    assert first == [0, 1, 2, 3]
    assert within == []
    assert len(_changed(m, v)) == 4


def test_the_first_replacement_waits_a_full_interval_after_the_fill(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    m = _filled(make_ctx, fixed_score, fill_vsteps=150)
    _trust_all(m, lp=torch.arange(16.0))
    _measure(m, slots=range(16), n=3)

    within = _promote_after(m, 1.9)
    after = _promote_after(m, 0.2, it=2)

    assert within == []
    assert after == [0, 1, 2, 3]


def test_only_slots_with_three_fresh_outcomes_are_replaced_lowest_score_first(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    m = _filled(make_ctx, fixed_score)
    _trust_all(m, lp=torch.zeros(16))
    _trust(m, slots=[1, 3, 5, 7, 9, 11], lp=[0.9, 0.1, 0.8, 0.2, 0.7, 0.3])
    _measure(m, slots=[1, 3, 5, 7, 9, 11], n=3)
    _measure(m, slots=[0, 2], n=2)

    changed = _promote_after(m, 2.0)

    assert changed == [3, 7, 9, 11]  # the 4 lowest of the 6 eligible


def test_fewer_eligible_than_the_quota_replaces_fewer(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    m = _filled(make_ctx, fixed_score)
    _trust_all(m, lp=torch.arange(16.0))
    _measure(m, slots=[4, 12], n=3)

    assert _promote_after(m, 2.0) == [4, 12]


def test_an_untrusted_score_does_not_freeze_the_table(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    # review 1 worst case 2: the inverse of the plan's former
    # test_no_trusted_slot_replaces_nothing
    replaced: set[tuple[int, ...]] = set()
    for seed in range(8):
        m = _filled(make_ctx, fixed_score, seed=seed)
        _untrust_all(m)
        _measure(m, slots=range(16), n=3)
        changed = _promote_after(m, 2.0)
        assert (
            len(changed) == 4
        )  # ceil(0.25 * 16), the same count as an informative score
        replaced.add(tuple(changed))
    assert len(replaced) >= 2  # a random choice, not slots 0-3 every time


def test_a_flat_score_replaces_at_random_too(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    firsts: set[tuple[int, ...]] = set()
    for seed in range(8):
        m = _filled(make_ctx, fixed_score, seed=seed)
        _trust_all(m, lp=torch.zeros(16))
        _measure(m, slots=range(16), n=3)
        changed = _promote_after(m, 2.0)
        assert len(changed) == 4
        firsts.add(tuple(changed))
    assert len(firsts) >= 2


def test_a_score_below_the_spread_threshold_replaces_at_random(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    # Distinct but nearly equal: relative spread 0.015 / 1.0075 < 0.1, so the score is flat
    # (spec 5.3) although its ranks are strict; treated as informative it would always
    # replace slots 0-3.
    replaced: set[tuple[int, ...]] = set()
    for seed in range(8):
        m = _filled(make_ctx, fixed_score, seed=seed)
        _trust_all(m, lp=1.0 + 0.001 * torch.arange(16.0))
        _measure(m, slots=range(16), n=3)
        changed = _promote_after(m, 2.0)
        assert len(changed) == 4
        replaced.add(tuple(changed))
    assert len(replaced) >= 2


def test_make_ctx_seed_gives_different_generators(make_ctx: MakeCtx) -> None:
    # review 1 weak test 4
    draws = {float(torch.rand(1, generator=make_ctx(seed=s).gen)) for s in range(4)}
    default = float(torch.rand(1, generator=make_ctx().gen))
    assert len(draws) == 4
    assert default == float(torch.rand(1, generator=make_ctx(seed=0).gen))


def _replacement_sequence(
    make_ctx: MakeCtx, fixed_score: MakeScore, seed: int
) -> list[list[int]]:
    """The slots replaced at each of 4 promotions under an untrusted score."""
    m = _filled(make_ctx, fixed_score, seed=seed)
    _untrust_all(m)
    sequence: list[list[int]] = []
    for it in range(1, 5):
        _measure(m, slots=range(16), n=3)
        sequence.append(_promote_after(m, 2.0, it))
    return sequence


def test_the_replacement_order_is_a_function_of_the_seed(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    torch.manual_seed(0)
    first = _replacement_sequence(make_ctx, fixed_score, seed=3)
    torch.manual_seed(1)  # the global generator must not matter
    again = _replacement_sequence(make_ctx, fixed_score, seed=3)
    other = _replacement_sequence(make_ctx, fixed_score, seed=4)

    assert all(len(step) == 4 for step in first)
    assert first == again
    assert first != other


def test_just_drawn_slots_are_not_the_ones_replaced(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    m = _filled(make_ctx, fixed_score)
    _trust_all(m, lp=torch.arange(16.0))
    _measure(m, slots=range(16), n=3)
    drawn = _draw_once(m)  # stamps the drawn slots

    assert drawn.numel() == 8
    assert _promote_after(m, 2.0) == [0, 1, 2, 3]  # by score, whatever was drawn


def test_the_longest_undrawn_slots_are_replaced_when_they_score_lowest(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    # The audit's freeze: with staleness in the replacement order, slots not drawn for long
    # carry the highest staleness weight and are never replaced. Here the stalest slots
    # score lowest, so the score alone must pick them.
    m = _filled(make_ctx, fixed_score)
    _measure(m, slots=range(16), n=3)
    _draw_once(m)
    stalest_first = torch.argsort(m._stamp[:_K], stable=True)  # pyright: ignore[reportPrivateUsage] # the staleness stamps C_i
    lp = torch.empty(_K)
    lp[stalest_first] = torch.arange(16.0)
    _trust_all(m, lp=lp)

    assert _promote_after(m, 2.0) == sorted(stalest_first[:4].tolist())


def test_a_new_slot_starts_with_no_staleness_weight(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    m = _filled(make_ctx, fixed_score)
    _trust_all(m, lp=torch.arange(16.0))
    _measure(m, slots=range(16), n=3)

    new = torch.tensor(_promote_after(m, 2.0))

    assert new.numel() == 4
    assert torch.all(m._stamp[new] == m._episodes)  # pyright: ignore[reportPrivateUsage] # C_i = c at promotion


def _run_and_record_counts_at_replacement(
    make_ctx: MakeCtx, fixed_score: MakeScore, promotions: int
) -> list[int]:
    """A fake episode stream: each iteration every env finishes an episode on the slot it
    started from (a coin-flip success), then a quarter episode length passes and `update`
    runs. Returns, for every replaced slot, its fresh-outcome count just before."""
    m = _filled(make_ctx, fixed_score)
    gen = torch.Generator().manual_seed(7)
    envs = torch.arange(_K)
    _, ids = m.reset(envs, None)
    counts: list[int] = []
    done = 0
    for it in range(1, 2001):
        _trust_all(m, lp=torch.rand(_K, generator=gen))
        success = (torch.rand(_K, generator=gen) < 0.5).tolist()
        _, ids = m.reset(envs, _outcomes(envs.tolist(), ids, success))
        _advance(m.ctx, 0.25)
        before = m.ic_versions().clone()
        fresh = m._count[:_K].clone()  # pyright: ignore[reportPrivateUsage] # fresh outcomes per slot
        m.update(it, _stats(_K))
        changed = m.ic_versions() != before
        if bool(changed.any()):
            counts.extend(fresh[changed].tolist())
            done += 1
            if done == promotions:
                return counts
    raise AssertionError(f"only {done} of {promotions} promotions in 2000 iterations")


def test_a_replaced_slot_had_at_least_three_of_its_own_episodes(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    # 60 promotions on a fake episode stream; record each slot's fresh-outcome count at the
    # moment it is replaced.
    counts = _run_and_record_counts_at_replacement(make_ctx, fixed_score, promotions=60)
    assert counts and min(counts) >= 3


def test_slot_lifetime_is_reported_in_episodes(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    m = _filled(make_ctx, fixed_score)
    _trust_all(m, lp=torch.arange(16.0))
    _measure(m, slots=range(16), n=3)
    before = m.diagnostics()["slot_lifetime_episodes"]

    assert len(_promote_after(m, 2.0)) == 4
    assert math.isnan(before)
    assert m.diagnostics()["slot_lifetime_episodes"] == pytest.approx(2.0)


def test_update_every_is_no_longer_accepted(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    ctx = make_ctx(num_envs=8, p_task=0.0, score=fixed_score(8))

    with pytest.raises(TypeError, match="update_every"):
        BufferScored(ctx, capacity=8, ic_capacity=8, update_every=1)  # pyright: ignore[reportCallIssue] # the removed name must raise


def test_resets_through_a_real_ledger_are_each_noted_once(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    # VecEnv's order on a real ledger: settle, reset, close_reset. The first reset meets an
    # empty table (FALLBACK); later ones are served by it (POOL, p_task 0) while promotions
    # replace slots. `take` raises ResetLedgerError on any missed or doubled note.
    ctx = make_ctx(num_envs=_K, p_task=0.0, score=fixed_score(_K))
    m = BufferScored(ctx, capacity=32, ic_capacity=_K, promote_frac=0.25, min_count=1)
    ledger, envs = ctx.resets, torch.arange(_K)
    _, ids = m.reset(envs, None)
    ledger.close_reset(envs)
    _offer(m, [0.01 * i for i in range(1, 33)])
    m.update(0, _stats(_K))
    windows = [ledger.take()]
    for it in range(1, 9):
        outcomes = _outcomes(envs.tolist(), ids, [it % 2 == 0] * _K)
        ledger.settle(outcomes)
        _, ids = m.reset(envs, outcomes)
        ledger.close_reset(envs)
        _advance(ctx, 1.0)
        m.update(it, _stats(_K))
        windows.append(ledger.take())

    assert (windows[0]["resets/fallback"], windows[0]["resets/pool"]) == (16.0, 0.0)
    assert all(w["resets/pool"] == 16.0 for w in windows[1:])
    assert all(w["resets/fallback"] == 0.0 for w in windows[1:])
    assert m.diagnostics()["slot_lifetime_episodes"] >= 2.0  # replacements ran


# --- the full check runs at promotion, not on every offer (spec 5.7) -------------------------


def _buffer_scored(
    make_ctx: MakeCtx, task: CountingTask, fixed_score: MakeScore, *, capacity: int = 32
) -> BufferScored:
    """16 IC slots over a `capacity`-state ring, replacing up to 4 a promotion, on a
    FixedScore."""
    ctx = make_ctx(task=task, num_envs=_K, p_task=0.0, score=fixed_score(_K))
    return BufferScored(ctx, capacity=capacity, ic_capacity=_K, promote_frac=0.25)


def _fill_ring(method: BufferScored, states: StartStates | None = None) -> None:
    states = ring_states(32) if states is None else states
    n = states.n
    method.offer_visited(
        torch.arange(n),
        states.qpos,
        states.qvel,
        states.extra,
        torch.ones(n, dtype=torch.long),
    )


def _first_promotion(method: BufferScored) -> None:
    method.update(0, _stats(_K))


def _filled_slots(method: BufferScored) -> Tensor:
    return torch.arange(int(method.diagnostics()["buffer_size"]))


def _full_valid_table(
    make_ctx: MakeCtx, fixed_score: MakeScore, task: CountingTask, *, capacity: int = 32
) -> BufferScored:
    """A full table of valid ICs whose slots are all eligible for replacement."""
    m = _buffer_scored(make_ctx, task, fixed_score, capacity=capacity)
    _fill_ring(m, ring_states(capacity))
    _first_promotion(m)
    assert m.diagnostics()["buffer_size"] == _K
    _untrust_all(m)
    _measure(m, slots=range(_K), n=3)
    return m


def test_offers_to_the_ring_never_run_the_full_check(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    task = CountingTask(reject=reject_none)
    m = _buffer_scored(make_ctx, task, fixed_score)

    for _ in range(10):
        _fill_ring(m)

    assert task.is_valid_calls == 0 and m.diagnostics()["ring_size"] == 32


def test_promotion_checks_candidates_and_keeps_rejected_ones_out(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    task = CountingTask(reject=first_half_of_the_ring)
    m = _buffer_scored(make_ctx, task, fixed_score)
    _fill_ring(m)

    before = task.is_valid_calls
    _first_promotion(m)

    filled = _filled_slots(m)
    assert task.is_valid_calls - before <= DRAW_TRIES
    assert bool(task.really_valid(m.ic_states().index(filled)).all())
    assert filled.numel() > 0
    rejected = m.diagnostics()["promote_rejected_total"]
    assert rejected == _K - filled.numel()


def test_a_clean_promotion_runs_the_full_check_once(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    task = CountingTask(reject=reject_none)
    m = _full_valid_table(make_ctx, fixed_score, task)
    _fill_ring(m, ring_states(32))
    before = task.is_valid_calls

    changed = _promote_after(m, 2.0)

    assert len(changed) == 4 and task.is_valid_calls - before == 1
    assert m.diagnostics()["promote_rejected_total"] == 0.0


def test_a_target_with_no_valid_candidate_keeps_its_slot(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    task = CountingTask(reject=reject_none)
    m = _full_valid_table(make_ctx, fixed_score, task)
    table = m.ic_states()
    task.reject = reject_all

    changed = _promote_after(m, 2.0)

    assert changed == []
    assert torch.equal(m.ic_states().qpos, table.qpos)
    assert m.diagnostics()["promote_rejected_total"] == 4.0
    assert task.is_valid_calls > 0


def test_replacement_uses_only_valid_candidates(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    task = CountingTask(reject=reject_none)
    m = _full_valid_table(make_ctx, fixed_score, task)
    task.reject = lambda s: s.qpos[:, 0] < 1.9  # 29 of the 32 ring states

    changed = _promote_after(m, 2.0)

    rejected = int(m.diagnostics()["promote_rejected_total"])
    assert 0 < len(changed) == 4 - rejected
    assert bool(task.really_valid(m.ic_states().index(torch.tensor(changed))).all())


def test_a_promotion_that_rejects_every_target_does_not_restart_the_interval(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    task = CountingTask(reject=reject_none)
    m = _full_valid_table(make_ctx, fixed_score, task)
    task.reject = reject_all
    dry = _promote_after(m, 2.0)  # due, but no candidate passes
    task.reject = reject_none

    again = _promote_after(m, 0.0, it=2)  # no time passed: still due

    assert dry == [] and len(again) == 4


def test_a_short_fill_fills_a_valid_prefix(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    task = CountingTask(reject=lambda s: s.qpos[:, 0] < 1.9)  # 29 of the 32 ring states
    m = _buffer_scored(make_ctx, task, fixed_score)
    _fill_ring(m)
    n_valid = int(task.really_valid(ring_states(32)).sum())

    _first_promotion(m)

    table = m.ic_states()
    assert n_valid == 3 and m.diagnostics()["buffer_size"] == n_valid
    assert bool(task.really_valid(table.index(torch.arange(n_valid))).all())
    assert bool((table.qpos[:n_valid, 0] >= 1.9).all())  # no never-promoted zero row
    assert bool((table.qpos[n_valid:] == 0).all())
    assert m.diagnostics()["promote_rejected_total"] == _K - n_valid


def test_rejected_targets_count_once_per_interval_of_retries(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    task = CountingTask(reject=reject_none)
    m = _full_valid_table(make_ctx, fixed_score, task)
    task.reject = reject_all
    _promote_after(m, 2.0)  # due; all 4 targets rejected
    first = m.diagnostics()["promote_rejected_total"]
    calls = task.is_valid_calls

    for it in range(2, 6):  # still due: each update retries, within the same interval
        _promote_after(m, 0.0, it=it)
    retried = task.is_valid_calls > calls
    within = m.diagnostics()["promote_rejected_total"]
    _promote_after(m, 2.0, it=6)  # a new interval of waiting

    assert (first, within, retried) == (4.0, 4.0, True)
    assert m.diagnostics()["promote_rejected_total"] == 8.0


def test_a_rejected_promotion_stops_after_draw_tries_rounds(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    # 4 targets over a 64-state ring: 16 rounds of fresh candidates exist, so only the
    # DRAW_TRIES bound stops the search.
    task = CountingTask(reject=reject_none)
    m = _full_valid_table(make_ctx, fixed_score, task, capacity=64)
    task.reject = reject_all
    before = task.is_valid_calls

    assert _promote_after(m, 2.0) == []
    assert task.is_valid_calls - before == DRAW_TRIES
