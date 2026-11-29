import math
from collections.abc import Callable, Sequence
from typing import Any

import pytest
import torch
from torch import Tensor

from resetsweep.methods.base import MethodContext
from resetsweep.methods.own_success import OwnSuccess, table_capacity
from resetsweep.scores.base import Score
from resetsweep.scores.steps_to_reward import StepsToReward
from resetsweep.types import Outcomes, RolloutStats

MakeCtx = Callable[..., MethodContext]
MakeScore = Callable[[int], Any]  # conftest.FixedScore
STATES_PER_TRAJ = 13  # pendulum_sparse: ceil(max_steps 100 / visit_every 8)


def _build(
    make_ctx: MakeCtx,
    *,
    num_envs: int = 2,
    p_task: float = 0.0,
    score: Score | None = None,
    max_trajectories: int = 2,
    **settings: object,
) -> OwnSuccess:
    ctx = make_ctx(num_envs=num_envs, p_task=p_task, score=score)
    return OwnSuccess(
        ctx,
        max_trajectories=max_trajectories,
        **settings,  # pyright: ignore[reportArgumentType] # typed settings passed through
    )


def _offer(
    method: OwnSuccess, env_id: int, qpos: float, ep_step: int, *, qvel: float = 0.0
) -> None:
    """Offer one state for `env_id` only (the other envs are not offered)."""
    method.offer_visited(
        torch.tensor([env_id]),
        torch.tensor([[qpos]]),
        torch.tensor([[qvel]]),
        torch.zeros(1, 0),
        torch.tensor([ep_step]),
    )


def _outcomes(
    env_ids: Sequence[int],
    *,
    ic_ids: Sequence[int] | None = None,
    success: Sequence[bool] | None = None,
    first_success_step: Sequence[int] | None = None,
    first_reward_step: Sequence[int] | None = None,
) -> Outcomes:
    """Rows for `env_ids`. `first_success_step` (-1: none) also sets `success` unless
    `success` is given; a success row given no step was held from its last step (40)."""
    n = len(env_ids)
    if first_success_step is None:
        succ = [False] * n if success is None else list(success)
        first_s = [40 if s else -1 for s in succ]
    else:
        first_s = list(first_success_step)
        succ = [f >= 0 for f in first_s] if success is None else list(success)
    first_r = [-1] * n if first_reward_step is None else list(first_reward_step)
    return Outcomes(
        env_ids=torch.tensor(env_ids),
        ic_ids=torch.tensor([-1] * n if ic_ids is None else list(ic_ids)),
        ret=torch.tensor(succ, dtype=torch.float32),
        success=torch.tensor(succ),
        ep_len=torch.full((n,), 40),
        reached_reward=torch.tensor([f >= 0 for f in first_r]),
        first_reward_step=torch.tensor(first_r),
        first_success_step=torch.tensor(first_s),
        full=torch.ones(n, dtype=torch.bool),
        start_step=torch.zeros(n, dtype=torch.long),
    )


def _store(method: OwnSuccess, env_id: int, qpos: Sequence[float]) -> None:
    """Offer `qpos` at ep_steps 8, 16, ... for `env_id`, then end its episode with success
    first held at the last offered step."""
    for i, q in enumerate(qpos):
        _offer(method, env_id, q, 8 * (i + 1))
    method.reset(
        torch.tensor([env_id]),
        _outcomes([env_id], first_success_step=[8 * len(qpos)]),
    )


def _stats(capacity: int, *, ic_versions: Tensor | None) -> RolloutStats:
    return RolloutStats(
        ic_ids=torch.full((1, 1), -1),
        adv=torch.zeros(1, 1),
        returns=torch.zeros(1, 1),
        values=torch.zeros(1, 1),
        start_obs=torch.zeros(capacity, 1),
        critic=lambda obs: obs[:, 0],
        start_features=torch.zeros(capacity, 1),
        ic_versions=ic_versions,
    )


def test_own_success_inert_before_first_success(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    method = _build(make_ctx)
    _offer(method, 0, 0.3, 8)
    _offer(method, 0, 0.4, 16)

    _, ids = method.reset(torch.tensor([0, 1]), _outcomes([0, 1]))

    assert ids.tolist() == [-1, -1]
    assert method.diagnostics()["buffer_size"] == 0.0
    assert bool((method.ic_states().qpos == 0.0).all())


def test_stores_trajectory_on_first_success_with_steps_to_success(
    make_ctx: MakeCtx,
) -> None:
    torch.manual_seed(0)
    score = StepsToReward(capacity=2 * STATES_PER_TRAJ, device="cpu")
    method = _build(make_ctx, score=score)
    for q, step in [(0.1, 8), (0.2, 16), (0.3, 24), (0.4, 32)]:
        _offer(method, 0, q, step)

    # Success first held at ep_step 26: the state offered at 32 came after it.
    method.reset(torch.tensor([0]), _outcomes([0], first_success_step=[26]))

    table = method.ic_states().qpos[:, 0]
    lp, trusted = score.values(torch.arange(3))
    assert table[:4].tolist() == pytest.approx([0.1, 0.2, 0.3, 0.0])
    assert lp.tolist() == [-18.0, -10.0, -2.0]  # lp = -(26 - ep_step)
    assert trusted.tolist() == [True, True, True]
    assert method.diagnostics()["buffer_size"] == 3.0


def test_frontier_moves_back_on_high_success_and_forward_on_collapse(
    make_ctx: MakeCtx,
) -> None:
    torch.manual_seed(0)
    method = _build(make_ctx, order="frontier", window=2)
    _store(method, 0, [0.1, 0.2, 0.3, 0.4])
    _, start = method.reset(torch.tensor([0, 1]), None)

    _, back = method.reset(
        torch.tensor([0, 1]), _outcomes([0, 1], ic_ids=[3, 3], success=[True, True])
    )
    _, forward = method.reset(
        torch.tensor([0, 1]), _outcomes([0, 1], ic_ids=[2, 2], success=[False, False])
    )

    assert start.tolist() == [3, 3]  # the frontier starts next to the reward
    assert back.tolist() == [2, 2]  # 2/2 successes >= advance 0.8: one step back
    assert forward.tolist() == [3, 3]  # 0/2 successes <= retreat 0.15: one step forward


def test_frontier_ignores_outcomes_from_behind_the_frontier(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    method = _build(make_ctx, order="frontier", window=2)
    _store(method, 0, [0.1, 0.2, 0.3, 0.4])
    method.reset(torch.tensor([0, 1]), None)
    method.reset(
        torch.tensor([0, 1]), _outcomes([0, 1], ic_ids=[3, 3], success=[True, True])
    )

    # Episodes that started at slot 3 finish after the frontier moved to 2: not counted.
    _, ids = method.reset(
        torch.tensor([0, 1]), _outcomes([0, 1], ic_ids=[2, 2], success=[True, True])
    )
    _, still = method.reset(torch.tensor([0, 1]), None)

    assert ids.tolist() == [1, 1]
    assert still.tolist() == [1, 1]


def test_frontier_stays_inside_the_trajectory(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    method = _build(make_ctx, order="frontier", window=2)
    _store(method, 0, [0.1, 0.2])
    method.reset(torch.tensor([0, 1]), None)

    _, ids = method.reset(
        torch.tensor([0, 1]), _outcomes([0, 1], ic_ids=[1, 1], success=[False, False])
    )

    assert ids.tolist() == [1, 1]  # already at the last state: retreat is clamped


def test_uniform_order_draws_along_whole_trajectory(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    n = 2000
    method = _build(make_ctx, num_envs=n)
    _store(method, 0, [0.1, 0.2, 0.3])
    _store(method, 1, [0.5, 0.6])

    _, ids = method.reset(torch.arange(n), None)

    counts = torch.bincount(ids, minlength=2 * STATES_PER_TRAJ)
    stored = [0, 1, 2, STATES_PER_TRAJ, STATES_PER_TRAJ + 1]
    # Five stored states in two trajectories, 400 draws expected each;
    # 4.5 binomial standard deviations is 4.5 * sqrt(2000 * 0.2 * 0.8) = 80.5.
    assert counts.nonzero()[:, 0].tolist() == stored
    assert all(abs(counts[i].item() - 400) < 81 for i in stored)


def test_task_start_share_follows_p_task(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    n = 2000
    method = _build(make_ctx, num_envs=n, p_task=0.5)
    _store(method, 0, [0.1, 0.2])

    _, ids = method.reset(torch.arange(n), None)

    task_share = (ids == -1).float().mean().item()
    assert task_share == pytest.approx(0.5, abs=0.05)


def test_a_full_table_keeps_its_trajectories_within_the_refresh_interval(
    make_ctx: MakeCtx,
) -> None:
    torch.manual_seed(0)
    method = _build(make_ctx, max_trajectories=1)
    _store(method, 0, [0.1, 0.2])

    _store(method, 1, [0.7, 0.8, 0.9])

    assert method.ic_states().qpos[:4, 0].tolist() == pytest.approx(
        [0.1, 0.2, 0.0, 0.0]
    )


def test_success_from_a_stored_start_is_not_stored_again(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    method = _build(make_ctx)
    _store(method, 0, [0.1, 0.2])
    _, ids = method.reset(torch.tensor([1]), None)
    _offer(method, 1, 0.25, 8)

    method.reset(
        torch.tensor([1]), _outcomes([1], ic_ids=ids.tolist(), first_success_step=[8])
    )

    assert method.diagnostics()["buffer_size"] == 2.0


def test_trajectory_buffer_restarts_at_each_reset(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    method = _build(make_ctx)
    _offer(method, 0, 0.9, 8)  # from an episode that ended without success
    method.reset(torch.tensor([0]), _outcomes([0]))

    _store(method, 0, [0.1, 0.2])

    assert method.ic_states().qpos[:3, 0].tolist() == pytest.approx([0.1, 0.2, 0.0])


def test_stores_a_whole_episode_of_max_steps(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    method = _build(make_ctx)
    qpos = [0.05 * (i + 1) for i in range(STATES_PER_TRAJ)]
    # Offers at ep_steps 4, 12, ..., 100: the most a 100-step episode can get.
    for i, q in enumerate(qpos):
        _offer(method, 0, q, 4 + 8 * i)

    method.reset(torch.tensor([0]), _outcomes([0], first_success_step=[100]))

    table = method.ic_states().qpos[:STATES_PER_TRAJ, 0]
    assert table.tolist() == pytest.approx(qpos)
    assert method.diagnostics()["buffer_size"] == float(STATES_PER_TRAJ)


def test_table_capacity_follows_task_horizon(make_ctx: MakeCtx) -> None:
    method = _build(make_ctx, max_trajectories=3)

    assert table_capacity(method.ctx.task, max_trajectories=3) == 3 * STATES_PER_TRAJ
    assert method.ic_states().n == 3 * STATES_PER_TRAJ


def test_rejects_score_with_wrong_capacity(make_ctx: MakeCtx) -> None:
    score = StepsToReward(capacity=3, device="cpu")

    with pytest.raises(ValueError, match="score capacity 3 must equal"):
        _build(make_ctx, score=score)


def test_rejects_retreat_not_below_advance(make_ctx: MakeCtx) -> None:
    with pytest.raises(ValueError, match="retreat must be below advance"):
        _build(make_ctx, advance=0.5, retreat=0.5)


def test_update_requires_ic_versions(make_ctx: MakeCtx) -> None:
    method = _build(make_ctx)

    with pytest.raises(ValueError, match="needs RolloutStats.ic_versions"):
        method.update(0, _stats(2 * STATES_PER_TRAJ, ic_versions=None))


def test_episode_versions_mark_stored_starts_zero_and_task_starts_minus_one(
    make_ctx: MakeCtx,
) -> None:
    torch.manual_seed(0)
    method = _build(make_ctx, p_task=0.0)
    _store(method, 0, [0.1])
    method.reset(torch.tensor([0]), None)

    assert method.episode_versions().tolist() == [0, -1]


def test_own_success_skips_invalid_states_and_keeps_tags(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    score = StepsToReward(capacity=2 * STATES_PER_TRAJ, device="cpu")
    method = _build(make_ctx, score=score, order="frontier")
    _offer(method, 0, 0.1, 8)
    _offer(method, 0, 0.2 + 2 * math.pi, 16)  # past +pi: wrapped to 0.2, kept
    _offer(method, 0, 0.3, 24, qvel=1e3)  # faster than the start box allows: dropped
    _offer(method, 0, 0.4, 32)

    method.reset(torch.tensor([0]), _outcomes([0], first_success_step=[32]))

    lp, trusted = score.values(torch.arange(4))
    _, ids = method.reset(torch.tensor([0, 1]), None)
    assert method.ic_states().qpos[:4, 0].tolist() == pytest.approx(
        [0.1, 0.2, 0.4, 0.0], abs=1e-5
    )
    assert lp[:3].tolist() == [-24.0, -16.0, 0.0]  # tags of the kept states, in order
    assert trusted.tolist() == [True, True, True, False]
    assert ids.tolist() == [2, 2]  # the frontier indexes the stored states


def test_own_success_does_not_store_trajectory_without_valid_states(
    make_ctx: MakeCtx,
) -> None:
    torch.manual_seed(0)
    method = _build(make_ctx)
    _offer(method, 0, 0.1, 8, qvel=1e3)

    method.reset(torch.tensor([0]), _outcomes([0], first_success_step=[8]))

    assert method.diagnostics()["trajectories"] == 0.0


# --- capture on success and the refresh (spec 5.4) ------------------------------------------


def _make(
    make_ctx: MakeCtx, **settings: Any
) -> OwnSuccess:  # _build keywords and method settings
    """Eight envs, no task-start share, two trajectories unless `settings` say otherwise."""
    return _build(make_ctx, num_envs=8, **settings)


def _episode(
    method: OwnSuccess,
    *,
    env: int,
    offers_at: Sequence[int] = (8, 16, 24),
    reached_reward: bool = False,
    first_reward_step: int | None = None,
    success: bool = False,
    first_success_step: int | None = None,
    qvel: float = 0.0,
) -> None:
    """One episode of `env`: a state offered at each of `offers_at` (qpos 0.01 * ep_step),
    then its end. Reward is first paid at `first_reward_step` (default: the last offer, when
    `reached_reward`); success is first held at `first_success_step` (default: the last
    offer, when `success`)."""
    for step in offers_at:
        _offer(method, env, 0.01 * step, step, qvel=qvel)
    if first_reward_step is None:
        first_reward_step = offers_at[-1] if reached_reward else -1
    if first_success_step is None:
        first_success_step = offers_at[-1] if success else -1
    method.reset(
        torch.tensor([env]),
        _outcomes(
            [env],
            success=[success],
            first_success_step=[first_success_step],
            first_reward_step=[first_reward_step],
        ),
    )


def _full(
    make_ctx: MakeCtx, *, max_trajectories: int, **settings: object
) -> OwnSuccess:
    """A table filled at vector step 0 by envs 0, 1, ...: trajectory t has offers at
    8, ..., 8 * (t + 2) and success at its last offer."""
    m = _make(make_ctx, max_trajectories=max_trajectories, **settings)
    for t in range(max_trajectories):
        _episode(m, env=t, offers_at=[8 * (i + 1) for i in range(t + 2)], success=True)
    assert m.n_trajectories == max_trajectories
    return m


def _advance(ctx: MethodContext, episodes: float) -> None:
    """Count `episodes` episode lengths of vector steps as training steps."""
    ctx.counter.add_train(round(episodes * ctx.task.max_steps) * ctx.num_envs)


def _n_trajectories_replaced(method: OwnSuccess, before: Tensor) -> int:
    """Trajectories with any slot whose version changed since `before`."""
    changed = (method._versions.slot != before).view(-1, STATES_PER_TRAJ)  # pyright: ignore[reportPrivateUsage]
    return int(changed.any(dim=1).sum())


def test_reward_without_success_is_not_captured(make_ctx: MakeCtx) -> None:
    m = _make(make_ctx)

    _episode(m, env=0, reached_reward=True, success=False)

    assert m.n_trajectories == 0


def test_success_is_captured_up_to_the_first_success(make_ctx: MakeCtx) -> None:
    m = _make(make_ctx)

    _episode(
        m, env=0, offers_at=[8, 16, 24, 32, 40], success=True, first_success_step=30
    )

    assert m.n_trajectories == 1 and m.diagnostics()["buffer_size"] == 3  # 8, 16, 24
    assert m._steps[m._stored].tolist() == [22, 14, 6]  # pyright: ignore[reportPrivateUsage] # steps to success


def test_a_state_offered_on_the_first_success_step_is_kept(make_ctx: MakeCtx) -> None:
    m = _make(make_ctx)

    _episode(m, env=0, offers_at=[8, 16, 24], success=True, first_success_step=16)

    assert m._steps[m._stored].tolist() == [8, 0]  # pyright: ignore[reportPrivateUsage]


def test_a_task_paid_from_the_first_step_still_stores_a_trajectory(
    make_ctx: MakeCtx,
) -> None:
    m = _make(make_ctx)

    _episode(
        m,
        env=0,
        offers_at=[8, 16, 24],
        reached_reward=True,
        first_reward_step=1,
        success=True,
        first_success_step=24,
    )

    assert m.diagnostics()["buffer_size"] == 3  # was 1 state: W4 section 4


def test_a_full_table_takes_a_new_success_in_place_of_the_oldest(
    make_ctx: MakeCtx,
) -> None:
    m = _full(make_ctx, max_trajectories=2)
    v = m._versions.slot.clone()  # pyright: ignore[reportPrivateUsage]
    first = m._slots_of(0)  # pyright: ignore[reportPrivateUsage]

    _advance(m.ctx, 2.0)
    _episode(m, env=3, success=True, first_success_step=20, offers_at=[8, 16])

    assert m.n_trajectories == 2
    assert torch.all(m._versions.slot[first] == v[first] + 1)  # pyright: ignore[reportPrivateUsage]
    assert m.ic_states().qpos[:3, 0].tolist() == pytest.approx([0.08, 0.16, 0.0])
    assert m._steps[m._stored].tolist() == [12, 4, 16, 8, 0]  # pyright: ignore[reportPrivateUsage]


def test_the_refresh_replaces_the_oldest_trajectory_each_time(
    make_ctx: MakeCtx,
) -> None:
    m = _full(make_ctx, max_trajectories=2)
    _advance(m.ctx, 2.0)
    _episode(m, env=3, success=True, offers_at=[8])  # replaces trajectory 0
    v = m._versions.slot.clone()  # pyright: ignore[reportPrivateUsage]

    _advance(m.ctx, 2.0)
    _episode(m, env=4, success=True, offers_at=[8, 16, 24, 32])

    changed = (m._versions.slot != v).nonzero()[:, 0].tolist()  # pyright: ignore[reportPrivateUsage]
    assert changed == list(range(STATES_PER_TRAJ, 2 * STATES_PER_TRAJ))  # trajectory 1


def test_at_most_one_refresh_per_interval(make_ctx: MakeCtx) -> None:
    m = _full(make_ctx, max_trajectories=2)
    _advance(m.ctx, 2.0)
    v = m._versions.slot.clone()  # pyright: ignore[reportPrivateUsage]

    for env in (3, 4):
        _episode(m, env=env, success=True, first_success_step=20, offers_at=[8, 16])

    assert int((m._versions.slot != v).any(dim=0))  # pyright: ignore[reportPrivateUsage]
    assert len({int(x) for x in (m._versions.slot - v).unique()}) <= 2  # pyright: ignore[reportPrivateUsage]
    assert _n_trajectories_replaced(m, v) == 1


def test_two_successes_in_one_reset_refresh_once(make_ctx: MakeCtx) -> None:
    m = _full(make_ctx, max_trajectories=2)
    _advance(m.ctx, 2.0)
    v = m._versions.slot.clone()  # pyright: ignore[reportPrivateUsage]
    for env in (3, 4):
        _offer(m, env, 0.5, 8)

    m.reset(torch.tensor([3, 4]), _outcomes([3, 4], first_success_step=[8, 8]))

    assert _n_trajectories_replaced(m, v) == 1


def test_a_success_within_the_interval_is_not_captured(make_ctx: MakeCtx) -> None:
    m = _full(make_ctx, max_trajectories=2)
    v = m._versions.slot.clone()  # pyright: ignore[reportPrivateUsage]

    _advance(m.ctx, 1.99)
    _episode(m, env=3, success=True, offers_at=[8])

    assert torch.equal(m._versions.slot, v)  # pyright: ignore[reportPrivateUsage]


def test_the_first_refresh_waits_a_full_interval_after_the_last_fill(
    make_ctx: MakeCtx,
) -> None:
    m = _make(make_ctx, max_trajectories=2)
    _episode(m, env=0, success=True)
    _advance(m.ctx, 1.5)
    _episode(m, env=1, success=True)  # the table fills at vector step 150
    v = m._versions.slot.clone()  # pyright: ignore[reportPrivateUsage]

    _advance(m.ctx, 1.9)
    _episode(m, env=3, success=True)
    within = _n_trajectories_replaced(m, v)
    _advance(m.ctx, 0.1)
    _episode(m, env=4, success=True)

    assert within == 0
    assert _n_trajectories_replaced(m, v) == 1


def test_a_refresh_that_stores_nothing_does_not_restart_the_interval(
    make_ctx: MakeCtx,
) -> None:
    # Ruling (tasks 14-15): the interval mark moves only when the table changes.
    m = _full(make_ctx, max_trajectories=2)
    _advance(m.ctx, 2.0)
    v = m._versions.slot.clone()  # pyright: ignore[reportPrivateUsage]

    _episode(m, env=3, success=True, offers_at=[8], qvel=1e3)  # no valid state
    dry = _n_trajectories_replaced(m, v)
    _episode(m, env=4, success=True, offers_at=[8])  # no time passed: still due

    assert dry == 0
    assert _n_trajectories_replaced(m, v) == 1


@pytest.mark.parametrize(("episodes", "vsteps"), [(0.1, 10), (2.2, 220)])
def test_the_refresh_interval_is_the_decimal_episode_count_in_vector_steps(
    make_ctx: MakeCtx, episodes: float, vsteps: int
) -> None:
    m = _full(make_ctx, max_trajectories=2, refresh_every_episodes=episodes)
    v = m._versions.slot.clone()  # pyright: ignore[reportPrivateUsage]

    m.ctx.counter.add_train((vsteps - 1) * m.ctx.num_envs)
    _episode(m, env=3, success=True, offers_at=[8])
    early = _n_trajectories_replaced(m, v)
    m.ctx.counter.add_train(m.ctx.num_envs)
    _episode(m, env=4, success=True, offers_at=[8])

    assert early == 0
    assert _n_trajectories_replaced(m, v) == 1


@pytest.mark.parametrize("episodes", [0.0, -1.0, math.inf, math.nan])
def test_rejects_a_refresh_interval_that_is_not_positive_and_finite(
    make_ctx: MakeCtx, episodes: float
) -> None:
    with pytest.raises(ValueError, match="refresh_every_episodes must be positive"):
        _make(make_ctx, refresh_every_episodes=episodes)


def test_outcomes_of_a_replaced_trajectory_are_dropped(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    score = fixed_score(table_capacity(make_ctx().task, max_trajectories=1))
    m = _full(make_ctx, max_trajectories=1, score=score)
    _, ids = m.reset(torch.tensor([5]), None)
    started = int(ids[0])
    assert started in (0, 1)  # p_task 0: a stored state of the one trajectory
    _advance(m.ctx, 2.0)
    _episode(m, env=3, success=True, offers_at=[8])  # replaces trajectory 0

    m.reset(torch.tensor([5]), _outcomes([5], ic_ids=[started], success=[False]))

    assert score.recorded[-1].ic_ids.tolist() == [-1]
    assert sorted(score.forgotten[-1]) == list(range(STATES_PER_TRAJ))


def test_an_episode_from_a_stored_state_is_not_captured(make_ctx: MakeCtx) -> None:
    m = _full(make_ctx, max_trajectories=2)
    _advance(m.ctx, 2.0)
    _, ids = m.reset(torch.tensor([5]), None)
    v = m._versions.slot.clone()  # pyright: ignore[reportPrivateUsage]
    _offer(m, 5, 0.3, 8)

    m.reset(
        torch.tensor([5]), _outcomes([5], ic_ids=ids.tolist(), first_success_step=[8])
    )

    assert torch.equal(m._versions.slot, v)  # pyright: ignore[reportPrivateUsage]


def test_a_refreshed_trajectory_restarts_its_frontier(make_ctx: MakeCtx) -> None:
    m = _full(make_ctx, max_trajectories=1, order="frontier", window=2)
    m.reset(torch.tensor([6, 7]), None)
    m.reset(
        torch.tensor([6, 7]), _outcomes([6, 7], ic_ids=[1, 1], success=[True, True])
    )
    _, back = m.reset(torch.tensor([6, 7]), None)
    _advance(m.ctx, 2.0)

    _episode(m, env=3, success=True, offers_at=[8, 16, 24])
    _, ids = m.reset(torch.tensor([6, 7]), None)

    assert back.tolist() == [0, 0]  # the old frontier had moved back
    assert ids.tolist() == [2, 2]  # the new trajectory's frontier is its last state


def test_the_frontier_draw_follows_the_context_seed(make_ctx: MakeCtx) -> None:
    global_seeds = iter(range(100, 110))

    def draws(seed: int) -> list[int]:
        torch.manual_seed(next(global_seeds))  # the global generator must play no part
        ctx = make_ctx(num_envs=8, p_task=0.5, seed=seed)
        m = OwnSuccess(ctx, order="frontier", max_trajectories=4)
        for t in range(4):
            _episode(
                m, env=t, offers_at=[8 * (i + 1) for i in range(t + 1)], success=True
            )
        assert m.n_trajectories == 4
        _, ids = m.reset(torch.arange(8), None)
        return ids.tolist()

    assert draws(0) == draws(0)
    assert draws(0) != draws(1)


def test_offers_after_the_table_is_full_still_build_the_next_trajectory(
    make_ctx: MakeCtx,
) -> None:
    m = _full(make_ctx, max_trajectories=1)
    _advance(m.ctx, 2.0)

    _episode(m, env=3, success=True, offers_at=[8, 16, 24, 32])

    assert m.diagnostics()["buffer_size"] == 4


def test_n_trajectories_counts_stored_trajectories(make_ctx: MakeCtx) -> None:
    m = _make(make_ctx, max_trajectories=3)
    counts = [m.n_trajectories]
    for env in range(4):
        _episode(m, env=env, success=True)
        counts.append(m.n_trajectories)

    assert counts == [0, 1, 2, 3, 3]


def test_a_refresh_retags_the_steps_to_reward_score(make_ctx: MakeCtx) -> None:
    score = StepsToReward(
        capacity=table_capacity(make_ctx().task, max_trajectories=1), device="cpu"
    )
    m = _full(make_ctx, max_trajectories=1, score=score)  # steps [8, 0] in slots 0, 1
    _advance(m.ctx, 2.0)

    _episode(m, env=3, success=True, offers_at=[8], first_success_step=20)

    lp, trusted = score.values(torch.arange(3))
    assert trusted.tolist() == [True, False, False]
    assert lp[0].item() == -12.0


def test_resets_through_a_real_ledger_are_each_noted_once(make_ctx: MakeCtx) -> None:
    # VecEnv's order on a real ledger: settle, reset, close_reset. Inert resets are
    # FALLBACK; once a success is stored they are TASK or POOL, across refreshes (every
    # task-started episode succeeds). `take` raises ResetLedgerError on a missed note.
    m = _make(make_ctx, max_trajectories=1, p_task=0.5)
    ledger, envs = m.ctx.resets, torch.arange(8)
    _, ids = m.reset(envs, None)
    ledger.close_reset(envs)
    windows = [ledger.take()]
    for it in range(6):
        for env in range(8):
            _offer(m, env, 0.1 * (it + 1), 8)
        outcomes = _outcomes(
            list(range(8)),
            ic_ids=ids.tolist(),
            first_success_step=[8 if i < 0 else -1 for i in ids.tolist()],
        )
        ledger.settle(outcomes)
        _, ids = m.reset(envs, outcomes)
        ledger.close_reset(envs)
        _advance(m.ctx, 2.0)
        windows.append(ledger.take())

    assert windows[0]["resets/fallback"] == 8.0
    assert all(w["resets/task"] + w["resets/pool"] == 8.0 for w in windows[1:])
    assert m.diagnostics()["trajectories"] == 1.0
    assert int(m._versions.slot.max()) >= 2  # pyright: ignore[reportPrivateUsage] # refreshes ran


def test_a_refresh_empties_the_trajectorys_frontier_window(make_ctx: MakeCtx) -> None:
    m = _full(make_ctx, max_trajectories=1, order="frontier", window=3)  # slots 0, 1
    m.reset(torch.tensor([6, 7]), None)  # both start at the frontier, slot 1
    m.reset(
        torch.tensor([6, 7]), _outcomes([6, 7], ic_ids=[1, 1], success=[True, True])
    )
    _advance(m.ctx, 2.0)
    _episode(
        m, env=3, success=True, offers_at=[8, 16]
    )  # refresh: frontier slot 1 again
    _, start = m.reset(torch.tensor([6]), None)

    # A kept window would now hold 3 successes (rate 1 >= advance) and move back to 0.
    _, ids = m.reset(torch.tensor([6]), _outcomes([6], ic_ids=[1], success=[True]))

    assert start.tolist() == [1]
    assert ids.tolist() == [1]


def test_a_refresh_clears_the_success_bits_of_the_replaced_trajectory(
    make_ctx: MakeCtx,
) -> None:
    m = _full(make_ctx, max_trajectories=1)  # slots 0, 1
    _, ids = m.reset(torch.tensor([6]), None)
    m.reset(torch.tensor([6]), _outcomes([6], ic_ids=ids.tolist(), success=[True]))
    before = m.diagnostics()["never_succeeded_share"]
    _advance(m.ctx, 2.0)

    _episode(m, env=3, success=True, offers_at=[8, 16])

    assert before == 0.5
    assert m.diagnostics()["never_succeeded_share"] == 1.0


def test_update_tells_the_score_which_table_rows_are_filled(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    # Task 18 fix round 1: unfilled rows are zero placeholders; the side models must not
    # learn feature stats from them, so `update` marks the stored slots.
    capacity = table_capacity(make_ctx().task, max_trajectories=1)
    score = fixed_score(capacity)
    m = _full(make_ctx, max_trajectories=1, score=score)
    m.update(0, _stats(capacity, ic_versions=torch.full((1, 1), -1)))
    filled = score.observed[-1].start_filled
    assert filled is not None
    # trajectory 0 has offers at 8 and 16: its two states are slots 0 and 1
    assert filled.tolist() == [i < 2 for i in range(capacity)]
