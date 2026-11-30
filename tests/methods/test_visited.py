import math
from collections.abc import Callable

import pytest
import torch
from counting_task import (
    CountingTask,
    first_half_of_the_ring,
    reject_all,
    reject_none,
    ring_states,
)
from outcomes_factory import make_outcomes as _make_outcomes
from torch import Tensor

from resetsweep.methods.base import MethodContext
from resetsweep.methods.own_success import OwnSuccess
from resetsweep.methods.visited import DRAW_TRIES, Visited
from resetsweep.methods.visited_count import VisitedCount
from resetsweep.scores.visit_count import VisitCount
from resetsweep.tasks.base import TASKS
from resetsweep.types import StartStates

MakeCtx = Callable[..., MethodContext]
# chi-square 0.99 quantile, 9 degrees of freedom (standard table value)
CHI2_CRIT_DF9_P01 = 21.666


def _offer(method: Visited, qpos_values: list[float]) -> None:
    n = len(qpos_values)
    qpos = torch.tensor(qpos_values).unsqueeze(1)
    method.offer_visited(
        torch.arange(n),
        qpos,
        torch.zeros(n, 1),
        torch.zeros(n, 0),
        torch.zeros(n, dtype=torch.long),
    )


def test_visited_ring_buffer_overwrites_oldest(make_ctx: MakeCtx) -> None:
    method = Visited(make_ctx(num_envs=2), capacity=4)

    _offer(method, [0.1, 0.2])
    _offer(method, [0.3, 0.4])
    _offer(method, [0.5, 0.6])

    stored = sorted(method.buffer().qpos[:, 0].tolist())
    assert stored == pytest.approx([0.3, 0.4, 0.5, 0.6])
    assert method.diagnostics()["buffer_size"] == 4.0


def test_visited_stores_clones_not_views(make_ctx: MakeCtx) -> None:
    method = Visited(make_ctx(num_envs=2), capacity=4)
    qpos = torch.tensor([[0.1], [0.2]])

    method.offer_visited(
        torch.arange(2),
        qpos,
        torch.zeros(2, 1),
        torch.zeros(2, 0),
        torch.zeros(2, dtype=torch.long),
    )
    qpos.fill_(3.0)

    assert sorted(method.buffer().qpos[:, 0].tolist()) == pytest.approx([0.1, 0.2])


def test_visited_skips_states_the_task_would_reject(make_ctx: MakeCtx) -> None:
    method = Visited(make_ctx(num_envs=3), capacity=8)

    # pendulum start_box caps |qvel|: 1e3 rad/s is outside it, nan is non-finite. (An angle
    # past +-pi is not invalid: it wraps, see test_visited_keeps_wrapped_swingup_states.)
    method.offer_visited(
        torch.arange(3),
        torch.tensor([[0.5], [0.6], [float("nan")]]),
        torch.tensor([[0.0], [1e3], [0.0]]),
        torch.zeros(3, 0),
        torch.zeros(3, dtype=torch.long),
    )

    assert method.buffer().qpos[:, 0].tolist() == pytest.approx([0.5])


def test_visited_falls_back_until_min_fill(make_ctx: MakeCtx) -> None:
    ctx = make_ctx(num_envs=4, p_task=0.0)
    method = Visited(ctx, capacity=16)
    _offer(method, [2.0, 2.0, 2.0])  # 3 < min_fill = num_envs = 4

    before, before_ids = method.reset(torch.arange(50), None)
    _offer(method, [2.0])
    after, _ = method.reset(torch.arange(50), None)

    assert bool((before_ids == -1).all())
    assert bool((before.qpos.abs() <= 0.1).all())  # pendulum task start noise
    assert bool((after.qpos == 2.0).all())


def test_visited_draw_uniform_over_buffer(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    ctx = make_ctx(num_envs=10, p_task=0.0)
    method = Visited(ctx, capacity=10)
    _offer(method, [i / 10 for i in range(10)])
    draws = 20_000

    states, _ = method.reset(torch.arange(draws), None)

    cells = torch.round(states.qpos[:, 0] * 10).long()
    counts = torch.bincount(cells, minlength=10).float()
    expected = draws / 10
    chi2 = ((counts - expected) ** 2 / expected).sum().item()
    assert chi2 < CHI2_CRIT_DF9_P01


def test_visited_p_task_mixes_task_starts(make_ctx: MakeCtx) -> None:
    ctx = make_ctx(num_envs=4, p_task=0.5)
    method = Visited(ctx, capacity=8)
    _offer(method, [2.0] * 4)

    states, _ = method.reset(torch.arange(4000), None)

    from_task = states.qpos[:, 0].abs() <= 0.1  # buffered states sit at 2.0
    assert from_task.float().mean().item() == pytest.approx(0.5, abs=0.03)


def test_visited_round_trips_task_extra_with_its_state(make_ctx: MakeCtx) -> None:
    task = TASKS.construct("maze_coinflip")
    method = Visited(make_ctx(task=task, num_envs=3, p_task=0.0), capacity=3)
    base = task.canonical_start()
    shifts = torch.tensor([[0.0, 0.0], [0.01, 0.0], [0.02, 0.0]])
    extra = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    method.offer_visited(
        torch.arange(3),
        base.qpos + shifts,
        base.qvel.expand(3, -1).clone(),
        extra,
        torch.zeros(3, dtype=torch.long),
    )

    states, _ = method.reset(torch.arange(300), None)

    expected = extra[
        torch.round(states.qpos[:, 0:1].sub(base.qpos[0, 0]) * 100).long()[:, 0]
    ]
    assert torch.equal(states.extra, expected)
    assert torch.unique(states.extra, dim=0).shape[0] == 3


def test_visited_reports_its_buffer_size_and_no_draw_concentration(
    make_ctx: MakeCtx,
) -> None:
    # Its draw is uniform over the ring, so a concentration would be 1 by construction.
    method = Visited(make_ctx(num_envs=4, p_task=0.0), capacity=8)
    _offer(method, [0.1, 0.2, 0.3, 0.4])

    diag = method.diagnostics()

    assert diag["buffer_size"] == 4.0
    assert not {"effective_pool_share", "max_draw_prob", "trusted_share"} & diag.keys()


@pytest.mark.parametrize(
    ("capacity", "min_fill", "num_envs"), [(0, None, 4), (4, 5, 4), (2, None, 4)]
)
def test_visited_rejects_bad_sizes(
    make_ctx: MakeCtx, capacity: int, min_fill: int | None, num_envs: int
) -> None:
    with pytest.raises(ValueError, match="capacity|min_fill"):
        Visited(make_ctx(num_envs=num_envs), capacity=capacity, min_fill=min_fill)


def test_visited_keeps_wrapped_swingup_states(make_ctx: MakeCtx) -> None:
    # A swinging pendulum's angle runs past +-pi; the state is physically in the box.
    method = Visited(make_ctx(num_envs=2), capacity=4)

    _offer(method, [math.pi + 0.2, -3 * math.pi - 0.3])

    stored = sorted(method.buffer().qpos[:, 0].tolist())
    assert stored == pytest.approx([-math.pi + 0.2, math.pi - 0.3], abs=1e-5)


# --- the reset ledger: an empty pool is a fallback (spec section 6) ---------------------------


def _empty_pool(make_ctx: MakeCtx, name: str, n: int) -> tuple[object, MethodContext]:
    if name == "visited":  # below min_fill
        ctx = make_ctx(num_envs=n, p_task=0.5)
        return Visited(ctx, capacity=4 * n), ctx
    if name == "visited_count":  # an empty slot table
        score = VisitCount(capacity=4, device="cpu", post_reward="count")
        ctx = make_ctx(num_envs=n, p_task=0.5, score=score)
        return VisitedCount(ctx, capacity=4 * n, ic_capacity=4), ctx
    ctx = make_ctx(num_envs=n, p_task=0.5)  # an inert own_success
    return OwnSuccess(ctx, max_trajectories=2), ctx


@pytest.mark.parametrize("name", ["visited", "visited_count", "own_success"])
def test_an_empty_pool_is_a_fallback_not_a_p_task_draw(
    make_ctx: MakeCtx, name: str
) -> None:
    n = 16
    method, ctx = _empty_pool(make_ctx, name, n)

    _, ids = method.reset(torch.arange(n), None)  # pyright: ignore[reportAttributeAccessIssue] # each built method has reset
    out = ctx.resets.take()

    assert ids.tolist() == [-1] * n
    assert out["resets/fallback"] == n and out["resets/task"] == 0
    assert out["resets/pool"] == 0 and math.isnan(out["resets/task_share"])


# --- the full check runs at the draw, not on every offer (spec 5.7) --------------------------


def _visited(
    make_ctx: MakeCtx, task: object, *, p_task: float = 0.5, seed: int = 0
) -> Visited:
    return Visited(make_ctx(task=task, p_task=p_task, seed=seed), capacity=64)


def _offer_rows(method: Visited, states: StartStates | None = None) -> None:
    states = ring_states(8) if states is None else states
    n = states.n
    method.offer_visited(
        torch.arange(n),
        states.qpos,
        states.qvel,
        states.extra,
        torch.zeros(n, dtype=torch.long),
    )


def _fill(method: Visited) -> None:
    _offer_rows(method, ring_states(64))


def test_offers_never_run_the_full_check(make_ctx: MakeCtx) -> None:
    task = CountingTask(reject=reject_none)
    m = _visited(make_ctx, task)

    for _ in range(10):
        _offer_rows(m)

    assert task.is_valid_calls == 0 and m.diagnostics()["buffer_size"] > 0


def test_offers_still_drop_states_outside_the_start_box(make_ctx: MakeCtx) -> None:
    task = CountingTask(reject=reject_none)
    m = _visited(make_ctx, task)
    states = ring_states(8)
    states.qvel[3, 0] = 1e3  # pendulum's start_box caps |qvel|
    states.qpos[5, 0] = float("nan")

    _offer_rows(m, states)

    assert m.diagnostics()["buffer_size"] == 6.0
    assert sorted(m.buffer().qpos[:, 0].tolist()) == pytest.approx(
        [states.qpos[i, 0].item() for i in (0, 1, 2, 4, 6, 7)]
    )


def test_a_drawn_state_that_fails_the_full_check_is_never_returned(
    make_ctx: MakeCtx,
) -> None:
    task = CountingTask(reject=first_half_of_the_ring)
    m = _visited(make_ctx, task, p_task=0.0)
    _fill(m)
    assert not bool(
        task.really_valid(m.buffer()).all()
    )  # the ring holds rejected states

    states, _ = m.reset(torch.arange(64), None)

    assert bool(task.really_valid(states).all()) and task.is_valid_calls <= DRAW_TRIES
    assert bool((states.qpos[:, 0] >= 1.5).any())  # the valid half is drawn


def test_a_clean_draw_runs_the_full_check_once(make_ctx: MakeCtx) -> None:
    task = CountingTask(reject=reject_none)
    m = _visited(make_ctx, task, p_task=0.0)
    _fill(m)

    m.reset(torch.arange(64), None)

    assert task.is_valid_calls == 1
    assert m.diagnostics()["draw_fallback_total"] == 0.0


def test_draws_that_keep_failing_fall_back_to_the_task_start(make_ctx: MakeCtx) -> None:
    task = CountingTask(reject=reject_all, accept_task_starts=True)
    m = _visited(make_ctx, task, p_task=0.0)
    _fill(m)

    states, ids = m.reset(torch.arange(8), None)

    out = m.ctx.resets.take()
    assert (out["resets/fallback"], out["resets/pool"]) == (8, 0)
    assert (
        m.diagnostics()["draw_fallback_total"] == 8
        and task.is_valid_calls == DRAW_TRIES
    )
    assert bool(task.really_valid(states).all()) and ids.tolist() == [-1] * 8


def test_a_fallen_back_draw_settles_as_a_task_episode(make_ctx: MakeCtx) -> None:
    # Through a real ledger: reset, close_reset, then the episode ends and settles.
    task = CountingTask(reject=reject_all, accept_task_starts=True)
    m = _visited(make_ctx, task, p_task=0.0)
    _fill(m)
    envs = torch.arange(8)
    ledger = m.ctx.resets
    assert m.diagnostics()["buffer_size"] == 64.0  # the pool serves, then falls back

    _, ids = m.reset(envs, None)
    ledger.close_reset(envs)
    ledger.settle(
        _make_outcomes(env_ids=envs.tolist(), ic_ids=ids.tolist(), success=[True] * 8)
    )
    out = ledger.take()

    assert (out["episodes/task_n"], out["episodes/pool_n"]) == (8.0, 0.0)


def test_only_the_rows_that_kept_failing_fall_back(make_ctx: MakeCtx) -> None:
    def low_angles(states: StartStates) -> Tensor:
        return states.qpos[:, 0] < 1.9  # 58 of the 64 ring states

    task = CountingTask(reject=low_angles, accept_task_starts=True)
    m = _visited(make_ctx, task, p_task=0.0)
    _fill(m)

    states, _ = m.reset(torch.arange(64), None)

    fell = int(m.diagnostics()["draw_fallback_total"])
    out = m.ctx.resets.take()
    from_task = states.qpos[:, 0].abs() <= 0.1
    assert 0 < fell < 64 and int(from_task.sum()) == fell
    assert (out["resets/fallback"], out["resets/pool"]) == (fell, 64 - fell)
    assert bool(task.really_valid(states).all())


def test_draws_and_fallbacks_are_a_function_of_the_seed(make_ctx: MakeCtx) -> None:
    def run(seed: int) -> tuple[Tensor, float]:
        task = CountingTask(
            reject=lambda s: s.qpos[:, 0] < 1.9, accept_task_starts=True
        )
        m = _visited(make_ctx, task, p_task=0.0, seed=seed)
        _fill(m)
        states, _ = m.reset(torch.arange(64), None)
        return states.qpos, m.diagnostics()["draw_fallback_total"]

    a, b, c = run(3), run(3), run(4)

    assert torch.equal(a[0], b[0]) and a[1] == b[1]
    assert not torch.equal(a[0], c[0])
