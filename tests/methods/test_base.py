import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from outcomes_factory import MakeOutcomes

from resetsweep.methods.base import (
    METHODS,
    MethodContext,
    draw_concentration,
    mix_task_start,
)
from resetsweep.methods.point import Point
from resetsweep.methods.proposal import Ball
from resetsweep.methods.uniform import Uniform
from resetsweep.scores.base import SCORES
from resetsweep.sweep.pilot import PILOT_ARMS
from resetsweep.train import score_capacity
from resetsweep.types import ResetLedger, StartStates

MakeCtx = Callable[..., MethodContext]
N_RESETS = 10_000
SHARE_TOLERANCE = 0.02
REST_IC_ID = 7


def _rest_draw(
    ctx: MethodContext,
) -> Callable[[torch.Tensor], tuple[StartStates, torch.Tensor]]:
    def draw(env_ids: torch.Tensor) -> tuple[StartStates, torch.Tensor]:
        n = env_ids.numel()
        states = StartStates(
            torch.full((n, 1), 1.5), torch.zeros(n, 1), torch.zeros(n, 0)
        )
        return states, torch.full((n,), REST_IC_ID, dtype=torch.long)

    return draw


def test_mix_task_start_share_close_to_p_task(make_ctx: MakeCtx) -> None:
    ctx = make_ctx(p_task=0.3)

    _, ic_ids = mix_task_start(ctx, torch.arange(N_RESETS), _rest_draw(ctx))

    share = (ic_ids == -1).float().mean().item()
    assert share == pytest.approx(0.3, abs=SHARE_TOLERANCE)


def test_mix_task_start_keeps_row_order_and_pairs_states_with_ids(
    make_ctx: MakeCtx,
) -> None:
    ctx = make_ctx(p_task=0.5)

    states, ic_ids = mix_task_start(ctx, torch.arange(200), _rest_draw(ctx))

    from_rest = states.qpos[:, 0] == 1.5
    assert states.n == 200
    assert torch.equal(from_rest, ic_ids == REST_IC_ID)
    assert bool((ic_ids[~from_rest] == -1).all())


@pytest.mark.parametrize(("p_task", "expected_share"), [(0.0, 0.0), (1.0, 1.0)])
def test_p_task_zero_and_one_extremes(
    make_ctx: MakeCtx, p_task: float, expected_share: float
) -> None:
    ctx = make_ctx(p_task=p_task)

    _, ic_ids = mix_task_start(ctx, torch.arange(1000), _rest_draw(ctx))

    assert (ic_ids == -1).float().mean().item() == expected_share


@pytest.mark.parametrize("p_task", [-0.1, 1.1])
def test_context_rejects_p_task_outside_unit_interval(
    make_ctx: MakeCtx, p_task: float
) -> None:
    with pytest.raises(ValueError, match="p_task"):
        make_ctx(p_task=p_task)


def test_methods_register_under_their_names() -> None:
    METHODS.load("resetsweep.methods")

    assert {"uniform", "point", "visited"} <= set(METHODS.names())
    assert METHODS.get("uniform") is Uniform


def test_uniform_resets_from_task_sampler_with_task_start_ids(
    make_ctx: MakeCtx,
) -> None:
    ctx = make_ctx()
    method = Uniform(ctx)

    states, ic_ids = method.reset(torch.arange(5), None)

    assert states.n == 5
    assert ic_ids.tolist() == [-1] * 5
    assert bool(ctx.task.is_valid(states).all())


def test_point_always_same_state(make_ctx: MakeCtx) -> None:
    method = Point(make_ctx(), source="random")

    first, first_ids = method.reset(torch.arange(4), None)
    second, second_ids = method.reset(torch.arange(3), None)

    assert torch.equal(first.qpos[0], second.qpos[0])
    assert bool((first.qpos == first.qpos[0]).all())
    assert bool((second.qvel == first.qvel[0]).all())
    assert torch.equal(first_ids, torch.zeros(4, dtype=torch.long))
    assert torch.equal(second_ids, torch.zeros(3, dtype=torch.long))


def test_point_canonical_is_the_task_canonical_start(make_ctx: MakeCtx) -> None:
    ctx = make_ctx()
    method = Point(ctx)

    states, _ = method.reset(torch.arange(2), None)

    canonical = ctx.task.canonical_start()
    assert torch.equal(states.qpos[1], canonical.qpos[0])


def test_point_rejects_unknown_source(make_ctx: MakeCtx) -> None:
    with pytest.raises(ValueError, match="source"):
        Point(make_ctx(), source="nowhere")  # pyright: ignore[reportArgumentType] # deliberately invalid


@pytest.mark.parametrize("cls", [Uniform, Point])
def test_diagnostics_have_required_keys(make_ctx: MakeCtx, cls: type) -> None:
    method = cls(make_ctx())

    diag = method.diagnostics()

    assert "buffer_size" in diag
    assert diag["buffer_size"] == 0.0


# --- the reset ledger (spec section 6, resets by source) --------------------------------------


def _pool_draw(
    ctx: MethodContext,
) -> Callable[[torch.Tensor], tuple[StartStates, torch.Tensor]]:
    return _rest_draw(ctx)


def test_the_draw_is_given_the_env_ids_it_serves(make_ctx: MakeCtx) -> None:
    ctx = make_ctx(p_task=0.5, num_envs=64)
    served: list[torch.Tensor] = []

    def draw(env_ids: torch.Tensor) -> tuple[StartStates, torch.Tensor]:
        served.append(env_ids.clone())
        return _rest_draw(ctx)(env_ids)

    env_ids = torch.arange(64).flip(0)  # not in row order, so rows and ids differ
    _, ic_ids = mix_task_start(ctx, env_ids, draw)

    (got,) = served
    assert got.tolist() == env_ids[ic_ids == REST_IC_ID].tolist()


def test_a_draw_that_falls_back_moves_its_envs_to_fallback(
    make_ctx: MakeCtx, make_outcomes: MakeOutcomes
) -> None:
    # Task 18's draw calls `ctx.resets.fell_back(env_ids)` for the rows it cannot serve.
    ctx = make_ctx(p_task=0.0, num_envs=4)

    def draw(env_ids: torch.Tensor) -> tuple[StartStates, torch.Tensor]:
        ctx.resets.fell_back(env_ids[:2])
        return _rest_draw(ctx)(env_ids)

    mix_task_start(ctx, torch.arange(4), draw)
    ctx.resets.settle(make_outcomes(env_ids=[0, 1, 2, 3], success=[True] * 4))
    out = ctx.resets.take()

    assert (out["resets/pool"], out["resets/fallback"]) == (2, 2)
    assert (out["episodes/pool_n"], out["episodes/task_n"]) == (2, 2)


def test_the_context_carries_a_ledger(make_ctx: MakeCtx) -> None:
    assert isinstance(make_ctx(num_envs=5).resets, ResetLedger)


def test_logged_task_share_matches_p_task(make_ctx: MakeCtx) -> None:
    # AUDIT section 6, measurements
    ctx = make_ctx(p_task=0.2, num_envs=20_000)
    mix_task_start(ctx, torch.arange(20_000), _pool_draw(ctx))

    # 3 sd of a binomial is 0.0085
    assert abs(ctx.resets.take()["resets/task_share"] - 0.2) < 0.01


def test_mix_task_start_notes_exactly_the_rows_it_sends_to_the_task(
    make_ctx: MakeCtx, make_outcomes: MakeOutcomes
) -> None:
    ctx = make_ctx(p_task=0.5, num_envs=200)

    _, ic_ids = mix_task_start(ctx, torch.arange(200), _pool_draw(ctx))
    # Every env's episode succeeds exactly when it started from the pool.
    from_pool = (ic_ids == REST_IC_ID).tolist()
    ctx.resets.settle(make_outcomes(env_ids=list(range(200)), success=from_pool))
    out = ctx.resets.take()

    n_task = int((ic_ids == -1).sum())
    assert (out["resets/task"], out["resets/pool"], out["resets/fallback"]) == (
        n_task,
        200 - n_task,
        0,
    )
    assert (out["episodes/task_n"], out["episodes/pool_n"]) == (n_task, 200 - n_task)
    assert (out["episodes/task_success"], out["episodes/pool_success"]) == (0.0, 1.0)


@pytest.mark.parametrize("p_task", [0.0, 1.0])
def test_task_share_at_the_ends(make_ctx: MakeCtx, p_task: float) -> None:
    ctx = make_ctx(p_task=p_task, num_envs=1000)
    mix_task_start(ctx, torch.arange(1000), _pool_draw(ctx))

    assert ctx.resets.take()["resets/task_share"] == p_task


def test_uniform_resets_are_task_resets_and_point_resets_are_pool_resets(
    make_ctx: MakeCtx,
) -> None:
    uniform_ctx, point_ctx = make_ctx(num_envs=6), make_ctx(num_envs=6)
    Uniform(uniform_ctx).reset(torch.arange(6), None)
    Point(point_ctx).reset(torch.arange(6), None)

    u, p = uniform_ctx.resets.take(), point_ctx.resets.take()

    assert (u["resets/task"], u["resets/pool"], u["resets/fallback"]) == (6, 0, 0)
    assert (p["resets/task"], p["resets/pool"], p["resets/fallback"]) == (0, 6, 0)
    assert (u["resets/task_share"], p["resets/task_share"]) == (1.0, 0.0)


def _ball(
    make_ctx: MakeCtx, fixed_score: Callable[[int], Any]
) -> tuple[Ball, MethodContext]:
    k = 2
    ctx = make_ctx(num_envs=4 * k, p_task=0.0, score=fixed_score(k))
    return Ball(ctx), ctx


def test_replacing_slots_does_not_reset_the_wasted_share(
    make_ctx: MakeCtx,
    make_outcomes: MakeOutcomes,
    fixed_score: Callable[[int], Any],
) -> None:
    # ball with a FixedScore: 8 successful pool episodes, then replace every slot, then 8
    # failed ones. A per-slot "ever succeeded" bit would forget the first 8 at the
    # replacement; episode counts cannot.
    method, ctx = _ball(make_ctx, fixed_score)
    envs = torch.arange(8)
    method.reset(envs, None)
    wins = make_outcomes(
        env_ids=list(range(8)), ic_ids=[0] * 4 + [1] * 4, success=[True] * 8
    )
    ctx.resets.settle(wins)  # VecEnv settles before it calls the method
    method.reset(envs, wins)
    method.replace(torch.arange(2), ctx.task.sample_start(2, ctx.gen))
    fails = make_outcomes(
        env_ids=list(range(8)), ic_ids=[0] * 4 + [1] * 4, success=[False] * 8
    )
    ctx.resets.settle(fails)
    method.reset(envs, fails)

    assert ctx.resets.pool_success_share() == 0.5
    out = ctx.resets.take()
    assert (out["episodes/pool_n"], out["resets/wasted_share"]) == (16, 0.5)
    assert math.isnan(out["episodes/task_success"])


# --- the diagnostics contract (spec section 6) -------------------------------------------------

METHODS.load("resetsweep.methods")
SCORES.load("resetsweep.scores")


def _build_any(name: str, make_ctx: MakeCtx) -> Any:
    """`name` as the pilot runs it (`PILOT_ARMS`: its settings and score), on 8 envs."""
    arm_kw, score_name, score_kw = PILOT_ARMS[name]
    settings_kw = dict(arm_kw)
    p_task = float(settings_kw.pop("p_task", 0.5))
    num_envs = 8
    score = None
    if score_name is not None:
        ctx = make_ctx(num_envs=num_envs)
        capacity = score_capacity(
            name, task=ctx.task, num_envs=num_envs, method_kw=settings_kw
        )
        score = SCORES.construct(
            score_name, capacity=capacity, device="cpu", **dict(score_kw)
        )
    ctx = make_ctx(num_envs=num_envs, p_task=p_task, score=score)
    return METHODS.construct(name, ctx, **settings_kw)


@pytest.mark.parametrize("name", sorted(METHODS.names()))
def test_no_method_reports_the_removed_keys(name: str, make_ctx: MakeCtx) -> None:
    d = _build_any(name, make_ctx).diagnostics()

    assert "buffer_size" in d
    assert not {"sampling_entropy", "never_succeeded_share"} & d.keys()


def _build_population(
    method: str, make_ctx: MakeCtx, fixed_score: Callable[[int], Any], *, k: int
) -> Any:
    ctx = make_ctx(num_envs=4 * k, p_task=0.0, score=fixed_score(k))
    return METHODS.construct(method, ctx)


@pytest.mark.parametrize("method", ["ball", "genetic", "walk"])
def test_population_methods_report_trusted_share(
    method: str, make_ctx: MakeCtx, fixed_score: Callable[[int], Any]
) -> None:
    # review 1, coverage gap 3
    m = _build_population(method, make_ctx, fixed_score, k=20)
    m._score.trusted[:] = False
    m._score.trusted[:5] = True

    assert m.diagnostics()["trusted_share"] == 0.25
    m._score.trusted[:] = False
    assert m.diagnostics()["trusted_share"] == 0.0


@pytest.mark.parametrize("method", ["ball", "genetic", "walk"])
def test_population_methods_report_no_draw_concentration(
    method: str, make_ctx: MakeCtx, fixed_score: Callable[[int], Any]
) -> None:
    # Their draw is uniform over the population (spec 5.3): the share would be 1 always.
    d = _build_population(method, make_ctx, fixed_score, k=4).diagnostics()

    assert not {"effective_pool_share", "max_draw_prob"} & d.keys()


def test_draw_concentration() -> None:
    assert draw_concentration(torch.full((8,), 1 / 8)) == {
        "effective_pool_share": pytest.approx(1.0),
        "max_draw_prob": pytest.approx(0.125),
    }
    d = draw_concentration(torch.tensor([0.5, 0.25, 0.25, 0.0]))
    # exp(H) = exp(1.5 ln 2) = 2^1.5 = 2.828427; the zero entry adds nothing (0 log 0 = 0)
    assert d["effective_pool_share"] == pytest.approx(2.828427 / 4, abs=1e-5)
    assert d["max_draw_prob"] == pytest.approx(0.5)


@settings(max_examples=50, deadline=None)
@given(n=st.integers(min_value=1, max_value=4096))
def test_draw_concentration_of_a_uniform_draw_is_the_whole_pool(n: int) -> None:
    d = draw_concentration(torch.full((n,), 1.0 / n))

    assert d["effective_pool_share"] == pytest.approx(1.0, rel=1e-5)
    assert d["max_draw_prob"] == pytest.approx(1.0 / n, rel=1e-5)


@settings(max_examples=50, deadline=None)
@given(data=st.data(), n=st.integers(min_value=1, max_value=4096))
def test_draw_concentration_of_a_one_hot_draw_is_one_entry(
    data: st.DataObject, n: int
) -> None:
    probs = torch.zeros(n)
    probs[data.draw(st.integers(min_value=0, max_value=n - 1))] = 1.0

    d = draw_concentration(probs)

    assert d["effective_pool_share"] == pytest.approx(1.0 / n, rel=1e-6)
    assert d["max_draw_prob"] == 1.0


@settings(max_examples=50, deadline=None)
@given(
    weights=st.lists(
        st.floats(min_value=0.0, max_value=1.0), min_size=1, max_size=64
    ).filter(lambda w: sum(w) > 1e-3)
)
def test_draw_concentration_lies_between_one_entry_and_the_whole_pool(
    weights: list[float],
) -> None:
    p = torch.tensor(weights, dtype=torch.float64)
    p = p / p.sum()

    d = draw_concentration(p)

    n = len(weights)
    assert 1.0 / n - 1e-9 <= d["effective_pool_share"] <= 1.0 + 1e-9
    assert d["max_draw_prob"] == pytest.approx(float(p.max()))


@pytest.mark.parametrize(
    "probs",
    [
        torch.tensor([0.5, 0.25]),  # sums to 0.75
        torch.tensor([0.5, float("nan"), 0.5]),
        torch.tensor([float("inf"), 0.0]),
        torch.tensor([1.5, -0.5]),  # sums to 1, but one entry is negative
        torch.zeros(0),
        torch.full((2, 2), 0.25),  # not one-dimensional
    ],
)
def test_draw_concentration_rejects_what_is_not_a_distribution(
    probs: torch.Tensor,
) -> None:
    with pytest.raises(ValueError, match="draw_concentration"):
        draw_concentration(probs)
