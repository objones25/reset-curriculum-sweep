"""Inertness (spec 5.8, defect 13): for every method that takes a score, an informative score
must change what the method draws or replaces, and a different score must change it
differently. The audit found arms whose score changed nothing, so they trained like PPO.

Each test here was checked against a mutant that makes its method inert (see the task 20
report): a `buffer_scored` draw that ignores the score, a population that replaces at random
despite an informative score, `own_success` weights that ignore the steps, and a
`visited_count` draw that ignores the counts.

**Mirrored scores (population methods).** Let K slots carry `lp` and let `sigma(i) = K - 1 -
i`, so the flipped score `lp.flip(0)` gives slot `sigma(i)` the value slot `i` had. A score
plan depends on the score only through the order of the trusted slots, so it must commute
with the reflection: the set replaced under the flipped score is exactly `sigma` of the set
replaced under the original. The tolerance is zero: an informative score runs the score plan
only, with no exploratory share (`_population._due_plan`). The sets may overlap (`ball`
replaces 16 of 20 slots under both), so "the two sets do not overlap" would be the wrong
test; the reflection is the right one.
"""

import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
from outcomes_factory import MakeOutcomes
from torch import Tensor

from resetsweep.methods._population import (
    EXPLORE_FRAC,
    PLAN_EVERY_EPISODES_DEFAULT,
    PopulationMixin,
)
from resetsweep.methods.base import METHODS, MethodContext, draw_concentration
from resetsweep.methods.buffer_scored import BufferScored
from resetsweep.methods.own_success import OwnSuccess, table_capacity
from resetsweep.methods.visited_count import VisitedCount
from resetsweep.scores.steps_to_reward import StepsToReward
from resetsweep.scores.visit_count import VisitCount
from resetsweep.types import Outcomes, RolloutStats

MakeCtx = Callable[..., MethodContext]
MakeScore = Callable[[int], Any]  # conftest.FixedScore

N_DRAWS = 4000


def _stats(capacity: int) -> RolloutStats:
    """One task-start cell: `update` needs rollout data; no score reads this cell."""
    ids = torch.full((1, 1), -1)
    return RolloutStats(
        ic_ids=ids,
        adv=torch.zeros(ids.shape),
        returns=torch.zeros(ids.shape),
        values=torch.zeros(ids.shape),
        start_obs=torch.zeros(capacity, 3),
        critic=lambda obs: obs[:, 0],
        start_features=torch.zeros(capacity, 3),
        ic_versions=torch.full((1, 1), -1),
    )


def _draw_counts(method: Any, n_slots: int) -> Tensor:
    """How often each slot is drawn over `N_DRAWS` resets of all envs at once, round after
    round (`p_task = 0`: every row draws). The draw sees no outcomes."""
    envs = torch.arange(method.ctx.num_envs)
    counts = torch.zeros(n_slots, dtype=torch.long)
    for _ in range(N_DRAWS // envs.numel()):
        _, ids = method.reset(envs, None)
        assert bool((ids >= 0).all())
        counts += torch.bincount(ids, minlength=n_slots)
    return counts


# --- buffer_scored ---------------------------------------------------------------------------


def _filled_buffer(make_ctx: MakeCtx, fixed_score: MakeScore) -> BufferScored:
    """16 filled IC slots, promoted from a 16-state ring at update 0."""
    ctx = make_ctx(num_envs=16, p_task=0.0, score=fixed_score(16))
    m = BufferScored(ctx, capacity=16, ic_capacity=16)
    m.offer_visited(
        torch.arange(16),
        torch.linspace(-1.0, 1.0, 16).unsqueeze(1),
        torch.zeros(16, 1),
        torch.zeros(16, 0),
        torch.ones(16, dtype=torch.long),
    )
    m.update(0, _stats(16))
    assert m.diagnostics()["buffer_size"] == 16.0
    return m


def _trust_all(m: BufferScored, *, lp: Tensor) -> None:
    """Every slot trusted by the score and measured `min_count` times, holding `lp`."""
    score = m._score
    score.lp = lp.clone()  # pyright: ignore[reportAttributeAccessIssue] # FixedScore
    score.trusted[:] = True  # pyright: ignore[reportAttributeAccessIssue] # FixedScore
    m._count[:16] = m._min_count  # pyright: ignore[reportPrivateUsage] # the method's own trust


def test_buffer_scored_draws_follow_an_informative_score(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    m = _filled_buffer(make_ctx, fixed_score)
    _trust_all(m, lp=torch.arange(16.0))
    p = m.slot_probs()
    assert int(p.argmax()) == 15 and p.max() / p.min() > 2

    _trust_all(m, lp=torch.zeros(16))
    q = m.slot_probs()
    assert q.max() / q.min() < 1.5  # flat: near uniform


def test_buffer_scored_resets_draw_where_the_score_points(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    m = _filled_buffer(make_ctx, fixed_score)
    _trust_all(m, lp=torch.arange(16.0))

    counts = _draw_counts(m, 16)

    # P(15) is about 0.23 and P(0) about 0.03 (rank 1 / H(16) mixed with 30% staleness)
    assert int(counts.argmax()) == 15
    assert counts[15] > 3 * counts[0]


def test_buffer_scored_two_scores_give_two_distributions(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    m = _filled_buffer(make_ctx, fixed_score)
    _trust_all(m, lp=torch.arange(16.0))
    a = m.slot_probs().clone()

    _trust_all(m, lp=torch.arange(16.0).flip(0))

    assert not torch.allclose(a, m.slot_probs())
    assert torch.allclose(
        a.flip(0), m.slot_probs()
    )  # the mirrored score, mirrored draw


# --- ball, genetic, walk ---------------------------------------------------------------------

K = 20


def _replaced(
    method: str,
    make_ctx: MakeCtx,
    fixed_score: MakeScore,
    make_outcomes: MakeOutcomes,
    *,
    lp: Tensor,
) -> set[int]:
    """The slots one due plan replaces, for a population of `K` slots that all hold one
    fresh outcome (so the exploratory path, too, has every slot to choose from) and the
    score `lp`, every slot trusted. Same seed for every call."""
    torch.manual_seed(0)
    score = fixed_score(K)
    score.lp = lp.clone()
    ctx = make_ctx(num_envs=4 * K, p_task=0.0, score=score, seed=0)
    m: PopulationMixin = METHODS.construct(method, ctx)  # pyright: ignore[reportAssignmentType] # registry returns object
    envs = list(range(4 * K))
    m.reset(torch.arange(4 * K), None)
    done = make_outcomes(
        env_ids=envs, ic_ids=[e // 4 for e in envs], success=[False] * len(envs)
    )
    m.reset(torch.arange(4 * K), done)
    ctx.counter.add_train(
        math.ceil(PLAN_EVERY_EPISODES_DEFAULT * ctx.task.max_steps) * ctx.num_envs
    )
    before = len(score.forgotten)
    m.update(1, _stats(K))
    assert len(score.forgotten) == before + 1, "no plan ran"
    return set(score.forgotten[-1])


def _mirror(slots: set[int]) -> set[int]:
    return {K - 1 - i for i in slots}


@pytest.mark.parametrize("method", ["ball", "genetic", "walk"])
def test_population_replaces_the_low_scores_and_two_scores_replace_different_slots(
    method: str,
    make_ctx: MakeCtx,
    fixed_score: MakeScore,
    make_outcomes: MakeOutcomes,
) -> None:
    lp = torch.arange(float(K))
    up = _replaced(method, make_ctx, fixed_score, make_outcomes, lp=lp)
    down = _replaced(method, make_ctx, fixed_score, make_outcomes, lp=lp.flip(0))

    assert up and down and up != down
    assert down == _mirror(up)  # module docstring: the mirrored score, mirrored set
    kept = set(range(K)) - up
    assert max(float(lp[i]) for i in up) < min(float(lp[i]) for i in kept)


@pytest.mark.parametrize("method", ["ball", "genetic", "walk"])
def test_population_with_a_flat_score_replaces_only_the_exploratory_share(
    method: str,
    make_ctx: MakeCtx,
    fixed_score: MakeScore,
    make_outcomes: MakeOutcomes,
) -> None:
    informative = _replaced(
        method, make_ctx, fixed_score, make_outcomes, lp=torch.arange(float(K))
    )
    flat = _replaced(method, make_ctx, fixed_score, make_outcomes, lp=torch.zeros(K))

    assert len(flat) == math.ceil(EXPLORE_FRAC * K)
    assert flat != informative


# --- own_success -----------------------------------------------------------------------------


def _success_at(env: int, first_success_step: int) -> Outcomes:
    return Outcomes(
        env_ids=torch.tensor([env]),
        ic_ids=torch.tensor([-1]),
        ret=torch.ones(1),
        success=torch.tensor([True]),
        ep_len=torch.tensor([first_success_step]),
        reached_reward=torch.tensor([True]),
        first_reward_step=torch.tensor([first_success_step]),
        first_success_step=torch.tensor([first_success_step]),
        full=torch.ones(1, dtype=torch.bool),
        start_step=torch.zeros(1, dtype=torch.long),
    )


def _own_success_with_one_trajectory(
    make_ctx: MakeCtx, *, steps_to_success: list[int], scored: bool = True
) -> OwnSuccess:
    """One stored trajectory whose states lie `steps_to_success` steps before its success."""
    first = max(steps_to_success) + 10
    ctx = make_ctx(num_envs=2, p_task=0.0)
    score = None
    if scored:
        capacity = table_capacity(ctx.task, max_trajectories=1)
        score = StepsToReward(capacity=capacity, device="cpu")
    ctx = make_ctx(num_envs=2, p_task=0.0, score=score)
    m = OwnSuccess(ctx, max_trajectories=1)
    for i, steps in enumerate(steps_to_success):
        m.offer_visited(
            torch.tensor([0]),
            torch.tensor([[0.01 * (i + 1)]]),
            torch.zeros(1, 1),
            torch.zeros(1, 0),
            torch.tensor([first - steps]),
        )
    m.reset(torch.tensor([0]), _success_at(0, first))
    assert m.diagnostics()["buffer_size"] == float(len(steps_to_success))
    return m


def test_own_success_with_steps_to_reward_prefers_states_near_the_success(
    make_ctx: MakeCtx,
) -> None:
    m = _own_success_with_one_trajectory(make_ctx, steps_to_success=[30, 20, 10])
    w = m._weights(m._candidates())  # pyright: ignore[reportPrivateUsage] # the draw's weights

    assert (
        w[2] > w[1] > w[0] and w[2] < 0.9
    )  # ordered, and not collapsed onto one state


def test_own_success_resets_draw_near_the_success_and_differ_from_unscored(
    make_ctx: MakeCtx,
) -> None:
    scored = _own_success_with_one_trajectory(make_ctx, steps_to_success=[30, 20, 10])
    plain = _own_success_with_one_trajectory(
        make_ctx, steps_to_success=[30, 20, 10], scored=False
    )

    near = _draw_counts(scored, 3)
    even = _draw_counts(plain, 3)

    # scored: weights 1/3 : 1/2 : 1 of 11/6, so P(slot 2) = 6/11 = 0.55; unscored: 1/3 each
    assert near[2] > near[1] > near[0]
    assert near[2] > 1.4 * even[2]


# --- visited_count ---------------------------------------------------------------------------


def _visited_count(make_ctx: MakeCtx, n: int) -> tuple[VisitedCount, VisitCount]:
    score = VisitCount(capacity=n, device="cpu")
    ctx = make_ctx(num_envs=n, p_task=0.0, score=score)
    return VisitedCount(ctx, capacity=n, ic_capacity=n), score


def _offer_and_fill(m: VisitedCount, qpos: Tensor) -> None:
    n = qpos.shape[0]
    m.offer_visited(
        torch.arange(n),
        qpos,
        torch.zeros(n, 1),
        torch.zeros(n, 0),
        torch.ones(n, dtype=torch.long),
    )
    m.update(0, _stats(n))


def test_visited_count_draws_less_from_visited_slots(make_ctx: MakeCtx) -> None:
    m, score = _visited_count(make_ctx, 3)
    _offer_and_fill(m, torch.tensor([[0.1], [0.2], [0.3]]))

    score.set_counts(torch.arange(3), torch.tensor([0, 9, 99]))
    p = m.slot_probs()
    score.set_counts(torch.arange(3), torch.tensor([99, 9, 0]))
    q = m.slot_probs()

    assert p[0] > p[1] > p[2]  # lp = 1 / sqrt(count + 1): 1, 0.32, 0.1
    assert q[2] > q[1] > q[0]
    assert torch.allclose(p, q.flip(0))


def test_visited_count_resets_draw_the_isolated_state_most(make_ctx: MakeCtx) -> None:
    # 11 states in one cluster and 1 far from it: the cluster states count 8 to 11 ring
    # neighbours (fewer at the cluster's ends), the isolated one only itself.
    m, _ = _visited_count(make_ctx, 12)
    qpos = torch.cat([0.01 * torch.arange(11.0), torch.tensor([2.5])]).unsqueeze(1)
    _offer_and_fill(m, qpos)
    isolated = int((m.ic_states().qpos[:, 0] > 2.0).nonzero()[0, 0])

    counts = _draw_counts(m, 12)

    # P(isolated) = 0.17; each cluster state 0.071 to 0.082
    others = torch.cat([counts[:isolated], counts[isolated + 1 :]])
    assert int(counts.argmax()) == isolated
    assert counts[isolated] > 1.8 * others.float().mean()


# --- what the scored draws report (spec section 6) -------------------------------------------


def test_buffer_scored_reports_the_concentration_and_trust_of_its_draw(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    m = _filled_buffer(make_ctx, fixed_score)
    _trust_all(m, lp=torch.arange(16.0))

    d = m.diagnostics()
    expected = draw_concentration(m.slot_probs())
    m._score.trusted[:4] = False  # pyright: ignore[reportAttributeAccessIssue] # FixedScore

    assert d["effective_pool_share"] == pytest.approx(expected["effective_pool_share"])
    assert d["max_draw_prob"] == pytest.approx(expected["max_draw_prob"])
    assert d["effective_pool_share"] < 0.9 and d["trusted_share"] == 1.0
    assert m.diagnostics()["trusted_share"] == 0.75


def test_visited_count_reports_the_concentration_of_the_table_it_draws_from(
    make_ctx: MakeCtx,
) -> None:
    m, _ = _visited_count(make_ctx, 12)
    qpos = torch.cat([0.01 * torch.arange(11.0), torch.tensor([2.5])]).unsqueeze(1)
    _offer_and_fill(m, qpos)

    d = m.diagnostics()
    expected = draw_concentration(m.slot_probs())  # the table was just rebuilt from it

    assert d["max_draw_prob"] == pytest.approx(expected["max_draw_prob"])
    assert d["max_draw_prob"] > 0.15  # the isolated state, 1 / sqrt(2) of the weight
    assert d["effective_pool_share"] == pytest.approx(expected["effective_pool_share"])
    assert d["trusted_share"] == 1.0  # a count is always defined


def test_an_empty_pool_reports_no_concentration(
    make_ctx: MakeCtx, fixed_score: MakeScore
) -> None:
    ctx = make_ctx(num_envs=4, p_task=0.0, score=fixed_score(4))
    d = BufferScored(ctx, capacity=4, ic_capacity=4).diagnostics()

    assert d["buffer_size"] == 0.0
    assert all(
        math.isnan(d[k])
        for k in ("effective_pool_share", "max_draw_prob", "trusted_share")
    )
