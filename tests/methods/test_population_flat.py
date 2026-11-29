"""Spec 5.3: one behaviour for every population method (`ball`, `genetic`, `walk`) when the
score is flat or untrusted, plans on an episode interval, and plan counts by reason."""

import dataclasses
import math
from collections.abc import Callable, Iterable
from typing import Any

import pytest
import torch
from torch import Tensor

from resetsweep.methods._population import (
    EXPLORE_FRAC,
    PLAN_EVERY_EPISODES_DEFAULT,
    PopulationMixin,
)
from resetsweep.methods.base import MethodContext
from resetsweep.methods.proposal import Ball, Genetic
from resetsweep.methods.walk import Walk
from resetsweep.types import Outcomes, RolloutStats, StartStates

MakeCtx = Callable[..., MethodContext]

_K = 20
_R = 4
_CLASSES: dict[str, type[Ball] | type[Genetic] | type[Walk]] = {
    "ball": Ball,
    "genetic": Genetic,
    "walk": Walk,
}
METHOD_NAMES = tuple(_CLASSES)

# pendulum start_box: angle in [-pi, pi], speed in [-8, 8]
_SPAN = torch.tensor([2 * math.pi, 16.0])
_LOW = torch.tensor([-math.pi, -8.0])


@pytest.fixture
def make_ctx(make_ctx: MakeCtx, fixed_score: Callable[[int], Any]) -> MakeCtx:
    """The conftest factory with a K-slot `conftest.FixedScore` (trusts every slot, lp 0)."""

    def factory(**kw: Any) -> MethodContext:
        kw.setdefault("score", fixed_score(_K))
        return make_ctx(**kw)

    return factory


@pytest.fixture(params=METHOD_NAMES)
def method(request: pytest.FixtureRequest) -> str:
    return request.param


def _make(
    method: str,
    make_ctx: MakeCtx,
    *,
    seed: int = 0,
    real_walk: bool = False,
    **settings: object,
) -> Any:
    """A `method` on K = 20 slots (80 envs, R = 4, p_task 0) over a `FixedScore` that trusts
    every slot at lp 0. Unless `real_walk`, `walk`'s simulator walk is replaced by a cheap
    seeded fake (`_fake_walk`): these tests are about which slots a plan replaces, not
    about the walk, which `test_walk_explores_with_a_walk_from_a_measured_parent` runs."""
    ctx = make_ctx(num_envs=_R * _K, p_task=0.0, seed=seed)
    if method == "walk" and not real_walk:
        object.__setattr__(ctx.rollouts, "random_walk", _fake_walk(ctx.gen))
    return _CLASSES[method](ctx, R=_R, **settings)  # pyright: ignore[reportArgumentType] # typed settings passed through


def _fake_walk(gen: torch.Generator) -> Callable[[StartStates, int, int], StartStates]:
    """Each start nudged by a small `gen` draw, so children still depend on the seed."""

    def walk(starts: StartStates, steps: int, action_hold: int) -> StartStates:
        del steps, action_hold
        noise = 0.01 * torch.randn(starts.qpos.shape, generator=gen)
        return StartStates(
            starts.qpos + noise, starts.qvel.clone(), starts.extra.clone()
        )

    return walk


def _outcomes(env_ids: Tensor, ic_ids: Tensor) -> Outcomes:
    n = env_ids.numel()
    return Outcomes(
        env_ids=env_ids,
        ic_ids=ic_ids,
        ret=torch.zeros(n),
        success=torch.zeros(n, dtype=torch.bool),
        ep_len=torch.full((n,), 10),
        reached_reward=torch.zeros(n, dtype=torch.bool),
        first_reward_step=torch.full((n,), -1),
        first_success_step=torch.full((n,), -1),
        full=torch.ones(n, dtype=torch.bool),
        start_step=torch.zeros(n, dtype=torch.long),
    )


def _measure(m: PopulationMixin, slots: Iterable[int]) -> None:
    """One fresh full outcome for each of `slots`, through `reset`: the env reporting for a
    slot (its first env, `R * slot`) is marked as having started on the slot's current
    version, as a reset onto it would have recorded."""
    ids = torch.tensor(list(slots), dtype=torch.long)
    envs = ids * _R
    m._versions.start(envs, ids)  # pyright: ignore[reportPrivateUsage] # episodes started on `slots`
    m.reset(envs, _outcomes(envs, ids))


def _stats(m: PopulationMixin) -> RolloutStats:
    """Rollout data with one task-start cell, which no score reads."""
    ids = torch.full((1, 1), -1)
    return RolloutStats(
        ic_ids=ids,
        adv=torch.zeros(ids.shape),
        returns=torch.zeros(ids.shape),
        values=torch.zeros(ids.shape),
        start_obs=torch.zeros(m._k, 3),  # pyright: ignore[reportPrivateUsage] # K rows
        critic=lambda obs: obs[:, 0],
        start_features=torch.zeros(m._k, 3),  # pyright: ignore[reportPrivateUsage] # K rows
        ic_versions=torch.full((1, 1), -1),
    )


def _advance(ctx: MethodContext, episodes: float) -> None:
    """Count `episodes` episode lengths of vector steps as training steps."""
    ctx.counter.add_train(int(episodes * ctx.task.max_steps) * ctx.num_envs)


def _advance_vsteps(ctx: MethodContext, vsteps: int) -> None:
    ctx.counter.add_train(vsteps * ctx.num_envs)


def _changed(m: PopulationMixin, before: Tensor) -> list[int]:
    return (m._versions.slot != before).nonzero().flatten().tolist()  # pyright: ignore[reportPrivateUsage] # slot versions


def _plan_counts(m: PopulationMixin) -> dict[str, float]:
    d = m.diagnostics()
    return {k: v for k, v in d.items() if k.startswith("plans_")}


def _replaced_under_flat(name: str, make_ctx: MakeCtx) -> int:
    m = _make(name, make_ctx)
    m._score.lp[:] = 0.3
    _measure(m, range(_K))
    _advance(m.ctx, 2.0)
    v = m._versions.slot.clone()
    m.update(1, _stats(m))
    return len(_changed(m, v))


def test_constants_are_the_spec_values() -> None:
    assert (PLAN_EVERY_EPISODES_DEFAULT, EXPLORE_FRAC) == (2.0, 0.1)


# The brief's tests (task 15, step 1) ---------------------------------------------------------


def test_flat_score_replaces_a_tenth_of_the_measured_slots(
    method: str, make_ctx: MakeCtx
) -> None:
    m = _make(method, make_ctx)
    m._score.lp[:] = 0.3
    _measure(m, range(20))
    _advance(m.ctx, 2.0)
    v = m._versions.slot.clone()
    m.update(1, _stats(m))
    d = m.diagnostics()
    assert int((m._versions.slot != v).sum()) == 2 and (
        d["plans_explore"],
        d["plans_explore_flat"],
        d["plans_explore_untrusted"],
    ) == (1, 1, 0)


def test_untrusted_score_does_the_same(method: str, make_ctx: MakeCtx) -> None:
    m = _make(method, make_ctx)
    m._score.trusted[:] = False
    _measure(m, range(20))
    _advance(m.ctx, 2.0)
    v = m._versions.slot.clone()
    m.update(1, _stats(m))
    d = m.diagnostics()
    assert int((m._versions.slot != v).sum()) == 2 and (
        d["plans_explore"],
        d["plans_explore_untrusted"],
        d["plans_explore_flat"],
    ) == (1, 1, 0)


def test_only_measured_slots_are_replaced(method: str, make_ctx: MakeCtx) -> None:
    m = _make(method, make_ctx)
    m._score.lp[:] = 0.3
    _measure(m, range(10))
    _advance(m.ctx, 2.0)
    v = m._versions.slot.clone()
    m.update(1, _stats(m))
    changed = (m._versions.slot != v).nonzero().flatten().tolist()
    assert len(changed) == 1 and changed[0] < 10


def test_nothing_measured_skips_the_plan(method: str, make_ctx: MakeCtx) -> None:
    m = _make(method, make_ctx)
    m._score.lp[:] = 0.3
    _advance(m.ctx, 2.0)
    m.update(1, _stats(m))
    d = m.diagnostics()
    assert (
        d["plans_skipped"],
        d["plans_skipped_too_few_measured"],
        d["plans_skipped_score_plan_empty"],
        d["replaced_total"],
    ) == (1, 1, 0, 0)


def test_an_empty_score_plan_is_counted_with_its_reason(
    method: str, make_ctx: MakeCtx, monkeypatch: pytest.MonkeyPatch
) -> None:  # review 1 coverage gap 2
    m = _make(method, make_ctx)
    m._score.lp[:] = torch.arange(20.0)
    _measure(m, range(20))
    _advance(m.ctx, 2.0)
    monkeypatch.setattr(m, "_plan", lambda: None)
    m.update(1, _stats(m))
    d = m.diagnostics()
    assert (
        d["plans_score"],
        d["plans_skipped"],
        d["plans_skipped_score_plan_empty"],
        d["plans_explore"],
    ) == (0, 1, 1, 0)


def test_every_plan_interval_is_counted_once(method: str, make_ctx: MakeCtx) -> None:
    m = _make(method, make_ctx)
    m._score.lp[:] = 0.3
    _measure(m, range(20))
    for it in range(1, 6):
        _advance(m.ctx, 2.0)
        m.update(it, _stats(m))
    d = m.diagnostics()
    assert d["plans_score"] + d["plans_explore"] + d["plans_skipped"] == 5


def test_exploration_targets_are_not_chosen_by_slot_id(
    method: str, make_ctx: MakeCtx
) -> None:
    hit: set[int] = set()
    for seed in range(40):
        m = _make(method, make_ctx, seed=seed)
        m._score.lp[:] = 0.3
        _measure(m, range(20))
        _advance(m.ctx, 2.0)
        v = m._versions.slot.clone()
        m.update(1, _stats(m))
        hit |= set((m._versions.slot != v).nonzero().flatten().tolist())
    assert len(hit) >= 15  # 80 draws over 20 slots


def test_informative_score_runs_the_score_plan(method: str, make_ctx: MakeCtx) -> None:
    m = _make(method, make_ctx)
    m._score.lp[:] = torch.arange(20.0)
    _measure(m, range(20))
    _advance(m.ctx, 2.0)
    v = m._versions.slot.clone()
    m.update(1, _stats(m))
    changed = set((m._versions.slot != v).nonzero().flatten().tolist())
    assert changed == (
        set(range(4)) if method == "genetic" else set(range(16))
    )  # bottom 20%; bottom 80%
    assert m.diagnostics()["plans_score"] == 1


def test_no_plan_before_two_episode_lengths_and_none_at_iteration_zero(
    method: str, make_ctx: MakeCtx
) -> None:
    m = _make(method, make_ctx)
    m._score.lp[:] = torch.arange(20.0)
    _measure(m, range(20))
    m.update(0, _stats(m))
    _advance(m.ctx, 1.9)
    m.update(1, _stats(m))
    assert m.diagnostics()["replaced_total"] == 0


def test_the_three_methods_replace_the_same_number_under_a_flat_score(
    make_ctx: MakeCtx,
) -> None:
    assert (
        len(
            {
                _replaced_under_flat(name, make_ctx)
                for name in ("ball", "genetic", "walk")
            }
        )
        == 1
    )


# Controller rulings: the interval clock and its mark -------------------------------------------


@pytest.mark.parametrize(
    ("episodes", "vsteps"), [(0.1, 10), (0.2, 20), (1.1, 110), (2.2, 220)]
)
def test_the_interval_is_the_decimal_episode_count_in_vector_steps(
    method: str, make_ctx: MakeCtx, episodes: float, vsteps: int
) -> None:
    # pendulum max_steps = 100; Fraction(0.1) * 100 (the binary float) would round up to 11.
    m = _make(method, make_ctx, plan_every_episodes=episodes)
    m._score.lp[:] = 0.3
    _measure(m, range(_K))
    v = m._versions.slot.clone()

    _advance_vsteps(m.ctx, vsteps - 1)
    m.update(1, _stats(m))
    early = _changed(m, v)
    _advance_vsteps(m.ctx, 1)
    m.update(2, _stats(m))

    assert early == []
    assert len(_changed(m, v)) == 2


def test_a_plan_that_changes_nothing_does_not_restart_the_interval(
    method: str, make_ctx: MakeCtx
) -> None:
    # Ruling: the mark moves only when a plan changes the population; a skipped plan retries
    # at the next update. Mutants: "the mark moves on every attempt" fails `first`; "the
    # first plan does not set the mark" fails `within`.
    m = _make(method, make_ctx)
    m._score.lp[:] = 0.3
    _advance(m.ctx, 2.0)
    v = m._versions.slot.clone()
    m.update(1, _stats(m))  # due, but nothing measured: skipped
    dry = _changed(m, v)
    _measure(m, range(_K))

    m.update(2, _stats(m))  # no time passed: still due
    first = _changed(m, v)
    v = m._versions.slot.clone()
    _advance(m.ctx, 1.9)
    m.update(3, _stats(m))
    within = _changed(m, v)
    _advance(m.ctx, 0.2)
    m.update(4, _stats(m))

    assert dry == []
    assert len(first) == 2
    assert within == []
    assert len(_changed(m, v)) == 2
    assert _plan_counts(m)["plans_skipped_too_few_measured"] == 1
    assert _plan_counts(m)["plans_explore_flat"] == 2


def test_an_empty_score_plan_also_retries_at_the_next_update(
    method: str, make_ctx: MakeCtx, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = _make(method, make_ctx)
    m._score.lp[:] = torch.arange(20.0)
    _measure(m, range(_K))
    _advance(m.ctx, 2.0)
    real_plan = m._plan
    monkeypatch.setattr(m, "_plan", lambda: None)
    m.update(1, _stats(m))
    monkeypatch.setattr(m, "_plan", real_plan)
    v = m._versions.slot.clone()

    m.update(2, _stats(m))  # no time passed: still due

    assert len(_changed(m, v)) > 0
    assert (
        _plan_counts(m)["plans_skipped_score_plan_empty"],
        _plan_counts(m)["plans_score"],
    ) == (1, 1)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan])
def test_plan_every_episodes_must_be_positive_and_finite(
    method: str, make_ctx: MakeCtx, bad: float
) -> None:
    with pytest.raises(ValueError, match="plan_every_episodes"):
        _make(method, make_ctx, plan_every_episodes=bad)


def test_update_every_is_no_longer_accepted(method: str, make_ctx: MakeCtx) -> None:
    with pytest.raises(TypeError, match="update_every"):
        _make(method, make_ctx, update_every=1)


# Plan counts: every counted plan lands in exactly one bucket ------------------------------


def test_plan_counts_over_a_run_with_every_reason(
    method: str, make_ctx: MakeCtx, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = _make(method, make_ctx)
    score = m._score
    real_plan = m._plan

    def attempt(it: int) -> None:
        _advance(m.ctx, 2.0)
        m.update(it, _stats(m))

    score.lp[:] = 0.3
    attempt(1)  # nothing measured: skipped, too_few_measured
    _measure(m, range(_K))
    attempt(2)  # flat: explore_flat
    score.trusted[:] = False
    score.trusted[3] = True
    attempt(3)  # one trusted slot: explore_untrusted
    score.trusted[:] = True
    score.lp[:] = torch.arange(20.0)
    attempt(4)  # informative: score
    monkeypatch.setattr(m, "_plan", lambda: None)
    attempt(5)  # informative, empty plan: skipped, score_plan_empty
    monkeypatch.setattr(m, "_plan", real_plan)
    _advance(m.ctx, 1.0)
    m.update(6, _stats(m))  # due: the skip left the mark at attempt 4, 3 episodes back
    _advance(m.ctx, 0.5)
    m.update(7, _stats(m))  # within the interval of attempt 6's score plan: no attempt

    assert _plan_counts(m) == {
        "plans_score": 2.0,
        "plans_explore": 2.0,
        "plans_explore_untrusted": 1.0,
        "plans_explore_flat": 1.0,
        "plans_skipped": 2.0,
        "plans_skipped_too_few_measured": 1.0,
        "plans_skipped_score_plan_empty": 1.0,
    }


def test_two_measured_slots_are_enough_to_explore(
    method: str, make_ctx: MakeCtx
) -> None:
    m = _make(method, make_ctx)
    m._score.lp[:] = 0.3
    _measure(m, [5])
    _advance(m.ctx, 2.0)
    m.update(1, _stats(m))
    _measure(m, [11])
    v = m._versions.slot.clone()
    m.update(2, _stats(m))  # still due: the first attempt was skipped

    changed = _changed(m, v)
    assert len(changed) == 1 and changed[0] in (5, 11)
    assert (
        _plan_counts(m)["plans_skipped_too_few_measured"],
        _plan_counts(m)["plans_explore_flat"],
    ) == (1, 1)


def test_a_replaced_slot_is_unmeasured_until_its_next_outcome(
    method: str, make_ctx: MakeCtx
) -> None:
    # 2 measured slots, one replaced: one measured slot is left, too few to explore.
    m = _make(method, make_ctx)
    m._score.lp[:] = 0.3
    _measure(m, [2, 9])
    _advance(m.ctx, 2.0)
    m.update(1, _stats(m))
    _advance(m.ctx, 2.0)
    m.update(2, _stats(m))

    assert (
        _plan_counts(m)["plans_explore_flat"],
        _plan_counts(m)["plans_skipped_too_few_measured"],
    ) == (1, 1)


# Determinism: children depend only on ctx.gen and stable ids ------------------------------------


def _explored_table(method: str, make_ctx: MakeCtx, seed: int) -> StartStates:
    """The table after one exploratory plan, from the same starting table for every seed."""
    m = _make(method, make_ctx, seed=seed)
    _spread_table(m)
    m._score.lp[:] = 0.3
    _measure(m, range(_K))
    _advance(m.ctx, 2.0)
    m.update(1, _stats(m))
    return m.ic_states()


def test_same_seed_gives_the_same_exploratory_children(
    method: str, make_ctx: MakeCtx
) -> None:
    torch.manual_seed(1)
    a = _explored_table(method, make_ctx, seed=3)
    torch.manual_seed(2)  # the global generator must not matter
    b = _explored_table(method, make_ctx, seed=3)

    assert torch.equal(a.qpos, b.qpos) and torch.equal(a.qvel, b.qvel)


def test_different_seeds_give_different_exploratory_children(
    method: str, make_ctx: MakeCtx
) -> None:
    a = _explored_table(method, make_ctx, seed=3)
    b = _explored_table(method, make_ctx, seed=4)

    assert not torch.equal(a.qpos, b.qpos)


# Each method's exploratory child is its own proposal at the widest setting ---------------------


def _unit(states: StartStates) -> Tensor:
    return (torch.cat([states.qpos, states.qvel], dim=1) - _LOW) / _SPAN


def _spread_table(m: PopulationMixin) -> None:
    """Put the 20 slots on a 4 x 5 grid well inside the box, far apart in unit coords."""
    angle = torch.linspace(-2.0, 2.0, 5).repeat(4)
    speed = torch.linspace(-5.0, 5.0, 4).repeat_interleave(5)
    m.replace(
        torch.arange(_K),
        StartStates(angle.unsqueeze(1), speed.unsqueeze(1), torch.zeros(_K, 0)),
    )


def _explore_once(m: PopulationMixin) -> tuple[Tensor, StartStates, StartStates]:
    """Measure every slot, run one exploratory plan; `(targets, before, after)` tables."""
    m._score.lp[:] = 0.3  # pyright: ignore[reportAttributeAccessIssue] # FixedScore
    _measure(m, range(_K))
    before = m.ic_states()
    v = m._versions.slot.clone()  # pyright: ignore[reportPrivateUsage] # slot versions
    _advance(m.ctx, 2.0)
    m.update(1, _stats(m))
    return torch.tensor(_changed(m, v)), before, m.ic_states()


def test_ball_explores_uniformly_in_the_widest_ball(make_ctx: MakeCtx) -> None:
    m = _make("ball", make_ctx, r_min=0.001, r_max=0.02)
    _spread_table(m)
    targets, before, after = _explore_once(m)

    others = torch.tensor([s for s in range(_K) if s not in targets.tolist()])
    distance = torch.cdist(_unit(after.index(targets)), _unit(before.index(others)))
    nearest = distance.min(dim=1).values
    assert bool((nearest <= 0.02 + 1e-6).all())
    # at r_min every child would lie within 0.001; uniform in the r_max ball, P(<= 0.001)
    # is (0.001 / 0.02)^2 = 0.0025 per child
    assert float(nearest.max()) > 0.001


def test_genetic_explores_at_sigma_max_keeping_the_most_novel(
    make_ctx: MakeCtx, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = _make("genetic", make_ctx, sigma_min=1e-4, sigma_max=0.01, n_candidates=3)
    _spread_table(m)
    seen: list[tuple[Tensor, Tensor]] = []
    real = m._mutate

    def spy(
        parents: Tensor, sigma: Tensor, novel: Tensor, population: Tensor
    ) -> StartStates:
        seen.append((sigma.clone(), novel.clone()))
        return real(parents, sigma, novel, population)

    monkeypatch.setattr(m, "_mutate", spy)
    targets, before, after = _explore_once(m)

    others = torch.tensor([s for s in range(_K) if s not in targets.tolist()])
    distance = torch.cdist(_unit(after.index(targets)), _unit(before.index(others)))
    assert bool((distance.min(dim=1).values < 0.1).all())  # 10 sigma_max in 2-D
    sigma, novel = seen[0]
    assert sigma.tolist() == pytest.approx([0.01] * targets.numel())
    assert novel.tolist() == [True] * targets.numel()


def test_walk_explores_with_a_walk_from_a_measured_parent(
    make_ctx: MakeCtx, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = _make("walk", make_ctx, real_walk=True, walk_steps=6, action_hold=3)
    _spread_table(m)
    walked: list[tuple[StartStates, StartStates]] = []
    real = m.ctx.rollouts.random_walk

    def spy(starts: StartStates, steps: int, action_hold: int) -> StartStates:
        out = real(starts, steps, action_hold)
        walked.append((starts, out))
        return out

    monkeypatch.setattr(m.ctx.rollouts, "random_walk", spy)
    targets, before, after = _explore_once(m)

    starts, out = walked[0]
    assert torch.equal(after.qpos[targets], out.qpos)
    others = before.index(
        torch.tensor([s for s in range(_K) if s not in targets.tolist()])
    )
    # each walk starts at a measured slot that was not a target
    match = (starts.qpos.unsqueeze(1) - others.qpos.unsqueeze(0)).abs().sum(dim=2)
    assert bool((match.min(dim=1).values == 0).all())
    assert m.ctx.counter.extra["walk"] == targets.numel() * 6


# The reset ledger: every reset noted once, through `take` ---------------------------------------


@pytest.mark.parametrize("invalid_children", [False, True])
def test_resets_through_a_real_ledger_are_each_noted_once(
    method: str,
    make_ctx: MakeCtx,
    monkeypatch: pytest.MonkeyPatch,
    invalid_children: bool,
) -> None:
    # VecEnv's order: settle, reset, close_reset. Children that fail the filter fall back to
    # task starts inside the table, so the population always serves its resets (POOL).
    m = _make(method, make_ctx, plan_every_episodes=1.0)
    ctx = m.ctx
    if invalid_children:
        monkeypatch.setattr(
            ctx.task, "is_valid", lambda s: torch.zeros(s.n, dtype=torch.bool)
        )
    ledger, envs = ctx.resets, torch.arange(_R * _K)
    _, ids = m.reset(envs, None)
    ledger.close_reset(envs)
    windows = [ledger.take()]
    for it in range(1, 7):
        m._score.lp[:] = 0.3 if it % 2 else torch.arange(20.0)
        outcomes = _outcomes(envs, ids)
        ledger.settle(outcomes)
        _, ids = m.reset(envs, outcomes)
        ledger.close_reset(envs)
        _advance(ctx, 1.0)
        m.update(it, _stats(m))
        windows.append(ledger.take())

    assert all(w["resets/pool"] == 80.0 for w in windows)
    assert all(w["resets/fallback"] == 0.0 for w in windows)
    counts = _plan_counts(m)
    assert counts["plans_explore_flat"] >= 1 and counts["plans_score"] >= 1
    if invalid_children:
        assert m.diagnostics()["fallback_total"] > 0


# Fix round 1 --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("threshold", "counter"), [(None, "plans_explore_flat"), (0.01, "plans_score")]
)
def test_each_method_passes_its_spread_threshold_to_the_plan_choice(
    method: str, make_ctx: MakeCtx, threshold: float | None, counter: str
) -> None:
    # Near-flat score: spread 0.03 over median 1.0, so relative spread 0.03. The default
    # threshold 0.1 calls it flat; 0.01 calls it informative.
    m = (
        _make(method, make_ctx)
        if threshold is None
        else _make(method, make_ctx, spread_threshold=threshold)
    )
    m._score.lp[:] = 0.985 + 0.03 * torch.arange(20.0) / 19
    _measure(m, range(_K))
    _advance(m.ctx, 2.0)
    m.update(1, _stats(m))

    counts = _plan_counts(m)
    assert counts[counter] == 1
    assert counts["plans_score"] + counts["plans_explore"] == 1


@pytest.mark.parametrize("reason", ["too_few_measured", "score_plan_empty"])
def test_a_skip_is_counted_once_per_interval_of_waiting(
    method: str, make_ctx: MakeCtx, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    # Ruling (fix round 1): a skipped plan retries at every update, but counts at most once
    # per interval of waiting; a new interval of waiting counts again.
    m = _make(method, make_ctx)
    if reason == "too_few_measured":
        m._score.lp[:] = 0.3  # flat, nothing measured
    else:
        m._score.lp[:] = torch.arange(20.0)
        _measure(m, range(_K))
        monkeypatch.setattr(m, "_plan", lambda: None)
    _advance(m.ctx, 2.0)
    for it in range(1, 11):  # ten retries within one interval (1.9 episodes in all)
        m.update(it, _stats(m))
        _advance(m.ctx, 0.19)
    once = _plan_counts(m)[f"plans_skipped_{reason}"]
    _advance(m.ctx, 0.1)  # 2.0 episode lengths since the counted skip
    m.update(11, _stats(m))

    assert once == 1
    assert _plan_counts(m)[f"plans_skipped_{reason}"] == 2
    assert _plan_counts(m)["plans_skipped"] == 2


def test_a_retried_skip_still_executes_as_soon_as_it_can(
    method: str, make_ctx: MakeCtx
) -> None:
    # Counting a skip once must not slow the retry: the plan runs at the first update after
    # the slots are measured, and counts as executed.
    m = _make(method, make_ctx)
    m._score.lp[:] = 0.3
    _advance(m.ctx, 2.0)
    m.update(1, _stats(m))
    _advance(m.ctx, 0.1)
    m.update(2, _stats(m))
    _measure(m, range(_K))
    v = m._versions.slot.clone()
    _advance(m.ctx, 0.1)
    m.update(3, _stats(m))

    assert len(_changed(m, v)) == 2
    assert (
        _plan_counts(m)["plans_skipped_too_few_measured"],
        _plan_counts(m)["plans_explore_flat"],
    ) == (1, 1)


def test_an_exploratory_parent_is_never_a_target(
    method: str, make_ctx: MakeCtx, monkeypatch: pytest.MonkeyPatch
) -> None:
    for seed in range(10):
        m = _make(method, make_ctx, seed=seed)
        parents_seen: list[Tensor] = []
        real = m._explore

        def spy(
            parents: Tensor, real: Any = real, seen: list[Tensor] = parents_seen
        ) -> StartStates:
            seen.append(parents.clone())
            return real(parents)

        monkeypatch.setattr(m, "_explore", spy)
        m._score.lp[:] = 0.3
        _measure(m, range(_K))
        _advance(m.ctx, 2.0)
        v = m._versions.slot.clone()
        m.update(1, _stats(m))

        targets = set(_changed(m, v))
        parents = set(torch.cat(parents_seen).tolist())
        assert len(targets) == 2 and parents and not (parents & targets), seed


def test_a_non_full_outcome_does_not_make_a_slot_measured(
    method: str, make_ctx: MakeCtx
) -> None:
    m = _make(method, make_ctx)
    m._score.lp[:] = 0.3
    ids = torch.arange(_K)
    envs = ids * _R
    m._versions.start(envs, ids)
    partial = dataclasses.replace(
        _outcomes(envs, ids), full=torch.zeros(_K, dtype=torch.bool)
    )
    m.reset(envs, partial)
    _advance(m.ctx, 2.0)
    m.update(1, _stats(m))

    assert _plan_counts(m)["plans_skipped_too_few_measured"] == 1
    assert m.diagnostics()["replaced_total"] == 0
