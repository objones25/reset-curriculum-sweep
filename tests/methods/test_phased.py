import dataclasses
import math
from collections.abc import Callable
from typing import Any

import pytest
import torch

from resetsweep.methods.base import MethodContext
from resetsweep.methods.own_success import OwnSuccess, table_capacity
from resetsweep.methods.phased import Phased
from resetsweep.scores.steps_to_reward import StepsToReward
from resetsweep.scores.success_band import SuccessBand
from resetsweep.scores.visit_count import VisitCount
from resetsweep.types import Outcomes, RolloutStats

MakeCtx = Callable[..., MethodContext]
CAPACITY = 1024  # visited_count's default IC table


def _outcome(
    env_id: int, *, first_reward_step: int, success: bool | None = None
) -> Outcomes:
    """One episode of `env_id`; a rewarded one also succeeded (first held on the same step)
    unless `success` says otherwise."""
    rewarded = first_reward_step >= 0
    succeeded = rewarded if success is None else success
    return Outcomes(
        env_ids=torch.tensor([env_id]),
        ic_ids=torch.tensor([-1]),
        ret=torch.tensor([float(rewarded)]),
        success=torch.tensor([succeeded]),
        ep_len=torch.tensor([40]),
        reached_reward=torch.tensor([rewarded]),
        first_reward_step=torch.tensor([first_reward_step]),
        first_success_step=torch.tensor([first_reward_step if succeeded else -1]),
        full=torch.tensor([True]),
        start_step=torch.tensor([0]),
    )


def _offer(method: Phased, qpos: list[float], ep_step: int) -> None:
    n = len(qpos)
    method.offer_visited(
        torch.arange(n),
        torch.tensor(qpos).unsqueeze(1),
        torch.zeros(n, 1),
        torch.zeros(n, 0),
        torch.full((n,), ep_step),
    )


def _make(make_ctx: MakeCtx, **settings: Any) -> Phased:
    """Two envs, no task-start share, both reset at the start; `settings` are Phased's."""
    method = Phased(make_ctx(num_envs=2, p_task=0.0), **settings)
    method.reset(torch.arange(2), None)
    return method


def _advance(ctx: MethodContext, episodes: float) -> None:
    """Count `episodes` episode lengths of vector steps as training steps."""
    ctx.counter.add_train(round(episodes * ctx.task.max_steps) * ctx.num_envs)


def _episodes(
    method: Phased, *, n: int, success: bool = False, reached_reward: bool | None = None
) -> None:
    """`n` episodes, one after another on envs 0, 1, 0, ...: a state offered at 8, 16 and 24,
    then its end. A successful one holds success (and reward) at 24; `reached_reward` alone
    pays reward at 24 with no success."""
    rewarded = success if reached_reward is None else reached_reward
    for i in range(n):
        env = i % method.ctx.num_envs
        for step in (8, 16, 24):
            method.offer_visited(
                torch.tensor([env]),
                torch.tensor([[0.01 * step]]),
                torch.zeros(1, 1),
                torch.zeros(1, 0),
                torch.tensor([step]),
            )
        outcome = _outcome(
            env, first_reward_step=24 if rewarded else -1, success=success
        )
        method.reset(torch.tensor([env]), outcome)


def _stats(versions: torch.Tensor) -> RolloutStats:
    return RolloutStats(
        ic_ids=torch.full((1, versions.numel()), -1),
        adv=torch.zeros(1, versions.numel()),
        returns=torch.zeros(1, versions.numel()),
        values=torch.zeros(1, versions.numel()),
        start_obs=torch.zeros(CAPACITY, 1),
        critic=lambda obs: obs[:, 0],
        start_features=torch.zeros(CAPACITY, 1),
        ic_versions=versions.unsqueeze(0),
    )


def test_reward_without_success_does_not_switch(make_ctx: MakeCtx) -> None:
    m = _make(make_ctx)
    _advance(m.ctx, 3.0)
    _episodes(m, n=8, reached_reward=True, success=False)
    assert m.phase == 0


def test_four_successes_at_once_do_not_switch_before_two_episode_lengths(
    make_ctx: MakeCtx,
) -> None:
    m = _make(make_ctx)
    _episodes(m, n=4, success=True)
    assert m.phase == 0
    _advance(m.ctx, 2.0)
    _episodes(m, n=1, success=False)
    assert m.phase == 1
    assert m.diagnostics()["switch_step"] == float(m.ctx.counter.total)


def test_three_successes_never_switch(make_ctx: MakeCtx) -> None:
    m = _make(make_ctx)
    _advance(m.ctx, 5.0)
    _episodes(m, n=3, success=True)
    _advance(m.ctx, 5.0)
    _episodes(m, n=5, success=False)
    d = m.diagnostics()
    assert m.phase == 0
    assert math.isnan(d["switch_step"])
    assert d["trajectories_stored"] == 3


def test_the_exploit_table_is_not_empty_at_the_switch(make_ctx: MakeCtx) -> None:
    m = _switched(make_ctx)
    assert m.ic_states().n == table_capacity(m.ctx.task)
    assert m.diagnostics()["trajectories_stored"] >= 4


def test_the_switch_never_reverts(
    make_ctx: MakeCtx, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = _switched(make_ctx)
    # Even if the stored successes were to vanish, the method stays in its second phase.
    monkeypatch.setattr(OwnSuccess, "n_trajectories", property(lambda _: 0))
    _episodes(m, n=3, success=False)
    assert m.phase == 1
    assert not math.isnan(m.diagnostics()["switch_step"])


def test_the_diagnostics_have_no_first_reward_step(make_ctx: MakeCtx) -> None:
    m = _make(make_ctx)
    assert "first_reward_step" not in m.diagnostics()
    _episodes(
        m, n=1, reached_reward=True
    )  # a reward in phase 0, which visited_count logs
    assert "first_reward_step" not in m.diagnostics()
    assert "first_reward_step" not in _switched(make_ctx).diagnostics()


@pytest.mark.parametrize("min_trajectories", [0, 17])
def test_min_trajectories_must_fit_the_table(
    make_ctx: MakeCtx, min_trajectories: int
) -> None:
    with pytest.raises(ValueError, match="min_trajectories"):
        _make(make_ctx, min_trajectories=min_trajectories)


@pytest.mark.parametrize("episodes", [0.0, -1.0, math.inf, math.nan])
def test_min_explore_episodes_must_be_positive_and_finite(
    make_ctx: MakeCtx, episodes: float
) -> None:
    with pytest.raises(ValueError, match="min_explore_episodes"):
        _make(make_ctx, min_explore_episodes=episodes)


def test_the_score_follows_the_active_phase(make_ctx: MakeCtx) -> None:
    m = _make(make_ctx)
    before = m.score
    after = _switched(make_ctx).score
    assert isinstance(before, VisitCount)
    assert isinstance(after, SuccessBand)
    assert after.capacity == table_capacity(m.ctx.task)


def test_phased_delegates_to_visited_count_before_reward(make_ctx: MakeCtx) -> None:
    torch.manual_seed(0)
    method = Phased(make_ctx(num_envs=2, p_task=0.0))
    method.reset(torch.arange(2), None)
    _offer(method, [0.1, 0.5], 8)
    method.update(
        0, _stats(method.episode_versions())
    )  # promotes the ring into the table

    _, ids = method.reset(torch.arange(2), _outcome(0, first_reward_step=-1))

    assert method.diagnostics()["phase"] == 0.0
    assert bool((ids >= 0).all())  # drawn from visited_count's IC table
    assert sorted(method.ic_states().qpos[:2, 0].tolist()) == pytest.approx([0.1, 0.5])


def test_phased_takes_no_score(make_ctx: MakeCtx) -> None:
    ctx = make_ctx(score=StepsToReward(capacity=CAPACITY, device="cpu"))

    with pytest.raises(ValueError, match="phased builds its own scores"):
        Phased(ctx)


def test_phased_stores_only_the_successful_episode(make_ctx: MakeCtx) -> None:
    m = _make(make_ctx, min_trajectories=1, min_explore_episodes=0.01)
    _offer(m, [0.9, 0.9], 8)  # an episode of env 0 that ends without success
    m.reset(torch.tensor([0]), _outcome(0, first_reward_step=-1))
    _offer(m, [0.1, 0.5], 8)
    _advance(m.ctx, 1.0)

    m.reset(torch.tensor([0]), _outcome(0, first_reward_step=10))

    assert m.phase == 1
    assert m.ic_states().qpos[:2, 0].tolist() == pytest.approx([0.1, 0.0])


def test_phased_drops_pre_switch_rollout_cells(
    make_ctx: MakeCtx, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(0)
    method = _switched(make_ctx)
    seen: list[torch.Tensor] = []
    monkeypatch.setattr(
        method.score, "observe_rollout", lambda stats: seen.append(stats.ic_ids)
    )
    # Both cells name slot 1 with inner version 0. The first was recorded before the
    # switch (tag 2 * 0 + phase 0), the second after it (tag 2 * 0 + phase 1), so only the
    # first must be dropped, even though its inner version matches own_success's.
    stats = dataclasses.replace(
        _stats(torch.tensor([0, 1])), ic_ids=torch.tensor([[1, 1]])
    )

    method.update(1, stats)

    assert method.episode_versions().tolist() == [1, -1]  # env 0: own slot, phase 1
    assert seen[0].tolist() == [[-1, 1]]


def _switched(make_ctx: MakeCtx) -> Phased:
    """A phased method that switched on env 0's reset, after four stored successes and two
    episode lengths; env 1 is still in its phase-0 episode."""
    method = _make(make_ctx)
    _episodes(method, n=4, success=True)
    _advance(method.ctx, 2.0)
    _episodes(method, n=1, success=False)
    assert method.phase == 1
    return method


def test_phased_switch_with_rewarded_outcome_from_high_visited_slot(
    make_ctx: MakeCtx,
) -> None:
    torch.manual_seed(0)
    method = _make(make_ctx, min_trajectories=1, min_explore_episodes=0.01)
    _offer(method, [0.1, 0.5], 8)
    _advance(method.ctx, 1.0)
    high = (
        table_capacity(method.ctx.task) + 300
    )  # a visited_count slot own_success lacks
    rewarded = dataclasses.replace(
        _outcome(0, first_reward_step=10), ic_ids=torch.tensor([high])
    )

    method.reset(torch.tensor([0]), rewarded)

    assert method.phase == 1
    assert method.ic_states().qpos[:2, 0].tolist() == pytest.approx([0.1, 0.0])


def test_phased_post_switch_stale_outcome_from_visited_slot(
    make_ctx: MakeCtx, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(0)
    method = _switched(make_ctx)
    recorded: list[torch.Tensor] = []
    monkeypatch.setattr(
        method.score, "record", lambda outcomes: recorded.append(outcomes.ic_ids)
    )
    high = table_capacity(method.ctx.task) + 300
    stale = dataclasses.replace(
        _outcome(1, first_reward_step=-1), ic_ids=torch.tensor([high])
    )

    method.reset(torch.tensor([1]), stale)

    assert recorded[0].tolist() == [-1]


def test_phased_update_masks_negative_tag_cells(
    make_ctx: MakeCtx, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(0)
    method = _switched(make_ctx)
    seen: list[torch.Tensor] = []
    monkeypatch.setattr(
        method.score, "observe_rollout", lambda stats: seen.append(stats.ic_ids)
    )
    # env 0: own_success slot 1 (tag 2 * 0 + 1); env 1: still in its visited_count
    # episode from slot 500, which own_success stamps -1.
    stats = dataclasses.replace(
        _stats(torch.tensor([1, -1])), ic_ids=torch.tensor([[1, 500]])
    )

    method.update(1, stats)

    assert seen[0].tolist() == [[1, -1]]


def test_resets_through_a_real_ledger_are_each_noted_once(make_ctx: MakeCtx) -> None:
    # VecEnv's order on a real ledger: settle, reset, close_reset, through the switch and
    # own_success's capture. `take` raises ResetLedgerError on any missed or doubled note.
    torch.manual_seed(0)
    method = Phased(make_ctx(num_envs=2, p_task=0.5))
    ledger, envs = method.ctx.resets, torch.arange(2)
    method.reset(envs, None)
    ledger.close_reset(envs)
    windows = [ledger.take()]
    for it in range(6):
        _offer(method, [0.1 * (it + 1), 0.5], 8)
        method.update(it, _stats(method.episode_versions()))
        outcomes = Outcomes.cat(
            [
                _outcome(0, first_reward_step=8),
                _outcome(1, first_reward_step=8),
            ]
        )
        ledger.settle(outcomes)
        method.reset(envs, outcomes)
        ledger.close_reset(envs)
        method.ctx.counter.add_train(2 * 2 * method.ctx.task.max_steps)
        windows.append(ledger.take())

    assert method.phase == 1
    assert all(
        sum(w[k] for k in ("resets/task", "resets/pool", "resets/fallback")) == 2.0
        for w in windows
    )


def test_trusted_share_is_reported_in_both_phases(make_ctx: MakeCtx) -> None:
    # The key must not vanish at the switch, or the run summary keeps the old phase's value.
    before = _make(make_ctx).diagnostics()
    after = _switched(make_ctx).diagnostics()

    assert "trusted_share" in before and "trusted_share" in after
    assert math.isnan(before["trusted_share"])  # empty visited_count table
    assert 0.0 <= after["trusted_share"] <= 1.0  # exploit's success_band(pq) score


def test_own_success_without_a_score_reports_trusted_share_as_nan(
    make_ctx: MakeCtx,
) -> None:
    # Every own_success has the key, so a phased run never loses it (review, fix round 1).
    m = OwnSuccess(make_ctx(num_envs=2, p_task=0.0), max_trajectories=1)
    assert math.isnan(m.diagnostics()["trusted_share"])  # inert: nothing stored
    m.offer_visited(
        torch.tensor([0]),
        torch.tensor([[0.1]]),
        torch.zeros(1, 1),
        torch.zeros(1, 0),
        torch.tensor([8]),
    )
    m.reset(torch.tensor([0]), _outcome(0, first_reward_step=16))

    d = m.diagnostics()

    assert d["buffer_size"] == 1.0 and math.isnan(d["trusted_share"])
