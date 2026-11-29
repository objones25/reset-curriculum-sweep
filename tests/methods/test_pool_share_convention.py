"""`results.derived.effective_pool_share` reads `method/effective_pool_share` as the methods
log it (since task 20; the old sweep's runs log `ic/sampling_entropy`, which `derived` still
reads). These tests take the share from the real `diagnostics()` and check it against the
methods' own draw, so a change to what the methods log (the pool it is over, the weighting)
fails here and not silently in a table."""

import json
import math
from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from resetsweep.methods.base import MethodContext
from resetsweep.methods.buffer_scored import BufferScored
from resetsweep.methods.own_success import OwnSuccess
from resetsweep.results.derived import effective_pool_share
from resetsweep.results.records import RunRecord
from resetsweep.scores.steps_to_reward import StepsToReward
from resetsweep.scores.success_band import SuccessBand
from resetsweep.types import Outcomes, RolloutStats

MakeCtx = Callable[..., MethodContext]


def _effective_number(probs: Tensor) -> float:
    """exp of the entropy of a draw distribution: how many equally likely entries it equals."""
    p = probs[probs > 0].double()
    return math.exp(-float((p * p.log()).sum()))


def _share_from(method: str, p_task: float, diag: dict[str, float]) -> float | None:
    """The share `derived` computes from a run whose summary holds this `diagnostics()`."""
    summary = {
        "method/effective_pool_share": diag["effective_pool_share"],
        "method/buffer_size": diag["buffer_size"],
    }
    return effective_pool_share(_record(method, p_task, summary))


def _record(method: str, p_task: float, summary: dict[str, float]) -> RunRecord:
    """A stored run of `method` with this summary; the fields the share does not read are
    empty."""
    return RunRecord(
        wandb_id="r",
        name="r",
        state="finished",
        created_at="2026-11-26T00:00:00Z",
        kind="sweep",
        task="pendulum_sparse",
        task_kw="{}",
        method=method,
        method_kw=json.dumps({"p_task": p_task}),
        score=None,
        score_kw="{}",
        group_label="pendulum_sparse",
        config_label=method,
        arm_label=f"pendulum_sparse/{method}",
        arm_id="a",
        seed=0,
        base_seed=0,
        attempt=0,
        step_budget=1,
        round=0,
        status="ok",
        status_source="inferred",
        auc=None,
        final_success=None,
        reached_reward=None,
        steps_to_first_reward=None,
        ever_succeeded_share=None,
        env_steps_total=None,
        env_steps_train=None,
        env_steps_walk=None,
        env_steps_screen=None,
        env_steps_scout=None,
        wall_s=None,
        steps_per_s=None,
        arm_id_verified=None,
        auc_verified=None,
        config_json="{}",
        summary_json=json.dumps(summary),
    )


def _outcomes(env_ids: list[int], first_success_step: list[int]) -> Outcomes:
    """Episodes that succeed (first held at `first_success_step`, -1: never), rewarded on
    the same step."""
    n = len(env_ids)
    return Outcomes(
        env_ids=torch.tensor(env_ids),
        ic_ids=torch.full((n,), -1),
        ret=torch.zeros(n),
        success=torch.tensor([f >= 0 for f in first_success_step]),
        ep_len=torch.full((n,), 40),
        reached_reward=torch.tensor([f >= 0 for f in first_success_step]),
        first_reward_step=torch.tensor(first_success_step),
        first_success_step=torch.tensor(first_success_step),
        full=torch.ones(n, dtype=torch.bool),
        start_step=torch.zeros(n, dtype=torch.long),
    )


def _slot_method(make_ctx: MakeCtx, p_task: float) -> BufferScored:
    """A `buffer_scored` whose 4 IC slots are filled and drawn with unequal probabilities:
    two slots were just visited, so staleness favours the other two."""
    score = SuccessBand(capacity=4, device="cpu", form="pq")
    ctx = make_ctx(num_envs=8, p_task=p_task, score=score)
    method = BufferScored(ctx, capacity=8, ic_capacity=4, staleness_coef=0.3)
    method.offer_visited(
        torch.arange(8),
        torch.tensor([0.1 * i for i in range(1, 9)]).unsqueeze(1),
        torch.zeros(8, 1),
        torch.zeros(8, 0),
        torch.ones(8, dtype=torch.long),
    )
    ids = torch.full((1, 1), -1)
    method.update(
        0,
        RolloutStats(
            ic_ids=ids,
            adv=torch.zeros(ids.shape),
            returns=torch.zeros(ids.shape),
            values=torch.zeros(ids.shape),
            start_obs=torch.zeros(4, 1),
            critic=lambda obs: obs[:, 0],
            start_features=torch.zeros(4, 1),
            ic_versions=torch.zeros(ids.shape, dtype=torch.long),
        ),
    )
    return method


def test_pool_share_matches_the_slot_methods_own_draw_distribution(
    make_ctx: MakeCtx,
) -> None:
    for p_task in (0.0, 0.2, 0.5):
        torch.manual_seed(0)
        method = _slot_method(make_ctx, p_task)
        for _ in range(20):  # until some slot has been drawn and some has not
            method.reset(torch.tensor([0]), None)
            probs = method.slot_probs()
            if float(probs.max()) > float(probs.min()) + 1e-6:
                break
        probs = method.slot_probs()
        assert float(probs.max()) > float(probs.min()) + 1e-6  # the draw is not uniform
        diag = method.diagnostics()
        assert diag["buffer_size"] == 4.0
        share = _share_from("buffer_scored", p_task, diag)
        assert share is not None
        assert abs(share - _effective_number(probs) / 4) < 1e-6, p_task
        assert share < 1.0


def _own_success(make_ctx: MakeCtx, p_task: float, order: str) -> OwnSuccess:
    """`own_success` with two stored trajectories, of 3 and 2 states (5 stored states)."""
    score = StepsToReward(
        capacity=2 * 13, device="cpu"
    )  # pendulum_sparse: 13 a trajectory
    ctx = make_ctx(num_envs=2, p_task=p_task, score=score)
    method = OwnSuccess(ctx, max_trajectories=2, order=order)  # pyright: ignore[reportArgumentType] # the two order names
    for env_id, qpos in ((0, [0.1, 0.2, 0.3]), (1, [0.5, 0.6])):
        for i, q in enumerate(qpos):
            method.offer_visited(
                torch.tensor([env_id]),
                torch.tensor([[q]]),
                torch.tensor([[0.0]]),
                torch.zeros(1, 0),
                torch.tensor([8 * (i + 1)]),
            )
        method.reset(torch.tensor([env_id]), _outcomes([env_id], [8 * len(qpos)]))
    return method


def test_pool_share_matches_own_success_draw_weights(make_ctx: MakeCtx) -> None:
    for p_task in (0.0, 0.2, 0.5):
        torch.manual_seed(0)
        method = _own_success(make_ctx, p_task, "uniform")
        diag = method.diagnostics()
        assert diag["buffer_size"] == 5.0
        weights = method._weights(method._candidates())  # pyright: ignore[reportPrivateUsage] # the draw the share is of
        assert weights.numel() == 5 and float(weights.max()) > float(weights.min())
        share = _share_from("own_success", p_task, diag)
        assert share is not None
        assert abs(share - _effective_number(weights) / 5) < 1e-6, p_task


def test_pool_share_of_frontier_order_is_over_all_stored_states(
    make_ctx: MakeCtx,
) -> None:
    """In frontier order `own_success` draws from one state per trajectory, but
    `buffer_size` counts every stored state: 2 candidates of 5 stored give at most 0.4."""
    torch.manual_seed(0)
    method = _own_success(make_ctx, 0.5, "frontier")
    diag = method.diagnostics()
    weights = method._weights(method._candidates())  # pyright: ignore[reportPrivateUsage] # the draw the share is of
    assert (weights.numel(), diag["buffer_size"]) == (2, 5.0)
    share = _share_from("own_success", 0.5, diag)
    assert share is not None
    assert abs(share - _effective_number(weights) / 5) < 1e-6
    # The two frontier states tie, so the draw is exactly uniform and the share is exactly the
    # 0.4 bound; 1e-6 covers float32 rounding.
    assert share == pytest.approx(0.4, abs=1e-6)
