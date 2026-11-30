"""Per-run quantities derived from what a run logged last and from its eval curve."""

import dataclasses
import json
import math
from typing import Any

import pytest
from fixtures.runs import make_run

from resetsweep.results.derived import (
    POOL_SHARE_METHODS,
    SIDE_MODEL_SCORES,
    effective_pool_share,
    env_steps_per_s,
    fallback_share,
    first_reward,
    inert,
    is_dense,
    kl_stopped,
    never_replaced,
    side_model,
    transfer_gap,
    turnover,
    update_completion,
)
from resetsweep.results.records import RunRecord

CONFIG = {
    "num_envs": 4096,
    "rollout_len": 24,
    "ppo": {"epochs": 5, "minibatch_size": 24576},
}


def _run(
    method: str = "buffer_scored",
    score: str | None = "slope",
    *,
    summary: dict[str, Any] | None = None,
    method_kw: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    **fields: Any,
) -> RunRecord:
    run = make_run(
        method, score, method_kw=method_kw if method_kw is not None else {"p_task": 0.5}
    )
    return dataclasses.replace(
        run,
        summary_json=json.dumps(summary or {}),
        config_json=json.dumps(config or {}),
        **fields,
    )


# --- first reward, the step-0 evaluation set apart ------------------------------------------------


def test_first_reward_after_start_ignores_the_step_0_evaluation():
    points = [(0, 1.0), (100, 0.0), (200, 1.0), (300, 1.0)]
    got = first_reward(points, dense=False)
    assert (got.applicable, got.at_start, got.after_start) == (True, True, 200)


def test_a_run_that_never_reaches_the_reward_after_the_start_has_none():
    got = first_reward([(0, 1.0), (100, 0.0), (200, 0.0)], dense=False)
    assert (got.at_start, got.after_start) == (True, None)
    got = first_reward([(0, 0.0), (100, 0.0)], dense=False)
    assert (got.at_start, got.after_start) == (False, None)


def test_reward_at_start_is_unknown_without_a_step_0_evaluation_or_its_flag():
    assert first_reward([(100, 1.0)], dense=False).at_start is None
    assert first_reward([(100, 1.0)], dense=False).after_start == 100
    got = first_reward([(0, None), (100, None), (200, 0.5)], dense=False)
    assert (got.applicable, got.at_start, got.after_start) == (True, None, 200)


@pytest.mark.parametrize(
    "points", [[], [(0, None)], [(0, None), (100, None), (200, None)]]
)
def test_a_curve_with_no_reached_value_says_nothing_about_the_first_reward(
    points: list[tuple[int, float | None]],
):
    # "Never reached the reward" would be a claim; nothing was logged to make it from.
    got = first_reward(points, dense=False)
    assert (got.applicable, got.at_start, got.after_start) == (None, None, None)
    assert first_reward(points, dense=True).applicable is False


def test_on_a_dense_reward_task_first_reward_does_not_apply():
    got = first_reward([(0, 1.0), (100, 1.0)], dense=True)
    assert (got.applicable, got.at_start, got.after_start) == (False, None, None)


def test_dense_groups_are_the_sweeps_dense_tasks_with_or_without_settings():
    assert (
        is_dense("pendulum_dense") and is_dense("claw") and is_dense("arm_dense[x=1]")
    )
    assert not is_dense("maze") and not is_dense("pendulum_sparse")


# --- derived values -------------------------------------------------------------------------------


def test_env_steps_per_s_is_the_whole_runs_steps_over_its_wall_time():
    assert env_steps_per_s(_run(env_steps_total=8.0e6, wall_s=20.0)) == 4.0e5
    assert env_steps_per_s(_run(env_steps_total=8.0e6, wall_s=None)) is None
    assert env_steps_per_s(_run(env_steps_total=None, wall_s=20.0)) is None
    assert env_steps_per_s(_run(env_steps_total=8.0e6, wall_s=0.0)) is None


def _entropy(p_task: float, slot_probs: list[float]) -> float:
    """`ic/sampling_entropy` as the slot methods compute it (`_slots.diagnostics`): nats
    over the task-start atom and each slot at (1 - p_task) * its draw probability."""
    atoms = [p_task, *[(1 - p_task) * q for q in slot_probs]]
    return -sum(p * math.log(p) for p in atoms if p > 0)


@pytest.mark.parametrize("p_task", [0.0, 0.2, 0.5, 0.8])
def test_effective_pool_share_is_1_when_every_slot_is_equally_likely(p_task: float):
    n = 64
    summary = {
        "ic/sampling_entropy": _entropy(p_task, [1 / n] * n),
        "method/buffer_size": n,
    }
    run = _run(summary=summary, method_kw={"p_task": p_task})
    assert effective_pool_share(run) == pytest.approx(1.0)


def test_effective_pool_share_is_the_share_of_slots_the_draws_fall_on():
    # 64 slots, all the draws on 16 of them, equally: a quarter of the pool is in use.
    probs = [1 / 16] * 16 + [0.0] * 48
    summary = {"ic/sampling_entropy": _entropy(0.5, probs), "method/buffer_size": 64}
    assert effective_pool_share(_run(summary=summary)) == pytest.approx(0.25)
    one = {"ic/sampling_entropy": _entropy(0.2, [1.0, 0.0]), "method/buffer_size": 2}
    assert effective_pool_share(
        _run(summary=one, method_kw={"p_task": 0.2})
    ) == pytest.approx(0.5)


def test_effective_pool_share_only_for_the_methods_whose_draw_is_not_uniform():
    assert POOL_SHARE_METHODS == {
        "buffer_scored",
        "visited_count",
        "own_success",
        "phased",
    }
    summary = {
        "ic/sampling_entropy": _entropy(0.5, [0.25] * 4),
        "method/buffer_size": 4,
    }
    assert effective_pool_share(_run("ball", "rnd", summary=summary)) is None
    assert effective_pool_share(
        _run("own_success", None, summary=summary)
    ) == pytest.approx(1.0)


def test_effective_pool_share_is_read_as_logged_by_runs_after_task_20():
    # Runs since task 20 log the share itself (`methods.base.draw_concentration`) and no
    # entropy; it wins over an entropy when a summary has both.
    summary = {"method/effective_pool_share": 0.3, "method/buffer_size": 64}
    assert effective_pool_share(_run(summary=summary)) == pytest.approx(0.3)
    both = {**summary, "ic/sampling_entropy": _entropy(0.5, [1 / 64] * 64)}
    assert effective_pool_share(_run(summary=both)) == pytest.approx(0.3)
    assert effective_pool_share(_run("ball", "rnd", summary=summary)) is None


def test_effective_pool_share_is_none_for_a_new_run_with_an_empty_pool():
    # Since task 20 an empty pool logs NaN (W&B: the text "NaN") and no entropy.
    summary = {"method/effective_pool_share": "NaN", "method/buffer_size": 0}
    assert effective_pool_share(_run(summary=summary)) is None


@pytest.mark.parametrize(
    ("summary", "method_kw"),
    [
        ({"method/buffer_size": 4}, {"p_task": 0.5}),  # no entropy
        ({"ic/sampling_entropy": 1.0}, {"p_task": 0.5}),  # no pool size
        (
            {"ic/sampling_entropy": 0.0, "method/buffer_size": 0},
            {"p_task": 0.5},
        ),  # empty
        (
            {"ic/sampling_entropy": 0.0, "method/buffer_size": 4},
            {"p_task": 1.0},
        ),  # no IC draw
        ({"ic/sampling_entropy": "NaN", "method/buffer_size": 4}, {"p_task": 0.5}),
    ],
)
def test_effective_pool_share_is_none_when_it_cannot_be_computed(
    summary: dict[str, Any], method_kw: dict[str, Any]
):
    assert effective_pool_share(_run(summary=summary, method_kw=method_kw)) is None


def test_turnover_is_replacements_per_pool_slot():
    run = _run(
        "ball", "rnd", summary={"method/replaced_total": 512, "method/buffer_size": 256}
    )
    assert turnover(run) == 2.0 and never_replaced(run) is False
    none = _run(
        "ball", "rnd", summary={"method/replaced_total": 0, "method/buffer_size": 256}
    )
    assert turnover(none) == 0.0 and never_replaced(none) is True
    other = _run(summary={"method/buffer_size": 256})  # the method does not count them
    assert turnover(other) is None and never_replaced(other) is None


def test_fallback_share_is_fallbacks_over_replacements():
    summary = {"method/fallback_total": 30, "method/replaced_total": 120}
    assert fallback_share(_run("genetic", "rnd", summary=summary)) == 0.25
    nothing = {"method/fallback_total": 0, "method/replaced_total": 0}
    assert fallback_share(_run("genetic", "rnd", summary=nothing)) is None
    assert fallback_share(_run(summary={"method/replaced_total": 5})) is None


def test_update_completion_is_minibatches_done_over_minibatches_planned():
    # 4096 * 24 // 24576 = 4 minibatches an epoch, 5 epochs: 20 planned.
    done = _run(summary={"ppo/n_minibatches": 20, "ppo/kl_stopped": 0}, config=CONFIG)
    assert update_completion(done) == 1.0 and kl_stopped(done) is False
    cut = _run(summary={"ppo/n_minibatches": 7, "ppo/kl_stopped": 1}, config=CONFIG)
    assert update_completion(cut) == 0.35 and kl_stopped(cut) is True
    assert (
        update_completion(_run(summary={"ppo/n_minibatches": 7})) is None
    )  # no config
    assert kl_stopped(_run(summary={})) is None


def test_transfer_gap_is_curriculum_success_minus_final_eval_success():
    run = _run(summary={"ic/success": 0.75}, final_success=0.25)
    assert transfer_gap(run) == 0.5
    assert transfer_gap(_run(summary={"ic/success": "NaN"}, final_success=0.25)) is None
    assert transfer_gap(_run(summary={"ic/success": 0.75}, final_success=None)) is None


def test_inert_marks_own_success_without_a_trajectory_and_phased_that_never_switched():
    assert inert(_run("own_success", None, summary={"method/trajectories": 0})) is True
    assert inert(_run("own_success", None, summary={"method/trajectories": 3})) is False
    assert inert(_run("phased", None, summary={"method/phase": 0})) is True
    assert inert(_run("phased", None, summary={"method/phase": 1})) is False
    assert inert(_run("own_success", None, summary={})) is None  # not logged: unknown
    assert inert(_run("ball", "rnd", summary={"method/trajectories": 0})) is None


def test_side_models_are_the_scores_the_code_builds_as_side_models():
    assert SIDE_MODEL_SCORES == {"rnd", "success_classifier", "step_distance"}
    assert side_model(_run("ball", "rnd")) == "rnd"
    assert side_model(_run("walk", "success_classifier")) == "success_classifier"
    assert side_model(_run("ball", "slope")) is None
    assert side_model(_run("uniform", None, method_kw={})) is None
    # `visited_count` trains the step-distance model when its count rule is `embedding`.
    embedding = _run(
        "visited_count", "visit_count", method_kw={"count": "embedding", "p_task": 0.5}
    )
    assert side_model(embedding) == "step_distance"
    neighbour = _run(
        "visited_count", "visit_count", method_kw={"count": "neighbour", "p_task": 0.5}
    )
    assert side_model(neighbour) is None
