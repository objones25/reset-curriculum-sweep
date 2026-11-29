import dataclasses
import math
from collections.abc import Callable
from types import MappingProxyType
from typing import Any

import pytest
import torch
from torch import Tensor

from resetsweep import train
from resetsweep.fingerprint import fingerprint_rows
from resetsweep.methods._population import population_size
from resetsweep.methods.own_success import table_capacity
from resetsweep.methods.phased import Phased
from resetsweep.methods.uniform import Uniform
from resetsweep.ppo.networks import ActorCritic
from resetsweep.ppo.normalizer import RunningNorm
from resetsweep.ppo.update import PPOConfig
from resetsweep.scores.side_models import SuccessClassifier
from resetsweep.sim.env import VecEnv
from resetsweep.sweep.pool import failed_result
from resetsweep.tasks.base import TASKS, Task
from resetsweep.train import (
    Evaluator,
    RunSpec,
    auc,
    build_score,
    collect_rollout,
    run,
    score_capacity,
)
from resetsweep.types import NonFiniteError, Outcomes, StartStates, StepCounter

TASKS.load("resetsweep.tasks")

NUM_ENVS = 8
ROLLOUT_LEN = 8  # 64 train steps per iteration
PPO = PPOConfig(
    gamma=0.99,
    lam=0.95,
    epochs=1,
    minibatch_size=32,
    lr=1e-3,
    ent_coef=0.0,
    vf_coef=1.0,
    target_kl=None,
    kl_policy="off",  # no KL rule, as before task 23
)

REQUIRED_KEYS = {
    "env_steps/total",
    "env_steps/train",
    "env_steps/walk",
    "env_steps/screen",
    "env_steps/scout",
    "eval/success",
    "eval/return",
    "train/curriculum_return",
    "ic/worst_group_success",
    "first_reward_step",
    "ppo/approx_kl",
    "ppo/clip_frac",
    "ppo/explained_var",
    "ppo/entropy",
    "ppo/value_loss",
    "ppo/policy_loss",
    "ppo/kl_stopped",
    "ppo/n_minibatches",
    "ppo/n_minibatches_planned",
    "ppo/lr",
    "perf/steps_per_s",
    "perf/wall_s",
}


def _spec(**overrides: Any) -> RunSpec:
    base: dict[str, Any] = {
        "task": "pendulum_sparse",
        "task_kw": {},
        "method": "uniform",
        "method_kw": {},
        "score": None,
        "score_kw": {},
        "seed": 0,
        "step_budget": 200,
        "num_envs": NUM_ENVS,
        "rollout_len": ROLLOUT_LEN,
        "ppo": PPO,
        "eval_every_steps": 100,
        "eval_n": 4,
        "device": "cpu",
    }
    base.update(overrides)
    return RunSpec(**base)


class _Recorder:
    def __init__(self) -> None:
        self.logs: list[tuple[int, dict[str, float]]] = []
        self.summaries: list[dict[str, float | str]] = []
        self.closed = False

    def log(self, step: int, data: dict[str, float]) -> None:
        self.logs.append((step, dict(data)))

    def summary(self, data: dict[str, float | str]) -> None:
        self.summaries.append(dict(data))

    def close(self) -> None:
        self.closed = True

    def logged_keys(self) -> set[str]:
        return {k for _, d in self.logs for k in d}

    @property
    def summary_data(self) -> dict[str, float | str]:
        (only,) = self.summaries
        return only

    def iteration_rows(self) -> list[dict[str, float]]:
        """The rows logged once per training iteration (the step-0 eval row has no PPO)."""
        return [d for _, d in self.logs if "ppo/policy_loss" in d]

    def last_iteration_row(self) -> dict[str, float]:
        return self.iteration_rows()[-1]


DefaultRun = tuple[train.RunResult, "_Recorder"]


@pytest.fixture(scope="module")
def default_run() -> DefaultRun:
    """`run(_spec(), _Recorder())` from torch seed 0, once for the module: the tests that read
    the plain default run share it (read-only; a test that mutates takes a `copy.deepcopy`)."""
    torch.manual_seed(0)
    rec = _Recorder()
    return run(_spec(), rec), rec


# --- RunSpec --------------------------------------------------------------------------------


def test_arm_id_ignores_seed_and_device() -> None:
    a = _spec(seed=0, device="cpu")
    b = _spec(seed=7, device="cuda:0")

    assert a.arm_id() == b.arm_id()


@pytest.mark.parametrize(
    "change",
    [
        {"method_kw": {"p_task": 0.2}},
        {"task": "pendulum_dense"},
        {"step_budget": 400},
        {"ppo": dataclasses.replace(PPO, lr=3e-4)},
        {"eval_seed": 1},
    ],
)
def test_arm_id_changes_with_any_other_field(change: dict[str, Any]) -> None:
    assert _spec(**change).arm_id() != _spec().arm_id()


def test_arm_id_does_not_depend_on_kw_order() -> None:
    a = _spec(method="walk", method_kw={"R": 2, "walk_steps": 5}, score="random")
    b = _spec(method="walk", method_kw={"walk_steps": 5, "R": 2}, score="random")

    assert a.arm_id() == b.arm_id()


def test_arm_id_accepts_read_only_mappings() -> None:
    kw = {"R": 2, "nested": {"a": [1, 2]}}
    proxied = MappingProxyType({"R": 2, "nested": MappingProxyType({"a": (1, 2)})})

    a = _spec(method="walk", method_kw=kw, score="random")
    b = _spec(method="walk", method_kw=proxied, score="random")

    assert a.arm_id() == b.arm_id()


def test_arm_id_rejects_values_that_are_not_plain_data() -> None:
    spec = _spec(method_kw={"device": torch.device("cpu")})

    with pytest.raises(TypeError, match=r"method_kw\.device.*torch\.device"):
        spec.arm_id()


def test_run_spec_rejects_minibatch_larger_than_rollout() -> None:
    with pytest.raises(ValueError, match="minibatch_size 128 exceeds"):
        _spec(ppo=dataclasses.replace(PPO, minibatch_size=128))


# --- score capacity -------------------------------------------------------------------------


def test_score_capacity_uses_population_size_for_population_methods() -> None:
    task: Task = TASKS.construct("pendulum_sparse")  # pyright: ignore[reportAssignmentType] # registry is untyped

    got = score_capacity("walk", task=task, num_envs=16, method_kw={"R": 2})

    assert got == population_size(16, R=2) == 8


def test_score_capacity_uses_table_capacity_for_own_success() -> None:
    task: Task = TASKS.construct("pendulum_sparse")  # pyright: ignore[reportAssignmentType] # registry is untyped

    got = score_capacity(
        "own_success", task=task, num_envs=16, method_kw={"max_trajectories": 3}
    )

    assert got == table_capacity(task, max_trajectories=3)


def test_score_capacity_uses_ic_capacity_for_slot_methods() -> None:
    task: Task = TASKS.construct("pendulum_sparse")  # pyright: ignore[reportAssignmentType] # registry is untyped

    got = score_capacity(
        "buffer_scored", task=task, num_envs=16, method_kw={"ic_capacity": 64}
    )

    assert got == 64


def test_score_capacity_rejects_a_method_without_scores() -> None:
    task: Task = TASKS.construct("pendulum_sparse")  # pyright: ignore[reportAssignmentType] # registry is untyped

    with pytest.raises(ValueError, match="'uniform' takes no score"):
        score_capacity("uniform", task=task, num_envs=16, method_kw={})


def _random_draws(**overrides: Any) -> Tensor:
    task: Task = TASKS.construct("pendulum_sparse")  # pyright: ignore[reportAssignmentType] # registry is untyped
    spec = _spec(method="walk", method_kw={"R": 2}, score="random", **overrides)
    score = build_score(spec, task)
    assert score is not None
    lp, _ = score.values(torch.arange(score.capacity))
    return lp


def test_random_score_draws_differ_across_run_seeds() -> None:
    assert not torch.equal(_random_draws(seed=0), _random_draws(seed=1))


def test_random_score_draws_repeat_for_the_same_run_seed() -> None:
    torch.testing.assert_close(
        _random_draws(seed=3), _random_draws(seed=3), rtol=0, atol=0
    )


def test_random_score_keeps_an_explicit_seed() -> None:
    a = _random_draws(seed=0, score_kw={"seed": 9})
    b = _random_draws(seed=1, score_kw={"seed": 9})

    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_inverted_random_score_is_seeded_from_the_run_seed() -> None:
    task: Task = TASKS.construct("pendulum_sparse")  # pyright: ignore[reportAssignmentType] # registry is untyped

    def draws(seed: int) -> Tensor:
        spec = _spec(
            method="walk",
            method_kw={"R": 2},
            score="inverted",
            score_kw={"inner": "random"},
            seed=seed,
        )
        score = build_score(spec, task)
        assert score is not None
        return score.values(torch.arange(score.capacity))[0]

    assert not torch.equal(draws(0), draws(1))
    torch.testing.assert_close(draws(2), draws(2), rtol=0, atol=0)


def test_score_seed_differs_from_env_generator_seed() -> None:
    # The env/method generator and torch.manual_seed use spec.seed itself; the random
    # score's draws must not repeat that stream.
    lp = _random_draws(seed=0)
    env_stream = torch.rand(lp.numel(), generator=torch.Generator().manual_seed(0))

    assert not torch.equal(lp, env_stream)


def test_seeding_does_not_change_arm_id() -> None:
    assert (
        _spec(score="random", seed=0).arm_id() == _spec(score="random", seed=1).arm_id()
    )


def test_build_score_is_none_for_scoreless_specs() -> None:
    task: Task = TASKS.construct("pendulum_sparse")  # pyright: ignore[reportAssignmentType] # registry is untyped

    assert build_score(_spec(), task) is None


def test_run_rejects_score_the_method_does_not_accept() -> None:
    with pytest.raises(ValueError, match="does not accept score 'slope'"):
        run(_spec(method="own_success", score="slope"), _Recorder())


# --- AUC ------------------------------------------------------------------------------------


def test_auc_is_trapezoid_over_steps_normalised_by_budget() -> None:
    # 0 -> 0.5 over [0, 100], 0.5 -> 1.0 over [100, 200]: 25 + 75 = 100 over a budget of 200.
    assert auc([0, 100, 200], [0.0, 0.5, 1.0], step_budget=200) == pytest.approx(0.5)


def test_auc_clips_the_last_point_at_the_budget() -> None:
    # An iteration may overshoot the budget; its eval point moves to x=200 with its value:
    # 0.5 * 200 * (0.0 + 1.0) = 100 over a budget of 200.
    assert auc([0, 300], [0.0, 1.0], step_budget=200) == pytest.approx(0.5)


# --- rollout alignment ----------------------------------------------------------------------


class _CountingMethod:
    """Every reset gives a fresh ic id; its version is 10x the id, so a misaligned stack of
    `episode_versions()` next to `ic_ids` is visible cell by cell."""

    name = "counting"

    def __init__(self, task: Task, num_envs: int) -> None:
        self._task = task
        self._next = 0
        self._ids = torch.full((num_envs,), -1, dtype=torch.long)

    def reset(
        self, env_ids: Tensor, outcomes: Outcomes | None
    ) -> tuple[StartStates, Tensor]:
        del outcomes
        k = env_ids.numel()
        ids = torch.arange(self._next, self._next + k)
        self._next += k
        self._ids[env_ids] = ids
        gen = torch.Generator().manual_seed(self._next)
        return self._task.sample_start(k, gen), ids

    def offer_visited(self, *args: Tensor) -> None:
        del args

    def episode_versions(self) -> Tensor:
        return self._ids * 10


def test_rollout_ic_versions_are_stacked_at_the_same_point_as_ic_ids() -> None:
    torch.manual_seed(0)
    task: Task = TASKS.construct("pendulum_sparse")  # pyright: ignore[reportAssignmentType] # registry is untyped
    env = VecEnv(
        task,
        num_envs=4,
        device="cpu",
        counter=StepCounter(budget=10**6),
        gen=torch.Generator().manual_seed(0),
    )
    method = _CountingMethod(task, 4)
    env.bind(method)
    obs = env.reset_all()
    model = ActorCritic(task.obs_dim, task.act_dim, hidden=(8,))
    # 150 steps > max_steps (100), so every env resets at least once inside the rollout.
    roll = collect_rollout(
        env, model, RunningNorm((task.obs_dim,)), obs, steps=150, versioned=method
    )

    assert roll.ic_versions is not None
    assert torch.equal(roll.ic_versions, roll.ic_ids * 10)
    assert int(roll.ic_ids.max()) >= 4  # resets happened inside the rollout
    # Cell 0 belongs to the episodes reset_all started (ids 0..3).
    assert roll.ic_ids[0].tolist() == [0, 1, 2, 3]


# --- eval -----------------------------------------------------------------------------------


def test_evaluator_plays_exactly_one_episode_of_max_steps() -> None:
    task: Task = TASKS.construct("pendulum_sparse")  # pyright: ignore[reportAssignmentType] # registry is untyped
    states = task.eval_states(3, 12345)
    evaluator = Evaluator(task, states, device="cpu", seed=12345)
    calls: list[int] = []

    def policy(obs: Tensor) -> Tensor:
        calls.append(obs.shape[0])
        return torch.zeros(obs.shape[0], task.act_dim)

    success, ret, reached = evaluator.run(policy)

    assert calls == [3] * task.max_steps
    assert reached == pytest.approx(0.0, abs=0)
    assert success == pytest.approx(
        0.0, abs=0
    )  # hanging with zero torque never succeeds
    assert ret == pytest.approx(0.0, abs=1e-6)  # no reward, no action cost


def test_eval_uses_fixed_states_same_across_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Tensor] = []
    original = train.FixedStarts.reset

    def spy(
        self: train.FixedStarts, env_ids: Tensor, outcomes: Outcomes | None
    ) -> tuple[StartStates, Tensor]:
        states, ids = original(self, env_ids, outcomes)
        if outcomes is None:  # reset_all of one eval
            seen.append(states.qpos.clone())
        return states, ids

    monkeypatch.setattr(train.FixedStarts, "reset", spy)
    task: Task = TASKS.construct("pendulum_sparse")  # pyright: ignore[reportAssignmentType] # registry is untyped
    expected = task.eval_states(4, 12345).qpos

    one_iteration = NUM_ENVS * ROLLOUT_LEN
    short = {"step_budget": one_iteration, "eval_every_steps": one_iteration}
    torch.manual_seed(0)
    run(_spec(seed=0, **short), _Recorder())
    n_first = len(seen)
    torch.manual_seed(0)
    run(_spec(seed=1, **short), _Recorder())

    assert n_first >= 2  # an eval at step 0 and at least one more
    assert len(seen) == 2 * n_first
    for qpos in seen:
        torch.testing.assert_close(qpos, expected, rtol=0, atol=0)


# --- whole runs -----------------------------------------------------------------------------


def test_run_stops_at_step_budget_including_extra_steps() -> None:
    torch.manual_seed(0)
    budget = 200
    spec = _spec(
        method="walk",
        method_kw={
            "R": 2,
            "plan_every_episodes": 0.01,
            "walk_steps": 5,
            "keep_top": 0.5,
        },
        score="random",
        step_budget=budget,
        eval_every_steps=budget,
    )

    sink = _Recorder()
    result = run(spec, sink)

    extra = sum(result.env_steps_extra.values())
    total = result.env_steps_train + extra
    assert result.env_steps_extra["walk"] > 0
    assert total >= budget
    # Train steps alone stay below the budget: the walks were charged against it.
    assert result.env_steps_train < budget
    assert result.env_steps_train % (NUM_ENVS * ROLLOUT_LEN) == 0
    # Upper bound: the iteration before the last one ended below the budget, so the run
    # overshoots by at most one iteration (N*T train steps plus that iteration's extras).
    iteration_totals = [d["env_steps/total"] for s, d in sink.logs if s > 0]
    assert iteration_totals[-1] == total
    assert iteration_totals[-2] < budget
    last_extra = sink.logs[-1][1]["env_steps/walk"] - sink.logs[-2][1]["env_steps/walk"]
    assert total - budget < NUM_ENVS * ROLLOUT_LEN + last_extra


def test_run_result_auc_is_zero_when_never_successful(default_run: DefaultRun) -> None:
    # 3 iterations on pendulum_sparse from hanging starts: the swing-up takes several
    # pumps at 1 N*m, far beyond what an untrained deterministic policy does.
    result, _ = default_run

    assert result.status == "ok"
    assert result.error is None
    assert result.auc == pytest.approx(0.0, abs=0)
    assert result.final_success == pytest.approx(0.0, abs=0)


def _logged_keys(spec: RunSpec) -> set[str]:
    torch.manual_seed(0)
    sink = _Recorder()
    run(spec, sink)
    return sink.logged_keys()


def test_logs_have_concentration_only_where_the_draw_is_not_uniform() -> None:
    # spec section 6: sampling entropy and the never-succeeded share leave the logs
    once = _spec().step_budget  # one eval after training: the keys are logged every row
    keys = _logged_keys(
        _spec(method="buffer_scored", score="random", eval_every_steps=once)
    )
    assert {
        "method/effective_pool_share",
        "method/max_draw_prob",
        "method/trusted_share",
    } <= keys
    assert not {"ic/sampling_entropy", "ic/never_succeeded_share"} & keys
    ball = _logged_keys(_spec(method="ball", score="random", eval_every_steps=once))
    assert "method/effective_pool_share" not in ball and "method/trusted_share" in ball
    assert not {"ic/sampling_entropy", "ic/never_succeeded_share"} & ball


def test_run_logs_every_required_metric(default_run: DefaultRun) -> None:
    _, sink = default_run

    assert REQUIRED_KEYS <= sink.logged_keys()
    steps = [s for s, _ in sink.logs]
    assert steps == sorted(steps)
    assert steps[0] == 0  # the eval before training


def test_run_writes_summary_with_the_result(default_run: DefaultRun) -> None:
    result, sink = default_run

    assert len(sink.summaries) == 1
    summary = sink.summaries[0]
    assert summary["auc"] == pytest.approx(result.auc)
    assert summary["status"] == "ok"
    assert summary["arm_id"] == result.arm_id
    assert not sink.closed  # the caller owns the sink


# --- optimizer steps and the KL policy (spec section 7) -------------------------------------------

SPEC_EPOCHS = PPO.epochs
SPEC_MINIBATCHES = NUM_ENVS * ROLLOUT_LEN // PPO.minibatch_size


def test_result_counts_optimizer_steps(default_run: DefaultRun) -> None:
    result, rec = default_run
    assert result.optimizer_steps == sum(
        int(r["ppo/n_minibatches"]) for r in rec.iteration_rows()
    )
    assert (
        result.optimizer_steps_planned
        == len(rec.iteration_rows()) * SPEC_EPOCHS * SPEC_MINIBATCHES
    )
    assert 0 < result.optimizer_steps <= result.optimizer_steps_planned


def test_steps_taken_fall_short_of_those_planned_when_the_kl_stop_fires() -> None:
    # A KL target so small that every update stops after its first minibatch.
    ppo = dataclasses.replace(PPO, kl_policy="stop", target_kl=1e-9, epochs=2, lr=0.5)
    spec = _spec(ppo=ppo, step_budget=128, eval_every_steps=128)
    rec = _Recorder()
    result = run(spec, rec)
    rows = rec.iteration_rows()
    assert all(r["ppo/kl_stopped"] == 1.0 for r in rows)  # guard: the stop fired
    assert result.optimizer_steps == sum(int(r["ppo/n_minibatches"]) for r in rows)
    assert result.optimizer_steps_planned == len(rows) * 2 * SPEC_MINIBATCHES
    assert result.optimizer_steps < result.optimizer_steps_planned
    assert rec.summary_data["optimizer_steps"] == result.optimizer_steps
    assert rec.summary_data["optimizer_steps_planned"] == result.optimizer_steps_planned


def test_kl_policy_is_part_of_the_arm_id() -> None:
    stop = dataclasses.replace(PPO, kl_policy="stop", target_kl=0.01)
    assert (
        _spec(ppo=stop).arm_id()
        != _spec(ppo=dataclasses.replace(stop, kl_policy="off")).arm_id()
    )
    assert (
        _spec(ppo=stop).arm_id()
        != _spec(ppo=dataclasses.replace(stop, kl_policy="adaptive_lr")).arm_id()
    )


def test_the_adapted_lr_persists_across_iterations_and_is_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each update starts from the rate the last one logged (the run's Adam holds it), and the
    # rate does move: KL far above 2 x target_kl lowers it.
    ppo = dataclasses.replace(PPO, kl_policy="adaptive_lr", target_kl=1e-6, epochs=2)
    entry: list[float] = []
    real = train.ppo_update

    def spy(model: Any, opt: torch.optim.Optimizer, *args: Any, **kw: Any) -> Any:
        entry.append(float(opt.param_groups[0]["lr"]))
        return real(model, opt, *args, **kw)

    monkeypatch.setattr(train, "ppo_update", spy)
    rec = _Recorder()
    run(_spec(ppo=ppo, step_budget=192, eval_every_steps=192), rec)
    logged = [r["ppo/lr"] for r in rec.iteration_rows()]

    assert len(logged) == 3 and entry[0] == ppo.lr
    assert logged[0] < ppo.lr  # guard: the rate was adapted (KL far above 2 x 1e-6)
    assert entry[1:] == logged[:-1]
    assert all(ppo.lr_min <= lr <= ppo.lr_max for lr in logged)


def test_run_logs_side_model_cost() -> None:
    torch.manual_seed(0)
    sink = _Recorder()
    spec = _spec(
        method="walk",
        method_kw={"R": 2},
        score="success_classifier",
        eval_every_steps=_spec().step_budget,
    )

    run(spec, sink)

    assert "side/wall_ms_per_update" in sink.logged_keys()
    assert "side/loss" in sink.logged_keys()


def test_the_side_model_loss_does_not_change_the_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Task 18: `side/loss` is logged every iteration (NaN until the first training step)
    # but the fingerprint hashes only FINGERPRINT_KEYS, so dropping it changes nothing.
    def fingerprinted() -> tuple[train.RunResult, _Recorder]:
        torch.manual_seed(0)
        sink = _Recorder()
        spec = _spec(
            method="walk",
            method_kw={"R": 2},
            score="success_classifier",
            step_budget=_FP_BUDGET,
        )
        return run(spec, sink), sink

    with_loss, sink = fingerprinted()
    assert "side/loss" in sink.last_iteration_row()  # guard: it was logged
    original = SuccessClassifier.extra_metrics

    def without_loss(self: SuccessClassifier) -> dict[str, float]:
        return {k: v for k, v in original(self).items() if k != "loss"}

    monkeypatch.setattr(SuccessClassifier, "extra_metrics", without_loss)
    without, bare = fingerprinted()
    assert "side/loss" not in bare.last_iteration_row()

    assert with_loss.train_fingerprint == without.train_fingerprint


def test_reached_success_ignores_rewards_from_curriculum_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every training episode starts upright (point at a patched canonical start), so the
    # curriculum envs collect reward from their first step. The eval episodes start from the
    # task's own (hanging) states and an untrained policy never swings up: no reward there.
    pendulum = type(TASKS.construct("pendulum_sparse"))

    def upright(self: object) -> StartStates:
        del self
        return StartStates(
            torch.full((1, 1), math.pi), torch.zeros(1, 1), torch.zeros(1, 0)
        )

    monkeypatch.setattr(pendulum, "canonical_start", upright)
    torch.manual_seed(0)
    sink = _Recorder()

    result = run(_spec(method="point", eval_every_steps=_spec().step_budget), sink)

    assert max(d.get("train/curriculum_return", 0.0) for _, d in sink.logs) > 0
    assert result.reached_success is False
    assert result.steps_to_first_success is None


# --- first success (spec section 6) -------------------------------------------------------------

Triple = tuple[
    float, float, float
]  # (success, return, reached), what Evaluator.run returns


def _run_scripted(
    monkeypatch: pytest.MonkeyPatch, script: list[Triple]
) -> tuple[train.RunResult, list[int]]:
    """Run `_spec()` with each eval returning the next triple of `script` (the last one
    repeated). Returns the result and `counter.total` at each eval, from the eval/success rows."""
    calls = iter(range(10_000))

    def scripted(self: Evaluator, policy: object) -> Triple:
        del self, policy
        return script[min(next(calls), len(script) - 1)]

    monkeypatch.setattr(train.Evaluator, "run", scripted)
    sink = _Recorder()
    result = run(_spec(), sink)
    steps = [step for step, d in sink.logs if "eval/success" in d]
    assert len(steps) >= len(script), steps  # the scenario reached every scripted eval
    return result, steps


def test_first_success_ignores_the_step0_eval(monkeypatch: pytest.MonkeyPatch) -> None:
    result, steps = _run_scripted(
        monkeypatch, [(0.5, 0, 1.0), (0.0, 0, 0.0), (0.3, 0, 1.0)]
    )

    assert steps[0] == 0
    assert result.reached_success is True and result.steps_to_first_success == steps[2]
    assert (result.success_at_start, result.best_success) == (0.5, 0.3)


def test_success_only_at_step0_is_not_reaching_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, _ = _run_scripted(monkeypatch, [(0.5, 0, 1.0), (0.0, 0, 0.0)])

    assert (result.reached_success, result.steps_to_first_success) == (False, None)
    assert (result.success_at_start, result.best_success) == (0.5, 0.0)


def test_reward_without_success_is_not_reaching_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, _ = _run_scripted(monkeypatch, [(0.0, 5.0, 1.0)])

    assert result.reached_success is False
    assert result.steps_to_first_success is None


def test_eval_still_logs_reached_reward(monkeypatch: pytest.MonkeyPatch) -> None:
    script: list[Triple] = [(0.0, 5.0, 1.0)]
    calls = iter(range(10_000))
    monkeypatch.setattr(
        train.Evaluator, "run", lambda self, policy: script[min(next(calls), 0)]
    )
    sink = _Recorder()

    run(_spec(), sink)

    reached = [d["eval/reached_reward"] for _, d in sink.logs if "eval/success" in d]
    assert reached and all(v == 1.0 for v in reached)


def test_summary_uses_the_new_keys(default_run: DefaultRun) -> None:
    result, sink = default_run

    new = {
        "reached_success",
        "steps_to_first_success",
        "success_at_start",
        "best_success",
    }
    assert new <= sink.summary_data.keys()
    assert (
        not {
            "reached_reward",
            "steps_to_first_reward",
            "ever_succeeded_share",
        }
        & sink.summary_data.keys()
    )
    assert sink.summary_data["best_success"] == pytest.approx(result.best_success)
    assert sink.summary_data["success_at_start"] == pytest.approx(
        result.success_at_start
    )


def test_ok_result_must_have_no_failure_kind(make_result: Callable[..., Any]) -> None:
    with pytest.raises(ValueError):
        make_result(status="ok", failure_kind="training")
    with pytest.raises(ValueError):
        make_result(status="failed", failure_kind=None, error="x")


def test_an_unknown_failure_kind_is_rejected(make_result: Callable[..., Any]) -> None:
    with pytest.raises(ValueError, match="'oom'"):
        make_result(status="failed", failure_kind="oom")


def test_a_failed_result_with_a_kind_is_accepted(
    make_result: Callable[..., Any],
) -> None:
    result = make_result(status="failed", failure_kind="timeout", error="timed out")

    assert (result.status, result.failure_kind) == ("failed", "timeout")


def test_an_ok_result_needs_a_fingerprint_and_a_failed_one_has_none(
    make_result: Callable[..., Any],
) -> None:
    for bad in ("", "not-hex", "ABCDEF0123456789"):
        with pytest.raises(ValueError, match="train_fingerprint"):
            make_result(status="ok", train_fingerprint=bad)
    with pytest.raises(ValueError, match="train_fingerprint"):
        make_result(status="failed", train_fingerprint="0123456789abcdef")
    assert make_result(status="failed").train_fingerprint == ""


# --- the training fingerprint (spec 5.8) ------------------------------------------------------

# 2 iterations of 64 steps, the step-0 eval and one after: the shortest run `run` accepts.
_FP_BUDGET = 128


def _fingerprinted(
    seed: int, *, method: str = "uniform"
) -> tuple[train.RunResult, _Recorder]:
    sink = _Recorder()
    return run(_spec(seed=seed, step_budget=_FP_BUDGET, method=method), sink), sink


def test_the_fingerprint_is_the_hash_of_the_logged_training_series() -> None:
    result, sink = _fingerprinted(3)
    iterations = [d for _, d in sink.logs if "ppo/policy_loss" in d]
    assert len(iterations) == 2  # guard: every iteration row, and only those

    assert result.train_fingerprint == fingerprint_rows(iterations)
    assert sink.summary_data["train_fingerprint"] == result.train_fingerprint


def test_the_same_seed_gives_the_same_fingerprint_and_another_seed_another() -> None:
    a, _ = _fingerprinted(3)
    b, _ = _fingerprinted(3)
    c, _ = _fingerprinted(4)

    assert a.train_fingerprint == b.train_fingerprint
    assert c.train_fingerprint != a.train_fingerprint


def test_run_logs_update_stats_and_diagnostics_that_share_a_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # uniform's diagnostics report buffer_size 0.0; make its update report 7.0 under the
    # same key. Both must reach the sink, neither overwriting the other.
    monkeypatch.setattr(Uniform, "update", lambda self, it, stats: {"buffer_size": 7.0})
    torch.manual_seed(0)
    sink = _Recorder()

    run(_spec(eval_every_steps=_spec().step_budget), sink)

    last = sink.logs[-1][1]
    assert last["method/buffer_size"] == pytest.approx(0.0, abs=0)
    assert last["method_update/buffer_size"] == pytest.approx(7.0, abs=0)


def test_run_propagates_exceptions() -> None:
    with pytest.raises(KeyError, match="unknown task 'nope'"):
        run(_spec(task="nope"), _Recorder())


# --- critic_value vmax ------------------------------------------------------------------------


def _critic_score(**overrides: Any) -> Any:
    task: Task = TASKS.construct("pendulum_sparse")  # pyright: ignore[reportAssignmentType] # registry is untyped
    spec = _spec(
        method="walk",
        method_kw={"R": 2},
        score="critic_value",
        score_kw={"temperature": 0.01},
        **overrides,
    )
    score = build_score(spec, task)
    assert score is not None
    return task, score


def test_critic_value_vmax_is_the_discounted_return_of_the_best_episode() -> None:
    task, score = _critic_score()

    gamma = PPO.gamma
    expected = 1.0 * (1 - gamma**task.max_steps) / (1 - gamma)
    assert score._vmax == pytest.approx(expected)  # pyright: ignore[reportAttributeAccessIssue] # private on purpose


def test_explicit_vmax_in_score_kw_is_kept() -> None:
    task: Task = TASKS.construct("pendulum_sparse")  # pyright: ignore[reportAssignmentType] # registry is untyped
    spec = _spec(
        method="walk",
        method_kw={"R": 2},
        score="critic_value",
        score_kw={"temperature": 0.01, "vmax": 7.5},
    )
    score = build_score(spec, task)
    assert score is not None
    assert score._vmax == 7.5  # pyright: ignore[reportAttributeAccessIssue] # private on purpose


def test_inverted_critic_value_gets_vmax_for_its_inner_score() -> None:
    task: Task = TASKS.construct("pendulum_sparse")  # pyright: ignore[reportAssignmentType] # registry is untyped
    spec = _spec(
        method="walk",
        method_kw={"R": 2},
        score="inverted",
        score_kw={"inner": "critic_value", "inner_kw": {"temperature": 0.01}},
    )
    assert build_score(spec, task) is not None


def test_vmax_is_rejected_for_a_task_with_no_positive_reward() -> None:
    task: Task = TASKS.construct("maze_dense")  # pyright: ignore[reportAssignmentType] # registry is untyped
    spec = _spec(
        task="maze_dense",
        method="walk",
        method_kw={"R": 2},
        score="critic_value",
        score_kw={"temperature": 0.01},
    )
    with pytest.raises(ValueError, match="reward_max"):
        build_score(spec, task)


def test_ic_success_capacity_is_read_after_the_rollout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Final-review minor. phased switches tables inside a rollout; per-IC success must use
    # the table in force after that rollout. The switch needs four stored successes, which
    # no run this short reaches, so it is forced at the first reset after training starts.
    monkeypatch.setattr(
        Phased, "_ready_to_switch", lambda self: self.ctx.counter.total > 0
    )
    seen: list[int] = []
    real = train._ic_success

    def spy(outcomes: list[Outcomes], capacity: int) -> tuple[float, float]:
        seen.append(capacity)
        return real(outcomes, capacity)

    monkeypatch.setattr(train, "_ic_success", spy)
    torch.manual_seed(0)
    sink = _Recorder()

    run(
        _spec(
            task="pendulum_dense",
            method="phased",
            eval_every_steps=_spec().step_budget,
        ),
        sink,
    )

    task: Task = TASKS.construct("pendulum_dense")  # pyright: ignore[reportAssignmentType] # registry is untyped
    first_phase = next(d["method/phase"] for _, d in sink.logs if "method/phase" in d)
    assert first_phase == 1.0
    assert seen[0] == table_capacity(task, max_trajectories=16)


# --- the reset ledger (spec section 6) ----------------------------------------------------------

# 200 vector steps: two pendulum episode lengths (max_steps 100), so every env plays at least
# one full episode after its staggered first one. One eval after step 0.
_LEDGER_BUDGET = 200 * NUM_ENVS
_LEDGER_KEYS = {
    "resets/task",
    "resets/pool",
    "resets/fallback",
    "resets/task_share",
    "episodes/task_n",
    "episodes/pool_n",
    "episodes/pool_success",
    "episodes/task_success",
    "resets/wasted_share",
}


def _ledger_spec(**overrides: Any) -> RunSpec:
    return _spec(
        step_budget=_LEDGER_BUDGET, eval_every_steps=_LEDGER_BUDGET, **overrides
    )


def test_run_logs_resets_and_episodes_by_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ends = {"all": 0, "full": 0}
    real_step = VecEnv.step

    def counting_step(self: VecEnv, action: Tensor) -> Any:
        out = real_step(self, action)
        if out.outcomes is not None and self.num_envs == NUM_ENVS:  # the training env
            ends["all"] += out.outcomes.env_ids.numel()
            ends["full"] += int(out.outcomes.full.sum())
        return out

    monkeypatch.setattr(VecEnv, "step", counting_step)
    rec = _Recorder()
    result = run(_ledger_spec(method="visited", method_kw={"p_task": 0.5}), rec)
    last = rec.last_iteration_row()
    rows = rec.iteration_rows()

    assert _LEDGER_KEYS <= last.keys()
    # `visited` has pool measures now
    assert sum(r["episodes/pool_n"] for r in rows) > 0
    assert 0.0 <= result.pool_success_share <= 1.0
    assert rec.summary_data["pool_success_share"] == result.pool_success_share
    # Every reset of the run is counted once: the initial num_envs, then one per episode end;
    # every full episode end is settled once, and no staggered (non-full) one.
    resets = sum(
        r["resets/task"] + r["resets/pool"] + r["resets/fallback"] for r in rows
    )
    episodes_settled = sum(r["episodes/task_n"] + r["episodes/pool_n"] for r in rows)
    assert ends["full"] > 0 and ends["all"] > ends["full"]  # guard: both kinds of end
    assert resets == NUM_ENVS + ends["all"]
    assert episodes_settled == ends["full"]


def test_plain_ppo_has_task_episodes_and_no_pool_share() -> None:
    rec = _Recorder()
    result = run(_ledger_spec(method="uniform"), rec)
    rows = rec.iteration_rows()

    assert math.isnan(result.pool_success_share)
    assert math.isnan(float(rec.summary_data["pool_success_share"]))
    assert sum(r["episodes/task_n"] for r in rows) > 0
    assert sum(r["resets/pool"] + r["resets/fallback"] for r in rows) == 0
    assert all(r["resets/task_share"] == 1.0 for r in rows if r["resets/task"] > 0)


@pytest.mark.parametrize("method", ["uniform", "point"])
def test_the_ledger_metrics_do_not_change_the_fingerprint(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    # Task 8: the fingerprint hashes only FINGERPRINT_KEYS, so logging the ledger's keys must
    # leave it as it was without them. `point` has pool resets only, `uniform` task resets only.
    with_ledger, sink = _fingerprinted(3, method=method)
    rows = sink.iteration_rows()
    assert _LEDGER_KEYS <= rows[-1].keys()  # guard: they were logged
    source = "resets/pool" if method == "point" else "resets/task"
    assert sum(r[source] for r in rows) > 0  # guard: the ledger counted something
    monkeypatch.setattr(train.ResetLedger, "take", lambda self: {})
    without, bare = _fingerprinted(3, method=method)
    assert not _LEDGER_KEYS & bare.last_iteration_row().keys()

    assert with_ledger.train_fingerprint == without.train_fingerprint


def test_a_pool_success_share_outside_the_unit_interval_is_refused(
    make_result: Callable[..., Any],
) -> None:
    for bad in (-0.1, 1.5, math.inf):
        with pytest.raises(ValueError, match="pool_success_share"):
            make_result(pool_success_share=bad)
    assert math.isnan(make_result(pool_success_share=math.nan).pool_success_share)


# --- training time apart from eval time (spec section 6) ----------------------------------------


class _FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _run_with_fake_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, _Recorder, _FakeClock]:
    """A run whose every eval costs 10.0 fake seconds and every PPO update 1.0."""
    c = _FakeClock()

    def slow_eval(
        self: Evaluator, policy: Callable[[Tensor], Tensor]
    ) -> tuple[float, float, float]:
        del self, policy
        c.t += 10.0
        return 0.0, 0.0, 0.0

    real_update = train.ppo_update

    def slow_update(*args: Any, **kwargs: Any) -> Any:
        c.t += 1.0
        return real_update(*args, **kwargs)

    monkeypatch.setattr(Evaluator, "run", slow_eval)
    monkeypatch.setattr(train, "ppo_update", slow_update)
    torch.manual_seed(0)
    rec = _Recorder()
    return run(_spec(), rec, clock=c), rec, c


def test_training_wall_time_excludes_every_eval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, rec, _ = _run_with_fake_clock(monkeypatch)
    rows = rec.iteration_rows()
    n_evals = sum("eval/success" in d for _, d in rec.logs)
    n_iters = len(rows)
    assert n_evals >= 2 and n_iters >= 2  # guard: the step-0 eval and a later one
    assert result.eval_wall_s == 10.0 * n_evals
    assert result.train_wall_s == 1.0 * n_iters
    assert result.wall_s == result.train_wall_s + result.eval_wall_s
    first_eval_row = next(r for r in rows if "eval/success" in r)
    assert first_eval_row["perf/train_wall_s"] == 1.0 * (rows.index(first_eval_row) + 1)
    # the step-0 eval; this row's own eval comes after
    assert first_eval_row["perf/eval_wall_s"] == 10.0
    assert rec.summary_data["train_wall_s"] == result.train_wall_s
    assert rec.summary_data["eval_wall_s"] == result.eval_wall_s


def test_every_timing_boundary_syncs_the_device_and_no_step_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    syncs: list[str] = []
    monkeypatch.setattr(train, "_sync_cuda", syncs.append)
    _, rec, _ = _run_with_fake_clock(monkeypatch)
    n_evals = sum("eval/success" in d for _, d in rec.logs)
    n_iters = len(rec.iteration_rows())

    # start and end of each eval and of each iteration, never one per step
    assert syncs == ["cpu"] * (2 * (n_evals + n_iters))


def test_sync_cuda_calls_torch_only_for_a_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []
    monkeypatch.setattr(torch.cuda, "synchronize", calls.append)

    train._sync_cuda("cpu")  # pyright: ignore[reportPrivateUsage] # the helper under test
    assert calls == []
    train._sync_cuda("cuda:0")  # pyright: ignore[reportPrivateUsage]
    assert calls == ["cuda:0"]


# --- the NaN guard (spec section 7) -------------------------------------------------------------


def _poison(
    monkeypatch: pytest.MonkeyPatch, field: str, *, at_iteration: int, dim: int = 0
) -> None:
    """Wrap `collect_rollout` so the rollout of `at_iteration` (0-based) has a NaN in `field`:
    in column `dim` of its first row for `raw_obs`, in its first cell otherwise."""
    real = train.collect_rollout
    calls = [0]

    def poisoned(*args: Any, **kwargs: Any) -> train.Rollout:
        roll = real(*args, **kwargs)
        calls[0] += 1
        if calls[0] - 1 != at_iteration:
            return roll
        bad = getattr(roll, field).clone()
        if field == "raw_obs":
            bad[0, dim] = float("nan")
        else:
            bad.view(-1)[0] = float("nan")
        return dataclasses.replace(roll, **{field: bad})

    monkeypatch.setattr(train, "collect_rollout", poisoned)


def _iteration_rows(spec: RunSpec) -> list[dict[str, float]]:
    rec = _Recorder()
    run(spec, rec)
    return rec.iteration_rows()


def test_non_finite_observation_halts_the_run_with_a_diagnosis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _poison(monkeypatch, "raw_obs", at_iteration=2, dim=1)  # NaN in obs dim 1

    with pytest.raises(NonFiniteError) as e:
        run(_spec(eval_every_steps=_spec().step_budget), _Recorder())

    d = e.value.diagnosis
    assert (d["what"], d["iteration"], d["obs_dim"]) == ("obs", 2, 1)
    assert int(d["env_steps"]) > 0
    assert {
        "max_abs_obs",
        "max_abs_qvel",
        "last_value_loss",
        "last_approx_kl",
        "last_entropy",
        "max_log_std",
    } <= d.keys()
    assert str(e.value).startswith("non-finite obs at iteration 2 (env step ")


def test_non_finite_reward_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    _poison(monkeypatch, "rewards", at_iteration=1)

    with pytest.raises(NonFiniteError) as e:
        run(_spec(), _Recorder())

    assert (e.value.diagnosis["what"], e.value.diagnosis["iteration"]) == ("reward", 1)


def test_non_finite_value_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    _poison(monkeypatch, "values", at_iteration=0)

    with pytest.raises(NonFiniteError) as e:
        run(_spec(), _Recorder())

    assert (e.value.diagnosis["what"], e.value.diagnosis["iteration"]) == ("value", 0)


def test_the_diagnosis_is_plain_values_and_fits_the_failed_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _poison(monkeypatch, "raw_obs", at_iteration=1, dim=0)

    with pytest.raises(NonFiniteError) as e:
        run(_spec(), _Recorder())

    d = e.value.diagnosis
    assert all(type(v) in (int, float, str) for v in d.values())
    assert math.isinf(float(d["max_abs_obs"]))  # the NaN is the largest |obs|
    # iteration 0's update ran, so the last losses are finite
    assert math.isfinite(float(d["last_value_loss"]))
    failed = failed_result(_spec(), str(e.value), kind="non_finite", wall_s=0.0)
    assert failed.error == str(e.value)  # not truncated


def test_non_finite_parameters_after_an_update_halt_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = train.ppo_update
    calls = [0]

    def corrupting(model: ActorCritic, *args: Any, **kwargs: Any) -> Any:
        stats = real(model, *args, **kwargs)
        calls[0] += 1
        if calls[0] == 2:
            with torch.no_grad():
                model.log_std.fill_(float("nan"))
        return stats

    monkeypatch.setattr(train, "ppo_update", corrupting)

    with pytest.raises(NonFiniteError) as e:
        run(_spec(), _Recorder())

    d = e.value.diagnosis
    assert (d["what"], d["iteration"], d["parameter"]) == ("parameters", 1, "log_std")


def test_a_non_finite_loss_in_the_run_carries_the_run_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = train.compute_gae

    def inf_returns(*args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
        adv, returns = real(*args, **kwargs)
        return adv, torch.full_like(returns, float("inf"))

    monkeypatch.setattr(train, "compute_gae", inf_returns)

    with pytest.raises(NonFiniteError) as e:
        run(_spec(), _Recorder())

    d = e.value.diagnosis
    assert (d["what"], d["iteration"], d["minibatch"]) == ("value_loss", 0, 0)
    assert d["env_steps"] == NUM_ENVS * ROLLOUT_LEN and "max_abs_qvel" in d


def test_a_clean_run_logs_the_largest_observation_and_speed(
    default_run: DefaultRun,
) -> None:
    rows = default_run[1].iteration_rows()

    assert rows  # guard: iterations ran
    assert all(
        math.isfinite(r["env/max_abs_obs"]) and math.isfinite(r["env/max_abs_qvel"])
        for r in rows
    )


def test_the_largest_observation_and_speed_are_those_of_the_rollout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = train.collect_rollout
    seen: list[tuple[float, float]] = []

    def spy(env: VecEnv, *args: Any, **kwargs: Any) -> train.Rollout:
        roll = real(env, *args, **kwargs)
        # every observation of the rollout, its final one (`next_obs`) included
        every_obs = torch.cat([roll.raw_obs, roll.next_obs])
        seen.append((float(every_obs.abs().max()), float(env.sim.qvel.abs().max())))
        return roll

    monkeypatch.setattr(train, "collect_rollout", spy)
    rows = _iteration_rows(_spec(eval_every_steps=_spec().step_budget))

    assert [(r["env/max_abs_obs"], r["env/max_abs_qvel"]) for r in rows] == seen


def test_a_simulator_that_goes_non_finite_mid_rollout_is_named_not_torchs_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The audit's acrobot case: the state goes NaN inside a rollout, and the next policy call
    # fails in torch (`Expected parameter loc`) before the rollout ends. Poison the training
    # simulator before the 4th step of iteration 1's rollout (not the evaluator's).
    real = train.collect_rollout
    rollouts = [0]

    def poisoned(env: VecEnv, *args: Any, **kwargs: Any) -> train.Rollout:
        rollouts[0] += 1
        if rollouts[0] != 2:
            return real(env, *args, **kwargs)
        real_step = env.step
        steps = [0]

        def poisoning(action: Tensor) -> Any:
            steps[0] += 1
            if steps[0] == 4:
                env.sim.qvel[0] = float("nan")
            return real_step(action)

        monkeypatch.setattr(env, "step", poisoning)
        return real(env, *args, **kwargs)

    monkeypatch.setattr(train, "collect_rollout", poisoned)

    with pytest.raises(NonFiniteError) as e:
        run(_spec(), _Recorder())

    d = e.value.diagnosis
    assert (d["what"], d["iteration"]) == ("obs", 1)
    assert math.isinf(float(d["max_abs_obs"])) and math.isinf(float(d["max_abs_qvel"]))
    assert isinstance(
        e.value.__cause__, ValueError
    )  # torch's error is kept as the cause


def test_a_non_finite_final_observation_is_named_obs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # NaN only in the rollout's last observation (`next_obs`): no policy call sees it in this
    # rollout, and the bootstrap value from it is NaN too; the obs is named, not the value.
    _poison(monkeypatch, "next_obs", at_iteration=1)

    with pytest.raises(NonFiniteError) as e:
        run(_spec(), _Recorder())

    assert (e.value.diagnosis["what"], e.value.diagnosis["iteration"]) == ("obs", 1)


def test_another_value_error_in_the_rollout_passes_through_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boom = ValueError("boom")

    def failing(*args: Any, **kwargs: Any) -> train.Rollout:
        raise boom

    monkeypatch.setattr(train, "collect_rollout", failing)

    with pytest.raises(ValueError) as e:
        run(_spec(), _Recorder())

    assert e.value is boom  # the env's obs is finite: not relabelled
