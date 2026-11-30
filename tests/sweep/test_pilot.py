"""The pilot (spec 9.3): the pilot arm set, the TOML spec, the fixed-job scheduler, its report
and the gate record it feeds (spec 9.1). Every runner here is scripted: nothing trains."""

import hashlib
import json
import logging
import random
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from result_factory import make_result

from resetsweep.methods import METHODS
from resetsweep.ppo.update import START_CONFIG
from resetsweep.sweep.arms import arm_space
from resetsweep.sweep.learnability import GateRecord
from resetsweep.sweep.pilot import (
    PILOT_ARMS,
    PILOT_RESULTS_FILE,
    PILOT_SEED_MIN,
    PilotJob,
    PilotScheduler,
    PilotSpec,
    Variant,
    load_pilot_spec,
    pilot_arms,
    pilot_gate_record,
    pilot_report,
    pilot_run_spec,
)
from resetsweep.sweep.scheduler import (
    RETRIES,
    RETRY_SEED_OFFSET,
    SEED_STRIDE,
    ConflictingResultError,
    Job,
    RunDefaults,
    arm_key,
    spec_for,
)
from resetsweep.train import RunResult

DEFAULTS = RunDefaults(
    num_envs=4096, rollout_len=24, ppo=START_CONFIG, eval_every_steps=1000, device="cpu"
)
S0 = PILOT_SEED_MIN
SPEC = PilotSpec(
    name="t",
    budget_steps=1000,
    seeds=(S0, S0 + 1),
    groups=(("maze", ()), ("pendulum_sparse", ())),
    methods=("uniform", "ball"),
    variants=(Variant(name="default"), Variant(name="lr3e4", ppo={"lr": 0.0003})),
    gate=False,
)
SMALL = PilotSpec(
    name="s",
    budget_steps=1000,
    seeds=(S0,),
    groups=(("maze", ()),),
    methods=("uniform",),
    variants=(Variant(name="default"),),
    gate=False,
)


def _id_for(spec: PilotSpec) -> Callable[[PilotJob], str]:
    return lambda job: pilot_run_spec(job, spec, DEFAULTS).arm_id()


def _ok(spec: PilotSpec, job: Job, **kw: Any) -> RunResult:
    assert isinstance(job, PilotJob)
    return make_result(arm_id=_id_for(spec)(job), seed=job.seed, **kw)


def _failed(
    spec: PilotSpec, job: Job, *, kind: str = "training", error: str = "x"
) -> RunResult:
    assert isinstance(job, PilotJob)
    return make_result(
        arm_id=_id_for(spec)(job),
        seed=job.seed,
        status="failed",
        failure_kind=kind,
        error=error,
    )


def _drive(
    s: PilotScheduler,
    outcome: Callable[[Job], RunResult],
    *,
    batch: int = 3,
    rng: random.Random | None = None,
) -> list[Job]:
    """Run `s` to the end; with `rng`, each batch reports in a shuffled order."""
    issued: list[Job] = []
    for _ in range(10_000):
        if s.done():
            return issued
        jobs = s.next_jobs(batch)
        assert jobs, "the pilot is not done but issues nothing"
        if rng is not None:
            rng.shuffle(jobs)
        for job in jobs:
            issued.append(job)
            s.report(outcome(job))
    raise AssertionError("the pilot did not finish in 10,000 rounds")


# --- the pilot arm set ------------------------------------------------------------------------


def test_pilot_set_has_one_arm_per_method() -> None:
    arms = pilot_arms(("maze", ()))
    assert sorted(a.method for a in arms) == sorted(METHODS.names()) and len(arms) == 10
    population = ("ball", "genetic", "walk", "buffer_scored")
    assert {a.score for a in arms if a.method in population} == {"random"}
    assert set(arms) <= set(
        arm_space("rung0")
    )  # on a sparse task, arms the sweep has too


def test_pilot_arms_are_the_briefs_settings() -> None:
    assert PILOT_ARMS["uniform"] == ((), None, ())
    assert PILOT_ARMS["visited_count"] == (
        (("p_task", 0.5), ("count", "neighbour")),
        "visit_count",
        (("post_reward", "count"),),
    )
    assert PILOT_ARMS["own_success"] == (
        (("p_task", 0.5), ("order", "uniform")),
        None,
        (),
    )


@pytest.mark.parametrize(
    "task", ["pendulum_dense", "acrobot_swingup_dense", "claw", "arm_dense"]
)
def test_dense_groups_have_pilot_arms(task: str) -> None:
    arms = pilot_arms((task, ()))
    assert len(arms) == 10 and {a.task for a in arms} == {task}
    specs = [spec_for(a, seed=0, step_budget=1000, defaults=DEFAULTS) for a in arms]
    assert all(s.task == task for s in specs)


def test_an_unknown_task_has_no_pilot_arms() -> None:
    with pytest.raises(ValueError, match="nope"):
        pilot_arms(("nope", ()))


def test_pilot_arms_carry_the_groups_task_settings() -> None:
    arms = pilot_arms(("maze", (("lanes", 5),)))
    assert all(a.task_kw == (("lanes", 5),) for a in arms)


# --- the spec ---------------------------------------------------------------------------------

_TOP: dict[str, str] = {
    "name": '"baseline"',
    "budget_steps": "72645561",
    "seeds": f"[{S0}, {S0 + 1}, {S0 + 2}, {S0 + 3}, {S0 + 4}]",
    "gate": "false",
    "methods": '["uniform"]',
}
_TABLES = """
[[groups]]
task = "maze"
task_kw = { lanes = 5 }

[[groups]]
task = "arm_sparse"

[[variants]]
name = "lr3e4"
ppo = { lr = 0.0003 }
"""


def _toml(top: dict[str, str] | None = None, tables: str = _TABLES) -> str:
    lines = [f"{k} = {v}" for k, v in (top if top is not None else _TOP).items()]
    return "\n".join(lines) + "\n" + tables


def _write(tmp_path: Path, text: str, name: str = "spec.toml") -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def test_spec_loads_from_toml(tmp_path: Path) -> None:
    spec = load_pilot_spec(_write(tmp_path, _toml()))
    assert (spec.name, spec.budget_steps, spec.seeds, spec.gate, spec.methods) == (
        "baseline",
        72645561,
        (S0, S0 + 1, S0 + 2, S0 + 3, S0 + 4),
        False,
        ("uniform",),
    )
    assert spec.variants[0].ppo == {"lr": 0.0003}
    assert set(spec.groups) == {("maze", (("lanes", 5),)), ("arm_sparse", ())}
    assert len(spec.jobs()) == 2 * 1 * 1 * 5


def test_omitted_methods_and_variants_mean_the_whole_set_and_the_default(
    tmp_path: Path,
) -> None:
    top = {k: v for k, v in _TOP.items() if k != "methods"}
    spec = load_pilot_spec(_write(tmp_path, _toml(top, '[[groups]]\ntask = "maze"\n')))
    assert spec.methods is None and spec.variants == (Variant(name="default"),)
    assert len(spec.jobs()) == 10 * 5


def _with(key: str, value: str | None) -> str:
    top = dict(_TOP)
    if value is None:
        del top[key]
    else:
        top[key] = value
    return _toml(top)


@pytest.mark.parametrize(
    "key, value",
    [
        ("extra", "1"),
        ("seeds", "[]"),
        ("seeds", f"[{S0}, {S0}]"),
        ("seeds", f'["{S0}"]'),
        ("budget_steps", "0"),
        ("budget_steps", "true"),
        ("methods", '["nope"]'),
        ("methods", "[]"),
        ("methods", '["uniform", "uniform"]'),
        ("gate", '"yes"'),
        ("name", '"../evil"'),
        ("name", '""'),
        ("name", None),
        ("seeds", None),
    ],
)
def test_spec_rejects_bad_input(tmp_path: Path, key: str, value: str | None) -> None:
    with pytest.raises(ValueError):
        load_pilot_spec(_write(tmp_path, _with(key, value)))


@pytest.mark.parametrize(
    "tables",
    [
        '[[groups]]\ntask = "nope"',
        '[[groups]]\ntask = "maze"\nextra = 1',
        '[[groups]]\ntask = "pendulum_dense"\ntask_kw = { nope = 1 }',
        '[[groups]]\ntask = "maze"\ntask_kw = { lanes = [5] }',
        '[[groups]]\ntask = "maze"\n[[groups]]\ntask = "maze"',
        '[[groups]]\ntask = "maze"\n[[variants]]\nname = "v"\nppo = { nope = 1 }',
        '[[groups]]\ntask = "maze"\n[[variants]]\nname = "v"\nppo = { lr = -1.0 }',
        '[[groups]]\ntask = "maze"\n[[variants]]\nname = "v"\nppo = { lr = "fast" }',
        '[[groups]]\ntask = "maze"\n[[variants]]\nname = "v"\nppo = { epochs = 2.5 }',
        '[[groups]]\ntask = "maze"\n[[variants]]\nname = "v"\nppo = { kl_policy = "nope" }',
        '[[groups]]\ntask = "maze"\n[[variants]]\nname = "v"\nppo = { kl_policy = 1 }',
        '[[groups]]\ntask = "maze"\n[[variants]]\nname = "v"\nppo = { lr_factor = "x" }',
        '[[groups]]\ntask = "maze"\n[[variants]]\nname = "v"\nextra = 1',
        '[[groups]]\ntask = "maze"\n[[variants]]\nname = "v"\n[[variants]]\nname = "v"',
        '[[groups]]\ntask = "maze"\n[[variants]]\nname = "default"\nppo = { lr = 0.0003 }',
        '[[groups]]\ntask = "pendulum_dense"\n[[variants]]\nname = "v"\ntask_kw = { nope = 1 }',
        # a variant may add task settings, never overwrite the group's
        (
            '[[groups]]\ntask = "maze"\ntask_kw = { lanes = 5 }\n'
            '[[variants]]\nname = "v"\ntask_kw = { lanes = 3 }'
        ),
        "",  # no groups
    ],
)
def test_spec_rejects_bad_tables(tmp_path: Path, tables: str) -> None:
    with pytest.raises(ValueError):
        load_pilot_spec(_write(tmp_path, _toml(tables=tables)))


def test_spec_rejects_a_file_that_is_not_toml(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="spec.toml"):
        load_pilot_spec(_write(tmp_path, "name = "))


def test_a_gate_spec_runs_the_default_variant_only() -> None:
    # The gate file records one PPO setting per family; a variant would make it untrue.
    with pytest.raises(ValueError, match="gate"):
        replace(SPEC, gate=True)
    assert replace(SPEC, gate=True, variants=(Variant(name="default"),)).gate


# --- seeds ------------------------------------------------------------------------------------


def _sweep_seeds() -> set[int]:
    """Every seed a sweep can run: rung r slot k is 100 r + k, a retry adds 1000 a."""
    n_rungs = RETRY_SEED_OFFSET // SEED_STRIDE  # the scheduler's rung limit
    return {
        SEED_STRIDE * r + k + RETRY_SEED_OFFSET * a
        for r in range(n_rungs)
        for k in range(SEED_STRIDE)
        for a in range(RETRIES + 1)
    }


@pytest.mark.parametrize(
    "seed", [0, 1, 100, 999, 1000, 1999, PILOT_SEED_MIN - 1, PILOT_SEED_MIN + 1000]
)
def test_a_seed_outside_the_pilot_range_is_refused(seed: int) -> None:
    with pytest.raises(ValueError, match="seed"):
        replace(SPEC, seeds=(seed,))


def test_pilot_seeds_and_their_retries_never_meet_a_sweep_seed() -> None:
    pilot = {
        PILOT_SEED_MIN + k + RETRY_SEED_OFFSET * a
        for k in range(RETRY_SEED_OFFSET)
        for a in range(RETRIES + 1)
    }
    assert len(pilot) == RETRY_SEED_OFFSET * (
        RETRIES + 1
    )  # retries miss other base seeds
    assert not pilot & _sweep_seeds()


def test_every_seed_a_pilot_runs_is_outside_the_sweeps() -> None:
    spec = replace(SPEC, seeds=(S0, S0 + 999))
    s = PilotScheduler(spec, state_dir=None, arm_id_of=_id_for(spec))
    issued = _drive(
        s, lambda j: _failed(spec, j)
    )  # every run fails: every retry is issued
    seeds = {j.seed for j in issued}
    assert seeds == {S0, S0 + 999, S0 + RETRY_SEED_OFFSET, S0 + 999 + RETRY_SEED_OFFSET}
    assert not seeds & _sweep_seeds()


# --- jobs and run specs -----------------------------------------------------------------------


def test_jobs_nest_groups_arms_variants_seeds_by_stable_keys() -> None:
    jobs = SPEC.jobs()
    assert len(jobs) == 2 * 2 * 2 * 2 and all(
        j.rung == 0 and j.attempt == 0 for j in jobs
    )
    keys = [(j.arm.task, arm_key(j.arm), j.variant, j.seed) for j in jobs]
    assert keys == sorted(keys)
    shuffled = replace(
        SPEC,
        seeds=SPEC.seeds[::-1],
        groups=SPEC.groups[::-1],
        methods=("ball", "uniform"),
        variants=SPEC.variants[::-1],
    )
    assert shuffled.jobs() == jobs and shuffled.digest() == SPEC.digest()


def test_the_digest_changes_with_the_experiment() -> None:
    assert replace(SPEC, budget_steps=1001).digest() != SPEC.digest()
    assert replace(SPEC, methods=None).digest() != SPEC.digest()
    assert len(SPEC.digest()) == 64


def test_variant_changes_the_run_spec_and_the_arm_id() -> None:
    a, b = (
        pilot_run_spec(j, SPEC, DEFAULTS)
        for j in SPEC.jobs()
        if j.arm.method == "uniform" and j.arm.task == "maze" and j.seed == S0
    )
    assert (a.ppo.lr, b.ppo.lr) == (START_CONFIG.lr, 0.0003)
    assert a.arm_id() != b.arm_id()
    assert replace(b, ppo=START_CONFIG).arm_id() == a.arm_id()  # nothing else differs


def test_a_variants_task_settings_are_added_to_the_groups() -> None:
    spec = replace(
        SMALL,
        groups=(("maze_trap", ()),),
        variants=(Variant(name="half", task_kw={"trap_scale": 0.5}),),
    )
    (job,) = spec.jobs()
    run = pilot_run_spec(job, spec, DEFAULTS)
    assert run.task_kw == {"trap_scale": 0.5} and job.arm.task_kw == ()


def test_run_spec_refuses_a_job_of_another_spec() -> None:
    (job,) = SMALL.jobs()
    with pytest.raises(ValueError):
        pilot_run_spec(replace(job, step_budget=999), SMALL, DEFAULTS)
    with pytest.raises(ValueError):
        pilot_run_spec(replace(job, variant="nope"), SMALL, DEFAULTS)


# --- the scheduler ----------------------------------------------------------------------------


def test_pilot_scheduler_issues_every_job_once() -> None:
    s = PilotScheduler(SPEC, state_dir=None, arm_id_of=_id_for(SPEC))
    seen = _drive(s, lambda j: _ok(SPEC, j))
    assert len(seen) == len(SPEC.jobs()) == len(set(seen))
    assert all(s.is_live(j) for j in seen) and s.done()
    assert s.next_jobs(5) == []
    s.promotions()  # nothing to do
    assert len(s.results()) == len(seen)


def test_a_training_failure_is_retried_once_on_seed_plus_1000() -> None:
    s = PilotScheduler(SMALL, state_dir=None, arm_id_of=_id_for(SMALL))
    issued = _drive(s, lambda j: _failed(SMALL, j, kind="training"))
    assert [(j.seed, j.attempt) for j in issued] == [(S0, 0), (S0 + 1000, 0)]


def test_a_retry_that_succeeds_ends_the_slot() -> None:
    s = PilotScheduler(SMALL, state_dir=None, arm_id_of=_id_for(SMALL))
    issued = _drive(s, lambda j: _failed(SMALL, j) if j.seed == S0 else _ok(SMALL, j))
    assert [j.seed for j in issued] == [S0, S0 + 1000]


def test_a_non_finite_failure_is_not_retried() -> None:
    s = PilotScheduler(SMALL, state_dir=None, arm_id_of=_id_for(SMALL))
    issued = _drive(s, lambda j: _failed(SMALL, j, kind="non_finite"))
    assert [(j.seed, j.attempt) for j in issued] == [(S0, 0)]


@pytest.mark.parametrize("kind", ["timeout", "hang", "worker_died", "killed"])
def test_an_infrastructure_failure_is_reissued_on_its_seed_at_most_twice(
    kind: str,
) -> None:
    s = PilotScheduler(SMALL, state_dir=None, arm_id_of=_id_for(SMALL))
    issued = _drive(s, lambda j: _failed(SMALL, j, kind=kind))
    assert [(j.seed, j.attempt) for j in issued] == [(S0, 0), (S0, 1), (S0, 2)]


def test_an_infrastructure_reissue_does_not_use_the_training_retry() -> None:
    s = PilotScheduler(SMALL, state_dir=None, arm_id_of=_id_for(SMALL))

    def outcome(j: Job) -> RunResult:
        return _failed(
            SMALL, j, kind="timeout" if (j.seed, j.attempt) == (S0, 0) else "training"
        )

    issued = _drive(s, outcome)
    assert [(j.seed, j.attempt) for j in issued] == [(S0, 0), (S0, 1), (S0 + 1000, 0)]


def test_a_running_job_is_not_issued_twice() -> None:
    s = PilotScheduler(SMALL, state_dir=None, arm_id_of=_id_for(SMALL))
    assert len(s.next_jobs(5)) == 1 and s.next_jobs(5) == [] and not s.done()


def test_identical_late_results_are_ignored_and_different_ones_refused() -> None:
    s = PilotScheduler(SMALL, state_dir=None, arm_id_of=_id_for(SMALL))
    (job,) = s.next_jobs(1)
    s.report(_ok(SMALL, job))
    s.report(_ok(SMALL, job))
    assert len(s.results()) == 1
    with pytest.raises(ConflictingResultError):
        s.report(_ok(SMALL, job, auc=0.5))
    with pytest.raises(ValueError, match="no"):
        s.report(make_result(arm_id="elsewhere", seed=S0))


def test_an_ok_result_with_a_non_finite_auc_is_refused() -> None:
    s = PilotScheduler(SMALL, state_dir=None, arm_id_of=_id_for(SMALL))
    (job,) = s.next_jobs(1)
    with pytest.raises(ValueError, match="auc"):
        s.report(_ok(SMALL, job, auc=float("nan")))
    s.report(_ok(SMALL, job))  # the job is still running
    assert s.done()


def test_two_jobs_with_one_arm_id_are_refused() -> None:
    # A variant equal to the default runs the same RunSpec: the results would collide.
    spec = replace(
        SMALL,
        variants=(
            Variant(name="default"),
            Variant(name="same", ppo={"lr": START_CONFIG.lr}),
        ),
    )
    with pytest.raises(ValueError, match="arm id"):
        PilotScheduler(spec, state_dir=None, arm_id_of=_id_for(spec))


def test_states_has_one_entry_per_pilot_arm() -> None:
    s = PilotScheduler(SPEC, state_dir=None, arm_id_of=_id_for(SPEC))
    assert len(s.states()) == 4 and {st.status for st in s.states()} == {"active"}
    _drive(s, lambda j: _ok(SPEC, j))
    assert {st.status for st in s.states()} == {"final"}
    assert all(len(st.results) == 4 and st.rung == 0 for st in s.states())


# --- resume -----------------------------------------------------------------------------------


def test_pilot_scheduler_resumes_without_rerunning(tmp_path: Path) -> None:
    ids = _id_for(SPEC)
    s = PilotScheduler(SPEC, state_dir=tmp_path, arm_id_of=ids)
    first = s.next_jobs(2)
    for job in first:
        s.report(_ok(SPEC, job))
    again = PilotScheduler(SPEC, state_dir=tmp_path, arm_id_of=ids)
    assert len(again.results()) == 2
    rest = again.next_jobs(1000)
    assert not set(rest) & set(first) and len(rest) == len(SPEC.jobs()) - 2


def test_a_resumed_pilot_issues_the_retry_next(tmp_path: Path) -> None:
    ids = _id_for(SMALL)
    s = PilotScheduler(SMALL, state_dir=tmp_path, arm_id_of=ids)
    (job,) = s.next_jobs(1)
    s.report(_failed(SMALL, job))
    again = PilotScheduler(SMALL, state_dir=tmp_path, arm_id_of=ids)
    assert [(j.seed, j.attempt) for j in again.next_jobs(5)] == [(S0 + 1000, 0)]


def test_a_job_running_when_the_pilot_stopped_runs_again(tmp_path: Path) -> None:
    ids = _id_for(SMALL)
    s = PilotScheduler(SMALL, state_dir=tmp_path, arm_id_of=ids)
    (job,) = s.next_jobs(1)
    s.save()
    again = PilotScheduler(SMALL, state_dir=tmp_path, arm_id_of=ids)
    assert again.next_jobs(5) == [job]


def test_the_results_file_names_each_job(tmp_path: Path) -> None:
    s = PilotScheduler(SMALL, state_dir=tmp_path, arm_id_of=_id_for(SMALL))
    (job,) = s.next_jobs(1)
    s.report(_failed(SMALL, job, kind="timeout"))
    (line,) = (tmp_path / PILOT_RESULTS_FILE).read_text().splitlines()
    row = json.loads(line)
    assert (
        row["group"],
        row["arm"],
        row["variant"],
        row["slot_seed"],
        row["attempt"],
    ) == (
        "maze",
        "maze/uniform/-",
        "default",
        S0,
        0,
    )
    assert row["result"]["failure_kind"] == "timeout"


def test_a_torn_last_line_is_dropped_and_its_job_reruns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    ids = _id_for(SMALL)
    s = PilotScheduler(SMALL, state_dir=tmp_path, arm_id_of=ids)
    (job,) = s.next_jobs(1)
    s.report(_ok(SMALL, job))
    path = tmp_path / PILOT_RESULTS_FILE
    path.write_text(path.read_text()[:-20])
    with caplog.at_level(logging.WARNING):
        again = PilotScheduler(SMALL, state_dir=tmp_path, arm_id_of=ids)
    assert "torn" in caplog.text and again.results() == []
    assert again.next_jobs(5) == [job] and path.read_text() == ""


def test_a_bad_line_before_the_last_is_refused(tmp_path: Path) -> None:
    ids = _id_for(SPEC)
    s = PilotScheduler(SPEC, state_dir=tmp_path, arm_id_of=ids)
    for job in s.next_jobs(2):
        s.report(_ok(SPEC, job))
    path = tmp_path / PILOT_RESULTS_FILE
    first, second = path.read_text().splitlines()
    path.write_text(first[:-5] + "\n" + second + "\n")
    with pytest.raises(ValueError, match="line 1"):
        PilotScheduler(SPEC, state_dir=tmp_path, arm_id_of=ids)


def test_results_of_another_spec_are_refused(tmp_path: Path) -> None:
    s = PilotScheduler(SPEC, state_dir=tmp_path, arm_id_of=_id_for(SPEC))
    (job,) = s.next_jobs(1)
    s.report(_ok(SPEC, job))
    other = replace(SPEC, groups=(("pendulum_sparse", ()),))
    with pytest.raises(ValueError, match="no job"):
        PilotScheduler(other, state_dir=tmp_path, arm_id_of=_id_for(other))


def test_results_under_a_changed_arm_id_are_refused(tmp_path: Path) -> None:
    s = PilotScheduler(SMALL, state_dir=tmp_path, arm_id_of=_id_for(SMALL))
    (job,) = s.next_jobs(1)
    s.report(_ok(SMALL, job))
    other = replace(DEFAULTS, num_envs=2048)
    with pytest.raises(ValueError, match="arm id"):
        PilotScheduler(
            SMALL,
            state_dir=tmp_path,
            arm_id_of=lambda j: pilot_run_spec(j, SMALL, other).arm_id(),
        )


# --- the report -------------------------------------------------------------------------------


def test_pilot_report_lists_failures_with_their_kind() -> None:
    job = SPEC.jobs()[0]
    rep = pilot_report(
        SPEC,
        [
            (
                job,
                _failed(
                    SPEC, job, kind="non_finite", error="nan in obs at iteration 7"
                ),
            )
        ],
    )
    assert rep["rows"][0]["failures"] == [
        {"seed": job.seed, "kind": "non_finite", "error": "nan in obs at iteration 7"}
    ]
    assert (rep["name"], rep["budget_steps"], rep["spec_sha256"]) == (
        "t",
        1000,
        SPEC.digest(),
    )


def test_pilot_report_has_a_row_per_group_arm_and_variant() -> None:
    s = PilotScheduler(SPEC, state_dir=None, arm_id_of=_id_for(SPEC))

    def outcome(j: Job) -> RunResult:
        return _ok(
            SPEC,
            j,
            auc=0.25,
            best_success=0.5,
            success_at_start=0.125,
            reached_success=True,
            steps_to_first_success=300,
        )

    _drive(s, outcome)
    rep = pilot_report(SPEC, s.results())
    assert len(rep["rows"]) == 2 * 2 * 2
    row = rep["rows"][0]
    assert (row["group"], row["variant"]) == ("maze", "default")
    assert row["seeds"] == [S0, S0 + 1] and row["aucs"] == [0.25, 0.25]
    assert row["best_success"] == [0.5, 0.5] and row["success_at_start"] == [
        0.125,
        0.125,
    ]
    assert row["steps_to_first_success"] == [300, 300] and row["failures"] == []


# --- the gate record --------------------------------------------------------------------------

GATE_SETTINGS: dict[str, dict[str, Any]] = {
    family: {
        "num_envs": 4096,
        "rollout_len": 24,
        "calibrated": True,
        "ppo": {"lr": START_CONFIG.lr},
    }
    for family in ("maze_dense", "acrobot_swingup_dense", "pendulum_dense")
}
_GATE_TOML = """
name = "gate"
budget_steps = 1000
gate = true
seeds = {seeds}
methods = {methods}
{groups}
"""
_GATE_GROUPS = [
    '[[groups]]\ntask = "maze"',
    '[[groups]]\ntask = "maze_trap"',
    '[[groups]]\ntask = "acrobot_swingup_sparse"',
    '[[groups]]\ntask = "pendulum_sparse"',
    '[[groups]]\ntask = "maze_trap"\ntask_kw = { trap_scale = 0.5 }',
]


def _gate_spec(tmp_path: Path, rng: random.Random | None, name: str) -> PilotSpec:
    methods = sorted(METHODS.names())
    groups = list(_GATE_GROUPS)
    seeds = [S0, S0 + 1]
    if rng is not None:
        rng.shuffle(methods)
        rng.shuffle(groups)
        rng.shuffle(seeds)
    text = _GATE_TOML.format(
        seeds=json.dumps(seeds), methods=json.dumps(methods), groups="\n".join(groups)
    )
    return load_pilot_spec(_write(tmp_path, text, name))


def _scripted(spec: PilotSpec) -> Callable[[Job], RunResult]:
    """An outcome from the job's identity only (task, method, seed, attempt): never from the
    order it was issued or reported in."""

    def outcome(job: Job) -> RunResult:
        assert isinstance(job, PilotJob)
        task, method = job.arm.task, job.arm.method
        coin = int(hashlib.sha256(f"{method}@{job.seed}".encode()).hexdigest(), 16) % 4
        if task == "acrobot_swingup_sparse" and method in ("ball", "genetic", "walk"):
            return _failed(spec, job, kind="non_finite")  # 3 of 10 arms: a storm
        if task == "pendulum_sparse" and job.attempt == 0 and coin == 1:
            return _failed(spec, job, kind="timeout")  # reissued; never counted
        if task == "pendulum_sparse" and method == "walk" and job.seed < S0 + 1000:
            return _failed(spec, job, kind="training")  # 1 arm: its retry succeeds
        learns = task in ("maze", "pendulum_sparse") or (
            job.arm.task_kw and method == "ball"
        )
        # Ties on purpose: many arms share the best success.
        return _ok(
            spec, job, best_success=0.25 if learns else 0.0, success_at_start=0.0
        )

    return outcome


def _gate_file(
    tmp_path: Path, spec: PilotSpec, rng: random.Random | None, name: str
) -> bytes:
    s = PilotScheduler(spec, state_dir=None, arm_id_of=_id_for(spec))
    _drive(s, _scripted(spec), batch=17, rng=rng)
    results = s.results()
    if rng is not None:
        rng.shuffle(results)
    record = pilot_gate_record(spec, results, settings=GATE_SETTINGS, code_commit=None)
    record.save(tmp_path / name)
    return (tmp_path / name).read_bytes()


def test_the_gate_file_is_identical_for_shuffled_methods_groups_and_arrival(
    tmp_path: Path,
) -> None:
    base_spec = _gate_spec(tmp_path, None, "a.toml")
    base = _gate_file(tmp_path, base_spec, None, "a.json")
    record = GateRecord.load(tmp_path / "a.json")
    reasons = {v.group: v.reason for v in record.verdicts}
    assert (
        reasons
        == {  # the scenario reaches three verdicts, with ties among the learners
            "acrobot_swingup_sparse": "failure_storm",
            "maze": "learned",
            "maze_trap": "no_learning",
            "maze_trap[trap_scale=0.5]": "learned",
            "pendulum_sparse": "learned",
        }
    )
    for i in range(4):
        rng = random.Random(i)
        spec = _gate_spec(tmp_path, rng, f"s{i}.toml")
        assert spec.methods != base_spec.methods or spec.groups != base_spec.groups
        assert _gate_file(tmp_path, spec, rng, f"s{i}.json") == base


def test_the_gate_record_is_rebuilt_from_the_stored_results(tmp_path: Path) -> None:
    spec = _gate_spec(tmp_path, None, "a.toml")
    s = PilotScheduler(spec, state_dir=tmp_path, arm_id_of=_id_for(spec))
    _drive(s, _scripted(spec), batch=7, rng=random.Random(3))
    live = pilot_gate_record(
        spec, s.results(), settings=GATE_SETTINGS, code_commit=None
    )
    stored = PilotScheduler(spec, state_dir=tmp_path, arm_id_of=_id_for(spec))
    assert (
        pilot_gate_record(
            spec, stored.results(), settings=GATE_SETTINGS, code_commit=None
        )
        == live
    )
    assert (live.spec_name, live.spec_sha256, live.budget_steps) == (
        "gate",
        spec.digest(),
        1000,
    )


def test_the_gate_record_needs_a_gate_spec_and_every_familys_settings() -> None:
    with pytest.raises(ValueError, match="gate"):
        pilot_gate_record(SPEC, [], settings=GATE_SETTINGS, code_commit=None)
    spec = replace(SMALL, gate=True)
    with pytest.raises(ValueError, match="maze_dense"):
        pilot_gate_record(spec, [], settings={}, code_commit=None)


def test_a_group_with_no_result_has_no_verdict_to_give() -> None:
    spec = replace(SMALL, gate=True)
    with pytest.raises(ValueError, match="maze"):
        pilot_gate_record(spec, [], settings=GATE_SETTINGS, code_commit=None)


def test_a_variant_may_set_the_kl_policy(tmp_path: Path) -> None:
    tables = (
        '[[groups]]\ntask = "maze"\n[[variants]]\nname = "off"\n'
        'ppo = { kl_policy = "off" }\n[[variants]]\nname = "adaptive"\n'
        'ppo = { kl_policy = "adaptive_lr", lr = 0.0003 }'
    )
    spec = load_pilot_spec(_write(tmp_path, _toml(tables=tables)))
    by_name = {v.name: v.ppo for v in spec.variants}
    assert by_name == {
        "off": {"kl_policy": "off"},
        "adaptive": {"kl_policy": "adaptive_lr", "lr": 0.0003},
    }
    (job, *_) = spec.jobs()
    policies = {
        pilot_run_spec(j, spec, DEFAULTS).ppo.kl_policy
        for j in spec.jobs()
        if j.seed == job.seed
    }
    assert policies == {"off", "adaptive_lr"}


# --- task 11: the committed pilot specs (spec 10) ----------------------------------------------

REPO = Path(__file__).resolve().parents[2]
# name -> jobs: groups x pilot arms x variants x seeds. Ruling F5: task 23 adds the
# `kl_policy` variants (baseline: default and adaptive_lr; ppo_tuning: two learning rates x
# stop, adaptive_lr, off); task 24 adds baseline's `action_cost` variants (ppo_tuning has none:
# its spec crosses the learning rates and the KL policies only, and ramp takes no cost).
COMMITTED_SPECS = {
    "learnability": 14 * 10 * 1 * 3,
    "r0_budget": 11 * 10 * 1 * 2,
    "acrobot_nan": 2 * 2 * 1 * 3,
    "baseline": 5 * 1 * 4 * 5,
    "dead_tasks": 5 * 10 * 1 * 2,
    "dense_controls": 2 * 1 * 1 * 5,
    "ppo_tuning": 12 * 1 * 6 * 3,
}


def test_every_committed_pilot_spec_is_tested() -> None:
    assert sorted(p.stem for p in (REPO / "pilots").glob("*.toml")) == sorted(
        COMMITTED_SPECS
    )


@pytest.mark.parametrize(("name", "n_jobs"), sorted(COMMITTED_SPECS.items()))
def test_committed_pilot_specs_load(name: str, n_jobs: int) -> None:
    spec = load_pilot_spec(REPO / "pilots" / f"{name}.toml")

    assert spec.name == name  # sweep-launch names the pod's state dir after it
    assert len(spec.jobs()) == n_jobs


def test_the_learnability_pilot_gates_every_group_the_sweep_asks_for() -> None:
    from resetsweep.sweep.arms import SPARSE_TASKS, variant_groups

    spec = load_pilot_spec(REPO / "pilots" / "learnability.toml")

    assert spec.gate and spec.methods is None
    assert set(spec.groups) == {(t, ()) for t in SPARSE_TASKS} | set(variant_groups())
    # controller ruling on the review of task 10: at 8.07M steps arm_sparse, maze and
    # maze_infeasible read no_learning; one lucky run decides cartpole and maze_coinflip at
    # low budgets
    assert spec.budget_steps >= 24_215_187
    assert len(spec.seeds) >= 3


@pytest.mark.parametrize(
    ("name", "gate"),
    [("learnability", True), ("dead_tasks", True), ("r0_budget", False)],
)
def test_which_committed_specs_write_a_gate_file(name: str, gate: bool) -> None:
    assert load_pilot_spec(REPO / "pilots" / f"{name}.toml").gate is gate


def test_ppo_tuning_crosses_the_learning_rates_with_every_kl_policy() -> None:
    spec = load_pilot_spec(REPO / "pilots" / "ppo_tuning.toml")
    settings = {
        (v.ppo.get("lr"), v.ppo.get("kl_policy", "stop")) for v in spec.variants
    }
    assert settings == {
        (lr, policy)
        for lr in (0.001, 0.0003)
        for policy in ("stop", "adaptive_lr", "off")
    }


def test_baseline_crosses_the_action_cost_with_the_kl_policy() -> None:
    spec = load_pilot_spec(REPO / "pilots" / "baseline.toml")
    assert {v.name: (dict(v.ppo), dict(v.task_kw)) for v in spec.variants} == {
        "default": ({}, {}),
        "no_action_cost": ({}, {"action_cost": 0.0}),
        "adaptive_lr": ({"kl_policy": "adaptive_lr"}, {}),
        "adaptive_lr_no_action_cost": (
            {"kl_policy": "adaptive_lr"},
            {"action_cost": 0.0},
        ),
    }
