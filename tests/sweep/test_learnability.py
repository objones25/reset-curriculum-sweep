"""The learnability gate (spec 9.1): verdicts per group, the gate file, and `check_gate`."""

import dataclasses
import itertools
import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from resetsweep.sweep.learnability import (
    GATE_FORMAT,
    GATE_MIN_RISE,
    GATE_MIN_SUCCESS,
    GateRecord,
    check_gate,
    gate_settings_problems,
    gate_verdict,
)
from resetsweep.train import RunResult

MakeResult = Callable[..., RunResult]


def _ok(make_result: MakeResult, **kw: Any) -> RunResult:
    return make_result(**{"success_at_start": 0.0, **kw})


def _failed(make_result: MakeResult, kind: str) -> RunResult:
    return make_result(status="failed", failure_kind=kind, error="x")


# --- the rule ---------------------------------------------------------------------------------


def test_thresholds_are_the_specs() -> None:
    assert (GATE_MIN_SUCCESS, GATE_MIN_RISE) == (0.02, 0.02)


def test_group_passes_when_some_run_learns(make_result: MakeResult) -> None:
    v = gate_verdict(
        "maze",
        [
            ("uniform", _ok(make_result, best_success=0.0)),
            ("ball", _ok(make_result, best_success=0.4)),
        ],
    )
    assert (v.passed, v.reason, v.best_arm, v.best_success) == (
        True,
        "learned",
        "ball",
        0.4,
    )


def test_plain_ppo_alone_is_enough(make_result: MakeResult) -> None:
    assert gate_verdict(
        "maze", [("uniform", _ok(make_result, best_success=0.03))]
    ).passed


def test_one_seed_of_one_arm_is_enough(make_result: MakeResult) -> None:
    # The statistic is "some ok run", not an arm's mean: one learning seed among many passes.
    runs = [("uniform", _ok(make_result, seed=s, best_success=0.0)) for s in range(9)]
    runs.append(("uniform", _ok(make_result, seed=9, best_success=0.02)))
    v = gate_verdict("maze", runs)
    assert (v.passed, v.statistic, v.best_seed) == (True, "some_ok_run", 9)


def test_three_successes_in_512_do_not_pass(make_result: MakeResult) -> None:
    v = gate_verdict("acrobot", [("ball", _ok(make_result, best_success=3 / 512))])
    assert (v.passed, v.reason) == (False, "no_learning")


def test_success_that_was_there_before_training_does_not_pass(
    make_result: MakeResult,
) -> None:  # ramp_deceptive at step 0
    low = _ok(make_result, success_at_start=0.121, best_success=0.13)
    assert not gate_verdict("ramp", [("uniform", low)]).passed
    # 0.141 - 0.121 is 0.01999... in floats: the rise is compared as the decimals written.
    high = _ok(make_result, success_at_start=0.121, best_success=0.141)
    v = gate_verdict("ramp", [("uniform", high)])
    assert v.passed and v.best_rise == 0.02


def test_the_step_0_eval_is_never_the_runs_success(make_result: MakeResult) -> None:
    # success_at_start 0.5 is the step-0 eval; the best eval after step 0 is 0.01.
    v = gate_verdict(
        "ramp", [("uniform", _ok(make_result, success_at_start=0.5, best_success=0.01))]
    )
    assert (v.passed, v.reason, v.best_success, v.best_rise) == (
        False,
        "no_learning",
        0.01,
        -0.49,
    )
    assert v.arms[0].best_success == 0.01


def test_the_floor_and_the_rise_are_both_inclusive(make_result: MakeResult) -> None:
    at = _ok(make_result, success_at_start=0.0, best_success=0.02)
    below = _ok(make_result, success_at_start=0.0, best_success=0.0199)
    assert gate_verdict("g", [("a", at)]).passed
    assert not gate_verdict("g", [("a", below)]).passed


def test_a_failed_run_never_learns(make_result: MakeResult) -> None:
    # A failed run's scores are NaN; it is not an ok run, so it cannot pass.
    v = gate_verdict(
        "g",
        [
            ("a", _failed(make_result, "training")),
            ("b", _ok(make_result, best_success=0.0)),
        ],
    )
    assert (v.passed, v.reason) == (False, "no_learning")


def test_an_ok_run_with_a_non_finite_success_is_refused(
    make_result: MakeResult,
) -> None:
    with pytest.raises(ValueError, match="best_success"):
        gate_verdict("g", [("a", _ok(make_result, best_success=float("nan")))])


# --- failures ---------------------------------------------------------------------------------


def _storm_runs(make_result: MakeResult) -> list[tuple[str, RunResult]]:
    return [(f"a{i}", _failed(make_result, "non_finite")) for i in range(3)] + [
        (f"b{i}", _ok(make_result, best_success=0.5)) for i in range(5)
    ]


def test_failure_storm_fails_the_gate(make_result: MakeResult) -> None:
    runs = _storm_runs(make_result)
    v = gate_verdict("acrobot", runs)  # 8 arms, 3 with a failure: max(3, 2) = 3
    assert (v.passed, v.reason, v.n_arms, v.n_arms_failed) == (
        False,
        "failure_storm",
        8,
        3,
    )
    # Learning arms do not rescue a storming group, and it is never "no_learning".
    assert v.best_success == 0.5
    calm = runs[1:] + [("b5", _ok(make_result, best_success=0.5))]  # 2 of 8: no storm
    assert gate_verdict("acrobot", calm).reason == "learned"


def test_a_training_failure_counts_toward_the_storm(make_result: MakeResult) -> None:
    runs = [(f"a{i}", _failed(make_result, "training")) for i in range(3)] + [
        (f"b{i}", _ok(make_result, best_success=0.5)) for i in range(5)
    ]
    assert gate_verdict("g", runs).reason == "failure_storm"


def test_an_arm_counts_once_however_many_seeds_fail(make_result: MakeResult) -> None:
    # One arm failing every seed is that arm's failure, not a storm (spec 4.5).
    runs = [("a0", _failed(make_result, "training")) for _ in range(6)] + [
        (f"b{i}", _ok(make_result, best_success=0.5)) for i in range(7)
    ]
    v = gate_verdict("g", runs)
    assert (v.reason, v.n_arms, v.n_arms_failed, v.n_failed) == ("learned", 8, 1, 6)


def test_isolated_failures_on_different_seeds_are_not_a_storm(
    make_result: MakeResult,
) -> None:
    # Per seed level (spec 4.5, ruling R-C): 10 arms, 4 seeds, one arm fails on each seed.
    # Pooled over seeds that is 4 failing arms of 10 (>= max(3, 3)); per seed it is 1 of 10.
    runs: list[tuple[str, RunResult]] = []
    for i in range(10):
        for s in range(4):
            if i < 4 and s == i:
                runs.append((f"a{i}", make_result(seed=s, status="failed", error="x")))
            else:
                runs.append((f"a{i}", _ok(make_result, seed=s, best_success=0.5)))
    v = gate_verdict("g", runs)
    assert (v.reason, v.storm_seed, v.n_arms, v.n_arms_failed) == (
        "learned",
        None,
        10,
        1,
    )


def test_three_failing_arms_on_one_seed_are_a_storm(make_result: MakeResult) -> None:
    runs: list[tuple[str, RunResult]] = []
    for i in range(10):
        for s in range(2):
            failing = i < 3 and s == 1
            runs.append(
                (
                    f"a{i}",
                    make_result(
                        seed=s, status="failed", failure_kind="non_finite", error="x"
                    )
                    if failing
                    else _ok(make_result, seed=s, best_success=0.5),
                )
            )
    v = gate_verdict("g", runs)
    assert (v.reason, v.storm_seed, v.n_arms, v.n_arms_failed) == (
        "failure_storm",
        1,
        10,
        3,
    )


def test_a_retry_counts_on_its_base_seed(make_result: MakeResult) -> None:
    # A training failure on seed 0 and its ok retry on 1000 are one seed level: the arm had a
    # training failure there, as a sweep slot counts its first attempt.
    runs: list[tuple[str, RunResult]] = []
    for i in range(3):
        runs.append((f"a{i}", make_result(seed=0, status="failed", error="x")))
        runs.append((f"a{i}", _ok(make_result, seed=1000, best_success=0.5)))
    runs += [(f"b{i}", _ok(make_result, seed=0, best_success=0.5)) for i in range(5)]
    v = gate_verdict("g", runs)
    assert (v.reason, v.storm_seed, v.n_arms, v.n_arms_failed) == (
        "failure_storm",
        0,
        8,
        3,
    )


def test_fewer_than_8_arms_never_storm(make_result: MakeResult) -> None:
    runs = [(f"a{i}", _failed(make_result, "training")) for i in range(4)] + [
        (f"b{i}", _ok(make_result, best_success=0.5)) for i in range(3)
    ]
    assert gate_verdict("g", runs).reason == "learned"


def test_infrastructure_failures_never_count(make_result: MakeResult) -> None:
    # Three arms each lose a run to the infrastructure and are reissued; with 8 arms, 3
    # counted failures would be a storm.
    runs: list[tuple[str, RunResult]] = []
    for i, kind in enumerate(("timeout", "hang", "worker_died")):
        runs += [(f"a{i}", _failed(make_result, kind)), (f"a{i}", _ok(make_result))]
    runs += [(f"b{i}", _ok(make_result, best_success=0.5)) for i in range(5)]
    v = gate_verdict("g", runs)
    assert (v.reason, v.n_failed, v.n_infra, v.n_arms_failed) == ("learned", 0, 3, 0)


def test_arms_with_only_infrastructure_failures_are_not_counted(
    make_result: MakeResult,
) -> None:
    runs = [(f"a{i}", _failed(make_result, "timeout")) for i in range(3)] + [
        (f"b{i}", _ok(make_result, best_success=0.5)) for i in range(5)
    ]
    v = gate_verdict("g", runs)
    assert (v.reason, v.n_arms) == ("learned", 5)


def test_no_ok_runs(make_result: MakeResult) -> None:
    v = gate_verdict("g", [("a", _failed(make_result, "timeout"))])
    assert (v.passed, v.reason, v.n_ok, v.n_failed, v.n_infra) == (
        False,
        "no_ok_runs",
        0,
        0,
        1,
    )


def test_a_group_whose_runs_all_fail_is_not_no_learning(
    make_result: MakeResult,
) -> None:
    runs = [(f"a{i}", _failed(make_result, "training")) for i in range(4)]
    v = gate_verdict("g", runs)
    assert (v.passed, v.reason, v.best_arm, v.best_success) == (
        False,
        "no_ok_runs",
        None,
        None,
    )


def test_every_reason_is_reached(make_result: MakeResult) -> None:
    learned = [("a", _ok(make_result, best_success=0.5))]
    flat = [("a", _ok(make_result))]
    dead = [("a", _failed(make_result, "training"))]
    reasons = {
        gate_verdict("g", runs).reason
        for runs in (learned, flat, dead, _storm_runs(make_result))
    }
    assert reasons == {"learned", "no_learning", "no_ok_runs", "failure_storm"}


def test_an_empty_group_is_refused() -> None:
    with pytest.raises(ValueError, match="no runs"):
        gate_verdict("g", [])


# --- order and names (G1) ---------------------------------------------------------------------


def _mixed_runs(make_result: MakeResult) -> list[tuple[str, RunResult]]:
    """Ties in best_success across arms and seeds, failures of every kind."""
    out: list[tuple[str, RunResult]] = []
    for i in range(5):
        for s in range(3):
            out.append((f"m{i}", _ok(make_result, seed=s, best_success=(i % 2) * 0.25)))
    out += [
        ("m0", _failed(make_result, "training")),
        ("m1", _failed(make_result, "timeout")),
    ]
    return out


def test_the_verdict_does_not_depend_on_the_order_of_the_runs(
    make_result: MakeResult,
) -> None:
    runs = _mixed_runs(make_result)
    first = gate_verdict("g", runs)
    rng = random.Random(0)
    for _ in range(20):
        shuffled = runs[:]
        rng.shuffle(shuffled)
        assert gate_verdict("g", shuffled) == first
    # The tied best (0.25 on m1 and m3, every seed) goes to the smallest (label, seed).
    assert (first.best_arm, first.best_seed) == ("m1", 0)


def test_renaming_arms_changes_no_decision(make_result: MakeResult) -> None:
    runs = _storm_runs(make_result) + _mixed_runs(make_result)
    names = sorted({a for a, _ in runs})
    for perm in itertools.islice(itertools.permutations(range(len(names))), 30):
        rename = {n: f"x{perm[i]:02d}" for i, n in enumerate(names)}
        v = gate_verdict("g", [(rename[a], r) for a, r in runs])
        base = gate_verdict("g", runs)
        assert (v.passed, v.reason, v.n_arms, v.n_arms_failed) == (
            base.passed,
            base.reason,
            base.n_arms,
            base.n_arms_failed,
        )


def test_per_arm_numbers_carry_seed_counts(make_result: MakeResult) -> None:
    v = gate_verdict("g", _mixed_runs(make_result))
    m0, m1 = v.arms[0], v.arms[1]
    assert [a.arm for a in v.arms] == ["m0", "m1", "m2", "m3", "m4"]
    assert (m0.n_ok, m0.n_failed, m0.n_infra, m0.n_passing) == (3, 1, 0, 0)
    assert (m1.n_ok, m1.n_failed, m1.n_infra, m1.n_passing) == (3, 0, 1, 3)
    assert (m1.best_success, m1.best_rise) == (0.25, 0.25)


# --- the gate file ----------------------------------------------------------------------------

SETTINGS: dict[str, dict[str, Any]] = {
    "maze_dense": {
        "num_envs": 4096,
        "rollout_len": 24,
        "calibrated": True,
        "ppo": {"lr": 0.001, "target_kl": None},
    },
    "pendulum_dense": {
        "num_envs": 2048,
        "rollout_len": 24,
        "calibrated": False,
        "ppo": {"lr": 0.0003, "target_kl": 0.01},
    },
}


COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _record(make_result: MakeResult) -> GateRecord:
    return GateRecord(
        spec_name="learnability",
        spec_sha256="ab" * 32,
        code_commit=COMMIT,
        budget_steps=24215187,
        settings=SETTINGS,
        verdicts=(
            gate_verdict("maze", [("uniform", _ok(make_result, best_success=0.4))]),
            gate_verdict("maze_trap", [("uniform", _ok(make_result))]),
            gate_verdict(
                "pendulum_sparse", [("uniform", _ok(make_result, best_success=0.9))]
            ),
        ),
    )


@pytest.fixture
def record(make_result: MakeResult) -> GateRecord:
    return _record(make_result)


def test_gate_record_round_trips(tmp_path: Path, record: GateRecord) -> None:
    record.save(tmp_path / "g.json")
    assert GateRecord.load(tmp_path / "g.json") == record


def test_the_file_states_its_format_spec_and_rule(
    tmp_path: Path, record: GateRecord
) -> None:
    record.save(tmp_path / "g.json")
    row = json.loads((tmp_path / "g.json").read_text())
    assert (row["format"], row["spec_name"], row["spec_sha256"]) == (
        GATE_FORMAT,
        "learnability",
        "ab" * 32,
    )
    maze = row["verdicts"][0]
    assert (maze["group"], maze["reason"], maze["statistic"]) == (
        "maze",
        "learned",
        "some_ok_run",
    )
    assert (maze["min_success"], maze["min_rise"]) == (0.02, 0.02)
    assert maze["arms"][0]["arm"] == "uniform" and maze["arms"][0]["n_ok"] == 1


def test_verdicts_are_written_in_group_order(
    tmp_path: Path, make_result: MakeResult
) -> None:
    a = _record(make_result)
    b = GateRecord(
        spec_name=a.spec_name,
        spec_sha256=a.spec_sha256,
        code_commit=a.code_commit,
        budget_steps=a.budget_steps,
        settings=dict(reversed(list(SETTINGS.items()))),
        verdicts=tuple(reversed(a.verdicts)),
    )
    a.save(tmp_path / "a.json")
    b.save(tmp_path / "b.json")
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_two_verdicts_for_one_group_are_refused(make_result: MakeResult) -> None:
    v = gate_verdict("maze", [("uniform", _ok(make_result))])
    with pytest.raises(ValueError, match="maze"):
        GateRecord(
            spec_name="s",
            spec_sha256="ab" * 32,
            code_commit=None,
            budget_steps=1,
            settings={},
            verdicts=(v, v),
        )


def _saved(tmp_path: Path, record: GateRecord) -> dict[str, Any]:
    record.save(tmp_path / "g.json")
    return json.loads((tmp_path / "g.json").read_text())


def _load_row(tmp_path: Path, row: dict[str, Any]) -> GateRecord:
    (tmp_path / "bad.json").write_text(json.dumps(row))
    return GateRecord.load(tmp_path / "bad.json")


def test_the_file_states_the_commit_it_was_measured_at(
    tmp_path: Path, record: GateRecord
) -> None:
    row = _saved(tmp_path, record)
    assert (row["format"], row["code_commit"]) == (2, COMMIT)
    assert GateRecord.load(tmp_path / "g.json").code_commit == COMMIT


def test_a_gate_measured_off_the_pod_states_an_unknown_commit(
    tmp_path: Path, record: GateRecord
) -> None:
    off_pod = dataclasses.replace(record, code_commit=None)
    assert _saved(tmp_path, off_pod)["code_commit"] is None
    assert GateRecord.load(tmp_path / "g.json") == off_pod


def test_a_format_1_gate_file_is_refused_loudly(
    tmp_path: Path, record: GateRecord
) -> None:
    row = _saved(tmp_path, record)
    del row["code_commit"]
    with pytest.raises(ValueError, match="format 1 is not 2"):
        _load_row(tmp_path, {**row, "format": 1})


def test_a_gate_file_without_its_commit_is_refused(
    tmp_path: Path, record: GateRecord
) -> None:
    row = _saved(tmp_path, record)
    del row["code_commit"]
    with pytest.raises(ValueError, match="code_commit"):
        _load_row(tmp_path, row)


def test_loader_refuses_another_format(tmp_path: Path, record: GateRecord) -> None:
    for version in (0, GATE_FORMAT + 1, "1", None, 1.0, True):
        row = {**_saved(tmp_path, record), "format": version}
        with pytest.raises(ValueError, match="format"):
            _load_row(tmp_path, row)


@pytest.mark.parametrize("where", ["top", "verdict", "arm", "settings"])
def test_loader_refuses_an_unknown_field(
    tmp_path: Path, record: GateRecord, where: str
) -> None:
    row = _saved(tmp_path, record)
    target = {
        "top": row,
        "verdict": row["verdicts"][0],
        "arm": row["verdicts"][0]["arms"][0],
        "settings": row["settings"]["maze_dense"],
    }[where]
    target["surprise"] = 1
    with pytest.raises(ValueError, match="surprise"):
        _load_row(tmp_path, row)


@pytest.mark.parametrize("where", ["top", "verdict", "arm"])
def test_loader_refuses_a_missing_field(
    tmp_path: Path, record: GateRecord, where: str
) -> None:
    row = _saved(tmp_path, record)
    target, key = {
        "top": (row, "budget_steps"),
        "verdict": (row["verdicts"][0], "passed"),
        "arm": (row["verdicts"][0]["arms"][0], "n_ok"),
    }[where]
    del target[key]
    with pytest.raises(ValueError, match=key):
        _load_row(tmp_path, row)


@pytest.mark.parametrize(
    "path, value",
    [
        (("budget_steps",), 0),
        (("budget_steps",), True),
        (("spec_sha256",), "nothex"),
        (("verdicts", 0, "reason"), "luck"),
        (("verdicts", 0, "passed"), False),  # passed must agree with the reason
        (("verdicts", 0, "n_ok"), -1),
        (("verdicts", 0, "best_success"), "high"),
        (("verdicts", 0, "statistic"), "median"),
        (("verdicts", 0, "min_success"), 0.0),
        (("verdicts", 0, "storm_share"), 0.5),
        (("verdicts", 0, "storm_min_failures"), 4),
        (("verdicts", 0, "storm_min_results"), 9),
        (("verdicts", 0, "storm_seed"), "0"),
        (("verdicts", 0, "arms"), {}),
        (("settings", "maze_dense", "num_envs"), 0),
        (("settings", "maze_dense", "rollout_len"), 0),
        (("settings", "maze_dense", "calibrated"), 1),
        (("settings", "maze_dense", "calibrated"), None),
        (("settings", "maze_dense", "ppo"), []),
    ],
)
def test_loader_refuses_a_bad_value(
    tmp_path: Path, record: GateRecord, path: tuple[Any, ...], value: object
) -> None:
    row = _saved(tmp_path, record)
    target: Any = row
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises((ValueError, TypeError)):
        _load_row(tmp_path, row)


def test_loader_refuses_a_learned_verdict_with_no_passing_run(
    tmp_path: Path, record: GateRecord
) -> None:
    row = _saved(tmp_path, record)
    maze = row["verdicts"][0]
    assert maze["reason"] == "learned"
    maze["arms"][0]["n_passing"] = 0
    with pytest.raises(ValueError, match="passing"):
        _load_row(tmp_path, row)


def test_loader_refuses_a_non_finite_number(tmp_path: Path, record: GateRecord) -> None:
    text = json.dumps(_saved(tmp_path, record)).replace(
        '"best_success": 0.4', '"best_success": NaN'
    )
    assert "NaN" in text
    (tmp_path / "bad.json").write_text(text)
    with pytest.raises(ValueError, match="finite"):
        GateRecord.load(tmp_path / "bad.json")


# --- check_gate -------------------------------------------------------------------------------


def test_check_gate_admits_passes_and_drops_failures(record: GateRecord) -> None:
    admitted, problems = check_gate(
        record,
        groups=[("maze", ()), ("maze_trap", ())],
        rung1_steps=record.budget_steps,
        settings=record.settings,
    )
    assert (admitted, problems) == ([("maze", ())], [])


def test_check_gate_admits_in_label_order(record: GateRecord) -> None:
    groups = [("pendulum_sparse", ()), ("maze", ())]
    for order in (groups, groups[::-1]):
        admitted, _ = check_gate(
            record,
            groups=order,
            rung1_steps=record.budget_steps,
            settings=record.settings,
        )
        assert admitted == [("maze", ()), ("pendulum_sparse", ())]


def test_check_gate_reports_a_group_with_no_verdict(record: GateRecord) -> None:
    _, problems = check_gate(
        record,
        groups=[("cartpole_swingup_sparse", ())],
        rung1_steps=record.budget_steps,
        settings=record.settings,
    )
    assert len(problems) == 1 and "cartpole_swingup_sparse" in problems[0]


def test_check_gate_reports_a_longer_budget_once(record: GateRecord) -> None:
    _, problems = check_gate(
        record,
        groups=[("maze", ()), ("pendulum_sparse", ())],
        rung1_steps=record.budget_steps - 1,
        settings=record.settings,
    )
    assert len(problems) == 1 and "budget" in problems[0] and "stale" in problems[0]
    _, none = check_gate(
        record,
        groups=[("maze", ())],
        rung1_steps=record.budget_steps + 1,
        settings=record.settings,
    )
    assert none == []


@pytest.mark.parametrize(
    "change, word",
    [
        ({"num_envs": 3}, "num_envs"),
        ({"ppo": {"lr": 0.5, "target_kl": None}}, "ppo"),
    ],
)
def test_check_gate_names_every_task_of_a_family_whose_settings_differ(
    record: GateRecord, change: dict[str, Any], word: str
) -> None:
    settings = {**SETTINGS, "maze_dense": {**SETTINGS["maze_dense"], **change}}
    _, problems = check_gate(
        record,
        groups=[("maze", ()), ("maze_trap", ()), ("pendulum_sparse", ())],
        rung1_steps=record.budget_steps,
        settings=settings,
    )
    assert len(problems) == 1
    assert all(w in problems[0] for w in ("stale", word, "maze", "maze_trap"))
    assert "pendulum_sparse" not in problems[0]


def test_check_gate_reports_a_family_the_file_does_not_hold(record: GateRecord) -> None:
    settings = {**SETTINGS}
    del settings["pendulum_dense"]
    sweep = {**SETTINGS}
    _, problems = check_gate(
        GateRecord(
            spec_name=record.spec_name,
            spec_sha256=record.spec_sha256,
            code_commit=record.code_commit,
            budget_steps=record.budget_steps,
            settings=settings,
            verdicts=record.verdicts,
        ),
        groups=[("pendulum_sparse", ())],
        rung1_steps=record.budget_steps,
        settings=sweep,
    )
    assert len(problems) == 1 and "pendulum_sparse" in problems[0]


def test_check_gate_reads_variant_groups_by_label(make_result: MakeResult) -> None:
    rec = GateRecord(
        spec_name="s",
        spec_sha256="ab" * 32,
        code_commit=None,
        budget_steps=10,
        settings=SETTINGS,
        verdicts=(
            gate_verdict(
                "maze_trap[trap_scale=0.5]", [("u", _ok(make_result, best_success=0.5))]
            ),
        ),
    )
    group = ("maze_trap", (("trap_scale", 0.5),))
    admitted, problems = check_gate(
        rec, groups=[group], rung1_steps=10, settings=SETTINGS
    )
    assert (admitted, problems) == ([group], [])


# --- fix round 1: the deterministic settings check (ruling D2-A) -------------------------------


def _sweep_settings(num_envs: int = 4096, lr: float = 1e-3) -> dict[str, Any]:
    from dataclasses import asdict

    from resetsweep.sweep.calibration import ppo_for

    return {
        "num_envs": num_envs,
        "rollout_len": 24,
        "calibrated": True,
        "ppo": asdict(ppo_for(lr, num_envs, 24)),
    }


def _with_settings(record: GateRecord, settings: dict[str, Any]) -> GateRecord:
    return GateRecord(
        spec_name=record.spec_name,
        spec_sha256=record.spec_sha256,
        code_commit=record.code_commit,
        budget_steps=record.budget_steps,
        settings=settings,
        verdicts=record.verdicts,
    )


def _problems(record: GateRecord, **families: dict[str, Any]) -> list[str]:
    return gate_settings_problems(
        _with_settings(record, families),
        groups=[("maze", ()), ("maze_trap", ()), ("pendulum_sparse", ())],
        rollout_len=24,
        num_envs_grid=(2048, 4096, 8192),
    )


def test_settings_the_sweep_can_run_have_no_problem(record: GateRecord) -> None:
    assert (
        _problems(
            record,
            maze_dense=_sweep_settings(4096, 1e-3),
            pendulum_dense=_sweep_settings(2048, 3e-4),
        )
        == []
    )


@pytest.mark.parametrize(
    ("edit", "words"),
    [
        (lambda r: r.update(num_envs=3), ["num_envs 3", "SWEEP_NUM_ENVS_GRID"]),
        (lambda r: r.update(rollout_len=8), ["rollout_len 8", "SWEEP_ROLLOUT_LEN"]),
        (lambda r: r["ppo"].update(lr=0.5), ["ppo.lr 0.5", "LR_GRID"]),
        (lambda r: r["ppo"].update(clip=0.3), ["ppo.clip 0.3", "0.2"]),
        (lambda r: r["ppo"].update(minibatch_size=7), ["ppo.minibatch_size 7"]),
        (lambda r: r["ppo"].pop("gamma"), ["ppo fields", "gamma"]),
    ],
)
def test_each_settings_field_that_differs_is_named_with_its_family_and_tasks(
    record: GateRecord, edit: Callable[[dict[str, Any]], object], words: list[str]
) -> None:
    maze = _sweep_settings()
    edit(maze)

    problems = _problems(record, maze_dense=maze, pendulum_dense=_sweep_settings(2048))

    assert len(problems) == 1
    for w in [*words, "stale", "maze_dense", "maze", "maze_trap", "rerun"]:
        assert w in problems[0], (w, problems[0])
    assert "pendulum_sparse" not in problems[0]


@pytest.mark.parametrize("removed", ["kl_policy", "lr_min", "lr_max", "lr_factor"])
def test_a_gate_written_before_the_kl_policy_fields_is_stale(
    record: GateRecord, removed: str
) -> None:
    # Task 23 added these PPOConfig fields: a gate file written before has none of them and is
    # refused as stale, never read as if it had measured today's defaults.
    maze = _sweep_settings()
    del maze["ppo"][removed]

    problems = _problems(record, maze_dense=maze, pendulum_dense=_sweep_settings(2048))

    assert len(problems) == 1
    assert "stale" in problems[0] and "ppo fields" in problems[0]
    assert removed in problems[0]


@pytest.mark.parametrize(
    ("field", "value"),
    [("kl_policy", "off"), ("kl_policy", "adaptive_lr"), ("lr_factor", 2.0)],
)
def test_a_gate_measured_at_another_kl_policy_is_stale(
    record: GateRecord, field: str, value: object
) -> None:
    maze = _sweep_settings()
    maze["ppo"][field] = value

    problems = _problems(record, maze_dense=maze, pendulum_dense=_sweep_settings(2048))

    assert len(problems) == 1
    assert "stale" in problems[0] and f"ppo.{field} {value}" in problems[0]


def test_the_gate_records_every_ppo_field_including_the_kl_policy() -> None:
    from resetsweep.ppo.update import START_CONFIG

    ppo = _sweep_settings()["ppo"]
    assert {"kl_policy", "lr_min", "lr_max", "lr_factor"} <= ppo.keys()
    assert ppo["kl_policy"] == START_CONFIG.kl_policy == "stop"
    assert (
        json.loads(json.dumps(ppo, sort_keys=True)) == ppo
    )  # plain, deterministic data


def test_a_family_without_settings_is_a_problem(record: GateRecord) -> None:
    problems = _problems(record, maze_dense=_sweep_settings())

    assert len(problems) == 1
    assert "pendulum_dense" in problems[0] and "pendulum_sparse" in problems[0]


def test_check_gate_without_sweep_settings_does_not_compare_them(
    record: GateRecord,
) -> None:
    admitted, problems = check_gate(
        _with_settings(record, {}),
        groups=[("maze", ())],
        rung1_steps=None,
        settings=None,
    )
    assert problems == [] and admitted == [("maze", ())]
