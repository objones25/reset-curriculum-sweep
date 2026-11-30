"""Successive-rung scheduler (spec section 7, controller rulings for Task 22; audit fixes spec 4).

Hand-computed values are worked in the comments next to each assertion. Results are fed in
through the public `next_jobs` / `report` loop; arm ids come from a deterministic fake
(`_arm_id`), except in the cross-process test, which uses the real `spec_for(...).arm_id()`.
"""

import copy
import hashlib
import json
import math
import os
import random
import shutil
import stat
import subprocess
import sys
import tempfile
import weakref
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from result_factory import make_result

from resetsweep.ppo.update import START_CONFIG
from resetsweep.sweep import scheduler as scheduler_module
from resetsweep.sweep.arms import Arm, arm_space
from resetsweep.sweep.decisions import Decision
from resetsweep.sweep.pool import failed_result
from resetsweep.sweep.scheduler import (
    PROTECTED_METHODS,
    RETRY_SEED_OFFSET,
    ConflictingResultError,
    GroupKey,
    Job,
    RunDefaults,
    Scheduler,
    SchedulerConfig,
    StaleResultError,
    UnknownJobResultError,
    arm_key,
    group_of,
    spec_for,
)
from resetsweep.train import RunResult

TASK_A = "acrobot_swingup_sparse"
TASK_B = "arm_sparse"
BUDGETS = (10, 30, 90)
LIVE = {"active", "promoted", "final"}


def _arms(task: str) -> list[Arm]:
    """uniform, point and 6 others (phased + 5 visited) on `task`, in arm_space order."""
    keep = ("uniform", "point", "visited", "phased")
    return [a for a in arm_space("rung0") if a.task == task and a.method in keep]


def _arm(task: str, label_tail: str) -> Arm:
    (match,) = [a for a in arm_space("rung0") if a.label() == f"{task}/{label_tail}"]
    return match


UNIFORM_A = _arm(TASK_A, "uniform/-")
POINT_A = _arm(TASK_A, "point/-")
V00_A = _arm(TASK_A, "visited[p_task=0.0]/-")
V02_A = _arm(TASK_A, "visited[p_task=0.2]/-")
V05_A = _arm(TASK_A, "visited[p_task=0.5]/-")
SMALL_A = [UNIFORM_A, POINT_A, V00_A, V02_A, V05_A]
WALK_MAZE = _arm("maze", "walk[p_task=0.5]/rnd")
MAZE_TRIO = [_arm("maze", "uniform/-"), _arm("maze", "point/-"), WALK_MAZE]


def _arm_id(arm: Arm, step_budget: int) -> str:
    return hashlib.sha256(f"{arm.label()}@{step_budget}".encode()).hexdigest()[:16]


_CONFIG = SchedulerConfig(rung_budgets=BUDGETS, tie_seed=7)


def _new(tmp_path: Path | None, arms: list[Arm], **cfg: Any) -> Scheduler:
    """A scheduler on BUDGETS with tie_seed 7 (pre-flight ruling F2); `cfg` overrides."""
    config = SchedulerConfig(**{"rung_budgets": BUDGETS, "tie_seed": 7, **cfg})
    return Scheduler(arms=arms, config=config, state_dir=tmp_path, arm_id_of=_arm_id)


def _fp(text: str) -> str:
    """A well-formed training fingerprint (16 hex characters) standing for `text`."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _result(
    job: Job, auc: float, *, status: str = "ok", fingerprint: str | None = None
) -> RunResult:
    """`fingerprint` names the training series (hashed with `_fp`, then paired with the seed,
    so equal names on one seed train identically); None gives the factory's own, distinct
    per arm and seed."""
    extra = (
        {}
        if fingerprint is None or status != "ok"
        else {"train_fingerprint": _fp(f"{fingerprint}@{job.seed}")}
    )
    return make_result(
        arm_id=_arm_id(job.arm, job.step_budget),
        seed=job.seed,
        auc=auc,
        status=status,
        error=None if status == "ok" else "CUDA OOM",
        final_success=auc,
        env_steps_train=job.step_budget,
        wall_s=1.0,
        **extra,
    )


AucOf = Callable[[Job], float]


def _step(
    s: Scheduler,
    k: int,
    auc_of: AucOf,
    *,
    fingerprint_of: Callable[[Job], str] | None = None,
) -> list[Job]:
    jobs = s.next_jobs(k)
    for job in jobs:
        fp = None if fingerprint_of is None else fingerprint_of(job)
        s.report(_result(job, auc_of(job), fingerprint=fp))
    return jobs


def _by_label(aucs: dict[str, float], default: float = 0.0) -> AucOf:
    return lambda job: aucs.get(job.arm.label(), default)


def _rung_aucs(s: Scheduler, arm: Arm, rung: int) -> list[float]:
    rid = _arm_id(arm, BUDGETS[rung])
    return [r.auc for r in s.state(arm).results if r.arm_id == rid and r.status == "ok"]


def _finish_rung0_small(tmp_path: Path) -> Scheduler:
    """SMALL_A through rung 0 with V00_A on top: rung 1 on task A is uniform, point, V00_A."""
    s = _new(tmp_path, SMALL_A)
    _step(s, 100, _by_label({V00_A.label(): 0.9, V02_A.label(): 0.2}))
    s.promotions()
    return s


# --- rung 0 ------------------------------------------------------------------------------------


def test_promote_top_third_per_task(tmp_path: Path) -> None:
    arms = _arms(TASK_A) + _arms(TASK_B)
    s = _new(tmp_path, arms)
    # 6 non-protected arms per task -> ceil(6/3) = 2 promoted per task, plus uniform and point.
    aucs = {
        f"{TASK_A}/visited[p_task=0.8]/-": 0.7,
        f"{TASK_A}/phased[p_task=0.5]/-": 0.6,
        f"{TASK_A}/visited[p_task=0.2]/-": 0.5,
        f"{TASK_B}/visited[p_task=0.0]/-": 0.4,
        f"{TASK_B}/visited[p_task=1.0]/-": 0.3,
        f"{TASK_B}/visited[p_task=0.5]/-": 0.1,
    }
    _step(s, 100, _by_label(aucs))

    s.promotions()

    at_rung1 = {a.label() for a in arms if s.state(a).rung == 1}
    assert at_rung1 == {
        f"{TASK_A}/visited[p_task=0.8]/-",
        f"{TASK_A}/phased[p_task=0.5]/-",
        f"{TASK_A}/uniform/-",
        f"{TASK_A}/point/-",
        f"{TASK_B}/visited[p_task=0.0]/-",
        f"{TASK_B}/visited[p_task=1.0]/-",
        f"{TASK_B}/uniform/-",
        f"{TASK_B}/point/-",
    }


def test_promotion_sets_statuses(tmp_path: Path) -> None:
    s = _finish_rung0_small(tmp_path)

    statuses = {a.label(): (s.state(a).rung, s.state(a).status) for a in SMALL_A}

    assert statuses == {
        UNIFORM_A.label(): (1, "promoted"),
        POINT_A.label(): (1, "promoted"),
        V00_A.label(): (1, "promoted"),
        V02_A.label(): (0, "pruned"),
        V05_A.label(): (0, "pruned"),
    }


def _finish_rung0_two_groups(tmp_path: Path) -> Scheduler:
    """SMALL_A plus uniform/point/walk on maze through rung 0. Rung 1 holds task A (uniform,
    point, V00_A), maze (uniform, point, walk at p_task 0.5/0.2/0.8) and the maze[lanes=5]
    variant group (uniform, point, walk), all with no results yet."""
    s = _new(tmp_path, SMALL_A + MAZE_TRIO)
    _step(s, 100, _by_label({V00_A.label(): 0.9, V02_A.label(): 0.2}))
    s.promotions()
    return s


def test_rung0_promotion_adds_rung1_expansion_arms(tmp_path: Path) -> None:
    s = _new(tmp_path, MAZE_TRIO)
    _step(s, 100, _by_label({}))
    s.promotions()
    expected = arm_space("rung1_expand", survivors=[WALK_MAZE])

    added = [st for st in s.states() if st.arm not in MAZE_TRIO]

    assert [st.arm for st in added] == expected
    assert {(st.rung, st.status, len(st.results)) for st in added} == {(1, "active", 0)}


def test_expansion_arms_get_rung1_seeds(tmp_path: Path) -> None:
    s = _new(tmp_path, MAZE_TRIO)
    _step(s, 100, _by_label({}))
    expanded = set(arm_space("rung1_expand", survivors=[WALK_MAZE]))
    assert expanded

    jobs = s.next_jobs(1000)

    seeds = {(j.arm, j.seed) for j in jobs if j.arm in expanded}
    assert seeds == {(a, seed) for a in expanded for seed in (100, 101, 102)}
    assert {j.rung for j in jobs} == {1}


# --- pruning -----------------------------------------------------------------------------------


def test_uniform_and_point_never_pruned(tmp_path: Path) -> None:
    s = _finish_rung0_small(tmp_path)
    jobs = {(j.arm, j.seed): j for j in s.next_jobs(1000)}
    # V00_A [0.9] x3 leads (lcb 0.737); uniform and point at 0.0 x3 (ucb 0.163) are protected.
    for arm, auc in ((V00_A, 0.9), (UNIFORM_A, 0.0), (POINT_A, 0.0)):
        for seed in (100, 101, 102):  # rung 1 runs seeds 100 .. 102 (spec 4.4)
            s.report(_result(jobs[(arm, seed)], auc))

    assert {s.state(a).status for a in (UNIFORM_A, POINT_A)} == {"promoted"}


def test_uniform_and_point_reach_final_rung_with_equal_seeds(tmp_path: Path) -> None:
    s = _finish_rung0_small(tmp_path)
    good = _by_label({V00_A.label(): 0.9})
    for _ in range(10):
        _step(s, 1000, good)

    finals = {a: (s.state(a).status, len(_rung_aucs(s, a, 2))) for a in SMALL_A[:3]}

    assert s.done()
    assert finals == {
        UNIFORM_A: ("final", 5),
        POINT_A: ("final", 5),
        V00_A: ("final", 5),
    }


def test_protected_arms_do_not_use_promotion_quota(tmp_path: Path) -> None:
    # uniform and point score best at rung 0, yet 3 non-protected arms still promote 1.
    s = _new(tmp_path, SMALL_A)
    _step(
        s,
        100,
        _by_label({UNIFORM_A.label(): 0.9, POINT_A.label(): 0.8, V05_A.label(): 0.5}),
    )

    s.promotions()

    assert [s.state(a).rung for a in SMALL_A] == [1, 1, 0, 0, 1]


def test_rung1_promotion_waits_for_every_rung0_task(tmp_path: Path) -> None:
    small_b = [a for a in _arms(TASK_B) if a.method != "phased"][:5]
    s = _new(tmp_path, SMALL_A + small_b)
    for job in [j for j in s.next_jobs(100) if j.arm.task == TASK_A]:
        s.report(_result(job, 0.5))  # task B's rung-0 jobs stay running
    _step(s, 1000, lambda job: 0.5)  # all of rung 1 that exists so far

    s.promotions()

    assert {
        st.rung for st in s.states() if st.status in LIVE and st.arm.task != TASK_B
    } == {1}


# --- failures ----------------------------------------------------------------------------------


def test_failed_job_retried_once_then_excluded(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)
    jobs = s.next_jobs(100)
    for job in jobs:
        s.report(_result(job, 0.9 if job.arm == V00_A else 0.1, status="failed"))
    for job in s.next_jobs(100):  # retries: V00_A fails again, everyone else succeeds
        s.report(
            _result(job, 0.9 if job.arm == V00_A else 0.1, status=_fail_if(job, V00_A))
        )

    s.promotions()
    later = s.next_jobs(1000)

    assert (s.state(V00_A).rung, s.state(V00_A).status) == (0, "failed")
    assert V00_A not in {j.arm for j in later}


def _fail_if(job: Job, arm: Arm) -> str:
    return "failed" if job.arm == arm else "ok"


# --- stopping ----------------------------------------------------------------------------------


def _final_live(s: Scheduler) -> int:
    return sum(1 for st in s.states() if st.status == "final")


def _run_to_final_rung(s: Scheduler, auc_of: AucOf) -> None:
    for _ in range(10):
        _step(s, 1000, auc_of)
        s.promotions()
        if _final_live(s):
            return
    raise AssertionError("no arm reached the final rung in 10 rounds")


def test_done_waits_for_all_final_seeds_even_when_separated(tmp_path: Path) -> None:
    s = _finish_rung0_small(tmp_path)
    # The visited arms score 0.9 on every group and the controls 0.0, so every group's
    # leader separates as soon as it has 2 seeds (sd 0).
    good = lambda job: 0.9 if job.arm.method == "visited" else 0.0
    _run_to_final_rung(s, good)
    final = s.next_jobs(1000)
    (last,) = [
        j
        for j in final
        if j.arm.label() == "pendulum_dense/uniform/-" and j.seed == 204
    ]
    for job in [j for j in final if j != last]:
        s.report(_result(job, good(job)))
    s.report(_result(last, 0.0, status="failed"))  # its retry is pending, not running
    not_yet = s.done()

    retry = _step(s, 1000, good)

    assert not not_yet
    assert retry == [Job(arm=last.arm, seed=1204, rung=2, step_budget=90)]
    assert s.done()


def test_not_done_before_any_result(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)

    assert not s.done()


def test_done_when_no_jobs_remain(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)
    for _ in range(10):
        _step(s, 1000, lambda job: 0.5)

    assert s.done()
    assert s.next_jobs(1000) == []


def _maze_arms() -> list[Arm]:
    return [
        _arm("maze", tail)
        for tail in (
            "uniform/-",
            "point/-",
            "visited[p_task=0.0]/-",
            "visited[p_task=0.2]/-",
            "visited[p_task=0.5]/-",
        )
    ]


LANES5 = (("lanes", 5),)


def _variant(arm: Arm) -> Arm:
    return replace(arm, task_kw=LANES5)


def _finish_rung0_maze(tmp_path: Path) -> tuple[Scheduler, list[Arm]]:
    """maze through rung 0 with visited[p_task=0.0] on top: rung 1 adds maze[lanes=5]."""
    arms = _maze_arms()
    s = _new(tmp_path, arms)
    _step(s, 100, _by_label({arms[2].label(): 0.9}))
    s.promotions()
    return s, arms


def test_task_variant_is_pruned_only_within_its_group(tmp_path: Path) -> None:
    # Rung 1 of maze holds uniform and visited[p_task=0.0] at 0.9 (lcb 0.669 on 2 seeds) and
    # point at 0.0; maze[lanes=5] scores 0.1 throughout (ucb 0.331). Compared with maze's
    # leader its visited arm would be pruned; within its own group every arm is equal.
    s, arms = _finish_rung0_maze(tmp_path)
    uniform, v00 = arms[0], arms[2]
    for job in s.next_jobs(1000):
        if job.arm.task_kw:
            s.report(_result(job, 0.1))
        else:
            s.report(_result(job, 0.0 if job.arm == arms[1] else 0.9))
    assert [d.group for d in s.decisions() if d.kind == "prune"] == []
    assert {s.state(_variant(a)).status for a in (uniform, v00)} == {"active"}
    assert {k for g, r, k in s.checkpoints() if g == ("maze", LANES5) and r == 1} == {
        1,
        2,
        3,
    }


def test_task_variant_gets_its_own_anchors_to_the_final_rung(tmp_path: Path) -> None:
    s, arms = _finish_rung0_maze(tmp_path)
    _run_to_final_rung(s, lambda job: 0.5)

    statuses = {s.state(_variant(a)).status for a in arms[:2]}

    assert statuses == {"final"}


def test_variant_anchors_enter_at_rung1(tmp_path: Path) -> None:
    s, arms = _finish_rung0_maze(tmp_path)

    entry = {(s.state(_variant(a)).rung, s.state(_variant(a)).status) for a in arms[:2]}

    assert entry == {(1, "active")}


# --- hardening: liveness, torn log, directory fsync -------------------------------------------


def test_is_live_false_once_arm_pruned_while_running() -> None:
    # OTHER is pruned at maze's rung-1 checkpoint 2 while its slot-2 job is still running.
    s = _rung1_many()
    jobs = [j for j in s.next_jobs(10_000) if _maze_group(j) and j.rung == 1]
    running = next(j for j in jobs if j.arm == OTHER and _slot(j) == 2)
    for job in jobs:
        if job.arm.method in PROTECTED_METHODS or _slot(job) in (0, 1):
            s.report(
                _result(
                    job, 0.9 if job.arm == LEAD else 0.0 if job.arm == OTHER else 0.6
                )
            )
    assert s.state(OTHER).status == "pruned"  # guard: the checkpoint pruned it
    assert s.is_live(running) is False
    assert s.is_live(next(j for j in jobs if j.arm == LEAD and _slot(j) == 2)) is True


def test_is_live_false_for_job_from_an_earlier_rung(tmp_path: Path) -> None:
    # A stale job held by an old worker: its arm has since been promoted.
    s = _finish_rung0_small(tmp_path)
    old = Job(arm=V00_A, seed=0, rung=0, step_budget=10)

    assert s.is_live(old) is False
    assert s.is_live(Job(arm=V00_A, seed=0, rung=1, step_budget=30)) is True


def test_is_live_rejects_unknown_arm(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)
    stranger = _arm(TASK_B, "uniform/-")

    with pytest.raises(ValueError, match="unknown arm"):
        s.is_live(Job(arm=stranger, seed=0, rung=0, step_budget=10))


def test_load_truncates_torn_last_result_and_resubmits_its_job(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)
    jobs = s.next_jobs(2)
    s.report(_result(jobs[0], 0.4))
    log = tmp_path / "results.jsonl"
    good = log.read_text()
    whole = json.dumps({"arm_id": _arm_id(jobs[1].arm, 10), "seed": 0, "status": "ok"})
    log.write_text(good + whole[: len(whole) // 2])  # crash mid-append

    loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id)

    assert log.read_text() == good
    assert loaded.next_jobs(1) == [jobs[1]]


def test_load_rejects_bad_line_before_the_last(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)
    jobs = s.next_jobs(2)
    s.report(_result(jobs[0], 0.4))
    s.report(_result(jobs[1], 0.4))
    log = tmp_path / "results.jsonl"
    first, second = log.read_text().splitlines()
    log.write_text(first[:10] + "\n" + second + "\n")

    with pytest.raises(ValueError, match=r"results\.jsonl line 1:"):
        Scheduler.load(tmp_path, arm_id_of=_arm_id)


def test_load_rejects_torn_line_the_state_already_applied(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)
    job = s.next_jobs(1)[0]
    s.report(_result(job, 0.4))
    log = tmp_path / "results.jsonl"
    log.write_text(log.read_text()[:20])

    with pytest.raises(ValueError, match=r"results\.jsonl line 1:"):
        Scheduler.load(tmp_path, arm_id_of=_arm_id)


def _as_v2_row(line: str) -> str:
    """A results.jsonl line as the run result before v3 wrote it."""
    row = json.loads(line)
    for name in ("failure_kind", "success_at_start", "best_success"):
        del row[name]
    row["reached_reward"] = row.pop("reached_success")
    row["steps_to_first_reward"] = row.pop("steps_to_first_success")
    row["ever_succeeded_share"] = None
    return json.dumps(row) + "\n"


def test_load_refuses_a_result_row_written_before_v3(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)
    s.report(_result(s.next_jobs(1)[0], 0.4))
    log = tmp_path / "results.jsonl"
    log.write_text(_as_v2_row(log.read_text()))

    with pytest.raises(StaleResultError, match=r"results\.jsonl line 1: .*v3"):
        Scheduler.load(tmp_path, arm_id_of=_arm_id)


def test_a_last_row_written_before_v3_is_refused_not_truncated_as_torn(
    tmp_path: Path,
) -> None:
    # The last line is beyond what the state applied, where a torn append is truncated: a
    # whole row of the old format must not be mistaken for one and deleted.
    s = _new(tmp_path, SMALL_A)
    jobs = s.next_jobs(2)
    before = (tmp_path / "scheduler.json").read_bytes()
    s.report(_result(jobs[0], 0.7))
    (tmp_path / "scheduler.json").write_bytes(before)
    log = tmp_path / "results.jsonl"
    old = _as_v2_row(log.read_text())
    log.write_text(old)

    with pytest.raises(StaleResultError, match=r"line 1: .*reached_reward"):
        Scheduler.load(tmp_path, arm_id_of=_arm_id)
    assert log.read_text() == old


def test_a_stale_row_names_its_line(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)
    for job in s.next_jobs(2):
        s.report(_result(job, 0.4))
    log = tmp_path / "results.jsonl"
    first, second = log.read_text().splitlines(keepends=True)
    log.write_text(first + _as_v2_row(second))

    with pytest.raises(StaleResultError, match=r"results\.jsonl line 2: ") as e:
        Scheduler.load(tmp_path, arm_id_of=_arm_id)
    assert "missing ['best_success', 'failure_kind', " in str(e.value)
    assert "extra ['ever_succeeded_share', 'reached_reward', " in str(e.value)


def test_a_row_from_a_newer_run_result_is_refused_naming_the_extra_field(
    tmp_path: Path,
) -> None:
    s = _new(tmp_path, SMALL_A)
    s.report(_result(s.next_jobs(1)[0], 0.4))
    log = tmp_path / "results.jsonl"
    row = json.loads(log.read_text())
    row["from_the_future"] = 1.0
    log.write_text(json.dumps(row) + "\n")

    with pytest.raises(
        StaleResultError, match=r"line 1: .*extra \['from_the_future'\]"
    ) as e:
        Scheduler.load(tmp_path, arm_id_of=_arm_id)
    assert "missing []" in str(e.value)


def test_a_row_written_before_the_training_fingerprint_is_refused(
    tmp_path: Path,
) -> None:
    # Task 8 added `train_fingerprint`: a row without it is from an older run result and is
    # refused loudly, never read with an empty fingerprint.
    s = _new(tmp_path, SMALL_A)
    s.report(_result(s.next_jobs(1)[0], 0.4))
    log = tmp_path / "results.jsonl"
    row = json.loads(log.read_text())
    assert row["train_fingerprint"]  # guard: the scheduler writes the field
    del row["train_fingerprint"]
    log.write_text(json.dumps(row) + "\n")

    with pytest.raises(
        StaleResultError, match=r"line 1: .*missing \['train_fingerprint'\]"
    ) as e:
        Scheduler.load(tmp_path, arm_id_of=_arm_id)
    assert "extra []" in str(e.value)


def test_a_row_written_before_the_pool_success_share_is_refused(
    tmp_path: Path,
) -> None:
    # Task 13 added `pool_success_share`: a row without it is from run result v4 and is
    # refused loudly, never read with a default share.
    s = _new(tmp_path, SMALL_A)
    s.report(_result(s.next_jobs(1)[0], 0.4))
    log = tmp_path / "results.jsonl"
    row = json.loads(log.read_text())
    assert "pool_success_share" in row  # guard: the scheduler writes the field
    del row["pool_success_share"]
    log.write_text(json.dumps(row) + "\n")

    with pytest.raises(
        StaleResultError, match=r"line 1: .*missing \['pool_success_share'\]"
    ) as e:
        Scheduler.load(tmp_path, arm_id_of=_arm_id)
    assert "extra []" in str(e.value)


@pytest.mark.parametrize("name", ["optimizer_steps", "optimizer_steps_planned"])
def test_a_row_written_before_optimizer_steps_were_counted_is_refused(
    tmp_path: Path, name: str
) -> None:
    # Task 23 added the optimizer step counts: a row without them is from run result v6 and
    # is refused loudly, never read with a default count.
    s = _new(tmp_path, SMALL_A)
    s.report(_result(s.next_jobs(1)[0], 0.4))
    log = tmp_path / "results.jsonl"
    row = json.loads(log.read_text())
    assert name in row  # guard: the scheduler writes the field
    del row[name]
    log.write_text(json.dumps(row) + "\n")

    with pytest.raises(StaleResultError, match=rf"line 1: .*v7.*missing \['{name}'\]"):
        Scheduler.load(tmp_path, arm_id_of=_arm_id)


@pytest.mark.parametrize("name", ["train_wall_s", "eval_wall_s"])
def test_a_row_written_before_the_wall_time_split_is_refused(
    tmp_path: Path, name: str
) -> None:
    # Task 21 added `train_wall_s` and `eval_wall_s`: a row without them is from run result
    # v5 and is refused loudly, never read with a default time.
    s = _new(tmp_path, SMALL_A)
    s.report(_result(s.next_jobs(1)[0], 0.4))
    log = tmp_path / "results.jsonl"
    row = json.loads(log.read_text())
    assert name in row  # guard: the scheduler writes the field
    del row[name]
    log.write_text(json.dumps(row) + "\n")

    with pytest.raises(StaleResultError, match=rf"line 1: .*missing \['{name}'\]") as e:
        Scheduler.load(tmp_path, arm_id_of=_arm_id)
    assert "extra []" in str(e.value)


def test_an_ok_result_with_no_pool_share_keeps_its_nan_across_load(
    tmp_path: Path,
) -> None:
    # Plain PPO (uniform) has no pool episodes: an ok result whose share is NaN, as null.
    s = _new(tmp_path, SMALL_A)
    job = s.next_jobs(1)[0]
    s.report(
        make_result(
            arm_id=_arm_id(job.arm, job.step_budget),
            seed=job.seed,
            auc=0.4,
            pool_success_share=math.nan,
        )
    )
    assert (
        json.loads((tmp_path / "results.jsonl").read_text())["pool_success_share"]
        is None
    )

    (back,) = Scheduler.load(tmp_path, arm_id_of=_arm_id).state(job.arm).results

    assert back.status == "ok" and math.isnan(back.pool_success_share)


def test_a_real_failed_result_keeps_its_kind_and_nan_scores_across_load(
    tmp_path: Path,
) -> None:
    def real_id(arm: Arm, step_budget: int) -> str:
        return spec_for(
            arm, seed=0, step_budget=step_budget, defaults=_DEFAULTS
        ).arm_id()

    s = Scheduler(arms=SMALL_A, config=_CONFIG, state_dir=tmp_path, arm_id_of=real_id)
    job = s.next_jobs(1)[0]
    spec = spec_for(
        job.arm, seed=job.seed, step_budget=job.step_budget, defaults=_DEFAULTS
    )
    s.report(failed_result(spec, "timed out after 5 s", kind="timeout", wall_s=5.0))

    (back,) = Scheduler.load(tmp_path, arm_id_of=real_id).state(job.arm).results

    assert (back.status, back.failure_kind, back.error) == (
        "failed",
        "timeout",
        "timed out after 5 s",
    )
    nan_fields = (
        "auc",
        "final_success",
        "success_at_start",
        "best_success",
        "pool_success_share",
        "train_wall_s",
        "eval_wall_s",
    )
    assert all(math.isnan(getattr(back, name)) for name in nan_fields)
    assert (back.reached_success, back.steps_to_first_success, back.wall_s) == (
        False,
        None,
        5.0,
    )


def test_save_fsyncs_the_state_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = _new(tmp_path, SMALL_A)
    synced_dirs: list[bool] = []
    real_fsync = os.fsync

    def recording_fsync(fd: int) -> None:
        synced_dirs.append(stat.S_ISDIR(os.fstat(fd).st_mode))
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", recording_fsync)

    s.save()

    assert synced_dirs == [False, True]


# --- reporting ---------------------------------------------------------------------------------


def test_report_rejects_result_without_running_job(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)
    job = Job(arm=V00_A, seed=0, rung=0, step_budget=10)

    with pytest.raises(UnknownJobResultError, match="no running job"):
        s.report(_result(job, 0.5))


def test_report_ignores_exact_duplicate_result(tmp_path: Path) -> None:
    # A late result from a worker that outlived a restart.
    s = _new(tmp_path, SMALL_A)
    job = s.next_jobs(1)[0]
    s.report(_result(job, 0.5))

    s.report(_result(job, 0.5))

    assert s.state(job.arm).results == [_result(job, 0.5)]
    assert len((tmp_path / "results.jsonl").read_text().splitlines()) == 1


def test_report_ignores_exact_duplicate_after_load(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)
    job = s.next_jobs(1)[0]
    s.report(_result(job, 0.5))
    loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id)

    loaded.report(_result(job, 0.5))

    assert loaded.state(job.arm).results == [_result(job, 0.5)]


def test_report_rejects_conflicting_duplicate_result(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)
    job = s.next_jobs(1)[0]
    s.report(_result(job, 0.5))

    with pytest.raises(ConflictingResultError, match="differs from the recorded"):
        s.report(_result(job, 0.6))


# --- state and resume --------------------------------------------------------------------------


def test_save_load_round_trip_resubmits_running_jobs(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)
    jobs = s.next_jobs(3)
    s.report(_result(jobs[1], 0.4))

    loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id)
    again = loaded.next_jobs(2)

    assert again == [jobs[0], jobs[2]]
    assert loaded.state(jobs[1].arm).results == [_result(jobs[1], 0.4)]


def test_load_resubmits_in_flight_jobs_before_new_ones(tmp_path: Path) -> None:
    s = _finish_rung0_two_groups(tmp_path)
    rung1 = s.next_jobs(1000)
    dense = [j for j in rung1 if j.arm.task != TASK_A]
    for job in [j for j in rung1 if j != dense[0]]:
        s.report(_result(job, 0.5))
    s.promotions()  # task A moves to rung 2; the maze groups wait for dense[0]
    (in_flight,) = s.next_jobs(1)
    s.report(_result(dense[0], 0.0, status="failed"))  # a rung-1 retry is now pending

    loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id)

    assert in_flight.rung == 2
    assert loaded.next_jobs(1) == [in_flight]


def test_resubmits_beyond_k_keep_priority(tmp_path: Path) -> None:
    s = _finish_rung0_two_groups(tmp_path)
    rung1 = s.next_jobs(1000)
    dense = [j for j in rung1 if j.arm.task != TASK_A]
    for job in [j for j in rung1 if j != dense[0]]:
        s.report(_result(job, 0.5))
    s.promotions()  # task A moves to rung 2; the maze groups wait for dense[0]
    in_flight = s.next_jobs(2)
    s.report(_result(dense[0], 0.0, status="failed"))  # a rung-1 retry is now pending
    loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id)

    first, second = loaded.next_jobs(1), loaded.next_jobs(1)

    assert first + second == in_flight


def test_load_restores_states(tmp_path: Path) -> None:
    s = _finish_rung0_small(tmp_path)
    _step(s, 4, lambda job: 0.3)

    loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id)

    assert loaded.states() == s.states()


def test_load_applies_result_logged_before_state_save(tmp_path: Path) -> None:
    # A crash between the results.jsonl append and the scheduler.json replace.
    s = _new(tmp_path, SMALL_A)
    jobs = s.next_jobs(2)
    before = (tmp_path / "scheduler.json").read_bytes()
    s.report(_result(jobs[0], 0.7))
    (tmp_path / "scheduler.json").write_bytes(before)

    loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id)
    again = loaded.next_jobs(100)

    assert loaded.state(jobs[0].arm).results == [_result(jobs[0], 0.7)]
    assert jobs[0] not in again
    assert again[0] == jobs[1]


def test_load_rejects_changed_arm_ids(tmp_path: Path) -> None:
    _new(tmp_path, SMALL_A).next_jobs(1)

    with pytest.raises(ValueError, match="arm_id"):
        Scheduler.load(tmp_path, arm_id_of=lambda arm, budget: _arm_id(arm, budget + 1))


def test_new_scheduler_refuses_existing_state(tmp_path: Path) -> None:
    _new(tmp_path, SMALL_A).next_jobs(1)

    with pytest.raises(FileExistsError, match="scheduler.json"):
        _new(tmp_path, SMALL_A)


def test_state_file_written_atomically(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)
    s.next_jobs(2)

    names = sorted(p.name for p in tmp_path.iterdir())

    assert names == ["scheduler.json"]


# --- construction ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"rung_budgets": (10, 10, 90)}, "strictly increasing"),
        ({"rung_budgets": (0, 30, 90)}, "positive"),
        ({"rung_budgets": (10,), "seeds_per_rung": (5,)}, "at least 2 rungs"),
        ({"seeds_per_rung": (2, 3)}, "one seed count per rung"),
        ({"seeds_per_rung": (2, 0, 5)}, "seeds"),
        ({"seeds_per_rung": (2, 101, 5)}, "seeds"),
        ({"seeds_per_rung": (2, 3, 0)}, "seeds"),
        ({"seeds_per_rung": (2, 3, 101)}, "seeds"),
        (
            {"rung_budgets": tuple(range(1, 12)), "seeds_per_rung": (2,) * 10 + (1,)},
            "at most 10 rungs",
        ),
        ({"eta": 1}, "eta"),
        ({"beta": -1.0}, "beta"),
        ({"beta": float("nan")}, "beta"),
        ({"tie_tol": 0.0}, "tie_tol"),
        ({"tie_share": 0.0}, "tie_share"),
        ({"tie_share": 1.5}, "tie_share"),
        ({"prior_sd": 0.0}, "prior_sd"),
        ({"prior_dof": 0.0}, "prior_dof"),
        ({"min_seeds_prune": 1}, "min_seeds_prune"),
        ({"tie_seed": -1}, "tie_seed"),
    ],
)
def test_config_rejects_bad_values(kw: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        SchedulerConfig(**{"rung_budgets": BUDGETS, "tie_seed": 7, **kw})


def test_config_accepts_one_seed_on_the_last_rung() -> None:
    cfg = SchedulerConfig(rung_budgets=BUDGETS, seeds_per_rung=(2, 3, 1), tie_seed=0)
    assert cfg.seeds_per_rung == (2, 3, 1)


def test_constructor_rejects_duplicate_arms(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        _new(tmp_path, [V00_A, V00_A])


def test_constructor_rejects_non_rung0_arm(tmp_path: Path) -> None:
    dense = arm_space("final_expand", survivors=[V00_A])[0]

    with pytest.raises(ValueError, match="rung-0 arm"):
        _new(tmp_path, [dense])


def test_constructor_rejects_colliding_arm_ids(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="arm_id"):
        Scheduler(
            arms=SMALL_A,
            config=_CONFIG,
            state_dir=tmp_path,
            arm_id_of=lambda arm, budget: "same",
        )


def test_next_jobs_rejects_negative_k(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="k must be"):
        _new(tmp_path, SMALL_A).next_jobs(-1)


# --- arm id mapping ----------------------------------------------------------------------------

_DEFAULTS = RunDefaults(
    num_envs=4096, rollout_len=24, ppo=START_CONFIG, eval_every_steps=1000, device="cpu"
)
_ID_SCRIPT = """
from resetsweep.ppo.update import START_CONFIG
from resetsweep.sweep.arms import arm_space
from resetsweep.sweep.scheduler import RunDefaults, spec_for
d = RunDefaults(num_envs=4096, rollout_len=24, ppo=START_CONFIG, eval_every_steps=1000,
                device="cuda:0")
arm = next(a for a in arm_space("rung0") if a.label() == "maze/ball[p_task=0.5]/rnd")
print(spec_for(arm, seed=7, step_budget=30, defaults=d).arm_id())
"""


def test_spec_for_arm_id_is_stable_across_processes() -> None:
    arm = _arm("maze", "ball[p_task=0.5]/rnd")
    here = spec_for(arm, seed=0, step_budget=30, defaults=_DEFAULTS).arm_id()
    env = {**os.environ, "PYTHONHASHSEED": "12345"}

    out = subprocess.run(
        [sys.executable, "-c", _ID_SCRIPT],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )

    assert out.stdout.strip() == here


def test_spec_for_copies_arm_fields() -> None:
    arm = _arm("maze", "ball[p_task=0.5]/rnd")

    spec = spec_for(arm, seed=3, step_budget=30, defaults=_DEFAULTS)

    assert (
        spec.task,
        dict(spec.method_kw),
        spec.score,
        spec.seed,
        spec.step_budget,
    ) == (
        "maze",
        {"p_task": 0.5},
        "rnd",
        3,
        30,
    )


def test_spec_for_arm_id_depends_on_step_budget() -> None:
    arm = _arm("maze", "ball[p_task=0.5]/rnd")

    ids = {
        spec_for(arm, seed=0, step_budget=b, defaults=_DEFAULTS).arm_id()
        for b in BUDGETS
    }

    assert len(ids) == 3


# --- property ----------------------------------------------------------------------------------


@settings(max_examples=20, deadline=None)
@given(data=st.data())
def test_next_jobs_never_returns_pruned_or_failed_arm(data: st.DataObject) -> None:
    with tempfile.TemporaryDirectory() as d:
        s = _new(Path(d), _arms(TASK_A))
        running: list[Job] = []
        issued: set[Job] = set()
        for _ in range(40):
            for job in s.next_jobs(data.draw(st.integers(0, 12), label="k")):
                assert s.state(job.arm).status in LIVE
                assert job not in issued
                issued.add(job)
                running.append(job)
            n_report = data.draw(st.integers(0, len(running)), label="n_report")
            for job in running[:n_report]:
                auc = data.draw(st.floats(0.0, 1.0), label="auc")
                failed = data.draw(st.booleans(), label="failed")
                s.report(_result(job, auc, status="failed" if failed else "ok"))
            running = running[n_report:]
        shutil.rmtree(d, ignore_errors=True)


# --- simulation: many groups, random failures, random restarts ---------------------------------

SIM_TASKS = ("maze", TASK_A, TASK_B)  # maze adds a task-variant group at rung 1
SIM_MAX_STEPS = 5000


def _sim_arms() -> list[Arm]:
    out: list[Arm] = []
    for task in SIM_TASKS:
        arms = [a for a in arm_space("rung0") if a.task == task]
        out += [a for a in arms if a.method in ("uniform", "point")]
        out += [a for a in arms if a.method not in ("uniform", "point")][:4]
    return out


def _sim_result(seed: int, job: Job, fail_p: float) -> RunResult:
    # Deterministic per (run, arm, rung, seed): a restart that reissues a job sees the same draw.
    noise = random.Random(f"{seed}|{job.arm.label()}|{job.rung}|{job.seed}")
    mean = random.Random(f"{seed}|{job.arm.label()}").random()
    auc = min(1.0, max(0.0, mean + noise.gauss(0.0, 0.1)))
    return _result(job, auc, status="failed" if noise.random() < fail_p else "ok")


def _simulate(
    tmp_path: Path, seed: int, *, reload_p: float, fail_p: float
) -> tuple[Scheduler, Counter[Job]]:
    rng = random.Random(seed)
    s = _new(tmp_path, _sim_arms())
    running: list[Job] = []
    issued: Counter[Job] = Counter()
    for _ in range(SIM_MAX_STEPS):
        if s.done():
            return s, issued
        jobs = s.next_jobs(7)
        issued.update(jobs)
        running += jobs
        n = rng.randint(1, len(running)) if running else 0
        for job in running[:n]:
            s.report(_sim_result(seed, job, fail_p))
        running = running[n:]
        if running and rng.random() < reload_p:
            s = Scheduler.load(tmp_path, arm_id_of=_arm_id)
            issued.subtract(
                running
            )  # lost with the old workers; resubmits reissue them
            running = []
    raise AssertionError(f"not done after {SIM_MAX_STEPS} steps (seed {seed})")


@pytest.mark.parametrize("seed", range(3))
def test_simulated_sweep_terminates_without_duplicates_and_with_full_final_seeds(
    tmp_path: Path, seed: int
) -> None:
    s, issued = _simulate(tmp_path, seed, reload_p=0.15, fail_p=0.1)

    # Every final slot finished: ok, or out of attempts (an arm with ok seeds stays ranked on
    # them, spec 4.5), and every final arm has an ok seed.
    final_seed_counts = {
        (
            len(_rung_aucs(s, st.arm, 2)) + s.seed_failures(st.arm),
            s.seed_failures(st.arm) < 5,
        )
        for st in s.states()
        if st.status == "final"
    }
    stuck = [st.arm.label() for st in s.states() if st.status in ("active", "promoted")]

    assert max(issued.values()) == 1
    assert final_seed_counts == {(5, True)}
    assert stuck == []
    # A group of 8 arms at fail_p 0.1 can storm (spec 4.5): every group ends final or halted.
    groups = {group_of(st.arm) for st in s.states() if st.status == "final"}
    halted = set(s.halted_groups())
    assert not groups & halted
    assert groups | halted == {group_of(st.arm) for st in s.states()}
    assert len(groups | halted) == 7
    assert ("maze", (("lanes", 5),)) in groups


def test_rung_results_rejects_unknown_rung(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)

    with pytest.raises(ValueError, match="rung 3 out of range"):
        s.rung_results(UNIFORM_A, 3)


def test_bounds_are_the_pruning_interval_of_current_rung_results(
    tmp_path: Path,
) -> None:
    s = _finish_rung0_small(tmp_path)
    jobs = [j for j in s.next_jobs(1000) if j.arm == V00_A]
    for job, auc in zip(jobs, (0.6, 0.8, 0.7), strict=True):
        s.report(_result(job, auc))

    bounds = s.bounds(V00_A)
    assert bounds is not None
    lcb, ucb = bounds

    # mean 0.7, s^2 = 0.01; sd^2 = (2 * 0.2^2 + 2 * 0.01) / (2 + 2) = 0.025; half =
    # 2 * sqrt(0.025) / sqrt(3) = 0.18257 (spec 4.4: prior sd 0.20, prior dof 2, beta 2).
    half = 2 * math.sqrt(0.025) / math.sqrt(3)
    assert (lcb, ucb) == (pytest.approx(0.7 - half), pytest.approx(0.7 + half))


def test_bounds_are_none_at_rung0(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)

    assert s.bounds(UNIFORM_A) is None


# --- final-rung expansion (spec 5.4; final-review ruling C2a) ------------------------------------


WALK_A = _arm(TASK_A, "walk[p_task=0.5]/rnd")


def test_promotion_out_of_rung0_adds_no_dense_or_inverted_arms(tmp_path: Path) -> None:
    s = _new(tmp_path, [UNIFORM_A, POINT_A, WALK_A])
    _step(s, 100, _by_label({}))
    s.promotions()

    rung1 = {st.arm.label() for st in s.states() if st.rung == 1}
    assert rung1 == {
        f"{TASK_A}/uniform/-",
        f"{TASK_A}/point/-",
        f"{TASK_A}/walk[p_task=0.5]/rnd",
        f"{TASK_A}/walk[p_task=0.2]/rnd",
        f"{TASK_A}/walk[p_task=0.8]/rnd",
    }


def test_promotion_into_final_rung_adds_inverted_and_dense_copies(
    tmp_path: Path,
) -> None:
    s = _new(tmp_path, [UNIFORM_A, POINT_A, WALK_A])
    _step(s, 100, _by_label({}))
    # Rung 1: 3 seeds each; walk p_task=0.5 is best, so it is the quota winner
    # (ceil(3 non-protected / 3) = 1).
    _step(s, 100, _by_label({WALK_A.label(): 0.9}))
    s.promotions()

    final = {st.arm for st in s.states() if st.rung == 2 and st.status == "final"}
    expected_new = set(arm_space("final_expand", survivors=[WALK_A]))
    assert len(expected_new) == 1 + 3 + 6  # inverted, 3 dense copies, 6 dense anchors
    assert final == {UNIFORM_A, POINT_A, WALK_A} | expected_new
    jobs = s.next_jobs(1000)
    assert {j.step_budget for j in jobs} == {90}
    assert Counter(j.arm for j in jobs) == {a: 5 for a in final}
    _ = [s.report(_result(j, 0.5)) for j in jobs]
    assert s.halted_groups() == []
    assert s.done()


def test_final_expansion_survives_save_and_load(tmp_path: Path) -> None:
    s = _new(tmp_path, [UNIFORM_A, POINT_A, WALK_A])
    _step(s, 100, _by_label({}))
    _step(s, 100, _by_label({WALK_A.label(): 0.9}))
    s.promotions()
    before = {(st.arm, st.rung, st.status) for st in s.states()}

    loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id)

    assert {(st.arm, st.rung, st.status) for st in loaded.states()} == before


BALL_A = _arm(TASK_A, "ball[p_task=0.5]/rnd")
GEN_A = _arm(TASK_A, "genetic[p_task=0.5]/rnd")


def test_rung0_ranks_on_mean_auc_and_nothing_else(
    tmp_path: Path, make_result: Callable[..., RunResult]
) -> None:
    # 3 non-protected arms, quota 1. BALL_A reached success, and early; WALK_A has the higher AUC.
    s = _new(tmp_path, [UNIFORM_A, POINT_A, WALK_A, BALL_A, GEN_A])
    for job in s.next_jobs(100):
        early = job.arm == BALL_A
        s.report(
            make_result(
                arm_id=_arm_id(job.arm, job.step_budget),
                seed=job.seed,
                auc={WALK_A: 0.2, BALL_A: 0.1}.get(job.arm, 0.0),
                reached_success=early,
                steps_to_first_success=1 if early else None,
            )
        )
    s.promotions()
    assert s.state(WALK_A).rung == 1 and s.state(BALL_A).status == "pruned"


def _rung0_winner_at_equal_auc(
    state_dir: Path, make_result: Callable[..., RunResult], *, reached: Arm
) -> Arm:
    """WALK_A, BALL_A and GEN_A all at AUC 0.1 (quota 1); only `reached` reached success,
    early, at the step-0-free first success. Returns the one promoted arm."""
    s = _new(state_dir, [UNIFORM_A, POINT_A, WALK_A, BALL_A, GEN_A])
    for job in s.next_jobs(100):
        hit = job.arm == reached
        s.report(
            make_result(
                arm_id=_arm_id(job.arm, job.step_budget),
                seed=job.seed,
                auc=0.1,
                reached_success=hit,
                steps_to_first_success=1 if hit else None,
                best_success=0.5 if hit else 0.0,
            )
        )
    s.promotions()
    (winner,) = [a for a in (WALK_A, BALL_A, GEN_A) if s.state(a).rung == 1]
    return winner


def test_reaching_success_does_not_break_an_auc_tie(
    tmp_path: Path, make_result: Callable[..., RunResult]
) -> None:
    # The old key put reached_reward and the first-reward step after the AUC, so the arm
    # that reached would win each time. On mean AUC alone the winner cannot depend on it.
    winners = {
        _rung0_winner_at_equal_auc(tmp_path / arm.method, make_result, reached=arm)
        for arm in (WALK_A, BALL_A, GEN_A)
    }

    assert len(winners) == 1


def test_next_jobs_with_max_rung_0_never_issues_a_later_rung(tmp_path: Path) -> None:
    # Smoke mode (final-review I8) runs rung 0 only; with two groups one can finish rung 0 and
    # promote while the other still runs, and its rung-1 jobs must not be issued.
    s = _new(tmp_path, SMALL_A + MAZE_TRIO)
    jobs = s.next_jobs(100)
    for job in jobs:
        if job.arm.task == TASK_A:
            s.report(_result(job, 0.5))
    s.promotions()
    assert any(st.rung == 1 for st in s.states())

    assert s.next_jobs(100, max_rung=0) == []
    assert {j.rung for j in s.next_jobs(100)} == {1}


# --- promotion by `select`, decision log, state v3 (spec 4.3, 4.8, 4.9, 4.11) -----------------


def _maze() -> list[Arm]:
    """Every rung-0 arm of `maze`: uniform, point and the non-protected ones."""
    return [a for a in arm_space("rung0") if a.task == "maze"]


N_MAZE = sum(a.method not in PROTECTED_METHODS for a in _maze())


def _fail(job: Job, kind: str = "training") -> RunResult:
    return make_result(
        arm_id=_arm_id(job.arm, job.step_budget),
        seed=job.seed,
        status="failed",
        failure_kind=kind,
    )


def _survivors(s: Scheduler) -> set[Arm]:
    """Run an all-zero rung 0; the arms at rung 1 afterwards."""
    _step(s, 1000, _by_label({}))
    s.promotions()
    return {st.arm for st in s.states() if st.rung == 1}


def _three_arms_at_rung1() -> tuple[Scheduler, tuple[Arm, Arm, Arm]]:
    """[UNIFORM_A, POINT_A, WALK_A] through rung 0 (WALK_A goes up, no_selection): rung 1 of
    task A holds WALK_A and its two p_task variants, in label order after WALK_A."""
    s = _new(None, [UNIFORM_A, POINT_A, WALK_A])
    _step(s, 1000, _by_label({}))
    s.promotions()
    (d,) = s.decisions()
    assert (d.reason, d.promoted) == ("no_selection", (WALK_A.label(),))
    variants = sorted(
        (st.arm for st in s.states() if st.rung == 1 and st.arm.method == "walk"),
        key=Arm.label,
    )
    variants.remove(WALK_A)
    assert len(variants) == 2
    return s, (WALK_A, variants[0], variants[1])


def _report_seeds(s: Scheduler, arm: Arm, aucs: list[float]) -> None:
    """Report `aucs` on the arm's seeds 100 r, 100 r + 1, ... at its rung r, issuing jobs as
    needed."""
    s.next_jobs(10_000)  # every pending slot of the rung is now running
    rung = s.state(arm).rung
    for seed, auc in enumerate(aucs, start=100 * rung):
        s.report(
            _result(Job(arm=arm, seed=seed, rung=rung, step_budget=BUDGETS[rung]), auc)
        )


def _finish_protected(s: Scheduler) -> None:
    """Report 0.5 on every seed of the live protected arms that has no result yet."""
    s.next_jobs(10_000)
    for arm_st in s.states():
        if arm_st.arm.method not in PROTECTED_METHODS or arm_st.status not in LIVE:
            continue
        rung = arm_st.rung
        done = {r.seed for r in s.rung_results(arm_st.arm, rung)}
        for seed in range(100 * rung, 100 * rung + s.config.seeds_per_rung[rung]):
            if seed not in done:
                job = Job(
                    arm=arm_st.arm, seed=seed, rung=rung, step_budget=BUDGETS[rung]
                )
                s.report(_result(job, 0.5))


def _rung0_promotion(n_failed: int) -> Decision:
    """Rung 0 of 9 non-protected task-A arms plus uniform and point; `n_failed` of them fail
    every attempt with an infrastructure failure. The rung-0 promotion decision."""
    ordinary = [
        a
        for a in arm_space("rung0")
        if a.task == TASK_A and a.method not in PROTECTED_METHODS
    ][:9]
    failing = set(ordinary[:n_failed])
    s = _new(None, [UNIFORM_A, POINT_A, *ordinary])
    for _ in range(10):
        jobs = s.next_jobs(1000, max_rung=0)
        if not jobs:
            break
        for job in jobs:
            s.report(_fail(job, "timeout") if job.arm in failing else _result(job, 0.3))
    s.promotions()
    assert (
        sum(st.status == "failed" for st in s.states()) == n_failed
    )  # the scenario ran
    return next(d for d in s.decisions() if d.kind == "promotion" and d.rung == 0)


def test_all_zero_group_promotes_every_method_and_logs_no_evidence() -> None:
    s = _new(None, _maze())
    _step(s, 1000, _by_label({}))
    s.promotions()
    at_rung1 = {
        st.arm.method for st in s.states() if st.rung == 1 and st.arm.task_kw == ()
    }
    assert {
        "ball",
        "buffer_scored",
        "genetic",
        "own_success",
        "phased",
        "visited",
        "visited_count",
        "walk",
    } <= at_rung1
    d = next(d for d in s.decisions() if d.kind == "promotion" and d.rung == 0)
    assert d.reason == "no_evidence" and len(d.tied) == N_MAZE
    assert (d.quota, d.quota_base, len(d.candidates), d.tie_seed) == (
        math.ceil(N_MAZE / 3),
        N_MAZE,
        N_MAZE,
        7,
    )
    cut = [st for st in s.states() if st.status == "pruned"]
    assert cut and all(st.stop_reason == "cut_no_evidence" for st in cut)


@given(st.randoms(use_true_random=False))
@settings(max_examples=20, deadline=None)
def test_survivors_do_not_depend_on_the_order_of_the_arm_list(
    rnd: random.Random,
) -> None:
    arms = _maze()
    shuffled = arms[:]
    rnd.shuffle(shuffled)

    def survivors(order: list[Arm]) -> set[Arm]:
        s = _new(None, order)
        _step(s, 1000, _by_label({}))
        s.promotions()
        return {st.arm for st in s.states() if st.rung == 1 and st.arm in set(arms)}

    assert survivors(shuffled) == survivors(arms)


def test_all_zero_rung1_puts_expansions_in_the_same_draw() -> None:
    s = _new(None, _maze())
    _step(s, 1000, _by_label({}))
    s.promotions()
    _step(s, 10_000, _by_label({}))
    s.promotions()
    d = next(
        d
        for d in s.decisions()
        if d.kind == "promotion" and d.rung == 1 and d.group == "maze"
    )
    assert d.reason == "no_evidence" and any(
        "p_task=0.2" in c.arm for c in d.candidates
    )
    assert any("p_task=0.2" in a or "p_task=0.8" in a for a in d.promoted)


def test_promotion_ignores_variance() -> None:  # W2 section 3.3
    s, (steady, shaky, third) = _three_arms_at_rung1()  # quota ceil(3 / 3) = 1
    _report_seeds(s, steady, [0.94, 0.94, 0.94])
    _report_seeds(s, shaky, [0.94, 0.0, 0.91])  # mean 0.617, wide: a UCB would pick it
    _report_seeds(s, third, [0.9, 0.9, 0.9])
    _finish_protected(s)
    s.promotions()
    assert s.state(steady).status == "final" and s.state(shaky).status == "pruned"
    assert s.state(shaky).stop_reason == "cut_evidence"


def test_quota_counts_the_arms_that_entered_the_rung() -> None:
    # 9 non-protected arms at rung 0: the quota is ceil(9 / 3) = 3 however many of them failed.
    assert _rung0_promotion(n_failed=0).quota == _rung0_promotion(n_failed=4).quota == 3
    d = _rung0_promotion(n_failed=7)  # 2 live arms, quota 3
    assert (d.reason, d.quota, d.quota_base, len(d.promoted)) == (
        "no_selection",
        3,
        9,
        2,
    )


def test_tie_seed_and_decisions_survive_save_and_load(tmp_path: Path) -> None:
    s = _new(tmp_path, _maze())
    _step(s, 1000, _by_label({}))
    s.promotions()
    loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id)
    assert s.decisions()  # guard: there is a log to compare
    assert loaded.config == s.config and loaded.decisions() == s.decisions()
    assert [(st.arm, st.rung, st.status, st.stop_reason) for st in loaded.states()] == [
        (st.arm, st.rung, st.status, st.stop_reason) for st in s.states()
    ]


def test_a_resumed_sweep_does_not_draw_again(tmp_path: Path) -> None:  # Review Focus 1
    s = _new(tmp_path, _maze())
    _step(s, 1000, _by_label({}))
    s.promotions()
    before = {st.arm for st in s.states() if st.rung == 1}
    _step(s, 5, _by_label({}))
    loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id)
    loaded.promotions()
    assert {st.arm for st in loaded.states() if st.rung >= 1} >= before
    assert sum(d.kind == "promotion" and d.rung == 0 for d in loaded.decisions()) == 1


def test_a_different_tie_seed_gives_other_survivors() -> None:
    runs = {frozenset(_survivors(_new(None, _maze(), tie_seed=t))) for t in range(6)}
    assert len(runs) >= 2


def test_in_memory_scheduler_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    s = _new(None, _maze())
    _step(s, 1000, _by_label({}))
    s.promotions()
    assert s.decisions()  # guard: it ran through a promotion
    assert list(tmp_path.iterdir()) == []


def test_load_refuses_a_version_2_state(tmp_path: Path) -> None:
    (tmp_path / "scheduler.json").write_text('{"version": 2}')
    with pytest.raises(ValueError, match="version 2"):
        Scheduler.load(tmp_path, arm_id_of=_arm_id)


def test_config_rejects_one_seed_before_a_cut() -> None:
    with pytest.raises(ValueError, match="seeds"):
        SchedulerConfig(rung_budgets=(1, 3, 9), seeds_per_rung=(1, 3, 5), tie_seed=0)


def test_decision_records_name_arms_by_label() -> None:  # review 1 feasibility 6
    s = _new(None, _maze())
    _step(s, 1000, _by_label({}))
    s.promotions()
    labels = {st.arm.label() for st in s.states()}
    assert s.decisions()
    for d in s.decisions():
        named = (
            {c.arm for c in d.candidates}
            | set(d.tied)
            | set(d.promoted)
            | set(d.stopped)
        )
        assert named and named <= labels


# --- replacements, at 2 rung-0 seeds, for tests that assumed 1 (spec 4.4 seeds_per_rung) ----


def test_rung0_issues_both_seeds_of_every_arm_once(tmp_path: Path) -> None:
    arms = _arms(TASK_A) + _arms(TASK_B)
    s = _new(tmp_path, arms)

    first = s.next_jobs(100)
    second = s.next_jobs(100)

    assert Counter((j.arm, j.seed) for j in first) == {
        (a, seed): 1 for a in arms for seed in (0, 1)
    }
    assert {(j.rung, j.step_budget) for j in first} == {(0, 10)}
    assert second == []


def test_rung0_jobs_respect_k_and_the_rest_follow(tmp_path: Path) -> None:
    arms = _arms(TASK_A)
    s = _new(tmp_path, arms)

    jobs = s.next_jobs(3)
    rest = s.next_jobs(100)

    assert len(jobs) == 3 and len(set(jobs)) == 3
    assert set(jobs) | set(rest) == {
        Job(arm=a, seed=seed, rung=0, step_budget=10) for a in arms for seed in (0, 1)
    }
    assert not set(jobs) & set(rest)


def test_rung0_score_counts_only_ok_attempts_and_the_retry_moves_the_seed(
    tmp_path: Path, make_result: Callable[..., RunResult]
) -> None:
    # WALK_A's seed 0 fails (NaN AUC); its retry on seed 1000 and its seed 1 score 0.3, above
    # BALL_A (0.2) and GEN_A (0.1). Quota ceil(3 / 3) = 1: WALK_A must take it on 0.3.
    s = _new(tmp_path, [UNIFORM_A, POINT_A, WALK_A, BALL_A, GEN_A])
    aucs = {WALK_A: 0.3, BALL_A: 0.2, GEN_A: 0.1}
    for job in s.next_jobs(100):
        rid = _arm_id(job.arm, job.step_budget)
        if (job.arm, job.seed) == (WALK_A, 0):
            s.report(make_result(arm_id=rid, seed=job.seed, status="failed"))
        else:
            s.report(make_result(arm_id=rid, seed=job.seed, auc=aucs.get(job.arm, 0.0)))
    (retry,) = s.next_jobs(100)
    assert (retry.arm, retry.seed) == (
        WALK_A,
        RETRY_SEED_OFFSET,
    )  # the scenario retried
    assert RETRY_SEED_OFFSET == 1000
    s.report(
        make_result(arm_id=_arm_id(WALK_A, retry.step_budget), seed=retry.seed, auc=0.3)
    )

    s.promotions()

    assert s.state(WALK_A).rung == 1
    assert [s.state(a).status for a in (BALL_A, GEN_A)] == ["pruned", "pruned"]
    d = next(d for d in s.decisions() if d.kind == "promotion")
    walk = next(c for c in d.candidates if c.arm == WALK_A.label())
    assert (d.reason, walk.score, walk.n_ok, walk.seed_failures) == (
        "evidence",
        0.3,
        2,
        0,
    )


def test_results_jsonl_appends_one_line_per_report(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)
    jobs = s.next_jobs(3)
    for job in jobs:
        s.report(_result(job, 0.25))

    lines = (tmp_path / "results.jsonl").read_text().splitlines()

    assert [(json.loads(x)["seed"], json.loads(x)["auc"]) for x in lines] == [
        (j.seed, 0.25) for j in jobs
    ]


def test_load_does_not_resubmit_finished_jobs(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)
    jobs = s.next_jobs(3)
    s.report(_result(jobs[1], 0.4))

    loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id)
    issued = loaded.next_jobs(100)

    assert issued[:2] == [jobs[0], jobs[2]]  # the in-flight ones first
    assert set(issued) == {
        Job(arm=a, seed=seed, rung=0, step_budget=10)
        for a in SMALL_A
        for seed in (0, 1)
    } - {jobs[1]}


def test_rung_results_returns_only_that_rungs_results(tmp_path: Path) -> None:
    s = _finish_rung0_small(tmp_path)
    jobs = [j for j in s.next_jobs(1000) if j.arm == V00_A]
    for job in jobs:
        s.report(_result(job, 0.7))

    rung0 = s.rung_results(V00_A, 0)
    rung1 = s.rung_results(V00_A, 1)

    assert sorted((r.auc, r.seed) for r in rung0) == [(0.9, 0), (0.9, 1)]
    assert sorted((r.auc, r.seed) for r in rung1) == [
        (0.7, 100),
        (0.7, 101),
        (0.7, 102),
    ]
    assert s.rung_results(V00_A, 2) == []
    assert s.rung_budgets == BUDGETS


# --- G1 through Scheduler.promotions() (review of e991c10, item 1) ---------------------------
#
# Three rung-0 groups, one per outcome of a cut (each group's rung-0 promotion has one reason,
# so two groups cannot reach all three):
#   evidence    acrobot: 9 ordinary arms at 0.9, 0.8, ..., 0.1 (one per bucket), quota 3;
#   tie_draw    arm_sparse: 12 ordinary arms, quota 4 and tie_share * quota = 2: three above
#               (0.9, 0.8, 0.7), two tied in bucket 100 (0.5 and 0.5001) for 1 place, the
#               other seven all zero;
#   no_evidence pendulum_sparse: 9 ordinary arms, all zero.
# Rung 0 only, where the legacy per-result _prune never runs (it is rung >= 1), so nothing
# had to be bypassed.

_G1_TASKS = {"acrobot_swingup_sparse": 9, "arm_sparse": 12, "pendulum_sparse": 9}
_G1_AUCS = {
    "acrobot_swingup_sparse": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
    "arm_sparse": [0.9, 0.8, 0.7, 0.5, 0.5001] + [0.0] * 7,
    "pendulum_sparse": [0.0] * 9,
}


def _g1_arms() -> tuple[list[Arm], dict[str, float]]:
    """The arms in a fixed order (by arm_key) and each arm's AUC by arm_key."""
    arms: list[Arm] = []
    auc: dict[str, float] = {}
    for task, n in _G1_TASKS.items():
        pool = sorted((a for a in arm_space("rung0") if a.task == task), key=arm_key)
        ordinary = [a for a in pool if a.method not in PROTECTED_METHODS][:n]
        arms += [a for a in pool if a.method in PROTECTED_METHODS] + ordinary
        auc.update(
            {arm_key(a): v for a, v in zip(ordinary, _G1_AUCS[task], strict=True)}
        )
    return arms, auc


def _renamed_label(arm: Arm) -> str:
    """A display label whose sort order is unrelated to the real one."""
    real = (
        f"{arm.task}/{arm.method}{list(arm.method_kw)}/{arm.score}{list(arm.score_kw)}"
    )
    return hashlib.sha256(real.encode()).hexdigest()[:12] + "|" + real


def _g1_outcome(
    *, order_seed: int | None, arrival_seed: int | None
) -> tuple[list[tuple[str, int, str, str | None]], list[Decision], set[str]]:
    """Run rung 0 of the three groups and close it. Returns the statuses and the decisions,
    each arm named by arm_key, with n_results dropped, and the labels the log used."""
    arms, auc = _g1_arms()
    if order_seed is not None:
        random.Random(order_seed).shuffle(arms)
    s = _new(None, arms)
    jobs = s.next_jobs(10_000, max_rung=0)
    assert len(jobs) == 2 * len(arms)  # every rung-0 slot is issued
    if arrival_seed is not None:
        random.Random(arrival_seed).shuffle(jobs)
    for job in jobs:
        s.report(_result(job, auc.get(arm_key(job.arm), 0.0)))
    s.promotions()
    key_of = {st.arm.label(): arm_key(st.arm) for st in s.states()}

    def keys(labels: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sorted(key_of[x] for x in labels))

    decisions = [
        replace(
            d,
            n_results=0,
            candidates=tuple(
                sorted(
                    (replace(c, arm=key_of[c.arm]) for c in d.candidates),
                    key=lambda c: c.arm,
                )
            ),
            tied=keys(d.tied),
            promoted=keys(d.promoted),
            stopped=keys(d.stopped),
        )
        for d in s.decisions()
    ]
    states = sorted(
        (arm_key(st.arm), st.rung, st.status, st.stop_reason) for st in s.states()
    )
    logged = {c.arm for d in s.decisions() for c in d.candidates}
    return states, decisions, logged


def _g1_variants(monkeypatch: pytest.MonkeyPatch, variant: str, seed: int):
    if variant in ("renamed", "all"):
        monkeypatch.setattr(Arm, "label", _renamed_label)
    shuffle = variant in ("arm_order", "all")
    arrive = variant in ("arrival", "all")
    return _g1_outcome(
        order_seed=seed if shuffle else None,
        arrival_seed=seed + 100 if arrive else None,
    )


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("variant", ["arm_order", "arrival", "renamed", "all"])
def test_no_promotion_depends_on_arm_order_arrival_order_or_labels(
    monkeypatch: pytest.MonkeyPatch, variant: str, seed: int
) -> None:  # G1 at scheduler level
    base_states, base_decisions, _ = _g1_outcome(order_seed=None, arrival_seed=None)
    reasons = {d.group: d.reason for d in base_decisions if d.rung == 0}
    assert reasons == {
        "acrobot_swingup_sparse": "evidence",
        "arm_sparse": "tie_draw",
        "pendulum_sparse": "no_evidence",
    }  # guard: the scenario reached all three outcomes

    states, decisions, logged = _g1_variants(monkeypatch, variant, seed)

    renamed = variant in ("renamed", "all")
    assert all(
        ("|" in x) is renamed for x in logged
    )  # guard: the log used the labels given
    assert states == base_states
    assert decisions == base_decisions


def test_an_arm_cut_in_a_tie_draw_is_stopped_with_cut_tie_draw() -> None:
    arms, auc = _g1_arms()
    s = _new(None, arms)
    _step(s, 10_000, lambda job: auc.get(arm_key(job.arm), 0.0))
    s.promotions()
    d = next(d for d in s.decisions() if d.group == "arm_sparse" and d.rung == 0)
    (loser,) = set(d.tied) - set(
        d.promoted
    )  # one of the two tied arms took the one place
    by_label = {st.arm.label(): st for st in s.states()}
    assert d.reason == "tie_draw"
    assert (by_label[loser].status, by_label[loser].stop_reason) == (
        "pruned",
        "cut_tie_draw",
    )
    assert {by_label[x].stop_reason for x in d.stopped} == {"cut_tie_draw"}


# --- pruning at checkpoints, failures by kind, the storm (spec 4.4, 4.5, 4.11; task 5) -------


def _slot(job: Job) -> int:
    """The job's seed slot: rung r runs 100 r + k, a retry adds 1000 (spec 4.4, 4.5)."""
    return job.seed % RETRY_SEED_OFFSET % 100


def _maze_group(job: Job) -> bool:
    return job.arm.task == "maze" and job.arm.task_kw == ()


def _build_rung1_many() -> Scheduler:
    """Every rung-0 arm of maze through an all-zero rung 0: maze is at rung 1 with 21
    promoted arms (no_evidence, tie_seed 7) and their p_task variants, beside maze[lanes=5]."""
    s = _new(None, _maze())
    _step(s, 1000, _by_label({}))
    s.promotions()
    assert all(st.rung == 1 or st.status == "pruned" for st in s.states())
    return s


_RUNG1_MANY = _build_rung1_many()


def _rung1_many() -> Scheduler:
    return copy.deepcopy(_RUNG1_MANY)


_MAZE_RUNG1 = sorted(
    (
        st.arm
        for st in _RUNG1_MANY.states()
        if st.rung == 1
        and st.arm.task == "maze"
        and st.arm.task_kw == ()
        and st.arm.method not in PROTECTED_METHODS
    ),
    key=Arm.label,
)
LEAD, OTHER = _MAZE_RUNG1[0], _MAZE_RUNG1[1]
WALK_P = _arm("pendulum_sparse", "walk[p_task=0.5]/rnd")
UNIFORM_B = _arm(TASK_B, "uniform/-")
POINT_B = _arm(TASK_B, "point/-")
WALK_B = _arm(TASK_B, "walk[p_task=0.5]/rnd")
# The acrobot arms of the storm tests that fail every attempt (pre-flight ruling F4: fixed, no
# random draw): 3 of the 6 ordinary arms of _arms(TASK_A), so 3 of 8 halts.
_STORM_FAILING = frozenset(
    sorted(
        (a for a in _arms(TASK_A) if a.method not in PROTECTED_METHODS), key=Arm.label
    )[:3]
)

# Jobs issued to a scheduler by the helpers below, by (arm, seed); a job is outstanding while
# its (arm, seed) has as many recorded results as the job's attempt number.
_ISSUED: "weakref.WeakKeyDictionary[Scheduler, dict[tuple[Arm, int], Job]]" = (
    weakref.WeakKeyDictionary()
)


def _outstanding(
    s: Scheduler, *, max_rung: int | None = None
) -> dict[tuple[Arm, int], Job]:
    """Issue every pending job (up to `max_rung`); the issued jobs not yet reported."""
    pool = _ISSUED.setdefault(s, {})
    for job in s.next_jobs(10_000, max_rung=max_rung):
        pool[(job.arm, job.seed)] = job
    return {
        key: job
        for key, job in pool.items()
        if sum(r.seed == job.seed for r in s.rung_results(job.arm, job.rung))
        == job.attempt
    }


def _job_of(s: Scheduler, arm: Arm, *, seed: int) -> Job | None:
    return _outstanding(s).get((arm, seed))


def _pending_seeds(s: Scheduler, arm: Arm) -> list[int]:
    return sorted(seed for a, seed in _outstanding(s) if a == arm)


def _seeds_issued(s: Scheduler, arm: Arm) -> set[int]:
    _outstanding(s)
    return {seed for a, seed in _ISSUED[s] if a == arm}


def _arms_of(task: str, n_ordinary: int) -> list[Arm]:
    """uniform, point and the first `n_ordinary` non-protected rung-0 arms of `task`."""
    arms = [a for a in arm_space("rung0") if a.task == task]
    ordinary = [a for a in arms if a.method not in PROTECTED_METHODS][:n_ordinary]
    assert len(ordinary) == n_ordinary
    return [a for a in arms if a.method in PROTECTED_METHODS] + ordinary


def _report_until(
    s: Scheduler,
    outcome: Callable[[Job], RunResult | None],
    *,
    max_rung: int | None = None,
) -> None:
    """Report `outcome(job)` for every outstanding job it gives one for, until none is left."""
    for _ in range(20):
        todo = [
            (job, r)
            for job in _outstanding(s, max_rung=max_rung).values()
            if (r := outcome(job)) is not None
        ]
        if not todo:
            return
        for _, r in todo:
            s.report(r)
    raise AssertionError("still reporting after 20 rounds")


def _fail_every_attempt(s: Scheduler, arm: Arm, kind: str = "training") -> None:
    _report_until(s, lambda job: _fail(job, kind) if job.arm == arm else None)


def _fail_with_infra_only(s: Scheduler, arm: Arm) -> None:
    _fail_every_attempt(s, arm, "timeout")


def _ok_all_else(s: Scheduler) -> None:
    """0.3 for every outstanding rung-0 job (the arms failed before have none left)."""
    _report_until(s, lambda job: _result(job, 0.3), max_rung=0)


def _finish_slot0(s: Scheduler, n_fail: int) -> None:
    """Both rung-0 slots of the anchors and slot 0 of every ordinary arm; `n_fail` ordinary
    arms (in label order) have a training failure on their first attempt there, 0.3 elsewhere."""
    ordinary = sorted(
        (st.arm for st in s.states() if st.arm.method not in PROTECTED_METHODS),
        key=Arm.label,
    )
    failing = set(ordinary[:n_fail])

    def outcome(job: Job) -> RunResult | None:
        if job.arm.method in PROTECTED_METHODS:
            return _result(job, 0.3)
        if _slot(job) != 0:
            return None
        if job.arm in failing and job.seed < RETRY_SEED_OFFSET:
            return _fail(job)
        return _result(job, 0.3)

    _report_until(s, outcome, max_rung=0)


def _run_rung0(s: Scheduler, fail_on: dict[int, int]) -> None:
    """Every rung-0 slot; on slot k the first attempt of `fail_on[k]` distinct ordinary arms
    fails (training), each slot's failing arms taken in turn from the label order."""
    ordinary = sorted(
        (st.arm for st in s.states() if st.arm.method not in PROTECTED_METHODS),
        key=Arm.label,
    )
    failing: dict[int, set[Arm]] = {}
    start = 0
    for slot, n in sorted(fail_on.items()):
        failing[slot] = set(ordinary[start : start + n])
        start += n
    assert start <= len(ordinary)

    def outcome(job: Job) -> RunResult:
        if job.arm in failing.get(_slot(job), set()) and job.seed < RETRY_SEED_OFFSET:
            return _fail(job)
        return _result(job, 0.3)

    _report_until(s, outcome, max_rung=0)


def _run_until_quiet(
    s: Scheduler, fail: Callable[[Job], bool], order_seed: int | None = None
) -> None:
    """Drive `s` to done: each batch reported in a permutation from `order_seed` if given;
    a job for which `fail` holds is a training failure, every other one scores 0.3."""
    rng = random.Random(order_seed)
    for _ in range(100):
        # Jobs other helpers issued and left running come back too, in one fixed order.
        jobs = sorted(_outstanding(s).values(), key=lambda j: (j.arm.label(), j.seed))
        if not jobs:
            assert s.done()
            return
        if order_seed is not None:
            rng.shuffle(jobs)
        for job in jobs:
            s.report(_fail(job) if fail(job) else _result(job, 0.3))
    raise AssertionError("not quiet after 100 batches")


def _run_seeds(s: Scheduler, aucs: dict[Arm, list[float]], rest: float = 0.6) -> None:
    """Report maze's rung-1 anchors on every slot and every other live maze arm on slots
    0 .. n-1 (n the length of the lists): the named arms' AUCs by slot, `rest` otherwise."""
    n = max(len(v) for v in aucs.values())
    for job in list(_outstanding(s).values()):
        if not (_maze_group(job) and job.rung == 1):
            continue
        if job.arm.method in PROTECTED_METHODS:
            s.report(_result(job, rest))
        elif _slot(job) < n:
            s.report(
                _result(job, aucs[job.arm][_slot(job)] if job.arm in aucs else rest)
            )


def _run_rung(s: Scheduler, auc_of: AucOf) -> None:
    """Report every outstanding rung-1 job (both maze groups) until none is left."""
    _report_until(
        s, lambda job: _result(job, auc_of(job)) if job.rung == 1 else None, max_rung=1
    )


def _rung1_jobs_in_order(s: Scheduler, auc_of: AucOf, order_seed: int) -> None:
    """Every rung-1 job of maze (3 slots, anchors included), reported in a permutation drawn
    from `random.Random(order_seed)`, without calling promotions()."""
    jobs = [j for j in s.next_jobs(10_000) if _maze_group(j) and j.rung == 1]
    assert len(jobs) == 3 * len(_MAZE_RUNG1) + 6
    random.Random(order_seed).shuffle(jobs)
    for job in jobs:
        s.report(_result(job, auc_of(job)))


def _halt_with_a_job_in_flight() -> tuple[Scheduler, Job]:
    """acrobot (8 arms) halts at its first rung-0 checkpoint (3 of 8 fail every attempt) while
    slot 1 of a non-failing ordinary arm is still running."""
    s = _new(None, _arms(TASK_A))
    held = next(
        j
        for j in _outstanding(s).values()
        if j.arm.method not in PROTECTED_METHODS
        and j.arm not in _STORM_FAILING
        and _slot(j) == 1
    )

    def outcome(job: Job) -> RunResult | None:
        if job == held:
            return None
        return _fail(job) if job.arm in _STORM_FAILING else _result(job, 0.3)

    _report_until(s, outcome)
    assert s.halted_groups() == [
        (TASK_A, ())
    ]  # guard: the halt happened, held in flight
    return s, held


def _four_ordinary_arms(s: Scheduler) -> list[Arm]:
    return _MAZE_RUNG1[2:6]


def _prune_by_domination(s: Scheduler, arms: list[Arm]) -> None:
    """uniform leads maze at checkpoint 2 with (0.9, 0.9); `arms` score (0, 0) there and are
    pruned, every other ordinary arm (0.9, 0.9)."""
    _run_seeds(s, {a: [0.0, 0.0] for a in arms}, rest=0.9)
    assert all(s.state(a).status == "pruned" for a in arms)  # guard: they were pruned


def _fail_with_timeouts(s: Scheduler, arms: list[Arm]) -> None:
    _report_until(
        s, lambda job: _fail(job, "timeout") if job.arm in arms else None, max_rung=1
    )


def _arm_at_rung1_with(ok: list[float], failed_slots: int) -> tuple[Scheduler, Arm]:
    """task A at rung 1 (_three_arms_at_rung1): WALK_A scores `ok` on its first slots and has
    a training failure on every attempt of the `failed_slots` after them; the rest 0.5."""
    s, (arm, _, _) = _three_arms_at_rung1()
    assert len(ok) + failed_slots == s.config.seeds_per_rung[1]

    def outcome(job: Job) -> RunResult | None:
        if job.rung != 1:
            return None
        if job.arm == arm:
            return _result(job, ok[_slot(job)]) if _slot(job) < len(ok) else _fail(job)
        return _result(job, 0.5)

    _report_until(s, outcome, max_rung=1)
    return s, arm


def test_one_lucky_seed_prunes_nobody() -> None:  # W2 section 3.2, ruling F3
    # Anchors on every slot, every ordinary arm on slots 0-1: checkpoint 2 runs. One lucky
    # arm at (0.9, 0.0): lcb 0.45 - 2 * 0.402 / sqrt(2) = -0.119; the (0, 0) arms reach
    # ucb 0 + 2 * 0.163 / sqrt(2) = 0.231 > -0.119, so nobody is pruned.
    s = _rung1_many()
    jobs = [
        j
        for j in s.next_jobs(10_000)
        if _maze_group(j) and (j.arm.method in PROTECTED_METHODS or _slot(j) in (0, 1))
    ]
    lucky = LEAD
    for job in jobs:
        s.report(_result(job, 0.9 if job.arm == lucky and _slot(job) == 0 else 0.0))
    assert ("maze", (), 1, 2) in [(*g, r, k) for g, r, k in s.checkpoints()]  # guard
    assert len({j.arm for j in jobs}) > 16
    assert not any(st.status == "pruned" and st.rung == 1 for st in s.states())


def test_rung0_is_decided_by_its_promotion_alone() -> None:  # spec 4.4
    # V00_A at (0.9, 0.9) would dominate (0, 0) arms at rung 0 (lcb 0.669 > ucb 0.231), but
    # rung 0 has no pruning: its checkpoints run the storm and failure checks only.
    s = _new(None, SMALL_A)
    _step(s, 100, _by_label({V00_A.label(): 0.9}))
    assert {k for g, r, k in s.checkpoints() if r == 0} == {1, 2}  # guard: they ran
    assert not any(d.kind == "prune" for d in s.decisions())
    assert {s.state(a).status for a in (V02_A, V05_A)} == {"active"}


def test_a_leader_that_regresses_never_pruned_on_one_seed() -> None:  # 0.3, then 0, 0
    s = _rung1_many()
    seen: Counter[Arm] = Counter()

    def auc_of(job: Job) -> float:
        seen[job.arm] += 1
        return 0.3 if job.arm == LEAD and seen[LEAD] == 1 else 0.0

    _run_rung(s, auc_of)
    assert {k for g, r, k in s.checkpoints() if g == ("maze", ()) and r == 1} == {
        1,
        2,
        3,
    }
    assert not any(d.kind == "prune" for d in s.decisions())


def test_nothing_is_pruned_before_the_checkpoint() -> None:  # spec 4.4
    s = _rung1_many()
    jobs = [
        j
        for j in s.next_jobs(10_000)
        if _maze_group(j) and (j.arm.method in PROTECTED_METHODS or _slot(j) in (0, 1))
    ]
    jobs.sort(
        key=lambda j: j.arm.method not in PROTECTED_METHODS
    )  # the last is not an anchor
    for job in jobs[:-1]:
        s.report(_result(job, 0.9 if job.arm == LEAD else 0.0))
    assert not any(
        d.kind == "prune" for d in s.decisions()
    )  # one slot of one arm is out
    s.report(_result(jobs[-1], 0.9 if jobs[-1].arm == LEAD else 0.0))
    assert any(d.kind == "prune" for d in s.decisions())


def _other_late(job: Job) -> float:
    """OTHER is (0.0, 0.0, 0.9): dominated on slots 0-1, not once its slot 2 is in."""
    if job.arm == OTHER:
        return 0.9 if _slot(job) == 2 else 0.0
    return 0.9 if job.arm == LEAD else 0.6


def test_pruned_set_does_not_depend_on_arrival_order_within_a_rung() -> None:  # G1
    pruned = set()
    for order_seed in range(5):
        s = _rung1_many()
        _rung1_jobs_in_order(s, _other_late, order_seed)
        pruned.add(
            frozenset(
                st.arm for st in s.states() if st.status == "pruned" and st.rung == 1
            )
        )
    assert len(pruned) == 1 and OTHER in next(iter(pruned))


@given(
    st.randoms(use_true_random=False),
    st.lists(st.floats(0.0, 1.0), min_size=64, max_size=64),
)
@settings(max_examples=25, deadline=None)
def test_pruned_set_is_the_same_for_any_arrival_order(
    rnd: random.Random, aucs: list[float]
) -> None:  # G1, property form
    table: dict[
        tuple[Arm, int], float
    ] = {}  # (arm, seed) -> AUC, fixed before any order

    def pruned(
        shuffle: bool,
    ) -> tuple[set[Arm], list[tuple[str, int, tuple[str, ...]]]]:
        s = _rung1_many()
        jobs = s.next_jobs(10_000)
        for j in sorted(jobs, key=lambda j: (j.arm.label(), j.seed)):
            table.setdefault((j.arm, j.seed), aucs[len(table) % 64])
        for j in jobs:  # LEAD (0.95 each) dominates OTHER (0.0 each) at checkpoint 2
            if j.arm in (LEAD, OTHER):
                table[(j.arm, j.seed)] = 0.95 if j.arm == LEAD else 0.0
        if shuffle:
            rnd.shuffle(jobs)
        for j in jobs:
            s.report(_result(j, table[(j.arm, j.seed)]))
        prunes = sorted(
            (d.group, d.rung, d.stopped) for d in s.decisions() if d.kind == "prune"
        )
        return {st.arm for st in s.states() if st.status == "pruned"}, prunes

    shuffled, issued = pruned(True), pruned(False)
    assert OTHER in issued[0]  # guard: every example prunes
    assert shuffled == issued


def test_dominated_arm_is_pruned_with_two_seeds_each_and_logged() -> None:
    # LEAD (0.9, 0.9): lcb 0.9 - 0.231 = 0.669; OTHER (0, 0): ucb 0.231; the rest at 0.6:
    # ucb 0.831, not pruned.
    s = _rung1_many()
    _run_seeds(s, {LEAD: [0.9, 0.9], OTHER: [0.0, 0.0]})
    assert (
        s.state(OTHER).status == "pruned" and s.state(OTHER).stop_reason == "dominated"
    )
    (d,) = [d for d in s.decisions() if d.kind == "prune"]
    assert (d.reason, d.leader, d.stopped) == (
        "dominated",
        LEAD.label(),
        (OTHER.label(),),
    )
    other = next(c for c in d.candidates if c.arm == OTHER.label())
    assert (other.n_ok, other.score, other.seed_failures) == (2, 0.0, 0)


def _feed(s: Scheduler, stream: list[tuple[float, str]], k: int) -> None:
    """k jobs per call; each job's outcome is the next item of `stream` (cycled): an ok result
    with that AUC, or a timeout. LEAD's ok results score 0.95 and OTHER's 0.0, so a prune is
    in reach. Stops when rung 1 has no job left."""
    n = 0
    for _ in range(5000):
        jobs = s.next_jobs(k, max_rung=1)
        if not jobs:
            return
        for job in jobs:
            auc, kind = stream[n % len(stream)]
            n += 1
            auc = {LEAD: 0.95, OTHER: 0.0}.get(job.arm, auc)
            s.report(_result(job, auc) if kind == "ok" else _fail(job, kind))
    raise AssertionError("rung 1 did not finish")


@given(
    st.lists(
        st.tuples(st.floats(0.0, 1.0), st.sampled_from(["ok"] * 9 + ["timeout"])),
        min_size=150,
        max_size=150,
    ),
    st.integers(1, 9),
)
@settings(max_examples=30, deadline=None)
def test_every_prune_had_the_minimum_seeds_on_both_sides(
    stream: list[tuple[float, str]], k: int
) -> None:
    s = _rung1_many()
    _feed(s, stream, k)
    assert [c for c in s.checkpoints() if c[1] == 1]  # guard: rung-1 checkpoints ran
    prunes = [d for d in s.decisions() if d.kind == "prune"]
    # A stream heavy in timeouts can leave LEAD or OTHER without its base seeds.
    assume(prunes)
    for d in prunes:
        n_ok = {c.arm: c.n_ok for c in d.candidates}
        assert d.leader is not None
        assert all(n_ok[a] >= 2 for a in d.stopped) and n_ok[d.leader] >= 2


def test_training_failure_gets_one_retry_on_a_fresh_seed() -> None:
    s = _new(None, [UNIFORM_A, POINT_A, WALK_A])
    job = _job_of(s, WALK_A, seed=0)
    assert job is not None
    s.report(_fail(job))
    retry = _job_of(s, WALK_A, seed=1000)
    assert retry is not None
    s.report(_fail(retry))
    assert _seeds_issued(s, WALK_A) & {2000} == set()
    assert _seeds_issued(s, WALK_A) == {0, 1, 1000}


def test_non_finite_failure_is_not_retried() -> None:
    s = _new(None, [UNIFORM_A, POINT_A, WALK_A])
    job = _job_of(s, WALK_A, seed=0)
    assert job is not None
    s.report(_fail(job, "non_finite"))
    assert _pending_seeds(s, WALK_A) == [1]
    assert s.seed_failures(WALK_A) == 1


def test_infrastructure_failure_is_reissued_twice_on_the_same_seed_and_is_not_evidence() -> (
    None
):  # ruling R-B
    s = _new(None, [UNIFORM_A, POINT_A, WALK_A])
    attempts = []
    for _ in range(3):  # attempts 0, 1, 2 on seed 0
        job = _job_of(s, WALK_A, seed=0)
        assert job is not None
        attempts.append(job.attempt)
        s.report(_fail(job, "timeout"))
    assert attempts == [0, 1, 2]
    assert (
        _pending_seeds(s, WALK_A) == [1] and s.halted_groups() == []
    )  # out of attempts
    assert s.seed_failures(WALK_A) == 1 and not any(
        d.kind == "fail" for d in s.decisions()
    )


def test_an_infrastructure_reissue_keeps_the_seed_and_records_both_results(
    tmp_path: Path,
) -> None:  # ruling R-B
    s = _new(tmp_path, [UNIFORM_A, POINT_A, WALK_A])
    first = _job_of(s, WALK_A, seed=0)
    assert first is not None
    s.report(_fail(first, "timeout"))
    again = _job_of(s, WALK_A, seed=0)
    assert again is not None and again.attempt == 1
    s.report(_result(again, 0.4))
    rows = [
        json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()
    ]
    walk = [
        (r["seed"], r["attempt"], r["status"])
        for r in rows
        if r["arm_id"] == _arm_id(WALK_A, BUDGETS[0])
    ]
    assert walk == [(0, 0, "failed"), (0, 1, "ok")]  # no ConflictingResultError
    assert [r.seed for r in s.rung_results(WALK_A, 0) if r.status == "ok"] == [0]
    loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id)
    assert loaded.state(WALK_A).results == s.state(WALK_A).results


def test_a_training_failure_retry_moves_the_seed() -> (
    None
):  # ruling R-B, the other path
    s = _new(None, [UNIFORM_A, POINT_A, WALK_A])
    job = _job_of(s, WALK_A, seed=0)
    assert job is not None
    s.report(_fail(job))
    assert 1000 in _pending_seeds(s, WALK_A) and 0 not in _pending_seeds(s, WALK_A)


def test_retry_parity_between_a_protected_and_an_ordinary_arm() -> None:
    s = _new(None, [UNIFORM_A, POINT_A, WALK_A])
    for arm in (POINT_A, WALK_A):  # seed slot 0 fails twice, slot 1 is ok
        for seed in (0, 1000):
            job = _job_of(s, arm, seed=seed)
            assert job is not None
            s.report(_fail(job))
        job = _job_of(s, arm, seed=1)
        assert job is not None
        s.report(_result(job, 0.2))
    assert _seeds_issued(s, POINT_A) == _seeds_issued(s, WALK_A) == {0, 1, 1000}
    assert s.state(POINT_A).status == s.state(WALK_A).status == "active"
    assert s.seed_failures(POINT_A) == s.seed_failures(WALK_A) == 1


def test_an_arm_out_of_attempts_on_one_slot_stays_live_while_another_runs() -> None:
    # Spec 4.5: an arm fails only at the rung's last checkpoint, never on arrival or at an
    # earlier one. The anchors finish first, WALK's slot 0 runs out of attempts, so
    # checkpoint 1 runs while WALK's slot 1 is still running.
    s = _new(None, [UNIFORM_A, POINT_A, WALK_A])
    _report_until(
        s,
        lambda job: _result(job, 0.3) if job.arm.method in PROTECTED_METHODS else None,
    )
    for seed in (0, 1000):
        job = _job_of(s, WALK_A, seed=seed)
        assert job is not None
        s.report(_fail(job))
    running = _job_of(s, WALK_A, seed=1)
    assert running is not None
    assert [c[1:] for c in s.checkpoints()] == [
        (0, 1)
    ]  # guard: checkpoint 1 ran, 2 not
    assert s.state(WALK_A).status == "active" and s.is_live(running)
    assert not any(d.kind == "fail" for d in s.decisions())


def test_arm_with_a_failed_seed_and_ok_seeds_is_still_ranked() -> None:
    s, arm = _arm_at_rung1_with(ok=[0.6, 0.6], failed_slots=1)
    s.promotions()
    d = next(d for d in s.decisions() if d.kind == "promotion" and d.rung == 1)
    rec = next(c for c in d.candidates if c.arm == arm.label())
    assert (rec.n_ok, rec.seed_failures, rec.score) == (2, 1, pytest.approx(0.6))
    assert s.state(arm).status != "failed"


def test_arm_with_no_ok_seed_fails_with_a_logged_reason() -> None:
    s = _new(None, [UNIFORM_A, POINT_A, WALK_A, BALL_A, GEN_A])
    _fail_every_attempt(s, WALK_A)
    assert s.state(WALK_A).status == "active"  # not on arrival
    _ok_all_else(s)
    assert (s.state(WALK_A).status, s.state(WALK_A).stop_reason) == (
        "failed",
        "failure",
    )
    (d,) = [d for d in s.decisions() if d.kind == "fail"]
    assert (d.reason, d.stopped, dict(d.causes)) == (
        "failure",
        (WALK_A.label(),),
        {"training": 4},
    )


@pytest.mark.parametrize("order_seed", range(5))
def test_failure_storm_halts_the_group_and_fails_no_arm(order_seed: int) -> None:
    # Ruling F4: exactly 3 of acrobot's 6 ordinary arms fail every attempt; uniform never does.
    s = _new(None, _arms(TASK_A) + _arms("pendulum_sparse"))
    _run_until_quiet(
        s, fail=lambda job: job.arm in _STORM_FAILING, order_seed=order_seed
    )
    acro = [st for st in s.states() if st.arm.task == TASK_A]
    assert s.halted_groups() == [(TASK_A, ())]
    assert all(st.status == "halted" and st.stop_reason == "halted" for st in acro)
    (d,) = [d for d in s.decisions() if d.kind == "halt"]
    assert (d.reason, d.group, d.rung, dict(d.causes)) == (
        "halt",
        TASK_A,
        0,
        {"training": 3},
    )
    assert d.stopped == tuple(sorted(st.arm.label() for st in acro))
    assert not any(d.kind == "fail" for d in s.decisions())
    assert not any(j.arm.task == TASK_A for j in s.next_jobs(1000))
    assert any(st.rung >= 1 for st in s.states() if st.arm.task == "pendulum_sparse")


def test_jobs_of_a_halted_group_are_not_live() -> None:
    s, job = _halt_with_a_job_in_flight()
    assert s.is_live(job) is False


@pytest.mark.parametrize(
    ("n_arms", "n_fail", "halts"),
    [(7, 3, False), (8, 2, False), (8, 3, True), (20, 4, False), (20, 5, True)],
)
def test_storm_threshold(n_arms: int, n_fail: int, halts: bool) -> None:  # R-C, R-D
    # n_arms arms in all (the two anchors included) finish slot 0; n_fail ordinary ones had a
    # training failure there. Halt at max(3, ceil(0.25 n)) among at least 8: 3 of 8, 5 of 20.
    s = _new(None, _arms_of("pendulum_sparse", n_ordinary=n_arms - 2))
    _finish_slot0(s, n_fail=n_fail)
    assert [c for c in s.checkpoints() if c[1:] == (0, 1)]  # guard: checkpoint 1 ran
    assert (s.halted_groups() == [("pendulum_sparse", ())]) is halts


def test_common_seeds_leave_out_an_arm_ok_only_on_a_retry_seed() -> None:  # spec 4.4
    # OTHER fails seed 100 (training) and scores 0.0 on its retry seed 1100 and on seed 101:
    # on base seeds it has slot 1 only, so it takes no part at checkpoint 2, though (0, 0)
    # would be dominated by LEAD's (0.9, 0.9).
    s = _rung1_many()
    first = _job_of(s, OTHER, seed=100)
    assert first is not None
    s.report(_fail(first))
    retry = _job_of(s, OTHER, seed=1100)
    assert retry is not None
    s.report(_result(retry, 0.0))
    _run_seeds(s, {LEAD: [0.9, 0.9], OTHER: [0.0, 0.0]})
    assert (("maze", ()), 1, 2) in s.checkpoints()  # guard: checkpoint 2 ran
    assert s.state(OTHER).status == "active"
    assert not any(OTHER.label() in d.stopped for d in s.decisions())


def test_a_storm_at_the_last_checkpoint_halts_before_any_arm_fails() -> (
    None
):  # spec 4.5
    # acrobot, 8 arms. Two ordinary arms fail every attempt on both slots (2 of 8 on slot 0:
    # no storm at checkpoint 1); a third fails every attempt on slot 1 only, so 3 of 8 fail on
    # slot 1 and checkpoint 2, the rung's last, halts. The two arms with no ok seed are not
    # failed: the storm check comes first.
    ordinary = sorted(
        (a for a in _arms(TASK_A) if a.method not in PROTECTED_METHODS), key=Arm.label
    )
    both, slot1 = set(ordinary[:2]), ordinary[2]
    s = _new(None, _arms(TASK_A))

    def outcome(job: Job) -> RunResult:
        if job.arm in both or (job.arm == slot1 and _slot(job) == 1):
            return _fail(job)
        return _result(job, 0.3)

    _report_until(s, outcome)
    assert [c[1:] for c in s.checkpoints()] == [(0, 1), (0, 2)]  # guard
    assert s.halted_groups() == [(TASK_A, ())]
    (d,) = [d for d in s.decisions() if d.kind == "halt"]
    assert (d.rung, dict(d.causes), len(d.stopped)) == (0, {"training": 3}, 8)
    assert not any(d.kind == "fail" for d in s.decisions())
    assert {s.state(a).status for a in both} == {"halted"}


def test_non_finite_failures_count_toward_a_storm() -> None:  # spec 4.5
    # 8 arms; 3 ordinary ones have a non_finite failure on slot 0 (no retry): 3 of 8 halts.
    s = _new(None, _arms_of("pendulum_sparse", n_ordinary=6))
    ordinary = sorted(
        (st.arm for st in s.states() if st.arm.method not in PROTECTED_METHODS),
        key=Arm.label,
    )
    failing = set(ordinary[:3])

    def outcome(job: Job) -> RunResult | None:
        if job.arm.method not in PROTECTED_METHODS and _slot(job) != 0:
            return None
        return _fail(job, "non_finite") if job.arm in failing else _result(job, 0.3)

    _report_until(s, outcome, max_rung=0)
    assert s.halted_groups() == [("pendulum_sparse", ())]
    (d,) = [d for d in s.decisions() if d.kind == "halt"]
    assert dict(d.causes) == {"non_finite": 3}


def test_infrastructure_failures_do_not_make_a_storm() -> None:
    # 8 arms, 3 of them time out on their first attempt on slot 0: not evidence (ruling R-B).
    s = _new(None, _arms_of("pendulum_sparse", n_ordinary=6))
    ordinary = sorted(
        (st.arm for st in s.states() if st.arm.method not in PROTECTED_METHODS),
        key=Arm.label,
    )
    failing = set(ordinary[:3])

    def outcome(job: Job) -> RunResult | None:
        if job.arm.method not in PROTECTED_METHODS and _slot(job) != 0:
            return None
        if job.arm in failing and job.attempt == 0:
            return _fail(job, "timeout")
        return _result(job, 0.3)

    _report_until(s, outcome, max_rung=0)
    assert [c for c in s.checkpoints() if c[1:] == (0, 1)]  # guard: checkpoint 1 ran
    assert s.halted_groups() == []


def test_failures_on_different_slots_do_not_add_up() -> None:  # ruling R-C: per slot
    # 12 ordinary arms (14 in all); 2 fail on slot 0 and 2 others on slot 1: 2 per slot, below
    # max(3, ceil(3.5)) = 4; 4 over the rung, which a cumulative count would halt on.
    s = _new(None, _arms_of("pendulum_sparse", n_ordinary=12))
    _run_rung0(s, fail_on={0: 2, 1: 2})
    assert [
        c for c in s.checkpoints() if c[1:] == (0, 2)
    ]  # guard: both checkpoints ran
    assert s.halted_groups() == []


def test_one_arm_that_keeps_failing_is_not_a_storm() -> None:
    s = _new(None, _arms("pendulum_sparse") + [WALK_P])
    _fail_every_attempt(s, WALK_P)
    _ok_all_else(s)
    assert s.halted_groups() == [] and s.state(WALK_P).status == "failed"


def test_an_anchor_slot_held_back_holds_back_the_prune() -> None:  # R10
    s = _rung1_many()
    uniform = next(
        st.arm
        for st in s.states()
        if st.arm.method == "uniform" and st.arm.task == "maze" and st.arm.task_kw == ()
    )
    jobs = [j for j in s.next_jobs(10_000) if _maze_group(j) and j.rung == 1]
    held = next(j for j in jobs if j.arm == uniform and _slot(j) == 2)
    for job in jobs:
        if job != held and (
            job.arm.method in PROTECTED_METHODS or _slot(job) in (0, 1)
        ):
            s.report(_result(job, 0.9 if job.arm in (LEAD, uniform) else 0.0))
    assert not any(d.kind == "prune" for d in s.decisions())  # uniform's slot 2 is out
    s.report(_result(held, 0.9))
    assert any(d.kind == "prune" and OTHER.label() in d.stopped for d in s.decisions())


def test_quota_is_the_same_after_prunes_and_after_failures() -> None:
    def quota(stop: Callable[[Scheduler, list[Arm]], None], status: str) -> int:
        s = _rung1_many()
        arms = _four_ordinary_arms(s)
        stop(s, arms)
        _run_rung(s, lambda job: 0.4)
        s.promotions()
        assert {s.state(a).status for a in arms} == {status}  # guard
        return next(
            d
            for d in s.decisions()
            if d.kind == "promotion" and d.rung == 1 and d.group == "maze"
        ).quota

    assert quota(_prune_by_domination, "pruned") == quota(_fail_with_timeouts, "failed")


def test_anchor_with_no_ok_seed_halts_the_group() -> None:
    s = _new(None, [UNIFORM_A, POINT_A, WALK_A, BALL_A])
    _fail_every_attempt(s, UNIFORM_A)
    _ok_all_else(s)
    (d,) = [d for d in s.decisions() if d.kind == "halt"]
    assert dict(d.causes) == {"anchor_failed": 1}
    assert d.stopped == tuple(sorted(a.label() for a in (POINT_A, WALK_A, BALL_A)))
    assert s.state(UNIFORM_A).status == "failed" and s.state(WALK_A).status == "halted"
    assert s.halted_groups() == [(TASK_A, ())]


def test_group_whose_ordinary_arms_all_fail_closes_without_a_crash() -> None:  # Focus 2
    s = _new(None, [UNIFORM_A, POINT_A, WALK_A, UNIFORM_B, POINT_B, WALK_B])
    _fail_with_infra_only(s, WALK_A)
    _run_until_quiet(s, fail=lambda job: False)
    assert s.state(WALK_A).status == "failed" and s.state(UNIFORM_A).status == "final"
    assert s.done()


def test_late_result_for_a_stopped_arm_changes_nothing() -> None:  # Review Focus 3
    s, job = _halt_with_a_job_in_flight()
    n = len(s.decisions())
    before = [st.status for st in s.states()]
    s.report(_result(job, 0.9))
    assert [st.status for st in s.states()] == before and len(s.decisions()) == n
    assert job.seed in {r.seed for r in s.state(job.arm).results}


def test_every_stopped_arm_has_one_stop_reason_and_one_decision() -> (
    None
):  # G3, task 5 part
    s = _new(
        None, [UNIFORM_A, POINT_A, WALK_A, BALL_A, GEN_A] + _arms("pendulum_sparse")
    )
    _fail_every_attempt(s, WALK_A)
    _run_until_quiet(s, fail=lambda job: False)
    named = Counter(a for d in s.decisions() for a in d.stopped)
    stopped = [st for st in s.states() if st.status not in LIVE]
    assert stopped and all(st.stop_reason is not None for st in stopped)
    assert named == Counter(st.arm.label() for st in stopped)


def test_checkpoints_and_halts_survive_save_and_load(tmp_path: Path) -> None:
    s = _new(tmp_path, _arms(TASK_A))
    _report_until(
        s, lambda job: _fail(job) if job.arm in _STORM_FAILING else _result(job, 0.3)
    )
    assert s.halted_groups() == [(TASK_A, ())]
    loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id)
    assert (
        loaded.checkpoints() == s.checkpoints()
        and loaded.halted_groups() == s.halted_groups()
    )
    assert loaded.decisions() == s.decisions()


# --- G1 through a rung-1 checkpoint that prunes (review of b24aed4, the interim order) -------


def _arrive(jobs: list[Job], arrival: int | str | None, rng: random.Random) -> None:
    """Reorder `jobs` in place: as issued (None), reversed, or shuffled by `rng`."""
    if arrival == "reversed":
        jobs.reverse()
    elif arrival is not None:
        rng.shuffle(jobs)


def _g1_rung1_outcome(
    *, order_seed: int | None, arrival: int | str | None
) -> tuple[
    list[tuple[str, int, str, str | None]], list[Decision], list[tuple[str, int]]
]:
    """maze through an all-zero rung 0 and all of rung 1, where the arm with the lowest
    arm_key scores 0.9, the next (0, 0, 0.9) by slot and everyone else 0.6, then promotions().
    Returns the statuses and the decisions (by arm_key, n_results dropped, sorted; the log's
    order across groups follows arrival, which is not a decision), and every job in the order
    issued, as (arm_key, seed). Reversed arrival brings the (0, 0, 0.9) arm's 0.9 first,
    which saved it from the old per-result prune."""
    arms = _maze()
    if order_seed is not None:
        random.Random(order_seed).shuffle(arms)
    s = _new(None, arms)
    rng = random.Random(arrival if isinstance(arrival, int) else 0)
    jobs = s.next_jobs(10_000)
    issued = [(arm_key(j.arm), j.seed) for j in jobs]
    _arrive(jobs, arrival, rng)
    for job in jobs:
        s.report(_result(job, 0.0))
    s.promotions()
    rung1 = sorted(
        (
            st.arm
            for st in s.states()
            if st.rung == 1
            and (st.arm.task, st.arm.task_kw) == ("maze", ())
            and st.arm.method not in PROTECTED_METHODS
        ),
        key=arm_key,
    )
    lead, late = rung1[0], rung1[1]

    def auc(job: Job) -> float:
        if job.arm == late:
            return 0.9 if _slot(job) == 2 else 0.0
        return 0.9 if job.arm == lead else 0.6

    jobs = s.next_jobs(10_000)
    assert {j.rung for j in jobs} == {1}
    issued += [(arm_key(j.arm), j.seed) for j in jobs]
    _arrive(jobs, arrival, rng)
    for job in jobs:
        s.report(_result(job, auc(job)))
    s.promotions()
    key_of = {st.arm.label(): arm_key(st.arm) for st in s.states()}

    def keys(labels: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sorted(key_of[x] for x in labels))

    decisions = sorted(
        (
            replace(
                d,
                n_results=0,
                candidates=tuple(
                    sorted(
                        (replace(c, arm=key_of[c.arm]) for c in d.candidates),
                        key=lambda c: c.arm,
                    )
                ),
                tied=keys(d.tied),
                promoted=keys(d.promoted),
                stopped=keys(d.stopped),
                leader=None if d.leader is None else key_of[d.leader],
            )
            for d in s.decisions()
        ),
        key=lambda d: (d.group, d.rung, d.kind, d.stopped),
    )
    states = sorted(
        (arm_key(st.arm), st.rung, st.status, st.stop_reason) for st in s.states()
    )
    return states, decisions, issued


@pytest.mark.parametrize(
    ("order_seed", "arrival"),
    [
        (0, None),
        (1, None),
        (None, "reversed"),
        (None, 102),
        (None, 104),
        (2, "reversed"),
        (3, 102),
    ],
    # Every arrival variant gives another outcome on the base scheduler's per-result prune
    # (checked against b24aed4: arrival seeds 100 and 101 did not, 102 and 104 do).
    ids=["arms0", "arms1", "reversed", "arrival102", "arrival104", "both_rev", "both"],
)
def test_no_rung1_decision_depends_on_arm_order_or_arrival_order(
    order_seed: int | None, arrival: int | str | None
) -> None:  # G1 at scheduler level, through a rung-1 checkpoint that prunes
    base_states, base_decisions, base_issued = _g1_rung1_outcome(
        order_seed=None, arrival=None
    )
    # guard: an arm was pruned by domination at rung 1, and rung 1 was closed
    assert any(
        rung == 1 and reason == "dominated" for _, rung, _, reason in base_states
    )
    assert any(d.rung == 1 for d in base_decisions if d.kind == "promotion")
    states, decisions, issued = _g1_rung1_outcome(
        order_seed=order_seed, arrival=arrival
    )
    assert states == base_states
    assert decisions == base_decisions
    # The issue order (spec 4.6) is the same sequence of (arm_key, seed): it reads no arm
    # position, and the rung-1 order is fixed by results, not by the order they arrived in.
    assert issued == base_issued


# --- allocation, seed ranges, group states (spec 4.4 seeds, 4.6, 4.7, 4.11 G5; task 6) --------

TASK_P, TASK_R = "pendulum_sparse", "ramp_deceptive"


def _run_to_final(s: Scheduler) -> Scheduler:
    """Report 0.5 for every job until the sweep is done (equal AUCs: nothing is pruned)."""
    _report_until(s, lambda job: _result(job, 0.5))
    assert s.done()  # guard: the sweep ran to its end
    return s


def _run_to_rung1(s: Scheduler) -> None:
    """Rung 0 with `uniform` at 0.9 and every other arm at 0.0, then promotions()."""
    _report_until(
        s,
        lambda job: _result(job, 0.9 if job.arm.method == "uniform" else 0.0),
        max_rung=0,
    )
    s.promotions()
    assert any(st.rung == 1 for st in s.states())  # guard: rung 0 closed


def _record_issued(issued: dict[tuple[Arm, int], set[int]], jobs: list[Job]) -> None:
    for job in jobs:
        issued.setdefault((job.arm, job.rung), set()).add(_slot(job))


def _slots_issued(
    s: Scheduler, issued: dict[tuple[Arm, int], set[int]]
) -> list[tuple[GroupKey, int, dict[Arm, int]]]:
    """(group, rung, {arm: seed slots issued at the rung}) for every (group, rung) with a live
    arm, counting the live arms on that rung."""
    out: dict[tuple[GroupKey, int], dict[Arm, int]] = {}
    for arm_st in s.states():
        if arm_st.status in LIVE:
            key = (group_of(arm_st.arm), arm_st.rung)
            out.setdefault(key, {})[arm_st.arm] = len(
                issued.get((arm_st.arm, arm_st.rung), set())
            )
    return [(g, r, arms) for (g, r), arms in out.items()]


def _two_groups_at_rung1() -> Scheduler:
    s = _new(None, _arms(TASK_P) + _arms(TASK_R))
    _report_until(s, lambda job: _result(job, 0.3), max_rung=0)
    s.promotions()
    rung1 = {st.arm.task for st in s.states() if st.rung == 1 and st.status in LIVE}
    assert rung1 == {TASK_P, TASK_R}  # guard: both groups are at rung 1
    return s


def _ordinary(jobs: list[Job]) -> list[Job]:
    return [j for j in jobs if j.arm.method not in PROTECTED_METHODS]


def _first_ordinary_job(s: Scheduler) -> Job:
    return _ordinary(s.next_jobs(10_000))[0]


def _two_groups_at_final() -> Scheduler:
    s = _two_groups_at_rung1()
    _report_until(
        s, lambda job: _result(job, 0.3) if job.rung == 1 else None, max_rung=1
    )
    s.promotions()
    for task in (TASK_P, TASK_R):  # guard: both groups reached the final rung
        assert any(st.rung == 2 and st.arm.task == task for st in s.states())
    return s


def _finish_group(s: Scheduler, task: str) -> None:
    """Every final-rung job of `task`'s group at 0.5 (equal AUCs: nothing is pruned)."""
    _report_until(
        s,
        lambda job: (
            _result(job, 0.5)
            if (job.arm.task, job.arm.task_kw, job.rung) == (task, (), 2)
            else None
        ),
    )


def _report_n(s: Scheduler, task: str, n: int) -> None:
    """Report 0.5 for `n` outstanding final-rung jobs of `task`, in (label, seed) order."""
    jobs = sorted(
        (
            j
            for j in _outstanding(s).values()
            if (j.arm.task, j.arm.task_kw, j.rung) == (task, (), 2)
        ),
        key=lambda j: (j.arm.label(), j.seed),
    )
    assert len(jobs) > n  # guard: the group is left with work outstanding
    for job in jobs[:n]:
        s.report(_result(job, 0.5))


def test_each_rung_runs_its_own_seed_range() -> None:  # spec 4.4, defect 25
    s = _run_to_final(_new(None, _arms(TASK_P)))
    for rung, want in ((0, {0, 1}), (1, {100, 101, 102}), (2, set(range(200, 205)))):
        got = {
            r.seed
            for st in s.states()
            for r in s.rung_results(st.arm, rung)
            if r.status == "ok"
        }
        assert got == want, rung


def test_a_training_failure_retry_at_rung1_moves_by_1000_and_keeps_its_slot() -> None:
    # spec 4.5: the retry of slot 0 at rung 1 runs on 100 + 1000 = 1100 and counts for slot 0.
    s = _new(None, _arms(TASK_P))
    _run_to_rung1(s)
    arm = next(
        st.arm
        for st in sorted(s.states(), key=lambda st: st.arm.label())
        if st.rung == 1 and st.status in LIVE and st.arm.method not in PROTECTED_METHODS
    )
    first = _job_of(s, arm, seed=100)
    assert first is not None
    s.report(_fail(first))
    retry = _job_of(s, arm, seed=1100)
    assert retry is not None and retry.attempt == 0
    s.report(_result(retry, 0.5))
    _report_until(
        s, lambda job: _result(job, 0.5) if job.rung == 1 else None, max_rung=1
    )
    ok = sorted(r.seed for r in s.rung_results(arm, 1) if r.status == "ok")
    assert ok == [101, 102, 1100]


def test_no_rung_seed_range_or_retry_seed_collides_with_another_rungs() -> None:
    # The widest config the checks accept: every rung at SEED_STRIDE seeds, the most rungs.
    stride = scheduler_module.SEED_STRIDE
    assert (stride, RETRY_SEED_OFFSET) == (100, 1000)
    n_rungs = RETRY_SEED_OFFSET // stride
    widest = SchedulerConfig(
        rung_budgets=tuple(range(1, n_rungs + 1)),
        seeds_per_rung=(stride,) * n_rungs,
        tie_seed=0,
    )
    seen: dict[int, int] = {}
    for rung, n in enumerate(widest.seeds_per_rung):
        for slot in range(n):
            for attempt in range(scheduler_module.RETRIES + 1):
                seed = stride * rung + slot + RETRY_SEED_OFFSET * attempt
                assert seen.setdefault(seed, rung) == rung, seed
                assert divmod(seed % RETRY_SEED_OFFSET, stride) == (rung, slot)
    with pytest.raises(
        ValueError, match="seeds"
    ):  # one more seed than the stride holds
        SchedulerConfig(
            rung_budgets=BUDGETS, seeds_per_rung=(2, stride + 1, 5), tie_seed=0
        )
    with pytest.raises(
        ValueError, match="rungs"
    ):  # one more rung than the offset holds
        SchedulerConfig(
            rung_budgets=tuple(range(1, n_rungs + 2)),
            seeds_per_rung=(2,) * (n_rungs + 1),
            tie_seed=0,
        )


@settings(max_examples=15, deadline=None)
@given(st.lists(st.integers(1, 9), min_size=40, max_size=40), st.integers(0, 2**31 - 1))
def test_anchors_are_never_behind(batch_sizes: list[int], tie_seed: int) -> None:
    # G5, spec 4.6 invariant (a): no non-protected arm of a (group, rung) has a slot issued
    # while a live anchor there has a slot not yet issued.
    s = _new(None, _arms(TASK_P) + _arms(TASK_R), tie_seed=tie_seed)
    issued: dict[tuple[Arm, int], set[int]] = {}
    checked_rungs: set[int] = set()
    for k in batch_sizes:
        jobs = s.next_jobs(k)
        _record_issued(issued, jobs)
        for job in jobs:
            s.report(_result(job, 0.4))
        for _, rung, slots in _slots_issued(s, issued):
            planned = s.config.seeds_per_rung[rung]
            anchors = [n for a, n in slots.items() if a.method in PROTECTED_METHODS]
            others = [n for a, n in slots.items() if a.method not in PROTECTED_METHODS]
            assert not any(others) or all(n == planned for n in anchors)
            if any(others):
                checked_rungs.add(rung)
    assert 0 in checked_rungs  # guard: the check ran with ordinary slots issued
    if sum(batch_sizes) >= 120:  # rung 0 is 32 jobs, rung 1 at most 36
        assert 1 in checked_rungs


@pytest.mark.parametrize("hold_anchor", [False, True])
def test_no_arm_is_compared_against_an_anchor_with_fewer_seeds(
    hold_anchor: bool,
) -> None:
    # G5, spec 4.6 invariant (b), R10. pendulum_sparse with uniform leading at rung 1: every
    # prune happens after uniform's 3 slots there are finished. With `hold_anchor`, uniform's
    # last rung-1 job is held back until every other job has been reported, so the allocation
    # alone (anchors issued first) cannot keep the invariant: the checkpoint must wait too.
    s = _new(None, _arms(TASK_P))
    _run_to_rung1(s)
    uniform = next(st.arm for st in s.states() if st.arm.method == "uniform")
    seen, prunes, held = len(s.decisions()), [], []

    def report(job: Job) -> None:
        nonlocal seen, prunes
        s.report(_result(job, 0.9 if job.arm == uniform else 0.0))
        new = [d for d in s.decisions()[seen:] if d.kind == "prune"]
        seen = len(s.decisions())
        if new:  # at the moment of the prune
            assert sum(r.status == "ok" for r in s.rung_results(uniform, 1)) == 3
            prunes += new

    for _ in range(1000):
        jobs = s.next_jobs(3)
        if not jobs:
            if not held:
                break
            assert not prunes  # nothing was compared while uniform's slot was out
            report(held.pop())
            continue
        for job in jobs:
            if hold_anchor and (job.arm, job.seed) == (uniform, 102):
                held.append(job)
            else:
                report(job)
    assert s.done() and not held
    assert prunes and all(d.leader == uniform.label() for d in prunes)  # guard
    # Compared at checkpoint 2, on 2 seeds, with the anchor's 3 slots finished.
    assert all(c.n_ok == 2 for d in prunes for c in d.candidates if c.arm in d.stopped)


def test_resubmitted_jobs_come_before_every_other_job(tmp_path: Path) -> None:
    # spec 4.6 item 1. At rung 1 every anchor slot is issued first. One anchor job times out
    # (its reissue, on the same seed, would go before every ordinary slot); ordinary jobs are
    # still in flight when the sweep stops.
    s = _new(tmp_path, _arms(TASK_P))
    _run_to_rung1(s)
    jobs = s.next_jobs(20)
    anchor = [j for j in jobs if j.arm.method in PROTECTED_METHODS]
    in_flight = _ordinary(jobs)
    assert len(anchor) == 6 and in_flight  # guard: both kinds were issued
    assert jobs[:6] == anchor  # the anchors' slots came first
    for j in anchor[1:]:
        s.report(_result(j, 0.5))
    s.report(_fail(anchor[0], "timeout"))  # reissue pending: same seed, attempt 1
    loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id)
    first = loaded.next_jobs(len(in_flight))
    assert set(first) == set(in_flight)  # the stopped jobs come back first
    assert loaded.next_jobs(1) == [replace(anchor[0], attempt=1)]  # then the reissue


def test_every_arm_gets_seed_k_before_any_gets_seed_k_plus_one() -> None:  # spec 4.6
    s = _new(None, _arms(TASK_P))
    jobs = s.next_jobs(10_000)
    protected = [j.arm.method in PROTECTED_METHODS for j in jobs]
    assert protected == sorted(protected, reverse=True)  # the anchors' slots come first
    others = [j.seed for j in _ordinary(jobs)]
    assert others == sorted(others) and set(others) == {0, 1}


def test_every_arm_gets_seed_k_before_k_plus_one_at_rung1() -> None:
    s = _new(None, _arms(TASK_P))
    _run_to_rung1(s)
    jobs = s.next_jobs(10_000)
    assert {j.rung for j in jobs} == {1}
    others = [j.seed for j in _ordinary(jobs)]
    assert others == sorted(others) and set(others) == {100, 101, 102}


def _issue_sequence(scale: float) -> list[tuple[str, int]]:
    """The first 120 jobs from two groups at rung 1: pendulum_sparse at 0.9 * `scale`,
    ramp_deceptive at 0.5 (equal within each group, so nothing is pruned)."""
    s = _two_groups_at_rung1()
    out: list[tuple[str, int]] = []
    for _ in range(30):
        for job in s.next_jobs(4):
            out.append((arm_key(job.arm), job.seed))
            s.report(_result(job, 0.9 * scale if job.arm.task == TASK_P else 0.5))
    assert len(out) == 120 and any(seed >= 200 for _, seed in out)  # guard: into rung 2
    return out


def test_allocation_does_not_read_the_auc_scale() -> None:  # spec 4.6: no AUC
    assert _issue_sequence(1.0) == _issue_sequence(0.1)


def test_groups_take_turns_within_a_seed_level() -> None:  # spec 4.6 item 5
    s = _two_groups_at_rung1()
    jobs = _ordinary(s.next_jobs(10_000))
    level0 = [j.arm.task for j in jobs if _slot(j) == 0]
    m = min(Counter(level0).values())
    assert len(Counter(level0)) == 2 and m >= 2  # guard: both groups have 2+ arms
    for n in range(
        1, 2 * m + 1
    ):  # every prefix while both groups have slot-0 jobs left
        tasks = Counter(level0[:n])
        assert abs(tasks[TASK_P] - tasks[TASK_R]) <= 1, level0[:n]


def test_order_within_a_level_follows_the_tie_seed_not_the_arm_list() -> None:
    first = {
        _first_ordinary_job(_new(None, _arms(TASK_P), tie_seed=t)).arm for t in range(8)
    }
    assert len(first) >= 2
    # the arm list reversed changes nothing
    for t in range(4):
        a = _first_ordinary_job(_new(None, _arms(TASK_P), tie_seed=t))
        b = _first_ordinary_job(_new(None, _arms(TASK_P)[::-1], tie_seed=t))
        assert a == b


def test_group_states_after_a_stop_in_the_final_round() -> None:  # spec 4.7
    s = _two_groups_at_final()
    _finish_group(s, TASK_P)
    _report_n(s, TASK_R, 3)
    gs = s.group_states()
    p, r = gs[(TASK_P, ())], gs[(TASK_R, ())]
    assert (p.state, r.state) == ("complete", "partial")
    assert (p.group, p.rung, r.rung) == ((TASK_P, ()), 2, 2)
    assert set(p.seeds_ok.values()) == {5} and p.seeds_planned == 5
    assert r.seeds_planned == 5 and sum(r.seeds_ok.values()) == 3
    want = {
        st.arm.label() for st in s.states() if (st.arm.task, st.rung) == (TASK_R, 2)
    }
    assert set(r.seeds_ok) == want


def test_group_states_before_the_last_rung_are_partial() -> None:
    s = _two_groups_at_rung1()
    assert {g: v.state for g, v in s.group_states().items()} == {
        (TASK_P, ()): "partial",
        (TASK_R, ()): "partial",
    }


def test_a_halted_group_reports_halted() -> None:
    s, _ = _halt_with_a_job_in_flight()
    assert [g.state for g in s.group_states().values()] == ["halted"]


def test_load_refuses_a_state_of_the_old_seed_scheme(tmp_path: Path) -> None:
    # A version-3 state ran rung r on seeds 0 .. n-1; resuming it would mix two seed schemes.
    s = _new(tmp_path, SMALL_A)
    s.report(_result(s.next_jobs(1)[0], 0.5))
    path = tmp_path / "scheduler.json"
    state = json.loads(path.read_text())
    assert state["version"] == 4
    path.write_text(json.dumps({**state, "version": 3}))
    with pytest.raises(ValueError, match="version 3"):
        Scheduler.load(tmp_path, arm_id_of=_arm_id)


# --- fix round 1 of 30b3e8d: dense groups, monotone states, running jobs, live seeds_ok ----

DENSE = ("pendulum_dense", "arm_dense", "claw")


def _report_all_but(s: Scheduler, held: Callable[[Job], bool]) -> None:
    """0.5 for every outstanding job for which `held` is False, until none is left."""
    _report_until(s, lambda job: None if held(job) else _result(job, 0.5))


def _ramp_rung1(job: Job) -> bool:
    return (job.arm.task, job.rung) == (TASK_R, 1)


def test_a_dense_group_is_partial_until_every_group_has_promoted_into_it() -> None:
    # pendulum_sparse promotes into the final rung and adds the dense copies, which then run
    # all their seeds while ramp_deceptive is still on rung 1: ramp can still add dense arms.
    s = _two_groups_at_rung1()
    _report_all_but(s, _ramp_rung1)
    dense = [st for st in s.states() if st.arm.task in DENSE]
    assert dense and all(  # guard: every dense arm so far has all its final seeds
        sum(r.status == "ok" for r in s.rung_results(st.arm, 2)) == 5 for st in dense
    )
    assert any(_ramp_rung1(j) for j in _outstanding(s).values())  # guard: ramp held
    gs = s.group_states()
    assert {gs[(t, ())].state for t in DENSE} == {"partial"}
    _report_all_but(s, lambda job: False)
    assert s.done()
    assert {g.state for g in s.group_states().values()} == {"complete"}


@pytest.mark.parametrize("order_seed", range(3))
def test_a_complete_group_never_reverts(order_seed: int) -> None:
    # Results arrive one at a time from the jobs in flight, in a seeded order; ramp's rung-1
    # jobs come last, so the dense groups finish their first arms before ramp promotes.
    s = _new(None, _arms(TASK_P) + _arms(TASK_R))
    rng = random.Random(order_seed)
    ever_complete: set[GroupKey] = set()
    for _ in range(10_000):
        pool = list(_outstanding(s).values())
        if not pool:
            break
        pool.sort(key=lambda j: (arm_key(j.arm), j.seed))
        early = [j for j in pool if not _ramp_rung1(j)]
        job = rng.choice(early or pool)
        s.report(_result(job, 0.5))
        for group, g in s.group_states().items():
            if group in ever_complete:
                assert g.state == "complete", (group, g.state)
            elif g.state == "complete":
                ever_complete.add(group)
    assert s.done()
    assert (
        len(ever_complete) == len(s.group_states()) >= 5
    )  # guard: every group finished


def test_seeds_ok_counts_only_live_arms_on_the_top_rung() -> None:
    # pendulum_sparse at rung 1 with uniform leading: checkpoint 2 prunes the ordinary arms;
    # the top rung is still 1 (uniform's and point's rung-1 slots are done, the rung is not
    # promoted yet because the pruned arms' last slots are still in flight).
    s = _new(None, _arms(TASK_P))
    _run_to_rung1(s)
    _report_until(
        s,
        lambda job: (
            _result(job, 0.9 if job.arm.method == "uniform" else 0.0)
            if job.rung == 1 and (job.arm.method in PROTECTED_METHODS or _slot(job) < 2)
            else None
        ),
        max_rung=1,
    )
    pruned = [
        st.arm.label() for st in s.states() if st.rung == 1 and st.status == "pruned"
    ]
    g = s.group_states()[(TASK_P, ())]
    assert pruned and g.rung == 1  # guard: arms were pruned on the top rung
    assert set(g.seeds_ok) == {f"{TASK_P}/uniform/-", f"{TASK_P}/point/-"}
    assert set(g.seeds_ok.values()) == {3}


@pytest.mark.parametrize("tie_seed", range(6))
def test_jobs_in_flight_count_toward_a_groups_turn(tie_seed: int) -> None:
    # spec 4.6 item 5: the issued count includes running jobs. Two groups at rung 1, anchors
    # reported; the ordinary slot-0 level is drawn in batches of 1-3 with nothing reported,
    # so only the running jobs tell the groups' turns apart across calls.
    s = _new(None, _arms(TASK_P) + _arms(TASK_R), tie_seed=tie_seed)
    _report_until(s, lambda job: _result(job, 0.3), max_rung=0)
    s.promotions()
    for job in s.next_jobs(12):  # the 2 x 2 anchors' 3 slots each
        assert job.arm.method in PROTECTED_METHODS
        s.report(_result(job, 0.3))
    rng = random.Random(tie_seed)
    level0: list[str] = []
    for _ in range(100):
        jobs = s.next_jobs(rng.randint(1, 3))
        if not jobs or _slot(jobs[-1]) != 0:
            level0 += [j.arm.task for j in jobs if _slot(j) == 0]
            break
        level0 += [j.arm.task for j in jobs]
    m = min(Counter(level0).values())
    assert len(Counter(level0)) == 2 and m >= 2  # guard: both groups drew 2+ arms
    for n in range(1, 2 * m + 1):
        tasks = Counter(level0[:n])
        assert abs(tasks[TASK_P] - tasks[TASK_R]) <= 1, level0[:n]


# --- duplicate training (spec 5.8, 4.3; task 8) ------------------------------------------------


def _promotion(s: Scheduler, group: str, rung: int = 0) -> Decision:
    (d,) = [
        d
        for d in s.decisions()
        if d.kind == "promotion" and d.group == group and d.rung == rung
    ]
    return d


def test_duplicates_are_flagged_before_the_cut(
    caplog: pytest.LogCaptureFixture,
) -> None:
    s = _new(None, [UNIFORM_A, POINT_A, WALK_A, BALL_A, GEN_A])
    _step(
        s,
        100,
        _by_label({}),
        fingerprint_of=lambda job: (
            "same" if job.arm in (WALK_A, BALL_A) else job.arm.label()
        ),
    )
    with caplog.at_level("WARNING", logger="resetsweep.sweep.scheduler"):
        s.promotions()

    d = _promotion(s, TASK_A)
    assert d.duplicates == ((BALL_A.label(), WALK_A.label()),)
    assert BALL_A.label() in caplog.text and WALK_A.label() in caplog.text


def test_a_class_with_a_protected_arm_is_recorded() -> None:
    # GEN_A trains exactly like plain PPO: its class holds the anchor.
    s = _new(None, [UNIFORM_A, POINT_A, WALK_A, BALL_A, GEN_A])
    _step(
        s,
        100,
        _by_label({}),
        fingerprint_of=lambda job: (
            "ppo" if job.arm in (UNIFORM_A, GEN_A) else job.arm.label()
        ),
    )
    s.promotions()

    assert _promotion(s, TASK_A).duplicates == (
        tuple(sorted((GEN_A.label(), UNIFORM_A.label()))),
    )


def test_a_failed_seed_neither_makes_nor_breaks_a_class() -> None:
    # BALL_A's first attempt of slot 0 fails (it is retried on seed 1000): the class is
    # formed on slot 1, the one seed both ran ok, and is not broken by the failed seed.
    s = _new(None, [UNIFORM_A, POINT_A, WALK_A, BALL_A, GEN_A])
    for job in s.next_jobs(100):
        failing = job.arm == BALL_A and job.seed == 0
        s.report(
            _result(
                job,
                0.0,
                status="failed" if failing else "ok",
                fingerprint="same" if job.arm in (WALK_A, BALL_A) else job.arm.label(),
            )
        )
    for job in s.next_jobs(100):  # the retry, on another seed: no seed in common there
        assert (job.arm, job.seed) == (BALL_A, 1000)
        s.report(_result(job, 0.0, fingerprint="retry"))
    s.promotions()

    assert _promotion(s, TASK_A).duplicates == ((BALL_A.label(), WALK_A.label()),)


_TASK_D = "pendulum_sparse"
_DUP_BALL = (
    "ball[p_task=0.5]/success_band[form=sgs]",
    "ball[p_task=0.5]/slope[form=signed]",
    "ball[p_task=0.5]/critic_loss[form=pos_value_loss]",
)
_DUP_WALK = (
    "walk[p_task=0.5]/critic_value[temperature=0.01]",
    "walk[p_task=0.5]/success_classifier",
    "walk[p_task=0.5]/rnd",
    "walk[p_task=0.5]/random",
)


# Looked up once, by the real labels, so a test that renames labels can still build it.
_DUP_ARMS = tuple(
    _arm(_TASK_D, t) for t in ("uniform/-", "point/-", *_DUP_BALL, *_DUP_WALK)
)


def _dup_group() -> list[Arm]:
    """pendulum_sparse: uniform, point, 3 ball arms of 3 score families and 4 walk arms of 4
    others; 7 non-protected arms, quota ceil(7 / 3) = 3."""
    return list(_DUP_ARMS)


def _dup_fingerprint(ball: set[Arm]) -> Callable[[Job], str]:
    """The ball arms train identically; every other arm has its own series. The name is the
    arm's identity, not its label, so a renamed label does not change the training."""
    return lambda job: "same" if job.arm in ball else arm_key(job.arm)


def _method_of(label: str) -> str:
    return label.split("/")[1].split("[")[0]


def test_a_duplicate_class_counts_once_for_coverage_in_the_scheduler() -> None:
    # review 1 worst case 6. All AUCs 0, so no_evidence. Pass 1 takes one ball and one walk;
    # the ball pick covers all three ball families, so the family pass gives the last place
    # to walk. Without the rule some tie seeds give it to a second ball arm (checked below).
    arms = _dup_group()
    ball = {a for a in arms if a.method == "ball"}
    assert len(ball) == 3 and len(arms) == 9
    without_rule: list[list[str]] = []
    for tie_seed in range(10):
        s = _new(None, arms, tie_seed=tie_seed)
        _step(s, 100, _by_label({}), fingerprint_of=_dup_fingerprint(ball))
        s.promotions()
        d = _promotion(s, _TASK_D)
        assert d.reason == "no_evidence"
        assert d.duplicates == (tuple(sorted(a.label() for a in ball)),)
        assert sorted(_method_of(x) for x in d.promoted) == ["ball", "walk", "walk"]
        assert len(d.uncovered_families) == 2
        assert set(d.uncovered_families) <= {
            "critic_value",
            "success_classifier",
            "rnd",
            "random",
        }

        plain = _new(None, arms, tie_seed=tie_seed)
        _step(plain, 100, _by_label({}))  # every arm its own series: no class
        plain.promotions()
        p = _promotion(plain, _TASK_D)
        assert p.duplicates == ()
        without_rule.append(sorted(_method_of(x) for x in p.promoted))
    # guard: the scenario tells the rule apart from no rule
    assert ["ball", "ball", "walk"] in without_rule


def test_a_class_spanning_two_methods_still_promotes_both_methods() -> None:
    # Review of f604db7 (fix round 1 ruling): every non-protected arm of the group trains
    # identically. Before the fix, tie seed 4 promoted ball, ball, ball and recorded no
    # uncovered method; a class now credits only the promoted member's method.
    arms = _dup_group()
    others = {a for a in arms if a.method not in PROTECTED_METHODS}
    for tie_seed in range(10):
        s = _new(None, arms, tie_seed=tie_seed)
        _step(s, 100, _by_label({}), fingerprint_of=_dup_fingerprint(others))
        s.promotions()
        d = _promotion(s, _TASK_D)
        assert d.duplicates == (tuple(sorted(a.label() for a in others)),)  # guard
        assert {_method_of(x) for x in d.promoted} == {"ball", "walk"}, (tie_seed, d)
        assert d.uncovered_methods == ()


def test_a_duplicate_class_survives_save_load_and_continue(tmp_path: Path) -> None:
    # Rung 0 of the ball class is reported; the state is loaded from disk before the cut, so
    # the class must be found again from the fingerprints in results.jsonl. Then rung 1 runs
    # to its cut on both, and every decision and status must agree with the uninterrupted run.
    arms = _dup_group()
    ball = {a for a in arms if a.method == "ball"}
    fp = _dup_fingerprint(ball)

    def finish(s: Scheduler) -> Scheduler:
        s.promotions()
        _step(s, 1000, _by_label({}), fingerprint_of=fp)  # rung 1, all zero
        s.promotions()
        return s

    straight = _new(None, arms)
    _step(straight, 100, _by_label({}), fingerprint_of=fp)
    straight = finish(straight)

    saved = _new(tmp_path, arms)
    _step(saved, 100, _by_label({}), fingerprint_of=fp)
    resumed = finish(Scheduler.load(tmp_path, arm_id_of=_arm_id))

    rungs = {
        (d.rung, d.duplicates) for d in straight.decisions() if d.kind == "promotion"
    }
    assert (
        0,
        (tuple(sorted(a.label() for a in ball)),),
    ) in rungs  # guard: a class at rung 0
    assert max(r for r, _ in rungs) >= 1  # guard: the resumed run reached a second cut

    def strip(s: Scheduler) -> list[Decision]:
        return [replace(d, n_results=0) for d in s.decisions()]

    assert strip(resumed) == strip(straight)
    assert sorted(
        (arm_key(st.arm), st.rung, st.status) for st in resumed.states()
    ) == sorted((arm_key(st.arm), st.rung, st.status) for st in straight.states())


def _dup_outcome(
    *, tie_seed: int, order_seed: int | None, arrival_seed: int | None
) -> tuple[list[tuple[str, int, str, str | None]], list[Decision], set[str]]:
    """Rung 0 of `_dup_group` with its ball class, closed. Statuses and decisions name arms
    by arm_key (duplicates included), with n_results dropped; plus the labels the log used."""
    arms = _dup_group()
    ball = {a for a in arms if a.method == "ball"}
    if order_seed is not None:
        random.Random(order_seed).shuffle(arms)
    s = _new(None, arms, tie_seed=tie_seed)
    jobs = s.next_jobs(10_000, max_rung=0)
    assert len(jobs) == 2 * len(arms)
    if arrival_seed is not None:
        random.Random(arrival_seed).shuffle(jobs)
    fp = _dup_fingerprint(ball)
    for job in jobs:
        s.report(_result(job, 0.0, fingerprint=fp(job)))
    s.promotions()
    key_of = {st.arm.label(): arm_key(st.arm) for st in s.states()}

    def keys(labels: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sorted(key_of[x] for x in labels))

    decisions = [
        replace(
            d,
            n_results=0,
            candidates=tuple(
                sorted(
                    (replace(c, arm=key_of[c.arm]) for c in d.candidates),
                    key=lambda c: c.arm,
                )
            ),
            tied=keys(d.tied),
            promoted=keys(d.promoted),
            stopped=keys(d.stopped),
            duplicates=tuple(sorted(keys(c) for c in d.duplicates)),
        )
        for d in s.decisions()
    ]
    states = sorted(
        (arm_key(st.arm), st.rung, st.status, st.stop_reason) for st in s.states()
    )
    logged = {x for d in s.decisions() for c in d.duplicates for x in c}
    return states, decisions, logged


@pytest.mark.parametrize("tie_seed", range(4))
@pytest.mark.parametrize("variant", ["arm_order", "arrival", "renamed", "all"])
def test_no_promotion_with_a_duplicate_class_depends_on_order_or_labels(
    monkeypatch: pytest.MonkeyPatch, variant: str, tie_seed: int
) -> None:  # G1 at scheduler level, with a duplicate class present
    base_states, base_decisions, _ = _dup_outcome(
        tie_seed=tie_seed, order_seed=None, arrival_seed=None
    )
    (promotion,) = [d for d in base_decisions if d.kind == "promotion"]
    assert promotion.reason == "no_evidence" and len(promotion.duplicates) == 1  # guard

    if variant in ("renamed", "all"):
        monkeypatch.setattr(Arm, "label", _renamed_label)
    states, decisions, logged = _dup_outcome(
        tie_seed=tie_seed,
        order_seed=tie_seed + 50 if variant in ("arm_order", "all") else None,
        arrival_seed=tie_seed + 150 if variant in ("arrival", "all") else None,
    )

    renamed = variant in ("renamed", "all")
    assert logged and all(("|" in x) is renamed for x in logged)  # guard: labels used
    assert states == base_states
    assert decisions == base_decisions


def test_arm_id_is_the_id_of_the_arms_runs_on_each_rung_it_entered() -> None:
    s = _new(None, SMALL_A)
    for _ in range(50):
        if s.done():
            break
        _step(s, 1000, _by_label({V00_A.label(): 0.9, POINT_A.label(): 0.3}, 0.1))
    assert s.done()  # guard: the sweep finished, so the anchors entered every rung
    for rung, budget in enumerate(BUDGETS):
        assert s.arm_id(UNIFORM_A, rung) == _arm_id(UNIFORM_A, budget)
    cut = [st.arm for st in s.states() if st.status == "pruned" and st.rung == 0]
    assert cut  # guard: an arm that stopped at rung 0
    assert s.arm_id(cut[0], 0) == _arm_id(cut[0], BUDGETS[0])
    with pytest.raises(ValueError, match="never entered rung 1"):
        s.arm_id(cut[0], 1)


# --- task 11: only the task variants the learnability gate passed are expanded (spec 9.2) ----


def test_a_variant_outside_allowed_variants_is_not_expanded(tmp_path: Path) -> None:
    s = _new(tmp_path, MAZE_TRIO, allowed_variants=())
    _step(s, 100, _by_label({}))
    s.promotions()

    added = [st.arm for st in s.states() if st.arm not in MAZE_TRIO]

    assert added and not any(a.task_kw for a in added)
    assert added == arm_space("rung1_expand", survivors=[WALK_MAZE], variants=())


def test_an_allowed_variant_is_expanded(tmp_path: Path) -> None:
    s = _new(tmp_path, MAZE_TRIO, allowed_variants=(("maze", LANES5),))
    _step(s, 100, _by_label({}))
    s.promotions()

    added = [st.arm for st in s.states() if st.arm not in MAZE_TRIO]

    assert {a.task_kw for a in added if a.task_kw} == {LANES5}


def test_allowed_variants_survive_save_and_load(tmp_path: Path) -> None:
    s = _new(tmp_path, MAZE_TRIO, allowed_variants=(("maze", LANES5),))
    s.save()

    loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id)

    assert loaded.config.allowed_variants == (("maze", LANES5),)
    saved = json.loads((tmp_path / "scheduler.json").read_text())
    assert saved["config"]["allowed_variants"] == [["maze", [["lanes", 5]]]]


def test_allowed_variants_none_means_every_variant_and_survives_save(
    tmp_path: Path,
) -> None:
    s = _new(tmp_path, MAZE_TRIO)
    s.save()

    assert s.config.allowed_variants is None
    assert Scheduler.load(tmp_path, arm_id_of=_arm_id).config.allowed_variants is None


@pytest.mark.parametrize(
    "bad",
    [
        (("maze", (("lanes", 9),)),),  # not a task variant
        (("pendulum_sparse", ()),),  # not a variant at all
        (("maze", LANES5), ("maze", LANES5)),  # twice
        [("maze", LANES5)],  # not a tuple
    ],
)
def test_allowed_variants_are_checked(bad: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        SchedulerConfig(rung_budgets=BUDGETS, tie_seed=7, allowed_variants=bad)
