"""UCB successive-rung scheduler (spec section 7, controller rulings for Task 22).

Hand-computed values are worked in the comments next to each assertion. Results are fed in
through the public `next_jobs` / `report` loop; arm ids come from a deterministic fake
(`_arm_id`), except in the cross-process test, which uses the real `spec_for(...).arm_id()`.
"""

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
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from result_factory import make_result

from resetsweep.ppo.update import START_CONFIG
from resetsweep.sweep.arms import Arm, arm_space
from resetsweep.sweep.decisions import Decision
from resetsweep.sweep.pool import failed_result
from resetsweep.sweep.scheduler import (
    PROTECTED_METHODS,
    RETRY_SEED_OFFSET,
    ConflictingResultError,
    Job,
    RunDefaults,
    Scheduler,
    SchedulerConfig,
    StaleResultError,
    arm_key,
    group_of,
    spec_for,
    ucb_bounds,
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


def _result(job: Job, auc: float, *, status: str = "ok") -> RunResult:
    return make_result(
        arm_id=_arm_id(job.arm, job.step_budget),
        seed=job.seed,
        auc=auc,
        status=status,
        error=None if status == "ok" else "CUDA OOM",
        final_success=auc,
        env_steps_train=job.step_budget,
        wall_s=1.0,
    )


AucOf = Callable[[Job], float]


def _step(s: Scheduler, k: int, auc_of: AucOf) -> list[Job]:
    jobs = s.next_jobs(k)
    for job in jobs:
        s.report(_result(job, auc_of(job)))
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
    assert seeds == {(a, i) for a in expanded for i in range(3)}
    assert {j.rung for j in jobs} == {1}


# --- UCB ---------------------------------------------------------------------------------------


def test_ucb_bounds_hand_computed_for_two_seeds() -> None:
    # iqm([0.50, 0.52]) = 0.51; sample sd = 0.0141421; half-width = 2 * 0.0141421 / sqrt(2) = 0.02
    lcb, ucb = ucb_bounds([0.50, 0.52], spread_sd=99.0, beta=2.0)

    assert (lcb, ucb) == pytest.approx((0.49, 0.53))


def test_ucb_bounds_use_spread_for_one_seed() -> None:
    lcb, ucb = ucb_bounds([0.48], spread_sd=0.25, beta=2.0)

    assert (lcb, ucb) == pytest.approx((-0.02, 0.98))


def test_ucb_bounds_unbounded_without_results() -> None:
    assert ucb_bounds([], spread_sd=0.25, beta=2.0) == (-math.inf, math.inf)


def test_ucb_prefers_uncertain_arm_with_close_mean(tmp_path: Path) -> None:
    s = _finish_rung0_small(tmp_path)
    n_rung1 = sum(1 for st in s.states() if st.rung == 1)
    rung1 = {UNIFORM_A.label(): 0.50, POINT_A.label(): 0.48, V00_A.label(): 0.10}
    _step(s, n_rung1, _by_label(rung1))  # one seed each (dense arms score 0.0)
    # Task A means [0.50, 0.48, 0.10]: uniform has the highest UCB (same spread for all).
    (pick,) = _step(s, 1, lambda job: 0.52)
    assert (pick.arm, pick.seed) == (UNIFORM_A, 1)

    # uniform: [0.50, 0.52], sd 0.0141 floored to 0.05 -> UCB 0.51 + 2 * 0.05 / sqrt(2) = 0.581.
    # point: n=1, sd = sample std of task means [0.51, 0.48, 0.10] = 0.22855,
    #        UCB = 0.48 + 2 * 0.22855 = 0.937. V00_A: 0.10 + 0.457 = 0.557. Dense arms: 0.0.
    (job,) = s.next_jobs(1)

    assert job == Job(arm=POINT_A, seed=1, rung=1, step_budget=30)


def test_lone_result_uses_unit_spread(tmp_path: Path) -> None:
    s = _finish_rung0_two_groups(tmp_path)
    # `dense` (named for its role before ruling C2a moved dense arms to the final rung): the
    # only arm of its group with a result.
    (dense,) = [
        a
        for a in arm_space("rung1_expand", survivors=[WALK_MAZE])
        if a.label() == "maze[lanes=5]/walk[p_task=0.5]/rnd"
    ]
    jobs = {(j.arm, j.seed): j for j in s.next_jobs(1000)}
    # Failures leave one pending retry each for point and `dense`.
    s.report(_result(jobs[(POINT_A, 0)], 0.0, status="failed"))
    s.report(_result(jobs[(POINT_A, 1)], 0.3))
    s.report(_result(jobs[(UNIFORM_A, 0)], 0.3))
    s.report(_result(jobs[(dense, 0)], 0.0, status="failed"))
    s.report(_result(jobs[(dense, 1)], 0.2))
    # point: task A means [0.3, 0.3] -> spread 0 -> UCB 0.3.
    # dense: the only arm with a result on maze[lanes=5] -> sd 1.0 -> UCB 0.2 + 2.0 = 2.2.

    assert s.next_jobs(1) == [Job(arm=dense, seed=1000, rung=1, step_budget=30)]


# --- pruning -----------------------------------------------------------------------------------


def test_prune_when_ucb_below_leader_lcb(tmp_path: Path) -> None:
    s = _finish_rung0_small(tmp_path)
    jobs = {(j.arm, j.seed): j for j in s.next_jobs(1000)}
    # uniform [0.80, 0.82, 0.81]: sd 0.01 floored to 0.05, LCB = 0.81 - 2 * 0.05 / sqrt(3) = 0.7523.
    for seed, auc in enumerate((0.80, 0.82, 0.81)):
        s.report(_result(jobs[(UNIFORM_A, seed)], auc))
    # V00_A [0.10, 0.11]: UCB = 0.105 + 2 * 0.05 / sqrt(2) = 0.176 < 0.7523.
    for seed, auc in enumerate((0.10, 0.11)):
        s.report(_result(jobs[(V00_A, seed)], auc))

    assert (s.state(V00_A).rung, s.state(V00_A).status) == (1, "pruned")


def test_no_prune_while_ucb_reaches_leader_lcb(tmp_path: Path) -> None:
    s = _finish_rung0_small(tmp_path)
    jobs = {(j.arm, j.seed): j for j in s.next_jobs(1000)}
    for seed, auc in enumerate((0.80, 0.82, 0.81)):
        s.report(_result(jobs[(UNIFORM_A, seed)], auc))
    # V00_A [0.78, 0.80]: UCB = 0.79 + 2 * 0.05 / sqrt(2) = 0.861 >= 0.7523.
    for seed, auc in enumerate((0.78, 0.80)):
        s.report(_result(jobs[(V00_A, seed)], auc))

    assert s.state(V00_A).status == "promoted"


def test_uniform_and_point_never_pruned(tmp_path: Path) -> None:
    s = _finish_rung0_small(tmp_path)
    jobs = {(j.arm, j.seed): j for j in s.next_jobs(1000)}
    # V00_A [0.9] x3 has LCB 0.9; uniform and point at 0.0 x3 have UCB 0.0.
    for arm, auc in ((V00_A, 0.9), (UNIFORM_A, 0.0), (POINT_A, 0.0)):
        for seed in range(3):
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
        j for j in final if j.arm.label() == "pendulum_dense/uniform/-" and j.seed == 4
    ]
    for job in [j for j in final if j != last]:
        s.report(_result(job, good(job)))
    s.report(_result(last, 0.0, status="failed"))  # its retry is pending, not running
    not_yet = s.done()

    retry = _step(s, 1000, good)

    assert not not_yet
    assert retry == [Job(arm=last.arm, seed=1004, rung=2, step_budget=90)]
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
    s, arms = _finish_rung0_maze(tmp_path)
    uniform, v00 = arms[0], arms[2]
    jobs = {(j.arm, j.seed): j for j in s.next_jobs(1000)}
    for seed, auc in enumerate((0.80, 0.82, 0.81)):  # maze leader LCB 0.7523
        s.report(_result(jobs[(uniform, seed)], auc))
    # maze[lanes=5] visited: UCB 0.176 < 0.7523, but it is in its own group, where it
    # is the only arm with results.
    for seed, auc in enumerate((0.10, 0.11)):
        s.report(_result(jobs[(_variant(v00), seed)], auc))

    assert s.state(_variant(v00)).status == "active"


def test_task_variant_gets_its_own_anchors_to_the_final_rung(tmp_path: Path) -> None:
    s, arms = _finish_rung0_maze(tmp_path)
    _run_to_final_rung(s, lambda job: 0.5)

    statuses = {s.state(_variant(a)).status for a in arms[:2]}

    assert statuses == {"final"}


def test_variant_anchors_enter_at_rung1(tmp_path: Path) -> None:
    s, arms = _finish_rung0_maze(tmp_path)

    entry = {(s.state(_variant(a)).rung, s.state(_variant(a)).status) for a in arms[:2]}

    assert entry == {(1, "active")}


def test_no_anchorless_groups_when_anchors_succeed(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)
    for _ in range(10):
        _step(s, 1000, lambda job: 0.5)

    assert s.done()
    assert s.anchorless_groups() == []


def test_batch_counts_in_flight_jobs_as_observations(tmp_path: Path) -> None:
    s = _finish_rung0_small(tmp_path)
    n_rung1 = sum(1 for st in s.states() if st.rung == 1)
    rung1 = {UNIFORM_A.label(): 0.50, POINT_A.label(): 0.48, V00_A.label(): 0.10}
    _step(s, n_rung1, _by_label(rung1))  # one seed each (dense arms score 0.0)
    # Task A spread = sample std of [0.50, 0.48, 0.10] = 0.22554; bonus 2 * 0.22554 / sqrt(n).
    # Pick 1: uniform 0.951 > point 0.931 > V00_A 0.551 (dense arms 0.0).
    # Pick 2: uniform now has 1 in flight, n = 2: 0.5 + 0.319 = 0.819 < point 0.931.
    # Pick 3: point n = 2: 0.48 + 0.319 = 0.799 < uniform 0.819 > V00_A 0.551.

    jobs = s.next_jobs(3)

    assert [(j.arm, j.seed) for j in jobs] == [
        (UNIFORM_A, 1),
        (POINT_A, 1),
        (UNIFORM_A, 2),
    ]


# --- hardening: sd floor, liveness, torn log, directory fsync -------------------------------


def test_identical_seeds_do_not_prune_close_competitor(tmp_path: Path) -> None:
    s = _finish_rung0_small(tmp_path)
    jobs = {(j.arm, j.seed): j for j in s.next_jobs(1000)}
    # uniform [0.5] x3: sd 0 floored to 0.05 -> LCB 0.5 - 2 * 0.05 / sqrt(3) = 0.4423.
    for seed in range(3):
        s.report(_result(jobs[(UNIFORM_A, seed)], 0.5))
    # V00_A [0.46, 0.47]: UCB 0.465 + 2 * 0.05 / sqrt(2) = 0.536 >= 0.4423 (unfloored 0.475 < 0.5).
    for seed, auc in enumerate((0.46, 0.47)):
        s.report(_result(jobs[(V00_A, seed)], auc))

    assert s.state(V00_A).status == "promoted"


def test_identical_seeds_arm_not_pruned_by_close_competitor(tmp_path: Path) -> None:
    s = _finish_rung0_small(tmp_path)
    jobs = {(j.arm, j.seed): j for j in s.next_jobs(1000)}
    # uniform [0.52, 0.53, 0.54]: sd 0.01 floored -> LCB 0.53 - 0.0577 = 0.4723.
    for seed, auc in enumerate((0.52, 0.53, 0.54)):
        s.report(_result(jobs[(UNIFORM_A, seed)], auc))
    # V00_A [0.5, 0.5]: UCB 0.5 + 0.0707 = 0.571 >= 0.4723 (unfloored: 0.5 < 0.5185).
    for seed in range(2):
        s.report(_result(jobs[(V00_A, seed)], 0.5))

    assert s.state(V00_A).status == "promoted"


def test_ucb_bounds_apply_sd_floor() -> None:
    lcb, ucb = ucb_bounds([0.5, 0.5], spread_sd=0.0, beta=2.0, sd_floor=0.05)

    assert (lcb, ucb) == pytest.approx(
        (0.5 - 0.1 / math.sqrt(2), 0.5 + 0.1 / math.sqrt(2))
    )


def test_is_live_false_once_arm_pruned_while_running(tmp_path: Path) -> None:
    s = _finish_rung0_small(tmp_path)
    jobs = {(j.arm, j.seed): j for j in s.next_jobs(1000)}
    for seed, auc in enumerate((0.80, 0.82, 0.81)):
        s.report(_result(jobs[(UNIFORM_A, seed)], auc))
    for seed, auc in enumerate((0.10, 0.11)):
        s.report(_result(jobs[(V00_A, seed)], auc))

    assert s.is_live(jobs[(V00_A, 2)]) is False
    assert s.is_live(jobs[(POINT_A, 0)]) is True


def test_is_live_false_once_arm_failed_while_running(tmp_path: Path) -> None:
    s = _finish_rung0_small(tmp_path)
    jobs = {(j.arm, j.seed): j for j in s.next_jobs(1000)}
    s.report(_result(jobs[(V00_A, 0)], 0.0, status="failed"))
    (retry,) = [j for j in s.next_jobs(1000) if j.arm == V00_A]
    s.report(_result(retry, 0.0, status="failed"))

    assert s.is_live(jobs[(V00_A, 1)]) is False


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
    row["train_wall_s"] = 1.0
    log.write_text(json.dumps(row) + "\n")

    with pytest.raises(
        StaleResultError, match=r"line 1: .*extra \['train_wall_s'\]"
    ) as e:
        Scheduler.load(tmp_path, arm_id_of=_arm_id)
    assert "missing []" in str(e.value)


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
    nan_fields = ("auc", "final_success", "success_at_start", "best_success")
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

    with pytest.raises(ValueError, match="no running job"):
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

    final_seed_counts = {
        len(_rung_aucs(s, st.arm, 2)) for st in s.states() if st.status == "final"
    }
    stuck = [st.arm.label() for st in s.states() if st.status in ("active", "promoted")]

    assert max(issued.values()) == 1
    assert final_seed_counts == {5}
    assert stuck == []
    groups = {group_of(st.arm) for st in s.states() if st.status == "final"}
    assert len(groups) == 7
    assert ("maze", (("lanes", 5),)) in groups


def test_rung_results_rejects_unknown_rung(tmp_path: Path) -> None:
    s = _new(tmp_path, SMALL_A)

    with pytest.raises(ValueError, match="rung 3 out of range"):
        s.rung_results(UNIFORM_A, 3)


def test_bounds_match_ucb_of_current_rung_results(tmp_path: Path) -> None:
    s = _finish_rung0_small(tmp_path)
    jobs = [j for j in s.next_jobs(1000) if j.arm == V00_A]
    for job, auc in zip(jobs, (0.6, 0.8, 0.7), strict=True):
        s.report(_result(job, auc))

    lcb, ucb = s.bounds(V00_A)

    # IQM of [0.6, 0.7, 0.8] = 0.7 (3 runs keep all); sd = 0.1; half = 2 * 0.1 / sqrt(3)
    assert (lcb, ucb) == (
        pytest.approx(0.7 - 0.2 / math.sqrt(3)),
        pytest.approx(0.7 + 0.2 / math.sqrt(3)),
    )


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
    assert s.anchorless_groups() == []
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
    """Report `aucs` on the arm's seeds 0, 1, ... at its rung, issuing jobs as needed."""
    s.next_jobs(10_000)  # every pending slot of the rung is now running
    rung = s.state(arm).rung
    for seed, auc in enumerate(aucs):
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
        for seed in range(s.config.seeds_per_rung[rung]):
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
    assert sorted((r.auc, r.seed) for r in rung1) == [(0.7, 0), (0.7, 1), (0.7, 2)]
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
