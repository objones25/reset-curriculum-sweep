"""The scheduler's global invariants G1-G5 on whole simulated sweeps (audit fixes spec 4.11,
task 27).

Each test drives `sweep_sim` sweeps through the public `Scheduler` API and checks one
invariant over every decision of the sweep; the unit and single-rung tests that also pin each
invariant are named in the spec's table. Every test has a guard that its scenario was reached
(a prune, a halt, a failed arm, a tie bucket, anchors and non-anchors issued), so none passes
vacuously. A failure here is a bug in the scheduler or the selection, not in this file.
"""

import json
import math
import os
import random
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st
from result_factory import make_result
from sweep_sim import (
    BUDGETS,
    REASON_OF_STOP,
    SIM_METHODS,
    SIM_SCORES,
    FailFn,
    World,
    drive,
    failure_storm,
    isolated_failures,
    jobs_and_steps,
    new_scheduler,
    planned_jobs_and_steps,
    qualities,
    result_of,
    run_sweep,
    sim_arm_id,
    synthetic_arms,
)

from resetsweep.sweep.arms import Arm, GroupKey, arm_space, group_label
from resetsweep.sweep.decisions import Decision, decision_to_json
from resetsweep.sweep.scheduler import (
    LIVE_STATUSES,
    PROTECTED_METHODS,
    RETRY_SEED_OFFSET,
    SEED_STRIDE,
    STATE_FILE,
    Job,
    Scheduler,
    SchedulerConfig,
    arm_key,
    group_of,
    score_family,
    slot_next_try,
)
from resetsweep.sweep.selection import Candidate, select
from resetsweep.train import FailureKind

LIVE = LIVE_STATUSES

# --- helpers -----------------------------------------------------------------------------------


def _world(
    arms: list[Arm],
    seed: int,
    gains: tuple[float, float, float],
    *,
    fail: FailFn | None = None,
) -> World:
    quality, _ = qualities(arms, seed=seed)
    if fail is None:
        return World(quality=quality, gains=gains, noise_seed=seed)
    return World(quality=quality, gains=gains, noise_seed=seed, fail=fail)


def _statuses(s: Scheduler) -> dict[str, tuple[int, str, str | None]]:
    return {x.arm.label(): (x.rung, x.status, x.stop_reason) for x in s.states()}


def _decisions(s: Scheduler) -> list[Decision]:
    """The decisions with `n_results` (how many results had arrived) removed, in an order that
    does not follow the log: G1 allows the log order to follow arrival, not the decisions."""
    return sorted(
        (replace(d, n_results=0) for d in s.decisions()),
        key=lambda d: (d.group, d.rung, d.kind, d.reason, d.stopped),
    )


def _check_one_reason(s: Scheduler) -> None:
    """G3, which the two sweeps compared above share: every stopped arm has a stop reason, is
    named by exactly one decision's `stopped`, and that decision's reason is its own."""
    stopped = {x.arm.label(): x.stop_reason for x in s.states() if x.status not in LIVE}
    named = Counter(a for d in s.decisions() for a in d.stopped)
    assert set(named) == set(stopped) and set(named.values()) <= {1}
    for d in s.decisions():
        for a in d.stopped:
            reason = stopped[a]
            assert reason is not None and REASON_OF_STOP[reason] == d.reason, (a, d)


def _entered(s: Scheduler, arm: Arm, rung: int) -> bool:
    try:
        s.arm_id(arm, rung)
    except ValueError:
        return False
    return True


def _slots_issued(
    s: Scheduler, in_flight: Sequence[Job]
) -> dict[tuple[str, int], dict[Arm, int]]:
    """Per (group label, rung), every arm on that rung (now or before) -> its seed slots with
    a result or a job in flight there. A slot counts as issued from its first attempt."""
    running: dict[tuple[Arm, int], set[int]] = {}
    for job in in_flight:
        running.setdefault((job.arm, job.rung), set()).add(job.seed % RETRY_SEED_OFFSET)
    out: dict[tuple[str, int], dict[Arm, int]] = {}
    for x in s.states():
        group = group_label(group_of(x.arm))
        for rung in range(x.rung + 1):
            if not _entered(s, x.arm, rung):
                continue
            slots = {r.seed % RETRY_SEED_OFFSET for r in s.rung_results(x.arm, rung)}
            slots |= running.get((x.arm, rung), set())
            out.setdefault((group, rung), {})[x.arm] = len(slots)
    return out


def _group_of_label(s: Scheduler, label: str) -> GroupKey:
    (group,) = {
        group_of(x.arm) for x in s.states() if group_label(group_of(x.arm)) == label
    }
    return group


def _finished_slots(s: Scheduler, arm: Arm, rung: int) -> int:
    """`arm`'s seed slots at `rung` that are ok or out of attempts (`slot_next_try`)."""
    results = s.rung_results(arm, rung)
    n = 0
    for slot in range(s.config.seeds_per_rung[rung]):
        base = SEED_STRIDE * rung + slot
        mine = [r for r in results if r.seed % RETRY_SEED_OFFSET == base]
        n += slot_next_try(base, mine) is None
    return n


# --- G1: arrival order, hash order, summation order ----------------------------------------------


@given(
    st.integers(0, 10_000),
    st.integers(0, 10_000),
    st.integers(0, 10_000),
    st.sampled_from(["isolated", "doomed", "storm", "infra"]),
)
@settings(max_examples=30, deadline=None, derandomize=True)
def test_no_decision_depends_on_result_arrival_order(
    tie_seed: int, noise_seed: int, arrival_seed: int, failures: str
) -> None:  # G1
    arms = synthetic_arms()
    doomed = next(a for a in arms if a.method == "walk")
    fail: FailFn = {
        "isolated": isolated_failures(0.05, noise_seed),
        "storm": failure_storm(0.4, noise_seed, arms),
        "doomed": lambda a, s, n: "training" if a == doomed else None,
        "infra": isolated_failures(0.1, noise_seed, kind="timeout"),
    }[failures]
    # Well separated, so a prune is certain: the "random" arms (and their expansions) at 0.9,
    # every other at 0; at rung 1 a 0.9 leader's lower bound (about 0.67) is far above a zero
    # arm's upper bound (about 0.33).
    world = World(
        quality=lambda a: 0.9 if a.score == "random" else 0.0,
        gains=(0.3, 1.0, 1.0),
        noise_seed=noise_seed,
        fail=fail,
    )
    fifo = run_sweep(arms, world, tie_seed=tie_seed)
    shuffled = run_sweep(
        arms, world, tie_seed=tie_seed, k=24, arrival_seed=arrival_seed
    )
    assert _statuses(shuffled) == _statuses(fifo)
    assert _decisions(shuffled) == _decisions(fifo)
    _check_one_reason(fifo)
    if failures == "storm":  # guard: a halt was at stake
        assert any(d.kind == "halt" for d in fifo.decisions())
    else:  # guard: a prune was at stake (item 7)
        assert any(d.kind == "prune" for d in fifo.decisions())
    if failures == "doomed":
        assert _statuses(fifo)[doomed.label()][1:] == ("failed", "failure")
    if failures == "infra":  # guard: a timed-out seed was reissued on the same seed
        assert _reissued(fifo) and _reissued(shuffled)
    if failures == "isolated":  # guard: a training failure was retried on seed + 1000
        assert _retried(fifo) and _retried(shuffled)


def _reissued(s: Scheduler) -> bool:
    rows = [r for x in s.states() for r in x.results]
    timed_out = {(r.arm_id, r.seed) for r in rows if r.failure_kind == "timeout"}
    return any(r.status == "ok" and (r.arm_id, r.seed) in timed_out for r in rows)


def _retried(s: Scheduler) -> bool:
    rows = [r for x in s.states() for r in x.results]
    failed = {(r.arm_id, r.seed) for r in rows if r.failure_kind == "training"}
    return any(
        r.status == "ok" and (r.arm_id, r.seed - RETRY_SEED_OFFSET) in failed
        for r in rows
    )


_GATED_TASK = "maze_trap"
_PASSED = (_GATED_TASK, (("trap_scale", 0.5),))
_FAILED = (_GATED_TASK, (("trap_scale", 2.0),))


@given(st.integers(0, 10_000), st.integers(0, 10_000), st.integers(0, 10_000))
@settings(max_examples=10, deadline=None, derandomize=True)
def test_no_decision_of_a_gated_sweep_depends_on_arrival_order(
    tie_seed: int, noise_seed: int, arrival_seed: int
) -> None:  # G1, with the learnability gate's `allowed_variants` (task 11)
    """The simulated methods on `pendulum_sparse` and `maze_trap`, with one of maze_trap's
    two variants passed by the gate: rung 1 adds that variant's group only, and the
    decisions over all three groups do not follow arrival order."""
    arms = synthetic_arms() + [
        a
        for a in arm_space("rung0")
        if a.task == _GATED_TASK
        and (
            a.method in PROTECTED_METHODS
            or (a.method in SIM_METHODS and a.score in SIM_SCORES)
        )
    ]
    quality, _ = qualities(synthetic_arms(), seed=noise_seed)
    world = World(quality=quality, gains=(0.3, 0.6, 1.0), noise_seed=noise_seed)
    config = SchedulerConfig(
        rung_budgets=BUDGETS, tie_seed=tie_seed, allowed_variants=(_PASSED,)
    )

    def sweep(**kw: Any) -> Scheduler:
        s = Scheduler(arms=arms, config=config, state_dir=None, arm_id_of=sim_arm_id)
        drive(s, world, **kw)
        return s

    fifo, shuffled = sweep(), sweep(k=24, arrival_seed=arrival_seed)
    assert _statuses(shuffled) == _statuses(fifo)
    assert _decisions(shuffled) == _decisions(fifo)
    _check_one_reason(fifo)
    groups = {group_of(x.arm) for x in fifo.states()}
    # guard: the gate chose the variants, and a prune was at stake
    assert _PASSED in groups and _FAILED not in groups
    assert any(d.kind == "prune" for d in fifo.decisions())


_BATCH_TASKS = ("arm_sparse", "cartpole_swingup_sparse", "pendulum_sparse")


def _batch_sweep(arms: list[Arm]) -> tuple[Scheduler, list[list[Decision]]]:
    """The simulated methods on the `_BATCH_TASKS` groups, driven in batches: issue every
    pending job (`next_jobs(10**6)`), report them all in label order, repeat. Groups then
    finish a rung together, so several close in one promotion pass (`drive`'s incremental
    top-up never does). Returns the scheduler and the decisions each `next_jobs` call made."""
    quality, _ = qualities(arms, seed=5)
    world = World(quality=quality, gains=(0.3, 0.6, 1.0), noise_seed=5)
    s = new_scheduler(arms, tie_seed=5)
    per_call: list[list[Decision]] = []
    for _ in range(1000):
        n = len(s.decisions())
        jobs = s.next_jobs(10**6)
        per_call.append(list(s.decisions()[n:]))
        if not jobs:
            break
        for job in sorted(jobs, key=lambda j: (j.arm.label(), j.rung, j.seed)):
            s.report(result_of(world, s, job))
    assert s.done()
    return s, per_call


def test_promotions_closed_in_one_pass_are_logged_in_group_label_order() -> None:  # G1
    arms = [
        a
        for a in arm_space("rung0")
        if a.task in _BATCH_TASKS
        and (
            a.method in PROTECTED_METHODS
            or (a.method in SIM_METHODS and a.score in SIM_SCORES)
        )
    ]
    s, per_call = _batch_sweep(arms)
    together = 0
    for made in per_call:
        for rung in range(len(BUDGETS)):
            groups = [d.group for d in made if d.kind == "promotion" and d.rung == rung]
            together = max(together, len(groups))
            assert groups == sorted(groups)
    assert together >= 2  # guard: at least two groups closed one rung in one pass
    reversed_s, _ = _batch_sweep(arms[::-1])
    log = [decision_to_json(d) for d in s.decisions()]
    assert [decision_to_json(d) for d in reversed_s.decisions()] == log


# G1: dict and set iteration order
def test_no_decision_depends_on_the_hash_seed() -> None:
    script = Path(__file__).parent / "sweep_sim.py"
    out = [
        json.loads(
            subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                text=True,
                check=True,
                timeout=120,
                env={**os.environ, "PYTHONHASHSEED": h},
            ).stdout
        )
        for h in ("1", "2")
    ]
    assert out[0]["set_order"] != out[1]["set_order"]  # guard: the set order did change
    # guard: the sweep drew (the no-evidence promotion out of the all-zero rung 0) and pruned
    reasons = {d["reason"] for d in out[0]["snapshot"]["decisions"]}
    assert {"no_evidence", "dominated"} <= reasons
    assert out[0]["snapshot"] == out[1]["snapshot"]


_VISITED_TASK = "pendulum_sparse"


def _two_visited_arms_at_rung1() -> tuple[Scheduler, Arm, Arm]:
    """pendulum_sparse with uniform, point and the 5 `visited` arms; rung 0 all zero. The
    promotion out of rung 0 (quota ceil(5 / 3) = 2) takes 2 visited arms, A and B (in key
    order), to rung 1 with the anchors; rung 1 then has quota ceil(2 / 3) = 1."""
    arms = [
        a
        for a in arm_space("rung0")
        if a.task == _VISITED_TASK and a.method in ("visited", *PROTECTED_METHODS)
    ]
    assert sum(a.method == "visited" for a in arms) == 5  # guard: the 5 visited arms
    s = new_scheduler(arms, tie_seed=0)
    for job in s.next_jobs(100):
        s.report(
            make_result(
                arm_id=sim_arm_id(job.arm, job.step_budget), seed=job.seed, auc=0.0
            )
        )
    s.promotions()
    (d,) = s.decisions()
    assert (d.kind, d.rung, d.reason, len(d.promoted)) == (
        "promotion",
        0,
        "no_evidence",
        2,
    )  # guard: rung 0 was all zero and promoted two
    up = sorted(
        (x.arm for x in s.states() if x.rung == 1 and x.arm.method == "visited"),
        key=arm_key,
    )
    a, b = up
    return s, a, b


def _report_rung1(
    s: Scheduler, aucs: Mapping[Arm, Sequence[float]], *, a_order: Sequence[int]
) -> None:
    """Report every rung-1 job: the anchors at 0.1 on every slot, then each arm of `aucs`
    with its AUC on slot k; the first arm's slots arrive in `a_order`, the others' in slot
    order."""
    jobs = s.next_jobs(100)
    first = next(iter(aucs))
    by_arm: dict[Arm, dict[int, Job]] = {}
    for job in jobs:
        assert job.rung == 1, job
        by_arm.setdefault(job.arm, {})[job.seed - SEED_STRIDE] = job
    order: list[tuple[Job, float]] = []
    for arm, slots in by_arm.items():
        if arm.method in PROTECTED_METHODS:
            order += [(slots[k], 0.1) for k in sorted(slots)]
    for arm, values in aucs.items():
        ks = a_order if arm == first else range(len(values))
        order += [(by_arm[arm][k], values[k]) for k in ks]
    assert len(order) == len(jobs)  # guard: every issued job is reported once
    for job, auc in order:
        s.report(
            make_result(
                arm_id=sim_arm_id(job.arm, job.step_budget), seed=job.seed, auc=auc
            )
        )


# G1: float summation order
def test_a_bucket_does_not_flip_with_arrival_order() -> None:
    # pendulum_sparse with uniform, point and the 5 visited arms: rung 0 all zero promotes 2
    # visited arms, A and B. At rung 1 (quota 1) A scores (0.1, 0.2, 0.3) on slots 0-2 and B
    # 0.197 on each. Summed in arrival order, A's mean is bucket 40 when its slots arrive 0, 1,
    # 2 and bucket 39 when they arrive 2, 1, 0 (task 1's guard).
    assert math.floor(((0.1 + 0.2) + 0.3) / 3 / 0.005) == 40  # guard: the flip is real
    assert math.floor(((0.3 + 0.2) + 0.1) / 3 / 0.005) == 39

    def decision(order: list[int]) -> tuple[Decision, float]:
        s, a, b = _two_visited_arms_at_rung1()
        _report_rung1(s, {a: [0.1, 0.2, 0.3], b: [0.197] * 3}, a_order=order)
        s.promotions()
        d = next(d for d in s.decisions() if d.kind == "promotion" and d.rung == 1)
        rec = next(c for c in d.candidates if c.arm == a.label())
        assert rec.score is not None
        return d, rec.score

    (d1, x1), (d2, x2) = decision([0, 1, 2]), decision([2, 1, 0])
    assert x1 == x2 == math.fsum([0.1, 0.2, 0.3]) / 3
    assert replace(d1, n_results=0) == replace(d2, n_results=0)


# --- G2: every promotion is recomputed from its record -------------------------------------------


@given(st.integers(0, 10_000), st.integers(0, 10_000))
@settings(max_examples=20, deadline=None, derandomize=True)
def test_every_promotion_is_recomputed_from_its_record(
    tie_seed: int, noise_seed: int
) -> None:  # G2
    arms = synthetic_arms()
    s = run_sweep(arms, _world(arms, noise_seed, (0.0, 0.6, 1.0)), tie_seed=tie_seed)
    by_label = {x.arm.label(): x.arm for x in s.states()}
    promotions = [d for d in s.decisions() if d.kind == "promotion"]
    # guard: rung 0 (all zero) was a draw, and a promotion above it was recomputed too
    assert any(d.rung == 0 and d.reason == "no_evidence" for d in promotions)
    assert any(d.rung >= 1 for d in promotions)
    for d in promotions:
        dup = {a: cls[0] for cls in d.duplicates for a in cls}
        cands = [
            Candidate(
                arm_key(by_label[c.arm]),
                by_label[c.arm].method,
                score_family(by_label[c.arm]),
                c.score,  # pyright: ignore[reportArgumentType] # a candidate of a promotion has a score
                c.n_ok,
                dup_class=dup.get(c.arm),
            )
            for c in d.candidates
        ]
        assert d.quota is not None
        again = select(
            cands,
            quota=d.quota,
            tie_tol=s.config.tie_tol,
            tie_share=s.config.tie_share,
            tie_seed=d.tie_seed,
            decision_id=(d.group, d.rung),
        )
        label_of = {arm_key(by_label[c.arm]): c.arm for c in d.candidates}
        assert (
            again.reason,
            tuple(sorted(label_of[k] for k in again.promoted)),
            again.uncovered_families,
        ) == (d.reason, tuple(sorted(d.promoted)), d.uncovered_families)


# G2
def test_a_promotion_with_a_duplicate_class_is_recomputed_from_its_record() -> None:
    """Two walk arms train identically (one identity, one quality): every promotion that
    records their class must recompute from its record, the class included (task 8)."""
    arms = synthetic_arms()
    walks = sorted((a for a in arms if a.method == "walk"), key=arm_key)
    twin = {walks[1]: walks[0]}
    world = World(
        quality=lambda a: 0.4,
        gains=(0.3, 0.6, 1.0),
        noise_seed=7,
        identity=lambda a: arm_key(twin.get(a, a)),
    )
    s = run_sweep(arms, world, tie_seed=7)
    by_label = {x.arm.label(): x.arm for x in s.states()}
    with_dups = [d for d in s.decisions() if d.kind == "promotion" and d.duplicates]
    assert with_dups  # guard: a duplicate class reached a promotion record
    for d in with_dups:
        dup = {a: cls[0] for cls in d.duplicates for a in cls}
        cands = [
            Candidate(
                arm_key(by_label[c.arm]),
                by_label[c.arm].method,
                score_family(by_label[c.arm]),
                c.score,  # pyright: ignore[reportArgumentType] # a candidate of a promotion has a score
                c.n_ok,
                dup_class=dup.get(c.arm),
            )
            for c in d.candidates
        ]
        assert d.quota is not None
        again = select(
            cands,
            quota=d.quota,
            tie_tol=s.config.tie_tol,
            tie_share=s.config.tie_share,
            tie_seed=d.tie_seed,
            decision_id=(d.group, d.rung),
        )
        label_of = {arm_key(by_label[c.arm]): c.arm for c in d.candidates}
        assert (
            again.reason,
            tuple(sorted(label_of[k] for k in again.promoted)),
            again.uncovered_methods,
            again.uncovered_families,
        ) == (
            d.reason,
            tuple(sorted(d.promoted)),
            d.uncovered_methods,
            d.uncovered_families,
        )


def test_jobs_of_halted_arms_in_flight_at_a_save_are_not_resubmitted(
    tmp_path: Path,
) -> None:  # G2, parked from task 7: the `is_live` filter at resubmit
    """Every ordinary `arm_dense` arm fails every attempt: the group storms at the final
    rung's first checkpoint while its arms' later slots are still in flight. Stop right after
    the halt with those jobs saved as in flight; after `load` none of them comes back."""
    arms = synthetic_arms()

    def fail(arm: Arm, seed: int, attempt: int) -> FailureKind | None:
        doomed = arm.task == "arm_dense" and arm.method not in PROTECTED_METHODS
        return "training" if doomed else None

    world = _world(arms, 4, (0.3, 0.6, 1.0), fail=fail)
    cut = tmp_path / "cut"
    s = new_scheduler(arms, tie_seed=6, state_dir=cut)
    in_flight = drive(
        s, world, k=64, stop_when=lambda s: any(d.kind == "halt" for d in s.decisions())
    )
    (halt,) = [d for d in s.decisions() if d.kind == "halt"]
    halted = [j for j in in_flight if j.arm.label() in halt.stopped]
    live = [j for j in in_flight if s.is_live(j)]
    saved = json.loads((cut / STATE_FILE).read_text(encoding="utf-8"))
    # guard: jobs of halted arms were in flight and saved so; live ones too
    assert halt.group == "arm_dense" and halted and live
    assert not any(s.is_live(j) for j in halted)
    assert len(saved["running"]) == len(in_flight)

    loaded = Scheduler.load(cut, arm_id_of=sim_arm_id)
    resubmitted = loaded.next_jobs(len(in_flight))
    # the live ones first, in order, and no halted arm's job, then fresh allocations
    assert resubmitted[: len(live)] == live
    assert not {(j.arm, j.seed) for j in halted} & {
        (j.arm, j.seed) for j in resubmitted
    }
    assert all(loaded.is_live(j) for j in resubmitted)
    assert drive(loaded, world, in_flight=resubmitted) == []


# --- G4: the planned budget ----------------------------------------------------------------------


@given(st.integers(0, 10_000), st.integers(0, 10_000), st.floats(0.0, 1.0))
@settings(max_examples=20, deadline=None, derandomize=True)
def test_no_sweep_exceeds_its_planned_budget(
    tie_seed: int, noise_seed: int, zero_share: float
) -> None:  # G4, without failures
    arms = synthetic_arms()
    planned_jobs, planned_steps = planned_jobs_and_steps(arms)
    rng = random.Random(noise_seed)
    q = {a: 0.0 if rng.random() < zero_share else rng.uniform(0.2, 0.9) for a in arms}
    world = World(
        quality=lambda a: q.get(a, 0.3), gains=(0.3, 0.6, 1.0), noise_seed=noise_seed
    )
    s = run_sweep(arms, world, tie_seed=tie_seed)
    jobs, steps = jobs_and_steps(s)  # "killed" results are not counted
    # The ladder counts the 6 dense anchors as present with 0.99979 each, so an exact sweep
    # can sit 0.0062 jobs (5.6 steps) above the plan (task 7's arithmetic,
    # `test_an_all_zero_sweep_uses_exactly_the_planned_totals`): the tolerance is under one
    # job (F9).
    assert jobs < planned_jobs + 1 and steps < planned_steps + BUDGETS[-1]
    assert s.done()  # guard: the whole sweep ran, through a promotion above rung 0
    assert any(d.kind == "promotion" and d.rung >= 1 for d in s.decisions())


# --- G5: anchors are never behind ----------------------------------------------------------------


@given(
    st.integers(0, 10_000),
    st.integers(0, 10_000),
    st.sampled_from(["none", "isolated", "storm"]),
)
@settings(max_examples=20, deadline=None, derandomize=True)
def test_anchors_are_never_behind_in_a_whole_sweep(
    tie_seed: int, arrival_seed: int, failures: str
) -> None:  # G5
    arms = synthetic_arms()
    fail: FailFn = {
        "none": lambda a, s, n: None,
        "isolated": isolated_failures(0.05, arrival_seed),
        "storm": failure_storm(0.4, arrival_seed, arms),
    }[failures]
    seen = [0]
    reached = {"a": 0, "b": 0}

    def check(s: Scheduler, in_flight: Sequence[Job]) -> None:
        for (_, rung), issued in _slots_issued(s, in_flight).items():
            planned = s.config.seeds_per_rung[rung]
            anchors = [
                n
                for arm, n in issued.items()
                if arm.method in PROTECTED_METHODS and s.state(arm).status in LIVE
            ]
            if any(
                n for arm, n in issued.items() if arm.method not in PROTECTED_METHODS
            ):
                assert all(n == planned for n in anchors)  # spec 4.6 invariant (a)
                reached["a"] += bool(anchors)
        for d in s.decisions()[seen[0] :]:
            if d.kind == "prune":  # spec 4.6 invariant (b)
                group = _group_of_label(s, d.group)
                for x in s.states():
                    if (
                        x.arm.method in PROTECTED_METHODS
                        and x.status in LIVE
                        and group_of(x.arm) == group
                        and _entered(s, x.arm, d.rung)
                    ):
                        assert (
                            _finished_slots(s, x.arm, d.rung)
                            == s.config.seeds_per_rung[d.rung]
                        )
                        reached["b"] += 1
        seen[0] = len(s.decisions())

    world = _world(arms, tie_seed, (0.3, 0.6, 1.0), fail=fail)
    s = new_scheduler(arms, tie_seed=tie_seed)
    drive(s, world, arrival_seed=arrival_seed, on_report=check)
    assert s.done()
    # guard: (a) ran with live anchors and non-anchors issued on one rung; (b) on a prune,
    # except where the storm halted the group before any prune
    assert reached["a"]
    if failures != "storm" or not any(d.kind == "halt" for d in s.decisions()):
        assert reached["b"]
