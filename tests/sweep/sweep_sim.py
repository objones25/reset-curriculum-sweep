"""Synthetic sweeps for the scheduler's end-to-end tests (audit fixes spec 4.10, task 7).

One group of 4 exchangeable methods x 6 score settings on `pendulum_sparse`, plus its anchors.
A job's AUC is a pure function of (arm, rung, seed): ``quality(arm) * gains[rung]`` plus a
seed-block effect and per-arm noise, each from its own `decision_rng` draw, and exactly 0 when
``quality * gain`` is 0, so an all-zero rung is all zero. `drive` reports results one at a time
from a pool of jobs in flight, as the sweep loop receives them, so arrival order is something
a test can vary. Run as a script, it prints `hash_seed_snapshot()` as JSON (task 27's
hash-seed test runs it under two PYTHONHASHSEED values).

The module is `sweep_sim`, not `sim`: `tests/sim/` exists, and with pytest's default import
mode each test file's directory goes on `sys.path`, so a top-level `sim` would be ambiguous.
"""

import hashlib
import json
import math
import random
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final

# Run as a script (the hash-seed test), tests/ is not on sys.path: `result_factory` is there.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from result_factory import make_result

from resetsweep.sweep.arms import Arm, Kw, arm_space
from resetsweep.sweep.decisions import decision_to_json
from resetsweep.sweep.ladder import project_ladder
from resetsweep.sweep.scheduler import (
    PROTECTED_METHODS,
    Job,
    Scheduler,
    SchedulerConfig,
    arm_key,
)
from resetsweep.sweep.selection import decision_rng
from resetsweep.train import FailureKind, RunResult

SIM_TASK: Final = "pendulum_sparse"
SIM_METHODS: Final = ("ball", "buffer_scored", "genetic", "walk")
# The score settings every simulated method gets: success_band (2 forms), slope (3), random.
SIM_SCORES: Final = ("success_band", "slope", "random")
BUDGETS: Final = (100, 300, 900)
NOISE_SD: Final = 0.1  # sd of the seed-block effect and of the per-arm noise
# The stop reason of a stopped arm -> the reason of the decision that stopped it (G3).
REASON_OF_STOP: Final = {
    "cut_evidence": "evidence",
    "cut_tie_draw": "tie_draw",
    "cut_no_evidence": "no_evidence",
    "dominated": "dominated",
    "failure": "failure",
    "halted": "halt",
}

# (arm, seed, attempt) -> a failure kind, or None. `attempt` is `Job.attempt`: reissues of that
# seed after an infrastructure failure, so a same-seed reissue (ruling R-B) gets its own draw. A
# training-failure retry runs on another seed (seed + 1000 x retry) with attempt 0.
FailFn = Callable[[Arm, int, int], FailureKind | None]


def _no_failure(arm: Arm, seed: int, attempt: int) -> FailureKind | None:
    return None


def synthetic_arms(*, rename: Mapping[str, str] | None = None) -> list[Arm]:
    """The rung-0 arms of `pendulum_sparse` for `SIM_METHODS` with the `SIM_SCORES` settings
    (4 methods x 6 arms, the same 6 score settings in each), plus `uniform` and `point`, in
    `arm_space` order. `rename` maps each method name to another of `SIM_METHODS` (a
    permutation): an arm keeps its settings and its list position and takes the other name, so
    arm keys and labels change and nothing else does."""
    keep = set(SIM_METHODS) | PROTECTED_METHODS
    arms = [
        a
        for a in arm_space("rung0")
        if a.task == SIM_TASK
        and a.method in keep
        and (a.method in PROTECTED_METHODS or a.score in SIM_SCORES)
    ]
    per_method = {m: sum(a.method == m for a in arms) for m in SIM_METHODS}
    if set(per_method.values()) != {6}:
        raise AssertionError(f"expected 6 arms per method, got {per_method}")
    if rename is None:
        return arms
    if set(rename) != set(SIM_METHODS) or set(rename.values()) != set(SIM_METHODS):
        raise ValueError(f"rename must permute {SIM_METHODS}, got {dict(rename)}")
    return [
        replace(a, method=rename[a.method]) if a.method in rename else a for a in arms
    ]


@dataclass(frozen=True, kw_only=True)
class World:
    """The true AUCs of a synthetic sweep, and the failures it injects."""

    quality: Callable[[Arm], float]
    gains: tuple[float, float, float]
    noise_seed: int
    fail: FailFn = _no_failure
    # The training identity of an arm: it keys the AUC noise and the training fingerprint.
    # `arm_key` by default; a rename test passes the original arm's key, so a renamed arm
    # keeps its AUCs and only its name changes; two arms given one identity (and one quality)
    # train identically, so they form a duplicate class (spec 5.8).
    identity: Callable[[Arm], str] = arm_key
    _blocks: dict[tuple[int, int], float] = field(
        default_factory=dict[tuple[int, int], float], repr=False, compare=False
    )

    def auc(self, arm: Arm, rung: int, seed: int) -> float:
        """Exactly 0.0 when ``quality(arm) * gains[rung] == 0``; else
        ``clip(quality * gain + block + eps, 0, 1)`` with block ~ N(0, 0.1) from
        ``decision_rng(noise_seed, "block", rung, seed)`` (shared by every arm on that seed) and
        eps ~ N(0, 0.1) from ``decision_rng(noise_seed, "eps", identity(arm), rung, seed)``: a
        pure function of (arm, rung, seed), so a job's AUC does not depend on when it runs."""
        mean = self.quality(arm) * self.gains[rung]
        if mean == 0.0:
            return 0.0
        block = self._blocks.get((rung, seed))
        if block is None:
            rng = decision_rng(self.noise_seed, "block", rung, seed)
            block = self._blocks[(rung, seed)] = float(rng.normal(0.0, NOISE_SD))
        rng = decision_rng(self.noise_seed, "eps", self.identity(arm), rung, seed)
        eps = float(rng.normal(0.0, NOISE_SD))
        return min(1.0, max(0.0, mean + block + eps))

    def fingerprint(self, arm: Arm, rung: int, seed: int) -> str:
        """The training fingerprint of (arm, rung, seed): a pure function of the arm's
        identity, so arms of one identity share it on every seed."""
        text = json.dumps([self.noise_seed, self.identity(arm), rung, seed])
        return hashlib.sha256(text.encode()).hexdigest()[:16]


def sim_arm_id(arm: Arm, step_budget: int) -> str:
    return hashlib.sha256(f"{arm.label()}@{step_budget}".encode()).hexdigest()[:16]


def new_scheduler(
    arms: list[Arm], *, tie_seed: int, state_dir: Path | None = None
) -> Scheduler:
    config = SchedulerConfig(rung_budgets=BUDGETS, tie_seed=tie_seed)
    return Scheduler(
        arms=arms, config=config, state_dir=state_dir, arm_id_of=sim_arm_id
    )


def _failed(job: Job, kind: FailureKind) -> RunResult:
    return make_result(
        arm_id=sim_arm_id(job.arm, job.step_budget),
        seed=job.seed,
        status="failed",
        failure_kind=kind,
        error=f"simulated {kind}",
    )


def result_of(world: World, s: Scheduler, job: Job) -> RunResult:
    """`killed` when the job's arm is no longer live (as the sweep loop reports a job it
    kills); else the world's failure for (arm, seed, attempt), or an ok result."""
    if not s.is_live(job):
        return _failed(job, "killed")
    kind = world.fail(job.arm, job.seed, job.attempt)
    if kind is not None:
        return _failed(job, kind)
    auc = world.auc(job.arm, job.rung, job.seed)
    return make_result(
        arm_id=sim_arm_id(job.arm, job.step_budget),
        seed=job.seed,
        auc=auc,
        final_success=auc,
        env_steps_train=job.step_budget,
        train_fingerprint=world.fingerprint(job.arm, job.rung, job.seed),
    )


def _top_up(s: Scheduler, in_flight: list[Job], k: int) -> None:
    """Issue ``k - len(in_flight)`` jobs once half of `k` or fewer are in flight. Each
    `next_jobs` call runs the promotions and the allocation over every live arm, so topping up
    after every report would cost a full pass per result for one job. `drive` and `replay_log`
    share this rule, so a replay issues exactly the jobs the drive did."""
    if len(in_flight) <= k // 2:
        in_flight += s.next_jobs(k - len(in_flight))


def drive(
    s: Scheduler,
    world: World,
    *,
    k: int = 16,
    arrival_seed: int | None = None,
    stop_after: int | None = None,
    stop_when: Callable[[Scheduler], bool] | None = None,
    in_flight: Sequence[Job] = (),
    max_results: int = 100_000,
    on_report: Callable[[Scheduler, Sequence[Job]], None] | None = None,
) -> list[Job]:
    """Keep up to `k` jobs in flight (`_top_up`), then report one of them: the oldest, or with
    `arrival_seed` a uniform pick from ``random.Random(arrival_seed)``. A job whose arm is no
    longer live is reported `killed`, as the sweep loop does. Starts with `in_flight` (jobs
    already issued, e.g. a loaded scheduler's resubmits taken by the caller). Stops when
    `s.done()`, after `stop_after` reports, or once `stop_when(s)` holds after a report, and
    returns the jobs still in flight (empty when done). `on_report(s, in_flight)` runs after
    every report. Raises RuntimeError past `max_results` reports, or when nothing is in flight,
    nothing can be issued and the scheduler is not done. The first `next_jobs` of a loaded
    scheduler hands back its resubmitted jobs, so driving a loaded scheduler resumes it."""
    rng = random.Random(arrival_seed) if arrival_seed is not None else None
    jobs = list(in_flight)
    for n in range(max_results + 1):
        _top_up(s, jobs, k)
        if not jobs:
            if s.done():
                return []
            raise RuntimeError(f"nothing in flight or issuable after {n} reports")
        if stop_after is not None and n == stop_after:
            return jobs
        job = jobs.pop(rng.randrange(len(jobs)) if rng else 0)
        s.report(result_of(world, s, job))
        if on_report is not None:
            on_report(s, jobs)
        if stop_when is not None and stop_when(s):
            return jobs
    raise RuntimeError(f"the sweep did not finish in {max_results} results")


def replay_log(
    s: Scheduler, rows: Sequence[tuple[RunResult, int]], *, k: int = 16
) -> None:
    """Report `rows` ((result, attempt), in results.jsonl order) to `s`, issuing jobs by the
    rule `drive` used (`_top_up`). By induction the replay holds the drive's jobs in flight
    before each report, whatever order the drive picked them in, so each row's job is in flight
    with the row's attempt; raises AssertionError when it is not."""
    in_flight: list[Job] = []
    for n, (result, attempt) in enumerate(rows, start=1):
        _top_up(s, in_flight, k)
        match = [
            j
            for j in in_flight
            if (sim_arm_id(j.arm, j.step_budget), j.seed)
            == (result.arm_id, result.seed)
        ]
        if len(match) != 1 or match[0].attempt != attempt:
            raise AssertionError(
                f"row {n} ({result.arm_id}, {result.seed}, attempt {attempt}) is not in "
                f"flight once: {match}"
            )
        in_flight.remove(match[0])
        s.report(result)
    if in_flight:
        raise AssertionError(f"{len(in_flight)} jobs left in flight after the log")


def run_sweep(
    arms: list[Arm],
    world: World,
    *,
    tie_seed: int,
    state_dir: Path | None = None,
    **drive_kw: Any,
) -> Scheduler:
    """`new_scheduler`, then `drive`; returns the scheduler (done, unless a stop was given)."""
    s = new_scheduler(arms, tie_seed=tie_seed, state_dir=state_dir)
    drive(s, world, **drive_kw)
    return s


def qualities(arms: Sequence[Arm], *, seed: int) -> tuple[Callable[[Arm], float], Arm]:
    """`base_quality` with each non-protected arm's (method, score, score_kw) at U(0.2, 0.6),
    from ``decision_rng(seed, "quality", arm_key)``, except one drawn arm at 0.9 (the best).
    The best is drawn from the arms sorted by key, so neither draw follows the list order."""
    ordinary = sorted(
        (a for a in arms if a.method not in PROTECTED_METHODS), key=arm_key
    )
    q = {
        (a.method, a.score, a.score_kw): float(
            decision_rng(seed, "quality", arm_key(a)).uniform(0.2, 0.6)
        )
        for a in ordinary
    }
    best = ordinary[int(decision_rng(seed, "best").integers(len(ordinary)))]
    q[(best.method, best.score, best.score_kw)] = 0.9
    return base_quality(q), best


def base_quality(
    q: Mapping[tuple[str, str | None, Kw], float],
) -> Callable[[Arm], float]:
    """Quality by (method, score, score_kw), so an expansion (a p_task variant, a dense copy)
    has its original's quality; inverted controls and protected arms get 0.3."""

    def quality(arm: Arm) -> float:
        if arm.method in PROTECTED_METHODS or arm.score == "inverted":
            return 0.3
        return q[(arm.method, arm.score, arm.score_kw)]

    return quality


def isolated_failures(
    rate: float, seed: int, *, kind: FailureKind = "training"
) -> FailFn:
    """`kind` on each attempt independently with probability `rate`, drawn from
    ``decision_rng(seed, arm_key(arm), run_seed, attempt)``."""
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"rate must be in [0, 1], got {rate}")

    def fail(arm: Arm, run_seed: int, attempt: int) -> FailureKind | None:
        draw = decision_rng(seed, arm_key(arm), run_seed, attempt).random()
        return kind if draw < rate else None

    return fail


def failure_storm(share: float, seed: int, arms: Sequence[Arm]) -> FailFn:
    """`training` on every attempt of exactly ``ceil(share * n)`` of the n non-protected `arms`:
    those with the lowest ``decision_rng(seed, arm_key(arm))`` draw. Protected arms never
    fail. At 0.4 that is 10 of 24, against a halt threshold of max(3, ceil(0.25 * 26)) = 7."""
    ordinary = [a for a in arms if a.method not in PROTECTED_METHODS]
    n_fail = math.ceil(share * len(ordinary))
    draws = sorted(ordinary, key=lambda a: decision_rng(seed, arm_key(a)).random())
    doomed = frozenset(draws[:n_fail])

    def fail(arm: Arm, run_seed: int, attempt: int) -> FailureKind | None:
        return "training" if arm in doomed else None

    return fail


def jobs_and_steps(s: Scheduler) -> tuple[int, int]:
    """Results not `killed`, and the sum of their rungs' step budgets."""
    jobs = steps = 0
    for st in s.states():
        for rung, budget in enumerate(BUDGETS):
            for r in s.rung_results(st.arm, rung):
                if r.failure_kind != "killed":
                    jobs += 1
                    steps += budget
    return jobs, steps


def planned_jobs_and_steps(arms: list[Arm]) -> tuple[float, float]:
    """From ``project_ladder(arms, eta=3, n_rungs=3)``: the sum over rungs of the expected arms
    times the rung's seeds (times its budget, for steps)."""
    seeds = SchedulerConfig(rung_budgets=BUDGETS, tie_seed=0).seeds_per_rung
    totals = project_ladder(arms, eta=3, n_rungs=3).totals()
    jobs = sum(t * n for t, n in zip(totals, seeds, strict=True))
    steps = sum(t * n * b for t, n, b in zip(totals, seeds, BUDGETS, strict=True))
    return jobs, steps


def hash_seed_snapshot() -> dict[str, Any]:
    """One fixed sweep (tie seed 3, noise seed 3, gains (0.0, 0.6, 1.0), isolated training
    failures at 0.05), FIFO arrival: every arm's label, rung, status and stop reason and every
    decision, in the scheduler's own order; and, as the guard, the interpreter's iteration
    order of a set of the arm labels. Two interpreters with different PYTHONHASHSEED must give
    the same snapshot (G1: no decision follows dict or set order). Rung 0 is all zero, so its
    promotion is the seeded no-evidence draw: the decision where an iteration order could pick
    the winners. With gains (0.3, 0.6, 1.0) (task 27's brief) this sweep draws nowhere, and a
    set-order bug in the draw left its snapshot unchanged (task 27 report)."""
    arms = synthetic_arms()
    quality, _ = qualities(arms, seed=3)
    world = World(
        quality=quality,
        gains=(0.0, 0.6, 1.0),
        noise_seed=3,
        fail=isolated_failures(0.05, 3),
    )
    s = run_sweep(arms, world, tie_seed=3)
    return {
        "snapshot": {
            "arms": [
                [x.arm.label(), x.rung, x.status, x.stop_reason] for x in s.states()
            ],
            "decisions": [decision_to_json(d) for d in s.decisions()],
        },
        "set_order": list({arm.label() for arm in synthetic_arms()}),
    }


if __name__ == "__main__":
    print(json.dumps(hash_seed_snapshot()))
