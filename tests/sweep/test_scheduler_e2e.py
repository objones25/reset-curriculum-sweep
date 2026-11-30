"""End-to-end scheduler tests over synthetic sweeps (audit fixes spec 4.3, 4.8-4.11; task 7).

Replay and resume (G2), decision-log completeness (G3), the planned budget (G4), and the
fairness simulation of spec 4.10 (G1 through names and positions). The sweeps are in memory
(`sweep_sim`), seeded, and stopped as soon as what a test reads is decided: a fairness test
reads who reached the final rung, so it stops at the promotion into it (about a third of a
whole sweep's cost: the final rung holds two thirds of the jobs).

Statistical bounds. A sweep's share of finalists for one method, X, is a mean over 8 finalists
that are correlated (a rung-0 winner brings its two p_task variants to rung 1), so the binomial
standard error is not used. sd(X) was measured over 60 sweeps of each fairness world:
0.159-0.200 (the largest, buffer_scored with gains (0.3, 0.6, 1.0)). `_SD_SHARE_MAX = 0.21` is
used as its bound in the arithmetic, and each test asserts its own measured sd stays below it,
so the arithmetic is checked on the data it is about.
"""

import importlib.util
import json
import math
import random
import statistics
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from sweep_sim import (
    BUDGETS,
    REASON_OF_STOP,
    SIM_METHODS,
    SIM_TASK,
    FailFn,
    World,
    drive,
    failure_storm,
    isolated_failures,
    jobs_and_steps,
    new_scheduler,
    planned_jobs_and_steps,
    qualities,
    replay_log,
    result_of,
    run_sweep,
    sim_arm_id,
    synthetic_arms,
)

from resetsweep.sweep.arms import Arm, group_label
from resetsweep.sweep.decisions import decision_to_json
from resetsweep.sweep.scheduler import (
    PROTECTED_METHODS,
    RESULTS_FILE,
    STATE_FILE,
    Job,
    Scheduler,
    _arm_from_json,  # pyright: ignore[reportPrivateUsage] # the scheduler's own codecs
    _arm_to_json,  # pyright: ignore[reportPrivateUsage]
    _group_to_json,  # pyright: ignore[reportPrivateUsage]
    _result_from_json,  # pyright: ignore[reportPrivateUsage]
    arm_key,
)
from resetsweep.train import FailureKind, RunResult

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "replay_small"
_SD_SHARE_MAX = 0.21  # bound on sd(X), the per-sweep share (module docstring)
_FAIR_GAINS = (0.3, 0.6, 1.0)
_ZERO_FIRST = (0.0, 0.6, 1.0)  # rung 0 all zero: its cut is made by the draw


# --- helpers -----------------------------------------------------------------------------------


def _world(
    arms: list[Arm],
    *,
    seed: int,
    gains: tuple[float, float, float],
    fail: FailFn | None = None,
) -> World:
    quality, _ = qualities(arms, seed=seed)
    if fail is None:
        return World(quality=quality, gains=gains, noise_seed=seed)
    return World(quality=quality, gains=gains, noise_seed=seed, fail=fail)


def _timeouts(rate: float, seed: int) -> FailFn:
    return isolated_failures(rate, seed, kind="timeout")


def _either(*fails: FailFn) -> FailFn:
    def fail(arm: Arm, seed: int, attempt: int) -> FailureKind | None:
        return next((k for f in fails if (k := f(arm, seed, attempt))), None)

    return fail


def _rows(path: Path) -> list[tuple[RunResult, int]]:
    return [
        _result_from_json(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def _snapshot(s: Scheduler) -> dict[str, Any]:
    """Everything a decision leaves behind, in the scheduler's order, as JSON-ready values."""
    return {
        "arms": [
            [_arm_to_json(x.arm), x.rung, x.status, x.stop_reason] for x in s.states()
        ],
        "decisions": [decision_to_json(d) for d in s.decisions()],
        "checkpoints": [[*_group_to_json(g), r, k] for g, r, k in s.checkpoints()],
        "halted": [_group_to_json(g) for g in s.halted_groups()],
    }


def _snapshot_of_saved(saved: dict[str, Any]) -> dict[str, Any]:
    return {
        "arms": [
            [r["arm"], r["rung"], r["status"], r["stop_reason"]] for r in saved["arms"]
        ],
        "decisions": saved["decisions"],
        "checkpoints": saved["checkpoints"],
        "halted": saved["halted"],
    }


def _decided_results(s: Scheduler, arm: Arm) -> list[tuple[Any, ...]]:
    """`arm`'s non-killed results (seed, status, failure_kind, auc) on the slots its decisions
    read: every slot of every rung below its current one (a rung is finished before anyone
    leaves it), and on its current rung every slot, except for a pruned arm the `n_ok` slots
    its prune record compared and for a halted arm none. A result that lands after its arm
    stopped is ok or `killed` depending on arrival order, so those slots are left out."""
    label = arm.label()
    read: int | None = None
    for d in s.decisions():
        if label in d.stopped and d.kind == "prune":
            (read,) = [c.n_ok for c in d.candidates if c.arm == label]
        elif label in d.stopped and d.kind == "halt":
            read = 0
    seeds = s.config.seeds_per_rung
    rung_now = s.state(arm).rung
    rows: list[tuple[Any, ...]] = []
    for rung in range(rung_now + 1):
        n = read if rung == rung_now and read is not None else seeds[rung]
        rows += [
            (r.seed, r.status, r.failure_kind, None if math.isnan(r.auc) else r.auc)
            for r in s.rung_results(arm, rung)
            if r.failure_kind != "killed" and r.seed % 1000 - 100 * rung < n
        ]
    return sorted(rows, key=repr)


def _snapshot_unordered(s: Scheduler) -> dict[str, Any]:
    """Per arm, keyed by `arm_key` (not by index): (rung, status, stop_reason) and the results
    its decisions read (`_decided_results`); the decisions as a sorted list with `n_results`
    removed, since a resume reorders arrivals and G1 says the decisions themselves must not
    change; the checkpoints run and the halted groups."""
    decisions = []
    for d in s.decisions():
        row = decision_to_json(d)
        del row["n_results"]
        decisions.append(json.dumps(row, sort_keys=True))
    return {
        "arms": {
            arm_key(x.arm): (
                x.rung,
                x.status,
                x.stop_reason,
                _decided_results(s, x.arm),
            )
            for x in s.states()
        },
        "decisions": sorted(decisions),
        "checkpoints": s.checkpoints(),
        "halted": s.halted_groups(),
    }


def _sim_group_final(s: Scheduler) -> bool:
    """The simulated group has promoted into the final rung: its finalists are known."""
    return any(
        d.kind == "promotion" and d.group == SIM_TASK and d.rung == 1
        for d in s.decisions()
    )


def _sim_group_past_rung0(s: Scheduler) -> bool:
    return any(
        d.kind == "promotion" and d.group == SIM_TASK and d.rung == 0
        for d in s.decisions()
    )


def _finalists(s: Scheduler) -> list[Arm]:
    """Ordinary arms of the simulated group on the final rung; inverted controls (added there,
    not promoted) and anchors left out."""
    return [
        x.arm
        for x in s.states()
        if x.status == "final"
        and x.arm.task == SIM_TASK
        and x.arm.method in SIM_METHODS
        and x.arm.score != "inverted"
    ]


def _shares(
    arms: list[Arm],
    n: int,
    *,
    gains: tuple[float, float, float],
    back: Callable[[str], str] = lambda m: m,
    identity: Callable[[Arm], str] = arm_key,
) -> tuple[dict[str, float], dict[str, float], int, list[tuple[str, ...]]]:
    """Over `n` sweeps with equal qualities 0.4: each method's share of finalists, the
    per-sweep sd of that share, the number of tied promotions (`tie_draw`, `no_evidence`), and
    every sweep's finalists as sorted original method names (for exact comparisons)."""
    per_sweep: dict[str, list[float]] = {m: [] for m in SIM_METHODS}
    hits: Counter[str] = Counter()
    ties = 0
    outcomes: list[tuple[str, ...]] = []
    for i in range(n):
        world = World(
            quality=lambda arm: 0.4, gains=gains, noise_seed=1000 + i, identity=identity
        )
        s = run_sweep(arms, world, tie_seed=i, stop_when=_sim_group_final)
        names = [back(a.method) for a in _finalists(s)]
        assert len(names) == 8  # guard: quota ceil(24 / 3) at rung 1, no finalist lost
        hits.update(names)
        for m in SIM_METHODS:
            per_sweep[m].append(names.count(m) / len(names))
        outcomes.append(tuple(sorted(names)))
        ties += sum(
            d.kind == "promotion" and d.reason in ("tie_draw", "no_evidence")
            for d in s.decisions()
        )
    total = sum(hits.values())
    shares = {m: hits[m] / total for m in SIM_METHODS}
    sds = {m: statistics.stdev(per_sweep[m]) for m in SIM_METHODS}
    return shares, sds, ties, outcomes


def _labels_in(d: Any) -> Iterable[str]:
    yield from (c.arm for c in d.candidates)
    yield from d.tied
    yield from d.promoted
    yield from d.stopped
    if d.leader is not None:
        yield d.leader


# --- replay (G2) -------------------------------------------------------------------------------


def test_replay_of_the_results_reproduces_the_state(tmp_path: Path) -> None:
    arms = synthetic_arms()
    fail = _either(isolated_failures(0.03, 11), _timeouts(0.05, 12))
    world = _world(arms, seed=1, gains=_FAIR_GAINS, fail=fail)
    s = run_sweep(arms, world, tie_seed=5, state_dir=tmp_path / "a", arrival_seed=3)
    rows = _rows(tmp_path / "a" / RESULTS_FILE)
    kinds = Counter(r.failure_kind for r, _ in rows)
    assert (
        kinds["training"] and kinds["timeout"] and kinds["killed"]
    )  # guard: every path
    assert any(
        attempt > 0 for _, attempt in rows
    )  # guard: a same-seed reissue was logged

    fresh = new_scheduler(arms, tie_seed=5)
    replay_log(fresh, rows)

    assert fresh.done()
    assert _snapshot(fresh) == _snapshot(s)  # in order, n_results included

    # The log alone, whatever the allocation did: issue every pending slot before each line.
    # This issues jobs the drive never issued (slots of arms stopped before the drive reached
    # them), which are never reported, so it is never `done()`; here they are all on the final
    # rung, where no promotion waits for them.
    greedy = new_scheduler(arms, tie_seed=5)
    for result, _ in rows:
        greedy.next_jobs(10**6)
        greedy.report(result)
    assert _snapshot(greedy) == _snapshot(s)


def _fixture_module() -> ModuleType:
    path = FIXTURE_DIR.parent / "make_replay_fixture.py"
    spec = importlib.util.spec_from_file_location("make_replay_fixture", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_fixture_still_replays_to_its_saved_state() -> None:
    saved = json.loads((FIXTURE_DIR / STATE_FILE).read_text(encoding="utf-8"))
    assert saved["version"] == 4
    # guard: the fixture holds a duplicate class, so the replay checks its decisions too
    assert any(d["kind"] == "promotion" and d["duplicates"] for d in saved["decisions"])
    rung0_arms = [
        _arm_from_json(row)
        for row in json.loads((FIXTURE_DIR / "arms.json").read_text(encoding="utf-8"))
    ]
    # The original rung-0 arms, not the saved arm list, which also holds the expansions.
    fresh = new_scheduler(rung0_arms, tie_seed=saved["config"]["tie_seed"])
    assert json.loads(json.dumps(fresh.config.__dict__)) == saved["config"]
    rows = _rows(FIXTURE_DIR / RESULTS_FILE)
    assert len(rows) == saved["n_results"]
    replay_log(fresh, rows)

    assert fresh.done()
    assert _snapshot(fresh) == _snapshot_of_saved(saved)


def test_regenerating_the_fixture_gives_identical_files(tmp_path: Path) -> None:
    _fixture_module().write_fixture(tmp_path)

    names = sorted(p.name for p in FIXTURE_DIR.iterdir() if p.is_file())
    assert names == sorted(p.name for p in tmp_path.iterdir())
    for name in names:
        assert (tmp_path / name).read_bytes() == (FIXTURE_DIR / name).read_bytes(), name
    assert sum((FIXTURE_DIR / n).stat().st_size for n in names) < 200_000


# --- resume (G2) -------------------------------------------------------------------------------


def _finish(loaded: Scheduler, world: World, in_flight: list[Job]) -> Scheduler:
    """Check a loaded scheduler hands back the live jobs that were in flight, first and in
    order, and drive it to the end."""
    expected = [j for j in in_flight if loaded.is_live(j)]
    resubmitted = loaded.next_jobs(len(in_flight))
    # guard: the jobs in flight came back first, in order
    assert resubmitted == expected
    assert drive(loaded, world, in_flight=resubmitted) == []
    return loaded


def _resumed(cut: Path, world: World, in_flight: list[Job]) -> Scheduler:
    return _finish(Scheduler.load(cut, arm_id_of=sim_arm_id), world, in_flight)


def _mid_rung(s: Scheduler) -> bool:
    """Some live arm has results on its rung and slots still to finish there."""
    return any(
        x.status in ("active", "promoted", "final")
        and s.rung_results(x.arm, x.rung)
        and len(
            {r.seed % 1000 for r in s.rung_results(x.arm, x.rung) if r.status == "ok"}
        )
        + s.seed_failures(x.arm)
        < s.config.seeds_per_rung[x.rung]
        for x in s.states()
    )


def test_resume_after_a_crash_between_the_two_writes_equals_an_uninterrupted_run(
    tmp_path: Path,
) -> None:
    arms = synthetic_arms()
    world = _world(arms, seed=2, gains=_FAIR_GAINS)
    whole = run_sweep(arms, world, tie_seed=5)
    cut = tmp_path / "cut"
    s = new_scheduler(arms, tie_seed=5, state_dir=cut)
    in_flight = drive(s, world, stop_after=120)
    assert in_flight and _mid_rung(s)  # guard: stopped mid-rung with jobs still out
    earlier = (cut / STATE_FILE).read_text(encoding="utf-8")  # after 120 results
    s.report(result_of(world, s, in_flight[0]))  # result 121 is appended and saved ...
    (cut / STATE_FILE).write_text(earlier, encoding="utf-8")  # ... then it is lost
    assert json.loads(earlier)["n_results"] == 120

    loaded = Scheduler.load(cut, arm_id_of=sim_arm_id)
    # `load` applied line 121 from the log and saved: the state now reflects all 121.
    assert json.loads((cut / STATE_FILE).read_text())["n_results"] == 121
    _finish(loaded, world, in_flight[1:])

    assert _snapshot_unordered(loaded) == _snapshot_unordered(whole)


def test_resume_right_after_a_halt_of_one_group_finishes_the_others(
    tmp_path: Path,
) -> None:
    """Every ordinary `arm_dense` arm fails every attempt: that group storms at the final
    rung's first checkpoint while the other groups still have work. Stop right after the
    halt, with live jobs in flight, and resume."""
    arms = synthetic_arms()

    def fail(arm: Arm, seed: int, attempt: int) -> FailureKind | None:
        doomed = arm.task == "arm_dense" and arm.method not in PROTECTED_METHODS
        return "training" if doomed else None

    world = _world(arms, seed=4, gains=_FAIR_GAINS, fail=fail)
    whole = run_sweep(arms, world, tie_seed=6)
    (halt,) = [d for d in whole.decisions() if d.kind == "halt"]
    assert (halt.group, halt.rung) == (
        "arm_dense",
        2,
    )  # guard: one dense group, final rung
    n_whole = sum(len(x.results) for x in whole.states())
    cut = tmp_path / "cut"
    s = new_scheduler(arms, tie_seed=6, state_dir=cut)
    in_flight = drive(s, world, stop_after=halt.n_results)

    assert s.decisions()[-1].kind == "halt"  # guard: stopped right after it
    live = [j for j in in_flight if s.is_live(j)]
    # guard: live jobs are in flight, and more results than those are left to come
    assert live and n_whole - halt.n_results > len(in_flight)
    loaded = Scheduler.load(cut, arm_id_of=sim_arm_id)
    assert not loaded.done()  # guard: the resume has live work, not a finished sweep
    _finish(loaded, world, in_flight)

    assert _snapshot_unordered(loaded) == _snapshot_unordered(whole)


_CHECKPOINT_SEED = 8
_SIM_GROUP = (SIM_TASK, ())


def _final_live(s: Scheduler) -> list[Arm]:
    return [
        x.arm
        for x in s.states()
        if x.arm.task == SIM_TASK and x.rung == 2 and x.status == "final"
    ]


def test_a_resume_does_not_run_a_finished_checkpoint_again(tmp_path: Path) -> None:
    """Checkpoint (sim group, rung 2, k=1) sees 3 training failures among 18 arms, under the
    halt threshold max(3, ceil(0.25 x 18)) = 5. Later checkpoints prune the group to 12, where
    the same 3 would halt it (max(3, ceil(0.25 x 12)) = 3). A load that forgot which
    checkpoints ran would run (rung 2, k=1) again on the 12, and halt."""
    arms = synthetic_arms()
    seed = _CHECKPOINT_SEED
    plain = run_sweep(arms, _world(arms, seed=seed, gains=_FAIR_GAINS), tie_seed=seed)
    leaders = {d.leader for d in plain.decisions() if d.kind == "prune"}
    survivors = sorted(
        (
            a
            for a in _final_live(plain)
            if a.method not in PROTECTED_METHODS and a.label() not in leaders
        ),
        key=arm_key,
    )
    failing = frozenset(survivors[:3])

    def fail(arm: Arm, run_seed: int, attempt: int) -> FailureKind | None:
        return "training" if arm in failing and run_seed == 200 else None

    world = _world(arms, seed=seed, gains=_FAIR_GAINS, fail=fail)
    whole = run_sweep(arms, world, tie_seed=seed)
    assert not whole.halted_groups()
    cut = tmp_path / "cut"
    s = new_scheduler(arms, tie_seed=seed, state_dir=cut)

    def pruned_to_12(s: Scheduler) -> bool:
        return (_SIM_GROUP, 2, 1) in s.checkpoints() and len(_final_live(s)) <= 12

    in_flight = drive(s, world, stop_when=pruned_to_12)
    live = set(_final_live(s))
    # guard: the checkpoint ran on 18 arms, and on the 12 live now the same failures halt
    assert in_flight and len(live) == 12 and failing <= live
    assert all(
        any(r.failure_kind == "training" for r in s.rung_results(a, 2)) for a in failing
    )
    loaded = _resumed(cut, world, in_flight)

    assert not loaded.halted_groups()
    assert _snapshot_unordered(loaded) == _snapshot_unordered(whole)


@pytest.mark.parametrize("seed", range(3))
def test_resume_through_load_equals_an_uninterrupted_run(
    tmp_path: Path, seed: int
) -> None:
    """Spec 4.11 G2. Three stops at seeded random points, each with a save, a load and a
    different arrival order after it; training failures and timeouts on."""
    arms = synthetic_arms()
    fail = _either(isolated_failures(0.03, seed), _timeouts(0.05, seed + 100))
    world = _world(arms, seed=seed, gains=_FAIR_GAINS, fail=fail)
    whole = run_sweep(arms, world, tie_seed=seed)
    n_whole = sum(len(x.results) for x in whole.states())
    rng = random.Random(seed)
    stops = sorted(rng.sample(range(10, n_whole - 10), 3))
    cut = tmp_path / "cut"
    s = new_scheduler(arms, tie_seed=seed, state_dir=cut)
    in_flight = drive(s, world, stop_after=stops[0])
    assert in_flight  # guard: stopped with jobs out
    done = stops[0]
    for n, stop in enumerate(stops[1:], start=1):
        s = Scheduler.load(cut, arm_id_of=sim_arm_id)
        in_flight = drive(s, world, stop_after=stop - done, arrival_seed=seed * 10 + n)
        done = stop
    loaded = _resumed(cut, world, in_flight)

    assert _snapshot_unordered(loaded) == _snapshot_unordered(whole)


# --- decision-log completeness (G3) ------------------------------------------------------------


def _check_log_complete(s: Scheduler) -> None:
    states = s.states()
    labels = {x.arm.label() for x in states}
    stopped = {
        x.arm.label(): x for x in states if x.status in ("pruned", "failed", "halted")
    }
    listed = Counter(a for d in s.decisions() for a in d.stopped)
    # Every stopped arm appears in exactly one decision's `stopped`, and no live arm does.
    assert set(listed) == set(stopped)
    assert all(n == 1 for n in listed.values()), listed.most_common(3)
    for x in states:
        assert (x.stop_reason is None) == (x.arm.label() not in stopped), x
    for d in s.decisions():
        assert set(_labels_in(d)) <= labels  # no record names an unknown arm
        for a in d.stopped:
            assert REASON_OF_STOP[stopped[a].stop_reason] == d.reason  # pyright: ignore[reportArgumentType] # a stopped arm's reason is set
    # Every promotion has one record, and its promoted set is exactly the arms that went up.
    promotions = Counter(
        (d.group, d.rung) for d in s.decisions() if d.kind == "promotion"
    )
    assert all(n == 1 for n in promotions.values()), promotions
    went_up: dict[tuple[str, int], set[str]] = {}
    for x in states:
        if x.arm.method in PROTECTED_METHODS:
            continue
        for rung in range(x.rung):
            if s.rung_results(x.arm, rung):
                group = group_label((x.arm.task, x.arm.task_kw))
                went_up.setdefault((group, rung), set()).add(x.arm.label())
    for d in s.decisions():
        if d.kind == "promotion":
            assert set(d.promoted) == went_up.pop((d.group, d.rung), set()), d
    assert went_up == {}  # no arm went up without a promotion record
    # Every rung on which a non-halted group ran jobs has all its checkpoints recorded.
    checkpoints = set(s.checkpoints())
    halted = set(s.halted_groups())
    seeds = s.config.seeds_per_rung
    for x in states:
        group = (x.arm.task, x.arm.task_kw)
        if group in halted:
            continue
        for rung in range(len(seeds)):
            if s.rung_results(x.arm, rung):
                ks = range(1, seeds[rung] + 1)
                assert all((group, rung, k) in checkpoints for k in ks), (group, rung)


def _results(s: Scheduler) -> list[RunResult]:
    return [r for x in s.states() for r in x.results]


def _retried_ok(s: Scheduler) -> bool:
    """A training failure on some seed, then an ok result on that seed + 1000."""
    failed = {(r.arm_id, r.seed) for r in _results(s) if r.failure_kind == "training"}
    return any(
        r.status == "ok" and (r.arm_id, r.seed - 1000) in failed for r in _results(s)
    )


def _reissued_ok(s: Scheduler) -> bool:
    """A timeout on some seed, then an ok result on the same seed (ruling R-B)."""
    timed_out = {(r.arm_id, r.seed) for r in _results(s) if r.failure_kind == "timeout"}
    return any(
        r.status == "ok" and (r.arm_id, r.seed) in timed_out for r in _results(s)
    )


_FAILURE_MODES = ("none", "isolated", "doomed", "storm", "infra")


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("failures", _FAILURE_MODES)
def test_every_stopped_arm_has_exactly_one_logged_reason(
    failures: str, seed: int
) -> None:
    """G3 over 5 failure modes x 5 pinned seeds (tie seed = noise seed = arrival seed). Each
    mode has a guard that its path was taken in that sweep; the seeds were checked to satisfy
    every guard (seeds 0-9 all do)."""
    arms = synthetic_arms()
    doomed = next(a for a in arms if a.method == "walk")
    fails: dict[str, FailFn] = {
        "none": lambda a, s, n: None,
        "isolated": isolated_failures(0.05, seed),
        "doomed": lambda a, s, n: "training" if a == doomed else None,
        "storm": failure_storm(0.4, seed, arms),
        "infra": _timeouts(0.1, seed),
    }
    world = _world(arms, seed=seed, gains=_ZERO_FIRST, fail=fails[failures])
    s = run_sweep(arms, world, tie_seed=seed, arrival_seed=seed)

    _check_log_complete(s)
    guard = {
        "none": lambda: any(
            d.kind == "prune" for d in s.decisions()
        ),  # a checkpoint pruned
        "isolated": lambda: _retried_ok(s),  # a training failure, then an ok retry
        "doomed": lambda: s.state(doomed).stop_reason == "failure",  # the failure path
        "storm": lambda: any(
            d.kind == "halt" for d in s.decisions()
        ),  # the storm halted
        "infra": lambda: _reissued_ok(s),  # a timeout, then an ok reissue on its seed
    }[failures]
    assert guard()


# --- all-zero rungs, the budget (G4) ------------------------------------------------------------


def test_an_all_zero_first_round_is_all_zero_and_takes_the_no_evidence_rule() -> None:
    arms = synthetic_arms()
    s = run_sweep(arms, _world(arms, seed=3, gains=_ZERO_FIRST), tie_seed=3)
    rung0 = [
        r.auc for x in s.states() for r in s.rung_results(x.arm, 0) if r.status == "ok"
    ]

    assert len(rung0) == 2 * len(arms)  # guard: every arm's two seeds, all ok
    assert all(x == 0.0 for x in rung0)  # guard: the round really is all zero
    (d,) = [d for d in s.decisions() if d.kind == "promotion" and d.rung == 0]
    assert d.reason == "no_evidence"
    assert len(d.promoted) == d.quota == 8  # ceil(24 / 3), and no extension


def test_an_all_zero_first_round_keeps_every_method() -> None:
    arms = synthetic_arms()
    for i in range(30):
        world = World(quality=lambda arm: 0.4, gains=_ZERO_FIRST, noise_seed=i)
        s = run_sweep(arms, world, tie_seed=i, stop_when=_sim_group_past_rung0)
        reached = {
            x.arm.method for x in s.states() if x.rung >= 1 and x.arm.task == SIM_TASK
        }
        assert reached >= set(SIM_METHODS), (i, reached)


def test_an_all_zero_sweep_uses_exactly_the_planned_totals() -> None:
    arms = synthetic_arms()
    planned_jobs, planned_steps = planned_jobs_and_steps(arms)
    # The ladder counts an arm that several winners could add (each dense task's uniform and
    # point) as present with probability 1 - prod(1 - p) (ladder.py `_merge`). At rung 1 the
    # ladder has 72 possible arms (24 rung-0 arms and their 48 p_task variants, each present
    # with 1/3), each winning with 1/3 x 1/3 = 1/9, so each of the 6 dense anchors is present
    # with 1 - (8/9)^72 = 0.99979, not 1. The plan falls short of the sweep's exact count by
    # 6 x 2.07e-4 = 0.0012 arms x 5 seeds = 0.0062 jobs (5.6 steps), so the totals are
    # compared to within one job, and one final-rung job's steps.
    for i in range(10):
        world = World(quality=lambda arm: 0.0, gains=(0.0, 0.0, 0.0), noise_seed=i)
        s = run_sweep(arms, world, tie_seed=i)
        reasons = {d.reason for d in s.decisions() if d.kind == "promotion"}
        assert reasons == {"no_evidence"}  # guard: every cut was a draw
        for d in s.decisions():
            if d.kind == "promotion":
                assert d.quota_base is not None  # a promotion records its quota base
                assert d.quota == math.ceil(d.quota_base / 3) == len(d.promoted)
        jobs, steps = jobs_and_steps(s)
        assert abs(jobs - planned_jobs) < 1 and abs(steps - planned_steps) < BUDGETS[-1]


def test_no_sweep_with_evidence_exceeds_the_planned_totals() -> None:
    """With real scores, pruning and failures only remove jobs: the sweep stays at or under
    the plan (G4 counts jobs without retries or reissues; the ladder never priced them)."""
    arms = synthetic_arms()
    planned_jobs, planned_steps = planned_jobs_and_steps(arms)
    for i in range(5):
        fail = _either(isolated_failures(0.05, i), _timeouts(0.05, i + 50))
        s = run_sweep(
            arms, _world(arms, seed=i, gains=_FAIR_GAINS, fail=fail), tie_seed=i
        )
        # Seed slots run at least once (killed jobs aside), each counted once: G4 counts jobs
        # without retries or reissues.
        slots = {
            (r.arm_id, r.seed % 1000, budget)
            for x in s.states()
            for rung, budget in enumerate(BUDGETS)
            for r in s.rung_results(x.arm, rung)
            if r.failure_kind != "killed"
        }
        assert len(slots) < planned_jobs + 1
        assert sum(b for _, _, b in slots) < planned_steps + BUDGETS[-1]
        assert any(
            d.kind == "prune" for d in s.decisions()
        )  # guard: a prune removed jobs


def test_a_quota_too_small_for_coverage_records_what_it_left_out() -> None:
    """3 methods x 2 arms: quota ceil(6 / 3) = 2 cannot give every method a place. There is no
    extension: 2 are promoted and the method left out is recorded (G4, spec 4.3)."""
    arms = _fixture_module().fixture_arms()
    for i in range(10):
        world = World(quality=lambda arm: 0.4, gains=_ZERO_FIRST, noise_seed=i)
        s = run_sweep(arms, world, tie_seed=i, stop_when=_sim_group_past_rung0)
        (d,) = [d for d in s.decisions() if d.kind == "promotion"]
        method_of = {x.arm.label(): x.arm.method for x in s.states()}
        tied_methods = {method_of[a] for a in d.tied}
        promoted_methods = {method_of[a] for a in d.promoted}
        assert d.reason == "no_evidence" and d.quota == 2 and len(d.promoted) == 2
        assert len(tied_methods) == 3  # guard: three methods competed for two places
        assert set(d.uncovered_methods) == tied_methods - promoted_methods
        assert len(d.uncovered_methods) == 1


# --- fairness simulation (spec 4.10) -----------------------------------------------------------


def _check_position(n: int, gains: tuple[float, float, float]) -> None:
    arms = synthetic_arms()
    forward = _shares(arms, n, gains=gains)
    reverse = _shares(arms[::-1], n, gains=gains)
    for shares, sds, _, _ in (forward, reverse):
        assert max(sds.values()) < _SD_SHARE_MAX  # guard: the arithmetic holds
        assert all(abs(v - 0.25) < 0.10 for v in shares.values()), shares
    # G1 exactly: the same seeds give the same finalists, whatever the list order.
    assert forward[3] == reverse[3]


def test_a_methods_chance_of_the_final_round_does_not_depend_on_its_position() -> None:
    # 150 sweeps per order; X (a sweep's share) has sd <= _SD_SHARE_MAX = 0.21, asserted.
    # SE of the share over 150 sweeps <= 0.21 / sqrt(150) = 0.0171, so 0.10 is 5.8 SE: a fair
    # scheduler fails one of the 8 comparisons with probability under 8 x 1e-8.
    _check_position(150, _FAIR_GAINS)


def test_a_methods_chance_of_the_final_round_does_not_depend_on_its_position_in_a_draw() -> (
    None
):
    # Rung 0 all zero, so its cut is the stratified draw, where a position bias acts directly
    # (a tie-break by list index gives the first-listed method 0.65 of the finalists here).
    # 80 sweeps per order: SE <= 0.21 / sqrt(80) = 0.0235, so 0.10 is 4.3 SE (two-sided
    # p = 2e-5 each, under 2e-4 over the 8 comparisons).
    _check_position(80, _ZERO_FIRST)


def test_renaming_methods_leaves_each_methods_share_of_finalists_unchanged() -> None:
    # Reverse the alphabetical order of the four names; map each finalist back to its original
    # method. The four methods have the same six score settings, so the renamed list is the
    # same set of arms: renaming alone would hand the scheduler the very same sweep. The world
    # therefore follows each arm's original identity (`identity`), so a renamed arm keeps its
    # AUCs and only its name changes (and with it its key, tie priorities and allocation
    # draws). Gains (0.0, 0.6, 1.0): rung 0 is all zero, so its cut is made by the draw, where
    # names could matter. 150 sweeps each: with the two runs taken as independent (they share
    # their worlds, which can only correlate them positively), the difference of two shares
    # has SE <= sqrt(2) x 0.21 / sqrt(150) = 0.0242, so 0.10 is 4.1 SE (two-sided p = 4e-5
    # each, under 2e-4 over the 4 methods).
    rename = {
        "ball": "walk",
        "buffer_scored": "genetic",
        "genetic": "buffer_scored",
        "walk": "ball",
    }  # its own inverse

    def original(arm: Arm) -> str:
        return arm_key(replace(arm, method=rename.get(arm.method, arm.method)))

    a, sds_a, ties_a, out_a = _shares(synthetic_arms(), 150, gains=_ZERO_FIRST)
    b, sds_b, ties_b, out_b = _shares(
        synthetic_arms(rename=rename),
        150,
        gains=_ZERO_FIRST,
        back=lambda m: rename[m],
        identity=original,
    )
    assert ties_a >= 150 and ties_b >= 150  # guard: every sweep had a tied cut (rung 0)
    assert max([*sds_a.values(), *sds_b.values()]) < _SD_SHARE_MAX  # guard: as computed
    assert (
        sum(x != y for x, y in zip(out_a, out_b, strict=True)) > 75
    )  # guard: new draws
    assert all(abs(a[m] - b[m]) < 0.10 for m in SIM_METHODS), (a, b)


def test_the_best_arm_reaches_the_final_round_most_of_the_time() -> None:
    # Spec 4.10: at least 85%. If the true rate is the throwaway simulation's 94%, the SE over
    # 200 sweeps is sqrt(0.94 x 0.06 / 200) = 0.0168, and 0.85 is 5.4 SE below it.
    arms = synthetic_arms()
    reached = 0
    for i in range(200):
        quality, best = qualities(arms, seed=i)
        world = World(quality=quality, gains=_FAIR_GAINS, noise_seed=5000 + i)
        s = run_sweep(arms, world, tie_seed=i, stop_when=_sim_group_final)
        reached += s.state(best).status == "final"
    assert reached / 200 >= 0.85, reached
