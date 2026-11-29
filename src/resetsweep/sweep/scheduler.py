"""Successive-rung scheduler with resume (spec section 7, Task 22 controller rulings; audit
fixes spec 4.2-4.9).

The scheduler is a state machine over arms. Each arm has a current rung, a status and, once
stopped, exactly one `stop_reason` (`decisions.StopReason`):

    active    live; entered its rung without a promotion (rung-0 arms, rung-1 expansions)
    promoted  live; promoted into its current rung (below the final rung)
    final     live; on the final rung
    pruned    stopped: not promoted out of its rung (`cut_evidence`, `cut_tie_draw`,
              `cut_no_evidence`), or UCB fell below the group leader's LCB (`dominated`)
    failed    stopped: one seed failed on every allowed attempt (`failure`)
    halted    stopped: its group halted (`halted`; set from task 5 on)

Decisions (all binding rulings unless marked "ours"):

- Config. Every setting is in one frozen `SchedulerConfig`, checked on construction and saved
  in the state: rung budgets, `seeds_per_rung` (default (2, 3, 5): at least 2 seeds on every
  rung that is cut, at most 100, at most 10 rungs), eta, beta, the pruning prior, `tie_tol`,
  `tie_share`, the storm thresholds and the required `tie_seed`.

- Groups. Ranking, promotion, pruning and normalisation happen per group
  ``(arm.task, arm.task_kw)``: a task variant such as ``maze[lanes=5]`` is its own group, with
  its own `uniform` and `point` anchors (added by `arm_space("rung1_expand")`).
- Arm ids. `RunResult.arm_id` is `RunSpec.arm_id()`, which hashes `step_budget`, so one arm
  has a different id on every rung. The scheduler takes `arm_id_of(arm, step_budget) -> str`
  and keeps the map arm_id -> (arm, rung). Task 23 passes
  ``lambda arm, b: spec_for(arm, seed=0, step_budget=b, defaults=d).arm_id()`` (seed is not
  hashed). The ids are stored in `scheduler.json`; `load` recomputes them and refuses to
  resume if any differ (a changed RunSpec default would orphan every result).
- Seeds. Rung r runs seeds ``0 .. seeds_per_rung[r] - 1``. Attempt j of seed s uses seed
  ``s + j * RETRY_SEED_OFFSET``. Ordinary arms get 1 retry, protected arms 3, each with a fresh
  seed. When the last allowed attempt fails the arm is `failed`: excluded from ranking,
  promotion and job selection. Results at a rung count only toward that rung.
- sd floor (temporary, pre-flight ruling F1). The sd floor left the config (spec 4.4 item
  3), but the job order and the per-result pruning below still use one, the constant
  ``_LEGACY_SD_FLOOR = 0.05``, until tasks 5 and 6 replace them with pruning at checkpoints on
  a shrinkage interval and an allocation that reads no AUC. Promotion never reads it.
- Order (until task 6). Pending rung-0 jobs are always issued first, in arm order, so rung 0
  runs every seed of every arm before any UCB choice; the order of jobs decides nothing. After that, jobs on rung >= 1 are picked one at a time by
  (rung ascending, batch UCB descending, jobs in flight ascending, arm order); lower rungs
  first is ours (they gate promotions; UCB is not comparable across step budgets). The batch
  UCB counts the arm's jobs in flight, including those picked earlier in the same call, as
  virtual observations in n but not in the mean, so one arm's uncertainty bonus is not spent
  several times in one batch. Pruning uses the plain bounds (ok results only).
- UCB at rung >= 1: mean = IQM of ok AUCs at the arm's current rung; sd = sample std
  (ddof 1) for n >= 2, else the group's spread at the rung (sample std of the per-arm means of
  the group's non-failed arms at that rung; 1.0, the AUC range, if fewer than 2 have results).
  An arm with no result yet (n = 0, e.g. a rung-1 expansion) has UCB +inf and LCB -inf: it is
  explored first and can be neither pruned nor the leader until it has a result.
- Rung 0: pruning starts at rung 1; rung 0 is decided by its promotion alone.
- Promotion out of rung r for a group happens once the rung is finished for that group (no job
  running at that rung, no live arm with a pending seed). Out of rung >= 1 it also waits until
  every group with rung-0 arms has promoted out of rung 0, because rung-1 expansions keep
  adding dense-task and variant arms until then. Trade-off (accepted): a fast group idles at
  the end of rung 1 until the slowest group finishes rung 0.
- Promotion (spec 4.3) is `selection.select` at every rung. The candidates are the group's
  live non-protected arms at the rung, each scored by the mean of its ok AUCs there
  (`selection.mean_score`, by base seed ``seed % 1000``), with key `arm_key(arm)` (the arm's
  canonical JSON), its method and its `score_family`. The quota is ``ceil(n / eta)``, where n
  counts every non-protected arm of the group that entered the rung, whatever happened to it
  since (pruned and failed ones included, R8). The tie priorities come from
  ``decision_id = (group_label(group), rung)`` and `tie_seed`, one per arm, so no arm index,
  list position, name order or arrival order enters a promotion (G1). Cut arms are `pruned`
  with the stop reason of the selection's reason; a group with no arm on the rung closes
  without a record. Ready groups close in `group_label` order, so the decision log and the
  order in which expansions are added do not follow the arm list either.
- Decision log (spec 4.8). Every promotion appends one `decisions.Decision` (reason, quota and
  its base, every candidate's score, ok seeds and seed failures, the tied, promoted and stopped
  sets, the methods and score families coverage left out, `tie_seed`, the result count). Arms
  are named by `Arm.label()`: the selection works on keys and `_promote` maps them. Prune,
  failure and halt records come with tasks 5-7.
- Protected arms (`uniform`, `point`) are never pruned and are promoted to every rung outside
  the quota, so the normalisation anchor reaches the final rung with the same seed count.
- Anchorless groups: a group that has been promoted to its final rung but has no live
  (non-failed) `uniform` arm there, the arm `normalise` maps to 0, is listed by
  `anchorless_groups()`. The report ranks it by raw AUC within the task and leaves it out
  of the overall normalised IQM.
- rung1_expand: promotion out of rung 0 calls ``arm_space("rung1_expand", survivors=winners)``
  (the quota winners; protected arms are not survivors) and adds every arm the scheduler does
  not already have at rung 1 with status `active`.
- final_expand (spec 5.4, final-review ruling C2a): promotion into the final rung calls
  ``arm_space("final_expand", survivors=winners)`` and adds every arm the scheduler does not
  already have (inverted controls, dense-task copies and their anchors) directly at the final
  rung with status `final`. A dense group therefore has no arm below the final rung; its
  (group, final - 1) promotion closes empty once rung 0 is done, so `anchorless_groups` sees it.
- Done: nothing running, no promotion ready and no job left. Equal compute (spec section 6)
  outranks the early stop of section 7.6: leader separation may only be checked once every
  live arm at a group's final rung has all its final-rung seeds. At that point the group has
  no job left, so the separation stop can never end the sweep earlier than exhaustion does,
  and it is not coded separately.
- Liveness. `is_live(job)` is False once the job's arm is pruned, failed or has moved rung,
  so Task 23 can stop paying for it. A result that still arrives is recorded.
- Duplicates. A result whose (arm_id, seed) is already recorded is ignored (debug log) if it
  is identical (NaN-aware) and raises `ConflictingResultError` otherwise; a late result from
  a worker that outlived a restart is harmless.
- State (version 3): `results.jsonl` is append-only, one RunResult per line (NaN written as
  null), and is the only copy of the results. `scheduler.json` holds everything else (the
  config with its tie seed, arms, rungs, statuses and stop reasons, arm ids, jobs in flight,
  promotions done, the decision log, and how many results.jsonl lines it reflects); it is
  rewritten atomically (temp file, fsync, `os.replace`) after every change,
  so its size does not grow with the results. A result is appended before the state is
  saved; `load` applies any logged result the snapshot missed (a crash between the two
  writes), then hands the in-flight jobs back first from `next_jobs`. A last line that does
  not parse and is beyond what the state applied is a torn append: it is truncated with a
  warning and its job is resubmitted; any other bad line raises. A row whose fields are not
  those of the current `RunResult` (an older or a newer run result version) raises
  `StaleResultError`, wherever it is, and is never truncated. After each `os.replace`
  the directory is fsynced so the rename itself survives a power loss. Every write goes
  through `_write`, which returns at once for `state_dir=None`: an in-memory scheduler, for
  simulations and property tests, writes nothing. `load` refuses a state of any version but 3,
  naming the version it found: an older state belongs to a finished sweep and is never read as
  a new one. A resumed scheduler keeps the saved tie seed and decision log, so it never draws a
  decision again; `sweep-run` refuses a changed `SWEEP_TIE_SEED` (G2).
- Bounds. `promotions` runs at most `_MAX_PROMOTION_PASSES` (1000) passes and raises
  `RuntimeError` beyond that; each pass closes at least one (group, rung) and a sweep has a
  few dozen groups times 2 promotable rungs. A batch picks at most `k` jobs. Every other loop
  runs over a finite collection.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import logging
import math
import os
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np

from resetsweep.ppo.update import PPOConfig
from resetsweep.sweep.arms import SPARSE_TASKS, Arm, Kw, arm_space, group_label
from resetsweep.sweep.decisions import (
    CandidateRecord,
    Decision,
    StopReason,
    decision_from_json,
    decision_to_json,
)
from resetsweep.sweep.selection import Candidate, Reason, Selection, mean_score, select
from resetsweep.sweep.stats import iqm
from resetsweep.train import RunResult, RunSpec

_log = logging.getLogger(__name__)

Status = Literal["active", "promoted", "pruned", "final", "failed", "halted"]
ArmIdOf = Callable[[Arm, int], str]
GroupKey = tuple[str, Kw]  # (task, task_kw)

LIVE_STATUSES: Final = frozenset({"active", "promoted", "final"})
PROTECTED_METHODS: Final = frozenset({"uniform", "point"})
ANCHOR_METHOD: Final = "uniform"  # `normalise` maps it to 0
RETRY_SEED_OFFSET: Final = 1000
RETRIES: Final = 1
PROTECTED_RETRIES: Final = 3
STATE_FILE: Final = "scheduler.json"
RESULTS_FILE: Final = "results.jsonl"
_STATE_VERSION: Final = 3
_NO_RESULTS_SD: Final = 1.0  # the AUC range
# Temporary (pre-flight ruling F1): the sd floor left the config in task 4, but the UCB batch
# and the per-result pruning still read it until tasks 5 and 6 replace them.
_LEGACY_SD_FLOOR: Final = 0.05
_MAX_RUNGS: Final = 10
_MAX_SEEDS_PER_RUNG: Final = 100
# The stop reason of an arm cut at a promotion, by the selection's reason (G3).
_CUT_REASON: Final[dict[Reason, StopReason]] = {
    "evidence": "cut_evidence",
    "tie_draw": "cut_tie_draw",
    "no_evidence": "cut_no_evidence",
}
# Each pass closes at least one (group, rung); there are a few dozen groups and 3 rungs.
_MAX_PROMOTION_PASSES: Final = 1000
# Floats a failed result holds as NaN; JSON has none, so they are written as null.
_FLOAT_RESULT_FIELDS: Final = (
    "auc",
    "final_success",
    "success_at_start",
    "best_success",
    "wall_s",
)
_RESULT_FIELDS: Final = frozenset(f.name for f in dataclasses.fields(RunResult))


class StaleResultError(ValueError):
    """A results.jsonl row whose fields are not those of the current `RunResult` (older or
    newer)."""


class ConflictingResultError(ValueError):
    """A second, different result for an (arm_id, seed) that already has one."""


@dataclass(frozen=True)
class Job:
    arm: Arm
    seed: int
    rung: int
    step_budget: int


@dataclass
class ArmState:
    arm: Arm
    rung: int
    results: list[RunResult]
    status: Status
    stop_reason: StopReason | None = None  # set exactly when the arm is stopped


@dataclass(frozen=True, kw_only=True)
class SchedulerConfig:
    """Every scheduler setting (spec 4.2), checked on construction; saved in the state."""

    rung_budgets: tuple[int, ...]
    seeds_per_rung: tuple[int, ...] = (2, 3, 5)
    eta: int = 3
    beta: float = 2.0
    prior_sd: float = 0.20
    prior_dof: float = 2.0
    min_seeds_prune: int = 2
    tie_tol: float = 0.005
    tie_share: float = 0.5
    storm_share: float = 0.25
    storm_min_failures: int = 3
    storm_min_results: int = 8
    tie_seed: int  # required: the seed of every tie priority (spec 4.3)

    def __post_init__(self) -> None:
        _check_config(self)


@dataclass(frozen=True, kw_only=True)
class RunDefaults:
    """The RunSpec fields that are the same for every job of a sweep."""

    num_envs: int
    rollout_len: int
    ppo: PPOConfig
    eval_every_steps: int
    eval_n: int = 512
    eval_seed: int = 12345
    device: str


def spec_for(
    arm: Arm, *, seed: int, step_budget: int, defaults: RunDefaults
) -> RunSpec:
    """The RunSpec of one job. Its `arm_id()` hashes everything except seed and device."""
    return RunSpec(
        task=arm.task,
        task_kw=arm.task_kwargs(),
        method=arm.method,
        method_kw=arm.method_kwargs(),
        score=arm.score,
        score_kw=arm.score_kwargs(),
        seed=seed,
        step_budget=step_budget,
        num_envs=defaults.num_envs,
        rollout_len=defaults.rollout_len,
        ppo=defaults.ppo,
        eval_every_steps=defaults.eval_every_steps,
        eval_n=defaults.eval_n,
        eval_seed=defaults.eval_seed,
        device=defaults.device,
    )


def group_of(arm: Arm) -> GroupKey:
    return (arm.task, arm.task_kw)


def arm_key(arm: Arm) -> str:
    """The arm's canonical JSON: the selection's `Candidate.key` and its tie-priority identity."""
    return json.dumps(_arm_to_json(arm), sort_keys=True, separators=(",", ":"))


def score_family(arm: Arm) -> str:
    """The arm's score family for stratified coverage (spec 4.3): `arm.score`, or "none"."""
    return arm.score or "none"


def ucb_bounds(
    values: Sequence[float],
    *,
    spread_sd: float,
    beta: float,
    n_virtual: int = 0,
    sd_floor: float = 0.0,
) -> tuple[float, float]:
    """(LCB, UCB) = IQM -/+ beta * sd / sqrt(n + n_virtual); sd is the sample std of `values`
    for n >= 2, else `spread_sd`, and never below `sd_floor`. `n_virtual` (jobs in flight) narrows the interval without
    moving the mean. No values gives (-inf, inf)."""
    if not (math.isfinite(spread_sd) and spread_sd >= 0.0):
        raise ValueError(f"spread_sd must be finite and >= 0, got {spread_sd}")
    if not (math.isfinite(beta) and beta >= 0.0):
        raise ValueError(f"beta must be finite and >= 0, got {beta}")
    if n_virtual < 0:
        raise ValueError(f"n_virtual must be >= 0, got {n_virtual}")
    _check_sd_floor(sd_floor)
    if not values:
        return -math.inf, math.inf
    mean, sd = _mean_sd(values, spread_sd=spread_sd, sd_floor=sd_floor)
    half = beta * sd / math.sqrt(len(values) + n_virtual)
    return mean - half, mean + half


def _mean_sd(
    values: Sequence[float], *, spread_sd: float, sd_floor: float
) -> tuple[float, float]:
    """IQM and the sd `ucb_bounds` uses; `values` must be non-empty."""
    arr = np.asarray(values, dtype=float)
    mean = iqm(arr)  # raises on empty or non-finite values
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else spread_sd
    return mean, max(sd, sd_floor)


def _check_sd_floor(sd_floor: float) -> None:
    if not (math.isfinite(sd_floor) and sd_floor >= 0.0):
        raise ValueError(f"sd_floor must be finite and >= 0, got {sd_floor}")


def _is_int(x: object) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _positive_finite(x: float) -> bool:
    return math.isfinite(x) and x > 0


def _check_config(c: SchedulerConfig) -> None:
    budgets, seeds = c.rung_budgets, c.seeds_per_rung
    if not (isinstance(budgets, tuple) and isinstance(seeds, tuple)):
        raise TypeError(
            f"rung_budgets and seeds_per_rung must be tuples, got {budgets!r}, {seeds!r}"
        )
    if len(budgets) < 2:
        raise ValueError(f"need at least 2 rungs, got rung_budgets={budgets}")
    if len(budgets) > _MAX_RUNGS:
        raise ValueError(f"at most {_MAX_RUNGS} rungs, got {len(budgets)}")
    if len(seeds) != len(budgets):
        raise ValueError(
            f"need one seed count per rung: seeds_per_rung={seeds}, rung_budgets={budgets}"
        )
    if not all(_is_int(b) and b > 0 for b in budgets):
        raise ValueError(f"rung budgets must be positive ints, got {budgets}")
    if any(a >= b for a, b in itertools.pairwise(budgets)):
        raise ValueError(f"rung budgets must be strictly increasing, got {budgets}")
    # A rung that is cut needs 2 seeds on each side (spec 4.4); the last rung is never cut.
    floors = [2] * (len(seeds) - 1) + [1]
    if not all(
        _is_int(n) and lo <= n <= _MAX_SEEDS_PER_RUNG
        for n, lo in zip(seeds, floors, strict=True)
    ):
        raise ValueError(
            f"seeds per rung must be 2..{_MAX_SEEDS_PER_RUNG} on every rung but the last "
            f"and 1..{_MAX_SEEDS_PER_RUNG} on the last, got {seeds}"
        )
    if not (_is_int(c.eta) and c.eta >= 2):
        raise ValueError(f"eta must be an int >= 2, got {c.eta!r}")
    if not (math.isfinite(c.beta) and c.beta >= 0.0):
        raise ValueError(f"beta must be finite and >= 0, got {c.beta}")
    if not _positive_finite(c.prior_sd):
        raise ValueError(f"prior_sd must be finite and > 0, got {c.prior_sd}")
    if not _positive_finite(c.prior_dof):
        raise ValueError(f"prior_dof must be finite and > 0, got {c.prior_dof}")
    if not (_is_int(c.min_seeds_prune) and c.min_seeds_prune >= 2):
        raise ValueError(
            f"min_seeds_prune must be an int >= 2, got {c.min_seeds_prune!r}"
        )
    if not _positive_finite(c.tie_tol):
        raise ValueError(f"tie_tol must be finite and > 0, got {c.tie_tol}")
    if not (0.0 < c.tie_share <= 1.0):
        raise ValueError(f"tie_share must be in (0, 1], got {c.tie_share}")
    if not (0.0 < c.storm_share <= 1.0):
        raise ValueError(f"storm_share must be in (0, 1], got {c.storm_share}")
    for name in ("storm_min_failures", "storm_min_results"):
        value = getattr(c, name)
        if not (_is_int(value) and value >= 1):
            raise ValueError(f"{name} must be an int >= 1, got {value!r}")
    if not (_is_int(c.tie_seed) and c.tie_seed >= 0):
        raise ValueError(f"tie_seed must be a non-negative int, got {c.tie_seed!r}")


def _max_retries(arm: Arm) -> int:
    return PROTECTED_RETRIES if arm.method in PROTECTED_METHODS else RETRIES


class Scheduler:
    """See the module docstring for the rules. With a `state_dir`, writes
    `state_dir/scheduler.json` and `state_dir/results.jsonl` and refuses a `state_dir` that
    already holds a sweep (use `load`); with `state_dir=None` it keeps everything in memory."""

    def __init__(
        self,
        *,
        arms: list[Arm],
        config: SchedulerConfig,
        state_dir: Path | None,
        arm_id_of: ArmIdOf,
    ) -> None:
        self._configure(config, state_dir, arm_id_of)
        if not arms:
            raise ValueError("arms is empty")
        if len(set(arms)) != len(arms):
            raise ValueError("duplicate arms")
        for arm in arms:
            if arm.task not in SPARSE_TASKS or arm.task_kw:
                raise ValueError(
                    f"{arm.label()} is not a rung-0 arm (sparse task, no task_kw)"
                )
        if state_dir is not None:
            for name in (STATE_FILE, RESULTS_FILE):
                if (state_dir / name).exists():
                    raise FileExistsError(
                        f"{state_dir / name} exists; resume with Scheduler.load({state_dir!s})"
                    )
            state_dir.mkdir(parents=True, exist_ok=True)
        self._rung0_groups = tuple(dict.fromkeys(group_of(a) for a in arms))
        for arm in arms:
            self._add_arm(arm, rung=0, status="active")
        self.save()

    def _configure(
        self, config: SchedulerConfig, state_dir: Path | None, arm_id_of: ArmIdOf
    ) -> None:
        self._config = config
        self._budgets = config.rung_budgets
        self._seeds = config.seeds_per_rung
        self._dir = state_dir
        self._arm_id_of = arm_id_of
        self._last_rung = len(self._budgets) - 1
        self._rung0_groups: tuple[GroupKey, ...] = ()
        self._states: list[ArmState] = []
        self._index: dict[Arm, int] = {}
        self._ids: dict[str, tuple[int, int]] = {}  # arm_id -> (arm index, rung)
        self._id_at: dict[tuple[int, int], str] = {}
        self._running: dict[tuple[str, int], Job] = {}  # (arm_id, seed) -> job
        self._resubmit: list[Job] = []
        self._promoted_out: set[tuple[GroupKey, int]] = set()
        self._decisions: list[Decision] = []
        self._n_results = 0  # lines of results.jsonl reflected in this state

    # --- public interface ----------------------------------------------------------------------

    def next_jobs(self, k: int, *, max_rung: int | None = None) -> list[Job]:
        """Up to `k` new jobs: resubmitted in-flight jobs first, then rung 0 in arm order, then
        batch-UCB picks. Never a job already running or done, past the final rung's seed count,
        or for an arm that is not live. With `max_rung`, never a job above that rung (smoke
        mode runs rung 0 only). Runs `promotions()` first."""
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        if max_rung is not None and max_rung < 0:
            raise ValueError(f"max_rung must be >= 0, got {max_rung}")
        self.promotions()
        jobs: list[Job] = []
        resubmit, self._resubmit = self._resubmit, []
        for job in resubmit:
            i = self._index[job.arm]
            ok = self._is_live(i) and self._states[i].rung == job.rung
            if not (ok and job.seed in self._pending_seeds(i)):
                continue  # pruned, failed or promoted since: drop it
            if len(jobs) < k and (max_rung is None or job.rung <= max_rung):
                jobs.append(self._issue(i, job.seed))
            else:
                self._resubmit.append(job)  # keeps its priority for the next call
        for i in [i for i in self._live() if self._states[i].rung == 0]:
            for seed in self._pending_seeds(i)[: k - len(jobs)]:
                jobs.append(self._issue(i, seed))
        if len(jobs) < k and (max_rung is None or max_rung >= 1):
            jobs += self._ucb_batch(k - len(jobs), max_rung=max_rung)
        if jobs:
            self.save()
        assert len(jobs) <= k, (len(jobs), k)
        return jobs

    def report(self, result: RunResult) -> None:
        """Record the result of a running job, append it to results.jsonl, save state."""
        key = (result.arm_id, result.seed)
        job = self._running.pop(key, None)
        if job is None:
            self._check_duplicate(result)
            _log.debug("ignoring duplicate result %s", key)
            return
        if result.status == "ok" and not math.isfinite(result.auc):
            self._running[key] = job
            raise ValueError(f"ok result {key} has non-finite auc {result.auc}")
        self._append_result(result)
        self._apply(job, result)
        self.save()

    def _check_duplicate(self, result: RunResult) -> None:
        """Return if `result` is identical to the recorded one; raise otherwise."""
        key = (result.arm_id, result.seed)
        where = self._ids.get(result.arm_id)
        recorded = [
            r
            for r in (self._states[where[0]].results if where else [])
            if (r.arm_id, r.seed) == key
        ]
        if not recorded:
            raise ValueError(f"result {key} matches no running job")
        assert len(recorded) == 1, key
        if _result_to_json(recorded[0]) != _result_to_json(result):
            raise ConflictingResultError(
                f"result {key} differs from the recorded one: {recorded[0]} vs {result}"
            )

    def promotions(self) -> None:
        """Promote every group whose current rung has finished; idempotent."""
        changed = False
        for _ in range(_MAX_PROMOTION_PASSES):
            ready = self._ready_promotions()
            if not ready:
                break
            for group, rung in ready:
                self._promote(group, rung)
            changed = True
        else:
            raise RuntimeError(
                f"promotions did not settle in {_MAX_PROMOTION_PASSES} passes"
            )
        if changed:
            self.save()

    def done(self) -> bool:
        """Nothing running, no promotion ready, no job left (see the module docstring)."""
        if self._running:
            return False
        return not self._ready_promotions() and not any(
            self._pending_seeds(i) for i in self._live()
        )

    def anchorless_groups(self) -> list[GroupKey]:
        """Groups promoted to their final rung without a live `uniform` arm there."""
        out: list[GroupKey] = []
        for group in self._groups():
            if (group, self._last_rung - 1) not in self._promoted_out:
                continue
            anchors = [
                i
                for i in self._live()
                if group_of(self._states[i].arm) == group
                and self._states[i].arm.method == ANCHOR_METHOD
                and self._states[i].rung == self._last_rung
            ]
            if not anchors:
                out.append(group)
        return out

    def is_live(self, job: Job) -> bool:
        """False once `job`'s arm is pruned, failed or on another rung: the job can be killed."""
        i = self._index.get(job.arm)
        if i is None:
            raise ValueError(f"unknown arm {job.arm.label()}")
        return self._is_live(i) and self._states[i].rung == job.rung

    def state(self, arm: Arm) -> ArmState:
        st = self._states[self._index[arm]]
        return replace(st, results=list(st.results))

    def states(self) -> tuple[ArmState, ...]:
        return tuple(replace(st, results=list(st.results)) for st in self._states)

    @property
    def rung_budgets(self) -> tuple[int, ...]:
        return self._budgets

    @property
    def config(self) -> SchedulerConfig:
        return self._config

    def decisions(self) -> tuple[Decision, ...]:
        """The decision log, oldest first (spec 4.8)."""
        return tuple(self._decisions)

    def rung_results(self, arm: Arm, rung: int) -> list[RunResult]:
        """Results `arm` got at `rung` (ok and failed); empty if it never reached it."""
        if not 0 <= rung <= self._last_rung:
            raise ValueError(f"rung {rung} out of range 0..{self._last_rung}")
        return list(self._rung_results(self._index[arm], rung))

    def bounds(self, arm: Arm) -> tuple[float, float] | None:
        """(LCB, UCB) the scheduler uses for `arm` on its current rung (+-inf without results);
        None at rung 0, where arms are ranked by mean AUC alone, and for a stopped arm."""
        i = self._index[arm]
        if self._states[i].rung == 0 or not self._is_live(i):
            return None
        return self._bounds([i])[i]

    # --- arms, ids, slots ----------------------------------------------------------------------

    def _add_arm(self, arm: Arm, *, rung: int, status: Status) -> None:
        assert arm not in self._index, arm.label()
        self._index[arm] = len(self._states)
        self._states.append(ArmState(arm=arm, rung=rung, results=[], status=status))
        self._register_id(self._index[arm], rung)

    def _register_id(self, i: int, rung: int) -> None:
        arm_id = self._arm_id_of(self._states[i].arm, self._budgets[rung])
        other = self._ids.get(arm_id)
        if other is not None and other != (i, rung):
            a, b = self._states[other[0]].arm.label(), self._states[i].arm.label()
            raise ValueError(
                f"arm_id {arm_id} maps both {a}@rung{other[1]} and {b}@rung{rung}"
            )
        self._ids[arm_id] = (i, rung)
        self._id_at[(i, rung)] = arm_id

    def _is_live(self, i: int) -> bool:
        return self._states[i].status in LIVE_STATUSES

    def _live(self) -> list[int]:
        return [i for i in range(len(self._states)) if self._is_live(i)]

    def _in(self, i: int, group: GroupKey, rung: int) -> bool:
        st = self._states[i]
        return group_of(st.arm) == group and st.rung == rung

    def _rung_results(self, i: int, rung: int) -> list[RunResult]:
        arm_id = self._id_at.get((i, rung))
        return [r for r in self._states[i].results if r.arm_id == arm_id]

    def _ok_aucs(self, i: int) -> list[float]:
        st = self._states[i]
        return [r.auc for r in self._rung_results(i, st.rung) if r.status == "ok"]

    def _pending_seeds(self, i: int) -> list[int]:
        """Seeds of arm `i` at its current rung that may be issued now (retries included)."""
        st = self._states[i]
        arm_id = self._id_at[(i, st.rung)]
        got = {r.seed: r.status for r in self._rung_results(i, st.rung)}
        running = {seed for (aid, seed) in self._running if aid == arm_id}
        attempts = range(_max_retries(st.arm) + 1)
        out: list[int] = []
        for seed in range(self._seeds[st.rung]):
            tries = [seed + j * RETRY_SEED_OFFSET for j in attempts]
            if any(t in running for t in tries) or any(
                got.get(t) == "ok" for t in tries
            ):
                continue
            untried = [t for t in tries if t not in got]  # every earlier attempt failed
            if untried:
                out.append(untried[0])
        return out

    def _issue(self, i: int, seed: int) -> Job:
        st = self._states[i]
        assert self._is_live(i), st.arm.label()
        job = Job(
            arm=st.arm, seed=seed, rung=st.rung, step_budget=self._budgets[st.rung]
        )
        key = (self._id_at[(i, st.rung)], seed)
        assert key not in self._running, key
        self._running[key] = job
        return job

    # --- UCB -----------------------------------------------------------------------------------

    def _spread(self, group: GroupKey, rung: int) -> float:
        means = [
            iqm(np.asarray(aucs))
            for i in range(len(self._states))
            if self._in(i, group, rung) and self._states[i].status != "failed"
            if (aucs := self._ok_aucs(i))
        ]
        return float(np.std(means, ddof=1)) if len(means) >= 2 else _NO_RESULTS_SD

    def _spreads(self, indices: Iterable[int]) -> dict[int, float]:
        cache: dict[tuple[GroupKey, int], float] = {}
        out: dict[int, float] = {}
        for i in indices:
            st = self._states[i]
            assert st.rung >= 1, "UCB is not used at rung 0"
            key = (group_of(st.arm), st.rung)
            if key not in cache:
                cache[key] = self._spread(*key)
            out[i] = cache[key]
        return out

    def _bounds(self, indices: Iterable[int]) -> dict[int, tuple[float, float]]:
        spreads = self._spreads(indices)
        return {
            i: ucb_bounds(
                self._ok_aucs(i),
                spread_sd=sd,
                beta=self._config.beta,
                sd_floor=_LEGACY_SD_FLOOR,
            )
            for i, sd in spreads.items()
        }

    def _ucb_batch(self, k: int, *, max_rung: int | None = None) -> list[Job]:
        top = self._last_rung if max_rung is None else max_rung
        pending = {
            i: seeds
            for i in self._live()
            if 1 <= self._states[i].rung <= top
            if (seeds := self._pending_seeds(i))
        }
        spreads = self._spreads(pending)
        n_ok = {i: len(self._ok_aucs(i)) for i in pending}
        mean_sd = {
            i: _mean_sd(
                self._ok_aucs(i), spread_sd=spreads[i], sd_floor=_LEGACY_SD_FLOOR
            )
            for i in pending
            if n_ok[i]
        }
        in_flight: Counter[int] = Counter()
        for aid, _ in self._running:
            i, rung = self._ids[aid]
            if i in pending and rung == self._states[i].rung:
                in_flight[i] += 1

        def priority(i: int) -> tuple[int, float, int, int]:
            # Same UCB as ucb_bounds(..., n_virtual=in_flight[i]), with the IQM computed once.
            ucb = math.inf
            if n_ok[i]:
                mean, sd = mean_sd[i]
                ucb = mean + self._config.beta * sd / math.sqrt(n_ok[i] + in_flight[i])
            return (self._states[i].rung, -ucb, in_flight[i], i)

        jobs: list[Job] = []
        for _ in range(k):
            available = [i for i, seeds in pending.items() if seeds]
            if not available:
                break
            i = min(available, key=priority)
            jobs.append(self._issue(i, pending[i].pop(0)))
            in_flight[i] += 1
        return jobs

    # --- results, pruning, promotion -----------------------------------------------------------

    def _apply(self, job: Job, result: RunResult) -> None:
        i = self._index[job.arm]
        st = self._states[i]
        st.results.append(result)
        last_attempt = job.seed // RETRY_SEED_OFFSET >= _max_retries(st.arm)
        if result.status == "failed" and last_attempt and self._is_live(i):
            st.status, st.stop_reason = "failed", "failure"
        if job.rung >= 1 and st.rung == job.rung:
            self._prune(group_of(st.arm), job.rung)

    def _prune(self, group: GroupKey, rung: int) -> None:
        live = [i for i in self._live() if self._in(i, group, rung)]
        bounds = self._bounds(live)
        leader_lcb = max((lcb for lcb, _ in bounds.values()), default=-math.inf)
        if not math.isfinite(leader_lcb):
            return
        for i in live:
            protected = self._states[i].arm.method in PROTECTED_METHODS
            if not protected and bounds[i][1] < leader_lcb:
                self._states[i].status = "pruned"
                self._states[i].stop_reason = "dominated"

    def _groups(self) -> list[GroupKey]:
        return list(dict.fromkeys(group_of(st.arm) for st in self._states))

    def _rung_finished(self, group: GroupKey, rung: int) -> bool:
        if any(
            group_of(j.arm) == group and j.rung == rung for j in self._running.values()
        ):
            return False
        return not any(
            self._pending_seeds(i) for i in self._live() if self._in(i, group, rung)
        )

    def _ready_promotions(self) -> list[tuple[GroupKey, int]]:
        rung0_done = all((g, 0) in self._promoted_out for g in self._rung0_groups)
        ready: list[tuple[GroupKey, int]] = []
        # Groups close in label order, not in the order their arms were added: the decision
        # log, and the order in which expansions are added, then do not follow the arm list.
        for group in sorted(self._groups(), key=group_label):
            for rung in range(self._last_rung):
                if (group, rung) in self._promoted_out:
                    continue
                if rung == 0 and group not in self._rung0_groups:
                    continue
                if (rung == 0 or rung0_done) and self._rung_finished(group, rung):
                    ready.append((group, rung))
                break
        return ready

    def _promote(self, group: GroupKey, rung: int) -> None:
        """Close (group, rung): `select` picks the winners among the live non-protected arms
        with an ok seed, the rest are cut, and one promotion decision is logged (spec 4.3)."""
        members = [i for i in range(len(self._states)) if self._in(i, group, rung)]
        protected = [
            i
            for i in members
            if self._is_live(i) and self._states[i].arm.method in PROTECTED_METHODS
        ]
        # Every non-protected arm that entered the rung, whatever happened to it since (R8).
        entered = [
            i
            for i in range(len(self._states))
            if (i, rung) in self._id_at
            and group_of(self._states[i].arm) == group
            and self._states[i].arm.method not in PROTECTED_METHODS
        ]
        live = [i for i in entered if self._is_live(i) and self._in(i, group, rung)]
        by_key = {arm_key(self._states[i].arm): i for i in live}
        candidates = [self._candidate(i, rung) for i in live]
        quota = math.ceil(len(entered) / self._config.eta)
        selection = select(
            candidates,
            quota=quota,
            tie_tol=self._config.tie_tol,
            tie_share=self._config.tie_share,
            tie_seed=self._config.tie_seed,
            decision_id=(group_label(group), rung),
        )
        winners = [by_key[k] for k in selection.promoted]
        for k in selection.cut:
            st = self._states[by_key[k]]
            st.status, st.stop_reason = "pruned", _CUT_REASON[selection.reason]
        if entered or protected:  # a group with no arm on the rung decides nothing
            self._decisions.append(
                self._promotion_record(
                    group, rung, selection, candidates, by_key, quota_base=len(entered)
                )
            )
        new_rung = rung + 1
        for i in sorted(protected + winners):
            st = self._states[i]
            st.rung = new_rung
            st.status = "final" if new_rung == self._last_rung else "promoted"
            self._register_id(i, new_rung)
        self._promoted_out.add((group, rung))
        survivors = sorted((self._states[i].arm for i in winners), key=arm_key)
        if rung == 0:
            entry: Status = "final" if self._last_rung == 1 else "active"
            for arm in arm_space("rung1_expand", survivors=survivors):
                if arm not in self._index:
                    self._add_arm(arm, rung=1, status=entry)
        if new_rung == self._last_rung:
            for arm in arm_space("final_expand", survivors=survivors):
                if arm not in self._index:
                    self._add_arm(arm, rung=new_rung, status="final")

    def _candidate(self, i: int, rung: int) -> Candidate:
        st = self._states[i]
        aucs = self._ok_aucs_by_slot(i, rung)
        if not aucs:
            # An arm whose seed ran out of attempts is failed on arrival, so a live arm at the
            # end of its rung has an ok seed in every slot.
            raise RuntimeError(
                f"{st.arm.label()} is live at the end of rung {rung} without an ok seed"
            )
        return Candidate(
            key=arm_key(st.arm),
            method=st.arm.method,
            score_family=score_family(st.arm),
            score=mean_score(aucs),
            n_ok=len(aucs),
        )

    def _ok_aucs_by_slot(self, i: int, rung: int) -> dict[int, float]:
        """{base seed: AUC} of arm `i`'s ok results at `rung`; one ok result per seed slot."""
        out: dict[int, float] = {}
        for r in self._rung_results(i, rung):
            if r.status != "ok":
                continue
            slot = r.seed % RETRY_SEED_OFFSET
            if slot in out:
                raise RuntimeError(
                    f"{self._states[i].arm.label()} has two ok results on seed slot {slot} "
                    f"at rung {rung}"
                )
            out[slot] = r.auc
        return out

    def _seed_failures(self, i: int, rung: int) -> int:
        """Seed slots of arm `i` at `rung` that have a failed result and no ok one."""
        results = self._rung_results(i, rung)
        failed = {r.seed % RETRY_SEED_OFFSET for r in results if r.status == "failed"}
        return len(failed - self._ok_aucs_by_slot(i, rung).keys())

    def _promotion_record(
        self,
        group: GroupKey,
        rung: int,
        selection: Selection,
        candidates: Sequence[Candidate],
        by_key: dict[str, int],
        *,
        quota_base: int,
    ) -> Decision:
        """The decision for one promotion; every arm named by its label, not its key."""
        label = {k: self._states[i].arm.label() for k, i in by_key.items()}
        if len(set(label.values())) != len(label):
            raise RuntimeError(f"two arms of {group_label(group)} share a label")

        def labels(keys: Iterable[str]) -> tuple[str, ...]:
            return tuple(sorted(label[k] for k in keys))

        records = sorted(
            (
                CandidateRecord(
                    arm=label[c.key],
                    score=c.score,
                    n_ok=c.n_ok,
                    seed_failures=self._seed_failures(by_key[c.key], rung),
                )
                for c in candidates
            ),
            key=lambda r: r.arm,
        )
        return Decision(
            kind="promotion",
            group=group_label(group),
            rung=rung,
            reason=selection.reason,
            quota=selection.quota,
            quota_base=quota_base,
            uncovered_methods=selection.uncovered_methods,
            uncovered_families=selection.uncovered_families,
            candidates=tuple(records),
            tied=labels(selection.tied),
            promoted=labels(selection.promoted),
            stopped=labels(selection.cut),
            tie_seed=self._config.tie_seed,
            n_results=self._n_results,
        )

    # --- persistence ---------------------------------------------------------------------------

    def _write(self, name: str, render: Callable[[], str], *, append: bool) -> None:
        """The one place the scheduler writes a file; returns at once in memory
        (`state_dir=None`), before rendering. An append is fsynced; a rewrite goes through a
        temp file, fsync, `os.replace` and a directory fsync."""
        if self._dir is None:
            return
        path = self._dir / name
        if append:
            with path.open("a", encoding="utf-8") as f:
                f.write(render())
                f.flush()
                os.fsync(f.fileno())
            return
        tmp = self._dir / f"{name}.tmp"
        with tmp.open("w", encoding="utf-8") as f:
            f.write(render())
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        dir_fd = os.open(self._dir, os.O_RDONLY)
        try:
            os.fsync(dir_fd)  # make the rename itself durable
        finally:
            os.close(dir_fd)

    def _append_result(self, result: RunResult) -> None:
        self._write(
            RESULTS_FILE,
            lambda: json.dumps(_result_to_json(result), allow_nan=False) + "\n",
            append=True,
        )
        self._n_results += 1

    def _job_json(self, job: Job) -> dict[str, int]:
        return {"arm": self._index[job.arm], "seed": job.seed, "rung": job.rung}

    def _state_json(self) -> dict[str, Any]:
        in_flight = list(self._running.values()) + self._resubmit
        return {
            "version": _STATE_VERSION,
            "config": dataclasses.asdict(self._config),
            "rung0_groups": [_group_to_json(g) for g in self._rung0_groups],
            "arms": [
                {
                    "arm": _arm_to_json(st.arm),
                    "rung": st.rung,
                    "status": st.status,
                    "stop_reason": st.stop_reason,
                }
                for st in self._states
            ],
            "arm_ids": [[i, rung, arm_id] for (i, rung), arm_id in self._id_at.items()],
            "running": [self._job_json(j) for j in in_flight],
            "promoted_out": [
                [*_group_to_json(g), r]
                for g, r in sorted(self._promoted_out, key=lambda x: (repr(x[0]), x[1]))
            ],
            "decisions": [decision_to_json(d) for d in self._decisions],
            "n_results": self._n_results,
        }

    def save(self) -> None:
        """Write scheduler.json atomically (statuses and decision log together); nothing in
        memory."""
        self._write(
            STATE_FILE,
            lambda: json.dumps(self._state_json(), allow_nan=False),
            append=False,
        )

    @classmethod
    def load(cls, state_dir: Path, *, arm_id_of: ArmIdOf) -> Scheduler:
        """Resume from `state_dir`. Raises ValueError for a state of another version (named),
        if `arm_id_of` gives different ids than the saved ones, or if results.jsonl holds a
        result the state cannot account for."""
        path = state_dir / STATE_FILE
        state = json.loads(path.read_text(encoding="utf-8"))
        version = state.get("version") if isinstance(state, dict) else None
        if version != _STATE_VERSION:
            raise ValueError(
                f"{path} is a scheduler state of version {version!r}; this code reads "
                f"version {_STATE_VERSION} only. An older state belongs to a finished sweep "
                "and is not migrated: resume it with the code that wrote it, or start a new "
                "state dir"
            )
        self = cls.__new__(cls)
        self._configure(_config_from_json(state["config"], path), state_dir, arm_id_of)
        self._rung0_groups = tuple(
            _group_from_json(t, kw) for t, kw in state["rung0_groups"]
        )
        for i, row in enumerate(state["arms"]):
            arm = _arm_from_json(row["arm"])
            self._index[arm] = i
            self._states.append(
                ArmState(arm, row["rung"], [], row["status"], row["stop_reason"])
            )
        for i, rung, saved_id in state["arm_ids"]:
            self._register_id(i, rung)
            if self._id_at[(i, rung)] != saved_id:
                raise ValueError(
                    f"arm_id of {self._states[i].arm.label()}@rung{rung} changed from {saved_id} "
                    f"to {self._id_at[(i, rung)]}; the RunSpec defaults differ from the saved sweep"
                )
        self._promoted_out = {
            (_group_from_json(t, kw), r) for t, kw, r in state["promoted_out"]
        }
        self._decisions = [decision_from_json(row) for row in state["decisions"]]
        for row in state["running"]:
            i, rung = row["arm"], row["rung"]
            arm = self._states[i].arm
            job = Job(
                arm=arm, seed=row["seed"], rung=rung, step_budget=self._budgets[rung]
            )
            self._running[(self._id_at[(i, rung)], job.seed)] = job
        self._replay_results(state["n_results"])
        self._resubmit = list(self._running.values())
        self._running = {}
        self.save()
        return self

    def _replay_results(self, n_applied: int) -> None:
        """Attach the first `n_applied` logged results (already reflected in the saved
        statuses); apply later ones, which a crash kept out of the snapshot, as reports."""
        if self._dir is None:
            raise AssertionError("replay needs a state dir")
        path = self._dir / RESULTS_FILE
        raw = path.read_bytes() if path.exists() else b""
        lines = raw.decode("utf-8").splitlines(keepends=True)
        if len(lines) < n_applied:
            raise ValueError(
                f"{path} has {len(lines)} results, the state expects {n_applied}"
            )
        for n, line in enumerate(lines, start=1):
            try:
                result = _result_from_json(json.loads(line))
            except StaleResultError as e:
                # A whole row of another format, not a torn append: never truncate it.
                raise StaleResultError(f"{path} line {n}: {e}") from e
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                if n == len(lines) and n > n_applied:
                    self._truncate_torn_tail(path, keep=lines[:-1], error=e)
                    break
                raise ValueError(f"{path} line {n}: unreadable result ({e})") from e
            key = (result.arm_id, result.seed)
            if n <= n_applied:
                i, _ = self._ids[result.arm_id]
                self._states[i].results.append(result)
                continue
            job = self._running.pop(key, None)
            if job is None:
                raise ValueError(
                    f"{path} line {n}: result {key} matches no running job"
                )
            self._apply(job, result)
            self._n_results = n
        self._n_results = max(self._n_results, n_applied)

    def _truncate_torn_tail(
        self, path: Path, *, keep: list[str], error: Exception
    ) -> None:
        size = len("".join(keep).encode("utf-8"))
        _log.warning(
            "%s: last line is a torn append (%s); truncating to %d bytes, its job is resubmitted",
            path,
            error,
            size,
        )
        with path.open("r+b") as f:
            f.truncate(size)
            f.flush()
            os.fsync(f.fileno())


# --- JSON codecs -------------------------------------------------------------------------------


def _config_from_json(row: dict[str, Any], path: Path) -> SchedulerConfig:
    fields = dict(row)
    for name in ("rung_budgets", "seeds_per_rung"):
        if name in fields:
            fields[name] = tuple(fields[name])
    try:
        return SchedulerConfig(**fields)
    except TypeError as e:  # missing or unknown fields: a state from other code
        raise ValueError(f"{path}: config does not match SchedulerConfig ({e})") from e


def _kw_to_json(kw: Kw) -> list[list[Any]]:
    return [[k, _kw_to_json(v) if isinstance(v, tuple) else v] for k, v in kw]  # pyright: ignore[reportUnknownArgumentType] # nested kw pairs


def _kw_from_json(rows: list[list[Any]]) -> Kw:
    return tuple((k, _kw_from_json(v) if isinstance(v, list) else v) for k, v in rows)  # pyright: ignore[reportUnknownArgumentType] # nested kw pairs


def _group_to_json(group: GroupKey) -> list[Any]:
    return [group[0], _kw_to_json(group[1])]


def _group_from_json(task: str, kw: list[list[Any]]) -> GroupKey:
    return (task, _kw_from_json(kw))


def _arm_to_json(arm: Arm) -> dict[str, Any]:
    return {
        "task": arm.task,
        "task_kw": _kw_to_json(arm.task_kw),
        "method": arm.method,
        "method_kw": _kw_to_json(arm.method_kw),
        "score": arm.score,
        "score_kw": _kw_to_json(arm.score_kw),
    }


def _arm_from_json(row: dict[str, Any]) -> Arm:
    return Arm(
        task=row["task"],
        task_kw=_kw_from_json(row["task_kw"]),
        method=row["method"],
        method_kw=_kw_from_json(row["method_kw"]),
        score=row["score"],
        score_kw=_kw_from_json(row["score_kw"]),
    )


def _result_to_json(result: RunResult) -> dict[str, Any]:
    # JSON has no NaN: write null, read back as math.nan (a failed result's scores are NaN).
    out = dataclasses.asdict(result)
    for name in _FLOAT_RESULT_FIELDS:
        if not math.isfinite(out[name]):
            out[name] = None
    return out


def _result_from_json(row: object) -> RunResult:
    """A results.jsonl row as a RunResult. A row with other fields, older (one written
    before run result v3: `reached_reward`, `ever_succeeded_share`, no `failure_kind`) or
    newer (fields a later version adds), is refused with `StaleResultError`, naming the
    missing and extra fields, never read as something else."""
    if not isinstance(row, dict):
        raise TypeError(f"result row is a {type(row).__name__}, not an object")
    if row.keys() != _RESULT_FIELDS:
        raise StaleResultError(
            "result row is from another run result version than this code (v3): missing "
            f"{sorted(_RESULT_FIELDS - row.keys())}, extra {sorted(row.keys() - _RESULT_FIELDS)}; "
            "a sweep is resumed only by the code version that wrote it"
        )
    fields = dict(row)
    for name in _FLOAT_RESULT_FIELDS:
        if fields[name] is None:
            fields[name] = math.nan
    return RunResult(**fields)
