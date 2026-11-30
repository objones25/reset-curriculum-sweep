"""Successive-rung scheduler with resume (spec section 7, Task 22 controller rulings; audit
fixes spec 4.2-4.9).

The scheduler is a state machine over arms. Each arm has a current rung, a status and, once
stopped, exactly one `stop_reason` (`decisions.StopReason`):

    active    live; entered its rung without a promotion (rung-0 arms, rung-1 expansions)
    promoted  live; promoted into its current rung (below the final rung)
    final     live; on the final rung
    pruned    stopped: not promoted out of its rung (`cut_evidence`, `cut_tie_draw`,
              `cut_no_evidence`), or dominated at a checkpoint (`dominated`)
    failed    stopped: no ok seed at the rung's last checkpoint (`failure`)
    halted    stopped: its group halted, by a failure storm or a failed `uniform` (`halted`)

Decisions (all binding rulings unless marked "ours"):

- Config. Every setting is in one frozen `SchedulerConfig`, checked on construction and saved
  in the state: rung budgets, `seeds_per_rung` (default (2, 3, 5): at least 2 seeds on every
  rung that is cut, at most `SEED_STRIDE` (100) per rung, and at most
  `RETRY_SEED_OFFSET / SEED_STRIDE` (10) rungs, so no rung's seeds or retry seeds reach another
  rung's), eta, beta, the pruning prior, `tie_tol`,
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
- Seed slots and retries (spec 4.5, ruling R-B), the same for every arm. Rung r has
  ``seeds_per_rung[r]`` slots; slot k's own (base) seed is ``SEED_STRIDE * r + k`` (spec 4.4:
  every rung runs fresh seeds, and every arm of a rung shares them, so comparisons stay paired).
  A `training` failure gets `RETRIES` (1) retry, on ``base + RETRY_SEED_OFFSET * attempt``; a
  `non_finite` failure gets none. An infrastructure failure (`INFRA_KINDS`) is reissued up to
  `INFRA_RETRIES` (2) times on the same seed, as `Job.attempt` 1, 2, and is never evidence: it
  uses no training retry and no storm count. A `killed` result is stored; for a live arm (which
  the sweep loop never sends: it kills only jobs that are no longer live) it is reissued like
  an infrastructure failure, so its slot cannot hang. A slot is finished when it is ok or has
  no attempt left. Results at a rung count only toward that rung.
- Nothing is decided on arrival. A result is stored and then only the checkpoints it
  completes run. A result for an arm that is not live, or for an earlier rung, is stored and
  changes nothing.
- Checkpoints (spec 4.4). Checkpoint k of (group, rung), k = 1 .. seeds_per_rung[rung], runs
  once every live protected arm of the group at the rung has finished all its slots and every
  other live arm its slots 0 .. k-1, and once no arm can still join the rung (rung >= 1: every
  rung-0 group has promoted; a dense task's final rung: every group has promoted into it).
  Checkpoints of a (group, rung) run in increasing k, groups in label order, and each is run
  once (saved in the state). In turn:
  (a) the storm check (`selection.storm_halts`, spec 4.5): of the n live arms with a result on
      slot k-1, the arms with a training or non-finite failure there; at least
      `storm_min_results` arms and at least max(`storm_min_failures`, ceil(`storm_share` n))
      failing halts the group. Per slot, never cumulative; it counts arms, not results.
  (b) at k = seeds_per_rung[rung], every live arm with no ok result at the rung is `failed`
      (one `fail` decision each, causes = its failure kinds); a failed `uniform` halts the group
      (`anchor_failed`). An arm with ok seeds stays ranked on them (`seed_failures`).
  (c) at rung >= 1 and k >= `min_seeds_prune`, `selection.dominated` (shrinkage interval) over
      the live arms with an ok result on the slot's own seed in every slot 0 .. k-1, on those k
      base seeds, with ``decision_id = (group_label, rung, k)``; one `prune` decision if any arm
      is pruned, whose candidates carry what was compared (n_ok = k and the mean on those k).
  The data a checkpoint reads are fixed when it is ready, so no prune, failure or halt depends
  on arrival order (G1). Rung 0 is decided by its promotion alone (no pruning).
- Halt. Every live arm of the group becomes `halted` in one `halt` decision; an arm already
  failed keeps its own record, so every stopped arm has one reason (G3). A halted group stays
  halted, is closed at every rung for promotion, and its jobs stop being live.
- Allocation (spec 4.6, R10). Resubmitted in-flight jobs first (those running when the sweep
  stopped), in their saved order. Then the pending seed slots, picked one at a time by
      (rung, protected arms first, slot k, jobs issued so far at that rung in the arm's group,
       priority(tie_seed, "allocation", group_label, rung, arm_key), arm_key)
  with the issued count updated after each pick, so groups take turns within a seed level.
  Protected before the slot means every anchor slot of a rung goes before any other slot of
  that rung (G5 invariant a); a retry or reissue keeps its slot's k. The issued count is every
  result recorded at the rung for the group's arms plus its running jobs, so it is derived from
  the state. No AUC is read, and no arm index, list position, name order or arrival order
  (G1); the last key, arm_key, only breaks an exact tie of two draws.
- Group states (spec 4.7). `group_states()` gives each group `halted` once halted; `complete`
  on the last rung once no arm can still join it, its last checkpoint has run and no live arm
  there has a slot pending or running (so `complete` never reverts); else `partial`; with the
  ok seeds of every live arm on its highest rung.
- Promotion out of rung r for a group happens once the rung is finished for that group (no job
  running at that rung, no live arm with a pending seed, every checkpoint of the rung run).
  Out of rung >= 1 it also waits until every group with rung-0 arms has promoted out of rung
  0 (or halted), because rung-1 expansions keep adding variant arms until then. Trade-off (accepted): a fast group idles at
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
- Decision log (spec 4.8). Every promotion, prune, arm failure and halt appends one
  `decisions.Decision` (reason, quota and its base, every candidate's score, ok seeds and seed
  failures, the tied, promoted and stopped sets, the leader, the causes, the methods and score
  families coverage left out, the duplicate classes, `tie_seed`, the result count). Arms are
  named by `Arm.label()`: the selection works on keys and the scheduler maps them.
- Duplicate training (spec 5.8, 4.3). Before every cut, `duplicates.duplicate_classes` groups
  the rung's ok results of the group's live arms (protected ones included) by (seed,
  `train_fingerprint`); the classes go into the promotion record, by label, and a warning
  names them. Flag, do not remove: each candidate's `dup_class` is the first label of its
  class (classes are sorted, so the id does not depend on arrival or list order), and
  `select` counts a class once for score-family coverage and credits method coverage to the
  promoted member's own method only (task 8 fix round 1). Which member of a class takes a
  place is the one first in the seeded per-arm priority order that the pass wants, so it
  does not depend on list position, names or arrival; the id itself only groups. A class
  holding a protected arm reaches `select` with its candidates only (protected arms are not
  candidates).
- Protected arms (`uniform`, `point`) are never pruned and are promoted to every rung outside
  the quota, so the normalisation anchor reaches the final rung with the same seed count.
- rung1_expand: promotion out of rung 0 calls ``arm_space("rung1_expand", survivors=winners,
  variants=config.allowed_variants)`` (the quota winners; protected arms are not survivors)
  and adds every arm the scheduler does not already have at rung 1 with status `active`. A
  task variant is expanded only if the learnability gate passed its group (spec 9.2;
  `allowed_variants`, saved with the config; None expands every variant).
- final_expand (spec 5.4, final-review ruling C2a): promotion into the final rung calls
  ``arm_space("final_expand", survivors=winners)`` and adds every arm the scheduler does not
  already have (inverted controls, dense-task copies and their anchors) directly at the final
  rung with status `final`. A dense group therefore has no arm below the final rung; its
  (group, final - 1) promotion closes empty once rung 0 is done.
- Done: nothing running, no promotion ready and no job left. Equal compute (spec section 6)
  outranks the early stop of section 7.6: leader separation may only be checked once every
  live arm at a group's final rung has all its final-rung seeds. At that point the group has
  no job left, so the separation stop can never end the sweep earlier than exhaustion does,
  and it is not coded separately.
- Liveness. `is_live(job)` is False once the job's arm is pruned, failed, halted or has moved
  rung, so Task 23 can stop paying for it. A result that still arrives is recorded.
- Duplicates. A result for an (arm_id, seed) with no job running is ignored (debug log) if it
  is identical (NaN-aware) to the latest recorded attempt of that key and raises
  `ConflictingResultError` otherwise; one with no recorded attempt raises
  `UnknownJobResultError`. Only one attempt of a seed runs at a time, so `report`
  matches a result to its job by (arm_id, seed); `RunResult` carries no attempt and the
  pool returns results without their jobs. So a late result is harmless only while no later
  attempt of its seed is running: once an infrastructure failure has reissued the seed, a late
  result from the superseded attempt (a worker that outlived a restart) is taken as the
  reissue's result. Known limit, not guarded here: telling the two apart needs the pool to
  return each result with its `Job` (a wider change than task 5).
- State (version 4): `results.jsonl` is append-only, one RunResult per line (NaN written as
  null) with the `attempt` the scheduler gave the job, so a failed and an ok result on one
  (arm_id, seed) are two records; it is the only copy of the results. `scheduler.json` holds
  everything else (the config with its tie seed, arms, rungs, statuses and stop reasons, arm
  ids, jobs in flight with their attempts, promotions done, the checkpoints run, the halted
  groups, the decision log, and how many results.jsonl lines it reflects); it is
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
  simulations and property tests, writes nothing. `load` refuses a state of any version but 4,
  naming the version it found: an older state belongs to a finished sweep and is never read as
  a new one. Version 3 differs in its seed scheme only (rung r on seeds 0 .. n-1), so resuming
  one would mix two schemes in one rung. A resumed scheduler keeps the saved tie seed and
  decision log, so it never draws a decision again; `sweep-run` refuses a changed `SWEEP_TIE_SEED` (G2).
- Bounds. `promotions` runs at most `_MAX_PROMOTION_PASSES` (1000) passes and raises
  `RuntimeError` beyond that; each pass closes at least one (group, rung) and a sweep has a
  few dozen groups times 2 promotable rungs. Checkpoints run at most `_MAX_CHECKPOINT_PASSES`
  passes; each pass but the last halts a group. A batch picks at most `k` jobs. A seed slot
  takes at most (RETRIES + 1) (INFRA_RETRIES + 1) attempts. The allocation's heap loop pops at
  most one entry per pending slot and stops at `k` jobs. Every other loop runs over a finite
  collection.
- `bounds(arm)` is the pruning interval of the arm's ok AUCs at its current rung, for display;
  nothing reads it.
"""

from __future__ import annotations

import dataclasses
import heapq
import itertools
import json
import logging
import math
import os
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal

from resetsweep.ppo.update import PPOConfig
from resetsweep.sweep.arms import (
    DENSE_TASKS,
    SPARSE_TASKS,
    Arm,
    GroupKey,
    Kw,
    arm_space,
    group_label,
    variant_groups,
)
from resetsweep.sweep.decisions import (
    CandidateRecord,
    Decision,
    StopReason,
    decision_from_json,
    decision_to_json,
)
from resetsweep.sweep.duplicates import RunKey, duplicate_classes
from resetsweep.sweep.selection import (
    Candidate,
    Reason,
    Selection,
    dominated,
    interval,
    mean_score,
    priority,
    select,
    storm_halts,
)
from resetsweep.train import RunResult, RunSpec

_log = logging.getLogger(__name__)

Status = Literal["active", "promoted", "pruned", "final", "failed", "halted"]
ArmIdOf = Callable[[Arm, int], str]
# One pending slot in the allocation: (priority, arm_key, arm index, seed, attempt).
_Entry = tuple[float, str, int, int, int]

LIVE_STATUSES: Final = frozenset({"active", "promoted", "final"})
PROTECTED_METHODS: Final = frozenset({"uniform", "point"})
ANCHOR_METHOD: Final = "uniform"  # `normalise` maps it to 0
SEED_STRIDE: Final = 100  # rung r runs seeds 100 r .. 100 r + seeds_per_rung[r] - 1
# A training-failure retry adds 1000 x attempt to the seed.
RETRY_SEED_OFFSET: Final = 1000
RETRIES: Final = 1  # training-failure retries per seed slot, the same for every arm
INFRA_RETRIES: Final = 2  # reissues of one seed after an infrastructure failure
INFRA_KINDS: Final = frozenset({"timeout", "hang", "worker_died"})
EVIDENCE_KINDS: Final = frozenset({"training", "non_finite"})
STATE_FILE: Final = "scheduler.json"
RESULTS_FILE: Final = "results.jsonl"
# 4 since task 6: a version-3 state ran rung r on seeds 0 .. n-1, not 100 r + k.
_STATE_VERSION: Final = 4
# Rung r's seeds, retries included, map back to (r, slot) by divmod(seed % 1000, 100) only
# while every rung's range fits below the retry offset.
_MAX_RUNGS: Final = RETRY_SEED_OFFSET // SEED_STRIDE
# The stop reason of an arm cut at a promotion, by the selection's reason (G3).
_CUT_REASON: Final[dict[Reason, StopReason]] = {
    "evidence": "cut_evidence",
    "tie_draw": "cut_tie_draw",
    "no_evidence": "cut_no_evidence",
}
# Each pass closes at least one (group, rung); there are a few dozen groups and 3 rungs.
_MAX_PROMOTION_PASSES: Final = 1000
# Each pass but the last halts at least one group.
_MAX_CHECKPOINT_PASSES: Final = 1000
# Floats a failed result holds as NaN; JSON has none, so they are written as null.
_FLOAT_RESULT_FIELDS: Final = (
    "auc",
    "final_success",
    "success_at_start",
    "best_success",
    "pool_success_share",
    "wall_s",
    "train_wall_s",
    "eval_wall_s",
)
_RESULT_FIELDS: Final = frozenset(f.name for f in dataclasses.fields(RunResult))
# A results.jsonl row: the RunResult fields and the attempt the scheduler gave the job.
_ROW_FIELDS: Final = _RESULT_FIELDS | {"attempt"}


class StaleResultError(ValueError):
    """A results.jsonl row whose fields are not those of the current `RunResult` (older or
    newer)."""


class ConflictingResultError(ValueError):
    """A second, different result for an (arm_id, seed) that already has one."""


class UnknownJobResultError(ValueError):
    """A result for an (arm_id, seed) with no running job and no recorded result."""


class ArmIdChangedError(ValueError):
    """On resume, an arm's id under the current RunSpec defaults is not its saved id."""


@dataclass(frozen=True)
class Job:
    arm: Arm
    seed: int
    rung: int
    step_budget: int
    attempt: int = 0  # reissues of this (arm, seed) so far: infrastructure failures


@dataclass(frozen=True)
class _Slot:
    """One seed slot of an arm at a rung, as its results so far describe it (spec 4.5)."""

    ok_auc: float | None  # the AUC of its ok result, if any
    on_base: (
        bool  # the ok result is on the slot's own seed, not a training-failure retry
    )
    evidence: tuple[str, ...]  # its training and non-finite failure kinds, in order
    has_result: bool
    next_try: (
        tuple[int, int] | None
    )  # (seed, attempt) to issue next; None once finished

    @property
    def finished(self) -> bool:
        return self.next_try is None


@dataclass
class ArmState:
    arm: Arm
    rung: int
    results: list[RunResult]
    status: Status
    stop_reason: StopReason | None = None  # set exactly when the arm is stopped


@dataclass(frozen=True)
class GroupState:
    """One group's state for the report (spec 4.7)."""

    group: GroupKey
    state: Literal["complete", "partial", "halted"]
    rung: int  # the highest rung any arm of the group is on
    seeds_ok: Mapping[str, int]  # arm label -> ok seeds at that rung, for arms on it
    seeds_planned: int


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
    # The task-variant groups the learnability gate passed (spec 9.2): rung 1 expands only
    # these. None: every variant (a smoke run, or a scheduler built without a gate).
    allowed_variants: tuple[GroupKey, ...] | None = None
    # sha256 of the gate record the sweep started with (main), so a resume can refuse
    # another gate; None without a gate.
    gate_sha256: str | None = None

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


def _evidence(results: Sequence[RunResult]) -> tuple[str, ...]:
    """The training and non-finite failure kinds among `results`, in order."""
    return tuple(
        r.failure_kind
        for r in results
        if r.failure_kind is not None and r.failure_kind in EVIDENCE_KINDS
    )


def slot_next_try(base: int, results: Sequence[RunResult]) -> tuple[int, int] | None:
    """The (seed, attempt) to issue next for the seed slot whose own seed is `base`, given every
    result recorded for it, or None once the slot is finished (spec 4.5): it has an ok result,
    `RETRIES + 1` training or non-finite failures, one non-finite failure, or
    `INFRA_RETRIES + 1` other failures on its current seed. After a training failure the next
    attempt is on ``base + RETRY_SEED_OFFSET * (training failures so far)``; after any other
    failure, the same seed again, with `attempt` counting the reissues of that seed. The one
    copy of the rule: the scheduler and the pilot both call it."""
    if any(r.status == "ok" for r in results):
        return None
    evidence = _evidence(results)
    seed = base + RETRY_SEED_OFFSET * len(evidence)
    # Infrastructure failures and `killed` results on this seed (none is evidence). A
    # `killed` result for a live arm is unreachable from main.py (it kills only jobs no
    # longer live); counting it as a reissue keeps its slot bounded instead of hung
    # (controller ruling on the review of 7827522).
    reissues = sum(r.seed == seed for r in results)
    if "non_finite" in evidence or len(evidence) > RETRIES or reissues > INFRA_RETRIES:
        return None
    return (seed, reissues)


def group_of(arm: Arm) -> GroupKey:
    return (arm.task, arm.task_kw)


def arm_key(arm: Arm) -> str:
    """The arm's canonical JSON: the selection's `Candidate.key` and its tie-priority identity."""
    return json.dumps(_arm_to_json(arm), sort_keys=True, separators=(",", ":"))


def score_family(arm: Arm) -> str:
    """The arm's score family for stratified coverage (spec 4.3): `arm.score`, or "none"."""
    return arm.score or "none"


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
    if len(budgets) * SEED_STRIDE > RETRY_SEED_OFFSET:
        raise ValueError(
            f"at most {_MAX_RUNGS} rungs, got {len(budgets)}: the seed ranges of "
            f"{len(budgets)} rungs of {SEED_STRIDE} seeds reach the retry offset "
            f"{RETRY_SEED_OFFSET}"
        )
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
        _is_int(n) and lo <= n <= SEED_STRIDE
        for n, lo in zip(seeds, floors, strict=True)
    ):
        raise ValueError(
            f"seeds per rung must be 2..{SEED_STRIDE} on every rung but the last "
            f"and 1..{SEED_STRIDE} on the last, got {seeds}"
        )
    if not (_is_int(c.eta) and c.eta >= 2):
        raise ValueError(f"eta must be an int >= 2, got {c.eta!r}")
    if not _positive_finite(c.beta):  # the pruning interval needs a width (spec 4.4)
        raise ValueError(f"beta must be finite and > 0, got {c.beta}")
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
    _check_allowed_variants(c.allowed_variants)
    if c.gate_sha256 is not None and not (
        isinstance(c.gate_sha256, str)
        and len(c.gate_sha256) == 64
        and set(c.gate_sha256) <= set("0123456789abcdef")
    ):
        raise ValueError(
            f"gate_sha256 must be 64 hex characters, got {c.gate_sha256!r}"
        )


def _check_allowed_variants(allowed: object) -> None:
    if allowed is None:
        return
    if not isinstance(allowed, tuple):
        raise TypeError(f"allowed_variants must be a tuple or None, got {allowed!r}")
    known = set(variant_groups())
    groups: list[object] = list(allowed)  # pyright: ignore[reportUnknownArgumentType] # checked below
    unknown = [g for g in groups if g not in known]
    if unknown:
        raise ValueError(
            f"allowed_variants {unknown} are not task variants; valid: {sorted(known)}"
        )
    if len(set(groups)) != len(groups):
        raise ValueError(f"allowed_variants lists a group twice: {allowed}")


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
        self._keys: dict[int, str] = {}  # arm index -> arm_key, built once
        # (arm index, rung) -> allocation priority, built once; derived from the state
        self._alloc_priority: dict[tuple[int, int], float] = {}
        self._ids: dict[str, tuple[int, int]] = {}  # arm_id -> (arm index, rung)
        self._id_at: dict[tuple[int, int], str] = {}
        self._running: dict[tuple[str, int], Job] = {}  # (arm_id, seed) -> job
        self._resubmit: list[Job] = []
        self._promoted_out: set[tuple[GroupKey, int]] = set()
        self._checkpoints: set[tuple[GroupKey, int, int]] = (
            set()
        )  # (group, rung, k) done
        self._halted: set[GroupKey] = set()
        self._decisions: list[Decision] = []
        self._n_results = 0  # lines of results.jsonl reflected in this state

    # --- public interface ----------------------------------------------------------------------

    def next_jobs(self, k: int, *, max_rung: int | None = None) -> list[Job]:
        """Up to `k` new jobs: resubmitted in-flight jobs first, then the pending seed slots in
        the allocation order (module docstring, spec 4.6). Never a job already running or done,
        past a rung's seed count, or for an arm that is not live. With `max_rung`, never a job
        above that rung (smoke mode runs rung 0 only). Runs `promotions()` first."""
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        if max_rung is not None and max_rung < 0:
            raise ValueError(f"max_rung must be >= 0, got {max_rung}")
        self.promotions()
        top = self._last_rung if max_rung is None else max_rung
        jobs: list[Job] = []
        resubmit, self._resubmit = self._resubmit, []
        for job in resubmit:
            i = self._index[job.arm]
            ok = self._is_live(i) and self._states[i].rung == job.rung
            if not (ok and (job.seed, job.attempt) in self._pending(i)):
                continue  # pruned, failed, halted or promoted since: drop it
            if len(jobs) < k and job.rung <= top:
                jobs.append(self._issue(i, job.seed, job.attempt))
            else:
                self._resubmit.append(job)  # keeps its priority for the next call
        if len(jobs) < k:
            jobs += self._allocate(k - len(jobs), top=top)
        if jobs:
            self.save()
        assert len(jobs) <= k, (len(jobs), k)
        return jobs

    def report(self, result: RunResult) -> None:
        """Record the result of a running job, append it to results.jsonl, run the checkpoints
        it completes, save state."""
        key = (result.arm_id, result.seed)
        job = self._running.pop(key, None)
        if job is None:
            self._check_duplicate(result)
            _log.debug("ignoring duplicate result %s", key)
            return
        if result.status == "ok" and not math.isfinite(result.auc):
            self._running[key] = job
            raise ValueError(f"ok result {key} has non-finite auc {result.auc}")
        self._append_result(result, attempt=job.attempt)
        self._apply(job, result)
        self.save()

    def _check_duplicate(self, result: RunResult) -> None:
        """Return if `result` is identical to the latest recorded attempt of its (arm_id,
        seed); raise otherwise."""
        key = (result.arm_id, result.seed)
        where = self._ids.get(result.arm_id)
        recorded = [
            r
            for r in (self._states[where[0]].results if where else [])
            if (r.arm_id, r.seed) == key
        ]
        if not recorded:
            raise UnknownJobResultError(f"result {key} matches no running job")
        if _result_to_json(recorded[-1]) != _result_to_json(result):
            raise ConflictingResultError(
                f"result {key} differs from the recorded one: {recorded[-1]} vs {result}"
            )

    def promotions(self) -> None:
        """Run every checkpoint that is ready, then promote every group whose current rung
        has finished; idempotent."""
        changed = False
        n_decisions = len(self._decisions)
        for _ in range(_MAX_PROMOTION_PASSES):
            self._run_checkpoints(self._groups())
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
        if changed or len(self._decisions) != n_decisions:
            self.save()

    def done(self) -> bool:
        """Nothing running, no promotion ready, no job left (see the module docstring)."""
        if self._running:
            return False
        return not self._ready_promotions() and not any(
            self._pending(i) for i in self._live()
        )

    def is_live(self, job: Job) -> bool:
        """False once `job`'s arm is pruned, failed, halted or on another rung: the job can be
        killed."""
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

    def checkpoints(self) -> tuple[tuple[GroupKey, int, int], ...]:
        """Every (group, rung, k) whose storm, failure and pruning checks have run, sorted."""
        return tuple(
            sorted(self._checkpoints, key=lambda c: (group_label(c[0]), c[1], c[2]))
        )

    def halted_groups(self) -> list[GroupKey]:
        """The groups a failure storm or a failed anchor halted, in label order."""
        return sorted(self._halted, key=group_label)

    def group_states(self) -> dict[GroupKey, GroupState]:
        """Every group's state (spec 4.7), in label order: `halted` once halted; `complete` on
        the last rung once no arm can still join it (`_members_settled`: a dense group waits for
        every group to promote into the final rung), its last checkpoint has run, and no live
        arm there has a slot pending or running; else `partial`. `complete` is final: none of
        its conditions can be undone. A stopped arm's job still in flight does not keep its
        group partial: it is no longer live, and the sweep loop kills it. `seeds_ok` counts the
        live arms on the top rung only (ruling on the review of 30b3e8d): pruned, cut, failed
        and halted arms are left out, so a `complete` group lists exactly the arms the report
        ranks."""
        running = {(j.arm, j.rung) for j in self._running.values()}
        members: dict[GroupKey, list[int]] = {}
        for i, st in enumerate(self._states):
            members.setdefault(group_of(st.arm), []).append(i)
        out: dict[GroupKey, GroupState] = {}
        for group in sorted(members, key=group_label):
            rung = max(self._states[i].rung for i in members[group])
            on = [i for i in members[group] if self._states[i].rung == rung]
            busy = any(
                self._pending(i) or (self._states[i].arm, rung) in running
                for i in on
                if self._is_live(i)
            )
            if group in self._halted:
                state: Literal["complete", "partial", "halted"] = "halted"
            elif (
                rung == self._last_rung
                and self._members_settled(group, rung)
                and (group, rung, self._seeds[rung]) in self._checkpoints
                and not busy
            ):
                state = "complete"
            else:
                state = "partial"
            out[group] = GroupState(
                group=group,
                state=state,
                rung=rung,
                seeds_ok={
                    self._states[i].arm.label(): len(self._ok_aucs_by_slot(i, rung))
                    for i in on
                    if self._is_live(i)
                },
                seeds_planned=self._seeds[rung],
            )
        return out

    def rung_results(self, arm: Arm, rung: int) -> list[RunResult]:
        """Results `arm` got at `rung` (ok and failed); empty if it never reached it."""
        if not 0 <= rung <= self._last_rung:
            raise ValueError(f"rung {rung} out of range 0..{self._last_rung}")
        return list(self._rung_results(self._index[arm], rung))

    def arm_id(self, arm: Arm, rung: int) -> str:
        """The `RunResult.arm_id` of `arm`'s runs at `rung`. Raises ValueError for a rung the
        arm never entered."""
        arm_id = self._id_at.get((self._index[arm], rung))
        if arm_id is None:
            raise ValueError(f"{arm.label()} never entered rung {rung}")
        return arm_id

    def seed_failures(self, arm: Arm) -> int:
        """Seed slots of `arm` at its current rung that ended with no ok result."""
        i = self._index[arm]
        return self._seed_failures(i, self._states[i].rung)

    def bounds(self, arm: Arm) -> tuple[float, float] | None:
        """(lcb, ucb) of `arm`'s ok AUCs at its current rung, by the pruning interval
        (`selection.interval`, spec 4.4); None without an ok result and for a stopped arm."""
        i = self._index[arm]
        aucs = self._ok_aucs_by_slot(i, self._states[i].rung)
        if not (self._is_live(i) and aucs):
            return None
        c = self._config
        values = [aucs[slot] for slot in sorted(aucs)]
        return interval(values, beta=c.beta, prior_sd=c.prior_sd, prior_dof=c.prior_dof)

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

    def _key(self, i: int) -> str:
        key = self._keys.get(i)
        if key is None:
            key = self._keys[i] = arm_key(self._states[i].arm)
        return key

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

    def _slots(self, i: int, rung: int) -> list[_Slot]:
        """Arm `i`'s seed slots at `rung` (spec 4.5); when a slot is finished and which seed
        it tries next is `slot_next_try`."""
        by_base: dict[int, list[RunResult]] = {}
        for r in self._rung_results(i, rung):
            by_base.setdefault(r.seed % RETRY_SEED_OFFSET, []).append(r)
        out: list[_Slot] = []
        for slot in range(self._seeds[rung]):
            base = _base_seed(rung, slot)
            results = by_base.pop(base, [])
            ok = [r for r in results if r.status == "ok"]
            if len(ok) > 1:
                raise RuntimeError(
                    f"{self._states[i].arm.label()} has two ok results on seed slot {slot} "
                    f"at rung {rung}"
                )
            out.append(
                _Slot(
                    ok_auc=ok[0].auc if ok else None,
                    on_base=bool(ok) and ok[0].seed == base,
                    evidence=_evidence(results),
                    has_result=bool(results),
                    next_try=slot_next_try(base, results),
                )
            )
        if by_base:  # a result on a seed no slot of the rung issues
            raise RuntimeError(
                f"{self._states[i].arm.label()} has results at rung {rung} on base seeds "
                f"{sorted(by_base)}, outside the rung's range"
            )
        return out

    def _pending(self, i: int) -> list[tuple[int, int]]:
        """(seed, attempt) of arm `i`'s unfinished slots at its current rung with no job
        running, in slot order."""
        st = self._states[i]
        arm_id = self._id_at[(i, st.rung)]
        return [
            slot.next_try
            for slot in self._slots(i, st.rung)
            if slot.next_try is not None
            and (arm_id, slot.next_try[0]) not in self._running
        ]

    def _issue(self, i: int, seed: int, attempt: int) -> Job:
        st = self._states[i]
        assert self._is_live(i), st.arm.label()
        job = Job(
            arm=st.arm,
            seed=seed,
            rung=st.rung,
            step_budget=self._budgets[st.rung],
            attempt=attempt,
        )
        key = (self._id_at[(i, st.rung)], seed)
        assert key not in self._running, key
        self._running[key] = job
        return job

    def _allocate(self, k: int, *, top: int) -> list[Job]:
        """Up to `k` pending slots, picked one at a time by (rung, protected arms first, slot,
        jobs issued so far at the rung in the arm's group, allocation priority, arm_key);
        spec 4.6. No AUC is read, and no arm index, list position or arrival order: the
        issued count is derived from the recorded results and the running jobs."""
        if k == 0:
            return []
        # Turn-taking counts attempts (retries and reissues too), as spec 4.6 item 5 says ("jobs
        # issued"); ruling on the review of 30b3e8d: the lead it gives is bounded by one seed
        # level, no group is starved, and no decision reads it. After a resume, jobs of arms
        # stopped meanwhile are dropped from the resubmit list rather than kept running, so
        # the count can differ from an uninterrupted run: that changes job order only.
        issued: Counter[tuple[GroupKey, int]] = Counter()
        for st in self._states:
            for r in st.results:
                issued[(group_of(st.arm), self._ids[r.arm_id][1])] += 1
        for job in self._running.values():
            issued[(group_of(job.arm), job.rung)] += 1
        # level (rung, protected first, slot) -> group -> [(priority, arm_key, i, seed, attempt)]
        levels: dict[tuple[int, int, int], dict[GroupKey, list[_Entry]]] = {}
        for i in self._live():
            st = self._states[i]
            if st.rung > top:
                continue
            tier = 0 if st.arm.method in PROTECTED_METHODS else 1
            group = group_of(st.arm)
            for seed, attempt in self._pending(i):
                slot = seed % RETRY_SEED_OFFSET - SEED_STRIDE * st.rung
                if not 0 <= slot < self._seeds[st.rung]:
                    raise RuntimeError(
                        f"{st.arm.label()} has pending seed {seed} outside rung {st.rung}'s "
                        f"{self._seeds[st.rung]} slots"
                    )
                entry = (self._allocation_priority(i), self._key(i), i, seed, attempt)
                levels.setdefault((st.rung, tier, slot), {}).setdefault(
                    group, []
                ).append(entry)
        jobs: list[Job] = []
        for level in sorted(levels):
            rung = level[0]
            # Each queue is sorted descending, so its head (lowest priority) is at the end.
            queues = {g: sorted(q, reverse=True) for g, q in levels[level].items()}
            heap = [
                (issued[(g, rung)], q[-1][0], q[-1][1], group_label(g), g)
                for g, q in queues.items()
            ]
            heapq.heapify(heap)
            while heap and len(jobs) < k:
                _, _, _, label, group = heapq.heappop(heap)
                _, _, i, seed, attempt = queues[group].pop()
                jobs.append(self._issue(i, seed, attempt))
                issued[(group, rung)] += 1
                if queues[group]:
                    head = queues[group][-1]
                    heapq.heappush(
                        heap, (issued[(group, rung)], head[0], head[1], label, group)
                    )
            if len(jobs) == k:
                break
        return jobs

    def _allocation_priority(self, i: int) -> float:
        """`priority(tie_seed, "allocation", group_label, rung, arm_key)` of arm `i` at its
        current rung: one draw per arm and rung, independent of the other arms."""
        st = self._states[i]
        cached = self._alloc_priority.get((i, st.rung))
        if cached is None:
            cached = self._alloc_priority[(i, st.rung)] = priority(
                self._config.tie_seed,
                "allocation",
                group_label(group_of(st.arm)),
                st.rung,
                self._key(i),
            )
        return cached

    # --- results, checkpoints, promotion -------------------------------------------------------

    def _apply(self, job: Job, result: RunResult) -> None:
        """Store the result. Nothing is decided on arrival: only the checkpoints it completes
        run, and only for a live arm still on the job's rung (a late result changes nothing)."""
        i = self._index[job.arm]
        st = self._states[i]
        st.results.append(result)
        if self._is_live(i) and st.rung == job.rung:
            self._run_checkpoints([group_of(st.arm)])

    def _groups(self) -> list[GroupKey]:
        return list(dict.fromkeys(group_of(st.arm) for st in self._states))

    def _closed(self, group: GroupKey, rung: int) -> bool:
        """True once (group, rung) can add no arm to the next rung."""
        return (
            group in self._halted
            or (group, rung) in self._promoted_out
            or (rung == 0 and group not in self._rung0_groups)
        )

    def _rung0_done(self) -> bool:
        return all(self._closed(g, 0) for g in self._rung0_groups)

    def _members_settled(self, group: GroupKey, rung: int) -> bool:
        """True once no arm can still join (group, rung): rung 0 from the start; rung >= 1 once
        every rung-0 group has promoted (rung-1 expansions); the final rung of a dense task once
        every group has promoted into it (final_expand copies finalists of every task there)."""
        if rung == 0:
            return True
        if not self._rung0_done():
            return False
        if rung < self._last_rung or group[0] not in DENSE_TASKS:
            return self._closed(group, rung - 1)
        return all(self._closed(g, rung - 1) for g in self._groups())

    def _run_checkpoints(self, groups: Iterable[GroupKey]) -> None:
        """Run every checkpoint of `groups` that is ready, in label order; a halt can settle
        a dense group's final rung, so a pass that halts is followed by one over every group."""
        todo = sorted(set(groups), key=group_label)
        for _ in range(_MAX_CHECKPOINT_PASSES):
            n_halted = len(self._halted)
            members: dict[tuple[GroupKey, int], list[int]] = {}
            for i in self._live():
                st = self._states[i]
                members.setdefault((group_of(st.arm), st.rung), []).append(i)
            for group in todo:
                self._group_checkpoints(group, members)
            if len(self._halted) == n_halted:
                return
            todo = sorted(self._groups(), key=group_label)
        raise RuntimeError(
            f"checkpoints did not settle in {_MAX_CHECKPOINT_PASSES} passes"
        )

    def _group_checkpoints(
        self, group: GroupKey, members: dict[tuple[GroupKey, int], list[int]]
    ) -> None:
        for rung in range(self._last_rung + 1):
            ks = [
                k
                for k in range(1, self._seeds[rung] + 1)
                if (group, rung, k) not in self._checkpoints
            ]
            if (
                not ks
                or group in self._halted
                or not self._members_settled(group, rung)
            ):
                continue
            live = members.get((group, rung), [])
            slots = {i: self._slots(i, rung) for i in live}
            for k in ks:
                live = [i for i in live if self._is_live(i)]
                if not self._checkpoint_ready(live, slots, k):
                    break
                self._checkpoint(group, rung, k, live, slots)
                if group in self._halted:
                    return

    def _checkpoint_ready(
        self, live: Sequence[int], slots: dict[int, list[_Slot]], k: int
    ) -> bool:
        """Checkpoint k (spec 4.4): every live protected arm has finished all its slots, every
        other live arm its slots 0 .. k-1."""
        for i in live:
            n = len(slots[i]) if self._states[i].arm.method in PROTECTED_METHODS else k
            if not all(slot.finished for slot in slots[i][:n]):
                return False
        return True

    def _checkpoint(
        self,
        group: GroupKey,
        rung: int,
        k: int,
        live: list[int],
        slots: dict[int, list[_Slot]],
    ) -> None:
        """(a) the storm check on slot k-1; (b) at the rung's last checkpoint, the arms with no
        ok seed fail and a failed `uniform` halts the group; (c) at rung >= 1, pruning on the
        slots 0 .. k-1 (spec 4.4, 4.5). The data it reads are complete once it is ready."""
        self._checkpoints.add((group, rung, k))
        # n (spec 4.5: "the group's arms with a result on slot k - 1") counts the arms live at
        # this checkpoint only. A stopped arm can still get results after it stopped (jobs in
        # flight), so counting it would make n depend on which late results had arrived.
        level = [i for i in live if slots[i][k - 1].has_result]
        failing = [i for i in level if slots[i][k - 1].evidence]
        c = self._config
        if storm_halts(
            len(level),
            len(failing),
            share=c.storm_share,
            min_failures=c.storm_min_failures,
            min_results=c.storm_min_results,
        ):
            causes = Counter(
                kind for i in failing for kind in set(slots[i][k - 1].evidence)
            )
            self._halt(group, rung, causes)
            return
        if k == self._seeds[rung]:
            no_ok = [i for i in live if not any(s.ok_auc is not None for s in slots[i])]
            for i in sorted(no_ok, key=lambda i: self._states[i].arm.label()):
                self._fail(i, rung)
            if any(self._states[i].arm.method == ANCHOR_METHOD for i in no_ok):
                self._halt(group, rung, Counter({"anchor_failed": 1}))
                return
        if rung >= 1 and k >= c.min_seeds_prune:
            self._prune(group, rung, k, [i for i in live if self._is_live(i)], slots)

    def _fail(self, i: int, rung: int) -> None:
        st = self._states[i]
        st.status, st.stop_reason = "failed", "failure"
        causes = Counter(
            r.failure_kind for r in self._rung_results(i, rung) if r.failure_kind
        )
        self._decisions.append(
            Decision(
                kind="fail",
                group=group_label(group_of(st.arm)),
                rung=rung,
                reason="failure",
                candidates=(
                    CandidateRecord(
                        arm=st.arm.label(),
                        score=None,
                        n_ok=0,
                        seed_failures=self._seed_failures(i, rung),
                    ),
                ),
                stopped=(st.arm.label(),),
                causes=tuple(sorted(causes.items())),
                tie_seed=self._config.tie_seed,
                n_results=self._n_results,
            )
        )

    def _halt(self, group: GroupKey, rung: int, causes: Counter[str]) -> None:
        """Every live arm of the group becomes `halted`, in one `halt` decision; arms that had
        already failed keep their own record (G3)."""
        stopped = [i for i in self._live() if group_of(self._states[i].arm) == group]
        for i in stopped:
            self._states[i].status, self._states[i].stop_reason = "halted", "halted"
        self._halted.add(group)
        self._decisions.append(
            Decision(
                kind="halt",
                group=group_label(group),
                rung=rung,
                reason="halt",
                stopped=tuple(sorted(self._states[i].arm.label() for i in stopped)),
                causes=tuple(sorted(causes.items())),
                tie_seed=self._config.tie_seed,
                n_results=self._n_results,
            )
        )

    def _prune(
        self,
        group: GroupKey,
        rung: int,
        k: int,
        live: list[int],
        slots: dict[int, list[_Slot]],
    ) -> None:
        """`selection.dominated` over the live arms with an ok result on the slot's own seed in
        every slot 0 .. k-1, compared on those k base seeds; one `prune` decision if it prunes
        anyone, recording what was compared (n_ok = k, the mean on those slots)."""
        values: dict[str, dict[int, float]] = {}
        index: dict[str, int] = {}
        for i in live:
            first = slots[i][:k]
            if all(s.ok_auc is not None and s.on_base for s in first):
                key = self._key(i)
                values[key] = {
                    _base_seed(rung, j): s.ok_auc
                    for j, s in enumerate(first)
                    if s.ok_auc is not None
                }
                index[key] = i
        protected = {
            key
            for key, i in index.items()
            if self._states[i].arm.method in PROTECTED_METHODS
        }
        c = self._config
        pruned, leader = dominated(
            values,
            protected=protected,
            min_seeds=c.min_seeds_prune,
            beta=c.beta,
            prior_sd=c.prior_sd,
            prior_dof=c.prior_dof,
            tie_seed=c.tie_seed,
            decision_id=(group_label(group), rung, k),
        )
        if not pruned:
            return
        assert leader is not None
        for key in pruned:
            st = self._states[index[key]]
            st.status, st.stop_reason = "pruned", "dominated"
        label = {key: self._states[i].arm.label() for key, i in index.items()}
        self._decisions.append(
            Decision(
                kind="prune",
                group=group_label(group),
                rung=rung,
                reason="dominated",
                candidates=tuple(
                    sorted(
                        (
                            CandidateRecord(
                                arm=label[key],
                                score=mean_score(v),
                                n_ok=len(v),
                                seed_failures=0,  # every participant is ok on slots 0 .. k-1
                            )
                            for key, v in values.items()
                        ),
                        key=lambda r: r.arm,
                    )
                ),
                stopped=tuple(sorted(label[key] for key in pruned)),
                leader=label[leader],
                tie_seed=c.tie_seed,
                n_results=self._n_results,
            )
        )

    def _rung_finished(self, group: GroupKey, rung: int) -> bool:
        if any(
            group_of(j.arm) == group and j.rung == rung for j in self._running.values()
        ):
            return False
        if any(
            (group, rung, k) not in self._checkpoints
            for k in range(1, self._seeds[rung] + 1)
        ):
            return False
        return not any(
            self._pending(i) for i in self._live() if self._in(i, group, rung)
        )

    def _ready_promotions(self) -> list[tuple[GroupKey, int]]:
        rung0_done = self._rung0_done()
        ready: list[tuple[GroupKey, int]] = []
        # Groups close in label order, not in the order their arms were added: the decision
        # log, and the order in which expansions are added, then do not follow the arm list.
        # A halted group is closed at every rung.
        for group in sorted(self._groups(), key=group_label):
            if group in self._halted:
                continue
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
        classes = self._duplicate_classes(protected + live, rung)
        if classes:
            _log.warning(
                "%s rung %d: arms that train identically (duplicate classes; each counts "
                "once for coverage): %s",
                group_label(group),
                rung,
                "; ".join(", ".join(c) for c in classes),
            )
        dup_class = {label: c[0] for c in classes for label in c}
        candidates = [
            replace(
                self._candidate(i, rung),
                dup_class=dup_class.get(self._states[i].arm.label()),
            )
            for i in live
        ]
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
                    group,
                    rung,
                    selection,
                    candidates,
                    by_key,
                    quota_base=len(entered),
                    duplicates=classes,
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
            for arm in arm_space(
                "rung1_expand",
                survivors=survivors,
                variants=self._config.allowed_variants,
            ):
                if arm not in self._index:
                    self._add_arm(arm, rung=1, status=entry)
        if new_rung == self._last_rung:
            for arm in arm_space("final_expand", survivors=survivors):
                if arm not in self._index:
                    self._add_arm(arm, rung=new_rung, status="final")

    def _duplicate_classes(
        self, arms: Iterable[int], rung: int
    ) -> tuple[tuple[str, ...], ...]:
        """The exact-duplicate classes (spec 5.8) among `arms` at `rung`, by label: from each
        ok result's (seed, train_fingerprint). The seed is the run's own, so a retry is only
        compared with a run on the same retry seed."""
        return duplicate_classes(
            RunKey(self._states[i].arm.label(), r.seed, r.train_fingerprint)
            for i in arms
            for r in self._rung_results(i, rung)
            if r.status == "ok"
        )

    def _candidate(self, i: int, rung: int) -> Candidate:
        st = self._states[i]
        aucs = self._ok_aucs_by_slot(i, rung)
        if not aucs:
            # The rung's last checkpoint fails every live arm with no ok seed before the
            # promotion can run, so a live arm here has at least one.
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
        """Seed slots of arm `i` at `rung` that are finished with no ok result."""
        return sum(s.finished and s.ok_auc is None for s in self._slots(i, rung))

    def _promotion_record(
        self,
        group: GroupKey,
        rung: int,
        selection: Selection,
        candidates: Sequence[Candidate],
        by_key: dict[str, int],
        *,
        quota_base: int,
        duplicates: tuple[tuple[str, ...], ...],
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
            duplicates=duplicates,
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

    def _append_result(self, result: RunResult, *, attempt: int) -> None:
        row = {**_result_to_json(result), "attempt": attempt}
        self._write(
            RESULTS_FILE, lambda: json.dumps(row, allow_nan=False) + "\n", append=True
        )
        self._n_results += 1

    def _job_json(self, job: Job) -> dict[str, int]:
        return {
            "arm": self._index[job.arm],
            "seed": job.seed,
            "rung": job.rung,
            "attempt": job.attempt,
        }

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
            "checkpoints": [
                [*_group_to_json(g), r, k] for g, r, k in self.checkpoints()
            ],
            "halted": [_group_to_json(g) for g in self.halted_groups()],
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
        ArmIdChangedError (a ValueError) if `arm_id_of` gives different ids than the saved
        ones, and ValueError if results.jsonl holds a result the state cannot account for."""
        path = state_dir / STATE_FILE
        state = json.loads(path.read_text(encoding="utf-8"))
        version = state.get("version") if isinstance(state, dict) else None
        if version != _STATE_VERSION:
            raise ValueError(
                f"{path} is a scheduler state of version {version!r}; this code reads "
                f"version {_STATE_VERSION} only. An older state belongs to a finished sweep "
                "(version 3 ran rung r on seeds 0 .. n-1, not 100 r + k) and is not migrated: "
                "resume it with the code that wrote it, or start a new state dir"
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
                raise ArmIdChangedError(
                    f"arm_id of {self._states[i].arm.label()}@rung{rung} changed from {saved_id} "
                    f"to {self._id_at[(i, rung)]}; the RunSpec defaults differ from the saved sweep"
                )
        self._promoted_out = {
            (_group_from_json(t, kw), r) for t, kw, r in state["promoted_out"]
        }
        self._checkpoints = {
            (_group_from_json(t, kw), r, k) for t, kw, r, k in state["checkpoints"]
        }
        self._halted = {_group_from_json(t, kw) for t, kw in state["halted"]}
        self._decisions = [decision_from_json(row) for row in state["decisions"]]
        for row in state["running"]:
            i, rung = row["arm"], row["rung"]
            arm = self._states[i].arm
            job = Job(
                arm=arm,
                seed=row["seed"],
                rung=rung,
                step_budget=self._budgets[rung],
                attempt=row["attempt"],
            )
            self._running[(self._id_at[(i, rung)], job.seed)] = job
        self._replay_results(state["n_results"])
        self._run_checkpoints(self._groups())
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
                result, attempt = _result_from_json(json.loads(line))
            except StaleResultError as e:
                # A whole row of another format, not a torn append: never truncate it.
                raise StaleResultError(f"{path} line {n}: {e}") from e
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                if n == len(lines) and n > n_applied:
                    self._truncate_torn_tail(path, keep=lines[:-1], error=e)
                    break
                raise ValueError(f"{path} line {n}: unreadable result ({e})") from e
            key = (result.arm_id, result.seed)
            where = self._ids.get(result.arm_id)
            if where is None:
                raise ValueError(f"{path} line {n}: result {key} matches no arm")
            i = where[0]
            earlier = sum((r.arm_id, r.seed) == key for r in self._states[i].results)
            if attempt != earlier:
                raise ValueError(
                    f"{path} line {n}: result {key} is attempt {attempt}, but {earlier} "
                    "earlier attempts are logged"
                )
            if n <= n_applied:
                self._states[i].results.append(result)
                continue
            job = self._running.pop(key, None)
            if job is None or job.attempt != attempt:
                raise ValueError(
                    f"{path} line {n}: result {key} attempt {attempt} matches no running job"
                )
            self._n_results = n
            self._apply(job, result)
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
    if fields.get("allowed_variants") is not None:
        fields["allowed_variants"] = tuple(
            _group_from_json(t, kw) for t, kw in fields["allowed_variants"]
        )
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


def _result_from_json(row: object) -> tuple[RunResult, int]:
    """A results.jsonl row as (RunResult, attempt). A row with other fields, older (one
    written before run result v3: `reached_reward`, `ever_succeeded_share`, no
    `failure_kind`; before task 5, no `attempt`; before v4, no `train_fingerprint`; before v5,
    no `pool_success_share`; before v6, no `train_wall_s` and `eval_wall_s`; before v7, no
    `optimizer_steps` and `optimizer_steps_planned`) or newer
    (fields a later version adds), is
    refused with `StaleResultError`, naming the missing and extra fields, never read as
    something else."""
    if not isinstance(row, dict):
        raise TypeError(f"result row is a {type(row).__name__}, not an object")
    if row.keys() != _ROW_FIELDS:
        raise StaleResultError(
            "result row is from another run result version than this code (v7, which "
            "adds optimizer_steps and optimizer_steps_planned to v6, which adds "
            "train_wall_s and eval_wall_s to v5, which adds pool_success_share to v4, "
            "which added train_fingerprint to v3): missing "
            f"{sorted(_ROW_FIELDS - row.keys())}, extra {sorted(row.keys() - _ROW_FIELDS)}; "
            "a sweep is resumed only by the code version that wrote it"
        )
    fields = dict(row)
    attempt = fields.pop("attempt")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 0:
        raise TypeError(f"attempt must be an int >= 0, got {attempt!r}")
    for name in _FLOAT_RESULT_FIELDS:
        if fields[name] is None:
            fields[name] = math.nan
    return RunResult(**fields), attempt


def _base_seed(rung: int, slot: int) -> int:
    """The seed of `slot` at `rung` before any retry: ``SEED_STRIDE * rung + slot`` (spec 4.4),
    so every rung runs fresh seeds and every arm of a rung shares them."""
    return SEED_STRIDE * rung + slot
