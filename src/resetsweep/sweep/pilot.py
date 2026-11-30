"""The pilot (spec 9.3): a fixed list of jobs with no selection, read from a TOML spec.

A pilot runs groups x arms x variants x seeds at one budget. `sweep-run` runs it as a mode
(task 11), with the same pool, budget guard and ledger as a sweep. With ``gate = true`` its
results feed the learnability gate (`learnability.py`, spec 9.1).

- **The pilot arm set** (`PILOT_ARMS`): one arm per method, built directly from (task, task
  settings, method, score), not taken from `arm_space("rung0")`, which holds sparse tasks only,
  so a dense group has pilot arms too. Each method's settings are those of its first rung-0
  arm, with ``p_task = P_TASK_DEFAULT``; the population methods and `buffer_scored` take the
  `random` score, which is always trusted. On a sparse task every pilot arm is a rung-0 arm.
- **The spec file.** Top-level keys `name`, `budget_steps`, `seeds`, `gate`, optional `methods`
  (omitted: the whole pilot set), `[[groups]]` (`task`, optional `task_kw`) and optional
  `[[variants]]` (`name`, optional `ppo` overrides of `PPOConfig` fields, optional `task_kw`
  added to the group's task settings; omitted: one variant, ``default``). Unknown keys and
  bad values are errors (ValueError). A variant named ``default`` has no overrides, and a
  variant never overwrites a group's own task setting. A gate spec runs the default variant
  only: the gate file records one PPO setting per family, which a variant would make untrue.
- **Seeds (ruled here).** Pilot seeds lie in [`PILOT_SEED_MIN`, `PILOT_SEED_MIN` + 1000), so
  a seed and its training retry (seed + 1000) never meet a sweep seed: a sweep runs base seeds
  100 r + k < 1000 and retries below 2000. A pilot at the first rung's budget runs the same
  RunSpec, and so the same `arm_id`, as the sweep's rung-0 arm; with shared seeds the two
  experiments' results would share (arm_id, seed) keys, which the duplicate detector, the
  ledger and the results pipeline key on, and the gate would choose groups on the very seeds
  the sweep then ranks. Disjoint ranges rule both out.
- **Job order (G1).** `PilotSpec.jobs()` nests groups x arms x variants x seeds, each level
  sorted by a stable key (group label, `arm_key`, variant name, seed), so the order does not
  follow the order the spec file lists anything in. `PilotSpec.digest()` is the sha256 of the
  spec's canonical content (sorted), so two files that list the same experiment in another
  order, or differ only in comments, have one digest; the gate file records it.
- **Failures** follow the sweep's rules (spec 4.5, `scheduler.slot_next_try`, the one copy):
  a `training` failure gets one retry on seed + 1000; a `non_finite` failure none; an
  infrastructure failure (`timeout`, `hang`, `worker_died`, or `killed`) is reissued on the
  same seed up to twice, as `Job.attempt` 1, 2, and never counts in the gate.
- **State.** `pilot_results.jsonl` in `state_dir` (none for `state_dir=None`) holds one line per
  result: the job's group label, arm label, variant, slot seed and attempt, and the result as
  the scheduler writes it. It is appended and fsynced on every `report` and read on
  construction; it is the only state. A job running when the pilot stopped has no line, so it
  is simply issued again. A last line that does not parse is a torn append: it is truncated
  with a warning and its job reruns; any other bad line, a line for a job the spec does not
  hold, or a result whose arm id differs from the one this code computes refuses to start.
- **The gate record** (`pilot_gate_record`) is computed from the stored results alone, so it is
  reproducible from `pilot_results.jsonl` (G2).
"""

import hashlib
import inspect
import json
import logging
import math
import os
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Final

from resetsweep.methods import METHODS, P_TASK_DEFAULT
from resetsweep.ppo.update import START_CONFIG, PPOConfig
from resetsweep.sweep.arms import Arm, Kw, group_label
from resetsweep.sweep.calibration import family_of
from resetsweep.sweep.learnability import GateRecord, gate_verdict
from resetsweep.sweep.scheduler import (
    RETRIES,
    RETRY_SEED_OFFSET,
    ArmState,
    ConflictingResultError,
    GroupKey,
    Job,
    RunDefaults,
    _result_from_json,  # pyright: ignore[reportPrivateUsage] # the scheduler's own result codec
    _result_to_json,  # pyright: ignore[reportPrivateUsage]
    arm_key,
    slot_next_try,
    spec_for,
)
from resetsweep.tasks.base import TASKS
from resetsweep.train import RunResult, RunSpec

_log = logging.getLogger(__name__)

PILOT_RESULTS_FILE: Final = "pilot_results.jsonl"
PILOT_SEED_MIN: Final = 10_000
_PILOT_SEED_END: Final = PILOT_SEED_MIN + RETRY_SEED_OFFSET
# Every seed a sweep runs, retries included, is below this (module docstring).
_SWEEP_SEED_END: Final = RETRY_SEED_OFFSET * (RETRIES + 1)
if PILOT_SEED_MIN < _SWEEP_SEED_END:
    raise RuntimeError(
        f"pilot seeds from {PILOT_SEED_MIN} would meet sweep seeds below {_SWEEP_SEED_END}"
    )

_P: Final = (("p_task", P_TASK_DEFAULT),)
PILOT_ARMS: Final[Mapping[str, tuple[Kw, str | None, Kw]]] = {
    "uniform": ((), None, ()),
    "point": ((), None, ()),
    "visited": (_P, None, ()),
    "phased": (_P, None, ()),
    "ball": (_P, "random", ()),
    "genetic": (_P, "random", ()),
    "walk": (_P, "random", ()),
    "buffer_scored": (_P, "random", ()),
    "own_success": (_P + (("order", "uniform"),), None, ()),
    "visited_count": (
        _P + (("count", "neighbour"),),
        "visit_count",
        (("post_reward", "count"),),
    ),
}
DEFAULT_VARIANT: Final = "default"
_NAME: Final = re.compile(r"[A-Za-z0-9_-]+")
_PPO_FIELDS: Final = frozenset(f.name for f in fields(PPOConfig))
_TOP_KEYS: Final = frozenset(
    {"name", "budget_steps", "seeds", "gate", "methods", "groups", "variants"}
)
_REQUIRED_KEYS: Final = frozenset({"name", "budget_steps", "seeds", "gate", "groups"})
_GROUP_KEYS: Final = frozenset({"task", "task_kw"})
_VARIANT_KEYS: Final = frozenset({"name", "ppo", "task_kw"})
_LINE_KEYS: Final = frozenset(
    {"group", "arm", "variant", "slot_seed", "attempt", "result"}
)
type Scalar = bool | int | float | str


def pilot_arms(group: GroupKey) -> list[Arm]:
    """One arm per method of `METHODS`, on `group`'s task with its task settings."""
    task, task_kw = group
    if task not in TASKS.names():
        raise ValueError(f"unknown task {task!r}; valid: {', '.join(TASKS.names())}")
    if set(PILOT_ARMS) != set(METHODS.names()):
        raise ValueError(
            f"PILOT_ARMS {sorted(PILOT_ARMS)} out of step with METHODS {METHODS.names()}"
        )
    return [
        Arm(task, task_kw, method, *PILOT_ARMS[method]) for method in METHODS.names()
    ]


@dataclass(frozen=True, kw_only=True)
class Variant:
    name: str
    ppo: Mapping[str, Any] = field(default_factory=dict)  # PPOConfig field overrides
    task_kw: Mapping[str, Any] = field(default_factory=dict)  # added to the group's


@dataclass(frozen=True)
class PilotJob(Job):
    """A pilot job; `rung` is always 0 and `seed` is the seed it runs (a retry's included)."""

    variant: str = DEFAULT_VARIANT

    def __post_init__(self) -> None:
        if self.rung != 0:
            raise ValueError(f"a pilot job is on rung 0, got {self.rung}")


@dataclass(frozen=True, kw_only=True)
class PilotSpec:
    name: str
    budget_steps: int
    seeds: tuple[int, ...]
    groups: tuple[GroupKey, ...]
    methods: tuple[str, ...] | None  # None: the whole pilot set
    variants: tuple[Variant, ...] = (Variant(name=DEFAULT_VARIANT),)
    gate: bool

    def __post_init__(self) -> None:
        _check_spec(self)

    def jobs(self) -> list[PilotJob]:
        """Groups x arms x variants x seeds, in that nesting order, each level sorted by its
        stable key (module docstring)."""
        out: list[PilotJob] = []
        for group in sorted(self.groups, key=group_label):
            arms = [
                a
                for a in pilot_arms(group)
                if self.methods is None or a.method in self.methods
            ]
            for arm in sorted(arms, key=arm_key):
                for variant in sorted(v.name for v in self.variants):
                    for seed in sorted(self.seeds):
                        out.append(
                            PilotJob(
                                arm=arm,
                                seed=seed,
                                rung=0,
                                step_budget=self.budget_steps,
                                variant=variant,
                            )
                        )
        return out

    def variant(self, name: str) -> Variant:
        for v in self.variants:
            if v.name == name:
                return v
        raise ValueError(f"spec {self.name} has no variant {name!r}")

    def digest(self) -> str:
        """sha256 of the spec's canonical content: the same for any listing order."""
        content = {
            "name": self.name,
            "budget_steps": self.budget_steps,
            "seeds": sorted(self.seeds),
            "gate": self.gate,
            "methods": None if self.methods is None else sorted(self.methods),
            "groups": sorted([t, [list(p) for p in kw]] for t, kw in self.groups),
            "variants": sorted(
                [v.name, sorted(v.ppo.items()), sorted(v.task_kw.items())]
                for v in self.variants
            ),
        }
        blob = json.dumps(
            content, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(blob.encode()).hexdigest()


# --- checks -----------------------------------------------------------------------------------


def _is_int(x: object) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _unique(values: Sequence[object], what: str) -> None:
    twice = sorted({repr(v) for v in values if values.count(v) > 1})
    if twice:
        raise ValueError(f"{what} listed more than once: {', '.join(twice)}")


def _check_task_kw(task: str, kw: Mapping[str, Any], what: str) -> None:
    for k, v in kw.items():
        if not isinstance(v, bool | int | float | str) or (
            isinstance(v, float) and not math.isfinite(v)
        ):
            raise ValueError(
                f"{what}: task setting {k} must be a finite scalar, got {v!r}"
            )
    try:
        inspect.signature(TASKS.get(task)).bind(**kw)
    except TypeError as e:
        raise ValueError(f"{what}: task {task} does not take {dict(kw)} ({e})") from e


def _check_ppo(ppo: Mapping[str, Any], what: str) -> None:
    unknown = sorted(set(ppo) - _PPO_FIELDS)
    if unknown:
        raise ValueError(
            f"{what}: unknown PPO fields {unknown}; valid: {sorted(_PPO_FIELDS)}"
        )
    for k, v in ppo.items():
        default = getattr(START_CONFIG, k)
        if isinstance(default, int) and not isinstance(default, bool):
            ok = _is_int(v)
        elif isinstance(default, float):
            ok = (_is_int(v) or isinstance(v, float)) and math.isfinite(v)
        elif isinstance(default, str):  # kl_policy; PPOConfig checks the value
            ok = isinstance(v, str)
        else:
            ok = default is None and (v is None or isinstance(v, int | float))
        if not ok:
            raise ValueError(f"{what}: PPO {k} = {v!r} is not of {k}'s type")
    try:
        replace(START_CONFIG, **ppo)
    except ValueError as e:
        raise ValueError(f"{what}: PPO overrides {dict(ppo)} are invalid ({e})") from e


def _check_variant(v: Variant) -> None:
    if not (isinstance(v.name, str) and _NAME.fullmatch(v.name)):
        raise ValueError(f"variant name must match {_NAME.pattern}, got {v.name!r}")
    if v.name == DEFAULT_VARIANT and (v.ppo or v.task_kw):
        raise ValueError(f"variant {DEFAULT_VARIANT!r} has no overrides, got {v}")
    _check_ppo(v.ppo, f"variant {v.name}")


def _check_spec(s: PilotSpec) -> None:
    if not (isinstance(s.name, str) and _NAME.fullmatch(s.name)):
        raise ValueError(f"spec name must match {_NAME.pattern}, got {s.name!r}")
    if not (_is_int(s.budget_steps) and s.budget_steps > 0):
        raise ValueError(f"budget_steps must be an int > 0, got {s.budget_steps!r}")
    if not isinstance(s.gate, bool):
        raise TypeError(f"gate must be true or false, got {s.gate!r}")
    if not s.seeds:
        raise ValueError("seeds must not be empty")
    _unique(list(s.seeds), "seeds")
    for seed in s.seeds:
        if not (_is_int(seed) and PILOT_SEED_MIN <= seed < _PILOT_SEED_END):
            raise ValueError(
                f"pilot seed {seed!r} is outside [{PILOT_SEED_MIN}, {_PILOT_SEED_END}), the "
                "range kept apart from every sweep seed and retry"
            )
    if not s.groups:
        raise ValueError("a pilot needs at least one group")
    _unique(list(s.groups), "groups")
    for task, kw in s.groups:
        pilot_arms((task, kw))  # an unknown task raises
        _check_task_kw(task, dict(kw), f"group {group_label((task, kw))}")
    if s.methods is not None:
        if not s.methods:
            raise ValueError(
                "methods must not be empty; omit it for the whole pilot set"
            )
        _unique(list(s.methods), "methods")
        unknown = sorted(set(s.methods) - set(METHODS.names()))
        if unknown:
            raise ValueError(f"unknown methods {unknown}; valid: {METHODS.names()}")
    if not s.variants:
        raise ValueError("a pilot needs at least one variant")
    _unique([v.name for v in s.variants], "variants")
    for v in s.variants:
        _check_variant(v)
        for task, kw in s.groups:
            label = f"variant {v.name} on {group_label((task, kw))}"
            clash = sorted(set(v.task_kw) & {k for k, _ in kw})
            if clash:
                raise ValueError(f"{label}: would overwrite the group's {clash}")
            _check_task_kw(task, {**dict(kw), **v.task_kw}, label)
    if s.gate and s.variants != (Variant(name=DEFAULT_VARIANT),):
        raise ValueError(
            "a gate spec runs the default variant only: the gate file records one PPO "
            "setting per task family"
        )


# --- the TOML file ----------------------------------------------------------------------------


def _table(
    row: object, keys: frozenset[str], required: frozenset[str], what: str
) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise TypeError(f"{what} must be a table, got {row!r}")
    unknown = sorted(set(row) - keys)  # pyright: ignore[reportUnknownArgumentType] # TOML table
    missing = sorted(required - set(row))  # pyright: ignore[reportUnknownArgumentType] # TOML table
    if unknown or missing:
        raise ValueError(f"{what}: unknown keys {unknown}, missing keys {missing}")
    return row  # pyright: ignore[reportUnknownVariableType] # a TOML table, checked above


def _kw_table(value: object, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{what} must be a table, got {value!r}")
    return dict(value)  # pyright: ignore[reportUnknownArgumentType] # a TOML table


def _list_of(value: object, what: str) -> list[Any]:
    if not isinstance(value, list):
        raise TypeError(f"{what} must be an array, got {value!r}")
    return value  # pyright: ignore[reportUnknownVariableType] # a TOML array


def load_pilot_spec(path: Path) -> PilotSpec:
    """The `PilotSpec` in a TOML file (module docstring); ValueError on anything else."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{path}: not TOML ({e})") from e
    try:
        top = _table(data, _TOP_KEYS, _REQUIRED_KEYS, "the spec")
        groups: list[GroupKey] = []
        for i, g in enumerate(_list_of(top["groups"], "groups")):
            row = _table(g, _GROUP_KEYS, frozenset({"task"}), f"groups[{i}]")
            kw = _kw_table(row.get("task_kw", {}), f"groups[{i}].task_kw")
            groups.append((row["task"], tuple(sorted(kw.items()))))
        variants: list[Variant] = []
        for i, v in enumerate(_list_of(top.get("variants", []), "variants")):
            row = _table(v, _VARIANT_KEYS, frozenset({"name"}), f"variants[{i}]")
            variants.append(
                Variant(
                    name=row["name"],
                    ppo=_kw_table(row.get("ppo", {}), f"variants[{i}].ppo"),
                    task_kw=_kw_table(row.get("task_kw", {}), f"variants[{i}].task_kw"),
                )
            )
        methods = top.get("methods")
        return PilotSpec(
            name=top["name"],
            budget_steps=top["budget_steps"],
            seeds=tuple(_list_of(top["seeds"], "seeds")),
            groups=tuple(groups),
            methods=None if methods is None else tuple(_list_of(methods, "methods")),
            variants=tuple(variants) or (Variant(name=DEFAULT_VARIANT),),
            gate=top["gate"],
        )
    except (ValueError, TypeError) as e:
        raise ValueError(f"{path}: {e}") from e


def pilot_run_spec(job: PilotJob, spec: PilotSpec, defaults: RunDefaults) -> RunSpec:
    """`spec_for` the job, with its variant's PPO overrides and task settings applied."""
    if job.step_budget != spec.budget_steps:
        raise ValueError(
            f"job budget {job.step_budget} is not spec {spec.name}'s {spec.budget_steps}"
        )
    variant = spec.variant(job.variant)
    base = spec_for(
        job.arm, seed=job.seed, step_budget=job.step_budget, defaults=defaults
    )
    return replace(
        base,
        ppo=replace(base.ppo, **variant.ppo),
        task_kw={**base.task_kw, **variant.task_kw},
    )


# --- the scheduler ----------------------------------------------------------------------------


@dataclass(frozen=True)
class _SlotKey:
    arm: str  # Arm.label()
    variant: str
    seed: int  # the slot's own seed


class PilotScheduler:
    """The pilot's fixed job list as a `main.SchedulerLike` (module docstring)."""

    def __init__(
        self,
        spec: PilotSpec,
        *,
        state_dir: Path | None,
        arm_id_of: Callable[[PilotJob], str],
    ) -> None:
        self._spec = spec
        self._dir = state_dir
        self._jobs = spec.jobs()
        self._ids = [arm_id_of(j) for j in self._jobs]
        owner: dict[str, tuple[str, str]] = {}
        for job, arm_id in zip(self._jobs, self._ids, strict=True):
            run = (job.arm.label(), job.variant)
            if owner.setdefault(arm_id, run) != run:
                raise ValueError(
                    f"{run} and {owner[arm_id]} have one arm id {arm_id}: they are the same "
                    "run, and their results would collide"
                )
        self._slot = {
            _SlotKey(j.arm.label(), j.variant, j.seed): i
            for i, j in enumerate(self._jobs)
        }
        self._results: list[list[RunResult]] = [[] for _ in self._jobs]
        self._log: list[tuple[int, RunResult]] = []
        self._running: dict[tuple[str, int], tuple[int, PilotJob]] = {}
        if state_dir is not None:
            self._read(state_dir / PILOT_RESULTS_FILE)

    # --- SchedulerLike ---

    def next_jobs(self, k: int, *, max_rung: int | None = None) -> list[Job]:
        """Up to `k` jobs: every unfinished slot with nothing running, in `jobs()` order."""
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        if max_rung is not None and max_rung < 0:
            raise ValueError(f"max_rung must be >= 0, got {max_rung}")
        out: list[Job] = []
        for i, base in enumerate(self._jobs):
            if len(out) == k:
                break
            nxt = slot_next_try(base.seed, self._results[i])
            if nxt is None or (self._ids[i], nxt[0]) in self._running:
                continue
            job = replace(base, seed=nxt[0], attempt=nxt[1])
            self._running[(self._ids[i], job.seed)] = (i, job)
            out.append(job)
        return out

    def report(self, result: RunResult) -> None:
        """Record the result of a running job and append it to `pilot_results.jsonl`."""
        key = (result.arm_id, result.seed)
        entry = self._running.pop(key, None)
        if entry is None:
            self._check_duplicate(result)
            _log.debug("ignoring duplicate result %s", key)
            return
        if result.status == "ok" and not math.isfinite(result.auc):
            self._running[key] = entry
            raise ValueError(f"ok result {key} has non-finite auc {result.auc}")
        i, job = entry
        self._append(i, job, result)
        self._results[i].append(result)
        self._log.append((i, result))

    def is_live(self, job: Job) -> bool:
        """Always True: a pilot stops nothing."""
        del job
        return True

    def done(self) -> bool:
        return not self._running and all(
            slot_next_try(j.seed, r) is None
            for j, r in zip(self._jobs, self._results, strict=True)
        )

    def promotions(self) -> None:
        """Nothing to promote: a pilot has no selection."""

    def states(self) -> tuple[ArmState, ...]:
        """One per pilot arm (its variants together), rung 0: `active` while a slot of it is
        unfinished, then `final`."""
        by_arm: dict[Arm, list[int]] = {}
        for i, j in enumerate(self._jobs):
            by_arm.setdefault(j.arm, []).append(i)
        out: list[ArmState] = []
        for arm, idx in by_arm.items():
            pending = any(
                slot_next_try(self._jobs[i].seed, self._results[i]) is not None
                for i in idx
            )
            results = [r for i in idx for r in self._results[i]]
            out.append(ArmState(arm, 0, results, "active" if pending else "final"))
        return tuple(out)

    def save(self) -> None:
        """Nothing to save: every result is appended and fsynced as it is reported."""

    def results(self) -> list[tuple[PilotJob, RunResult]]:
        """Every recorded result with its slot's job (the slot's own seed), in record order."""
        return [(self._jobs[i], r) for i, r in self._log]

    # --- the results file ---

    def _check_duplicate(self, result: RunResult) -> None:
        key = (result.arm_id, result.seed)
        recorded = [r for _, r in self._log if (r.arm_id, r.seed) == key]
        if not recorded:
            raise ValueError(f"result {key} matches no running or recorded job")
        if _result_to_json(recorded[-1]) != _result_to_json(result):
            raise ConflictingResultError(
                f"result {key} differs from the recorded one: {recorded[-1]} vs {result}"
            )

    def _append(self, i: int, job: PilotJob, result: RunResult) -> None:
        if self._dir is None:
            return
        base = self._jobs[i]
        row = {
            "group": group_label((base.arm.task, base.arm.task_kw)),
            "arm": base.arm.label(),
            "variant": base.variant,
            "slot_seed": base.seed,
            "attempt": job.attempt,
            "result": _result_to_json(result),
        }
        with (self._dir / PILOT_RESULTS_FILE).open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def _read(self, path: Path) -> None:
        if not path.exists():
            return
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        for n, line in enumerate(lines, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                if n == len(lines):
                    self._truncate(path, keep=lines[:-1], error=e)
                    return
                raise ValueError(f"{path} line {n}: unreadable ({e})") from e
            try:
                self._replay(row)
            except (ValueError, TypeError, KeyError) as e:
                raise ValueError(f"{path} line {n}: {e}") from e

    def _replay(self, row: object) -> None:
        if not isinstance(row, dict) or set(row) != _LINE_KEYS:  # pyright: ignore[reportUnknownArgumentType] # JSON object
            raise ValueError(f"a pilot result line has the keys {sorted(_LINE_KEYS)}")
        key = _SlotKey(row["arm"], row["variant"], row["slot_seed"])
        i = self._slot.get(key)
        if i is None:
            raise ValueError(f"no job of spec {self._spec.name} is {key}")
        if not isinstance(row["result"], dict):
            raise TypeError(f"{key}: result must be an object, got {row['result']!r}")
        result, attempt = _result_from_json(
            {**row["result"], "attempt": row["attempt"]}
        )
        nxt = slot_next_try(self._jobs[i].seed, self._results[i])
        if result.arm_id != self._ids[i]:
            raise ValueError(
                f"{key}: recorded arm id {result.arm_id}, this code computes {self._ids[i]}"
            )
        if nxt != (result.seed, attempt):
            raise ValueError(
                f"{key}: result seed {result.seed} attempt {attempt}, expected {nxt}"
            )
        self._results[i].append(result)
        self._log.append((i, result))

    @staticmethod
    def _truncate(path: Path, *, keep: list[str], error: Exception) -> None:
        size = len("".join(keep).encode("utf-8"))
        _log.warning(
            "%s: last line is a torn append (%s); truncating to %d bytes, its job reruns",
            path,
            error,
            size,
        )
        with path.open("r+b") as f:
            f.truncate(size)
            f.flush()
            os.fsync(f.fileno())


# --- the report and the gate ------------------------------------------------------------------


def _ordered(
    results: Sequence[tuple[PilotJob, RunResult]],
) -> list[tuple[PilotJob, RunResult]]:
    return sorted(results, key=lambda jr: (jr[1].seed, repr(jr[1])))


def pilot_report(
    spec: PilotSpec, results: Sequence[tuple[PilotJob, RunResult]]
) -> dict[str, Any]:
    """One row per (group, arm, variant) of the spec, in `jobs()` order: the ok runs' seeds
    with their aucs, best_success, success_at_start and steps_to_first_success (aligned, by
    seed), and every failure as {seed, kind, error}."""
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for job in spec.jobs():
        rows.setdefault(
            (job.arm.label(), job.variant),
            {
                "group": group_label((job.arm.task, job.arm.task_kw)),
                "arm": job.arm.label(),
                "variant": job.variant,
                "seeds": [],
                "aucs": [],
                "best_success": [],
                "success_at_start": [],
                "steps_to_first_success": [],
                "failures": [],
            },
        )
    for job, r in _ordered(results):
        row = rows.get((job.arm.label(), job.variant))
        if row is None:
            raise ValueError(
                f"result for {job.arm.label()} {job.variant} is not in spec {spec.name}"
            )
        if r.status == "ok":
            row["seeds"].append(r.seed)
            row["aucs"].append(r.auc)
            row["best_success"].append(r.best_success)
            row["success_at_start"].append(r.success_at_start)
            row["steps_to_first_success"].append(r.steps_to_first_success)
        else:
            row["failures"].append(
                {"seed": r.seed, "kind": r.failure_kind, "error": r.error}
            )
    return {
        "name": spec.name,
        "spec_sha256": spec.digest(),
        "budget_steps": spec.budget_steps,
        "rows": list(rows.values()),
    }


def pilot_gate_record(
    spec: PilotSpec,
    results: Sequence[tuple[PilotJob, RunResult]],
    *,
    settings: Mapping[str, Mapping[str, Any]],
    code_commit: str | None,
) -> GateRecord:
    """The gate record of a gate spec: one verdict per group from its results alone, with the
    settings (per task family: env count and PPO config) and the commit (`REPO_REF`, None when
    unknown) the pilot ran at."""
    if not spec.gate:
        raise ValueError(f"spec {spec.name} is not a gate spec (gate = false)")
    families = sorted({family_of(task) for task, _ in spec.groups})
    missing = [f for f in families if f not in settings]
    if missing:
        raise ValueError(f"no settings for task families {missing}")
    runs: dict[str, list[tuple[str, RunResult]]] = {
        group_label(g): [] for g in spec.groups
    }
    for job, r in results:
        label = group_label((job.arm.task, job.arm.task_kw))
        if label not in runs:
            raise ValueError(f"result for group {label}, not in spec {spec.name}")
        runs[label].append((job.arm.label(), r))
    empty = sorted(g for g, rs in runs.items() if not rs)
    if empty:
        raise ValueError(f"groups {empty} have no pilot result to judge")
    return GateRecord(
        spec_name=spec.name,
        spec_sha256=spec.digest(),
        code_commit=code_commit,
        budget_steps=spec.budget_steps,
        settings={f: dict(settings[f]) for f in families},
        verdicts=tuple(gate_verdict(g, rs) for g, rs in sorted(runs.items())),
    )
