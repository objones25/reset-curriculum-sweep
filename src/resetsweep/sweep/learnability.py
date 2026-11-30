"""The learnability gate (spec 9.1) and its file, `learnability.json`: pure, no I/O but the file.

**The rule, and the statistic that decides it.** Spec 9.1: "A task group passes when some ok
pilot run, plain PPO included, has an eval after step 0 with success of at least 0.02 and at
least 0.02 above its own step-0 success." So the statistic is **some ok run**
(`GATE_STATISTIC = "some_ok_run"`): the group passes when at least one single ok run (any
arm, any seed, `uniform` included) passes, never an arm's mean or a median over seeds or arms.
A run passes when

    best_success >= GATE_MIN_SUCCESS  and  best_success - success_at_start >= GATE_MIN_RISE

with `RunResult.best_success`, the highest eval success after step 0 (the step-0 eval is
excluded, task 3), and `RunResult.success_at_start`, that same run's step-0 eval. Both
thresholds are 0.02 (spec 12). The comparisons are made on the decimals the floats print as
(`Fraction(repr(x))`), as `selection.storm_halts` does with its share, so 0.141 - 0.121 is
exactly 0.02 and passes; an eval success is k / eval_n, which prints exactly.

**Order of the checks** (each group gets exactly one `reason`):
1. `failure_storm`: the storm rule of spec 4.5, `selection.storm_halts` (ruling F13: imported,
   never copied), **per seed level**, as the sweep counts per slot (ruling R-C; controller
   ruling on the review of dc990ba). A seed level is a base seed: a run belongs to the level
   ``seed % RETRY_SEED_OFFSET``, so a training-failure retry on seed + 1000 counts with its
   base seed. On each level, `n` is the arms with a counted result there (an ok, training or
   non-finite result) and an arm is failing when any of its runs there had a training or
   non-finite failure. The group storms when any level meets `storm_halts`; `storm_seed` is
   the smallest such base seed. Never pooled over seeds: isolated failures on different seeds
   do not add up (pooled, 10 arms at a 5% failure rate storm by chance with probability 0.066
   at 2 seeds and 0.40 at 5, against 0.0115 per level). It counts arms, not runs, so one arm
   that fails is that arm's failure, not a storm. Checked before learning: a storming group
   fails whatever its other arms learned.
2. `no_ok_runs`: no ok run at all (every run failed, below the storm count). Never
   "no learning": nothing was measured.
3. `learned` (the only passing reason) or `no_learning`.

**Infrastructure failures never count** (`timeout`, `hang`, `worker_died` and `killed`): the
pilot reissues them on the same seed, and here they enter no storm count and no learning
check. They are reported (`n_infra`) only.

**Order and names (G1, G2).** Runs are sorted by (arm, seed, every result field) before
anything is computed, so no verdict depends on the order the runs arrive in or are listed in.
`passed`, `reason` and the counts depend on arm names only through which runs share an arm.
`best_arm` and `best_seed` name the run with the highest `best_success` among the passing runs
(else among the ok runs), ties going to the smallest (arm label, seed): informational, never a
decision. A verdict is therefore reproducible from the stored pilot results alone.

**The file** (`GateRecord.save` / `GateRecord.load`) is JSON with `format` `GATE_FORMAT` (2),
the pilot spec's name and the sha256 of its canonical content (`PilotSpec.digest`), the
commit the pilot ran at (`code_commit`: its `REPO_REF`, null when unknown), the budget, the settings per task family (env count, rollout length, whether calibration measured
the family or it ran on the fallback plan, and PPO config) the verdicts were measured at,
and one verdict per group in group order, each with its reason, statistic, thresholds, storm
thresholds, counts and per-arm numbers. It is written with sorted keys, so one record is
always the same bytes. The loader is strict, as `decisions.py` is: a format that is not the
int `GATE_FORMAT`, a missing or extra field anywhere, a value of the wrong type, a
non-finite number, a statistic, threshold or storm threshold other than this code's, a
`passed` that disagrees with its reason, or a `learned` verdict with no arm with a passing
run is refused (ValueError or TypeError).

**`check_gate`** (spec 9.2) compares a record against the sweep about to start: verdicts,
the budget against the sweep's rung-1 budget (owner decision D1, `gate_budget_problem`) and,
optionally, settings by equality. A full sweep adopts the record's per-family `num_envs` and
`ppo.lr` instead (ruling D2-A) and checks only what calibration does not decide
(`gate_settings_problems`).
"""

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from fractions import Fraction
from pathlib import Path
from typing import Any, Final, Literal, get_args

from resetsweep.ppo.update import START_CONFIG, PPOConfig
from resetsweep.sweep.arms import group_label
from resetsweep.sweep.calibration import LR_GRID, family_of, minibatch_for
from resetsweep.sweep.scheduler import (
    EVIDENCE_KINDS,
    RETRY_SEED_OFFSET,
    GroupKey,
    SchedulerConfig,
)
from resetsweep.sweep.selection import storm_halts
from resetsweep.train import RunResult

GATE_FORMAT: Final = 2  # 2: `code_commit` added (final review I2)
GATE_MIN_SUCCESS: Final = 0.02
GATE_MIN_RISE: Final = 0.02
Statistic = Literal["some_ok_run"]
GATE_STATISTIC: Final[Statistic] = "some_ok_run"
Reason = Literal["learned", "no_learning", "failure_storm", "no_ok_runs"]

# The storm thresholds are the scheduler's (spec 4.5): one place states them.
_STORM_DEFAULTS: Final = {
    f.name: f.default for f in fields(SchedulerConfig) if f.name.startswith("storm_")
}
_STORM_SHARE: Final[float] = _STORM_DEFAULTS["storm_share"]  # pyright: ignore[reportAssignmentType] # a dataclass field default
_STORM_MIN_FAILURES: Final[int] = _STORM_DEFAULTS["storm_min_failures"]  # pyright: ignore[reportAssignmentType] # a dataclass field default
_STORM_MIN_RESULTS: Final[int] = _STORM_DEFAULTS["storm_min_results"]  # pyright: ignore[reportAssignmentType] # a dataclass field default


@dataclass(frozen=True, kw_only=True)
class ArmNumbers:
    """One arm's runs in a group's pilot."""

    arm: str  # Arm.label()
    n_ok: int  # ok runs (seeds, retries included)
    n_failed: int  # training or non-finite failures
    n_infra: int  # infrastructure failures and kills, never counted
    n_passing: int  # ok runs that pass the rule
    best_success: float | None  # highest best_success over its ok runs
    best_rise: float | None  # highest best_success - success_at_start over its ok runs


@dataclass(frozen=True, kw_only=True)
class GateVerdict:
    group: str  # arms.group_label
    passed: bool
    reason: Reason
    statistic: Statistic = GATE_STATISTIC
    min_success: float = GATE_MIN_SUCCESS
    min_rise: float = GATE_MIN_RISE
    storm_share: float = _STORM_SHARE
    storm_min_failures: int = _STORM_MIN_FAILURES
    storm_min_results: int = _STORM_MIN_RESULTS
    best_arm: str | None  # see the module docstring: informational
    best_seed: int | None
    best_success: float | None
    best_rise: float | None
    # The storm counts of one seed level: `storm_seed` when the group storms, else the level
    # with the most failing arms (ties: the smallest base seed); see the module docstring.
    storm_seed: int | None  # the smallest base seed whose level storms, if any
    n_arms: int  # arms with a counted result on that level: the storm rule's n
    n_arms_failed: int  # of those, arms with a training or non-finite failure there
    n_ok: int  # runs
    n_failed: int  # runs with a training or non-finite failure
    n_infra: int  # runs lost to the infrastructure
    arms: tuple[ArmNumbers, ...]  # by arm label


@dataclass(frozen=True, kw_only=True)
class GateRecord:
    spec_name: str
    spec_sha256: str  # PilotSpec.digest(): sha256 of the spec's canonical content
    # The commit the pilot ran at: its REPO_REF, None when unknown (off the pod).
    code_commit: str | None
    budget_steps: int
    settings: Mapping[
        str, Mapping[str, Any]
    ]  # task family -> {"num_envs": int, "ppo": {...}}
    verdicts: tuple[GateVerdict, ...]  # sorted by group on construction

    def __post_init__(self) -> None:
        groups = [v.group for v in self.verdicts]
        twice = sorted({g for g in groups if groups.count(g) > 1})
        if twice:
            raise ValueError(f"more than one verdict for groups {twice}")
        ordered = tuple(sorted(self.verdicts, key=lambda v: v.group))
        object.__setattr__(self, "verdicts", ordered)

    def to_json(self) -> dict[str, Any]:
        return {
            "format": GATE_FORMAT,
            "spec_name": self.spec_name,
            "spec_sha256": self.spec_sha256,
            "code_commit": self.code_commit,
            "budget_steps": self.budget_steps,
            "settings": {f: dict(s) for f, s in self.settings.items()},
            "verdicts": [asdict(v) for v in self.verdicts],
        }

    def save(self, path: Path) -> None:
        """Write atomically (temp file, fsync, `os.replace`); sorted keys, so the same record is
        always the same bytes."""
        text = json.dumps(self.to_json(), sort_keys=True, indent=2, allow_nan=False)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            f.write(text + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "GateRecord":
        """The record in `path`; refuses anything but a `GATE_FORMAT` file of exactly this
        shape."""
        try:
            row = json.loads(
                path.read_text(encoding="utf-8"), parse_constant=_no_constant
            )
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: not JSON ({e})") from e
        try:
            return _record_from_json(row)
        except (ValueError, TypeError) as e:
            raise type(e)(f"{path}: {e}") from e


# --- the verdict ------------------------------------------------------------------------------


def _dec(x: float) -> Fraction:
    """`x` as the decimal it prints as."""
    return Fraction(repr(x))


def _check_ok(arm: str, r: RunResult) -> None:
    for name in ("best_success", "success_at_start"):
        value = getattr(r, name)
        if not (math.isfinite(value) and 0.0 <= value <= 1.0):
            raise ValueError(
                f"ok run {arm} seed {r.seed}: {name} must be a success rate in [0, 1], "
                f"got {value!r}"
            )


def _rise(r: RunResult) -> Fraction:
    return _dec(r.best_success) - _dec(r.success_at_start)


def _passes(r: RunResult) -> bool:
    return (
        r.status == "ok"
        # The floor is implied by the rise, since success_at_start >= 0; it is kept because
        # the spec states both (9.1).
        and _dec(r.best_success) >= _dec(GATE_MIN_SUCCESS)
        and _rise(r) >= _dec(GATE_MIN_RISE)
    )


def _is_evidence(r: RunResult) -> bool:
    return r.failure_kind is not None and r.failure_kind in EVIDENCE_KINDS


def _arm_numbers(arm: str, runs: Sequence[RunResult]) -> ArmNumbers:
    ok = [r for r in runs if r.status == "ok"]
    return ArmNumbers(
        arm=arm,
        n_ok=len(ok),
        n_failed=sum(_is_evidence(r) for r in runs),
        n_infra=sum(r.status != "ok" and not _is_evidence(r) for r in runs),
        n_passing=sum(_passes(r) for r in ok),
        best_success=max((r.best_success for r in ok), default=None),
        best_rise=float(max(_rise(r) for r in ok)) if ok else None,
    )


def _seed_levels(
    runs: Sequence[tuple[str, RunResult]],
) -> list[tuple[int, int, int]]:
    """(base seed, arms with a counted result there, of those arms failing there) per seed
    level, by base seed. A level's base seed is its smallest run seed: a retry is on base +
    1000 a and an infrastructure reissue on the base itself."""
    counted: dict[int, set[str]] = {}
    failing: dict[int, set[str]] = {}
    seeds: dict[int, int] = {}
    for arm, r in runs:
        if r.status != "ok" and not _is_evidence(r):
            continue  # infrastructure: never counted
        level = r.seed % RETRY_SEED_OFFSET
        seeds[level] = min(seeds.get(level, r.seed), r.seed)
        counted.setdefault(level, set()).add(arm)
        if _is_evidence(r):
            failing.setdefault(level, set()).add(arm)
    return [
        (seeds[lv], len(counted[lv]), len(failing.get(lv, set())))
        for lv in sorted(counted, key=lambda lv: seeds[lv])
    ]


def gate_verdict(
    group: str,
    runs: Sequence[tuple[str, RunResult]],
    *,
    storm_share: float = _STORM_SHARE,
    storm_min_failures: int = _STORM_MIN_FAILURES,
    storm_min_results: int = _STORM_MIN_RESULTS,
) -> GateVerdict:
    """The verdict for one group from its pilot runs, each as (arm label, result): the rule and
    the order of its checks are in the module docstring."""
    if not runs:
        raise ValueError(f"group {group}: no runs to judge")
    # Sorted first: nothing below sees the order the runs came in (G1).
    ordered = sorted(runs, key=lambda ar: (ar[0], ar[1].seed, repr(ar[1])))
    by_arm: dict[str, list[RunResult]] = {}
    for arm, r in ordered:
        if r.status == "ok":
            _check_ok(arm, r)
        by_arm.setdefault(arm, []).append(r)
    arms = tuple(_arm_numbers(a, rs) for a, rs in sorted(by_arm.items()))
    levels = _seed_levels(ordered)
    storming = [
        (seed, n, n_failed)
        for seed, n, n_failed in levels
        if storm_halts(
            n,
            n_failed,
            share=storm_share,
            min_failures=storm_min_failures,
            min_results=storm_min_results,
        )
    ]
    storm = bool(storming)
    shown = (
        storming[0] if storm else max(levels, key=lambda x: (x[2], -x[0]), default=None)
    )
    n_arms, n_arms_failed = (0, 0) if shown is None else (shown[1], shown[2])
    ok = [(a, r) for a, r in ordered if r.status == "ok"]
    passing = [(a, r) for a, r in ok if _passes(r)]
    reason: Reason
    if storm:
        reason = "failure_storm"
    elif not ok:
        reason = "no_ok_runs"
    else:
        reason = "learned" if passing else "no_learning"
    pool = passing or ok
    best = (
        min(pool, key=lambda ar: (-_dec(ar[1].best_success), ar[0], ar[1].seed))
        if pool
        else None
    )
    return GateVerdict(
        group=group,
        passed=reason == "learned",
        reason=reason,
        storm_share=storm_share,
        storm_min_failures=storm_min_failures,
        storm_min_results=storm_min_results,
        best_arm=None if best is None else best[0],
        best_seed=None if best is None else best[1].seed,
        best_success=None if best is None else best[1].best_success,
        best_rise=None if best is None else float(_rise(best[1])),
        storm_seed=storming[0][0] if storm else None,
        n_arms=n_arms,
        n_arms_failed=n_arms_failed,
        n_ok=sum(a.n_ok for a in arms),
        n_failed=sum(a.n_failed for a in arms),
        n_infra=sum(a.n_infra for a in arms),
        arms=arms,
    )


# --- check_gate -------------------------------------------------------------------------------


def gate_budget_problem(
    record: GateRecord,
    *,
    rung1_steps: int,
    r0_steps: int,
    groups: Sequence[GroupKey],
) -> str | None:
    """The problem when `record` was measured at a longer budget than the sweep's rung-1
    per-run budget (stale), naming `groups` and the fix; else None.

    Owner decision D1 (fix round 1 of task 11): the gate's budget may reach the SECOND rung's
    budget, not only the first. A slow group whose rung-0 arms show no success yet is promoted
    by the no-evidence rule (one per method, then per uncovered score family, then a seeded
    draw), so evidence-based selection for it starts at rung 1: a gate that proves learning
    within rung 1's budget is enough."""
    if record.budget_steps <= rung1_steps:
        return None
    labels = ", ".join(sorted(group_label(g) for g in set(groups)))
    return (
        f"stale gate file: measured at budget_steps {record.budget_steps}, longer than the "
        f"sweep's rung-1 budget ({rung1_steps} steps per run; r0 {r0_steps}). Set "
        f"SWEEP_R0_STEPS (sweep-launch --r0-steps) so that rung 1 reaches at least "
        f"{record.budget_steps}, or lower the learnability spec's budget_steps and rerun the "
        f"pilot. Tasks {labels}"
    )


def check_gate(
    record: GateRecord,
    *,
    groups: Sequence[GroupKey],
    rung1_steps: int | None,
    r0_steps: int | None = None,
    settings: Mapping[str, Mapping[str, Any]] | None,
) -> tuple[list[GroupKey], list[str]]:
    """(the groups admitted, in label order; the problems). Any problem means the sweep must not
    start. A group with no verdict is a problem; a failed verdict drops its group (not a
    problem); a record measured at a longer budget than the rung-1 budget is one problem
    (`gate_budget_problem`; skipped for `rung1_steps=None`, for a caller that sizes the rungs
    on the admitted groups and checks it after); with `settings`, a task family whose settings
    in the record differ from those (or are missing from either) is one problem naming every
    task of that family among `groups` with a verdict. `settings=None` skips that comparison,
    for a caller that adopts the record's settings and checks them with
    `gate_settings_problems` (ruling D2-A)."""
    verdicts = {v.group: v for v in record.verdicts}
    ordered = sorted(set(groups), key=group_label)
    problems: list[str] = []
    judged: list[GroupKey] = []
    for g in ordered:
        if group_label(g) in verdicts:
            judged.append(g)
        else:
            problems.append(
                f"{group_label(g)}: no learnability verdict in the gate file "
                f"(spec {record.spec_name}); add the group to the learnability spec and "
                "rerun the pilot"
            )
    budget = (
        None
        if rung1_steps is None
        else gate_budget_problem(
            record,
            rung1_steps=rung1_steps,
            r0_steps=rung1_steps if r0_steps is None else r0_steps,
            groups=judged,
        )
    )
    if budget is not None:
        problems.append(budget)
    if settings is not None:
        for family, tasks in sorted(_tasks_by_family(judged).items()):
            measured, sweep = record.settings.get(family), settings.get(family)
            if measured == sweep:
                continue
            differ = sorted(
                k
                for k in {*(measured or {}), *(sweep or {})}
                if (measured or {}).get(k) != (sweep or {}).get(k)
            )
            what = (
                "no settings"
                if measured is None or sweep is None
                else ", ".join(differ)
            )
            problems.append(
                f"stale gate file: family {family} differs from the sweep's ({what}): "
                f"measured {measured}, the sweep runs {sweep}; tasks {', '.join(tasks)}"
            )
    admitted = [g for g in judged if verdicts[group_label(g)].passed]
    return admitted, problems


def _tasks_by_family(groups: Sequence[GroupKey]) -> dict[str, list[str]]:
    tasks_of: dict[str, list[str]] = {}
    for g in sorted(set(groups), key=group_label):
        tasks_of.setdefault(family_of(g[0]), []).append(group_label(g))
    return tasks_of


# The PPO fields a gate must hold at START_CONFIG's value: every field but the two the plan
# sets per family (lr from calibration, the minibatch from the env count).
_PER_FAMILY_PPO: Final = frozenset({"lr", "minibatch_size"})
_PPO_FIELDS: Final = frozenset(f.name for f in fields(PPOConfig))


def gate_settings_problems(
    record: GateRecord,
    *,
    groups: Sequence[GroupKey],
    rollout_len: int,
    num_envs_grid: Sequence[int],
) -> list[str]:
    """Ruling D2-A: the sweep adopts the record's per-family `num_envs` and `ppo.lr`, so only
    what does not depend on calibration is checked here, per family of `groups`: the record
    has settings for it; `rollout_len` is the sweep's; `num_envs` is in the sweep's env grid;
    the PPO fields are exactly `PPOConfig`'s, `lr` is in `LR_GRID`, `minibatch_size` is
    `minibatch_for(num_envs, rollout_len)` and every other field is START_CONFIG's. One
    problem per family, naming each field that differs, the family's tasks and the fix."""
    problems: list[str] = []
    for family, tasks in sorted(_tasks_by_family(groups).items()):
        row = record.settings.get(family)
        named = f"family {family} (tasks {', '.join(tasks)})"
        if row is None:
            problems.append(
                f"stale gate file: no settings for {named}; rerun the pilot with these "
                "tasks in its spec"
            )
            continue
        differ = _settings_differences(
            row, rollout_len=rollout_len, num_envs_grid=num_envs_grid
        )
        if differ:
            problems.append(
                f"stale gate file: {named} was measured at settings this sweep cannot run: "
                f"{'; '.join(differ)}. Run the sweep with the pilot's settings, or rerun the "
                "pilot on this code"
            )
    return problems


def _settings_differences(
    row: Mapping[str, Any], *, rollout_len: int, num_envs_grid: Sequence[int]
) -> list[str]:
    out: list[str] = []
    num_envs, ppo = row["num_envs"], row["ppo"]
    if row["rollout_len"] != rollout_len:
        out.append(
            f"rollout_len {row['rollout_len']}, the sweep runs {rollout_len} "
            "(SWEEP_ROLLOUT_LEN)"
        )
    if num_envs not in num_envs_grid:
        out.append(
            f"num_envs {num_envs}, not in the sweep's env grid {tuple(num_envs_grid)} "
            "(SWEEP_NUM_ENVS_GRID)"
        )
    keys = set(ppo)
    if keys != _PPO_FIELDS:
        out.append(
            f"ppo fields differ from PPOConfig's: missing {sorted(_PPO_FIELDS - keys)}, "
            f"extra {sorted(keys - _PPO_FIELDS)}"
        )
        return out
    if ppo["lr"] not in LR_GRID:
        out.append(f"ppo.lr {ppo['lr']}, not in LR_GRID {LR_GRID}")
    want = minibatch_for(num_envs, row["rollout_len"])
    if ppo["minibatch_size"] != want:
        out.append(
            f"ppo.minibatch_size {ppo['minibatch_size']}, not "
            f"minibatch_for({num_envs}, {row['rollout_len']}) = {want}"
        )
    for name in sorted(_PPO_FIELDS - _PER_FAMILY_PPO):
        if ppo[name] != getattr(START_CONFIG, name):
            out.append(
                f"ppo.{name} {ppo[name]}, this code's is {getattr(START_CONFIG, name)}"
            )
    return out


# --- the strict loader ------------------------------------------------------------------------

_TOP_FIELDS: Final = frozenset(
    {
        "format",
        "spec_name",
        "spec_sha256",
        "code_commit",
        "budget_steps",
        "settings",
        "verdicts",
    }
)
_VERDICT_FIELDS: Final = frozenset(f.name for f in fields(GateVerdict))
_ARM_FIELDS: Final = frozenset(f.name for f in fields(ArmNumbers))
_SETTING_FIELDS: Final = frozenset({"num_envs", "rollout_len", "calibrated", "ppo"})
_HEX: Final = frozenset("0123456789abcdef")


def _no_constant(name: str) -> float:
    raise ValueError(f"numbers must be finite, got {name}")


def _keys(row: object, want: frozenset[str], what: str) -> Mapping[str, Any]:
    if not isinstance(row, dict):
        raise TypeError(f"{what} is a {type(row).__name__}, not an object")
    keys = {str(k) for k in row}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType] # JSON object keys
    if keys != want:
        raise ValueError(
            f"{what} fields differ: missing {sorted(want - keys)}, "
            f"extra {sorted(keys - want)}"
        )
    return row  # pyright: ignore[reportUnknownVariableType] # a JSON object, checked above


def _int(row: Mapping[str, Any], name: str, *, low: int = 0) -> int:
    value = row[name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {value!r}")
    if value < low:
        raise ValueError(f"{name} must be >= {low}, got {value}")
    return value


def _opt_int(row: Mapping[str, Any], name: str) -> int | None:
    return None if row[name] is None else _int(row, name)


def _float(row: Mapping[str, Any], name: str) -> float:
    value = row[name]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a number, got {value!r}")
    return float(value)


def _opt_float(row: Mapping[str, Any], name: str) -> float | None:
    return None if row[name] is None else _float(row, name)


def _str(row: Mapping[str, Any], name: str) -> str:
    value = row[name]
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {value!r}")
    return value


def _opt_str(row: Mapping[str, Any], name: str) -> str | None:
    return None if row[name] is None else _str(row, name)


def _list(row: Mapping[str, Any], name: str) -> list[Any]:
    value = row[name]
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list, got {value!r}")
    return value  # pyright: ignore[reportUnknownVariableType] # a JSON array


def _arm_from_json(row: object) -> ArmNumbers:
    r = _keys(row, _ARM_FIELDS, "arm numbers")
    return ArmNumbers(
        arm=_str(r, "arm"),
        n_ok=_int(r, "n_ok"),
        n_failed=_int(r, "n_failed"),
        n_infra=_int(r, "n_infra"),
        n_passing=_int(r, "n_passing"),
        best_success=_opt_float(r, "best_success"),
        best_rise=_opt_float(r, "best_rise"),
    )


def _verdict_from_json(row: object) -> GateVerdict:
    r = _keys(row, _VERDICT_FIELDS, "verdict")
    group = _str(r, "group")
    reason, statistic, passed = r["reason"], r["statistic"], r["passed"]
    if reason not in get_args(Reason):
        raise ValueError(f"{group}: reason {reason!r} is not one of {get_args(Reason)}")
    if statistic != GATE_STATISTIC:
        raise ValueError(
            f"{group}: statistic {statistic!r} is not this code's {GATE_STATISTIC!r}"
        )
    if not isinstance(passed, bool):
        raise TypeError(f"{group}: passed must be a bool, got {passed!r}")
    if passed != (reason == "learned"):
        raise ValueError(f"{group}: passed {passed} disagrees with reason {reason!r}")
    for name, want in (
        ("min_success", GATE_MIN_SUCCESS),
        ("min_rise", GATE_MIN_RISE),
        ("storm_share", _STORM_SHARE),
    ):
        if _float(r, name) != want:
            raise ValueError(f"{group}: {name} {r[name]!r} is not this code's {want}")
    for name, want in (
        ("storm_min_failures", _STORM_MIN_FAILURES),
        ("storm_min_results", _STORM_MIN_RESULTS),
    ):
        if _int(r, name) != want:
            raise ValueError(f"{group}: {name} {r[name]!r} is not this code's {want}")
    arms = tuple(_arm_from_json(a) for a in _list(r, "arms"))
    if reason == "learned" and not any(a.n_passing > 0 for a in arms):
        raise ValueError(f"{group}: a learned verdict with no arm with a passing run")
    return GateVerdict(
        group=group,
        passed=passed,
        reason=reason,
        statistic=statistic,
        min_success=_float(r, "min_success"),
        min_rise=_float(r, "min_rise"),
        storm_share=_float(r, "storm_share"),
        storm_min_failures=_int(r, "storm_min_failures", low=1),
        storm_min_results=_int(r, "storm_min_results", low=1),
        best_arm=_opt_str(r, "best_arm"),
        best_seed=_opt_int(r, "best_seed"),
        best_success=_opt_float(r, "best_success"),
        best_rise=_opt_float(r, "best_rise"),
        n_arms=_int(r, "n_arms"),
        n_arms_failed=_int(r, "n_arms_failed"),
        n_ok=_int(r, "n_ok"),
        n_failed=_int(r, "n_failed"),
        n_infra=_int(r, "n_infra"),
        storm_seed=_opt_int(r, "storm_seed"),
        arms=arms,
    )


def _settings_from_json(value: object) -> dict[str, dict[str, Any]]:
    if not isinstance(value, dict):
        raise TypeError(f"settings must be an object, got {value!r}")
    out: dict[str, dict[str, Any]] = {}
    for family, row in value.items():  # pyright: ignore[reportUnknownVariableType] # JSON object
        r = _keys(row, _SETTING_FIELDS, f"settings of {family}")
        ppo = r["ppo"]
        if not isinstance(ppo, dict):
            raise TypeError(f"settings of {family}: ppo must be an object, got {ppo!r}")
        calibrated = r["calibrated"]
        if not isinstance(calibrated, bool):
            raise TypeError(
                f"settings of {family}: calibrated must be true or false, got {calibrated!r}"
            )
        out[str(family)] = {
            "num_envs": _int(r, "num_envs", low=1),
            "rollout_len": _int(r, "rollout_len", low=1),
            "calibrated": calibrated,
            "ppo": ppo,
        }  # pyright: ignore[reportUnknownArgumentType] # JSON object
    return out


def _record_from_json(row: object) -> GateRecord:
    # The format first: an older file also lacks the fields its format did not have.
    version = row.get("format") if isinstance(row, dict) else None  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType] # JSON object
    if type(version) is not int or version != GATE_FORMAT:
        raise ValueError(
            f"gate file format {version!r} is not {GATE_FORMAT}, the one this code reads"
        )
    r = _keys(row, _TOP_FIELDS, "gate file")
    digest = _str(r, "spec_sha256")
    if len(digest) != 64 or not set(digest) <= _HEX:
        raise ValueError(
            f"spec_sha256 must be 64 lowercase hex characters, got {digest!r}"
        )
    return GateRecord(
        spec_name=_str(r, "spec_name"),
        spec_sha256=digest,
        code_commit=_opt_str(r, "code_commit"),
        budget_steps=_int(r, "budget_steps", low=1),
        settings=_settings_from_json(r["settings"]),
        verdicts=tuple(_verdict_from_json(v) for v in _list(r, "verdicts")),
    )
