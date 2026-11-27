"""Parse W&B run payloads into typed records, with integrity checks against the code.

Pure parsing: payload dicts in (id, name, state, job_type, created_at, config, summary and
optionally history), records out. No W&B access and no I/O.
"""

import dataclasses
import hashlib
import itertools
import json
import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from resetsweep.ppo.update import PPOConfig
from resetsweep.sweep.arms import Arm, Kw
from resetsweep.sweep.report import group_label as _group_label
from resetsweep.train import auc as _auc

RunKind = Literal["sweep", "tuning", "sweep_summary"]
Status = Literal["ok", "not_ok", "running"]
StatusSource = Literal["inferred", "state"]

EVALS_PER_RUN = 20
ROUND_BUDGET_RATIO = 3
SEED_ATTEMPT_STRIDE = 1000
_AUC_TOLERANCE = 1e-9
# Fields RunSpec.arm_id leaves out of the hash (train.py RunSpec.arm_id); `arm_id` is the hash.
_ARM_ID_EXCLUDED = frozenset({"seed", "device", "arm_id"})


class UnknownRunKind(ValueError):
    """A run that is neither a tuning run, a sweep run nor the sweep-level run."""


@dataclass(frozen=True)
class RunRecord:
    wandb_id: str
    name: str
    state: str
    created_at: str
    kind: RunKind
    task: str | None
    task_kw: str  # canonical JSON: sorted keys, "{}" when empty (same for method_kw, score_kw)
    method: str | None
    method_kw: str
    score: str | None
    score_kw: str
    group_label: str | None
    config_label: str | None
    arm_label: str | None
    arm_id: str | None
    seed: int | None
    base_seed: int | None
    attempt: int | None
    step_budget: int | None
    round: int | None
    status: Status
    status_source: StatusSource
    auc: float | None
    final_success: float | None
    reached_reward: float | None
    steps_to_first_reward: float | None
    ever_succeeded_share: float | None
    env_steps_total: float | None
    env_steps_train: float | None
    env_steps_walk: float | None
    env_steps_screen: float | None
    env_steps_scout: float | None
    wall_s: float | None
    steps_per_s: float | None
    arm_id_verified: bool | None
    auc_verified: bool | None
    config_json: str
    summary_json: str
    error: str | None = None


@dataclass(frozen=True)
class CurvePoint:
    wandb_id: str
    env_steps: int
    success: float
    ret: float | None
    reached: float | None


# --- classification ---------------------------------------------------------------------------


def infer_ladder(sweep_budgets: Iterable[int]) -> tuple[int, int, int]:
    """The three round budgets, ascending, from the sweep runs' budgets. Each round's budget is
    `ROUND_BUDGET_RATIO` times the previous one."""
    distinct = sorted(set(sweep_budgets))
    if len(distinct) != 3 or any(
        b != ROUND_BUDGET_RATIO * a for a, b in itertools.pairwise(distinct)
    ):
        raise ValueError(
            f"expected exactly 3 distinct budgets, each {ROUND_BUDGET_RATIO}x the previous, "
            f"got {distinct}"
        )
    return distinct[0], distinct[1], distinct[2]


def run_kind(config: Mapping[str, Any], job_type: str | None) -> RunKind:
    if job_type == "sweep":
        return "sweep_summary"
    every, budget = config.get("eval_every_steps"), config.get("step_budget")
    if not isinstance(every, int) or not isinstance(budget, int):
        raise UnknownRunKind(
            f"config has no integer eval_every_steps and step_budget: {dict(config)}"
        )
    if every == budget:
        return "tuning"
    # The sweep's budgets are not multiples of 20; eval_every is the budget floor-divided.
    if budget // EVALS_PER_RUN == every:
        return "sweep"
    raise UnknownRunKind(
        f"eval_every_steps={every} step_budget={budget} fits no run kind"
    )


# --- labels and canonical kw ------------------------------------------------------------------


def _kw(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return {} if value is None else value


def _score_kw(config_or_fields: Mapping[str, Any]) -> Mapping[str, Any]:
    """`score_kw` as RunSpec held it. W&B drops an empty nested dict, so `inverted`'s empty
    `inner_kw` (arms.py always sets it) is missing from the config and put back here."""
    kw = _kw(config_or_fields.get("score_kw"))
    if "inner" in kw and "inner_kw" not in kw:
        return {**kw, "inner_kw": {}}
    return kw


def _sorted_kw(value: Mapping[str, Any]) -> Kw:
    return tuple(
        (k, _sorted_kw(v) if isinstance(v, Mapping) else v)  # pyright: ignore[reportUnknownArgumentType] # nested kw
        for k, v in sorted(value.items())
    )


def _canonical(value: Mapping[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _arm(config: Mapping[str, Any]) -> Arm:
    return Arm(
        task=config["task"],
        task_kw=_sorted_kw(_kw(config.get("task_kw"))),
        method=config["method"],
        method_kw=_sorted_kw(_kw(config.get("method_kw"))),
        score=config.get("score"),
        score_kw=_sorted_kw(_score_kw(config)),
    )


def labels(config: Mapping[str, Any]) -> tuple[str, str, str]:
    """(group_label, config_label, arm_label); settings are sorted by key."""
    arm = _arm(config)
    return (
        _group_label((arm.task, arm.task_kw)),
        arm.label().split("/", 1)[1],
        arm.label(),
    )


# --- integrity checks -------------------------------------------------------------------------


_KW_KEYS = ("task_kw", "method_kw", "score_kw")
# Integral-valued settings in one config (p_task 0.0/1.0, trap_scale 2.0, lanes 5): far fewer
# than this in practice; the bound keeps the 2**n type search from running away.
_INT_LEAVES_MAX = 10


def _count_ints(value: Any) -> int:
    if isinstance(value, Mapping):
        return sum(_count_ints(v) for v in value.values())  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType] # kw values are arbitrary
    return int(isinstance(value, int) and not isinstance(value, bool))


def _retype(value: Any, floats: Iterator[bool]) -> Any:
    """`value` with each int leaf turned into a float where `floats` says so, in traversal order."""
    if isinstance(value, Mapping):
        return {k: _retype(v, floats) for k, v in value.items()}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType] # kw values are arbitrary
    if isinstance(value, int) and not isinstance(value, bool) and next(floats):
        return float(value)
    return value


_FLOAT_PPO_FIELDS = frozenset(
    f.name for f in dataclasses.fields(PPOConfig) if f.type is not int
)


def _match_arm_id(
    config: Mapping[str, Any],
) -> tuple[bool, dict[str, Mapping[str, Any]]]:
    """Find the reading of the W&B config that hashes to the stored `arm_id`, as
    `(verified, kw)` with `kw` the task/method/score kw dicts of that reading. W&B changes what
    the original config held in two ways, both undone here: it drops empty kw dicts or stores
    None (RunSpec hashed {}), and it stores a float with an integral value (vf_coef 1.0,
    p_task 1.0) as an int. PPO floats are known from `PPOConfig`; for kw settings the original
    type is not recorded, so each int leaf is tried both ways. With no match, `kw` keeps the
    W&B values and `verified` is False."""
    stored = config.get("arm_id")
    fields = {k: v for k, v in config.items() if k not in _ARM_ID_EXCLUDED}
    for key in _KW_KEYS:
        fields[key] = _kw(fields.get(key))
    fields["score_kw"] = _score_kw(fields)
    fields["ppo"] = {
        k: float(v) if k in _FLOAT_PPO_FIELDS and isinstance(v, int) else v
        for k, v in fields["ppo"].items()
    }
    n = sum(_count_ints(fields[key]) for key in _KW_KEYS)
    if n > _INT_LEAVES_MAX:
        raise ValueError(f"{n} integral kw settings; cannot search their types")
    for flags in itertools.product((False, True), repeat=n):
        it = iter(flags)
        typed = {key: _retype(fields[key], it) for key in _KW_KEYS}
        blob = json.dumps({**fields, **typed}, sort_keys=True, separators=(",", ":"))
        if hashlib.sha256(blob.encode()).hexdigest()[:16] == stored:
            return True, typed
    return False, {key: fields[key] for key in _KW_KEYS}


# --- summary values ---------------------------------------------------------------------------


def _num(summary: Mapping[str, Any], *keys: str) -> float | None:
    """First present key's value as a float; None for missing, null and NaN ("NaN" strings too)."""
    for key in keys:
        value = summary.get(key)
        if value is None:
            continue
        number = float(value)
        return None if math.isnan(number) else number
    return None


def _status(state: str, summary: Mapping[str, Any]) -> tuple[Status, StatusSource]:
    # Only the sweep's state files may set status_source "state"; W&B data alone is inferred.
    if state == "running":
        return "running", "inferred"
    if summary.get("auc") is None:
        return "not_ok", "inferred"
    return "ok", "inferred"


# --- curve ------------------------------------------------------------------------------------


def parse_curve(payload: Mapping[str, Any]) -> list[CurvePoint]:
    """Eval points from the history, in order. `step` is the x axis (metrics.WandbSink writes the
    env step there); `env_steps/total`, when logged on the row, must agree."""
    points: list[CurvePoint] = []
    for row in payload.get("history") or []:
        if row.get("eval/success") is None:
            continue
        if row.get("step") is None:
            raise ValueError(f"run {payload['id']}: eval row without `step`: {row}")
        step = int(row["step"])
        total = row.get("env_steps/total")
        if total is not None and total != step:
            raise ValueError(
                f"run {payload['id']}: step {step} disagrees with env_steps/total {total}"
            )
        points.append(
            CurvePoint(
                wandb_id=payload["id"],
                env_steps=step,
                success=float(row["eval/success"]),
                ret=_num(row, "eval/return"),
                reached=_num(row, "eval/reached_reward"),
            )
        )
    return points


def _auc_verified(
    points: list[CurvePoint], summary: Mapping[str, Any], step_budget: int | None
) -> bool | None:
    reported = _num(summary, "auc")
    if reported is None or step_budget is None or len(points) < 2:
        return None
    recomputed = _auc(
        [p.env_steps for p in points],
        [p.success for p in points],
        step_budget=step_budget,
    )
    return abs(recomputed - reported) <= _AUC_TOLERANCE


# --- runs -------------------------------------------------------------------------------------


def _round(
    kind: RunKind, budget: int | None, ladder: tuple[int, int, int] | None
) -> int | None:
    if kind != "sweep" or ladder is None:
        return None
    if budget not in ladder:
        raise ValueError(f"step_budget {budget} is not in the ladder {ladder}")
    return ladder.index(budget)


def parse_run(
    payload: Mapping[str, Any], *, ladder: tuple[int, int, int] | None
) -> RunRecord:
    config: Mapping[str, Any] = payload.get("config") or {}
    summary: Mapping[str, Any] = payload.get("summary") or {}
    state: str = payload["state"]
    kind = run_kind(config, payload.get("job_type"))
    status, status_source = _status(state, summary)
    common: dict[str, Any] = {
        "wandb_id": payload["id"],
        "name": payload["name"],
        "state": state,
        "created_at": payload["created_at"],
        "kind": kind,
        "status": status,
        "status_source": status_source,
        "config_json": json.dumps(config, sort_keys=True),
        "summary_json": json.dumps(summary, sort_keys=True),
    }
    if kind == "sweep_summary":
        return RunRecord(
            **common,
            task=None, task_kw="{}", method=None, method_kw="{}", score=None, score_kw="{}",
            group_label=None, config_label=None, arm_label=None,
            arm_id=None, seed=None, base_seed=None, attempt=None, step_budget=None, round=None,
            auc=None, final_success=None, reached_reward=None, steps_to_first_reward=None,
            ever_succeeded_share=None, env_steps_total=None, env_steps_train=None,
            env_steps_walk=None, env_steps_screen=None, env_steps_scout=None,
            wall_s=None, steps_per_s=None, arm_id_verified=None, auc_verified=None,
        )  # fmt: skip
    verified, kw = _match_arm_id(config)
    group, config_label, arm_label = labels({**config, **kw})
    seed: int = config["seed"]
    budget: int = config["step_budget"]
    return RunRecord(
        **common,
        task=config["task"],
        task_kw=_canonical(kw["task_kw"]),
        method=config["method"],
        method_kw=_canonical(kw["method_kw"]),
        score=config.get("score"),
        score_kw=_canonical(kw["score_kw"]),
        group_label=group,
        config_label=config_label,
        arm_label=arm_label,
        arm_id=config.get("arm_id"),
        seed=seed,
        base_seed=seed % SEED_ATTEMPT_STRIDE,
        attempt=seed // SEED_ATTEMPT_STRIDE,
        step_budget=budget,
        round=_round(kind, budget, ladder),
        auc=_num(summary, "auc"),
        final_success=_num(summary, "final_success"),
        reached_reward=_num(summary, "reached_reward"),
        steps_to_first_reward=_num(summary, "steps_to_first_reward"),
        ever_succeeded_share=_num(summary, "ever_succeeded_share"),
        env_steps_total=_num(summary, "env_steps/total"),
        env_steps_train=_num(summary, "env_steps_train", "env_steps/train"),
        env_steps_walk=_num(summary, "env_steps_walk", "env_steps/walk"),
        env_steps_screen=_num(summary, "env_steps_screen", "env_steps/screen"),
        env_steps_scout=_num(summary, "env_steps_scout", "env_steps/scout"),
        wall_s=_num(summary, "wall_s", "perf/wall_s"),
        steps_per_s=_num(summary, "perf/steps_per_s"),
        arm_id_verified=verified,
        auc_verified=_auc_verified(parse_curve(payload), summary, budget),
    )
