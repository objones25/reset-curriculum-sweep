"""W&B payload dicts in the export's shape, built from the real `RunSpec` so arm ids are real."""

import copy
import hashlib
from typing import Any, Literal

from resetsweep.ppo.update import START_CONFIG
from resetsweep.train import RunSpec, auc

LADDER = (8071729, 24215187, 72645561)
# The commit W&B recorded on the first sweep's runs (`run.commit`).
FIRST_SWEEP_COMMIT = "827bf3e79a45faae0716135d93482f817b963e83"
_EVAL_EVERY = {8071729: 403586, 24215187: 1210759, 72645561: 3632278}


def _spec(*, task: str, budget: int, eval_every: int, seed: int, **kw: Any) -> RunSpec:
    return RunSpec(
        task=task,
        method=kw.get("method", "uniform"),
        method_kw=kw.get("method_kw", {}),
        task_kw=kw.get("task_kw", {}),
        score=kw.get("score"),
        score_kw=kw.get("score_kw", {}),
        seed=seed,
        step_budget=budget,
        num_envs=4096,
        rollout_len=24,
        ppo=START_CONFIG,
        eval_every_steps=eval_every,
        device="cuda:0",
    )


Schema = Literal["v1", "v2"]


def _summary(*, with_auc: bool = True, schema: Schema = "v2") -> dict[str, Any]:
    """A W&B summary: the last logged values, then, for a run that finished, what `train.run`
    wrote at its end. `v2` is what `train.run` writes now (`train.py`, `sink.summary`); `v1` is
    the first sweep's summary (sweep-20261126-044842), before the audit fixes renamed the
    first-success keys and replaced `ever_succeeded_share`."""
    out: dict[str, Any] = {
        "_runtime": 16,
        "env_steps/total": 8071720,
        "env_steps/train": 8071720,
        "eval/success": 0.5,
        "perf/steps_per_s": 5.0e5,
        "perf/wall_s": 16.0,
        "step": 8071720,
    }
    if schema == "v1":
        out["ic/never_succeeded_share"] = "NaN"
    if not with_auc:
        return out
    out.update(
        auc=0.25,
        status="ok",
        final_success=0.5,
        env_steps_train=8071720,
        env_steps_walk=0,
        env_steps_screen=0,
        env_steps_scout=0,
        wall_s=16.0,
        seed=0,
    )
    if schema == "v1":
        out.update(
            reached_reward=1.0,
            steps_to_first_reward=4096,
            ever_succeeded_share="NaN",
        )
    else:
        out.update(
            reached_success=1.0,
            steps_to_first_success=4096,
            success_at_start=0.0,
            best_success=0.75,
            pool_success_share="NaN",
            train_wall_s=12.0,
            eval_wall_s=3.0,
            optimizer_steps=96,
            optimizer_steps_planned=120,
        )
    return out


def _wandb_coerce(value: Any) -> Any:
    """W&B stores a float with an integral value (1.0, 0.0) as an int and drops empty dicts;
    reproduce both."""
    if isinstance(value, dict):
        return {k: _wandb_coerce(v) for k, v in value.items() if v != {}}
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _payload(
    spec: RunSpec,
    *,
    state: str = "finished",
    with_auc: bool = True,
    schema: Schema = "v2",
) -> dict[str, Any]:
    summary = _summary(with_auc=with_auc, schema=schema)
    if with_auc and schema == "v2":
        run_key = f"{spec.arm_id()}-s{spec.seed}"
        summary["arm_id"] = spec.arm_id()
        # One fingerprint per run: no two fixture runs trained alike.
        summary["train_fingerprint"] = hashlib.sha256(run_key.encode()).hexdigest()[:16]
    return {
        "id": f"id{spec.seed}x{spec.step_budget}",
        "name": f"{spec.task}/{spec.method}/-/{spec.arm_id()}-s{spec.seed}",
        "state": state,
        "job_type": None,
        "created_at": "2026-11-26T04:49:09Z",
        "commit": FIRST_SWEEP_COMMIT,
        "config": _wandb_coerce(spec.config()),
        "summary": summary,
    }


def rung0_payload(seed: int = 0) -> dict[str, Any]:
    b = LADDER[0]
    return _payload(_spec(task="maze", budget=b, eval_every=_EVAL_EVERY[b], seed=seed))


def as_first_sweep(payload: dict[str, Any]) -> dict[str, Any]:
    """`payload` as the first sweep stored it: the old summary keys (schema v1)."""
    out = copy.deepcopy(payload)
    finished = out["summary"].get("auc") is not None
    old = _summary(with_auc=finished, schema="v1")
    if finished:
        old["auc"] = out["summary"]["auc"]
    out["summary"] = old
    return out


def first_sweep_payload(seed: int = 0) -> dict[str, Any]:
    """`rung0_payload` as the first sweep stored it (schema v1)."""
    return as_first_sweep(rung0_payload(seed=seed))


def final_round_payload() -> dict[str, Any]:
    b = LADDER[2]
    return _payload(_spec(task="maze", budget=b, eval_every=_EVAL_EVERY[b], seed=0))


def retry_payload(seed: int = 1001) -> dict[str, Any]:
    return rung0_payload(seed=seed)


def no_auc_payload() -> dict[str, Any]:
    b = LADDER[0]
    spec = _spec(task="maze", budget=b, eval_every=_EVAL_EVERY[b], seed=3)
    return _payload(spec, with_auc=False)


def running_payload() -> dict[str, Any]:
    b = LADDER[0]
    spec = _spec(task="maze", budget=b, eval_every=_EVAL_EVERY[b], seed=4)
    return _payload(spec, state="running", with_auc=False)


def tuning_payload() -> dict[str, Any]:
    return _payload(_spec(task="arm_dense", budget=983040, eval_every=983040, seed=0))


def sweep_summary_payload() -> dict[str, Any]:
    return {
        "id": "p8remenq",
        "name": "sweep-20261126-044842-sweep",
        "state": "running",
        "job_type": "sweep",
        "created_at": "2026-11-26T04:48:47Z",
        "commit": FIRST_SWEEP_COMMIT,
        "config": {"sweep_id": "sweep-20261126-044842"},
        "summary": {"jobs_done": 3288, "spent_usd": 34.2},
    }


def tampered_lr_payload() -> dict[str, Any]:
    p = rung0_payload()
    p["config"]["ppo"]["lr"] = 0.002
    return p


def none_kw_payload() -> dict[str, Any]:
    """W&B stores empty task_kw/score_kw as None in some runs; the arm id was hashed with {}."""
    p = rung0_payload()
    p["config"]["task_kw"] = None
    p["config"]["score_kw"] = None
    return p


def int_valued_kw_payload() -> dict[str, Any]:
    """p_task=1.0 and trap_scale=2.0 reach W&B as ints; lanes=5 really is an int."""
    b = LADDER[1]
    spec = _spec(
        task="maze_trap",
        budget=b,
        eval_every=_EVAL_EVERY[b],
        seed=0,
        task_kw={"lanes": 5, "trap_scale": 2.0},
        method="buffer_scored",
        method_kw={"p_task": 1.0},
        score="slope",
        score_kw={"form": "abs"},
    )
    return _payload(spec)


def inverted_random_payload() -> dict[str, Any]:
    """`inverted(random)`: RunSpec holds inner_kw={}, which W&B drops."""
    b = LADDER[2]
    spec = _spec(
        task="maze",
        budget=b,
        eval_every=_EVAL_EVERY[b],
        seed=0,
        method="buffer_scored",
        method_kw={"p_task": 0.5},
        score="inverted",
        score_kw={"inner": "random", "inner_kw": {}},
    )
    return _payload(spec)


def inverted_payload() -> dict[str, Any]:
    b = LADDER[2]
    spec = _spec(
        task="maze",
        budget=b,
        eval_every=_EVAL_EVERY[b],
        seed=0,
        method="buffer_scored",
        method_kw={"p_task": 0.5},
        score="inverted",
        score_kw={"inner": "critic_loss", "inner_kw": {"form": "pos_value_loss"}},
    )
    return _payload(spec)


_SUCCESS = [min(1.0, 0.05 * k) for k in range(21)]


def rung0_payload_with_history() -> dict[str, Any]:
    p = rung0_payload()
    b = LADDER[0]
    every = _EVAL_EVERY[b]
    steps = [k * every for k in range(21)]
    history: list[dict[str, Any]] = []
    for k, (s, y) in enumerate(zip(steps, _SUCCESS, strict=True)):
        history.append(
            {
                "_step": 2 * k,
                "step": s,
                "env_steps/train": s,
                "train/curriculum_return": 1.0,
            }
        )
        history.append(
            {
                "_step": 2 * k + 1,
                "step": s,
                "env_steps/total": float(s),
                "env_steps/train": None,
                "eval/success": y,
                "eval/return": 10.0 * y,
                "eval/reached_reward": 1.0,
            }
        )
    p["history"] = history
    p["summary"]["auc"] = auc(steps, _SUCCESS, step_budget=b)
    return p


def history_with_bad_step() -> dict[str, Any]:
    p = copy.deepcopy(rung0_payload_with_history())
    p["history"][1]["env_steps/total"] = 5.0
    return p
