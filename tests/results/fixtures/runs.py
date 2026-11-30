"""Hand-built sweep runs for the question-table tests."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from resetsweep.results.analysis import arm_rounds, leaderboards
from resetsweep.results.records import RunRecord, Status, labels

HALF = {"p_task": 0.5}
ABS = {"form": "abs"}
SEP_HIGH = [0.7, 0.8, 0.9]  # completely above SEP_LOW: exact p = 2/20 = 0.1
SEP_LOW = [0.1, 0.2, 0.3]
MIXED = [0.1, 0.5, 0.9]
# Eight seeds, the fewest a leaderboard verdict needs (spec 8.3): paired seed by seed with
# SEP8_LOW every difference is positive, so the exact sign-flip p = 2/256.
SEP8_HIGH = [0.70, 0.72, 0.74, 0.76, 0.78, 0.80, 0.82, 0.84]
SEP8_LOW = [0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24]
SNAPSHOT = {
    "taken_at": "2026-11-27T10:00:00Z",
    "sweep_finished": False,
    "statuses_authoritative": False,
}


def make_run(
    method: str = "uniform",
    score: str | None = None,
    *,
    task: str = "maze",
    task_kw: Mapping[str, Any] | None = None,
    method_kw: Mapping[str, Any] | None = None,
    score_kw: Mapping[str, Any] | None = None,
    round: int = 2,
    seed: int = 0,
    auc: float = 0.5,
    final: float | None = None,
    status: Status = "ok",
    wall_s: float | None = None,
    steps_per_s: float | None = None,
    env_steps_train: float | None = None,
    env_steps_walk: float | None = None,
    summary: Mapping[str, Any] | None = None,
    error: str | None = None,
) -> RunRecord:
    """One sweep run. Labels come from the real label code, so pairs are found as in the data."""
    config = {
        "task": task,
        "task_kw": dict(task_kw or {}),
        "method": method,
        "method_kw": dict(method_kw or {}),
        "score": score,
        "score_kw": dict(score_kw or {}),
    }
    group, config_label, arm_label = labels(config)
    ok = status == "ok"
    return RunRecord(
        wandb_id=f"{arm_label}@r{round}s{seed}",
        name=arm_label,
        state="running" if status == "running" else "finished",
        created_at="2026-11-26T00:00:00Z",
        kind="sweep",
        task=task,
        task_kw=json.dumps(config["task_kw"], sort_keys=True),
        method=method,
        method_kw=json.dumps(config["method_kw"], sort_keys=True),
        score=score,
        score_kw=json.dumps(config["score_kw"], sort_keys=True),
        group_label=group,
        config_label=config_label,
        arm_label=arm_label,
        arm_id=f"{arm_label}@r{round}",
        seed=seed,
        base_seed=seed % 1000,
        attempt=seed // 1000,
        step_budget=3**round,
        round=round,
        status=status,
        status_source="inferred" if error is None else "state",
        auc=auc if ok else None,
        final_success=(auc if final is None else final) if ok else None,
        reached_reward=float(auc > 0) if ok else None,
        steps_to_first_reward=None,
        ever_succeeded_share=None,
        env_steps_total=None,
        env_steps_train=env_steps_train,
        env_steps_walk=env_steps_walk,
        env_steps_screen=None,
        env_steps_scout=None,
        wall_s=wall_s,
        steps_per_s=steps_per_s,
        arm_id_verified=True,
        auc_verified=None,
        config_json="{}",
        # An ok run's end-of-run summary in the first sweep's keys (schema v1), as its
        # fields hold them; `summary` adds to it.
        summary_json=json.dumps(
            {
                **({"auc": auc, "reached_reward": float(auc > 0)} if ok else {}),
                **(summary or {}),
            }
        ),
        error=error,
    )


def arm_runs(
    method: str, score: str | None, aucs: Sequence[float], **kw: Any
) -> list[RunRecord]:
    """One ok run per AUC, seeds 0, 1, 2, ..."""
    return [make_run(method, score, seed=s, auc=a, **kw) for s, a in enumerate(aucs)]


def uniform_runs(aucs: Sequence[float], **kw: Any) -> list[RunRecord]:
    return arm_runs("uniform", None, aucs, **kw)


def walk_runs(
    score: str, aucs: Sequence[float], *, p: float = 0.5, **kw: Any
) -> list[RunRecord]:
    return arm_runs("walk", score, aucs, method_kw={"p_task": p}, **kw)


def state_of(
    runs: Sequence[RunRecord], overrides: Mapping[str, str] | None = None
) -> dict[str, tuple[str, int]]:
    """Every arm `final` unless its label is in `overrides`, at the furthest round it ran."""
    rung: dict[str, int] = {}
    for r in runs:
        assert r.arm_label is not None and r.round is not None
        rung[r.arm_label] = max(rung.get(r.arm_label, 0), r.round)
    out: dict[str, tuple[str, int]] = {}
    for r in runs:
        assert r.arm_id is not None and r.arm_label is not None
        status = (overrides or {}).get(r.arm_label, "final")
        out[r.arm_id] = (status, rung[r.arm_label])
    return out


def final_board(
    runs: Sequence[RunRecord], arm_status: Mapping[str, tuple[str, int]] | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(final-round leaderboard, arm rounds)."""
    rows = arm_rounds(runs, arm_status)
    board = leaderboards(rows, round=2, statuses_authoritative=arm_status is not None)
    return board, rows


def one_row(rows: Sequence[dict[str, Any]], **where: Any) -> dict[str, Any]:
    found = [r for r in rows if all(r[k] == v for k, v in where.items())]
    assert len(found) == 1, f"{len(found)} rows match {where}"
    return found[0]
