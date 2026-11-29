"""`make_result`: a `RunResult` with a default for every field, for tests.

Plain module (not only a fixture) so that module-level helpers and the pool tests' runners,
which run in spawned workers, can build results too. `tests/conftest.py` exposes it as the
`make_result` fixture. Tasks that add a `RunResult` field add its default here.
"""

import hashlib
import math
from typing import Any

from resetsweep.train import RunResult


def make_result(
    arm_id: str = "a",
    seed: int = 0,
    auc: float | None = None,
    status: str = "ok",
    **overrides: Any,
) -> RunResult:
    """An ok result by default (scores 0.0, a training fingerprint of its own arm_id and seed).
    `status="failed"` defaults to a training failure with NaN scores and no fingerprint, as
    `pool.failed_result` writes them."""
    failed = status == "failed"
    score = math.nan if failed else 0.0
    fields: dict[str, Any] = {
        "arm_id": arm_id,
        "seed": seed,
        "status": status,
        "failure_kind": "training" if failed else None,
        "error": "failed" if failed else None,
        "auc": score if auc is None else auc,
        "final_success": score,
        "reached_success": False,
        "steps_to_first_success": None,
        "success_at_start": score,
        "best_success": score,
        "pool_success_share": score,
        "env_steps_train": 0,
        "env_steps_extra": {},
        "wall_s": 0.0,
        "train_wall_s": math.nan if failed else 0.0,
        "eval_wall_s": math.nan if failed else 0.0,
        # Distinct per (arm_id, seed), so arms never form a duplicate class by default.
        "train_fingerprint": ""
        if failed
        else hashlib.sha256(f"{arm_id}@{seed}".encode()).hexdigest()[:16],
        # An ok run took every planned optimizer step; a failed one reports none.
        "optimizer_steps": 0 if failed else 1,
        "optimizer_steps_planned": 0 if failed else 1,
    }
    unknown = sorted(overrides.keys() - fields.keys())
    if unknown:
        raise TypeError(f"make_result got unknown RunResult fields {unknown}")
    fields.update(overrides)
    return RunResult(**fields)
