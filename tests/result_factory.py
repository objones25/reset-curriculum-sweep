"""`make_result`: a `RunResult` with a default for every field, for tests.

Plain module (not only a fixture) so that module-level helpers and the pool tests' runners,
which run in spawned workers, can build results too. `tests/conftest.py` exposes it as the
`make_result` fixture. Tasks that add a `RunResult` field add its default here.
"""

from typing import Any

from resetsweep.train import RunResult


def make_result(
    arm_id: str = "a",
    seed: int = 0,
    auc: float = 0.0,
    status: str = "ok",
    **overrides: Any,
) -> RunResult:
    """An ok result by default; `status="failed"` defaults to a training failure."""
    failed = status == "failed"
    fields: dict[str, Any] = {
        "arm_id": arm_id,
        "seed": seed,
        "status": status,
        "failure_kind": "training" if failed else None,
        "error": "failed" if failed else None,
        "auc": auc,
        "final_success": 0.0,
        "reached_success": False,
        "steps_to_first_success": None,
        "success_at_start": 0.0,
        "best_success": 0.0,
        "env_steps_train": 0,
        "env_steps_extra": {},
        "wall_s": 0.0,
    }
    unknown = sorted(overrides.keys() - fields.keys())
    if unknown:
        raise TypeError(f"make_result got unknown RunResult fields {unknown}")
    fields.update(overrides)
    return RunResult(**fields)
