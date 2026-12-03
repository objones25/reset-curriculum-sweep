"""The sweep's own state files as the authority on run status, errors, arm status and commit.

`load_state` parses a local copy of the state dir read-only: it never calls `Scheduler.load`,
which rewrites scheduler.json and truncates a torn results.jsonl tail. `apply_state` writes the
result into the SQLite store.
"""

import json
import logging
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from resetsweep.results.records import infer_ladder
from resetsweep.results.store import (
    apply_state_tables,
    read_runs,
)

_log = logging.getLogger(__name__)

STATE_FILE = "scheduler.json"
RESULTS_FILE = "results.jsonl"
META_FILE = "sweep_meta.json"
REPORT_FILE = "report.json"
SWEEP_ID_FILE = "sweep_id.txt"  # the sweep's id, which is also its W&B group
_EXAMPLE_KEYS_MAX = 10

RunKey = tuple[str, int]


@dataclass(frozen=True)
class SweepState:
    rung_budgets: tuple[int, ...]
    arm_status: Mapping[
        str, tuple[str, int]
    ]  # arm_id -> (status, rung), `arm_label` aside
    run_status: Mapping[
        RunKey, tuple[str, str | None]
    ]  # (arm_id, seed) -> (status, error)
    code_commit: str | None
    report: Mapping[str, Any] | None
    arm_label: Mapping[str, str]  # arm_id -> Arm.label()
    duplicate_result_lines: int = 0


@dataclass(frozen=True)
class ApplySummary:
    runs_updated: int
    arms_written: int
    state_runs_without_wandb_run: int
    state_runs_without_wandb_run_examples: tuple[RunKey, ...]
    duplicate_result_lines: int
    # Sweep runs in the database with no line in results.jsonl: their status stays inferred
    # although the snapshot is marked authoritative.
    wandb_runs_without_state_result: int
    wandb_runs_without_state_result_examples: tuple[RunKey, ...]


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object")  # noqa: TRY004 # malformed file content
    return data  # pyright: ignore[reportUnknownVariableType]


class _LineNotJson(ValueError):
    """A results.jsonl line that is not valid JSON (the only failure a torn write can cause)."""


def _result_line(
    line: str, *, path: Path, number: int
) -> tuple[RunKey, tuple[str, str | None]]:
    try:
        row = json.loads(line)
    except json.JSONDecodeError as e:
        raise _LineNotJson(f"{path} line {number} is not valid JSON: {e}") from e
    if not isinstance(row, dict):
        raise ValueError(f"{path} line {number} is not a JSON object")  # noqa: TRY004 # malformed file content
    arm_id, seed = row.get("arm_id"), row.get("seed")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    status, error = row.get("status"), row.get("error")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    if (
        not isinstance(arm_id, str)
        or not isinstance(seed, int)
        or isinstance(seed, bool)
    ):
        raise ValueError(f"{path} line {number} has no string arm_id and integer seed")  # noqa: TRY004 # malformed file content
    if not isinstance(status, str) or not (error is None or isinstance(error, str)):
        raise ValueError(
            f"{path} line {number} has no string status or a non-string error"
        )
    return (arm_id, seed), (status, error)


def _read_results(path: Path) -> tuple[dict[RunKey, tuple[str, str | None]], int]:
    """Last line wins per (arm_id, seed); also returns how many lines repeated an earlier key.
    A last line with no trailing newline that is not valid JSON is a torn write: skipped."""
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    torn_ok = not text.endswith("\n")
    if not torn_ok:
        lines.pop()  # the empty piece after the final newline
    out: dict[RunKey, tuple[str, str | None]] = {}
    duplicates = 0
    for number, line in enumerate(lines, start=1):
        try:
            key, value = _result_line(line, path=path, number=number)
        except _LineNotJson:
            if torn_ok and number == len(lines):
                _log.warning("%s: skipping torn last line %d", path, number)
                break
            raise
        duplicates += key in out
        out[key] = value
    return out, duplicates


def state_sweep_id(dir: Path) -> str:
    """The id of the sweep whose state `dir` holds, from its `sweep_id.txt`. Raises ValueError
    when the file is missing or empty: without it nothing says which sweep the state is."""
    path = dir / SWEEP_ID_FILE
    if not path.is_file():
        raise ValueError(
            f"{path} is missing: cannot tell which sweep the state in {dir} belongs to"
        )
    sweep_id = path.read_text(encoding="utf-8").strip()
    if not sweep_id:
        raise ValueError(f"{path} is empty: cannot tell which sweep {dir} belongs to")
    return sweep_id


def load_state(dir: Path) -> SweepState:
    # `_arm_from_json` is the scheduler's own codec; importing it keeps arms decoding in one place.
    from resetsweep.sweep.scheduler import _arm_from_json  # pyright: ignore[reportPrivateUsage] # the state's own codec

    saved = _read_json_object(dir / STATE_FILE)
    try:
        arms = [_arm_from_json(row["arm"]) for row in saved["arms"]]
        budgets = tuple(int(b) for b in saved["config"]["rung_budgets"])
        arm_status: dict[str, tuple[str, int]] = {}
        arm_label: dict[str, str] = {}
        for i, _rung, arm_id in saved["arm_ids"]:
            arm_status[arm_id] = (saved["arms"][i]["status"], saved["arms"][i]["rung"])
            arm_label[arm_id] = arms[i].label()
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise ValueError(f"{dir / STATE_FILE} is not a scheduler state: {e!r}") from e
    run_status, duplicates = _read_results(dir / RESULTS_FILE)
    meta = _read_json_object(dir / META_FILE)
    commit = meta.get("repo_ref")
    if commit is not None and not isinstance(commit, str):
        raise ValueError(f"{dir / META_FILE} repo_ref is not a string")
    report_path = dir / REPORT_FILE
    return SweepState(
        rung_budgets=budgets,
        arm_status=arm_status,
        run_status=run_status,
        code_commit=commit,
        report=_read_json_object(report_path) if report_path.exists() else None,
        arm_label=arm_label,
        duplicate_result_lines=duplicates,
    )


def apply_state(conn: sqlite3.Connection, state: SweepState) -> ApplySummary:
    """Write the state into the store. Raises ValueError, before any write, when the state's
    rung budgets differ from the database's ladder or when the snapshot row is missing.

    The summary counts both kinds of unmatched run: state results with no W&B run, and
    sweep runs in the database that results.jsonl never reported (a run still going, or one
    of another launch), which keep the status inferred at ingest."""
    runs = read_runs(conn)
    ladder = infer_ladder(r.step_budget for r in runs if r.step_budget is not None)
    if tuple(state.rung_budgets) != ladder:
        raise ValueError(
            f"state rung budgets {tuple(state.rung_budgets)} differ from the database's "
            f"ladder {ladder}: the state belongs to another sweep"
        )
    known = {(r.arm_id, r.seed) for r in runs}
    missing = sorted(k for k in state.run_status if k not in known)
    unreported = sorted(
        {
            (r.arm_id, r.seed)
            for r in runs
            if r.arm_id is not None
            and r.seed is not None
            and (r.arm_id, r.seed) not in state.run_status
        }
    )
    n_unreported = sum((r.arm_id, r.seed) not in state.run_status for r in runs)
    updated = apply_state_tables(
        conn,
        [
            (arm_id, state.arm_label[arm_id], status, rung)
            for arm_id, (status, rung) in state.arm_status.items()
        ],
        state.run_status,
        code_commit=state.code_commit,
    )
    return ApplySummary(
        runs_updated=updated,
        arms_written=len(state.arm_status),
        state_runs_without_wandb_run=len(missing),
        state_runs_without_wandb_run_examples=tuple(missing[:_EXAMPLE_KEYS_MAX]),
        duplicate_result_lines=state.duplicate_result_lines,
        wandb_runs_without_state_result=n_unreported,
        wandb_runs_without_state_result_examples=tuple(unreported[:_EXAMPLE_KEYS_MAX]),
    )
