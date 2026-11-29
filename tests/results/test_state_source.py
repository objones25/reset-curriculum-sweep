import dataclasses
import hashlib
import json
import logging
import math
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from result_factory import make_result
from fixtures.payloads import LADDER, rung0_payload

from resetsweep.results.records import parse_run
from resetsweep.results.state_source import (
    SweepState,
    apply_state,
    load_state,
)
from resetsweep.results.store import connect, read_runs, write_snapshot
from resetsweep.sweep.arms import Arm, arm_space
from resetsweep.sweep.scheduler import Job, Scheduler, SchedulerConfig
from resetsweep.train import RunResult

BUDGETS = (10, 30, 90)
TASK = "acrobot_swingup_sparse"
_KEEP = ("uniform", "point", "visited")
ARMS = [a for a in arm_space("rung0") if a.task == TASK and a.method in _KEEP][:5]
REC = parse_run(rung0_payload(), ladder=LADDER)


def _arm_id(arm: Arm, step_budget: int) -> str:
    return hashlib.sha256(f"{arm.label()}@{step_budget}".encode()).hexdigest()[:16]


def _result(job: Job, auc: float, *, ok: bool = True) -> RunResult:
    return make_result(
        arm_id=_arm_id(job.arm, job.step_budget),
        seed=job.seed,
        auc=auc,
        status="ok" if ok else "failed",
        error=None if ok else "CUDA OOM",
        final_success=auc,
        env_steps_train=job.step_budget,
        wall_s=1.0,
    )


@pytest.fixture
def state_dir(tmp_path: Path) -> Path:
    """Real files from the real Scheduler: rung 0 of five arms, promotion, then a failed rung-1
    run, so some arms have an id at rung 1 too."""
    d = tmp_path / "state"
    d.mkdir()
    s = Scheduler(
        arms=ARMS,
        config=SchedulerConfig(rung_budgets=BUDGETS, tie_seed=7),
        state_dir=d,
        arm_id_of=_arm_id,
    )
    for i, job in enumerate(s.next_jobs(100)):
        s.report(_result(job, auc=0.1 * i))
    s.promotions()
    # one rung-1 run fails (the scheduler would retry it); the rest are still to run
    s.report(_result(s.next_jobs(1)[0], auc=0.0, ok=False))
    s.save()
    meta = {"version": 1, "mode": "full", "arms_sha256": "x", "repo_ref": "abc1234"}
    (d / "sweep_meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    return d


def _result_lines(d: Path) -> list[dict[str, Any]]:
    text = (d / "results.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def _db_with_runs(
    tmp_path: Path, state: SweepState, *, keys: list[tuple[str, int]] | None = None
) -> sqlite3.Connection:
    conn = connect(tmp_path / "s.sqlite")
    keys = keys if keys is not None else sorted(state.run_status)
    from resetsweep.results.store import upsert_runs

    records = [
        dataclasses.replace(
            REC,
            wandb_id=f"w{n}",
            arm_id=arm_id,
            seed=seed,
            step_budget=BUDGETS[n % 3],
            status="ok",
        )
        for n, (arm_id, seed) in enumerate(keys)
    ]
    # make sure all three rungs of the ladder are present
    for n, b in enumerate(BUDGETS):
        records.append(
            dataclasses.replace(
                REC, wandb_id=f"ladder{n}", arm_id=f"L{n}", seed=99, step_budget=b
            )
        )
    upsert_runs(conn, records)
    write_snapshot(
        conn,
        group="g",
        taken_at="t",
        sweep_finished=False,
        statuses_authoritative=False,
        code_commit="old",
        counts={"n": 1},
        sweep_run_states=[],
    )
    return conn


def test_load_state_reads_statuses_and_errors(state_dir: Path) -> None:
    state = load_state(state_dir)
    assert state.rung_budgets == BUDGETS
    assert state.code_commit == "abc1234"
    assert state.report is None
    lines = _result_lines(state_dir)
    assert len(state.run_status) == len(lines)
    failed = [ln for ln in lines if ln["status"] == "failed"]
    assert len(failed) == 1
    key = (failed[0]["arm_id"], failed[0]["seed"])
    assert state.run_status[key] == ("failed", "CUDA OOM")
    ok_line = next(ln for ln in lines if ln["status"] == "ok")
    assert state.run_status[(ok_line["arm_id"], ok_line["seed"])] == ("ok", None)
    # every arm id of every rung an arm reached maps to that arm's (status, rung)
    saved = json.loads((state_dir / "scheduler.json").read_text(encoding="utf-8"))
    assert len(state.arm_status) == len(saved["arm_ids"])
    for i, rung, arm_id in saved["arm_ids"]:
        row = saved["arms"][i]
        assert state.arm_status[arm_id] == (row["status"], row["rung"])
    assert {rung for _, rung in state.arm_status.values()} >= {0, 1}


def test_load_state_reads_optional_report(state_dir: Path) -> None:
    (state_dir / "report.json").write_text('{"a": 1}', encoding="utf-8")
    assert load_state(state_dir).report == {"a": 1}


def test_load_state_never_writes(state_dir: Path) -> None:
    before = {p.name: p.read_bytes() for p in state_dir.iterdir()}
    load_state(state_dir)
    assert {p.name: p.read_bytes() for p in state_dir.iterdir()} == before


def test_torn_last_line_skipped_other_bad_line_raises(
    state_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = state_dir / "results.jsonl"
    good = path.read_text(encoding="utf-8")
    n_good = len(good.splitlines())
    path.write_text(good + '{"arm_id": "zz", "se', encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        state = load_state(state_dir)
    assert len(state.run_status) == n_good
    assert "torn" in caplog.text
    lines = good.splitlines()
    lines.insert(1, "{not json")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_state(state_dir)
    # an invalid last line WITH a trailing newline is not torn: it raises too
    path.write_text(good + "{bad\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"line {n_good + 1}"):
        load_state(state_dir)


def test_duplicate_result_lines_last_wins_and_counted(state_dir: Path) -> None:
    path = state_dir / "results.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    again = {**first, "status": "failed", "error": "later"}
    path.write_text("\n".join([*lines, json.dumps(again)]) + "\n", encoding="utf-8")
    state = load_state(state_dir)
    assert state.run_status[(first["arm_id"], first["seed"])] == ("failed", "later")
    assert state.duplicate_result_lines == 1


def test_apply_state_overrides_inferred_status_and_sets_authoritative(
    state_dir: Path, tmp_path: Path
) -> None:
    state = load_state(state_dir)
    conn = _db_with_runs(tmp_path, state)
    before = conn.execute("SELECT grp, taken_at, counts FROM snapshot").fetchone()
    summary = apply_state(conn, state)
    runs = {(r.arm_id, r.seed): r for r in read_runs(conn)}
    failed_key = next(k for k, v in state.run_status.items() if v[0] == "failed")
    assert runs[failed_key].status == "not_ok"
    assert runs[failed_key].status_source == "state"
    assert runs[failed_key].error == "CUDA OOM"
    ok_key = next(k for k, v in state.run_status.items() if v[0] == "ok")
    assert (runs[ok_key].status, runs[ok_key].status_source) == ("ok", "state")
    assert summary.runs_updated == len(state.run_status)
    assert summary.arms_written == len(state.arm_status)
    assert summary.state_runs_without_wandb_run == 0
    snap = conn.execute(
        "SELECT statuses_authoritative, code_commit, grp, taken_at, counts FROM snapshot"
    ).fetchone()
    assert snap[:2] == (1, "abc1234")
    assert snap[2:] == before
    rows = conn.execute(
        "SELECT arm_id, arm_label, status, rung FROM state_arms ORDER BY arm_id"
    ).fetchall()
    assert len(rows) == len(state.arm_status)
    saved = json.loads((state_dir / "scheduler.json").read_text(encoding="utf-8"))
    a_id = saved["arm_ids"][0][2]
    label = ARMS[saved["arm_ids"][0][0]].label()
    assert (a_id, label, *state.arm_status[a_id]) in rows


def test_apply_state_replaces_state_arms(state_dir: Path, tmp_path: Path) -> None:
    state = load_state(state_dir)
    conn = _db_with_runs(tmp_path, state)
    conn.execute("INSERT INTO state_arms VALUES ('stale', 'x', 'final', 2)")
    conn.commit()
    apply_state(conn, state)
    ids = {r[0] for r in conn.execute("SELECT arm_id FROM state_arms")}
    assert "stale" not in ids


def test_rung_budget_mismatch_raises(state_dir: Path, tmp_path: Path) -> None:
    state = load_state(state_dir)
    conn = _db_with_runs(tmp_path, state)
    wrong = dataclasses.replace(state, rung_budgets=(10, 30, 91))
    with pytest.raises(ValueError, match="rung budgets"):
        apply_state(conn, wrong)
    assert conn.execute("SELECT count(*) FROM state_arms").fetchone()[0] == 0
    assert conn.execute("SELECT statuses_authoritative FROM snapshot").fetchone() == (
        0,
    )


def test_apply_state_without_snapshot_raises(state_dir: Path, tmp_path: Path) -> None:
    state = load_state(state_dir)
    conn = _db_with_runs(tmp_path, state)
    conn.execute("DELETE FROM snapshot")
    conn.commit()
    with pytest.raises(ValueError, match="ingest"):
        apply_state(conn, state)
    assert conn.execute("SELECT count(*) FROM state_arms").fetchone()[0] == 0


def test_state_run_without_wandb_run_is_reported_not_invented(
    state_dir: Path, tmp_path: Path
) -> None:
    state = load_state(state_dir)
    keys = sorted(state.run_status)
    conn = _db_with_runs(tmp_path, state, keys=keys[1:])
    summary = apply_state(conn, state)
    assert summary.state_runs_without_wandb_run == 1
    assert summary.state_runs_without_wandb_run_examples == (keys[0],)
    assert summary.runs_updated == len(keys) - 1
    assert len(read_runs(conn)) == len(keys) - 1 + 3  # nothing invented


class _FailingStatuses(dict[tuple[str, int], tuple[str, str | None]]):
    """A status mapping that yields its first item and then fails, as a locked database would
    part-way through the run-status updates."""

    def items(self):  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride]
        it = iter(super().items())
        yield next(it)
        raise RuntimeError("database is locked")


def test_failure_applying_run_statuses_leaves_flag_and_tables_untouched(
    state_dir: Path, tmp_path: Path
) -> None:
    state = load_state(state_dir)
    conn = _db_with_runs(tmp_path, state)
    conn.execute("INSERT INTO state_arms VALUES ('old', 'x', 'final', 2)")
    conn.commit()
    runs_before = read_runs(conn)
    broken = dataclasses.replace(state, run_status=_FailingStatuses(state.run_status))
    with pytest.raises(RuntimeError, match="locked"):
        apply_state(conn, broken)
    assert conn.execute(
        "SELECT statuses_authoritative, code_commit FROM snapshot"
    ).fetchone() == (0, "old")
    assert conn.execute("SELECT arm_id FROM state_arms").fetchall() == [("old",)]
    assert read_runs(conn) == runs_before


@pytest.mark.parametrize("tail", ['{"arm_id": "b"}', "7", '"text"', "[1]"])
def test_unterminated_last_line_that_is_valid_json_but_bad_schema_raises(
    state_dir: Path, tail: str
) -> None:
    path = state_dir / "results.jsonl"
    good = path.read_text(encoding="utf-8")
    n_good = len(good.splitlines())
    path.write_text(good + tail, encoding="utf-8")
    with pytest.raises(ValueError, match=f"line {n_good + 1}"):
        load_state(state_dir)


def test_genuinely_torn_last_line_is_still_skipped(
    state_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = state_dir / "results.jsonl"
    good = path.read_text(encoding="utf-8")
    path.write_text(good + '{"arm_id": "b', encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        state = load_state(state_dir)
    assert len(state.run_status) == len(good.splitlines())
    assert "torn" in caplog.text


# --- final-review fix wave, theme D -------------------------------------------------------------


def test_wandb_runs_without_a_state_result_are_counted(
    state_dir: Path, tmp_path: Path
) -> None:
    """Under authoritative statuses a sweep run the state never reported keeps its inferred
    status: that is counted, with examples, never passed over."""
    state = load_state(state_dir)
    conn = _db_with_runs(tmp_path, state)
    summary = apply_state(conn, state)
    # `_db_with_runs` adds three ladder runs (arm ids L0-L2, seed 99) the state does not know.
    assert summary.wandb_runs_without_state_result == 3
    assert summary.wandb_runs_without_state_result_examples == (
        ("L0", 99),
        ("L1", 99),
        ("L2", 99),
    )
    assert summary.state_runs_without_wandb_run == 0
    left = {
        r.status_source
        for r in read_runs(conn)
        if (r.arm_id, r.seed) not in state.run_status
    }
    assert left == {"inferred"}
