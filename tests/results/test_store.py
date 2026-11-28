import dataclasses
import logging
import sqlite3
from pathlib import Path

import pytest
from fixtures.payloads import (
    LADDER,
    no_auc_payload,
    rung0_payload,
    rung0_payload_with_history,
    running_payload,
    sweep_summary_payload,
    tuning_payload,
)

from resetsweep.results.records import RunRecord, parse_curve, parse_run
from resetsweep.results.store import (
    SCHEMA_VERSION,
    StoreError,
    apply_state_statuses,
    connect,
    finished_ids_with_curves,
    read_progress,
    read_result_tables,
    read_runs,
    read_snapshot,
    replace_curve,
    replace_progress,
    upsert_runs,
    upsert_runs_as_inferred,
    write_result_table,
    write_run_with_curve,
    write_snapshot,
)

REC = parse_run(rung0_payload(), ladder=LADDER)


def _db(tmp_path: Path) -> sqlite3.Connection:
    return connect(tmp_path / "s.sqlite")


def _count(conn: sqlite3.Connection, table: str) -> int:
    return conn.execute(f"select count(*) from {table}").fetchone()[
        0
    ]  # test-local constant names


def test_upsert_is_idempotent(tmp_path: Path) -> None:
    c = _db(tmp_path)
    upsert_runs(c, [REC])
    upsert_runs(c, [REC])
    assert _count(c, "runs") == 1


def test_upsert_updates_a_run_that_finished_since_last_ingest(tmp_path: Path) -> None:
    c = _db(tmp_path)
    running = dataclasses.replace(REC, state="running", status="running", auc=None)
    upsert_runs(c, [running])
    upsert_runs(c, [REC])
    [row] = read_runs(c)
    assert (row.state, row.status, row.auc) == ("finished", "ok", REC.auc)
    assert REC.auc is not None


def test_runs_round_trip_every_field(tmp_path: Path) -> None:
    payloads = [
        rung0_payload(),
        no_auc_payload(),
        running_payload(),
        tuning_payload(),
    ]
    records = [parse_run(p, ladder=LADDER) for p in payloads]
    sweep = [r for r in records if r.kind == "sweep"]
    c = _db(tmp_path)
    upsert_runs(c, records)
    got = {r.wandb_id: r for r in read_runs(c)}
    assert {r.wandb_id: r for r in sweep} == got
    assert any(r.arm_id_verified is True for r in got.values())
    assert any(r.auc_verified is None for r in got.values())


def test_read_runs_filters_by_kind(tmp_path: Path) -> None:
    sweep = parse_run(rung0_payload(), ladder=LADDER)
    tuning = parse_run(tuning_payload(), ladder=None)
    summary = parse_run(sweep_summary_payload(), ladder=None)
    c = _db(tmp_path)
    upsert_runs(c, [sweep, tuning, summary])
    assert [r.wandb_id for r in read_runs(c)] == [sweep.wandb_id]
    assert [r.wandb_id for r in read_runs(c, kind="tuning")] == [tuning.wandb_id]
    assert [r.wandb_id for r in read_runs(c, kind="sweep_summary")] == [
        summary.wandb_id
    ]


def test_runs_columns_are_the_record_fields(tmp_path: Path) -> None:
    c = _db(tmp_path)
    cols = [r[1] for r in c.execute("pragma table_info(runs)")]
    assert cols == [f.name for f in dataclasses.fields(RunRecord)]


def test_replace_curve_replaces_not_appends(tmp_path: Path) -> None:
    payload = rung0_payload_with_history()
    points = parse_curve(payload)
    assert len(points) == 21
    c = _db(tmp_path)
    upsert_runs(c, [parse_run(payload, ladder=LADDER)])
    replace_curve(c, payload["id"], points)
    replace_curve(c, payload["id"], points)
    assert _count(c, "curve_points") == 21
    first = c.execute(
        "select env_steps, success, ret, reached from curve_points "
        "order by env_steps limit 1"
    ).fetchone()
    assert first == (0, points[0].success, points[0].ret, points[0].reached)


def test_write_run_with_curve_writes_both(tmp_path: Path) -> None:
    payload = rung0_payload_with_history()
    record = parse_run(payload, ladder=LADDER)
    points = parse_curve(payload)
    c = _db(tmp_path)
    write_run_with_curve(c, record, points)
    assert read_runs(c) == [record]
    assert _count(c, "curve_points") == len(points) == 21


def test_write_run_with_curve_is_atomic(tmp_path: Path) -> None:
    payload = rung0_payload_with_history()
    old_record = parse_run(running_payload(), ladder=LADDER)
    old_record = dataclasses.replace(old_record, wandb_id=payload["id"])
    old_points = parse_curve(payload)[:5]
    c = _db(tmp_path)
    write_run_with_curve(c, old_record, old_points)
    new_record = parse_run(payload, ladder=LADDER)
    points = parse_curve(payload)
    duplicated = [*points, points[-1]]  # same (wandb_id, env_steps) twice
    with pytest.raises(sqlite3.IntegrityError):
        write_run_with_curve(c, new_record, duplicated)
    assert read_runs(c) == [old_record]
    assert _count(c, "curve_points") == 5


def test_replace_curve_requires_the_run_to_exist(tmp_path: Path) -> None:
    payload = rung0_payload_with_history()
    c = _db(tmp_path)
    with pytest.raises(sqlite3.IntegrityError):
        replace_curve(c, payload["id"], parse_curve(payload))


def test_replace_curve_rejects_points_of_another_run(tmp_path: Path) -> None:
    payload = rung0_payload_with_history()
    c = _db(tmp_path)
    upsert_runs(c, [parse_run(payload, ladder=LADDER)])
    with pytest.raises(ValueError, match="other"):
        replace_curve(c, "other", parse_curve(payload))


def test_foreign_keys_are_on(tmp_path: Path) -> None:
    assert _db(tmp_path).execute("pragma foreign_keys").fetchone() == (1,)


def test_schema_version_is_stamped_and_reopen_works(tmp_path: Path) -> None:
    c = _db(tmp_path)
    upsert_runs(c, [REC])
    c.close()
    c = _db(tmp_path)
    assert c.execute("pragma user_version").fetchone() == (SCHEMA_VERSION,)
    assert _count(c, "runs") == 1


def test_schema_version_mismatch_raises(tmp_path: Path) -> None:
    c = _db(tmp_path)
    c.execute("pragma user_version = 99")
    c.close()
    with pytest.raises(StoreError, match="99"):
        _db(tmp_path)


def test_result_table_name_must_be_safe(tmp_path: Path) -> None:
    c = _db(tmp_path)
    with pytest.raises(ValueError):
        write_result_table(c, "x; drop table runs", [], description="")
    with pytest.raises(ValueError):
        write_result_table(c, "Upper", [], description="")


def test_result_table_column_names_must_be_safe(tmp_path: Path) -> None:
    c = _db(tmp_path)
    with pytest.raises(ValueError):
        write_result_table(
            c, "t", [{'a" int); drop table runs; --': 1}], description=""
        )


def test_result_tables_round_trip_with_nulls_and_floats(tmp_path: Path) -> None:
    rows = [
        {
            "arm": "a",
            "n": 3,
            "auc": 0.25,
            "extra": None,
            "ci": [0.1, 0.2],
            "kw": {"x": 1},
        },
        {"arm": "b", "n": 4, "auc": None, "extra": 1.5, "ci": None, "kw": {}},
    ]
    c = _db(tmp_path)
    write_result_table(c, "arms", rows, description="per-arm")
    write_result_table(c, "empty", [], description="nothing")
    got = read_result_tables(c)
    assert got == {"arms": rows, "empty": []}
    index = c.execute(
        "select name, description, n_rows, json_columns from res_index order by name"
    ).fetchall()
    assert index == [
        ("arms", "per-arm", 2, '["ci", "kw"]'),
        ("empty", "nothing", 0, "[]"),
    ]


def test_write_result_table_replaces_previous_contents(tmp_path: Path) -> None:
    c = _db(tmp_path)
    write_result_table(c, "t", [{"a": 1}, {"a": 2}], description="v1")
    write_result_table(c, "t", [{"b": "x"}], description="v2")
    assert read_result_tables(c) == {"t": [{"b": "x"}]}
    assert c.execute("select n_rows, description from res_index").fetchall() == [
        (1, "v2")
    ]


def test_state_statuses_override_inferred(tmp_path: Path) -> None:
    assert REC.arm_id is not None and REC.seed is not None
    other = parse_run(rung0_payload(seed=1), ladder=LADDER)
    assert other.arm_id is not None and other.seed is not None
    not_ok = dataclasses.replace(REC, status="not_ok", auc=None)
    c = _db(tmp_path)
    upsert_runs(c, [not_ok, other])
    changed = apply_state_statuses(
        c,
        {
            (REC.arm_id, REC.seed): ("failed", "boom"),
            (other.arm_id, other.seed): ("ok", None),
            ("missing", 0): ("failed", "x"),
        },
    )
    assert changed == 2
    got = {r.wandb_id: r for r in read_runs(c)}
    failed = got[REC.wandb_id]
    assert (failed.status, failed.status_source, failed.error) == (
        "not_ok",
        "state",
        "boom",
    )
    ok = got[other.wandb_id]
    assert (ok.status, ok.status_source, ok.error) == ("ok", "state", None)
    assert _count(c, "runs") == 2  # never inserts


def test_finished_ids_with_curves_excludes_running_and_curveless(
    tmp_path: Path,
) -> None:
    done = rung0_payload_with_history()
    curveless = parse_run(no_auc_payload(), ladder=LADDER)
    running = parse_run(running_payload(), ladder=LADDER)
    c = _db(tmp_path)
    upsert_runs(c, [parse_run(done, ladder=LADDER), curveless, running])
    replace_curve(c, done["id"], parse_curve(done))
    replace_curve(
        c,
        running.wandb_id,
        [dataclasses.replace(p, wandb_id=running.wandb_id) for p in parse_curve(done)],
    )
    assert finished_ids_with_curves(c) == {done["id"]}


def test_snapshot_keeps_one_row(tmp_path: Path) -> None:
    c = _db(tmp_path)
    for taken_at in ("2026-11-26T00:00:00Z", "2026-11-27T00:00:00Z"):
        write_snapshot(
            c,
            group="g",
            taken_at=taken_at,
            sweep_finished=True,
            statuses_authoritative=False,
            code_commit="abc123",
            counts={"runs": 5, "ok": 4},
            sweep_run_states=[],
        )
    rows = c.execute(
        "select grp, taken_at, sweep_finished, statuses_authoritative, code_commit, counts "
        "from snapshot"
    ).fetchall()
    assert rows == [
        ("g", "2026-11-27T00:00:00Z", 1, 0, "abc123", '{"ok": 4, "runs": 5}')
    ]


def test_fresh_store_has_progress_table(tmp_path: Path) -> None:
    c = _db(tmp_path)
    assert read_progress(c) == []
    cols = [r[1] for r in c.execute("pragma table_info(sweep_progress)")]
    assert cols == ["step", "key", "value"]


def test_progress_round_trips_sparse_wandb_rows(tmp_path: Path) -> None:
    c = _db(tmp_path)
    replace_progress(
        c,
        [
            {"_step": 2, "arms/active": 7, "rung/maze[lanes=5]": 0.5, "_runtime": None},
            {"_step": 0, "spent_usd": 1.25, "note": "text", "flag": True},
            {"_step": 1},
        ],
    )
    assert read_progress(c) == [
        (0, "spent_usd", 1.25),
        (2, "arms/active", 7.0),
        (2, "rung/maze[lanes=5]", 0.5),
    ]
    replace_progress(c, [{"_step": 9, "spent_usd": 3.0}])
    assert read_progress(c) == [(9, "spent_usd", 3.0)]
    replace_progress(c, [])
    assert read_progress(c) == []


def test_progress_row_without_step_raises_and_keeps_old_contents(
    tmp_path: Path,
) -> None:
    c = _db(tmp_path)
    replace_progress(c, [{"_step": 0, "spent_usd": 1.0}])
    with pytest.raises(ValueError, match="_step"):
        replace_progress(c, [{"_step": 1, "spent_usd": 2.0}, {"spent_usd": 3.0}])
    assert read_progress(c) == [(0, "spent_usd", 1.0)]


def test_state_arms_is_per_arm(tmp_path: Path) -> None:
    c = _db(tmp_path)
    info = list(c.execute("pragma table_info(state_arms)"))
    assert [(r[1], r[2], r[5]) for r in info] == [
        ("arm_id", "TEXT", 1),
        ("arm_label", "TEXT", 0),
        ("status", "TEXT", 0),
        ("rung", "INTEGER", 0),
    ]


def test_failed_rewrite_keeps_previous_table_and_index(tmp_path: Path) -> None:
    c = _db(tmp_path)
    write_result_table(c, "u", [{"a": 1}, {"a": 2}], description="old")
    with pytest.raises(TypeError):
        write_result_table(c, "u", [{"a": 1}, {"a": (1, 2)}], description="new")
    assert read_result_tables(c) == {"u": [{"a": 1}, {"a": 2}]}
    assert c.execute("select n_rows, description from res_index").fetchall() == [
        (2, "old")
    ]


def test_invalid_column_name_is_rejected_before_any_write(tmp_path: Path) -> None:
    c = _db(tmp_path)
    write_result_table(c, "u", [{"a": 1}], description="old")
    with pytest.raises(ValueError):
        write_result_table(c, "u", [{"a": 1}, {"bad name": 2}], description="new")
    assert read_result_tables(c) == {"u": [{"a": 1}]}
    assert not c.in_transaction


def test_reserved_word_and_digit_columns_work(tmp_path: Path) -> None:
    rows = [{"group": "g", "order": 1, "index": 2.5, "1st": "x"}]
    c = _db(tmp_path)
    write_result_table(c, "kw", rows, description="reserved")
    assert read_result_tables(c) == {"kw": rows}


def test_failure_inside_the_transaction_rolls_back_ddl(tmp_path: Path) -> None:
    c = _db(tmp_path)
    write_result_table(c, "u", [{"a": 1}, {"a": 2}], description="old")
    # 2**70 passes validation and fails at bind time, after DROP and CREATE ran.
    with pytest.raises(OverflowError):
        write_result_table(c, "u", [{"a": 2**70}], description="new")
    assert not c.in_transaction
    assert read_result_tables(c) == {"u": [{"a": 1}, {"a": 2}]}
    assert c.execute("select n_rows, description from res_index").fetchall() == [
        (2, "old")
    ]


def test_progress_failure_inside_the_transaction_keeps_old_rows(
    tmp_path: Path,
) -> None:
    c = _db(tmp_path)
    replace_progress(c, [{"_step": 0, "spent_usd": 1.0}])

    def boom(*_args: object) -> None:
        raise sqlite3.OperationalError("disk full")

    # Fail inside the transaction, after the DELETE ran.
    c.create_function("boom", 1, boom)
    c.execute(
        "CREATE TEMP TRIGGER t BEFORE INSERT ON sweep_progress BEGIN SELECT boom(1); END"
    )
    with pytest.raises(sqlite3.OperationalError):
        replace_progress(c, [{"_step": 5, "spent_usd": 2.0}])
    c.execute("DROP TRIGGER t")
    assert not c.in_transaction
    assert read_progress(c) == [(0, "spent_usd", 1.0)]


def test_progress_identical_duplicate_rows_are_stored_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    c = _db(tmp_path)
    nan = float("nan")
    row = {"_step": 5, "spent_usd": 2.0, "x": nan}
    with caplog.at_level(logging.INFO, logger="resetsweep.results.store"):
        replace_progress(c, [row, {"_step": 6, "spent_usd": 3.0}, dict(row)])
    assert read_progress(c) == [
        (5, "spent_usd", 2.0),
        (5, "x", None),
        (6, "spent_usd", 3.0),
    ]
    assert "dropped 2 identical duplicate" in caplog.text


def test_progress_conflicting_duplicate_raises_and_keeps_old_rows(
    tmp_path: Path,
) -> None:
    c = _db(tmp_path)
    replace_progress(c, [{"_step": 0, "spent_usd": 1.0}])
    with pytest.raises(ValueError, match=r"step 5.*spent_usd"):
        replace_progress(
            c, [{"_step": 5, "spent_usd": 2.0}, {"_step": 5, "spent_usd": 3.0}]
        )
    assert not c.in_transaction
    assert read_progress(c) == [(0, "spent_usd", 1.0)]


# --- final-review fix wave, theme A -------------------------------------------------------------


def test_a_version_1_database_is_refused(tmp_path: Path) -> None:
    """Version 1 has no `sweep_run_states` column; nothing migrates it."""
    path = tmp_path / "v1.sqlite"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE snapshot (id INTEGER PRIMARY KEY)")
    old.execute("pragma user_version = 1")
    old.commit()
    old.close()
    assert SCHEMA_VERSION == 2
    with pytest.raises(StoreError, match="schema version 1"):
        connect(path)


def test_snapshot_round_trips_the_sweep_run_states(tmp_path: Path) -> None:
    c = _db(tmp_path)
    write_snapshot(
        c,
        group="g",
        taken_at="t",
        sweep_finished=False,
        statuses_authoritative=False,
        code_commit="c",
        counts={},
        sweep_run_states=["crashed", "running"],
    )
    snap = read_snapshot(c)
    assert snap is not None
    assert snap["sweep_run_states"] == ["crashed", "running"]


def test_upsert_as_inferred_takes_the_authoritative_flag_down_with_it(
    tmp_path: Path,
) -> None:
    c = _db(tmp_path)
    upsert_runs_as_inferred(c, [REC])  # no snapshot yet: nothing to mark
    assert read_snapshot(c) is None
    write_snapshot(
        c,
        group="g",
        taken_at="t",
        sweep_finished=True,
        statuses_authoritative=True,
        code_commit="c",
        counts={},
        sweep_run_states=["finished"],
    )
    upsert_runs_as_inferred(c, [REC])
    snap = read_snapshot(c)
    assert snap is not None
    assert snap["statuses_authoritative"] is False
    assert snap["sweep_finished"] is True  # only the statuses flag is touched
