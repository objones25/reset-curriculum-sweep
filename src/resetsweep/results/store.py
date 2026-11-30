"""SQLite store for sweep results: runs, curves, every run's whole W&B history, a snapshot row
and analysis result tables.

Plain functions over a `sqlite3.Connection`. Every value goes in as a bound parameter; the only
interpolated text is a table or column name that matched `_IDENT` first.
"""

import dataclasses
import json
import logging
import math
import re
import sqlite3
import zlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from resetsweep.results.records import CurvePoint, RunKind, RunRecord

_log = logging.getLogger(__name__)

SCHEMA_VERSION = 3

_IDENT = re.compile(r"^[a-z0-9_]+$")
_BOOL_FIELDS = frozenset({"arm_id_verified", "auc_verified"})
_RUN_COLUMNS = tuple(f.name for f in dataclasses.fields(RunRecord))
_RUN_COLUMNS_SQL = ", ".join(f'"{c}"' for c in _RUN_COLUMNS)  # dataclass field names
_STATE_STATUS_OK = "ok"

_SCHEMA = """
CREATE TABLE runs (
    wandb_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    state TEXT NOT NULL,
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    task TEXT,
    task_kw TEXT NOT NULL,
    method TEXT,
    method_kw TEXT NOT NULL,
    score TEXT,
    score_kw TEXT NOT NULL,
    group_label TEXT,
    config_label TEXT,
    arm_label TEXT,
    arm_id TEXT,
    seed INTEGER,
    base_seed INTEGER,
    attempt INTEGER,
    step_budget INTEGER,
    round INTEGER,
    status TEXT NOT NULL CHECK (status IN ('ok', 'not_ok', 'running')),
    status_source TEXT NOT NULL CHECK (status_source IN ('inferred', 'state')),
    auc REAL,
    final_success REAL,
    reached_reward REAL,
    steps_to_first_reward REAL,
    ever_succeeded_share REAL,
    env_steps_total REAL,
    env_steps_train REAL,
    env_steps_walk REAL,
    env_steps_screen REAL,
    env_steps_scout REAL,
    wall_s REAL,
    steps_per_s REAL,
    arm_id_verified INTEGER,
    auc_verified INTEGER,
    config_json TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    error TEXT
);
CREATE INDEX runs_arm_seed ON runs (arm_id, seed);
CREATE TABLE curve_points (
    wandb_id TEXT NOT NULL REFERENCES runs (wandb_id),
    env_steps INTEGER NOT NULL,
    success REAL NOT NULL,
    ret REAL,
    reached REAL,
    PRIMARY KEY (wandb_id, env_steps)
);
CREATE TABLE run_history (
    wandb_id TEXT PRIMARY KEY REFERENCES runs (wandb_id),
    n_rows INTEGER NOT NULL,
    keys TEXT NOT NULL,
    blob BLOB NOT NULL
);
CREATE TABLE snapshot (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    grp TEXT NOT NULL,
    taken_at TEXT NOT NULL,
    sweep_finished INTEGER NOT NULL,
    statuses_authoritative INTEGER NOT NULL,
    code_commit TEXT NOT NULL,
    counts TEXT NOT NULL,
    sweep_run_states TEXT NOT NULL
);
CREATE TABLE sweep_progress (
    step INTEGER NOT NULL,
    key TEXT NOT NULL,
    value REAL,
    PRIMARY KEY (step, key)
);
CREATE TABLE state_arms (
    arm_id TEXT PRIMARY KEY,
    arm_label TEXT,
    status TEXT,
    rung INTEGER
);
CREATE TABLE res_index (
    name TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    n_rows INTEGER NOT NULL,
    json_columns TEXT NOT NULL
);
"""


class StoreError(Exception):
    """The database file was written by an incompatible version of this store."""


def _ident(name: str, what: str) -> str:
    if not _IDENT.fullmatch(name):
        raise ValueError(f"{what} {name!r} must match {_IDENT.pattern}")
    return name


def _quote(name: str, what: str) -> str:
    """A validated identifier, double-quoted so reserved words and leading digits are legal."""
    return f'"{_ident(name, what)}"'


@contextmanager
def _transaction(conn: sqlite3.Connection) -> Iterator[None]:
    """One explicit transaction. The sqlite3 module's implicit transactions do not cover DDL,
    so `with conn` alone would leave a dropped table dropped when a later statement fails."""
    conn.execute("BEGIN")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    version: int = conn.execute("PRAGMA user_version").fetchone()[0]
    if version == 0:  # a fresh file
        with conn:
            conn.executescript(_SCHEMA)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")  # int constant
    elif version != SCHEMA_VERSION:
        conn.close()
        # Nothing migrates an older file: what a newer schema adds (the run histories of
        # version 3) can only come from W&B again.
        remedy = (
            f"delete {path} and run `sweep-results ingest` again"
            if version < SCHEMA_VERSION
            else "it was written by newer code; update this checkout"
        )
        raise StoreError(
            f"{path} has schema version {version}, this code reads and writes "
            f"{SCHEMA_VERSION}: {remedy}"
        )
    return conn


# --- runs and curves --------------------------------------------------------------------------


def _run_values(record: RunRecord) -> tuple[Any, ...]:
    return tuple(getattr(record, name) for name in _RUN_COLUMNS)


def _upsert_runs(conn: sqlite3.Connection, records: Sequence[RunRecord]) -> None:
    """The upsert statement, without a transaction of its own."""
    marks = ", ".join("?" for _ in _RUN_COLUMNS)
    updates = ", ".join(
        f'"{c}" = excluded."{c}"' for c in _RUN_COLUMNS if c != "wandb_id"
    )
    sql = (
        f"INSERT INTO runs ({_RUN_COLUMNS_SQL}) VALUES ({marks}) "  # names are dataclass fields
        f"ON CONFLICT (wandb_id) DO UPDATE SET {updates}"
    )
    conn.executemany(sql, [_run_values(r) for r in records])


def upsert_runs(conn: sqlite3.Connection, records: Sequence[RunRecord]) -> None:
    with conn:
        _upsert_runs(conn, records)


def upsert_runs_as_inferred(
    conn: sqlite3.Connection, records: Sequence[RunRecord]
) -> None:
    """Upsert records parsed from W&B (their statuses are inferred) and, in the same
    transaction, mark an existing snapshot's statuses as not authoritative: the upsert has
    just overwritten what the state files said, so the flag must not outlive it if the
    ingest stops before it rewrites the snapshot."""
    with _transaction(conn):
        _upsert_runs(conn, records)
        conn.execute("UPDATE snapshot SET statuses_authoritative = 0 WHERE id = 1")


def _to_record(row: Sequence[Any]) -> RunRecord:
    values = dict(zip(_RUN_COLUMNS, row, strict=True))
    for name in _BOOL_FIELDS:
        if values[name] is not None:
            values[name] = bool(values[name])
    return RunRecord(**values)


def read_runs(conn: sqlite3.Connection, *, kind: RunKind = "sweep") -> list[RunRecord]:
    sql = (
        f"SELECT {_RUN_COLUMNS_SQL} FROM runs "  # names are dataclass fields
        "WHERE kind = ? ORDER BY created_at, wandb_id"
    )
    return [_to_record(row) for row in conn.execute(sql, (kind,))]


def _replace_curve(
    conn: sqlite3.Connection, wandb_id: str, points: Sequence[CurvePoint]
) -> None:
    """The delete-and-insert statements, without a transaction of its own."""
    for p in points:
        if p.wandb_id != wandb_id:
            raise ValueError(
                f"point of run {p.wandb_id!r} given for run {wandb_id!r} (other)"
            )
    conn.execute("DELETE FROM curve_points WHERE wandb_id = ?", (wandb_id,))
    conn.executemany(
        "INSERT INTO curve_points (wandb_id, env_steps, success, ret, reached) "
        "VALUES (?, ?, ?, ?, ?)",
        [(p.wandb_id, p.env_steps, p.success, p.ret, p.reached) for p in points],
    )


def replace_curve(
    conn: sqlite3.Connection, wandb_id: str, points: Sequence[CurvePoint]
) -> None:
    with conn:
        _replace_curve(conn, wandb_id, points)


def write_run_with_curve(
    conn: sqlite3.Connection,
    record: RunRecord,
    points: Sequence[CurvePoint],
    *,
    history: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Upsert a run, replace its curve and, when `history` is given, replace its stored
    history (`replace_history`), in one transaction: if any write fails, the old record,
    curve and history all stay, so a finished record never sits beside a stale curve.
    `history=None` leaves the stored history as it is."""
    encoded = None if history is None else _encode_history(record.wandb_id, history)
    with _transaction(conn):
        _upsert_runs(conn, [record])
        _replace_curve(conn, record.wandb_id, points)
        if encoded is not None:
            _replace_history(conn, record.wandb_id, encoded)


def read_curves(conn: sqlite3.Connection) -> dict[str, list[tuple[int, float]]]:
    """Every run's eval checkpoints as (env steps charged, eval success), in step order."""
    curves: dict[str, list[tuple[int, float]]] = {}
    rows = conn.execute(
        "SELECT wandb_id, env_steps, success FROM curve_points ORDER BY wandb_id, env_steps"
    )
    for wandb_id, env_steps, success in rows:
        curves.setdefault(wandb_id, []).append((env_steps, success))
    return curves


def read_curve_points(
    conn: sqlite3.Connection,
) -> dict[str, list[tuple[int, float, float | None]]]:
    """Every run's eval checkpoints as (env steps charged, eval success, share of eval
    episodes that reached the reward), in step order. The share is None where the run did
    not log it."""
    curves: dict[str, list[tuple[int, float, float | None]]] = {}
    rows = conn.execute(
        "SELECT wandb_id, env_steps, success, reached FROM curve_points "
        "ORDER BY wandb_id, env_steps"
    )
    for wandb_id, env_steps, success, reached in rows:
        curves.setdefault(wandb_id, []).append((env_steps, success, reached))
    return curves


# --- run history ------------------------------------------------------------------------------
#
# One row per run: the whole W&B history, every key of every row as received. `blob` is
# zlib-compressed JSON, ``{"n_rows": N, "columns": {key: {"at": [...] | null, "values": [...]}}}``:
# a column holds the key's values in row order, and `at` the indices of the rows that carry
# the key (null when every row does). A key that is not on a row is therefore told apart
# from a key logged as null, and a key logged on a few rows (the 21 evaluations among ~370
# updates) costs only those rows. The JSON is Python's: NaN and infinity are the tokens
# ``NaN`` and ``Infinity``, and an int stays an int. `n_rows` and `keys` (a sorted JSON list)
# repeat what the blob holds, for queries that should not unpack it.

_Encoded = tuple[int, str, bytes]
_NESTING_MAX = 32


def _unstorable(value: Any, depth: int = 0) -> str | None:
    """Why JSON would not give `value` back as it is, or None when it would: only None,
    bool, int, float, text, lists and dicts with text keys round-trip (a tuple comes back a
    list, a dict key that is not text comes back as text)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return None
    if depth >= _NESTING_MAX:
        return f"nested deeper than {_NESTING_MAX}"
    if isinstance(value, list):
        items: list[Any] = value  # pyright: ignore[reportUnknownVariableType] # any history value
        return next(
            (why for v in items if (why := _unstorable(v, depth + 1)) is not None), None
        )
    if isinstance(value, dict):
        pairs: dict[Any, Any] = value  # pyright: ignore[reportUnknownVariableType] # any history value
        for key, inner in pairs.items():
            if not isinstance(key, str):
                return f"a dict with the key {key!r}, which is not text"
            why = _unstorable(inner, depth + 1)
            if why is not None:
                return why
        return None
    return f"a {type(value).__name__}"


def _encode_history(wandb_id: str, rows: Sequence[Mapping[str, Any]]) -> _Encoded:
    """(n_rows, keys, blob) for `rows`. Raises ValueError, before any write, for a key that
    is not text and for a value JSON would not give back as it is (`_unstorable`, at any
    depth): nothing is dropped or converted quietly."""
    columns: dict[str, dict[str, list[Any]]] = {}
    for i, row in enumerate(rows):
        for key, value in row.items():
            if not isinstance(key, str):
                raise ValueError(  # noqa: TRY004 # bad data, as the other history errors
                    f"run {wandb_id}: history row {i} has the key {key!r}, which is not text"
                )
            column = columns.setdefault(key, {"at": [], "values": []})
            column["at"].append(i)
            column["values"].append(value)
    document: dict[str, Any] = {"n_rows": len(rows), "columns": {}}
    for key, column in columns.items():
        why = next(
            (w for v in column["values"] if (w := _unstorable(v)) is not None), None
        )
        if why is not None:
            raise ValueError(
                f"run {wandb_id}: a history value of {key!r} cannot be stored as it is: "
                f"it holds {why}"
            )
        document["columns"][key] = {
            "at": None if len(column["at"]) == len(rows) else column["at"],
            "values": column["values"],
        }
    text = json.dumps(document, separators=(",", ":"))
    return len(rows), json.dumps(sorted(columns)), zlib.compress(text.encode("utf-8"))


def _decode_history(blob: bytes) -> tuple[int, dict[str, tuple[list[int], list[Any]]]]:
    """(n_rows, {key: (row indices, values)}) of a stored blob."""
    document = json.loads(zlib.decompress(blob))
    n_rows: int = document["n_rows"]
    columns: dict[str, tuple[list[int], list[Any]]] = {}
    for key, column in document["columns"].items():
        at = list(range(n_rows)) if column["at"] is None else column["at"]
        if len(at) != len(column["values"]):
            raise StoreError(f"stored history column {key!r} is not aligned")
        columns[key] = (at, column["values"])
    return n_rows, columns


def _dense(blob: bytes) -> dict[str, list[Any]]:
    n_rows, columns = _decode_history(blob)
    dense: dict[str, list[Any]] = {}
    for key, (at, values) in columns.items():
        column: list[Any] = [None] * n_rows
        for i, value in zip(at, values, strict=True):
            column[i] = value
        dense[key] = column
    return dense


def _replace_history(
    conn: sqlite3.Connection, wandb_id: str, encoded: _Encoded
) -> None:
    """The statement, without a transaction of its own."""
    conn.execute(
        "INSERT OR REPLACE INTO run_history (wandb_id, n_rows, keys, blob) "
        "VALUES (?, ?, ?, ?)",
        (wandb_id, *encoded),
    )


def replace_history(
    conn: sqlite3.Connection, wandb_id: str, rows: Sequence[Mapping[str, Any]]
) -> None:
    """Store the run's whole W&B history, replacing an earlier one: every key of every row
    as received, non-numeric values included. Raises ValueError, writing nothing, for a key
    that is not text or a value JSON cannot hold."""
    encoded = _encode_history(wandb_id, rows)
    with conn:
        _replace_history(conn, wandb_id, encoded)


def _history_blob(conn: sqlite3.Connection, wandb_id: str) -> bytes:
    row = conn.execute(
        "SELECT blob FROM run_history WHERE wandb_id = ?", (wandb_id,)
    ).fetchone()
    if row is None:
        raise LookupError(f"no stored history for run {wandb_id}")
    return row[0]


def read_history(conn: sqlite3.Connection, wandb_id: str) -> dict[str, list[Any]]:
    """The run's history as one column per key, each as long as the history has rows, with
    None where the row does not carry the key (or carries it as null; `read_history_rows`
    tells the two apart). Raises LookupError for a run with no stored history."""
    return _dense(_history_blob(conn, wandb_id))


def read_history_rows(conn: sqlite3.Connection, wandb_id: str) -> list[dict[str, Any]]:
    """The run's history rows exactly as they were stored, in order. Raises LookupError for
    a run with no stored history."""
    n_rows, columns = _decode_history(_history_blob(conn, wandb_id))
    rows: list[dict[str, Any]] = [{} for _ in range(n_rows)]
    for key, (at, values) in columns.items():
        for i, value in zip(at, values, strict=True):
            rows[i][key] = value
    return rows


def iter_histories(
    conn: sqlite3.Connection,
) -> Iterator[tuple[str, dict[str, list[Any]]]]:
    """(wandb_id, columns as `read_history` gives them) for every run with a stored history,
    in id order, one run unpacked at a time."""
    ids = [
        row[0]
        for row in conn.execute("SELECT wandb_id FROM run_history ORDER BY wandb_id")
    ]
    for wandb_id in ids:
        yield wandb_id, read_history(conn, wandb_id)


def finished_ids_with_curves(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute(
        "SELECT wandb_id FROM runs WHERE status != 'running' "
        "AND EXISTS (SELECT 1 FROM curve_points c WHERE c.wandb_id = runs.wandb_id)"
    )
    return {row[0] for row in rows}


def _apply_state_statuses(
    conn: sqlite3.Connection,
    statuses: Mapping[tuple[str, int], tuple[str, str | None]],
) -> int:
    """The status updates, without a transaction of its own."""
    changed = 0
    for (arm_id, seed), (state_status, error) in statuses.items():
        status = "ok" if state_status == _STATE_STATUS_OK else "not_ok"
        cursor = conn.execute(
            "UPDATE runs SET status = ?, status_source = 'state', error = ? "
            "WHERE arm_id = ? AND seed = ?",
            (status, error, arm_id, seed),
        )
        changed += cursor.rowcount
    return changed


def apply_state_statuses(
    conn: sqlite3.Connection,
    statuses: Mapping[tuple[str, int], tuple[str, str | None]],
) -> int:
    """Set status from the sweep's own state: "ok" stays ok, any other status is not_ok.
    Updates existing rows only, matched by (arm_id, seed); returns how many rows changed."""
    with conn:
        return _apply_state_statuses(conn, statuses)


def apply_state_tables(
    conn: sqlite3.Connection,
    arms: Sequence[tuple[str, str, str, int]],
    statuses: Mapping[tuple[str, int], tuple[str, str | None]],
    *,
    code_commit: str | None,
) -> int:
    """In one transaction: apply the run `statuses` (as `apply_state_statuses`), replace
    `state_arms` with (arm_id, arm_label, status, rung) rows and mark the snapshot's statuses
    authoritative, setting `code_commit` when given. Returns the rows the statuses changed. Any
    failure rolls everything back, so the flag is 1 only when the statuses were applied. Raises
    ValueError, writing nothing, if there is no snapshot row (ingest has not run)."""
    with _transaction(conn):
        if conn.execute("SELECT 1 FROM snapshot WHERE id = 1").fetchone() is None:
            raise ValueError(
                "no snapshot row: run the W&B ingest before applying state"
            )
        changed = _apply_state_statuses(conn, statuses)
        conn.execute("DELETE FROM state_arms")
        conn.executemany(
            "INSERT INTO state_arms (arm_id, arm_label, status, rung) VALUES (?, ?, ?, ?)",
            arms,
        )
        conn.execute("UPDATE snapshot SET statuses_authoritative = 1 WHERE id = 1")
        if code_commit is not None:
            conn.execute(
                "UPDATE snapshot SET code_commit = ? WHERE id = 1", (code_commit,)
            )
    return changed


# --- snapshot and progress --------------------------------------------------------------------


def write_snapshot(
    conn: sqlite3.Connection,
    *,
    group: str,
    taken_at: str,
    sweep_finished: bool,
    statuses_authoritative: bool,
    code_commit: str,
    counts: Mapping[str, int],
    sweep_run_states: Sequence[str],
) -> None:
    """`sweep_run_states` are the raw W&B states of every sweep-level run, oldest first: the
    evidence behind `sweep_finished`."""
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO snapshot "
            "(id, grp, taken_at, sweep_finished, statuses_authoritative, code_commit, counts, "
            "sweep_run_states) VALUES (1, ?, ?, ?, ?, ?, ?, ?)",
            (
                group,
                taken_at,
                int(sweep_finished),
                int(statuses_authoritative),
                code_commit,
                json.dumps(counts, sort_keys=True),
                json.dumps(list(sweep_run_states)),
            ),
        )


def read_snapshot(conn: sqlite3.Connection) -> dict[str, Any] | None:
    """The snapshot row as `write_snapshot` took it (`group`, `taken_at`, `sweep_finished`,
    `statuses_authoritative`, `code_commit`, `counts`, `sweep_run_states`), or None before the
    first ingest."""
    row = conn.execute(
        "SELECT grp, taken_at, sweep_finished, statuses_authoritative, code_commit, counts, "
        "sweep_run_states FROM snapshot WHERE id = 1"
    ).fetchone()
    if row is None:
        return None
    return {
        "group": row[0],
        "taken_at": row[1],
        "sweep_finished": bool(row[2]),
        "statuses_authoritative": bool(row[3]),
        "code_commit": row[4],
        "counts": json.loads(row[5]),
        "sweep_run_states": json.loads(row[6]),
    }


def _same_progress_value(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))  # NaN is stored as NULL


def _progress_rows(rows: Sequence[Mapping[str, Any]]) -> list[tuple[int, str, float]]:
    """Flatten history rows to (step, key, value). A repeated (step, key) with the same value
    (W&B pagination overlap) is dropped; one with a different value raises ValueError."""
    seen: dict[tuple[int, str], float] = {}
    dropped = 0
    for row in rows:
        step = row.get("_step")
        if not isinstance(step, int) or isinstance(step, bool):
            raise ValueError(  # noqa: TRY004 # a missing `_step` is the common case
                f"progress row has no integer `_step`: {dict(row)}"
            )
        for key, raw in row.items():
            if (
                key == "_step"
                or not isinstance(raw, (int, float))
                or isinstance(raw, bool)
            ):
                continue
            value = float(raw)
            if (step, key) not in seen:
                seen[(step, key)] = value
            elif _same_progress_value(seen[(step, key)], value):
                dropped += 1
            else:
                raise ValueError(
                    f"progress step {step} key {key!r} repeats with a different "
                    f"value: {seen[(step, key)]} then {value}"
                )
    if dropped:
        _log.info("dropped %d identical duplicate progress values", dropped)
    return [(step, key, value) for (step, key), value in seen.items()]


def replace_progress(
    conn: sqlite3.Connection,
    rows: Sequence[Mapping[str, Any]],
    *,
    wandb_id: str | None = None,
) -> None:
    """Replace `sweep_progress` with W&B history rows, one (step, key, value) row per numeric
    value. The step is the row's `_step`; None, bool and non-numeric values are skipped. NaN is
    stored as NULL and inf is kept. A repeated (step, key) with an identical value is stored
    once; one with a different value raises ValueError, and either way the old table is kept.

    With `wandb_id` (the sweep-level run the rows are the history of), the same transaction
    also stores the rows whole as that run's history (`replace_history`), which keeps the
    values this table skips. If either write fails, neither is made."""
    values = _progress_rows(rows)  # before any write: a bad row leaves the old table
    encoded = None if wandb_id is None else _encode_history(wandb_id, rows)
    with _transaction(conn):
        conn.execute("DELETE FROM sweep_progress")
        conn.executemany(
            "INSERT INTO sweep_progress (step, key, value) VALUES (?, ?, ?)", values
        )
        if wandb_id is not None and encoded is not None:
            _replace_history(conn, wandb_id, encoded)


def read_progress(conn: sqlite3.Connection) -> list[tuple[int, str, float | None]]:
    return [
        (step, key, value)
        for step, key, value in conn.execute(
            "SELECT step, key, value FROM sweep_progress ORDER BY step, key"
        )
    ]


# --- analysis result tables -------------------------------------------------------------------


def _is_json(value: Any) -> bool:
    return isinstance(value, (list, dict))


def _sql_type(value: Any) -> str:
    if _is_json(value) or isinstance(value, str):
        return "TEXT"
    if isinstance(value, float):
        return "REAL"
    if isinstance(value, int):  # bool included
        return "INTEGER"
    raise TypeError(f"unsupported result value {value!r} ({type(value).__name__})")


def _cell(value: Any) -> Any:
    if _is_json(value):
        return json.dumps(value)
    if value is None or isinstance(value, (str, int, float)):
        return value
    raise TypeError(f"unsupported result value {value!r} ({type(value).__name__})")


def _write_result_table(
    conn: sqlite3.Connection,
    name: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    description: str,
) -> None:
    """The statements of `write_result_table`, without a transaction of its own."""
    table = _quote(f"res_{_ident(name, 'result table name')}", "result table")
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(_ident(key, "column"))
    types: dict[str, str] = {}
    json_columns: list[str] = []
    for col in columns:
        first = next((r[col] for r in rows if r.get(col) is not None), None)
        types[col] = "TEXT" if first is None else _sql_type(first)
        if _is_json(first):
            json_columns.append(col)
    # Every value is checked and encoded before the first write, so a bad row cannot leave a
    # half-rewritten table.
    values = [tuple(_cell(r.get(c)) for c in columns) for r in rows]
    quoted = [f'"{c}"' for c in columns]
    conn.execute(f"DROP TABLE IF EXISTS {table}")
    if columns:
        defs = ", ".join(
            f"{q} {types[c]}" for q, c in zip(quoted, columns, strict=True)
        )
        conn.execute(f"CREATE TABLE {table} ({defs})")
        marks = ", ".join("?" for _ in columns)
        conn.executemany(
            f"INSERT INTO {table} ({', '.join(quoted)}) VALUES ({marks})",  # validated names
            values,
        )
    conn.execute(
        "INSERT OR REPLACE INTO res_index (name, description, n_rows, json_columns) "
        "VALUES (?, ?, ?, ?)",
        (name, description, len(rows), json.dumps(json_columns)),
    )


def write_result_table(
    conn: sqlite3.Connection,
    name: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    description: str,
) -> None:
    """Replace `res_<name>` with `rows` and record it in `res_index`. A column's type comes from
    its first non-null value; list and dict values are stored as JSON text. Keys missing from a
    row are NULL. With no rows only the index entry is written."""
    with _transaction(conn):
        _write_result_table(conn, name, rows, description=description)


def replace_result_tables(
    conn: sqlite3.Connection,
    tables: Sequence[tuple[str, Sequence[Mapping[str, Any]], str]],
) -> None:
    """In one transaction: write every (name, rows, description) of `tables` as
    `write_result_table` does, and drop every other `res_*` table and index entry, so the
    database holds exactly this set. Any failure leaves the previous set untouched."""
    names = [name for name, _, _ in tables]
    if len(set(names)) != len(names):
        raise ValueError(f"result table names repeat: {sorted(names)}")
    keep = {"res_index", *(f"res_{name}" for name in names)}
    with _transaction(conn):
        for name, rows, description in tables:
            _write_result_table(conn, name, rows, description=description)
        present = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND substr(name, 1, 4) = 'res_'"
            )
        ]
        for table in present:
            if table not in keep:
                conn.execute(f"DROP TABLE {_quote(table, 'result table')}")
        for (name,) in conn.execute("SELECT name FROM res_index").fetchall():
            if name not in names:
                conn.execute("DELETE FROM res_index WHERE name = ?", (name,))


def read_result_tables(conn: sqlite3.Connection) -> dict[str, list[dict[str, Any]]]:
    tables: dict[str, list[dict[str, Any]]] = {}
    index = conn.execute(
        "SELECT name, n_rows, json_columns FROM res_index ORDER BY name"
    ).fetchall()
    for name, n_rows, json_columns in index:
        if n_rows == 0:
            tables[name] = []
            continue
        table = _quote(f"res_{_ident(name, 'name')}", "result table")
        cursor = conn.execute(f"SELECT * FROM {table} ORDER BY rowid")  # validated name
        columns = [d[0] for d in cursor.description]
        decode = set(json.loads(json_columns))
        tables[name] = [
            {
                c: json.loads(v) if c in decode and v is not None else v
                for c, v in zip(columns, row, strict=True)
            }
            for row in cursor
        ]
    return tables
