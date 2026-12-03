import copy
import logging
import os
import sqlite3
import types
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import pytest
from fixtures.payloads import (
    final_round_payload,
    int_valued_kw_payload,
    rung0_payload,
    rung0_payload_with_history,
    running_payload,
    sweep_summary_payload,
    tuning_payload,
)

from resetsweep.results.store import (
    connect,
    finished_ids_with_curves,
    iter_histories,
    read_history_rows,
    read_progress,
    read_runs,
    read_snapshot,
)
from resetsweep.results.wandb_source import (
    _LIST_PAGE_SIZE,
    IngestSummary,
    WandbClient,
    ingest,
)

PROJECT = "objones25/reset-curriculum-sweep"
GROUP = "sweep-20261126-044842"
_HISTORY = rung0_payload_with_history()["history"]
_PROGRESS = [{"_step": 0, "jobs_done": 1}, {"_step": 1, "jobs_done": 2.0}]


class FakeClient:
    """Serves payloads; `fail` maps a run id to the exceptions raised, in order, before it
    answers."""

    def __init__(self, payloads: Iterable[Mapping[str, Any]]) -> None:
        self.payloads = [copy.deepcopy(dict(p)) for p in payloads]
        self.fail: dict[str, list[BaseException]] = {}
        self.history_calls: list[str] = []
        self.progress = _PROGRESS
        self.cutoffs: list[str | None] = []

    def list_runs(
        self, project: str, group: str, *, created_before: str | None = None
    ) -> Iterable[Mapping[str, Any]]:
        assert (project, group) == (PROJECT, GROUP)
        self.cutoffs.append(created_before)
        return list(self.payloads)

    def history(self, project: str, wandb_id: str) -> list[dict[str, Any]]:
        self.history_calls.append(wandb_id)
        errors = self.fail.get(wandb_id)
        if errors:
            raise errors.pop(0)
        if wandb_id == "p8remenq":
            return copy.deepcopy(self.progress)
        return copy.deepcopy(_HISTORY)


def _all_payloads(*, running: bool = True) -> list[dict[str, Any]]:
    out = [
        rung0_payload(),
        int_valued_kw_payload(),
        final_round_payload(),
        tuning_payload(),
        sweep_summary_payload(),
    ]
    if running:
        out.append(running_payload())
    return out


def _ladder() -> list[dict[str, Any]]:
    """Runs at all three budgets: `infer_ladder` needs the whole ladder."""
    return [rung0_payload(), int_valued_kw_payload(), final_round_payload()]


def _ingest(
    conn: sqlite3.Connection,
    client: FakeClient,
    sleeps: list[float] | None = None,
    **kwargs: Any,
) -> IngestSummary:
    record: Callable[[float], None] = (sleeps if sleeps is not None else []).append
    return ingest(
        conn,
        client,
        project=PROJECT,
        group=GROUP,
        now=lambda: "2026-11-27T00:00:00Z",
        sleep=record,
        **kwargs,
    )


def _count(conn: sqlite3.Connection, table: str) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[
        0
    ]  # test table names


def test_ingest_stores_every_listed_run_and_curve(tmp_path: Path) -> None:
    conn = connect(tmp_path / "s.sqlite")
    summary = _ingest(conn, FakeClient(_all_payloads()))
    assert summary.listed == 6
    assert dict(summary.by_kind) == {"sweep": 4, "tuning": 1, "sweep_summary": 1}
    assert summary.fetched_history == 5
    assert summary.skipped == 0
    assert len(read_runs(conn, kind="sweep")) == 4
    assert len(read_runs(conn, kind="tuning")) == 1
    assert _count(conn, "runs") == 6
    assert _count(conn, "curve_points") == 5 * 21
    assert read_progress(conn) == [(0, "jobs_done", 1.0), (1, "jobs_done", 2.0)]


def test_ingest_stores_repeated_sweep_history_rows_once(tmp_path: Path) -> None:
    conn = connect(tmp_path / "s.sqlite")
    client = FakeClient(_all_payloads())
    # Pagination overlap: a block of rows comes back twice, identical.
    client.progress = [*_PROGRESS, *_PROGRESS]
    _ingest(conn, client)
    assert read_progress(conn) == [(0, "jobs_done", 1.0), (1, "jobs_done", 2.0)]
    assert _count(conn, "snapshot") == 1


def test_rounds_use_the_ladder_inferred_from_sweep_runs(tmp_path: Path) -> None:
    conn = connect(tmp_path / "s.sqlite")
    _ingest(conn, FakeClient(_all_payloads()))
    rounds = {r.step_budget: r.round for r in read_runs(conn, kind="sweep")}
    assert rounds == {8071729: 0, 24215187: 1, 72645561: 2}


def test_rerun_fetches_history_only_for_new_or_unfinished(tmp_path: Path) -> None:
    conn = connect(tmp_path / "s.sqlite")
    _ingest(conn, FakeClient(_all_payloads()))
    client = FakeClient(_all_payloads())
    summary = _ingest(conn, client)
    # the running run is refetched; the sweep-level run's progress is refetched too
    assert sorted(client.history_calls) == sorted([running_payload()["id"], "p8remenq"])
    assert summary.fetched_history == 1
    assert summary.skipped == 4


def test_running_run_refetched_and_updated_when_it_finishes(tmp_path: Path) -> None:
    conn = connect(tmp_path / "s.sqlite")
    _ingest(conn, FakeClient(_all_payloads()))
    assert finished_ids_with_curves(conn).isdisjoint({running_payload()["id"]})
    done = running_payload()
    done["state"] = "finished"
    done["summary"] = rung0_payload()["summary"]
    payloads = [*_all_payloads(running=False), done]
    summary = _ingest(conn, FakeClient(payloads))
    assert summary.fetched_history == 1
    record = next(r for r in read_runs(conn) if r.wandb_id == done["id"])
    assert (record.state, record.status, record.auc) == ("finished", "ok", 0.25)
    assert done["id"] in finished_ids_with_curves(conn)
    assert _count(conn, "curve_points") == 5 * 21


def test_transient_error_is_retried_then_succeeds(tmp_path: Path) -> None:
    conn = connect(tmp_path / "s.sqlite")
    client = FakeClient(_ladder())
    rid = rung0_payload()["id"]
    client.fail[rid] = [TimeoutError("slow"), TimeoutError("slow")]
    sleeps: list[float] = []
    summary = _ingest(conn, client, sleeps, backoff_s=2.0)
    assert summary.fetched_history == 3
    assert len(sleeps) == 2
    # delay = backoff_s * 2**attempt * (0.5 + jitter in [0, 1))
    assert 1.0 <= sleeps[0] < 3.0
    assert 2.0 <= sleeps[1] < 6.0
    assert _count(conn, "curve_points") == 3 * 21


def test_ingest_asks_only_for_runs_created_before_the_cutoff(tmp_path: Path) -> None:
    client = FakeClient(_ladder())
    _ingest(
        connect(tmp_path / "s.sqlite"), client, created_before="2026-12-01T20:00:00"
    )
    assert client.cutoffs == ["2026-12-01T20:00:00"]


def test_ingest_without_a_cutoff_asks_for_every_run(tmp_path: Path) -> None:
    client = FakeClient(_ladder())
    _ingest(connect(tmp_path / "s.sqlite"), client)
    assert client.cutoffs == [None]


def test_wandb_api_failed_error_is_retried_then_succeeds(tmp_path: Path) -> None:
    # The wandb service process raises WandbApiFailedError when it is briefly too busy to
    # answer a request (seen while paging a 3,400-run group). It is transient, so ingest must
    # retry it with backoff rather than abandon the whole download.
    from wandb.sdk.lib.service.service_connection import WandbApiFailedError

    conn = connect(tmp_path / "s.sqlite")
    client = FakeClient(_ladder())
    rid = rung0_payload()["id"]
    client.fail[rid] = [WandbApiFailedError("busy"), WandbApiFailedError("busy")]
    sleeps: list[float] = []
    summary = _ingest(conn, client, sleeps, backoff_s=2.0)
    assert summary.fetched_history == 3
    assert len(sleeps) == 2
    assert _count(conn, "curve_points") == 3 * 21


def test_retry_delays_are_deterministic_per_run(tmp_path: Path) -> None:
    runs: list[list[float]] = []
    for name in ("a.sqlite", "b.sqlite"):
        client = FakeClient(_ladder())
        client.fail[rung0_payload()["id"]] = [TimeoutError("x"), TimeoutError("x")]
        sleeps: list[float] = []
        _ingest(connect(tmp_path / name), client, sleeps)
        runs.append(sleeps)
    assert runs[0] == runs[1]


def test_persistent_error_fails_without_partial_duplicates(tmp_path: Path) -> None:
    conn = connect(tmp_path / "s.sqlite")
    payloads = [*_ladder(), running_payload()]
    client = FakeClient(payloads)
    bad = running_payload()["id"]
    client.fail[bad] = [TimeoutError("down")] * 10
    sleeps: list[float] = []
    with pytest.raises(TimeoutError):
        _ingest(conn, client, sleeps, retries=3, workers=1)
    assert len(sleeps) == 3  # bounded: `retries` retries, then the error propagates
    assert (
        _count(conn, "runs") == 3
    )  # the failed run has no record until its history lands
    # rerun after the fault clears completes with no duplicate rows
    client.fail.clear()
    _ingest(conn, client)
    assert _count(conn, "runs") == 4
    assert _count(conn, "curve_points") == 4 * 21
    ids = conn.execute(
        "SELECT wandb_id, COUNT(*) FROM curve_points GROUP BY wandb_id"
    ).fetchall()
    assert {n for _, n in ids} == {21}


def test_run_that_finishes_then_fails_its_fetch_is_refetched_next_time(
    tmp_path: Path,
) -> None:
    conn = connect(tmp_path / "s.sqlite")
    rid = running_payload()["id"]
    partial = _HISTORY[:10]  # 5 eval points so far

    class Partial(FakeClient):
        def history(self, project: str, wandb_id: str) -> list[dict[str, Any]]:
            rows = super().history(project, wandb_id)
            return partial if wandb_id == rid else rows

    _ingest(conn, Partial([*_ladder(), running_payload()]))
    assert conn.execute(
        "SELECT COUNT(*) FROM curve_points WHERE wandb_id = ?", (rid,)
    ).fetchone() == (5,)

    done = running_payload()
    done["state"] = "finished"
    done["summary"] = rung0_payload()["summary"]
    failing = FakeClient([*_ladder(), done])
    failing.fail[rid] = [TimeoutError("down")] * 10
    with pytest.raises(TimeoutError):
        _ingest(conn, failing, retries=1, workers=1)

    clean = FakeClient([*_ladder(), done])
    _ingest(conn, clean)
    assert rid in clean.history_calls
    assert conn.execute(
        "SELECT COUNT(*) FROM curve_points WHERE wandb_id = ?", (rid,)
    ).fetchone() == (21,)
    assert rid in finished_ids_with_curves(conn)


def test_run_whose_curve_cannot_be_written_is_refetched_next_time(
    tmp_path: Path,
) -> None:
    conn = connect(tmp_path / "s.sqlite")
    rid = running_payload()["id"]

    class Scripted(FakeClient):
        def __init__(self, payloads: Iterable[Mapping[str, Any]], rows: Any) -> None:
            super().__init__(payloads)
            self.rows = rows

        def history(self, project: str, wandb_id: str) -> list[dict[str, Any]]:
            out = super().history(project, wandb_id)
            return copy.deepcopy(self.rows) if wandb_id == rid else out

    _ingest(conn, Scripted([*_ladder(), running_payload()], _HISTORY[:10]))
    done = running_payload()
    done["state"] = "finished"
    done["summary"] = rung0_payload()["summary"]
    duplicated = [*_HISTORY, _HISTORY[-1]]  # one eval step twice
    with pytest.raises(sqlite3.IntegrityError):
        _ingest(conn, Scripted([*_ladder(), done], duplicated))
    row = conn.execute("SELECT state FROM runs WHERE wandb_id = ?", (rid,)).fetchone()
    assert row == ("running",)

    _ingest(conn, Scripted([*_ladder(), done], _HISTORY))
    assert conn.execute(
        "SELECT COUNT(*) FROM curve_points WHERE wandb_id = ?", (rid,)
    ).fetchone() == (21,)


def test_failed_fetch_commits_no_new_record_for_that_run(tmp_path: Path) -> None:
    conn = connect(tmp_path / "s.sqlite")
    client = FakeClient([*_ladder(), running_payload()])
    client.fail[running_payload()["id"]] = [TimeoutError("down")] * 10
    with pytest.raises(TimeoutError):
        _ingest(conn, client, retries=0, workers=1)
    stored = {r.wandb_id for r in read_runs(conn, kind="sweep")}
    assert running_payload()["id"] not in stored


def test_rerun_keeps_auc_verified_of_skipped_runs(tmp_path: Path) -> None:
    conn = connect(tmp_path / "s.sqlite")
    _ingest(conn, FakeClient(_all_payloads()))
    first = {r.wandb_id: r.auc_verified for r in read_runs(conn)}
    assert any(v is not None for v in first.values())
    _ingest(conn, FakeClient(_all_payloads()))
    second = {r.wandb_id: r.auc_verified for r in read_runs(conn)}
    assert second == first


def test_non_transient_error_is_not_retried(tmp_path: Path) -> None:
    conn = connect(tmp_path / "s.sqlite")
    client = FakeClient(_ladder())
    client.fail[rung0_payload()["id"]] = [KeyError("boom")]
    sleeps: list[float] = []
    with pytest.raises(KeyError):
        _ingest(conn, client, sleeps)
    assert sleeps == []
    assert client.history_calls.count(rung0_payload()["id"]) == 1


@pytest.mark.parametrize("sweep_state", ["running", "finished"])
def test_snapshot_marks_provisional_while_sweep_run_is_running(
    tmp_path: Path, sweep_state: str
) -> None:
    conn = connect(tmp_path / "s.sqlite")
    sweep = sweep_summary_payload()
    sweep["state"] = sweep_state
    _ingest(conn, FakeClient([*_ladder(), sweep]))
    row = conn.execute(
        "SELECT grp, taken_at, sweep_finished, statuses_authoritative, code_commit, counts "
        "FROM snapshot"
    ).fetchone()
    assert row[0] == GROUP
    assert row[1] == "2026-11-27T00:00:00Z"
    assert row[2] == int(sweep_state != "running")
    assert row[3] == 0
    assert row[4] == "827bf3e79a45faae0716135d93482f817b963e83"
    assert row[5] == '{"sweep": 3, "sweep_summary": 1}'


_SECOND_COMMIT = "7374f4c8869756b284ba65bb0bd9422ff2aa963c"


def _with_commit(
    payloads: list[dict[str, Any]], commit: str | None
) -> list[dict[str, Any]]:
    return [{**p, "commit": commit} for p in payloads]


def test_snapshot_records_the_commit_wandb_recorded_on_the_runs(tmp_path: Path) -> None:
    conn = connect(tmp_path / "s.sqlite")
    payloads = _with_commit([*_ladder(), sweep_summary_payload()], _SECOND_COMMIT)
    payloads[0]["commit"] = None  # a run W&B recorded no commit for says nothing
    _ingest(conn, FakeClient(payloads))
    snapshot = read_snapshot(conn)
    assert snapshot is not None
    assert snapshot["code_commit"] == _SECOND_COMMIT


def test_a_group_whose_runs_ran_on_two_commits_is_refused(tmp_path: Path) -> None:
    conn = connect(tmp_path / "s.sqlite")
    payloads = _with_commit([*_ladder(), sweep_summary_payload()], _SECOND_COMMIT)
    payloads[1]["commit"] = "827bf3e79a45faae0716135d93482f817b963e83"
    with pytest.raises(ValueError, match="2 commits") as info:
        _ingest(conn, FakeClient(payloads))
    assert _SECOND_COMMIT in str(info.value)
    assert _count(conn, "runs") == 0  # refused before anything was written


def test_a_group_with_no_recorded_commit_is_refused(tmp_path: Path) -> None:
    conn = connect(tmp_path / "s.sqlite")
    payloads = _with_commit([*_ladder(), sweep_summary_payload()], None)
    with pytest.raises(ValueError, match="no git commit"):
        _ingest(conn, FakeClient(payloads))
    assert _count(conn, "runs") == 0


def test_list_runs_carries_the_commit_wandb_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import wandb

    run = SimpleNamespace(
        id="r1",
        name="n",
        state="finished",
        job_type=None,
        created_at="2026-11-30T13:08:07Z",
        config={},
        summary=SimpleNamespace(_json_dict={}),
        commit=_SECOND_COMMIT,
    )

    class Api:
        def __init__(self, **_: Any) -> None: ...

        def runs(self, path: str, **kwargs: Any) -> list[Any]:
            return [run]

    monkeypatch.setattr(wandb, "Api", Api)
    (payload,) = WandbClient(_KEY, base_url="https://example.invalid").list_runs(
        PROJECT, GROUP
    )
    assert payload["commit"] == _SECOND_COMMIT


def test_snapshot_is_unfinished_without_a_sweep_level_run(tmp_path: Path) -> None:
    conn = connect(tmp_path / "s.sqlite")
    _ingest(conn, FakeClient(_ladder()))
    assert conn.execute("SELECT sweep_finished FROM snapshot").fetchone()[0] == 0
    assert read_progress(conn) == []


def test_workers_are_bounded(tmp_path: Path) -> None:
    import threading

    live = 0
    peak = 0
    lock = threading.Lock()
    gate = threading.Event()

    class Slow(FakeClient):
        def history(self, project: str, wandb_id: str) -> list[dict[str, Any]]:
            nonlocal live, peak
            with lock:
                live += 1
                peak = max(peak, live)
            gate.wait(0.05)
            with lock:
                live -= 1
            return super().history(project, wandb_id)

    _ingest(connect(tmp_path / "s.sqlite"), Slow(_all_payloads()), workers=2)
    assert peak <= 2


# --- WandbClient ------------------------------------------------------------------------------

_KEY = "SECRET-KEY-123"


class _LeakyApi:
    """A fake `wandb.Api` that fails and echoes its key in the message, the worst case."""

    def __init__(self, *, api_key: str, **_: Any) -> None:
        self.api_key = api_key

    def runs(self, *_: Any, **__: Any) -> Any:
        from wandb.errors import CommError

        raise CommError(f"auth failed for key {self.api_key}")


def test_api_key_never_in_error_text(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import wandb

    monkeypatch.setattr(wandb, "Api", _LeakyApi)
    client = WandbClient(_KEY, base_url="https://example.invalid", timeout_s=5)
    with caplog.at_level(logging.DEBUG), pytest.raises(Exception) as info:
        client.list_runs(PROJECT, GROUP)
    assert _KEY not in str(info.value)
    assert _KEY not in repr(info.value)
    assert _KEY not in caplog.text
    assert info.value.__cause__ is None
    assert info.value.__suppress_context__


def test_list_runs_loads_full_data_with_the_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import wandb

    seen: dict[str, Any] = {}

    class Api:
        def __init__(self, **_: Any) -> None: ...

        def runs(self, path: str, **kwargs: Any) -> list[Any]:
            seen.update(kwargs)
            return []

    monkeypatch.setattr(wandb, "Api", Api)
    WandbClient(_KEY, base_url="https://example.invalid").list_runs(PROJECT, GROUP)
    assert seen["lazy"] is False  # full config/summary arrive with each page
    assert seen["per_page"] == _LIST_PAGE_SIZE
    assert seen["filters"] == {"group": GROUP}


def test_list_runs_filters_on_the_creation_cutoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import wandb

    seen: dict[str, Any] = {}

    class Api:
        def __init__(self, **_: Any) -> None: ...

        def runs(self, path: str, **kwargs: Any) -> list[Any]:
            seen.update(kwargs)
            return []

    monkeypatch.setattr(wandb, "Api", Api)
    client = WandbClient(_KEY, base_url="https://example.invalid")
    client.list_runs(PROJECT, GROUP, created_before="2026-12-01T20:00:00")
    assert seen["filters"] == {
        "group": GROUP,
        "createdAt": {"$lt": "2026-12-01T20:00:00"},
    }


def _fake_run(rid: str) -> Any:
    return types.SimpleNamespace(
        id=rid,
        name=rid,
        state="finished",
        job_type="tuning",
        created_at="2026-11-30T13:08:00Z",
        commit=_SECOND_COMMIT,
        config={"seed": 0},
        summary=types.SimpleNamespace(_json_dict={"auc": 1.0}),
    )


def _scripted_paginator(pages: list[list[Any]], fail_loads: list[int]) -> Any:
    """The real wandb Paginator (its own `__next__` and `_load_page`) over scripted pages.
    `fail_loads` lists page numbers whose fetch raises the service-busy error, once per
    entry, before the response is stored -- as the real fetch does."""
    from wandb.apis.paginator import Paginator
    from wandb.sdk.lib.service.service_connection import WandbApiFailedError

    class Scripted(Paginator[Any]):
        QUERY = None

        def __init__(self) -> None:
            super().__init__(service_api=None, variables={}, per_page=2)  # type: ignore[arg-type]  # never queried
            self.loaded = 0
            self.fails = list(fail_loads)

        @property
        def more(self) -> bool:
            return self.loaded < len(pages)

        @property
        def cursor(self) -> str | None:
            return str(self.loaded)

        def _update_response(self) -> None:
            if self.loaded in self.fails:
                self.fails.remove(self.loaded)
                raise WandbApiFailedError("the service process is busy")
            self.last_response = pages[self.loaded]

        def convert_objects(self) -> list[Any]:
            page = pages[self.loaded]  # the response `_update_response` just stored
            self.loaded += 1
            return list(page)

    return Scripted()


def _client_listing(
    monkeypatch: pytest.MonkeyPatch,
    paginator: Any,
    sleeps: list[float],
    retries: int = 4,
) -> list[Mapping[str, Any]]:
    import wandb

    class Api:
        def __init__(self, **_: Any) -> None: ...

        def runs(self, path: str, **kwargs: Any) -> Any:
            return paginator

    monkeypatch.setattr(wandb, "Api", Api)
    client = WandbClient(
        _KEY, base_url="https://example.invalid", retries=retries, sleep=sleeps.append
    )
    return client.list_runs(PROJECT, GROUP)


def test_list_runs_retries_a_failed_page_without_restarting_or_skipping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The real paginator bumps its index before fetching a page, so a naive retry of
    # `next()` would skip the first run of the page that failed.
    pages = [
        [_fake_run("r0"), _fake_run("r1")],
        [_fake_run("r2"), _fake_run("r3")],
        [_fake_run("r4")],
    ]
    paginator = _scripted_paginator(pages, fail_loads=[1, 1, 2])
    sleeps: list[float] = []
    listed = _client_listing(monkeypatch, paginator, sleeps)
    assert [p["id"] for p in listed] == ["r0", "r1", "r2", "r3", "r4"]
    assert len(sleeps) == 3
    # Each page fetched successfully once: no restart from the first page.
    assert paginator.loaded == 3


def test_list_runs_gives_up_after_the_retries_on_one_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from wandb.sdk.lib.service.service_connection import WandbApiFailedError

    pages = [[_fake_run("r0")], [_fake_run("r1")]]
    paginator = _scripted_paginator(pages, fail_loads=[1] * 10)
    sleeps: list[float] = []
    with pytest.raises(WandbApiFailedError):
        _client_listing(monkeypatch, paginator, sleeps, retries=3)
    # Bounded: `retries` retries on the page, then the error propagates.
    assert len(sleeps) == 3


def test_wandb_client_repr_hides_the_key() -> None:
    client = WandbClient(_KEY, base_url="https://example.invalid")
    assert _KEY not in repr(client)
    assert _KEY not in str(client)


@pytest.mark.network
@pytest.mark.skipif(
    os.environ.get("RESETSWEEP_NETWORK_TESTS") != "1",
    reason="set RESETSWEEP_NETWORK_TESTS=1 (reads the real W&B group)",
)
def test_reads_one_page_of_the_real_group() -> None:
    import wandb

    from resetsweep.launch.env_file import load_secrets

    api = wandb.Api(
        api_key=load_secrets(Path(".env")).wandb_api_key,
        overrides={"base_url": "https://api.forge.coreweave.com"},
        timeout=60,
    )
    # per_page=1 and next(): one request for one run, never the whole group
    first = next(iter(api.runs(PROJECT, filters={"group": GROUP}, per_page=1)))
    assert first.id
    assert first.state


# --- final-review fix wave, theme A -------------------------------------------------------------


def _sweep_level(run_id: str, state: str, created_at: str) -> dict[str, Any]:
    return {
        **sweep_summary_payload(),
        "id": run_id,
        "state": state,
        "created_at": created_at,
    }


@pytest.mark.parametrize(
    ("states", "finished"),
    [
        (["crashed", "running"], False),
        (["crashed", "finished"], True),
        (["crashed"], False),
        (["finished"], True),
        (["running"], False),
        (["finished", "running"], False),
        (["killed", "failed"], False),
    ],
)
def test_sweep_is_finished_only_when_no_sweep_run_runs_and_one_finished(
    tmp_path: Path, states: list[str], finished: bool
) -> None:
    conn = connect(tmp_path / "s.sqlite")
    sweeps = [
        _sweep_level(f"sweep{i}", state, f"2026-11-26T0{i}:00:00Z")
        for i, state in enumerate(states)
    ]
    _ingest(conn, FakeClient([*_ladder(), *sweeps]))
    snap = read_snapshot(conn)
    assert snap is not None
    assert snap["sweep_finished"] is finished
    assert snap["sweep_run_states"] == states


def test_snapshot_stores_no_states_without_a_sweep_level_run(tmp_path: Path) -> None:
    conn = connect(tmp_path / "s.sqlite")
    _ingest(conn, FakeClient(_ladder()))
    snap = read_snapshot(conn)
    assert snap is not None
    assert (snap["sweep_finished"], snap["sweep_run_states"]) == (False, [])


def test_several_sweep_level_runs_warn_and_the_latest_gives_the_progress(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    conn = connect(tmp_path / "s.sqlite")
    # Listed newest first: the order of the listing must not decide.
    sweeps = [
        _sweep_level("p8remenq", "finished", "2026-11-26T09:00:00Z"),
        _sweep_level("older", "crashed", "2026-11-26T04:00:00Z"),
    ]
    client = FakeClient([*sweeps, *_ladder()])
    with caplog.at_level(logging.WARNING):
        _ingest(conn, client)
    assert "2 sweep-level runs" in caplog.text
    assert "older" in caplog.text and "p8remenq" in caplog.text
    # Only "p8remenq" serves the progress rows; "older" would serve a run's history.
    assert read_progress(conn) == [(0, "jobs_done", 1.0), (1, "jobs_done", 2.0)]
    assert "older" not in client.history_calls
    snap = read_snapshot(conn)
    assert snap is not None
    assert snap["sweep_run_states"] == ["crashed", "finished"]  # oldest first

    one = connect(tmp_path / "one.sqlite")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _ingest(one, FakeClient([*_ladder(), sweep_summary_payload()]))
    assert "sweep-level runs" not in caplog.text


def test_a_reingest_that_fails_leaves_no_authoritative_flag_over_inferred_statuses(
    tmp_path: Path,
) -> None:
    conn = connect(tmp_path / "s.sqlite")
    sweep = _sweep_level("p8remenq", "finished", "2026-11-26T04:48:47Z")
    _ingest(conn, FakeClient([*_ladder(), sweep]))
    # What `apply_state` leaves behind: state statuses on the runs, the flag set.
    conn.execute("UPDATE runs SET status = 'not_ok', status_source = 'state'")
    conn.execute("UPDATE snapshot SET statuses_authoritative = 1")
    conn.commit()
    client = FakeClient([*_ladder(), sweep])
    client.fail["p8remenq"] = [KeyError("boom")]  # the history fetch, after the upsert
    with pytest.raises(KeyError):
        _ingest(conn, client)
    # The upsert put the inferred statuses back, so the flag must be down too.
    assert {r.status_source for r in read_runs(conn)} == {"inferred"}
    snap = read_snapshot(conn)
    assert snap is not None
    assert snap["statuses_authoritative"] is False


# --- the whole history is kept --------------------------------------------------------------------


def test_ingest_stores_the_whole_history_of_every_run_it_fetches(
    tmp_path: Path,
) -> None:
    conn = connect(tmp_path / "s.sqlite")
    _ingest(conn, FakeClient(_all_payloads()))
    stored = dict(iter_histories(conn))
    # Sweep runs (the running one too), the tuning run, and the sweep-level run.
    assert set(stored) == {p["id"] for p in _all_payloads()}
    assert _count(conn, "run_history") == 6
    for payload in _all_payloads():
        expected = _PROGRESS if payload["id"] == "p8remenq" else _HISTORY
        assert read_history_rows(conn, payload["id"]) == expected
    # Rows that `curve_points` leaves out are in the history: the 21 training rows.
    training = [
        r
        for r in read_history_rows(conn, rung0_payload()["id"])
        if "train/curriculum_return" in r
    ]
    assert len(training) == 21


def test_rerun_keeps_the_history_of_runs_it_does_not_fetch_again(
    tmp_path: Path,
) -> None:
    conn = connect(tmp_path / "s.sqlite")
    _ingest(conn, FakeClient(_all_payloads(running=False)))
    client = FakeClient(_all_payloads(running=False))
    _ingest(conn, client)
    assert client.history_calls == ["p8remenq"]
    assert read_history_rows(conn, rung0_payload()["id"]) == _HISTORY


def test_a_run_that_grew_has_its_history_replaced(tmp_path: Path) -> None:
    conn = connect(tmp_path / "s.sqlite")
    rid = running_payload()["id"]

    class Partial(FakeClient):
        def history(self, project: str, wandb_id: str) -> list[dict[str, Any]]:
            rows = super().history(project, wandb_id)
            return rows[:10] if wandb_id == rid else rows

    _ingest(conn, Partial([*_ladder(), running_payload()]))
    assert read_history_rows(conn, rid) == _HISTORY[:10]
    _ingest(conn, FakeClient([*_ladder(), running_payload()]))
    assert read_history_rows(conn, rid) == _HISTORY


def test_a_history_that_cannot_be_stored_fails_the_ingest_and_writes_no_run(
    tmp_path: Path,
) -> None:
    conn = connect(tmp_path / "s.sqlite")
    rid = running_payload()["id"]

    class Unstorable(FakeClient):
        def history(self, project: str, wandb_id: str) -> list[dict[str, Any]]:
            rows = super().history(project, wandb_id)
            return (
                [*rows, {"_step": 99, "thing": object()}] if wandb_id == rid else rows
            )

    with pytest.raises(ValueError, match="'thing'"):
        _ingest(conn, Unstorable([*_ladder(), running_payload()]), workers=1)
    assert rid not in {r.wandb_id for r in read_runs(conn, kind="sweep")}
    assert rid not in dict(iter_histories(conn))
