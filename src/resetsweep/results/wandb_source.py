"""Source A: the W&B project's runs and histories, read-only, into the results store.

`ingest` talks to a `RunsClient`; only `WandbClient` imports wandb, so everything else runs
against a fake. Every history it fetches is stored whole (`store.replace_history`), beside
the eval curve parsed from it. Network calls run on a bounded thread pool and every SQLite write stays on the
calling thread (a connection is not shared across threads).
"""

import dataclasses
import logging
import random
import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Protocol

import requests
from wandb.errors import CommError
from wandb.sdk.lib.service.service_connection import WandbApiFailedError

from resetsweep.results.records import (
    RunKind,
    infer_ladder,
    parse_curve,
    parse_run,
    run_kind,
)
from resetsweep.results.store import (
    finished_ids_with_curves,
    replace_progress,
    upsert_runs_as_inferred,
    write_run_with_curve,
    write_snapshot,
)

_log = logging.getLogger(__name__)

W_AND_B_RUNNING = "running"
W_AND_B_FINISHED = "finished"
_LIST_PAGE_SIZE = 500
# wandb 0.31.2 turns requests.HTTPError and wandb-core failures into CommError
# (wandb/apis/normalize.py:21-60); requests errors and TimeoutError are the raw transport faults.
# WandbApiFailedError is the local wandb-core service failing a request ("the service process
# is busy and did not respond in time"): two ingests of the 4882-run group died on it.
TRANSIENT_ERRORS = (
    CommError,
    WandbApiFailedError,
    requests.exceptions.RequestException,
    TimeoutError,
)


def group_commit(payloads: Iterable[Mapping[str, Any]], group: str) -> str:
    """The one git commit W&B recorded for the group's runs. Raises ValueError when the runs
    recorded none, or more than one: a sweep resumes only on its own commit (`sweep_meta.json`),
    so two commits in one group mean runs of different code were mixed."""
    commits = sorted({str(p["commit"]) for p in payloads if p.get("commit")})
    if not commits:
        raise ValueError(f"W&B recorded no git commit for any run in group {group}")
    if len(commits) > 1:
        raise ValueError(
            f"the runs in group {group} ran on {len(commits)} commits "
            f"({', '.join(commits)}): one group must be one sweep's code"
        )
    return commits[0]


class RunsClient(Protocol):
    def list_runs(self, project: str, group: str) -> Iterable[Mapping[str, Any]]:
        """Payload dicts (id, name, state, job_type, created_at, commit, config, summary), no
        history. `commit` is the git commit W&B recorded for the run (None when it has none)."""
        ...

    def history(self, project: str, wandb_id: str) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class IngestSummary:
    listed: int
    fetched_history: int
    skipped: int
    by_kind: Mapping[str, int]


# --- the real client --------------------------------------------------------------------------


class WandbClient:
    """Read-only W&B public API. The key is held privately and scrubbed from any error text."""

    def __init__(
        self, api_key: str, *, base_url: str, timeout_s: float = 120.0
    ) -> None:
        if not api_key:
            raise ValueError("api_key is empty")
        self._api_key = api_key
        self._base_url = base_url
        self._timeout_s = timeout_s
        self._api: Any = None

    def __repr__(self) -> str:
        return f"WandbClient(base_url={self._base_url!r})"

    __str__ = __repr__

    def _scrubbed[T](self, call: Callable[[], T]) -> T:
        try:
            return call()
        except Exception as exc:
            if not self._leaks_key(exc):
                raise
            # Same retry class, key removed, no chained original (its text holds the key).
            message = str(exc).replace(self._api_key, "***")
            if isinstance(exc, CommError):
                raise CommError(message) from None
            if isinstance(exc, requests.exceptions.RequestException):
                raise requests.exceptions.RequestException(message) from None
            if isinstance(exc, TimeoutError):
                raise TimeoutError(message) from None
            raise RuntimeError(f"{type(exc).__name__}: {message}") from None

    def _leaks_key(self, exc: BaseException | None) -> bool:
        for _ in range(10):  # bounded walk of the cause chain
            if exc is None:
                return False
            if self._api_key in str(exc) or self._api_key in repr(exc):
                return True
            exc = exc.__cause__ or exc.__context__
        return True  # a chain this long is not worth inspecting; treat as leaking

    def _connect(self) -> Any:
        if self._api is None:
            import wandb

            # `timeout` is typed int | None in wandb 0.31.2 (apis/public/api.py:116).
            self._api = wandb.Api(
                api_key=self._api_key,
                overrides={"base_url": self._base_url},
                timeout=int(self._timeout_s),
            )
        return self._api

    def list_runs(self, project: str, group: str) -> list[Mapping[str, Any]]:
        def call() -> list[Mapping[str, Any]]:
            runs = self._connect().runs(
                project,
                filters={"group": group},
                per_page=_LIST_PAGE_SIZE,
                lazy=False,  # full config/summary come with each page (runs.py:134-137, 206-208)
            )
            return [
                {
                    "id": run.id,
                    "name": run.name,
                    "state": run.state,
                    "job_type": run.job_type,
                    "created_at": run.created_at,
                    "commit": run.commit,
                    "config": dict(run.config),
                    "summary": dict(run.summary._json_dict),  # as the export did
                }
                for run in runs
            ]

        return self._scrubbed(call)

    def history(self, project: str, wandb_id: str) -> list[dict[str, Any]]:
        def call() -> list[dict[str, Any]]:
            run = self._connect().run(f"{project}/{wandb_id}")
            return [dict(row) for row in run.scan_history()]

        return self._scrubbed(call)


def _as_bool(value: int | None) -> bool | None:
    return None if value is None else bool(value)


def sweep_is_finished(sweep_run_states: Sequence[str]) -> bool:
    """Whether the sweep is over, from the W&B states of its sweep-level runs: none is still
    running and at least one finished. A crashed or killed sweep-level run alone is not a
    finished sweep (it may be relaunched), and no sweep-level run at all proves nothing."""
    return W_AND_B_RUNNING not in sweep_run_states and (
        W_AND_B_FINISHED in sweep_run_states
    )


# --- ingest -----------------------------------------------------------------------------------


def _with_retries[T](
    call: Callable[[], T],
    *,
    key: str,
    retries: int,
    backoff_s: float,
    sleep: Callable[[float], None],
) -> T:
    """`call()`, retried on transient errors up to `retries` times. Delay before retry n is
    `backoff_s * 2**n * (0.5 + random())`, the random stream seeded by `key` so runs differ but
    a rerun is reproducible."""
    rng = random.Random(key)  # jitter, not security
    for attempt in range(retries + 1):
        try:
            return call()
        except TRANSIENT_ERRORS:
            if attempt == retries:
                raise
            sleep(backoff_s * 2**attempt * (0.5 + rng.random()))
    raise AssertionError("unreachable: the loop returns or raises")


def ingest(
    conn: sqlite3.Connection,
    client: RunsClient,
    *,
    project: str,
    group: str,
    now: Callable[[], str],
    workers: int = 8,
    retries: int = 4,
    backoff_s: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> IngestSummary:
    """Fetch the group's runs into `conn`; resumable, and safe to rerun while the sweep runs.

    Snapshot statuses are never authoritative here: the sweep's state files are applied by the
    caller afterwards. The first write puts the listed runs' inferred statuses back, so it
    also takes an earlier snapshot's authoritative flag down (same transaction).

    `sweep_finished` follows `sweep_is_finished` over every sweep-level run (a relaunch
    leaves more than one; that is logged as a warning), whose states the snapshot keeps.
    Spend and progress come from the sweep-level run created last. The snapshot's
    `code_commit` is the one commit W&B recorded for the runs (`group_commit`)."""
    if workers < 1 or retries < 0:
        raise ValueError(
            f"need workers >= 1 and retries >= 0, got {workers}, {retries}"
        )

    def fetch(wandb_id: str) -> list[dict[str, Any]]:
        return _with_retries(
            lambda: client.history(project, wandb_id),
            key=wandb_id,
            retries=retries,
            backoff_s=backoff_s,
            sleep=sleep,
        )

    payloads = _with_retries(
        lambda: [dict(p) for p in client.list_runs(project, group)],
        key=f"list:{group}",
        retries=retries,
        backoff_s=backoff_s,
        sleep=sleep,
    )
    code_commit = group_commit(payloads, group)  # before any write
    kinds: dict[str, RunKind] = {
        p["id"]: run_kind(p.get("config") or {}, p.get("job_type")) for p in payloads
    }
    sweep_budgets = [
        p["config"]["step_budget"] for p in payloads if kinds[p["id"]] == "sweep"
    ]
    ladder = infer_ladder(sweep_budgets) if sweep_budgets else None

    done = finished_ids_with_curves(conn)
    sweep_runs = sorted(
        (p for p in payloads if kinds[p["id"]] == "sweep_summary"),
        key=lambda p: (str(p["created_at"]), str(p["id"])),
    )
    if len(sweep_runs) > 1:
        _log.warning(
            "%d sweep-level runs in group %s (the sweep was relaunched and resumed): %s; progress and spend are "
            "read from the latest, %s",
            len(sweep_runs),
            group,
            ", ".join(f"{p['id']} ({p['state']})" for p in sweep_runs),
            sweep_runs[-1]["id"],
        )
    sweep_run = sweep_runs[-1] if sweep_runs else None
    sweep_run_states = [str(p["state"]) for p in sweep_runs]
    curve_payloads = {
        p["id"]: p
        for p in payloads
        if kinds[p["id"]] != "sweep_summary" and p["id"] not in done
    }
    # A run that needs history is written only once its history has arrived (record and curve
    # together): a non-running record committed ahead of a failed fetch would make the next
    # ingest treat the run as done while it still has a stale partial curve. The others have no
    # history in hand, so they keep the `auc_verified` computed when they were fetched.
    stored_verified = dict(conn.execute("SELECT wandb_id, auc_verified FROM runs"))
    upsert_runs_as_inferred(
        conn,
        [
            dataclasses.replace(
                parse_run(p, ladder=ladder),
                auc_verified=_as_bool(stored_verified.get(p["id"])),
            )
            for p in payloads
            if p["id"] not in curve_payloads
        ],
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures: dict[Future[list[dict[str, Any]]], str] = {
            pool.submit(fetch, wandb_id): wandb_id for wandb_id in curve_payloads
        }
        if sweep_run is not None:
            futures[pool.submit(fetch, sweep_run["id"])] = sweep_run["id"]
        try:
            for future in as_completed(futures):
                wandb_id, rows = futures[future], future.result()
                if sweep_run is not None and wandb_id == sweep_run["id"]:
                    # `sweep_progress` keeps the numbers only; the history, written in the
                    # same transaction, keeps every value.
                    replace_progress(conn, rows, wandb_id=wandb_id)
                    continue
                full = {**curve_payloads[wandb_id], "history": rows}
                record = parse_run(
                    full, ladder=ladder
                )  # with history: `auc_verified` set
                points = parse_curve(full)  # parse before any write
                # The whole history goes in with the run: the curve keeps the eval rows only.
                write_run_with_curve(conn, record, points, history=rows)
        except BaseException:
            for future in futures:
                future.cancel()
            raise

    by_kind: dict[str, int] = dict(Counter(kinds.values()))
    write_snapshot(
        conn,
        group=group,
        taken_at=now(),
        sweep_finished=sweep_is_finished(sweep_run_states),
        statuses_authoritative=False,
        code_commit=code_commit,
        counts=by_kind,
        sweep_run_states=sweep_run_states,
    )
    return IngestSummary(
        listed=len(payloads),
        fetched_history=len(curve_payloads),
        skipped=len(payloads) - len(curve_payloads) - (sweep_run is not None),
        by_kind=by_kind,
    )
