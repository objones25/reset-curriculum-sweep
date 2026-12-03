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
from typing import Any, NoReturn, Protocol

import requests
from wandb.errors import CommError

try:
    # The client<->local-service IPC error raised when the service process is briefly too busy
    # to answer (seen while paging a 3,400-run group). Only Exception in its bases, so it must
    # be caught by name. Imported defensively: if a wandb upgrade moves it, retry coverage for
    # this one class is lost, but the import (and ingest) keep working.
    from wandb.sdk.lib.service.service_connection import (
        WandbApiFailedError as _WandbApiFailedError,
    )

    _WANDB_SERVICE_BUSY: tuple[type[BaseException], ...] = (_WandbApiFailedError,)
except ImportError:  # pragma: no cover - wandb moved the symbol
    _WANDB_SERVICE_BUSY = ()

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
# Runs are listed one page at a time with their full config and summary (lazy=False). Against
# the CoreWeave forge backend a 500-wide eager page can take ~90s and intermittently exceeds the
# service-process deadline, raising WandbApiFailedError part-way through a large group; 100-wide
# pages return in well under 10s each and list a 3,400-run group reliably.
_LIST_PAGE_SIZE = 100
# wandb 0.31.2 turns requests.HTTPError and wandb-core failures into CommError
# (wandb/apis/normalize.py:21-60); requests errors and TimeoutError are the raw transport faults;
# _WANDB_SERVICE_BUSY is the service process reporting itself briefly busy. All are transient.
TRANSIENT_ERRORS = (
    CommError,
    requests.exceptions.RequestException,
    TimeoutError,
    *_WANDB_SERVICE_BUSY,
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
    def list_runs(
        self, project: str, group: str, *, created_before: str | None = None
    ) -> Iterable[Mapping[str, Any]]:
        """Payload dicts (id, name, state, job_type, created_at, commit, config, summary), no
        history. `commit` is the git commit W&B recorded for the run (None when it has none).
        With `created_before` (UTC, `YYYY-MM-DDTHH:MM:SS`), only runs created before it."""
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
        self,
        api_key: str,
        *,
        base_url: str,
        timeout_s: float = 120.0,
        retries: int = 4,
        backoff_s: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is empty")
        if retries < 0:
            raise ValueError(f"need retries >= 0, got {retries}")
        self._api_key = api_key
        self._base_url = base_url
        self._timeout_s = timeout_s
        self._retries = retries  # per page of the listing
        self._backoff_s = backoff_s
        self._sleep = sleep
        self._api: Any = None

    def __repr__(self) -> str:
        return f"WandbClient(base_url={self._base_url!r})"

    __str__ = __repr__

    def _scrubbed[T](self, call: Callable[[], T]) -> T:
        try:
            return call()
        except Exception as exc:  # noqa: BLE001 - _reraise_scrubbed always raises
            self._reraise_scrubbed(exc)

    def _reraise_scrubbed(self, exc: Exception) -> NoReturn:
        """Raise `exc` as it is, or, when its text holds the key, a copy without it. Call it
        from the `except` block that caught `exc`."""
        if not self._leaks_key(exc):
            raise exc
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

    def list_runs(
        self, project: str, group: str, *, created_before: str | None = None
    ) -> list[Mapping[str, Any]]:
        """Every run of the group (created before `created_before` when given), one page at a
        time. A page whose fetch fails with a transient error is fetched again after a backoff,
        up to `retries` times; the runs already read are kept, so a failure costs that one page,
        never the listing so far."""
        filters: dict[str, Any] = {"group": group}
        if created_before is not None:
            filters["createdAt"] = {"$lt": created_before}
        pages: Any = self._scrubbed(
            lambda: iter(
                self._connect().runs(
                    project,
                    filters=filters,
                    per_page=_LIST_PAGE_SIZE,
                    lazy=False,  # full config/summary come with each page (runs.py:134-137, 206-208)
                )
            )
        )
        rng = random.Random(f"list:{group}")  # jitter, not security
        out: list[Mapping[str, Any]] = []
        attempt = 0
        while True:
            try:
                run = next(pages)
            except StopIteration:
                return out
            except TRANSIENT_ERRORS as exc:
                if attempt == self._retries:
                    self._reraise_scrubbed(exc)
                # wandb 0.31.2's Paginator.__next__ bumps `index` before it fetches the next page
                # (apis/paginator.py:119-125), and a failed fetch stores nothing
                # (paginator.py:96). Step the index back so the retry fetches the same page from
                # the same cursor; without this it would skip that page's first run.
                pages.index -= 1
                self._sleep(self._backoff_s * 2**attempt * (0.5 + rng.random()))
                attempt += 1
                continue
            except Exception as exc:  # noqa: BLE001 - _reraise_scrubbed always raises
                self._reraise_scrubbed(exc)
            # The page came through: the next one gets the whole retry budget.
            attempt = 0
            out.append(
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
            )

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
    created_before: str | None = None,
) -> IngestSummary:
    """Fetch the group's runs into `conn`; resumable, and safe to rerun while the sweep runs.

    With `created_before`, runs created at or after it are left for a later ingest (see
    `RunsClient.list_runs`).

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

    # Not wrapped in `_with_retries`: a retry of the whole call would list the group again from
    # its first page. `WandbClient.list_runs` retries each page that fails where it failed.
    if created_before is not None:
        _log.info(
            "listing runs created before %sZ only: newer ones are left for a later ingest",
            created_before,
        )
    payloads = [
        dict(p) for p in client.list_runs(project, group, created_before=created_before)
    ]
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
