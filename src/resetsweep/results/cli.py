"""`sweep-results`: W&B sweep -> SQLite -> analysis -> dashboard datasets -> report tables.

Subcommands: `ingest` (W&B runs, then the sweep's state files when there are any), `analyse`,
`dashboard` (dataset files and the store batch), `site` (the static website) and
`report-tables`. Every command names its database; `ingest` defaults to `results/<group>.sqlite`. The diagnostics go to the
log; what a command was asked to show (a dataset listing, a mismatch, the duplicate-training
count) goes to stdout. The W&B
key, the only secret read, is read by `load_secret` and handed only to the client.
"""

import argparse
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

from resetsweep.launch.env_file import MissingSecret, load_secret
from resetsweep.results.analysis import DUPLICATE, FINGERPRINT_UNKNOWN
from resetsweep.results.dashboard.datasets import export_datasets, store_batch
from resetsweep.results.dashboard.site import write_site
from resetsweep.results.questions import (
    ANALYSIS_META,
    CROSS_CHECK_MISMATCH,
    CROSS_CHECK_NOT_COMPARABLE,
    CROSS_CHECK_NOTHING_COMPARED,
    analyse,
    require_current,
)
from resetsweep.results.report_tables import REPORT_TABLES, fill_markers, marker_names
from resetsweep.results.state_source import apply_state, load_state, state_sweep_id
from resetsweep.results.store import (
    StoreError,
    connect,
    read_result_tables,
    read_snapshot,
)
from resetsweep.results.wandb_source import (
    TRANSIENT_ERRORS,
    RunsClient,
    WandbClient,
    ingest,
)

_log = logging.getLogger(__name__)

# The first sweep's database. `ingest` takes no default group: one would re-read the first
# sweep without a word when a new one was meant (final review).
STATE_DIR_DEFAULT: Final = Path("results/state")
DATASETS_DIR_DEFAULT: Final = Path("results/datasets")
PROJECT_DEFAULT: Final = "objones25/reset-curriculum-sweep"
BASE_URL_DEFAULT: Final = "https://api.forge.coreweave.com"
ENV_FILE_DEFAULT: Final = Path(".env")
SITE_DIR_DEFAULT: Final = Path("results/site")
# The W&B server answered HTTP 500 for every run created in the last few minutes while the
# 2026-11-30 sweep was live (each request retried until the client gave up); runs created more
# than 30 minutes earlier listed cleanly.
SETTLE_MINUTES_DEFAULT: Final = 30
STORE_BATCH_FILE: Final = "store_batch.json"
# Each address passes `store_batch`'s "/_blob/" check; the controller swaps in the upload's.
_PLACEHOLDER: Final = "/_blob/<upload:{id}>"


class WandbUnreachable(Exception):
    """W&B kept failing with a transient error; the message is one line with no key in it."""


def _make_client(api_key: str, base_url: str) -> RunsClient:
    return WandbClient(api_key, base_url=base_url)


def _settle_minutes(text: str) -> int:
    minutes = int(text)
    if minutes < 0:
        raise argparse.ArgumentTypeError(
            f"--settle-minutes must be >= 0, got {minutes}"
        )
    return minutes


def _created_before(settle_minutes: int, now: datetime) -> str | None:
    """The creation cutoff (UTC, as W&B's `createdAt` filter takes it), None for no cutoff."""
    if settle_minutes == 0:
        return None
    return (now - timedelta(minutes=settle_minutes)).strftime("%Y-%m-%dT%H:%M:%S")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sweep-results",
        description="Analyse the reset-curriculum sweep's W&B runs and state files.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    def add_db(s: argparse.ArgumentParser) -> None:
        # Required: a default database once pointed at the invalid first sweep.
        s.add_argument(
            "--db",
            type=Path,
            required=True,
            help="the sweep's SQLite file, results/<group>.sqlite",
        )

    def add_state_dir(s: argparse.ArgumentParser) -> None:
        s.add_argument(
            "--state-dir",
            type=Path,
            default=None,
            help=f"copy of the sweep's state files (default {STATE_DIR_DEFAULT} when it "
            "exists and its sweep_id.txt names this sweep)",
        )

    ing = sub.add_parser("ingest", help="read the W&B runs, then apply the state files")
    ing.add_argument(
        "--db",
        type=Path,
        default=None,
        help="SQLite file (default results/<group>.sqlite: one database per sweep)",
    )
    add_state_dir(ing)
    ing.add_argument(
        "--group",
        required=True,
        help="W&B run group, e.g. sweep-20261126-044842 (the first sweep); a database "
        "that holds another group is refused",
    )
    ing.add_argument("--project", default=PROJECT_DEFAULT, help="W&B entity/project")
    ing.add_argument("--base-url", default=BASE_URL_DEFAULT, help="W&B server URL")
    ing.add_argument(
        "--env-file",
        type=Path,
        default=ENV_FILE_DEFAULT,
        help="file holding WANDB_API_KEY (its value is never shown)",
    )
    ing.add_argument(
        "--settle-minutes",
        type=_settle_minutes,
        default=SETTLE_MINUTES_DEFAULT,
        help="leave out runs created in the last N minutes, which the W&B server cannot serve "
        f"yet (HTTP 500); a later ingest picks them up. 0 lists every run "
        f"(default {SETTLE_MINUTES_DEFAULT})",
    )

    ana = sub.add_parser("analyse", help="compute the result tables")
    add_db(ana)
    add_state_dir(ana)

    dash = sub.add_parser("dashboard", help="write the dashboard dataset files")
    add_db(dash)
    dash.add_argument(
        "--out", type=Path, default=DATASETS_DIR_DEFAULT, help="output directory"
    )
    dash.add_argument(
        "--project",
        default=PROJECT_DEFAULT,
        help="W&B entity/project the run links use",
    )

    site = sub.add_parser(
        "site",
        help="write the dashboard as a static website (no claude.ai account needed)",
    )
    add_db(site)
    site.add_argument(
        "--out", type=Path, default=SITE_DIR_DEFAULT, help="output directory"
    )

    rep = sub.add_parser("report-tables", help="fill the table markers of a report")
    add_db(rep)
    rep.add_argument(
        "--report", type=Path, required=True, help="markdown file with table markers"
    )
    return p


def _require_db(db: Path) -> None:
    if not db.is_file():
        raise FileNotFoundError(
            f"no database at {db}: run `sweep-results ingest` first"
        )


def _state_dir(given: Path | None, group: str) -> Path | None:
    """The state dir for `group`: `given`, else the default when it exists. Raises ValueError
    when the dir does not name its sweep, or when a given dir holds another sweep. The default
    holding another sweep is skipped with a warning: it is only a guess, and applying another
    sweep's statuses would silently relabel this one's runs."""
    path = given if given is not None else STATE_DIR_DEFAULT
    if given is None and not path.is_dir():
        return None
    held = state_sweep_id(path)
    if held == group:
        return path
    if given is not None:
        raise ValueError(
            f"{path} holds sweep {held}, not {group}: pass the state dir of {group}"
        )
    _log.warning(
        "%s holds sweep %s, not %s: skipped, statuses stay inferred from W&B",
        path,
        held,
        group,
    )
    return None


def _refuse_other_group(db: Path, group: str) -> None:
    """Raise ValueError when `db` already holds another group's runs: one database is one
    sweep, and the --db default is the first sweep's."""
    if not db.exists():
        return
    with closing(connect(db)) as conn:
        snapshot = read_snapshot(conn)
    if snapshot is not None and snapshot["group"] != group:
        raise ValueError(
            f"{db} holds group {snapshot['group']}, not {group}: pass --db "
            f"results/{group}.sqlite (one database per sweep)"
        )


def _ingest(args: argparse.Namespace) -> int:
    if args.db is None:
        args.db = Path("results") / f"{args.group}.sqlite"
    _refuse_other_group(args.db, args.group)  # before W&B is asked anything
    state_dir = _state_dir(args.state_dir, args.group)  # likewise
    wandb_api_key = load_secret(args.env_file, "WANDB_API_KEY")
    client = _make_client(wandb_api_key, args.base_url)
    args.db.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(args.db)) as conn:
        try:
            summary = ingest(
                conn,
                client,
                project=args.project,
                group=args.group,
                now=lambda: datetime.now(UTC).isoformat(timespec="seconds"),
                created_before=_created_before(args.settle_minutes, datetime.now(UTC)),
            )
        except TRANSIENT_ERRORS as e:
            # After the retries. One line, and the key scrubbed here too: the client scrubs
            # what it raises, but this is the last place the key is known.
            text = " ".join(str(e).replace(wandb_api_key, "***").split())
            raise WandbUnreachable(
                f"W&B could not be reached ({type(e).__name__}: {text}); "
                "nothing after the failed request was read, run the ingest again"
            ) from None
        _log.info("ingest: %s", summary)
        if state_dir is None:
            _log.info("no state dir: arm and run statuses stay inferred from W&B")
        else:
            applied = apply_state(conn, load_state(state_dir))
            _log.info(
                "state applied from %s: runs_updated=%d arms_written=%d "
                "state_runs_without_wandb_run=%d wandb_runs_without_state_result=%d "
                "duplicate_result_lines=%d",
                state_dir,
                applied.runs_updated,
                applied.arms_written,
                applied.state_runs_without_wandb_run,
                applied.wandb_runs_without_state_result,
                applied.duplicate_result_lines,
            )
            if applied.wandb_runs_without_state_result:
                _log.warning(
                    "%d sweep runs have no result in the state files and keep their "
                    "inferred status",
                    applied.wandb_runs_without_state_result,
                )
    return 0


def _analyse(args: argparse.Namespace) -> int:
    _require_db(args.db)
    with closing(connect(args.db)) as conn:
        report = None
        snapshot = read_snapshot(conn)
        if snapshot is None:
            raise ValueError(
                f"{args.db} has no snapshot: run `sweep-results ingest` first"
            )
        state_dir = _state_dir(args.state_dir, snapshot["group"])
        if state_dir is not None:
            if not snapshot["statuses_authoritative"]:
                # The sweep's report ranks live arms on the state's statuses: an analysis
                # on inferred statuses is not comparable with it, and must not stand in
                # for the one the state files would give.
                raise ValueError(
                    "state files found but not applied: run `sweep-results ingest` "
                    f"first (state dir {state_dir})"
                )
            report = load_state(state_dir).report
        names = analyse(conn, report=report)
        _log.info("analysed: %d result tables", len(names))
        tables = read_result_tables(conn)
    print(_duplicate_line(tables["duplicate_training"]))
    (meta,) = tables[ANALYSIS_META]
    header = _CROSS_CHECK_HEADERS.get(meta["cross_check"])
    if header is None:
        return 0
    print(f"res_cross_check: {header}")
    for row in tables["cross_check"]:
        print(f"  {row['problem']}")
    return 1


# What `analyse` prints for each cross-check status that blocks publishing.
_CROSS_CHECK_HEADERS: Final = {
    CROSS_CHECK_MISMATCH: "the sweep's own report disagrees with the analysis:",
    CROSS_CHECK_NOT_COMPARABLE: (
        "the sweep's own report cannot be compared with this analysis:"
    ),
    CROSS_CHECK_NOTHING_COMPARED: (
        "no arm was compared: the sweep's own report and the leaderboards share no arm, "
        "so the report confirms nothing."
    ),
}


def _duplicate_line(rows: Sequence[Mapping[str, Any]]) -> str:
    """The duplicate-training count (spec 5.8), with the runs whose fingerprint is unknown, so
    a sweep that logged none never reads as one without duplicates."""
    n_classes = sum(r["status"] == DUPLICATE for r in rows)
    unknown = [r for r in rows if r["status"] == FINGERPRINT_UNKNOWN]
    line = f"res_duplicate_training: {n_classes} duplicate classes"
    if unknown:
        n_runs = sum(r["n_unknown"] for r in unknown)
        line += (
            f"; fingerprint unknown for {n_runs} ok runs in {len(unknown)} (group, round)s, "
            "where duplicates cannot be ruled out"
        )
    return line


def _dashboard(args: argparse.Namespace) -> int:
    _require_db(args.db)
    with closing(connect(args.db)) as conn:
        files = export_datasets(conn, args.out, wandb_project=args.project)
    urls = {f.id: _PLACEHOLDER.format(id=f.id) for f in files}
    batch = store_batch(
        files, urls, updated_at=datetime.now(UTC).isoformat(timespec="seconds")
    )
    (args.out / STORE_BATCH_FILE).write_text(json.dumps(batch), encoding="utf-8")
    for f in files:
        print(f"{f.id}: {f.n_rows} rows, {f.path.stat().st_size} bytes")
    return 0


def _site(args: argparse.Namespace) -> int:
    _require_db(args.db)
    with closing(connect(args.db)) as conn:
        written = write_site(conn, args.out)
    print(
        f"wrote {len(written)} files to {args.out}; open {args.out / 'index.html'} through a web server"
    )
    return 0


def _report_tables(args: argparse.Namespace) -> int:
    _require_db(args.db)
    text = args.report.read_text(encoding="utf-8")
    count = len(marker_names(text))
    if count == 0:
        raise ValueError(f"no table markers in {args.report}")
    with closing(connect(args.db)) as conn:
        results = read_result_tables(conn)
        require_current(results, read_snapshot(conn))
    tables = {name: build(results) for name, build in REPORT_TABLES.items()}
    args.report.write_text(fill_markers(text, tables), encoding="utf-8")
    print(f"filled {count} table marker{'s' if count != 1 else ''} in {args.report}")
    return 0


_COMMANDS: Final = {
    "ingest": _ingest,
    "analyse": _analyse,
    "dashboard": _dashboard,
    "site": _site,
    "report-tables": _report_tables,
}


def main(argv: Sequence[str] | None = None) -> int:
    """`sweep-results`. Exit 0 on success; 1 for a failed run: a missing .env or key, W&B
    unreachable after the retries, state files present but not applied, bad state or database, a missing result table, result tables that were not computed from the
    current snapshot, or an analysis that disagrees with the sweep's own report."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parser().parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except (
        ValueError,
        StoreError,
        FileNotFoundError,
        MissingSecret,
        WandbUnreachable,
    ) as e:
        print(f"sweep-results {args.command}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
