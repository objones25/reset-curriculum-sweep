import copy
import json
import logging
from collections.abc import Iterable, Mapping
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fixtures.payloads import (
    as_first_sweep,
    final_round_payload,
    int_valued_kw_payload,
    rung0_payload,
    rung0_payload_with_history,
    sweep_summary_payload,
    tuning_payload,
)

from resetsweep.launch import env_file
from resetsweep.results import cli
from resetsweep.results.dashboard.datasets import DATASET_IDS
from resetsweep.results.report_tables import REPORT_TABLES
from resetsweep.results.store import connect, read_result_tables

SENTINEL = "sentinel-key-9f3a1c"
GROUP = "sweep-20261126-044842"
PROJECT = "objones25/reset-curriculum-sweep"
_HISTORY = rung0_payload_with_history()["history"]


def _payloads() -> list[dict[str, Any]]:
    # The first sweep's summary keys (schema v1): the dashboard refuses schema v2.
    return [
        as_first_sweep(rung0_payload()),
        as_first_sweep(int_valued_kw_payload()),
        as_first_sweep(final_round_payload()),
        as_first_sweep(tuning_payload()),
        sweep_summary_payload(),
    ]


class FakeClient:
    make_payloads = staticmethod(_payloads)

    def __init__(self) -> None:
        self.payloads = self.make_payloads()
        self.cutoffs: list[str | None] = []

    def list_runs(
        self, project: str, group: str, *, created_before: str | None = None
    ) -> Iterable[Mapping[str, Any]]:
        assert (project, group) == (PROJECT, GROUP)
        self.cutoffs.append(created_before)
        return copy.deepcopy(self.payloads)

    def history(self, project: str, wandb_id: str) -> list[dict[str, Any]]:
        return copy.deepcopy(_HISTORY)


@pytest.fixture
def clients() -> list[FakeClient]:
    return []


@pytest.fixture(autouse=True)
def fakes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clients: list[FakeClient]
) -> list[tuple[str, str]]:
    made: list[tuple[str, str]] = []

    def make_client(api_key: str, base_url: str) -> FakeClient:
        made.append((api_key, base_url))
        client = FakeClient()
        clients.append(client)
        return client

    def wandb_key_only(path: Path, name: str) -> str:
        assert name == "WANDB_API_KEY"  # ingest asks for no other secret
        return SENTINEL

    monkeypatch.setattr(cli, "load_secret", wandb_key_only)
    monkeypatch.setattr(cli, "_make_client", make_client)
    monkeypatch.chdir(tmp_path)  # no results/state here
    return made


def test_cli_ingest_uses_load_secrets_and_never_prints_key(
    tmp_path: Path,
    fakes: list[tuple[str, str]],
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    db = tmp_path / "s.sqlite"
    assert cli.main(["ingest", "--group", GROUP, "--db", str(db)]) == 0
    assert fakes == [(SENTINEL, "https://api.forge.coreweave.com")]
    out = capsys.readouterr()
    assert SENTINEL not in out.out + out.err + caplog.text
    assert "listed" in caplog.text
    assert connect(db).execute("SELECT COUNT(*) FROM runs").fetchone()[0] > 0


def test_cli_ingest_leaves_out_runs_created_in_the_last_30_minutes(
    tmp_path: Path, clients: list[FakeClient]
) -> None:
    # The W&B server answers HTTP 500 for runs it created minutes ago, and a live sweep keeps
    # creating them; a later ingest picks them up.
    before = datetime.now(UTC)
    assert (
        cli.main(["ingest", "--group", GROUP, "--db", str(tmp_path / "s.sqlite")]) == 0
    )
    after = datetime.now(UTC)
    (cutoff,) = clients[0].cutoffs
    assert cutoff is not None
    at = datetime.strptime(cutoff, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=UTC)
    settle = timedelta(minutes=30)
    assert before - settle - timedelta(seconds=1) <= at <= after - settle


def test_cli_ingest_settle_minutes_zero_lists_every_run(
    tmp_path: Path, clients: list[FakeClient]
) -> None:
    args = ["ingest", "--group", GROUP, "--db", str(tmp_path / "s.sqlite")]
    assert cli.main([*args, "--settle-minutes", "0"]) == 0
    assert clients[0].cutoffs == [None]


def test_cli_ingest_refuses_negative_settle_minutes(
    tmp_path: Path, fakes: list[tuple[str, str]], capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["ingest", "--group", GROUP, "--db", str(tmp_path / "s.sqlite")]
    with pytest.raises(SystemExit) as exc:
        cli.main([*args, "--settle-minutes", "-1"])
    assert exc.value.code == 2
    assert "--settle-minutes must be >= 0" in capsys.readouterr().err
    assert fakes == []  # W&B was not asked


def test_cli_ingest_requires_the_group(
    tmp_path: Path, fakes: list[tuple[str, str]], capsys: pytest.CaptureFixture[str]
) -> None:
    # No default: a default group was the first sweep's, read again without a word.
    with pytest.raises(SystemExit) as exc:
        cli.main(["ingest", "--db", str(tmp_path / "s.sqlite")])
    assert exc.value.code == 2
    assert "--group" in capsys.readouterr().err
    assert fakes == []  # W&B was not asked


def test_cli_ingest_refuses_a_database_of_another_group(
    tmp_path: Path, fakes: list[tuple[str, str]], capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "s.sqlite"
    assert cli.main(["ingest", "--group", GROUP, "--db", str(db)]) == 0
    capsys.readouterr()

    code = cli.main(["ingest", "--group", "sweep-20261201-000000", "--db", str(db)])

    assert code == 1
    err = capsys.readouterr().err
    assert GROUP in err and "sweep-20261201-000000" in err and "--db" in err
    assert len(fakes) == 1  # W&B was not asked for the other group


def test_cli_missing_env_file_exits_1_naming_the_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def boom(path: Path, name: str) -> str:
        raise FileNotFoundError(f"no .env file at {path}")

    monkeypatch.setattr(cli, "load_secret", boom)
    assert (
        cli.main(["ingest", "--group", GROUP, "--db", str(tmp_path / "s.sqlite")]) == 1
    )
    assert "no .env file at" in capsys.readouterr().err


def test_cli_analyse_without_ingest_exits_1(tmp_path: Path) -> None:
    assert cli.main(["analyse", "--db", str(tmp_path / "empty.sqlite")]) == 1


def test_cli_end_to_end_on_fixture(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db, out = tmp_path / "s.sqlite", tmp_path / "datasets"
    report = tmp_path / "report.md"
    report.write_text(
        "# R\n<!-- table:headline -->\nstale\n<!-- /table -->\n<!-- table:cost -->\n<!-- /table -->\n",
        encoding="utf-8",
    )
    assert cli.main(["ingest", "--group", GROUP, "--db", str(db)]) == 0
    assert cli.main(["analyse", "--db", str(db)]) == 0
    assert "overall" in read_result_tables(connect(db))
    capsys.readouterr()
    assert cli.main(["dashboard", "--db", str(db), "--out", str(out)]) == 0
    listing = capsys.readouterr().out
    for dataset_id in DATASET_IDS:
        assert (out / f"{dataset_id}.json").is_file()
        assert dataset_id in listing
    batch = json.loads((out / "store_batch.json").read_text(encoding="utf-8"))
    assert any("/_blob/<upload:snapshot>" in json.dumps(w) for w in batch)
    assert cli.main(["report-tables", "--db", str(db), "--report", str(report)]) == 0
    text = report.read_text(encoding="utf-8")
    assert "stale" not in text and "Table: " in text


def test_cli_analyse_prints_the_duplicate_training_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # First-sweep runs: their summaries hold no `train_fingerprint` (schema v1).
    monkeypatch.setattr(
        FakeClient,
        "make_payloads",
        staticmethod(lambda: [as_first_sweep(p) for p in _payloads()]),
    )
    db = tmp_path / "s.sqlite"
    assert cli.main(["ingest", "--group", GROUP, "--db", str(db)]) == 0
    capsys.readouterr()
    assert cli.main(["analyse", "--db", str(db)]) == 0
    out = capsys.readouterr().out
    # The fake histories log no PPO losses, so every fingerprint is unknown.
    assert "res_duplicate_training: 0 duplicate classes" in out
    assert "fingerprint unknown for " in out and " ok runs" in out


# A format-2 report (`sweep.report.build_report`) with no group: every leaderboard group of
# the ingested runs is a mismatch.
_EMPTY_REPORT: dict[str, Any] = {
    "report_format": 2,
    "error": None,
    "seed_policy": "all_ok_seeds",
    "final_rung": 2,
    "groups": [],
}


def _analyse_with_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, report: dict[str, Any]
) -> int:
    from resetsweep.results.state_source import SweepState

    db = tmp_path / "s.sqlite"
    assert cli.main(["ingest", "--group", GROUP, "--db", str(db)]) == 0
    _mark_authoritative(
        db
    )  # a report is only checked against an authoritative analysis
    state = SweepState(
        rung_budgets=(),
        arm_status={},
        run_status={},
        code_commit=None,
        report=report,
        arm_label={},
    )
    monkeypatch.setattr(cli, "load_state", lambda d: state)
    (tmp_path / "st").mkdir()
    (tmp_path / "st" / "sweep_id.txt").write_text(GROUP + "\n", encoding="utf-8")
    return cli.main(["analyse", "--db", str(db), "--state-dir", str(tmp_path / "st")])


def test_cli_analyse_exits_1_and_prints_a_cross_check_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _analyse_with_report(tmp_path, monkeypatch, _EMPTY_REPORT) == 1
    out = capsys.readouterr().out
    assert "res_cross_check: the sweep's own report disagrees with the analysis:" in out
    assert "is in the leaderboard but not in the report" in out


def test_cli_analyse_says_a_format_1_report_is_not_comparable_not_a_disagreement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report: dict[str, Any] = {"rank_rung": 2, "groups": []}
    assert _analyse_with_report(tmp_path, monkeypatch, report) == 1
    out = capsys.readouterr().out
    assert (
        "res_cross_check: the sweep's own report cannot be compared with this analysis:\n"
        "  not comparable: the report has no seed_policy (written before 2026-11-28)\n"
    ) in out
    assert "disagrees" not in out


def _mark_authoritative(db: Path) -> None:
    """What applying a state that knows every W&B run leaves in the database."""
    with closing(connect(db)) as conn:
        conn.execute(
            "INSERT INTO state_arms (arm_id, arm_label, status, rung) "
            "SELECT arm_id, arm_label, 'final', (SELECT MAX(round) FROM runs AS r "
            "WHERE r.arm_label = runs.arm_label) FROM runs WHERE kind = 'sweep' "
            "GROUP BY arm_id"
        )
        conn.execute("UPDATE snapshot SET statuses_authoritative = 1")
        conn.commit()


# --- fix round 1 ------------------------------------------------------------------------------


def _write_state(d: Path, *, sweep_id: str | None = GROUP) -> Path:
    """A real scheduler state (Task 4's fixtures) on the fixture sweep's ladder, with the
    `sweep_id.txt` the sweep writes (none when `sweep_id` is None)."""
    from fixtures.payloads import LADDER
    from test_state_source import ARMS, _arm_id, _result  # pyright: ignore[reportPrivateUsage]

    from resetsweep.sweep.scheduler import Scheduler, SchedulerConfig

    d.mkdir(parents=True)
    s = Scheduler(
        arms=ARMS,
        config=SchedulerConfig(rung_budgets=LADDER, tie_seed=7),
        state_dir=d,
        arm_id_of=_arm_id,
    )
    for i, job in enumerate(s.next_jobs(100)):
        s.report(_result(job, auc=0.1 * i))
    s.save()
    meta = {"version": 1, "mode": "full", "arms_sha256": "x", "repo_ref": "abc1234"}
    (d / "sweep_meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    if sweep_id is not None:
        (d / "sweep_id.txt").write_text(sweep_id + "\n", encoding="utf-8")
    return d


# --- the state dir must belong to the group ----------------------------------------------------

OTHER_SWEEP = "sweep-20261130-130800"


def test_ingest_skips_a_default_state_dir_of_another_sweep(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    db = tmp_path / "s.sqlite"
    _write_state(tmp_path / "results" / "state", sweep_id=OTHER_SWEEP)
    assert cli.main(["ingest", "--group", GROUP, "--db", str(db)]) == 0
    assert not _authoritative_flag(db)  # the other sweep's statuses were not applied
    assert any(
        r.levelno == logging.WARNING
        and OTHER_SWEEP in r.getMessage()
        and GROUP in r.getMessage()
        for r in caplog.records
    )


def test_ingest_refuses_a_given_state_dir_of_another_sweep(
    tmp_path: Path, fakes: list[tuple[str, str]], capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "s.sqlite"
    state = _write_state(tmp_path / "st", sweep_id=OTHER_SWEEP)
    argv = ["ingest", "--group", GROUP, "--db", str(db), "--state-dir", str(state)]
    assert cli.main(argv) == 1
    err = capsys.readouterr().err
    assert f"{state} holds sweep {OTHER_SWEEP}, not {GROUP}" in err
    assert fakes == []  # refused before W&B was asked anything
    assert not db.exists()


@pytest.mark.parametrize("given", [True, False])
def test_ingest_refuses_a_state_dir_that_names_no_sweep(
    given: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "s.sqlite"
    state = _write_state(tmp_path / ("st" if given else "results/state"), sweep_id=None)
    argv = ["ingest", "--group", GROUP, "--db", str(db)]
    if given:
        argv += ["--state-dir", str(state)]
    assert cli.main(argv) == 1
    assert "sweep_id.txt" in capsys.readouterr().err


def test_analyse_skips_a_default_state_dir_of_another_sweep(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db = tmp_path / "s.sqlite"
    assert cli.main(["ingest", "--group", GROUP, "--db", str(db)]) == 0
    _write_state(tmp_path / "results" / "state", sweep_id=OTHER_SWEEP)
    caplog.set_level(logging.WARNING)
    assert cli.main(["analyse", "--db", str(db)]) == 0
    assert any(OTHER_SWEEP in r.getMessage() for r in caplog.records)


def test_analyse_refuses_a_given_state_dir_of_another_sweep(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "s.sqlite"
    assert cli.main(["ingest", "--group", GROUP, "--db", str(db)]) == 0
    state = _write_state(tmp_path / "st", sweep_id=OTHER_SWEEP)
    capsys.readouterr()
    assert cli.main(["analyse", "--db", str(db), "--state-dir", str(state)]) == 1
    assert f"holds sweep {OTHER_SWEEP}, not {GROUP}" in capsys.readouterr().err
    with closing(connect(db)) as conn:
        assert read_result_tables(conn) == {}


def _authoritative_flag(db: Path) -> bool:
    from resetsweep.results.store import read_snapshot

    with closing(connect(db)) as conn:
        snap = read_snapshot(conn)
    assert snap is not None
    return bool(snap["statuses_authoritative"])


def test_cli_ingest_applies_the_state_dir_and_logs_counts_only(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    db, state = tmp_path / "s.sqlite", _write_state(tmp_path / "elsewhere")
    assert (
        cli.main(
            ["ingest", "--group", GROUP, "--db", str(db), "--state-dir", str(state)]
        )
        == 0
    )
    assert _authoritative_flag(db)
    assert "runs_updated=" in caplog.text
    assert "examples" not in caplog.text
    # The fixture's W&B runs are not the state's: every one is reported as unmatched.
    assert "wandb_runs_without_state_result=3" in caplog.text
    assert any(
        r.levelno == logging.WARNING and "keep their inferred status" in r.getMessage()
        for r in caplog.records
    )
    assert (
        cli.main(["ingest", "--group", GROUP, "--db", str(db)]) == 0
    )  # no results/state/ here
    assert not _authoritative_flag(db)


def test_cli_ingest_picks_up_results_state_by_default(tmp_path: Path) -> None:
    db = tmp_path / "s.sqlite"
    _write_state(tmp_path / "results" / "state")
    assert cli.main(["ingest", "--group", GROUP, "--db", str(db)]) == 0
    assert _authoritative_flag(db)


@pytest.mark.parametrize("command", ["analyse", "dashboard", "report-tables"])
def test_read_commands_need_an_existing_database(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for db in (tmp_path / "missing_dir" / "s.sqlite", tmp_path / "s.sqlite"):
        argv = [command, "--db", str(db)]
        if command == "report-tables":
            (tmp_path / "r.md").write_text("x", encoding="utf-8")
            argv += ["--report", str(tmp_path / "r.md")]
        assert cli.main(argv) == 1
        err = capsys.readouterr().err
        assert f"no database at {db}" in err and "sweep-results ingest" in err
        assert "Traceback" not in err
        assert not db.exists()
    assert not (tmp_path / "missing_dir").exists()


def test_report_tables_reports_the_markers_it_filled_and_errors_on_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "s.sqlite"
    assert cli.main(["ingest", "--group", GROUP, "--db", str(db)]) == 0
    assert cli.main(["analyse", "--db", str(db)]) == 0
    report = tmp_path / "r.md"
    report.write_text("<!-- table:overall -->\n<!-- /table -->\n", encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["report-tables", "--db", str(db), "--report", str(report)]) == 0
    assert "filled 1 table marker" in capsys.readouterr().out
    report.write_text("no markers here\n", encoding="utf-8")
    assert cli.main(["report-tables", "--db", str(db), "--report", str(report)]) == 1
    assert "no table markers" in capsys.readouterr().err
    assert report.read_text(encoding="utf-8") == "no markers here\n"


# --- final-review fix wave, theme A -------------------------------------------------------------


def _report_file(tmp_path: Path) -> Path:
    report = tmp_path / "r.md"
    report.write_text(
        "<!-- table:headline -->\nold\n<!-- /table -->\n", encoding="utf-8"
    )
    return report


def _read_commands(db: Path, tmp_path: Path) -> dict[str, list[str]]:
    return {
        "dashboard": ["dashboard", "--db", str(db), "--out", str(tmp_path / "ds")],
        "report-tables": [
            "report-tables",
            "--db",
            str(db),
            "--report",
            str(_report_file(tmp_path)),
        ],
    }


@pytest.mark.parametrize("command", ["dashboard", "report-tables"])
def test_ingest_then_a_read_command_without_analyse_refuses(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "s.sqlite"
    assert cli.main(["ingest", "--group", GROUP, "--db", str(db)]) == 0
    capsys.readouterr()
    assert cli.main(_read_commands(db, tmp_path)[command]) == 1
    err = capsys.readouterr().err
    assert "res_analysis_meta is missing" in err
    assert "run `sweep-results analyse`" in err
    assert "Traceback" not in err
    assert "old" in (tmp_path / "r.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("command", ["dashboard", "report-tables"])
@pytest.mark.parametrize(
    "change",
    [
        "taken_at = '2026-12-01T00:00:00+00:00'",
        "sweep_finished = 1 - sweep_finished",
        "code_commit = 'another'",
    ],
)
def test_read_commands_refuse_tables_of_an_earlier_snapshot(
    command: str, change: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "s.sqlite"
    assert cli.main(["ingest", "--group", GROUP, "--db", str(db)]) == 0
    assert cli.main(["analyse", "--db", str(db)]) == 0
    with closing(connect(db)) as conn:  # what a later ingest does to the snapshot
        conn.execute(f"UPDATE snapshot SET {change}")  # test constants
        conn.commit()
    capsys.readouterr()
    assert cli.main(_read_commands(db, tmp_path)[command]) == 1
    err = capsys.readouterr().err
    assert "tables are stale: run `sweep-results analyse`" in err
    assert not (tmp_path / "ds").exists()
    assert "old" in (tmp_path / "r.md").read_text(encoding="utf-8")
    assert cli.main(["analyse", "--db", str(db)]) == 0
    assert cli.main(_read_commands(db, tmp_path)[command]) == 0


@pytest.mark.parametrize("command", ["dashboard", "report-tables"])
def test_a_cross_check_mismatch_blocks_the_read_commands(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from resetsweep.results.questions import analyse

    db = tmp_path / "s.sqlite"
    assert cli.main(["ingest", "--group", GROUP, "--db", str(db)]) == 0
    with closing(connect(db)) as conn:  # an analysis the sweep's own report contradicts
        analyse(conn, report=_EMPTY_REPORT)
        n = len(read_result_tables(conn)["cross_check"])
    assert n >= 1
    capsys.readouterr()
    assert cli.main(_read_commands(db, tmp_path)[command]) == 1
    err = capsys.readouterr().err
    assert (
        f"the analysis disagrees with the sweep's own report: {n} mismatch" in err
        and "see res_cross_check" in err
    )
    assert not (tmp_path / "ds").exists()
    assert "old" in (tmp_path / "r.md").read_text(encoding="utf-8")


def test_report_table_captions_say_which_snapshot_they_come_from(
    tmp_path: Path,
) -> None:
    db = tmp_path / "s.sqlite"
    assert cli.main(["ingest", "--group", GROUP, "--db", str(db)]) == 0
    assert cli.main(["analyse", "--db", str(db)]) == 0
    report = tmp_path / "r.md"
    report.write_text(
        "".join(f"<!-- table:{n} -->\n<!-- /table -->\n" for n in REPORT_TABLES),
        encoding="utf-8",
    )
    assert cli.main(["report-tables", "--db", str(db), "--report", str(report)]) == 0
    with closing(connect(db)) as conn:
        from resetsweep.results.store import read_snapshot

        snap = read_snapshot(conn)
    assert snap is not None
    captions = [
        line
        for line in report.read_text(encoding="utf-8").splitlines()
        if line.startswith("Table: ")
    ]
    assert len(captions) == len(REPORT_TABLES)
    for caption in captions:
        assert f"Snapshot {snap['taken_at']}" in caption
        assert "commit 827bf3e79a45faae0716135d93482f817b963e83" in caption
        assert "sweep finished: no" in caption
        assert "statuses: inferred" in caption
        assert "matches the sweep's own report: not checked" in caption


# --- final-review fix wave, theme D -------------------------------------------------------------


def test_analyse_refuses_state_files_that_were_not_applied(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db, state_dir = tmp_path / "s.sqlite", _write_state(tmp_path / "st")
    (state_dir / "report.json").write_text(
        json.dumps({"rank_rung": 2, "groups": []}), encoding="utf-8"
    )
    assert (
        cli.main(["ingest", "--group", GROUP, "--db", str(db)]) == 0
    )  # no state dir: statuses inferred
    assert not _authoritative_flag(db)
    capsys.readouterr()
    assert cli.main(["analyse", "--db", str(db), "--state-dir", str(state_dir)]) == 1
    out = capsys.readouterr()
    assert (
        "state files found but not applied: run `sweep-results ingest` first" in out.err
    )
    assert "cross_check" not in out.out  # an inferred analysis is not cross-checked
    with closing(connect(db)) as conn:
        assert read_result_tables(conn) == {}
    # Without the state dir the inferred analysis runs as before.
    assert cli.main(["analyse", "--db", str(db)]) == 0


def test_analyse_refuses_the_default_state_dir_too(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "s.sqlite"
    assert cli.main(["ingest", "--group", GROUP, "--db", str(db)]) == 0
    _write_state(tmp_path / "results" / "state")  # copied in after the ingest
    assert cli.main(["analyse", "--db", str(db)]) == 1
    assert "state files found but not applied" in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["comm", "connection", "timeout"])
def test_a_wandb_outage_is_one_line_and_exit_1(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    import requests
    from wandb.errors import CommError

    errors: dict[str, Exception] = {
        "comm": CommError(f"HTTP 503 from the server\nkey {SENTINEL} rejected"),
        "connection": requests.exceptions.ConnectionError(f"refused ({SENTINEL})"),
        "timeout": TimeoutError(f"read timed out for {SENTINEL}"),
    }

    def down(*args: Any, **kwargs: Any) -> None:
        raise errors[kind]

    monkeypatch.setattr(cli, "ingest", down)
    caplog.set_level(logging.DEBUG)
    assert (
        cli.main(["ingest", "--group", GROUP, "--db", str(tmp_path / "s.sqlite")]) == 1
    )
    out = capsys.readouterr()
    assert out.out == ""
    assert len(out.err.strip().splitlines()) == 1
    assert out.err.startswith("sweep-results ingest: W&B could not be reached")
    assert type(errors[kind]).__name__ in out.err
    assert "Traceback" not in out.err
    assert SENTINEL not in out.err + caplog.text
    assert "***" in out.err


def test_an_error_that_is_not_an_outage_still_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise KeyError("a bug, not an outage")

    monkeypatch.setattr(cli, "ingest", broken)
    with pytest.raises(KeyError):
        cli.main(["ingest", "--group", GROUP, "--db", str(tmp_path / "s.sqlite")])


def test_requests_is_a_declared_pinned_dependency() -> None:
    """`wandb_source` imports requests itself, so the project must declare it."""
    import tomllib
    from importlib.metadata import version

    root = Path(cli.__file__).resolve().parents[3]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    declared = [
        d for d in project["project"]["dependencies"] if d.startswith("requests")
    ]
    assert declared == [f"requests=={version('requests')}"]


def test_ingest_needs_only_the_wandb_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fakes: list[tuple[str, str]]
) -> None:
    # Reading results needs no RunPod key; only the launcher does.
    monkeypatch.setattr(cli, "load_secret", env_file.load_secret)  # the real reader
    env = tmp_path / ".env"
    env.write_text(f"WANDB_API_KEY={SENTINEL}\n", encoding="utf-8")
    argv = ["ingest", "--group", GROUP, "--db", str(tmp_path / "s.sqlite")]
    assert cli.main([*argv, "--env-file", str(env)]) == 0
    assert fakes == [(SENTINEL, "https://api.forge.coreweave.com")]


def test_ingest_writes_to_the_groups_own_database_by_default(tmp_path: Path) -> None:
    # One database per sweep: results/<group>.sqlite (the fixture runs in tmp_path).
    assert cli.main(["ingest", "--group", GROUP]) == 0
    assert (tmp_path / "results" / f"{GROUP}.sqlite").is_file()


@pytest.mark.parametrize("command", ["analyse", "dashboard", "site", "report-tables"])
def test_read_commands_require_the_database_to_be_named(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # A default database once pointed at the invalid first sweep and was read without a word.
    argv = [command, *(["--report", "r.md"] if command == "report-tables" else [])]
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    assert "--db" in capsys.readouterr().err
