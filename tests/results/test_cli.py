import copy
import json
import logging
from collections.abc import Iterable, Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from fixtures.payloads import (
    final_round_payload,
    int_valued_kw_payload,
    rung0_payload,
    rung0_payload_with_history,
    sweep_summary_payload,
    tuning_payload,
)

from resetsweep.launch.env_file import Secrets
from resetsweep.results import cli
from resetsweep.results.dashboard.datasets import DATASET_IDS
from resetsweep.results.report_tables import REPORT_TABLES
from resetsweep.results.store import connect, read_result_tables

SENTINEL = "sentinel-key-9f3a1c"
GROUP = "sweep-20261126-044842"
PROJECT = "objones25/reset-curriculum-sweep"
_HISTORY = rung0_payload_with_history()["history"]


class FakeClient:
    def __init__(self) -> None:
        self.payloads = [
            rung0_payload(),
            int_valued_kw_payload(),
            final_round_payload(),
            tuning_payload(),
            sweep_summary_payload(),
        ]

    def list_runs(self, project: str, group: str) -> Iterable[Mapping[str, Any]]:
        assert (project, group) == (PROJECT, GROUP)
        return copy.deepcopy(self.payloads)

    def history(self, project: str, wandb_id: str) -> list[dict[str, Any]]:
        return copy.deepcopy(_HISTORY)


@pytest.fixture(autouse=True)
def fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[tuple[str, str]]:
    made: list[tuple[str, str]] = []

    def make_client(api_key: str, base_url: str) -> FakeClient:
        made.append((api_key, base_url))
        return FakeClient()

    monkeypatch.setattr(cli, "load_secrets", lambda path: Secrets("r", SENTINEL))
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
    assert cli.main(["ingest", "--db", str(db)]) == 0
    assert fakes == [(SENTINEL, "https://api.forge.coreweave.com")]
    out = capsys.readouterr()
    assert SENTINEL not in out.out + out.err + caplog.text
    assert "listed" in caplog.text
    assert connect(db).execute("SELECT COUNT(*) FROM runs").fetchone()[0] > 0


def test_cli_missing_env_file_exits_1_naming_the_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def boom(path: Path) -> Secrets:
        raise FileNotFoundError(f"no .env file at {path}")

    monkeypatch.setattr(cli, "load_secrets", boom)
    assert cli.main(["ingest", "--db", str(tmp_path / "s.sqlite")]) == 1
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
    assert cli.main(["ingest", "--db", str(db)]) == 0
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


def test_cli_analyse_exits_1_and_prints_a_cross_check_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from resetsweep.results.state_source import SweepState

    db = tmp_path / "s.sqlite"
    assert cli.main(["ingest", "--db", str(db)]) == 0
    state = SweepState(
        rung_budgets=(),
        arm_status={},
        run_status={},
        code_commit=None,
        report={"rank_rung": 2, "groups": []},
        arm_label={},
    )
    monkeypatch.setattr(cli, "load_state", lambda d: state)
    (tmp_path / "st").mkdir()
    code = cli.main(["analyse", "--db", str(db), "--state-dir", str(tmp_path / "st")])
    assert code == 1
    assert "cross_check" in capsys.readouterr().out


# --- fix round 1 ------------------------------------------------------------------------------


def _write_state(d: Path) -> Path:
    """A real scheduler state (Task 4's fixtures) on the fixture sweep's ladder."""
    from fixtures.payloads import LADDER
    from test_state_source import ARMS, _arm_id, _result  # pyright: ignore[reportPrivateUsage]

    from resetsweep.sweep.scheduler import Scheduler

    d.mkdir(parents=True)
    s = Scheduler(arms=ARMS, rung_budgets=LADDER, state_dir=d, arm_id_of=_arm_id)
    for i, job in enumerate(s.next_jobs(100)):
        s.report(_result(job, auc=0.1 * i))
    s.save()
    meta = {"version": 1, "mode": "full", "arms_sha256": "x", "repo_ref": "abc1234"}
    (d / "sweep_meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    return d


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
    assert cli.main(["ingest", "--db", str(db), "--state-dir", str(state)]) == 0
    assert _authoritative_flag(db)
    assert "runs_updated=" in caplog.text
    assert "examples" not in caplog.text
    assert cli.main(["ingest", "--db", str(db)]) == 0  # no results/state/ here
    assert not _authoritative_flag(db)


def test_cli_ingest_picks_up_results_state_by_default(tmp_path: Path) -> None:
    db = tmp_path / "s.sqlite"
    _write_state(tmp_path / "results" / "state")
    assert cli.main(["ingest", "--db", str(db)]) == 0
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
    assert cli.main(["ingest", "--db", str(db)]) == 0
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
    assert cli.main(["ingest", "--db", str(db)]) == 0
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
    assert cli.main(["ingest", "--db", str(db)]) == 0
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
    assert cli.main(["ingest", "--db", str(db)]) == 0
    with closing(connect(db)) as conn:  # an analysis the sweep's own report contradicts
        analyse(conn, report={"rank_rung": 2, "groups": []})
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
    assert cli.main(["ingest", "--db", str(db)]) == 0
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
