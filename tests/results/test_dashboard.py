"""Dashboard datasets and page files for the claude.ai Data type: the exported JSON files, the
store batch, and the static rules the page type sets for `index.html` and `app.js`."""

import dataclasses
import json
import math
import re
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fixtures.payloads import rung0_payload
from fixtures.runs import (
    HALF,
    SEP8_HIGH,
    SEP8_LOW,
    SEP_HIGH,
    SEP_LOW,
    arm_runs,
    make_run,
    one_row,
    state_of,
    uniform_runs,
    walk_runs,
)

from resetsweep.results import cli
from resetsweep.results.common import ROUND_NAMES, evidence_words
from resetsweep.results.dashboard import datasets as ds
from resetsweep.results.dashboard.datasets import (
    DATASET_BYTES_MAX,
    DATASET_IDS,
    FILE_BYTES_MAX,
    PAGE_FILES,
    DatasetFile,
    export_datasets,
    page_text,
    store_batch,
)
from resetsweep.results.glossary import load_glossary
from resetsweep.results.questions import analyse
from resetsweep.results.records import CurvePoint, RunRecord
from resetsweep.results.store import (
    connect,
    read_curves,
    replace_curve,
    replace_history,
    replace_progress,
    upsert_runs,
    write_snapshot,
)
from resetsweep.sweep.stats import bootstrap_ci, iqm

SECTION_IDS = (
    "summary",
    "task",
    "analysis",
    "cases",
    "tested",
    "algorithms",
    "data",
    "reference",
)
N_POINTS = 21


def _curve(run: RunRecord, n_points: int = N_POINTS) -> list[CurvePoint]:
    """A straight ramp from 0 to the run's final success over the budget."""
    assert run.step_budget is not None
    top = run.final_success or 0.0
    return [
        CurvePoint(
            wandb_id=run.wandb_id,
            env_steps=i * 1000 + (run.seed or 0),
            success=top * i / (n_points - 1),
            ret=None,
            reached=None,
        )
        for i in range(n_points)
    ]


def _small_runs() -> list[RunRecord]:
    return [
        *uniform_runs([0.2], round=0),
        *walk_runs("rnd", [0.6], round=0),
        *walk_runs("random", [0.5], round=0),
        *uniform_runs(SEP_LOW, round=1),
        *walk_runs("rnd", SEP_HIGH, round=1),
        *uniform_runs(SEP_LOW),
        *[
            make_run(
                "walk",
                "rnd",
                method_kw=HALF,
                seed=s,
                auc=a,
                wall_s=10.0,
                summary={"ppo/approx_kl": 0.01, "ppo/explained_var": "NaN"},
            )
            for s, a in enumerate(SEP_HIGH)
        ],
        make_run("walk", "rnd", method_kw=HALF, seed=3, status="not_ok"),
        *walk_runs("random", [0.4, 0.5, 0.6]),
        *uniform_runs(
            SEP_LOW, task_kw={"lanes": 5}
        ),  # a variant: task_variants has rows
        *walk_runs("rnd", SEP_HIGH, task_kw={"lanes": 5}),
        *uniform_runs(SEP_LOW, task="claw"),
        *walk_runs("rnd", SEP_HIGH, task="claw"),
        *arm_runs("uniform", None, SEP_LOW, task="maze_trap"),
        *arm_runs("uniform", None, SEP_LOW, task="maze_trap_twin"),
    ]


def _history(run: RunRecord) -> list[dict[str, Any]]:
    """A two-row history: the evaluation at step 0 and one update at the budget."""
    assert run.step_budget is not None
    return [
        {"_step": 0, "step": 0, "env_steps/total": 0.0, "eval/success": 0.0},
        {
            "_step": 1,
            "_runtime": 2.5,
            "step": run.step_budget,
            "env_steps/total": float(run.step_budget),
            "train/curriculum_return": 1.0,
            "ic/success": 0.5,
            "method/buffer_size": 64.0,
            "ppo/approx_kl": 0.01,
            "env_steps/train": float(run.step_budget),
            "perf/wall_s": 2.0,
            "perf/train_wall_s": 1.5,  # logged beside perf/wall_s since schema v6
            "eval/success": run.final_success or 0.0,
        },
    ]


def _database(
    path: Path,
    runs: list[RunRecord],
    *,
    authoritative: bool = False,
    finished: bool = False,
    histories: dict[str, list[dict[str, Any]]] | None = None,
    curves: dict[str, list[CurvePoint]] | None = None,
) -> sqlite3.Connection:
    """`histories` maps a run id to its stored history; without it every ok run gets
    `_history`. A run that is not a key of a given `histories` has no stored history.
    `curves` maps a run id to its eval curve; every other ok run gets `_curve`."""
    conn = connect(path)
    upsert_runs(conn, runs)
    for run in runs:
        if run.wandb_id in (curves or {}):
            replace_curve(conn, run.wandb_id, (curves or {})[run.wandb_id])
        elif run.status == "ok":
            replace_curve(conn, run.wandb_id, _curve(run))
        if histories is None and run.status == "ok":
            replace_history(conn, run.wandb_id, _history(run))
    for wandb_id, rows in (histories or {}).items():
        replace_history(conn, wandb_id, rows)
    write_snapshot(
        conn,
        group="g",
        taken_at="2026-11-27T10:00:00Z",
        sweep_finished=finished,
        statuses_authoritative=authoritative,
        code_commit="abc1234",
        counts={"sweep": len(runs)},
        sweep_run_states=[],
    )
    replace_progress(conn, [{"_step": 3, "spent_usd": 4.0, "calibration_usd": 1.0}])
    if authoritative:
        conn.executemany(
            "INSERT INTO state_arms (arm_id, arm_label, status, rung) VALUES (?, ?, ?, ?)",
            [(i, "", s, r) for i, (s, r) in state_of(runs).items()],
        )
        conn.commit()
    analyse(conn)
    return conn


@pytest.fixture
def exported(tmp_path: Path) -> tuple[list[DatasetFile], dict[str, dict[str, Any]]]:
    conn = _database(tmp_path / "s.sqlite", _small_runs())
    files = export_datasets(
        conn, tmp_path / "out", wandb_project="someone/reset-curriculum-sweep"
    )
    return files, {f.id: _load(f.path) for f in files}


def _no_constant(name: str) -> float:
    raise AssertionError(f"dataset file holds the non-JSON constant {name}")


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_no_constant)


def _meta(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {m["label"]: m for m in doc["meta"]}


# --- round names --------------------------------------------------------------------------------


def test_round_names_cover_every_round_in_reader_words():
    assert ROUND_NAMES == {0: "Round 1", 1: "Round 2", 2: "Final round"}


# --- store: curves ------------------------------------------------------------------------------


def test_read_curves_returns_each_runs_points_in_step_order(tmp_path: Path):
    conn = connect(tmp_path / "c.sqlite")
    run = make_run(seed=0, auc=0.5)
    upsert_runs(conn, [run])
    replace_curve(
        conn,
        run.wandb_id,
        [
            CurvePoint(run.wandb_id, 200, 0.5, None, None),
            CurvePoint(run.wandb_id, 100, 0.25, None, None),
        ],
    )
    assert read_curves(conn) == {run.wandb_id: [(100, 0.25), (200, 0.5)]}


# --- datasets -----------------------------------------------------------------------------------


def test_datasets_written_with_meta_and_no_nan(exported, tmp_path: Path):
    files, docs = exported
    assert [f.id for f in files] == list(DATASET_IDS)
    assert len(DATASET_IDS) == 35
    for f in files:
        assert f.path == tmp_path / "out" / f"{f.id}.json"
        assert f.title and f.description
        doc = docs[f.id]
        assert set(doc) == {"rows", "meta"}
        assert f.n_rows == len(doc["rows"])
        meta = _meta(doc)
        assert meta["Made by"]["value"].startswith("uv run sweep-results ")
        assert meta["Snapshot"]["value"] == "2026-11-27T10:00:00Z"
        assert meta["Commit"]["value"] == "abc1234"
        assert meta["Statuses"]["value"] == "inferred from W&B (provisional)"
        # The type drops a meta entry whose label or value is not text.
        for m in doc["meta"]:
            assert isinstance(m["label"], str) and isinstance(m["value"], str)
        ids = [row["row_id"] for row in doc["rows"]]
        assert len(set(ids)) == len(ids)
        assert all(re.fullmatch(r"r\d+", i) for i in ids)
        for row in doc["rows"]:  # flat: a list or dict is JSON text
            for value in row.values():
                assert value is None or isinstance(value, (str, int, float))
    # verdicts: the hand-written text is for the real sweep only, not this fixture's group
    assert all(docs[i]["rows"] for i in DATASET_IDS if i != "verdicts")
    assert docs["verdicts"]["rows"] == []


def test_statuses_meta_names_the_state_files_when_authoritative(tmp_path: Path):
    conn = _database(
        tmp_path / "a.sqlite", _small_runs(), authoritative=True, finished=True
    )
    files = export_datasets(conn, tmp_path / "out")
    doc = _load(files[0].path)
    assert _meta(doc)["Statuses"]["value"] == "authoritative (sweep state files)"
    board = _load(tmp_path / "out" / "leaderboard_r2.json")["rows"]
    best = one_row(board, arm="maze/walk[p_task=0.5]/rnd")
    assert (best["verdict"], best["claim"]) == ("not tested", False)
    suggestive = _load(tmp_path / "out" / "leaderboard_r1.json")["rows"]
    row = one_row(suggestive, arm="maze/walk[p_task=0.5]/rnd")
    # 3 paired seeds: no verdict at either round.
    assert (row["verdict"], row["claim"]) == ("not tested", False)


def test_a_finished_authoritative_verdict_is_a_claim_only_at_the_final_round(
    tmp_path: Path,
):
    runs = [
        *uniform_runs(SEP8_LOW, round=1),
        *walk_runs("rnd", SEP8_HIGH, round=1),
        *uniform_runs(SEP8_LOW),
        *walk_runs("rnd", SEP8_HIGH),
    ]
    conn = _database(tmp_path / "c.sqlite", runs, authoritative=True, finished=True)
    export_datasets(conn, tmp_path / "out")
    board = _load(tmp_path / "out" / "leaderboard_r2.json")["rows"]
    best = one_row(board, arm="maze/walk[p_task=0.5]/rnd")
    assert (best["verdict"], best["claim"]) == ("better", True)
    suggestive = _load(tmp_path / "out" / "leaderboard_r1.json")["rows"]
    row = one_row(suggestive, arm="maze/walk[p_task=0.5]/rnd")
    # Decided, but on the suggestive round (index 1): never a claim.
    assert (row["verdict"], row["claim"]) == ("better", False)


def test_dataset_meta_carries_function_source(exported):
    _, docs = exported
    code = _meta(docs["leaderboard_r2"])["Code"]
    assert "def leaderboards" in code["value"]
    assert (code["type"], code["lang"]) == ("code", "python")
    made = _meta(docs["leaderboard_r2"])["Made by"]["value"]
    assert made == (
        "uv run sweep-results analyse (resetsweep.results.analysis.leaderboards)"
    )
    assert "def overall" in _meta(docs["overall"])["Code"]["value"]
    assert "def contrasts" in _meta(docs["contrasts"])["Code"]["value"]
    assert "def cost" in _meta(docs["cost"])["Code"]["value"]
    assert "def _curve_rows" in _meta(docs["curves"])["Code"]["value"]
    # A dataset the export reshapes shows that step too.
    assert "def _board_rows" in _meta(docs["leaderboard_r2"])["Export step"]["value"]


def test_datasets_module_does_not_import_scipy():
    source = Path(ds.__file__).read_text(encoding="utf-8")
    assert "scipy" not in source


def test_export_needs_the_analysis_tables(tmp_path: Path):
    conn = connect(tmp_path / "raw.sqlite")
    with pytest.raises(ValueError, match="snapshot"):
        export_datasets(conn, tmp_path / "out")
    write_snapshot(
        conn,
        group="g",
        taken_at="t",
        sweep_finished=False,
        statuses_authoritative=False,
        code_commit="c",
        counts={},
        sweep_run_states=[],
    )
    with pytest.raises(ValueError, match="analyse"):
        export_datasets(conn, tmp_path / "out")


def test_rows_carry_reader_round_names_and_tasks(exported):
    _, docs = exported
    for name in ("arm_rounds", "leaderboard_r0", "leaderboard_r1", "leaderboard_r2"):
        for row in docs[name]["rows"]:
            assert row["round_name"] == ROUND_NAMES[row["round"]]
            assert row["task"] == row["group"].split("[")[0]
    assert {r["round_name"] for r in docs["runs"]["rows"]} == set(ROUND_NAMES.values())
    for row in docs["contrasts"]["rows"]:
        assert row["round_name"] == (
            None if row["round"] is None else ROUND_NAMES[row["round"]]
        )


def test_snapshot_dataset_counts_runs_and_carries_the_provisional_flags(exported):
    _, docs = exported
    (row,) = docs["snapshot"]["rows"]
    runs = _small_runs()
    assert row["taken_at"] == "2026-11-27T10:00:00Z"
    assert (row["sweep_finished"], row["statuses_authoritative"]) == (False, False)
    assert row["provisional"] is True
    assert row["runs_sweep"] == len(runs)
    assert row["runs_round_1"] == sum(r.round == 0 for r in runs)
    assert row["runs_final_round"] == sum(r.round == 2 for r in runs)
    assert row["runs_ok"] == sum(r.status == "ok" for r in runs)
    assert row["runs_not_ok"] == 1
    assert row["arms_final_round"] == 9
    assert row["task_groups"] == 5
    for round, slug in ((0, "round_1"), (1, "round_2"), (2, "final_round")):
        at = [r for r in runs if r.round == round]
        (budget,) = {r.step_budget for r in at}
        assert row[f"budget_{slug}"] == budget
        assert row[f"groups_{slug}"] == len({r.group_label for r in at})
    assert row["code_commit_short"] == row["code_commit"][:7]
    assert (row["spent_usd"], row["tuning_usd"], row["sweep_spend_usd"]) == (
        4.0,
        1.0,
        3.0,
    )


def test_runs_dataset_has_one_row_per_run_with_link_and_health(exported):
    _, docs = exported
    rows = docs["runs"]["rows"]
    assert len(rows) == len(_small_runs())
    row = one_row(rows, wandb_id="maze/walk[p_task=0.5]/rnd@r2s0")
    # The id is percent-encoded: nothing in it can add a path part or a query.
    assert row["wandb_url"] == (
        "https://forge.coreweave.com/wandb/someone/reset-curriculum-sweep/runs/"
        "maze%2Fwalk%5Bp_task%3D0.5%5D%2Frnd%40r2s0"
    )
    assert (row["arm"], row["status"], row["auc"]) == (
        "maze/walk[p_task=0.5]/rnd",
        "ok",
        0.7,
    )
    assert row["ppo_approx_kl"] == 0.01
    assert row["ppo_explained_var"] is None  # W&B's "NaN" text is not a number
    assert "config_json" not in row and "summary_json" not in row
    failed = one_row(rows, wandb_id="maze/walk[p_task=0.5]/rnd@r2s3")
    assert (failed["status"], failed["auc"]) == ("not_ok", None)


def test_runs_dataset_has_no_link_without_a_project(tmp_path: Path):
    conn = _database(tmp_path / "s.sqlite", _small_runs())
    export_datasets(conn, tmp_path / "out")
    rows = _load(tmp_path / "out" / "runs.json")["rows"]
    assert {r["wandb_url"] for r in rows} == {None}


@pytest.mark.parametrize(
    "project",
    ["reset-curriculum-sweep", "a/b/c", "a b/c", "a/b?x=1", "../a/b", "../b", "a/", ""],
)
def test_export_rejects_a_wandb_project_that_is_not_entity_slash_project(
    tmp_path: Path, project: str
):
    conn = _database(tmp_path / "s.sqlite", _small_runs())
    with pytest.raises(ValueError, match="entity/project"):
        export_datasets(conn, tmp_path / "out", wandb_project=project)


def test_score_effect_names_its_furthest_round(exported):
    _, docs = exported
    rows = docs["score_effect"]["rows"]
    assert rows
    for row in rows:
        assert row["furthest_round_name"] == ROUND_NAMES[row["furthest_round"]]


_BOOLEAN_COLUMNS = {
    "claim",
    "best_claim",
    "sweep_finished",
    "statuses_authoritative",
    "provisional",
    "on_leaderboard",
    "leader_same",
    "final_leader_ran_at_r0",
    "disagree",
}


def test_boolean_columns_are_json_booleans_never_0_or_1(tmp_path: Path):
    conn = _database(
        tmp_path / "a.sqlite", _small_runs(), authoritative=True, finished=True
    )
    files = export_datasets(conn, tmp_path / "out")
    seen: set[str] = set()
    for f in files:
        for row in _load(f.path)["rows"]:
            for column in _BOOLEAN_COLUMNS & set(row):
                assert row[column] is None or isinstance(row[column], bool), (
                    f.id,
                    column,
                    row[column],
                )
                seen.add(column)
    assert seen == _BOOLEAN_COLUMNS
    contrast = one_row(
        _load(tmp_path / "out" / "contrasts.json")["rows"],
        a_arm="maze/walk[p_task=0.5]/rnd",
    )
    assert (contrast["verdict"], contrast["claim"]) == ("better", True)
    dense = one_row(_load(tmp_path / "out" / "dense_check.json")["rows"], group="claw")
    assert (dense["verdict"], dense["claim"]) == ("doesn't hurt", True)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_an_exported_claim_reaches_the_page_as_a_finding(tmp_path: Path):
    """End to end: a contrast the analysis calls a claim is printed bare by the page's own
    `verdictText`, and the same contrast under inferred statuses is not."""
    script = Path(__file__).parent / "js" / "verdict_of.mjs"
    printed: dict[bool, str] = {}
    for authoritative in (True, False):
        out = tmp_path / f"out{int(authoritative)}"
        conn = _database(
            tmp_path / f"s{int(authoritative)}.sqlite",
            _small_runs(),
            authoritative=authoritative,
            finished=True,
        )
        export_datasets(conn, out)
        rows = _load(out / "contrasts.json")["rows"]
        row = one_row(rows, a_arm="maze/walk[p_task=0.5]/rnd")
        result = subprocess.run(
            ["node", str(script), str(out / "contrasts.json")],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        texts = {r["row_id"]: r["text"] for r in json.loads(result.stdout)}
        printed[authoritative] = texts[row["row_id"]]
    assert printed == {True: "better", False: "better (provisional)"}


def _marked_fields() -> list[tuple[str, str]]:
    """(source, field) of every mark in index.html: table headers and inline values."""
    marks: list[tuple[str, str]] = []
    for attrs, body in re.findall(
        r"<table\b([^>]*)>(.*?)</table>", INDEX, flags=re.DOTALL
    ):
        (table_source,) = re.findall(r'data-source="([^"]+)"', attrs)
        for th in re.findall(r"<th\b([^>]*)>", body):
            own = re.findall(r'data-source="([^"]+)"', th)
            (field,) = re.findall(r'data-field="([^"]+)"', th)
            marks.append((own[0] if own else table_source, field))
    outside = re.sub(r"<table\b.*?</table>", "", INDEX, flags=re.DOTALL)
    for tag in re.findall(r'<[a-z0-9]+\b[^>]*data-field="[^"]+"[^>]*>', outside):
        (source,) = re.findall(r'data-source="([^"]+)"', tag)
        (field,) = re.findall(r'data-field="([^"]+)"', tag)
        marks.append((source, field))
    return marks


def test_every_marked_field_is_a_column_of_its_dataset(exported):
    _, docs = exported
    columns = {i: set().union(*(row.keys() for row in docs[i]["rows"])) for i in docs}
    # `task_board` hands on leaderboard rows unchanged; the other calcs are checked against
    # what they return in tests/results/js/app.test.mjs.
    columns["task_board"] = columns["leaderboard_r2"]
    marks = _marked_fields()
    # The page dropped its empty tables on 2026-12-02 (owner): about 120 fields remain.
    assert len(marks) > 100
    checked = 0
    for source, field in marks:
        if source in _CALCS and source != "task_board":
            continue
        assert field in columns[source], f"{source} has no column {field}"
        checked += 1
    assert checked > 60


def test_arm_rounds_dataset_joins_the_leaderboard_of_its_round(exported):
    _, docs = exported
    rows = docs["arm_rounds"]["rows"]
    best = one_row(rows, arm="maze/walk[p_task=0.5]/rnd", round=2)
    board = one_row(docs["leaderboard_r2"]["rows"], arm="maze/walk[p_task=0.5]/rnd")
    assert best["normalised"] == board["normalised"] == 1.0
    assert best["verdict"] == board["verdict"] == "not tested"
    assert best["claim"] is False  # inferred statuses: provisional, never a finding
    assert best["rank"] == 1
    assert json.loads(best["aucs_ok"]) == SEP_HIGH
    assert (best["seeds_ok"], best["seeds_not_ok"]) == (3, 1)
    # The leaderboard rows carry what the task view prints beside the forest plot.
    assert board["iqm_final_success"] == best["iqm_final_success"]
    assert board["reached_share"] == best["reached_share"] == 1.0
    assert board["seeds_not_ok"] == 1


def test_curves_are_the_iqm_per_checkpoint_with_a_seed_0_bootstrap_band(exported):
    _, docs = exported
    rows = docs["curves"]["rows"]
    row = one_row(rows, arm="maze/walk[p_task=0.5]/rnd", round=2)
    assert row["n_seeds"] == 3 and row["round_name"] == "Final round"
    steps = json.loads(row["env_steps"])
    success = json.loads(row["iqm_success"])
    low, high = json.loads(row["ci_low"]), json.loads(row["ci_high"])
    assert len(steps) == len(success) == len(low) == len(high) == N_POINTS
    assert steps[1] == pytest.approx(1001.0)  # mean of 1000, 1001, 1002 (seeds 0-2)
    last = np.asarray(SEP_HIGH)  # every seed's final success is its AUC here
    assert success[-1] == pytest.approx(iqm(last), abs=1e-6)
    expected = bootstrap_ci(last, seed=0)
    assert (low[-1], high[-1]) == pytest.approx(expected, abs=1e-6)
    one_seed = one_row(rows, arm="maze/walk[p_task=0.5]/rnd", round=0)
    assert one_seed["n_seeds"] == 1
    assert one_seed["ci_low"] is None and one_seed["ci_high"] is None


def test_curves_use_only_the_checkpoints_every_ok_seed_has(tmp_path: Path):
    runs = uniform_runs([0.2, 0.4])
    conn = connect(tmp_path / "s.sqlite")
    upsert_runs(conn, runs)
    replace_curve(conn, runs[0].wandb_id, _curve(runs[0], 5))
    replace_curve(conn, runs[1].wandb_id, _curve(runs[1], 3))
    write_snapshot(
        conn,
        group="g",
        taken_at="t",
        sweep_finished=True,
        statuses_authoritative=False,
        code_commit="c",
        counts={},
        sweep_run_states=[],
    )
    analyse(conn)
    export_datasets(conn, tmp_path / "out")
    (row,) = _load(tmp_path / "out" / "curves.json")["rows"]
    assert len(json.loads(row["env_steps"])) == 3
    assert row["n_points_dropped"] == 2


def test_glossary_dataset_has_every_entry_the_page_shows(exported):
    _, docs = exported
    rows = docs["glossary"]["rows"]
    entries = load_glossary().entries
    assert [r["key"] for r in rows] == [k for k, e in entries.items() if e.on_page]
    # Report-only entries (verdicts, statistics, tasks this sweep did not run) stay out.
    keys = {r["key"] for r in rows}
    for hidden in (
        "concept:verdict_better",
        "metric:permutation_test",
        "task:maze_trap",
    ):
        assert hidden not in keys, hidden
    walk = one_row(rows, key="method:walk")
    assert walk["title"] == "walk" and walk["kind"] == "method"
    assert walk["explain"] == entries["method:walk"].explain


def test_glossary_dataset_exports_family_and_points(exported):
    _, docs = exported
    rows = docs["glossary"]["rows"]
    entries = load_glossary().entries
    for row in rows:
        entry = entries[row["key"]]
        assert row["family"] == entry.family
        if row["kind"] in ("method", "score", "task"):
            assert isinstance(row["family"], str)
            # A dataset cell cannot hold a list, so the points travel as JSON text.
            assert isinstance(row["points"], str)
            assert tuple(json.loads(row["points"])) == entry.points
        else:
            assert row["family"] is None and row["points"] is None
    walk = one_row(rows, key="method:walk")
    assert walk["family"] == "Keep a population and breed it"
    assert json.loads(walk["points"])[0].startswith("Next start: ")


def test_walk_glossary_entry_states_the_retry_condition():
    explain = load_glossary().entries["method:walk"].explain
    assert (
        "An invalid child is walked again, up to 8 tries in total; if all fail it is "
        "replaced by a task start." in explain
    )


def test_merged_datasets_keep_their_kinds(exported):
    _, docs = exported
    assert {r["kind"] for r in docs["cost"]["rows"]} == {"method", "score", "not_ok"}
    assert {r["kind"] for r in docs["diagnostics"]["rows"]} == {"trap_vs_twin", "ic"}
    # Rows that share a table get one key column the page can mark a row by.
    for name in ("cost", "diagnostics"):
        keys = [r["row_key"] for r in docs[name]["rows"]]
        assert len(set(keys)) == len(keys)


def _scaled_runs() -> list[RunRecord]:
    """3,500 runs: 4 groups of 740 arms at round 0, 30 at round 1 and 9 at the final round."""
    runs: list[RunRecord] = []
    for g, task in enumerate(("maze", "claw", "arm_sparse", "pendulum_sparse")):
        for a in range(740):
            method, score, kw = (
                ("uniform", None, {})
                if a == 0
                else ("walk", "rnd", {"p_task": a / 1000})
            )
            for round, seeds, limit in ((0, 1, 740), (1, 3, 30), (2, 5, 9)):
                if a >= limit:
                    continue
                runs.extend(
                    make_run(
                        method,
                        score,
                        task=task,
                        method_kw=kw,
                        round=round,
                        seed=s,
                        auc=((a * 7 + s * 3 + g) % 97) / 97,
                        wall_s=12.5,
                        steps_per_s=4.0e5,
                    )
                    for s in range(seeds)
                )
    return runs


def test_each_dataset_under_15mb_on_scaled_fixture(tmp_path: Path):
    runs = _scaled_runs()
    assert len(runs) == 3500
    conn = _database(tmp_path / "big.sqlite", runs)
    assert conn.execute("SELECT count(*) FROM curve_points").fetchone()[0] == (
        3500 * N_POINTS
    )
    files = export_datasets(conn, tmp_path / "out")
    sizes = {f.id: f.path.stat().st_size for f in files}
    assert max(sizes.values()) <= DATASET_BYTES_MAX == 15_000_000
    assert {f.id: f.n_rows for f in files}["runs"] == 3500


# --- store batch --------------------------------------------------------------------------------


def _urls(files: list[DatasetFile]) -> dict[str, str]:
    return {f.id: f"/_blob/{i:032x}" for i, f in enumerate(files)}


def test_store_batch_writes_meta_datasets_and_page_files(exported):
    files, _ = exported
    batch = store_batch(files, _urls(files), updated_at="2026-11-27T12:00:00Z")
    assert all(w["op"] == "set" for w in batch)
    paths = [f"{w['collection']}/{w['doc_id']}" for w in batch]
    assert paths == [
        "dash/meta",
        *[f"datasets/{i}" for i in DATASET_IDS],
        "files/index.html",
        "files/app.js",
    ]
    assert batch[0]["data"] == {"title": "Reset-curriculum sweep results"}
    doc = one_row(batch, collection="datasets", doc_id="curves")["data"]
    curves = one_row([vars(f) for f in files], id="curves")
    assert doc == {
        "title": curves["title"],
        "description": curves["description"],
        "source": {
            "kind": "file",
            "url": _urls(files)["curves"],
            "name": "curves.json",
            "format": "json",
        },
        "updated": {"at": "2026-11-27T12:00:00Z", "by": "sweep-results"},
        "fixed": True,
    }
    page = one_row(batch, collection="files", doc_id="index.html")["data"]
    assert page == {"text": page_text("index.html")}
    assert len(json.dumps(batch)) < 1024 * 1024  # one batch body is at most 1 MiB


def test_store_batch_rejects_file_over_256kb(exported, monkeypatch: pytest.MonkeyPatch):
    files, _ = exported
    assert FILE_BYTES_MAX == 256_000
    big = "x" * (FILE_BYTES_MAX + 1)
    monkeypatch.setattr(ds, "page_text", lambda name: big)
    with pytest.raises(ValueError, match=r"index\.html.*256"):
        store_batch(files, _urls(files), updated_at="2026-11-27T12:00:00Z")


def test_store_batch_measures_the_stored_document_not_the_raw_text(
    exported, monkeypatch: pytest.MonkeyPatch
):
    files, _ = exported
    # 200,000 quotes are 200 KB of text but 400 KB once they are escaped in the document.
    quotes = '"' * 200_000
    assert len(quotes) < FILE_BYTES_MAX < len(json.dumps({"text": quotes}))
    monkeypatch.setattr(ds, "page_text", lambda name: quotes)
    with pytest.raises(ValueError, match=r"index\.html.*256"):
        store_batch(files, _urls(files), updated_at="2026-11-27T12:00:00Z")
    fits = "x" * (FILE_BYTES_MAX - len(json.dumps({"text": ""})))
    monkeypatch.setattr(ds, "page_text", lambda name: fits)
    batch = store_batch(files, _urls(files), updated_at="2026-11-27T12:00:00Z")
    assert len(json.dumps(batch[-1]["data"])) == FILE_BYTES_MAX


def test_store_batch_needs_every_asset_url(exported):
    files, _ = exported
    urls = _urls(files)
    del urls["funnel"]
    with pytest.raises(ValueError, match="funnel"):
        store_batch(files, urls, updated_at="2026-11-27T12:00:00Z")
    urls = {**_urls(files), "funnel": "https://example.com/funnel.json"}
    with pytest.raises(ValueError, match="_blob"):
        store_batch(files, urls, updated_at="2026-11-27T12:00:00Z")


# --- the page -----------------------------------------------------------------------------------

INDEX = page_text("index.html")
APP = page_text("app.js")
_CALCS = set(re.findall(r"dash\.calc\(\s*'([A-Za-z0-9_-]+)'", APP))


def test_page_files_fit_a_store_document():
    assert PAGE_FILES == ("index.html", "app.js")
    for name in PAGE_FILES:
        assert len(page_text(name).encode("utf-8")) <= FILE_BYTES_MAX, name


def test_page_meta_lines_first():
    lines = INDEX.splitlines()
    assert lines[0] == '<meta name="dash-one-writer">'
    assert lines[1] == '<meta name="dash-form" content="freeform">'
    assert '<script src="app.js"></script>' in INDEX


def test_page_marks_name_only_known_datasets():
    assert "explorer_groups" in _CALCS
    marked = {
        token
        for value in re.findall(r'data-source="([^"]*)"', INDEX)
        for token in value.split()
    }
    assert marked, "the page marks no source"
    assert marked <= set(DATASET_IDS) | _CALCS
    # Every source the scripts read is marked somewhere on the page.
    read = set(re.findall(r"dash\.data\(\s*'([A-Za-z0-9_-]+)'\s*\)", APP))
    assert read <= set(DATASET_IDS) | _CALCS
    assert read <= marked
    # A calc's inputs are datasets or other calcs.
    for inputs in re.findall(r"inputs:\s*\[([^\]]*)\]", APP):
        names = set(re.findall(r"'([A-Za-z0-9_-]+)'", inputs))
        assert names and names <= set(DATASET_IDS) | _CALCS


def test_every_data_draw_has_a_dash_draw():
    drawn = re.findall(r'data-draw="([^"]+)"', INDEX)
    declared = re.findall(r"dash\.draw\(\s*'([A-Za-z0-9_-]+)'\s*,", APP)
    assert len(set(declared)) == len(declared)
    assert set(drawn) == set(declared)


def test_drawings_are_stored_empty_and_never_nested():
    # A drawing holds at most a dash; a table part, a list and a select hold nothing.
    for tag, body in re.findall(
        r"<(\w+)\b[^>]*\bdata-draw=\"[^\"]+\"[^>]*>(.*?)</\1>", INDEX, flags=re.DOTALL
    ):
        assert body in ("", "—"), (tag, body[:40])
        if tag in ("tbody", "select", "ul", "ol", "table"):
            assert body == ""


def test_page_has_no_forbidden_constructs():
    for name, text in (("index.html", INDEX), ("app.js", APP)):
        assert 'type="module"' not in text, name
        assert "innerHTML" not in text, name
        assert "outerHTML" not in text, name
        assert "insertAdjacentHTML" not in text, name
        assert ".html(" not in text, name
        assert "document.write" not in text, name
        assert "position: fixed" not in text and "position:fixed" not in text, name
        assert "window.print" not in text, name
    assert not re.search(r"\son[a-z]+\s*=\s*[\"']", INDEX)
    for tag in ("<iframe", "<object", "<base"):
        assert tag not in INDEX
    # Scripts and stylesheets may only name the page's own files.
    assert re.findall(r'<script[^>]*\bsrc="([^"]+)"', INDEX) == ["app.js"]
    assert not re.search(r"<link\b", INDEX)
    # The page is mounted inside the dashboard's document: no styles on bare tags.
    style = "\n".join(re.findall(r"<style>(.*?)</style>", INDEX, flags=re.DOTALL))
    assert style
    for selector in re.findall(r"(?:^|\})\s*([^{}@]+)\{", style):
        for part in selector.split(","):
            first = part.strip().split()[0]
            assert first.startswith((".", "#dash-root")), part


def test_page_colours_are_the_types_tokens_only():
    allowed = re.compile(
        r"--(?:color-(?:fg|fg-muted|bg|panel|border-line|ok|warn|bad)"
        r"|font-anthropic-(?:sans|serif)"
        r"|cds-font-size-(?:caption|body|heading|title)|cds-font-weight-medium"
        r"|cds-(?:gap|pad)-(?:xs|sm|md|lg|xl)|cds-radius"
        r"|cds-chart-(?:muted|status-critical|grid|axis|reference)"
        r"|cds-text-secondary|cds-surface-popover|cds-border|cds-shadow-popover"
        r"|cds-dur-slow|cds-ease-out|dash-[a-z-]+|rs-[a-z-]+)$"
    )
    for name, text in (("index.html", INDEX), ("app.js", APP)):
        for token in re.findall(r"var\((--[A-Za-z0-9-]+)", text):
            assert allowed.match(token), (name, token)
        # No literal colours: hex, or a colour function.
        assert not re.search(
            r"#(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})\b", text
        ), name
        assert not re.search(r"\b(?:rgb|rgba|hsl|hsla|oklch)\(", text), name


def test_every_chart_svg_is_labelled_for_screen_readers():
    made = len(re.findall(r"\bchartSvg\(", APP))
    assert made >= 5  # forest, heatmap, curves, funnel, bars
    assert APP.count(".append('svg')") == 1  # only inside chartSvg
    body = APP.split("function chartSvg(", 1)[1].split("\n}\n", 1)[0]
    assert ".attr('role', 'img')" in body and ".attr('aria-label'," in body


def _text(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html)).strip()


def test_the_page_carries_no_banner_about_validity_or_provisional_status():
    # The first sweep's "not valid" notice and the provisional banner are gone: the owner
    # asked for them removed (2026-12-02). Nothing is hidden by the old "retired" class.
    for gone in (
        "audit-banner",
        "These results are not valid",
        "provisional-banner",
        "banner-inferred",
        "banner-unfinished",
        "rs-retired",
    ):
        assert gone not in INDEX, gone
        assert gone not in APP, gone


def test_the_summary_shows_the_time_to_trained_table():
    # Owner, 2026-12-03: the page answers whether chosen reset states train a policy in less
    # time than plain PPO; the summary leads with that table, not the AUC leaders.
    summary = _section("summary")
    heading = re.search(r'<h2[^>]*\bid="task-times-title"[^>]*>', summary)
    wrapper = re.search(r'<div[^>]*>\s*<table[^>]*\bid="task-times-table"', summary)
    assert heading and wrapper
    for tag in (heading.group(0), wrapper.group(0)):
        assert not re.search(r"\bhidden\b|retired", tag), tag
    assert 'id="leaders-table"' not in summary


def test_the_auc_leaders_table_names_a_leader_in_every_group():
    # The leaders table names a leader in every group, whatever its flags: the old
    # "none: no run beat plain PPO" was false where the leader had fewer seeds (2026-12-02).
    assert 'data-fmt="leadername"' in _section("data")
    assert "none: no run beat plain PPO" not in APP
    assert "no arm beats uniform" not in APP
    assert 'id="task-flags-line"' not in _section("task")


def test_every_section_id_present():
    found = re.findall(r'<section\b[^>]*\bid="([a-z]+)"[^>]*>', INDEX)
    assert tuple(found) == SECTION_IDS
    hidden = re.findall(r'<section\b[^>]*\bid="([a-z]+)"[^>]*\bhidden\b', INDEX)
    assert tuple(hidden) == SECTION_IDS[1:]  # all but the open one
    # The tab bar; in-text links to a tab (rs-linkbtn) may repeat a name.
    tabs = re.findall(r'class="rs-tab[^"]*" data-tab="([a-z]+)"', INDEX)
    assert tuple(tabs) == SECTION_IDS
    assert "dash.setLink(" in APP and "location.hash" in APP


def test_page_has_a_print_layout_with_every_section_on_its_own_page():
    assert "@media print" in INDEX
    assert "break-before: page" in INDEX
    assert "beforeprint" in APP and "afterprint" in APP


def test_explorer_requires_a_round_and_says_why_it_has_no_intervals():
    assert "dash.calc('explorer_groups'" in APP
    body = APP.split("dash.calc('explorer_groups'", 1)[1].split("\n});", 1)[0]
    assert "dash.params()" in body
    assert re.search(r"fn:\s*\(arm_rounds\)\s*=>", body)  # named parameters
    section = _section("data")
    assert "no confidence interval" in section
    assert "Choose a round" in section


def test_page_round_labels_use_the_reader_names():
    assert "Rung" not in INDEX and "rung" not in INDEX
    text = re.sub(r"<[^>]+>", " ", INDEX)
    assert not re.search(r"\bround [012]\b", text)
    for name in ROUND_NAMES.values():
        assert name in INDEX


def test_script_round_names_are_the_shared_ones():
    match = re.search(r"const ROUND_NAMES = \[([^\]]*)\];", APP)
    assert match, "app.js declares no ROUND_NAMES"
    names = re.findall(r"'([^']+)'", match.group(1))
    assert names == [ROUND_NAMES[r] for r in sorted(ROUND_NAMES)]


def test_tables_are_marked_once_with_a_row_key():
    tables = re.findall(r"<table\b([^>]*)>(.*?)</table>", INDEX, flags=re.DOTALL)
    assert tables
    for attrs, body in tables:
        assert 'data-source="' in attrs and 'data-row-key="' in attrs, attrs
        assert re.search(r"<th\b[^>]*data-field=", body), attrs
        assert not re.search(r"<td\b", body)  # the cells come from data


# --- final-review fix wave, theme A -------------------------------------------------------------


def test_authoritative_but_unfinished_sweep_exports_no_claim(tmp_path: Path):
    conn = _database(tmp_path / "u.sqlite", _small_runs(), authoritative=True)
    export_datasets(conn, tmp_path / "out")
    for name in ("contrasts", "dense_check", "leaderboard_r2", "arm_rounds"):
        rows = _load(tmp_path / "out" / f"{name}.json")["rows"]
        assert not any(r["claim"] for r in rows), name
        with_verdict = [r for r in rows if r.get("verdict") is not None]
        assert with_verdict, name
        assert {r["sweep_finished"] for r in with_verdict} == {False}, name
    scores = _load(tmp_path / "out" / "score_effect.json")["rows"]
    assert not any(r["best_claim"] for r in scores)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_decided_verdict_of_an_unfinished_sweep_is_printed_provisional(
    tmp_path: Path,
):
    conn = _database(tmp_path / "u.sqlite", _small_runs(), authoritative=True)
    out = tmp_path / "out"
    export_datasets(conn, out)
    row = one_row(
        _load(out / "contrasts.json")["rows"], a_arm="maze/walk[p_task=0.5]/rnd"
    )
    assert (row["verdict"], row["statuses"]) == ("better", "authoritative")
    result = subprocess.run(
        [
            "node",
            str(Path(__file__).parent / "js" / "verdict_of.mjs"),
            str(out / "contrasts.json"),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    texts = {r["row_id"]: r["text"] for r in json.loads(result.stdout)}
    assert texts[row["row_id"]] == "better: provisional (sweep unfinished)"


def test_snapshot_dataset_and_every_meta_say_how_final_the_analysis_is(tmp_path: Path):
    conn = _database(
        tmp_path / "f.sqlite", _small_runs(), authoritative=True, finished=True
    )
    files = export_datasets(conn, tmp_path / "out")
    (row,) = _load(tmp_path / "out" / "snapshot.json")["rows"]
    assert row["matches_report"] == "not checked"
    assert (row["sweep_finished"], row["statuses_authoritative"]) == (True, True)
    assert row["code_commit"] == "abc1234"
    for f in files:
        meta = _meta(_load(f.path))
        assert meta["Snapshot"]["value"] == "2026-11-27T10:00:00Z", f.id
        assert meta["Commit"]["value"] == "abc1234", f.id
        assert meta["Sweep finished"]["value"] == "yes", f.id
        assert meta["Statuses"]["value"].startswith("authoritative"), f.id
        assert meta["Matches the sweep's own report"]["value"] == "not checked", f.id


def test_export_refuses_tables_of_another_snapshot(tmp_path: Path):
    conn = _database(tmp_path / "s.sqlite", _small_runs())
    conn.execute("UPDATE snapshot SET taken_at = '2026-11-28T00:00:00Z'")
    conn.commit()
    with pytest.raises(
        ValueError, match="tables are stale: run `sweep-results analyse`"
    ):
        export_datasets(conn, tmp_path / "out")


def test_export_refuses_without_the_analysis_meta(tmp_path: Path):
    conn = _database(tmp_path / "s.sqlite", _small_runs())
    conn.execute("DROP TABLE res_analysis_meta")
    conn.execute("DELETE FROM res_index WHERE name = 'analysis_meta'")
    conn.commit()
    with pytest.raises(ValueError, match="res_analysis_meta is missing"):
        export_datasets(conn, tmp_path / "out")


# --- final-review fix wave, theme C -------------------------------------------------------------


def _evidence_cases() -> list[dict[str, Any]]:
    return [
        {
            "evidence": evidence,
            "statuses": statuses,
            "sweep_finished": finished,
            "verdict": verdict,
            "k": k,
        }
        for evidence in (None, "descriptive", "suggestive", "claim")
        for statuses in ("authoritative", "inferred")
        for finished in (True, False)
        for verdict in (
            None,
            "better",
            "worse",
            "doesn't hurt",
            "hurts",
            "no clear difference",
            "no signal",
            "not tested",
            "inconclusive",
            "1 seed — no verdict",
            "fewer than 3 seeds — no verdict",
        )
        for k in (None, 1, 2, 3, 5)
    ]


def test_evidence_words_are_the_readers_words():
    def words(evidence: str | None, verdict: str | None = "better", **kw: Any) -> str:
        case = {"statuses": "authoritative", "sweep_finished": True, "k": 5, **kw}
        return evidence_words(evidence=evidence, verdict=verdict, **case)

    assert words("descriptive") == "descriptive"
    assert words("suggestive", statuses="inferred") == "suggestive"
    assert words("claim") == "can support a finding"
    assert words("claim", sweep_finished=False) == "provisional (sweep unfinished)"
    assert words("claim", statuses="inferred") == "provisional (statuses inferred)"
    assert (
        words("claim", statuses="inferred", sweep_finished=False)
        == "provisional (statuses inferred)"
    )
    assert words("claim", k=2) == "too few seeds for a finding"
    assert words("claim", k=None) == "too few seeds for a finding"
    # A final-round row without a verdict compared nothing: no evidence to label.
    assert words("claim", verdict=None) == ""
    assert words(None) == ""
    with pytest.raises(ValueError, match="evidence"):
        words("proof")
    # The raw tier word of the final round is never what a reader sees.
    assert "claim" not in {evidence_words(**case) for case in _evidence_cases()}


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_page_and_the_report_use_one_evidence_wording(tmp_path: Path):
    cases = _evidence_cases()
    assert len(cases) == 4 * 2 * 2 * 11 * 5
    (tmp_path / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    result = subprocess.run(
        [
            "node",
            str(Path(__file__).parent / "js" / "evidence_of.mjs"),
            str(tmp_path / "cases.json"),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert json.loads(result.stdout) == [evidence_words(**case) for case in cases]


def _section(section_id: str) -> str:
    return INDEX.split(f'id="{section_id}"', 1)[1].split("</section>", 1)[0]


def test_the_auc_leaders_note_says_what_the_asterisk_means():
    data = _section("data")
    heading = re.search(r'<h2[^>]*id="auc-leaders-title"[^>]*>(.*?)</h2>', data)
    assert heading is not None and "AUC" in _text(heading.group(1))
    note = _text(data.split('id="leaders-note">', 1)[1].split("</p>", 1)[0])
    assert "steps, not seconds" in note and "* Fewer runs than plain PPO" in note
    # The lede asks the sweep's question instead of counting tasks (owner, 2026-12-03).
    lede = _text(INDEX.split('id="lede"', 1)[1].split("</p>", 1)[0])
    assert "less time" in lede and "plain PPO" in lede
    assert 'id="lede-none"' not in INDEX


def test_the_leaders_table_defines_success():
    # train.py: 20 evaluations per run (main.EVALS_PER_RUN), each on 512 episodes
    # (RunSpec.eval_n) from task.eval_states: a fixed seeded draw from the task's initial-state
    # distribution mu; AUC is the area under that curve.
    sub = _text(
        _section("summary").split('id="success-defined">', 1)[1].split("</p>", 1)[0]
    )
    for words in (
        "512 test episodes",
        "drawn once from μ",
        "20 times",
        "share of",
        "0.00",
        "1.00",
    ):
        assert words in sub, words


def test_the_summary_defines_an_arm_success_and_trained_before_the_table():
    # One list of terms ahead of the results (owner, 2026-12-03: every term clearly defined).
    # glossary.toml concept.arm: task, method with its settings, and a score.
    summary = _section("summary")
    note = re.search(r'<dt id="arm-defined">Arm</dt><dd>(.*?)</dd>', summary, re.DOTALL)
    assert note, "no arm definition"
    text = _text(note.group(1))
    for words in (
        "One combination",
        "method",
        "score",
        "p_task",
        "Plain PPO is an arm",
    ):
        assert words in text, words
    table = summary.index('id="task-times-table"')
    for defined in ('id="arm-defined"', 'id="success-defined"', 'id="trained-defined"'):
        assert summary.index(defined) < table, defined
    terms = _text(summary.split('id="terms"', 1)[1].split("</details>", 1)[0])
    for words in (
        "Plain PPO",
        "μ",
        "Run",
        "Rounds",
        "Top-ranked",
        "Confidence",
        "Stability",
        "AUC",
        "0.95",
        "until the run ends",
        "whole run",
        "lower bound",
        "seeds both ran",
    ):
        assert words in terms, words


def test_the_round_tiles_state_this_sweeps_rules_and_how_the_cuts_went():
    # scheduler.SchedulerConfig: seeds_per_rung (2, 3, 5), eta 3 (keep the top third),
    # uniform and point protected; pruning from rung 1 on (Round 2 and the final round);
    # arms.arm_space: p_task 0.2/0.8 added in Round 2 except visited, inverted controls and
    # dense copies (no critic_value) added in the final round. Budgets: 1x, 3x, 9x.
    tiles = _text(
        INDEX.split('id="overview-rounds"', 1)[1].split('id="limits-title"', 1)[0]
    )
    for words in (
        "2 runs planned each",
        "3 runs planned each",
        "5 runs planned each",
        "top third",
        "plain PPO and point are always kept",
        "other than plain PPO, point and visited",
        "inverted",
        "except critic_value arms",
        "Round 2 and the final round",
        "dropped early",
        "halted",
    ):
        assert words.lower() in tiles.lower(), words
    # The audit (2026-12-03) found "the kept third was drawn at random" wrong for several
    # groups; the counts come from round_runs, not hardcoded text.
    for stale in (
        "1 seed",
        "up to 3 seeds",
        "drawn at random, not chosen",
        "money ran out",
    ):
        assert stale.lower() not in tiles.lower(), stale
    assert (
        'data-source="round_runs"' in INDEX and 'data-source="round_cuts"' not in INDEX
    )


def test_the_tested_tab_says_where_tasks_methods_and_scores_come_from():
    # pyproject: mujoco / mujoco-warp; glossary.toml and the method/score modules give each
    # one's source, or call it this project's own.
    origins = _text(INDEX.split('id="origins"', 1)[1].split("</div>", 1)[0])
    for words in (
        "MuJoCo",
        "built for this project",
        "This project's own",
        "genetic",
        "Prioritized Level Replay",
        "Reverse Curriculum Generation",
        "First return, then explore",
    ):
        assert words in origins, words


def test_the_data_tab_carries_only_what_this_sweep_can_fill():
    data = _section("data")
    # Gone: normalised scores (blank: no group is scaled), tasks this sweep did not run,
    # tests it cannot make, and PPO internals with no plain reading (owner, 2026-12-02).
    for gone in (
        'id="overall-table"',
        'id="variants-table"',
        'id="trap-table"',
        'id="ic-table"',
        'id="dense-table"',
        'id="pruning-table"',
        'id="agreement-table"',
        'id="health-table"',
    ):
        assert gone not in data, gone
    text = _text(data).lower()
    for gone in ("normalised", "scaled", "worker time", "spearman", "adjusted p"):
        assert gone not in text, gone
    # GPU share by method is gone everywhere: a group total measures how many arms a method
    # had and how far they got, not what it costs (owner, 2026-12-03). Cost is per step.
    page = _text(INDEX).lower()
    assert (
        "share of the sweep's gpu time" not in page and 'id="cost-title"' not in INDEX
    )
    assert data.index('id="price-title"') < data.index('id="explorer-title"')
    assert "per step" in _text(data.split('id="price-title"', 1)[1].split("</p>", 1)[0])


def test_no_column_header_says_its():
    # "Its runs" left the reader to guess whose (owner, 2026-12-02): name the subject.
    headers = [_text(h) for h in re.findall(r"<th\b[^>]*>(.*?)</th>", INDEX)]
    assert not [h for h in headers if h.lower().startswith("its ")]
    assert "Leading arm's runs" in headers


def test_the_page_shows_no_untested_verdicts():
    # Every verdict in this sweep reads "not tested" (no arm has the seeds a test needs), so
    # the page carries no verdict column, no "why not tested" column and no talk of
    # statistical tests (owner, 2026-12-02).
    text = _text(INDEX).lower()
    for gone in ("not tested", "statistical", "8 seeds", "verdict"):
        assert gone not in text, gone
    assert 'data-fmt="verdict"' not in INDEX


def test_the_page_never_says_best_arm_where_one_seed_may_decide():
    assert "best arm" not in _text(INDEX).lower()
    headers = [_text(h) for h in re.findall(r"<th\b[^>]*>(.*?)</th>", INDEX)]
    assert "Best arm" not in headers
    assert "Leading arm" in headers
    assert "best arm" not in APP.lower().replace("hasbestarm", "")


# --- final-review fix wave, theme D -------------------------------------------------------------


def test_duplicate_runs_are_counted_exported_and_shown(tmp_path: Path):
    import dataclasses

    runs = _small_runs()
    target = next(
        r
        for r in runs
        if r.arm_label == "maze/walk[p_task=0.5]/rnd" and r.round == 2 and r.seed == 0
    )
    relaunch = dataclasses.replace(
        target,
        wandb_id="relaunched",
        created_at="2026-11-27T00:00:00Z",
        auc=0.75,
        final_success=0.75,
        summary_json=json.dumps(
            {**json.loads(target.summary_json), "ic/sampling_entropy": 9.0}
        ),
    )
    conn = _database(tmp_path / "d.sqlite", [*runs, relaunch])
    export_datasets(conn, tmp_path / "out")
    docs = {i: _load(tmp_path / "out" / f"{i}.json") for i in DATASET_IDS}
    arm = one_row(docs["arm_rounds"]["rows"], arm=target.arm_label, round=2)
    assert arm["duplicate_runs"] == 1
    assert json.loads(arm["duplicate_wandb_ids"]) == [target.wandb_id]
    assert json.loads(arm["aucs_ok"])[0] == 0.75  # the later run is the one counted
    (snapshot,) = docs["snapshot"]["rows"]
    assert snapshot["duplicate_runs"] == 1
    assert snapshot["runs_sweep"] == len(runs) + 1  # every run is still listed
    # The curve is over the runs the statistics use, never both runs of one seed.
    curve = one_row(docs["curves"]["rows"], arm=target.arm_label, round=2)
    assert curve["n_seeds"] == arm["seeds_ok"] == 3
    # Shown: the overview tile carries a mark for the count.
    assert re.search(r'data-source="snapshot" data-field="duplicate_runs"', INDEX)
    tile = INDEX.split('id="tile-runs"', 1)[1].split("</div>", 1)[0]
    assert "duplicate" in _text(tile)
    without = _database(tmp_path / "n.sqlite", runs)
    export_datasets(without, tmp_path / "out2")
    (plain,) = _load(tmp_path / "out2" / "snapshot.json")["rows"]
    assert plain["duplicate_runs"] == 0


# --- arm_rounds: end-of-training values and compute cost ------------------------------------------


def _end_run(run: RunRecord, summary: dict[str, Any], **fields: Any) -> RunRecord:
    # The run's end-of-run summary stays: `summary` adds the values under test.
    merged = {**json.loads(run.summary_json), **summary}
    return dataclasses.replace(run, summary_json=json.dumps(merged), **fields)


def _end_value_runs() -> list[RunRecord]:
    """maze, final round: uniform (wall 10, 12, 14 s) and a walk arm with three ok seeds and
    one failed; claw: the walk arm alone, so it has no uniform to compare with."""
    uniform = [
        _end_run(r, {}, wall_s=w, steps_per_s=5.0e5)
        for r, w in zip(uniform_runs(SEP_LOW), (10.0, 14.0, 12.0), strict=True)
    ]
    summaries = [
        {
            "ic/success": 0.2,
            "ic/never_succeeded_share": 0.5,
            "ic/sampling_entropy": 1.0,
            "train/curriculum_return": 3.0,
            "first_reward_step": 4096.0,
            "ppo/explained_var": 0.9,
            "ppo/approx_kl": 0.01,
            "side/wall_ms_per_update": 2.0,
        },
        {
            "ic/success": "NaN",  # W&B's NaN: this seed is not in the median
            "ic/never_succeeded_share": 0.25,
            "ic/sampling_entropy": 2.0,
            "train/curriculum_return": 5.0,
            "first_reward_step": "NaN",
            "ppo/explained_var": 0.5,
            "ppo/approx_kl": 0.03,
            "side/wall_ms_per_update": 4.0,
        },
        {
            "ic/success": 0.6,
            "ic/never_succeeded_share": 0.0,
            "ic/sampling_entropy": 4.0,
            "train/curriculum_return": 4.0,
            "ppo/explained_var": 0.7,
            "ppo/approx_kl": 0.02,
            "side/wall_ms_per_update": 9.0,
        },
    ]
    budget = [  # (total, walk, scout, screen): overhead shares 0.5, 0.25, 0.0
        (100.0, 30.0, 10.0, 10.0),
        (100.0, 25.0, 0.0, 0.0),
        (100.0, 0.0, 0.0, 0.0),
    ]
    walk = [
        _end_run(
            r,
            summary,
            wall_s=w,
            steps_per_s=sps,
            steps_to_first_reward=first,
            env_steps_total=total,
            env_steps_walk=walked,
            env_steps_scout=scout,
            env_steps_screen=screen,
        )
        for r, summary, w, sps, first, (total, walked, scout, screen) in zip(
            walk_runs("rnd", SEP_HIGH),
            summaries,
            (20.0, 60.0, 30.0),
            (1.0e5, 3.0e5, 2.0e5),
            (8192.0, None, 4096.0),
            budget,
            strict=True,
        )
    ]
    failed = _end_run(
        make_run("walk", "rnd", method_kw=HALF, seed=3, status="not_ok"),
        {"ic/success": 0.99, "ppo/approx_kl": 9.0},
        wall_s=999.0,
    )
    alone = [
        _end_run(r, {}, wall_s=50.0) for r in walk_runs("rnd", SEP_HIGH, task="claw")
    ]
    return [*uniform, *walk, failed, *alone]


@pytest.fixture
def end_values(tmp_path: Path) -> dict[str, dict[str, Any]]:
    conn = _database(tmp_path / "e.sqlite", _end_value_runs())
    files = export_datasets(conn, tmp_path / "out")
    return {f.id: _load(f.path) for f in files}


def test_arm_rounds_has_the_median_end_of_training_values_of_the_ok_seeds(end_values):
    row = one_row(end_values["arm_rounds"]["rows"], arm="maze/walk[p_task=0.5]/rnd")
    assert row["seeds_ok"] == 3 and row["seeds_not_ok"] == 1
    assert (row["end_ic_success"], row["end_ic_success_seeds"]) == (
        pytest.approx(0.4),
        2,
    )
    assert row["end_ic_never_succeeded_share"] == 0.25
    assert row["end_ic_never_succeeded_share_seeds"] == 3
    assert row["end_ic_sampling_entropy"] == 2.0
    assert row["end_curriculum_return"] == 4.0
    assert (row["end_ppo_explained_var"], row["end_ppo_approx_kl"]) == (0.7, 0.02)
    assert row["end_ppo_approx_kl_seeds"] == 3  # the failed seed's 9.0 is not in it
    assert (row["first_reward_step"], row["first_reward_step_seeds"]) == (4096.0, 1)
    assert row["steps_to_first"] == pytest.approx(6144.0)
    assert row["steps_to_first_seeds"] == 2


def test_arm_rounds_overhead_share_is_walk_scout_and_screen_over_total(end_values):
    row = one_row(end_values["arm_rounds"]["rows"], arm="maze/walk[p_task=0.5]/rnd")
    assert (row["overhead_share"], row["overhead_share_seeds"]) == (0.25, 3)


def test_arm_rounds_has_compute_cost_against_uniform_of_the_same_group_and_round(
    end_values,
):
    rows = end_values["arm_rounds"]["rows"]
    walk = one_row(rows, arm="maze/walk[p_task=0.5]/rnd")
    assert (walk["wall_s"], walk["wall_s_seeds"]) == (30.0, 3)
    assert (walk["steps_per_s"], walk["steps_per_s_seeds"]) == (2.0e5, 3)
    assert (walk["side_ms_per_update"], walk["side_ms_per_update_seeds"]) == (4.0, 3)
    assert walk["wall_vs_uniform"] == pytest.approx(30.0 / 12.0)
    uniform = one_row(rows, arm="maze/uniform/-")
    assert uniform["wall_s"] == 12.0 and uniform["wall_vs_uniform"] == 1.0
    assert uniform["side_ms_per_update"] is None
    assert uniform["side_ms_per_update_seeds"] == 0
    assert uniform["end_ic_success"] is None and uniform["overhead_share"] is None


def test_arm_rounds_wall_vs_uniform_is_none_without_an_ok_uniform_run(end_values):
    alone = one_row(end_values["arm_rounds"]["rows"], arm="claw/walk[p_task=0.5]/rnd")
    assert alone["wall_s"] == 50.0 and alone["wall_vs_uniform"] is None


def test_arm_rounds_meta_documents_every_added_column(end_values):
    doc = end_values["arm_rounds"]
    text = _meta(doc)["Columns the export adds"]["value"]
    # `ok_seeds` is the analysis table's own list of seeds, not a count the export adds.
    added = [c for c in doc["rows"][0] if c.endswith("_seeds") and c != "ok_seeds"]
    assert len(added) == 25  # `uniform_wall_s_seeds` among them
    for count in added:
        assert f"`{count.removesuffix('_seeds')}`" in text
    assert "`<column>_seeds`" in text
    # The columns without a count are documented too, each on a line of its own.
    for column in (
        "step_budget",
        "first_reward_applicable",
        "uniform_wall_s",
        "wall_vs_uniform",
        "side_model",
        "side_premium",
    ):
        assert column in doc["rows"][0]
        assert f"\n`{column}`" in text
    assert "shared GPU" in text
    assert "9%" not in text  # no number the export did not compute
    assert "def _end_columns" in _meta(doc)["Export step"]["value"]


# --- train_curves and run_curves: series from the stored histories --------------------------------

CURVE_BUDGET = 2400  # a grid step of 100
CURVE_GRID = [100 * i for i in range(25)]
_TRAIN_KEYS = {
    "train/curriculum_return",
    "ic/success",
    "ppo/approx_kl",
    "method/buffer_size",
    "env_steps/train_share",
    "env_steps/walk_share",
}


def _training_history(seed: int, *, updates: int = 24) -> list[dict[str, Any]]:
    """An evaluation at step 0, then one update per 100 env steps: update k logs
    `train/curriculum_return` = seed + k, and a quarter of the steps are walk steps."""
    rows: list[dict[str, Any]] = [
        {"_step": 0, "step": 0, "env_steps/total": 0.0, "eval/success": 0.0}
    ]
    for k in range(1, updates + 1):
        total = 100.0 * k
        row = {
            "_step": k,
            "_runtime": 0.5 * k,
            "_timestamp": 1795000000.0 + k,
            "step": int(total),
            "env_steps/total": total,
            "env_steps/train": 0.75 * total,
            "env_steps/walk": 0.25 * total,
            "train/curriculum_return": float(seed + k),
            "ic/success": 0.5,
            "ppo/approx_kl": 0.01,
            "ppo/n_minibatches": 4.0,
            "method/buffer_size": 64.0,
            "perf/steps_per_s": 1000.0,
            "side/wall_ms_per_update": 2.0,
            "first_reward_step": "NaN",
        }
        if k % 12 == 0:
            row["eval/success"] = k / 24
        rows.append(row)
    return rows


def _curve_runs() -> list[RunRecord]:
    """A walk arm with seeds 0-4 at the final round (seed 4 failed) and one seed at round 1."""
    final = [
        *walk_runs("rnd", [0.5, 0.6, 0.7, 0.8]),
        make_run("walk", "rnd", method_kw=HALF, seed=4, status="not_ok"),
    ]
    earlier = walk_runs("rnd", [0.5], round=1)
    return [
        dataclasses.replace(r, step_budget=CURVE_BUDGET)
        for r in [*uniform_runs(SEP_LOW), *final, *earlier]
    ]


def _curve_export(
    tmp_path: Path, *, without: tuple[int, ...] = (), empty: tuple[int, ...] = ()
) -> dict[str, dict[str, Any]]:
    """The datasets of `_curve_runs`, each run storing `_training_history` of its seed;
    the final-round walk seeds in `without` have no stored history, and those in `empty`
    one with no rows."""
    runs = _curve_runs()
    histories = {
        r.wandb_id: _training_history(r.seed or 0)
        for r in runs
        if not (r.method == "walk" and r.round == 2 and r.seed in without)
    }
    for r in runs:
        if r.method == "walk" and r.round == 2 and r.seed in empty:
            histories[r.wandb_id] = []
    tmp_path.mkdir(parents=True, exist_ok=True)
    conn = _database(tmp_path / "c.sqlite", runs, histories=histories)
    files = export_datasets(conn, tmp_path / "out")
    return {f.id: _load(f.path) for f in files}


WALK = "maze/walk[p_task=0.5]/rnd"
TRAIN_FAMILIES = {
    "ic": {"train/curriculum_return", "ic/success"},
    "method": {"method/buffer_size"},
    "ppo": {"ppo/approx_kl", "ppo/n_minibatches"},
    "budget": {"env_steps/train_share", "env_steps/walk_share"},
}
RUN_FAMILIES = {
    "eval": {"eval/success"},
    "ic": {"train/curriculum_return", "ic/success"},
    "method": {"method/buffer_size"},
    "ppo": {"ppo/approx_kl", "ppo/n_minibatches"},
    "budget": {"env_steps/total", "env_steps/train", "env_steps/walk"},
    "cost": {"perf/steps_per_s", "side/wall_ms_per_update", "_runtime", "_timestamp"},
    # `first_reward_step` is NaN throughout: a key with no number has no row.
    "other": {"step", "_step"},
}


def _family_rows(docs: dict[str, dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    return [
        row for i, doc in docs.items() if i.startswith(prefix) for row in doc["rows"]
    ]


def test_series_datasets_are_a_fixed_set_of_files_one_per_key_family():
    ids = [i for i in DATASET_IDS if "_curves_" in i]
    assert ids == [
        *(f"train_curves_{family}" for family in TRAIN_FAMILIES),
        *(f"run_curves_{family}" for family in RUN_FAMILIES),
    ]
    assert "train_curves" not in DATASET_IDS and "run_curves" not in DATASET_IDS


def test_each_series_file_holds_the_keys_of_its_family_and_no_key_is_left_out(
    tmp_path: Path,
):
    docs = _curve_export(tmp_path)
    for family, keys in TRAIN_FAMILIES.items():
        rows = docs[f"train_curves_{family}"]["rows"]
        assert {r["key"] for r in rows} == keys, family
    for family, keys in RUN_FAMILIES.items():
        rows = docs[f"run_curves_{family}"]["rows"]
        assert {r["key"] for r in rows} == keys, family
    # Every numeric key of the history is in exactly one run file.
    logged = {k for row in _training_history(0) for k in row} - {"first_reward_step"}
    assert set().union(*RUN_FAMILIES.values()) == logged


def test_a_key_of_no_named_family_goes_to_run_curves_other(tmp_path: Path):
    runs = [
        dataclasses.replace(r, step_budget=CURVE_BUDGET) for r in uniform_runs([0.5])
    ]
    history = [{"step": 100, "env_steps/total": 100.0, "brand/new": 1.0}]
    conn = _database(tmp_path / "s.sqlite", runs, histories={runs[0].wandb_id: history})
    export_datasets(conn, tmp_path / "out")
    rows = _load(tmp_path / "out" / "run_curves_other.json")["rows"]
    assert {r["key"] for r in rows} == {"brand/new", "step"}


def test_train_curve_rows_carry_only_the_join_keys_the_values_and_the_counts(
    tmp_path: Path,
):
    docs = _curve_export(tmp_path)
    rows = docs["train_curves_ic"]["rows"]
    assert {(r["arm"], r["round"]) for r in rows} == {
        (WALK, 2),
        (WALK, 1),
        ("maze/uniform/-", 2),
    }
    row = one_row(rows, arm=WALK, round=2, key="train/curriculum_return")
    assert set(row) == {"row_id", "arm", "round", "key", "n_seeds", "value", "n"}
    # What the row leaves out is one join away, the budget of its grid included.
    arm = one_row(docs["arm_rounds"]["rows"], arm=row["arm"], round=row["round"])
    assert arm["step_budget"] == CURVE_BUDGET
    assert (arm["group"], arm["method"], arm["round_name"]) == (
        "maze",
        "walk",
        "Final round",
    )
    grid_text = _meta(docs["train_curves_ic"])["Grid"]["value"]
    assert "i * step_budget // 24" in grid_text and "arm_rounds" in grid_text


def test_train_curve_value_is_the_iqm_over_the_ok_seeds_at_each_grid_point(
    tmp_path: Path,
):
    docs = _curve_export(tmp_path)
    row = one_row(
        docs["train_curves_ic"]["rows"],
        arm=WALK,
        round=2,
        key="train/curriculum_return",
    )
    assert row["n_seeds"] == 4  # the failed seed 4 is not in it
    value = json.loads(row["value"])
    assert len(value) == 25 and value[0] is None  # nothing is logged at step 0
    # Seeds 0-3 log seed + k at update k: the IQM of four drops the lowest and the highest.
    assert value[1:] == [pytest.approx(iqm(np.arange(4.0) + k)) for k in range(1, 25)]
    assert json.loads(row["n"]) == [0, *[4] * 24]
    share = one_row(
        docs["train_curves_budget"]["rows"],
        arm=WALK,
        round=2,
        key="env_steps/walk_share",
    )
    assert json.loads(share["value"]) == [None, *[0.25] * 24]


def test_train_curve_n_counts_the_seeds_with_a_value_at_each_point(tmp_path: Path):
    runs = [
        dataclasses.replace(r, step_budget=CURVE_BUDGET) for r in uniform_runs(SEP_LOW)
    ]
    histories = {
        # Seed s logs its first value at update 1 + 6 * s: the seeds join one by one.
        r.wandb_id: [
            {
                "step": 100 * k,
                "env_steps/total": 100.0 * k,
                "ic/success": float(r.seed or 0),
            }
            for k in range(1 + 6 * (r.seed or 0), 25)
        ]
        for r in runs
    }
    conn = _database(tmp_path / "s.sqlite", runs, histories=histories)
    export_datasets(conn, tmp_path / "out")
    (row,) = _load(tmp_path / "out" / "train_curves_ic.json")["rows"]
    assert row["n_seeds"] == 3
    assert json.loads(row["n"]) == [0, *[1] * 6, *[2] * 6, *[3] * 12]
    # A point's value is the IQM of the seeds counted there, not of all three.
    assert json.loads(row["value"]) == [None, *[0] * 6, *[0.5] * 6, *[1] * 12]


def test_train_curve_points_are_last_values_not_interpolated(tmp_path: Path):
    runs = [
        dataclasses.replace(r, step_budget=CURVE_BUDGET) for r in uniform_runs([0.5])
    ]
    history = [
        {"_step": 0, "step": 150, "env_steps/total": 150.0, "ic/success": 0.2},
        {"_step": 1, "step": 1250, "env_steps/total": 1250.0, "ic/success": 0.8},
    ]
    conn = _database(tmp_path / "s.sqlite", runs, histories={runs[0].wandb_id: history})
    export_datasets(conn, tmp_path / "out")
    (row,) = _load(tmp_path / "out" / "train_curves_ic.json")["rows"]
    assert json.loads(row["value"]) == [None, None, *[0.2] * 11, *[0.8] * 12]


def test_runs_without_a_stored_history_are_left_out_and_counted(tmp_path: Path):
    docs = _curve_export(tmp_path, without=(1,), empty=(2,))
    train = docs["train_curves_ic"]
    row = one_row(train["rows"], arm=WALK, round=2, key="train/curriculum_return")
    assert row["n_seeds"] == 2  # seeds 0 and 3
    assert json.loads(row["value"])[1] == pytest.approx(2.5)  # mean of 0 + 1 and 3 + 1
    # A history with no rows is no history: both runs are counted as left out.
    assert _meta(train)["Runs left out"]["value"].startswith(
        "2 of 8 ok runs have no stored history, or one with no rows"
    )
    runs = docs["run_curves_eval"]
    # Seeds 0 and 3, and the failed seed 4: its history is stored, so the per-run view has it.
    assert {r["wandb_id"] for r in runs["rows"] if WALK in r["wandb_id"]} == {
        f"{WALK}@r2s{seed}" for seed in (0, 3, 4)
    }
    assert _meta(runs)["Runs left out"]["value"].startswith(
        "2 of 8 final-round runs have no stored history, or one with no rows"
    )


def test_an_arm_round_with_no_stored_history_has_no_train_curve(tmp_path: Path):
    docs = _curve_export(tmp_path, without=(0, 1, 2, 3))
    rows = _family_rows(docs, "train_curves_")
    assert not [r for r in rows if r["arm"] == WALK and r["round"] == 2]
    assert [r for r in rows if r["arm"] == WALK and r["round"] == 1]
    assert _meta(docs["train_curves_ppo"])["Runs left out"]["value"].startswith(
        "4 of 8"
    )


def test_series_meta_says_when_nothing_was_left_out(tmp_path: Path):
    docs = _curve_export(tmp_path)
    for dataset_id, doc in docs.items():
        if "_curves_" not in dataset_id:
            continue
        meta = _meta(doc)
        assert meta["Runs left out"]["value"].startswith("0 of 8 ")
        assert meta["Keys left out as not numbers"]["value"] == "none"
        assert meta["History rows not placed"]["value"].startswith(
            "0 rows without env steps and 0 rows past the budget"
        )
        assert "25 points" in meta["Grid"]["value"]
        assert "Keys left out for size" not in meta


def test_run_curves_rows_join_runs_and_carry_status_and_the_duplicate_mark(
    tmp_path: Path,
):
    docs = _curve_export(tmp_path)
    rows = _family_rows(docs, "run_curves_")
    assert (
        len({r["wandb_id"] for r in rows}) == 8
    )  # 3 uniform + 5 walk, the failed one too
    by_id = {r["wandb_id"]: r for r in docs["runs"]["rows"]}
    assert {by_id[r["wandb_id"]]["round"] for r in rows} == {2}  # final-round runs only
    row = one_row(rows, wandb_id=f"{WALK}@r2s1", key="eval/success")
    assert set(row) == {"row_id", "wandb_id", "key", "status", "duplicate", "value"}
    assert (row["status"], row["duplicate"]) == ("ok", False)
    assert by_id[row["wandb_id"]]["step_budget"] == CURVE_BUDGET
    assert json.loads(row["value"]) == [*[0] * 12, *[0.5] * 12, 1]
    runtime = one_row(rows, wandb_id=f"{WALK}@r2s1", key="_runtime")
    assert json.loads(runtime["value"]) == [None, *[0.5 * k for k in range(1, 25)]]
    returns = one_row(rows, wandb_id=f"{WALK}@r2s1", key="train/curriculum_return")
    assert json.loads(returns["value"]) == [None, *range(2, 26)]
    failed = one_row(rows, wandb_id=f"{WALK}@r2s4", key="eval/success")
    assert (failed["status"], failed["duplicate"]) == ("not_ok", False)
    assert "runs" in _meta(docs["run_curves_eval"])["Grid"]["value"]


def test_run_curves_mark_a_run_that_arm_rounds_set_aside_as_a_duplicate(
    tmp_path: Path,
):
    runs = [
        dataclasses.replace(r, step_budget=CURVE_BUDGET) for r in uniform_runs(SEP_LOW)
    ]
    again = dataclasses.replace(  # seed 0 run a second time, later: this one is counted
        runs[0], wandb_id="relaunch", created_at="2026-11-27T00:00:00Z"
    )
    histories = {r.wandb_id: _training_history(0) for r in [*runs, again]}
    conn = _database(tmp_path / "d.sqlite", [*runs, again], histories=histories)
    export_datasets(conn, tmp_path / "out")
    rows = _load(tmp_path / "out" / "run_curves_eval.json")["rows"]
    marks = {r["wandb_id"]: (r["status"], r["duplicate"]) for r in rows}
    assert marks[runs[0].wandb_id] == ("ok", True)
    assert marks["relaunch"] == ("ok", False)
    train = _load(tmp_path / "out" / "train_curves_ic.json")["rows"]
    assert (
        one_row(train, key="ic/success")["n_seeds"] == 3
    )  # the duplicate is not a seed


def test_a_failed_run_with_a_short_history_keeps_its_last_log(tmp_path: Path):
    runs = _curve_runs()
    failed = next(r for r in runs if r.status == "not_ok")
    histories = {r.wandb_id: _training_history(r.seed or 0, updates=3) for r in runs}
    conn = _database(tmp_path / "f.sqlite", runs, histories=histories)
    export_datasets(conn, tmp_path / "out")
    rows = _load(tmp_path / "out" / "run_curves_ic.json")["rows"]
    row = one_row(rows, wandb_id=failed.wandb_id, key="ic/success")
    assert json.loads(row["value"]) == [None, *[0.5] * 24]  # its last log, carried on
    train = _load(tmp_path / "out" / "train_curves_ic.json")["rows"]
    assert one_row(train, arm=WALK, round=2, key="ic/success")["n_seeds"] == 4


def test_rows_that_cannot_be_placed_are_counted_in_the_meta(tmp_path: Path):
    runs = [
        dataclasses.replace(r, step_budget=CURVE_BUDGET) for r in uniform_runs([0.5])
    ]
    history = [
        *[
            {"step": 100 * k, "env_steps/total": 100.0 * k, "ic/success": 0.2}
            for k in range(1, 25)
        ],
        {"step": 100, "env_steps/total": 100.0, "method/note": "a"},
        {"ic/success": 0.9},  # no env steps: it cannot be placed
        {"step": 12000, "env_steps/total": 12000.0, "ic/success": 0.7},  # 5x the budget
    ]
    conn = _database(tmp_path / "s.sqlite", runs, histories={runs[0].wandb_id: history})
    export_datasets(conn, tmp_path / "out")
    (row,) = _load(tmp_path / "out" / "train_curves_ic.json")["rows"]
    assert json.loads(row["value"]) == [None, *[0.2] * 24]  # neither 0.9 nor 0.7
    for dataset_id in ("train_curves_ic", "run_curves_ic", "run_curves_other"):
        meta = _meta(_load(tmp_path / "out" / f"{dataset_id}.json"))
        assert meta["History rows not placed"]["value"].startswith(
            "1 row without env steps and 1 row past the budget"
        )
    for dataset_id in ("train_curves_method", "run_curves_method"):
        doc = _load(tmp_path / "out" / f"{dataset_id}.json")
        assert doc["rows"] == []
        assert _meta(doc)["Keys left out as not numbers"]["value"] == (
            "method/note (1 run)"
        )
    # The key is named where it would have been, not in every file.
    ic = _meta(_load(tmp_path / "out" / "train_curves_ic.json"))
    assert ic["Keys left out as not numbers"]["value"] == "none"


def test_a_series_file_over_the_limit_is_an_export_error_not_a_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    runs = _curve_runs()
    histories = {r.wandb_id: _training_history(r.seed or 0) for r in runs}
    conn = _database(tmp_path / "c.sqlite", runs, histories=histories)
    monkeypatch.setattr(ds, "DATASET_BYTES_MAX", 30_000)
    with pytest.raises(ValueError, match="15 MB"):
        export_datasets(conn, tmp_path / "out")


def test_series_datasets_say_how_a_point_is_made(tmp_path: Path):
    conn = _database(tmp_path / "s.sqlite", _curve_runs())
    files = {f.id: f for f in export_datasets(conn, tmp_path / "out")}
    for dataset_id, f in files.items():
        if "_curves_" not in dataset_id:
            continue
        assert "last value logged at or before" in f.description, dataset_id
        assert "no interpolation" in f.description and "no smoothing" in f.description
        code = _meta(_load(f.path))["Code"]["value"]
        assert "def run_series" in code and "def last_update_past" in code
    assert "IQM" in files["train_curves_ic"].description
    code = _meta(_load(files["train_curves_ic"].path))["Code"]["value"]
    assert "def _train_curve_rows" in code and "def iqm_per_point" in code


# --- arm_rounds and runs: corrected first reward, derived quantities, equal-wall AUC --------------

D_BUDGET = 20_000
_FULL_UPDATE = {
    "num_envs": 4096,
    "rollout_len": 24,
    "ppo": {"epochs": 5, "minibatch_size": 24576},
}


def _points(run: RunRecord, reached: list[float | None]) -> list[CurvePoint]:
    """A straight ramp of eval success from 0 to the run's final success over `D_BUDGET`,
    one evaluation per entry of `reached` (the share of eval episodes that got a reward)."""
    top = run.final_success or 0.0
    last = len(reached) - 1
    return [
        CurvePoint(run.wandb_id, i * D_BUDGET // last, top * i / last, None, r)
        for i, r in enumerate(reached)
    ]


def _d(
    run: RunRecord, summary: dict[str, Any] | None = None, **fields: Any
) -> RunRecord:
    return dataclasses.replace(
        run,
        step_budget=D_BUDGET,
        summary_json=json.dumps({**json.loads(run.summary_json), **(summary or {})}),
        config_json=json.dumps(_FULL_UPDATE),
        **fields,
    )


def _derived_export(
    tmp_path: Path, runs: list[RunRecord], reached: dict[str, list[float | None]]
) -> dict[str, dict[str, Any]]:
    """The datasets of `runs`; a run in `reached` gets `_points` as its eval curve."""
    curves = {
        r.wandb_id: _points(r, reached[r.wandb_id])
        for r in runs
        if r.wandb_id in reached
    }
    tmp_path.mkdir(parents=True, exist_ok=True)
    conn = _database(tmp_path / "d.sqlite", runs, curves=curves)
    files = export_datasets(conn, tmp_path / "out")
    return {f.id: _load(f.path) for f in files}


def _first_reward_runs() -> tuple[list[RunRecord], dict[str, list[float | None]]]:
    """Round 1 of maze: uniform and three walk arms, one seed each, all with AUC 0 but the
    last; a dense group beside it."""
    uniform = _d(uniform_runs([0.0], round=0)[0])
    a = _d(walk_runs("rnd", [0.0], round=0)[0])
    b = _d(walk_runs("random", [0.0], round=0)[0])
    c = _d(walk_runs("slope", [0.4], round=0)[0])
    dense = _d(uniform_runs([0.5], round=0, task="claw")[0])
    reached: dict[str, list[float | None]] = {
        uniform.wandb_id: [1.0, 0.0, 0.0, 0.0, 0.0],  # reward at step 0, never again
        a.wandb_id: [1.0, 0.0, 0.5, 1.0, 1.0],  # at step 0, and again from 10,000
        b.wandb_id: [0.0, 0.0, 0.0, 0.25, 0.0],  # first at 15,000
        c.wandb_id: [0.0, 1.0, 1.0, 1.0, 1.0],  # first at 5,000
        dense.wandb_id: [1.0, 1.0, 1.0, 1.0, 1.0],
    }
    return [uniform, a, b, c, dense], reached


def test_runs_dataset_has_the_first_reward_after_the_step_0_evaluation(tmp_path: Path):
    runs, reached = _first_reward_runs()
    docs = _derived_export(tmp_path, runs, reached)
    rows = {r["arm"]: r for r in docs["runs"]["rows"]}
    a = rows["maze/walk[p_task=0.5]/rnd"]
    assert (a["first_reward_applicable"], a["reward_at_start"]) == (True, True)
    assert a["first_reward_after_start"] == 10_000
    b = rows["maze/walk[p_task=0.5]/random"]
    assert (b["reward_at_start"], b["first_reward_after_start"]) == (False, 15_000)
    uniform = rows["maze/uniform/-"]
    assert (uniform["reward_at_start"], uniform["first_reward_after_start"]) == (
        True,
        None,
    )
    dense = rows["claw/uniform/-"]
    assert dense["first_reward_applicable"] is False
    assert (
        dense["reward_at_start"] is None and dense["first_reward_after_start"] is None
    )


def test_arm_rounds_has_the_corrected_first_reward_medians(tmp_path: Path):
    walk = walk_runs("rnd", SEP_HIGH)
    runs = [*(_d(r) for r in uniform_runs(SEP_LOW)), *(_d(r) for r in walk)]
    reached: dict[str, list[float | None]] = {
        runs[3].wandb_id: [1.0, 0.0, 1.0, 1.0, 1.0],  # 10,000
        runs[4].wandb_id: [0.0, 0.0, 0.0, 0.0, 1.0],  # 20,000
        runs[5].wandb_id: [1.0, 0.0, 0.0, 0.0, 0.0],  # never after the start
    }
    docs = _derived_export(tmp_path, runs, reached)
    row = one_row(docs["arm_rounds"]["rows"], arm=WALK)
    assert row["first_reward_applicable"] is True
    assert (row["first_reward_after_start"], row["first_reward_after_start_seeds"]) == (
        15_000,
        2,
    )
    assert row["reward_at_start_share"] == pytest.approx(2 / 3)
    assert row["reward_at_start_share_seeds"] == 3
    # Uniform's curves have no reached share at all: nothing is known, nothing is made up.
    uniform = one_row(docs["arm_rounds"]["rows"], arm="maze/uniform/-")
    assert uniform["reward_at_start_share"] is None
    assert uniform["reward_at_start_share_seeds"] == 0
    assert uniform["first_reward_applicable"] is None
    assert uniform["first_reward_after_start"] is None
    per_run = [r for r in docs["runs"]["rows"] if r["arm"] == "maze/uniform/-"]
    assert {r["first_reward_applicable"] for r in per_run} == {None}
    text = _meta(docs["arm_rounds"])["Columns the export adds"]["value"]
    assert "`first_reward_after_start`" in text and "`reward_at_start_share`" in text


def test_first_reward_does_not_apply_to_a_dense_group(tmp_path: Path):
    runs = [_d(r) for r in uniform_runs(SEP_LOW, task="claw")]
    reached: dict[str, list[float | None]] = {r.wandb_id: [1.0] * 5 for r in runs}
    docs = _derived_export(tmp_path, runs, reached)
    (row,) = docs["arm_rounds"]["rows"]
    assert row["first_reward_applicable"] is False
    assert row["first_reward_after_start"] is None
    assert row["first_reward_after_start_seeds"] == 0
    assert row["reward_at_start_share"] is None


def test_first_reward_step_meta_says_seeds_without_a_reward_are_left_out(exported):
    _, docs = exported
    text = _meta(docs["arm_rounds"])["Columns the export adds"]["value"]
    line = next(x for x in text.split("\n") if x.startswith("`first_reward_step`"))
    assert (
        "never" in line and "left out" in line and "`first_reward_step_seeds`" in line
    )


def test_pruning_audit_says_whether_the_round_1_tie_breakers_could_tell_arms_apart(
    tmp_path: Path,
):
    runs, reached = _first_reward_runs()
    # What train.py stored: reached and 0 steps for the two runs with reward at step 0.
    stored = {
        "maze/uniform/-": (1.0, 0.0),
        "maze/walk[p_task=0.5]/rnd": (1.0, 0.0),
        "maze/walk[p_task=0.5]/random": (1.0, 15_000.0),
        "maze/walk[p_task=0.5]/slope": (1.0, 5_000.0),
        "claw/uniform/-": (1.0, 0.0),
    }
    runs = [
        dataclasses.replace(
            r,
            reached_reward=stored[r.arm_label or ""][0],
            steps_to_first_reward=stored[r.arm_label or ""][1],
        )
        for r in runs
    ]
    docs = _derived_export(tmp_path, runs, reached)
    maze = one_row(docs["pruning_audit"]["rows"], group="maze")
    assert maze["r0_arms"] == 4
    assert maze["r0_auc_tied_arms"] == 3  # the three arms at AUC 0
    assert maze["r0_tied_reward_at_start_share"] == pytest.approx(2 / 3)
    assert maze["r0_tied_distinct_tiebreaks"] == 2  # (1, 0 steps) twice, (1, 15,000)
    # They did order the tied arms, on a signal most of whose runs got from step 0.
    assert maze["r0_tiebreak"] == "misleading"
    claw = one_row(docs["pruning_audit"]["rows"], group="claw")
    assert (claw["r0_auc_tied_arms"], claw["r0_tiebreak"]) == (0, "not needed")
    assert claw["r0_tied_reward_at_start_share"] is None
    meta = _meta(docs["pruning_audit"])
    text = meta["Columns the export adds"]["value"]
    line = next(x for x in text.split("\n") if x.startswith("`r0_tiebreak`"))
    for verdict in ("not needed", "uninformative", "misleading", "informative"):
        assert f"`{verdict}`" in line
    assert "def _tiebreak_columns" in meta["Export step"]["value"]


def test_pruning_tie_breakers_that_told_no_tied_arm_apart_are_uninformative(
    tmp_path: Path,
):
    runs, reached = _first_reward_runs()
    # Every run stored "reached at step 0": the tied arms have one and the same key.
    runs = [
        dataclasses.replace(r, reached_reward=1.0, steps_to_first_reward=0.0)
        for r in runs
    ]
    reached[runs[2].wandb_id] = [1.0, 0.0, 0.0, 0.25, 0.0]
    docs = _derived_export(tmp_path, runs, reached)
    maze = one_row(docs["pruning_audit"]["rows"], group="maze")
    assert maze["r0_auc_tied_arms"] == 3
    assert maze["r0_tied_reward_at_start_share"] == 1.0
    assert maze["r0_tied_distinct_tiebreaks"] == 1
    assert maze["r0_tiebreak"] == "uninformative"


def test_pruning_tie_breakers_are_informative_when_few_runs_start_with_reward(
    tmp_path: Path,
):
    runs, reached = _first_reward_runs()
    reached[runs[0].wandb_id] = [0.0, 0.0, 0.0, 0.0, 0.0]
    reached[runs[1].wandb_id] = [0.0, 0.0, 0.5, 1.0, 1.0]
    # Stored as the evaluations say: uniform never reached it, `rnd` first at 10,000.
    runs[0] = dataclasses.replace(
        runs[0], reached_reward=0.0, steps_to_first_reward=None
    )
    runs[1] = dataclasses.replace(
        runs[1], reached_reward=1.0, steps_to_first_reward=10_000.0
    )
    runs[2] = dataclasses.replace(
        runs[2], reached_reward=1.0, steps_to_first_reward=15_000.0
    )
    docs = _derived_export(tmp_path, runs, reached)
    maze = one_row(docs["pruning_audit"]["rows"], group="maze")
    assert maze["r0_tied_reward_at_start_share"] == 0.0
    assert maze["r0_tied_distinct_tiebreaks"] == 3  # never, at 10,000, at 15,000
    assert maze["r0_tiebreak"] == "informative"


def _quantity_runs() -> list[RunRecord]:
    """maze, final round. `ball/slope` and `ball/rnd` (a side model) with three seeds each,
    uniform, `buffer_scored`, `own_success` and `phased`."""
    uniform = [
        _d(r, wall_s=w, env_steps_total=20_000.0)
        for r, w in zip(uniform_runs(SEP_LOW), (10.0, 10.0, 10.0), strict=True)
    ]
    plain = [
        _d(
            r,
            {
                "method/replaced_total": replaced,
                "method/fallback_total": fallback,
                "method/buffer_size": 100,
                "ppo/n_minibatches": minibatches,
                "ppo/kl_stopped": stopped,
                "ic/success": ic,
            },
            wall_s=w,
            env_steps_total=20_000.0,
        )
        for r, replaced, fallback, minibatches, stopped, ic, w in zip(
            arm_runs("ball", "slope", SEP_HIGH, method_kw=HALF),
            (0, 200, 400),
            (0, 50, 200),
            (20, 10, 5),
            (0, 1, 1),
            (0.9, 0.9, 0.9),
            (20.0, 20.0, 40.0),
            strict=True,
        )
    ]
    side = [
        _d(r, wall_s=w, env_steps_total=20_000.0)
        for r, w in zip(
            arm_runs("ball", "rnd", SEP_HIGH, method_kw=HALF),
            (22.0, 33.0, 44.0),
            strict=True,
        )
    ]
    # 64 slots at p_task 0.5, all the draws on 16 of them: H = ln 2 + 0.5 * ln 16.
    entropy = math.log(2) + 0.5 * math.log(16)
    scored = [
        _d(r, {"ic/sampling_entropy": entropy, "method/buffer_size": 64})
        for r in arm_runs("buffer_scored", "slope", [0.5, 0.6], method_kw=HALF)
    ]
    own = [
        _d(r, {"method/trajectories": t})
        for r, t in zip(
            arm_runs("own_success", None, [0.5, 0.6, 0.7], method_kw=HALF),
            (0, 0, 3),
            strict=True,
        )
    ]
    phased = [
        _d(r, {"method/phase": ph})
        for r, ph in zip(
            arm_runs("phased", None, [0.5, 0.6], method_kw=HALF), (0, 1), strict=True
        )
    ]
    return [*uniform, *plain, *side, *scored, *own, *phased]


@pytest.fixture
def quantities(tmp_path: Path) -> dict[str, dict[str, Any]]:
    return _derived_export(tmp_path, _quantity_runs(), {})


def test_arm_rounds_has_whole_run_throughput(quantities):
    row = one_row(quantities["arm_rounds"]["rows"], arm="maze/ball[p_task=0.5]/slope")
    # 20,000 steps in 20, 20 and 40 s: 1,000, 1,000 and 500 steps a second.
    assert (row["env_steps_per_s"], row["env_steps_per_s_seeds"]) == (1000.0, 3)


def test_arm_rounds_has_turnover_fallback_and_never_replaced(quantities):
    rows = quantities["arm_rounds"]["rows"]
    row = one_row(rows, arm="maze/ball[p_task=0.5]/slope")
    assert (row["turnover"], row["turnover_seeds"]) == (2.0, 3)  # median of 0, 2 and 4
    assert row["never_replaced_share"] == pytest.approx(1 / 3)
    assert row["never_replaced_share_seeds"] == 3
    # 50 / 200 and 200 / 400; the seed with no replacement has no fallback share.
    assert (row["fallback_share"], row["fallback_share_seeds"]) == (0.375, 2)
    uniform = one_row(rows, arm="maze/uniform/-")
    assert uniform["turnover"] is None and uniform["never_replaced_share"] is None


def test_arm_rounds_has_update_completion_and_the_kl_stopped_share(quantities):
    row = one_row(quantities["arm_rounds"]["rows"], arm="maze/ball[p_task=0.5]/slope")
    # 20, 10 and 5 of the 20 minibatches of a full update.
    assert (row["update_completion"], row["update_completion_seeds"]) == (0.5, 3)
    assert row["kl_stopped_share"] == pytest.approx(2 / 3)
    assert row["kl_stopped_share_seeds"] == 3


def test_arm_rounds_has_the_transfer_gap(quantities):
    row = one_row(quantities["arm_rounds"]["rows"], arm="maze/ball[p_task=0.5]/slope")
    # ic/success 0.9 against final eval success 0.7, 0.8 and 0.9.
    assert row["transfer_gap"] == pytest.approx(0.1) and row["transfer_gap_seeds"] == 3


def test_arm_rounds_has_the_effective_pool_share_for_weighted_pools_only(quantities):
    rows = quantities["arm_rounds"]["rows"]
    scored = one_row(rows, arm="maze/buffer_scored[p_task=0.5]/slope")
    assert scored["effective_pool_share"] == pytest.approx(0.25)
    assert scored["effective_pool_share_seeds"] == 2
    ball = one_row(rows, arm="maze/ball[p_task=0.5]/slope")
    assert (
        ball["effective_pool_share"] is None and ball["effective_pool_share_seeds"] == 0
    )
    text = _meta(quantities["arm_rounds"])["Columns the export adds"]["value"]
    line = next(x for x in text.split("\n") if x.startswith("`effective_pool_share`"))
    for method in ("buffer_scored", "visited_count", "own_success", "phased"):
        assert method in line
    assert "uniformly" in line  # why it is null for the other methods
    # own_success in frontier order: few candidates over all stored states reads low.
    assert "frontier" in line and "reads low" in line


def test_arm_rounds_has_the_share_of_inert_seeds(quantities):
    rows = quantities["arm_rounds"]["rows"]
    own = one_row(rows, arm="maze/own_success[p_task=0.5]/-")
    assert own["inert_share"] == pytest.approx(2 / 3) and own["inert_share_seeds"] == 3
    phased = one_row(rows, arm="maze/phased[p_task=0.5]/-")
    assert (phased["inert_share"], phased["inert_share_seeds"]) == (0.5, 2)
    assert one_row(rows, arm="maze/uniform/-")["inert_share"] is None


def test_arm_rounds_has_the_side_model_premium_against_the_same_methods_other_scores(
    quantities,
):
    rows = quantities["arm_rounds"]["rows"]
    side = one_row(rows, arm="maze/ball[p_task=0.5]/rnd")
    # Its median wall time, 33 s, over the 20 s of `ball` under `slope`, which has none.
    assert (side["side_model"], side["side_premium"]) == ("rnd", pytest.approx(1.65))
    plain = one_row(rows, arm="maze/ball[p_task=0.5]/slope")
    assert plain["side_model"] is None and plain["side_premium"] is None
    text = _meta(quantities["arm_rounds"])["Columns the export adds"]["value"]
    line = next(x for x in text.split("\n") if x.startswith("`side_premium`"))
    for name in ("rnd", "success_classifier", "step_distance"):
        assert name in line


def test_side_premium_is_none_without_a_score_to_compare_with(tmp_path: Path):
    runs = [
        _d(r, wall_s=30.0) for r in arm_runs("ball", "rnd", SEP_HIGH, method_kw=HALF)
    ]
    runs += [_d(r, wall_s=10.0) for r in uniform_runs(SEP_LOW)]
    # `walk` has a plain score, but it is another method: no comparison for `ball`.
    runs += [_d(r, wall_s=10.0) for r in walk_runs("slope", SEP_HIGH)]
    docs = _derived_export(tmp_path, runs, {})
    row = one_row(docs["arm_rounds"]["rows"], arm="maze/ball[p_task=0.5]/rnd")
    assert row["side_model"] == "rnd" and row["side_premium"] is None


def test_wall_vs_uniform_compares_within_the_same_group_and_round(tmp_path: Path):
    """Uniform runs at two rounds and in two groups, each at its own wall time: the ratio
    must use the uniform of the arm's own group and round, never a pooled one."""
    cells = {
        ("maze", 1): 10.0,
        ("maze", 2): 40.0,
        ("claw", 1): 100.0,
        ("claw", 2): 400.0,
    }
    runs: list[RunRecord] = []
    for (task, round), wall in cells.items():
        runs += [
            _d(r, wall_s=wall) for r in uniform_runs(SEP_LOW, task=task, round=round)
        ]
        runs += [
            _d(r, wall_s=3 * wall)
            for r in walk_runs("rnd", SEP_HIGH, task=task, round=round)
        ]
    docs = _derived_export(tmp_path, runs, {})
    rows = docs["arm_rounds"]["rows"]
    for (task, round), wall in cells.items():
        row = one_row(rows, arm=f"{task}/walk[p_task=0.5]/rnd", round=round)
        assert row["uniform_wall_s"] == wall, (task, round)
        assert row["uniform_wall_s_seeds"] == 3
        assert row["wall_vs_uniform"] == pytest.approx(3.0), (task, round)


def test_arm_rounds_meta_reports_the_wall_time_spread_of_uniform_it_computed(
    tmp_path: Path,
):
    # maze: uniform at 9, 10 and 11 s (cv = 1 / 10); claw: 80 and 120 s (cv = 28.28 / 100).
    runs = [
        _d(r, wall_s=w)
        for r, w in zip(uniform_runs(SEP_LOW), (9.0, 10.0, 11.0), strict=True)
    ]
    runs += [
        _d(r, wall_s=w)
        for r, w in zip(
            uniform_runs([0.1, 0.2], task="claw"), (80.0, 120.0), strict=True
        )
    ]
    runs += [
        _d(r, wall_s=5.0) for r in uniform_runs([0.3], task="arm_sparse")
    ]  # one run
    # A uniform run with no wall time is not a run the reference rests on.
    runs += [_d(r, wall_s=None) for r in uniform_runs([0.3], task="pendulum_sparse")]
    docs = _derived_export(tmp_path, runs, {})
    text = _meta(docs["arm_rounds"])["Wall-time spread of uniform"]["value"]
    median_cv = (0.1 + math.sqrt(800) / 100) / 2
    assert f"{100 * median_cv:.1f}%" in text  # 19.1%
    assert "2 group-round cells" in text
    assert "1 cell has a single uniform run" in text
    assert "1 cell has none" in text
    assert "9%" not in _meta(docs["arm_rounds"])["Columns the export adds"]["value"]


def test_wall_time_spread_says_so_when_no_cell_has_two_uniform_runs(tmp_path: Path):
    runs = [_d(r, wall_s=10.0) for r in uniform_runs([0.3])]
    docs = _derived_export(tmp_path, runs, {})
    text = _meta(docs["arm_rounds"])["Wall-time spread of uniform"]["value"]
    assert "cannot be estimated" in text


def _wall_runs() -> list[RunRecord]:
    """One seed each: uniform (10 s, ends at 0.4), a walk arm twice as slow (20 s, ends at
    0.8) and one twice as fast (5 s, ends at 0.8)."""
    return [
        _d(uniform_runs([0.2])[0], wall_s=10.0, final_success=0.4),
        _d(walk_runs("rnd", [0.4])[0], wall_s=20.0, final_success=0.8),
        _d(walk_runs("slope", [0.4])[0], wall_s=5.0, final_success=0.8),
    ]


def test_auc_equal_wall_scores_every_run_over_uniforms_median_wall_time(tmp_path: Path):
    runs = _wall_runs()
    docs = _derived_export(tmp_path, runs, {r.wandb_id: [None] * 5 for r in runs})
    rows = {r["arm"]: r for r in docs["arm_rounds"]["rows"]}
    uniform = rows["maze/uniform/-"]
    # As fast as itself: the plain area under its ramp to 0.4.
    assert uniform["auc_equal_wall"] == pytest.approx(0.2)
    assert (uniform["auc_equal_wall_seeds"], uniform["uniform_wall_s"]) == (1, 10.0)
    # Twice as slow: only the first half of its ramp, 0 to 0.4, fits in 10 s.
    slow = rows["maze/walk[p_task=0.5]/rnd"]
    assert slow["auc_equal_wall"] == pytest.approx(0.2)
    assert slow["iqm_auc"] == 0.4  # the AUC over env steps stays beside it
    # Twice as fast: its ramp to 0.8 in 5 s (area 2), then 0.8 held for 5 s (area 4).
    fast = rows["maze/walk[p_task=0.5]/slope"]
    assert fast["auc_equal_wall"] == pytest.approx(0.6)
    per_run = {r["arm"]: r["auc_equal_wall"] for r in docs["runs"]["rows"]}
    assert per_run["maze/walk[p_task=0.5]/slope"] == pytest.approx(0.6)


def test_auc_equal_wall_is_the_iqm_over_the_ok_seeds(tmp_path: Path):
    uniform = [_d(r, wall_s=10.0, final_success=0.4) for r in uniform_runs(SEP_LOW)]
    finals = (0.2, 0.4, 0.6, 0.8, 1.0)
    walk = [
        _d(r, wall_s=10.0, final_success=f)
        for r, f in zip(walk_runs("rnd", [0.5] * 5), finals, strict=True)
    ]
    runs = [*uniform, *walk]
    docs = _derived_export(tmp_path, runs, {r.wandb_id: [None] * 5 for r in runs})
    row = one_row(docs["arm_rounds"]["rows"], arm=WALK)
    # Per seed half the final success: 0.1 ... 0.5. The IQM of five keeps the middle three.
    assert row["auc_equal_wall"] == pytest.approx(iqm(np.asarray(finals) / 2))
    assert row["auc_equal_wall_seeds"] == 5


def test_auc_equal_wall_is_none_without_uniform_or_a_wall_time(tmp_path: Path):
    runs = [_d(r, wall_s=10.0) for r in walk_runs("rnd", SEP_HIGH)]
    runs += [_d(r, wall_s=None) for r in walk_runs("slope", SEP_HIGH, task="claw")]
    runs += [_d(r, wall_s=10.0) for r in uniform_runs(SEP_LOW, task="claw")]
    docs = _derived_export(tmp_path, runs, {r.wandb_id: [None] * 5 for r in runs})
    rows = docs["arm_rounds"]["rows"]
    no_uniform = one_row(rows, arm=WALK)
    assert (
        no_uniform["auc_equal_wall"] is None and no_uniform["auc_equal_wall_seeds"] == 0
    )
    no_wall = one_row(rows, arm="claw/walk[p_task=0.5]/slope")
    assert no_wall["auc_equal_wall"] is None


def test_auc_equal_wall_meta_says_it_is_an_approximation(quantities):
    text = _meta(quantities["arm_rounds"])["Columns the export adds"]["value"]
    line = next(x for x in text.split("\n") if x.startswith("`auc_equal_wall`"))
    assert "approximation" in line and "constant cost per step" in line
    assert "start-up" in line and "`_runtime`" in line
    runs_text = _meta(quantities["runs"])["Columns the export adds"]["value"]
    assert "`auc_equal_wall`" in runs_text and "`first_reward_after_start`" in runs_text


def test_the_number_of_uniform_runs_behind_the_reference_is_exported(tmp_path: Path):
    """`uniform_wall_s`, `wall_vs_uniform` and `auc_equal_wall` rest on uniform's ok runs of
    the cell; a reader must see when that is a single run."""
    runs = _wall_runs()  # maze: one uniform run
    runs += [
        _d(r, wall_s=w)
        for r, w in zip(
            uniform_runs(SEP_LOW, task="claw"), (8.0, 10.0, 30.0), strict=True
        )
    ]
    runs += [_d(r, wall_s=20.0) for r in walk_runs("rnd", SEP_HIGH, task="claw")]
    runs += [
        _d(r, wall_s=20.0) for r in walk_runs("rnd", SEP_HIGH, task="arm_sparse")
    ]  # no uniform
    docs = _derived_export(tmp_path, runs, {r.wandb_id: [None] * 5 for r in runs})
    arms = {r["arm"]: r for r in docs["arm_rounds"]["rows"]}
    one = arms["maze/walk[p_task=0.5]/rnd"]
    assert (one["uniform_wall_s"], one["uniform_wall_s_seeds"]) == (10.0, 1)
    assert arms["maze/uniform/-"]["uniform_wall_s_seeds"] == 1
    three = arms["claw/walk[p_task=0.5]/rnd"]
    assert (three["uniform_wall_s"], three["uniform_wall_s_seeds"]) == (10.0, 3)
    none = arms["arm_sparse/walk[p_task=0.5]/rnd"]
    assert (none["uniform_wall_s"], none["uniform_wall_s_seeds"]) == (None, 0)
    assert none["wall_vs_uniform"] is None and none["auc_equal_wall"] is None
    per_run = {r["wandb_id"]: r for r in docs["runs"]["rows"]}
    for run in runs:
        row = per_run[run.wandb_id]
        arm = arms[run.arm_label]
        assert row["uniform_wall_s"] == arm["uniform_wall_s"]
        assert row["uniform_wall_s_seeds"] == arm["uniform_wall_s_seeds"]
    for doc in (docs["arm_rounds"], docs["runs"]):
        text = _meta(doc)["Columns the export adds"]["value"]
        line = next(
            x for x in text.split("\n") if x.startswith("`uniform_wall_s_seeds`")
        )
        assert "single run" in line


def test_an_arm_round_with_no_ok_run_has_no_first_reward_applicability(tmp_path: Path):
    failed = _d(make_run("walk", "rnd", method_kw=HALF, seed=0, status="not_ok"))
    runs = [*(_d(r) for r in uniform_runs(SEP_LOW)), failed]
    docs = _derived_export(tmp_path, runs, {})
    row = one_row(docs["arm_rounds"]["rows"], arm=WALK)
    assert row["seeds_ok"] == 0
    assert row["first_reward_applicable"] is None


def test_arm_rounds_reads_runs_that_log_the_share_and_no_entropy(tmp_path):
    # Since task 20 a run logs `method/effective_pool_share` and neither
    # `ic/sampling_entropy` nor `ic/never_succeeded_share`: the export reads the share as
    # logged and leaves the two old columns empty.
    runs = [
        _d(r, {"method/effective_pool_share": share, "method/buffer_size": 64})
        for r, share in zip(
            arm_runs("buffer_scored", "slope", [0.5, 0.6], method_kw=HALF),
            (0.2, 0.4),
            strict=True,
        )
    ]

    row = one_row(
        _derived_export(tmp_path, runs, {})["arm_rounds"]["rows"],
        arm="maze/buffer_scored[p_task=0.5]/slope",
    )

    assert row["effective_pool_share"] == pytest.approx(0.3)
    assert row["effective_pool_share_seeds"] == 2
    for column in ("end_ic_sampling_entropy", "end_ic_never_succeeded_share"):
        assert row[column] is None and row[f"{column}_seeds"] == 0


# --- the dashboard reads the first sweep's summary keys -------------------------------------------


def _with_one_v2_run(path: Path) -> sqlite3.Connection:
    runs = _small_runs()
    runs[0] = dataclasses.replace(
        runs[0], summary_json=json.dumps(rung0_payload()["summary"])
    )
    return _database(path, runs)


def test_export_reads_a_database_with_current_summaries(tmp_path: Path):
    # The current train.py writes `reached_success` and `steps_to_first_success` (schema v2;
    # the step-0 evaluation does not count); the runs dataset reads them for such a run.
    conn = _with_one_v2_run(tmp_path / "s.sqlite")
    files = export_datasets(conn, tmp_path / "out")
    runs = {f.id: _load(f.path) for f in files}["runs"]["rows"]
    v2 = one_row(runs, wandb_id=_small_runs()[0].wandb_id)
    assert (v2["reached"], v2["steps_to_first"]) == (1.0, 4096.0)


def test_export_reads_the_first_sweeps_summaries_in_the_same_columns(tmp_path: Path):
    runs = [
        dataclasses.replace(r, reached_reward=1.0, steps_to_first_reward=2048.0)
        for r in _small_runs()
    ]
    files = export_datasets(_database(tmp_path / "s.sqlite", runs), tmp_path / "out")
    row = {f.id: _load(f.path) for f in files}["runs"]["rows"][0]
    assert (row["reached"], row["steps_to_first"]) == (1.0, 2048.0)
    # The first sweep's own columns are not exported under their old names any more.
    for gone in ("reached_reward", "steps_to_first_reward", "ever_succeeded_share"):
        assert gone not in row, gone


def test_cli_dashboard_exports_a_database_with_current_summaries(tmp_path: Path):
    _with_one_v2_run(tmp_path / "s.sqlite").close()
    out = tmp_path / "ds"
    argv = ["dashboard", "--db", str(tmp_path / "s.sqlite"), "--out", str(out)]
    assert cli.main(argv) == 0
    assert (out / "runs.json").exists()


# --- the standalone site (sweep-results site) ------------------------------------------------------


def _page_datasets() -> set[str]:
    """The datasets the page reads: table and mark sources, dash.data, drawTable and calc
    inputs, less the calcs themselves."""
    calcs = set(re.findall(r"dash\.calc\('([a-z_0-9]+)'", APP))
    used = {
        s
        for group in re.findall(r'data-source="([^"]+)"', INDEX)
        for s in group.split()
    }
    used |= set(re.findall(r"dash\.data\('([a-z_0-9]+)'", APP))
    used |= set(re.findall(r"drawTable\(el, '([a-z_0-9]+)'", APP))
    for args in re.findall(r"ready\(el, ([^)]*)\)", APP):
        used |= set(re.findall(r"'([a-z_0-9]+)'", args))
    for body in re.findall(r"inputs: \[([^\]]*)\]", APP):
        used |= set(re.findall(r"'([a-z_0-9]+)'", body))
    return used - calcs


def test_the_site_ships_every_dataset_the_page_reads_and_no_other():
    from resetsweep.results.dashboard.site import SITE_DATASETS

    assert set(SITE_DATASETS) == _page_datasets()


def test_write_site_makes_a_self_contained_static_folder(tmp_path: Path):
    from resetsweep.results.dashboard.site import SITE_DATASETS, write_site

    conn = _database(tmp_path / "s.sqlite", _small_runs())
    out = tmp_path / "site"
    write_site(conn, out)
    names = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert names == {
        "index.html",
        "app.js",
        "standalone.js",
        "standalone.css",
        *(f"data/{d}.json" for d in SITE_DATASETS),
    }
    page = (out / "index.html").read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>")
    assert '<meta charset="utf-8">' in page and 'name="viewport"' in page
    assert "<title>Reset-curriculum sweep results</title>" in page
    # d3 pinned to one version; the runtime before the page's own script.
    assert re.search(
        r'src="https://cdnjs\.cloudflare\.com/ajax/libs/d3/7\.\d+\.\d+/d3\.min\.js"',
        page,
    )
    assert page.index('src="standalone.js"') < page.index('src="app.js"')
    assert '<div id="dash-root">' in page and 'id="leaders-table"' in page
    assert (out / "app.js").read_text(encoding="utf-8") == APP
    rows = json.loads(
        (out / "data" / "leaderboard_r2.json").read_text(encoding="utf-8")
    )["rows"]
    assert rows  # the export's own rows


def test_write_site_removes_datasets_an_earlier_build_left(tmp_path: Path):
    from resetsweep.results.dashboard.site import write_site

    conn = _database(tmp_path / "s.sqlite", _small_runs())
    out = tmp_path / "site"
    (out / "data").mkdir(parents=True)
    (out / "data" / "cost.json").write_text("{}", encoding="utf-8")  # a removed view's
    (out / "notes.txt").write_text("mine", encoding="utf-8")  # not the site's to delete
    write_site(conn, out)
    assert not (out / "data" / "cost.json").exists()
    assert (out / "notes.txt").read_text(encoding="utf-8") == "mine"


def test_cli_site_writes_the_folder(tmp_path: Path):
    _database(tmp_path / "s.sqlite", _small_runs()).close()
    out = tmp_path / "site"
    assert (
        cli.main(["site", "--db", str(tmp_path / "s.sqlite"), "--out", str(out)]) == 0
    )
    assert (out / "index.html").exists() and (out / "data" / "runs.json").exists()
