from pathlib import Path
from typing import Any

import pytest
from test_dashboard import _database, _small_runs  # pyright: ignore[reportPrivateUsage]

from resetsweep.results.common import ROUND_NAMES
from resetsweep.results.report_tables import (
    REPORT_TABLES,
    fill_markers,
    table_markdown,
)
from resetsweep.results.store import read_result_tables

OPEN = "<!-- table:{} -->"
CLOSE = "<!-- /table -->"


def test_fill_markers_idempotent() -> None:
    text = f"intro\n{OPEN.format('a')}\nold\n{CLOSE}\nmid\n{OPEN.format('b')}{CLOSE}\nend\n"
    once = fill_markers(text, {"a": "| A |", "b": "| B |"})
    assert "old" not in once
    assert "| A |" in once and "| B |" in once
    assert once.startswith("intro\n") and once.endswith("\nend\n")
    assert fill_markers(once, {"a": "| A |", "b": "| B |"}) == once


def test_unknown_marker_raises() -> None:
    text = f"{OPEN.format('nope')}\n{CLOSE}"
    with pytest.raises(ValueError, match="nope"):
        fill_markers(text, {"a": "x"})


def test_unclosed_marker_raises() -> None:
    with pytest.raises(ValueError, match="unclosed"):
        fill_markers(f"{OPEN.format('a')}\nbody", {"a": "x"})
    with pytest.raises(ValueError, match="unclosed"):
        fill_markers(f"{OPEN.format('a')}\n{OPEN.format('a')}\n{CLOSE}", {"a": "x"})


def test_table_markdown_formats_and_escapes_pipes() -> None:
    rows: list[dict[str, Any]] = [
        {"name": "a|b", "x": 0.123456, "p": 0.0123456, "n": 3, "r": 2, "none": None},
        {"name": "c", "x": None, "p": 1e-7, "n": 4, "r": 0, "none": None},
    ]
    cols = [
        ("name", "Name"),
        ("x", "X"),
        ("p", "p"),
        ("n", "N"),
        ("r", "Round"),
        ("none", "Nothing"),
    ]
    out = table_markdown(
        rows, cols, fmt={"x": "dec3", "p": "p3", "n": "int", "r": "round"}
    ).splitlines()
    assert out[0] == "| Name | X | p | N | Round | Nothing |"
    assert out[1] == "| --- | --- | --- | --- | --- | --- |"
    assert out[2] == f"| a\\|b | 0.123 | 0.0123 | 3 | {ROUND_NAMES[2]} | — |"
    assert out[3] == f"| c | — | 1.00e-07 | 4 | {ROUND_NAMES[0]} | — |"


def test_table_markdown_caps_rows_and_says_how_many_more() -> None:
    rows = [{"i": i} for i in range(45)]
    out = table_markdown(rows, [("i", "i")], fmt={"i": "int"}).splitlines()
    assert len([x for x in out if x.startswith("| ") and x[2].isdigit()]) == 40
    assert out[-1] == "… 5 more rows in the dashboard"


def test_table_markdown_rejects_unknown_format() -> None:
    with pytest.raises(ValueError, match="bogus"):
        table_markdown([{"a": 1}], [("a", "A")], fmt={"a": "bogus"})


@pytest.fixture
def tables(tmp_path: Path) -> dict[str, list[dict[str, Any]]]:
    conn = _database(tmp_path / "s.sqlite", _small_runs())
    return read_result_tables(conn)


def test_report_tables_names() -> None:
    assert set(REPORT_TABLES) == {
        "headline",
        "overall",
        "controls",
        "p_task",
        "dense",
        "pruning",
        "cost",
        "funnel",
    }


def test_every_report_table_renders_with_a_caption_and_header(
    tables: dict[str, list[dict[str, Any]]],
) -> None:
    for name, build in REPORT_TABLES.items():
        text = build(tables)
        lines = text.splitlines()
        assert lines[0].startswith("Table: "), name
        assert any(line.startswith("| ---") for line in lines), name


def test_headline_shows_seeds_evidence_statuses_and_round_names(
    tables: dict[str, list[dict[str, Any]]],
) -> None:
    text = REPORT_TABLES["headline"](tables)
    header = next(line for line in text.splitlines() if line.startswith("| Group"))
    for word in ("Seeds", "IQM", "Evidence", "Statuses", "Verdict"):
        assert word in header
    assert ROUND_NAMES[2] in text
    assert ROUND_NAMES[0] not in text


def test_controls_hold_only_score_contrasts_and_p_task_only_p_task(
    tables: dict[str, list[dict[str, Any]]],
) -> None:
    assert "p_task" not in REPORT_TABLES["controls"](tables).split("\n\n", 1)[1]
    assert REPORT_TABLES["p_task"](tables).count("\n| ") >= 2


def test_missing_analysis_table_is_a_clear_error() -> None:
    with pytest.raises(ValueError, match="analyse"):
        REPORT_TABLES["headline"]({})
