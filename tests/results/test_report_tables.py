import copy
from pathlib import Path
from typing import Any

import pytest
from test_dashboard import _database, _small_runs  # pyright: ignore[reportPrivateUsage]

from resetsweep.results.common import ROUND_NAMES
from resetsweep.results.report_tables import (
    REPORT_TABLES,
    fill_markers,
    marker_names,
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
    assert out[-2] == ""


def test_table_markdown_rejects_unknown_format() -> None:
    with pytest.raises(ValueError, match="bogus"):
        table_markdown([{"a": 1}], [("a", "A")], fmt={"a": "bogus"})


@pytest.fixture(scope="module")
def _shared_tables(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, list[dict[str, Any]]]:
    """Built once per module (the database costs ~0.3 s); tests get a deep copy."""
    conn = _database(tmp_path_factory.mktemp("tables") / "s.sqlite", _small_runs())
    return read_result_tables(conn)


@pytest.fixture
def tables(
    _shared_tables: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    return copy.deepcopy(_shared_tables)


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


# --- fix round 1 ------------------------------------------------------------------------------


def _parse(text: str) -> tuple[list[str], list[list[str]]]:
    lines = [x for x in text.splitlines() if x.startswith("| ")]
    cells = [[c.strip() for c in x.strip("|").split(" | ")] for x in lines]
    return [c.strip() for c in cells[0]], cells[2:]


def _column(text: str, header: str) -> list[str]:
    head, body = _parse(text)
    i = head.index(header)
    return [row[i] for row in body]


VERDICT_TABLES = ["headline", "controls", "dense"]


@pytest.mark.parametrize("name", VERDICT_TABLES)
def test_inferred_statuses_never_render_a_claim(
    tables: dict[str, list[dict[str, Any]]], name: str
) -> None:
    text = REPORT_TABLES[name](tables)
    claims = _column(text, "Claim")
    assert claims and "yes" not in claims
    assert "A verdict is a finding only where Claim is yes." in text
    assert any(v not in ("—", "") for v in _column(text, "Verdict"))


def test_p_task_table_states_the_claim_rule_even_without_rows(
    tables: dict[str, list[dict[str, Any]]],
) -> None:
    text = REPORT_TABLES["p_task"](tables)
    assert "A verdict is a finding only where Claim is yes." in text
    assert "Claim" in _parse(text)[0]


def test_every_table_labels_its_evidence_level(
    tables: dict[str, list[dict[str, Any]]],
) -> None:
    for name, build in REPORT_TABLES.items():
        head, _ = _parse(build(tables))
        assert "Evidence" not in head, name
        assert "Evidence level" in head, name


def _authoritative(
    tmp_path: Path, *, pruned: bool = False, finished: bool = True
) -> dict[str, list[dict[str, Any]]]:
    conn = _database(
        tmp_path / "a.sqlite", _small_runs(), authoritative=True, finished=finished
    )
    if pruned:
        conn.execute(
            "UPDATE state_arms SET status = 'pruned' WHERE arm_id LIKE '%walk%'"
        )
        conn.commit()
        from resetsweep.results.questions import analyse

        analyse(conn)
    return read_result_tables(conn)


@pytest.fixture(scope="module")
def _shared_authoritative(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, list[dict[str, Any]]]:
    """`_authoritative` with its defaults, built once per module; tests get a deep copy."""
    return _authoritative(tmp_path_factory.mktemp("authoritative"))


@pytest.fixture
def authoritative(
    _shared_authoritative: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    return copy.deepcopy(_shared_authoritative)


def test_authoritative_final_round_better_is_a_claim(
    authoritative: dict[str, list[dict[str, Any]]],
) -> None:
    text = REPORT_TABLES["controls"](authoritative)
    verdicts, claims = _column(text, "Verdict"), _column(text, "Claim")
    assert ("better", "yes") in zip(verdicts, claims, strict=True)


def test_contrast_with_a_non_live_arm_is_not_a_claim_and_shows_both_statuses(
    tmp_path: Path,
) -> None:
    text = REPORT_TABLES["controls"](_authoritative(tmp_path, pruned=True))
    assert "yes" not in _column(text, "Claim")
    # The verdict is still shown: it is the claim that is withheld.
    assert ("better", "no") in zip(
        _column(text, "Verdict"), _column(text, "Claim"), strict=True
    )
    head, _ = _parse(text)
    assert "A status" in head and "B status" in head
    assert "pruned" in _column(text, "A status")


def test_headline_has_one_row_per_group_and_says_why_a_group_has_no_leader(
    tables: dict[str, list[dict[str, Any]]],
) -> None:
    text = REPORT_TABLES["headline"](tables)
    groups = _column(text, "Group")
    assert sorted(groups) == sorted({r["group"] for r in tables["leaderboard_r2"]})
    by_group = dict(zip(groups, _column(text, "Note"), strict=True))
    assert "no arm beats uniform" in by_group["maze_trap"]
    assert (
        dict(zip(groups, _column(text, "Leading config"), strict=True))["maze_trap"]
        == "—"
    )


def test_pruning_headers_are_distinct_and_booleans_read_yes_no(
    tables: dict[str, list[dict[str, Any]]],
) -> None:
    text = REPORT_TABLES["pruning"](tables)
    head, body = _parse(text)
    assert len(head) == len(set(head))
    assert f"Arms ({ROUND_NAMES[0]} vs {ROUND_NAMES[1]})" in head
    assert set(_column(text, "Same leader")) <= {"yes", "no", "—"}
    assert body


def test_table_markdown_fails_loudly_on_a_wrong_key() -> None:
    with pytest.raises(KeyError, match="typo"):
        table_markdown([{"a": 1}], [("typo", "T")], fmt={})


@pytest.mark.parametrize(
    "opener", ["<!--table:a-->", "<!--   table :  a  -->", "<!-- table:a -->"]
)
def test_markers_match_loosely(opener: str) -> None:
    out = fill_markers(f"{opener}\nold\n<!--/table-->", {"a": "NEW"})
    assert "NEW" in out and "old" not in out
    assert marker_names(f"{opener}\n<!-- /table -->") == ["a"]


@pytest.mark.parametrize(
    ("text", "word"),
    [
        ("<!-- table:a\nbody\n<!-- /table -->", "malformed"),
        ("body\n<!-- /table -->", "stray"),
        ("<!-- table: -->\n<!-- /table -->", "malformed"),
        ("<!-- table:a -->\n<!-- /table -->\n<!-- /table -->", "stray"),
        ("<!-- table:a-b! -->\n<!-- /table -->", "a-b!"),
    ],
)
def test_markers_validate_strictly(text: str, word: str) -> None:
    with pytest.raises(ValueError, match=word):
        fill_markers(text, {"a": "x"})


# --- final-review fix wave, theme C -------------------------------------------------------------


@pytest.mark.parametrize("name", ["controls", "p_task"])
def test_contrast_captions_say_the_test_is_unpaired(
    tables: dict[str, list[dict[str, Any]]], name: str
) -> None:
    caption = REPORT_TABLES[name](tables).splitlines()[0]
    assert "paired by seed" not in caption
    assert "each arm's first k ok seeds; unpaired exact permutation test" in caption


def test_no_report_table_prints_the_raw_tier_word(
    tables: dict[str, list[dict[str, Any]]],
    authoritative: dict[str, list[dict[str, Any]]],
) -> None:
    finished = authoritative
    for name, build in REPORT_TABLES.items():
        for source in (tables, finished):
            assert "claim" not in _column(build(source), "Evidence level"), name


def test_evidence_cells_carry_the_readers_words(
    tmp_path: Path,
    tables: dict[str, list[dict[str, Any]]],
    authoritative: dict[str, list[dict[str, Any]]],
) -> None:
    def cells(source: dict[str, list[dict[str, Any]]]) -> set[tuple[str, str, str]]:
        text = REPORT_TABLES["controls"](source)
        return set(
            zip(
                _column(text, "Verdict"),
                _column(text, "Claim"),
                _column(text, "Evidence level"),
                strict=True,
            )
        )

    inferred = tables  # the same database: _small_runs, statuses inferred
    assert ("better", "no", "provisional (statuses inferred)") in cells(inferred)
    (tmp_path / "u").mkdir()
    unfinished = _authoritative(tmp_path / "u", finished=False)
    assert ("better", "no", "provisional (sweep unfinished)") in cells(unfinished)
    assert ("better", "yes", "can support a finding") in cells(authoritative)


def test_rows_without_a_verdict_have_an_empty_evidence_cell(
    tables: dict[str, list[dict[str, Any]]],
    authoritative: dict[str, list[dict[str, Any]]],
) -> None:
    for source in (tables, authoritative):
        text = REPORT_TABLES["headline"](source)
        rows = dict(
            zip(
                _column(text, "Group"),
                zip(
                    _column(text, "Verdict"),
                    _column(text, "Evidence level"),
                    strict=True,
                ),
                strict=True,
            )
        )
        assert rows["maze_trap"] == ("—", "")  # no leader: nothing was compared
        assert rows["maze"][1] != ""
        overall = REPORT_TABLES["overall"](source)
        assert set(_column(overall, "Evidence level")) == {
            ""
        }  # `overall` has no verdict
    # A descriptive table keeps its tier word: nothing in it is a finding.
    assert set(_column(REPORT_TABLES["funnel"](tables), "Evidence level")) == {
        "descriptive"
    }


def test_headline_caption_says_leading_and_shows_the_compared_seeds(
    tables: dict[str, list[dict[str, Any]]],
) -> None:
    text = REPORT_TABLES["headline"](tables)
    assert "best arm" not in text.lower()
    assert "Seeds compared (k)" in _parse(text)[0]


# --- final-review fix wave, theme D -------------------------------------------------------------


def _contrast(i: int, verdict: str, *, claim: bool) -> dict[str, Any]:
    return {
        "family": "p_task",
        "group": f"g{i:02d}",
        "method": "walk",
        "contrast": "p_task=0.2 v p_task=0.5",
        "round": 2,
        "a_iqm": 0.5,
        "a_n_iqm": 3,
        "b_iqm": 0.4,
        "b_n_iqm": 3,
        "mean_diff": 0.1,
        "p_bh": 0.1,
        "verdict": verdict,
        "claim": claim,
        "evidence": "claim",
        "statuses": "authoritative",
        "k": 3,
        "a_status": "final",
        "b_status": "final",
    }


_META = {
    "taken_at": "2026-11-27T10:00:00Z",
    "statuses_authoritative": 1,
    "sweep_finished": 1,
    "code_commit": "abc1234",
    "cross_check": "match",
    "mismatches": 0,
}


def test_a_capped_table_shows_claims_first_then_decided_verdicts() -> None:
    rows = [_contrast(i, "no clear difference", claim=False) for i in range(50)]
    rows[47] = _contrast(47, "worse", claim=True)
    rows[44] = _contrast(44, "better", claim=True)
    rows[49] = _contrast(49, "better", claim=False)  # decided, an arm not live
    rows[45] = _contrast(45, "worse", claim=False)
    text = REPORT_TABLES["p_task"]({"contrasts": rows[::-1], "analysis_meta": [_META]})
    groups, verdicts = _column(text, "Group"), _column(text, "Verdict")
    assert len(groups) == 40
    assert groups[:4] == ["g44", "g47", "g45", "g49"]
    assert list(zip(verdicts[:4], _column(text, "Claim")[:4], strict=True)) == [
        ("better", "yes"),
        ("worse", "yes"),
        ("worse", "no"),
        ("better", "no"),
    ]
    assert groups[4:] == [f"g{i:02d}" for i in range(36)]  # then by group
    caption = text.splitlines()[0]
    assert "50 rows, 2 claims, 4 decided verdicts; showing the first 40." in caption
    assert text.splitlines()[-1] == "… 10 more rows in the dashboard"


def test_captions_give_the_row_totals(tables: dict[str, list[dict[str, Any]]]) -> None:
    for name, build in REPORT_TABLES.items():
        text = build(tables)
        caption, body = text.splitlines()[0], _parse(text)[1]
        assert f" {len(body)} row" in caption, name
        assert "showing the first" not in caption, name  # nothing was cut
        assert "At most" not in caption, name
    controls = REPORT_TABLES["controls"](tables).splitlines()[0]
    assert "0 claims, 1 decided verdict." in controls
    assert "claims" not in REPORT_TABLES["funnel"](tables).splitlines()[0]
