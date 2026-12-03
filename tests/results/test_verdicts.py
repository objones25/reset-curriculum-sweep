from pathlib import Path
from typing import Any

import pytest

from resetsweep.results.dashboard.verdicts import (
    VerdictStale,
    load_verdicts,
    render_verdicts,
)

GROUP = "sweep-20261130-130800"


def _html(blocks: list[dict[str, Any]]) -> str:
    """The blocks as the page shows them, written as html for readable assertions."""

    def spans(ss: list[dict[str, Any]]) -> str:
        tags = {"b": ("<b>", "</b>"), "code": ("<code>", "</code>"), None: ("", "")}
        return "".join(
            tags[s["style"]][0] + s["text"] + tags[s["style"]][1] for s in ss
        )

    out = ""
    for b in blocks:
        if b["kind"] == "p":
            out += f"<p>{spans(b['spans'])}</p>"
        else:
            out += (
                "<ul>" + "".join(f"<li>{spans(i)}</li>" for i in b["items"]) + "</ul>"
            )
    return out


def _arm(group: str, config: str, **fields: Any) -> dict[str, Any]:
    method = config.split("/")[0].split("[")[0]
    row = {
        "group": group,
        "round": 2,
        "arm": f"{group}/{config}",
        "method": method,
        "score": None,
        "n_runs": 5,
        "n_trained": 5,
        "median_trained_s": 20.0,
        "median_trained_steps": 7264000.0,
        "median_stability": 1.0,
        "ppo_n_runs": 5,
        "ppo_n_trained": 0,
        "ppo_bar_median_s": 197.4,
        "wins": 5,
        "losses": 0,
        "contender": method != "uniform",
        "confidence": None if method == "uniform" else "high",
        "time_saved_s": 177.4,
        "rank": None if method == "uniform" else 1,
    }
    row.update(fields)
    return row


ARMS = [
    _arm("maze", "uniform/-", n_trained=0, median_trained_s=None, contender=None),
    _arm("maze", "genetic[p_task=0.5]/rnd"),
    _arm(
        "maze",
        "walk[p_task=0.5]/rnd",
        rank=2,
        confidence="medium",
        median_trained_s=90.0,
    ),
]

PAIRS = [
    {
        "method": "genetic",
        "control": "inverted",
        "control_arm": "i1",
        "outcome": "score",
    },
    {
        "method": "genetic",
        "control": "inverted",
        "control_arm": "i2",
        "outcome": "control",
    },
    {
        "method": "genetic",
        "control": "random",
        "control_arm": "r1",
        "outcome": "control",
    },
    {
        "method": "genetic",
        "control": "random",
        "control_arm": "r1",
        "outcome": "control",
    },
    {"method": "genetic", "control": "random", "control_arm": "r1", "outcome": "score"},
    {"method": "walk", "control": "random", "control_arm": "r2", "outcome": "score"},
]

TOML = """
[summary.thesis]
title = "Answer"
text = '''
Plain PPO never trained on {{tasks:ppo_never}} of {{tasks:final}} tasks.

The best arm on maze, {{top:maze:1:config}}, trained in {{top:maze:1:median_trained_s}}.
'''
checks = ["{{count:maze:contenders}} == 2", "{{ppo:maze:n_trained}} == 0"]

[task.maze]
tier = "short"
title = "maze"
text = "**{{count:maze:high}}** high, {{count:maze:medium}} medium; `x < y`."
"""


def test_placeholders_resolve_and_markup_is_escaped(tmp_path) -> None:
    path = tmp_path / "v.toml"
    path.write_text(TOML, encoding="utf-8")
    rows = render_verdicts(load_verdicts(path), ARMS, PAIRS, group=GROUP)
    by_key = {r["key"]: r for r in rows}
    thesis = _html(by_key["summary.thesis"]["blocks"])
    assert "<p>Plain PPO never trained on 1 of 1 tasks.</p>" in thesis
    assert "genetic[p_task=0.5]/rnd" in thesis and "20 s" in thesis
    maze = by_key["task.maze"]
    assert maze["tier"] == "short"
    assert (
        _html(maze["blocks"]) == "<p><b>1</b> high, 1 medium; <code>x < y</code>.</p>"
    )


def test_a_check_that_no_longer_holds_refuses_the_export(tmp_path) -> None:
    path = tmp_path / "v.toml"
    path.write_text(
        TOML.replace("contenders}} == 2", "contenders}} == 3"), encoding="utf-8"
    )
    with pytest.raises(VerdictStale, match="contenders"):
        render_verdicts(load_verdicts(path), ARMS, PAIRS, group=GROUP)


def test_an_unknown_placeholder_refuses_the_export(tmp_path) -> None:
    path = tmp_path / "v.toml"
    path.write_text(
        TOML.replace("{{top:maze:1:config}}", "{{top:maze:9:config}}"), encoding="utf-8"
    )
    with pytest.raises(VerdictStale, match="top:maze:9"):
        render_verdicts(load_verdicts(path), ARMS, PAIRS, group=GROUP)


def test_another_sweep_gets_no_hand_written_text(tmp_path) -> None:
    path = tmp_path / "v.toml"
    path.write_text(TOML, encoding="utf-8")
    assert (
        render_verdicts(load_verdicts(path), ARMS, PAIRS, group="sweep-20261126-044842")
        == []
    )


def test_the_shipped_verdicts_load() -> None:
    entries = load_verdicts()
    assert {e.key for e in entries if e.key.startswith("task.")} >= {
        "task.pendulum_sparse",
        "task.pendulum_dense",
        "task.claw",
        "task.ramp_deceptive",
    }


LIST_TOML = """
[summary.score]
text = '''
- inverted: {{pairs:genetic:inverted:score}} better, {{pairs:genetic:inverted:control}} worse
- random above most in {{randomgroups:above}} of {{randomgroups:all}}, below in {{randomgroups:below}}
- genetic ranks first on {{topmethod:genetic}} tasks
'''
"""


def test_pair_counts_lists_and_method_leads(tmp_path) -> None:
    path = tmp_path / "v.toml"
    path.write_text(LIST_TOML, encoding="utf-8")
    (row,) = render_verdicts(load_verdicts(path), ARMS, PAIRS, group=GROUP)
    assert _html(row["blocks"]) == (
        "<ul><li>inverted: 1 better, 1 worse</li>"
        "<li>random above most in 1 of 2, below in 1</li>"
        "<li>genetic ranks first on 1 tasks</li></ul>"
    )


CHECK_TOML = """
[summary.c]
text = "x"
checks = [
  '{{top:maze:1:config}} == "genetic[p_task=0.5]/rnd"',
  "{{top:maze:1:median_trained_s}} < {{top:maze:2:median_trained_s}}",
  '{{arms:most}} == "genetic"',
  "{{count:maze:by:genetic}} == 1",
]
"""


def test_checks_compare_text_and_other_placeholders(tmp_path) -> None:
    path = tmp_path / "v.toml"
    path.write_text(CHECK_TOML, encoding="utf-8")
    arms = [*ARMS, _arm("maze", "genetic[p_task=0.2]/rnd", contender=False, rank=None)]
    assert render_verdicts(load_verdicts(path), arms, PAIRS, group=GROUP)
    path.write_text(CHECK_TOML.replace('== "genetic"', '== "walk"'), encoding="utf-8")
    with pytest.raises(VerdictStale, match="arms:most"):
        render_verdicts(load_verdicts(path), arms, PAIRS, group=GROUP)


REAL_DB = Path(__file__).resolve().parents[2] / "results" / f"{GROUP}.sqlite"


@pytest.mark.skipif(
    not REAL_DB.exists(), reason=f"needs the analysed database {REAL_DB}"
)
def test_the_shipped_text_still_matches_the_real_sweep() -> None:
    """Every placeholder resolves and every check holds on the sweep the text describes."""
    from contextlib import closing

    from resetsweep.results.store import connect, read_result_tables

    with closing(connect(REAL_DB)) as conn:
        tables = read_result_tables(conn)
    rows = render_verdicts(
        load_verdicts(), tables["time_arms"], tables["score_pairs"], group=GROUP
    )
    assert {r["key"] for r in rows} >= {"summary.thesis", "task.pendulum_sparse"}
    assert all("{{" not in _html(r["blocks"]) for r in rows)


WRAPPED_TOML = """
[summary.w]
text = '''
Intro line.

- first item that wraps
  onto a second line
- second item
'''
"""


def test_list_items_may_wrap_onto_continuation_lines(tmp_path) -> None:
    path = tmp_path / "v.toml"
    path.write_text(WRAPPED_TOML, encoding="utf-8")
    (row,) = render_verdicts(load_verdicts(path), ARMS, PAIRS, group=GROUP)
    assert _html(row["blocks"]) == (
        "<p>Intro line.</p>"
        "<ul><li>first item that wraps onto a second line</li><li>second item</li></ul>"
    )


SHARE_TOML = """
[summary.m]
text = "genetic: {{methodshare:genetic:contenders}} of {{methodshare:genetic:finalists}}"
"""


def test_methodshare_counts_a_methods_final_arms_and_its_contenders(tmp_path) -> None:
    path = tmp_path / "v.toml"
    path.write_text(SHARE_TOML, encoding="utf-8")
    arms = [*ARMS, _arm("maze", "genetic[p_task=0.2]/rnd", contender=False, rank=None)]
    (row,) = render_verdicts(load_verdicts(path), arms, PAIRS, group=GROUP)
    assert _html(row["blocks"]) == "<p>genetic: 1 of 2</p>"


BRACE_TOML = """
[summary.b]
text = "x {{arm:maze/walk[p_task=0.5]/inverted[inner=rnd,inner_kw={}]:n_trained}}"
checks = ['{{arm:maze/walk[p_task=0.5]/inverted[inner=rnd,inner_kw={}]:confidence}} == "medium"']
"""


def test_labels_with_braces_resolve_in_text_and_checks(tmp_path) -> None:
    path = tmp_path / "v.toml"
    path.write_text(BRACE_TOML, encoding="utf-8")
    arms = [
        *ARMS,
        _arm(
            "maze",
            "walk[p_task=0.5]/inverted[inner=rnd,inner_kw={}]",
            confidence="medium",
            n_trained=4,
        ),
    ]
    (row,) = render_verdicts(load_verdicts(path), arms, PAIRS, group=GROUP)
    assert _html(row["blocks"]) == "<p>x 4</p>"
