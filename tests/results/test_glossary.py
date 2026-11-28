import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from resetsweep.methods import METHODS
from resetsweep.results import analysis, common
from resetsweep.results.glossary import (
    KINDS,
    Entry,
    Glossary,
    GlossaryError,
    load_glossary,
    parse_glossary,
)
from resetsweep.scores import SCORES
from resetsweep.sweep.arms import Arm, arm_space
from resetsweep.tasks.base import TASKS

_SHORT_CHARS_MAX = 120
_EXPLAIN_WORDS_MAX = 120
_CONTROLS = ("method:uniform", "method:point", "score:random", "score:inverted")
_SHORTLIST = Path(__file__).parents[2] / "reset_curriculum_shortlist.md"
_SOURCE_ITEM = re.compile(r"arXiv:(\d{4}\.\d{5}) — (.+)")

# Titles as shown on https://arxiv.org/abs/<id>, read 2026-11-27 (task-8 report). A citation
# in the glossary must use one of these ids with exactly this title.
_VERIFIED_TITLES = {
    "1707.00183": "Teacher-Student Curriculum Learning",
    "1707.05300": "Reverse Curriculum Generation for Reinforcement Learning",
    "1803.10227": "Forward-Backward Reinforcement Learning",
    "1807.06919": 'Backplay: "Man muss immer umkehren"',
    "1812.03381": "Learning Montezuma's Revenge from a Single Demonstration",
    "2004.12919": "First return, then explore",
    "2010.03934": "Prioritized Level Replay",
    "2106.14876": (
        "Multi-task curriculum learning in a complex, visual, hard-exploration domain: "
        "Minecraft"
    ),
    "2108.13264": "Deep Reinforcement Learning at the Edge of the Statistical Precipice",
    "2301.12579": "Sample Efficient Deep Reinforcement Learning via Local Planning",
    "2304.01315": "Empirical Design in Reinforcement Learning",
    "2311.09195": (
        "Self-Supervised Curriculum Generation for Autonomous Reinforcement Learning "
        "without Task-Specific Knowledge"
    ),
    "2402.12284": "Refining Minimax Regret for Unsupervised Environment Design",
    "2405.02481": (
        "Proximal Curriculum with Task Correlations for Deep Reinforcement Learning"
    ),
    "2407.08464": (
        "TLDR: Unsupervised Goal-Conditioned RL via Temporal Distance-Aware "
        "Representations"
    ),
    "2408.15099": (
        "No Regrets: Investigating and Improving Regret Approximations for Curriculum "
        "Discovery"
    ),
    "2410.23208": (
        "Kinetix: Investigating the Training of General Agents through Open-Ended "
        "Physics-Based Control Tasks"
    ),
    "2602.15817": (
        "Solving Parameter-Robust Avoid Problems with Unknown Feasibility using "
        "Reinforcement Learning"
    ),
    "2602.20809": "Regret-Guided Search Control for Efficient Learning in AlphaZero",
    "2607.26417": (
        "Per-Context Reverse Curricula for Sparse-Reward Reinforcement Learning"
    ),
    "2609.17745": (
        "REVERSAL-BENCH: A Reversibility Axis and Reset Oracle for Measuring the "
        "Reset-Free RL Cliff"
    ),
    "2610.03395": (
        "Bidirectional Voronoi-biased Exploration Curriculum for Reinforcement Learning"
    ),
    "2610.12465": (
        "A Balanced Data Diet: Addressing the Exploration Bottleneck in Mega-Scale RL "
        "for Robot Control"
    ),
}

_VERDICT_LABELS = (
    analysis.VERDICT_BETTER,
    analysis.VERDICT_WORSE,
    analysis.VERDICT_NO_DIFFERENCE,
    analysis.VERDICT_NO_SIGNAL,
    analysis.VERDICT_ONE_SEED,
    analysis.VERDICT_TOO_FEW_SEEDS,
    common.VERDICT_NOT_TESTED,
    common.VERDICT_DOESNT_HURT,
    common.VERDICT_HURTS,
    common.VERDICT_INCONCLUSIVE,
)

_REQUIRED_KEYS = (
    "concept:reset_curriculum",
    "concept:start_state",
    "concept:task_start",
    "concept:method",
    "concept:score",
    "concept:control",
    "concept:arm",
    "concept:configuration",
    "concept:task_group",
    "concept:seed",
    "concept:round",
    "concept:pruning",
    "concept:env_steps",
    "concept:provisional",
    "metric:auc",
    "metric:final_success",
    "metric:iqm",
    "metric:bootstrap_ci",
    "metric:normalised_score",
    "metric:prob_improvement",
    "metric:bh_fdr",
    "setting:p_task",
)


@pytest.fixture(scope="module")
def glossary() -> Glossary:
    return load_glossary()


def _names(glossary: Glossary, kind: str) -> set[str]:
    return {e.name for e in glossary.entries.values() if e.kind == kind}


def _titles(glossary: Glossary, kind: str) -> set[str]:
    return {e.title for e in glossary.entries.values() if e.kind == kind}


def _kw_keys(kw: Iterable[tuple[str, Any]]) -> set[str]:
    """Setting keys of one `Arm` kw tuple, including those nested in `inner_kw`."""
    keys: set[str] = set()
    for key, value in kw:
        keys.add(key)
        if key == "inner_kw":
            keys |= _kw_keys(value)
    return keys


def _arm_space_setting_keys() -> set[str]:
    """Every key of `task_kw`, `method_kw` and `score_kw` over all three stages of the arm
    space, with every non-control rung-0 arm taken as a survivor."""
    rung0 = arm_space("rung0")
    contenders = [a for a in rung0 if a.method not in ("uniform", "point")]
    rung1 = arm_space("rung1_expand", survivors=contenders)
    finalists = contenders + [a for a in rung1 if a.method not in ("uniform", "point")]
    final = arm_space("final_expand", survivors=finalists)
    arms: list[Arm] = [*rung0, *rung1, *final]
    keys: set[str] = set()
    for arm in arms:
        keys |= _kw_keys(arm.task_kw) | _kw_keys(arm.method_kw) | _kw_keys(arm.score_kw)
    return keys


# --- coverage ---------------------------------------------------------------------------------


def test_every_registered_task_method_score_has_an_entry(glossary: Glossary) -> None:
    for kind, registry in (("task", TASKS), ("method", METHODS), ("score", SCORES)):
        assert _names(glossary, kind) == set(registry.names()), kind


def test_every_setting_key_in_the_arm_space_has_an_entry(glossary: Glossary) -> None:
    keys = _arm_space_setting_keys()
    assert "p_task" in keys
    assert {
        "lanes",
        "trap_scale",
        "inner",
        "inner_kw",
    } <= keys  # all stages were walked
    assert _names(glossary, "setting") == keys


def test_every_verdict_label_has_a_concept_entry_titled_with_it(
    glossary: Glossary,
) -> None:
    assert set(_VERDICT_LABELS) <= _titles(glossary, "concept")


def test_every_evidence_level_and_status_kind_has_a_concept_entry(
    glossary: Glossary,
) -> None:
    labels = {
        *analysis.EVIDENCE.values(),
        common.STATUSES_AUTHORITATIVE,
        common.STATUSES_INFERRED,
    }
    assert labels == {
        "descriptive",
        "suggestive",
        "claim",
        "authoritative",
        "inferred",
    }
    assert labels <= _titles(glossary, "concept")


def test_concepts_and_metrics_a_newcomer_needs_are_present(glossary: Glossary) -> None:
    missing = [key for key in _REQUIRED_KEYS if key not in glossary.entries]
    assert missing == []


def test_round_entry_maps_reader_round_names_to_the_code_numbers(
    glossary: Glossary,
) -> None:
    # Readers see "Round 1 / Round 2 / Final round"; the code and database say 0, 1, 2.
    assert analysis.FINAL_ROUND == 2
    assert sorted(analysis.EVIDENCE) == [0, 1, 2]
    assert (
        "Round 1, Round 2 and the Final round are rounds 0, 1 and 2 in the code and the "
        "database"
    ) in glossary.entries["concept:round"].explain


# --- shape of every entry ---------------------------------------------------------------------


def test_entries_have_no_empty_explain_and_short_is_one_line(
    glossary: Glossary,
) -> None:
    assert len(glossary.entries) > 0
    for key, entry in glossary.entries.items():
        assert entry.title.strip() == entry.title != "", key
        assert entry.explain.strip() != "", key
        assert len(entry.explain.split()) <= _EXPLAIN_WORDS_MAX, key
        assert entry.short.strip() == entry.short != "", key
        assert "\n" not in entry.short, key
        assert len(entry.short) <= _SHORT_CHARS_MAX, key


def test_no_unknown_kinds(glossary: Glossary) -> None:
    assert KINDS == ("task", "method", "score", "setting", "metric", "concept")
    for key, entry in glossary.entries.items():
        assert entry.kind in KINDS, key
        assert key == f"{entry.kind}:{entry.name}"


def test_titles_are_unique_within_a_kind(glossary: Glossary) -> None:
    seen: set[tuple[str, str]] = set()
    for entry in glossary.entries.values():
        assert (entry.kind, entry.title) not in seen, entry
        seen.add((entry.kind, entry.title))


def test_tests_for_is_filled_for_every_task_and_control(glossary: Glossary) -> None:
    need = [f"task:{name}" for name in TASKS.names()] + list(_CONTROLS)
    for key in need:
        tests_for = glossary.entries[key].tests_for
        assert tests_for is not None and tests_for.strip() != "", key


# --- citations --------------------------------------------------------------------------------


def test_every_source_is_a_verified_arxiv_id_with_its_exact_title(
    glossary: Glossary,
) -> None:
    cited = 0
    for key, entry in glossary.entries.items():
        if entry.source is None:
            continue
        for item in entry.source.split("; "):
            match = _SOURCE_ITEM.fullmatch(item)
            assert match is not None, (key, item)
            arxiv_id, title = match.groups()
            assert _VERIFIED_TITLES.get(arxiv_id) == title, (key, item)
            cited += 1
    assert cited > 0


def test_every_cited_id_is_cited_by_the_shortlist(glossary: Glossary) -> None:
    shortlist = _SHORTLIST.read_text(encoding="utf-8")
    for arxiv_id in _VERIFIED_TITLES:
        assert arxiv_id in shortlist, arxiv_id
    used = {
        _SOURCE_ITEM.fullmatch(item).group(1)  # pyright: ignore[reportOptionalMemberAccess] # format checked by the test above
        for entry in glossary.entries.values()
        if entry.source is not None
        for item in entry.source.split("; ")
    }
    assert used == set(_VERIFIED_TITLES)  # no verified title left unused


# --- loader -----------------------------------------------------------------------------------

_GOOD = """
[method.walk]
title = "walk"
short = "Random-action walks from kept start states."
explain = "Replaces low-scored start states."
"""


def test_parse_reads_an_entry_with_optional_fields_absent() -> None:
    parsed = parse_glossary(_GOOD)
    assert parsed.entries == {
        "method:walk": Entry(
            kind="method",
            name="walk",
            title="walk",
            short="Random-action walks from kept start states.",
            explain="Replaces low-scored start states.",
            tests_for=None,
            source=None,
        )
    }


def test_parse_strips_the_newlines_of_a_multiline_explain() -> None:
    text = _GOOD.replace(
        'explain = "Replaces low-scored start states."',
        'explain = """\nReplaces low-scored\nstart states.\n"""',
    )
    assert parse_glossary(text).entries["method:walk"].explain == (
        "Replaces low-scored start states."
    )


def test_glossary_entries_cannot_be_reassigned(glossary: Glossary) -> None:
    with pytest.raises(TypeError):
        glossary.entries["method:new"] = glossary.entries["method:walk"]  # pyright: ignore[reportIndexIssue] # the point of the test


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("[method.walk]", "[recipe.walk]", "unknown kind 'recipe'"),
        ('title = "walk"\n', "", "method:walk: missing field 'title'"),
        ('title = "walk"', 'title = ""', "method:walk: title is empty"),
        ('title = "walk"', "title = 3", "method:walk: title must be a string"),
        (
            'title = "walk"',
            'title = "walk"\nurl = "x"',
            "method:walk: unknown field 'url'",
        ),
        (
            'short = "Random-action walks from kept start states."',
            'short = "' + "x" * 121 + '"',
            "method:walk: short has 121 characters",
        ),
        (
            'explain = "Replaces low-scored start states."',
            'explain = "' + "word " * 121 + '"',
            "method:walk: explain has 121 words",
        ),
        (
            'title = "walk"',
            'title = "walk"\nsource = ""',
            "method:walk: source is empty",
        ),
    ],
)
def test_parse_rejects_a_malformed_entry(old: str, new: str, message: str) -> None:
    assert old in _GOOD
    with pytest.raises(GlossaryError, match=re.escape(message)):
        parse_glossary(_GOOD.replace(old, new))


def test_parse_rejects_a_short_with_a_line_break() -> None:
    text = _GOOD.replace(
        'short = "Random-action walks from kept start states."',
        'short = "Random-action walks\\nfrom kept start states."',
    )
    with pytest.raises(GlossaryError, match="method:walk: short must be one line"):
        parse_glossary(text)


def test_parse_rejects_text_that_is_not_toml() -> None:
    with pytest.raises(GlossaryError, match="not valid TOML"):
        parse_glossary("[method.walk\n")


def test_parse_rejects_a_kind_that_is_not_a_table() -> None:
    with pytest.raises(GlossaryError, match="method must be a table of entries"):
        parse_glossary('method = "walk"\n')
