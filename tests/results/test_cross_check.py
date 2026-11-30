"""The cross-check of a leaderboard against the sweep's own format-2 `report.json` (spec 8.2).

Arms are matched by `arm_id`, never by label, and every arm on either side is either compared
or reported. `_report` builds the shape `sweep.report.build_report` writes, `_board` the
leaderboard rows `analysis.leaderboards` writes; the end-to-end check against a real report
is in test_analysis_core.py.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from resetsweep.results.analysis import (
    CROSS_CHECK_TOLERANCE,
    check_against_report,
    cross_check,
)

# One format-2 group, `maze`, with three arms on the final round. The `visited_count` arm has
# two method settings: the report labels it in declared order, the leaderboard (records.py)
# with the settings sorted by key, so only its arm_id ties the two rows together.
UNIFORM_ID, BALL_ID, VC_ID = "id-uniform", "id-ball", "id-visited-count"
VC_REPORT_LABEL = "maze/visited_count[p_task=0.5,count=neighbour]/-"
VC_BOARD_LABEL = "maze/visited_count[count=neighbour,p_task=0.5]/-"
_ARMS = (  # (arm_id, report label, leaderboard label, iqm, normalised), best first
    (BALL_ID, "maze/ball[p_task=0.5]/rnd", "maze/ball[p_task=0.5]/rnd", 0.8, 1.0),
    (VC_ID, VC_REPORT_LABEL, VC_BOARD_LABEL, 0.5, 0.5),
    (UNIFORM_ID, "maze/uniform/-", "maze/uniform/-", 0.2, 0.0),
)
_NATURAL_ORDER = [a[0] for a in _ARMS]


def _board(
    *,
    drop: str | None = None,
    arm_id: Mapping[str, str | None] | None = None,
    iqm: Mapping[str, float] | None = None,
    normalised: Mapping[str, float | None] | None = None,
    round: int = 2,
    group: str = "maze",
    statuses: str = "authoritative",
    extra: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """The leaderboard rows of `_ARMS` (5 ok seeds each), in their order, plus `extra`."""
    rows: list[dict[str, Any]] = []
    for i, (aid, _, label, value, norm) in enumerate(_ARMS):
        if aid == drop:
            continue
        rows.append(
            {
                "group": group,
                "arm": label.replace("maze/", f"{group}/", 1),
                "arm_id": (arm_id or {}).get(aid, aid),
                "round": round,
                "rank": i + 1,
                "iqm_k": (iqm or {}).get(aid, value),
                "normalised": (normalised or {}).get(aid, norm),
                "seeds_ok": 5,
                "statuses": statuses,
            }
        )
    rows += [{"round": round, "statuses": statuses, **r} for r in extra]
    return rows


def _report_row(
    arm_id: str,
    label: str,
    *,
    status: str = "final",
    rank: int | None = None,
    iqm_auc: float | None = None,
    normalised: float | None = None,
    seeds_ok: int = 5,
) -> dict[str, Any]:
    return {
        "label": label,
        "arm_id": arm_id,
        "status": status,
        "rank": rank,
        "iqm_auc": iqm_auc,
        "normalised": normalised,
        "seeds_ok": seeds_ok,
    }


def _report(
    *,
    drop: str | None = None,
    iqm: Mapping[str, float] | None = None,
    normalised: Mapping[str, float | None] | None = None,
    order: Sequence[str] | None = None,
    seeds_ok: Mapping[str, int] | None = None,
    state: str = "complete",
    ranked: bool = True,
    error: str | None = None,
    rung: int = 2,
    extra: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """A format-2 report (`sweep.report.build_report`'s shape) of the `maze` group, its arms in
    `order` (default: by IQM). A complete, ranked, error-free group ranks them 1, 2, 3 in that
    order and keeps their normalised scores; otherwise, as `build_report` writes it, no row
    has a rank or a normalised score. `extra` rows are appended as given."""
    spec = {a[0]: a for a in _ARMS}
    has_ranks = state == "complete" and ranked and error is None
    arms: list[dict[str, Any]] = []
    for i, aid in enumerate(order or _NATURAL_ORDER):
        if aid == drop:
            continue
        _, label, _, value, norm = spec[aid]
        arms.append(
            _report_row(
                aid,
                label,
                rank=i + 1 if has_ranks else None,
                iqm_auc=(iqm or {}).get(aid, value),
                normalised=(normalised or {}).get(aid, norm if has_ranks else None),
                seeds_ok=(seeds_ok or {}).get(aid, 5),
            )
        )
    arms += [dict(r) for r in extra]
    return {
        "report_format": 2,
        "error": error,
        "seed_policy": "all_ok_seeds",
        "final_rung": 2,
        "groups": [
            {
                "task": "maze",
                "task_kw": {},
                "state": state,
                "ranked": has_ranks,
                "rung": rung,
                "seeds_planned": 5,
                "arms": arms,
            }
        ],
    }


def test_labels_with_reordered_settings_still_match():
    assert cross_check(_board(), _report()) == []


def test_a_value_mismatch_is_found_on_an_arm_whose_labels_differ():  # the 51 arms never compared: W1 section 4
    problems = cross_check(_board(), _report(iqm={VC_ID: 0.999}))
    assert (
        len(problems) == 1 and "iqm_auc differs" in problems[0] and VC_ID in problems[0]
    )


def test_the_order_is_checked_when_labels_differ():  # the 6 groups never order-checked
    assert any(
        "order differs" in p
        for p in cross_check(_board(), _report(order=[VC_ID, BALL_ID, UNIFORM_ID]))
    )


def test_a_report_arm_with_no_leaderboard_row_is_a_problem():
    problems = cross_check(_board(drop=VC_ID), _report())
    assert (
        len(problems) == 1
        and "only in the report" in problems[0]
        and VC_ID in problems[0]
    )


def test_a_leaderboard_arm_with_no_report_row_is_a_problem():
    assert any(
        "only in the leaderboard" in p
        for p in cross_check(_board(), _report(drop=VC_ID))
    )


def test_seeds_ok_is_compared():
    assert any(
        "seeds_ok differs" in p
        for p in cross_check(_board(), _report(seeds_ok={BALL_ID: 4}))
    )


def test_a_report_under_the_old_seed_policy_is_not_comparable():
    old = _report()
    del old["seed_policy"]
    assert cross_check(_board(), old) == [
        "not comparable: the report has no seed_policy (written before 2026-11-28)"
    ]


def test_a_partial_group_has_its_values_checked_but_not_its_order():
    assert (
        cross_check(
            _board(), _report(state="partial", order=[VC_ID, BALL_ID, UNIFORM_ID])
        )
        == []
    )


def test_a_row_without_an_arm_id_is_an_error_not_a_skip():
    with pytest.raises(ValueError):
        cross_check(_board(arm_id={BALL_ID: None}), _report())


def test_a_partial_groups_values_are_still_compared():
    problems = cross_check(_board(), _report(state="partial", iqm={VC_ID: 0.999}))
    assert len(problems) == 1 and "iqm_auc differs" in problems[0]


@pytest.mark.parametrize("state", ["partial", "halted"])
def test_the_group_state_alone_keeps_a_partial_groups_order_unchecked(state: str):
    # `build_report` writes no rank in a partial or halted group; even rows that carried one
    # are not order-checked, since such a group is not ranked (spec 8.1).
    report = _report(state=state, order=[VC_ID, BALL_ID, UNIFORM_ID])
    for rank, arm in enumerate(report["groups"][0]["arms"], start=1):
        arm["rank"] = rank
    report["groups"][0]["arms"][0]["normalised"] = 0.5  # VC's, so values still match
    report["groups"][0]["arms"][1]["normalised"] = 1.0
    report["groups"][0]["arms"][2]["normalised"] = 0.0
    assert cross_check(_board(), report) == []


def test_a_complete_unranked_group_has_no_order_or_normalised_check():
    # A short anchor: listed, no rank, no normalised score; the leaderboard still scales.
    report = _report(ranked=False, order=[VC_ID, BALL_ID, UNIFORM_ID])
    assert cross_check(_board(), report) == []


def test_the_message_names_the_reports_label_and_the_arm_id():
    (problem,) = cross_check(_board(), _report(iqm={VC_ID: 0.999}))
    assert VC_REPORT_LABEL in problem and VC_ID in problem


def test_differences_within_the_tolerance_match():
    assert CROSS_CHECK_TOLERANCE == 1e-12
    assert cross_check(_board(), _report(iqm={VC_ID: 0.5 + 1e-13})) == []
    (problem,) = cross_check(_board(), _report(iqm={VC_ID: 0.5 + 1e-9}))
    assert "iqm_auc differs" in problem


def test_nan_on_both_sides_is_equal():
    nan = {VC_ID: math.nan}
    assert cross_check(_board(iqm=nan), _report(iqm=nan)) == []


@pytest.mark.parametrize("side", ["report", "leaderboard"])
@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_non_finite_value_on_one_side_is_a_mismatch(side: str, bad: float):
    board = _board(iqm={VC_ID: bad} if side == "leaderboard" else None)
    report = _report(iqm={VC_ID: bad} if side == "report" else None)
    (problem,) = cross_check(board, report)
    assert "iqm_auc differs" in problem and VC_ID in problem


def test_normalised_is_compared_on_ranked_rows():
    (problem,) = cross_check(_board(), _report(normalised={VC_ID: 0.6}))
    assert "normalised differs" in problem and VC_ID in problem
    (problem,) = cross_check(_board(), _report(normalised={VC_ID: None}))
    assert "normalised differs" in problem


def test_an_unranked_report_row_must_have_no_normalised_score():
    (problem,) = cross_check(
        _board(), _report(state="partial", normalised={VC_ID: 0.5})
    )
    assert "has no rank but normalised 0.5" in problem and VC_ID in problem


def test_duplicate_arm_ids_in_the_report_are_an_error():
    report = _report()
    report["groups"][0]["arms"][2]["arm_id"] = BALL_ID
    with pytest.raises(ValueError, match="arm_id"):
        cross_check(_board(), report)


def test_duplicate_arm_ids_in_the_leaderboard_are_an_error():
    with pytest.raises(ValueError, match="arm_id"):
        cross_check(_board(arm_id={VC_ID: BALL_ID}), _report())


ERROR_LINE = (
    "the report has an error, so only arm ids and seeds_ok were compared (no order, "
    "rank, iqm_auc or normalised): the stops disagree with the decision log"
)


def test_a_report_with_an_error_is_checked_for_ids_and_seeds_only():
    report = _report(
        error="the stops disagree with the decision log",
        iqm={VC_ID: 0.999},
        order=[VC_ID, BALL_ID, UNIFORM_ID],
    )
    assert cross_check(_board(), report) == [ERROR_LINE]


def test_a_report_with_an_error_still_reports_ids_and_seeds():
    report = _report(
        error="the stops disagree with the decision log",
        drop=UNIFORM_ID,
        seeds_ok={BALL_ID: 4},
    )
    problems = cross_check(_board(), report)
    assert problems[0] == ERROR_LINE and len(problems) == 3
    assert any("seeds_ok differs" in p and BALL_ID in p for p in problems)
    assert any("only in the leaderboard" in p and UNIFORM_ID in p for p in problems)


FAILED = _report_row("id-phased", "maze/phased/-", status="failed", seeds_ok=0)
PRUNED = _report_row(
    "id-genetic", "maze/genetic/rnd", status="pruned", iqm_auc=0.9, seeds_ok=1
)


def _board_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "group": "maze",
        "arm": row["label"],
        "arm_id": row["arm_id"],
        "rank": 4,
        "iqm_k": 0.9,
        "normalised": None,
        "seeds_ok": row["seeds_ok"],
    }


@pytest.mark.parametrize("row", [FAILED, PRUNED], ids=["no_ok_seed", "not_live"])
def test_a_report_row_the_leaderboard_cannot_have_matches_its_absence(
    row: Mapping[str, Any],
):
    assert cross_check(_board(), _report(extra=[row])) == []


@pytest.mark.parametrize("row", [FAILED, PRUNED], ids=["no_ok_seed", "not_live"])
def test_a_leaderboard_row_for_an_arm_it_cannot_have_is_a_problem(
    row: Mapping[str, Any],
):
    (problem,) = cross_check(_board(extra=[_board_row(row)]), _report(extra=[row]))
    assert "should have no leaderboard row" in problem and row["arm_id"] in problem


def test_with_inferred_statuses_a_stopped_arm_is_expected_on_the_leaderboard():
    problems = cross_check(_board(statuses="inferred"), _report(extra=[PRUNED]))
    assert len(problems) == 1 and "only in the report" in problems[0]
    assert "id-genetic" in problems[0]


def test_a_stopped_arm_below_the_final_round_is_expected_on_the_leaderboard():
    report = _report(state="partial", rung=1, extra=[PRUNED])
    problems = cross_check(_board(round=1), report)
    assert len(problems) == 1 and "only in the report" in problems[0]


def test_exact_ties_may_be_listed_in_either_order():
    # Ties are ordered by label, and the two sides label settings differently.
    tie = {VC_ID: 0.8}
    report = _report(
        order=[VC_ID, BALL_ID, UNIFORM_ID], iqm=tie, normalised={VC_ID: 1.0}
    )
    report["groups"][0]["arms"][1]["rank"] = 1  # competition ranks 1, 1, 3
    board = _board(iqm=tie, normalised={VC_ID: 1.0})
    assert [r["arm_id"] for r in board] == [BALL_ID, VC_ID, UNIFORM_ID]
    assert cross_check(board, report) == []


def test_a_tie_in_the_report_that_the_leaderboard_breaks_is_an_order_problem():
    report = _report(iqm={VC_ID: 0.8}, normalised={VC_ID: 1.0})
    report["groups"][0]["arms"][1]["rank"] = 1
    report["groups"][0]["arms"][1]["iqm_auc"] = 0.8 + 1e-13  # tied within the tolerance
    board = _board(iqm={VC_ID: 0.8 - 1e-13}, normalised={VC_ID: 1.0})
    assert any("order differs" in p for p in cross_check(board, report))


def test_each_group_is_checked_at_its_own_rung_and_rows_below_it_are_not_compared():
    # Round-1 rows differ from the report's values only at round 2, so the round-1 rows of
    # a rung-2 group are not compared (the report does not describe round 1).
    board = [*_board(round=1, iqm={VC_ID: 0.123}), *_board(round=2)]
    assert cross_check(board, _report(rung=2)) == []
    problems = cross_check(
        _board(round=1, iqm={VC_ID: 0.123}), _report(state="partial", rung=1)
    )
    assert len(problems) == 1 and "iqm_auc differs" in problems[0]


def test_a_group_with_no_leaderboard_rows_at_its_rung_is_a_problem():
    problems = cross_check(_board(round=1), _report(rung=2))
    assert len(problems) == 3
    assert all("only in the report" in p for p in problems)


def test_a_group_whose_arms_all_lack_ok_seeds_matches_no_rows():
    report = _report(state="partial", rung=1)
    report["groups"][0]["arms"] = [FAILED]
    assert cross_check([], report) == []


def test_a_leaderboard_group_missing_from_the_report_is_a_problem():
    problems = cross_check([*_board(), *_board(group="claw")], _report())
    assert problems == ["group claw is in the leaderboard but not in the report"]


def test_a_group_listed_twice_in_the_report_is_an_error():
    report = _report()
    report["groups"].append(report["groups"][0])
    with pytest.raises(ValueError, match="twice"):
        cross_check(_board(), report)


def test_a_report_of_another_format_is_not_comparable():
    report = _report()
    report["report_format"] = 3
    assert cross_check(_board(), report) == [
        "not comparable: the report is format 3, this analysis reads format 2"
    ]


def test_a_report_with_another_final_rung_is_not_comparable():
    report = _report()
    report["final_rung"] = 3
    assert cross_check(_board(), report) == [
        "not comparable: the report's final rung is 3, the analysis's final round is 2"
    ]


def test_leaderboard_rows_with_mixed_status_sources_are_an_error():
    board = [*_board(), *_board(group="claw", statuses="inferred")]
    with pytest.raises(ValueError, match="statuses"):
        cross_check(board, _report())


# --- fix round 1 ------------------------------------------------------------------------------

ABOVE = "group maze has leaderboard rows at round 2, above the report's rung 1"


def test_leaderboard_rows_above_the_reports_rung_are_a_problem():
    board = [*_board(round=1), *_board(round=2)]
    assert cross_check(board, _report(state="partial", rung=1)) == [ABOVE]


def test_rows_above_the_rung_of_a_group_with_no_ok_seed_there_are_a_problem():
    report = _report(state="partial", rung=1)
    report["groups"][0]["arms"] = [FAILED]
    assert cross_check(_board(round=2), report) == [ABOVE]


def test_report_ranks_out_of_list_order_are_a_problem():
    report = _report()
    for arm, rank in zip(report["groups"][0]["arms"], (2, 1, 3), strict=True):
        arm["rank"] = rank
    assert cross_check(_board(), report) == [
        "group maze: report ranks are not in list order: [2, 1, 3]"
    ]


def test_a_ranked_group_with_a_full_live_arm_left_unranked_is_a_problem():
    report = _report()
    uniform = report["groups"][0]["arms"][2]
    uniform["rank"] = uniform["normalised"] = None
    assert cross_check(_board(), report) == [
        (
            "group maze arm maze/uniform/- (id-uniform): live with every planned seed "
            "but has no rank in a ranked group"
        )
    ]


def test_a_group_with_task_settings_out_of_key_order_matches():
    report = _report()
    report["groups"][0]["task_kw"] = {"lanes": 5, "doors": 2}  # declared, not sorted
    assert cross_check(_board(group="maze[doors=2,lanes=5]"), report) == []


def test_arms_compared_counts_the_arms_on_both_sides():
    assert check_against_report(_board(), _report()).arms_compared == 3
    assert check_against_report(_board(drop=VC_ID), _report()).arms_compared == 2
    report = _report(extra=[FAILED, PRUNED])  # expected absent: nothing to compare
    assert check_against_report(_board(), report).arms_compared == 3


def test_an_empty_report_against_an_empty_board_compares_nothing():
    report = _report()
    report["groups"] = []
    result = check_against_report([], report)
    assert (result.problems, result.arms_compared, result.not_comparable) == (
        (),
        0,
        False,
    )


def test_a_not_comparable_report_is_flagged():
    old = _report()
    del old["seed_policy"]
    result = check_against_report(_board(), old)
    assert result.not_comparable and result.arms_compared == 0
