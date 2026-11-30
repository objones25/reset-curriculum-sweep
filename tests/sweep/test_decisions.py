"""The decision record and its JSON codec (spec 4.8)."""

import json
import math
from typing import Any

import pytest

from resetsweep.sweep.decisions import (
    CandidateRecord,
    Decision,
    decision_from_json,
    decision_to_json,
)

FULL = Decision(
    kind="promotion",
    group="maze[lanes=5]",
    rung=1,
    reason="no_evidence",
    quota=3,
    quota_base=9,
    uncovered_methods=("ball",),
    uncovered_families=("rnd", "slope"),
    candidates=(
        CandidateRecord(
            arm="maze/walk[p_task=0.5]/rnd", score=0.25, n_ok=3, seed_failures=0
        ),
        CandidateRecord(
            arm="maze/ball[p_task=0.5]/rnd", score=None, n_ok=0, seed_failures=2
        ),
    ),
    tied=("maze/ball[p_task=0.5]/rnd", "maze/walk[p_task=0.5]/rnd"),
    promoted=("maze/walk[p_task=0.5]/rnd",),
    stopped=("maze/ball[p_task=0.5]/rnd",),
    duplicates=(("maze/a/-", "maze/b/-"),),
    causes=(("timeout", 1), ("training", 2)),
    leader="maze/walk[p_task=0.5]/rnd",
    tie_seed=123456789,
    n_results=42,
)
DEFAULTS = Decision(
    kind="halt", group="claw", rung=0, reason="halt", tie_seed=0, n_results=0
)


def _round_trip(d: Decision) -> Decision:
    return decision_from_json(json.loads(json.dumps(decision_to_json(d))))


@pytest.mark.parametrize("d", [FULL, DEFAULTS], ids=["every_field", "defaults"])
def test_a_decision_survives_a_json_round_trip(d: Decision) -> None:
    assert _round_trip(d) == d


def test_from_json_refuses_an_unknown_reason() -> None:
    row: dict[str, Any] = {**decision_to_json(DEFAULTS), "reason": "luck"}

    with pytest.raises(ValueError, match="reason"):
        decision_from_json(row)


def test_from_json_refuses_missing_and_extra_fields() -> None:
    row = decision_to_json(DEFAULTS)
    del row["tie_seed"]
    row["surprise"] = 1

    with pytest.raises(
        ValueError, match=r"missing \['tie_seed'\], extra \['surprise'\]"
    ):
        decision_from_json(row)


@pytest.mark.parametrize("row", [[], "x", None], ids=["list", "str", "none"])
def test_from_json_refuses_a_row_that_is_not_an_object(row: Any) -> None:
    with pytest.raises(TypeError, match="not an object"):
        decision_from_json(row)


def test_from_json_refuses_a_candidate_that_is_not_an_object() -> None:
    row = decision_to_json(FULL)
    row["candidates"] = [["maze/walk[p_task=0.5]/rnd", 0.25, 3, 0]]

    with pytest.raises(TypeError, match="candidate record is a list, not an object"):
        decision_from_json(row)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("group", 3, TypeError),
        ("rung", "1", TypeError),
        ("rung", True, TypeError),
        ("rung", 1.0, TypeError),
        ("rung", -1, ValueError),
        ("tie_seed", "7", TypeError),
        ("tie_seed", -1, ValueError),
        ("n_results", None, TypeError),
        ("n_results", -2, ValueError),
        ("quota", "3", TypeError),
        ("leader", 5, TypeError),
        ("tied", "maze/a/-", TypeError),
        ("promoted", [1], TypeError),
    ],
)
def test_from_json_refuses_a_field_of_the_wrong_type(
    field: str, value: Any, error: type[Exception]
) -> None:
    row = {**decision_to_json(FULL), field: value}

    with pytest.raises(error, match=field):
        decision_from_json(row)


@pytest.mark.parametrize("score", [math.nan, math.inf, -math.inf])
def test_from_json_refuses_a_non_finite_candidate_score(score: float) -> None:
    # json.loads reads NaN and Infinity, so a hand-edited or foreign state can hold them.
    row = decision_to_json(FULL)
    row["candidates"][0]["score"] = score

    with pytest.raises(ValueError, match="score must be finite"):
        decision_from_json(row)
