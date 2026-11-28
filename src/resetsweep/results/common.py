"""Names shared by the question-table modules (`questions`, `contrasts`): the statuses and
verdict labels, the claims gate, and small readers of `analysis.arm_rounds` rows."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Final

from resetsweep.results.analysis import (
    EVIDENCE,
    FINAL_ROUND,
    VERDICT_BETTER,
    VERDICT_WORSE,
)

STATUSES_AUTHORITATIVE: Final = "authoritative"
STATUSES_INFERRED: Final = "inferred"
VERDICT_NOT_TESTED: Final = "not tested"
VERDICT_DOESNT_HURT: Final = "doesn't hurt"
VERDICT_HURTS: Final = "hurts"
VERDICT_INCONCLUSIVE: Final = "inconclusive"
_INFERRED_PREFIX: Final = "inferred:"
# What a reader calls each round (`round` 0, 1, 2 in the data): every round label shown on the
# dashboard and in the report comes from here.
ROUND_NAMES: Final[Mapping[int, str]] = {0: "Round 1", 1: "Round 2", 2: "Final round"}

Rows = Sequence[Mapping[str, Any]]


def is_claim(verdict: str | None, *, evidence: str | None, statuses: str) -> bool:
    """Whether a verdict may be stated as a finding: a decided verdict at the final round,
    computed under the sweep's own (authoritative) arm statuses."""
    return (
        verdict in (VERDICT_BETTER, VERDICT_WORSE, VERDICT_DOESNT_HURT, VERDICT_HURTS)
        and evidence == EVIDENCE[FINAL_ROUND]
        and statuses == STATUSES_AUTHORITATIVE
    )


def one_value(values: Iterable[str], *, what: str, empty: str) -> str:
    found = sorted(set(values))
    if len(found) > 1:
        raise ValueError(f"rows mix {what}: {found}")
    return found[0] if found else empty


def arm_statuses(arm_rounds_rows: Rows) -> str:
    """`authoritative` or `inferred`, from the rows' `status` (`arm_rounds` never mixes)."""
    return one_value(
        (
            STATUSES_INFERRED
            if str(r["status"]).startswith(_INFERRED_PREFIX)
            else STATUSES_AUTHORITATIVE
            for r in arm_rounds_rows
        ),
        what="inferred and authoritative statuses",
        empty=STATUSES_INFERRED,
    )


def by_arm(arm_rounds_rows: Rows) -> dict[str, dict[int, Mapping[str, Any]]]:
    """arm label -> round -> its row."""
    arms: dict[str, dict[int, Mapping[str, Any]]] = {}
    for row in arm_rounds_rows:
        arms.setdefault(row["arm"], {})[row["round"]] = row
    return arms


def any_row(rounds: Mapping[int, Mapping[str, Any]]) -> Mapping[str, Any]:
    """One of an arm's rows, for the fields that are the same at every round."""
    return rounds[min(rounds)]


def score_label(row: Mapping[str, Any]) -> str:
    """The score part of the config label (`method[...]/score[...]`); `-` without a score."""
    return str(row["config"]).partition("/")[2]
