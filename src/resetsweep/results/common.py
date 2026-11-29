"""Names shared by the question-table modules (`questions`, `contrasts`): the statuses and
verdict labels, the claims gate, and small readers of `analysis.arm_rounds` rows."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Final

from resetsweep.results.analysis import (
    EVIDENCE,
    FINAL_ROUND,
    MIN_SEEDS_VERDICT,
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
DECIDED_VERDICTS: Final = (
    VERDICT_BETTER,
    VERDICT_WORSE,
    VERDICT_DOESNT_HURT,
    VERDICT_HURTS,
)
# What a reader calls each round (`round` 0, 1, 2 in the data): every round label shown on the
# dashboard and in the report comes from here.
ROUND_NAMES: Final[Mapping[int, str]] = {0: "Round 1", 1: "Round 2", 2: "Final round"}

Rows = Sequence[Mapping[str, Any]]


def is_claim(
    verdict: str | None,
    *,
    evidence: str | None,
    statuses: str,
    sweep_finished: bool,
) -> bool:
    """Whether a verdict may be stated as a finding: a decided verdict at the final round,
    computed under the sweep's own (authoritative) arm statuses, once the sweep has finished.
    While it runs an `active` arm still counts as live and its seed count can grow, so the
    membership and k behind the verdict are not final."""
    return (
        verdict in DECIDED_VERDICTS
        and evidence == EVIDENCE[FINAL_ROUND]
        and statuses == STATUSES_AUTHORITATIVE
        and sweep_finished is True
    )


# The words for each `analysis_meta.cross_check` status (`questions.analyse`). Only "match"
# and "not checked" pass `questions.require_current`; the others are worded for completeness.
_CROSS_CHECK_WORDS: Final[Mapping[str, str]] = {
    "match": "yes",
    "mismatch": "no",
    "not checked": "not checked",
    "not comparable": "not comparable (report written before 2026-11-28)",
    "nothing compared": "no (no arm compared)",
}


def provenance(meta: Mapping[str, Any]) -> dict[str, str]:
    """What a reader must know about where a number comes from, from the `analysis_meta`
    row (`questions.analyse`): label -> words, the same in the report captions and in the
    dashboard's Sources."""
    status = meta["cross_check"]
    matches = _CROSS_CHECK_WORDS.get(status)
    if matches is None:
        raise ValueError(
            f"unknown cross_check status {status!r}; known: {sorted(_CROSS_CHECK_WORDS)}"
        )
    return {
        "Snapshot": str(meta["taken_at"]),
        "Commit": str(meta["code_commit"]),
        "Sweep finished": "yes" if meta["sweep_finished"] else "no",
        "Statuses": (
            STATUSES_AUTHORITATIVE
            if meta["statuses_authoritative"]
            else STATUSES_INFERRED
        ),
        "Matches the sweep's own report": matches,
    }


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


def evidence_words(
    *,
    evidence: str | None,
    statuses: str | None,
    sweep_finished: bool,
    verdict: str | None,
    k: int | None,
) -> str:
    """The evidence behind a row, in the words a reader sees: the one wording of the report
    tables and the dashboard (app.js `evidenceText` is a copy a test pins to this).

    - No evidence level (a contrast that was never measured): "".
    - Round 1 and Round 2: the tier word, ``descriptive`` / ``suggestive``.
    - Final round: "" for a row without a verdict (nothing was compared, so there is no
      evidence to label); else ``provisional (statuses inferred)``, ``provisional (sweep
      unfinished)``, ``too few seeds for a finding`` when fewer than `MIN_SEEDS_VERDICT`
      seeds were compared, and only otherwise ``can support a finding``.

    The raw tier word of the final round (``claim``) is never returned: it names the round,
    not the row. Raises ValueError for an unknown evidence level.
    """
    if evidence is None:
        return ""
    if evidence not in EVIDENCE.values():
        raise ValueError(
            f"unknown evidence level {evidence!r}; valid: {sorted(EVIDENCE.values())}"
        )
    if evidence != EVIDENCE[FINAL_ROUND]:
        return evidence
    if verdict is None:
        return ""
    if statuses != STATUSES_AUTHORITATIVE:
        return "provisional (statuses inferred)"
    if sweep_finished is not True:
        return "provisional (sweep unfinished)"
    if k is None or k < MIN_SEEDS_VERDICT:
        return "too few seeds for a finding"
    return "can support a finding"
