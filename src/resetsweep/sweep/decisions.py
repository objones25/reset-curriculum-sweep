"""The decision record and its JSON codec (spec 4.8): pure, no I/O.

Every promotion, prune, arm failure and halt appends one `Decision` to the scheduler's log,
which lives in `scheduler.json` and is written atomically with the statuses, so the log can
never disagree with them.

- **Arms are named by `Arm.label()`**, the name the report and the analysis read, never by the
  canonical-JSON `arm_key` the selection works on: the scheduler maps keys to labels when it
  builds a record. This holds for `CandidateRecord.arm`, `tied`, `promoted`, `stopped`,
  `leader` and `duplicates`.
- **Reason classes** (`ReasonClass`): `evidence`, `tie_draw`, `no_evidence` and `no_selection`
  for promotions (`selection.Reason`), `dominated` for prunes, `failure` for arm failures and
  `halt` for halts. Each stopped arm carries a `StopReason` that belongs to the reason of the
  decision that stopped it (G3).
- **The codec is strict.** `decision_from_json` refuses a row with missing or extra fields or a
  kind or reason outside its literal, so a row of another version is never misread.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal, get_args

Kind = Literal["promotion", "prune", "fail", "halt"]
ReasonClass = Literal[
    "evidence",
    "tie_draw",
    "no_evidence",
    "no_selection",
    "dominated",
    "failure",
    "halt",
]
StopReason = Literal[
    "cut_evidence", "cut_tie_draw", "cut_no_evidence", "dominated", "failure", "halted"
]


@dataclass(frozen=True, kw_only=True)
class CandidateRecord:
    arm: str  # Arm.label()
    score: float | None  # mean ok AUC at the rung; None without an ok seed
    n_ok: int
    seed_failures: int


@dataclass(frozen=True, kw_only=True)
class Decision:
    kind: Kind
    group: str  # arms.group_label
    rung: int
    reason: ReasonClass
    quota: int | None = None
    quota_base: int | None = None  # the non-protected arms that entered the rung
    uncovered_methods: tuple[str, ...] = ()
    uncovered_families: tuple[str, ...] = ()
    candidates: tuple[CandidateRecord, ...] = ()
    tied: tuple[str, ...] = ()
    promoted: tuple[str, ...] = ()
    stopped: tuple[str, ...] = ()
    duplicates: tuple[tuple[str, ...], ...] = ()  # exact-duplicate classes (task 8)
    causes: tuple[tuple[str, int], ...] = ()  # failure kind -> count, sorted
    leader: str | None = None
    tie_seed: int
    n_results: int  # results.jsonl lines reflected when the decision was made


_FIELDS = frozenset(f.name for f in fields(Decision))
_CANDIDATE_FIELDS = frozenset(f.name for f in fields(CandidateRecord))


def decision_to_json(d: Decision) -> dict[str, Any]:
    """A JSON-ready dict; tuples become lists."""
    return asdict(d)


def decision_from_json(row: Mapping[str, Any]) -> Decision:
    """The `Decision` a `decision_to_json` row encodes. Raises ValueError on a row with other
    fields, or a kind or reason outside its literal; TypeError on a row that is not an object."""
    _check_keys(row, _FIELDS, "decision")
    kind, reason = row["kind"], row["reason"]
    if kind not in get_args(Kind):
        raise ValueError(f"decision kind {kind!r} is not one of {get_args(Kind)}")
    if reason not in get_args(ReasonClass):
        raise ValueError(
            f"decision reason {reason!r} is not one of {get_args(ReasonClass)}"
        )
    candidates: list[CandidateRecord] = []
    for c in row["candidates"]:
        _check_keys(c, _CANDIDATE_FIELDS, "candidate record")
        candidates.append(CandidateRecord(**c))
    return Decision(
        kind=kind,
        group=row["group"],
        rung=row["rung"],
        reason=reason,
        quota=row["quota"],
        quota_base=row["quota_base"],
        uncovered_methods=tuple(row["uncovered_methods"]),
        uncovered_families=tuple(row["uncovered_families"]),
        candidates=tuple(candidates),
        tied=tuple(row["tied"]),
        promoted=tuple(row["promoted"]),
        stopped=tuple(row["stopped"]),
        duplicates=tuple(tuple(c) for c in row["duplicates"]),
        causes=tuple((str(k), int(n)) for k, n in row["causes"]),
        leader=row["leader"],
        tie_seed=row["tie_seed"],
        n_results=row["n_results"],
    )


def _check_keys(row: Mapping[str, Any], want: frozenset[str], what: str) -> None:
    if not isinstance(row, Mapping):
        raise TypeError(f"{what} is a {type(row).__name__}, not an object")
    if row.keys() != want:
        raise ValueError(
            f"{what} fields differ: missing {sorted(want - row.keys())}, "
            f"extra {sorted(row.keys() - want)}"
        )
