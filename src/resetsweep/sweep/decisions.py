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
- **The codec is strict.** `decision_from_json` refuses a row with missing or extra fields, a
  kind or reason outside its literal (ValueError), a row or candidate record that is not an
  object, or a field of the wrong JSON type (TypeError: strings, lists of strings, and
  non-negative ints that are not bools), and a non-finite candidate score (ValueError), so a
  row of another version is never misread.
"""

import json
import math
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
    """A JSON-ready dict: tuples become lists, as `json.loads` gives them back."""
    return json.loads(json.dumps(asdict(d), allow_nan=False))


def decision_from_json(row: object) -> Decision:
    """The `Decision` a `decision_to_json` row encodes. Raises TypeError on a row or candidate
    record that is not an object, or a field of the wrong JSON type; ValueError on a row with
    other fields, a negative count, or a kind or reason outside its literal."""
    fields_ = _check_keys(row, _FIELDS, "decision")
    kind, reason = fields_["kind"], fields_["reason"]
    if kind not in get_args(Kind):
        raise ValueError(f"decision kind {kind!r} is not one of {get_args(Kind)}")
    if reason not in get_args(ReasonClass):
        raise ValueError(
            f"decision reason {reason!r} is not one of {get_args(ReasonClass)}"
        )
    candidates: list[CandidateRecord] = []
    for c in _list(fields_, "candidates"):
        rec = _check_keys(c, _CANDIDATE_FIELDS, "candidate record")
        score = rec["score"]
        number = isinstance(score, float | int) and not isinstance(score, bool)
        if not (score is None or number):
            raise TypeError(
                f"candidate record score must be a number or null, got {score!r}"
            )
        # json.loads reads NaN and Infinity
        if isinstance(score, float) and not math.isfinite(score):
            raise ValueError(f"candidate record score must be finite, got {score!r}")
        candidates.append(
            CandidateRecord(
                arm=_str(rec, "arm"),
                score=None if score is None else float(score),
                n_ok=_count(rec, "n_ok"),
                seed_failures=_count(rec, "seed_failures"),
            )
        )
    causes: list[tuple[str, int]] = []
    for pair in _list(fields_, "causes"):
        if not (isinstance(pair, list) and len(pair) == 2):  # pyright: ignore[reportUnknownArgumentType] # JSON value, checked here
            raise TypeError(f"causes entries must be [kind, count] pairs, got {pair!r}")
        kind_, n = pair  # pyright: ignore[reportUnknownVariableType] # checked below
        causes.append(
            (_str({"causes": kind_}, "causes"), _count({"causes": n}, "causes"))
        )
    return Decision(
        kind=kind,
        group=_str(fields_, "group"),
        rung=_count(fields_, "rung"),
        reason=reason,
        quota=_optional_count(fields_, "quota"),
        quota_base=_optional_count(fields_, "quota_base"),
        uncovered_methods=_strs(fields_, "uncovered_methods"),
        uncovered_families=_strs(fields_, "uncovered_families"),
        candidates=tuple(candidates),
        tied=_strs(fields_, "tied"),
        promoted=_strs(fields_, "promoted"),
        stopped=_strs(fields_, "stopped"),
        duplicates=tuple(
            _strs({"duplicates": c}, "duplicates") for c in _list(fields_, "duplicates")
        ),
        causes=tuple(causes),
        leader=None if fields_["leader"] is None else _str(fields_, "leader"),
        tie_seed=_count(fields_, "tie_seed"),
        n_results=_count(fields_, "n_results"),
    )


def _check_keys(row: object, want: frozenset[str], what: str) -> Mapping[str, Any]:
    if not isinstance(row, Mapping):
        raise TypeError(f"{what} is a {type(row).__name__}, not an object")
    keys = {str(k) for k in row}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType] # JSON object keys
    if keys != want:
        raise ValueError(
            f"{what} fields differ: missing {sorted(want - keys)}, "
            f"extra {sorted(keys - want)}"
        )
    return row  # pyright: ignore[reportUnknownVariableType] # a JSON object: str keys, checked above


def _str(row: Mapping[str, Any], name: str) -> str:
    value = row[name]
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {value!r}")
    return value


def _count(row: Mapping[str, Any], name: str) -> int:
    """A non-negative int (not a bool, not a float)."""
    value = row[name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _optional_count(row: Mapping[str, Any], name: str) -> int | None:
    return None if row[name] is None else _count(row, name)


def _list(row: Mapping[str, Any], name: str) -> list[Any]:
    value = row[name]
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list, got {value!r}")
    return value  # pyright: ignore[reportUnknownVariableType] # a JSON array


def _strs(row: Mapping[str, Any], name: str) -> tuple[str, ...]:
    items = _list(row, name)
    bad = [x for x in items if not isinstance(x, str)]
    if bad:
        raise TypeError(f"{name} must be a list of strings, got {bad!r} in it")
    return tuple(items)
