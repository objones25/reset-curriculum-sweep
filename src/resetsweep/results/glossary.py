"""The glossary behind the dashboard's glossary view and the written report: one entry per
task, method, score, setting, metric and concept a reader meets in the results.

The text lives in `glossary.toml` next to this module, as one table per entry named
``[<kind>.<name>]``. `load_glossary` reads it with `tomllib` and checks every entry, so a
malformed file fails at load, not on the page. Entries are keyed ``"<kind>:<name>"``, for
example ``"task:maze_trap"`` or ``"metric:auc"``.

Labels that the analysis prints (the verdicts and evidence levels of `results.analysis`, the
verdicts and status kinds of `results.common`) each have a ``concept`` entry whose `title` is
the label itself, so a page can look a label up by title.

Method, score and task entries also carry what the "What was tested" tables show: a `family`
(one of `FAMILIES` for the kind) and `points`, two or three short lines each written
``"<Label>: <text>"`` with the labels of `POINT_LABELS` for the kind, in order. Both are
required for those three kinds and rejected on the others.

`source` is a citation taken from `reset_curriculum_shortlist.md`, written
``arXiv:<id> — <title>`` with several joined by ``"; "``. Each one was checked against its
arXiv abstract page; the test suite pins the checked titles.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from types import MappingProxyType
from typing import Final, Literal, cast, get_args

Kind = Literal["task", "method", "score", "setting", "metric", "concept"]
KINDS: Final[tuple[Kind, ...]] = get_args(Kind)

CardKind = Literal["method", "score", "task"]

# The groups the "What was tested" tables list their rows under. A method's family says how
# it picks start states, a score's what it reads, a task's the question it asks.
FAMILIES: Final[Mapping[CardKind, tuple[str, ...]]] = MappingProxyType(
    {
        "method": (
            "Controls",
            "Restart where training has been",
            "Restart along its own successes",
            "Keep a population and breed it",
        ),
        "score": (
            "Controls",
            "Success rate",
            "Learning progress",
            "Critic",
            "Novelty",
            "Distance in steps",
        ),
        "task": (
            "Find a distant reward",
            "Swing up and balance",
            "Contact and manipulation",
            "Deception",
            "Built to break one mechanism",
            "Dense reward: sanity checks and tuning",
        ),
    }
)
# The labels of an entry's `points`, in order. The first two are required, the third optional.
POINT_LABELS: Final[Mapping[CardKind, tuple[str, str, str]]] = MappingProxyType(
    {
        "method": ("Next start", "Needs a score", "Note"),
        "score": ("Ranks highly", "Before the first reward", "Note"),
        "task": ("The job", "The catch", "What it tells you"),
    }
)

_PACKAGE: Final = "resetsweep.results"
_FILE: Final = "glossary.toml"
_REQUIRED: Final = ("title", "short", "explain")
_OPTIONAL: Final = ("tests_for", "source", "on_page")
_CARD: Final = ("family", "points")
_POINTS_MIN: Final = 2
_POINT_WORDS_MAX: Final = 25
_SHORT_CHARS_MAX: Final = 120
_EXPLAIN_WORDS_MAX: Final = 120


class GlossaryError(ValueError):
    """The glossary text is not valid TOML or an entry breaks the rules of this module."""


@dataclass(frozen=True)
class Entry:
    """One glossary entry. `short` is one line of at most 120 characters; `explain` is at
    most 120 words. `tests_for` says what a task is designed to expose, or what a difference
    against a control would show. `source` is the verified citation, when there is one.

    `family` and `points` are set for method, score and task entries and None for the other
    kinds. `family` is one of `FAMILIES[kind]`. `points` holds 2 or 3 lines, each
    ``"<Label>: <text>"`` with at most 25 words of text; the labels are `POINT_LABELS[kind]`
    in order, the third being optional."""

    kind: Kind
    name: str
    title: str
    short: str
    explain: str
    tests_for: str | None
    source: str | None
    family: str | None
    points: tuple[str, ...] | None
    # False: the entry serves the written report (or a task this sweep did not run) and the
    # page leaves it out; the text stays checked.
    on_page: bool = True

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.name}"


@dataclass(frozen=True)
class Glossary:
    """Every entry, keyed ``"<kind>:<name>"``, in file order. The mapping is read-only."""

    entries: Mapping[str, Entry]


def _text(table: Mapping[str, object], field: str, key: str) -> str:
    """The field as one line of text: line breaks and repeated spaces become one space."""
    value = table[field]
    if not isinstance(value, str):
        raise GlossaryError(f"{key}: {field} must be a string")
    text = " ".join(value.split()) if field != "short" else value
    if text.strip() == "":
        raise GlossaryError(f"{key}: {field} is empty")
    return text


def _card_kind(kind: Kind) -> CardKind | None:
    """`kind` when its entries carry `family` and `points`, else None."""
    if kind == "method" or kind == "score" or kind == "task":
        return kind
    return None


def _family(fields: Mapping[str, object], kind: CardKind, key: str) -> str:
    family = _text(fields, "family", key)
    if family not in FAMILIES[kind]:
        valid = ", ".join(repr(f) for f in FAMILIES[kind])
        raise GlossaryError(f"{key}: unknown family {family!r}; valid: {valid}")
    return family


def _points(fields: Mapping[str, object], kind: CardKind, key: str) -> tuple[str, ...]:
    raw = fields["points"]
    if not isinstance(raw, list):
        raise GlossaryError(f"{key}: points must be a list")
    items = cast("list[object]", raw)
    labels = POINT_LABELS[kind]
    if not _POINTS_MIN <= len(items) <= len(labels):
        raise GlossaryError(
            f"{key}: points must have {_POINTS_MIN} or {len(labels)} items, "
            f"got {len(items)}"
        )
    points: list[str] = []
    for i, (item, label) in enumerate(zip(items, labels, strict=False)):
        if not isinstance(item, str):
            raise GlossaryError(f"{key}: points[{i}] must be a string")
        prefix = f"{label}: "
        if not item.startswith(prefix):
            raise GlossaryError(f"{key}: points[{i}] must start with {prefix!r}")
        words = item.removeprefix(prefix).split()
        if not words:
            raise GlossaryError(f"{key}: points[{i}] has no text after its label")
        if len(words) > _POINT_WORDS_MAX:
            raise GlossaryError(
                f"{key}: points[{i}] has {len(words)} words, "
                f"the limit is {_POINT_WORDS_MAX}"
            )
        points.append(prefix + " ".join(words))
    return tuple(points)


def _entry(kind: Kind, name: str, table: object) -> Entry:
    key = f"{kind}:{name}"
    if not isinstance(table, dict):
        raise GlossaryError(f"{key} must be a table")
    fields = cast("dict[str, object]", table)
    card_kind = _card_kind(kind)
    required = _REQUIRED + (_CARD if card_kind is not None else ())
    for field in fields:
        if field not in required + _OPTIONAL:
            raise GlossaryError(f"{key}: unknown field {field!r}")
    for field in required:
        if field not in fields:
            raise GlossaryError(f"{key}: missing field {field!r}")
    short = _text(fields, "short", key)
    if "\n" in short or short != short.strip():
        raise GlossaryError(f"{key}: short must be one line without outer spaces")
    if len(short) > _SHORT_CHARS_MAX:
        raise GlossaryError(
            f"{key}: short has {len(short)} characters, the limit is {_SHORT_CHARS_MAX}"
        )
    explain = _text(fields, "explain", key)
    n_words = len(explain.split())
    if n_words > _EXPLAIN_WORDS_MAX:
        raise GlossaryError(
            f"{key}: explain has {n_words} words, the limit is {_EXPLAIN_WORDS_MAX}"
        )
    on_page = fields.get("on_page", True)
    if not isinstance(on_page, bool):
        raise GlossaryError(f"{key}: on_page must be true or false, got {on_page!r}")
    return Entry(
        kind=kind,
        name=name,
        title=_text(fields, "title", key),
        short=short,
        explain=explain,
        tests_for=_text(fields, "tests_for", key) if "tests_for" in fields else None,
        source=_text(fields, "source", key) if "source" in fields else None,
        family=_family(fields, card_kind, key) if card_kind is not None else None,
        points=_points(fields, card_kind, key) if card_kind is not None else None,
        on_page=on_page,
    )


def parse_glossary(text: str) -> Glossary:
    """Parse glossary TOML: a table per kind, holding a table per entry.

    Raises `GlossaryError` for text that is not TOML, an unknown kind, an entry with a missing,
    unknown, non-string or empty field, a `short` that is not one line of at most 120
    characters, an `explain` of more than 120 words, and a `family` or `points` that breaks
    the rules on `Entry` (or appears on a kind that takes neither).
    """
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise GlossaryError(f"glossary is not valid TOML: {exc}") from exc
    entries: dict[str, Entry] = {}
    for kind, table in data.items():
        if kind not in KINDS:
            raise GlossaryError(f"unknown kind {kind!r}; valid: {', '.join(KINDS)}")
        if not isinstance(table, dict):
            raise GlossaryError(f"{kind} must be a table of entries")
        for name, fields in cast("dict[str, object]", table).items():
            entry = _entry(cast("Kind", kind), name, fields)
            entries[entry.key] = entry
    return Glossary(MappingProxyType(entries))


def load_glossary() -> Glossary:
    """The glossary shipped with the package (`glossary.toml` beside this module)."""
    text = resources.files(_PACKAGE).joinpath(_FILE).read_text(encoding="utf-8")
    return parse_glossary(text)
