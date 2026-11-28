"""The glossary behind the dashboard's glossary view and the written report: one entry per
task, method, score, setting, metric and concept a reader meets in the results.

The text lives in `glossary.toml` next to this module, as one table per entry named
``[<kind>.<name>]``. `load_glossary` reads it with `tomllib` and checks every entry, so a
malformed file fails at load, not on the page. Entries are keyed ``"<kind>:<name>"``, for
example ``"task:maze_trap"`` or ``"metric:auc"``.

Labels that the analysis prints (the verdicts and evidence levels of `results.analysis`, the
verdicts and status kinds of `results.common`) each have a ``concept`` entry whose `title` is
the label itself, so a page can look a label up by title.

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

_PACKAGE: Final = "resetsweep.results"
_FILE: Final = "glossary.toml"
_REQUIRED: Final = ("title", "short", "explain")
_OPTIONAL: Final = ("tests_for", "source")
_SHORT_CHARS_MAX: Final = 120
_EXPLAIN_WORDS_MAX: Final = 120


class GlossaryError(ValueError):
    """The glossary text is not valid TOML or an entry breaks the rules of this module."""


@dataclass(frozen=True)
class Entry:
    """One glossary entry. `short` is one line of at most 120 characters; `explain` is at
    most 120 words. `tests_for` says what a task is designed to expose, or what a difference
    against a control would show. `source` is the verified citation, when there is one."""

    kind: Kind
    name: str
    title: str
    short: str
    explain: str
    tests_for: str | None
    source: str | None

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


def _entry(kind: Kind, name: str, table: object) -> Entry:
    key = f"{kind}:{name}"
    if not isinstance(table, dict):
        raise GlossaryError(f"{key} must be a table")
    fields = cast("dict[str, object]", table)
    for field in fields:
        if field not in _REQUIRED + _OPTIONAL:
            raise GlossaryError(f"{key}: unknown field {field!r}")
    for field in _REQUIRED:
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
    return Entry(
        kind=kind,
        name=name,
        title=_text(fields, "title", key),
        short=short,
        explain=explain,
        tests_for=_text(fields, "tests_for", key) if "tests_for" in fields else None,
        source=_text(fields, "source", key) if "source" in fields else None,
    )


def parse_glossary(text: str) -> Glossary:
    """Parse glossary TOML: a table per kind, holding a table per entry.

    Raises `GlossaryError` for text that is not TOML, an unknown kind, an entry with a missing,
    unknown, non-string or empty field, a `short` that is not one line of at most 120
    characters, and an `explain` of more than 120 words.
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
