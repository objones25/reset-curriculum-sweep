"""Hand-written verdicts, case studies and summary text for the results page, kept honest.

The prose lives in `verdicts.toml` beside this module. Every number in it is a placeholder
resolved from the `time_arms` result table at export, and every entry lists `checks` that
must still hold for the prose to be true. A placeholder that does not resolve, or a check
that fails, raises `VerdictStale`: the export stops instead of publishing text the data no
longer supports. The text was written for one sweep (`VERDICT_GROUP`); for any other sweep no
hand-written text is shown.

Placeholders (final round only):

- ``{{ppo:<group>:<field>}}``: plain PPO's `time_arms` row of the task.
- ``{{top:<group>:<rank>:<field>}}``: the contender of that rank (1 = best).
- ``{{arm:<group>/<config>:<field>}}``: any arm by its label.
- ``{{count:<group>:contenders|high|medium|low}}``, ``{{count:<group>:by:<method>}}``.
- ``{{arms:most}}``: the method with the most final-round arms.
- ``{{methodshare:<method>:finalists|contenders}}``: a method's final-round arms, and how many
  of them were contenders (over all tasks).
- ``{{tasks:final|ppo_never|with_contender|with_high}}``: counts over the final round's tasks.
- ``{{topmethod:<method>}}``: tasks whose rank-1 contender uses that method.
- ``{{pairs:<method>:<inverted|random>:<score|control|equal>}}``: `score_pairs` outcomes.
- ``{{randomgroups:above|below|tie|all}}``: random arms (one per task, method and settings)
  that did better than most real scores of their group (`above`), worse (`below`), or neither.

`<field>` is a `time_arms` column, or `config` (the label without the task). Seconds print
as "N s", steps as "N.NM steps", stability as a share, anything else as it is. Text markup:
blank-line paragraphs, a paragraph starting ``- `` is a list (lines not starting ``- ``
continue the item above), ``**bold**``, ```code```. The output is structured blocks, not
html: the page builds them with textContent.
"""

from __future__ import annotations

import operator
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Final

VERDICT_GROUP: Final = "sweep-20261130-130800"
FINAL_ROUND: Final = 2
# A placeholder may hold one level of braces: arm labels carry `inner_kw={...}`.
_REF: Final = r"(?:[^{}]|\{[^{}]*\})+"
_PLACEHOLDER: Final = re.compile(r"\{\{(" + _REF + r")\}\}")
_OPS: Final[Mapping[str, Callable[[Any, Any], bool]]] = {
    "==": operator.eq,
    "!=": operator.ne,
    ">=": operator.ge,
    "<=": operator.le,
    ">": operator.gt,
    "<": operator.lt,
}
_CHECK: Final = re.compile(
    r"^\s*(\{\{" + _REF + r"\}\})\s*(==|!=|>=|<=|>|<)\s*(.+?)\s*$"
)
_QUOTED: Final = re.compile(r'^"(.*)"$')


class VerdictStale(ValueError):
    """The hand-written text no longer matches the data it describes."""


@dataclass(frozen=True)
class Entry:
    key: str  # "<section>.<name>", e.g. "task.maze" or "summary.thesis"
    title: str
    text: str
    tier: str | None
    checks: tuple[str, ...]


def load_verdicts(path: Path | None = None) -> list[Entry]:
    """The entries of `verdicts.toml` (or `path`), in file order."""
    if path is None:
        raw = resources.files(__package__).joinpath("verdicts.toml").read_text("utf-8")
    else:
        raw = path.read_text(encoding="utf-8")
    data = tomllib.loads(raw)
    out: list[Entry] = []
    for section, entries in data.items():
        for name, e in entries.items():
            out.append(
                Entry(
                    key=f"{section}.{name}",
                    title=str(e.get("title", name)),
                    text=str(e["text"]),
                    tier=e.get("tier"),
                    checks=tuple(e.get("checks", ())),
                )
            )
    return out


class _Data:
    def __init__(
        self,
        arm_rows: Sequence[Mapping[str, Any]],
        pair_rows: Sequence[Mapping[str, Any]],
    ) -> None:
        self.pairs = list(pair_rows)
        final = [a for a in arm_rows if a["round"] == FINAL_ROUND]
        self.by_label = {a["arm"]: a for a in final}
        self.groups = sorted({a["group"] for a in final})
        self.ppo = {a["group"]: a for a in final if a["method"] == "uniform"}
        self.top = {
            (a["group"], int(a["rank"])): a for a in final if a.get("rank") is not None
        }
        self.contenders = [a for a in final if a.get("contender")]

    def value(self, ref: str) -> Any:
        parts = ref.split(":")
        kind = parts[0]
        try:
            if kind == "ppo":
                return _field(self.ppo[parts[1]], parts[2])
            if kind == "top":
                return _field(self.top[(parts[1], int(parts[2]))], parts[3])
            if kind == "arm":
                return _field(self.by_label[parts[1]], parts[2])
            if kind == "count":
                group, what = parts[1], parts[2]
                mine = [a for a in self.contenders if a["group"] == group]
                if what == "contenders":
                    return len(mine)
                if what in ("high", "medium", "low"):
                    return sum(a["confidence"] == what for a in mine)
                if what == "by":
                    return sum(a["method"] == parts[3] for a in mine)
            if kind == "methodshare":
                method, what = parts[1], parts[2]
                mine = [a for a in self.by_label.values() if a["method"] == method]
                if what == "finalists":
                    return len(mine)
                if what == "contenders":
                    return sum(bool(a.get("contender")) for a in mine)
            if kind == "arms" and parts[1] == "most":
                counts: dict[str, int] = {}
                for a in self.by_label.values():
                    counts[a["method"]] = counts.get(a["method"], 0) + 1
                return max(sorted(counts), key=lambda m: counts[m])
            if kind == "topmethod":
                return sum(
                    a["method"] == parts[1] for (_, r), a in self.top.items() if r == 1
                )
            if kind == "pairs":
                method, control, outcome = parts[1], parts[2], parts[3]
                if control not in ("inverted", "random") or outcome not in (
                    "score",
                    "control",
                    "equal",
                ):
                    raise KeyError(ref)
                return sum(
                    p["method"] == method
                    and p["control"] == control
                    and p["outcome"] == outcome
                    for p in self.pairs
                )
            if kind == "randomgroups":
                return self._random_groups(parts[1])
            if kind == "tasks":
                what = parts[1]
                if what == "final":
                    return len(self.groups)
                if what == "ppo_never":
                    return sum(self.ppo[g]["ppo_n_trained"] == 0 for g in self.ppo)
                if what == "with_contender":
                    return len({a["group"] for a in self.contenders})
                if what == "with_high":
                    return len(
                        {
                            a["group"]
                            for a in self.contenders
                            if a["confidence"] == "high"
                        }
                    )
        except (KeyError, IndexError, ValueError) as e:
            raise VerdictStale(
                f"placeholder {{{{{ref}}}}} does not resolve: {e!r}"
            ) from e
        raise VerdictStale(f"placeholder {{{{{ref}}}}} is not a known kind")

    def _random_groups(self, what: str) -> int:
        outcomes: dict[str, list[str]] = {}
        for p in self.pairs:
            if p["control"] == "random":
                outcomes.setdefault(p["control_arm"], []).append(p["outcome"])
        verdicts = []
        for outs in outcomes.values():
            above, below = outs.count("control"), outs.count("score")
            verdicts.append(
                "above" if above > below else "below" if below > above else "tie"
            )
        if what == "all":
            return len(verdicts)
        if what not in ("above", "below", "tie"):
            raise KeyError(what)
        return verdicts.count(what)


def _field(row: Mapping[str, Any], field: str) -> Any:
    if field == "config":
        return str(row["arm"]).split("/", 1)[1]
    if field not in row:
        raise KeyError(field)
    return row[field]


def _show(ref: str, value: Any) -> str:
    field = ref.rsplit(":", 1)[-1]
    if value is None:
        return "never"
    if field.endswith("_s"):
        return f"{value:.0f} s"
    if field.endswith("_steps"):
        return f"{value / 1e6:.1f}M steps"
    if field.endswith("stability"):
        return f"{value:.2f}"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


Span = dict[str, Any]  # {"text": str, "style": None | "b" | "code"}


def _blocks(text: str) -> list[dict[str, Any]]:
    """Paragraphs ({"kind": "p", "spans"}) and lists ({"kind": "ul", "items": [spans]}).
    The page builds them with textContent, so nothing here is markup."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    out: list[dict[str, Any]] = []
    for p in paragraphs:
        lines = [line.strip() for line in p.splitlines() if line.strip()]
        if lines[0].startswith("- "):
            items: list[str] = []
            for line in lines:  # a line not starting "- " continues the item above
                if line.startswith("- "):
                    items.append(line[2:])
                else:
                    items[-1] += " " + line
            out.append({"kind": "ul", "items": [_spans(i) for i in items]})
        else:
            out.append({"kind": "p", "spans": _spans(p)})
    return out


def _spans(text: str) -> list[Span]:
    flat = " ".join(text.split())
    out: list[Span] = []
    for part in re.split(r"(\*\*.+?\*\*|`.+?`)", flat):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            out.append({"text": part[2:-2], "style": "b"})
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            out.append({"text": part[1:-1], "style": "code"})
        else:
            out.append({"text": part, "style": None})
    return out


def _check(data: _Data, key: str, check: str) -> None:
    m = _CHECK.match(check)
    if m is None:
        raise VerdictStale(f"{key}: cannot read the check {check!r}")
    ref, op, expected_text = m.group(1)[2:-2], m.group(2), m.group(3)
    actual = data.value(ref)
    quoted = _QUOTED.match(expected_text)
    expected: Any
    if quoted is not None:
        if op not in ("==", "!="):
            raise VerdictStale(
                f"{key}: text can only be compared with == or != in {check!r}"
            )
        holds = _OPS[op](str(actual), quoted.group(1))
        if not holds:
            raise VerdictStale(
                f"{key}: the check {check!r} no longer holds ({ref} is {actual!r}): "
                "rewrite the text"
            )
        return
    if expected_text.startswith("{{") and expected_text.endswith("}}"):
        expected = data.value(expected_text[2:-2])
    elif expected_text == "never":
        expected = None
    else:
        expected = float(expected_text)
    if expected is None or actual is None:
        holds = (
            (actual is None) == (expected is None)
            if op == "=="
            else ((actual is None) != (expected is None) if op == "!=" else False)
        )
    else:
        holds = _OPS[op](float(actual), expected)
    if not holds:
        raise VerdictStale(
            f"{key}: the check {check!r} no longer holds ({ref} is {actual!r}): rewrite the text"
        )


def render_verdicts(
    entries: Sequence[Entry],
    arm_rows: Sequence[Mapping[str, Any]],
    pair_rows: Sequence[Mapping[str, Any]],
    *,
    group: str,
) -> list[dict[str, Any]]:
    """One row per entry (`key`, `section`, `name`, `title`, `tier`, `blocks`), placeholders
    resolved from `arm_rows` and `pair_rows` (the `time_arms` and `score_pairs` tables) and
    every check verified; [] when `group`
    is not the sweep the text was written for. Raises `VerdictStale`."""
    if group != VERDICT_GROUP:
        return []
    data = _Data(arm_rows, pair_rows)
    rows: list[dict[str, Any]] = []
    for e in entries:
        for check in e.checks:
            _check(data, e.key, check)
        text = _PLACEHOLDER.sub(
            lambda m: _show(m.group(1), data.value(m.group(1))), e.text
        )
        section, name = e.key.split(".", 1)
        rows.append(
            {
                "key": e.key,
                "section": section,
                "name": name,
                "title": e.title,
                "tier": e.tier,
                "blocks": _blocks(text),
            }
        )
    return rows
