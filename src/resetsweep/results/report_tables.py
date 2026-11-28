"""Markdown tables for the written report, built from the analysis result tables.

`REPORT_TABLES` maps a marker name to a function from `store.read_result_tables` output to a
caption plus a markdown table; `fill_markers` writes each one between its
``<!-- table:NAME -->`` and ``<!-- /table -->`` markers in the report, so a rerun replaces the
tables and nothing else.

Rules every table follows: seed counts sit next to the IQM they belong to, the evidence in the
reader's words (`common.evidence_words`, empty for a final-round row without a verdict) and
the arm-status basis are columns, the caption names the snapshot, rounds read as `common.ROUND_NAMES`, numbers have three
decimals, p values three significant figures, a missing value is an em dash, and a table is cut
at `ROWS_MAX` rows with a closing line saying how many more the dashboard holds. A table with
verdicts lists claims first, then the other decided verdicts, then by group and label, so a
cut never hides a finding; every caption gives the totals over all rows.
"""

import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final

from resetsweep.results.analysis import (
    FLAG_ANCHORLESS,
    FLAG_INSUFFICIENT_SEEDS,
    FLAG_UNSCALED,
    MIN_COMMON_SEEDS,
)
from resetsweep.results.common import (
    DECIDED_VERDICTS,
    ROUND_NAMES,
    evidence_words,
    is_claim,
    provenance,
)

ROWS_MAX: Final = 40
MISSING: Final = "—"
# One pass over every comment that looks like a table marker. A well-formed opener or closer
# matches loosely (any spacing, any name characters but `>` and a line break); anything else
# starting `<!-- table` or `<!-- /table` is malformed and raises.
_MARKER: Final = re.compile(
    r"(?P<close><!--\s*/table\s*-->)"
    r"|(?P<open><!--\s*table\s*:\s*(?P<name>[^\n>]*?[^\s>])\s*-->)"
    r"|(?P<bad><!--\s*/?table\b[^\n]*)"
)
_CLOSE: Final = "<!-- /table -->"

Row = Mapping[str, Any]
Tables = Mapping[str, Sequence[Row]]


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


_FORMATS: Final[Mapping[str, Callable[[Any], str]]] = {
    "text": str,
    "int": lambda v: str(int(v)),
    "dec3": lambda v: f"{float(v):.3f}",
    "p3": lambda v: f"{float(v):#.3g}",
    "round": lambda v: ROUND_NAMES[int(v)],
    "yesno": lambda v: "yes" if v else "no",
}


def _cell(value: Any, spec: str) -> str:
    if _is_missing(value):
        return MISSING
    return _FORMATS[spec](value).replace("|", "\\|").replace("\n", " ")


def table_markdown(
    rows: Sequence[Row],
    columns: Sequence[tuple[str, str]],
    *,
    fmt: Mapping[str, str],
    max_rows: int = ROWS_MAX,
) -> str:
    """A markdown table of `columns` (key, header); `fmt` maps a key to `text` (the default),
    `int`, `dec3`, `p3`, `round` or `yesno`. Pipes in a cell are escaped. Past `max_rows` rows the table
    ends with "… N more rows in the dashboard". Raises ValueError for an unknown format."""
    unknown = sorted(set(fmt.values()) - set(_FORMATS))
    if unknown:
        raise ValueError(f"unknown format {unknown}; valid: {sorted(_FORMATS)}")
    lines = [
        "| " + " | ".join(header for _, header in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows[:max_rows]:
        cells = (_cell(row[key], fmt.get(key, "text")) for key, _ in columns)
        lines.append("| " + " | ".join(cells) + " |")
    if len(rows) > max_rows:
        lines.append("")
        lines.append(f"… {len(rows) - max_rows} more rows in the dashboard")
    return "\n".join(lines)


def _markers(text: str) -> list[tuple[str, int, int]]:
    """(name, start, end) of the content of every marker pair, in order: `start` is after the
    opener, `end` before the closer. Raises ValueError for a malformed marker, a closer with
    no opener and an opener not closed before the next opener or the end."""
    found: list[tuple[str, int, int]] = []
    open_name: str | None = None
    open_end = 0
    for m in _MARKER.finditer(text):
        if m.group("bad") is not None:
            raise ValueError(f"malformed table marker {m.group('bad')!r}")
        if m.group("close") is not None:
            if open_name is None:
                raise ValueError(f"stray {_CLOSE} with no table marker before it")
            found.append((open_name, open_end, m.start()))
            open_name = None
            continue
        if open_name is not None:
            raise ValueError(
                f"unclosed table marker {open_name!r}: no {_CLOSE} after it"
            )
        open_name, open_end = m.group("name"), m.end()
    if open_name is not None:
        raise ValueError(f"unclosed table marker {open_name!r}: no {_CLOSE} after it")
    return found


def marker_names(text: str) -> list[str]:
    """The names of the text's table markers, in order; ValueError as `fill_markers`."""
    return [name for name, _, _ in _markers(text)]


def fill_markers(text: str, tables: Mapping[str, str]) -> str:
    """Replace what stands between each ``<!-- table:NAME -->`` and ``<!-- /table -->`` with
    `tables[NAME]`. Idempotent. Raises ValueError, naming it, for a NAME not in `tables`, a
    malformed marker, a closer with no opener and an opener that is never closed."""
    out: list[str] = []
    pos = 0
    for name, start, end in _markers(text):
        if name not in tables:
            raise ValueError(f"unknown table marker {name!r}; valid: {sorted(tables)}")
        out += [text[pos:start], f"\n{tables[name]}\n"]
        pos = end
    out.append(text[pos:])
    return "".join(out)


# --- the report's tables ------------------------------------------------------------------------


def _need(tables: Tables, name: str) -> Sequence[Row]:
    if name not in tables:
        raise ValueError(
            f"result table {name!r} is missing: run `sweep-results analyse`"
        )
    return tables[name]


def _with(rows: Sequence[Row], **constants: Any) -> list[Row]:
    return [{**row, **constants} for row in rows]


def _meta(tables: Tables) -> Row:
    """The `analysis_meta` row: the snapshot the tables were computed from."""
    (meta,) = _need(tables, "analysis_meta")
    return meta


def _provenance_note(tables: Tables) -> str:
    """The caption's closing sentence: which snapshot the table's numbers come from."""
    words = provenance(_meta(tables))
    matches = words["Matches the sweep's own report"]
    return (
        f" Snapshot {words['Snapshot']}, commit {words['Commit']}; "
        f"sweep finished: {words['Sweep finished']}; statuses: {words['Statuses']}; "
        f"matches the sweep's own report: {matches}."
    )


def _verdict_order(row: Row) -> tuple[bool, bool, str, str, str]:
    label = row.get("contrast") or row.get("config") or ""
    return (
        not row["claim"],
        row["verdict"] not in DECIDED_VERDICTS,
        str(row["group"]),
        str(row.get("method") or ""),
        str(label),
    )


def _render(
    tables: Tables,
    caption: str,
    rows: Sequence[Row],
    columns: Sequence[tuple[str, str]],
    fmt: Mapping[str, str],
    *,
    verdicts: bool = False,
) -> str:
    n = len(rows)
    note = f" {n} row{'' if n == 1 else 's'}"
    if verdicts:
        # A cut table must not hide its findings: claims first, then the other decided
        # verdicts, then by group and label. The totals cover every row, shown or not.
        rows = sorted(rows, key=_verdict_order)
        claims = sum(bool(r["claim"]) for r in rows)
        decided = sum(r["verdict"] in DECIDED_VERDICTS for r in rows)
        note += (
            f", {claims} claim{'' if claims == 1 else 's'}, "
            f"{decided} decided verdict{'' if decided == 1 else 's'}"
        )
    if n > ROWS_MAX:
        note += f"; showing the first {ROWS_MAX}"
    note += "."
    if verdicts:
        note += " A verdict is a finding only where Claim is yes."
    note += _provenance_note(tables)
    finished = bool(_meta(tables)["sweep_finished"])
    worded = [
        {
            **row,
            "evidence": evidence_words(
                evidence=row.get("evidence"),
                statuses=row.get("statuses"),
                sweep_finished=finished,
                verdict=row.get("verdict"),
                k=row.get("k"),
            ),
        }
        for row in rows
    ]
    return f"Table: {caption}{note}\n\n{table_markdown(worded, columns, fmt=fmt)}"


_CONTRAST_COLUMNS: Final = [
    ("group", "Group"),
    ("method", "Method"),
    ("contrast", "Contrast"),
    ("round", "Round"),
    ("a_iqm", "IQM A"),
    ("a_n_iqm", "Seeds A"),
    ("b_iqm", "IQM B"),
    ("b_n_iqm", "Seeds B"),
    ("mean_diff", "Mean diff"),
    ("p_bh", "p (BH)"),
    ("verdict", "Verdict"),
    ("claim", "Claim"),
    ("evidence", "Evidence level"),
    ("statuses", "Statuses"),
    ("a_status", "A status"),
    ("b_status", "B status"),
]
_CONTRAST_FMT: Final = {
    "claim": "yesno",
    "round": "round",
    "a_iqm": "dec3",
    "a_n_iqm": "int",
    "b_iqm": "dec3",
    "b_n_iqm": "int",
    "mean_diff": "dec3",
    "p_bh": "p3",
}


def _contrast_rows(tables: Tables, families: Sequence[str]) -> list[Row]:
    return [r for r in _need(tables, "contrasts") if r["family"] in families]


_FLAG_WORDS: Final = {
    FLAG_UNSCALED: "no arm beats uniform, so no arm is called best",
    FLAG_ANCHORLESS: "no uniform arm to compare with, so no arm is called best",
    FLAG_INSUFFICIENT_SEEDS: f"fewer than {MIN_COMMON_SEEDS} seeds in common: no comparison",
}
_NO_LEADER: Final = (FLAG_UNSCALED, FLAG_ANCHORLESS)


def _headline_row(members: Sequence[Row], *, sweep_finished: bool) -> Row:
    leader = min(members, key=lambda r: r["rank"])
    flags: list[str] = list(leader["group_flags"])
    note = "; ".join(_FLAG_WORDS[f] for f in flags) or None
    row: Row = {"group": leader["group"], "note": note}
    shown = (
        "config",
        "iqm_k",
        "n_iqm",
        "seeds_ok",
        "k",
        "mean_diff_vs_uniform",
        "p_bh",
        "verdict",
    )
    if any(f in _NO_LEADER for f in flags):
        return {
            **row,
            **dict.fromkeys(shown),
            "claim": None,
            "evidence": leader["evidence"],
            "statuses": leader["statuses"],
        }
    claim = is_claim(
        leader["verdict"],
        evidence=leader["evidence"],
        statuses=leader["statuses"],
        sweep_finished=sweep_finished,
    )
    return {
        **row,
        **{k: leader[k] for k in shown},
        "claim": claim,
        "evidence": leader["evidence"],
        "statuses": leader["statuses"],
    }


def headline(tables: Tables) -> str:
    groups: dict[str, list[Row]] = {}
    for r in _need(tables, "leaderboard_r2"):
        groups.setdefault(r["group"], []).append(r)
    return _render(
        tables,
        "Final round, one row per task group: the leading config (IQM of the seeds' AUC with "
        "its seed counts, difference from uniform, verdict against uniform), or why no config "
        "is called best.",
        [
            _headline_row(members, sweep_finished=bool(_meta(tables)["sweep_finished"]))
            for members in groups.values()
        ],
        [
            ("group", "Group"),
            ("config", "Leading config"),
            ("iqm_k", "IQM AUC"),
            ("n_iqm", "Seeds (IQM)"),
            ("seeds_ok", "Seeds ok"),
            ("k", "Seeds compared (k)"),
            ("mean_diff_vs_uniform", "Mean diff vs uniform"),
            ("p_bh", "p (BH)"),
            ("verdict", "Verdict"),
            ("claim", "Claim"),
            ("evidence", "Evidence level"),
            ("statuses", "Statuses"),
            ("note", "Note"),
        ],
        {
            "iqm_k": "dec3",
            "n_iqm": "int",
            "seeds_ok": "int",
            "k": "int",
            "mean_diff_vs_uniform": "dec3",
            "p_bh": "p3",
            "claim": "yesno",
        },
        verdicts=True,
    )


def _k_range(k_by_group: Mapping[str, int] | None) -> str | None:
    if not k_by_group:
        return None
    low, high = min(k_by_group.values()), max(k_by_group.values())
    return str(low) if low == high else f"{low}–{high}"


def overall(tables: Tables) -> str:
    rows = [
        {**r, "seeds_k": _k_range(r["k_by_group"])} for r in _need(tables, "overall")
    ]
    return _render(
        tables,
        "Final round across task groups: normalised IQM per config (0 = uniform) with the "
        "seeds per group, and in how many groups the config is better or worse than uniform.",
        rows,
        [
            ("config", "Config"),
            ("n_groups_final", "Groups at final round"),
            ("iqm_normalised", "IQM normalised"),
            ("ci_low", "CI low"),
            ("ci_high", "CI high"),
            ("seeds_k", "Seeds per group"),
            ("better", "Better"),
            ("worse", "Worse"),
            ("no_clear_difference", "No clear difference"),
            ("evidence", "Evidence level"),
            ("statuses", "Statuses"),
        ],
        {
            "n_groups_final": "int",
            "iqm_normalised": "dec3",
            "ci_low": "dec3",
            "ci_high": "dec3",
            "better": "int",
            "worse": "int",
            "no_clear_difference": "int",
        },
    )


def controls(tables: Tables) -> str:
    return _render(
        tables,
        "Score against random and score against inverted: each arm's first k ok seeds; "
        "unpaired exact permutation test. A is the first arm of the contrast, B the "
        "reference.",
        _contrast_rows(tables, ["score_vs_random", "score_vs_inverted"]),
        _CONTRAST_COLUMNS,
        _CONTRAST_FMT,
        verdicts=True,
    )


def p_task(tables: Tables) -> str:
    return _render(
        tables,
        "The p_task setting, two arms at a time: each arm's first k ok seeds; unpaired "
        "exact permutation test. A is the first arm of the contrast, B the reference.",
        _contrast_rows(tables, ["p_task"]),
        _CONTRAST_COLUMNS,
        _CONTRAST_FMT,
        verdicts=True,
    )


def dense(tables: Tables) -> str:
    return _render(
        tables,
        "Dense-task check: finalists against uniform with the margin that counts as "
        "'doesn't hurt'.",
        _need(tables, "dense_check"),
        [
            ("group", "Group"),
            ("config", "Config"),
            ("round", "Round"),
            ("iqm_k", "IQM AUC"),
            ("n_iqm", "Seeds (IQM)"),
            ("mean_diff_vs_uniform", "Mean diff vs uniform"),
            ("margin", "Margin"),
            ("verdict", "Verdict"),
            ("claim", "Claim"),
            ("evidence", "Evidence level"),
            ("statuses", "Statuses"),
        ],
        {
            "round": "round",
            "iqm_k": "dec3",
            "n_iqm": "int",
            "mean_diff_vs_uniform": "dec3",
            "margin": "dec3",
            "claim": "yesno",
        },
        verdicts=True,
    )


def pruning(tables: Tables) -> str:
    pairs = [("r0_r1", 0, 1), ("r0_r2", 0, 2), ("r1_r2", 1, 2)]
    columns = [("group", "Group")]
    fmt: dict[str, str] = {
        "uniform_n_final": "int",
        "uniform_sd_final": "dec3",
        "leader_same": "yesno",
    }
    for suffix, a, b in pairs:
        label = f"{ROUND_NAMES[a]} vs {ROUND_NAMES[b]}"
        columns += [
            (f"spearman_{suffix}", f"Rank corr. ({label})"),
            (f"n_{suffix}", f"Arms ({label})"),
        ]
        fmt[f"spearman_{suffix}"] = "dec3"
        fmt[f"n_{suffix}"] = "int"
    columns += [
        ("leader_same", "Same leader"),
        ("uniform_sd_final", "Uniform SD (final)"),
        ("uniform_n_final", "Uniform seeds (final)"),
        ("evidence", "Evidence level"),
        ("statuses", "Statuses"),
    ]
    return _render(
        tables,
        "Pruning audit: rank correlation of the arms between rounds, whether the first "
        "round's leader also leads at the end, and uniform's spread across seeds.",
        _with(_need(tables, "pruning_audit"), evidence="descriptive"),
        columns,
        fmt,
    )


def cost(tables: Tables) -> str:
    rows = [
        *_need(tables, "cost_by_method"),
        *_need(tables, "cost_by_score"),
    ]
    return _render(
        tables,
        "Cost per method and per score: worker time, USD attributed by worker time "
        "(approximate), and environment steps.",
        _with(rows, evidence="descriptive"),
        [
            ("kind", "Kind"),
            ("key", "Name"),
            ("n_runs", "Runs"),
            ("worker_s", "Worker seconds"),
            ("attributed_usd", "USD (approx.)"),
            ("env_steps_total", "Env steps"),
            ("steps_per_s_median", "Median steps/s"),
            ("n_steps_per_s", "Runs timed"),
            ("evidence", "Evidence level"),
        ],
        {
            "n_runs": "int",
            "worker_s": "dec3",
            "attributed_usd": "dec3",
            "env_steps_total": "int",
            "steps_per_s_median": "dec3",
            "n_steps_per_s": "int",
        },
    )


def funnel(tables: Tables) -> str:
    columns = [("group", "Group")]
    fmt: dict[str, str] = {}
    for r, name in ROUND_NAMES.items():
        columns.append((f"arms_r{r}", f"Arms, {name}"))
        fmt[f"arms_r{r}"] = "int"
    for r in (1, 2):
        columns.append((f"added_r{r}", f"Added at {ROUND_NAMES[r]}"))
        fmt[f"added_r{r}"] = "int"
    columns.append(("evidence", "Evidence level"))
    return _render(
        tables,
        "Funnel: arms per task group and round, and arms added by expansion.",
        _need(tables, "funnel"),
        columns,
        fmt,
    )


REPORT_TABLES: Final[Mapping[str, Callable[[dict[str, list[dict[str, Any]]]], str]]] = {
    "headline": headline,
    "overall": overall,
    "controls": controls,
    "p_task": p_task,
    "dense": dense,
    "pruning": pruning,
    "cost": cost,
    "funnel": funnel,
}
