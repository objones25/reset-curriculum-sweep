"""The sweep's own report (spec 8.1): `report.md`, `report.json`, and W&B tables.

Rules:
- `report_format` is 2 (a report without the key is format 1, written before task 9).
- Groups come from `group_states()` (spec 4.7), in `group_label` order: each carries its state
  (`complete`, `partial` or `halted`), its highest rung and the seeds planned there. A group's
  table lists every arm on that rung, whatever its status: arms pruned, failed or halted on it
  are shown with their status and `stop_reason`.
- No fallback. A group is ranked on its final round or not at all; there is no `rank_rung`
  and no earlier-rung ranking. Partial and halted groups are listed, never ranked or
  normalised. A complete group is ranked (`ranked`) only when its live `uniform` anchor has
  every planned final seed (G5, strict): with a short or missing anchor it is listed, with no
  rank and no normalised score, under "complete, not ranked: <reason>".
- `provisional` is None only when every group is complete; else
  ``"provisional: <n complete> of <n groups> groups complete"``.
- Seed policy `all_ok_seeds`: each arm is scored on all its ok seeds at the rung, in seed
  order (IQM; with at least `MIN_SEEDS_CI` (3) seeds a 95% percentile bootstrap CI, seed 0,
  else no CI); there is no group-wide common count. Every row states `seeds_ok` against
  `seeds_planned`, its `seed_failures`, and `short_seeds` when it has fewer ok seeds than
  planned. `zero_seeds` counts its ok seeds whose final success is 0 (spec 4.3: reaching
  success is reported, never ranked on).
- Ranking, in a ranked group: the live arms with every planned seed (as many as the anchor),
  by IQM descending, with competition ranks (exact ties share a rank: 1, 1, 3) and ties
  listed by label. Rows are ordered ranked first by rank, then the rest by label. Ranks and
  normalised scores are descriptive: no test of differences is made at 5 seeds (spec 8.3).
- Normalisation, within a ranked group only: `uniform` -> 0, the best ranked arm -> 1
  (`stats.normalise`). Otherwise `normalised` is None for every row and `normalised_reason`
  says why. Overall: per arm configuration (the label without its task), the IQM over the
  normalised groups of its normalised score, with the number of groups it counts; rows are
  ordered by that count (most first), then score, then config, since rows with different
  counts are not comparable.
- Stops: every stopped arm counted once by (group, method, stop reason). The stop reasons are
  checked against the decision log first: each stopped arm must be named by exactly one
  decision, whose reason class gives its stop reason (G3). On a disagreement `stops` is the
  string `STOPS_UNAVAILABLE` and `error` names the arms. A live arm's ok seeds that differ from
  its group state's are also an `error`. The report is still built and written, with the error
  at the top of report.md, and `write_report` then raises `ReportInconsistencyError`. A
  report with an `error` ranks nothing: every group is `ranked` False with no rank or
  normalised score (`ERROR_NOT_RANKED`), `overall` is empty, and the rows stay listed with
  their seed counts for diagnosis.
- Duplicates (spec 5.8): per group, `duplicates.duplicate_classes` over the ok runs of the
  arms in its table, by (seed, `train_fingerprint`), as sorted lists of labels; "unknown"
  (never an empty list) when the table has no ok run or any ok run without a fingerprint, as
  `results.analysis.duplicate_training` reads it. Recomputed here: the final round has no
  promotion, so no decision records the classes of the arms the table shows.
  `duplicates_at_cuts` lists, per promotion of the group, its rung and the classes its
  decision record holds (`Decision.duplicates`), which may name arms cut there.
- Optimizer steps (spec section 7, defect 18): every arm row has `optimizer_step_share`, the
  mean over its ok seeds of optimizer steps taken / planned (None without an ok seed), with
  `optimizer_step_seeds`, the ok seeds it is over. Each group has `optimizer_step_imbalance`:
  True when the highest share among the group's ranked arms is more than
  `OPTIMIZER_STEP_IMBALANCE` (1.5) times the lowest, so their methods were compared at
  unequal optimizer steps; False with fewer than two ranked arms (a partial or halted group,
  for one). `optimizer_step_ratio` is that max/min (None likewise). A report with an `error`
  ranks nothing, so it states no imbalance: the flag is False, the ratio None, and the
  markdown reads "not checked". The flag is reported only: nothing is equalised and the
  ranking does not read it (spec section 7: whether to match steps is investigation I5's call).
- Unranked: arms below their group's highest rung with results (stopped before it), with the
  rung they reached and their IQM there; arms that never ran are only counted.
- Arm table (spec 5.6): every arm with its status, stop reason, current rung, IQM and CI.
- Determinism: every list is sorted by a stable key (group label, then rank or label), and
  each arm's values are computed in seed order, so the JSON is byte-identical for the same
  state whatever the order of the arm list or of the results.

W&B: `WandbReportSink` logs each table as a `wandb.Table` in one sweep-level run. Checked
against the installed wandb 0.31.2 source: `wandb/sdk/data_types/table.py` `Table.__init__`
(`columns`, `data`, `allow_mixed_types`); `wandb.init(..., job_type=..., reinit="create_new")`
as in `resetsweep.metrics.WandbSink`.
"""

import json
import logging
import os
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np

from resetsweep.metrics import JsonlSink, WandbMode
from resetsweep.sweep.arms import Arm, group_label
from resetsweep.sweep.decisions import Decision, ReasonClass, StopReason
from resetsweep.sweep.duplicates import RunKey, duplicate_classes
from resetsweep.sweep.scheduler import (
    ANCHOR_METHOD,
    LIVE_STATUSES,
    ArmState,
    GroupKey,
    GroupState,
    group_of,
)
from resetsweep.sweep.stats import bootstrap_ci, iqm, normalise
from resetsweep.train import RunResult

_log = logging.getLogger(__name__)

REPORT_FORMAT: Final = 2
SEED_POLICY: Final = "all_ok_seeds"
DUPLICATES_UNKNOWN: Final = "unknown"
STOPS_UNAVAILABLE: Final = "not available: disagrees with the decision log"
ERROR_NOT_RANKED: Final = "not ranked: the report has an error (see top)"
MIN_SEEDS_CI: Final = 3  # a bootstrap CI on 2 seeds says nothing
# spec section 7: a group's ranked arms whose mean optimizer step shares differ by more than this
# factor are flagged.
OPTIMIZER_STEP_IMBALANCE: Final = 1.5
PER_TASK_COLUMNS: Final = [
    "group",
    "arm",
    "arm_id",
    "state",
    "status",
    "stop_reason",
    "rank",
    "iqm_auc",
    "ci_low",
    "ci_high",
    "seeds_ok",
    "seeds_planned",
    "seed_failures",
    "zero_seeds",
    "rung",
    "normalised",
    "optimizer_step_share",
]
OVERALL_COLUMNS: Final = ["config", "iqm_normalised", "n_tasks"]
STOP_COLUMNS: Final = ["group", "method", "reason", "n"]
DUPLICATE_COLUMNS: Final = ["group", "class", "arm"]
CUT_DUPLICATE_COLUMNS: Final = ["group", "rung", "class", "arm"]
UNRANKED_COLUMNS: Final = [
    "arm",
    "arm_id",
    "status",
    "stop_reason",
    "rung",
    "iqm_auc",
    "seeds_ok",
]
ARM_COLUMNS: Final = [
    "arm",
    "group",
    "status",
    "stop_reason",
    "rung",
    "iqm_auc",
    "ci_low",
    "ci_high",
    "seeds_ok",
]
_ELAPSED_KEY = "elapsed_s"
_OVERALL_HEADING: Final = (
    "## Overall (IQM of per-task normalised AUC, ranked groups only; rows with "
    "different task counts are not comparable)"
)
_GROUP_HEADER: Final = (
    "| rank | arm | status | stop reason | IQM AUC | 95% CI | ok seeds "
    "| seed failures | zero-success seeds | normalised | optimizer step share |"
)
# The stop reason each decision's reason class gives the arms it stops (G3); `no_selection`
# stops none.
_STOP_OF: Final[Mapping[ReasonClass, StopReason]] = {
    "evidence": "cut_evidence",
    "tie_draw": "cut_tie_draw",
    "no_evidence": "cut_no_evidence",
    "dominated": "dominated",
    "failure": "failure",
    "halt": "halted",
}
_STATE_NOTE: Final = {
    "partial": "partial: listed, not ranked",
    "halted": "halted: listed, not ranked",
}


class ReportInconsistencyError(RuntimeError):
    """The scheduler state contradicts itself (the decision log, or a group's seed counts).
    `write_report` raises it after writing the report, whose `error` names the problem."""


class ReportSource(Protocol):
    """What the report reads from the scheduler."""

    @property
    def rung_budgets(self) -> tuple[int, ...]: ...

    def states(self) -> tuple[ArmState, ...]: ...

    def rung_results(self, arm: Arm, rung: int) -> list[RunResult]: ...

    def group_states(self) -> Mapping[GroupKey, GroupState]: ...

    def decisions(self) -> Sequence[Decision]: ...

    def seed_failures(self, arm: Arm) -> int: ...

    def arm_id(self, arm: Arm, rung: int) -> str: ...


class ReportSink(Protocol):
    """The sweep-level sink: live scalars during the sweep, tables and a summary at the end."""

    def log(self, elapsed_s: float, data: dict[str, float]) -> None: ...

    def log_table(
        self, name: str, columns: list[str], rows: list[list[object]]
    ) -> None: ...

    def summary(self, data: dict[str, float | str]) -> None: ...

    def close(self) -> None: ...


class NullReportSink:
    def log(self, elapsed_s: float, data: dict[str, float]) -> None:
        del elapsed_s, data

    def log_table(
        self, name: str, columns: list[str], rows: list[list[object]]
    ) -> None:
        del name, columns, rows

    def summary(self, data: dict[str, float | str]) -> None:
        del data

    def close(self) -> None:
        pass


class GuardedSweepSink:
    """The sweep-level sink used during a paid sweep: a W&B outage must never stop it.

    Every live `log` and every `summary` is first written to `jsonl`, the local copy in the
    state dir, with the running `sink_errors` count. Then it is forwarded to `primary` (W&B).
    Any exception from `primary` is an operating error: it is logged at ERROR level with its
    text, counted, and the sweep goes on. This is not `metrics.MultiSink`, which forwards with
    no isolation, so a raising first sink would stop the JSONL write too. Tables are not
    written to the JSONL: they are all in report.json. A JSONL (local disk) failure still raises.
    """

    def __init__(self, primary: ReportSink, jsonl: JsonlSink) -> None:
        self._primary = primary
        self._jsonl = jsonl
        self.sink_errors = 0

    def failed(self, what: str, error: BaseException) -> None:
        """Count and log a failure of the primary sink (also used when it cannot start)."""
        self.sink_errors += 1
        _log.error(
            "sweep sink %s failed (%d so far): %r; the sweep continues, metrics are in the JSONL",
            what,
            self.sink_errors,
            error,
        )

    def log(self, elapsed_s: float, data: dict[str, float]) -> None:
        try:
            self._primary.log(elapsed_s, data)
        except Exception as e:  # noqa: BLE001 # any W&B error is an operating error here
            self.failed("log", e)
        row = {**data, "elapsed_s": elapsed_s, "sink_errors": float(self.sink_errors)}
        self._jsonl.log(round(elapsed_s), row)

    def log_table(
        self, name: str, columns: list[str], rows: list[list[object]]
    ) -> None:
        try:
            self._primary.log_table(name, columns, rows)
        except Exception as e:  # noqa: BLE001 # any W&B error is an operating error here
            self.failed(f"log_table {name!r}", e)

    def summary(self, data: dict[str, float | str]) -> None:
        try:
            self._primary.summary(data)
        except Exception as e:  # noqa: BLE001 # any W&B error is an operating error here
            self.failed("summary", e)
        self._jsonl.summary({**data, "sink_errors": float(self.sink_errors)})

    def close(self) -> None:
        try:
            self._primary.close()
        except Exception as e:  # noqa: BLE001 # any W&B error is an operating error here
            self.failed("close", e)
        finally:
            self._jsonl.close()


class WandbReportSink:
    """The sweep-level W&B run: live scalars plotted against `elapsed_s` (session seconds,
    declared with `define_metric` as in `metrics.WandbSink`), then the report tables.
    `config` must hold no secrets."""

    def __init__(
        self, *, project: str, group: str, mode: WandbMode, config: Mapping[str, object]
    ) -> None:
        import wandb

        from resetsweep.metrics import _secret_like_keys  # pyright: ignore[reportPrivateUsage] # one shared secret check

        bad = _secret_like_keys(config)
        if bad:
            raise ValueError(
                f"W&B config has secret-like keys {bad}; secrets must never be logged"
            )
        self._wandb = wandb
        self._run = wandb.init(
            project=project,
            group=group,
            name=f"{group}-sweep",
            job_type="sweep",
            config=dict(config),
            mode=mode,
            reinit="create_new",
        )
        self._run.define_metric(_ELAPSED_KEY)
        self._run.define_metric("*", step_metric=_ELAPSED_KEY)
        self._closed = False

    def log(self, elapsed_s: float, data: dict[str, float]) -> None:
        self._run.log({**data, _ELAPSED_KEY: elapsed_s})

    def log_table(
        self, name: str, columns: list[str], rows: list[list[object]]
    ) -> None:
        # Table's `columns` is list[ColumnKey] (str | int), invariant; copy into that type.
        keys: list[str | int] = list(columns)
        table = self._wandb.Table(columns=keys, data=rows, allow_mixed_types=True)
        self._run.log({name: table})

    def summary(self, data: dict[str, float | str]) -> None:
        self._run.summary.update(data)

    def close(self) -> None:
        if not self._closed:
            self._run.finish()
            self._closed = True


# --- building ----------------------------------------------------------------------------------


def _config_of(arm: Arm) -> str:
    """The arm label without its task: the same method x score across tasks."""
    return arm.label().split("/", 1)[1]


def _group_json(group: GroupKey) -> dict[str, Any]:
    return {"task": group[0], "task_kw": dict(group[1])}


def _ok_by_seed(results: Sequence[RunResult]) -> list[RunResult]:
    """The ok results in seed order, so no value depends on arrival order."""
    return sorted((r for r in results if r.status == "ok"), key=lambda r: r.seed)


def _summary(
    results: Sequence[RunResult],
) -> tuple[float | None, list[float] | None, int]:
    """(IQM, [CI low, CI high], ok seeds) over every ok result: IQM None without one, CI None
    below `MIN_SEEDS_CI` seeds."""
    ok = _ok_by_seed(results)
    if not ok:
        return None, None, 0
    aucs = np.asarray([r.auc for r in ok], dtype=float)
    if len(ok) < MIN_SEEDS_CI:
        return iqm(aucs), None, len(ok)
    lo, hi = bootstrap_ci(aucs, seed=0)
    return iqm(aucs), [lo, hi], len(ok)


def _step_share(results: Sequence[RunResult]) -> tuple[float | None, int]:
    """(mean over the ok results of optimizer steps taken / planned, their count); None
    without an ok result."""
    ok = _ok_by_seed(results)
    if not ok:
        return None, 0
    shares = [r.optimizer_steps / r.optimizer_steps_planned for r in ok]
    return float(np.mean(shares)), len(ok)


def _step_imbalance(rows: Sequence[Mapping[str, Any]]) -> tuple[bool, float | None]:
    """(flag, max/min step share) over the ranked rows (module docstring)."""
    shares = [
        r["optimizer_step_share"]
        for r in rows
        if r["rank"] is not None and r["optimizer_step_share"] is not None
    ]
    if len(shares) < 2:
        return False, None
    low, high = min(shares), max(shares)
    if low == 0.0:  # an arm that never stepped: unbounded, and certainly imbalanced
        return True, None
    ratio = high / low
    return ratio > OPTIMIZER_STEP_IMBALANCE, ratio


def _arm_row(source: ReportSource, st: ArmState, gs: GroupState) -> dict[str, Any]:
    results = source.rung_results(st.arm, gs.rung)
    value, ci, n_ok = _summary(results)
    step_share, step_seeds = _step_share(results)
    return {
        "label": st.arm.label(),
        "arm_id": source.arm_id(st.arm, gs.rung),
        "method": st.arm.method,
        "config": _config_of(st.arm),
        "status": st.status,
        "stop_reason": st.stop_reason,
        "rung": gs.rung,
        "rank": None,
        "iqm_auc": value,
        "ci": ci,
        "normalised": None,
        "seeds_ok": n_ok,
        "seeds_planned": gs.seeds_planned,
        "seed_failures": source.seed_failures(st.arm),
        "short_seeds": n_ok < gs.seeds_planned,
        "zero_seeds": sum(
            1 for r in results if r.status == "ok" and r.final_success == 0.0
        ),
        "optimizer_step_share": step_share,
        "optimizer_step_seeds": step_seeds,
    }


def _seed_mismatch(rows: Sequence[Mapping[str, Any]], gs: GroupState) -> str | None:
    """The live rows' ok seeds must be the group state's (spec 4.7): both count the same
    results, so a difference is a broken invariant. Returns its description, or None."""
    ours = {r["label"]: r["seeds_ok"] for r in rows if r["status"] in LIVE_STATUSES}
    if ours == dict(gs.seeds_ok):
        return None
    return (
        f"group {group_label(gs.group)}: seeds_ok from the results {sorted(ours.items())} "
        f"differ from the group state {sorted(gs.seeds_ok.items())}"
    )


def _rank_and_normalise(
    rows: list[dict[str, Any]], gs: GroupState
) -> tuple[bool, str | None]:
    """Fill `rank` and `normalised` in place (module docstring). Returns (ranked, why the
    group has no normalised score, or None when it has one)."""
    if gs.state != "complete":
        return False, f"group {gs.state}: not ranked"
    anchors = [
        r for r in rows if r["method"] == ANCHOR_METHOD and r["status"] in LIVE_STATUSES
    ]
    if len(anchors) > 1:
        raise RuntimeError(f"group {group_label(gs.group)} has two live anchors")
    if not anchors:
        return False, f"no live anchor {ANCHOR_METHOD}"
    (anchor,) = anchors
    if anchor["seeds_ok"] < gs.seeds_planned:
        return False, (
            f"anchor {ANCHOR_METHOD} has {anchor['seeds_ok']}/{gs.seeds_planned} seeds"
        )
    ranked = sorted(
        (
            r
            for r in rows
            if r["status"] in LIVE_STATUSES and r["seeds_ok"] >= gs.seeds_planned
        ),
        key=lambda r: (-r["iqm_auc"], r["label"]),
    )
    for i, r in enumerate(ranked):
        tied = i > 0 and r["iqm_auc"] == ranked[i - 1]["iqm_auc"]
        r["rank"] = ranked[i - 1]["rank"] if tied else i + 1
    low, high = anchor["iqm_auc"], ranked[0]["iqm_auc"]
    if high <= low:
        return True, f"{ANCHOR_METHOD} is the best arm: nothing to scale by"
    for r in ranked:
        r["normalised"] = normalise(r["iqm_auc"], low=low, high=high)
    return True, None


def _duplicates(
    source: ReportSource, members: Sequence[ArmState], rung: int
) -> list[list[str]] | str:
    runs = [
        RunKey(st.arm.label(), r.seed, r.train_fingerprint)
        for st in members
        for r in source.rung_results(st.arm, rung)
        if r.status == "ok"
    ]
    if not runs or any(not r.fingerprint for r in runs):
        return DUPLICATES_UNKNOWN  # a run without a fingerprint could match any other
    return [list(c) for c in duplicate_classes(runs)]


def _duplicates_at_cuts(
    decisions: Sequence[Decision], group: GroupKey
) -> list[dict[str, Any]]:
    label = group_label(group)
    return sorted(
        (
            {"rung": d.rung, "classes": [list(c) for c in d.duplicates]}
            for d in decisions
            if d.kind == "promotion" and d.group == label
        ),
        key=lambda x: x["rung"],
    )


def _stops(
    states: Sequence[ArmState], decisions: Sequence[Decision]
) -> list[dict[str, Any]]:
    """Every stopped arm once, by (group, method, stop reason), after checking each stop
    reason against the one decision that names the arm (G3). Raises
    ReportInconsistencyError when the states and the log disagree."""
    by_label: dict[str, ArmState] = {}
    for st in states:
        if st.arm.label() in by_label:
            raise RuntimeError(f"two arms share the label {st.arm.label()}")
        by_label[st.arm.label()] = st
    logged: dict[str, StopReason] = {}
    for d in decisions:
        for label in d.stopped:
            if label in logged:
                raise ReportInconsistencyError(
                    f"{label} is stopped twice in the decision log"
                )
            reason = _STOP_OF.get(d.reason)
            if reason is None:
                raise ReportInconsistencyError(f"a {d.reason!r} decision stops {label}")
            logged[label] = reason
    held = {
        label: st.stop_reason
        for label, st in by_label.items()
        if st.status not in LIVE_STATUSES
    }
    if held != logged:
        differ = sorted(
            label
            for label in held.keys() | logged.keys()
            if held.get(label) != logged.get(label)
        )
        raise ReportInconsistencyError(
            f"stopped arms disagree with the decision log (G3): {len(differ)} arms, "
            f"first {differ[:5]}"
        )
    counts = Counter(
        (group_label(group_of(st.arm)), st.arm.method, st.stop_reason)
        for st in by_label.values()
        if st.status not in LIVE_STATUSES
    )
    return [
        {"group": g, "method": m, "reason": r, "n": n}
        for (g, m, r), n in sorted(counts.items())
    ]


def _unranked_row(source: ReportSource, st: ArmState) -> dict[str, Any]:
    value, _, n_ok = _summary(source.rung_results(st.arm, st.rung))
    return {
        "label": st.arm.label(),
        "arm_id": source.arm_id(st.arm, st.rung),
        "status": st.status,
        "stop_reason": st.stop_reason,
        "rung": st.rung,
        "iqm_auc": value,
        "seeds_ok": n_ok,
    }


def _arm_table_row(source: ReportSource, st: ArmState) -> dict[str, Any]:
    value, ci, n_ok = _summary(source.rung_results(st.arm, st.rung))
    return {
        "arm": st.arm.label(),
        "group": group_label(group_of(st.arm)),
        "status": st.status,
        "stop_reason": st.stop_reason,
        "rung": st.rung,
        "iqm_auc": value,
        "ci_low": None if ci is None else ci[0],
        "ci_high": None if ci is None else ci[1],
        "seeds_ok": n_ok,
    }


def _overall(groups: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    scores: dict[str, list[float]] = {}
    for g in groups:
        for r in g["arms"]:
            if r["normalised"] is not None:
                scores.setdefault(r["config"], []).append(r["normalised"])
    return sorted(
        (
            {
                "config": c,
                "iqm_normalised": iqm(np.asarray(sorted(v))),
                "n_tasks": len(v),
            }
            for c, v in scores.items()
        ),
        key=lambda row: (-row["n_tasks"], -row["iqm_normalised"], row["config"]),
    )


def build_report(
    source: ReportSource, *, tick: Callable[[], None] = lambda: None
) -> dict[str, Any]:
    """The report as plain JSON-ready data (see the module docstring). `tick` is called once
    per arm and per group, so a caller can keep its budget heartbeat going. A disagreement
    between the arm states and the decision log, or between a group's seed counts, goes into
    `error` (and `stops` becomes `STOPS_UNAVAILABLE`); a source whose arms and groups do not
    fit together at all raises RuntimeError."""
    last = len(source.rung_budgets) - 1
    states = sorted(source.states(), key=lambda st: st.arm.label())
    group_states = source.group_states()
    members: dict[GroupKey, list[ArmState]] = {}
    for st in states:
        tick()
        group = group_of(st.arm)
        if group not in group_states:
            raise RuntimeError(f"{st.arm.label()} is in no group state")
        members.setdefault(group, []).append(st)

    errors: list[str] = []
    decisions = source.decisions()
    groups: list[dict[str, Any]] = []
    unranked: list[dict[str, Any]] = []
    not_started = 0
    for group in sorted(group_states, key=group_label):
        tick()
        gs = group_states[group]
        mine = members.get(group, [])
        if gs.group != group or any(st.rung > gs.rung for st in mine):
            raise RuntimeError(f"group state of {group_label(group)} is inconsistent")
        on = [st for st in mine if st.rung == gs.rung]
        rows = [_arm_row(source, st, gs) for st in on]
        mismatch = _seed_mismatch(rows, gs)
        if mismatch is not None:
            errors.append(mismatch)
        ranked, reason = _rank_and_normalise(rows, gs)
        imbalanced, step_ratio = _step_imbalance(rows)
        rows.sort(key=lambda r: (r["rank"] is None, r["rank"] or 0, r["label"]))
        groups.append(
            {
                **_group_json(group),
                "state": gs.state,
                "ranked": ranked,
                "rung": gs.rung,
                "seeds_planned": gs.seeds_planned,
                "normalised_reason": reason,
                "optimizer_step_imbalance": imbalanced,
                "optimizer_step_ratio": step_ratio,
                "arms": rows,
                "duplicates": _duplicates(source, on, gs.rung),
                "duplicates_at_cuts": _duplicates_at_cuts(decisions, group),
            }
        )
        for st in mine:
            if st.rung == gs.rung:
                continue
            if st.results:
                unranked.append(_unranked_row(source, st))
            else:
                not_started += 1

    n_complete = sum(g["state"] == "complete" for g in groups)
    provisional = (
        None
        if n_complete == len(groups)
        else f"provisional: {n_complete} of {len(groups)} groups complete"
    )
    unranked.sort(key=lambda r: r["label"])
    arms = sorted(
        (_arm_table_row(source, st) for st in states),
        key=lambda r: (r["group"], r["arm"]),
    )
    stops: list[dict[str, Any]] | str
    try:
        stops = _stops(states, decisions)
    except ReportInconsistencyError as e:
        errors.append(str(e))
        stops = STOPS_UNAVAILABLE
    if errors:
        _unrank(groups)
    return {
        "report_format": REPORT_FORMAT,
        "error": "; ".join(errors) if errors else None,
        "seed_policy": SEED_POLICY,
        "provisional": provisional,
        "final_rung": last,
        "step_budget": source.rung_budgets[last],
        "groups": groups,
        "overall": _overall(groups),
        "stops": stops,
        "unranked": unranked,
        "not_started": not_started,
        "arms": arms,
    }


def _unrank(groups: Sequence[dict[str, Any]]) -> None:
    """An inconsistent state supports no ranking: clear every rank and normalised score in
    place, and the optimizer step flag over the ranked arms with them, keep the rows (with
    their seed counts and step shares) for diagnosis, and say why."""
    for g in groups:
        g["ranked"], g["normalised_reason"] = False, ERROR_NOT_RANKED
        g["optimizer_step_imbalance"], g["optimizer_step_ratio"] = False, None
        for r in g["arms"]:
            r["rank"] = r["normalised"] = None
        g["arms"].sort(key=lambda r: r["label"])


# --- rendering ---------------------------------------------------------------------------------


def _fmt(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _seeds_cell(n_ok: int, planned: int) -> str:
    flag = " none" if n_ok == 0 else " short" if n_ok < planned else ""
    return f"{n_ok}/{planned}{flag}"


def _group_name(g: Mapping[str, Any]) -> str:
    return group_label((g["task"], tuple(g["task_kw"].items())))


def _state_note(g: Mapping[str, Any]) -> str:
    if g["normalised_reason"] == ERROR_NOT_RANKED:
        return f"{g['state']}, {ERROR_NOT_RANKED}"
    if g["state"] != "complete":
        return _STATE_NOTE[g["state"]]
    if g["ranked"]:
        return "complete: ranked on the final round"
    return f"complete, not ranked: {g['normalised_reason']}"


def _step_line(g: Mapping[str, Any]) -> str:
    """The group's optimizer step flag in words (module docstring)."""
    ratio = g["optimizer_step_ratio"]
    if g["optimizer_step_imbalance"]:
        by = "an arm took no step" if ratio is None else f"max/min {ratio:.2f}"
        return (
            f"Optimizer steps are imbalanced: the ranked arms' optimizer step shares differ "
            f"by more than {OPTIMIZER_STEP_IMBALANCE}x ({by}), so their comparison is "
            "confounded by unequal training."
        )
    if ratio is None:
        return "Optimizer step balance: not checked (fewer than two ranked arms)."
    return (
        f"Optimizer steps are balanced: the ranked arms' optimizer step shares are within "
        f"{OPTIMIZER_STEP_IMBALANCE}x (max/min {ratio:.2f})."
    )


def _group_lines(g: Mapping[str, Any]) -> list[str]:
    lines = [f"### {_group_name(g)} ({_state_note(g)})", ""]
    lines.append(f"Rung {g['rung']}, {g['seeds_planned']} seeds planned per arm.")
    if g["normalised_reason"] and g["ranked"]:
        lines.append(f"Not normalised: {g['normalised_reason']}.")
    lines.append(_step_line(g))
    lines += [
        "",
        _GROUP_HEADER,
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a in g["arms"]:
        ci = "-" if a["ci"] is None else f"[{_fmt(a['ci'][0])}, {_fmt(a['ci'][1])}]"
        lines.append(
            f"| {_fmt(a['rank'])} | {a['label']} | {a['status']} | {_fmt(a['stop_reason'])} "
            f"| {_fmt(a['iqm_auc'])} | {ci} | {_seeds_cell(a['seeds_ok'], a['seeds_planned'])} "
            f"| {a['seed_failures']} | {a['zero_seeds']} | {_fmt(a['normalised'])} "
            f"| {_fmt(a['optimizer_step_share'])} |"
        )
    lines.append("")
    dups = g["duplicates"]
    if dups == DUPLICATES_UNKNOWN:
        lines.append(
            "Duplicate classes: unknown (no ok run with a training fingerprint)."
        )
    elif not dups:
        lines.append("Duplicate classes: none.")
    else:
        lines += ["Duplicate classes (arms that trained identically):", ""]
        lines += ["| class | arms |", "|---|---|"]
        lines += [f"| {i} | {', '.join(c)} |" for i, c in enumerate(dups, start=1)]
    lines.append("")
    cuts = [
        (c["rung"], i, members)
        for c in g["duplicates_at_cuts"]
        for i, members in enumerate(c["classes"], start=1)
    ]
    if cuts:
        lines += ["Duplicate classes at earlier cuts (from the decision log):", ""]
        lines += ["| rung | class | arms |", "|---|---|---|"]
        lines += [f"| {r} | {i} | {', '.join(m)} |" for r, i, m in cuts]
        lines.append("")
    return lines


def _overall_lines(rows: Sequence[Mapping[str, Any]], *, has_error: bool) -> list[str]:
    lines = [_OVERALL_HEADING, ""]
    if has_error:
        return [*lines, "No overall score: the report has an error (see top).", ""]
    if not rows:
        return [*lines, "No ranked group has a normalised score.", ""]
    for n in sorted({r["n_tasks"] for r in rows}, reverse=True):
        lines += [f"### In {n} task{'s' if n != 1 else ''}", ""]
        lines += ["| config | IQM normalised | tasks |", "|---|---|---|"]
        lines += [
            f"| {r['config']} | {_fmt(r['iqm_normalised'])} | {r['n_tasks']} |"
            for r in rows
            if r["n_tasks"] == n
        ]
        lines.append("")
    return lines


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Reset-curriculum sweep report", ""]
    if report["error"]:
        lines += [f"**error: {report['error']}**", ""]
    if report["provisional"]:
        lines += [f"**{report['provisional']}**", ""]
    lines.append(
        f"Groups are ranked on the final round (rung {report['final_rung']}, "
        f"{report['step_budget']} env steps per run) once complete and only while `uniform` "
        f"has every final seed; partial and halted groups are listed, not ranked. Each arm "
        f"is scored on all its ok seeds (`{report['seed_policy']}`); an arm with fewer ok "
        "seeds than planned is not ranked. Ranks and normalised scores are descriptive; no "
        "test of differences is made at 5 seeds (spec §8.3)."
    )
    for key, value in report.get("extra", {}).items():
        lines.append(f"- {key}: {_fmt(value)}")
    lines += [
        "",
        *_overall_lines(report["overall"], has_error=report["error"] is not None),
    ]
    lines += ["## Groups", ""]
    for g in report["groups"]:
        lines += _group_lines(g)
    lines += ["## Stops (per group, method and reason)", ""]
    if isinstance(report["stops"], str):
        lines.append(f"Stops: {report['stops']}.")
    else:
        lines += ["| group | method | reason | n |", "|---|---|---|---|"]
        lines += [
            f"| {s['group']} | {s['method']} | {s['reason']} | {s['n']} |"
            for s in report["stops"]
        ]
    lines += ["", "## Unranked arms (stopped before their group's highest rung)", ""]
    lines += [f"{report['not_started']} arms never ran.", ""]
    lines += [
        "| arm | status | stop reason | rung reached | IQM AUC there | ok seeds |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {u['label']} | {u['status']} | {_fmt(u['stop_reason'])} | {u['rung']} "
        f"| {_fmt(u['iqm_auc'])} | {u['seeds_ok']} |"
        for u in report["unranked"]
    ]
    return "\n".join(lines) + "\n"


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _tables(
    report: Mapping[str, Any],
) -> dict[str, tuple[list[str], list[list[object]]]]:
    per_task: list[list[object]] = [
        [
            _group_name(g),
            a["label"],
            a["arm_id"],
            g["state"],
            a["status"],
            a["stop_reason"],
            a["rank"],
            a["iqm_auc"],
            None if a["ci"] is None else a["ci"][0],
            None if a["ci"] is None else a["ci"][1],
            a["seeds_ok"],
            a["seeds_planned"],
            a["seed_failures"],
            a["zero_seeds"],
            a["rung"],
            a["normalised"],
            a["optimizer_step_share"],
        ]
        for g in report["groups"]
        for a in g["arms"]
    ]
    duplicates: list[list[object]] = []
    for g in report["groups"]:
        if g["duplicates"] == DUPLICATES_UNKNOWN:
            duplicates.append([_group_name(g), None, DUPLICATES_UNKNOWN])
            continue
        for i, members in enumerate(g["duplicates"], start=1):
            duplicates += [[_group_name(g), i, label] for label in members]
    at_cuts: list[list[object]] = [
        [_group_name(g), c["rung"], i, label]
        for g in report["groups"]
        for c in g["duplicates_at_cuts"]
        for i, members in enumerate(c["classes"], start=1)
        for label in members
    ]
    stops = [] if isinstance(report["stops"], str) else report["stops"]
    return {
        "per_task": (PER_TASK_COLUMNS, per_task),
        "overall": (
            OVERALL_COLUMNS,
            [[r[c] for c in OVERALL_COLUMNS] for r in report["overall"]],
        ),
        "stops": (STOP_COLUMNS, [[s[c] for c in STOP_COLUMNS] for s in stops]),
        "duplicates": (DUPLICATE_COLUMNS, duplicates),
        "duplicates_at_cuts": (CUT_DUPLICATE_COLUMNS, at_cuts),
        "unranked": (
            UNRANKED_COLUMNS,
            [
                [u["label"], *(u[c] for c in UNRANKED_COLUMNS[1:])]
                for u in report["unranked"]
            ],
        ),
        "arms": (ARM_COLUMNS, [[a[c] for c in ARM_COLUMNS] for a in report["arms"]]),
    }


def write_report(
    scheduler: ReportSource,
    path_md: Path,
    path_json: Path,
    sink: ReportSink,
    *,
    extra: Mapping[str, float | str] | None = None,
    tick: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """Build the report, write `path_md` and `path_json`, log the tables and a summary to
    `sink` (which the caller owns and closes). Returns the report data. When the report has
    an `error` (module docstring), raises ReportInconsistencyError after all of that, so the
    written report names the problem and the caller still fails."""
    report = build_report(scheduler, tick=tick)
    report["extra"] = dict(extra or {})
    _write_atomic(path_json, json.dumps(report, indent=2, allow_nan=False) + "\n")
    _write_atomic(path_md, render_markdown(report))
    for name, (columns, rows) in _tables(report).items():
        sink.log_table(name, columns, rows)
    summary: dict[str, float | str] = {
        **report["extra"],
        "groups": float(len(report["groups"])),
        "complete_groups": float(
            sum(g["state"] == "complete" for g in report["groups"])
        ),
        "unranked_arms": float(len(report["unranked"])),
    }
    if not isinstance(report["stops"], str):
        summary["stopped_arms"] = float(sum(s["n"] for s in report["stops"]))
    if report["provisional"]:
        summary["provisional"] = report["provisional"]
    if report["error"]:
        summary["error"] = report["error"]
    sink.summary(summary)
    if report["error"]:
        raise ReportInconsistencyError(report["error"])
    return report
