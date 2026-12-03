"""Question tables of the sweep results analysis (design spec 6.3, Q2-Q9) and `analyse`, which
writes every table into the database.

Every function but `analyse` is pure: rows from `analysis.arm_rounds` / `analysis.leaderboards`
(and, for cost and diagnostics, the runs) in, a list of plain rows out. Rules that hold in
every table:

- **Rounds never mix.** Every number comes from one round; a row names its `round`, or is
  built from the final-round leaderboard only. Sums of cost are the one exception: money and
  worker time add up across rounds.
- **Evidence.** A row that reports a verdict carries `evidence` (``descriptive`` /
  ``suggestive`` / ``claim``: the tier of the round its numbers come from, not a statement
  about the row) and `statuses` (``authoritative`` when the arms'
  statuses come from the sweep's state files, else ``inferred``). A verdict is a *claim* only
  at the final round under authoritative statuses once the sweep has finished (`is_claim`);
  under inferred statuses, or while the sweep still runs, the final-round membership and the
  seed counts can still change.
- **No invented values.** Where a number cannot be computed the cell is None and a `reason`
  or note column says why. Anchorless and unscaled groups have no normalised score and are
  left out of `overall`'s score.
- **Seed counts** sit next to every IQM (`k`, `n_iqm`, `*_n_ok`, `*_n`).

Paired contrasts are in `contrasts`, the cost table in `cost`; the names all three share are
in `common`. `run_fingerprint` reads a run's training fingerprint for the duplicate table
(spec 5.8) from its summary or its stored history, and is, with `analyse`, the one reader of
the database here.
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from functools import partial
from typing import Any, Final

import numpy as np

from resetsweep.fingerprint import (
    FINGERPRINT_KEYS,
    FingerprintKeyError,
    FingerprintValueError,
    fingerprint_rows,
    is_fingerprint,
)
from resetsweep.results import training_time
from resetsweep.results.analysis import (
    EVIDENCE,
    FINAL_ROUND,
    FLAG_ANCHORLESS,
    FLAG_UNSCALED,
    MIN_SEEDS_VERDICT,
    VERDICT_BETTER,
    VERDICT_NO_DIFFERENCE,
    VERDICT_NO_SIGNAL,
    VERDICT_NOT_TESTED,
    VERDICT_ONE_SEED,
    VERDICT_TOO_FEW_SEEDS,
    VERDICT_WORSE,
    CrossCheck,
    Row,
    arm_rounds,
    check_against_report,
    duplicate_training,
    leaderboards,
)
from resetsweep.results.common import (
    STATUSES_AUTHORITATIVE,
    STATUSES_INFERRED,
    VERDICT_DOESNT_HURT,
    VERDICT_HURTS,
    VERDICT_INCONCLUSIVE,
    Rows,
    any_row,
    arm_statuses,
    by_arm,
    is_claim,
    one_value,
    score_label,
)
from resetsweep.results.contrasts import CONTRAST_FAMILIES, contrasts
from resetsweep.results.cost import USD_BASIS, cost
from resetsweep.results.inference import (
    BootstrapUndefined,
    GroupSample,
    diff_of_means_ci,
    hierarchical_bootstrap_ci,
    spearman,
)
from resetsweep.results.records import RunRecord
from resetsweep.results.store import (
    read_history_rows,
    read_progress,
    read_runs,
    read_snapshot,
    replace_result_tables,
)
from resetsweep.sweep.arms import DENSE_TASKS
from resetsweep.sweep.scheduler import ANCHOR_METHOD
from resetsweep.sweep.stats import iqm

_log = logging.getLogger(__name__)

# Design spec 6.3 Q7: "doesn't hurt" needs the CI of (arm - uniform) to stay at or above this.
DENSE_MARGIN: Final = -0.05
# A normalised-score interval wider than the whole uniform-to-best scale gets a note.
CI_WIDE: Final = 1.0
CI_NOTE_WIDE: Final = (
    "wide: wider than the whole uniform-to-best scale (best barely above uniform in some "
    "groups, or the score differs much between groups)"
)
# Methods that take a population score (spec 6.3 Q3): score effects are read inside each.
SCORED_METHODS: Final = ("buffer_scored", "walk", "genetic", "ball")
TRAP_TASK: Final = "maze_trap"
TWIN_TASK: Final = "maze_trap_twin"
IC_TASKS: Final = (TRAP_TASK, TWIN_TASK, "maze_infeasible", "maze_coinflip")
# The first two are logged by the old sweep's runs only (removed in task 20 of the audit
# fixes, spec section 6); runs without them leave their columns empty (`_ic_metrics`).
IC_METRICS: Final = (
    "never_succeeded_share",
    "sampling_entropy",
    "worst_group_success",
)
_ROUNDS: Final = tuple(sorted(EVIDENCE))
ANALYSIS_META: Final = "analysis_meta"
CROSS_CHECK_MATCH: Final = "match"
CROSS_CHECK_MISMATCH: Final = "mismatch"
CROSS_CHECK_NOT_CHECKED: Final = "not checked"
# Both block publishing (`require_current`), like a mismatch: a report that cannot be
# compared, and a cross-check that found no arm on both sides, confirm nothing.
CROSS_CHECK_NOT_COMPARABLE: Final = "not comparable"
CROSS_CHECK_NOTHING_COMPARED: Final = "nothing compared"
_META_SNAPSHOT_KEYS: Final = (
    "taken_at",
    "statuses_authoritative",
    "sweep_finished",
    "code_commit",
)
_PRUNED: Final = "pruned"
_VERDICT_COLUMNS: Final[Mapping[str | None, str]] = {
    VERDICT_NO_DIFFERENCE: "no_clear_difference",
    VERDICT_NO_SIGNAL: "no_signal",
    VERDICT_ONE_SEED: "one_seed",
    VERDICT_TOO_FEW_SEEDS: "too_few_seeds",
    VERDICT_NOT_TESTED: "not_tested",
    None: "not_compared",
}

# --- helpers ------------------------------------------------------------------------------------


def _board_statuses(leaderboard_rows: Rows) -> str:
    return one_value(
        (r["statuses"] for r in leaderboard_rows),
        what="statuses",
        empty=STATUSES_INFERRED,
    )


def _final_board(leaderboard_final: Rows) -> dict[str, list[Mapping[str, Any]]]:
    """The final-round leaderboard by group, in its own (ranked) order."""
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in leaderboard_final:
        if row["round"] != FINAL_ROUND:
            raise ValueError(
                f"expected the final-round leaderboard, got a row of round {row['round']}"
            )
        groups.setdefault(row["group"], []).append(row)
    return groups


def _task_of(group: str) -> str:
    return group.split("[", 1)[0]


def _furthest_counts(rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """How many arms have each round as the furthest one they ran at."""
    reached = Counter(r["max_round_reached"] for r in rows)
    return {f"furthest_round_{r}": reached.get(r, 0) for r in _ROUNDS}


# --- Q2: overall --------------------------------------------------------------------------------


def _normalised_ci(
    samples: Mapping[str, GroupSample], *, is_anchor: bool
) -> tuple[float | None, float | None, str | None]:
    """(ci_low, ci_high, note) of the IQM over groups of the normalised score."""
    if not samples:
        return None, None, "no scaled group at the final round"
    if is_anchor:
        return None, None, "control: uniform is 0 by definition"
    if len(samples) < 2:
        return None, None, "not computed: needs at least 2 scaled groups"
    try:
        low, high = hierarchical_bootstrap_ci(samples)
    except BootstrapUndefined as e:
        return None, None, f"not computed: {e}"
    notes: list[str] = []
    # Reported as computed, never clipped: normalising on resampled anchors extrapolates
    # when a group's best arm barely beats uniform.
    if high - low > CI_WIDE:
        notes.append(CI_NOTE_WIDE)
    single = sum(len(g.arm) == 1 for g in samples.values())
    if single:
        notes.append(
            f"1 seed per arm in {single} of {len(samples)} groups: no seed-to-seed "
            "uncertainty from those, only the spread between groups"
        )
    return low, high, "; ".join(notes) or None


def _overall_row(
    config: str,
    arms: Sequence[Mapping[str, Any]],
    finals: Sequence[Mapping[str, Any]],
    board: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    n_groups: int,
    statuses: str,
    sweep_finished: bool,
) -> Row:
    evidence = EVIDENCE[FINAL_ROUND]
    authoritative = statuses == STATUSES_AUTHORITATIVE
    can_claim = authoritative and sweep_finished
    counts = Counter[str]()
    for row in finals:
        verdict = row["verdict"]
        if verdict in (VERDICT_BETTER, VERDICT_WORSE):
            claim = is_claim(
                verdict,
                evidence=evidence,
                statuses=statuses,
                sweep_finished=sweep_finished,
            )
            counts[verdict if claim else f"provisional_{verdict}"] += 1
        else:
            counts[_VERDICT_COLUMNS[verdict]] += 1
    scaled = [r for r in finals if r["normalised"] is not None]
    samples: dict[str, GroupSample] = {}
    for row in scaled:
        group = board[row["group"]]
        (uniform,) = [r for r in group if r["method"] == ANCHOR_METHOD]
        best = min(group, key=lambda r: r["rank"])
        # One arm, one resample: the row's arm may be the group's best arm or `uniform`.
        role = (
            "best"
            if row["arm"] == best["arm"]
            else "uniform"
            if row["arm"] == uniform["arm"]
            else None
        )
        samples[row["group"]] = GroupSample(
            arm=row["aucs_iqm"],
            uniform=uniform["aucs_iqm"],
            best=best["aucs_iqm"],
            arm_role=role,
        )
    method = arms[0]["method"]
    ci_low, ci_high, ci_note = _normalised_ci(
        samples, is_anchor=method == ANCHOR_METHOD
    )
    pruned = {
        f"pruned_at_round_{r}": sum(
            a["status"] == _PRUNED and a["max_round_reached"] == r for a in arms
        )
        if authoritative
        else None  # pruned, failed or still waiting: only the state can tell
        for r in _ROUNDS
        if r != FINAL_ROUND
    }
    return {
        "config": config,
        "method": method,
        "score": arms[0]["score"],
        "evidence": evidence,
        "statuses": statuses,
        "n_groups_run": len(arms),
        "n_groups_not_run": n_groups - len(arms),
        **_furthest_counts(arms),
        **pruned,
        "n_groups_final": len(finals),
        # None, not 0, under inferred statuses or an unfinished sweep: no verdict can be a
        # claim there.
        VERDICT_BETTER: counts[VERDICT_BETTER] if can_claim else None,
        VERDICT_WORSE: counts[VERDICT_WORSE] if can_claim else None,
        "provisional_better": counts[f"provisional_{VERDICT_BETTER}"],
        "provisional_worse": counts[f"provisional_{VERDICT_WORSE}"],
        **{column: counts[column] for column in _VERDICT_COLUMNS.values()},
        "k_by_group": {r["group"]: r["k"] for r in finals},
        "n_groups_scaled": len(scaled),
        "groups_scaled": [r["group"] for r in scaled],
        "iqm_normalised": iqm(np.asarray([r["normalised"] for r in scaled]))
        if scaled
        else None,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_note": ci_note,
    }


def overall(
    leaderboard_final: Rows, arm_rounds_rows: Rows, *, sweep_finished: bool = False
) -> list[Row]:
    """Q2, one row per configuration (the arm label without its task), by label.

    Across the task groups: in how many the config ran (`n_groups_run`, and
    `n_groups_not_run` of all groups in `arm_rounds_rows`), the furthest round it ran at
    there (`furthest_round_0/1/2`), and `pruned_at_round_0/1` (status ``pruned`` in the
    sweep's state; None under inferred statuses, which cannot tell pruned from failed or
    still waiting).

    Final-round verdicts against `uniform` are counted over the `n_groups_final` groups where
    the config is on the final leaderboard: `better` / `worse` only when they are claims
    (`is_claim`; both are None under inferred statuses and while the sweep is not finished:
    `sweep_finished` defaults to False), else `provisional_better` /
    `provisional_worse`; `no_clear_difference`, `no_signal`, `not_tested` (fewer than 8
    paired seeds, spec 8.3) and `not_compared` (`uniform` itself, or an anchorless group).
    `one_seed` and `too_few_seeds` are always 0 since spec 8.3 (the leaderboard no longer
    gives those verdicts); they are kept because the dashboard reads them. `k_by_group` is the seed count behind each.

    `iqm_normalised` is the IQM over the `n_groups_scaled` groups where the config has a
    normalised score (anchored and scaled groups only; listed in `groups_scaled`), with
    `ci_low`/`ci_high` from `inference.hierarchical_bootstrap_ci` (2,000 resamples, seed 0)
    when there are at least two such groups. Where the config is the group's best arm its
    resample is the best anchor's (`GroupSample.arm_role`), so a config that is best in every
    scaled group has the interval (1.0, 1.0): that is the scale's definition, not a result. The interval is reported exactly as computed;
    `ci_note` says when it is wider than 1.0, when groups with one seed per arm add no
    seed-to-seed uncertainty to it, or why there is none.
    """
    board = _final_board(leaderboard_final)
    statuses = _board_statuses(leaderboard_final)
    arms_by_config: dict[str, list[Mapping[str, Any]]] = {}
    for rounds in by_arm(arm_rounds_rows).values():
        row = any_row(rounds)
        arms_by_config.setdefault(row["config"], []).append(row)
    finals_by_config: dict[str, list[Mapping[str, Any]]] = {}
    for row in sorted(leaderboard_final, key=lambda r: r["group"]):
        finals_by_config.setdefault(row["config"], []).append(row)
    n_groups = len({r["group"] for r in arm_rounds_rows})
    return [
        _overall_row(
            config,
            arms_by_config[config],
            finals_by_config.get(config, []),
            board,
            n_groups=n_groups,
            statuses=statuses,
            sweep_finished=sweep_finished,
        )
        for config in sorted(arms_by_config)
    ]


# --- Q3: method and score effect ----------------------------------------------------------------


def _best(finals: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """The highest-IQM row (the leaderboard's own order breaks ties)."""
    return min(finals, key=lambda r: r["rank"]) if finals else None


def _median(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return float(statistics.median(present)) if present else None


def method_effect(leaderboard_final: Rows, arm_rounds_rows: Rows) -> list[Row]:
    """Q3, one row per (group, method): the method's `n_configs` arms in the group, the
    furthest round each ran at (`furthest_round_0/1/2`), and over its `n_final` arms on the
    final leaderboard the best and the median normalised score and IQM AUC (each arm on the
    group's common `k` seeds). Normalised values are None in an anchorless or unscaled group
    (see `group_flags`). The best of several settings is an optimistic pick."""
    board = _final_board(leaderboard_final)
    statuses = _board_statuses(leaderboard_final)
    arms: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for rounds in by_arm(arm_rounds_rows).values():
        row = any_row(rounds)
        arms.setdefault((row["group"], row["method"]), []).append(row)
    out: list[Row] = []
    for group, method in sorted(arms):
        ranked = board.get(group, [])
        finals = [r for r in ranked if r["method"] == method]
        best = _best(finals)
        out.append(
            {
                "group": group,
                "method": method,
                "evidence": EVIDENCE[FINAL_ROUND],
                "statuses": statuses,
                "group_flags": list(ranked[0]["group_flags"]) if ranked else [],
                "n_configs": len(arms[group, method]),
                **_furthest_counts(arms[group, method]),
                "n_final": len(finals),
                "k": ranked[0]["n_iqm"] if ranked else None,
                "best_arm": best and best["arm"],
                "best_iqm_auc": best and best["iqm_k"],
                "best_normalised": best and best["normalised"],
                "median_iqm_auc": _median([r["iqm_k"] for r in finals]),
                "median_normalised": _median([r["normalised"] for r in finals]),
            }
        )
    return out


def score_effect(leaderboard_final: Rows, arm_rounds_rows: Rows) -> list[Row]:
    """Q3, one row per (group, method, score) for the methods that take a population score
    (`SCORED_METHODS`), so a score is read inside one method. `score_label` includes the
    score's settings; the `n_arms` arms behind a row differ in method settings only.
    `furthest_round` is the furthest round any of them ran at; the `best_*` fields describe
    the best of the `n_final` arms on the final leaderboard (None when there is none),
    with its comparison against `uniform` as on the leaderboard: `best_k`,
    `best_prob_improvement`, `best_p_perm`, `best_p_bh` and `best_verdict`."""
    board = _final_board(leaderboard_final)
    statuses = _board_statuses(leaderboard_final)
    arms: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for rounds in by_arm(arm_rounds_rows).values():
        row = any_row(rounds)
        if row["method"] in SCORED_METHODS:
            key = (row["group"], row["method"], score_label(row))
            arms.setdefault(key, []).append(row)
    out: list[Row] = []
    for key in sorted(arms):
        group, method, label = key
        ranked = board.get(group, [])
        finals = [
            r for r in ranked if r["method"] == method and score_label(r) == label
        ]
        best = _best(finals)
        out.append(
            {
                "group": group,
                "method": method,
                "score": arms[key][0]["score"],
                "score_label": label,
                "evidence": EVIDENCE[FINAL_ROUND],
                "statuses": statuses,
                "group_flags": list(ranked[0]["group_flags"]) if ranked else [],
                "n_arms": len(arms[key]),
                "furthest_round": max(a["max_round_reached"] for a in arms[key]),
                "n_final": len(finals),
                "best_arm": best and best["arm"],
                "best_iqm_auc": best and best["iqm_k"],
                "best_n_iqm": best and best["n_iqm"],
                "best_normalised": best and best["normalised"],
                "best_raw_diff_vs_uniform": best and best["raw_diff_vs_uniform"],
                "best_k": best and best["k"],
                "best_prob_improvement": best and best["prob_improvement"],
                "best_p_perm": best and best["p_perm"],
                "best_p_bh": best and best["p_bh"],
                "best_verdict": best and best["verdict"],
            }
        )
    return out


# --- Q5: task variants --------------------------------------------------------------------------


def task_variants(leaderboard_rows: Rows) -> list[Row]:
    """Q5, descriptive: one row per (task, round, config, group) for every config that is on
    the leaderboard of at least two groups of one task at that round (`maze` and
    `maze[lanes=5]`, the `maze_trap` scales). Each group has its own `uniform` and its own
    0-1 scale, so `normalised` values are side by side, not on one scale; `iqm_k` (on
    `n_iqm` seeds) and `raw_diff_vs_uniform` are next to it, with the leaderboard's
    comparison against that group's `uniform` (`k`, `prob_improvement`, `p_perm`, `p_bh`,
    `verdict`)."""
    found: dict[tuple[str, int, str], list[Mapping[str, Any]]] = {}
    for row in leaderboard_rows:
        key = (_task_of(row["group"]), row["round"], row["config"])
        found.setdefault(key, []).append(row)
    out: list[Row] = []
    for (task, round, config), rows in sorted(found.items()):
        if len(rows) < 2:
            continue
        out.extend(
            {
                "task": task,
                "round": round,
                "evidence": row["evidence"],
                "statuses": row["statuses"],
                "config": config,
                "group": row["group"],
                "n_groups_with_config": len(rows),
                "iqm_k": row["iqm_k"],
                "n_iqm": row["n_iqm"],
                "normalised": row["normalised"],
                "raw_diff_vs_uniform": row["raw_diff_vs_uniform"],
                "k": row["k"],
                "prob_improvement": row["prob_improvement"],
                "p_perm": row["p_perm"],
                "p_bh": row["p_bh"],
                "verdict": row["verdict"],
                "group_flags": list(row["group_flags"]),
            }
            for row in sorted(rows, key=lambda r: r["group"])
        )
    return out


# --- Q6: diagnostics ----------------------------------------------------------------------------


def _trap_vs_twin(arm_rounds_rows: Rows) -> list[Row]:
    rows = {(r["group"], r["config"], r["round"]): r for r in arm_rounds_rows}
    out: list[Row] = []
    for group, config, round in sorted(rows):
        twin = rows.get((TWIN_TASK, config, round))
        if group != TRAP_TASK or twin is None:
            continue
        trap = rows[group, config, round]
        trap_iqm: float | None = trap["iqm_auc"]
        twin_iqm: float | None = twin["iqm_auc"]
        out.append(
            {
                "kind": "trap_vs_twin",
                "config": config,
                "round": round,
                "evidence": EVIDENCE[round],
                "trap_iqm_auc": trap_iqm,
                "trap_n_ok": trap["seeds_ok"],
                "twin_iqm_auc": twin_iqm,
                "twin_n_ok": twin["seeds_ok"],
                "diff_trap_minus_twin": None
                if trap_iqm is None or twin_iqm is None
                else trap_iqm - twin_iqm,
            }
        )
    return out


def _finite(value: Any) -> float | None:
    """A summary value as a finite float; None for missing, null, NaN and infinity (W&B
    stores NaN as the string "NaN")."""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _ic_metrics(runs: Sequence[RunRecord]) -> list[Row]:
    cells: dict[tuple[str, str, int], list[RunRecord]] = {}
    for r in runs:
        if r.kind != "sweep" or r.status != "ok" or r.task not in IC_TASKS:
            continue
        if r.group_label is None or r.config_label is None or r.round is None:
            raise ValueError(f"sweep run {r.wandb_id} has no labels or round")
        cells.setdefault((r.group_label, r.config_label, r.round), []).append(r)
    out: list[Row] = []
    for (group, config, round), cell in sorted(cells.items()):
        summaries = [json.loads(r.summary_json) for r in cell]
        row: Row = {
            "kind": "ic",
            "group": group,
            "config": config,
            "method": cell[0].method,
            "score": cell[0].score,
            "round": round,
            "evidence": EVIDENCE[round],
            "n_ok": len(cell),
        }
        for metric in IC_METRICS:
            values = [_finite(s.get(f"ic/{metric}")) for s in summaries]
            present = [v for v in values if v is not None]
            row[f"{metric}_iqm"] = iqm(np.asarray(present)) if present else None
            row[f"{metric}_n"] = len(present)
        out.append(row)
    return out


def diagnostics(arm_rounds_rows: Rows, runs: Sequence[RunRecord]) -> list[Row]:
    """Q6, descriptive, two kinds of row (`kind`):

    - ``trap_vs_twin``: per config and round present on both `maze_trap` and
      `maze_trap_twin`, each side's IQM AUC over its own ok seeds (`*_n_ok`) and
      `diff_trap_minus_twin`. The two sides are different tasks with independent seeds;
      nothing is tested.
    - ``ic``: per (group, config, round) on the diagnostic maze tasks (`IC_TASKS`, task
      variants included), the IQM over the ok runs of each `ic/*` final in the run summary
      (`IC_METRICS`), with the number of runs that have a finite value (`*_n`).
    """
    return [*_trap_vs_twin(arm_rounds_rows), *_ic_metrics(runs)]


# --- Q7: dense sanity tasks ---------------------------------------------------------------------


def dense_verdict(ci_low: float, ci_high: float) -> str:
    """``doesn't hurt`` when the whole interval of (arm - uniform) is at or above the margin
    (-0.05 AUC), ``hurts`` when it is wholly below, else ``inconclusive``."""
    if ci_low >= DENSE_MARGIN:
        return VERDICT_DOESNT_HURT
    if ci_high < DENSE_MARGIN:
        return VERDICT_HURTS
    return VERDICT_INCONCLUSIVE


def dense_check(leaderboard_final: Rows, *, sweep_finished: bool = False) -> list[Row]:
    """Q7, one row per finalist on a dense task (`arms.DENSE_TASKS`) other than `uniform`:
    the 95% bootstrap interval of mean(arm) - mean(uniform) on the k seeds the arm shares
    with `uniform` (the leaderboard's `aucs_k`, `uniform_aucs_k`; `inference.diff_of_means_ci`,
    seed 0) and `dense_verdict`. ``not tested`` (with the
    `reason`) when k < 3 or the group has no `uniform`. `claim` as in `is_claim`, which
    needs `sweep_finished` (False unless the caller says the sweep is over)."""
    out: list[Row] = []
    for group, rows in sorted(_final_board(leaderboard_final).items()):
        if _task_of(group) not in DENSE_TASKS:
            continue
        anchored = FLAG_ANCHORLESS not in rows[0]["group_flags"]
        for row in rows:
            if anchored and row["method"] == ANCHOR_METHOD:
                continue
            ci_low = ci_high = reason = None
            verdict = VERDICT_NOT_TESTED
            if not anchored:
                reason = "no `uniform` in the group at the final round"
            elif row["k"] < MIN_SEEDS_VERDICT:
                reason = (
                    f"fewer than {MIN_SEEDS_VERDICT} common ok seeds (k = {row['k']})"
                )
            else:
                ci_low, ci_high = diff_of_means_ci(row["aucs_k"], row["uniform_aucs_k"])
                verdict = dense_verdict(ci_low, ci_high)
            out.append(
                {
                    "group": group,
                    "arm": row["arm"],
                    "config": row["config"],
                    "method": row["method"],
                    "score": row["score"],
                    "round": FINAL_ROUND,
                    "evidence": row["evidence"],
                    "statuses": row["statuses"],
                    "k": row["k"],
                    "iqm_k": row["iqm_k"],
                    "n_iqm": row["n_iqm"],
                    "mean_diff_vs_uniform": row["mean_diff_vs_uniform"],
                    "prob_improvement": row["prob_improvement"],
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "margin": DENSE_MARGIN,
                    "verdict": verdict,
                    "claim": is_claim(
                        verdict,
                        evidence=row["evidence"],
                        statuses=row["statuses"],
                        sweep_finished=sweep_finished,
                    ),
                    "reason": reason,
                }
            )
    return out


# --- Q8: pruning audit --------------------------------------------------------------------------


def _rank_correlation(
    earlier: Mapping[str, float], later: Mapping[str, float]
) -> tuple[float | None, int, str | None]:
    """(Spearman, n, reason) over the arms with an IQM at both rounds."""
    common = sorted(set(earlier) & set(later))
    x = [earlier[a] for a in common]
    y = [later[a] for a in common]
    if len(common) < 3:
        return None, len(common), "fewer than 3 arms with an ok seed at both rounds"
    if len(set(x)) == 1 or len(set(y)) == 1:
        return None, len(common), "a side is constant: rank correlation is undefined"
    return spearman(x, y), len(common), None


def _leader(iqms: Mapping[str, float]) -> tuple[str | None, int]:
    """(the arm with the highest IQM, or None when several share it; how many share it)."""
    if not iqms:
        return None, 0
    top = max(iqms.values())
    leaders = sorted(a for a, v in iqms.items() if v == top)
    return (leaders[0] if len(leaders) == 1 else None), len(leaders)


def _audit_row(group: str, rows: Sequence[Mapping[str, Any]], statuses: str) -> Row:
    iqms: dict[int, dict[str, float]] = {r: {} for r in _ROUNDS}
    for row in rows:
        if row["iqm_auc"] is not None:
            iqms[row["round"]][row["arm"]] = row["iqm_auc"]
    out: Row = {"group": group, "statuses": statuses}
    for early, late in ((0, 1), (0, 2), (1, 2)):
        rho, n, reason = _rank_correlation(iqms[early], iqms[late])
        out[f"spearman_r{early}_r{late}"] = rho
        out[f"n_r{early}_r{late}"] = n
        out[f"reason_r{early}_r{late}"] = reason
    first, first_tied = _leader(iqms[0])
    last, last_tied = _leader(iqms[FINAL_ROUND])
    reason = None
    if not iqms[0] or not iqms[FINAL_ROUND]:
        reason = "no arm with an ok seed at round 0 or at the final round"
    elif first is None:
        reason = f"round-0 leader tied among {first_tied} arms"
    elif last is None:
        reason = f"final-round leader tied among {last_tied} arms"
    uniform = [
        r["aucs_ok"]
        for r in rows
        if r["method"] == ANCHOR_METHOD and r["round"] == FINAL_ROUND
    ]
    aucs = uniform[0] if uniform else []
    out.update(
        {
            "r0_leader": first,
            "r0_leaders_tied": first_tied,
            "final_leader": last,
            "final_leaders_tied": last_tied,
            "final_leader_ran_at_r0": None if last is None else last in iqms[0],
            "leader_same": first == last if reason is None else None,
            "leader_reason": reason,
            "uniform_n_final": len(aucs),
            "uniform_sd_final": float(np.std(aucs, ddof=1)) if len(aucs) >= 2 else None,
        }
    )
    return out


def pruning_audit(arm_rounds_rows: Rows) -> list[Row]:
    """Q8, one row per group. Every IQM here is an arm's IQM AUC over its own ok seeds at one
    round (`arm_rounds`), as on the leaderboard (spec 8.3).

    - `spearman_rA_rB` for r0-r1, r0-r2 and r1-r2: the rank correlation between the arms'
      IQMs at the two rounds, over the `n_rA_rB` arms with an ok seed at both; None with
      `reason_rA_rB` when there are fewer than 3 or a side is constant. Only arms that were
      kept appear at the later round, so this cannot show how pruned arms would have done.
    - `r0_leader`, `final_leader` (None when several arms share the top IQM, counted in
      `*_leaders_tied`), `final_leader_ran_at_r0` (an arm added by expansion did not), and
      `leader_same` (None with `leader_reason` when either leader is undefined).
    - `uniform_sd_final`: the sample standard deviation (ddof = 1) of `uniform`'s
      `uniform_n_final` ok AUCs at the final round; None below 2.
    """
    statuses = arm_statuses(arm_rounds_rows)
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in arm_rounds_rows:
        groups.setdefault(row["group"], []).append(row)
    return [_audit_row(group, groups[group], statuses) for group in sorted(groups)]


# --- funnel and metric agreement ----------------------------------------------------------------


def funnel(arm_rounds_rows: Rows) -> list[Row]:
    """One row per group: `arms_r0/1/2`, the arms with at least one run at each round (ok or
    not), and `added_r1/2`, the arms whose first run is at that round (added by expansion:
    p_task and task variants at round 1; inverted controls and dense copies at the final
    round)."""
    groups: dict[str, dict[str, set[int]]] = {}
    for r in arm_rounds_rows:
        groups.setdefault(r["group"], {}).setdefault(r["arm"], set()).add(r["round"])
    out: list[Row] = []
    for group in sorted(groups):
        arms = groups[group].values()
        row: Row = {"group": group, "evidence": EVIDENCE[0]}
        for r in _ROUNDS:
            row[f"arms_r{r}"] = sum(r in rounds for rounds in arms)
        for r in _ROUNDS[1:]:
            row[f"added_r{r}"] = sum(min(rounds) == r for rounds in arms)
        out.append(row)
    return out


def _tops(values: Mapping[str, float]) -> list[str]:
    top = max(values.values())
    return sorted(a for a, v in values.items() if v == top)


def metric_agreement(leaderboard_final: Rows, arm_rounds_rows: Rows) -> list[Row]:
    """One row per scaled, anchored group with at least 3 arms on the final leaderboard: do
    AUC (the headline) and final success rank the arms alike?

    `spearman` is the rank correlation between the arms' IQM AUC (`iqm_k`) and their IQM
    final success over the same `k` seeds (the first k ok seeds; taken from
    `arm_rounds_rows`, which the leaderboard does not carry); None with `reason` when a side
    is constant. `top_by_auc` / `top_by_final_success` name the top arm by each (None when
    `tied_top_*` arms share the top value, as when final success saturates), and `disagree`
    is True when no arm tops both.
    """
    finals = {
        r["arm"]: r["finals_ok"] for r in arm_rounds_rows if r["round"] == FINAL_ROUND
    }
    out: list[Row] = []
    for group, rows in sorted(_final_board(leaderboard_final).items()):
        flags = rows[0]["group_flags"]
        if FLAG_ANCHORLESS in flags or FLAG_UNSCALED in flags or len(rows) < 3:
            continue
        auc = {r["arm"]: r["iqm_k"] for r in rows}
        final = {
            r["arm"]: iqm(np.asarray(finals[r["arm"]][: r["n_iqm"]])) for r in rows
        }
        arms = sorted(auc)
        constant = len(set(final.values())) == 1  # AUC cannot be: the group is scaled
        top_auc, top_final = _tops(auc), _tops(final)
        out.append(
            {
                "group": group,
                "round": FINAL_ROUND,
                "evidence": rows[0]["evidence"],
                "statuses": rows[0]["statuses"],
                "n_arms": len(rows),
                "k": rows[0]["n_iqm"],
                "spearman": None
                if constant
                else spearman([auc[a] for a in arms], [final[a] for a in arms]),
                "reason": "final success is constant: rank correlation is undefined"
                if constant
                else None,
                "top_by_auc": top_auc[0] if len(top_auc) == 1 else None,
                "tied_top_auc": len(top_auc),
                "top_by_final_success": top_final[0] if len(top_final) == 1 else None,
                "tied_top_final_success": len(top_final),
                "disagree": not set(top_auc) & set(top_final),
            }
        )
    return out


# --- duplicate training (spec 5.8) -------------------------------------------------------------


def run_fingerprint(conn: sqlite3.Connection, run: RunRecord) -> str | None:
    """An ok run's training fingerprint: the one its summary logged (`train_fingerprint`, since
    task 8), else `fingerprint_rows` over its stored W&B history's training rows (those with a
    `FINGERPRINT_KEYS` value), else None: unknown. Unknown when the run has no stored history,
    no training row, or a training row without one of the keys or with a value that is not a
    number. Raises ValueError for a summary fingerprint that is not one."""
    summary = json.loads(run.summary_json)
    logged = summary.get("train_fingerprint")
    if logged is not None:
        if not (isinstance(logged, str) and is_fingerprint(logged)):
            raise ValueError(
                f"run {run.wandb_id}: summary train_fingerprint {logged!r} is not a fingerprint"
            )
        return logged
    try:
        history = read_history_rows(conn, run.wandb_id)
    except LookupError:
        return None
    training = [
        row for row in history if any(row.get(k) is not None for k in FINGERPRINT_KEYS)
    ]
    if not training:
        return None
    try:
        return fingerprint_rows(training)
    except (FingerprintKeyError, FingerprintValueError) as e:
        _log.debug("run %s: fingerprint unknown: %s", run.wandb_id, e)
        return None


def _fingerprinted(conn: sqlite3.Connection, runs: Iterable[RunRecord]) -> list[Row]:
    """`analysis.duplicate_training`'s input: one row per ok run."""
    out: list[Row] = []
    for r in runs:
        if r.status != "ok":
            continue
        if (
            r.group_label is None
            or r.round is None
            or r.arm_label is None
            or r.seed is None
        ):
            raise ValueError(f"run {r.wandb_id} has no group, round, arm or seed")
        out.append(
            {
                "group": r.group_label,
                "round": r.round,
                "arm": r.arm_label,
                "seed": r.seed,
                "fingerprint": run_fingerprint(conn, r),
            }
        )
    return out


# --- analyse ------------------------------------------------------------------------------------


def _arm_status(conn: sqlite3.Connection) -> dict[str, tuple[str, int]]:
    return {
        arm_id: (status, rung)
        for arm_id, status, rung in conn.execute(
            "SELECT arm_id, status, rung FROM state_arms"
        )
    }


def _history_or_none(
    conn: sqlite3.Connection, wandb_id: str
) -> list[dict[str, Any]] | None:
    """The run's stored history rows, or None when the ingest stored none for it."""
    try:
        return read_history_rows(conn, wandb_id)
    except LookupError:
        return None


def analyse(
    conn: sqlite3.Connection, *, report: Mapping[str, Any] | None = None
) -> list[str]:
    """Compute every result table from the database's sweep runs and replace the database's
    result tables with them in one transaction (`store.replace_result_tables`): a `res_*`
    table this run did not write is dropped, and a failure leaves the previous tables as
    they were. Returns the table names.

    `analysis_meta` (one row) binds the tables to the snapshot they were computed from: its
    `taken_at`, `statuses_authoritative`, `sweep_finished` and `code_commit`, the
    `cross_check` status and the number of `mismatches` and of `arms_compared` (None when not
    checked). `require_current` compares it with the snapshot. The status is the first that
    holds of: ``not checked`` (no report), ``not comparable`` (a report this analysis cannot
    read), ``mismatch`` (some problem), ``nothing compared`` (no problem, but no arm was on
    both sides), ``match``.

    Arm statuses come from `state_arms` when the snapshot says they are authoritative, else
    they are inferred from the runs; every description names which, and whether the sweep had
    finished. `report` is the sweep's own `report.json` (`state_source.SweepState.report`,
    not stored in the database): when given, `cross_check` compares it with the leaderboards
    of every round (each report group at its own rung) and the mismatches are written to
    `cross_check` (no rows = the two agree); without it no `cross_check` table is left
    behind. A report from before 2026-11-28 (no `seed_policy`) gives the status ``not
    comparable`` with its one line in `cross_check`; only ``match`` and ``not checked`` can be
    published (`require_current`).

    Raises ValueError when the snapshot row is missing (no ingest yet) or says the statuses
    are authoritative while `state_arms` is empty, and for the errors `cross_check` raises.
    """
    snapshot = read_snapshot(conn)
    if snapshot is None:
        raise ValueError("no snapshot row: run the W&B ingest before the analysis")
    authoritative: bool = snapshot["statuses_authoritative"]
    finished: bool = snapshot["sweep_finished"]
    arm_status = _arm_status(conn) if authoritative else None
    if authoritative and not arm_status:
        raise ValueError(
            "the snapshot says statuses are authoritative but state_arms is empty"
        )
    runs = read_runs(conn, kind="sweep")
    rows = arm_rounds(runs, arm_status)
    boards = {
        r: leaderboards(rows, round=r, statuses_authoritative=authoritative)
        for r in _ROUNDS
    }
    final = boards[FINAL_ROUND]
    # The runs behind the statistics: one per seed (`arm_rounds` sets duplicates aside).
    # Cost below counts every run, duplicates included: they were paid for.
    counted = {wandb_id for row in rows for wandb_id in row["wandb_ids"]}
    diagnostic = diagnostics(rows, [r for r in runs if r.wandb_id in counted])
    costs = cost(runs, snapshot, read_progress(conn))
    time_run_rows = training_time.time_runs(
        rows, {r.wandb_id: r for r in runs}, partial(_history_or_none, conn)
    )
    time_arm_rows = training_time.time_arms(time_run_rows)
    tag = (
        "statuses "
        + (STATUSES_AUTHORITATIVE if authoritative else STATUSES_INFERRED)
        + "; sweep "
        + ("finished" if finished else "unfinished")
    )
    claim = f"final round (evidence: {EVIDENCE[FINAL_ROUND]}; {tag})"
    tables: list[tuple[str, Rows, str]] = [
        (
            "arm_rounds",
            rows,
            f"One row per arm and round: seeds, per-seed values, IQM AUC and CI ({tag}).",
        ),
        *[
            (
                f"leaderboard_r{r}",
                boards[r],
                (
                    f"Per-group leaderboard at round {r} with verdicts against uniform "
                    f"(evidence: {EVIDENCE[r]}; {tag})."
                ),
            )
            for r in _ROUNDS
        ],
        (
            "overall",
            overall(final, rows, sweep_finished=finished),
            f"Q2: per config, verdict counts and IQM normalised score over groups, {claim}.",
        ),
        (
            "method_effect",
            method_effect(final, rows),
            f"Q3: per group and method, best and median config, {claim}.",
        ),
        (
            "score_effect",
            score_effect(final, rows),
            f"Q3: per group, method and score, best arm and furthest round, {claim}.",
        ),
        (
            "contrasts",
            [
                row
                for family in CONTRAST_FAMILIES
                for row in contrasts(rows, family=family, sweep_finished=finished)
            ],
            (
                "Q4/Q5: paired contrasts (score v random, score v inverted, p_task, method "
                f"setting), each at one round with its own evidence level ({tag})."
            ),
        ),
        (
            "task_variants",
            task_variants([*boards[1], *final]),
            (
                "Q5: one config across a task's variants, per round (evidence: descriptive "
                f"side-by-side; {tag})."
            ),
        ),
        (
            "diagnostics_trap_vs_twin",
            [r for r in diagnostic if r["kind"] == "trap_vs_twin"],
            (
                "Q6: maze_trap against maze_trap_twin per config and round (evidence: "
                f"descriptive; {tag})."
            ),
        ),
        (
            "diagnostics_ic",
            [r for r in diagnostic if r["kind"] == "ic"],
            (
                "Q6: IQM of the ic/* finals on the diagnostic maze tasks per round "
                f"(evidence: descriptive; {tag})."
            ),
        ),
        (
            "dense_check",
            dense_check(final, sweep_finished=finished),
            f"Q7: dense-task finalists against uniform, margin {DENSE_MARGIN} AUC, {claim}.",
        ),
        (
            "pruning_audit",
            pruning_audit(rows),
            (
                "Q8: rank correlation between rounds, leaders and uniform's seed spread "
                f"(evidence: descriptive; {tag})."
            ),
        ),
        *[
            (
                f"cost_by_{kind}",
                [r for r in costs if r["kind"] == kind],
                (
                    f"Q9: worker time, attributed USD ({USD_BASIS}) and env steps per {kind} "
                    f"(evidence: descriptive; {tag})."
                ),
            )
            for kind in ("method", "score")
        ],
        (
            "cost_not_ok",
            [r for r in costs if r["kind"] == "not_ok"],
            f"Q9: runs that are not ok, by status and error (evidence: descriptive; {tag}).",
        ),
        (
            "time_runs",
            time_run_rows,
            (
                "Time to a trained policy per ok run: the first evaluation from which eval "
                f"success stays >= {training_time.TRAINED_FLOOR} to the end, timed by "
                f"perf/train_wall_s (evidence: descriptive; {tag})."
            ),
        ),
        (
            "time_arms",
            time_arm_rows,
            (
                "Per arm and round: runs trained, median time to trained; in the final round "
                "against plain PPO on the seeds both ran, whose bar is its time to trained or, "
                "never trained, its whole training time (a lower bound): contender, "
                f"confidence and rank (evidence: descriptive; {tag})."
            ),
        ),
        (
            "time_curves",
            training_time.time_curves(
                time_run_rows, time_arm_rows, partial(_history_or_none, conn)
            ),
            (
                "Evaluation points (env steps, training seconds, success) of the final round's "
                "plain PPO runs and of each task's 3 leading other arms by runs trained, then "
                f"median time to trained (evidence: descriptive; {tag})."
            ),
        ),
        (
            "score_pairs",
            training_time.score_pairs(time_arm_rows),
            (
                "Final round: each arm with a real score against the same arm with the score "
                "inverted or replaced by random; outcome by runs trained, then median time to "
                f"trained (evidence: descriptive; {tag})."
            ),
        ),
        (
            "method_price",
            training_time.method_price(time_run_rows),
            (
                "Per group, round and method: median training seconds per env step over plain "
                f"PPO's, and the break-even share of PPO's steps (evidence: descriptive; {tag})."
            ),
        ),
        (
            "funnel",
            funnel(rows),
            (
                f"Arms per group and round, and arms added by expansion (evidence: "
                f"descriptive; {tag})."
            ),
        ),
        (
            "metric_agreement",
            metric_agreement(final, rows),
            f"AUC against final success: rank agreement per group, {claim}.",
        ),
        (
            "duplicate_training",
            duplicate_training(
                _fingerprinted(conn, (r for r in runs if r.wandb_id in counted))
            ),
            (
                "Spec 5.8: arms that trained identically on every seed they share "
                "(duplicate classes) per group and round; status 'unknown' lists the runs "
                "with no training fingerprint (the old sweep logged none), which is not 'no "
                f"duplicates' (evidence: descriptive; {tag})."
            ),
        ),
    ]
    checked, problems, compared = CROSS_CHECK_NOT_CHECKED, list[str](), None
    if report is not None:
        result = check_against_report(
            [row for r in _ROUNDS for row in boards[r]], report
        )
        problems, compared = list(result.problems), result.arms_compared
        checked = _cross_check_status(result)
        tables.append(
            (
                "cross_check",
                [{"problem": p} for p in problems],
                (
                    "Mismatches between the leaderboards (each report group at its own "
                    f"rung, arms by arm_id) and the sweep's own report.json; no rows = "
                    f"they agree ({tag})."
                ),
            )
        )
    meta: Row = {
        "taken_at": snapshot["taken_at"],
        "statuses_authoritative": authoritative,
        "sweep_finished": finished,
        "code_commit": snapshot["code_commit"],
        "cross_check": checked,
        "mismatches": len(problems),
        "arms_compared": compared,
    }
    tables.insert(
        0,
        (
            ANALYSIS_META,
            [meta],
            (
                "The snapshot these result tables were computed from, and whether they "
                f"match the sweep's own report ({tag})."
            ),
        ),
    )
    replace_result_tables(conn, tables)
    return [name for name, _, _ in tables]


def _cross_check_status(result: CrossCheck) -> str:
    """The `analysis_meta` status of a cross-check (`analyse`)."""
    if result.not_comparable:
        return CROSS_CHECK_NOT_COMPARABLE
    if result.problems:
        return CROSS_CHECK_MISMATCH
    if result.arms_compared == 0:
        return CROSS_CHECK_NOTHING_COMPARED
    return CROSS_CHECK_MATCH


def require_current(
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
    snapshot: Mapping[str, Any] | None,
) -> Mapping[str, Any]:
    """The `analysis_meta` row of `tables` (`store.read_result_tables`), once it is shown to
    describe `snapshot` (`store.read_snapshot`) and an analysis that may be published.

    Raises ValueError when there is no snapshot, when `analysis_meta` is missing, when its
    `taken_at`, `statuses_authoritative`, `sweep_finished` or `code_commit` differ from the
    snapshot's (the tables are stale), and when the cross-check found mismatches, could not
    compare the report, or compared no arm.
    """
    if snapshot is None:
        raise ValueError("no snapshot row: run `sweep-results ingest` first")
    rows = tables.get(ANALYSIS_META)
    if not rows:
        raise ValueError(
            "res_analysis_meta is missing, so the result tables cannot be tied to a "
            "snapshot: run `sweep-results analyse`"
        )
    (meta,) = rows
    stale = [
        f"{key} was {_meta_value(key, meta[key])!r}, the snapshot has "
        f"{_meta_value(key, snapshot[key])!r}"
        for key in _META_SNAPSHOT_KEYS
        if _meta_value(key, meta[key]) != _meta_value(key, snapshot[key])
    ]
    if stale:
        raise ValueError(
            f"tables are stale: run `sweep-results analyse` ({'; '.join(stale)})"
        )
    if meta["cross_check"] == CROSS_CHECK_MISMATCH:
        n = meta["mismatches"]
        raise ValueError(
            "the analysis disagrees with the sweep's own report: "
            f"{n} mismatch{'es' if n != 1 else ''}, see res_cross_check"
        )
    if meta["cross_check"] == CROSS_CHECK_NOT_COMPARABLE:
        raise ValueError(
            "the sweep's own report cannot be compared with this analysis, see "
            "res_cross_check"
        )
    if meta["cross_check"] == CROSS_CHECK_NOTHING_COMPARED:
        raise ValueError(
            "the cross-check compared no arm: the sweep's own report confirms nothing, "
            "see res_cross_check"
        )
    if meta["cross_check"] not in (CROSS_CHECK_MATCH, CROSS_CHECK_NOT_CHECKED):
        raise ValueError(f"unknown cross_check status {meta['cross_check']!r}")
    return meta


def _meta_value(key: str, value: Any) -> Any:
    """SQLite hands a stored flag back as 0 or 1."""
    return bool(value) if key in ("statuses_authoritative", "sweep_finished") else value
