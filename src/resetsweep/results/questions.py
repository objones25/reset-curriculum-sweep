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
  at the final round under authoritative statuses (`is_claim`); under inferred statuses the
  final-round membership and the common seed count can still change.
- **No invented values.** Where a number cannot be computed the cell is None and a `reason`
  or note column says why. Anchorless and unscaled groups have no normalised score and are
  left out of `overall`'s score.
- **Seed counts** sit next to every IQM (`k`, `n_iqm`, `*_n_ok`, `*_n`).

Tests on the difference of means follow `analysis.leaderboards`: the exact permutation test
on the first k ok seeds of each side, k >= 3, Benjamini-Hochberg at q = 0.10, and "no signal"
(all zeros on both sides) outside the family.
"""

from __future__ import annotations

import json
import math
import sqlite3
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Final, Literal, get_args

import numpy as np

from resetsweep.methods import P_TASK_DEFAULT
from resetsweep.results.analysis import (
    BH_Q,
    EVIDENCE,
    FINAL_ROUND,
    FLAG_ANCHORLESS,
    FLAG_UNSCALED,
    MIN_SEEDS_VERDICT,
    VERDICT_BETTER,
    VERDICT_NO_DIFFERENCE,
    VERDICT_NO_SIGNAL,
    VERDICT_ONE_SEED,
    VERDICT_TOO_FEW_SEEDS,
    VERDICT_WORSE,
    Row,
    arm_rounds,
    cross_check,
    leaderboards,
)
from resetsweep.results.inference import (
    BootstrapUndefined,
    GroupSample,
    bh_adjust,
    diff_of_means_ci,
    hierarchical_bootstrap_ci,
    permutation_p,
    prob_improvement,
    spearman,
)
from resetsweep.results.records import RunRecord
from resetsweep.results.store import (
    read_progress,
    read_runs,
    read_snapshot,
    write_result_table,
)
from resetsweep.sweep.arms import DENSE_TASKS, arm_space
from resetsweep.sweep.scheduler import ANCHOR_METHOD
from resetsweep.sweep.stats import iqm

ContrastFamily = Literal[
    "score_vs_random", "score_vs_inverted", "p_task", "method_setting"
]
CONTRAST_FAMILIES: Final[tuple[ContrastFamily, ...]] = get_args(ContrastFamily)

STATUSES_AUTHORITATIVE: Final = "authoritative"
STATUSES_INFERRED: Final = "inferred"
VERDICT_NOT_TESTED: Final = "not tested"
VERDICT_DOESNT_HURT: Final = "doesn't hurt"
VERDICT_HURTS: Final = "hurts"
VERDICT_INCONCLUSIVE: Final = "inconclusive"
# Design spec 6.3 Q7: "doesn't hurt" needs the CI of (arm - uniform) to stay at or above this.
DENSE_MARGIN: Final = -0.05
# A normalised-score interval wider than the whole uniform-to-best scale gets a note.
CI_WIDE: Final = 1.0
CI_NOTE_WIDE: Final = (
    "wide: wider than the whole uniform-to-best scale (best barely above uniform in some "
    "groups, or the score differs much between groups)"
)
USD_BASIS: Final = (
    "approximate (by worker time): share of timed worker-seconds x "
    "(spent_usd - calibration_usd)"
)
# Methods that take a population score (spec 6.3 Q3): score effects are read inside each.
SCORED_METHODS: Final = ("buffer_scored", "walk", "genetic", "ball")
RANDOM_SCORE: Final = "random"
INVERTED_SCORE: Final = "inverted"
P_TASK: Final = "p_task"
TRAP_TASK: Final = "maze_trap"
TWIN_TASK: Final = "maze_trap_twin"
IC_TASKS: Final = (TRAP_TASK, TWIN_TASK, "maze_infeasible", "maze_coinflip")
IC_METRICS: Final = (
    "never_succeeded_share",
    "sampling_entropy",
    "worst_group_success",
)
SPEND_KEY: Final = "spent_usd"
CALIBRATION_KEY: Final = "calibration_usd"

_INFERRED_PREFIX: Final = "inferred:"
_ROUNDS: Final = tuple(sorted(EVIDENCE))
_PRUNED: Final = "pruned"
_VERDICT_COLUMNS: Final[Mapping[str | None, str]] = {
    VERDICT_NO_DIFFERENCE: "no_clear_difference",
    VERDICT_NO_SIGNAL: "no_signal",
    VERDICT_ONE_SEED: "one_seed",
    VERDICT_TOO_FEW_SEEDS: "too_few_seeds",
    None: "not_compared",
}

Rows = Sequence[Mapping[str, Any]]


# --- shared helpers -----------------------------------------------------------------------------


def is_claim(verdict: str | None, *, evidence: str | None, statuses: str) -> bool:
    """Whether a verdict may be stated as a finding: a decided verdict at the final round,
    computed under the sweep's own (authoritative) arm statuses."""
    return (
        verdict in (VERDICT_BETTER, VERDICT_WORSE, VERDICT_DOESNT_HURT, VERDICT_HURTS)
        and evidence == EVIDENCE[FINAL_ROUND]
        and statuses == STATUSES_AUTHORITATIVE
    )


def _one_value(values: Iterable[str], *, what: str, empty: str) -> str:
    found = sorted(set(values))
    if len(found) > 1:
        raise ValueError(f"rows mix {what}: {found}")
    return found[0] if found else empty


def _arm_statuses(arm_rounds_rows: Rows) -> str:
    """`authoritative` or `inferred`, from the rows' `status` (`arm_rounds` never mixes)."""
    return _one_value(
        (
            STATUSES_INFERRED
            if str(r["status"]).startswith(_INFERRED_PREFIX)
            else STATUSES_AUTHORITATIVE
            for r in arm_rounds_rows
        ),
        what="inferred and authoritative statuses",
        empty=STATUSES_INFERRED,
    )


def _board_statuses(leaderboard_rows: Rows) -> str:
    return _one_value(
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


def _by_arm(arm_rounds_rows: Rows) -> dict[str, dict[int, Mapping[str, Any]]]:
    """arm label -> round -> its row."""
    arms: dict[str, dict[int, Mapping[str, Any]]] = {}
    for row in arm_rounds_rows:
        arms.setdefault(row["arm"], {})[row["round"]] = row
    return arms


def _any_row(rounds: Mapping[int, Mapping[str, Any]]) -> Mapping[str, Any]:
    """One of an arm's rows, for the fields that are the same at every round."""
    return rounds[min(rounds)]


def _score_label(row: Mapping[str, Any]) -> str:
    """The score part of the config label (`method[...]/score[...]`); `-` without a score."""
    return str(row["config"]).partition("/")[2]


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
) -> Row:
    evidence = EVIDENCE[FINAL_ROUND]
    authoritative = statuses == STATUSES_AUTHORITATIVE
    counts = Counter[str]()
    for row in finals:
        verdict = row["verdict"]
        if verdict in (VERDICT_BETTER, VERDICT_WORSE):
            claim = is_claim(verdict, evidence=evidence, statuses=statuses)
            counts[verdict if claim else f"provisional_{verdict}"] += 1
        else:
            counts[_VERDICT_COLUMNS[verdict]] += 1
    scaled = [r for r in finals if r["normalised"] is not None]
    samples: dict[str, GroupSample] = {}
    for row in scaled:
        group = board[row["group"]]
        (uniform,) = [r for r in group if r["method"] == ANCHOR_METHOD]
        samples[row["group"]] = GroupSample(
            arm=row["aucs_iqm"], uniform=uniform["aucs_iqm"], best=group[0]["aucs_iqm"]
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
        VERDICT_BETTER: counts[VERDICT_BETTER],
        VERDICT_WORSE: counts[VERDICT_WORSE],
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


def overall(leaderboard_final: Rows, arm_rounds_rows: Rows) -> list[Row]:
    """Q2, one row per configuration (the arm label without its task), by label.

    Across the task groups: in how many the config ran (`n_groups_run`, and
    `n_groups_not_run` of all groups in `arm_rounds_rows`), the furthest round it ran at
    there (`furthest_round_0/1/2`), and `pruned_at_round_0/1` (status ``pruned`` in the
    sweep's state; None under inferred statuses, which cannot tell pruned from failed or
    still waiting).

    Final-round verdicts against `uniform` are counted over the `n_groups_final` groups where
    the config is on the final leaderboard: `better` / `worse` only when they are claims
    (`is_claim`), else `provisional_better` / `provisional_worse`; `no_clear_difference`,
    `no_signal`, `one_seed`, `too_few_seeds` (k = 2) and `not_compared` (`uniform` itself, or
    an anchorless group). `k_by_group` is the seed count behind each.

    `iqm_normalised` is the IQM over the `n_groups_scaled` groups where the config has a
    normalised score (anchored and scaled groups only; listed in `groups_scaled`), with
    `ci_low`/`ci_high` from `inference.hierarchical_bootstrap_ci` (2,000 resamples, seed 0)
    when there are at least two such groups. The interval is reported exactly as computed;
    `ci_note` says when it is wider than 1.0, when groups with one seed per arm add no
    seed-to-seed uncertainty to it, or why there is none.
    """
    board = _final_board(leaderboard_final)
    statuses = _board_statuses(leaderboard_final)
    arms_by_config: dict[str, list[Mapping[str, Any]]] = {}
    for rounds in _by_arm(arm_rounds_rows).values():
        row = _any_row(rounds)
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
    for rounds in _by_arm(arm_rounds_rows).values():
        row = _any_row(rounds)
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
    the best of the `n_final` arms on the final leaderboard (None when there is none)."""
    board = _final_board(leaderboard_final)
    statuses = _board_statuses(leaderboard_final)
    arms: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for rounds in _by_arm(arm_rounds_rows).values():
        row = _any_row(rounds)
        if row["method"] in SCORED_METHODS:
            key = (row["group"], row["method"], _score_label(row))
            arms.setdefault(key, []).append(row)
    out: list[Row] = []
    for key in sorted(arms):
        group, method, label = key
        ranked = board.get(group, [])
        finals = [
            r for r in ranked if r["method"] == method and _score_label(r) == label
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
                "best_verdict": best and best["verdict"],
            }
        )
    return out


# --- Q4/Q5: contrasts ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Arm:
    label: str
    group: str
    method: str
    method_kw: Mapping[str, Any]
    score: str | None
    score_kw: Mapping[str, Any]
    score_label: str
    status: str
    rounds: Mapping[int, Mapping[str, Any]]


@dataclass(frozen=True)
class _Pair:
    """`a` against the reference arm `b`; a missing side carries the `reason`."""

    a: _Arm | None
    b: _Arm | None
    contrast: str
    a_value: str | None
    b_value: str | None
    reason: str | None = None


_ArmKey = tuple[str, str, str, str | None, str]


def _key(
    group: str,
    method: str,
    method_kw: Mapping[str, Any],
    score: str | None,
    score_kw: Mapping[str, Any],
) -> _ArmKey:
    return (
        group,
        method,
        json.dumps(method_kw, sort_keys=True),
        score,
        json.dumps(score_kw, sort_keys=True),
    )


def _arms(arm_rounds_rows: Rows) -> list[_Arm]:
    out: list[_Arm] = []
    for label, rounds in sorted(_by_arm(arm_rounds_rows).items()):
        row = _any_row(rounds)
        out.append(
            _Arm(
                label=label,
                group=row["group"],
                method=row["method"],
                method_kw=json.loads(row["method_kw"]),
                score=row["score"],
                score_kw=json.loads(row["score_kw"]),
                score_label=_score_label(row),
                status=row["status"],
                rounds=rounds,
            )
        )
    return out


def _index(arms: Sequence[_Arm]) -> dict[_ArmKey, _Arm]:
    return {_key(a.group, a.method, a.method_kw, a.score, a.score_kw): a for a in arms}


def _random_pairs(arms: Sequence[_Arm]) -> list[_Pair]:
    index = _index(arms)
    takes_random = {a.method for a in arms if a.score == RANDOM_SCORE}
    pairs: list[_Pair] = []
    for a in arms:
        if a.score in (None, RANDOM_SCORE, INVERTED_SCORE):
            continue
        if a.method not in takes_random:
            continue  # the method never gets a `random` score: nothing to compare with
        b = index.get(_key(a.group, a.method, a.method_kw, RANDOM_SCORE, {}))
        reason = (
            None
            if b
            else "no `random`-score arm with the same method settings in this group"
        )
        pairs.append(_Pair(a, b, "score", a.score_label, RANDOM_SCORE, reason))
    return pairs


def _inverted_pairs(arms: Sequence[_Arm]) -> list[_Pair]:
    index = _index(arms)
    pairs: list[_Pair] = []
    for b in arms:
        if b.score != INVERTED_SCORE:
            continue
        inner_kw = b.score_kw.get("inner_kw") or {}
        a = index.get(
            _key(b.group, b.method, b.method_kw, b.score_kw["inner"], inner_kw)
        )
        reason = (
            None
            if a
            else "no arm with the inner score and the same method settings in this group"
        )
        pairs.append(_Pair(a, b, "score", a and a.score_label, b.score_label, reason))
    return pairs


def _p_task_pairs(arms: Sequence[_Arm]) -> list[_Pair]:
    index = _index(arms)
    pairs: list[_Pair] = []
    for a in arms:
        value = a.method_kw.get(P_TASK)
        if value is None or value == P_TASK_DEFAULT:
            continue
        reference = {**a.method_kw, P_TASK: P_TASK_DEFAULT}
        b = index.get(_key(a.group, a.method, reference, a.score, a.score_kw))
        reason = (
            None
            if b
            else f"no {P_TASK}={P_TASK_DEFAULT} arm with the same other settings in this group"
        )
        pairs.append(_Pair(a, b, P_TASK, str(value), str(P_TASK_DEFAULT), reason))
    return pairs


@cache
def _round0_settings() -> Mapping[tuple[str, str], Any]:
    """(method, setting) -> the value round 0 uses; where round 0 runs several values
    (visited_count's `count`), the first-listed one (`sweep/arms.py`)."""
    out: dict[tuple[str, str], Any] = {}
    for arm in arm_space("rung0"):
        for key, value in arm.method_kw:
            if key != P_TASK:
                out.setdefault((arm.method, key), value)
    return out


def _setting_pairs(arms: Sequence[_Arm]) -> list[_Pair]:
    index = _index(arms)
    reference_values = _round0_settings()
    pairs: list[_Pair] = []
    for a in arms:
        for key in sorted(a.method_kw):
            if key == P_TASK:
                continue
            if (a.method, key) not in reference_values:
                raise ValueError(
                    f"arm {a.label}: setting {key!r} is not one round 0 uses for "
                    f"method {a.method!r}"
                )
            reference = reference_values[a.method, key]
            if a.method_kw[key] == reference:
                continue
            kw = {**a.method_kw, key: reference}
            b = index.get(_key(a.group, a.method, kw, a.score, a.score_kw))
            reason = (
                None
                if b
                else f"no {key}={reference} arm with the same other settings in this group"
            )
            pairs.append(
                _Pair(a, b, key, str(a.method_kw[key]), str(reference), reason)
            )
    return pairs


_PAIRINGS: Final = {
    "score_vs_random": _random_pairs,
    "score_vs_inverted": _inverted_pairs,
    "p_task": _p_task_pairs,
    "method_setting": _setting_pairs,
}


def _contrast_row(pair: _Pair, family: str, statuses: str) -> Row:
    present = pair.a or pair.b
    if present is None:
        raise ValueError("a contrast pair needs at least one arm")
    return {
        "family": family,
        "group": present.group,
        "method": present.method,
        "contrast": pair.contrast,
        "a_arm": pair.a and pair.a.label,
        "b_arm": pair.b and pair.b.label,
        "a_value": pair.a_value,
        "b_value": pair.b_value,
        "round": None,
        "evidence": None,
        "statuses": statuses,
        "k": None,
        "a_n_ok": None,
        "b_n_ok": None,
        "a_iqm": None,
        "a_n_iqm": None,
        "b_iqm": None,
        "b_n_iqm": None,
        "a_aucs_k": None,
        "b_aucs_k": None,
        "raw_diff": None,
        "mean_diff": None,
        "prob_improvement": None,
        "p_perm": None,
        "p_bh": None,
        "verdict": VERDICT_NOT_TESTED,
        "claim": False,
        "reason": pair.reason,
        "a_status": pair.a and pair.a.status,
        "b_status": pair.b and pair.b.status,
    }


def _measure(row: Row, a: _Arm, b: _Arm) -> bool:
    """Fill the comparison of `a` with `b` at one round, in place. Returns whether the pair
    belongs in the round's BH family (tested, with some non-zero value)."""
    seeds = {
        r: min(a.rounds[r]["seeds_ok"], b.rounds[r]["seeds_ok"])
        for r in a.rounds
        if r in b.rounds
    }
    described = [r for r, k in seeds.items() if k >= 1]
    if not described:
        row["reason"] = "no round where both arms have an ok seed"
        return False
    tested = [r for r, k in seeds.items() if k >= MIN_SEEDS_VERDICT]
    round = max(tested or described)
    k = seeds[round]
    ra, rb = a.rounds[round], b.rounds[round]
    xa, xb = list(ra["aucs_ok"][:k]), list(rb["aucs_ok"][:k])
    # Tested: both sides on the k compared seeds. Not tested: each arm on its own ok seeds.
    ia = xa if tested else list(ra["aucs_ok"])
    ib = xb if tested else list(rb["aucs_ok"])
    row.update(
        {
            "round": round,
            "evidence": EVIDENCE[round],
            "k": k,
            "a_n_ok": ra["seeds_ok"],
            "b_n_ok": rb["seeds_ok"],
            "a_iqm": iqm(np.asarray(ia)),
            "a_n_iqm": len(ia),
            "b_iqm": iqm(np.asarray(ib)),
            "b_n_iqm": len(ib),
            "a_aucs_k": xa,
            "b_aucs_k": xb,
            "mean_diff": float(np.mean(xa) - np.mean(xb)),
            "prob_improvement": prob_improvement(xa, xb),
        }
    )
    row["raw_diff"] = row["a_iqm"] - row["b_iqm"]
    if not tested:
        row["reason"] = (
            f"fewer than {MIN_SEEDS_VERDICT} common ok seeds at every round "
            f"(k = {k} at round {round})"
        )
        return False
    if all(v == 0.0 for v in (*xa, *xb)):
        row["p_perm"] = 1.0
        row["verdict"] = VERDICT_NO_SIGNAL
        return False
    row["p_perm"] = permutation_p(xa, xb)
    return True


def _adjust(family_rows: Sequence[Row]) -> None:
    adjusted = bh_adjust([r["p_perm"] for r in family_rows])
    for row, p_bh in zip(family_rows, adjusted, strict=True):
        row["p_bh"] = p_bh
        if p_bh <= BH_Q:
            # The sign of the tested statistic; it cannot be 0 here (p would be 1).
            row["verdict"] = VERDICT_BETTER if row["mean_diff"] > 0 else VERDICT_WORSE
        else:
            row["verdict"] = VERDICT_NO_DIFFERENCE
        row["claim"] = is_claim(
            row["verdict"], evidence=row["evidence"], statuses=row["statuses"]
        )


def contrasts(arm_rounds_rows: Rows, *, family: ContrastFamily) -> list[Row]:
    """Q4/Q5, one row per pair of arms of one group that differ in exactly one field: `a`
    against the reference `b` (`mean_diff` and the verdict are a relative to b).

    Pairs, by `family`:

    - ``score_vs_random``: a real score against the `random` score under the same method and
      method settings (only for methods that have a `random` arm at all);
    - ``score_vs_inverted``: x against ``inverted(x)``, matched by the inverted arm's
      `inner` score and `inner_kw`;
    - ``p_task``: each other value against ``p_task = 0.5``;
    - ``method_setting``: one other method setting at a time, against the value round 0
      uses (the first-listed one where round 0 runs several, e.g. `count = neighbour`).

    A pair is compared at the highest round where both arms have at least 3 ok seeds, on the
    first k = min(ok seeds) ok seeds of each: `p_perm`, `p_bh` and the verdict
    (``better`` / ``worse`` / ``no clear difference``; ``no signal`` when every value on both
    sides is 0). One BH family is the tested pairs of one `family`, group and round, without
    the ``no signal`` pairs. A pair with no such round is ``not tested``: it is described at
    the highest round where both arms have an ok seed, each arm's IQM over its own ok seeds
    (`a_n_iqm`, `b_n_iqm`), `prob_improvement` over the first k. A pair whose partner arm
    does not exist is listed as ``not tested`` with the `reason`.

    `claim` is True only for a ``better``/``worse`` verdict at the final round under
    authoritative statuses. Arms are not filtered by status: a pruned arm's ok seeds count.
    """
    if family not in _PAIRINGS:
        raise ValueError(f"family must be one of {sorted(_PAIRINGS)}, got {family!r}")
    statuses = _arm_statuses(arm_rounds_rows)
    families: dict[tuple[str, int], list[Row]] = {}
    out: list[Row] = []
    for pair in _PAIRINGS[family](_arms(arm_rounds_rows)):
        row = _contrast_row(pair, family, statuses)
        out.append(row)
        if pair.a and pair.b and _measure(row, pair.a, pair.b):
            families.setdefault((row["group"], row["round"]), []).append(row)
    for family_rows in families.values():
        _adjust(family_rows)
    out.sort(key=lambda r: (r["group"], r["a_arm"] or "", r["b_arm"] or ""))
    return out


# --- Q5: task variants --------------------------------------------------------------------------


def task_variants(leaderboard_rows: Rows) -> list[Row]:
    """Q5, descriptive: one row per (task, round, config, group) for every config that is on
    the leaderboard of at least two groups of one task at that round (`maze` and
    `maze[lanes=5]`, the `maze_trap` scales). Each group has its own `uniform` and its own
    0-1 scale, so `normalised` values are side by side, not on one scale; `iqm_k` (on
    `n_iqm` seeds) and `raw_diff_vs_uniform` are next to it."""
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


def dense_check(leaderboard_final: Rows) -> list[Row]:
    """Q7, one row per finalist on a dense task (`arms.DENSE_TASKS`) other than `uniform`:
    the 95% bootstrap interval of mean(arm) - mean(uniform) on the group's common k seeds
    (`inference.diff_of_means_ci`, seed 0) and `dense_verdict`. ``not tested`` (with the
    `reason`) when k < 3 or the group has no `uniform`. `claim` as in `is_claim`."""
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
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "margin": DENSE_MARGIN,
                    "verdict": verdict,
                    "claim": is_claim(
                        verdict, evidence=row["evidence"], statuses=row["statuses"]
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
    round (`arm_rounds`), so the final-round leader can differ from the leaderboard's, which
    uses the common seed count.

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
    statuses = _arm_statuses(arm_rounds_rows)
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in arm_rounds_rows:
        groups.setdefault(row["group"], []).append(row)
    return [_audit_row(group, groups[group], statuses) for group in sorted(groups)]


# --- Q9: cost -----------------------------------------------------------------------------------

_ENV_STEP_FIELDS: Final = (
    "env_steps_total",
    "env_steps_train",
    "env_steps_walk",
    "env_steps_screen",
    "env_steps_scout",
)


def _latest(
    progress: Sequence[tuple[int, str, float | None]], key: str
) -> tuple[int, float] | None:
    """(step, value) of the key's last non-null value."""
    found = [
        (step, value) for step, k, value in progress if k == key and value is not None
    ]
    return max(found) if found else None


def _spend(
    progress: Sequence[tuple[int, str, float | None]],
) -> tuple[float | None, int | None, str | None]:
    """(sweep spend without calibration, the step it was logged at, why there is none)."""
    spent, calibration = (
        _latest(progress, SPEND_KEY),
        _latest(progress, CALIBRATION_KEY),
    )
    if spent is None or calibration is None:
        missing = [
            key
            for key, found in ((SPEND_KEY, spent), (CALIBRATION_KEY, calibration))
            if found is None
        ]
        return None, None, f"no {' or '.join(missing)} in sweep_progress"
    return spent[1] - calibration[1], spent[0], None


def _total(runs: Sequence[RunRecord], field: str) -> float:
    return float(sum(v for r in runs if (v := getattr(r, field)) is not None))


def _cost_rows(
    kind: str,
    cells: Mapping[str, Sequence[RunRecord]],
    snapshot: Mapping[str, Any],
    progress: Sequence[tuple[int, str, float | None]],
) -> list[Row]:
    spend, step, note = _spend(progress)
    total_s = sum(_total(runs, "wall_s") for runs in cells.values())
    out: list[Row] = []
    for key in sorted(cells):
        runs = cells[key]
        worker_s = _total(runs, "wall_s")
        share = worker_s / total_s if total_s > 0 else None
        speeds = [r.steps_per_s for r in runs if r.steps_per_s is not None]
        out.append(
            {
                "kind": kind,
                "key": key,
                "n_runs": len(runs),
                "n_runs_timed": sum(r.wall_s is not None for r in runs),
                "worker_s": worker_s,
                "worker_share": share,
                "attributed_usd": None
                if share is None or spend is None
                else share * spend,
                "usd_basis": USD_BASIS,
                "usd_note": note,
                "sweep_spend_usd": spend,
                "spend_step": step,
                "spend_as_of": snapshot["taken_at"],
                "sweep_finished": bool(snapshot["sweep_finished"]),
                **{field: _total(runs, field) for field in _ENV_STEP_FIELDS},
                "steps_per_s_median": float(statistics.median(speeds))
                if speeds
                else None,
                "n_steps_per_s": len(speeds),
            }
        )
    return out


def cost(
    runs: Sequence[RunRecord],
    snapshot: Mapping[str, Any],
    progress: Sequence[tuple[int, str, float | None]],
) -> list[Row]:
    """Q9, three kinds of row (`kind`), over the sweep runs of every round together:

    - ``method`` and ``score`` (`key`: the method, or the score name, `-` for none):
      `worker_s`, the sum of the runs' wall time; `worker_share` of all timed worker-seconds;
      `attributed_usd` = share x `sweep_spend_usd`, the last `spent_usd` minus the last
      `calibration_usd` in `progress` (`store.read_progress` rows), logged at `spend_step`.
      It is `USD_BASIS`: approximate, because a run without a wall time (`n_runs` minus
      `n_runs_timed`: failed or still running) is not counted and idle workers are spread
      pro rata. None with `usd_note` when the spend is not in the database. Also the
      env-step split sums and the median `perf/steps_per_s` over `n_steps_per_s` runs.
      `spend_as_of` / `sweep_finished` come from `snapshot` (`store.read_snapshot`).
    - ``not_ok``: the runs that are not ok, counted by `status`, `error` and
      `status_source`. Errors exist only for statuses that came from the sweep's state.
    """
    sweep = [r for r in runs if r.kind == "sweep"]
    by_method: dict[str, list[RunRecord]] = {}
    by_score: dict[str, list[RunRecord]] = {}
    not_ok = Counter[tuple[str, str | None, str]]()
    for r in sweep:
        if r.method is None:
            raise ValueError(f"sweep run {r.wandb_id} has no method")
        by_method.setdefault(r.method, []).append(r)
        by_score.setdefault(r.score or "-", []).append(r)
        if r.status != "ok":
            not_ok[r.status, r.error, r.status_source] += 1
    failures: list[Row] = [
        {
            "kind": "not_ok",
            "status": status,
            "error": error,
            "status_source": source,
            "n_runs": n,
        }
        for (status, error, source), n in sorted(
            not_ok.items(), key=lambda item: (item[0][0], item[0][1] or "", item[0][2])
        )
    ]
    return [
        *_cost_rows("method", by_method, snapshot, progress),
        *_cost_rows("score", by_score, snapshot, progress),
        *failures,
    ]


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


# --- analyse ------------------------------------------------------------------------------------


def _arm_status(conn: sqlite3.Connection) -> dict[str, tuple[str, int]]:
    return {
        arm_id: (status, rung)
        for arm_id, status, rung in conn.execute(
            "SELECT arm_id, status, rung FROM state_arms"
        )
    }


def analyse(
    conn: sqlite3.Connection, *, report: Mapping[str, Any] | None = None
) -> list[str]:
    """Compute every result table from the database's sweep runs and write each with
    `store.write_result_table` (replacing an earlier one); returns the table names.

    Arm statuses come from `state_arms` when the snapshot says they are authoritative, else
    they are inferred from the runs; every description names which. `report` is the sweep's
    own `report.json` (`state_source.SweepState.report`, not stored in the database): when
    given, `cross_check` compares it with the leaderboard of its `rank_rung` and the
    mismatches are written to `cross_check` (no rows = the two agree).

    Raises ValueError when the snapshot row is missing (no ingest yet) or says the statuses
    are authoritative while `state_arms` is empty.
    """
    snapshot = read_snapshot(conn)
    if snapshot is None:
        raise ValueError("no snapshot row: run the W&B ingest before the analysis")
    authoritative: bool = snapshot["statuses_authoritative"]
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
    diagnostic = diagnostics(rows, runs)
    costs = cost(runs, snapshot, read_progress(conn))
    tag = "statuses " + (STATUSES_AUTHORITATIVE if authoritative else STATUSES_INFERRED)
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
            overall(final, rows),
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
                for row in contrasts(rows, family=family)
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
            dense_check(final),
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
    ]
    if report is not None:
        rung = report["rank_rung"]
        if rung not in boards:
            raise ValueError(f"the report's rank_rung {rung} is not a round")
        tables.append(
            (
                "cross_check",
                [{"problem": p} for p in cross_check(boards[rung], report)],
                (
                    f"Mismatches between the round-{rung} leaderboard and the sweep's own "
                    f"report.json; no rows = they agree ({tag})."
                ),
            )
        )
    for name, table, description in tables:
        write_result_table(conn, name, table, description=description)
    return [name for name, _, _ in tables]
