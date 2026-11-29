"""Core analysis of the sweep's runs: one row per arm and round, per-group leaderboards with
verdicts against the `uniform` control, and a cross-check against the sweep's own report.

Pure functions over `RunRecord`s and plain rows; no I/O. Rules (design spec section 6):

- Only ``kind == "sweep"`` runs count. Rounds are never mixed: every number comes from the runs
  of one arm at one round (one step budget).
- The final-round leaderboard follows `sweep.report.build_report` in membership, the common
  seed count k, the order and the normalisation, so `cross_check` can compare the two. A
  group with no ranked `uniform` is anchorless here and unscaled in the report: neither
  normalises it.
- Rounds 0 and 1 are descriptive: every arm with an ok seed is listed whatever its status,
  scored on its own ok seeds, and compared with `uniform` pairwise (see `leaderboards`).
- Verdicts: an exact two-sided permutation test on the difference of means of the arm's and
  `uniform`'s k values, k >= 3, Benjamini-Hochberg adjusted within the group (one family =
  every tested arm of the group at that round against the group's `uniform`; an arm that is
  all zeros against an all-zero `uniform` is "no signal" and is not tested), rejected at
  q = 0.10.
- Duplicate training (`duplicate_training`, spec 5.8): the scheduler's duplicate classes per
  group and round, with a run whose fingerprint is not known reported as unknown, never as
  "no duplicates".
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np

from resetsweep.results.inference import (
    bh_adjust,
    permutation_p,
    prob_improvement,
    rejects,
)
from resetsweep.results.records import RunRecord
from resetsweep.sweep.arms import group_label
from resetsweep.sweep.duplicates import RunKey, duplicate_classes
from resetsweep.sweep.scheduler import ANCHOR_METHOD, LIVE_STATUSES
from resetsweep.sweep.stats import bootstrap_ci, iqm, normalise

_log = logging.getLogger(__name__)

FINAL_ROUND: Final = 2
BH_Q: Final = 0.10
# A comparison is tested only with at least this many seeds per side: 2 against 2 has a
# smallest exact p of 2/6, which can never be rejected at q = 0.10.
MIN_SEEDS_VERDICT: Final = 3
CROSS_CHECK_TOLERANCE: Final = 1e-12
class UnsupportedReportFormatError(ValueError):
    """A sweep report.json of a `report_format` this analysis cannot read."""


def require_report_format_1(report: Mapping[str, Any]) -> None:
    """The cross-check reads the format-1 report (`rank_rung`, `common_seeds`); a report
    without `report_format` is format 1. Raises UnsupportedReportFormatError for any other,
    such as the format-2 report of spec 8.1, until task 25 moves the cross-check onto it."""
    fmt = report.get("report_format", 1)
    if fmt != 1:
        raise UnsupportedReportFormatError(
            f"report format {fmt} is not yet supported by sweep-results; see Task 25"
        )


# The leaderboard's common-seed floor: a group with fewer common ok seeds is flagged. Kept here
# since the sweep's report (spec 8.1, task 9) has no common seed count; task 26 replaces it.
MIN_COMMON_SEEDS: Final = 2

EVIDENCE: Final[Mapping[int, str]] = {
    0: "descriptive",
    1: "suggestive",
    2: "claim",
}
VERDICT_BETTER: Final = "better"
VERDICT_WORSE: Final = "worse"
VERDICT_NO_DIFFERENCE: Final = "no clear difference"
VERDICT_NO_SIGNAL: Final = "no signal"
VERDICT_ONE_SEED: Final = "1 seed — no verdict"
VERDICT_TOO_FEW_SEEDS: Final = "fewer than 3 seeds — no verdict"

FLAG_ANCHORLESS: Final = "anchorless"
FLAG_UNSCALED: Final = "unscaled"
FLAG_INSUFFICIENT_SEEDS: Final = "insufficient_seeds"

_INFERRED: Final = "inferred:"

Row = dict[str, Any]


# --- arm rounds -------------------------------------------------------------------------------


def _required[T](value: T | None, record: RunRecord, field: str) -> T:
    if value is None:
        raise ValueError(f"sweep run {record.wandb_id} has no {field}")
    return value


def _state_of(
    label: str,
    runs: Sequence[RunRecord],
    arm_status: Mapping[str, tuple[str, int]] | None,
) -> tuple[str, int] | None:
    """The arm's (status, rung) in the sweep's state, found through any of its runs' arm ids."""
    if arm_status is None:
        return None
    ids = sorted({r.arm_id for r in runs if r.arm_id is not None})
    found = {arm_status[i] for i in ids if i in arm_status}
    if len(found) > 1:
        raise ValueError(
            f"arm {label}: its arm ids {ids} disagree in the state: {sorted(found)}"
        )
    if not found:
        raise ValueError(
            f"arm {label} has no status in the state (arm ids {ids}): the state files are "
            "older than the runs, or belong to another sweep"
        )
    return next(iter(found))


def _ok_values(runs: Sequence[RunRecord], field: str) -> list[float]:
    out: list[float] = []
    for r in runs:
        value = getattr(r, field)
        if value is None:
            raise ValueError(f"run {r.wandb_id} is ok but has no {field}")
        out.append(float(value))
    return out


def _one_run_per_seed(
    label: str, round: int, runs: Sequence[tuple[int, RunRecord]]
) -> tuple[list[tuple[int, RunRecord]], list[str]]:
    """(one run per seed in seed order, the W&B ids of the runs set aside). A relaunch can
    run an (arm_id, seed) again: the latest-created ok run stands for the seed, or the
    latest-created run when none is ok. Raises ValueError when one seed has runs under more
    than one arm id (that is not a relaunch but two different arms)."""
    by_seed: dict[int, list[RunRecord]] = {}
    for seed, run in runs:
        by_seed.setdefault(seed, []).append(run)
    kept: list[tuple[int, RunRecord]] = []
    set_aside: list[str] = []
    for seed in sorted(by_seed):
        candidates = by_seed[seed]
        arm_ids = sorted({str(r.arm_id) for r in candidates})
        if len(arm_ids) > 1:
            raise ValueError(
                f"arm {label} round {round}: seed {seed} has runs under more than one "
                f"arm id: {arm_ids}"
            )
        ok = [r for r in candidates if r.status == "ok"]
        chosen = max(ok or candidates, key=lambda r: (r.created_at, r.wandb_id))
        kept.append((seed, chosen))
        set_aside.extend(
            sorted(r.wandb_id for r in candidates if r.wandb_id != chosen.wandb_id)
        )
    if set_aside:
        _log.warning(
            "arm %s round %d: %d duplicate run%s of a seed set aside (the latest-created "
            "ok run is used): %s",
            label,
            round,
            len(set_aside),
            "" if len(set_aside) == 1 else "s",
            ", ".join(set_aside),
        )
    return kept, set_aside


def _arm_round_row(
    label: str,
    round: int,
    runs: Sequence[tuple[int, RunRecord]],
    *,
    max_round: int,
    state: tuple[str, int] | None,
) -> Row:
    ordered, set_aside = _one_run_per_seed(label, round, runs)
    seeds = [seed for seed, _ in ordered]
    first = ordered[0][1]
    ok = [(seed, r) for seed, r in ordered if r.status == "ok"]
    ok_runs = [r for _, r in ok]
    aucs = _ok_values(ok_runs, "auc")
    finals = _ok_values(ok_runs, "final_success")
    reached = _ok_values(ok_runs, "reached_reward")
    iqm_auc = ci_low = ci_high = iqm_final = reached_share = zero_share = None
    if aucs:
        iqm_auc = iqm(np.asarray(aucs))
        iqm_final = iqm(np.asarray(finals))
        reached_share = sum(v > 0 for v in reached) / len(reached)
        zero_share = sum(v == 0.0 for v in finals) / len(finals)
    if len(aucs) >= 2:
        ci_low, ci_high = bootstrap_ci(np.asarray(aucs), seed=0)
    if state is None:
        status = _INFERRED + ("advanced" if max_round > round else "ended_here")
    else:
        status = state[0]
    return {
        "group": _required(first.group_label, first, "group_label"),
        "config": _required(first.config_label, first, "config_label"),
        "arm": label,
        "method": _required(first.method, first, "method"),
        "score": first.score,
        "method_kw": first.method_kw,
        "score_kw": first.score_kw,
        "round": round,
        "seeds_total": len(ordered),
        "seeds_ok": len(ok),
        "seeds_not_ok": sum(r.status == "not_ok" for _, r in ordered),
        "seeds_running": sum(r.status == "running" for _, r in ordered),
        "seeds": seeds,
        "ok_seeds": [seed for seed, _ in ok],
        "aucs_ok": aucs,
        "finals_ok": finals,
        "reached_ok": [v > 0 for v in reached],
        "steps_to_first_reward_ok": [r.steps_to_first_reward for r in ok_runs],
        "ever_succeeded_share_ok": [r.ever_succeeded_share for r in ok_runs],
        "iqm_auc": iqm_auc,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "iqm_final_success": iqm_final,
        "reached_share": reached_share,
        "zero_final_share": zero_share,
        "max_round_reached": max_round,
        "status": status,
        "state_rung": None if state is None else state[1],
        "wandb_ids": [r.wandb_id for _, r in ordered],
        "duplicate_runs": len(set_aside),
        "duplicate_wandb_ids": set_aside,
    }


def arm_rounds(
    runs: Sequence[RunRecord], arm_status: Mapping[str, tuple[str, int]] | None
) -> list[Row]:
    """One row per (arm, round) over the sweep runs, sorted by arm label then round.

    `arm_status` maps every arm id to its arm's (status, rung) in the sweep's state, or is None
    before the state files were applied; the row's `status` is then
    ``"inferred:advanced"`` / ``"inferred:ended_here"`` and `state_rung` is None.

    One run stands for each seed. When a seed was run more than once at a round (a
    relaunch), the latest-created ok run is used, or the latest-created run when none is ok;
    the others are counted in `duplicate_runs`, listed in `duplicate_wandb_ids` and logged
    as a warning, and are in no count or statistic of the row.

    Counts cover that one run per seed (`seeds_total` = ok + not ok + running).
    Statistics use the ok runs only, in seed order (so a retry, seed >= 1000, comes last):
    `aucs_ok`, `finals_ok`, `ok_seeds`, `reached_ok`, `steps_to_first_reward_ok` and
    `ever_succeeded_share_ok` are aligned lists; `seeds` and `wandb_ids` list every run.
    `ci_low`/`ci_high` (95% bootstrap of the IQM, seed 0) need two ok seeds.
    `max_round_reached` is the highest round at which the arm has any run.

    Raises ValueError for a sweep run without labels, round or seed, an ok run without an AUC,
    final success or reached flag, one seed run under two arm ids at one round, and an arm
    whose ids disagree in, or are all missing from, `arm_status`.
    """
    by_arm: dict[str, list[tuple[int, int, RunRecord]]] = {}
    for r in runs:
        if r.kind != "sweep":
            continue
        label = _required(r.arm_label, r, "arm_label")
        entry = (_required(r.round, r, "round"), _required(r.seed, r, "seed"), r)
        by_arm.setdefault(label, []).append(entry)
    rows: list[Row] = []
    for label in sorted(by_arm):
        entries = by_arm[label]
        state = _state_of(label, [r for _, _, r in entries], arm_status)
        max_round = max(round for round, _, _ in entries)
        for round in sorted({round for round, _, _ in entries}):
            at_round = [(seed, r) for rnd, seed, r in entries if rnd == round]
            rows.append(
                _arm_round_row(label, round, at_round, max_round=max_round, state=state)
            )
    return rows


# --- leaderboards -----------------------------------------------------------------------------


def _members(
    arm_rounds_rows: Sequence[Mapping[str, Any]],
    round: int,
    *,
    statuses_authoritative: bool,
) -> dict[str, list[Mapping[str, Any]]]:
    """Each group's arms with an ok seed at the round. At the final round with authoritative
    statuses only live arms are members (report.py build_report)."""
    live_only = statuses_authoritative and round == FINAL_ROUND
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in arm_rounds_rows:
        inferred = str(row["status"]).startswith(_INFERRED)
        if inferred == statuses_authoritative:
            raise ValueError(
                f"statuses_authoritative={statuses_authoritative} but arm {row['arm']} "
                f"has status {row['status']!r}"
            )
        if row["round"] != round or row["seeds_ok"] < 1:
            continue
        if live_only and row["status"] not in LIVE_STATUSES:
            continue
        groups.setdefault(row["group"], []).append(row)
    return groups


def _sort_group(pairs: list[tuple[Row, Mapping[str, Any]]]) -> None:
    """The report's order at every round: by IQM descending, then label."""
    pairs.sort(key=lambda pair: (-pair[0]["iqm_k"], pair[0]["arm"]))


def _compare_with_uniform(
    pairs: Sequence[tuple[Row, Mapping[str, Any]]],
    uniform: tuple[Row, Mapping[str, Any]],
    *,
    round: int,
) -> None:
    """Fill the comparison fields of every arm but `uniform`, in place. Both sides use their
    first k ok seeds: k is the group's common count at the final round (already in the row),
    and min(the arm's, uniform's ok seeds) below it."""
    u_entry, u_member = uniform
    tested: list[Row] = []
    for e, m in pairs:
        if e is u_entry:
            continue
        if round != FINAL_ROUND:
            k = min(m["seeds_ok"], u_member["seeds_ok"])
            e["k"] = k
            e["seeds_used"] = list(m["ok_seeds"][:k])
            e["aucs_k"] = list(m["aucs_ok"][:k])
        k = e["k"]
        a = e["aucs_k"]
        b = list(u_member["aucs_ok"][:k])
        e["uniform_aucs_k"] = b
        e["raw_diff_vs_uniform"] = e["iqm_k"] - u_entry["iqm_k"]
        e["mean_diff_vs_uniform"] = float(np.mean(a) - np.mean(b))
        e["prob_improvement"] = prob_improvement(a, b)
        if k == 1:
            e["verdict"] = VERDICT_ONE_SEED
        elif k < MIN_SEEDS_VERDICT:
            e["verdict"] = VERDICT_TOO_FEW_SEEDS
        elif all(v == 0.0 for v in (*a, *b)):
            # Nothing to test: the p-value is 1 by construction, and the arm stays out of
            # the BH family so it cannot dilute the arms that were tested.
            e["p_perm"] = 1.0
            e["verdict"] = VERDICT_NO_SIGNAL
        else:
            e["p_perm"] = permutation_p(a, b)
            tested.append(e)
    if not tested:
        return
    adjusted = bh_adjust([e["p_perm"] for e in tested])
    for e, p_bh in zip(tested, adjusted, strict=True):
        e["p_bh"] = p_bh
        if rejects(p_bh, BH_Q):
            # The sign of the tested statistic; it cannot be 0 here (p would be 1).
            better = e["mean_diff_vs_uniform"] > 0
            e["verdict"] = VERDICT_BETTER if better else VERDICT_WORSE
        else:
            e["verdict"] = VERDICT_NO_DIFFERENCE


def _entry(
    group: str,
    m: Mapping[str, Any],
    round: int,
    n: int,
    *,
    statuses_authoritative: bool,
) -> Row:
    """One arm's row, scored on its first `n` ok seeds (ok runs are in seed order)."""
    aucs = list(m["aucs_ok"][:n])
    ci_low, ci_high = bootstrap_ci(np.asarray(aucs), seed=0) if n >= 2 else (None, None)
    return {
        "group": group,
        "arm": m["arm"],
        "config": m["config"],
        "method": m["method"],
        "score": m["score"],
        "method_kw": m["method_kw"],
        "score_kw": m["score_kw"],
        "round": round,
        "rank": None,
        "seeds_ok": m["seeds_ok"],
        "seeds_total": m["seeds_total"],
        "n_iqm": n,
        "aucs_iqm": aucs,
        "iqm_k": iqm(np.asarray(aucs)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "normalised": None,
        "k": n,
        "seeds_used": list(m["ok_seeds"][:n]),
        "aucs_k": list(aucs),
        "uniform_aucs_k": None,
        "raw_diff_vs_uniform": None,
        "mean_diff_vs_uniform": None,
        "p_perm": None,
        "p_bh": None,
        "prob_improvement": None,
        "verdict": None,
        "evidence": EVIDENCE[round],
        "statuses": "authoritative" if statuses_authoritative else "inferred",
        "status": m["status"],
        "group_flags": [],
    }


def _group_board(
    group: str,
    members: Sequence[Mapping[str, Any]],
    round: int,
    *,
    statuses_authoritative: bool,
) -> list[Row]:
    # Final round: the sweep's common seed count. Earlier rounds: each arm's own ok seeds.
    common = min(m["seeds_ok"] for m in members) if round == FINAL_ROUND else None
    pairs = [
        (
            _entry(
                group,
                m,
                round,
                m["seeds_ok"] if common is None else common,
                statuses_authoritative=statuses_authoritative,
            ),
            m,
        )
        for m in members
    ]
    anchors = [pair for pair in pairs if pair[0]["method"] == ANCHOR_METHOD]
    if len(anchors) > 1:
        raise ValueError(
            f"group {group} round {round} has {len(anchors)} `{ANCHOR_METHOD}` arms: "
            f"{[e['arm'] for e, _ in anchors]}"
        )
    flags: list[str] = []
    if anchors:
        low = anchors[0][0]["iqm_k"]
        high = max(e["iqm_k"] for e, _ in pairs)
        if high <= low:  # uniform is the best arm: nothing to scale by
            flags.append(FLAG_UNSCALED)
        else:
            for e, _ in pairs:
                e["normalised"] = normalise(e["iqm_k"], low=low, high=high)
        _compare_with_uniform(pairs, anchors[0], round=round)
    else:
        flags.append(FLAG_ANCHORLESS)
    # uniform's own row carries its seed count, not a compared k: leave it out when there
    # is an arm to compare.
    compared = [e["k"] for e, _ in pairs if not (anchors and e is anchors[0][0])]
    if max(compared or [e["k"] for e, _ in pairs]) < MIN_COMMON_SEEDS:
        flags.append(FLAG_INSUFFICIENT_SEEDS)
    _sort_group(pairs)
    entries = [e for e, _ in pairs]
    for rank, e in enumerate(entries, start=1):
        e["rank"] = rank
        e["group_flags"] = list(flags)
    return entries


def leaderboards(
    arm_rounds_rows: Sequence[Mapping[str, Any]],
    *,
    round: int,
    statuses_authoritative: bool,
) -> list[Row]:
    """One row per (group, arm) at `round`, groups by label, arms by IQM then label (round 0:
    the scheduler's rung-0 key).

    **Final round** (evidence ``claim``) follows the sweep's own ranking, which `cross_check`
    compares. Members are the arms with an ok seed at the round and, when the statuses are
    authoritative, a live status (`scheduler.LIVE_STATUSES`). Every member is scored on the
    group's common seed count `k` (the fewest ok seeds among the members), using its first k
    ok seeds in seed order.

    **Rounds 0 and 1** (``descriptive`` / ``suggestive``) list every arm with an ok seed at
    the round, whatever its status. Each arm's IQM and CI use all of its own ok seeds there;
    its comparison with `uniform` uses k = min(its ok seeds, uniform's ok seeds) and the
    first k ok seeds of each side, so an arm pruned after one seed lowers nobody else's k.

    Fields: `iqm_k` is the IQM of `aucs_iqm` (`n_iqm` values), with `ci_low`/`ci_high` when
    ``n_iqm >= 2``. `k`, `seeds_used`, `aucs_k` and `uniform_aucs_k` are the seeds and values
    compared with `uniform`. At the final round ``n_iqm == k`` and ``aucs_iqm == aucs_k``.
    For `uniform` itself and in an anchorless group, `k`/`aucs_k` repeat `n_iqm`/`aucs_iqm`
    and the comparison fields are None.

    `normalised` maps `uniform`'s `iqm_k` to 0 and the best `iqm_k` to 1. It is None in a
    group flagged `anchorless` (no `uniform` among the members) or `unscaled` (no arm beats
    `uniform`); `insufficient_seeds` flags a group where no comparison has k >= 2
    (`uniform`'s own row does not count unless it is the only row).

    Against `uniform`, for every other arm of an anchored group: `raw_diff_vs_uniform`
    (`iqm_k` minus uniform's `iqm_k`), `mean_diff_vs_uniform` (over the k compared values:
    the tested statistic), `prob_improvement`, and `verdict`:

    - ``"1 seed — no verdict"`` when k = 1;
    - ``"fewer than 3 seeds — no verdict"`` when k = 2, at every round: 2 against 2 has a
      smallest exact p of 2/6, so the test could never reject;
    - ``"no signal"`` when k >= 3 and every value on both sides is 0: no test is performed,
      `p_perm` is shown as 1.0 and `p_bh` stays None;
    - otherwise `p_perm` (exact two-sided permutation test) and `p_bh` are set, and the
      verdict is ``"better"``/``"worse"`` when ``p_bh <= 0.10`` (`inference.rejects`) by the sign of the
      difference of means, else ``"no clear difference"``.

    The BH family is the group's tested arms at the round: every arm compared with `uniform`
    on k >= 3 seeds where some value is non-zero (`inverted` controls included). Arms with
    a no-verdict label or ``"no signal"`` are not in it.

    `statuses` says whether the rows' `status` comes from the sweep's state.

    Raises ValueError for an unknown round, rows whose statuses do not match
    `statuses_authoritative`, and a group with more than one `uniform` arm.
    """
    if round not in EVIDENCE:
        raise ValueError(f"round must be one of {sorted(EVIDENCE)}, got {round}")
    groups = _members(
        arm_rounds_rows, round, statuses_authoritative=statuses_authoritative
    )
    out: list[Row] = []
    for group in sorted(groups):
        out.extend(
            _group_board(
                group,
                groups[group],
                round,
                statuses_authoritative=statuses_authoritative,
            )
        )
    return out


# --- cross-check ------------------------------------------------------------------------------


def _differs(ours: float | None, theirs: float | None) -> bool:
    if ours is None or theirs is None:
        return ours is not theirs
    if not (math.isfinite(ours) and math.isfinite(theirs)):
        return True  # NaN compares False with everything; never a match
    return abs(ours - theirs) > CROSS_CHECK_TOLERANCE


def _check_group(
    label: str, ours: Sequence[Mapping[str, Any]], theirs: Mapping[str, Any]
) -> list[str]:
    problems: list[str] = []
    our_arms = [r["arm"] for r in ours]
    their_arms = [a["label"] for a in theirs["arms"]]
    if set(our_arms) != set(their_arms):
        problems.append(
            f"group {label}: arm set differs: only in the leaderboard "
            f"{sorted(set(our_arms) - set(their_arms))}, only in the report "
            f"{sorted(set(their_arms) - set(our_arms))}"
        )
    elif our_arms != their_arms:
        problems.append(
            f"group {label}: order differs: leaderboard {our_arms}, report {their_arms}"
        )
    if ours[0]["k"] != theirs["common_seeds"]:
        problems.append(
            f"group {label}: common_seeds differs: leaderboard k {ours[0]['k']}, "
            f"report {theirs['common_seeds']}"
        )
    by_arm = {r["arm"]: r for r in ours}
    for arm in theirs["arms"]:
        row = by_arm.get(arm["label"])
        if row is None:
            continue
        for ours_key, theirs_key in (
            ("iqm_k", "iqm_auc"),
            ("normalised", "normalised"),
        ):
            if _differs(row[ours_key], arm[theirs_key]):
                problems.append(
                    f"group {label} arm {arm['label']}: {theirs_key} differs: "
                    f"leaderboard {row[ours_key]!r}, report {arm[theirs_key]!r}"
                )
    return problems


def cross_check(
    leaderboard_rows: Sequence[Mapping[str, Any]], report: Mapping[str, Any]
) -> list[str]:
    """Mismatches between one round's leaderboard and the sweep's `report.json`
    (`report.build_report`): the round, the groups, and per group the arm set, the order, the
    common seed count, and each arm's `iqm_auc` and `normalised` to 1e-12 (a NaN or infinite
    value on either side is a mismatch). Empty = match. Raises UnsupportedReportFormatError
    for a report of another format than 1 (`require_report_format_1`).
    Only the final-round leaderboard follows the report's membership and k; a round-0 or
    round-1 leaderboard matches a report ranked there only when every arm with results at
    that round is live and has the same number of ok seeds."""
    require_report_format_1(report)
    rounds = sorted({r["round"] for r in leaderboard_rows})
    if rounds != [report["rank_rung"]]:
        rung = report["rank_rung"]
        return [
            f"leaderboard rounds {rounds} differ from the report's rank_rung {rung}"
        ]
    ours: dict[str, list[Mapping[str, Any]]] = {}
    for row in leaderboard_rows:
        ours.setdefault(row["group"], []).append(row)
    problems: list[str] = []
    seen: set[str] = set()
    for group in report["groups"]:
        label = group_label((group["task"], tuple(group["task_kw"].items())))
        seen.add(label)
        if label not in ours:
            problems.append(
                f"group {label} is in the report but not in the leaderboard"
            )
            continue
        problems.extend(_check_group(label, ours[label], group))
    problems.extend(
        f"group {label} is in the leaderboard but not in the report"
        for label in sorted(set(ours) - seen)
    )
    return problems


# --- duplicate training (spec 5.8) -------------------------------------------------------------

DUPLICATE: Final = "duplicate"
FINGERPRINT_UNKNOWN: Final = "unknown"


def duplicate_training(rows: Sequence[Mapping[str, Any]]) -> list[Row]:
    """The exact-duplicate classes per (group, round), by `sweep.duplicates.duplicate_classes`
    (the rule the scheduler applies before every cut).

    Each input row is one ok run: `group`, `round`, `arm` (its label), `seed` and
    `fingerprint`, which is None when the run's fingerprint is not known (the old sweep logged
    none, and a stored history without the training series cannot give one). Output, sorted
    by (group, round), then classes before the unknown row:

    - one ``status = "duplicate"`` row per class: its `arms` (sorted), `n_arms`, `n_seeds`
      (the seeds on which at least two of its members have a fingerprint) and the group's
      `n_unknown`;
    - one ``status = "unknown"`` row per (group, round) with an unknown fingerprint: the
      `arms` with one, `n_arms`, `n_seeds` None and `n_unknown` (those runs). So a group
      whose runs carry no fingerprint never reads as "no duplicates": only a group with no row
      at all, and every fingerprint known, has none.
    """
    by_round: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for r in rows:
        by_round.setdefault((r["group"], r["round"]), []).append(r)
    out: list[Row] = []
    for (group, round), runs in sorted(by_round.items()):
        known = [r for r in runs if r["fingerprint"] is not None]
        unknown = [r for r in runs if r["fingerprint"] is None]
        base: Row = {"group": group, "round": round}
        for members in duplicate_classes(
            RunKey(r["arm"], r["seed"], r["fingerprint"]) for r in known
        ):
            ran = [r["seed"] for r in known if r["arm"] in members]
            out.append(
                {
                    **base,
                    "status": DUPLICATE,
                    "arms": list(members),
                    "n_arms": len(members),
                    "n_seeds": sum(ran.count(s) >= 2 for s in set(ran)),
                    "n_unknown": len(unknown),
                }
            )
        if unknown:
            arms = sorted({r["arm"] for r in unknown})
            out.append(
                {
                    **base,
                    "status": FINGERPRINT_UNKNOWN,
                    "arms": arms,
                    "n_arms": len(arms),
                    "n_seeds": None,
                    "n_unknown": len(unknown),
                }
            )
    return out
