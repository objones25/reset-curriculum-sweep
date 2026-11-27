"""Core analysis of the sweep's runs: one row per arm and round, per-group leaderboards with
verdicts against the `uniform` control, and a cross-check against the sweep's own report.

Pure functions over `RunRecord`s and plain rows; no I/O. Rules (design spec section 6):

- Only ``kind == "sweep"`` runs count. Rounds are never mixed: every number comes from the runs
  of one arm at one round (one step budget).
- Membership, the common seed count k, the order and the normalisation of a leaderboard follow
  `sweep.report.build_report`, so `cross_check` can compare the two. One difference: the report
  also treats a group as anchorless when the scheduler flags it (`anchorless_groups()`), which
  the runs alone cannot show. At the final round a flagged group has no ranked `uniform` either,
  so the two agree there; at an earlier round `cross_check` reports the difference.
- Verdicts: an exact two-sided permutation test on the difference of means of the arm's and
  `uniform`'s k values, Benjamini-Hochberg adjusted within the group (one family = every other
  arm of the group at that round against the group's `uniform`), rejected at q = 0.10.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np

from resetsweep.results.inference import bh_adjust, permutation_p, prob_improvement
from resetsweep.results.records import RunRecord
from resetsweep.sweep.report import MIN_COMMON_SEEDS, group_label
from resetsweep.sweep.scheduler import ANCHOR_METHOD, LIVE_STATUSES
from resetsweep.sweep.stats import bootstrap_ci, iqm, normalise, rung0_group_keys
from resetsweep.train import RunResult

FINAL_ROUND: Final = 2
BH_Q: Final = 0.10
# Below the final round a comparison is tested only with at least this many common seeds.
MIN_SEEDS_EARLY_VERDICT: Final = 3
CROSS_CHECK_TOLERANCE: Final = 1e-12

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


def _arm_round_row(
    label: str,
    round: int,
    runs: Sequence[tuple[int, RunRecord]],
    *,
    max_round: int,
    state: tuple[str, int] | None,
) -> Row:
    ordered = sorted(runs, key=lambda pair: pair[0])
    seeds = [seed for seed, _ in ordered]
    if len(set(seeds)) != len(seeds):
        raise ValueError(
            f"arm {label} round {round}: more than one run for a seed in {seeds}"
        )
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
    }


def arm_rounds(
    runs: Sequence[RunRecord], arm_status: Mapping[str, tuple[str, int]] | None
) -> list[Row]:
    """One row per (arm, round) over the sweep runs, sorted by arm label then round.

    `arm_status` maps every arm id to its arm's (status, rung) in the sweep's state, or is None
    before the state files were applied; the row's `status` is then
    ``"inferred:advanced"`` / ``"inferred:ended_here"`` and `state_rung` is None.

    Counts cover every run of the arm at the round (`seeds_total` = ok + not ok + running).
    Statistics use the ok runs only, in seed order (so a retry, seed >= 1000, comes last):
    `aucs_ok`, `finals_ok`, `ok_seeds`, `reached_ok`, `steps_to_first_reward_ok` and
    `ever_succeeded_share_ok` are aligned lists; `seeds` and `wandb_ids` list every run.
    `ci_low`/`ci_high` (95% bootstrap of the IQM, seed 0) need two ok seeds.
    `max_round_reached` is the highest round at which the arm has any run.

    Raises ValueError for a sweep run without labels, round or seed, an ok run without an AUC,
    final success or reached flag, two runs of one seed at one round, and an arm whose ids
    disagree in, or are all missing from, `arm_status`.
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
    """The ranked arms of each group (report.py build_report: live status, ok results at the
    round). Without the state every arm with an ok seed at the round is a member."""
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
        if statuses_authoritative and row["status"] not in LIVE_STATUSES:
            continue
        groups.setdefault(row["group"], []).append(row)
    return groups


def _rung0_result(row: Mapping[str, Any], i: int) -> RunResult:
    """The i-th ok run as the `RunResult` `stats.rung0_group_keys` ranks (the fields it reads)."""
    ever = row["ever_succeeded_share_ok"][i]
    steps = row["steps_to_first_reward_ok"][i]
    return RunResult(
        arm_id=row["arm"],
        seed=row["ok_seeds"][i],
        status="ok",
        error=None,
        auc=row["aucs_ok"][i],
        final_success=row["finals_ok"][i],
        reached_reward=row["reached_ok"][i],
        steps_to_first_reward=steps,
        ever_succeeded_share=math.nan if ever is None else ever,
        env_steps_train=0,
        env_steps_extra={},
        wall_s=0.0,
    )


def _sort_group(
    entries: list[Row], members: Sequence[Mapping[str, Any]], round: int, k: int
) -> None:
    """The report's order: by IQM then label; at round 0 by the scheduler's rung-0 key."""
    if round != 0:
        entries.sort(key=lambda e: (-e["iqm_k"], e["arm"]))
        return
    keys = rung0_group_keys(
        {m["arm"]: [_rung0_result(m, i) for i in range(k)] for m in members}
    )
    entries.sort(key=lambda e: e["arm"])
    entries.sort(
        key=lambda e: keys[e["arm"]], reverse=True
    )  # stable: label breaks ties


def _compare_with_uniform(
    entries: Sequence[Row], uniform: Row, *, round: int, k: int
) -> None:
    """Fill the comparison fields of every arm but `uniform`, in place."""
    b = uniform["aucs_k"]
    tested: list[Row] = []
    for e in entries:
        if e is uniform:
            continue
        a = e["aucs_k"]
        e["raw_diff_vs_uniform"] = e["iqm_k"] - uniform["iqm_k"]
        e["mean_diff_vs_uniform"] = float(np.mean(a) - np.mean(b))
        e["prob_improvement"] = prob_improvement(a, b)
        if k == 1:
            e["verdict"] = VERDICT_ONE_SEED
        elif round < FINAL_ROUND and k < MIN_SEEDS_EARLY_VERDICT:
            e["verdict"] = VERDICT_TOO_FEW_SEEDS
        else:
            e["p_perm"] = permutation_p(a, b)
            tested.append(e)
    if not tested:
        return
    adjusted = bh_adjust([e["p_perm"] for e in tested])
    for e, p_bh in zip(tested, adjusted, strict=True):
        e["p_bh"] = p_bh
        if all(v == 0.0 for v in (*e["aucs_k"], *b)):
            e["verdict"] = VERDICT_NO_SIGNAL
        elif p_bh <= BH_Q:
            # The sign of the tested statistic; it cannot be 0 here (p would be 1).
            better = e["mean_diff_vs_uniform"] > 0
            e["verdict"] = VERDICT_BETTER if better else VERDICT_WORSE
        else:
            e["verdict"] = VERDICT_NO_DIFFERENCE


def _group_board(
    group: str,
    members: Sequence[Mapping[str, Any]],
    round: int,
    *,
    statuses_authoritative: bool,
) -> list[Row]:
    k = min(m["seeds_ok"] for m in members)
    entries: list[Row] = []
    for m in members:
        aucs = list(m["aucs_ok"][:k])  # ok runs are in seed order: the first k ok seeds
        ci_low, ci_high = (
            bootstrap_ci(np.asarray(aucs), seed=0) if k >= 2 else (None, None)
        )
        entries.append(
            {
                "group": group,
                "arm": m["arm"],
                "config": m["config"],
                "method": m["method"],
                "score": m["score"],
                "method_kw": m["method_kw"],
                "score_kw": m["score_kw"],
                "round": round,
                "rank": None,
                "k": k,
                "seeds_ok": m["seeds_ok"],
                "seeds_total": m["seeds_total"],
                "seeds_used": list(m["ok_seeds"][:k]),
                "aucs_k": aucs,
                "iqm_k": iqm(np.asarray(aucs)),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "normalised": None,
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
        )
    anchors = [e for e in entries if e["method"] == ANCHOR_METHOD]
    if len(anchors) > 1:
        raise ValueError(
            f"group {group} round {round} has {len(anchors)} `{ANCHOR_METHOD}` arms: "
            f"{[e['arm'] for e in anchors]}"
        )
    flags: list[str] = []
    if anchors:
        (uniform,) = anchors
        low = uniform["iqm_k"]
        high = max(e["iqm_k"] for e in entries)
        if high <= low:  # uniform is the best arm: nothing to scale by
            flags.append(FLAG_UNSCALED)
        else:
            for e in entries:
                e["normalised"] = normalise(e["iqm_k"], low=low, high=high)
        _compare_with_uniform(entries, uniform, round=round, k=k)
    else:
        flags.append(FLAG_ANCHORLESS)
    if k < MIN_COMMON_SEEDS:
        flags.append(FLAG_INSUFFICIENT_SEEDS)
    _sort_group(entries, members, round, k)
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
    """One row per (group, arm) ranked at `round`, groups by label, arms in the report's order.

    Members are the arms with an ok seed at the round and, when the statuses are authoritative,
    a live status (`scheduler.LIVE_STATUSES`). Every member is scored on the group's common seed
    count `k` (the fewest ok seeds among the members), using its first k ok seeds in seed order:
    `aucs_k`, `seeds_used`, `iqm_k`, `ci_low`/`ci_high` (k >= 2).

    `normalised` maps `uniform` to 0 and the best arm to 1. It is None in a group flagged
    `anchorless` (no `uniform` among the members) or `unscaled` (no arm beats `uniform`);
    `insufficient_seeds` flags k < 2.

    Against `uniform`, for every other arm of an anchored group: `raw_diff_vs_uniform` (IQM
    minus uniform's IQM), `mean_diff_vs_uniform` (the tested statistic), `prob_improvement`,
    and `verdict`:

    - ``"1 seed — no verdict"`` when k = 1;
    - ``"fewer than 3 seeds — no verdict"`` below the final round when k < 3;
    - otherwise `p_perm` (exact two-sided permutation test) and `p_bh` (BH over the group's
      tested arms) are set, and the verdict is ``"no signal"`` when every value on both sides
      is 0 (the arm stays in the family with p = 1), ``"better"``/``"worse"`` when
      ``p_bh <= 0.10`` by the sign of the difference of means, else ``"no clear difference"``.

    The comparison fields are None for `uniform` itself and in an anchorless group.
    `evidence` is ``claim`` (final round), ``suggestive`` (round 1) or ``descriptive``
    (round 0); `statuses` says whether membership used the sweep's state.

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
    if "common_seeds" in theirs and ours[0]["k"] != theirs["common_seeds"]:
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
    common seed count, and each arm's `iqm_auc` and `normalised` to 1e-12. Empty = match."""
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
