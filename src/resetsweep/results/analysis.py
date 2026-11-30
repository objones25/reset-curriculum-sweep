"""Core analysis of the sweep's runs: one row per arm and round, per-group leaderboards with
verdicts against the `uniform` control, and a cross-check against the sweep's own report.

Pure functions over `RunRecord`s and plain rows; no I/O. Rules (design spec section 6):

- Only ``kind == "sweep"`` runs count. Rounds are never mixed: every number comes from the runs
  of one arm at one round (one step budget).
- `cross_check` compares the leaderboards with the sweep's format-2 `report.json`
  (`sweep.report.build_report`, spec 8.2): each report group at its own rung, arm by arm on
  `arm_id`. A group with no ranked `uniform` is anchorless here and unscaled in the report:
  neither normalises it.
- Rounds 0 and 1 are descriptive: every arm with an ok seed is listed whatever its status.
  At every round each arm is scored on its own ok seeds and compared with `uniform` on the
  seeds they share (spec 8.3, see `leaderboards`).
- Verdicts: an exact two-sided sign-flip test on the seed-paired differences
  (`paired.sign_flip_p`), only with at least `paired.MIN_PAIRED_SEEDS_FOR_VERDICT` (8)
  paired seeds, Benjamini-Hochberg adjusted within the group (one family = every tested arm
  of the group at that round against the group's `uniform`; an arm that is all zeros against
  an all-zero `uniform` is "no signal" and is not tested), rejected at q = 0.10.
- Duplicate training (`duplicate_training`, spec 5.8): the scheduler's duplicate classes per
  group and round, with a run whose fingerprint is not known reported as unknown, never as
  "no duplicates".
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from resetsweep.results.inference import bh_adjust, prob_improvement, rejects
from resetsweep.results.paired import (
    MIN_PAIRED_SEEDS_FOR_VERDICT,
    min_attainable_p,
    paired_diffs,
    paired_power,
    sign_flip_p,
)
from resetsweep.results.records import (
    RunRecord,
    SummarySchema,
    SummarySchemaError,
    SummaryValues,
    summary_values,
)
from resetsweep.sweep.arms import group_label
from resetsweep.sweep.duplicates import RunKey, duplicate_classes
from resetsweep.sweep.report import REPORT_FORMAT
from resetsweep.sweep.scheduler import ANCHOR_METHOD, LIVE_STATUSES, RETRY_SEED_OFFSET
from resetsweep.sweep.stats import bootstrap_ci, iqm, normalise

_log = logging.getLogger(__name__)

FINAL_ROUND: Final = 2
BH_Q: Final = 0.10
# The two-arm contrasts (`contrasts`, `questions.dense_check`) test only with at least this
# many seeds per side: 2 against 2 has a smallest exact p of 2/6, never rejected at q = 0.10.
# The leaderboard needs `paired.MIN_PAIRED_SEEDS_FOR_VERDICT` paired seeds instead.
MIN_SEEDS_VERDICT: Final = 3
# Absolute: both sides compute the same IQM and normalisation in float64.
CROSS_CHECK_TOLERANCE: Final = 1e-12
NOT_COMPARABLE_OLD_REPORT: Final = (
    "not comparable: the report has no seed_policy (written before 2026-11-28)"
)

# A group where no arm shares this many paired seeds with `uniform` is flagged.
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
# A leaderboard row below `MIN_PAIRED_SEEDS_FOR_VERDICT` paired seeds, and an untested
# two-arm contrast or dense-task row.
VERDICT_NOT_TESTED: Final = "not tested"
NO_SIGNAL_REASON: Final = "every paired value is 0 on both sides"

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


def _arm_round_schema(
    label: str, round: int, ok_runs: Sequence[RunRecord]
) -> tuple[SummarySchema | None, list[SummaryValues]]:
    """The one summary schema of the arm-round's ok runs (None when it has none) and each ok
    run's summary values. A sweep is one schema; a mix, or an ok run with no end-of-run
    summary, raises SummarySchemaError."""
    values = [summary_values(r) for r in ok_runs]
    for r, v in zip(ok_runs, values, strict=True):
        if v.schema == "none":
            raise SummarySchemaError(
                f"run {r.wandb_id} is ok but has no end-of-run summary"
            )
    schemas: list[SummarySchema] = sorted({v.schema for v in values})
    if len(schemas) > 1:
        raise SummarySchemaError(
            f"arm {label} round {round} mixes summary schemas {schemas}"
        )
    return (schemas[0] if schemas else None), values


def _reached(r: RunRecord, v: SummaryValues) -> float:
    """The run's reached flag in its own schema: `reached_success` (v2, the step-0 eval does
    not count) or the stored `reached_reward` column (v1, it does)."""
    name = "reached_success" if v.schema == "v2" else "reached_reward"
    value = v.reached_success if v.schema == "v2" else r.reached_reward
    if value is None:
        raise ValueError(f"run {r.wandb_id} is ok but has no {name}")
    return value


def _steps_to_first(r: RunRecord, v: SummaryValues) -> float | None:
    """`steps_to_first_success` (v2) or the stored `steps_to_first_reward` column (v1)."""
    return v.steps_to_first_success if v.schema == "v2" else r.steps_to_first_reward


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
    arm_ids = sorted({str(r.arm_id) for _, r in ordered})
    if len(arm_ids) != 1:
        raise ValueError(f"arm {label} round {round} has runs under arm ids {arm_ids}")
    seeds = [seed for seed, _ in ordered]
    first = ordered[0][1]
    ok = [(seed, r) for seed, r in ordered if r.status == "ok"]
    ok_runs = [r for _, r in ok]
    aucs = _ok_values(ok_runs, "auc")
    finals = _ok_values(ok_runs, "final_success")
    schema, values = _arm_round_schema(label, round, ok_runs)
    reached = [_reached(r, v) for r, v in zip(ok_runs, values, strict=True)]
    v2 = schema == "v2"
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
        "arm_id": first.arm_id,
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
        "steps_to_first_reward_ok": [
            _steps_to_first(r, v) for r, v in zip(ok_runs, values, strict=True)
        ],
        "ever_succeeded_share_ok": [
            None if v2 else r.ever_succeeded_share for r in ok_runs
        ],
        "pool_success_share_ok": [v.pool_success_share for v in values],
        "summary_schema": schema,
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
    `aucs_ok`, `finals_ok`, `ok_seeds`, `reached_ok`, `steps_to_first_reward_ok`,
    `ever_succeeded_share_ok` and `pool_success_share_ok` are aligned lists; `seeds` and
    `wandb_ids` list every run.

    `summary_schema` names the summary keys the ok runs were read with
    (`records.SummaryValues`; None without an ok run), and the first-success columns follow
    it. Schema v2 (`train.py` since the audit fixes): `reached_ok` and `reached_share` are
    `reached_success`, which does not count the step-0 eval, `steps_to_first_reward_ok` is
    `steps_to_first_success`, `ever_succeeded_share_ok` is all None and
    `pool_success_share_ok` holds the pool success share. Schema v1 (the first sweep):
    `reached_reward` and `steps_to_first_reward`, which count the step-0 eval, the
    ever-succeeded share, and `pool_success_share_ok` all None.
    `ci_low`/`ci_high` (95% bootstrap of the IQM, seed 0) need two ok seeds.
    `max_round_reached` is the highest round at which the arm has any run.

    Raises ValueError for a sweep run without labels, round or seed, an ok run without an AUC,
    final success or reached flag, one seed run under two arm ids at one round, and an arm
    whose ids disagree in, or are all missing from, `arm_status`; SummarySchemaError (a
    ValueError) for an ok run with no end-of-run summary and an arm-round that mixes schemas.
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


def _by_seed(m: Mapping[str, Any]) -> dict[int, float]:
    return dict(zip(m["ok_seeds"], m["aucs_ok"], strict=True))


def _power_1sd(diffs: Sequence[float]) -> float:
    """Simulated power for a true effect of one sd of the row's own differences, at their
    count; 0.0 when they have no spread or fewer than two. The sign-flip test is
    scale-free, so the value depends only on k (the count), not on the differences."""
    if len(diffs) < 2:
        return 0.0
    sd = float(np.std(diffs, ddof=1))
    if sd == 0.0:
        return 0.0
    return paired_power(effect=sd, sd_diff=sd, n=len(diffs))


def _compare_with_uniform(
    pairs: Sequence[tuple[Row, Mapping[str, Any]]],
    uniform: tuple[Row, Mapping[str, Any]],
) -> None:
    """Fill the comparison fields of every arm but `uniform`, in place, on the seeds the
    arm shares with `uniform` (`paired.paired_diffs`)."""
    u_entry, u_member = uniform
    u_values = _by_seed(u_member)
    tested: list[Row] = []
    for e, m in pairs:
        if e is u_entry:
            continue
        values = _by_seed(m)
        paired = paired_diffs(values, u_values)
        k = len(paired.bases)
        seed_of = {seed % RETRY_SEED_OFFSET: seed for seed in values}
        seeds = [seed_of[base] for base in paired.bases]
        a = [values[seed] for seed in seeds]
        b = [u_values[seed] for seed in seeds]
        e["k"] = k
        e["seeds_used"] = seeds
        e["aucs_k"] = a
        e["uniform_aucs_k"] = b
        e["n_excluded_retries"] = paired.n_excluded_retries
        e["verdict"] = VERDICT_NOT_TESTED
        e["verdict_reason"] = f"{k} paired seeds, {MIN_PAIRED_SEEDS_FOR_VERDICT} needed"
        if k == 0:
            continue
        mean_diff = float(np.mean(paired.diffs))
        e["mean_diff_vs_uniform"] = mean_diff
        e["raw_diff_vs_uniform"] = mean_diff
        e["prob_improvement"] = prob_improvement(a, b)
        e["p_perm"] = sign_flip_p(paired.diffs)
        e["min_p"] = min_attainable_p(k)
        e["power_1sd"] = _power_1sd(paired.diffs)
        if k < MIN_PAIRED_SEEDS_FOR_VERDICT:
            continue
        e["verdict_reason"] = None
        if all(v == 0.0 for v in (*a, *b)):
            # Nothing to test: the p-value is 1 by construction, and the arm stays out of
            # the BH family so it cannot dilute the arms that were tested.
            e["verdict"] = VERDICT_NO_SIGNAL
            e["verdict_reason"] = NO_SIGNAL_REASON
        else:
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
    *,
    statuses_authoritative: bool,
) -> Row:
    """One arm's row, scored on all its ok seeds (ok runs are in seed order)."""
    aucs = list(m["aucs_ok"])
    n = len(aucs)
    ci_low, ci_high = bootstrap_ci(np.asarray(aucs), seed=0) if n >= 2 else (None, None)
    return {
        "group": group,
        "arm": m["arm"],
        "arm_id": m["arm_id"],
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
        "seeds_used": list(m["ok_seeds"]),
        "aucs_k": list(aucs),
        "uniform_aucs_k": None,
        "n_excluded_retries": None,
        "raw_diff_vs_uniform": None,
        "mean_diff_vs_uniform": None,
        "p_perm": None,
        "min_p": None,
        "power_1sd": None,
        "p_bh": None,
        "prob_improvement": None,
        "verdict": None,
        "verdict_reason": None,
        "evidence": EVIDENCE[round],
        "statuses": "authoritative" if statuses_authoritative else "inferred",
        "status": m["status"],
        "group_flags": [],
    }


def _scale_set(
    pairs: Sequence[tuple[Row, Mapping[str, Any]]],
    anchor: Mapping[str, Any],
    *,
    round: int,
) -> list[Row]:
    """The rows that set and receive the normalised scale. At the final round, as the
    report ranks (`sweep.report._rank_and_normalise`): the arms with at least as many ok
    seeds as `uniform`, so a short arm neither moves the scale nor gets a score. Earlier
    rounds have no report to match: every arm."""
    if round != FINAL_ROUND:
        return [e for e, _ in pairs]
    return [e for e, m in pairs if m["seeds_ok"] >= anchor["seeds_ok"]]


def _group_board(
    group: str,
    members: Sequence[Mapping[str, Any]],
    round: int,
    *,
    statuses_authoritative: bool,
) -> list[Row]:
    pairs = [
        (_entry(group, m, round, statuses_authoritative=statuses_authoritative), m)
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
        anchor_entry, anchor_member = anchors[0]
        low = anchor_entry["iqm_k"]
        scaled = _scale_set(pairs, anchor_member, round=round)
        high = max(e["iqm_k"] for e in scaled)
        if high <= low:  # uniform is the best scaled arm: nothing to scale by
            flags.append(FLAG_UNSCALED)
        else:
            for e in scaled:
                e["normalised"] = normalise(e["iqm_k"], low=low, high=high)
        _compare_with_uniform(pairs, anchors[0])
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
    """One row per (group, arm) at `round`, groups by label, arms by IQM then label.

    **Final round** (evidence ``claim``) follows the sweep's own report, which `cross_check`
    compares. Members are the arms with an ok seed at the round and, when the statuses are
    authoritative, a live status (`scheduler.LIVE_STATUSES`).

    **Rounds 0 and 1** (``descriptive`` / ``suggestive``) list every arm with an ok seed at
    the round, whatever its status.

    At every round (spec 8.3) each arm is scored on all of its own ok seeds, so an arm short
    of seeds changes no other arm's score, and compared with `uniform` on the seeds the two
    share (`paired.paired_diffs`: paired on base seed, a retried slot only with the same
    seed).

    Fields: `iqm_k` is the IQM of `aucs_iqm` (all `n_iqm` ok seeds; the name is kept for the
    dashboard), with `ci_low`/`ci_high` when ``n_iqm >= 2``. `k` is the number of seeds
    paired with `uniform`, and `seeds_used`, `aucs_k` and `uniform_aucs_k` are those seeds
    and both sides' values on them, in base-seed order; `n_excluded_retries` counts the
    shared bases left out because the two sides ran different seeds there. For `uniform`
    itself and in an anchorless group, `k`/`aucs_k` repeat `n_iqm`/`aucs_iqm` and the
    comparison fields are None.

    `normalised` maps `uniform`'s `iqm_k` to 0 and the best `iqm_k` to 1. At the final
    round the scale is set by, and given to, the arms with at least as many ok seeds as
    `uniform` (the report's ranked set); an arm short of seeds there has `normalised` None.
    It is None in a group flagged `anchorless` (no `uniform` among the members) or
    `unscaled` (no arm of that set beats `uniform`); `insufficient_seeds` flags a group where no comparison has k >= 2
    (`uniform`'s own row does not count unless it is the only row).

    Against `uniform`, for every other arm of an anchored group with k >= 1:
    `mean_diff_vs_uniform` (the mean paired difference, the tested statistic) and
    `raw_diff_vs_uniform` (the same value), `prob_improvement` over the k paired values,
    `p_perm` (`paired.sign_flip_p`), `min_p` (the smallest p k seeds can reach, 2 / 2**k)
    and `power_1sd` (`paired.paired_power` for a true effect of one sd of the row's own
    differences, 0.0 when they have no spread or k < 2). With k = 0 these are None. Then
    `verdict` and `verdict_reason`:

    - ``"not tested"`` with ``"<k> paired seeds, 8 needed"`` when k is below
      `paired.MIN_PAIRED_SEEDS_FOR_VERDICT` (8): at 5 seeds the smallest p is 0.0625, so the
      sweep's own final round gives no verdict; `p_bh` stays None;
    - ``"no signal"`` when k >= 8 and every compared value on both sides is 0, with
      ``"every paired value is 0 on both sides"``: `p_perm` is 1.0 by construction and
      `p_bh` stays None;
    - otherwise `p_bh` is set, and the verdict is ``"better"``/``"worse"`` when
      ``p_bh <= 0.10`` (`inference.rejects`) by the sign of the mean difference, else
      ``"no clear difference"``; `verdict_reason` is None.

    The BH family is the group's tested arms at the round: every arm with k >= 8 paired
    seeds where some value is non-zero (`inverted` controls included).

    `statuses` says whether the rows' `status` comes from the sweep's state.

    Raises ValueError for an unknown round, rows whose statuses do not match
    `statuses_authoritative`, a group with more than one `uniform` arm, an arm with two
    ok seeds on one base seed, and more than `paired.MAX_PAIRED_SEEDS` (20) paired seeds.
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
    """None matches only None, NaN only NaN, an infinity only itself; finite values match
    within `CROSS_CHECK_TOLERANCE`."""
    if ours is None or theirs is None:
        return ours is not theirs
    if math.isnan(ours) or math.isnan(theirs):
        return not (math.isnan(ours) and math.isnan(theirs))
    if math.isinf(ours) or math.isinf(theirs):
        return ours != theirs
    return abs(ours - theirs) > CROSS_CHECK_TOLERANCE


def _by_arm_id(
    rows: Sequence[Mapping[str, Any]], *, side: str, group: str, label_key: str
) -> dict[str, Mapping[str, Any]]:
    """`rows` by `arm_id`, unique within a group at one round. Raises ValueError for a row
    without one and for an id on two rows: either would leave an arm unmatched."""
    out: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        arm_id = row["arm_id"]
        if arm_id is None:
            raise ValueError(
                f"group {group}: the {side} row {row[label_key]} has no arm_id"
            )
        if arm_id in out:
            raise ValueError(
                f"group {group}: arm_id {arm_id} is on two {side} rows: "
                f"{out[arm_id][label_key]} and {row[label_key]}"
            )
        out[arm_id] = row
    return out


def _why_absent(arm: Mapping[str, Any], *, live_only: bool) -> str | None:
    """Why the leaderboard has no row for this report row by construction (`_members`), or
    None when it must have one."""
    if arm["seeds_ok"] == 0:
        return "it has no ok seed"
    if live_only and arm["status"] not in LIVE_STATUSES:
        return f"its status is {arm['status']}"
    return None


def _compare_arm(
    name: str, row: Mapping[str, Any], arm: Mapping[str, Any], *, values: bool
) -> list[str]:
    """One arm on both sides: `seeds_ok`, and with `values` its IQM, and its normalised
    score where the report ranks it (an unranked report row must have none)."""
    problems: list[str] = []
    if row["seeds_ok"] != arm["seeds_ok"]:
        problems.append(
            f"{name}: seeds_ok differs: leaderboard {row['seeds_ok']}, "
            f"report {arm['seeds_ok']}"
        )
    if not values:
        return problems
    keys = [("iqm_k", "iqm_auc")]
    if arm["rank"] is not None:
        keys.append(("normalised", "normalised"))
    elif arm["normalised"] is not None:
        problems.append(
            f"{name}: the report has no rank but normalised {arm['normalised']!r}"
        )
    for ours_key, theirs_key in keys:
        if _differs(row[ours_key], arm[theirs_key]):
            problems.append(
                f"{name}: {theirs_key} differs: leaderboard {row[ours_key]!r}, "
                f"report {arm[theirs_key]!r}"
            )
    return problems


def _tie_blocks(ids: Sequence[str], key: Mapping[str, Any]) -> list[frozenset[str]]:
    """`ids` in their order, cut into runs of equal `key`: the tied arms, whose order within a
    run is by label, and the two sides label settings differently (W1 section 4)."""
    blocks: list[list[str]] = []
    for i, arm_id in enumerate(ids):
        if i > 0 and key[arm_id] == key[ids[i - 1]]:
            blocks[-1].append(arm_id)
        else:
            blocks.append([arm_id])
    return [frozenset(b) for b in blocks]


def _check_order(
    group: str,
    ours: Sequence[Mapping[str, Any]],
    report_arms: Sequence[Mapping[str, Any]],
    board: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """The report's ranked arms in rank order against the same arms in leaderboard order, as
    tie blocks: the report's by equal rank, the leaderboard's by equal `iqm_k`. Arms on one
    side only are already problems, so they are left out of both sequences."""
    ranked = [a for a in report_arms if a["rank"] is not None and a["arm_id"] in board]
    ids = {a["arm_id"] for a in ranked}
    theirs = _tie_blocks(
        [a["arm_id"] for a in ranked], {a["arm_id"]: a["rank"] for a in ranked}
    )
    order = [r["arm_id"] for r in ours if r["arm_id"] in ids]
    mine = _tie_blocks(order, {i: board[i]["iqm_k"] for i in order})
    if mine == theirs:
        return []
    labels = {a["arm_id"]: a["label"] for a in ranked}

    def shown(blocks: list[frozenset[str]]) -> list[list[str]]:
        return [sorted(f"{labels[i]} ({i})" for i in b) for b in blocks]

    return [
        f"group {group}: order differs: leaderboard {shown(mine)}, report {shown(theirs)}"
    ]


def _check_ranks(group: str, theirs: Mapping[str, Any]) -> list[str]:
    """The report's own ranks: non-decreasing in list order, and in a ranked group on every
    live row with every planned seed (`report._rank_and_normalise`)."""
    problems: list[str] = []
    ranks = [a["rank"] for a in theirs["arms"] if a["rank"] is not None]
    if ranks != sorted(ranks):
        problems.append(f"group {group}: report ranks are not in list order: {ranks}")
    if theirs["ranked"]:
        problems.extend(
            f"group {group} arm {a['label']} ({a['arm_id']}): live with every planned "
            "seed but has no rank in a ranked group"
            for a in theirs["arms"]
            if a["rank"] is None
            and a["status"] in LIVE_STATUSES
            and a["seeds_ok"] >= theirs["seeds_planned"]
        )
    return problems


def _check_group(
    group: str,
    ours: Sequence[Mapping[str, Any]],
    theirs: Mapping[str, Any],
    *,
    live_only: bool,
    error: str | None,
) -> tuple[list[str], int]:
    """(problems, arms compared) for one report group and its leaderboard rows at its rung."""
    report_rows = _by_arm_id(
        theirs["arms"], side="report", group=group, label_key="label"
    )
    board = _by_arm_id(ours, side="leaderboard", group=group, label_key="arm")
    problems: list[str] = []
    compared = 0
    for arm_id, arm in report_rows.items():
        name = f"group {group} arm {arm['label']} ({arm_id})"
        row = board.get(arm_id)
        why_absent = _why_absent(arm, live_only=live_only)
        if why_absent is not None:
            if row is not None:
                problems.append(
                    f"{name}: should have no leaderboard row ({why_absent}), but has one"
                )
        elif row is None:
            problems.append(f"{name}: only in the report")
        else:
            compared += 1
            problems.extend(_compare_arm(name, row, arm, values=error is None))
    problems.extend(
        f"group {group} arm {row['arm']} ({arm_id}): only in the leaderboard"
        for arm_id, row in board.items()
        if arm_id not in report_rows
    )
    if error is None:
        problems.extend(_check_ranks(group, theirs))
    if error is None and theirs["state"] == "complete" and theirs["ranked"]:
        problems.extend(_check_order(group, ours, theirs["arms"], board))
    return problems, compared


@dataclass(frozen=True)
class CrossCheck:
    """`check_against_report`'s answer: the problem lines (empty = match), how many arms
    were compared on both sides, and whether the report could not be compared at all (then
    `problems` is the one "not comparable" line)."""

    problems: tuple[str, ...]
    arms_compared: int
    not_comparable: bool


def _not_comparable(line: str) -> CrossCheck:
    return CrossCheck(problems=(line,), arms_compared=0, not_comparable=True)


def check_against_report(
    leaderboard_rows: Sequence[Mapping[str, Any]], report: Mapping[str, Any]
) -> CrossCheck:
    """The leaderboards against the sweep's format-2 `report.json`
    (`sweep.report.build_report`, spec 8.2).

    `leaderboard_rows` may hold several rounds: each report group is compared with its rows
    at the group's `rung`, arm by arm on `arm_id` (labels are not compared: the report
    writes settings in declared order, the records sorted by key). Rows of a report group
    at a round above its rung are one problem for the group (the report is behind the
    runs); rows below its rung are earlier rounds, which the report does not describe, and
    are not compared. Every arm at the rung, on either side, is either compared or a
    problem:

    - A report row the leaderboard cannot have by construction must have no row there: one
      with no ok seed, and at the final round with authoritative statuses one that is not
      live (pruned, failed or halted there). Nothing else is compared for these rows, by
      design: the leaderboard has no value for them. Every other report row without a
      leaderboard row, and every leaderboard row without a report row, is a problem, as is
      a leaderboard group the report lacks.
    - Per arm: `seeds_ok`, `iqm_auc` (the leaderboard's `iqm_k`), and `normalised` where
      the report ranks the arm; an unranked report row must have no normalised score.
      Values match within `CROSS_CHECK_TOLERANCE`, NaN only NaN. These are the
      `arms_compared`.
    - The report's ranks: non-decreasing in list order, and in a ranked group on every live
      row with every planned seed (`_check_ranks`).
    - The order, in a complete, ranked group only, as tie blocks (`_check_order`).
    - A report with an `error` ranks nothing: only the arm ids and `seeds_ok` are compared,
      and a first problem line says so, so such a report never reads as a match.

    A report without `seed_policy` (format 1, before 2026-11-28), of another format, or with
    another final rung is `not_comparable`, with one "not comparable" line. Raises
    ValueError for a row without an `arm_id`, an `arm_id` on two rows of one side in a
    group, a group listed twice in the report, and leaderboard rows whose statuses mix
    sources."""
    if "seed_policy" not in report:
        return _not_comparable(NOT_COMPARABLE_OLD_REPORT)
    fmt = report["report_format"]
    if fmt != REPORT_FORMAT:
        return _not_comparable(
            f"not comparable: the report is format {fmt}, this analysis reads format "
            f"{REPORT_FORMAT}"
        )
    if report["final_rung"] != FINAL_ROUND:
        return _not_comparable(
            f"not comparable: the report's final rung is {report['final_rung']}, the "
            f"analysis's final round is {FINAL_ROUND}"
        )
    sources = {r["statuses"] for r in leaderboard_rows}
    if len(sources) > 1:
        raise ValueError(f"leaderboard rows mix statuses {sorted(sources)}")
    authoritative = sources == {"authoritative"}
    error = report["error"]
    problems: list[str] = []
    if error is not None:
        problems.append(
            "the report has an error, so only arm ids and seeds_ok were compared (no "
            f"order, rank, iqm_auc or normalised): {error}"
        )
    by_group: dict[str, list[Mapping[str, Any]]] = {}
    for row in leaderboard_rows:
        by_group.setdefault(row["group"], []).append(row)
    seen: set[str] = set()
    compared = 0
    for group in report["groups"]:
        # Sorted like the records' labels (records.py `_sorted_kw`).
        label = group_label((group["task"], tuple(sorted(group["task_kw"].items()))))
        if label in seen:
            raise ValueError(f"group {label} is twice in the report")
        seen.add(label)
        rung = group["rung"]
        mine = by_group.get(label, [])
        above = sorted({r["round"] for r in mine if r["round"] > rung})
        if above:
            problems.append(
                f"group {label} has leaderboard rows at round {above[-1]}, above the "
                f"report's rung {rung}"
            )
        found, n = _check_group(
            label,
            [r for r in mine if r["round"] == rung],
            group,
            live_only=authoritative and rung == FINAL_ROUND,
            error=error,
        )
        problems.extend(found)
        compared += n
    problems.extend(
        f"group {label} is in the leaderboard but not in the report"
        for label in sorted(set(by_group) - seen)
    )
    return CrossCheck(
        problems=tuple(problems), arms_compared=compared, not_comparable=False
    )


def cross_check(
    leaderboard_rows: Sequence[Mapping[str, Any]], report: Mapping[str, Any]
) -> list[str]:
    """The problem lines of `check_against_report` (see there). Empty means no problem was
    found, which is a match only when some arm was compared (`CrossCheck.arms_compared`)."""
    return list(check_against_report(leaderboard_rows, report).problems)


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
