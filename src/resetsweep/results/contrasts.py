"""Paired contrasts between arms of one group that differ in one field (design spec 6.3, Q4
and Q5): a real score against `random` and against its `inverted` control, `p_task` values and
other method settings. Pure: `analysis.arm_rounds` rows in, plain rows out.

Tests follow `analysis.leaderboards`: the exact permutation test on the first k ok seeds of each
side, k >= 3, Benjamini-Hochberg at q = 0.10, and "no signal" (all zeros on both sides) outside
the family. Rounds never mix: both arms of a pair are read at the same round.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Final, Literal, get_args

import numpy as np

from resetsweep.methods import P_TASK_DEFAULT
from resetsweep.results.analysis import (
    BH_Q,
    EVIDENCE,
    MIN_SEEDS_VERDICT,
    VERDICT_BETTER,
    VERDICT_NO_DIFFERENCE,
    VERDICT_NO_SIGNAL,
    VERDICT_WORSE,
    Row,
)
from resetsweep.results.common import (
    VERDICT_NOT_TESTED,
    Rows,
    any_row,
    arm_statuses,
    by_arm,
    is_claim,
    score_label,
)
from resetsweep.results.inference import (
    bh_adjust,
    permutation_p,
    prob_improvement,
    rejects,
)
from resetsweep.sweep.arms import arm_space
from resetsweep.sweep.scheduler import LIVE_STATUSES
from resetsweep.sweep.stats import iqm

ContrastFamily = Literal[
    "score_vs_random", "score_vs_inverted", "p_task", "method_setting"
]
CONTRAST_FAMILIES: Final[tuple[ContrastFamily, ...]] = get_args(ContrastFamily)

RANDOM_SCORE: Final = "random"
INVERTED_SCORE: Final = "inverted"
P_TASK: Final = "p_task"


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
    for label, rounds in sorted(by_arm(arm_rounds_rows).items()):
        row = any_row(rounds)
        out.append(
            _Arm(
                label=label,
                group=row["group"],
                method=row["method"],
                method_kw=json.loads(row["method_kw"]),
                score=row["score"],
                score_kw=json.loads(row["score_kw"]),
                score_label=score_label(row),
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


def _adjust(family_rows: Sequence[Row], *, sweep_finished: bool) -> None:
    adjusted = bh_adjust([r["p_perm"] for r in family_rows])
    for row, p_bh in zip(family_rows, adjusted, strict=True):
        row["p_bh"] = p_bh
        if rejects(p_bh, BH_Q):
            # The sign of the tested statistic; it cannot be 0 here (p would be 1).
            row["verdict"] = VERDICT_BETTER if row["mean_diff"] > 0 else VERDICT_WORSE
        else:
            row["verdict"] = VERDICT_NO_DIFFERENCE
        # The final leaderboard holds live arms only; a verdict that leans on an arm the
        # sweep dropped is shown but is not a claim.
        live = row["a_status"] in LIVE_STATUSES and row["b_status"] in LIVE_STATUSES
        row["claim"] = live and is_claim(
            row["verdict"],
            evidence=row["evidence"],
            statuses=row["statuses"],
            sweep_finished=sweep_finished,
        )


def contrasts(
    arm_rounds_rows: Rows, *, family: ContrastFamily, sweep_finished: bool = False
) -> list[Row]:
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

    Arms are not filtered by status: a pruned arm's ok seeds are measured and its status is
    in the row (`a_status`, `b_status`). `claim` is True only for a ``better``/``worse``
    verdict at the final round under authoritative statuses with both arms live
    (`scheduler.LIVE_STATUSES`), as on the final leaderboard, and only when `sweep_finished`
    (the snapshot's flag; it defaults to False, so nothing is a claim unless the caller says
    the sweep is over).
    """
    if family not in _PAIRINGS:
        raise ValueError(f"family must be one of {sorted(_PAIRINGS)}, got {family!r}")
    statuses = arm_statuses(arm_rounds_rows)
    families: dict[tuple[str, int], list[Row]] = {}
    out: list[Row] = []
    for pair in _PAIRINGS[family](_arms(arm_rounds_rows)):
        row = _contrast_row(pair, family, statuses)
        out.append(row)
        if pair.a and pair.b and _measure(row, pair.a, pair.b):
            families.setdefault((row["group"], row["round"]), []).append(row)
    for family_rows in families.values():
        _adjust(family_rows, sweep_finished=sweep_finished)
    out.sort(key=lambda r: (r["group"], r["a_arm"] or "", r["b_arm"] or ""))
    return out
