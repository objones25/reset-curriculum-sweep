"""The sweep's own report (spec 8.1): group states, provisional status, pruned finalists, stop
reasons, duplicate classes, all ok seeds per arm.

Most tests read a hand-built `FakeSource`: `_source(...)` returns exactly the arm states,
results, group states and decisions its arguments describe. Each named group has `uniform`,
`point`, one `ball` and one `walk` arm on the final round (rung 2, 5 planned seeds), so the
group count is the number of groups named. Every seed of an arm has the same AUC unless
`seeds` says otherwise, so IQMs and normalised scores are hand-computed. One test drives a
real in-memory `Scheduler` to the end, to pin that it satisfies the report's source protocol.
"""

import hashlib
import json
import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import pytest
from result_factory import make_result

from resetsweep.sweep.arms import Arm, arm_space, group_label
from resetsweep.sweep.decisions import Decision, Kind, ReasonClass, StopReason
from resetsweep.sweep.report import (
    ReportInconsistencyError,
    WandbReportSink,
    _tables,  # pyright: ignore[reportPrivateUsage] # the W&B table rows, without a W&B run
    build_report,
    render_markdown,
    write_report,
)
from resetsweep.sweep.scheduler import (
    LIVE_STATUSES,
    ArmState,
    GroupKey,
    GroupState,
    Job,
    Scheduler,
    SchedulerConfig,
    Status,
    group_of,
)
from resetsweep.train import RunResult

BUDGETS = (10, 30, 90)
SEEDS_PER_RUNG = (2, 3, 5)
FINAL = 2
PLANNED = SEEDS_PER_RUNG[FINAL]
TIE_SEED = 7
METHODS = ("uniform", "point", "ball", "walk")
DEFAULT_AUC = {"uniform": 0.1, "point": 0.3, "ball": 0.5, "walk": 0.7}
PS, RD, AC = "pendulum_sparse", "ramp_deceptive", "acrobot_swingup_sparse"
GroupStateName = Literal["complete", "partial", "halted"]


def _arm(task: str, method: str, score: str | None = "random") -> Arm:
    if method in ("uniform", "point"):
        return Arm(task, (), method, (), None, ())
    return Arm(task, (), method, (("p_task", 0.5),), score, ())


def _arm_id(arm: Arm, rung: int) -> str:
    return hashlib.sha256(f"{arm.label()}@{rung}".encode()).hexdigest()[:16]


STEPS_PLANNED = (
    1000  # optimizer steps planned per run; a share s is s * 1000 steps taken
)


def _results(
    arm: Arm,
    rung: int,
    aucs: Sequence[float | None],
    *,
    shared_training: bool = False,
    step_share: float = 1.0,
) -> list[RunResult]:
    """One result per slot k, on seed 100 rung + k; None is a failed slot. With
    `shared_training` the fingerprint depends on the group and seed only, so every arm built
    with it trains identically. Each ok run takes `step_share` of `STEPS_PLANNED` optimizer
    steps."""
    out: list[RunResult] = []
    for k, auc in enumerate(aucs):
        seed = 100 * rung + k
        if auc is None:
            out.append(make_result(_arm_id(arm, rung), seed, status="failed"))
            continue
        extra: dict[str, Any] = {
            "optimizer_steps": round(step_share * STEPS_PLANNED),
            "optimizer_steps_planned": STEPS_PLANNED,
        }
        if shared_training:
            key = f"{group_label(group_of(arm))}@{seed}"
            extra["train_fingerprint"] = hashlib.sha256(key.encode()).hexdigest()[:16]
        out.append(
            make_result(
                _arm_id(arm, rung),
                seed,
                auc=auc,
                final_success=0.0 if auc == 0.0 else auc,
                **extra,
            )
        )
    return out


def _ok(results: Iterable[RunResult]) -> int:
    return sum(r.status == "ok" for r in results)


@dataclass
class FakeSource:
    """A `ReportSource` that returns exactly what it was built with."""

    arm_states: list[ArmState]
    groups: dict[GroupKey, GroupState]
    log: list[Decision] = field(default_factory=list[Decision])
    rung_budgets: tuple[int, ...] = BUDGETS

    def _state(self, arm: Arm) -> ArmState:
        (st,) = [s for s in self.arm_states if s.arm == arm]
        return st

    def states(self) -> tuple[ArmState, ...]:
        return tuple(self.arm_states)

    def rung_results(self, arm: Arm, rung: int) -> list[RunResult]:
        return [r for r in self._state(arm).results if r.arm_id == _arm_id(arm, rung)]

    def group_states(self) -> dict[GroupKey, GroupState]:
        return dict(self.groups)

    def decisions(self) -> tuple[Decision, ...]:
        return tuple(self.log)

    def seed_failures(self, arm: Arm) -> int:
        st = self._state(arm)
        results = self.rung_results(arm, st.rung)
        slots = {r.seed % 1000 for r in results}
        return len(slots - {r.seed % 1000 for r in results if r.status == "ok"})

    def arm_id(self, arm: Arm, rung: int) -> str:
        return _arm_id(arm, rung)


def _decision(
    kind: Kind,
    group: str,
    rung: int,
    reason: ReasonClass,
    stopped: Iterable[str],
    *,
    duplicates: tuple[tuple[str, ...], ...] = (),
) -> Decision:
    return Decision(
        kind=kind,
        group=group,
        rung=rung,
        reason=reason,
        stopped=tuple(sorted(stopped)),
        duplicates=duplicates,
        tie_seed=TIE_SEED,
        n_results=0,
    )


def _group_state(
    group: GroupKey, state: GroupStateName, rung: int, states: Sequence[ArmState]
) -> GroupState:
    return GroupState(
        group=group,
        state=state,
        rung=rung,
        seeds_ok={
            st.arm.label(): _ok(
                r for r in st.results if r.arm_id == _arm_id(st.arm, rung)
            )
            for st in states
            if st.status in LIVE_STATUSES and st.rung == rung
        },
        seeds_planned=SEEDS_PER_RUNG[rung],
    )


def _source(
    *,
    complete: Sequence[str] = (),
    partial: Sequence[str] = (),
    halted: Sequence[str] = (),
    pruned_in_final: Sequence[str] = (),
    seeds: Mapping[str, Sequence[float | None]] | None = None,
    same_training: Sequence[str] = (),
    step_share: Mapping[str, float] | None = None,
) -> FakeSource:
    """`seeds[method]`: that method's final-round AUCs by slot in every group (a missing slot
    is a failed one). `pruned_in_final`: arm tails (label without the task) pruned as
    `dominated` at the final round's checkpoint 2. `same_training`: methods whose runs share a
    fingerprint on every seed. `step_share[method]`: the share of planned optimizer steps
    each of that method's ok runs takes (1.0 when not named)."""
    seeds = seeds or {}
    step_share = step_share or {}
    arm_states: list[ArmState] = []
    groups: dict[GroupKey, GroupState] = {}
    log: list[Decision] = []
    plan: list[tuple[GroupStateName, Sequence[str]]] = [
        ("complete", complete),
        ("partial", partial),
        ("halted", halted),
    ]
    for state, tasks in plan:
        for task in tasks:
            mine: list[ArmState] = []
            pruned: list[str] = []
            for method in METHODS:
                arm = _arm(task, method)
                aucs = list(seeds.get(method, [DEFAULT_AUC[method]] * PLANNED))
                aucs += [None] * (PLANNED - len(aucs))
                status: Status = "final"
                reason: StopReason | None = None
                if arm.label().split("/", 1)[1] in pruned_in_final:
                    status, reason, aucs = "pruned", "dominated", aucs[:2]
                    pruned.append(arm.label())
                elif state == "halted":
                    status, reason = "halted", "halted"
                results = _results(
                    arm,
                    FINAL,
                    aucs,
                    shared_training=method in same_training,
                    step_share=step_share.get(method, 1.0),
                )
                mine.append(ArmState(arm, FINAL, results, status, reason))
            label = group_label((task, ()))
            if pruned:
                log.append(_decision("prune", label, FINAL, "dominated", pruned))
            if state == "halted":
                stopped = [st.arm.label() for st in mine if st.status == "halted"]
                log.append(_decision("halt", label, FINAL, "halt", stopped))
            groups[(task, ())] = _group_state((task, ()), state, FINAL, mine)
            arm_states += mine
    return FakeSource(arm_states, groups, log)


# The all-zero sweep: pendulum_sparse after an all-zero rung 0. Four arms cut at the promotion
# by `no_evidence`, and walk/random failed at rung 1 (every seed a training failure). The
# promotion record holds one duplicate class, of two of the cut arms.
_CUT_AT_RUNG0 = (
    ("genetic", "random"),
    ("genetic", "rnd"),
    ("ball", "rnd"),
    ("walk", "rnd"),
)
_n_stopped_arms = len(_CUT_AT_RUNG0) + 1
_CUT_CLASS = tuple(sorted(_arm(PS, "genetic", s).label() for s in ("random", "rnd")))


def _source_after_all_zero_round() -> FakeSource:
    group: GroupKey = (PS, ())
    label = group_label(group)
    states: list[ArmState] = []
    for method, score in _CUT_AT_RUNG0:
        arm = _arm(PS, method, score)
        states.append(
            ArmState(arm, 0, _results(arm, 0, [0.0, 0.0]), "pruned", "cut_no_evidence")
        )
    for method in METHODS:
        arm = _arm(PS, method)
        aucs: list[float | None] = (
            [None, None, None] if method == "walk" else [0.2, 0.2, 0.2]
        )
        results = _results(arm, 0, [0.0, 0.0]) + _results(arm, 1, aucs)
        if method == "walk":
            states.append(ArmState(arm, 1, results, "failed", "failure"))
        else:
            states.append(ArmState(arm, 1, results, "promoted"))
    cut = [_arm(PS, m, s).label() for m, s in _CUT_AT_RUNG0]
    log = [
        _decision("promotion", label, 0, "no_evidence", cut, duplicates=(_CUT_CLASS,)),
        _decision("fail", label, 1, "failure", [_arm(PS, "walk").label()]),
    ]
    return FakeSource(states, {group: _group_state(group, "partial", 1, states)}, log)


def _groups(report: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {g["task"]: g for g in report["groups"]}


def _rows(group: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {a["method"]: a for a in group["arms"]}


# --- provisional and group states ----------------------------------------------------------------


def test_report_is_provisional_until_every_group_is_complete() -> None:
    r = build_report(_source(complete=[PS], partial=[RD]))
    assert r["provisional"] == "provisional: 1 of 2 groups complete"
    assert build_report(_source(complete=[PS, RD]))["provisional"] is None


def test_a_halted_group_keeps_the_report_provisional() -> None:
    r = build_report(_source(complete=[PS], halted=[AC]))
    assert r["provisional"] == "provisional: 1 of 2 groups complete"


def test_partial_and_halted_groups_are_listed_not_ranked() -> None:
    r = build_report(_source(complete=[PS], partial=[RD], halted=[AC]))
    g = _groups(r)
    assert (g[RD]["state"], g[RD]["ranked"]) == ("partial", False)
    assert (g[AC]["state"], g[AC]["ranked"]) == ("halted", False)
    assert (g[PS]["state"], g[PS]["ranked"]) == ("complete", True)
    assert all(a["normalised"] is None for a in g[RD]["arms"])
    assert all(a["rank"] is None for a in g[RD]["arms"] + g[AC]["arms"])
    assert len(g[RD]["arms"]) == len(g[AC]["arms"]) == len(METHODS)  # listed
    assert {row["config"] for row in r["overall"]} <= {
        a["config"] for a in g[PS]["arms"]
    }
    assert {row["n_tasks"] for row in r["overall"]} == {
        1
    }  # the partial group is left out
    assert {a["stop_reason"] for a in g[AC]["arms"]} == {"halted"}


def test_a_group_short_of_the_final_round_is_not_ranked() -> None:
    # Rung 1 is the group's highest rung, with every rung-1 seed in: no earlier-rung ranking.
    r = build_report(_source_after_all_zero_round())
    (g,) = r["groups"]
    assert (g["state"], g["ranked"], g["rung"]) == ("partial", False, 1)
    assert {a["rank"] for a in g["arms"]} == {None}
    assert {a["normalised"] for a in g["arms"]} == {None}
    assert r["overall"] == []
    assert r["provisional"] == "provisional: 0 of 1 groups complete"


# --- rows, ranking and normalisation -------------------------------------------------------------


def test_a_complete_group_is_ranked_and_normalised_between_uniform_and_the_best() -> (
    None
):
    r = build_report(_source(complete=[PS]))
    (g,) = r["groups"]
    assert [(a["method"], a["rank"]) for a in g["arms"]] == [
        ("walk", 1),
        ("ball", 2),
        ("point", 3),
        ("uniform", 4),
    ]
    norm = {a["method"]: a["normalised"] for a in g["arms"]}
    # (x - 0.1) / (0.7 - 0.1)
    assert norm == {
        "walk": pytest.approx(1.0),
        "ball": pytest.approx(4 / 6),
        "point": pytest.approx(2 / 6),
        "uniform": 0.0,
    }
    assert g["normalised_reason"] is None


def test_overall_is_the_iqm_over_complete_groups_of_each_configs_normalised_score() -> (
    None
):
    r = build_report(
        _source(complete=[PS, RD], partial=[AC], seeds={"point": [0.4] * PLANNED})
    )
    overall = [
        (row["config"], row["iqm_normalised"], row["n_tasks"]) for row in r["overall"]
    ]
    # point: (0.4 - 0.1) / 0.6 = 0.5 in both complete groups
    assert overall == [
        ("walk[p_task=0.5]/random", pytest.approx(1.0), 2),
        ("ball[p_task=0.5]/random", pytest.approx(4 / 6), 2),
        ("point/-", pytest.approx(0.5), 2),
        ("uniform/-", 0.0, 2),
    ]


def test_arms_pruned_in_the_final_round_are_in_their_groups_table() -> None:
    r = build_report(
        _source(complete=[PS], pruned_in_final=["walk[p_task=0.5]/random"])
    )
    row = next(a for a in r["groups"][0]["arms"] if "walk" in a["label"])
    assert (row["status"], row["stop_reason"], row["normalised"]) == (
        "pruned",
        "dominated",
        None,
    )
    assert (row["rank"], row["seeds_ok"], row["iqm_auc"]) == (
        None,
        2,
        pytest.approx(0.7),
    )
    # the best ranked arm is now ball, so ball is the top of the scale
    assert _rows(r["groups"][0])["ball"]["normalised"] == pytest.approx(1.0)
    assert (
        r["groups"][0]["arms"][-1]["method"] == "walk"
    )  # stopped rows after ranked ones
    assert row["label"] not in {u["label"] for u in r["unranked"]}


def test_each_arm_is_scored_on_all_its_ok_seeds() -> None:
    r = build_report(
        _source(
            complete=[PS],
            seeds={"ball": [0.1, 0.2, 0.3, 0.4, 0.5], "walk": [0.9, 0.9, 0.9, 0.9]},
        )
    )
    rows = _rows(r["groups"][0])
    assert (
        rows["ball"]["iqm_auc"] == pytest.approx(0.3) and rows["ball"]["seeds_ok"] == 5
    )
    assert (
        rows["walk"]["seeds_ok"],
        rows["walk"]["seed_failures"],
        rows["walk"]["short_seeds"],
    ) == (
        4,
        1,
        True,
    )
    assert rows["ball"]["short_seeds"] is False
    assert r["seed_policy"] == "all_ok_seeds" and "common_seeds" not in r["groups"][0]


def test_an_arm_with_fewer_seeds_than_the_anchor_is_shown_but_not_ranked() -> None:
    r = build_report(_source(complete=[PS], seeds={"walk": [0.9, 0.9, 0.9, 0.9]}))
    rows = _rows(r["groups"][0])
    assert rows["walk"]["iqm_auc"] == pytest.approx(0.9)  # shown, with its 4 seeds
    assert (rows["walk"]["rank"], rows["walk"]["normalised"]) == (None, None)
    assert [a["method"] for a in r["groups"][0]["arms"] if a["rank"]] == [
        "ball",
        "point",
        "uniform",
    ]
    assert rows["ball"]["normalised"] == pytest.approx(
        1.0
    )  # ball, not walk, is the best
    assert "walk[p_task=0.5]/random" not in {row["config"] for row in r["overall"]}


def test_a_short_anchor_means_the_group_is_not_ranked() -> None:
    # The reviewer's probe: uniform has 4 of its 5 final seeds; the other arms have all 5.
    r = build_report(_source(complete=[PS], seeds={"uniform": [0.1, 0.1, 0.1, 0.1]}))
    (g,) = r["groups"]
    assert (g["state"], g["ranked"]) == ("complete", False)
    assert {a["rank"] for a in g["arms"]} == {None}
    assert {a["normalised"] for a in g["arms"]} == {None}
    assert len(g["arms"]) == len(METHODS)  # still listed
    assert g["normalised_reason"] == "anchor uniform has 4/5 seeds"
    assert r["overall"] == []
    text = render_markdown(r)
    assert f"### {PS} (complete, not ranked: anchor uniform has 4/5 seeds)" in text


def test_a_group_whose_best_arm_is_uniform_is_not_normalised() -> None:
    flat = {m: [0.2] * PLANNED for m in METHODS}
    r = build_report(_source(complete=[PS], seeds=flat))
    (g,) = r["groups"]
    assert {a["normalised"] for a in g["arms"]} == {None}
    assert g["normalised_reason"] == "uniform is the best arm: nothing to scale by"
    assert r["overall"] == []


def test_a_group_without_a_live_uniform_is_not_ranked() -> None:
    source = _source(complete=[PS], seeds={"walk": [0.9, 0.9, 0.9, 0.9]})
    uniform = _arm(PS, "uniform")
    source.arm_states = [st for st in source.arm_states if st.arm != uniform]
    gs = source.groups[(PS, ())]
    seeds_ok = {k: v for k, v in gs.seeds_ok.items() if k != uniform.label()}
    source.groups[(PS, ())] = replace(gs, seeds_ok=seeds_ok)
    r = build_report(source)
    (g,) = r["groups"]
    assert (g["ranked"], g["normalised_reason"]) == (False, "no live anchor uniform")
    assert {a["rank"] for a in g["arms"]} == {None}
    assert (
        f"### {PS} (complete, not ranked: no live anchor uniform)" in render_markdown(r)
    )


def test_exact_ties_share_a_rank_and_are_ordered_by_label() -> None:
    r = build_report(_source(complete=[PS], seeds={"ball": [0.7] * PLANNED}))
    assert [(a["method"], a["rank"]) for a in r["groups"][0]["arms"]] == [
        ("ball", 1),
        ("walk", 1),
        ("point", 3),
        ("uniform", 4),
    ]


def test_a_pruned_finalist_with_every_seed_and_the_best_auc_is_not_ranked() -> None:
    source = _source(complete=[PS])
    walk = _arm(PS, "walk")
    (st,) = [st for st in source.arm_states if st.arm == walk]
    st.status, st.stop_reason = "pruned", "dominated"
    gs = source.groups[(PS, ())]
    seeds_ok = {k: v for k, v in gs.seeds_ok.items() if k != walk.label()}
    source.groups[(PS, ())] = replace(gs, seeds_ok=seeds_ok)
    source.log.append(_decision("prune", PS, FINAL, "dominated", [walk.label()]))
    rows = _rows(build_report(source)["groups"][0])
    assert (rows["walk"]["seeds_ok"], rows["walk"]["iqm_auc"]) == (
        5,
        pytest.approx(0.7),
    )
    assert (rows["walk"]["rank"], rows["walk"]["normalised"]) == (None, None)
    assert (rows["ball"]["rank"], rows["ball"]["normalised"]) == (1, pytest.approx(1.0))


def test_seeds_ending_at_zero_success_are_counted() -> None:
    r = build_report(
        _source(complete=[PS], seeds={"uniform": [0.0, 0.0, 0.1, 0.1, 0.1]})
    )
    assert _rows(r["groups"][0])["uniform"]["zero_seeds"] == 2


def test_arm_rows_carry_the_arm_id_of_the_ranked_rung() -> None:
    r = build_report(_source(complete=[PS]))
    assert all(len(a["arm_id"]) == 16 for a in r["groups"][0]["arms"])
    assert {a["arm_id"] for a in r["groups"][0]["arms"]} == {
        _arm_id(_arm(PS, m), FINAL) for m in METHODS
    }


def test_a_seed_count_that_disagrees_with_the_group_state_is_reported_as_an_error() -> (
    None
):
    source = _source(complete=[PS])
    gs = source.groups[(PS, ())]
    source.groups[(PS, ())] = replace(
        gs, seeds_ok={**gs.seeds_ok, _arm(PS, "ball").label(): 4}
    )
    r = build_report(source)
    assert "seeds_ok" in r["error"] and PS in r["error"]
    assert len(r["groups"][0]["arms"]) == len(METHODS)  # the rest is still built
    assert render_markdown(r).splitlines()[2].startswith("**error: ")


def test_a_consistent_report_has_no_error_and_format_2() -> None:
    r = build_report(_source(complete=[PS]))
    assert (r["error"], r["report_format"]) == (None, 2)
    assert "error" not in render_markdown(r)


# --- stops and unranked arms ---------------------------------------------------------------------


def test_stops_table_counts_arms_by_group_method_and_reason() -> None:
    r = build_report(_source_after_all_zero_round())
    assert sum(x["n"] for x in r["stops"]) == _n_stopped_arms
    assert {"group", "method", "reason", "n"} == set(r["stops"][0])
    assert any(x["reason"] == "cut_no_evidence" for x in r["stops"])
    assert [(x["method"], x["reason"], x["n"]) for x in r["stops"]] == [
        ("ball", "cut_no_evidence", 1),
        ("genetic", "cut_no_evidence", 2),
        ("walk", "cut_no_evidence", 1),
        ("walk", "failure", 1),
    ]
    assert {x["group"] for x in r["stops"]} == {PS}


def test_stops_count_final_round_prunes_and_halts_once_each() -> None:
    r = build_report(
        _source(complete=[PS], halted=[AC], pruned_in_final=["walk[p_task=0.5]/random"])
    )
    stops = {(x["group"], x["method"], x["reason"]): x["n"] for x in r["stops"]}
    assert stops == {
        (AC, "ball", "halted"): 1,
        (AC, "point", "halted"): 1,
        (AC, "uniform", "halted"): 1,
        (AC, "walk", "dominated"): 1,
        (PS, "walk", "dominated"): 1,
    }


STOPS_UNAVAILABLE = "not available: disagrees with the decision log"


def test_a_stopped_arm_without_its_logged_decision_is_an_error_and_no_stop_counts() -> (
    None
):
    source = _source_after_all_zero_round()
    source.log = source.log[1:]  # drop the promotion that cut four arms
    r = build_report(source)
    assert "decision log" in r["error"] and _CUT_CLASS[0] in r["error"]
    assert r["stops"] == STOPS_UNAVAILABLE
    assert len(r["unranked"]) == len(_CUT_AT_RUNG0)  # the rest is still built
    text = render_markdown(r)
    assert text.splitlines()[2].startswith("**error: stopped arms disagree")
    assert STOPS_UNAVAILABLE in text


def test_a_stopped_arm_logged_twice_is_an_error() -> None:
    source = _source_after_all_zero_round()
    source.log.append(source.log[-1])
    r = build_report(source)
    assert "twice" in r["error"] and r["stops"] == STOPS_UNAVAILABLE


ERROR_NOT_RANKED = "not ranked: the report has an error (see top)"


def _assert_nothing_ranked(r: Mapping[str, Any]) -> None:
    assert r["error"]  # guard: the scenario is inconsistent
    for g in r["groups"]:
        assert (g["ranked"], g["normalised_reason"]) == (False, ERROR_NOT_RANKED)
        assert {(a["rank"], a["normalised"]) for a in g["arms"]} == {(None, None)}
    assert r["overall"] == []


def test_a_g3_error_report_ranks_nothing_but_lists_the_rows() -> None:
    # The reviewer's probe: walk, the best arm, is pruned in the state with no decision.
    source = _source(complete=[PS, RD])
    walk = _arm(PS, "walk")
    (st,) = [st for st in source.arm_states if st.arm == walk]
    st.status, st.stop_reason = "pruned", "dominated"
    gs = source.groups[(PS, ())]
    seeds_ok = {k: v for k, v in gs.seeds_ok.items() if k != walk.label()}
    source.groups[(PS, ())] = replace(gs, seeds_ok=seeds_ok)
    r = build_report(source)
    assert "decision log" in r["error"] and r["stops"] == STOPS_UNAVAILABLE
    _assert_nothing_ranked(r)
    assert [a["seeds_ok"] for a in _groups(r)[PS]["arms"]] == [5] * len(METHODS)
    text = render_markdown(r)
    assert f"### {PS} (complete, {ERROR_NOT_RANKED})" in text
    assert "No overall score: the report has an error (see top)." in text
    tables = _tables(r)
    assert tables["overall"][1] == []
    assert {(row[6], row[15]) for row in tables["per_task"][1]} == {(None, None)}


def test_a_seed_mismatch_error_report_ranks_nothing() -> None:
    source = _source(complete=[PS], partial=[RD])
    gs = source.groups[(PS, ())]
    source.groups[(PS, ())] = replace(
        gs, seeds_ok={**gs.seeds_ok, _arm(PS, "ball").label(): 4}
    )
    r = build_report(source)
    assert "seeds_ok" in r["error"]
    _assert_nothing_ranked(r)
    assert len(_groups(r)[PS]["arms"]) == len(METHODS)


def test_write_report_writes_an_inconsistent_report_then_raises(tmp_path: Path) -> None:
    md, js = tmp_path / "report.md", tmp_path / "report.json"
    write_report(
        _source(complete=[PS]), md, js, RecordingSink()
    )  # a previous good report
    source = _source_after_all_zero_round()
    source.log = source.log[1:]
    with pytest.raises(ReportInconsistencyError, match="decision log"):
        write_report(source, md, js, RecordingSink())
    written = json.loads(js.read_text())
    assert "decision log" in written["error"] and written["stops"] == STOPS_UNAVAILABLE
    assert md.read_text().splitlines()[2].startswith("**error: ")


def test_arms_stopped_before_the_final_round_are_listed_as_unranked() -> None:
    r = build_report(_source_after_all_zero_round())
    assert [
        (u["label"], u["status"], u["stop_reason"], u["rung"], u["seeds_ok"])
        for u in r["unranked"]
    ] == sorted(
        (_arm(PS, m, s).label(), "pruned", "cut_no_evidence", 0, 2)
        for m, s in _CUT_AT_RUNG0
    )
    (g,) = r["groups"]
    walk = _rows(g)["walk"]
    assert (walk["status"], walk["stop_reason"], walk["seeds_ok"], walk["iqm_auc"]) == (
        "failed",
        "failure",
        0,
        None,
    )


def test_the_arm_table_lists_every_arm_with_status_stop_reason_and_seeds() -> None:
    source = _source_after_all_zero_round()
    r = build_report(source)
    rows = {a["arm"]: a for a in r["arms"]}
    assert len(r["arms"]) == len(source.arm_states)
    assert [a["arm"] for a in r["arms"]] == sorted(rows)
    cut = rows[_arm(PS, "genetic", "rnd").label()]
    assert (cut["status"], cut["stop_reason"], cut["rung"], cut["seeds_ok"]) == (
        "pruned",
        "cut_no_evidence",
        0,
        2,
    )
    ball = rows[_arm(PS, "ball").label()]
    assert (ball["status"], ball["rung"], ball["iqm_auc"], ball["seeds_ok"]) == (
        "promoted",
        1,
        pytest.approx(0.2),
        3,
    )


# --- duplicate classes ---------------------------------------------------------------------------


def test_duplicate_classes_are_listed_per_group_as_arm_labels() -> None:
    r = build_report(_source(complete=[PS, RD], same_training=["ball", "walk"]))
    for task in (PS, RD):
        assert _groups(r)[task]["duplicates"] == [
            [_arm(task, "ball").label(), _arm(task, "walk").label()]
        ]
    text = render_markdown(r)
    assert "| class | arms |" in text
    assert f"| 1 | {_arm(PS, 'ball').label()}, {_arm(PS, 'walk').label()} |" in text


def test_a_group_with_no_duplicates_has_an_empty_list() -> None:
    assert build_report(_source(complete=[PS]))["groups"][0]["duplicates"] == []


def test_a_group_with_an_ok_run_without_a_fingerprint_shows_unknown() -> None:
    source = _source(complete=[PS], same_training=["ball", "walk"])
    (st,) = [st for st in source.arm_states if st.arm == _arm(PS, "point")]
    # RunResult refuses an ok run without a fingerprint; a stored old row could still have one.
    object.__setattr__(st.results[0], "train_fingerprint", "")
    assert build_report(source)["groups"][0]["duplicates"] == "unknown"


def test_duplicate_classes_at_earlier_cuts_come_from_the_decision_log() -> None:
    sink = RecordingSink()
    r = build_report(_source_after_all_zero_round())
    (g,) = r["groups"]
    assert g["duplicates_at_cuts"] == [{"rung": 0, "classes": [list(_CUT_CLASS)]}]
    assert build_report(_source(complete=[PS]))["groups"][0]["duplicates_at_cuts"] == []
    text = render_markdown(r)
    assert "| rung | class | arms |" in text
    assert f"| 0 | 1 | {', '.join(_CUT_CLASS)} |" in text
    for name, (columns, rows) in _tables(r).items():
        sink.log_table(name, columns, rows)
    assert sink.tables["duplicates_at_cuts"] == (
        ["group", "rung", "class", "arm"],
        [[PS, 0, 1, label] for label in _CUT_CLASS],
    )


def test_a_group_whose_runs_carry_no_fingerprint_shows_unknown() -> None:
    failed = {m: [None] * PLANNED for m in METHODS}
    r = build_report(_source(halted=[AC], seeds=failed))
    assert r["groups"][0]["duplicates"] == "unknown"
    assert "Duplicate classes: unknown" in render_markdown(r)


# --- determinism ---------------------------------------------------------------------------------


def _shuffled(source: FakeSource, seed: int) -> FakeSource:
    rng = random.Random(seed)
    states = [
        replace(st, results=rng.sample(st.results, len(st.results)))
        for st in source.arm_states
    ]
    rng.shuffle(states)
    groups = dict(rng.sample(list(source.groups.items()), len(source.groups)))
    return FakeSource(states, groups, list(source.log))


@pytest.mark.parametrize(
    "make",
    [
        lambda: _source(
            complete=[PS, RD],
            partial=[AC],
            pruned_in_final=["walk[p_task=0.5]/random"],
            seeds={"ball": [0.1, 0.5, 0.3, 0.9, 0.2], "point": [0.4, 0.4, 0.4, 0.4]},
            same_training=["ball", "walk", "point"],
        ),
        _source_after_all_zero_round,
    ],
)
def test_the_report_does_not_depend_on_arm_or_result_order(
    make: Callable[[], FakeSource],
) -> None:
    want = json.dumps(build_report(make()), allow_nan=False)
    for seed in range(3):
        assert (
            json.dumps(build_report(_shuffled(make(), seed)), allow_nan=False) == want
        )


# --- markdown and writing ------------------------------------------------------------------------


def test_markdown_shows_the_provisional_line_and_the_stop_table() -> None:
    text = render_markdown(build_report(_source(complete=[PS], partial=[RD])))
    assert (
        "**provisional: 1 of 2 groups complete**" in text
        and "| group | method | reason | n |" in text
    )


def test_markdown_states_each_arms_ok_seeds_and_flags_short_ones() -> None:
    text = render_markdown(
        build_report(
            _source(complete=[PS], seeds={"walk": [0.9, 0.9, 0.9, 0.9], "ball": []})
        )
    )
    walk, ball = _arm(PS, "walk").label(), _arm(PS, "ball").label()
    (walk_line,) = [
        line for line in text.splitlines() if line.startswith(f"| - | {walk} |")
    ]
    (ball_line,) = [
        line for line in text.splitlines() if line.startswith(f"| - | {ball} |")
    ]
    assert "| 4/5 short |" in walk_line
    assert "| 0/5 none |" in ball_line
    assert "| 1 | " + _arm(PS, "point").label() + " |" in text


def test_markdown_says_ranks_are_descriptive() -> None:
    text = render_markdown(build_report(_source(complete=[PS])))
    assert (
        "Ranks and normalised scores are descriptive; no test of differences is made at "
        "5 seeds (spec §8.3)." in text
    )


def test_the_ci_is_left_out_below_three_seeds() -> None:
    r = build_report(
        _source(complete=[PS], pruned_in_final=["walk[p_task=0.5]/random"])
    )
    rows = _rows(r["groups"][0])
    assert rows["walk"]["ci"] is None and rows["ball"]["ci"] is not None
    (line,) = [
        x
        for x in render_markdown(r).splitlines()
        if x.startswith(f"| - | {_arm(PS, 'walk').label()} |")
    ]
    assert "| 0.700 | - | 2/5 short |" in line


def test_overall_is_split_by_task_count_most_tasks_first() -> None:
    source = _source(complete=[PS, RD])
    (st,) = [st for st in source.arm_states if st.arm == _arm(RD, "walk")]
    st.results = st.results[:4]  # walk is short in RD: it counts in one task only
    gs = source.groups[(RD, ())]
    source.groups[(RD, ())] = replace(gs, seeds_ok={**gs.seeds_ok, st.arm.label(): 4})
    r = build_report(source)
    # RD's best ranked arm is now ball: ball 1.0 there, 4/6 in PS
    assert [(o["config"], o["n_tasks"]) for o in r["overall"]] == [
        ("ball[p_task=0.5]/random", 2),
        ("point/-", 2),
        ("uniform/-", 2),
        ("walk[p_task=0.5]/random", 1),
    ]
    text = render_markdown(r)
    assert "rows with different task counts are not comparable" in text
    assert (
        text.index("### In 2 tasks")
        < text.index("### In 1 task")
        < text.index("## Groups")
    )


def test_markdown_says_a_partial_group_is_not_ranked() -> None:
    text = render_markdown(build_report(_source(complete=[PS], partial=[RD])))
    assert f"### {RD} (partial: listed, not ranked)" in text
    assert f"### {PS} (complete: ranked on the final round)" in text


def test_report_writes_markdown_json_and_tables(tmp_path: Path) -> None:
    sink = RecordingSink()
    source = _source(complete=[PS], partial=[RD], same_training=["ball", "walk"])

    report = write_report(
        source,
        tmp_path / "report.md",
        tmp_path / "report.json",
        sink,
        extra={"spent_usd": 1.5},
    )

    assert json.loads((tmp_path / "report.json").read_text()) == json.loads(
        json.dumps(report)
    )
    assert (tmp_path / "report.md").read_text() == render_markdown(report)
    assert report["extra"] == {"spent_usd": 1.5}
    assert sorted(sink.tables) == [
        "arms",
        "duplicates",
        "duplicates_at_cuts",
        "overall",
        "per_task",
        "stops",
        "unranked",
    ]
    columns, rows = sink.tables["per_task"]
    assert columns[:4] == ["group", "arm", "arm_id", "state"]
    assert len(rows) == 2 * len(METHODS)
    assert sink.tables["duplicates"][1] == [
        [PS, 1, _arm(PS, "ball").label()],
        [PS, 1, _arm(PS, "walk").label()],
        [RD, 1, _arm(RD, "ball").label()],
        [RD, 1, _arm(RD, "walk").label()],
    ]
    assert sink.summaries[-1]["provisional"] == "provisional: 1 of 2 groups complete"
    assert sink.summaries[-1]["complete_groups"] == 1.0
    assert sink.closed is False  # the caller owns the sink


def test_build_report_calls_tick_for_each_arm_and_group() -> None:
    ticks: list[int] = []
    source = _source(complete=[PS], partial=[RD])

    build_report(source, tick=lambda: ticks.append(1))

    assert len(ticks) >= len(source.arm_states) + len(source.groups)


class RecordingSink:
    def __init__(self) -> None:
        self.tables: dict[str, tuple[list[str], list[list[object]]]] = {}
        self.summaries: list[dict[str, float | str]] = []
        self.closed = False

    def log(self, elapsed_s: float, data: dict[str, float]) -> None:
        del elapsed_s, data

    def log_table(
        self, name: str, columns: list[str], rows: list[list[object]]
    ) -> None:
        self.tables[name] = (columns, rows)

    def summary(self, data: dict[str, float | str]) -> None:
        self.summaries.append(data)

    def close(self) -> None:
        self.closed = True


def test_wandb_report_sink_logs_tables_in_disabled_mode(tmp_path: Path) -> None:
    sink = WandbReportSink(
        project="p", group="sweep-test", mode="disabled", config={"sweep_id": "x"}
    )
    try:
        sink.log(1.0, {"spent_usd": 0.5, "jobs_running": 2.0})
        report = write_report(
            _source(complete=[PS]), tmp_path / "r.md", tmp_path / "r.json", sink
        )
    finally:
        sink.close()

    assert report["provisional"] is None


def test_wandb_report_sink_rejects_secret_like_config_keys() -> None:
    with pytest.raises(ValueError, match=r"secret-like keys \['api_key'\]"):
        WandbReportSink(
            project="p", group="g", mode="disabled", config={"api_key": "***"}
        )


# --- a real scheduler ----------------------------------------------------------------------------

TASK_A = "acrobot_swingup_sparse"
TASK_B = "arm_sparse"
REAL_TAILS = (
    "uniform/-",
    "point/-",
    "visited[p_task=0.0]/-",
    "visited[p_task=0.2]/-",
    "visited[p_task=0.5]/-",
)
REAL_AUC = {
    f"{TASK_A}/uniform/-": 0.1,
    f"{TASK_A}/point/-": 0.3,
    f"{TASK_A}/visited[p_task=0.0]/-": 0.9,
    f"{TASK_B}/uniform/-": 0.2,
    f"{TASK_B}/point/-": 0.4,
    f"{TASK_B}/visited[p_task=0.2]/-": 0.6,
}


def _real_arm(task: str, tail: str) -> Arm:
    (match,) = [a for a in arm_space("rung0") if a.label() == f"{task}/{tail}"]
    return match


def _real_result(job: Job) -> RunResult:
    auc = REAL_AUC.get(job.arm.label(), 0.15)
    return make_result(
        hashlib.sha256(f"{job.arm.label()}@{job.step_budget}".encode()).hexdigest()[
            :16
        ],
        job.seed,
        auc=auc,
        final_success=auc,
        env_steps_train=job.step_budget,
    )


def test_a_finished_real_scheduler_gives_a_complete_report() -> None:
    arms = [_real_arm(t, tail) for t in (TASK_A, TASK_B) for tail in REAL_TAILS]
    s = Scheduler(
        arms=arms,
        config=SchedulerConfig(rung_budgets=BUDGETS, tie_seed=TIE_SEED),
        state_dir=None,
        arm_id_of=lambda arm, b: hashlib.sha256(
            f"{arm.label()}@{b}".encode()
        ).hexdigest()[:16],
    )
    for _ in range(50):
        if s.done():
            break
        for job in s.next_jobs(1000):
            s.report(_real_result(job))
    assert s.done()  # guard: the sweep finished

    r = build_report(s)

    assert r["provisional"] is None
    assert {g["state"] for g in r["groups"]} == {"complete"}
    a = _groups(r)[TASK_A]
    assert [(row["label"], row["rank"]) for row in a["arms"] if row["rank"]] == [
        (f"{TASK_A}/visited[p_task=0.0]/-", 1),
        (f"{TASK_A}/point/-", 2),
        (f"{TASK_A}/uniform/-", 3),
    ]
    assert _rows(a)["point"]["normalised"] == pytest.approx(0.25)  # (0.3 - 0.1) / 0.8
    assert {row["arm_id"] for row in a["arms"]} == {
        s.arm_id(st.arm, FINAL)
        for st in s.states()
        if group_of(st.arm) == (TASK_A, ()) and st.rung == FINAL
    }
    n_stopped = sum(st.status not in LIVE_STATUSES for st in s.states())
    assert n_stopped > 0 and sum(x["n"] for x in r["stops"]) == n_stopped
    assert not math.isnan(sum(row["iqm_normalised"] for row in r["overall"]))


# --- optimizer steps per arm (spec section 7, task 23) -------------------------------------------


def test_report_shows_optimizer_step_share_and_flags_imbalance() -> None:
    r = build_report(
        _source(
            complete=["pendulum_sparse"],
            step_share={"ball": 0.9, "walk": 0.5, "uniform": 0.6, "point": 0.6},
        )
    )
    g = r["groups"][0]
    assert g["optimizer_step_imbalance"] is True  # 0.9 / 0.5 = 1.8
    assert {a["method"]: a["optimizer_step_share"] for a in g["arms"]}[
        "ball"
    ] == pytest.approx(0.9)
    ok = build_report(
        _source(
            complete=["pendulum_sparse"],
            step_share={"ball": 0.9, "walk": 0.7, "uniform": 0.7, "point": 0.7},
        )
    )
    assert ok["groups"][0]["optimizer_step_imbalance"] is False  # 1.29


def test_the_imbalance_threshold_is_1_5_and_exclusive() -> None:
    from resetsweep.sweep import report

    assert report.OPTIMIZER_STEP_IMBALANCE == 1.5
    at = build_report(
        _source(
            complete=[PS],
            step_share={"ball": 0.9, "walk": 0.6, "uniform": 0.6, "point": 0.6},
        )
    )
    assert at["groups"][0]["optimizer_step_imbalance"] is False  # exactly 1.5
    above = build_report(
        _source(
            complete=[PS],
            step_share={"ball": 0.91, "walk": 0.6, "uniform": 0.6, "point": 0.6},
        )
    )
    assert above["groups"][0]["optimizer_step_imbalance"] is True


def test_equal_step_shares_are_not_an_imbalance() -> None:
    r = build_report(_source(complete=[PS]))  # every run takes every planned step
    g = r["groups"][0]
    assert g["optimizer_step_imbalance"] is False
    assert all(a["optimizer_step_share"] == 1.0 for a in g["arms"])


def test_step_share_is_the_mean_over_ok_seeds_with_its_seed_count() -> None:
    # walk: 3 of 5 seeds ok. The failed seeds take no steps and must not pull the mean down.
    r = build_report(
        _source(
            partial=[PS],
            seeds={"walk": [0.7, None, 0.7, None, 0.7]},
            step_share={"walk": 0.4},
        )
    )
    (walk,) = [a for a in r["groups"][0]["arms"] if a["method"] == "walk"]
    assert walk["optimizer_step_share"] == pytest.approx(0.4)
    assert walk["optimizer_step_seeds"] == 3 == walk["seeds_ok"]


def test_step_share_is_none_without_an_ok_seed() -> None:
    r = build_report(_source(partial=[PS], seeds={"walk": [None] * PLANNED}))
    (walk,) = [a for a in r["groups"][0]["arms"] if a["method"] == "walk"]
    assert walk["optimizer_step_share"] is None and walk["optimizer_step_seeds"] == 0


def test_the_imbalance_is_over_ranked_arms_only() -> None:
    # walk is pruned in the final round: it is not ranked, so its share does not count.
    r = build_report(
        _source(
            complete=[PS],
            pruned_in_final=["walk[p_task=0.5]/random"],
            step_share={"walk": 0.1},
        )
    )
    g = r["groups"][0]
    assert {a["method"]: a["rank"] is None for a in g["arms"]}["walk"]  # guard
    assert g["optimizer_step_imbalance"] is False


def test_the_markdown_states_the_step_share_and_the_imbalance_in_words() -> None:
    flagged = render_markdown(
        build_report(
            _source(
                complete=[PS],
                step_share={"ball": 0.9, "walk": 0.5, "uniform": 0.6, "point": 0.6},
            )
        )
    )
    assert "optimizer step share" in flagged
    assert "Optimizer steps are imbalanced" in flagged and "1.80" in flagged
    assert "| 0.900 |" in flagged
    even = render_markdown(build_report(_source(complete=[PS])))
    assert "Optimizer steps are imbalanced" not in even
    assert "Optimizer steps are balanced" in even


def test_the_ranking_does_not_read_the_step_share() -> None:
    base = build_report(_source(complete=[PS]))
    skewed = build_report(_source(complete=[PS], step_share={"ball": 0.2, "walk": 0.9}))

    def ranks(rep: dict[str, Any]) -> list[tuple[str, object, object]]:
        return [
            (a["label"], a["rank"], a["normalised"]) for a in rep["groups"][0]["arms"]
        ]

    assert ranks(base) == ranks(skewed)


def test_an_error_report_makes_no_imbalance_statement() -> None:
    # Shares 1.0 and 0.5 would be flagged (2.0 > 1.5), but a seed mismatch is an error: the
    # report ranks nothing, so it states no imbalance either way.
    source = _source(complete=[PS], step_share={"walk": 0.5})
    gs = source.groups[(PS, ())]
    source.groups[(PS, ())] = replace(
        gs, seeds_ok={**gs.seeds_ok, _arm(PS, "ball").label(): 4}
    )
    r = build_report(source)
    assert "seeds_ok" in r["error"]  # guard: the error report
    g = r["groups"][0]
    assert g["optimizer_step_imbalance"] is False
    assert g["optimizer_step_ratio"] is None
    md = render_markdown(r)
    assert "Optimizer steps are imbalanced" not in md
    assert "Optimizer steps are balanced" not in md
    assert "Optimizer step balance: not checked" in md
