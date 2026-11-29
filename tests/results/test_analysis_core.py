"""Core analysis: per-round arm rows, leaderboards with verdicts, and the report cross-check.

Records are hand-built. The cross-check (spec 8.2) is tested on hand-built format-2 reports
(`_report`) and leaderboard rows (`_board`), and once end to end on a report that
`sweep.report.build_report` builds from a fake source. Two format-1 reports, which
`build_report` wrote before task 9 and are frozen in `fixtures/pre_task9_report_round{0,2}.json`,
pin the "not comparable" answer.
"""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from result_factory import make_result

from resetsweep.results.analysis import (
    arm_rounds,
    cross_check,
    duplicate_training,
    leaderboards,
)
from resetsweep.results.records import RunKind, RunRecord, Status
from resetsweep.sweep.arms import Arm, group_label
from resetsweep.sweep.decisions import Decision, Kind, ReasonClass, StopReason
from resetsweep.sweep.report import build_report
from resetsweep.sweep.scheduler import (
    LIVE_STATUSES,
    ArmState,
    GroupKey,
    GroupState,
    group_of,
)
from resetsweep.sweep.stats import bootstrap_ci
from resetsweep.train import RunResult

UNIFORM = "uniform/-"
ONE_SEED = "1 seed — no verdict"
TOO_FEW = "fewer than 3 seeds — no verdict"


def _run(
    config: str = UNIFORM,
    *,
    group: str = "maze",
    round: int = 2,
    seed: int = 0,
    auc: float = 0.5,
    status: Status = "ok",
    kind: RunKind = "sweep",
    arm_id: str | None = None,
    final: float | None = None,
    reached: float | None = None,
    steps: float | None = None,
    ever: float | None = None,
) -> RunRecord:
    """One run of arm `group/config`. A run that is not ok has no AUC, as in the W&B export."""
    label = f"{group}/{config}"
    method, score = config.split("/")
    ok = status == "ok"
    if final is None:
        final = auc
    if reached is None:
        reached = float(auc > 0)
    return RunRecord(
        wandb_id=f"{label}@r{round}s{seed}",
        name=label,
        state="running" if status == "running" else "finished",
        created_at="2026-11-26T00:00:00Z",
        kind=kind,
        task=group.split("[")[0],
        task_kw="{}",
        method=method.split("[")[0],
        method_kw="{}",
        score=None if score == "-" else score.split("[")[0],
        score_kw="{}",
        group_label=group,
        config_label=config,
        arm_label=label,
        arm_id=arm_id if arm_id is not None else f"{label}@r{round}",
        seed=seed,
        base_seed=seed % 1000,
        attempt=seed // 1000,
        step_budget=3**round,
        round=round if kind == "sweep" else None,
        status=status,
        status_source="inferred",
        auc=auc if ok else None,
        final_success=final if ok else None,
        reached_reward=reached if ok else None,
        steps_to_first_reward=steps if ok else None,
        ever_succeeded_share=ever if ok else None,
        env_steps_total=None,
        env_steps_train=None,
        env_steps_walk=None,
        env_steps_screen=None,
        env_steps_scout=None,
        wall_s=None,
        steps_per_s=None,
        arm_id_verified=True,
        auc_verified=None,
        config_json="{}",
        summary_json="{}",
    )


def _seeds(
    config: str, aucs: Sequence[float], *, group: str = "maze", round: int = 2
) -> list[RunRecord]:
    """One ok run per AUC, seeds 0, 1, 2, ..."""
    return [
        _run(config, group=group, round=round, seed=s, auc=a)
        for s, a in enumerate(aucs)
    ]


def _board(
    runs: Sequence[RunRecord],
    *,
    round: int = 2,
    arm_status: Mapping[str, tuple[str, int]] | None = None,
) -> dict[str, dict[str, Any]]:
    rows = leaderboards(
        arm_rounds(runs, arm_status),
        round=round,
        statuses_authoritative=arm_status is not None,
    )
    return {r["arm"]: r for r in rows}


def _arm_row(rows: Sequence[dict[str, Any]], arm: str, round: int) -> dict[str, Any]:
    (row,) = [r for r in rows if r["arm"] == arm and r["round"] == round]
    return row


# --- arm_rounds -------------------------------------------------------------------------------


def test_rounds_never_mix():
    runs = [
        _run("visited/-", round=0, seed=0, auc=0.1),
        *_seeds("visited/-", [0.4, 0.6, 0.8], round=1),
    ]
    rows = arm_rounds(runs, None)
    assert [(r["arm"], r["round"]) for r in rows] == [
        ("maze/visited/-", 0),
        ("maze/visited/-", 1),
    ]
    r0, r1 = rows
    assert r0["aucs_ok"] == [0.1]
    assert r0["iqm_auc"] == pytest.approx(0.1)
    assert r0["wandb_ids"] == ["maze/visited/-@r0s0"]
    assert r1["aucs_ok"] == [0.4, 0.6, 0.8]
    assert r1["iqm_auc"] == pytest.approx(0.6)  # 3 seeds: IQM == mean
    assert r0["max_round_reached"] == r1["max_round_reached"] == 1
    assert r0["status"] == "inferred:advanced"
    assert r1["status"] == "inferred:ended_here"
    assert r0["state_rung"] is None


def test_arm_round_row_carries_the_arm_identity():
    (row,) = arm_rounds([_run("walk[p_task=0.5]/rnd", group="maze[lanes=5]")], None)
    assert row["group"] == "maze[lanes=5]"
    assert row["config"] == "walk[p_task=0.5]/rnd"
    assert row["arm"] == "maze[lanes=5]/walk[p_task=0.5]/rnd"
    assert (row["method"], row["score"]) == ("walk", "rnd")
    assert (row["method_kw"], row["score_kw"]) == ("{}", "{}")


def test_not_ok_seed_counted_in_total():
    runs = [
        _run(seed=0, auc=0.2),
        _run(seed=1, status="not_ok"),
        _run(seed=2, auc=0.4),
    ]
    (row,) = arm_rounds(runs, None)
    assert row["seeds_total"] == 3
    assert row["seeds_ok"] == 2
    assert row["seeds_not_ok"] == 1
    assert row["seeds_running"] == 0
    assert row["seeds"] == [0, 1, 2]
    assert row["ok_seeds"] == [0, 2]
    assert row["aucs_ok"] == [0.2, 0.4]
    assert len(row["wandb_ids"]) == 3


def test_running_seed_counted_but_in_no_statistic():
    runs = [
        _run(seed=0, auc=0.2),
        _run(seed=1, auc=0.4),
        _run(seed=2, status="running"),
    ]
    (row,) = arm_rounds(runs, None)
    assert row["seeds_total"] == 3
    assert row["seeds_ok"] == 2
    assert row["seeds_running"] == 1
    assert row["aucs_ok"] == [0.2, 0.4]
    assert row["iqm_auc"] == pytest.approx(0.3)


def test_arm_with_no_ok_seed_has_a_row_without_statistics():
    (row,) = arm_rounds([_run(seed=0, status="not_ok")], None)
    assert row["seeds_total"] == 1
    assert row["seeds_ok"] == 0
    assert row["aucs_ok"] == []
    assert row["iqm_auc"] is None
    assert row["ci_low"] is None
    assert row["reached_share"] is None
    assert row["zero_final_share"] is None


def test_tuning_runs_never_enter_the_table():
    runs = [_run(seed=0, auc=0.2), _run(seed=1, auc=0.9, kind="tuning")]
    (row,) = arm_rounds(runs, None)
    assert row["seeds_total"] == 1
    assert row["aucs_ok"] == [0.2]


def test_per_arm_shares_final_success_and_ci():
    runs = [
        _run(seed=0, auc=0.0, final=0.0, reached=0.0),
        _run(seed=1, auc=0.2, final=0.0, reached=1.0),
        _run(seed=2, auc=0.4, final=0.5, reached=1.0),
        _run(seed=3, auc=0.6, final=1.0, reached=1.0),
    ]
    (row,) = arm_rounds(runs, None)
    assert row["finals_ok"] == [0.0, 0.0, 0.5, 1.0]
    assert row["iqm_auc"] == pytest.approx(0.3)  # middle two of four
    assert row["iqm_final_success"] == pytest.approx(0.25)
    assert row["reached_share"] == pytest.approx(0.75)
    assert row["zero_final_share"] == pytest.approx(0.5)
    low, high = bootstrap_ci(np.array([0.0, 0.2, 0.4, 0.6]), seed=0)
    assert (row["ci_low"], row["ci_high"]) == (low, high)
    assert low < row["iqm_auc"] < high


def test_single_ok_seed_has_no_ci():
    (row,) = arm_rounds([_run(seed=0, auc=0.3)], None)
    assert row["iqm_auc"] == pytest.approx(0.3)
    assert row["ci_low"] is None
    assert row["ci_high"] is None


def test_status_comes_from_the_state_through_any_arm_id():
    runs = [
        _run("visited/-", round=0, arm_id="a0"),
        _run("visited/-", round=1, arm_id="a1"),
    ]
    rows = arm_rounds(runs, {"a0": ("pruned", 1), "a1": ("pruned", 1), "zz": ("x", 0)})
    assert [r["status"] for r in rows] == ["pruned", "pruned"]
    assert [r["state_rung"] for r in rows] == [1, 1]


def test_status_found_through_another_rounds_arm_id():
    # The state lists a0 only; the round-1 run's id is newer than the state copy.
    runs = [
        _run("visited/-", round=0, arm_id="a0"),
        _run("visited/-", round=1, arm_id="a1"),
    ]
    rows = arm_rounds(runs, {"a0": ("active", 1)})
    assert [r["status"] for r in rows] == ["active", "active"]


def test_disagreeing_arm_ids_raise():
    runs = [
        _run("visited/-", round=0, arm_id="a0"),
        _run("visited/-", round=1, arm_id="a1"),
    ]
    with pytest.raises(ValueError, match="disagree"):
        arm_rounds(runs, {"a0": ("pruned", 0), "a1": ("active", 1)})


def test_arm_unknown_to_the_state_raises():
    with pytest.raises(ValueError, match="no status in the state"):
        arm_rounds([_run(arm_id="a0")], {"other": ("active", 0)})


def test_ok_run_without_auc_raises():
    import dataclasses

    broken = dataclasses.replace(_run(seed=0), auc=None)
    with pytest.raises(ValueError, match="ok but has no auc"):
        arm_rounds([broken], None)


def test_two_ok_runs_of_one_seed_use_the_later_one_and_count_a_duplicate(
    caplog: pytest.LogCaptureFixture,
):
    """A relaunch can run an (arm_id, seed) twice. The latest-created ok run is the one in
    the statistics; the other is counted, never silently dropped."""
    import dataclasses
    import logging

    first = _run(seed=0, auc=0.2)
    later = dataclasses.replace(
        _run(seed=0, auc=0.8), wandb_id="relaunched", created_at="2026-11-27T00:00:00Z"
    )
    for runs in (
        [first, later, _run(seed=1, auc=0.4)],
        [later, _run(seed=1, auc=0.4), first],
    ):
        with caplog.at_level(logging.WARNING):
            (row,) = arm_rounds(runs, None)
        assert row["duplicate_runs"] == 1
        assert row["duplicate_wandb_ids"] == [first.wandb_id]
        assert (row["seeds"], row["seeds_total"], row["seeds_ok"]) == ([0, 1], 2, 2)
        assert row["aucs_ok"] == [0.8, 0.4]
        assert row["wandb_ids"] == ["relaunched", _run(seed=1).wandb_id]
        assert "1 duplicate run" in caplog.text and first.wandb_id in caplog.text
    (plain,) = arm_rounds([first, _run(seed=1)], None)
    assert (plain["duplicate_runs"], plain["duplicate_wandb_ids"]) == (0, [])


def test_a_later_failed_duplicate_does_not_replace_an_ok_run():
    import dataclasses

    ok = _run(seed=0, auc=0.3)
    failed = dataclasses.replace(
        _run(seed=0, status="not_ok"),
        wandb_id="crashed-later",
        created_at="2026-11-28T00:00:00Z",
    )
    (row,) = arm_rounds([ok, failed], None)
    assert (row["seeds_ok"], row["seeds_not_ok"], row["duplicate_runs"]) == (1, 0, 1)
    assert row["aucs_ok"] == [0.3]
    # With no ok run of the seed, the latest run stands for it.
    older = dataclasses.replace(
        failed, wandb_id="crashed-first", created_at="2026-11-25T00:00:00Z"
    )
    (row,) = arm_rounds([older, failed], None)
    assert (row["seeds_not_ok"], row["wandb_ids"]) == (1, ["crashed-later"])


def test_one_seed_under_two_arm_ids_at_a_round_still_raises():
    import dataclasses

    twin = dataclasses.replace(_run(seed=0), wandb_id="twin", arm_id="another-arm-id")
    with pytest.raises(ValueError, match="more than one arm id"):
        arm_rounds([_run(seed=0), twin], None)


# --- leaderboards: membership, k, order ---------------------------------------------------------


def test_first_k_ok_prefers_base_seeds_over_retries():
    # Review Focus 4. Seed 1 failed and was retried as seed 1001; uniform sets k = 2.
    runs = [
        _run("visited/-", seed=1001, auc=0.9),
        _run("visited/-", seed=2, auc=0.4),
        _run("visited/-", seed=1, status="not_ok"),
        _run("visited/-", seed=0, auc=0.2),
        *_seeds(UNIFORM, [0.1, 0.3]),
    ]
    row = _board(runs)["maze/visited/-"]
    assert row["k"] == 2
    assert row["aucs_k"] == [0.2, 0.4]  # seeds 0 and 2, not the retry
    assert row["iqm_k"] == pytest.approx(0.3)
    assert row["seeds_total"] == 4
    assert row["seeds_ok"] == 3
    arm_row = _arm_row(arm_rounds(runs, None), "maze/visited/-", 2)
    assert arm_row["ok_seeds"] == [0, 2, 1001]
    assert arm_row["aucs_ok"] == [0.2, 0.4, 0.9]
    assert arm_row["seeds_total"] == 4


def test_leaderboard_uses_only_the_requested_round():
    runs = [
        *_seeds(UNIFORM, [0.9, 0.9, 0.9], round=1),
        *_seeds(UNIFORM, [0.1, 0.1, 0.1, 0.1, 0.1], round=2),
        *_seeds("visited/-", [0.2, 0.2, 0.2], round=1),
    ]
    final = _board(runs, round=2)
    assert list(final) == ["maze/uniform/-"]
    assert final["maze/uniform/-"]["aucs_k"] == [0.1] * 5
    assert final["maze/uniform/-"]["round"] == 2
    second = _board(runs, round=1)
    assert second["maze/uniform/-"]["aucs_k"] == [0.9] * 3
    assert second["maze/visited/-"]["k"] == 3


def test_arm_without_an_ok_seed_is_not_a_member_and_does_not_set_k():
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2, 0.3]),
        *_seeds("visited/-", [0.4, 0.5, 0.6]),
        _run("walk/rnd", seed=0, status="not_ok"),
        _run("ball/rnd", seed=0, status="running"),
    ]
    board = _board(runs)
    assert set(board) == {"maze/uniform/-", "maze/visited/-"}
    assert board["maze/visited/-"]["k"] == 3


def test_rows_ordered_by_group_then_iqm_then_label():
    runs = [
        *_seeds("walk/rnd", [0.5, 0.5]),
        *_seeds("ball/rnd", [0.5, 0.5]),
        *_seeds(UNIFORM, [0.2, 0.2]),
        *_seeds("visited/-", [0.8, 0.8]),
        *_seeds(UNIFORM, [0.3, 0.3], group="arm_sparse"),
    ]
    rows = leaderboards(arm_rounds(runs, None), round=2, statuses_authoritative=False)
    assert [(r["arm"], r["rank"]) for r in rows] == [
        ("arm_sparse/uniform/-", 1),
        ("maze/visited/-", 1),
        ("maze/ball/rnd", 2),
        ("maze/walk/rnd", 3),
        ("maze/uniform/-", 4),
    ]


def test_pruned_arm_excluded_when_statuses_authoritative():
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2, 0.3]),
        *_seeds("visited/-", [0.4, 0.5, 0.6]),
        _run("walk/rnd", seed=0, auc=0.99),  # pruned after one final-round seed
    ]
    status = {
        "maze/uniform/-@r2": ("final", 2),
        "maze/visited/-@r2": ("final", 2),
        "maze/walk/rnd@r2": ("pruned", 2),
    }
    board = _board(runs, arm_status=status)
    assert set(board) == {"maze/uniform/-", "maze/visited/-"}
    assert (
        board["maze/visited/-"]["k"] == 3
    )  # the pruned arm's single seed does not set k
    assert board["maze/visited/-"]["normalised"] == pytest.approx(1.0)
    assert board["maze/visited/-"]["statuses"] == "authoritative"
    assert board["maze/visited/-"]["status"] == "final"


def test_without_the_state_every_arm_with_an_ok_seed_is_a_member():
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2, 0.3]),
        *_seeds("visited/-", [0.4, 0.5, 0.6]),
        _run("walk/rnd", seed=0, auc=0.99),
    ]
    board = _board(runs)
    assert set(board) == {"maze/uniform/-", "maze/visited/-", "maze/walk/rnd"}
    assert {r["k"] for r in board.values()} == {1}
    assert {r["statuses"] for r in board.values()} == {"inferred"}
    assert board["maze/walk/rnd"]["status"] == "inferred:ended_here"


def test_statuses_flag_must_match_the_rows():
    inferred = arm_rounds(_seeds(UNIFORM, [0.1]), None)
    with pytest.raises(ValueError, match="statuses_authoritative"):
        leaderboards(inferred, round=2, statuses_authoritative=True)
    stated = arm_rounds(_seeds(UNIFORM, [0.1]), {"maze/uniform/-@r2": ("final", 2)})
    with pytest.raises(ValueError, match="statuses_authoritative"):
        leaderboards(stated, round=2, statuses_authoritative=False)


def test_unknown_round_raises():
    with pytest.raises(ValueError, match="round"):
        leaderboards([], round=3, statuses_authoritative=False)


# --- leaderboards: normalisation and group flags -------------------------------------------------


def test_normalised_uniform_zero_best_one():
    runs = [
        *_seeds(UNIFORM, [0.2, 0.2, 0.2]),
        *_seeds("visited/-", [0.6, 0.6, 0.6]),
        *_seeds("walk/rnd", [0.4, 0.4, 0.4]),
        *_seeds("ball/rnd", [0.1, 0.1, 0.1]),
    ]
    board = _board(runs)
    assert board["maze/uniform/-"]["normalised"] == 0.0
    assert board["maze/visited/-"]["normalised"] == 1.0
    assert board["maze/walk/rnd"]["normalised"] == pytest.approx(0.5)
    assert board["maze/ball/rnd"]["normalised"] == pytest.approx(-0.25)
    assert board["maze/walk/rnd"]["raw_diff_vs_uniform"] == pytest.approx(0.2)
    assert board["maze/ball/rnd"]["raw_diff_vs_uniform"] == pytest.approx(-0.1)
    assert {tuple(r["group_flags"]) for r in board.values()} == {()}


def test_group_without_uniform_is_anchorless_no_normalised():
    # Review Focus 3.
    runs = [
        *_seeds("visited/-", [0.6, 0.6, 0.6]),
        *_seeds("walk/rnd", [0.4, 0.4, 0.4]),
    ]
    board = _board(runs)
    assert [r["arm"] for r in board.values()] == ["maze/visited/-", "maze/walk/rnd"]
    for row in board.values():
        assert row["group_flags"] == ["anchorless"]
        assert row["normalised"] is None
        assert row["raw_diff_vs_uniform"] is None
        assert row["p_perm"] is None
        assert row["p_bh"] is None
        assert row["prob_improvement"] is None
        assert row["verdict"] is None
        assert row["iqm_k"] is not None


def test_uniform_without_an_ok_seed_leaves_the_group_anchorless():
    runs = [
        _run(UNIFORM, seed=0, status="not_ok"),
        *_seeds("visited/-", [0.6, 0.6, 0.6]),
    ]
    board = _board(runs)
    assert board["maze/visited/-"]["group_flags"] == ["anchorless"]


def test_group_where_best_equals_uniform_is_unscaled_no_nan():
    # Review Focus 3. Uniform is the best arm, so there is nothing to scale by.
    runs = [
        *_seeds(UNIFORM, [0.5, 0.5, 0.5]),
        *_seeds("visited/-", [0.5, 0.5, 0.5]),
        *_seeds("walk/rnd", [0.2, 0.2, 0.2]),
    ]
    board = _board(runs)
    for row in board.values():
        assert row["group_flags"] == ["unscaled"]
        assert row["normalised"] is None
        for value in row.values():
            assert not (isinstance(value, float) and math.isnan(value))
    # The comparison with uniform does not need a scale.
    assert board["maze/walk/rnd"]["raw_diff_vs_uniform"] == pytest.approx(-0.3)
    assert board["maze/walk/rnd"]["p_perm"] == pytest.approx(2 / 20)
    assert board["maze/visited/-"]["p_perm"] == 1.0


def test_k_one_gives_no_verdict_and_no_ci():
    # Review Focus 5.
    runs = [
        *_seeds(UNIFORM, [0.2]),
        *_seeds("visited/-", [0.6, 0.7, 0.8, 0.9, 1.0]),
    ]
    board = _board(runs)
    row = board["maze/visited/-"]
    assert row["k"] == 1
    assert row["aucs_k"] == [0.6]
    assert row["verdict"] == ONE_SEED
    assert row["p_perm"] is None
    assert row["p_bh"] is None
    assert row["ci_low"] is None
    assert row["ci_high"] is None
    assert row["group_flags"] == ["insufficient_seeds"]
    assert row["raw_diff_vs_uniform"] == pytest.approx(0.4)
    assert row["normalised"] == 1.0
    assert board["maze/uniform/-"]["ci_low"] is None
    assert board["maze/uniform/-"]["verdict"] is None  # the control has no verdict


def test_ci_is_the_bootstrap_of_the_k_values_used():
    runs = [
        *_seeds(UNIFORM, [0.1, 0.3]),
        *_seeds("visited/-", [0.2, 0.4, 0.9]),
    ]
    row = _board(runs)["maze/visited/-"]
    assert (row["ci_low"], row["ci_high"]) == bootstrap_ci(np.array([0.2, 0.4]), seed=0)


# --- leaderboards: verdicts ----------------------------------------------------------------------


def test_complete_separation_5v5_single_arm_family_is_better():
    runs = [
        *_seeds(UNIFORM, [0.0, 0.1, 0.1, 0.2, 0.1]),
        *_seeds("visited/-", [0.5, 0.6, 0.7, 0.8, 0.9]),
    ]
    row = _board(runs)["maze/visited/-"]
    assert row["p_perm"] == pytest.approx(2 / 252)
    assert row["p_bh"] == pytest.approx(2 / 252)  # a family of one
    assert row["prob_improvement"] == 1.0
    assert row["verdict"] == "better"
    assert row["evidence"] == "claim"
    assert row["mean_diff_vs_uniform"] == pytest.approx(0.6)


def test_complete_separation_below_uniform_is_worse():
    runs = [
        *_seeds(UNIFORM, [0.5, 0.6, 0.7, 0.8, 0.9]),
        *_seeds("visited/-", [0.0, 0.1, 0.1, 0.2, 0.1]),
    ]
    row = _board(runs)["maze/visited/-"]
    assert row["p_bh"] == pytest.approx(2 / 252)
    assert row["prob_improvement"] == 0.0
    assert row["verdict"] == "worse"


def test_overlapping_samples_are_no_clear_difference():
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2, 0.3, 0.4, 0.5]),
        *_seeds("visited/-", [0.2, 0.3, 0.4, 0.5, 0.6]),
    ]
    row = _board(runs)["maze/visited/-"]
    assert row["p_bh"] > 0.10
    assert row["verdict"] == "no clear difference"


def test_bh_threshold_is_inclusive_at_q():
    # 3 v 3 complete separation: p = 2/20 = 0.10 exactly, a family of one -> rejected at q = 0.10.
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2, 0.3]),
        *_seeds("visited/-", [0.7, 0.8, 0.9]),
    ]
    row = _board(runs)["maze/visited/-"]
    assert row["p_bh"] == pytest.approx(0.10)
    assert row["verdict"] == "better"


def test_three_fully_separated_arms_on_three_seeds_are_all_better():
    # Each p is exactly 2/20 = 0.1 = q; a family of three must reject like one of two or four.
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2, 0.3]),
        *_seeds("visited/-", [0.7, 0.8, 0.9]),
        *_seeds("walk/rnd", [0.6, 0.7, 0.8]),
        *_seeds("ball/rnd", [0.5, 0.6, 0.7]),
    ]
    board = _board(runs)
    for arm in ("maze/visited/-", "maze/walk/rnd", "maze/ball/rnd"):
        assert board[arm]["p_perm"] == pytest.approx(0.1)
        assert board[arm]["p_bh"] == pytest.approx(0.1)
        assert board[arm]["verdict"] == "better", arm


def test_bh_family_is_per_group():
    separated = [0.5, 0.6, 0.7, 0.8, 0.9]
    low = [0.0, 0.1, 0.1, 0.2, 0.1]
    group_a = [*_seeds(UNIFORM, low), *_seeds("visited/-", separated)]
    alone = _board(group_a)["maze/visited/-"]
    # Group B has many arms that do not differ from its uniform; they must not dilute group A.
    group_b = [
        *_seeds(UNIFORM, low, group="arm_sparse"),
        *(
            run
            for config in ("visited/-", "walk/rnd", "ball/rnd", "genetic/rnd")
            for run in _seeds(config, low, group="arm_sparse")
        ),
    ]
    both = _board([*group_a, *group_b])
    assert both["maze/visited/-"]["p_perm"] == alone["p_perm"]
    assert both["maze/visited/-"]["p_bh"] == alone["p_bh"] == pytest.approx(2 / 252)
    assert both["maze/visited/-"]["verdict"] == "better"


def test_bh_family_is_every_arm_of_the_group_against_uniform():
    # Inside one group the family does grow: 2 arms -> the separated arm's p doubles.
    runs = [
        *_seeds(UNIFORM, [0.0, 0.1, 0.1, 0.2, 0.1]),
        *_seeds("visited/-", [0.5, 0.6, 0.7, 0.8, 0.9]),
        *_seeds("buffer_scored/inverted[inner=rnd]", [0.0, 0.1, 0.1, 0.2, 0.1]),
    ]
    board = _board(runs)
    assert board["maze/visited/-"]["p_perm"] == pytest.approx(2 / 252)
    assert board["maze/visited/-"]["p_bh"] == pytest.approx(4 / 252)
    assert board["maze/buffer_scored/inverted[inner=rnd]"]["p_bh"] == 1.0
    assert "p_perm" in board["maze/uniform/-"]
    assert board["maze/uniform/-"]["p_perm"] is None  # uniform is not in its own family


def test_all_zero_both_sides_is_no_signal():
    runs = [
        *_seeds(UNIFORM, [0.0] * 5),
        *_seeds("visited/-", [0.0] * 5),
        *_seeds("walk/rnd", [0.5, 0.6, 0.7, 0.8, 0.9]),
    ]
    board = _board(runs)
    row = board["maze/visited/-"]
    assert row["verdict"] == "no signal"
    assert row["p_perm"] == 1.0  # shown, but no test was performed
    assert row["p_bh"] is None  # so it is not in the BH family
    assert row["prob_improvement"] == 0.5
    assert board["maze/walk/rnd"]["p_bh"] == pytest.approx(2 / 252)
    assert board["maze/walk/rnd"]["verdict"] == "better"


def test_no_signal_arms_do_not_enlarge_the_bh_family():
    uniform = _seeds(UNIFORM, [0.0] * 5)
    separated = _seeds("walk/rnd", [0.5, 0.6, 0.7, 0.8, 0.9])
    alone = _board([*uniform, *separated])["maze/walk/rnd"]
    crowded = _board(
        [
            *uniform,
            *separated,
            *_seeds("visited/-", [0.0] * 5),
            *_seeds("ball/rnd", [0.0] * 5),
        ]
    )
    assert crowded["maze/walk/rnd"]["p_bh"] == alone["p_bh"] == pytest.approx(2 / 252)
    for arm in ("maze/visited/-", "maze/ball/rnd"):
        assert crowded[arm]["verdict"] == "no signal"
        assert crowded[arm]["p_perm"] == 1.0
        assert crowded[arm]["p_bh"] is None


def test_zero_arm_against_nonzero_uniform_is_not_no_signal():
    runs = [
        *_seeds(UNIFORM, [0.5, 0.6, 0.7, 0.8, 0.9]),
        *_seeds("visited/-", [0.0] * 5),
    ]
    assert _board(runs)["maze/visited/-"]["verdict"] == "worse"


def test_round_one_with_three_seeds_is_suggestive():
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2, 0.3], round=1),
        *_seeds("visited/-", [0.7, 0.8, 0.9], round=1),
    ]
    row = _board(runs, round=1)["maze/visited/-"]
    assert row["evidence"] == "suggestive"
    assert row["p_perm"] == pytest.approx(2 / 20)
    assert row["verdict"] == "better"


def test_round_one_with_two_seeds_gets_no_verdict():
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2], round=1),
        *_seeds("visited/-", [0.7, 0.8, 0.9], round=1),
    ]
    row = _board(runs, round=1)["maze/visited/-"]
    assert row["k"] == 2
    assert row["verdict"] == TOO_FEW
    assert row["p_perm"] is None
    assert row["p_bh"] is None
    assert row["evidence"] == "suggestive"
    assert row["ci_low"] is not None  # k >= 2 still gets an interval


def test_final_round_with_two_seeds_gets_no_verdict_and_no_bh_entry():
    # Ruling A: 2 v 2 has smallest exact p = 2/6 > 0.10, so it can never reject; it is not tested.
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2]),
        *_seeds("visited/-", [0.7, 0.8]),
        *_seeds("walk/rnd", [0.3, 0.4, 0.5]),
    ]
    board = _board(runs)
    for arm in ("maze/visited/-", "maze/walk/rnd"):
        row = board[arm]
        assert row["k"] == 2
        assert row["verdict"] == TOO_FEW
        assert row["p_perm"] is None
        assert row["p_bh"] is None
        assert row["evidence"] == "claim"
    assert board["maze/visited/-"]["prob_improvement"] == 1.0  # still described
    assert board["maze/visited/-"]["mean_diff_vs_uniform"] == pytest.approx(0.6)


# --- leaderboards: rounds 0 and 1 (ruling B: per-arm seeds, pairwise k, any status) ---------------


def test_early_round_arm_pruned_after_one_seed_does_not_lower_another_arms_k():
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2, 0.3], round=1),
        *_seeds("visited/-", [0.7, 0.8, 0.9], round=1),
        *_seeds("walk/rnd", [0.5], round=1),  # pruned after one seed
    ]
    board = _board(runs, round=1)
    full, short, uniform = (
        board["maze/visited/-"],
        board["maze/walk/rnd"],
        board["maze/uniform/-"],
    )
    assert full["k"] == 3
    assert full["aucs_k"] == [0.7, 0.8, 0.9]
    assert full["uniform_aucs_k"] == [0.1, 0.2, 0.3]
    assert full["p_perm"] == pytest.approx(2 / 20)
    assert full["p_bh"] == pytest.approx(
        2 / 20
    )  # the one-seed arm is not in the family
    assert full["verdict"] == "better"
    assert short["k"] == 1
    assert short["aucs_k"] == [0.5]
    assert short["uniform_aucs_k"] == [0.1]
    assert short["verdict"] == ONE_SEED
    assert short["p_perm"] is None
    assert short["p_bh"] is None
    assert uniform["k"] == 3
    assert uniform["iqm_k"] == pytest.approx(0.2)
    assert uniform["ci_low"] is not None
    assert short["ci_low"] is None
    assert full["group_flags"] == []


def test_early_round_iqm_and_ci_use_the_arms_own_ok_seeds():
    # Uniform has two ok seeds, the arm three: the arm's IQM and CI use all three of its own;
    # the comparison uses the first two of each side.
    runs = [
        *_seeds(UNIFORM, [0.1, 0.3], round=1),
        *_seeds("visited/-", [0.2, 0.4, 0.9], round=1),
    ]
    row = _board(runs, round=1)["maze/visited/-"]
    assert row["n_iqm"] == 3
    assert row["aucs_iqm"] == [0.2, 0.4, 0.9]
    assert row["iqm_k"] == pytest.approx(0.5)
    assert (row["ci_low"], row["ci_high"]) == bootstrap_ci(
        np.array([0.2, 0.4, 0.9]), seed=0
    )
    assert row["k"] == 2
    assert row["aucs_k"] == [0.2, 0.4]
    assert row["seeds_used"] == [0, 1]
    assert row["uniform_aucs_k"] == [0.1, 0.3]
    assert row["mean_diff_vs_uniform"] == pytest.approx(0.1)
    assert row["raw_diff_vs_uniform"] == pytest.approx(0.3)  # IQM 0.5 - IQM 0.2
    assert row["verdict"] == TOO_FEW
    assert row["normalised"] == 1.0


def test_early_round_pairwise_k_is_limited_by_the_arm():
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2, 0.3], round=1),
        *_seeds("visited/-", [0.7, 0.8], round=1),
    ]
    row = _board(runs, round=1)["maze/visited/-"]
    assert row["k"] == 2
    assert row["uniform_aucs_k"] == [0.1, 0.2]
    assert row["verdict"] == TOO_FEW


def test_early_round_lists_an_arm_pruned_later_with_its_status():
    def arm(config: str, aucs: Sequence[float], r2: Sequence[float]) -> list[RunRecord]:
        return [
            _run(config, round=0, auc=0.1),
            *_seeds(config, aucs, round=1),
            *_seeds(config, r2, round=2),
        ]

    runs = [
        *arm(UNIFORM, [0.1, 0.2, 0.3], [0.2] * 5),
        *arm("visited/-", [0.7, 0.8, 0.9], [0.9]),  # pruned in the final round
        *arm("walk/rnd", [0.0, 0.0, 0.1], []),  # pruned at round 1
        *arm("ball/rnd", [0.4, 0.5, 0.6], [0.6] * 5),
    ]
    status = {
        **{f"maze/uniform/-@r{r}": ("final", 2) for r in range(3)},
        **{f"maze/visited/-@r{r}": ("pruned", 2) for r in range(3)},
        **{f"maze/walk/rnd@r{r}": ("pruned", 1) for r in range(2)},
        **{f"maze/ball/rnd@r{r}": ("final", 2) for r in range(3)},
    }
    for round in (0, 1):
        board = _board(runs, round=round, arm_status=status)
        assert set(board) == {
            "maze/uniform/-",
            "maze/visited/-",
            "maze/walk/rnd",
            "maze/ball/rnd",
        }
        assert board["maze/visited/-"]["status"] == "pruned"
        assert board["maze/walk/rnd"]["status"] == "pruned"
        assert board["maze/ball/rnd"]["status"] == "final"
        assert {r["statuses"] for r in board.values()} == {"authoritative"}
    # The final round keeps the sweep's rule: live arms only.
    assert set(_board(runs, round=2, arm_status=status)) == {
        "maze/uniform/-",
        "maze/ball/rnd",
    }


def test_early_round_bh_family_is_the_groups_tested_arms():
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2, 0.3], round=1),
        *_seeds("visited/-", [0.7, 0.8, 0.9], round=1),
        *_seeds("ball/rnd", [0.1, 0.2, 0.3], round=1),
        *_seeds("walk/rnd", [0.5, 0.6], round=1),
    ]
    board = _board(runs, round=1)
    assert board["maze/visited/-"]["p_perm"] == pytest.approx(2 / 20)
    assert board["maze/visited/-"]["p_bh"] == pytest.approx(4 / 20)  # family of two
    assert board["maze/visited/-"]["verdict"] == "no clear difference"
    assert board["maze/ball/rnd"]["p_bh"] == 1.0
    assert board["maze/walk/rnd"]["p_bh"] is None


def test_early_round_uniforms_own_seed_count_is_not_a_compared_k():
    # Uniform has three ok seeds, every other arm one: no comparison has k >= 2.
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2, 0.3], round=1),
        *_seeds("visited/-", [0.5], round=1),
        *_seeds("walk/rnd", [0.6], round=1),
    ]
    board = _board(runs, round=1)
    assert board["maze/uniform/-"]["k"] == 3
    assert board["maze/visited/-"]["k"] == 1
    for row in board.values():
        assert row["group_flags"] == ["insufficient_seeds"]


def test_early_round_one_compared_arm_with_two_seeds_clears_the_flag():
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2, 0.3], round=1),
        *_seeds("visited/-", [0.5], round=1),
        *_seeds("walk/rnd", [0.6, 0.7], round=1),
    ]
    assert _board(runs, round=1)["maze/visited/-"]["group_flags"] == []


def test_early_round_insufficient_seeds_only_when_no_row_has_two():
    one_each = [
        _run(UNIFORM, round=0, auc=0.1),
        _run("visited/-", round=0, auc=0.3),
    ]
    assert _board(one_each, round=0)["maze/visited/-"]["group_flags"] == [
        "insufficient_seeds"
    ]


def test_round_zero_is_descriptive_with_no_verdict():
    runs = [
        _run(UNIFORM, round=0, auc=0.1),
        _run("visited/-", round=0, auc=0.3),
    ]
    row = _board(runs, round=0)["maze/visited/-"]
    assert row["evidence"] == "descriptive"
    assert row["verdict"] == ONE_SEED
    assert row["p_perm"] is None


def test_round_zero_orders_by_iqm_then_label():
    # Reaching reward, and how early, no longer decide: the old rung-0 key put uniform and
    # visited (reached at step 300) above ball and genetic.
    runs = [
        _run("ball/rnd", round=0, auc=0.0, reached=0.0),
        _run("walk/rnd", round=0, auc=0.2, reached=0.0),
        _run("visited/-", round=0, auc=0.0, reached=1.0, steps=300.0),
        _run("genetic/rnd", round=0, auc=0.0, reached=0.0),
        _run(UNIFORM, round=0, auc=0.0, reached=1.0, steps=300.0),
    ]
    assert list(_board(runs, round=0)) == [
        "maze/walk/rnd",
        "maze/ball/rnd",
        "maze/genetic/rnd",
        "maze/uniform/-",
        "maze/visited/-",
    ]


def test_worked_example_numbers():
    """The report's worked example: one group, three arms, five seeds each, final round.

    AUCs by seed 0..4:
        uniform (U): 0.2, 0.1, 0.3, 0.2, 0.2
        A:           0.6, 0.5, 0.7, 0.9, 0.4
        B:           0.3, 0.1, 0.4, 0.2, 0.3

    k = 5 (every arm has five ok seeds).

    IQM (5 values: drop the lowest and the highest, average the middle three):
        U sorted 0.1 0.2 0.2 0.2 0.3 -> (0.2 + 0.2 + 0.2) / 3 = 0.2
        A sorted 0.4 0.5 0.6 0.7 0.9 -> (0.5 + 0.6 + 0.7) / 3 = 0.6
        B sorted 0.1 0.2 0.3 0.3 0.4 -> (0.2 + 0.3 + 0.3) / 3 = 0.8 / 3 = 0.2667

    Normalised (uniform = 0, best = A = 1): (iqm - 0.2) / (0.6 - 0.2)
        U 0, A 1, B (0.8/3 - 0.2) / 0.4 = 1/6 = 0.1667
    Raw IQM difference from uniform: A 0.4, B 0.8/3 - 0.2 = 0.0667.

    Means: U 1.0/5 = 0.20, A 3.1/5 = 0.62, B 1.3/5 = 0.26.
    Difference of means from uniform: A 0.42, B 0.06.

    Exact two-sided permutation test (252 ways to split 10 values into 5 and 5):
        A: every A value is above every U value, so only the observed split and its mirror
           image reach |diff| >= 0.42: p = 2/252 = 0.00794.
        B: in tenths the pooled values are 1 1 2 2 2 2 3 3 3 4 (sum 23). A split whose first
           half sums to s has |diff| = |2s - 23| / 50, and the observed |diff| is 0.06, so a
           split counts when s <= 10 or s >= 13. A half summing to s leaves a half summing to
           23 - s, so the two cases are equally many. Halves with s <= 10, by how many 1s,
           2s, 3s and 4s they take:
             s = 8:  (2,3,0,0) -> 1 * 4 = 4
             s = 9:  (2,2,1,0) -> 1 * 6 * 3 = 18;  (1,4,0,0) -> 2 * 1 = 2
             s = 10: (2,2,0,1) -> 6;  (2,1,2,0) -> 4 * 3 = 12;  (1,3,1,0) -> 2 * 4 * 3 = 24
           4 + 20 + 42 = 66 halves, so p = 2 * 66 / 252 = 132/252 = 0.5238.

    Benjamini-Hochberg over the group's family of two (A and B against uniform):
        smallest p (A): 2/252 * 2/1 = 4/252 = 0.0159;  largest (B): 132/252 * 2/2 = 132/252.
        A: 0.0159 <= 0.10 and its mean is above uniform's -> better.
        B: 0.5238 > 0.10 -> no clear difference.

    Probability of improvement, P(arm > U) + P(arm = U) / 2 over the 25 seed pairs:
        A: all 25 pairs above -> 1.
        B: 0.1 -> 0 above, 1 tie = 0.5;  0.2 -> 1 above, 3 ties = 2.5;
           0.3 (twice) -> 4 above, 1 tie = 4.5 each = 9;  0.4 -> 5 above = 5.
           (0.5 + 2.5 + 9 + 5) / 25 = 17/25 = 0.68.
    """
    runs = [
        *_seeds(UNIFORM, [0.2, 0.1, 0.3, 0.2, 0.2], group="pendulum_sparse"),
        *_seeds("visited/-", [0.6, 0.5, 0.7, 0.9, 0.4], group="pendulum_sparse"),
        *_seeds("walk/rnd", [0.3, 0.1, 0.4, 0.2, 0.3], group="pendulum_sparse"),
    ]
    rows = leaderboards(arm_rounds(runs, None), round=2, statuses_authoritative=False)
    a, b, u = rows
    assert [r["arm"] for r in rows] == [
        "pendulum_sparse/visited/-",
        "pendulum_sparse/walk/rnd",
        "pendulum_sparse/uniform/-",
    ]
    assert [r["rank"] for r in rows] == [1, 2, 3]
    assert {r["k"] for r in rows} == {5}
    assert {r["evidence"] for r in rows} == {"claim"}
    assert {tuple(r["group_flags"]) for r in rows} == {()}

    assert u["iqm_k"] == pytest.approx(0.2)
    assert a["iqm_k"] == pytest.approx(0.6)
    assert b["iqm_k"] == pytest.approx(0.8 / 3)

    assert u["normalised"] == 0.0
    assert a["normalised"] == 1.0
    assert b["normalised"] == pytest.approx(1 / 6)
    assert a["raw_diff_vs_uniform"] == pytest.approx(0.4)
    assert b["raw_diff_vs_uniform"] == pytest.approx(0.8 / 3 - 0.2)
    assert a["mean_diff_vs_uniform"] == pytest.approx(0.42)
    assert b["mean_diff_vs_uniform"] == pytest.approx(0.06)

    assert a["p_perm"] == pytest.approx(2 / 252)
    assert b["p_perm"] == pytest.approx(132 / 252)
    assert a["p_bh"] == pytest.approx(4 / 252)
    assert b["p_bh"] == pytest.approx(132 / 252)
    assert a["prob_improvement"] == 1.0
    assert b["prob_improvement"] == pytest.approx(17 / 25)

    assert a["verdict"] == "better"
    assert b["verdict"] == "no clear difference"
    assert u["verdict"] is None
    assert u["p_perm"] is None
    assert a["aucs_k"] == [0.6, 0.5, 0.7, 0.9, 0.4]  # seed order, as run


# --- cross_check against the sweep's own report ---------------------------------------------------


def _arm(
    task: str,
    method: str,
    score: str | None = None,
    *,
    task_kw: Mapping[str, Any] | None = None,
) -> Arm:
    return Arm(task, tuple(sorted((task_kw or {}).items())), method, (), score, ())


def _arm_id(arm: Arm, rung: int) -> str:
    return f"{arm.label()}@r{rung}"


def _result(
    arm: Arm,
    rung: int,
    seed: int,
    auc: float | None,
    *,
    reached: bool = False,
    steps: int | None = None,
) -> RunResult:
    ok = auc is not None
    return make_result(
        arm_id=_arm_id(arm, rung),
        seed=seed,
        auc=auc if auc is not None else math.nan,
        status="ok" if ok else "failed",
        error=None if ok else "CUDA OOM",
        final_success=auc if auc is not None else math.nan,
        reached_success=reached,
        steps_to_first_success=steps,
        env_steps_train=1,
        wall_s=1.0,
    )


def _state(
    arm: Arm,
    status: str,
    rung: int,
    results: Mapping[int, Sequence[float | None]],
) -> ArmState:
    """`results[rung]` lists that rung's AUCs by seed; None is a failed seed, retried as
    seed + 1000 with the next value."""
    out: list[RunResult] = []
    for at, aucs in results.items():
        seed = 0
        for auc in aucs:
            out.append(_result(arm, at, seed, auc))
            seed = seed + 1000 if auc is None else seed % 1000 + 1
    return ArmState(arm=arm, rung=rung, results=out, status=status)  # type: ignore[arg-type]


def _records(states: Sequence[ArmState]) -> list[RunRecord]:
    """The W&B-side records of the same runs, after the state's statuses were applied."""
    records: list[RunRecord] = []
    for st in states:
        label = st.arm.label()
        group = group_label(group_of(st.arm))
        for r in st.results:
            ok = r.status == "ok"
            records.append(
                _run(
                    label.split("/", 1)[1],
                    group=group,
                    round=int(r.arm_id.rsplit("@r", 1)[1]),
                    seed=r.seed,
                    auc=r.auc if ok else 0.0,
                    status="ok" if ok else "not_ok",
                )
            )
    return records


def _arm_status(states: Sequence[ArmState]) -> dict[str, tuple[str, int]]:
    return {
        _arm_id(st.arm, rung): (st.status, st.rung)
        for st in states
        for rung in range(st.rung + 1)
    }


def _final_round_states() -> list[ArmState]:
    r0, r1 = [0.1], [0.2, 0.2, 0.2]
    trap = {"trap_scale": 2.0}
    return [
        # maze: anchored and scaled; k = 3 comes from `ball`, stopped by the budget mid-round.
        _state(
            _arm("maze", "uniform"),
            "final",
            2,
            {0: r0, 1: r1, 2: [0.2, 0.1, 0.3, 0.2, 0.2]},
        ),
        _state(
            _arm("maze", "visited"),
            "final",
            2,
            {
                0: r0,
                1: r1,
                2: [0.6, None, 0.9, 0.7, 0.5, 0.4],
            },  # seed 1 failed, 1001 = 0.9
        ),
        _state(
            _arm("maze", "ball", "rnd"), "final", 2, {0: r0, 1: r1, 2: [0.3, 0.4, 0.3]}
        ),
        _state(
            _arm("maze", "walk", "rnd"), "final", 2, {0: r0, 1: r1, 2: [0.6, 0.6, 0.9]}
        ),
        _state(_arm("maze", "genetic", "rnd"), "pruned", 2, {0: r0, 1: r1, 2: [0.99]}),
        _state(_arm("maze", "point"), "pruned", 1, {0: r0, 1: [0.0, 0.0, 0.0]}),
        _state(_arm("maze", "phased"), "failed", 2, {0: r0, 1: r1, 2: [None, None]}),
        # maze_trap[trap_scale=2.0]: no uniform in the final round -> anchorless.
        _state(
            _arm("maze_trap", "visited", task_kw=trap),
            "final",
            2,
            {1: r1, 2: [0.5, 0.7]},
        ),
        _state(
            _arm("maze_trap", "walk", "rnd", task_kw=trap),
            "final",
            2,
            {1: r1, 2: [0.8, 0.6]},
        ),
        _state(_arm("maze_trap", "uniform", task_kw=trap), "pruned", 1, {1: r1}),
        # arm_sparse: uniform is the best arm -> unscaled.
        _state(_arm("arm_sparse", "uniform"), "final", 2, {0: r0, 2: [0.5, 0.5]}),
        _state(_arm("arm_sparse", "visited"), "final", 2, {0: r0, 2: [0.1, 0.3]}),
    ]


def _pre_task9_report(name: str) -> dict[str, Any]:
    """A format-1 report: what `build_report(..., rank_rung=...)` wrote before task 9, for the
    states of `_final_round_states` (round2) and of
    `test_a_frozen_format_1_report_at_round_zero_is_not_comparable` (round0)."""
    path = Path(__file__).parent / "fixtures" / f"pre_task9_report_{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


NOT_COMPARABLE = (
    "not comparable: the report has no seed_policy (written before 2026-11-28)"
)


def test_a_frozen_format_1_report_at_the_final_round_is_not_comparable():
    states = _final_round_states()
    report = _pre_task9_report("round2")
    rows = leaderboards(
        arm_rounds(_records(states), _arm_status(states)),
        round=2,
        statuses_authoritative=True,
    )
    assert cross_check(rows, report) == [NOT_COMPARABLE]
    board = {r["arm"]: r for r in rows}
    assert board["maze/visited/-"]["aucs_k"] == [0.6, 0.7, 0.5]  # seeds 0, 2, 3
    assert board["maze_trap[trap_scale=2.0]/visited/-"]["group_flags"] == ["anchorless"]
    assert board["arm_sparse/visited/-"]["group_flags"] == ["unscaled"]


def test_a_frozen_format_1_report_at_round_zero_is_not_comparable():
    def state(method: str, score: str | None, result: RunResult) -> ArmState:
        return ArmState(
            arm=_arm("maze", method, score), rung=0, results=[result], status="active"
        )

    arms = {
        ("uniform", None): (0.0, True, 300),
        ("visited", None): (0.0, True, 300),
        ("walk", "rnd"): (0.0, True, 900),
        ("ball", "rnd"): (0.0, False, None),
        ("genetic", "rnd"): (0.2, True, 500),
    }
    states = [
        state(
            method,
            score,
            _result(
                _arm("maze", method, score), 0, 0, auc, reached=reached, steps=steps
            ),
        )
        for (method, score), (auc, reached, steps) in arms.items()
    ]
    rows = leaderboards(
        arm_rounds(_records(states), _arm_status(states)),
        round=0,
        statuses_authoritative=True,
    )
    assert cross_check(rows, _pre_task9_report("round0")) == [NOT_COMPARABLE]
    # By IQM, then label: reaching success, and how early, does not order the zeros.
    assert [r["arm"] for r in rows] == [
        "maze/genetic/rnd",
        "maze/ball/rnd",
        "maze/uniform/-",
        "maze/visited/-",
        "maze/walk/rnd",
    ]


def test_leaderboard_rows_carry_the_arm_id_of_their_round():
    states = _final_round_states()
    rows = arm_rounds(_records(states), _arm_status(states))
    for round in (0, 1, 2):
        for r in leaderboards(rows, round=round, statuses_authoritative=True):
            assert r["arm_id"] == f"{r['arm']}@r{round}"


def test_an_arm_with_two_arm_ids_at_one_round_is_an_error():
    runs = [
        _run("ball/rnd", seed=0, arm_id="maze/ball/rnd@r2"),
        _run("ball/rnd", seed=1, arm_id="another-id"),
    ]
    with pytest.raises(ValueError, match="arm ids"):
        arm_rounds(runs, None)


# --- end to end: a real format-2 report against a real leaderboard ------------------------------


@dataclass
class _Source:
    """A `sweep.report.ReportSource` that returns exactly what it was built with."""

    arm_states: list[ArmState]
    groups: dict[GroupKey, GroupState]
    log: list[Decision]
    rung_budgets: tuple[int, ...] = (1, 3, 9)

    def states(self) -> tuple[ArmState, ...]:
        return tuple(self.arm_states)

    def rung_results(self, arm: Arm, rung: int) -> list[RunResult]:
        (st,) = [s for s in self.arm_states if s.arm == arm]
        return [r for r in st.results if r.arm_id == _arm_id(arm, rung)]

    def group_states(self) -> dict[GroupKey, GroupState]:
        return dict(self.groups)

    def decisions(self) -> tuple[Decision, ...]:
        return tuple(self.log)

    def seed_failures(self, arm: Arm) -> int:
        del arm
        return 0

    def arm_id(self, arm: Arm, rung: int) -> str:
        return _arm_id(arm, rung)


def _group_state(
    group: GroupKey,
    state: Literal["complete", "partial", "halted"],
    rung: int,
    planned: int,
    states: Sequence[ArmState],
) -> GroupState:
    seeds_ok = {
        st.arm.label(): sum(
            r.status == "ok" and r.arm_id == _arm_id(st.arm, rung) for r in st.results
        )
        for st in states
        if st.status in LIVE_STATUSES and st.rung == rung
    }
    return GroupState(group, state, rung, seeds_ok, planned)


def _e2e_states() -> tuple[list[ArmState], dict[GroupKey, GroupState], list[Decision]]:
    """`maze` complete on the final round (3 planned seeds): uniform, ball, and a
    visited_count arm whose settings are not in key order, all with every seed; genetic
    pruned there on 1 ok seed; phased failed there with no ok seed; point cut at rung 1.
    `arm_sparse` partial at rung 1 (2 planned): uniform and visited with every seed, walk
    on the rung with no result yet."""
    vc = Arm(
        "maze",
        (),
        "visited_count",
        (("p_task", 0.5), ("count", "neighbour")),
        "visit_count",
        (),
    )
    maze = [
        _state(
            _arm("maze", "uniform"), "final", 2, {1: [0.1, 0.1], 2: [0.2, 0.1, 0.3]}
        ),
        _state(
            _arm("maze", "ball", "rnd"), "final", 2, {1: [0.3, 0.3], 2: [0.5, 0.6, 0.7]}
        ),
        _state(vc, "final", 2, {1: [0.2, 0.2], 2: [0.4, 0.3, 0.5]}),
        _state(_arm("maze", "genetic", "rnd"), "pruned", 2, {1: [0.4, 0.4], 2: [0.99]}),
        _state(_arm("maze", "phased"), "failed", 2, {1: [0.2, 0.2], 2: [None, None]}),
        _state(_arm("maze", "point"), "pruned", 1, {1: [0.0, 0.0]}),
    ]
    stops: dict[str, StopReason] = {
        "genetic": "dominated",
        "phased": "failure",
        "point": "cut_evidence",
    }
    maze = [replace(st, stop_reason=stops.get(st.arm.method)) for st in maze]
    sparse = [
        _state(_arm("arm_sparse", "uniform"), "promoted", 1, {0: [0.1], 1: [0.2, 0.1]}),
        _state(_arm("arm_sparse", "visited"), "promoted", 1, {0: [0.1], 1: [0.3, 0.3]}),
        ArmState(_arm("arm_sparse", "walk", "rnd"), 1, [], "promoted"),
    ]

    def decision(kind: Kind, rung: int, reason: ReasonClass, method: str) -> Decision:
        return Decision(
            kind=kind,
            group="maze",
            rung=rung,
            reason=reason,
            stopped=tuple(st.arm.label() for st in maze if st.arm.method == method),
            tie_seed=0,
            n_results=0,
        )

    log = [
        decision("promotion", 1, "evidence", "point"),
        decision("prune", 2, "dominated", "genetic"),
        decision("fail", 2, "failure", "phased"),
    ]
    groups = {
        ("maze", ()): _group_state(("maze", ()), "complete", 2, 3, maze),
        ("arm_sparse", ()): _group_state(("arm_sparse", ()), "partial", 1, 2, sparse),
    }
    return [*maze, *sparse], groups, log


def _e2e_records(states: Sequence[ArmState]) -> list[RunRecord]:
    """The W&B-side records: labels with every setting sorted by key, as records.py builds
    them, and the arm_id the sweep gave the runs."""
    out: list[RunRecord] = []
    for st in states:
        a = st.arm
        sorted_arm = replace(a, method_kw=tuple(sorted(a.method_kw)))
        for r in st.results:
            rung = int(r.arm_id.rsplit("@r", 1)[1])
            ok = r.status == "ok"
            out.append(
                _run(
                    sorted_arm.label().split("/", 1)[1],
                    group=group_label(group_of(a)),
                    round=rung,
                    seed=r.seed,
                    auc=r.auc if ok else 0.0,
                    status="ok" if ok else "not_ok",
                    arm_id=_arm_id(a, rung),
                )
            )
    return out


def test_a_real_format_2_report_matches_the_leaderboards_built_from_the_same_runs(
    tmp_path: Path,
):
    from resetsweep.results.questions import analyse
    from resetsweep.results.store import (
        connect,
        read_result_tables,
        replace_progress,
        upsert_runs,
        write_snapshot,
    )

    states, groups, log = _e2e_states()
    report = build_report(_Source(states, groups, log))
    # The oracle is not vacuous: no error; a ranked group with a failed and a pruned row and
    # a label that differs from the leaderboard's; a partial group on rung 1.
    assert report["error"] is None and report["report_format"] == 2
    maze, sparse = (
        next(g for g in report["groups"] if g["task"] == t)
        for t in ("maze", "arm_sparse")
    )
    assert maze["ranked"] and sparse["state"] == "partial" and sparse["rung"] == 1
    assert {a["status"] for a in maze["arms"]} == {"final", "pruned", "failed"}
    assert "maze/visited_count[p_task=0.5,count=neighbour]/visit_count" in {
        a["label"] for a in maze["arms"]
    }
    records = _e2e_records(states)
    rows = arm_rounds(records, _arm_status(states))
    assert "maze/visited_count[count=neighbour,p_task=0.5]/visit_count" in {
        r["arm"] for r in rows
    }
    boards = [
        row
        for round in (0, 1, 2)
        for row in leaderboards(rows, round=round, statuses_authoritative=True)
    ]
    assert cross_check(boards, report) == []

    conn = connect(tmp_path / "s.sqlite")
    upsert_runs(conn, records)
    write_snapshot(
        conn,
        group="g",
        taken_at="2026-11-29T10:00:00Z",
        sweep_finished=False,
        statuses_authoritative=True,
        code_commit="abc",
        counts={"sweep": len(records)},
        sweep_run_states=["running"],
    )
    replace_progress(conn, [{"_step": 1, "spent_usd": 1.0, "calibration_usd": 0.0}])
    conn.executemany(
        "INSERT INTO state_arms (arm_id, arm_label, status, rung) VALUES (?, ?, ?, ?)",
        [(i, "", s, r) for i, (s, r) in _arm_status(states).items()],
    )
    conn.commit()
    assert "cross_check" in analyse(conn, report=report)
    tables = read_result_tables(conn)
    assert tables["cross_check"] == []
    (meta,) = tables["analysis_meta"]
    # maze: uniform, ball, visited_count (genetic and phased are expected absent);
    # arm_sparse: uniform, visited (walk has no ok seed).
    assert (meta["cross_check"], meta["mismatches"], meta["arms_compared"]) == (
        "match",
        0,
        5,
    )


# --- duplicate training (spec 5.8) -------------------------------------------------------------


def _fp_row(
    arm: str, seed: int, fingerprint: str | None, *, group: str = "maze", round: int = 0
) -> dict[str, Any]:
    return {
        "group": group,
        "round": round,
        "arm": arm,
        "seed": seed,
        "fingerprint": fingerprint,
    }


def test_duplicate_training_gives_one_row_per_class_per_group_and_round():
    rows = [
        *[_fp_row(a, s, f"x{s}") for a in ("maze/b", "maze/a") for s in range(3)],
        *[_fp_row("maze/c", s, f"c{s}") for s in range(3)],
        # the same two arms at round 1 train differently: no class there
        *[_fp_row(a, s, f"{a}{s}", round=1) for a in ("maze/b", "maze/a") for s in (0, 1)],
        *[_fp_row(f"claw/{a}", s, "y", group="claw") for a in "pq" for s in (5,)],
        *[_fp_row(f"cube/{a}", s, a + str(s), group="cube") for a in "pq" for s in (0, 1)],
    ]  # fmt: skip

    assert duplicate_training(rows) == [
        {
            "group": "claw",
            "round": 0,
            "status": "duplicate",
            "arms": ["claw/p", "claw/q"],
            "n_arms": 2,
            "n_seeds": 1,
            "n_unknown": 0,
        },
        {
            "group": "maze",
            "round": 0,
            "status": "duplicate",
            "arms": ["maze/a", "maze/b"],
            "n_arms": 2,
            "n_seeds": 3,
            "n_unknown": 0,
        },
    ]


def test_runs_without_a_fingerprint_are_reported_unknown_not_as_no_duplicates():
    # The old sweep logged no fingerprint: its groups must not read as "no duplicates".
    rows = [
        *[_fp_row(a, s, None) for a in ("maze/a", "maze/b") for s in range(2)],
        _fp_row("claw/p", 0, "z", group="claw"),
        _fp_row("claw/q", 0, None, group="claw"),
    ]

    assert duplicate_training(rows) == [
        {
            "group": "claw",
            "round": 0,
            "status": "unknown",
            "arms": ["claw/q"],
            "n_arms": 1,
            "n_seeds": None,
            "n_unknown": 1,
        },
        {
            "group": "maze",
            "round": 0,
            "status": "unknown",
            "arms": ["maze/a", "maze/b"],
            "n_arms": 2,
            "n_seeds": None,
            "n_unknown": 4,
        },
    ]


def test_a_group_with_classes_and_unknown_runs_reports_both():
    rows = [
        _fp_row("maze/a", 0, "x"),
        _fp_row("maze/b", 0, "x"),
        _fp_row("maze/c", 0, None),
    ]

    statuses = [(r["status"], r["arms"]) for r in duplicate_training(rows)]
    assert statuses == [
        ("duplicate", ["maze/a", "maze/b"]),
        ("unknown", ["maze/c"]),
    ]


def test_duplicate_training_of_no_rows_is_empty():
    assert duplicate_training([]) == []
