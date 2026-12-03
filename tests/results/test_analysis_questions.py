"""Question tables (design spec 6.3, Q2-Q9) and the `analyse` entry, on hand-built runs."""

import dataclasses
import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from fixtures.runs import (
    ABS,
    HALF,
    SEP8_HIGH,
    SEP8_LOW,
    SEP_HIGH,
    SEP_LOW,
    arm_runs,
    final_board,
    make_run,
    one_row,
    state_of,
    uniform_runs,
    walk_runs,
)

from resetsweep.results import questions
from resetsweep.results.analysis import arm_rounds
from resetsweep.results.inference import BootstrapUndefined, diff_of_means_ci
from resetsweep.results.questions import (
    CI_NOTE_WIDE,
    DENSE_MARGIN,
    analyse,
    dense_check,
    dense_verdict,
    diagnostics,
    funnel,
    method_effect,
    metric_agreement,
    overall,
    pruning_audit,
    score_effect,
    task_variants,
)
from resetsweep.results.records import RunRecord
from resetsweep.results.store import (
    connect,
    read_result_tables,
    read_snapshot,
    replace_history,
    replace_progress,
    upsert_runs,
    write_snapshot,
)

# --- dense check --------------------------------------------------------------------------------


def test_dense_margin_boundaries():
    assert DENSE_MARGIN == -0.05
    assert dense_verdict(-0.05, 0.2) == "doesn't hurt"  # ci_low exactly at the margin
    assert dense_verdict(math.nextafter(-0.05, -1.0), 0.2) == "inconclusive"
    assert dense_verdict(-0.3, -0.05) == "inconclusive"  # ci_high at the margin
    assert dense_verdict(-0.3, math.nextafter(-0.05, -1.0)) == "hurts"
    assert dense_verdict(0.01, 0.2) == "doesn't hurt"


def test_dense_check_compares_finalists_with_uniform_on_the_common_seeds():
    uniform = [0.50, 0.52, 0.54]
    good = [0.51, 0.53, 0.55]
    bad = [0.10, 0.12, 0.14]
    runs = [
        *uniform_runs(uniform, task="claw"),
        *walk_runs("rnd", good, task="claw"),
        *walk_runs("random", bad, task="claw"),
        *uniform_runs(uniform, task="arm_dense"),
        *walk_runs("rnd", [0.5, 0.6, 0.7, 0.8], task="arm_dense"),
        *arm_runs("ball", "rnd", [0.5, 0.6], task="arm_dense", method_kw=HALF),  # k = 2
        *walk_runs("rnd", good, task="pendulum_dense"),  # no uniform in the group
        *uniform_runs(uniform),
        *walk_runs("rnd", good),  # maze is not a dense task
    ]
    board, _ = final_board(runs, state_of(runs))
    rows = dense_check(board, sweep_finished=True)
    assert {r["group"] for r in rows} == {"claw", "arm_dense", "pendulum_dense"}
    assert all(r["method"] != "uniform" for r in rows)
    ok = one_row(rows, arm="claw/walk[p_task=0.5]/rnd")
    assert (ok["ci_low"], ok["ci_high"]) == diff_of_means_ci(good, uniform)
    assert ok["ci_low"] >= -0.05
    assert ok["verdict"] == "doesn't hurt"
    assert ok["mean_diff_vs_uniform"] == pytest.approx(0.01)
    assert (ok["k"], ok["evidence"], ok["statuses"]) == (3, "claim", "authoritative")
    assert ok["margin"] == -0.05
    assert ok["claim"] is True
    assert ok["prob_improvement"] == pytest.approx(6 / 9)  # 6 of the 9 seed pairs
    hurt = one_row(rows, arm="claw/walk[p_task=0.5]/random")
    assert hurt["ci_high"] < -0.05 and hurt["verdict"] == "hurts"
    # arm_dense: each arm is compared on the seeds it shares with uniform (spec 8.3), so
    # the 2-seed ball arm lowers nobody else's k: walk is tested on 3, ball is not.
    walk = one_row(rows, arm="arm_dense/walk[p_task=0.5]/rnd")
    assert walk["k"] == 3
    assert (walk["ci_low"], walk["ci_high"]) == diff_of_means_ci(
        [0.5, 0.6, 0.7], uniform
    )
    few = one_row(rows, arm="arm_dense/ball[p_task=0.5]/rnd")
    assert few["k"] == 2
    assert few["verdict"] == "not tested" and few["ci_low"] is None
    assert "fewer than 3" in few["reason"]
    assert few["claim"] is False
    lost = one_row(rows, arm="pendulum_dense/walk[p_task=0.5]/rnd")
    assert lost["verdict"] == "not tested" and "uniform" in lost["reason"]


def test_dense_check_under_inferred_statuses_is_not_a_claim():
    runs = [
        *uniform_runs(SEP_LOW, task="claw"),
        *walk_runs("rnd", SEP_HIGH, task="claw"),
    ]
    board, _ = final_board(runs)
    (row,) = dense_check(board)
    assert row["verdict"] == "doesn't hurt"
    assert (row["statuses"], row["claim"]) == ("inferred", False)


# --- pruning audit ------------------------------------------------------------------------------


def test_pruning_audit_constant_side_is_null_with_reason():
    runs = [
        # round 0: all zero (constant); round 1 varies.
        *[r for s in ("rnd", "random", "slope") for r in walk_runs(s, [0.0], round=0)],
        *walk_runs("rnd", [0.1], round=1),
        *walk_runs("random", [0.2], round=1),
        *walk_runs("slope", [0.3], round=1),
        *walk_runs("rnd", [0.5], round=2),
        *walk_runs("random", [0.4], round=2),  # only two arms in both r1 and r2
    ]
    (row,) = pruning_audit(arm_rounds(runs, None))
    assert row["spearman_r0_r1"] is None
    assert row["n_r0_r1"] == 3
    assert "constant" in row["reason_r0_r1"]
    assert row["spearman_r1_r2"] is None
    assert row["n_r1_r2"] == 2
    assert "fewer than 3" in row["reason_r1_r2"]
    # Every arm is at 0 in round 0: there is no round-0 leader to follow.
    assert row["r0_leader"] is None and row["r0_leaders_tied"] == 3
    assert row["leader_same"] is None and "tied" in row["leader_reason"]
    assert row["uniform_sd_final"] is None and row["uniform_n_final"] == 0


def test_pruning_audit_rank_correlation_leader_and_uniform_spread():
    def three(a: float, b: float, c: float, round: int) -> list[RunRecord]:
        return [
            *walk_runs("rnd", [a], round=round),
            *walk_runs("random", [b], round=round),
            *walk_runs("slope", [c], round=round),
        ]

    runs = [
        *three(0.1, 0.2, 0.3, 0),
        *three(0.1, 0.3, 0.2, 1),
        *three(0.3, 0.2, 0.1, 2),
        *uniform_runs([0.2, 0.4, 0.6]),
        *uniform_runs([0.05], round=0),
        *walk_runs("rnd", [0.99], p=0.2),  # final only: in no correlation
    ]
    (row,) = pruning_audit(arm_rounds(runs, None))
    # r0 ranks (uniform 1, rnd 2, random 3, slope 4) against r1 ranks; uniform has no r1 row.
    assert row["n_r0_r1"] == 3
    assert row["spearman_r0_r1"] == pytest.approx(0.5)  # 1 - 6 * 2 / (3 * 8)
    assert row["reason_r0_r1"] is None
    # r0 -> r2 over uniform (0.05 -> 0.4), rnd (0.1 -> 0.3), random (0.2 -> 0.2),
    # slope (0.3 -> 0.1): exactly reversed.
    assert row["n_r0_r2"] == 4
    assert row["spearman_r0_r2"] == pytest.approx(-1.0)
    assert row["spearman_r1_r2"] == pytest.approx(-0.5)
    assert row["r0_leader"] == "maze/walk[p_task=0.5]/slope"
    assert row["r0_leaders_tied"] == 1
    assert row["final_leader"] == "maze/walk[p_task=0.2]/rnd"
    assert row["final_leader_ran_at_r0"] is False
    assert row["leader_same"] is False
    assert row["uniform_n_final"] == 3
    assert row["uniform_sd_final"] == pytest.approx(0.2)  # sample SD of 0.2, 0.4, 0.6
    assert row["statuses"] == "inferred"


# --- overall ------------------------------------------------------------------------------------


def _overall_runs() -> list[RunRecord]:
    # Eight seeds where a verdict is expected (spec 8.3: a verdict needs 8 paired seeds).
    high8 = [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0]
    low8 = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
    return [
        # maze: rnd is the best arm (normalised 1) and better; random overlaps uniform.
        *uniform_runs(low8),
        *walk_runs("rnd", high8),
        *walk_runs("random", [0.3, 0.1, 0.5, 0.2, 0.6, 0.4, 0.45, 0.3]),
        *walk_runs("slope", [0.2], score_kw=ABS, round=0),  # ended at round 0
        # maze_trap: rnd halfway (and overlapping uniform), ball/rnd best; 3 seeds.
        *uniform_runs([0.2, 0.2, 0.2], task="maze_trap"),
        *walk_runs("rnd", [0.1, 0.4, 0.7], task="maze_trap"),
        *arm_runs("ball", "rnd", [0.6, 0.6, 0.6], task="maze_trap", method_kw=HALF),
        *walk_runs("slope", [0.2], score_kw=ABS, round=1, task="maze_trap"),
        # maze_narrow: no uniform -> anchorless.
        *walk_runs("rnd", high8, task="maze_narrow"),
        # maze_coinflip: uniform is the best -> unscaled.
        *uniform_runs(high8, task="maze_coinflip"),
        *walk_runs("rnd", low8, task="maze_coinflip"),
    ]


def test_overall_excludes_anchorless_and_unscaled_groups():
    runs = _overall_runs()
    board, rows = final_board(runs, state_of(runs))
    row = one_row(overall(board, rows), config="walk[p_task=0.5]/rnd")
    assert row["n_groups_final"] == 4
    assert row["n_groups_scaled"] == 2
    assert row["groups_scaled"] == ["maze", "maze_trap"]
    assert row["iqm_normalised"] == pytest.approx(0.75)  # IQM of 1.0 and 0.5
    assert row["ci_low"] is not None and row["ci_low"] <= 0.75 <= row["ci_high"]
    assert not any(
        isinstance(v, float) and math.isnan(v)
        for r in overall(board, rows)
        for v in r.values()
    )
    # A config whose only final-round groups are unscaled or anchorless has no score.
    solo_runs = [r for r in runs if r.task in ("maze_narrow", "maze_coinflip")]
    board, rows = final_board(solo_runs, state_of(solo_runs))
    solo = one_row(overall(board, rows), config="walk[p_task=0.5]/rnd")
    assert solo["n_groups_final"] == 2 and solo["n_groups_scaled"] == 0
    assert solo["iqm_normalised"] is None and solo["ci_low"] is None
    assert "no scaled group" in solo["ci_note"]


def test_overall_counts_verdicts_and_where_each_arm_ended():
    runs = _overall_runs()
    state = state_of(
        runs,
        {
            "maze/walk[p_task=0.5]/slope[form=abs]": "pruned",
            "maze_trap/walk[p_task=0.5]/slope[form=abs]": "failed",
        },
    )
    board, rows = final_board(runs, state)
    table = overall(board, rows, sweep_finished=True)
    rnd = one_row(table, config="walk[p_task=0.5]/rnd")
    assert (rnd["evidence"], rnd["statuses"]) == ("claim", "authoritative")
    assert rnd["n_groups_run"] == 4 and rnd["n_groups_not_run"] == 0
    assert rnd["better"] == 1  # maze: 8 paired seeds, every difference positive
    assert rnd["worse"] == 1  # maze_coinflip, the only tested arm of its group
    assert rnd["provisional_better"] == 0 and rnd["provisional_worse"] == 0
    assert rnd["not_tested"] == 1  # maze_trap: 3 paired seeds, 8 needed
    assert rnd["no_clear_difference"] == 0
    assert rnd["not_compared"] == 1  # anchorless maze_narrow
    assert rnd["k_by_group"] == {
        "maze": 8,
        "maze_coinflip": 8,
        "maze_narrow": 8,
        "maze_trap": 3,
    }
    random = one_row(table, config="walk[p_task=0.5]/random")
    assert random["no_clear_difference"] == 1  # maze: tested, overlaps uniform
    slope = one_row(table, config="walk[p_task=0.5]/slope[form=abs]")
    assert slope["n_groups_run"] == 2 and slope["n_groups_not_run"] == 2
    assert slope["furthest_round_0"] == 1 and slope["furthest_round_1"] == 1
    assert slope["pruned_at_round_0"] == 1 and slope["pruned_at_round_1"] == 0
    assert slope["n_groups_final"] == 0 and slope["iqm_normalised"] is None
    uniform = one_row(table, config="uniform/-")
    assert uniform["iqm_normalised"] == 0.0
    assert uniform["ci_low"] is None and "control" in uniform["ci_note"]
    assert uniform["not_compared"] == 3


def test_overall_does_not_depend_on_the_order_of_the_leaderboard_rows():
    runs = _overall_runs()
    board, rows = final_board(runs, state_of(runs))
    expected = overall(board, rows)
    assert overall(board[::-1], rows) == expected
    assert overall(sorted(board, key=lambda r: r["arm"]), rows[::-1]) == expected


def test_overall_under_inferred_statuses_counts_no_claims():
    runs = _overall_runs()
    board, rows = final_board(runs)
    table = overall(board, rows)
    rnd = one_row(table, config="walk[p_task=0.5]/rnd")
    assert rnd["statuses"] == "inferred"
    # None, not 0: under inferred statuses no claim can be counted at all.
    assert rnd["better"] is None and rnd["worse"] is None
    assert rnd["provisional_better"] == 1 and rnd["provisional_worse"] == 1
    slope = one_row(table, config="walk[p_task=0.5]/slope[form=abs]")
    assert slope["furthest_round_0"] == 1
    assert (
        slope["pruned_at_round_0"] is None
    )  # pruned or failed: unknown without the state


def test_overall_notes_a_wide_interval_and_keeps_it_unclipped():
    # The best arm (rnd) barely beats uniform, so the scale is 0.01 wide: random, a little
    # below uniform, lands far outside [0, 1] and its interval is wide.
    runs: list[RunRecord] = []
    for task in ("maze", "maze_trap"):
        runs += [
            *uniform_runs([0.10, 0.20, 0.30], task=task),
            *walk_runs("rnd", [0.11, 0.21, 0.31], task=task),
            *walk_runs("random", [0.0, 0.2, 0.25], task=task),
        ]
    board, rows = final_board(runs, state_of(runs))
    row = one_row(overall(board, rows), config="walk[p_task=0.5]/random")
    assert row["iqm_normalised"] == pytest.approx(-5.0)
    assert row["ci_high"] - row["ci_low"] > 1.0
    assert row["ci_note"] == CI_NOTE_WIDE
    assert CI_NOTE_WIDE.startswith("wide: ")
    assert row["ci_low"] < 0.0  # outside [0, 1]: reported as computed, not clipped


def _two_scaled_groups() -> list[RunRecord]:
    return [
        *uniform_runs(SEP_LOW),
        *walk_runs("rnd", SEP_HIGH),
        *uniform_runs(SEP_LOW, task="maze_trap"),
        *walk_runs("rnd", SEP_HIGH, task="maze_trap"),
    ]


def test_overall_reports_why_an_interval_could_not_be_computed(
    monkeypatch: pytest.MonkeyPatch,
):
    def undefined(*args: Any, **kwargs: Any) -> tuple[float, float]:
        raise BootstrapUndefined("1500 of 2000 group-resamples skipped")

    monkeypatch.setattr(questions, "hierarchical_bootstrap_ci", undefined)
    runs = _two_scaled_groups()
    board, rows = final_board(runs, state_of(runs))
    row = one_row(overall(board, rows), config="walk[p_task=0.5]/rnd")
    assert row["iqm_normalised"] == 1.0
    assert row["ci_low"] is None and row["ci_high"] is None
    assert "1500 of 2000 group-resamples skipped" in row["ci_note"]


def test_overall_does_not_swallow_other_bootstrap_errors(
    monkeypatch: pytest.MonkeyPatch,
):
    def broken(*args: Any, **kwargs: Any) -> tuple[float, float]:
        raise ValueError("non-finite value in arm scores")

    monkeypatch.setattr(questions, "hierarchical_bootstrap_ci", broken)
    runs = _two_scaled_groups()
    board, rows = final_board(runs, state_of(runs))
    with pytest.raises(ValueError, match="non-finite"):
        overall(board, rows)


def test_overall_says_when_an_interval_has_no_seed_uncertainty_in_it():
    # One seed per arm: resampling seeds changes nothing, so the interval is only the
    # spread between the two groups.
    runs = [
        *uniform_runs([0.2]),
        *walk_runs("rnd", [0.6]),
        *walk_runs("random", [0.4]),
        *uniform_runs([0.2], task="maze_trap"),
        *walk_runs("rnd", [0.6], task="maze_trap"),
        *walk_runs("random", [0.3], task="maze_trap"),
    ]
    board, rows = final_board(runs, state_of(runs))
    row = one_row(overall(board, rows), config="walk[p_task=0.5]/random")
    assert row["iqm_normalised"] == pytest.approx(0.375)
    assert (row["ci_low"], row["ci_high"]) == pytest.approx((0.25, 0.5))
    assert "1 seed per arm in 2 of 2 groups" in row["ci_note"]
    full = _two_scaled_groups()
    board, rows = final_board(full, state_of(full))
    assert (
        one_row(overall(board, rows), config="walk[p_task=0.5]/rnd")["ci_note"] is None
    )


def test_overall_needs_two_scaled_groups_for_an_interval():
    runs = [*uniform_runs(SEP_LOW), *walk_runs("rnd", SEP_HIGH)]
    board, rows = final_board(runs, state_of(runs))
    row = one_row(overall(board, rows), config="walk[p_task=0.5]/rnd")
    assert row["iqm_normalised"] == 1.0 and row["n_groups_scaled"] == 1
    assert row["ci_low"] is None and "2 scaled groups" in row["ci_note"]


# --- method and score effect --------------------------------------------------------------------


def _effect_runs() -> list[RunRecord]:
    return [
        *uniform_runs([0.2, 0.2, 0.2]),
        *walk_runs("rnd", [0.6, 0.6, 0.6]),  # normalised 1
        *walk_runs("rnd", [0.4, 0.4, 0.4], p=0.2),  # 0.5
        *walk_runs("random", [0.3, 0.3, 0.3]),  # 0.25
        *walk_runs("slope", [0.1], score_kw=ABS, round=0),
        *walk_runs("slope", [0.1], score_kw=ABS, round=1),
        *arm_runs("ball", "rnd", [0.0], method_kw=HALF, round=0),
    ]


def test_method_effect_best_median_and_furthest_round_histogram():
    runs = _effect_runs()
    board, rows = final_board(runs, state_of(runs))
    table = method_effect(board, rows)
    walk = one_row(table, group="maze", method="walk")
    assert walk["n_configs"] == 4
    assert (
        walk["furthest_round_0"],
        walk["furthest_round_1"],
        walk["furthest_round_2"],
    ) == (0, 1, 3)
    assert walk["n_final"] == 3
    assert walk["best_arm"] == "maze/walk[p_task=0.5]/rnd"
    assert walk["best_normalised"] == pytest.approx(1.0)
    assert walk["median_normalised"] == pytest.approx(0.5)
    assert walk["best_iqm_auc"] == pytest.approx(0.6)
    assert walk["median_iqm_auc"] == pytest.approx(0.4)
    assert walk["k"] == 3
    assert (walk["evidence"], walk["statuses"]) == ("claim", "authoritative")
    ball = one_row(table, group="maze", method="ball")
    assert ball["n_configs"] == 1 and ball["furthest_round_0"] == 1
    assert ball["n_final"] == 0
    assert ball["best_normalised"] is None and ball["best_arm"] is None


def test_score_effect_is_per_method_and_score_with_the_round_reached():
    runs = _effect_runs()
    board, rows = final_board(runs, state_of(runs))
    table = score_effect(board, rows)
    assert {r["method"] for r in table} == {"walk", "ball"}  # uniform takes no score
    rnd = one_row(table, group="maze", method="walk", score_label="rnd")
    assert rnd["n_arms"] == 2 and rnd["n_final"] == 2
    assert rnd["furthest_round"] == 2
    assert rnd["best_arm"] == "maze/walk[p_task=0.5]/rnd"
    assert rnd["best_normalised"] == pytest.approx(1.0)
    assert rnd["best_n_iqm"] == 3
    # The best arm's comparison with uniform, as on the leaderboard: 3 paired seeds, all
    # above, so p = 2/8 and no verdict (8 needed).
    assert rnd["best_verdict"] == "not tested"
    assert rnd["best_k"] == 3
    assert rnd["best_p_perm"] == 2 / 8
    assert rnd["best_p_bh"] is None
    assert rnd["best_prob_improvement"] == 1.0
    assert (rnd["evidence"], rnd["statuses"]) == ("claim", "authoritative")
    slope = one_row(table, group="maze", method="walk", score_label="slope[form=abs]")
    assert slope["score"] == "slope"
    assert slope["furthest_round"] == 1 and slope["n_final"] == 0
    assert slope["best_normalised"] is None
    ball = one_row(table, group="maze", method="ball", score_label="rnd")
    assert ball["furthest_round"] == 0


# --- task variants ------------------------------------------------------------------------------


def test_task_variants_puts_one_config_side_by_side_per_round():
    lanes = {"lanes": 5}
    runs = [
        *uniform_runs([0.2, 0.2, 0.2]),
        *walk_runs("rnd", [0.6, 0.6, 0.6]),
        *walk_runs("random", [0.4, 0.4, 0.4]),  # not on the variant: no row
        *uniform_runs([0.1, 0.1, 0.1], task_kw=lanes),
        *walk_runs("rnd", [0.2, 0.2, 0.2], task_kw=lanes),
        *uniform_runs([0.3, 0.3, 0.3], task="claw"),  # a task with one group: no row
        *walk_runs("rnd", [0.3, 0.3, 0.3], task="claw"),
    ]
    board, _ = final_board(runs, state_of(runs))
    rows = task_variants(board)
    assert {(r["task"], r["group"], r["config"]) for r in rows} == {
        ("maze", "maze", "uniform/-"),
        ("maze", "maze[lanes=5]", "uniform/-"),
        ("maze", "maze", "walk[p_task=0.5]/rnd"),
        ("maze", "maze[lanes=5]", "walk[p_task=0.5]/rnd"),
    }
    row = one_row(rows, group="maze[lanes=5]", config="walk[p_task=0.5]/rnd")
    assert row["round"] == 2 and row["evidence"] == "claim"
    assert row["statuses"] == "authoritative"
    assert row["normalised"] == pytest.approx(1.0)
    assert row["iqm_k"] == pytest.approx(0.2) and row["n_iqm"] == 3
    assert row["raw_diff_vs_uniform"] == pytest.approx(0.1)
    assert row["n_groups_with_config"] == 2
    assert (row["verdict"], row["k"]) == ("not tested", 3)  # 3 paired seeds, 8 needed
    assert row["p_perm"] == 2 / 8 and row["p_bh"] is None
    assert row["prob_improvement"] == 1.0
    control = one_row(rows, group="maze[lanes=5]", config="uniform/-")
    assert control["verdict"] is None and control["p_perm"] is None


# --- diagnostics --------------------------------------------------------------------------------


def test_diagnostics_trap_against_twin_and_ic_metrics():
    def ic(never: float | None, entropy: float) -> dict[str, Any]:
        return {
            "ic/never_succeeded_share": never,
            "ic/sampling_entropy": entropy,
            "ic/worst_group_success": "NaN",
        }

    runs = [
        make_run("walk", "rnd", method_kw=HALF, task="maze_trap", seed=0, auc=0.2,
             summary=ic(0.4, 1.0)),
        make_run("walk", "rnd", method_kw=HALF, task="maze_trap", seed=1, auc=0.4,
             summary=ic(0.6, 3.0)),
        make_run("walk", "rnd", method_kw=HALF, task="maze_trap", seed=2, status="not_ok",
             summary=ic(0.9, 9.0)),
        make_run("walk", "rnd", method_kw=HALF, task="maze_trap_twin", seed=0, auc=0.7,
             summary=ic(None, 2.0)),
        make_run("walk", "rnd", method_kw=HALF, task="maze_trap", round=1, auc=0.1),
        make_run("walk", "random", method_kw=HALF, task="maze_trap", auc=0.3),  # no twin
        make_run("walk", "rnd", method_kw=HALF, task="maze", auc=0.3, summary=ic(0.1, 1.0)),
    ]  # fmt: skip
    rows = diagnostics(arm_rounds(runs, None), runs)
    (pair,) = [r for r in rows if r["kind"] == "trap_vs_twin"]
    assert pair["config"] == "walk[p_task=0.5]/rnd" and pair["round"] == 2
    assert pair["trap_iqm_auc"] == pytest.approx(0.3) and pair["trap_n_ok"] == 2
    assert pair["twin_iqm_auc"] == pytest.approx(0.7) and pair["twin_n_ok"] == 1
    assert pair["diff_trap_minus_twin"] == pytest.approx(-0.4)
    assert pair["evidence"] == "claim"
    ics = [r for r in rows if r["kind"] == "ic"]
    assert {r["group"] for r in ics} == {"maze_trap", "maze_trap_twin"}  # not maze
    trap = one_row(ics, group="maze_trap", config="walk[p_task=0.5]/rnd", round=2)
    assert trap["n_ok"] == 2  # the not-ok run's values are not used
    assert trap["never_succeeded_share_iqm"] == pytest.approx(0.5)
    assert trap["never_succeeded_share_n"] == 2
    assert trap["sampling_entropy_iqm"] == pytest.approx(2.0)
    assert trap["worst_group_success_iqm"] is None  # NaN in every run: no value, no NaN
    assert trap["worst_group_success_n"] == 0
    twin = one_row(ics, group="maze_trap_twin", config="walk[p_task=0.5]/rnd", round=2)
    assert twin["never_succeeded_share_iqm"] is None
    assert twin["sampling_entropy_iqm"] == pytest.approx(2.0)


def test_ic_metrics_of_runs_that_no_longer_log_the_removed_keys_are_empty():
    # Since task 20 runs log no `ic/never_succeeded_share` or `ic/sampling_entropy`: their
    # columns are empty (no value, no NaN), not an error; the old sweep's runs still fill them.
    new = {"ic/worst_group_success": 0.25}
    runs = [
        make_run("walk", "rnd", method_kw=HALF, task="maze_trap", seed=s, summary=new)
        for s in (0, 1)
    ]

    (row,) = [r for r in diagnostics(arm_rounds(runs, None), runs) if r["kind"] == "ic"]

    for metric in ("never_succeeded_share", "sampling_entropy"):
        assert row[f"{metric}_iqm"] is None and row[f"{metric}_n"] == 0
    assert row["worst_group_success_iqm"] == pytest.approx(0.25)


# --- funnel and metric agreement ----------------------------------------------------------------


def test_funnel_counts_expansion_arms_separately():
    runs = [
        *walk_runs("rnd", [0.1], round=0),
        *walk_runs("rnd", [0.1], round=1),
        *walk_runs("rnd", [0.1], round=2),
        *walk_runs("random", [0.1], round=0),
        *walk_runs("slope", [0.1], score_kw=ABS, round=0),
        *walk_runs("slope", [0.1], score_kw=ABS, round=1),
        *walk_runs("rnd", [0.1], p=0.2, round=1),  # added at round 1
        *walk_runs("rnd", [0.1], p=0.2, round=2),  # ... and carried on: not added at 2
        make_run("walk", "rnd", method_kw={"p_task": 0.8}, round=1, status="not_ok"),
        *walk_runs("inverted", [0.1], score_kw={"inner": "rnd", "inner_kw": {}}),
        *uniform_runs(
            [0.3], task="claw"
        ),  # a dense group exists only at the final round
    ]
    rows = funnel(arm_rounds(runs, None))
    maze = one_row(rows, group="maze")
    assert (maze["arms_r0"], maze["arms_r1"], maze["arms_r2"]) == (3, 4, 3)
    assert (maze["added_r1"], maze["added_r2"]) == (2, 1)
    claw = one_row(rows, group="claw")
    assert (claw["arms_r0"], claw["arms_r1"], claw["arms_r2"]) == (0, 0, 1)
    assert (claw["added_r1"], claw["added_r2"]) == (0, 1)


def test_metric_agreement_flags_different_top_arms():
    def arm(
        score: str, aucs: Sequence[float], final: float, task: str
    ) -> list[RunRecord]:
        return [
            make_run(
                "walk", score, method_kw=HALF, task=task, seed=s, auc=a, final=final
            )
            for s, a in enumerate(aucs)
        ]

    def group(task: str, finals: Sequence[float]) -> list[RunRecord]:
        return [
            *[make_run(task=task, seed=s, auc=0.2, final=finals[0]) for s in range(3)],
            *arm("rnd", [0.8, 0.8, 0.8], finals[1], task),
            *arm("random", [0.5, 0.5, 0.5], finals[2], task),
        ]

    runs = [
        *group("maze", [0.1, 0.5, 0.9]),  # AUC top: rnd; final-success top: random
        *group("maze_trap", [0.1, 0.9, 0.5]),  # both: rnd
        *group("maze_narrow", [0.4, 0.4, 0.4]),  # final success constant
        *uniform_runs([0.2, 0.2, 0.2], task="claw"),  # two arms only: no row
        *walk_runs("rnd", [0.5, 0.5, 0.5], task="claw"),
        *walk_runs("rnd", [0.5, 0.5, 0.5], task="arm_dense"),  # anchorless: no row
        *walk_runs("random", [0.4, 0.4, 0.4], task="arm_dense"),
        *walk_runs("slope", [0.3, 0.3, 0.3], score_kw=ABS, task="arm_dense"),
    ]
    board, rows = final_board(runs, state_of(runs))
    table = metric_agreement(board, rows)
    assert {r["group"] for r in table} == {"maze", "maze_trap", "maze_narrow"}
    maze = one_row(table, group="maze")
    assert maze["n_arms"] == 3 and maze["k"] == 3
    assert maze["spearman"] == pytest.approx(0.5)  # AUC ranks 1,3,2 v final ranks 1,2,3
    assert maze["top_by_auc"] == "maze/walk[p_task=0.5]/rnd"
    assert maze["top_by_final_success"] == "maze/walk[p_task=0.5]/random"
    assert maze["disagree"] is True
    trap = one_row(table, group="maze_trap")
    assert trap["spearman"] == pytest.approx(1.0) and trap["disagree"] is False
    flat = one_row(table, group="maze_narrow")
    assert flat["spearman"] is None and "constant" in flat["reason"]
    assert flat["tied_top_final_success"] == 3
    assert flat["top_by_final_success"] is None  # no single top arm to name
    assert flat["top_by_auc"] == "maze_narrow/walk[p_task=0.5]/rnd"
    assert (
        flat["disagree"] is False
    )  # the AUC top arm is among the tied final-success tops


def test_metric_agreement_uses_the_seeds_behind_the_auc_iqm():
    # ball's IQM AUC uses all its 5 ok seeds (spec 8.3), so its final success does too:
    # IQM of 0.1, 0.1, 0.1, 1.0, 1.0 = 0.4 (its first 3 alone would give 0.1).
    runs = [
        *[make_run(seed=s, auc=0.2, final=0.3) for s in range(3)],
        *[make_run("walk", "rnd", method_kw=HALF, seed=s, auc=0.5, final=0.5) for s in range(3)],
        *[
            make_run("ball", "rnd", method_kw=HALF, seed=s, auc=0.4, final=f)
            for s, f in enumerate([0.1, 0.1, 0.1, 1.0, 1.0])
        ],
    ]  # fmt: skip
    board, rows = final_board(runs, state_of(runs))
    (row,) = metric_agreement(board, rows)
    assert row["top_by_final_success"] == "maze/walk[p_task=0.5]/rnd"
    assert row["spearman"] == pytest.approx(
        1.0
    )  # AUC and final ranks: walk, ball, uniform


# --- analyse ------------------------------------------------------------------------------------

EXPECTED_TABLES = [
    "analysis_meta",
    "arm_rounds",
    "leaderboard_r0",
    "leaderboard_r1",
    "leaderboard_r2",
    "overall",
    "method_effect",
    "score_effect",
    "contrasts",
    "task_variants",
    "diagnostics_trap_vs_twin",
    "diagnostics_ic",
    "dense_check",
    "pruning_audit",
    "cost_by_method",
    "cost_by_score",
    "cost_not_ok",
    "time_runs",
    "time_arms",
    "time_curves",
    "score_pairs",
    "method_price",
    "funnel",
    "metric_agreement",
    "duplicate_training",
]


def _analyse_runs() -> list[RunRecord]:
    return [
        *uniform_runs([0.1], round=0),
        *walk_runs("rnd", [0.2], round=0),
        *walk_runs("random", [0.0], round=0),
        *uniform_runs(SEP_LOW, round=1),
        *walk_runs("rnd", SEP_HIGH, round=1),
        # The final round on 8 seeds, the fewest a verdict needs.
        *uniform_runs(SEP8_LOW),
        *[
            make_run("walk", "rnd", method_kw=HALF, seed=s, auc=a, wall_s=10.0)
            for s, a in enumerate(SEP8_HIGH)
        ],
        *uniform_runs(SEP8_LOW, task="claw"),
        *walk_runs("rnd", SEP8_HIGH, task="claw"),
    ]


def _database(
    tmp_path: Path,
    *,
    authoritative: bool = False,
    finished: bool = False,
    runs: list[RunRecord] | None = None,
) -> Any:
    conn = connect(tmp_path / "s.sqlite")
    runs = _analyse_runs() if runs is None else runs
    upsert_runs(conn, runs)
    write_snapshot(
        conn,
        group="g",
        taken_at="2026-11-27T10:00:00Z",
        sweep_finished=finished,
        statuses_authoritative=authoritative,
        code_commit="abc",
        counts={"sweep": len(runs)},
        sweep_run_states=["finished"] if finished else ["running"],
    )
    replace_progress(conn, [{"_step": 3, "spent_usd": 4.0, "calibration_usd": 1.0}])
    if authoritative:
        conn.executemany(
            "INSERT INTO state_arms (arm_id, arm_label, status, rung) VALUES (?, ?, ?, ?)",
            [(i, "", s, r) for i, (s, r) in state_of(runs).items()],
        )
        conn.commit()
    return conn


def test_read_snapshot_returns_the_row_or_none(tmp_path: Path):
    conn = connect(tmp_path / "empty.sqlite")
    assert read_snapshot(conn) is None
    snap = read_snapshot(_database(tmp_path))
    assert snap == {
        "group": "g",
        "taken_at": "2026-11-27T10:00:00Z",
        "sweep_finished": False,
        "statuses_authoritative": False,
        "code_commit": "abc",
        "counts": {"sweep": len(_analyse_runs())},
        "sweep_run_states": ["running"],
    }


def test_analyse_writes_every_table_and_index(tmp_path: Path):
    conn = _database(tmp_path)
    names = analyse(conn)
    assert names == EXPECTED_TABLES
    tables = read_result_tables(conn)
    assert sorted(tables) == sorted(EXPECTED_TABLES)
    index = dict(conn.execute("SELECT name, description FROM res_index"))
    for name in EXPECTED_TABLES:
        assert "statuses inferred" in index[name], name
    assert "claim" in index["leaderboard_r2"]
    assert "suggestive" in index["leaderboard_r1"]
    assert "descriptive" in index["leaderboard_r0"]
    assert len(tables["arm_rounds"]) == 9
    assert {r["round"] for r in tables["leaderboard_r1"]} == {1}
    best = one_row(tables["leaderboard_r2"], arm="maze/walk[p_task=0.5]/rnd")
    assert best["verdict"] == "better" and best["statuses"] == "inferred"
    assert one_row(tables["overall"], config="walk[p_task=0.5]/rnd")["better"] is None
    assert {r["family"] for r in tables["contrasts"]} == {"score_vs_random"}
    assert {r["group"] for r in tables["dense_check"]} == {"claw"}
    walk = one_row(tables["cost_by_method"], key="walk")
    assert walk["attributed_usd"] == pytest.approx(3.0)
    assert {r["group"] for r in tables["funnel"]} == {"maze", "claw"}
    # Running it again replaces the tables.
    assert analyse(conn) == EXPECTED_TABLES
    assert len(read_result_tables(conn)["arm_rounds"]) == 9


def test_analyse_uses_the_state_statuses_when_they_were_applied(tmp_path: Path):
    conn = _database(tmp_path, authoritative=True, finished=True)
    analyse(conn)
    tables = read_result_tables(conn)
    assert {r["statuses"] for r in tables["leaderboard_r2"]} == {"authoritative"}
    assert {r["status"] for r in tables["arm_rounds"]} == {"final"}
    assert one_row(tables["overall"], config="walk[p_task=0.5]/rnd")["better"] == 2
    index = dict(conn.execute("SELECT name, description FROM res_index"))
    assert "statuses authoritative" in index["overall"]


# A format-2 report (`sweep.report.build_report`) with no group: every leaderboard group is a
# mismatch.
_EMPTY_REPORT: dict[str, Any] = {
    "report_format": 2,
    "error": None,
    "seed_policy": "all_ok_seeds",
    "final_rung": 2,
    "groups": [],
}


def test_analyse_writes_the_cross_check_only_when_given_the_report(tmp_path: Path):
    conn = _database(tmp_path, authoritative=True)
    names = analyse(conn, report=_EMPTY_REPORT)
    assert names == [*EXPECTED_TABLES, "cross_check"]
    problems = read_result_tables(conn)["cross_check"]
    assert sorted(p["problem"] for p in problems) == [
        "group claw is in the leaderboard but not in the report",
        "group maze is in the leaderboard but not in the report",
    ]


def test_analyse_answers_a_format_1_report_as_not_comparable_and_blocks_publishing(
    tmp_path: Path,
):
    # A report from before 2026-11-28 cannot confirm the analysis: not a disagreement, but
    # the tables still cannot be published as matching it.
    conn = _database(tmp_path, authoritative=True)
    analyse(conn, report={"rank_rung": 2, "groups": []})
    tables = read_result_tables(conn)
    assert tables["cross_check"] == [
        {
            "problem": "not comparable: the report has no seed_policy "
            "(written before 2026-11-28)"
        }
    ]
    (meta,) = tables["analysis_meta"]
    assert (meta["cross_check"], meta["mismatches"], meta["arms_compared"]) == (
        "not comparable",
        1,
        0,
    )
    with pytest.raises(ValueError) as e:
        questions.require_current(tables, read_snapshot(conn))
    assert str(e.value) == (
        "the sweep's own report cannot be compared with this analysis, see res_cross_check"
    )


def test_a_cross_check_that_compared_no_arm_is_nothing_compared_and_blocks_publishing(
    tmp_path: Path,
):
    conn = _database(tmp_path, runs=[])
    analyse(conn, report=_EMPTY_REPORT)  # an empty report against an empty board
    tables = read_result_tables(conn)
    assert tables["cross_check"] == []
    (meta,) = tables["analysis_meta"]
    assert (meta["cross_check"], meta["mismatches"], meta["arms_compared"]) == (
        "nothing compared",
        0,
        0,
    )
    with pytest.raises(ValueError) as e:
        questions.require_current(tables, read_snapshot(conn))
    assert str(e.value) == (
        "the cross-check compared no arm: the sweep's own report confirms nothing, see "
        "res_cross_check"
    )


def test_analyse_needs_the_snapshot(tmp_path: Path):
    conn = connect(tmp_path / "empty.sqlite")
    with pytest.raises(ValueError, match="snapshot"):
        analyse(conn)


def test_analyse_rejects_authoritative_statuses_without_state_arms(tmp_path: Path):
    conn = _database(tmp_path)
    conn.execute("UPDATE snapshot SET statuses_authoritative = 1")
    conn.commit()
    with pytest.raises(ValueError, match="state_arms"):
        analyse(conn)


# --- final-review fix wave, theme A -------------------------------------------------------------


def test_dense_check_claim_needs_the_sweep_finished():
    runs = [
        *uniform_runs(SEP_LOW, task="claw"),
        *walk_runs("rnd", SEP_HIGH, task="claw"),
    ]
    board, _ = final_board(runs, state_of(runs))
    (unfinished,) = dense_check(board)
    assert (unfinished["verdict"], unfinished["statuses"]) == (
        "doesn't hurt",
        "authoritative",
    )
    assert unfinished["claim"] is False
    (finished,) = dense_check(board, sweep_finished=True)
    assert finished["claim"] is True


def test_overall_counts_no_claims_while_the_sweep_runs():
    runs = [*uniform_runs(SEP8_LOW), *walk_runs("rnd", SEP8_HIGH)]
    board, rows = final_board(runs, state_of(runs))
    unfinished = one_row(overall(board, rows), config="walk[p_task=0.5]/rnd")
    assert unfinished["statuses"] == "authoritative"
    assert (unfinished["better"], unfinished["provisional_better"]) == (None, 1)
    finished = one_row(
        overall(board, rows, sweep_finished=True), config="walk[p_task=0.5]/rnd"
    )
    assert (finished["better"], finished["provisional_better"]) == (1, 0)


def test_analyse_makes_no_claim_under_authoritative_statuses_until_the_sweep_finished(
    tmp_path: Path,
):
    conn = _database(tmp_path, authoritative=True)  # the sweep is still running
    analyse(conn)
    tables = read_result_tables(conn)
    assert {r["statuses"] for r in tables["leaderboard_r2"]} == {"authoritative"}
    assert any(r["verdict"] == "better" for r in tables["leaderboard_r2"])
    assert not any(r["claim"] for r in tables["contrasts"])
    assert not any(r["claim"] for r in tables["dense_check"])
    rnd = one_row(tables["overall"], config="walk[p_task=0.5]/rnd")
    assert (rnd["better"], rnd["provisional_better"]) == (None, 2)
    index = dict(conn.execute("SELECT name, description FROM res_index"))
    assert "sweep unfinished" in index["overall"]


def test_analyse_records_the_snapshot_it_used(tmp_path: Path):
    conn = _database(tmp_path, authoritative=True, finished=True)
    analyse(conn)
    (meta,) = read_result_tables(conn)["analysis_meta"]
    assert meta == {
        "taken_at": "2026-11-27T10:00:00Z",
        "statuses_authoritative": 1,
        "sweep_finished": 1,
        "code_commit": "abc",
        "cross_check": "not checked",
        "mismatches": 0,
        "arms_compared": None,
    }
    analyse(conn, report=_EMPTY_REPORT)
    (meta,) = read_result_tables(conn)["analysis_meta"]
    assert (meta["cross_check"], meta["mismatches"]) == ("mismatch", 2)


def test_analyse_without_a_report_removes_an_old_cross_check(tmp_path: Path):
    conn = _database(tmp_path, authoritative=True)
    analyse(conn, report={"rank_rung": 2, "groups": []})
    assert read_result_tables(conn)["cross_check"]
    analyse(conn)
    assert "cross_check" not in read_result_tables(conn)
    left = [
        name
        for (name,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE name = 'res_cross_check'"
        )
    ]
    assert left == []
    (meta,) = read_result_tables(conn)["analysis_meta"]
    assert meta["cross_check"] == "not checked"


def test_analyse_drops_a_result_table_it_did_not_write(tmp_path: Path):
    from resetsweep.results.store import write_result_table

    conn = _database(tmp_path)
    write_result_table(conn, "old_question", [{"a": 1}], description="stale")
    analyse(conn)
    assert "old_question" not in read_result_tables(conn)
    assert (
        conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE name = 'res_old_question'"
        ).fetchone()[0]
        == 0
    )


def test_a_failure_midway_through_analyse_keeps_the_previous_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from resetsweep.results import store

    conn = _database(tmp_path)
    analyse(conn)
    before = read_result_tables(conn)
    conn.execute("UPDATE snapshot SET taken_at = 'later', sweep_finished = 1")
    conn.execute("UPDATE runs SET auc = 0.123 WHERE status = 'ok'")
    conn.commit()
    real = store._write_result_table  # pyright: ignore[reportPrivateUsage] # the seam under test
    calls: list[str] = []

    def failing(conn: Any, name: str, rows: Any, *, description: str) -> None:
        calls.append(name)
        if len(calls) == 5:
            raise RuntimeError("disk full")
        real(conn, name, rows, description=description)

    monkeypatch.setattr(store, "_write_result_table", failing)
    with pytest.raises(RuntimeError, match="disk full"):
        analyse(conn)
    assert len(calls) == 5  # four tables were rewritten before the failure
    assert read_result_tables(conn) == before
    assert before["analysis_meta"][0]["taken_at"] == "2026-11-27T10:00:00Z"


# --- final-review fix wave, theme B -------------------------------------------------------------


def test_overall_ci_of_the_config_that_is_best_everywhere_is_exactly_one():
    """The best arm is its group's 1 by definition: its resample and the best anchor's are
    the same draw, never two independent ones."""
    runs = [
        *uniform_runs([0.1, 0.3, 0.2, 0.25, 0.15]),
        *walk_runs("rnd", [0.5, 0.9, 0.7, 0.6, 0.95]),
        *walk_runs("random", [0.2, 0.5, 0.3, 0.4, 0.45]),
        *uniform_runs([0.0, 0.2, 0.1], task="maze_trap"),
        *walk_runs("rnd", [0.3, 0.8, 0.5], task="maze_trap"),
        *walk_runs("random", [0.1, 0.4, 0.2], task="maze_trap"),
    ]
    board, rows = final_board(runs, state_of(runs))
    table = overall(board, rows)
    best = one_row(table, config="walk[p_task=0.5]/rnd")
    assert best["iqm_normalised"] == 1.0
    assert (best["ci_low"], best["ci_high"]) == (1.0, 1.0)
    middle = one_row(table, config="walk[p_task=0.5]/random")
    assert middle["ci_low"] < middle["iqm_normalised"] < middle["ci_high"]


# --- duplicate training (spec 5.8) -------------------------------------------------------------


def _iterations(*values: float) -> list[dict[str, Any]]:
    """A W&B history: the step-0 eval row, then one training row per value."""
    rows: list[dict[str, Any]] = [{"_step": 0, "eval/success": 0.0}]
    for k, v in enumerate(values, start=1):
        rows.append(
            {
                "_step": k,
                "ppo/policy_loss": v,
                "ppo/value_loss": 2 * v,
                "train/curriculum_return": math.nan,
                "eval/success": None,
            }
        )
    return rows


def _dup_runs() -> list[RunRecord]:
    return [
        *uniform_runs(SEP_LOW, round=1),
        *walk_runs("rnd", SEP_HIGH, round=1),
        *walk_runs("random", SEP_HIGH, round=1),
    ]


def test_the_old_sweep_without_fingerprints_reads_as_unknown_not_as_no_duplicates(
    tmp_path: Path,
):
    conn = _database(tmp_path)  # no summary fingerprint and no stored history
    analyse(conn)
    rows = read_result_tables(conn)["duplicate_training"]
    assert rows  # not an empty table that would read as "no duplicates"
    assert {r["status"] for r in rows} == {"unknown"}
    n_ok = sum(r.status == "ok" for r in _analyse_runs())
    assert sum(r["n_unknown"] for r in rows) == n_ok
    index = dict(conn.execute("SELECT name, description FROM res_index"))
    assert "unknown" in index["duplicate_training"]


def test_fingerprints_are_computed_from_the_stored_history(tmp_path: Path):
    runs = _dup_runs()
    conn = _database(tmp_path, runs=runs)
    for r in runs:
        # rnd and random log the same series on each seed; uniform its own.
        same = r.method == "walk"
        replace_history(
            conn,
            r.wandb_id,
            _iterations(0.5, 0.25 + int(r.seed or 0))
            if same
            else _iterations(0.1, 9.0),
        )
    analyse(conn)

    (row,) = read_result_tables(conn)["duplicate_training"]
    assert row["status"] == "duplicate" and row["round"] == 1
    assert row["arms"] == ["maze/walk[p_task=0.5]/random", "maze/walk[p_task=0.5]/rnd"]
    assert row["n_seeds"] == 3


def test_the_summary_fingerprint_is_used_when_the_run_logged_one(tmp_path: Path):
    runs = [
        dataclasses.replace(
            r,
            summary_json=json.dumps(
                {
                    **json.loads(r.summary_json),
                    "train_fingerprint": (
                        "00000000000000aa"
                        if r.method == "walk" and r.seed == 0
                        else hashlib.sha256(r.wandb_id.encode()).hexdigest()[:16]
                    ),
                }
            ),
        )
        for r in _dup_runs()
    ]
    conn = _database(tmp_path, runs=runs)  # no history: the summary alone decides
    analyse(conn)

    rows = read_result_tables(conn)["duplicate_training"]
    # rnd and random agree on seed 0 and differ on 1 and 2: no class, and nothing unknown.
    assert rows == []
