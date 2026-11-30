"""Paired contrasts (design spec 6.3, Q4/Q5) on hand-built runs."""

from collections.abc import Sequence

import pytest
from fixtures.runs import (
    ABS,
    HALF,
    MIXED,
    SEP_HIGH,
    SEP_LOW,
    arm_runs,
    one_row,
    state_of,
    uniform_runs,
    walk_runs,
)

from resetsweep.results.analysis import arm_rounds
from resetsweep.results.contrasts import contrasts
from resetsweep.results.records import RunRecord


def test_contrast_pairs_only_differ_in_one_field():
    runs = [
        *walk_runs("slope", SEP_HIGH, score_kw=ABS),
        *walk_runs("random", SEP_LOW),
        *walk_runs("slope", SEP_HIGH, score_kw=ABS, p=0.2),  # no random at p_task=0.2
        *walk_runs("random", SEP_LOW, task="maze_trap"),  # another group
        *arm_runs("ball", "random", SEP_LOW, method_kw=HALF),  # another method
        *arm_runs("own_success", "steps_to_reward", SEP_HIGH, method_kw=HALF),
    ]
    rows = contrasts(arm_rounds(runs, None), family="score_vs_random")
    assert len(rows) == 2  # own_success never gets a `random` arm: no row
    paired = one_row(rows, a_arm="maze/walk[p_task=0.5]/slope[form=abs]")
    assert paired["b_arm"] == "maze/walk[p_task=0.5]/random"
    assert (paired["contrast"], paired["a_value"], paired["b_value"]) == (
        "score",
        "slope[form=abs]",
        "random",
    )
    assert paired["family"] == "score_vs_random"
    assert paired["group"] == "maze"
    lonely = one_row(rows, a_arm="maze/walk[p_task=0.2]/slope[form=abs]")
    assert lonely["b_arm"] is None
    assert lonely["verdict"] == "not tested"
    assert "no `random`" in lonely["reason"]
    assert lonely["p_perm"] is None and lonely["k"] is None


def test_contrast_tested_pair_carries_every_statistic():
    runs = [*walk_runs("slope", SEP_HIGH, score_kw=ABS), *walk_runs("random", SEP_LOW)]
    (row,) = contrasts(arm_rounds(runs, None), family="score_vs_random")
    assert row["round"] == 2
    assert row["evidence"] == "claim"
    assert row["statuses"] == "inferred"
    assert row["k"] == 3
    assert row["a_aucs_k"] == SEP_HIGH and row["b_aucs_k"] == SEP_LOW
    assert (row["a_n_iqm"], row["b_n_iqm"]) == (3, 3)
    assert row["a_iqm"] == pytest.approx(0.8)
    assert row["b_iqm"] == pytest.approx(0.2)
    assert row["mean_diff"] == pytest.approx(0.6)
    assert row["prob_improvement"] == 1.0
    assert row["p_perm"] == pytest.approx(0.1)  # 2 of C(6, 3) = 20 splits
    assert row["p_bh"] == pytest.approx(0.1)  # a family of one
    assert row["verdict"] == "better"
    assert row["reason"] is None
    # A verdict under inferred statuses is never a claim.
    assert row["claim"] is False


def test_contrast_verdict_is_a_claim_only_at_the_final_round_with_state_statuses():
    final = [*walk_runs("slope", SEP_LOW, score_kw=ABS), *walk_runs("random", SEP_HIGH)]
    (row,) = contrasts(
        arm_rounds(final, state_of(final)),
        family="score_vs_random",
        sweep_finished=True,
    )
    assert (row["verdict"], row["statuses"], row["claim"]) == (
        "worse",
        "authoritative",
        True,
    )
    early = [
        *walk_runs("slope", SEP_HIGH, score_kw=ABS, round=1),
        *walk_runs("random", SEP_LOW, round=1),
    ]
    (row,) = contrasts(arm_rounds(early, state_of(early)), family="score_vs_random")
    assert (row["verdict"], row["evidence"], row["claim"]) == (
        "better",
        "suggestive",
        False,
    )


def test_contrast_untested_below_three_common_seeds():
    runs = [
        *walk_runs("slope", [0.9, 0.8, 0.7, 0.6, 0.5], score_kw=ABS),
        *walk_runs("random", [0.1, 0.3]),
        *walk_runs("slope", [0.4], score_kw=ABS, round=0),
        *walk_runs("random", [0.2], round=0),
    ]
    (row,) = contrasts(arm_rounds(runs, None), family="score_vs_random")
    assert row["verdict"] == "not tested"
    assert "fewer than 3" in row["reason"]
    assert row["round"] == 2  # described at the highest round both arms have an ok seed
    assert row["k"] == 2
    assert row["p_perm"] is None and row["p_bh"] is None
    assert row["claim"] is False
    # Descriptive: each arm's IQM over its own ok seeds at that round, with the count.
    assert (row["a_n_iqm"], row["b_n_iqm"]) == (5, 2)
    assert row["a_iqm"] == pytest.approx(0.7)
    assert row["b_iqm"] == pytest.approx(0.2)
    assert row["prob_improvement"] == 1.0  # over the first k = 2 seeds of each


def test_contrast_is_tested_at_the_highest_round_with_three_seeds_each():
    runs = [
        *walk_runs("slope", [0.9, 0.9], score_kw=ABS),  # round 2: only 2 seeds
        *walk_runs("random", [0.1, 0.1, 0.1]),
        *walk_runs("slope", SEP_HIGH, score_kw=ABS, round=1),
        *walk_runs("random", SEP_LOW, round=1),
    ]
    (row,) = contrasts(arm_rounds(runs, None), family="score_vs_random")
    assert row["round"] == 1
    assert row["evidence"] == "suggestive"
    assert row["a_aucs_k"] == SEP_HIGH  # round 1 values only: rounds never mix
    assert row["verdict"] == "better"


def test_contrast_with_no_common_round_says_so():
    runs = [
        *walk_runs("slope", SEP_HIGH, score_kw=ABS, round=1),
        *walk_runs("random", SEP_LOW, round=0),
    ]
    (row,) = contrasts(arm_rounds(runs, None), family="score_vs_random")
    assert row["verdict"] == "not tested"
    assert "no round" in row["reason"]
    assert row["round"] is None and row["a_iqm"] is None and row["evidence"] is None


def test_contrast_bh_family_is_per_group_and_round_without_no_signal_pairs():
    zeros = [0.0, 0.0, 0.0]
    runs = [
        # maze: two tested pairs at round 2 -> 0.1 * 2 / 1 = 0.2: not rejected.
        *walk_runs("random", SEP_LOW),
        *walk_runs("slope", SEP_HIGH, score_kw=ABS),
        *walk_runs("rnd", MIXED),
        # maze_trap: one tested pair; the all-zero pair is not in the family.
        *walk_runs("random", SEP_LOW, task="maze_trap"),
        *walk_runs("slope", SEP_HIGH, score_kw=ABS, task="maze_trap"),
        *arm_runs("ball", "random", zeros, task="maze_trap", method_kw=HALF),
        *arm_runs("ball", "rnd", zeros, task="maze_trap", method_kw=HALF),
        # maze_narrow: one pair tested at round 2, another only at round 1.
        *walk_runs("random", SEP_LOW, task="maze_narrow"),
        *walk_runs("slope", SEP_HIGH, score_kw=ABS, task="maze_narrow"),
        *arm_runs("ball", "random", MIXED, task="maze_narrow", method_kw=HALF, round=1),
        *arm_runs("ball", "rnd", MIXED, task="maze_narrow", method_kw=HALF, round=1),
    ]
    rows = contrasts(arm_rounds(runs, None), family="score_vs_random")
    maze = one_row(rows, a_arm="maze/walk[p_task=0.5]/slope[form=abs]")
    assert maze["p_perm"] == pytest.approx(0.1)
    assert maze["p_bh"] == pytest.approx(0.2)
    assert maze["verdict"] == "no clear difference"
    trap = one_row(rows, a_arm="maze_trap/walk[p_task=0.5]/slope[form=abs]")
    assert trap["p_bh"] == pytest.approx(0.1)
    assert trap["verdict"] == "better"
    silent = one_row(rows, a_arm="maze_trap/ball[p_task=0.5]/rnd")
    assert silent["verdict"] == "no signal"
    assert silent["p_perm"] == 1.0 and silent["p_bh"] is None
    narrow = one_row(rows, a_arm="maze_narrow/walk[p_task=0.5]/slope[form=abs]")
    assert narrow["p_bh"] == pytest.approx(0.1)  # the round-1 pair is another family
    assert one_row(rows, a_arm="maze_narrow/ball[p_task=0.5]/rnd")["round"] == 1


def test_three_fully_separated_pairs_on_three_seeds_are_all_better():
    # Each p is exactly 2/20 = 0.1 = q; a family of three must reject like one of two or four.
    runs = [
        *walk_runs("random", SEP_LOW),
        *walk_runs("slope", SEP_HIGH, score_kw=ABS),
        *walk_runs("rnd", [0.6, 0.7, 0.8]),
        *walk_runs("success_classifier", [0.5, 0.6, 0.7]),
    ]
    rows = contrasts(arm_rounds(runs, None), family="score_vs_random")
    assert len(rows) == 3
    for row in rows:
        assert row["p_perm"] == pytest.approx(0.1)
        assert row["p_bh"] == pytest.approx(0.1)
        assert row["verdict"] == "better", row["a_arm"]


def test_contrast_with_an_arm_that_is_not_live_is_not_a_claim():
    # The final leaderboard leaves out arms that are not live; a contrast still measures a
    # pruned arm's ok seeds, but the verdict is then not a claim.
    runs = [
        *walk_runs("slope", SEP_HIGH, score_kw=ABS),
        *walk_runs("random", SEP_LOW),
        *walk_runs("slope", SEP_HIGH, score_kw=ABS, task="maze_trap"),
        *walk_runs("random", SEP_LOW, task="maze_trap"),
    ]
    state = state_of(runs, {"maze/walk[p_task=0.5]/random": "pruned"})
    rows = contrasts(
        arm_rounds(runs, state), family="score_vs_random", sweep_finished=True
    )
    pruned = one_row(rows, group="maze")
    assert (pruned["verdict"], pruned["evidence"]) == ("better", "claim")
    assert pruned["statuses"] == "authoritative"
    assert pruned["b_status"] == "pruned"
    assert pruned["claim"] is False
    live = one_row(rows, group="maze_trap")
    assert (live["verdict"], live["claim"]) == ("better", True)


def test_inverted_pairs_by_inner_score_and_kw():
    inv_abs = {"inner": "slope", "inner_kw": {"form": "abs"}}
    inv_signed = {"inner": "slope", "inner_kw": {"form": "signed"}}
    runs = [
        *walk_runs("slope", SEP_HIGH, score_kw=ABS),
        *walk_runs("slope", MIXED, score_kw={"form": "signed"}),
        *walk_runs("inverted", SEP_LOW, score_kw=inv_abs),
        *walk_runs("rnd", SEP_HIGH),
        *walk_runs("inverted", SEP_LOW, score_kw={"inner": "rnd", "inner_kw": {}}),
        *walk_runs(
            "inverted", SEP_LOW, score_kw=inv_signed, p=0.2
        ),  # no partner at 0.2
    ]
    rows = contrasts(arm_rounds(runs, None), family="score_vs_inverted")
    assert len(rows) == 3
    row = one_row(rows, a_arm="maze/walk[p_task=0.5]/slope[form=abs]")
    assert row["b_arm"] == (
        "maze/walk[p_task=0.5]/inverted[inner=slope,inner_kw={form=abs}]"
    )
    assert row["mean_diff"] == pytest.approx(0.6)  # x minus inverted(x)
    plain = one_row(rows, a_arm="maze/walk[p_task=0.5]/rnd")
    assert plain["b_arm"] == "maze/walk[p_task=0.5]/inverted[inner=rnd,inner_kw={}]"
    lonely = one_row(rows, a_arm=None)
    assert lonely["b_arm"] == (
        "maze/walk[p_task=0.2]/inverted[inner=slope,inner_kw={form=signed}]"
    )
    assert lonely["verdict"] == "not tested" and "no arm" in lonely["reason"]


def test_p_task_contrast_compares_each_value_with_one_half():
    runs = [
        *walk_runs("rnd", SEP_LOW),
        *walk_runs("rnd", SEP_HIGH, p=0.2),
        *walk_runs("rnd", MIXED, p=0.8),
        *walk_runs("random", SEP_HIGH, p=0.2),  # no p_task=0.5 arm with this score
        *uniform_runs(MIXED),  # no p_task: no row
    ]
    rows = contrasts(arm_rounds(runs, None), family="p_task")
    assert len(rows) == 3
    row = one_row(rows, a_arm="maze/walk[p_task=0.2]/rnd")
    assert row["b_arm"] == "maze/walk[p_task=0.5]/rnd"
    assert (row["contrast"], row["a_value"], row["b_value"]) == ("p_task", "0.2", "0.5")
    assert row["mean_diff"] == pytest.approx(0.6)
    assert one_row(rows, a_arm="maze/walk[p_task=0.8]/rnd")["b_arm"] == row["b_arm"]
    lonely = one_row(rows, a_arm="maze/walk[p_task=0.2]/random")
    assert lonely["b_arm"] is None and lonely["verdict"] == "not tested"


def test_method_setting_contrast_is_against_the_first_listed_round_zero_value():
    post = {"post_reward": "count"}

    def vc(count: str, aucs: Sequence[float], p: float = 0.5) -> list[RunRecord]:
        kw = {"count": count, "p_task": p}
        return arm_runs(
            "visited_count", "visit_count", aucs, method_kw=kw, score_kw=post
        )

    runs = [
        *vc("neighbour", SEP_LOW),
        *vc("embedding", SEP_HIGH),
        *vc("lineage_depth", MIXED),
        *vc("embedding", SEP_HIGH, p=0.2),  # no `neighbour` arm at p_task=0.2
        *walk_runs("rnd", MIXED),  # only p_task: no row
    ]
    rows = contrasts(arm_rounds(runs, None), family="method_setting")
    assert len(rows) == 3
    arm = "maze/visited_count[count={},p_task=0.5]/visit_count[post_reward=count]"
    row = one_row(rows, a_arm=arm.format("embedding"))
    assert row["b_arm"] == arm.format("neighbour")
    assert (row["contrast"], row["a_value"], row["b_value"]) == (
        "count",
        "embedding",
        "neighbour",
    )
    assert row["mean_diff"] == pytest.approx(0.6)
    assert one_row(rows, a_arm=arm.format("lineage_depth"))["b_value"] == "neighbour"
    lonely = one_row(rows, a_arm=arm.replace("0.5", "0.2").format("embedding"))
    assert lonely["b_arm"] is None and lonely["verdict"] == "not tested"


def test_contrasts_rejects_an_unknown_family():
    with pytest.raises(ValueError, match="family"):
        contrasts([], family="seed")  # pyright: ignore[reportArgumentType] # the bad value under test


def test_contrast_claim_needs_the_sweep_finished():
    """Final round, authoritative statuses, both arms live: still no claim while the sweep
    runs (an `active` arm's k can grow)."""
    final = [*walk_runs("slope", SEP_LOW, score_kw=ABS), *walk_runs("random", SEP_HIGH)]
    rows = arm_rounds(final, state_of(final))
    (unfinished,) = contrasts(rows, family="score_vs_random")
    assert (unfinished["verdict"], unfinished["statuses"]) == ("worse", "authoritative")
    assert unfinished["claim"] is False
    (explicit,) = contrasts(rows, family="score_vs_random", sweep_finished=False)
    assert explicit["claim"] is False
    (finished,) = contrasts(rows, family="score_vs_random", sweep_finished=True)
    assert finished["claim"] is True
