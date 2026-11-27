"""Question tables (design spec 6.3, Q2-Q9) and the `analyse` entry, on hand-built runs."""

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from resetsweep.results import questions
from resetsweep.results.analysis import arm_rounds, leaderboards
from resetsweep.results.inference import BootstrapUndefined, diff_of_means_ci
from resetsweep.results.questions import (
    CI_NOTE_WIDE,
    DENSE_MARGIN,
    USD_BASIS,
    analyse,
    contrasts,
    cost,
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
from resetsweep.results.records import RunRecord, Status, labels
from resetsweep.results.store import (
    connect,
    read_result_tables,
    read_snapshot,
    replace_progress,
    upsert_runs,
    write_snapshot,
)

HALF = {"p_task": 0.5}
ABS = {"form": "abs"}
SEP_HIGH = [0.7, 0.8, 0.9]  # completely above SEP_LOW: exact p = 2/20 = 0.1
SEP_LOW = [0.1, 0.2, 0.3]
MIXED = [0.1, 0.5, 0.9]
SNAPSHOT = {
    "taken_at": "2026-11-27T10:00:00Z",
    "sweep_finished": False,
    "statuses_authoritative": False,
}


def _run(
    method: str = "uniform",
    score: str | None = None,
    *,
    task: str = "maze",
    task_kw: Mapping[str, Any] | None = None,
    method_kw: Mapping[str, Any] | None = None,
    score_kw: Mapping[str, Any] | None = None,
    round: int = 2,
    seed: int = 0,
    auc: float = 0.5,
    final: float | None = None,
    status: Status = "ok",
    wall_s: float | None = None,
    steps_per_s: float | None = None,
    env_steps_train: float | None = None,
    env_steps_walk: float | None = None,
    summary: Mapping[str, Any] | None = None,
    error: str | None = None,
) -> RunRecord:
    """One sweep run. Labels come from the real label code, so pairs are found as in the data."""
    config = {
        "task": task,
        "task_kw": dict(task_kw or {}),
        "method": method,
        "method_kw": dict(method_kw or {}),
        "score": score,
        "score_kw": dict(score_kw or {}),
    }
    group, config_label, arm_label = labels(config)
    ok = status == "ok"
    return RunRecord(
        wandb_id=f"{arm_label}@r{round}s{seed}",
        name=arm_label,
        state="running" if status == "running" else "finished",
        created_at="2026-11-26T00:00:00Z",
        kind="sweep",
        task=task,
        task_kw=json.dumps(config["task_kw"], sort_keys=True),
        method=method,
        method_kw=json.dumps(config["method_kw"], sort_keys=True),
        score=score,
        score_kw=json.dumps(config["score_kw"], sort_keys=True),
        group_label=group,
        config_label=config_label,
        arm_label=arm_label,
        arm_id=f"{arm_label}@r{round}",
        seed=seed,
        base_seed=seed % 1000,
        attempt=seed // 1000,
        step_budget=3**round,
        round=round,
        status=status,
        status_source="inferred" if error is None else "state",
        auc=auc if ok else None,
        final_success=(auc if final is None else final) if ok else None,
        reached_reward=float(auc > 0) if ok else None,
        steps_to_first_reward=None,
        ever_succeeded_share=None,
        env_steps_total=None,
        env_steps_train=env_steps_train,
        env_steps_walk=env_steps_walk,
        env_steps_screen=None,
        env_steps_scout=None,
        wall_s=wall_s,
        steps_per_s=steps_per_s,
        arm_id_verified=True,
        auc_verified=None,
        config_json="{}",
        summary_json=json.dumps(dict(summary or {})),
        error=error,
    )


def _arm(
    method: str, score: str | None, aucs: Sequence[float], **kw: Any
) -> list[RunRecord]:
    """One ok run per AUC, seeds 0, 1, 2, ..."""
    return [_run(method, score, seed=s, auc=a, **kw) for s, a in enumerate(aucs)]


def _uniform(aucs: Sequence[float], **kw: Any) -> list[RunRecord]:
    return _arm("uniform", None, aucs, **kw)


def _walk(
    score: str, aucs: Sequence[float], *, p: float = 0.5, **kw: Any
) -> list[RunRecord]:
    return _arm("walk", score, aucs, method_kw={"p_task": p}, **kw)


def _state(
    runs: Sequence[RunRecord], overrides: Mapping[str, str] | None = None
) -> dict[str, tuple[str, int]]:
    """Every arm `final` unless its label is in `overrides`, at the furthest round it ran."""
    rung: dict[str, int] = {}
    for r in runs:
        assert r.arm_label is not None and r.round is not None
        rung[r.arm_label] = max(rung.get(r.arm_label, 0), r.round)
    out: dict[str, tuple[str, int]] = {}
    for r in runs:
        assert r.arm_id is not None and r.arm_label is not None
        status = (overrides or {}).get(r.arm_label, "final")
        out[r.arm_id] = (status, rung[r.arm_label])
    return out


def _final(
    runs: Sequence[RunRecord], arm_status: Mapping[str, tuple[str, int]] | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(final-round leaderboard, arm rounds)."""
    rows = arm_rounds(runs, arm_status)
    board = leaderboards(rows, round=2, statuses_authoritative=arm_status is not None)
    return board, rows


def _one(rows: Sequence[dict[str, Any]], **where: Any) -> dict[str, Any]:
    found = [r for r in rows if all(r[k] == v for k, v in where.items())]
    assert len(found) == 1, f"{len(found)} rows match {where}"
    return found[0]


# --- contrasts ----------------------------------------------------------------------------------


def test_contrast_pairs_only_differ_in_one_field():
    runs = [
        *_walk("slope", SEP_HIGH, score_kw=ABS),
        *_walk("random", SEP_LOW),
        *_walk("slope", SEP_HIGH, score_kw=ABS, p=0.2),  # no random at p_task=0.2
        *_walk("random", SEP_LOW, task="maze_trap"),  # another group
        *_arm("ball", "random", SEP_LOW, method_kw=HALF),  # another method
        *_arm("own_success", "steps_to_reward", SEP_HIGH, method_kw=HALF),
    ]
    rows = contrasts(arm_rounds(runs, None), family="score_vs_random")
    assert len(rows) == 2  # own_success never gets a `random` arm: no row
    paired = _one(rows, a_arm="maze/walk[p_task=0.5]/slope[form=abs]")
    assert paired["b_arm"] == "maze/walk[p_task=0.5]/random"
    assert (paired["contrast"], paired["a_value"], paired["b_value"]) == (
        "score",
        "slope[form=abs]",
        "random",
    )
    assert paired["family"] == "score_vs_random"
    assert paired["group"] == "maze"
    lonely = _one(rows, a_arm="maze/walk[p_task=0.2]/slope[form=abs]")
    assert lonely["b_arm"] is None
    assert lonely["verdict"] == "not tested"
    assert "no `random`" in lonely["reason"]
    assert lonely["p_perm"] is None and lonely["k"] is None


def test_contrast_tested_pair_carries_every_statistic():
    runs = [*_walk("slope", SEP_HIGH, score_kw=ABS), *_walk("random", SEP_LOW)]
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
    final = [*_walk("slope", SEP_LOW, score_kw=ABS), *_walk("random", SEP_HIGH)]
    (row,) = contrasts(arm_rounds(final, _state(final)), family="score_vs_random")
    assert (row["verdict"], row["statuses"], row["claim"]) == (
        "worse",
        "authoritative",
        True,
    )
    early = [
        *_walk("slope", SEP_HIGH, score_kw=ABS, round=1),
        *_walk("random", SEP_LOW, round=1),
    ]
    (row,) = contrasts(arm_rounds(early, _state(early)), family="score_vs_random")
    assert (row["verdict"], row["evidence"], row["claim"]) == (
        "better",
        "suggestive",
        False,
    )


def test_contrast_untested_below_three_common_seeds():
    runs = [
        *_walk("slope", [0.9, 0.8, 0.7, 0.6, 0.5], score_kw=ABS),
        *_walk("random", [0.1, 0.3]),
        *_walk("slope", [0.4], score_kw=ABS, round=0),
        *_walk("random", [0.2], round=0),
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
        *_walk("slope", [0.9, 0.9], score_kw=ABS),  # round 2: only 2 seeds
        *_walk("random", [0.1, 0.1, 0.1]),
        *_walk("slope", SEP_HIGH, score_kw=ABS, round=1),
        *_walk("random", SEP_LOW, round=1),
    ]
    (row,) = contrasts(arm_rounds(runs, None), family="score_vs_random")
    assert row["round"] == 1
    assert row["evidence"] == "suggestive"
    assert row["a_aucs_k"] == SEP_HIGH  # round 1 values only: rounds never mix
    assert row["verdict"] == "better"


def test_contrast_with_no_common_round_says_so():
    runs = [
        *_walk("slope", SEP_HIGH, score_kw=ABS, round=1),
        *_walk("random", SEP_LOW, round=0),
    ]
    (row,) = contrasts(arm_rounds(runs, None), family="score_vs_random")
    assert row["verdict"] == "not tested"
    assert "no round" in row["reason"]
    assert row["round"] is None and row["a_iqm"] is None and row["evidence"] is None


def test_contrast_bh_family_is_per_group_and_round_without_no_signal_pairs():
    zeros = [0.0, 0.0, 0.0]
    runs = [
        # maze: two tested pairs at round 2 -> 0.1 * 2 / 1 = 0.2: not rejected.
        *_walk("random", SEP_LOW),
        *_walk("slope", SEP_HIGH, score_kw=ABS),
        *_walk("rnd", MIXED),
        # maze_trap: one tested pair; the all-zero pair is not in the family.
        *_walk("random", SEP_LOW, task="maze_trap"),
        *_walk("slope", SEP_HIGH, score_kw=ABS, task="maze_trap"),
        *_arm("ball", "random", zeros, task="maze_trap", method_kw=HALF),
        *_arm("ball", "rnd", zeros, task="maze_trap", method_kw=HALF),
        # maze_narrow: one pair tested at round 2, another only at round 1.
        *_walk("random", SEP_LOW, task="maze_narrow"),
        *_walk("slope", SEP_HIGH, score_kw=ABS, task="maze_narrow"),
        *_arm("ball", "random", MIXED, task="maze_narrow", method_kw=HALF, round=1),
        *_arm("ball", "rnd", MIXED, task="maze_narrow", method_kw=HALF, round=1),
    ]
    rows = contrasts(arm_rounds(runs, None), family="score_vs_random")
    maze = _one(rows, a_arm="maze/walk[p_task=0.5]/slope[form=abs]")
    assert maze["p_perm"] == pytest.approx(0.1)
    assert maze["p_bh"] == pytest.approx(0.2)
    assert maze["verdict"] == "no clear difference"
    trap = _one(rows, a_arm="maze_trap/walk[p_task=0.5]/slope[form=abs]")
    assert trap["p_bh"] == pytest.approx(0.1)
    assert trap["verdict"] == "better"
    silent = _one(rows, a_arm="maze_trap/ball[p_task=0.5]/rnd")
    assert silent["verdict"] == "no signal"
    assert silent["p_perm"] == 1.0 and silent["p_bh"] is None
    narrow = _one(rows, a_arm="maze_narrow/walk[p_task=0.5]/slope[form=abs]")
    assert narrow["p_bh"] == pytest.approx(0.1)  # the round-1 pair is another family
    assert _one(rows, a_arm="maze_narrow/ball[p_task=0.5]/rnd")["round"] == 1


def test_inverted_pairs_by_inner_score_and_kw():
    inv_abs = {"inner": "slope", "inner_kw": {"form": "abs"}}
    inv_signed = {"inner": "slope", "inner_kw": {"form": "signed"}}
    runs = [
        *_walk("slope", SEP_HIGH, score_kw=ABS),
        *_walk("slope", MIXED, score_kw={"form": "signed"}),
        *_walk("inverted", SEP_LOW, score_kw=inv_abs),
        *_walk("rnd", SEP_HIGH),
        *_walk("inverted", SEP_LOW, score_kw={"inner": "rnd", "inner_kw": {}}),
        *_walk("inverted", SEP_LOW, score_kw=inv_signed, p=0.2),  # no partner at 0.2
    ]
    rows = contrasts(arm_rounds(runs, None), family="score_vs_inverted")
    assert len(rows) == 3
    row = _one(rows, a_arm="maze/walk[p_task=0.5]/slope[form=abs]")
    assert row["b_arm"] == (
        "maze/walk[p_task=0.5]/inverted[inner=slope,inner_kw={form=abs}]"
    )
    assert row["mean_diff"] == pytest.approx(0.6)  # x minus inverted(x)
    plain = _one(rows, a_arm="maze/walk[p_task=0.5]/rnd")
    assert plain["b_arm"] == "maze/walk[p_task=0.5]/inverted[inner=rnd,inner_kw={}]"
    lonely = _one(rows, a_arm=None)
    assert lonely["b_arm"] == (
        "maze/walk[p_task=0.2]/inverted[inner=slope,inner_kw={form=signed}]"
    )
    assert lonely["verdict"] == "not tested" and "no arm" in lonely["reason"]


def test_p_task_contrast_compares_each_value_with_one_half():
    runs = [
        *_walk("rnd", SEP_LOW),
        *_walk("rnd", SEP_HIGH, p=0.2),
        *_walk("rnd", MIXED, p=0.8),
        *_walk("random", SEP_HIGH, p=0.2),  # no p_task=0.5 arm with this score
        *_uniform(MIXED),  # no p_task: no row
    ]
    rows = contrasts(arm_rounds(runs, None), family="p_task")
    assert len(rows) == 3
    row = _one(rows, a_arm="maze/walk[p_task=0.2]/rnd")
    assert row["b_arm"] == "maze/walk[p_task=0.5]/rnd"
    assert (row["contrast"], row["a_value"], row["b_value"]) == ("p_task", "0.2", "0.5")
    assert row["mean_diff"] == pytest.approx(0.6)
    assert _one(rows, a_arm="maze/walk[p_task=0.8]/rnd")["b_arm"] == row["b_arm"]
    lonely = _one(rows, a_arm="maze/walk[p_task=0.2]/random")
    assert lonely["b_arm"] is None and lonely["verdict"] == "not tested"


def test_method_setting_contrast_is_against_the_first_listed_round_zero_value():
    post = {"post_reward": "count"}

    def vc(count: str, aucs: Sequence[float], p: float = 0.5) -> list[RunRecord]:
        kw = {"count": count, "p_task": p}
        return _arm("visited_count", "visit_count", aucs, method_kw=kw, score_kw=post)

    runs = [
        *vc("neighbour", SEP_LOW),
        *vc("embedding", SEP_HIGH),
        *vc("lineage_depth", MIXED),
        *vc("embedding", SEP_HIGH, p=0.2),  # no `neighbour` arm at p_task=0.2
        *_walk("rnd", MIXED),  # only p_task: no row
    ]
    rows = contrasts(arm_rounds(runs, None), family="method_setting")
    assert len(rows) == 3
    arm = "maze/visited_count[count={},p_task=0.5]/visit_count[post_reward=count]"
    row = _one(rows, a_arm=arm.format("embedding"))
    assert row["b_arm"] == arm.format("neighbour")
    assert (row["contrast"], row["a_value"], row["b_value"]) == (
        "count",
        "embedding",
        "neighbour",
    )
    assert row["mean_diff"] == pytest.approx(0.6)
    assert _one(rows, a_arm=arm.format("lineage_depth"))["b_value"] == "neighbour"
    lonely = _one(rows, a_arm=arm.replace("0.5", "0.2").format("embedding"))
    assert lonely["b_arm"] is None and lonely["verdict"] == "not tested"


def test_contrasts_rejects_an_unknown_family():
    with pytest.raises(ValueError, match="family"):
        contrasts([], family="seed")  # pyright: ignore[reportArgumentType] # the bad value under test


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
        *_uniform(uniform, task="claw"),
        *_walk("rnd", good, task="claw"),
        *_walk("random", bad, task="claw"),
        *_uniform(uniform, task="arm_dense"),
        *_walk("rnd", [0.5, 0.6, 0.7, 0.8], task="arm_dense"),
        *_arm("ball", "rnd", [0.5, 0.6], task="arm_dense", method_kw=HALF),  # k = 2
        *_walk("rnd", good, task="pendulum_dense"),  # no uniform in the group
        *_uniform(uniform),
        *_walk("rnd", good),  # maze is not a dense task
    ]
    board, _ = _final(runs, _state(runs))
    rows = dense_check(board)
    assert {r["group"] for r in rows} == {"claw", "arm_dense", "pendulum_dense"}
    assert all(r["method"] != "uniform" for r in rows)
    ok = _one(rows, arm="claw/walk[p_task=0.5]/rnd")
    assert (ok["ci_low"], ok["ci_high"]) == diff_of_means_ci(good, uniform)
    assert ok["ci_low"] >= -0.05
    assert ok["verdict"] == "doesn't hurt"
    assert ok["mean_diff_vs_uniform"] == pytest.approx(0.01)
    assert (ok["k"], ok["evidence"], ok["statuses"]) == (3, "claim", "authoritative")
    assert ok["margin"] == -0.05
    assert ok["claim"] is True
    hurt = _one(rows, arm="claw/walk[p_task=0.5]/random")
    assert hurt["ci_high"] < -0.05 and hurt["verdict"] == "hurts"
    # arm_dense: the group's common k is 2 (the ball arm), so nothing is tested there.
    few = _one(rows, arm="arm_dense/walk[p_task=0.5]/rnd")
    assert few["k"] == 2
    assert few["verdict"] == "not tested" and few["ci_low"] is None
    assert "fewer than 3" in few["reason"]
    assert few["claim"] is False
    lost = _one(rows, arm="pendulum_dense/walk[p_task=0.5]/rnd")
    assert lost["verdict"] == "not tested" and "uniform" in lost["reason"]


def test_dense_check_under_inferred_statuses_is_not_a_claim():
    runs = [*_uniform(SEP_LOW, task="claw"), *_walk("rnd", SEP_HIGH, task="claw")]
    board, _ = _final(runs)
    (row,) = dense_check(board)
    assert row["verdict"] == "doesn't hurt"
    assert (row["statuses"], row["claim"]) == ("inferred", False)


# --- pruning audit ------------------------------------------------------------------------------


def test_pruning_audit_constant_side_is_null_with_reason():
    runs = [
        # round 0: all zero (constant); round 1 varies.
        *[r for s in ("rnd", "random", "slope") for r in _walk(s, [0.0], round=0)],
        *_walk("rnd", [0.1], round=1),
        *_walk("random", [0.2], round=1),
        *_walk("slope", [0.3], round=1),
        *_walk("rnd", [0.5], round=2),
        *_walk("random", [0.4], round=2),  # only two arms in both r1 and r2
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
            *_walk("rnd", [a], round=round),
            *_walk("random", [b], round=round),
            *_walk("slope", [c], round=round),
        ]

    runs = [
        *three(0.1, 0.2, 0.3, 0),
        *three(0.1, 0.3, 0.2, 1),
        *three(0.3, 0.2, 0.1, 2),
        *_uniform([0.2, 0.4, 0.6]),
        *_uniform([0.05], round=0),
        *_walk("rnd", [0.99], p=0.2),  # final only: in no correlation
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


# --- cost ---------------------------------------------------------------------------------------


def _cost_runs() -> list[RunRecord]:
    return [
        _run("walk", "rnd", method_kw=HALF, wall_s=30.0, steps_per_s=100.0,
             env_steps_train=10.0, env_steps_walk=4.0),
        _run("walk", "random", method_kw=HALF, wall_s=10.0, steps_per_s=300.0,
             env_steps_train=10.0, env_steps_walk=2.0),
        _run("walk", "rnd", method_kw=HALF, seed=1, round=0, wall_s=20.0,
             steps_per_s=200.0, env_steps_train=5.0),
        _run("uniform", wall_s=40.0, steps_per_s=400.0, env_steps_train=20.0),
        _run("uniform", seed=1, status="not_ok", error="RuntimeError('boom')"),
        _run("uniform", seed=2, status="not_ok", error="RuntimeError('boom')"),
        _run("uniform", seed=3, status="not_ok"),
        _run("uniform", seed=4, status="running"),
    ]  # fmt: skip


PROGRESS: list[tuple[int, str, float | None]] = [
    (1, "spent_usd", 5.0),
    (1, "calibration_usd", 1.0),
    (7, "spent_usd", 11.0),
    (7, "calibration_usd", 1.0),
    (7, "arms/active", 3.0),
    (9, "spent_usd", None),
]


def test_cost_shares_sum_to_one():
    rows = cost(_cost_runs(), SNAPSHOT, PROGRESS)
    for kind in ("method", "score"):
        part = [r for r in rows if r["kind"] == kind]
        assert sum(r["worker_share"] for r in part) == pytest.approx(1.0)
        assert sum(r["attributed_usd"] for r in part) == pytest.approx(10.0)  # 11 - 1
        assert sum(r["worker_s"] for r in part) == pytest.approx(100.0)


def test_cost_per_method_and_score():
    rows = cost(_cost_runs(), SNAPSHOT, PROGRESS)
    walk = _one(rows, kind="method", key="walk")
    assert walk["n_runs"] == 3 and walk["n_runs_timed"] == 3
    assert walk["worker_s"] == pytest.approx(60.0)
    assert walk["worker_share"] == pytest.approx(0.6)
    assert walk["attributed_usd"] == pytest.approx(6.0)
    assert walk["usd_basis"] == USD_BASIS
    assert USD_BASIS.startswith("approximate (by worker time)")
    assert walk["sweep_spend_usd"] == pytest.approx(10.0)
    assert walk["spend_step"] == 7  # the last step with a value
    assert walk["spend_as_of"] == "2026-11-27T10:00:00Z"
    assert walk["sweep_finished"] is False
    assert walk["env_steps_train"] == pytest.approx(25.0)
    assert walk["env_steps_walk"] == pytest.approx(6.0)
    assert walk["steps_per_s_median"] == pytest.approx(200.0)
    assert walk["n_steps_per_s"] == 3
    uniform = _one(rows, kind="method", key="uniform")
    assert uniform["n_runs"] == 5 and uniform["n_runs_timed"] == 1
    assert uniform["worker_share"] == pytest.approx(0.4)
    assert _one(rows, kind="score", key="rnd")["worker_s"] == pytest.approx(50.0)
    assert _one(rows, kind="score", key="-")["worker_s"] == pytest.approx(40.0)


def test_cost_lists_runs_that_are_not_ok_by_status_and_error():
    rows = [r for r in cost(_cost_runs(), SNAPSHOT, PROGRESS) if r["kind"] == "not_ok"]
    assert len(rows) == 3
    boom = _one(rows, status="not_ok", error="RuntimeError('boom')")
    assert boom["n_runs"] == 2 and boom["status_source"] == "state"
    unknown = _one(rows, status="not_ok", error=None)
    assert unknown["n_runs"] == 1 and unknown["status_source"] == "inferred"
    assert _one(rows, status="running")["n_runs"] == 1


def test_cost_without_spend_has_no_usd_and_says_why():
    rows = cost(_cost_runs(), SNAPSHOT, [])
    walk = _one(rows, kind="method", key="walk")
    assert walk["attributed_usd"] is None and walk["sweep_spend_usd"] is None
    assert "spent_usd" in walk["usd_note"]
    assert walk["worker_share"] == pytest.approx(0.6)


# --- overall ------------------------------------------------------------------------------------


def _overall_runs() -> list[RunRecord]:
    high5, low5 = [0.6, 0.7, 0.8, 0.9, 1.0], [0.1, 0.2, 0.3, 0.4, 0.5]
    return [
        # maze: rnd is the best arm (normalised 1) and better.
        *_uniform(low5),
        *_walk("rnd", high5),
        *_walk("random", [0.3, 0.4, 0.5, 0.6, 0.8]),
        *_walk("slope", [0.2], score_kw=ABS, round=0),  # ended at round 0
        # maze_trap: rnd halfway (and overlapping uniform), ball/rnd best.
        *_uniform([0.2, 0.2, 0.2], task="maze_trap"),
        *_walk("rnd", [0.1, 0.4, 0.7], task="maze_trap"),
        *_arm("ball", "rnd", [0.6, 0.6, 0.6], task="maze_trap", method_kw=HALF),
        *_walk("slope", [0.2], score_kw=ABS, round=1, task="maze_trap"),
        # maze_narrow: no uniform -> anchorless.
        *_walk("rnd", high5, task="maze_narrow"),
        # maze_coinflip: uniform is the best -> unscaled.
        *_uniform(high5, task="maze_coinflip"),
        *_walk("rnd", low5, task="maze_coinflip"),
    ]


def test_overall_excludes_anchorless_and_unscaled_groups():
    runs = _overall_runs()
    board, rows = _final(runs, _state(runs))
    row = _one(overall(board, rows), config="walk[p_task=0.5]/rnd")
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
    board, rows = _final(solo_runs, _state(solo_runs))
    solo = _one(overall(board, rows), config="walk[p_task=0.5]/rnd")
    assert solo["n_groups_final"] == 2 and solo["n_groups_scaled"] == 0
    assert solo["iqm_normalised"] is None and solo["ci_low"] is None
    assert "no scaled group" in solo["ci_note"]


def test_overall_counts_verdicts_and_where_each_arm_ended():
    runs = _overall_runs()
    state = _state(
        runs,
        {
            "maze/walk[p_task=0.5]/slope[form=abs]": "pruned",
            "maze_trap/walk[p_task=0.5]/slope[form=abs]": "failed",
        },
    )
    board, rows = _final(runs, state)
    table = overall(board, rows)
    rnd = _one(table, config="walk[p_task=0.5]/rnd")
    assert (rnd["evidence"], rnd["statuses"]) == ("claim", "authoritative")
    assert rnd["n_groups_run"] == 4 and rnd["n_groups_not_run"] == 0
    assert rnd["better"] == 1  # maze: 5 v 5 separated, the only p below BH's reach
    assert rnd["worse"] == 1  # maze_coinflip, the only tested arm of its group
    assert rnd["provisional_better"] == 0 and rnd["provisional_worse"] == 0
    assert rnd["no_clear_difference"] == 1  # maze_trap: overlaps uniform
    assert rnd["not_compared"] == 1  # anchorless maze_narrow
    assert rnd["k_by_group"] == {
        "maze": 5,
        "maze_coinflip": 5,
        "maze_narrow": 5,
        "maze_trap": 3,
    }
    slope = _one(table, config="walk[p_task=0.5]/slope[form=abs]")
    assert slope["n_groups_run"] == 2 and slope["n_groups_not_run"] == 2
    assert slope["furthest_round_0"] == 1 and slope["furthest_round_1"] == 1
    assert slope["pruned_at_round_0"] == 1 and slope["pruned_at_round_1"] == 0
    assert slope["n_groups_final"] == 0 and slope["iqm_normalised"] is None
    uniform = _one(table, config="uniform/-")
    assert uniform["iqm_normalised"] == 0.0
    assert uniform["ci_low"] is None and "control" in uniform["ci_note"]
    assert uniform["not_compared"] == 3


def test_overall_under_inferred_statuses_counts_no_claims():
    runs = _overall_runs()
    board, rows = _final(runs)
    table = overall(board, rows)
    rnd = _one(table, config="walk[p_task=0.5]/rnd")
    assert rnd["statuses"] == "inferred"
    assert rnd["better"] == 0 and rnd["worse"] == 0
    assert rnd["provisional_better"] == 1 and rnd["provisional_worse"] == 1
    slope = _one(table, config="walk[p_task=0.5]/slope[form=abs]")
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
            *_uniform([0.10, 0.20, 0.30], task=task),
            *_walk("rnd", [0.11, 0.21, 0.31], task=task),
            *_walk("random", [0.0, 0.2, 0.25], task=task),
        ]
    board, rows = _final(runs, _state(runs))
    row = _one(overall(board, rows), config="walk[p_task=0.5]/random")
    assert row["iqm_normalised"] == pytest.approx(-5.0)
    assert row["ci_high"] - row["ci_low"] > 1.0
    assert row["ci_note"] == CI_NOTE_WIDE
    assert CI_NOTE_WIDE.startswith("wide: ")
    assert row["ci_low"] < 0.0  # outside [0, 1]: reported as computed, not clipped


def _two_scaled_groups() -> list[RunRecord]:
    return [
        *_uniform(SEP_LOW),
        *_walk("rnd", SEP_HIGH),
        *_uniform(SEP_LOW, task="maze_trap"),
        *_walk("rnd", SEP_HIGH, task="maze_trap"),
    ]


def test_overall_reports_why_an_interval_could_not_be_computed(
    monkeypatch: pytest.MonkeyPatch,
):
    def undefined(*args: Any, **kwargs: Any) -> tuple[float, float]:
        raise BootstrapUndefined("1500 of 2000 group-resamples skipped")

    monkeypatch.setattr(questions, "hierarchical_bootstrap_ci", undefined)
    runs = _two_scaled_groups()
    board, rows = _final(runs, _state(runs))
    row = _one(overall(board, rows), config="walk[p_task=0.5]/rnd")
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
    board, rows = _final(runs, _state(runs))
    with pytest.raises(ValueError, match="non-finite"):
        overall(board, rows)


def test_overall_says_when_an_interval_has_no_seed_uncertainty_in_it():
    # One seed per arm: resampling seeds changes nothing, so the interval is only the
    # spread between the two groups.
    runs = [
        *_uniform([0.2]),
        *_walk("rnd", [0.6]),
        *_walk("random", [0.4]),
        *_uniform([0.2], task="maze_trap"),
        *_walk("rnd", [0.6], task="maze_trap"),
        *_walk("random", [0.3], task="maze_trap"),
    ]
    board, rows = _final(runs, _state(runs))
    row = _one(overall(board, rows), config="walk[p_task=0.5]/random")
    assert row["iqm_normalised"] == pytest.approx(0.375)
    assert (row["ci_low"], row["ci_high"]) == pytest.approx((0.25, 0.5))
    assert "1 seed per arm in 2 of 2 groups" in row["ci_note"]
    full = _two_scaled_groups()
    board, rows = _final(full, _state(full))
    assert _one(overall(board, rows), config="walk[p_task=0.5]/rnd")["ci_note"] is None


def test_overall_needs_two_scaled_groups_for_an_interval():
    runs = [*_uniform(SEP_LOW), *_walk("rnd", SEP_HIGH)]
    board, rows = _final(runs, _state(runs))
    row = _one(overall(board, rows), config="walk[p_task=0.5]/rnd")
    assert row["iqm_normalised"] == 1.0 and row["n_groups_scaled"] == 1
    assert row["ci_low"] is None and "2 scaled groups" in row["ci_note"]


# --- method and score effect --------------------------------------------------------------------


def _effect_runs() -> list[RunRecord]:
    return [
        *_uniform([0.2, 0.2, 0.2]),
        *_walk("rnd", [0.6, 0.6, 0.6]),  # normalised 1
        *_walk("rnd", [0.4, 0.4, 0.4], p=0.2),  # 0.5
        *_walk("random", [0.3, 0.3, 0.3]),  # 0.25
        *_walk("slope", [0.1], score_kw=ABS, round=0),
        *_walk("slope", [0.1], score_kw=ABS, round=1),
        *_arm("ball", "rnd", [0.0], method_kw=HALF, round=0),
    ]


def test_method_effect_best_median_and_furthest_round_histogram():
    runs = _effect_runs()
    board, rows = _final(runs, _state(runs))
    table = method_effect(board, rows)
    walk = _one(table, group="maze", method="walk")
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
    ball = _one(table, group="maze", method="ball")
    assert ball["n_configs"] == 1 and ball["furthest_round_0"] == 1
    assert ball["n_final"] == 0
    assert ball["best_normalised"] is None and ball["best_arm"] is None


def test_score_effect_is_per_method_and_score_with_the_round_reached():
    runs = _effect_runs()
    board, rows = _final(runs, _state(runs))
    table = score_effect(board, rows)
    assert {r["method"] for r in table} == {"walk", "ball"}  # uniform takes no score
    rnd = _one(table, group="maze", method="walk", score_label="rnd")
    assert rnd["n_arms"] == 2 and rnd["n_final"] == 2
    assert rnd["furthest_round"] == 2
    assert rnd["best_arm"] == "maze/walk[p_task=0.5]/rnd"
    assert rnd["best_normalised"] == pytest.approx(1.0)
    assert rnd["best_n_iqm"] == 3
    assert rnd["best_verdict"] is not None
    assert (rnd["evidence"], rnd["statuses"]) == ("claim", "authoritative")
    slope = _one(table, group="maze", method="walk", score_label="slope[form=abs]")
    assert slope["score"] == "slope"
    assert slope["furthest_round"] == 1 and slope["n_final"] == 0
    assert slope["best_normalised"] is None
    ball = _one(table, group="maze", method="ball", score_label="rnd")
    assert ball["furthest_round"] == 0


# --- task variants ------------------------------------------------------------------------------


def test_task_variants_puts_one_config_side_by_side_per_round():
    lanes = {"lanes": 5}
    runs = [
        *_uniform([0.2, 0.2, 0.2]),
        *_walk("rnd", [0.6, 0.6, 0.6]),
        *_walk("random", [0.4, 0.4, 0.4]),  # not on the variant: no row
        *_uniform([0.1, 0.1, 0.1], task_kw=lanes),
        *_walk("rnd", [0.2, 0.2, 0.2], task_kw=lanes),
        *_uniform([0.3, 0.3, 0.3], task="claw"),  # a task with one group: no row
        *_walk("rnd", [0.3, 0.3, 0.3], task="claw"),
    ]
    board, _ = _final(runs, _state(runs))
    rows = task_variants(board)
    assert {(r["task"], r["group"], r["config"]) for r in rows} == {
        ("maze", "maze", "uniform/-"),
        ("maze", "maze[lanes=5]", "uniform/-"),
        ("maze", "maze", "walk[p_task=0.5]/rnd"),
        ("maze", "maze[lanes=5]", "walk[p_task=0.5]/rnd"),
    }
    row = _one(rows, group="maze[lanes=5]", config="walk[p_task=0.5]/rnd")
    assert row["round"] == 2 and row["evidence"] == "claim"
    assert row["statuses"] == "authoritative"
    assert row["normalised"] == pytest.approx(1.0)
    assert row["iqm_k"] == pytest.approx(0.2) and row["n_iqm"] == 3
    assert row["raw_diff_vs_uniform"] == pytest.approx(0.1)
    assert row["n_groups_with_config"] == 2


# --- diagnostics --------------------------------------------------------------------------------


def test_diagnostics_trap_against_twin_and_ic_metrics():
    def ic(never: float | None, entropy: float) -> dict[str, Any]:
        return {
            "ic/never_succeeded_share": never,
            "ic/sampling_entropy": entropy,
            "ic/worst_group_success": "NaN",
        }

    runs = [
        _run("walk", "rnd", method_kw=HALF, task="maze_trap", seed=0, auc=0.2,
             summary=ic(0.4, 1.0)),
        _run("walk", "rnd", method_kw=HALF, task="maze_trap", seed=1, auc=0.4,
             summary=ic(0.6, 3.0)),
        _run("walk", "rnd", method_kw=HALF, task="maze_trap", seed=2, status="not_ok",
             summary=ic(0.9, 9.0)),
        _run("walk", "rnd", method_kw=HALF, task="maze_trap_twin", seed=0, auc=0.7,
             summary=ic(None, 2.0)),
        _run("walk", "rnd", method_kw=HALF, task="maze_trap", round=1, auc=0.1),
        _run("walk", "random", method_kw=HALF, task="maze_trap", auc=0.3),  # no twin
        _run("walk", "rnd", method_kw=HALF, task="maze", auc=0.3, summary=ic(0.1, 1.0)),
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
    trap = _one(ics, group="maze_trap", config="walk[p_task=0.5]/rnd", round=2)
    assert trap["n_ok"] == 2  # the not-ok run's values are not used
    assert trap["never_succeeded_share_iqm"] == pytest.approx(0.5)
    assert trap["never_succeeded_share_n"] == 2
    assert trap["sampling_entropy_iqm"] == pytest.approx(2.0)
    assert trap["worst_group_success_iqm"] is None  # NaN in every run: no value, no NaN
    assert trap["worst_group_success_n"] == 0
    twin = _one(ics, group="maze_trap_twin", config="walk[p_task=0.5]/rnd", round=2)
    assert twin["never_succeeded_share_iqm"] is None
    assert twin["sampling_entropy_iqm"] == pytest.approx(2.0)


# --- funnel and metric agreement ----------------------------------------------------------------


def test_funnel_counts_expansion_arms_separately():
    runs = [
        *_walk("rnd", [0.1], round=0),
        *_walk("rnd", [0.1], round=1),
        *_walk("rnd", [0.1], round=2),
        *_walk("random", [0.1], round=0),
        *_walk("slope", [0.1], score_kw=ABS, round=0),
        *_walk("slope", [0.1], score_kw=ABS, round=1),
        *_walk("rnd", [0.1], p=0.2, round=1),  # added at round 1
        *_walk("rnd", [0.1], p=0.2, round=2),  # ... and carried on: not added at 2
        _run("walk", "rnd", method_kw={"p_task": 0.8}, round=1, status="not_ok"),
        *_walk("inverted", [0.1], score_kw={"inner": "rnd", "inner_kw": {}}),
        *_uniform([0.3], task="claw"),  # a dense group exists only at the final round
    ]
    rows = funnel(arm_rounds(runs, None))
    maze = _one(rows, group="maze")
    assert (maze["arms_r0"], maze["arms_r1"], maze["arms_r2"]) == (3, 4, 3)
    assert (maze["added_r1"], maze["added_r2"]) == (2, 1)
    claw = _one(rows, group="claw")
    assert (claw["arms_r0"], claw["arms_r1"], claw["arms_r2"]) == (0, 0, 1)
    assert (claw["added_r1"], claw["added_r2"]) == (0, 1)


def test_metric_agreement_flags_different_top_arms():
    def arm(
        score: str, aucs: Sequence[float], final: float, task: str
    ) -> list[RunRecord]:
        return [
            _run("walk", score, method_kw=HALF, task=task, seed=s, auc=a, final=final)
            for s, a in enumerate(aucs)
        ]

    def group(task: str, finals: Sequence[float]) -> list[RunRecord]:
        return [
            *[_run(task=task, seed=s, auc=0.2, final=finals[0]) for s in range(3)],
            *arm("rnd", [0.8, 0.8, 0.8], finals[1], task),
            *arm("random", [0.5, 0.5, 0.5], finals[2], task),
        ]

    runs = [
        *group("maze", [0.1, 0.5, 0.9]),  # AUC top: rnd; final-success top: random
        *group("maze_trap", [0.1, 0.9, 0.5]),  # both: rnd
        *group("maze_narrow", [0.4, 0.4, 0.4]),  # final success constant
        *_uniform([0.2, 0.2, 0.2], task="claw"),  # two arms only: no row
        *_walk("rnd", [0.5, 0.5, 0.5], task="claw"),
        *_walk("rnd", [0.5, 0.5, 0.5], task="arm_dense"),  # anchorless: no row
        *_walk("random", [0.4, 0.4, 0.4], task="arm_dense"),
        *_walk("slope", [0.3, 0.3, 0.3], score_kw=ABS, task="arm_dense"),
    ]
    board, rows = _final(runs, _state(runs))
    table = metric_agreement(board, rows)
    assert {r["group"] for r in table} == {"maze", "maze_trap", "maze_narrow"}
    maze = _one(table, group="maze")
    assert maze["n_arms"] == 3 and maze["k"] == 3
    assert maze["spearman"] == pytest.approx(0.5)  # AUC ranks 1,3,2 v final ranks 1,2,3
    assert maze["top_by_auc"] == "maze/walk[p_task=0.5]/rnd"
    assert maze["top_by_final_success"] == "maze/walk[p_task=0.5]/random"
    assert maze["disagree"] is True
    trap = _one(table, group="maze_trap")
    assert trap["spearman"] == pytest.approx(1.0) and trap["disagree"] is False
    flat = _one(table, group="maze_narrow")
    assert flat["spearman"] is None and "constant" in flat["reason"]
    assert flat["tied_top_final_success"] == 3
    assert flat["top_by_final_success"] is None  # no single top arm to name
    assert flat["top_by_auc"] == "maze_narrow/walk[p_task=0.5]/rnd"
    assert (
        flat["disagree"] is False
    )  # the AUC top arm is among the tied final-success tops


def test_metric_agreement_uses_the_seeds_behind_the_auc_iqm():
    # ball has 5 ok seeds but the group's common k is 3: only its first 3 finals count.
    runs = [
        *[_run(seed=s, auc=0.2, final=0.3) for s in range(3)],
        *[_run("walk", "rnd", method_kw=HALF, seed=s, auc=0.5, final=0.5) for s in range(3)],
        *[
            _run("ball", "rnd", method_kw=HALF, seed=s, auc=0.4, final=f)
            for s, f in enumerate([0.1, 0.1, 0.1, 1.0, 1.0])
        ],
    ]  # fmt: skip
    board, rows = _final(runs, _state(runs))
    (row,) = metric_agreement(board, rows)
    assert row["top_by_final_success"] == "maze/walk[p_task=0.5]/rnd"
    assert row["spearman"] == pytest.approx(0.5)  # AUC ranks 1,3,2 v final ranks 2,3,1


# --- analyse ------------------------------------------------------------------------------------

EXPECTED_TABLES = [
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
    "funnel",
    "metric_agreement",
]


def _analyse_runs() -> list[RunRecord]:
    return [
        *_uniform([0.1], round=0),
        *_walk("rnd", [0.2], round=0),
        *_walk("random", [0.0], round=0),
        *_uniform(SEP_LOW, round=1),
        *_walk("rnd", SEP_HIGH, round=1),
        *_uniform(SEP_LOW),
        *[
            _run("walk", "rnd", method_kw=HALF, seed=s, auc=a, wall_s=10.0)
            for s, a in enumerate(SEP_HIGH)
        ],
        *_uniform(SEP_LOW, task="claw"),
        *_walk("rnd", SEP_HIGH, task="claw"),
    ]


def _database(tmp_path: Path, *, authoritative: bool = False) -> Any:
    conn = connect(tmp_path / "s.sqlite")
    runs = _analyse_runs()
    upsert_runs(conn, runs)
    write_snapshot(
        conn,
        group="g",
        taken_at="2026-11-27T10:00:00Z",
        sweep_finished=False,
        statuses_authoritative=authoritative,
        code_commit="abc",
        counts={"sweep": len(runs)},
    )
    replace_progress(conn, [{"_step": 3, "spent_usd": 4.0, "calibration_usd": 1.0}])
    if authoritative:
        conn.executemany(
            "INSERT INTO state_arms (arm_id, arm_label, status, rung) VALUES (?, ?, ?, ?)",
            [(i, "", s, r) for i, (s, r) in _state(runs).items()],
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
    best = _one(tables["leaderboard_r2"], arm="maze/walk[p_task=0.5]/rnd")
    assert best["verdict"] == "better" and best["statuses"] == "inferred"
    assert _one(tables["overall"], config="walk[p_task=0.5]/rnd")["better"] == 0
    assert {r["family"] for r in tables["contrasts"]} == {"score_vs_random"}
    assert {r["group"] for r in tables["dense_check"]} == {"claw"}
    walk = _one(tables["cost_by_method"], key="walk")
    assert walk["attributed_usd"] == pytest.approx(3.0)
    assert {r["group"] for r in tables["funnel"]} == {"maze", "claw"}
    # Running it again replaces the tables.
    assert analyse(conn) == EXPECTED_TABLES
    assert len(read_result_tables(conn)["arm_rounds"]) == 9


def test_analyse_uses_the_state_statuses_when_they_were_applied(tmp_path: Path):
    conn = _database(tmp_path, authoritative=True)
    analyse(conn)
    tables = read_result_tables(conn)
    assert {r["statuses"] for r in tables["leaderboard_r2"]} == {"authoritative"}
    assert {r["status"] for r in tables["arm_rounds"]} == {"final"}
    assert _one(tables["overall"], config="walk[p_task=0.5]/rnd")["better"] == 2
    index = dict(conn.execute("SELECT name, description FROM res_index"))
    assert "statuses authoritative" in index["overall"]


def test_analyse_writes_the_cross_check_only_when_given_the_report(tmp_path: Path):
    conn = _database(tmp_path, authoritative=True)
    report = {"rank_rung": 2, "groups": []}
    names = analyse(conn, report=report)
    assert names == [*EXPECTED_TABLES, "cross_check"]
    problems = read_result_tables(conn)["cross_check"]
    assert sorted(p["problem"] for p in problems) == [
        "group claw is in the leaderboard but not in the report",
        "group maze is in the leaderboard but not in the report",
    ]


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
