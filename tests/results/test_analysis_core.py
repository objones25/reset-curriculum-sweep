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
from fixtures.payloads import LADDER, first_sweep_payload, rung0_payload
from result_factory import make_result

from resetsweep.results.analysis import (
    arm_rounds,
    check_against_report,
    cross_check,
    duplicate_training,
    leaderboards,
)
from resetsweep.results.paired import paired_power
from resetsweep.results.records import (
    RunKind,
    RunRecord,
    Status,
    SummarySchemaError,
    parse_run,
)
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
        summary_json=json.dumps(
            _first_sweep_summary(auc, reached, steps, ever) if ok else {}
        ),
    )


def _first_sweep_summary(
    auc: float, reached: float, steps: float | None, ever: float | None
) -> dict[str, float]:
    """What the first sweep's summary held for these values (schema v1); W&B drops NaN."""
    out = {"auc": auc, "reached_reward": reached}
    if steps is not None:
        out["steps_to_first_reward"] = steps
    if ever is not None:
        out["ever_succeeded_share"] = ever
    return out


def _seeds(
    config: str, aucs: Sequence[float], *, group: str = "maze", round: int = 2
) -> list[RunRecord]:
    """One ok run per AUC, seeds 0, 1, 2, ..."""
    return [
        _run(config, group=group, round=round, seed=s, auc=a)
        for s, a in enumerate(aucs)
    ]


def _board(
    runs: Sequence[RunRecord] = (),
    *,
    round: int = 2,
    arm_status: Mapping[str, tuple[str, int]] | None = None,
    uniform: Mapping[int, float] | None = None,
    arms: Mapping[str, Mapping[int, float]] | None = None,
) -> dict[str, dict[str, Any]]:
    """The leaderboard of `runs`, by arm label. `uniform` ({seed: AUC}) and `arms`
    ({method: {seed: AUC}}, scored by `rnd`) add ok runs of group `maze` at `round`."""
    runs = [
        *runs,
        *(
            _run(UNIFORM, round=round, seed=s, auc=a)
            for s, a in (uniform or {}).items()
        ),
        *(
            _run(f"{method}/rnd", round=round, seed=s, auc=a)
            for method, by_seed in (arms or {}).items()
            for s, a in by_seed.items()
        ),
    ]
    rows = leaderboards(
        arm_rounds(runs, arm_status),
        round=round,
        statuses_authoritative=arm_status is not None,
    )
    return {r["arm"]: r for r in rows}


def _row(board: Mapping[str, dict[str, Any]], method: str) -> dict[str, Any]:
    """The one leaderboard row of `method`."""
    (row,) = [r for r in board.values() if r["method"] == method]
    return row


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


def test_a_new_sweep_arm_round_reads_reached_success_and_states_its_schema():
    reached = rung0_payload(seed=0)
    missed = rung0_payload(seed=1)
    missed["summary"]["reached_success"] = 0.0
    del missed["summary"]["steps_to_first_success"]  # NaN, left out of the export
    runs = [parse_run(p, ladder=LADDER) for p in (reached, missed)]
    (row,) = arm_rounds(runs, None)
    assert row["summary_schema"] == "v2"
    assert row["reached_ok"] == [True, False]
    assert row["reached_share"] == pytest.approx(0.5)
    assert row["steps_to_first_reward_ok"] == [4096, None]
    assert row["ever_succeeded_share_ok"] == [None, None]
    assert row["pool_success_share_ok"] == [None, None]


def test_a_first_sweep_arm_round_states_schema_v1():
    (row,) = arm_rounds([parse_run(first_sweep_payload(), ladder=LADDER)], None)
    assert row["summary_schema"] == "v1"
    assert row["reached_ok"] == [True]
    assert row["steps_to_first_reward_ok"] == [4096]


def test_an_arm_round_mixing_summary_schemas_is_refused():
    runs = [
        parse_run(rung0_payload(seed=0), ladder=LADDER),
        parse_run(first_sweep_payload(seed=1), ladder=LADDER),
    ]
    with pytest.raises(SummarySchemaError, match="v1.*v2"):
        arm_rounds(runs, None)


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


def test_a_retry_is_scored_but_paired_only_with_the_same_seed():
    # Seed 1 failed and was retried as seed 1001; uniform ran seed 1 itself, so base 1 is
    # left out of the pairing and counted, while the arm's IQM uses all three ok seeds.
    runs = [
        _run("visited/-", seed=1001, auc=0.9),
        _run("visited/-", seed=2, auc=0.4),
        _run("visited/-", seed=1, status="not_ok"),
        _run("visited/-", seed=0, auc=0.2),
        *_seeds(UNIFORM, [0.1, 0.3]),
    ]
    row = _board(runs)["maze/visited/-"]
    assert (row["k"], row["seeds_used"], row["n_excluded_retries"]) == (1, [0], 1)
    assert (row["aucs_k"], row["uniform_aucs_k"]) == ([0.2], [0.1])
    assert row["n_iqm"] == 3
    assert row["aucs_iqm"] == [0.2, 0.4, 0.9]
    assert row["iqm_k"] == pytest.approx(0.5)
    assert row["seeds_total"] == 4
    assert row["seeds_ok"] == 3
    arm_row = _arm_row(arm_rounds(runs, None), "maze/visited/-", 2)
    assert arm_row["ok_seeds"] == [0, 2, 1001]
    assert arm_row["aucs_ok"] == [0.2, 0.4, 0.9]
    assert arm_row["seeds_total"] == 4


def test_two_ok_runs_of_one_arm_on_one_base_seed_are_an_error():
    runs = [
        _run("visited/-", seed=0, auc=0.2),
        _run("visited/-", seed=1000, auc=0.4),
        *_seeds(UNIFORM, [0.1]),
    ]
    with pytest.raises(ValueError, match="base seed 0"):
        _board(runs)


def test_an_arm_sharing_no_seed_with_uniform_has_no_comparison():
    g = _row(_board(uniform={200: 0.1}, arms={"ball": {201: 0.5, 202: 0.7}}), "ball")
    assert (g["k"], g["seeds_used"], g["aucs_k"], g["uniform_aucs_k"]) == (
        0,
        [],
        [],
        [],
    )
    assert (g["n_iqm"], g["iqm_k"]) == (2, pytest.approx(0.6))
    for key in ("mean_diff_vs_uniform", "raw_diff_vs_uniform", "p_perm", "min_p"):
        assert g[key] is None, key
    assert (g["prob_improvement"], g["power_1sd"], g["n_excluded_retries"]) == (
        None,
        None,
        0,
    )
    assert (g["verdict"], g["verdict_reason"]) == (
        "not tested",
        "0 paired seeds, 8 needed",
    )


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
    # Each arm keeps its own count: the one-seed arm lowers nobody else's.
    assert {a: r["k"] for a, r in board.items()} == {
        "maze/uniform/-": 3,
        "maze/visited/-": 3,
        "maze/walk/rnd": 1,
    }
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
    assert board["maze/walk/rnd"]["p_perm"] == 2 / 8  # paired: three equal differences
    assert board["maze/visited/-"]["p_perm"] == 1.0


def test_k_one_is_not_tested_and_the_ci_uses_the_arms_own_seeds():
    # Review Focus 5.
    runs = [
        *_seeds(UNIFORM, [0.2]),
        *_seeds("visited/-", [0.6, 0.7, 0.8, 0.9, 1.0]),
    ]
    board = _board(runs)
    row = board["maze/visited/-"]
    assert row["k"] == 1
    assert row["aucs_k"] == [0.6]
    assert (row["verdict"], row["verdict_reason"]) == (
        "not tested",
        "1 paired seeds, 8 needed",
    )
    assert (row["p_perm"], row["min_p"], row["power_1sd"]) == (1.0, 1.0, 0.0)
    assert row["p_bh"] is None
    assert (row["ci_low"], row["ci_high"]) == bootstrap_ci(
        np.array([0.6, 0.7, 0.8, 0.9, 1.0]), seed=0
    )
    assert row["group_flags"] == ["insufficient_seeds"]
    assert row["raw_diff_vs_uniform"] == pytest.approx(0.4)  # on the one paired seed
    assert row["normalised"] == 1.0
    assert board["maze/uniform/-"]["ci_low"] is None
    assert board["maze/uniform/-"]["verdict"] is None  # the control has no verdict
    assert board["maze/uniform/-"]["verdict_reason"] is None


def test_ci_is_the_bootstrap_of_all_the_arms_ok_seeds():
    runs = [
        *_seeds(UNIFORM, [0.1, 0.3]),
        *_seeds("visited/-", [0.2, 0.4, 0.9]),
    ]
    row = _board(runs)["maze/visited/-"]
    assert (row["ci_low"], row["ci_high"]) == bootstrap_ci(
        np.array([0.2, 0.4, 0.9]), seed=0
    )


def test_an_arm_is_scored_on_its_own_seeds_whatever_uniform_has():  # maze_narrow: AUDIT 3.24
    rows = _board(
        uniform={200: 0.0},
        arms={"genetic": {200: 0.97, 201: 0.6, 202: 0.7, 203: 0.8, 204: 0.75}},
    )
    g = _row(rows, "genetic")
    assert g["n_iqm"] == 5 and g["iqm_k"] == pytest.approx(0.75) and g["k"] == 1
    assert (g["verdict"], g["verdict_reason"]) == (
        "not tested",
        "1 paired seeds, 8 needed",
    )


def test_a_short_arm_changes_no_other_arms_score():
    full = {s: 0.1 * (s - 199) for s in range(200, 205)}
    alone = _row(_board(uniform=full, arms={"ball": dict(full)}), "ball")
    crowded = _board(uniform=full, arms={"ball": dict(full), "walk": {200: 0.9}})
    assert _row(crowded, "ball")["iqm_k"] == alone["iqm_k"]
    assert _row(crowded, "ball")["n_iqm"] == 5
    assert _row(crowded, "uniform")["n_iqm"] == 5


# --- leaderboards: verdicts ----------------------------------------------------------------------


def test_five_paired_seeds_give_a_difference_and_no_verdict():
    g = _row(
        _board(
            uniform={s: 0.0 for s in range(200, 205)},
            arms={"ball": {s: 0.8 for s in range(200, 205)}},
        ),
        "ball",
    )
    assert (
        g["mean_diff_vs_uniform"] == pytest.approx(0.8) == g["raw_diff_vs_uniform"]
        and g["min_p"] == 0.0625
    )
    assert (g["verdict"], g["verdict_reason"]) == (
        "not tested",
        "5 paired seeds, 8 needed",
    )


def test_the_leaderboard_keeps_every_column_the_dashboard_reads():  # D3
    g = _row(
        _board(
            uniform={s: 0.0 for s in range(200, 205)},
            arms={"ball": {s: 0.8 for s in range(200, 205)}},
        ),
        "ball",
    )
    assert {
        "rank",
        "k",
        "normalised",
        "raw_diff_vs_uniform",
        "prob_improvement",
        "p_bh",
        "verdict",
        "evidence",
        "statuses",
        "iqm_k",
    } <= g.keys()


def test_eight_paired_seeds_and_a_clear_effect_are_better():
    seeds = range(300, 308)
    g = _row(
        _board(
            uniform={s: 0.0 for s in seeds},
            arms={"ball": {s: 0.8 + 0.01 * (s % 3) for s in seeds}},
        ),
        "ball",
    )
    assert (
        (g["verdict"], g["verdict_reason"]) == ("better", None)
        and g["p_perm"] == 2 / 256
        and g["k"] == 8
    )


def test_a_tested_row_states_its_power():
    seeds = range(300, 308)
    g = _row(
        _board(
            uniform={s: 0.0 for s in seeds},
            arms={"ball": {s: 0.8 + 0.01 * (s % 3) for s in seeds}},
        ),
        "ball",
    )
    sd = float(np.std([0.8 + 0.01 * (s % 3) for s in seeds], ddof=1))
    assert g["min_p"] == 2 / 256
    assert g["power_1sd"] == paired_power(effect=sd, sd_diff=sd, n=8)
    assert g["power_1sd"] > 0.5
    assert g["n_excluded_retries"] == 0
    assert g["p_bh"] == 2 / 256  # a family of one
    assert g["evidence"] == "claim"


def test_equal_differences_have_no_spread_and_no_stated_power():
    seeds = range(300, 308)
    g = _row(
        _board(uniform={s: 0.0 for s in seeds}, arms={"ball": {s: 0.5 for s in seeds}}),
        "ball",
    )
    assert (g["power_1sd"], g["verdict"]) == (0.0, "better")


def test_eight_paired_seeds_below_uniform_are_worse():
    seeds = range(300, 308)
    g = _row(
        _board(
            uniform={s: 0.5 + 0.01 * (s % 3) for s in seeds},
            arms={"ball": {s: 0.1 for s in seeds}},
        ),
        "ball",
    )
    assert (g["verdict"], g["p_bh"], g["prob_improvement"]) == ("worse", 2 / 256, 0.0)


def test_differences_of_both_signs_are_no_clear_difference():
    seeds = range(300, 308)
    swing = [0.1, -0.1, 0.2, -0.2, 0.1, -0.1, 0.05, -0.04]
    g = _row(
        _board(
            uniform={s: 0.5 for s in seeds},
            arms={"ball": {s: 0.5 + d for s, d in zip(seeds, swing, strict=True)}},
        ),
        "ball",
    )
    assert g["p_bh"] > 0.10
    assert (g["verdict"], g["verdict_reason"]) == ("no clear difference", None)


def test_bh_family_is_per_group():
    seeds = range(300, 308)
    low = {s: 0.1 + 0.01 * (s % 3) for s in seeds}
    group_a = [
        *(_run(UNIFORM, seed=s, auc=a) for s, a in low.items()),
        *(_run("visited/-", seed=s, auc=0.8) for s in seeds),
    ]
    alone = _board(group_a)["maze/visited/-"]
    # Group B has many arms that do not differ from its uniform; they must not dilute group A.
    group_b = [
        *(_run(UNIFORM, group="arm_sparse", seed=s, auc=a) for s, a in low.items()),
        *(
            _run(config, group="arm_sparse", seed=s, auc=a)
            for config in ("visited/-", "walk/rnd", "ball/rnd", "genetic/rnd")
            for s, a in low.items()
        ),
    ]
    both = _board([*group_a, *group_b])
    assert both["maze/visited/-"]["p_perm"] == alone["p_perm"]
    assert both["maze/visited/-"]["p_bh"] == alone["p_bh"] == 2 / 256
    assert both["maze/visited/-"]["verdict"] == "better"


def test_bh_family_is_every_tested_arm_of_the_group_against_uniform():
    # Inside one group the family does grow: 2 tested arms -> the separated arm's p doubles.
    seeds = range(300, 308)
    low = {s: 0.1 + 0.01 * (s % 3) for s in seeds}
    board = _board(
        uniform=low,
        arms={"ball": {s: 0.8 for s in seeds}, "walk": dict(low)},
    )
    assert _row(board, "ball")["p_perm"] == 2 / 256
    assert _row(board, "ball")["p_bh"] == pytest.approx(4 / 256)
    assert _row(board, "walk")["p_bh"] == 1.0
    assert "p_perm" in _row(board, "uniform")
    assert _row(board, "uniform")["p_perm"] is None  # uniform is not in its own family


def test_bh_runs_only_over_arms_with_eight_paired_seeds():
    seeds = range(300, 308)
    low = {s: 0.1 + 0.01 * (s % 3) for s in seeds}
    alone = _row(_board(uniform=low, arms={"ball": {s: 0.8 for s in seeds}}), "ball")
    board = _board(
        uniform=low,
        arms={
            "ball": {s: 0.8 for s in seeds},
            "walk": {s: 0.9 for s in range(300, 305)},  # 5 paired seeds: not tested
            "genetic": {s: 0.1 for s in range(300, 307)},  # 7 paired seeds: not tested
        },
    )
    assert _row(board, "ball")["p_bh"] == alone["p_bh"] == 2 / 256
    for method, k in (("walk", 5), ("genetic", 7)):
        row = _row(board, method)
        assert row["p_perm"] is not None  # described ...
        assert row["p_bh"] is None  # ... but not in the family
        assert (row["verdict"], row["verdict_reason"]) == (
            "not tested",
            f"{k} paired seeds, 8 needed",
        )


def test_all_zero_both_sides_is_no_signal():
    seeds = range(300, 308)
    board = _board(
        uniform={s: 0.0 for s in seeds},
        arms={"visited": {s: 0.0 for s in seeds}, "walk": {s: 0.8 for s in seeds}},
    )
    row = _row(board, "visited")
    assert row["verdict"] == "no signal"
    assert row["verdict_reason"] == "every paired value is 0 on both sides"
    assert row["p_perm"] == 1.0  # shown, but no test was performed
    assert row["p_bh"] is None  # so it is not in the BH family
    assert row["prob_improvement"] == 0.5
    assert _row(board, "walk")["p_bh"] == 2 / 256
    assert _row(board, "walk")["verdict"] == "better"


def test_zero_arm_against_nonzero_uniform_is_not_no_signal():
    seeds = range(300, 308)
    board = _board(
        uniform={s: 0.5 + 0.01 * (s % 3) for s in seeds},
        arms={"visited": {s: 0.0 for s in seeds}},
    )
    assert _row(board, "visited")["verdict"] == "worse"


def test_round_one_with_three_seeds_is_suggestive_and_not_tested():
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2, 0.3], round=1),
        *_seeds("visited/-", [0.7, 0.8, 0.9], round=1),
    ]
    row = _board(runs, round=1)["maze/visited/-"]
    assert row["evidence"] == "suggestive"
    assert row["p_perm"] == 2 / 8
    assert (row["verdict"], row["verdict_reason"]) == (
        "not tested",
        "3 paired seeds, 8 needed",
    )


def test_round_one_with_eight_paired_seeds_is_tested():
    seeds = range(100, 108)
    g = _row(
        _board(
            round=1,
            uniform={s: 0.1 for s in seeds},
            arms={"ball": {s: 0.8 + 0.01 * (s % 3) for s in seeds}},
        ),
        "ball",
    )
    assert (g["evidence"], g["verdict"], g["p_bh"]) == ("suggestive", "better", 2 / 256)


def test_round_one_with_two_seeds_gets_no_verdict():
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2], round=1),
        *_seeds("visited/-", [0.7, 0.8, 0.9], round=1),
    ]
    row = _board(runs, round=1)["maze/visited/-"]
    assert row["k"] == 2
    assert row["verdict"] == "not tested"
    assert row["p_bh"] is None
    assert row["evidence"] == "suggestive"
    assert row["ci_low"] is not None  # its own three seeds get an interval


def test_final_round_with_two_seeds_gets_no_verdict_and_no_bh_entry():
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2]),
        *_seeds("visited/-", [0.7, 0.8]),
        *_seeds("walk/rnd", [0.3, 0.4, 0.5]),
    ]
    board = _board(runs)
    for arm in ("maze/visited/-", "maze/walk/rnd"):
        row = board[arm]
        assert row["k"] == 2
        assert (row["verdict"], row["verdict_reason"]) == (
            "not tested",
            "2 paired seeds, 8 needed",
        )
        assert row["p_bh"] is None
        assert row["evidence"] == "claim"
    assert board["maze/visited/-"]["prob_improvement"] == 1.0  # still described
    assert board["maze/visited/-"]["mean_diff_vs_uniform"] == pytest.approx(0.6)
    assert board["maze/walk/rnd"]["n_iqm"] == 3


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
    assert full["p_perm"] == 2 / 8
    assert full["verdict"] == "not tested"
    assert short["k"] == 1
    assert short["aucs_k"] == [0.5]
    assert short["uniform_aucs_k"] == [0.1]
    assert short["verdict"] == "not tested"
    assert short["p_bh"] is None
    assert uniform["k"] == 3
    assert uniform["iqm_k"] == pytest.approx(0.2)
    assert uniform["ci_low"] is not None
    assert short["ci_low"] is None
    assert full["group_flags"] == []


def test_early_round_iqm_and_ci_use_the_arms_own_ok_seeds():
    # Uniform has two ok seeds, the arm three: the arm's IQM and CI use all three of its own;
    # the comparison uses the two seeds they share.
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
    assert row["raw_diff_vs_uniform"] == pytest.approx(
        0.1
    )  # the paired mean difference
    assert row["verdict"] == "not tested"
    assert row["normalised"] == 1.0


def test_early_round_pairwise_k_is_limited_by_the_arm():
    runs = [
        *_seeds(UNIFORM, [0.1, 0.2, 0.3], round=1),
        *_seeds("visited/-", [0.7, 0.8], round=1),
    ]
    row = _board(runs, round=1)["maze/visited/-"]
    assert row["k"] == 2
    assert row["uniform_aucs_k"] == [0.1, 0.2]
    assert row["verdict"] == "not tested"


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
    seeds = range(100, 108)
    low = {s: 0.1 + 0.01 * (s % 3) for s in seeds}
    board = _board(
        round=1,
        uniform=low,
        arms={
            "visited": {s: 0.8 for s in seeds},
            "ball": dict(low),
            "walk": {100: 0.5, 101: 0.6},
        },
    )
    assert _row(board, "visited")["p_perm"] == 2 / 256
    assert _row(board, "visited")["p_bh"] == pytest.approx(4 / 256)  # family of two
    assert _row(board, "ball")["p_bh"] == 1.0
    assert _row(board, "walk")["p_bh"] is None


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
    assert (row["verdict"], row["verdict_reason"]) == (
        "not tested",
        "1 paired seeds, 8 needed",
    )
    assert row["p_bh"] is None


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

    Every arm has five ok seeds, all first attempts, so each pairs with uniform on k = 5.

    IQM (5 values: drop the lowest and the highest, average the middle three):
        U sorted 0.1 0.2 0.2 0.2 0.3 -> (0.2 + 0.2 + 0.2) / 3 = 0.2
        A sorted 0.4 0.5 0.6 0.7 0.9 -> (0.5 + 0.6 + 0.7) / 3 = 0.6
        B sorted 0.1 0.2 0.3 0.3 0.4 -> (0.2 + 0.3 + 0.3) / 3 = 0.8 / 3 = 0.2667

    Normalised (uniform = 0, best = A = 1): (iqm - 0.2) / (0.6 - 0.2)
        U 0, A 1, B (0.8/3 - 0.2) / 0.4 = 1/6 = 0.1667

    Paired differences, seed by seed:
        A - U: 0.4, 0.4, 0.4, 0.7, 0.2  -> mean 2.1 / 5 = 0.42
        B - U: 0.1, 0.0, 0.1, 0.0, 0.1  -> mean 0.3 / 5 = 0.06
    `raw_diff_vs_uniform` and `mean_diff_vs_uniform` are both this mean.

    Exact sign-flip test (2^5 = 32 sign patterns of the differences):
        A: every difference is positive, so only the observed pattern and its mirror image
           reach |mean| >= 0.42: p = 2/32 = 0.0625, the smallest p five seeds can give.
        B: the two zeros take either sign without changing the mean, so the 32 patterns are
           4 copies of the 8 patterns of 0.1, 0.1, 0.1, of which 2 (all +, all -) reach
           |sum| = 0.3: p = 4 * 2 / 32 = 0.25.

    No verdict: 5 paired seeds are fewer than the 8 a verdict needs, so both are "not tested"
    ("5 paired seeds, 8 needed"), with no BH-adjusted p. At 0.05 five seeds could never
    reject (2/32 > 0.05), so the stated power is 0 for both.

    Probability of improvement, P(arm > U) + P(arm = U) / 2 over the 25 pairs of the 5
    paired values:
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
    assert a["raw_diff_vs_uniform"] == pytest.approx(0.42)
    assert b["raw_diff_vs_uniform"] == pytest.approx(0.06)
    assert a["mean_diff_vs_uniform"] == pytest.approx(0.42)
    assert b["mean_diff_vs_uniform"] == pytest.approx(0.06)

    assert a["p_perm"] == 2 / 32
    assert b["p_perm"] == 8 / 32
    assert (a["min_p"], b["min_p"]) == (2 / 32, 2 / 32)
    assert (a["power_1sd"], b["power_1sd"]) == (0.0, 0.0)
    assert a["p_bh"] is None and b["p_bh"] is None
    assert a["prob_improvement"] == 1.0
    assert b["prob_improvement"] == pytest.approx(17 / 25)

    for row in (a, b):
        assert (row["verdict"], row["verdict_reason"]) == (
            "not tested",
            "5 paired seeds, 8 needed",
        )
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
    # Paired with uniform on seeds 0, 2, 3, 4; 1001 retried a slot uniform ran as seed 1.
    assert board["maze/visited/-"]["aucs_k"] == [0.6, 0.7, 0.5, 0.4]
    assert board["maze/visited/-"]["n_excluded_retries"] == 1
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


def _e2e_states(
    r2: Mapping[str, Sequence[float | None]] | None = None,
) -> tuple[list[ArmState], dict[GroupKey, GroupState], list[Decision]]:
    """`maze` complete on the final round (3 planned seeds): uniform, ball, and a
    visited_count arm whose settings are not in key order, all with every seed; walk live
    there on 2 ok seeds; genetic pruned there on 1 ok seed; phased failed there with no ok
    seed; point cut at rung 1. `r2` replaces the final-round AUCs of `uniform`, `ball`,
    `visited_count` or `walk`.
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
    final = {
        "uniform": [0.2, 0.1, 0.3],
        "ball": [0.5, 0.6, 0.7],
        "visited_count": [0.4, 0.3, 0.5],
        "walk": [0.45, 0.25],
        **(r2 or {}),
    }
    maze = [
        _state(
            _arm("maze", "uniform"), "final", 2, {1: [0.1, 0.1], 2: final["uniform"]}
        ),
        _state(
            _arm("maze", "ball", "rnd"), "final", 2, {1: [0.3, 0.3], 2: final["ball"]}
        ),
        _state(vc, "final", 2, {1: [0.2, 0.2], 2: final["visited_count"]}),
        # walk is live on 2 of the 3 planned seeds (stopped by the budget mid-round): the
        # report leaves it unranked on its own 2 seeds, and the others keep their own 3.
        _state(
            _arm("maze", "walk", "rnd"), "final", 2, {1: [0.3, 0.3], 2: final["walk"]}
        ),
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
    # A live arm short of seeds at the final round, unranked by the report: the leaderboard
    # must score it, and every other arm, on its own ok seeds to match.
    (short,) = [a for a in maze["arms"] if a["short_seeds"] and a["status"] == "final"]
    assert (short["method"], short["seeds_ok"], short["rank"]) == ("walk", 2, None)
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
    # maze: uniform, ball, visited_count, walk (genetic and phased are expected absent);
    # arm_sparse: uniform, visited (walk has no ok seed).
    assert (meta["cross_check"], meta["mismatches"], meta["arms_compared"]) == (
        "match",
        0,
        6,
    )


@pytest.mark.parametrize(
    "r2",
    [
        {"walk": [0.95, 0.9]},
        {
            "walk": [0.95, 0.9],
            "ball": [0.1, 0.1, 0.1],
            "visited_count": [0.05, 0.1, 0.15],
        },
    ],
    ids=["short_arm_is_the_best", "short_arm_is_the_only_one_above_uniform"],
)
def test_a_short_arm_above_every_ranked_arm_sets_no_scale(r2: dict[str, list[float]]):
    # The report scales by its ranked arms (every planned seed, report.py
    # `_rank_and_normalise`); the final-round leaderboard must take its scale from the same
    # set, so the short arm is not normalised and does not move anyone's score.
    states, groups, log = _e2e_states(r2)
    report = build_report(_Source(states, groups, log))
    rows = arm_rounds(_e2e_records(states), _arm_status(states))
    boards = [
        row
        for round in (0, 1, 2)
        for row in leaderboards(rows, round=round, statuses_authoritative=True)
    ]
    check = check_against_report(boards, report)
    assert (check.problems, check.arms_compared) == ((), 6)
    maze = {r["method"]: r for r in boards if r["group"] == "maze" and r["round"] == 2}
    assert maze["walk"]["iqm_k"] == max(r["iqm_k"] for r in maze.values())
    assert maze["walk"]["normalised"] is None
    if "ball" in r2:  # nothing ranked beats uniform: the group is unscaled
        assert maze["uniform"]["group_flags"] == ["unscaled"]
        assert {r["normalised"] for r in maze.values()} == {None}
    else:
        assert maze["ball"]["normalised"] == 1.0
        assert maze["uniform"]["group_flags"] == []


def test_an_early_round_scale_still_uses_every_arm():
    # Rounds 0 and 1 are descriptive and have no report to match: every arm sets the scale.
    g = _board(
        round=1,
        uniform={100: 0.1, 101: 0.1, 102: 0.1},
        arms={"ball": {100: 0.5, 101: 0.5, 102: 0.5}, "walk": {100: 0.9}},
    )
    assert (_row(g, "walk")["normalised"], _row(g, "ball")["normalised"]) == (
        1.0,
        pytest.approx(0.5),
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
