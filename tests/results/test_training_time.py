from typing import Any

import pytest

from resetsweep.results.training_time import (
    RunTime,
    method_price,
    ppo_bar,
    run_time,
    time_arms,
)


def _evals(success: list[float], *, s_per_eval: float = 10.0) -> list[dict[str, Any]]:
    """Eval rows as W&B stored them: step 0 has no training clock yet."""
    rows: list[dict[str, Any]] = []
    for i, y in enumerate(success):
        rows.append(
            {
                "eval/success": y,
                "env_steps/total": 1000 * i,
                "perf/train_wall_s": None if i == 0 else s_per_eval * i,
            }
        )
    return rows


def test_trained_is_the_start_of_the_last_unbroken_stretch_at_the_floor() -> None:
    r = run_time(_evals([0.0, 0.96, 0.5, 0.97, 1.0]))
    assert (r.trained_s, r.trained_steps) == (30.0, 3000)
    assert r.first_reach_s == 10.0
    assert r.stability == pytest.approx(2 / 3)  # .5, .97, 1.0 after the first reach
    assert (r.full_s, r.full_steps) == (40.0, 4000)


def test_a_run_that_ends_below_the_floor_was_never_trained() -> None:
    r = run_time(_evals([0.0, 0.99, 1.0, 0.94]))
    assert r.trained_s is None and r.trained_steps is None
    assert r.first_reach_s == 10.0
    assert r.stability == pytest.approx(1 / 2)  # 1.0 and 0.94


def test_a_run_that_never_reaches_the_floor_has_no_stability() -> None:
    r = run_time(_evals([0.0, 0.3, 0.6]))
    assert (r.trained_s, r.first_reach_s, r.stability) == (None, None, None)


def test_exactly_the_floor_counts_and_a_last_eval_reach_has_no_stability() -> None:
    r = run_time(_evals([0.0, 0.2, 0.95]))
    assert r.trained_s == 20.0
    assert r.stability is None  # no evaluation after the first reach


def test_trained_before_training_takes_no_time() -> None:
    r = run_time(_evals([1.0, 1.0]))
    assert (r.trained_s, r.trained_steps, r.stability) == (0.0, 0, 1.0)


def test_rows_in_any_order_and_non_eval_rows_are_ignored() -> None:
    rows = _evals([0.0, 0.96, 1.0])
    rows.append(
        {"env_steps/total": 1500, "perf/train_wall_s": 15.0}
    )  # a train-only row
    r = run_time(list(reversed(rows)))
    assert r.trained_s == 10.0


def test_a_history_with_no_training_clock_at_all_raises_no_train_clock() -> None:
    from resetsweep.results.training_time import NoTrainClock

    rows = _evals([0.0, 0.5, 1.0])
    for r in rows:
        r.pop("perf/train_wall_s")  # runs logged before the clock existed
    with pytest.raises(NoTrainClock):
        run_time(rows)


def test_a_missing_clock_after_step_zero_raises() -> None:
    rows = _evals([0.0, 0.5, 1.0])
    rows[2]["perf/train_wall_s"] = None
    with pytest.raises(ValueError, match="perf/train_wall_s"):
        run_time(rows)


def test_fewer_than_two_evaluations_raise_too_few_evaluations() -> None:
    from resetsweep.results.training_time import TooFewEvaluations

    with pytest.raises(TooFewEvaluations, match="evaluations"):
        run_time(_evals([0.0]))


def test_ppo_bar_is_the_trained_time_else_the_full_run() -> None:
    trained = RunTime(30.0, 3000, 10.0, 1.0, 40.0, 4000)
    never = RunTime(None, None, None, None, 40.0, 4000)
    assert ppo_bar(trained) == 30.0
    assert ppo_bar(never) == 40.0


# --- per-arm tables ----------------------------------------------------------------------------


def _run(
    arm: str,
    slot: int,
    trained: float | None,
    *,
    method: str = "genetic",
    full_s: float = 100.0,
    round: int = 2,
    group: str = "maze",
    full_steps: int = 1000,
) -> dict[str, Any]:
    return {
        "group": group,
        "round": round,
        "arm": arm,
        "method": method,
        "score": None if method == "uniform" else "rnd",
        "slot": slot,
        "wandb_id": f"{arm}-{slot}",
        "trained_s": trained,
        "trained_steps": None if trained is None else int(trained * 10),
        "first_reach_s": trained,
        "stability": None if trained is None else 1.0,
        "full_s": full_s,
        "full_steps": full_steps,
    }


def _ppo(trained: list[float | None], **kw: Any) -> list[dict[str, Any]]:
    return [
        _run("ppo", 200 + i, t, method="uniform", **kw) for i, t in enumerate(trained)
    ]


def _arm(name: str, trained: list[float | None], **kw: Any) -> list[dict[str, Any]]:
    return [_run(name, 200 + i, t, **kw) for i, t in enumerate(trained)]


def _by_arm(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["arm"]: r for r in rows}


def test_against_a_ppo_that_never_trained_its_full_runs_are_the_bar() -> None:
    rows = _ppo([None] * 5, full_s=200.0) + _arm("a", [50.0, 60.0, 70.0, 80.0, 90.0])
    a = _by_arm(time_arms(rows))["a"]
    assert (a["n_runs"], a["n_trained"], a["median_trained_s"]) == (5, 5, 70.0)
    assert (a["ppo_n_trained"], a["ppo_bar_median_s"]) == (0, 200.0)
    assert (a["wins"], a["losses"], a["contender"], a["confidence"]) == (
        5,
        0,
        True,
        "high",
    )
    assert a["time_saved_s"] == 130.0
    assert a["rank"] == 1


def test_an_arm_slower_than_ppos_whole_run_saves_no_time() -> None:
    rows = _ppo([None] * 5, full_s=60.0) + _arm("a", [70.0] * 5)
    a = _by_arm(time_arms(rows))["a"]
    assert (a["contender"], a["confidence"], a["rank"], a["time_saved_s"]) == (
        False,
        None,
        None,
        None,
    )


def test_an_arm_trained_on_fewer_runs_than_ppo_is_no_contender() -> None:
    rows = _ppo([30.0, 30.0, 30.0, None, None], full_s=100.0)
    rows += _arm("a", [10.0, 10.0, None, None, None])  # 2 trained < 3
    a = _by_arm(time_arms(rows))["a"]
    assert a["contender"] is False


def test_confidence_counts_seed_matched_wins_and_losses() -> None:
    rows = _ppo([30.0, 30.0, 30.0, 30.0, 30.0])
    rows += _arm("high", [10.0, 10.0, 10.0, 10.0, 20.0])
    rows += _arm(
        "medium", [10.0, 10.0, 10.0, 40.0, None]
    )  # 3-2 is impossible: 2 losses
    rows += _arm(
        "loses", [10.0, 20.0, 40.0, 50.0, 25.0]
    )  # median 25 < 30, wins 3, losses 2
    got = _by_arm(time_arms(rows))
    assert got["high"]["confidence"] == "high"
    assert got["medium"]["contender"] is False  # 4 trained < 5
    assert (got["loses"]["wins"], got["loses"]["losses"]) == (3, 2)
    assert got["loses"]["confidence"] == "medium"


def test_a_dropped_early_arm_is_never_high_confidence() -> None:
    rows = _ppo([None] * 5) + _arm("short", [10.0, 10.0, 10.0, 10.0])
    s = _by_arm(time_arms(rows))["short"]
    assert (s["n_runs"], s["wins"], s["losses"]) == (4, 4, 0)
    assert s["confidence"] == "medium"


def test_contenders_rank_by_runs_trained_then_median_time() -> None:
    rows = _ppo([None] * 5, full_s=500.0)
    rows += _arm("fast4", [10.0, 10.0, 10.0, 10.0, None])
    rows += _arm("slow5", [90.0] * 5)
    rows += _arm("mid5", [50.0] * 5)
    got = _by_arm(time_arms(rows))
    assert [got[a]["rank"] for a in ("mid5", "slow5", "fast4")] == [1, 2, 3]


def test_ppo_itself_and_rounds_without_ppo_get_no_contender_fields() -> None:
    rows = _ppo([30.0] * 5) + _arm("a", [10.0] * 5, group="maze_trap")
    got = _by_arm(time_arms(rows))
    assert got["ppo"]["contender"] is None
    assert got["a"]["contender"] is None and got["a"]["ppo_bar_median_s"] is None


def test_contender_fields_are_for_the_final_round_only() -> None:
    rows = _ppo([None] * 2, round=0) + _arm("a", [10.0, 10.0], round=0)
    a = _by_arm(time_arms(rows))["a"]
    assert a["contender"] is None
    assert a["n_trained"] == 2  # the times are still there


def test_runs_pair_by_seed_slot_and_two_ok_runs_in_one_slot_raise() -> None:
    rows = _ppo([30.0] * 5) + _arm("a", [10.0] * 5)
    rows.append(_run("a", 200, 5.0))
    with pytest.raises(ValueError, match="slot 200"):
        time_arms(rows)


def test_method_price_is_the_median_seconds_per_step_over_ppos() -> None:
    rows = _ppo([30.0] * 3, full_s=100.0, full_steps=1000)
    rows += _arm("a", [10.0] * 3, full_s=150.0, full_steps=1000)
    rows += _arm("b", [10.0] * 3, full_s=130.0, full_steps=1000)
    (genetic,) = [r for r in method_price(rows) if r["method"] == "genetic"]
    assert genetic["price_vs_ppo"] == pytest.approx(1.4)  # median of 1.5 x3, 1.3 x3
    assert genetic["n_runs"] == 6
    assert genetic["break_even_steps_share"] == pytest.approx(1 / 1.4)


def test_time_runs_reads_each_ok_run_of_each_arm_round() -> None:
    from types import SimpleNamespace

    from resetsweep.results.training_time import time_runs

    arm_rounds_rows = [
        {
            "group": "maze",
            "arm": "maze/genetic/rnd",
            "method": "genetic",
            "score": "rnd",
            "round": 2,
            "wandb_ids": ["ok200", "bad201", "ok1201"],
        }
    ]
    runs = {
        "ok200": SimpleNamespace(status="ok", seed=200),
        "bad201": SimpleNamespace(status="not_ok", seed=201),
        "ok1201": SimpleNamespace(status="ok", seed=1201),  # the retry of slot 201
    }
    read: list[str] = []

    def history(wandb_id: str) -> list[dict[str, Any]]:
        read.append(wandb_id)
        return _evals([0.0, 1.0])

    rows = time_runs(arm_rounds_rows, runs, history)
    assert read == ["ok200", "ok1201"]  # a run that is not ok is never read
    assert [(r["wandb_id"], r["slot"], r["trained_s"]) for r in rows] == [
        ("ok200", 200, 10.0),
        ("ok1201", 201, 10.0),
    ]
    assert rows[0]["group"] == "maze" and rows[0]["round"] == 2


def test_a_run_with_no_stored_history_is_counted_not_timed() -> None:
    from types import SimpleNamespace

    from resetsweep.results.training_time import time_runs

    arm = {
        "group": "maze",
        "arm": "a",
        "method": "genetic",
        "score": "rnd",
        "round": 2,
        "wandb_ids": ["h", "none"],
    }
    runs = {
        "h": SimpleNamespace(status="ok", seed=200),
        "none": SimpleNamespace(status="ok", seed=201),
    }
    runs["old"] = SimpleNamespace(status="ok", seed=202)
    arm["wandb_ids"] = ["h", "none", "old"]
    no_clock = [
        {k: v for k, v in r.items() if k != "perf/train_wall_s"}
        for r in _evals([0.0, 1.0])
    ]
    runs["short"] = SimpleNamespace(status="ok", seed=203)
    arm["wandb_ids"].append("short")
    stored = {
        "h": _evals([0.0, 1.0]),
        "none": None,
        "old": no_clock,
        "short": _evals([0.0]),
    }
    rows = time_runs([arm], runs, stored.__getitem__)
    assert [(r["wandb_id"], r["untimed"]) for r in rows] == [
        ("h", None),
        ("none", "no stored history"),
        ("old", "no training clock"),
        ("short", "fewer than 2 evaluations"),
    ]
    assert rows[1]["trained_s"] is None and rows[1]["full_s"] is None
    (a,) = time_arms(rows)
    assert (a["n_runs"], a["n_untimed"], a["n_trained"]) == (1, 3, 1)


def test_time_curves_hold_ppo_and_the_leading_arms_of_each_final_task() -> None:
    from resetsweep.results.training_time import time_curves

    runs = _ppo([None] * 2, full_s=200.0)
    runs += _arm("best", [10.0, 20.0]) + _arm("second", [30.0, None])
    runs += _arm("third", [None, 50.0]) + _arm("fourth", [None, None])
    runs += _arm("r0", [10.0, 10.0], round=0)  # not the final round: left out
    arms = time_arms(runs)

    def history(wandb_id: str) -> list[dict[str, Any]]:
        return _evals([0.0, 0.5, 1.0])

    points = time_curves(runs, arms, history, top=3)
    arms_in = sorted({p["arm"] for p in points})
    assert arms_in == ["best", "ppo", "second", "third"]
    best = [p for p in points if p["wandb_id"] == "best-200"]
    assert [(p["env_steps"], p["train_s"], p["success"]) for p in best] == [
        (0, 0.0, 0.0),
        (1000, 10.0, 0.5),
        (2000, 20.0, 1.0),
    ]
    assert {p["place"] for p in points if p["arm"] == "ppo"} == {0}
    assert {p["place"] for p in best} == {1}
    assert {p["contender"] for p in best} == {True}


def _arm_row(
    arm: str, n_trained: int, median: float | None, **kw: Any
) -> dict[str, Any]:
    method = arm.split("/")[1].split("[")[0]
    return {
        "group": arm.split("/")[0],
        "round": kw.get("round", 2),
        "arm": arm,
        "method": method,
        "score": arm.split("/")[2].split("[")[0],
        "n_trained": n_trained,
        "median_trained_s": median,
    }


def test_score_pairs_set_each_score_against_its_inverted_copy_and_random() -> None:
    from resetsweep.results.training_time import score_pairs

    rows = [
        _arm_row("maze/genetic[p_task=0.5]/slope[form=abs]", 5, 40.0),
        _arm_row(
            "maze/genetic[p_task=0.5]/inverted[inner=slope,inner_kw={form=abs}]",
            5,
            60.0,
        ),
        _arm_row("maze/genetic[p_task=0.5]/random", 4, 30.0),
        _arm_row("maze/genetic[p_task=0.5]/rnd", 3, None),
        _arm_row("maze/genetic[p_task=0.5]/inverted[inner=rnd,inner_kw={}]", 3, None),
        _arm_row(
            "maze/genetic[p_task=0.5]/slope[form=abs]", 5, 40.0, round=1
        ),  # not final
    ]
    got = {(r["score_arm"], r["control"]): r["outcome"] for r in score_pairs(rows)}
    assert got == {
        (
            "maze/genetic[p_task=0.5]/slope[form=abs]",
            "inverted",
        ): "score",  # 40 s < 60 s
        ("maze/genetic[p_task=0.5]/slope[form=abs]", "random"): "score",  # 5 runs > 4
        (
            "maze/genetic[p_task=0.5]/rnd",
            "inverted",
        ): "equal",  # both 3, both never median
        ("maze/genetic[p_task=0.5]/rnd", "random"): "control",  # 3 runs < 4
    }


def test_time_arms_report_first_reach_over_the_runs_that_reached_the_floor() -> None:
    rows = _ppo([None] * 3)
    for r, first in zip(rows, (20.0, None, 30.0), strict=True):
        r["first_reach_s"] = first
    (ppo,) = time_arms(rows)
    assert (ppo["n_reached"], ppo["median_first_reach_s"]) == (2, 25.0)


def test_time_arms_count_runs_that_dipped_after_first_reaching_the_floor() -> None:
    rows = _arm("a", [10.0, 20.0, None])
    rows[0]["stability"] = 1.0  # never dipped
    rows[1]["stability"] = 0.8  # dipped, then held
    rows[2]["stability"] = 0.5  # dipped and ended below
    rows[2]["first_reach_s"] = 5.0
    (a,) = time_arms(rows)
    assert (a["n_reached"], a["n_dipped"]) == (3, 2)
