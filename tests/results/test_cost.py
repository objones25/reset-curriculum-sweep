"""Cost table (design spec 6.3, Q9) on hand-built runs."""

import pytest
from fixtures.runs import HALF, SNAPSHOT, make_run, one_row

from resetsweep.results.cost import USD_BASIS, cost
from resetsweep.results.records import RunRecord


def _cost_runs() -> list[RunRecord]:
    return [
        make_run("walk", "rnd", method_kw=HALF, wall_s=30.0, steps_per_s=100.0,
             env_steps_train=10.0, env_steps_walk=4.0),
        make_run("walk", "random", method_kw=HALF, wall_s=10.0, steps_per_s=300.0,
             env_steps_train=10.0, env_steps_walk=2.0),
        make_run("walk", "rnd", method_kw=HALF, seed=1, round=0, wall_s=20.0,
             steps_per_s=200.0, env_steps_train=5.0),
        make_run("uniform", wall_s=40.0, steps_per_s=400.0, env_steps_train=20.0),
        make_run("uniform", seed=1, status="not_ok", error="RuntimeError('boom')"),
        make_run("uniform", seed=2, status="not_ok", error="RuntimeError('boom')"),
        make_run("uniform", seed=3, status="not_ok"),
        make_run("uniform", seed=4, status="running"),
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
    walk = one_row(rows, kind="method", key="walk")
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
    uniform = one_row(rows, kind="method", key="uniform")
    assert uniform["n_runs"] == 5 and uniform["n_runs_timed"] == 1
    assert uniform["worker_share"] == pytest.approx(0.4)
    assert one_row(rows, kind="score", key="rnd")["worker_s"] == pytest.approx(50.0)
    assert one_row(rows, kind="score", key="-")["worker_s"] == pytest.approx(40.0)


def test_cost_lists_runs_that_are_not_ok_by_status_and_error():
    rows = [r for r in cost(_cost_runs(), SNAPSHOT, PROGRESS) if r["kind"] == "not_ok"]
    assert len(rows) == 3
    boom = one_row(rows, status="not_ok", error="RuntimeError('boom')")
    assert boom["n_runs"] == 2 and boom["status_source"] == "state"
    unknown = one_row(rows, status="not_ok", error=None)
    assert unknown["n_runs"] == 1 and unknown["status_source"] == "inferred"
    assert one_row(rows, status="running")["n_runs"] == 1


def test_cost_without_spend_has_no_usd_and_says_why():
    rows = cost(_cost_runs(), SNAPSHOT, [])
    walk = one_row(rows, kind="method", key="walk")
    assert walk["attributed_usd"] is None and walk["sweep_spend_usd"] is None
    assert "spent_usd" in walk["usd_note"]
    assert walk["worker_share"] == pytest.approx(0.6)
