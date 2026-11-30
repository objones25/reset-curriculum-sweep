"""The action cost is a per-task setting: `action_cost` (default 0.01), keyword-only."""

import inspect

import pytest
import torch

from resetsweep.sim.batch import BatchSim
from resetsweep.sweep.arms import Arm, group_label
from resetsweep.tasks.base import TASKS, Task

TASKS.load("resetsweep.tasks")

COSTED = [
    "pendulum_sparse",
    "pendulum_dense",
    "cartpole_swingup_sparse",
    "cartpole_swingup_dense",
    "acrobot_swingup_sparse",
    "acrobot_swingup_dense",
    "arm_sparse",
    "arm_dense",
    "claw",
    "maze",
    "maze_dense",
    "maze_narrow",
    "maze_coinflip",
    "maze_infeasible",
    "maze_trap",
    "maze_trap_twin",
]


def _make(name: str, **settings: object) -> Task:
    return TASKS.construct(name, **settings)  # pyright: ignore[reportReturnType] # registry is untyped


def _at_canonical_start(task: Task) -> BatchSim:
    sim = BatchSim(task.mjcf, nworld=2, device="cpu", frame_skip=task.frame_skip)
    start = task.canonical_start()
    sim.set_state(
        torch.arange(2),
        start.qpos.expand(2, -1),
        start.qvel.expand(2, -1),
    )
    return sim


def _extra(task: Task) -> torch.Tensor:
    return task.canonical_start().extra.expand(2, -1)


@pytest.mark.parametrize("name", COSTED)
def test_action_cost_is_a_setting(name: str) -> None:
    base, free = _make(name), _make(name, action_cost=0.0)
    sim, extra, action = (
        _at_canonical_start(base),
        _extra(base),
        torch.ones(2, base.act_dim),
    )

    diff = free.reward(sim, extra, action) - base.reward(sim, extra, action)

    assert torch.allclose(
        diff, torch.full((2,), 0.01 * base.act_dim)
    )  # 0.01 * sum(a^2), a = 1


@pytest.mark.parametrize("name", COSTED)
def test_a_larger_action_cost_is_charged_in_proportion(name: str) -> None:
    base, dear = _make(name), _make(name, action_cost=0.05)
    sim, extra, action = (
        _at_canonical_start(base),
        _extra(base),
        torch.ones(2, base.act_dim),
    )

    diff = base.reward(sim, extra, action) - dear.reward(sim, extra, action)

    assert torch.allclose(diff, torch.full((2,), 0.04 * base.act_dim))


@pytest.mark.parametrize("bad", [-0.1, float("nan")])
@pytest.mark.parametrize("name", COSTED)
def test_negative_action_cost_is_rejected(name: str, bad: float) -> None:
    with pytest.raises(ValueError, match="action_cost must be non-negative"):
        _make(name, action_cost=bad)


@pytest.mark.parametrize("name", COSTED)
def test_action_cost_is_keyword_only(name: str) -> None:
    parameter = inspect.signature(TASKS.get(name)).parameters["action_cost"]

    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_the_setting_makes_its_own_group_and_arm_id() -> None:
    arm = Arm("pendulum_sparse", (("action_cost", 0.0),), "uniform", (), None, ())

    default = Arm("pendulum_sparse", (), "uniform", (), None, ())
    assert group_label((arm.task, arm.task_kw)) == "pendulum_sparse[action_cost=0.0]"
    assert "action_cost=0.0" in arm.label()
    assert arm.label() != default.label()


def test_ramp_takes_no_action_cost() -> None:
    with pytest.raises(ValueError):
        TASKS.construct("ramp_deceptive", action_cost=0.0)


@pytest.mark.parametrize("name", ["maze_trap", "maze_narrow", "maze_infeasible"])
def test_a_variant_passes_the_setting_through_to_its_base(name: str) -> None:
    task = _make(name, action_cost=0.5)

    assert task.action_cost == 0.5  # pyright: ignore[reportAttributeAccessIssue] # not on the Task protocol
