"""The cached rung-0 arms (`arms._rung0_arms_cached`, `arms._rung0_set`) give exactly what an
uncached computation gives, for rung 0 and for the rung-1 and final expansions built on them."""

from collections.abc import Iterator

import pytest

from resetsweep.sweep import arms
from resetsweep.sweep.arms import SPARSE_TASKS, Arm, arm_space, clear_arm_caches

# The function under the cache, taken once: a test below swaps the cached one out.
_UNCACHED_RUNG0 = arms._rung0_arms_cached.__wrapped__  # pyright: ignore[reportPrivateUsage, reportFunctionMemberAccess]


def _uncached_rung0_set() -> frozenset[Arm]:
    return frozenset(a for t in SPARSE_TASKS for a in _UNCACHED_RUNG0(t))


@pytest.fixture(autouse=True)
def _fresh_caches() -> Iterator[None]:
    clear_arm_caches()
    yield
    clear_arm_caches()


def _survivors() -> list[Arm]:
    """A few rung-0 arms of different methods and tasks (each expands differently)."""
    picked: dict[tuple[str, str], Arm] = {}
    for a in arm_space("rung0"):
        picked.setdefault((a.task, a.method), a)
    return [picked[k] for k in sorted(picked)][::7]


def test_cached_rung0_arms_match_an_uncached_build_for_every_task() -> None:
    for task in SPARSE_TASKS:
        uncached = list(_UNCACHED_RUNG0(task))

        assert arms._rung0_arms_for(task) == uncached  # pyright: ignore[reportPrivateUsage]
        assert arms._rung0_arms_for(task) == uncached  # pyright: ignore[reportPrivateUsage] # second call: from the cache
    assert arms._rung0_set() == _uncached_rung0_set()  # pyright: ignore[reportPrivateUsage]


def test_rung0_arms_for_returns_a_fresh_list() -> None:
    first = arms._rung0_arms_for(SPARSE_TASKS[0])  # pyright: ignore[reportPrivateUsage]
    first.clear()

    assert arms._rung0_arms_for(SPARSE_TASKS[0]) != []  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("stage", ["rung1_expand", "final_expand"])
def test_expansions_match_an_uncached_build(
    stage: arms.Stage, monkeypatch: pytest.MonkeyPatch
) -> None:
    survivors = _survivors()
    assert len(survivors) >= 5
    cached = [arm_space(stage, survivors=[s]) for s in survivors]
    cached_all = arm_space(stage, survivors=survivors)

    monkeypatch.setattr(arms, "_rung0_arms_cached", _UNCACHED_RUNG0)
    monkeypatch.setattr(arms, "_rung0_set", _uncached_rung0_set)
    uncached = [arm_space(stage, survivors=[s]) for s in survivors]
    uncached_all = arm_space(stage, survivors=survivors)

    assert cached == uncached
    assert cached_all == uncached_all
    assert any(cached)  # the expansions are not all empty


def _own_success_arms() -> list[Arm]:
    return [a for a in arm_space("rung0") if a.method == "own_success"]


def test_the_cached_arms_hold_the_frontier_arm_on_every_task() -> None:
    frontier = [
        a for a in _own_success_arms() if dict(a.method_kw)["order"] == "frontier"
    ]

    assert sorted(a.task for a in frontier) == sorted(SPARSE_TASKS)
    assert set(frontier) <= _uncached_rung0_set()


@pytest.mark.parametrize("stage", ["rung1_expand", "final_expand"])
def test_own_success_expansions_match_an_uncached_build(
    stage: arms.Stage, monkeypatch: pytest.MonkeyPatch
) -> None:
    survivors = _own_success_arms()
    assert len(survivors) == 3 * len(SPARSE_TASKS)
    cached = [arm_space(stage, survivors=[s]) for s in survivors]

    monkeypatch.setattr(arms, "_rung0_arms_cached", _UNCACHED_RUNG0)
    monkeypatch.setattr(arms, "_rung0_set", _uncached_rung0_set)
    uncached = [arm_space(stage, survivors=[s]) for s in survivors]

    assert cached == uncached
    assert all(cached)  # every own_success survivor expands
