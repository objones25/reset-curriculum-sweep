"""`ResetLedger`: resets counted by source, full episodes settled by their start source."""

import math
import random

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from outcomes_factory import MakeOutcomes
from outcomes_factory import make_outcomes as build_outcomes

from resetsweep.types import ResetLedger, ResetLedgerError

TASK, POOL, FALLBACK = ResetLedger.TASK, ResetLedger.POOL, ResetLedger.FALLBACK


def test_ledger_counts_resets_by_source() -> None:
    led = ResetLedger(10, "cpu")
    led.note(torch.arange(10), torch.tensor([0] * 6 + [1] * 4))
    out = led.take()

    assert (
        out["resets/task"],
        out["resets/pool"],
        out["resets/fallback"],
        out["resets/task_share"],
    ) == (6, 4, 0, 0.6)
    assert led.take()["resets/task"] == 0  # the window was emptied


def test_take_empties_every_window_count(make_outcomes: MakeOutcomes) -> None:
    led = ResetLedger(3, "cpu")
    led.note(torch.arange(3), torch.tensor([0, 1, 2]))
    led.settle(make_outcomes(env_ids=[0, 1, 2], success=[True, True, False]))
    led.take()

    out = led.take()

    window = ("resets/task", "resets/pool", "resets/fallback")
    assert [out[k] for k in window] == [0.0, 0.0, 0.0]
    assert (out["episodes/task_n"], out["episodes/pool_n"]) == (0.0, 0.0)
    assert math.isnan(out["resets/task_share"])
    assert math.isnan(out["episodes/task_success"])
    assert math.isnan(out["episodes/pool_success"])
    assert (
        out["resets/wasted_share"] == 0.0
    )  # cumulative: the one pool episode succeeded


def test_ledger_counts_full_episodes_by_start_source(
    make_outcomes: MakeOutcomes,
) -> None:
    led = ResetLedger(4, "cpu")
    led.note(torch.arange(4), torch.tensor([1, 1, 0, 2]))
    led.settle(
        make_outcomes(
            env_ids=[0, 1, 2, 3],
            success=[True, False, True, False],
            full=[True, True, True, True],
        )
    )
    out = led.take()

    assert (
        out["episodes/pool_n"],
        out["episodes/pool_success"],
        out["episodes/task_n"],
        out["episodes/task_success"],
    ) == (2, 0.5, 2, 0.5)
    assert led.pool_success_share() == 0.5 and out["resets/wasted_share"] == 0.5


def test_staggered_first_episodes_are_not_counted(make_outcomes: MakeOutcomes) -> None:
    led = ResetLedger(2, "cpu")
    led.note(torch.arange(2), 1)
    led.settle(make_outcomes(env_ids=[0, 1], success=[True, True], full=[False, False]))

    assert led.take()["episodes/pool_n"] == 0 and math.isnan(led.pool_success_share())


def test_an_episode_is_settled_by_the_source_it_started_from(
    make_outcomes: MakeOutcomes,
) -> None:
    # Env 0 starts from the pool, its episode ends (settled), then it restarts from the task.
    led = ResetLedger(1, "cpu")
    led.note(torch.tensor([0]), POOL)
    led.settle(make_outcomes(env_ids=[0], success=[True]))
    led.note(torch.tensor([0]), TASK)

    out = led.take()

    assert (out["episodes/pool_n"], out["episodes/task_n"]) == (1, 0)
    assert (out["resets/pool"], out["resets/task"]) == (1, 1)


def test_fell_back_moves_counts() -> None:
    led = ResetLedger(5, "cpu")
    led.note(torch.arange(5), POOL)
    led.fell_back(torch.tensor([1, 3]))

    out = led.take()

    assert (out["resets/pool"], out["resets/fallback"]) == (3, 2)


def test_fallen_back_envs_settle_as_task_side_episodes(
    make_outcomes: MakeOutcomes,
) -> None:
    # The reviewer's repro: 4 pool notes, all 4 fell back, 4 successes.
    led = ResetLedger(4, "cpu")
    led.note(torch.arange(4), POOL)
    led.fell_back(torch.arange(4))
    led.settle(make_outcomes(env_ids=[0, 1, 2, 3], success=[True] * 4))

    out = led.take()

    assert (out["episodes/pool_n"], out["resets/fallback"], out["resets/pool"]) == (
        0,
        4,
        0,
    )
    assert (out["episodes/task_n"], out["episodes/task_success"]) == (4, 1.0)
    assert math.isnan(led.pool_success_share())


def test_only_the_fallen_back_envs_leave_the_pool(make_outcomes: MakeOutcomes) -> None:
    led = ResetLedger(4, "cpu")
    led.note(torch.arange(4), POOL)
    led.fell_back(torch.tensor([2]))
    led.settle(make_outcomes(env_ids=[0, 1, 2, 3], success=[True, False, True, True]))

    out = led.take()

    assert (out["episodes/pool_n"], out["episodes/pool_success"]) == (3, 2 / 3)
    assert (out["episodes/task_n"], out["episodes/task_success"]) == (1, 1.0)


@pytest.mark.parametrize("source", [TASK, FALLBACK])
def test_falling_back_an_env_not_started_from_the_pool_fails_the_window(
    source: int,
) -> None:
    led = ResetLedger(3, "cpu")
    led.note(torch.arange(3), torch.tensor([POOL, source, POOL]))
    led.fell_back(torch.tensor([0, 1]))

    with pytest.raises(
        ResetLedgerError, match="1 fallbacks of envs not started from the pool"
    ):
        led.take()


def test_falling_back_an_env_left_pool_by_an_earlier_reset_fails_the_window() -> None:
    # Env 0 was noted POOL in a reset that is closed; only this reset's rows can fall back.
    led = ResetLedger(2, "cpu")
    led.note(torch.arange(2), POOL)
    led.close_reset(torch.arange(2))
    led.note(torch.tensor([1]), POOL)
    led.fell_back(torch.tensor([0]))

    with pytest.raises(ResetLedgerError, match="1 fallbacks of envs not started"):
        led.take()


def test_falling_back_an_env_twice_in_one_call_fails_the_window() -> None:
    led = ResetLedger(3, "cpu")
    led.note(torch.arange(3), POOL)
    led.fell_back(torch.tensor([1, 1]))

    with pytest.raises(ResetLedgerError, match="2 fallbacks of envs not started"):
        led.take()


def test_falling_back_an_env_never_noted_fails_the_window() -> None:
    led = ResetLedger(2, "cpu")
    led.fell_back(torch.tensor([0]))

    with pytest.raises(ResetLedgerError, match="not started from the pool"):
        led.take()


@pytest.mark.parametrize("code", [-1, 3])
def test_a_source_code_outside_the_three_is_refused(code: int) -> None:
    with pytest.raises(ValueError, match=f"source {code}"):
        ResetLedger(2, "cpu").note(torch.arange(2), code)


@pytest.mark.parametrize("code", [-1, 3])
def test_a_tensor_source_code_outside_the_three_fails_the_window(code: int) -> None:
    led = ResetLedger(2, "cpu")
    led.note(torch.arange(2), torch.tensor([0, code]))

    with pytest.raises(ResetLedgerError, match="source code outside"):
        led.take()


def test_a_source_tensor_must_have_one_code_per_env() -> None:
    with pytest.raises(ValueError, match="one source code per env"):
        ResetLedger(3, "cpu").note(torch.arange(3), torch.tensor([0, 1]))


def test_a_float_source_tensor_is_refused() -> None:
    with pytest.raises(TypeError, match="integer"):
        ResetLedger(2, "cpu").note(torch.arange(2), torch.tensor([0.0, 1.0]))


def test_a_reset_with_no_source_noted_fails_the_window() -> None:
    led = ResetLedger(3, "cpu")
    led.note(torch.tensor([0, 2]), TASK)
    led.close_reset(torch.arange(3))  # env 1 was reset, but no source was noted for it

    with pytest.raises(ResetLedgerError, match="exactly once"):
        led.take()


def test_a_reset_noted_twice_fails_the_window() -> None:
    led = ResetLedger(2, "cpu")
    led.note(torch.arange(2), TASK)
    led.note(torch.tensor([1]), POOL)
    led.close_reset(torch.arange(2))

    with pytest.raises(ResetLedgerError, match="exactly once"):
        led.take()


def test_a_note_for_an_env_that_was_not_reset_fails_the_window() -> None:
    led = ResetLedger(2, "cpu")
    led.note(torch.arange(2), TASK)
    led.close_reset(torch.tensor([0]))

    with pytest.raises(ResetLedgerError, match="exactly once"):
        led.take()


def test_a_reset_noted_once_passes_the_check() -> None:
    led = ResetLedger(3, "cpu")
    led.note(torch.tensor([0, 2]), torch.tensor([0, 2]))
    led.close_reset(torch.tensor([0, 2]))
    led.note(torch.tensor([1]), POOL)
    led.close_reset(torch.tensor([1]))

    out = led.take()

    assert (out["resets/task"], out["resets/pool"], out["resets/fallback"]) == (1, 1, 1)


def test_settling_an_env_that_never_started_fails_the_window(
    make_outcomes: MakeOutcomes,
) -> None:
    led = ResetLedger(2, "cpu")
    led.note(torch.tensor([0]), TASK)
    led.settle(make_outcomes(env_ids=[1], success=[True]))

    with pytest.raises(ResetLedgerError, match="no start source"):
        led.take()


def test_the_ledger_rejects_a_nonpositive_env_count() -> None:
    with pytest.raises(ValueError, match="num_envs"):
        ResetLedger(0, "cpu")


def test_take_returns_plain_floats() -> None:
    led = ResetLedger(2, "cpu")
    led.note(torch.arange(2), TASK)

    assert all(type(v) is float for v in led.take().values())


# --- property: conservation and exact counts against a brute-force reference ----------------


def _reference_window(
    events: list[tuple[str, list[int], list[int], list[bool], list[bool]]],
    start: dict[int, int],
) -> dict[str, float]:
    """Counts of one window, from the events in it; `start` (env -> source) carries over."""
    resets = [0, 0, 0]
    n = [0, 0]  # task-like, pool
    wins = [0, 0]
    for kind, envs, codes, success, full in events:
        if kind == "settle":
            for e, s, f in zip(envs, success, full, strict=True):
                if f:
                    k = int(start[e] == POOL)
                    n[k] += 1
                    wins[k] += int(s)
        else:
            for e, c in zip(envs, codes, strict=True):
                start[e] = c
                resets[c] += 1
    return {
        "resets/task": resets[TASK],
        "resets/pool": resets[POOL],
        "resets/fallback": resets[FALLBACK],
        "episodes/task_n": n[0],
        "episodes/pool_n": n[1],
        "task_wins": wins[0],
        "pool_wins": wins[1],
    }


@settings(max_examples=60, deadline=None)
@given(
    num_envs=st.integers(min_value=1, max_value=6),
    steps=st.integers(min_value=1, max_value=30),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_ledger_matches_a_brute_force_reference(
    num_envs: int, steps: int, seed: int
) -> None:
    """Random reset patterns as `VecEnv` produces them: every env starts once, then on each
    step a random subset finishes (settled before it restarts from a random source, some
    pool rows then falling back), with a random `take` between steps. Each window's counts equal the reference's, and its three
    reset counts sum to the resets in it."""
    rng = random.Random(seed)
    led = ResetLedger(num_envs, "cpu")
    start: dict[int, int] = {}
    window: list[tuple[str, list[int], list[int], list[bool], list[bool]]] = []
    pool_n_total = pool_wins_total = 0

    def note(envs: list[int]) -> None:
        codes = [rng.randrange(3) for _ in envs]
        led.note(torch.tensor(envs), torch.tensor(codes))
        # Some pool rows are not served by the draw and fall back (as `fell_back` is told).
        fell = [
            e
            for e, c in zip(envs, codes, strict=True)
            if c == POOL and rng.random() < 0.3
        ]
        if fell:
            led.fell_back(torch.tensor(fell))
        codes = [FALLBACK if e in fell else c for e, c in zip(envs, codes, strict=True)]
        led.close_reset(torch.tensor(envs))
        window.append(("note", envs, codes, [], []))

    def check() -> None:
        nonlocal pool_n_total, pool_wins_total
        resets_in_window = sum(len(ev[1]) for ev in window if ev[0] == "note")
        want = _reference_window(window, start)
        got = led.take()
        window.clear()
        for k in ("resets/task", "resets/pool", "resets/fallback"):
            assert got[k] == want[k]
        assert (
            got["resets/task"] + got["resets/pool"] + got["resets/fallback"]
            == resets_in_window
        )
        for src in ("task", "pool"):
            n = want[f"episodes/{src}_n"]
            assert got[f"episodes/{src}_n"] == n
            rate = got[f"episodes/{src}_success"]
            assert math.isnan(rate) if n == 0 else rate == want[f"{src}_wins"] / n
        pool_n_total += want["episodes/pool_n"]
        pool_wins_total += want["pool_wins"]
        share = led.pool_success_share()
        if pool_n_total == 0:
            assert math.isnan(share) and math.isnan(got["resets/wasted_share"])
        else:
            assert share == pool_wins_total / pool_n_total
            assert got["resets/wasted_share"] == 1.0 - share

    note(list(range(num_envs)))
    for _ in range(steps):
        done = [e for e in range(num_envs) if rng.random() < 0.4]
        if done:
            success = [rng.random() < 0.5 for _ in done]
            full = [rng.random() < 0.8 for _ in done]
            led.settle(build_outcomes(env_ids=done, success=success, full=full))
            window.append(("settle", done, [], success, full))
            note(done)
        if rng.random() < 0.3:
            check()
    check()
