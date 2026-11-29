"""Worker pool: long-lived spawned workers, killed and respawned to stop a job (Review Focus
1: a crash is a failed result, and any job can be killed).

These tests start real processes on CPU. Tests whose subject is the process lifecycle (worker
death and how it is seen, kills, signals, timeouts, the hang guard, startup, close) and the
determinism test run on `spawn`, the sweep's start method; the others use `_pool`, whose
workers fork from a forkserver that imported the pool module once (much faster to start).
The job functions are module-level so a worker can unpickle them; only the determinism test
trains (a tiny CPU config).
"""

import dataclasses
import functools
import hashlib
import logging
import math
import multiprocessing
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import pytest
from result_factory import make_result

from resetsweep.metrics import NullSink
from resetsweep.ppo.update import START_CONFIG
from resetsweep.sweep.arms import Arm, arm_space
from resetsweep.sweep.pool import (
    RunnerConfig,
    WorkerPool,
    WrongResultError,
    _raised_failure,
    failed_result,
    run_log_path,
)
from resetsweep.sweep.scheduler import (
    Job,
    _result_to_json,  # pyright: ignore[reportPrivateUsage] # the scheduler's own result codec
)
from resetsweep.train import RunResult, RunSpec, run
from resetsweep.types import NonFiniteError

ARM = arm_space("rung0")[0]
POLL_LIMIT_S = 120.0  # bounds every wait; a spawned worker's imports take ~1.5 s


def _pool(**kw: Any) -> WorkerPool:
    """A CPU pool whose workers fork from a forkserver that imported the pool module once, so a
    worker starts in well under a second instead of re-importing torch and mujoco_warp. Tests
    of the spawn path (the sweep's) call `WorkerPool` directly."""
    return WorkerPool(start_method="forkserver", **kw)


def _spec(seed: int = 0) -> RunSpec:
    return RunSpec(
        task=ARM.task,
        method=ARM.method,
        score=None,
        seed=seed,
        step_budget=100,
        num_envs=8,
        rollout_len=8,
        ppo=dataclasses.replace(START_CONFIG, minibatch_size=16),
        eval_every_steps=50,
        device="cpu",
    )


def _job(seed: int = 0) -> Job:
    return Job(arm=ARM, seed=seed, rung=0, step_budget=100)


def _ok_result(spec: RunSpec) -> RunResult:
    return make_result(
        arm_id=spec.arm_id(),
        seed=spec.seed,
        auc=0.25,
        final_success=0.5,
        reached_success=True,
        steps_to_first_success=40,
        env_steps_train=spec.step_budget,
        env_steps_extra={"walk": 0},
        wall_s=0.01,
    )


def ok_runner(spec: RunSpec) -> RunResult:
    return _ok_result(spec)


def raising_runner(spec: RunSpec) -> RunResult:
    raise FloatingPointError(f"NaN loss in seed {spec.seed}")


def value_error_runner(spec: RunSpec) -> RunResult:
    del spec
    raise ValueError("boom")


def non_finite_runner(spec: RunSpec) -> RunResult:
    del spec
    raise NonFiniteError({"what": "obs", "iteration": 7, "env_steps": 100})


def sigkill_runner(spec: RunSpec) -> RunResult:
    del spec
    os.kill(os.getpid(), signal.SIGKILL)  # what the OOM killer does
    raise AssertionError("unreachable")


def hanging_runner(spec: RunSpec) -> RunResult:
    del spec
    threading.Event().wait(600.0)  # a stuck solver; the pool must kill it
    raise AssertionError("not killed")


def orphaning_runner(spec: RunSpec) -> RunResult:
    """Dies, leaving a grandchild that holds the result pipe open for 20 s."""
    del spec
    if os.fork() == 0:
        threading.Event().wait(20.0)
        os._exit(0)
    os._exit(1)


def _grandchild_pid_file(seed: int) -> Path:
    return Path(tempfile.gettempdir()) / f"resetsweep-test-grandchild-{seed}.pid"


def grandchild_runner(spec: RunSpec) -> RunResult:
    """Starts a long-lived grandchild (like wandb-core), records its pid, then hangs."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    _grandchild_pid_file(spec.seed).write_text(str(proc.pid))
    threading.Event().wait(600.0)
    raise AssertionError("not killed")


def not_a_result_runner(spec: RunSpec) -> RunResult:
    del spec
    return 42  # type: ignore[return-value] # a worker sending something that is not a RunResult


def wrong_id_runner(spec: RunSpec) -> RunResult:
    return dataclasses.replace(_ok_result(spec), arm_id="0" * 16)


def _poll_until(pool: WorkerPool, n: int) -> list[RunResult]:
    """Poll until `n` results arrived; bounded by POLL_LIMIT_S."""
    out: list[RunResult] = []
    deadline = time.monotonic() + POLL_LIMIT_S
    while len(out) < n:
        if time.monotonic() > deadline:
            raise TimeoutError(f"only {len(out)} of {n} results in {POLL_LIMIT_S} s")
        out += pool.poll(timeout_s=1.0)
    return out


def test_worker_returns_runner_result() -> None:
    spec = _spec()
    with _pool(n_workers=1, device="cpu", runner=ok_runner) as pool:
        pool.submit(_job(), spec, timeout_s=POLL_LIMIT_S)
        (result,) = _poll_until(pool, 1)

        assert pool.running() == []
    assert result == _ok_result(spec)


def test_worker_crash_returns_failed_result() -> None:
    spec = _spec(seed=3)
    with _pool(n_workers=1, device="cpu", runner=raising_runner) as pool:
        pool.submit(_job(seed=3), spec, timeout_s=POLL_LIMIT_S)
        (result,) = _poll_until(pool, 1)

    assert (result.status, result.arm_id, result.seed) == ("failed", spec.arm_id(), 3)
    assert result.error == "FloatingPointError('NaN loss in seed 3')"
    assert result.failure_kind == "training"
    assert math.isnan(result.auc)


def test_a_runner_raising_value_error_is_a_training_failure() -> None:
    with _pool(n_workers=1, device="cpu", runner=value_error_runner) as pool:
        pool.submit(_job(), _spec(), timeout_s=POLL_LIMIT_S)
        (result,) = _poll_until(pool, 1)

    assert (result.status, result.failure_kind) == ("failed", "training")
    assert result.error == "ValueError('boom')"


def test_a_runner_raising_non_finite_error_is_a_non_finite_failure() -> None:
    with _pool(n_workers=1, device="cpu", runner=non_finite_runner) as pool:
        pool.submit(_job(), _spec(), timeout_s=POLL_LIMIT_S)
        (result,) = _poll_until(pool, 1)

    assert (result.status, result.failure_kind) == ("failed", "non_finite")
    assert result.error is not None
    assert "non-finite obs at iteration 7 (env step 100)" in result.error


def test_worker_killed_by_signal_returns_failed_result() -> None:
    spec = _spec()
    with WorkerPool(n_workers=1, device="cpu", runner=sigkill_runner) as pool:
        pool.submit(_job(), spec, timeout_s=POLL_LIMIT_S)
        (result,) = _poll_until(pool, 1)

    assert result.status == "failed"
    assert result.error == "worker died without a result: exit code -9 (SIGKILL)"
    assert result.failure_kind == "worker_died"


def test_worker_over_timeout_is_killed_and_failed() -> None:
    spec = _spec()
    with WorkerPool(n_workers=1, device="cpu", runner=hanging_runner) as pool:
        pool.submit(_job(), spec, timeout_s=0.5)
        (result,) = _poll_until(pool, 1)

    assert result.status == "failed"
    assert result.error == "timed out after 0.5 s; worker killed"
    assert result.failure_kind == "timeout"


def test_kill_stops_worker_without_a_result() -> None:
    with WorkerPool(n_workers=1, device="cpu", runner=hanging_runner) as pool:
        pool.submit(_job(), _spec(), timeout_s=POLL_LIMIT_S)
        pool.kill(_job())
        later = pool.poll(timeout_s=0.1)

        assert (pool.running(), later, pool.free_slots()) == ([], [], 1)


def test_a_result_for_another_spec_raises_naming_both() -> None:
    spec = _spec()
    with (
        _pool(n_workers=1, device="cpu", runner=wrong_id_runner) as pool,
        pytest.raises(WrongResultError) as e,
    ):
        pool.submit(_job(), spec, timeout_s=POLL_LIMIT_S)
        _poll_until(pool, 1)

    message = str(e.value)
    assert "('0000000000000000', 0)" in message
    assert f"({spec.arm_id()!r}, 0)" in message


def test_an_unknown_worker_message_is_worker_died_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="resetsweep.sweep.pool")
    spec = _spec(seed=5)
    with _pool(n_workers=1, device="cpu", runner=not_a_result_runner) as pool:
        pool.submit(_job(seed=5), spec, timeout_s=POLL_LIMIT_S)
        (result,) = _poll_until(pool, 1)

    assert (result.status, result.failure_kind) == ("failed", "worker_died")
    (record,) = [r for r in caplog.records if "unknown message" in r.getMessage()]
    assert record.levelno == logging.WARNING
    assert spec.arm_id() in record.getMessage() and "seed 5" in record.getMessage()
    assert "'ok'" in record.getMessage() and "int" in record.getMessage()


@pytest.mark.parametrize(
    "payload", [("only text",), ("text", "oom"), ("text", "training", "extra")]
)
def test_a_malformed_err_payload_raises_naming_it(payload: tuple[object, ...]) -> None:
    with pytest.raises(AssertionError, match=re.escape(repr(payload))):
        _raised_failure(payload)


def test_a_well_formed_err_payload_gives_its_text_and_kind() -> None:
    assert _raised_failure(("boom", "non_finite")) == ("boom", "non_finite")


def parent_pid_runner(spec: RunSpec) -> RunResult:
    """An ok result carrying its worker's parent pid in `env_steps_extra`."""
    return dataclasses.replace(_ok_result(spec), env_steps_extra={"ppid": os.getppid()})


@pytest.mark.parametrize(
    ("start_method", "child_of_the_pool"), [("spawn", True), ("forkserver", False)]
)
def test_start_method_picks_how_workers_start(
    start_method: Literal["spawn", "forkserver"], child_of_the_pool: bool
) -> None:
    # spawn (the default): the pool starts each worker itself. forkserver: a server process,
    # which imported this module once, forks each worker, so a worker skips the imports.
    with WorkerPool(
        n_workers=1, device="cpu", runner=parent_pid_runner, start_method=start_method
    ) as pool:
        pool.submit(_job(), _spec(), timeout_s=POLL_LIMIT_S)
        (result,) = _poll_until(pool, 1)

    assert result.status == "ok"
    assert (result.env_steps_extra["ppid"] == os.getpid()) is child_of_the_pool


def test_forkserver_is_refused_for_cuda_and_unknown_methods_are_refused() -> None:
    with pytest.raises(ValueError, match="forkserver.*cpu"):
        WorkerPool(
            n_workers=1, device="cuda:0", runner=ok_runner, start_method="forkserver"
        )
    with pytest.raises(ValueError, match="start_method"):
        WorkerPool(
            n_workers=1,
            device="cpu",
            runner=ok_runner,
            start_method="fork",  # pyright: ignore[reportArgumentType] # the refusal under test
        )


def test_submit_rejects_when_full() -> None:
    pool = _pool(n_workers=1, device="cpu", runner=hanging_runner)
    try:
        pool.submit(_job(0), _spec(0), timeout_s=POLL_LIMIT_S)
        with pytest.raises(RuntimeError, match="no free worker"):
            pool.submit(_job(1), _spec(1), timeout_s=POLL_LIMIT_S)
    finally:
        pool.close()


def test_submit_rejects_spec_for_another_device() -> None:
    with (
        WorkerPool(n_workers=1, device="cuda:0", runner=ok_runner) as pool,
        pytest.raises(ValueError, match="spec.device 'cpu' != pool device 'cuda:0'"),
    ):
        pool.submit(_job(), _spec(), timeout_s=1.0)


def test_submit_rejects_job_spec_mismatch() -> None:
    with (
        _pool(n_workers=1, device="cpu", runner=ok_runner) as pool,
        pytest.raises(ValueError, match="job seed 1 != spec seed 0"),
    ):
        pool.submit(_job(seed=1), _spec(seed=0), timeout_s=1.0)


def test_constructor_rejects_zero_workers() -> None:
    with pytest.raises(ValueError, match="n_workers must be >= 1"):
        _pool(n_workers=0, device="cpu", runner=ok_runner)


def test_failed_result_has_nan_scores_and_given_error() -> None:
    spec = _spec(seed=2)

    result = failed_result(spec, "boom", kind="training", wall_s=1.5)

    assert (result.arm_id, result.seed, result.status, result.error, result.wall_s) == (
        spec.arm_id(),
        2,
        "failed",
        "boom",
        1.5,
    )
    assert result.failure_kind == "training"
    assert math.isnan(result.final_success)
    assert (result.reached_success, result.steps_to_first_success) == (False, None)


def test_run_log_path_names_arm_id_and_seed(tmp_path: Path) -> None:
    spec = _spec(seed=4)
    cfg = RunnerConfig(project="p", group="g", wandb_mode="disabled", runs_dir=tmp_path)

    assert run_log_path(cfg.runs_dir, spec) == tmp_path / f"{spec.arm_id()}-s4.jsonl"


def test_worker_death_is_seen_even_if_a_grandchild_holds_the_pipe() -> None:
    with WorkerPool(n_workers=1, device="cpu", runner=orphaning_runner) as pool:
        pool.submit(_job(), _spec(), timeout_s=POLL_LIMIT_S)
        start = time.monotonic()
        (result,) = _poll_until(pool, 1)
        waited = time.monotonic() - start

    assert result.error == "worker died without a result: exit code 1"
    assert waited < 15.0  # not the 20 s until the grandchild lets go of the pipe


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_until(cond: Callable[[], bool], limit_s: float) -> bool:
    deadline = time.monotonic() + limit_s
    while time.monotonic() < deadline:
        if cond():
            return True
        threading.Event().wait(0.1)
    return cond()


def test_kill_also_kills_the_workers_grandchildren() -> None:
    seed = os.getpid()  # unique per test process: names the pid file
    pid_file = _grandchild_pid_file(seed)
    pid_file.unlink(missing_ok=True)
    with WorkerPool(n_workers=1, device="cpu", runner=grandchild_runner) as pool:
        pool.submit(_job(seed), _spec(seed), timeout_s=POLL_LIMIT_S)
        assert _wait_until(
            lambda: pid_file.exists() and pid_file.read_text() != "", POLL_LIMIT_S
        )
        grandchild = int(pid_file.read_text())

        pool.kill(_job(seed))

    pid_file.unlink(missing_ok=True)
    assert _wait_until(lambda: not _alive(grandchild), 10.0)


def _open_fds() -> int:
    return len(os.listdir("/dev/fd"))


def test_failed_start_leaks_no_pipe_and_no_slot() -> None:
    pool = WorkerPool(n_workers=1, device="cpu", runner=lambda spec: _ok_result(spec))
    before = _open_fds()

    with pytest.raises(AttributeError, match="Can.t get local object"):
        pool.submit(_job(), _spec(), timeout_s=1.0)

    assert (_open_fds(), pool.running(), pool.free_slots()) == (before, [], 1)
    pool.close()


# --- hang guard (final-review I5) -----------------------------------------------------------------


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _beat(path: Path, n: int) -> None:
    os.utime(path, ns=(n * 10**9, n * 10**9))  # strictly increasing mtimes, no sleep


def test_job_with_progress_is_not_killed_past_hang_s(tmp_path: Path) -> None:
    clock = _Clock()
    beat = tmp_path / "job.heartbeat"
    beat.touch()
    with _pool(n_workers=1, device="cpu", runner=hanging_runner, clock=clock) as pool:
        pool.submit(_job(), _spec(), timeout_s=10_000.0, heartbeat=beat, hang_s=100.0)
        for n, t in enumerate((50.0, 140.0, 230.0), start=1):
            clock.t = t
            _beat(beat, n)
            assert pool.poll(timeout_s=0.0) == []
        clock.t = 320.0  # 90 s since the last beat seen at 230
        assert pool.poll(timeout_s=0.0) == []
        assert pool.running() == [_job()]


def test_job_without_progress_for_hang_s_is_killed_and_failed(tmp_path: Path) -> None:
    clock = _Clock()
    beat = tmp_path / "job.heartbeat"
    with WorkerPool(
        n_workers=1, device="cpu", runner=hanging_runner, clock=clock
    ) as pool:
        pool.submit(_job(), _spec(), timeout_s=10_000.0, heartbeat=beat, hang_s=100.0)
        clock.t = 60.0
        beat.touch()  # first progress seen at 60
        assert pool.poll(timeout_s=0.0) == []
        clock.t = 161.0

        (result,) = pool.poll(timeout_s=0.0)

    assert result.status == "failed"
    assert result.error is not None and "no progress for 100" in result.error
    assert result.failure_kind == "hang"


def test_progress_does_not_lift_the_absolute_ceiling(tmp_path: Path) -> None:
    clock = _Clock()
    beat = tmp_path / "job.heartbeat"
    with WorkerPool(
        n_workers=1, device="cpu", runner=hanging_runner, clock=clock
    ) as pool:
        pool.submit(_job(), _spec(), timeout_s=150.0, heartbeat=beat, hang_s=100.0)
        clock.t = 80.0
        beat.touch()
        assert pool.poll(timeout_s=0.0) == []
        clock.t = 151.0
        _beat(beat, 2)

        (result,) = pool.poll(timeout_s=0.0)

    assert result.error is not None and "timed out after 150" in result.error


def test_hang_s_needs_a_heartbeat_path() -> None:
    with (
        _pool(n_workers=1, device="cpu", runner=ok_runner) as pool,
        pytest.raises(ValueError, match="heartbeat"),
    ):
        pool.submit(_job(), _spec(), timeout_s=10.0, hang_s=5.0)


def test_heartbeat_sink_touches_the_file_on_every_log(tmp_path: Path) -> None:
    from resetsweep.metrics import JsonlSink
    from resetsweep.sweep.pool import HeartbeatSink, heartbeat_path

    spec = _spec()
    path = heartbeat_path(tmp_path, spec)
    sink = HeartbeatSink(path, JsonlSink(tmp_path / "m.jsonl"))
    assert path.name == f"{spec.arm_id()}-s{spec.seed}.heartbeat"
    assert not path.exists()

    sink.log(0, {"x": 1.0})
    first = path.stat().st_mtime_ns
    _beat(path, 1)  # set an old mtime, then a log must move it forward again
    sink.log(1, {"x": 2.0})
    sink.close()

    assert path.stat().st_mtime_ns > 10**9
    assert first > 0


# --- persistent workers -------------------------------------------------------------------------

SEED_RAISES, SEED_SIGKILL, SEED_HANGS, SEED_SLOW = 3, 4, 5, 6


def _pid_file(seed: int) -> Path:
    """Where `scripted_runner` records its worker's pid; named by the test process's pid."""
    return (
        Path(tempfile.gettempdir())
        / f"resetsweep-test-worker-{os.getppid()}-{seed}.pid"
    )


def _test_pid_file(seed: int) -> Path:
    return (
        Path(tempfile.gettempdir()) / f"resetsweep-test-worker-{os.getpid()}-{seed}.pid"
    )


def scripted_runner(spec: RunSpec) -> RunResult:
    """Behaves by seed; an ok result carries its worker's pid in `env_steps_extra`."""
    if spec.seed == SEED_RAISES:
        raise FloatingPointError(f"NaN loss in seed {spec.seed}")
    if spec.seed == SEED_SIGKILL:
        os.kill(os.getpid(), signal.SIGKILL)
    if spec.seed == SEED_HANGS:
        _pid_file(spec.seed).write_text(str(os.getpid()))
        threading.Event().wait(600.0)
        raise AssertionError("not killed")
    if spec.seed == SEED_SLOW:
        threading.Event().wait(2.0)
    return dataclasses.replace(_ok_result(spec), env_steps_extra={"pid": os.getpid()})


def _pid(result: RunResult) -> int:
    assert result.status == "ok", result
    return result.env_steps_extra["pid"]


def _run_one(
    pool: WorkerPool, seed: int, *, timeout_s: float = POLL_LIMIT_S
) -> RunResult:
    pool.submit(_job(seed), _spec(seed), timeout_s=timeout_s)
    (result,) = _poll_until(pool, 1)
    return result


def test_consecutive_jobs_on_one_slot_reuse_the_worker_process() -> None:
    with _pool(n_workers=1, device="cpu", runner=scripted_runner) as pool:
        first = _pid(_run_one(pool, 0))
        second = _pid(_run_one(pool, 1))

    assert first == second != os.getpid()


def test_failed_runner_keeps_the_worker_for_the_next_job() -> None:
    with _pool(n_workers=1, device="cpu", runner=scripted_runner) as pool:
        before = _pid(_run_one(pool, 0))
        failed = _run_one(pool, SEED_RAISES)
        after = _pid(_run_one(pool, 1))

    assert failed.error == "FloatingPointError('NaN loss in seed 3')"
    assert before == after


def test_worker_crash_fails_the_job_and_respawns_the_slot() -> None:
    with WorkerPool(n_workers=1, device="cpu", runner=scripted_runner) as pool:
        before = _pid(_run_one(pool, 0))
        crashed = _run_one(pool, SEED_SIGKILL)
        after = _pid(_run_one(pool, 1))

        assert pool.free_slots() == 1
    assert crashed.error == "worker died without a result: exit code -9 (SIGKILL)"
    assert before != after


def test_timeout_kills_the_worker_and_respawns_the_slot() -> None:
    with WorkerPool(n_workers=1, device="cpu", runner=scripted_runner) as pool:
        before = _pid(_run_one(pool, 0))
        timed_out = _run_one(pool, SEED_HANGS, timeout_s=0.5)
        after = _pid(_run_one(pool, 1))

    assert timed_out.error == "timed out after 0.5 s; worker killed"
    assert before != after


def test_kill_respawns_the_slot_and_leaves_the_other_slots_job_running() -> None:
    pid_file = _test_pid_file(SEED_HANGS)
    pid_file.unlink(missing_ok=True)
    with WorkerPool(n_workers=2, device="cpu", runner=scripted_runner) as pool:
        pool.submit(_job(SEED_HANGS), _spec(SEED_HANGS), timeout_s=POLL_LIMIT_S)
        pool.submit(_job(SEED_SLOW), _spec(SEED_SLOW), timeout_s=POLL_LIMIT_S)
        assert _wait_until(
            lambda: pid_file.exists() and pid_file.read_text() != "", POLL_LIMIT_S
        )
        killed = int(pid_file.read_text())

        pool.kill(_job(SEED_HANGS))
        (slow,) = _poll_until(pool, 1)
        pool.submit(_job(0), _spec(0), timeout_s=POLL_LIMIT_S)
        pool.submit(_job(1), _spec(1), timeout_s=POLL_LIMIT_S)
        later = _poll_until(pool, 2)

    pid_file.unlink(missing_ok=True)
    assert _wait_until(lambda: not _alive(killed), 10.0)
    assert slow.seed == SEED_SLOW and _pid(slow) != killed
    assert sorted(r.seed for r in later) == [0, 1]
    later_pids = {_pid(r) for r in later}
    # one job per slot: the slow job's worker, reused, and the killed slot's new worker
    assert len(later_pids) == 2 and _pid(slow) in later_pids
    assert killed not in later_pids


def test_hang_guard_kills_the_worker_and_respawns_the_slot(tmp_path: Path) -> None:
    clock = _Clock()
    beat = tmp_path / "job.heartbeat"
    with WorkerPool(
        n_workers=1, device="cpu", runner=scripted_runner, clock=clock
    ) as pool:
        before = _pid(_run_one(pool, 0))
        pool.submit(
            _job(SEED_HANGS),
            _spec(SEED_HANGS),
            timeout_s=10_000.0,
            heartbeat=beat,
            hang_s=100.0,
        )
        clock.t = 101.0
        (hung,) = pool.poll(timeout_s=0.0)
        after = _pid(_run_one(pool, 1))

    assert hung.error is not None and "no progress for 100" in hung.error
    assert before != after


def dying_warm_up() -> None:
    os._exit(3)  # an import or Warp init that kills the worker before it is ready


def test_workers_that_die_during_startup_three_times_raise() -> None:
    with pytest.raises(RuntimeError, match="died during startup 3 times in a row"):
        WorkerPool(
            n_workers=1, device="cpu", runner=scripted_runner, warm_up=dying_warm_up
        )

    assert _wait_until(lambda: multiprocessing.active_children() == [], 10.0)


def counting_warm_up(log: Path) -> None:
    """Records its worker's pid after a pause standing in for torch/warp imports and Warp init."""
    threading.Event().wait(0.5)
    with log.open("a") as f:
        f.write(f"{os.getpid()}\n")


def test_the_pool_starts_warm_workers_so_jobs_pay_no_startup() -> None:
    # The test names the log and hands it to the warm-up: a forkserver worker's parent is the
    # server, not this process, so the worker cannot derive the name from its parent pid.
    log = Path(tempfile.gettempdir()) / f"resetsweep-test-warm-{os.getpid()}.log"
    log.unlink(missing_ok=True)
    with WorkerPool(
        n_workers=2,
        device="cpu",
        runner=scripted_runner,
        warm_up=functools.partial(counting_warm_up, log),
    ) as pool:
        warmed_at_return = [int(p) for p in log.read_text().split()]
        job_pids = {_pid(_run_one(pool, seed)) for seed in (0, 1, 2, 7)}
        warmed_after_jobs = [int(p) for p in log.read_text().split()]
    log.unlink(missing_ok=True)

    # Both workers finished warming up before the constructor returned ...
    assert len(warmed_at_return) == 2 and len(set(warmed_at_return)) == 2
    # ... and the jobs ran on those workers, with no further warm-up.
    assert warmed_after_jobs == warmed_at_return
    assert job_pids <= set(warmed_at_return)


def test_recycle_on_error_runs_the_next_job_on_a_new_worker() -> None:
    with WorkerPool(
        n_workers=1, device="cpu", runner=scripted_runner, recycle_on_error=True
    ) as pool:
        before = _pid(_run_one(pool, 0))
        failed = _run_one(pool, SEED_RAISES)
        after = _pid(_run_one(pool, 1))

    assert failed.error == "FloatingPointError('NaN loss in seed 3')"
    assert before != after


def test_a_cuda_pool_recycles_a_worker_whose_job_raised_by_default() -> None:
    # The runner never touches CUDA, so this runs anywhere; only the pool's device differs.
    def cuda(seed: int) -> RunSpec:
        return dataclasses.replace(_spec(seed), device="cuda:0")

    with WorkerPool(n_workers=1, device="cuda:0", runner=scripted_runner) as pool:
        results = []
        for seed in (0, SEED_RAISES, 1):
            pool.submit(_job(seed), cuda(seed), timeout_s=POLL_LIMIT_S)
            results += _poll_until(pool, 1)

    before, failed, after = results
    assert failed.status == "failed"
    assert _pid(before) != _pid(after)


def test_close_leaves_no_live_children() -> None:
    pool = WorkerPool(n_workers=2, device="cpu", runner=scripted_runner)
    _run_one(pool, 0)
    pool.submit(_job(SEED_HANGS), _spec(SEED_HANGS), timeout_s=POLL_LIMIT_S)
    assert multiprocessing.active_children() != []

    pool.close()
    pool.close()  # idempotent

    assert multiprocessing.active_children() == []
    _test_pid_file(SEED_HANGS).unlink(missing_ok=True)


# --- state isolation between jobs in one worker ---------------------------------------------------

SEED_POISON = 99


class _RaisingSink(NullSink):
    def log(self, step: int, data: dict[str, float]) -> None:
        raise RuntimeError(f"sink failed at step {step}")


class _DigestSink(NullSink):
    """Hashes every logged scalar (losses, KL, entropy, returns: they depend on the weights),
    except the wall-clock `perf/` ones."""

    def __init__(self) -> None:
        self._hash = hashlib.sha256()

    def log(self, step: int, data: dict[str, float]) -> None:
        for key in sorted(data):
            if not key.startswith("perf/"):
                self._hash.update(f"{step}|{key}|{data[key]!r};".encode())

    def digest(self) -> int:
        return int(self._hash.hexdigest()[:15], 16)  # fits env_steps_extra's int values


def training_runner(spec: RunSpec) -> RunResult:
    """Trains `spec` for real and returns the digest of everything it logged in
    `env_steps_extra["log_digest"]`; seed SEED_POISON fails at its first log, having moved the
    global RNGs and built a sim, so the next job in the worker starts from dirty state."""
    if spec.seed == SEED_POISON:
        return run(spec, _RaisingSink())
    sink = _DigestSink()
    result = run(spec, sink)
    extra = {**result.env_steps_extra, "log_digest": sink.digest()}
    return dataclasses.replace(result, env_steps_extra=extra)


# The compared result carries a digest of every logged scalar, which depends on the weights;
# success counts alone (0-2 of 16 episodes here) missed an unseeded generator about 1 time in
# 10. claw/ball/random: the score and proposal path, and a policy that succeeds sometimes.
DETERMINISM_ARM = Arm(
    task="claw",
    task_kw=(),
    method="ball",
    method_kw=(("p_task", 0.5),),
    score="random",
    score_kw=(),
)
DETERMINISM_OTHER_SEED = 1


def _determinism_job(seed: int) -> tuple[Job, RunSpec]:
    spec = dataclasses.replace(
        _spec(seed),
        task=DETERMINISM_ARM.task,
        method=DETERMINISM_ARM.method,
        method_kw=DETERMINISM_ARM.method_kwargs(),
        score=DETERMINISM_ARM.score,
        eval_n=16,
        # Only the two evals `run` requires (step 0 and the end): evals are most of the cost.
        eval_every_steps=100,
    )
    return Job(arm=DETERMINISM_ARM, seed=seed, rung=0, step_budget=100), spec


def _scores(result: RunResult) -> dict[str, Any]:
    """Every field but the wall times, as the scheduler writes it: NaN as null, so a NaN field (an
    ok run's `pool_success_share` with no pool episode) compares equal to itself."""
    assert result.status == "ok", result
    # Null would equal null: the scores themselves must be numbers to compare.
    scores = (
        result.auc,
        result.final_success,
        result.success_at_start,
        result.best_success,
    )
    assert all(math.isfinite(v) for v in scores), result
    return _result_to_json(
        dataclasses.replace(result, wall_s=0.0, train_wall_s=0.0, eval_wall_s=0.0)
    )


def test_same_spec_twice_in_one_worker_gives_identical_results() -> None:
    with WorkerPool(n_workers=1, device="cpu", runner=training_runner) as pool:
        results = []
        for seed in (0, 0, SEED_POISON, 0, DETERMINISM_OTHER_SEED):
            pool.submit(*_determinism_job(seed), timeout_s=POLL_LIMIT_S)
            results += _poll_until(pool, 1)

    first, second, poisoned, after_failure, other_seed = results
    # Guard: another seed changes the digest of what was logged, so the equality below can fail.
    digests = {r.env_steps_extra["log_digest"] for r in (first, other_seed)}
    assert len(digests) == 2, digests
    assert poisoned.status == "failed"
    assert poisoned.error is not None and "sink failed" in poisoned.error
    assert _scores(first) == _scores(second) == _scores(after_failure)
    assert first.env_steps_train > 0
