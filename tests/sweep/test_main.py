"""`sweep-run` (spec sections 7 and 8; Review Focus 1 and 2).

`main` runs with the fake clock and fake pool of tests/sweep/conftest.py: no process is spawned,
nothing sleeps. Prices give 0.01 USD per pod-second (GPU 36 USD/h; the 20 GB volume adds
0.0019 USD/h). Grid and budget overrides keep calibration to about 1.5 USD of fake time.
"""

import dataclasses
import json
import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from resetsweep.ppo.update import START_CONFIG
from resetsweep.sweep import main as sweep_main
from resetsweep.sweep.arms import SPARSE_TASKS, arm_space, group_label, variant_groups
from resetsweep.sweep.budget import BudgetGuard
from resetsweep.sweep.calibration import (
    CalibrationRecord,
    FamilyPlan,
    Plan,
    UnmeasuredSettingsError,
    chosen_lr,
    family_of,
    ppo_for,
)
from resetsweep.sweep.learnability import ArmNumbers, GateRecord, GateVerdict
from resetsweep.sweep.main import (
    BudgetTooSmallError,
    SettingsError,
    SweepLoop,
    load_settings,
    main,
    project_full_ladder,
    size_rungs,
    size_smoke_rung,
)
from resetsweep.sweep.pilot import load_pilot_spec
from resetsweep.sweep.pool import RunnerConfig
from resetsweep.sweep.scheduler import (
    ConflictingResultError,
    Job,
    UnknownJobResultError,
)
from resetsweep.train import RunResult, RunSpec

ARM_UNIFORM = next(
    a for a in arm_space("rung0") if a.label() == "pendulum_sparse/uniform/-"
)
ARM_VISITED = next(
    a
    for a in arm_space("rung0")
    if a.label() == "pendulum_sparse/visited[p_task=0.5]/-"
)


# The commit the tests' sweeps and pilots run at (REPO_REF) and their gate files record.
COMMIT = "0123456789abcdef0123456789abcdef01234567"
OTHER_COMMIT = "fedcba9876543210fedcba9876543210fedcba98"


def _env(tmp_path: Path, **kw: str) -> dict[str, str]:
    """The test settings, on commit `COMMIT`. Unless `kw` names a gate file, a passing
    learnability gate (every sparse task and task variant learned, at the fake world's plan,
    measured at `COMMIT`) is written under `tmp_path/"gate"` and used (preflight ruling
    F11)."""
    env = {
        "REPO_REF": COMMIT,
        "SWEEP_CAP_USD": "20",
        "SWEEP_GPU_USD_PER_H": "36",
        "SWEEP_STATE_DIR": str(tmp_path / "sweep"),
        "WANDB_MODE": "disabled",
        "SWEEP_NUM_ENVS_GRID": "64,128,256",
        "SWEEP_WORKERS_GRID": "1,2,4",
        "SWEEP_ROLLOUT_LEN": "8",
        "SWEEP_CALIB_STEPS": "4000",
        "SWEEP_THROUGHPUT_ITERS": "2",
        "SWEEP_EVAL_N": "16",
        # The fake world's runs are tiny; the 2M default (a paid-run guard) would refuse them.
        "SWEEP_MIN_R0_STEPS": "512",
        "SWEEP_LEARNABILITY_SPEC": str(_spec_path(tmp_path)),
    }
    if "SWEEP_LEARNABILITY_FILE" not in kw:
        env["SWEEP_LEARNABILITY_FILE"] = str(_write_gate(tmp_path, passed=ALL_GROUPS))
    return {**env, **kw}


# --- the learnability gate of the tests (spec 9.2) ---------------------------------------------

ALL_SPARSE = frozenset(SPARSE_TASKS)
VARIANTS = frozenset(group_label(g) for g in variant_groups())
ALL_GROUPS = ALL_SPARSE | VARIANTS
GATE_BUDGET = 512  # at or below every r0 these tests run (SWEEP_MIN_R0_STEPS)
# The gate's per-family settings (ruling D2-A: the sweep adopts them). N = 256 and lr = 3e-4
# are in this file's SWEEP_NUM_ENVS_GRID and LR_GRID; rollout_len 8 is SWEEP_ROLLOUT_LEN.
GATE_NUM_ENVS = 256
GATE_LR = 3e-4
ROLLOUT_LEN = 8


def _family_settings(
    num_envs: int = GATE_NUM_ENVS,
    lr: float = GATE_LR,
    rollout_len: int = ROLLOUT_LEN,
    *,
    calibrated: bool = True,
) -> dict[str, Any]:
    return {
        "num_envs": num_envs,
        "rollout_len": rollout_len,
        "calibrated": calibrated,
        "ppo": dataclasses.asdict(ppo_for(lr, num_envs, rollout_len)),
    }


def _spec_path(tmp_path: Path) -> Path:
    """The tests' spec file, written with the defaults unless a test wrote its own."""
    path = tmp_path / "gate" / "learnability.toml"
    return path if path.exists() else _gate_spec(tmp_path)


def _gate_spec(
    tmp_path: Path, *, seeds: str = "[10000]", budget_steps: int = GATE_BUDGET
) -> Path:
    """The tests' `pilots/learnability.toml`: every gated group, a budget below every r0."""
    tables = [f'[[groups]]\ntask = "{t}"' for t in sorted(ALL_SPARSE)]
    for task, kw in variant_groups():
        inner = ", ".join(f"{k} = {v}" for k, v in kw)
        tables.append(f'[[groups]]\ntask = "{task}"\ntask_kw = {{ {inner} }}')
    groups = "\n".join(tables)
    path = tmp_path / "gate" / "learnability.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'name = "learnability"\nbudget_steps = {budget_steps}\nseeds = {seeds}\n'
        f"gate = true\n{groups}\n",
        encoding="utf-8",
    )
    return path


def _verdict(group: str, *, passed: bool) -> GateVerdict:
    best = 0.5 if passed else 0.0
    return GateVerdict(
        group=group,
        passed=passed,
        reason="learned" if passed else "no_learning",
        best_arm="uniform",
        best_seed=10000,
        best_success=best,
        best_rise=best,
        storm_seed=None,
        n_arms=1,
        n_arms_failed=0,
        n_ok=1,
        n_failed=0,
        n_infra=0,
        arms=(
            ArmNumbers(
                arm="uniform",
                n_ok=1,
                n_failed=0,
                n_infra=0,
                n_passing=int(passed),
                best_success=best,
                best_rise=best,
            ),
        ),
    )


def _write_gate(
    tmp_path: Path,
    *,
    passed: frozenset[str] | set[str],
    failed: frozenset[str] | set[str] = frozenset(),
    budget_steps: int = GATE_BUDGET,
    num_envs: int = GATE_NUM_ENVS,
    lr: float = GATE_LR,
    rollout_len: int = ROLLOUT_LEN,
    ppo: dict[str, Any] | None = None,
    minibatch_size: int | None = None,
    spec_sha256: str | None = None,
    best_success: float = 0.5,
    uncalibrated: dict[str, tuple[int, float]] | None = None,
    code_commit: str | None = COMMIT,
) -> Path:
    """A gate file for the tests' spec. `ppo` overrides PPO fields after the rest is built;
    `uncalibrated` gives families the pilot planned on the fallback, at (num_envs, lr)."""
    settings = {}
    for family in sorted({family_of(t) for t in ALL_SPARSE}):
        n, r, calibrated = num_envs, lr, True
        if uncalibrated and family in uncalibrated:
            (n, r), calibrated = uncalibrated[family], False
        row = _family_settings(n, r, rollout_len, calibrated=calibrated)
        row["ppo"].update(ppo or {})
        if minibatch_size is not None:
            row["ppo"]["minibatch_size"] = minibatch_size
        settings[family] = row
    verdicts = [
        dataclasses.replace(_verdict(g, passed=True), best_success=best_success)
        for g in sorted(passed)
    ] + [_verdict(g, passed=False) for g in sorted(failed)]
    digest = load_pilot_spec(_spec_path(tmp_path)).digest()
    record = GateRecord(
        spec_name="learnability",
        spec_sha256=spec_sha256 or digest,
        code_commit=code_commit,
        budget_steps=budget_steps,
        settings=settings,
        verdicts=tuple(verdicts),
    )
    path = tmp_path / "gate" / "learnability.json"
    record.save(path)
    return path


class RecordingSink:
    def __init__(self) -> None:
        self.tables: dict[str, Any] = {}
        self.summaries: list[dict[str, Any]] = []
        self.logs: list[tuple[float, dict[str, float]]] = []
        self.closed = False

    def log(self, elapsed_s: float, data: dict[str, float]) -> None:
        self.logs.append((elapsed_s, data))

    def log_table(
        self, name: str, columns: list[str], rows: list[list[object]]
    ) -> None:
        self.tables[name] = (columns, rows)

    def summary(self, data: dict[str, Any]) -> None:
        self.summaries.append(data)

    def close(self) -> None:
        self.closed = True


def _run(
    env: dict[str, str],
    clock: Any,
    pool_factory: Any,
    sink: RecordingSink | None = None,
) -> int:
    sink = sink or RecordingSink()
    return main(
        [],
        environ=env,
        clock=clock,
        pool_factory=pool_factory,
        report_sink_factory=lambda project, group, mode: sink,
        device="cpu",
    )


def _sweep_jobs(world: Any, session: int | None = None) -> list[Any]:
    return [
        s
        for s in world.submissions
        if s.job.rung >= 0 and (session is None or s.session == session)
    ]


def _ledger(state_dir: Path) -> list[dict[str, float]]:
    return [
        json.loads(line)
        for line in (state_dir / "ledger.jsonl").read_text().splitlines()
    ]


def _results(state_dir: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (state_dir / "results.jsonl").read_text().splitlines()
    ]


# --- settings ----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["SWEEP_CAP_USD", "SWEEP_GPU_USD_PER_H"])
def test_settings_missing_price_names_the_variable(tmp_path: Path, name: str) -> None:
    env = _env(tmp_path)
    del env[name]

    with pytest.raises(SettingsError, match=f"^{name} is not set"):
        load_settings(env)


@pytest.mark.parametrize("value", ["abc", "-3", "0", "nan", "inf", ""])
def test_settings_invalid_price_names_the_variable_not_the_value(
    tmp_path: Path, value: str
) -> None:
    env = _env(tmp_path, SWEEP_GPU_USD_PER_H=value)

    with pytest.raises(
        SettingsError, match="^SWEEP_GPU_USD_PER_H must be a finite number > 0$"
    ):
        load_settings(env)


def test_settings_defaults(tmp_path: Path) -> None:
    env = {"SWEEP_CAP_USD": "100", "SWEEP_GPU_USD_PER_H": "2.5"}

    s = load_settings(env)

    assert (s.state_dir, s.wandb_project, s.wandb_mode, s.smoke) == (
        Path("/workspace/sweep"),
        "reset-curriculum-sweep",
        "online",
        False,
    )
    assert (s.num_envs_grid, s.workers_grid, s.rollout_len, s.r0_steps) == (
        (2048, 4096, 8192),
        (1, 2, 4),
        24,
        None,
    )


def test_settings_read_sweep_tie_seed(tmp_path: Path) -> None:
    assert load_settings(_env(tmp_path)).tie_seed is None
    assert load_settings(_env(tmp_path, SWEEP_TIE_SEED="11")).tie_seed == 11
    with pytest.raises(SettingsError, match="^SWEEP_TIE_SEED must be"):
        load_settings(_env(tmp_path, SWEEP_TIE_SEED="-3"))


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("SWEEP_ROLLOUT_LEN", "\u00b2"),  # "²": str.isdigit() is True, int() raises
        ("SWEEP_EVAL_N", "1\u0663"),  # an Arabic-Indic digit
        ("SWEEP_NUM_ENVS_GRID", "64,\u00b2"),
        ("SWEEP_TIE_SEED", "\u00b2"),
    ],
)
def test_settings_reject_non_ascii_digits_as_bad_settings(
    tmp_path: Path, name: str, value: str
) -> None:
    with pytest.raises(SettingsError, match=f"^{name} must be"):
        load_settings(_env(tmp_path, **{name: value}))


def test_main_returns_2_on_a_non_ascii_digit(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    assert _run(_env(tmp_path, SWEEP_ROLLOUT_LEN="\u00b2"), clock, pool_factory) == 2


def test_settings_reject_unknown_wandb_mode(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match="^WANDB_MODE must be one of"):
        load_settings(_env(tmp_path, WANDB_MODE="dryrun"))


def test_main_returns_2_on_bad_settings(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    env = _env(tmp_path)
    del env["SWEEP_CAP_USD"]

    assert _run(env, clock, pool_factory) == 2


# --- rung sizing -------------------------------------------------------------------------------


def _family(name: str, steps_per_s: float, overhead_s: float = 4.0) -> FamilyPlan:
    return FamilyPlan(
        family=name,
        ppo=START_CONFIG,
        num_envs=64,
        rollout_len=8,  # one rollout = 512 steps, the smallest r0 size_rungs accepts
        steps_per_s=steps_per_s,
        overhead_s=overhead_s,
        calibrated=True,
    )


PLAN = Plan(
    n_workers=2,
    families={"a": _family("a", 1000.0), "b": _family("b", 500.0)},
    fallback=_family("fallback", 500.0),
)


# Keyed (family, method): every arm here is uniform, so each job counts x1.
A, B = ("a", "uniform"), ("b", "uniform")
COUNTS = ({A: 10.0, B: 5.0}, {A: 4.0, B: 2.0}, {A: 2.0, B: 1.0})


def test_size_rungs_fits_the_whole_ladder_in_90_percent_of_remaining() -> None:
    # Per-arm cost in r0 units: seeds x budget = 2x1, 3x3, 5x9 = 2, 9, 45.
    # Pod-s per r0 step: rung 0 2 * (10/1000 + 5/500) = 0.04; rung 1 9 * (4/1000 + 2/500) =
    #   0.072; rung 2 45 * (2/1000 + 1/500) = 0.18; total 0.292.
    # Overhead (4 s per job over 2 workers): rung 0 15 * 2 * 2 = 60; rung 1 6 * 3 * 2 = 36;
    #   rung 2 3 * 5 * 2 = 30; total 126 s.
    # Budget 0.9 * 10 USD / 0.01 USD/s = 900 s -> r0 = floor((900 - 126) / 0.292) = 2650.
    sizing = size_rungs(
        arms_per_rung=COUNTS,
        plan=PLAN,
        remaining_usd=10.0,
        usd_per_s=0.01,
        min_r0_steps=1000,
    )

    assert sizing.rungs == (2650, 7950, 23850)
    # USD per rung: (2650 * 0.04 + 60) * 0.01, (2650 * 0.072 + 36) * 0.01, (2650 * 0.18 + 30) * 0.01
    assert sizing.cost_usd == pytest.approx((1.66, 2.268, 5.07))
    assert sum(sizing.cost_usd) <= 0.9 * 10.0


# Smoke-patch item 2: full runs weight each job by its measured probe slowdown. "walk" on family
# a runs 2x uniform, so 5 walk arms on a cost what 5 uniform arms on b (half a's speed) do in
# COUNTS, and the hand-computed r0 = 2650 carries over. Ignoring the factor would give
# r0 = floor((900 - 126) / (0.03 + 0.054 + 0.135)) = 3534.
W = ("a", "walk")
FACTOR_PLAN = dataclasses.replace(PLAN, method_factors={W: 2.0})
COUNTS_W = ({A: 10.0, W: 5.0}, {A: 4.0, W: 2.0}, {A: 2.0, W: 1.0})


def test_size_rungs_applies_measured_method_factors_in_full_runs() -> None:
    sizing = size_rungs(
        arms_per_rung=COUNTS_W,
        plan=FACTOR_PLAN,
        remaining_usd=10.0,
        usd_per_s=0.01,
        min_r0_steps=1000,
    )

    assert sizing.rungs == (2650, 7950, 23850)
    assert sizing.cost_usd == pytest.approx((1.66, 2.268, 5.07))


def test_size_rungs_counts_an_unprobed_method_as_uniform_in_full_runs() -> None:
    # "visited" has no probe: x1 in a full run (the loop's learned correction covers it), so
    # this is COUNTS with b's uniform arms relabelled, and r0 stays 2650.
    v = ("b", "visited")
    counts = ({A: 10.0, v: 5.0}, {A: 4.0, v: 2.0}, {A: 2.0, v: 1.0})

    sizing = size_rungs(
        arms_per_rung=counts,
        plan=FACTOR_PLAN,
        remaining_usd=10.0,
        usd_per_s=0.01,
        min_r0_steps=1000,
    )

    assert sizing.rungs[0] == 2650


def test_full_ladder_projection_sizes_the_full_ladder_at_the_hypothetical_cap() -> None:
    # remaining = cap 25 - 5 margin - 10 calibration cap = 10 USD: the size_rungs case above.
    proj = project_full_ladder(
        arms_per_rung=COUNTS_W,
        plan=FACTOR_PLAN,
        cap_usd=25.0,
        usd_per_s=0.01,
        min_r0_steps=3000,
    )

    assert proj.remaining_usd == pytest.approx(10.0)
    assert proj.arms_per_rung == pytest.approx((15.0, 6.0, 3.0))
    assert proj.r0 == 2650
    assert proj.cost_usd == pytest.approx((1.66, 2.268, 5.07))
    assert proj.would_exit_5 is True  # 2650 < 3000
    ok = project_full_ladder(
        arms_per_rung=COUNTS_W,
        plan=FACTOR_PLAN,
        cap_usd=25.0,
        usd_per_s=0.01,
        min_r0_steps=1000,
    )
    assert ok.would_exit_5 is False


def test_full_ladder_projection_with_nothing_left_after_calibration_exits_5() -> None:
    proj = project_full_ladder(
        arms_per_rung=COUNTS_W,
        plan=FACTOR_PLAN,
        cap_usd=12.0,  # 12 - 5 - 10 < 0
        usd_per_s=0.01,
        min_r0_steps=1,
    )

    assert (proj.r0, proj.would_exit_5) == (0, True)
    assert proj.remaining_usd == pytest.approx(-3.0)


def test_settings_project_cap_default_and_override(tmp_path: Path) -> None:
    assert load_settings(_env(tmp_path)).project_cap_usd == 100.0
    s = load_settings(_env(tmp_path, SWEEP_PROJECT_CAP_USD="60"))
    assert s.project_cap_usd == 60.0
    with pytest.raises(SettingsError, match="SWEEP_PROJECT_CAP_USD"):
        load_settings(_env(tmp_path, SWEEP_PROJECT_CAP_USD="lots"))


def test_smoke_logs_the_full_ladder_projection_everywhere(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state = tmp_path / "sweep"
    sink = RecordingSink()

    assert _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory, sink) == 0

    out = capsys.readouterr().out
    [line] = [x for x in out.splitlines() if x.startswith("full-ladder projection")]
    assert "smoke-calibrated" in line and "cap 100.00 USD" in line
    report = json.loads((state / "report.json").read_text())
    extra = report["extra"]
    assert extra["full_projection_cap_usd"] == 100.0
    assert extra["full_projection_min_r0_steps"] == 512.0
    assert extra["full_projection_exits_5"] in ("yes", "no")
    assert extra["full_projection_r0"] >= 0
    for k in range(3):
        assert extra[f"full_projection_arms_r{k}"] > 0
        assert extra[f"full_projection_usd_r{k}"] >= 0
    # rung 0 is the whole full arm space (rung-0 arms are always present)
    assert extra["full_projection_arms_r0"] == float(len(arm_space("rung0")))
    assert "smoke-calibrated" in str(extra["full_projection_note"])
    assert "full_projection_note" in (state / "report.md").read_text()
    assert sink.summaries[-1]["full_projection_r0"] == extra["full_projection_r0"]


def test_full_runs_do_not_log_a_full_ladder_projection(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    state = tmp_path / "sweep"
    _run(_env(tmp_path, SWEEP_R0_STEPS="10000000"), clock, pool_factory)

    extra = json.loads((state / "report.json").read_text())["extra"]
    assert not any(k.startswith("full_projection") for k in extra)


def test_size_rungs_charges_a_full_job_wall_when_the_pool_is_not_full() -> None:
    # One arm on 2 workers: the pod bills the whole job wall, r0 / (1000 / 2) + 4 s, not the
    # 1/n_workers share (r0 / 1000 + 2 s). 900 s budget -> r0 = floor((900 - 4) / 0.002).
    sizing = size_rungs(
        arms_per_rung=({A: 1.0},),
        plan=PLAN,
        remaining_usd=10.0,
        usd_per_s=0.01,
        min_r0_steps=1,
    )

    assert sizing.rungs[0] == 448_000
    assert sizing.cost_usd == pytest.approx(((448_000 * 0.002 + 4) * 0.01,))


def test_size_rungs_refuses_r0_below_the_minimum() -> None:
    with pytest.raises(BudgetTooSmallError) as info:
        size_rungs(
            arms_per_rung=COUNTS,
            plan=PLAN,
            remaining_usd=10.0,
            usd_per_s=0.01,
            min_r0_steps=3000,
        )
    message = str(info.value)
    for needle in (
        "2650",
        "3000",
        "SWEEP_MIN_R0_STEPS",
        "fewer tasks",
        "fewer arms",
        "fewer seeds",
    ):
        assert needle in message


def test_size_rungs_raises_when_overhead_alone_exceeds_the_budget() -> None:
    # 0.9 * 0.5 / 0.01 = 45 s < 96 s of overhead alone
    with pytest.raises(BudgetTooSmallError, match="r0"):
        size_rungs(
            arms_per_rung=COUNTS,
            plan=PLAN,
            remaining_usd=0.5,
            usd_per_s=0.01,
            min_r0_steps=1,
        )


def test_settings_min_r0_default_and_override(tmp_path: Path) -> None:
    env = _env(tmp_path)
    del env["SWEEP_MIN_R0_STEPS"]
    assert load_settings(env).min_r0_steps == 2_000_000
    assert load_settings(_env(tmp_path, SWEEP_MIN_R0_STEPS="512")).min_r0_steps == 512


def test_main_returns_5_when_r0_would_be_below_the_minimum(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    # Smoke-patch item 1: the exit-5 floor is for full runs only.
    env = _env(tmp_path, SWEEP_MIN_R0_STEPS="1000000000000")

    assert _run(env, clock, pool_factory) == 5
    assert not (tmp_path / "sweep" / "scheduler.json").exists()


def test_smoke_ignores_the_full_run_floor_and_clamps_r0_to_its_own(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    # Smoke uses SWEEP_SMOKE_MIN_R0_STEPS (not SWEEP_MIN_R0_STEPS) as a floor it raises r0 to,
    # never an exit-5 refusal. A cap of 2 USD leaves too little for a 300k-step smoke rung.
    env = _env(
        tmp_path,
        SWEEP_SMOKE="1",
        SWEEP_CAP_USD="2",
        SWEEP_MIN_R0_STEPS="1000000000000",
        SWEEP_SMOKE_MIN_R0_STEPS="300000",
    )

    assert _run(env, clock, pool_factory) == 0
    budgets = json.loads((tmp_path / "sweep" / "scheduler.json").read_text())["config"][
        "rung_budgets"
    ]
    assert budgets[0] == 300_000


def test_settings_smoke_sizing_defaults_and_overrides(tmp_path: Path) -> None:
    s = load_settings(_env(tmp_path))
    assert (s.smoke_min_r0_steps, s.smoke_r0_max_steps) == (100_000, 1_000_000)
    s = load_settings(
        _env(
            tmp_path,
            SWEEP_SMOKE_MIN_R0_STEPS="5000",
            SWEEP_SMOKE_R0_MAX_STEPS="70000",
        )
    )
    assert (s.smoke_min_r0_steps, s.smoke_r0_max_steps) == (5000, 70_000)
    with pytest.raises(SettingsError, match="SWEEP_SMOKE_R0_MAX_STEPS"):
        load_settings(
            _env(
                tmp_path,
                SWEEP_SMOKE_MIN_R0_STEPS="5000",
                SWEEP_SMOKE_R0_MAX_STEPS="4000",
            )
        )


# Smoke sizing (smoke-patch item 1). Counts are keyed (family, method). PLAN has a and b
# calibrated; "c" is not, so it runs on the fallback (500 steps/s, 4 s overhead).
SMOKE_PLAN = dataclasses.replace(PLAN, method_factors={("a", "walk"): 2.0})
SMOKE_COUNTS = {
    ("a", "uniform"): 1.0,  # calibrated family, uniform: x1
    ("a", "walk"): 1.0,  # measured probe: x2
    ("a", "visited"): 1.0,  # no probe: x3
    ("c", "uniform"): 1.0,  # family not calibrated: x3
}


def test_smoke_sizing_spends_half_of_remaining_with_unprobed_jobs_at_3x() -> None:
    # Pod-s per r0 step, full pool (2 workers, aggregate steps/s), 2 rung-0 seeds per arm:
    #   2 * ((1 + 2 + 3) / 1000 + 3 / 500) = 0.024; overhead 8 jobs * 4 s / 2 workers = 16 s.
    # One job wall (the slowest): c/uniform 3 * 2 / 500 = 0.012 per step + 4 s.
    # Budget 0.5 * 10 USD / 0.01 USD/s = 500 s:
    #   full pool (500 - 16) / 0.024 = 20166.7; wall (500 - 4) / 0.012 = 41333.3 -> 20166.
    sizing = size_smoke_rung(
        arms=SMOKE_COUNTS,
        plan=SMOKE_PLAN,
        remaining_usd=10.0,
        usd_per_s=0.01,
        min_r0_steps=1000,
        max_r0_steps=1_000_000,
    )

    assert sizing.rungs == (20_166, 60_498, 181_494)
    # max(20166 * 0.024 + 16, 20166 * 0.012 + 4) * 0.01 = 4.99984, just under half of 10 USD
    assert sizing.cost_usd == pytest.approx((4.99984,))


def test_smoke_sizing_caps_r0_at_the_maximum() -> None:
    sizing = size_smoke_rung(
        arms=SMOKE_COUNTS,
        plan=SMOKE_PLAN,
        remaining_usd=10.0,
        usd_per_s=0.01,
        min_r0_steps=1000,
        max_r0_steps=20_000,
    )

    assert sizing.rungs[0] == 20_000
    # max(20000 * 0.024 + 16, 20000 * 0.012 + 4) * 0.01 = 4.96
    assert sizing.cost_usd == pytest.approx((4.96,))


def test_smoke_sizing_raises_r0_to_the_floor_instead_of_refusing() -> None:
    # 0.5 * 0.5 / 0.01 = 25 s: full pool (25 - 16) / 0.024 = 375 < the 100k floor.
    sizing = size_smoke_rung(
        arms=SMOKE_COUNTS,
        plan=SMOKE_PLAN,
        remaining_usd=0.5,
        usd_per_s=0.01,
        min_r0_steps=100_000,
        max_r0_steps=1_000_000,
    )

    assert sizing.rungs[0] == 100_000
    assert sizing.cost_usd == pytest.approx(((100_000 * 0.024 + 16) * 0.01,))


# --- the main loop -----------------------------------------------------------------------------


def test_main_stops_when_budget_exhausted(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    # Each rung-0 job: 1e7 steps at 256 * 100 / sqrt(4) = 12,800 steps/s per job + 2 s = 783 s
    # of wall clock. The pod bills 7.83 USD until the last job ends: after about 1.5 USD of
    # calibration, 4 jobs start together (1.5 + 7.83 <= 15), and the next 4 would end at
    # 9.3 + 7.83 > 15, so the guard stops there.
    env = _env(tmp_path, SWEEP_R0_STEPS="10000000")
    state = tmp_path / "sweep"

    code = _run(env, clock, pool_factory)

    jobs = _sweep_jobs(world)
    assert code == 0
    assert 0 < len(jobs) < len(arm_space("rung0"))
    assert _ledger(state)[-1]["spent"] <= 20.0 - 5.0 + 1e-9
    assert (state / "report.md").exists() and (state / "report.json").exists()


def test_main_waits_for_in_flight_jobs_before_report(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    env = _env(tmp_path, SWEEP_R0_STEPS="10000000")
    state = tmp_path / "sweep"

    _run(env, clock, pool_factory)

    submitted = {(s.spec.arm_id(), s.spec.seed) for s in _sweep_jobs(world)}
    recorded = {(r["arm_id"], r["seed"]) for r in _results(state)}
    assert submitted == recorded


def test_main_resumes_from_state_dir(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    state = tmp_path / "sweep"
    _run(
        _env(tmp_path, SWEEP_CAP_USD="20", SWEEP_R0_STEPS="10000000"),
        clock,
        pool_factory,
    )
    first_done = {(r["arm_id"], r["seed"]) for r in _results(state)}
    first_spent = _ledger(state)[-1]["spent"]
    budgets = json.loads((state / "scheduler.json").read_text())["config"][
        "rung_budgets"
    ]

    world.session = 1
    # 9.3 spent + 0.6 restart allowance + 7.83 for the next 4 jobs <= 28 - 5
    _run(_env(tmp_path, SWEEP_CAP_USD="28", SWEEP_R0_STEPS="999"), clock, pool_factory)

    second = _sweep_jobs(world, session=1)
    assert [s for s in world.submissions if s.session == 1 and s.job.rung < 0] == []
    assert first_done and second
    assert first_done.isdisjoint({(s.spec.arm_id(), s.spec.seed) for s in second})
    # the saved rung budgets win over a changed override
    assert {s.job.step_budget for s in second} == {budgets[0]}
    assert _ledger(state)[-1]["spent"] > first_spent


def test_main_resume_ledger_counts_first_session(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    state = tmp_path / "sweep"
    _run(
        _env(tmp_path, SWEEP_CAP_USD="20", SWEEP_R0_STEPS="10000000"),
        clock,
        pool_factory,
    )
    n_lines = len(_ledger(state))
    first_spent = _ledger(state)[-1]["spent"]

    world.session = 1
    _run(
        _env(tmp_path, SWEEP_CAP_USD="20", SWEEP_R0_STEPS="10000000"),
        clock,
        pool_factory,
    )

    # session 2 starts from session 1's spend plus the restart allowance and, with the same
    # cap, cannot start any new job
    assert _ledger(state)[n_lines]["spent"] >= first_spent
    assert _sweep_jobs(world, session=1) == []


def test_smoke_mode_runs_uniform_and_visited_on_pendulum_and_uniform_on_maze_trap(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    """Final-review I8 adds the maze_trap uniform run and the arm-family probes.

    r0 is sized automatically (smoke-patch item 1): maze_trap's family is not calibrated in
    smoke, and the fallback plan (the slowest measured steps/s, at base N=128) is twice as fast
    as this fake world runs N=128, so sizing must leave room (50% of remaining, unprobed jobs
    at 3x) for every smoke job to finish. The cap is low enough that the sizing, not the
    SWEEP_SMOKE_R0_MAX_STEPS cap, sets r0."""
    env = _env(tmp_path, SWEEP_SMOKE="1", SWEEP_CAP_USD="5")
    state = tmp_path / "sweep"
    sink = RecordingSink()

    code = _run(env, clock, pool_factory, sink)

    r0, r1, r2 = json.loads((state / "scheduler.json").read_text())["config"][
        "rung_budgets"
    ]
    sweep = _sweep_jobs(world)
    calib_tasks = {s.spec.task for s in world.submissions if s.job.rung < 0}
    report = json.loads((state / "report.json").read_text())
    assert code == 0
    probes = {
        s.spec.method
        for s in world.submissions
        if s.job.rung < 0 and s.spec.task == "arm_sparse"
    }
    assert sorted((s.job.arm.label(), s.job.seed) for s in sweep) == sorted(
        (label, seed)
        for label in (ARM_UNIFORM.label(), ARM_VISITED.label(), "maze_trap/uniform/-")
        for seed in (0, 1)
    )
    assert {(s.job.rung, s.job.step_budget) for s in sweep} == {(0, r0)}
    assert (r1, r2) == (3 * r0, 9 * r0)
    assert calib_tasks <= {"pendulum_dense", "pendulum_sparse", "arm_sparse"}
    assert probes == {"visited", "buffer_scored"}
    assert sorted(len(g["arms"]) for g in report["groups"]) == [1, 2]
    # smoke stops after rung 0: its groups are listed, not ranked (spec 8.1, no fallback)
    assert report["provisional"] == "provisional: 0 of 2 groups complete"
    assert {(g["state"], g["ranked"]) for g in report["groups"]} == {("partial", False)}
    assert "per_task" in sink.tables
    # every smoke job (3 arms x 2 rung-0 seeds) finished ok under the automatic r0, and the
    # sizing (not a cap) set r0
    assert [r["status"] for r in _results(state)] == ["ok"] * 6
    assert 100_000 <= r0 < 1_000_000
    assert _ledger(state)[-1]["spent"] <= 5.0 - 0.5 + 1e-9


def test_main_logs_report_to_sweep_level_sink(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    sink = RecordingSink()

    _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory, sink)

    assert sorted(sink.tables) == [
        "arms",
        "duplicates",
        "duplicates_at_cuts",
        "overall",
        "per_task",
        "stops",
        "unranked",
    ]
    assert sink.summaries[-1]["spent_usd"] > 0
    assert sink.closed is True


def test_main_writes_calibration_json(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory)

    record = json.loads((tmp_path / "sweep" / "calibration.json").read_text())
    assert record["version"] == 1
    assert record["spent_usd"] > 0


# --- SweepLoop with a stub scheduler -------------------------------------------------------------


def _spec(job: Job) -> RunSpec:
    return RunSpec(
        task=job.arm.task,
        method=job.arm.method,
        method_kw=job.arm.method_kwargs(),
        score=None,
        seed=job.seed,
        step_budget=job.step_budget,
        num_envs=64,
        rollout_len=8,
        ppo=dataclasses.replace(START_CONFIG, minibatch_size=128),
        eval_every_steps=job.step_budget,
        device="cpu",
    )


class StubScheduler:
    """Hands out `jobs` once; records reports; `live` decides `is_live`."""

    def __init__(
        self, jobs: list[Job], live: Callable[[Job], bool] = lambda j: True
    ) -> None:
        self._pending = list(jobs)
        self._running: set[Job] = set()
        self.live = live
        self.reports: list[RunResult] = []
        self.report_error: Exception | None = None

    def next_jobs(self, k: int, *, max_rung: int | None = None) -> list[Job]:
        pending = [j for j in self._pending if max_rung is None or j.rung <= max_rung]
        out = pending[:k]
        self._pending = [j for j in self._pending if j not in out]
        self._running |= set(out)
        return out

    def report(self, result: RunResult) -> None:
        self.reports.append(result)
        if self.report_error is not None:
            err, self.report_error = self.report_error, None
            self._running = {j for j in self._running if j.seed != result.seed}
            raise err
        self._running = {j for j in self._running if j.seed != result.seed}

    def is_live(self, job: Job) -> bool:
        return self.live(job)

    def done(self) -> bool:
        return not self._pending and not self._running

    def promotions(self) -> None:
        pass

    def states(self) -> tuple[()]:
        return ()


def _loop(
    tmp_path: Path,
    sched: StubScheduler,
    pool_factory: Any,
    clock: Any,
    sink: Any = None,
) -> SweepLoop:
    guard = BudgetGuard(
        cap_usd=1000.0,
        margin_usd=5.0,
        gpu_usd_per_h=36.0,
        volume_usd_per_h=0.0,
        ledger_path=tmp_path / "ledger.jsonl",
        clock=clock,
    )
    cfg = RunnerConfig(
        project="p", group="g", wandb_mode="disabled", runs_dir=tmp_path / "runs"
    )
    plan = Plan(n_workers=2, families={}, fallback=_family("fallback", 1000.0, 0.0))
    return SweepLoop(
        scheduler=sched,  # type: ignore[arg-type]
        pool=pool_factory(2, "cpu", cfg),
        guard=guard,
        plan=plan,
        make_spec=_spec,
        clock=clock,
        smoke=False,
        sink=sink or RecordingSink(),
    )


def _jobs(n: int, step_budget: int = 100_000) -> list[Job]:
    return [
        Job(arm=ARM_UNIFORM, seed=s, rung=0, step_budget=step_budget) for s in range(n)
    ]


def test_loop_kills_job_whose_arm_is_no_longer_live_and_reports_it_failed(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    sched = StubScheduler(_jobs(1), live=lambda job: False)

    reason = _loop(tmp_path, sched, pool_factory, clock).run()

    (result,) = sched.reports
    assert reason == "done"
    assert (result.status, result.error) == (
        "failed",
        "killed: job no longer live (arm pruned, failed or moved rung)",
    )
    assert math.isnan(result.auc)


def test_a_job_killed_because_its_arm_is_not_live_is_reported_as_killed(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    sched = StubScheduler(_jobs(1), live=lambda job: False)

    _loop(tmp_path, sched, pool_factory, clock).run()

    (result,) = sched.reports
    assert (result.status, result.failure_kind) == ("failed", "killed")


def test_the_result_log_line_names_the_failure_kind(
    tmp_path: Path, clock: Any, pool_factory: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="resetsweep.sweep.main")
    sched = StubScheduler(_jobs(1), live=lambda job: False)

    _loop(tmp_path, sched, pool_factory, clock).run()

    lines = [
        r.getMessage() for r in caplog.records if r.getMessage().startswith("result ")
    ]
    assert len(lines) == 1 and " kind=killed " in lines[0]


def test_loop_keeps_going_after_conflicting_duplicate(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    sched = StubScheduler(_jobs(2))
    sched.report_error = ConflictingResultError("differs")

    reason = _loop(tmp_path, sched, pool_factory, clock).run()

    assert reason == "done"
    assert len(sched.reports) == 2


def test_loop_drops_result_without_running_job(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    sched = StubScheduler(_jobs(2))
    sched.report_error = UnknownJobResultError("result ('x', 0) matches no running job")

    reason = _loop(tmp_path, sched, pool_factory, clock).run()

    assert reason == "done"
    assert len(sched.reports) == 2


def test_loop_stops_on_any_other_error_from_report(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    # report runs checkpoints, pruning and decision records: a broken invariant there must
    # stop the sweep (its state was saved before), not be dropped as an unknown result.
    sched = StubScheduler(_jobs(2))
    sched.report_error = ValueError("rung 7 out of range 0..2")

    with pytest.raises(ValueError, match="rung 7 out of range"):
        _loop(tmp_path, sched, pool_factory, clock).run()
    assert len(sched.reports) == 1


def test_loop_turns_ok_result_with_nan_auc_into_failed(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    sched = StubScheduler(_jobs(1))
    real_finish = world.finish
    world.finish = lambda spec, n, cfg: dataclasses.replace(
        real_finish(spec, n, cfg), auc=math.nan
    )

    _loop(tmp_path, sched, pool_factory, clock).run()

    (result,) = sched.reports
    assert (result.status, result.error) == (
        "failed",
        "ok result with non-finite auc nan",
    )


def test_an_ok_result_with_a_non_finite_auc_is_a_training_failure(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    sched = StubScheduler(_jobs(1))
    real_finish = world.finish
    world.finish = lambda spec, n, cfg: dataclasses.replace(
        real_finish(spec, n, cfg), auc=math.inf
    )

    _loop(tmp_path, sched, pool_factory, clock).run()

    (result,) = sched.reports
    assert (result.status, result.failure_kind) == ("failed", "training")


def test_loop_counts_killed_jobs_in_spend(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    sched = StubScheduler(_jobs(1, step_budget=10**6), live=lambda job: False)
    loop = _loop(tmp_path, sched, pool_factory, clock)
    t0 = clock.t

    loop.run()

    # the killed job's pod time is in the ledger: spend is wall clock x price, flushed at the end
    assert clock.t > t0
    assert _ledger(tmp_path)[-1]["spent"] == pytest.approx((clock.t - t0) * 0.01)


def test_main_hard_stop_kills_jobs_slower_than_estimated_and_keeps_them_for_resume(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    # Sweep jobs (1e7 steps) take 3x the calibrated 783 s, so the 4 jobs started together are
    # still running when spend reaches cap - margin = 15 USD.
    world.slowdown = lambda spec: 3.0 if spec.step_budget >= 10**6 else 1.0
    state = tmp_path / "sweep"

    code = _run(_env(tmp_path, SWEEP_R0_STEPS="10000000"), clock, pool_factory)

    saved = json.loads((state / "scheduler.json").read_text())
    assert code == 0
    assert len(_sweep_jobs(world)) == 4
    assert not (state / "results.jsonl").exists() or _results(state) == []
    assert len(saved["running"]) == 4  # resubmitted by the next session
    # killed within one 5 s poll of the limit: at most 0.05 USD over
    assert 15.0 <= _ledger(state)[-1]["spent"] <= 15.0 + 0.05 + 1e-9


def test_main_returns_3_when_budget_already_spent(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    state = tmp_path / "sweep"
    state.mkdir()
    (state / "ledger.jsonl").write_text(json.dumps({"t": 0.0, "spent": 15.0}) + "\n")

    code = _run(_env(tmp_path), clock, pool_factory)

    assert code == 3
    assert world.submissions == []


# --- fix round 1: state checks, cap ceiling, live logging ----------------------------------------


def test_settings_reject_cap_above_the_default_cap(tmp_path: Path) -> None:
    with pytest.raises(
        SettingsError, match=r"^SWEEP_CAP_USD must be <= 100.0 \(CAP_USD_DEFAULT\)$"
    ):
        load_settings(_env(tmp_path, SWEEP_CAP_USD="150"))


def test_main_refuses_to_resume_a_smoke_state_dir_as_a_full_sweep(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory)
    n_before = len(world.submissions)

    code = _run(_env(tmp_path), clock, pool_factory)

    meta = json.loads((tmp_path / "sweep" / "sweep_meta.json").read_text())
    assert code == 4
    assert meta["mode"] == "smoke"
    assert len(world.submissions) == n_before


def test_main_refuses_state_dir_whose_arm_set_changed(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory)
    meta_path = tmp_path / "sweep" / "sweep_meta.json"
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps({**meta, "arms_sha256": "0" * 64}))

    assert _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory) == 4


SHA_1 = "1111111111111111111111111111111111111111"
SHA_2 = "2222222222222222222222222222222222222222"


def _meta(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / "sweep" / "sweep_meta.json").read_text())


def test_main_records_repo_ref_in_sweep_meta_on_first_start(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    assert (
        _run(_env(tmp_path, SWEEP_SMOKE="1", REPO_REF=SHA_1), clock, pool_factory) == 0
    )

    assert _meta(tmp_path)["repo_ref"] == SHA_1


def test_main_refuses_to_resume_on_a_different_repo_ref_naming_both(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    world: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _run(_env(tmp_path, SWEEP_SMOKE="1", REPO_REF=SHA_1), clock, pool_factory)
    n_before = len(world.submissions)

    code = _run(_env(tmp_path, SWEEP_SMOKE="1", REPO_REF=SHA_2), clock, pool_factory)

    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert code == 4
    assert any(SHA_1 in m and SHA_2 in m for m in errors)
    assert len(world.submissions) == n_before
    assert _meta(tmp_path)["repo_ref"] == SHA_1


def test_main_resumes_on_the_same_repo_ref(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    _run(_env(tmp_path, SWEEP_SMOKE="1", REPO_REF=SHA_1), clock, pool_factory)

    assert (
        _run(_env(tmp_path, SWEEP_SMOKE="1", REPO_REF=SHA_1), clock, pool_factory) == 0
    )


def test_main_records_null_repo_ref_off_pod_and_skips_the_check(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    # a local run has no REPO_REF: null is recorded, and a missing value on either side
    # (recorded null, or no env on resume) skips the comparison
    _run(_env(tmp_path, SWEEP_SMOKE="1", REPO_REF=""), clock, pool_factory)
    assert _meta(tmp_path)["repo_ref"] is None
    assert (
        _run(_env(tmp_path, SWEEP_SMOKE="1", REPO_REF=SHA_1), clock, pool_factory) == 0
    )

    other = tmp_path / "other"
    _run(_env(other, SWEEP_SMOKE="1", REPO_REF=SHA_1), clock, pool_factory)
    assert _run(_env(other, SWEEP_SMOKE="1", REPO_REF=""), clock, pool_factory) == 0
    assert _meta(other)["repo_ref"] == SHA_1


def test_main_refuses_scheduler_state_without_calibration_json(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory)
    (tmp_path / "sweep" / "calibration.json").unlink()
    n_before = len(world.submissions)

    code = _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory)

    assert code == 4
    assert len(world.submissions) == n_before


def test_main_logs_live_sweep_metrics(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    sink = RecordingSink()

    _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory, sink)

    live = [
        d for _, d in sink.logs if "jobs_done" in d
    ]  # the first log is calibration's
    assert len(live) >= 2
    assert "calibration_usd" in sink.logs[0][1]
    first, last = live[0], live[-1]
    keys = {"spent_usd", "projected_usd", "remaining_usd", "jobs_running", "jobs_done"}
    assert keys <= set(first)
    # all six smoke jobs (3 arms x 2 rung-0 seeds) finish (smoke-patch item 1: the maze_trap
    # runs no longer overrun)
    assert (last["jobs_done"], last["jobs_running"]) == (6, 0)
    # after rung 0 both pendulum arms are promoted to rung 1 (uniform outside the quota,
    # visited inside), and so is maze_trap's protected uniform
    assert (
        last["arms/promoted"],
        last["arms/pruned"],
        last["rung/pendulum_sparse"],
        last["rung/maze_trap"],
    ) == (3, 0, 1, 1)
    assert last["projected_usd"] >= last["spent_usd"]
    elapsed = [t for t, _ in sink.logs]
    assert elapsed == sorted(elapsed)


def test_loop_logs_projected_spend_including_jobs_in_flight(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    sched = StubScheduler(_jobs(1, step_budget=10**6))
    sink = RecordingSink()
    loop = _loop(tmp_path, sched, pool_factory, clock, sink=sink)

    loop.run()

    # one job of 10^6 / (1000 / 2) = 2000 s: while it runs, projected = spent + what is left
    running = [d for _, d in sink.logs if d["jobs_running"] == 1]
    assert running
    assert all(d["projected_usd"] > d["spent_usd"] for d in running)


# --- follow-up: live sink failures, corrupt meta ---------------------------------------------------


class BrokenSink(RecordingSink):
    """W&B is down: every call that would reach the network raises."""

    def log(self, elapsed_s: float, data: dict[str, float]) -> None:
        raise ConnectionError("wandb: network unreachable")

    def log_table(
        self, name: str, columns: list[str], rows: list[list[object]]
    ) -> None:
        raise ConnectionError("wandb: network unreachable")


def _sweep_metrics(state: Path) -> list[dict[str, Any]]:
    path = state / "sweep_metrics.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_main_finishes_when_the_live_sink_raises(
    tmp_path: Path, clock: Any, pool_factory: Any, caplog: pytest.LogCaptureFixture
) -> None:
    state = tmp_path / "sweep"

    code = _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory, BrokenSink())

    rows = _sweep_metrics(state)
    live = [r for r in rows if r.get("type") == "log" and "jobs_done" in r]
    errors = [
        r
        for r in caplog.records
        if r.levelname == "ERROR" and "sweep sink" in r.getMessage()
    ]
    assert code == 0
    assert (state / "report.md").exists()
    # all six smoke jobs, 3 arms x 2 rung-0 seeds (smoke-patch item 1)
    assert live and live[-1]["jobs_done"] == 6
    assert live[-1]["sink_errors"] >= 1
    assert errors and "network unreachable" in errors[0].getMessage()


def test_main_runs_when_the_sweep_sink_cannot_start(
    tmp_path: Path, clock: Any, pool_factory: Any, caplog: pytest.LogCaptureFixture
) -> None:
    def factory(project: str, group: str, mode: str) -> RecordingSink:
        raise ConnectionError("wandb.init: timed out")

    code = main(
        [],
        environ=_env(tmp_path, SWEEP_SMOKE="1"),
        clock=clock,
        pool_factory=pool_factory,
        report_sink_factory=factory,
        device="cpu",
    )

    rows = _sweep_metrics(tmp_path / "sweep")
    assert code == 0
    assert any("jobs_done" in r for r in rows)
    assert any(
        "timed out" in r.getMessage() for r in caplog.records if r.levelname == "ERROR"
    )


def test_main_exits_4_on_corrupt_sweep_meta(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    state = tmp_path / "sweep"
    state.mkdir()
    (state / "sweep_meta.json").write_text('{"mode": "smo')

    code = _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory)

    assert code == 4
    assert world.submissions == []


# --- no CPU fallback on a pod (final-review I1) --------------------------------------------------


def test_main_refuses_cpu_device_on_a_runpod_pod(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    env = _env(tmp_path, RUNPOD_POD_ID="pod-xyz")

    assert _run(env, clock, pool_factory) == 6
    assert not (tmp_path / "sweep" / "ledger.jsonl").exists()


def test_main_allows_cpu_device_off_pod(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    assert _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory) == 0


# --- deadline, SIGTERM and offline report (final-review I2) ---------------------------------------


def test_settings_read_deadline_and_report_reserve(tmp_path: Path) -> None:
    s = load_settings(_env(tmp_path))
    assert (s.deadline_epoch, s.report_reserve_s) == (None, 300.0)

    s = load_settings(
        _env(tmp_path, SWEEP_DEADLINE_EPOCH="1800000000", SWEEP_REPORT_RESERVE_S="60")
    )
    assert (s.deadline_epoch, s.report_reserve_s) == (1_800_000_000.0, 60.0)


def test_settings_reject_bad_deadline(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match="^SWEEP_DEADLINE_EPOCH"):
        load_settings(_env(tmp_path, SWEEP_DEADLINE_EPOCH="soon"))


def _deadline_run(
    tmp_path: Path, clock: Any, pool_factory: Any, deadline: float
) -> int:
    # Cap 100: the deadline (about 17 USD of fake pod time away), not cap - margin, binds.
    env = _env(
        tmp_path,
        SWEEP_CAP_USD="100",
        SWEEP_R0_STEPS="10000000",
        SWEEP_DEADLINE_EPOCH=str(deadline),
    )
    return main(
        [],
        environ=env,
        clock=clock,
        epoch_clock=clock,
        pool_factory=pool_factory,
        report_sink_factory=lambda project, group, mode: RecordingSink(),
        device="cpu",
    )


def test_deadline_refuses_jobs_that_would_run_past_it_and_writes_the_report(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    # Fake epoch = fake clock. Calibration ends near t = 1150; the first four 783 s jobs end
    # near 1933; four more would end near 2716 > 3000 - 300, so the guard refuses them.
    deadline = clock.t + 2000.0

    code = _deadline_run(tmp_path, clock, pool_factory, deadline)

    report = json.loads((tmp_path / "sweep" / "report.json").read_text())
    assert code == 0
    assert report["extra"]["stop_reason"].startswith(
        "deadline: the next job would run past"
    )
    assert clock.t <= deadline - 300.0
    assert (tmp_path / "sweep" / "report.md").exists()


def test_deadline_kills_jobs_still_running_and_writes_the_report(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    # Jobs take 3x their estimate, so the four started near 1150 are still running at the
    # stop time (deadline - 300 = 2700): they are killed and stay in flight for a resume.
    world.slowdown = lambda spec: 3.0
    world.enforce_timeouts = False
    deadline = clock.t + 2000.0
    state = tmp_path / "sweep"

    code = _deadline_run(tmp_path, clock, pool_factory, deadline)

    report = json.loads((state / "report.json").read_text())
    assert code == 0
    assert report["extra"]["stop_reason"] == (
        "deadline: stopped SWEEP_REPORT_RESERVE_S before SWEEP_DEADLINE_EPOCH"
    )
    assert clock.t <= deadline - 300.0 + 5.0  # one 5 s poll of slack
    assert json.loads((state / "scheduler.json").read_text())["running"]
    assert (state / "report.md").exists()


def test_sweep_report_rebuilds_the_report_from_saved_state(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    from resetsweep.sweep.main import report_main

    state = tmp_path / "sweep"
    assert _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory) == 0
    original = json.loads((state / "report.json").read_text())
    (state / "report.json").unlink()
    (state / "report.md").unlink()

    assert report_main(["--state-dir", str(state)]) == 0

    rebuilt = json.loads((state / "report.json").read_text())
    assert {k: v for k, v in rebuilt.items() if k != "extra"} == {
        k: v for k, v in original.items() if k != "extra"
    }
    assert rebuilt["extra"]["stop_reason"] == "rebuilt offline by sweep-report"
    assert (state / "report.md").exists()


def test_sweep_report_on_a_state_that_disagrees_with_its_log_writes_the_error(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    from resetsweep.sweep.main import REPORT_INCONSISTENT_EXIT, report_main

    state = tmp_path / "sweep"
    assert _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory) == 0
    assert (
        json.loads((state / "report.json").read_text())["error"] is None
    )  # stale, good
    saved = json.loads((state / "scheduler.json").read_text())
    arm = saved["arms"][0]
    arm["status"], arm["stop_reason"] = "pruned", "dominated"  # no decision says so
    (state / "scheduler.json").write_text(json.dumps(saved))

    assert report_main(["--state-dir", str(state)]) == REPORT_INCONSISTENT_EXIT

    rebuilt = json.loads((state / "report.json").read_text())
    assert "disagree with the decision log" in rebuilt["error"]
    assert rebuilt["stops"] == "not available: disagrees with the decision log"
    assert rebuilt["extra"]["stop_reason"] == "rebuilt offline by sweep-report"
    md = (state / "report.md").read_text()
    assert md.splitlines()[2].startswith("**error: stopped arms disagree")


def test_sweep_report_refuses_a_dir_without_state(tmp_path: Path) -> None:
    from resetsweep.sweep.main import report_main

    assert report_main(["--state-dir", str(tmp_path)]) == 2


def test_sweep_report_is_a_console_script() -> None:
    import tomllib

    pyproject = tomllib.loads(
        (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text()
    )
    assert (
        pyproject["project"]["scripts"]["sweep-report"]
        == "resetsweep.sweep.main:report_main"
    )


CHILD = '''
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
sys.path.insert(1, str(Path(sys.argv[1]).parent))  # tests/: conftest imports result_factory
from conftest import FakeClock, FakePool, FakeWorld
from resetsweep.sweep import main as m

state = Path(sys.argv[2])
world = FakeWorld(clock=FakeClock(1000.0))

class BlockingPool(FakePool):
    """Calibration runs in fake time; sweep jobs never finish, so the loop blocks in poll."""
    def poll(self, timeout_s):
        if any(j.rung >= 0 for j in self.running()):
            (state / "READY").write_text("1")
            time.sleep(0.05)
            return []
        return super().poll(timeout_s)

sys.exit(m.main([], clock=world.clock, device="cpu",
    pool_factory=lambda n, d, c: BlockingPool(world, n, d, c),
    report_sink_factory=lambda p, g, mode: m.NullReportSink()))
'''


def test_sigterm_kills_workers_saves_state_and_writes_the_report(
    tmp_path: Path,
) -> None:
    import os
    import signal
    import subprocess
    import sys
    import time

    state = tmp_path / "sweep"
    state.mkdir()
    env = {**os.environ, **_env(tmp_path, SWEEP_SMOKE="1", SWEEP_R0_STEPS="10000000")}
    env.pop("RUNPOD_POD_ID", None)
    proc = subprocess.Popen(
        [sys.executable, "-c", CHILD, str(Path(__file__).parent), str(state)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        for _ in range(1200):  # at most 60 s for imports and fake calibration
            if (state / "READY").exists() or proc.poll() is not None:
                break
            time.sleep(0.05)
        assert (state / "READY").exists(), proc.communicate(timeout=30)[0]
        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()

    assert proc.returncode == 128 + signal.SIGTERM, out
    report = json.loads((state / "report.json").read_text())
    assert report["extra"]["stop_reason"] == "terminated by SIGTERM"
    assert (state / "report.md").exists()
    assert json.loads((state / "scheduler.json").read_text())["running"]


# --- per-method estimates and the hang guard (final-review I5) -----------------------------------


def test_sweep_jobs_get_per_method_ceilings_and_the_hang_guard(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    # Smoke plan: pendulum_dense at N=256 on 4 workers = 51,200 steps/s, overhead 2 s.
    # Raw estimate for r0 = 1e7: 1e7 / (51,200 / 4) + 2 = 783.25 s. uniform factor 1;
    # visited has no probe on pendulum -> its step term counts 3x for the ceiling:
    # 3 * 781.25 + 2 = 2345.75 s. Ceiling = 4 x estimate.
    _run(
        _env(tmp_path, SWEEP_SMOKE="1", SWEEP_R0_STEPS="10000000"), clock, pool_factory
    )

    sweep = {s.job.arm.method: s for s in _sweep_jobs(world)}
    runs = tmp_path / "sweep" / "runs"
    assert sweep["uniform"].timeout_s == pytest.approx(4 * 783.25)
    assert sweep["visited"].timeout_s == pytest.approx(4 * (3 * 781.25 + 2))
    for s in sweep.values():
        assert s.hang_s == 900.0
        assert s.heartbeat == runs / f"{s.spec.arm_id()}-s{s.spec.seed}.heartbeat"


def test_settings_hang_s_override(tmp_path: Path) -> None:
    assert load_settings(_env(tmp_path)).hang_s == 900.0
    assert load_settings(_env(tmp_path, SWEEP_HANG_S="60")).hang_s == 60.0


# --- smoke margin (final-review I6) ---------------------------------------------------------------


def test_smoke_run_uses_the_50_cent_margin(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    # Cap 5: a full run has 5 - 5 = 0 left and refuses; a smoke run has 4.50 to spend.
    assert _run(_env(tmp_path / "full", SWEEP_CAP_USD="5"), clock, pool_factory) == 3
    assert (
        _run(
            _env(tmp_path / "smoke", SWEEP_CAP_USD="5", SWEEP_SMOKE="1"),
            clock,
            pool_factory,
        )
        == 0
    )


# --- the tie seed (spec 4.9, G2) ---------------------------------------------------------------


def _saved_tie_seed(tmp_path: Path) -> Any:
    state = json.loads((tmp_path / "sweep" / "scheduler.json").read_text())
    return state["config"]["tie_seed"]


def test_sweep_tie_seed_is_saved_in_the_scheduler_state(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    assert (
        _run(_env(tmp_path, SWEEP_SMOKE="1", SWEEP_TIE_SEED="11"), clock, pool_factory)
        == 0
    )

    assert _saved_tie_seed(tmp_path) == 11
    assert _meta(tmp_path)["tie_seed"] == 11


def test_without_sweep_tie_seed_one_is_drawn_and_kept_on_restart(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    assert _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory) == 0
    drawn = _saved_tie_seed(tmp_path)

    assert _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory) == 0

    assert isinstance(drawn, int) and not isinstance(drawn, bool)
    assert _saved_tie_seed(tmp_path) == drawn


def test_a_bad_sweep_tie_seed_exits_2(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    assert _run(_env(tmp_path, SWEEP_TIE_SEED="x"), clock, pool_factory) == 2


def test_a_changed_tie_seed_on_resume_is_refused(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    world: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:  # G2, review 1 worst case 8
    _run(_env(tmp_path, SWEEP_SMOKE="1", SWEEP_TIE_SEED="11"), clock, pool_factory)
    n_before = len(world.submissions)

    code = _run(
        _env(tmp_path, SWEEP_SMOKE="1", SWEEP_TIE_SEED="12"), clock, pool_factory
    )

    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert code == 2 and any(
        "SWEEP_TIE_SEED=12" in m and "saved tie_seed 11" in m for m in errors
    )
    assert len(world.submissions) == n_before  # nothing was issued
    assert _saved_tie_seed(tmp_path) == 11
    assert (
        _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory) == 0
    )  # unset: the saved seed
    assert _saved_tie_seed(tmp_path) == 11


def test_a_resume_whose_arm_ids_changed_is_a_state_mismatch(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    world: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # eval_n is hashed into every arm id: a resume with another value cannot match the state.
    _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory)
    n_before = len(_sweep_jobs(world))
    assert n_before > 0

    code = _run(_env(tmp_path, SWEEP_SMOKE="1", SWEEP_EVAL_N="32"), clock, pool_factory)

    assert code == sweep_main.EXIT_STATE
    errors = _errors(caplog)
    assert "arm_id of" in errors and "changed from" in errors
    assert "start a new state dir" in errors
    assert len(_sweep_jobs(world)) == n_before  # nothing was issued


# --- task 11: the learnability gate (spec 9.2) -------------------------------------------------


def _errors(caplog: pytest.LogCaptureFixture) -> str:
    return "\n".join(r.getMessage() for r in caplog.records if r.levelname == "ERROR")


def _state_arms(tmp_path: Path) -> list[dict[str, Any]]:
    state = json.loads((tmp_path / "sweep" / "scheduler.json").read_text())
    return [row["arm"] for row in state["arms"]]


def _gate_env(tmp_path: Path, **kw: str) -> dict[str, str]:
    return _env(
        tmp_path,
        SWEEP_LEARNABILITY_FILE=str(tmp_path / "gate" / "learnability.json"),
        **kw,
    )


def test_exit_codes_are_distinct() -> None:
    codes = {
        name: getattr(sweep_main, name)
        for name in dir(sweep_main)
        if name.startswith("EXIT_") or name == "REPORT_INCONSISTENT_EXIT"
    }

    assert len(set(codes.values())) == len(codes), codes
    assert {"EXIT_GATE", "REPORT_INCONSISTENT_EXIT", "EXIT_SETTINGS"} <= set(codes)
    # 128 + a signal number never meets another code
    assert all(
        0 <= c < sweep_main.EXIT_SIGNAL_BASE
        for n, c in codes.items()
        if n != "EXIT_SIGNAL_BASE"
    )


def test_settings_read_the_gate_and_pilot_paths(tmp_path: Path) -> None:
    s = load_settings({"SWEEP_CAP_USD": "100", "SWEEP_GPU_USD_PER_H": "2.5"})
    assert s.learnability_file == Path(
        "/workspace/pilot-learnability/learnability.json"
    )
    assert s.learnability_spec == Path("pilots/learnability.toml")
    assert s.pilot is None

    s = load_settings(_env(tmp_path, SWEEP_PILOT="pilots/x.toml"))
    assert s.pilot == Path("pilots/x.toml")


def test_a_pilot_cannot_be_a_smoke_run(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match="SWEEP_PILOT"):
        load_settings(_env(tmp_path, SWEEP_PILOT="pilots/x.toml", SWEEP_SMOKE="1"))


def test_sweep_does_not_start_without_a_gate_file(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    world: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    env = _env(tmp_path, SWEEP_LEARNABILITY_FILE=str(tmp_path / "none.json"))

    code = _run(env, clock, pool_factory)

    assert code == sweep_main.EXIT_GATE
    errors = _errors(caplog)
    assert "SWEEP_LEARNABILITY_FILE" in errors and str(tmp_path / "none.json") in errors
    assert "uv run sweep-launch --pilot pilots/learnability.toml" in errors
    assert not (tmp_path / "sweep" / "scheduler.json").exists()
    assert _sweep_jobs(world) == []


def test_smoke_run_needs_no_gate_file(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    env = _env(
        tmp_path, SWEEP_SMOKE="1", SWEEP_LEARNABILITY_FILE=str(tmp_path / "none.json")
    )

    assert _run(env, clock, pool_factory) == 0


def test_a_gate_file_of_an_unknown_format_stops_the_sweep(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    world: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    path = _write_gate(tmp_path, passed=ALL_GROUPS)
    row = json.loads(path.read_text())
    path.write_text(json.dumps({**row, "format": 3}))

    code = _run(_gate_env(tmp_path), clock, pool_factory)

    assert code == sweep_main.EXIT_GATE
    assert "format 3" in _errors(caplog)
    assert _sweep_jobs(world) == []


def test_a_gate_file_with_other_thresholds_stops_the_sweep(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    world: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    path = _write_gate(tmp_path, passed=ALL_GROUPS)
    row = json.loads(path.read_text())
    row["verdicts"][0]["min_success"] = 0.0
    path.write_text(json.dumps(row))

    code = _run(_gate_env(tmp_path), clock, pool_factory)

    assert code == sweep_main.EXIT_GATE
    assert "min_success" in _errors(caplog)
    assert _sweep_jobs(world) == []


def test_a_gate_measured_at_another_commit_stops_the_sweep(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    world: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _write_gate(tmp_path, passed=ALL_GROUPS, code_commit=OTHER_COMMIT)

    code = _run(_gate_env(tmp_path), clock, pool_factory)

    assert code == sweep_main.EXIT_GATE
    errors = _errors(caplog)
    assert OTHER_COMMIT in errors and COMMIT in errors and "REPO_REF" in errors
    assert _sweep_jobs(world) == []


@pytest.mark.parametrize(
    ("gate_commit", "repo_ref"), [(None, COMMIT), (COMMIT, ""), (None, "")]
)
def test_an_unknown_commit_stops_the_sweep(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    world: Any,
    caplog: pytest.LogCaptureFixture,
    gate_commit: str | None,
    repo_ref: str,
) -> None:
    _write_gate(tmp_path, passed=ALL_GROUPS, code_commit=gate_commit)

    code = _run(_gate_env(tmp_path, REPO_REF=repo_ref), clock, pool_factory)

    assert code == sweep_main.EXIT_GATE
    errors = _errors(caplog)
    assert "unknown" in errors and "SWEEP_GATE_ANY_COMMIT=1" in errors
    assert _sweep_jobs(world) == []


def test_the_override_accepts_an_unknown_commit_and_says_so(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _write_gate(tmp_path, passed=ALL_GROUPS, code_commit=None)
    env = _gate_env(
        tmp_path, REPO_REF="", SWEEP_GATE_ANY_COMMIT="1", SWEEP_R0_STEPS="10000000"
    )

    assert _run(env, clock, pool_factory) == 0
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("SWEEP_GATE_ANY_COMMIT" in w and "unknown" in w for w in warnings)


def test_the_override_never_accepts_a_known_other_commit(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    _write_gate(tmp_path, passed=ALL_GROUPS, code_commit=OTHER_COMMIT)
    env = _gate_env(tmp_path, SWEEP_GATE_ANY_COMMIT="1")

    assert _run(env, clock, pool_factory) == sweep_main.EXIT_GATE
    assert _sweep_jobs(world) == []


def test_the_gate_override_must_be_0_or_1(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match="SWEEP_GATE_ANY_COMMIT"):
        load_settings(_env(tmp_path, SWEEP_GATE_ANY_COMMIT="yes"))


def test_a_task_that_failed_the_gate_is_left_out(
    tmp_path: Path, clock: Any, pool_factory: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="resetsweep.sweep.main")
    _write_gate(tmp_path, passed=ALL_GROUPS - {"maze_trap"}, failed={"maze_trap"})

    code = _run(_gate_env(tmp_path, SWEEP_R0_STEPS="10000000"), clock, pool_factory)

    tasks = {arm["task"] for arm in _state_arms(tmp_path)}
    assert code == 0
    assert tasks == ALL_SPARSE - {"maze_trap"}
    assert "maze_trap: failed the learnability gate (no_learning)" in caplog.text


def _ladder_line(caplog: pytest.LogCaptureFixture) -> tuple[float, float]:
    """(expected rung-0 arms, projected total USD) from the rung-sizing log line."""
    (line,) = [
        r.getMessage() for r in caplog.records if r.getMessage().startswith("ladder: ")
    ]
    arms0 = float(line.split("expected arms per rung ")[1].split(",")[0])
    total = float(line.split(", total ")[1].split(" ")[0])
    return arms0, total


def test_a_failed_group_contributes_no_arms_and_no_budget(
    tmp_path: Path, clock: Any, pool_factory: Any, caplog: pytest.LogCaptureFixture
) -> None:  # preflight ruling F11(b), G4
    caplog.set_level(logging.INFO, logger="resetsweep.sweep.main")
    dead = {"maze_trap", "maze_trap_twin"}
    _write_gate(tmp_path / "a", passed=ALL_GROUPS)
    _write_gate(tmp_path / "b", passed=ALL_GROUPS - dead, failed=dead)
    admitted = arm_space("rung0", tasks=sorted(ALL_SPARSE - dead))
    env = {"SWEEP_R0_STEPS": "10000000"}

    assert _run(_gate_env(tmp_path / "a", **env), clock, pool_factory) == 0
    arms_all, usd_all = _ladder_line(caplog)
    caplog.clear()
    assert _run(_gate_env(tmp_path / "b", **env), clock, pool_factory) == 0
    arms_cut, usd_cut = _ladder_line(caplog)

    assert arms_all == len(arm_space("rung0"))
    # the ladder is sized on the admitted arms only: the dead groups are not costed
    assert arms_cut == len(admitted) < arms_all
    assert usd_cut < usd_all
    assert len(_state_arms(tmp_path / "b")) == len(admitted)
    assert not dead & {arm["task"] for arm in _state_arms(tmp_path / "b")}


@pytest.mark.parametrize(
    ("change", "word"),
    [
        ({"budget_steps": 10**12}, "budget_steps"),
        ({"num_envs": 3}, "num_envs"),  # not in SWEEP_NUM_ENVS_GRID
        ({"lr": 0.5}, "ppo.lr"),  # not in LR_GRID
        ({"rollout_len": 16}, "rollout_len"),  # not SWEEP_ROLLOUT_LEN
        ({"ppo": {"clip": 0.3}}, "ppo.clip"),  # a constant PPO field
        ({"minibatch_size": 7}, "ppo.minibatch_size"),  # not minibatch_for(N, T)
        ({"spec_sha256": "ab" * 32}, "spec_sha256"),
    ],
)
def test_a_stale_gate_file_stops_the_sweep_and_names_the_task(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    world: Any,
    caplog: pytest.LogCaptureFixture,
    change: dict[str, Any],
    word: str,
) -> None:  # Review Focus 4
    _write_gate(tmp_path, passed=ALL_GROUPS, **change)

    code = _run(_gate_env(tmp_path), clock, pool_factory)

    errors = _errors(caplog)
    assert code == sweep_main.EXIT_GATE
    assert word in errors and "stale" in errors and "pendulum_sparse" in errors
    assert "uv run sweep-launch --pilot pilots/learnability.toml" in errors  # the fix
    assert not (tmp_path / "sweep" / "scheduler.json").exists()
    assert world.submissions == []  # refused before calibration (M-d): it cost nothing


def test_a_gate_made_from_another_spec_is_stale(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    world: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _write_gate(tmp_path, passed=ALL_GROUPS)
    _gate_spec(tmp_path, seeds="[10000, 10001]")  # the spec changed after the pilot ran

    code = _run(_gate_env(tmp_path), clock, pool_factory)

    errors = _errors(caplog)
    assert code == sweep_main.EXIT_GATE
    assert "stale" in errors and "spec_sha256" in errors and "pendulum_sparse" in errors
    assert _sweep_jobs(world) == []


def test_a_gate_measured_past_the_second_rung_is_stale(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    world: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:  # owner decision D1: stale only past the rung-1 budget
    _write_gate(tmp_path, passed=ALL_GROUPS)  # budget_steps 512

    code = _run(_gate_env(tmp_path, SWEEP_R0_STEPS="170"), clock, pool_factory)

    errors = _errors(caplog)
    assert code == sweep_main.EXIT_GATE
    assert "stale" in errors and "rung-1 budget (510 steps per run; r0 170)" in errors
    # the fix: a longer ladder, or a shorter pilot
    assert "SWEEP_R0_STEPS" in errors and "--r0-steps" in errors
    assert "budget_steps" in errors and str(_spec_path(tmp_path)) in errors
    assert _sweep_jobs(world) == []


def test_a_gate_measured_at_the_second_rung_budget_starts(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:  # owner decision D1: 24.2M steps is the rung-1 budget of r0 = 8.07M
    _gate_spec(tmp_path, budget_steps=24_215_187)
    _write_gate(tmp_path, passed=ALL_GROUPS, budget_steps=24_215_187)

    code = _run(_gate_env(tmp_path, SWEEP_R0_STEPS="8071729"), clock, pool_factory)

    config = _saved_config(tmp_path)
    assert code == 0
    assert config["rung_budgets"][:2] == [8_071_729, 24_215_187]
    assert _sweep_jobs(world)


def test_a_gate_that_does_not_cover_a_task_stops_the_sweep(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    world: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _write_gate(tmp_path, passed=ALL_GROUPS - {"pendulum_sparse"})

    code = _run(_gate_env(tmp_path), clock, pool_factory)

    assert code == sweep_main.EXIT_GATE
    assert "pendulum_sparse: no learnability verdict" in _errors(caplog)
    assert _sweep_jobs(world) == []


def _saved_config(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / "sweep" / "scheduler.json").read_text())["config"]


def test_a_variant_without_a_pass_is_not_expanded(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    _write_gate(tmp_path, passed=ALL_SPARSE)  # no verdict for any task variant

    code = _run(_gate_env(tmp_path, SWEEP_R0_STEPS="10000000"), clock, pool_factory)

    assert code == 0
    assert _saved_config(tmp_path)["allowed_variants"] == []


def test_only_the_variants_that_passed_are_allowed(
    tmp_path: Path, clock: Any, pool_factory: Any
) -> None:
    _write_gate(
        tmp_path,
        passed=ALL_SPARSE | {"maze[lanes=5]"},
        failed={"maze_trap[trap_scale=0.5]"},
    )

    code = _run(_gate_env(tmp_path, SWEEP_R0_STEPS="10000000"), clock, pool_factory)

    assert code == 0
    assert _saved_config(tmp_path)["allowed_variants"] == [["maze", [["lanes", 5]]]]


@pytest.mark.parametrize(
    "second",
    [
        {"passed": ALL_GROUPS - {"maze[lanes=5]"}, "failed": {"maze[lanes=5]"}},
        {
            "passed": ALL_GROUPS,
            "best_success": 0.75,
        },  # another gate, the same allowed set
    ],
    ids=["allowed set", "gate"],
)
def test_a_changed_gate_on_resume_is_refused(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    world: Any,
    caplog: pytest.LogCaptureFixture,
    second: dict[str, Any],
) -> None:  # like the tie seed (G2)
    _write_gate(tmp_path, passed=ALL_GROUPS)
    env = _gate_env(tmp_path, SWEEP_R0_STEPS="10000000")
    assert _run(env, clock, pool_factory) == 0
    saved = _saved_config(tmp_path)
    n_before = len(world.submissions)
    _write_gate(tmp_path, **second)

    code = _run(env, clock, pool_factory)

    errors = _errors(caplog)
    assert code == sweep_main.EXIT_GATE
    assert "saved" in errors and "gate" in errors
    assert len(world.submissions) == n_before
    assert _saved_config(tmp_path) == saved


def test_the_same_gate_on_resume_is_accepted(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    _write_gate(tmp_path, passed=ALL_GROUPS)
    env = _gate_env(tmp_path, SWEEP_R0_STEPS="10000000", SWEEP_CAP_USD="20")
    assert _run(env, clock, pool_factory) == 0
    world.session = 1

    code = _run({**env, "SWEEP_CAP_USD": "28"}, clock, pool_factory)

    assert code == 0
    assert _sweep_jobs(world, session=1)


# --- task 11: pilot mode (spec 9.3) ------------------------------------------------------------


def _write_spec(
    tmp_path: Path,
    *,
    groups: list[str],
    seeds: list[int],
    gate: bool,
    budget_steps: int,
    name: str = "pilot_t",
) -> Path:
    tables = "\n".join(f'[[groups]]\ntask = "{g}"' for g in groups)
    path = tmp_path / f"{name}.toml"
    path.write_text(
        f'name = "{name}"\nbudget_steps = {budget_steps}\nseeds = {seeds}\n'
        f"gate = {str(gate).lower()}\n{tables}\n",
        encoding="utf-8",
    )
    return path


def test_pilot_mode_runs_each_job_once_and_writes_the_gate_file(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    spec = _write_spec(
        tmp_path,
        groups=["pendulum_sparse"],
        seeds=[10000, 10001],
        gate=True,
        budget_steps=1000,
    )
    state = tmp_path / "sweep"

    code = _run(_env(tmp_path, SWEEP_PILOT=str(spec)), clock, pool_factory)

    jobs = _sweep_jobs(world)
    assert code == 0
    assert len(jobs) == 10 * 2
    assert len({(j.spec.arm_id(), j.spec.seed) for j in jobs}) == 20
    assert {j.spec.step_budget for j in jobs} == {1000}
    assert not (state / "scheduler.json").exists()
    assert not (state / "report.json").exists()
    record = GateRecord.load(state / sweep_main.LEARNABILITY_FILE)
    assert record.budget_steps == 1000
    assert [v.group for v in record.verdicts] == ["pendulum_sparse"]
    assert record.spec_sha256 == load_pilot_spec(spec).digest()
    report = json.loads((state / sweep_main.PILOT_REPORT_FILE).read_text())
    assert report["name"] == spec.stem
    assert len(report["rows"]) == 10


def test_the_gate_a_pilot_writes_admits_the_sweep(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    """End to end: the pilot and the sweep build the gate settings the same way (task 10's
    concern 5), so a sweep on the same calibration is not stale."""
    spec = _gate_spec(tmp_path)
    pilot_state = tmp_path / "pilot"
    pilot_env = _env(tmp_path, SWEEP_PILOT=str(spec), SWEEP_STATE_DIR=str(pilot_state))
    assert _run(pilot_env, clock, pool_factory) == 0
    gate = pilot_state / sweep_main.LEARNABILITY_FILE
    record = GateRecord.load(gate)
    assert record.code_commit == COMMIT  # the pilot's REPO_REF
    passed = {group_label(g) for g in variant_groups()} | ALL_SPARSE
    assert {v.group for v in record.verdicts} == passed
    # the sweep calibrates again, in the same (deterministic) fake world
    n_pilot = len(world.submissions)

    code = _run(
        _env(tmp_path, SWEEP_LEARNABILITY_FILE=str(gate), SWEEP_R0_STEPS="10000000"),
        clock,
        pool_factory,
    )

    assert code == 0
    assert len(world.submissions) > n_pilot
    learned = {v.group for v in record.verdicts if v.passed}
    assert {arm["task"] for arm in _state_arms(tmp_path)} == learned & ALL_SPARSE


def test_pilot_mode_stops_at_the_budget_like_a_sweep(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    spec = _write_spec(
        tmp_path,
        groups=sorted(ALL_SPARSE),
        seeds=[10000, 10001, 10002],
        gate=True,
        budget_steps=10_000_000,
    )
    state = tmp_path / "sweep"

    code = _run(_env(tmp_path, SWEEP_PILOT=str(spec)), clock, pool_factory)

    assert code == 0
    assert 0 < len(_sweep_jobs(world)) < 11 * 10 * 3
    assert _ledger(state)[-1]["spent"] <= 20.0 - 5.0 + 1e-9
    # an unfinished gate pilot writes its report but no gate file
    assert (state / sweep_main.PILOT_REPORT_FILE).exists()
    assert not (state / sweep_main.LEARNABILITY_FILE).exists()


def test_pilot_without_gate_writes_no_gate_file(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    spec = _write_spec(
        tmp_path,
        groups=["pendulum_dense"],
        seeds=[10000],
        gate=False,
        budget_steps=1000,
    )
    state = tmp_path / "sweep"

    code = _run(_env(tmp_path, SWEEP_PILOT=str(spec)), clock, pool_factory)

    assert code == 0
    assert len(_sweep_jobs(world)) == 10
    assert (state / sweep_main.PILOT_REPORT_FILE).exists()
    assert not (state / sweep_main.LEARNABILITY_FILE).exists()
    # a non-gate pilot calibrates its own families only
    assert {s.spec.task for s in world.submissions if s.job.rung < 0} <= {
        "pendulum_dense",
        "pendulum_sparse",
    }


def test_a_pilot_resumes_without_rerunning_its_jobs(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    spec = _write_spec(
        tmp_path,
        groups=["pendulum_dense"],
        seeds=[10000],
        gate=False,
        budget_steps=1000,
    )
    env = _env(tmp_path, SWEEP_PILOT=str(spec))
    assert _run(env, clock, pool_factory) == 0
    world.session = 1

    assert _run(env, clock, pool_factory) == 0

    assert [s for s in world.submissions if s.session == 1] == []


def test_a_bad_pilot_spec_is_bad_settings(
    tmp_path: Path, clock: Any, pool_factory: Any, caplog: pytest.LogCaptureFixture
) -> None:
    spec = _write_spec(
        tmp_path, groups=["pendulum_dense"], seeds=[0], gate=False, budget_steps=1000
    )

    code = _run(_env(tmp_path, SWEEP_PILOT=str(spec)), clock, pool_factory)

    assert code == sweep_main.EXIT_SETTINGS
    assert "pilot seed 0" in _errors(caplog)


# --- fix round 1: the sweep adopts the gate's settings (ruling D2-A) ---------------------------


@pytest.mark.parametrize(
    "case", ["missing", "format", "spec_sha256", "coverage", "settings"]
)
def test_a_bad_gate_is_refused_before_calibration(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    world: Any,
    caplog: pytest.LogCaptureFixture,
    case: str,
) -> None:  # M-d: a bad gate costs nothing
    gate = tmp_path / "gate" / "learnability.json"
    if case == "missing":
        gate = tmp_path / "none.json"
    elif case == "format":
        path = _write_gate(tmp_path, passed=ALL_GROUPS)
        path.write_text(json.dumps({**json.loads(path.read_text()), "format": 3}))
    elif case == "spec_sha256":
        _write_gate(tmp_path, passed=ALL_GROUPS, spec_sha256="cd" * 32)
    elif case == "coverage":
        _write_gate(tmp_path, passed=ALL_GROUPS - {"maze"})
    else:
        _write_gate(tmp_path, passed=ALL_GROUPS, ppo={"epochs": 9})

    code = _run(_env(tmp_path, SWEEP_LEARNABILITY_FILE=str(gate)), clock, pool_factory)

    assert code == sweep_main.EXIT_GATE
    assert world.submissions == []
    assert not (tmp_path / "sweep" / "calibration.json").exists()
    assert _errors(caplog)


def test_the_sweep_runs_at_the_gates_settings_on_another_calibration(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    """Ruling D2-A. The pilot's pod and the sweep's pod calibrate differently: here other
    throughput (saturating at 64 envs, so the sweep alone would choose N = 64) and the other
    lr winner. The sweep still starts, at the gate's N and lr."""
    spec = _gate_spec(tmp_path)
    pilot_state = tmp_path / "pilot"
    pilot_env = _env(tmp_path, SWEEP_PILOT=str(spec), SWEEP_STATE_DIR=str(pilot_state))
    assert _run(pilot_env, clock, pool_factory) == 0
    gate = GateRecord.load(pilot_state / sweep_main.LEARNABILITY_FILE)
    measured = {(r["num_envs"], r["ppo"]["lr"]) for r in gate.settings.values()}
    assert measured == {(256, 3e-4)}
    n_pilot = len(world.submissions)
    world.saturate_envs, world.good_lr = 64, 1e-3

    code = _run(
        _env(
            tmp_path,
            SWEEP_LEARNABILITY_FILE=str(pilot_state / sweep_main.LEARNABILITY_FILE),
            SWEEP_R0_STEPS="1000000",
        ),
        clock,
        pool_factory,
    )

    sweep = [s for s in world.submissions[n_pilot:] if s.job.rung >= 0]
    own = CalibrationRecord.load(tmp_path / "sweep" / "calibration.json")
    assert code == 0 and sweep
    # guard: the sweep's own calibration picked the other lr
    assert {chosen_lr(own, family_of(t)) for t in ALL_SPARSE} == {1e-3}
    assert {(s.spec.num_envs, s.spec.ppo.lr) for s in sweep} == {(256, 3e-4)}
    assert {s.spec.ppo.minibatch_size for s in sweep} == {
        ppo_for(3e-4, 256, ROLLOUT_LEN).minibatch_size
    }


def test_the_sweep_adopts_a_gate_at_other_valid_settings(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    _write_gate(tmp_path, passed=ALL_GROUPS, num_envs=128, lr=1e-3)

    code = _run(_gate_env(tmp_path, SWEEP_R0_STEPS="1000000"), clock, pool_factory)

    sweep = _sweep_jobs(world)
    assert code == 0 and sweep
    assert {(s.spec.num_envs, s.spec.ppo.lr) for s in sweep} == {(128, 1e-3)}


def test_a_gate_env_count_this_calibration_did_not_measure_is_refused(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    world: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _write_gate(tmp_path, passed=ALL_GROUPS, num_envs=128)
    world.fails = lambda spec: (
        spec.num_envs == 128
    )  # every N = 128 throughput batch fails

    code = _run(_gate_env(tmp_path, SWEEP_R0_STEPS="10000000"), clock, pool_factory)

    errors = _errors(caplog)
    assert code == sweep_main.EXIT_GATE
    assert "num_envs 128" in errors and "no throughput measurement" in errors
    assert _sweep_jobs(world) == []


def test_a_gate_that_admits_no_sparse_task_is_refused(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    world: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:  # M-e
    _write_gate(tmp_path, passed=VARIANTS, failed=ALL_SPARSE)

    code = _run(_gate_env(tmp_path, SWEEP_R0_STEPS="10000000"), clock, pool_factory)

    errors = _errors(caplog)
    assert code == sweep_main.EXIT_GATE
    assert "admits no sparse task" in errors and "rerun" in errors
    assert _sweep_jobs(world) == []
    assert not (tmp_path / "sweep" / "scheduler.json").exists()


def test_a_pilot_resume_without_its_calibration_is_refused(
    tmp_path: Path, clock: Any, pool_factory: Any, caplog: pytest.LogCaptureFixture
) -> None:  # M-g
    spec = _write_spec(
        tmp_path,
        groups=["pendulum_dense"],
        seeds=[10000],
        gate=False,
        budget_steps=1000,
    )
    env = _env(tmp_path, SWEEP_PILOT=str(spec))
    assert _run(env, clock, pool_factory) == 0
    (tmp_path / "sweep" / "calibration.json").unlink()

    code = _run(env, clock, pool_factory)

    errors = _errors(caplog)
    assert code == sweep_main.EXIT_STATE
    assert "calibration.json is missing" in errors and "SWEEP_STATE_DIR" in errors


# --- fix round 2: families the gate excluded, and fallback families ----------------------------

ACROBOT = "acrobot_swingup_dense"  # the family of acrobot_swingup_sparse
REAL_CALIBRATION = Path(__file__).parent / "fixtures" / "calibration_acrobot_nan.json"


def _acrobot(spec: RunSpec) -> bool:
    return family_of(spec.task) == ACROBOT


def _acrobot_calibration(spec: RunSpec) -> bool:
    """Calibration jobs on the acrobot family fail; sweep jobs (r0 = 1e6 steps) do not."""
    return _acrobot(spec) and spec.step_budget < 100_000


def test_a_family_the_gate_excluded_needs_no_measurement_from_the_sweep(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:  # ruling 1: acrobot was calibrated in the pilot, failed the gate, NaN here
    _write_gate(
        tmp_path,
        passed=ALL_GROUPS - {"acrobot_swingup_sparse"},
        failed={"acrobot_swingup_sparse"},
    )
    world.fails = _acrobot

    code = _run(_gate_env(tmp_path, SWEEP_R0_STEPS="1000000"), clock, pool_factory)

    calibration = CalibrationRecord.load(tmp_path / "sweep" / "calibration.json")
    assert all(v is None for v in calibration.throughput(ACROBOT).values())  # guard
    assert code == 0 and _sweep_jobs(world)
    assert "acrobot_swingup_sparse" not in {a["task"] for a in _state_arms(tmp_path)}


def test_an_admitted_fallback_family_runs_on_the_gates_fallback(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:  # ruling 2: the pilot could not measure acrobot either; the sweep follows it
    _write_gate(
        tmp_path,
        passed=ALL_GROUPS,
        uncalibrated={ACROBOT: (128, 1e-3)},
    )
    world.fails = _acrobot_calibration

    code = _run(_gate_env(tmp_path, SWEEP_R0_STEPS="1000000"), clock, pool_factory)

    acro = [s for s in _sweep_jobs(world) if _acrobot(s.spec)]
    assert code == 0 and acro
    assert {(s.spec.num_envs, s.spec.ppo.lr) for s in acro} == {(128, 1e-3)}


def test_a_calibrated_gate_family_the_sweep_could_not_measure_is_refused(
    tmp_path: Path,
    clock: Any,
    pool_factory: Any,
    world: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _write_gate(tmp_path, passed=ALL_GROUPS)  # every family calibrated
    world.fails = _acrobot_calibration

    code = _run(_gate_env(tmp_path, SWEEP_R0_STEPS="1000000"), clock, pool_factory)

    assert code == sweep_main.EXIT_GATE
    assert f"{ACROBOT} num_envs {GATE_NUM_ENVS}" in _errors(caplog)
    assert _sweep_jobs(world) == []


def test_a_pilot_and_a_sweep_where_acrobot_goes_nan_everywhere(
    tmp_path: Path, clock: Any, pool_factory: Any, world: Any
) -> None:
    """The reviewer's case end to end: every acrobot job is NaN (here: a training failure),
    so the pilot plans acrobot on the fallback and the gate excludes it as a storm; the sweep,
    where acrobot fails again, starts."""
    world.fails = _acrobot
    spec = _gate_spec(tmp_path)
    pilot_state = tmp_path / "pilot"
    pilot_env = _env(tmp_path, SWEEP_PILOT=str(spec), SWEEP_STATE_DIR=str(pilot_state))
    assert _run(pilot_env, clock, pool_factory) == 0
    gate = pilot_state / sweep_main.LEARNABILITY_FILE
    record = GateRecord.load(gate)
    acro = next(v for v in record.verdicts if v.group == "acrobot_swingup_sparse")
    assert (acro.passed, acro.reason) == (False, "failure_storm")
    assert record.settings[ACROBOT]["calibrated"] is False
    assert all(
        record.settings[f]["calibrated"] for f in record.settings if f != ACROBOT
    )

    code = _run(
        _env(tmp_path, SWEEP_LEARNABILITY_FILE=str(gate), SWEEP_R0_STEPS="1000000"),
        clock,
        pool_factory,
    )

    assert code == 0
    assert "acrobot_swingup_sparse" not in {a["task"] for a in _state_arms(tmp_path)}


def _real_settings() -> Any:
    # The pod's defaults (grids 2048/4096/8192 x 1/2/4, rollout 24), not this file's _env.
    return load_settings({"SWEEP_CAP_USD": "100", "SWEEP_GPU_USD_PER_H": "0.69"})


def test_on_the_real_calibration_acrobot_is_a_fallback_and_is_not_required() -> None:
    """From the old sweep's results/state/calibration.json (config and throughput batches,
    errors cut short): every acrobot_swingup_dense batch failed with a NaN."""
    record = CalibrationRecord.load(REAL_CALIBRATION)
    settings = _real_settings()
    families = sorted({family_of(t) for t in ALL_SPARSE})
    gate = sweep_main.gate_settings(
        sweep_main.sweep_plan(record, settings, device="cuda"), families
    )
    assert gate[ACROBOT]["calibrated"] is False  # guard: the reviewer's case
    assert all(gate[f]["calibrated"] for f in families if f != ACROBOT)

    admitted = sweep_main.gate_fixed(
        gate, families
    )  # acrobot admitted, on its fallback
    excluded = sweep_main.gate_fixed(gate, [f for f in families if f != ACROBOT])
    as_calibrated = {
        **admitted,
        ACROBOT: dataclasses.replace(admitted[ACROBOT], calibrated=True),
    }

    for fixed in (admitted, excluded):
        plan = sweep_main.sweep_plan(record, settings, device="cuda", fixed=fixed)
        adopted = sweep_main.gate_settings(plan, fixed)
        assert adopted == {f: gate[f] for f in fixed}
    with pytest.raises(UnmeasuredSettingsError, match=ACROBOT):
        sweep_main.sweep_plan(record, settings, device="cuda", fixed=as_calibrated)
