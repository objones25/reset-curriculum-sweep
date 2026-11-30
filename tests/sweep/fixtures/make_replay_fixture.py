"""Write the replay fixture `tests/sweep/fixtures/replay_small/` from the current scheduler.

Usage: ``uv run python tests/sweep/fixtures/make_replay_fixture.py``

One in-memory-sized sweep (`sweep_sim.run_sweep`) on the first 2 score settings of 3 of the
simulated methods (6 arms) and the `pendulum_sparse` controls, `tie_seed=1`, `noise_seed=1`,
gains (0.0, 0.6, 1.0), with one arm failing every attempt, timeouts on 5% of attempts (so
some rows are same-seed reissues, attempt > 0), and the `arm_dense` anchor `uniform` failing
every attempt (that dense group halts with `anchor_failed` at the final rung), and the first
arm of the second method training exactly like the first arm of the first (a duplicate class
across two methods, recorded in the promotion decisions), written to
`results.jsonl` and
`scheduler.json` by the scheduler itself, and the rung-0 arms to `arms.json` with the
scheduler's arm codec. Every input is seeded, so the files are a pure function of the code:
`test_regenerating_the_fixture_gives_identical_files` regenerates them and compares bytes, so
a scheduler change that alters any decision shows up as a fixture diff, never a silent pass.

Regenerate only when a spec change alters the rules or a task adds a `RunResult` field, and
say so in that commit. Tasks 8 (`train_fingerprint`), 13 (`pool_success_share`), 21
(`train_wall_s`, `eval_wall_s`) and 23 (`optimizer_steps`, `optimizer_steps_planned`) add
fields, so each ends by running this script and committing the result.
"""

import json
import sys
from pathlib import Path

# A script's own directory is what Python puts on sys.path; the helpers live one and two up.
for _p in (Path(__file__).parents[1], Path(__file__).parents[2]):  # tests/sweep, tests
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import sweep_sim

from resetsweep.sweep.arms import Arm
from resetsweep.sweep.scheduler import (
    PROTECTED_METHODS,
    RESULTS_FILE,
    STATE_FILE,
    _arm_to_json,  # pyright: ignore[reportPrivateUsage] # the scheduler's own arm codec
    arm_key,
)
from resetsweep.train import FailureKind

FIXTURE_DIR = Path(__file__).parent / "replay_small"
ARMS_FILE = "arms.json"
TIE_SEED = 1
NOISE_SEED = 1
GAINS = (0.0, 0.6, 1.0)
TIMEOUT_RATE = 0.05
HALTED_GROUP = "arm_dense"


def fixture_arms() -> list[Arm]:
    """The controls and the first 2 score settings of the first 3 `SIM_METHODS`."""
    arms = sweep_sim.synthetic_arms()
    out = [a for a in arms if a.method in PROTECTED_METHODS]
    for method in sweep_sim.SIM_METHODS[:3]:
        out += [a for a in arms if a.method == method][:2]
    return out


def write_fixture(out_dir: Path) -> None:
    """Write `results.jsonl`, `scheduler.json` and `arms.json` into `out_dir`, replacing them."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in (RESULTS_FILE, STATE_FILE, ARMS_FILE):
        (out_dir / name).unlink(missing_ok=True)
    arms = fixture_arms()
    doomed = [a for a in arms if a.method not in PROTECTED_METHODS][-1]

    timeouts = sweep_sim.isolated_failures(TIMEOUT_RATE, NOISE_SEED, kind="timeout")

    def fail(arm: Arm, seed: int, attempt: int) -> FailureKind | None:
        if arm == doomed or (arm.task == HALTED_GROUP and arm.method == "uniform"):
            return "training"
        return timeouts(arm, seed, attempt)

    quality, _ = sweep_sim.qualities(arms, seed=NOISE_SEED)
    # The first arm of the second method trains exactly like the first arm of the first: one
    # identity and one quality, so every promotion of their group records a duplicate class
    # spanning two methods (spec 5.8, task 8 fix round 1).
    ordinary = [a for a in arms if a.method not in PROTECTED_METHODS]
    original, twin = ordinary[0], ordinary[2]
    assert original.method != twin.method and twin != doomed

    def as_original(arm: Arm) -> Arm:
        return original if arm == twin else arm

    world = sweep_sim.World(
        quality=lambda arm: quality(as_original(arm)),
        gains=GAINS,
        noise_seed=NOISE_SEED,
        fail=fail,
        identity=lambda arm: arm_key(as_original(arm)),
    )
    sweep_sim.run_sweep(arms, world, tie_seed=TIE_SEED, state_dir=out_dir)
    rows = [_arm_to_json(a) for a in arms]
    (out_dir / ARMS_FILE).write_text(
        json.dumps(rows, sort_keys=True, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    write_fixture(FIXTURE_DIR)
    sizes = {p.name: p.stat().st_size for p in sorted(FIXTURE_DIR.iterdir())}
    print(f"wrote {FIXTURE_DIR}: {sizes}")
