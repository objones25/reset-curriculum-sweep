"""Time to a trained policy, the sweep's central measure: can chosen reset states train a
policy in less wall-clock time than plain PPO?

A run is *trained* from the first evaluation after which eval success stays at or above
`TRAINED_FLOOR` through its last evaluation ("held to the end"). Its time is
`perf/train_wall_s` logged with that evaluation: cumulative seconds in training iterations
(rollout to PPO update), evaluations and start-up excluded (`train.py`, `perf/train_wall_s`).
Runs shared a GPU with about three others, so these times carry contention noise.

Plain PPO's *bar* on a seed is its time to trained, or its whole training time when it never
trained: an arm trained sooner saved at least the difference. That is a lower bound, not proof
plain PPO would never train.

Pure functions: no database and no I/O.
"""

import dataclasses
import math
import re
import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

TRAINED_FLOOR: Final = 0.95
EVAL_KEY: Final = "eval/success"
STEPS_KEY: Final = "env_steps/total"
TRAIN_S_KEY: Final = "perf/train_wall_s"


class Untimeable(ValueError):
    """The run cannot be timed; `reason` says why, in words the page shows."""

    reason: str = "cannot be timed"


class TooFewEvaluations(Untimeable):
    """Fewer than 2 evaluations: no learning curve to read a time from."""

    reason = "fewer than 2 evaluations"


class NoTrainClock(Untimeable):
    """The run's history has no `perf/train_wall_s` at all: it was logged before the clock
    existed (the first sweep), so its time to trained cannot be measured."""

    reason = "no training clock"


@dataclass(frozen=True)
class RunTime:
    trained_s: float | None  # training seconds at the held-to-the-end eval; None: never
    trained_steps: int | None
    first_reach_s: float | None  # first eval at or above the floor, held or not
    stability: (
        float | None
    )  # share of evals after the first reach at or above the floor
    full_s: float  # training seconds of the whole run
    full_steps: int


def _clock(row: Mapping[str, Any], *, first: bool) -> float:
    value = row.get(TRAIN_S_KEY)
    if value is None:
        if first:
            return 0.0  # the evaluation before training: no iteration has run yet
        raise ValueError(
            f"an evaluation after step 0 has no {TRAIN_S_KEY}: {dict(row)}"
        )
    return float(value)


def eval_points(rows: Sequence[Mapping[str, Any]]) -> list[tuple[int, float, float]]:
    """(env steps, training seconds, eval success) of each evaluation, in step order. Raises
    as `run_time` does."""
    evals = sorted(
        (r for r in rows if r.get(EVAL_KEY) is not None),
        key=lambda r: float(r.get(STEPS_KEY) or 0),
    )
    if len(evals) < 2:
        raise TooFewEvaluations(f"need at least 2 evaluations, got {len(evals)}")
    if all(r.get(TRAIN_S_KEY) is None for r in evals):
        raise NoTrainClock(f"no evaluation carries {TRAIN_S_KEY}")
    return [
        (int(r.get(STEPS_KEY) or 0), _clock(r, first=i == 0), float(r[EVAL_KEY]))
        for i, r in enumerate(evals)
    ]


def run_time(rows: Sequence[Mapping[str, Any]]) -> RunTime:
    """`RunTime` of one run from its history rows (any order; rows without `eval/success`
    are ignored). Raises ValueError with fewer than 2 evaluations, or when an evaluation after
    the first has no training clock (`NoTrainClock` when none has)."""
    points = eval_points(rows)
    steps = [s for s, _, _ in points]
    clock = [c for _, c, _ in points]
    success = [y for _, _, y in points]
    held: int | None = None
    for i in range(len(points) - 1, -1, -1):
        if success[i] < TRAINED_FLOOR:
            break
        held = i
    first = next((i for i, y in enumerate(success) if y >= TRAINED_FLOOR), None)
    later = success[first + 1 :] if first is not None else []
    return RunTime(
        trained_s=None if held is None else clock[held],
        trained_steps=None if held is None else steps[held],
        first_reach_s=None if first is None else clock[first],
        stability=(sum(y >= TRAINED_FLOOR for y in later) / len(later))
        if later
        else None,
        full_s=clock[-1],
        full_steps=steps[-1],
    )


def ppo_bar(r: RunTime) -> float:
    """The time an arm must beat on plain PPO's seed: its time to trained, else its whole
    training time (a lower bound on plain PPO's time to trained)."""
    return r.trained_s if r.trained_s is not None else r.full_s


# --- per-arm tables ----------------------------------------------------------------------------

FINAL_ROUND: Final = 2
PPO_METHOD: Final = "uniform"
HIGH_MIN_WINS: Final = 4
HIGH_RUNS: Final = 5  # a dropped-early arm (fewer runs) is never high confidence
_NEVER: Final = math.inf

Row = dict[str, Any]


def _slots(rows: Sequence[Mapping[str, Any]], arm: str) -> dict[int, Mapping[str, Any]]:
    out: dict[int, Mapping[str, Any]] = {}
    for r in rows:
        slot = int(r["slot"])
        if slot in out:
            raise ValueError(f"arm {arm}: two ok runs in seed slot {slot}")
        out[slot] = r
    return out


def _t(r: Mapping[str, Any]) -> float:
    return _NEVER if r["trained_s"] is None else float(r["trained_s"])


def _bar(r: Mapping[str, Any]) -> float:
    return float(r["trained_s"]) if r["trained_s"] is not None else float(r["full_s"])


def _finite_or_none(x: float) -> float | None:
    return None if math.isinf(x) else x


def _median(values: Sequence[float]) -> float:
    return statistics.median(values)


def time_arms(run_rows: Sequence[Mapping[str, Any]]) -> list[Row]:
    """One row per (group, round, arm) from `time_runs` rows (ok runs only, `slot` = seed % 1000).

    Every row: `n_runs` (runs that could be timed), `n_untimed`, `n_trained`, `median_trained_s` / `median_trained_steps` (over all
    runs, a never-trained run counting as never; None when the median is never),
    `median_stability`, `n_reached` and `median_first_reach_s` (over the runs that ever
    reached the floor, held or not), `n_dipped` (runs that fell below the floor after first
    reaching it, whether or not they held it later), and plain PPO's `ppo_n_runs`,
    `ppo_n_trained`, `ppo_bar_median_s` in the same group and round (None without PPO).
    Final round, arms other than PPO in a group with PPO: `wins` / `losses` (seed slots both
    ran: a win when trained before PPO's bar on that slot), `contender` (trained on at least
    as many runs as PPO and at least one, median time below PPO's median bar), and for
    contenders `confidence` (high: wins >= 4, no losses, 5 runs; medium: wins > losses;
    else low), `time_saved_s` (PPO's median bar minus the arm's median) and `rank` within the
    group (runs trained descending, then median time). Raises ValueError for two ok runs in
    one seed slot of an arm."""
    by_arm: dict[tuple[str, int, str], list[Mapping[str, Any]]] = {}
    untimed: Counter[tuple[str, int, str]] = Counter()
    for r in run_rows:
        key = (r["group"], int(r["round"]), r["arm"])
        if r.get("untimed") is None:
            by_arm.setdefault(key, []).append(r)
        else:
            untimed[key] += 1
            by_arm.setdefault(key, [])
    ppo_of: dict[tuple[str, int], dict[int, Mapping[str, Any]]] = {}
    for (group, round, arm), rows in by_arm.items():
        if rows and rows[0]["method"] == PPO_METHOD:
            ppo_of[(group, round)] = _slots(rows, arm)
    out: list[Row] = []
    method_of = {
        (r["group"], int(r["round"]), r["arm"]): (r["method"], r["score"])
        for r in run_rows
    }
    for (group, round, arm), rows in sorted(by_arm.items()):
        if not rows:
            continue  # no run of this arm has a stored history: nothing to time
        slots = _slots(rows, arm)
        times = [_t(r) for r in slots.values()]
        stab = [
            float(r["stability"]) for r in slots.values() if r["stability"] is not None
        ]
        firsts = [
            float(r["first_reach_s"])
            for r in slots.values()
            if r["first_reach_s"] is not None
        ]
        steps = [
            _NEVER if r["trained_steps"] is None else float(r["trained_steps"])
            for r in slots.values()
        ]
        row: Row = {
            "group": group,
            "round": round,
            "arm": arm,
            "method": method_of[(group, round, arm)][0],
            "score": method_of[(group, round, arm)][1],
            "n_runs": len(slots),
            "n_untimed": untimed[(group, round, arm)],
            "n_trained": sum(not math.isinf(t) for t in times),
            "median_trained_s": _finite_or_none(_median(times)),
            "median_trained_steps": _finite_or_none(_median(steps)),
            "median_stability": _median(stab) if stab else None,
            "n_reached": len(firsts),
            "n_dipped": sum(
                r["stability"] is not None and float(r["stability"]) < 1.0
                for r in slots.values()
            ),
            "median_first_reach_s": _median(firsts) if firsts else None,
            "ppo_n_runs": None,
            "ppo_n_trained": None,
            "ppo_bar_median_s": None,
            "wins": None,
            "losses": None,
            "contender": None,
            "confidence": None,
            "time_saved_s": None,
            "rank": None,
        }
        ppo = ppo_of.get((group, round))
        if ppo is not None:
            ppo_bar_median = _median([_bar(r) for r in ppo.values()])
            row["ppo_n_runs"] = len(ppo)
            row["ppo_n_trained"] = sum(r["trained_s"] is not None for r in ppo.values())
            row["ppo_bar_median_s"] = ppo_bar_median
            if round == FINAL_ROUND and row["method"] != PPO_METHOD:
                _judge(row, slots, ppo, times, ppo_bar_median)
        out.append(row)
    _rank(out)
    return out


def _judge(
    row: Row,
    slots: Mapping[int, Mapping[str, Any]],
    ppo: Mapping[int, Mapping[str, Any]],
    times: Sequence[float],
    ppo_bar_median: float,
) -> None:
    shared = sorted(set(slots) & set(ppo))
    wins = sum(_t(slots[s]) < _bar(ppo[s]) for s in shared)
    losses = len(shared) - wins
    median = _median(times)
    contender = (
        row["n_trained"] >= max(row["ppo_n_trained"], 1) and median < ppo_bar_median
    )
    row.update(wins=wins, losses=losses, contender=contender)
    if not contender:
        return
    if wins >= HIGH_MIN_WINS and losses == 0 and row["n_runs"] >= HIGH_RUNS:
        confidence = "high"
    elif wins > losses:
        confidence = "medium"
    else:
        confidence = "low"
    row.update(confidence=confidence, time_saved_s=ppo_bar_median - median)


def _rank(rows: list[Row]) -> None:
    groups: dict[str, list[Row]] = {}
    for r in rows:
        if r["contender"]:
            groups.setdefault(r["group"], []).append(r)
    for contenders in groups.values():
        contenders.sort(
            key=lambda r: (-r["n_trained"], r["median_trained_s"], r["arm"])
        )
        for i, r in enumerate(contenders, start=1):
            r["rank"] = i


def method_price(run_rows: Sequence[Mapping[str, Any]]) -> list[Row]:
    """Per (group, round, method): `price_vs_ppo`, the median over the method's ok runs of
    (training seconds per env step charged) / (plain PPO's median in the same group and round);
    `break_even_steps_share` = 1 / price: the share of plain PPO's steps the method must reach
    trained within to save time. Groups and rounds without plain PPO are left out."""
    per_step: dict[tuple[str, int], list[tuple[str, float]]] = {}
    for r in run_rows:
        if r.get("untimed") is not None:
            continue
        if int(r["full_steps"]) <= 0:
            raise ValueError(f"run {r['wandb_id']} has no env steps")
        per_step.setdefault((r["group"], int(r["round"])), []).append(
            (r["method"], float(r["full_s"]) / int(r["full_steps"]))
        )
    out: list[Row] = []
    for (group, round), values in sorted(per_step.items()):
        ppo = [v for m, v in values if m == PPO_METHOD]
        if not ppo:
            continue
        base = _median(ppo)
        for method in sorted({m for m, _ in values}):
            ratios = [v / base for m, v in values if m == method]
            price = _median(ratios)
            out.append(
                {
                    "group": group,
                    "round": round,
                    "method": method,
                    "n_runs": len(ratios),
                    "price_vs_ppo": price,
                    "break_even_steps_share": 1.0 / price,
                }
            )
    return out


SEED_SLOT_MOD: Final = 1000  # a training retry runs on seed + 1000 (sweep.scheduler)


def time_runs(
    arm_rounds_rows: Sequence[Mapping[str, Any]],
    runs: Mapping[str, Any],
    history: Callable[[str], Sequence[Mapping[str, Any]] | None],
) -> list[Row]:
    """One row per ok run behind `arm_rounds` (its `wandb_ids`, one run per seed): the arm's
    group, round, arm, method and score, the run's `wandb_id`, `slot` (seed % 1000, so a retry
    pairs with its seed) and the `RunTime` fields. `runs` maps a W&B id to its record (`status`,
    `seed`); `history` returns a run's stored history rows, or None when none is stored. A run
    that cannot be timed (no stored history, or no training clock in it) has `untimed` set to
    the reason and no times; `time_arms` counts it and never times it."""
    out: list[Row] = []
    for arm in arm_rounds_rows:
        for wandb_id in arm["wandb_ids"]:
            run = runs[wandb_id]
            if run.status != "ok":
                continue
            rows = history(wandb_id)
            untimed: str | None = None
            times: dict[str, Any] = dict.fromkeys(
                f.name for f in dataclasses.fields(RunTime)
            )
            if rows is None:
                untimed = "no stored history"
            else:
                try:
                    times = dataclasses.asdict(run_time(rows))
                except Untimeable as e:
                    untimed = e.reason
            out.append(
                {
                    "group": arm["group"],
                    "round": arm["round"],
                    "arm": arm["arm"],
                    "method": arm["method"],
                    "score": arm["score"],
                    "wandb_id": wandb_id,
                    "slot": int(run.seed) % SEED_SLOT_MOD,
                    "untimed": untimed,
                    **times,
                }
            )
    return out


def time_curves(
    run_rows: Sequence[Mapping[str, Any]],
    arm_rows: Sequence[Mapping[str, Any]],
    history: Callable[[str], Sequence[Mapping[str, Any]] | None],
    *,
    top: int = 3,
) -> list[Row]:
    """Evaluation points (env steps, training seconds, success) of every timed final-round run
    of plain PPO (`place` 0) and of each task's `top` leading other arms (`place` 1..top: runs
    trained descending, then median time to trained, then name; contender or not, so a task
    with no contender still shows what came closest). One row per point, with the run's
    group, arm, method, score, wandb_id and slot, and the arm's `contender` flag."""
    final = [a for a in arm_rows if a["round"] == FINAL_ROUND]
    place: dict[tuple[str, str], int] = {}
    contender: dict[tuple[str, str], Any] = {}
    for group in sorted({a["group"] for a in final}):
        arms = [a for a in final if a["group"] == group]
        others = sorted(
            (a for a in arms if a["method"] != PPO_METHOD),
            key=lambda a: (
                -a["n_trained"],
                _NEVER if a["median_trained_s"] is None else a["median_trained_s"],
                a["arm"],
            ),
        )
        for a in arms:
            contender[(group, a["arm"])] = a["contender"]
            if a["method"] == PPO_METHOD:
                place[(group, a["arm"])] = 0
        for i, a in enumerate(others[:top], start=1):
            place[(group, a["arm"])] = i
    out: list[Row] = []
    for r in run_rows:
        key = (r["group"], r["arm"])
        if (
            int(r["round"]) != FINAL_ROUND
            or key not in place
            or r.get("untimed") is not None
        ):
            continue
        rows = history(r["wandb_id"])
        if rows is None:
            raise ValueError(f"run {r['wandb_id']} was timed but has no stored history")
        for steps, seconds, success in eval_points(rows):
            out.append(
                {
                    "group": r["group"],
                    "arm": r["arm"],
                    "method": r["method"],
                    "score": r["score"],
                    "wandb_id": r["wandb_id"],
                    "slot": r["slot"],
                    "place": place[key],
                    "contender": contender[key],
                    "env_steps": steps,
                    "train_s": seconds,
                    "success": success,
                }
            )
    return out


_INVERTED: Final = re.compile(r"^inverted\[inner=([^,\]]+),inner_kw=\{([^}]*)\}\]$")


def _original_of_inverted(score_part: str) -> str | None:
    """`slope[form=abs]` for `inverted[inner=slope,inner_kw={form=abs}]`; None otherwise."""
    m = _INVERTED.match(score_part)
    if m is None:
        return None
    return f"{m.group(1)}[{m.group(2)}]" if m.group(2) else m.group(1)


def _better(a: Mapping[str, Any], b: Mapping[str, Any]) -> int:
    """1 when `a` trained on more runs, or as many and sooner (median); -1 the reverse; 0 tie."""

    def key(r: Mapping[str, Any]) -> tuple[int, float]:
        t = r["median_trained_s"]
        return (int(r["n_trained"]), -(_NEVER if t is None else float(t)))

    ka, kb = key(a), key(b)
    return (ka > kb) - (ka < kb)


def score_pairs(arm_rows: Sequence[Mapping[str, Any]]) -> list[Row]:
    """Final round: each arm with a real score (not `random`, `inverted` or none) against
    its `control` arm, the same method, settings and task with the score inverted
    (`inverted[inner=...]`) or replaced by `random`, where that arm ran. `outcome` is "score"
    when the arm with the real score trained on more runs, or as many and sooner by median,
    "control" for the reverse and "equal" otherwise."""
    final = {a["arm"]: a for a in arm_rows if int(a["round"]) == FINAL_ROUND}
    out: list[Row] = []
    for label, a in sorted(final.items()):
        prefix, _, score_part = label.rpartition("/")
        if a["score"] in (None, "-", "random", "inverted"):
            continue
        controls = {
            "inverted": next(
                (
                    c
                    for c_label, c in final.items()
                    if c_label.rpartition("/")[0] == prefix
                    and _original_of_inverted(c_label.rpartition("/")[2]) == score_part
                ),
                None,
            ),
            "random": final.get(f"{prefix}/random"),
        }
        for control, c in controls.items():
            if c is None:
                continue
            verdict = _better(a, c)
            out.append(
                {
                    "group": a["group"],
                    "method": a["method"],
                    "score": a["score"],
                    "score_arm": label,
                    "control": control,
                    "control_arm": c["arm"],
                    "score_n_trained": a["n_trained"],
                    "score_median_s": a["median_trained_s"],
                    "control_n_trained": c["n_trained"],
                    "control_median_s": c["median_trained_s"],
                    "outcome": {1: "score", -1: "control", 0: "equal"}[verdict],
                }
            )
    return out
