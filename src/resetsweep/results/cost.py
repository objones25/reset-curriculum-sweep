"""Cost of the sweep per method and per score, and the runs that are not ok (design spec 6.3,
Q9). Pure: runs, the snapshot row and the sweep-progress rows in, plain rows out. Money and
worker time add up across rounds, so this is the one table that sums over them."""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Final

from resetsweep.results.analysis import Row
from resetsweep.results.records import RunRecord

USD_BASIS: Final = (
    "approximate (by worker time): share of timed worker-seconds x "
    "(spent_usd - calibration_usd)"
)
SPEND_KEY: Final = "spent_usd"
CALIBRATION_KEY: Final = "calibration_usd"


_ENV_STEP_FIELDS: Final = (
    "env_steps_total",
    "env_steps_train",
    "env_steps_walk",
    "env_steps_screen",
    "env_steps_scout",
)


def _latest(
    progress: Sequence[tuple[int, str, float | None]], key: str
) -> tuple[int, float] | None:
    """(step, value) of the key's last non-null value."""
    found = [
        (step, value) for step, k, value in progress if k == key and value is not None
    ]
    return max(found) if found else None


def _spend(
    progress: Sequence[tuple[int, str, float | None]],
) -> tuple[float | None, int | None, str | None]:
    """(sweep spend without calibration, the step it was logged at, why there is none)."""
    spent, calibration = (
        _latest(progress, SPEND_KEY),
        _latest(progress, CALIBRATION_KEY),
    )
    if spent is None or calibration is None:
        missing = [
            key
            for key, found in ((SPEND_KEY, spent), (CALIBRATION_KEY, calibration))
            if found is None
        ]
        return None, None, f"no {' or '.join(missing)} in sweep_progress"
    return spent[1] - calibration[1], spent[0], None


def _total(runs: Sequence[RunRecord], field: str) -> float:
    return float(sum(v for r in runs if (v := getattr(r, field)) is not None))


def _cost_rows(
    kind: str,
    cells: Mapping[str, Sequence[RunRecord]],
    snapshot: Mapping[str, Any],
    progress: Sequence[tuple[int, str, float | None]],
) -> list[Row]:
    spend, step, note = _spend(progress)
    total_s = sum(_total(runs, "wall_s") for runs in cells.values())
    out: list[Row] = []
    for key in sorted(cells):
        runs = cells[key]
        worker_s = _total(runs, "wall_s")
        share = worker_s / total_s if total_s > 0 else None
        speeds = [r.steps_per_s for r in runs if r.steps_per_s is not None]
        out.append(
            {
                "kind": kind,
                "key": key,
                "n_runs": len(runs),
                "n_runs_timed": sum(r.wall_s is not None for r in runs),
                "worker_s": worker_s,
                "worker_share": share,
                "attributed_usd": None
                if share is None or spend is None
                else share * spend,
                "usd_basis": USD_BASIS,
                "usd_note": note,
                "sweep_spend_usd": spend,
                "spend_step": step,
                "spend_as_of": snapshot["taken_at"],
                "sweep_finished": bool(snapshot["sweep_finished"]),
                **{field: _total(runs, field) for field in _ENV_STEP_FIELDS},
                "steps_per_s_median": float(statistics.median(speeds))
                if speeds
                else None,
                "n_steps_per_s": len(speeds),
            }
        )
    return out


def cost(
    runs: Sequence[RunRecord],
    snapshot: Mapping[str, Any],
    progress: Sequence[tuple[int, str, float | None]],
) -> list[Row]:
    """Q9, three kinds of row (`kind`), over the sweep runs of every round together:

    - ``method`` and ``score`` (`key`: the method, or the score name, `-` for none):
      `worker_s`, the sum of the runs' wall time; `worker_share` of all timed worker-seconds;
      `attributed_usd` = share x `sweep_spend_usd`, the last `spent_usd` minus the last
      `calibration_usd` in `progress` (`store.read_progress` rows), logged at `spend_step`.
      It is `USD_BASIS`: approximate, because a run without a wall time (`n_runs` minus
      `n_runs_timed`: failed or still running) is not counted and idle workers are spread
      pro rata. None with `usd_note` when the spend is not in the database. Also the
      env-step split sums and the median `perf/steps_per_s` over `n_steps_per_s` runs.
      `spend_as_of` / `sweep_finished` come from `snapshot` (`store.read_snapshot`).
    - ``not_ok``: the runs that are not ok, counted by `status`, `error` and
      `status_source`. Errors exist only for statuses that came from the sweep's state.
    """
    sweep = [r for r in runs if r.kind == "sweep"]
    by_method: dict[str, list[RunRecord]] = {}
    by_score: dict[str, list[RunRecord]] = {}
    not_ok = Counter[tuple[str, str | None, str]]()
    for r in sweep:
        if r.method is None:
            raise ValueError(f"sweep run {r.wandb_id} has no method")
        by_method.setdefault(r.method, []).append(r)
        by_score.setdefault(r.score or "-", []).append(r)
        if r.status != "ok":
            not_ok[r.status, r.error, r.status_source] += 1
    failures: list[Row] = [
        {
            "kind": "not_ok",
            "status": status,
            "error": error,
            "status_source": source,
            "n_runs": n,
        }
        for (status, error, source), n in sorted(
            not_ok.items(), key=lambda item: (item[0][0], item[0][1] or "", item[0][2])
        )
    ]
    return [
        *_cost_rows("method", by_method, snapshot, progress),
        *_cost_rows("score", by_score, snapshot, progress),
        *failures,
    ]
