"""Dataset files and store documents for the results dashboard (a claude.ai Data-type page).

`export_datasets` turns the analysed database into one JSON file per dataset,
``{"rows": [...], "meta": [...]}``: flat rows (a list or dict cell is JSON text; NaN and
infinity become null) and the `meta` entries readers see beside each number: the command and
function that made the rows, that function's source, the snapshot time, the code commit,
whether the sweep had finished, whether the arm statuses are authoritative and whether the
analysis matches the sweep's own report. The export refuses result tables that were not
computed from the current snapshot (`questions.require_current`). `store_batch` builds the writes that put the
datasets and the page (`index.html`, `app.js`, beside this module) into the page's store.
Nothing here talks to claude.ai: uploading the files and sending the batch is the caller's.

Rules the rows follow:

- Rounds are never mixed. A row with a `round` also has `round_name`, the label a reader
  sees (`common.ROUND_NAMES`); the page prints no other round label.
- A row with a verdict has `claim` (`common.is_claim`): only then may the page state the
  verdict as a finding. It also has `sweep_finished`, one of the things a claim needs.
- The export adds columns the page needs side by side (`task`, `round_name`, `claim`, and on
  `arm_rounds` the leaderboard's score and verdict of the same round and the medians of
  the ok runs' end-of-training values and compute cost); it changes no number the analysis
  wrote. `curves`, the `train_curves_*` and `run_curves_*` series and `snapshot` are
  computed here.
"""

from __future__ import annotations

import inspect
import json
import math
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, partial
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, NamedTuple
from urllib.parse import quote

import numpy as np

from resetsweep.results import (
    analysis,
    contrasts,
    cost,
    derived,
    questions,
    training_time,
    wallclock,
)
from resetsweep.results.analysis import FINAL_ROUND
from resetsweep.results.common import ROUND_NAMES, is_claim, provenance
from resetsweep.results.dashboard.history_curves import (
    GRID_POINTS,
    SHARE_KEYS,
    VALUE_DIGITS,
    RunSeries,
    count_per_point,
    grid,
    iqm_per_point,
    key_family,
    last_update_past,
    round_values,
    run_series,
    with_shares,
)
from resetsweep.results.dashboard.verdicts import load_verdicts, render_verdicts
from resetsweep.results.glossary import Glossary, load_glossary
from resetsweep.results.records import (
    RunRecord,
    reached_of,
    steps_to_first_of,
    summary_values,
)
from resetsweep.results.store import (
    iter_histories,
    read_curve_points,
    read_curves,
    read_progress,
    read_result_tables,
    read_runs,
    read_snapshot,
)
from resetsweep.sweep.stats import iqm

DATASET_IDS: Final = (
    "snapshot",
    "runs",
    "arm_rounds",
    "leaderboard_r0",
    "leaderboard_r1",
    "leaderboard_r2",
    "overall",
    "method_effect",
    "score_effect",
    "contrasts",
    "task_variants",
    "diagnostics",
    "dense_check",
    "pruning_audit",
    "funnel",
    "metric_agreement",
    "cost",
    "time_arms",
    "time_curves",
    "score_pairs",
    "method_price",
    "verdicts",
    "curves",
    "train_curves_ic",
    "train_curves_method",
    "train_curves_ppo",
    "train_curves_budget",
    "run_curves_eval",
    "run_curves_ic",
    "run_curves_method",
    "run_curves_ppo",
    "run_curves_budget",
    "run_curves_cost",
    "run_curves_other",
    "glossary",
)
PAGE_FILES: Final = ("index.html", "app.js")
PAGE_TITLE: Final = "Reset-curriculum sweep results"
# The page type's limits, taken on the safe side of "256 KB" and "15 MB".
FILE_BYTES_MAX: Final = 256_000
DATASET_BYTES_MAX: Final = 15_000_000
UPDATED_BY: Final = "sweep-results"
# wandb 0.31.2 builds a run's page as app_url + "entity/project/runs/id" (`Run.url`), and
# the app URL of this deployment is the Forge host plus `urls.FORGE_APP_PATH`.
WANDB_APP_URL: Final = "https://forge.coreweave.com/wandb"
# `entity/project`, each one plain path part: nothing that could add a part or a query.
_WANDB_PROJECT: Final = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
# Columns that hold a yes/no. SQLite hands them back as 0/1; the page tests `=== true`.
_BOOL_COLUMNS: Final = frozenset(
    {
        "claim",
        "best_claim",
        "sweep_finished",
        "statuses_authoritative",
        "provisional",
        "on_leaderboard",
        "leader_same",
        "final_leader_ran_at_r0",
        "disagree",
    }
)
_BLOB_PREFIX: Final = "/_blob/"
_PACKAGE: Final = "resetsweep.results.dashboard"
# The defaults of `stats.bootstrap_ci`, which the curve band reproduces per checkpoint.
_BOOT_RESAMPLES: Final = 2000
_BOOT_ALPHA: Final = 0.05
_BOOT_SEED: Final = 0
_TRIM: Final = 0.25
_CURVE_DECIMALS: Final = 6
_PPO_HEALTH: Final = ("approx_kl", "clip_frac", "explained_var", "entropy")
_STATUSES_TEXT: Final[Mapping[bool, str]] = {
    True: "authoritative (sweep state files)",
    False: "inferred from W&B (provisional)",
}

Row = dict[str, Any]


@dataclass(frozen=True)
class DatasetFile:
    """One exported dataset: its id in the page's store, the title and one-sentence
    description readers see in Sources, the JSON file and its row count."""

    id: str
    title: str
    description: str
    path: Path
    n_rows: int


@dataclass(frozen=True)
class _Derived:
    """What `_derive` works out once for the datasets that share it."""

    ok_runs: Mapping[tuple[str, int], list[RunRecord]]  # (arm, round) -> its ok runs
    uniform_wall: Mapping[
        tuple[str, int], list[float]
    ]  # (group, round) -> wall seconds
    first_reward: Mapping[str, derived.FirstReward]  # every sweep run
    auc_equal_wall: Mapping[str, float]  # the runs that have one


@dataclass(frozen=True)
class _Inputs:
    """Everything the row builders read, loaded from the database once."""

    tables: Mapping[str, list[Row]]
    snapshot: Mapping[str, Any]
    analysis: Mapping[str, Any]  # the `analysis_meta` row, checked against the snapshot
    runs: Sequence[RunRecord]  # sweep runs, then tuning runs
    progress: Sequence[tuple[int, str, float | None]]
    curves: Mapping[str, list[tuple[int, float]]]
    series: Mapping[str, RunSeries]  # sweep runs with a stored history, on their grid
    derived: _Derived
    glossary: Glossary
    wandb_project: str | None


class _Built(NamedTuple):
    """Rows, and meta entries (label -> text) that depend on the data they were built from."""

    rows: list[Row]
    notes: Mapping[str, str]


@dataclass(frozen=True)
class _Spec:
    """A dataset: `made_by` is the function whose source readers see as "Code" (run by the
    `command` subcommand), `rows` builds the rows, and `export_step` is the function of this
    module that reshaped an analysis table, when one did."""

    id: str
    title: str
    description: str
    command: str
    made_by: Callable[..., Any]
    rows: Callable[[_Inputs], list[Row] | _Built]
    export_step: Callable[..., Any] | None = None
    notes: Mapping[str, str] = MappingProxyType(
        {}
    )  # further meta entries, label -> text


# --- small helpers ------------------------------------------------------------------------------


def _task_of(group: str) -> str:
    return group.split("[", 1)[0]


def _slug(round: int) -> str:
    return ROUND_NAMES[round].lower().replace(" ", "_")


def _number(value: Any) -> float | None:
    """A finite float, or None (W&B stores NaN as the text "NaN")."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _clean(value: Any) -> Any:
    """The value with every NaN and infinity replaced by None, at any depth."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _flat(row: Mapping[str, Any]) -> Row:
    """A flat row: a list or dict cell becomes JSON text, NaN and infinity become None, and
    a yes/no column (`_BOOL_COLUMNS`) holds a real boolean, never 0 or 1."""
    out: Row = {}
    for key, value in row.items():
        cleaned = _clean(value)
        if key in _BOOL_COLUMNS and cleaned is not None:
            if cleaned not in (0, 1):  # True and False included
                raise ValueError(f"column {key} holds {cleaned!r}, not a yes/no value")
            cleaned = bool(cleaned)
        out[key] = (
            json.dumps(cleaned, allow_nan=False)
            if isinstance(cleaned, (list, dict))
            else cleaned
        )
    return out


def _decorate(
    row: Mapping[str, Any], *, sweep_finished: bool, verdict: str = "verdict"
) -> Row:
    """The row plus the columns the page shows: `task` (the group without its settings),
    `round_name` (and `furthest_round_name` beside a `furthest_round`), and for a row with a
    verdict `sweep_finished` (the snapshot's flag the analysis used) and, when it has no
    claim flag yet, `claim`."""
    out = dict(row)
    if "group" in out and "task" not in out:
        out["task"] = _task_of(out["group"])
    if "round" in out:
        out["round_name"] = None if out["round"] is None else ROUND_NAMES[out["round"]]
    if "furthest_round" in out:
        out["furthest_round_name"] = ROUND_NAMES[out["furthest_round"]]
    claim = "claim" if verdict == "verdict" else verdict.replace("verdict", "claim")
    if verdict in out:
        out["sweep_finished"] = sweep_finished
    if verdict in out and claim not in out:
        out[claim] = is_claim(
            out[verdict],
            evidence=out["evidence"],
            statuses=out["statuses"],
            sweep_finished=sweep_finished,
        )
    return out


# --- datasets computed here ---------------------------------------------------------------------


def _last_value(
    progress: Sequence[tuple[int, str, float | None]], key: str
) -> float | None:
    """The key's last logged non-null value in the sweep-level run's history."""
    found = [(step, v) for step, k, v in progress if k == key and v is not None]
    return max(found)[1] if found else None


def _snapshot_rows(inputs: _Inputs) -> list[Row]:
    """One row: when the snapshot was taken, the two flags behind the provisional banner
    (`provisional` is true unless the sweep finished and the statuses are authoritative),
    `sweep_run_states` (the W&B states of the sweep-level runs behind `sweep_finished`),
    `matches_report` (whether the analysis was checked against the sweep's own report:
    "yes" or "not checked"; a mismatch is never exported), and
    counts over the sweep runs: per round (`runs_<round>`, `arms_<round>`: distinct arms
    with any run there, `groups_<round>`: task groups with any run there, and
    `budget_<round>`: the round's step budget per run; several budgets in one round raise), by status, the task groups, the tuning runs, and
    `duplicate_runs`: runs of a seed that was run again, set aside by `arm_rounds` and in
    no statistic (the run counts here include them). Money is the last
    `spent_usd` the sweep logged, the part of it spent on tuning (`calibration_usd`), and
    their difference; None when the sweep-level history is not in the database."""
    snapshot = inputs.snapshot
    sweep = [r for r in inputs.runs if r.kind == "sweep"]
    status = Counter(r.status for r in sweep)
    spent = _last_value(inputs.progress, cost.SPEND_KEY)
    tuning = _last_value(inputs.progress, cost.CALIBRATION_KEY)
    finished = bool(snapshot["sweep_finished"])
    authoritative = bool(snapshot["statuses_authoritative"])
    row: Row = {
        "group": snapshot["group"],
        "taken_at": snapshot["taken_at"],
        "code_commit": snapshot["code_commit"],
        "code_commit_short": str(snapshot["code_commit"])[:7],
        "sweep_finished": finished,
        "statuses_authoritative": authoritative,
        "provisional": not (finished and authoritative),
        "sweep_run_states": list(snapshot["sweep_run_states"]),
        "matches_report": provenance(inputs.analysis)["Matches the sweep's own report"],
        "runs_sweep": len(sweep),
        "runs_tuning": sum(r.kind == "tuning" for r in inputs.runs),
        "runs_ok": status["ok"],
        "runs_not_ok": status["not_ok"],
        "runs_running": status["running"],
        "task_groups": len({r.group_label for r in sweep}),
        "duplicate_runs": sum(r["duplicate_runs"] for r in inputs.tables["arm_rounds"]),
    }
    for round in sorted(ROUND_NAMES):
        at_round = [r for r in sweep if r.round == round]
        row[f"runs_{_slug(round)}"] = len(at_round)
        row[f"arms_{_slug(round)}"] = len({r.arm_label for r in at_round})
        row[f"groups_{_slug(round)}"] = len({r.group_label for r in at_round})
        budgets = {r.step_budget for r in at_round}
        if len(budgets) > 1:
            raise ValueError(
                f"{ROUND_NAMES[round]} has several step budgets: {budgets}"
            )
        row[f"budget_{_slug(round)}"] = next(iter(budgets), None)
    row["spent_usd"] = spent
    row["tuning_usd"] = tuning
    row["sweep_spend_usd"] = None if spent is None or tuning is None else spent - tuning
    return [row]


def _run_rows(inputs: _Inputs) -> list[Row]:
    """One row per sweep run and per tuning run (`kind`), as stored at ingest, without the
    raw config and summary JSON. `wandb_url` is the run's W&B page when the project is known.
    `ppo_*` are the run's last logged PPO statistics (`ppo/*` in the W&B summary), None when
    missing or not a finite number. The columns computed here, from the eval curve and the
    stored values, are documented in the meta entry "Columns the export adds"."""
    rows: list[Row] = []
    for r in inputs.runs:
        summary = json.loads(r.summary_json)
        first = inputs.derived.first_reward.get(r.wandb_id)
        uniform_wall_s, uniform_wall_n = None, None
        if r.kind == "sweep" and r.group_label is not None and r.round is not None:
            uniform_wall_s, uniform_wall_n = _median(
                inputs.derived.uniform_wall.get((r.group_label, r.round), [])
            )
        url = (
            None
            if inputs.wandb_project is None
            else f"{WANDB_APP_URL}/{inputs.wandb_project}/runs/{quote(r.wandb_id, safe='')}"
        )
        rows.append(
            {
                "wandb_id": r.wandb_id,
                "wandb_url": url,
                "kind": r.kind,
                "task": r.task,
                "group": r.group_label,
                "config": r.config_label,
                "arm": r.arm_label,
                "method": r.method,
                "score": r.score,
                "round": r.round,
                "round_name": None if r.round is None else ROUND_NAMES[r.round],
                "step_budget": r.step_budget,
                "seed": r.seed,
                "base_seed": r.base_seed,
                "attempt": r.attempt,
                "status": r.status,
                "status_source": r.status_source,
                "error": r.error,
                "auc": r.auc,
                "final_success": r.final_success,
                "reached": reached_of(r, summary_values(r)),
                "steps_to_first": steps_to_first_of(r, summary_values(r)),
                "env_steps_total": r.env_steps_total,
                "env_steps_train": r.env_steps_train,
                "env_steps_walk": r.env_steps_walk,
                "env_steps_screen": r.env_steps_screen,
                "env_steps_scout": r.env_steps_scout,
                "wall_s": r.wall_s,
                "steps_per_s": r.steps_per_s,
                **{f"ppo_{k}": _number(summary.get(f"ppo/{k}")) for k in _PPO_HEALTH},
                "first_reward_applicable": None if first is None else first.applicable,
                "reward_at_start": None if first is None else first.at_start,
                "first_reward_after_start": None
                if first is None
                else first.after_start,
                "env_steps_per_s": derived.env_steps_per_s(r),
                "side_model": derived.side_model(r),
                "auc_equal_wall": inputs.derived.auc_equal_wall.get(r.wandb_id),
                "uniform_wall_s": uniform_wall_s,
                "uniform_wall_s_seeds": uniform_wall_n,
                "created_at": r.created_at,
            }
        )
    return rows


@cache
def _boot_indices(n: int) -> np.ndarray:
    """The seed-0 resamples `stats.bootstrap_ci` draws for a sample of n: one row of n
    indices per resample, drawn one resample at a time as it does."""
    rng = np.random.default_rng(_BOOT_SEED)
    return np.stack([rng.integers(n, size=n) for _ in range(_BOOT_RESAMPLES)])


def _iqm_over_seeds(values: np.ndarray) -> np.ndarray:
    """`stats.iqm` over the seeds axis (the second-to-last) of an array of curves."""
    n = values.shape[-2]
    low, high = math.floor(_TRIM * n), math.ceil((1 - _TRIM) * n)
    return np.sort(values, axis=-2)[..., low:high, :].mean(axis=-2)


def _curve_rows(inputs: _Inputs) -> list[Row]:
    """One row per (arm, round) with a stored curve: the learning curve over the arm's ok
    seeds, checkpoint by checkpoint. Runs are aligned by checkpoint number (every sweep run
    evaluates at the same 21 points of its budget). Per checkpoint: `env_steps`, the mean env
    steps charged over the seeds; `iqm_success`, the IQM of eval success over the seeds; and
    with at least two seeds `ci_low`/`ci_high`, the 95% percentile bootstrap of that IQM
    (2,000 resamples of the seeds, seed 0: the same resamples as `stats.bootstrap_ci`).
    The four are aligned JSON lists, rounded to 6 decimals (env steps to 1). `n_seeds` is the
    number of ok runs with a curve (one per seed: a duplicate run that `arm_rounds` set
    aside is left out); only the checkpoints every one of them has are used, and
    `n_points_dropped` counts the later ones left out."""
    # One run per seed, as in every statistic: `arm_rounds` set the duplicates aside.
    counted = {i for row in inputs.tables["arm_rounds"] for i in row["wandb_ids"]}
    cells: dict[tuple[str, int], list[RunRecord]] = {}
    for r in inputs.runs:
        if r.kind != "sweep" or r.status != "ok" or not inputs.curves.get(r.wandb_id):
            continue
        if r.wandb_id not in counted:
            continue
        if r.arm_label is None or r.round is None or r.group_label is None:
            raise ValueError(f"sweep run {r.wandb_id} has no labels or round")
        cells.setdefault((r.arm_label, r.round), []).append(r)
    rows: list[Row] = []
    for (arm, round), runs in sorted(cells.items()):
        series = [inputs.curves[r.wandb_id] for r in runs]
        n_points = min(len(s) for s in series)
        steps = np.asarray([[p[0] for p in s[:n_points]] for s in series], dtype=float)
        success = np.asarray(
            [[p[1] for p in s[:n_points]] for s in series], dtype=float
        )
        ci_low = ci_high = None
        if len(runs) >= 2:
            boots = _iqm_over_seeds(success[_boot_indices(len(runs))])
            low, high = np.quantile(
                boots, [_BOOT_ALPHA / 2, 1 - _BOOT_ALPHA / 2], axis=0
            )
            ci_low = np.round(low, _CURVE_DECIMALS).tolist()
            ci_high = np.round(high, _CURVE_DECIMALS).tolist()
        first = runs[0]
        rows.append(
            {
                "group": first.group_label,
                "task": first.task,
                "arm": arm,
                "config": first.config_label,
                "method": first.method,
                "score": first.score,
                "round": round,
                "round_name": ROUND_NAMES[round],
                "n_seeds": len(runs),
                "n_points": n_points,
                "n_points_dropped": max(len(s) for s in series) - n_points,
                "env_steps": np.round(steps.mean(axis=0), 1).tolist(),
                "iqm_success": np.round(
                    _iqm_over_seeds(success), _CURVE_DECIMALS
                ).tolist(),
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
        )
    return rows


# --- series from the stored histories -----------------------------------------------------------

# One dataset per key family, always: a key's file is decided by its name (`key_family`),
# never by how much data there is, and no key is ever left out for size. Each entry is
# (family, patterns, what the description calls the family); a pattern is a key or
# `prefix/*`. `train_curves_<family>` holds per-arm series, `run_curves_<family>` per-run.
_TRAIN_FAMILIES: Final = (
    ("ic", ("ic/*", "train/*"), "start-state and curriculum-return"),
    ("method", ("method/*", "method_update/*"), "method-counter"),
    ("ppo", ("ppo/*",), "PPO-statistic"),
    ("budget", SHARE_KEYS, "env-step-share"),
)
# A run's key that no family names goes to `other`, so every numeric key has a file. The
# env-step shares are not a run's own keys (`with_shares` derives them for `train_curves`).
_RUN_OTHER: Final = "other"
_RUN_FAMILIES: Final = (
    ("eval", ("eval/*",), "evaluation"),
    ("ic", ("ic/*", "train/*"), "start-state and curriculum-return"),
    ("method", ("method/*", "method_update/*"), "method-counter"),
    ("ppo", ("ppo/*",), "PPO-statistic"),
    ("budget", ("env_steps/*",), "env-step-count"),
    ("cost", ("perf/*", "side/*", "_runtime", "_timestamp"), "speed and wall-clock"),
    (_RUN_OTHER, (), "remaining (`step`, `_step`, `first_reward_step`, any other)"),
)
_CURVE_RULE: Final = (
    f"on {GRID_POINTS} points evenly spaced from 0 to the step budget, each the last "
    "value logged at or before the point (null before the first log; no interpolation, "
    "no smoothing)"
)
_GRID_TEXT: Final = (
    f"`value` is a list of {GRID_POINTS} points. Point i (from 0) is at "
    f"`i * step_budget // {GRID_POINTS - 1}` env steps charged, evenly spaced from 0 to "
    "the step budget; the budget is the `step_budget` of the row's {join}. Env steps are "
    "a history row's `env_steps/total`, or its `step` when the row has no total. A point "
    "is the last value the key was logged with at or before it, and null before the key's "
    "first log: nothing is interpolated or smoothed. A value logged as NaN or infinity is "
    "a log, so the point is null until the next one. Training stops with the first update "
    "that reaches the budget, so the last update can end just past it: the rows of the "
    "first step past the budget are counted at the budget when that step is no longer than "
    "the longest step before it, and no other row past the budget is placed. Values are "
    f"rounded to {VALUE_DIGITS} significant digits, or to the whole number when that keeps "
    "more."
)


def _train_family(key: str) -> str | None:
    return key_family(
        key, [(family, patterns) for family, patterns, _ in _TRAIN_FAMILIES]
    )


def _run_family(key: str) -> str | None:
    """The run file a key goes to; None only for the derived env-step shares."""
    if key in SHARE_KEYS:
        return None
    families = [(family, patterns) for family, patterns, _ in _RUN_FAMILIES]
    return key_family(key, families) or _RUN_OTHER


def _list_cell(values: Sequence[float | int | None]) -> str:
    """A list as the JSON text of a dataset cell, without spaces: these cells are most of
    the series files."""
    return json.dumps(values, separators=(",", ":"), allow_nan=False)


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _curve_notes(
    *,
    join: str,
    left_out: str,
    keys: Sequence[str],
    in_family: Callable[[str], bool],
    used: Sequence[RunSeries],
) -> dict[str, str]:
    """The meta entries of a series dataset: how to read a row, what is in the file and, in
    words, what is not. `in_family` says whether a key belongs to this file."""
    not_numeric = Counter(
        key for series in used for key in series.not_numeric if in_family(key)
    )
    unplaced = sum(series.rows_unplaced for series in used)
    past = sum(series.rows_past_budget for series in used)
    return {
        "Grid": _GRID_TEXT.format(join=join),
        "Runs left out": left_out,
        "Keys": ", ".join(keys) if keys else "none",
        "Keys left out as not numbers": (
            ", ".join(
                f"{key} ({_plural(n, 'run')})" for key, n in sorted(not_numeric.items())
            )
            or "none"
        ),
        "History rows not placed": (
            f"{_plural(unplaced, 'row')} without env steps and {_plural(past, 'row')} "
            "past the budget, over the runs used. A row with neither `env_steps/total` "
            "nor `step` has no place on the grid; a row past the budget that is not the "
            "run's last update is not counted at the budget."
        ),
    }


def _train_curve_rows(inputs: _Inputs, *, family: str) -> _Built:
    """One row per (arm, round, key) for the keys of one family (`_TRAIN_FAMILIES`): a
    training series of the arm-round's ok runs, on the grid of the round's step budget
    (`history_curves`). The families together hold `train/curriculum_return`, every `ic/`,
    `ppo/` and `method/` key, and `env_steps/train_share`, `walk_share`, `scout_share` and
    `screen_share` (the part over `env_steps/total` of the same history row). `eval/` is
    in `curves`; `perf/` and `side/` are in `run_curves_cost`.

    Each run is put on the grid first (`run_series`: the last value logged at or before a
    point, null before the first log, no interpolation, no smoothing). `value` is then,
    point by point, `stats.iqm` over the runs that have a value there, null where none has,
    and `n` is how many runs that was, point by point. `n_seeds` is the number of ok runs of
    the arm-round that logged the key (one per seed: a duplicate run that `arm_rounds` set
    aside is left out, and so is a run with no stored history, which the meta counts). A
    key with no number at any point has no row.

    A row carries `arm` and `round` and nothing else about the arm: the rest, the step
    budget of the grid included, is on the `arm_rounds` row of the same arm and round."""
    counted = {i for row in inputs.tables["arm_rounds"] for i in row["wandb_ids"]}
    cells: dict[tuple[str, int], list[RunRecord]] = {}
    n_ok = 0
    for r in inputs.runs:
        if r.kind != "sweep" or r.status != "ok" or r.wandb_id not in counted:
            continue
        if r.arm_label is None or r.round is None:
            raise ValueError(f"sweep run {r.wandb_id} has no label or round")
        n_ok += 1
        if r.wandb_id in inputs.series:
            cells.setdefault((r.arm_label, r.round), []).append(r)
    rows: list[Row] = []
    for (arm, round), runs in sorted(cells.items()):
        if len({r.step_budget for r in runs}) != 1:
            raise ValueError(f"arm {arm} has several step budgets at round {round}")
        series = [inputs.series[r.wandb_id].values for r in runs]
        keys = {k for s in series for k in s if _train_family(k) == family}
        for key in sorted(keys):
            stacked = np.stack([s[key] for s in series if key in s])
            value = iqm_per_point(stacked)
            if np.isnan(value).all():
                continue
            rows.append(
                {
                    "arm": arm,
                    "round": round,
                    "key": key,
                    "n_seeds": len(stacked),
                    "value": _list_cell(round_values(value)),
                    "n": _list_cell(count_per_point(stacked)),
                }
            )
    used = [inputs.series[r.wandb_id] for runs in cells.values() for r in runs]
    notes = _curve_notes(
        join="arm and round in `arm_rounds`",
        left_out=(
            f"{n_ok - len(used)} of {n_ok} ok runs have no stored history, or one with "
            "no rows, and are in no row; run `sweep-results ingest` to fetch it."
        ),
        keys=sorted({row["key"] for row in rows}),
        in_family=lambda key: _train_family(key) == family,
        used=used,
    )
    return _Built(rows, notes)


def _run_curve_rows(inputs: _Inputs, *, family: str) -> _Built:
    """One row per (final-round sweep run, key) for the keys of one family
    (`_RUN_FAMILIES`): the run's own values on the grid of its step budget (`run_series`:
    the last value logged at or before a point, null before the first log, no
    interpolation, no smoothing). Every numeric key of a run's stored history is in exactly
    one family; a key no family names is in `other`. A key with no number at any point has
    no row.

    Runs of every status are in it. `status` is the run's (ok, not_ok or running), and
    `duplicate` is true for a run `arm_rounds` set aside because its seed was run again: it
    is in no statistic. A run with no stored history is left out and the meta counts it.

    A row carries `wandb_id` and nothing else about the run: the rest, the step budget of
    the grid included, is on the `runs` row with the same `wandb_id`."""
    final = [r for r in inputs.runs if r.kind == "sweep" and r.round == FINAL_ROUND]
    used = [r for r in final if r.wandb_id in inputs.series]
    set_aside = {
        i for row in inputs.tables["arm_rounds"] for i in row["duplicate_wandb_ids"]
    }
    rows: list[Row] = []
    for r in sorted(used, key=lambda r: (r.arm_label or "", r.seed or 0, r.wandb_id)):
        values = inputs.series[r.wandb_id].values
        for key in sorted(k for k in values if _run_family(k) == family):
            if np.isnan(values[key]).all():
                continue
            rows.append(
                {
                    "wandb_id": r.wandb_id,
                    "key": key,
                    "status": r.status,
                    "duplicate": r.wandb_id in set_aside,
                    "value": _list_cell(round_values(values[key])),
                }
            )
    notes = _curve_notes(
        join="`wandb_id` in `runs`",
        left_out=(
            f"{len(final) - len(used)} of {len(final)} final-round runs have no stored "
            "history, or one with no rows, and are in no row; run `sweep-results ingest` "
            "to fetch it."
        ),
        keys=sorted({row["key"] for row in rows}),
        in_family=lambda key: _run_family(key) == family,
        used=[inputs.series[r.wandb_id] for r in used],
    )
    return _Built(rows, notes)


def _glossary_rows(inputs: _Inputs) -> list[Row]:
    """One row per glossary entry the page shows (`on_page`), in file order: `key` is
    ``<kind>:<name>``; the text is the entry's own (`glossary.toml`), the same words the
    report uses.

    `family` and `points` are what the "What was tested" tables show for a method, score or
    task, and None for every other kind. `family` is the group the row is listed under.
    `points` is a JSON-encoded list of 2 or 3 strings, each ``"<Label>: <text>"``; it is
    JSON text because a dataset cell cannot hold a list."""
    return [
        {
            "key": entry.key,
            "kind": entry.kind,
            "name": entry.name,
            "title": entry.title,
            "short": entry.short,
            "explain": entry.explain,
            "tests_for": entry.tests_for,
            "source": entry.source,
            "family": entry.family,
            "points": None if entry.points is None else json.dumps(list(entry.points)),
        }
        for entry in inputs.glossary.entries.values()
        if entry.on_page
    ]


# --- analysis tables, reshaped ------------------------------------------------------------------


def _table_rows(inputs: _Inputs, *, name: str, verdict: str = "verdict") -> list[Row]:
    """An analysis table as written, plus `task`, `round_name` and the claim flag."""
    finished = bool(inputs.analysis["sweep_finished"])
    return [
        _decorate(row, sweep_finished=finished, verdict=verdict)
        for row in inputs.tables[name]
    ]


def _board_rows(inputs: _Inputs, *, round: int) -> list[Row]:
    """One round's leaderboard as written, plus `task`, `round_name`, `claim`, and from the
    arm's `arm_rounds` row of that round what the task view prints beside the plot:
    `iqm_final_success`, `reached_share` and `zero_final_share` (over all of the arm's ok
    seeds, `seeds_ok`, not only the k compared) and `seeds_not_ok`."""
    arms = {
        (r["arm"], r["round"]): r
        for r in inputs.tables["arm_rounds"]
        if r["round"] == round
    }
    finished = bool(inputs.analysis["sweep_finished"])
    rows: list[Row] = []
    for row in inputs.tables[f"leaderboard_r{round}"]:
        arm = arms[row["arm"], round]
        rows.append(
            {
                **_decorate(row, sweep_finished=finished),
                "iqm_final_success": arm["iqm_final_success"],
                "reached_share": arm["reached_share"],
                "zero_final_share": arm["zero_final_share"],
                "seeds_not_ok": arm["seeds_not_ok"],
            }
        )
    return rows


# Median columns of `arm_rounds` read from a run's W&B summary: column -> summary key.
_END_SUMMARY: Final[Mapping[str, str]] = MappingProxyType(
    {
        "end_ic_success": "ic/success",
        "end_ic_never_succeeded_share": "ic/never_succeeded_share",
        "end_ic_sampling_entropy": "ic/sampling_entropy",
        "end_curriculum_return": "train/curriculum_return",
        "end_ppo_explained_var": "ppo/explained_var",
        "end_ppo_approx_kl": "ppo/approx_kl",
        "first_reward_step": "first_reward_step",
        "side_ms_per_update": "side/wall_ms_per_update",
    }
)
# Median columns read from the stored run record: column -> `RunRecord` field.
_END_RECORD: Final = ("wall_s", "steps_per_s")
# Median columns computed per run by `results.derived`: column -> function of the run.
_DERIVED_MEDIANS: Final[Mapping[str, Callable[[RunRecord], float | None]]] = (
    MappingProxyType(
        {
            "steps_to_first": lambda r: steps_to_first_of(r, summary_values(r)),
            "env_steps_per_s": derived.env_steps_per_s,
            "effective_pool_share": derived.effective_pool_share,
            "turnover": derived.turnover,
            "fallback_share": derived.fallback_share,
            "update_completion": derived.update_completion,
            "transfer_gap": derived.transfer_gap,
        }
    )
)
# Share columns: the share of the ok seeds for which a yes/no of the run is yes.
_DERIVED_SHARES: Final[Mapping[str, Callable[[RunRecord], bool | None]]] = (
    MappingProxyType(
        {
            "never_replaced_share": derived.never_replaced,
            "kl_stopped_share": derived.kl_stopped,
            "inert_share": derived.inert,
        }
    )
)
_UNIFORM: Final = "uniform"

_ARM_ROUND_COLUMNS_TEXT: Final = (
    "Unless a line says otherwise, each of these is the median over the arm-round's ok "
    "seeds (one run per seed, as in every statistic) of one number per run, taken from "
    "the run's W&B summary: the last value the run logged. A seed whose value is missing "
    "or not a finite number is left out, and `<column>_seeds` is the number of seeds the "
    "median was taken over; the column is null when that is 0. A `_share` column is the "
    "share of the seeds with a known yes or no for which it is yes, and its `_seeds` the "
    "number of those seeds.\n"
    "`step_budget`: the env-step budget of the round, the same for every run of the "
    "arm-round. No `_seeds` column.\n"
    "`end_ic_success`: `ic/success`, the success share over the start states the "
    "curriculum used, at the end of training.\n"
    "`end_ic_never_succeeded_share`: `ic/never_succeeded_share` at the end.\n"
    "`end_ic_sampling_entropy`: `ic/sampling_entropy` at the end. Runs since task 20 of "
    "the audit fixes log neither key, so both columns are null for them.\n"
    "`end_curriculum_return`: `train/curriculum_return` at the end.\n"
    "`end_ppo_explained_var`, `end_ppo_approx_kl`: `ppo/explained_var` and "
    "`ppo/approx_kl` of the last PPO update.\n"
    "`first_reward_step`: the summary's `first_reward_step`, the env steps charged when "
    "a training (curriculum) episode first got a reward. A seed whose training never got "
    "a reward logs NaN and is left out of the median, so `first_reward_step_seeds` is "
    "the number of seeds that did get one.\n"
    "`steps_to_first`: env steps charged when an evaluation first succeeded, in the "
    "run's own summary: `steps_to_first_success` for current runs (the evaluation at step 0 "
    "does not count), `steps_to_first_reward` for the first sweep's (it counts, so it is 0 "
    "wherever an untrained policy is paid). A seed that never got there is left out "
    "(see `reached_share`).\n"
    "`first_reward_applicable`: false on a dense-reward task group "
    "(`sweep.arms.DENSE_TASKS`), where every policy is paid at once; the two columns "
    "below are then null. Null when the arm-round has no ok run, or none whose eval "
    "curve says whether the reward was reached. No `_seeds` column.\n"
    "`first_reward_after_start`: env steps charged at the first evaluation after step 0 "
    "in which any eval episode reached the reward, from the stored eval curve. A seed "
    "that never did is left out of the median: compare `first_reward_after_start_seeds` "
    "with `seeds_ok`.\n"
    "`reward_at_start_share`: the share of seeds whose evaluation at step 0, before any "
    "training, already reached the reward.\n"
    "`overhead_share`: (walk + scout + screen env steps) / total env steps charged; a "
    "seed needs all four counts.\n"
    "`wall_s`: the run's wall-clock seconds.\n"
    "`steps_per_s`: `perf/steps_per_s`, of the last update only.\n"
    "`env_steps_per_s`: whole-run throughput, total env steps charged / `wall_s`. It "
    "includes the run's start-up time, so it must not be compared across rounds.\n"
    "`side_ms_per_update`: `side/wall_ms_per_update`, the side model's wall time per "
    "update; null for an arm that does not log it.\n"
    "`uniform_wall_s`: the median `wall_s` of the ok runs of `uniform` in the same task "
    "group and round; null when it has none with a wall time.\n"
    "`uniform_wall_s_seeds`: how many uniform runs that median is over. At 1 the "
    "reference is a single run, and `wall_vs_uniform`, `auc_equal_wall` and "
    "`uniform_wall_s` of the row rest on it alone.\n"
    "`wall_vs_uniform`: the arm-round's median `wall_s` / `uniform_wall_s`. No `_seeds` "
    'column. Wall time on a shared GPU is noisy; see "Wall-time spread of uniform" '
    "for how far identical uniform runs differ in this export.\n"
    "`side_model`: the side model the arm trains beside the policy, or null. The side "
    "models are the scores built on `scores.side_models._SideModel`: rnd, "
    "success_classifier and step_distance (which `visited_count` trains when its count "
    "rule is `embedding`). No `_seeds` column.\n"
    "`side_premium`: for an arm with a side model (rnd, success_classifier or "
    "step_distance), its median `wall_s` divided by the median `wall_s` of the ok runs, "
    "in the same task group and round, of the arms of the same method that have no side "
    "model. Null for an arm without a side model and where no such arm ran. No `_seeds` "
    "column.\n"
    "`effective_pool_share`: the final `method/effective_pool_share` where a run logged "
    "it (since task 20 of the audit fixes), else exp((H - Hb(p_task)) / (1 - p_task)) / "
    "`method/buffer_size`, with H the final `ic/sampling_entropy` and Hb the binary "
    "entropy: the share of the pool the draws effectively fall on. Only for buffer_scored, visited_count, "
    "own_success and phased; null for the other methods, which draw their pool uniformly, "
    "so that it would be 1 by construction. For own_success in frontier order the "
    "draw is over the candidates (one state per stored trajectory) while "
    "`method/buffer_size` counts every stored state, so the share reads low: it is at "
    "most trajectories / stored states even when the draw is even.\n"
    "`turnover`: `method/replaced_total` / `method/buffer_size`, how many times over the "
    "pool was replaced; null for a method that does not count replacements.\n"
    "`never_replaced_share`: the share of seeds with `method/replaced_total` = 0.\n"
    "`fallback_share`: `method/fallback_total` / `method/replaced_total`; a seed with no "
    "replacement is left out.\n"
    "`update_completion`: `ppo/n_minibatches` of the last update / "
    "(epochs x (num_envs x rollout_len // minibatch_size)), from the run's config.\n"
    "`kl_stopped_share`: the share of seeds whose last PPO update stopped early on the "
    "KL limit (`ppo/kl_stopped`).\n"
    "`transfer_gap`: `ic/success` at the end minus the final eval success.\n"
    "`inert_share`: the share of seeds in which the method never did its own thing: "
    "own_success with no stored trajectory, phased that never switched. Null for other "
    "methods.\n"
    "`auc_equal_wall`: the IQM (not the median) over the ok seeds of each run's AUC over "
    "equal wall-clock time, beside `iqm_auc`, the AUC over env steps. Per run it is "
    "(1 / T) x the integral of eval success over time from 0 to T, with T = "
    "`uniform_wall_s`; an evaluation at env step s is placed at s x `wall_s` / "
    "`step_budget`, success is linear between evaluations, a run that ends before T "
    "holds its final success until T, and a slower run is cut off at T. It is an "
    "approximation: it assumes a constant cost per step, so it ignores the fixed "
    "start-up cost of a run (about 15 s in this sweep). The exact version needs the time "
    "each evaluation was logged at, `_runtime` in the stored histories "
    "(`wallclock.auc_equal_wall_exact`), and is not exported yet."
)
_RUN_COLUMNS_TEXT: Final = (
    "Beside what was stored at ingest, per sweep run (null for a tuning run):\n"
    "`first_reward_applicable`: false on a dense-reward task group "
    "(`sweep.arms.DENSE_TASKS`); the two columns below are then null. Null, with both, "
    "when no evaluation of the run logged whether the reward was reached.\n"
    "`reward_at_start`: the evaluation at step 0, before any training, already reached "
    "the reward; null when the eval curve does not say.\n"
    "`first_reward_after_start`: env steps charged at the first evaluation after step 0 "
    "in which any eval episode reached the reward; null when none did. "
    "`reached` and `steps_to_first` are what the run's summary stored: for the first "
    "sweep's runs they count the evaluation at step 0, for current runs they do not.\n"
    "`env_steps_per_s`: total env steps charged / `wall_s`.\n"
    "`side_model`: rnd, success_classifier or step_distance when the run trains one, "
    "else null.\n"
    "`auc_equal_wall`: for an ok run, its AUC over equal wall-clock time against the "
    "median wall time of `uniform`'s ok runs in the same task group and round; an "
    "approximation that assumes a constant cost per step (see `arm_rounds`). Null "
    "without such a uniform run, a wall time or two evaluations.\n"
    "`uniform_wall_s`: that median wall time of `uniform`, the time the run is scored "
    "over.\n"
    "`uniform_wall_s_seeds`: how many uniform runs it is the median of. At 1 the "
    "reference is a single run."
)
_PRUNING_COLUMNS_TEXT: Final = (
    "Round 1 ranks arms by `sweep.stats.rung0_key`: IQM AUC, then the share of runs "
    "that reached the reward, then the median steps to the first reward, then the share "
    "of start states that ever succeeded. The first two tie-breakers count the "
    "evaluation at step 0, where an untrained policy is already paid on some tasks. "
    "Over the arms with an ok seed at Round 1 (all their ok seeds):\n"
    "`r0_arms`: how many there are.\n"
    "`r0_auc_tied_arms`: how many share their IQM AUC with another arm, so that the "
    "tie-breakers ordered them.\n"
    "`r0_tied_reward_at_start_share`: over the ok runs of those tied arms whose eval "
    "curve says, the share with reward already at step 0. Null without tied arms.\n"
    "`r0_tied_distinct_tiebreaks`: how many different tie-break keys the tied arms "
    "have, as stored: (share reached, median steps to first reward), and the share of "
    "start states that ever succeeded when every arm of the group reports one (the "
    "scheduler drops it otherwise, as `rung0_group_keys` does). 1 means the tie-breakers "
    "told none of the tied arms apart.\n"
    "`r0_tiebreak`: `not needed` (no AUC tie); `uninformative` (the tied arms all have "
    "the same key, so their order came from the label alone); `misleading` (the keys "
    "differ, but more than half of the tied arms' runs had reward at step 0, so the "
    "order came from a signal an untrained policy already produces); or `informative` "
    "(the keys differ and at most half of those runs had reward at step 0)."
)


def _overhead_share(run: RunRecord) -> float | None:
    """(walk + scout + screen) / total env steps of one run; None unless all four are known."""
    parts = (run.env_steps_walk, run.env_steps_scout, run.env_steps_screen)
    total = run.env_steps_total
    if total is None or total <= 0 or any(p is None for p in parts):
        return None
    return sum(p for p in parts if p is not None) / total


def _median(values: Sequence[float | None]) -> tuple[float | None, int]:
    """(median of the finite values, how many there were); (None, 0) without any."""
    finite = [v for v in values if v is not None and math.isfinite(v)]
    return (float(np.median(finite)) if finite else None), len(finite)


def _share(flags: Sequence[bool | None]) -> tuple[float | None, int]:
    """(share of the known flags that are true, how many are known); (None, 0) without any."""
    known = [flag for flag in flags if flag is not None]
    return (sum(known) / len(known) if known else None), len(known)


def _derive(
    tables: Mapping[str, list[Row]],
    runs: Sequence[RunRecord],
    points: Mapping[str, list[tuple[int, float, float | None]]],
) -> _Derived:
    """What several datasets need of the runs: each arm-round's ok runs (the ok runs among
    its `wandb_ids`, one per seed), uniform's wall times per task group and round, and per
    sweep run its first reward (`derived.first_reward`) and, for an ok run with a wall
    time, two evaluations and a uniform run to compare with, its approximate
    equal-wall-clock AUC (`wallclock.auc_equal_wall`)."""
    by_id = {r.wandb_id: r for r in runs}
    ok_runs = {
        (row["arm"], row["round"]): [
            by_id[i] for i in row["wandb_ids"] if by_id[i].status == "ok"
        ]
        for row in tables["arm_rounds"]
    }
    uniform_wall: dict[tuple[str, int], list[float]] = {}
    for row in tables["arm_rounds"]:
        if row["method"] == _UNIFORM:
            uniform_wall.setdefault((row["group"], row["round"]), []).extend(
                r.wall_s for r in ok_runs[row["arm"], row["round"]] if r.wall_s
            )
    first: dict[str, derived.FirstReward] = {}
    equal_wall: dict[str, float] = {}
    for r in runs:
        if r.kind != "sweep" or r.group_label is None or r.round is None:
            continue
        curve = points.get(r.wandb_id, [])
        first[r.wandb_id] = derived.first_reward(
            [(steps, reached) for steps, _, reached in curve],
            dense=derived.is_dense(r.group_label),
        )
        horizon_s, _ = _median(uniform_wall.get((r.group_label, r.round), []))
        if (
            r.status != "ok"
            or horizon_s is None
            or not r.wall_s
            or not r.step_budget
            or len(curve) < 2
        ):
            continue
        equal_wall[r.wandb_id] = wallclock.auc_equal_wall(
            [steps for steps, _, _ in curve],
            [success for _, success, _ in curve],
            step_budget=r.step_budget,
            wall_s=r.wall_s,
            horizon_s=horizon_s,
        )
    return _Derived(ok_runs, uniform_wall, first, equal_wall)


def _end_columns(
    ok_runs: Sequence[RunRecord],
    found: _Derived,
    *,
    uniform_wall_s: float | None,
    uniform_wall_n: int,
    plain_wall_s: float | None,
) -> Row:
    """The columns `_arm_round_rows` adds from an arm-round's ok runs (documented in the
    meta entry "Columns the export adds"): medians, each with `<column>_seeds`; shares of
    the seeds; the first reward with the step-0 evaluation set apart; the IQM of the
    equal-wall-clock AUC; and the wall time against uniform (`uniform_wall_s`: its median
    in the same group and round, over `uniform_wall_n` runs) and against the same method
    without a side model
    (`plain_wall_s`: the median over those arms' ok runs, None when there are none)."""
    summaries = [json.loads(r.summary_json) for r in ok_runs]
    per_run: dict[str, list[float | None]] = {
        column: [_number(s.get(key)) for s in summaries]
        for column, key in _END_SUMMARY.items()
    }
    per_run["overhead_share"] = [_overhead_share(r) for r in ok_runs]
    for field in _END_RECORD:
        per_run[field] = [getattr(r, field) for r in ok_runs]
    for column, value_of in _DERIVED_MEDIANS.items():
        per_run[column] = [value_of(r) for r in ok_runs]
    firsts = [found.first_reward[r.wandb_id] for r in ok_runs]
    per_run["first_reward_after_start"] = [f.after_start for f in firsts]
    out: Row = {}
    for column, values in per_run.items():
        out[column], out[f"{column}_seeds"] = _median(values)
    flags: dict[str, list[bool | None]] = {
        column: [flag_of(r) for r in ok_runs]
        for column, flag_of in _DERIVED_SHARES.items()
    }
    flags["reward_at_start_share"] = [f.at_start for f in firsts]
    for column, values in flags.items():
        out[column], out[f"{column}_seeds"] = _share(values)
    applicable = {f.applicable for f in firsts} - {None}
    # None without an ok run, and when no run's eval curve says: never a guess.
    out["first_reward_applicable"] = all(applicable) if applicable else None
    equal = [
        found.auc_equal_wall[r.wandb_id]
        for r in ok_runs
        if r.wandb_id in found.auc_equal_wall
    ]
    out["auc_equal_wall"] = iqm(np.asarray(equal)) if equal else None
    out["auc_equal_wall_seeds"] = len(equal)
    wall = out["wall_s"]
    out["uniform_wall_s"] = uniform_wall_s
    out["uniform_wall_s_seeds"] = uniform_wall_n
    out["wall_vs_uniform"] = (
        None if wall is None or not uniform_wall_s else wall / uniform_wall_s
    )
    side = derived.side_model(ok_runs[0]) if ok_runs else None
    out["side_model"] = side
    out["side_premium"] = (
        None
        if side is None or wall is None or not plain_wall_s
        else wall / plain_wall_s
    )
    return out


def _uniform_spread_text(uniform_wall: Mapping[tuple[str, int], list[float]]) -> str:
    """How far uniform's ok runs of one task group and round differ in wall time in this
    export: the coefficient of variation (sample standard deviation over mean), as the
    median over the cells with at least 2 such runs."""
    cvs = [
        float(np.std(walls, ddof=1) / np.mean(walls))
        for walls in uniform_wall.values()
        if len(walls) >= 2
    ]
    single = sum(len(walls) == 1 for walls in uniform_wall.values())
    empty = sum(len(walls) == 0 for walls in uniform_wall.values())
    thin_text = (
        f"{single} cell{' has' if single == 1 else 's have'} a single uniform run with "
        f"a wall time and {empty} cell{' has' if empty == 1 else 's have'} none"
    )
    if not cvs:
        return (
            "No task group and round has 2 ok uniform runs with a wall time "
            f"({thin_text}), so the spread of identical runs cannot be estimated from "
            "this export; read `wall_vs_uniform` with that in mind."
        )
    return (
        "Wall time on a shared GPU is noisy. Among the ok uniform runs of one task group "
        f"and round, wall time has a coefficient of variation of {100 * float(np.median(cvs)):.1f}% "
        f"(sample standard deviation over mean; median over the {len(cvs)} group-round "
        f"cells with at least 2 such runs; {thin_text}, so there `uniform_wall_s` is one "
        "run). A `wall_vs_uniform` or `side_premium` within that distance of 1 is not a "
        "difference. Computed from this export's runs."
    )


def _arm_round_rows(inputs: _Inputs) -> _Built:
    """`arm_rounds` as written, plus `task`, `round_name`, and the arm's row on the
    leaderboard of the same round: `on_leaderboard`, `rank`, `k`, `normalised`,
    `raw_diff_vs_uniform`, `prob_improvement`, `p_bh`, `verdict`, `evidence`, `statuses`,
    `sweep_finished` and `claim` (None, and `claim` false, for an arm that is not on it).

    It also adds `step_budget` and the `_end_columns` of the row's ok runs (the ok runs
    among its `wandb_ids`): what each run logged last, its compute cost and the quantities
    derived from them. They are computed here, from the stored runs and eval curves, and
    the analysis table is left as it is."""
    by_id = {r.wandb_id: r for r in inputs.runs}
    found = inputs.derived
    # The wall times a side model is compared with: per (method, group, round), those of
    # the ok runs of the arms that train none.
    plain_wall: dict[tuple[str, str, int], list[float | None]] = {}
    for row in inputs.tables["arm_rounds"]:
        runs = found.ok_runs[row["arm"], row["round"]]
        if runs and derived.side_model(runs[0]) is None:
            plain_wall.setdefault(
                (row["method"], row["group"], row["round"]), []
            ).extend(r.wall_s for r in runs)
    boards = {
        (row["arm"], round): row
        for round in ROUND_NAMES
        for row in inputs.tables[f"leaderboard_r{round}"]
    }
    joined = (
        "rank",
        "k",
        "normalised",
        "raw_diff_vs_uniform",
        "prob_improvement",
        "p_bh",
        "verdict",
        "evidence",
        "statuses",
    )
    finished = bool(inputs.analysis["sweep_finished"])
    rows: list[Row] = []
    for row in inputs.tables["arm_rounds"]:
        board = boards.get((row["arm"], row["round"]))
        out = _decorate(row, sweep_finished=finished)
        out["on_leaderboard"] = board is not None
        for column in joined:
            out[column] = None if board is None else board[column]
        out["sweep_finished"] = None if board is None else finished
        out["claim"] = board is not None and is_claim(
            board["verdict"],
            evidence=board["evidence"],
            statuses=board["statuses"],
            sweep_finished=finished,
        )
        cell = (row["group"], row["round"])
        out["step_budget"] = by_id[row["wandb_ids"][0]].step_budget
        uniform_wall_s, uniform_wall_n = _median(found.uniform_wall.get(cell, []))
        plain_wall_s, _ = _median(plain_wall.get((row["method"], *cell), []))
        out.update(
            _end_columns(
                found.ok_runs[row["arm"], row["round"]],
                found,
                uniform_wall_s=uniform_wall_s,
                uniform_wall_n=uniform_wall_n,
                plain_wall_s=plain_wall_s,
            )
        )
        rows.append(out)
    return _Built(
        rows, {"Wall-time spread of uniform": _uniform_spread_text(found.uniform_wall)}
    )


_STEP_0_SHARE: Final = 0.5


def _tiebreak_columns(arm_rows: Sequence[Row], found: _Derived) -> Row:
    """Whether Round 1's ranking of one task group leaned on tie-breakers that could not
    tell arms apart (`_PRUNING_COLUMNS_TEXT`). `arm_rows` are the group's `arm_rounds` rows
    at round 0 with an ok seed. The tie-breakers are computed as `sweep.stats.rung0_key`
    does, from what was stored: the share of ok runs that reached the reward, the median
    steps to the first reward (a run that never reached it counting as infinite) and,
    when every arm of the group has one, the mean share of start states that ever
    succeeded."""
    iqms = Counter(row["iqm_auc"] for row in arm_rows)
    tied = [row for row in arm_rows if iqms[row["iqm_auc"]] > 1]
    at_start = [
        found.first_reward[r.wandb_id].at_start
        for row in tied
        for r in found.ok_runs[row["arm"], row["round"]]
    ]
    share, _ = _share(at_start)

    def ever(row: Row) -> list[float]:
        return [v for v in row["ever_succeeded_share_ok"] if v is not None]

    # `rung0_group_keys`: the ever-succeeded share counts only when every arm has one.
    with_ever = all(ever(row) for row in arm_rows)
    keys = {
        (
            sum(row["reached_ok"]) / len(row["reached_ok"]),
            float(
                np.median(
                    [
                        math.inf if steps is None else float(steps)
                        for steps in row["steps_to_first_reward_ok"]
                    ]
                )
            ),
            sum(ever(row)) / len(ever(row)) if with_ever else None,
        )
        for row in tied
    }
    if not tied:
        verdict = "not needed"
    elif len(keys) == 1:
        verdict = "uninformative"
    elif share is not None and share > _STEP_0_SHARE:
        verdict = "misleading"
    else:
        verdict = "informative"
    return {
        "r0_arms": len(arm_rows),
        "r0_auc_tied_arms": len(tied),
        "r0_tied_reward_at_start_share": share,
        "r0_tied_distinct_tiebreaks": len(keys) if tied else None,
        "r0_tiebreak": verdict if arm_rows else None,
    }


def _pruning_rows(inputs: _Inputs) -> list[Row]:
    """`pruning_audit` as written, plus `task` and the `_tiebreak_columns` of the group:
    whether the Round 1 ranking needed its tie-breakers and whether they could tell the
    tied arms apart, given how many runs had reward at the step-0 evaluation."""
    at_r0: dict[str, list[Row]] = {}
    for row in inputs.tables["arm_rounds"]:
        if row["round"] == 0 and row["seeds_ok"] >= 1:
            at_r0.setdefault(row["group"], []).append(row)
    return [
        {**row, **_tiebreak_columns(at_r0.get(row["group"], []), inputs.derived)}
        for row in _table_rows(inputs, name="pruning_audit")
    ]


def _diagnostic_rows(inputs: _Inputs) -> list[Row]:
    """The two diagnostics tables in one, told apart by `kind`; `row_key` names a row
    (kind, group, config and round)."""
    rows: list[Row] = []
    for name in ("diagnostics_trap_vs_twin", "diagnostics_ic"):
        for row in inputs.tables[name]:
            out = _decorate(row, sweep_finished=bool(inputs.analysis["sweep_finished"]))
            out["row_key"] = " | ".join(
                str(out.get(c, "")) for c in ("kind", "group", "config", "round")
            )
            rows.append(out)
    return rows


def _verdict_rows(inputs: _Inputs) -> list[Row]:
    """The hand-written summary, task entries and case studies (`verdicts.toml`), every number
    filled from `time_arms` / `score_pairs` and every check verified (`VerdictStale` stops the
    export); no rows for a sweep the text was not written for."""
    return render_verdicts(
        load_verdicts(),
        inputs.tables["time_arms"],
        inputs.tables["score_pairs"],
        group=str(inputs.snapshot["group"]),
    )


def _cost_rows(inputs: _Inputs) -> list[Row]:
    """The three cost tables in one, told apart by `kind`; `row_key` names a row (kind and
    key, or for a not-ok row its status, source and error)."""
    rows: list[Row] = []
    for name in ("cost_by_method", "cost_by_score", "cost_not_ok"):
        for row in inputs.tables[name]:
            parts = (
                (row["status"], row["status_source"], row["error"] or "no error stored")
                if row["kind"] == "not_ok"
                else (row["key"],)
            )
            rows.append(
                {**row, "row_key": " | ".join(str(p) for p in (row["kind"], *parts))}
            )
    return rows


_BOARD_TEXT: Final = (
    "Arms of each task group ranked by IQM AUC at this round, each compared with the "
    "uniform control."
)

_SPECS: Final[tuple[_Spec, ...]] = (
    _Spec(
        "snapshot",
        "Snapshot of the sweep",
        "When the data was read from W&B, whether the sweep had finished, and run counts.",
        "dashboard",
        _snapshot_rows,
        _snapshot_rows,
    ),
    _Spec(
        "runs",
        "Every run",
        "One row per training run of the sweep and of the tuning that preceded it.",
        "dashboard",
        _run_rows,
        _run_rows,
        notes=MappingProxyType({"Columns the export adds": _RUN_COLUMNS_TEXT}),
    ),
    _Spec(
        "arm_rounds",
        "Arms by round",
        "One row per arm and round: seeds, per-seed values, IQM AUC and its interval, "
        "and over the ok seeds the end-of-training values, the first reward after the "
        "start, quantities derived from the logs, the compute cost against uniform and "
        "the AUC over equal wall-clock time.",
        "analyse",
        analysis.arm_rounds,
        _arm_round_rows,
        _arm_round_rows,
        notes=MappingProxyType({"Columns the export adds": _ARM_ROUND_COLUMNS_TEXT}),
    ),
    *[
        _Spec(
            f"leaderboard_r{round}",
            f"Leaderboard, {ROUND_NAMES[round]}",
            _BOARD_TEXT,
            "analyse",
            analysis.leaderboards,
            partial(_board_rows, round=round),
            _board_rows,
        )
        for round in sorted(ROUND_NAMES)
    ],
    _Spec(
        "overall",
        "Configurations across tasks",
        "Per configuration: verdict counts and the normalised score over task groups.",
        "analyse",
        questions.overall,
        partial(_table_rows, name="overall"),
        _table_rows,
    ),
    _Spec(
        "method_effect",
        "Method effect per task",
        "Per task group and method: the best and the median of its configurations.",
        "analyse",
        questions.method_effect,
        partial(_table_rows, name="method_effect"),
        _table_rows,
    ),
    _Spec(
        "score_effect",
        "Score effect inside each method",
        "Per task group, method and score: the leading arm and how far the score got.",
        "analyse",
        questions.score_effect,
        partial(_table_rows, name="score_effect", verdict="best_verdict"),
        _table_rows,
    ),
    _Spec(
        "contrasts",
        "Contrasts of two arms",
        "Two arms that differ in one thing: score against random or inverted, and settings.",
        "analyse",
        contrasts.contrasts,
        partial(_table_rows, name="contrasts"),
        _table_rows,
    ),
    _Spec(
        "task_variants",
        "Task variants side by side",
        "One configuration across the variants of a task, each with its own uniform.",
        "analyse",
        questions.task_variants,
        partial(_table_rows, name="task_variants"),
        _table_rows,
    ),
    _Spec(
        "diagnostics",
        "Diagnostic tasks",
        "Trap against its escapable twin, and the start-state shares on the maze tasks.",
        "analyse",
        questions.diagnostics,
        _diagnostic_rows,
        _diagnostic_rows,
    ),
    _Spec(
        "dense_check",
        "Dense sanity tasks",
        "Finalists on dense-reward tasks against uniform, with a margin of -0.05 AUC.",
        "analyse",
        questions.dense_check,
        partial(_table_rows, name="dense_check"),
        _table_rows,
    ),
    _Spec(
        "pruning_audit",
        "How good was the pruning",
        "Per task group: rank agreement between rounds, leaders, uniform's spread, and "
        "whether Round 1's tie-breakers could tell tied arms apart.",
        "analyse",
        questions.pruning_audit,
        _pruning_rows,
        _pruning_rows,
        notes=MappingProxyType({"Columns the export adds": _PRUNING_COLUMNS_TEXT}),
    ),
    _Spec(
        "funnel",
        "Arms per round",
        "Per task group: how many arms ran at each round and how many were added later.",
        "analyse",
        questions.funnel,
        partial(_table_rows, name="funnel"),
        _table_rows,
    ),
    _Spec(
        "metric_agreement",
        "AUC against final success",
        "Per task group: whether AUC and final success rank the finalists alike.",
        "analyse",
        questions.metric_agreement,
        partial(_table_rows, name="metric_agreement"),
        _table_rows,
    ),
    _Spec(
        "cost",
        "Cost and failed runs",
        "Worker time, approximate spend and env steps per method and score; runs not ok.",
        "analyse",
        cost.cost,
        _cost_rows,
        _cost_rows,
    ),
    _Spec(
        "time_arms",
        "Time to a trained policy, per arm",
        "Per arm and round: runs trained (success held >= 0.95 to the end) and the median "
        "training time to get there; in the final round, contender, confidence and rank "
        "against plain PPO on the seeds both ran.",
        "analyse",
        training_time.time_arms,
        partial(_table_rows, name="time_arms"),
        _table_rows,
    ),
    _Spec(
        "time_curves",
        "Success against training time",
        "Every evaluation of the final round's plain PPO runs and of each task's 3 leading "
        "arms: env steps, training seconds and success.",
        "analyse",
        training_time.time_curves,
        partial(_table_rows, name="time_curves"),
        _table_rows,
    ),
    _Spec(
        "score_pairs",
        "Does the score matter?",
        "Final round: each arm with a real score against the same arm with its score "
        "inverted or replaced by random, by runs trained and median time to trained.",
        "analyse",
        training_time.score_pairs,
        partial(_table_rows, name="score_pairs"),
        _table_rows,
    ),
    _Spec(
        "method_price",
        "Price per step against plain PPO",
        "Per task, round and method: median training seconds per env step over plain PPO's, "
        "and the share of plain PPO's steps the method must train within to save time.",
        "analyse",
        training_time.method_price,
        partial(_table_rows, name="method_price"),
        _table_rows,
    ),
    _Spec(
        "verdicts",
        "What we conclude, task by task",
        "Hand-written conclusions per task and case studies, with every number filled from "
        "the time tables and every claim checked against them at export.",
        "dashboard",
        render_verdicts,
        _verdict_rows,
        _verdict_rows,
    ),
    _Spec(
        "curves",
        "Learning curves",
        "Per arm and round: IQM eval success at each checkpoint, with a bootstrap band.",
        "dashboard",
        _curve_rows,
        _curve_rows,
    ),
    *[
        _Spec(
            f"train_curves_{family}",
            f"Training series per arm: {words}",
            f"Per arm, round and logged {words} key: the IQM over the ok seeds "
            f"{_CURVE_RULE}, with the seed count at each point.",
            "dashboard",
            _train_curve_rows,
            partial(_train_curve_rows, family=family),
        )
        for family, _, words in _TRAIN_FAMILIES
    ],
    *[
        _Spec(
            f"run_curves_{family}",
            f"Series per final-round run: {words.split(' (')[0]}",
            f"Per final-round run and logged {words} key: the run's own values "
            f"{_CURVE_RULE}.",
            "dashboard",
            _run_curve_rows,
            partial(_run_curve_rows, family=family),
        )
        for family, _, words in _RUN_FAMILIES
    ],
    _Spec(
        "glossary",
        "Glossary",
        "Every task, method, score, setting, metric and label, in the report's words.",
        "dashboard",
        _glossary_rows,
        _glossary_rows,
    ),
)


# Functions a dataset's code calls whose source readers need beside it, by dataset id: shown
# with the export step when the dataset has one, else with its code.
_SERIES_HELPERS: Final = (
    run_series,
    last_update_past,
    with_shares,
    grid,
    round_values,
    key_family,
)
_HELPERS: Final[Mapping[str, tuple[Callable[..., Any], ...]]] = MappingProxyType(
    {
        "arm_rounds": (
            _end_columns,
            _derive,
            _median,
            _share,
            _overhead_share,
            _uniform_spread_text,
            derived.first_reward,
            derived.effective_pool_share,
            derived.update_completion,
            derived.side_model,
            wallclock.auc_equal_wall,
        ),
        "runs": (_derive, derived.first_reward, wallclock.auc_equal_wall),
        "pruning_audit": (_tiebreak_columns, _share),
        **{
            f"train_curves_{family}": (
                _train_family,
                iqm_per_point,
                count_per_point,
                *_SERIES_HELPERS,
            )
            for family, _, _ in _TRAIN_FAMILIES
        },
        **{
            f"run_curves_{family}": (_run_family, *_SERIES_HELPERS)
            for family, _, _ in _RUN_FAMILIES
        },
    }
)


# --- export -------------------------------------------------------------------------------------


def _meta(
    spec: _Spec, analysis: Mapping[str, Any], notes: Mapping[str, str]
) -> list[dict[str, str]]:
    """The meta entries of a dataset; `notes` are those its rows were built with."""
    made = spec.made_by
    reshaped = spec.export_step is not None and spec.export_step is not made
    helpers = _HELPERS.get(spec.id, ())
    meta = [
        {
            "label": "Made by",
            "value": (
                f"uv run sweep-results {spec.command} "
                f"({made.__module__}.{made.__qualname__})"
            ),
        },
        {
            "label": "Code",
            "value": "\n\n".join(
                inspect.getsource(f) for f in (made, *(() if reshaped else helpers))
            ),
            "type": "code",
            "lang": "python",
        },
    ]
    if spec.export_step is not None and reshaped:
        meta.append(
            {
                "label": "Export step",
                # `_decorate` adds the columns in every reshaped table.
                "value": "\n\n".join(
                    inspect.getsource(f)
                    for f in (spec.export_step, *helpers, _decorate)
                ),
                "type": "code",
                "lang": "python",
            }
        )
    meta.extend(
        {"label": label, "value": value}
        for label, value in {**spec.notes, **notes}.items()
    )
    # The analysis the rows come from, which `_load` has tied to the current snapshot.
    words = provenance(analysis)
    words["Statuses"] = _STATUSES_TEXT[bool(analysis["statuses_authoritative"])]
    meta.extend({"label": label, "value": value} for label, value in words.items())
    return meta


def _series(
    conn: sqlite3.Connection, runs: Sequence[RunRecord]
) -> dict[str, RunSeries]:
    """Every sweep run with a stored history on the grid of its budget, shares included.
    A history with no rows is no history: the run is not in the result. One history is
    unpacked at a time: together they are far larger than their series."""
    budgets = {
        r.wandb_id: r.step_budget
        for r in runs
        if r.kind == "sweep" and r.step_budget is not None
    }
    return {
        wandb_id: run_series(with_shares(columns), step_budget=budgets[wandb_id])
        for wandb_id, columns in iter_histories(conn)
        if wandb_id in budgets and any(len(column) for column in columns.values())
    }


def _load(conn: sqlite3.Connection, wandb_project: str | None) -> _Inputs:
    snapshot = read_snapshot(conn)
    if snapshot is None:
        raise ValueError("no snapshot row: run the W&B ingest before the export")
    tables = read_result_tables(conn)
    analysis = questions.require_current(tables, snapshot)
    needed = {"arm_rounds", "funnel", *(f"leaderboard_r{r}" for r in ROUND_NAMES)}
    if not needed <= set(tables):
        raise ValueError(
            f"result tables {sorted(needed - set(tables))} are missing: run the analysis "
            "(`questions.analyse`) before the export"
        )
    runs = [*read_runs(conn, kind="sweep"), *read_runs(conn, kind="tuning")]
    derived_values = _derive(tables, runs, read_curve_points(conn))
    return _Inputs(
        tables=tables,
        snapshot=snapshot,
        analysis=analysis,
        runs=runs,
        progress=read_progress(conn),
        curves=read_curves(conn),
        series=_series(conn, runs),
        derived=derived_values,
        glossary=load_glossary(),
        wandb_project=wandb_project,
    )


def export_datasets(
    conn: sqlite3.Connection, out_dir: Path, *, wandb_project: str | None = None
) -> list[DatasetFile]:
    """Write one ``<id>.json`` per dataset of `DATASET_IDS` into `out_dir` (created when
    missing; existing files are replaced) and return them in that order.

    Each file is ``{"rows": [...], "meta": [...]}``: flat rows (lists and dicts as JSON
    text, NaN and infinity as null), each with a `row_id` unique in its file, and the meta
    entries of the module docstring.
    `wandb_project` is the W&B ``entity/project`` of the runs; with it every run row links
    to its W&B page, ``https://forge.coreweave.com/wandb/<entity>/<project>/runs/<id>``
    (the id percent-encoded).

    Raises ValueError when `wandb_project` is not two plain parts joined by one slash
    (letters, digits, ``_``, ``.`` and ``-``; never ``.`` or ``..``), when the database has
    no snapshot row or no analysis tables (run the ingest and `questions.analyse` first),
    when the tables were computed from another snapshot or disagree with the sweep's own
    report (`questions.require_current`), and when a file would exceed 15 MB.
    """
    if wandb_project is not None and (
        not _WANDB_PROJECT.fullmatch(wandb_project)
        or {".", ".."} & set(wandb_project.split("/"))
    ):
        raise ValueError(
            f"wandb_project must be entity/project, for example "
            f"'some-team/reset-curriculum-sweep'; got {wandb_project!r}"
        )
    inputs = _load(conn, wandb_project)
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[DatasetFile] = []
    for spec in _SPECS:
        # `row_id` names a row for the page's table marks: labels hold `=`, `,` and `/`.
        built = spec.rows(inputs)
        if not isinstance(built, _Built):
            built = _Built(built, {})
        rows = [{"row_id": f"r{i}", **_flat(row)} for i, row in enumerate(built.rows)]
        text = json.dumps(
            {"rows": rows, "meta": _meta(spec, inputs.analysis, built.notes)},
            allow_nan=False,
            ensure_ascii=False,
        )
        size = len(text.encode("utf-8"))
        if size > DATASET_BYTES_MAX:
            raise ValueError(
                f"dataset {spec.id} is {size} bytes; the page type reads at most 15 MB"
            )
        path = out_dir / f"{spec.id}.json"
        path.write_text(text, encoding="utf-8")
        files.append(
            DatasetFile(spec.id, spec.title, spec.description, path, len(rows))
        )
    return files


# --- the store batch ----------------------------------------------------------------------------


def page_text(name: str) -> str:
    """The text of a page file (`PAGE_FILES`) shipped beside this module."""
    if name not in PAGE_FILES:
        raise ValueError(f"unknown page file {name!r}; valid: {', '.join(PAGE_FILES)}")
    return resources.files(_PACKAGE).joinpath(name).read_text(encoding="utf-8")


def _set(collection: str, doc_id: str, data: dict[str, Any]) -> dict[str, Any]:
    """A `set` of one whole document. The size that counts is the document's as stored
    (JSON, with its escapes), not the raw text inside it."""
    size = len(json.dumps(data).encode("utf-8"))
    if size > FILE_BYTES_MAX:
        raise ValueError(
            f"{collection}/{doc_id} is {size} bytes as a stored document; "
            "a store document holds at most 256 KB"
        )
    return {"op": "set", "collection": collection, "doc_id": doc_id, "data": data}


def store_batch(
    datasets: Sequence[DatasetFile],
    asset_urls: Mapping[str, str],
    *,
    updated_at: str,
) -> list[dict[str, Any]]:
    """The writes that publish the dashboard, in order: ``dash/meta``, one
    ``datasets/<id>`` per dataset pointing at its uploaded file, then the page files
    ``files/index.html`` and ``files/app.js``. Each is a `set` of a whole document.

    `asset_urls` maps every dataset id to the address its upload returned (``/_blob/<id>``);
    `updated_at` is the ISO time written to each dataset as its update time.

    Raises ValueError for a dataset without an address, an address that is not an upload's,
    and a document over 256 KB once serialised as JSON (the store's limit for one document).
    """
    writes = [_set("dash", "meta", {"title": PAGE_TITLE})]
    for dataset in datasets:
        url = asset_urls.get(dataset.id)
        if url is None:
            raise ValueError(f"no uploaded file address for dataset {dataset.id!r}")
        if not url.startswith(_BLOB_PREFIX):
            raise ValueError(
                f"dataset {dataset.id!r}: {url!r} is not an upload's address "
                f"(it must start with {_BLOB_PREFIX})"
            )
        writes.append(
            _set(
                "datasets",
                dataset.id,
                {
                    "title": dataset.title,
                    "description": dataset.description,
                    "source": {
                        "kind": "file",
                        "url": url,
                        "name": dataset.path.name,
                        "format": "json",
                    },
                    "updated": {"at": updated_at, "by": UPDATED_BY},
                    "fixed": True,
                },
            )
        )
    for name in PAGE_FILES:
        writes.append(_set("files", name, {"text": page_text(name)}))
    return writes
