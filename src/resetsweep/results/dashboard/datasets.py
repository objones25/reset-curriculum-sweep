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
  wrote. `curves`, `train_curves`, `run_curves` and `snapshot` are computed here.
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
from typing import Any, Final
from urllib.parse import quote

import numpy as np

from resetsweep.results import analysis, contrasts, cost, questions
from resetsweep.results.common import ROUND_NAMES, is_claim, provenance
from resetsweep.results.glossary import Glossary, load_glossary
from resetsweep.results.records import RunRecord
from resetsweep.results.store import (
    read_curves,
    read_progress,
    read_result_tables,
    read_runs,
    read_snapshot,
)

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
    "curves",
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
class _Inputs:
    """Everything the row builders read, loaded from the database once."""

    tables: Mapping[str, list[Row]]
    snapshot: Mapping[str, Any]
    analysis: Mapping[str, Any]  # the `analysis_meta` row, checked against the snapshot
    runs: Sequence[RunRecord]  # sweep runs, then tuning runs
    progress: Sequence[tuple[int, str, float | None]]
    curves: Mapping[str, list[tuple[int, float]]]
    glossary: Glossary
    wandb_project: str | None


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
    rows: Callable[[_Inputs], list[Row]]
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
    counts over the sweep runs: per round (`runs_<round>`, and `arms_<round>`: distinct arms
    with any run there), by status, the task groups, the tuning runs, and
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
    row["spent_usd"] = spent
    row["tuning_usd"] = tuning
    row["sweep_spend_usd"] = None if spent is None or tuning is None else spent - tuning
    return [row]


def _run_rows(inputs: _Inputs) -> list[Row]:
    """One row per sweep run and per tuning run (`kind`), as stored at ingest, without the
    raw config and summary JSON. `wandb_url` is the run's W&B page when the project is known.
    `ppo_*` are the run's last logged PPO statistics (`ppo/*` in the W&B summary), None when
    missing or not a finite number."""
    rows: list[Row] = []
    for r in inputs.runs:
        summary = json.loads(r.summary_json)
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
                "reached_reward": r.reached_reward,
                "steps_to_first_reward": r.steps_to_first_reward,
                "ever_succeeded_share": r.ever_succeeded_share,
                "env_steps_total": r.env_steps_total,
                "env_steps_train": r.env_steps_train,
                "env_steps_walk": r.env_steps_walk,
                "env_steps_screen": r.env_steps_screen,
                "env_steps_scout": r.env_steps_scout,
                "wall_s": r.wall_s,
                "steps_per_s": r.steps_per_s,
                **{f"ppo_{k}": _number(summary.get(f"ppo/{k}")) for k in _PPO_HEALTH},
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


def _glossary_rows(inputs: _Inputs) -> list[Row]:
    """One row per glossary entry, in file order: `key` is ``<kind>:<name>``; the text is
    the entry's own (`glossary.toml`), the same words the report uses.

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
_END_RECORD: Final = ("steps_to_first_reward", "wall_s", "steps_per_s")
_UNIFORM: Final = "uniform"

_ARM_ROUND_COLUMNS_TEXT: Final = (
    "Each of these is the median over the arm-round's ok seeds (one run per seed, as in "
    "every statistic) of one number per run, taken from the run's W&B summary: the last "
    "value the run logged. A seed whose value is missing or not a finite number is left "
    "out, and `<column>_seeds` is the number of seeds the median was taken over; the "
    "column is null when that is 0.\n"
    "`end_ic_success`: `ic/success`, the success share over the start states the "
    "curriculum used, at the end of training.\n"
    "`end_ic_never_succeeded_share`: `ic/never_succeeded_share` at the end.\n"
    "`end_ic_sampling_entropy`: `ic/sampling_entropy` at the end.\n"
    "`end_curriculum_return`: `train/curriculum_return` at the end.\n"
    "`end_ppo_explained_var`, `end_ppo_approx_kl`: `ppo/explained_var` and "
    "`ppo/approx_kl` of the last PPO update.\n"
    "`first_reward_step`: the summary's `first_reward_step`.\n"
    "`steps_to_first_reward`: env steps charged when an evaluation first reached the "
    "reward; a seed that never did is left out (see `reached_share`).\n"
    "`overhead_share`: (walk + scout + screen env steps) / total env steps charged; a "
    "seed needs all four counts.\n"
    "`wall_s`: the run's wall-clock seconds.\n"
    "`steps_per_s`: `perf/steps_per_s`, of the last update.\n"
    "`side_ms_per_update`: `side/wall_ms_per_update`, the side model's wall time per "
    "update; null for an arm that does not log it.\n"
    "`wall_vs_uniform`: the arm-round's median `wall_s` divided by the median `wall_s` "
    "of the ok runs of `uniform` in the same task group and round; null when uniform "
    "has no ok run with a wall time there. It has no `_seeds` column.\n"
    "Wall time on a shared GPU is noisy: identical uniform runs in one group and round "
    "varied by about 9% (coefficient of variation) in this sweep's database, so a "
    "`wall_vs_uniform` near 1 is not a difference."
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


def _end_columns(ok_runs: Sequence[RunRecord], uniform_wall_s: float | None) -> Row:
    """The columns `_arm_round_rows` adds from an arm-round's ok runs: medians of the
    end-of-training values and of the compute cost, each with `<column>_seeds`, and
    `wall_vs_uniform` (`uniform_wall_s` is uniform's median wall time in the same group and
    round, None when it has no ok run)."""
    summaries = [json.loads(r.summary_json) for r in ok_runs]
    per_run: dict[str, list[float | None]] = {
        column: [_number(s.get(key)) for s in summaries]
        for column, key in _END_SUMMARY.items()
    }
    per_run["overhead_share"] = [_overhead_share(r) for r in ok_runs]
    for field in _END_RECORD:
        per_run[field] = [getattr(r, field) for r in ok_runs]
    out: Row = {}
    for column, values in per_run.items():
        out[column], out[f"{column}_seeds"] = _median(values)
    wall = out["wall_s"]
    out["wall_vs_uniform"] = (
        None if wall is None or not uniform_wall_s else wall / uniform_wall_s
    )
    return out


def _arm_round_rows(inputs: _Inputs) -> list[Row]:
    """`arm_rounds` as written, plus `task`, `round_name`, and the arm's row on the
    leaderboard of the same round: `on_leaderboard`, `rank`, `k`, `normalised`,
    `raw_diff_vs_uniform`, `prob_improvement`, `p_bh`, `verdict`, `evidence`, `statuses`,
    `sweep_finished` and `claim` (None, and `claim` false, for an arm that is not on it).

    It also adds the `_end_columns` of the row's ok runs (the ok runs among its
    `wandb_ids`): medians of what each run logged last and of its compute cost. They are
    computed here, from the stored runs, and the analysis table is left as it is."""
    by_id = {r.wandb_id: r for r in inputs.runs}
    ok_runs = {
        (row["arm"], row["round"]): [
            by_id[i] for i in row["wandb_ids"] if by_id[i].status == "ok"
        ]
        for row in inputs.tables["arm_rounds"]
    }
    uniform_wall: dict[tuple[str, int], list[float | None]] = {}
    for row in inputs.tables["arm_rounds"]:
        if row["method"] == _UNIFORM:
            uniform_wall.setdefault((row["group"], row["round"]), []).extend(
                r.wall_s for r in ok_runs[row["arm"], row["round"]]
            )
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
        uniform_wall_s, _ = _median(uniform_wall.get((row["group"], row["round"]), []))
        out.update(_end_columns(ok_runs[row["arm"], row["round"]], uniform_wall_s))
        rows.append(out)
    return rows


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
    ),
    _Spec(
        "arm_rounds",
        "Arms by round",
        "One row per arm and round: seeds, per-seed values, IQM AUC and its interval, "
        "and medians over the ok seeds of the end-of-training values, the overhead share "
        "and the compute cost (wall time, also against uniform).",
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
        "Per task group: rank agreement between rounds, leaders, and uniform's spread.",
        "analyse",
        questions.pruning_audit,
        partial(_table_rows, name="pruning_audit"),
        _table_rows,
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
        "curves",
        "Learning curves",
        "Per arm and round: IQM eval success at each checkpoint, with a bootstrap band.",
        "dashboard",
        _curve_rows,
        _curve_rows,
    ),
    _Spec(
        "glossary",
        "Glossary",
        "Every task, method, score, setting, metric and label, in the report's words.",
        "dashboard",
        _glossary_rows,
        _glossary_rows,
    ),
)


# Functions an export step calls whose source readers need beside it, by dataset id.
_EXPORT_HELPERS: Final[Mapping[str, tuple[Callable[..., Any], ...]]] = MappingProxyType(
    {"arm_rounds": (_end_columns, _median, _overhead_share)}
)


# --- export -------------------------------------------------------------------------------------


def _meta(spec: _Spec, analysis: Mapping[str, Any]) -> list[dict[str, str]]:
    made = spec.made_by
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
            "value": inspect.getsource(made),
            "type": "code",
            "lang": "python",
        },
    ]
    if spec.export_step is not None and spec.export_step is not made:
        meta.append(
            {
                "label": "Export step",
                # `_decorate` adds the columns in every reshaped table.
                "value": "\n\n".join(
                    inspect.getsource(f)
                    for f in (
                        spec.export_step,
                        *_EXPORT_HELPERS.get(spec.id, ()),
                        _decorate,
                    )
                ),
                "type": "code",
                "lang": "python",
            }
        )
    meta.extend({"label": label, "value": value} for label, value in spec.notes.items())
    # The analysis the rows come from, which `_load` has tied to the current snapshot.
    words = provenance(analysis)
    words["Statuses"] = _STATUSES_TEXT[bool(analysis["statuses_authoritative"])]
    meta.extend({"label": label, "value": value} for label, value in words.items())
    return meta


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
    return _Inputs(
        tables=tables,
        snapshot=snapshot,
        analysis=analysis,
        runs=[*read_runs(conn, kind="sweep"), *read_runs(conn, kind="tuning")],
        progress=read_progress(conn),
        curves=read_curves(conn),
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
        rows = [
            {"row_id": f"r{i}", **_flat(row)} for i, row in enumerate(spec.rows(inputs))
        ]
        text = json.dumps(
            {"rows": rows, "meta": _meta(spec, inputs.analysis)},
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
