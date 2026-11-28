"""Series for the dashboard from a run's stored W&B history (`store.read_history`).

A run's history has about 370 rows of up to 35 keys; the page draws 25 points per key. The
rules, which the dataset descriptions repeat:

- The x axis is env steps charged: a row's `env_steps/total`, or its `step` when the row has
  no total (the sink writes the same count to both).
- The grid is `GRID_POINTS` points evenly spaced, to the whole step, from 0 to the run's
  step budget.
- A point holds the last value the key was logged with at or before that point, and is null
  before the key's first log. Nothing is interpolated and nothing is smoothed.
- Training stops with the first update that reaches the budget, so a run's last row lies at
  or just past it. A row past the budget is counted at the budget; otherwise the last grid
  point would miss the end of every run.
- A value logged as NaN or infinity is a log: the point is null until the key's next log.

Pure functions over columns: no database and no I/O.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from resetsweep.sweep.stats import iqm

GRID_POINTS: Final = 25
VALUE_DIGITS: Final = 5
TOTAL_KEY: Final = "env_steps/total"
STEP_KEY: Final = "step"
SHARE_PARTS: Final = ("train", "walk", "scout", "screen")
SHARE_KEYS: Final = tuple(f"env_steps/{part}_share" for part in SHARE_PARTS)
_TRIM: Final = 0.25  # `stats.iqm`'s; a test holds the two together
# W&B stores a NaN or an infinity as text.
_NOT_FINITE_TEXT: Final = frozenset({"NaN", "Infinity", "-Infinity"})


@dataclass(frozen=True)
class RunSeries:
    """One run on the grid: `values[key]` is `GRID_POINTS` floats, NaN where the point is
    null. `not_numeric` names the keys left out because a logged value was not a number, and
    `rows_unplaced` counts the history rows with neither `env_steps/total` nor `step`."""

    values: Mapping[str, np.ndarray]
    not_numeric: tuple[str, ...]
    rows_unplaced: int


def grid(step_budget: int) -> list[int]:
    """`GRID_POINTS` env-step counts from 0 to `step_budget`, evenly spaced to the whole step."""
    if step_budget < 1:
        raise ValueError(f"step_budget must be positive, got {step_budget}")
    return [i * step_budget // (GRID_POINTS - 1) for i in range(GRID_POINTS)]


def _logged(value: Any) -> float | None:
    """A logged value as a float (NaN for a NaN or an infinity, in either spelling); None for
    a value that is not a number. A bool is not a number here."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else math.nan
    if isinstance(value, str) and value in _NOT_FINITE_TEXT:
        return math.nan
    return None


def _finite(value: Any) -> float | None:
    number = _logged(value)
    return None if number is None or math.isnan(number) else number


def _n_rows(columns: Mapping[str, Sequence[Any]]) -> int:
    lengths = {len(column) for column in columns.values()}
    if len(lengths) > 1:
        raise ValueError(f"history columns differ in length: {sorted(lengths)}")
    return lengths.pop() if lengths else 0


def with_shares(columns: Mapping[str, Sequence[Any]]) -> dict[str, Sequence[Any]]:
    """The columns plus, for each of `env_steps/train`, `walk`, `scout` and `screen` that is
    present, `env_steps/<part>_share`: the part divided by `env_steps/total` of the same row,
    None where either is missing or not finite or the total is 0."""
    n_rows = _n_rows(columns)
    out: dict[str, Sequence[Any]] = dict(columns)
    totals = [_finite(v) for v in columns.get(TOTAL_KEY, [None] * n_rows)]
    for part, share_key in zip(SHARE_PARTS, SHARE_KEYS, strict=True):
        if f"env_steps/{part}" not in columns:
            continue
        parts = [_finite(v) for v in columns[f"env_steps/{part}"]]
        out[share_key] = [
            None if p is None or not total else p / total
            for p, total in zip(parts, totals, strict=True)
        ]
    return out


def run_series(columns: Mapping[str, Sequence[Any]], *, step_budget: int) -> RunSeries:
    """Every numeric key of a run's history on the grid of its budget; see the module
    docstring for the rules. `columns` are aligned, one per key, None where a row does not
    carry the key (`store.read_history`). Raises ValueError for columns of unequal length."""
    points = np.asarray(grid(step_budget), dtype=float)
    n_rows = _n_rows(columns)
    totals = columns.get(TOTAL_KEY, [None] * n_rows)
    steps = columns.get(STEP_KEY, [None] * n_rows)
    clock: list[float | None] = []
    for total, step in zip(totals, steps, strict=True):
        at = _finite(total)
        at = _finite(step) if at is None else at
        clock.append(None if at is None else min(at, float(step_budget)))
    values: dict[str, np.ndarray] = {}
    not_numeric: list[str] = []
    for key, column in columns.items():
        logged = [
            (at, _logged(v), v)
            for at, v in zip(clock, column, strict=True)
            if at is not None and v is not None
        ]
        if any(number is None for _, number, _ in logged):
            not_numeric.append(key)
            continue
        if not logged:
            continue
        at = np.asarray([a for a, _, _ in logged], dtype=float)
        numbers = np.asarray([number for _, number, _ in logged], dtype=float)
        order = np.argsort(at, kind="stable")  # of two rows at one step the later wins
        last = np.searchsorted(at[order], points, side="right") - 1
        values[key] = np.where(last >= 0, numbers[order][np.maximum(last, 0)], np.nan)
    return RunSeries(
        values=values,
        not_numeric=tuple(sorted(not_numeric)),
        rows_unplaced=sum(
            at is None and any(column[i] is not None for column in columns.values())
            for i, at in enumerate(clock)
        ),
    )


def iqm_per_point(values: np.ndarray) -> np.ndarray:
    """`stats.iqm` down each column of a (seeds, points) array, over the seeds with a value
    there (not NaN); NaN where no seed has one."""
    if values.ndim != 2:
        raise ValueError(f"need a (seeds, points) array, got shape {values.shape}")
    out = np.full(values.shape[1], np.nan)
    present_all = ~np.isnan(values).any(axis=0)
    if present_all.any():  # the usual column, every seed at once: the same trimmed mean
        n = values.shape[0]
        low, high = math.floor(_TRIM * n), math.ceil((1 - _TRIM) * n)
        ordered = np.sort(values[:, present_all], axis=0)
        out[present_all] = ordered[low:high].mean(axis=0)
    for j in np.flatnonzero(~present_all).tolist():
        column = values[:, j]
        present = column[~np.isnan(column)]
        if present.size:
            out[j] = iqm(present)
    return out


def round_values(values: np.ndarray) -> list[float | int | None]:
    """The values for a dataset cell: `VALUE_DIGITS` significant digits, or the whole number
    when that keeps more (an env-step count stays exact); a whole number is an int, NaN is
    None."""
    out: list[float | int | None] = []
    for value in values.tolist():
        if math.isnan(value):
            out.append(None)
            continue
        rounded = float(f"{value:.{VALUE_DIGITS}g}")
        if abs(value) >= 10 ** (VALUE_DIGITS - 1):
            rounded = float(round(value))
        out.append(int(rounded) if rounded.is_integer() else rounded)
    return out


def priority_order(keys: Iterable[str], priority: Sequence[str]) -> list[str]:
    """The keys by the first entry of `priority` that names them (a key, or ``prefix/*`` for
    every key under a prefix), then by name; keys no entry names come last."""

    def rank(key: str) -> int:
        for i, pattern in enumerate(priority):
            if key == pattern or (
                pattern.endswith("/*") and key.startswith(pattern[:-1])
            ):
                return i
        return len(priority)

    return sorted(set(keys), key=lambda key: (rank(key), key))


def keys_that_fit(
    sizes: Mapping[str, int], *, bytes_max: int
) -> tuple[list[str], list[str]]:
    """(keys kept, keys cut): the keys of `sizes` (bytes of each key's rows) in their order,
    kept until the next one would take the total past `bytes_max`; that key and every later
    one are cut, so what is kept is always a prefix of the order."""
    kept: list[str] = []
    total = 0
    ordered = list(sizes)
    for key in ordered:
        if total + sizes[key] > bytes_max:
            break
        total += sizes[key]
        kept.append(key)
    return kept, ordered[len(kept) :]
