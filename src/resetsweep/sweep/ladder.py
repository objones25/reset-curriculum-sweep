"""Expected arm counts per rung of the scheduler's ladder (final-review ruling C2b).

`main.size_rungs` turns these counts into a rung-0 step budget, so the rung sizes come from the
real arm space rather than a share heuristic. The model mirrors `Scheduler._promote` and the
two expansion stages of `arm_space`:

- In every group ``(task, task_kw)``, the quota is ``ceil(n / eta)`` of the ``n`` expected
  non-protected arms; protected arms (`uniform`, `point`) always go up.
- Which arms win is unknown, so each non-protected arm wins with probability
  ``presence * min(1, quota / n)``, independently (an assumption: in reality winners are
  correlated through shared methods, which this ignores).
- Promotion out of rung 0 adds `arm_space("rung1_expand", survivors=[a], variants=...)` for
  each winner a, with the task variants the learnability gate admitted (None: every one);
  promotion into the final rung adds `arm_space("final_expand", survivors=[a])`. An arm that
  several possible winners would add (a dense copy shared by the same config on two tasks, a
  variant group's anchors) is present with ``1 - prod(1 - p_winner)``: that is the dedupe.
"""

import math
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from resetsweep.sweep.arms import Arm, GroupKey, arm_space
from resetsweep.sweep.scheduler import PROTECTED_METHODS, group_of


@dataclass(frozen=True)
class LadderProjection:
    """`per_rung[k]` maps task name -> expected number of arms at rung k;
    `per_rung_by_method[k]` splits the same counts by (task, method)."""

    per_rung: tuple[Mapping[str, float], ...]
    per_rung_by_method: tuple[Mapping[tuple[str, str], float], ...]

    def totals(self) -> tuple[float, ...]:
        return tuple(sum(counts.values()) for counts in self.per_rung)


def _merge(pool: dict[Arm, float], arm: Arm, p: float) -> None:
    """Combine an independent chance `p` of `arm` being present into `pool`."""
    pool[arm] = 1.0 - (1.0 - pool.get(arm, 0.0)) * (1.0 - p)


def _promote(
    pool: Mapping[Arm, float],
    *,
    eta: int,
    rung: int,
    last: int,
    variants: Collection[GroupKey] | None,
) -> dict[Arm, float]:
    groups: dict[GroupKey, list[Arm]] = defaultdict(list)
    for arm in pool:
        groups[group_of(arm)].append(arm)
    nxt: dict[Arm, float] = {}
    win: dict[Arm, float] = {}
    for members in groups.values():
        contenders = [a for a in members if a.method not in PROTECTED_METHODS]
        n = sum(pool[a] for a in contenders)
        share = min(1.0, math.ceil(n / eta) / n) if n > 0 else 0.0
        for a in members:
            p = pool[a] if a.method in PROTECTED_METHODS else pool[a] * share
            nxt[a] = p
            if a.method not in PROTECTED_METHODS:
                win[a] = p
    stages = (["rung1_expand"] if rung == 0 else []) + (
        ["final_expand"] if rung + 1 == last else []
    )
    for a, p in win.items():
        added = []
        if "rung1_expand" in stages:
            added += arm_space("rung1_expand", survivors=[a], variants=variants)
        if "final_expand" in stages:
            added += arm_space("final_expand", survivors=[a])
        for e in added:
            if e not in pool:
                _merge(nxt, e, p)
    return nxt


def project_ladder(
    arms: Sequence[Arm],
    *,
    eta: int,
    n_rungs: int = 3,
    variants: Collection[GroupKey] | None = None,
) -> LadderProjection:
    """Expected arm counts per task at each of `n_rungs` rungs, starting from the rung-0 `arms`;
    rung 1 expands only the task variants in `variants` (None: every one), as the scheduler
    does with its `allowed_variants`."""
    if eta < 2:
        raise ValueError(f"eta must be >= 2, got {eta}")
    if n_rungs < 1:
        raise ValueError(f"n_rungs must be >= 1, got {n_rungs}")
    if not arms:
        raise ValueError("arms is empty")
    pool: dict[Arm, float] = dict.fromkeys(arms, 1.0)
    per_rung: list[Mapping[str, float]] = []
    by_method: list[Mapping[tuple[str, str], float]] = []
    for rung in range(n_rungs):
        counts: dict[str, float] = defaultdict(float)
        split: dict[tuple[str, str], float] = defaultdict(float)
        for arm, p in pool.items():
            counts[arm.task] += p
            split[(arm.task, arm.method)] += p
        per_rung.append(dict(counts))
        by_method.append(dict(split))
        if rung + 1 < n_rungs:
            pool = _promote(
                pool, eta=eta, rung=rung, last=n_rungs - 1, variants=variants
            )
    return LadderProjection(
        per_rung=tuple(per_rung), per_rung_by_method=tuple(by_method)
    )
