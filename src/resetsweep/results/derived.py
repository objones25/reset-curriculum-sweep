"""Per-run quantities derived from what a run logged last (its W&B summary), its config and
its eval curve. `dashboard.datasets` takes medians and shares of them per arm and round.

Every function returns None when its inputs are missing or not finite, or when the quantity
does not apply to the run's method: a value is never made up.

Formulas checked against the code that logs their inputs:

- **Effective pool share.** Runs since task 20 of the audit fixes log it directly as
  `method/effective_pool_share` (`methods.base.draw_concentration`: `exp(H(q)) /
  buffer_size` over the pool draw `q`, before `p_task`), and log no `ic/sampling_entropy`;
  the logged value is read as it is. The old sweep's runs log only the entropy, from which
  the same share is derived as follows. `ic/sampling_entropy` was, for the methods that
  draw from their pool with unequal weights (before task 20: `methods/_slots.py`
  `diagnostics`, used by `buffer_scored` and `visited_count`; `methods/own_success.py`
  `diagnostics`; `phased` reports whichever of the two is active), the entropy in nats over one atom for the task start (probability
  `p_task`) and one per pool entry (`(1 - p_task) * q_i`, the `q_i` summing to 1):

      H = -p ln p - sum_i (1 - p) q_i ln((1 - p) q_i) = Hb(p) + (1 - p) H(q)

  with `Hb` the binary entropy. So `H(q) = (H - Hb(p)) / (1 - p)`, `exp(H(q))` is the
  number of equally likely entries with that entropy, and dividing by `method/buffer_size`
  gives the share of the pool the draws effectively fall on. `ball`, `genetic`, `walk` and
  `visited` draw their pool uniformly (`methods/_population.py`, `methods/visited.py`: every
  entry at `(1 - p) / size`), so the share would be 1 by construction and is not computed.
  `own_success` weights its candidates, which can be fewer than the stored states that
  `method/buffer_size` counts; the share is then of the stored states.
- **Update completion.** `ppo/n_minibatches` counts the optimizer steps of the last update
  (`ppo/update.py`); a full update is `epochs` passes over
  `num_envs * rollout_len // minibatch_size` minibatches.
"""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Final

from resetsweep.methods.base import P_TASK_DEFAULT
from resetsweep.results.records import RunRecord
from resetsweep.scores import SCORES
from resetsweep.scores.side_models import (
    _SideModel,  # pyright: ignore[reportPrivateUsage] # the base class is what makes a score a side model
)
from resetsweep.sweep.arms import DENSE_TASKS

LOGGED_POOL_SHARE: Final = "method/effective_pool_share"
POOL_SHARE_METHODS: Final = frozenset(
    {"buffer_scored", "visited_count", "own_success", "phased"}
)
# The scores that train a model of their own beside the policy: every registered score
# built on `scores.side_models._SideModel`.
SIDE_MODEL_SCORES: Final = frozenset(
    name for name in SCORES.names() if issubclass(SCORES.get(name), _SideModel)
)
# `visited_count` (and `phased`, which wraps it) builds the `step_distance` model itself,
# when its count rule is this one (`methods/visited_count.py`); the arm's score stays
# `visit_count`.
_STEP_DISTANCE: Final = "step_distance"
_EMBEDDING_COUNT: Final = "embedding"
_EMBEDDING_METHODS: Final = frozenset({"visited_count", "phased"})


@cache
def _json(text: str) -> Mapping[str, Any]:
    return json.loads(text)


def _number(value: Any) -> float | None:
    """A finite float, or None (W&B stores NaN as the text "NaN")."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _logged(run: RunRecord, key: str) -> float | None:
    return _number(_json(run.summary_json).get(key))


def _ratio(top: float | None, bottom: float | None) -> float | None:
    if top is None or bottom is None or bottom <= 0:
        return None
    return top / bottom


# --- first reward ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class FirstReward:
    """When a run's evaluations first reached the reward, the step-0 evaluation set apart.
    `applicable` is False on a dense-reward task, where every policy is paid at once and
    both values are None; it is None, with both values, when no evaluation of the run
    logged whether the reward was reached, so that nothing can be said. `at_start`: the
    evaluation at env step 0, before any training, already reached the reward (None when
    it was not logged). `after_start`: the env steps of the first evaluation past step 0
    that reached it, None when none did."""

    applicable: bool | None
    at_start: bool | None
    after_start: int | None


def is_dense(group: str) -> bool:
    """Whether a task group is one of the sweep's dense-reward tasks (`arms.DENSE_TASKS`),
    with or without settings."""
    return group.split("[", 1)[0] in DENSE_TASKS


def first_reward(
    points: Sequence[tuple[int, float | None]], *, dense: bool
) -> FirstReward:
    """`FirstReward` of a run from its eval curve: (env steps, share of eval episodes that
    reached the reward) per evaluation, in step order. `train.py` reports the first
    evaluation with any reward, the one at step 0 included; an untrained policy reaches the
    reward at step 0 on some tasks, which says nothing about the curriculum."""
    if dense:
        return FirstReward(applicable=False, at_start=None, after_start=None)
    if all(reached is None for _, reached in points):
        # Not "never reached": the run has no evaluation that says either way.
        return FirstReward(applicable=None, at_start=None, after_start=None)
    start = next((reached for steps, reached in points if steps == 0), None)
    after = next(
        (steps for steps, reached in points if steps > 0 and reached and reached > 0),
        None,
    )
    return FirstReward(
        applicable=True,
        at_start=None if start is None else start > 0,
        after_start=after,
    )


# --- from the summary and the config --------------------------------------------------------------


def env_steps_per_s(run: RunRecord) -> float | None:
    """Whole-run throughput: env steps charged over wall seconds. It includes the run's
    start-up time, unlike `perf/steps_per_s`, which is one update."""
    return _ratio(run.env_steps_total, run.wall_s)


def effective_pool_share(run: RunRecord) -> float | None:
    """`method/effective_pool_share` when the run logged that key (since task 20; None when
    it is NaN, an empty pool), else, for the old sweep's runs, `exp((H - Hb(p_task)) / (1 -
    p_task)) / buffer_size` from `ic/sampling_entropy` (module docstring): None for an empty
    pool and for `p_task` = 1. For `POOL_SHARE_METHODS` only."""
    if run.method not in POOL_SHARE_METHODS:
        return None
    summary = _json(run.summary_json)
    if LOGGED_POOL_SHARE in summary:
        return _number(summary[LOGGED_POOL_SHARE])
    entropy = _logged(run, "ic/sampling_entropy")
    size = _logged(run, "method/buffer_size")
    p_task = _number(_json(run.method_kw).get("p_task", P_TASK_DEFAULT))
    if entropy is None or size is None or size <= 0 or p_task is None:
        return None
    if not 0.0 <= p_task < 1.0:
        return None
    binary = -sum(p * math.log(p) for p in (p_task, 1.0 - p_task) if p > 0)
    return math.exp((entropy - binary) / (1.0 - p_task)) / size


def turnover(run: RunRecord) -> float | None:
    """`method/replaced_total` / `method/buffer_size`: how many times over the pool was
    replaced. None for a method that does not count replacements."""
    return _ratio(
        _logged(run, "method/replaced_total"), _logged(run, "method/buffer_size")
    )


def never_replaced(run: RunRecord) -> bool | None:
    """Whether the run replaced no pool entry at all; None when replacements are not logged."""
    replaced = _logged(run, "method/replaced_total")
    return None if replaced is None else replaced == 0


def fallback_share(run: RunRecord) -> float | None:
    """`method/fallback_total` / `method/replaced_total`: the share of replacements that
    fell back to a task start. None without a replacement."""
    return _ratio(
        _logged(run, "method/fallback_total"), _logged(run, "method/replaced_total")
    )


def update_completion(run: RunRecord) -> float | None:
    """`ppo/n_minibatches` of the last update over the minibatches a full update has,
    `epochs * (num_envs * rollout_len // minibatch_size)`, from the run's config."""
    config = _json(run.config_json)
    ppo = config.get("ppo")
    if not isinstance(ppo, Mapping):
        return None
    numbers = [
        _number(v)
        for v in (
            config.get("num_envs"),
            config.get("rollout_len"),
            ppo.get("epochs"),  # pyright: ignore[reportUnknownMemberType] # config JSON
            ppo.get("minibatch_size"),  # pyright: ignore[reportUnknownMemberType] # config JSON
        )
    ]
    if any(n is None or n <= 0 for n in numbers):
        return None
    num_envs, rollout_len, epochs, minibatch_size = (float(n or 0) for n in numbers)
    planned = epochs * ((num_envs * rollout_len) // minibatch_size)
    return _ratio(_logged(run, "ppo/n_minibatches"), planned)


def kl_stopped(run: RunRecord) -> bool | None:
    """Whether the last PPO update stopped early on the KL limit (`ppo/kl_stopped`)."""
    stopped = _logged(run, "ppo/kl_stopped")
    return None if stopped is None else stopped > 0


def transfer_gap(run: RunRecord) -> float | None:
    """`ic/success` at the end minus the final eval success: how much better the policy
    does from the curriculum's starts than on the task."""
    ic = _logged(run, "ic/success")
    if ic is None or run.final_success is None:
        return None
    return ic - run.final_success


def inert(run: RunRecord) -> bool | None:
    """Whether the method never did its own thing: `own_success` ended with no stored
    trajectory (`method/trajectories` = 0), `phased` never switched (`method/phase` = 0).
    None for other methods and when the key is not logged."""
    key = {"own_success": "method/trajectories", "phased": "method/phase"}.get(
        run.method or ""
    )
    if key is None:
        return None
    value = _logged(run, key)
    return None if value is None else value == 0


def side_model(run: RunRecord) -> str | None:
    """The side model the run trains (`SIDE_MODEL_SCORES`), or None: its score when that is
    one, or `step_distance` for the `embedding` count rule."""
    if run.score in SIDE_MODEL_SCORES:
        return run.score
    count = _json(run.method_kw).get("count")
    if run.method in _EMBEDDING_METHODS and count == _EMBEDDING_COUNT:
        return _STEP_DISTANCE
    return None
