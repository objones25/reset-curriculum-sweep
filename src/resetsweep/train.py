"""One complete training run: the composition root that wires task, score, method, envs,
PPO and evaluation together, and reports metrics to a sink.

Loop, per iteration (spec sections 5.5, 5.6 and 6):

1. Roll out `rollout_len` vector steps with the observation statistics frozen
   (`collect_rollout`); store normalised obs, values and the critic on `final_obs`.
2. GAE on raw rewards (`compute_gae`), bootstrapping truncated steps from `final_obs`.
3. Build `RolloutStats` (raw GAE, per-IC start obs and features from `method.ic_states()`)
   and call `method.update`. Methods with scores drive them themselves; this loop never
   calls `score.record` or `score.observe_rollout`.
4. `norm.update(raw obs)` once, then `ppo_update`.
5. Log, and evaluate when `eval_every_steps` more steps have passed. The logged row's
   `FINGERPRINT_KEYS` values feed the run's training fingerprint (spec 5.8), as logged.

The run stops once `counter.total >= step_budget`. The counter includes the extra steps
methods spend on walks, screens and scouting (anti-goal 2), so an arm that walks trains on
fewer env steps. The last iteration may overshoot the budget by at most one iteration;
the counter's hard cap (`_hard_budget`) only catches a runaway method.

Host syncs: none per step beyond `VecEnv`'s accepted `done.nonzero()`; per-step metrics are
accumulated in device tensors and read with `.item()`/`float()` once per iteration. The NaN
guard (spec section 7) adds two reads per iteration (one after the rollout, one after the
update) and one per optimizer step (the gradient norm); its loss check shares `ppo_update`'s
per-minibatch KL read.
"""

import dataclasses
import hashlib
import inspect
import itertools
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Protocol, get_args

import torch
from torch import Tensor

from resetsweep.fingerprint import Fingerprint, is_fingerprint
from resetsweep.methods import METHODS
from resetsweep.methods._population import R_DEFAULT, population_size
from resetsweep.methods._slots import IC_CAPACITY_DEFAULT
from resetsweep.methods.base import P_TASK_DEFAULT, Method, MethodContext
from resetsweep.methods.own_success import MAX_TRAJECTORIES_DEFAULT, table_capacity
from resetsweep.metrics import MetricsSink
from resetsweep.ppo.gae import compute_gae
from resetsweep.ppo.networks import ActorCritic
from resetsweep.ppo.normalizer import RunningNorm
from resetsweep.ppo.update import Batch, PPOConfig, ppo_update
from resetsweep.scores import SCORES
from resetsweep.scores.base import Score
from resetsweep.sim.batch import BatchSim
from resetsweep.sim.env import VecEnv
from resetsweep.sim.rollouts import Rollouts
from resetsweep.tasks.base import TASKS, Task, reward_max
from resetsweep.types import (
    FailureKind,
    NonFiniteError,
    Outcomes,
    ResetLedger,
    RolloutStats,
    StartStates,
    StepCounter,
)

TASKS.load("resetsweep.tasks")

EXTRA_KINDS = ("walk", "screen", "scout")
TASK_START_IC_ID = -1
# Eval steps are never charged to the arm; their own counter only guards against a bug.
_EVAL_BUDGET = 2**62
# Worst-group success: mean per-IC success of the worst quarter of ICs seen (ours).
_WORST_GROUP_SHARE = 0.25


# --- spec and result -------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class RunSpec:
    """Everything that defines one run. `method_kw` may hold `p_task`, which goes to
    `MethodContext` (default `P_TASK_DEFAULT`); every other key goes to the method."""

    task: str
    task_kw: Mapping[str, Any] = field(default_factory=dict)
    method: str
    method_kw: Mapping[str, Any] = field(default_factory=dict)
    score: str | None
    score_kw: Mapping[str, Any] = field(default_factory=dict)
    seed: int
    step_budget: int
    num_envs: int
    rollout_len: int
    ppo: PPOConfig
    eval_every_steps: int
    eval_n: int = 512
    eval_seed: int = 12345
    device: str

    def __post_init__(self) -> None:
        for name in (
            "step_budget",
            "num_envs",
            "rollout_len",
            "eval_every_steps",
            "eval_n",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        batch = self.num_envs * self.rollout_len
        if self.ppo.minibatch_size > batch:
            raise ValueError(
                f"ppo.minibatch_size {self.ppo.minibatch_size} exceeds the rollout batch "
                f"num_envs * rollout_len = {batch}"
            )

    def arm_id(self) -> str:
        """Stable hash of every field except `seed` and `device`: runs of one arm share it."""
        fields = {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if f.name not in ("seed", "device")
        }
        fields["ppo"] = dataclasses.asdict(self.ppo)
        blob = json.dumps(_plain(fields, "spec"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def config(self) -> dict[str, Any]:
        """Plain-dict view for metric sinks (W&B config), with `arm_id` added."""
        out = dataclasses.asdict(self)
        out["arm_id"] = self.arm_id()
        return out


def _plain(value: object, path: str) -> object:
    """`value` as JSON-ready plain data: any Mapping becomes a dict, tuples become lists.
    Raises TypeError naming the field path for anything else, so arm ids never depend on
    a repr."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v, f"{path}.{k}") for k, v in value.items()}  # pyright: ignore[reportUnknownVariableType] # kw values are arbitrary
    if isinstance(value, list | tuple):
        return [_plain(v, f"{path}[{i}]") for i, v in enumerate(value)]  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType] # kw values are arbitrary
    if value is None or isinstance(value, str | int | float | bool):
        return value
    raise TypeError(
        f"{path.removeprefix('spec.')} has a {type(value).__module__}.{type(value).__qualname__} "
        "value; RunSpec fields must be plain data (str, int, float, bool, None, lists, mappings)"
    )


_FAILURE_KINDS: Final = get_args(FailureKind)


@dataclass(frozen=True)
class RunResult:
    """Outcome of one run (run result v7; spec sections 4.5, 5.8, 6 and 7).

    - `failure_kind` is None exactly when `status == "ok"`; a failed result names its kind.
    - `train_fingerprint` (v4, task 8): the hash of the run's per-iteration training series
      (`resetsweep.fingerprint`), 16 hex characters for an ok run and "" for a failed one, which
      has no complete series.
    - `reached_success` / `steps_to_first_success`: the first eval after step 0 (task-start
      states) whose success is above 0, and `counter.total` at it. The step-0 eval runs before
      any training, so a method whose starts already succeed cannot count it.
    - `success_at_start` is the step-0 eval's success; `best_success` the highest later one.
      These are reported (the learnability gate reads them), never ranked on.
    - `pool_success_share` (v5, task 13): the success share of the run's full episodes that
      started from the method's pool (`ResetLedger`), in [0, 1]; NaN for a run with no full
      pool episode (plain PPO, a pool that never filled) and for a failed run.
    - `train_wall_s` / `eval_wall_s` (v6, task 21): seconds in training iterations (rollout to PPO
      update) and in evals, the step-0 eval included. `wall_s` is everything since the start of
      `run`, so with a real clock it is a little more than the two together (the build and the
      logging belong to neither). NaN in a failed result: the pool that builds it sees only the
      elapsed time, not how a killed worker split it.
    - `optimizer_steps` / `optimizer_steps_planned` (v7, task 23; spec section 7, defect 18): the
      PPO optimizer steps the run took (the sum of `ppo/n_minibatches`) and the steps its
      updates planned (`epochs * N*T // minibatch_size` per update); fewer were taken when the
      KL stop fired. 0 and 0 in a failed result, whose pool does not see the counts.
    """

    arm_id: str
    seed: int
    status: Literal["ok", "failed"]
    failure_kind: FailureKind | None
    error: str | None
    auc: float
    final_success: float
    reached_success: bool
    steps_to_first_success: int | None
    success_at_start: float
    best_success: float
    pool_success_share: float
    env_steps_train: int
    env_steps_extra: dict[str, int]
    wall_s: float
    train_wall_s: float
    eval_wall_s: float
    train_fingerprint: str
    optimizer_steps: int
    optimizer_steps_planned: int

    def __post_init__(self) -> None:
        if self.failure_kind is not None and self.failure_kind not in _FAILURE_KINDS:
            raise ValueError(
                f"failure_kind {self.failure_kind!r} is not one of {_FAILURE_KINDS}"
            )
        if (self.status == "ok") != (self.failure_kind is None):
            raise ValueError(
                f"status {self.status!r} with failure_kind {self.failure_kind!r}: an ok "
                "result has no failure kind and a failed one must name it"
            )
        if self.status == "ok" and not is_fingerprint(self.train_fingerprint):
            raise ValueError(
                f"an ok result needs a train_fingerprint of 16 lowercase hex characters, got "
                f"{self.train_fingerprint!r}"
            )
        if self.status != "ok" and self.train_fingerprint != "":
            raise ValueError(
                f"a failed result has no train_fingerprint, got {self.train_fingerprint!r}"
            )
        share = self.pool_success_share
        if not math.isnan(share) and not 0.0 <= share <= 1.0:
            raise ValueError(
                f"pool_success_share must be in [0, 1] or NaN, got {share}"
            )
        if not 0 <= self.optimizer_steps <= self.optimizer_steps_planned:
            raise ValueError(
                f"optimizer_steps {self.optimizer_steps} of {self.optimizer_steps_planned} "
                "planned: need 0 <= taken <= planned"
            )
        if self.status == "ok" and self.optimizer_steps_planned == 0:
            raise ValueError("an ok result has planned optimizer steps, got 0")
        if self.reached_success != (self.steps_to_first_success is not None):
            raise ValueError(
                f"reached_success {self.reached_success} with steps_to_first_success "
                f"{self.steps_to_first_success}: a step is given exactly when success was reached"
            )


# --- score capacity --------------------------------------------------------------------------


def _slot_capacity(task: Task, num_envs: int, kw: Mapping[str, Any]) -> int:
    del task, num_envs
    return int(kw.get("ic_capacity", IC_CAPACITY_DEFAULT))


def _own_success_capacity(task: Task, num_envs: int, kw: Mapping[str, Any]) -> int:
    del num_envs
    return table_capacity(
        task, max_trajectories=int(kw.get("max_trajectories", MAX_TRAJECTORIES_DEFAULT))
    )


def _population_capacity(task: Task, num_envs: int, kw: Mapping[str, Any]) -> int:
    del task
    return population_size(num_envs, R=int(kw.get("R", R_DEFAULT)))


# The score's capacity must equal the method's IC capacity (checked again by each method).
_CAPACITY_RULES: dict[str, Callable[[Task, int, Mapping[str, Any]], int]] = {
    "buffer_scored": _slot_capacity,
    "visited_count": _slot_capacity,
    "own_success": _own_success_capacity,
    "walk": _population_capacity,
    "ball": _population_capacity,
    "genetic": _population_capacity,
}


def score_capacity(
    method: str, *, task: Task, num_envs: int, method_kw: Mapping[str, Any]
) -> int:
    """Capacity the score of `method` must have, from the helper that method exports."""
    rule = _CAPACITY_RULES.get(method)
    if rule is None:
        raise ValueError(f"method {method!r} takes no score")
    return rule(task, num_envs, method_kw)


# --- rollout ---------------------------------------------------------------------------------


class _Versioned(Protocol):
    def episode_versions(self) -> Tensor: ...


@dataclass(frozen=True)
class Rollout:
    """One rollout, all `(T, N)` unless noted. `obs` is normalised with the frozen stats,
    `raw_obs` is `(T * N, obs_dim)` for `norm.update`. Cell `t` belongs to the episode that
    was running when `obs[t]` was observed: `ic_ids[t]` and `ic_versions[t]` are both read
    after step `t - 1`'s resets (after `reset_all` for `t = 0`), at the same point."""

    obs: Tensor
    raw_obs: Tensor
    actions: Tensor
    logp: Tensor
    values: Tensor
    rewards: Tensor
    terminated: Tensor
    truncated: Tensor
    bootstrap: Tensor
    ic_ids: Tensor
    ic_versions: Tensor | None
    outcomes: list[Outcomes]
    next_obs: Tensor
    # () long: counter total at the first reward > 0 in any training (curriculum) episode, or
    # -1. Logged per iteration only; RunResult uses the eval-based first success instead (spec section 6).
    first_reward_step: Tensor


def collect_rollout(
    env: VecEnv,
    model: ActorCritic,
    norm: RunningNorm,
    obs: Tensor,
    *,
    steps: int,
    versioned: _Versioned | None,
    counter: StepCounter | None = None,
    first_reward_step: Tensor | None = None,
) -> Rollout:
    """`steps` vector steps from `obs` with `norm` frozen. With `versioned`, its
    `episode_versions()` is stacked next to each cell's ic ids (`ic_versions`)."""
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    n, d = env.num_envs, env.device
    obs_buf = torch.zeros(steps, n, env.task.obs_dim, device=d)
    raw_buf = torch.zeros(steps, n, env.task.obs_dim, device=d)
    act_buf = torch.zeros(steps, n, env.task.act_dim, device=d)
    logp_buf, val_buf, rew_buf, boot_buf = (
        torch.zeros(steps, n, device=d) for _ in range(4)
    )
    term_buf = torch.zeros(steps, n, dtype=torch.bool, device=d)
    trunc_buf = torch.zeros(steps, n, dtype=torch.bool, device=d)
    ids_buf = torch.zeros(steps, n, dtype=torch.long, device=d)
    ver_buf = (
        torch.zeros(steps, n, dtype=torch.long, device=d)
        if versioned is not None
        else None
    )
    first = (
        first_reward_step
        if first_reward_step is not None
        else torch.full((), -1, dtype=torch.long, device=d)
    )
    outcomes: list[Outcomes] = []
    ic_ids = env.ic_ids
    for t in range(steps):
        ids_buf[t] = ic_ids
        if ver_buf is not None and versioned is not None:
            ver_buf[t] = versioned.episode_versions()
        obs_n = norm.normalize(obs)
        action, logp, value = model.act(obs_n)
        out = env.step(action)
        with torch.no_grad():
            boot_buf[t] = model.value(norm.normalize(out.final_obs))
        raw_buf[t], obs_buf[t], act_buf[t] = obs, obs_n, action
        logp_buf[t], val_buf[t], rew_buf[t] = logp, value, out.reward
        term_buf[t], trunc_buf[t] = out.terminated, out.truncated
        if counter is not None:
            hit = (out.reward > 0).any() & (first < 0)
            first = torch.where(hit, counter.total, first)
        if out.outcomes is not None:
            outcomes.append(out.outcomes)
        obs = out.obs
        ic_ids = out.ic_ids
    return Rollout(
        obs=obs_buf,
        raw_obs=raw_buf.reshape(steps * n, -1),
        actions=act_buf,
        logp=logp_buf,
        values=val_buf,
        rewards=rew_buf,
        terminated=term_buf,
        truncated=trunc_buf,
        bootstrap=boot_buf,
        ic_ids=ids_buf,
        ic_versions=ver_buf,
        outcomes=outcomes,
        next_obs=obs,
        first_reward_step=first,
    )


# --- start-state observation -----------------------------------------------------------------


class _StartObserver:
    """Observes IC start states on a private `BatchSim` (never the training envs). The sim
    is rebuilt when the table size changes (phased switches tables once)."""

    def __init__(self, task: Task, device: str) -> None:
        self._task = task
        self._device = device
        self._sim: BatchSim | None = None

    def observe(self, states: StartStates) -> Tensor:
        n = states.n
        if self._sim is None or self._sim.qpos.shape[0] != n:
            self._sim = BatchSim(
                self._task.mjcf,
                nworld=n,
                device=self._device,
                frame_skip=self._task.frame_skip,
            )
        rows = torch.arange(n, device=self._device)
        self._sim.set_state(
            rows, states.qpos.to(self._device), states.qvel.to(self._device)
        )
        return self._task.observe(self._sim, states.extra.to(self._device)).clone()


# --- evaluation ------------------------------------------------------------------------------


class FixedStarts:
    """Eval reset rule: env `i` always starts from fixed state `i` (ic id -1)."""

    name = "eval_fixed_starts"

    def __init__(self, states: StartStates) -> None:
        self._states = states

    def reset(
        self, env_ids: Tensor, outcomes: Outcomes | None
    ) -> tuple[StartStates, Tensor]:
        del outcomes
        ids = torch.full_like(env_ids, TASK_START_IC_ID)
        return self._states.index(env_ids), ids

    def offer_visited(
        self,
        env_ids: Tensor,
        qpos: Tensor,
        qvel: Tensor,
        extra: Tensor,
        ep_step: Tensor,
    ) -> None:
        del env_ids, qpos, qvel, extra, ep_step


class Evaluator:
    """Plays exactly one full episode from each fixed state, all clocks at 0 (no stagger),
    on its own `VecEnv` and its own uncharged counter. The env generator is reseeded with
    `seed` before every eval, so tasks that draw `extra` at reset see the same draws in
    every eval of every arm and seed."""

    def __init__(
        self, task: Task, states: StartStates, *, device: str, seed: int
    ) -> None:
        self._task = task
        self._seed = seed
        self._gen = torch.Generator(device=device).manual_seed(seed)
        self._env = VecEnv(
            task,
            num_envs=states.n,
            device=device,
            counter=StepCounter(budget=_EVAL_BUDGET),
            gen=self._gen,
        )
        self._env.bind(
            FixedStarts(
                StartStates(
                    states.qpos.to(device),
                    states.qvel.to(device),
                    states.extra.to(device),
                )
            )
        )

    def run(self, policy: Callable[[Tensor], Tensor]) -> tuple[float, float, float]:
        """`(success rate, mean return, share of episodes whose reward was ever > 0)` over the
        fixed states under `policy`."""
        env = self._env
        self._gen.manual_seed(self._seed)
        n, d = env.num_envs, env.device
        done = torch.zeros(n, dtype=torch.bool, device=d)
        success = torch.zeros(n, dtype=torch.bool, device=d)
        reached = torch.zeros(n, dtype=torch.bool, device=d)
        ret = torch.zeros(n, device=d)
        obs = env.reset_all(stagger=False)
        # Every episode lasts at most max_steps, so max_steps steps finish each env once.
        for _ in range(self._task.max_steps):
            out = env.step(policy(obs))
            if out.outcomes is not None:
                o = out.outcomes
                first = ~done[o.env_ids]
                success[o.env_ids] = torch.where(first, o.success, success[o.env_ids])
                reached[o.env_ids] = torch.where(
                    first, o.reached_reward, reached[o.env_ids]
                )
                ret[o.env_ids] = torch.where(first, o.ret, ret[o.env_ids])
                done[o.env_ids] = True
            obs = out.obs
        if not bool(done.all()):
            raise RuntimeError("eval ended with envs that never finished an episode")
        return (
            float(success.float().mean()),
            float(ret.mean()),
            float(reached.float().mean()),
        )


# --- metrics helpers -------------------------------------------------------------------------


def auc(steps: Sequence[int], success: Sequence[float], *, step_budget: int) -> float:
    """Trapezoid area of eval success over env steps, divided by `step_budget`. Points past
    the budget (the last iteration may overshoot) are moved to `step_budget`."""
    if len(steps) != len(success) or len(steps) < 2:
        raise ValueError(
            f"need matching steps and success with at least 2 points, got {len(steps)}, {len(success)}"
        )
    if step_budget <= 0:
        raise ValueError(f"step_budget must be positive, got {step_budget}")
    x = [min(s, step_budget) for s in steps]
    if any(b < a for a, b in itertools.pairwise(x)):
        raise ValueError(f"steps must be non-decreasing, got {list(steps)}")
    area = sum(
        (x1 - x0) * (y0 + y1) / 2
        for x0, x1, y0, y1 in zip(x, x[1:], success, success[1:], strict=False)
    )
    return area / step_budget


def _ic_success(outcomes: list[Outcomes], capacity: int) -> tuple[float, float]:
    """Per-IC success over this window's full IC-started episodes: `(mean over ICs, mean of
    the worst quarter of ICs)`, NaN when no IC finished an episode. Ids outside the current
    table (phased, right after its switch) are dropped."""
    nan = float("nan")
    if not outcomes or capacity <= 0:
        return nan, nan
    o = Outcomes.cat(outcomes)
    keep = o.full & (o.ic_ids >= 0) & (o.ic_ids < capacity)
    slot = torch.where(keep, o.ic_ids, torch.full_like(o.ic_ids, capacity))
    dev = slot.device
    count = torch.zeros(capacity + 1, device=dev).scatter_add_(
        0, slot, torch.ones_like(slot, dtype=torch.float32)
    )[:capacity]
    wins = torch.zeros(capacity + 1, device=dev).scatter_add_(
        0, slot, o.success.float()
    )[:capacity]
    seen = count > 0
    m = int(seen.sum())
    if m == 0:
        return nan, nan
    rate = (wins[seen] / count[seen]).sort().values
    worst = rate[: max(1, math.ceil(_WORST_GROUP_SHARE * m))]
    return float(rate.mean()), float(worst.mean())


def _mean_return(outcomes: list[Outcomes]) -> float:
    if not outcomes:
        return float("nan")
    return float(Outcomes.cat(outcomes).ret.float().mean())


def _hard_budget(spec: RunSpec) -> int:
    # Runaway guard only: the loop stops at step_budget. One iteration may overshoot by its
    # rollout plus the method's extra steps; a method spending more than step_budget extra
    # steps in one update is a bug and fails the run with BudgetExceeded.
    return 2 * spec.step_budget + spec.num_envs * spec.rollout_len


# --- composition -----------------------------------------------------------------------------


@dataclass
class _Parts:
    task: Task
    counter: StepCounter
    env: VecEnv
    method: Method
    score: Score | None
    model: ActorCritic
    norm: RunningNorm
    opt: torch.optim.Optimizer
    evaluator: Evaluator
    resets: ResetLedger


# Score seeds are derived apart from spec.seed, which already seeds the env/method generator
# and torch's global RNG: equal seeds give equal streams, which would tie the `random`
# control's per-IC values to the method's own first draws. Affine map, so distinct run
# seeds keep distinct score seeds; it never equals spec.seed for any seed >= 0.
_SCORE_SEED_MULTIPLIER = 1_000_003
_SCORE_SEED_OFFSET = 17


def _score_seed(run_seed: int) -> int:
    return run_seed * _SCORE_SEED_MULTIPLIER + _SCORE_SEED_OFFSET


def _seeded_score_kw(name: str, kw: Mapping[str, Any], seed: int) -> dict[str, Any]:
    """`kw` plus `seed=seed` (already derived by `_score_seed`) when score `name` takes a
    `seed` keyword and `kw` sets none, applied recursively with the same seed to an
    `inner` score's `inner_kw` (`inverted` wrapping `random`).
    The seed is injected here, not stored in `score_kw`, so the arm id stays seed-free."""
    params = inspect.signature(SCORES.get(name)).parameters
    out = dict(kw)
    if "seed" in params and "seed" not in out:
        out["seed"] = seed
    if "inner" in params and "inner" in out:
        out["inner_kw"] = _seeded_score_kw(
            str(out["inner"]), out.get("inner_kw") or {}, seed
        )
    return out


def _discounted_return_max(task: Task, gamma: float) -> float:
    """Discounted return of the best possible episode, `reward_max` every step for
    `max_steps` steps. It is in the critic's units: train.py gives GAE and the critic the raw
    reward (no reward scaling), so no extra factor applies."""
    bound = reward_max(task)
    if bound <= 0.0:
        raise ValueError(
            f"task {type(task).__name__} has reward_max {bound} <= 0, so no positive "
            "value bound (vmax) exists for critic_value"
        )
    if gamma == 1.0:
        return bound * task.max_steps
    return bound * (1.0 - gamma**task.max_steps) / (1.0 - gamma)


def _with_vmax(
    name: str, kw: Mapping[str, Any], task: Task, gamma: float
) -> dict[str, Any]:
    """`kw` plus `vmax` when score `name` takes one and `kw` sets none, applied to an
    `inner` score's `inner_kw` as well (`inverted` wrapping `critic_value`)."""
    params = inspect.signature(SCORES.get(name)).parameters
    out = dict(kw)
    if "vmax" in params and "vmax" not in out:
        out["vmax"] = _discounted_return_max(task, gamma)
    if "inner" in params and "inner" in out:
        out["inner_kw"] = _with_vmax(
            str(out["inner"]), out.get("inner_kw") or {}, task, gamma
        )
    return out


def build_score(spec: RunSpec, task: Task) -> Score | None:
    """The arm's score with the method's IC capacity, seeded with `_score_seed(spec.seed)`
    (inner scores too) when it draws random values; None for scoreless arms."""
    if spec.score is None:
        return None
    method_kw = {k: v for k, v in spec.method_kw.items() if k != "p_task"}
    capacity = score_capacity(
        spec.method, task=task, num_envs=spec.num_envs, method_kw=method_kw
    )
    kw = _with_vmax(spec.score, spec.score_kw, task, spec.ppo.gamma)
    kw = _seeded_score_kw(spec.score, kw, _score_seed(spec.seed))
    return SCORES.construct(spec.score, capacity=capacity, device=spec.device, **kw)  # pyright: ignore[reportReturnType] # registry returns object


def _build(spec: RunSpec) -> _Parts:
    d = spec.device
    task: Task = TASKS.construct(spec.task, **spec.task_kw)  # pyright: ignore[reportAssignmentType] # registry returns object
    method_cls = METHODS.get(spec.method)
    accepted: frozenset[str] = method_cls.accepts_scores  # pyright: ignore[reportAttributeAccessIssue] # every registered method declares it
    if (spec.score or "none") not in accepted:
        raise ValueError(
            f"method {spec.method!r} does not accept score {spec.score!r}; "
            f"accepted: {sorted(accepted)}"
        )
    method_kw = dict(spec.method_kw)
    p_task = float(method_kw.pop("p_task", P_TASK_DEFAULT))
    score = build_score(spec, task)
    gen = torch.Generator(device=d).manual_seed(spec.seed)
    counter = StepCounter(budget=_hard_budget(spec))
    # The training env's ledger only; the evaluator plays fixed starts and has none.
    ledger = ResetLedger(spec.num_envs, d)
    ctx = MethodContext(
        task=task,
        num_envs=spec.num_envs,
        device=d,
        gen=gen,
        score=score,
        rollouts=Rollouts(task, device=d, counter=counter, gen=gen),
        counter=counter,
        p_task=p_task,
        resets=ledger,
    )
    method: Method = METHODS.construct(spec.method, ctx, **method_kw)  # pyright: ignore[reportAssignmentType] # registry returns object
    env = VecEnv(
        task,
        num_envs=spec.num_envs,
        device=d,
        counter=counter,
        gen=gen,
        ledger=ledger,
    )
    env.bind(method)
    model = ActorCritic(task.obs_dim, task.act_dim).to(d)
    norm = RunningNorm((task.obs_dim,)).to(d)
    opt = torch.optim.Adam(model.parameters(), lr=spec.ppo.lr, eps=spec.ppo.adam_eps)
    evaluator = Evaluator(
        task,
        task.eval_states(spec.eval_n, spec.eval_seed),
        device=d,
        seed=spec.eval_seed,
    )
    return _Parts(
        task, counter, env, method, score, model, norm, opt, evaluator, ledger
    )


def _active_score(parts: _Parts) -> object | None:
    # phased builds its own scores and exposes the active one as `score`.
    return (
        parts.score if parts.score is not None else getattr(parts.method, "score", None)
    )


def _rollout_stats(
    parts: _Parts, roll: Rollout, adv: Tensor, returns: Tensor, observer: _StartObserver
) -> RolloutStats:
    table = parts.method.ic_states()
    obs_dim = parts.task.obs_dim
    d = roll.obs.device
    if table is None:
        start_obs = torch.zeros(0, obs_dim, device=d)
        start_features = torch.zeros(0, 0, device=d)
    else:
        # Same normalisation as the policy input of this rollout (stats still frozen).
        start_obs = parts.norm.normalize(observer.observe(table))
        start_features = parts.task.state_features(
            table.qpos.to(d), table.qvel.to(d), table.extra.to(d)
        )
    model = parts.model

    @torch.no_grad()
    def critic(x: Tensor) -> Tensor:
        return model.value(x)

    return RolloutStats(
        ic_ids=roll.ic_ids,
        adv=adv,
        returns=returns,
        values=roll.values,
        start_obs=start_obs,
        critic=critic,
        start_features=start_features,
        ic_versions=roll.ic_versions,
    )


def _versioned(method: Method) -> _Versioned | None:
    if method.ic_states() is None:
        return None
    if not hasattr(method, "episode_versions"):
        raise TypeError(
            f"method {method.name!r} returns ic_states() but has no episode_versions()"
        )
    return method  # pyright: ignore[reportReturnType] # checked with hasattr above


def _iteration_metrics(
    parts: _Parts,
    roll: Rollout,
    ppo_stats: dict[str, float],
    update_stats: dict[str, float],
    capacity: int,
) -> dict[str, float]:
    counter = parts.counter
    extra = counter.extra
    data: dict[str, float] = {
        "env_steps/total": float(counter.total),
        "env_steps/train": float(counter.train),
        **{f"env_steps/{k}": float(extra[k]) for k in EXTRA_KINDS},
        "train/curriculum_return": _mean_return(roll.outcomes),
    }
    ic_mean, ic_worst = _ic_success(roll.outcomes, capacity)
    data["ic/success"] = ic_mean
    data["ic/worst_group_success"] = ic_worst
    first = int(roll.first_reward_step)
    data["first_reward_step"] = float(first) if first >= 0 else float("nan")
    data.update({f"ppo/{k}": v for k, v in ppo_stats.items()})
    # spec section 6: resets by source and full episodes by start source, this iteration's
    # window (the ledger's one host sync per iteration). Not in the fingerprint (task 8).
    data.update(parts.resets.take())
    # spec section 6: no `ic/sampling_entropy` or `ic/never_succeeded_share` any more; the
    # draw's concentration and trust arrive as `method/*` diagnostics.
    diag = parts.method.diagnostics()
    # Namespaced apart so a key both report can never overwrite the other.
    for k, v in diag.items():
        data[k if k.startswith("side/") else f"method/{k}"] = float(v)
    for k, v in update_stats.items():
        data[k if k.startswith("side/") else f"method_update/{k}"] = float(v)
    score = _active_score(parts)
    extra_metrics = getattr(score, "extra_metrics", None)
    if callable(extra_metrics):
        side: dict[str, float] = extra_metrics()  # pyright: ignore[reportAssignmentType] # side-model scores return dict[str, float]
        data.update({f"side/{k}": float(v) for k, v in side.items()})
    return data


# --- the NaN guard (spec section 7) ------------------------------------------------------------

_Diagnosis = dict[str, float | int | str]


@dataclass(frozen=True)
class _RolloutHealth:
    """Finiteness and extremes of a rollout's raw obs `(rows, obs_dim)`, rewards and values,
    read from the device in one host sync.

    `max_abs_obs` is the largest |raw obs| with NaN counted as inf, so a non-finite entry is
    the largest and `obs_dim` is its dimension (the first such). `max_abs_qvel` is the
    training simulator's at the rollout's end, NaN likewise counted as inf. `max_log_std` is
    the policy's before its update."""

    obs_ok: bool
    reward_ok: bool
    value_ok: bool
    max_abs_obs: float
    obs_dim: int
    max_abs_qvel: float
    max_log_std: float


def _abs_nan_as_inf(x: Tensor) -> Tensor:
    return x.abs().nan_to_num(nan=math.inf, posinf=math.inf)


def _health(
    obs: Tensor, rewards: Tensor, values: Tensor, qvel: Tensor, log_std: Tensor
) -> _RolloutHealth:
    per_dim = _abs_nan_as_inf(obs).amax(dim=0)
    obs_ok, reward_ok, value_ok, max_obs, obs_dim, max_qvel, max_log_std = torch.stack(
        [
            torch.isfinite(obs).all().double(),
            torch.isfinite(rewards).all().double(),
            torch.isfinite(values).all().double(),
            per_dim.max().double(),
            per_dim.argmax().double(),
            _abs_nan_as_inf(qvel).max().double(),
            log_std.detach().max().double(),
        ]
    ).tolist()
    return _RolloutHealth(
        obs_ok=bool(obs_ok),
        reward_ok=bool(reward_ok),
        value_ok=bool(value_ok),
        max_abs_obs=max_obs,
        obs_dim=int(obs_dim),
        max_abs_qvel=max_qvel,
        max_log_std=max_log_std,
    )


def _rollout_health(roll: Rollout, qvel: Tensor, log_std: Tensor) -> _RolloutHealth:
    # next_obs too: a NaN in the last observation reaches no policy call in this rollout.
    return _health(
        torch.cat([roll.raw_obs, roll.next_obs]),
        roll.rewards,
        torch.cat([roll.values, roll.bootstrap]),
        qvel,
        log_std,
    )


def _health_mid_rollout(env: VecEnv, log_std: Tensor) -> _RolloutHealth:
    """The env's current obs and qvel, for a rollout that failed before it finished: no
    rewards or values are left to check."""
    obs = env.task.observe(env.sim, env.extra)
    none = obs.new_zeros(0)
    return _health(obs, none, none, env.sim.qvel, log_std)


def _run_state(
    it: int, env_steps: int, health: _RolloutHealth, last_ppo: Mapping[str, float]
) -> _Diagnosis:
    """The diagnosis fields every guard shares. `last_*` are the last completed update's
    (NaN before the first)."""
    return {
        "iteration": it,
        "env_steps": env_steps,
        "max_abs_obs": health.max_abs_obs,
        "obs_dim": health.obs_dim,
        "max_abs_qvel": health.max_abs_qvel,
        "max_log_std": health.max_log_std,
        "last_value_loss": last_ppo.get("value_loss", math.nan),
        "last_approx_kl": last_ppo.get("approx_kl", math.nan),
        "last_entropy": last_ppo.get("entropy", math.nan),
    }


def _rollout_error(health: _RolloutHealth, state: _Diagnosis) -> NonFiniteError | None:
    """The error for the rollout's first non-finite kind, in the order obs, reward, value (a
    non-finite obs makes the values non-finite too, so it is named first); None if all are
    finite."""
    for what, ok in (
        ("obs", health.obs_ok),
        ("reward", health.reward_ok),
        ("value", health.value_ok),
    ):
        if not ok:
            return NonFiniteError({**state, "what": what})
    return None


def _collect_guarded(
    env: VecEnv,
    model: ActorCritic,
    norm: RunningNorm,
    obs: Tensor,
    *,
    steps: int,
    versioned: _Versioned | None,
    counter: StepCounter,
    first_reward_step: Tensor,
    it: int,
    last_ppo: Mapping[str, float],
) -> Rollout:
    """`collect_rollout`, with a non-finite obs mid-rollout named. A NaN state reaches the
    policy within the rollout, and torch's `Normal` rejects the NaN mean with a ValueError
    before the post-rollout check runs (the audit's acrobot crash). On a ValueError, a
    non-finite current obs turns it into `NonFiniteError` (torch's error as the cause); any
    other ValueError propagates as it was."""
    try:
        return collect_rollout(
            env,
            model,
            norm,
            obs,
            steps=steps,
            versioned=versioned,
            counter=counter,
            first_reward_step=first_reward_step,
        )
    except ValueError as e:
        health = _health_mid_rollout(env, model.log_std)
        err = _rollout_error(health, _run_state(it, counter.total, health, last_ppo))
        if err is None:
            raise
        raise err from e


def _check_parameters(
    model: ActorCritic, state: _Diagnosis, ppo_stats: Mapping[str, float]
) -> None:
    """One host read for all parameters after an update; raise naming the first bad one."""
    params = list(model.parameters())
    if bool(torch.stack([torch.isfinite(p).all() for p in params]).all()):
        return
    name = next(
        n for n, p in model.named_parameters() if not bool(torch.isfinite(p).all())
    )
    raise NonFiniteError(
        {
            **state,
            "what": "parameters",
            "parameter": name,
            "max_log_std": float(model.log_std.detach().max()),
            # this update's own losses: every one it stepped on passed the loss guard
            "last_value_loss": ppo_stats["value_loss"],
            "last_approx_kl": ppo_stats["approx_kl"],
            "last_entropy": ppo_stats["entropy"],
        }
    )


# --- the run ---------------------------------------------------------------------------------


def _sync_cuda(device: str) -> None:
    """Wait for queued kernels on a CUDA device, so a clock read after it measures compute and
    not launch. A no-op on any other device."""
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def run(
    spec: RunSpec,
    sink: MetricsSink,
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> RunResult:
    """Train one arm for one seed. Exceptions propagate (the worker pool records them as
    failed results); the caller owns and closes `sink`.

    `clock` times the run. `train_wall_s` sums the iterations (rollout to PPO update) and
    `eval_wall_s` the evals; `wall_s` runs from the top, so the build and the logging make it
    a little more than their sum. On CUDA each timed section is bracketed by a device sync
    (two per eval, two per iteration, none per step).

    NaN guard (spec section 7): after each rollout one host read checks the raw obs, rewards
    and values (and reads `env/max_abs_obs`, `env/max_abs_qvel`, logged every iteration), and a
    rollout that fails in the policy on a non-finite obs is named as such;
    `ppo_update` checks each minibatch's losses before stepping; one read after the update
    checks the parameters. The first non-finite value raises `NonFiniteError` with a
    diagnosis of the run's state, which this function does not catch."""
    start_s = clock()
    train_s = 0.0
    eval_s = 0.0
    torch.manual_seed(spec.seed)
    parts = _build(spec)
    counter, env, method, model, norm = (
        parts.counter,
        parts.env,
        parts.method,
        parts.model,
        parts.norm,
    )
    observer = _StartObserver(parts.task, spec.device)
    versioned = _versioned(method)

    @torch.no_grad()
    def policy(obs: Tensor) -> Tensor:
        return model.actor(norm.normalize(obs))  # deterministic: the Gaussian mean

    curve_steps: list[int] = []
    curve_success: list[float] = []
    # RunResult's reached_success / steps_to_first_success (spec section 6): the first eval
    # after step 0 with success > 0. Eval uses task-start states, so curriculum starts near
    # the goal cannot count, and the step-0 eval, before any training, never counts.
    first_success: list[int] = []

    def evaluate() -> dict[str, float]:
        nonlocal eval_s
        _sync_cuda(spec.device)
        eval_start_s = clock()
        success, ret, reached = parts.evaluator.run(policy)
        _sync_cuda(spec.device)
        eval_s += clock() - eval_start_s
        curve_steps.append(counter.total)
        curve_success.append(success)
        if counter.total > 0 and success > 0 and not first_success:
            first_success.append(counter.total)
        return {
            "eval/success": success,
            "eval/return": ret,
            "eval/reached_reward": reached,
        }

    sink.log(counter.total, {"env_steps/total": float(counter.total), **evaluate()})
    next_eval = spec.eval_every_steps
    obs = env.reset_all()
    first_reward = torch.full((), -1, dtype=torch.long, device=spec.device)
    batch_steps = spec.num_envs * spec.rollout_len
    # Every iteration adds batch_steps train steps, so the budget ends the loop in time.
    max_iters = math.ceil(spec.step_budget / batch_steps) + 1
    fingerprint = Fingerprint()  # spec 5.8: the training series, as logged
    last_ppo: dict[str, float] = {}
    optimizer_steps = optimizer_steps_planned = 0
    it = 0
    while counter.total < spec.step_budget:
        if it >= max_iters:
            raise RuntimeError(
                f"iteration bound {max_iters} reached with {counter.total} of "
                f"{spec.step_budget} steps"
            )
        _sync_cuda(spec.device)
        iter_start_s = clock()
        iter_start_steps = counter.total
        roll = _collect_guarded(
            env,
            model,
            norm,
            obs,
            steps=spec.rollout_len,
            versioned=versioned,
            counter=counter,
            first_reward_step=first_reward,
            it=it,
            last_ppo=last_ppo,
        )
        obs, first_reward = roll.next_obs, roll.first_reward_step
        health = _rollout_health(roll, env.sim.qvel, model.log_std)
        state = _run_state(it, counter.total, health, last_ppo)
        if (err := _rollout_error(health, state)) is not None:
            raise err
        # After the rollout: phased switches tables inside it, at its switch.
        table = method.ic_states()
        capacity = table.n if table is not None else 0
        adv, returns = compute_gae(
            roll.rewards,
            roll.values,
            roll.terminated,
            roll.truncated,
            roll.bootstrap,
            gamma=spec.ppo.gamma,
            lam=spec.ppo.lam,
        )
        stats = _rollout_stats(parts, roll, adv, returns, observer)
        update_stats = method.update(it, stats)
        norm.update(roll.raw_obs)
        batch = Batch(
            obs=roll.obs,
            actions=roll.actions,
            logp=roll.logp,
            values=roll.values,
            advantages=adv,
            returns=returns,
        )
        ppo_stats = ppo_update(model, parts.opt, batch, spec.ppo, context=state)
        _check_parameters(model, state, ppo_stats)
        last_ppo = ppo_stats
        optimizer_steps += int(ppo_stats["n_minibatches"])
        optimizer_steps_planned += int(ppo_stats["n_minibatches_planned"])
        data = _iteration_metrics(parts, roll, ppo_stats, update_stats, capacity)
        data["env/max_abs_obs"] = health.max_abs_obs
        data["env/max_abs_qvel"] = health.max_abs_qvel
        fingerprint.add(data)
        _sync_cuda(spec.device)
        iter_s = clock() - iter_start_s
        train_s += iter_s
        data["perf/steps_per_s"] = (counter.total - iter_start_steps) / max(
            iter_s, 1e-9
        )
        data["perf/wall_s"] = clock() - start_s
        data["perf/train_wall_s"] = train_s
        data["perf/eval_wall_s"] = eval_s
        if counter.total >= next_eval or counter.total >= spec.step_budget:
            data.update(evaluate())
            while next_eval <= counter.total:
                next_eval += spec.eval_every_steps
        sink.log(counter.total, data)
        it += 1

    if curve_steps[0] != 0 or len(curve_steps) < 2:
        raise RuntimeError(
            f"evals at {curve_steps}: expected the step-0 eval and at least one after it"
        )
    first = first_success[0] if first_success else None
    result = RunResult(
        arm_id=spec.arm_id(),
        seed=spec.seed,
        status="ok",
        failure_kind=None,
        error=None,
        auc=auc(curve_steps, curve_success, step_budget=spec.step_budget),
        final_success=curve_success[-1],
        reached_success=first is not None,
        steps_to_first_success=first,
        success_at_start=curve_success[0],
        best_success=max(curve_success[1:]),
        pool_success_share=parts.resets.pool_success_share(),
        env_steps_train=counter.train,
        env_steps_extra=counter.extra,
        wall_s=clock() - start_s,
        train_wall_s=train_s,
        eval_wall_s=eval_s,
        train_fingerprint=fingerprint.hexdigest(),
        optimizer_steps=optimizer_steps,
        optimizer_steps_planned=optimizer_steps_planned,
    )
    sink.summary(
        {
            "arm_id": result.arm_id,
            "seed": float(result.seed),
            "status": result.status,
            "auc": result.auc,
            "final_success": result.final_success,
            "reached_success": float(result.reached_success),
            "steps_to_first_success": float(first) if first is not None else math.nan,
            "success_at_start": result.success_at_start,
            "best_success": result.best_success,
            "pool_success_share": result.pool_success_share,
            "env_steps_train": float(result.env_steps_train),
            **{f"env_steps_{k}": float(v) for k, v in result.env_steps_extra.items()},
            "wall_s": result.wall_s,
            "train_wall_s": result.train_wall_s,
            "eval_wall_s": result.eval_wall_s,
            "train_fingerprint": result.train_fingerprint,
            "optimizer_steps": float(result.optimizer_steps),
            "optimizer_steps_planned": float(result.optimizer_steps_planned),
        }
    )
    return result
