"""The PPO update: clipped surrogate, value regression, entropy bonus, and a KL policy (an
early stop, rsl_rl's adaptive learning rate, or none)."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, get_args

import torch
from torch import Tensor

from resetsweep.ppo.networks import ActorCritic
from resetsweep.types import NonFiniteError

KLPolicy = Literal["stop", "adaptive_lr", "off"]
_KL_POLICIES: Final = get_args(KLPolicy)


@dataclass(frozen=True, kw_only=True)
class PPOConfig:
    """PPO hyperparameters. Starting values (`START_CONFIG`) and where each comes from:

    - gamma 0.99, lam 0.95, clip 0.2, epochs 5, ent_coef 0.01, vf_coef 1.0, lr 1e-3:
      the Isaac Lab / mjlab rsl_rl velocity defaults, massively-parallel-rl
      `references/pytorch-gpu-sim.md` section 2 "Velocity-task defaults" table (rows
      "gamma / lambda / clip", "epochs / minibatches", "learning rate", "entropy": mjlab 0.01
      velocity); the same values are listed for the mjlab G1 config in robot-learning-expert
      `references/concepts/policy-gradient.md` line 78.
    - minibatch_size 24,576 = 4096 envs x 24 steps / 4 minibatches, the shipped rsl_rl minibatch
      (massively-parallel-rl `references/large-batch-on-policy.md` section 3, "rsl_rl's adaptive
      KL": "4096 envs x 24 steps / 4 minibatches = 24,576"). It is held fixed and the minibatch
      count is derived as N*T // minibatch_size (same file, section 2, step 1, Beukman et al. 2026;
      massively-parallel-rl non-negotiable 2).
    - target_kl 0.01: desired_kl of the recipe (robot-learning-expert
      `references/training/on-policy-at-scale.md` "The recipe", step 5). How it is used is
      `kl_policy` (spec section 7, defect 17; its value for the next sweep is investigations
      I2 and I5's to decide):
      - `stop` (the default, the rule before task 23): the lr stays fixed (spec section 5.5)
        and the update stops early once a minibatch's approximate KL to the rollout policy
        passes kl_stop_factor x target_kl.
      - `adaptive_lr`: rsl_rl's schedule, massively-parallel-rl
        `references/large-batch-on-policy.md` lines 121-123 (section 3, "A built-in
        outer-step controller: rsl_rl's adaptive KL"): "adjusts the learning rate every
        minibatch to hold KL near a target: above 2 x 0.01 it divides lr by 1.5, below 0.005
        it multiplies by 1.5, within [1e-5, 1e-2] (rsl_rl ppo.py:240-266)". So: KL above
        2 x target_kl divides the lr by lr_factor, KL below 0.5 x target_kl multiplies it,
        clamped to [lr_min, lr_max]; lr_factor 1.5, lr_min 1e-5 and lr_max 1e-2 are those
        numbers. The primary source, rsl_rl 5.5.2 `rsl_rl/algorithms/ppo.py` `update()`,
        lines 253-256, raises the rate only when the KL is also above 0
        (`elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:`), so a KL of exactly 0
        (every update's first minibatch, still on the rollout policy) holds it; lines 241-266
        set the rate before that minibatch's step (line 311). rsl_rl thresholds the analytic
        KL between the old and new Gaussians; this code thresholds the k3 sample estimate it
        already reads per minibatch, so the schedule approximates rsl_rl's rather than
        reproducing it. The update never stops early.
      - `off`: no KL rule; every planned minibatch steps and target_kl is ignored.
      `stop` and `adaptive_lr` need target_kl; `off` takes it as given (None or a number).
    - kl_stop_factor 1.5: Stable-Baselines3 PPO's early stop,
      `if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:` with the same
      k3 estimator (stable_baselines3/ppo/ppo.py `train()`, master branch, read 2026-11-24).
      Read by `stop` only.
    - vf_coef 1.0 multiplies the unscaled MSE, as rsl_rl's value_loss_coef does.
    - max_grad_norm 0.5, adam_eps 1e-5: spec section 5.5 and massively-parallel-rl SKILL.md
      "Defaults to reach for", row "Optimizer" (Adam, eps 1e-5, global-norm clip 0.5 for PPO).
      rsl_rl ships 1.0 for the clip; the spec's 0.5 wins.

    These are starting points, tuned once per task family on its dense sibling (spec 5.5).
    """

    gamma: float
    lam: float
    clip: float = 0.2
    epochs: int
    minibatch_size: int
    lr: float
    ent_coef: float
    vf_coef: float
    max_grad_norm: float = 0.5
    adam_eps: float = 1e-5
    target_kl: float | None
    kl_stop_factor: float = 1.5
    kl_policy: KLPolicy = "stop"
    lr_min: float = 1e-5
    lr_max: float = 1e-2
    lr_factor: float = 1.5

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.minibatch_size <= 0:
            raise ValueError(
                f"epochs and minibatch_size must be positive, got {self.epochs}, {self.minibatch_size}"
            )
        if not (0.0 <= self.gamma <= 1.0 and 0.0 <= self.lam <= 1.0):
            raise ValueError(
                f"gamma and lam must be in [0, 1], got {self.gamma}, {self.lam}"
            )
        if self.lr <= 0 or self.clip <= 0 or self.max_grad_norm <= 0:
            raise ValueError("lr, clip and max_grad_norm must be positive")
        if self.target_kl is not None and self.target_kl <= 0:
            raise ValueError(
                f"target_kl must be positive or None, got {self.target_kl}"
            )
        if self.kl_stop_factor <= 0:
            raise ValueError(
                f"kl_stop_factor must be positive, got {self.kl_stop_factor}"
            )
        if self.kl_policy not in _KL_POLICIES:
            raise ValueError(
                f"kl_policy must be one of {_KL_POLICIES}, got {self.kl_policy!r}"
            )
        if self.kl_policy != "off" and self.target_kl is None:
            raise ValueError(
                f"kl_policy {self.kl_policy!r} needs a target_kl; set one, or use "
                "kl_policy 'off' for no KL rule"
            )
        if not 0.0 < self.lr_min <= self.lr_max:
            raise ValueError(
                f"need 0 < lr_min <= lr_max, got lr_min {self.lr_min}, lr_max {self.lr_max}"
            )
        if self.lr_factor <= 1.0:
            raise ValueError(f"lr_factor must be above 1, got {self.lr_factor}")
        if self.kl_policy == "adaptive_lr" and not (
            self.lr_min <= self.lr <= self.lr_max
        ):
            raise ValueError(
                f"kl_policy 'adaptive_lr' starts from lr {self.lr}, outside "
                f"[lr_min, lr_max] = [{self.lr_min}, {self.lr_max}]"
            )


START_CONFIG = PPOConfig(
    gamma=0.99,
    lam=0.95,
    epochs=5,
    minibatch_size=24_576,
    lr=1e-3,
    ent_coef=0.01,
    vf_coef=1.0,
    target_kl=0.01,
)


@dataclass(frozen=True)
class Batch:
    """One rollout. `obs` `(T, N, obs_dim)` (already normalised), `actions` `(T, N, act_dim)`
    (unclipped samples), the rest `(T, N)`."""

    obs: Tensor
    actions: Tensor
    logp: Tensor
    values: Tensor
    advantages: Tensor
    returns: Tensor


def _explained_variance(values: Tensor, returns: Tensor) -> float:
    """1 - Var(R - V) / Var(R); NaN when the returns are constant (undefined)."""
    var_r = returns.var(unbiased=False)
    return float(1.0 - (returns - values).var(unbiased=False) / var_r)


def _first_non_finite_parameter(model: ActorCritic) -> str | None:
    for name, p in model.named_parameters():
        if not bool(torch.isfinite(p).all()):
            return name
    return None


def _adapted_lr(lr: float, kl: float, cfg: PPOConfig) -> float:
    """rsl_rl's rule (`PPOConfig`, kl_policy `adaptive_lr`): the rate after a minibatch whose
    approximate KL was `kl`."""
    if cfg.target_kl is None:  # PPOConfig refuses adaptive_lr without one
        raise RuntimeError("kl_policy 'adaptive_lr' with no target_kl")
    if kl > 2.0 * cfg.target_kl:
        lr /= cfg.lr_factor
    elif 0.0 < kl < 0.5 * cfg.target_kl:  # rsl_rl: a KL of exactly 0 raises nothing
        lr *= cfg.lr_factor
    return min(max(lr, cfg.lr_min), cfg.lr_max)


def _set_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for group in opt.param_groups:
        group["lr"] = lr


# A standalone call does not know the run's iteration or step count: -1 marks them unknown.
_NO_RUN_CONTEXT: Final[Mapping[str, float | int | str]] = MappingProxyType(
    {"iteration": -1, "env_steps": -1}
)


def ppo_update(
    model: ActorCritic,
    opt: torch.optim.Optimizer,
    batch: Batch,
    cfg: PPOConfig,
    *,
    context: Mapping[str, float | int | str] = _NO_RUN_CONTEXT,
) -> dict[str, float]:
    """`cfg.epochs` passes over the batch in `N*T // minibatch_size` shuffled minibatches.

    Advantages are normalised once over the whole batch. Samples left over after the last
    full minibatch are skipped in that epoch (a fresh permutation each epoch). Each minibatch's
    k3 approximate KL to the rollout policy is read once (one scalar per minibatch, not per env
    step) and used as `cfg.kl_policy` says (`PPOConfig`):

    - `stop`: the update stops at the first minibatch whose KL exceeds
      `kl_stop_factor * target_kl`, without stepping on it;
    - `adaptive_lr`: each minibatch's KL sets the rate in every `opt.param_groups` entry
      before that minibatch's step, as rsl_rl 5.5.2 `algorithms/ppo.py` `update()` does
      (lines 241-266 adapt, line 311 steps): divided by `lr_factor` above 2 x target_kl,
      multiplied when 0 < KL < 0.5 x target_kl, clamped to [lr_min, lr_max]. It is set after
      the gradient check, so a refused step leaves the rate as it was. The rate lives in the
      optimizer, so it carries over to the next update of the run; this function never
      resets it;
    - `off`: every planned minibatch steps.

    Under `stop` and `off` the lr is left as the caller set it.
    Returns means over the minibatches stepped on of the losses, clip fraction and entropy;
    `approx_kl` also includes the minibatch that triggered a stop (as SB3 does), so the event is
    visible. `kl_stopped` is 1.0 if the stop fired, else 0.0; `n_minibatches` counts optimizer
    steps taken and `n_minibatches_planned` those planned (`epochs * N*T // minibatch_size`);
    `lr` is the optimizer's rate after the update. `explained_var` is of the rollout values.

    NaN guard (spec section 7), per minibatch, each raising `NonFiniteError` with `context`
    (the run's iteration, step count and state) plus `what`, the `epoch`, the `minibatch`
    within it, `optimizer_steps` (steps this update took before it) and the current
    `max_log_std`:

    - `parameters` (with `parameter`, the first bad one's name): torch's `Normal` rejected
      the policy while a parameter is non-finite (torch's ValueError is the cause; any other
      ValueError propagates as it was);
    - `policy_loss`, then `value_loss`: checked before any KL rule (under every policy) and
      the backward pass, in the same host read as the KL;
    - `gradients`: the global gradient norm is non-finite, read before `opt.step()`.

    The bad minibatch is never stepped on, so it changes neither the parameters nor the Adam
    state; the minibatches before it did step, and those steps stay.
    """
    t, n = batch.advantages.shape
    total = t * n
    if cfg.minibatch_size > total:
        raise ValueError(
            f"minibatch_size {cfg.minibatch_size} exceeds the batch of {total}"
        )
    obs = batch.obs.reshape(total, -1)
    actions = batch.actions.reshape(total, -1)
    old_logp = batch.logp.reshape(total)
    returns = batch.returns.reshape(total)
    adv = batch.advantages.reshape(total)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    num_minibatches = total // cfg.minibatch_size

    sums = torch.zeros(4, device=adv.device)  # policy, value, entropy, clip_frac
    kl_sum = torch.zeros((), device=adv.device)
    kl_threshold = (
        cfg.kl_stop_factor * cfg.target_kl
        if cfg.kl_policy == "stop" and cfg.target_kl is not None
        else None
    )
    steps = 0
    stop = False

    def non_finite(what: str, epoch: int, k: int, **extra: str) -> NonFiniteError:
        return NonFiniteError(
            {
                **context,
                "what": what,
                "epoch": epoch,
                "minibatch": k,
                "optimizer_steps": steps,
                "max_log_std": float(model.log_std.detach().max()),
                **extra,
            }
        )

    for epoch in range(cfg.epochs):
        perm = torch.randperm(total, device=adv.device)
        for k in range(num_minibatches):
            idx = perm[k * cfg.minibatch_size : (k + 1) * cfg.minibatch_size]
            try:
                logp, entropy, value = model.evaluate(obs[idx], actions[idx])
            except ValueError as e:
                bad = _first_non_finite_parameter(model)
                if bad is None:
                    raise
                raise non_finite("parameters", epoch, k, parameter=bad) from e
            log_ratio = logp - old_logp[idx]
            ratio = log_ratio.exp()
            a = adv[idx]
            policy_loss = -torch.min(
                ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a
            ).mean()
            value_loss = (value - returns[idx]).square().mean()
            with torch.no_grad():
                approx_kl = ((ratio - 1) - log_ratio).mean()
                # One host read per minibatch: the KL stop and the loss guard together.
                kl, policy_ok, value_ok = torch.stack(
                    [
                        approx_kl,
                        torch.isfinite(policy_loss).float(),
                        torch.isfinite(value_loss).float(),
                    ]
                ).tolist()
            # Before the KL stop: a non-finite ratio gives an inf KL, which must not end the
            # update as an ordinary stop.
            if not (policy_ok and value_ok):
                raise non_finite(
                    "policy_loss" if not policy_ok else "value_loss", epoch, k
                )
            kl_sum += approx_kl
            if kl_threshold is not None and kl > kl_threshold:
                stop = True
                break
            entropy_mean = entropy.mean()
            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy_mean
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.max_grad_norm
            )
            if not bool(torch.isfinite(grad_norm)):  # one host read per step taken
                raise non_finite("gradients", epoch, k)
            # rsl_rl: this minibatch already steps at the adapted rate.
            if cfg.kl_policy == "adaptive_lr":
                _set_lr(opt, _adapted_lr(float(opt.param_groups[0]["lr"]), kl, cfg))
            opt.step()
            with torch.no_grad():
                clip_frac = ((ratio - 1).abs() > cfg.clip).float().mean()
                sums += torch.stack(
                    [policy_loss, value_loss, entropy_mean, clip_frac]
                ).detach()
            steps += 1
        if stop:
            break

    means = (sums / max(steps, 1)).tolist()
    kl_count = steps + int(stop)
    return {
        "policy_loss": means[0],
        "value_loss": means[1],
        "entropy": means[2],
        "clip_frac": means[3],
        "approx_kl": float(kl_sum) / max(kl_count, 1),
        "explained_var": _explained_variance(batch.values, batch.returns),
        "kl_stopped": float(stop),
        "n_minibatches": float(steps),
        "n_minibatches_planned": float(cfg.epochs * num_minibatches),
        "lr": float(opt.param_groups[0]["lr"]),
    }
