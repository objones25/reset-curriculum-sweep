"""`PPOConfig.kl_policy` (spec section 7, defect 17): `stop` (the default, today's rule),
`adaptive_lr` (rsl_rl's schedule) and `off`, and the step counts `ppo_update` reports.

Every test builds its optimizer at the config's own lr (`_tiny(cfg)`): the run builds its Adam
at `spec.ppo.lr` once, and `ppo_update` never resets it, so the lr a test starts from is the
one the optimizer holds.
"""

from dataclasses import replace

import pytest
import torch

from resetsweep.ppo.networks import ActorCritic
from resetsweep.ppo.update import (
    Batch,
    PPOConfig,
    _adapted_lr,  # pyright: ignore[reportPrivateUsage] # the rule itself, without a model
    ppo_update,
)
from resetsweep.types import NonFiniteError

OBS_DIM = 3
ACT_DIM = 2
T, N = 4, 16
# 64 samples / 32 = 2 minibatches per epoch. A small target_kl, so one step at lr 1e-2 already
# moves the policy past 2 x target_kl, while at lr 1e-7 the policy barely moves.
CFG = PPOConfig(
    gamma=0.99,
    lam=0.95,
    epochs=2,
    minibatch_size=32,
    lr=1e-3,
    ent_coef=0.0,
    vf_coef=1.0,
    target_kl=1e-4,
)
N_MB = T * N // CFG.minibatch_size


def _batch(model: ActorCritic, *, seed: int) -> Batch:
    gen = torch.Generator().manual_seed(seed)
    obs = torch.randn(T, N, OBS_DIM, generator=gen)
    action, logp, value = model.act(obs)
    advantages = action[..., 0].sign() + 0.1 * torch.randn(T, N, generator=gen)
    return Batch(
        obs=obs,
        actions=action,
        logp=logp,
        values=value,
        advantages=advantages,
        returns=obs.sum(dim=-1),
    )


def _tiny(
    cfg: PPOConfig, *, moved: bool = True
) -> tuple[ActorCritic, torch.optim.Optimizer, Batch]:
    """A small model, its Adam at `cfg.lr` (no update yet) and a batch. With `moved` the
    model is nudged off the policy that collected the batch (each parameter by about 1e-3), as
    the policy is at every minibatch of an update but its first, so every minibatch's KL is
    small but above 0; without it, the first minibatch's KL is exactly 0."""
    torch.manual_seed(0)
    model = ActorCritic(OBS_DIM, ACT_DIM, hidden=(8,))
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=cfg.adam_eps)
    batch = _batch(model, seed=4)
    if moved:
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1e-3 * torch.randn_like(p))
    return model, opt, batch


def test_off_takes_every_planned_step() -> None:
    cfg = replace(CFG, kl_policy="off", lr=1.0)  # a huge lr: KL far above target
    stats = ppo_update(*_tiny(cfg), cfg)
    assert (
        stats["kl_stopped"] == 0.0
        and stats["n_minibatches"]
        == stats["n_minibatches_planned"]
        == CFG.epochs * N_MB
    )


def test_stop_is_unchanged() -> None:
    cfg = replace(CFG, lr=1.0)
    stats = ppo_update(*_tiny(cfg), cfg)
    assert (
        stats["kl_stopped"] == 1.0
        and stats["n_minibatches"] < stats["n_minibatches_planned"]
    )


def test_adaptive_lr_lowers_the_rate_and_does_not_stop() -> None:
    cfg = replace(CFG, kl_policy="adaptive_lr", lr=1e-2)
    model, opt, batch = _tiny(cfg)
    stats = ppo_update(model, opt, batch, cfg)
    assert (
        stats["kl_stopped"] == 0.0
        and stats["n_minibatches"] == stats["n_minibatches_planned"]
    )
    assert cfg.lr_min <= stats["lr"] < 1e-2 and opt.param_groups[0]["lr"] == stats["lr"]


def test_adaptive_lr_raises_the_rate_when_the_policy_barely_moves() -> None:
    cfg = replace(CFG, kl_policy="adaptive_lr", lr=1e-7, lr_min=1e-8)
    model, opt, batch = _tiny(cfg)
    assert 1e-7 < ppo_update(model, opt, batch, cfg)["lr"] <= cfg.lr_max


def test_the_rate_stays_inside_its_bounds() -> None:
    # lr == lr_max with a policy that barely moves: every minibatch asks for more, none gets it.
    top = replace(CFG, kl_policy="adaptive_lr", lr=1e-6, lr_min=1e-8, lr_max=1e-6)
    assert ppo_update(*_tiny(top), top)["lr"] == 1e-6
    # lr == lr_min with a huge rate: every minibatch past the first asks for less.
    bottom = replace(CFG, kl_policy="adaptive_lr", lr=1.0, lr_min=1.0, lr_max=2.0)
    assert ppo_update(*_tiny(bottom), bottom)["lr"] == 1.0


def test_adaptive_lr_follows_the_rsl_rl_rule_per_minibatch() -> None:
    # 4 minibatches at lr 1e-7: each KL is above 0 and far below 0.5 x target_kl, so each
    # multiplies the rate by lr_factor once, and steps at the new rate (rsl_rl sets the rate
    # before the minibatch's step).
    cfg = replace(CFG, kl_policy="adaptive_lr", lr=1e-7, lr_min=1e-8)
    model, opt, batch = _tiny(cfg)
    seen: list[float] = []
    opt.register_step_pre_hook(lambda o, *_: seen.append(o.param_groups[0]["lr"]))

    stats = ppo_update(model, opt, batch, cfg)

    want = [1e-7 * cfg.lr_factor ** (k + 1) for k in range(4)]
    assert seen == pytest.approx(want, rel=1e-12)
    assert stats["lr"] == pytest.approx(want[-1], rel=1e-12)


def test_a_kl_of_exactly_zero_leaves_the_rate_alone() -> None:
    # rsl_rl raises the rate only for 0 < KL < 0.5 x target_kl. The first minibatch of every
    # update sees the rollout policy itself (KL 0), so without this every update would raise
    # the rate once whatever the policy did. At lr 1e-7 the unmoved model's KL stays 0.
    cfg = replace(CFG, kl_policy="adaptive_lr", lr=1e-7, lr_min=1e-8)
    model, opt, batch = _tiny(cfg, moved=False)
    stats = ppo_update(model, opt, batch, cfg)
    assert stats["approx_kl"] == 0.0  # guard: every minibatch's KL was exactly 0
    assert stats["lr"] == 1e-7


def test_the_adapted_rate_carries_over_to_the_next_update() -> None:
    cfg = replace(CFG, kl_policy="adaptive_lr", lr=1e-7, lr_min=1e-8)
    model, opt, batch = _tiny(cfg)
    first = ppo_update(model, opt, batch, cfg)["lr"]
    second = ppo_update(model, opt, batch, cfg)["lr"]
    assert first == pytest.approx(1e-7 * cfg.lr_factor**4, rel=1e-12)
    assert second == pytest.approx(1e-7 * cfg.lr_factor**8, rel=1e-12)


def test_adaptive_lr_is_deterministic() -> None:
    cfg = replace(CFG, kl_policy="adaptive_lr", lr=1e-2)
    a = ppo_update(*_tiny(cfg), cfg)
    b = ppo_update(*_tiny(cfg), cfg)
    assert a == b


@pytest.mark.parametrize("policy", ["stop", "off"])
def test_a_fixed_rate_policy_leaves_the_lr_alone(policy: str) -> None:
    cfg = replace(CFG, kl_policy=policy, lr=1e-2)  # pyright: ignore[reportArgumentType] # a KLPolicy
    model, opt, batch = _tiny(cfg)
    assert ppo_update(model, opt, batch, cfg)["lr"] == 1e-2
    assert opt.param_groups[0]["lr"] == 1e-2


def test_off_ignores_target_kl() -> None:
    a = replace(CFG, kl_policy="off", lr=1.0)
    b = replace(a, target_kl=None)
    assert ppo_update(*_tiny(a), a) == ppo_update(*_tiny(b), b)


@pytest.mark.parametrize("policy", ["stop", "adaptive_lr", "off"])
def test_a_non_finite_loss_halts_under_every_kl_policy(policy: str) -> None:
    # Ratio inf, KL inf: the guard comes before any KL logic, so no stop and no lr change.
    cfg = replace(CFG, kl_policy=policy)  # pyright: ignore[reportArgumentType] # a KLPolicy
    model, opt, batch = _tiny(cfg)
    batch = replace(batch, logp=torch.full_like(batch.logp, -500.0))

    with pytest.raises(NonFiniteError) as e:
        ppo_update(model, opt, batch, cfg)

    assert e.value.diagnosis["what"] == "policy_loss"
    assert opt.param_groups[0]["lr"] == cfg.lr


@pytest.mark.parametrize(
    "bad",
    [
        {"kl_policy": "stop", "target_kl": None},
        {"kl_policy": "adaptive_lr", "target_kl": None},
        {"lr_min": 1e-2, "lr_max": 1e-3},
        {"lr_factor": 1.0},
        {"kl_policy": "nope"},
        {"lr_min": 0.0},
        {"kl_policy": "adaptive_lr", "lr": 1.0},  # outside [lr_min, lr_max]
    ],
)
def test_config_rejects(bad: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        replace(CFG, **bad)  # pyright: ignore[reportArgumentType] # test-only kwargs bag


def test_the_config_names_what_stop_and_adaptive_lr_need() -> None:
    with pytest.raises(ValueError, match="target_kl.*kl_policy 'off'"):
        replace(CFG, target_kl=None)


# target_kl 0.01: lower above 0.02, raise for 0 < KL < 0.005, hold otherwise (the edges hold).
_RULE = replace(CFG, kl_policy="adaptive_lr", target_kl=0.01)


@pytest.mark.parametrize(
    ("kl", "lr", "want"),
    [
        (0.0201, 1e-3, 1e-3 / 1.5),  # above 2 x target_kl: lowered
        (0.02, 1e-3, 1e-3),  # exactly 2 x target_kl: held
        (0.01, 1e-3, 1e-3),  # at the target: held
        (0.005, 1e-3, 1e-3),  # exactly 0.5 x target_kl: held
        (0.0049, 1e-3, 1e-3 * 1.5),  # below 0.5 x target_kl: raised
        (0.0, 1e-3, 1e-3),  # exactly 0: held (rsl_rl's kl_mean > 0.0)
        (0.0049, 8e-3, 1e-2),  # raised past lr_max: clamped to it
        (0.0201, 1.2e-5, 1e-5),  # lowered past lr_min: clamped to it
        (0.0049, 1e-2, 1e-2),  # at lr_max, asked to rise: stays
        (0.0201, 1e-5, 1e-5),  # at lr_min, asked to fall: stays
    ],
)
def test_the_adaptive_rule_and_its_thresholds(
    kl: float, lr: float, want: float
) -> None:
    assert _adapted_lr(lr, kl, _RULE) == pytest.approx(want, rel=1e-12)
