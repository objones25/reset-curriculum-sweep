import math

import pytest
import torch
from torch import Tensor, nn

from resetsweep.scores import SCORES
from resetsweep.scores.side_models import RND, StepDistance, SuccessClassifier, band_lp
from resetsweep.types import RolloutStats

CAP = 40


def _ids(n: int = CAP) -> torch.Tensor:
    return torch.arange(n)


def _clusters(seed: int = 0) -> torch.Tensor:
    """ICs 0-19 near (-2, -2), ICs 20-39 near (+2, +2)."""
    gen = torch.Generator().manual_seed(seed)
    centre = torch.cat([-2 * torch.ones(20, 2), 2 * torch.ones(20, 2)])
    return centre + 0.3 * torch.randn(CAP, 2, generator=gen)


def _auc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    return (pos[:, None] > neg[None, :]).float().mean().item()


def _classifier(*, capacity: int = CAP, **kw: object) -> SuccessClassifier:
    return SuccessClassifier(capacity=capacity, device="cpu", **kw)  # type: ignore[arg-type]


def _rnd(*, capacity: int = CAP, **kw: object) -> RND:
    return RND(capacity=capacity, device="cpu", **kw)  # type: ignore[arg-type]


FEATS = torch.randn(64, 5, generator=torch.Generator().manual_seed(1))


def _stats(
    n: int, *, features: Tensor | None = None, filled: Tensor | None = None
) -> RolloutStats:
    """One rollout row that starts from every IC `0..n-1`, with `(n, 5)` start features;
    `filled` is the `(n,)` filled-row mask (None: every row is filled)."""
    if features is None:
        features = torch.randn(n, 5, generator=torch.Generator().manual_seed(2))
    zeros = torch.zeros(1, n)
    return RolloutStats(
        ic_ids=torch.arange(n).unsqueeze(0),
        adv=zeros,
        returns=zeros,
        values=zeros,
        start_obs=torch.zeros(n, 1),
        critic=lambda obs: obs[:, 0],
        start_features=features,
        start_filled=filled,
    )


def _first_layer(model: SuccessClassifier | RND) -> nn.Module:
    net = model._net if isinstance(model, SuccessClassifier) else model._predictor  # pyright: ignore[reportPrivateUsage] # the test spies on the network input
    assert net is not None
    return net[0]


def _spy_first_layer(model: SuccessClassifier | RND, seen: list[Tensor]) -> None:
    """Append every input of the model's (trained) first layer to `seen`."""

    def hook(module: nn.Module, args: tuple[Tensor, ...]) -> None:
        del module
        seen.append(args[0].detach().clone())

    _first_layer(model).register_forward_pre_hook(hook)


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def test_band_lp_is_one_inside_band_and_falls_off_linearly() -> None:
    p = torch.tensor([0.3, 0.5, 0.7, 0.15, 0.85, 0.0, 1.0])
    lp = band_lp(p, (0.3, 0.7))
    assert lp.tolist() == pytest.approx([1.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0])


def test_classifier_flat_before_first_success(make_stats, make_outcomes) -> None:
    score = _classifier()
    score.record(make_outcomes([(i, False, 0.0) for i in range(CAP)]))
    score.observe_rollout(
        make_stats(ic_ids=[list(range(CAP))], start_features=_clusters())
    )
    lp, trusted = score.values(_ids())
    assert not trusted.any()
    assert torch.unique(lp).numel() == 1


def test_classifier_trusted_after_first_success(make_stats, make_outcomes) -> None:
    score = _classifier()
    score.record(make_outcomes([(0, True, 1.0)]))
    score.observe_rollout(
        make_stats(ic_ids=[list(range(CAP))], start_features=_clusters())
    )
    _, trusted = score.values(_ids())
    assert trusted.all()


def test_classifier_learns_separable_success(make_stats, make_outcomes) -> None:
    score = _classifier(steps_per_update=200)
    score.record(make_outcomes([(i, i >= 20, 0.0) for i in range(CAP)]))
    score.observe_rollout(
        make_stats(ic_ids=[list(range(CAP))], start_features=_clusters())
    )
    p = score.success_prob(_ids())
    assert _auc(p[20:], p[:20]) > 0.9


def test_classifier_ignores_task_start_and_partial_rows(
    make_stats, make_outcomes
) -> None:
    score = _classifier()
    score.record(make_outcomes([(0, True, 1.0), (-1, True, 1.0)], full=[False, True]))
    score.observe_rollout(
        make_stats(ic_ids=[list(range(CAP))], start_features=_clusters())
    )
    _, trusted = score.values(_ids())
    assert not trusted.any()


def test_classifier_rejects_wrong_feature_rows(make_stats) -> None:
    score = _classifier()
    with pytest.raises(ValueError, match="start_features"):
        score.observe_rollout(make_stats(ic_ids=[[0]], start_features=_clusters()[:5]))


def test_classifier_rejects_out_of_range_rollout_ids(make_stats) -> None:
    score = _classifier()
    with pytest.raises(ValueError, match="ic_ids"):
        score.observe_rollout(make_stats(ic_ids=[[CAP]], start_features=_clusters()))


def test_rnd_error_higher_for_unseen_region(make_stats) -> None:
    score = RND(capacity=CAP, device="cpu", steps_per_update=300)
    # Only ICs 0-19 (region A) are ever started from; region B stays unseen.
    score.observe_rollout(
        make_stats(ic_ids=[list(range(20))], start_features=_clusters())
    )
    lp, trusted = score.values(_ids())
    assert trusted.all()
    assert lp[20:].mean() > 3 * lp[:20].mean()


def test_rnd_untrusted_before_first_rollout() -> None:
    score = RND(capacity=CAP, device="cpu")
    lp, trusted = score.values(_ids())
    assert not trusted.any()
    assert lp.tolist() == [0.0] * CAP


def test_step_distance_embeds_consecutive_closer_than_far(make_stats) -> None:
    score = StepDistance(capacity=CAP, device="cpu", steps_per_update=300)
    t = torch.arange(200, dtype=torch.float32)
    path = torch.stack([0.05 * t, torch.sin(0.05 * t)], dim=1)
    score.observe_transitions(path[:-1], path[1:])
    z = score.embed(path)
    assert z.shape == (200, 16)
    near = (z[1:] - z[:-1]).norm(dim=1).mean()
    far = (z[100:] - z[:-100]).norm(dim=1).mean()
    assert far > 2 * near


def test_step_distance_rejects_mismatched_pairs() -> None:
    score = StepDistance(capacity=CAP, device="cpu")
    with pytest.raises(ValueError, match="same shape"):
        score.observe_transitions(torch.zeros(4, 2), torch.zeros(3, 2))


@pytest.mark.parametrize("name", ["success_classifier", "rnd", "step_distance"])
def test_side_models_are_registered(name: str) -> None:
    assert name in SCORES.names()


def test_side_models_report_wall_ms(make_stats, make_outcomes) -> None:
    clf = _classifier(steps_per_update=5)
    rnd = RND(capacity=CAP, device="cpu", steps_per_update=5)
    sd = StepDistance(capacity=CAP, device="cpu", steps_per_update=5)
    m = clf.extra_metrics()
    assert set(m) == {"wall_ms_per_update", "loss"}
    assert m["wall_ms_per_update"] == 0.0
    assert math.isnan(m["loss"])
    clf.record(make_outcomes([(0, True, 1.0)]))
    stats = make_stats(ic_ids=[[0]], start_features=_clusters())
    clf.observe_rollout(stats)
    rnd.observe_rollout(stats)
    sd.observe_transitions(_clusters()[:-1], _clusters()[1:])
    for model in (clf, rnd, sd):
        assert model.extra_metrics()["wall_ms_per_update"] > 0.0


# --- task 18: lasting trust, standardised features, logged loss (spec 5.6) ----------------


def test_classifier_trust_survives_forgetting_every_ic(make_outcomes):
    s = _classifier(capacity=8)
    s.record(make_outcomes(ic_ids=[0], success=[True]))
    s.observe_rollout(_stats(8))
    s.forget(torch.arange(8))
    assert bool(s.values(torch.arange(8))[1].all())


def test_classifier_is_untrusted_before_any_success(make_outcomes):
    s = _classifier(capacity=8)
    s.record(make_outcomes(ic_ids=[0], success=[False]))
    s.observe_rollout(_stats(8))
    assert not bool(s.values(torch.arange(8))[1].any())


@pytest.mark.parametrize("make", [_classifier, _rnd])
def test_side_models_see_standardised_features(make):
    s = make(capacity=64)
    seen = []
    feats = 1000.0 + 500.0 * torch.randn(
        64, 5, generator=torch.Generator().manual_seed(0)
    )
    for _ in range(3):
        s.observe_rollout(_stats(64, features=feats))
    _spy_first_layer(s, seen)
    s.observe_rollout(_stats(64, features=feats))
    x = seen[-1]
    assert x.mean().abs() < 0.1 and 0.8 < x.std() < 1.2


@pytest.mark.parametrize("make", [_classifier, _rnd])
def test_standardisation_includes_the_current_batch(make) -> None:
    # Timing choice: the running stats are updated with this rollout's features first, then
    # they standardise it, so even the very first rollout trains on standardised input.
    s = make(capacity=64, steps_per_update=1)
    feats = 1000.0 + 500.0 * torch.randn(
        64, 5, generator=torch.Generator().manual_seed(0)
    )
    s.observe_rollout(_stats(64, features=torch.randn(64, 5)))  # builds the net
    seen: list[Tensor] = []
    _spy_first_layer(s, seen)
    s.observe_rollout(_stats(64, features=feats))
    # Stats over both batches: the shifted batch's columns sit near +1 standard deviation,
    # far from the ~1000 / ~(1000 / 500) they would show with the stats from before it.
    x = seen[-1]
    assert 0.5 < x.mean().item() < 1.5
    assert x.abs().max().item() < 5.0


@pytest.mark.parametrize("make", [_classifier, _rnd])
def test_a_constant_feature_column_standardises_to_zero(make) -> None:
    s = make(capacity=64, steps_per_update=2)
    gen = torch.Generator().manual_seed(3)
    seen: list[Tensor] = []
    for i in range(3):
        feats = torch.randn(64, 5, generator=gen)
        feats[:, 2] = 1000.1  # constant across every rollout: zero variance
        s.observe_rollout(_stats(64, features=feats))
        if i == 0:
            _spy_first_layer(s, seen)
    x = seen[-1]
    assert torch.isfinite(x).all()
    assert x[:, 2].abs().max().item() == 0.0
    lp, _ = s.values(torch.arange(64))
    assert torch.isfinite(lp).all()


@pytest.mark.parametrize("make", [_classifier, _rnd])
@pytest.mark.parametrize("value", [0.1, 3.3, 50.0, 1000.1, -7.77])
def test_constant_columns_of_any_magnitude_standardise_to_zero(make, value) -> None:
    s = make(capacity=40, steps_per_update=1)
    gen = torch.Generator().manual_seed(5)
    seen: list[Tensor] = []
    for i in range(3):
        feats = torch.randn(40, 5, generator=gen)
        feats[:, 1] = value
        s.observe_rollout(_stats(40, features=feats))
        if i == 0:
            _spy_first_layer(s, seen)
    assert seen[-1][:, 1].abs().max().item() == 0.0


@pytest.mark.parametrize("make", [_classifier, _rnd])
def test_a_small_but_real_spread_is_not_zeroed(make) -> None:
    # Mean 50, std 1e-4: above float32 rounding noise (~8 eps * 50 = 5e-5), so a real feature.
    s = make(capacity=64, steps_per_update=1)
    gen = torch.Generator().manual_seed(6)
    feats = torch.randn(64, 5, generator=gen)
    feats[:, 3] = 50.0 + 1e-4 * torch.randn(64, generator=gen)
    s.observe_rollout(_stats(64, features=feats))  # builds the net; same batch twice
    seen: list[Tensor] = []
    _spy_first_layer(s, seen)
    s.observe_rollout(_stats(64, features=feats))
    col = seen[-1][:, 3]
    assert col.abs().max().item() > 0.0
    assert col.std().item() > 0.1


@pytest.mark.parametrize("make", [_classifier, _rnd])
def test_unfilled_rows_do_not_move_the_feature_stats(make) -> None:
    # Unfilled IC slots hold zeros (methods/base.py ic_states): a half-filled table must
    # standardise like the filled rows alone, and the unfilled rows are still standardised.
    gen = torch.Generator().manual_seed(7)
    filled_feats = [5.0 + 2.0 * torch.randn(32, 5, generator=gen) for _ in range(3)]
    inputs: list[Tensor] = []
    for half in (True, False):
        torch.manual_seed(0)
        cap = 64 if half else 32
        s = make(capacity=cap, steps_per_update=1)
        seen: list[Tensor] = []
        for i, f in enumerate(filled_feats):
            if half:
                feats = torch.cat([f, torch.zeros(32, 5)])
                stats = _stats(64, features=feats, filled=torch.arange(64) < 32)
            else:
                stats = _stats(32, features=f)
            s.observe_rollout(stats)
            if i == 0:
                _spy_first_layer(s, seen)
        inputs.append(seen[-1])
    half_x, alone_x = inputs
    assert torch.allclose(half_x[:32], alone_x, atol=1e-5)
    # the zero rows are standardised with the filled rows' stats: about -5 / 2 per column
    assert torch.allclose(half_x[32:], half_x[32:33].expand(32, 5))
    assert half_x[32:].mean().item() < -1.5


@pytest.mark.parametrize("make", [_classifier, _rnd])
def test_a_rollout_with_no_filled_rows_leaves_the_stats_alone(make) -> None:
    s = make(capacity=8, steps_per_update=1)
    s.observe_rollout(_stats(8, filled=torch.zeros(8, dtype=torch.bool)))
    seen: list[Tensor] = []
    _spy_first_layer(s, seen)
    feats = 1000.0 + torch.randn(8, 5, generator=torch.Generator().manual_seed(8))
    s.observe_rollout(_stats(8, features=feats))
    x = seen[-1]
    assert torch.isfinite(x).all()
    assert (
        x.mean().abs().item() < 0.1
    )  # stats from this batch only, not from the empty one


@pytest.mark.parametrize("make", [_classifier, _rnd])
def test_scoring_does_not_update_the_feature_stats(make, make_outcomes) -> None:
    # Only rollout features move the running stats: `values` / `success_prob` (the scoring,
    # eval-like path) must leave them alone. Twin models, one scored between rollouts.
    gen = torch.Generator().manual_seed(4)
    batches = [3.0 * i + torch.randn(64, 5, generator=gen) for i in range(3)]
    inputs: list[list[Tensor]] = []
    for score_between in (False, True):
        torch.manual_seed(0)
        s = make(capacity=64, steps_per_update=1)
        s.record(make_outcomes(ic_ids=[0], success=[True]))
        seen: list[Tensor] = []
        for i, feats in enumerate(batches):
            s.observe_rollout(_stats(64, features=feats))
            if i == 0:
                _spy_first_layer(s, seen)
            if score_between:
                n_seen = len(seen)
                for _ in range(5):
                    s.values(torch.arange(64))
                del seen[n_seen:]  # keep the training inputs only
        inputs.append(seen)
    assert len(inputs[0]) == len(inputs[1]) > 0
    for a, b in zip(inputs[0], inputs[1], strict=True):
        assert torch.equal(a, b)


def test_rnd_loss_is_logged_and_falls_on_fixed_features():
    s = _rnd(capacity=64)
    losses = []
    for _ in range(5):
        s.observe_rollout(_stats(64, features=FEATS))
        losses.append(s.extra_metrics()["loss"])
    assert all(math.isfinite(x) for x in losses) and losses[-1] < losses[0]


def test_classifier_loss_is_logged(make_outcomes) -> None:
    s = _classifier(capacity=8)
    assert math.isnan(s.extra_metrics()["loss"])
    s.record(make_outcomes(ic_ids=[0, 1], success=[True, False]))
    assert math.isnan(s.extra_metrics()["loss"])  # recording is not training
    s.observe_rollout(_stats(8))
    loss = s.extra_metrics()["loss"]
    assert math.isfinite(loss) and loss > 0.0


def test_rnd_loss_is_nan_before_training() -> None:
    assert math.isnan(_rnd().extra_metrics()["loss"])


def test_step_distance_loss_is_logged_and_falls_on_fixed_pairs():  # review 1 coverage gap 1
    # the encoder's init and the push-apart randperm (StepDistance.observe_transitions) use torch's global RNG
    torch.manual_seed(0)
    m = SCORES.construct("step_distance", capacity=8, device="cpu")
    assert isinstance(m, StepDistance)  # for the type checker
    losses = []
    assert math.isnan(m.extra_metrics()["loss"])
    a = torch.randn(64, 5, generator=torch.Generator().manual_seed(0))
    b = a + 0.01
    for _ in range(5):
        m.observe_transitions(a, b)
        losses.append(m.extra_metrics()["loss"])
    assert all(math.isfinite(x) for x in losses) and losses[-1] < losses[0]
