import inspect

import pytest
import torch

from resetsweep.scores import SCORES
from resetsweep.scores.base import RANK_BETA_DEFAULT, BaseScore


class _Fixed(BaseScore):
    def __init__(self, lp: torch.Tensor) -> None:
        self._lp = lp
        self._capacity = lp.numel()

    def values(self, ic_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._lp[ic_ids], torch.ones_like(ic_ids, dtype=torch.bool)


def test_tied_scores_get_equal_probability() -> None:
    p = _Fixed(torch.tensor([0.5, 0.9, 0.5, 0.2])).probs(torch.arange(4))
    assert p[0] == p[2]
    assert p[1] > p[0] > p[3]
    assert p.sum() == pytest.approx(1.0)
    # ranks 2.5, 1, 2.5, 4
    assert p.tolist() == pytest.approx([0.4 / 2.05, 1 / 2.05, 0.4 / 2.05, 0.25 / 2.05])


def test_all_equal_scores_give_a_uniform_draw() -> None:
    p = _Fixed(torch.zeros(1024)).probs(torch.arange(1024))
    assert torch.allclose(p, torch.full((1024,), 1 / 1024))


def test_the_top_slot_cannot_take_the_table() -> None:
    lp = torch.rand(1024, generator=torch.Generator().manual_seed(0))
    p = _Fixed(lp).probs(torch.arange(1024))
    assert p.max().item() == pytest.approx(0.1332, abs=1e-3)  # 1 / H(1024)
    assert torch.exp(-(p * p.log()).sum()).item() > 150  # effective slots; about 182


def test_sixteen_slots() -> None:
    p = _Fixed(torch.arange(16.0)).probs(torch.arange(16))
    assert p.max().item() == pytest.approx(0.2958, abs=1e-3)


def test_every_score_defaults_to_beta_one() -> None:
    assert RANK_BETA_DEFAULT == 1.0
    for name in SCORES.names():
        assert inspect.signature(SCORES.get(name)).parameters["beta"].default == 1.0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_scores_are_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        _Fixed(torch.tensor([0.5, bad, 0.1])).probs(torch.arange(3))
