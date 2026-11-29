import random
from collections.abc import Callable

import numpy as np
import pytest
from outcomes_factory import MakeOutcomes
from outcomes_factory import make_outcomes as _make_outcomes
from result_factory import make_result as _make_result

from resetsweep.train import RunResult


@pytest.fixture(autouse=True)
def _seed_everything() -> None:
    random.seed(0)
    np.random.seed(0)


@pytest.fixture
def make_result() -> Callable[..., RunResult]:
    """`make_result(arm_id="a", seed=0, auc=0.0 (NaN when failed), status="ok", **overrides)`: see
    `tests/result_factory.py`."""
    return _make_result


@pytest.fixture
def make_outcomes() -> MakeOutcomes:
    """`make_outcomes(rows, *, full=None)` or `make_outcomes(*, env_ids, ic_ids, success,
    full, ret)`: see `tests/outcomes_factory.py`."""
    return _make_outcomes


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip tests marked `gpu` when CUDA is unavailable."""
    import torch

    if torch.cuda.is_available():
        return
    skip_gpu = pytest.mark.skip(
        reason="needs CUDA (torch.cuda.is_available() is False)"
    )
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)
