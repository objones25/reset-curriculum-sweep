"""`make_outcomes`: `Outcomes` from per-row lists, for tests.

Plain module (not only a fixture) so Hypothesis tests, which cannot take function-scoped
fixtures, can call it too. `tests/conftest.py` exposes it as the `make_outcomes` fixture.
Two forms:

- `make_outcomes(rows, *, full=None)`: rows of `(ic_id, success, ret)`, env ids `0..n-1`;
- `make_outcomes(*, env_ids=None, ic_ids=None, success, full=None, ret=None,
  first_success_step=None)`: lists of one length; defaults env ids `0..n-1`, ic ids -1, every
  episode full, returns 0.0.

Every row has a `first_success_step`, which must be -1 exactly on the rows that did not
succeed (a mismatch raises ValueError). Given no list, a successful row's success was first
held on its last step (`ep_len`, 10), so the two fields never disagree.
"""

from collections.abc import Callable, Sequence

import torch

from resetsweep.types import Outcomes

MakeOutcomes = Callable[..., Outcomes]


def make_outcomes(
    rows: Sequence[tuple[int, bool, float]] | None = None,
    /,
    *,
    env_ids: Sequence[int] | None = None,
    ic_ids: Sequence[int] | None = None,
    success: Sequence[bool] | None = None,
    full: Sequence[bool] | None = None,
    ret: Sequence[float] | None = None,
    first_success_step: Sequence[int] | None = None,
) -> Outcomes:
    if rows is not None:
        if (env_ids, ic_ids, success, ret) != (None, None, None, None):
            raise TypeError("give rows or the keyword lists, not both")
        ic_ids = [r[0] for r in rows]
        success = [r[1] for r in rows]
        ret = [r[2] for r in rows]
    if success is None:
        raise TypeError("make_outcomes needs rows or success")
    n = len(success)
    ep_len = 10
    if first_success_step is None:
        first_success_step = [ep_len if s else -1 for s in success]
    lists = {
        "env_ids": list(range(n)) if env_ids is None else list(env_ids),
        "ic_ids": [-1] * n if ic_ids is None else list(ic_ids),
        "full": [True] * n if full is None else list(full),
        "ret": [0.0] * n if ret is None else list(ret),
        "first_success_step": list(first_success_step),
    }
    bad = {k: len(v) for k, v in lists.items() if len(v) != n}
    if bad:
        raise ValueError(f"lists of {n} rows expected, got lengths {bad}")
    if [f >= 0 for f in first_success_step] != [bool(s) for s in success]:
        raise ValueError(
            "first_success_step must be -1 exactly on the rows that did not succeed, got "
            f"{list(first_success_step)} for success {list(success)}"
        )
    return Outcomes(
        env_ids=torch.tensor(lists["env_ids"], dtype=torch.int64),
        ic_ids=torch.tensor(lists["ic_ids"], dtype=torch.int64),
        ret=torch.tensor(lists["ret"], dtype=torch.float32),
        success=torch.tensor(list(success), dtype=torch.bool),
        ep_len=torch.full((n,), ep_len),
        reached_reward=torch.zeros(n, dtype=torch.bool),
        first_reward_step=torch.full((n,), -1),
        first_success_step=torch.tensor(lists["first_success_step"], dtype=torch.int64),
        full=torch.tensor(lists["full"], dtype=torch.bool),
        start_step=torch.zeros(n, dtype=torch.int64),
    )
