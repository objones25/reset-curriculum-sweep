"""The results reader against what `train.run` really writes (final review C1).

The payload fixtures are hand-written, so a renamed summary key in `train.py` went unnoticed
until every new ok run raised in `arm_rounds`. Here a tiny real run on CPU is turned into a
W&B payload and read by `parse_run` and `arm_rounds`, and the reader's key set is compared
with the keys the run wrote.
"""

import math
from typing import Any

import pytest
import torch

from resetsweep.ppo.update import PPOConfig
from resetsweep.results.analysis import arm_rounds
from resetsweep.results.records import SUMMARY_KEYS_V2, parse_run, summary_values
from resetsweep.tasks.base import TASKS
from resetsweep.train import RunResult, RunSpec, run

TASKS.load("resetsweep.tasks")

# A sweep run evaluates every budget // 20 steps (`records.run_kind`); the ladder is 3x apart.
_BUDGET = 200
_LADDER = (_BUDGET, 3 * _BUDGET, 9 * _BUDGET)
_PPO = PPOConfig(
    gamma=0.99,
    lam=0.95,
    epochs=1,
    minibatch_size=32,
    lr=1e-3,
    ent_coef=0.0,
    vf_coef=1.0,
    target_kl=None,
    kl_policy="off",
)


class _Recorder:
    def __init__(self) -> None:
        self.logs: list[tuple[int, dict[str, float]]] = []
        self.summaries: list[dict[str, float | str]] = []

    def log(self, step: int, data: dict[str, float]) -> None:
        self.logs.append((step, dict(data)))

    def summary(self, data: dict[str, float | str]) -> None:
        self.summaries.append(dict(data))

    def close(self) -> None:
        pass


def _finite(value: Any) -> bool:
    return not (isinstance(value, float) and math.isnan(value))


def _wandb_payload(spec: RunSpec, rec: _Recorder) -> dict[str, Any]:
    """The run as the W&B export holds it: the summary is the last logged value of every key,
    updated by `sink.summary`, with NaN values left out (as in the first sweep's export,
    where ok runs that never reached the reward have no `steps_to_first_reward`); the history
    is the logged rows with `step` (`metrics.WandbSink`)."""
    summary: dict[str, Any] = {}
    for step, data in rec.logs:
        summary.update(data, step=step)
    (end,) = rec.summaries
    summary.update(end)
    return {
        "id": "real0",
        "name": f"{spec.task}/{spec.method}/-/{spec.arm_id()}-s{spec.seed}",
        "state": "finished",
        "job_type": None,
        "created_at": "2026-11-29T00:00:00Z",
        "config": spec.config(),
        "summary": {k: v for k, v in summary.items() if _finite(v)},
        "history": [{"step": step, **data} for step, data in rec.logs],
    }


@pytest.fixture(scope="module")
def real_run() -> tuple[RunSpec, RunResult, _Recorder]:
    spec = RunSpec(
        task="pendulum_sparse",
        task_kw={},
        method="uniform",
        method_kw={},
        score=None,
        score_kw={},
        seed=0,
        step_budget=_BUDGET,
        num_envs=8,
        rollout_len=8,
        ppo=_PPO,
        eval_every_steps=_BUDGET // 20,
        eval_n=4,
        device="cpu",
    )
    torch.manual_seed(0)
    rec = _Recorder()
    return spec, run(spec, rec), rec


def test_the_reader_expects_exactly_the_keys_train_writes(
    real_run: tuple[RunSpec, RunResult, _Recorder],
) -> None:
    _, _, rec = real_run
    (end,) = rec.summaries
    assert set(end) == SUMMARY_KEYS_V2


def test_a_real_run_is_read_and_summarised_without_error(
    real_run: tuple[RunSpec, RunResult, _Recorder],
) -> None:
    spec, result, rec = real_run
    record = parse_run(_wandb_payload(spec, rec), ladder=_LADDER)
    assert (record.kind, record.status, record.round) == ("sweep", "ok", 0)
    assert record.arm_id_verified is True
    assert record.auc_verified is True

    (row,) = arm_rounds([record], None)
    assert row["summary_schema"] == "v2"
    assert row["seeds_ok"] == 1
    assert row["aucs_ok"] == [pytest.approx(result.auc)]
    assert row["reached_ok"] == [result.reached_success]

    values = summary_values(record)
    assert values.schema == "v2"
    assert values.reached_success == float(result.reached_success)
    assert values.train_wall_s == pytest.approx(result.train_wall_s)
    assert values.eval_wall_s == pytest.approx(result.eval_wall_s)
    assert values.optimizer_steps == result.optimizer_steps
    assert values.train_fingerprint == result.train_fingerprint
