import pickle

import pytest

from resetsweep.types import NonFiniteError


def test_message_names_what_iteration_and_step_then_the_other_keys_sorted() -> None:
    e = NonFiniteError(
        {"what": "reward", "iteration": 2, "env_steps": 64, "max_abs_obs": 3.5}
    )

    assert str(e) == "non-finite reward at iteration 2 (env step 64) max_abs_obs=3.5"


def test_other_keys_are_sorted_by_name() -> None:
    e = NonFiniteError(
        {"what": "obs", "iteration": 1, "env_steps": 8, "z": 1, "a": "x"}
    )

    assert str(e) == "non-finite obs at iteration 1 (env step 8) a=x z=1"


def test_diagnosis_is_kept() -> None:
    d = {"what": "obs", "iteration": 7, "env_steps": 100}

    assert dict(NonFiniteError(d).diagnosis) == d


@pytest.mark.parametrize("missing", ["what", "iteration", "env_steps"])
def test_rejects_a_diagnosis_without_a_required_key(missing: str) -> None:
    d = {"what": "obs", "iteration": 7, "env_steps": 100}
    del d[missing]

    with pytest.raises(ValueError, match=missing):
        NonFiniteError(d)


def test_rejects_the_brief_example_with_only_what() -> None:
    with pytest.raises(ValueError):
        NonFiniteError({"what": "obs"})


def test_is_a_runtime_error() -> None:
    assert issubclass(NonFiniteError, RuntimeError)


def test_survives_a_pickle_round_trip() -> None:
    e = NonFiniteError(
        {"what": "value", "iteration": 3, "env_steps": 192, "obs_dim": 1}
    )

    back = pickle.loads(pickle.dumps(e))

    assert type(back) is NonFiniteError
    assert (dict(back.diagnosis), str(back)) == (dict(e.diagnosis), str(e))
