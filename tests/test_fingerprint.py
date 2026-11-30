"""The training fingerprint (spec 5.8): equal series hash equal, any change in any key differs,
NaN is one value whatever its payload, and a malformed row is refused."""

import hashlib
import math
import struct

import pytest

from resetsweep.fingerprint import (
    FINGERPRINT_KEYS,
    Fingerprint,
    FingerprintKeyError,
    FingerprintValueError,
    fingerprint_rows,
    is_fingerprint,
)

ROW = {"ppo/policy_loss": 0.1, "ppo/value_loss": 2.0, "train/curriculum_return": -0.5}


def test_the_keys_are_the_spec_series() -> None:
    assert FINGERPRINT_KEYS == (
        "ppo/policy_loss",
        "ppo/value_loss",
        "train/curriculum_return",
    )


def test_equal_series_give_equal_fingerprints_and_any_change_differs() -> None:
    rows = [ROW] * 3
    assert fingerprint_rows(rows) == fingerprint_rows([dict(r) for r in rows])
    assert fingerprint_rows(rows) != fingerprint_rows(rows[:2])
    assert fingerprint_rows(rows) != fingerprint_rows(
        [{**rows[0], "ppo/value_loss": 2.0000001}] + rows[1:]
    )


@pytest.mark.parametrize("key", FINGERPRINT_KEYS)
def test_a_one_ulp_change_in_any_key_differs(key: str) -> None:
    # Exact bits, not a rounded text form: the smallest possible change still differs.
    changed = {**ROW, key: math.nextafter(ROW[key], math.inf)}
    assert fingerprint_rows([ROW, ROW]) != fingerprint_rows([ROW, changed])


def test_the_order_of_the_rows_matters() -> None:
    other = {**ROW, "ppo/policy_loss": 0.3}
    assert fingerprint_rows([ROW, other]) != fingerprint_rows([other, ROW])


def test_the_order_of_the_keys_in_a_row_does_not_matter() -> None:
    reversed_row = dict(reversed(list(ROW.items())))
    assert list(reversed_row) != list(ROW)  # guard: the insertion order really differs
    assert fingerprint_rows([reversed_row]) == fingerprint_rows([ROW])


def test_values_are_not_interchangeable_between_keys() -> None:
    swapped = {
        **ROW,
        "ppo/policy_loss": ROW["ppo/value_loss"],
        "ppo/value_loss": ROW["ppo/policy_loss"],
    }
    assert fingerprint_rows([swapped]) != fingerprint_rows([ROW])


def test_other_keys_of_a_row_are_ignored() -> None:
    noisy = {**ROW, "perf/wall_s": 12.3, "eval/success": 0.5}
    assert fingerprint_rows([noisy]) == fingerprint_rows([ROW])


def test_nan_is_a_value_not_a_wildcard() -> None:  # plan Review Focus 5
    a = [{**ROW, "train/curriculum_return": math.nan}]
    assert fingerprint_rows(a) == fingerprint_rows([dict(a[0])])
    assert fingerprint_rows(a) != fingerprint_rows([{**a[0], "ppo/policy_loss": 0.2}])
    assert fingerprint_rows(a) != fingerprint_rows(
        [{**a[0], "train/curriculum_return": 0.0}]
    )


def test_every_nan_payload_is_the_same_value() -> None:
    (payload_nan,) = struct.unpack("<d", b"\x01\x00\x00\x00\x00\x00\xf8\x7f")
    (negative_nan,) = struct.unpack("<d", b"\x00\x00\x00\x00\x00\x00\xf8\xff")
    assert math.isnan(payload_nan) and math.isnan(negative_nan)
    assert struct.pack("<d", payload_nan) != struct.pack("<d", math.nan)  # guard
    base = fingerprint_rows([{**ROW, "train/curriculum_return": math.nan}])
    for nan in (payload_nan, negative_nan):
        assert fingerprint_rows([{**ROW, "train/curriculum_return": nan}]) == base


def test_infinities_are_encoded_as_themselves() -> None:
    # An ok run with an infinite loss is the finite guard's business, not the fingerprint's:
    # here it is one more exact value.
    def fp(v: float) -> str:
        return fingerprint_rows([{**ROW, "ppo/value_loss": v}])

    assert fp(math.inf) == fp(math.inf)
    assert (
        len({fp(math.inf), fp(-math.inf), fp(1.7976931348623157e308), fp(math.nan)})
        == 4
    )


def test_ints_are_read_as_floats() -> None:
    assert fingerprint_rows([{**ROW, "ppo/value_loss": 2}]) == fingerprint_rows([ROW])


def test_missing_key_is_an_error() -> None:
    with pytest.raises(FingerprintKeyError, match="ppo/value_loss"):
        fingerprint_rows([{"ppo/policy_loss": 0.1}])
    assert issubclass(FingerprintKeyError, KeyError)


@pytest.mark.parametrize("bad", [None, "0.1", True])
def test_a_value_that_is_not_a_number_is_an_error(bad: object) -> None:
    with pytest.raises(FingerprintValueError, match="ppo/policy_loss"):
        fingerprint_rows([{**ROW, "ppo/policy_loss": bad}])  # pyright: ignore[reportArgumentType] # the bad input under test


def test_no_rows_is_an_error() -> None:
    with pytest.raises(ValueError, match="no training iteration"):
        fingerprint_rows([])


def test_incremental_and_batch_forms_agree() -> None:
    fp = Fingerprint()
    for r in (ROW, {**ROW, "ppo/value_loss": 1.0}):
        fp.add(r)
    assert fp.hexdigest() == fingerprint_rows([ROW, {**ROW, "ppo/value_loss": 1.0}])
    assert fp.hexdigest() == fp.hexdigest()  # reading it does not consume it


def test_a_fingerprint_is_16_lowercase_hex_characters() -> None:
    fp = fingerprint_rows([ROW])
    assert is_fingerprint(fp) and len(fp) == 16
    for bad in ("", "ABCDEF0123456789", "abc", "g" * 16, fp + "0"):
        assert not is_fingerprint(bad)


def test_the_encoding_is_pinned() -> None:
    # sha256 over each row's keys in FINGERPRINT_KEYS order, each as a little-endian double.
    expected = hashlib.sha256(struct.pack("<3d", 0.1, 2.0, -0.5)).hexdigest()[:16]
    assert fingerprint_rows([ROW]) == expected


def test_minus_zero_and_zero_differ() -> None:
    # Intentional: the detector looks for bit-identical training, and identical training
    # gives identical bits, signs of zero included.
    assert fingerprint_rows([{**ROW, "ppo/value_loss": -0.0}]) != fingerprint_rows(
        [{**ROW, "ppo/value_loss": 0.0}]
    )
