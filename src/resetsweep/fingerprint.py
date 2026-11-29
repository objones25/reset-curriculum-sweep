"""A run's training fingerprint (spec 5.8): a hash of its per-iteration training series.

Two runs of one seed that train identically, because a method or score setting has no
effect, give the same series and so the same fingerprint; `sweep.duplicates` groups arms by
it.

- **The series.** Each training iteration's `FINGERPRINT_KEYS` values, as logged: the PPO
  policy and value losses and the curriculum return. Any other key of the row is ignored, and
  the keys are read in `FINGERPRINT_KEYS` order, so the order of a row's keys does not matter.
  The order of the rows does.
- **Exact encoding.** Each value is packed as a little-endian IEEE double
  (`struct.pack("<d")`), so two series hash equal only when every value has the same bits. A
  text form such as `repr` or a fixed number of digits would be one more rule to get right,
  and a rounded one would merge runs that differ in the last digits. Rows are fixed-width
  (one double per key), so no two different series give the same byte stream. So -0.0 and
  0.0 hash differently, on purpose: the detector looks for bit-identical training, and
  identical training gives identical bits, signs of zero included.
- **Non-finite values.** NaN is a value, not a wildcard: every NaN is first replaced by one
  canonical NaN, so the bytes do not depend on the NaN's sign or payload, and a NaN matches
  only a NaN (a rollout in which no episode ended has a NaN curriculum return). An infinity is
  packed as it is: whether an ok run may hold one is the training guard's business, not this
  hash's.
- **Refused input.** A row missing a key raises `FingerprintKeyError` (a `KeyError`); a value
  that is not an int or a float (a bool included) raises `FingerprintValueError` (a
  `TypeError`); a fingerprint of no rows raises `ValueError`, since every ok run trains at
  least one iteration.
- The digest is the first `FINGERPRINT_CHARS` (16) hex characters of the sha256: 64 bits, so
  an accidental collision among a sweep's few thousand runs has a chance of about 1e-12.
"""

import hashlib
import math
import re
import struct
from collections.abc import Iterable, Mapping
from typing import Final

FINGERPRINT_KEYS: Final = (
    "ppo/policy_loss",
    "ppo/value_loss",
    "train/curriculum_return",
)
FINGERPRINT_CHARS: Final = 16
_PATTERN: Final = re.compile(f"[0-9a-f]{{{FINGERPRINT_CHARS}}}")
_CANONICAL_NAN: Final = struct.pack("<d", float("nan"))


class FingerprintKeyError(KeyError):
    """A training row without one of `FINGERPRINT_KEYS`."""


class FingerprintValueError(TypeError):
    """A training row whose value for a `FINGERPRINT_KEYS` key is not a number."""


def is_fingerprint(text: str) -> bool:
    """True for a digest as `Fingerprint.hexdigest` writes it: 16 lowercase hex characters."""
    return _PATTERN.fullmatch(text) is not None


def _pack(key: str, value: object) -> bytes:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FingerprintValueError(
            f"training row value of {key!r} is {value!r}, not a number"
        )
    x = float(value)
    return _CANONICAL_NAN if math.isnan(x) else struct.pack("<d", x)


class Fingerprint:
    """The incremental form: `add` each training iteration's row, then `hexdigest`."""

    def __init__(self) -> None:
        self._hash = hashlib.sha256()
        self._n_rows = 0

    def add(self, row: Mapping[str, float]) -> None:
        """One training iteration, the values as logged."""
        missing = [k for k in FINGERPRINT_KEYS if k not in row]
        if missing:
            raise FingerprintKeyError(f"training row has no {missing}")
        # Every value is checked before the hash is fed, so a refused row leaves it unchanged.
        packed = b"".join(_pack(k, row[k]) for k in FINGERPRINT_KEYS)
        self._hash.update(packed)
        self._n_rows += 1

    def hexdigest(self) -> str:
        """sha256 of the rows, first 16 hex characters. Raises ValueError with no row."""
        if self._n_rows == 0:
            raise ValueError("no training iteration to fingerprint")
        return self._hash.hexdigest()[:FINGERPRINT_CHARS]


def fingerprint_rows(rows: Iterable[Mapping[str, float]]) -> str:
    fp = Fingerprint()
    for row in rows:
        fp.add(row)
    return fp.hexdigest()
