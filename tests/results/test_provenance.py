"""`common.provenance`: the words for each cross-check status of `analysis_meta`."""

import pytest

from resetsweep.results.common import provenance

_META = {
    "taken_at": "2026-11-29T10:00:00Z",
    "code_commit": "abc",
    "sweep_finished": True,
    "statuses_authoritative": True,
}


@pytest.mark.parametrize(
    ("status", "words"),
    [
        ("match", "yes"),
        ("mismatch", "no"),
        ("not checked", "not checked"),
        ("not comparable", "not comparable (report written before 2026-11-28)"),
        ("nothing compared", "no (no arm compared)"),
    ],
)
def test_each_cross_check_status_has_its_words(status: str, words: str):
    assert (
        provenance({**_META, "cross_check": status})["Matches the sweep's own report"]
        == words
    )


def test_an_unknown_cross_check_status_is_a_value_error_naming_it():
    with pytest.raises(ValueError, match="'partly'"):
        provenance({**_META, "cross_check": "partly"})
