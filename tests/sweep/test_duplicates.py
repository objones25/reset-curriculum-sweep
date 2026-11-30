"""Duplicate classes (spec 5.8): arms that share a fingerprint on every seed they have in
common, and share at least one seed."""

import random

import pytest

from resetsweep.sweep.duplicates import RunKey, duplicate_classes


def test_two_identical_runs_are_flagged() -> None:
    runs = [RunKey("a", 0, "x"), RunKey("b", 0, "x"), RunKey("c", 0, "y")]
    assert duplicate_classes(runs) == (("a", "b"),)


def test_arms_that_agree_on_one_common_seed_and_differ_on_another_are_not_duplicates() -> (
    None
):
    runs = [
        RunKey("a", 0, "x"),
        RunKey("b", 0, "x"),
        RunKey("a", 1, "p"),
        RunKey("b", 1, "q"),
    ]
    assert duplicate_classes(runs) == ()


def test_a_seed_only_one_arm_ran_does_not_break_a_class() -> None:
    # b failed seed 1 (no ok result): a and b still agree on every seed they have in common.
    runs = [RunKey("a", 0, "x"), RunKey("b", 0, "x"), RunKey("a", 1, "p")]
    assert duplicate_classes(runs) == (("a", "b"),)


def test_arms_with_no_seed_in_common_are_not_duplicates() -> None:
    assert duplicate_classes([RunKey("a", 0, "x"), RunKey("b", 1, "x")]) == ()


def test_empty_fingerprints_never_match() -> None:
    assert duplicate_classes([RunKey("a", 0, ""), RunKey("b", 0, "")]) == ()


def test_an_empty_fingerprint_is_no_evidence_either_way() -> None:
    # A run without a fingerprint is left out, as if the seed had not run.
    runs = [
        RunKey("a", 0, "x"),
        RunKey("b", 0, "x"),
        RunKey("a", 1, ""),
        RunKey("b", 1, "q"),
    ]
    assert duplicate_classes(runs) == (("a", "b"),)


def test_the_relation_is_closed_transitively_through_a_shared_member() -> None:
    # a = b on seed 0, b = c on seed 1; a and c have no seed in common. Rule: a class is a
    # connected component of "agree on every common seed, at least one", so {a, b, c}.
    runs = [
        RunKey("a", 0, "x"),
        RunKey("b", 0, "x"),
        RunKey("b", 1, "y"),
        RunKey("c", 1, "y"),
    ]
    assert duplicate_classes(runs) == (("a", "b", "c"),)


def test_a_component_with_two_members_that_disagree_is_no_class() -> None:
    # As above, but a and c both ran seed 2 and differ there: the chain a = b = c is not one
    # experiment, so no class is formed (conservative: a missed class only costs coverage).
    runs = [
        RunKey("a", 0, "x"),
        RunKey("b", 0, "x"),
        RunKey("b", 1, "y"),
        RunKey("c", 1, "y"),
        RunKey("a", 2, "p"),
        RunKey("c", 2, "q"),
    ]
    assert duplicate_classes(runs) == ()


def test_classes_are_sorted_and_each_class_is_sorted() -> None:
    runs = [
        RunKey("z", 0, "1"),
        RunKey("m", 0, "1"),
        RunKey("d", 0, "2"),
        RunKey("b", 0, "2"),
        RunKey("q", 0, "3"),
    ]
    assert duplicate_classes(runs) == (("b", "d"), ("m", "z"))


def test_the_classes_do_not_depend_on_the_order_of_the_runs() -> None:
    runs = [
        RunKey(arm, seed, fp)
        for arm, fps in {
            "a": "xxy",
            "b": "xxy",
            "c": "xxz",
            "d": "pqr",
            "e": "pq_",
        }.items()
        for seed, fp in enumerate(fps)
        if fp != "_"
    ]
    expected = duplicate_classes(runs)
    assert expected == (("a", "b"), ("d", "e"))  # guard: the scenario has classes
    for seed in range(20):
        shuffled = runs[:]
        random.Random(seed).shuffle(shuffled)
        assert duplicate_classes(shuffled) == expected


def test_two_runs_of_one_arm_on_one_seed_are_refused() -> None:
    with pytest.raises(ValueError, match="'a' has two runs on seed 0"):
        duplicate_classes([RunKey("a", 0, "x"), RunKey("a", 0, "x")])
