"""The promotion rule (spec 4.3, 4.11 G1 and G4): buckets, per-arm seeded priorities, the four
outcomes of a cut, and stratified coverage within the quota. Pruning intervals (spec 4.4): a
fixed-prior shrunk sd, a minimum seed count on both sides, and protected arms."""

import math
import random
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from resetsweep.sweep.arms import arm_space
from resetsweep.sweep.scheduler import PROTECTED_METHODS
from resetsweep.sweep.selection import (
    Candidate,
    Selection,
    bucket_of,
    decision_rng,
    dominated,
    interval,
    mean_score,
    priority,
    select,
    shrunk_sd,
    storm_halts,
)


def _c(
    key: str,
    score: float,
    method: str = "m",
    fam: str = "f",
    n_ok: int = 2,
    dup_class: str | None = None,
) -> Candidate:
    return Candidate(
        key=key,
        method=method,
        score_family=fam,
        score=score,
        n_ok=n_ok,
        dup_class=dup_class,
    )


def _sel(cands: list[Candidate], quota: int, seed: int = 0) -> Selection:
    return select(
        cands,
        quota=quota,
        tie_tol=0.005,
        tie_share=0.5,
        tie_seed=seed,
        decision_id=("g", 0),
    )


def _zero_group() -> list[Candidate]:
    arms = [
        a
        for a in arm_space("rung0")
        if a.task == "maze" and not a.task_kw and a.method not in PROTECTED_METHODS
    ]
    return [
        Candidate(
            key=a.label(),
            method=a.method,
            score_family=a.score or "none",
            score=0.0,
            n_ok=2,
        )
        for a in arms
    ]


def _q(cands: list[Candidate]) -> int:
    return math.ceil(len(cands) / 3)


def test_distinct_scores_promote_the_top_quota():
    s = _sel([_c("a", 0.5), _c("b", 0.4), _c("c", 0.3), _c("d", 0.2)], quota=2)
    assert (s.reason, s.promoted, s.cut, s.tied, s.uncovered_methods) == (
        "evidence",
        ("a", "b"),
        ("c", "d"),
        (),
        (),
    )


def test_fewer_candidates_than_quota_is_no_selection():
    s = _sel([_c("a", 0.1), _c("b", 0.0)], quota=5)
    assert (s.reason, s.promoted, s.cut) == ("no_selection", ("a", "b"), ())


def test_scores_in_one_bucket_tie():
    assert bucket_of(0.0, tie_tol=0.005) == bucket_of(0.0049, tie_tol=0.005) == 0
    assert bucket_of(0.005, tie_tol=0.005) == 1


def test_small_tie_at_the_cut_is_a_draw_among_the_tied():
    cands = (
        [_c(f"hi{i}", 0.9) for i in range(4)]
        + [_c(f"mid{i}", 0.5) for i in range(3)]
        + [_c(f"lo{i}", 0.1) for i in range(5)]
    )
    s = _sel(cands, quota=6)
    assert s.reason == "tie_draw" and set(s.tied) == {"mid0", "mid1", "mid2"}
    assert {f"hi{i}" for i in range(4)} <= set(s.promoted) and len(s.promoted) == 6
    assert all(k.startswith(("lo", "mid")) for k in s.cut)


def test_all_zero_group_covers_every_method_and_score_family():
    cands = _zero_group()
    s = _sel(cands, quota=_q(cands))
    by_key = {c.key: c for c in cands}
    assert s.reason == "no_evidence" and len(s.tied) == len(cands)
    assert {by_key[k].method for k in s.promoted} == {
        c.method for c in cands
    }  # 8 methods
    assert {by_key[k].score_family for k in s.promoted} == {
        c.score_family for c in cands
    }  # 10 families
    assert len({c.score_family for c in cands}) == 10
    assert (len(s.promoted), s.uncovered_methods, s.uncovered_families) == (
        _q(cands),
        (),
        (),
    )
    # quota 21 >= 8 + 10, so coverage fits


def test_large_tie_keeps_the_arms_above_it_and_stratifies_the_rest():
    zero = _zero_group()
    top = [replace(c, score=0.3) for c in zero[:9]]
    s = _sel(top + zero[9:], quota=_q(zero))
    assert s.reason == "no_evidence" and {c.key for c in top} <= set(s.promoted)


def test_arms_above_the_tie_count_for_coverage():
    # One arm of method A above the zero bucket; at zero, 10 more A arms and one B arm. quota 2
    # leaves one place, and A is already covered, so the place goes to B whatever the seed.
    cands = [_c("a_up", 0.5, "A", "x"), _c("b", 0.0, "B", "y")] + [
        _c(f"a{i}", 0.0, "A", "x") for i in range(10)
    ]
    for seed in range(20):
        s = _sel(cands, quota=2, seed=seed)
        assert (s.reason, s.promoted, s.uncovered_methods) == (
            "no_evidence",
            ("a_up", "b"),
            (),
        )


def test_coverage_fits_within_the_quota_and_records_what_it_left_out():  # G4, ruling R-A
    # 12 arms: 4 methods x the same 3 scores, all zero; quota 4. The 4 places go one per method;
    # the families those 4 arms happen to have are covered, and the rest of the 3 are recorded
    # as left out.
    cands = [
        _c(f"m{m}/s{j}", 0.0, f"m{m}", f"s{j}") for m in range(4) for j in range(3)
    ]
    fams = {c.key: c.score_family for c in cands}
    left_out: set[str] = set()
    for seed in range(
        60
    ):  # P(a family is never left out in 60 seeds) = 0.8**60, about 2e-6
        s = _sel(cands, quota=4, seed=seed)
        assert (s.reason, len(s.promoted), s.uncovered_methods) == (
            "no_evidence",
            4,
            (),
        )
        assert {k.split("/")[0] for k in s.promoted} == {
            "m0",
            "m1",
            "m2",
            "m3",
        }  # every method
        assert set(s.uncovered_families) == {"s0", "s1", "s2"} - {
            fams[k] for k in s.promoted
        }
        left_out |= set(s.uncovered_families)
    assert left_out == {
        "s0",
        "s1",
        "s2",
    }  # guard: each family was left out, and recorded
    # 8 methods with one arm each and quota 3: 5 methods cannot be covered, and say so
    s = _sel([_c(f"m{m}", 0.0, f"m{m}", "f") for m in range(8)], quota=3)
    assert len(s.promoted) == 3 and len(s.uncovered_methods) == 5


def test_a_large_group_covers_every_method_and_family():  # G4: room in the quota
    cands = _zero_group()
    s = _sel(cands, quota=_q(cands))
    by_key = {c.key: c for c in cands}
    assert {by_key[k].method for k in s.promoted} == {c.method for c in cands}
    assert {by_key[k].score_family for k in s.promoted} == {
        c.score_family for c in cands
    }
    assert len(s.promoted) == _q(cands)


def test_a_cross_method_class_credits_only_the_picked_members_method():
    # Fix round 1 ruling on task 8: one class spanning two methods (3 ball, 4 walk), all zero,
    # quota 3. The class's families are covered by any pick (spec 4.3), but its methods only by
    # the members promoted, so the method pass also takes a walk arm.
    cands = [_c(f"b{i}", 0.0, "ball", f"f{i}", dup_class="X") for i in range(3)] + [
        _c(f"w{i}", 0.0, "walk", f"g{i}", dup_class="X") for i in range(4)
    ]
    for seed in range(20):
        s = _sel(cands, quota=3, seed=seed)
        assert {k[0] for k in s.promoted} == {"b", "w"}, (seed, s.promoted)
        assert s.uncovered_methods == ()
        assert s.uncovered_families == ()  # one pick covers the whole class's families


def test_a_class_method_left_out_for_lack_of_places_is_recorded():
    # quota 1: the one place goes to one member; the class's other method is uncovered.
    cands = [
        _c("b0", 0.0, "ball", "f0", dup_class="X"),
        _c("w0", 0.0, "walk", "g0", dup_class="X"),
    ]
    cands += [_c(f"u{i}", 0.0, "buf", f"h{i}") for i in range(1)]
    for seed in range(10):
        s = _sel(cands, quota=1, seed=seed)
        (up,) = s.promoted
        promoted_method = {"b": "ball", "w": "walk", "u": "buf"}[up[0]]
        assert set(s.uncovered_methods) == {"ball", "walk", "buf"} - {promoted_method}


def test_a_duplicate_class_counts_once_for_coverage():  # spec 4.3, review 1 worst case 6
    # 6 ball arms that are one duplicate class (families f0..f5) and 6 distinct buf arms
    # (g0..g5); all zero. quota 4: one ball pick covers f0..f5, so the family pass gives the
    # other 2 places to buf.
    cands = [_c(f"b{i}", 0.0, "ball", f"f{i}", dup_class="B") for i in range(6)] + [
        _c(f"u{i}", 0.0, "buf", f"g{i}") for i in range(6)
    ]
    for seed in range(20):
        s = _sel(cands, quota=4, seed=seed)
        assert len(s.promoted) == 4 and sum(k.startswith("b") for k in s.promoted) == 1
        assert len(s.uncovered_families) == 3 and all(
            f.startswith("g") for f in s.uncovered_families
        )


def test_mean_score_does_not_depend_on_summation_order():  # G1, review 1 worst case 3
    naive_a, naive_b = (0.1 + 0.2) + 0.3, (0.3 + 0.2) + 0.1
    assert naive_a != naive_b and bucket_of(naive_a / 3, tie_tol=0.005) != bucket_of(
        naive_b / 3, tie_tol=0.005
    )  # guard: 40 vs 39
    assert (
        mean_score({0: 0.1, 1: 0.2, 2: 0.3})
        == mean_score({2: 0.3, 1: 0.2, 0: 0.1})
        == math.fsum([0.1, 0.2, 0.3]) / 3
    )


@settings(max_examples=200, deadline=None, derandomize=True)
@given(
    st.dictionaries(st.integers(0, 2999), st.floats(0.0, 1.0), min_size=1, max_size=8),
    st.randoms(use_true_random=False),
)
def test_mean_score_is_the_same_float_for_any_insertion_order(values, rnd):
    items = list(values.items())
    rnd.shuffle(items)
    assert mean_score(dict(items)) == mean_score(values)  # exact equality, not approx


def test_dropping_a_cut_candidate_leaves_the_tie_draw_winners():  # review 1 worst case 4
    cands = (
        [_c(f"hi{i}", 0.9) for i in range(4)]
        + [_c(f"mid{i}", 0.5) for i in range(3)]
        + [_c(f"lo{i}", 0.1) for i in range(5)]
    )
    for seed in range(20):
        before = _sel(cands, 6, seed)
        after = _sel([c for c in cands if c.key != "lo0"], 6, seed)
        assert (
            before.reason == after.reason == "tie_draw"
            and after.promoted == before.promoted
        )


@settings(max_examples=50, deadline=None, derandomize=True)
@given(st.integers(0, 2**31 - 1), st.integers(0, 19))
def test_one_candidate_dropping_out_moves_at_most_one_place(
    seed, gone
):  # review 1 worst case 4
    # 20 tied arms of one method and one family: after coverage, places go by priority alone.
    cands = [_c(f"k{i}", 0.0) for i in range(20)]
    before = _sel(cands, 7, seed)
    after = _sel([c for c in cands if c.key != f"k{gone}"], 7, seed)
    if f"k{gone}" in before.promoted:
        assert set(before.promoted) - {f"k{gone}"} <= set(after.promoted)
        assert len(set(after.promoted) - set(before.promoted)) == 1
    else:
        assert after.promoted == before.promoted


def test_same_seed_same_draw_and_seeds_differ():
    cands = _zero_group()
    assert _sel(cands, _q(cands), seed=3) == _sel(cands, _q(cands), seed=3)
    assert len({_sel(cands, _q(cands), seed=s).promoted for s in range(10)}) >= 2


@settings(max_examples=50, deadline=None, derandomize=True)
@given(
    st.permutations(range(20)),
    st.integers(0, 2**31 - 1),
    st.lists(
        st.sampled_from([0.0, 0.0, 0.0, 0.2, 0.2, 0.61, 0.9]), min_size=20, max_size=20
    ),
)
def test_selection_does_not_depend_on_the_order_of_the_list(perm, seed, scores):
    cands = [_c(f"k{i}", scores[i], f"m{i % 4}", f"f{i % 5}") for i in range(20)]
    assert _sel([cands[i] for i in perm], 7, seed) == _sel(cands, 7, seed)


def test_renaming_methods_leaves_each_methods_share_unchanged():
    # 8 methods x 6 arms, all zero. Names m0..m7, then renamed so the alphabetical order reverses.
    def share(names: list[str]) -> dict[int, float]:
        hits: Counter[int] = Counter()
        for seed in range(400):
            cands = [
                _c(f"{names[m]}/a{j}", 0.0, names[m], f"f{j}")
                for m in range(8)
                for j in range(6)
            ]
            for k in _sel(cands, 16, seed).promoted:
                hits[names.index(k.split("/")[0])] += 1
        return {m: hits[m] / (400 * 6) for m in range(8)}

    a, b = share([f"m{i}" for i in range(8)]), share([f"z{7 - i}" for i in range(8)])
    assert all(abs(a[m] - b[m]) < 0.06 for m in range(8))
    assert max(a.values()) - min(a.values()) < 0.06  # no method is favoured


def test_expansions_are_promoted_at_the_same_rate_as_originals():
    # 21 originals and their 42 p_task variants: same method and score family, all zero.
    orig = var = 0
    for seed in range(300):
        cands = [_c(f"o{i}", 0.0, f"m{i % 2}", f"f{i % 7}") for i in range(21)] + [
            _c(f"v{i}", 0.0, f"m{i % 2}", f"f{i % 7}") for i in range(42)
        ]
        p = _sel(cands, 21, seed).promoted
        orig += sum(k.startswith("o") for k in p)
        var += sum(k.startswith("v") for k in p)
    assert abs(orig / (300 * 21) - var / (300 * 42)) < 0.05


@settings(max_examples=100, deadline=None, derandomize=True)
@given(
    st.integers(0, 2**31 - 1),
    st.integers(0, 19),
    st.floats(0.0, 1.0),
    st.lists(st.floats(0.0, 1.0), min_size=20, max_size=20),
)
def test_promotion_is_monotone(seed, i, new, scores):
    cands = [_c(f"k{j}", scores[j], f"m{j % 4}", f"f{j % 5}") for j in range(20)]
    before = _sel(cands, 7, seed)
    moved = [replace(c, score=new) if c.key == f"k{i}" else c for c in cands]
    after = _sel(moved, 7, seed)
    if new >= scores[i] and f"k{i}" in before.promoted:
        assert f"k{i}" in after.promoted
    if new <= scores[i] and f"k{i}" in before.cut:
        assert f"k{i}" in after.cut


def test_removing_a_cut_arm_leaves_the_evidence_winners():
    cands = [_c("a", 0.5), _c("b", 0.4), _c("c", 0.3), _c("d", 0.2)]
    assert _sel(cands[:3], 2).promoted == _sel(cands, 2).promoted == ("a", "b")


def test_rejects_duplicate_keys_non_finite_scores_and_negative_quota():
    for bad in ([_c("a", 0.1), _c("a", 0.2)], [_c("a", math.nan)]):
        with pytest.raises(ValueError):
            _sel(bad, 1)
    with pytest.raises(ValueError):
        _sel([_c("a", 0.1)], -1)
    for bad_mean in ({}, {0: math.nan}):
        with pytest.raises(ValueError):
            mean_score(bad_mean)


def test_a_higher_mean_beats_a_lower_mean_with_fewer_seeds():
    # The rule reads the mean only: an optimism bonus for few seeds (UCB) must not promote "few".
    cands = [_c("few", 0.40, n_ok=1), _c("many", 0.45, n_ok=5)]
    for seed in range(20):
        assert _sel(cands, 1, seed).promoted == ("many",)


@settings(max_examples=100, deadline=None, derandomize=True)
@given(
    st.integers(0, 2**31 - 1),
    st.lists(
        st.sampled_from([0.0, 0.0, 0.1, 0.2, 0.2, 0.43, 0.61]), min_size=20, max_size=20
    ),
    st.lists(st.integers(1, 50), min_size=20, max_size=20),
)
def test_selection_does_not_depend_on_the_number_of_ok_seeds(seed, scores, n_oks):
    cands = [_c(f"k{i}", scores[i], f"m{i % 4}", f"f{i % 5}") for i in range(20)]
    recounted = [replace(c, n_ok=n) for c, n in zip(cands, n_oks, strict=True)]
    assert _sel(recounted, 7, seed) == _sel(cands, 7, seed)


def test_the_decision_id_changes_the_draw():
    cands = _zero_group()

    def promoted(decision_id: tuple[str | int, ...]) -> tuple[str, ...]:
        return select(
            cands,
            quota=_q(cands),
            tie_tol=0.005,
            tie_share=0.5,
            tie_seed=0,
            decision_id=decision_id,
        ).promoted

    assert promoted(("g", 0)) != promoted(("g", 1)) != promoted(("h", 0))


def test_priorities_are_pinned_across_versions():  # G2: a resumed sweep must draw the same
    # Golden values: a change to the hashing or the seeding of decision_rng must fail here.
    assert priority(0, "g", 0, "k") == 0.5235968432255691
    assert decision_rng(0, "g", 0, "k").integers(0, 2**32, size=3).tolist() == [
        4048688506,
        2248831317,
        3212946467,
    ]


def test_rejects_a_bad_tie_tol_or_tie_seed_even_with_room_for_everyone():
    cands = [_c("a", 0.1), _c("b", 0.0)]
    common = {"quota": 5, "tie_share": 0.5, "decision_id": ("g", 0)}
    for tie_tol in (0.0, -0.005, math.nan, math.inf):
        with pytest.raises(ValueError, match="tie_tol"):
            select(cands, tie_tol=tie_tol, tie_seed=0, **common)
    for tie_seed in (-1, 1.5, True):
        with pytest.raises(ValueError, match="tie_seed"):
            select(cands, tie_tol=0.005, tie_seed=tie_seed, **common)  # pyright: ignore[reportArgumentType] # ill-typed on purpose


# --- Pruning intervals (spec 4.4) ---


def _dominated(
    by_seed: Mapping[str, Mapping[int, float]],
    protected: Collection[str] = (),
    tie_seed: int = 0,
) -> tuple[frozenset[str], str | None]:
    return dominated(
        by_seed,
        protected=protected,
        min_seeds=2,
        beta=2.0,
        prior_sd=0.20,
        prior_dof=2.0,
        tie_seed=tie_seed,
        decision_id=("g", 1),
    )


def _dom(
    values: dict[str, list[float]], protected: Collection[str] = (), tie_seed: int = 0
) -> tuple[frozenset[str], str | None]:
    return _dominated(
        {k: dict(enumerate(v)) for k, v in values.items()}, protected, tie_seed
    )


def _equal_lengths(max_keys: int) -> st.SearchStrategy[dict[str, list[float]]]:
    return st.integers(1, 5).flatmap(
        lambda n: st.dictionaries(
            st.text("abcdef", min_size=1, max_size=3),
            st.lists(st.floats(0.0, 1.0), min_size=n, max_size=n),
            min_size=2,
            max_size=max_keys,
        )
    )


def test_shrunk_sd_hand_computed():
    # sqrt(2 * 0.04 / 3)
    assert shrunk_sd([0.0, 0.0], prior_sd=0.20, prior_dof=2.0) == pytest.approx(
        0.1632993, abs=1e-6
    )
    assert shrunk_sd([0.3], prior_sd=0.20, prior_dof=2.0) == pytest.approx(0.20)
    # sqrt((0.08 + 0.5) / 3)
    assert shrunk_sd([0.0, 1.0], prior_sd=0.20, prior_dof=2.0) == pytest.approx(
        0.4396969, abs=1e-6
    )


def test_interval_hand_computed():
    lo, hi = interval([0.9, 0.9], beta=2.0, prior_sd=0.20, prior_dof=2.0)
    assert (lo, hi) == (
        pytest.approx(0.6690599, abs=1e-6),
        pytest.approx(1.1309401, abs=1e-6),
    )


def test_clear_leader_with_two_seeds_prunes_a_zero_arm_with_two_seeds():
    assert _dom({"lead": [0.9, 0.9], "zero": [0.0, 0.0], "mid": [0.5, 0.5]}) == (
        frozenset({"zero"}),
        "lead",
    )


def test_weak_leader_does_not_prune():
    assert _dom({"lead": [0.32, 0.32], "zero": [0.0, 0.0]})[0] == frozenset()


@settings(max_examples=100, deadline=None, derandomize=True)
@given(st.integers(2, 100), st.floats(0.0, 1.0, exclude_min=True))
def test_lucky_seed_prunes_nothing(m: int, x: float):  # W2 section 3.2
    values = {"lead": [x], **{f"z{i}": [0.0] for i in range(m - 1)}}
    assert _dom(values) == (frozenset(), None)


@settings(max_examples=100, deadline=None, derandomize=True)
@given(_equal_lengths(12))
def test_pruned_arms_and_their_leader_have_the_minimum_seeds(
    values: dict[str, list[float]],
):
    pruned, leader = _dom(values)
    n = len(next(iter(values.values())))
    if n < 2:
        assert (pruned, leader) == (frozenset(), None)  # nobody has the minimum seeds
    else:
        assert not pruned or (leader is not None and leader not in pruned)


@settings(max_examples=50, deadline=None, derandomize=True)
@given(_equal_lengths(8), st.integers(1, 40))
def test_adding_zero_arms_never_prunes_more_of_the_others(
    values: dict[str, list[float]], extra: int
):  # the prior does not shrink
    n = len(next(iter(values.values())))
    more = {**values, **{f"zero{i}": [0.0] * n for i in range(extra)}}
    assert _dom(more)[0] & set(values) == _dom(values)[0]


def test_keys_with_different_seed_sets_are_an_error():  # comparisons are on common seeds
    with pytest.raises(ValueError, match="common"):
        _dom({"a": [0.1, 0.2], "b": [0.3]})
    with pytest.raises(ValueError, match="common"):
        _dominated({"a": {0: 0.1, 1: 0.2}, "b": {0: 0.3, 7: 0.4}})


def test_insertion_order_of_the_seeds_changes_nothing():  # G1
    # 0.1 + 0.2 + 0.3 != 0.3 + 0.2 + 0.1 in floats, so a plain sum in insertion order fails here.
    forward = {0: 0.1, 1: 0.2, 2: 0.3}
    backward = {2: 0.3, 1: 0.2, 0: 0.1}
    kw = {"beta": 2.0, "prior_sd": 0.20, "prior_dof": 2.0}
    assert interval(list(forward.values()), **kw) == interval(
        list(backward.values()), **kw
    )
    zeros = {0: 0.0, 1: 0.0, 2: 0.0}
    assert _dominated({"lead": forward, "z": zeros}) == _dominated(
        {"lead": backward, "z": zeros}
    )


@settings(max_examples=100, deadline=None, derandomize=True)
@given(_equal_lengths(8), st.randoms(use_true_random=False))
def test_dominated_ignores_key_and_seed_insertion_order(
    values: dict[str, list[float]], rnd: random.Random
):  # G1: shuffle both the keys and, per key, the seeds
    seeds = [100 + 7 * i for i in range(len(next(iter(values.values()))))]
    by_seed = {k: dict(zip(seeds, v, strict=True)) for k, v in values.items()}
    keys = list(by_seed)
    rnd.shuffle(keys)
    shuffled: dict[str, dict[int, float]] = {}
    for k in keys:
        order = list(by_seed[k])
        rnd.shuffle(order)
        shuffled[k] = {s: by_seed[k][s] for s in order}
    protected = set(keys[:1])
    assert _dominated(shuffled, protected) == _dominated(by_seed, protected)


def test_protected_arms_can_lead_and_are_never_pruned():
    assert (
        _dom({"uniform": [0.0, 0.0], "a": [0.9, 0.9]}, protected={"uniform"})[0]
        == frozenset()
    )
    assert _dom({"uniform": [0.9, 0.9], "a": [0.0, 0.0]}, protected={"uniform"}) == (
        frozenset({"a"}),
        "uniform",
    )


def test_tied_leaders_are_broken_by_priority_not_by_order_or_name():  # G1
    forward = {"b": [0.9, 0.9], "a": [0.9, 0.9], "z": [0.0, 0.0]}
    backward = dict(reversed(list(forward.items())))
    # Guard: with tie_seed 0 the smallest key has the lower priority; with 1, the higher.
    assert priority(0, "g", 1, "a") < priority(0, "g", 1, "b")
    assert priority(1, "g", 1, "a") > priority(1, "g", 1, "b")
    assert (
        _dom(forward, tie_seed=0)
        == _dom(backward, tie_seed=0)
        == (
            frozenset({"z"}),
            "b",
        )
    )
    assert (
        _dom(forward, tie_seed=1)
        == _dom(backward, tie_seed=1)
        == (
            frozenset({"z"}),
            "a",
        )
    )


def test_a_bare_string_as_protected_is_rejected():  # "uniform" would protect "u", "n", ...
    with pytest.raises(TypeError, match="protected"):
        _dom({"u": [0.0, 0.0], "a": [0.9, 0.9]}, protected="uniform")


def test_audit_maze_case_lucky_leader_on_three_seeds_prunes_nothing():  # audit defect 2
    values = {"lead": [0.32, 0.0, 0.0], **{f"z{i}": [0.0, 0.0, 0.0] for i in range(5)}}
    pruned, leader = _dom(values)
    assert leader == "lead"
    assert pruned == frozenset()


def test_keys_with_no_seeds_are_an_error():
    with pytest.raises(ValueError, match="no seeds"):
        _dominated({"a": {}, "b": {}})


# --- the storm rule (spec 4.5; rulings R-C, R-D, F13) ------------------------------------------

_STORM = {"share": 0.25, "min_failures": 3, "min_results": 8}


@pytest.mark.parametrize(
    ("n", "n_failed", "halts"),
    [
        (7, 7, False),  # fewer than 8 arms with a result never halt
        (8, 2, False),  # 25% of 8, but below the floor of 3
        (8, 3, True),
        (20, 4, False),  # ceil(0.25 * 20) = 5
        (20, 5, True),
        (62, 15, False),  # ceil(15.5) = 16
        (62, 16, True),
        (0, 0, False),
    ],
)
def test_storm_halts_at_max_of_the_floor_and_the_share(n, n_failed, halts):
    assert storm_halts(n, n_failed, **_STORM) is halts


@pytest.mark.parametrize(
    ("n", "n_failed", "kw"),
    [
        (8, 9, {}),  # more failures than arms
        (-1, 0, {}),
        (8, -1, {}),
        (8, 3, {"share": 0.0}),
        (8, 3, {"share": 1.5}),
        (8, 3, {"min_failures": 0}),
        (8, 3, {"min_results": 0}),
        (8, True, {}),
    ],
)
def test_storm_halts_rejects_bad_counts_and_settings(n, n_failed, kw):
    with pytest.raises(ValueError):
        storm_halts(n, n_failed, **{**_STORM, **kw})
