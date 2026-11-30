"""The promotion rule (spec 4.3) and the pruning intervals (spec 4.4): pure, no I/O, no arm
index.

- **Score.** `mean_score` is `math.fsum` over an arm's ok AUCs sorted by seed, divided by their
  count, so it is the same float whatever order the results arrived in.
- **Buckets.** `bucket = floor(score / tie_tol)`; two arms tie when their buckets are equal.
- **Priority.** Each candidate gets one uniform draw from its own generator,
  `decision_rng(tie_seed, *decision_id, key)`, seeded from `tie_seed` and the sha256 of that
  identity. It depends on nothing else: not on the other candidates, their order, or Python's
  `hash`. Candidates are ordered by (bucket desc, priority desc); the key only breaks an exact
  tie of two float priorities.
- **The four outcomes** (`select`), with `above` the arms in buckets above the one at the
  quota-th place and `tied` that bucket:
  - `no_selection`: candidates <= quota; all are promoted.
  - `evidence`: the tied bucket fits exactly into the places left; above + tied are promoted.
  - `tie_draw`: the tied bucket straddles the cut, the group has arms outside it, and it has at
    most `tie_share * quota` arms; above + the tied arms by priority are promoted.
  - `no_evidence`: otherwise. Above is promoted, then the places left are filled from the tied
    bucket in priority order: one arm per method not yet covered, then one per score family not
    yet covered, then by priority. Coverage stays within the quota (ruling R-A); the tied
    bucket's methods and families left with no promoted arm are recorded as uncovered.
- **Duplicates.** Arms of one exact-duplicate class count once for score-family coverage:
  picking a member covers the families of every member, so the family pass picks no second
  member of a class. Method coverage is credited to the promoted member's own method only
  (task 8 fix round 1 ruling, which narrows spec 4.3's "covers the methods ... of every
  member"): arms identical at a short rung can diverge later, so the method pass may pick a
  second member of a class for a method no promoted arm has, and a method left out for lack
  of places is recorded in `uncovered_methods`.
- **Monotone.** The rule reads only (bucket, priority, method, score family, duplicate class),
  so raising an arm's score can only keep a promoted arm promoted, and lowering it can only
  keep a cut arm cut.

Pruning (`dominated`, spec 4.4):

- **Interval.** `sd² = (prior_dof·prior_sd² + (n−1)·s²) / (prior_dof + n − 1)`, with `s² = 0`
  for one value, and the bounds are `mean ∓ beta·sd/√n`. The sd uses no other arm's data, so
  adding arms never narrows an interval.
- **Common seeds.** Every key is compared on one seed set (one checkpoint's participants);
  a key with another seed set is a `ValueError`. Values are read in seed order.
- **Minimum seeds.** With fewer than `min_seeds` seeds there is no leader and nothing is
  pruned, so a single lucky seed cannot remove anyone.
- **Leader and prune.** The leader has the highest lower bound; an exact tie of bounds goes to
  the higher `priority(tie_seed, *decision_id, key)`, as in `select`, and the key only breaks
  an exact tie of two float priorities. So neither insertion order nor names pick the leader.
  An unprotected key is pruned when its upper bound is below the leader's lower bound.
  Protected keys can lead but are never pruned.

The storm rule (`storm_halts`, spec 4.5) is here too, pure, so the scheduler and the pilot's
learnability gate share one copy of it (pre-flight ruling F13).
"""

import hashlib
import json
import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np

Reason = Literal["evidence", "tie_draw", "no_evidence", "no_selection"]


@dataclass(frozen=True)
class Candidate:
    key: str  # canonical arm key, unique within a call
    method: str
    score_family: str  # arm.score or "none"
    score: float  # mean ok AUC at the rung; finite
    n_ok: int  # >= 1
    # Id of its exact-duplicate class (task 8 fills it); a class counts once for coverage.
    dup_class: str | None = None


@dataclass(frozen=True)
class Selection:
    reason: Reason
    promoted: tuple[str, ...]  # keys, sorted
    cut: tuple[str, ...]  # keys, sorted
    tied: tuple[str, ...]  # the bucket at the cut when it straddles the cut, else ()
    # len(promoted) == min(quota, len(candidates)): coverage never adds places.
    quota: int
    # Methods of the tied bucket that no promoted arm has, sorted. A promoted arm covers its own
    # method and the families of every member of its duplicate class (module docstring).
    uncovered_methods: tuple[str, ...] = ()
    uncovered_families: tuple[str, ...] = ()  # the same for score families


def decision_rng(tie_seed: int, *identity: str | int) -> np.random.Generator:
    """A generator for one decision about one identity, from `tie_seed` and the sha256 of the
    identity's JSON. No running state, and no use of Python's `hash`."""
    _check_tie_seed(tie_seed)
    digest = hashlib.sha256(json.dumps(list(identity)).encode()).digest()
    words = [int.from_bytes(digest[i : i + 4], "little") for i in range(0, 16, 4)]
    return np.random.default_rng([tie_seed, *words])


def priority(tie_seed: int, *identity: str | int) -> float:
    return float(decision_rng(tie_seed, *identity).random())


def bucket_of(score: float, *, tie_tol: float) -> int:
    if not math.isfinite(score):
        raise ValueError(f"score must be finite, got {score!r}")
    _check_tie_tol(tie_tol)
    return math.floor(score / tie_tol)


def mean_score(aucs_by_seed: Mapping[int, float]) -> float:
    """Mean of the AUCs, summed with `math.fsum` in seed order, so arrival order cannot move it."""
    if not aucs_by_seed:
        raise ValueError("mean_score needs at least one AUC")
    values = [aucs_by_seed[s] for s in sorted(aucs_by_seed)]
    bad = [v for v in values if not math.isfinite(v)]
    if bad:
        raise ValueError(f"AUCs must be finite, got {bad}")
    return math.fsum(values) / len(values)


def select(
    candidates: Sequence[Candidate],
    *,
    quota: int,
    tie_tol: float,
    tie_share: float,
    tie_seed: int,
    decision_id: tuple[str | int, ...],
) -> Selection:
    """Promote `min(quota, len(candidates))` candidates (module docstring). Candidate c's
    priority is `priority(tie_seed, *decision_id, c.key)`: it does not depend on the others."""
    _check(
        candidates, quota=quota, tie_tol=tie_tol, tie_share=tie_share, tie_seed=tie_seed
    )
    keys = sorted(c.key for c in candidates)
    if len(candidates) <= quota:
        return Selection("no_selection", tuple(keys), (), (), quota)

    prio = {c.key: priority(tie_seed, *decision_id, c.key) for c in candidates}
    bucket = {c.key: bucket_of(c.score, tie_tol=tie_tol) for c in candidates}
    order = sorted(candidates, key=lambda c: (-bucket[c.key], -prio[c.key], c.key))
    cut_bucket = bucket[order[quota - 1].key]
    above = [c for c in order if bucket[c.key] > cut_bucket]
    tied = [c for c in order if bucket[c.key] == cut_bucket]  # in priority order
    places = quota - len(above)

    if len(tied) == places:
        return _result("evidence", keys, [*above, *tied], (), quota)
    tied_keys = tuple(sorted(c.key for c in tied))
    # A group all in one bucket never draws: there len(tied) = n > quota >= tie_share * quota.
    if len(tied) <= tie_share * quota:
        return _result("tie_draw", keys, [*above, *tied[:places]], tied_keys, quota)

    picks, covered_methods, covered_families = _stratify(
        candidates, above, tied, places
    )
    uncovered_methods = sorted({c.method for c in tied} - covered_methods)
    uncovered_families = sorted({c.score_family for c in tied} - covered_families)
    return _result(
        "no_evidence",
        keys,
        [*above, *picks],
        tied_keys,
        quota,
        uncovered_methods=tuple(uncovered_methods),
        uncovered_families=tuple(uncovered_families),
    )


def shrunk_sd(values: Sequence[float], *, prior_sd: float, prior_dof: float) -> float:
    """The sd with a fixed prior (module docstring); `s²` is the sample variance."""
    _check_prior(prior_sd=prior_sd, prior_dof=prior_dof)
    mean = mean_score(dict(enumerate(values)))
    n = len(values)
    s2 = math.fsum((v - mean) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    return math.sqrt((prior_dof * prior_sd**2 + (n - 1) * s2) / (prior_dof + n - 1))


def interval(
    values: Sequence[float], *, beta: float, prior_sd: float, prior_dof: float
) -> tuple[float, float]:
    """(lcb, ucb) = mean ∓ beta · shrunk_sd / √n."""
    if not (math.isfinite(beta) and beta > 0):
        raise ValueError(f"beta must be finite and > 0, got {beta!r}")
    mean = mean_score(dict(enumerate(values)))
    half = beta * shrunk_sd(values, prior_sd=prior_sd, prior_dof=prior_dof)
    half /= math.sqrt(len(values))
    return mean - half, mean + half


def dominated(
    values_by_key: Mapping[str, Mapping[int, float]],
    *,
    protected: Collection[str],
    min_seeds: int,
    beta: float,
    prior_sd: float,
    prior_dof: float,
    tie_seed: int,
    decision_id: tuple[str | int, ...],
) -> tuple[frozenset[str], str | None]:
    """(keys to prune, the leader's key or None) for one checkpoint (module docstring).
    `values_by_key` maps each key to its values by base seed; every key has the same seeds.
    `tie_seed` and `decision_id` (e.g. (group, rung, k)) seed the leader's tie priority."""
    if isinstance(protected, str):
        # A str is a Collection[str] of its characters: "uniform" would protect "u", "n", ...
        raise TypeError(
            f"protected must be a collection of keys, not the str {protected!r}"
        )
    if isinstance(min_seeds, bool) or not isinstance(min_seeds, int) or min_seeds < 1:
        raise ValueError(f"min_seeds must be an int >= 1, got {min_seeds!r}")
    _check_tie_seed(tie_seed)
    seed_sets = {k: frozenset(v) for k, v in values_by_key.items()}
    if len(set(seed_sets.values())) > 1:
        detail = {k: sorted(s) for k, s in sorted(seed_sets.items())}
        raise ValueError(f"every key must have the common seed set; got {detail}")
    if values_by_key and not next(iter(seed_sets.values())):
        raise ValueError(
            f"no seeds: every key has an empty seed set ({len(seed_sets)} keys)"
        )
    bounds = {
        k: interval(
            [v[s] for s in sorted(v)], beta=beta, prior_sd=prior_sd, prior_dof=prior_dof
        )
        for k, v in values_by_key.items()
    }
    seeds = next(iter(seed_sets.values()), frozenset())
    if len(seeds) < min_seeds:
        return frozenset(), None
    prio = {k: priority(tie_seed, *decision_id, k) for k in bounds}
    leader = min(bounds, key=lambda k: (-bounds[k][0], -prio[k], k))
    best_lcb = bounds[leader][0]
    pruned = frozenset(
        k for k, (_, ucb) in bounds.items() if k not in protected and ucb < best_lcb
    )
    if leader in pruned:
        raise AssertionError(f"leader {leader!r} pruned against its own bound")
    return pruned, leader


def _check_prior(*, prior_sd: float, prior_dof: float) -> None:
    if not (math.isfinite(prior_sd) and prior_sd > 0):
        raise ValueError(f"prior_sd must be finite and > 0, got {prior_sd!r}")
    if not (math.isfinite(prior_dof) and prior_dof > 0):
        raise ValueError(f"prior_dof must be finite and > 0, got {prior_dof!r}")


def _check_tie_seed(tie_seed: int) -> None:
    if isinstance(tie_seed, bool) or not isinstance(tie_seed, int) or tie_seed < 0:
        raise ValueError(f"tie_seed must be a non-negative int, got {tie_seed!r}")


def _check_tie_tol(tie_tol: float) -> None:
    if not (math.isfinite(tie_tol) and tie_tol > 0):
        raise ValueError(f"tie_tol must be finite and > 0, got {tie_tol!r}")


def _check(
    candidates: Sequence[Candidate],
    *,
    quota: int,
    tie_tol: float,
    tie_share: float,
    tie_seed: int,
) -> None:
    """Every argument is checked here, before any early return, so a bad config fails even
    when the group has room for every candidate."""
    _check_tie_tol(tie_tol)
    _check_tie_seed(tie_seed)
    if quota < 0:
        raise ValueError(f"quota must be >= 0, got {quota}")
    if quota == 0 and candidates:
        # quota is ceil(n / eta) over the arms that entered the rung, a superset of these.
        raise ValueError(f"quota 0 with {len(candidates)} candidates")
    if not (0.0 <= tie_share <= 1.0):
        raise ValueError(f"tie_share must be in [0, 1], got {tie_share!r}")
    repeated = _repeated_keys(candidates)
    if repeated:
        raise ValueError(f"candidate keys must be unique; repeated: {repeated}")
    for c in candidates:
        if not math.isfinite(c.score):
            raise ValueError(f"candidate {c.key!r} has a non-finite score {c.score!r}")
        if c.n_ok < 1:
            raise ValueError(
                f"candidate {c.key!r} has n_ok {c.n_ok}; it needs an ok seed"
            )


def _repeated_keys(candidates: Sequence[Candidate]) -> list[str]:
    seen: set[str] = set()
    repeated: set[str] = set()
    for c in candidates:
        (repeated if c.key in seen else seen).add(c.key)
    return sorted(repeated)


def _stratify(
    candidates: Sequence[Candidate],
    above: Sequence[Candidate],
    tied: Sequence[Candidate],
    places: int,
) -> tuple[list[Candidate], set[str], set[str]]:
    """Fill `places` from `tied` (in priority order): one per uncovered method, then one per
    uncovered score family, then by priority. Returns the picks and what is covered."""
    classes: dict[str, list[Candidate]] = {}
    for c in candidates:
        if c.dup_class is not None:
            classes.setdefault(c.dup_class, []).append(c)

    def members(c: Candidate) -> list[Candidate]:
        return [c] if c.dup_class is None else classes[c.dup_class]

    covered_methods: set[str] = set()
    covered_families: set[str] = set()

    def cover(arms: Iterable[Candidate]) -> None:
        # A promoted arm covers its own method only (fix round 1 ruling on task 8: arms that
        # are identical at a short rung can diverge later, so a class spanning methods must
        # not leave a method out), and the score families of every member of its class.
        for a in arms:
            covered_methods.add(a.method)
            for m in members(a):
                covered_families.add(m.score_family)

    cover(above)
    picks: list[Candidate] = []
    picked: set[str] = set()

    def take(c: Candidate) -> None:
        picks.append(c)
        picked.add(c.key)
        cover([c])

    # Picking a class member covers every member's families, so the family pass never picks a
    # second member of a class; the method pass may, for a method no promoted arm has yet.
    for wants in (
        lambda c: c.method not in covered_methods,
        lambda c: c.score_family not in covered_families,
    ):
        for c in tied:
            if len(picks) == places:
                break
            if c.key not in picked and wants(c):
                take(c)
    for c in tied:
        if len(picks) == places:
            break
        if c.key not in picked:
            take(c)
    if len(picks) != places:
        raise AssertionError(
            f"filled {len(picks)} of {places} places from {len(tied)} tied"
        )
    return picks, covered_methods, covered_families


def _result(
    reason: Reason,
    keys: Sequence[str],
    promoted: Sequence[Candidate],
    tied: tuple[str, ...],
    quota: int,
    *,
    uncovered_methods: tuple[str, ...] = (),
    uncovered_families: tuple[str, ...] = (),
) -> Selection:
    up = {c.key for c in promoted}
    if len(up) != min(quota, len(keys)):
        raise AssertionError(
            f"promoted {len(up)} for quota {quota} of {len(keys)} candidates"
        )
    return Selection(
        reason=reason,
        promoted=tuple(k for k in keys if k in up),
        cut=tuple(k for k in keys if k not in up),
        tied=tied,
        quota=quota,
        uncovered_methods=uncovered_methods,
        uncovered_families=uncovered_families,
    )


def storm_halts(
    n: int, n_failed: int, *, share: float, min_failures: int, min_results: int
) -> bool:
    """The failure-storm rule (spec 4.5, rulings R-C and R-D), for one checkpoint level: of the
    `n` arms with a result on the slot, `n_failed` had a training or non-finite failure there.
    The group halts when `n >= min_results` and `n_failed >= max(min_failures, ceil(share n))`.
    The one copy of the rule: the scheduler and the pilot's gate both call it (ruling F13)."""
    for name, value in (
        ("n", n),
        ("n_failed", n_failed),
        ("min_failures", min_failures),
        ("min_results", min_results),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be an int >= 0, got {value!r}")
    if min_failures < 1 or min_results < 1:
        raise ValueError(
            f"min_failures and min_results must be >= 1, got {min_failures}, {min_results}"
        )
    if n_failed > n:
        raise ValueError(f"n_failed {n_failed} is more than the n = {n} arms counted")
    if not (math.isfinite(share) and 0.0 < share <= 1.0):
        raise ValueError(f"share must be in (0, 1], got {share!r}")
    # The share as the decimal it was written as: ceil(0.3 * 10) on floats is 4, not 3.
    threshold = max(min_failures, math.ceil(Fraction(repr(share)) * n))
    return n >= min_results and n_failed >= threshold
