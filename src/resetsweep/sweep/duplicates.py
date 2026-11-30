"""Exact-duplicate classes of arms (spec 5.8): pure, no I/O, no arm index.

An arm whose method or score setting has no effect trains exactly like another arm, so on a
seed they share they log the same training series and so the same fingerprint
(`resetsweep.fingerprint`). The scheduler finds the classes before every cut (spec 4.3: a
class counts once for coverage) and the analysis lists them.

- **Pairs.** Two arms agree when they ran at least one seed in common and their fingerprints
  are equal on every seed they ran in common. A seed only one of them ran says nothing either
  way. A run with the empty fingerprint (a failed run has no training series) is left out, as
  if the seed had not run, so it never matches and never contradicts.
- **Classes (transitivity rule).** A class is a connected component, of two or more arms, of
  the agree relation, provided no two of its members contradict each other (both ran a seed
  and their fingerprints differ there). So a = b on seed 0 and b = c on seed 1, with a and c
  sharing no seed, is the class {a, b, c}; if a and c also ran seed 2 and differ there, the
  component is not one experiment and gives no class at all. Conservative on purpose: a missed
  class only costs coverage a place, while a false one would let coverage skip a real
  experiment.
- **Order.** Each class is sorted, and the classes are sorted, so the result depends on the
  set of runs only, never on their order or on dict or set iteration order.
- **Refused input.** Two runs of one arm on one seed raise ValueError: callers pass one ok
  result per (arm, seed).
"""

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class RunKey:
    arm: str
    seed: int
    fingerprint: str  # "" for a run without a training series


def _by_arm(runs: Iterable[RunKey]) -> dict[str, dict[int, str]]:
    out: dict[str, dict[int, str]] = {}
    for r in runs:
        seeds = out.setdefault(r.arm, {})
        if r.seed in seeds:
            raise ValueError(f"arm {r.arm!r} has two runs on seed {r.seed}")
        seeds[r.seed] = r.fingerprint
    return {
        arm: {s: fp for s, fp in seeds.items() if fp}
        for arm, seeds in out.items()
        if any(seeds.values())
    }


def _relation(a: dict[int, str], b: dict[int, str]) -> bool | None:
    """True when the two agree, False when they contradict, None when they share no seed."""
    common = a.keys() & b.keys()
    if not common:
        return None
    return all(a[s] == b[s] for s in common)


def duplicate_classes(runs: Iterable[RunKey]) -> tuple[tuple[str, ...], ...]:
    """Sets of 2+ arms that share a fingerprint on every seed they have in common, and share at
    least one seed (module docstring: the transitivity rule); each class sorted, classes
    sorted."""
    seeds_of = _by_arm(runs)
    arms = sorted(seeds_of)
    parent = {a: a for a in arms}

    def root(a: str) -> str:
        # Bounded: each step moves up a tree of at most len(arms) nodes.
        for _ in range(len(arms)):
            if parent[a] == a:
                return a
            a = parent[a]
        raise AssertionError("cycle in the union-find forest")

    contradicted: list[tuple[str, str]] = []
    for a, b in combinations(arms, 2):
        rel = _relation(seeds_of[a], seeds_of[b])
        if rel is True:
            ra, rb = root(a), root(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
        elif rel is False:
            contradicted.append((a, b))
    components: dict[str, list[str]] = {}
    for a in arms:
        components.setdefault(root(a), []).append(a)
    broken = {root(a) for a, b in contradicted if root(a) == root(b)}
    return tuple(
        sorted(
            tuple(sorted(members))
            for r, members in components.items()
            if len(members) >= 2 and r not in broken
        )
    )
