# Sweep Audit Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix every defect the 2026-11-28 audit found in the reset-curriculum sweep's selection, methods, measurements, training safety and analysis, each with a test, so that the next sweep's results can be trusted.

**Architecture:** The scheduler's rules move into pure modules (`sweep/selection.py`, `sweep/decisions.py`, `sweep/duplicates.py`) that take no arm index and no I/O; `sweep/scheduler.py` stays the state machine and calls them. A pilot mode of `sweep-run` runs fixed job lists and feeds a learnability gate. Method, measurement and training fixes are local to their modules, joined by one new shared object, the reset ledger.

**Tech Stack:** Python 3.12, uv, PyTorch, numpy, pytest + Hypothesis, ruff, pyright. MuJoCo Warp in CPU mode for the few tests that need a simulator.

**Spec:** `docs/superpowers/specs/2026-11-28-sweep-audit-fixes-design.md`. The audit it answers: `docs/audit/2026-11-28/AUDIT-FINAL.md` and `W1`–`W5` beside it. Read the spec section a task names before starting the task.

## Global Constraints

- **Branch:** `fix/sweep-audit`. Do not push.
- **Test-first.** Write the test, run it, see it fail for the stated reason, then write the code. A test that passes before the code exists is reported, not kept as is.
- **Per-task gate, all four, before the commit:**
  - `uv run pytest -q -m "not slow"`: all pass. **Never run the slow tests** in this plan, except in Task 28, which runs each `slow`-marked test once to time it.
  - `uv run ruff check src tests` and `uv run ruff format --check src tests`: clean.
  - `uv run pyright src tests`: **17 errors, the known pre-existing ones. Add none.**
- **No network and no GPU.** No W&B calls, no RunPod calls, no `sweep-launch` without `--dry-run`, no CUDA. Nothing in this plan spends money.
- **Never open `.env`.**
- **Mock or patch the expensive parts** (training, simulation, the worker pool) in tests, unless that cost is what the test is about. Scheduler tests use an in-memory scheduler and synthetic results. Method tests use the fakes in `tests/methods/conftest.py`. Aim for under a second per test.
- **Commits:** Conventional Commits, one per task, each ending with the trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Tests that pin a replaced rule.** Some existing tests assert behaviour the spec replaces (the index tie-break, UCB promotion, the sd floor, 1 seed at rung 0, three retries for protected arms, the rung-0 key). Delete such a test in the task that replaces its rule, and list each deleted test in the commit body with the spec section that replaces it. Any other failing test means the code is wrong: fix the code, never the test. If a test looks wrong and is not on that list, stop and report.
- **Exact values from the spec:**
  - `seeds_per_rung = (2, 3, 5)`; rung `r` runs seeds `100 r + k`; a retry after a training failure adds `1000 j`; an infrastructure reissue keeps the seed.
  - `eta = 3`, `beta = 2.0`, `prior_sd = 0.20`, `prior_dof = 2.0`, `min_seeds_prune = 2`.
  - `tie_tol = 0.005`, `tie_share = 0.5`. Stratified coverage stays within the quota: no extension, and the ladder keeps `ceil(n / eta)`. A group has at most 8 non-protected methods and 10 score families (family = `arm.score` or `"none"`).
  - Pruning runs only at rung ≥ 1 and at rung checkpoints (spec §4.4); the storm check runs at every checkpoint, on the slot it completes (spec §4.5); an arm becomes `failed` only at the rung's last checkpoint.
  - `RETRIES = 1`, `INFRA_RETRIES = 2`, `storm_share = 0.25`, `storm_min_failures = 3`, `storm_min_results = 8`: a checkpoint halts the group when at least 8 arms have a result on its slot and at least `max(3, ceil(0.25 n))` of them had a training failure there.
  - Rank `beta = 1.0`. Plan, promotion and refresh interval `2.0` episode lengths. Exploratory replacement `0.1`. A `buffer_scored` slot is eligible for replacement after 3 fresh outcomes, whatever its trust.
  - `phased`: 4 trajectories. Gate: success `0.02`, rise `0.02`. Confirmation: 8 paired seeds.
- **Randomness.** Every draw comes from a seeded generator, and the seed is stored with the result it produced. No decision may read an arm's index, its position in a list, or the order of its name. A tie priority is drawn per arm, `decision_rng(tie_seed, group, rung, arm_key)`, never from a position among the other candidates. Means are `math.fsum` over values sorted by base seed.
- **Style.** Type every signature. Raise a specific exception on bad input; never continue with a default. Bound every loop. Update the module docstring in the same task when a rule in it changes.
- **Scope.** Do not touch `src/resetsweep/results/dashboard/`, the launcher's pod logic beyond task 11, or the audit files under `docs/audit/`.

## Review Focus

Inputs the spec implies and that are most likely to bite. Each has its test in the task named.

1. **A sweep resumed in the middle of a rung, after a tie draw.** The loaded scheduler must not draw again: the promoted set, the decision log and `tie_seed` are the saved ones. Test in task 4.
2. **A group whose non-protected arms all fail, or that halts.** The promotion closes with nothing promoted, no crash, and the group has a declared state; the other groups go on. Test in task 5.
3. **A result that arrives for an arm that is already pruned, failed or halted.** It is recorded, changes no status and adds no decision. Test in task 5.
4. **A stale gate file.** A verdict measured at another budget, env count or PPO setting stops the sweep with a message that names the task; it is never silently accepted. Test in task 11.
5. **A training series with NaN in it** (a rollout in which no episode ended has a NaN curriculum return). The fingerprint treats NaN as a value, so two such runs match only when every other number matches. Test in task 8.

**Global invariants** (spec §4.11). Each must hold for the whole scheduler and is pinned by a scheduler-level test, named here and written in the task given:

- **G1. No decision depends on arm order, arm names, arrival order, dict or set iteration order, or float summation order.** `test_survivors_do_not_depend_on_the_order_of_the_arm_list` (task 4); `test_renaming_methods_leaves_each_methods_share_of_finalists_unchanged` (task 7); `test_pruned_set_does_not_depend_on_arrival_order_within_a_rung` and `test_pruned_set_is_the_same_for_any_arrival_order` (task 5); `test_mean_score_does_not_depend_on_summation_order` (task 1); `test_no_decision_depends_on_result_arrival_order`, `test_no_decision_depends_on_the_hash_seed` and `test_a_bucket_does_not_flip_with_arrival_order` (task 27).
- **G2. Every decision is reproducible from (state, tie_seed).** `test_tie_seed_and_decisions_survive_save_and_load`, `test_a_resumed_sweep_does_not_draw_again`, `test_a_changed_tie_seed_on_resume_is_refused` (task 4); `test_resume_through_load_equals_an_uninterrupted_run` (task 7); `test_every_promotion_is_recomputed_from_its_record` (task 27).
- **G3. Every stopped arm has exactly one logged reason, consistent with its decision.** `test_every_stopped_arm_has_exactly_one_logged_reason` (task 7), with isolated failures and a failure storm injected.
- **G4. Coverage never exceeds the budget.** `test_coverage_fits_within_the_quota_and_records_what_it_left_out` and `test_a_large_group_covers_every_method_and_family` (task 1); `test_an_all_zero_sweep_uses_exactly_the_planned_totals` (task 7); `test_no_sweep_exceeds_its_planned_budget` (task 27).
- **G5. Anchors are never behind.** `test_anchors_are_never_behind` and `test_no_arm_is_compared_against_an_anchor_with_fewer_seeds` (task 6); `test_anchors_are_never_behind_in_a_whole_sweep` (task 27).

---

## File Structure

```
src/resetsweep/
  types.py                 + FailureKind, NonFiniteError, ResetLedger, Outcomes.first_success_step
  fingerprint.py           NEW  hash of a run's training series
  train.py                 RunResult v3; first success; wall split; guard; optimizer steps; ledger metrics
  ppo/update.py            kl_policy; finite check before each step; steps planned
  sweep/selection.py       NEW  pure: buckets, priorities, promotion, intervals, domination
  sweep/decisions.py       NEW  Decision record, reason classes, JSON codec
  sweep/duplicates.py      NEW  pure: duplicate classes from (arm, seed, fingerprint)
  sweep/scheduler.py       SchedulerConfig, state v3, calls the three modules
  sweep/stats.py           rung0_key and rung0_group_keys removed
  sweep/report.py          group states, provisional, pruned finalists, reasons, seed policy
  sweep/pilot.py           NEW  PilotSpec (TOML), PilotScheduler
  sweep/learnability.py    NEW  pure: gate verdicts, the gate file
  sweep/arms.py            group_label; arm_space(tasks=, variants=); own_success frontier arm
  sweep/main.py            SchedulerConfig from settings; pilot mode; gate enforcement
  sweep/pool.py            failure kinds
  launch/launcher.py       --pilot
  methods/base.py          ledger writes in mix_task_start; diagnostics contract
  methods/_slots.py        interval in episodes; eligibility; lifetime
  methods/_population.py   uninformative-score rule; interval in episodes; plan log
  methods/{buffer_scored,own_success,phased,visited,walk,proposal}.py
  scores/base.py           average ranks; beta 1.0
  scores/side_models.py    sticky trust; standardised features; loss
  sim/env.py               first success step; ledger settle
  tasks/{base,arm,claw,...}.py   cheap validity; action_cost
  results/analysis.py      cross-check by arm_id; per-arm seeds; duplicates table
  results/paired.py        NEW  sign-flip test, attainable p, power
pilots/*.toml              NEW  the pilot specs of spec §10
tests/                     one test file per new module; existing files extended
  conftest.py              make_result; make_outcomes (moved from tests/scores/conftest.py)
  sweep/sweep_sim.py       synthetic sweeps (task 7)
  sweep/test_invariants.py the global invariants at scheduler level (task 27)
```

---

### Task 1: Selection: the promotion rule

Spec §4.3, §4.11 (G1, G4).

**Files:**
- Create: `src/resetsweep/sweep/selection.py`
- Test: `tests/sweep/test_selection.py`

**Interfaces:**
- Consumes: nothing from the repo. `numpy` only.
- Produces:
  ```python
  Reason = Literal["evidence", "tie_draw", "no_evidence", "no_selection"]

  @dataclass(frozen=True)
  class Candidate:
      key: str            # canonical arm key, unique within a call
      method: str
      score_family: str   # arm.score or "none"
      score: float        # mean ok AUC at the rung; finite
      n_ok: int           # >= 1
      dup_class: str | None = None   # id of its exact-duplicate class (task 8 fills it); a class counts once for coverage

  @dataclass(frozen=True)
  class Selection:
      reason: Reason
      promoted: tuple[str, ...]   # keys, sorted
      cut: tuple[str, ...]        # keys, sorted
      tied: tuple[str, ...]       # the bucket at the cut when it straddles the cut, else ()
      quota: int                  # len(promoted) == min(quota, len(candidates)): coverage never adds places
      uncovered_methods: tuple[str, ...] = ()    # methods of the tied bucket left with no promoted arm, sorted
      uncovered_families: tuple[str, ...] = ()   # the same for score families

  def decision_rng(tie_seed: int, *identity: str | int) -> np.random.Generator
  def priority(tie_seed: int, *identity: str | int) -> float      # decision_rng(tie_seed, *identity).random()
  def bucket_of(score: float, *, tie_tol: float) -> int
  def mean_score(aucs_by_seed: Mapping[int, float]) -> float      # math.fsum of the values sorted by seed, / n
  def select(candidates: Sequence[Candidate], *, quota: int, tie_tol: float, tie_share: float,
             tie_seed: int, decision_id: tuple[str | int, ...]) -> Selection
      # candidate c's priority is priority(tie_seed, *decision_id, c.key): it does not depend on the other candidates
  ```

- [ ] **Step 1: Write the failing tests.** Helpers in the test file: `_c(key, score, method="m", fam="f", n_ok=2, dup_class=None) -> Candidate`; `_sel(cands, quota, seed=0)` calling `select(..., tie_tol=0.005, tie_share=0.5, tie_seed=seed, decision_id=("g", 0))`; `_zero_group()` building every non-protected rung-0 arm of `maze` from `arm_space("rung0")` (62 today: 8 methods, 10 score families) as candidates at score 0.0 with `key=arm.label()` and `score_family=arm.score or "none"`; `_q(cands) = math.ceil(len(cands) / 3)`.
  ```python
  def test_distinct_scores_promote_the_top_quota():
      s = _sel([_c("a", 0.5), _c("b", 0.4), _c("c", 0.3), _c("d", 0.2)], quota=2)
      assert (s.reason, s.promoted, s.cut, s.tied, s.uncovered_methods) == ("evidence", ("a", "b"), ("c", "d"), (), ())

  def test_fewer_candidates_than_quota_is_no_selection():
      s = _sel([_c("a", 0.1), _c("b", 0.0)], quota=5)
      assert (s.reason, s.promoted, s.cut) == ("no_selection", ("a", "b"), ())

  def test_scores_in_one_bucket_tie():
      assert bucket_of(0.0, tie_tol=0.005) == bucket_of(0.0049, tie_tol=0.005) == 0
      assert bucket_of(0.005, tie_tol=0.005) == 1

  def test_small_tie_at_the_cut_is_a_draw_among_the_tied():
      cands = [_c(f"hi{i}", 0.9) for i in range(4)] + [_c(f"mid{i}", 0.5) for i in range(3)] \
            + [_c(f"lo{i}", 0.1) for i in range(5)]
      s = _sel(cands, quota=6)
      assert s.reason == "tie_draw" and set(s.tied) == {"mid0", "mid1", "mid2"}
      assert {f"hi{i}" for i in range(4)} <= set(s.promoted) and len(s.promoted) == 6
      assert all(k.startswith("lo") or k.startswith("mid") for k in s.cut)

  def test_all_zero_group_covers_every_method_and_score_family():
      cands = _zero_group()
      s = _sel(cands, quota=_q(cands))
      by_key = {c.key: c for c in cands}
      assert s.reason == "no_evidence" and len(s.tied) == len(cands)
      assert {by_key[k].method for k in s.promoted} == {c.method for c in cands}       # 8 methods
      assert {by_key[k].score_family for k in s.promoted} == {c.score_family for c in cands}   # 10 families
      assert len({c.score_family for c in cands}) == 10
      assert (len(s.promoted), s.uncovered_methods, s.uncovered_families) == (_q(cands), (), ())
      # quota 21 >= 8 + 10, so coverage fits

  def test_large_tie_keeps_the_arms_above_it_and_stratifies_the_rest():
      zero = _zero_group()
      top = [replace(c, score=0.3) for c in zero[:9]]
      s = _sel(top + zero[9:], quota=_q(zero))
      assert s.reason == "no_evidence" and {c.key for c in top} <= set(s.promoted)

  def test_coverage_fits_within_the_quota_and_records_what_it_left_out():   # G4, ruling R-A
      # 12 arms: 4 methods x the same 3 scores, all zero; quota 4. The 4 places go one per method; the families
      # those 4 arms happen to have are covered, and the rest of the 3 are recorded as left out.
      cands = [_c(f"m{m}/s{j}", 0.0, f"m{m}", f"s{j}") for m in range(4) for j in range(3)]
      fams = {c.key: c.score_family for c in cands}; left_out = set()
      for seed in range(60):                              # P(a family is never left out in 60 seeds) = 0.8**60, about 2e-6
          s = _sel(cands, quota=4, seed=seed)
          assert (s.reason, len(s.promoted), s.uncovered_methods) == ("no_evidence", 4, ())
          assert {k.split("/")[0] for k in s.promoted} == {"m0", "m1", "m2", "m3"}           # every method
          assert set(s.uncovered_families) == {"s0", "s1", "s2"} - {fams[k] for k in s.promoted}
          left_out |= set(s.uncovered_families)
      assert left_out == {"s0", "s1", "s2"}               # guard: each family was left out, and recorded, at some seed
      # 8 methods with one arm each and quota 3: 5 methods cannot be covered, and say so
      s = _sel([_c(f"m{m}", 0.0, f"m{m}", "f") for m in range(8)], quota=3)
      assert len(s.promoted) == 3 and len(s.uncovered_methods) == 5

  def test_a_large_group_covers_every_method_and_family():                  # G4: room in the quota
      cands = _zero_group(); s = _sel(cands, quota=_q(cands))
      by_key = {c.key: c for c in cands}
      assert {by_key[k].method for k in s.promoted} == {c.method for c in cands}
      assert {by_key[k].score_family for k in s.promoted} == {c.score_family for c in cands}
      assert len(s.promoted) == _q(cands)

  def test_a_duplicate_class_counts_once_for_coverage():                     # spec 4.3, review 1 worst case 6
      # 6 ball arms that are one duplicate class (families f0..f5) and 6 distinct buf arms (g0..g5); all zero.
      # quota 4: one ball pick covers f0..f5, so the family pass gives the other 2 places to buf.
      cands = [_c(f"b{i}", 0.0, "ball", f"f{i}", dup_class="B") for i in range(6)] + [_c(f"u{i}", 0.0, "buf", f"g{i}") for i in range(6)]
      for seed in range(20):
          s = _sel(cands, quota=4, seed=seed)
          assert len(s.promoted) == 4 and sum(k.startswith("b") for k in s.promoted) == 1
          assert len(s.uncovered_families) == 3 and all(f.startswith("g") for f in s.uncovered_families)

  def test_mean_score_does_not_depend_on_summation_order():                  # G1, review 1 worst case 3
      naive_a, naive_b = (0.1 + 0.2) + 0.3, (0.3 + 0.2) + 0.1
      assert naive_a != naive_b and bucket_of(naive_a / 3, tie_tol=0.005) != bucket_of(naive_b / 3, tie_tol=0.005)   # guard: 40 vs 39
      assert mean_score({0: 0.1, 1: 0.2, 2: 0.3}) == mean_score({2: 0.3, 1: 0.2, 0: 0.1}) == math.fsum([0.1, 0.2, 0.3]) / 3

  @given(st.dictionaries(st.integers(0, 2999), st.floats(0.0, 1.0), min_size=1, max_size=8), st.randoms(use_true_random=False))
  def test_mean_score_is_the_same_float_for_any_insertion_order(values, rnd):
      items = list(values.items()); rnd.shuffle(items)
      assert mean_score(dict(items)) == mean_score(values)                       # exact equality, not approx

  def test_dropping_a_cut_candidate_leaves_the_tie_draw_winners():           # review 1 worst case 4
      cands = [_c(f"hi{i}", 0.9) for i in range(4)] + [_c(f"mid{i}", 0.5) for i in range(3)] \
            + [_c(f"lo{i}", 0.1) for i in range(5)]
      for seed in range(20):
          before = _sel(cands, 6, seed)
          after = _sel([c for c in cands if c.key != "lo0"], 6, seed)
          assert before.reason == after.reason == "tie_draw" and after.promoted == before.promoted

  @given(st.integers(0, 2**31 - 1), st.integers(0, 19))
  def test_one_candidate_dropping_out_moves_at_most_one_place(seed, gone):     # review 1 worst case 4
      # 20 tied arms of one method and one family: after coverage, places go by priority alone.
      cands = [_c(f"k{i}", 0.0) for i in range(20)]
      before = _sel(cands, 7, seed); after = _sel([c for c in cands if c.key != f"k{gone}"], 7, seed)
      if f"k{gone}" in before.promoted:
          assert set(before.promoted) - {f"k{gone}"} <= set(after.promoted) and len(set(after.promoted) - set(before.promoted)) == 1
      else:
          assert after.promoted == before.promoted

  def test_same_seed_same_draw_and_seeds_differ():
      cands = _zero_group()
      assert _sel(cands, _q(cands), seed=3) == _sel(cands, _q(cands), seed=3)
      assert len({_sel(cands, _q(cands), seed=s).promoted for s in range(10)}) >= 2

  @given(st.permutations(range(20)), st.integers(0, 2**31 - 1),
         st.lists(st.sampled_from([0.0, 0.0, 0.0, 0.2, 0.2, 0.61, 0.9]), min_size=20, max_size=20))
  def test_selection_does_not_depend_on_the_order_of_the_list(perm, seed, scores):
      cands = [_c(f"k{i}", scores[i], f"m{i % 4}", f"f{i % 5}") for i in range(20)]
      assert _sel([cands[i] for i in perm], 7, seed) == _sel(cands, 7, seed)

  def test_renaming_methods_leaves_each_methods_share_unchanged():
      # 8 methods x 6 arms, all zero. Names m0..m7, then renamed so the alphabetical order reverses.
      def share(names):
          hits = Counter()
          for seed in range(400):
              cands = [_c(f"{names[m]}/a{j}", 0.0, names[m], f"f{j}") for m in range(8) for j in range(6)]
              for k in _sel(cands, 16, seed).promoted:
                  hits[names.index(k.split("/")[0])] += 1
          return {m: hits[m] / (400 * 6) for m in range(8)}
      a, b = share([f"m{i}" for i in range(8)]), share([f"z{7 - i}" for i in range(8)])
      assert all(abs(a[m] - b[m]) < 0.06 for m in range(8))
      assert max(a.values()) - min(a.values()) < 0.06            # no method is favoured

  def test_expansions_are_promoted_at_the_same_rate_as_originals():
      # 21 originals and their 42 p_task variants: same method and score family, all zero.
      orig = var = 0
      for seed in range(300):
          cands = [_c(f"o{i}", 0.0, f"m{i % 2}", f"f{i % 7}") for i in range(21)] \
                + [_c(f"v{i}", 0.0, f"m{i % 2}", f"f{i % 7}") for i in range(42)]
          p = _sel(cands, 21, seed).promoted
          orig += sum(k.startswith("o") for k in p); var += sum(k.startswith("v") for k in p)
      assert abs(orig / (300 * 21) - var / (300 * 42)) < 0.05

  @given(st.integers(0, 2**31 - 1), st.integers(0, 19), st.floats(0.0, 1.0),
         st.lists(st.floats(0.0, 1.0), min_size=20, max_size=20))
  def test_promotion_is_monotone(seed, i, new, scores):
      cands = [_c(f"k{i}", scores[i], f"m{i % 4}", f"f{i % 5}") for i in range(20)]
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
          with pytest.raises(ValueError): _sel(bad, 1)
      with pytest.raises(ValueError): _sel([_c("a", 0.1)], -1)
      for bad_mean in ({}, {0: math.nan}):
          with pytest.raises(ValueError): mean_score(bad_mean)
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/sweep/test_selection.py -q`. Expected: FAIL, `ModuleNotFoundError: resetsweep.sweep.selection`.
- [ ] **Step 3: Implement `selection.py`.** The algorithm of `select`, which the tests do not fully determine:
  ```
  prio[c] = priority(tie_seed, *decision_id, c.key)   # one draw per arm, independent of scores and of the other candidates
  if n <= quota: return no_selection, all promoted
  order = candidates by (bucket desc, prio desc, key asc)   # the key only breaks an exact tie of two float priorities
  cut_bucket = bucket of order[quota - 1]
  above = buckets > cut_bucket; tied = bucket == cut_bucket; below = the rest
  places = quota - len(above)
  if len(tied) == places: return evidence (above + tied promoted; Selection.tied = ())
  all_one_bucket = not above and not below
  if not all_one_bucket and len(tied) <= tie_share * quota:
      return tie_draw: above + the first `places` of tied in prio order
  # no_evidence: walk tied in prio order, three passes, never picking an arm twice, never more than `places`
  members(c) = every candidate with c's dup_class, or [c] when dup_class is None
  covered_methods, covered_families = the methods and families of members(a) for every a in `above`
  pass 1: while len(picks) < places: pick the next arm whose method is not covered and whose dup_class has no pick;
          mark the methods and families of members(arm) covered
  pass 2: the same, for an arm whose score family is not covered
  pass 3: pick in prio order until len(picks) == places
  uncovered_methods / uncovered_families = those of `tied` still not covered, sorted
  ```
  `decision_rng` seeds `np.random.default_rng` with `[tie_seed, *four 32-bit words of sha256(json.dumps(identity))]`, so it does not use Python's `hash`. `mean_score` raises `ValueError` on an empty mapping or a non-finite value.
- [ ] **Step 4: Run.** Same command. Expected: PASS. Then the per-task gate.
- [ ] **Step 5: Commit.** `feat(sweep): position-free promotion with per-arm seeded ties and stratified coverage within the quota`

---

### Task 2: Selection: intervals and pruning

Spec §4.4.

**Files:**
- Modify: `src/resetsweep/sweep/selection.py`
- Test: `tests/sweep/test_selection.py`

**Interfaces:**
- Produces:
  ```python
  def shrunk_sd(values: Sequence[float], *, prior_sd: float, prior_dof: float) -> float
  def interval(values: Sequence[float], *, beta: float, prior_sd: float, prior_dof: float) -> tuple[float, float]   # (lcb, ucb)
  def dominated(values_by_key: Mapping[str, Mapping[int, float]], *, protected: Collection[str],
                min_seeds: int, beta: float, prior_sd: float, prior_dof: float) -> tuple[frozenset[str], str | None]
      # (keys to prune, the leader's key or None). Values are keyed by base seed, and every key must have the
      # same seed set (the participants of one checkpoint, spec 4.4): ValueError otherwise. Each key's values
      # are taken in seed order, so the means are summed in one order whatever the mapping's insertion order.
  ```

- [ ] **Step 1: Write the failing tests.** `_dom(values, protected=())` turns each list into `{seed: value}` by position and calls `dominated(..., min_seeds=2, beta=2.0, prior_sd=0.20, prior_dof=2.0)`. `_equal_lengths(max_keys)` is the strategy `st.integers(1, 5).flatmap(lambda n: st.dictionaries(st.text("abcdef", min_size=1, max_size=3), st.lists(st.floats(0.0, 1.0), min_size=n, max_size=n), min_size=2, max_size=max_keys))`.
  ```python
  def test_shrunk_sd_hand_computed():
      assert shrunk_sd([0.0, 0.0], prior_sd=0.20, prior_dof=2.0) == pytest.approx(0.1632993, abs=1e-6)   # sqrt(2*0.04/3)
      assert shrunk_sd([0.3], prior_sd=0.20, prior_dof=2.0) == pytest.approx(0.20)
      assert shrunk_sd([0.0, 1.0], prior_sd=0.20, prior_dof=2.0) == pytest.approx(0.4396969, abs=1e-6)   # sqrt((0.08+0.5)/3)

  def test_interval_hand_computed():
      lo, hi = interval([0.9, 0.9], beta=2.0, prior_sd=0.20, prior_dof=2.0)
      assert (lo, hi) == (pytest.approx(0.6690599, abs=1e-6), pytest.approx(1.1309401, abs=1e-6))

  def test_clear_leader_with_two_seeds_prunes_a_zero_arm_with_two_seeds():
      assert _dom({"lead": [0.9, 0.9], "zero": [0.0, 0.0], "mid": [0.5, 0.5]}) == (frozenset({"zero"}), "lead")

  def test_weak_leader_does_not_prune():
      assert _dom({"lead": [0.32, 0.32], "zero": [0.0, 0.0]})[0] == frozenset()

  @given(st.integers(2, 100), st.floats(0.0, 1.0, exclude_min=True))
  def test_lucky_seed_prunes_nothing(m, x):                      # W2 section 3.2
      values = {"lead": [x], **{f"z{i}": [0.0] for i in range(m - 1)}}
      assert _dom(values) == (frozenset(), None)

  @given(_equal_lengths(12))
  def test_pruned_arms_and_their_leader_have_the_minimum_seeds(values):
      pruned, leader = _dom(values)
      n = len(next(iter(values.values())))
      if n < 2:
          assert (pruned, leader) == (frozenset(), None)          # nobody has the minimum seeds
      else:
          assert not pruned or (leader is not None and leader not in pruned)

  @given(_equal_lengths(8), st.integers(1, 40))
  def test_adding_zero_arms_never_prunes_more_of_the_others(values, extra):   # the prior does not shrink
      n = len(next(iter(values.values())))
      more = {**values, **{f"zero{i}": [0.0] * n for i in range(extra)}}
      assert _dom(more)[0] & set(values) == _dom(values)[0]

  def test_keys_with_different_seed_sets_are_an_error():                     # comparisons are on common seeds
      with pytest.raises(ValueError, match="common"): _dom({"a": [0.1, 0.2], "b": [0.3]})
      with pytest.raises(ValueError, match="common"):
          dominated({"a": {0: 0.1, 1: 0.2}, "b": {0: 0.3, 7: 0.4}}, protected=(), min_seeds=2, beta=2.0, prior_sd=0.20, prior_dof=2.0)

  def test_insertion_order_of_the_seeds_changes_nothing():                   # G1
      kw = dict(protected=(), min_seeds=2, beta=2.0, prior_sd=0.20, prior_dof=2.0)
      a = dominated({"lead": {0: 0.1, 1: 0.2, 2: 0.3}, "z": {0: 0.0, 1: 0.0, 2: 0.0}}, **kw)
      b = dominated({"lead": {2: 0.3, 1: 0.2, 0: 0.1}, "z": {2: 0.0, 1: 0.0, 0: 0.0}}, **kw)
      assert a == b

  def test_protected_arms_can_lead_and_are_never_pruned():
      assert _dom({"uniform": [0.0, 0.0], "a": [0.9, 0.9]}, protected={"uniform"})[0] == frozenset()
      assert _dom({"uniform": [0.9, 0.9], "a": [0.0, 0.0]}, protected={"uniform"}) == (frozenset({"a"}), "uniform")
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/sweep/test_selection.py -q`. Expected: the new tests FAIL with `ImportError`.
- [ ] **Step 3: Implement.** `sd² = (prior_dof·prior_sd² + (n−1)·s²) / (prior_dof + n − 1)`, with `s² = 0` for `n = 1`; bounds `mean ∓ beta·sd/√n`, the mean by `math.fsum`. The leader is the key with the highest lower bound among keys with at least `min_seeds` values (ties: the smallest key, which changes nothing, since the bound is what prunes). A key is pruned when it is not protected, has at least `min_seeds` values and its upper bound is below the leader's lower bound.
- [ ] **Step 4: Run.** Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `feat(sweep): pruning intervals with a fixed prior and a minimum seed count`

---

### Task 3: Mean-AUC ranking key; run result v3 (failure kinds, first success)

Spec §4.3 (key), §4.5 (kinds), §6 (first success).

**Files:**
- Modify: `src/resetsweep/types.py`, `src/resetsweep/train.py:141-160, 729-748, 814-845`, `src/resetsweep/sweep/pool.py:167-184` and its callers, `src/resetsweep/sweep/main.py:808-865`, `src/resetsweep/sweep/stats.py:112-157` (delete), `src/resetsweep/sweep/scheduler.py:114, 135, 615-624, 904-919`, `src/resetsweep/sweep/report.py:409-415, 428-434`, `src/resetsweep/results/analysis.py:289-320`
- Test: `tests/conftest.py`, `tests/test_non_finite_error.py` (new), `tests/test_train.py`, `tests/sweep/test_pool.py`, `tests/sweep/test_main.py`, `tests/sweep/test_stats.py`, `tests/sweep/test_scheduler.py`, `tests/sweep/test_report.py`, `tests/results/test_analysis_core.py`

**Interfaces:**
- Produces:
  ```python
  # types.py
  FailureKind = Literal["training", "non_finite", "timeout", "hang", "worker_died", "killed"]
  class NonFiniteError(RuntimeError):            # final signature; the guard of task 22 raises it, unchanged
      diagnosis: Mapping[str, float | int | str]
      def __init__(self, diagnosis: Mapping[str, float | int | str]) -> None
      # "what", "iteration" and "env_steps" are required (ValueError otherwise). str(e) is one line:
      # "non-finite <what> at iteration <iteration> (env step <env_steps>)", then the other keys sorted, as "key=value"

  # train.py
  @dataclass(frozen=True)
  class RunResult:
      arm_id: str; seed: int
      status: Literal["ok", "failed"]
      failure_kind: FailureKind | None           # None exactly when status == "ok" (checked in __post_init__)
      error: str | None
      auc: float; final_success: float
      reached_success: bool                      # some eval after step 0 had success > 0
      steps_to_first_success: int | None         # env steps at that eval
      success_at_start: float                    # eval success at step 0, before any training
      best_success: float                        # highest eval success after step 0
      env_steps_train: int; env_steps_extra: dict[str, int]
      wall_s: float

  # pool.py
  def failed_result(spec: RunSpec, error: str, *, kind: FailureKind, wall_s: float) -> RunResult

  # tests/conftest.py
  @pytest.fixture
  def make_result() -> Callable[..., RunResult]   # make_result(arm_id="a", seed=0, auc=0.0, status="ok", **overrides)
  ```
  Later tasks add fields to `RunResult` and extend `make_result` and `_FLOAT_RESULT_FIELDS` (`scheduler.py:135`) with them. `make_result` gives every field a default; for an ok result `best_success` and `success_at_start` default to 0.0.
- Removed: `stats.rung0_key`, `stats.rung0_group_keys`, `RunResult.reached_reward`, `.steps_to_first_reward`, `.ever_succeeded_share`. The W&B summary gets the four new fields under their own names. `success_at_start` and `best_success` are what the learnability gate reads (task 10).

- [ ] **Step 1: Write the failing tests.**
  - `tests/test_train.py`, using its `_spec()` (a tiny CPU run) and `monkeypatch.setattr(train.Evaluator, "run", scripted)`, where `scripted` returns the next `(success, return, reached)` triple of a list:
    ```python
    def test_first_success_ignores_the_step0_eval(monkeypatch):
        result, steps = _run_scripted(monkeypatch, [(0.5, 0, 1.0), (0.0, 0, 0.0), (0.3, 0, 1.0)])   # then (0.3, 0, 1.0) repeated
        assert result.reached_success is True and result.steps_to_first_success == steps[2]
        assert (result.success_at_start, result.best_success) == (0.5, 0.3)

    def test_success_only_at_step0_is_not_reaching_success(monkeypatch):
        result, _ = _run_scripted(monkeypatch, [(0.5, 0, 1.0), (0.0, 0, 0.0)])                      # zeros repeated
        assert (result.reached_success, result.steps_to_first_success) == (False, None)

    def test_reward_without_success_is_not_reaching_success(monkeypatch):
        result, _ = _run_scripted(monkeypatch, [(0.0, 5.0, 1.0)])                                   # repeated
        assert result.reached_success is False

    def test_summary_uses_the_new_keys():
        sink = _Recorder(); run(_spec(), sink)
        assert {"reached_success", "steps_to_first_success"} <= sink.summary_data.keys()
        assert not {"reached_reward", "ever_succeeded_share"} & sink.summary_data.keys()
    ```
    `_run_scripted` returns the result and the list of `counter.total` values at each eval (read from the recorder's `eval/success` rows).
  - `tests/test_train.py`:
    ```python
    def test_ok_result_must_have_no_failure_kind(make_result):
        with pytest.raises(ValueError): make_result(status="ok", failure_kind="training")
        with pytest.raises(ValueError): make_result(status="failed", failure_kind=None, error="x")
    ```
  - `tests/sweep/test_pool.py`, with the file's existing fake runners: a runner that raises `ValueError("boom")` gives `failure_kind == "training"`; one that raises `NonFiniteError({"what": "obs", "iteration": 7, "env_steps": 100})` gives `"non_finite"` and an `error` containing `"non-finite obs at iteration 7 (env step 100)"`; a job past `timeout_s` gives `"timeout"`; a stale heartbeat gives `"hang"`; a worker that exits without a result gives `"worker_died"`.
  - `tests/test_non_finite_error.py` (new; not `test_types.py`, which `tests/sim/test_types.py` already uses, and pytest's default import mode needs test module names to be unique): `str(NonFiniteError({"what": "reward", "iteration": 2, "env_steps": 64, "max_abs_obs": 3.5}))` `== "non-finite reward at iteration 2 (env step 64) max_abs_obs=3.5"`; `NonFiniteError({"what": "obs"})` raises `ValueError`.
  - `tests/sweep/test_main.py`: the result reported for a job killed because its arm is no longer live has `failure_kind == "killed"`; an ok result with a non-finite AUC is reported with `failure_kind == "training"`.
  - `tests/sweep/test_scheduler.py` (define `BALL_A` and `GEN_A` with the file's `_arm` helper if it lacks them):
    ```python
    def test_rung0_ranks_on_mean_auc_and_nothing_else(tmp_path, make_result):
        # 3 non-protected arms, quota 1. BALL_A reached success, and early; WALK_A has the higher AUC.
        s = _new(tmp_path, [UNIFORM_A, POINT_A, WALK_A, BALL_A, GEN_A])
        for job in s.next_jobs(100):
            early = job.arm == BALL_A
            s.report(make_result(arm_id=_arm_id(job.arm, job.step_budget), seed=job.seed,
                                 auc={WALK_A: 0.2, BALL_A: 0.1}.get(job.arm, 0.0),
                                 reached_success=early, steps_to_first_success=1 if early else None))
        s.promotions()
        assert s.state(WALK_A).rung == 1 and s.state(BALL_A).status == "pruned"
    ```
  - `tests/sweep/test_report.py` and `tests/results/test_analysis_core.py`: at round 0, rows are ordered by IQM descending, then label.
- [ ] **Step 2: Run.** `uv run pytest tests/test_train.py tests/sweep/test_pool.py tests/sweep/test_main.py tests/sweep/test_scheduler.py -q`. Expected: FAIL (`TypeError: unexpected keyword argument 'failure_kind'`, `AttributeError: reached_success`).
- [ ] **Step 3: Implement.**
  - `train.py`: in `evaluate()` (`:736-746`), record `counter.total` at the first eval with `counter.total > 0 and success > 0`. Keep logging `eval/reached_reward`.
  - `pool.py`: every `failed_result` call names its kind. The runner-raised path maps `NonFiniteError` to `non_finite`, anything else to `training`.
  - `scheduler.py`: `_rung0_ranks` (`:615-624`) ranks on `mean_score` of the ok AUCs with the same average-rank formula. The index tie-break at `:694` stays until task 4.
  - `report.py` and `analysis.py`: every round sorts by `(-iqm, label)`. Delete `_rung0_result`.
  - Delete the tests of `rung0_key` and `rung0_group_keys` in `tests/sweep/test_stats.py`, and `test_rung0_nan_ever_succeeded_is_neutral_not_worst`, and the tests of `ever_succeeded_share` and of the step-0 first reward in `tests/test_train.py` (spec §4.3, §6). List them in the commit body.
  - Replace every hand-built `RunResult(...)` in the tests with `make_result`.
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the rest of the gate.
- [ ] **Step 5: Commit.** `feat(sweep)!: rank on mean AUC alone; typed failure kinds; first success after step 0`

---

### Task 4: Scheduler: config, state v3, decision log, promotion

Spec §4.2, §4.3, §4.8, §4.9, §4.11 (G2).

**Files:**
- Create: `src/resetsweep/sweep/decisions.py`
- Modify: `src/resetsweep/sweep/scheduler.py` (module docstring; `:119-134`; `:150-156`; `:269-336`; `:615-624` deleted; `:675-714`; `:728-813`), `src/resetsweep/sweep/arms.py` (gains `group_label`, moved from `report.py:257-261`; update its importers), `src/resetsweep/sweep/main.py:190, 285-306, 349-413, 1414-1424`
- Test: `tests/sweep/test_decisions.py`, `tests/sweep/test_scheduler.py`, `tests/sweep/test_main.py`

**Interfaces:**
- Consumes: `selection.Candidate`, `select`, `priority`, `mean_score` (task 1).
- Produces:
  ```python
  # decisions.py
  ReasonClass = Literal["evidence", "tie_draw", "no_evidence", "no_selection", "dominated", "failure", "halt"]
  StopReason = Literal["cut_evidence", "cut_tie_draw", "cut_no_evidence", "dominated", "failure", "halted"]

  @dataclass(frozen=True, kw_only=True)
  class CandidateRecord:
      arm: str; score: float | None; n_ok: int; seed_failures: int

  @dataclass(frozen=True, kw_only=True)
  class Decision:
      kind: Literal["promotion", "prune", "fail", "halt"]
      group: str; rung: int; reason: ReasonClass
      quota: int | None = None; quota_base: int | None = None
      uncovered_methods: tuple[str, ...] = (); uncovered_families: tuple[str, ...] = ()
      candidates: tuple[CandidateRecord, ...] = ()
      tied: tuple[str, ...] = (); promoted: tuple[str, ...] = (); stopped: tuple[str, ...] = ()
      duplicates: tuple[tuple[str, ...], ...] = ()     # filled by task 8
      causes: tuple[tuple[str, int], ...] = ()         # failure kind -> count, sorted
      leader: str | None = None
      tie_seed: int; n_results: int

  def decision_to_json(d: Decision) -> dict[str, Any]
  def decision_from_json(row: Mapping[str, Any]) -> Decision
  # Every arm in a Decision (CandidateRecord.arm, tied, promoted, stopped, leader, duplicates) is an
  # Arm.label(), never an arm_key: Selection returns keys, and _promote maps them to labels when it
  # builds the record (the report and the analysis read labels).

  # scheduler.py
  Status = Literal["active", "promoted", "pruned", "final", "failed", "halted"]

  @dataclass(frozen=True, kw_only=True)
  class SchedulerConfig:
      rung_budgets: tuple[int, ...]
      seeds_per_rung: tuple[int, ...] = (2, 3, 5)
      eta: int = 3
      beta: float = 2.0
      prior_sd: float = 0.20
      prior_dof: float = 2.0
      min_seeds_prune: int = 2
      tie_tol: float = 0.005
      tie_share: float = 0.5
      storm_share: float = 0.25
      storm_min_failures: int = 3
      storm_min_results: int = 8
      tie_seed: int                                    # required: no default

  @dataclass
  class ArmState:
      arm: Arm; rung: int; results: list[RunResult]; status: Status
      stop_reason: StopReason | None = None

  class Scheduler:
      def __init__(self, *, arms: list[Arm], config: SchedulerConfig,
                   state_dir: Path | None, arm_id_of: ArmIdOf) -> None
      @classmethod
      def load(cls, state_dir: Path, *, arm_id_of: ArmIdOf) -> Scheduler
      @property
      def config(self) -> SchedulerConfig
      def decisions(self) -> tuple[Decision, ...]

  def arm_key(arm: Arm) -> str        # canonical JSON of the arm; the Candidate key
  def score_family(arm: Arm) -> str   # arm.score or "none"

  # arms.py
  def group_label(group: tuple[str, Kw]) -> str

  # main.py
  Settings.tie_seed: int | None       # SWEEP_TIE_SEED; None draws secrets.randbits(32) at first start;
                                      # on resume, a value other than the saved tie_seed refuses to start (exit 2)
  SEEDS_PER_RUNG = (2, 3, 5)
  ```
  `sweep/ladder.py` does not change: coverage stays within the quota, so its `ceil(n / eta)` winners per group (`ladder.py:55`) remain exact (spec §4.3, ruling R-A).
  `_check_config` moves to `SchedulerConfig.__post_init__` and adds: `2 <= seeds <= 100` for every rung but the last, `1 <= seeds <= 100` for the last, at most 10 rungs, `0 < tie_tol`, `0 < tie_share <= 1`, `prior_sd > 0`, `prior_dof > 0`, `min_seeds_prune >= 2`. `_STATE_VERSION = 3`.

- [ ] **Step 1: Write the failing tests.** In `tests/sweep/test_scheduler.py`, change the helper `_new` to `_new(tmp_path | None, arms, **cfg)` building `SchedulerConfig(rung_budgets=(100, 300, 900), tie_seed=7, **cfg)`; keep `_step`, `_by_label` and `_arm`. Add `_maze() -> list[Arm]`: every rung-0 arm of task `maze` (`uniform`, `point` and the non-protected arms, 62 today), and `N_MAZE`, the number of non-protected ones. Do not hard-code 62: task 16 adds an arm.
  ```python
  def test_all_zero_group_promotes_every_method_and_logs_no_evidence():
      s = _new(None, _maze()); _step(s, 1000, _by_label({})); s.promotions()
      at_rung1 = {st.arm.method for st in s.states() if st.rung == 1 and st.arm.task_kw == ()}
      assert {"ball", "buffer_scored", "genetic", "own_success", "phased", "visited", "visited_count", "walk"} <= at_rung1
      d = next(d for d in s.decisions() if d.kind == "promotion" and d.rung == 0)
      assert d.reason == "no_evidence" and len(d.tied) == N_MAZE
      assert (d.quota, d.quota_base, len(d.candidates), d.tie_seed) == (math.ceil(N_MAZE / 3), N_MAZE, N_MAZE, 7)
      cut = [st for st in s.states() if st.status == "pruned"]
      assert cut and all(st.stop_reason == "cut_no_evidence" for st in cut)

  @given(st.randoms(use_true_random=False))
  @settings(max_examples=20, deadline=None)
  def test_survivors_do_not_depend_on_the_order_of_the_arm_list(rnd):
      arms = _maze(); shuffled = arms[:]; rnd.shuffle(shuffled)
      def survivors(order):
          s = _new(None, order); _step(s, 1000, _by_label({})); s.promotions()
          return {st.arm for st in s.states() if st.rung == 1 and st.arm in set(arms)}
      assert survivors(shuffled) == survivors(arms)

  def test_all_zero_rung1_puts_expansions_in_the_same_draw():
      s = _new(None, _maze()); _step(s, 1000, _by_label({})); s.promotions()
      _step(s, 10_000, _by_label({})); s.promotions()
      d = next(d for d in s.decisions() if d.kind == "promotion" and d.rung == 1 and d.group == "maze")
      assert d.reason == "no_evidence" and any("p_task=0.2" in c.arm for c in d.candidates)
      assert any("p_task=0.2" in a or "p_task=0.8" in a for a in d.promoted)

  def test_promotion_ignores_variance():                         # W2 section 3.3
      s, (steady, shaky, third) = _three_arms_at_rung1()         # one group, 3 non-protected arms at rung 1: quota 1
      _report_seeds(s, steady, [0.94, 0.94, 0.94]); _report_seeds(s, shaky, [0.94, 0.0, 0.91])
      _report_seeds(s, third, [0.9, 0.9, 0.9]); _finish_protected(s); s.promotions()
      assert s.state(steady).status == "final" and s.state(shaky).status == "pruned"
      assert s.state(shaky).stop_reason == "cut_evidence"

  def test_quota_counts_the_arms_that_entered_the_rung():
      # 9 non-protected arms at rung 0: the quota is ceil(9 / 3) = 3 however many of them failed.
      assert _rung0_promotion(n_failed=0).quota == _rung0_promotion(n_failed=4).quota == 3
      d = _rung0_promotion(n_failed=7)                            # 2 live arms, quota 3
      assert (d.reason, d.quota, d.quota_base, len(d.promoted)) == ("no_selection", 3, 9, 2)

  def test_tie_seed_and_decisions_survive_save_and_load(tmp_path):
      s = _new(tmp_path, _maze()); _step(s, 1000, _by_label({})); s.promotions()
      loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id)
      assert loaded.config == s.config and loaded.decisions() == s.decisions()
      assert [(st.arm, st.rung, st.status, st.stop_reason) for st in loaded.states()] == \
             [(st.arm, st.rung, st.status, st.stop_reason) for st in s.states()]

  def test_a_resumed_sweep_does_not_draw_again(tmp_path):        # Review Focus 1
      s = _new(tmp_path, _maze()); _step(s, 1000, _by_label({})); s.promotions()
      before = {st.arm for st in s.states() if st.rung == 1}; _step(s, 5, _by_label({}))
      loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id); loaded.promotions()
      assert {st.arm for st in loaded.states() if st.rung >= 1} >= before
      assert sum(d.kind == "promotion" and d.rung == 0 for d in loaded.decisions()) == 1

  def test_a_different_tie_seed_gives_other_survivors():
      runs = {frozenset(_survivors(_new(None, _maze(), tie_seed=t))) for t in range(6)}
      assert len(runs) >= 2

  def test_in_memory_scheduler_writes_nothing(tmp_path):
      _new(None, _maze()); assert list(tmp_path.iterdir()) == []

  def test_load_refuses_a_version_2_state(tmp_path):
      (tmp_path / "scheduler.json").write_text('{"version": 2}')
      with pytest.raises(ValueError, match="version 2"): Scheduler.load(tmp_path, arm_id_of=_arm_id)

  def test_config_rejects_one_seed_before_a_cut():
      with pytest.raises(ValueError): SchedulerConfig(rung_budgets=(1, 3, 9), seeds_per_rung=(1, 3, 5), tie_seed=0)

  def test_decision_records_name_arms_by_label():                # review 1 feasibility 6
      s = _new(None, _maze()); _step(s, 1000, _by_label({})); s.promotions()
      labels = {st.arm.label() for st in s.states()}
      for d in s.decisions():
          named = {c.arm for c in d.candidates} | set(d.tied) | set(d.promoted) | set(d.stopped)
          assert named and named <= labels
  ```
  Helpers these tests name:
  - `_three_arms_at_rung1()` starts from `[UNIFORM_A, POINT_A, WALK_A]`, finishes rung 0 (WALK_A goes up, `no_selection`) and returns the scheduler with WALK_A and its two `p_task` variants.
  - `_report_seeds(s, arm, aucs)` reports the arm's seeds at its rung in order, issuing jobs as needed; `_finish_protected(s)` reports 0.5 for every pending seed of the protected arms.
  - `_rung0_promotion(n_failed)` runs rung 0 of 9 non-protected arms of one task plus `uniform` and `point`; `n_failed` of them fail every attempt with `failure_kind="timeout"` (an infrastructure failure, so that task 5's storm rule does not halt the group); it returns the promotion decision.
  - `_survivors(s)` runs an all-zero rung 0 and returns the arms at rung 1.

  `tests/sweep/test_decisions.py`: `decision_from_json(json.loads(json.dumps(decision_to_json(d)))) == d` for a decision with every field set, and for one with the defaults.
  `tests/sweep/test_main.py`: with `SWEEP_TIE_SEED=11` the saved `scheduler.json` has `config.tie_seed == 11`; without it the value is an int and a restart keeps it; `SWEEP_TIE_SEED=x` gives exit code 2. And:
  ```python
  def test_a_changed_tie_seed_on_resume_is_refused(tmp_path, clock, pool_factory, world, caplog):   # G2, worst case 8
      # modelled on test_main_refuses_to_resume_on_a_different_repo_ref_naming_both (test_main.py:927)
      _run(_env(tmp_path, SWEEP_SMOKE="1", SWEEP_TIE_SEED="11"), clock, pool_factory)
      n_before = len(world.submissions)
      code = _run(_env(tmp_path, SWEEP_SMOKE="1", SWEEP_TIE_SEED="12"), clock, pool_factory)
      errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
      assert code == 2 and any("SWEEP_TIE_SEED=12" in m and "saved tie_seed 11" in m for m in errors)
      assert len(world.submissions) == n_before                                   # nothing was issued
      assert json.loads((tmp_path / "sweep" / "scheduler.json").read_text())["config"]["tie_seed"] == 11
      assert _run(_env(tmp_path, SWEEP_SMOKE="1"), clock, pool_factory) == 0      # unset: the saved seed is used
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/sweep/test_scheduler.py tests/sweep/test_decisions.py tests/sweep/test_main.py -q`. Expected: FAIL (`ImportError: SchedulerConfig`).
- [ ] **Step 3: Implement.**
  - `_promote`: candidates are the group's live non-protected arms at the rung with an ok result, as `Candidate(arm_key(arm), arm.method, score_family(arm), mean_score({r.seed % 1000: r.auc for the ok results}), n_ok)`. `quota = ceil(entered / eta)`, where `entered` counts every non-protected arm of the group whose results or state put it at this rung. Call `select(..., tie_seed=config.tie_seed, decision_id=(group_label(group), rung))`. Losers get status `pruned` and the stop reason of the selection's reason. Append one `Decision`, with every key mapped to its arm's label and `uncovered_methods` / `uncovered_families` copied from the selection. The rest of `_promote` (protected arms, expansions) is unchanged.
  - `main.py`, on resume: compare `Settings.tie_seed` with the loaded `config.tie_seed` right after `Scheduler.load` (`main.py:1415`); on a difference log `SWEEP_TIE_SEED=<new> differs from the saved tie_seed <old>; unset it to resume, or start a new state dir` and return 2 before any job is issued.
  - Persistence: every write goes through one method that returns at once when `state_dir is None`. `save` adds `decisions` and each arm's `stop_reason`; `load` reads them and refuses any version but 3, naming the version it found.
  - `main.py`: build `SchedulerConfig(rung_budgets=rungs, seeds_per_rung=SEEDS_PER_RUNG, tie_seed=...)`; log the tie seed and put it in `sweep_meta.json`.
  - Delete the tests of the index tie-break, of UCB promotion, of `_rung0_ranks` and of 1-seed rung-0 job counts. List them in the commit body (spec §4.3, §4.4).
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `feat(sweep)!: scheduler state v3 with seeded promotion and a decision log`

---

### Task 5: Scheduler: pruning, failures, storm halt

Spec §4.4, §4.5, §4.11 (G1).

**Files:**
- Modify: `src/resetsweep/sweep/scheduler.py` (docstring; `:126-128`; `:198-235` deleted; `:265-266` deleted; `:428-443` deleted; `:514-531`; `:546-574` deleted; `:628-647`; `:661-673`), `src/resetsweep/sweep/report.py` (the `bounds` and `anchorless_groups` members of `ReportSource` at `:95-107`, and their uses)
- Test: `tests/sweep/test_scheduler.py`

**Interfaces:**
- Consumes: `selection.dominated`, `selection.interval` (task 2); `RunResult.failure_kind` (task 3); `Decision` (task 4).
- Produces:
  ```python
  RETRIES: Final = 1
  INFRA_RETRIES: Final = 2
  INFRA_KINDS: Final = frozenset({"timeout", "hang", "worker_died"})
  EVIDENCE_KINDS: Final = frozenset({"training", "non_finite"})

  class Scheduler:
      def bounds(self, arm: Arm) -> tuple[float, float] | None    # None without an ok result or for a stopped arm
      def seed_failures(self, arm: Arm) -> int                    # seed slots at the current rung that ended with no ok result
      def halted_groups(self) -> list[GroupKey]
  # state v3 also saves "checkpoints": every (group, rung, k) whose pruning and storm checks have run
  ```
  Removed: `ucb_bounds`, `_mean_sd`, `_spread`, `_spreads`, `sd_floor`, `PROTECTED_RETRIES`, `anchorless_groups`.

- [ ] **Step 1: Write the failing tests.** Helpers: `_fail(job, kind="training")` builds a failed result; `_rung1_many()` returns an in-memory scheduler whose `maze` group is at rung 1 after an all-zero rung 0 (at least 21 non-protected arms plus their expansions); `_run_seeds(s, aucs, rest=0.6)` reports the named arms' AUCs slot by slot and `rest` for every other live arm of the group, until checkpoint 2 of the rung is reached (0.6 keeps the others above the leader's lower bound, so only the named arm is dominated); `_rung1_jobs_in_order(s, auc_of, order_seed)` issues every rung-1 job of `maze` (all 3 slots, anchors included) and reports them in the order of a permutation drawn from `random.Random(order_seed)`, without calling `promotions()`; `_slot(job) = job.seed % 1000 % 100`, the slot index, which is the same before and after task 6 moves rung `r` to seeds `100 r + k`. `LEAD` and `OTHER` are module constants: the first two non-protected `maze` arms at rung 1 of `_RUNG1_MANY`, in label order (the promoted set is fixed by `tie_seed=7`). `WALK_P = _arm("pendulum_sparse", "walk[p_task=0.5]/rnd")`: `WALK_A` is an acrobot arm (`test_scheduler.py:1187`) and cannot stand for a pendulum one. `_arms_of(task, n_ordinary)` is `uniform`, `point` and the first `n_ordinary` non-protected rung-0 arms of the task; `_finish_slot0(s, n_fail)` reports both rung-0 slots of the anchors (a checkpoint waits for them) and slot 0 of every ordinary arm: a training failure on the first attempt for `n_fail` ordinary arms, 0.3 for their retry and for every other slot; `_run_rung0(s, fail_on)` reports every rung-0 slot, failing `fail_on[k]` distinct ordinary arms on slot `k` (first attempt only); `_run_until_quiet(s, fail, order_seed=None)` drives the scheduler to quiet, reporting each batch in a permutation from `random.Random(order_seed)` when one is given.
  ```python
  def test_one_lucky_seed_prunes_nobody():                       # W2 section 3.2, maze
      s = _rung1_many(); jobs = s.next_jobs(10_000)
      first = {j.arm: j for j in reversed(jobs) if j.arm.method not in PROTECTED_METHODS}
      lucky = next(iter(first))
      for arm, job in first.items(): s.report(_result(job, 0.9 if arm == lucky else 0.0))
      assert len(first) > 16 and not any(st.status == "pruned" and st.rung == 1 for st in s.states())

  def test_a_leader_that_regresses_never_pruned_on_one_seed():   # 0.3, then 0, 0
      s = _rung1_many(); seen = Counter()
      def auc_of(job):
          seen[job.arm] += 1
          return 0.3 if job.arm == LEAD and seen[LEAD] == 1 else 0.0
      _run_rung(s, auc_of)
      assert not any(d.kind == "prune" for d in s.decisions())

  def test_nothing_is_pruned_before_the_checkpoint():              # spec 4.4: pruning waits for every live arm
      s = _rung1_many()
      jobs = [j for j in s.next_jobs(10_000) if j.arm.method in PROTECTED_METHODS or _slot(j) in (0, 1)]
      jobs.sort(key=lambda j: j.arm.method not in PROTECTED_METHODS)        # anchors' slots first, so the last is not one
      for job in jobs[:-1]: s.report(_result(job, 0.9 if job.arm == LEAD else 0.0))
      assert not any(d.kind == "prune" for d in s.decisions())          # one slot of one arm is still out
      s.report(_result(jobs[-1], 0.9 if jobs[-1].arm == LEAD else 0.0))
      assert any(d.kind == "prune" for d in s.decisions())

  def test_pruned_set_does_not_depend_on_arrival_order_within_a_rung():   # G1, review 1 worst case 1
      # OTHER is (0.0, 0.0, 0.9): dominated on slots 0-1, not when its slot 2 arrives first. Others at 0.6.
      def auc_of(job):
          if job.arm == OTHER: return 0.9 if _slot(job) == 2 else 0.0
          return 0.9 if job.arm == LEAD else 0.6
      pruned = set()
      for order_seed in range(5):
          s = _rung1_many(); _rung1_jobs_in_order(s, auc_of, order_seed)
          pruned.add(frozenset(st.arm for st in s.states() if st.status == "pruned" and st.rung == 1))
      assert len(pruned) == 1 and OTHER in next(iter(pruned))

  @given(st.randoms(use_true_random=False), st.lists(st.floats(0.0, 1.0), min_size=64, max_size=64))
  @settings(max_examples=25, deadline=None)
  def test_pruned_set_is_the_same_for_any_arrival_order(rnd, aucs):        # G1, property form
      table = {}                                                          # (arm, seed) -> AUC, fixed before any order
      def auc_of(job): return table.setdefault((job.arm, job.seed), aucs[len(table) % 64])
      def pruned(shuffle):
          s = copy.deepcopy(_RUNG1_MANY); jobs = s.next_jobs(10_000)
          for j in sorted(jobs, key=lambda j: (j.arm.label(), j.seed)): auc_of(j)   # fill the table in one fixed order
          if shuffle: rnd.shuffle(jobs)
          for j in jobs: s.report(_result(j, table[(j.arm, j.seed)]))
          return {st.arm for st in s.states() if st.status == "pruned"}, [d.stopped for d in s.decisions() if d.kind == "prune"]
      assert pruned(True) == pruned(False)

  def test_dominated_arm_is_pruned_with_two_seeds_each_and_logged():
      s = _rung1_many(); _run_seeds(s, {LEAD: [0.9, 0.9], OTHER: [0.0, 0.0]})
      assert s.state(OTHER).status == "pruned" and s.state(OTHER).stop_reason == "dominated"
      d = next(d for d in s.decisions() if d.kind == "prune")
      assert (d.reason, d.leader, d.stopped) == ("dominated", LEAD.label(), (OTHER.label(),))

  @given(st.lists(st.tuples(st.floats(0.0, 1.0), st.sampled_from(["ok"] * 9 + ["timeout"])),
                  min_size=150, max_size=150), st.integers(1, 9))
  @settings(max_examples=30, deadline=None)
  def test_every_prune_had_the_minimum_seeds_on_both_sides(stream, k):
      s = copy.deepcopy(_RUNG1_MANY)                                     # built once at import: _rung1_many()
      _feed(s, stream, k)                                               # k jobs per call, results from the stream
      for d in s.decisions():
          if d.kind == "prune":
              n_ok = {c.arm: c.n_ok for c in d.candidates}
              assert all(n_ok[a] >= 2 for a in d.stopped) and n_ok[d.leader] >= 2

  def test_training_failure_gets_one_retry_on_a_fresh_seed():
      s = _new(None, [UNIFORM_A, POINT_A, WALK_A]); job = _job_of(s, WALK_A, seed=0); s.report(_fail(job))
      assert _job_of(s, WALK_A, seed=1000) is not None
      s.report(_fail(_job_of(s, WALK_A, seed=1000))); assert _seeds_issued(s, WALK_A) & {2000} == set()

  def test_non_finite_failure_is_not_retried():
      s = _new(None, [UNIFORM_A, POINT_A, WALK_A]); s.report(_fail(_job_of(s, WALK_A, seed=0), "non_finite"))
      assert 1000 not in _pending_seeds(s, WALK_A)

  def test_infrastructure_failure_is_reissued_twice_on_the_same_seed_and_is_not_evidence():   # ruling R-B
      s = _new(None, [UNIFORM_A, POINT_A, WALK_A])
      for _ in range(3): s.report(_fail(_job_of(s, WALK_A, seed=0), "timeout"))      # attempts 0, 1, 2 on seed 0
      assert _pending_seeds(s, WALK_A) == [1] and s.halted_groups() == []            # slot 0 is out of attempts
      assert s.seed_failures(WALK_A) == 1 and not any(d.kind == "fail" for d in s.decisions())

  def test_an_infrastructure_reissue_keeps_the_seed_and_records_both_results(tmp_path):   # ruling R-B
      s = _new(tmp_path, [UNIFORM_A, POINT_A, WALK_A])
      s.report(_fail(_job_of(s, WALK_A, seed=0), "timeout")); s.report(_result(_job_of(s, WALK_A, seed=0), 0.4))
      rows = [json.loads(l) for l in (tmp_path / "results.jsonl").read_text().splitlines()]
      walk = [(r["seed"], r["attempt"], r["status"]) for r in rows if r["arm_id"] == _arm_id(WALK_A, BUDGETS[0])]
      assert walk == [(0, 0, "failed"), (0, 1, "ok")]                                 # no ConflictingResultError
      assert [r.seed for r in s.rung_results(WALK_A, 0) if r.status == "ok"] == [0]
      assert Scheduler.load(tmp_path, arm_id_of=_arm_id).state(WALK_A).results == s.state(WALK_A).results

  def test_a_training_failure_retry_moves_the_seed(tmp_path):                     # ruling R-B, the other path
      s = _new(tmp_path, [UNIFORM_A, POINT_A, WALK_A]); s.report(_fail(_job_of(s, WALK_A, seed=0)))
      assert 1000 in _pending_seeds(s, WALK_A) and 0 not in _pending_seeds(s, WALK_A)

  def test_retry_parity_between_a_protected_and_an_ordinary_arm():
      s = _new(None, [UNIFORM_A, POINT_A, WALK_A])
      for arm in (POINT_A, WALK_A):                              # seed slot 0 fails twice, slot 1 is ok
          s.report(_fail(_job_of(s, arm, seed=0))); s.report(_fail(_job_of(s, arm, seed=1000)))
          s.report(_result(_job_of(s, arm, seed=1), 0.2))
      assert s.state(POINT_A).status == s.state(WALK_A).status == "active"
      assert s.seed_failures(POINT_A) == s.seed_failures(WALK_A) == 1

  def test_arm_with_a_failed_seed_and_ok_seeds_is_still_ranked():
      s, arm = _arm_at_rung1_with(ok=[0.6, 0.6], failed_slots=1); s.promotions()
      d = next(d for d in s.decisions() if d.kind == "promotion" and d.rung == 1)
      rec = next(c for c in d.candidates if c.arm == arm.label())
      assert (rec.n_ok, rec.seed_failures, rec.score) == (2, 1, pytest.approx(0.6))

  def test_arm_with_no_ok_seed_fails_with_a_logged_reason():
      s = _new(None, [UNIFORM_A, POINT_A, WALK_A, BALL_A, GEN_A]); _fail_every_attempt(s, WALK_A); _ok_all_else(s)
      assert (s.state(WALK_A).status, s.state(WALK_A).stop_reason) == ("failed", "failure")
      d = next(d for d in s.decisions() if d.kind == "fail"); assert dict(d.causes) == {"training": 4}

  @pytest.mark.parametrize("order_seed", range(5))
  def test_failure_storm_halts_the_group_and_fails_no_arm(order_seed):     # acrobot: 40% of runs fail
      # report order permuted (re-review item 6); _two_in_five never picks a protected arm, so uniform never fails
      s = _new(None, _arms("acrobot_swingup_sparse") + _arms("pendulum_sparse"))
      _run_until_quiet(s, fail=lambda job: job.arm.task.startswith("acrobot") and job.arm.method not in PROTECTED_METHODS
                       and _two_in_five(job.arm), order_seed=order_seed)
      acro = [st for st in s.states() if st.arm.task.startswith("acrobot")]
      assert s.halted_groups() == [("acrobot_swingup_sparse", ())]
      assert all(st.status == "halted" and st.stop_reason == "halted" for st in acro)   # no arm was failed first
      d = next(d for d in s.decisions() if d.kind == "halt")
      assert d.reason == "halt" and dict(d.causes)["training"] >= 2 and len(d.stopped) == len(acro)
      assert not any(j.arm.task.startswith("acrobot") for j in s.next_jobs(1000))
      assert any(st.rung == 1 for st in s.states() if st.arm.task == "pendulum_sparse")   # others go on

  def test_jobs_of_a_halted_group_are_not_live():
      s, job = _halt_with_a_job_in_flight(); assert s.is_live(job) is False

  @pytest.mark.parametrize("n_arms, n_fail, halts", [(7, 3, False), (8, 2, False), (8, 3, True), (20, 4, False), (20, 5, True)])
  def test_storm_threshold(n_arms, n_fail, halts):                         # rulings R-C and R-D
      # n_arms arms in all (the two anchors included) finish slot 0; n_fail ordinary ones had a training failure there.
      # Halt at max(3, ceil(0.25 n)) among at least 8: 3 of 8, 5 of 20; 7 arms never halt.
      s = _new(None, _arms_of("pendulum_sparse", n_ordinary=n_arms - 2)); _finish_slot0(s, n_fail=n_fail)
      assert (s.halted_groups() == [("pendulum_sparse", ())]) is halts

  def test_failures_on_different_slots_do_not_add_up(tmp_path):              # ruling R-C: per slot, not cumulative
      # 12 ordinary arms; 2 fail on slot 0 and 2 others on slot 1: 2 per slot, below max(3, ceil(3.5)) = 4;
      # 4 over the rung, which a cumulative count would halt on
      s = _new(None, _arms_of("pendulum_sparse", n_ordinary=12)); _run_rung0(s, fail_on={0: 2, 1: 2})
      assert s.halted_groups() == []

  def test_one_arm_that_keeps_failing_is_not_a_storm():                       # re-review item 12: an arm of the group
      s = _new(None, _arms("pendulum_sparse") + [WALK_P]); _fail_every_attempt(s, WALK_P); _ok_all_else(s)
      assert s.halted_groups() == [] and s.state(WALK_P).status == "failed"

  def test_an_anchor_slot_held_back_holds_back_the_prune():                  # re-review item 2, R10
      s = _rung1_many(); uniform = next(st.arm for st in s.states() if st.arm.method == "uniform" and st.arm.task == "maze")
      jobs = s.next_jobs(10_000)
      held = next(j for j in jobs if j.arm == uniform and _slot(j) == 2)
      for job in jobs:
          if job != held and (job.arm.method in PROTECTED_METHODS or _slot(job) in (0, 1)):
              s.report(_result(job, 0.9 if job.arm in (LEAD, uniform) else 0.0))
      assert not any(d.kind == "prune" for d in s.decisions())                # every ordinary slot 0-1 is in; uniform's slot 2 is not
      s.report(_result(held, 0.9))
      assert any(d.kind == "prune" and OTHER.label() in d.stopped for d in s.decisions())

  def test_quota_is_the_same_after_prunes_and_after_failures():
      def quota(stop):
          s = _rung1_many(); stop(s, _four_ordinary_arms(s)); _run_rung(s, lambda job: 0.4); s.promotions()
          return next(d for d in s.decisions() if d.kind == "promotion" and d.rung == 1 and d.group == "maze").quota
      assert quota(_prune_by_domination) == quota(_fail_with_timeouts)

  def test_anchor_with_no_ok_seed_halts_the_group():
      s = _new(None, [UNIFORM_A, POINT_A, WALK_A, BALL_A]); _fail_every_attempt(s, UNIFORM_A); _ok_all_else(s)
      d = next(d for d in s.decisions() if d.kind == "halt"); assert dict(d.causes) == {"anchor_failed": 1}
      assert s.state(UNIFORM_A).status == "failed" and s.state(WALK_A).status == "halted"

  def test_group_whose_ordinary_arms_all_fail_closes_without_a_crash():   # Review Focus 2
      s = _new(None, [UNIFORM_A, POINT_A, WALK_A, UNIFORM_B, POINT_B, WALK_B])
      _fail_with_infra_only(s, WALK_A); _run_until_quiet(s, fail=lambda job: False)
      assert s.state(WALK_A).status == "failed" and s.state(UNIFORM_A).status == "final" and s.done()

  def test_late_result_for_a_stopped_arm_changes_nothing():       # Review Focus 3
      s, job = _halt_with_a_job_in_flight(); n = len(s.decisions()); before = [st.status for st in s.states()]
      s.report(_result(job, 0.9))
      assert [st.status for st in s.states()] == before and len(s.decisions()) == n
      assert job.seed in {r.seed for r in s.state(job.arm).results}
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/sweep/test_scheduler.py -q`. Expected: the new tests FAIL (the old rule prunes on one seed; `halted_groups` is missing).
- [ ] **Step 3: Implement.**
  - **Seed slots.** A slot is finished when it has an ok result, or `RETRIES + 1` evidence failures, or one `non_finite` failure, or `INFRA_RETRIES + 1` infrastructure failures. After a `training` failure the next attempt is `seed + 1000 × (training attempts so far)`; after an infrastructure failure it is the same seed again (ruling R-B). `killed` results are stored and never counted.
  - **Attempts in the log.** `Job` gains `attempt: int = 0` (the reissues of its (arm, seed) so far). The scheduler writes it into each `results.jsonl` line next to the `RunResult` fields, and keys its records by (arm_id, seed, attempt): a failed and an ok result on one seed are two records. `report` matches a result to the running job by (arm_id, seed), as now (only one attempt of a seed runs at a time); `_check_duplicate` compares with the latest recorded attempt of that key; `_replay_results` reads `attempt`. `RunResult` itself does not change.
  - **After each result for a live arm at its current rung:** nothing is decided on arrival. For each checkpoint `k = 1 .. seeds_per_rung[rung]` of the (group, rung) not yet done whose condition now holds (every live protected arm of the group at the rung has finished all its slots; every other live arm has finished slots `0 .. k-1`; a slot is finished when it has an ok result or no attempt left), in increasing `k`: (a) the storm check on slot `k − 1` alone; (b) at `k = seeds_per_rung[rung]`, every live arm with no ok result at the rung becomes `failed`, one `fail` decision each, and a `uniform` with none halts the group (`anchor_failed`); (c) at rung ≥ 1 and `k >= min_seeds_prune`, `dominated(...)` over the live arms that have an ok result on the slot's own seed (not a training retry) in each of slots `0 .. k-1`, with `{seed % 1000: auc}` of those slots only, and one `prune` decision if it prunes anything, whose candidates are the checkpoint's participants with `n_ok = k` and `score` the mean on those `k` slots (what was compared, not what has arrived since); then mark `(group, rung, k)` done. A result for an arm that is not live is stored and nothing else happens. Nothing else calls `dominated`: the data a checkpoint reads are complete when it runs, so the pruned set does not depend on arrival order (spec §4.4).
  - **Storm.** At checkpoint `k`, let `n` be the number of the group's arms with a result on slot `k − 1`: halt when `n >= storm_min_results` and the arms with a `training` or `non_finite` failure on that slot number at least `max(storm_min_failures, ceil(storm_share × n))` (spec §4.5, rulings R-C and R-D).
  - **Halt.** Every live arm of the group becomes `halted`; one `halt` decision lists them. An arm that had already failed keeps `failed` and its own record, so each stopped arm has one reason. `_ready_promotions` treats a halted group as closed at every rung. `_is_live` is false for halted arms.
  - **Anchor.** Step (b) above: at the rung's last checkpoint, a `uniform` arm with no ok result halts the group with cause `anchor_failed`, instead of promoting.
  - `report.py` stops calling `anchorless_groups`; a group without a `uniform` row cannot be ranked now, so the `anchored` branch (`:417-427`, `:448`) goes.
  - Delete the tests of `ucb_bounds`, of the spread, of the sd floor, of three protected retries, of anchorless groups and of pruning after every result. List them in the commit body (spec §4.4, §4.5).
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `feat(sweep)!: prune on own data only; failures by kind; a failure storm halts the group`

---

### Task 6: Scheduler: allocation, seed ranges, group states

Spec §4.4 (seed ranges), §4.6, §4.7, §4.11 (G5).

**Files:**
- Modify: `src/resetsweep/sweep/scheduler.py` (docstring; `:340-369`; `:514-531`; `:576-613` replaced), `src/resetsweep/sweep/ladder.py` (docstring only, if it still describes UCB)
- Test: `tests/sweep/test_scheduler.py`, `tests/sweep/test_main.py`

**Interfaces:**
- Produces:
  ```python
  SEED_STRIDE: Final = 100            # rung r runs seeds 100 r .. 100 r + seeds_per_rung[r] - 1

  @dataclass(frozen=True)
  class GroupState:
      group: GroupKey
      state: Literal["complete", "partial", "halted"]
      rung: int                               # the highest rung any arm of the group is on
      seeds_ok: Mapping[str, int]             # arm label -> ok seeds at that rung, for arms on it
      seeds_planned: int

  class Scheduler:
      def group_states(self) -> dict[GroupKey, GroupState]
  ```

- [ ] **Step 1: Write the failing tests.**
  ```python
  def test_each_rung_runs_its_own_seed_range():
      s = _run_to_final(_new(None, _arms("pendulum_sparse")))
      for rung, want in ((0, {0, 1}), (1, {100, 101, 102}), (2, {200, 201, 202, 203, 204})):
          assert {r.seed for st in s.states() for r in s.rung_results(st.arm, rung) if r.status == "ok"} == want

  @given(st.lists(st.integers(1, 9), min_size=40, max_size=40), st.integers(0, 2**31 - 1))
  def test_anchors_are_never_behind(batch_sizes, tie_seed):                 # G5, spec 4.6 invariant (a)
      s = _new(None, _arms("pendulum_sparse") + _arms("ramp_deceptive"), tie_seed=tie_seed)
      for k in batch_sizes:
          for job in s.next_jobs(k): s.report(_result(job, 0.4))
          for group, rung, issued in _slots_issued(s):                 # {arm: seed slots issued at its rung}
              planned = s.config.seeds_per_rung[rung]
              anchors = [n for a, n in issued.items() if a.method in PROTECTED_METHODS]
              others = [n for a, n in issued.items() if a.method not in PROTECTED_METHODS]
              assert not any(others) or all(n == planned for n in anchors)   # every anchor slot of the rung first

  def test_no_arm_is_compared_against_an_anchor_with_fewer_seeds():         # G5, spec 4.6 invariant (b), R10
      # pendulum_sparse with uniform leading at rung 1: every prune happens after uniform's 3 slots are finished.
      s = _new(None, _arms("pendulum_sparse")); _run_to_rung1(s)
      uniform = next(st.arm for st in s.states() if st.arm.method == "uniform")
      seen, prunes = len(s.decisions()), []
      while not s.done():
          for job in s.next_jobs(3):
              s.report(_result(job, 0.9 if job.arm == uniform else 0.0))
              new = [d for d in s.decisions()[seen:] if d.kind == "prune"]; seen = len(s.decisions())
              if new:                                                  # at the moment of the prune
                  assert sum(r.status == "ok" for r in s.rung_results(uniform, 1)) == 3
                  prunes += new
      assert prunes and all(d.leader == uniform.label() for d in prunes)   # guard: uniform did lead a prune
      assert all(c.n_ok == 2 for d in prunes for c in d.candidates if c.arm in d.stopped)   # checkpoint 2, anchor at 3

  def test_resubmitted_jobs_come_before_every_other_job(tmp_path):        # spec 4.6, item 1; re-review item 4
      # At rung 1 every anchor slot is issued first. One anchor job times out (its reissue, on the same seed, would
      # normally go before every ordinary slot); ordinary jobs are still in flight when the sweep stops.
      s = _new(tmp_path, _arms("pendulum_sparse")); _run_to_rung1(s)
      jobs = s.next_jobs(20); anchor = [j for j in jobs if j.arm.method in PROTECTED_METHODS]
      in_flight = [j for j in jobs if j.arm.method not in PROTECTED_METHODS]; assert anchor and in_flight
      for j in anchor[1:]: s.report(_result(j, 0.5))
      s.report(_fail(anchor[0], "timeout"))                                 # reissue pending: same seed, attempt 1
      loaded = Scheduler.load(tmp_path, arm_id_of=_arm_id)
      first = loaded.next_jobs(len(in_flight))
      assert set(first) == set(in_flight)                                   # the stopped jobs come back first
      assert loaded.next_jobs(1) == [replace(anchor[0], attempt=1)]          # then the anchor's reissue

  def test_every_arm_gets_seed_k_before_any_gets_seed_k_plus_one():
      s = _new(None, _arms("pendulum_sparse")); jobs = s.next_jobs(10_000)
      protected = [j.arm.method in PROTECTED_METHODS for j in jobs]
      assert protected == sorted(protected, reverse=True)                  # the anchors' slots come first
      others = [j.seed for j in jobs if j.arm.method not in PROTECTED_METHODS]
      assert others == sorted(others)

  def test_allocation_does_not_read_the_auc_scale():
      # Two groups at rung 1, equal AUCs within each group, so nothing is pruned. Group A at 0.9, then at 0.09.
      def issued(scale):
          s = _two_groups_at_rung1(); out = Counter()
          for _ in range(30):
              for job in s.next_jobs(4):
                  out[job.arm.task] += 1
                  s.report(_result(job, 0.9 * scale if job.arm.task == "pendulum_sparse" else 0.5))
          return out
      assert issued(1.0) == issued(0.1)

  def test_groups_take_turns_within_a_seed_level():
      s = _two_groups_at_rung1(); jobs = [j for j in s.next_jobs(8) if j.arm.method not in PROTECTED_METHODS]
      tasks = Counter(j.arm.task for j in jobs); assert abs(tasks["pendulum_sparse"] - tasks["ramp_deceptive"]) <= 1

  def test_order_within_a_level_follows_the_tie_seed_not_the_arm_list():
      first = {_first_ordinary_job(_new(None, _arms("pendulum_sparse"), tie_seed=t)).arm for t in range(8)}
      assert len(first) >= 2

  def test_group_states_after_a_stop_in_the_final_round():
      s = _two_groups_at_final(); _finish_group(s, "pendulum_sparse"); _report_n(s, "ramp_deceptive", 3)
      gs = s.group_states()
      assert gs[("pendulum_sparse", ())].state == "complete" and gs[("ramp_deceptive", ())].state == "partial"
      assert set(gs[("pendulum_sparse", ())].seeds_ok.values()) == {5} and gs[("ramp_deceptive", ())].seeds_planned == 5

  def test_a_halted_group_reports_halted():
      s, _ = _halt_with_a_job_in_flight(); assert [g.state for g in s.group_states().values()] == ["halted"]
  ```
  Helpers these tests name: `_run_to_rung1(s)` reports 0.9 for `uniform` and 0.0 for every other arm through rung 0 and calls `promotions()`; `_slots_issued(s)` yields `(group, rung, {arm: slots issued at that rung})` for every (group, rung) with a live arm; `_two_groups_at_rung1()`, `_two_groups_at_final()`, `_finish_group`, `_report_n`, `_first_ordinary_job` and `_run_to_final` do what their names say, through `next_jobs` and `report` only.
- [ ] **Step 2: Run.** `uv run pytest tests/sweep/test_scheduler.py -q`. Expected: the new tests FAIL (seeds are `0..n-1`; UCB order; anchors are not issued their whole rung first).
- [ ] **Step 3: Implement.** Keep the resubmit loop of `next_jobs` (`scheduler.py:351-360`) first, unchanged: resubmitted in-flight jobs are always issued before any other job (spec §4.6, item 1). Replace `_ucb_batch` and the rung-0 loop after it with one ordering over every live arm's pending seed slots:
  ```
  key = (rung, 0 if protected else 1, slot index k, jobs issued so far for (group, rung),
         priority(tie_seed, "allocation", group_label(group), rung, arm_key(arm)))
  ```
  `priority` is task 1's. Protected before the slot index means every anchor slot of a rung goes before any other slot of that rung (spec §4.6, item 3). Pick one job at a time and update the issued count, so groups alternate. `max_rung` still caps the rung. A group is `complete` when it has arms on the last rung, none of them has a slot pending or running, and it is not halted.
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `feat(sweep)!: allocate by seed level with anchors first; fresh seeds per rung; group states`

---

### Task 7: Scheduler: replay and resume, log completeness, budget, fairness simulation

Spec §4.3, §4.8, §4.9, §4.10, §4.11 (G1–G4). This task is tests over tasks 1–6. A failure here is a bug in those tasks: fix the code there, in this task's commit.

**Files:**
- Create: `tests/sweep/sweep_sim.py` (synthetic sweeps), `tests/sweep/fixtures/replay_small/results.jsonl`, `tests/sweep/fixtures/replay_small/scheduler.json`, `tests/sweep/fixtures/replay_small/arms.json`, `tests/sweep/fixtures/make_replay_fixture.py`
- Test: `tests/sweep/test_scheduler_e2e.py`

**Interfaces:**
- Consumes: `Scheduler`, `SchedulerConfig`, `Decision` (tasks 4–6); `selection.decision_rng` (task 1); `ladder.project_ladder` (task 4).
- Produces (test support only):
  ```python
  # tests/sweep/sweep_sim.py
  SIM_METHODS: Final = ("ball", "buffer_scored", "genetic", "walk")
  BUDGETS: Final = (100, 300, 900)
  FailFn = Callable[[Arm, int, int], FailureKind | None]  # (arm, seed, attempt) -> a failure, or None. `attempt` counts
                                                          # reissues of that seed, so a same-seed reissue (ruling R-B)
                                                          # gets its own draw
  def synthetic_arms(*, rename: Mapping[str, str] | None = None) -> list[Arm]
      # the rung-0 arms of pendulum_sparse for SIM_METHODS with the scores success_band (both forms), slope
      # (3 forms) and random: 4 methods x 6 arms, the same 6 score settings in each, plus uniform and point.
      # `rename` maps a method name to another of SIM_METHODS (a permutation): the arm keeps its settings
      # and takes the other name, so the arm keys and labels change and nothing else does.
  @dataclass(frozen=True, kw_only=True)
  class World:
      quality: Callable[[Arm], float]; gains: tuple[float, float, float]; noise_seed: int
      fail: FailFn = lambda arm, seed, attempt: None
      def auc(self, arm: Arm, rung: int, seed: int) -> float
          # exactly 0.0 when quality(arm) * gains[rung] == 0; else
          # clip(quality(arm) * gains[rung] + block + eps, 0, 1), with block ~ N(0, 0.1) from
          # decision_rng(noise_seed, "block", rung, seed) and eps ~ N(0, 0.1) from
          # decision_rng(noise_seed, "eps", arm_key(arm), rung, seed): a pure function of (arm, rung, seed),
          # so the AUC of a job does not depend on when it runs
  def sim_arm_id(arm: Arm, step_budget: int) -> str           # sha256 of f"{arm.label()}@{step_budget}", 16 hex chars
  def new_scheduler(arms: list[Arm], *, tie_seed: int, state_dir: Path | None = None) -> Scheduler
      # SchedulerConfig(rung_budgets=BUDGETS, tie_seed=tie_seed) and sim_arm_id
  def result_of(world: World, s: Scheduler, job: Job) -> RunResult
      # "killed" when s.is_live(job) is False; else world.fail(job.arm, job.seed, job.attempt), or an ok result with world.auc
  def drive(s: Scheduler, world: World, *, k: int = 16, arrival_seed: int | None = None,
            stop_after: int | None = None, max_results: int = 100_000,
            on_report: Callable[[Scheduler, Sequence[Job]], None] | None = None) -> list[Job]
      # on_report(s, jobs still in flight) runs after every report (task 27 checks invariants there)
      # Keeps up to k jobs in flight (next_jobs(k - in flight)); then reports one of them: the oldest, or with
      # arrival_seed a uniform pick from random.Random(arrival_seed). A job whose arm is no longer live is
      # reported failed with kind "killed", as the sweep loop does; else fail(arm, seed) or the AUC.
      # Stops when s.done(), or after `stop_after` reports, and returns the jobs still in flight (empty when done);
      # raises RuntimeError past max_results. The first next_jobs call of a loaded scheduler hands back its
      # resubmitted jobs, so driving a loaded scheduler resumes it.
  def run_sweep(arms: list[Arm], world: World, *, tie_seed: int, state_dir: Path | None = None,
                **drive_kw: Any) -> Scheduler            # new_scheduler, then drive; returns the scheduler
  def base_quality(q: Mapping[tuple[str, str | None, Kw], float]) -> Callable[[Arm], float]
      # quality by (method, score, score_kw), so an expansion (a p_task variant, a dense copy) has its original's
      # quality; inverted controls and protected arms get 0.3
  def isolated_failures(rate: float, seed: int, *, kind: FailureKind = "training") -> FailFn
      # `kind` on each attempt independently with probability `rate`, drawn from
      # decision_rng(seed, arm_key(arm), run_seed, attempt)
  def failure_storm(share: float, seed: int, arms: Sequence[Arm]) -> FailFn
      # "training" on every attempt of exactly ceil(share * n) of the n non-protected `arms`: those with the lowest
      # decision_rng(seed, arm_key(arm)) draw, so the storm always reaches the halt threshold (10 of 24 at 0.4,
      # against max(3, ceil(0.25 * 26)) = 7). Protected arms never fail
  def jobs_and_steps(s: Scheduler) -> tuple[int, int]          # results not "killed", and the sum of their budgets
  def planned_jobs_and_steps(arms: list[Arm]) -> tuple[float, float]
      # from project_ladder(arms, eta=3, n_rungs=3): sum over rungs of totals()[r] * seeds_per_rung[r] (* BUDGETS[r])
  REASON_OF_STOP: Final = {"cut_evidence": "evidence", "cut_tie_draw": "tie_draw", "cut_no_evidence": "no_evidence",
                           "dominated": "dominated", "failure": "failure", "halted": "halt"}
  ```
  The module is `sweep_sim.py`, not `sim.py`: `tests/sim/` exists, and with pytest's default import mode (no `__init__.py` anywhere under `tests/`) each test file's directory goes on `sys.path`, so a top-level `sim` would be ambiguous. Tests in `tests/sweep/` import it as `from sweep_sim import ...`, as `tests/tasks/test_pendulum.py:6` imports its sibling helper module (`from controllers import PendulumSwingup`, `tests/tasks/controllers.py`).
  The four methods are exchangeable here: each has the same six score settings. `drive` reports results one at a time from a pool of jobs in flight, as the sweep loop receives them, so arrival order is something the tests can vary.

- [ ] **Step 1: Write the tests.**
  ```python
  def test_replay_of_the_results_reproduces_the_state(tmp_path):
      arms = synthetic_arms(); s = run_sweep(arms, _world(arms, seed=1, gains=(0.3, 0.6, 1.0)), tie_seed=5, state_dir=tmp_path / "a")
      fresh = new_scheduler(arms, tie_seed=5)
      for line in (tmp_path / "a" / "results.jsonl").read_text().splitlines():
          _issue_all(fresh); fresh.report(_result_from_json(json.loads(line)))
      assert _snapshot(fresh) == _snapshot(s)          # arms in order, rung, status, stop_reason, decisions

  def test_resume_through_load_equals_an_uninterrupted_run(tmp_path):     # G2, review 1 weak test 3
      arms = synthetic_arms(); world = _world(arms, seed=2, gains=(0.3, 0.6, 1.0))
      whole = run_sweep(arms, world, tie_seed=5)
      cut = tmp_path / "cut"; s = new_scheduler(arms, tie_seed=5, state_dir=cut)
      in_flight = drive(s, world, stop_after=120); assert in_flight              # stopped with jobs still out
      earlier = (cut / "scheduler.json").read_text()   # the state after 120 results
      s.report(result_of(world, s, in_flight[0]))       # result 121 is appended and saved ...
      (cut / "scheduler.json").write_text(earlier)      # ... then the save is lost: a crash between the two writes
      loaded = Scheduler.load(cut, arm_id_of=sim_arm_id)                     # the real path: _replay_results applies line 121
      assert json.loads((cut / "scheduler.json").read_text())["n_results"] == 121
      assert drive(loaded, world) == [] and _snapshot_unordered(loaded) == _snapshot_unordered(whole)
      # _snapshot_unordered: per arm (rung, status, stop_reason), and the decisions as a sorted list with n_results
      # removed, since a resume reorders arrivals and G1 says the decisions themselves must not change

  def test_committed_fixture_still_replays_to_its_saved_state():
      d = Path(__file__).parent / "fixtures" / "replay_small"
      saved = json.loads((d / "scheduler.json").read_text())
      fresh = _fresh_from(saved, rung0_arms=_arms_from_json(json.loads((d / "arms.json").read_text())))
      # _fresh_from: new_scheduler(rung0_arms, tie_seed=saved["config"]["tie_seed"]); the original rung-0 arms,
      # not the saved arm list, which also holds the expansions the sweep added
      for line in (d / "results.jsonl").read_text().splitlines():
          _issue_all(fresh); fresh.report(_result_from_json(json.loads(line)))
      assert _snapshot_json(fresh) == _snapshot_json_of(saved)

  @given(st.integers(0, 10_000), st.integers(0, 10_000), st.sampled_from(["none", "isolated", "doomed", "storm", "infra"]))
  @settings(max_examples=25, deadline=None)
  def test_every_stopped_arm_has_exactly_one_logged_reason(tie_seed, noise_seed, failures):   # G3
      arms = synthetic_arms()
      doomed = next(a for a in arms if a.method == "walk")
      fail = {"none": lambda a, s, n: None, "isolated": isolated_failures(0.05, noise_seed),
              "doomed": lambda a, s, n: "training" if a == doomed else None,
              "storm": failure_storm(0.4, noise_seed, arms), "infra": _timeouts(0.1, noise_seed)}[failures]
      s = run_sweep(arms, _world(arms, seed=noise_seed, gains=(0.0, 0.6, 1.0), fail=fail), tie_seed=tie_seed)
      stopped = {st.arm.label(): st for st in s.states() if st.status in ("pruned", "failed", "halted")}
      listed = Counter(a for d in s.decisions() for a in d.stopped)
      assert set(listed) == set(stopped) and all(n == 1 for n in listed.values())
      for d in s.decisions():
          for a in d.stopped:
              assert REASON_OF_STOP[stopped[a].stop_reason] == d.reason          # the arm's reason is its decision's
      if failures == "storm":
          assert any(d.kind == "halt" for d in s.decisions())                   # guard: the storm did halt the group
      if failures == "doomed":
          assert stopped[doomed.label()].stop_reason == "failure"               # guard: the failure path was taken

  def test_an_all_zero_first_round_is_all_zero_and_takes_the_no_evidence_rule():   # review 1 weak test 1
      arms = synthetic_arms()
      s = run_sweep(arms, _world(arms, seed=3, gains=(0.0, 0.6, 1.0)), tie_seed=3)
      rung0 = [r.auc for st in s.states() for r in s.rung_results(st.arm, 0) if r.status == "ok"]
      assert rung0 and all(x == 0.0 for x in rung0)                              # guard: the round really is all zero
      assert any(d.kind == "promotion" and d.rung == 0 and d.reason == "no_evidence" for d in s.decisions())

  def _finalists(s):      # ordinary finalists of the simulated group, controls and inverted arms left out
      return [st.arm for st in s.states() if st.status == "final" and st.arm.task == "pendulum_sparse"
              and st.arm.method in SIM_METHODS and st.arm.score != "inverted"]

  def _shares(arms, n, back=lambda m: m, gains=(0.3, 0.6, 1.0)):
      hits, ties = Counter(), 0
      for i in range(n):
          s = run_sweep(arms, World(quality=lambda arm: 0.4, gains=gains, noise_seed=1000 + i), tie_seed=i)
          hits.update(back(a.method) for a in _finalists(s))
          ties += sum(d.kind == "promotion" and d.reason in ("tie_draw", "no_evidence") for d in s.decisions())
      total = sum(hits.values()); return {m: hits[m] / total for m in SIM_METHODS}, ties

  def test_a_methods_chance_of_the_final_round_does_not_depend_on_its_position():
      arms = synthetic_arms()
      for order in (arms, arms[::-1]):                           # the list, and the list reversed
          assert all(abs(v - 0.25) < 0.10 for v in _shares(order, 150)[0].values())
      # 0.10: about 8 finalists per sweep give a standard error of 0.0125 for a share of 0.25 over 150 sweeps;
      # finalists of one sweep are correlated, so the bound is 4 standard errors, doubled.

  def test_renaming_methods_leaves_each_methods_share_of_finalists_unchanged():    # G1, review 1 coverage gap 5
      # reverse the alphabetical order of the four names; map each finalist back to its original method
      # gains (0.0, 0.6, 1.0): rung 0 is all zero, so the cut is made by the draw, where names could matter
      rename = {"ball": "walk", "buffer_scored": "genetic", "genetic": "buffer_scored", "walk": "ball"}
      a, ties_a = _shares(synthetic_arms(), 150, gains=(0.0, 0.6, 1.0))
      b, ties_b = _shares(synthetic_arms(rename=rename), 150, back=lambda m: rename[m], gains=(0.0, 0.6, 1.0))   # its own inverse
      assert ties_a >= 150 and ties_b >= 150                   # guard: every sweep had a tied cut (rung 0 at least)
      assert all(abs(a[m] - b[m]) < 0.10 for m in SIM_METHODS)

  def test_an_all_zero_first_round_keeps_every_method():
      arms = synthetic_arms()
      for i in range(30):
          s = run_sweep(arms, World(quality=lambda arm: 0.4, gains=(0.0, 0.6, 1.0), noise_seed=i), tie_seed=i)
          assert {st.arm.method for st in s.states() if st.rung >= 1 and st.arm.task == "pendulum_sparse"} >= set(SIM_METHODS)

  def test_an_all_zero_sweep_uses_exactly_the_planned_totals():          # G4, ruling R-A
      arms = synthetic_arms(); planned_jobs, planned_steps = planned_jobs_and_steps(arms)
      # The ladder counts an arm that several winners could add (each dense task's uniform and point) as present
      # with probability 1 - prod(1 - p) (ladder.py:12-15, _merge at :39-41): 0.9998 for each of the 6 dense
      # anchors here, not 1. So the plan falls short of the sweep's exact count by about 0.001 arms at the final
      # rung, and the totals are compared to within one job (and one final-rung job's steps).
      for i in range(10):
          s = run_sweep(arms, World(quality=lambda arm: 0.0, gains=(0.0, 0.0, 0.0), noise_seed=i), tie_seed=i)
          assert all(d.reason in ("no_evidence", "no_selection") for d in s.decisions() if d.kind == "promotion")
          jobs, steps = jobs_and_steps(s)
          assert abs(jobs - planned_jobs) < 1 and abs(steps - planned_steps) < BUDGETS[-1]

  def test_the_best_arm_reaches_the_final_round_most_of_the_time():
      arms = synthetic_arms(); reached = 0
      for i in range(200):
          quality, best = _qualities(arms, seed=i)        # base_quality over U(0.2, 0.6), one rung-0 arm at 0.9
          s = run_sweep(arms, World(quality=quality, gains=(0.3, 0.6, 1.0), noise_seed=5000 + i), tie_seed=i)
          reached += s.state(best).status == "final"
      assert reached / 200 >= 0.85
  ```
  Helpers: `_world(arms, seed, gains, fail=...)` is `World(quality=_qualities(arms, seed=seed)[0], gains=gains, noise_seed=seed, fail=fail)`; `_timeouts(rate, seed)` is `isolated_failures(rate, seed, kind="timeout")`. These run about 860 in-memory sweeps of a few hundred results each. If the file takes more than 60 s, lower the sweep counts in proportion and report the new counts; do not mark the tests slow.
- [ ] **Step 2: Run.** `uv run pytest tests/sweep/test_scheduler_e2e.py -q`. Expected: the fixture test FAILS (no fixture yet); the others pass or expose a bug.
- [ ] **Step 3: Generate the fixture.** `make_replay_fixture.py` runs one `run_sweep` on the first 2 score settings of 3 of the methods (6 arms and the controls), `tie_seed=1`, `noise_seed=1`, `gains=(0.0, 0.6, 1.0)`, into the fixture directory, with one arm forced to fail every attempt (`fail=lambda arm, seed, attempt: "training" if arm == that_arm else None`), and writes those rung-0 arms to `arms.json` with the scheduler's arm codec. The script puts `Path(__file__).parents[1]` (`tests/sweep`) first on `sys.path` before `import sweep_sim`, since a script's own directory is what Python adds. Run it once: `uv run python tests/sweep/fixtures/make_replay_fixture.py`. Commit the three files it writes. The script's docstring says: regenerate only when a spec change alters the rules or a task adds a `RunResult` field, and say so in that commit. Tasks 8 (`train_fingerprint`), 13 (`pool_success_share`), 21 (`train_wall_s`, `eval_wall_s`) and 23 (`optimizer_steps`, `optimizer_steps_planned`) add fields, so each of them ends by regenerating it with `uv run python tests/sweep/fixtures/make_replay_fixture.py` and committing the result with the task.
- [ ] **Step 4: Run.** Expected: PASS. If the 0.85, the position or the rename assertions fail, stop and report the measured values: do not change the thresholds. Then the gate.
- [ ] **Step 5: Commit.** `test(sweep): replay and resume, decision-log completeness, the planned budget and an end-to-end fairness simulation`

---

### Task 8: Duplicate-training detector

Spec §5.8, §4.3 (a duplicate class counts once for coverage).

**Files:**
- Create: `src/resetsweep/fingerprint.py`, `src/resetsweep/sweep/duplicates.py`
- Modify: `src/resetsweep/train.py` (`RunResult`, the loop at `:799-811`, the summary), `src/resetsweep/sweep/scheduler.py` (`_promote`, `_FLOAT_RESULT_FIELDS` unchanged: the field is a string), `src/resetsweep/results/analysis.py`, `src/resetsweep/results/questions.py` (write the table), `src/resetsweep/results/cli.py:196-198` (print the count), `tests/conftest.py`
- Test: `tests/test_fingerprint.py`, `tests/sweep/test_duplicates.py`, `tests/sweep/test_scheduler.py`, `tests/test_train.py`, `tests/results/test_analysis_core.py`

**Interfaces:**
- Produces:
  ```python
  # fingerprint.py
  FINGERPRINT_KEYS: Final = ("ppo/policy_loss", "ppo/value_loss", "train/curriculum_return")
  class Fingerprint:
      def add(self, row: Mapping[str, float]) -> None    # one training iteration, the values as logged
      def hexdigest(self) -> str                         # sha256, first 16 hex characters
  def fingerprint_rows(rows: Iterable[Mapping[str, float]]) -> str

  # train.py
  RunResult.train_fingerprint: str                       # "" for a failed run

  # duplicates.py
  @dataclass(frozen=True)
  class RunKey:
      arm: str; seed: int; fingerprint: str
  def duplicate_classes(runs: Iterable[RunKey]) -> tuple[tuple[str, ...], ...]
      # sets of 2+ arms that share a fingerprint on every seed they have in common, and share at least one seed;
      # each class sorted, classes sorted

  # results/analysis.py
  def duplicate_training(rows: Sequence[Mapping[str, Any]]) -> list[Row]
      # rows carry group, round, arm, seed, fingerprint; output one row per class: group, round, arms, n_seeds
  ```

- [ ] **Step 1: Write the failing tests.**
  ```python
  def test_equal_series_give_equal_fingerprints_and_any_change_differs():
      rows = [{"ppo/policy_loss": 0.1, "ppo/value_loss": 2.0, "train/curriculum_return": -0.5}] * 3
      assert fingerprint_rows(rows) == fingerprint_rows([dict(r) for r in rows])
      assert fingerprint_rows(rows) != fingerprint_rows(rows[:2])
      assert fingerprint_rows(rows) != fingerprint_rows([{**rows[0], "ppo/value_loss": 2.0000001}] + rows[1:])

  def test_nan_is_a_value_not_a_wildcard():                      # Review Focus 5
      a = [{"ppo/policy_loss": 0.1, "ppo/value_loss": 2.0, "train/curriculum_return": math.nan}]
      assert fingerprint_rows(a) == fingerprint_rows([dict(a[0])])
      assert fingerprint_rows(a) != fingerprint_rows([{**a[0], "ppo/policy_loss": 0.2}])
      assert fingerprint_rows(a) != fingerprint_rows([{**a[0], "train/curriculum_return": 0.0}])

  def test_missing_key_is_an_error():
      with pytest.raises(KeyError): fingerprint_rows([{"ppo/policy_loss": 0.1}])

  def test_two_identical_runs_are_flagged():
      runs = [RunKey("a", 0, "x"), RunKey("b", 0, "x"), RunKey("c", 0, "y")]
      assert duplicate_classes(runs) == (("a", "b"),)

  def test_arms_that_differ_on_any_shared_seed_are_not_duplicates():
      runs = [RunKey("a", 0, "x"), RunKey("b", 0, "x"), RunKey("a", 1, "p"), RunKey("b", 1, "q")]
      assert duplicate_classes(runs) == ()

  def test_arms_with_no_seed_in_common_are_not_duplicates():
      assert duplicate_classes([RunKey("a", 0, "x"), RunKey("b", 1, "x")]) == ()

  def test_empty_fingerprints_never_match():
      assert duplicate_classes([RunKey("a", 0, ""), RunKey("b", 0, "")]) == ()
  ```
  `tests/test_train.py`: two `run(_spec(seed=3), ...)` calls give the same `train_fingerprint`; `seed=4` gives another; the fingerprint equals `fingerprint_rows` over the recorder's logged iteration rows.
  `tests/sweep/test_scheduler.py`:
  ```python
  def test_duplicates_are_flagged_before_the_cut(make_result):
      s = _new(None, [UNIFORM_A, POINT_A, WALK_A, BALL_A, GEN_A])
      _step(s, 100, _by_label({}), fingerprint_of=lambda job: "same" if job.arm in (WALK_A, BALL_A) else job.arm.label())
      s.promotions(); d = next(d for d in s.decisions() if d.kind == "promotion")
      assert d.duplicates == ((BALL_A.label(), WALK_A.label()),)

  def test_a_duplicate_class_counts_once_for_coverage_in_the_scheduler():   # review 1 worst case 6
      # pendulum_sparse: uniform, point, 3 ball arms (success_band sgs, slope signed, critic_loss pos_value_loss)
      # that train identically, and 4 walk arms (critic_value, success_classifier, rnd, random). All AUCs 0.
      # quota ceil(7 / 3) = 3. Pass 1 takes one ball and one walk; the ball pick covers all three ball families,
      # so the family pass gives the last place to walk. Without the rule, some tie seeds would give it to ball.
      arms = _dup_group()                                                  # the 9 arms above
      ball = {a for a in arms if a.method == "ball"}
      for tie_seed in range(10):
          s = _new(None, arms, tie_seed=tie_seed)
          _step(s, 100, _by_label({}), fingerprint_of=lambda job: "same" if job.arm in ball else job.arm.label())
          s.promotions(); d = next(d for d in s.decisions() if d.kind == "promotion")
          assert d.duplicates == (tuple(sorted(a.label() for a in ball)),)
          assert sorted(a.split("/")[1].split("[")[0] for a in d.promoted) == ["ball", "walk", "walk"]
          assert len(d.uncovered_families) == 2 and set(d.uncovered_families) <= {"critic_value", "success_classifier", "rnd", "random"}
  ```
  `tests/results/test_analysis_core.py`: `duplicate_training` on rows of two groups returns one row per class with the right group, round and arms, and none for a group with distinct fingerprints.
- [ ] **Step 2: Run.** `uv run pytest tests/test_fingerprint.py tests/sweep/test_duplicates.py -q`. Expected: FAIL, modules missing.
- [ ] **Step 3: Implement.** `Fingerprint.add` feeds `struct.pack("<d", value)` for each key in `FINGERPRINT_KEYS` order, with every NaN first replaced by one canonical NaN (`float("nan")`), so the bytes do not depend on the NaN's payload. `train.run` adds each iteration's logged values. `_promote` builds `RunKey(arm.label(), seed, fingerprint)` from the rung's ok results of the group's candidates and protected arms, and stores the classes in the `Decision`; it logs a warning naming them. Before calling `select`, it sets each candidate's `dup_class` to the first label of the class it belongs to (classes are sorted, so the id does not depend on arrival), `None` for an arm in no class; protected arms are not candidates, so a class id is only ever shared by candidates. `analysis.duplicate_training` reads the fingerprint from the rows it is given: for the old sweep, `questions.py` computes it with `fingerprint_rows` from the stored history rows of each ok run. Then regenerate the replay fixture of task 7, since `RunResult` gained a field: `uv run python tests/sweep/fixtures/make_replay_fixture.py`, and commit the three files with this task.
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `feat: fingerprint each run's training and flag duplicate arms before a cut and in the analysis`

---

### Task 9: The sweep's report: group states, provisional, pruned finalists, reasons

Spec §8.1.

**Files:**
- Modify: `src/resetsweep/sweep/report.py` (docstring; `:64-92`; `:95-107`; `:277-298`; `:341-362` deleted; `:365-475`; `render_markdown`; `_tables`), `src/resetsweep/sweep/main.py:1239-1256`
- Test: `tests/sweep/test_report.py`

**Interfaces:**
- Consumes: `Scheduler.group_states()`, `.decisions()`, `ArmState.stop_reason`, `.seed_failures()` (tasks 4–6).
- Produces: `build_report(source, *, tick=...) -> dict[str, Any]` with:
  ```
  seed_policy: "all_ok_seeds"
  provisional: str | None          # None only when every group is complete
  groups: [{task, task_kw, state: "complete"|"partial"|"halted", ranked: bool, seeds_planned,
            arms: [{label, arm_id, method, config, status, stop_reason, rung, iqm_auc, normalised,
                    seeds_ok, seed_failures, short_seeds, zero_seeds}],
            duplicates: [[label, ...], ...]}]
  overall: [...]                   # from complete groups only
  stops: [{group, method, reason, n}]
  unranked: [...]                  # arms stopped before the final round
  ```
  `rank_rung` and the fallback to an earlier rung are removed: a group is ranked on its final round or not at all. `ReportSource` gains `group_states`, `decisions`, `seed_failures`, `arm_id(arm, rung)`.

- [ ] **Step 1: Write the failing tests,** on a hand-built fake `ReportSource`: `_source(complete=, partial=, halted=, pruned_in_final=, seeds=)` returns exactly the arm states, results, group states and decisions its arguments describe (each named group has `uniform`, `point`, one `ball` and one `walk` arm on the final round), so the group count is the number of groups named.
  ```python
  def test_report_is_provisional_until_every_group_is_complete():
      r = build_report(_source(complete=["pendulum_sparse"], partial=["ramp_deceptive"]))
      assert r["provisional"] == "provisional: 1 of 2 groups complete"
      assert build_report(_source(complete=["pendulum_sparse", "ramp_deceptive"]))["provisional"] is None

  def test_partial_and_halted_groups_are_listed_not_ranked():
      r = build_report(_source(complete=["pendulum_sparse"], partial=["ramp_deceptive"], halted=["acrobot_swingup_sparse"]))
      g = {x["task"]: x for x in r["groups"]}
      assert (g["ramp_deceptive"]["state"], g["ramp_deceptive"]["ranked"]) == ("partial", False)
      assert g["acrobot_swingup_sparse"]["state"] == "halted"
      assert all(a["normalised"] is None for a in g["ramp_deceptive"]["arms"])
      assert {row["config"] for row in r["overall"]} <= {a["config"] for a in g["pendulum_sparse"]["arms"]}

  def test_arms_pruned_in_the_final_round_are_in_their_groups_table():
      r = build_report(_source(complete=["pendulum_sparse"], pruned_in_final=["walk[p_task=0.5]/random"]))
      row = next(a for a in r["groups"][0]["arms"] if "walk" in a["label"])
      assert (row["status"], row["stop_reason"], row["normalised"]) == ("pruned", "dominated", None)

  def test_each_arm_is_scored_on_all_its_ok_seeds():
      r = build_report(_source(complete=["pendulum_sparse"], seeds={"ball": [0.1, 0.2, 0.3, 0.4, 0.5], "walk": [0.9, 0.9, 0.9, 0.9]}))
      rows = {a["method"]: a for a in r["groups"][0]["arms"]}
      assert rows["ball"]["iqm_auc"] == pytest.approx(0.3) and rows["ball"]["seeds_ok"] == 5
      assert (rows["walk"]["seeds_ok"], rows["walk"]["seed_failures"], rows["walk"]["short_seeds"]) == (4, 1, True)
      assert r["seed_policy"] == "all_ok_seeds" and "common_seeds" not in r["groups"][0]

  def test_stops_table_counts_arms_by_group_method_and_reason():
      r = build_report(_source_after_all_zero_round())
      assert sum(x["n"] for x in r["stops"]) == _n_stopped_arms
      assert {"group", "method", "reason", "n"} == set(r["stops"][0])
      assert any(x["reason"] == "cut_no_evidence" for x in r["stops"])

  def test_arm_rows_carry_the_arm_id_of_the_ranked_rung():
      r = build_report(_source(complete=["pendulum_sparse"]))
      assert all(len(a["arm_id"]) == 16 for a in r["groups"][0]["arms"])

  def test_markdown_shows_the_provisional_line_and_the_stop_table():
      text = render_markdown(build_report(_source(complete=["pendulum_sparse"], partial=["ramp_deceptive"])))
      assert "**provisional: 1 of 2 groups complete**" in text and "| group | method | reason | n |" in text
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/sweep/test_report.py -q`. Expected: the new tests FAIL (`KeyError: 'state'`).
- [ ] **Step 3: Implement.** Rows for a group are every arm on the group's highest rung, whatever its status. A complete group is ranked by `(-iqm, label)` over arms with a live status, and normalised between `uniform` and the best, as now. The duplicate classes come from the last promotion decision of the group. Delete the tests of the common seed count and of the fallback rung, and list them in the commit body (spec §8.1).
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `feat(sweep)!: report group states, pruned finalists and stop reasons; provisional until complete`

---

### Task 10: Pilot spec, pilot scheduler and the learnability gate

Spec §9.1, §9.3.

**Files:**
- Create: `src/resetsweep/sweep/pilot.py`, `src/resetsweep/sweep/learnability.py`
- Test: `tests/sweep/test_pilot.py`, `tests/sweep/test_learnability.py`

**Interfaces:**
- Consumes: `Arm`, `group_label` (`sweep/arms.py`); `METHODS`, `P_TASK_DEFAULT` (`resetsweep.methods`); `Job`, `ArmState`, `RunDefaults`, `spec_for` (`sweep/scheduler.py`); `RunResult.success_at_start`, `.best_success`, `.failure_kind` (task 3).
- Produces:
  ```python
  # pilot.py
  PILOT_ARMS: Final[Mapping[str, tuple[Kw, str | None, Kw]]]   # method -> (method_kw, score, score_kw):
      # uniform, point: ((), None, ());  visited, phased: ((("p_task", 0.5),), None, ())
      # ball, genetic, walk, buffer_scored: ((("p_task", 0.5),), "random", ())
      # own_success: ((("p_task", 0.5), ("order", "uniform")), None, ())
      # visited_count: ((("p_task", 0.5), ("count", "neighbour")), "visit_count", (("post_reward", "count"),))
      # (the settings of each method's first rung-0 arm today, with p_task = P_TASK_DEFAULT; "random" is always trusted)
  def pilot_arms(group: GroupKey) -> list[Arm]
      # one Arm(task, task_kw, method, *PILOT_ARMS[method]) per method of METHODS.names(), built directly:
      # not taken from arm_space("rung0"), which holds sparse tasks only (arms.py:245-246), so a dense group
      # (dense_controls, ppo_tuning, acrobot_nan) has pilot arms too. An unknown task raises ValueError.

  @dataclass(frozen=True, kw_only=True)
  class Variant:
      name: str
      ppo: Mapping[str, Any] = field(default_factory=dict)       # PPOConfig field overrides
      task_kw: Mapping[str, Any] = field(default_factory=dict)   # added to the group's task settings

  @dataclass(frozen=True, kw_only=True)
  class PilotSpec:
      name: str
      budget_steps: int
      seeds: tuple[int, ...]
      groups: tuple[GroupKey, ...]
      methods: tuple[str, ...] | None      # None: the whole pilot set
      variants: tuple[Variant, ...]        # at least one; the default is Variant(name="default")
      gate: bool
      def jobs(self) -> list[PilotJob]     # groups x arms x variants x seeds, in that nesting order

  def load_pilot_spec(path: Path) -> PilotSpec

  @dataclass(frozen=True)
  class PilotJob(Job):                     # rung is always 0
      variant: str = "default"

  def pilot_run_spec(job: PilotJob, spec: PilotSpec, defaults: RunDefaults) -> RunSpec
      # spec_for(...) with the variant's ppo overrides applied through dataclasses.replace

  class PilotScheduler:                    # satisfies main.SchedulerLike
      def __init__(self, spec: PilotSpec, *, state_dir: Path | None, arm_id_of: Callable[[PilotJob], str]) -> None
      def next_jobs(self, k: int, *, max_rung: int | None = None) -> list[Job]
      def report(self, result: RunResult) -> None
      def is_live(self, job: Job) -> bool           # always True
      def done(self) -> bool
      def promotions(self) -> None                  # nothing to do
      def states(self) -> tuple[ArmState, ...]
      def save(self) -> None
      def results(self) -> list[tuple[PilotJob, RunResult]]

  def pilot_report(spec: PilotSpec, results: Sequence[tuple[PilotJob, RunResult]]) -> dict[str, Any]
      # rows per (group, arm, variant): seeds, aucs, best_success, success_at_start, steps_to_first_success,
      # failures [{seed, kind, error}]

  # learnability.py
  GATE_MIN_SUCCESS: Final = 0.02
  GATE_MIN_RISE: Final = 0.02

  @dataclass(frozen=True, kw_only=True)
  class GateVerdict:
      group: str
      passed: bool
      reason: Literal["learned", "no_learning", "failure_storm", "no_ok_runs"]
      best_arm: str | None
      best_success: float | None
      n_ok: int
      n_failed: int

  @dataclass(frozen=True, kw_only=True)
  class GateRecord:
      budget_steps: int
      settings: Mapping[str, Mapping[str, Any]]      # task family -> {"num_envs": int, "ppo": {...}}
      verdicts: tuple[GateVerdict, ...]
      def save(self, path: Path) -> None
      @classmethod
      def load(cls, path: Path) -> GateRecord

  def gate_verdict(group: str, runs: Sequence[tuple[str, RunResult]], *,
                   storm_share: float = 0.25, storm_min_failures: int = 3, storm_min_results: int = 8) -> GateVerdict
  def check_gate(record: GateRecord, *, groups: Sequence[GroupKey], r0_steps: int,
                 settings: Mapping[str, Mapping[str, Any]]) -> tuple[list[GroupKey], list[str]]
      # (groups admitted, problems). Any problem means the sweep must not start.
  ```
  The TOML a spec file holds (unknown keys are errors):
  ```toml
  name = "baseline"
  budget_steps = 72645561
  seeds = [0, 1, 2, 3, 4]
  gate = false
  methods = ["uniform"]          # optional; omit for the whole pilot set

  [[groups]]
  task = "maze"
  task_kw = { lanes = 5 }        # optional

  [[variants]]                   # optional
  name = "no_action_cost"
  task_kw = { action_cost = 0.0 }
  ppo = { kl_policy = "adaptive_lr" }
  ```

- [ ] **Step 1: Write the failing tests.**
  ```python
  # test_pilot.py
  def test_pilot_set_has_one_arm_per_method():
      arms = pilot_arms(("maze", ()))
      assert sorted(a.method for a in arms) == sorted(METHODS.names()) and len(arms) == 10
      assert {a.score for a in arms if a.method in ("ball", "genetic", "walk", "buffer_scored")} == {"random"}
      assert set(arms) <= set(arm_space("rung0"))          # on a sparse task they are arms the sweep has too

  @pytest.mark.parametrize("task", ["pendulum_dense", "acrobot_swingup_dense", "claw"])
  def test_dense_groups_have_pilot_arms(task):            # review 1 feasibility 3
      arms = pilot_arms((task, ()))
      assert len(arms) == 10 and {a.task for a in arms} == {task}
      assert all(spec_for(a, seed=0, step_budget=1000, defaults=DEFAULTS).task == task for a in arms)   # each builds a RunSpec

  def test_an_unknown_task_has_no_pilot_arms():
      with pytest.raises(ValueError): pilot_arms(("nope", ()))

  def test_pilot_arms_carry_the_groups_task_settings():
      assert all(a.task_kw == (("lanes", 5),) for a in pilot_arms(("maze", (("lanes", 5),))))

  def test_spec_loads_from_toml(tmp_path):
      spec = load_pilot_spec(_write(tmp_path, BASELINE_TOML))        # the example above, with 2 groups
      assert (spec.name, spec.budget_steps, spec.seeds, spec.gate, spec.methods) == ("baseline", 72645561, (0, 1, 2, 3, 4), False, ("uniform",))
      assert spec.variants[0].ppo == {"kl_policy": "adaptive_lr"} and len(spec.jobs()) == 2 * 1 * 1 * 5

  @pytest.mark.parametrize("bad", ['extra = 1', 'seeds = []', 'budget_steps = 0', 'methods = ["nope"]'])
  def test_spec_rejects_bad_input(tmp_path, bad):
      with pytest.raises(ValueError): load_pilot_spec(_write(tmp_path, _toml_with(bad)))

  def test_spec_rejects_an_unknown_task_and_an_unknown_ppo_field(tmp_path):
      for bad in ('[[groups]]\ntask = "nope"', '[[variants]]\nname = "v"\nppo = { nope = 1 }'):
          with pytest.raises(ValueError): load_pilot_spec(_write(tmp_path, _toml_with(bad)))

  def test_variant_changes_the_run_spec_and_the_arm_id():
      a, b = (pilot_run_spec(j, SPEC, DEFAULTS) for j in _same_arm_two_variants())
      assert b.ppo.kl_policy == "adaptive_lr" and a.arm_id() != b.arm_id()       # kl_policy arrives with task 23:
                                                                                 # until then use ppo = { lr = 0.0003 }
  def test_pilot_scheduler_issues_every_job_once_and_never_retries():
      s = PilotScheduler(SPEC, state_dir=None, arm_id_of=_id); seen = []
      while not s.done():
          for job in s.next_jobs(3):
              seen.append(job); s.report(_failed(job) if len(seen) == 2 else _ok(job))
      assert len(seen) == len(SPEC.jobs()) == len(set(seen)) and all(s.is_live(j) for j in seen)

  def test_pilot_scheduler_resumes_without_rerunning(tmp_path):
      s = PilotScheduler(SPEC, state_dir=tmp_path, arm_id_of=_id); first = s.next_jobs(2)
      for job in first: s.report(_ok(job))
      again = PilotScheduler(SPEC, state_dir=tmp_path, arm_id_of=_id)
      assert len(again.results()) == 2 and not set(again.next_jobs(1000)) & set(first)

  def test_pilot_report_lists_failures_with_their_kind():
      rep = pilot_report(SPEC, [(JOB, _failed(JOB, kind="non_finite", error="nan in obs at iteration 7"))])
      assert rep["rows"][0]["failures"] == [{"seed": JOB.seed, "kind": "non_finite", "error": "nan in obs at iteration 7"}]

  # test_learnability.py
  def test_group_passes_when_some_run_learns(make_result):
      v = gate_verdict("maze", [("uniform", make_result(best_success=0.0)), ("ball", make_result(best_success=0.4))])
      assert (v.passed, v.reason, v.best_arm, v.best_success) == (True, "learned", "ball", 0.4)

  def test_plain_ppo_alone_is_enough(make_result):
      assert gate_verdict("maze", [("uniform", make_result(best_success=0.03))]).passed

  def test_three_successes_in_512_do_not_pass(make_result):                     # the dead acrobot
      v = gate_verdict("acrobot", [("ball", make_result(best_success=3 / 512))])
      assert (v.passed, v.reason) == (False, "no_learning")

  def test_success_that_was_there_before_training_does_not_pass(make_result):   # ramp_deceptive at step 0
      assert not gate_verdict("ramp", [("uniform", make_result(success_at_start=0.121, best_success=0.13))]).passed
      assert gate_verdict("ramp", [("uniform", make_result(success_at_start=0.121, best_success=0.141))]).passed

  def test_failure_storm_fails_the_gate(make_result):
      runs = [(f"a{i}", make_result(status="failed", failure_kind="non_finite", error="x")) for i in range(3)] \
           + [(f"b{i}", make_result(best_success=0.5)) for i in range(5)]
      assert gate_verdict("acrobot", runs).reason == "failure_storm"            # 8 arms, 3 with a failure: max(3, 2) = 3
      assert gate_verdict("acrobot", runs[1:] + [("b5", make_result(best_success=0.5))]).reason == "learned"   # 2 of 8: no storm

  def test_no_ok_runs(make_result):
      v = gate_verdict("g", [("a", make_result(status="failed", failure_kind="timeout", error="x"))])
      assert (v.passed, v.reason, v.n_ok, v.n_failed) == (False, "no_ok_runs", 0, 1)

  def test_gate_record_round_trips(tmp_path):
      RECORD.save(tmp_path / "g.json"); assert GateRecord.load(tmp_path / "g.json") == RECORD

  def test_check_gate_admits_passes_and_drops_failures():
      admitted, problems = check_gate(RECORD, groups=[("maze", ()), ("maze_trap", ())], r0_steps=RECORD.budget_steps, settings=RECORD.settings)
      assert (admitted, problems) == ([("maze", ())], [])                       # RECORD: maze passed, maze_trap failed

  def test_check_gate_reports_a_group_with_no_verdict():
      _, problems = check_gate(RECORD, groups=[("cartpole_swingup_sparse", ())], r0_steps=RECORD.budget_steps, settings=RECORD.settings)
      assert len(problems) == 1 and "cartpole_swingup_sparse" in problems[0]
  ```
  (The stale-file cases are in task 11, where the sweep refuses to start.)
- [ ] **Step 2: Run.** `uv run pytest tests/sweep/test_pilot.py tests/sweep/test_learnability.py -q`. Expected: FAIL, modules missing.
- [ ] **Step 3: Implement.**
  - A run passes when `status == "ok"`, `best_success >= GATE_MIN_SUCCESS` and `best_success - success_at_start >= GATE_MIN_RISE`. The verdict's best arm is the passing run with the highest `best_success`, or, when none passes, the ok run with the highest.
  - The storm rule is task 5's, over the pilot's arms (a pilot has one fixed job list, so there is one count, not one per slot): at least `storm_min_results` arms with a result, and at least `max(storm_min_failures, ceil(storm_share × n))` of those `n` with a `training` or `non_finite` failure. It is checked before learning.
  - `PilotScheduler` keeps its results in `pilot_results.jsonl` (one line per result, with the job's group, arm label, variant and seed) and reads the file on construction. A failed result finishes its job.
  - `check_gate`: a group with no verdict is a problem; a failed verdict drops the group; `record.budget_steps > r0_steps` is one problem; a family whose `settings` differ is one problem naming every task of that family.
- [ ] **Step 4: Run.** Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `feat(sweep): pilot specs, a fixed-job pilot scheduler and the learnability gate`

---

### Task 11: Pilot mode and gate enforcement

Spec §9.2, §9.3, §10.

**Files:**
- Create: `pilots/learnability.toml`, `pilots/r0_budget.toml`, `pilots/acrobot_nan.toml`, `pilots/baseline.toml`, `pilots/dead_tasks.toml`, `pilots/dense_controls.toml`, `pilots/ppo_tuning.toml`
- Modify: `src/resetsweep/sweep/arms.py:247-266`, `src/resetsweep/sweep/scheduler.py` (`SchedulerConfig`, `_promote`'s expansion at `:705-710`), `src/resetsweep/sweep/main.py` (`Settings` `:285-306`, `load_settings` `:349-413`, `_sweep` `:1259-1325`, `_run_sweep` `:1328-1473`, the module docstring), `src/resetsweep/launch/launcher.py:701-719, 1053` and its argument checks
- Test: `tests/sweep/test_arms.py`, `tests/sweep/test_main.py`, `tests/launch/test_launcher.py`, `tests/sweep/test_pilot.py`

**Interfaces:**
- Consumes: everything task 10 produces; `SweepLoop` (`main.py:741`).
- Produces:
  ```python
  # arms.py
  def arm_space(stage: Stage, *, survivors: Sequence[Arm] = (), tasks: Sequence[str] | None = None,
                variants: Collection[GroupKey] | None = None) -> list[Arm]
      # rung0: only `tasks` (None: every sparse task). rung1_expand: a task variant only if its group is in
      # `variants` (None: all).

  # scheduler.py
  SchedulerConfig.allowed_variants: tuple[GroupKey, ...] | None = None    # saved with the state

  # main.py
  Settings.pilot: Path | None             # SWEEP_PILOT
  Settings.learnability_file: Path        # SWEEP_LEARNABILITY_FILE, default /workspace/pilot-learnability/learnability.json
  EXIT_GATE: Final = 7                    # no gate file, or a stale one
  PILOT_RESULTS_FILE, PILOT_REPORT_FILE, LEARNABILITY_FILE: Final   # "pilot_results.jsonl", "pilot_report.json", "learnability.json"

  # launcher.py
  --pilot PATH      # sets SWEEP_PILOT=PATH and SWEEP_STATE_DIR=/workspace/pilot-<spec name>; not with --smoke
  ```

- [ ] **Step 1: Write the failing tests.**
  ```python
  # test_arms.py
  def test_rung0_can_be_limited_to_tasks():
      assert {a.task for a in arm_space("rung0", tasks=["maze", "pendulum_sparse"])} == {"maze", "pendulum_sparse"}
      with pytest.raises(ValueError): arm_space("rung0", tasks=["pendulum_dense"])

  def test_only_admitted_variants_are_expanded():
      ball = next(a for a in arm_space("rung0") if a.task == "maze_trap" and a.method == "ball")
      out = arm_space("rung1_expand", survivors=[ball], variants=[("maze_trap", (("trap_scale", 0.5),))])
      assert {a.task_kw for a in out if a.task_kw} == {(("trap_scale", 0.5),)}
      assert not any(a.task_kw for a in arm_space("rung1_expand", survivors=[ball], variants=[]))

  # test_main.py  (world and pool_factory are the fakes of tests/sweep/conftest.py)
  def test_sweep_does_not_start_without_a_gate_file(tmp_path, caplog):
      assert _run(_env(tmp_path)) == 7
      assert "SWEEP_LEARNABILITY_FILE" in caplog.text and "pilots/learnability.toml" in caplog.text
      assert not (tmp_path / "scheduler.json").exists()

  def test_smoke_run_needs_no_gate_file(tmp_path):
      assert _run(_env(tmp_path, SWEEP_SMOKE="1")) == 0

  def test_a_task_that_failed_the_gate_is_left_out(tmp_path, caplog):
      _write_gate(tmp_path, passed=ALL_SPARSE - {"maze_trap"}, failed={"maze_trap"})
      assert _run(_env(tmp_path, SWEEP_LEARNABILITY_FILE=str(tmp_path / "learnability.json"))) == 0
      tasks = {row["arm"]["task"] for row in json.loads((tmp_path / "scheduler.json").read_text())["arms"]}
      assert "maze_trap" not in tasks and "maze" in tasks and "maze_trap: failed the learnability gate" in caplog.text

  @pytest.mark.parametrize("change, word", [({"budget_steps": 10**12}, "budget"), ({"num_envs": 3}, "num_envs"), ({"lr": 0.5}, "ppo")])
  def test_a_stale_gate_file_stops_the_sweep_and_names_the_task(tmp_path, caplog, change, word):   # Review Focus 4
      _write_gate(tmp_path, passed=ALL_SPARSE, **change)
      assert _run(_env(tmp_path, SWEEP_LEARNABILITY_FILE=str(tmp_path / "learnability.json"))) == 7
      assert word in caplog.text and "stale" in caplog.text and "pendulum_sparse" in caplog.text

  def test_a_variant_without_a_pass_is_not_expanded(tmp_path):
      _write_gate(tmp_path, passed=ALL_SPARSE)                    # no verdict for maze[lanes=5]
      _run(_env(tmp_path, SWEEP_LEARNABILITY_FILE=str(tmp_path / "learnability.json")))
      cfg = json.loads((tmp_path / "scheduler.json").read_text())["config"]
      assert cfg["allowed_variants"] == []

  def test_pilot_mode_runs_each_job_once_and_writes_the_gate_file(tmp_path, world):
      spec = _write_spec(tmp_path, groups=["pendulum_sparse"], seeds=[0, 1], gate=True, budget_steps=1000)
      assert _run(_env(tmp_path, SWEEP_PILOT=str(spec))) == 0
      jobs = _sweep_jobs(world); assert len(jobs) == 10 * 2 and len({(j.spec.arm_id(), j.spec.seed) for j in jobs}) == 20
      assert not (tmp_path / "scheduler.json").exists()
      record = GateRecord.load(tmp_path / "learnability.json")
      assert record.budget_steps == 1000 and [v.group for v in record.verdicts] == ["pendulum_sparse"]
      assert json.loads((tmp_path / "pilot_report.json").read_text())["name"] == spec.stem

  def test_pilot_mode_stops_at_the_budget_like_a_sweep(tmp_path, world):
      spec = _write_spec(tmp_path, groups=list(ALL_SPARSE), seeds=[0, 1, 2], budget_steps=10**9)
      _run(_env(tmp_path, SWEEP_PILOT=str(spec), SWEEP_CAP_USD="6"))
      assert _ledger(tmp_path)[-1]["spent_usd"] <= 6.0 and len(_sweep_jobs(world)) < 11 * 10 * 3

  def test_pilot_without_gate_writes_no_gate_file(tmp_path):
      _run(_env(tmp_path, SWEEP_PILOT=str(_write_spec(tmp_path, groups=["pendulum_sparse"], seeds=[0], gate=False, budget_steps=1000))))
      assert not (tmp_path / "learnability.json").exists()

  # test_pilot.py
  @pytest.mark.parametrize("name, n_jobs", [("learnability", 14 * 10 * 2), ("r0_budget", 11 * 10 * 2), ("acrobot_nan", 2 * 2 * 3),
                                            ("baseline", 5 * 1 * 4 * 5), ("dead_tasks", 5 * 10 * 2),
                                            ("dense_controls", 2 * 1 * 5), ("ppo_tuning", 12 * 1 * 6 * 3)])
  def test_committed_pilot_specs_load(name, n_jobs):
      assert len(load_pilot_spec(REPO / "pilots" / f"{name}.toml").jobs()) == n_jobs

  # test_launcher.py  (dry run, injected transport: no network)
  def test_pilot_flag_sets_the_pods_environment():
      env = _dry_run_pod_env(["--pilot", "pilots/learnability.toml"])
      assert env["SWEEP_PILOT"] == "pilots/learnability.toml" and env["SWEEP_STATE_DIR"] == "/workspace/pilot-learnability"
      assert "SWEEP_SMOKE" not in env

  def test_pilot_and_smoke_together_are_refused():
      assert _main(["--pilot", "pilots/learnability.toml", "--smoke", "--dry-run"]) != 0
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/sweep/test_arms.py tests/sweep/test_main.py tests/launch/test_launcher.py tests/sweep/test_pilot.py -q`. Expected: the new tests FAIL (`TypeError: arm_space() got an unexpected keyword argument 'tasks'`; exit code 0 instead of 7).
- [ ] **Step 3: Implement.**
  - **Gate.** In `_sweep`, when the run is neither smoke nor pilot: load the gate file; build the settings to compare (per family, the plan's `num_envs` and PPO config as a dict) once the plan is known, so the check sits in `_run_sweep` after `choose_plan` and `_plan_rungs`; call `check_gate` with the 11 sparse groups and the variant groups of `arms._TASK_VARIANTS`. A missing variant verdict is not a problem: the variant is left out of `allowed_variants`. Problems are logged one per line and the exit code is 7. The log line for a missing file names the variable and the command `uv run sweep-launch --pilot pilots/learnability.toml`.
  - **Pilot.** `_run_sweep` in pilot mode: calibrate or load the calibration as now, then `PilotScheduler(spec, state_dir=state, arm_id_of=...)`, `make_spec = pilot_run_spec`, the same `SweepLoop` (so the budget guard, the deadline, the hang guard and the ledger apply), then write the pilot report and, with `gate = true`, the gate record with the plan's settings. The sweep report is not written.
  - **Spec files,** all with the pilot set unless stated:

    | File | Groups | Methods | Seeds | Variants | `budget_steps` | `gate` |
    |---|---|---|---|---|---|---|
    | `learnability.toml` | the 11 sparse tasks, `maze[lanes=5]`, `maze_trap[trap_scale=0.5]`, `maze_trap[trap_scale=2.0]` | all | 0, 1 | default | 24215187 | true |
    | `r0_budget.toml` | the 11 sparse tasks | all | 0, 1 | default | 72645561 | false |
    | `acrobot_nan.toml` | `acrobot_swingup_sparse`, `acrobot_swingup_dense` | `uniform`, `ball` | 0, 1, 2 | default | 24215187 | false |
    | `baseline.toml` | `arm_sparse`, `cartpole_swingup_sparse`, `maze_coinflip`, `maze_infeasible`, `maze_narrow` | `uniform` | 0–4 | `default`; `no_action_cost` (`task_kw.action_cost = 0.0`); `adaptive_lr` (`ppo.kl_policy`); `both` | 72645561 | false |
    | `dead_tasks.toml` | `maze_trap`, `maze_trap_twin`, `maze_trap[trap_scale=0.5]`, `maze_trap[trap_scale=2.0]`, `maze[lanes=5]` | all | 0, 1 | default | 217936683 | true |
    | `dense_controls.toml` | `arm_dense`, `pendulum_dense` | `uniform` | 0–4 | default | 72645561 | false |
    | `ppo_tuning.toml` | the 7 dense tasks (`claw` and `acrobot_swingup_dense` included) and `pendulum_sparse`, `cartpole_swingup_sparse`, `ramp_deceptive`, `maze_narrow`, `arm_sparse` | `uniform` | 0, 1, 2 | `lr` 1e-3 and 3e-4, each with `kl_policy` `stop`, `adaptive_lr`, `off` | 24215187 | false |

    The budgets are the old sweep's rounds (8,071,729 × 3 and × 9) and three times the last. `learnability.toml`'s budget is a first value: investigation I6 sets it. A header comment in each file says which investigation of the spec's §10 it serves. `ppo_tuning.toml` uses `kl_policy`, which task 23 adds; `baseline.toml` uses `kl_policy` and `action_cost`, which tasks 23 and 24 add. Until then `load_pilot_spec` rejects them, so mark their two rows of `test_committed_pilot_specs_load` with `pytest.mark.xfail(strict=True, reason=...)`: `"needs task 23"` for `ppo_tuning`, `"needs tasks 23 and 24"` for `baseline`. Each mark is removed by the task that makes its row pass: `ppo_tuning`'s in task 23 (a strict xfail that passes fails the gate), `baseline`'s in task 24.
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS (2 xfail). Then the gate.
- [ ] **Step 5: Commit.** `feat(sweep): pilot mode of sweep-run; the sweep requires a current learnability gate`

---

### Task 12: Rank weighting: equal ties and a temperature that keeps the table in play

Spec §5.1.

**Files:**
- Modify: `src/resetsweep/scores/base.py:135-177`, and the `beta: float = 0.1` defaults in `scores/steps_to_reward.py:19`, `visit_count.py:39`, `controls.py:15, 56`, `slope.py:35`, `critic.py:83, 140`, `success_band.py:43`, `side_models.py:152, 241, 338`; the docstring of `methods/own_success.py:28-32`
- Test: `tests/scores/test_rank_probs.py` (new), `tests/scores/test_controls.py`, `tests/scores/test_success_band.py`

**Interfaces:**
- Produces: `scores.base.RANK_BETA_DEFAULT: Final = 1.0`, used as the default of every `beta` parameter. `BaseScore.probs` is unchanged in signature.

- [ ] **Step 1: Write the failing tests,** with a minimal `BaseScore` subclass `_Fixed(lp)` whose `values` returns `(lp, all trusted)`.
  ```python
  def test_tied_scores_get_equal_probability():
      p = _Fixed(torch.tensor([0.5, 0.9, 0.5, 0.2])).probs(torch.arange(4))
      assert p[0] == p[2] and p[1] > p[0] > p[3] and p.sum() == pytest.approx(1.0)
      assert p.tolist() == pytest.approx([0.4 / 2.05, 1 / 2.05, 0.4 / 2.05, 0.25 / 2.05])   # ranks 2.5, 1, 2.5, 4

  def test_all_equal_scores_give_a_uniform_draw():
      p = _Fixed(torch.zeros(1024)).probs(torch.arange(1024))
      assert torch.allclose(p, torch.full((1024,), 1 / 1024))

  def test_the_top_slot_cannot_take_the_table():
      p = _Fixed(torch.rand(1024, generator=torch.Generator().manual_seed(0))).probs(torch.arange(1024))
      assert p.max().item() == pytest.approx(0.1332, abs=1e-3)              # 1 / H(1024)
      assert torch.exp(-(p * p.log()).sum()).item() > 150                   # effective slots; about 182

  def test_sixteen_slots():
      assert _Fixed(torch.arange(16.0)).probs(torch.arange(16)).max().item() == pytest.approx(0.2958, abs=1e-3)

  def test_every_score_defaults_to_beta_one():
      for name in SCORES.names():
          assert inspect.signature(SCORES.get(name)).parameters["beta"].default == 1.0
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/scores/test_rank_probs.py -q`. Expected: FAIL (ties get different probabilities; the top slot takes 0.999).
- [ ] **Step 3: Implement.** Average ranks: sort descending, then give each run of equal values the mean of its positions (the same construction as `results/inference.py:108-119`; do not import across packages, a dozen lines here is cheaper than the dependency). Delete `test_tied_lp_ranks_follow_input_order` and any test that pins `rank^-10`; list them in the commit body (spec §5.1).
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `fix(scores): tied ranks share their probability; rank temperature 1.0`

---

### Task 13: Reset ledger: resets by source, episode success by source

Spec §6.

**Files:**
- Modify: `src/resetsweep/types.py`, `src/resetsweep/methods/base.py:33-52, 140-169`, `src/resetsweep/methods/uniform.py:23-31`, `point.py:39-47`, `visited.py:103-117`, `_slots.py:182-202`, `own_success.py:178-200`, `src/resetsweep/sim/env.py:60-100, 201-209`, `src/resetsweep/train.py` (`_build` `:579-616`, `_iteration_metrics` `:669-703`, `RunResult`, the summary), `src/resetsweep/sweep/scheduler.py:135`, `tests/conftest.py`, `tests/scores/conftest.py:8-33` (`MakeOutcomes` and `make_outcomes` move out), `tests/methods/conftest.py:24-47`
- Test: `tests/test_reset_ledger.py` (new), `tests/methods/test_base.py`, `tests/methods/test_visited.py`, `tests/test_train.py`

**Interfaces:**
- Produces:
  ```python
  # types.py
  class ResetLedger:
      TASK: ClassVar[int] = 0; POOL: ClassVar[int] = 1; FALLBACK: ClassVar[int] = 2
      def __init__(self, num_envs: int, device: str) -> None
      def note(self, env_ids: Tensor, source: Tensor | int) -> None   # one code per row, or one for all
      def fell_back(self, env_ids: Tensor) -> None    # these envs, noted POOL in this reset, were served from the task start (replaced pool_fell_back(n), task 13 review)
      def settle(self, outcomes: Outcomes) -> None    # full episodes only, by the source their env was started from
      def take(self) -> dict[str, float]              # this window, then zeroed; keys below
      def pool_success_share(self) -> float           # cumulative; NaN before any full pool episode
  # keys of take(): resets/task, resets/pool, resets/fallback, resets/task_share (task / (task + pool), NaN at 0),
  #   episodes/task_n, episodes/pool_n, episodes/task_success, episodes/pool_success (NaN at 0),
  #   resets/wasted_share (cumulative: 1 - pool_success_share)

  # methods/base.py
  MethodContext.resets: ResetLedger                   # required

  # sim/env.py
  VecEnv(..., ledger: ResetLedger | None = None)      # settle(outcomes) is called before method.reset

  # train.py
  RunResult.pool_success_share: float                 # NaN for a run with no full pool episode

  # tests/conftest.py (moved from tests/scores/conftest.py, review 1 feasibility 4)
  MakeOutcomes = Callable[..., Outcomes]
  @pytest.fixture
  def make_outcomes() -> MakeOutcomes
      # make_outcomes(rows, *, full=None): the existing form, rows of (ic_id, success, ret), unchanged for its callers;
      # make_outcomes(*, env_ids=None, ic_ids=None, success, full=None, ret=None): the keyword form this plan's tests
      # use (tasks 13, 18); lists of one length, defaults env_ids = arange(n), ic_ids = -1, full = True, ret = 0.0
  ```
  An episode counts as a task episode when it started from `TASK` or `FALLBACK`. The fixture moves to `tests/conftest.py` because `tests/test_reset_ledger.py` is outside `tests/scores/`, where pytest would not find it. Its callers under `tests/scores/` (`test_controls.py`, `test_visit_count.py` and the rest) use it by fixture name and need no change; drop the imports the move leaves unused in `tests/scores/conftest.py` (ruff reports them), and keep `make_stats` there.

- [ ] **Step 1: Write the failing tests.**
  ```python
  def test_ledger_counts_resets_by_source():
      led = ResetLedger(10, "cpu"); led.note(torch.arange(10), torch.tensor([0] * 6 + [1] * 4)); out = led.take()
      assert (out["resets/task"], out["resets/pool"], out["resets/fallback"], out["resets/task_share"]) == (6, 4, 0, 0.6)
      assert led.take()["resets/task"] == 0                                    # the window was emptied

  def test_ledger_counts_full_episodes_by_start_source(make_outcomes):
      led = ResetLedger(4, "cpu"); led.note(torch.arange(4), torch.tensor([1, 1, 0, 2]))
      led.settle(make_outcomes(env_ids=[0, 1, 2, 3], success=[True, False, True, False], full=[True, True, True, True]))
      out = led.take()
      assert (out["episodes/pool_n"], out["episodes/pool_success"], out["episodes/task_n"], out["episodes/task_success"]) == (2, 0.5, 2, 0.5)
      assert led.pool_success_share() == 0.5 and out["resets/wasted_share"] == 0.5

  def test_staggered_first_episodes_are_not_counted(make_outcomes):
      led = ResetLedger(2, "cpu"); led.note(torch.arange(2), 1)
      led.settle(make_outcomes(env_ids=[0, 1], success=[True, True], full=[False, False]))
      assert led.take()["episodes/pool_n"] == 0 and math.isnan(led.pool_success_share())

  def test_pool_fallback_moves_counts(): ...   # note 5 pool; fell_back(2 of those env ids) -> resets/pool 3, resets/fallback 2
  def test_pool_fell_back_more_than_the_pool_is_an_error(): ...   # an env not noted POOL in this reset fails the window
  # As built (task 13 review): pool_fell_back(n) became fell_back(env_ids); the tests are in tests/test_reset_ledger.py (test_only_the_fallen_back_envs_leave_the_pool, test_falling_back_an_env_*)

  def test_logged_task_share_matches_p_task(make_ctx):                         # AUDIT section 6, measurements
      ctx = make_ctx(p_task=0.2, num_envs=20_000)
      mix_task_start(ctx, torch.arange(20_000), _pool_draw(ctx))
      assert abs(ctx.resets.take()["resets/task_share"] - 0.2) < 0.01          # 3 sd of a binomial is 0.0085

  @pytest.mark.parametrize("p_task", [0.0, 1.0])
  def test_task_share_at_the_ends(make_ctx, p_task): ...                       # exactly 0.0 and 1.0

  def test_uniform_resets_are_task_resets_and_point_resets_are_pool_resets(make_ctx): ...
  def test_an_empty_pool_is_a_fallback_not_a_p_task_draw(make_ctx):            # visited below min_fill, an empty slot
      ...                                                                      # table, an inert own_success
      assert out["resets/fallback"] == n and out["resets/task"] == 0 and math.isnan(out["resets/task_share"])

  # tests/test_train.py
  def test_run_logs_resets_and_episodes_by_source():
      rec = _Recorder(); result = run(_spec(method="visited", method_kw={"p_task": 0.5}), rec)
      last = rec.last_iteration_row()
      assert {"resets/task", "resets/pool", "resets/fallback", "resets/task_share", "episodes/pool_n",
              "episodes/pool_success", "episodes/task_success", "resets/wasted_share"} <= last.keys()
      assert sum(r["episodes/pool_n"] for r in rec.iteration_rows()) > 0       # `visited` has pool measures now
      assert 0.0 <= result.pool_success_share <= 1.0

  def test_plain_ppo_has_task_episodes_and_no_pool_share():
      result = run(_spec(method="uniform"), _Recorder()); assert math.isnan(result.pool_success_share)

  def test_replacing_slots_does_not_reset_the_wasted_share(make_ctx, make_outcomes):
      # ball with a FixedScore: 8 successful pool episodes, then replace every slot, then 8 failed ones.
      ...
      assert ctx.resets.pool_success_share() == 0.5
  ```
  Write out the bodies marked `...` in the same style: each has its assertion in the comment beside it.
- [ ] **Step 2: Run.** `uv run pytest tests/test_reset_ledger.py tests/methods/test_base.py -q`. Expected: FAIL (`ImportError: ResetLedger`).
- [ ] **Step 3: Implement.** `mix_task_start` calls `ctx.resets.note(env_ids, where(to_task, TASK, POOL))`. The three pool-empty blocks (`visited.py:108-116`, `_slots.py:190-197`, `own_success.py:189-196`) note `FALLBACK`. `uniform` notes `TASK`, `point` notes `POOL`. `phased` needs nothing: its inner methods share the context. `train._build` makes one ledger and gives it to the context and to the training `VecEnv`, not to the evaluator's. `_iteration_metrics` merges `ledger.take()`. All counts stay on the device and are read once per iteration. Then regenerate the replay fixture of task 7, since `RunResult` gained a field: `uv run python tests/sweep/fixtures/make_replay_fixture.py`, and commit the three files with this task.
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `feat: log resets and episode success by start source; pool success share in the run result`

---

### Task 14: The slot table: `buffer_scored` replacement, staleness and interval

Spec §5.2.

**Files:**
- Modify: `src/resetsweep/methods/_slots.py:99-161, 204-208, 227-248, 263-286`, `src/resetsweep/methods/buffer_scored.py:70-102, 133-180`, `src/resetsweep/methods/visited_count.py` (constructor: `update_every` becomes `promote_every_episodes`), `src/resetsweep/methods/base.py` (gains `spread_ok`, moved from `_population.py:237-246`), `tests/methods/conftest.py:24-47` (`make_ctx` gains `seed`)
- Test: `tests/methods/test_buffer_scored.py`, `tests/methods/test_visited_count.py`

**Interfaces:**
- Produces:
  ```python
  # _slots.py
  PROMOTE_EVERY_EPISODES_DEFAULT: Final = 2.0
  class SlotBuffer(Visited):
      def __init__(self, ctx, *, capacity=..., min_fill=None, ic_capacity=..., promote_frac=...,
                   promote_every_episodes: float = PROMOTE_EVERY_EPISODES_DEFAULT) -> None
      def _eligible(self, size: int) -> Tensor        # (size,) bool: may be replaced now. Default: all True
      def _replace_priority(self, size: int) -> Tensor | None
          # (size,) float, lowest replaced first; None when the score is uninformative: then the eligible slots
          # are replaced in a random order (exploratory replacement, spec 5.2-5.3). Default: _probs(size)
  def vector_steps(ctx: MethodContext) -> int         # ctx.counter.train // ctx.num_envs
  # methods/base.py
  def spread_ok(lp: Tensor, trusted: Tensor, threshold: float) -> bool   # moved unchanged from PopulationMixin._spread_ok
  # tests/methods/conftest.py
  make_ctx(*, task=None, p_task=P_TASK_DEFAULT, num_envs=NUM_ENVS, score=None, seed: int = 0) -> MethodContext
      # seed goes to torch.Generator().manual_seed(seed) (conftest.py:33 hard-codes 0 today). Keyword-only with
      # default 0, so every existing caller, all of which pass keywords, keeps its generator.
  # diagnostics gain: slot_lifetime_episodes (mean life of replaced slots in units of task.max_steps; NaN before any)
  ```
  `update_every` is removed from `SlotBuffer`, `BufferScored` and `VisitedCount`. `BufferScored._eligible` is `_count >= min_count` (3 fresh outcomes since the slot was filled), whatever the score's trust (spec §5.2, review 1 worst case 2). `BufferScored._replace_priority` is the score part `P_S` when the score is informative (at least 2 trusted eligible slots and `spread_ok(lp, trusted, 0.1)`), else `None`.

- [ ] **Step 1: Write the failing tests,** with `FixedScore` and `make_ctx` from `tests/methods/conftest.py`, a small table (`ic_capacity=16`, `promote_frac=0.25`, so 4 slots per promotion) and `_advance(ctx, episodes)` calling `ctx.counter.add_train(int(episodes * task.max_steps) * ctx.num_envs)`. `_filled(make_ctx, seed=0)` builds the method on `make_ctx(seed=seed)` and fills the table; `_measure(m, slots, n)` feeds `n` fresh full outcomes to each slot through `reset`; `_trust(m, slots, lp)`, `_trust_all(m, lp)` and `_untrust_all(m)` set the `FixedScore`'s values and trust. Tests that need every slot eligible call `_measure(m, slots=range(16), n=3)` first.
  ```python
  def test_no_promotion_before_two_episode_lengths(make_ctx):
      m = _filled(make_ctx); v = m.ic_versions().clone(); _trust_all(m)
      _advance(m.ctx, 1.9); m.update(1, _stats(m)); assert torch.equal(m.ic_versions(), v)
      _advance(m.ctx, 0.2); m.update(2, _stats(m)); assert (m.ic_versions() != v).sum() == 4

  def test_only_slots_with_three_fresh_outcomes_are_replaced_lowest_score_first(make_ctx):
      m = _filled(make_ctx); _trust_all(m, lp=torch.zeros(16)); _trust(m, slots=[1, 3, 5, 7, 9, 11], lp=[0.9, 0.1, 0.8, 0.2, 0.7, 0.3])
      _measure(m, slots=[1, 3, 5, 7, 9, 11], n=3); _measure(m, slots=[0, 2], n=2); v = m.ic_versions().clone()
      _advance(m.ctx, 2.0); m.update(1, _stats(m))
      assert (m.ic_versions() != v).nonzero().flatten().tolist() == [3, 7, 9, 11]     # the 4 lowest of the 6 eligible

  def test_fewer_eligible_than_the_quota_replaces_fewer(make_ctx):
      m = _filled(make_ctx); _trust_all(m, lp=torch.arange(16.0)); _measure(m, slots=[4, 12], n=3); v = m.ic_versions().clone()
      _advance(m.ctx, 2.0); m.update(1, _stats(m))
      assert (m.ic_versions() != v).nonzero().flatten().tolist() == [4, 12]

  def test_an_untrusted_score_does_not_freeze_the_table(make_ctx):        # review 1 worst case 2: the inverse of the
      replaced = set()                                                    # plan's former test_no_trusted_slot_replaces_nothing
      for seed in range(8):
          m = _filled(make_ctx, seed=seed); _untrust_all(m); _measure(m, slots=range(16), n=3); v = m.ic_versions().clone()
          _advance(m.ctx, 2.0); m.update(1, _stats(m))
          changed = (m.ic_versions() != v).nonzero().flatten().tolist()
          assert len(changed) == 4                                        # ceil(0.25 * 16), the same count as an informative score
          replaced.add(tuple(changed))
      assert len(replaced) >= 2                                           # a random choice, not slots 0-3 every time

  def test_a_flat_score_replaces_at_random_too(make_ctx):
      firsts = set()
      for seed in range(8):
          m = _filled(make_ctx, seed=seed); _trust_all(m, lp=torch.zeros(16)); _measure(m, slots=range(16), n=3)
          v = m.ic_versions().clone(); _advance(m.ctx, 2.0); m.update(1, _stats(m))
          changed = (m.ic_versions() != v).nonzero().flatten().tolist(); assert len(changed) == 4; firsts.add(tuple(changed))
      assert len(firsts) >= 2

  def test_make_ctx_seed_gives_different_generators(make_ctx):            # review 1 weak test 4
      draws = {float(torch.rand(1, generator=make_ctx(seed=s).gen)) for s in range(4)}
      assert len(draws) == 4 and float(torch.rand(1, generator=make_ctx().gen)) == float(torch.rand(1, generator=make_ctx(seed=0).gen))

  def test_just_drawn_slots_are_not_the_ones_replaced(make_ctx):
      m = _filled(make_ctx); _trust_all(m, lp=torch.arange(16.0)); drawn = _draw_once(m)   # stamps the drawn slots
      v = m.ic_versions().clone(); _advance(m.ctx, 2.0); m.update(1, _stats(m))
      assert (m.ic_versions() != v).nonzero().flatten().tolist() == [0, 1, 2, 3]           # by score, whatever was drawn

  def test_a_new_slot_starts_with_no_staleness_weight(make_ctx):
      m = _filled(make_ctx); _trust_all(m); _advance(m.ctx, 2.0); m.update(1, _stats(m))
      new = (m.ic_versions() > 0).nonzero().flatten(); assert torch.all(m._stamp[new] == m._episodes)

  def test_a_replaced_slot_had_at_least_three_of_its_own_episodes(make_ctx):
      # 60 promotions on a fake episode stream; record each slot's fresh-outcome count at the moment it is replaced.
      counts = _run_and_record_counts_at_replacement(make_ctx, promotions=60)
      assert counts and min(counts) >= 3


  def test_slot_lifetime_is_reported_in_episodes(make_ctx): ...          # replaced after 2.0 episodes -> 2.0; NaN before

  # test_visited_count.py
  def test_visited_count_promotes_on_the_same_interval(make_ctx): ...    # nothing at 1.9 episodes, a promotion at 2.1
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/methods/test_buffer_scored.py tests/methods/test_visited_count.py -q`. Expected: the new tests FAIL (`TypeError: unexpected keyword 'promote_every_episodes'`).
- [ ] **Step 3: Implement.** In `_promote`, once the table is full: `eligible = _eligible(size)`; take a random permutation of the eligible slots (`ctx.gen`), then, when `_replace_priority` returns a tensor, stable-sort that permutation by it, so equal priorities are not broken by index; replace the first `min(_replace_max, eligible)`. The first fill is unchanged and immediate. `_on_promote` sets `_stamp[targets] = _episodes`. Add `seed` to `make_ctx`. Delete the tests that pin per-update promotion, replacement by draw probability; list them (spec §5.2).
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `fix(methods): buffer_scored replaces measured slots by score, on an interval of two episodes`

---

### Task 15: Population methods: one behaviour for a flat or untrusted score; plans on an episode interval

Spec §5.3.

**Files:**
- Modify: `src/resetsweep/methods/_population.py:46-49, 85-139, 162-169, 178-196, 216-246, 352-369`, `src/resetsweep/methods/proposal.py:74-138, 147-209`, `src/resetsweep/methods/walk.py:43-85`
- Test: `tests/methods/test_population_flat.py` (new), `tests/methods/test_proposal.py`, `tests/methods/test_walk.py`

**Interfaces:**
- Consumes: `vector_steps`, `spread_ok`, `make_ctx(seed=...)` (task 14).
- Produces:
  ```python
  PLAN_EVERY_EPISODES_DEFAULT: Final = 2.0
  EXPLORE_FRAC: Final = 0.1
  class PopulationMixin:
      def __init__(self, ctx, *, R, plan_every_episodes: float, tries, screen_seconds, spread_threshold: float) -> None
      def _informative(self) -> bool                        # >= 2 trusted slots and spread_ok(...) passes
      def _plan(self) -> tuple[Tensor, ProposeFn] | None    # the method's score plan (unchanged contract)
      def _explore(self, parents: Tensor) -> StartStates    # one child per parent at the widest setting; subclasses
  # ball, genetic, walk: `update_every` is replaced by `plan_every_episodes: float = 2.0`; walk gains `spread_threshold: float = 0.1`
  # diagnostics gain cumulative counts (W4 section 11, instrument 3; spec 5.3):
  #   plans_score; plans_explore = plans_explore_untrusted + plans_explore_flat;
  #   plans_skipped = plans_skipped_too_few_measured + plans_skipped_score_plan_empty
  # untrusted: fewer than 2 trusted slots; flat: the spread test failed; too_few_measured: fewer than 2 slots with
  # a fresh outcome when exploring; score_plan_empty: informative, but _plan() returned None
  ```

- [ ] **Step 1: Write the failing tests,** parametrized over `("ball", "genetic", "walk")`, with `FixedScore`, K = 20 slots, and helpers `_measure(m, slots)` (feeds one fresh full outcome for each slot through `reset`) and `_advance` as in task 14.
  ```python
  def test_flat_score_replaces_a_tenth_of_the_measured_slots(method, make_ctx):
      m = _make(method, make_ctx); m._score.lp[:] = 0.3; _measure(m, range(20)); _advance(m.ctx, 2.0)
      v = m._versions.slot.clone(); m.update(1, _stats(m))
      d = m.diagnostics()
      assert int((m._versions.slot != v).sum()) == 2 and (d["plans_explore"], d["plans_explore_flat"], d["plans_explore_untrusted"]) == (1, 1, 0)

  def test_untrusted_score_does_the_same(method, make_ctx):
      m = _make(method, make_ctx); m._score.trusted[:] = False; _measure(m, range(20)); _advance(m.ctx, 2.0)
      v = m._versions.slot.clone(); m.update(1, _stats(m))
      d = m.diagnostics()
      assert int((m._versions.slot != v).sum()) == 2 and (d["plans_explore"], d["plans_explore_untrusted"], d["plans_explore_flat"]) == (1, 1, 0)

  def test_only_measured_slots_are_replaced(method, make_ctx):
      m = _make(method, make_ctx); m._score.lp[:] = 0.3; _measure(m, range(10)); _advance(m.ctx, 2.0)
      v = m._versions.slot.clone(); m.update(1, _stats(m))
      changed = (m._versions.slot != v).nonzero().flatten().tolist(); assert len(changed) == 1 and changed[0] < 10

  def test_nothing_measured_skips_the_plan(method, make_ctx):
      m = _make(method, make_ctx); m._score.lp[:] = 0.3; _advance(m.ctx, 2.0); m.update(1, _stats(m))
      d = m.diagnostics()
      assert (d["plans_skipped"], d["plans_skipped_too_few_measured"], d["plans_skipped_score_plan_empty"], d["replaced_total"]) == (1, 1, 0, 0)

  def test_an_empty_score_plan_is_counted_with_its_reason(method, make_ctx, monkeypatch):   # review 1 coverage gap 2
      m = _make(method, make_ctx); m._score.lp[:] = torch.arange(20.0); _measure(m, range(20)); _advance(m.ctx, 2.0)
      monkeypatch.setattr(m, "_plan", lambda: None); m.update(1, _stats(m))
      d = m.diagnostics()
      assert (d["plans_score"], d["plans_skipped"], d["plans_skipped_score_plan_empty"], d["plans_explore"]) == (0, 1, 1, 0)

  def test_every_plan_interval_is_counted_once(method, make_ctx):
      m = _make(method, make_ctx); m._score.lp[:] = 0.3; _measure(m, range(20))
      for it in range(1, 6): _advance(m.ctx, 2.0); m.update(it, _stats(m))
      d = m.diagnostics(); assert d["plans_score"] + d["plans_explore"] + d["plans_skipped"] == 5

  def test_exploration_targets_are_not_chosen_by_slot_id(method, make_ctx):
      hit = set()
      for seed in range(40):
          m = _make(method, make_ctx, seed=seed); m._score.lp[:] = 0.3; _measure(m, range(20)); _advance(m.ctx, 2.0)
          v = m._versions.slot.clone(); m.update(1, _stats(m)); hit |= set((m._versions.slot != v).nonzero().flatten().tolist())
      assert len(hit) >= 15                                                   # 80 draws over 20 slots

  def test_informative_score_runs_the_score_plan(method, make_ctx):
      m = _make(method, make_ctx); m._score.lp[:] = torch.arange(20.0); _measure(m, range(20)); _advance(m.ctx, 2.0)
      v = m._versions.slot.clone(); m.update(1, _stats(m))
      changed = set((m._versions.slot != v).nonzero().flatten().tolist())
      assert changed == (set(range(4)) if method == "genetic" else set(range(16)))   # bottom 20%; bottom 80%
      assert m.diagnostics()["plans_score"] == 1

  def test_no_plan_before_two_episode_lengths_and_none_at_iteration_zero(method, make_ctx):
      m = _make(method, make_ctx); m._score.lp[:] = torch.arange(20.0); _measure(m, range(20))
      m.update(0, _stats(m)); _advance(m.ctx, 1.9); m.update(1, _stats(m))
      assert m.diagnostics()["replaced_total"] == 0

  def test_the_three_methods_replace_the_same_number_under_a_flat_score(make_ctx):
      assert len({_replaced_under_flat(name, make_ctx) for name in ("ball", "genetic", "walk")}) == 1
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/methods/test_population_flat.py -q`. Expected: FAIL (`ball` and `genetic` replace 0; `walk` replaces 16).
- [ ] **Step 3: Implement.** `update`: after `observe_rollout`, if `plan_every_episodes × max_steps` vector steps have passed since the last plan (the first plan waits one interval): when `_informative()`, run `_plan()` and count `plans_score` (or `plans_skipped_score_plan_empty` when it returns None); otherwise take the slots with `_n_outcomes > 0`, and if there are at least 2, draw `ceil(EXPLORE_FRAC × n)` of them as targets and as many parents from the rest, all with `ctx.gen`, write `_children(..., _explore)` and count `plans_explore_untrusted` or `plans_explore_flat` by the cause; else count `plans_skipped_too_few_measured`. The totals `plans_explore` and `plans_skipped` are the sums. `_n_outcomes` is reset in `_write`. `_explore`: `ball` proposes at `r_max`, `genetic` mutates at `sigma_max` taking the most novel candidate, `walk` walks. Children still go through `_children` (validity, retries, fallback). Delete the tests that pin "no replacement under a flat score" and `update_every`; list them (spec §5.3).
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `fix(methods): exploratory replacement when the score is flat or untrusted; plans every two episodes`

---

### Task 16: `own_success`: capture on success, refresh, and the `frontier` arm

Spec §5.4.

**Files:**
- Modify: `src/resetsweep/types.py:116-143`, `src/resetsweep/sim/env.py:142-153, 188-199, 227-234`, `src/resetsweep/methods/own_success.py` (docstring; `:100-158`; `:160-176`; `:202-220`; `:264-290`), `src/resetsweep/scores/steps_to_reward.py` (docstring: the tag is steps to success), `src/resetsweep/sweep/arms.py:148-165` (`_score_plans`; the `own_success` plans are at `:156-159`), the `Outcomes` builders in `tests/conftest.py` (`make_outcomes`, moved there by task 13) and `tests/methods/`
- Test: `tests/sim/test_env.py`, `tests/methods/test_own_success.py`, `tests/sweep/test_arms.py`

**Interfaces:**
- Produces:
  ```python
  # types.py
  Outcomes.first_success_step: Tensor     # the episode clock when success was first held; -1 when the episode did not succeed
  # own_success.py
  OwnSuccess(ctx, *, order="uniform", advance=0.8, retreat=0.15, window=10, max_trajectories=16,
             refresh_every_episodes: float = 2.0)
  OwnSuccess.n_trajectories: int          # property
  # arms.py: own_success has three rung-0 arms: (no score, uniform), (steps_to_reward, uniform), (no score, frontier)
  ```

- [ ] **Step 1: Write the failing tests.**
  ```python
  # test_env.py
  def test_first_success_step_is_the_step_success_was_first_held(...):   # with the file's scripted task fake
      assert out.first_success_step.tolist() == [7, -1]                  # env 0 held the goal from step 7; env 1 never

  # test_own_success.py
  def test_reward_without_success_is_not_captured(make_ctx):
      m = _make(make_ctx); _episode(m, env=0, reached_reward=True, success=False); assert m.n_trajectories == 0

  def test_success_is_captured_up_to_the_first_success(make_ctx):
      m = _make(make_ctx); _episode(m, env=0, offers_at=[8, 16, 24, 32, 40], success=True, first_success_step=30)
      assert m.n_trajectories == 1 and m.diagnostics()["buffer_size"] == 3            # the offers at 8, 16, 24
      assert m._steps[m._stored].tolist() == [22, 14, 6]                               # steps to success

  def test_a_task_paid_from_the_first_step_still_stores_a_trajectory(make_ctx):
      m = _make(make_ctx); _episode(m, env=0, offers_at=[8, 16, 24], reached_reward=True, first_reward_step=1,
                                    success=True, first_success_step=24)
      assert m.diagnostics()["buffer_size"] == 3                                       # was 1 state: W4 section 4

  def test_a_full_table_takes_a_new_success_in_place_of_the_oldest(make_ctx):
      m = _full(make_ctx, max_trajectories=2); v = m._versions.slot.clone(); first = m._slots_of(0)
      _advance(m.ctx, 2.0); _episode(m, env=3, success=True, first_success_step=20, offers_at=[8, 16])
      assert m.n_trajectories == 2 and torch.all(m._versions.slot[first] == v[first] + 1)

  def test_at_most_one_refresh_per_interval(make_ctx):
      m = _full(make_ctx, max_trajectories=2); _advance(m.ctx, 2.0); v = m._versions.slot.clone()
      for env in (3, 4): _episode(m, env=env, success=True, first_success_step=20, offers_at=[8, 16])
      assert int((m._versions.slot != v).any(dim=0)) and len({int(x) for x in (m._versions.slot - v).unique()}) <= 2
      assert _n_trajectories_replaced(m, v) == 1

  def test_outcomes_of_a_replaced_trajectory_are_dropped(make_ctx): ...   # an episode started from a replaced slot
                                                                          # does not reach the score: recorded ic id is -1
  def test_an_episode_from_a_stored_state_is_not_captured(make_ctx): ...  # unchanged rule, kept under the new condition

  # test_arms.py
  def test_own_success_runs_uniform_steps_to_reward_and_frontier_at_rung0():
      arms = [a for a in arm_space("rung0") if a.task == "maze" and a.method == "own_success"]
      assert sorted((a.score, dict(a.method_kw)["order"]) for a in arms) == [(None, "frontier"), (None, "uniform"), ("steps_to_reward", "uniform")]
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/sim/test_env.py tests/methods/test_own_success.py tests/sweep/test_arms.py -q`. Expected: FAIL (`TypeError: Outcomes missing first_success_step`).
- [ ] **Step 3: Implement.** `VecEnv` records `ep_step` in `_first_success` when `_success` first becomes true and resets it with the episode. Capture keys on `outcomes.success & (first_success_step >= 0) & ~started_from_table`, and `_store(env, first_success_step)`. `offer_visited` keeps writing after the table is full, since a refresh needs the episode's states. Refresh: when full, and `refresh_every_episodes × max_steps` vector steps have passed since the last refresh, the next captured success overwrites the oldest trajectory: its slots are cleared, their versions bumped, `score.forget` called, and its frontier and window reset. Update the arm counts that existing tests pin (`tests/sweep/test_arms.py`, `tests/sweep/test_ladder.py`) and list those tests in the commit body (spec §5.4).
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `fix(methods): own_success captures successes, refreshes its table and runs frontier`

---

### Task 17: `phased`: a switch on stored successes

Spec §5.5.

**Files:**
- Modify: `src/resetsweep/methods/phased.py:1-34, 66-117, 140-157, 193-199`
- Test: `tests/methods/test_phased.py`

**Interfaces:**
- Consumes: `OwnSuccess.n_trajectories` (task 16); `vector_steps` (task 14).
- Produces: `Phased(ctx, *, count="neighbour", radius=0.5, order="frontier", min_trajectories: int = 4, min_explore_episodes: float = 2.0)`. Diagnostics: `phase`, `switch_step` (NaN before), `trajectories_stored`. `first_reward_step` leaves the diagnostics.

- [ ] **Step 1: Write the failing tests.**
  ```python
  def test_reward_without_success_does_not_switch(make_ctx):
      m = _make(make_ctx); _advance(m.ctx, 3.0); _episodes(m, n=8, reached_reward=True, success=False)
      assert m.phase == 0

  def test_four_successes_at_once_do_not_switch_before_two_episode_lengths(make_ctx):
      m = _make(make_ctx); _episodes(m, n=4, success=True); assert m.phase == 0
      _advance(m.ctx, 2.0); _episodes(m, n=1, success=False); assert m.phase == 1
      assert m.diagnostics()["switch_step"] == float(m.ctx.counter.total)

  def test_three_successes_never_switch(make_ctx):
      m = _make(make_ctx); _advance(m.ctx, 5.0); _episodes(m, n=3, success=True); _advance(m.ctx, 5.0); _episodes(m, n=5, success=False)
      d = m.diagnostics(); assert m.phase == 0 and math.isnan(d["switch_step"]) and d["trajectories_stored"] == 3

  def test_the_exploit_table_is_not_empty_at_the_switch(make_ctx):
      m = _switched(make_ctx); assert m.ic_states().n == table_capacity(m.ctx.task) and m.diagnostics()["trajectories_stored"] >= 4

  def test_min_trajectories_must_fit_the_table(make_ctx):
      with pytest.raises(ValueError): _make(make_ctx, min_trajectories=17)
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/methods/test_phased.py -q`. Expected: FAIL (the first reward switches).
- [ ] **Step 3: Implement.** In `reset`, in phase 0, call `self._exploit.capture(env_ids, outcomes)` first, then switch when `self._exploit.n_trajectories >= min_trajectories` and `vector_steps(ctx) >= min_explore_episodes × max_steps`. The rest of the phase handling is unchanged. Delete the tests of the first-reward switch; list them (spec §5.5).
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `fix(methods): phased switches on four stored successes, not on the first reward`

---

### Task 18: Side models: lasting trust, standardised features, logged loss

Spec §5.6.

**Files:**
- Modify: `src/resetsweep/scores/side_models.py:1-14`, the `_SideModel` base (`:48-90`), `:171-217`, `:272-296`, `StepDistance.observe_transitions` (`:379-401`), `src/resetsweep/methods/visited_count.py:153-161` (diagnostics)
- Test: `tests/scores/test_side_models.py`, `tests/methods/test_visited_count.py`

**Interfaces:**
- Consumes: `ppo.normalizer.RunningNorm` (`update`, `normalize`).
- Produces: `_SideModel._rollout_features(stats)` returns standardised features; `extra_metrics()` gains `loss` (the last training step's loss, NaN before the first step) for `SuccessClassifier`, `RND` and `StepDistance` (W4 §11, instrument 6); `visited_count` with `count="embedding"` reports it as the diagnostic `side/loss`, next to `side/wall_ms_per_update`. No signature changes.

- [ ] **Step 1: Write the failing tests.**
  ```python
  def test_classifier_trust_survives_forgetting_every_ic(make_outcomes):
      s = _classifier(capacity=8); s.record(make_outcomes(ic_ids=[0], success=[True])); s.observe_rollout(_stats(8))
      s.forget(torch.arange(8)); assert bool(s.values(torch.arange(8))[1].all())

  def test_classifier_is_untrusted_before_any_success(make_outcomes):
      s = _classifier(capacity=8); s.record(make_outcomes(ic_ids=[0], success=[False])); s.observe_rollout(_stats(8))
      assert not bool(s.values(torch.arange(8))[1].any())

  @pytest.mark.parametrize("make", [_classifier, _rnd])
  def test_side_models_see_standardised_features(make):
      s = make(capacity=64); seen = []
      feats = 1000.0 + 500.0 * torch.randn(64, 5, generator=torch.Generator().manual_seed(0))
      for _ in range(3): s.observe_rollout(_stats(64, features=feats))
      _spy_first_layer(s, seen); s.observe_rollout(_stats(64, features=feats))
      x = seen[-1]; assert x.mean().abs() < 0.1 and 0.8 < x.std() < 1.2

  def test_rnd_loss_is_logged_and_falls_on_fixed_features():
      s = _rnd(capacity=64); losses = []
      for _ in range(5): s.observe_rollout(_stats(64, features=FEATS)); losses.append(s.extra_metrics()["loss"])
      assert all(math.isfinite(x) for x in losses) and losses[-1] < losses[0]

  def test_classifier_loss_is_logged(make_outcomes): ...   # NaN before any training; finite after one observe_rollout
                                                           # with recorded outcomes

  def test_step_distance_loss_is_logged_and_falls_on_fixed_pairs():      # review 1 coverage gap 1
      torch.manual_seed(0)       # the encoder's init and the push-apart randperm (side_models.py:394) use torch's global RNG
      m = SCORES.construct("step_distance", capacity=8, device="cpu"); losses = []
      assert math.isnan(m.extra_metrics()["loss"])
      a = torch.randn(64, 5, generator=torch.Generator().manual_seed(0)); b = a + 0.01
      for _ in range(5): m.observe_transitions(a, b); losses.append(m.extra_metrics()["loss"])
      assert all(math.isfinite(x) for x in losses) and losses[-1] < losses[0]

  # test_visited_count.py
  def test_embedding_rule_reports_the_step_distance_loss(make_ctx):
      m, _ = _build(make_ctx, capacity=32, num_envs=4, count="embedding")   # the file's builder (test_visited_count.py:35)
      assert math.isnan(m.diagnostics()["side/loss"])
      _train_step_model_once(m)              # offer two consecutive visited states per env with the file's _offer, then update
      assert math.isfinite(m.diagnostics()["side/loss"])
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/scores/test_side_models.py -q`. Expected: the new tests FAIL (trust lapses; the mean is about 1000).
- [ ] **Step 3: Implement.** The base keeps one `RunningNorm` of the feature width, updates it with each rollout's features and returns `normalize(features)`. The classifier sets a boolean in `record` when any recorded outcome succeeded and never clears it; `values` reads it instead of the table (`:214`). `extra_metrics` reports the last step's loss, read once per update after the timer's sync (`_stop_timer`, `side_models.py:88-91`), so it adds no host sync.
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `fix(scores): classifier trust that lasts; standardised side-model features; side-model loss logged`

---

### Task 19: The contact check off the per-offer path

Spec §5.7.

**Files:**
- Modify: `src/resetsweep/tasks/base.py:100-109`, `src/resetsweep/methods/visited.py:83-126`, `src/resetsweep/methods/_slots.py:263-286`
- Test: `tests/tasks/test_canonicalize.py`, `tests/methods/test_visited.py`, `tests/methods/test_buffer_scored.py`, `tests/tasks/test_arm.py`

**Interfaces:**
- Consumes: `ResetLedger.fell_back` (task 13; it replaced `pool_fell_back(n)`).
- Produces:
  ```python
  # tasks/base.py
  def cheap_valid(task: Task, states: StartStates) -> Tensor      # finite and inside task.start_box; no simulator
  def prepare_candidates(task: Task, states: StartStates, *, full: bool = True) -> tuple[StartStates, Tensor]
      # full=False uses cheap_valid in place of task.is_valid
  # visited.py
  DRAW_TRIES: Final = 8
  # diagnostics of visited and the slot methods gain: draw_fallback_total / promote_rejected_total
  ```

- [ ] **Step 1: Write the failing tests,** with `CountingTask`: a wrapper around the `pendulum` fixture that counts `is_valid` calls and rejects the states a predicate names.
  ```python
  def test_offers_never_run_the_full_check(make_ctx):
      task = CountingTask(reject=lambda s: torch.zeros(s.n, dtype=torch.bool)); m = _visited(make_ctx, task)
      for _ in range(10): _offer(m)
      assert task.is_valid_calls == 0 and m.diagnostics()["buffer_size"] > 0

  def test_offers_still_drop_states_outside_the_start_box(make_ctx): ...   # an out-of-box row is not stored

  def test_a_drawn_state_that_fails_the_full_check_is_never_returned(make_ctx):
      task = CountingTask(reject=_first_half_of_the_ring); m = _visited(make_ctx, task, p_task=0.0); _fill(m)
      states, _ = m.reset(torch.arange(64), None)
      assert bool(task.really_valid(states).all()) and task.is_valid_calls <= DRAW_TRIES

  def test_draws_that_keep_failing_fall_back_to_the_task_start(make_ctx):
      task = CountingTask(reject=lambda s: torch.ones(s.n, dtype=torch.bool), accept_task_starts=True)
      m = _visited(make_ctx, task, p_task=0.0); _fill(m); m.reset(torch.arange(8), None)
      out = m.ctx.resets.take(); assert (out["resets/fallback"], out["resets/pool"]) == (8, 0)
      assert m.diagnostics()["draw_fallback_total"] == 8 and task.is_valid_calls == DRAW_TRIES

  def test_promotion_checks_candidates_and_keeps_rejected_ones_out(make_ctx):
      task = CountingTask(reject=_first_half_of_the_ring); m = _buffer_scored(make_ctx, task); _fill(m)
      before = task.is_valid_calls; _first_promotion(m)
      assert task.is_valid_calls - before <= DRAW_TRIES and bool(task.really_valid(m.ic_states().index(_filled_slots(m))).all())

  # test_arm.py
  def test_arm_offers_do_not_build_the_cpu_contact_sim(make_ctx):
      task = TASKS.construct("arm_sparse"); m = _visited(make_ctx, task)
      for _ in range(5): _offer(m, states=task.sample_start(8, torch.Generator().manual_seed(0)))
      assert task._contacts._sim is None                                    # was built on the first offer
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/methods/test_visited.py tests/methods/test_buffer_scored.py tests/tasks/test_arm.py -q`. Expected: the new tests FAIL (`is_valid_calls == 10`).
- [ ] **Step 3: Implement.** `Visited._write` calls `prepare_candidates(..., full=False)`. `Visited._draw(k, size)`: draw `k` rows, run `task.is_valid` on them, redraw the rejected rows, at most `DRAW_TRIES` rounds; fill what is left from `task.sample_start`, call `ctx.resets.fell_back(env_ids)` on the env ids filled that way and count them. `SlotBuffer._promote`: draw the candidates, check them, redraw the rejected ones up to `DRAW_TRIES` rounds, and replace only the targets that got a valid candidate. `OwnSuccess._store` keeps its full check (`own_success.py:273`): it runs once per captured trajectory.
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `perf(methods): validate starts where they are used, not every visited state offered`

---

### Task 20: Inertness tests; draw concentration in place of sampling entropy

Spec §5.8 (inertness), §6 (entropy, never-succeeded share).

**Files:**
- Modify: `src/resetsweep/methods/base.py:55-66, 124-130` (the diagnostics contract), `_population.py:178-196` (also `trusted_share`), `_slots.py:227-248`, `buffer_scored.py:126-131`, `own_success.py:236-262`, `visited.py:137-153`, `visited_count.py:153-161`, `src/resetsweep/train.py:690-692, 801, 815`
- Test: `tests/methods/test_inertness.py` (new), `tests/methods/test_pool_share_convention.py`, `tests/methods/test_base.py`, `tests/test_train.py`

**Interfaces:**
- Produces:
  ```python
  # methods/base.py
  def draw_concentration(probs: Tensor) -> dict[str, float]
      # {"effective_pool_share": exp(entropy of probs) / probs.numel(), "max_draw_prob": probs.max()}
  ```
  Every method's `diagnostics()` must return `buffer_size`. `sampling_entropy` and `never_succeeded_share` are removed from every method and from the logs (`ic/sampling_entropy`, `ic/never_succeeded_share`). `buffer_scored`, `visited_count` and `own_success` add `draw_concentration(...)` of their draw over the pool, and `trusted_share` when they have a score. `ball`, `genetic` and `walk` add `trusted_share` (trusted slots / K) but no concentration, since their draw is uniform over the population (W4 §11, instrument 2; review 1 coverage gap 3).

- [ ] **Step 1: Write the failing tests.**
  ```python
  # test_inertness.py
  def test_buffer_scored_draws_follow_an_informative_score(make_ctx):
      m = _filled_buffer(make_ctx); _trust_all(m, lp=torch.arange(16.0)); p = m.slot_probs()
      assert int(p.argmax()) == 15 and p.max() / p.min() > 2
      _trust_all(m, lp=torch.zeros(16)); q = m.slot_probs(); assert q.max() / q.min() < 1.5      # flat: near uniform

  def test_buffer_scored_two_scores_give_two_distributions(make_ctx):
      m = _filled_buffer(make_ctx); _trust_all(m, lp=torch.arange(16.0)); a = m.slot_probs().clone()
      _trust_all(m, lp=torch.arange(16.0).flip(0)); assert not torch.allclose(a, m.slot_probs())

  @pytest.mark.parametrize("method", ["ball", "genetic", "walk"])
  def test_population_replaces_the_low_scores_and_two_scores_replace_different_slots(method, make_ctx):
      up, down = _replaced(method, make_ctx, lp=torch.arange(20.0)), _replaced(method, make_ctx, lp=torch.arange(20.0).flip(0))
      assert up and down and up != down and max(up) < min(down)

  def test_own_success_with_steps_to_reward_prefers_states_near_the_success(make_ctx):
      m = _own_success_with_one_trajectory(make_ctx, steps_to_success=[30, 20, 10]); w = m._weights(m._candidates())
      assert w[2] > w[1] > w[0] and w[2] < 0.9                             # ordered, and not collapsed onto one state

  def test_visited_count_draws_less_from_visited_slots(make_ctx): ...      # counts [0, 9, 99] -> probabilities decreasing

  # test_base.py
  @pytest.mark.parametrize("method", ["ball", "genetic", "walk"])
  def test_population_methods_report_trusted_share(method, make_ctx):      # review 1 coverage gap 3
      m = _build_population(method, make_ctx, k=20); m._score.trusted[:] = False; m._score.trusted[:5] = True
      assert m.diagnostics()["trusted_share"] == 0.25
      m._score.trusted[:] = False; assert m.diagnostics()["trusted_share"] == 0.0

  def test_draw_concentration():
      assert draw_concentration(torch.full((8,), 1 / 8)) == {"effective_pool_share": pytest.approx(1.0), "max_draw_prob": pytest.approx(0.125)}
      d = draw_concentration(torch.tensor([0.5, 0.25, 0.25, 0.0])); assert d["effective_pool_share"] == pytest.approx(2.828427 / 4, abs=1e-5)

  @pytest.mark.parametrize("name", METHODS.names())
  def test_no_method_reports_the_removed_keys(name, make_ctx):
      d = _build_any(name, make_ctx).diagnostics()
      assert "buffer_size" in d and not {"sampling_entropy", "never_succeeded_share"} & d.keys()

  # test_train.py
  def test_logs_have_concentration_only_where_the_draw_is_not_uniform():
      keys = _logged_keys(_spec(method="buffer_scored", score="random"))
      assert {"method/effective_pool_share", "method/max_draw_prob", "method/trusted_share"} <= keys
      assert not {"ic/sampling_entropy", "ic/never_succeeded_share"} & keys
      ball = _logged_keys(_spec(method="ball", score="random"))
      assert "method/effective_pool_share" not in ball and "method/trusted_share" in ball
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/methods/test_inertness.py tests/methods/test_base.py -q`. Expected: the contract tests FAIL (`sampling_entropy` is still reported). If an inertness test fails, that is a real inert pairing: fix the method, not the test, and say so in the commit.
- [ ] **Step 3: Implement.** Remove the two keys and the `_ever` bookkeeping that only fed them (`_population.py:122, 357, 361-369`; `_slots.py:168, 283, 288-292`; keep `_ever` in `buffer_scored`, whose rehearsal rule reads it at `:137-141`, and in `own_success` only if something still reads it). `train.py` stops popping them and stops building `RunResult` from them. Delete the tests of the two removed keys, including the entropy convention tests; list them (spec §6).
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `feat(methods)!: inertness tests; draw concentration replaces sampling entropy and never-succeeded share`

---

### Task 21: Training time apart from eval time

Spec §6.

**Files:**
- Modify: `src/resetsweep/train.py:709-712, 736-748, 763, 802-811, 816-844`, `src/resetsweep/sweep/scheduler.py:135`, `tests/conftest.py`
- Test: `tests/test_train.py`

**Interfaces:**
- Produces: `run(spec: RunSpec, sink: MetricsSink, *, clock: Callable[[], float] = time.perf_counter) -> RunResult`; `RunResult.train_wall_s: float`, `RunResult.eval_wall_s: float`; logged `perf/train_wall_s` and `perf/eval_wall_s` (cumulative). `perf/wall_s` and `RunResult.wall_s` keep their meaning: everything since the start of `run`.

- [ ] **Step 1: Write the failing test.** A fake clock `c` with a settable `t`; `monkeypatch` `Evaluator.run` to add 10.0 to `c.t` and return zeros, and wrap `train.ppo_update` to add 1.0.
  ```python
  def test_training_wall_time_excludes_every_eval(monkeypatch):
      result, rec, c = _run_with_fake_clock(monkeypatch)
      n_evals, n_iters = rec.count("eval/success"), rec.count("ppo/value_loss")
      assert result.eval_wall_s == 10.0 * n_evals and result.train_wall_s == 1.0 * n_iters
      assert result.wall_s == result.train_wall_s + result.eval_wall_s
      first_eval_row = next(r for r in rec.iteration_rows() if "eval/success" in r)
      assert first_eval_row["perf/train_wall_s"] == 1.0 * (rec.iteration_rows().index(first_eval_row) + 1)
      assert first_eval_row["perf/eval_wall_s"] == 10.0            # the step-0 eval; this row's own eval comes after
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/test_train.py -q -k wall`. Expected: FAIL (`TypeError: run() got an unexpected keyword argument 'clock'`).
- [ ] **Step 3: Implement.** Time each `evaluate()` call and each iteration (rollout to PPO update) with `clock`; the build and the logging belong to neither sum, so with a real clock `wall_s` is a little more than the two together (say so in the docstring). Then regenerate the replay fixture of task 7, since `RunResult` gained a field: `uv run python tests/sweep/fixtures/make_replay_fixture.py`, and commit the three files with this task.
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `feat(train): report training and eval wall time separately`

---

### Task 22: NaN guard: halt with a diagnosis

Spec §7.

**Files:**
- Modify: `src/resetsweep/train.py` (the loop `:757-812`), `src/resetsweep/ppo/update.py:140-170`
- Test: `tests/test_train.py`, `tests/ppo/test_update.py`

**Interfaces:**
- Consumes: `NonFiniteError(diagnosis)` as task 3 defines it; its constructor and message do not change here, and the pool already records it as `non_finite` with `str(e)` as the error (task 3).
- Produces:
  ```python
  # diagnosis keys: what ("obs" | "reward" | "value" | "policy_loss" | "value_loss" | "parameters"), iteration, env_steps,
  #   max_abs_obs, obs_dim (the dimension holding it), max_abs_qvel, last_value_loss, last_approx_kl, last_entropy, max_log_std
  # logged every iteration: env/max_abs_obs, env/max_abs_qvel
  ```

- [ ] **Step 1: Write the failing tests.**
  ```python
  def test_non_finite_observation_halts_the_run_with_a_diagnosis(monkeypatch):
      _poison(monkeypatch, "raw_obs", at_iteration=2, dim=1)              # wraps collect_rollout; NaN in obs dim 1
      with pytest.raises(NonFiniteError) as e: run(_spec(), _Recorder())
      d = e.value.diagnosis
      assert (d["what"], d["iteration"], d["obs_dim"]) == ("obs", 2, 1) and d["env_steps"] > 0
      assert {"max_abs_obs", "max_abs_qvel", "last_value_loss", "last_approx_kl", "last_entropy", "max_log_std"} <= d.keys()
      assert str(e.value).startswith("non-finite obs at iteration 2 (env step ")

  def test_non_finite_reward_is_named(monkeypatch): ...                   # what == "reward"

  def test_update_refuses_to_step_on_a_non_finite_loss():
      model, opt, batch = _tiny(); batch = replace(batch, returns=torch.full_like(batch.returns, float("inf")))
      before = [p.clone() for p in model.parameters()]
      with pytest.raises(NonFiniteError) as e: ppo_update(model, opt, batch, CFG)
      assert e.value.diagnosis["what"] == "value_loss"
      assert all(torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))   # no step was taken

  def test_a_clean_run_logs_the_largest_observation_and_speed():
      rows = _iteration_rows(_spec()); assert all(math.isfinite(r["env/max_abs_obs"]) and math.isfinite(r["env/max_abs_qvel"]) for r in rows)
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/test_train.py tests/ppo/test_update.py -q -k "finite or largest"`. Expected: FAIL (torch's own `ValueError: Expected parameter loc`, or no error at all).
- [ ] **Step 3: Implement.** After each rollout, one check of `raw_obs`, `rewards` and `values` (three `isfinite().all()` reads, joined into one host sync), before `method.update`. In `ppo_update`, check the loss before `opt.step()`; this adds no sync beyond the KL read that is already there per minibatch (`ppo/update.py:151`). After the update, check the parameters. `max_abs_qvel` is read from the training env's simulator once per iteration. The run does not catch the error: it propagates to the pool, as every exception does (`train.py:710-711`).
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `feat(train): halt on the first non-finite value with a diagnosis`

---

### Task 23: Optimizer steps per arm; a configurable KL policy

Spec §7.

**Files:**
- Modify: `src/resetsweep/ppo/update.py:12-73, 107-185`, `src/resetsweep/train.py` (loop, `RunResult`, summary), `src/resetsweep/sweep/scheduler.py:135`, `src/resetsweep/sweep/report.py` (arm rows, group flag, markdown), `tests/conftest.py`, `tests/sweep/test_pilot.py` (remove the `ppo_tuning` xfail mark of task 11)
- Test: `tests/ppo/test_update.py`, `tests/test_train.py`, `tests/sweep/test_report.py`, `tests/sweep/test_pilot.py`

**Interfaces:**
- Produces:
  ```python
  KLPolicy = Literal["stop", "adaptive_lr", "off"]
  class PPOConfig:   # new fields
      kl_policy: KLPolicy = "stop"
      lr_min: float = 1e-5
      lr_max: float = 1e-2
      lr_factor: float = 1.5
  # ppo_update returns, besides the current keys: "n_minibatches_planned", "lr" (the optimizer's lr after the update)
  RunResult.optimizer_steps: int
  RunResult.optimizer_steps_planned: int
  OPTIMIZER_STEP_IMBALANCE: Final = 1.5        # report.py
  # report arm rows gain optimizer_step_share (mean over ok seeds of steps / planned); groups gain optimizer_step_imbalance: bool
  ```
  `stop` is today's rule and stays the default, so nothing changes until the investigation decides. `stop` and `adaptive_lr` need `target_kl`; `off` ignores it.

- [ ] **Step 1: Read the reference.** The adaptive schedule is rsl_rl's. Read the section the `PPOConfig` docstring already cites (`ppo/update.py:21-27`: massively-parallel-rl `references/large-batch-on-policy.md`, section 3, "rsl_rl's adaptive KL") and write its thresholds and factor, with the file and line, into the new docstring. The tests below assume: after a minibatch, KL above `2 × target_kl` divides the learning rate by `lr_factor`, KL below `0.5 × target_kl` multiplies it, both clamped to `[lr_min, lr_max]`. If the reference says otherwise, stop and report before writing code.
- [ ] **Step 2: Write the failing tests.**
  ```python
  def test_off_takes_every_planned_step():
      stats = ppo_update(*_tiny(), replace(CFG, kl_policy="off", lr=1.0))          # a huge lr: KL far above target
      assert stats["kl_stopped"] == 0.0 and stats["n_minibatches"] == stats["n_minibatches_planned"] == CFG.epochs * N_MB

  def test_stop_is_unchanged():
      stats = ppo_update(*_tiny(), replace(CFG, lr=1.0)); assert stats["kl_stopped"] == 1.0 and stats["n_minibatches"] < stats["n_minibatches_planned"]

  def test_adaptive_lr_lowers_the_rate_and_does_not_stop():
      model, opt, batch = _tiny(); cfg = replace(CFG, kl_policy="adaptive_lr", lr=1e-2)
      stats = ppo_update(model, opt, batch, cfg)
      assert stats["kl_stopped"] == 0.0 and stats["n_minibatches"] == stats["n_minibatches_planned"]
      assert cfg.lr_min <= stats["lr"] < 1e-2 and opt.param_groups[0]["lr"] == stats["lr"]

  def test_adaptive_lr_raises_the_rate_when_the_policy_barely_moves():
      model, opt, batch = _tiny(); cfg = replace(CFG, kl_policy="adaptive_lr", lr=1e-7, lr_min=1e-8)
      assert 1e-7 < ppo_update(model, opt, batch, cfg)["lr"] <= cfg.lr_max

  def test_the_rate_stays_inside_its_bounds(): ...                                 # lr_max == lr: never above it

  @pytest.mark.parametrize("bad", [dict(kl_policy="stop", target_kl=None), dict(kl_policy="adaptive_lr", target_kl=None),
                                   dict(lr_min=1e-2, lr_max=1e-3), dict(lr_factor=1.0), dict(kl_policy="nope")])
  def test_config_rejects(bad):
      with pytest.raises(ValueError): replace(CFG, **bad)

  # test_train.py
  def test_result_counts_optimizer_steps():
      rec = _Recorder(); result = run(_spec(), rec)
      assert result.optimizer_steps == sum(int(r["ppo/n_minibatches"]) for r in rec.iteration_rows())
      assert result.optimizer_steps_planned == len(rec.iteration_rows()) * SPEC_EPOCHS * SPEC_MINIBATCHES
      assert 0 < result.optimizer_steps <= result.optimizer_steps_planned

  def test_kl_policy_is_part_of_the_arm_id():
      assert _spec().arm_id() != _spec(ppo=replace(_spec().ppo, kl_policy="off")).arm_id()

  # test_report.py
  def test_report_shows_optimizer_step_share_and_flags_imbalance():
      r = build_report(_source(complete=["pendulum_sparse"], step_share={"ball": 0.9, "walk": 0.5, "uniform": 0.6, "point": 0.6}))
      g = r["groups"][0]; assert g["optimizer_step_imbalance"] is True                # 0.9 / 0.5 = 1.8
      assert {a["method"]: a["optimizer_step_share"] for a in g["arms"]}["ball"] == pytest.approx(0.9)
      ok = build_report(_source(complete=["pendulum_sparse"], step_share={"ball": 0.9, "walk": 0.7, "uniform": 0.7, "point": 0.7}))
      assert ok["groups"][0]["optimizer_step_imbalance"] is False                     # 1.29
  ```
- [ ] **Step 3: Run.** `uv run pytest tests/ppo/test_update.py tests/test_train.py tests/sweep/test_report.py -q`. Expected: the new tests FAIL (`unexpected keyword argument 'kl_policy'`).
- [ ] **Step 4: Implement.** `adaptive_lr` writes the new rate into every `opt.param_groups` entry; the rate carries over to the next update because the optimizer is the run's. The imbalance flag compares the highest and lowest `optimizer_step_share` among the group's live arms. Then regenerate the replay fixture of task 7, since `RunResult` gained a field: `uv run python tests/sweep/fixtures/make_replay_fixture.py`, and commit the three files with this task.
- [ ] **Step 5: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS, with 1 xfail left (`baseline`, which needs task 24); `test_committed_pilot_specs_load[ppo_tuning-...]` passes unmarked. Then the gate.
- [ ] **Step 6: Commit.** `feat(ppo): a KL policy setting; optimizer steps counted per run and reported per arm`

---

### Task 24: Action cost as a task setting

Spec §7.

**Files:**
- Modify: `src/resetsweep/tasks/pendulum.py:42, 66, 110-128`, `cartpole.py:49, 77, 140-159`, `acrobot.py:46, 75, 119-139`, `arm.py:48, 104, 191-212`, `claw.py:97, 112, 171`, `maze.py:38, 369, 454-463, 472, 486`, `maze_variants.py:78, 161, 243`, `tests/sweep/test_pilot.py` (remove the `baseline` xfail mark of task 11, the last one)
- Test: `tests/tasks/test_action_cost.py` (new)

**Interfaces:**
- Produces: every task in those modules takes `action_cost: float = 0.01` in its constructor, keyword-only; a negative value raises `ValueError`. `ACTION_COST_DEFAULT: Final = 0.01` in `tasks/base.py` replaces the six module constants. `ramp` has no action cost and is unchanged.

- [ ] **Step 1: Write the failing tests.** With a 2-world CPU `BatchSim` at the task's canonical start, as the task tests in this directory build one.
  ```python
  COSTED = ["pendulum_sparse", "pendulum_dense", "cartpole_swingup_sparse", "cartpole_swingup_dense", "acrobot_swingup_sparse",
            "acrobot_swingup_dense", "arm_sparse", "arm_dense", "claw", "maze", "maze_dense", "maze_narrow", "maze_coinflip",
            "maze_infeasible", "maze_trap", "maze_trap_twin"]

  @pytest.mark.parametrize("name", COSTED)
  def test_action_cost_is_a_setting(name):
      base, free = TASKS.construct(name), TASKS.construct(name, action_cost=0.0)
      sim, extra, action = _at_canonical_start(base), _extra(base), torch.ones(2, base.act_dim)
      diff = free.reward(sim, extra, action) - base.reward(sim, extra, action)
      assert torch.allclose(diff, torch.full((2,), 0.01 * base.act_dim))             # 0.01 * sum(a^2), a = 1

  @pytest.mark.parametrize("name", COSTED)
  def test_negative_action_cost_is_rejected(name):
      with pytest.raises(ValueError): TASKS.construct(name, action_cost=-0.1)

  def test_the_setting_makes_its_own_group_and_arm_id():
      arm = Arm("pendulum_sparse", (("action_cost", 0.0),), "uniform", (), None, ())
      assert group_label((arm.task, arm.task_kw)) == "pendulum_sparse[action_cost=0.0]"

  def test_ramp_takes_no_action_cost():
      with pytest.raises(ValueError): TASKS.construct("ramp_deceptive", action_cost=0.0)
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/tasks/test_action_cost.py -q`. Expected: FAIL (`cannot construct task ...: got an unexpected keyword argument 'action_cost'`).
- [ ] **Step 3: Implement.** Where a class has variants that pass constructor arguments on (`maze.py:486`, `maze_variants.py`), pass `action_cost` through.
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS, with no xfail left. Then the gate.
- [ ] **Step 5: Commit.** `feat(tasks): action cost as a task setting`

---

### Task 25: The cross-check matches by arm_id and skips nothing silently

Spec §8.2.

**Files:**
- Modify: `src/resetsweep/results/analysis.py` (the rows of `arm_rounds` (`:216-261`), built by `_arm_round_row` (`:153-215`), gain `arm_id`; `_entry` `:374-419`; `_check_group` `:555-590`; `cross_check` `:593-627`)
- Test: `tests/results/test_analysis_core.py`

**Interfaces:**
- Consumes: the report of task 9 (`seed_policy`, group `state` and `ranked`, arm rows with `arm_id`, `iqm_auc`, `normalised`, `seeds_ok`).
- Produces: leaderboard rows carry `arm_id` (the id of the arm's runs at the row's round; already checked to be unique per seed at `analysis.py:128-133`, inside `_one_run_per_seed` (`:114-152`)). `cross_check(leaderboard_rows, report) -> list[str]` keeps its signature and its "empty means match".

- [ ] **Step 1: Write the failing tests.** `_board(...)` and `_report(...)` build one group with three arms; the `visited_count` arm's label is `visited_count[p_task=0.5,count=neighbour]/…` in the report and `visited_count[count=neighbour,p_task=0.5]/…` in the leaderboard, with one `arm_id`.
  ```python
  def test_labels_with_reordered_settings_still_match():
      assert cross_check(_board(), _report()) == []

  def test_a_value_mismatch_is_found_on_an_arm_whose_labels_differ():          # the 51 arms never compared: W1 section 4
      problems = cross_check(_board(), _report(iqm={VC_ID: 0.999}))
      assert len(problems) == 1 and "iqm_auc differs" in problems[0] and VC_ID in problems[0]

  def test_the_order_is_checked_when_labels_differ():                          # the 6 groups never order-checked
      assert any("order differs" in p for p in cross_check(_board(), _report(order=[VC_ID, BALL_ID, UNIFORM_ID])))

  def test_a_report_arm_with_no_leaderboard_row_is_a_problem():
      problems = cross_check(_board(drop=VC_ID), _report())
      assert len(problems) == 1 and "only in the report" in problems[0] and VC_ID in problems[0]

  def test_a_leaderboard_arm_with_no_report_row_is_a_problem():
      assert any("only in the leaderboard" in p for p in cross_check(_board(), _report(drop=VC_ID)))

  def test_seeds_ok_is_compared():
      assert any("seeds_ok differs" in p for p in cross_check(_board(), _report(seeds_ok={BALL_ID: 4})))

  def test_a_report_under_the_old_seed_policy_is_not_comparable():
      old = _report(); del old["seed_policy"]
      assert cross_check(_board(), old) == ["not comparable: the report has no seed_policy (written before 2026-11-28)"]

  def test_a_partial_group_has_its_values_checked_but_not_its_order():
      assert cross_check(_board(), _report(state="partial", order=[VC_ID, BALL_ID, UNIFORM_ID])) == []

  def test_a_row_without_an_arm_id_is_an_error_not_a_skip():
      with pytest.raises(ValueError): cross_check(_board(arm_id={BALL_ID: None}), _report())
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/results/test_analysis_core.py -q -k cross`. Expected: FAIL (a false "arm set differs"; the mismatch on the reordered arm is not found).
- [ ] **Step 3: Implement.** Index both sides by `arm_id`. Compare the id sets, then, for complete groups, the order of ids, then per id `iqm_auc`, `normalised` and `seeds_ok`. Messages show the report's label and the id. There is no `continue` over a missing row. Delete the tests that pin `common_seeds` in the cross-check; list them (spec §8.2).
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit.** `fix(results): cross-check by arm_id; every unmatched arm is reported`

---

### Task 26: Paired statistics with stated power; per-arm seeds in the leaderboard

Spec §8.3.

**Files:**
- Create: `src/resetsweep/results/paired.py`
- Modify: `src/resetsweep/results/analysis.py:323-470` (`_compare_with_uniform`, `_entry`, `_group_board`), `tests/results/test_dashboard.py` (re-pinned values only, as below)
- Test: `tests/results/test_paired.py` (new), `tests/results/test_analysis_core.py`, `tests/results/test_dashboard.py`

**Interfaces:**
- Produces:
  ```python
  # paired.py
  MIN_PAIRED_SEEDS_FOR_VERDICT: Final = 8
  MAX_PAIRED_SEEDS: Final = 20                    # 2**20 sign patterns
  @dataclass(frozen=True)
  class Pairs:
      bases: tuple[int, ...]          # base seeds (seed % 1000) paired, sorted
      diffs: tuple[float, ...]        # a - b on each
      n_excluded_retries: int         # bases both arms have but left out: the two sides ran different seeds
  def paired_diffs(a: Mapping[int, float], b: Mapping[int, float]) -> Pairs
      # keys are the seeds the runs used (a retry is 1000 j + base). Pairs on base seed; a pair is kept only when
      # both sides ran the same seed (both first attempts, or both retried on the same base with the same attempt),
      # since a retry lies outside the other arm's seed block (spec 8.3, review 1 worst case 7).
      # Two ok seeds of one arm on one base are a ValueError.
  def sign_flip_p(diffs: Sequence[float]) -> float          # exact, two-sided, on |mean|; the observed pattern counts
  def min_attainable_p(n: int) -> float                     # 2 / 2**n
  def paired_power(*, effect: float, sd_diff: float, n: int, alpha: float = 0.05,
                   n_sim: int = 2000, seed: int = 0) -> float   # share of simulated normal samples the test rejects
  # analysis.py leaderboard rows:
  #   n_iqm, iqm_k, ci_*: over all the arm's ok seeds (the name iqm_k is kept: the dashboard reads it)
  #   k: seeds paired with uniform; seeds_used, aucs_k, uniform_aucs_k: on those seeds
  #   mean_diff_vs_uniform: mean paired difference; p_perm: sign_flip_p; new: min_p, power_1sd
  #   n_excluded_retries: from paired_diffs
  #   verdict: VERDICT_NOT_TESTED ("not tested", results/common.py:19) below 8 paired seeds, with
  #   verdict_reason "k paired seeds, 8 needed"; else better / worse / no clear difference, verdict_reason None
  # Kept, because the dashboard reads them and D3 leaves it untouched: rank, k, normalised, raw_diff_vs_uniform,
  #   prob_improvement, p_bh, verdict, evidence, statuses (joined at dashboard/datasets.py:1153-1178), and iqm_k
  #   (read from the round-2 leaderboard at dashboard/app.js:392-394 and :458).
  #   raw_diff_vs_uniform is now the paired mean difference (the same value as mean_diff_vs_uniform).
  ```
  The verdict stays one of the strings the dashboard already knows (`dashboard/app.js:26-28`); a new string with the count in it would not be. Nothing under `src/resetsweep/results/dashboard/` changes.

- [ ] **Step 1: Write the failing tests.**
  ```python
  def test_sign_flip_p_hand_computed():
      assert sign_flip_p([1.0] * 5) == 2 / 32 and sign_flip_p([1.0, -1.0]) == 1.0 and sign_flip_p([0.3] * 8) == 2 / 256
      assert sign_flip_p([0.0, 0.0, 0.0]) == 1.0

  def test_five_paired_seeds_cannot_reach_005():
      assert min_attainable_p(5) == 0.0625 and min_attainable_p(8) == 0.0078125
      assert paired_power(effect=0.3, sd_diff=0.2, n=5) == 0.0

  def test_a_true_effect_is_detected_at_the_planned_seed_count():           # AUDIT section 6
      assert paired_power(effect=0.3, sd_diff=0.2, n=8) >= 0.85             # 1.5 sd; a throwaway run gave 0.94

  def test_the_test_holds_its_level_under_the_null():
      assert paired_power(effect=0.0, sd_diff=0.2, n=8) <= 0.07             # nominal 0.05; a throwaway run gave 0.043

  def test_unequal_variances_do_not_inflate_the_error_rate():               # the old test: 0.166 at 5 vs 3 (W5 section 4)
      rng = np.random.default_rng(0); rejections = 0
      for _ in range(2000):
          a, b = rng.normal(0.5, 0.4, 8), rng.normal(0.5, 0.1, 8); rejections += sign_flip_p(list(a - b)) <= 0.05
      assert rejections / 2000 <= 0.07

  def test_pairs_are_matched_by_seed():
      p = paired_diffs({0: 0.5, 1: 0.7, 4: 0.9}, {1: 0.2, 4: 0.4, 7: 0.0})
      assert (p.bases, p.diffs, p.n_excluded_retries) == ((1, 4), (pytest.approx(0.5), pytest.approx(0.5)), 0)

  def test_a_retried_slot_pairs_only_with_the_same_seed():                    # review 1 worst case 7
      p = paired_diffs({200: 0.5, 1201: 0.7, 2202: 0.9, 203: 0.1}, {200: 0.2, 201: 0.4, 2202: 0.3, 1203: 0.0})
      assert (p.bases, p.n_excluded_retries) == ((200, 202), 2)      # 201: retry vs first; 203: first vs retry
      assert p.diffs == (pytest.approx(0.3), pytest.approx(0.6))     # 202: both on attempt 2, the same seed 2202

  def test_two_ok_runs_of_one_arm_on_one_base_are_an_error():
      with pytest.raises(ValueError): paired_diffs({200: 0.5, 1200: 0.6}, {200: 0.1})

  def test_too_many_seeds_and_empty_input_are_errors():
      with pytest.raises(ValueError): sign_flip_p([0.1] * 21)
      with pytest.raises(ValueError): sign_flip_p([])

  # test_analysis_core.py
  def test_an_arm_is_scored_on_its_own_seeds_whatever_uniform_has():        # maze_narrow: AUDIT 3.24
      rows = _board(uniform={200: 0.0}, arms={"genetic": {200: 0.97, 201: 0.6, 202: 0.7, 203: 0.8, 204: 0.75}})
      g = _row(rows, "genetic"); assert g["n_iqm"] == 5 and g["iqm_k"] == pytest.approx(0.75) and g["k"] == 1
      assert (g["verdict"], g["verdict_reason"]) == ("not tested", "1 paired seeds, 8 needed")

  def test_five_paired_seeds_give_a_difference_and_no_verdict():
      g = _row(_board(uniform={s: 0.0 for s in range(200, 205)}, arms={"ball": {s: 0.8 for s in range(200, 205)}}), "ball")
      assert g["mean_diff_vs_uniform"] == pytest.approx(0.8) == g["raw_diff_vs_uniform"] and g["min_p"] == 0.0625
      assert (g["verdict"], g["verdict_reason"]) == ("not tested", "5 paired seeds, 8 needed")

  def test_the_leaderboard_keeps_every_column_the_dashboard_reads():           # D3
      g = _row(_board(uniform={s: 0.0 for s in range(200, 205)}, arms={"ball": {s: 0.8 for s in range(200, 205)}}), "ball")
      assert {"rank", "k", "normalised", "raw_diff_vs_uniform", "prob_improvement", "p_bh", "verdict",
              "evidence", "statuses", "iqm_k"} <= g.keys()

  def test_eight_paired_seeds_and_a_clear_effect_are_better():
      seeds = range(300, 308)
      g = _row(_board(uniform={s: 0.0 for s in seeds}, arms={"ball": {s: 0.8 + 0.01 * (s % 3) for s in seeds}}), "ball")
      assert (g["verdict"], g["verdict_reason"]) == ("better", None) and g["p_perm"] == 2 / 256 and g["k"] == 8
  ```
- [ ] **Step 2: Run.** `uv run pytest tests/results/test_paired.py tests/results/test_analysis_core.py -q`. Expected: FAIL (module missing; the leaderboard truncates to uniform's seeds).
- [ ] **Step 3: Implement.** `sign_flip_p` enumerates the `2**n` sign patterns with numpy and uses the tolerance rule of `inference.permutation_p` (`results/inference.py:63-65`). `power_1sd` is `paired_power(effect=sd, sd_diff=sd, n=k)` for the row's own sd of differences, 0.0 when that sd is 0 or `k < 2`. The BH step and `rejects` are unchanged, over the rows of a group that have `k >= 8`. `permutation_p` stays for `contrasts.py`. Delete the tests that pin the group-wide common count and the unpaired leaderboard verdicts; list them (spec §8.3).
  - **Dashboard dataset tests** (review 1 feasibility 7). Run `uv run pytest tests/results/test_dashboard.py -q`. A failure there is handled in one of two ways only. (a) The test pins a leaderboard verdict or value that §8.3 changes, for example a `"better"` from fewer than 8 paired seeds that is now `"not tested"`: re-pin the expected value in the test, and nothing else in it. The likely ones, by the verdicts they pin: `test_statuses_meta_names_the_state_files_when_authoritative` (`test_dashboard.py:264`, `:267`), `test_arm_rounds_dataset_joins_the_leaderboard_of_its_round` (`:502`) and `test_a_decided_verdict_of_an_unfinished_sweep_is_printed_provisional` (`:952`); `test_boolean_columns_are_json_booleans_never_0_or_1` (`:426`, `:428`) pins contrast verdicts from `contrasts.py`, which this task does not change, so it should not fail. (b) Anything else, such as a missing column, a changed dataset shape or a change needed in `index.html`, `app.js` or `datasets.py`: that is a bug in this task; fix `analysis.py`, never the dashboard. List each re-pinned value in the commit body as `test name: old -> new, because <spec §8.3 rule>`.
- [ ] **Step 4: Run.** `uv run pytest -q -m "not slow"`. Expected: PASS. If the two power assertions fail, stop and report the measured values. Then the gate.
- [ ] **Step 5: Commit.** `feat(results)!: paired sign-flip test with stated power; arms scored on their own seeds`

---

### Task 27: The global invariants at scheduler level

Spec §4.11. Tests over tasks 1–8 on whole simulated sweeps: a failure here is a bug in those tasks; fix the code there, in this task's commit. The unit and single-rung tests that also pin each invariant are listed in the plan's Review Focus.

**Files:**
- Create: `tests/sweep/test_invariants.py`
- Modify: `tests/sweep/sweep_sim.py` (a `__main__` block for the hash-seed test)

**Interfaces:**
- Consumes: from `sweep_sim` (task 7) `synthetic_arms`, `World`, `new_scheduler`, `drive`, `run_sweep`, `result_of`, `isolated_failures`, `failure_storm`, `jobs_and_steps`, `planned_jobs_and_steps`, `sim_arm_id`; `selection.Candidate`, `select` (task 1); `scheduler.arm_key`, `score_family`, `PROTECTED_METHODS` (task 4).
- Produces: `python tests/sweep/sweep_sim.py` runs one fixed sweep (`tie_seed=3`, `noise_seed=3`, `gains=(0.0, 0.6, 1.0)`, isolated failures at 0.05; with gains 0.0 at rung 0 the sweep makes a tie draw, which `(0.3, 0.6, 1.0)` did not) and prints one JSON object: `{"snapshot": <every arm's label, rung, status and stop_reason, and every decision, in log order>, "set_order": list({arm.label() for arm in synthetic_arms()})}`. The second key is the guard: it shows the interpreter's set order.

- [ ] **Step 1: Write the tests.** Helpers: `_world(arms, seed, gains, fail=...)` as in task 7; `_statuses(s)` maps each label to `(rung, status, stop_reason)`; `_decisions(s)` is the decisions with `n_results` removed, sorted by `(group, rung, kind, reason, stopped)`; `_slots_issued(s, in_flight)` gives, per (group, rung) and arm, the slots with a result or a job in flight there (a slot counts as issued from its first attempt).
  ```python
  @given(st.integers(0, 10_000), st.integers(0, 10_000), st.integers(0, 10_000),
         st.sampled_from(["isolated", "doomed", "storm"]))
  @settings(max_examples=30, deadline=None)
  def test_no_decision_depends_on_result_arrival_order(tie_seed, noise_seed, arrival_seed, failures):   # G1
      arms = synthetic_arms(); doomed = next(a for a in arms if a.method == "walk")
      fail = {"isolated": isolated_failures(0.05, noise_seed), "storm": failure_storm(0.4, noise_seed, arms),
              "doomed": lambda a, s, n: "training" if a == doomed else None}[failures]
      # well separated, so a prune is certain: the "random" arms (and their expansions) at 0.9, every other at 0;
      # at rung 1 a 0.9 leader's lower bound (about 0.67) is far above a zero arm's upper bound (about 0.33)
      world = World(quality=lambda a: 0.9 if a.score == "random" else 0.0, gains=(0.3, 1.0, 1.0), noise_seed=noise_seed, fail=fail)
      fifo = run_sweep(arms, world, tie_seed=tie_seed)
      shuffled = run_sweep(arms, world, tie_seed=tie_seed, k=24, arrival_seed=arrival_seed)
      assert _statuses(shuffled) == _statuses(fifo) and _decisions(shuffled) == _decisions(fifo)
      if failures == "storm":                                               # guard: a halt was at stake
          assert any(d.kind == "halt" for d in fifo.decisions())
      else:                                                                 # guard: a prune was at stake (item 7)
          assert any(d.kind == "prune" for d in fifo.decisions())
      if failures == "doomed":
          assert _statuses(fifo)[doomed.label()][1:] == ("failed", "failure")

  def test_no_decision_depends_on_the_hash_seed():                            # G1: dict and set iteration order
      script = Path(__file__).parent / "sweep_sim.py"
      out = [json.loads(subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True,
                                       timeout=120, env={**os.environ, "PYTHONHASHSEED": h}).stdout)
             for h in ("1", "2")]
      assert out[0]["set_order"] != out[1]["set_order"]                        # guard: the set order did change
      assert out[0]["snapshot"] == out[1]["snapshot"]

  def test_a_bucket_does_not_flip_with_arrival_order():                       # G1: float summation order
      # pendulum_sparse with uniform, point and the 5 visited arms: rung 0 all zero promotes 2 visited arms, A and B.
      # At rung 1 (quota 1) A scores (0.1, 0.2, 0.3) on slots 0-2 and B 0.197 on each. Summed in arrival order, A's
      # mean is bucket 40 when its slots arrive 0, 1, 2 and bucket 39 when they arrive 2, 1, 0 (task 1's guard).
      def decision(order):
          s, a, b = _two_visited_arms_at_rung1()
          _report_rung1(s, {a: [0.1, 0.2, 0.3], b: [0.197] * 3}, a_order=order)   # anchors 0.1; A's slots in `order`
          s.promotions(); d = next(d for d in s.decisions() if d.kind == "promotion" and d.rung == 1)
          rec = next(c for c in d.candidates if c.arm == a.label())
          return d, rec.score
      (d1, x1), (d2, x2) = decision([0, 1, 2]), decision([2, 1, 0])
      assert x1 == x2 == math.fsum([0.1, 0.2, 0.3]) / 3 and replace(d1, n_results=0) == replace(d2, n_results=0)

  @given(st.integers(0, 10_000), st.integers(0, 10_000))
  @settings(max_examples=20, deadline=None)
  def test_every_promotion_is_recomputed_from_its_record(tie_seed, noise_seed):   # G2
      arms = synthetic_arms(); s = run_sweep(arms, _world(arms, noise_seed, (0.0, 0.6, 1.0)), tie_seed=tie_seed)
      by_label = {st.arm.label(): st.arm for st in s.states()}
      for d in (d for d in s.decisions() if d.kind == "promotion"):
          dup = {a: cls[0] for cls in d.duplicates for a in cls}
          cands = [Candidate(arm_key(by_label[c.arm]), by_label[c.arm].method, score_family(by_label[c.arm]),
                             c.score, c.n_ok, dup_class=dup.get(c.arm)) for c in d.candidates]
          again = select(cands, quota=d.quota, tie_tol=s.config.tie_tol, tie_share=s.config.tie_share,
                         tie_seed=d.tie_seed, decision_id=(d.group, d.rung))
          label_of = {arm_key(by_label[c.arm]): c.arm for c in d.candidates}
          assert (again.reason, tuple(sorted(label_of[k] for k in again.promoted)), again.uncovered_families) == \
                 (d.reason, tuple(sorted(d.promoted)), d.uncovered_families)

  @given(st.integers(0, 10_000), st.integers(0, 10_000), st.floats(0.0, 1.0))
  @settings(max_examples=20, deadline=None)
  def test_no_sweep_exceeds_its_planned_budget(tie_seed, noise_seed, zero_share):   # G4, without failures
      arms = synthetic_arms(); planned_jobs, planned_steps = planned_jobs_and_steps(arms)
      rng = random.Random(noise_seed)
      q = {a: 0.0 if rng.random() < zero_share else rng.uniform(0.2, 0.9) for a in arms}
      s = run_sweep(arms, World(quality=lambda a: q.get(a, 0.3), gains=(0.3, 0.6, 1.0), noise_seed=noise_seed), tie_seed=tie_seed)
      jobs, steps = jobs_and_steps(s)                                       # "killed" results are not counted
      assert jobs <= planned_jobs + 1e-9 and steps <= planned_steps + 1e-9

  @given(st.integers(0, 10_000), st.integers(0, 10_000), st.sampled_from(["none", "isolated", "storm"]))
  @settings(max_examples=20, deadline=None)
  def test_anchors_are_never_behind_in_a_whole_sweep(tie_seed, arrival_seed, failures):   # G5
      arms = synthetic_arms()
      fail = {"none": lambda a, s, n: None, "isolated": isolated_failures(0.05, arrival_seed),
              "storm": failure_storm(0.4, arrival_seed, arms)}[failures]
      seen = [0]
      def check(s, in_flight):
          for (group, rung), issued in _slots_issued(s, in_flight).items():
              planned = s.config.seeds_per_rung[rung]
              anchors = [n for arm, n in issued.items() if arm.method in PROTECTED_METHODS and s.state(arm).status in LIVE]
              assert not any(n for arm, n in issued.items() if arm.method not in PROTECTED_METHODS) \
                     or all(n == planned for n in anchors)                     # spec 4.6 invariant (a)
          for d in s.decisions()[seen[0]:]:
              if d.kind == "prune":                                           # spec 4.6 invariant (b)
                  for st_ in s.states():
                      if st_.arm.method in PROTECTED_METHODS and st_.status in LIVE and (st_.arm.task, st_.arm.task_kw) == _group_of_label(d.group) and st_.rung == d.rung:
                          assert _finished_slots(s, st_.arm, d.rung) == s.config.seeds_per_rung[d.rung]
          seen[0] = len(s.decisions())
      drive(new_scheduler(arms, tie_seed=tie_seed), _world(arms, tie_seed, (0.3, 0.6, 1.0), fail=fail),
            arrival_seed=arrival_seed, on_report=check)
  ```
  `_two_visited_arms_at_rung1()`, `_report_rung1`, `_group_of_label` and `_finished_slots` do what their names say through the public `Scheduler` API. `LIVE` is the scheduler's `LIVE_STATUSES`.
- [ ] **Step 2: Run.** `uv run pytest tests/sweep/test_invariants.py -q`. Expected: FAIL only on the missing `__main__` block of `sweep_sim.py` (the hash-seed test). Any other failure is an invariant tasks 1–8 break: fix it there.
- [ ] **Step 3: Implement** the `__main__` block of `sweep_sim.py` as the Interfaces block says.
- [ ] **Step 4: Run.** Expected: PASS. The file runs a few hundred in-memory sweeps and two subprocesses; if it takes more than 60 s, lower `max_examples` in proportion and report the counts. Do not mark it slow. Then the gate.
- [ ] **Step 5: Commit.** `test(sweep): the scheduler's global invariants on whole simulated sweeps`

---

### Task 28: Audit the slow and the slowest tests

Requested by the owner (review 1, "Added by the controller"). This is the only task that runs `slow`-marked tests: it runs each once, to time it, in Step 1. No GPU is involved: every `slow` test runs on the CPU, and the `gpu` mark skips without CUDA.

**Files:**
- Modify: the test files of the tests that Step 2 classifies as incidentally expensive, and their fixtures
- Test: those same files

The `slow` tests today (collected with `uv run pytest --collect-only -q -m slow`, 11 of 2158):
`tests/ppo/test_update.py::test_ppo_learns_pendulum_dense_on_cpu`; `tests/tasks/test_acrobot.py::test_acrobot_sparse_solvable_by_scripted_controller`; `tests/tasks/test_arm.py::test_arm_sparse_solvable_by_scripted_controller`; `tests/tasks/test_claw.py::test_claw_success_reachable_by_planner_or_script`; `tests/tasks/test_maze_variants.py::test_coinflip_episode_success_is_a_fair_coin_whatever_the_policy_does` and `::test_maze_infeasible_solvable_from_eval_states`; `tests/tasks/test_ramp.py::test_myopic_planner_on_dense_reward_never_reaches_goal`; `tests/test_gpu.py::test_g4_worker_pool_runs_two_jobs_on_cpu` and `::test_g6_one_worker_reused_across_jobs_on_cpu`; `tests/test_smoke.py::test_every_rung0_method_score_pair_runs_two_iterations[pendulum_sparse]` and `[maze]`. Tasks 1–27 may add or remove some; inventory what is there when this task starts.

- [ ] **Step 1: Measure.** `uv run pytest -q -m slow --durations=0` (each slow test runs once; this is the run the task is allowed) and `uv run pytest -q -m "not slow" --durations=15`. Write both lists, with each test's time and its `setup` time, into the commit body as the "before" table.
- [ ] **Step 2: Classify.** For every test in the two lists, one line: what it asserts, what makes it slow (read the test and its fixtures), and the verdict:
  - **behaviour** when the cost is what the test checks: convergence of training, a task being solvable in the simulator, the real worker pool, the whole pipeline. It stays as it is, `slow` if it is over 10 s (`pyproject.toml`: `slow: > 10 s`).
  - **incidental** when the cost is setup the assertion does not need: training or simulating to produce an input that could be built directly, a large grid or step count where a tiny one exercises the same code, a module-level fixture recomputed per test.
  When unsure, read what would break if the input were built by hand; if nothing in the assertion would, it is incidental.
- [ ] **Step 3: Rewrite the incidental ones,** one at a time. Keep every assertion and its expected value: build the input directly, shrink the problem (a tiny config, a small grid, a few steps), pass a fake, or share a read-only artifact through a module- or session-scoped fixture (a test that mutates it gets its own copy). Remove the `slow` mark only when the rewritten test is under about a second.
- [ ] **Step 4: Prove each rewritten test can still fail.** For each one: change one line of the code under test so the behaviour it pins is broken (for example, invert a comparison or return the input unchanged), run the test and see it FAIL on its assertion, not on an error; then revert with `git checkout -- <file>` and confirm `git diff --stat src` is empty. Record each in the commit body: test, the line changed, the failure seen.
- [ ] **Step 5: One end-to-end check per expensive path.** Make sure each expensive path keeps exactly one `slow` test that runs it end to end: PPO training to a learning signal (`test_ppo_learns_pendulum_dense_on_cpu`), the worker pool on the CPU (one of `test_g4`, `test_g6`), every method and score through `train.run` (`test_smoke.py`, both parameters), and each task's solvability check. Where two `slow` tests run the same path and neither checks anything the other does not, say so in the commit body and keep both (deleting a test is the owner's call).
- [ ] **Step 6: Measure again.** `uv run pytest -q -m "not slow" --durations=15`, and the rewritten tests by name with `--durations=0`. Do not run the remaining `slow` tests again: their time is the Step 1 time. Write the "after" table, and the totals before and after of the default suite, into the commit body.
- [ ] **Step 7: The gate.** As every task (`-m "not slow"`). Commit `test: rewrite incidentally slow tests with small inputs; keep one slow check per expensive path`.

The final review runs the slow suite once, after this task.

---

### Task 29: Documentation and the whole-branch check

**Files:**
- Modify: `README.md`, `docs/superpowers/specs/2026-11-24-reset-curriculum-sweep-design.md` (one status line under the title), any module docstring still describing a replaced rule
- Test: none new

- [ ] **Step 1: Find stale text.** `grep -rn -E "UCB|sd_floor|rung0_key|ever_succeeded|reached_reward|sampling_entropy|never_succeeded|update_every|\(1, 3, 5\)|rank\^-10|beta = 0\.1" README.md src --include="*.py" --include="*.md" --include="*.toml"`. For each hit outside `src/resetsweep/results/` (which still reads the old sweep's keys, spec §11): update the text to the rule the spec sets, or delete it.
- [ ] **Step 2: README.** Add a short section: the pilot (`sweep-launch --pilot pilots/<name>.toml`, `--dry-run` first), the gate file the sweep needs, and the new settings `SWEEP_TIE_SEED`, `SWEEP_PILOT`, `SWEEP_LEARNABILITY_FILE`. Check every command and variable name against the code before writing it.
- [ ] **Step 3: Old spec.** Under its title add: `Sections 6 and 7 (ranking, scheduler) and parts of 5.3–5.6 are superseded by docs/superpowers/specs/2026-11-28-sweep-audit-fixes-design.md.` Change nothing else in it.
- [ ] **Step 4: Check the defect map and the invariants.** For each row of the spec's §3, name the test that pins its fix and confirm it exists and passes (`uv run pytest -q -m "not slow" -k <name>`). Do the same for each of G1–G5 in the spec's §4.11, with the tests the table there names. Put both lists in the commit body. A row without a passing test is not done: report it.
- [ ] **Step 5: The gate, once more, on the whole branch.** `uv run pytest -q -m "not slow"`, `uv run ruff check src tests`, `uv run ruff format --check src tests`, `uv run pyright src tests` (17 errors). Report what was run and what it printed, what was not run (the slow tests, which the final review runs once after task 28; anything on a GPU) and what is still open.
- [ ] **Step 6: Commit.** `docs: describe the audit fixes; mark the superseded sections of the first design`

---

## After the plan

Nothing here runs on a GPU. The investigations of the spec's §10 come next, in the order I1 (acrobot), I6 (first-rung budget) and the gate, I2 and I5 (baseline and PPO settings), I4, I3, each launched by the owner with its `pilots/*.toml` file. The dashboard rebuild (D3) follows them.
