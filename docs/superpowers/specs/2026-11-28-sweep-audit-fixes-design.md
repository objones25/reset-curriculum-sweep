# Sweep audit fixes: design

Date: 2026-11-28. Status: decisions approved by the owner (§12), revised to resolve independent review 1 (`docs/superpowers/plans/2026-11-28-sweep-audit-fixes-review-1.md`). Branch `fix/sweep-audit`.

Plan: `docs/superpowers/plans/2026-11-28-sweep-audit-fixes.md`.

## 1. Intent

The audit (`docs/audit/2026-11-28/AUDIT-FINAL.md`) found that the sweep's data are correct and the experiment is not. This document designs the code fixes for every defect in the audit's §3, so that the next sweep's selection, methods, measurements and analysis can be trusted.

**In scope:** code and tests, on CPU, with no network.

**Out of scope, by the owner's decisions:**
- **D2.** No GPU work and no spending. The GPU investigations are protocols in §9, to run once this code exists.
- **D3.** The dashboard rebuild (defect 27) follows after these fixes.

**Sources.** Every statement about the current code below was checked against the code on this branch (file:line). Every number about the past sweep is quoted from the audit reports and is not re-derived here. Three numbers are new and were computed for this document by a throwaway simulation (no repo code): the rank-weight concentrations in §5.1, the paired-test power in §8.3 and the selection share in §4.10. The plan turns each into a test, so each is re-derived by the code.

## 2. Owner decisions (binding)

- **D1.** A selection round with no evidence uses stratified random promotion: at least one arm per method and per score family, the remaining places by a random draw from a generator whose seed is stored in the scheduler state, logged as "no evidence". It is paired with a learnability gate that a task must pass before it enters a sweep.
- **D2.** Code first; the GPU investigations are a section, not tasks.
- **D3.** The dashboard is out of scope.

## 3. Defect map

Every defect of AUDIT-FINAL §3, with its fix (plan task) or its deferral.

| # | Defect | Fix | Plan task |
|---|---|---|---|
| 1 | Cuts by list order | Position-free selection; ties by a seeded draw; stratified promotion when there is no evidence (R1–R4) | 1, 4 |
| 2 | One lucky seed prunes a group | Pruning needs 2 ok seeds on both sides; a fixed prior sd that no other arm can shrink (R6, R7) | 2, 5 |
| 3 | Promotion by upper bound | Promotion ranks by the mean (R5) | 1, 4 |
| 4 | Allocation compares raw AUC; anchors starved | Seed-level round-robin across groups, anchors first (R10) | 6 |
| 5 | Round 2 expansions handicapped | Expansions enter the same draw and the same seed levels as originals (R11) | 1, 5, 6 |
| 6 | Failures eliminate arms one by one | Failure kinds, equal retries, an arm with ok seeds stays ranked, a failure storm halts the group (R9) | 3, 5 |
| 7 | Useless tie-breakers | The ranking key is the mean AUC only | 3 |
| 8 | Report not provisional; final-round prunes omitted | Group states; provisional unless every group is complete; pruned finalists listed (R13) | 6, 9 |
| 9 | `buffer_scored` broken | Replace only measured slots, by score; interval in episodes; new-slot stamp; rank temperature | 12, 14 |
| 10 | A flat score freezes population methods | One declared behaviour: exploratory replacement (§5.3) | 15 |
| 11 | `own_success` and `phased` | Capture on success, refresh, `frontier` arm; a switch rule on stored successes | 16, 17 |
| 12 | Rank ties go to the lowest slot | Tied scores share the average rank | 12 |
| 13 | Arms that are not separate experiments | Training fingerprint; duplicates flagged before every cut and in the analysis; inertness tests | 8, 20 |
| 14 | acrobot crashes | NaN guard that halts with a diagnosis (code). **Deferred:** the cause, and "fix or drop" (investigation I1) | 22 |
| 15 | Six dead task groups | Learnability gate (code). **Deferred:** redesign or drop (investigation I3) | 10, 11 |
| 16 | Round 1 too short | The gate is run at the first-round budget, and the sweep refuses a shorter one. **Deferred:** the budget's value (investigation I6) | 11 |
| 17 | Plain PPO starves on reward-free tasks | A configurable KL policy and action cost (code). **Deferred:** their values (investigation I2) | 23, 24 |
| 18 | Thin PPO tuning; unequal optimizer steps | Optimizer steps logged and reported per arm (code). **Deferred:** tuning with seeds (investigation I5) | 23, 9 |
| 19 | Dense controls fail as controls | Anchors get their full seed count first (code). **Deferred:** 5-seed controls and the collapse (investigation I4) | 6 |
| 20 | First reward counts step 0 | First success, after step 0 | 3 |
| 21 | `ic/*` measures | Resets by source; episode-based pool success; pool concentration only where it varies | 13, 20 |
| 22 | `perf/wall_s` includes evals | Training and eval wall time separated | 21 |
| 23 | Cross-check matches labels as text | Match by arm_id; every skip is a reported problem | 25 |
| 24 | Common seeds anchored on one control seed | No group-wide common count; anchors first; per-pair seeds | 6, 9, 26 |
| 25 | Seeds are a shared block effect | Paired-by-seed statistics; each rung runs its own seed range | 6, 26 |
| 26 | Low power | An exact paired test with its power reported | 26 |
| 27 | Dashboard shows artifacts as front-runners | **Deferred (D3).** | — |

Also from W4 §11: the duplicated `visited_count` arms. **Decision: keep both `post_reward` variants, because they differ after the first training reward (`scores/visit_count.py:81`), which is where the variant is meant to matter. The duplicate detector (task 8) flags them while they coincide, and the report labels them replicates.**

## 4. The scheduler (W2 R1–R13)

### 4.1 What is wrong now (verified)

- The cut is `sorted(candidates, key=lambda i: (-score[i], i))[:quota]` (`sweep/scheduler.py:694`). `i` is the arm's position, which follows `Registry.names()`, a sort by name (`registry.py:35-36`, used at `sweep/arms.py:188`).
- The rung-0 key is `(IQM AUC, share reached reward, -median steps, ever-succeeded share)` (`sweep/stats.py:112-157`). Above rung 0 the promotion score is the UCB (`scheduler.py:692`).
- The sd of a one-seed arm is the std of the per-arm means (`scheduler.py:546-553`), and pruning runs after every result on any arm with at least one result (`scheduler.py:638-647`).
- Jobs above rung 0 are picked by raw UCB across all groups (`scheduler.py:597-603`).
- Ordinary arms get 1 retry and protected arms 3 (`scheduler.py:127-128`). One exhausted seed fails the whole arm (`scheduler.py:632-634`).
- The quota counts pruned arms but not failed ones (`scheduler.py:682-693`).
- A test pins the index tie-break: `test_rung0_nan_ever_succeeded_is_neutral_not_worst` (`tests/sweep/test_scheduler.py`, "the tie goes to arm order").

### 4.2 Shape of the fix

Three pure modules carry the rules; `scheduler.py` stays the state machine and calls them.

- `sweep/selection.py`: promotion (§4.3) and pruning intervals (§4.4). No state, no I/O, no arm indices.
- `sweep/decisions.py`: the decision record and its JSON codec (§4.8).
- `sweep/duplicates.py`: the duplicate-training detector (§5.8).

All settings sit in one frozen `SchedulerConfig`. The state file moves to version 4 (`_STATE_VERSION` in `sweep/scheduler.py`, Task 6); a state of any other version, 3 included, is refused with a message naming it (the old sweep is finished, so no migration is written).

### 4.3 Promotion (R1–R5, R8, R11)

**Score.** An arm's score at a rung is the mean of its ok AUCs at that rung, at every rung. It is computed as `math.fsum` over the values sorted by base seed (`seed % 1000`), so the value, and hence the bucket, does not depend on the order in which results arrived (review 1, worst case 3: a naive sum in arrival order can move a mean that lies near a multiple of `tie_tol` across a bucket boundary).
- *Decision: the mean, not the IQM, because it is monotone in every seed, it counts a collapsed seed against the arm (defect 3), and promotions happen at 2 and 3 seeds, where the IQM as coded keeps every run anyway (`sweep/stats.py:6-11`, `:43-48`).*
- *Decision: the reward keys and `ever_succeeded_share` leave the key and leave `RunResult`. They decided no cut in the sweep (defect 7), and the fourth is not comparable between methods.*

**Buckets and ties (R2).** Scores are bucketed: `bucket = floor(score / tie_tol)`. Two arms tie when their buckets are equal.
- *Decision: `tie_tol = 0.005` AUC, because one successful eval episode moves the AUC by about 1e-4 (512 episodes, 20 evals), the smallest within-arm sd the audit measured is 0.024 (claw, W5 §4), and the cartpole cut that the audit calls noise was decided by 0.00004 (W2 §3.1). Fixed buckets, not a band around the cut, because the rule then depends only on (bucket, priority), which makes promotion provably monotone. The cost is an edge effect at bucket boundaries, which is accepted.*

**Random priority (R1).** Each candidate's priority at a decision is one uniform draw from its own generator, `decision_rng(tie_seed, group, rung, arm_key)`: `numpy.random.default_rng` seeded with `tie_seed` and the sha256 of that identity, where `arm_key` is the arm's canonical JSON. `tie_seed` is in the scheduler state.
- *Decision: one generator per arm and decision, derived from the stored seed and the identity, and no running generator state. A save and load is then exact, a decision does not depend on the order in which other groups closed, and an arm's priority does not depend on which other arms are candidates: when one candidate fails or is pruned, the others keep their relative order (review 1, worst case 4: a priority taken from a position in the sorted candidate list reshuffled every draw when one arm dropped out). This is still "a generator whose seed is stored in the scheduler state" (D1).*
- The arm's position, name order and insertion time appear nowhere. The key only fixes which draw an arm gets, so renaming changes single outcomes and not their distribution.

**Quota (R8).** `quota = ceil(n / eta)`, where `n` is the number of non-protected arms that entered the rung in the group, whatever happened to them since.

**The four outcomes of a cut.** With candidates = the group's live, non-protected arms with at least one ok seed, ordered by (bucket, priority):

| Reason | When | Who is promoted |
|---|---|---|
| `no_selection` | candidates ≤ quota | all |
| `evidence` | the quota-th and the next candidate are in different buckets | the top quota |
| `tie_draw` | the bucket at the cut straddles it, and the tied set is at most `tie_share × quota` | arms above the tied bucket, then the tied arms by priority |
| `no_evidence` | every candidate is in one bucket, or the tied set is larger than `tie_share × quota` | arms above the tied bucket, then **stratified** (below) |

- *Decision: `tie_share = 0.5`. When more than half of the quota would be filled by a draw, the round has not ranked the group. In maze_narrow's Round 1 (9 arms above zero, 53 tied at zero, quota 21: W2 §3.1) the arms above the zero bucket go through on evidence and the remaining places are stratified.*

**Stratified promotion (D1, R3, R4).** The places left after the arms above the tied bucket (`quota − above`) are filled from the tied bucket, in priority order: first one arm for each method that has no promoted arm yet, then one arm for each score family that has none, then the remaining places by priority (the seeded draw). Every choice uses the per-arm priority below. Coverage never goes beyond the quota. The score family is `arm.score`, or `none`. Under that definition a group has at most 10 score families: `success_band`, `slope`, `critic_loss`, `critic_value`, `success_classifier`, `rnd`, `random`, `visit_count`, `steps_to_reward` and `none` (counted from `arm_space("rung0")` for `maze`; `inverted` appears only at the final rung, where no cut follows). A rung-0 group has 8 non-protected methods.
- **Duplicates count once (review 1, worst case 6).** Arms of one exact-duplicate class (§5.8) are one candidate for score-family coverage: picking a member covers the score families of every member of its class, and the family pass picks no second member of the class.
  - *Ruling (Task 8, controller): method coverage is credited only to the method of the member actually promoted, not to every method in its class. Arms identical at a short rung can diverge later, so the method pass may pick a second member of a class for a method no promoted arm has yet. "No second member" therefore holds for the family pass only (`sweep/selection.py`, module docstring).* Under a flat score, the score arms of one method train identically, so without this rule coverage of the score families would spend places on replicates of one experiment. The duplicate detector supplies the classes.
- **When the quota is too small for coverage.** The passes stop when the places are filled. The decision records each method and score family of the tied bucket that has no promoted arm (`uncovered_methods`, `uncovered_families`), so a method that leaves the group this way leaves by an explicit recorded rule (R4).
  - *Decision (changed twice by review 1; controller ruling R-A on the re-review): coverage within the quota, with no extension. The first revision extended the quota for coverage, capped at `min(n_methods + n_score_families, ceil(0.5 × quota))`, and made the ladder plan for the cap. The re-review found that this inflated the plan from 847 to 1,544 final arms and so shrank the rung-0 budget the ladder can afford, which works against defect 16 (Round 1 too short). Within the quota the ladder's `ceil(n / eta)` winners per group (`sweep/ladder.py:55`) stay exact and the budget cannot grow. The cost is that D1's "at least one arm per method and per score family" holds only when the quota has room for it: a rung-0 group has 65 arms, 63 of them non-protected (counted from `arm_space("rung0")`, with Task 16's `own_success` arms), so its quota is 21; it needs at most 8 + 10 = 18 places and always has them; a group of 12 arms of 4 methods (quota 4) covers its methods and may leave families out, and records them.*
- Arms in buckets below the tied one are cut on evidence. A method therefore leaves a group only below a non-zero cut, or by this recorded rule (R4).
- Expansions (R11) are candidates like any other: a `p_task` variant shares its original's method and score family, so the two are exchangeable in the draw.

**Monotone (R5).** The rule reads only (bucket, priority, method, score family, duplicate class), none of which an arm's own AUC changes except its bucket. Raising a seed's AUC can only raise the arm's bucket, so a promoted arm stays promoted; lowering one can only lower it.

### 4.4 Pruning within a rung (R6, R7)

An arm is pruned when its upper bound is below the best lower bound in its group and rung, as now, with four changes.

0. **Only at rung checkpoints, on common seeds (review 1, worst case 1).** Now `_prune` runs after every result on whatever has arrived (`scheduler.py:635-636`), so which arm is pruned depends on arrival order, and methods heavy on side models finish later. Instead, pruning runs only at rung ≥ 1 (rung 0 is decided by its promotion alone), and only at checkpoints. Checkpoint `k` of a (group, rung), for `1 <= k <= seeds_per_rung[rung]`, is reached once every live protected arm of the group at that rung has finished all its seed slots there, and every other live arm has finished its slots `0 .. k-1` (each slot ok, or out of attempts). The anchors therefore have their full seed count before any arm is compared against them (R10). Every checkpoint runs the storm check (§4.5). At rung ≥ 1 and `k >= min_seeds_prune`, the domination check then runs once, over the live arms that have an ok result on the slot's own seed (not a training-failure retry, §4.5) in every one of those `k` slots, and compares them on those `k` base seeds (`100 r + 0 .. 100 r + k - 1`), which they then all share, so the comparison is paired on the seed block. An arm with a failed slot below `k` takes no part at that checkpoint: it is neither pruned nor the leader there, and it is still ranked at the promotion. The checkpoints done are saved in the state, so a resume does not run one twice.
   - *Decision: "finished", not "has its k-th ok slot", so that one arm whose slot ran out of attempts does not block pruning for its whole group. The data a checkpoint reads are then fixed when it is reached, whatever order the results came in.*
1. **Minimum seeds.** Only arms with at least `min_seeds_prune` ok seeds can be pruned, and only such arms can be the leader.
   - *Decision: 2, the audit's floor, because both sides then have their own data, and the full count would make pruning save nothing.*
2. **The interval's sd** is a shrinkage estimate with a fixed prior: `sd² = (prior_dof × prior_sd² + (n − 1) × s²) / (prior_dof + n − 1)`, and the bounds are `mean ∓ beta × sd / √n`. It uses no other arm's data, so adding arms can never narrow an interval (R7).
   - *Decision: `prior_sd = 0.20`, `prior_dof = 2`, `beta = 2` (unchanged). The final-round within-arm sds the audit measured run from 0.024 (claw) to 0.40 (ramp_deceptive), with the learnable sparse groups between 0.16 and 0.30 (W5 §4). With two equal seeds the sd is 0.163: a leader at (0.9, 0.9) prunes an arm at (0, 0), and a leader at (0.32, 0.32) does not. The old floor of 0.05 was a guess (`scheduler.py:26-31`).*
3. **The spread and the sd floor are removed** (`_spread`, `sd_floor`).

*Decision: `seeds_per_rung = (2, 3, 5)`, up from `(1, 3, 5)` (`sweep/main.py:190`). A cut at one seed removed 123 arms on differences inside the noise (W2 §0), and R6 asks for 2 seeds before an arm is removed. The cost is twice the Round 1 job count; the rung sizing already takes the seed counts as input.*

*Decision: rung `r` runs seeds `100 r + k`, not `k`. The final round's seeds are then fresh for arms that were selected on earlier rounds (defect 25), and every arm in a rung still shares the same seeds, so comparisons stay paired.*

### 4.5 Failures (R9)

- `RunResult` gains `failure_kind`: `training`, `non_finite`, `timeout`, `hang`, `worker_died` or `killed`. The pool and the sweep loop set it where they build the failed result (`sweep/pool.py:167-184`, `sweep/main.py:859-865`).
- **Retries are the same for every arm.** A `training` failure gets 1 retry on a fresh seed, `seed + 1000 × attempt`. A `non_finite` failure gets none. An infrastructure failure (`timeout`, `hang`, `worker_died`, or a job killed by a pod loss or a stop and resubmitted) is reissued up to 2 times **on the same seed** and never counts as evidence; a job killed because its arm stopped (`killed`) is not reissued and is ignored.
  - *Decision (controller ruling R-B on the re-review): an infrastructure reissue keeps the seed, since nothing about the run failed and the seed block (§8.3) is then kept. `results.jsonl` lines carry the attempt number the scheduler gave the job, so a failed and an ok result on one (arm_id, seed) are two records, not a conflict. Only a training-failure retry moves the seed. Its cost: the retried slot runs on a seed no other arm of the group ran, so it is left out of pairing (§8.3) and of pruning comparisons (§4.4). A training-failure retry on an anchor therefore drops that base seed from every comparison of its group with that anchor.*
  - *Decision: 1 retry, because first retries failed 61 of 62 times on acrobot (W2 §3.5), so more retries buy nothing, and an anchor is protected by the halt rule below instead of by extra retries. No retry after `non_finite`, because the guard's diagnosis is the output and a fresh seed did not clear the failure.*
- **An arm with ok seeds is ranked on them** and flagged `seed_failures`. An arm becomes `failed` only at the rung's last checkpoint (`k = seeds_per_rung[rung]`), after that checkpoint's storm check, when it has no ok seed at the rung; never on the arrival of a result. So whether an arm fails or its group halts first does not depend on arrival order.
- **Failure storm, per checkpoint.** At checkpoint `k` (§4.4: every live anchor has finished all its slots of the rung, every other live arm its slots `0 .. k-1`), the arms counted are the group's arms with a result on slot `k − 1`, the level the checkpoint completes; call their number `n`. The group halts when `n >= storm_min_results` and the number of them with a training failure (`training` or `non_finite`) on that slot is at least `max(storm_min_failures, ceil(storm_share × n))`. The count is per slot, not cumulative over the rung. It counts arms, not results, so one arm that fails every attempt is that arm's failure and not a storm. Every live arm of the group becomes `halted`: a declared state, not a prune and not a failure. Its in-flight jobs stop being live.
  - *Decision (changed by review 1; controller rulings R-C and R-D on the re-review): checked at checkpoints, per slot, with a floor of 3 failures. A check on every failure halts or not depending on whether the failures arrived before the ok results; a cumulative count over the rung lets isolated failures on different slots add up; and without the floor, 2 failures among 8 arms (25%) halted an 8-arm group with probability 0.44 over a sweep at a 5% failure rate. The cost is that a storming group finishes one seed level before it halts.*
  - *Decision: `storm_share = 0.25`, `storm_min_failures = 3`, `storm_min_results = 8`. An arm has a training failure on a slot when its first attempt there fails, with probability `p` per run, so the failing arms at a checkpoint of `n` arms are Binomial(`n`, `p`), and the group halts at `max(3, ceil(0.25 n))` of them or more. Computed for this document, per checkpoint level, and per sweep assuming 10 independent levels (2 + 3 + 5 slots, a group that runs all three rungs):*

    | arms `n` (halt at) | `p` = 1%: per level | per sweep | `p` = 5%: per level | per sweep | `p` = 56% (acrobot): per level |
    |---|---|---|---|---|---|
    | 8 (3) | 5.4 × 10⁻⁵ | 5.4 × 10⁻⁴ | 0.0058 | 0.056 | 0.92 |
    | 20 (5) | 1.4 × 10⁻⁶ | 1.4 × 10⁻⁵ | 0.0026 | 0.025 | 0.999 |
    | 65 (17) | 1.2 × 10⁻¹⁹ | 1.2 × 10⁻¹⁸ | 1.4 × 10⁻⁸ | 1.4 × 10⁻⁷ | 0.9999997 |

    *Acrobot: 121 of its 214 runs failed in the sweep (60 of 152 first attempts and 61 of 62 retries, W2 §3.5), 56%. Its rung-0 group has 65 arms (with Task 16's `own_success` arms), so the first checkpoint counts 65 and halts at 17 failures: with `p` = 0.56 the probability is 0.9999997, and 0.989 even at the 39% first-attempt rate (recomputed for 65 arms with `scipy.stats.binom`). Acrobot therefore halts at its first checkpoint, after one seed of each of its 65 arms. The sweep had one failed arm outside acrobot in about 3,900 runs, far below 1%.*
  - *Decision: a halted group stays halted for the sweep. A fix changes the run settings and so the arm ids, so resuming it is a new sweep.*
- **Anchor failure.** A group whose `uniform` arm has no ok seed at the rung's last checkpoint is halted with the cause `anchor_failed`. This replaces the anchorless-group path (`scheduler.py:428-443`).

### 4.6 Allocation (R10)

No AUC enters the choice of the next job. Jobs are ordered by:

1. resubmitted in-flight jobs (jobs that were running when the sweep stopped), always first, as now (`scheduler.py:351-360`);
2. rung, lowest first (it gates promotions);
3. protected arms first: every seed slot of every live protected arm at the rung is issued before any slot of a non-protected arm at that rung (R10: "controls get their full seed count before any arm in their group is compared against them");
4. seed level: every arm gets its `k`-th seed before any arm gets its `k+1`-th;
5. the group with the fewest jobs issued at that rung;
6. a random priority, `decision_rng(tie_seed, "allocation", group, rung, arm_key)`.

- *Decision: a round-robin over groups by seed level, not a normalised UCB. A sweep that is stopped early then has every arm of every group at the same seed count, which is the state a paired analysis needs, and the anchors are never behind (defects 4, 19, 24). The cost is that no arm is explored ahead of another; the audit found the exploration bonus did harm and no good.*
- *Decision (changed by review 1, R10): every anchor slot of a rung is issued before any other slot of that rung, not merely first within each seed level. R10 asks for the controls' full seed count before any arm is compared against them; with anchors first only per level, `uniform` could lead a pruning comparison with 2 of its 3 seeds. Issuing the anchors' slots first costs no jobs in total and delays the rung's other arms by those few jobs. Pruning checkpoints (§4.4) wait for the anchors' last slot as well.*
- Invariants: (a) in issued slots, no non-protected arm at a rung has a slot issued while a live protected arm of its group at that rung has a slot not yet issued; (b) no arm is compared against an anchor with fewer finished seed slots than itself: a checkpoint waits for every anchor slot of the rung, and a promotion waits for the whole rung.

### 4.7 Group states (R13)

`Scheduler.group_states()` reports each group as `complete` (on its last rung, nothing pending or running), `partial` or `halted`, with the ok seeds per arm. The report uses it (§8.1).

### 4.8 The decision log (R12)

Every promotion, prune, arm failure and halt appends one record to `decisions` in `scheduler.json`: group, rung, reason, quota and its base, each candidate's score, ok seeds and seed failures, the tied set, who was promoted and who was stopped, the methods and score families coverage left out (§4.3), the duplicate classes found (§5.8), `tie_seed` and the result count at that moment. Each stopped arm also carries its `stop_reason`. Records name arms by `Arm.label()`, the name the report and the analysis use; the selection works on `arm_key` (canonical JSON) and the scheduler maps keys to labels when it writes the record.

- *Decision: the log lives in `scheduler.json`, not in a second file, because the state file is already written atomically with every change, so the log can never disagree with the statuses.*
- Reason classes: `evidence`, `tie_draw`, `no_evidence`, `no_selection`, `dominated`, `failure`, `halt`.

### 4.9 Persistence

`state_dir=None` keeps a scheduler in memory, for simulations and property tests (the W2 replay had to patch the writes out). With a directory, behaviour is as now: append the result, then save the state.

**The tie seed on resume (review 1, worst case 8).** `SWEEP_TIE_SEED` set to a value other than the saved `tie_seed` refuses to start (exit code 2), with a message naming both values. Unset, the saved value is used. A silent change would draw every later decision from another generator, and the log would no longer reproduce from the state.

### 4.10 Tests (W2 §8)

All from the audit's list, with Hypothesis where it says "property": permutation invariance, rename invariance (on `select` and on the whole scheduler), all-zero group, all-zero rung 1 with expansions, tie-break determinism, lucky seed, leader regression, minimum seeds, prior does not shrink, promotion ignores variance, monotone, allocation scale invariance, anchors first, retry parity, failure storm, failed seed with ok seeds, quota base, key stability, decision-log completeness, replay equals state (by a hand replay and through `Scheduler.load`), and the fairness simulation. Added by review 1: pruning independent of arrival order, means independent of summation order, priorities independent of the other candidates, coverage within the quota and the planned budget, duplicates counting once for coverage, the tie seed refused on resume, and both reissue paths of a seed.

**The fairness simulation** runs synthetic sweeps in memory: 4 methods × 6 arms in one group, each method with the same six score settings, AUC = quality × rung gain + seed block + noise, and exactly 0 when quality × rung gain is 0 (so an all-zero rung is all zero, and reaches the `no_evidence` rule). Results arrive one at a time from a pool of jobs in flight, in an order the test can permute, and the simulation can inject failures (an isolated training failure, a failure storm, infrastructure failures).
- With equal qualities, each method's share of finalists is within 0.10 of one quarter, for the arm list and for the list reversed.
- With an all-zero first rung, every method reaches rung 1 in every sweep.
- The best arm (true quality 0.9 against 0.2–0.6) reaches the final round in at least 85% of sweeps. *Decision: 85%. A throwaway simulation of the promotion and pruning rules (48 arms, no expansions) gave 94% over 2,000 sweeps; the margin allows for the test's smaller sample and its different arm set. If the test measures less, the plan says to stop and report, not to lower the bar.*

### 4.11 Global invariants

These hold for the whole scheduler, not for one function, so each is tested at the scheduler level (a `Scheduler` or a simulated sweep), besides any unit test. The plan names the tests; its Review Focus repeats this list.

| # | Invariant | Pinned by (plan task) |
|---|---|---|
| G1 | No decision (promotion, prune, failure, halt, the order of jobs aside) depends on arm order, arm names, result arrival order, dict or set iteration order, or float summation order. | arm order: `test_survivors_do_not_depend_on_the_order_of_the_arm_list` (4). Names: `test_renaming_methods_leaves_each_methods_share_of_finalists_unchanged` (7). Arrival: `test_pruned_set_does_not_depend_on_arrival_order_within_a_rung` and its property form `test_pruned_set_is_the_same_for_any_arrival_order` (5); `test_no_decision_depends_on_result_arrival_order` (27). Hash order: `test_no_decision_depends_on_the_hash_seed` (27). Summation: `test_mean_score_does_not_depend_on_summation_order` (1) and `test_a_bucket_does_not_flip_with_arrival_order` (27). |
| G2 | Every decision is reproducible from (state, `tie_seed`). | `test_tie_seed_and_decisions_survive_save_and_load`, `test_a_resumed_sweep_does_not_draw_again`, `test_a_changed_tie_seed_on_resume_is_refused` (4); `test_resume_through_load_equals_an_uninterrupted_run` (7); `test_every_promotion_is_recomputed_from_its_record` (27). |
| G3 | Every stopped arm has exactly one logged reason, and it is consistent with its decision: `cut_evidence`, `cut_tie_draw`, `cut_no_evidence`, `dominated`, `failure` and `halted` belong to decisions of reason `evidence`, `tie_draw`, `no_evidence`, `dominated`, `failure` and `halt`. | `test_every_stopped_arm_has_exactly_one_logged_reason` (7), with isolated failures and a failure storm injected. |
| G4 | Coverage never takes a sweep over its planned budget: coverage fills places within the quota (§4.3), and the ladder plans with `ceil(n / eta)` winners, unchanged. | `test_coverage_fits_within_the_quota_and_records_what_it_left_out`, `test_a_large_group_covers_every_method_and_family` (1); `test_an_all_zero_sweep_uses_exactly_the_planned_totals` (7); `test_no_sweep_exceeds_its_planned_budget` (27). |
| G5 | Anchors are never behind (§4.6 invariants a and b). | `test_anchors_are_never_behind`, `test_no_arm_is_compared_against_an_anchor_with_fewer_seeds` (6); `test_anchors_are_never_behind_in_a_whole_sweep` (27). |

G4 counts jobs without retries: the ladder has never priced retries, and the budget guard's `can_start` (`sweep/budget.py`) refuses any job, a retry included, whose spend would pass the cap.

## 5. The methods (W4 §11)

### 5.1 Rank weighting (defects 9, 12)

- **Ties.** `BaseScore.probs` ranks ties in input order (`scores/base.py:173-176`). Fix: tied values share their average rank, so equal scores get equal probability and an all-equal score gives a uniform draw.
- **Temperature.** `beta = 0.1` (`scores/base.py:140`) gives `rank^-10`: the top slot takes 99.9% of the rank weight at any table size.
  - *Decision: `beta = 1.0` (weight `1/rank`). At 1,024 distinct scores the top slot then takes 13.3% and the effective pool, exp(entropy), is about 182 slots; at 16 it takes 29.6%. `beta = 0.5` still gives 61% to one slot. PLR's 0.1 was set for a few hundred levels with a staleness term, not for a table that must keep many starts in play.*

### 5.2 `buffer_scored` and the slot table (defect 9)

Now: promotion runs every update (`methods/_slots.py:141`, `methods/buffer_scored.py:83`), replaces the slots with the lowest draw probability (`_slots.py:273-276`), a drawn slot gets the lowest staleness weight (`buffer_scored.py:158-159`), and a new slot gets a stamp of 0 (`buffer_scored.py:180`).

- **Interval in episodes.** Promotion runs when `promote_every_episodes × task.max_steps` vector steps have passed since the last one, read from the step counter.
  - *Decision: 2.0 episodes, for the slot table and for the population plan (§5.3). An episode in flight at a replacement is stale; the next one from that slot is fresh and lasts at most `max_steps`; so two episode lengths are the shortest interval that gives every env one full, fresh episode. It applies to `visited_count` too, which shares the table and lost up to 32% of its outcomes (W4 §5).*
- **What is replaced.** A slot is eligible once it has 3 fresh outcomes since it was filled (`min_count`, the count `buffer_scored.py:133-135` already keeps), whatever its trust. When the score is informative (§5.3: at least 2 trusted slots and the spread test passes), the eligible slots go lowest score probability first, ties at random. When it is flat or untrusted, §5.3's exploratory replacement applies: a random choice of the eligible slots, by `ctx.gen`. Either way the number replaced is `min(ceil(promote_frac × ic_capacity), eligible)`, the 10% of today; the staleness term no longer chooses. A slot therefore lives for at least 3 of its own episodes.
  - *Decision (changed by review 1, worst case 2): eligibility by outcome count, not by trust. Only trusted slots being replaceable would freeze the table after the first fill under a score that never trusts, which is the freeze of defect 10 moved into `buffer_scored`.*
- **New slots** get the current episode count as their stamp.
- Logged: mean slot lifetime in episodes.

### 5.3 A flat or untrusted score (defect 10)

Now: `ball` and `genetic` do nothing when the spread test fails (`methods/proposal.py:113-115`, `188-190`); `walk` has no spread test and culls a random 80% (`methods/walk.py:71-78`); under an untrusted score all three freeze, because `_ranked` lists trusted slots only (`methods/_population.py:222-235`).

**Proposed rule, the same in `ball`, `genetic` and `walk`.** A score is *uninformative* at a plan when fewer than 2 slots are trusted, or the spread test fails (`_population.py:238-246`). The plan then does **exploratory replacement**: it replaces a random 10% of the slots that have at least one fresh outcome, with children of uniformly drawn parents, made by the method's own proposal at its widest setting (`r_max`, `sigma_max`, a walk).

*Decision: exploratory replacement at 10%, because:*
- *freezing makes the arm plain PPO on a fixed sample, which is what 20% of `ball` runs were (W4 §2) and what the duplicate detector exists to catch;*
- *culling 80% at random, as `walk` did, destroys the measurements the score needs to become informative;*
- *with no information, the only justified move is a neutral one that keeps most of the population measurable while still moving starts, so that a first success can appear;*
- *10% is the fraction the slot table already replaces per promotion.*

Targets are chosen by outcome count, not by trust, so a flat score and an untrusted score behave identically. Each plan is counted by its kind (`score`, `explore`, `skipped`), with one counter per cause (W4 §11, instrument 3: "plans attempted against plans executed, and the reason a plan was skipped"):
- `explore`, because fewer than 2 slots are trusted (`untrusted`) or because the spread test failed (`flat`);
- `skipped`, because fewer than 2 slots have a fresh outcome (`too_few_measured`) or because the score plan returned no targets (`score_plan_empty`).

The three methods also report `trusted_share`, trusted slots over K (W4 §11, instrument 2). Their draw is uniform over the population, so they report no draw concentration (§6).

For `buffer_scored`, a flat or untrusted score gives a uniform draw over the table (it already does for softmax scores; §5.1 makes it true for rank scores), and its replacement follows §5.2.

**Plan interval.** `update_every = 20` iterations (`_population.py:47`, `:164`) becomes `plan_every_episodes = 2.0` (§5.2).

### 5.4 `own_success` (defect 11)

Now: a trajectory is captured when the episode reached reward (`methods/own_success.py:206-211`), capture stops at 16 (`:168`, `:206`), and only `order="uniform"` ran (`sweep/arms.py:150`).

- **Capture on success.** `Outcomes` gains `first_success_step`. An episode is captured when it succeeded; its states up to the first success are stored, tagged with steps-to-success.
- **Refresh.** When the table is full, a new successful trajectory replaces the oldest one, at most one per 2.0 episode lengths. The slot versions bump, so stale outcomes are dropped as for any table.
- **`frontier`** becomes a third rung-0 arm of the method.
- With §5.1, `steps_to_reward` no longer collapses the draw to one state.

### 5.5 `phased` (defect 11)

Now: the switch is permanent on the first reward of any env (`methods/phased.py:143-149`).

**Rule.** Switch when the inner `own_success` holds at least 4 trajectories and at least 2.0 episode lengths have passed.
- *Decision: 4 trajectories (a quarter of the table) of real successes. A dense reward at step 1 and a single fluke no longer switch. The method cannot switch at once.*
- *Decision: if no success ever comes, the method stays in its first phase, and that is reported (`never_switched`). An exploit phase with nothing stored would be plain PPO, so "never" is the correct outcome there, and it is declared instead of hidden.*
  - As built, "reported" is `results/derived.py`'s `inert`: True for a `phased` run whose logged `method/phase` is 0 (and for an `own_success` run with `method/trajectories` 0). The dashboard export surfaces it as `inert_share`. No key named `never_switched` exists.

### 5.6 Side models (W4 §11.6)

- **Trust.** `SuccessClassifier` reads trust from a table that `forget` zeroes (`scores/side_models.py:174-175`, `:214`). Fix: a flag set at the first recorded success and never cleared.
- **Features.** The module asks for scaled features (`side_models.py:5-7`) and gets raw ones (`train.py:638`). Fix: the side-model base standardises with a running mean and variance (`ppo/normalizer.py`), for the classifier and RND.
- Logged: each side model's loss, NaN before its first training step: the classifier, RND and `step_distance` (W4 §11, instrument 6). `step_distance` is trained by `observe_transitions` (`side_models.py:379-401`) inside `visited_count` with `count="embedding"`, which reports it as `side/loss` next to the `side/wall_ms_per_update` it already reports (`methods/visited_count.py:153-161`).

### 5.7 The contact check (W4 §11.7)

Now: every offer runs `task.is_valid` on every env (`methods/visited.py:86-88`), which for `arm` and `claw` is a CPU contact pass in chunks of 128 (`tasks/arm.py:163-169`, `tasks/contacts.py:10`, `:53-60`).

Fix: offers use a cheap check (`tasks/base.py` `cheap_valid`: finite and inside the start box, or the task's own `CheckedCheaply.cheap_valid` hook when it has one). The full check runs where a state becomes a start: at promotion into the slot table, and at the draw for `visited`, with a bounded redraw and a fallback to the task start. `VecEnv` already validates every start (`sim/env.py:242`).

The regression test counts full checks per offer (zero), not seconds.

- **The `CheckedCheaply` hook.** `ramp` uses it: its `is_valid` pads the start box along the track, because its soft end stops accept a cart slightly past the joint range, and the plain box would drop such states. Its `cheap_valid` is that simulator-free padded `is_valid`.
- **Invariant:** for every task, `is_valid ⇒ cheap_valid`: the cheap check is never stricter than the full one. `test_the_cheap_check_is_never_stricter_than_the_full_check` (`tests/tasks/test_canonicalize.py`) enforces it.

### 5.8 Duplicate training and inertness (defect 13)

- **Fingerprint.** `train.run` hashes the per-iteration policy loss, value loss and curriculum return into `RunResult.train_fingerprint`.
- **Before every cut** the scheduler groups the rung's ok results by (seed, fingerprint). Arms that share a fingerprint on every seed they have in common form a duplicate class, written into the decision record and the report.
  - *Decision: flag, do not remove. Duplicates tie exactly, so the draw treats them equally, and removing arms at this point would be a second selection rule. One use is made of the classes (review 1, worst case 6): in stratified coverage a class counts as one candidate (§4.3), so coverage is not spent on replicates. Outside the coverage passes, members are ordinary candidates.*
- **Before analysis**, the same function fills `res_duplicate_training`, and the analysis prints the count.
- **Inertness tests.** For every method that takes a score: an informative score gives a different start distribution from a flat one, and two different scores give different starts.

## 6. Measurements

- **First success (defect 20).** `RunResult.reached_reward` and `steps_to_first_reward` count the step-0 eval (`train.py:736-741`, `:748`). They become `reached_success` and `steps_to_first_success`: the first eval after step 0 with eval success above 0. `RunResult` also gets `success_at_start` (the step-0 eval) and `best_success` (the highest later eval), which the gate reads (§9.1). They are reported, never ranked on.
- **Resets by source (defect 21).** A `ResetLedger` on the method context counts each reset as `task` (the `p_task` draw), `pool` or `fallback` (the pool could not serve it). `mix_task_start` (`methods/base.py:140-169`) and the pool-empty paths write to it. Logged per iteration: the three counts and `resets/task_share = task / (task + pool)`, which must match `p_task`.
- **A churn-proof wasted-reset measure.** `ic/never_succeeded_share` is a per-slot bit cleared on replacement (`_population.py:192`, `:357`; `_slots.py:240`, `:283`). It is replaced by episode counts from the ledger: the success share of full episodes by start source (`episodes/pool_success`, `episodes/task_success`), and the cumulative `resets/wasted_share = 1 − pool success share`. Episodes cannot be reset by a replacement. `RunResult.ever_succeeded_share` becomes `pool_success_share`.
  - *Decision: an episode-level share, not a per-start share, because a start's identity ends when its slot is replaced, and any per-start measure inherits the churn. It also gives every method, plain PPO included, the same measure on task-start episodes.*
- **`visited`** gets the same episode measures through the ledger; its draws keep ic id −1 (`visited.py:124-126`).
- **Sampling entropy.** It is a constant for the population methods (`_population.py:185-188`). It leaves the method contract. Methods with a non-uniform draw log `effective_pool_share` (exp of the draw's entropy over the pool, divided by the pool size) and `max_draw_prob`.
- **`trusted_share`, per method** (W4 §11, instrument 2), as built:
  - `buffer_scored`: the share of filled slots it trusts, which needs both the score's trust and `min_count` fresh outcomes since the slot was promoted (`methods/buffer_scored.py` `_trusted`);
  - `ball`, `genetic` and `walk`: the share of the population the score trusts (`methods/_population.py`);
  - `own_success`: stored states the score trusts over the stored states, and NaN without a score.
- **Wall time (defect 22).** `perf/wall_s` runs from the top of `run()` and includes every earlier eval (`train.py:712`, `:806`). Added: `perf/train_wall_s` and `perf/eval_wall_s`, and both in `RunResult`.

## 7. Training safety

- **NaN guard (defect 14).** Once per iteration, and before each optimizer step, the run checks the observations, rewards, values, losses and parameters. The first non-finite value raises `NonFiniteError` with a diagnosis: what, the iteration and step count, the largest |observation| and its dimension, the largest |qvel|, and the last finite losses, KL, entropy and log-std. The pool records it as `non_finite`; the scheduler does not retry it (§4.5).
  - As built (Tasks 22–23): the guard also acts inside the rollout. `_collect_guarded` (`train.py`) turns a `ValueError` raised mid-rollout into `NonFiniteError(what="obs")` when the env's current observation is non-finite. `ppo_update` refuses an optimizer step on a non-finite gradient norm (`what="gradients"`).
- **Optimizer steps (defect 18).** `ppo_update` already returns `n_minibatches` (`ppo/update.py:184`). Added: cumulative steps taken and planned, both in `RunResult`, a per-arm column in the report, and a group flag when the arms' mean step shares differ by more than 1.5×.
  - *Decision: report and flag; do not equalise. Whether to match steps or change the KL policy is investigation I5's decision.*
- **KL policy (defect 17).** `PPOConfig.kl_policy`: `stop` (the current rule, the default), `adaptive_lr` or `off`. *Its value for the next sweep is deferred to I2 and I5.*
  - `adaptive_lr` follows rsl_rl 5.5.2 `rsl_rl/algorithms/ppo.py` `update()`, lines 253-256, as cited in `ppo/update.py`: the rate a minibatch's KL sets applies to that minibatch's own step, a KL of exactly 0 does not raise it, and the KL thresholded is the k3 sample estimate, not rsl_rl's analytic Gaussian KL, so the schedule approximates rsl_rl's.
- **Action cost (defect 17).** The six task modules hard-code `_ACTION_COST = 0.01` (for example `tasks/pendulum.py:42`). It becomes the task setting `action_cost`, default 0.01, so I2 can run without it.

## 8. The analysis pipeline

### 8.1 The sweep's own report (defects 8, 24)

- `provisional` is set unless every group is `complete`. Now it only needs one group with 2 common seeds (`sweep/report.py:341-351`, `:378`).
- Each group carries its state. Complete groups are ranked. Partial and halted groups are listed, not ranked, and stay out of the overall score.
- Arms pruned on the final round are listed in their group's table with their status and stop reason. Now only live arms are ranked (`report.py:385`).
- **Seed policy.** There is no group-wide common count (`report.py:406`). Each arm is scored on all its ok seeds.
  - *Decision: all ok seeds, because the allocation gives every arm of a complete group the same seeds, so a common count would only ever truncate to the arm with a failed seed. An arm short of seeds is flagged.*
- New tables: stops per group, method and reason (R12); duplicate classes; optimizer steps per arm.
- **As built (Task 9, controller rulings; `sweep/report.py`, module docstring):**
  - `report_format` is 2.
  - An arm with fewer ok seeds than the anchor is shown but not ranked, which is stricter than flagging it.
  - A complete group whose `uniform` anchor is short of its planned final seeds is listed as "complete, not ranked".
  - A report with an `error` ranks nothing.
  - The overall table is split by `n_tasks`, the number of groups a configuration's score counts, since rows with different counts are not comparable.
  - Ranks and normalised scores are descriptive: no test of differences is made at 5 seeds (§8.3).
  - `optimizer_step_imbalance` is checked over the ranked arms only.

### 8.2 The cross-check (defect 23)

The report's arm rows carry `arm_id`. `cross_check` matches on it, and a report arm with no leaderboard row, or the reverse, is a problem line (now a `continue`: `results/analysis.py:578-580`). A report without `seed_policy` is answered with one problem line, "not comparable", so the old sweep's report cannot produce a false match.

As built (Task 25), the checked exception rules, as `check_against_report`'s docstring (`results/analysis.py`, called by `cross_check`) states them:
- the leaderboards may hold several rounds: each report group is compared at its own rung, rows above that rung are a problem, rows below it are not compared;
- a report row with no ok seed, and at the final round with authoritative statuses a row that is not live, must have no leaderboard row;
- `normalised` is compared only where the report ranks the arm;
- the order is checked only in complete, ranked groups of a report without an `error`, as tie blocks;
- the statuses `not comparable` and `nothing compared` (no problem, but no arm compared) both block publishing: only `match` and `not checked` can be published (`results/questions.py`).

### 8.3 Paired statistics and power (defects 24–26)

- **The leaderboard** scores each arm on its own ok seeds and compares it with `uniform` on the seeds they share (`analysis.py:428` now truncates the whole group).
- **Pairs (review 1, worst case 7).** Two arms are paired on base seed (`seed % 1000`). An infrastructure reissue keeps its seed (§4.5), so only a training-failure retry (seed ≥ 1000) lies outside the seed block of the other arm's run, and a pair is kept only when both sides ran the same seed: both on the slot's own seed, or both retried on the same base with the same attempt. Every other pair on a base is left out and counted (`n_excluded_retries` on the row).
- **The test** is an exact paired sign-flip test on the per-seed differences. `raw_diff_vs_uniform` is now that paired mean difference (the same value as `mean_diff_vs_uniform`).
- **The final-round normalisation scale** (Task 26) is set by, and given to, the arms with at least as many ok seeds as `uniform`, the same set the report ranks; an arm short of seeds has `normalised` None.
- **Power is stated with every verdict:** the smallest two-sided p the seed count can reach (2 / 2ⁿ) and the simulated power.
  - With 5 paired seeds the smallest p is 0.0625, so at 0.05 the test cannot reject. **The sweep's own final round therefore gives no "better" or "worse" verdict.** It reports the paired difference and says so.
  - *Decision: a verdict needs at least 8 paired fresh seeds (confirmation, I7). A throwaway simulation of the test gave power 0.94 at 8 seeds for an effect of 1.5 sd of the differences, 0.65 for 1.0 sd, and a false-positive rate of 0.043.*
- **The dashboard keeps working unchanged (D3).** A row below 8 paired seeds gets the existing verdict `not tested` (`results/common.py:19`), one of the verdicts the dashboard already knows (`dashboard/app.js:26-28`), with the reason in a new column `verdict_reason` ("k paired seeds, 8 needed"). The leaderboard keeps every column the dashboard reads: those `dashboard/datasets.py:1153-1178` joins (`rank`, `k`, `normalised`, `raw_diff_vs_uniform`, `prob_improvement`, `p_bh`, `verdict`, `evidence`, `statuses`), and `iqm_k`, which `dashboard/app.js:392-394` and `:458` read from the round-2 leaderboard. Where a dashboard dataset test pins a verdict or a value that this section legitimately changes, the test's value is re-pinned and the change is listed; nothing under `results/dashboard/` changes.

## 9. The learnability gate and the pilot (D1)

### 9.1 The gate

A task group passes when some ok pilot run, plain PPO included, has an eval after step 0 with success of at least 0.02 and at least 0.02 above its own step-0 success.
- *Decision: 0.02 (about 10 of 512 episodes), not "non-zero". The dead acrobot peaked at 3 of 512 (AUDIT §3.15), and ramp_deceptive succeeds 12% of the time untrained (W3 §2), so both a floor and a rise are needed.*
- A group whose pilot meets the storm rule (§4.5) fails with the reason `failure_storm`. The storm is counted per seed level (a base seed), as the sweep counts per slot, not pooled over the pilot (Task 10; `sweep/learnability.py`).
- The verdicts are written to `learnability.json` with the budget, env count and PPO settings they were measured at.

### 9.2 Enforcement

A sweep that is not a smoke run reads `learnability.json` (`SWEEP_LEARNABILITY_FILE`). Without it, it does not start. A task that failed is left out, with a log line. A verdict measured at a longer budget than the sweep's first rung, or with other PPO settings or env count, is stale and the sweep does not start. Task variants (`sweep/arms.py:60-63`) are groups of their own: a variant without a pass is not expanded.

**As built (owner decision D1, 2026-11-29, and the Task 11 rulings; `sweep/main.py`, module docstring):**
- The gate's `budget_steps` may be up to the sweep's **rung-1** per-run budget (`rungs[1]`); the gate is stale only when `budget_steps` is above it. Slow groups (arm_sparse, maze and maze_infeasible learn only by about 24M steps) are therefore promoted at rung 0 by the no-evidence rule (§4.3).
- The sweep adopts the gate file's per-family `num_envs` and `ppo.lr`. Its own calibration supplies only throughput at those env counts, the worker count and overhead, so the inputs it checks against the gate are deterministic and two pods that calibrate differently agree.
- Only the families of admitted groups are adopted.
- A family the pilot planned on the fallback (`calibrated` false in the gate file) stays on the fallback in the sweep.
- A refused gate exits with `EXIT_GATE` (8).
- **Final review I2:** the gate file (format 2) records the commit the pilot ran at (`code_commit`, its `REPO_REF`). The sweep refuses a gate measured at another commit than its own `REPO_REF`. When either commit is unknown (a run off the pod, possibly on a dirty tree) it refuses too, unless `SWEEP_GATE_ANY_COMMIT=1`, which is logged as a warning. A format-1 file is refused.
- Pilot seeds lie in [10000, 11000) (`PILOT_SEED_MIN` in `sweep/pilot.py`), apart from every sweep seed and its retry.

### 9.3 The pilot

A pilot is a fixed list of jobs with no selection: groups × arms × variants × seeds, at one budget. It is a mode of `sweep-run` (`SWEEP_PILOT=<spec file>`), so it reuses calibration, the worker pool, the budget guard and the ledger. `sweep-launch --pilot <spec file>` passes it to the pod.

- *Decision: a mode of the existing entry point and a TOML spec, not a new runner, because the budget cap must hold for a pilot exactly as for a sweep.*
- The pilot arm set is `uniform`, `point`, and one arm of each other method (the population methods and `buffer_scored` with the `random` score, which is always trusted). The arms are built directly from (task, task settings, method, score), not taken from `arm_space("rung0")`, which holds sparse tasks only (`sweep/arms.py:245-246`): the dense groups of I1, I4 and I5 need pilot arms too.
- The same mechanism runs every investigation below: a variant overrides PPO settings or task settings.

## 10. GPU investigations (D2: protocols, not tasks)

Each runs with `uv run sweep-launch --pilot pilots/<name>.toml --cap <USD>` once the plan is done. Run `--dry-run` first: it prints the cost check and creates nothing. The cap is the owner's to set. The plan commits the spec files for I1–I6.

| # | Question | Must establish | Spec |
|---|---|---|---|
| I1 | Why does acrobot go NaN? | Which quantity is non-finite first (the guard's diagnosis) on runs that reproduce the crash: the simulation (\|qvel\|), the reward scale or the update. Then: fix or drop acrobot. | `pilots/acrobot_nan.toml`: acrobot sparse and dense, `uniform` and `ball/random`, seeds 0–2, at the old Round 2 budget |
| I2 | Does plain PPO learn the five "curriculum-only" tasks when it is not starved? | Eval success of `uniform` on arm_sparse, cartpole, maze_coinflip, maze_infeasible and maze_narrow under four variants: default; `action_cost = 0`; `kl_policy = "adaptive_lr"`; both. 5 seeds, at the old final budget. This decides whether AUDIT §4.1 is a curriculum effect. | `pilots/baseline.toml` |
| I3 | Are the dead tasks learnable at any budget? | The gate verdict for the trap mazes and `maze[lanes=5]` at three times the old final budget. Then: redesign or drop. | `pilots/dead_tasks.toml` |
| I4 | Are the dense controls sound? | `uniform` with 5 seeds on arm_dense and pendulum_dense: AUC, and whether success collapses after learning (`best_success` against `final_success`, with the logged largest \|qvel\| per update). | `pilots/dense_controls.toml` |
| I5 | PPO settings per family | `uniform` on each family's dense sibling and one sparse member, at the sweep's env counts, 3 seeds, over the learning rates and the three KL policies; claw and acrobot included. Output: one setting per family, the KL policy, and whether optimizer steps must be matched. | `pilots/ppo_tuning.toml` |
| I6 | The Round 1 budget | From the pilot arm set at the old final budget: per task, the distribution of `steps_to_first_success`. Choose the first-rung budget from it, set it as `budget_steps` in `pilots/learnability.toml`, and run that pilot: it writes the gate file the sweep needs. | `pilots/r0_budget.toml`, then `pilots/learnability.toml` |
| I7 | Confirmation | The AUDIT §4.1 and §4.2 directions on 8 fresh seeds, paired with `uniform`, tested as in §8.3. The spec is written when the arms are known. | — |
| I8 | Which methods are still worth testing | A decision from I1–I7, not a run. | — |

**Note on I1 (Task 22).** On CPU, the acrobot NaN reproduced (`acrobot_swingup_sparse`, `uniform`, 64 envs × 24 steps, 2 seeds): the guard reported `max_abs_qvel=inf`, after \|qvel\| of about 40–70 in the last iterations, with finite losses and KL. That is consistent with a simulation blow-up rather than the update; it is an inference from 2 CPU seeds at small scale, not the sweep's GPU setup, and I1 must confirm it.

## 11. What is not decided here

- The values that the investigations decide: the KL policy, the action cost, the first-rung budget, the PPO settings per family, and which tasks and methods the next sweep runs.
- The dashboard (D3).
- The dashboard's view of a new sweep. **As built (final review C1):** `results/records.py` reads both summary schemas and says which one a run was read with (`summary_values(record).schema`): `v1`, the first sweep's keys (`reached_reward`, `steps_to_first_reward`, `ever_succeeded_share`), and `v2`, the keys `train.run` writes now (`records.SUMMARY_KEYS_V2`, pinned against a real CPU run by `tests/results/test_summary_contract.py`). `arm_rounds` reads each arm-round in its own schema and states it (`summary_schema`); a mix, or an ok run with neither schema, raises. The dashboard's columns named after the old keys carry the v2 values (`reached_success`, `steps_to_first_success`) for a new sweep; renaming them belongs to the results rebuild with the dashboard.
- `step_distance` pairs 8 steps apart (W4 §6) and the 64-step memory of the `visited` ring (W4 §5): the audit reports both as working as designed, and neither is a defect in AUDIT §3.

## 12. Decisions for the owner to check

The owner approved these values; the last column marks each one review 1 changed, with the reason; the review's items are in `docs/superpowers/plans/2026-11-28-sweep-audit-fixes-review-1.md`.

| Decision | Value | Section | Changed by review 1 |
|---|---|---|---|
| Promotion score | mean AUC, alone, as `math.fsum` over values sorted by seed | 4.3 | The summation rule is new (worst case 3): a mean near a bucket boundary could flip bucket with arrival order. |
| Tie tolerance | buckets of 0.005 AUC | 4.3 | — |
| No-evidence threshold | tied set > 0.5 × quota, or all tied | 4.3 | — |
| Stratified coverage | **within the quota**: one arm per method, then one per uncovered score family, then the seeded draw; what does not fit is recorded by method and family; a duplicate class counts as one candidate | 4.3 | Was "quota extended, recorded". The first revision capped the extension (worst case 5); the re-review found the capped extension inflated the plan from 847 to 1,544 final arms and shrank rung 0, against defect 16, so ruling R-A removed the extension. D1's per-method and per-family coverage now holds only where the quota has room; what is left out is recorded (R4). |
| Tie generator | one per arm and decision, from the stored `tie_seed` | 4.3 | Was one per decision, drawn over the sorted candidates (worst case 4): one arm's failure reshuffled every other arm's draw. |
| Minimum seeds to prune | 2, both sides | 4.4 | — |
| When pruning runs | at rung checkpoints, on common base seeds, after the anchors' full count | 4.4 | Was after every result (worst case 1, R10): the pruned set depended on arrival order. |
| Prior | sd 0.20, 2 degrees of freedom | 4.4 | — |
| Seeds per rung | (2, 3, 5), each rung on its own seed range | 4.4 | — |
| Retries | 1 for every arm, on `seed + 1000`; none after a non-finite failure; an infrastructure reissue (up to 2) keeps the seed | 4.5 | The same-seed reissue is new (ruling R-B): it keeps the seed block. A training retry on an anchor drops that base seed for its group. |
| When an arm fails | at the rung's last checkpoint, after the storm check | 4.5 | Was on the arrival of its last result (re-review): arrival order decided whether an arm failed or its group halted first. |
| Failure storm | among at least 8 arms with a result **on the slot a checkpoint completes**, at least `max(3, ceil(0.25 n))` had a training failure there; the group halts for the sweep | 4.5 | Was 25% of at least 8 arms over the whole rung, on every failure. Checkpoints (G1) remove the dependence on arrival order; per slot (ruling R-C) stops isolated failures on different slots adding up; the floor of 3 (ruling R-D) brings an 8-arm group's chance halt at a 5% failure rate from 0.44 to 0.056 per sweep. Acrobot (56% of runs failed, 65 arms) still halts at its first checkpoint with probability 0.9999997. |
| Cross-group allocation | round-robin by seed level; **every anchor slot of a rung first**; resubmitted jobs before everything | 4.6 | Anchors were first only within each seed level (coverage gap 4, R10). |
| Tie seed on resume | a different `SWEEP_TIE_SEED` refuses to start | 4.9 | New (worst case 8). |
| Decision log | in `scheduler.json`, arms named by label | 4.8 | — |
| Rank temperature | beta 1.0 | 5.1 | — |
| Plan and promotion interval | 2.0 episode lengths | 5.2 | — |
| `buffer_scored` replacement | slots with 3 fresh outcomes are eligible whatever their trust | 5.2 | Was trusted slots only (worst case 2): an untrusted score froze the table. |
| Flat or untrusted score | exploratory replacement of 10%, in `ball`, `genetic`, `walk` and `buffer_scored` | 5.2, 5.3 | `buffer_scored` added (worst case 2). |
| `phased` switch | 4 stored successes and 2.0 episode lengths | 5.5 | — |
| Duplicates | flagged, not removed; one candidate for coverage; both `visited_count` variants kept | 3, 5.8 | The coverage use is new (worst case 6). |
| Wasted-reset measure | episode-level, by start source | 6 | — |
| Pairing | on base seed; a retried slot pairs only with the same seed | 8.3 | New (worst case 7). |
| Verdicts | none from the sweep's 5 seeds; 8 paired fresh seeds; below 8 the verdict is `not tested` with a reason column | 8.3 | The wording is new, so the dashboard, which is out of scope, still reads it. |
| Gate threshold | success 0.02, and 0.02 above step 0 | 9.1 | — |
| Pilot | a mode of `sweep-run`, TOML spec; arms built from (task, method, score) | 9.3 | The arm construction is new (feasibility 3): dense pilot groups had no arms. |
