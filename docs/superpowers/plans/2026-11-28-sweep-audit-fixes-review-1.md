# Independent review 1 of the sweep audit fixes design and plan (Opus 5.5, 2026-11-28)

The reviewer checked every spec citation (all correct) and about 120 plan citations (4 wrong), and confirmed 17 pyright errors. Every item below must be resolved, by fixing the documents or by an explicit reasoned decision in the spec.

## Coverage gaps

1. **W4 §11 instrument 6:** add the `step_distance` side-model loss to Task 18, which logs only the classifier and RND.
2. **Plan skip reasons:** Task 15 counts `plans_skipped` only. Add a reason counter per cause (spec §5.3; W4 instrument 3).
3. **Trusted share:** add it to ball, genetic and walk too (W4 instrument 2). Task 20 covers only buffer_scored, visited_count and own_success.
4. **R10:** controls must have their full seed count before any arm is compared against them. Spec §4.6 gives anchors only equal seed levels, and pruning can use `uniform` as the leader at 2 seeds. Either issue every anchor seed of a rung first, or state the deviation in the spec.
5. **Rename invariance is tested only on `select()`** (Task 1). Add a scheduler-level rename test, or a Task 7 check that each method's share of survivors is unchanged when the arm keys are permuted.

## Weak tests

1. **Task 7's all-zero sweeps are not all-zero.** `run_sweep` computes AUC as `clip(q·0 + block + eps)`, so `gains=(0.0, …)` gives about half the runs a positive rung-0 AUC. The `no_evidence` path is never reached. Fix: AUC is exactly 0 when quality·gain == 0.
2. **Task 7's decision-log test has a tautology:** `sum(Counter(...)) == len(stopped)` is always true. The simulation also injects no failures. Assert instead that each decision's reason class equals the `stop_reason` of the arms it stops, and inject a failure storm and isolated failures.
3. **Replay equals state is tested only through a hand loop.** Add a test where an earlier `scheduler.json` plus the full `results.jsonl` goes through the real `Scheduler.load` / `_replay_results` path, and the snapshot equals an uninterrupted run.
4. **`make_ctx` hard-codes `manual_seed(0)`** (`tests/methods/conftest.py:33`), so the "random" tests in Task 14 (`seed=s`) and Task 15 (`seed=seed`) get identical generators. Add a `seed` parameter to `make_ctx`.
5. **Task 14 `test_no_trusted_slot_replaces_nothing`** locks in a new freeze (see missed worst case 2).

## Wrong citations

- Spec §4.3 says "12 score families"; under its own definition (family = `arm.score`) there are at most 10.
- Task 25: `arm_rounds` is at `analysis.py:216-261`, `_arm_round_row` at `:153-215`, and the id-uniqueness check at `:128-133` is inside `_one_run_per_seed` (`:114-152`). `_entry` starts at `:374`.
- Task 16: the own_success plans are at `arms.py:156-159`, inside `_score_plans` (which starts at `:148`). Lines `:140-146` are `_visited_count_plans`.

## Missed worst cases

1. **Pruning depends on arrival order.** `dominated()` runs after every result, on whatever has arrived, and methods heavy on side models are slower. Comparisons are unpaired despite the seed block effect. Fix: check domination only when every live arm of the group has its k-th ok slot, and compare on common base seeds. Test: permute the arrival order within a rung and assert the same pruned set.
2. **New freeze in buffer_scored (§5.2 / Task 14).** Only trusted slots are replaceable, so an untrusted score never changes the table after the first fill. Fix: a slot is eligible after 3 fresh outcomes, and §5.3's random 10% applies under a flat or untrusted score.
3. **Floating-point bucket flip.** The order in which values are summed into the mean is arrival order, so a mean near a multiple of `tie_tol` can flip bucket. Fix: `math.fsum` over values sorted by seed, and test it.
4. **One arm's failure reshuffles everyone's draw.** A tie priority taken from the position in the sorted list changes when one candidate drops out. Fix: each arm's priority = `decision_rng(tie_seed, group, rung, arm_key)`.
5. **Budget blow-up.** `extended_by` has no cap, and the ladder's sizing assumes `ceil(n/eta)` (`ladder.py:55`). More survivors also means more `final_expand` dense copies. Fix: count the extension in `_plan_rungs`, and test the job and step totals of an all-zero sweep.
6. **Replicates soak up coverage.** Under a flat score, score arms of the same method are exact replicates. Fix: one duplicate class counts as one candidate for coverage.
7. **Retries break the pairing.** A retry seed of `1000j + base` lies outside the anchor's seed block. Fix: `paired_diffs` keys by base seed (or excludes retried slots), with a test.
8. **A changed tie seed on resume.** If `SWEEP_TIE_SEED` differs from the saved `tie_seed`, refuse to start, with a test.

## Feasibility

1. **`NonFiniteError`:** Task 3 calls `NonFiniteError("nan in obs")`, and Task 22 changes the constructor to take a Mapping. Fix the final signature in Task 3.
2. **`ppo_tuning.toml`:** its strict xfail needs only `kl_policy` (Task 23), so it XPASSes and fails the gate. Remove the mark in Task 23.
3. **`pilot_arms` comes from rung-0 arms, which are sparse only** (`arms.py:245`), yet dense_controls, ppo_tuning and acrobot_nan use dense groups. Build pilot arms directly from the method and score.
4. **`make_outcomes` lives only in `tests/scores/conftest.py`;** Task 13's tests are in `tests/test_reset_ledger.py`. Move it to `tests/conftest.py`.
5. **Task 7 is under-specified.** `run_sweep` needs failure injection, and `_fresh_from(saved)` must start from the original rung-0 arms, not the saved arms with expansions.
6. **Decision records mix two key types:** `Selection` returns `arm_key` (canonical JSON), while the tests compare against `label()`. State in Task 4 that decision records hold labels.
7. **Task 26 changes the leaderboard verdicts the dashboard reads** (`datasets.py:1160-1174`). Say how `test_dashboard.py` failures are handled without touching the dashboard's look: update the dataset-shape tests only, and re-pin values.

## Contradictions

- **Spec §4.6 against Task 6:** the spec makes resubmitted in-flight jobs the first sort key, and Task 6 omits them.
- **Spec §4.3:** the "12 score families" count conflicts with its own definition (above).

## Added by the controller (owner request, 2026-11-28)

**Task 28 (before the final task):** audit unnecessarily slow tests.
- Inventory every `slow`-marked test, plus the slowest unmarked tests (`pytest --durations`), with their times.
- Classify each: is the expense the behaviour under test (convergence, the full pipeline, GPU kernels), or incidental setup?
- Rewrite each incidental one with a small fixture or fake: keep the assertions, and prove the test still fails on broken code (mutation).
- Keep one end-to-end check per expensive path, marked `slow`.
- Report the before and after times.
- The final review runs the slow suite once, after this task.

## Resolution (2026-11-28)

Spec = `docs/superpowers/specs/2026-11-28-sweep-audit-fixes-design.md`; plan = `docs/superpowers/plans/2026-11-28-sweep-audit-fixes.md`. Values the review changed are marked in spec §12.

**Coverage gaps**
1. `step_distance` loss: spec §5.6; plan Task 18 (`StepDistance.extra_metrics()["loss"]`, `visited_count` diagnostic `side/loss`, two tests).
2. Plan skip reasons: spec §5.3; plan Task 15 (counters `plans_explore_untrusted/flat`, `plans_skipped_too_few_measured/score_plan_empty`, three tests).
3. Trusted share for ball, genetic, walk: spec §5.3; plan Task 20 (`test_population_methods_report_trusted_share`, and the logged key).
4. R10: spec §4.4 (checkpoints wait for every anchor slot) and §4.6 (every anchor slot of a rung issued first); plan Task 6 (`test_anchors_are_never_behind`, `test_no_arm_is_compared_against_an_anchor_with_fewer_seeds`).
5. Scheduler-level rename: plan Task 7 (`test_renaming_methods_leaves_each_methods_share_of_finalists_unchanged`, `synthetic_arms(rename=...)`).

**Weak tests**
1. All-zero sweeps: spec §4.10 (AUC exactly 0 when quality × gain is 0); plan Task 7 (`World.auc`, guard test asserting every rung-0 AUC is 0.0 and a `no_evidence` decision).
2. Decision-log tautology: plan Task 7 `test_every_stopped_arm_has_exactly_one_logged_reason` now asserts each decision's reason class against its stopped arms' `stop_reason`, with failure injection (`isolated`, `doomed`, `storm`, `infra`).
3. Replay through the real path: plan Task 7 `test_resume_through_load_equals_an_uninterrupted_run` (earlier `scheduler.json` + full `results.jsonl` through `Scheduler.load`); `_fresh_from` takes the original rung-0 arms from `arms.json`.
4. `make_ctx` seed: plan Task 14 (`make_ctx(..., seed=0)`, keyword-only; every caller passes keywords; `test_make_ctx_seed_gives_different_generators`).
5. `test_no_trusted_slot_replaces_nothing`: removed from plan Task 14 and inverted as `test_an_untrusted_score_does_not_freeze_the_table`.

**Wrong citations**
- "12 score families": spec §4.3 now says at most 10 (and 8 methods), counted from `arm_space("rung0")`; plan Task 1's test asserts 10.
- Task 25: `arm_rounds` `:216-261`, `_arm_round_row` `:153-215`, the id check `:128-133` inside `_one_run_per_seed` `:114-152`, `_entry` `:374-419`.
- Task 16: `arms.py:148-165` (`_score_plans`), own_success plans `:156-159`.
- Also found while editing: none in the passages edited. Every file:line added in this revision was checked against the code on this branch; the existing citations outside the edited passages were not re-checked beyond the review's own sample.

**Missed worst cases**
1. Arrival-order pruning: spec §4.4 (checkpoints, common base seeds); plan Task 5 (step 3 rule, `test_nothing_is_pruned_before_the_checkpoint`, `test_pruned_set_does_not_depend_on_arrival_order_within_a_rung`, Hypothesis `test_pruned_set_is_the_same_for_any_arrival_order`).
2. buffer_scored freeze: spec §5.2; plan Task 14 (eligibility after 3 fresh outcomes; exploratory replacement under a flat or untrusted score).
3. Float bucket flip: spec §4.3; plan Task 1 (`test_mean_score_does_not_depend_on_summation_order` with a guard showing buckets 40 vs 39, and a Hypothesis form) and Task 27 (`test_a_bucket_does_not_flip_with_arrival_order`).
4. Draw reshuffle: spec §4.3; plan Task 1 (`priority(tie_seed, group, rung, arm_key)`; `test_dropping_a_cut_candidate_leaves_the_tie_draw_winners`, `test_one_candidate_dropping_out_moves_at_most_one_place`).
5. Budget blow-up: spec §4.3 (cap `min(n_methods + n_score_families, ceil(0.5 × quota))`, uncovered methods and families recorded); plan Tasks 1, 4 (`ladder._promote` plans with the cap) and 7 (`test_an_all_zero_sweep_stays_within_the_planned_budget`).
6. Replicates soak up coverage: spec §4.3 and §5.8; plan Task 1 (`dup_class`, `test_a_duplicate_class_counts_once_for_coverage`) and Task 8 (classes from the detector; scheduler-level test).
7. Retries break pairing: spec §8.3; plan Task 26 (`paired_diffs` by base seed, same-seed rule, `n_excluded_retries`; two tests).
8. Tie seed on resume: spec §4.9; plan Task 4 (`test_a_changed_tie_seed_on_resume_is_refused`, exit 2).

**Feasibility**
1. `NonFiniteError`: final signature in plan Task 3 (with its message format and tests); Task 22 consumes it unchanged.
2. `ppo_tuning.toml` xfail: removed in plan Task 23; `baseline.toml`'s in Task 24 (Task 11 text updated).
3. Pilot arms: spec §9.3; plan Task 10 (`PILOT_ARMS`, built directly; dense-group tests).
4. `make_outcomes`: moved to `tests/conftest.py` in plan Task 13, with a keyword form for the plan's tests; Task 16 updated.
5. `run_sweep` failure injection and `_fresh_from`: plan Task 7 (`World.fail`, `drive`, `arms.json`).
6. Labels in decision records: plan Task 4 interface note and `test_decision_records_name_arms_by_label`; spec §4.8.
7. Dashboard: spec §8.3; plan Task 26 (verdict stays `not tested` with `verdict_reason`; every column `datasets.py:1153-1178` reads is kept; only re-pinned values in `test_dashboard.py`, each listed; no change under `results/dashboard/`).

**Contradictions**
- §4.6 vs Task 6: spec §4.6 item 1 and plan Task 6 step 3 keep resubmitted jobs first (`scheduler.py:351-360`); `test_resubmitted_jobs_come_before_every_other_job`.
- §4.3 "12 score families": as under wrong citations.

**Added by the controller**
- Task 28 (slow-test audit): plan Task 28, before the documentation task, now Task 29. New Task 27 holds the whole-sweep invariant tests.
- Global invariants: spec §4.11 (G1–G5, with the test that pins each); plan Review Focus, "Global invariants".
- A consequence of G1: the failure-storm check moves from every failure to seed-level checkpoints (spec §4.5, marked in §12; plan Task 5), since a check on every failure halts or not depending on arrival order.

## Resolution 2 (re-review of 697e7d0, 2026-11-28)

**Controller rulings**
- R-A, coverage within the quota: spec §4.3 (no extension, no cap; methods, then families, then the draw; `uncovered_methods` / `uncovered_families`), §4.8, §4.11 G4, §12 (marked, with the 847 to 1,544 final arms reason the re-review gave). Plan: Task 1 (`Selection.extended_by` and `coverage_cap` removed; `test_coverage_fits_within_the_quota_and_records_what_it_left_out` with the 12-arm, 4-method group at quota 4; `test_a_large_group_covers_every_method_and_family`), Task 4 (ladder changes and its test removed: `ladder.py` keeps `ceil(n/eta)`), Task 7 (`test_an_all_zero_sweep_uses_exactly_the_planned_totals`), Task 8 (duplicate test redone at quota 3), Task 27 (recompute test).
- R-B, seeds on reissue: spec §4.5 (an infrastructure reissue keeps the seed; only a training retry moves it; the cost on an anchor), §4.4 and §8.3 (retried slots left out of pruning and pairing), §12. Plan: Task 5 (`Job.attempt`, attempts in `results.jsonl`; `test_infrastructure_failure_is_reissued_twice_on_the_same_seed_and_is_not_evidence`, `test_an_infrastructure_reissue_keeps_the_seed_and_records_both_results`, `test_a_training_failure_retry_moves_the_seed`), Task 7 (`FailFn` takes the attempt).
- R-C, the storm per checkpoint slot: spec §4.5 (rule, and the Binomial table at 1%, 5% and 39% for 8, 10, 26 and 64 arms, computed for this revision), §12. Plan: Task 5 (step 3; `test_failures_on_different_slots_do_not_add_up`).

**Other items**
1. An arm fails at the rung's last checkpoint, after the storm check: spec §4.5, §12; plan Task 5 step 3. Storm and doomed scenarios added to `test_no_decision_depends_on_result_arrival_order` (Task 27).
2. Anchor hold-back: plan Task 5 `test_an_anchor_slot_held_back_holds_back_the_prune`.
3. The scheduler rename test uses gains (0.0, 0.6, 1.0) and asserts tied cuts occurred: plan Task 7.
4. Resubmit with a timed-out anchor slot: plan Task 6 `test_resubmitted_jobs_come_before_every_other_job`.
5. 7 against 8 arms: plan Task 5 `test_storm_needs_eight_arms_with_a_result` (parametrized; anchors count toward the total).
6. Storm test independent of report order (parametrized over 5 orders) and never failing a protected arm: plan Task 5.
7. The arrival-test guard requires a prune (a halt in the storm scenario), on a world well separated enough that a prune is certain: plan Task 27.
8. `torch.manual_seed(0)` in the `step_distance` test; the randperm at `side_models.py:394` draws from that global RNG: plan Task 18.
9. `tests/test_types.py` renamed `tests/test_non_finite_error.py`: plan Task 3.
10. Fixture regeneration: plan Task 7 step 3 and a line in Tasks 8, 13, 21 and 23, with the command.
11. Spec §4.4 now prunes only at rung ≥ 1, and §4.5's storm checkpoint is §4.4's, which waits for the anchors.
12. `LEAD` and `OTHER` defined (the first two non-protected maze arms at rung 1 of `_RUNG1_MANY`); `WALK_P`, a pendulum_sparse arm, replaces `WALK_A` in the pendulum test: plan Task 5.
13. Citations: the import precedent is now `tests/tasks/test_pendulum.py:6` (`from controllers import ...`); the `test_main.py:1250` claim is removed, since that line is inside a child script that puts its directory on `sys.path` itself. The dashboard columns are cited as `datasets.py:1153-1178` plus `iqm_k` at `app.js:392-394` and `:458` (spec §8.3, plan Task 26).

**Open**
- Exact totals (R-A), settled by the controller's follow-up: the rounding is accepted, and the test asserts the sweep is within one job of the plan (and within one final-rung job's steps), with a comment on why (each dense anchor counts as 0.9998 present in the ladder). Background: the ladder counts a dense task's anchors, which several winners can add, as present with probability 1 − Π(1 − p) (`ladder.py:12-15`, `:39-41`), 0.9998 each for the simulated arm set (checked with `project_ladder`). The plan's total is therefore not an integer, and the test compares the sweep with the plan rounded to the nearest job (and to 100 steps), with a guard that the gap is under 0.01 jobs. Exact equality would need a change to the ladder that no ruling asks for.
- The 12-arm test: with the 3 score families shared by the 4 methods, which families are left out depends on the draw, so the test asserts that the recorded families are exactly those no promoted arm has, and that each of the 3 is recorded at some seed, rather than that all 3 are always recorded.

**Ruling R-D (follow-up)**
- Storm rule with a floor: halt when at least `max(storm_min_failures, ceil(storm_share × n))` of at least `storm_min_results` arms had a training failure on the checkpoint's slot (`storm_min_failures = 3`). Spec §4.5 (rule; per-level and per-sweep false-halt probabilities at 1% and 5% for 8, 20 and 62 arms, assuming 10 checkpoint levels; acrobot's 56%, 121 of 214 runs in W2 §3.5, halts its 64-arm rung-0 group at the first checkpoint with probability 0.9999998) and §12. Plan: global constants, `SchedulerConfig.storm_min_failures`, Task 5 step 3, `test_storm_threshold` (7 arms with 3 failures, 8 with 2, 8 with 3, 20 with 4, 20 with 5), Task 10's gate rule and test, and Task 7's `failure_storm`, which now fails exactly `ceil(share × n)` arms so that it always reaches the threshold.
- Exact totals: Task 7's `test_an_all_zero_sweep_uses_exactly_the_planned_totals` compares within one job, with the reason in the test.
