# W4: do the methods and scores do what they claim?

Scope: deployed code at `827bf3e` (extracted to `audit2/w4/src/`, all file:line below refer to it), the design spec, the design note, and the per-update histories of all sweep runs in `audit2/db.sqlite`. 4,156 sweep runs have a history; counts below are over the 4,031 `status='ok'` runs unless stated.

Labels: **[V]** verified here (query, script output or code line), **[I]** inference, with what would confirm it.

## 1. Headline findings

1. **`buffer_scored` does not do score-weighted sampling.** Its table is on a treadmill: every PPO update it replaces the 10% of slots with the lowest draw probability, and the staleness term makes the slots that were just drawn the lowest. Their episodes then finish on a replaced slot and the outcome is thrown away. Median stale share 0.83; 51% of runs lose at least 80% of outcomes. A slot needs 3 fresh outcomes to be trusted, so on the maze tasks almost none ever is, and the score is never consulted. When a few slots do get trusted, rank weighting with exponent 10 puts about 70% of the non-task draws on one slot. 71% of runs hit an effective pool of under 30 of 1,024 slots at some point. Section 3.
2. **`ball` freezes into plain PPO whenever its score is flat.** 245 of 1,214 runs (20.2%) never replace a start; 68% under `success_band` and under `success_classifier`. The replacement rule works; the score never produces a spread. A frozen population is K fixed draws from the task start. Section 2.
3. **Flat scores are not handled uniformly.** Before the first success the same flat score gives: no replacement at all (`ball`, `genetic`), random replacement of 80% (`walk`), uniform sampling (`buffer_scored` with `sgs`) or a collapse onto one arbitrary slot (`buffer_scored` with any rank-weighted score, from tie-breaking by slot index). Section 6.
4. **`own_success` is a frozen table of the first 16 rewarded episodes**, captured at median iteration 3. 15 of 102 runs never capture anything and are plain PPO. With `steps_to_reward` the draw collapses to one state. On `pendulum_dense` and `maze_infeasible` the table is 16–17 single states. The `frontier` order was never run on its own. Section 4.
5. **`maze_infeasible` is the intended trap, not a leak**, but it makes `ic/success` and curriculum return meaningless there: training starts are 90% next to the goal, evaluation is 100% at the maze start. Section 8.
6. **The 2.1–3.2× wall cost on arm and claw is a CPU contact check** run on every env at every visited-state offer. It hits `visited` too, not only `buffer_scored` and `visited_count`. Section 5.
7. **`ic/never_succeeded_share` and `ic/success` measure different populations**, and `ic/sampling_entropy` is a constant for `ball`, `genetic` and `walk` (6 distinct values across 2,603 runs). Section 9.

## 2. `ball`, `genetic`, `walk` (population methods)

### What the code does [V]

- The population starts as K = num_envs // 4 draws from `task.sample_start` (`_population.py:116`). K is 2,048 on every task except acrobot and claw (1,024).
- A plan runs when `it % 20 == 0`, including iteration 0 (`_population.py:164`). Round 1 has 42 iterations on most tasks, so 3 plans; acrobot has 83, so 5.
- `ball` and `genetic` plan only if at least 2 slots are trusted and `(max − min) / max(|median|, 1e-8) ≥ 0.1` (`_population.py:238-246`, `proposal.py:113-115`, `188-190`). `walk` has no spread rule (`walk.py:71-78`).
- `ball` and `walk` keep the top 20% of trusted slots and replace the other 80% (`_population.py:260-264`). `genetic` replaces the bottom 20%.
- `fallback_total` counts children that failed the validity filter 8 times and were filled from the task start (`_population.py:343-349`). It is not the count of skipped plans.

### What the runs show [V] (`w4/q1.py`, `q2.py`, `q7.py`)

| | runs | never replaced | median stale share |
|---|---|---|---|
| ball | 1,214 | 20.2% | 0.17 |
| genetic | 921 | 4.8% | 0.04 |
| walk | 468 | 1.5% | 0.17 |

Never-replaced share for `ball` by score:

| score | runs | never replaced | plans skipped (pooled) |
|---|---|---|---|
| success_band pq | 86 | 69.8% | 50.7% (both forms) |
| success_band sgs | 85 | 67.1% | |
| success_classifier | 79 | 68.4% | 59.7% |
| slope fast_minus_slow | 101 | 55.4% | 24.5% (all slope) |
| inverted(success_band) | 13 | 92.3% | |
| critic_loss, critic_value, random, rnd | 605 | 0% | ≤1.5% |
| slope abs, signed | 164 | 0% | (in the slope figure above) |

The earlier figures (23%, 57–60%) were from a smaller snapshot; the full data gives 20.2% and 67–70%.

**Mechanism [V].** In `ball`/`success_band` runs, never-replacing coincides with no IC ever succeeding: 114 of 117 never-replaced runs have `ic/success` = 0 throughout, and all 54 replaced runs have it above 0. The same holds for the classifier (54 of 54, 25 of 25).
- `success_band`: every slot with p = 0 has the same value, 0 for `pq` and about −4.6 for `sgs` (`success_band.py:68-76`). Spread is 0, so no plan.
- `success_classifier`: no slot is trusted until some success is recorded (`side_models.py:211-217`), so fewer than 2 are trusted.
- `slope fast_minus_slow`: a difference of two averages of success, all 0.
- The 3 exceptions are `maze_infeasible` runs with `ic/success` about 0.94 and no replacement. Easy starts sit at p = 1 and pocket starts at p = 0; both give the same value under either form (target 0.5 is symmetric), so the spread is again 0. A bimodal 0/1 population freezes too.

**Fallback is not the problem [V].** Median fallback share of replaced slots: 0.1% for `ball`, 0% for `genetic` and `walk`; maximum 6.2%.

**What a frozen `ball` run is [V from code].** Half the resets go to a fresh task-start draw and half to one of K fixed task-start draws. That is `uniform` on a fixed sample. On the task groups where Round 1 AUC was all 0, 86% of the `ball` and `genetic` arms with `success_band` or the classifier never replaced in Round 1 (`q7.py`). So several of the 12 `ball` arms that survived by list position (fact 1) were copies of plain PPO.

**`walk` [V].** Replacements happen: 80% of trusted slots at nearly every plan (median 0.79 of K per event). Under `success_band` before any success all slots tie, ties are broken at random (`_population.py:229-234`), so `walk` culls a random 80% and walks from random parents. Under the classifier it freezes like `ball` (39% of runs never replace).
- Accounting is exact: `train + walk + screen = total` in all 468 runs (maximum difference 0). Walk steps per replaced child: median 20.0, maximum 30.6 (retries). Walk share of the budget: median 0.85%, maximum 1.36%. No other method charged walk or screen steps. Total steps overshoot the budget by at most 2.3% (Round 1).

**`genetic` [V].** 410 of 2,048 slots per plan (20%), as specified. Freezes under the same flat-score conditions, less often (success_band 14–19%, classifier 35%).

**Churn on long episodes [V].** A plan every 20 updates is 480 env steps. Maze episodes are longer than that and no task terminates early (every `terminated()` returns all-False). With always-trusted scores (random, rnd, critic), 80% of slots are replaced before any episode started from them can finish: `ball` stale share is 0.47–0.66 on maze, maze_coinflip, maze_infeasible and maze_trap_twin, against 0.15–0.17 on the 100-step tasks. Outcome-based scores are protected because an unmeasured child is untrusted and cannot be culled.

### Verdicts

- **ball: works, degenerate when the score is flat.** Conditions: `success_band`, `success_classifier`, `slope fast_minus_slow` before any IC success, or all ICs at 0/1 success. Frequency: 20% of all runs, 68% under the band scores. Then it is plain PPO.
- **genetic: works, same degeneracy, rarer** (4.8% of runs).
- **walk: works as designed.** Under a flat table score it is random culling, and under the classifier it freezes (39%).

## 3. `buffer_scored`

### What the code does [V]

- Default `update_every = 1`, `promote_frac = 0.1` (`buffer_scored.py:82-83`, `_slots.py:140-141`). No arm overrides them.
- Each update, once the table is full, the `ceil(0.1 × 1024) = 103` slots with the lowest draw probability are overwritten with ring states (`_slots.py:273-282`).
- Draw probability is `0.7·P_S + 0.3·P_C`. `P_C ∝ c − C_i`, and a drawn slot gets `C_i = c` (`buffer_scored.py:152-159`), so a slot that was just drawn has the lowest staleness weight. A new slot gets `C_i = 0` (`:180`), so its weight is the whole episode count.
- A slot is trusted only after 3 fresh outcomes since promotion (`:133-135`). Outcomes from a replaced slot are dropped (`_slots.py:63-71`).
- `P_S` over trusted slots is rank weighting `rank^(-1/β)` with β = 0.1, i.e. `rank^-10` (`scores/base.py:165-177`). Untrusted slots get the median of the trusted values.

The `SlotBuffer` docstring says the table exists so slots live long enough to reach a minimum count (`_slots.py:102-105`). With `update_every = 1` a slot's expected life is about 10 updates = 240 env steps, and episodes last 100 to about 528 steps.

### What the runs show [V] (`w4/q4.py`, `q8.py`; 752 runs)

- Stale share: median 0.826, quartiles 0.43 and 0.93; 51.3% of runs at 0.8 or more.
- By task it follows episode length: 0.31–0.43 on the 100-step tasks (arm, claw, pendulum), 0.59–0.73 on the 200-step tasks (ramp, acrobot), 0.93–0.96 on maze, maze_trap and maze_trap_twin.
- `ic/never_succeeded_share` is 0.99 or more at the end of 66% of runs.
- Effective pool (exp of the slot entropy, backed out of `ic/sampling_entropy`) falls into three clusters:

| cluster | runs | effective slots | reading |
|---|---|---|---|
| flat | 369 | about 980 | 0 or 1 trusted slots: score not used |
| mid | 80 | about 165 | exactly 2 trusted: top one takes half of P_S |
| collapsed | 303 | 10–20 | 3 or more trusted: top one takes nearly all of P_S |

- 70.9% of runs reach under 30 effective slots at some update. The run-median share is 0.168 overall and 0.015 for `critic_loss max_mc`, `random` and `inverted(max_mc)`.
- `success_band sgs` and `critic_value` stay flat (share 0.91–0.94) because they use a softmax, which is near-uniform at these value ranges.

**Confirmation by replaying the deployed classes [V]** (`w4/sim_methods.py`: the real method and score classes, a fake task, fixed-length episodes, no simulator):

| episode length | success prob | stale | trusted slots (median) | effective slots (median / min) |
|---|---|---|---|---|
| 100 | 0 | 0.47 | 2 | 169 / 14 |
| 100 | 0.3 | 0.32 | 17 | 20 / 19 |
| 200 | 0 | 0.94 | 0 | 1020 / 172 |
| 528 | 0 or 0.3 | 1.00 | 0 | 1024 / 1024 |
| 100, `update_every=25` | 0.3 | 0.015 | 837 | 23 / 20 |
| 528, `update_every=25` | 0.3 | 0.135 | 89 | 23 / 19 |

The three clusters and the stale shares match the real runs. Slower promotion fixes staleness and trust but not the collapse, which comes from `rank^-10`.

### Answers

- **Is the staleness rule too strict?** No. Dropping outcomes of replaced slots is correct. The promotion schedule is wrong: it replaces the slots that are in use.
- **Does it degenerate to a handful of states?** Yes, in 40% of runs by median and 71% at some point; in the rest the score is not used at all.

### Verdict

**Broken.** Not a crash: a parameter and rule combination that defeats the method. `buffer_scored.py:83` and `_slots.py:141` (`update_every = 1`), `_slots.py:273-276` (replace lowest probability), `buffer_scored.py:158-159, 180` (drawn slots get the lowest staleness weight), `scores/base.py:176` (`rank^-10`, plus ties ranked by slot index). No `buffer_scored` result in this sweep says anything about the score it was paired with.

## 4. `own_success` and `phased`

### `own_success` [V] (`w4/q5.py`; 102 runs)

- **Inert: 15 runs**, on acrobot, arm_sparse, maze, maze_coinflip, maze_narrow, maze_trap, maze_trap_twin (both score variants each) and one arm_dense run. All have eval success 0 throughout. While inert every reset is a task start (`own_success.py:189-196`): these are plain PPO.
- **Capture is on reward > 0, not on success** (`own_success.py:206-211`, `sim/env.py:144-147`). Capture stops for good at 16 trajectories (`:168`, `:206`).
- All 87 active runs hold exactly 16 trajectories, first stored at median iteration 3 (quartiles 0 and 4). The table is the first 16 rewarded episodes of a near-random policy and never changes.
- On `pendulum_dense` reward is positive from the first step, so the table is 16 states, one per trajectory, captured at iteration 0. On `maze_infeasible` it is 17 states, because easy starts are already next to the goal.
- **With `steps_to_reward` the draw is one state.** Logged entropy is 0.51–0.70 against 2.1–3.4 without the score; the task-start atom alone accounts for 0.69. `rank^-10` puts everything on the state nearest the reward. `ic/never_succeeded_share` is 0.96–0.99 in those runs for the same reason. The docstring admits this (`own_success.py:29-32`).
- **`frontier` never ran on its own.** All 102 runs have `order="uniform"` (`sweep/arms.py:150`: first-listed value; rung-1 expansion does not add the other).

Verdict: **works as coded, degenerate.** Plain PPO where nothing is rewarded (15%); a frozen early table elsewhere; a single start state with `steps_to_reward`; meaningless on dense-reward tasks.

### `phased` [V] (31 runs)

- 27 switched, 4 never did (arm_sparse, maze, maze_trap, maze_trap_twin). The 4 are `visited_count` with neighbour counts for the whole run, not plain PPO.
- No run switched and then had an empty table.
- Switch point as a share of the budget: 0.0001 on `pendulum_dense`, 0.001 on `maze_infeasible`, 0.004 on claw, 0.04 on cartpole, 0.57 on maze_coinflip. On the first two the visited-count phase does not exist in practice, and the second phase inherits the 16–17 state table above.
- The frontier does move back on some tasks: mean steps-to-reward of the frontier goes 1 → 43 on claw, 2 → 30 on maze_narrow, 1.6 → 35 on ramp. It never moves on `pendulum_dense` (one-state trajectories).
- The switch is permanent on the first reward of any env (`phased.py:143-149`); a fluke ends exploration.

Verdict: **works as designed; degenerate on tasks where reward is immediate** (pendulum_dense, maze_infeasible, claw).

## 5. `visited` and `visited_count`

- **Fill time [V].** `visited` needs `min_fill = num_envs` states (`visited.py:52`), reached at the first offer, 8 env steps in. `visited_count` and `buffer_scored` fill the whole IC table at the end of update 0 (`buf_first_it = 0` in all runs). Resets leave the task start from update 1, under 2.5% of the Round 1 budget.
- **The ring is a snapshot, not a history [V from code].** Capacity 65,536 with 8,192 envs offered every 8 steps holds the last 64 env steps (128 at 4,096 envs). The ring is full by update 2 in every run.
- **`visited` draws carry ic id −1** (`visited.py:124-126`), so `ic/success` and `ic/never_succeeded_share` are NaN for it. Nothing in the logs shows what `visited` did.
- **`visited_count` prioritises weakly [V].** Weights are proportional to `1/sqrt(count+1)`, not ranked. Effective pool is 91–95% of the table. Stale share 0.06 (neighbour), 0.11–0.15 (embedding), 0.30–0.32 (lineage_depth).
- **The two `post_reward` variants are the same arm until the first training reward** (`visit_count.py:81`). No `visited_count` run was ever rewarded on maze, maze_trap or maze_trap_twin, so the six arms there are three arms run twice.
- **Wall cost [V]** (`w4/q3.py`, steps/s against `uniform`, same task and round):

| task | visited | visited_count | buffer_scored | phased | ball |
|---|---|---|---|---|---|
| arm_sparse | 2.79 | 2.99 | 2.39 | 3.15 | 1.10 |
| arm_dense | 2.69 | 2.85 | 2.77 | 1.52 | 1.29 |
| claw | 2.06 | 2.29 | 2.31 | 1.16 | 1.20 |
| all other tasks | 0.89–1.10 | 1.06–1.28 | 1.18–1.46 | 1.19–1.46 | 1.00–1.29 |

Cause: `arm` and `claw` `is_valid` runs a CPU MuJoCo forward pass in chunks of 128 worlds (`tasks/arm.py:163-169`, `tasks/contacts.py:10, 53-60`). `offer_visited` calls it on every env every 8 steps (`visited.py:86-88`): 64 CPU passes per offer at 8,192 envs, 3 offers per rollout. `own_success` and the population methods do not validate offers and cost 1.1–1.4×. `phased` pays only until it switches, which is why it is 3.15× on arm_sparse (never switched) and 1.16× on claw.

Verdicts: **visited: works as designed** (short-memory ring; invisible in the ic metrics). **visited_count: works as designed**, with weak prioritisation and duplicated arms on never-rewarded tasks.

## 6. Scores

| score | verdict | evidence |
|---|---|---|
| success_band (pq, sgs) | Works. Flat before the first success and when all ICs sit at 0 or 1. | `success_band.py:68-76`. What "flat" then does depends on the method: see below. |
| slope (signed, abs, fast_minus_slow) | Works. `fast_minus_slow` is flat before the first success (55% of `ball` runs frozen); `signed` and `abs` use return, which varies through action cost, so they are not flat. | `slope.py:60-84`; `q1.py`. |
| critic_loss (3 forms) | Works as designed. Computed after the rollout from that rollout's raw GAE, before the PPO update. | `train.py:779-799`, `critic.py:95-114`. |
| critic_value | Works as designed. One critic call per update on the start observations of ICs present in the rollout, with the pre-update critic and the same frozen normalisation as the policy input. ICs absent from the rollout keep their old value. | `train.py:637, 788-790`, `critic.py:150-172`. |
| visit_count | Works as designed. | `visit_count.py:78-84`. |
| steps_to_reward | Works as coded; collapses the draw to one state through `rank^-10`. | Section 4. |
| success_classifier | Works, with a defect. Untrusted until any success, so population methods freeze. Trust is read from a table that `forget` zeroes (`side_models.py:174-175, 214`), so trust can lapse when the ICs that succeeded are culled. Features are passed raw although the module requires scaled input (`side_models.py:5-7` against `train.py:638`). | Lapse is [I]: confirm by logging the trusted count. |
| rnd | Trained: 50 Adam steps per update on ICs present in the rollout (`side_models.py:272-296`), median 28 ms per update in 259 runs. Seeded per run through `torch.manual_seed(spec.seed)` (`train.py:713`). Same raw-feature caveat. In population methods nearly every IC is present every rollout, so the value is the fit residual, highest for new children. | Loss is not logged; that it falls is [I]. |
| step_distance | Trained inside `visited_count` embedding (median 47 ms per update). Pairs are offers 8 steps apart, not consecutive steps. | `visited_count.py:262-288`. |
| random | Random and seeded per run: `seed × 1,000,003 + 17` (`train.py:510-515, 575`), redrawn when a slot is replaced (`controls.py:36-40`). | Code. |
| inverted | Reverses the ranking of the inner score exactly; trust flags pass through (`controls.py:73-75`). Not a mirror of the inner sampling distribution: it always uses `rank^-10`, even when the inner score uses a softmax (`sgs`, `critic_value`). Under `ball` the spread test divides by the median of the inverted values, so it can fire differently from the inner score. | Code. |

**What a flat score does, by method [V from code and runs]:**

| method | flat table score (success_band before success) | untrusted score (classifier before success) |
|---|---|---|
| ball, genetic | no replacement: plain PPO | no replacement: plain PPO |
| walk | random 80% replaced each plan | no replacement: plain PPO |
| buffer_scored, softmax scores | uniform over the table | uniform over the table |
| buffer_scored, rank scores | ties ranked by slot index (`scores/base.py:173`), so the lowest-numbered trusted slot takes P_S | uniform over the table |

The `buffer_scored` rank-score cell under a flat table score is a bug: the design note says a flat success band should give a uniform draw over the buffer.

## 7. `p_task`

- **Not measurable from the logs.** No series counts task-start resets.
- From code, the split is one Bernoulli(p_task) draw per reset row (`methods/base.py:150`). Replaying the deployed classes gives a task-start share of 0.49–0.51 at p_task = 0.5 for `buffer_scored`, `ball`, `genetic` and `visited_count` (`w4/sim_methods.py`).
- The effective share is higher than p_task whenever the pool itself is task starts: 100% for frozen `ball`/`genetic`, for inert `own_success`, and for every method before its pool fills.
- `uniform` and `point` ignore p_task. `visited` at p_task = 1.0 is `uniform` (entropy 0 in all 11 runs).

## 8. `maze_infeasible`

**Intended behaviour, not a leak [V].**
- `sample_start` draws 90% easy starts within 4 cells of the goal, 0.01% the maze start and 9.99% sealed pockets (`maze_variants.py:144-145, 191-209`). `eval_states` is the maze start only (`:211-215`).
- Plain PPO: curriculum return 310 and eval success 0 in 5 of 5 `uniform` runs.
- For population methods the initial ICs are task-start draws, so 90% are easy and `ic/success` is 0.84–0.90 from the start.
- 118 of the 122 runs with mean `ic/success` ≥ 0.5 and eval success 0 throughout are on this task.
- Some arms do solve it: 22 of 76 `ball` runs and 5 of 45 `buffer_scored` runs reach eval success above 0 (11 of the 22 are `ball` with rnd, mean best eval 0.92). `ball` children are points moved in a box and can land across walls.

Consequence: on this task `ic/success`, curriculum return and `ever_succeeded_share` reward easy starts. `ever_succeeded_share` is the fourth Round 1 tie-break key; on `maze_infeasible` it was 0.64 for `genetic` and 0.14 for `ball` with eval success 0. The same effect appears on `arm_sparse`, where `ball` with critic scores has 0.09–0.19 with eval success 0: children placed next to the goal.

## 9. The `ic/*` metrics

- **`ic/success`** (`train.py:451-474`): mean over IC ids of the success rate of full, IC-started episodes that ended in this rollout. Raw outcomes, not stale-filtered. Excludes task-start episodes. NaN for `uniform`, `point` and `visited`.
- **`ic/never_succeeded_share`**: the method's own bit per slot, fresh outcomes only, cleared when the slot is replaced (`_slots.py:240, 283`; `_population.py:192, 357`). NaN for `uniform`, `point`, `visited` and inert `own_success`.
- **Why they contradict.** A slot that is replaced every few updates never accumulates a success, however often episodes started from it succeed. 1,445 `buffer_scored` updates have `ic/success ≥ 0.5` with `never_succeeded_share ≥ 0.99`. Under `ball` 54% of runs end at 0.99 or more. With `steps_to_reward` it is 0.96–0.99 because one state gets all the draws. The metric is a measure of churn and concentration, not of success.
- **`RunResult.ever_succeeded_share` is `1 −` the final value** (`train.py:825`), so the Round 1 tie-break inherits all of this, and is NaN for three methods.
- **`ic/sampling_entropy`** is a constant for `ball`, `genetic` and `walk`: it depends only on K and p_task (`_population.py:185-188`). One unique value per run in all 2,603 runs; 6 values overall (4.159 and 4.505 at p_task 0.5). It is 0 for `uniform` and `point`, and takes 3 values for `visited`. It also includes the task-start atom and depends on pool size, so it is not comparable across methods.

## 10. Verdict summary

| method | verdict |
|---|---|
| uniform | works as designed |
| point | works as designed |
| visited | works as designed; 64–128 step memory; no ic metrics |
| visited_count | works as designed; near-uniform draw; duplicated arms on never-rewarded tasks |
| buffer_scored | **broken**: score unused or collapsed to about one slot (Section 3) |
| own_success | works, degenerate: plain PPO in 15%, frozen early table, one state with `steps_to_reward` |
| phased | works; degenerate where reward is immediate |
| walk | works as designed; accounting exact |
| ball | works, degenerate: plain PPO in 20% of runs, 68% under the band scores |
| genetic | works, same degeneracy in 4.8% |

## 11. Fix or instrument before any new runs

**Fix**
1. `buffer_scored` promotion: raise `update_every` so a slot outlives several episodes of the task, and do not select the just-drawn slots for replacement. Give new slots a staleness stamp of the current count.
2. Rank weighting: β = 0.1 gives `rank^-10`. Pick a temperature that leaves more than one slot, and rank ties equally instead of by slot index (`scores/base.py:173-177`).
3. Decide one behaviour for a flat or untrusted score and apply it in every method. As run, the same score is "plain PPO" in `ball` and "random search" in `walk`.
4. `own_success`: capture on success, not on reward > 0, or exclude dense-reward tasks; let the table refresh; run `frontier`.
5. Population plan interval (480 env steps) against episode length: scale `update_every` by `max_steps`.
6. `success_classifier`: keep trust once granted; standardise the features passed to it and to `rnd`.
7. Arm and claw: move the contact check off the per-offer path, or check only on promotion.
8. Drop the duplicate `visited_count` arms, or note that they are replicates before reward.

**Instrument**
1. Count of resets by source per update: task start, pool, fallback. This is the only way to verify p_task.
2. Trusted-slot count and the largest single draw probability, for every scored method.
3. Plans attempted against plans executed, and the reason a plan was skipped.
4. Give `visited` draws a real id, or log pool success for it some other way.
5. Replace `never_succeeded_share` with a measure that survives replacement, and stop using it as a tie-break.
6. Side-model loss for `rnd`, the classifier and `step_distance`.
7. Mean slot lifetime in env steps next to the task's episode length.

## 12. Not verified

- The task-start share in the real runs (not logged; replayed on a fake task only).
- Trusted-slot counts in the real `buffer_scored` runs: inferred from the three entropy clusters, which the replay reproduces.
- That the `rnd` and classifier losses fall.
- The classifier trust lapse in practice.
- `point` with `source="random"`, and the `screen_seconds` path of `ball`/`genetic`: no arm used either.
- I did not run the test suite.

## Appendix: scripts and outputs

All under `/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2/w4/`. Run with `uv run --offline --with pandas python <script> <audit2 dir>` from the repo (pandas came from the local uv cache; no network).

- `src/`: the deployed tree, `git archive 827bf3e src/resetsweep`.
- `extract.py` → `feat.pkl`: one pass over `run_history`, per-run features.
- `q1.py`: replacement, fallback and stale share for the population methods; writes `df.pkl`.
- `q2.py`: envs and iterations per task, Round 1 replacement events, walk accounting.
- `q3.py`: steps/s against `uniform`.
- `q4.py` → `slot.pkl`: effective pool and stale share for the buffer methods.
- `q5.py`: `own_success`, `phased`, `visited_count`.
- `q6.py`: `ic/*` metrics, `maze_infeasible`.
- `q7.py`, `q8.py`: plans executed against plans possible, Round 1 tie-break values, effective-pool clusters.
- `sim_methods.py`: replays the deployed method and score classes on a fake task. Takes `w4/src` as its argument.
