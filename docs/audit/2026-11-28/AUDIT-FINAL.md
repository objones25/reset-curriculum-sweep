# Reset-curriculum sweep: full audit (2026-11-28, corrected after an independent fact-check)

**Data:** every W&B run (4,157 sweep runs, 142 tuning runs and the sweep-level run, with 1.07M history rows), plus the sweep's own state files, applied.

**Evidence:**
- W1 data integrity: `W1-integrity.md`
- W2 scheduler replay: `W2-scheduler.md`
- W3 metrics and tasks: `W3-metrics-tasks.md`
- W4 methods: `W4-methods.md`
- W5 results: `W5-results.md`
- The scripts sit beside each report.
- The independent fact-check scripts are in `check/c1–c5`. Every headline number below was re-derived there unless it is marked "(single source)".

## 1. Verdict

**The data are complete and correct. The experiment is not.**

Every run is present and internally consistent, and the analysis arithmetic reproduces the sweep's own report. But four things are defective:
- the selection procedure;
- one method (`buffer_scored`), with three more that often degenerate into plain PPO;
- six of the seventeen task groups;
- the plain-PPO baseline itself, on sparse tasks.

Which arms reached the final round therefore says almost nothing about which arms are better. Apart from the few qualified conclusions in §4, the per-arm results are not usable.

## 2. What is sound

- **Completeness:** 4,155 results plus the 2 jobs killed at the stop = 4,157 W&B runs. Nothing is missing, extra or duplicated.
- **Per run:** zero failures across 4,157 runs and 1.05M history rows on every check: arm_id, AUC recomputation (maximum difference 0.0), final success, budgets, eval schedule, and no gaps. The checks were mutation-tested.
- **The scheduler replay:** feeding `results.jsonl` through the deployed Scheduler reproduces `scheduler.json` exactly. W1 and W2 did this independently. No job ran for an arm that was already stopped.
- **Evaluation:** every arm is evaluated on identical start states, and AUC integrates correctly. Steps outside training are under 1% at the median and 1.36% at most (`walk`).
- **The analysis pipeline's arithmetic:** all 463 leaderboard rows and the sampled verdicts reproduce. Against `report.json`, only the 2 expected `seeds_total` differences (single source: W1, W5).

## 3. Defects

### A. The scheduler: the selection procedure (W2)

1. **Cuts by list order (critical).**
   - Ties on every ranking key are broken by the arm's index (`scheduler.py:694`). That index follows method names in alphabetical order (`registry.py:35-36`), so `ball` came first and then `buffer_scored`.
   - **Round 1:** 8 of 11 groups were cut by index: 311 arms pruned and 149 promoted. No `ball` arm was pruned by index in Round 1. Five groups were 62-way ties.
   - **Round 2:** in 6 all-zero groups, 129 more arms were pruned by index, 66 of them `ball` arms.
     - In maze_trap and maze_trap_twin the cut kept the original arms and dropped the new setting variants.
     - In the other four groups, every promoted arm was itself a variant.
2. **One lucky seed prunes a group (critical).**
   - With one seed per arm, the scheduler's noise estimate is the spread of the arms' averages. Once more than 16 arms have one result and one exceeds about 0.2, every zero-scoring arm is pruned.
   - 376 arms were pruned at one seed: 283 in Round 2 and 93 in the final round. 309 of them were pruned against a leader that also had one seed (W2 replay).
   - maze lost 62 of its 63 non-control arms to a leader whose seeds were 0.32, then 0, then 0. arm_dense lost 75 of 87.
3. **Promotion by upper bound rewards variance (critical).** Round 2 promotion ranks by UCB. On ramp_deceptive, all 15 arms with a collapsed seed were promoted, and all 40 cut arms had a higher mean than the lowest winner. That includes all 15 `ball` arms, which learned in 45 of 45 runs (minimum AUC 0.865).
4. **Seed allocation compares raw AUC across tasks; the anchor gets no priority (high).**
   - Plain PPO has 1 final-round seed in 13 of 17 groups.
   - 214 of 463 "final" arms have fewer than 5 seeds.
5. **Round 2 expansions handicapped (medium):** 338 of 507 never had a fair Round 2, through one-seed prunes, index cuts and failures.
6. **Failure handling (medium).** 59 of 60 failed arms are on acrobot, and first retries failed 61 of 62 times. A failing task eliminated arms one by one instead of halting.
7. **The tie-breakers were useless.** No cut was decided by reached-reward or steps-to-first-reward. Even ignoring step 0, 36 of 37 acrobot contenders never reach reward, so the tie stands. The fourth key (`ever_succeeded_share`) was dropped in all 11 groups, because it is NaN for some methods.
8. **The sweep's own report is not marked provisional** (`report.py:341`), and its leaderboard omits 132 arms pruned in the final round (single source: W1, W5).

### B. The methods (W4)

9. **`buffer_scored` is broken (critical).**
   - Once its 1,024-slot table is full, every update replaces ceil(0.1 × 1,024) of the lowest-probability slots, mostly the slots just drawn (`_slots.py:273-276`, `buffer_scored.py:158-159`).
   - The median stale share is 0.826. Slots rarely reach the 3 outcomes needed before the score counts, and the flat cluster is 369 of 752 runs (49%).
   - When the score is used, `rank^-10` (`scores/base.py:176`) puts about 70% of the non-task draws on one slot.
   - Measured as an effective slot count backed out of the sampling entropy (an indirect measure), 40% of runs sit below 30 slots at their median update, and 71% fall below 30 at some update.
10. **A flat score freezes the population methods, which then equal plain PPO (high).** `ball` never replaces a start in 245 of 1,214 runs (20.2%), and in 68.4% under success_band or the classifier. For `genetic` it is 4.8%. The same flat score makes `walk` a random search: the behaviour differs by method.
11. **`own_success` and `phased` (high).**
    - 15 of 102 `own_success` runs never capture a trajectory, and 12 of those are identical to the same-seed plain-PPO run. The rest freeze on the first 16 rewarded episodes.
    - `phased`: 4 of 31 runs never switch, and on two tasks it switches at once.
12. **Rank ties go to the lowest slot index (medium).** The same class of bug as defect 1 (`scores/base.py:173-177`).
13. **Arms that are not separate experiments (high).**
    - 559 of 4,031 ok runs (13.9%) have training identical to another arm's run in the same group, round and seed. 478 differ only by the score; 81 differ by the method.
    - 547 of those 559 have AUC 0.
    - Some Round 1 ties were between the same run.

### C. Tasks, training and the baseline (W3)

14. **acrobot crashes (critical for that task).**
    - 121 of 214 runs died with NaN in the policy, 99% of them while their return was rising.
    - None of the 93 surviving runs ever had a positive training return (maximum −0.0008), so "nothing learns acrobot" is survivorship.
    - All 23 tuning runs on its dense sibling crashed too, so acrobot ran on untuned fallback settings.
    - The cause is not established.
15. **Six of 17 task groups carry no information:** acrobot, the four trap-maze groups and maze[lanes=5].
    - The five maze groups have zero eval success.
    - One acrobot run peaks at 3 successes in 512 evaluation episodes.
    - The escapable twin is as dead as the trap, so the trap test cannot work at this budget.
16. **Round 1 is too short:** 42 PPO updates at 8,192 envs. The earliest success anywhere in the sweep on maze is at 13.4M steps, and on maze_infeasible at 12.2M. Both are past the 8.07M Round 1 budget, yet two thirds of the arms were pruned there.
17. **Plain PPO starves on reward-free sparse tasks (high; it bears on §4.1).** With no reward, the action cost is the only gradient. Entropy collapses, and the KL early stop then cuts updates to about 2% of the planned steps (W3). So the baseline that "never learned" was partly frozen by the training setup, not only by the task.
18. **PPO tuning was thin (high).**
    - A 2-point learning-rate grid, 1 seed, on five dense siblings at 4,096 envs. The sweep ran those families at 8,192 (single source: W3).
    - Claw and acrobot ran on untuned fallback settings.
    - The KL early stop fires on 34.6% of updates pooled (29.1% as a mean of per-run rates). Optimizer steps are therefore unequal and systematic by method: medians on claw are 14,748 for genetic against 8,051 for plain PPO, and on pendulum_dense 6,607 for plain PPO against 2,590–3,453 for the others.
    - 15–21% of pendulum runs collapse after learning.
19. **The dense "sanity" checks fail as controls.** Plain PPO is one run there. On pendulum_dense it reached 100% success by 15% of the budget, then collapsed. Claw is the only usable dense control, and it ran on fallback settings.

### D. Measurements (W3, W4)

20. **First reward counts the step-0 eval.** Step-0 reward occurs in 86 of 93 acrobot, 367 of 367 pendulum_dense and 166 of 448 ramp_deceptive runs (seed 0 only). It changed no Round 1 decision (see defect 7), but the measure is meaningless on those tasks.
21. **`ic/*` measures.**
    - `ic/never_succeeded_share` resets on replacement, so it measures churn.
    - `ic/sampling_entropy` is constant for ball, genetic and walk.
    - `visited` has no `ic` metrics.
    - The share of resets at the task start is not logged, so p_task cannot be verified.
22. **`perf/wall_s` includes all earlier evaluations,** up to 62% of a Round 1 run (single source: W3).

### E. The analysis pipeline (W1, W5)

23. **The cross-check matches arm labels as text.** Setting order differs, so it reports a false mismatch. A silent `continue` also skipped the order check in 6 groups and the values of 51 arms (`results/analysis.py:560-561, 578-579`, analysis code only). Fix: match by arm_id, and make skips loud.
24. **Common seeds are anchored on uniform's single seed.** 13 groups are ranked on seed 0 alone, and 492 of 1,526 final-round ok runs (32%) go unused. maze_narrow's "#1" ranks 28 of 30 on its own 5 seeds (IQM 0.741).
25. **Seeds are a shared block effect:** up to 55–61% of variance, with same-seed correlation of +0.85 to +0.96 across rounds (single source: W5). Final seeds 0–2 are not fresh for arms selected on them.
26. **Low power.** The permutation test with BH cannot return "better" at 3 vs 3 seeds and has about 9% power at 5 vs 5. It is also anti-conservative with unequal variances: false-positive rate 0.166 at 5 vs 3 (single source: W5).
27. **The dashboard presents seed-0 and list-order artifacts as front-runners.**

## 4. What the sweep supports, and what it does not (W5, qualified by W3)

### Supported, with caveats

1. **On five sparse tasks, plain PPO and the fixed start never learned, while some curriculum arm did:**

   | Task | Curriculum runs that learned |
   |---|---|
   | arm_sparse | 12 of 14 |
   | cartpole | 49 of 50 |
   | maze_coinflip | 16 of 17 |
   | maze_infeasible | 13 of 22 |
   | maze_narrow | 168 of 193 |

   Caveats, all of which matter:
   - The control is one full-budget run (two on maze_coinflip).
   - The arms were selected.
   - None of this meets a conventional statistical bar (Fisher p = 0.51 on arm_sparse, 0.55 on maze_infeasible).
   - The baseline was partly frozen by the action cost and the KL stop (defect 17), so part of the gap may be a training-setup artefact rather than a curriculum benefit.
   - On maze_infeasible, eval uses only the maze start, while 90% of training starts are easy ones and `ball` children can land across walls.

   Treat this as a **direction to confirm**, not a finding.
2. **On maze_narrow, `genetic` learns reliably and `ball` does not:** 145 of 147 runs against 20 of 41, across five seeds. Same sign in Round 2 and on maze_coinflip. Caveats: 11 of the `ball` arms there entered by index, and other families were cut after one seed.
3. **Among survivors, arms are not separable from seed noise.** Round 2 ICC −0.026 (413 arms, 1,229 runs), final round +0.051.
4. **No measurable score effect.** Against random: −0.003 over 68 pairs. Against inverted: +0.026 over 40 pairs. That is "not detected at this power", and some scores are provably inert.
5. **On claw, curricula do not hurt per step** (about +0.02 AUC). Claw ran on untuned fallback settings, and the side-model-heavy methods lose the advantage per second. At equal wall-clock, every curriculum's edge on pendulum_sparse disappears.

### Not supported

- "ball leads" (it won by list position and lost wherever it met genetic);
- any dashboard front-runner outside claw and ramp_deceptive;
- "buffer_scored survives well";
- "no arm beats uniform" (the test could not say otherwise);
- "random or inverted beat the designed scores";
- any trap, lanes, trap_scale or p_task conclusion;
- "curricula massively help on the dense tasks";
- the normalised overall scores;
- "the Round 1 selection worked".

## 5. To investigate before designing the next experiment

1. **The acrobot NaN:** reproduce on one GPU run, and find whether it is the simulation (joint speed), reward scale or the PPO update.
2. **The baseline on sparse tasks:** plain PPO with and without the action cost, and with a different KL policy. Does it learn the five "curriculum-only" tasks? This decides whether §4.1 is a curriculum effect.
3. **Learnability at budget** for the dead tasks (traps, lanes=5), at a longer budget; then redesign or drop them.
4. **The dense controls:** plain PPO with 5 seeds on arm_dense and pendulum_dense, plus the cause of the collapse after learning.
5. **PPO tuning per task family, with seeds,** at the sweep's env counts, claw and acrobot included. Then decide the KL policy, or match optimizer steps across arms.
6. **The Round 1 budget:** the shortest budget at which learnable tasks show non-zero AUC.
7. **Confirmation runs, on fresh seeds (5 and up), paired by seed,** for the §4.1 and §4.2 directions.
8. **Which methods are still worth testing** once fixed.

## 6. To fix before any new runs

Each defect gets a fix and a test.

### Scheduler (W2 requirements R1–R13; tests from W2 §8)

| Requirement | Fix | Test |
|---|---|---|
| R1 | No decision depends on index, order or name. Ties are drawn at random from a seed stored in the scheduler state. | Permutation invariance; rename invariance; tie-break determinism (the same seed gives the same survivors; the seed survives a save and load). |
| R2 | Ties are detected and recorded. | — |
| R3 | A cut with no evidence uses a predeclared rule: stratified promotion, more budget, or "no signal" for the whole group. **Your decision.** | All-zero group; all-zero Round 2 with expansions. |
| R4 | A method may leave a group only on a comparison where some arm scored above zero, or by a recorded rule. | All-zero group (method coverage). |
| R5 | Promotion uses the mean or IQM, never UCB. | Promotion ignores variance; monotonicity. |
| R6 | Pruning needs at least 2 ok seeds on both sides. | Lucky-seed property; leader regression; minimum-seeds property. |
| R7 | The one-seed prior comes from within-arm variance and does not shrink with ties. | Prior does not shrink. |
| R8 | The quota base is consistent; when live arms are fewer than the quota, the record says "no selection". | Quota base. |
| R9 | Failures are not evidence. A failure storm halts the group. An arm with ok seeds is still ranked. | Retry parity; failure storm; a failed seed alongside ok seeds. |
| R10 | Allocation runs anchors first, normalised across groups. | Allocation scale invariance; anchors first. |
| R11 | Expansions are not handicapped. | Covered by the R3 test. |
| R12 | Every decision is logged with its reason class. | Decision-log completeness. |
| R13 | A stop leaves every group in a declared state. The report is marked provisional, and the leaderboard includes arms pruned in the final round. | Report provisional flag; final-pruned arms listed. |

Also:
- **Drop `ever_succeeded_share`, and the reward keys, from the ranking key.** Test: key-length stability.
- **Replay equals state:** a regression test on a fixture.
- **An end-to-end fairness simulation:** a method's chance of reaching the final round must not depend on its position, and the best arm must reach it at least a stated share of the time.

### Methods (W4 §11)

- **`buffer_scored`:** fix replacement and staleness, and the rank temperature. Test: slot lifetime ≥ N episodes; the maximum draw probability is under a bound.
- **Rank ties broken equally, not by index.** Test: tied scores give equal probability.
- **One defined behaviour for a flat or untrusted score in every method.** Test: a flat score gives the same declared behaviour in ball, genetic and walk.
- **`own_success`:** capture on success, refresh the table, and run `frontier`. Test: it captures on a fixture with success.
- **`phased`:** a switch rule that cannot fire instantly or never. Test: on a fixture.
- **Population plan interval scaled to episode length.**
- **Classifier trust and feature standardisation.**
- **Move the contact check off the per-offer path.** Test: wall-cost regression.
- **Inertness detection:** a method must change its start distribution when its score is informative. Two different scores must give different training on a fixture where they should.

### Measurements

| Fix | Test |
|---|---|
| First reward ignores step 0 and requires success. | Step-0 reward does not count. |
| Log resets by source, so the task-start share and p_task can be checked. | The logged share matches p_task. |
| Replace `never_succeeded_share` with a churn-proof measure. Make `sampling_entropy` informative, or drop it where it is constant. Give `visited` `ic` metrics. | Unit tests per metric. |
| Separate eval time from training time. | Training wall time excludes evals. |

### Tasks and training

| Fix | Test |
|---|---|
| Fix or drop acrobot. | NaN guard: the run halts with a diagnosis, not a silent retry. |
| Redesign or drop the dead tasks. | A learnability gate before a task enters a sweep: some arm learns within the Round 1 budget on a pilot. |
| A Round 1 budget long enough to see learning. | Covered by the learnability gate. |
| Per-family PPO tuning with seeds. A declared KL policy, or matched optimizer steps. Address the baseline's action-cost starvation. | Optimizer steps reported and bounded per arm. |

### The analysis pipeline

| Fix | Test |
|---|---|
| The cross-check matches by arm_id; skips are loud. | Labels with reordered settings still match. |
| No common seed count anchored on a single uniform seed: anchors get full seeds, or per-pair comparisons. | — |
| Paired-by-seed statistics, and a test with enough power to reach "better". Report power. | A simulated true effect is detected at the planned seed count. |
| A duplicate-training detector before analysis, and in the sweep before any cut. | Two identical runs are flagged. |
| Fresh confirmation seeds for selected arms. | — |
| The dashboard rebuilt to show only what §4 supports. | — |
