# W2: replay and audit of every scheduler decision

Scope: `src/resetsweep/sweep/{scheduler,stats,arms,main}.py` at the deployed commit `827bf3e`, replayed against `audit2/state/scheduler.json` and `audit2/state/results.jsonl`. Line numbers are those of `git show 827bf3e:<path>`.

## 0. Headline

Of the 1,162 arms the scheduler stopped (1,102 pruned + 60 failed), **816 (70%) were stopped without evidence that separates them from the arms that went on**:

| How the arm was stopped | Arms | Share |
|---|---|---|
| Cut by list index among arms with identical keys (Round 1: 311; Round 2: 129) | 440 | 38% |
| UCB-pruned after a single seed, with a borrowed standard deviation (Round 2: 283; Round 3: 93) | 376 | 32% |
| Cut at Round 1 on a one-seed AUC difference | 123 | 11% |
| Cut at Round 2 on UCB with 3 seeds | 110 | 9% |
| Failed (59 of 60 on acrobot) | 60 | 5% |
| UCB-pruned with 2 or more seeds | 53 | 5% |

The index tie-break is one of four separate defects. The other three were not known before this audit:

1. **Index order also decided Round 2** in 6 groups (section 3.1).
2. **A single lucky seed wipes out a group.** The "wide prior" for one-seed arms is the standard deviation of the per-arm means, which shrinks as more zero arms report. Once more than 16 arms have one result each and one arm has AUC above 0.2, every arm at 0 is pruned, whatever the leader's value (section 3.2).
3. **Promotion by UCB rewards a collapsed seed.** On ramp_deceptive, 15 of the 21 arms promoted to Round 3 were the 15 arms that had a collapsed seed; no loser had one (section 3.3).

The replay reproduces the saved scheduler state exactly, so every number below comes from the deployed logic, not a re-implementation.

## 1. Method

- `w2/replay.py` builds a fresh `Scheduler` (deployed class; `git diff 827bf3e HEAD -- src/resetsweep/sweep src/resetsweep/train.py src/resetsweep/methods src/resetsweep/registry.py` is empty) on `arm_space("rung0")`, with the saved arm ids, and feeds the 4,155 lines of `results.jsonl` in file order through `Scheduler.report`. State writes are disabled; `_promote` and `_prune` are wrapped to record candidates, keys, bounds, quota and outcome.
- Check: the replay ends with 1,625 arms **in the same index order** as `scheduler.json`, 0 rung/status mismatches, and an identical `promoted_out` set (28 entries).
- `w2/analyze0.py` to `w2/analyze3.py` classify the decisions. Output of the replay is `w2/decisions.json`.

"Round 1/2/3" below are the scheduler's rungs 0/1/2 (8.07M, 24.2M, 72.6M env steps; 1, 3, 5 seeds).

## 2. The decision rules as deployed

Config in `scheduler.json`: `eta=3`, `beta=2.0`, `sd_floor=0.05`, `seeds_per_rung=[1,3,5]`.

| Rule | Code | What it does |
|---|---|---|
| Groups | `scheduler.py:194` | All ranking, pruning and promotion is per `(task, task_kw)`. |
| Round 1 key | `stats.py:112-157` | `(IQM AUC, share reached reward, -median steps to first reward, mean ever-succeeded share)`. The 4th component is dropped for the whole group if any candidate has no finite share. |
| Round 1 score | `scheduler.py:615-624` | Rank of the key within the candidates, scaled to [0, 1]; equal keys share the average rank. |
| Quota | `scheduler.py:682-693` | `ceil(n / eta)`, where n counts non-protected, **non-failed** arms on the rung, **including already pruned ones**. |
| Cut | `scheduler.py:694` | `sorted(candidates, key=lambda i: (-score[i], i))[:quota]`. Equal scores fall to the arm's index `i`. Used at every rung. |
| Round 2+ score | `scheduler.py:692` | The arm's **UCB**, not its mean. |
| Bounds | `scheduler.py:198-230` | `IQM -/+ beta * sd / sqrt(n)`. `sd` is the sample std for n >= 2, otherwise the group "spread"; never below 0.05. No results gives (-inf, +inf). |
| Spread | `scheduler.py:546-553` | Sample std of the per-arm IQMs of the group's non-failed arms at the rung; 1.0 if fewer than 2 arms have results. |
| Prune | `scheduler.py:638-647` | After every result at rung >= 1: any non-protected live arm whose UCB is below the highest LCB in the group is pruned. The leader may be a protected arm and may have one seed. |
| Protected | `scheduler.py:124, 677-681, 699` | `uniform` and `point` are never pruned, do not count toward the quota and are promoted outside it. |
| Seed allocation | `scheduler.py:576-613` | Rung-0 jobs first in index order. Then one job at a time by `(rung, -UCB, jobs in flight, index)` **across all groups**. An arm with no result has UCB +inf. |
| Retries | `scheduler.py:126-128, 514-531` | Attempt j of seed s uses seed `s + 1000 j`. Ordinary arms get 1 retry, protected arms 3. |
| Failed arm | `scheduler.py:628-634` | One seed failing on its last attempt marks the whole arm `failed`: out of ranking, promotion and job selection. |
| `rung1_expand` | `scheduler.py:705-710`, `arms.py:204-210, 247-253` | For each quota winner: the p_task variants 0.2 and 0.8, and the task variants (`maze[lanes=5]`, `maze_trap[trap_scale=0.5 / 2.0]`) with their own controls. Added at rung 1 with no result. |
| `final_expand` | `scheduler.py:711-714`, `arms.py:213-222` | For each arm promoted to Round 3: its `inverted` control and a copy on each dense task, added directly at rung 2. |
| Promotion timing | `scheduler.py:652-673` | When the group's rung has no running job and no pending seed. Out of rung >= 1 it waits until every group has left rung 0. |
| Stop | `main.py:979-1026` | Done, budget, deadline or signal. This sweep stopped on SIGTERM; the budget stop never fired ($54.85 of $97.11). |

Against the spec (`2026-11-24-reset-curriculum-sweep-design.md` section 7): items 3 to 5 are implemented as written. The spec asks for promotion "by UCB" (7.4) and for "a wide prior sd from that task's spread" (7.3), so defects 2 and 3 in the headline are flaws in the spec that the code carries out faithfully. The spec says nothing about what to do when every key is equal.

The index tie-break is intended behaviour in the code and pinned by a test: `tests/sweep/test_scheduler.py:1240-1243` says "the tie goes to arm order". No test checks what that does to an all-tied group.

## 3. Replay of every decision

### 3.1 Round 1 (11 groups, 1 seed per arm)

Each group had 62 non-protected candidates and a quota of 21, except acrobot (37 candidates after 25 failures, quota 13). The key had 3 components in all 11 groups: `visited` never has a finite ever-succeeded share, so the 4th component was dropped everywhere.

| Group | Distinct keys | Arms with AUC > 0 | Arms sharing the cut key | Promoted by index | Pruned by index | Pruned on AUC |
|---|---|---|---|---|---|---|
| acrobot_swingup_sparse | 2 | 1 (0.0001) | 36 | 12 | 24 | 0 |
| arm_sparse | 1 | 0 | 62 | 21 | 41 | 0 |
| maze | 1 | 0 | 62 | 21 | 41 | 0 |
| maze_coinflip | 2 | 1 (0.046) | 61 | 20 | 41 | 0 |
| maze_infeasible | 1 | 0 | 62 | 21 | 41 | 0 |
| maze_narrow | 10 | 9 | 53 | 12 | 41 | 0 |
| maze_trap | 1 | 0 | 62 | 21 | 41 | 0 |
| maze_trap_twin | 1 | 0 | 62 | 21 | 41 | 0 |
| cartpole_swingup_sparse | 43 | 40 | 1 | 0 | 0 | 41 |
| pendulum_sparse | 59 | 62 | 1 | 0 | 0 | 41 |
| ramp_deceptive | 57 | 62 | 1 | 0 | 0 | 41 |
| **Total** | | | | **149** | **311** | **123** |

- **Decided by index: 8 of 11 groups**, 311 of 434 prunes and 149 of 223 promotions. In maze_narrow the 9 arms with AUC > 0 went through on evidence and the other 12 places went to the 12 `ball` arms by index.
- **Decided by the reached-reward or steps tie-breakers: none.** No arm on either side of any cut differed from the cut key in component 2 or 3. In acrobot and ramp_deceptive every ok run has `steps_to_first_reward = 0`, and in the zero groups none reached reward, so those components were constant. Fact 2 is real, but it changed no decision in this sweep.
- **Decided by AUC: 3 groups, but within noise** (inference from the Round 2 data, below).

Survivors (promoted / candidates), from the scheduler's own state:

| Group | ball | buffer_scored | genetic | own_success | phased | visited | visited_count | walk |
|---|---|---|---|---|---|---|---|---|
| acrobot_swingup_sparse | 5/5 | 8/12 | 0/4 | 0/2 | 0/0 | 0/3 | 0/2 | 0/9 |
| arm_sparse | 12/12 | 9/12 | 0/12 | 0/2 | 0/1 | 0/5 | 0/6 | 0/12 |
| maze | 12/12 | 9/12 | 0/12 | 0/2 | 0/1 | 0/5 | 0/6 | 0/12 |
| maze_coinflip | 12/12 | 8/12 | 1/12 | 0/2 | 0/1 | 0/5 | 0/6 | 0/12 |
| maze_infeasible | 12/12 | 9/12 | 0/12 | 0/2 | 0/1 | 0/5 | 0/6 | 0/12 |
| maze_narrow | 12/12 | 3/12 | 5/12 | 0/2 | 0/1 | 0/5 | 1/6 | 0/12 |
| maze_trap | 12/12 | 9/12 | 0/12 | 0/2 | 0/1 | 0/5 | 0/6 | 0/12 |
| maze_trap_twin | 12/12 | 9/12 | 0/12 | 0/2 | 0/1 | 0/5 | 0/6 | 0/12 |
| cartpole_swingup_sparse | 1/12 | 4/12 | 5/12 | 2/2 | 1/1 | 0/5 | 6/6 | 2/12 |
| pendulum_sparse | 7/12 | 3/12 | 6/12 | 0/2 | 0/1 | 0/5 | 0/6 | 5/12 |
| ramp_deceptive | 5/12 | 0/12 | 8/12 | 0/2 | 0/1 | 1/5 | 2/6 | 5/12 |

**Fact 1 is confirmed in full.** In arm_sparse, maze, maze_infeasible, maze_trap and maze_trap_twin the survivors are all 12 `ball` arms and 9 of 12 `buffer_scored` arms, and nothing else. Two additions:

- The 9 `buffer_scored` survivors are the first 9 scores in declared order. `buffer_scored` with `success_classifier`, `rnd` and `random` (the control score) was cut by index in all of those groups.
- In acrobot the cut is also by index, on top of 25 failures (section 3.5).

Per method, over the 11 groups (Round 1 arms only):

| Method | Promoted by index | Promoted on AUC | Pruned by index | Pruned on AUC | Failed |
|---|---|---|---|---|---|
| ball | 86 | 16 | 0 | 23 | 7 |
| buffer_scored | 63 | 8 | 32 | 29 | 0 |
| genetic | 0 | 25 | 82 | 17 | 8 |
| walk | 0 | 12 | 93 | 24 | 3 |
| visited_count | 0 | 9 | 43 | 10 | 4 |
| visited | 0 | 1 | 38 | 14 | 2 |
| own_success | 0 | 2 | 16 | 4 | 0 |
| phased | 0 | 1 | 7 | 2 | 1 |

No `ball` arm was ever pruned by index; every arm of the other six methods that met a tie was pruned.

Methods that never got past Round 1, by group:

- arm_sparse, maze, maze_infeasible, maze_trap, maze_trap_twin: genetic, own_success, phased, visited, visited_count, walk (all by index).
- maze_coinflip: the same minus genetic (one genetic arm went through on AUC).
- maze_narrow: own_success, phased, visited, walk (all by index).
- acrobot: genetic, own_success, phased, visited, visited_count, walk (index and failures).
- cartpole: visited. pendulum_sparse: own_success, phased, visited, visited_count. ramp_deceptive: buffer_scored, own_success, phased. These were cut on one-seed AUC.

Scores that never got past Round 1 in the index-cut groups: `steps_to_reward` and both `visit_count` forms (they belong to own_success and visited_count).

**The Round 1 budget could not show learning on these tasks, and later rounds prove they are learnable.** Round 1 AUC was 0 for all 62 arms in arm_sparse, maze, maze_infeasible, yet arms that got further reached, on single Round 3 seeds: arm_sparse up to 0.80, maze 0.77 (one seed of three; the other two were 0), maze_infeasible up to 0.79, maze_coinflip 0.72 to 0.87 (all 5 seeds of the leader). So the index cut removed six methods from tasks on which a real comparison was possible.

One direct sign of what was lost: in maze_coinflip the single `genetic` arm that went through on evidence (`genetic[p_task=0.5]/random`) became the Round 2 leader and its lead pruned 61 of the 62 other arms in the group, all `ball` and `buffer_scored` but one. Inference: with a fair cut, the non-ball methods would likely have changed the outcome in the other zero groups too. A rerun of Round 1 with a stratified cut would confirm it.

**The "decided by AUC" groups (inference).** Using the Round 2 within-arm seed sd as the noise scale:

| Group | Round 1 AUC range | Cut | Median within-arm sd at Round 2 | Losers within one sd of the cut | Spearman, Round 1 AUC vs Round 2 mean (survivors) |
|---|---|---|---|---|---|
| cartpole_swingup_sparse | 0 to 0.0063 | 0.0018 | 0.017 | 41 of 41 | 0.36 (p = 0.11, n = 21) |
| pendulum_sparse | 0.0007 to 0.157 | 0.0447 | 0.090 | 41 of 41 | 0.03 (p = 0.91, n = 17) |
| ramp_deceptive | 0.585 to 0.927 | 0.8857 | 0.037 | 38 of 41 | 0.66 (p < 0.01, n = 21) |

The cut key and the best loser's key differ by 0.00004 (cartpole) and 0.0001 (ramp_deceptive). The noise scale is taken at a 3x longer budget, so this is indicative only; several Round 1 seeds per arm would settle it.

**The dropped 4th component.** Had the ever-succeeded share been active, the winners would have differed: overlap with the actual winners would be 2/21 in maze_infeasible, 7/21 in maze_coinflip, 9/21 in arm_sparse, 11/21 in maze_narrow, 17/21 in maze. So there was a signal the rule discarded. It is not comparable across methods, so it is not a fix either. Note that `own_success` has no finite share in 7 of 11 groups and a finite one in 4: whether the component is active depends on run outcomes, not only on which methods are present.

### 3.2 Round 2 pruning (UCB below the leader's LCB)

297 arms were pruned at Round 2 before promotion; 132 more at Round 3.

| | Round 2 | Round 3 |
|---|---|---|
| Prunes | 297 | 132 |
| Pruned arm had 1 ok seed | 283 | 93 |
| ... and the leader also had 1 ok seed | 239 | 70 |
| Pruned arm's sd borrowed from the group spread | 283 (61 at the 0.05 floor) | 93 |
| Pruned arm's AUCs all zero | 254 | 54 |

**The degenerate case.** With one arm at AUC x and m - 1 arms at 0, each with one seed, the spread is x / sqrt(m). The leader's LCB is x - 2x / sqrt(m) and a zero arm's UCB is 2x / sqrt(m). The zero arms are pruned when 4 / sqrt(m) < 1, that is **m > 16, for any x** large enough to clear the floor (x > 0.2). Checked with the deployed `ucb_bounds`: x = 0.21, 0.3, 0.9 prune at m = 17, 30, 63 and not at m = 5, 16; x = 0.01 and 0.1 never prune. So the "wide prior" is narrowest exactly when most arms are tied at zero.

It happened in 5 groups at Round 2 and in arm_dense at Round 3:

| Group, round | Prunes at 1 seed | Leader when pruning | Leader's later seeds at that round |
|---|---|---|---|
| maze, 2 | 62 of 63 contenders | `ball[0.5]/critic_loss[max_mc]`: 0.321 | 0.0, 0.0 |
| maze_infeasible, 2 | 57 | `ball[0.8]/critic_loss[pos_value_loss]`: 0.221 (36 prunes); `ball[0.2]/rnd`: 0.379 (21) | 0.0, 0.0; 0.021, 0.267 |
| arm_sparse, 2 | 60 | `ball[0.8]/slope[abs]`: 0.352 (40); `ball[0.2]/random`: 0.404 (20) | 0.0, 0.105; 0.43, 0.381 |
| maze_coinflip, 2 | 61 | `genetic[0.5]/random`: 0.513 | 0.501, 0.123 |
| maze_narrow, 2 | 32 | `genetic[0.5]/rnd`: 0.647, 0.472, 0.773 (3 seeds) | - |
| arm_dense, 3 | 75 of 87 non-control arms | `visited_count[0.8,embedding]/count`: 0.740 (25); `walk[0.5]/critic_loss[pos_value_loss]`: 0.555 (21); `genetic[0.8]/slope[fast_minus_slow]`: 0.705 (20) | 0.077, 0.557, 0.645, 0.477; 0.021; 0.0, 0.299 |

- In maze, 62 arms were pruned because their one seed scored 0 (59 of them) while the leader's one seed scored 0.321. The leader's other two seeds then scored 0 and 0. The pruned arms are indistinguishable from the leader.
- Across all 376 one-seed prunes: in **168** the leader later produced a seed at or below the pruned arm's AUC; in 160 the leader's later seeds were all above it; in 48 the leader had no later seed.
- Consequence at promotion: in arm_sparse, maze, maze_coinflip and maze_infeasible only 2, 1, 2 and 6 arms were still live against a quota of 21, so **all live arms were promoted with no ranking at all**. Maze reached Round 3 with one arm, its inverted control and the two controls.
- The 3 groups maze_trap, maze_trap_twin and acrobot were all zero, so pruning never fired there (LCB -0.1, UCB +0.1 at one seed; -0.058, +0.058 at three). An all-zero group can never prune and keeps all its arms: maze_trap and maze_trap_twin took 44 arms each to Round 3.

So a zero-variance group makes every arm tied and pruning never fires; one non-zero seed in such a group makes it fire for everyone.

### 3.3 Round 2 promotions (score = UCB, 3 seeds per live arm)

Every live candidate had exactly 3 ok seeds at promotion.

| Group | Contenders | Live | Quota | Decided by |
|---|---|---|---|---|
| maze_trap | 63 | 63 | 21 | **Index.** All 63 UCBs equal 0.05774 (all AUC 0, sd at floor). |
| maze_trap_twin | 63 | 63 | 21 | **Index.** Same. |
| maze[lanes=5] | 21 | 21 | 7 | **Index.** Same. |
| maze_trap[trap_scale=0.5] | 21 | 21 | 7 | **Index.** Same. |
| maze_trap[trap_scale=2.0] | 21 | 21 | 7 | **Index.** Same. |
| acrobot_swingup_sparse | 5 (34 failed) | 5 | 2 | **Index.** Same. |
| arm_sparse | 63 | 2 | 21 | No ranking: all live promoted. |
| maze | 63 | 1 | 21 | No ranking. |
| maze_coinflip | 63 | 2 | 21 | No ranking. |
| maze_infeasible | 63 | 6 | 21 | No ranking. |
| maze_narrow | 63 | 25 | 21 | UCB. 2 of 21 winners differ from a ranking by mean. |
| cartpole_swingup_sparse | 63 | 61 | 21 | UCB. Same set as by mean (55 of 61 sds at the floor). |
| pendulum_sparse | 63 | 47 | 21 | UCB. 9 of 21 winners differ from a ranking by mean. |
| ramp_deceptive | 61 | 61 | 21 | UCB. **16 of 21 winners differ from a ranking by mean.** |
| pendulum_dense, arm_dense, claw | 0 | 0 | 0 | Empty close (by design). |

Totals: 160 promoted (65 by index, 84 on UCB, 11 with no ranking); 239 cut (129 by index, 110 on UCB).

**Index at Round 2.** In the all-zero groups the expansions are appended after the Round 1 survivors, so the index cut kept exactly the 21 original `p_task=0.5` arms in maze_trap and maze_trap_twin and dropped all 42 of their p_task variants. In the three variant groups it kept the first 7 `ball` arms and dropped 5 `ball` and all 9 `buffer_scored`. In acrobot it kept 2 of 5 `ball` arms.

**UCB rewards variance.** On ramp_deceptive 15 of the 183 Round 2 runs collapsed (AUC < 0.5; the median is 0.94). With 3 seeds a collapsed seed lowers the mean by about 0.3 and raises the UCB half-width from about 0.06 to about 0.6.

| ramp_deceptive | n | With a collapsed seed | Mean IQM | Median sd |
|---|---|---|---|---|
| Promoted | 21 | 15 | 0.706 | 0.514 |
| Cut | 40 | 0 | 0.920 | 0.024 |

All 15 arms with a collapsed seed were promoted and 40 arms with a higher mean than the lowest winner were cut. The same effect, weaker, on pendulum_sparse: the 9 displaced arms have means 0.61 to 0.66 and sds 0.03 to 0.09; the 9 that took their places have means 0.49 to 0.61 and sds 0.11 to 0.23.

### 3.4 Round 3: seeds, and what the stop left undecided

Ok seeds per arm with status `final` at stop:

| Ok seeds | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Arms | 166 | 33 | 11 | 4 | 249 |

**214 of 463 final arms have fewer than 5 ok seeds.** By group:

| Group | Final arms | Mean ok seeds | Mean AUC |
|---|---|---|---|
| claw | 89 | 5.00 | 0.944 |
| ramp_deceptive | 38 | 5.00 | 0.747 |
| pendulum_sparse | 29 | 4.76 | 0.729 |
| maze_narrow | 32 | 4.75 | 0.784 |
| pendulum_dense | 69 | 4.75 | 0.730 |
| maze_coinflip | 5 | 3.80 | 0.589 |
| arm_sparse | 6 | 2.67 | 0.531 |
| maze_infeasible | 7 | 2.14 | 0.410 |
| arm_dense | 13 | 1.85 | 0.408 |
| cartpole_swingup_sparse | 29 | 1.72 | 0.494 |
| maze | 4 | 1.50 | 0.129 |
| maze_trap_twin | 44 | 1.02 | 0.000 |
| acrobot, maze[lanes=5], maze_trap, maze_trap[0.5], maze_trap[2.0] | 6, 16, 44, 16, 16 | 1.00 | 0.000 |

- **Cause: the allocation compares raw-AUC UCBs across groups** (`scheduler.py:603`; the docstring at lines 34-35 itself says UCB is not comparable across step budgets, and it is no more comparable across tasks). After every arm had one seed, further seeds went to the groups with the highest AUC. Claw, where every arm scores about 0.94 and the runs are the most expensive, got 445 runs. The groups at zero got none after the first.
- **The anchors are starved too.** `uniform` has 5 ok Round 3 seeds in only 2 of 17 groups (claw, ramp_deceptive), 3 in pendulum_sparse, 2 in maze_coinflip and **1 in the other 13**. `point` has 5 in 4 groups. The report normalises against `uniform`.
- **Why final arms have fewer than 5 seeds:** only the stop. No final arm lost a seed to a failure. The 2 jobs in flight at the stop left `pendulum_dense/genetic[0.8]/slope[signed]` at 4 seeds and `pendulum_sparse/walk[0.5]/inverted[slope signed]` at 3; that is 2 of the 214.
- **Half-decided groups:** every group except claw and ramp_deceptive. Round 3 pruning runs after each result, so the set of final arms in those 15 groups is a snapshot, not a result. The budget stop did not fire.
- 132 arms were pruned at Round 3; 93 of them at one seed (75 in arm_dense, section 3.2). Only 5 had all 5 seeds.
- Minor: an arm with no result keeps UCB +inf while its first job is in flight, so the last such arm is given a second seed straight away (arm 1624, results 3021 and 3022).

### 3.5 Failures and retries

60 arms failed: 59 on acrobot_swingup_sparse (25 at Round 1, 34 at Round 2), 1 on arm_dense at Round 3.

- Errors: 118 of the failed runs on failed arms are `ValueError("Expected parameter loc ...")` (a non-finite policy output); 2 are `InvalidStartState` from `walk`.
- **Retries almost never helped.** On acrobot, 60 of 152 first attempts failed (39%) and 61 of 62 retries failed (98%). A fresh seed does not clear the failure, so it belongs to the configuration, not to chance (inference; the PPO workstream should confirm the cause).
- **Protected arms survive what ordinary arms do not.** `acrobot/point` failed seed 1 three times (seeds 1, 1001, 2001) and passed on the fourth attempt (3001). An ordinary arm is failed after two.
- All 13 acrobot Round 1 survivors failed at Round 2, with 21 of their 26 expansions. `buffer_scored` passed 12 of 12 runs at Round 1 and failed 48 of 68 at Round 2. What reached Round 3 on acrobot is 2 `ball` arms picked by index from 5, their 2 inverted controls and the controls, all at AUC 0.
- 27 of the 60 failed arms had one ok seed at the failing rung (AUC 0.0 in every case); 33 had none.
- No timeouts or hangs were charged to an arm in this sweep, and no job was killed for a dead arm (no "killed:" error in `results.jsonl`).
- By method: buffer_scored 24, ball 17, genetic 8, walk 4, visited_count 4, visited 2, phased 1.

### 3.6 `rung1_expand`

513 arms were added at Round 2: 444 p_task variants, 63 task-variant copies and 6 controls.

| Fate of the 507 non-control expansions | Arms |
|---|---|
| Pruned after one seed (section 3.2) | 188 |
| Cut by index at promotion | 129 |
| Cut on UCB at promotion | 76 |
| Reached Round 3 and still final | 72 |
| Failed (acrobot) | 21 |
| Pruned with 2+ seeds at Round 2, or pruned at Round 3 | 21 |

- **338 of 507 (67%) did not get a fair Round 2**: one seed, an index cut, or a failure.
- Expansions exist only for Round 1 winners. In the 8 index-cut groups that means p_task variants of `ball` and `buffer_scored` almost exclusively, so the p_task comparison inherits the Round 1 bias.
- The three variant groups (`maze[lanes=5]`, `maze_trap[trap_scale=0.5 / 2.0]`) contain only copies of the 21 index-chosen `ball` and `buffer_scored` arms. They never saw another method, and their Round 3 is 7 `ball` arms chosen by index.
- Where ranking was by UCB, expansions and Round 1 survivors competed on equal terms (3 seeds each): 82 non-control expansions and 78 of the 223 Round 1 survivors reached Round 3.

## 4. Worst cases, by adversarial reading

| Case | In the code | In this sweep |
|---|---|---|
| All-tied group at Round 1 | Index decides the whole cut (`scheduler.py:694`). | 8 of 11 groups; 311 pruned, 149 promoted. |
| All-tied group at Round 2+ | Same line; all-zero arms have identical UCB 0.05774. | 6 groups; 129 pruned, 65 promoted. |
| Compounding | Expansions take later indices, so an all-zero group promotes the same low-index arms twice. | maze_trap, maze_trap_twin and the 3 variant groups. |
| NaN `ever_succeeded` | Dropped for the group when any candidate has none, so keys stay comparable and nothing is reordered unfairly. But whether it is active depends on which arms are live, and on run outcomes for `own_success`. If every `visited` arm of a group failed, the component would switch on and rank methods by a diagnostic that is not comparable between them. | Never active (3-component keys in all 11 groups). No unfair reorder. |
| One-seed pruning | Borrowed sd shrinks as x / sqrt(m); the leader may itself have one seed (section 3.2). | 376 prunes; 309 with a one-seed leader. |
| Leader is a control | A protected arm can set the leader LCB and prune others. | 4 prunes at Round 3 with `point` leading. Sound in itself. |
| Controls the only live arms | If every candidate fails at Round 1 the quota is 0 and the group continues with controls only; `rung0_group_keys({})` returns an empty dict, no crash. | Did not happen. Nearest: maze, with 1 live non-control arm at Round 2. |
| Quota rounding | `ceil` adds at most one place: 62 -> 21, 37 -> 13, 21 -> 7, 5 -> 2. | No material effect. |
| Quota base | Counts pruned arms, not failed ones. | Acrobot Round 2: 34 failed, quota 2 from 5. arm_sparse: 61 pruned, quota 21 for 2 live. Inconsistent, and in both cases the quota was not what selected. |
| Protected and quota | Not counted, promoted outside it (`scheduler.py:677-693, 699`). | As designed in every group. |
| Arm fails on its last attempt | The whole arm is dropped, even with ok seeds in hand; retry allowance differs by method class. | 60 arms; 27 had an ok seed. |
| Promotion by UCB | Favours high variance; with 3 seeds IQM equals the mean, so there is no trimming to protect it. | ramp_deceptive, pendulum_sparse (section 3.3). |
| Cross-group UCB priority | Raw AUC compared across tasks. | 214 final arms short of 5 seeds; anchors at 1 seed in 13 groups. |
| Path dependence of pruning | `_prune` runs on each result with the bounds of that moment; a pruned arm never returns. | Replay in file order reproduces the state, so it is deterministic given arrival order, but the outcome depends on which arm's lucky seed arrives first. |
| Dict or set iteration | `_promoted_out` is a set used only for membership and saved sorted. `arm_space` uses sets only for membership; `_unique` and `dict.fromkeys` keep insertion order. | No hash-order dependence found. |
| Sort stability | The index is an explicit key, so stability is not relied on. | - |
| Order of dense copies | Dense-task copies are appended as each sparse group finishes Round 2, so their index depends on which group finished first. | Affects only tie-breaks in seed allocation on the dense tasks. |
| Zero-variance group | All bounds equal: pruning never fires, every arm gets every seed. | maze_trap and maze_trap_twin would have spent 220 Round 3 runs each on arms that are all at zero. |

## 5. Where the index order comes from

1. **Tasks:** `SPARSE_TASKS = tuple(n for n in TASKS.names() ...)` (`arms.py:52-54`).
2. **Methods:** `for method in METHODS.names()` (`arms.py:188`).
3. `Registry.names()` returns `sorted(self._classes)` (`registry.py:35-36`). So tasks and methods are in **alphabetical order**: ball, buffer_scored, genetic, own_success, phased, point, uniform, visited, visited_count, walk.
4. **Scores within a method:** declared order in `_population_scores()` (`arms.py:127-137`): success_band sgs, pq; slope signed, abs, fast_minus_slow; critic_loss pos_value_loss, max_mc, abs_gae; critic_value; success_classifier; rnd; random.
5. The scheduler adds arms in that order (`scheduler.py:304-305`) and the index is the position in `_states`.

So `ball` and `buffer_scored` come first only because of their names. Each group's first 21 non-protected arms are the 12 `ball` arms and the first 9 `buffer_scored` scores, and 21 is the quota `ceil(62 / 3)`. Had the method been named differently the survivors would have been different.

Expansions are appended later, in survivor order, as `controls + [p_task 0.2, p_task 0.8, task variants]` per survivor (`arms.py:204-210, 251-266`).

## 6. Effect on the results

Verified:

- The method comparison on arm_sparse, maze, maze_infeasible, maze_trap, maze_trap_twin, acrobot and the three variant groups is a comparison of `ball` and `buffer_scored` only (plus one `genetic` arm on maze_coinflip and the evidence-promoted arms on maze_narrow).
- Any count of "survivors per method" or "arms reaching the final round" measures list position. `ball` has 148 final arms and 503 arms in total mostly because it was first.
- Within the groups that did learn, Round 2 collapsed four of them to 1 to 6 arms on one seed each.
- The dense-task copies are copies of Round 3 entrants, so arm_dense, pendulum_dense and claw inherit every bias above, and arm_dense then lost 75 of its 87 non-control arms to one-seed pruning.
- Per-task normalisation rests on a one-seed `uniform` anchor in 13 of 17 groups.

Inference: rankings of methods across tasks from this sweep are not supported. What would confirm or refute it: rerun Round 1 and Round 2 for the 8 index-cut groups with a stratified or randomised cut and compare the survivors' Round 3 AUCs with those of the methods that were excluded.

## 7. Fix requirements (specification, no code)

**R1. No decision by position.** No promotion, pruning or allocation outcome may depend on arm index, enumeration order, arm name or insertion time. Ties are broken by a random draw from a generator whose seed is stored in the scheduler state and written with the decision.

**R2. Ties are detected and declared.** Before a cut, the scheduler computes the set of candidates whose score equals the score at the cut. If that set spans the cut, the decision record says so, with the size of the set and how it was resolved.

**R3. No cut without evidence.** If all candidates of a group have equal keys (or the tied set at the cut is larger than a stated share of the quota), the group does not use the ordinary cut. It either (a) promotes by stratified sampling, with at least one arm per method and per score family, places beyond that drawn at random; or (b) repeats the rung with more budget or seeds; or (c) is marked "no signal at this rung" and promoted whole or dropped whole by a rule set in advance.

**R4. Every method reaches a round where the task can be learned.** A method may be removed from a group only on a comparison in which at least one arm of the group scored above zero, or by an explicit recorded rule.

**R5. Promotion ranks by a location estimate.** Promotion uses the mean or IQM (or a lower bound), never the upper bound. The upper bound is for exploration order only.

**R6. Pruning needs its own data on both sides.** No arm is pruned with fewer than a set minimum of ok seeds (at least 2, preferably the rung's full count), and no arm acts as leader with fewer. A borrowed sd may order exploration but may not prune.

**R7. The one-seed prior must be wide and must not shrink with ties.** If a prior sd is kept for exploration, it comes from within-arm seed variance pooled over the group (or a fixed fraction of the score range), not from the std of per-arm means.

**R8. Quota base is consistent.** The quota counts the same set at every rung, and the rule for failed and pruned arms is the same. When the live candidates are fewer than the quota, the record says no selection took place.

**R9. Failures are not evidence about an arm unless shown to be.** Retry allowance is the same for every arm. An arm with ok seeds is ranked on them and flagged, not dropped. A group or task whose failure rate passes a threshold halts for diagnosis instead of eliminating arms one by one. Failure cause (training error, timeout, killed) is recorded and only training errors count against an arm.

**R10. Allocation is fair within a group and comparable across groups.** Priority across groups uses a normalised quantity or a per-group round-robin, never raw AUC. Controls get their full seed count before any arm in their group is compared against them. No group's final rung is reported until its anchors have the full count.

**R11. Expansions are not handicapped.** New arms are judged only after they have the same number of seeds as the arms they compete with, and take part in ties on equal terms (R1).

**R12. Every decision is logged.** For each promotion and prune: group, rung, candidates, their scores and seed counts, quota, tied set, winner set, the reason class (evidence, tie-draw, stratified, no-selection, failure) and the random seed. The report shows, per group and method, how many arms left for each reason.

**R13. A stop leaves a group in a declared state.** The report marks each group as complete or partial, with seeds per arm, and does not rank partial groups together with complete ones.

## 8. Tests that would have caught each problem

| Test | Catches |
|---|---|
| **Permutation invariance.** Run the scheduler on the same results with the arm list shuffled (several permutations). With distinct keys the survivor set is identical; with ties the distribution of survivors over tie-break seeds is the same for every permutation. | Index cut at Round 1 and Round 2 (3.1, 3.3). |
| **Rename invariance.** Rename methods so their alphabetical order reverses; survivors, mapped back, are unchanged in distribution. | Section 5. |
| **All-zero group.** 62 arms of 8 methods, all keys equal: assert every method has a survivor (or the group is flagged "no signal"), and that the decision record says "tie". | Fact 1. |
| **All-zero group at rung 1**, with expansions appended: assert expansions are promoted at the same rate as originals. | 3.3, 3.6. |
| **Tie-break determinism.** Same recorded seed gives the same survivors; a different seed gives different ones in an all-tied group; the seed is in the saved state and survives `load`. | R1. |
| **Lucky-seed property test.** m arms with one result each, one at x and the rest at 0, for m in 2..100 and x in (0, 1]: assert nothing is pruned. | 3.2. |
| **Leader regression.** A leader with one seed at 0.3 then two at 0: assert no arm with one seed at 0 was pruned in between. | maze, maze_infeasible. |
| **Minimum-seeds property.** Over random result streams (Hypothesis), every pruned arm and its leader had at least the minimum ok seeds at the time. | 376 one-seed prunes. |
| **Prior does not shrink.** Adding zero-AUC arms to a group never narrows another arm's interval. | R7. |
| **Promotion ignores variance.** Two arms, seeds (0.94, 0.94, 0.94) and (0.94, 0.0, 0.91), quota 1: the first is promoted. | ramp_deceptive (3.3). |
| **Promotion is monotone.** Raising one seed's AUC of an arm never moves it out of the promoted set; lowering one never moves it in. | Same. |
| **Scale invariance of allocation.** Multiply one group's AUCs by a constant: the number of seeds each group receives by a fixed job count does not change. | 3.4. |
| **Anchors first.** At any point where an arm at rung r has k seeds, its group's controls have at least k. | One-seed anchors. |
| **Retry parity.** A protected and an ordinary arm with the same failure pattern end in the same status. | 3.5. |
| **Failure storm.** A group where 40% of runs fail: assert the scheduler flags the group and does not mark more than a set share of arms failed. | Acrobot. |
| **Failed seed with ok seeds.** An arm with 2 ok seeds and one seed failed twice is still ranked. | 27 arms. |
| **Quota base.** Quota for a group is the same whether k arms were pruned or failed earlier; when live < quota the record says "no selection". | Section 4. |
| **Key-length stability.** Removing or failing one arm with no ever-succeeded share does not change the relative order of the others. | NaN component. |
| **Decision log completeness.** After a simulated sweep every stopped arm has exactly one logged reason, and the counts by reason add up to the number of stopped arms. | R12. |
| **Replay equals state.** Feeding `results.jsonl` back through the scheduler reproduces `scheduler.json` (this audit's `replay.py`, as a regression test on a small fixture). | Guards all of the above. |
| **End-to-end fairness simulation.** Synthetic arms with a known true ranking and realistic seed noise, including an all-zero first rung: over many simulated sweeps, the probability that a method reaches the final rung does not depend on its position, and the best arm reaches it at least a stated share of the time. | The whole design. |

## 9. Verified, and not

Verified by replay or code read at `827bf3e`: every count and table above; the decision rules in section 2; the index order in section 5; the pruning threshold in section 3.2 (run through the deployed `ucb_bounds`).

Inferences, marked where they appear: that Round 1 AUC cuts on cartpole, pendulum_sparse and ramp_deceptive were within noise; that the excluded methods would have changed the outcome; that acrobot failures are a property of the configuration; that the cross-task rankings are unsupported.

Not checked: the cause of the acrobot non-finite policy outputs; whether `reached_reward` at step 0 is identical across arms because of a shared policy initialisation; the report's normalised numbers; anything in W&B. No tests were run.

## Appendix: scripts and outputs

All under `audit2/w2/`:

- `replay.py`: the replay; writes `decisions.json`.
- `analyze0.py`: Round 1 decisions, survivor table, index layout.
- `analyze1.py`: Round 2 promotions, UCB prunes, final-rung seed counts, failures, expansions.
- `analyze2.py`: one-seed prune leaders, the m > 16 threshold, ramp_deceptive, acrobot, allocation order, Round 1 predictiveness, the 4th-component counterfactual.
- `analyze3.py`: terminal fate of every arm by method, group, p_task and score.

Run each with `cd /Users/theelusivegerbilfish/Python_Projects/bucketing-sweep && uv run python <script>`.
