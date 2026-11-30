# W5: what the data actually supports

Everything here is recomputed from `runs`, `curve_points`, `run_history` and the state files with my own code (`audit2/w5/`). The `res_*` tables were only used as the thing being checked. Round names: Round 1 = `round 0` (8.07M steps, 1 seed), Round 2 = `round 1` (24.2M, 3 seeds), Final = `round 2` (72.6M, 5 seeds). "Learned" means some evaluation reached success >= 0.5.

## 0. The five things that change how every table must be read

1. **Plain PPO has one final-round seed in 13 of 17 task groups.** `uniform` final-round ok seeds: 1 in thirteen groups, 2 in maze_coinflip, 3 in pendulum_sparse, 5 only in claw and ramp_deceptive (`s9_out.txt`). The scheduler issues jobs in order of UCB (`scheduler.py` `_ucb_batch`), and an arm at AUC 0 has the lowest UCB, so the anchor ran last and the stop caught it.
2. **The pipeline scores every final-round arm on the group's fewest-seeds member** (`analysis.py:_group_board`, `common = min(seeds_ok)`). Because of point 1, the leaderboard, "front-runner" and `res_method_effect.best_arm` are **seed-0-only rankings in 13 of 17 groups**, with up to 4 seeds per arm discarded. Example: maze_narrow's pipeline #1 is `genetic[p_task=0.8]/critic_value` at 0.974 (seed 0); on its 5 seeds its IQM is 0.741, rank 28 of the 5-seed arms. pendulum_dense's pipeline #1 (`ball/slope[signed]`, 0.925) is rank 45 on all seeds (`s8_out.txt`).
3. **The list-order tie-break also decided Round 2 to Final**, not just Round 1. In acrobot, maze_trap, maze_trap_twin, maze[lanes=5] and both trap_scale variants every Round 2 arm had UCB 0.0577 exactly, and index order chose the finalists (`s2_r1promo.py`).
4. **Round 2 promotion ranks by UCB = IQM + 2·sd/√n, which rewards variance.** In ramp_deceptive the promoted set overlaps the top-21-by-IQM set in only 5 of 21; promoted arms have mean IQM 0.705 and 12 of 21 have a failed seed; non-promoted arms have mean IQM 0.920 and none has a failed seed. All 15 `ball` arms (45/45 runs learned, mean AUC 0.926) were dropped; arms such as `walk/critic_loss` with AUCs [0.946, 0.0, 0.804] went through (`s6_out.txt` A).
5. **Seeds are shared blocks, not independent draws.** The same seed number is hard or easy for every arm: seed explains 55% of final-round AUC variance in ramp_deceptive, 28% in maze_narrow, 61% in maze_narrow at Round 2 (two-way decomposition, `s6_out.txt` B). The same (arm, seed) at Round 2 and Final correlates at r = +0.85 (maze_narrow), +0.96 (ramp_deceptive), +0.94 (maze_coinflip) after removing the arm mean (`s6_out.txt` C). So final-round seeds 0-2 are not a fresh test of arms selected on Round 2 seeds 0-2; only seeds 3-4 are.

## 1. Contamination map

My re-derivation of the Round 1 cut from `results.jsonl` + `scheduler.json` reproduces the scheduler's survivor set exactly in all 11 groups (`s1_contam.py`), and Round 1 AUCs in `runs` match `results.jsonl` with 0 mismatches.

| Group | Round 1 class | Round 1 detail (quota 21 of 62 unless noted) | Round 2 to Final |
|---|---|---|---|
| arm_sparse | **(c) list order** | 62-way tie, all 21 slots by index: ball 12, buffer_scored 9 | 60 of 63 arms stopped after 1 seed; 2 promoted |
| maze | **(c)** | same 62-way tie, ball 12, buffer_scored 9 | 62 of 63 stopped after 1 seed; 1 promoted |
| maze_infeasible | **(c)** | same | 57 of 63 stopped after 1 seed; 6 promoted |
| maze_trap | **(c)** | same | **also list order**: 63-way UCB tie, 21 slots |
| maze_trap_twin | **(c)** | same | **also list order**: 63-way tie |
| acrobot_swingup_sparse | **(c)** | 25 of 64 arms crashed; 37 contenders, quota 13; 1 arm "ahead" with AUC 0.0001, 12 slots from a 36-way tie: ball 5, buffer_scored 8 | **also list order**: 5-way tie, 2 slots |
| maze_coinflip | **(c)**, 1 slot by evidence | 1 genetic arm with AUC 0.046; 20 slots from a 61-way tie: ball 12, buffer_scored 8 | 61 of 63 stopped after 1 seed; 2 promoted (both genetic) |
| maze_narrow | **(b) partly ties** | 9 arms with AUC > 0 by evidence; 12 slots from a 53-way tie by index. Winners: ball 12, genetic 5, buffer_scored 3, visited_count 1 | by UCB, no tie at the cut; 32 of 63 stopped after 1 seed |
| cartpole_swingup_sparse | **(a) evidence**, weak | no tie at the cut, but every AUC <= 0.0063 and 0/62 learned; Round 1 to Round 2 rank agreement rho = +0.36 | by UCB, no tie |
| pendulum_sparse | **(a) evidence**, noise | no tie; Round 1 to Round 2 rho = -0.14, so the cut carried no information | by UCB; 29 non-promoted arms had higher IQM than the worst winner |
| ramp_deceptive | **(a) evidence**, wrong axis | no tie; all 62 arms within 0.876-0.927 on one easy seed (the failures happen on seeds 1 and 3, never run in Round 1) | by UCB; variance-seeking, see point 4 |
| maze[lanes=5], maze_trap[0.5], maze_trap[2.0] | inherited **(c)** | arms are copies of maze / maze_trap survivors: ball 12, buffer_scored 9 | **list order**: 21-way tie, 7 slots, all ball |
| claw, arm_dense, pendulum_dense | inherited mix | copies of every finalist config, so the ball/buffer_scored share comes from (c) groups | enter at Final |

Why (c) matters, shown by data: in the two groups where a non-ball family got through, it beat ball. maze_coinflip Round 2: genetic learned 6/7 runs, ball 7/36, buffer_scored 0/24. maze_narrow Round 2: genetic 41/45, ball 10/52. In arm_sparse, maze, maze_infeasible and the trap mazes, genetic, walk, visited, visited_count, own_success and phased never ran beyond one 8M-step seed.

## 2. Final round per task group

Full per-arm tables (every arm, AUCs per seed, IQM, mean, CI, difference from uniform, exact permutation p, BH p, and the pipeline's k / IQM / verdict beside them) are in `audit2/w5/s3_final_tables.md`.

**Checks of the pipeline.** My IQM and bootstrap (seed 0, 2,000 resamples) equal `resetsweep.sweep.stats` to 1e-12 on every arm. All 463 `res_leaderboard_r2` rows reproduce: 0 IQM mismatches, 0 CI mismatches. `p_perm`, `p_bh` and verdicts reproduce exactly in claw (88 rows), ramp_deceptive (37) and pendulum_sparse (28). The claw dense check reproduces (77 doesn't hurt, 10 inconclusive, 1 hurts = `point`). The arithmetic is right; the inputs are the problem (points 1 and 2). The leaderboard also omits arms pruned during the final round: 132 arms, e.g. 75 of 88 in arm_dense, 20 of 89 in pendulum_dense.

| Group | uniform AUCs | point AUCs | Arms (seeds histogram) | Best arm on all its seeds | Beat uniform |
|---|---|---|---|---|---|
| arm_sparse | 0 (n=1) | 0 (n=1) | 4 ball: 5,5,2,2 | ball[0.2]/random IQM 0.722: 0.604 0.771 0.792 **0.000** 0.797 | 4/4 arms; 12/14 runs learned |
| cartpole | 0 (n=1) | 0 (n=1) | 29: n=2 x21, n=1 x8 | genetic[0.5]/critic_value 0.620 (n=2) | 29/29 arms; 49/50 runs learned |
| maze | 0 (n=1) | 0 (n=1) | 2 ball: n=3, n=1 | ball[0.5]/critic_loss[max_mc]: 0.774 0 0 | 1 run of 4 learned |
| maze_coinflip | 0, 0 | 0, 0 | 4 genetic: 5,5,5,2 | genetic[0.2]/random 0.856: 0.774 0.869 0.824 0.874 0.874 | 4/4 arms; 16/17 runs |
| maze_infeasible | 0 (n=1) | 0 (n=1) | 12: n<=3 | ball[0.2]/rnd 0.671 (n=3) | 7/12 arms; 13/22 runs |
| maze_narrow | 0 (n=1) | 0 (n=1) | 41: n=5 x34 | 3 genetic arms at 0.889-0.891 | 40/41 arms; 168/193 runs; 28 arms with all >=3 seeds above 0 |
| pendulum_sparse | 0.631 0.779 0.683 | 0.781 0.891 0.866 0.255 0.676 | 42: n=5 x24 | genetic[0.8]/inverted(slope) 0.869 | 19 of 29 arms on mean; smallest p 0.054, BH 0.64 |
| ramp_deceptive | 0.974 **0** 0.971 **0** 0.974 | 0.977 0.927 0.973 0.924 0.960 | 37: all n=5 | 10 genetic arms at 0.973-0.974 | 29 of 38 on mean (point included); smallest p 0.119, BH 0.93 |
| claw | 0.871 0.887 0.952 0.973 0.960 | mean 0.693 | 87: all n=5 | ball[0.5]/critic_loss[abs_gae] 0.967 | 74/87 on mean, mean gap +0.018; smallest p 0.016, BH 0.61 |
| pendulum_dense | 0.199 (n=1) | 0.924 0.813 0.784 0.874 0.824 | 87: n=5 x60 | visited[0.8] 0.857 | 88/88 on mean (point included), against one uniform run |
| arm_dense | 0.126 (n=1) | 0 (n=1) | 86: n=1 x79 | 2-seed arms only | 14 on mean, against one uniform run |
| acrobot, maze[lanes=5], maze_trap x3, maze_trap_twin | 0 (n=1) | 0 (n=1) | all n=1 (one n=2) | every AUC is 0 | none |

Pipeline verdicts at the final round: 0 "better", 0 "worse" anywhere. That is correct given its rules, and it is also the only possible outcome (section 4).

## 3. The questions

### Q1. Does choosing start states help at all on sparse tasks?

Groups where uniform is 0 and some arm learned: arm_sparse, cartpole, maze, maze_coinflip, maze_infeasible, maze_narrow.

| Group | uniform, all rounds | Non-control at Final (runs learned) | Fresh seeds 3-4 | Round 2, whole population, within 24M steps | Horizon-matched Fisher vs uniform |
|---|---|---|---|---|---|
| maze_narrow | 0/5 runs (seeds 0,1,2) | 168/193, genetic 145/147 | 64/73 | 62/122 vs uniform 0/3 | 139/193 vs 0/3, p = 0.024 |
| maze_coinflip | 0/6 runs | 16/17 (genetic) | 6/6 | 13/67 vs 0/3 | 13/17 vs 0/3, p = 0.031 |
| cartpole | 0/5 runs | 49/50, six families | none run | 45/185 vs 0/3 | 8/50 vs 0/3, p = 1.0 (learning happens after 24M); at 72M 49/50 vs 0/1, p = 0.039 |
| arm_sparse | 0/5 runs | 12/14 (ball) | 3/4 | 9/68 vs 0/3 | 6/14 vs 0/3, p = 0.51 |
| maze_infeasible | 0/5 runs | 13/22 | none run | 12/75 vs 0/3 | p = 0.55 |
| maze | 0/5 runs | 1/4 | none run | 4/65 vs 0/3 | p = 1.0 |

Honest answer: **yes in direction, weakly established in size.** In five tasks with any learner, plain PPO and the fixed start learned in 0 runs each while curriculum arms learned in most runs, with AUC gaps of 0.5-0.9, far above any seed noise. The treatment side is solid (hundreds of runs, including seeds never used for selection). The control side is not: one uniform run at the full budget per task, three at one-third budget. One failed run bounds uniform's success probability at 72M only below 0.95.

Is it seed luck? For the arms, no: maze_narrow genetic learned on 145/147 runs across all five seeds; uniform failed on seed 0, the easiest seed for the arms (seed mean 0.916). For individual arms, partly: `arm_sparse/ball[0.2]/random` has one of five seeds at exactly 0, `maze/ball/critic_loss[max_mc]` learned on 1 of 3. The unselected Round 2 rates (arm_sparse 9/68, maze 4/65, maze_infeasible 12/75) say the typical ball/buffer_scored arm usually does not learn within 24M; the high final-round rates are for arms picked because they did. Round 2 for the same configs agrees in sign: `arm_sparse/ball[0.2]/random` learned on 3/3 Round 2 seeds, then 4/5.

Counter-evidence to keep: on acrobot, maze[lanes=5] and the four trap mazes nothing learned at all (0 of 609 non-control Round 2 runs), and only ball and buffer_scored were tried there.

### Q2. Which method families help where? (evidence-decided Round 1 only)

- **cartpole**: at Final six families are indistinguishable (family mean AUC 0.51-0.55, n <= 2 per arm, Kruskal-Wallis p = 0.35). ball was cut at Round 1 on AUCs below 0.007. Nothing.
- **pendulum_sparse**: family means 0.66-0.74 against uniform 0.70 and point 0.69; arm variance share 0.00 at both rounds. No family effect.
- **ramp_deceptive**: the real signal is which seeds fail. Uniform fails seeds 1 and 3. Arms solving all 5 seeds: genetic 10 of 18, walk 0 of 14, visited_count 0 of 4, visited 0 of 1. But `point` also solves all 5 (0.953), and the 10 genetic arms beat it by +0.017 only. And ball, the most reliable family at Round 2 (45/45), was eliminated by the UCB rule. Suggestive: "something other than uniform starts avoids the trap"; not "genetic is best".
- **maze_narrow** (class b): genetic 145/147 runs learned (family median IQM 0.857) vs ball 20/41 (0.34) and visited_count 3/5. Arm variance share 0.25, ICC +0.32, p = 1e-7. This is the one family difference the data supports, with the caveat that 11 ball arms entered by list order rather than merit, and walk, visited, own_success and phased were cut on one seed.
- Unselected Round 1 (62 arms, 1 seed, all families): only pendulum_sparse, ramp_deceptive and maze_narrow show anything at 8M steps; maze_narrow genetic 4/12 learned vs 2/50 for everything else.

### Q3. Does the score matter versus the random score?

No detectable effect.

- Final round, scored arm vs its `random` twin (same task, method, p_task), pairs with >= 3 common seeds: 68 pairs, mean paired difference **-0.0025**, range -0.23 to +0.13. All pairs: 53 better, 63 worse.
- Scored vs `inverted` twin, >= 3 common seeds: 40 pairs, mean **+0.026**, range -0.18 to +0.28. The all-pairs figure (+0.083, 47 better / 20 worse) is biased: inverted arms entered at the final round unselected and many were pruned after one zero seed, while their scored twin had been selected.
- The best arm is a `random` or `inverted` score in arm_sparse, maze_coinflip and maze_narrow. In ramp_deceptive, `genetic/slope[signed]`, `slope[fast_minus_slow]` and both inverted versions give the same AUCs to 0.002 on every seed (16 such near-identical pairs), so there the score does not change behaviour at all.
- Round 1 (unselected): random's rank among its method's 12 scores flips between methods on one task (pendulum_sparse: 11/11 scored arms above random for ball, 0/11 for buffer_scored). One seed; noise.
- The pipeline's own contrasts agree: `score_vs_random` 0 decided of 1,123, `score_vs_inverted` 0 of 141.

### Q4. Traps, dense checks, pruning quality

- **Traps**: unanswerable. maze_trap and maze_trap_twin each had 0/189 Round 2 runs and 0/42-43 final runs learn. A trap-vs-twin difference of 0 - 0 says nothing. Only ball and buffer_scored were tested, chosen by list order twice.
- **Dense checks**: only claw has a usable control. There, 77 of 88 arms "don't hurt" (verified), mean gap vs uniform +0.018, and by method: ball +0.027, walk +0.027, genetic +0.023, visited_count +0.013, buffer_scored +0.004, own_success -0.007. arm_dense and pendulum_dense compare against a single uniform run (0.126 and 0.199); `point` scores 0.84 on pendulum_dense, so "every arm beats uniform" there mostly says uniform is unusually bad, on one seed.
- **Pruning quality**: poor, for four separate reasons: list-order ties at Round 1 (7 groups) and Round 2 (6 groups); variance-seeking promotion (point 4); arms stopped after a single Round 2 seed (arm_sparse 60/63, maze 62/63, maze_coinflip 61/63, maze_infeasible 57/63, maze_narrow 32/63), including 20 one-seed arms that had AUC > 0; and Round 1 to Round 2 rank agreement that is only good in maze_narrow (+0.89) and ramp_deceptive (+0.66), and negative in pendulum_sparse (-0.14).

## 4. Statistics

**Seed noise and detectable difference** (two-sample t-test, 80% power, two-sided 0.05: 3.07 SD at 3 vs 3, 2.02 SD at 5 vs 5):

| Group | Within-arm SD (Final) | Detectable at 3 seeds | at 5 seeds |
|---|---|---|---|
| claw | 0.024 | 0.07 | 0.05 |
| cartpole | 0.104 | 0.32 | 0.21 |
| pendulum_sparse | 0.164 | 0.50 | 0.33 |
| pendulum_dense | 0.167 | 0.51 | 0.34 |
| maze_coinflip | 0.202 | 0.62 | 0.41 |
| maze_narrow | 0.257 | 0.79 | 0.52 |
| arm_sparse, arm_dense, maze_infeasible | 0.26-0.30 | 0.80-0.91 | 0.53-0.60 |
| ramp_deceptive | 0.398 | 1.22 (impossible) | 0.81 |

So only "learns vs never learns" contrasts are detectable. Differences between arms that both learn are below the floor everywhere except possibly claw.

**The test as built cannot return "better".** Exact permutation minimum p: 3 vs 3 = 0.10, 5 vs 3 = 0.018, 5 vs 5 = 0.008, 5 vs 1 = 0.167. BH at q = 0.10 over a family of m then needs many arms at the minimum simultaneously: at 3 vs 3, all m; at 5 vs 5, 3 arms for m = 37 and 7 for m = 88. In simulation the 3 vs 3 test has power 0 at alpha 0.05 for any effect, and 5 vs 5 has 9% power for "always solves" vs "solves 60%" (the ramp_deceptive case). "No clear difference" from this pipeline is not evidence of no difference.

**Validity.** I did not check Colas et al. directly, so I do not cite it; my own simulation (`s6_stats.py` F, 20,000 runs each): the exact test holds its level under identical distributions (0.047 at 5 vs 5; 0.096 at the 0.10 level for 3 vs 3) and is conservative for bimodal data (0.019). It is anti-conservative when variances differ: 0.077 at 5 vs 5 with SD ratio 4, and **0.166** at 5 vs 3 when the 3-seed side is the noisier one. That matches the pendulum_sparse layout (uniform n = 3). Larger problems than the test itself: seeds are shared blocks (an unpaired test wastes the pairing; the paired exact test has minimum p 0.0625 at 5 seeds); arms were selected on overlapping seeds while the control was not; unequal seed counts come from outcome-dependent stopping; and every test in a family shares one control sample.

**Round 2 ICC, full data**: pooled over groups (group-centred, 413 arms, 1,229 runs) **-0.026**; restricted to the 8 groups with any non-zero AUC, -0.028. Fact 5 holds. Per group: cartpole +0.06, maze_narrow -0.03, pendulum_sparse -0.05, ramp_deceptive -0.04. Final round pooled +0.051; only maze_narrow (+0.32) and claw (+0.21) are clearly positive.

**What to report as what.**

- Finding: none meets a conventional bar with the control seeds available. Closest: curriculum arms learn maze_narrow and maze_coinflip where plain PPO does not.
- Suggestive: Q1 in cartpole and arm_sparse; genetic over ball in maze_narrow and maze_coinflip; non-uniform starts avoid ramp_deceptive's failing seeds; tiny positive shift on claw.
- Nothing: any ranking of scores, score vs random, p_task, trap vs twin, any per-arm ordering among learners, anything on acrobot, maze, maze[lanes=5], trap mazes, arm_dense, pendulum_dense.

## 5. Cost-adjusted view

Equal-wall AUC from `perf/wall_s` at each evaluation, horizon = median wall of the group's final-round uniform runs (`s7_cost.py`). Caveat: the horizon rests on one uniform run in most groups, and plain-PPO wall time varies about 11% between seeds.

- **ramp_deceptive**: the front-runner loses its lead. `point` goes from rank 11 to **rank 1** per second (0.946); best genetic 0.945-0.946. Genetic costs 1.11x uniform.
- **claw**: the per-step #2, `visited_count[embedding]` (2.42x wall), falls to rank 68 of 89. buffer_scored (2.27x), visited (2.03x) and visited_count (2.22x) drop below uniform as families (0.85, 0.84, 0.87 vs 0.911). ball, walk and genetic keep a +0.02 edge. Uniform moves from rank 78 to 59.
- **cartpole**: order reshuffles (rank correlation 0.63); `buffer_scored/success_classifier` falls from 2 to 13; genetic[0.8]/random leads per second. With n = 2 this is noise either way.
- **maze_narrow, maze_coinflip, maze_infeasible, arm_sparse, pendulum_sparse**: no change in who leads (rank correlations 0.92-1.0); methods cost 1.1-1.35x uniform, and uniform is at 0 or within noise.

## 6. Conclusions

### The sweep CAN support

1. **Plain PPO and the fixed start did not learn five sparse tasks that some curriculum arm learned** (arm_sparse, cartpole, maze_coinflip, maze_infeasible, maze_narrow). Evidence: uniform and point 0 learned runs in every round; arms 12/14, 49/50, 16/17, 13/22, 168/193. Caveats: one uniform run at full budget (two in maze_coinflip); arms were selected; holds per second too.
2. **On maze_narrow, the genetic method learns reliably and ball does not.** 145/147 vs 20/41 runs, across five seeds; same sign at Round 2 and in maze_coinflip. Caveat: other families were cut after one seed.
3. **Among survivors, arms are not separable from seed noise.** Round 2 ICC -0.03; final ICC +0.05; zero decided verdicts; detectable difference 0.2-0.8 AUC.
4. **The score makes no measurable difference versus random or inverted.** Mean paired difference -0.003 over 68 pairs. Caveat: this is "not detected at this power", and some scores are provably inert on ramp_deceptive.
5. **On claw, start-state curricula do not hurt and may help by about 0.02 AUC per step**; the side-model-heavy methods lose that per second.
6. **Nothing tested learns acrobot or the trap mazes at these budgets**, where "tested" means ball and buffer_scored only.
7. **Seed identity is a large shared effect** (up to 55% of variance), so future comparisons should be paired by seed.

### The sweep CANNOT support, despite appearances

1. **"ball is leading."** ball is the pipeline's front-runner in arm_sparse, maze, maze_infeasible, the trap mazes and variants because ball is first in the arm list and won two rounds of ties there. Where it met genetic it lost; in ramp_deceptive it was the most reliable family and was pruned anyway. Its "wins" at AUC 0.000 are alphabetical.
2. **Any dashboard front-runner or "leading arm" outside claw and ramp_deceptive.** They are seed-0 rankings (point 2).
3. **"buffer_scored survives well."** Second in list order, nothing more: 0/24 learned on maze_coinflip, 1/27 on arm_sparse.
4. **"No arm is better than uniform."** The test could not have said otherwise.
5. **"Random / inverted beats the designed scores"** (top of several boards). Within noise.
6. **Any trap-vs-twin, lanes=5, trap_scale or p_task conclusion.** Zero learners, or n = 1.
7. **"Curricula massively help on pendulum_dense and arm_dense."** One uniform run each; `point` matches the arms on pendulum_dense.
8. **`res_overall` normalised scores** (several configs at 1.0): built from 1-2 groups at k = 1, with intervals such as -4.2 to 1.6.
9. **That Round 1 selection worked in the "evidence" groups.** It ranked on noise (pendulum_sparse), on AUCs below 0.007 (cartpole), or on an easy seed (ramp_deceptive).
10. **Generalisation of maze_infeasible results**: arms reach eval success there despite the task's name; I did not investigate why.

## Not verified

- Why seeds behave as shared blocks (shared environment randomness vs initialisation); I measured it, not its cause.
- The Colas et al. claim itself; replaced by my own simulation.
- What `uniform` samples from on pendulum_dense / arm_dense, and why it is so low there.
- Round 2 promotion re-derivation uses end-of-round values; in 5 groups with heavy one-seed pruning it does not reproduce the winner set exactly (expected: pruning happened mid-round), so for those I report counts, not a replay.

## Appendix: scripts and outputs (all in `audit2/w5/`)

`common.py` (loaders, own IQM and bootstrap) · `s1_contam.py` (Round 1 cut) · `s2_r1promo.py` (Round 2 cut) · `s3_final.py` → `s3_final_tables.md`, `s3_summary.json`, `final_*.json` · `s4_q1.py` · `s5_q234.py` → `s5_out.txt` · `s6_stats.py` → `s6_out.txt` · `s7_cost.py` → `s7_out.txt` · `s8_verify.py` → `s8_out.txt` · `s9_misc.py` → `s9_out.txt`. Run with `cd <repo> && uv run python <script>`. Note: an early run of `s1`/`s3` wrote its output files into the repo root by mistake; I moved them out immediately and the repo is unchanged (`git status` clean).
