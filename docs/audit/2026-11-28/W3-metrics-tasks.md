# W3: validity of the measurements and of the tasks

Scope: deployed commit `827bf3e`, database `audit2/db.sqlite` (4,157 sweep runs, 4,031 ok; 142 tuning runs), state files in `audit2/state/`.
Line numbers refer to `git show 827bf3e:<path>`. Every number below comes from a script in `audit2/w3/` (appendix).
"Verified" means I produced the evidence; "Inference" is marked and says what would confirm it.

## Headline findings

1. **Acrobot is broken, not unlearnable (new, verified).** Every acrobot run whose training episodes started to collect reward crashed with NaN. Of 214 acrobot runs, 121 failed. 99% of the failed runs had a rising training return when they died and 85% had a positive one. Not one of the 93 completed runs ever had a positive training return (maximum −0.001). The "nothing learned on acrobot" result is survivorship: the runs that learn are the runs that crash. The same crash killed all 23 acrobot tuning runs, so acrobot's PPO settings were never tuned.
2. **Six of 17 task groups carry no information**: acrobot, the four trap-maze groups and maze[lanes=5]. No run of any method has eval success above 1/512 there, and on three of them no training episode ever saw reward either.
3. **The plain-PPO baseline is one seed in 13 of the 17 final-rung groups.** The "plain PPO barely learns the dense sanity tasks" numbers are single runs. On pendulum_dense that one run solved the task (100% success by 15% of the budget) and then collapsed for good. It is an instability, not a failure to learn.
4. **PPO was tuned with a 2-point learning-rate grid, one seed, on five dense siblings.** One of the picks rests on a return difference of 1.0 on a single seed. The learning rate is fixed, and the KL early stop then throws away most optimizer steps on the tasks that learn (pendulum_dense takes 22% of the planned steps).
5. **Arms get unequal optimizer steps, systematically by method**, up to 2× in either direction within a task (section 4).
6. **The first rung (42 PPO updates) was too short to see learning** on tasks that later rungs show are learnable. On maze and maze_infeasible no run in the whole sweep ever succeeds within that budget, yet two thirds of the arms were pruned there.
7. **Equal-wall-clock accounting changes some conclusions**: buffer_scored and visited_count fall to about zero on arm_dense and from "about equal to plain PPO" to "below plain PPO" on claw. Most other rankings hold (section 5). The wall horizon itself rests on one plain-PPO run in most groups and on pod load, so it is fragile.

Round naming: the database `round` 0, 1, 2 is called Round 1, 2, 3 in CONTEXT.md ("Round 1 = rung 0"). I use the database numbers as "rung 0/1/2" below to avoid confusion.

| Rung | Step budget | PPO updates at 8192 envs | Seeds per arm |
|---|---|---|---|
| 0 | 8,071,729 | 42 | 1 |
| 1 | 24,215,187 | 124 | 3 |
| 2 | 72,645,561 | 370 | 5 |

Acrobot and claw use 4096 envs (83 / 247 / 739 updates). Source: `state/scheduler.json` config, `runs.config_json`.

---

## 1. Evaluation

### How it works (verified in code)

- **Policy**: deterministic, the Gaussian mean. `train.py:726-728`.
- **Start states**: `task.eval_states(eval_n=512, eval_seed=12345)`, built once with a CPU generator (`train.py:610-615`). Each env `i` always starts from state `i` (`FixedStarts`, `train.py:344-352`). All 4,157 runs have `eval_n=512`, `eval_seed=12345` in their config.
- **Episodes**: one full episode per start, clocks at 0, on a separate `VecEnv` with its own uncharged counter (`train.py:373-426`, `_EVAL_BUDGET` line 61). The generator is reseeded before each eval.
- **Success**: `task.success_now` held for `hold_steps` consecutive steps at any point of the episode (`sim/env.py:153-158`). It is "held once", not "holding at the end".
- **Reached reward**: any step of the episode with reward > 0 (`sim/env.py:148-151`).
- **Grid**: one eval before training at step 0 (`train.py:748`), then at the first iteration whose total step count passes each multiple of `eval_every_steps` = budget/20, and at the budget (`train.py:807-810`). Every ok run has exactly 21 evals and the first is at step 0.
- **AUC**: trapezoid of eval success over env steps, steps clipped to the budget, divided by the budget (`train.py:432-448`). My recomputation from the histories matches `runs.auc` exactly (max abs difference 0.0).

Per-task definitions (from `tasks/*.py`):

| Task | Episode steps | Success (held) | Reward |
|---|---|---|---|
| pendulum_sparse / dense | 100 | within 0.2 rad of upright, 10 steps | sparse: success − 0.01a². dense: height in [0,1] − 0.01a² |
| acrobot_swingup_sparse | 200 | tip > 0.75 m above pivot, 10 steps | success − 0.01a² |
| arm_sparse / dense | 100 | puck within 0.06 m of goal, 5 steps | sparse: success − cost. dense: −(hand-to-puck + puck-to-goal) + success − cost |
| ramp_deceptive | 200 | s ≥ 4.3 m, 10 steps | success, no cost |
| maze family | 2 × path / 0.05 (400 default, 528 trap, 688 lanes=5) | in goal cell, 10 steps | success − 0.01a² |

### Identical start states for every arm: yes (verified)

The step-0 eval return is identical across all runs sharing (task, seed): 65 cells with more than one run, 0 cells with any difference (`eval2.py`). So eval starts are the same for all arms, and the initial network depends only on the seed.

One design caveat: `maze_infeasible.eval_states` draws only the maze start (`maze_variants.py`, `MazeInfeasible.eval_states`), which is 0.01% of what `sample_start` gives in training (90% of training starts are within 4 cells of the goal). Eval there measures generalisation to a start the policy almost never trains on.

### Are non-training steps charged the same way: yes, and they are negligible

The counter adds walk/screen/scout steps to the same total that the eval grid and the budget use. Only `walk` spent any: under 1% of the budget (train share 0.993 to 0.999). No method spends steps before the step-0 eval.

### Ways an eval number can misrepresent learning

| # | Problem | Evidence | Size |
|---|---|---|---|
| 1 | Step-0 eval counts as "reached reward" | section 2 | acrobot, ramp, pendulum_dense |
| 2 | Crashed runs drop out, and on acrobot crashing is caused by learning | section 3 | 121 of 214 acrobot runs |
| 3 | AUC > 0 from 1 to 3 episodes of 512 | The single acrobot rung-0 run with AUC > 0 has AUC 0.000111 and peak success 3/512. It tops its group on that | acrobot |
| 4 | Eval success flips between 1.00 and 0.00 at consecutive evals of one run | Plain PPO on pendulum_sparse, all three seeds (`tasks1.py` curves) | 15 to 21% of pendulum runs end more than 0.2 below their own peak; 10 to 11% end at 0 after reaching ≥ 0.5 |
| 5 | `final_success` is one eval of a near-binary quantity | Among runs with any success, final success lies in (0.1, 0.9) in under 5% of runs on 7 tasks | ramp plain PPO finals: 1, 0, 1, 0, 1 |
| 6 | Final eval is taken past the budget, then clipped to it | Every run has exactly one eval past budget, at most 2.3% past | small, equal for all arms of a task and rung |
| 7 | Eval distribution differs from training distribution | maze_infeasible, above | by design |
| 8 | Baseline is one seed | section 3 | 13 of 17 rung-2 groups |

Not checkable from the data: whether the deterministic mean under- or over-states the stochastic policy. Plain PPO logs no per-start training success.

---

## 2. The first-reward measure

Mechanism (verified): `evaluate()` records `counter.total` at the first eval with `reached > 0` (`train.py:736-741`), and the first call is the step-0 eval at line 748. The recorded value always equals the first eval with reached > 0 in the history (0 mismatches over 4,031 runs).

Step-0 reward is a property of the seed alone (same initial network, same eval starts), so it is identical for every arm with that seed.

| Task | ok runs | Runs with reward at step 0 | Which seeds | Step-0 success |
|---|---|---|---|---|
| acrobot_swingup_sparse | 93 | 86 | seed 0 (79/79), seed 2 (7/7); not seed 1 | 0 |
| pendulum_dense | 367 | 367 | all | 0 |
| ramp_deceptive | 448 | 166 | seed 0 only (166/166) | 0.121 (62 of 512 episodes succeed untrained) |
| all 14 other groups | 3,123 | 0 | none | 0 |

Rung 0 uses seed 0, so in rung 0 every acrobot run (39/39) and every ramp run (64/64) has `reached_reward = 1` and `steps_to_first_reward = 0`.

What rung-0 decisions depended on it (`r0.py`; W2 owns the replay):

- **acrobot**: 36 of 37 contenders tie on (AUC 0, reached 1, steps 0). The two reward keys are constant, so list order decided. This is the only group where the flaw changed what the keys could separate.
- **ramp**: both reward keys are constant, but AUC separates the arms (57 distinct values among 62 contenders), so the damage is nil.
- **pendulum_dense**: not in rung 0.
- **cartpole**: the keys worked as intended. 22 contenders with AUC 0 are separated by steps to first reward.

Two more things about the rung-0 key:

- **The fourth key never ran.** `rung0_group_keys` drops `ever_succeeded_share` for the whole group when any arm has no finite value (`stats.py:147-157`). uniform, point and visited always have NaN, and every one of the 11 rung-0 groups contains 7 to 9 such arms. So the key was (AUC, reached, steps) everywhere.
- **Five groups were complete ties**: arm_sparse, maze, maze_infeasible, maze_trap, maze_trap_twin. All 62 contenders have the identical key. maze_coinflip has a 61-way tie and maze_narrow a 53-way tie.

Other metrics with a definition flaw:

- `ever_succeeded_share` is the training-time share of start states that ever succeeded, from the method's last diagnostics (`train.py:815-825`). It rewards curricula that start near the goal. On maze_infeasible at rung 0 it is 0.94 for phased and 0.64 for genetic while eval success is 0 for all. It is harmless only because it was dropped.
- `final_success`: one eval, near-binary, taken after the budget (rows 4 to 6 above).
- `ic/success` is training success from curriculum starts. 153 ok runs end with `ic/success ≥ 0.5` and never have any eval success (116 on maze_infeasible, 12 each on arm_sparse and maze_narrow, 7 on arm_dense). Counting final eval success = 0 instead gives 175.
- `ic/*` is NaN for uniform, point and visited, so no baseline comparison exists for these series.

---

## 3. Task solvability and the training setup

### Which tasks are informative (rung 2, `tasks1.py`)

| Task group | Runs | Plain PPO seeds | Plain PPO AUC | Runs with AUC > 0 | Best arm AUC | Verdict |
|---|---|---|---|---|---|---|
| claw | 445 | 5 | 0.929 | 445 | 0.966 | Informative but near ceiling: everything solves it |
| pendulum_dense | 367 | 1 | 0.199 | 367 | 0.844 (point) | Informative for method vs method. Baseline is one collapsed run |
| pendulum_sparse | 166 | 3 | 0.697 | 166 | 0.841 | Informative, noisy (collapses) |
| ramp_deceptive | 195 | 5 | 0.584 | 160 | 0.974 | Informative, bimodal per seed |
| maze_narrow | 195 | 1 | 0.000 | 168 | 0.884 | Informative |
| cartpole_swingup_sparse | 52 | 1 | 0.000 | 50 | 0.620 | Informative |
| arm_dense | 99 | 1 | 0.126 | 49 | 0.590 | Partly: half the runs are at 0 |
| maze_infeasible | 24 | 1 | 0.000 | 14 | 0.724 | Thin (14 arms) |
| maze_coinflip | 21 | 2 | 0.000 | 16 | 0.843 | Thin (6 arms) |
| arm_sparse | 16 | 1 | 0.000 | 13 | 0.676 | Thin (6 arms) |
| maze | 6 | 1 | 0.000 | 1 | 0.258 | One learning run |
| acrobot_swingup_sparse | 6 | 1 | 0.000 | 0 | 0 | **No information: broken** |
| maze_trap | 44 | 1 | 0.000 | 0 | 0 | **No information** |
| maze_trap_twin | 45 | 1 | 0.000 | 0 | 0 | **No information** |
| maze_trap[0.5], maze_trap[2.0], maze[lanes=5] | 16 each | 1 | 0.000 | 0 | 0 | **No information** |

### Acrobot: crash on learning (verified association, cause is an inference)

- 121 of 214 runs failed with `ValueError: Expected parameter loc ... invalid values` (NaN policy output). Failures by method: ball 34/65, buffer_scored 48/80, genetic 16/20, plain PPO 0/5.
- Failed runs die at a median 22% of the budget. Their last training return has median +1.81 (10th to 90th percentile −0.53 to +3.92); 99% were rising by more than 0.3 over the last 5 updates.
- No completed run ever had a positive training return. Positive return requires success steps, since reward is success minus a cost.
- All 23 `acrobot_swingup_dense` tuning runs failed the same way, after 7 updates at lr 1e-3 and 10 at lr 3e-4 (`tasks2.py`, `acro4.py`).
- Retries reuse the same broken setup with seeds 1000+, and they failed too (25/25 at rung 0).

Inference on cause: the simulation diverges at high joint speeds. Support: 6 failed runs log an infinite value loss just before the crash, which needs unbounded observations because reward is bounded. A CPU MuJoCo run of the same model reached 48 rad/s under pumping without going unstable in 50 s (`acro_sim.py`), so this is not reproduced in double precision. To confirm: rerun one failing seed with a finiteness check on `qpos`, `qvel` and the observation each step.

### Trap mazes and maze[lanes=5]: unlearnable at this budget by any method tried

- maze_trap[0.5], maze_trap[2.0] and maze[lanes=5]: 0 of 85 runs each ever saw a reward in training, from any start.
- maze_trap: 7 of 303 runs saw training reward; maze_trap_twin: 15 of 304. Eval success is 0 in all 607.
- The twin's pit is escapable (2 N pull against 4 N motors) and it is just as dead as the trap (6 N). So the trap is not what blocks learning. The trap family differs from the learnable `maze` by 5-cell-thick lanes and a 13.2 m path instead of 10 m.
- The goal is geometrically reachable from the eval start: the pit leaves a free row on each side (`maze_variants.py`, `_TRAP_LANE_ROWS`). The tasks are not broken by construction.
- Consequence: the trap/twin contrast, the purpose of these tasks, produced only ties.

Inference: exploration fails before any curriculum state gets near the goal, and entropy collapse (below) then freezes the policy. To confirm: one long run with the action cost removed.

### The dense "sanity" tasks

- **pendulum_dense, plain PPO, one run** (seed 0). Eval success by eval: 0, 0.01, 0, 1.00, 1.00, 1.00, 0.92, 0.04, then 0 for the remaining 13 evals. Eval return 72 at the peak, 7 to 40 afterwards. It learned in 11M steps and collapsed. Across all methods on this task 15.5% of runs collapse the same way. Reward is at step 0 (section 2), so the reward keys say nothing here.
- **arm_dense, plain PPO, one run** (seed 0). Return rises steadily from −74 to −31; success appears at 33M steps and ends at 0.31. Slow, not stuck. Best arms reach 1.00 (20 runs end ≥ 0.9). The lr choice for this family rested on final returns of −36.0 against −37.0 on one seed.
- A "doesn't hurt" check against a single collapsed or half-trained baseline run is not a check.

### PPO tuning: what was actually done (`state/calibration.json`, 142 tuning runs)

- 12 config runs: plain PPO on 6 dense siblings × lr {1e-3, 3e-4}, one seed, 10M steps, 4096 envs, scored by final eval return.
- 126 throughput runs of 10 updates each (speed only) and 4 probe runs.
- Nothing else was varied: one set of gamma, lambda, clip, epochs, entropy coefficient, minibatch size and target KL for all tasks (verified: one distinct PPO config besides lr across all 4,157 runs).

| Family | lr 1e-3: return, success, KL-stop rate | lr 3e-4: return, success, KL-stop rate | Chosen | Sweep ran at |
|---|---|---|---|---|
| pendulum_dense | 70.9, 1.00, 0.64 | 34.1, 0.00, 0.06 | 1e-3 | 8192 envs |
| cartpole_swingup_dense | 75.5, 0.00, 0.49 | 71.1, 0.00, 0.02 | 1e-3 | 8192 |
| ramp_dense | 140.5, 0.00, 0.47 | 229.9, 1.00, 0.01 | 3e-4 | 8192 |
| maze_dense | −84.8, 1.00, 0.77 | −81.4, 1.00, 0.28 | 3e-4 | 8192 |
| arm_dense | −37.0, 0.00, 0.87 | −36.0, 0.00, 0.47 | 3e-4 | 8192 |
| acrobot_swingup_dense | crashed | crashed | none (3e-4 used) | 4096 |
| claw | not tuned | not tuned | fallback 3e-4 | 4096 |

Problems:

- Tuning was at 4096 envs; the sweep ran those families at 8192 envs with the same lr and minibatch size, so half as many updates per env step.
- The dense sibling never reached any success within tuning for arm and cartpole.
- The tuning budget (10M steps) is larger than the rung-0 budget (8.07M).

### PPO health in the sweep histories (`ppo1.py`, `ppo2.py`)

- **KL early stop**: fired in 29.1% of all updates; the last update was stopped in 36.1% of runs (the earlier audit said 30%). No update ever took zero optimizer steps.
- **It rises during training** at rung 2: cartpole 0.34 → 0.94 by quintile, maze_trap_twin 0.07 → 0.78, pendulum_dense 0.79 → 0.91. Ramp stays near 0.08.
- **Entropy collapse on sparse tasks with no reward.** The only gradient is the action cost, so the policy shrinks its noise. Plain PPO at rung 2: arm_sparse entropy 4.24 → −3.99 (3 action dims), maze_narrow 2.83 → −2.55, acrobot 1.42 → −2.07. Once the noise is tiny, any update trips the KL stop: plain PPO on arm_sparse takes 2% of its planned optimizer steps in the last fifth of training, cartpole 2% from the middle on, maze_trap 2% in the last two fifths. The baseline stops exploring and then stops updating.
- **Value-loss blow-ups**: 249 runs have a value loss above 100× their own median. pendulum_sparse 71 of 401 (maximum 79,104, where returns cannot exceed about 100), claw 126 of 445, maze_narrow 26, pendulum_dense 21. Blow-ups go with collapse on pendulum_sparse (31% of blown-up runs collapse, 22% of the others) but do not explain most collapses.
- **Explained variance** is fine where reward exists (0.95 to 1.0 on arm_dense, claw, pendulum) and meaningless where it does not.

Inference: the pendulum can be pumped to 100 rad/s (verified on CPU MuJoCo, `acro_sim.py`) while the start box assumes 8 rad/s, and raw velocity is an observation. Out-of-range observations are a plausible source of the value blow-ups. To confirm: log the maximum |qvel| per update.

### Rung 0 is too short

Steps until the first eval with success > 0, taken from rung 1 and 2 runs (`tasks2.py`), against the rung-0 budget of 8.07M:

| Task | Runs that ever succeed | Earliest first success | Median | First successes inside 8.07M |
|---|---|---|---|---|
| maze | 5 of 77 | 13.4M | 21.8M | 0 |
| maze_infeasible | 27 of 105 | 12.2M | 21.8M | 0 |
| arm_dense | 49 of 99 | 11.0M | 47.4M | 0 |
| arm_sparse | 27 of 90 | 3.7M | 11.0M | 9 (none reaches 0.5) |
| maze_coinflip | 29 of 94 | 7.3M | 15.9M | 4 |
| cartpole | 228 of 243 | 2.6M | 7.3M | 171 (none reaches 0.5) |

On maze and maze_infeasible no run in the whole sweep has ever succeeded within the rung-0 budget, yet rung 0 pruned two thirds of the arms there. Those rung-0 eliminations could not have reflected learning.

---

## 4. The optimizer budget

Planned optimizer steps per update: 5 epochs × (envs × 24 // 24,576) = 40 at 8192 envs, 20 at 4096.

Fraction of planned optimizer steps actually taken, rung 2, mean over runs:

| Task | plain PPO | point | ball | genetic | walk | buffer_scored | visited_count |
|---|---|---|---|---|---|---|---|
| claw | 0.53 | 0.46 | 0.93 | 1.00 | 0.85 | 0.64 | 0.67 |
| arm_dense | 0.58 | 0.41 | 0.85 | 0.86 | 0.84 | 0.57 | 0.59 |
| pendulum_dense | 0.45 | 0.18 | 0.24 | 0.23 | 0.27 | 0.21 | 0.21 |
| pendulum_sparse | 0.44 | 0.30 | 0.46 | 0.43 | 0.41 | 0.40 | n/a |
| cartpole | 0.26 | 0.25 | n/a | 0.41 | 0.43 | 0.41 | 0.39 |
| maze_narrow | 0.70 | 0.62 | 0.77 | 0.75 | n/a | n/a | 0.67 |
| ramp_deceptive | 0.95 | 0.87 | n/a | 0.95 | 0.93 | n/a | 0.96 |

Median total optimizer steps per run on claw: genetic 14,748, ball 14,442, walk 13,289, plain PPO 8,051, point 6,935. That is 1.8× more gradient steps for the population methods at an identical env-step budget. On pendulum_dense it goes the other way: plain PPO 6,607 against 2,590 to 3,453 for everything else.

By method over all tasks, the KL-stop rate at rung 2 is 0.37 to 0.40 for ball, genetic and walk, 0.44 for plain PPO, and 0.57 to 0.70 for point, visited_count, buffer_scored, own_success and phased.

So: **yes, arms get unequal optimizer steps and it is systematic by method.** Within a task the range across runs is 1.4× (ramp) to 4.5× (pendulum_dense).

Is it a confound? Partly, and the direction is not fixed:

- The stop is triggered by the policy itself, so step count is an outcome as well as a cause. A run that has collapsed its noise takes few steps because it collapsed.
- Within a task, more optimizer steps go with higher AUC on cartpole (Spearman +0.64, n = 52) and claw (+0.26, n = 445), and with lower AUC on maze_narrow (−0.24) and pendulum_sparse (−0.16).
- The critic shares the loss with the actor, so every stopped update also starves the value function.

Inference: on claw and arm_dense part of the population methods' edge over plain PPO may be extra gradient steps on more diverse data rather than better start states. To confirm: rerun plain PPO and one population arm with the KL stop off and an adaptive learning rate, or with a fixed number of optimizer steps.

---

## 5. Wall-clock accounting

### Definition (verified)

`perf/wall_s = time.perf_counter() − start_s`, with `start_s` taken at the top of `run()` before the sim is built (`train.py:709-712`, `806`). It is written at the end of each iteration, **before** that row's eval. So at an eval row it is the moment the evaluated policy existed, and it includes the build, the step-0 eval, every earlier eval and every earlier log call. It excludes worker start-up and W&B set-up. The step-0 row has no `perf/wall_s`; I place it at t = 0. `_runtime` runs a median 1.6 s ahead of it.

### Where the time goes: the "fixed cost" is evaluation

Plain PPO, median seconds (`wall1.py`):

| Task, rung | Total | Build + step-0 eval | Training iterations | 20 evals | Eval share |
|---|---|---|---|---|---|
| maze_trap, rung 0 | 42.3 | 1.7 | 14.2 | 26.4 | 62% |
| maze, rung 0 | 29.1 | 0.6 | 14.4 | 14.0 | 48% |
| pendulum_sparse, rung 0 | 12.3 | 0.2 | 9.8 | 2.2 | 18% |
| maze_trap, rung 2 | 120.2 | 1.3 | 96.6 | 20.6 | 17% |
| claw, rung 2 | 227.1 | 0.5 | 217.4 | 4.0 | 2% |

The in-run start-up is 0.2 to 1.7 s. The roughly constant per-run cost in fact 4 is the 21 evals (2 to 26 s depending on episode length), plus whatever sits outside `run()`. It is the same for every method on a task, so it dilutes wall-clock differences between methods at rung 0, where it is up to 62% of the run.

### Marginal wall per PPO update, by method and score (`wall3.py`)

Ratio to the no-curriculum runs (plain PPO and point) of the same task and rung; median update after warm-up; median over runs.

| Method | arm + claw | Other tasks |
|---|---|---|
| ball | 1.12 to 1.30 | 1.08 to 1.27 |
| genetic | 1.18 to 1.30 | 1.07 to 1.30 |
| walk | 1.06 to 1.32 | 1.08 to 1.28 |
| own_success | 1.19 | 1.20 |
| buffer_scored | **2.34 to 3.02** | 1.21 to 1.36 |
| visited_count | **2.37** | 1.16 |

By score, within ball, genetic and walk: random 1.06 to 1.18; critic_loss, critic_value, slope, success_band 1.10 to 1.22; rnd 1.18 to 1.32; success_classifier 1.27 to 1.48. So the side-model premium over the cheap scores is about 7 to 10% for rnd and 13 to 25% for success_classifier.

Absolute, claw rung 2 (98,304 env steps per update): plain PPO about 294 ms; ball, genetic, walk 303 to 387 ms; buffer_scored 676 to 690 ms; visited_count 671 ms.

### Exact equal-wall-clock AUC (`wall2.py`)

Method: the eval curve is re-plotted against `perf/wall_s` and integrated to a horizon equal to the median final `perf/wall_s` of plain PPO's ok runs in the same group and rung, then divided by the horizon. Runs that finish early are held flat at their last value. A second variant uses training-only time (eval and start-up removed); it agrees with the first to within 0.01 almost everywhere.

Median wall time relative to the plain-PPO horizon, rung 2: point 1.00, own_success 1.06, visited 1.08, walk 1.12, ball 1.13, genetic 1.13, phased 1.24, visited_count 1.28 (90th percentile 2.44), buffer_scored 1.33 (90th percentile 2.34).

What changes materially, rung 2 method means (step AUC → equal-wall AUC):

| Task | Change |
|---|---|
| arm_dense | visited_count 0.195 → 0.022; buffer_scored 0.075 → 0.000; phased 0.107 → 0.012. Plain PPO 0.126 → 0.118. Both drop from near or above plain PPO to about zero. own_success stays first (0.324 → 0.296). Rank correlation across method/score cells 0.76 |
| claw | buffer_scored 0.933 → 0.864, visited_count 0.941 → 0.884, visited 0.914 → 0.826, against plain PPO 0.929 → 0.922. They move from level with plain PPO to clearly below. 16 of 89 arms change sign against plain PPO |
| cartpole | buffer_scored 0.547 → 0.477 falls from first to third among methods; genetic 0.513 → 0.534 becomes first. Rank correlation 0.67, best arm changes |
| pendulum_sparse | ball 0.739 → 0.706, level with plain PPO 0.697 → 0.706. 10 of 44 arms change sign against plain PPO. Every curriculum's edge over plain PPO is gone |

What does not change: ball on arm_sparse, genetic on maze_narrow and maze_coinflip, ball on maze_infeasible, point and genetic on ramp, everything against the single plain-PPO run on pendulum_dense. Arm-level rank correlation between the two AUCs is 0.88 to 1.00 on maze_narrow, ramp (rungs 1, 2), maze_coinflip, maze_infeasible, claw and pendulum_dense.

### Limits of the wall-clock numbers

- The horizon is one plain-PPO run in 13 of 17 rung-2 groups.
- Per-update time depends on pod load. The same plain-PPO config on acrobot takes 138 ms per update at rung 0 and 259 ms at rung 2; on arm_sparse 300 ms and 506 ms. Within a run the last-quarter to first-quarter ratio spans 0.48 to 1.91 at rung 2.
- Because of this some ratios are below 1 for methods that cannot be cheaper than plain PPO (ball on arm_sparse 0.82). Treat differences under about 15% as noise. The 2.3 to 3× costs of buffer_scored and visited_count on arm and claw are far outside that.

---

## Re-check of earlier findings in my area (full data)

| Earlier claim | Full data |
|---|---|
| Last PPO update KL-stopped in 30% of runs | 36.1% of ok runs |
| 162 runs with ic/success ≥ 0.5 and eval success 0 | 153 (never any eval success) or 175 (final eval = 0); 116 on maze_infeasible |
| Plain PPO AUC 0.13 on arm_dense, 0.20 on pendulum_dense | 0.126 and 0.199, each a single run |
| Nothing learned on trap mazes, maze[lanes=5], acrobot | Confirmed; acrobot is a crash artifact |
| About 15 s fixed cost per run | Inside `run()`: 0.2 to 1.7 s start-up plus 2 to 26 s of evals, task dependent |

## Not verified

- The cause of the acrobot NaN (inference above).
- Why wide-lane mazes never reach the goal (inference above).
- Whether equalising optimizer steps would change any ranking.
- Pod concurrency per run: my estimate from `created_at` was not credible, so I report load effects only through per-update times.
- I did not run any project tests and did not touch the repo, W&B or the network (pandas came from the local uv cache with `--offline`).

## Appendix: scripts

All in `/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2/w3/`. Run with `./run.sh <script>`.

| Script | What it produces |
|---|---|
| `load.py` | history columns for all 4,300 runs → `hist.pkl` |
| `common.py` | shared loading |
| `eval1.py`, `eval2.py` | eval grid, AUC recomputation, step-0 reward counts, identical-start check |
| `r0.py` | rung-0 key degeneracy per group |
| `ppo1.py`, `ppo2.py` | KL-stop rates, optimizer-step completion, entropy, value loss, correlation with AUC |
| `tasks1.py`, `tasks2.py` | task informativeness, baseline curves, time to first success, collapse, tuning runs |
| `acro.py`, `acro2.py`, `acro3.py`, `acro4.py` | acrobot failures and what precedes them |
| `acro_sim.py` | CPU MuJoCo speed and stability check of the acrobot and pendulum models |
| `wall1.py`, `wall2.py`, `wall3.py` | wall decomposition, equal-wall AUC, per-update cost |
