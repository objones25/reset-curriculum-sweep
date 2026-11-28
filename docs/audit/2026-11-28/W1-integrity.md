# W1: data integrity and the cross-check

Scripts and their outputs are in `audit2/w1/` (`p1.py` … `p7c.py`, `p2.out`). Every number below comes from one of them, run against `audit2/db.sqlite` and `audit2/state/`. Nothing in the repo was edited, no network call was made.

`git diff 827bf3e HEAD -- src/resetsweep/{sweep,train.py,methods,scores,tasks,ppo,metrics.py}` is empty, so the sweep code I read at HEAD is the deployed code.

## Verdict

- **The dataset is complete and the per-run numbers are correct.** Every check in sections 1, 2 and 5 passed with zero exceptions.
- **The analysis agrees with the sweep's report on every number, once labels are matched properly.** The only real disagreement is `seeds_total` on the 2 arms whose run was killed in flight.
- **The label-order bug is the only bug in the cross-check, but the cross-check is also much narrower than it looks** (section 4).
- **The data being correct does not make the comparison sound.** Four things I found on the way matter more than anything in the cross-check (section 7): identical runs under different arm labels, `uniform` being the least-sampled arm, acrobot failures that follow the arm and not the seed, and pruning on one seed at the final round.

## 1. Completeness (`p1.py`)

| Check | Result |
|---|---|
| `results.jsonl` lines | 4,155 (4,031 ok, 124 failed); `scheduler.json` `n_results` = 4,155 |
| W&B sweep runs | 4,157, all with distinct (arm_id, seed) |
| In results, not in W&B | 0 |
| In W&B, not in results | 2: the two jobs in `scheduler.json` `running` |
| Scheduler arm ids | 2,058 for 1,625 arms; every id has at least one W&B run; no W&B arm id is unknown |
| Arms with no result | 0 |
| Duplicate (arm_id, seed) | 0 in results, 0 in W&B, `duplicate_runs` sums to 0 in `res_arm_rounds` |

- **CONTEXT.md says 4,154 jobs; the state says 4,155.** The 4,154 is `jobs_done` in the last row the sweep-level W&B run logged (18:18:04 UTC, `spent_usd` 54.8435). One more result landed before the stop. The state files are right.
- **The 2 killed runs.** `pendulum_dense/genetic[p_task=0.8]/slope[form=signed]` seed 4 was created 18:17:40 and has 162 history rows, 9 eval points and 31.65M of 72.65M steps. `pendulum_sparse/walk[p_task=0.5]/inverted[slope signed]` seed 3 was created 18:18:13 and has 0 history rows. Both have no summary `auc`, W&B state `finished`, status `not_ok` with `status_source = inferred`. They are the only two rows whose status is not from the state.
- **"fetched_history=4299 of 4300".** Not a missing history. `wandb_source.py:319` sets `fetched_history=len(curve_payloads)`, which leaves out the sweep-level run; its history is fetched separately on line 285 and line 320 subtracts it from `skipped`. `run_history` has 4,300 rows including that run's 14,428. That log is also from an earlier ingest without a state dir.
- **Retries.** 63 results have seed ≥ 1000. Every one follows an earlier failed attempt of the same base seed. No arm has more attempts than allowed (1 retry, 3 for `uniform`/`point`), no seed is outside its rung's range, no base seed has two ok results.
- **Retries almost never rescue a run:** 61 of 62 first retries failed. At acrobot round 0, 25 of 64 seed-0 runs failed and all 25 retries failed.
- **W&B "finished" but state "failed".** All 124 failed results are W&B state `finished`; the worker catches the exception and closes the run. W&B `state` therefore carries no information here. The pipeline's inferred rule (no summary `auc` means not ok) gives the same answer as the state for all 4,155 results.

## 2. Correctness of each run (`p2.py`, output in `p2.out`)

All 4,157 sweep runs, 1,051,988 history rows. **Zero failures on every check below.** I confirmed the checks can fail by running a mutated copy (`p2_mut.py`: wrong budget, wrong batch size, wrong eval count, W&B kw types), which raised 2,259 to 4,156 issues per check.

- **arm_id.** Recomputed independently from the scheduler's own kw (types preserved) plus the W&B config: 4,157 of 4,157 match. The pipeline's `arm_id_verified` is 1 for all 4,157 sweep and 142 tuning runs. Task, method, score and all kw equal the scheduler's arm for that id; `step_budget` equals the ladder entry for the id's rung.
- **AUC.** My own trapezoid from the history eval rows equals summary `auc`, `runs.auc` and the `results.jsonl` AUC with a maximum difference of exactly 0.0 over 4,031 ok runs. `auc_verified` is 1 for all 4,031 ok runs and NULL for the 126 not-ok runs (no summary AUC to compare).
- **final_success** equals the last eval's success in summary, column and results. **First reward, ever-succeeded share, env steps (train, walk, screen, scout), wall_s** all equal between history, summary, columns and results.
- **Eval rows match `curve_points`** exactly (step, success, return, reached). Every ok run has 21 evals, on the schedule `train.py:807` defines, the last one on the last row.
- **Budget.** The last `env_steps/total` is ≥ the budget and the row before it is below, in every ok run. Overshoot is at most 0.997 of one rollout batch: median 0.68% of the budget, maximum 2.30% (round 0). AUC clips to the budget.
- **No gaps.** `_step` is 0..n−1, `step` strictly increases and equals `env_steps/total`, and `env_steps/train` rises by exactly `num_envs × rollout_len` on every update row.
- **Config constant within a task.** One (num_envs, rollout_len, PPO) per task across all its arms; PPO differs between tasks only in `lr`.

## 3. Failed runs (`p3.py`, `p3b.py`)

| Cause | Runs | Where |
|---|---|---|
| NaN policy mean (`Expected parameter loc … Real()`) | 121 | all on `acrobot_swingup_sparse` |
| `InvalidStartState … rejected by task.is_valid` | 3 | `arm_dense`: walk slope[abs] p_task 0.8 (seeds 0 and 1000), genetic slope[fast_minus_slow] p_task 0.8 (seed 0) |
| Killed in flight, no result | 2 | section 1 |

- **By round:** 50 of 729 (round 0), 71 of 1,694 (round 1), 5 of 1,734 (round 2).
- **Acrobot fails 121 of 214 runs (56.5%).** By method: genetic 16/20, visited_count 8/10, buffer_scored 48/80, visited 4/7, ball 34/65, walk 6/15, point 3/8, phased 2/2, **uniform 0/5, own_success 0/2**.
- **This biases acrobot.** 59 of its 92 arms are `failed` (buffer_scored 24/28, ball 17/24, genetic 8/12). Failure follows the arm, not the seed (25 of 25 retries failed), so which arms survived is decided by which crash. The 6 arms on its final round are uniform, point and four `ball[p_task=0.8]` success_band arms. Its best ok AUC is 0.00011, so no conclusion rests on it, but the group should be reported as invalid, not as "nothing learned".
- **27 of the 60 failed arms had an ok seed** at the rung where they failed.
- **Inference, not verified:** the NaN comes from the simulator state, not from PPO diverging. The last logged update before each crash I looked at has ordinary losses and KL, 111 of 121 messages show only finite values in the printed part of the tensor, and calibration failed 23 of 23 on `acrobot_swingup_dense` with plain `uniform`. Confirm by checking observations for NaN in a rerun.
- **Elsewhere failures are negligible:** arm_dense 3/102, pendulum_dense 1/368 and pendulum_sparse 1/402 (the last two are the killed runs). One arm_dense arm is `failed`.
- **Cost:** failed runs used 6,684 s of 419,228 s of run wall time (1.6%).

## 4. The cross-check against `report.json` (`p4.py`, `p7.py`)

**Method.** I mapped every report label to the analysis label through the scheduler's arm list (the report's `arms` table is in state order, and equals `Arm.label()` for all 1,625). Declared-order and sorted-order labels differ for 158 arms: 117 `visited_count` and 41 `own_success`, the only methods with two method settings.

**Result at tolerance 1e-9:**

| Report section | Rows compared | Disagreements |
|---|---|---|
| `groups` vs `res_leaderboard_r2`: arm set, order, `common_seeds`, anchored/scaled/insufficient flags, `iqm_auc`, `normalised`, CI, `seeds_ok`, `seeds_used`, `zero_seeds`, rung, method, config | 17 groups, 463 arms | **2**, both `seeds_total` |
| `overall` vs `res_overall`: `iqm_normalised`, `n_tasks` | 134 | 0 |
| `unranked` vs `res_arm_rounds`: status, rung, `iqm_auc`, `seeds_ok` | 1,162 | 0 |
| `arms` vs `res_arm_rounds` and `scheduler.json`: status, rung, `mean_auc`, CI, `seeds_ok`, group | 1,625 | 0 |
| Status counts | 463 final, 1,102 pruned, 60 failed | 0 |

- **The 2 disagreements:** `seeds_total` is 4 against 3 for `pendulum_sparse/walk[p_task=0.5]/inverted[slope signed]` and 5 against 4 for `pendulum_dense/genetic[p_task=0.8]/slope[signed]`. The analysis counts the killed W&B run; the report counts results only.
- **Third leg:** I recomputed all 463 ranked rows (membership, k, IQM, normalised, order) straight from `results.jsonl` with my own IQM. 0 mismatches with the report.
- **Not compared:** the report's `lcb`/`ucb` have no counterpart in the analysis tables.
- **Spend:** three numbers exist. The report says 54.8462, the ledger's last line 54.8545 (18:18:48), and the analysis uses the sweep-level run's last logged 54.8435 minus calibration 0.8562 = 53.9872. The analysis is short by about $0.003 to $0.011.

**The bug.** `src/resetsweep/results/analysis.py`, `_check_group`:

- line 560 `their_arms = [a["label"] for a in theirs["arms"]]` and line 561 `if set(our_arms) != set(their_arms)` compare label strings;
- line 578 `row = by_arm.get(arm["label"])` looks the report label up in the analysis rows, and line 579 skips it silently when it is not found.

The analysis labels come from `records.py:140-169` (`_sorted_kw`, keys sorted); the report's from `arms.py:85-108` (`Arm.label()`, declared order, `p_task` first).

- The 6 rows in `res_cross_check` are exactly the 6 groups with a ranked `own_success` or `visited_count` arm.
- **It is the only bug, but it hid more than a false alarm.** In those 6 groups the order check never ran (it is the `elif` on line 567), and 51 of the 463 ranked arms never had their values compared.
- **How it should match:** by arm, not by text. `state_arms` already holds arm_id → declared label and `runs` holds arm_id → sorted label, so translate the report's labels through arm_id before line 560. A report label with no counterpart should be a problem row, not a `continue`.
- **Latent, not seen in this data:** ties are broken by declared label in the report (`report.py:434`) and by sorted label in the analysis (`analysis.py:313`). Two tied `visited_count` arms that differ in both settings would order differently.
- **Coverage:** `cross_check` only compares `groups` (arm set, order, k, `iqm_auc`, `normalised`). It never looks at `overall`, `unranked`, the arm table, seed counts or CIs.

## 5. Status consistency (`p1.py`, `p5.py`, `p5b.py`)

- `state_arms` equals `scheduler.json` for all 2,058 ids. Run statuses and error texts equal `results.jsonl` for all 4,155.
- **The scheduler's state is reproducible from the results.** I replayed `results.jsonl` in order through the real `Scheduler` from the 704 round-0 arms. The replay reproduces `scheduler.json` exactly: the 1,625 arms in the same order, every status and rung, all 2,058 arm ids, all 28 promotions.
- **No pruned arm kept running, and no job was wasted on a stopped arm.** In the replay every one of the 4,155 results arrived for an arm that was live at that rung, with that seed pending. No result has the error `killed: job no longer live`. No W&B run was created before its arm entered the rung or after it stopped.
- **"final" means "on the final round", not "finished".** 214 of 463 final arms have fewer than the 5 seeds the round requires: 166 have 1, 33 have 2, 11 have 3, 4 have 4. 789 final-round jobs were still pending at the stop. Only claw and ramp_deceptive are complete.
- **The report is not marked provisional** (`provisional: null`) although 13 of 17 groups are ranked on 1 seed. `report.py:341` only needs one group with 2 common seeds.

**Traps for other investigators:**
- `state_arms` has one row per arm id carrying the arm's current status. Counting statuses there gives 729 "final"; there are 463 final arms.
- `state_arms.arm_label` is in declared order and `runs.arm_label` in sorted order. Join on `arm_id`.

## 6. Tuning runs (`p6.py`, `p6b.py`)

- **What they are:** the 142 calibration jobs, created 04:49 to 05:45 UTC on 26 November, before the first sweep run at 05:46:58. 138 are `uniform` on the six dense sibling tasks (12 learning-rate jobs at 10M steps, 126 throughput jobs). 4 are probes on `arm_sparse` and `pendulum_sparse`.
- **`calibration.json` matches them:** 142 entries against 142 runs, equal as multisets on label, num_envs, lr, seed, status and final return (to 1e-6 against summary `eval/return`). The 23 `acrobot_swingup_dense` jobs all failed with the NaN error.
- **No leak:** `res_arm_rounds` references 4,157 W&B ids, all sweep runs. Cost tables count 4,157. No tuning run has a state status, and no tuning arm id is a sweep arm id.
- **Trap:** 119 tuning runs have a non-null `auc` (a 2-point curve), and 50 of them are on tasks the sweep also ran (`pendulum_dense`, `arm_dense`, `arm_sparse`, `pendulum_sparse`). A query without `kind = 'sweep'` picks them up.
- **Acrobot was never calibrated.** With no measurement, `calibration.py:675-688` gives the family the fallback plan: the base num_envs and the most common learning rate of the other families. That matches what the sweep ran on acrobot (4096 envs, lr 3e-4), with the 56% failure rate above. Claw ran with the same two values; I did not check which plan it got.

## 7. Worst cases found on the way

These are outside "is the data correct" but they change what the data can support.

1. **559 of 4,031 ok runs (13.9%) are bit-identical to another arm's run** in the same group, round and seed: the same value-loss, policy-loss, curriculum-return and eval-return series for the whole training (`p7b.py`). 343 of them are redundant copies. The setting that differs had no effect at all.
   - 478 differ only in the score; 81 differ in the method.
   - By method: buffer_scored 218 of 752 ok runs, ball 210 of 1,214, genetic 44, visited_count 34, walk 32.
   - `own_success` (both variants) is identical to `uniform` at round 0 on 6 tasks. `ball`, `genetic` and `walk` are identical to each other for some scores on the same tasks.
   - `success_band[pq]` against `[sgs]`: identical in 83 of 208 same-seed pairs (ball 56 of 82), 5 of them with AUC > 0, up to 0.885.
   - A score against its own `inverted` control: identical in 28 of 335 pairs (ball success_band 12 of 13).
   - 547 of the 559 have AUC 0. 161 of them are in the first round (round index 0), so some of the ties in established fact 1 are between literally the same run.
2. **`uniform` is the least-sampled arm, and it sets k.** In all 10 groups where arms have unequal seed counts, `uniform` has the fewest. 492 of 1,526 ok final-round runs of live arms (32%) are not used by the ranking. In maze_narrow 30 arms have 5 seeds and in pendulum_dense 61 do, but both groups are ranked on seed 0 alone because `uniform` has 1. Cause (inference from the code): `_ucb_batch` (`scheduler.py:576-613`) orders by UCB, and the anchor gets no priority.
3. **Pruning at the final round on one seed.** 93 arms were pruned at round 2 after 1 ok seed, 75 of them on arm_dense (75 of its 89 arms). At round 1, 283 arms were pruned after 1 of 3 seeds.

## Not verified

- The cause of the acrobot NaN (inference above).
- The report's `lcb`/`ucb` columns.
- `report.md` against `report.json` (I compared the JSON only).
- Whether the bit-identical runs come from scores that never act or from a fallback path; I measured the identity, not its cause.
