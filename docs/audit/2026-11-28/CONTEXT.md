# Full audit of the reset-curriculum sweep: shared context (read first)

## What the project is

A sweep comparing **start-state (reset) curricula** for PPO with thousands of GPU MuJoCo environments.

- **Repo:** `/Users/theelusivegerbilfish/Python_Projects/bucketing-sweep`, branch `feat/results-analysis`. The deployed sweep ran commit `827bf3e79a45faae0716135d93482f817b963e83`. Sweep code lives under `src/resetsweep/`; check the deployed version with `git show 827bf3e:<path>`.
- **Sweep code:**
  - `sweep/` holds the scheduler, stats, arms, main, report and budget;
  - `methods/` and `scores/` hold the methods and scores;
  - `tasks/` holds the tasks;
  - `train.py` and `ppo/` hold training.
- **Analysis pipeline:** `src/resetsweep/results/`.
- **Design documents:**
  - `docs/superpowers/specs/2026-11-24-reset-curriculum-sweep-design.md`, the sweep design and the binding spec;
  - `reset_curriculum_shortlist.md`, the design note;
  - `docs/superpowers/specs/2026-11-27-sweep-results-analysis-design.md`, the analysis design.

## Data (read-only copies: use these and nothing else)

- **The database:** `.../scratchpad/audit2/db.sqlite`. It is a full fresh download of every W&B run in the group, with schema 3 and the state files applied.
  - Tables:
    - `runs`: one row per W&B run. `status` and `status_source` come from the state files, and `summary_json` holds the final value of every logged series.
    - `curve_points`: the eval curve.
    - `run_history`: every W&B history row, lossless, as zlib columnar JSON. Read it with `resetsweep.results.store.read_history(conn, wandb_id)`.
    - `state_arms`: arm status and rung from the scheduler.
    - `res_*`: the analysis tables.
  - Counts: 4,157 sweep runs (4,031 ok, 126 not ok), 142 tuning runs and 1 sweep-level run; 1,069,203 history rows.
- **The sweep's own state files:** `.../scratchpad/audit2/state/`.
  - `scheduler.json` is the scheduler's state.
  - `results.jsonl` is every job result.
  - `report.json` and `report.md` are the sweep's own report, written at stop.
  - `calibration.json` holds the PPO calibration/tuning.
  - `ledger.jsonl` is spend.
  - `sweep_meta.json`.
- **Python:** run with `cd /Users/theelusivegerbilfish/Python_Projects/bucketing-sweep && uv run python <script>`. Put scripts and outputs in `.../scratchpad/audit2/`.
- `...` = `/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d`

## How the sweep ran

- It was stopped by the owner at 18:18 UTC on 2026-11-28 with SIGTERM. The stop was clean: state saved, report written. It had done 4,154 jobs; 2 were killed in flight (pendulum_sparse walk/inverted seed 3, pendulum_dense genetic/slope seed 4).
- Spend was $54.85 of the $97.11 cap.
- Arms at stop: 463 final, 1,102 pruned, 60 failed.

## Established facts (verified by the controller; build on them, re-check if your work depends on them)

1. **Round 1 ties.** Round 1 ("rung 0", 1 seed per arm) ranks arms with `sweep/stats.py: rung0_key` = (IQM AUC, share reached reward, −median steps to first reward, mean ever-succeeded share) via `rung0_group_keys`. Survivors are chosen at `sweep/scheduler.py:694`:
   `winners = sorted(candidates, key=lambda i: (-score[i], i))[:quota]`.
   When arms tie on every key, the arm's index in the scheduler's state list (`i`) decides. In task groups where every Round 1 AUC was 0 (arm_sparse, maze, maze_infeasible, maze_trap, maze_trap_twin; acrobot and maze_coinflip almost so), the survivors were all 12 `ball` arms and 9 of 12 `buffer_scored` arms, and 0 of every other non-control method. The index order begins with ball, then buffer_scored.
2. **The first-reward measure.** `reached_reward` / `steps_to_first_reward` are defined in `train.py` (about lines 145 and 823) as the first eval in which any episode had reward > 0, and **the step-0 eval counts**. An untrained policy gets reward at step 0 on acrobot_swingup_sparse (most runs), pendulum_dense (dense reward, always) and ramp_deceptive (some seeds). So these Round 1 tie-breakers often carry no information.
3. **A cross-check false alarm.** The analysis cross-check against `report.json` fails ONLY because arm labels write their settings in a different order: the analysis sorts the keys, the sweep's `Arm.label()` keeps declared order. This is a bug in the cross-check's label matching. Whether the NUMBERS agree once labels are normalised is not yet known.
4. **Wall time.** Plain-PPO seed CV is about 11% (computed at export). About 15 s of fixed cost per run means rounds must not be pooled. The side-model premium is about 5–6%. `buffer_scored` and `visited_count` cost 2.2–2.6× on arm and claw tasks.
5. **Survivors are not separable.** Round 2 ICC of AUC across arms is about −0.03: seed noise is as large as arm differences among survivors (earlier audit, previous database snapshot).
6. **Earlier findings to re-verify on the full data** (from the earlier audit, `.../scratchpad/research/data-audit.md`):
   - buffer_scored discards a median 86% of outcomes as stale;
   - 23% of ball runs never replace a start;
   - never-succeeded share is ≥0.99 in most buffer_scored and ball runs;
   - 162 runs have ic/success ≥0.5 with eval success 0 (most on maze_infeasible);
   - 15 of 65 own_success runs never stored a trajectory;
   - the last PPO update was KL-stopped in 30% of runs;
   - plain PPO's AUC is only 0.13 on arm_dense and 0.20 on pendulum_dense, which are supposed to be dense sanity tasks;
   - nothing learned on the trap mazes, maze[lanes=5] or acrobot.

## Rules for every investigator

- **Read-only.** Do NOT edit any repo file. Do NOT commit. Do NOT call W&B or any network service. Do NOT open `.env`.
- **Every claim needs evidence you produced:** a query, a script output, or code with file:line. Put the scripts in an appendix or a file beside your report.
- **Separate verified facts from inferences**, and mark inferences. Say what would confirm each one.
- **Hunt for worst cases.** Assume there are more bugs like fact 1. For everything you touch, ask what could silently make the results wrong, and check it.
- **Don't run slow tests.** Never `pytest -m slow` or plain `pytest -q`. Running tests is not your job; reading them is fine.
- **Report.** Write the report to `.../scratchpad/audit2/<your-file>.md`. If the harness refuses the write, return the report in full as text. Otherwise return a summary of at most 300 words.
