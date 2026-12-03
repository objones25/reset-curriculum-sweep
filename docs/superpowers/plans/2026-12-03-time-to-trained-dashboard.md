# Time-to-trained dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the results dashboard (claude.ai artifact and `results/site`) around time to a trained policy against plain PPO, with honest per-task depth, case studies, the methods' math, and every stale claim fixed.

**Architecture:** New pure module `results/training_time.py` computes per-run time to trained from the stored W&B histories; `questions.analyse` writes three new result tables; `dashboard/datasets.py` exports them; `index.html`/`app.js` display them. Hand-written verdicts and case studies live in `dashboard/verdicts.toml`, each quoted number pinned to the computed tables by a test.

**Tech Stack:** Python 3.12 (uv, pytest, ruff, pyright), SQLite, vanilla JS + d3 in the page (node tests in `tests/results/js`).

**Spec:** `docs/superpowers/specs/2026-12-03-time-to-trained-dashboard-design.md`

## Global Constraints

- Floor `TRAINED_FLOOR = 0.95`; trained = held at or above it through the last evaluation.
- Time = `perf/train_wall_s` at the evaluation; steps = `env_steps/total` there.
- Plain PPO's bar on a seed = its time to trained, else its full training time (a lower bound).
- Contender: not `uniform`; runs trained >= PPO's and >= 1; median time to trained (never = inf) < median of PPO's bars. Confidence on shared seeds: high = wins >= 4, losses 0, 5 runs; medium = wins > losses; else low. Rank: runs trained desc, then median time.
- Every page claim must be checked against code or data; no group totals over unequal groups.
- Hand-written prose shows only when `snapshot.group == "sweep-20261130-130800"`.

## Review Focus

- A run whose history lacks `perf/train_wall_s` at an eval row (step 0 row has None): treat step-0 time as 0; raise on a later missing value.
- A group-round with no plain PPO run (e.g. variant groups): no contender rows, no crash.
- An arm with a retried seed (seed >= 1000): pair by `seed % 1000`, latest ok run wins (as `arm_rounds`).
- A run that ends exactly at 0.95 on its last eval only: trained at that eval, stability 1.0 (no later evals) shown as "-".
- Dropped-early arms (2 to 4 runs): may be contenders, never high confidence.

---

### Task 1: Time to trained per run

**Files:** Create `src/resetsweep/results/training_time.py`; Test `tests/results/test_training_time.py`.

**Interfaces — Produces:** `@dataclass(frozen=True) class RunTime: trained_s: float | None; trained_steps: int | None; first_reach_s: float | None; stability: float | None; full_s: float; full_steps: int`; `def run_time(eval_rows: Sequence[Mapping[str, Any]]) -> RunTime` (rows = history rows that carry `eval/success`, any order); `def ppo_bar(r: RunTime) -> float`.

- [ ] Tests: curve 0, .96, .5, .97, 1.0 -> trained at the 4th eval (.97), first reach at the 2nd, stability 2/3 (later evals .5, .97, 1.0); never -> `trained_s is None`; exactly-at-floor counts; step-0 None time is 0; missing later time raises ValueError; `ppo_bar` returns full_s when never trained.
- [ ] Implement; run `uv run pytest tests/results/test_training_time.py -q` -> pass; commit.

### Task 2: Result tables time_runs, time_arms, method_price

**Files:** Modify `src/resetsweep/results/questions.py` (analyse tables list); add functions to `training_time.py`; Test `tests/results/test_training_time.py`, `tests/results/test_analysis_questions.py`.

**Interfaces — Produces:** `def time_runs(conn, arm_rounds_rows) -> list[Row]` (one row per counted run: group, round, arm, method, score, seed_slot, wandb_id, RunTime fields); `def time_arms(time_run_rows) -> list[Row]` (per group, round, arm: n_runs, n_trained, median_trained_s, median_trained_steps, median_stability, ppo_n_trained, ppo_bar_median_s, wins, losses, contender, confidence, rank (contenders only), time_saved_s = ppo_bar_median_s - median_trained_s); `def method_price(time_run_rows) -> list[Row]` (group, round, method: median s/step of its runs over PPO's, n_runs).

- [ ] Tests on hand-built rows: contender/confidence/rank exactly per Global Constraints (PPO 0 trained uses full times; dropped-early arm cannot be high; no PPO in group -> no contender fields); ranking order; price ratio.
- [ ] Wire into `analyse` (descriptions name the floor and the bar rule); `uv run pytest tests/results -q -m "not slow"` pass; commit.

### Task 3: Datasets and snapshot fields

**Files:** Modify `src/resetsweep/results/dashboard/datasets.py` (`DATASET_IDS`, `_SPECS`, `_snapshot_rows`), `tests/results/test_dashboard.py` (count 30 -> 33).

- [ ] Datasets `time_arms`, `method_price`, `time_curves` (per run of PPO and each task's top 3 contenders, final round: eval points with steps, train_s, success; for the case-study graphs).
- [ ] Snapshot adds `budget_<round>` (the single step budget of the round's sweep runs; raise if several) and `groups_<round>`.
- [ ] Tests pass; commit.

### Task 4: Re-ingest for the real commit

- [ ] Retry the ingest (from repo root). If W&B's service times out again, find why (page size, retry class) before changing code; a fix gets its own test and commit. Then `analyse`; check `snapshot.code_commit` starts `7374f4c`.

### Task 5: Hand-written verdicts, pinned

**Files:** Create `src/resetsweep/results/dashboard/verdicts.toml` (per task: `tier` short|reasoned|case, `text`, `quotes` = list of {table, key fields, field, value}); Test `tests/results/test_verdicts.py` (every quote matches the computed table in the real DB within display rounding; tiers match the rule: short = PPO 0 trained and a high contender; reasoned = PPO 0 trained, no high; case = the four named tasks). Exported as dataset `verdicts`.

### Task 6: Summary tab

- [ ] Thesis paragraph, per-task table (PPO runs trained / bar, top contender, its time, time saved, confidence, contender count, depth link), takeaways from verdicts.toml, "How sure are we" linking to How it works.

### Task 7: Results by task

- [ ] Task entry from verdicts; ranked contender table (time, steps, stability, wins-losses, confidence); keep forest/board/curves (AUC) with their notes corrected.

### Task 8: Analysis tab

- [ ] Combinations that are contenders on the most tasks (method+score, any p_task); per-method price and break-even; score vs inverted and random (time and AUC, from contrasts + time_arms); dense tasks: time cost of a curriculum.

### Task 9: Case studies tab

- [ ] pendulum_sparse, pendulum_dense, claw, ramp_deceptive: text from verdicts.toml, a graph of success against training time per run (PPO and the top contenders) from `time_curves`.

### Task 10: How it works tab

- [ ] Math section (scratchpad draft, every formula verified against the code), selection rules, early dropping, halting, limits (selection luck, shared GPUs, evaluation spacing, never-trained lower bound, inferred statuses, budget, arm_sparse halted).

### Task 11: Data and health + glossary + every audit fix

- [ ] Remove GPU-share charts and the by-score cost section; add per-run overhead table (method_price) and arms below the floor (success at PPO's bar); fix every non-OK row in `scratchpad/audit/*.md`; glossary entries for trained, stability, contender, confidence; all stale glossary entries corrected.

### Task 12: Verify and ship

- [ ] Full suite (`uv run pytest -q -m "not slow"`), JS tests, ruff, pyright.
- [ ] Fresh subagent audits every user-visible claim against code and DB (no access to my reasoning); fix what it finds.
- [ ] Rebuild `results/site`, publish the artifact (datasets + files), check both in Chrome.
- [ ] Draft the project CLAUDE.md rule for the owner's review (not committed without their OK); commit the rest.
