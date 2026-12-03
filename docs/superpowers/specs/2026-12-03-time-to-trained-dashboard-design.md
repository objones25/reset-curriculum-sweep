# Results dashboard around time to trained: design

Date: 2026-12-03. Sweep: `sweep-20261130-130800` (commit 7374f4c), finished.

## Intent

A final grad-school class project. The page must let a reader say, with stated confidence and
honest limits: *these method + score combinations seem to train a policy in less time, so less
money, than plain PPO on these tasks.* The project's one question: **can we pick reset states
strategically to train a policy in less time?** Methods such as genetic cost more time per env
step than plain PPO, so fewer steps is not enough: they must reach a trained policy in less
wall-clock time. AUC stays on the page as supporting evidence; it does not by itself answer
the question.

## Goals, non-goals, anti-goals

- Goal: per task, which combinations beat plain PPO on time to a trained policy, and how sure
  we are. Cross-task: which combinations win on several tasks.
- Goal: say plainly where nothing beats plain PPO (pendulum_sparse) and where the winner is a
  trivial control (point on pendulum_dense).
- Goal: disclose the methodology's limits (selection luck, shared GPUs, evaluation spacing,
  never-trained as a lower bound, budget, inferred statuses, the halted task).
- Non-goal: paper-grade statistics. A simple, disclosed confidence rule is enough.
- Anti-goal: any number that does not answer a stated question, or that is driven by a
  confound (group totals over groups of different size, GPU share by method). Anti-goal: any
  stale or unverified claim; the same depth of text for every task regardless of how clear it is.

## Definitions (agreed with the owner)

- **Trained**: a run is trained from the first evaluation after which eval success stays at or
  above **0.95** through the last evaluation ("held to the end"). Its **time to trained** is
  `perf/train_wall_s` logged with that evaluation (cumulative training seconds; evaluation and
  start-up excluded); its **steps to trained** is `env_steps/total` there. A run never trained
  has time to trained = never.
- **Stability** (separate column): of the evaluations after the run first reached 0.95, the
  share at or above 0.95.
- **Plain PPO's bar on a seed**: its time to trained, or, when that run never trained, its full
  training time ("at least this long": PPO was not trained when its run ended, so an arm trained
  sooner saved at least the difference). The page must say that never trained within the budget
  is a lower bound, not proof PPO never would.
- **Contender** (final round, per task): an arm, other than plain PPO, trained on at least as
  many runs as plain PPO (and at least one), whose median time to trained (never counted as
  never) is below the median of plain PPO's bars.
- **Confidence**, seed-matched on the final-round seeds both ran (200 to 204): the arm wins a
  seed when it is trained before plain PPO's bar on that seed, else loses.
  High: at least 4 wins, no losses, and all 5 runs. Medium: more wins than losses. Low: the rest.
- **Ranking** of contenders per task: runs trained (descending), then median time to trained.
- **Per-step price** of a method on a task and round: its arms' median seconds per env step
  over plain PPO's (`perf/train_wall_s / env_steps/total` at the last evaluation), for the
  break-even statement "at a ratio r it must reach trained in under 1/r of plain PPO's steps".
- Money: time ratios are cost ratios on the same GPU; dollars, where shown, are time times the
  sweep's average price per run-second (sweep spend / summed run seconds), stated as approximate.

## Per-task depth (the owner's direction: not the same detail for every task)

Computed facts drive a tier, the prose is hand-written:

- Short entry (top 3 contenders, count, link to Data and health): plain PPO never trained and
  at least one high-confidence contender: maze_narrow, maze_coinflip, maze.
- Reasoned entry (what we conclude, from which evidence, how sure): plain PPO never trained but
  the evidence is thinner: maze_infeasible, arm_dense, cartpole_swingup_sparse.
- Case studies with graphs: pendulum_sparse (no contender; PPO collapses after training),
  pendulum_dense (point wins; dips everywhere), claw (PPO already fast; 2 medium contenders),
  ramp_deceptive (PPO all-or-nothing; inverted scores among the leaders).

A test pins each hand-written tier and quoted number to the computed tables, so a data change
fails the build instead of leaving the prose stale. The hand-written text is shown only when the
snapshot's group is `sweep-20261130-130800`.

## Page structure

1. Summary: the thesis answer; a per-task table (plain PPO runs trained and bar, top contender,
   its time, time saved, confidence, contender count, link to depth); 3 to 5 takeaways; a short
   "how sure are we" paragraph linking to the limits.
2. Results by task: the task's hand-written entry, its ranked contenders (time, steps,
   stability, wins, confidence), then the existing AUC views (forest, board, curves).
3. Analysis: cross-task takeaways only: combinations that are contenders on several tasks; the
   per-step price and break-even per method; does the score matter (against inverted and
   random, on time to trained and AUC); does a curriculum cost time on the dense tasks.
4. Case studies: the four above, with graphs of runs against training time.
5. What was tested (existing).
6. How it works: the methods' and scores' math, how arms were chosen between rounds, and the
   limits.
7. Data and health: runs and failures; per-run overhead (replaces the GPU-share charts, which
   are removed); arms below the floor (success at plain PPO's bar); the explorer; AUC tables.
8. Reference: the glossary, with entries for the new terms and every stale entry fixed.

## Approaches considered

1. Chosen: every number in the Python analysis step (new result tables, tested), the page only
   displays; hand-written verdicts and case studies quoting computed numbers, pinned by tests.
2. Fully generated text from templates: never stale, but reads like a form, the "tells us
   nothing" failure again.
3. A hand-written report beside a data-only dashboard: two places to keep consistent.

## Left to the builder

Layout details, chart forms (following the dataviz skill), table columns beyond those named,
the exact case-study graphs.
