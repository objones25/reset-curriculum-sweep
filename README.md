# Can choosing where training starts get a policy trained faster?

**Results dashboard: https://objones25.github.io/reset-curriculum-sweep/**

When reinforcement learning trains a robot policy, every training episode starts from a state
drawn from the task's own start distribution, written μ. A *reset curriculum* is a rule for
choosing those start states instead: for example, restarting near states where the agent is
just starting to succeed. The policy is always tested from one fixed set of starts drawn from μ
(on maze_infeasible, from the maze start only), so a curriculum only changes how the policy is
trained, not what it is judged on.

This project asks one question: **can a reset curriculum train a policy in less wall-clock time
(and so less money) than plain PPO?** Some curricula cost more time per step than plain PPO, so
needing fewer steps is not enough. A run counts as *trained* once its evaluation success stays at
0.95 or more until the run ends.

To answer it, we ran a sweep of 10 reset methods, two of them controls (plain PPO and one fixed
start), each paired with the scores it can use, on 11 simulated tasks on one rented GPU. The
sweep narrowed the field in three rounds; arm_sparse was halted in Round 2, so 10 tasks reached
the final round.

## What we found

From the valid sweep, `sweep-20261130-130800`. The dashboard has the details, the per-task
case studies and the limits; most numbers in its findings are filled in from the data, and its
main claims are checked against the data every time it is rebuilt.

Terms used below. An *arm* is one method, with its settings and score, on one task. An arm
*beats plain PPO* when it trained in at least as many runs (and at least one) and had a lower
median time to trained. *High confidence* means it ran all 5 runs and, on the seeds both ran,
trained sooner than plain PPO on at least 4 and later on none. Policies are evaluated 20 times per run, so a time to trained is only as
precise as one evaluation (a twentieth of the run).

- **Choosing start states helped most where plain PPO failed to train.** Plain PPO trained in no
  run on 6 of the 10 final tasks. On the four maze tasks a genetic arm (below) trained in all 5
  runs, and before plain PPO's run ended on every seed. On cartpole_swingup_sparse and arm_dense
  some arms also beat plain PPO, with less confidence. Where plain PPO never trained, a saving
  is measured against its whole run, so it is a lower bound.
- **Where plain PPO trained in most of its runs (claw, pendulum_dense, pendulum_sparse), few arms
  were faster.** On claw, where it trained in every run, the 2 arms that counted as faster won by one evaluation or by under a second. On
  pendulum_dense 18 arms did, but the only one with high confidence was point, a fixed start
  almost identical to plain PPO's own.
- **On ramp_deceptive plain PPO trained in 2 of 5 runs, and 28 arms beat it,** mostly by
  training in every run. On the two seeds where plain PPO did train, the difference is within
  one evaluation.
- **On pendulum_sparse, arms that needed fewer steps still took longer.** Each of their steps
  took more time than plain PPO's, and none had a lower median time to trained.
- **genetic beat plain PPO most often**: 102 of its 219 final-round arms, against 11 of 95 for
  walk, the method with the next most finalists.
- **Whether the score matters is unclear.** Against the same arm with its score inverted,
  genetic's real score trained faster 38 times and slower 20. But a random score did better
  than most real scores of the same method and settings on the same task in 15 of 25 such
  groups, and worse in 6.

How sure: at most 5 runs per arm (388 of the 515 final-round arms ran all 5; arms dropped early
ran 2 to 4), and no formal statistical tests. Runs shared one GPU four at a time. Runs that
trained exactly alike differed in seconds per step by about 4% in a typical pair and by more
than 10% in one pair in ten. Plain PPO ran at the start of each round and most arms over the
following hours and days, so a time difference of a few percent is not evidence. Arms reached
the final round by AUC (success over steps), not by time, and PPO's settings were tuned for
plain PPO.

## How the sweep works

- **Arm.** One cell of the sweep: a task with its settings, a method with its settings, and a
  score.
- **Methods** (`src/resetsweep/methods/`):

  | Method | What it does |
  |---|---|
  | `uniform` | Control, plain PPO: every episode starts from a fresh draw from μ. |
  | `point` | Control: every episode restarts from one fixed start state. |
  | `visited` | Restart from a state the training environments recently passed through. |
  | `visited_count` | Restart from visited states, favouring rarely visited regions. |
    | `own_success` | Restart from states along the agent's own successful trajectories, up to the moment of success. |
  | `buffer_scored` | Restart from a table of visited states, sampled by a score. |
  | `walk` | Keep a population of start states; replace low-scored ones by random-action walks from good ones. |
  | `ball` | Keep a population; replace low-scored ones by points near good ones. |
  | `genetic` | Keep a population; replace the worst fifth by mutated copies of the best fifth. |
    | `phased` | `visited_count` until it has stored four successful trajectories and trained for at least two episode lengths, then `own_success`. |

  Except for the two controls, each method sends a share `p_task` of resets to μ and the rest
  to its own start states.

- **Score** (`src/resetsweep/scores/`). A number per start state estimating how much there is to
  learn from starting there, such as how close its success rate is to one half. Two scores are
  controls: `random`, and `inverted`, which flips a real score.
- **Tasks** (`src/resetsweep/tasks/`). Pendulum swing-up, cartpole swing-up, a robot arm, a
  ramp, four mazes and a claw. Eight tasks with a sparse reward (only success pays) ran from
  Round 1; dense-reward versions of the pendulum and arm tasks, and claw, joined in the final
  round. The allowed method, score and task combinations are in `src/resetsweep/sweep/arms.py`.
- **Rounds.** Round 1 ran every arm for 8.07 million environment steps on 2 seeds. Round 2 gave
  the top third (rounded up) of each task's non-control arms, by mean AUC, three times the steps
  and up to 3 seeds, and added `p_task` variants of those arms; the two controls always go on.
  The final round did the same with nine times Round 1's steps and up to 5 seeds, and added the
  dense-reward tasks and the inverted-score controls. Arms clearly behind on AUC
  were dropped early. Training is GPU MuJoCo (MuJoCo Warp) with a PyTorch PPO learner.
- **Time.** Training seconds, from the runs' `perf/train_wall_s`: rollouts, the method's own work
  and PPO updates, not evaluations or start-up.

The design note behind the method and score shortlist is `reset_curriculum_shortlist.md`. The
dashboard's "How it works" tab gives every method's and score's rule, with the formulas.

## Repository map

| Path | What is there |
|---|---|
| `src/resetsweep/tasks/`, `methods/`, `scores/`, `ppo/`, `sim/`, `train.py` | Tasks, curriculum methods, scores, the PPO learner, GPU simulation, one training run |
| `src/resetsweep/sweep/` | The sweep: arm plan, rounds and selection, calibration, budget, worker pool, pilots, report |
| `src/resetsweep/launch/` | `sweep-launch`: starts the sweep on a RunPod GPU pod under a dollar cap |
| `src/resetsweep/results/` | `sweep-results`: downloads the runs, analyses them, builds the dashboard |
| `src/resetsweep/results/dashboard/` | The dashboard page (`index.html`, `app.js`) and its checked text (`verdicts.toml`) |
| `scripts/` | `pod_bootstrap.sh` (runs on the pod), `publish_pages.sh` (publishes the dashboard) |
| `pilots/` | Fixed pilot runs, including the learnability gate a full sweep needs |
| `docs/superpowers/specs/`, `plans/` | Design specs and implementation plans |
| `tests/` | The test suite |

## Setup

Requires Python 3.12 (`requires-python = ">=3.12,<3.13"`) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

The commands that call external services read keys from a git-ignored `.env` file in the repo
root, written as `NAME=value` lines, and never print them:

- `sweep-launch` needs `RUNPOD_API_KEY` (RunPod console) and `WANDB_API_KEY` (Weights & Biases).
- `sweep-results ingest` needs only `WANDB_API_KEY`.

## Tests

```bash
uv run pytest                 # everything that runs on this machine, slow tests included
uv run pytest -m "not slow"   # skip tests marked slow (more than 10 s)
uv run pytest -m gpu          # tests that need CUDA; skipped without it
uv run ruff check .
uv run pyright src
```

On 2026-12-03, `-m "not slow"` collected about 3,480 tests (the CUDA ones skip without a GPU)
and took 7.5 minutes on the author's Mac. The dashboard's
JavaScript tests need Node (`cd tests/results/js && node --test`); a few Python tests skip
without it. Tests marked `network` run only with `RESETSWEEP_NETWORK_TESTS=1`. The pod runs the
`gpu` tests before every sweep.

## Results: download, analyse, publish

`sweep-results` turns a sweep's W&B runs into one SQLite file per sweep,
`results/<group>.sqlite` (`results/` is git-ignored), then into result tables and the dashboard.

```bash
uv run sweep-results ingest --group sweep-20261130-130800      # writes results/sweep-20261130-130800.sqlite
uv run sweep-results analyse --db results/sweep-20261130-130800.sqlite
uv run sweep-results site --db results/sweep-20261130-130800.sqlite      # static site in results/site/
scripts/publish_pages.sh --db results/sweep-20261130-130800.sqlite       # publish it to GitHub Pages
```

- **`ingest`** reads the W&B project `objones25/reset-curriculum-sweep` on
  `https://api.forge.coreweave.com` (`--project`, `--base-url`; you need access to it). `--group`
  is required; `--db` defaults to `results/<group>.sqlite`, and a database that holds another
  group is refused. Runs created in the last 30 minutes are left for a later ingest
  (`--settle-minutes`), because the server fails on very new runs; a rerun lists the group again but downloads only the
  run histories it does not yet have. A failed page of the listing is retried where it failed.
- **State files.** Without the sweep's own state files, run and arm statuses are inferred from
  W&B and every table says so. `ingest` and `analyse` use `results/state/` (or `--state-dir`) only
  when its `sweep_id.txt` names the same sweep. The state files of `sweep-20261130-130800` are
  not in this checkout, so its statuses are inferred.
- **`analyse`** rebuilds every result table, including the time-to-trained tables the dashboard
  leads with, and exits 1 if the sweep's own `report.json` disagrees with them.
- **`site`** writes the dashboard as a static folder. Open it through a web server
  (`python3 -m http.server` inside it), not as a file. `dashboard` writes the same data for the
  claude.ai version of the page.
- **`publish_pages.sh`** builds the site in a fresh folder and pushes it as one new commit on the
  `gh-pages` branch, which GitHub Pages serves. It refuses to run while
  `src/resetsweep/results` has uncommitted changes, so every published version names its source
  commit. `--dry-run` builds the commit without pushing.
- **Checked text.** The dashboard's findings are written in
  `src/resetsweep/results/dashboard/verdicts.toml`. Most numbers come in through placeholders,
  and the main claims have checks against the data; a failed check stops the build
  (`VerdictStale`). A few figures, such as the timing-noise percentages, are written in by hand
  and are not checked, and neither is the explanatory text in the page itself.
- **`report-tables`** fills `<!-- table:NAME -->` ... `<!-- /table -->` markers in a markdown
  report with result tables (optional; no report uses it yet).

Every read command (`analyse`, `dashboard`, `site`, `report-tables`) requires `--db`, and exits
1 if that file does not exist. `ingest` also keeps every run's full W&B history in the table
`run_history`. Each dashboard dataset's "Columns the export adds" entry defines the columns it
derives.

## Running a sweep

This costs money: about $0.89 per hour for the default GPU as of 2026-11-25. The project's
paid runs (a smoke run, pilots, an invalid first sweep and the valid sweep) recorded $101.68 of
spend in the local ledger as of 2026-12-03. The first sweep, `sweep-20261126-044842`, is invalid
and must never be mixed into results.

`sweep-launch` creates a RunPod network volume and pod. The pod checks out this repo at one
pinned commit, runs `scripts/pod_bootstrap.sh`, and that runs `sweep-run`. The commit must be
on the remote: `--ref` (branch, tag or SHA) is resolved with `git ls-remote`; without it the
launcher uses `HEAD`, or with `--volume-id` the SHA recorded for that volume. If the remote does
not serve it, the launcher exits 2 with "push your branch first".

In the code, rounds are called rungs: rung 0 is Round 1, rung 1 is Round 2, rung 2 is the final
round.

1. **Dry run.** Reads from RunPod only, prints the request bodies with secrets as `***`, creates
   nothing.

   ```bash
   uv run sweep-launch --dry-run
   ```

   Abridged output (2026-11-25):

   ```text
   repo <url> at commit <sha>
   ledger: 0.00 USD spent by 0 earlier launch(es); cap 100.00
   data center EU-RO-1; GPUs to try: NVIDIA GeForce RTX 4090
   remaining=100.00 USD pod_cap=100.00 USD balance=<your balance> USD
   NVIDIA GeForce RTX 4090: 0.892 USD/h (gpu 0.89 + 20 GB volume 0.0019)
   max_hours=106.51 on NVIDIA GeForce RTX 4090
   dry run: POST /v2/network-volumes   (request body as JSON)
   dry run: POST /v2/pods (first GPU)  (request body as JSON)
   dry run: nothing created
   ```

   The pod body's `env` holds `SWEEP_RUNPOD_API_KEY` and `WANDB_API_KEY` (shown as `"***"`),
   `REPO_URL`, `REPO_REF`, `SWEEP_CAP_USD`, `SWEEP_PROJECT_CAP_USD` (always 100),
   `SWEEP_GPU_USD_PER_H`, `SWEEP_MAX_HOURS`, `SWEEP_STATE_DIR` and `WANDB_PROJECT`.

2. **Smoke run.** One short GPU run to check the pipeline: it calibrates the pendulum tasks, probes
   the arm tasks (`visited` and `buffer_scored` on `arm_sparse`), then runs `uniform` and
   `visited` on `pendulum_sparse` and `uniform` on `maze_trap` for one round. That round is sized
   to cost half of what calibration left, with Round 1 clamped to [100,000, 1,000,000] steps
   (`SWEEP_SMOKE_MIN_R0_STEPS`, `SWEEP_SMOKE_R0_MAX_STEPS`). It also prints a rough
   `full-ladder projection` of what a full $100 sweep would run.

   ```bash
   uv run sweep-launch --cap 5 --smoke
   ```

3. **Learnability pilot.** A full sweep refuses to start (`sweep-run` exits 8) without a current
   gate file, which this pilot writes to `/workspace/pilot-learnability/learnability.json` on its
   volume. A sparse task passes the gate when some pilot run's success rises by at least 0.02
   above its start; the gate also records the environment count and learning rate each kind of
   task runs at.

   ```bash
   uv run sweep-launch --pilot pilots/learnability.toml --dry-run
   uv run sweep-launch --pilot pilots/learnability.toml --cap <USD>
   ```

   The other specs in `pilots/` are the investigations in section 10 of
   `docs/superpowers/specs/2026-11-28-sweep-audit-fixes-design.md`; each runs the same way.

4. **Full sweep,** on the pilot's volume, so `sweep-run` finds the gate file:

   ```bash
   uv run sweep-launch --volume-id <the pilot's volume id> --r0-steps 8071729
   ```

   `--r0-steps` fixes Round 1's steps per run. 8,071,729 is the size the first sweep computed,
   reused so that Round 2 (3 × that) covers the gate's `budget_steps`, which the sweep requires.

The launcher prints the pod id, the hourly cost, `max_hours`, the W&B project, the resume command
and the volume delete command.

### Pilots and the learnability gate

A pilot is a fixed list of jobs with no selection: tasks × arms × variants × seeds, all at the
spec's `budget_steps`. `sweep-launch --pilot PATH` sets `SWEEP_PILOT=PATH` on the pod, and
`sweep-run` runs it through the same calibration, worker pool, budget guard and ledger as a sweep.
Pilot seeds must lie in [10000, 11000), apart from every sweep seed. A pilot writes
`pilot_report.json` to its state dir and, for a spec with `gate = true` whose every job finished,
`learnability.json`, the gate file. An unfinished gate pilot writes no gate file; launch it again
on the same volume to resume it.

A full sweep (not smoke, not a pilot) checks the gate file before it calibrates, and exits 8 when:

- the file is missing or unreadable;
- its spec name, `spec_sha256` or `budget_steps` differ from the spec at
  `SWEEP_LEARNABILITY_SPEC` as it is now;
- its settings cannot run on this sweep, or it was measured at another commit;
- no sparse task passed, or one has no verdict;
- its `budget_steps` is above the sweep's Round 2 budget;
- on resume, it is not the gate the sweep started with.

The sweep then runs each admitted kind of task at the gate's `num_envs` and learning rate, leaves
out each task that failed (with a log line), and adds a task's variants only if it passed.

| Variable | Meaning |
|---|---|
| `SWEEP_PILOT` | Pilot spec to run instead of a sweep (set by `--pilot`). Not with `SWEEP_SMOKE=1`. |
| `SWEEP_LEARNABILITY_FILE` | Gate file of a full sweep. Default `/workspace/pilot-learnability/learnability.json`. |
| `SWEEP_LEARNABILITY_SPEC` | Spec the gate file must come from. Default `pilots/learnability.toml`, relative to the checkout. |
| `SWEEP_GATE_ANY_COMMIT` | `1` accepts a gate whose commit, or this sweep's, is unknown (a run off the pod, without `REPO_REF`). Default `0`. A gate measured at another known commit always exits 8. |
| `SWEEP_TIE_SEED` | Seed of the scheduler's random tie draws, an integer in [0, 2**64). Unset: drawn at first start and saved; on resume a different value exits 2. The launcher does not pass it. |

### Flags

| Flag | Meaning |
|---|---|
| `--gpu ID` | RunPod GPU type id. Default `NVIDIA GeForce RTX 4090`. If it has no stock, the launcher tries `NVIDIA RTX A5000`, `NVIDIA A40`, `NVIDIA L4`, `NVIDIA RTX A6000`, `NVIDIA L40S`, `NVIDIA RTX 6000 Ada Generation` and `NVIDIA A100-SXM4-80GB`, cheapest live price first. A GPU named with `--gpu` ignores `--max-usd-per-h`. |
| `--max-usd-per-h X` | Price ceiling for automatic picks. Default 1.20. If nothing at or under it has stock, the launcher exits 2 and lists the in-stock GPUs above it. |
| `--cap X` | Account-wide cap in USD, at most 200 (default 100); above 100 it tops up an account that already spent most of $100. Exit 3 if the pod's own cap (`SWEEP_CAP_USD`) would pass 100. |
| `--volume-id ID` | Reuse this network volume (and its data center), to resume or to run on a pilot's volume. |
| `--ref REF` | Branch, tag or SHA the pod checks out. Default: the SHA recorded for `--volume-id`, else `HEAD`. `sweep-run` refuses to resume a state dir on another commit (exit 4). |
| `--repo-url URL` | Repo the pod clones (https only). Default: `git remote get-url origin`. |
| `--dry-run` | Print the request bodies, create nothing. |
| `--smoke` | Short GPU smoke run (`SWEEP_SMOKE=1`), state dir `/workspace/sweep-smoke`. |
| `--pilot PATH` | Run the pilot spec at `PATH` (repo-relative, committed, and unchanged on disk) instead of the sweep; state dir `/workspace/pilot-<spec name>`. Not with `--smoke`. |
| `--r0-steps N` | Round 1's environment steps per run (`SWEEP_R0_STEPS`), in place of the in-pod sizing. |

### How a sweep is sized and stopped

- **Sizing.** Round sizes come from calibration measurements on the pod and the remaining
  budget: the whole expected plan (Round 1, the promoted arms and their variants, on 2, 3 and 5
  seeds) is sized to cost 90% of what calibration leaves. If Round 1 would fall below
  `SWEEP_MIN_R0_STEPS` (default 2,000,000 steps), the sweep refuses to start (exit 5).
- **Dropping and halting.** From Round 2, an arm clearly behind the leader on AUC on at least 2
  shared seeds is dropped. A task halts when too many of its arms fail on the same seed, or when
  every plain PPO run of a round fails (crashes or produces non-finite values).
- **Report.** `sweep-run` writes `report.md` and `report.json`: each task with its state
  (`complete`, `partial` or `halted`), every arm on its last round with its AUC, and a ranking of
  complete tasks by IQM AUC (the mean of the middle half of runs) with bootstrap intervals. This
  ranking counts steps, not seconds; the time question is answered by `sweep-results`.
  `uv run sweep-report --state-dir /workspace/sweep` rebuilds it from the saved state.

### Where a sweep's data lands

- **Weights & Biases.** Project `reset-curriculum-sweep`, group = sweep id: per-run metrics, plus a
  sweep-level run with live spend, progress and, at the end, the arm table and ranking.
- **The network volume**, mounted at `/workspace`: `/workspace/sweep/` (or `sweep-smoke/`, or
  `pilot-<name>/`) holds the report, `sweep_metrics.jsonl` (a local copy of every live metric),
  `bootstrap.log`, the scheduler state, the calibration record and the pod's spend ledger.
- **The local ledger** on the machine running `sweep-launch`: `~/.resetsweep/ledger.json`.

### Cost model and safety bounds

Cost is pod time × the pod's hourly price, plus a 20 GB STANDARD network volume at $0.07 per
GB-month (docs.runpod.io/storage/network-volumes, read 2026-11-24): about $0.0019 per hour, or
$1.40 per month. Each limit below is enforced in code:

- **Launcher budget check.** Before creating anything, the launcher settles its ledger from the
  RunPod billing API, never below price × hours run while billing lags. It exits 3 unless
  `cap − spent` is more than the margin ($5, or $0.50 with `--smoke`) and the account balance is
  at least `cap − spent`.
- **One pod at a time.** It exits 2 while any pod in its ledger still exists (a stopped pod still
  bills its disk), and while an earlier pod create is unresolved.
- **Wall clock.** `max_hours = (remaining − margin) / (GPU $/h + volume $/h)`. The bootstrap
  counts it from the pod's first start (kept on the volume) and runs `uv sync`, the GPU tests and
  `sweep-run` under one deadline, 10 minutes short of it. Not covered: time before the bootstrap
  starts, and volume storage while no pod runs.
- **In-pod ledger.** `sweep-run` tracks spend as wall clock × price. It stops starting jobs that
  would pass `cap − margin`, and at `cap − margin` it kills running jobs and writes the report;
  killed jobs rerun on resume. Calibration has its own $10 cap. It also stops 300 s before the
  bootstrap's deadline.
- **Hang guard.** A job is killed only if its heartbeat file has not moved for `SWEEP_HANG_S`
  (default 900 s) or it runs past the larger of 900 s and 4× its estimated time, so slow arms are not dropped for being
  slow.
- **Self-delete.** On any exit (success, failure, SIGTERM) the pod deletes itself through the
  RunPod API, with retries. A `DONE-<pod id>` marker on the volume stops a restarted container
  from redoing paid work.
- **Resume allowance.** On a reused volume, the pod cap is cut by $2 per earlier launch on it
  (`SETUP_ALLOWANCE_USD`), an estimate of setup time, not a measurement.

### Resume

The pod deletes itself when it exits, so a stopped sweep resumes on a new pod that mounts the same
volume. Use the resume command the launcher printed, which repeats the first launch's mode
(`--smoke` or `--pilot PATH`):

```bash
uv run sweep-launch --volume-id <volume id>
```

`sweep-run` finds the saved scheduler state and continues; calibration is not repeated and the
arm plan does not change.

### Delete the network volume

The volume outlives the pod and bills about $1.40 per month until deleted. The launcher prints the
exact command. With `RUNPOD_API_KEY` set in your shell:

```bash
curl -fsS -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" \
  https://api.runpod.io/v2/network-volumes/<volume id>
```

RunPod refuses (409) a delete within five minutes of the volume's creation. The launcher reports a
volume left behind by a failed launch as orphaned, with the same command.

### Exit codes

`sweep-launch`:

| Code | Meaning |
|---|---|
| 0 | Launched, or dry run done |
| 1 | Bad config (missing `.env` or key, corrupt ledger, unreadable git default), a volume problem, a RunPod API error, or the ledger could not be saved after a pod create failed |
| 2 | Usage error, bad `--pilot`, `--gpu` not in RunPod's catalog, nothing in stock under the price ceiling, no data center fits, an earlier pod still exists, a non-https repo URL, or a commit the remote does not serve |
| 3 | Refused by the budget check, or the pod could not be repriced (it is then deleted) |

`sweep-run` (on the pod):

| Code | Meaning |
|---|---|
| 0 | Finished, also when it stopped at the budget or before the deadline after writing the report |
| 2 | Bad settings, including a bad `SWEEP_PILOT` spec or a changed `SWEEP_TIE_SEED` |
| 3 | Budget already spent, or calibration produced no usable measurement |
| 4 | State dir made by another mode, arm set or commit, or a resume whose settings change the arm ids |
| 5 | Round 1 would be below `SWEEP_MIN_R0_STEPS` |
| 6 | Running on the CPU on a RunPod pod |
| 7 | The report was written with an `error` (saved state contradicts its decision log) |
| 8 | The learnability gate refused the sweep |
| 128 + signal | Stopped by SIGTERM or SIGINT, state saved, report written |

`scripts/pod_bootstrap.sh` first checks that CUDA works for both PyTorch and Warp; if not, it
exits and the pod deletes itself. It exits 1 if it refuses to start, 124 if a step hit the
deadline, 137 if a step ignored TERM and was killed, otherwise the failing step's exit code.

## Known limits

- **At most five runs per arm** in the final round, and no formal statistical tests. With 3 runs, the IQM
  keeps all 3, so it equals the mean; with 5 it keeps the middle 3 (`src/resetsweep/sweep/stats.py`).
- **GPU simulation is not reproducible run to run**, so conclusions come from seeds, not single
  runs.
- **Timing noise.** Runs shared one GPU, four at a time; see "What we found".
- **Statuses are inferred** for the valid sweep, because its state files are not in this
  checkout (see "State files").
- **PPO's settings were tuned for plain PPO** and used unchanged by every curriculum; claw ran
  on fallback settings.
