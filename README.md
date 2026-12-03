# reset-curriculum-sweep

A sweep of reset-curriculum methods for GPU MuJoCo PPO, run on one RunPod pod under a $100 cap.

## What the sweep does

- **Grid.** Tasks x methods x scores, taken from `reset_curriculum_shortlist.md`. The tasks are in
  `src/resetsweep/tasks/`, the methods in `src/resetsweep/methods/`, the scores in
  `src/resetsweep/scores/`, and the allowed combinations in `src/resetsweep/sweep/arms.py`.
- **Training.** MuJoCo Warp (`mujoco-warp`) for batched GPU simulation, and a PyTorch PPO learner.
- **Scheduling.** A successive-rung scheduler (`src/resetsweep/sweep/scheduler.py`). Rung 0
  runs every arm on a short step budget. Promising arms are promoted to rungs with 3x and 9x
  the steps; above rung 0, arms that are clearly beaten on at least 2 common seeds are pruned
  at seed-level checkpoints, and a group with a failure storm or a failed `uniform` halts. Rung sizes are set from calibration
  measurements and the remaining budget, not hard-coded: the whole expected ladder (rung 0, the
  promoted arms and their expansions, with 2, 3 and 5 seeds) is sized to cost 90% of what
  calibration leaves, each job weighted by its measured calibration-probe slowdown. Task variants and other `p_task` values join at rung 1; `inverted(x)`
  controls and the dense tasks run only for finalists. If the rung-0 budget would fall below
  `SWEEP_MIN_R0_STEPS` (default 2,000,000 env steps) the sweep refuses to start.
- **Budget.** Account-wide cap of $100 by default, with a $5 margin ($0.50
  for a `--smoke` run, so `--cap 5 --smoke` leaves $4.50 to spend). `--cap` accepts up to 200 to
  top up an account that already spent most of $100; the launcher still refuses (exit 3) when
  the pod's own cap would pass 100, which `sweep-run` does not accept.
- **Output.** A final per-task and overall ranking (IQM with bootstrap intervals).

## Setup

Requires Python 3.12 (`requires-python = ">=3.12,<3.13"`) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Create a `.env` file in the repo root that sets these two keys, written as `NAME=value` lines:

- `RUNPOD_API_KEY`, from the RunPod console
- `WANDB_API_KEY`, from Weights & Biases

`.env` is git-ignored. The launcher reads it and never prints a value.

## Tests

```bash
uv run pytest                 # everything that runs on this machine, including slow tests
uv run pytest -m "not slow"   # skip tests marked slow (more than 10 s)
uv run pytest -m gpu          # tests that need CUDA
```

The full suite takes about 20 minutes or more. The `gpu` tests are skipped without CUDA; the
pod runs them (`uv run pytest -m gpu -q`) before the sweep starts.

Lint and type check:

```bash
uv run ruff check .
uv run pyright src
```

## Usage

`sweep-launch` (`resetsweep.launch.launcher:main`) creates a network volume and a pod on RunPod.
The pod fetches this repo at one pinned commit, runs `scripts/pod_bootstrap.sh`, and that runs `sweep-run`
(`resetsweep.sweep.main:main`).

The repo must be reachable by the pod: `--repo-url` (an `https://` URL) defaults to
`git remote get-url origin`. The pod checks out a commit SHA, never a moving branch: `--ref`
(a branch, tag or SHA) is resolved on the remote with `git ls-remote`, and without it the launcher
uses `git rev-parse HEAD`, or with `--volume-id` the SHA recorded for that volume in the ledger.
If the remote does not serve that commit, the launcher exits 2 with "push your branch first". The
SHA is recorded in the ledger.

1. **Dry run.** Reads from RunPod only (GETs), prints the request bodies, creates nothing. Secrets
   are printed as `***`.

   ```bash
   uv run sweep-launch --dry-run
   ```

   Output shape (run 2026-11-25; the dry run made no POST):

   ```text
   ledger: 0.00 USD spent by 0 earlier launch(es); cap 100.00
   data center EU-RO-1; GPUs to try: NVIDIA GeForce RTX 4090
   remaining=100.00 USD pod_cap=100.00 USD balance=<your balance> USD
   NVIDIA GeForce RTX 4090: 0.892 USD/h (gpu 0.89 + 20 GB volume 0.0019)
   max_hours=106.51 on NVIDIA GeForce RTX 4090
   dry run: POST /v2/network-volumes        { name, size: 20, dataCenter, type: STANDARD }
   dry run: POST /v2/pods (first GPU)       { name, image, gpu, disk, mounts, env: {...}, cmd }
   dry run: nothing created
   ```

   In the pod body, `SWEEP_RUNPOD_API_KEY` and `WANDB_API_KEY` appear as `"***"`; the other `env`
   entries are `REPO_URL`, `REPO_REF`, `SWEEP_CAP_USD`, `SWEEP_PROJECT_CAP_USD` (always
   100, the default account cap), `SWEEP_GPU_USD_PER_H`, `SWEEP_MAX_HOURS`, `SWEEP_STATE_DIR` and `WANDB_PROJECT`.

2. **Smoke run (costs money, not run for this README).** One short GPU run: calibrate the pendulum
   family and run the arm-family probes (`visited` and `buffer_scored` on `arm_sparse`), then
   run `uniform` and `visited` on `pendulum_sparse` and `uniform` on `maze_trap` for one rung.
   That rung is sized to cost half of what calibration left, counting every job without its
   own calibration probe (here `visited`, and `maze_trap`, whose family smoke does not
   calibrate) at 3x uniform's time, with r0 clamped to [100,000, 1,000,000] env steps
   (`SWEEP_SMOKE_MIN_R0_STEPS`, `SWEEP_SMOKE_R0_MAX_STEPS`). Smoke never exits 5.
   After calibration the smoke prints a `full-ladder projection` line (also in report.md,
   report.json and the W&B summary as `full_projection_*`): the full sweep's expected arms
   and USD per rung, r0, and whether a full run would exit 5, at `SWEEP_PROJECT_CAP_USD`
   (the launcher always sends 100, so a $5 smoke still answers the $100 question) less the $5 margin and the $10 calibration cap. It uses the
   throughput smoke measured (pendulum) and a fallback for every other family, so treat it
   as a rough check.

   ```bash
   uv run sweep-launch --cap 5 --smoke
   ```

3. **Learnability pilot (costs money, not run for this README).** A full sweep does not start
   without a current gate file (spec 9.2; `sweep-run` exits 8). The pilot writes it to
   `/workspace/pilot-learnability/learnability.json` on its network volume:

   ```bash
   uv run sweep-launch --pilot pilots/learnability.toml --dry-run
   uv run sweep-launch --pilot pilots/learnability.toml --cap <USD>
   ```

   The other specs in `pilots/` are the investigations of the spec's section 10; each runs
   the same way.

4. **Full sweep (costs money, not run for this README),** on the pilot's volume, so that
   `sweep-run` finds the gate file at its default `SWEEP_LEARNABILITY_FILE`. It checks the
   gate before calibrating and refuses one that is stale (another `pilots/learnability.toml`,
   or settings this sweep cannot run), refuses a gate measured at another commit than the
   one this sweep runs (`REPO_REF`; launched with `--volume-id`, the pod checks out the commit
   recorded for that volume, the pilot's), runs each family at the gate's env count and
   learning rate, refuses a gate whose budget exceeds the rung-1 budget (set `--r0-steps` so
   that 3 x r0 reaches it), and leaves out each task that failed.

   ```bash
   uv run sweep-launch --volume-id <the pilot's volume id> --r0-steps 8071729
   ```

The launcher prints the pod id, the hourly cost, `max_hours`, the W&B project, the resume command
and the volume delete command.

### Pilots and the learnability gate

A pilot is a fixed list of jobs with no selection: groups x arms x variants x seeds, all at the
spec's `budget_steps`. `sweep-launch --pilot PATH` sets `SWEEP_PILOT=PATH` on the pod, and
`sweep-run` runs the pilot through the same calibration, worker pool, budget guard and ledger
as a sweep. Run it with `--dry-run` first. Pilot seeds must lie in [10000, 11000), apart from
every sweep seed. The pilot writes `pilot_report.json` to its state dir and, for a spec with
`gate = true` whose every job finished, `learnability.json`: the gate file. An unfinished gate
pilot writes no gate file; launch it again on the same volume to resume it.

A full sweep (not smoke, not a pilot) checks the gate file before it calibrates, and exits 8
when the file is missing or unreadable, when its spec name, `spec_sha256` or `budget_steps`
differ from the spec at `SWEEP_LEARNABILITY_SPEC` as it is now, when its settings cannot run on
this sweep, when no sparse task passed or one has no verdict, or when its `budget_steps` is
above the sweep's rung-1 budget. The sweep runs each admitted family at the gate's `num_envs`
and learning rate, leaves out each task that failed (with a log line), and expands a task
variant only if its group passed. On resume, a gate other than the one the sweep started with
also exits 8.

Settings `sweep-run` reads for this:

| Variable | Meaning |
|---|---|
| `SWEEP_PILOT` | Pilot spec to run instead of a sweep (set by `--pilot`). Not with `SWEEP_SMOKE=1`. |
| `SWEEP_LEARNABILITY_FILE` | Gate file of a full sweep. Default `/workspace/pilot-learnability/learnability.json`, where `--pilot pilots/learnability.toml` writes it. |
| `SWEEP_LEARNABILITY_SPEC` | Spec the gate file must come from. Default `pilots/learnability.toml`, relative to the checkout. |
| `SWEEP_GATE_ANY_COMMIT` | `1` accepts a gate file whose commit, or this sweep's, is unknown: a pilot or sweep run off the pod, without `REPO_REF` (possibly on a dirty tree). Default `0`: such a gate exits 8. A gate measured at another known commit always exits 8. |
| `SWEEP_TIE_SEED` | Seed of the scheduler's random tie draws, an integer in [0, 2**64). Unset: drawn at first start. Saved in `scheduler.json` and `sweep_meta.json`; on resume a different value exits 2. The launcher does not pass it. |

### Flags

| Flag | Meaning |
|---|---|
| `--gpu ID` | RunPod GPU type id. Default `NVIDIA GeForce RTX 4090`. Tried first; if it has no stock the launcher tries fallbacks (`NVIDIA RTX A5000`, `NVIDIA A40`, `NVIDIA L4`, `NVIDIA RTX A6000`, `NVIDIA L40S`, `NVIDIA RTX 6000 Ada Generation`, `NVIDIA A100-SXM4-80GB`) by ascending live price. A GPU named with `--gpu` ignores `--max-usd-per-h`. |
| `--max-usd-per-h X` | Price ceiling for automatic picks (the default GPU and the fallbacks). Default 1.20. If nothing at or under it has stock, the launcher exits 2 and lists the in-stock GPUs above it with the command that picks each. |
| `--cap X` | Account-wide cap in USD, at most 200 (default 100). Exit 3 if the pod's own cap (`SWEEP_CAP_USD`, see Cost model) would pass 100. |
| `--volume-id ID` | Reuse this network volume (and its data center) to resume a sweep. |
| `--ref REF` | Branch, tag or SHA the pod checks out, resolved to a commit the remote serves. Default: the SHA recorded for `--volume-id`, else `git rev-parse HEAD`. A resume with a different SHA prints a warning: `sweep-run` records the commit (`REPO_REF`) in `sweep_meta.json` on first start and refuses to resume that state dir on another commit (exit 4). |
| `--repo-url URL` | Repo the pod clones. Default: `git remote get-url origin`. |
| `--dry-run` | Print the request bodies, create nothing. |
| `--smoke` | Short GPU smoke run (`SWEEP_SMOKE=1`). Uses state dir `/workspace/sweep-smoke`. |
| `--pilot PATH` | Run the pilot spec at `PATH` (repo-relative, e.g. `pilots/learnability.toml`, committed in the commit the pod checks out, byte for byte the same on disk) instead of the sweep: `SWEEP_PILOT=PATH`, state dir `/workspace/pilot-<spec name>`. Checked before any RunPod request (exit 2 if bad). Not with `--smoke`. |
| `--r0-steps N` | Rung-0 env steps per run (`SWEEP_R0_STEPS`, a positive integer), in place of the in-pod sizing; rung 1 runs 3 N. |

## Where results land

- **Weights & Biases.** Project `reset-curriculum-sweep` (your entity), group = sweep id. Per-run
  metrics, plus a sweep-level run with live metrics (spend, projected spend, jobs running and
  done, arms by status, current rung per group) and, at the end, the arm table and ranking.
- **Network volume**, mounted at `/workspace`:
  - `/workspace/sweep/` for a full sweep, `/workspace/sweep-smoke/` for a smoke run
  - `report.md` and `report.json`: each group with its state (`complete`, `partial` or
    `halted`) and a table of every arm on its highest rung (status, stop reason, IQM and CI
    on all its ok seeds, ok seeds of planned), its duplicate classes, the stops per group,
    method and reason, the arms stopped earlier, and the arm table. Only complete groups are
    ranked, on their final round, and only they count in the overall score; until every group
    is complete the report says "provisional: n of m groups complete". A complete group
    whose `uniform` lacks a final seed is listed, not ranked. A smoke run's groups are listed,
    not ranked. If the saved state contradicts its decision log, the report is still written
    with an `error` at the top, and `sweep-run` / `sweep-report` exit 7. `sweep-results
    analyse` cross-checks this report (format 2) against its own leaderboards and exits 1
    when they disagree, cannot be compared or share no arm.
    To rebuild both from the saved state (no W&B, while no `sweep-run` uses the dir):
    `uv run sweep-report --state-dir /workspace/sweep`
  - `sweep_metrics.jsonl`: a local copy of every live sweep metric (also holds `sink_errors`
    if W&B logging failed)
  - `bootstrap.log`, scheduler state, calibration record, and the pod's spend ledger
- **Local ledger** on the machine running `sweep-launch`: `~/.resetsweep/ledger.json`.

## Cost model and safety bounds

Cost is pod time x the pod's hourly price, plus storage for a 20 GB STANDARD network volume at
$0.07 per GB-month (from docs.runpod.io/storage/network-volumes, read 2026-11-24), about
$0.0019/h or $1.40/month. The 2026-11-25 dry run quoted the default RTX 4090 at $0.89/h.

Each of these limits is enforced in code:

- **Launcher budget check.** Before creating anything, the launcher settles its ledger from the
  RunPod billing API (every earlier launch's pod and volume spend), never below a floor of
  price x min(hours since the launch, its `max_hours`) plus volume storage while billing lags or
  reads 0 for a deleted pod. It exits 3 unless
  `cap - spent` is more than the margin ($5, or $0.50 with `--smoke`) and the account balance is at least `cap - spent`.
- **One pod at a time.** It exits 2 (dry run included) while any pod in its ledger still exists
  (any state except 404 or TERMINATED, so a stopped pod counts: it still bills its disk), and
  refuses while an earlier pod create is unresolved.
- **Price ceiling.** Automatic GPU picks cost at most `--max-usd-per-h` (default 1.20).
- **`SWEEP_MAX_HOURS` wall clock.** `max_hours = (remaining - margin) / (gpu USD/h + volume USD/h)`.
  The bootstrap counts it from the pod's first start (kept on the volume, so a restart does not
  reset it) and runs `uv sync`, the GPU tests and `sweep-run` under one deadline of
  `SWEEP_MAX_HOURS` minus a 10-minute reserve. Not covered by this bound: time before the
  bootstrap starts (image pull, clone) and volume storage while no pod runs.
- **In-pod ledger.** `sweep-run` tracks spend as wall clock x price in a ledger that survives pod
  restarts. It stops starting jobs that would pass `cap - margin`, and at `cap - margin` it kills
  running jobs and writes the report. Killed jobs are kept as in flight, so a resumed sweep reruns
  them. Calibration has its own $10 cap. It also stops 300 s before the bootstrap's deadline
  (`SWEEP_DEADLINE_EPOCH`), killing running jobs and writing the report.
- **Hang guard.** Each worker touches a heartbeat file on every metrics log. A job is killed
  only if that file has not moved for `SWEEP_HANG_S` (default 900 s) or it runs past 4x its
  estimate (a calibration probe's measured slowdown, or 3x uniform's time for an unprobed
  method), so slow arms are not dropped for being slow.
- **Self-delete trap.** The pod's command installs an EXIT trap that deletes the pod before it
  clones the repo, and the bootstrap installs its own. On any exit (success, failure, SIGTERM) the
  pod deletes itself through the RunPod API with retries, using `SWEEP_RUNPOD_API_KEY`, then
  RunPod's injected key, then `runpodctl`. A `DONE-<pod id>` marker on the volume stops a
  restarted container from redoing paid work.
- **Resume allowance.** When resuming on a volume, the pod cap is reduced by $2 per earlier launch
  on that volume (`SETUP_ALLOWANCE_USD`), an estimate for setup time that has not been measured
  on a GPU yet.

## Resume

The pod deletes itself when it exits, so a stopped sweep is resumed on a new pod that mounts the
same volume. The volume id is printed at launch.

```bash
uv run sweep-launch --volume-id <volume id>             # add --smoke if the first launch had it
```

`sweep-run` finds the saved scheduler state and continues; calibration is not repeated and the
arm plan does not change.

## Delete the network volume

The volume is kept after the pod ends and bills about $1.40/month until deleted. The launcher
prints the exact command at launch. With `RUNPOD_API_KEY` set in your shell:

```bash
curl -fsS -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" \
  https://api.runpod.io/v2/network-volumes/<volume id>
```

RunPod refuses (409) a delete within five minutes of the volume's creation. A volume left behind by a failed launch is reported by the
launcher as orphaned, with the same command.

## Exit codes

`sweep-launch`:

| Code | Meaning |
|---|---|
| 0 | Launched, or dry run done |
| 1 | Bad config (missing `.env` or key, corrupt ledger, git default unreadable), volume problem, or RunPod API error |
| 2 | No pod could be created, no data center fits, an earlier pod still exists, a usage error, a non-https repo URL, or a commit the remote does not serve ("push your branch first") |
| 3 | Refused by the budget check |

`sweep-run` (on the pod): 0 finished (also when it stopped at the budget or 300 s before the
bootstrap's deadline, `SWEEP_DEADLINE_EPOCH`, having written the report); 128 + signal number
after SIGTERM/SIGINT (workers killed, state saved, report written); 2 bad settings (a bad
`SWEEP_PILOT` spec, or a `SWEEP_TIE_SEED` other than the saved one, included); 3 budget already spent, or calibration
produced no usable measurement; 4 state dir made by another mode or arm set or on another commit
(`REPO_REF`, recorded in `sweep_meta.json`; skipped when unset, as in local runs), scheduler state
without its calibration, or a resume whose settings (such as `SWEEP_EVAL_N` or `SWEEP_ROLLOUT_LEN`)
change the saved arm ids; 5 the rung-0 budget would be below `SWEEP_MIN_R0_STEPS` (the log names
the numbers and the knobs: fewer tasks, fewer arms, fewer seeds); 6 the device is the CPU on a
RunPod pod (`RUNPOD_POD_ID` set); 7 the report was written with an `error` (the saved state
contradicts its decision log); 8 the learnability gate refused the sweep (see "Pilots and the
learnability gate"). Before the GPU tests, `scripts/pod_bootstrap.sh` runs a CUDA
gate (`torch.cuda.is_available()` and `warp.is_cuda_available()` must both be true); if it
fails, the bootstrap exits and the pod deletes itself. `scripts/pod_bootstrap.sh` exits 1 if it refuses
to start, 124 if a step hit the deadline, 137 if a step ignored TERM and was killed, otherwise
the failing step's exit code.

## Results

`sweep-results` (`resetsweep.results.cli:main`) turns the sweep's W&B runs and state files into
result tables, dashboard datasets and report tables. It keeps everything in one SQLite file,
`results/sweep-20261126-044842.sqlite` by default (`--db`). `results/` is gitignored.

```bash
uv run sweep-results ingest --group sweep-20261126-044842   # W&B runs, then results/state/ if it exists (or --state-dir DIR)
uv run sweep-results analyse        # result tables; exits 1 if the sweep's report.json disagrees
uv run sweep-results dashboard      # dataset files and store_batch.json in results/datasets/ (--out)
uv run sweep-results report-tables --report docs/results/<file>.md   # fill the table markers
```

`ingest` reads `WANDB_API_KEY` from `.env` (`--env-file`); the value is never printed or logged.
It reads the project `objones25/reset-curriculum-sweep` at `https://api.forge.coreweave.com`
(`--project`, `--base-url`) and the group named by `--group`, which has no default. A database
holds one group: `ingest` refuses a `--db` that already holds another group (give a new sweep
its own file, `--db results/<group>.sqlite`). It leaves out runs created in the last 30 minutes
(`--settle-minutes N`, 0 for none): the W&B server answers HTTP 500 for runs that new, and a
rerun picks them up, fetching history only for runs it does not yet hold as finished. A page of the run listing
that fails with a transient error is retried where it failed, after a backoff, not from the
first page. Without state files the
arm and run statuses are inferred from W&B and every table says so; copy the sweep's
`results.jsonl`, `scheduler.json`, `sweep_meta.json` and `report.json` to `results/state/` and
rerun `ingest` and `analyse` to make them authoritative. `dashboard` leaves the upload addresses
in `store_batch.json` as `/_blob/<upload:ID>` placeholders to be replaced when the files are
uploaded. A report marks each table with `<!-- table:NAME -->` ... `<!-- /table -->`; NAME is one
of `headline`, `overall`, `controls`, `p_task`, `dense`, `pruning`, `cost`, `funnel`.
A verdict in a table is a finding only where its Claim column says yes, which needs the final
round, authoritative statuses and a finished sweep (no sweep-level W&B run still running and at
least one finished). `report-tables` exits 1 when the report has no markers or a malformed one,
and the read commands exit 1 when the database does not exist yet.

`analyse` rewrites every `res_*` table in one transaction and records the snapshot it used in
`res_analysis_meta`. `dashboard` reads both summary schemas: a run's `reached` and `steps_to_first` come from its own summary (`reached_success` / `steps_to_first_success` for current runs, the stored first-sweep columns otherwise). `dashboard` and `report-tables` exit 1 when that table is missing, when it
does not match the current snapshot (rerun `analyse` after every `ingest`), or when the analysis
disagrees with the sweep's `report.json`. `analyse` exits 1 when state files are present but the
last `ingest` did not apply them. `ingest` exits 1 with one line when W&B stays unreachable.
A database written before schema version 3 is refused: delete it and ingest again.

`ingest` keeps every run's whole W&B history, every key of every row as received (`_runtime` and
`_timestamp` too), in the table `run_history`, one zlib-compressed row per run;
`store.read_history`, `read_history_rows` and `iter_histories` read it back. The `dashboard`
series datasets are built from it on a 25-point grid of the step budget: `train_curves_ic`,
`_method`, `_ppo` and `_budget` (per arm and round, the IQM over the ok seeds) and
`run_curves_eval`, `_ic`, `_method`, `_ppo`, `_budget`, `_cost` and `_other` (per final-round
run). A key's file is decided by its name, so the set of files is fixed and no key is left out
for size; a file over the 15 MB a dataset may hold is an export error. Their rows carry only the
join keys (`arm` and `round` into `arm_rounds`, `wandb_id` into `runs`), where the step budget
of the grid is.

The export also derives, without changing any analysis table: on `runs` and `arm_rounds` the
first reward with the step-0 evaluation set apart (`first_reward_after_start`,
`reward_at_start`; the first sweep's `steps_to_first_reward` counts that evaluation, while
`train.py` now reports `steps_to_first_success`, which does not), whole-run
throughput, effective pool share, turnover, fallback share, update completion, transfer gap,
inert and KL-stopped shares, the side-model premium, wall time against `uniform` of the same
task group and round, and `auc_equal_wall`, an approximate AUC over equal wall-clock time
(constant cost per step; `results/wallclock.py` also has the exact variant, which reads
`_runtime` from the stored histories and is not exported yet). `pruning_audit` gains `r0_*`
columns saying whether Round 1's tie-breakers could tell tied arms apart. Each dataset's meta
entry "Columns the export adds" defines them.

## Known limits

- With 3 seeds, the IQM (25% trimmed mean) drops no runs, so it equals the mean. At 5 seeds it
  keeps 3 (`src/resetsweep/sweep/stats.py`).
- The calibration measurements (steps/s per task family, the `num_envs` and worker grid, the
  per-launch setup allowance, pre-bootstrap pod time) have not been taken on a GPU yet. Rung
  sizes are therefore unknown until a GPU run reports them.
- GPU-only checks still open: the CUDA one-substep graph with per-substep callback, torch/warp
  stream ordering, CUDA generators, CPU contact checks inside arm `visited` methods, and
  host syncs in `buffer_scored`. They are covered only by `pytest -m gpu` (tests/test_gpu.py:
  G2 a GPU smoke of every method x score pair on pendulum and arm and every method on the two
  maze tasks, G3 CPU vs CUDA dynamics, G4 the worker pool on CUDA; plus G1 CUDA start states
  and G5 the CUDA gate) and the smoke run. None has run on a GPU yet.
- GPU batched MuJoCo is not reproducible run to run, so conclusions come from seeds, not single
  runs.
- The paid launches (`--smoke` and the full sweep) were not run while writing this README.
