# Sweep Results: Database, Dashboard and Report Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the reset-curriculum sweep's runs (W&B group `sweep-20261126-044842` plus the sweep's own state files) into a SQLite database, statistically careful result tables, a private interactive dashboard page and a newcomer-readable report.

**Architecture:** A new subpackage `resetsweep.results`. The pipeline runs in a fixed order:
1. Pure record parsing (W&B payload → typed records).
2. A SQLite store.
3. Two thin I/O sources: W&B, and the copied state files.
4. Pure inference helpers.
5. Pure analysis functions that write `res_*` tables.
6. A dashboard renderer that embeds those tables in one self-contained HTML file.
7. Markdown table generation for the report.

The analysis reuses `resetsweep.sweep.stats`, so its numbers match the sweep's own report.

**Tech Stack:** Python 3.12, uv, stdlib `sqlite3`/`tomllib`/`concurrent.futures`, numpy, wandb 0.31.2 (read-only API), pytest + hypothesis, SciPy as a dev-only test oracle, vanilla JS + inline SVG for the page, `node --test` for the page's pure JS.

**Spec:** `docs/superpowers/specs/2026-11-27-sweep-results-analysis-design.md` (approved 2026-11-27).

## Global Constraints

- **Sources:**
  - The W&B project is `objones25/reset-curriculum-sweep`, group `sweep-20261126-044842`, API base URL `https://api.forge.coreweave.com`.
  - The key is read only via `resetsweep.launch.env_file.load_secrets(Path(".env"))`. Never print, log or store it. Never open `.env` in an editor or tool.
  - The W&B API is read-only. Nothing writes to W&B or changes the sweep, scheduler or training code.
- **Rounds:**
  - Round = rung: 0, 1, 2. The budgets in this sweep are 8,071,729 / 24,215,187 / 72,645,561 env steps. Derive them, don't hard-code them: `infer_ladder` returns the three and asserts ×3 exact.
  - Never average or rank results from different rounds together.
- **Run kinds:**
  - Tuning run ⇔ `config.eval_every_steps == config.step_budget`.
  - Sweep run ⇔ `config.step_budget // 20 == config.eval_every_steps` (main.py:1065).
  - The sweep-level run ⇔ `job_type == "sweep"`.
  - Anything else raises `UnknownRunKind`.
- **Seeds and statuses:**
  - Retry: `attempt = seed // 1000`, `base_seed = seed % 1000`.
  - W&B status is only ever `"ok"`. A run with no `auc` gets status `"not_ok"` with `status_source = "inferred"`, until the state files supply the real status (`status_source = "state"`).
- **Statistics:**
  - `stats.iqm` and `stats.bootstrap_ci(seed=0, n_boot=2000)` for per-arm numbers.
  - Normalisation: `uniform` = 0, best = 1 via `stats.normalise`.
  - Equal seeds: the first k ok seeds in seed order, where k is the group's common count, as in `sweep/report.py`.
  - Verdicts: an exact two-sided permutation test on the difference of means, with BH at q = 0.10 within each task group's family. The labels are `better`, `worse`, `no clear difference` and `no signal` (all zeros on both sides). The label is `not tested` when the common seeds are < 3 (Q4/Q5), and `1 seed — no verdict` when k = 1.
  - Overall CI: hierarchical bootstrap, 2,000 resamples, seed 0.
  - Dense "doesn't hurt" margin: −0.05 AUC.
- **Evidence levels:** final round = claims; round 1 (3 seeds) = "suggestive"; round 0 (1 seed) = descriptive only.
- **Files:**
  - The database is `results/<group>.sqlite`, and `results/` is gitignored, page included. The repo is public.
  - The report is `docs/results/2026-11-xx-sweep-results.md`, dated on the day it's written.
- **Page:** a claude.ai Data-type artifact (private, https://claude.ai/artifact/2SMhYeFGbpZuDkjcg4AhyB). The page files are at most 256 KB each and the dataset files at most 15 MB each. Every figure comes from a dataset, under the type's rules (Task 9).
- **Process:**
  - Test-first. `uv run ruff check`, `uv run ruff format --check` and `uv run pyright` stay clean.
  - Conventional Commits, each ending `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - Branch `feat/results-analysis`.

## Review Focus

1. **A run that is still `running` at ingest time** is stored as `running`, re-fetched on the next ingest and never counted as not ok. Tested in Task 3.
2. **A W&B error partway through ingest** (timeout, 429, 5xx): bounded retries. A rerun resumes with no duplicate rows and no lost curves. Tested in Task 3.
3. **A group whose `uniform` is missing at the round, or whose best IQM equals `uniform`'s** (both all-zero): there is no crash and no NaN. The group is labelled `anchorless` or `unscaled` and left out of the overall table. Tested in Task 6.
4. **An arm with a retry seed (≥ 1000) and a not-ok seed:** the first-k-ok rule picks base seeds before retries, and the not-ok seed is counted in `seeds_total`, not silently dropped. Tested in Task 6.
5. **A provisional snapshot whose final round has k = 1:** the leaderboard shows `1 seed — no verdict`, with no CI and no BH entry. The page shows the provisional banner. Tested in Tasks 6 and 9.

---

## File Structure

```
src/resetsweep/results/
  __init__.py          package docstring only
  records.py           W&B payload dict -> RunRecord, CurvePoint; kind/round/retry/label rules; arm_id + AUC integrity checks
  store.py             SQLite schema, upserts, reads, res_* tables
  wandb_source.py      read-only W&B fetch behind a small client Protocol; bounded concurrency, retries, resume
  state_source.py      loads copied results.jsonl / scheduler.json / sweep_meta.json / report.json
  inference.py         permutation test, probability of improvement, BH, Spearman, hierarchical bootstrap
  analysis.py          arm_rounds, per-group leaderboards + verdicts, Q2-Q9 tables, report cross-check
  glossary.toml        plain-language entries for every task, method, score, setting, metric
  glossary.py          load + validate the glossary
  dashboard/datasets.py res_* tables + glossary -> dataset JSON files {rows, meta} + the store batch
  dashboard/index.html the page (Data-type rules: one writer, marks, drawings)
  dashboard/app.js     drawings, calcs; pure helpers exported for node tests
  report_tables.py     markdown tables; fill <!-- table:NAME --> markers
  cli.py               sweep-results ingest | analyse | dashboard | report-tables
tests/results/         one test file per module; fixtures/ holds small hand-made payloads
tests/results/js/app.test.mjs   node --test for app.js helpers
```

`pyproject.toml` gains `sweep-results = "resetsweep.results.cli:main"`. `.gitignore` gains `results/`.

---

### Task 1: Run records and classification rules

**Files:**
- Create: `src/resetsweep/results/__init__.py`, `src/resetsweep/results/records.py`
- Test: `tests/results/test_records.py`, `tests/results/fixtures/payloads.py`

**Interfaces:**
- Consumes:
  - `resetsweep.train.RunSpec.arm_id` (the hash algorithm: `json.dumps(fields, sort_keys=True, separators=(",", ":"))`, sha256, first 16 hex, over every RunSpec field except `seed` and `device`, with `ppo` as a dict);
  - `resetsweep.train.auc(steps, success, *, step_budget)`;
  - `resetsweep.sweep.arms.Arm`.
- Produces:
  - `class UnknownRunKind(ValueError)`.
  - `RunKind = Literal["sweep", "tuning", "sweep_summary"]`.
  - The record dataclass:
    ```python
    @dataclass(frozen=True)
    class RunRecord:
        wandb_id: str; name: str; state: str; created_at: str; kind: RunKind
        task: str | None; task_kw: str; method: str | None; method_kw: str; score: str | None; score_kw: str  # *_kw: canonical JSON (sorted keys, "{}" when empty)
        group_label: str | None; config_label: str | None; arm_label: str | None
        arm_id: str | None; seed: int | None; base_seed: int | None; attempt: int | None
        step_budget: int | None; round: int | None
        status: Literal["ok", "not_ok", "running"]; status_source: Literal["inferred", "state"]
        auc: float | None; final_success: float | None; reached_reward: float | None
        steps_to_first_reward: float | None; ever_succeeded_share: float | None
        env_steps_total: float | None; env_steps_train: float | None; env_steps_walk: float | None
        env_steps_screen: float | None; env_steps_scout: float | None
        wall_s: float | None; steps_per_s: float | None
        arm_id_verified: bool | None; auc_verified: bool | None
        config_json: str; summary_json: str
    ```
  - `@dataclass(frozen=True) class CurvePoint: wandb_id: str; env_steps: int; success: float; ret: float | None; reached: float | None`.
  - `parse_run(payload: Mapping[str, Any], *, ladder: tuple[int, int, int] | None) -> RunRecord`. The payload keys are `id`, `name`, `state`, `job_type`, `created_at`, `config`, `summary`, and optionally `history`.
  - `parse_curve(payload) -> list[CurvePoint]`.
  - `infer_ladder(sweep_budgets: Iterable[int]) -> tuple[int, int, int]`.
  - `run_kind(config, job_type) -> RunKind`.
  - `labels(config) -> tuple[str, str, str]`, returning (group_label, config_label, arm_label).

- [ ] **Step 1: Write fixtures and failing tests.** `fixtures/payloads.py` builds payload dicts in the export's shape: one sweep run per round, one tuning run (`eval_every_steps == step_budget == 983040`, task `arm_dense`), the sweep-level run (`job_type="sweep"`), a retry (seed 1001), a run without `auc` and state `finished`, and a run with state `running`. Each sweep fixture's `arm_id` is computed with the real `RunSpec` (build a `RunSpec`, call `.config()`), so the hash check is real. Tests:
  ```python
  def test_infer_ladder_from_this_sweeps_budgets():
      assert infer_ladder([8071729, 24215187, 72645561, 8071729]) == (8071729, 24215187, 72645561)
  def test_infer_ladder_rejects_budgets_not_three_apart():
      with pytest.raises(ValueError): infer_ladder([8071729, 24215188])
  def test_tuning_run_is_detected_by_eval_schedule():
      assert run_kind({"eval_every_steps": 983040, "step_budget": 983040}, None) == "tuning"
  def test_sweep_run_needs_twenty_evals():
      assert run_kind({"eval_every_steps": 403586, "step_budget": 8071720}, None) == "sweep"
      with pytest.raises(UnknownRunKind): run_kind({"eval_every_steps": 7, "step_budget": 100}, None)
  def test_sweep_summary_run_by_job_type():
      assert run_kind({"sweep_id": "x"}, "sweep") == "sweep_summary"
  def test_round_from_budget():
      assert parse_run(final_round_payload(), ladder=LADDER).round == 2
  def test_retry_seed_splits_into_base_and_attempt():
      r = parse_run(retry_payload(seed=1001), ladder=LADDER); assert (r.base_seed, r.attempt) == (1, 1)
  def test_missing_auc_is_not_ok_inferred():
      r = parse_run(no_auc_payload(), ladder=LADDER); assert (r.status, r.status_source, r.auc) == ("not_ok", "inferred", None)
  def test_running_run_is_running_not_not_ok():
      assert parse_run(running_payload(), ladder=LADDER).status == "running"
  def test_arm_id_is_recomputed_from_config():
      assert parse_run(rung0_payload(), ladder=LADDER).arm_id_verified is True
      assert parse_run(tampered_lr_payload(), ladder=LADDER).arm_id_verified is False
  def test_labels_sort_settings_and_drop_task_for_config_label():
      g, c, a = labels({"task": "maze_trap", "task_kw": {"trap_scale": 2.0}, "method": "buffer_scored",
                        "method_kw": {"p_task": 0.5}, "score": "slope", "score_kw": {"form": "abs"}})
      assert (g, c, a) == ("maze_trap[trap_scale=2.0]", "buffer_scored[p_task=0.5]/slope[form=abs]",
                           "maze_trap[trap_scale=2.0]/buffer_scored[p_task=0.5]/slope[form=abs]")
  def test_curve_uses_step_and_recomputes_auc():
      p = rung0_payload_with_history()          # 21 eval rows interleaved with train rows, summary auc from train.auc
      pts = parse_curve(p); assert len(pts) == 21 and pts[0].env_steps == 0
      assert parse_run(p, ladder=LADDER).auc_verified is True
  def test_curve_rejects_step_disagreeing_with_env_steps_total():
      with pytest.raises(ValueError): parse_curve(history_with_bad_step())
  ```
- [ ] **Step 2: Run the tests.** `uv run pytest tests/results/test_records.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement `records.py`.**
  - **Labels:** build an `Arm` with each kw as a key-sorted tuple. Nested dicts (`inner_kw` of `inverted`) become sorted tuples recursively. `config_label = arm.label().split("/", 1)[1]`, and `group_label` uses the same format as `report.group_label`.
  - **`arm_id_verified`:** recompute the hash from `config` minus `seed`, `device` and `arm_id`.
  - **Curve:** read the history rows where `eval/success` is not null. x = `row["step"]`. If `env_steps/total` is also present it must be equal, else raise `ValueError`.
  - **`auc_verified`:** `abs(train.auc(xs, ys, step_budget=...) - summary["auc"]) <= 1e-9`. It is `None` when there's no history or no `auc`.
  - Tuning and summary runs get `round=None`.
  - NaN strings in the summary (`"NaN"`) become `None`.
- [ ] **Step 4: Run the tests.** `uv run pytest tests/results/test_records.py -v`. Expected: PASS.
- [ ] **Step 5: Check against the real export.** Write a throwaway script in the scratchpad (not committed) that runs `parse_run` over `/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/sweep_data/runs.jsonl`. Expected:
  - 3,443 records;
  - kinds {sweep 3300, tuning 142, sweep_summary 1};
  - every sweep run `arm_id_verified is True`.

  If any hash fails, stop and report the field that differs. Don't loosen the check.
- [ ] **Step 6: Commit.** `feat(results): parse W&B runs into typed records with integrity checks`.

### Task 2: SQLite store

**Files:**
- Create: `src/resetsweep/results/store.py`
- Modify: `.gitignore` (add `results/`)
- Test: `tests/results/test_store.py`

**Interfaces:**
- Consumes: `RunRecord` and `CurvePoint` (Task 1).
- Produces:
  - `SCHEMA_VERSION = 1`.
  - `connect(path: Path) -> sqlite3.Connection`. It creates the schema, sets `PRAGMA foreign_keys=ON` and checks `user_version`. A different version raises `StoreError`.
  - `upsert_runs(conn, records: Sequence[RunRecord]) -> None`.
  - `replace_curve(conn, wandb_id: str, points: Sequence[CurvePoint]) -> None`.
  - `write_snapshot(conn, *, group: str, taken_at: str, sweep_finished: bool, statuses_authoritative: bool, code_commit: str, counts: Mapping[str, int]) -> None`.
  - `replace_progress(conn, rows: Sequence[Mapping[str, float]]) -> None`.
  - `finished_ids_with_curves(conn) -> set[str]`.
  - `write_result_table(conn, name: str, rows: Sequence[Mapping[str, Any]], *, description: str) -> None`: creates `res_<name>` and records it in `res_index(name, description, n_rows)`. The name must match `^[a-z0-9_]+$`, else `ValueError` (it's used in SQL).
  - `read_result_tables(conn) -> dict[str, list[dict[str, Any]]]`.
  - `apply_state_statuses(conn, statuses: Mapping[tuple[str, int], tuple[str, str | None]]) -> int`: (arm_id, seed) → (status, error). It sets `status_source='state'` and returns the number of rows changed.
  - `read_runs(conn, *, kind: str = "sweep") -> list[RunRecord]`.
- **Tables:**
  - `runs` (PK `wandb_id`; columns = the RunRecord fields + `error`);
  - `curve_points` (PK `wandb_id, env_steps`, FK runs);
  - `snapshot` (one row);
  - `sweep_progress`;
  - `state_arms` (written by Task 4);
  - `res_index`.

- [ ] **Step 1: Write the failing tests.**
  ```python
  def test_upsert_is_idempotent(tmp_path):
      c = connect(tmp_path / "s.sqlite"); upsert_runs(c, [REC]); upsert_runs(c, [REC])
      assert c.execute("select count(*) from runs").fetchone()[0] == 1
  def test_upsert_updates_a_run_that_finished_since_last_ingest(tmp_path): ...  # running -> ok, auc set
  def test_replace_curve_replaces_not_appends(tmp_path): ...                   # 21 then 21 points -> 21 rows
  def test_schema_version_mismatch_raises(tmp_path): ...                       # set user_version=99 -> StoreError
  def test_result_table_name_must_be_safe(tmp_path):
      with pytest.raises(ValueError): write_result_table(connect(tmp_path / "s.sqlite"), "x; drop table runs", [], description="")
  def test_result_tables_round_trip_with_nulls_and_floats(tmp_path): ...
  def test_state_statuses_override_inferred(tmp_path): ...                     # not_ok/inferred -> failed/state, error kept
  def test_finished_ids_with_curves_excludes_running_and_curveless(tmp_path): ...
  ```
- [ ] **Step 2: Run them.** `uv run pytest tests/results/test_store.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `store.py`.** Use parameterised SQL everywhere. Column types for `res_*` come from the first non-null value of each key (INTEGER/REAL/TEXT). Lists and dicts are stored as JSON TEXT, and their columns are recorded in `res_index.json_columns`.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** `feat(results): SQLite store for runs, curves and result tables`.

### Task 3: W&B ingest (source A)

**Files:**
- Create: `src/resetsweep/results/wandb_source.py`
- Test: `tests/results/test_wandb_source.py`

**Interfaces:**
- Consumes: Tasks 1–2; `load_secrets`.
- Produces:
  - The client Protocol:
    ```python
    class RunsClient(Protocol):
        def list_runs(self, project: str, group: str) -> Iterable[Mapping[str, Any]]: ...  # payload dicts without history
        def history(self, project: str, wandb_id: str) -> list[dict[str, Any]]: ...
    ```
  - `WandbClient(api_key: str, *, base_url: str, timeout_s: float = 120.0)` implements it with `wandb.Api(api_key=..., overrides={"base_url": base_url}, timeout=timeout_s)`. `list_runs` uses `api.runs(project, filters={"group": group}, per_page=500)`, and `history` uses `run.scan_history()`.
  - `ingest(conn, client: RunsClient, *, project: str, group: str, now: Callable[[], str], workers: int = 8, retries: int = 4, backoff_s: float = 2.0, sleep: Callable[[float], None] = time.sleep) -> IngestSummary`.
  - `@dataclass(frozen=True) class IngestSummary: listed: int; fetched_history: int; skipped: int; by_kind: Mapping[str, int]`.
- **Behaviour:**
  1. List all runs and parse them with the ladder inferred from the sweep budgets.
  2. Upsert every record.
  3. Fetch history only for runs not in `finished_ids_with_curves(conn)` (resume), using a `ThreadPoolExecutor(max_workers=workers)`. Write the curves on the main thread, because SQLite connections aren't shared across threads.
  4. Store the sweep-level run's history in `sweep_progress`.
  5. Write the snapshot: `sweep_finished = (sweep-level run state != "running")`, `statuses_authoritative=False` unless Task 4 has run, and `code_commit="827bf3e79a45faae0716135d93482f817b963e83"` until `sweep_meta.json` says otherwise.

  Retries apply only to `wandb.errors.CommError`, `requests.exceptions.RequestException` and `TimeoutError`: up to `retries`, with delay `backoff_s * 2**attempt * (0.5 + random())` seeded per run id. Anything else propagates. The key never appears in an exception message or a log line.

- [ ] **Step 1: Write the failing tests** with a `FakeClient` serving fixture payloads.
  ```python
  def test_ingest_stores_every_listed_run_and_curve(tmp_path): ...            # counts match by kind
  def test_rerun_fetches_history_only_for_new_or_unfinished(tmp_path): ...    # second ingest: fetched_history == 1 (the running run)
  def test_running_run_refetched_and_updated_when_it_finishes(tmp_path): ...  # Review Focus 1
  def test_transient_error_is_retried_then_succeeds(tmp_path): ...            # FakeClient raises TimeoutError twice; sleep recorded twice
  def test_persistent_error_fails_without_partial_duplicates(tmp_path): ...   # Review Focus 2: raises; rerun after fix completes; no dup rows
  def test_non_transient_error_is_not_retried(tmp_path): ...                  # KeyError propagates, 0 sleeps
  def test_snapshot_marks_provisional_while_sweep_run_is_running(tmp_path): ...
  def test_api_key_never_in_error_text(tmp_path): ...                         # WandbClient("SECRET-KEY-123", ...) with a failing fake api: "SECRET-KEY-123" not in str(exc) or caplog
  ```
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Only `WandbClient` imports wandb, and it is excluded from unit tests by injection. Add one test marked `@pytest.mark.network`, skipped unless `RESETSWEEP_NETWORK_TESTS=1`, that lists one page of the real group. Register the `network` marker in `pyproject.toml`.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** `feat(results): resumable read-only W&B ingest`.

### Task 4: Sweep state files (source B)

**Files:**
- Create: `src/resetsweep/results/state_source.py`
- Test: `tests/results/test_state_source.py`

**Interfaces:**
- Consumes:
  - the sweep's own codecs: `resetsweep.sweep.scheduler.Scheduler.load` (or `_arm_from_json`, with the same pyright-ignore comment as `main._saved_arm_ids`);
  - the `results.jsonl` line format (`RunResult` fields plus `arm_id`; read `sweep/scheduler.py` and `train.RunResult`);
  - Task 2's `apply_state_statuses`.
- Produces:
  - `@dataclass(frozen=True) class SweepState: rung_budgets: tuple[int, ...]; arm_status: Mapping[str, tuple[str, int]]  # arm_id -> (status, rung); run_status: Mapping[tuple[str, int], tuple[str, str | None]]; code_commit: str | None; report: Mapping[str, Any] | None`.
  - `load_state(dir: Path) -> SweepState`. It reads `scheduler.json`, `results.jsonl`, `sweep_meta.json` and `report.json` (the last is optional).
  - `apply_state(conn, state: SweepState) -> None`. It writes `state_arms(arm_id, arm_label, status, rung)`, applies the run statuses and errors, sets `snapshot.statuses_authoritative = 1`, and sets `code_commit` from `sweep_meta.json`. It asserts `state.rung_budgets == infer_ladder(...)` from the database and raises `ValueError` on a mismatch.
- **Notes:**
  - A torn last line in `results.jsonl` is skipped with a warning, as `sweep-report` does. Any other malformed line raises.
  - A (arm_id, seed) in the state with no W&B run is counted and reported (killed before W&B init), never invented as a run.

- [ ] **Step 1: Write the failing tests.** The fixture state dir is built with the real `Scheduler` on a two-arm toy configuration, if that's practical; read `tests/sweep/test_scheduler.py` for how that suite builds one. Otherwise use hand-written JSON copied from the codec. Tests:
  - `test_load_state_reads_statuses_and_errors`
  - `test_torn_last_line_skipped_other_bad_line_raises`
  - `test_apply_state_overrides_inferred_status_and_sets_authoritative`
  - `test_rung_budget_mismatch_raises`
  - `test_state_run_without_wandb_run_is_reported_not_invented`
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** `feat(results): load the sweep's own state files as the status authority`.

### Task 5: Inference helpers

**Files:**
- Create: `src/resetsweep/results/inference.py`
- Test: `tests/results/test_inference.py`

**Interfaces:**
- Consumes: `resetsweep.sweep.stats.iqm`, `stats.normalise`.
- Produces:
  - `permutation_p(a: Sequence[float], b: Sequence[float]) -> float`: exact two-sided p on |mean(a) − mean(b)|, over all C(n_a + n_b, n_a) splits. It raises `ValueError` if the split count is above 20,000 (it never is here: the largest case is 5 vs 5 = 252), or if a side is empty. p = (number of splits with |diff| ≥ observed − 1e-12) / total.
  - `prob_improvement(a, b) -> float`: P(a > b) + ½·P(a = b) over all pairs.
  - `bh_adjust(p: Sequence[float]) -> list[float]`: Benjamini–Hochberg adjusted p-values (monotone step-up, capped at 1, in input order).
  - `spearman(x, y) -> float`: average ranks for ties. Raises `ValueError` if n < 3 or a side is constant.
  - `hierarchical_bootstrap_ci(groups: Mapping[str, GroupSample], *, stat: Callable[[np.ndarray], float] = iqm, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]`, where `@dataclass(frozen=True) class GroupSample: arm: Sequence[float]; uniform: Sequence[float]; best: Sequence[float]`. Each resample:
    1. resamples seeds within arm, uniform and best;
    2. normalises IQM(arm) between IQM(uniform) and IQM(best), skipping groups where they're equal in that resample, and counting the skips;
    3. resamples groups with replacement;
    4. applies `stat`.

    It returns the percentile CI. It raises if more than half of all group-resamples were skipped (the CI would be meaningless).
  - `diff_of_means_ci(a, b, *, n_boot=2000, seed=0, alpha=0.05) -> tuple[float, float]`: independent resampling.

- [ ] **Step 0: Add SciPy as a dev-only test oracle** (user-approved 2026-11-27).
  1. Run `uv add --dev "scipy==<latest on PyPI that resolves with the locked numpy>"`. Confirm the name and version on pypi.org/project/scipy first.
  2. Check `git diff uv.lock` changes nothing but the added scipy entries.
  3. Run the full existing suite, `uv run pytest -q`, and confirm the same pass count as before: 1419 passed, 115 skipped, 11 deselected on this Mac.

  SciPy is imported only in tests, never in `src/`.
- [ ] **Step 1: Write the failing tests**, with hand-computed values, plus SciPy cross-checks:
  - `permutation_p` against `scipy.stats.permutation_test(..., permutation_type="independent", alternative="two-sided", n_resamples=np.inf)` on the difference of means;
  - `spearman` against `scipy.stats.spearmanr`;
  - `bh_adjust` against `scipy.stats.false_discovery_control(p, method="bh")`.

  Each cross-check runs on 50 seeded random cases.
  ```python
  def test_permutation_complete_separation_5v5():
      assert permutation_p([1,1,1,1,1.0], [0,0,0,0,0.0]) == pytest.approx(2/252)
  def test_permutation_identical_samples_is_one():
      assert permutation_p([.2,.4], [.2,.4]) == 1.0
  def test_permutation_3v3_complete_separation():
      assert permutation_p([3,4,5.0], [0,1,2.0]) == pytest.approx(2/20)
  def test_prob_improvement_counts_ties_half():
      assert prob_improvement([1, 0], [0, 0]) == pytest.approx(0.75)
  def test_bh_matches_hand_computation():
      assert bh_adjust([0.01, 0.04, 0.03, 0.2]) == pytest.approx([0.04, 0.0533333, 0.0533333, 0.2], rel=1e-5)
  def test_spearman_perfect_and_tied():
      assert spearman([1,2,3], [10,20,30]) == 1.0
      assert spearman([1,2,3,4], [1,1,2,2]) == pytest.approx(0.8944272, rel=1e-6)
  def test_hierarchical_ci_is_deterministic_and_contains_point(): ...
  def test_hierarchical_ci_raises_when_anchors_degenerate(): ...   # uniform == best == all zeros
  @given(lists(floats(0,1), min_size=1, max_size=5), lists(floats(0,1), min_size=1, max_size=5))
  def test_permutation_p_in_unit_interval_and_symmetric(a, b): ...
  ```
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement** with `itertools.combinations` for the exact test and `numpy.random.default_rng(seed)` for the bootstraps.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** `feat(results): exact permutation test, BH, Spearman, hierarchical bootstrap`.

### Task 6: Core analysis — arm rounds, leaderboards, verdicts, cross-check

**Files:**
- Create: `src/resetsweep/results/analysis.py`
- Test: `tests/results/test_analysis_core.py`

**Interfaces:**
- Consumes: Tasks 2 and 5; `stats.iqm`, `stats.bootstrap_ci`, `stats.normalise`; `scheduler.ANCHOR_METHOD` (`"uniform"`).
- Produces (each returns `list[dict]`; the `analyse` function in Task 7 writes them):
  - `arm_rounds(runs: Sequence[RunRecord], arm_status: Mapping[str, tuple[str, int]] | None) -> list[dict]`. One row per (arm_label, round), with these fields:
    - group, config, method, score, method_kw, score_kw, round;
    - seeds_total, seeds_ok, aucs_ok (list, in seed order), finals_ok;
    - iqm_auc, ci_low, ci_high (only when seeds_ok ≥ 2);
    - iqm_final_success, reached_share, zero_final_share, max_round_reached;
    - status (from the state when present, else `"inferred:" + ("advanced" if max_round_reached > round else "ended_here")`);
    - wandb_ids (list).
  - `leaderboards(arm_rounds_rows, *, round: int, statuses_authoritative: bool) -> list[dict]`. One row per (group, arm) at `round`.
    - **Membership:** an arm with ≥ 1 ok seed at the round, plus a live status (`active`/`promoted`/`final`) when the statuses are authoritative.
    - **Common seeds:** k = the fewest ok seeds among the members, per group. Uses the first k ok seeds, base seeds before retries.
    - **Fields:** iqm_k, ci (k ≥ 2), normalised (uniform = 0, best = 1), raw_diff_vs_uniform, p_perm, p_bh (BH within the group's family), prob_improvement, verdict, evidence (`claim`/`suggestive`/`descriptive` by round), k, and group_flags (`anchorless`, `unscaled`, `insufficient_seeds`).
    - **Verdict rules:**
      - `1 seed — no verdict` if k = 1;
      - `no signal` if every value on both sides is 0;
      - `better`/`worse` if p_bh ≤ 0.10, by the sign of the difference;
      - otherwise `no clear difference`.
      - Rounds 0 and 1 get verdicts only for k ≥ 3 and are labelled `suggestive`.
  - `cross_check(leaderboard_rows, report: Mapping[str, Any]) -> list[str]`. Returns the mismatches against the sweep's `report.json` groups: arm set, order, iqm_auc and normalised, to 1e-12. An empty list = match.

- [ ] **Step 1: Write the failing tests** on small hand-built record sets.
  ```python
  def test_rounds_never_mix(): ...                         # same arm at r0 and r1 -> two rows, each from its own runs only
  def test_first_k_ok_prefers_base_seeds_over_retries(): ...   # Review Focus 4: seeds [0 ok, 1 not_ok, 2 ok, 1001 ok], k=2 -> uses seeds 0 and 2; seeds_total == 4
  def test_not_ok_seed_counted_in_total(): ...
  def test_normalised_uniform_zero_best_one(): ...
  def test_group_without_uniform_is_anchorless_no_normalised(): ...   # Review Focus 3
  def test_group_where_best_equals_uniform_is_unscaled_no_nan(): ...  # Review Focus 3
  def test_k_one_gives_no_verdict_and_no_ci(): ...                    # Review Focus 5
  def test_complete_separation_5v5_single_arm_family_is_better(): ... # p = 2/252, BH over 1 -> better
  def test_bh_family_is_per_group(): ...                              # p-values in group A unaffected by group B arms
  def test_all_zero_both_sides_is_no_signal(): ...
  def test_pruned_arm_excluded_when_statuses_authoritative(): ...
  def test_cross_check_reports_order_mismatch(): ...
  def test_worked_example_numbers(): ...   # one group, 3 arms x 5 seeds, every number (iqm, normalised, p, p_bh, P(imp)) hand-computed in the test docstring; the report's worked example cites this test
  ```

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Membership, k and normalisation follow `sweep/report.py` `build_report` and `_normalise_group` line by line. Read them first, and treat them as the reference.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** `feat(results): per-round arm table, leaderboards with verdicts, report cross-check`.

### Task 7: Question tables (Q2–Q9) and the `analyse` entry

**Files:**
- Modify: `src/resetsweep/results/analysis.py`
- Test: `tests/results/test_analysis_questions.py`

**Interfaces:**
- Consumes: Task 6 rows; Task 5 helpers; `resetsweep.sweep.arms.DENSE_TASKS`.
- Produces: each of these returns `list[dict]`.
  - `overall(leaderboard_final, arm_rounds_rows)`, Q2. Per config:
    - counts of better / no clear difference / worse / no signal / 1-seed across groups;
    - pruned_at_round_0/1 (from `max_round_reached` and status);
    - n_groups_final;
    - iqm_normalised over scaled groups, and `hierarchical_bootstrap_ci` when n_groups_final ≥ 2.
  - `method_effect(...)`, Q3: per (group, method), best and median normalised at the final round, n configs, and the furthest-round histogram.
  - `score_effect(...)`, Q3: per (group, method ∈ {buffer_scored, walk, genetic, ball}, score), best normalised at the final round, plus the round reached.
  - `contrasts(arm_rounds_rows, *, family: Literal["score_vs_random", "score_vs_inverted", "p_task", "method_setting"]) -> list[dict]`, Q4/Q5.
    - **Pairs:** arms equal in every field except the contrasted one. `score_vs_random` pairs a real score with `random` under the same group, method and method_kw. `score_vs_inverted` pairs x with `inverted[inner=x,...]`. `p_task` compares each value with p_task = 0.5. `method_setting` covers one non-`p_task` method_kw key at a time, against the value used at round 0.
    - **Testing:** at the highest round where both arms have ≥ 3 ok seeds, on the first common-k ok seeds: p_perm, BH within the family, prob_improvement and verdict. Otherwise `not tested`, with both arms' descriptive IQMs.
  - `task_variants(...)`, Q5: the same config across task variants, with normalised scores side by side. Descriptive.
  - `diagnostics(arm_rounds_rows, runs)`, Q6:
    - `maze_trap` against `maze_trap_twin` per config and round: IQM AUC on each and the difference;
    - IQMs of `ic/never_succeeded_share`, `ic/sampling_entropy` and `ic/worst_group_success` from summary_json for `maze_trap`, `maze_trap_twin`, `maze_infeasible` and `maze_coinflip`.
  - `dense_check(leaderboard_final)`, Q7: per dense group and finalist, `diff_of_means_ci` against uniform. The verdict is `doesn't hurt` if ci_low ≥ −0.05, `hurts` if ci_high < −0.05, else `inconclusive`. With k < 3 it is `not tested`.
  - `pruning_audit(arm_rounds_rows)`, Q8, per group:
    - Spearman for r0→r1, r0→r2 and r1→r2 over arms present in both, with n (when n < 3 or a side is constant: null with a reason);
    - whether the r0 leader equals the final leader;
    - uniform's seed SD at the final round.
  - `cost(runs, snapshot, progress)`, Q9:
    - per method and per score: worker-seconds sum, worker-time share, attributed USD = share × (final `spent_usd` − `calibration_usd`), labelled "approximate (by worker time)";
    - env-step split sums and median steps/s;
    - not-ok runs by status and error (when available).
  - `funnel(arm_rounds_rows)`: per group, the number of arms with ≥ 1 run at rounds 0, 1 and 2, and the arms added by expansion at rounds 1 and 2 (arms with no round-0 row).
  - `metric_agreement(leaderboard_final)`: per scaled group with ≥ 3 arms, Spearman between the arms' iqm AUC and their iqm final success. It also gives the top arm by each, and `disagree = top arms differ`. The page and the report flag groups with `disagree`.
  - `analyse(conn) -> list[str]`: writes every table above plus `arm_rounds` and `leaderboard_r0`/`r1`/`r2` with descriptions. If `report.json` exists in the state, it runs `cross_check` and writes `res_cross_check`. It returns the table names.

- [ ] **Step 1: Write the failing tests:** one behaviour test per function on hand-built rows. Include:
  - `test_contrast_pairs_only_differ_in_one_field`
  - `test_contrast_untested_below_three_common_seeds`
  - `test_inverted_pairs_by_inner_score_and_kw`
  - `test_dense_margin_boundaries` (ci_low exactly −0.05 → doesn't hurt)
  - `test_pruning_audit_constant_side_is_null_with_reason`
  - `test_cost_shares_sum_to_one`
  - `test_overall_excludes_anchorless_and_unscaled_groups`
  - `test_analyse_writes_every_table_and_index` (in-memory db built from fixtures)
  - `test_funnel_counts_expansion_arms_separately`
  - `test_metric_agreement_flags_different_top_arms`
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** `feat(results): question tables for overall, effects, controls, diagnostics, dense, pruning, cost`.

### Task 8: Glossary

**Files:**
- Create: `src/resetsweep/results/glossary.toml`, `src/resetsweep/results/glossary.py`
- Test: `tests/results/test_glossary.py`

**Interfaces:**
- Produces:
  - `load_glossary() -> Glossary`, a frozen dataclass of `entries: Mapping[str, Entry]` keyed `"task:maze_trap"`, `"method:walk"`, `"score:slope"`, `"setting:p_task"`, `"metric:auc"`, `"concept:reset_curriculum"`, ...
  - `Entry(kind, name, title, short, explain, tests_for: str | None, source: str | None)`.
  - `source` is a citation (arXiv id plus title) taken from `reset_curriculum_shortlist.md`. The writer opens each cited arXiv abstract page to confirm the id and title, or leaves `source` empty with a note in the task report. Never from memory.
- **Content rules:**
  - Plain language for someone who knows basic ML but not this project.
  - Each method entry says what the method does at an episode reset, in one or two sentences.
  - Each task entry says what the task is designed to expose.
  - Each metric entry gives the exact definition used (AUC: from `train.auc`).
  - Every entry is written from the code (`src/resetsweep/tasks|methods|scores`) and the shortlist, not invented.

- [ ] **Step 1: Write the failing tests.**
  ```python
  def test_every_registered_task_method_score_has_an_entry():
      # TASKS / METHODS / SCORES registries (resetsweep.registry) -> every name present
  def test_every_setting_key_in_the_database_has_an_entry(): ...   # keys of method_kw/score_kw/task_kw seen in the fixture export subset + registry defaults
  def test_entries_have_no_empty_explain_and_short_is_one_line(): ...
  def test_no_unknown_kinds(): ...
  ```
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Write `glossary.toml`** from the code and the shortlist, and implement the loader with `tomllib`. The implementer reads each method, score and task module before writing its entry.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit.** `feat(results): glossary of tasks, methods, scores, settings and metrics`.

### Task 9: Dashboard on the claude.ai Data type

The dashboard is a claude.ai Artifact of the **Data** type, already created as private: https://claude.ai/artifact/2SMhYeFGbpZuDkjcg4AhyB. That page type works like this:
- The page lives in the artifact's store as `files/<name>` documents of at most 256 KB each: `index.html` plus scripts it names.
- Every number on the page comes from a **dataset**, here an uploaded JSON file `{rows, meta}`.
- The type provides `d3` v7 and a `dash` API, shows each figure's source to readers, and runs the page inside `<div id="dash-root">`.

The type's rules are in `<sdd workspace>/data-type-ref/artifact-type/reference/` (`design-defaults.md`, `one-writer.md`, `features.md`, `sources.md`, `looks.md`). The SKILL text is in `<sdd workspace>/data-type-ref/SKILL.md`. Read all of them before writing the page. They bind this task.

This task builds the dataset files and the page files, and tests them locally. The controller uploads and writes them to the artifact in O1. The implementer never calls Artifact tools.

**Files:**
- Create: `src/resetsweep/results/dashboard/__init__.py`, `datasets.py`, `index.html`, `app.js`
- Test: `tests/results/test_dashboard.py`, `tests/results/js/app.test.mjs` (with a stub `dash` and `d3` loaded from node_modules is not allowed, so the tests cover pure helpers only)

**Interfaces:**
- Consumes: `read_result_tables`, the `snapshot` row, `read_runs`, curve points, and `load_glossary`.
- Produces:
  - `@dataclass(frozen=True) class DatasetFile: id: str; title: str; description: str; path: Path; n_rows: int`.
  - `export_datasets(conn, out_dir: Path) -> list[DatasetFile]`. It writes one JSON file per dataset, `{"rows": [...], "meta": [...]}`. Rows are flat objects, lists are JSON text, and NaN/inf become null. The `meta` entries are:
    - `{label: "Made by", value: "uv run sweep-results analyse (resetsweep.results.analysis.<fn>)"}`;
    - `{label: "Code", value: inspect.getsource(<fn>), type: "code", lang: "python"}`;
    - `{label: "Snapshot", value: <taken_at>}`, `{label: "Commit", value: <code_commit>}`, `{label: "Statuses", value: "authoritative (sweep state files)" | "inferred from W&B (provisional)"}`.

    Dataset ids are `snapshot`, `runs`, `arm_rounds`, `leaderboard_r0`, `leaderboard_r1`, `leaderboard_r2`, `overall`, `method_effect`, `score_effect`, `contrasts`, `task_variants`, `diagnostics`, `dense_check`, `pruning_audit`, `funnel`, `metric_agreement`, `cost`, `curves` and `glossary`. Each file is at most 15 MB. `curves` holds the per (arm, round) IQM success per checkpoint plus a bootstrap band (seed 0), computed in Python, not per run.
  - `store_batch(datasets: Sequence[DatasetFile], asset_urls: Mapping[str, str], *, updated_at: str) -> list[dict]`: the `write_db` batch operations.
    - `dash/meta` `{title: "Reset-curriculum sweep results"}`;
    - `datasets/<id>` `{title, description, source: {kind: "file", url, name, format: "json"}, updated: {at, by: "sweep-results"}, fixed: true}`;
    - `files/index.html` and `files/app.js` with `{text}`.

    It raises if a file document is over 256 KB or an asset URL is missing.
- **The page** (`index.html` opens with `<meta name="dash-one-writer">` then `<meta name="dash-form" content="freeform">`):
  - Sections as in spec §5.3, items 1–7. They are `<section>`s with ids `overview`, `task`, `matrix`, `questions`, `explorer`, `cost` and `glossary`. All but the open one are `hidden`, and they are switched by a tab row and `dash.setLink`.
  - Text known at write time is in the HTML. Every value is in a `data-draw` element with `data-source`/`data-field`/`data-where` marks, and tables are marked once (`data-row-key`).
  - Selectors are `<select class="dash-select">` drawings, and filters use `dash.params` (no query blanks; every dataset is a file).
  - **Explorer:** aggregates over `arm_rounds` must be a `dash.calc` (id `explorer_groups`, named parameters, reading `dash.params()` for the group-by keys and the required round). It computes n arms, the IQM and median of the normalised score, and verdict counts. No CIs, and one line says why.
  - **Provisional banner:** shown from `snapshot.statuses_authoritative` and `sweep_finished`. It is HTML text whose visibility a drawing toggles.
  - **Charts:** forest plot (IQM AUC, CI and every seed as a dot), heatmap (method × score), learning curves (lines point to point, with a band), funnel and bars.
  - **Chart and text rules:**
    - Charts use only tokens from design-defaults.md (`dash.colors`, `--cds-chart-*`, `--color-*`), with `role="img"` and an `aria-label` on each `svg`, a tooltip kept inside the chart's drawing, margins from measured label widths, and sizes from `clientWidth`.
    - Verdicts carry a text label, never colour alone.
    - Data is shown with `textContent`/`.text()` only, never `innerHTML`/`.html()`.
    - There are no `on…=` attributes and no `type="module"`.
  - **Glossary section:** from the `glossary` dataset. Each method, score and task name elsewhere on the page links to its entry (`#glossary` plus `dash.setLink`).
  - **Print layout:** every section on its own page, per design-defaults "Printing".
- **Before writing the page,** the implementer also loads the `dataviz` skill for colour and chart-form choices. Where dataviz and the type's design-defaults disagree, the type's tokens win, because the page must follow the reader's theme through them.

- [ ] **Step 1: Write the failing tests.**
  ```python
  def test_datasets_written_with_meta_and_no_nan(tmp_path): ...       # every id above present; json.loads with parse_constant raising on NaN
  def test_dataset_meta_carries_function_source(tmp_path): ...        # "Code" meta value contains "def leaderboards"
  def test_each_dataset_under_15mb_on_scaled_fixture(tmp_path): ...   # fixture db scaled to 3,500 runs x 21 points
  def test_store_batch_rejects_file_over_256kb(tmp_path): ...
  def test_store_batch_needs_every_asset_url(tmp_path): ...
  def test_page_meta_lines_first(): ...                                # index.html starts with the two meta lines
  def test_page_marks_name_only_known_datasets(): ...                  # every data-source token in index.html is a dataset id or a calc id declared in app.js
  def test_every_data_draw_has_a_dash_draw(): ...                      # names in data-draw="..." == names in dash.draw('...') in app.js
  def test_page_has_no_forbidden_constructs(): ...                     # no 'type="module"', no ' on[a-z]+=' attributes, no 'innerHTML', no '.html(' in app.js/index.html
  def test_provisional_banner_text_present(): ...                      # Review Focus 5: banner element with its text in index.html
  def test_every_section_id_present(): ...
  ```
  `app.test.mjs`, run with `node --test tests/results/js/`:
  - `iqm` matches values pinned from Python `stats.iqm` for 5 fixed inputs.
  - `groupArms(rows, keys, round)` partitions without loss, and throws without a round.
  - `verdictText` maps every verdict string.
  - `fmtAuc` and `fmtPct` format as specified in the code's docstring.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** `app.js` exposes its pure helpers on `globalThis.ResetSweepHelpers`, so node can load the file with a stub `dash`/`d3` and test them. Drawing code is not unit-tested.
- [ ] **Step 4: Run them.** Expected: PASS. Run the full gate. Then build the dataset files from the real snapshot database with a temporary script, and record each file's size and row count in the report. The visual check happens in O1, on the live artifact.
- [ ] **Step 5: Commit.** `feat(results): dashboard datasets and page for the claude.ai Data type`.

### Task 10: CLI and report tables

**Files:**
- Create: `src/resetsweep/results/cli.py`, `src/resetsweep/results/report_tables.py`
- Modify: `pyproject.toml` (script `sweep-results`, marker `network`), `README.md` (a "Results" section with the commands)
- Test: `tests/results/test_cli.py`, `tests/results/test_report_tables.py`

**Interfaces:**
- Produces:
  - `main(argv: list[str] | None = None) -> int`. The default db is `results/sweep-20261126-044842.sqlite`, and the default group is `sweep-20261126-044842`. Subcommands:
    - `ingest [--db PATH] [--group G] [--state-dir DIR]`: W&B, then the state if given;
    - `analyse [--db]`;
    - `dashboard [--db] [--out results/datasets/]`, which writes the dataset files and `store_batch.json` (with asset URLs left as placeholders the controller fills);
    - `report-tables [--db] --report docs/results/<file>.md`.
  - `table_markdown(rows, columns: Sequence[tuple[str, str]], *, fmt: Mapping[str, str]) -> str`.
  - `fill_markers(text: str, tables: Mapping[str, str]) -> str`. It replaces the content between `<!-- table:NAME -->` and `<!-- /table -->`. An unknown NAME or an unclosed marker raises `ValueError`. It is idempotent.
  - `REPORT_TABLES: Mapping[str, Callable[[dict[str, list[dict]]], str]]`: the named tables the report uses (per-task headline, overall, controls, dense, pruning, cost). Each is a function from result tables to markdown.

- [ ] **Step 1: Write the failing tests.**
  - `test_fill_markers_idempotent`
  - `test_unknown_marker_raises`
  - `test_unclosed_marker_raises`
  - `test_table_markdown_formats_and_escapes_pipes`
  - `test_cli_ingest_uses_load_secrets_and_never_prints_key` (monkeypatched `load_secrets` returning a sentinel key, plus a fake client; the sentinel is in neither capsys nor caplog)
  - `test_cli_end_to_end_on_fixture` (ingest with the fake client, then analyse, dashboard and report-tables, all exiting 0; dataset files present)
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Use argparse and logging, with no prints of secrets.
- [ ] **Step 4: Run them.** Expected: PASS. Then run the full gate: `uv run pytest -q`, `uv run ruff check`, `uv run ruff format --check`, `uv run pyright` and `node --test tests/results/js/`. All must be clean.
- [ ] **Step 5: Commit.** `feat(results): sweep-results CLI and report table generation`.

---

## Operational steps (controller, not subagents; each needs the noted approval)

- [ ] **O1: Provisional snapshot.**
  1. Run `uv run sweep-results ingest`, then `analyse`, then `dashboard`.
  2. Record the IngestSummary and the verification counts (arm_id and AUC verified over all runs).
  3. Upload each dataset file as an asset to https://claude.ai/artifact/2SMhYeFGbpZuDkjcg4AhyB.
  4. Write `store_batch(...)` with ArtifactData `batch`.
  5. Read `data/users/me/check` and `runs` until the result is `passed`, fixing what they report.
  6. Give the user the link, plus the type's hand-over lines.
- [ ] **O2: Wait for the sweep to end.** Check the pod every ~6 h with `get-pod` and the W&B sweep-level run state. The pod deletes itself when it's done.
- [ ] **O3: Copy the state files** (user approved option A).
  1. Quote the hourly price, then create the cheapest pod that can mount volume `1cjnbszpdh` in EU-RO-1.
  2. Copy `/workspace/sweep/{results.jsonl,scheduler.json,sweep_meta.json,report.json,report.md}` locally to `results/state/`, by `runpodctl send/receive` if it's installed locally, else by chunked `exec-pod` with a sha256 check per file.
  3. Delete the pod and confirm the 404.
  4. Add the launch and its cost to the launcher ledger.
  5. Don't delete the volume. That's the user's call.
- [ ] **O4: Final analysis.**
  1. Run `ingest --state-dir results/state`, then `analyse`.
  2. `res_cross_check` must be empty. If it isn't, stop and debug; never adjust the analysis to force a match.
  3. Re-export the datasets and re-upload them. The banner then hides itself from the snapshot.
- [ ] **O5: Write the report** (Fable 5.2 writer subagent, then the controller edits).
  - The sections follow spec §5.4. Tables are inserted with `report-tables`. Every number in the prose cites a `res_*` table and its row. The worked example cites `test_worked_example_numbers`.
  - The background, tasks, methods and scores come from the glossary, expanded, not re-invented.
- [ ] **O6: Reviews** (spec §9).
  1. **Comprehension:** a fresh Fable 5.2 agent gets only the report and answers the questionnaire. Its answers are diffed against the ground truth, and the report fixed. At most 2 rounds.
  2. **Claim check:** a fresh Fable 5.2 agent with the database and the code checks every claim. Fix what it finds.
- [ ] **O7: Publish and land.**
  1. Publish the report as a private Artifact, linked from the dashboard.
  2. Commit the report.
  3. The whole-branch final review (SDD final-review reference).
  4. Push the branch and open a PR to main, after asking the user.
