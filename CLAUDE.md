# bucketing-sweep: notes for Claude

## The question this project answers

Can we pick reset states strategically to train a policy in **less wall-clock time (and money)
than plain PPO**? Methods such as genetic cost more time per env step, so fewer steps is not
enough. A run is *trained* once eval success holds at or above 0.95 to the end of the run.
AUC is supporting evidence; it counts steps, not seconds.

## Results pages and reports

Before any number, chart or table goes on a results page:

1. **Name the question it answers**, in one sentence a classmate would understand. If it answers
   nothing the reader will act on, leave it out. "Compare it yourself" is not analysis.
2. **Check it for confounds** and say what you checked:
   - group totals over groups of different size (number of arms per method, arms surviving to
     later rounds, runs per arm) — compare per run, like with like, never a share of a total;
   - selection between rounds (finalists were chosen on earlier rounds; methods with more arms
     have more chances at the top);
   - different budgets per round, shared-GPU timing noise, evaluation spacing;
   - "never trained within the budget" is a lower bound, not proof.
3. **Verify every claim against the data or the code** after every data refresh, including text
   you did not change. Hand-written prose quotes numbers through placeholders and pins its
   claims with checks (`dashboard/verdicts.toml`), so stale text fails the export.
4. **State confidence honestly**: 5 runs per arm; no formal tests; mark inferences as inferences.
5. Plain words, no filler; define a term before using it; tasks get as much text as they need
   (short where the answer is clear, a case study where it is strange).

## Data handling

- One database per sweep: `results/<group>.sqlite`. `sweep-results` refuses a `--state-dir`
  whose `sweep_id.txt` names another sweep, and skips the default `results/state` with a
  warning when it does; `results/state` holds the first (invalid) sweep.
- The first sweep (`sweep-20261126-044842`) is invalid; never mix it into results.
