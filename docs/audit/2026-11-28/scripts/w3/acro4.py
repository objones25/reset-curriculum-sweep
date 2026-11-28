from common import *
from resetsweep.results.store import read_history_rows
tu = runs[(runs.kind == "tuning") & (runs.task == "acrobot_swingup_dense")]
for w in list(tu[tu.step_budget == 10000000].wandb_id) + list(tu[tu.step_budget != 10000000].wandb_id[:1]):
    rows = read_history_rows(conn, w); print(w, runs.set_index("wandb_id").lr[w], runs.set_index("wandb_id").num_envs[w], len(rows))
    for x in rows:
        print("  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items() if k in ("env_steps/total", "eval/return", "train/curriculum_return", "ppo/value_loss", "ppo/explained_var", "ppo/approx_kl", "ppo/n_minibatches", "ppo/entropy", "ppo/policy_loss", "perf/steps_per_s")})
print(tu.error.iloc[0][:400])
