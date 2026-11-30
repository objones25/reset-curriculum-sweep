from common import *
import json
c = sw.config_json.map(json.loads)
print("eval_n values:", c.map(lambda x: x["eval_n"]).value_counts().to_dict(), "| eval_seed:", c.map(lambda x: x["eval_seed"]).value_counts().to_dict())
print("eval_every / step_budget:", (sw.eval_every / sw.step_budget).round(4).value_counts().to_dict())
print("ppo configs:", c.map(lambda x: json.dumps({k: v for k, v in x["ppo"].items() if k != "lr"}, sort_keys=True)).nunique(), "distinct besides lr; rollout_len:", sw.rollout_len.value_counts().to_dict())
e = pd.read_pickle(f"{A}/w3/eval1.pkl").merge(ok[["wandb_id", "seed"]], left_on="w", right_on="wandb_id")
g = e.groupby(["tg", "seed"]).agg(n=("w", "size"), ret0_nunique=("ret0", "nunique"), r0_nunique=("r0", "nunique"), methods=("method", "nunique"))
print("step-0 eval return: (task, seed) cells:", len(g), "| cells with >1 run:", int((g.n > 1).sum()), "| cells where step-0 return differs between runs:", int((g.ret0_nunique > 1).sum()))
print(g[g.ret0_nunique > 1].to_string())
print("\nstep-0 reached_reward>0 by task and seed (runs):")
x = e[e.r0 > 0].groupby(["tg", "seed"]).agg(runs=("w", "size"), r0=("r0", "first"), s0=("s0", "first")); print(x.to_string())
print("\nall runs by task/seed for those tasks:"); print(e[e.tg.isin(["ramp_deceptive", "acrobot_swingup_sparse"])].groupby(["tg", "seed"]).agg(runs=("w", "size"), r0_pos=("r0", lambda s: (s > 0).sum())).to_string())
