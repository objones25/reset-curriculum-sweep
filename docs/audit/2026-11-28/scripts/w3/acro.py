from common import *
a = sw[sw.task == "acrobot_swingup_sparse"]
print(a.groupby(["round", "seed", "status"]).size().to_string())
print(a.groupby(["method", "status"]).size().unstack(fill_value=0).to_string())
rows = []
for r in a.itertuples():
    h = H.get(r.wandb_id)
    if h is None: rows.append(dict(status=r.status, n=0)); continue
    st = h["env_steps/total"]; pl = h.get("ppo/n_minibatches", np.array([]))
    rows.append(dict(status=r.status, method=r.method, n=len(st), last_frac=np.nanmax(st) / r.step_budget, round=r.round,
        ent_last=h["ppo/entropy"][~np.isnan(h["ppo/entropy"])][-1] if np.any(~np.isnan(h["ppo/entropy"])) else np.nan,
        vl_max=np.nanmax(h["ppo/value_loss"]) if np.any(~np.isnan(h["ppo/value_loss"])) else np.nan,
        ret_last=h["train/curriculum_return"][~np.isnan(h["train/curriculum_return"])][-1] if np.any(~np.isnan(h["train/curriculum_return"])) else np.nan))
t = pd.DataFrame(rows)
print(t.groupby("status").agg(n=("n", "size"), rows_med=("n", "median"), frac_med=("last_frac", "median"), frac_min=("last_frac", "min"), frac_max=("last_frac", "max"), ent=("ent_last", "median"), vlmax=("vl_max", "max")).to_string())
print(t[t.status != "ok"].last_frac.describe())
print(a[a.status != "ok"].error.iloc[0][:1500])
# acrobot ok runs: reached_reward and success over evals
d = pd.read_pickle(f"{A}/w3/eval1.pkl"); x = d[d.tg == "acrobot_swingup_sparse"]
print(x.groupby(["round", "method"]).agg(n=("w", "size"), r0=("r0", "mean"), max_reach=("max_reach", "max"), fin_reach=("fin_reach", "mean"), max_succ=("max_succ", "max")).round(4).to_string())
