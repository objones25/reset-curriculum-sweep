from common import *
R0 = 8071729
rows = []
for r in ok.itertuples():
    h = H[r.wandb_id]; em = ~np.isnan(h["eval/success"]); s = h["eval/success"][em]; st = h["env_steps/total"][em]
    vl = h["ppo/value_loss"]; vl = vl[~np.isnan(vl)]
    f = np.nonzero(s > 0)[0]; f5 = np.nonzero(s >= 0.5)[0]
    rows.append(dict(tg=r.tg, round=int(r.round), method=r.method, first=st[f[0]] if len(f) else np.nan, first50=st[f5[0]] if len(f5) else np.nan,
        collapse=bool(len(f5) and s[-1] < s.max() - 0.2), any50=bool(len(f5)), blow=bool(vl.max() > 100 * max(np.median(vl), 1e-3) and vl.max() > 50), vmax=vl.max()))
t = pd.DataFrame(rows)
print("== env steps until the first eval with success>0 / >=0.5, rounds 1-2 (Round 0 budget = 8.07M steps; R0 evals every 0.40M)")
g = t[t["round"] > 0].groupby("tg").agg(n=("first", "size"), n_succ=("first", "count"), first_min=("first", "min"), first_med=("first", "median"), first50_min=("first50", "min"), first50_med=("first50", "median"),
    within_R0=("first", lambda s: int((s <= R0).sum())), within_R0_50=("first50", lambda s: int((s <= R0).sum())))
for c in ["first_min", "first_med", "first50_min", "first50_med"]: g[c] = (g[c] / 1e6).round(1)
print(g.to_string())
print("\n== pendulum tasks: collapse (reached >=0.5, final < max-0.2) vs value-loss blow-up")
p = t[t.tg.isin(["pendulum_dense", "pendulum_sparse"]) & t.any50]
print(pd.crosstab([p.tg, p.blow], p.collapse, margins=True).to_string())
print(p.groupby(["tg", "method"]).agg(n=("collapse", "size"), collapse=("collapse", "mean"), blow=("blow", "mean")).round(2).to_string())
# tuning runs
tu = runs[runs.kind == "tuning"].copy()
tu["final_ret"] = [H[w]["eval/return"][~np.isnan(H[w]["eval/return"])][-1] if w in H and np.any(~np.isnan(H[w]["eval/return"])) else np.nan for w in tu.wandb_id]
tu["final_succ"] = [H[w]["eval/success"][~np.isnan(H[w]["eval/success"])][-1] if w in H and np.any(~np.isnan(H[w]["eval/success"])) else np.nan for w in tu.wandb_id]
tu["n_eval"] = [int((~np.isnan(H[w]["eval/success"])).sum()) if w in H else 0 for w in tu.wandb_id]
tu["klrate"] = [np.nanmean(H[w]["ppo/kl_stopped"]) if w in H and "ppo/kl_stopped" in H[w] else np.nan for w in tu.wandb_id]
tu["nupd"] = [int((~np.isnan(H[w]["ppo/n_minibatches"])).sum()) if w in H and "ppo/n_minibatches" in H[w] else 0 for w in tu.wandb_id]
print("\n== the 142 tuning runs: by task, method, budget")
print(tu.groupby(["task", "method", "step_budget", "num_envs", "lr"], dropna=False).agg(n=("wandb_id", "size"), state_ok=("state", lambda s: (s == "finished").sum()), status_ok=("status", lambda s: (s == "ok").sum()), n_eval=("n_eval", "max"), upd=("nupd", "median"), ret=("final_ret", "mean"), succ=("final_succ", "mean"), kl=("klrate", "mean")).round(3).to_string())
print(tu.state.value_counts().to_dict(), tu.status.value_counts().to_dict())
