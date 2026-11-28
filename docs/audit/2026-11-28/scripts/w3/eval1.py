from common import *
rows = []
for r in ok.itertuples():
    e = evalrows(r.wandb_id)
    st = e["env_steps/total"]; su = e["eval/success"]; rr = e["eval/reached_reward"]
    x = np.minimum(st, r.step_budget)
    auc = float(np.sum((x[1:] - x[:-1]) * (su[1:] + su[:-1]) / 2) / r.step_budget)
    nz = np.nonzero(rr > 0)[0]
    rows.append(dict(w=r.wandb_id, tg=r.tg, round=r.round, method=r.method, ms=r.ms, n_eval=len(st), first_step=st[0],
        last_step=st[-1], over=(st[-1] - r.step_budget) / r.step_budget, auc_re=auc, auc=r.auc,
        s0=su[0], r0=rr[0], ret0=e["eval/return"][0], first_reached=(st[nz[0]] if len(nz) else np.nan), stfr=r.steps_to_first_reward,
        reached=r.reached_reward, max_succ=su.max(), fin=su[-1], max_reach=rr.max(), fin_reach=rr[-1],
        n_gt_budget=int((st > r.step_budget).sum()), maxgap=np.max(np.diff(st)) / r.eval_every, budget=r.step_budget,
        last_train=H[r.wandb_id]["env_steps/train"][-1]))
d = pd.DataFrame(rows); d.to_pickle(f"{A}/w3/eval1.pkl")
print("AUC recompute max abs diff:", (d.auc_re - d.auc).abs().max())
print("first eval step != 0:", (d.first_step != 0).sum(), d[d.first_step != 0].groupby("method").first_step.agg(["count", "min", "max"]))
print("n_eval distribution:\n", d.n_eval.value_counts().sort_index())
print("n_eval by method (min/median):\n", d.groupby("method").n_eval.agg(["min", "median", "max", "count"]))
print("overshoot of final eval past budget (share of budget):\n", d.groupby("method").over.agg(["median", "max"]))
print("evals strictly past budget per run:", d.n_gt_budget.value_counts().to_dict())
print("max eval gap / eval_every:\n", d.groupby("method").maxgap.agg(["median", "max"]))
print("stfr mismatch vs first eval with reached>0:", ((d.first_reached.fillna(-1) != d.stfr.fillna(-1))).sum())
print("\n== step-0: runs with eval reached_reward>0 at step 0, and success>0 at step 0")
g = d.groupby("tg").agg(n=("w", "count"), r0_runs=("r0", lambda s: (s > 0).sum()), r0_mean=("r0", "mean"), r0_max=("r0", "max"),
    s0_runs=("s0", lambda s: (s > 0).sum()), s0_max=("s0", "max"), reached_runs=("reached", "sum"),
    stfr0=("stfr", lambda s: (s == 0).sum()), any_succ=("max_succ", lambda s: (s > 0).sum()), max_fin=("fin", "max"))
print(g)
print("\n== same, by round")
print(d.groupby(["tg", "round"]).agg(n=("w", "count"), r0_runs=("r0", lambda s: (s > 0).sum()), stfr0=("stfr", lambda s: (s == 0).sum()),
    reached=("reached", "sum"), any_succ=("max_succ", lambda s: (s > 0).sum()), auc_gt0=("auc", lambda s: (s > 0).sum()), auc_max=("auc", "max")))
print("distinct r0 values per task (is step-0 eval identical across runs?):")
print(d.groupby("tg").r0.agg(lambda s: sorted(set(np.round(s, 4)))[:8]))
print(d.groupby("tg").ret0.agg(["min", "max", "nunique"]))
