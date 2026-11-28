from common import *
e = pd.read_pickle(f"{A}/w3/eval1.pkl")
rows = []
for r in ok.itertuples():
    h = H[r.wandb_id]
    fr = h["first_reward_step"]; ic = h["ic/success"]; nv = h["ic/never_succeeded_share"]; tr = h["train/curriculum_return"]
    ev = h["eval/success"]; em = ~np.isnan(ev)
    rows.append(dict(w=r.wandb_id, tg=r.tg, round=int(r.round), method=r.method, auc=r.auc, fin=r.final_success, train_reward=bool(np.any(np.isfinite(fr))),
        ic_max=np.nanmax(ic) if np.any(np.isfinite(ic)) else np.nan, ic_end=ic[np.isfinite(ic)][-1] if np.any(np.isfinite(ic)) else np.nan,
        never_end=nv[np.isfinite(nv)][-1] if np.any(np.isfinite(nv)) else np.nan, ever=r.ever_succeeded_share,
        max_succ=np.nanmax(ev), eval_ret_end=h["eval/return"][em][-1], train_ret_end=tr[np.isfinite(tr)][-1]))
t = pd.DataFrame(rows); t.to_pickle(f"{A}/w3/tasks1.pkl")
print("== per task group (all rounds): training ever saw reward>0; IC success; eval success")
print(t.groupby("tg").agg(n=("w", "size"), train_reward=("train_reward", "sum"), eval_any=("max_succ", lambda s: (s > 0).sum()), ic_max_max=("ic_max", "max"),
    ic_ge_half_eval0=("w", lambda s: int(((t.loc[s.index, "ic_end"] >= 0.5) & (t.loc[s.index, "max_succ"] == 0)).sum())),
    ic_ge_half_fin0=("w", lambda s: int(((t.loc[s.index, "ic_end"] >= 0.5) & (t.loc[s.index, "fin"] == 0)).sum()))).round(3).to_string())
print("\n== round 2 per task: plain PPO vs point vs best arm; informativeness")
r2 = ok[ok["round"] == 2]
out = []
for tg, g in r2.groupby("tg"):
    u = g[g.method == "uniform"]; p = g[g.method == "point"]
    a = g.groupby("arm_id").agg(ms=("ms", "first"), auc=("auc", "mean"), fin=("final_success", "mean"), n=("auc", "size"))
    b = a.loc[a.auc.idxmax()]
    out.append(dict(tg=tg, runs=len(g), arms=len(a), ppo_n=len(u), ppo_auc=u.auc.mean(), ppo_fin=u.final_success.mean(), ppo_fin_seeds=" ".join(f"{x:.2f}" for x in u.final_success), point_auc=p.auc.mean(),
        runs_auc_pos=int((g.auc > 0).sum()), arms_auc_pos=int((a.auc > 0).sum()), best=b.ms, best_auc=b.auc, best_fin=b.fin, best_n=int(b.n), runs_fin_ge_09=int((g.final_success >= 0.9).sum())))
print(pd.DataFrame(out).round(3).to_string())
print("\n== bimodality of final_success: among runs with any eval success, share with final in (0.1, 0.9); and share whose final < max - 0.2 (collapse)")
x = e[e.max_succ > 0]
print(x.groupby("tg").agg(n=("w", "size"), mid=("fin", lambda s: ((s > 0.1) & (s < 0.9)).mean()), collapse=("w", lambda s: float((x.loc[s.index, "fin"] < x.loc[s.index, "max_succ"] - 0.2).mean())), fin0_after_success=("w", lambda s: float(((x.loc[s.index, "fin"] == 0) & (x.loc[s.index, "max_succ"] >= 0.5)).mean()))).round(3).to_string())
print("\n== ever_succeeded_share (rung-0 4th key): NaN share by method; value by method on all-zero tasks, round 0")
print(ok.groupby("method").ever_succeeded_share.agg(lambda s: s.isna().mean()).round(2).to_dict())
z = ok[(ok["round"] == 0) & ok.tg.isin(["arm_sparse", "maze", "maze_infeasible", "maze_trap", "maze_trap_twin"])]
print(z.pivot_table(index="tg", columns="method", values="ever_succeeded_share", aggfunc="mean").round(3).to_string())
print("\n== dense sanity tasks: every plain-PPO run's eval curve (success | return) at the 21 evals")
for tg in ["pendulum_dense", "arm_dense", "pendulum_sparse", "claw"]:
    for r in ok[(ok.tg == tg) & (ok.method == "uniform") & (ok["round"] == 2)].itertuples():
        h = H[r.wandb_id]; em = ~np.isnan(h["eval/success"])
        print(tg, "seed", int(r.seed), "auc", round(r.auc, 3)); print("  succ", " ".join(f"{v:.2f}" for v in h["eval/success"][em])); print("  ret ", " ".join(f"{v:.0f}" for v in h["eval/return"][em])); print("  reach", " ".join(f"{v:.2f}" for v in h["eval/reached_reward"][em]))
print("\n== pendulum_dense round 2: eval return vs success at the end, by method (spinning check: high return, zero success)")
pdn = t[(t.tg == "pendulum_dense")]; print(pdn.groupby("method").agg(n=("w", "size"), auc=("auc", "mean"), fin=("fin", "mean"), fin0=("fin", lambda s: (s == 0).mean()), ret=("eval_ret_end", "mean"), ret_fin0=("eval_ret_end", lambda s: s[pdn.loc[s.index, "fin"] == 0].mean()), ret_fin1=("eval_ret_end", lambda s: s[pdn.loc[s.index, "fin"] > 0.9].mean())).round(2).to_string())
