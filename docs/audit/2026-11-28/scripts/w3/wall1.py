from common import *
rows = []
for r in ok.itertuples():
    h = H[r.wandb_id]; m = ~np.isnan(h["ppo/n_minibatches"])
    st = h["env_steps/total"][m]; ws = h["perf/wall_s"][m]; sps = h["perf/steps_per_s"][m]; rt = h["_runtime"][m]
    dsteps = np.diff(np.concatenate([[0.0], st])); it_s = dsteps / sps          # per-iteration wall, as the code measures it
    dw = np.diff(ws)                                                            # row-to-row wall (includes eval + logging after previous row)
    is_eval = ~np.isnan(h["eval/success"][m])
    over = dw - it_s[1:]                                                        # non-iteration time between rows i-1 and i
    eval_s = over[is_eval[:-1]]                                                 # eval run right after row i-1 if that row was an eval row
    t_start = ws[0] - it_s[0]                                                   # wall when the first iteration began (build + step-0 eval)
    k = min(5, len(it_s) // 3)
    e = h["eval/success"]; em = ~np.isnan(e)
    ew = h["perf/wall_s"][em].copy(); ew[0] = 0.0                               # step-0 eval row has no perf/wall_s: place it at t=0
    rows.append(dict(w=r.wandb_id, tg=r.tg, round=r.round, method=r.method, score=r.score or "-", ms=r.ms, arm_id=r.arm_id, seed=r.seed, auc=r.auc, n_it=len(it_s),
        wall_last=ws[-1], wall_sum=r.wall_s, t_start=t_start, it_med=np.median(it_s[k:]), it1=it_s[0], it_sum=it_s.sum(),
        eval_med=np.median(eval_s) if len(eval_s) else np.nan, eval_sum=np.sum(eval_s), other=ws[-1] - t_start - it_s.sum() - np.sum(eval_s),
        runtime_last=rt[-1], rt_minus_wall=np.median(rt - ws), es=h["env_steps/total"][em], ew=ew, ey=e[em], budget=r.step_budget, t0=t_start))
d = pd.DataFrame(rows); d.to_pickle(f"{A}/w3/wall1.pkl")
print("check: summary wall_s - last perf/wall_s (= last eval + summary):", d.eval("wall_sum - wall_last").describe().round(2).to_dict())
print("check: _runtime - perf/wall_s median per run (W&B clock offset):", d.rt_minus_wall.describe().round(2).to_dict())
print("\n== wall decomposition for plain PPO (uniform), seconds: start (build + step-0 eval), sum of iterations, sum of 20 evals, other")
u = d[d.method == "uniform"]
t = u.groupby(["tg", "round"]).agg(n=("w", "size"), wall=("wall_last", "median"), start=("t_start", "median"), iters=("it_sum", "median"), it1=("it1", "median"), evals=("eval_sum", "median"), other=("other", "median"), it_med_ms=("it_med", lambda s: 1000 * s.median()), cv=("wall_last", lambda s: s.std() / s.mean() if len(s) > 1 else np.nan))
t["train_share"] = t.iters / t.wall; t["eval_share"] = t.evals / t.wall; t["start_share"] = t.start / t.wall
print(t.round(3).to_string())
