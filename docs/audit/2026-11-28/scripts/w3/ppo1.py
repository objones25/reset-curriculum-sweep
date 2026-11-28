from common import *
rows = []
for r in ok.itertuples():
    h = H[r.wandb_id]; m = ~np.isnan(h["ppo/n_minibatches"])
    nm = h["ppo/n_minibatches"][m]; ks = h["ppo/kl_stopped"][m]; ent = h["ppo/entropy"][m]; ev = h["ppo/explained_var"][m]; vl = h["ppo/value_loss"][m]
    planned = 5 * (r.num_envs * r.rollout_len // 24576)
    n = len(nm); q = max(1, n // 4)
    rows.append(dict(w=r.wandb_id, tg=r.tg, round=r.round, method=r.method, ms=r.ms, seed=r.seed, auc=r.auc, fin=r.final_success,
        n_upd=n, planned=planned, opt_steps=nm.sum(), frac=nm.sum() / (planned * n), kl_rate=ks.mean(), kl_first=ks[:q].mean(), kl_last=ks[-q:].mean(),
        zero_upd=(nm == 0).mean(), nm_med=np.median(nm), ent0=ent[0], ent_end=np.nanmean(ent[-q:]), ent_min=np.nanmin(ent),
        ev_end=np.nanmean(ev[-q:]), ev_mid=np.nanmean(ev[q:2*q]), vl0=np.nanmean(vl[:3]), vl_end=np.nanmean(vl[-q:]), last_kl=ks[-1],
        nan_ev=np.isnan(ev).mean(), nan_ent=np.isnan(ent).mean()))
d = pd.DataFrame(rows); d.to_pickle(f"{A}/w3/ppo1.pkl")
f = lambda x: round(x, 3)
print("== overall: last update KL-stopped share:", f(d.last_kl.mean()), "| mean KL-stop rate:", f(d.kl_rate.mean()), "| mean fraction of planned optimizer steps taken:", f(d.frac.mean()), "| share of updates with ZERO optimizer steps:", f(d.zero_upd.mean()))
print("\n== plain PPO (uniform) per task/round")
u = d[d.method == "uniform"]
print(u.groupby(["tg", "round"]).agg(n=("w", "count"), auc=("auc", "mean"), fin=("fin", "mean"), n_upd=("n_upd", "median"), planned=("planned", "first"),
    frac=("frac", "mean"), opt_steps=("opt_steps", "median"), kl_rate=("kl_rate", "mean"), kl_first=("kl_first", "mean"), kl_last=("kl_last", "mean"), zero_upd=("zero_upd", "mean"),
    ent0=("ent0", "mean"), ent_end=("ent_end", "mean"), ev_end=("ev_end", "mean"), vl0=("vl0", "mean"), vl_end=("vl_end", "mean")).round(3).to_string())
print("\n== all methods per task (round 2 only): frac of planned optimizer steps, by method")
r2 = d[d["round"] == 2]
print(r2.pivot_table(index="tg", columns="method", values="frac", aggfunc="mean").round(3).to_string())
print("\n== median total optimizer steps per run (round 2)")
print(r2.pivot_table(index="tg", columns="method", values="opt_steps", aggfunc="median").round(0).to_string())
print("\n== KL-stop rate by method x round (all tasks)")
print(d.pivot_table(index="method", columns="round", values="kl_rate", aggfunc="mean").round(3).to_string())
print(d.pivot_table(index="method", columns="round", values="frac", aggfunc="mean").round(3).to_string())
print("\n== zero-step updates share by task x method (round 2)")
print(r2.pivot_table(index="tg", columns="method", values="zero_upd", aggfunc="mean").round(3).to_string())
print("\n== entropy end by task x method (round 2), per action-dim sum; init = act_dim*1.419")
print(r2.pivot_table(index="tg", columns="method", values="ent_end", aggfunc="mean").round(2).to_string())
print("\n== explained var end, task x method (r2)")
print(r2.pivot_table(index="tg", columns="method", values="ev_end", aggfunc="mean").round(2).to_string())
