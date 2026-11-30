from common import *
a = sw[(sw.task == "acrobot_swingup_sparse") & (sw.status != "ok")]
k = 0; first_inf = []
for r in a.itertuples():
    h = H.get(r.wandb_id)
    if h is None: continue
    vl = h["ppo/value_loss"]; m = ~np.isnan(h["ppo/n_minibatches"])
    vl = h["ppo/value_loss"][m]; ret = h["train/curriculum_return"][m]; ev = h["ppo/explained_var"][m]; nm = h["ppo/n_minibatches"][m]
    first_inf.append(dict(n=len(vl), n_big=int((vl > 10).sum()), last_vl=vl[-1] if len(vl) else np.nan, max_ret=np.nanmax(np.abs(ret)) if len(ret) else np.nan, last_nm=nm[-1] if len(nm) else np.nan))
    if k < 3:
        k += 1; print(r.method, r.score, "rows", len(vl)); print(" value_loss tail", np.round(vl[-6:], 4)); print(" train return tail", np.round(ret[-6:], 3)); print(" expl var tail", np.round(ev[-6:], 3), "n_mb tail", nm[-6:])
t = pd.DataFrame(first_inf); print(t.describe().to_string())
print("failed runs whose LAST logged value loss is > 10 or inf:", int((t.last_vl > 10).sum()), "of", len(t), "; with any value loss > 10:", int((t.n_big > 0).sum()))
u = sw[(sw.task == "acrobot_swingup_sparse") & (sw.status == "ok")]
print("ok runs max |train return|:", max(np.nanmax(np.abs(H[w]["train/curriculum_return"])) for w in u.wandb_id))
