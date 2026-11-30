from common import *
from scipy.stats import spearmanr
d = pd.read_pickle(f"{A}/w3/ppo1.pkl")
# time course by quintile of training, round 2, all methods pooled then uniform only
def course(sel, label):
    rows = []
    for r in sel.itertuples():
        h = H[r.wandb_id]; m = ~np.isnan(h["ppo/n_minibatches"])
        nm = h["ppo/n_minibatches"][m] / (5 * (r.num_envs * r.rollout_len // 24576)); ks = h["ppo/kl_stopped"][m]; ent = h["ppo/entropy"][m]
        for q, idx in enumerate(np.array_split(np.arange(len(nm)), 5)):
            rows.append(dict(tg=r.tg, q=q, kl=ks[idx].mean(), frac=nm[idx].mean(), ent=np.nanmean(ent[idx]), stop_le2=np.mean((ks[idx] > 0) & (nm[idx] * 5 * (r.num_envs * r.rollout_len // 24576) <= 2))))
    t = pd.DataFrame(rows)
    print(f"\n== {label}: KL-stop rate by training quintile"); print(t.pivot_table(index="tg", columns="q", values="kl").round(2).to_string())
    print(f"== {label}: fraction of planned optimizer steps by quintile"); print(t.pivot_table(index="tg", columns="q", values="frac").round(2).to_string())
    print(f"== {label}: share of updates stopped after <=2 optimizer steps"); print(t.pivot_table(index="tg", columns="q", values="stop_le2").round(2).to_string())
    print(f"== {label}: entropy by quintile"); print(t.pivot_table(index="tg", columns="q", values="ent").round(2).to_string())
r2 = ok[ok["round"] == 2]
course(r2, "round 2, all methods")
course(r2[r2.method == "uniform"], "round 2, uniform")
course(ok[ok["round"] == 0], "round 0, all methods")
# confound: within (tg, round) spearman of optimizer steps vs AUC; and method-level means
print("\n== Spearman(optimizer steps, AUC) within task group, round 2 (runs)")
for tg, g in d[d["round"] == 2].groupby("tg"):
    if g.auc.std() > 0:
        rho, p = spearmanr(g.opt_steps, g.auc); print(f"{tg:32s} n={len(g):4d} rho={rho:+.2f} p={p:.1e}  opt_steps min/med/max={g.opt_steps.min():.0f}/{g.opt_steps.median():.0f}/{g.opt_steps.max():.0f} ratio={g.opt_steps.max()/g.opt_steps.min():.1f}")
print("\n== value-loss blow-ups: runs whose max value loss > 100x their median, by task")
rows = []
for r in ok.itertuples():
    vl = H[r.wandb_id]["ppo/value_loss"]; vl = vl[~np.isnan(vl)]
    rows.append(dict(tg=r.tg, method=r.method, vmax=vl.max(), vmed=np.median(vl), blow=vl.max() > 100 * max(np.median(vl), 1e-3) and vl.max() > 50, auc=r.auc))
v = pd.DataFrame(rows)
print(v.groupby("tg").agg(n=("blow", "size"), blow=("blow", "sum"), vmax=("vmax", "max"), vmed=("vmed", "median")).round(2).to_string())
print(v[v.blow].groupby(["tg", "method"]).size().to_string())
