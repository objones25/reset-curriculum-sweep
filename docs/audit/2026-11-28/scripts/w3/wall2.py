from common import *
from scipy.stats import spearmanr
def auc_t(t, y, hz):
    """(1/hz) * integral_0^hz of the piecewise-linear curve (t, y); flat after the last point."""
    t = np.asarray(t, float); y = np.asarray(y, float)
    if t[-1] < hz: t = np.append(t, hz); y = np.append(y, y[-1])
    k = np.searchsorted(t, hz, side="right")           # points with t <= hz
    tt = t[:k]; yy = y[:k]
    if tt[-1] < hz: yh = np.interp(hz, t, y); tt = np.append(tt, hz); yy = np.append(yy, yh)
    return float(np.sum(np.diff(tt) * (yy[1:] + yy[:-1]) / 2) / hz)
rows = []
for r in ok.itertuples():
    h = H[r.wandb_id]; m = ~np.isnan(h["ppo/n_minibatches"]); em = ~np.isnan(h["eval/success"])
    st = h["env_steps/total"]; sps = h["perf/steps_per_s"]
    it_s = np.zeros(len(st)); it_s[m] = np.diff(np.concatenate([[0.0], st[m]])) / sps[m]
    cum = np.cumsum(it_s)                                # training-only wall at each row (0 at the step-0 row)
    raw = np.where(np.isnan(h["perf/wall_s"]), 0.0, h["perf/wall_s"])
    rows.append(dict(w=r.wandb_id, tg=r.tg, round=int(r.round), method=r.method, score=r.score or "-", ms=r.ms, arm_id=r.arm_id, seed=r.seed, auc=r.auc,
        y=h["eval/success"][em], t_raw=raw[em], t_train=cum[em], x=np.minimum(st[em], r.step_budget), end_raw=raw[em][-1], end_train=cum[em][-1]))
d = pd.DataFrame(rows)
hz = d[d.method == "uniform"].groupby(["tg", "round"]).agg(hz_raw=("end_raw", "median"), hz_train=("end_train", "median"), n_ppo=("w", "size"))
d = d.join(hz, on=["tg", "round"])
d["auc_raw"] = [auc_t(a.t_raw, a.y, a.hz_raw) for a in d.itertuples()]
d["auc_train"] = [auc_t(a.t_train, a.y, a.hz_train) for a in d.itertuples()]
d["rel_raw"] = d.end_raw / d.hz_raw; d["rel_train"] = d.end_train / d.hz_train
d.drop(columns=["y", "t_raw", "t_train", "x"]).to_pickle(f"{A}/w3/wall2.pkl")
print("sanity: uniform runs, step AUC vs wall AUC:"); print(d[d.method == "uniform"][["auc", "auc_raw", "auc_train"]].describe().loc[["mean", "max"]].round(4).to_string())
print("\n== run-level: wall-time ratio to plain PPO horizon (raw / training-only), by method, round 2")
print(d[d["round"] == 2].groupby("method").agg(n=("w", "size"), rel_raw_med=("rel_raw", "median"), rel_raw_p90=("rel_raw", lambda s: s.quantile(.9)), rel_train_med=("rel_train", "median"), rel_train_max=("rel_train", "max")).round(2).to_string())
print("\n== per (task, round): arm-level ranking, step AUC vs equal-wall AUC")
out = []
for (tg, rd), g in d.groupby(["tg", "round"]):
    a = g.groupby("arm_id").agg(ms=("ms", "first"), method=("method", "first"), n=("w", "size"), step=("auc", "mean"), raw=("auc_raw", "mean"), train=("auc_train", "mean"), rel=("rel_raw", "mean"))
    if a.step.std() == 0 or len(a) < 4: out.append(dict(tg=tg, round=rd, arms=len(a), note="all step AUC equal / too few")); continue
    k = max(3, len(a) // 10)
    top_s = set(a.nlargest(k, "step").index); top_r = set(a.nlargest(k, "raw").index); top_t = set(a.nlargest(k, "train").index)
    u = a[a.method == "uniform"]
    us, ur, ut = (u.step.mean(), u.raw.mean(), u.train.mean()) if len(u) else (np.nan,) * 3
    flip_r = int((((a.step > us) & (a.raw < ur)) | ((a.step < us) & (a.raw > ur))).sum()); flip_t = int((((a.step > us) & (a.train < ut)) | ((a.step < us) & (a.train > ut))).sum())
    best_s = a.step.idxmax(); best_r = a.raw.idxmax()
    out.append(dict(tg=tg, round=rd, arms=len(a), rho_raw=spearmanr(a.step, a.raw)[0], rho_train=spearmanr(a.step, a.train)[0], k=k, top_k_kept_raw=len(top_s & top_r), top_k_kept_train=len(top_s & top_t),
        same_best=best_s == best_r, best_step=a.ms[best_s], best_wall=a.ms[best_r], max_abs_d_raw=(a.raw - a.step).abs().max(), flips_vs_ppo_raw=flip_r, flips_vs_ppo_train=flip_t, ppo_step=us, ppo_raw=ur))
o = pd.DataFrame(out); print(o.round(3).to_string())
print("\n== round 2: method x score mean AUC, step vs equal-wall (raw) vs training-only wall, per task; d = raw - step")
r2 = d[d["round"] == 2]
t = r2.groupby(["tg", "method", "score"]).agg(n=("w", "size"), step=("auc", "mean"), raw=("auc_raw", "mean"), train=("auc_train", "mean"), rel=("rel_raw", "median")).reset_index()
t["d"] = t.raw - t.step
for tg, g in t.groupby("tg"):
    if g.step.max() == 0: continue
    g = g.copy(); g["rank_step"] = g.step.rank(ascending=False).astype(int); g["rank_raw"] = g.raw.rank(ascending=False).astype(int)
    big = g[(g.d.abs() > 0.05) | ((g.rank_step - g.rank_raw).abs() >= max(3, len(g) // 5))]
    print(f"\n-- {tg}: {len(g)} method/score cells; rank corr {spearmanr(g.step, g.raw)[0]:.3f}; cells with |d|>0.05 or a rank move >= max(3, 20%): {len(big)}")
    if len(big): print(big.sort_values("d").round(3).to_string(index=False))
print("\n== round 2 method-level (all scores pooled): step vs wall AUC")
mm = r2.groupby(["tg", "method"]).agg(n=("w", "size"), step=("auc", "mean"), raw=("auc_raw", "mean"), train=("auc_train", "mean"), rel=("rel_raw", "median")).round(3)
print(mm[mm.groupby("tg").step.transform("max") > 0].to_string())
