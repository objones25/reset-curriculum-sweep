from common import *
d = pd.read_pickle(f"{A}/w3/wall1.pkl")
t0 = pd.to_datetime(sw.set_index("wandb_id").created_at)
allr = sw[sw.wall_s.notna()][["wandb_id", "created_at", "wall_s"]].copy(); allr["s"] = pd.to_datetime(allr.created_at).astype("int64") / 1e9; allr["e"] = allr.s + allr.wall_s
s_arr = allr.s.values; e_arr = allr.e.values
d["s"] = d.w.map(dict(zip(allr.wandb_id, allr.s))); d["e"] = d.s + d.wall_sum
mid = (d.s + d.e) / 2
d["conc"] = [int(((s_arr <= m) & (e_arr >= m)).sum()) for m in mid]
print("concurrent runs at a run's midpoint (from created_at + wall_s; ok and failed runs with wall):"); print(d.conc.describe().round(1).to_dict())
print("\n== same cell, different load: median ms/update by concurrency (plain PPO + point, round 2)")
c = d[(d.method.isin(["uniform", "point"])) & (d["round"] == 2)]
print(c.groupby(["tg", "conc"]).agg(n=("w", "size"), ms=("it_med", lambda s: round(1000 * s.median()))).unstack("conc").to_string())
print("\n== claw genetic (n large), ms/update by concurrency")
c = d[(d.tg == "claw") & (d.method == "genetic")]; print(c.groupby("conc").agg(n=("w", "size"), ms=("it_med", lambda s: round(1000 * s.median())), wall=("wall_last", "median")).to_string())
c = d[(d.tg == "pendulum_dense") & (d.method == "genetic")]; print(c.groupby("conc").agg(n=("w", "size"), ms=("it_med", lambda s: round(1000 * s.median())), wall=("wall_last", "median")).to_string())
print("\n== concurrency by method, round 2 (is load balanced across methods?)"); print(d[d["round"] == 2].groupby("method").conc.agg(["mean", "median", "min", "max", "size"]).round(2).to_string())
print(d.groupby("round").conc.agg(["mean", "median", "min", "max"]).round(2).to_string())
# marginal per-update cost relative to the no-curriculum runs (uniform+point) of the same task, round and concurrency
base = d[d.method.isin(["uniform", "point"])].groupby(["tg", "round"]).it_med.median().rename("base")
d = d.join(base, on=["tg", "round"]); d["ratio"] = d.it_med / d.base
d["fam"] = np.where(d.tg.isin(["arm_dense", "arm_sparse", "claw"]), "arm+claw", "other tasks")
print("\n== marginal wall per PPO update (median over updates after warm-up) / same for no-curriculum runs (uniform+point) in the same task and round; median over runs")
p = d.groupby(["method", "score", "fam"]).agg(n=("w", "size"), ratio=("ratio", "median"), p10=("ratio", lambda s: s.quantile(.1)), p90=("ratio", lambda s: s.quantile(.9))).round(2)
print(p.unstack("fam").to_string())
print("\n== absolute ms per update, claw round 2 (4096 envs x 24 steps = 98,304 env steps per update)")
print(d[(d.tg == "claw")].groupby(["method", "score"]).agg(n=("w", "size"), ms=("it_med", lambda s: round(1000 * s.median())), ms_p10=("it_med", lambda s: round(1000 * s.quantile(.1))), ms_p90=("it_med", lambda s: round(1000 * s.quantile(.9))), eval_s=("eval_med", "median")).to_string())
print("\n== within-run drift of per-update time: last-quarter median / first-quarter median")
dr = []
for r in d.itertuples():
    h = H[r.w]; m = ~np.isnan(h["ppo/n_minibatches"]); st = h["env_steps/total"][m]; it = np.diff(np.concatenate([[0.0], st])) / h["perf/steps_per_s"][m]; q = len(it) // 4
    dr.append(np.median(it[-q:]) / np.median(it[2:q + 2]))
d["drift"] = dr; print(d.groupby("round").drift.describe().round(2).to_string())
print(d.groupby("method").drift.agg(["median", lambda s: s.quantile(.1), lambda s: s.quantile(.9)]).round(2).to_string())
