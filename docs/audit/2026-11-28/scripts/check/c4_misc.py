import pickle, sys, json, sqlite3, collections, statistics as st
import numpy as np
A = sys.argv[1]; C = collections.Counter
F = pickle.load(open(f"{A}/check/feat.pkl", "rb")); c = sqlite3.connect(f"file:{A}/db.sqlite?mode=ro", uri=True)
ok = [f for f in F if f["kind"] == "sweep" and f["status"] == "ok"]
G = lambda f: f["task"] + ("" if f["task_kw"] == "{}" else f["task_kw"])
# own_success inert vs uniform identity
cl = collections.defaultdict(list)
for f in ok: cl[(G(f), f["round"], f["seed"], f["sig"])].append(f)
o = [f for f in ok if f["method"] == "own_success" and f.get("traj_max", 0) == 0]
for f in o:
    mates = [m["method"] for m in cl[(G(f), f["round"], f["seed"], f["sig"])] if m is not f]
    uni = [u for u in ok if u["method"] == "uniform" and G(u) == G(f) and u["round"] == f["round"] and u["seed"] == f["seed"]]
    print(G(f), "round", f["round"], "seed", f["seed"], f["score"], "identical mates:", mates, "| uniform run same group/round/seed exists:", len(uni))
# walk share
r = c.execute("select max(env_steps_walk/env_steps_total), max((env_steps_total-env_steps_train)/env_steps_total) from runs where kind='sweep' and status='ok'").fetchone(); print("max walk share, max non-train share:", r)
print(c.execute("select method, count(*), max((env_steps_total-env_steps_train)/env_steps_total) from runs where kind='sweep' and status='ok' group by 1").fetchall())
# acrobot round 0: first eval AFTER step 0 with reached>0
rows = c.execute("select r.wandb_id, cp.env_steps, cp.reached from runs r join curve_points cp using(wandb_id) where r.kind='sweep' and r.status='ok' and r.task='acrobot_swingup_sparse' and r.round=0 and r.method not in ('uniform','point') order by 1,2").fetchall()
d = collections.defaultdict(list)
for w, s, re in rows: d[w].append((s, re))
first = C()
for w, v in d.items():
    nz = [s for s, re in v[1:] if re and re > 0]; first[nz[0] if nz else None] += 1
print("acrobot R1 contenders", len(d), "first post-step-0 eval with reached>0 (step: n):", sorted(first.items(), key=lambda kv: (kv[0] is None, kv[0]))[:12], "distinct", len(first))
# maze_narrow leaderboard #1 on own seeds
lb = c.execute('select arm, rank, seeds_ok, iqm_k, aucs_iqm from res_leaderboard_r2 where "group"=\'maze_narrow\' order by rank').fetchall()
def iqm(x):
    x = sorted(x); k = len(x) // 4; y = x[k:len(x) - k]; return sum(y) / len(y)
full = sorted([(iqm(json.loads(a[4])), a[0]) for a in lb if a[2] == 5 and "uniform" not in a[0] and "point" not in a[0]], reverse=True)
top = lb[0]; print("maze_narrow #1:", top[0], "iqm_k", top[3], "seeds_ok", top[2], "own-seed IQM", round(iqm(json.loads(top[4])), 3), "rank among 5-seed arms:", [i + 1 for i, (v, a) in enumerate(full) if a == top[0]], "of", len(full))
# acrobot failing: W3 rising def
