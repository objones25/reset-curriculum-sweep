"""Fact-check: DB/history claims. Uses check/feat.pkl (my own extraction) + sqlite."""
import pickle, sys, json, math, sqlite3, collections, statistics as st
import numpy as np
A = sys.argv[1]
F = pickle.load(open(f"{A}/check/feat.pkl", "rb"))
c = sqlite3.connect(f"file:{A}/db.sqlite?mode=ro", uri=True)
C = collections.Counter
sw = [f for f in F if f["kind"] == "sweep"]; ok = [f for f in sw if f["status"] == "ok"]
G = lambda f: f["task"] + ("" if f["task_kw"] == "{}" else f["task_kw"])
print("kinds", C(f["kind"] for f in F), "sweep status", C(f["status"] for f in sw), "sweep hist rows", sum(f.get("n_rows", 0) for f in sw), "all rows", sum(f.get("n_rows", 0) for f in F))
# --- acrobot
ac = [f for f in sw if f["task"] == "acrobot_swingup_sparse"]; bad = [f for f in ac if f["status"] != "ok"]; good = [f for f in ac if f["status"] == "ok"]
print("\nACROBOT runs", len(ac), "not ok", len(bad), "with 'Expected parameter loc'", sum(1 for f in bad if f["error"] and "Expected parameter loc" in f["error"]), "other errors", [ (f["error"] or "")[:40] for f in bad if not (f["error"] and "Expected parameter loc" in f["error"])][:3])
print("  ok runs", len(good), "max train/curriculum_return over ok runs:", max(f["cret_max"] for f in good), "n with cret_max>0:", sum(1 for f in good if f["cret_max"] > 0), "missing cret", sum(1 for f in good if "cret_max" not in f))
b2 = [f for f in bad if "cret_last" in f]; print("  failed with history", len(b2), "last return >0:", sum(1 for f in b2 if f["cret_last"] > 0), "rising >0.3 over last 5:", sum(1 for f in b2 if f["cret_rise5"] > 0.3), "rise nan", sum(1 for f in b2 if math.isnan(f["cret_rise5"])), "rise>0", sum(1 for f in b2 if f["cret_rise5"] > 0))
tu = [f for f in F if f["kind"] == "tuning" and (f["task"] or "").startswith("acrobot")]; print("  tuning acrobot runs", C((f["task"], f["status"]) for f in tu)); print("  tuning by task", C(f["task"] for f in F if f["kind"] == "tuning"))
print("  acrobot ok eval_max values", C(round(f["eval_max"] * 512) for f in good), "by round", C((f["round"], round(f["eval_max"]*512)) for f in good if f["eval_max"]>0))
# --- step0
print("\nSTEP-0 reached>0 among ok runs:")
for g in sorted({G(f) for f in ok}):
    r = [f for f in ok if G(f) == g]; n0 = [f for f in r if f.get("reach0", 0) > 0]
    if n0: print(f"  {g}: {len(n0)} of {len(r)}; seeds {dict(C(f['base_seed'] for f in n0))}; seed totals {dict(C(f['base_seed'] for f in r))}")
print("  eval_step0 != 0:", sum(1 for f in ok if f.get("eval_step0") != 0))
# --- dead groups
print("\nMAX eval success*512 per group (all rounds, ok runs); runs with max>1/512:")
for g in sorted({G(f) for f in ok}):
    r = [f for f in ok if G(f) == g]; mx = max(f["eval_max"] for f in r)
    print(f"  {g:36s} runs {len(r):4d} max {mx*512:7.1f}/512  runs >1/512: {sum(1 for f in r if f['eval_max'] > 1/512 + 1e-9)}  runs >=0.5: {sum(1 for f in r if f['eval_max'] >= 0.5)}")
# --- first success within R1 budget on maze, maze_infeasible
for t in ("maze", "maze_infeasible"):
    q = c.execute("select min(cp.env_steps), count(distinct cp.wandb_id) from curve_points cp join runs r using(wandb_id) where r.kind='sweep' and r.task=? and r.task_kw='{}' and cp.success>0", (t,)).fetchone()
    n = c.execute("select count(*) from runs where kind='sweep' and status='ok' and task=? and task_kw='{}'", (t,)).fetchone()[0]
    print(f"  {t}: earliest eval with success>0 at {q[0]} steps; runs ever >0: {q[1]} of {n} ok runs (R1 budget 8071729)")
# --- buffer_scored
bs = [f for f in ok if f["method"] == "buffer_scored"]
stale = [f["stale_last"] for f in bs if "stale_last" in f]
def hb(p): return 0.0 if p in (0, 1) else -(p * math.log(p) + (1 - p) * math.log(1 - p))
effmin = []; effmed = []
for f in bs:
    pt = json.loads(f["method_kw"]).get("p_task", 0.5)
    if "ent_act" not in f or pt >= 1: continue
    eff = np.exp((f["ent_act"].astype(float) - hb(pt)) / (1 - pt)); effmin.append(eff.min()); effmed.append(np.median(eff))
print("\nBUFFER_SCORED ok runs", len(bs), "stale median", round(st.median(stale), 3), "share >=0.8", round(np.mean(np.array(stale) >= 0.8), 3), "| eff slots: runs with min<30:", round(np.mean(np.array(effmin) < 30), 3), "runs with MEDIAN<30:", round(np.mean(np.array(effmed) < 30), 3), "n", len(effmin), "buffer_size max values", C(f.get("buf_max") for f in bs), "p_task", C(json.loads(f["method_kw"]).get("p_task") for f in bs))
# --- population never replace
for m in ("ball", "genetic", "walk"):
    r = [f for f in ok if f["method"] == m]; nv = [f for f in r if f.get("repl_last", None) == 0]; miss = sum(1 for f in r if "repl_last" not in f)
    print(f"{m}: runs {len(r)} never replaced {len(nv)} = {len(nv)/len(r):.3f} (missing {miss})")
b = [f for f in ok if f["method"] == "ball"]
for sc in ("success_band", "success_classifier"):
    r = [f for f in b if f["score"] == sc]; print("  ball", sc, len(r), "never", sum(1 for f in r if f["repl_last"] == 0), round(np.mean([f["repl_last"] == 0 for f in r]), 3))
r = [f for f in b if f["score"] in ("success_band", "success_classifier")]; print("  ball band+classifier pooled", len(r), round(np.mean([f["repl_last"] == 0 for f in r]), 3))
# --- own_success / phased
o = [f for f in ok if f["method"] == "own_success"]; print("\nown_success ok runs", len(o), "traj_max==0:", sum(1 for f in o if f.get("traj_max", 0) == 0), "traj_max values", C(f.get("traj_max") for f in o))
p = [f for f in ok if f["method"] == "phased"]; print("phased ok runs", len(p), "phase_max", C(f.get("phase_max") for f in p), "switch", C(("none" if f.get("switch_max") is None else "sw") for f in p))
# --- identical runs
cl = collections.defaultdict(list)
for f in ok: cl[(f["task"], f["task_kw"], f["round"], f["sig"])].append(f)
dup = {k: v for k, v in cl.items() if len(v) > 1}
n = sum(map(len, dup.values())); print("\nIDENTICAL (task,task_kw,round,sig) clusters", len(dup), "runs", n, "of", len(ok), f"= {n/len(ok):.3%}", "empty sig runs", sum(1 for f in ok if f["sig_empty"]))
print("  clusters whose runs differ in seed:", sum(1 for v in dup.values() if len({f['seed'] for f in v}) > 1), "| clusters with a repeated arm_id:", sum(1 for v in dup.values() if len({f['arm_id'] for f in v}) < len(v)))
dm = sum(len(v) for v in dup.values() if len({f["method"] for f in v}) > 1); ds = n - dm
print("  runs in clusters differing by method:", dm, "| same method (score/kw only):", ds, "| of those, method_kw also differs:", sum(len(v) for v in dup.values() if len({f['method'] for f in v}) == 1 and len({f['method_kw'] for f in v}) > 1))
print("  AUC==0 runs in clusters:", sum(1 for v in dup.values() for f in v if f["auc"] == 0), "AUC>0:", sum(1 for v in dup.values() for f in v if f["auc"] > 0), "| round 0:", sum(len(v) for k, v in dup.items() if k[2] == 0), "| incl. uniform/point:", sum(1 for v in dup.values() for f in v if f["method"] in ("uniform", "point")))
print("  cross-method cluster method sets:", C(tuple(sorted({f["method"] for f in v})) for v in dup.values() if len({f["method"] for f in v}) > 1).most_common(8))
# --- §4 learned counts (final round = round 2)
print("\nFINAL-ROUND non-control ok runs learned (eval_max>=0.5):")
for g in ("arm_sparse", "cartpole_swingup_sparse", "maze_coinflip", "maze_infeasible", "maze_narrow", "maze"):
    r = [f for f in ok if G(f) == g and f["round"] == 2 and f["method"] not in ("uniform", "point")]
    ctl = [f for f in ok if G(f) == g and f["method"] in ("uniform", "point")]
    print(f"  {g}: {sum(1 for f in r if f['eval_max'] >= 0.5)} of {len(r)} | controls all rounds: learned {sum(1 for f in ctl if f['eval_max'] >= 0.5)} of {len(ctl)}; max eval {max(f['eval_max'] for f in ctl):.4f}; final-round control runs {C(f['method'] for f in ctl if f['round']==2)} | methods {dict(C(f['method'] for f in r))}")
mn = [f for f in ok if G(f) == "maze_narrow" and f["round"] == 2]
for m in ("genetic", "ball", "visited_count", "buffer_scored"):
    r = [f for f in mn if f["method"] == m]; print(f"  maze_narrow {m}: learned {sum(1 for f in r if f['eval_max'] >= 0.5)} of {len(r)}; seeds {sorted(C(f['base_seed'] for f in r).items())}; never-replaced runs {sum(1 for f in r if f.get('repl_last') == 0)} (learned among them {sum(1 for f in r if f.get('repl_last') == 0 and f['eval_max']>=0.5)})")
# --- KL
kn = sum(f.get("kl_n", 0) for f in ok); ks = sum(f.get("kl_sum", 0) for f in ok)
print("\nKL-stop: share of all updates (ok runs)", round(ks / kn, 4), "| mean of per-run rates", round(np.mean([f["kl_sum"] / f["kl_n"] for f in ok if f.get("kl_n")]), 4), "| last update stopped share", round(np.mean([f["kl_last"] for f in ok if "kl_last" in f]), 4))
for g in ("claw", "pendulum_dense"):
    r = [f for f in ok if G(f) == g and f["round"] == 2]
    print(" ", g, "median opt steps (round 2):", {m: (round(st.median(f["opt_steps"] for f in r if f["method"] == m)), sum(1 for f in r if f["method"] == m)) for m in sorted({f["method"] for f in r})})
# --- ICC pooled Round 2 (round index 1)
arms = collections.defaultdict(list)
for f in ok:
    if f["round"] == 1 and f["method"] not in ("uniform", "point"): arms[(G(f), f["arm_id"])].append(f["auc"])
def pooled(rd, only_nonzero=False):
    arms = collections.defaultdict(list)
    for f in ok:
        if f["round"] == rd and f["method"] not in ("uniform", "point"): arms[(G(f), f["arm_id"])].append(f["auc"])
    arms = {k: v for k, v in arms.items() if len(v) >= 2}
    gm = collections.defaultdict(list)
    for (g, _), v in arms.items(): gm[g] += v
    if only_nonzero: arms = {k: v for k, v in arms.items() if any(x != 0 for x in gm[k[0]])}
    Gs = {g for g, _ in arms}; k = len(arms); N = sum(map(len, arms.values()))
    ssb = ssw = 0.0
    for (g, _), v in arms.items():
        mu = np.mean(gm[g]); a = np.array(v) - mu; ssb += len(a) * a.mean() ** 2; ssw += ((a - a.mean()) ** 2).sum()
    dfb = k - len(Gs); msb = ssb / dfb; msw = ssw / (N - k); n0 = (N - sum(len(v) ** 2 for v in arms.values()) / N) / (k - 1)
    return k, N, len(Gs), (msb - msw) / (msb + (n0 - 1) * msw)
print("\nICC pooled group-centred: Round 2", pooled(1), "nonzero groups", pooled(1, True), "| Final", pooled(2))
# --- score vs random, final, paired by seed
idx = collections.defaultdict(dict)
for f in ok:
    if f["round"] == 2: idx[(G(f), f["method"], f["method_kw"], f["score"], f["score_kw"])][f["base_seed"]] = f["auc"]
dd = []; ddi = []
for (g, m, mk, sc, sk), a in idx.items():
    if sc in (None, "random", "inverted", "visit_count", "steps_to_reward"): continue
    o = idx.get((g, m, mk, "random", "{}"))
    if o:
        cs = sorted(set(a) & set(o))
        if len(cs) >= 3: dd.append(np.mean([a[s] - o[s] for s in cs]))
    for (g2, m2, mk2, sc2, sk2), o2 in idx.items():
        if sc2 == "inverted" and (g2, m2, mk2) == (g, m, mk):
            j = json.loads(sk2)
            if j.get("inner") == sc and json.dumps(j.get("inner_kw", {}), sort_keys=True) == json.dumps(json.loads(sk), sort_keys=True):
                cs = sorted(set(a) & set(o2))
                if len(cs) >= 3: ddi.append(np.mean([a[s] - o2[s] for s in cs]))
print("score vs random twin, final, >=3 common seeds: pairs", len(dd), "mean", round(float(np.mean(dd)), 4), "range", round(min(dd), 3), round(max(dd), 3), "| vs inverted: pairs", len(ddi), "mean", round(float(np.mean(ddi)), 4) if ddi else None)
# --- leaderboard k
q = c.execute('select "group", min(k), max(k), count(*) from res_leaderboard_r2 group by 1').fetchall()
print("\nleaderboard k per group:", [(g, a, b, n) for g, a, b, n in q]); print("  groups with k==1:", sum(1 for g, a, b, n in q if b == 1), "of", len(q), "rows", sum(x[3] for x in q))
tot = used = 0
for so, k in c.execute('select seeds_ok, k from res_leaderboard_r2'): tot += so; used += k
print("  final-arm ok runs", tot, "used", used, "unused", tot - used, round((tot - used) / tot, 3))
print("cross_check rows:", c.execute("select count(*) from res_cross_check").fetchone())
