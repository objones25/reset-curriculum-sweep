"""W2 follow-ups: single-seed prune leaders, ramp UCB inversions, acrobot failures, seed-allocation order,
rung0->rung1 predictiveness, 4th-key counterfactual, degenerate-spread threshold."""
import json, collections, math, statistics as st
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
A2 = Path(__file__).parent.parent
D = json.loads((A2 / "w2" / "decisions.json").read_text())
arms = D["arms"]; C = collections.Counter; f = float
ok = lambda a, r: [x[2] for x in a["res"].get(str(r), []) if x[1] == "ok"]
short = lambda a: a["label"].split("/", 1)[1]

print("### 1. groups collapsed by single-seed prunes: the leader at the time, and what its later seeds showed")
byg = collections.defaultdict(list)
for p in D["prunes"]: byg[(p["group"], p["rung"])].append(p)
for (g, r), P in sorted(byg.items()):
    n1 = [p for p in P if len(p["aucs"]) == 1]
    if len(n1) < 5: continue
    leaders = C(p["leader"] for p in n1)
    print(f" {g} rung {r}: {len(P)} prunes, {len(n1)} at n=1; first/last after_result {P[0]['after_result']}..{P[-1]['after_result']}")
    for L, c in leaders.most_common(3):
        la = [p["leader_aucs"] for p in n1 if p["leader"] == L]
        print(f"     leader {short(arms[L])} [{arms[L]['method']}] pruned {c}; leader AUCs when pruning: {[round(x,3) for x in la[0]]}..{[round(x,3) for x in la[-1]]}; leader's final rung-{r} AUCs: {[round(x,3) for x in ok(arms[L], r)]} status {arms[L]['status']}@{arms[L]['rung']}; rung-{r+1 if r<2 else r} AUCs: {[round(x,3) for x in ok(arms[L], min(r+1,2))]}")
    grp = [a for a in arms if a["group"] == g and str(r) in a["res"]]
    first = [ok(a, r)[0] for a in grp if ok(a, r)]
    print(f"     group first-seed AUCs at rung {r}: n={len(first)} zeros={sum(x==0 for x in first)} >0.05: {sum(x>0.05 for x in first)} max={max(first):.3f}; all ok AUCs at rung: n={sum(len(ok(a,r)) for a in grp)} nonzero={sum(x>0 for a in grp for x in ok(a,r))}")
    print(f"     pruned arms' single AUC: zeros={sum(p['aucs'][0]==0 for p in n1)}, max={max(p['aucs'][0] for p in n1):.3f}; pruned by method {dict(C(arms[p['arm']]['method'] for p in n1))}")

print("\n### 2. degenerate spread: one arm at x, m-1 arms at 0, all n=1 -> zero arms pruned iff x > 4*max(x/sqrt(m), floor)")
from resetsweep.sweep.scheduler import ucb_bounds
for x in (0.01, 0.1, 0.21, 0.3, 0.9):
    out = []
    for m in (5, 16, 17, 30, 63):
        sp = float(np.std([x] + [0.0] * (m - 1), ddof=1))
        l_lcb, _ = ucb_bounds([x], spread_sd=sp, beta=2.0, sd_floor=0.05)
        _, z_ucb = ucb_bounds([0.0], spread_sd=sp, beta=2.0, sd_floor=0.05)
        out.append((m, z_ucb < l_lcb))
    print(f"   x={x}: (m, zero arms pruned?) {out}")

print("\n### 3. ramp_deceptive rung-1 promotion by UCB: winners vs losers")
p = [p for p in D["promos"] if p["group"] == "ramp_deceptive" and p["rung"] == 1][0]
cands = {int(i): v for i, v in p["cands"].items()}
win = set(p["winners"])
for name, S in (("winners", [i for i in cands if i in win]), ("losers", [i for i in cands if i not in win])):
    coll = sum(min(cands[i]["aucs"]) < 0.5 for i in S)
    print(f"   {name}: n={len(S)} with a collapsed seed (<0.5): {coll}; mean of IQM: {np.mean([cands[i]['mean'] for i in S]):.4f}; median sd: {np.median([cands[i]['sd_raw'] for i in S]):.4f}; min/max IQM {min(cands[i]['mean'] for i in S):.3f}/{max(cands[i]['mean'] for i in S):.3f}")
allauc = [x for i in cands for x in cands[i]["aucs"]]
print("   all rung-1 AUCs in group: n", len(allauc), "collapsed(<0.5):", sum(x < 0.5 for x in allauc), "median", round(float(np.median(allauc)),4), "sd of non-collapsed", round(float(np.std([x for x in allauc if x>=0.5], ddof=1)),4))
for g in ("pendulum_sparse", "cartpole_swingup_sparse", "maze_narrow"):
    p = [p for p in D["promos"] if p["group"] == g and p["rung"] == 1][0]
    cands = {int(i): v for i, v in p["cands"].items()}; win = set(p["winners"])
    q = p["quota"]; bymean = set(sorted(cands, key=lambda i: (-cands[i]["mean"], i))[:q])
    print(f"   {g}: winners not in top-{q}-by-mean: {[(short(arms[i]), round(cands[i]['mean'],3), round(cands[i]['sd_raw'],3)) for i in win - bymean]}; displaced: {[(short(arms[i]), round(cands[i]['mean'],3), round(cands[i]['sd_raw'],3)) for i in bymean - win]}")

print("\n### 4. acrobot failures: per-run failure rate by method and rung (attempts)")
tab = collections.defaultdict(C)
for a in arms:
    if a["group"] != "acrobot_swingup_sparse": continue
    for r, rs in a["res"].items():
        for x in rs: tab[(r, a["method"])][x[1]] += 1
for k, c in sorted(tab.items()): print("   rung", k[0], k[1].ljust(14), dict(c))
print("   retried-and-succeeded:", [(a["label"], r, [(x[0], x[1]) for x in rs]) for a in arms for r, rs in a["res"].items() if any(x[1] == "failed" for x in rs) and a["status"] != "failed"])
print("   acrobot first-attempt vs retry: ", C((x[0] >= 1000, x[1]) for a in arms if a["group"].startswith("acrobot") for rs in a["res"].values() for x in rs))
ac = [a for a in arms if a["group"] == "acrobot_swingup_sparse" and "0" in a["res"]]
print("   rung-0 acrobot failed by score:", dict(C((a["method"], a["score"]) for a in ac if a["status"] == "failed" and a["rung"] == 0)))
print("   rung-0 acrobot ok by score:", dict(C((a["method"], a["score"]) for a in ac if not (a["status"] == "failed" and a["rung"] == 0))))

print("\n### 5. seed allocation at rung 2: order of result arrival by group")
res = [json.loads(l) for l in (A2 / "state" / "results.jsonl").read_text().splitlines()]
sched = json.loads((A2 / "state" / "scheduler.json").read_text())
idmap = {aid: (i, r) for i, r, aid in sched["arm_ids"]}
seq = [(n, *idmap[r["arm_id"]], r["seed"], r["status"]) for n, r in enumerate(res, 1)]
print("   result index ranges by rung:", {r: (min(n for n, i, rr, s, stt in seq if rr == r), max(n for n, i, rr, s, stt in seq if rr == r)) for r in (0, 1, 2)})
r2 = [(n, arms[i]["group"], s % 1000) for n, i, rr, s, stt in seq if rr == 2]
gs = collections.defaultdict(list)
for n, g, s in r2: gs[g].append((n, s))
print("   group: n results at rung 2; index range of first seeds (seed 0); index range of seeds>=1; median index")
for g, v in sorted(gs.items(), key=lambda kv: np.median([n for n, s in kv[1] if s >= 1] or [9e9])):
    s0 = [n for n, s in v if s == 0]; s1 = [n for n, s in v if s >= 1]
    print(f"     {g:28s} n={len(v):4d} seed0: {min(s0)}..{max(s0)}  seeds>=1: n={len(s1)} {'%d..%d med %d' % (min(s1), max(s1), np.median(s1)) if s1 else '-'}")
# mean AUC per group at rung 2 vs seeds received
print("   group mean rung-2 AUC vs mean ok seeds per live arm:")
for g in sorted(gs):
    L = [a for a in arms if a["group"] == g and a["rung"] == 2 and a["status"] == "final"]
    print(f"     {g:28s} mean AUC {np.mean([x for a in L for x in ok(a,2)]):.3f}  mean ok seeds/final arm {np.mean([len(ok(a,2)) for a in L]):.2f}  arms {len(L)}")

print("\n### 6. does one-seed rung-0 AUC predict rung-1 mean AUC (rung-0 survivors, non-zero groups)?")
for g in ("cartpole_swingup_sparse", "pendulum_sparse", "ramp_deceptive", "maze_narrow"):
    S = [a for a in arms if a["group"] == g and "0" in a["res"] and len(ok(a, 1)) == 3 and a["method"] not in ("uniform", "point")]
    x = [ok(a, 0)[0] for a in S]; y = [np.mean(ok(a, 1)) for a in S]
    rho, pv = spearmanr(x, y)
    sds = [st.stdev(ok(a, 1)) for a in arms if a["group"] == g and len(ok(a, 1)) == 3]
    r0 = sorted(ok(a, 0)[0] for a in arms if a["group"] == g and "0" in a["res"] and ok(a, 0) and a["method"] not in ("uniform", "point"))
    p0 = [p for p in D["promos"] if p["group"] == g and p["rung"] == 0][0]
    cut = f(sorted((v for v in p0["cands"].values()), key=lambda v: -f(v["score"]))[p0["quota"] - 1]["key"][0])
    near = sum(1 for v in r0 if v < cut and cut - v < np.median(sds))
    print(f"   {g}: n={len(S)} spearman(rung0 AUC, rung1 mean)={rho:.2f} (p={pv:.2f}); rung-0 AUC range {r0[0]:.4f}..{r0[-1]:.4f}, cut {cut:.4f}; median within-arm sd at rung 1 = {np.median(sds):.4f}; losers within one such sd of the cut: {near} of {sum(v < cut for v in r0)}")

print("\n### 7. counterfactual: had the 4th key component (ever_succeeded share) been active at rung 0")
for p in D["promos"]:
    if p["rung"] != 0: continue
    cands = {int(i): v for i, v in p["cands"].items()}
    ever = {i: f(v["full_key"][3]) for i, v in cands.items()}
    nan_methods = C(arms[i]["method"] for i in cands if ever[i] == -math.inf)
    order = sorted(cands, key=lambda i: (tuple(-f(k) for k in cands[i]["full_key"]), i))[:p["quota"]]
    vals = C(round(ever[i], 3) for i in cands if ever[i] > -math.inf)
    print(f"   {p['group']}: no-IC-info methods {dict(nan_methods)}; finite ever-share values {dict(vals.most_common(4))}; 4-key winners by method {dict(C(arms[i]['method'] for i in order))}; overlap with actual {len(set(order) & set(p['winners']))}/{p['quota']}")
